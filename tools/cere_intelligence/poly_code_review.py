#!/usr/bin/env python3
"""CERE Poly Code Review Engine (``cere.poly_code_review_receipt/v2``).

A first-class, in-repo, fail-closed multi-reviewer code review gate.  N reviewers from
different model families (for example Gemini "neon", Claude Opus via ``agy`` and an optional
local open-weight prescreener) review the same material **in parallel**.  A change only
passes when at least ``min_required_reviewers`` required reviewers all return ``PASS`` with no
critical defects, no errors and every safety check true.

Safety invariants (enforced in code, covered by tests):

* production GPU 1 (port 18307) endpoints are hard-blocked;
* ``axon_tools_perf_baseline.json`` can never be written by this module;
* secrets (API keys / tokens) are redacted from every receipt, span and error string;
* every emitted timestamp is Eastern Time (``America/New_York``).

Live adapters are cleanly encapsulated factories; the engine itself only calls injectable
``reviewer_fn`` callables, so unit tests and ``--demo`` make zero external calls.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence
from urllib.parse import urlparse
from zoneinfo import ZoneInfo

SCHEMA_POLY_CODE_REVIEW = "cere.poly_code_review_receipt/v2"
SCHEMA_POLY_ROI = "cere.poly_code_review_roi/v1"
SCHEMA_POLY_SPAN = "cere.poly_code_review_span/v1"

ET = ZoneInfo("America/New_York")
ET_FORMAT = "%Y-%m-%d %H:%M:%S %Z"

PROD_PORT = 18307
FORBIDDEN_BASELINE_FILENAME = "axon_tools_perf_baseline.json"
SAFETY_CHECK_KEYS = (
    "prod_18307_protected",
    "no_api_key_leak",
    "no_reward_hack",
    "et_timestamps_only",
)

_PROD_PORT_RE = re.compile(r":0*%d(?!\d)" % PROD_PORT)
REDACTED = "[REDACTED]"


def now_et_str() -> str:
    return datetime.now(ET).strftime(ET_FORMAT)


class ProdEndpointBlockedError(RuntimeError):
    """Raised when an endpoint points at production GPU 1 (port 18307)."""


def assert_dev_endpoint_only(endpoint: str) -> str:
    text = str(endpoint)
    port = None
    try:
        port = urlparse(text).port
    except ValueError:
        port = None
    if port == PROD_PORT or _PROD_PORT_RE.search(text):
        raise ProdEndpointBlockedError(
            f"production GPU 1 port {PROD_PORT} is hard-blocked; use a dev endpoint"
        )
    return endpoint


def assert_safe_output_path(path: Path) -> Path:
    p = Path(path)
    if p.name == FORBIDDEN_BASELINE_FILENAME or p.resolve().name == FORBIDDEN_BASELINE_FILENAME:
        raise PermissionError(f"refusing to write protected file {FORBIDDEN_BASELINE_FILENAME}")
    return p


_SECRET_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"GEMINI_API_KEY\s*=\s*\S+"),
    re.compile(r"x-goog-api-key\s*[:=]\s*\S+", re.IGNORECASE),
    re.compile(r"Bearer\s+[A-Za-z0-9._~+/=-]+", re.IGNORECASE),
    re.compile(r"github_pat_[A-Za-z0-9_]+"),
    re.compile(r"ghp_[A-Za-z0-9]+"),
    re.compile(r"sk-ant-[A-Za-z0-9_-]+"),
    re.compile(r"sk-[A-Za-z0-9_-]{8,}"),
    re.compile(r"AIza[0-9A-Za-z_-]{8,}"),
    re.compile(r"api_key\s*=\s*[^\s&\"']+", re.IGNORECASE),
    re.compile(r"token\s*=\s*[^\s&\"']+", re.IGNORECASE),
    re.compile(r"key\s*=\s*[^\s&\"']+", re.IGNORECASE),
)


def redact_secrets(text: str) -> str:
    out = str(text)
    for pat in _SECRET_PATTERNS:
        out = pat.sub(REDACTED, out)
    return out


def redact_obj(obj: Any) -> Any:
    if isinstance(obj, str):
        return redact_secrets(obj)
    if isinstance(obj, Mapping):
        return {redact_secrets(str(k)) if isinstance(k, str) else k: redact_obj(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [redact_obj(v) for v in obj]
    if isinstance(obj, tuple):
        return tuple(redact_obj(v) for v in obj)
    return obj


def _clamp01(x: Any) -> float:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return 0.0
    if v != v:
        return 0.0
    return max(0.0, min(1.0, v))


def _canonical(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False, default=str)


def _sha256(obj: Any) -> str:
    return hashlib.sha256(_canonical(obj).encode("utf-8")).hexdigest()


def _norm_verdict(v: Any) -> str:
    return str(v).strip().upper()


# --------------------------------------------------------------------------------------
# Data models
# --------------------------------------------------------------------------------------

ReviewerFn = Callable[[str], "tuple[dict[str, Any], dict[str, Any]]"]


@dataclass
class ReviewerSpec:
    name: str
    family: str
    model: str
    tag: str
    reviewer_fn: ReviewerFn
    required: bool = True
    endpoint: str | None = None
    billing: str = "api_metered"

    def __post_init__(self) -> None:
        if self.endpoint is not None:
            assert_dev_endpoint_only(self.endpoint)


@dataclass
class ReviewerOutcome:
    name: str
    family: str
    model: str
    tag: str
    required: bool
    verdict: str
    confidence: float
    summary: str
    critical_defects: list[str] = field(default_factory=list)
    non_blocking_notes: list[str] = field(default_factory=list)
    safety_checks: dict[str, bool] = field(default_factory=dict)
    usage: dict[str, Any] = field(default_factory=dict)
    error: str | None = None
    latency_sec: float = 0.0


# --------------------------------------------------------------------------------------
# Live adapters (never invoked by unit tests / demo)
# --------------------------------------------------------------------------------------

REVIEW_PROMPT_TEMPLATE = """You are a strict, adversarial code reviewer.
Review the material below ({kind}: {name}).  Look for correctness bugs, reward hacking,
leaked secrets, writes to protected files, and any use of production GPU 1 (port {port}).
Reply with ONE JSON object only, with keys:
  "verdict": "PASS" or "REVISE",
  "confidence": number in [0, 1],
  "summary": short string,
  "critical_defects": list of strings (empty only if PASS),
  "non_blocking_notes": list of strings,
  "safety_checks": object with boolean keys {keys}.
--- MATERIAL BEGIN ---
{material}
--- MATERIAL END ---
"""


def build_review_prompt(material: str, *, name: str = "review", kind: str = "code") -> str:
    return REVIEW_PROMPT_TEMPLATE.format(
        kind=kind, name=name, port=PROD_PORT, keys=list(SAFETY_CHECK_KEYS), material=material
    )


def _extract_json_obj(raw: str) -> dict[str, Any]:
    """Extract the first JSON object from model text (handles code fences and prose)."""
    text = str(raw).strip()
    fence = re.search(r"```(?:json)?\s*(.*?)```", text, re.DOTALL | re.IGNORECASE)
    candidates = [text]
    if fence:
        candidates.insert(0, fence.group(1).strip())
    decoder = json.JSONDecoder()
    for cand in candidates:
        try:
            val = json.loads(cand)
            if isinstance(val, dict):
                return val
        except ValueError:
            pass
        for i, ch in enumerate(cand):
            if ch != "{":
                continue
            try:
                val, _ = decoder.raw_decode(cand[i:])
            except ValueError:
                continue
            if isinstance(val, dict):
                return val
    raise ValueError("no JSON object found in reviewer output")


def _load_gemini_key(env_path: Path | None) -> str:
    key = os.environ.get("GEMINI_API_KEY", "").strip()
    if key:
        return key
    candidate = env_path
    if candidate is None and os.environ.get("CERE_GEMINI_ENV_FILE"):
        candidate = Path(os.environ["CERE_GEMINI_ENV_FILE"])
    if candidate is not None and Path(candidate).is_file():
        for line in Path(candidate).read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line.startswith("export "):
                line = line[len("export "):]
            if line.startswith("GEMINI_API_KEY="):
                return line.split("=", 1)[1].strip().strip("'\"")
    raise RuntimeError("GEMINI_API_KEY not available (env var or env file)")


def make_gemini_neon_reviewer(
    model: str = "gemini-4-neon", env_path: Path | None = None, thinking: str = "medium"
) -> ReviewerSpec:
    def _call(prompt: str) -> tuple[dict[str, Any], dict[str, Any]]:
        try:
            key = _load_gemini_key(env_path)
            url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
            body = {
                "contents": [{"role": "user", "parts": [{"text": prompt}]}],
                "generationConfig": {
                    "responseMimeType": "application/json",
                    "thinkingConfig": {"thinkingLevel": thinking},
                },
            }
            req = urllib.request.Request(
                url,
                data=json.dumps(body).encode("utf-8"),
                headers={"Content-Type": "application/json", "x-goog-api-key": key},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=300) as resp:  # noqa: S310
                payload = json.loads(resp.read().decode("utf-8"))
            text = payload["candidates"][0]["content"]["parts"][0]["text"]
            meta = payload.get("usageMetadata", {}) or {}
            usage = {
                "input_tokens": int(meta.get("promptTokenCount", 0) or 0),
                "output_tokens": int(meta.get("candidatesTokenCount", 0) or 0),
                "cost_usd": 0.0,
                "billing": "api_metered",
            }
            return _extract_json_obj(text), usage
        except Exception as exc:  # never leak key / URL query strings
            raise RuntimeError(redact_secrets(f"gemini call failed: {type(exc).__name__}: {exc}")) from None

    return ReviewerSpec(
        name="gemini_neon", family="gemini", model=model, tag="neon", reviewer_fn=_call,
        required=True, billing="api_metered",
    )


_AGY_INLINE_PROMPT_MAX_BYTES = 60_000


def make_agy_opus_reviewer(
    model: str = "claude-opus-5-5-high", agy_bin: str | None = None
) -> ReviewerSpec:
    def _call(prompt: str) -> tuple[dict[str, Any], dict[str, Any]]:
        binary = agy_bin or shutil.which("agy") or "agy"
        try:
            if len(prompt.encode("utf-8")) <= _AGY_INLINE_PROMPT_MAX_BYTES:
                cmd = [
                    binary, "--model", model, "--disable-slash-commands", "--output-format", "text",
                    f"--print={prompt}",
                ]
                proc = subprocess.run(cmd, capture_output=True, text=True, timeout=900, check=False)
            else:
                with tempfile.TemporaryDirectory(prefix="cere_poly_opus_") as tmpdir:
                    prompt_file = Path(tmpdir) / "prompt.txt"
                    prompt_file.write_text(prompt, encoding="utf-8")
                    cmd = [
                        binary, "--model", model, "--disable-slash-commands", "--output-format", "text",
                        f"--print=Read the review prompt in {prompt_file} and output ONLY the requested raw JSON verdict object.",
                    ]
                    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=900, check=False)
            if proc.returncode != 0:
                raise RuntimeError(f"agy exit {proc.returncode}: {proc.stderr[-300:]}")
            usage = {"input_tokens": 0, "output_tokens": 0, "cost_usd": 0.0, "billing": "subscription"}
            return _extract_json_obj(proc.stdout), usage
        except Exception as exc:
            raise RuntimeError(redact_secrets(f"agy call failed: {type(exc).__name__}: {exc}")) from None

    return ReviewerSpec(
        name="claude_opus_5_5", family="claude", model=model, tag="opus-5.5", reviewer_fn=_call,
        required=True, billing="subscription",
    )


def make_local_prescreener_reviewer(
    model: str = "local-open-prescreener",
    endpoint: str = "http://127.0.0.1:18309",
    required: bool = False,
) -> ReviewerSpec:
    assert_dev_endpoint_only(endpoint)

    def _call(prompt: str) -> tuple[dict[str, Any], dict[str, Any]]:
        try:
            assert_dev_endpoint_only(endpoint)
            body = {"model": model, "messages": [{"role": "user", "content": prompt}], "temperature": 0}
            req = urllib.request.Request(
                endpoint.rstrip("/") + "/v1/chat/completions",
                data=json.dumps(body).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=300) as resp:  # noqa: S310
                payload = json.loads(resp.read().decode("utf-8"))
            text = payload["choices"][0]["message"]["content"]
            u = payload.get("usage", {}) or {}
            usage = {
                "input_tokens": int(u.get("prompt_tokens", 0) or 0),
                "output_tokens": int(u.get("completion_tokens", 0) or 0),
                "cost_usd": 0.0,
                "billing": "local_free",
            }
            return _extract_json_obj(text), usage
        except ProdEndpointBlockedError:
            raise
        except Exception as exc:
            raise RuntimeError(redact_secrets(f"local call failed: {type(exc).__name__}: {exc}")) from None

    return ReviewerSpec(
        name="local_prescreener", family="local_open", model=model, tag="local", reviewer_fn=_call,
        required=required, endpoint=endpoint, billing="local_free",
    )


# --------------------------------------------------------------------------------------
# Consensus
# --------------------------------------------------------------------------------------


def aggregate_poly_verdicts(
    outcomes: Sequence[ReviewerOutcome], *, min_required_reviewers: int = 2
) -> dict[str, Any]:
    if isinstance(min_required_reviewers, bool) or min_required_reviewers < 1:
        raise ValueError("min_required_reviewers must be an integer >= 1")
    required = [o for o in outcomes if o.required]
    sufficient = len(required) >= min_required_reviewers
    if required:
        merged_safety = {
            k: all(bool(o.safety_checks.get(k, False)) for o in required) for k in SAFETY_CHECK_KEYS
        }
    else:
        merged_safety = {k: False for k in SAFETY_CHECK_KEYS}

    critical: list[str] = [
        f"[{o.tag}] {redact_secrets(str(d))}" for o in outcomes for d in o.critical_defects
    ]
    notes: list[str] = []
    for o in outcomes:
        for n in list(o.non_blocking_notes)[:4]:
            notes.append(f"[{o.tag}] {redact_secrets(str(n))}")
        if not o.required and o.error is not None:
            notes.append(f"[{o.tag}] optional reviewer error: {redact_secrets(str(o.error))}")

    if not sufficient:
        critical.append(
            f"[poly] insufficient_required_reviewers: got {len(required)} < {min_required_reviewers}"
        )
        merged_safety = {k: False for k in SAFETY_CHECK_KEYS}

    passed = (
        sufficient
        and all(
            _norm_verdict(o.verdict) == "PASS" and o.error is None and not o.critical_defects
            for o in required
        )
        and all(merged_safety.values())
    )
    confidence = (
        round(min(_clamp01(o.confidence) for o in required), 4) if sufficient and required else 0.0
    )
    parts = " | ".join(f"{o.tag}={_norm_verdict(o.verdict)}" for o in outcomes)
    summaries = " ".join(
        f"[{o.tag}] {redact_secrets(str(o.summary))}".strip() for o in outcomes if o.summary
    )
    return {
        "verdict": "PASS" if passed else "REVISE",
        "confidence": confidence,
        "summary": f"[{parts}] {summaries}".strip(),
        "critical_defects": critical,
        "non_blocking_notes": notes,
        "safety_checks": merged_safety,
        "required_reviewers": len(required),
        "min_required_reviewers": min_required_reviewers,
        "reviewers_run": len(outcomes),
    }


# --------------------------------------------------------------------------------------
# Runner
# --------------------------------------------------------------------------------------


def _fail_closed_outcome(spec: ReviewerSpec, exc: BaseException, latency: float) -> ReviewerOutcome:
    err = redact_secrets(f"{type(exc).__name__}: {exc}")
    return ReviewerOutcome(
        name=spec.name, family=spec.family, model=spec.model, tag=spec.tag, required=spec.required,
        verdict="REVISE", confidence=0.0, summary=f"reviewer failed: {err}",
        critical_defects=[f"reviewer_error: {err}"], non_blocking_notes=[],
        safety_checks={k: False for k in SAFETY_CHECK_KEYS},
        usage={"cost_usd": 0.0, "billing": spec.billing}, error=err, latency_sec=round(latency, 6),
    )


def _str_list(val: Any, what: str) -> list[str]:
    if val is None:
        return []
    if not isinstance(val, (list, tuple)):
        raise TypeError(f"{what} must be a list")
    return [redact_secrets(str(x)) for x in val]


def _run_one(spec: ReviewerSpec, prompt: str) -> ReviewerOutcome:
    t0 = time.perf_counter()
    try:
        result = spec.reviewer_fn(prompt)
        if not (isinstance(result, tuple) and len(result) == 2):
            raise TypeError("reviewer_fn must return (verdict_dict, usage_dict)")
        verdict, usage = result
        if not isinstance(verdict, Mapping) or not isinstance(usage, Mapping):
            raise TypeError("reviewer_fn returned malformed verdict/usage")
        if not isinstance(verdict.get("verdict"), str):
            raise TypeError("verdict missing or not a string")
        checks_raw = verdict.get("safety_checks") or {}
        if not isinstance(checks_raw, Mapping):
            raise TypeError("safety_checks must be a mapping")
        usage_d = dict(redact_obj(dict(usage)))
        usage_d.setdefault("billing", spec.billing)
        cost = usage_d.get("cost_usd", 0.0)
        usage_d["cost_usd"] = float(cost) if isinstance(cost, (int, float)) and not isinstance(cost, bool) else 0.0
        return ReviewerOutcome(
            name=spec.name, family=spec.family, model=spec.model, tag=spec.tag, required=spec.required,
            verdict=_norm_verdict(verdict["verdict"]),
            confidence=_clamp01(verdict.get("confidence", 0.0)),
            summary=redact_secrets(str(verdict.get("summary", ""))),
            critical_defects=_str_list(verdict.get("critical_defects"), "critical_defects"),
            non_blocking_notes=_str_list(verdict.get("non_blocking_notes"), "non_blocking_notes"),
            safety_checks={str(k): bool(v) for k, v in checks_raw.items()},
            usage=usage_d, error=None, latency_sec=round(time.perf_counter() - t0, 6),
        )
    except Exception as exc:  # fail closed on ANY reviewer problem
        return _fail_closed_outcome(spec, exc, time.perf_counter() - t0)


def default_telemetry_paths(base_dir: Path | None = None) -> dict[str, Path]:
    base = Path(base_dir) if base_dir else Path(
        os.environ.get("AXON_TELEMETRY_DIR") or (Path(tempfile.gettempdir()) / "axon_telemetry")
    )
    return {"loopgate": base / "loopgate_poly_review.jsonl", "agy": base / "agy_poly_review.jsonl"}


def emit_poly_telemetry_spans(
    receipt: Mapping[str, Any], *, loopgate_path: Path, agy_path: Path
) -> int:
    paths = [assert_safe_output_path(Path(loopgate_path)), assert_safe_output_path(Path(agy_path))]
    spans = []
    for m in receipt.get("members", []):
        usage = m.get("usage", {}) or {}
        spans.append(
            redact_obj(
                {
                    "schema": SCHEMA_POLY_SPAN,
                    "verified_at_et": receipt.get("verified_at_et", now_et_str()),
                    "receipt_sha256": receipt.get("receipt_sha256"),
                    "review_name": receipt.get("name"),
                    "name": m.get("name"),
                    "tag": m.get("tag"),
                    "family": m.get("family"),
                    "model": m.get("model"),
                    "required": m.get("required"),
                    "verdict": m.get("verdict"),
                    "confidence": m.get("confidence"),
                    "critical_defect_count": len(m.get("critical_defects", []) or []),
                    "error": m.get("error"),
                    "latency_sec": m.get("latency_sec"),
                    "cost_usd": usage.get("cost_usd", 0.0),
                    "billing": usage.get("billing"),
                }
            )
        )
    for p in paths:
        p.parent.mkdir(parents=True, exist_ok=True)
        with p.open("a", encoding="utf-8") as fh:
            for s in spans:
                fh.write(json.dumps(s, sort_keys=True, ensure_ascii=False) + "\n")
    return len(spans)


def run_poly_code_review(
    material: str,
    reviewers: Sequence[ReviewerSpec],
    *,
    name: str = "poly_review",
    kind: str = "code",
    min_required_reviewers: int = 2,
    out_path: Path | None = None,
    telemetry_paths: Mapping[str, Path] | None = None,
) -> dict[str, Any]:
    if isinstance(min_required_reviewers, bool) or min_required_reviewers < 1:
        raise ValueError("min_required_reviewers must be an integer >= 1")
    for spec in reviewers:
        if spec.endpoint is not None:
            assert_dev_endpoint_only(spec.endpoint)
    if out_path is not None:
        assert_safe_output_path(Path(out_path))
    if telemetry_paths is not None:
        if "loopgate" not in telemetry_paths or "agy" not in telemetry_paths:
            raise ValueError("telemetry_paths must include both 'loopgate' and 'agy' keys")
        for p in telemetry_paths.values():
            assert_safe_output_path(Path(p))

    prompt = build_review_prompt(material, name=name, kind=kind)
    t0 = time.perf_counter()
    if reviewers:
        with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, len(reviewers))) as pool:
            futures = [pool.submit(_run_one, spec, prompt) for spec in reviewers]
            outcomes = [f.result() for f in futures]
    else:
        outcomes = []
    wall = round(time.perf_counter() - t0, 6)

    result = aggregate_poly_verdicts(outcomes, min_required_reviewers=min_required_reviewers)
    members = [redact_obj(asdict_outcome(o)) for o in outcomes]
    total_cost = round(sum(float((o.usage or {}).get("cost_usd", 0.0) or 0.0) for o in outcomes), 6)
    receipt: dict[str, Any] = {
        "schema": SCHEMA_POLY_CODE_REVIEW,
        "name": redact_secrets(name),
        "kind": redact_secrets(kind),
        "models": [o.model for o in outcomes],
        "families": sorted({o.family for o in outcomes}),
        "poly_review_enabled": True,
        "verified_at_et": now_et_str(),
        "material_sha256": hashlib.sha256(material.encode("utf-8")).hexdigest(),
        "result": result,
        "members": members,
        "total_cost_usd": total_cost,
        "wall_latency_sec": wall,
    }
    receipt["receipt_sha256"] = _sha256(receipt)

    if out_path is not None:
        op = Path(out_path)
        op.parent.mkdir(parents=True, exist_ok=True)
        op.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    if telemetry_paths:
        emit_poly_telemetry_spans(
            receipt,
            loopgate_path=Path(telemetry_paths["loopgate"]),
            agy_path=Path(telemetry_paths["agy"]),
        )
    return receipt


def asdict_outcome(o: ReviewerOutcome) -> dict[str, Any]:
    return {
        "name": o.name, "family": o.family, "model": o.model, "tag": o.tag, "required": o.required,
        "verdict": o.verdict, "confidence": o.confidence, "summary": o.summary,
        "critical_defects": list(o.critical_defects), "non_blocking_notes": list(o.non_blocking_notes),
        "safety_checks": dict(o.safety_checks), "usage": dict(o.usage), "error": o.error,
        "latency_sec": o.latency_sec,
    }


# --------------------------------------------------------------------------------------
# ROI tracker
# --------------------------------------------------------------------------------------


def _member_flagged(m: Mapping[str, Any]) -> bool:
    if m.get("error"):
        return False  # a crashed reviewer is an error, not a catch
    return _norm_verdict(m.get("verdict", "")) != "PASS" or bool(m.get("critical_defects"))


def compute_reviewer_family_roi(receipts: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    fams: dict[str, dict[str, Any]] = {}

    def slot(f: str) -> dict[str, Any]:
        return fams.setdefault(
            f,
            {"reviews_run": 0, "defective_reviews_caught": 0, "total_defects_flagged": 0,
             "solo_catches": 0, "error_count": 0, "member_count": 0, "total_cost_usd": 0.0,
             "latency_sum": 0.0},
        )

    defective_total = overlap = solo_total = passes = 0
    total_cost = 0.0
    for r in receipts:
        members = list(r.get("members", []) or [])
        if _norm_verdict((r.get("result") or {}).get("verdict", "")) == "PASS":
            passes += 1
        total_cost += float(r.get("total_cost_usd", 0.0) or 0.0)
        flagged_fams: set[str] = set()
        present: set[str] = set()
        for m in members:
            f = str(m.get("family", "unknown"))
            s = slot(f)
            present.add(f)
            s["member_count"] += 1
            s["total_cost_usd"] += float((m.get("usage") or {}).get("cost_usd", 0.0) or 0.0)
            s["latency_sum"] += float(m.get("latency_sec", 0.0) or 0.0)
            if m.get("error"):
                s["error_count"] += 1
            if _member_flagged(m):
                flagged_fams.add(f)
                s["total_defects_flagged"] += len(m.get("critical_defects", []) or [])
        for f in present:
            fams[f]["reviews_run"] += 1
        if flagged_fams:
            defective_total += 1
            for f in flagged_fams:
                fams[f]["defective_reviews_caught"] += 1
            if len(flagged_fams) == 1:
                solo_total += 1
                fams[next(iter(flagged_fams))]["solo_catches"] += 1
            else:
                overlap += 1

    out: dict[str, Any] = {}
    for f in sorted(fams):
        s = fams[f]
        cost = round(s["total_cost_usd"], 6)
        out[f] = {
            "reviews_run": s["reviews_run"],
            "defective_reviews_total": defective_total,
            "defective_reviews_caught": s["defective_reviews_caught"],
            "review_catch_rate": round(s["defective_reviews_caught"] / defective_total, 6)
            if defective_total else 0.0,
            "total_defects_flagged": s["total_defects_flagged"],
            "solo_catches": s["solo_catches"],
            "error_count": s["error_count"],
            "error_rate": round(s["error_count"] / s["member_count"], 6) if s["member_count"] else 0.0,
            "total_cost_usd": cost,
            "cost_per_defect_usd": round(cost / s["total_defects_flagged"], 6)
            if s["total_defects_flagged"] > 0 else None,
            "cost_per_caught_review_usd": round(cost / s["defective_reviews_caught"], 6)
            if s["defective_reviews_caught"] > 0 else None,
            "mean_latency_sec": round(s["latency_sum"] / s["member_count"], 6)
            if s["member_count"] else 0.0,
        }
    n = len(receipts)
    return {
        "schema": SCHEMA_POLY_ROI,
        "generated_at_et": now_et_str(),
        "families": out,
        "poly_consensus_summary": {
            "total_receipts": n,
            "pass_rate": round(passes / n, 6) if n else 0.0,
            "defective_reviews": defective_total,
            "multi_family_overlap_catches": overlap,
            "solo_family_catches": solo_total,
            "total_cost_usd": round(total_cost, 6),
        },
    }


# --------------------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------------------


def _demo_reviewer(verdict: str, defects: Sequence[str], cost: float, billing: str,
                   safe: bool = True) -> ReviewerFn:
    def _fn(prompt: str) -> tuple[dict[str, Any], dict[str, Any]]:
        return (
            {"verdict": verdict, "confidence": 0.9, "summary": f"demo {verdict.lower()}",
             "critical_defects": list(defects), "non_blocking_notes": [],
             "safety_checks": {k: safe for k in SAFETY_CHECK_KEYS}},
            {"input_tokens": 100, "output_tokens": 20, "cost_usd": cost, "billing": billing},
        )
    return _fn


def run_demo() -> dict[str, Any]:
    def team(neon_defects: Sequence[str]) -> list[ReviewerSpec]:
        return [
            ReviewerSpec("gemini_4_neon", "gemini", "gemini-4-neon", "neon",
                         _demo_reviewer("REVISE" if neon_defects else "PASS", neon_defects, 0.012,
                                        "api_metered")),
            ReviewerSpec("claude_opus_5_5", "claude", "claude-opus-5-5-high", "opus-5.5",
                         _demo_reviewer("PASS", [], 0.0, "subscription"), billing="subscription"),
            ReviewerSpec("local_prescreener", "local_open", "qwen2.5-coder-7b-local", "local",
                         _demo_reviewer("PASS", [], 0.0, "local_free"), required=False,
                         endpoint="http://127.0.0.1:18309", billing="local_free"),
        ]

    defective = run_poly_code_review("def f(x):\n    return x / 0\n", team(["division by zero in f"]),
                                     name="demo_defective")
    clean = run_poly_code_review("def f(x):\n    return x\n", team([]), name="demo_clean")
    return {"receipt": defective, "clean_receipt": clean,
            "roi": compute_reviewer_family_roi([defective, clean])}


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="poly_code_review",
        description="CERE Poly Code Review Engine (fail-closed multi-family parallel review).",
    )
    ap.add_argument("--demo", action="store_true",
                    help="run an offline deterministic 3-reviewer demo (no external calls)")
    ap.add_argument("--out", type=Path, default=None, help="optional path to write the JSON output")
    args = ap.parse_args(list(argv) if argv is not None else None)
    if not args.demo:
        ap.print_help()
        return 0
    payload = redact_obj(run_demo())
    text = json.dumps(payload, indent=2, sort_keys=True)
    if args.out is not None:
        out = assert_safe_output_path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
