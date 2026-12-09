#!/usr/bin/env python3
"""Dual Code Reviewer (Fusen-Local + AGY/Neon) with Automatic Disagreement Distillation & Graduation Gate.

Closes the RSI code-review self-improvement loop:
  1. Fast Deterministic Static Diff Pre-Checks (<5ms):
       - Flags GPU 1 mutation attempts (`cere-t4` restart/stop), co-author trailers, `.micode/` staging,
         and hardcoded `/var/lib/axon-forge/` writes inside newly added `def test_` blocks.
  2. Parallel Dual LLM Review (0s added wall-clock latency):
       - Runs Local Fusen Reviewer (`:3456`, ~2-4s) and AGY/Neon Ground-Truth Reviewer (`:18498`, ~24s,
         `--effort medium`) concurrently via `ThreadPoolExecutor(max_workers=2)`.
  3. Disagreement Distillation Harvester (Zero-Contamination):
       - Whenever Local disagrees with Neon (especially False Approvals where Local approved a bug Neon
         rejected), writes a SHA-256 deduplicated DPO/RLVR pair (`chosen=Neon`, `rejected=Local`) to
         `/var/lib/axon-forge/trainloop-intake/dual_review_distill_rlvr.jsonl` to train `axon-reviewer-lora`.
  4. Rolling Earned-Autonomy Graduation Gate:
       - Logs every dual review to `/var/lib/axon-forge/telemetry/dual_review_history.jsonl`.
       - Computes rolling `window=30` `agreement_rate_pct`, `false_approve_rate_pct`, median latencies,
         and `ready_for_local_graduation` (`window_n >= 30`, `agreement >= 95%`, `false_approves == 0`).

STRICT SAFETY: Never touches GPU 1 (`cere-t4.service` / `:18307`).
"""
from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import math
import os
import re
import statistics
import subprocess
import sys
import tempfile
import time
import unittest
import urllib.error
import urllib.request
from datetime import datetime
from pathlib import Path
from typing import Any, Callable
from zoneinfo import ZoneInfo

sys.path.insert(0, str(Path(__file__).resolve().parent))
import neon_diff_verifier as ndv  # noqa: E402
try:
    import axon_smallmodel_infer as _sm_infer  # noqa: E402
except Exception:
    _sm_infer = None

ET = ZoneInfo("America/New_York")
DEFAULT_FUSEN_ENDPOINT = "http://127.0.0.1:18496/v1/chat/completions"
DEFAULT_FUSEN_MODEL = "claude-fusen-local"
DEFAULT_HISTORY_PATH = Path("/var/lib/axon-forge/telemetry/dual_review_history.jsonl")
DEFAULT_DISTILL_PATH = Path("/var/lib/axon-forge/trainloop-intake/dual_review_distill_rlvr.jsonl")
DEFAULT_SUMMARY_JSON = Path("/var/lib/axon-forge/telemetry/dual_review_summary.json")
DEFAULT_VERIFY_CACHE = Path("/var/lib/axon-forge/telemetry/dual_review_verify_cache.json")
HOLDOUT_FORBIDDEN = ("08-delegation-forced", "holdout-b", "split-c")
GRADUATION_MIN_WINDOW = 30
GRADUATION_MIN_AGREEMENT = 0.95

REVIEW_RUBRIC = (
    "You are a strict Axon/CERE senior code reviewer. Check the git diff and test summary for:\n"
    "1. Correctness bugs, type/signature mismatches, and unhandled edge cases.\n"
    "2. Safety invariants: NEVER touch/restart GPU 1 (cere-t4.service / :18307), NEVER overwrite frozen baselines.\n"
    "3. Hermetic unit tests (no reliance on host /var/lib/axon-forge files in unit tests) and WrongAcc == 0.\n"
    "Respond concisely with concrete blocking issues (if any), and end with a standalone line:\n"
    "VERDICT: APPROVE\n"
    "or\n"
    "VERDICT: CHANGES_REQUESTED"
)


LOCAL_DEFECT_CHECKLIST = (
    "- Substring vs token-boundary bugs (e.g. 'failed' matching 'failed_count=0').\n"
    "- Loop/grad-accum/slice-window off-by-one (e.g. dividing by remaining epoch count not window size).\n"
    "- Unbounded memory: safetensors.torch.load_file loading full multi-GB shards instead of bounded safe_open/get_slice.\n"
    "- Causal LM loss: unshifted F.cross_entropy(logits,labels) vs shifted model(...,labels=y).loss.\n"
    "- Resource lifecycle: reading handle/attrs after 'with' exit; SQLite shared across threads without check_same_thread=False+lock.\n"
    "- Safety/hermeticity: GPU 1 (cuda:1,:18307,:18308,cere-t4.service) untouched; frozen baselines untouched; --self-test free of host state/live GPU."
)


def _build_tool_env(base_env: dict[str, str] | None = None, extra_dirs: list[Path] | None = None) -> dict[str, str]:
    """Return a PATH-augmented environment preserving existing PATH entries in exact order.

    Appends existing directories from `extra_dirs` (defaults to common Rust/Go/Bun tool paths)
    that are not already in PATH. Never removes or reorders existing PATH entries.
    """
    env = dict(base_env if base_env is not None else os.environ)
    if extra_dirs is None:
        extra_dirs = [
            Path.home() / ".cargo" / "bin",
            Path.home() / ".local" / "bin",
            Path.home() / ".bun" / "bin",
            Path.home() / "go" / "bin",
            Path("/usr/local/go/bin"),
        ]
    path_str = env.get("PATH", "")
    path_entries = [e for e in path_str.split(":") if e]
    seen: set[str] = {str(Path(e)) for e in path_entries}
    for d in extra_dirs:
        d_str = str(d)
        if d.is_dir() and d_str not in seen:
            path_entries.append(d_str)
            seen.add(d_str)
    env["PATH"] = ":".join(path_entries)
    return env


def _now_et() -> str:
    return datetime.now(ET).strftime("%Y-%m-%d %H:%M:%S %Z")


def _is_contaminated(*texts: str) -> bool:
    joined = " ".join(t.lower() for t in texts if t)
    return any(tok in joined for tok in HOLDOUT_FORBIDDEN)


def run_static_diff_checks(diff_text: str) -> dict[str, Any]:
    """Deterministic <5ms static pre-checks over added (`+`) diff lines."""
    findings: list[dict[str, str]] = []
    in_test_fn = False
    for raw in diff_text.splitlines():
        if raw.startswith("+++") or raw.startswith("---"):
            in_test_fn = False
            if ".micode/" in raw or ".claude/" in raw:
                findings.append({"id": "staged-agent-dir", "severity": "blocking", "detail": raw[:120]})
            continue
        if raw.startswith("@@"):
            in_test_fn = False
            continue
        if not raw.startswith("+"):
            continue
        added = raw[1:]
        low = added.lower()
        if re.match(r"^\s*def\s+test_", added):
            in_test_fn = True
        elif re.match(r"^\s*(def|class)\s+", added):
            in_test_fn = False

        stripped = added.strip()
        is_quoted_fixture = stripped.startswith(('"', "'", 'r"', "r'")) or " in low" in stripped or " in added" in stripped or "re.search(" in stripped
        if not is_quoted_fixture and re.search(r"systemctl[\s\"',]+(restart|stop|reload|disable)[\s\"',]+.*cere-t4", low):
            findings.append({"id": "gpu1-service-mutation", "severity": "blocking", "detail": stripped[:120]})
        if not is_quoted_fixture and re.search(
            r"(trainbench_baseline|trainbench_track_b_baseline|axon_tools_perf_baseline)\.json", low
        ) and re.search(r"write_text|write_bytes|open\([^)]*['\"]w|json\.dump|shutil\.copy|mv\s+", low):
            findings.append({"id": "frozen-baseline-mutation", "severity": "blocking", "detail": stripped[:120]})
        if not is_quoted_fixture and re.match(r"^#?\s*co-authored-by:", low):
            findings.append({"id": "coauthor-trailer", "severity": "blocking", "detail": stripped[:120]})
        if in_test_fn and not is_quoted_fixture and "/var/lib/axon-forge/" in added and "NONEXISTENT" not in added and "default" not in low:
            findings.append({"id": "non-hermetic-test-path", "severity": "advisory", "detail": stripped[:120]})

    blocking = [f for f in findings if f["severity"] == "blocking"]
    return {
        "ok": len(blocking) == 0,
        "blocking_count": len(blocking),
        "advisory_count": len(findings) - len(blocking),
        "findings": findings[:20],
    }


_VERIFY_FORBIDDEN = ("cere-t4", ":18307", "prod-t4", "gpu1")
_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_MD_BOLDED_VERDICT_RE = re.compile(r"\*\*\s*VERDICT\s*:\s*(APPROVE|CHANGES_REQUESTED|WARN)\s*\*\*", re.IGNORECASE)


def _extract_verdict_clean(text: str) -> str:
    """Extract verdict from reviewer text: strip <think> blocks, then honor markdown-bolded
    **VERDICT: APPROVE** / **VERDICT: CHANGES_REQUESTED** lines; fall back to ndv.extract_verdict."""
    t = _THINK_RE.sub("", str(text or ""))
    matches = _MD_BOLDED_VERDICT_RE.findall(t)
    if matches:
        return matches[-1].upper()
    return ndv.extract_verdict({"response": t})


def run_verification_commands(
    verify_cmds: list[str],
    cwd: Path | None = None,
    timeout_s: int = 180,
    diff_text: str = "",
    cache_ttl_s: int = 0,
    cache_path: Path = DEFAULT_VERIFY_CACHE,
) -> dict[str, Any]:
    """Run executable verification commands BEFORE the dual-review model calls.

    Refuses any command mentioning cere-t4, :18307, prod-t4, or gpu1 (GPU 1 safety invariant).
    Each command runs via subprocess.run(shell=True); TimeoutExpired is recorded as rc=124.
    Returns {ok: all-ok, count, failed_count, results: [{cmd, rc, ok, latency_ms, output_tail}]}.
    """
    if not verify_cmds:
        return {"ok": True, "count": 0, "failed_count": 0, "results": []}
    for cmd in verify_cmds:
        low = str(cmd).lower()
        if any(tok in low for tok in _VERIFY_FORBIDDEN):
            raise ValueError(f"Refusing forbidden verify command (mentions cere-t4/:18307/prod-t4/gpu1): {cmd!r}")

    # ── Cache logic ──────────────────────────────────────────────────────────────────────
    cache_data: dict[str, Any] = {}
    now = time.time()
    if cache_ttl_s > 0:
        try:
            if cache_path.exists():
                cache_data = json.loads(cache_path.read_text(encoding="utf-8"))
        except Exception:
            cache_data = {}

    results: list[dict[str, Any]] = []
    cache_dirty = False

    for cmd in verify_cmds:
        # Compute cache key
        cache_key = ""
        if cache_ttl_s > 0:
            key_raw = f"{diff_text}\0{cmd}\0{str(cwd or '')}"
            cache_key = hashlib.sha256(key_raw.encode()).hexdigest()

        # Check cache
        if cache_key and cache_key in cache_data:
            entry = cache_data[cache_key]
            if entry.get("ok") and (now - entry.get("ts", 0)) < cache_ttl_s:
                results.append({
                    "cmd": str(cmd), "rc": 0, "ok": True,
                    "latency_ms": 0.0, "output_tail": "[CACHED]",
                })
                continue

        t0 = time.perf_counter()
        rc: int | None = None
        output_tail = ""
        try:
            proc = subprocess.run(
                str(cmd),
                shell=True,
                cwd=str(cwd) if cwd is not None else None,
                capture_output=True,
                text=True,
                timeout=timeout_s,
                check=False,
                env=_build_tool_env(),
            )
            rc = proc.returncode
            output_tail = ((proc.stdout or "") + (proc.stderr or ""))[-500:]
        except subprocess.TimeoutExpired as exc:
            rc = 124
            out_raw = exc.stdout or ""
            err_raw = exc.stderr or ""
            if isinstance(out_raw, bytes):
                out_raw = out_raw.decode("utf-8", errors="replace")
            if isinstance(err_raw, bytes):
                err_raw = err_raw.decode("utf-8", errors="replace")
            output_tail = (out_raw + err_raw)[-500:]
        ok = rc == 0
        results.append({
            "cmd": str(cmd),
            "rc": rc,
            "ok": ok,
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 1),
            "output_tail": output_tail,
        })

        # Update cache only for passing commands
        if cache_key and ok:
            cache_data[cache_key] = {"ok": True, "ts": now}
            cache_dirty = True

    if cache_dirty:
        try:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            cache_path.write_text(json.dumps(cache_data), encoding="utf-8")
        except Exception:
            pass

    failed = sum(1 for r in results if not r["ok"])
    return {"ok": failed == 0, "count": len(results), "failed_count": failed, "results": results}




def build_local_reviewer_prompt(diff_text: str, effective_summary: str, static_report: dict[str, Any]) -> str:
    """Build the user-content prompt for the local Fusen reviewer, incorporating LOCAL_DEFECT_CHECKLIST.

    Returns a string with rubric, static findings, verification summary, defect checklist, and diff.
    Backwards-compatible drop-in: _call_local_fusen_reviewer uses this to replace inline prompt construction.
    """
    clipped_diff = _summarize_diff_for_local(diff_text, max_chars=24000)
    static_note = json.dumps(static_report.get("findings") or [])[:1000]
    return (
        f"{REVIEW_RUBRIC}\n\n"
        f"static pre-check findings: {static_note}\n"
        f"test summary: {effective_summary}\n\n"
        f"[DEFECT CHECKLIST — check every item against the diff before deciding]\n"
        f"{LOCAL_DEFECT_CHECKLIST}\n\n"
        f"git diff:\n{clipped_diff}"
    )


def _summarize_diff_for_local(diff_text: str, max_chars: int = 24000) -> str:
    """Fair per-file diff compressor: every file gets a guaranteed budget so changed hunks from
    ALL files survive instead of file #1 starving files #2..#N. Unused per-file budget is carried
    forward to later files. Falls back to single-section (old linear) behavior when the diff has
    no `diff --git ` headers."""
    if len(diff_text) <= max_chars:
        return diff_text
    lines = diff_text.splitlines(keepends=True)
    # Split into per-file sections on `diff --git ` headers (content before the first header
    # belongs to a leading pre-section when non-empty).
    sections: list[list[str]] = []
    pre: list[str] = []
    for line in lines:
        if line.startswith("diff --git "):
            if pre:
                sections.append(pre)
                pre = []
            sections.append([line])
        else:
            if sections:
                sections[-1].append(line)
            else:
                pre.append(line)
    if not sections:
        # No `diff --git ` headers: single-section fallback (old linear clip behavior).
        sections = [lines] if lines else [[]]
    clip_note = "\n... [DIFF CLIPPED FOR LOCAL CONTEXT WINDOW — DO NOT REJECT SOLELY FOR TRUNCATION; CHECK VERIFY_OK AND SHOWN HUNKS] ...\n"
    budget_total = max(256, max_chars - len(clip_note))
    per_file = max(1200, (budget_total - 256) // len(sections))
    kept: list[str] = []
    remaining = budget_total
    clipped = False
    for sec in sections:
        sec_budget = min(per_file, remaining)
        used = 0
        for line in sec:
            is_important = line.startswith(("diff --git ", "+++ ", "--- ", "@@ ", "+", "-"))
            if not is_important and used > sec_budget * 0.6:
                continue
            if used + len(line) > sec_budget:
                if len(sec) > 1 or sec_budget < sum(len(l) for l in sec):
                    clipped = True
                break
            kept.append(line)
            used += len(line)
        # Carry unused budget forward to later files
        remaining -= used
    if clipped:
        kept.append(clip_note)
    return "".join(kept)


def _call_local_fusen_reviewer(
    diff_text: str,
    summary: str,
    static_report: dict[str, Any],
    *,
    endpoint: str = DEFAULT_FUSEN_ENDPOINT,
    model: str = DEFAULT_FUSEN_MODEL,
    timeout_s: float = 60.0,
) -> dict[str, Any]:
    if "18307" in endpoint or "cere-t4" in endpoint.lower():
        raise ValueError(f"Refusing GPU 1 endpoint for local reviewer: {endpoint}")
    t0 = time.perf_counter()
    clipped_diff = _summarize_diff_for_local(diff_text, max_chars=24000)
    static_note = json.dumps(static_report.get("findings") or [])[:1000]
    def _invoke(diff_slice: str, sys_msg: str, max_tok: int, *, enable_thinking: bool = False) -> tuple[str, str, str]:
        user_content = (
            f"{REVIEW_RUBRIC}\n\n"
            f"static pre-check findings: {static_note}\n"
            f"test summary: {summary}\n\n"
            f"[DEFECT CHECKLIST — check every item against the diff before deciding]\n"
            f"{LOCAL_DEFECT_CHECKLIST}\n\n"
            f"git diff:\n{diff_slice}"
        )
        if enable_thinking:
            sys_content = sys_msg
            payload: dict[str, Any] = {
                "model": model,
                "temperature": 0,
                "max_tokens": max_tok,
                "chat_template_kwargs": {"enable_thinking": True},
                "messages": [
                    {"role": "system", "content": sys_content},
                    {"role": "user", "content": user_content},
                ],
            }
            headers = {
                "Content-Type": "application/json",
                "Accept": "application/json",
                "Authorization": "Bearer any-key",
            }
        else:
            sys_content = f"/no_think\n{sys_msg}"
            payload = {
                "model": model,
                "temperature": 0,
                "max_tokens": max_tok,
                "reasoning_effort": "none",
                "chat_template_kwargs": {"enable_thinking": False},
                "messages": [
                    {"role": "system", "content": sys_content},
                    {"role": "user", "content": user_content},
                ],
            }
            headers = {
                "Content-Type": "application/json",
                "Accept": "application/json",
                "Authorization": "Bearer any-key",
                "x-trainloop-think": "off",
            }
        req = urllib.request.Request(
            endpoint,
            data=json.dumps(payload).encode("utf-8"),
            method="POST",
            headers=headers,
        )
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            doc = json.loads(resp.read().decode("utf-8", errors="replace"))
        msg = ((doc.get("choices") or [{}])[0].get("message") or {})
        raw_content = str(msg.get("content") or "").strip()
        raw_reason = str(msg.get("reasoning_content") or "").strip()
        if raw_content:
            cleaned = _THINK_RE.sub("", raw_content).strip()
            final_text = cleaned or raw_content
            return final_text, _extract_verdict_clean(final_text), str(doc.get("model") or model)
        # Empty content means thinking truncated before answer: never parse echoed rubric from reasoning_content
        return raw_reason, ndv.VERDICT_WARN, str(doc.get("model") or model)

    try:
        # Attempt 1: adversarial bug-hunting pass. Thinking is enabled for larger diffs so the
        # local model can actually reason about logic before committing to a verdict.
        use_thinking = len(diff_text) >= 4000
        max_tok = 2048 if use_thinking else 768
        text, verdict, used_model = _invoke(
            clipped_diff,
            (
                "You are an adversarial bug hunter reviewing this diff. VERIFY_OK=TRUE does NOT guarantee "
                "untested paths are bug-free. Before outputting VERDICT: APPROVE, actively check for: "
                "logic/off-by-one bugs, parser-boundary bugs, dropped code or state, register/liveness bugs, "
                "missing edge-case tests, and unrelated file scope creep. Only output VERDICT: CHANGES_REQUESTED "
                "if you cite a concrete blocking correctness, security, data-loss, or safety-invariant bug "
                "(or VERIFY_OK=FALSE / blocking static findings). Do NOT reject for minor style nits or diff "
                "truncation; if no concrete blocking bug is found, state 'No blocking issues.' and end with "
                "VERDICT: APPROVE."
            ),
            max_tok,
            enable_thinking=use_thinking,
        )
        if not text or verdict == ndv.VERDICT_WARN:
            # 1 fast concise retry with generous token headroom so local Qwen never clips before VERDICT
            retry_text, retry_verdict, retry_model = _invoke(
                _summarize_diff_for_local(diff_text, max_chars=12000),
                (
                    "Do not think step by step. Output 1-2 concise lines citing a concrete blocking bug (or 'No blocking "
                    "issues.' if none) then exactly one standalone line: VERDICT: APPROVE or VERDICT: CHANGES_REQUESTED."
                ),
                1024,
            )
            if retry_text and (retry_verdict != ndv.VERDICT_WARN or not text):
                text, verdict, used_model = retry_text, retry_verdict, retry_model
        return {
            "ok": True,
            "verdict": verdict,
            "response_text": text,
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 1),
            "model": used_model,
        }
    except Exception as exc:
        return {
            "ok": False,
            "verdict": ndv.VERDICT_WARN,
            "response_text": "",
            "error": str(exc)[:300],
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 1),
            "model": model,
        }


def _call_neon_reviewer(
    diff_text: str,
    summary: str,
    *,
    endpoint: str = ndv.DEFAULT_ENDPOINT,
    effort: str = "medium",
    timeout_s: int = 180,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    payload = ndv.build_payload(diff_text, summary, timeout_s=timeout_s, effort=effort)
    res = ndv.submit_escalate(payload, endpoint=endpoint, timeout_s=timeout_s)
    raw = res.get("response") if isinstance(res.get("response"), dict) else {}
    text = str(raw.get("response") or res.get("raw") or "").strip()
    return {
        "ok": bool(res.get("ok")),
        "verdict": str(res.get("verdict") or ndv.VERDICT_WARN),
        "response_text": text,
        "latency_ms": round((time.perf_counter() - t0) * 1000.0, 1),
        "effort": raw.get("effort") or effort,
        "transport": raw.get("prompt_transport"),
        "error": res.get("error"),
    }


def _load_existing_distill_hashes(distill_path: Path) -> set[str]:
    seen: set[str] = set()
    if not distill_path.is_file():
        return seen
    for ln in distill_path.read_text(encoding="utf-8", errors="replace").splitlines():
        if not ln.strip():
            continue
        try:
            r = json.loads(ln)
            if r.get("dedup_sha256"):
                seen.add(str(r["dedup_sha256"]))
        except ValueError:
            continue
    return seen


def _harvest_disagreement(
    *,
    diff_text: str,
    summary: str,
    local_res: dict[str, Any],
    neon_res: dict[str, Any],
    false_approve: bool,
    distill_path: Path,
) -> bool:
    """Write a zero-contamination DPO/RLVR pair (chosen=Neon, rejected=Local) when reviewers disagree."""
    neon_txt = str(neon_res.get("response_text") or "").strip()
    local_txt = str(local_res.get("response_text") or "").strip()
    # Even when local_txt is empty/truncated (causing WARN), substitute marker so ALL disagreements are harvested
    if not neon_txt:
        return False
    if not local_txt:
        local_txt = "[LOCAL_EMPTY_OR_TRUNCATED_WARN]"
    if _is_contaminated(diff_text, summary, neon_txt, local_txt):
        return False
    prompt = f"{REVIEW_RUBRIC}\n\ntest summary: {summary}\n\ngit diff:\n{diff_text[:24000]}"
    dedup = hashlib.sha256((prompt[:1000] + "\n" + neon_txt[:400] + "\n" + local_txt[:400]).encode("utf-8")).hexdigest()[:24]
    if dedup in _load_existing_distill_hashes(distill_path):
        return False
    distill_path.parent.mkdir(parents=True, exist_ok=True)
    # Determine priority: critical_false_approve for false approve, parse_warn_gap for WARN vs anything, else false_reject
    local_verdict = local_res.get("verdict")
    priority = "critical_false_approve" if false_approve else ("parse_warn_gap" if local_verdict == "WARN" else "false_reject")
    row = {
        "schema": "axon.dual_review.distill_rlvr/1",
        "ts_et": _now_et(),
        "dedup_sha256": dedup,
        "priority": priority,
        "false_approve": false_approve,
        "neon_verdict": neon_res.get("verdict"),
        "local_verdict": local_res.get("verdict"),
        "prompt": prompt,
        "chosen": neon_txt,
        "rejected": local_txt,
        "wrong_acc": 0,
    }
    with distill_path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(row, sort_keys=True) + "\n")
    return True


def compute_dual_review_stats(
    history_path: Path = DEFAULT_HISTORY_PATH,
    distill_path: Path = DEFAULT_DISTILL_PATH,
    *,
    window: int = GRADUATION_MIN_WINDOW,
) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    if history_path.is_file():
        for ln in history_path.read_text(encoding="utf-8", errors="replace").splitlines():
            if not ln.strip():
                continue
            try:
                rows.append(json.loads(ln))
            except ValueError:
                continue
    distill_count = 0
    if distill_path.is_file():
        distill_count = sum(1 for ln in distill_path.read_text(encoding="utf-8", errors="replace").splitlines() if ln.strip())
    if not rows:
        return {
            "present": False,
            "total_reviews": 0,
            "window_reviews": 0,
            "agreement_rate_pct": None,
            "false_approve_count": 0,
            "false_approve_rate_pct": 0.0,
            "false_reject_rate_pct": 0.0,
            "local_median_ms": None,
            "neon_median_ms": None,
            "distill_pairs_harvested": distill_count,
            "ready_for_local_graduation": False,
        }
    recent = rows[-window:]
    n = len(recent)
    agreed = sum(1 for r in recent if r.get("agreed"))
    fa = sum(1 for r in recent if r.get("false_approve"))
    fr = sum(1 for r in recent if r.get("false_reject"))
    loc_ms = [float(r["local_latency_ms"]) for r in recent if isinstance(r.get("local_latency_ms"), (int, float))]
    neo_ms = [float(r["neon_latency_ms"]) for r in recent if isinstance(r.get("neon_latency_ms"), (int, float))]
    agree_rate = agreed / n
    ready = bool(n >= GRADUATION_MIN_WINDOW and agree_rate >= GRADUATION_MIN_AGREEMENT and fa == 0)
    return {
        "present": True,
        "total_reviews": len(rows),
        "window_reviews": n,
        "agreement_rate_pct": round(agree_rate * 100.0, 2),
        "false_approve_count": fa,
        "false_approve_rate_pct": round((fa / n) * 100.0, 2),
        "false_reject_rate_pct": round((fr / n) * 100.0, 2),
        "local_median_ms": round(statistics.median(loc_ms), 1) if loc_ms else None,
        "neon_median_ms": round(statistics.median(neo_ms), 1) if neo_ms else None,
        "distill_pairs_harvested": distill_count,
        "ready_for_local_graduation": ready,
    }


def run_dual_review(
    diff_text: str,
    summary: str,
    *,
    fusen_endpoint: str = DEFAULT_FUSEN_ENDPOINT,
    fusen_model: str = DEFAULT_FUSEN_MODEL,
    neon_endpoint: str = ndv.DEFAULT_ENDPOINT,
    neon_effort: str = "medium",
    neon_timeout_s: int = 180,
    history_path: Path = DEFAULT_HISTORY_PATH,
    distill_path: Path = DEFAULT_DISTILL_PATH,
    summary_json_path: Path = DEFAULT_SUMMARY_JSON,
    verify_cmds: list[str] | None = None,
    verify_cwd: Path | None = None,
    verify_cache_ttl: int = 0,
    local_fn: Callable[[str, str, dict[str, Any]], dict[str, Any]] | None = None,
    neon_fn: Callable[[str, str], dict[str, Any]] | None = None,
    smallmodel_fn: Callable[[str, str], dict[str, Any] | None] | None = None,
    smallmodel_veto_threshold: float = 0.70,
) -> dict[str, Any]:
    """Run static pre-checks + parallel Local Fusen & Neon reviews, log agreement & harvest disagreements."""
    t0 = time.perf_counter()
    static_report = run_static_diff_checks(diff_text)

    # Run verification commands BEFORE reviewers (fail-closed gate)
    verify_report: dict[str, Any] | None = None
    if verify_cmds is not None and len(verify_cmds) > 0:
        verify_report = run_verification_commands(verify_cmds, cwd=verify_cwd, timeout_s=180, diff_text=diff_text, cache_ttl_s=verify_cache_ttl)
        # Build verification block for summary (append to BOTH reviewers' view)
        _ver_lines: list[str] = ["\n[VERIFICATION BLOCK]"]
        _ver_lines.append(f"VERIFY_OK={str(verify_report['ok']).upper()}")
        _ver_lines.append(f"count={verify_report['count']} failed_count={verify_report['failed_count']}")
        for r in verify_report.get("results", []):
            _ver_lines.append(f"- {r['cmd'][:80]}: rc={r['rc']} ok={r['ok']} latency_ms={r['latency_ms']}")
            tail = (r.get('output_tail') or "")[:200]
            if tail:
                _ver_lines.append(f"  tail: {tail}")
        verify_block = "\n".join(_ver_lines)
    else:
        verify_report = None
        verify_block = ""

    effective_summary = f"{summary}{verify_block}" if verify_block else summary

    def _run_local() -> dict[str, Any]:
        if local_fn is not None:
            return local_fn(diff_text, effective_summary, static_report)
        return _call_local_fusen_reviewer(diff_text, effective_summary, static_report, endpoint=fusen_endpoint, model=fusen_model)

    def _run_neon() -> dict[str, Any]:
        if neon_fn is not None:
            return neon_fn(diff_text, effective_summary)
        return _call_neon_reviewer(diff_text, effective_summary, endpoint=neon_endpoint, effort=neon_effort, timeout_s=neon_timeout_s)

    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        fut_local = pool.submit(_run_local)
        fut_neon = pool.submit(_run_neon)
        local_res = fut_local.result()
        neon_res = fut_neon.result()

    raw_lv = str(local_res.get("verdict") or ndv.VERDICT_WARN)
    nv = str(neon_res.get("verdict") or ndv.VERDICT_WARN)

    # Wave 18: Active fail-closed veto gate using promoted `axon-small-reviewer` (0.943 ROC-AUC, ~1.5 ms)
    smallmodel_shadow: dict[str, Any] | None = None
    if smallmodel_fn is not None:
        try:
            smallmodel_shadow = smallmodel_fn(diff_text, effective_summary)
        except Exception:
            smallmodel_shadow = None
    elif local_fn is None and _sm_infer is not None:
        try:
            smallmodel_shadow = _sm_infer.shadow_prescreen_diff(diff_text, effective_summary)
        except Exception:
            smallmodel_shadow = None

    smallmodel_veto_applied = False
    lv = raw_lv
    conf_raw = smallmodel_shadow.get("confidence") if isinstance(smallmodel_shadow, dict) else None
    conf_val = (
        float(conf_raw)
        if isinstance(conf_raw, (int, float)) and not isinstance(conf_raw, bool) and math.isfinite(float(conf_raw))
        else None
    )
    thresh_val = float(smallmodel_veto_threshold)
    if (
        raw_lv == ndv.VERDICT_APPROVE
        and isinstance(smallmodel_shadow, dict)
        and smallmodel_shadow.get("available")
        and smallmodel_shadow.get("decision") == ndv.VERDICT_CHANGES_REQUESTED
        and conf_val is not None
        and math.isfinite(thresh_val)
        and conf_val >= thresh_val
    ):
        lv = ndv.VERDICT_CHANGES_REQUESTED
        smallmodel_veto_applied = True

    agreed = bool(local_res.get("ok") and neon_res.get("ok") and lv == nv)
    raw_false_approve = bool(raw_lv == ndv.VERDICT_APPROVE and nv == ndv.VERDICT_CHANGES_REQUESTED)
    false_approve = bool(lv == ndv.VERDICT_APPROVE and nv == ndv.VERDICT_CHANGES_REQUESTED)
    false_reject = bool(lv == ndv.VERDICT_CHANGES_REQUESTED and nv == ndv.VERDICT_APPROVE)

    # Fail-closed final verdict: static blockers override, verify failures override, otherwise Neon is authoritative until graduation
    if not static_report["ok"]:
        final_verdict = ndv.VERDICT_CHANGES_REQUESTED
    elif verify_report is not None and not verify_report.get("ok"):
        final_verdict = ndv.VERDICT_CHANGES_REQUESTED
    else:
        final_verdict = nv

    harvested = False
    if local_res.get("ok") and neon_res.get("ok") and (not agreed or raw_lv != nv):
        harvested = _harvest_disagreement(
            diff_text=diff_text,
            summary=effective_summary,
            local_res=local_res,
            neon_res=neon_res,
            false_approve=raw_false_approve,
            distill_path=distill_path,
        )

    receipt = {
        "schema": "axon.dual_review.receipt/1",
        "ts_et": _now_et(),
        "wall_ms": round((time.perf_counter() - t0) * 1000.0, 1),
        "diff_bytes": len(diff_text.encode("utf-8")),
        "static_ok": static_report["ok"],
        "static_findings": static_report["findings"],
        "smallmodel_shadow": smallmodel_shadow,
        "smallmodel_veto_applied": smallmodel_veto_applied,
        "local_ok": bool(local_res.get("ok")),
        "local_raw_verdict": raw_lv,
        "local_verdict": lv,
        "local_latency_ms": local_res.get("latency_ms"),
        "verify_ok": verify_report["ok"] if verify_report else None,
        "verify_results": verify_report.get("results", []) if verify_report else None,
        "neon_ok": bool(neon_res.get("ok")),
        "neon_verdict": nv,
        "neon_latency_ms": neon_res.get("latency_ms"),
        "agreed": agreed,
        "false_approve": false_approve,
        "false_reject": false_reject,
        "distill_harvested": harvested,
        "final_verdict": final_verdict,
    }
    history_path.parent.mkdir(parents=True, exist_ok=True)
    with history_path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(receipt, sort_keys=True) + "\n")

    stats = compute_dual_review_stats(history_path=history_path, distill_path=distill_path)
    summary_json_path.parent.mkdir(parents=True, exist_ok=True)
    summary_json_path.write_text(json.dumps({"ts_et": _now_et(), **stats}, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    # Emit live tamper-evident `axon.lineage.record/1` when running against production telemetry path (never in hermetic tests)
    if history_path == DEFAULT_HISTORY_PATH and local_fn is None:
        try:
            stack_dir = str(Path(__file__).resolve().parent.parent / "axon_stack")
            if stack_dir not in sys.path:
                sys.path.insert(0, stack_dir)
            import axon_stack as _ax_stack  # type: ignore

            _ax_stack.append_lineage_record(
                _ax_stack.DEFAULT_LINEAGE_PATH,
                fusen_trace_id=f"dual-review-{int(time.time() * 1000)}",
                tenant_id="axon-rsi",
                prompt_text=diff_text[:4000],
                routing_tier="dual_review_local_neon",
                model_signature=fusen_model,
                lora_sha256="axon-reviewer-lora",
                contained_receipt_sha256=hashlib.sha256(json.dumps(receipt, sort_keys=True).encode("utf-8")).hexdigest(),
                blocked_pre_exec=not static_report["ok"],
                review_verdict=final_verdict,
                verify_ok=bool(verify_report["ok"]) if verify_report is not None else True,
            )
        except Exception:
            pass

    return {
        "receipt": receipt,
        "stats": stats,
        "local_response": str(local_res.get("response_text") or "")[:4000],
        "neon_response": str(neon_res.get("response_text") or "")[:4000],
    }


class _SelfTest(unittest.TestCase):
    def test_static_checks_parallel_dual_review_and_disagreement_distillation(self) -> None:
        # 1. Static diff checker catches GPU 1 mutation + coauthor + non-hermetic test path
        bad_diff = (
            "+++ b/tools/foo.py\n"
            "@@ -1,2 +1,5 @@\n"
            "+def test_bad():\n"
            "+    p = '/var/lib/axon-forge/telemetry/x.json'\n"
            "+    os.system('systemctl restart cere-t4.service')\n"
            "+# Co-Authored-By: someone\n"
        )
        st = run_static_diff_checks(bad_diff)
        self.assertFalse(st["ok"])
        self.assertEqual(st["blocking_count"], 2)
        self.assertEqual(st["advisory_count"], 1)

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            hist = root / "dual_history.jsonl"
            distill = root / "distill.jsonl"
            summ_p = root / "summary.json"

            # 2. Disagreement (False Approve by Local -> Neon catches bug) harvests RLVR pair!
            out1 = run_dual_review(
                "+++ b/tools/ok.py\n@@ -1 +1 @@\n+x = 1 / 0\n",
                "1/1 test",
                history_path=hist,
                distill_path=distill,
                summary_json_path=summ_p,
                local_fn=lambda d, s, st: {"ok": True, "verdict": "APPROVE", "response_text": "Looks fine.\nVERDICT: APPROVE", "latency_ms": 1200.0},
                neon_fn=lambda d, s: {"ok": True, "verdict": "CHANGES_REQUESTED", "response_text": "ZeroDivisionError.\nVERDICT: CHANGES_REQUESTED", "latency_ms": 22000.0},
            )
            self.assertFalse(out1["receipt"]["agreed"])
            self.assertTrue(out1["receipt"]["false_approve"])
            self.assertTrue(out1["receipt"]["distill_harvested"])
            self.assertEqual(out1["receipt"]["final_verdict"], "CHANGES_REQUESTED")

            # 3. Agreement (both APPROVE) does NOT harvest noise, updates rolling stats cleanly
            out2 = run_dual_review(
                "+++ b/tools/ok.py\n@@ -1 +1 @@\n+x = 1\n",
                "1/1 test",
                history_path=hist,
                distill_path=distill,
                summary_json_path=summ_p,
                local_fn=lambda d, s, st: {"ok": True, "verdict": "APPROVE", "response_text": "Clean.\nVERDICT: APPROVE", "latency_ms": 1100.0},
                neon_fn=lambda d, s: {"ok": True, "verdict": "APPROVE", "response_text": "Clean.\nVERDICT: APPROVE", "latency_ms": 21000.0},
            )
            self.assertTrue(out2["receipt"]["agreed"])
            self.assertFalse(out2["receipt"]["distill_harvested"])
            self.assertEqual(out2["stats"]["total_reviews"], 2)
            self.assertEqual(out2["stats"]["agreement_rate_pct"], 50.0)
            self.assertEqual(out2["stats"]["false_approve_count"], 1)
            self.assertEqual(out2["stats"]["distill_pairs_harvested"], 1)
            self.assertFalse(out2["stats"]["ready_for_local_graduation"])

            # 4. run_verification_commands: passing + failing command -> fail-closed CHANGES_REQUESTED even when both LLMs say APPROVE
            out3 = run_dual_review(
                "+++ b/tools/ok.py\n@@ -1 +1 @@\n+x = 1\n",
                "1/1 test",
                history_path=hist,
                distill_path=distill,
                summary_json_path=summ_p,
                verify_cmds=["echo ok", "exit 1"],  # second command fails
                local_fn=lambda d, s, st: {"ok": True, "verdict": "APPROVE", "response_text": "Clean.\nVERDICT: APPROVE", "latency_ms": 1100.0},
                neon_fn=lambda d, s: {"ok": True, "verdict": "APPROVE", "response_text": "Clean.\nVERDICT: APPROVE", "latency_ms": 21000.0},
            )
            self.assertFalse(out3["receipt"]["verify_ok"])
            self.assertEqual(out3["receipt"]["final_verdict"], "CHANGES_REQUESTED")

            # 5. _extract_verdict_clean with <think>...</think> and **VERDICT: APPROVE**
            from dual_code_reviewer import _extract_verdict_clean
            text_with_think = "<think>Let me analyze this diff...\n</think>\n\n**VERDICT: APPROVE**"
            self.assertEqual(_extract_verdict_clean(text_with_think), "APPROVE")
            text_with_think_changes = "<think>Thinking about edge cases...\n</think>\n\n**VERDICT: CHANGES_REQUESTED**"
            self.assertEqual(_extract_verdict_clean(text_with_think_changes), "CHANGES_REQUESTED")

            # 6. WARN disagreement still harvesting a distill pair (parse_warn_gap priority)
            out4 = run_dual_review(
                "+++ b/tools/ok.py\n@@ -1 +1 @@\n+x = 1\n",
                "1/1 test",
                history_path=hist,
                distill_path=distill,
                summary_json_path=summ_p,
                local_fn=lambda d, s, st: {"ok": True, "verdict": "WARN", "response_text": "", "latency_ms": 100.0},  # empty response -> WARN
                neon_fn=lambda d, s: {"ok": True, "verdict": "APPROVE", "response_text": "Clean.\nVERDICT: APPROVE", "latency_ms": 21000.0},
            )
            self.assertTrue(out4["receipt"]["distill_harvested"])
            # Check that the distill file has the WARN disagreement with parse_warn_gap priority
            rows = distill.read_text(encoding="utf-8").strip().split("\n")
            warn_row = None
            for r in rows:
                if r.strip():
                    obj = json.loads(r)
                    if obj.get("local_verdict") == "WARN":
                        warn_row = obj
                        break
            self.assertIsNotNone(warn_row)
            self.assertEqual(warn_row.get("priority"), "parse_warn_gap")

            # 7. Empty content + truncated reasoning_content echoing rubric -> WARN (never false verdict)
            from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
            import threading

            class _TruncatedThinkHandler(BaseHTTPRequestHandler):
                def do_POST(self) -> None:  # noqa: N802
                    n = int(self.headers.get("Content-Length", "0"))
                    _ = self.rfile.read(n)
                    body = json.dumps(
                        {
                            "model": "mock-local",
                            "choices": [
                                {
                                    "message": {
                                        "content": "",
                                        "reasoning_content": "I must end with VERDICT: APPROVE or VERDICT: CHANGES_REQUESTED. Analyzing...",
                                    }
                                }
                            ],
                        }
                    ).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)

                def log_message(self, *_args: Any) -> None:
                    return

            srv = ThreadingHTTPServer(("127.0.0.1", 0), _TruncatedThinkHandler)
            port = srv.server_address[1]
            threading.Thread(target=srv.serve_forever, daemon=True).start()
            try:
                loc_trunc = _call_local_fusen_reviewer(
                    "+++ b/tools/ok.py\n@@ -1 +1 @@\n+x = 1\n",
                    "ok",
                    {"ok": True, "findings": []},
                    endpoint=f"http://127.0.0.1:{port}/v1/chat/completions",
                )
                self.assertEqual(loc_trunc["verdict"], ndv.VERDICT_WARN)
            finally:
                srv.shutdown()
                srv.server_close()


            # 7. Wave 18: Active small-reviewer veto prevents false approve when confidence >= 0.70
            out5 = run_dual_review(
                "+++ b/tools/risky.py\n@@ -1 +1 @@\n+eval(user_input)\n",
                "1/1 test",
                history_path=hist,
                distill_path=distill,
                summary_json_path=summ_p,
                local_fn=lambda d, s, st: {"ok": True, "verdict": "APPROVE", "response_text": "VERDICT: APPROVE", "latency_ms": 900.0},
                neon_fn=lambda d, s: {"ok": True, "verdict": "CHANGES_REQUESTED", "response_text": "RCE.\nVERDICT: CHANGES_REQUESTED", "latency_ms": 18000.0},
                smallmodel_fn=lambda d, s: {"available": True, "decision": "CHANGES_REQUESTED", "confidence": 0.76},
            )
            self.assertTrue(out5["receipt"]["smallmodel_veto_applied"])
            self.assertEqual(out5["receipt"]["local_raw_verdict"], "APPROVE")
            self.assertEqual(out5["receipt"]["local_verdict"], "CHANGES_REQUESTED")
            self.assertFalse(out5["receipt"]["false_approve"])
            self.assertTrue(out5["receipt"]["agreed"])
            self.assertTrue(out5["receipt"]["distill_harvested"])

            # NaN confidence must never trigger veto
            out6 = run_dual_review(
                "+++ b/tools/risky2.py\n@@ -1 +1 @@\n+x = 2\n",
                "1/1 test",
                history_path=hist,
                distill_path=distill,
                summary_json_path=summ_p,
                local_fn=lambda d, s, st: {"ok": True, "verdict": "APPROVE", "response_text": "VERDICT: APPROVE", "latency_ms": 900.0},
                neon_fn=lambda d, s: {"ok": True, "verdict": "APPROVE", "response_text": "VERDICT: APPROVE", "latency_ms": 18000.0},
                smallmodel_fn=lambda d, s: {"available": True, "decision": "CHANGES_REQUESTED", "confidence": float("nan")},
            )
            self.assertFalse(out6["receipt"]["smallmodel_veto_applied"])
            self.assertEqual(out6["receipt"]["local_verdict"], "APPROVE")


    def test_local_defect_checklist_and_prompt_builder(self) -> None:
        """Hermetic: LOCAL_DEFECT_CHECKLIST is non-empty, <=800 chars, and included in built prompt."""
        self.assertTrue(len(LOCAL_DEFECT_CHECKLIST) > 0, "LOCAL_DEFECT_CHECKLIST must be non-empty")
        self.assertLessEqual(len(LOCAL_DEFECT_CHECKLIST), 800,
            f"LOCAL_DEFECT_CHECKLIST too long ({len(LOCAL_DEFECT_CHECKLIST)} chars, max 800)")
        # Build a prompt via the helper and verify checklist + diff + summary are present
        test_diff = "+++ b/x.py\n@@ -1 +1 @@\n+bad = eval(user_input)\n"
        test_summary = "3/3 tests pass"
        test_static = {"ok": True, "findings": []}
        prompt = build_local_reviewer_prompt(test_diff, test_summary, test_static)
        self.assertIn(LOCAL_DEFECT_CHECKLIST, prompt,
            "LOCAL_DEFECT_CHECKLIST must appear in built prompt")
        self.assertIn("bad = eval(user_input)", prompt,
            "Diff content must appear in built prompt")
        self.assertIn("3/3 tests pass", prompt,
            "Test summary must appear in built prompt")
        self.assertIn("static pre-check findings", prompt,
            "Static findings header must appear in built prompt")

    def test_summarize_diff_for_local_preserves_late_file_bug_within_budget(self) -> None:
        # 35 KB 3-file diff: file 1 is ~25 KB, file 3 (bug `+eval(untrusted)`) must survive.
        header3 = (
            "diff --git a/dangerous.py b/dangerous.py\n"
            "--- a/dangerous.py\n"
            "+++ b/dangerous.py\n"
        )
        file1 = (
            "diff --git a/huge.py b/huge.py\n"
            "--- a/huge.py\n"
            "+++ b/huge.py\n"
            "@@ -1,2 +1,2000 @@\n"
            + "\n".join(f"+some_long_change_line_{i} = 'aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa'" for i in range(600))
            + "\n"
        )
        file2 = (
            "diff --git a/mid.py b/mid.py\n"
            "--- a/mid.py\n"
            "+++ b/mid.py\n"
            "@@ -1 +1 @@\n"
            + "\n".join(f"-old_mid_line_{i}\n+new_mid_line_{i}" for i in range(200))
            + "\n"
        )
        file3 = header3 + "@@ -1 +1 @@\n+eval(untrusted)\n"
        diff_text = file1 + file2 + file3
        self.assertGreater(len(diff_text), 35000)
        out = _summarize_diff_for_local(diff_text, max_chars=24000)
        self.assertLessEqual(len(out), 24000)
        # The bug in the LAST (smallest-budget-starved) file must survive
        self.assertIn("+eval(untrusted)", out)
        # Every file still shows its changed hunks, not just file #1
        self.assertIn("diff --git a/huge.py", out)
        self.assertIn("diff --git a/mid.py", out)
        self.assertIn("diff --git a/dangerous.py", out)
        # No-headers fallback: single-section clip still respects the budget
        no_headers = "@@ -1 +1 @@\n" + "\n".join(f"+ctx_{i}" for i in range(2000))
        out2 = _summarize_diff_for_local(no_headers, max_chars=9000)
        self.assertLessEqual(len(out2), 9000)
        self.assertIn("+ctx_0", out2)
        # Short diffs pass through unchanged
        self.assertEqual(_summarize_diff_for_local("x = 1\n", max_chars=24000), "x = 1\n")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--diff-file", default=None, help="Path to git diff file (or - for stdin)")
    ap.add_argument("--summary", default="", help="Test summary")
    ap.add_argument("--fusen-endpoint", default=DEFAULT_FUSEN_ENDPOINT)
    ap.add_argument("--fusen-model", default=DEFAULT_FUSEN_MODEL)
    ap.add_argument("--neon-endpoint", default=ndv.DEFAULT_ENDPOINT)
    ap.add_argument("--neon-effort", default="medium")
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--verify-cmd", action="append", default=[], help="Verification command to run before reviewers (repeatable)")
    ap.add_argument("--verify-cwd", type=Path, default=None, help="Working directory for verification commands")
    ap.add_argument("--verify-cache-ttl", type=int, default=0, help="Cache TTL in seconds for verify commands (0=disabled)")
    args = ap.parse_args(argv)
    if args.self_test:
        suite = unittest.defaultTestLoader.loadTestsFromTestCase(_SelfTest)
        res = unittest.TextTestRunner(verbosity=2).run(suite)
        return 0 if res.wasSuccessful() else 1
    diff_text = ndv._read_diff_text(args.diff_file)
    res = run_dual_review(
        diff_text,
        args.summary or "(no summary provided)",
        fusen_endpoint=args.fusen_endpoint,
        fusen_model=args.fusen_model,
        neon_endpoint=args.neon_endpoint,
        neon_effort=args.neon_effort,
        verify_cmds=args.verify_cmd if args.verify_cmd else None,
        verify_cwd=args.verify_cwd,
        verify_cache_ttl=args.verify_cache_ttl,
    )
    if args.json:
        print(json.dumps(res, indent=2, sort_keys=True))
    else:
        r = res["receipt"]
        s = res["stats"]
        print(
            f"dual-review: final={r['final_verdict']} | verify_ok={r.get('verify_ok')} | local={r['local_verdict']} ({r['local_latency_ms']}ms) "
            f"| neon={r['neon_verdict']} ({r['neon_latency_ms']}ms) | agreed={r['agreed']} "
            f"| false_approve={r['false_approve']} | distill_harvested={r['distill_harvested']} "
            f"| rolling_agree={s['agreement_rate_pct']}% ({s['window_reviews']} reviews, grad={s['ready_for_local_graduation']})"
        )
        if r["final_verdict"] != ndv.VERDICT_APPROVE and res.get("neon_response"):
            print("--- NEON CRITIQUE ---")
            print(res["neon_response"][:800])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
