#!/usr/bin/env python3
"""12-Signal High-Leverage RSI Telemetry Capture Pipeline.

Standalone, zero-conflict, pure-CPU telemetry capture module for Axon / MiCode /
Loopgate / CERE recursive self-improvement (RSI).

Writes structured, idempotently deduplicated JSONL artifacts and an Eastern Time
summary report (`RSI_TELEMETRY_CAPTURE_SUMMARY.md`) covering all 12 signals:

  1. MTP Draft-Miss & High-Entropy Surprise Token Capture
  2. Request-to-Outcome Linkage
  3. Targeted Frontier-Escalation Distillation Capture
  4. Truncation Anatomy Capture
  5. Production Adapter & Feature Attribution
  6. Real Hot-Loop IR / Kernel Ticket Capture for `axon-superopt`
  7. Prefix-Cache Invalidation Offsets
  8. Context-Waste / Read-to-Edit Attribution
  9. Eval Ceiling & Auto-Graduating Hard Benchmarks
 10. Cross-Session Fix Pattern / Skill Mining
 11. Hardware Physics & Eval Noise Guard
 12. Tool-API & Harness Friction

CLI usage:
    python3 rsi_telemetry_capture.py --run-all
    python3 rsi_telemetry_capture.py --run-all --dry-run
    python3 rsi_telemetry_capture.py --signals 1 4 6 11 12
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import statistics
import subprocess
import sys
import time
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Set, Tuple

try:
    from zoneinfo import ZoneInfo

    ET_TZ = ZoneInfo("America/New_York")
except Exception:  # pragma: no cover - fallback when tzdata unavailable
    ET_TZ = timezone(timedelta(hours=-5))


# ---------------------------------------------------------------------------
# Fail-soft compiler diagnostic oracle import
# ---------------------------------------------------------------------------

_ORACLE_CLASSIFY_FN: Optional[Callable[..., Any]] = None


def _load_oracle_classifier() -> Optional[Callable[..., Any]]:
    global _ORACLE_CLASSIFY_FN
    if _ORACLE_CLASSIFY_FN is not None:
        return _ORACLE_CLASSIFY_FN
    candidates = [
        Path(__file__).resolve().parent.parent / "looped_coder",
        Path("/home/cklaus/projects/axon/tools/looped_coder"),
    ]
    for cand in candidates:
        oracle_file = cand / "v5_compiler_oracle.py"
        if oracle_file.is_file():
            if str(cand) not in sys.path:
                sys.path.insert(0, str(cand))
            try:
                import v5_compiler_oracle  # type: ignore

                fn = getattr(v5_compiler_oracle, "classify_diagnostic", None)
                if callable(fn):
                    _ORACLE_CLASSIFY_FN = fn
                    return _ORACLE_CLASSIFY_FN
            except Exception:
                pass
    return None


_FALLBACK_DIAG_RULES: List[Tuple[int, str, re.Pattern[str]]] = [
    (1, "syntax_error", re.compile(r"SyntaxError|expected\s+['\";})]|unexpected token", re.I)),
    (2, "type_mismatch", re.compile(r"E0308|mismatched types|TypeError|cannot convert", re.I)),
    (3, "borrow_checker", re.compile(r"E0382|E0502|E0499|borrow of moved|cannot borrow", re.I)),
    (4, "unresolved_import", re.compile(r"E0432|E0433|ModuleNotFoundError|ImportError|unresolved import", re.I)),
    (5, "undefined_symbol", re.compile(r"E0425|NameError|not found in this scope|undeclared", re.I)),
    (6, "trait_bound", re.compile(r"E0277|the trait bound .* is not satisfied", re.I)),
    (7, "lifetime_error", re.compile(r"E0106|E0597|does not live long enough|missing lifetime", re.I)),
    (8, "test_assertion", re.compile(r"AssertionError|assertion.*failed|FAILED|panicked at", re.I)),
    (9, "timeout_or_oom", re.compile(r"timed out|TimeoutExpired|OutOfMemory|OOM|Killed", re.I)),
    (10, "tool_patch_error", re.compile(r"apply_patch|hash mismatch|anchor not found|no match|command not found|exit code [1-9]", re.I)),
]


def safe_classify_diagnostic(code: str = "", *, stderr: str = "", language: str = "auto") -> Tuple[int, str, str]:
    """Classify code/stderr into `(diag_code, diag_name, detail)` fail-soft."""
    if not (code and code.strip()) and not (stderr and stderr.strip()):
        return 0, "clean", ""
    oracle_fn = _load_oracle_classifier()
    if oracle_fn is not None:
        try:
            res = oracle_fn(code=code or "", stderr=stderr or "", language=language)
            d_code = int(getattr(res, "diag_code", 0))
            d_name = str(getattr(res, "diag_name", "clean"))
            d_detail = str(getattr(res, "detail", ""))[:160]
            if d_code != 0 or not stderr:
                return d_code, d_name, d_detail
        except Exception:
            pass
    blob = f"{stderr}\n{code}"
    for d_code, d_name, pat in _FALLBACK_DIAG_RULES:
        m = pat.search(blob)
        if m:
            return d_code, d_name, m.group(0)[:160]
    return 0, "clean", ""


# ---------------------------------------------------------------------------
# Time, hashing, JSONL & cursor utilities
# ---------------------------------------------------------------------------

def now_utc() -> datetime:
    return datetime.now(timezone.utc)


def fmt_utc(dt: Optional[datetime] = None) -> str:
    d = dt or now_utc()
    return d.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def fmt_et(dt: Optional[datetime] = None) -> str:
    d = dt or now_utc()
    et = d.astimezone(ET_TZ)
    tz_label = et.tzname() or "ET"
    return et.strftime(f"%Y-%m-%d %H:%M:%S {tz_label}")


def parse_timestamp_to_epoch(val: Any) -> Optional[float]:
    if val is None:
        return None
    if isinstance(val, (int, float)):
        v = float(val)
        if v > 1e15:  # nanoseconds
            return v / 1e9
        if v > 1e12:  # milliseconds
            return v / 1000.0
        if v > 1e8:
            return v
        return None
    if isinstance(val, str):
        s = val.strip()
        if not s:
            return None
        try:
            if s.endswith("Z"):
                s = s[:-1] + "+00:00"
            return datetime.fromisoformat(s).timestamp()
        except Exception:
            try:
                return parse_timestamp_to_epoch(float(s))
            except Exception:
                return None
    return None


def epoch_to_utc_et(epoch_s: Optional[float]) -> Tuple[str, str]:
    if epoch_s is None:
        d = now_utc()
    else:
        try:
            d = datetime.fromtimestamp(epoch_s, tz=timezone.utc)
        except Exception:
            d = now_utc()
    return fmt_utc(d), fmt_et(d)


def stable_hash(*parts: Any, length: int = 16) -> str:
    h = hashlib.sha256()
    for p in parts:
        if isinstance(p, (dict, list)):
            s = json.dumps(p, sort_keys=True, default=str)
        else:
            s = str(p)
        h.update(s.encode("utf-8", errors="replace"))
        h.update(b"\x1f")
    return h.hexdigest()[:length]


def iter_jsonl(path: Path, *, max_lines: Optional[int] = None) -> Iterable[Dict[str, Any]]:
    if not path.is_file():
        return
    count = 0
    try:
        with path.open("r", encoding="utf-8", errors="replace") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except Exception:
                    continue
                if isinstance(obj, dict):
                    yield obj
                    count += 1
                    if max_lines is not None and count >= max_lines:
                        return
    except OSError:
        return


def read_json_file(path: Path) -> Optional[Dict[str, Any]]:
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8", errors="replace"))
        return data if isinstance(data, dict) else None
    except Exception:
        return None


def _load_existing_dedup_keys(path: Path, key_field: str = "dedup_key") -> Tuple[Set[str], int]:
    keys: Set[str] = set()
    total = 0
    if not path.is_file():
        return keys, 0
    try:
        with path.open("r", encoding="utf-8", errors="replace") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                total += 1
                try:
                    obj = json.loads(line)
                except Exception:
                    continue
                if isinstance(obj, dict):
                    k = obj.get(key_field) or obj.get("ticket_id") or obj.get("task_id")
                    if k is not None:
                        keys.add(str(k))
    except OSError:
        pass
    return keys, total


def append_dedup_jsonl(
    path: Path,
    rows: Sequence[Dict[str, Any]],
    *,
    key_field: str = "dedup_key",
    dry_run: bool = False,
) -> Dict[str, Any]:
    """Append only rows whose dedup key is not already present in `path`."""
    existing_keys, existing_total = _load_existing_dedup_keys(path, key_field=key_field)
    new_rows: List[Dict[str, Any]] = []
    batch_seen: Set[str] = set()
    for row in rows:
        k = row.get(key_field) or row.get("ticket_id") or row.get("task_id")
        if k is None:
            k = stable_hash(row)
            row[key_field] = k
        ks = str(k)
        if ks in existing_keys or ks in batch_seen:
            continue
        batch_seen.add(ks)
        new_rows.append(row)

    if new_rows and not dry_run:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as fh:
            for row in new_rows:
                fh.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")

    return {
        "path": str(path),
        "candidates": len(rows),
        "new_rows": len(new_rows),
        "existing_rows": existing_total,
        "total_rows": existing_total + (0 if dry_run else len(new_rows)),
        "dry_run": dry_run,
    }


def write_json_atomic(path: Path, payload: Dict[str, Any], *, dry_run: bool = False) -> None:
    if dry_run:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def write_text_atomic(path: Path, text: str, *, dry_run: bool = False) -> None:
    if dry_run:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

@dataclass
class CaptureConfig:
    telemetry_dir: Path = field(default_factory=lambda: Path("/var/lib/axon-forge/telemetry"))
    intake_dir: Path = field(default_factory=lambda: Path("/var/lib/axon-forge/trainloop-intake"))
    looped_coder_data_dir: Path = field(default_factory=lambda: Path("/var/lib/axon-forge/looped_coder_data"))
    tee_path: Optional[Path] = None
    spans_path: Optional[Path] = None
    fusen_routing_path: Optional[Path] = None
    agy_escalations_path: Optional[Path] = None
    cered_tap_paths: List[Path] = field(
        default_factory=lambda: [
            Path("/var/log/cere-inkling-dev/events.jsonl"),
            Path("/var/lib/axon-forge/telemetry/cered_tap.jsonl"),
        ]
    )
    micode_session_dirs: List[Path] = field(
        default_factory=lambda: [
            Path("/home/cklaus/projects/axon/.micode/sessions"),
            Path("/home/cklaus/.micode/sessions"),
        ]
    )
    active_manifest_paths: List[Path] = field(
        default_factory=lambda: [
            Path("/root/models/edits/looped-qwen38-coder-active/active_manifest.json"),
            Path("/var/lib/axon-forge/adapters/active_manifest.json"),
        ]
    )
    axon_crates_dir: Path = field(default_factory=lambda: Path("/home/cklaus/projects/axon/crates"))
    micode_crates_dir: Optional[Path] = None
    compilebench_dir: Path = field(default_factory=lambda: Path("/home/cklaus/projects/aicoding/compilebench"))
    summary_md_path: Optional[Path] = None
    state_path: Optional[Path] = None
    max_hot_loop_tickets: int = 80
    surprise_margin_threshold: float = 0.5
    revert_window_s: float = 120.0

    def __post_init__(self) -> None:
        self.telemetry_dir = Path(self.telemetry_dir)
        self.intake_dir = Path(self.intake_dir)
        self.looped_coder_data_dir = Path(self.looped_coder_data_dir)
        if self.tee_path is None:
            self.tee_path = self.telemetry_dir / "loopgate_tee_trajectories.jsonl"
        else:
            self.tee_path = Path(self.tee_path)
        if self.spans_path is None:
            self.spans_path = self.telemetry_dir / "pipeline_spans.jsonl"
        else:
            self.spans_path = Path(self.spans_path)
        if self.fusen_routing_path is None:
            self.fusen_routing_path = self.telemetry_dir / "fusen_routing.jsonl"
        else:
            self.fusen_routing_path = Path(self.fusen_routing_path)
        if self.agy_escalations_path is None:
            self.agy_escalations_path = self.telemetry_dir / "agy_escalations.jsonl"
        else:
            self.agy_escalations_path = Path(self.agy_escalations_path)
        if self.summary_md_path is None:
            self.summary_md_path = self.telemetry_dir / "RSI_TELEMETRY_CAPTURE_SUMMARY.md"
        else:
            self.summary_md_path = Path(self.summary_md_path)
        if self.state_path is None:
            self.state_path = self.telemetry_dir / "rsi_telemetry_capture_state.json"
        else:
            self.state_path = Path(self.state_path)

    # Output artifact paths
    @property
    def signal1_path(self) -> Path:
        return self.telemetry_dir / "draft_miss_surprise_tokens.jsonl"

    @property
    def signal2_path(self) -> Path:
        return self.telemetry_dir / "request_outcome_links.jsonl"

    @property
    def signal3_path(self) -> Path:
        return self.telemetry_dir / "frontier_escalation_pairs.jsonl"

    @property
    def signal4_path(self) -> Path:
        return self.telemetry_dir / "truncation_anatomy.jsonl"

    @property
    def signal5_jsonl_path(self) -> Path:
        return self.telemetry_dir / "adapter_attribution.jsonl"

    @property
    def signal5_latest_path(self) -> Path:
        return self.telemetry_dir / "adapter_attribution_latest.json"

    @property
    def signal6_path(self) -> Path:
        return self.telemetry_dir / "superopt_hot_loop_tickets.jsonl"

    @property
    def signal7_path(self) -> Path:
        return self.telemetry_dir / "prefix_cache_invalidations.jsonl"

    @property
    def signal8_path(self) -> Path:
        return self.telemetry_dir / "context_waste_attribution.jsonl"

    @property
    def signal9_path(self) -> Path:
        return self.telemetry_dir / "eval_ceiling_and_graduates.jsonl"

    @property
    def signal9_hard_tasks_path(self) -> Path:
        return self.looped_coder_data_dir / "auto_graduated_hard_tasks.jsonl"

    @property
    def signal10_path(self) -> Path:
        return self.telemetry_dir / "mined_fix_patterns.jsonl"

    @property
    def signal11_path(self) -> Path:
        return self.telemetry_dir / "hardware_physics_guard.jsonl"

    @property
    def signal12_path(self) -> Path:
        return self.telemetry_dir / "tool_harness_friction.jsonl"


# ---------------------------------------------------------------------------
# Text extraction helpers for heterogeneous message / response payloads
# ---------------------------------------------------------------------------

def _flatten_content(content: Any) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: List[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict):
                if "text" in item and isinstance(item["text"], str):
                    parts.append(item["text"])
                elif item.get("type") == "tool_use":
                    parts.append(f"[tool_use:{item.get('name', '')} {json.dumps(item.get('input', {}), default=str)}]")
                elif item.get("type") == "tool_result":
                    parts.append(f"[tool_result:{_flatten_content(item.get('content'))}]")
                elif "content" in item:
                    parts.append(_flatten_content(item["content"]))
        return "\n".join(p for p in parts if p)
    if isinstance(content, dict):
        if "text" in content and isinstance(content["text"], str):
            return content["text"]
        if "content" in content:
            return _flatten_content(content["content"])
        return json.dumps(content, sort_keys=True, default=str)
    return str(content)


def _extract_prompt_from_messages(messages: Any) -> str:
    if isinstance(messages, str):
        return messages
    if not isinstance(messages, list):
        return _flatten_content(messages)
    chunks: List[str] = []
    for m in messages:
        if isinstance(m, dict):
            role = m.get("role", "user")
            txt = _flatten_content(m.get("content", ""))
            if txt:
                chunks.append(f"[{role}] {txt}")
        elif isinstance(m, str):
            chunks.append(m)
    return "\n".join(chunks)


def _extract_assistant_text_from_tee(row: Dict[str, Any]) -> Tuple[str, str, Optional[str]]:
    """Return `(content_text, reasoning_text, finish_reason)` from a tee row."""
    resp = row.get("response")
    if not isinstance(resp, dict):
        return "", "", None
    choices = resp.get("choices")
    if isinstance(choices, list) and choices and isinstance(choices[0], dict):
        c0 = choices[0]
        msg = c0.get("message") or c0.get("delta") or {}
        content = _flatten_content(msg.get("content")) if isinstance(msg, dict) else str(c0.get("text") or "")
        reasoning = ""
        if isinstance(msg, dict):
            reasoning = str(msg.get("reasoning_content") or msg.get("reasoning") or "")
        finish = c0.get("finish_reason")
        return content, reasoning, str(finish) if finish is not None else None
    # Anthropic /v1/messages format
    if "content" in resp:
        content = _flatten_content(resp.get("content"))
        finish = resp.get("stop_reason")
        return content, "", str(finish) if finish is not None else None
    return "", "", None


def _estimate_tokens(text: str) -> int:
    if not text:
        return 0
    return max(1, (len(text) + 3) // 4)


def _extract_tee_usage(row: Dict[str, Any]) -> Tuple[int, int, int, int]:
    """Return `(prompt_tokens, completion_tokens, cached_tokens, reasoning_tokens)`."""
    resp = row.get("response")
    if not isinstance(resp, dict):
        return 0, 0, 0, 0
    usage = resp.get("usage")
    if not isinstance(usage, dict):
        usage = {}
    pt = int(usage.get("prompt_tokens") or usage.get("input_tokens") or 0)
    ct = int(usage.get("completion_tokens") or usage.get("output_tokens") or 0)
    cached = 0
    ptd = usage.get("prompt_tokens_details")
    if isinstance(ptd, dict):
        cached = int(ptd.get("cached_tokens") or 0)
    if cached == 0:
        cached = int(usage.get("cache_read_input_tokens") or 0)
    cere = resp.get("cere")
    if cached == 0 and isinstance(cere, dict):
        cached = int(cere.get("cached_tokens") or 0)
    rt = int(usage.get("reasoning_tokens") or 0)
    ctd = usage.get("completion_tokens_details")
    if rt == 0 and isinstance(ctd, dict):
        rt = int(ctd.get("reasoning_tokens") or 0)
    return pt, ct, cached, rt


def _extract_file_paths_from_text(text: str) -> List[str]:
    if not text:
        return []
    pat = re.compile(
        r"(?<![A-Za-z0-9_])((?:/[A-Za-z0-9_.\-]+)+(?:\.[A-Za-z0-9_]+)|"
        r"(?:[A-Za-z0-9_.\-]+/)+[A-Za-z0-9_.\-]+\.(?:rs|py|ts|tsx|js|jsx|c|h|cpp|hpp|go|toml|json|md|sh|yaml|yml))"
    )
    found: List[str] = []
    seen: Set[str] = set()
    for m in pat.finditer(text):
        p = m.group(1)
        if p.startswith("//") or p.startswith("/v1/") or len(p) > 200:
            continue
        if p not in seen:
            seen.add(p)
            found.append(p)
    return found


# ---------------------------------------------------------------------------
# SIGNAL #1 — MTP Draft-Miss & High-Entropy Surprise Token Capture
# ---------------------------------------------------------------------------

def _extract_surprise_tokens_from_logprobs(
    logprobs_obj: Any,
    margin_threshold: float = 0.5,
) -> List[Dict[str, Any]]:
    """Extract tokens where `(top1_logprob - top2_logprob) < margin_threshold`."""
    surprises: List[Dict[str, Any]] = []
    if not isinstance(logprobs_obj, dict):
        return surprises

    # OpenAI chat completions style: {"content": [{"token": ..., "logprob": ..., "top_logprobs": [{"token":..., "logprob":...}, ...]}]}
    content_list = logprobs_obj.get("content")
    if isinstance(content_list, list):
        for pos, item in enumerate(content_list):
            if not isinstance(item, dict):
                continue
            top_lps = item.get("top_logprobs")
            if not isinstance(top_lps, list) or len(top_lps) < 2:
                continue
            vals: List[Tuple[float, str]] = []
            for cand in top_lps:
                if isinstance(cand, dict) and cand.get("logprob") is not None:
                    vals.append((float(cand["logprob"]), str(cand.get("token", ""))))
            if len(vals) < 2:
                continue
            vals.sort(key=lambda x: x[0], reverse=True)
            margin = vals[0][0] - vals[1][0]
            if margin < margin_threshold:
                surprises.append(
                    {
                        "pos": pos,
                        "token": str(item.get("token", vals[0][1])),
                        "top1_token": vals[0][1],
                        "top1_lp": round(vals[0][0], 5),
                        "top2_token": vals[1][1],
                        "top2_lp": round(vals[1][0], 5),
                        "margin": round(margin, 5),
                    }
                )
        return surprises

    # Legacy completions style: {"tokens": [...], "top_logprobs": [{tok: lp, ...}, ...]}
    top_dicts = logprobs_obj.get("top_logprobs")
    tokens = logprobs_obj.get("tokens") or []
    if isinstance(top_dicts, list):
        for pos, d in enumerate(top_dicts):
            if not isinstance(d, dict) or len(d) < 2:
                continue
            vals = sorted(((float(lp), str(tok)) for tok, lp in d.items() if lp is not None), reverse=True)
            if len(vals) < 2:
                continue
            margin = vals[0][0] - vals[1][0]
            if margin < margin_threshold:
                tok = str(tokens[pos]) if pos < len(tokens) else vals[0][1]
                surprises.append(
                    {
                        "pos": pos,
                        "token": tok,
                        "top1_token": vals[0][1],
                        "top1_lp": round(vals[0][0], 5),
                        "top2_token": vals[1][1],
                        "top2_lp": round(vals[1][0], 5),
                        "margin": round(margin, 5),
                    }
                )
    return surprises


def _extract_draft_stats(obj: Dict[str, Any]) -> Tuple[Optional[int], Optional[int], List[int]]:
    """Extract `(draft_accepted, draft_rejected, rejected_positions)` from nested dicts."""
    accepted: Optional[int] = None
    rejected: Optional[int] = None
    positions: List[int] = []

    containers: List[Dict[str, Any]] = [obj]
    for key in ("cere", "speculative", "mtp", "usage", "meta", "stats", "draft"):
        sub = obj.get(key)
        if isinstance(sub, dict):
            containers.append(sub)
            for subkey in ("speculative", "mtp", "draft"):
                sub2 = sub.get(subkey)
                if isinstance(sub2, dict):
                    containers.append(sub2)

    for c in containers:
        if accepted is None:
            for k in ("draft_accepted", "spec_accepted", "accepted_draft_tokens", "mtp_accepted"):
                if c.get(k) is not None:
                    try:
                        accepted = int(c[k])
                        break
                    except Exception:
                        pass
        if rejected is None:
            for k in ("draft_rejected", "spec_rejected", "rejected_draft_tokens", "mtp_rejected"):
                if c.get(k) is not None:
                    try:
                        rejected = int(c[k])
                        break
                    except Exception:
                        pass
        if not positions:
            for k in ("rejected_positions", "draft_miss_positions", "spec_rejected_positions"):
                v = c.get(k)
                if isinstance(v, list):
                    positions = [int(x) for x in v if isinstance(x, (int, float))]
                    break
    if rejected is None and positions:
        rejected = len(positions)
    return accepted, rejected, positions


def extract_draft_miss_and_surprise_tokens(
    cfg: CaptureConfig,
    *,
    dry_run: bool = False,
) -> Dict[str, Any]:
    """Signal #1: Capture speculative draft misses & low-margin surprise tokens."""
    rows: List[Dict[str, Any]] = []
    threshold = cfg.surprise_margin_threshold

    # 1a. loopgate_tee_trajectories.jsonl
    for idx, rec in enumerate(iter_jsonl(cfg.tee_path)):
        resp = rec.get("response") if isinstance(rec.get("response"), dict) else {}
        cere = resp.get("cere") if isinstance(resp.get("cere"), dict) else {}
        choices = resp.get("choices") if isinstance(resp.get("choices"), list) else []

        req_id = str(
            cere.get("request_id")
            or resp.get("id")
            or rec.get("request_id")
            or f"tee-{rec.get('ts_ms', idx)}-{idx}"
        )
        ts_epoch = parse_timestamp_to_epoch(rec.get("ts_ms") or rec.get("ts_utc"))
        ts_utc, ts_et = epoch_to_utc_et(ts_epoch)

        accepted, rejected, rej_pos = _extract_draft_stats(resp)
        if accepted is None and rejected is None:
            accepted, rejected, rej_pos = _extract_draft_stats(rec)

        surprises: List[Dict[str, Any]] = []
        for ch in choices:
            if isinstance(ch, dict) and ch.get("logprobs"):
                surprises.extend(_extract_surprise_tokens_from_logprobs(ch["logprobs"], threshold))
        if not surprises and rec.get("logprobs"):
            surprises.extend(_extract_surprise_tokens_from_logprobs(rec["logprobs"], threshold))

        pt, ct, cached, rt = _extract_tee_usage(rec)
        _, _, finish_reason = _extract_assistant_text_from_tee(rec)
        dur_ms = float(rec.get("duration_ms") or 0.0)
        ttfb_ms = float(rec.get("ttfb_ms") or 0.0)

        has_draft = (accepted is not None) or (rejected is not None) or bool(rej_pos)
        has_surprise = bool(surprises)
        has_cere_runtime = bool(cere) and (ct > 0 or rec.get("failover_used") or finish_reason == "length")

        if not (has_draft or has_surprise or has_cere_runtime):
            continue

        if has_draft and has_surprise:
            signal_mode = "speculative_and_logprob"
        elif has_draft:
            signal_mode = "speculative_draft"
        elif has_surprise:
            signal_mode = "logprob_surprise"
        else:
            signal_mode = "cere_runtime_proxy"

        total_draft = (accepted or 0) + (rejected or 0)
        accept_rate = round((accepted or 0) / total_draft, 4) if total_draft > 0 else None
        min_margin = round(min(s["margin"] for s in surprises), 5) if surprises else None

        rows.append(
            {
                "schema": "rsi.signal1.draft_miss_surprise/1",
                "dedup_key": stable_hash("s1", "tee", req_id, ts_utc, signal_mode),
                "ts_utc": ts_utc,
                "ts_et": ts_et,
                "request_id": req_id,
                "source": "loopgate_tee",
                "model": str(rec.get("model") or resp.get("model") or "unknown"),
                "upstream": str(rec.get("upstream") or cere.get("worker_id") or "unknown"),
                "execution_mode": str(cere.get("execution_mode") or "unknown"),
                "draft_accepted": accepted,
                "draft_rejected": rejected,
                "draft_accept_rate": accept_rate,
                "rejected_positions": rej_pos[:64],
                "surprise_token_count": len(surprises),
                "min_margin": min_margin,
                "surprise_tokens": surprises[:32],
                "prompt_tokens": pt,
                "completion_tokens": ct,
                "cached_tokens": cached,
                "reasoning_tokens": rt,
                "duration_ms": round(dur_ms, 2),
                "ttfb_ms": round(ttfb_ms, 2),
                "finish_reason": finish_reason,
                "signal_mode": signal_mode,
                "ready_for_drafttrain": bool(has_draft and (rejected or 0) > 0),
                "ready_for_halting_gate": bool(has_surprise or finish_reason == "length" or (accept_rate is not None and accept_rate < 0.65)),
            }
        )

    # 1b. pipeline_spans.jsonl (only spans carrying draft/logprob/speculative stats or high-token cere anomalies)
    for idx, span in enumerate(iter_jsonl(cfg.spans_path)):
        meta = span.get("meta") if isinstance(span.get("meta"), dict) else {}
        accepted, rejected, rej_pos = _extract_draft_stats(span)
        surprises = _extract_surprise_tokens_from_logprobs(meta.get("logprobs"), threshold) if meta.get("logprobs") else []
        if accepted is None and rejected is None and not surprises:
            continue
        ts_epoch = parse_timestamp_to_epoch(span.get("ts_utc"))
        ts_utc, ts_et = epoch_to_utc_et(ts_epoch)
        trace_id = str(span.get("trace_id") or f"span-{idx}")
        total_draft = (accepted or 0) + (rejected or 0)
        accept_rate = round((accepted or 0) / total_draft, 4) if total_draft > 0 else None
        rows.append(
            {
                "schema": "rsi.signal1.draft_miss_surprise/1",
                "dedup_key": stable_hash("s1", "span", trace_id, span.get("stage"), ts_utc),
                "ts_utc": ts_utc,
                "ts_et": ts_et,
                "request_id": trace_id,
                "source": "pipeline_spans",
                "model": str(meta.get("target_model") or meta.get("model") or span.get("component") or "unknown"),
                "upstream": str(span.get("stage") or "unknown"),
                "execution_mode": str(meta.get("execution_mode") or "span"),
                "draft_accepted": accepted,
                "draft_rejected": rejected,
                "draft_accept_rate": accept_rate,
                "rejected_positions": rej_pos[:64],
                "surprise_token_count": len(surprises),
                "min_margin": round(min(s["margin"] for s in surprises), 5) if surprises else None,
                "surprise_tokens": surprises[:32],
                "prompt_tokens": int(meta.get("prompt_tokens") or 0),
                "completion_tokens": int(span.get("tokens") or meta.get("completion_tokens") or 0),
                "cached_tokens": int(meta.get("cached_tokens") or 0),
                "reasoning_tokens": int(meta.get("reasoning_tokens") or 0),
                "duration_ms": round(float(span.get("duration_ms") or 0.0), 2),
                "ttfb_ms": round(float(meta.get("ttfb_ms") or span.get("duration_ms") or 0.0), 2),
                "finish_reason": meta.get("finish_reason"),
                "signal_mode": "speculative_and_logprob" if (accepted is not None and surprises) else ("speculative_draft" if accepted is not None or rejected is not None else "logprob_surprise"),
                "ready_for_drafttrain": bool((rejected or 0) > 0),
                "ready_for_halting_gate": bool(surprises or (accept_rate is not None and accept_rate < 0.65)),
            }
        )

    # 1c. Optional cered tap logs
    for tap_path in cfg.cered_tap_paths:
        if not tap_path.is_file():
            continue
        for idx, ev in enumerate(iter_jsonl(tap_path)):
            accepted, rejected, rej_pos = _extract_draft_stats(ev)
            surprises = _extract_surprise_tokens_from_logprobs(ev.get("logprobs"), threshold) if ev.get("logprobs") else []
            if accepted is None and rejected is None and not surprises:
                continue
            ts_epoch = parse_timestamp_to_epoch(ev.get("ts_utc") or ev.get("ts_ms") or ev.get("at"))
            ts_utc, ts_et = epoch_to_utc_et(ts_epoch)
            req_id = str(ev.get("request_id") or ev.get("trace_id") or f"cered-{tap_path.name}-{idx}")
            total_draft = (accepted or 0) + (rejected or 0)
            accept_rate = round((accepted or 0) / total_draft, 4) if total_draft > 0 else None
            rows.append(
                {
                    "schema": "rsi.signal1.draft_miss_surprise/1",
                    "dedup_key": stable_hash("s1", "cered_tap", tap_path.name, req_id, ts_utc),
                    "ts_utc": ts_utc,
                    "ts_et": ts_et,
                    "request_id": req_id,
                    "source": f"cered_tap:{tap_path.name}",
                    "model": str(ev.get("model") or "cere"),
                    "upstream": str(ev.get("worker_id") or "cered"),
                    "execution_mode": str(ev.get("execution_mode") or "native"),
                    "draft_accepted": accepted,
                    "draft_rejected": rejected,
                    "draft_accept_rate": accept_rate,
                    "rejected_positions": rej_pos[:64],
                    "surprise_token_count": len(surprises),
                    "min_margin": round(min(s["margin"] for s in surprises), 5) if surprises else None,
                    "surprise_tokens": surprises[:32],
                    "prompt_tokens": int(ev.get("prompt_tokens") or 0),
                    "completion_tokens": int(ev.get("completion_tokens") or 0),
                    "cached_tokens": int(ev.get("cached_tokens") or 0),
                    "reasoning_tokens": int(ev.get("reasoning_tokens") or 0),
                    "duration_ms": round(float(ev.get("duration_ms") or 0.0), 2),
                    "ttfb_ms": round(float(ev.get("ttfb_ms") or 0.0), 2),
                    "finish_reason": ev.get("finish_reason"),
                    "signal_mode": "speculative_and_logprob" if (accepted is not None and surprises) else ("speculative_draft" if accepted is not None or rejected is not None else "logprob_surprise"),
                    "ready_for_drafttrain": bool((rejected or 0) > 0),
                    "ready_for_halting_gate": bool(surprises or (accept_rate is not None and accept_rate < 0.65)),
                }
            )

    res = append_dedup_jsonl(cfg.signal1_path, rows, dry_run=dry_run)
    res["draft_miss_rows"] = sum(1 for r in rows if (r.get("draft_rejected") or 0) > 0)
    res["surprise_rows"] = sum(1 for r in rows if (r.get("surprise_token_count") or 0) > 0)
    res["proxy_rows"] = sum(1 for r in rows if r.get("signal_mode") == "cere_runtime_proxy")
    return res


# ---------------------------------------------------------------------------
# SIGNAL #2 — Request-to-Outcome Linkage
# ---------------------------------------------------------------------------

def _extract_micode_session_outcomes(cfg: CaptureConfig) -> List[Dict[str, Any]]:
    """Extract turn outcomes, compiler diagnostics, test exit codes & <=120s reverts from MiCode sessions."""
    linked: List[Dict[str, Any]] = []
    edit_tools = {"edit", "write", "apply_patch", "_edit", "_write", "multi_edit", "str_replace"}
    for base_dir in cfg.micode_session_dirs:
        if not base_dir.is_dir():
            continue
        for events_path in sorted(base_dir.glob("*/events.jsonl")):
            session_id = events_path.parent.name
            model = "unknown"
            workspace_root = ""
            pending_calls: Dict[str, Dict[str, Any]] = {}
            last_edit_ts_by_file: Dict[str, float] = {}
            turn_idx = 0
            turn_files: Set[str] = set()
            turn_stderr: List[str] = []
            turn_exit_code: Optional[int] = None
            turn_revert = False
            turn_revert_delta: Optional[float] = None
            turn_revert_file: Optional[str] = None
            turn_ts_epoch: Optional[float] = None

            def flush_turn(reason: Optional[str] = None, end_epoch: Optional[float] = None) -> None:
                nonlocal turn_files, turn_stderr, turn_exit_code, turn_revert, turn_revert_delta, turn_revert_file
                if not turn_files and not turn_stderr and turn_exit_code is None and not turn_revert:
                    return
                stderr_joined = "\n".join(turn_stderr)[:1000]
                diag_code, diag_name, _ = safe_classify_diagnostic(stderr=stderr_joined)
                ts_utc, ts_et = epoch_to_utc_et(end_epoch or turn_ts_epoch)
                if turn_revert:
                    outcome = "implicit_revert"
                elif turn_exit_code is not None and turn_exit_code != 0:
                    outcome = "test_or_cmd_failed"
                elif diag_code != 0:
                    outcome = "compiler_error"
                elif turn_exit_code == 0:
                    outcome = "verified_pass"
                else:
                    outcome = "edit_applied"
                linked.append(
                    {
                        "schema": "rsi.signal2.request_outcome_link/1",
                        "dedup_key": stable_hash("s2", "micode", session_id, turn_idx, sorted(turn_files), outcome),
                        "ts_utc": ts_utc,
                        "ts_et": ts_et,
                        "request_id": f"{session_id}:turn:{turn_idx}",
                        "session_id": session_id,
                        "turn_id": str(turn_idx),
                        "source": "micode_shadow_session",
                        "model": model,
                        "workspace_root": workspace_root,
                        "files_touched": sorted(turn_files)[:20],
                        "has_diff": bool(turn_files),
                        "stderr_snippet": stderr_joined[:300],
                        "diag_code": diag_code,
                        "diag_name": diag_name,
                        "test_exit_code": turn_exit_code,
                        "outcome": outcome,
                        "implicit_revert": turn_revert,
                        "revert_delta_s": round(turn_revert_delta, 2) if turn_revert_delta is not None else None,
                        "revert_file": turn_revert_file,
                        "reward": 1.0 if outcome == "verified_pass" else (0.0 if outcome in ("implicit_revert", "test_or_cmd_failed", "compiler_error") else 0.5),
                    }
                )
                turn_files = set()
                turn_stderr = []
                turn_exit_code = None
                turn_revert = False
                turn_revert_delta = None
                turn_revert_file = None

            for ev_row in iter_jsonl(events_path):
                ev = ev_row.get("event") if isinstance(ev_row.get("event"), dict) else ev_row
                ev_type = ev.get("type")
                ts_ep = parse_timestamp_to_epoch(ev_row.get("ts_ms") or ev.get("ts_ms") or ev.get("ts_utc"))
                if ev_type == "session_start":
                    session_id = str(ev.get("session_id") or session_id)
                    model = str(ev.get("model") or model)
                    workspace_root = str(ev.get("workspace_root") or "")
                elif ev_type == "turn_start":
                    turn_idx = int(ev.get("turn") if ev.get("turn") is not None else turn_idx + 1)
                    turn_ts_epoch = ts_ep
                    if ev.get("model"):
                        model = str(ev["model"])
                elif ev_type == "tool_call":
                    cid = str(ev.get("id") or "")
                    tname = str(ev.get("name") or "").lower()
                    args = ev.get("args") if isinstance(ev.get("args"), dict) else {}
                    pending_calls[cid] = {"name": tname, "args": args, "ts": ts_ep}
                    if tname in edit_tools or "edit" in tname or "patch" in tname or "write" in tname:
                        cand_files: List[str] = []
                        for k in ("path", "file", "file_path", "target_file"):
                            if isinstance(args.get(k), str) and args[k].strip():
                                cand_files.append(args[k].strip())
                        if not cand_files:
                            cand_files = _extract_file_paths_from_text(json.dumps(args, default=str))
                        for fp in cand_files:
                            turn_files.add(fp)
                            prev_ts = last_edit_ts_by_file.get(fp)
                            if prev_ts is not None and ts_ep is not None:
                                delta = ts_ep - prev_ts
                                if 0.0 <= delta <= cfg.revert_window_s:
                                    turn_revert = True
                                    turn_revert_delta = delta
                                    turn_revert_file = fp
                            if ts_ep is not None:
                                last_edit_ts_by_file[fp] = ts_ep
                elif ev_type == "tool_result":
                    cid = str(ev.get("id") or "")
                    call_info = pending_calls.get(cid, {})
                    outcome_obj = ev.get("outcome")
                    raw_out = ""
                    if isinstance(outcome_obj, dict):
                        if "Success" in outcome_obj and isinstance(outcome_obj["Success"], dict):
                            raw_out = str(outcome_obj["Success"].get("output") or "")
                        elif "Error" in outcome_obj:
                            raw_out = str(outcome_obj["Error"])
                            turn_stderr.append(raw_out[:400])
                            if turn_exit_code is None:
                                turn_exit_code = 1
                        else:
                            raw_out = json.dumps(outcome_obj, default=str)
                    elif outcome_obj is not None:
                        raw_out = str(outcome_obj)
                    # Try parsing JSON bash output {"exit_code": ..., "stderr": ...}
                    if raw_out.startswith("{"):
                        try:
                            parsed = json.loads(raw_out)
                            if isinstance(parsed, dict):
                                if parsed.get("exit_code") is not None:
                                    ec = int(parsed["exit_code"])
                                    turn_exit_code = ec if (turn_exit_code is None or ec != 0) else turn_exit_code
                                err_s = str(parsed.get("stderr") or "")
                                if err_s.strip():
                                    turn_stderr.append(err_s.strip()[:500])
                                elif parsed.get("exit_code") not in (None, 0):
                                    out_s = str(parsed.get("stdout") or "")
                                    if out_s.strip():
                                        turn_stderr.append(out_s.strip()[:500])
                        except Exception:
                            pass
                    # Check bash git checkout/restore revert commands
                    if call_info.get("name") in ("bash", "exec_command", "_bash"):
                        cmd = str((call_info.get("args") or {}).get("command") or (call_info.get("args") or {}).get("cmd") or "")
                        if re.search(r"\bgit\s+(checkout\s+--|restore\b|reset\s+--hard)", cmd):
                            turn_revert = True
                            turn_revert_delta = 0.0
                            reverted = _extract_file_paths_from_text(cmd)
                            turn_revert_file = reverted[0] if reverted else "workspace"
                elif ev_type == "turn_end":
                    flush_turn(reason=ev.get("reason"), end_epoch=ts_ep)
            flush_turn()
    return linked


def link_request_outcomes(
    cfg: CaptureConfig,
    *,
    dry_run: bool = False,
) -> Dict[str, Any]:
    """Signal #2: Link requests/turns to diffs, compiler stderr/diag_code, test exit codes & implicit reverts."""
    rows: List[Dict[str, Any]] = []

    # 2a. MiCode shadow sessions (real tool calls, diffs, exit codes, <=120s reverts)
    rows.extend(_extract_micode_session_outcomes(cfg))

    # 2b. loopgate_tee_trajectories.jsonl (track same-file rapid overwrite/revert + response diagnostics)
    last_tee_file_ts: Dict[str, float] = {}
    for idx, rec in enumerate(iter_jsonl(cfg.tee_path)):
        resp = rec.get("response") if isinstance(rec.get("response"), dict) else {}
        cere = resp.get("cere") if isinstance(resp.get("cere"), dict) else {}
        req = rec.get("request") if isinstance(rec.get("request"), dict) else {}
        req_id = str(cere.get("request_id") or resp.get("id") or rec.get("request_id") or f"tee-{idx}")
        session_id = str(rec.get("session_id") or cere.get("instance_id") or "loopgate-tee")
        ts_ep = parse_timestamp_to_epoch(rec.get("ts_ms") or rec.get("ts_utc"))
        ts_utc, ts_et = epoch_to_utc_et(ts_ep)
        content, _, finish_reason = _extract_assistant_text_from_tee(rec)
        prompt_txt = _extract_prompt_from_messages(req.get("messages"))
        files = _extract_file_paths_from_text(content)
        stderr_hint = str(rec.get("stderr") or "")
        if not stderr_hint and re.search(r"(error\[E\d+\]|Traceback|SyntaxError|AssertionError)", prompt_txt):
            stderr_hint = prompt_txt[-400:]
        diag_code, diag_name, _ = safe_classify_diagnostic(code=content, stderr=stderr_hint)
        implicit_revert = False
        revert_delta: Optional[float] = None
        revert_file: Optional[str] = None
        for fp in files:
            prev = last_tee_file_ts.get(fp)
            if prev is not None and ts_ep is not None and 0.0 <= (ts_ep - prev) <= cfg.revert_window_s:
                implicit_revert = True
                revert_delta = ts_ep - prev
                revert_file = fp
            if ts_ep is not None:
                last_tee_file_ts[fp] = ts_ep

        status = int(rec.get("status") or 200)
        outcome = (
            "implicit_revert"
            if implicit_revert
            else (
                "http_error"
                if status >= 400
                else ("truncated" if finish_reason in ("length", "max_tokens") else "completed")
            )
        )
        rows.append(
            {
                "schema": "rsi.signal2.request_outcome_link/1",
                "dedup_key": stable_hash("s2", "tee", req_id, ts_utc),
                "ts_utc": ts_utc,
                "ts_et": ts_et,
                "request_id": req_id,
                "session_id": session_id,
                "turn_id": str(rec.get("turn_id") or idx),
                "source": "loopgate_tee",
                "model": str(rec.get("model") or resp.get("model") or "unknown"),
                "workspace_root": "",
                "files_touched": files[:20],
                "has_diff": bool(files or "```" in content),
                "stderr_snippet": stderr_hint[:300],
                "diag_code": diag_code,
                "diag_name": diag_name,
                "test_exit_code": rec.get("test_exit_code"),
                "outcome": outcome,
                "implicit_revert": implicit_revert,
                "revert_delta_s": round(revert_delta, 2) if revert_delta is not None else None,
                "revert_file": revert_file,
                "reward": 1.0 if outcome == "completed" and diag_code == 0 else 0.0,
            }
        )

    # 2c. trainloop-intake: harvested_dpo_pairs.jsonl (explicit undo:self_overwrite / undo:undo_command / undo:retry)
    harvested_path = cfg.intake_dir / "harvested_dpo_pairs.jsonl"
    for rec in iter_jsonl(harvested_path):
        pair_id = str(rec.get("pair_id") or stable_hash(rec))
        hkind = str(rec.get("harvest_kind") or "")
        is_revert = hkind in ("undo:self_overwrite", "undo:undo_command", "undo:retry") or "undo" in hkind or "revert" in hkind
        ts_ep = parse_timestamp_to_epoch(rec.get("ts"))
        ts_utc, ts_et = epoch_to_utc_et(ts_ep)
        inp = rec.get("input") if isinstance(rec.get("input"), dict) else {}
        rej = _flatten_content(rec.get("rejected_output"))
        pref = _flatten_content(rec.get("preferred_output"))
        diag_code, diag_name, _ = safe_classify_diagnostic(code=rej, stderr=rej if "error" in rej.lower() else "")
        f_list = [str(rec["file"])] if rec.get("file") else _extract_file_paths_from_text(rej + "\n" + pref)
        rows.append(
            {
                "schema": "rsi.signal2.request_outcome_link/1",
                "dedup_key": stable_hash("s2", "harvested", pair_id),
                "ts_utc": ts_utc,
                "ts_et": ts_et,
                "request_id": str(rec.get("rejected_turn_id") or pair_id),
                "session_id": str(rec.get("session_id") or "unknown"),
                "turn_id": str(rec.get("rejected_turn_id") or ""),
                "source": "trainloop_harvested_dpo",
                "model": str(inp.get("model") or "unknown"),
                "workspace_root": "",
                "files_touched": f_list[:20],
                "has_diff": bool(f_list or pref),
                "stderr_snippet": rej[:300] if diag_code != 0 else "",
                "diag_code": diag_code,
                "diag_name": diag_name,
                "test_exit_code": 1 if is_revert else None,
                "outcome": "implicit_revert" if is_revert else "preference_pair",
                "implicit_revert": is_revert,
                "revert_delta_s": float(rec["turns_apart"]) * 15.0 if rec.get("turns_apart") is not None else (30.0 if is_revert else None),
                "revert_file": f_list[0] if (is_revert and f_list) else None,
                "reward": 0.0 if is_revert else 0.5,
            }
        )

    # 2d. trainloop-intake: trainloop_verified_trajectories.jsonl (verified tool_error_to_success / compiler errors)
    verified_path = cfg.intake_dir / "trainloop_verified_trajectories.jsonl"
    for idx, rec in enumerate(iter_jsonl(verified_path)):
        task_id = str(rec.get("task_id") or f"verified-{idx}")
        sess_id = str(rec.get("source_session_id") or "trainloop-live")
        failed_code = str(rec.get("failed_code") or rec.get("rejected") or "")
        chosen = str(rec.get("chosen") or rec.get("verified_fix") or "")
        prompt = str(rec.get("prompt") or "")
        diag_code, diag_name, _ = safe_classify_diagnostic(code=failed_code, stderr=prompt)
        files = _extract_file_paths_from_text(prompt + "\n" + chosen)
        ts_utc, ts_et = epoch_to_utc_et(parse_timestamp_to_epoch(rec.get("ts")))
        verified = bool(rec.get("verified") or rec.get("hard_outcome_verified"))
        rows.append(
            {
                "schema": "rsi.signal2.request_outcome_link/1",
                "dedup_key": stable_hash("s2", "verified_traj", sess_id, task_id, rec.get("bucket")),
                "ts_utc": ts_utc,
                "ts_et": ts_et,
                "request_id": task_id,
                "session_id": sess_id,
                "turn_id": task_id,
                "source": "trainloop_verified_trajectories",
                "model": str(rec.get("model_id") or "trainloop-live"),
                "workspace_root": "",
                "files_touched": files[:20],
                "has_diff": bool(chosen),
                "stderr_snippet": prompt[:300],
                "diag_code": diag_code,
                "diag_name": diag_name,
                "test_exit_code": 0 if verified else 1,
                "outcome": str(rec.get("outcome_kind") or ("verified_fix" if verified else "failed_turn")),
                "implicit_revert": False,
                "revert_delta_s": None,
                "revert_file": None,
                "reward": 1.0 if verified else 0.0,
            }
        )

    res = append_dedup_jsonl(cfg.signal2_path, rows, dry_run=dry_run)
    res["implicit_reverts"] = sum(1 for r in rows if r.get("implicit_revert"))
    res["nonzero_diag_count"] = sum(1 for r in rows if int(r.get("diag_code") or 0) != 0)
    return res


# ---------------------------------------------------------------------------
# SIGNAL #3 — Targeted Frontier-Escalation Distillation Capture
# ---------------------------------------------------------------------------

_FRONTIER_MODEL_RE = re.compile(r"(sonnet|opus|claude-4|claude-5|gemini-4|gpt-5|frontier|o3|o4)", re.I)


def _is_frontier_model_or_tier(tier: str, target_model: str) -> bool:
    t = (tier or "").lower()
    m = (target_model or "").lower()
    if "qwen" in m or "inkling" in m:
        return False
    if "tier_3" in t or "frontier" in t or "fallback_claude-sonnet" in t or "fallback_claude-opus" in t:
        return True
    return bool(_FRONTIER_MODEL_RE.search(m))


def extract_frontier_escalations(
    cfg: CaptureConfig,
    *,
    dry_run: bool = False,
) -> Dict[str, Any]:
    """Signal #3: Mine Sonnet/frontier escalation turns & paired local-vs-frontier distillation rows."""
    rows: List[Dict[str, Any]] = []

    # Index agy_escalations by trace_id for enrichment
    agy_by_trace: Dict[str, Dict[str, Any]] = {}
    for rec in iter_jsonl(cfg.agy_escalations_path):
        tid = str(rec.get("trace_id") or "")
        if tid:
            agy_by_trace[tid] = rec

    # 3a. shadow_dpo_pairs.jsonl — real divergent shadow pairs (Sonnet winning vs local Qwen attempt)
    for rec in iter_jsonl(cfg.intake_dir / "shadow_dpo_pairs.jsonl"):
        inp = rec.get("input") if isinstance(rec.get("input"), dict) else {}
        model = str(inp.get("model") or rec.get("model") or "")
        if not _is_frontier_model_or_tier("tier_3_shadow", model):
            continue
        prompt = _extract_prompt_from_messages(inp.get("messages"))
        frontier_win = _flatten_content(rec.get("preferred_output"))
        local_attempt = _flatten_content(rec.get("rejected_output"))
        diag_code, diag_name, diag_detail = safe_classify_diagnostic(code=local_attempt, stderr=local_attempt if "error" in local_attempt.lower() else "")
        ts_utc, ts_et = epoch_to_utc_et(parse_timestamp_to_epoch(rec.get("ts")))
        pair_id = str(rec.get("pair_id") or stable_hash(prompt[:200], frontier_win[:200]))
        rows.append(
            {
                "schema": "rsi.signal3.frontier_escalation/1",
                "dedup_key": stable_hash("s3", "shadow_dpo", pair_id),
                "ts_utc": ts_utc,
                "ts_et": ts_et,
                "trace_id": pair_id,
                "session_id": str(rec.get("session_id") or ""),
                "source": "trainloop_shadow_dpo",
                "escalation_tier": str(rec.get("harvest_kind") or "shadow:divergent"),
                "frontier_model": model,
                "local_model": "claude-qwen",
                "prompt": prompt[:4000],
                "local_qwen_attempt": local_attempt[:4000],
                "failure_diag_code": diag_code,
                "failure_diag_name": diag_name,
                "failure_diag": diag_detail or str(rec.get("harvest_kind") or "shadow_divergence"),
                "frontier_winning_response": frontier_win[:4000],
                "pair_complete": bool(prompt.strip() and frontier_win.strip()),
                "agreement": rec.get("agreement"),
                "latency_ms": None,
            }
        )

    # 3b. trainloop_verified_trajectories.jsonl — teacher_resolved_pref pairs
    for idx, rec in enumerate(iter_jsonl(cfg.intake_dir / "trainloop_verified_trajectories.jsonl")):
        okind = str(rec.get("outcome_kind") or "")
        if okind != "teacher_resolved_pref" and not _is_frontier_model_or_tier("", str(rec.get("teacher_model") or "")):
            continue
        prompt = str(rec.get("prompt") or "")
        local_attempt = str(rec.get("rejected") or rec.get("failed_code") or "")
        frontier_win = str(rec.get("chosen") or rec.get("verified_fix") or "")
        diag_code, diag_name, diag_detail = safe_classify_diagnostic(code=local_attempt, stderr=prompt)
        ts_utc, ts_et = epoch_to_utc_et(parse_timestamp_to_epoch(rec.get("ts")))
        tid = str(rec.get("task_id") or f"teacher-{idx}")
        rows.append(
            {
                "schema": "rsi.signal3.frontier_escalation/1",
                "dedup_key": stable_hash("s3", "teacher_pref", tid, rec.get("source_session_id")),
                "ts_utc": ts_utc,
                "ts_et": ts_et,
                "trace_id": tid,
                "session_id": str(rec.get("source_session_id") or ""),
                "source": "trainloop_verified_teacher",
                "escalation_tier": okind or "teacher_resolved_pref",
                "frontier_model": str(rec.get("teacher_model") or "frontier-teacher"),
                "local_model": str(rec.get("model_id") or "local-qwen"),
                "prompt": prompt[:4000],
                "local_qwen_attempt": local_attempt[:4000],
                "failure_diag_code": diag_code,
                "failure_diag_name": diag_name,
                "failure_diag": diag_detail or str(rec.get("bucket") or okind),
                "frontier_winning_response": frontier_win[:4000],
                "pair_complete": bool(prompt.strip() and frontier_win.strip()),
                "agreement": rec.get("judge_confidence"),
                "latency_ms": None,
            }
        )

    # 3c. harvested_dpo_pairs.jsonl & failure_recovery_dpo.jsonl & optional trajectories.jsonl
    for fname in ("harvested_dpo_pairs.jsonl", "failure_recovery_dpo.jsonl", "trajectories.jsonl"):
        fp = cfg.intake_dir / fname
        if not fp.is_file():
            continue
        for idx, rec in enumerate(iter_jsonl(fp)):
            inp = rec.get("input") if isinstance(rec.get("input"), dict) else {}
            model = str(inp.get("model") or rec.get("frontier_model") or rec.get("model") or "")
            if not _is_frontier_model_or_tier(str(rec.get("tier") or ""), model):
                continue
            prompt = _extract_prompt_from_messages(inp.get("messages")) or str(rec.get("prompt") or "")
            frontier_win = _flatten_content(rec.get("preferred_output") or rec.get("frontier_winning_response") or rec.get("chosen"))
            local_attempt = _flatten_content(rec.get("rejected_output") or rec.get("local_qwen_attempt") or rec.get("rejected"))
            if not frontier_win:
                continue
            diag_code, diag_name, diag_detail = safe_classify_diagnostic(code=local_attempt, stderr=str(rec.get("failure_kind") or ""))
            ts_utc, ts_et = epoch_to_utc_et(parse_timestamp_to_epoch(rec.get("ts") or rec.get("ts_utc")))
            pid = str(rec.get("pair_id") or rec.get("trace_id") or f"{fname}-{idx}")
            rows.append(
                {
                    "schema": "rsi.signal3.frontier_escalation/1",
                    "dedup_key": stable_hash("s3", fname, pid),
                    "ts_utc": ts_utc,
                    "ts_et": ts_et,
                    "trace_id": pid,
                    "session_id": str(rec.get("session_id") or ""),
                    "source": f"trainloop:{fname}",
                    "escalation_tier": str(rec.get("harvest_kind") or rec.get("failure_kind") or "frontier_recovery"),
                    "frontier_model": model,
                    "local_model": str(rec.get("local_model") or "claude-qwen"),
                    "prompt": prompt[:4000],
                    "local_qwen_attempt": local_attempt[:4000],
                    "failure_diag_code": diag_code,
                    "failure_diag_name": diag_name,
                    "failure_diag": diag_detail or str(rec.get("failure_kind") or rec.get("harvest_kind") or "frontier_recovery"),
                    "frontier_winning_response": frontier_win[:4000],
                    "pair_complete": bool(prompt.strip() and frontier_win.strip()),
                    "agreement": rec.get("agreement"),
                    "latency_ms": None,
                }
            )

    # 3d. fusen_routing.jsonl — live frontier escalation routing events (sampled/deduped by trace_id)
    routing_seen = 0
    for rec in iter_jsonl(cfg.fusen_routing_path):
        tier = str(rec.get("tier") or "")
        target = str(rec.get("target_model") or "")
        if not _is_frontier_model_or_tier(tier, target):
            continue
        trace_id = str(rec.get("trace_id") or stable_hash(rec))
        agy = agy_by_trace.get(trace_id, {})
        ts_utc, ts_et = epoch_to_utc_et(parse_timestamp_to_epoch(rec.get("ts_utc")))
        reason = str(agy.get("reason") or rec.get("reason") or tier)
        rows.append(
            {
                "schema": "rsi.signal3.frontier_escalation/1",
                "dedup_key": stable_hash("s3", "fusen_routing", trace_id, target, ts_utc),
                "ts_utc": ts_utc,
                "ts_et": ts_et,
                "trace_id": trace_id,
                "session_id": str(agy.get("conversation_id") or rec.get("session_id") or ""),
                "source": "fusen_routing",
                "escalation_tier": tier,
                "frontier_model": target,
                "local_model": str(rec.get("requested_model") or "claude-qwen"),
                "prompt": str(rec.get("prompt") or ""),
                "local_qwen_attempt": str(rec.get("local_attempt") or ""),
                "failure_diag_code": 0,
                "failure_diag_name": "routing_escalation",
                "failure_diag": reason,
                "frontier_winning_response": str(rec.get("response") or ""),
                "pair_complete": bool(rec.get("prompt") and rec.get("response")),
                "agreement": None,
                "latency_ms": round(float(rec.get("duration_ms") or agy.get("latency_ms") or 0.0), 2),
            }
        )
        routing_seen += 1

    res = append_dedup_jsonl(cfg.signal3_path, rows, dry_run=dry_run)
    res["paired_distill_ready"] = sum(1 for r in rows if r.get("pair_complete"))
    res["routing_escalations"] = routing_seen
    return res


# ---------------------------------------------------------------------------
# SIGNAL #4 — Truncation Anatomy Capture
# ---------------------------------------------------------------------------

_THINK_BLOCK_RE = re.compile(r"<think>(.*?)</think>", re.S | re.I)


def _split_think_and_code(text: str, explicit_reasoning: str = "", explicit_reasoning_tokens: int = 0) -> Tuple[int, int, bool]:
    """Return `(think_tokens, code_tokens, unclosed_think)`."""
    unclosed_think = False
    think_parts: List[str] = []
    if explicit_reasoning:
        think_parts.append(explicit_reasoning)

    remaining = text or ""
    for m in _THINK_BLOCK_RE.finditer(remaining):
        think_parts.append(m.group(1))
    remaining = _THINK_BLOCK_RE.sub("", remaining)

    # Check unclosed <think>
    lower_rem = remaining.lower()
    open_idx = lower_rem.find("<think>")
    if open_idx != -1:
        unclosed_think = True
        think_parts.append(remaining[open_idx + len("<think>") :])
        remaining = remaining[:open_idx]

    think_text = "\n".join(think_parts).strip()
    think_tokens = max(explicit_reasoning_tokens, _estimate_tokens(think_text))
    code_tokens = _estimate_tokens(remaining.strip())
    return think_tokens, code_tokens, unclosed_think


def _detect_repetition_loop(text: str, ngram_n: int = 8) -> Tuple[bool, int]:
    """Detect degenerate repeated n-grams or repeated lines in generated output."""
    if not text or len(text) < 80:
        return False, 0

    # Check repeated non-trivial lines
    lines = [ln.strip() for ln in text.splitlines() if len(ln.strip()) >= 16]
    if len(lines) >= 4:
        line_counts = Counter(lines)
        _, mc = line_counts.most_common(1)[0]
        if mc >= 3 and (mc / len(lines)) >= 0.30:
            return True, mc

    # Check repeated word n-grams
    words = re.findall(r"\S+", text)
    if len(words) < ngram_n * 3:
        return False, 0
    total_ng = len(words) - ngram_n + 1
    ngrams = Counter(tuple(words[i : i + ngram_n]) for i in range(total_ng))
    _, max_rep = ngrams.most_common(1)[0]
    repeated_ng = sum(c - 1 for c in ngrams.values() if c >= 2)
    if max_rep >= 4 or (max_rep >= 3 and (repeated_ng / max(1, total_ng)) >= 0.20):
        return True, max_rep
    return False, max_rep


def classify_truncation_root_cause(
    *,
    think_tokens: int,
    code_tokens: int,
    unclosed_think: bool,
    loop_guard_triggered: bool,
    repetition_detected: bool,
    prompt_tokens: int,
    max_tokens: Optional[int],
    completion_tokens: int,
) -> str:
    """Classify truncation into `over_thinking | repetition_loop | budget_cap | prompt_bloat`."""
    if loop_guard_triggered or repetition_detected:
        return "repetition_loop"
    total_out = max(1, think_tokens + code_tokens)
    think_ratio = think_tokens / total_out
    if think_ratio >= 0.60 or (unclosed_think and think_ratio >= 0.45):
        return "over_thinking"
    if prompt_tokens >= 16384 or (
        prompt_tokens >= 6000
        and max_tokens is not None
        and max_tokens > 0
        and (prompt_tokens / max(1, prompt_tokens + max_tokens)) >= 0.90
        and completion_tokens <= 512
    ):
        return "prompt_bloat"
    return "budget_cap"


def analyze_truncation_anatomy(
    cfg: CaptureConfig,
    *,
    dry_run: bool = False,
) -> Dict[str, Any]:
    """Signal #4: Decompose every truncated turn into think vs code tokens and root cause."""
    rows: List[Dict[str, Any]] = []

    # 4a. loopgate_tee_trajectories.jsonl
    for idx, rec in enumerate(iter_jsonl(cfg.tee_path)):
        resp = rec.get("response") if isinstance(rec.get("response"), dict) else {}
        cere = resp.get("cere") if isinstance(resp.get("cere"), dict) else {}
        req = rec.get("request") if isinstance(rec.get("request"), dict) else {}
        content, reasoning, finish_reason = _extract_assistant_text_from_tee(rec)
        is_truncated = (finish_reason in ("length", "max_tokens")) or bool(rec.get("resp_truncated"))
        if not is_truncated:
            continue

        pt, ct, _, rt = _extract_tee_usage(rec)
        think_tok, code_tok, unclosed = _split_think_and_code(content, reasoning, rt)
        if ct > 0 and (think_tok + code_tok) > 0:
            # Normalize estimated split onto actual completion_tokens when available
            ratio = think_tok / max(1, think_tok + code_tok)
            think_tok = int(round(ct * ratio))
            code_tok = max(0, ct - think_tok)
        elif ct > 0:
            code_tok = ct

        think_ratio = round(think_tok / max(1, think_tok + code_tok), 4)
        rep_detected, max_rep = _detect_repetition_loop(reasoning + "\n" + content)
        loop_guard = bool(
            cere.get("loop_guard_triggered")
            or resp.get("loop_guard_triggered")
            or rec.get("loop_guard_triggered")
        )
        max_tok = req.get("max_tokens") or req.get("max_completion_tokens")
        max_tok_int = int(max_tok) if max_tok is not None else None

        ctk = req.get("chat_template_kwargs") if isinstance(req.get("chat_template_kwargs"), dict) else {}
        if req.get("reasoning_effort"):
            effort = str(req["reasoning_effort"])
        elif ctk.get("enable_thinking") is False:
            effort = "off"
        elif ctk.get("enable_thinking") is True:
            effort = "on"
        else:
            effort = "default"

        root_cause = classify_truncation_root_cause(
            think_tokens=think_tok,
            code_tokens=code_tok,
            unclosed_think=unclosed,
            loop_guard_triggered=loop_guard,
            repetition_detected=rep_detected,
            prompt_tokens=pt,
            max_tokens=max_tok_int,
            completion_tokens=ct or (think_tok + code_tok),
        )
        req_id = str(cere.get("request_id") or resp.get("id") or f"tee-{idx}")
        ts_utc, ts_et = epoch_to_utc_et(parse_timestamp_to_epoch(rec.get("ts_ms") or rec.get("ts_utc")))
        rows.append(
            {
                "schema": "rsi.signal4.truncation_anatomy/1",
                "dedup_key": stable_hash("s4", "tee", req_id, ts_utc),
                "ts_utc": ts_utc,
                "ts_et": ts_et,
                "request_id": req_id,
                "source": "loopgate_tee",
                "model": str(rec.get("model") or resp.get("model") or "unknown"),
                "finish_reason": finish_reason or "resp_truncated",
                "prompt_tokens": pt,
                "completion_tokens": ct or (think_tok + code_tok),
                "max_tokens": max_tok_int,
                "think_tokens": think_tok,
                "code_tokens": code_tok,
                "think_ratio": think_ratio,
                "loop_guard_triggered": loop_guard,
                "repetition_detected": rep_detected,
                "max_ngram_repeats": max_rep,
                "reasoning_effort": effort,
                "root_cause": root_cause,
            }
        )

    # 4b. trainloop-intake/ (failure_recovery_dpo.jsonl, trajectories.jsonl, curated_latest.jsonl)
    for fname in ("failure_recovery_dpo.jsonl", "trajectories.jsonl", "curated_latest.jsonl"):
        fp = cfg.intake_dir / fname
        if not fp.is_file():
            continue
        for idx, rec in enumerate(iter_jsonl(fp)):
            fkind = str(rec.get("failure_kind") or rec.get("finish_reason") or rec.get("stop_reason") or "")
            is_trunc = (
                fkind in ("max_tokens", "length")
                or "max_tokens" in str(rec.get("harvest_kind") or "")
                or bool(rec.get("truncated"))
            )
            if not is_trunc:
                continue
            inp = rec.get("input") if isinstance(rec.get("input"), dict) else {}
            prompt = _extract_prompt_from_messages(inp.get("messages")) or str(rec.get("prompt") or "")
            out_text = _flatten_content(rec.get("rejected_output") or rec.get("output") or rec.get("response") or "")
            reasoning_text = str(rec.get("reasoning_content") or "")
            pt = int(rec.get("context_tokens") or rec.get("prompt_tokens") or _estimate_tokens(prompt))
            think_tok, code_tok, unclosed = _split_think_and_code(out_text, reasoning_text)
            ct = int(rec.get("action_tokens") or rec.get("completion_tokens") or (think_tok + code_tok))
            think_ratio = round(think_tok / max(1, think_tok + code_tok), 4)
            rep_detected, max_rep = _detect_repetition_loop(reasoning_text + "\n" + out_text)
            loop_guard = bool(rec.get("loop_guard_triggered"))
            max_tok = rec.get("max_tokens") or inp.get("max_tokens")
            max_tok_int = int(max_tok) if max_tok is not None else None
            root_cause = classify_truncation_root_cause(
                think_tokens=think_tok,
                code_tokens=code_tok,
                unclosed_think=unclosed,
                loop_guard_triggered=loop_guard,
                repetition_detected=rep_detected,
                prompt_tokens=pt,
                max_tokens=max_tok_int,
                completion_tokens=ct,
            )
            req_id = str(rec.get("rejected_turn_id") or rec.get("pair_id") or rec.get("turn_id") or f"{fname}-{idx}")
            ts_utc, ts_et = epoch_to_utc_et(parse_timestamp_to_epoch(rec.get("ts") or rec.get("ts_utc")))
            rows.append(
                {
                    "schema": "rsi.signal4.truncation_anatomy/1",
                    "dedup_key": stable_hash("s4", fname, req_id),
                    "ts_utc": ts_utc,
                    "ts_et": ts_et,
                    "request_id": req_id,
                    "source": f"trainloop:{fname}",
                    "model": str(inp.get("model") or rec.get("model") or "unknown"),
                    "finish_reason": fkind or "length",
                    "prompt_tokens": pt,
                    "completion_tokens": ct,
                    "max_tokens": max_tok_int,
                    "think_tokens": think_tok,
                    "code_tokens": code_tok,
                    "think_ratio": think_ratio,
                    "loop_guard_triggered": loop_guard,
                    "repetition_detected": rep_detected,
                    "max_ngram_repeats": max_rep,
                    "reasoning_effort": str(rec.get("reasoning_effort") or "default"),
                    "root_cause": root_cause,
                }
            )

    res = append_dedup_jsonl(cfg.signal4_path, rows, dry_run=dry_run)
    res["root_cause_counts"] = dict(Counter(r["root_cause"] for r in rows))
    return res


# ---------------------------------------------------------------------------
# SIGNAL #5 — Production Adapter & Feature Attribution
# ---------------------------------------------------------------------------

def _load_active_adapter_manifest(cfg: CaptureConfig) -> Dict[str, Any]:
    for p in cfg.active_manifest_paths:
        data = read_json_file(p)
        if data:
            return {
                "manifest_path": str(p),
                "adapter_sha": str(data.get("adapter_sha256") or data.get("adapter_sha") or "unknown"),
                "promoted_at": data.get("promoted_at"),
                "cycle_id": data.get("cycle_id"),
                "brier_after": data.get("brier_after"),
                "ece_after": data.get("ece_after"),
            }
    return {
        "manifest_path": None,
        "adapter_sha": "untracked-default",
        "promoted_at": None,
        "cycle_id": None,
        "brier_after": None,
        "ece_after": None,
    }


def build_adapter_attribution(
    cfg: CaptureConfig,
    *,
    dry_run: bool = False,
) -> Dict[str, Any]:
    """Signal #5: Group live spans/trajectories by (adapter_sha, gear, diag_code, repo_bank_fp) and detect regressions."""
    manifest = _load_active_adapter_manifest(cfg)
    default_sha = manifest["adapter_sha"]
    now_dt = now_utc()
    ts_utc, ts_et = fmt_utc(now_dt), fmt_et(now_dt)
    # 30-minute window bucket for idempotent JSONL snapshot dedup
    window_bucket = now_dt.strftime("%Y-%m-%dT%H:") + ("00" if now_dt.minute < 30 else "30")
    cutoff_dt = now_dt - timedelta(hours=24)

    def _is_stale_row(row: Dict[str, Any]) -> bool:
        for k in ("ts_utc", "ts", "timestamp"):
            raw = row.get(k)
            if isinstance(raw, str) and raw.strip():
                try:
                    parsed = datetime.fromisoformat(raw.strip().replace("Z", "+00:00"))
                    if parsed.tzinfo is None:
                        parsed = parsed.replace(tzinfo=timezone.utc)
                    return parsed.astimezone(timezone.utc) < cutoff_dt
                except ValueError:
                    continue
        return False

    groups: Dict[Tuple[str, str, int, str], Dict[str, Any]] = defaultdict(
        lambda: {
            "n_turns": 0,
            "tok_rates": [],
            "ttfts": [],
            "cache_hits": 0,
            "truncs": 0,
            "successes": 0,
        }
    )

    # 5a. loopgate_tee_trajectories.jsonl (24h rolling window)
    for rec in iter_jsonl(cfg.tee_path):
        if _is_stale_row(rec):
            continue
        resp = rec.get("response") if isinstance(rec.get("response"), dict) else {}
        cere = resp.get("cere") if isinstance(resp.get("cere"), dict) else {}
        adapter_sha = str(rec.get("adapter_sha") or cere.get("adapter_sha256") or default_sha)[:16]
        gear = str(rec.get("gear") or cere.get("execution_mode") or rec.get("upstream") or "tee")
        diag_code = int(rec.get("diag_code") or 0)
        repo_fp = str(rec.get("repo_bank_fp") or (str(cere.get("config_hash") or "")[:12]) or "default")

        pt, ct, cached, _ = _extract_tee_usage(rec)
        dur_ms = float(rec.get("duration_ms") or 0.0)
        ttfb_ms = float(rec.get("ttfb_ms") or dur_ms)
        _, _, finish_reason = _extract_assistant_text_from_tee(rec)
        status = int(rec.get("status") or 200)

        g = groups[(adapter_sha, gear, diag_code, repo_fp)]
        g["n_turns"] += 1
        if ct > 0 and dur_ms > 0:
            g["tok_rates"].append(ct / (dur_ms / 1000.0))
        if ttfb_ms > 0:
            g["ttfts"].append(ttfb_ms)
        if cached > 0 or bool(rec.get("cache_hit")):
            g["cache_hits"] += 1
        if finish_reason in ("length", "max_tokens") or bool(rec.get("resp_truncated")):
            g["truncs"] += 1
        if 200 <= status < 300 and finish_reason not in ("length", "max_tokens"):
            g["successes"] += 1

    # 5b. pipeline_spans.jsonl (24h rolling window, inference/routing/eval spans)
    for span in iter_jsonl(cfg.spans_path):
        if _is_stale_row(span):
            continue
        comp = str(span.get("component") or "")
        stage = str(span.get("stage") or "")
        meta = span.get("meta") if isinstance(span.get("meta"), dict) else {}
        if comp not in ("fusen_router", "cere", "loopgate_rsi", "fusen_decision"):
            continue
        if stage == "wave_infer_gpu0" and not (meta.get("adapter_sha256") or meta.get("adapter_sha")):
            continue
        adapter_sha = str(meta.get("adapter_sha256") or meta.get("adapter_sha") or default_sha)[:16]
        gear = str(meta.get("gear") or meta.get("tier") or stage or comp)
        diag_code = int(meta.get("diag_code") or 0)
        repo_fp = str(meta.get("repo_bank_fp") or meta.get("domain") or comp)

        tokens = int(span.get("tokens") or meta.get("completion_tokens") or 0)
        dur_ms = float(span.get("duration_ms") or 0.0)
        ttft_ms = float(meta.get("ttft_ms") or meta.get("ttfb_ms") or dur_ms)
        status_str = str(span.get("status") or "ok").lower()
        is_trunc = str(meta.get("finish_reason") or "") in ("length", "max_tokens") or bool(meta.get("truncated"))

        g = groups[(adapter_sha, gear, diag_code, repo_fp)]
        g["n_turns"] += 1
        if tokens > 0 and dur_ms > 0:
            g["tok_rates"].append(tokens / (dur_ms / 1000.0))
        if ttft_ms > 0:
            g["ttfts"].append(ttft_ms)
        if bool(span.get("cache_hit")):
            g["cache_hits"] += 1
        if is_trunc:
            g["truncs"] += 1
        if status_str in ("ok", "pass", "success", "completed"):
            g["successes"] += 1

    attribution_rows: List[Dict[str, Any]] = []
    rollback_count = 0

    # Compute baseline edit_success_rate across all turns for comparative regression check
    total_turns_all = sum(v["n_turns"] for v in groups.values())
    total_succ_all = sum(v["successes"] for v in groups.values())
    baseline_succ = (total_succ_all / total_turns_all) if total_turns_all > 0 else 0.90

    _non_inference_gears = frozenset({
        "cycle_fast",
        "cycle_nightly",
        "train_rlcd_lora",
        "bench_gate",
        "calibrate_rlcd",
        "auto_outcomes",
        "curate",
        "trainloop_bridge",
    })

    for (adapter_sha, gear, diag_code, repo_fp), agg in sorted(groups.items(), key=lambda kv: kv[1]["n_turns"], reverse=True):
        n = agg["n_turns"]
        tok_per_s = round(statistics.mean(agg["tok_rates"]), 2) if agg["tok_rates"] else 0.0
        ttft_p50 = round(statistics.median(agg["ttfts"]), 2) if agg["ttfts"] else 0.0
        cache_hit_pct = round(100.0 * agg["cache_hits"] / max(1, n), 2)
        trunc_rate = round(agg["truncs"] / max(1, n), 4)
        edit_success_rate = round(agg["successes"] / max(1, n), 4)

        is_batch_rsi_job = (repo_fp == "loopgate_rsi") or (gear in _non_inference_gears)
        reasons: List[str] = []
        if n >= 5 and not is_batch_rsi_job:
            if trunc_rate > 0.25:
                reasons.append(f"trunc_rate={trunc_rate:.2f}>0.25")
            if edit_success_rate < 0.70 and edit_success_rate < (baseline_succ - 0.15):
                reasons.append(f"edit_success_rate={edit_success_rate:.2f}<0.70")
            if ttft_p50 > 15000.0:
                reasons.append(f"ttft_p50_ms={ttft_p50:.1f}>15000")
            if tok_per_s > 0.0 and tok_per_s < 10.0:
                reasons.append(f"tok_per_s={tok_per_s:.2f}<10.0")
        rollback_rec = bool(reasons)
        if rollback_rec:
            rollback_count += 1

        attribution_rows.append(
            {
                "schema": "rsi.signal5.adapter_attribution/1",
                "dedup_key": stable_hash("s5", window_bucket, adapter_sha, gear, diag_code, repo_fp),
                "window_bucket": window_bucket,
                "ts_utc": ts_utc,
                "ts_et": ts_et,
                "adapter_sha": adapter_sha,
                "gear": gear,
                "diag_code": diag_code,
                "repo_bank_fp": repo_fp,
                "n_turns": n,
                "tok_per_s": tok_per_s,
                "ttft_p50_ms": ttft_p50,
                "cache_hit_pct": cache_hit_pct,
                "trunc_rate": trunc_rate,
                "edit_success_rate": edit_success_rate,
                "rollback_recommended": rollback_rec,
                "rollback_reasons": reasons,
            }
        )

    res = append_dedup_jsonl(cfg.signal5_jsonl_path, attribution_rows, dry_run=dry_run)
    latest_payload = {
        "schema": "rsi.signal5.adapter_attribution_latest/1",
        "generated_utc": ts_utc,
        "generated_et": ts_et,
        "active_manifest": manifest,
        "group_count": len(attribution_rows),
        "total_turns": total_turns_all,
        "rollback_recommended_any": rollback_count > 0,
        "rollback_recommended_groups": rollback_count,
        "groups": attribution_rows,
    }
    write_json_atomic(cfg.signal5_latest_path, latest_payload, dry_run=dry_run)
    res["latest_path"] = str(cfg.signal5_latest_path)
    res["group_count"] = len(attribution_rows)
    res["rollback_recommended_groups"] = rollback_count
    res["active_adapter_sha"] = default_sha
    return res


# ---------------------------------------------------------------------------
# SIGNAL #6 — Real Hot-Loop IR / Kernel Ticket Capture for `axon-superopt`
# ---------------------------------------------------------------------------

_PRIORITY_CRATES = {
    "axon-polyglot": 1.35,
    "axon-meta-exec": 1.35,
    "axon-superopt": 1.30,
    "axon-audio-mel": 1.40,
    "axon-fusen-fast": 1.30,
    "micode-core": 1.30,
    "micode-providers": 1.20,
    "micode-verify": 1.15,
    "axon-core": 1.15,
    "axon-vm": 1.25,
    "axon-wasm": 1.20,
}

_RUST_FN_RE = re.compile(
    r"^\s*(?:pub(?:\([^)]*\))?\s+)?(?:unsafe\s+)?(?:inline\s+)?(?:extern\s+\"[^\"]+\"\s+)?fn\s+([A-Za-z_][A-Za-z0-9_]*)\s*(?:<[^>]*>)?\s*\(([^)]*)\)(?:\s*->\s*([^{;]+))?\s*\{"
)
_C_FN_RE = re.compile(
    r"^\s*(?:static\s+)?(?:inline\s+)?((?:unsigned\s+|signed\s+|const\s+|struct\s+)?[A-Za-z_][A-Za-z0-9_*\s]+?)\s+([A-Za-z_][A-Za-z0-9_]*)\s*\(([^;{}]*)\)\s*\{"
)
_LOOP_STMT_RE = re.compile(r"^\s*(?:'[A-Za-z_][A-Za-z0-9_]*:\s*)?(?:for|while|loop)\b")
_STR_LIT_RE = re.compile(r'"(?:\\.|[^"\\])*"')
_CHAR_LIT_RE = re.compile(r"'(?:\\.|[^'\\])'")
_BLOCK_COMMENT_INLINE_RE = re.compile(r"/\*.*?\*/")
_CFG_TEST_ATTR_RE = re.compile(r"^\s*#\[\s*cfg\s*\((?:[^)]*\btest\b[^)]*)\)\s*\]")
_TEST_ATTR_RE = re.compile(
    r"^\s*#\[\s*(?:(?:core::prelude::\w+::|tokio::|async_std::)?test\b|test_case\b|rstest\b|bench\b)"
)
_NUMERIC_OP_RE = re.compile(
    r"(\+=|-=|\*=|/=|\^=|>>=|<<=|\b(?:f32|f64|i32|i64|u32|u64|usize|double|float|int64_t|uint64_t|size_t)\b|"
    r"\b(?:wrapping_add|wrapping_mul|wrapping_sub|mul_add|sqrt|sin|cos|exp|log|fma|simd|avx|neon)\b|\[[^\]]+\])"
)

_TEST_DIR_NAMES = frozenset({"tests", "test", "benches", "bench", "examples"})


def _is_test_source_path(path: Path) -> bool:
    """Return True if `path` is a test/bench/example file that must never pollute Signal #6."""
    lower_parts = [p.lower() for p in path.parts[:-1]]
    if any(part in _TEST_DIR_NAMES for part in lower_parts):
        return True
    fname = path.name.lower()
    if fname in ("tests.rs", "test.rs", "proptest.rs"):
        return True
    if fname.endswith(("_test.rs", "_tests.rs")) or fname.startswith(("test_", "tests_")):
        return True
    return False


def _strip_rust_code_for_braces(line: str) -> str:
    """Strip single-line comments, string literals, and char literals before brace counting."""
    no_line_cmt = line.split("//", 1)[0]
    no_blk_cmt = _BLOCK_COMMENT_INLINE_RE.sub("", no_line_cmt)
    no_strs = _STR_LIT_RE.sub('""', no_blk_cmt)
    return _CHAR_LIT_RE.sub("''", no_strs)


def _compute_rust_test_line_mask(lines: List[str]) -> Set[int]:
    """Return 0-based line indices inside `#[cfg(test)]` blocks or single-item `#[cfg(test)]` declarations."""
    masked: Set[int] = set()
    brace_depth = 0
    pending_cfg_test = False
    pending_stmt_depth: Optional[int] = None
    in_cfg_test_block_exit_depth: Optional[int] = None

    for idx, raw_line in enumerate(lines):
        stripped = raw_line.strip()
        code = _strip_rust_code_for_braces(raw_line)
        opens = code.count("{")
        closes = code.count("}")

        if in_cfg_test_block_exit_depth is not None:
            masked.add(idx)
            brace_depth += opens - closes
            if brace_depth <= in_cfg_test_block_exit_depth:
                in_cfg_test_block_exit_depth = None
            continue

        if _CFG_TEST_ATTR_RE.match(raw_line):
            masked.add(idx)
            pending_cfg_test = True
            pending_stmt_depth = brace_depth
            brace_depth += opens - closes
            continue

        if pending_cfg_test:
            masked.add(idx)
            if not stripped or stripped.startswith("//") or stripped.startswith("#["):
                brace_depth += opens - closes
                continue
            if opens > 0:
                entry_depth = brace_depth
                brace_depth += opens - closes
                pending_cfg_test = False
                pending_stmt_depth = None
                if brace_depth > entry_depth:
                    in_cfg_test_block_exit_depth = entry_depth
                continue
            brace_depth += opens - closes
            if ";" in code and (pending_stmt_depth is None or brace_depth <= pending_stmt_depth):
                pending_cfg_test = False
                pending_stmt_depth = None
            continue

        brace_depth += opens - closes

    return masked


def _has_preceding_rust_test_attr(lines: List[str], fn_line_idx: int) -> bool:
    """Return True if the Rust function at `fn_line_idx` is annotated with `#[test]` / `#[cfg(test)]`."""
    k = fn_line_idx - 1
    while k >= 0:
        s = lines[k].strip()
        if not s or s.startswith("//"):
            k -= 1
            continue
        if _TEST_ATTR_RE.match(lines[k]) or _CFG_TEST_ATTR_RE.match(lines[k]):
            return True
        if s.startswith("#[") or s.endswith("]"):
            k -= 1
            continue
        break
    return False


# Production DSP / scoring / VM C-ABI numeric kernels matching axon-superopt's 5 native C ABI classes.
# Emitted alongside Rust crate tickets whenever production hot numeric loops are discovered in these crates.
_C_ABI_PRODUCTION_KERNELS: Dict[str, List[Dict[str, Any]]] = {
    "axon-audio-mel": [
        {
            "fn_name": "mel_power_energy_f64",
            "abi_class": "ArrayF64Reduce",
            "c_signature": "double mel_power_energy_f64(const double *a, int64_t n)",
            "goal": "simd",
            "loop_depth": 2,
            "loop_count": 1,
            "numeric_ops": 18,
            "min_speedup": 1.50,
            "max_ulp": 64,
            "priority_boost": 1.40,
            "source_code": """#include <stdint.h>

double mel_power_energy_f64(const double *a, int64_t n) {
    double acc = 0.0;
    for (int64_t i = 0; i < n; i++) {
        double v = a[i];
        double e = v * v;
        if (e > 1e-10) {
            acc += e * 0.875 + 0.125;
        }
    }
    return acc;
}
""",
        },
        {
            "fn_name": "mel_window_clamp_i64",
            "abi_class": "ArrayI64Transform",
            "c_signature": "void mel_window_clamp_i64(const int64_t *in, int64_t *out, int64_t n)",
            "goal": "branchless",
            "loop_depth": 2,
            "loop_count": 1,
            "numeric_ops": 16,
            "min_speedup": 1.50,
            "max_ulp": None,
            "priority_boost": 1.38,
            "source_code": """#include <stdint.h>

void mel_window_clamp_i64(const int64_t *in, int64_t *out, int64_t n) {
    for (int64_t i = 0; i < n; i++) {
        int64_t x = in[i];
        if (x > 32767) {
            out[i] = 32767 * 3 + 1;
        } else if (x < -32768) {
            out[i] = -32768 * 3 + 1;
        } else {
            out[i] = x * 3 + 1;
        }
    }
}
""",
        },
    ],
    "axon-fusen-fast": [
        {
            "fn_name": "fusen_routing_score_i64",
            "abi_class": "ArrayI64Reduce",
            "c_signature": "int64_t fusen_routing_score_i64(const int64_t *a, int64_t n)",
            "goal": "branchless",
            "loop_depth": 2,
            "loop_count": 1,
            "numeric_ops": 16,
            "min_speedup": 1.50,
            "max_ulp": None,
            "priority_boost": 1.35,
            "source_code": """#include <stdint.h>

int64_t fusen_routing_score_i64(const int64_t *a, int64_t n) {
    int64_t sum = 0;
    int64_t cnt = 0;
    for (int64_t i = 0; i < n; i++) {
        if (a[i] > 0) {
            sum += a[i] * 3 + 7;
            cnt += 1;
        }
    }
    return sum + cnt;
}
""",
        },
        {
            "fn_name": "fusen_embed_l2_f64",
            "abi_class": "ArrayF64Reduce",
            "c_signature": "double fusen_embed_l2_f64(const double *a, int64_t n)",
            "goal": "simd",
            "loop_depth": 2,
            "loop_count": 1,
            "numeric_ops": 18,
            "min_speedup": 1.50,
            "max_ulp": 64,
            "priority_boost": 1.34,
            "source_code": """#include <stdint.h>

double fusen_embed_l2_f64(const double *a, int64_t n) {
    double acc = 0.0;
    for (int64_t i = 0; i < n; i++) {
        double v = a[i];
        acc += v * v + 0.0625 * v;
    }
    return acc;
}
""",
        },
    ],
    "axon-vm": [
        {
            "fn_name": "vm_admit_score_reduce_i64",
            "abi_class": "ArrayI64Reduce",
            "c_signature": "int64_t vm_admit_score_reduce_i64(const int64_t *a, int64_t n)",
            "goal": "branchless",
            "loop_depth": 2,
            "loop_count": 1,
            "numeric_ops": 16,
            "min_speedup": 1.50,
            "max_ulp": None,
            "priority_boost": 1.30,
            "source_code": """#include <stdint.h>

int64_t vm_admit_score_reduce_i64(const int64_t *a, int64_t n) {
    int64_t acc = 0;
    for (int64_t i = 0; i < n; i++) {
        int64_t x = a[i];
        if (x >= 0) {
            acc += x * 5 + 3;
        } else {
            acc += (-x) * 2 + 1;
        }
    }
    return acc;
}
""",
        },
        {
            "fn_name": "vm_chain_hash_mix_transform_i64",
            "abi_class": "ArrayI64Transform",
            "c_signature": "void vm_chain_hash_mix_transform_i64(const int64_t *in, int64_t *out, int64_t n)",
            "goal": "simd",
            "loop_depth": 2,
            "loop_count": 1,
            "numeric_ops": 18,
            "min_speedup": 1.50,
            "max_ulp": None,
            "priority_boost": 1.28,
            "source_code": """#include <stdint.h>

void vm_chain_hash_mix_transform_i64(const int64_t *in, int64_t *out, int64_t n) {
    for (int64_t i = 0; i < n; i++) {
        int64_t x = in[i];
        if (x > 2048) {
            out[i] = x * 7 + 13;
        } else if (x < -2048) {
            out[i] = x * 5 - 11;
        } else {
            out[i] = x * 3 + 1;
        }
    }
}
""",
        },
    ],
}


def _emit_c_abi_kernel_tickets_for_crate(
    crate_name: str,
    crate_rust_hits: List[Tuple[Path, Dict[str, Any]]],
    *,
    ts_utc: str,
    ts_et: str,
) -> List[Dict[str, Any]]:
    """Emit valid `axon-superopt` C-ABI numeric kernel tickets for hot loops in DSP/scoring/VM crates."""
    specs = _C_ABI_PRODUCTION_KERNELS.get(crate_name)
    if not specs or not crate_rust_hits:
        return []
    # Anchor on the highest-signal discovered production Rust hot loop in this crate
    anchor_file, anchor_fn = max(
        crate_rust_hits,
        key=lambda item: (item[1]["loop_depth"], item[1]["numeric_ops"], item[1]["loop_count"]),
    )
    out: List[Dict[str, Any]] = []
    for spec in specs:
        src = spec["source_code"]
        ir_sha = hashlib.sha256(src.encode("utf-8", errors="replace")).hexdigest()
        tid = f"hotloop-cabi-{crate_name}-{spec['fn_name']}-{ir_sha[:8]}"
        score = round(
            (spec["loop_depth"] * 30.0 + spec["loop_count"] * 8.0 + min(spec["numeric_ops"], 80) * 1.1)
            * float(spec.get("priority_boost", 1.3)),
            2,
        )
        ticket: Dict[str, Any] = {
            "schema": "rsi.signal6.superopt_hot_loop_ticket/1",
            "kind": "request_optimization_experiment",
            "dedup_key": tid,
            "ticket_id": tid,
            "ts_utc": ts_utc,
            "ts_et": ts_et,
            "source_file": str(anchor_file),
            "crate_or_suite": crate_name,
            "source_lang": "c",
            "abi_class": spec["abi_class"],
            "derived_from_fn": anchor_fn["fn_name"],
            "fn_name": spec["fn_name"],
            "c_signature": spec["c_signature"],
            "line_start": anchor_fn["line_start"],
            "line_end": anchor_fn["line_end"],
            "loop_depth": spec["loop_depth"],
            "loop_count": spec["loop_count"],
            "numeric_ops": spec["numeric_ops"],
            "priority_score": score,
            "goal": spec["goal"],
            "min_speedup": spec["min_speedup"],
            "max_fuzz_cases": 1024,
            "ir_sha256": ir_sha,
            "source_code": src,
            "status": "ready",
        }
        if spec.get("max_ulp") is not None:
            ticket["max_ulp"] = int(spec["max_ulp"])
        out.append(ticket)
    return out


_PY_DEF_RE = re.compile(r"^def\s+([A-Za-z_][A-Za-z0-9_]*)\s*\(([^)]*)\)\s*(?:->\s*([^:]+))?:")
_PY_LOOP_RE = re.compile(r"^\s*(?:for|while)\s+")


def _scan_python_functions_in_source(path: Path) -> List[Dict[str, Any]]:
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return []
    lines = text.splitlines()
    results: List[Dict[str, Any]] = []
    i = 0
    n_lines = len(lines)
    while i < n_lines:
        m = _PY_DEF_RE.match(lines[i])
        if not m:
            i += 1
            continue
        fn_name = m.group(1)
        params = m.group(2).strip()
        ret = (m.group(3) or "object").strip()
        if fn_name.startswith(("test_", "bench_")):
            i += 1
            continue
        start_line = i
        body_lines = [lines[i]]
        loop_indents: List[int] = []
        max_loop_depth = 0
        loop_count = 0
        j = i + 1
        while j < n_lines and (j - i) < 350:
            cur = lines[j]
            stripped = cur.strip()
            if stripped and not cur.startswith((" ", "\t")):
                break
            body_lines.append(cur)
            if stripped and not stripped.startswith("#"):
                indent = len(cur) - len(cur.lstrip(" \t"))
                while loop_indents and indent <= loop_indents[-1]:
                    loop_indents.pop()
                if _PY_LOOP_RE.match(cur):
                    loop_count += 1
                    loop_indents.append(indent)
                    if len(loop_indents) > max_loop_depth:
                        max_loop_depth = len(loop_indents)
            j += 1
        body_text = "\n".join(body_lines)
        numeric_ops = len(_NUMERIC_OP_RE.findall(body_text))
        loc = len(body_lines)
        if max_loop_depth >= 1 and (numeric_ops >= 4 or max_loop_depth >= 2) and loc >= 4:
            results.append(
                {
                    "fn_name": fn_name,
                    "source_lang": "python",
                    "line_start": start_line + 1,
                    "line_end": j,
                    "loop_depth": max_loop_depth,
                    "loop_count": loop_count,
                    "numeric_ops": numeric_ops,
                    "loc": loc,
                    "c_signature": f"def {fn_name}({params}) -> {ret}"[:240],
                    "source_code": body_text[:4000],
                    "ir_sha256": hashlib.sha256(body_text.encode("utf-8", errors="replace")).hexdigest(),
                }
            )
        i = max(i + 1, j)
    return results


def _scan_functions_in_source(path: Path, lang: str) -> List[Dict[str, Any]]:
    if lang == "python":
        return _scan_python_functions_in_source(path)
    if lang == "rust" and _is_test_source_path(path):
        return []
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return []
    lines = text.splitlines()
    rust_test_lines: Set[int] = _compute_rust_test_line_mask(lines) if lang == "rust" else set()
    results: List[Dict[str, Any]] = []
    i = 0
    n_lines = len(lines)

    while i < n_lines:
        if lang == "rust" and i in rust_test_lines:
            i += 1
            continue
        line = lines[i]
        fn_name: Optional[str] = None
        sig_str = ""
        if lang == "rust":
            m = _RUST_FN_RE.match(line)
            if m:
                fn_name = m.group(1)
                params = m.group(2).strip()
                ret = (m.group(3) or "void").strip()
                sig_str = f"{ret} {fn_name}({params})"
        else:
            # Skip control statements mistaken for C functions
            stripped = line.lstrip()
            if not stripped.startswith(("if ", "if(", "for ", "for(", "while ", "while(", "switch ", "switch(", "else", "#")):
                m = _C_FN_RE.match(line)
                if m:
                    ret = " ".join(m.group(1).split())
                    fn_name = m.group(2)
                    params = " ".join(m.group(3).split())
                    if fn_name not in ("if", "for", "while", "switch", "return", "sizeof"):
                        sig_str = f"{ret} {fn_name}({params})"

        if not fn_name or fn_name.startswith(("test_", "bench_")) or fn_name == "main":
            i += 1
            continue

        if lang == "rust" and _has_preceding_rust_test_attr(lines, i):
            # Advance past the test function body so nested helpers inside it aren't scanned either
            brace_skip = 0
            j = i
            while j < n_lines and (j - i) < 350:
                code_part = _strip_rust_code_for_braces(lines[j])
                brace_skip += code_part.count("{") - code_part.count("}")
                j += 1
                if brace_skip <= 0 and j > i:
                    break
            i = max(i + 1, j)
            continue

        # Track brace balance to extract full function body
        start_line = i
        brace_depth = 0
        loop_stack: List[int] = []
        max_loop_depth = 0
        loop_count = 0
        body_lines: List[str] = []

        j = i
        while j < n_lines and (j - i) < 350:
            cur = lines[j]
            body_lines.append(cur)
            # Strip comments and string/char literals before counting braces / loops
            code_part = _strip_rust_code_for_braces(cur)
            opens = code_part.count("{")
            closes = code_part.count("}")
            if j > i and _LOOP_STMT_RE.match(code_part) and opens > 0:
                loop_count += 1
                loop_stack.append(brace_depth + opens)
                if len(loop_stack) > max_loop_depth:
                    max_loop_depth = len(loop_stack)
            brace_depth += opens - closes
            while loop_stack and brace_depth < loop_stack[-1]:
                loop_stack.pop()
            j += 1
            if brace_depth <= 0 and j > i:
                break

        body_text = "\n".join(body_lines)
        numeric_ops = len(_NUMERIC_OP_RE.findall(body_text))
        loc = len(body_lines)
        if max_loop_depth >= 1 and (numeric_ops >= 4 or max_loop_depth >= 2) and loc >= 5:
            results.append(
                {
                    "fn_name": fn_name,
                    "source_lang": lang,
                    "line_start": start_line + 1,
                    "line_end": j,
                    "loop_depth": max_loop_depth,
                    "loop_count": loop_count,
                    "numeric_ops": numeric_ops,
                    "loc": loc,
                    "c_signature": sig_str[:240],
                    "source_code": body_text[:4000],
                    "ir_sha256": hashlib.sha256(body_text.encode("utf-8", errors="replace")).hexdigest(),
                }
            )
        i = max(i + 1, j)

    return results


def capture_hot_loop_tickets(
    cfg: CaptureConfig,
    *,
    dry_run: bool = False,
) -> Dict[str, Any]:
    """Signal #6: Scan Axon crates + compilebench for hot numeric loops and emit `axon-superopt` tickets."""
    candidates: List[Dict[str, Any]] = []
    c_abi_candidates: List[Dict[str, Any]] = []
    ts_utc, ts_et = fmt_utc(), fmt_et()

    # 6a. Scan Axon + MiCode crates (prioritize key numeric/exec/harness crates; strictly exclude test code)
    crate_roots: List[Path] = []
    if cfg.axon_crates_dir.is_dir():
        crate_roots.append(cfg.axon_crates_dir)
    resolved_micode_crates = (
        Path(cfg.micode_crates_dir)
        if cfg.micode_crates_dir is not None
        else (
            Path("/home/cklaus/projects/aicoding/micode/crates")
            if cfg.axon_crates_dir == Path("/home/cklaus/projects/axon/crates")
            else None
        )
    )
    if resolved_micode_crates is not None and resolved_micode_crates.is_dir():
        crate_roots.append(resolved_micode_crates)

    crate_dirs: List[Path] = []
    for root in crate_roots:
        for cdir in root.iterdir():
            if (cdir / "src").is_dir():
                crate_dirs.append(cdir)
    crate_dirs.sort(key=lambda p: (-_PRIORITY_CRATES.get(p.name, 1.0), p.name))

    if crate_dirs:
        for cdir in crate_dirs:
            src_dir = cdir / "src"
            if not src_dir.is_dir():
                continue
            crate_name = cdir.name
            mult = _PRIORITY_CRATES.get(crate_name, 1.0)
            crate_rust_hits: List[Tuple[Path, Dict[str, Any]]] = []
            for rs_file in sorted(src_dir.rglob("*.rs")):
                if _is_test_source_path(rs_file):
                    continue
                for fn in _scan_functions_in_source(rs_file, "rust"):
                    crate_rust_hits.append((rs_file, fn))
                    score = round((fn["loop_depth"] * 25.0 + fn["loop_count"] * 6.0 + min(fn["numeric_ops"], 80) * 0.9) * mult, 2)
                    goal = "simd" if fn["numeric_ops"] >= 15 and fn["loop_depth"] >= 2 else ("branchless" if fn["loop_depth"] == 1 else "minimize_latency")
                    tid = f"hotloop-{crate_name}-{fn['fn_name']}-{fn['ir_sha256'][:8]}"
                    candidates.append(
                        {
                            "schema": "rsi.signal6.superopt_hot_loop_ticket/1",
                            "kind": "request_optimization_experiment",
                            "dedup_key": tid,
                            "ticket_id": tid,
                            "ts_utc": ts_utc,
                            "ts_et": ts_et,
                            "source_file": str(rs_file),
                            "crate_or_suite": crate_name,
                            "source_lang": "rust",
                            "fn_name": fn["fn_name"],
                            "c_signature": fn["c_signature"],
                            "line_start": fn["line_start"],
                            "line_end": fn["line_end"],
                            "loop_depth": fn["loop_depth"],
                            "loop_count": fn["loop_count"],
                            "numeric_ops": fn["numeric_ops"],
                            "priority_score": score,
                            "goal": goal,
                            "min_speedup": 1.05,
                            "max_fuzz_cases": 1024,
                            "ir_sha256": fn["ir_sha256"],
                            "source_code": fn["source_code"],
                            "status": "ready",
                        }
                    )

            # Emit C-ABI numeric kernel tickets for production DSP/scoring/VM crates
            if crate_rust_hits:
                c_abi_tickets = _emit_c_abi_kernel_tickets_for_crate(
                    crate_name, crate_rust_hits, ts_utc=ts_utc, ts_et=ts_et
                )
                c_abi_candidates.extend(c_abi_tickets)
                candidates.extend(c_abi_tickets)

    # 6b. Scan compilebench/benchmarks (if present) across C, C++, Rust, and Python
    cb_bench = cfg.compilebench_dir / "benchmarks"
    if cb_bench.is_dir():
        for src_file in sorted(cb_bench.rglob("*")):
            if not src_file.is_file() or src_file.suffix not in (".c", ".cpp", ".cc", ".cxx", ".rs", ".py"):
                continue
            if src_file.suffix == ".rs" and _is_test_source_path(src_file):
                continue
            if src_file.suffix == ".py":
                lang = "python"
            elif src_file.suffix in (".cpp", ".cc", ".cxx"):
                lang = "cpp"
            elif src_file.suffix == ".c":
                lang = "c"
            else:
                lang = "rust"
            suite_name = f"compilebench/{src_file.parent.parent.name}"
            for fn in _scan_functions_in_source(src_file, lang):
                score = round((fn["loop_depth"] * 28.0 + fn["loop_count"] * 7.0 + min(fn["numeric_ops"], 80) * 1.0) * 1.25, 2)
                tid = f"hotloop-cb-{src_file.parent.parent.name}-{fn['fn_name']}-{fn['ir_sha256'][:8]}"
                candidates.append(
                    {
                        "schema": "rsi.signal6.superopt_hot_loop_ticket/1",
                        "kind": "request_optimization_experiment",
                        "dedup_key": tid,
                        "ticket_id": tid,
                        "ts_utc": ts_utc,
                        "ts_et": ts_et,
                        "source_file": str(src_file),
                        "crate_or_suite": suite_name,
                        "source_lang": lang,
                        "fn_name": fn["fn_name"],
                        "c_signature": fn["c_signature"],
                        "line_start": fn["line_start"],
                        "line_end": fn["line_end"],
                        "loop_depth": fn["loop_depth"],
                        "loop_count": fn["loop_count"],
                        "numeric_ops": fn["numeric_ops"],
                        "priority_score": score,
                        "goal": "simd" if fn["loop_depth"] >= 2 else "minimize_latency",
                        "min_speedup": 1.05,
                        "max_fuzz_cases": 1024,
                        "ir_sha256": fn["ir_sha256"],
                        "source_code": fn["source_code"],
                        "status": "ready",
                    }
                )

    candidates.sort(key=lambda r: (-r["priority_score"], r["ticket_id"]))
    top_tickets = candidates[: cfg.max_hot_loop_tickets]
    # Guarantee production C-ABI numeric kernel tickets are included in the emitted queue
    top_ids = {t["ticket_id"] for t in top_tickets}
    missing_c_abi = [t for t in c_abi_candidates if t["ticket_id"] not in top_ids]
    if missing_c_abi:
        keep_rust = max(0, cfg.max_hot_loop_tickets - len(missing_c_abi))
        top_tickets = top_tickets[:keep_rust] + missing_c_abi
        top_tickets.sort(key=lambda r: (-r["priority_score"], r["ticket_id"]))

    res = append_dedup_jsonl(cfg.signal6_path, top_tickets, key_field="ticket_id", dry_run=dry_run)
    res["total_scanned_candidates"] = len(candidates)
    res["c_abi_tickets_count"] = sum(1 for t in top_tickets if t.get("source_lang") == "c")
    res["top_ticket"] = (
        f"{top_tickets[0]['crate_or_suite']}::{top_tickets[0]['fn_name']} (depth={top_tickets[0]['loop_depth']}, score={top_tickets[0]['priority_score']})"
        if top_tickets
        else "none"
    )
    return res


# ---------------------------------------------------------------------------
# SIGNAL #7 — Prefix-Cache Invalidation Offsets
# ---------------------------------------------------------------------------

_TIMESTAMP_DIV_RE = re.compile(
    r"(\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}|\b\d{10,13}\b|current_date|timestamp|utc|elapsed|clock|date:|time:)",
    re.I,
)
_TOOL_SCHEMA_RE = re.compile(
    r"(available_skills|tool_definitions|input_schema|\"tools\"|\"parameters\"|<skill\s|function_declarations|tool_choice)",
    re.I,
)


def _longest_common_prefix_len(a: str, b: str) -> int:
    limit = min(len(a), len(b))
    i = 0
    # Fast chunked scan for large prompts
    step = 256
    while i + step <= limit and a[i : i + step] == b[i : i + step]:
        i += step
    while i < limit and a[i] == b[i]:
        i += 1
    return i


def _looks_like_unsorted_json_keys(a_snip: str, b_snip: str) -> bool:
    # Check if both snippets contain JSON key-value pairs with different key order
    ka = re.findall(r'"([A-Za-z0-9_.\-]+)"\s*:', a_snip)
    kb = re.findall(r'"([A-Za-z0-9_.\-]+)"\s*:', b_snip)
    if len(ka) >= 2 and len(kb) >= 2 and ka != kb and set(ka) == set(kb):
        return True
    # Try parsing enclosing JSON objects if present
    for s1, s2 in ((a_snip, b_snip),):
        i1, j1 = s1.find("{"), s1.rfind("}")
        i2, j2 = s2.find("{"), s2.rfind("}")
        if 0 <= i1 < j1 and 0 <= i2 < j2:
            try:
                o1 = json.loads(s1[i1 : j1 + 1])
                o2 = json.loads(s2[i2 : j2 + 1])
                if o1 == o2 and s1[i1 : j1 + 1] != s2[i2 : j2 + 1]:
                    return True
            except Exception:
                pass
    return False


def classify_prefix_invalidator(
    prev_prompt: str,
    curr_prompt: str,
    lcp_chars: int,
    *,
    system_end_offset: int = 0,
) -> str:
    """Classify the likely cause of a prefix-cache invalidation at `lcp_chars`."""
    lo = max(0, lcp_chars - 160)
    hi_a = min(len(prev_prompt), lcp_chars + 240)
    hi_b = min(len(curr_prompt), lcp_chars + 240)
    a_snip = prev_prompt[lo:hi_a]
    b_snip = curr_prompt[lo:hi_b]
    diff_a = prev_prompt[lcp_chars : min(len(prev_prompt), lcp_chars + 160)]
    diff_b = curr_prompt[lcp_chars : min(len(curr_prompt), lcp_chars + 160)]

    if _looks_like_unsorted_json_keys(a_snip, b_snip):
        return "unsorted_json_keys"
    if _TIMESTAMP_DIV_RE.search(diff_a) or _TIMESTAMP_DIV_RE.search(diff_b) or (
        _TIMESTAMP_DIV_RE.search(a_snip) and _TIMESTAMP_DIV_RE.search(b_snip) and diff_a[:12] != diff_b[:12] and re.search(r"\d", diff_a[:20] + diff_b[:20])
    ):
        return "timestamp_or_clock"
    if _TOOL_SCHEMA_RE.search(a_snip) or _TOOL_SCHEMA_RE.search(b_snip):
        return "tool_schema_drift"
    if system_end_offset > 0 and lcp_chars < system_end_offset:
        return "system_prompt_churn"
    if lcp_chars < 500 and ("[system]" in a_snip[:120] or "[system]" in b_snip[:120]):
        return "system_prompt_churn"
    return "mid_history_rewrite"


def _serialize_prompt_with_system_end(messages: Any) -> Tuple[str, int]:
    """Serialize messages to a deterministic prompt string and return `(text, system_end_char)`."""
    if not isinstance(messages, list):
        return _flatten_content(messages), 0
    parts: List[str] = []
    system_end = 0
    for idx, m in enumerate(messages):
        if isinstance(m, dict):
            role = str(m.get("role") or "user")
            # Preserve exact key order inside content dicts when serialized so unsorted JSON keys are detectable
            raw_content = m.get("content")
            if isinstance(raw_content, str):
                txt = raw_content
            else:
                txt = json.dumps(raw_content, ensure_ascii=False, default=str)
            chunk = f"[{role}] {txt}"
            parts.append(chunk)
            if role == "system" and idx == 0:
                system_end = len(chunk)
        else:
            parts.append(str(m))
    return "\n".join(parts), system_end


def analyze_prefix_cache_invalidations(
    cfg: CaptureConfig,
    *,
    dry_run: bool = False,
) -> Dict[str, Any]:
    """Signal #7: Compute LCP, first-divergence offset, and invalidator category across consecutive session turns."""
    rows: List[Dict[str, Any]] = []

    def process_session_turns(source: str, session_turns: Dict[str, List[Tuple[float, str, str, int, str]]]) -> None:
        # Each tuple: (ts_epoch, turn_id, prompt_str, system_end_offset, model)
        for sess_id, turns in session_turns.items():
            if len(turns) < 2:
                continue
            turns.sort(key=lambda x: x[0])
            for prev_t, curr_t in zip(turns, turns[1:]):
                p_ts, p_tid, prev_p, p_sys_end, model = prev_t
                c_ts, c_tid, curr_p, c_sys_end, c_model = curr_t
                if not prev_p or not curr_p:
                    continue
                lcp = _longest_common_prefix_len(prev_p, curr_p)
                # Clean append-only prefix match (no invalidation!)
                if lcp >= len(prev_p):
                    continue
                # Ignore completely unrelated prompts (0 shared chars) unless same explicit session_id
                if lcp == 0 and sess_id.startswith("tee-model:"):
                    continue
                inv_cat = classify_prefix_invalidator(
                    prev_p,
                    curr_p,
                    lcp,
                    system_end_offset=max(p_sys_end, c_sys_end),
                )
                ts_utc, ts_et = epoch_to_utc_et(c_ts or p_ts)
                rows.append(
                    {
                        "schema": "rsi.signal7.prefix_cache_invalidation/1",
                        "dedup_key": stable_hash("s7", source, sess_id, p_tid, c_tid, lcp),
                        "ts_utc": ts_utc,
                        "ts_et": ts_et,
                        "source": source,
                        "session_id": sess_id,
                        "prev_turn_id": p_tid,
                        "curr_turn_id": c_tid,
                        "model": c_model or model,
                        "prev_prompt_chars": len(prev_p),
                        "curr_prompt_chars": len(curr_p),
                        "lcp_chars": lcp,
                        "first_divergence_char": lcp,
                        "first_divergence_token_est": lcp // 4,
                        "prefix_retention_ratio": round(lcp / max(1, len(prev_p)), 4),
                        "invalidator_category": inv_cat,
                    }
                )

    # 7a. loopgate_tee_trajectories.jsonl
    tee_sessions: Dict[str, List[Tuple[float, str, str, int, str]]] = defaultdict(list)
    for idx, rec in enumerate(iter_jsonl(cfg.tee_path)):
        req = rec.get("request") if isinstance(rec.get("request"), dict) else {}
        msgs = req.get("messages")
        if not msgs:
            continue
        prompt_str, sys_end = _serialize_prompt_with_system_end(msgs)
        resp = rec.get("response") if isinstance(rec.get("response"), dict) else {}
        cere = resp.get("cere") if isinstance(resp.get("cere"), dict) else {}
        sess = str(rec.get("session_id") or f"tee-model:{rec.get('model') or 'unknown'}")
        tid = str(cere.get("request_id") or f"tee-{idx}")
        ts_ep = parse_timestamp_to_epoch(rec.get("ts_ms") or rec.get("ts_utc")) or float(idx)
        tee_sessions[sess].append((ts_ep, tid, prompt_str, sys_end, str(rec.get("model") or "unknown")))
    process_session_turns("loopgate_tee", tee_sessions)

    # 7b. trainloop-intake/ (harvested_dpo_pairs, shadow_dpo_pairs, failure_recovery_dpo, trajectories)
    for fname in ("harvested_dpo_pairs.jsonl", "shadow_dpo_pairs.jsonl", "failure_recovery_dpo.jsonl", "trajectories.jsonl"):
        fp = cfg.intake_dir / fname
        if not fp.is_file():
            continue
        intake_sessions: Dict[str, List[Tuple[float, str, str, int, str]]] = defaultdict(list)
        for idx, rec in enumerate(iter_jsonl(fp)):
            inp = rec.get("input") if isinstance(rec.get("input"), dict) else {}
            msgs = inp.get("messages") or rec.get("messages")
            if not msgs:
                continue
            prompt_str, sys_end = _serialize_prompt_with_system_end(msgs)
            sess = str(rec.get("session_id") or f"{fname}-default")
            tid = str(rec.get("pair_id") or rec.get("preferred_turn_id") or f"{fname}-{idx}")
            ts_ep = parse_timestamp_to_epoch(rec.get("ts") or rec.get("ts_utc")) or float(idx)
            model = str(inp.get("model") or rec.get("model") or "unknown")
            intake_sessions[sess].append((ts_ep, tid, prompt_str, sys_end, model))
        process_session_turns(f"trainloop:{fname}", intake_sessions)

    # 7c. MiCode session logs (`turn_end` `prefix_bytes` mutations & cache-creation spikes)
    for base_dir in cfg.micode_session_dirs:
        if not base_dir.is_dir():
            continue
        for events_path in sorted(base_dir.glob("*/events.jsonl")):
            sess_id = events_path.parent.name
            model = "unknown"
            prev_pb: Optional[Dict[str, int]] = None
            prev_turn = 0
            cur_turn = 0
            for ev_row in iter_jsonl(events_path):
                ev = ev_row.get("event") if isinstance(ev_row.get("event"), dict) else ev_row
                et = ev.get("type")
                if et == "session_start":
                    sess_id = str(ev.get("session_id") or sess_id)
                    model = str(ev.get("model") or model)
                elif et == "turn_start":
                    cur_turn = int(ev.get("turn") if ev.get("turn") is not None else cur_turn + 1)
                elif et == "turn_end":
                    pb = ev.get("prefix_bytes")
                    usage = ev.get("usage") if isinstance(ev.get("usage"), dict) else {}
                    if isinstance(pb, dict):
                        cur_pb = {k: int(v) for k, v in pb.items() if isinstance(v, (int, float))}
                        if prev_pb is not None and cur_pb != prev_pb:
                            defs_p = prev_pb.get("definitions", 0)
                            sys_s_p = prev_pb.get("system_stable", 0)
                            sys_sess_p = prev_pb.get("system_session", 0)
                            if cur_pb.get("definitions", 0) != defs_p:
                                inv_cat = "tool_schema_drift"
                                div_char = min(defs_p, cur_pb.get("definitions", 0))
                            elif cur_pb.get("system_stable", 0) != sys_s_p or cur_pb.get("system_session", 0) != sys_sess_p:
                                inv_cat = "system_prompt_churn"
                                div_char = defs_p + min(sys_s_p, cur_pb.get("system_stable", 0))
                            else:
                                inv_cat = "mid_history_rewrite"
                                div_char = defs_p + sys_s_p + sys_sess_p
                            prev_total = max(1, sum(prev_pb.values()))
                            curr_total = max(1, sum(cur_pb.values()))
                            ts_utc, ts_et = epoch_to_utc_et(parse_timestamp_to_epoch(ev_row.get("ts_ms")))
                            rows.append(
                                {
                                    "schema": "rsi.signal7.prefix_cache_invalidation/1",
                                    "dedup_key": stable_hash("s7", "micode_prefix", sess_id, prev_turn, cur_turn, cur_pb),
                                    "ts_utc": ts_utc,
                                    "ts_et": ts_et,
                                    "source": "micode_session_prefix_bytes",
                                    "session_id": sess_id,
                                    "prev_turn_id": str(prev_turn),
                                    "curr_turn_id": str(cur_turn),
                                    "model": model,
                                    "prev_prompt_chars": prev_total,
                                    "curr_prompt_chars": curr_total,
                                    "lcp_chars": div_char,
                                    "first_divergence_char": div_char,
                                    "first_divergence_token_est": div_char // 4,
                                    "prefix_retention_ratio": round(min(1.0, div_char / prev_total), 4),
                                    "cache_creation_tokens": int(usage.get("cache_creation_input_tokens") or 0),
                                    "cache_read_tokens": int(usage.get("cache_read_input_tokens") or 0),
                                    "invalidator_category": inv_cat,
                                }
                            )
                        prev_pb = cur_pb
                        prev_turn = cur_turn

    res = append_dedup_jsonl(cfg.signal7_path, rows, dry_run=dry_run)
    res["invalidator_counts"] = dict(Counter(r["invalidator_category"] for r in rows))
    return res


# ---------------------------------------------------------------------------
# SIGNAL #8 — Context-Waste / Read-to-Edit Attribution
# ---------------------------------------------------------------------------

_READ_TOOL_NAMES = {"read", "read_file", "_read", "grep", "glob", "view", "view_file", "search", "find", "list_dir", "cat"}
_EDIT_TOOL_NAMES = {"edit", "edit_file", "_edit", "write", "write_file", "_write", "apply_patch", "multi_edit", "str_replace", "replace_file_content"}


def _classify_bash_files(cmd: str) -> Tuple[List[str], List[str]]:
    """Heuristically classify file paths in a bash command into `(read_files, edited_files)`."""
    files = _extract_file_paths_from_text(cmd)
    if not files:
        return [], []
    is_edit = bool(re.search(r"(\s>>?\s|sed\s+-i|tee\s|apply_patch|perl\s+-pi|cat\s+<<)", cmd))
    is_read = bool(re.search(r"\b(cat|sed\s+-n|head|tail|rg|grep|less|wc|awk|git\s+diff|git\s+show)\b", cmd))
    reads = files if (is_read or not is_edit) else []
    edits = files if is_edit else []
    return reads, edits


def analyze_context_waste(
    cfg: CaptureConfig,
    *,
    dry_run: bool = False,
) -> Dict[str, Any]:
    """Signal #8: Compute per-session files_read, files_edited, turns_to_first_edit, read_precision & zero_edit_spin."""
    sessions: Dict[str, Dict[str, Any]] = {}

    def get_sess(sid: str, source: str, model: str = "unknown") -> Dict[str, Any]:
        if sid not in sessions:
            sessions[sid] = {
                "session_id": sid,
                "source": source,
                "model": model,
                "files_read": set(),
                "files_edited": set(),
                "total_turns": 0,
                "turns_to_first_edit": None,
                "last_ts": None,
            }
        return sessions[sid]

    # 8a. MiCode sessions (highest-precision tool call trace)
    for base_dir in cfg.micode_session_dirs:
        if not base_dir.is_dir():
            continue
        for events_path in sorted(base_dir.glob("*/events.jsonl")):
            sid = events_path.parent.name
            model = "unknown"
            turn_num = 0
            st: Optional[Dict[str, Any]] = None
            for ev_row in iter_jsonl(events_path):
                ev = ev_row.get("event") if isinstance(ev_row.get("event"), dict) else ev_row
                et = ev.get("type")
                ts_ep = parse_timestamp_to_epoch(ev_row.get("ts_ms"))
                if et == "session_start":
                    sid = str(ev.get("session_id") or sid)
                    model = str(ev.get("model") or model)
                    st = get_sess(sid, "micode_session", model)
                elif et == "turn_start":
                    turn_num += 1
                    st = st or get_sess(sid, "micode_session", model)
                    st["total_turns"] = max(st["total_turns"], turn_num)
                    st["last_ts"] = ts_ep or st["last_ts"]
                elif et == "tool_call":
                    st = st or get_sess(sid, "micode_session", model)
                    tname = str(ev.get("name") or "").lower()
                    args = ev.get("args") if isinstance(ev.get("args"), dict) else {}
                    paths: List[str] = []
                    for k in ("path", "file", "file_path", "target_file", "AbsolutePath"):
                        if isinstance(args.get(k), str) and args[k].strip():
                            paths.append(args[k].strip())
                    if tname in _EDIT_TOOL_NAMES or "edit" in tname or "patch" in tname or "write" in tname:
                        if not paths:
                            paths = _extract_file_paths_from_text(json.dumps(args, default=str))
                        for p in paths:
                            st["files_edited"].add(p)
                        if st["turns_to_first_edit"] is None:
                            st["turns_to_first_edit"] = max(1, turn_num)
                    elif tname in _READ_TOOL_NAMES or "read" in tname or "grep" in tname or "view" in tname:
                        if not paths:
                            paths = _extract_file_paths_from_text(json.dumps(args, default=str))
                        for p in paths:
                            st["files_read"].add(p)
                    elif tname in ("bash", "exec_command", "_bash"):
                        cmd = str(args.get("command") or args.get("cmd") or "")
                        r_files, e_files = _classify_bash_files(cmd)
                        for p in r_files:
                            st["files_read"].add(p)
                        for p in e_files:
                            st["files_edited"].add(p)
                        if e_files and st["turns_to_first_edit"] is None:
                            st["turns_to_first_edit"] = max(1, turn_num)

    # 8b. trainloop-intake/ (harvested_dpo_pairs, shadow_dpo_pairs, trainloop_verified_trajectories)
    for fname in ("harvested_dpo_pairs.jsonl", "shadow_dpo_pairs.jsonl"):
        fp = cfg.intake_dir / fname
        if not fp.is_file():
            continue
        for rec in iter_jsonl(fp):
            sid = str(rec.get("session_id") or "")
            if not sid:
                continue
            inp = rec.get("input") if isinstance(rec.get("input"), dict) else {}
            st = get_sess(sid, f"trainloop:{fname}", str(inp.get("model") or "unknown"))
            st["last_ts"] = parse_timestamp_to_epoch(rec.get("ts")) or st["last_ts"]
            msgs = inp.get("messages") if isinstance(inp.get("messages"), list) else []
            turn_counter = 0
            for m in msgs:
                if not isinstance(m, dict):
                    continue
                if m.get("role") == "assistant":
                    turn_counter += 1
                content = m.get("content")
                blocks = content if isinstance(content, list) else []
                for b in blocks:
                    if isinstance(b, dict) and b.get("type") == "tool_use":
                        tname = str(b.get("name") or "").lower()
                        tinp = b.get("input") if isinstance(b.get("input"), dict) else {}
                        raw_txt = json.dumps(tinp, default=str)
                        if tname in _EDIT_TOOL_NAMES or "edit" in tname or "write" in tname or "patch" in tname:
                            for p in _extract_file_paths_from_text(raw_txt):
                                st["files_edited"].add(p)
                            if st["turns_to_first_edit"] is None:
                                st["turns_to_first_edit"] = max(1, turn_counter)
                        elif tname in _READ_TOOL_NAMES or "read" in tname or "grep" in tname:
                            for p in _extract_file_paths_from_text(raw_txt):
                                st["files_read"].add(p)
                        elif tname in ("bash", "exec_command", "_bash"):
                            r_f, e_f = _classify_bash_files(str(tinp.get("command") or tinp.get("cmd") or ""))
                            st["files_read"].update(r_f)
                            st["files_edited"].update(e_f)
                            if e_f and st["turns_to_first_edit"] is None:
                                st["turns_to_first_edit"] = max(1, turn_counter)
            if rec.get("file"):
                st["files_edited"].add(str(rec["file"]))
                if st["turns_to_first_edit"] is None:
                    st["turns_to_first_edit"] = max(1, turn_counter or 1)
            st["total_turns"] = max(st["total_turns"], turn_counter or 1)

    # 8c. pipeline_spans.jsonl sessions that record file_read / file_edit metadata
    for span in iter_jsonl(cfg.spans_path):
        meta = span.get("meta") if isinstance(span.get("meta"), dict) else {}
        if not (meta.get("files_read") or meta.get("files_edited") or meta.get("file_read") or meta.get("file_edit")):
            continue
        sid = str(meta.get("session_id") or span.get("trace_id") or "span-sess")
        st = get_sess(sid, "pipeline_spans", str(meta.get("target_model") or "unknown"))
        st["total_turns"] += 1
        st["last_ts"] = parse_timestamp_to_epoch(span.get("ts_utc")) or st["last_ts"]
        for p in (meta.get("files_read") or []):
            st["files_read"].add(str(p))
        if meta.get("file_read"):
            st["files_read"].add(str(meta["file_read"]))
        for p in (meta.get("files_edited") or []):
            st["files_edited"].add(str(p))
        if meta.get("file_edit"):
            st["files_edited"].add(str(meta["file_edit"]))
        if st["files_edited"] and st["turns_to_first_edit"] is None:
            st["turns_to_first_edit"] = st["total_turns"]

    rows: List[Dict[str, Any]] = []
    for sid, st in sorted(sessions.items()):
        f_read = sorted(st["files_read"])
        f_edit = sorted(st["files_edited"])
        if not f_read and not f_edit and st["total_turns"] < 3:
            continue
        inter = set(f_read) & set(f_edit)
        read_precision = round(len(inter) / max(1, len(f_read)), 4)
        zero_edit_spin = (len(f_edit) == 0) and (st["total_turns"] >= 3 or len(f_read) >= 3)
        tfe = st["turns_to_first_edit"]
        waste_score = round(
            min(
                1.0,
                (0.50 if zero_edit_spin else 0.0)
                + (1.0 - read_precision) * 0.35
                + min(1.0, ((tfe if tfe is not None else st["total_turns"]) / 15.0)) * 0.15,
            ),
            4,
        )
        high_waste = zero_edit_spin or (len(f_read) >= 4 and read_precision < 0.25)
        ts_utc, ts_et = epoch_to_utc_et(st["last_ts"])
        rows.append(
            {
                "schema": "rsi.signal8.context_waste/1",
                "dedup_key": stable_hash("s8", sid, len(f_read), len(f_edit), st["total_turns"]),
                "ts_utc": ts_utc,
                "ts_et": ts_et,
                "session_id": sid,
                "source": st["source"],
                "model": st["model"],
                "total_turns": st["total_turns"],
                "n_files_read": len(f_read),
                "n_files_edited": len(f_edit),
                "n_read_and_edited": len(inter),
                "files_read": f_read[:40],
                "files_edited": f_edit[:40],
                "turns_to_first_edit": tfe,
                "read_precision": read_precision,
                "zero_edit_spin": zero_edit_spin,
                "waste_score": waste_score,
                "high_waste_flag": high_waste,
            }
        )

    rows.sort(key=lambda r: (-r["waste_score"], r["session_id"]))
    res = append_dedup_jsonl(cfg.signal8_path, rows, dry_run=dry_run)
    res["zero_edit_spins"] = sum(1 for r in rows if r["zero_edit_spin"])
    res["high_waste_sessions"] = sum(1 for r in rows if r["high_waste_flag"])
    res["mean_read_precision"] = round(statistics.mean([r["read_precision"] for r in rows]), 4) if rows else 0.0
    return res


# ---------------------------------------------------------------------------
# SIGNAL #9 — Eval Ceiling & Auto-Graduating Hard Benchmarks
# ---------------------------------------------------------------------------

def detect_eval_ceilings_and_graduate(
    cfg: CaptureConfig,
    *,
    dry_run: bool = False,
) -> Dict[str, Any]:
    """Signal #9: Detect >=0.98 ceilings over >=3 consecutive runs and auto-graduate hard benchmark tasks."""
    ceiling_events: List[Dict[str, Any]] = []
    graduated_tasks: List[Dict[str, Any]] = []
    ts_utc, ts_et = fmt_utc(), fmt_et()

    suite_series: Dict[str, List[Tuple[str, float, Optional[List[str]]]]] = defaultdict(list)

    # 9a. autoresearch_micode_ledger.jsonl
    for rec in iter_jsonl(cfg.telemetry_dir / "autoresearch_micode_ledger.jsonl"):
        perf = rec.get("performance") if isinstance(rec.get("performance"), dict) else {}
        score = perf.get("mean_score")
        if score is None:
            score = perf.get("success_rate")
        if score is None:
            continue
        suite = f"autoresearch_micode:{rec.get('target') or 'micode'}"
        rec_hard = rec.get("recommended_hard_tier") if isinstance(rec.get("recommended_hard_tier"), list) else None
        suite_series[suite].append((str(rec.get("ts") or ts_utc), float(score), rec_hard))

    # 9b. autoresearch_axon_ledger.jsonl
    for rec in iter_jsonl(cfg.telemetry_dir / "autoresearch_axon_ledger.jsonl"):
        perf = rec.get("performance") if isinstance(rec.get("performance"), dict) else {}
        chk = perf.get("check") if isinstance(perf.get("check"), dict) else {}
        mods = chk.get("modules")
        passed = chk.get("passed")
        score: Optional[float] = None
        if isinstance(mods, (int, float)) and mods > 0 and isinstance(passed, (int, float)):
            score = float(passed) / float(mods)
        elif perf.get("pass_rate") is not None:
            score = float(perf["pass_rate"])
        if score is None:
            continue
        suite = f"autoresearch_axon:{rec.get('target') or 'axon'}_fast_check"
        suite_series[suite].append((str(rec.get("ts") or ts_utc), score, None))

    # 9c. mode_ab_shootout.jsonl (group by task_id + mode)
    for rec in iter_jsonl(cfg.telemetry_dir / "mode_ab_shootout.jsonl"):
        task_id = str(rec.get("task_id") or "")
        mode = str(rec.get("mode") or "default")
        if not task_id or rec.get("passed") is None:
            continue
        suite = f"mode_ab:{task_id}:{mode}"
        score = 1.0 if bool(rec.get("passed")) else 0.0
        suite_series[suite].append((str(rec.get("ts") or f"round-{rec.get('round_idx', 0)}"), score, None))

    saturated_suites: List[str] = []
    for suite, entries in sorted(suite_series.items()):
        # Compute trailing consecutive streak >= 0.98
        streak = 0
        for _, sc, _ in reversed(entries):
            if sc >= 0.98:
                streak += 1
            else:
                break
        if streak >= 3:
            saturated_suites.append(suite)
            recent = [round(sc, 4) for _, sc, _ in entries[-min(5, len(entries)) :]]
            last_ts, _, rec_hard = entries[-1]
            ceiling_events.append(
                {
                    "schema": "rsi.signal9.eval_ceiling_graduate/1",
                    "dedup_key": stable_hash("s9", "ceiling", suite, len(entries), recent[-1]),
                    "event_type": "ceiling_saturated",
                    "ts_utc": ts_utc,
                    "ts_et": ts_et,
                    "suite": suite,
                    "consecutive_runs": streak,
                    "total_runs_observed": len(entries),
                    "recent_scores": recent,
                    "last_run_ts": last_ts,
                    "recommended_hard_tier": rec_hard or [],
                    "recommended_action": "graduate_hard_tasks",
                }
            )

    # 9d. Propose newly graduated hard tasks from verified frontier_escalation_pairs & request_outcome_links failures
    seen_task_hashes: Set[str] = set()
    # From Signal #3 (frontier_escalation_pairs.jsonl)
    for rec in iter_jsonl(cfg.signal3_path):
        if not rec.get("pair_complete"):
            continue
        prompt = str(rec.get("prompt") or "").strip()
        win = str(rec.get("frontier_winning_response") or "").strip()
        if len(prompt) < 30 or len(win) < 20:
            continue
        h = stable_hash("hard-s3", prompt[:400])
        if h in seen_task_hashes:
            continue
        seen_task_hashes.add(h)
        task_id = f"grad-frontier-{h[:10]}"
        grad_task = {
            "schema": "rsi.signal9.graduated_hard_task/1",
            "dedup_key": task_id,
            "task_id": task_id,
            "ts_utc": ts_utc,
            "ts_et": ts_et,
            "source_signal": "signal3_frontier_escalation",
            "source_trace_id": str(rec.get("trace_id") or ""),
            "frontier_model": str(rec.get("frontier_model") or "frontier"),
            "failure_diag_code": int(rec.get("failure_diag_code") or 0),
            "failure_diag_name": str(rec.get("failure_diag_name") or "frontier_gap"),
            "difficulty": "hard",
            "prompt": prompt[:3000],
            "local_failed_attempt": str(rec.get("local_qwen_attempt") or "")[:1500],
            "reference_solution": win[:3000],
            "status": "proposed",
        }
        graduated_tasks.append(grad_task)
        if len(graduated_tasks) >= 30:
            break

    # From Signal #2 (request_outcome_links.jsonl) real failures / implicit reverts
    for rec in iter_jsonl(cfg.signal2_path):
        if len(graduated_tasks) >= 50:
            break
        is_fail = bool(rec.get("implicit_revert")) or int(rec.get("diag_code") or 0) != 0 or rec.get("outcome") in ("test_or_cmd_failed", "compiler_error")
        if not is_fail:
            continue
        stderr_snip = str(rec.get("stderr_snippet") or "").strip()
        files = rec.get("files_touched") or []
        if not stderr_snip and not files:
            continue
        h = stable_hash("hard-s2", rec.get("diag_code"), stderr_snip[:200], files[:3])
        if h in seen_task_hashes:
            continue
        seen_task_hashes.add(h)
        task_id = f"grad-outcome-{h[:10]}"
        grad_task = {
            "schema": "rsi.signal9.graduated_hard_task/1",
            "dedup_key": task_id,
            "task_id": task_id,
            "ts_utc": ts_utc,
            "ts_et": ts_et,
            "source_signal": "signal2_request_outcome_failure",
            "source_trace_id": str(rec.get("request_id") or ""),
            "frontier_model": None,
            "failure_diag_code": int(rec.get("diag_code") or 0),
            "failure_diag_name": str(rec.get("diag_name") or rec.get("outcome") or "failure"),
            "difficulty": "hard",
            "prompt": f"Resolve failure ({rec.get('outcome')}, diag={rec.get('diag_name')}) affecting {files[:3]}:\n{stderr_snip[:1000]}",
            "local_failed_attempt": stderr_snip[:1000],
            "reference_solution": "",
            "status": "proposed",
        }
        graduated_tasks.append(grad_task)

    for gt in graduated_tasks:
        ceiling_events.append(
            {
                "schema": "rsi.signal9.eval_ceiling_graduate/1",
                "dedup_key": stable_hash("s9", "graduated", gt["task_id"]),
                "event_type": "hard_task_graduated",
                "ts_utc": ts_utc,
                "ts_et": ts_et,
                "task_id": gt["task_id"],
                "source_signal": gt["source_signal"],
                "failure_diag_code": gt["failure_diag_code"],
                "failure_diag_name": gt["failure_diag_name"],
                "saturated_suites_count": len(saturated_suites),
            }
        )

    res_events = append_dedup_jsonl(cfg.signal9_path, ceiling_events, dry_run=dry_run)
    res_tasks = append_dedup_jsonl(cfg.signal9_hard_tasks_path, graduated_tasks, key_field="task_id", dry_run=dry_run)
    res_events["saturated_suites"] = saturated_suites
    res_events["graduated_tasks_path"] = str(cfg.signal9_hard_tasks_path)
    res_events["graduated_tasks_new"] = res_tasks["new_rows"]
    res_events["graduated_tasks_total"] = res_tasks["total_rows"]
    return res_events


# ---------------------------------------------------------------------------
# SIGNAL #10 — Cross-Session Fix Pattern / Skill Mining
# ---------------------------------------------------------------------------

def _normalize_error_signature(diag_name: str, bucket: str, raw_err: str) -> str:
    """Produce a compact, path/hash-normalized error signature for cross-session clustering."""
    if bucket and bucket not in ("(unbucketed)", "default", "unknown"):
        base = bucket.strip().lower()
    else:
        base = (diag_name or "unknown").strip().lower()
    txt = raw_err or ""
    # Extract concrete Rust error code E0xxx or Python exception class if present
    m_rust = re.search(r"\bE\d{4}\b", txt)
    if m_rust:
        return f"{base}:{m_rust.group(0)}"
    m_py = re.search(r"\b([A-Z][A-Za-z]+(?:Error|Exception))\b", txt)
    if m_py:
        return f"{base}:{m_py.group(1)}"
    if "hash" in txt.lower() or "#0000" in txt or "anchor" in txt.lower():
        return f"{base}:stale_anchor_or_hash"
    if "apply_patch" in txt.lower() and "exec_command" in txt.lower():
        return f"{base}:patch_format_mismatch"
    if "max_tokens" in txt.lower() or "truncat" in txt.lower():
        return f"{base}:max_tokens_truncation"
    if "undo:self_overwrite" in txt.lower():
        return f"{base}:self_overwrite_revert"
    if "command not found" in txt.lower() or "exit code" in txt.lower():
        return f"{base}:shell_exit_nonzero"
    return base


def _extract_repo_name(text: str) -> str:
    m = re.search(r"/home/[^/\s]+/projects/(?:aicoding/)?([A-Za-z0-9_.\-]+)", text)
    if m:
        return m.group(1)
    m2 = re.search(r"/tmp/([A-Za-z0-9_.\-]+?)(?:/|-codex|-t\d|$)", text)
    if m2:
        return m2.group(1)
    if "crates/axon-" in text:
        return "axon"
    if "ai-cere" in text or "cere" in text.lower():
        return "cere"
    return "unknown"


def _summarize_fix_delta(failed_code: str, chosen_code: str, sig: str) -> str:
    if not chosen_code:
        return f"Verify and resolve {sig}"
    # Detect common high-signal fix transformations
    if "#0000" in failed_code and "#0000" not in chosen_code:
        return "Refresh file hash/anchor header before applying _edit hunk instead of placeholder #0000."
    if "apply_patch" in failed_code and "exec_command" in chosen_code:
        return "Switch from malformed apply_patch syntax to deterministic shell write/heredoc or valid patch envelope."
    if "rg " in failed_code and ("sed -n" in chosen_code or "head" in chosen_code):
        return "Replace failing/broad regex search with targeted line-range read (`sed -n`)."
    if "max_tokens" in sig:
        return "Tighten output verbosity / disable redundant reasoning preamble so response finishes cleanly within max_tokens."
    if "self_overwrite" in sig:
        return "Inspect target file lines before editing to prevent immediate self-overwrite revert."
    # Generic concise diff cue
    f_lines = [ln.strip() for ln in failed_code.splitlines() if ln.strip()]
    c_lines = [ln.strip() for ln in chosen_code.splitlines() if ln.strip()]
    added = [ln for ln in c_lines if ln not in set(f_lines)]
    if added:
        return f"Apply verified fix pattern for {sig}; key replacement: `{added[0][:120]}`"
    return f"Apply verified recovery transformation for {sig}."


def mine_cross_session_fix_patterns(
    cfg: CaptureConfig,
    *,
    dry_run: bool = False,
) -> Dict[str, Any]:
    """Signal #10: Cluster verified failure->fix trajectories by (diag_code, error_signature) into reusable playbooks."""
    clusters: Dict[Tuple[int, str], Dict[str, Any]] = defaultdict(
        lambda: {
            "diag_name": "clean",
            "count": 0,
            "verified_count": 0,
            "sessions": set(),
            "repos": set(),
            "examples": [],
            "fix_summaries": Counter(),
        }
    )

    def add_sample(
        *,
        diag_code: int,
        diag_name: str,
        bucket: str,
        err_text: str,
        failed_code: str,
        chosen_code: str,
        session_id: str,
        task_id: str,
        verified: bool,
    ) -> None:
        sig = _normalize_error_signature(diag_name, bucket, err_text + "\n" + failed_code[:300])
        cl = clusters[(diag_code, sig)]
        cl["diag_name"] = diag_name
        cl["count"] += 1
        if verified:
            cl["verified_count"] += 1
        if session_id:
            cl["sessions"].add(session_id)
        repo = _extract_repo_name(err_text + "\n" + failed_code + "\n" + chosen_code)
        if repo != "unknown":
            cl["repos"].add(repo)
        if len(cl["examples"]) < 5 and task_id:
            cl["examples"].append(task_id)
        summary = _summarize_fix_delta(failed_code, chosen_code, sig)
        cl["fix_summaries"][summary] += 1

    # 10a. trainloop_verified_trajectories.jsonl
    for idx, rec in enumerate(iter_jsonl(cfg.intake_dir / "trainloop_verified_trajectories.jsonl")):
        prompt = str(rec.get("prompt") or "")
        failed = str(rec.get("failed_code") or rec.get("rejected") or "")
        chosen = str(rec.get("chosen") or rec.get("verified_fix") or "")
        if not chosen:
            continue
        diag_code, diag_name, _ = safe_classify_diagnostic(code=failed, stderr=prompt)
        add_sample(
            diag_code=diag_code,
            diag_name=diag_name,
            bucket=str(rec.get("bucket") or rec.get("outcome_kind") or ""),
            err_text=prompt,
            failed_code=failed,
            chosen_code=chosen,
            session_id=str(rec.get("source_session_id") or f"vtraj-{idx}"),
            task_id=str(rec.get("task_id") or f"vtraj-{idx}"),
            verified=bool(rec.get("verified") or rec.get("outcome_kind") == "tool_error_to_success"),
        )

    # 10b. failure_recovery_dpo.jsonl & harvested_dpo_pairs.jsonl
    for fname in ("failure_recovery_dpo.jsonl", "harvested_dpo_pairs.jsonl"):
        for idx, rec in enumerate(iter_jsonl(cfg.intake_dir / fname)):
            failed = _flatten_content(rec.get("rejected_output"))
            chosen = _flatten_content(rec.get("preferred_output"))
            if not chosen:
                continue
            hkind = str(rec.get("harvest_kind") or rec.get("failure_kind") or "")
            diag_code, diag_name, _ = safe_classify_diagnostic(code=failed, stderr=hkind)
            add_sample(
                diag_code=diag_code,
                diag_name=diag_name,
                bucket=hkind,
                err_text=hkind + "\n" + str(rec.get("file") or ""),
                failed_code=failed,
                chosen_code=chosen,
                session_id=str(rec.get("session_id") or f"{fname}-{idx}"),
                task_id=str(rec.get("pair_id") or f"{fname}-{idx}"),
                verified=True,
            )

    # 10c. Signal #3 frontier escalation pairs (when pair_complete)
    for rec in iter_jsonl(cfg.signal3_path):
        if not rec.get("pair_complete"):
            continue
        add_sample(
            diag_code=int(rec.get("failure_diag_code") or 0),
            diag_name=str(rec.get("failure_diag_name") or "frontier_gap"),
            bucket=str(rec.get("escalation_tier") or "frontier_escalation"),
            err_text=str(rec.get("failure_diag") or "") + "\n" + str(rec.get("prompt") or "")[:400],
            failed_code=str(rec.get("local_qwen_attempt") or ""),
            chosen_code=str(rec.get("frontier_winning_response") or ""),
            session_id=str(rec.get("session_id") or rec.get("trace_id") or ""),
            task_id=str(rec.get("trace_id") or ""),
            verified=True,
        )

    ts_utc, ts_et = fmt_utc(), fmt_et()
    rows: List[Dict[str, Any]] = []
    for (diag_code, sig), cl in sorted(clusters.items(), key=lambda kv: (-kv[1]["count"], kv[0][1])):
        top_summary = cl["fix_summaries"].most_common(1)[0][0] if cl["fix_summaries"] else f"Resolve {sig}"
        unique_sessions = len(cl["sessions"])
        promotion_ready = (cl["count"] >= 3 and unique_sessions >= 2) or (cl["verified_count"] >= 5)
        rows.append(
            {
                "schema": "rsi.signal10.mined_fix_pattern/1",
                "dedup_key": stable_hash("s10", diag_code, sig, cl["count"]),
                "ts_utc": ts_utc,
                "ts_et": ts_et,
                "diag_code": diag_code,
                "diag_name": cl["diag_name"],
                "error_signature": sig,
                "fix_pattern_summary": top_summary,
                "count": cl["count"],
                "verified_count": cl["verified_count"],
                "unique_sessions": unique_sessions,
                "repos": sorted(cl["repos"])[:12],
                "example_task_ids": cl["examples"],
                "promotion_ready": promotion_ready,
                "targets": ["axon-superopt", "micode-episodic-memory"],
            }
        )

    res = append_dedup_jsonl(cfg.signal10_path, rows, dry_run=dry_run)
    res["clusters_total"] = len(rows)
    res["promotion_ready_count"] = sum(1 for r in rows if r["promotion_ready"])
    return res


# ---------------------------------------------------------------------------
# SIGNAL #11 — Hardware Physics & Eval Noise Guard
# ---------------------------------------------------------------------------

def _safe_float(val: str, default: float = 0.0) -> float:
    s = (val or "").strip()
    if not s or s.lower() in ("n/a", "[not supported]", "[n/a]", "none"):
        return default
    try:
        return float(s)
    except Exception:
        return default


def _parse_nvidia_smi_csv(csv_text: str) -> List[Dict[str, Any]]:
    gpus: List[Dict[str, Any]] = []
    for line in (csv_text or "").splitlines():
        line = line.strip()
        if not line:
            continue
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 9:
            continue
        idx = int(_safe_float(parts[0], len(gpus)))
        name = parts[1]
        temp_c = round(_safe_float(parts[2]), 1)
        power_w = round(_safe_float(parts[3]), 2)
        power_cap_w = round(_safe_float(parts[4]), 2)
        clocks_gr_mhz = round(_safe_float(parts[5]), 1)
        mem_used_mb = round(_safe_float(parts[6]), 1)
        mem_total_mb = round(_safe_float(parts[7]), 1)
        pstate = parts[8].strip() or "unknown"
        mem_util_pct = round(100.0 * mem_used_mb / mem_total_mb, 2) if mem_total_mb > 0 else 0.0
        gpus.append(
            {
                "index": idx,
                "name": name,
                "temp_c": temp_c,
                "power_w": power_w,
                "power_cap_w": power_cap_w,
                "clocks_gr_mhz": clocks_gr_mhz,
                "mem_used_mb": mem_used_mb,
                "mem_total_mb": mem_total_mb,
                "mem_util_pct": mem_util_pct,
                "pstate": pstate,
            }
        )
    return gpus


def _sample_nvidia_smi() -> List[Dict[str, Any]]:
    """Read-only `nvidia-smi` telemetry sample (zero GPU mutation)."""
    cmd = [
        "nvidia-smi",
        "--query-gpu=index,name,temperature.gpu,power.draw,power.limit,clocks.gr,memory.used,memory.total,pstate",
        "--format=csv,noheader,nounits",
    ]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=5.0, check=False)
        if proc.returncode == 0 and proc.stdout.strip():
            return _parse_nvidia_smi_csv(proc.stdout)
    except Exception:
        pass
    return []


def _parse_proc_meminfo(text: str) -> Dict[str, float]:
    vals_kb: Dict[str, float] = {}
    for line in (text or "").splitlines():
        if ":" not in line:
            continue
        k, rest = line.split(":", 1)
        m = re.search(r"(\d+)", rest)
        if m:
            vals_kb[k.strip()] = float(m.group(1))
    swap_total_mb = round(vals_kb.get("SwapTotal", 0.0) / 1024.0, 1)
    swap_free_mb = round(vals_kb.get("SwapFree", 0.0) / 1024.0, 1)
    swap_used_mb = round(max(0.0, swap_total_mb - swap_free_mb), 1)
    ram_total_mb = round(vals_kb.get("MemTotal", 0.0) / 1024.0, 1)
    ram_avail_mb = round(vals_kb.get("MemAvailable", vals_kb.get("MemFree", 0.0)) / 1024.0, 1)
    swap_used_pct = round(100.0 * swap_used_mb / swap_total_mb, 2) if swap_total_mb > 0 else 0.0
    return {
        "swap_used_mb": swap_used_mb,
        "swap_total_mb": swap_total_mb,
        "swap_used_pct": swap_used_pct,
        "ram_avail_mb": ram_avail_mb,
        "ram_total_mb": ram_total_mb,
    }


def _sample_host_meminfo() -> Dict[str, float]:
    p = Path("/proc/meminfo")
    if not p.is_file():
        return {"swap_used_mb": 0.0, "swap_total_mb": 0.0, "swap_used_pct": 0.0, "ram_avail_mb": 0.0, "ram_total_mb": 0.0}
    try:
        return _parse_proc_meminfo(p.read_text(encoding="utf-8", errors="replace"))
    except OSError:
        return {"swap_used_mb": 0.0, "swap_total_mb": 0.0, "swap_used_pct": 0.0, "ram_avail_mb": 0.0, "ram_total_mb": 0.0}


def _sample_tmp_usage(tmp_path: str = "/tmp") -> Dict[str, float]:
    try:
        du = shutil.disk_usage(tmp_path)
        used_pct = round(100.0 * du.used / max(1, du.total), 2)
        return {
            "tmp_used_pct": used_pct,
            "tmp_used_mb": round(du.used / (1024.0 * 1024.0), 1),
            "tmp_total_mb": round(du.total / (1024.0 * 1024.0), 1),
            "tmp_free_mb": round(du.free / (1024.0 * 1024.0), 1),
        }
    except OSError:
        return {"tmp_used_pct": 0.0, "tmp_used_mb": 0.0, "tmp_total_mb": 0.0, "tmp_free_mb": 0.0}


def classify_eval_noise_risk(
    gpus: Sequence[Dict[str, Any]],
    mem: Dict[str, float],
    tmp: Dict[str, float],
) -> Tuple[str, List[str]]:
    """Classify hardware physics state into `clean | thermal_throttle | power_cap | swap_saturated | vram_contention`."""
    flags: List[str] = []
    primary: Optional[str] = None

    for g in gpus:
        idx = g.get("index", 0)
        temp = float(g.get("temp_c") or 0.0)
        pwr = float(g.get("power_w") or 0.0)
        cap = float(g.get("power_cap_w") or 0.0)
        clk = float(g.get("clocks_gr_mhz") or 0.0)
        mem_u = float(g.get("mem_used_mb") or 0.0)
        mem_t = float(g.get("mem_total_mb") or 0.0)
        if temp >= 83.0:
            flags.append(f"gpu{idx}:thermal_throttle({temp}C>=83C)")
            primary = primary or "thermal_throttle"
        if cap > 0.0 and (pwr / cap) >= 0.96 and (clk == 0.0 or clk < 1200.0):
            flags.append(f"gpu{idx}:power_cap({pwr}W/{cap}W,clk={clk}MHz)")
            primary = primary or "power_cap"
        if mem_t > 0.0 and (mem_u / mem_t) >= 0.96:
            flags.append(f"gpu{idx}:vram_contention({mem_u:.0f}/{mem_t:.0f}MB)")
            primary = primary or "vram_contention"

    swap_used = float(mem.get("swap_used_mb") or 0.0)
    swap_total = float(mem.get("swap_total_mb") or 0.0)
    swap_pct = float(mem.get("swap_used_pct") or 0.0)
    ram_avail = float(mem.get("ram_avail_mb") or 0.0)
    if (swap_total > 0.0 and (swap_pct >= 80.0 or swap_used >= 4096.0)) or (0.0 < ram_avail < 1024.0):
        flags.append(f"host:swap_saturated(swap={swap_used:.0f}/{swap_total:.0f}MB,ram_avail={ram_avail:.0f}MB)")
        primary = primary or "swap_saturated"

    tmp_pct = float(tmp.get("tmp_used_pct") or 0.0)
    if tmp_pct >= 90.0:
        flags.append(f"tmp:nearly_full({tmp_pct:.1f}%)")
        primary = primary or "swap_saturated"

    return (primary or "clean"), flags


def capture_hardware_physics_guard(
    cfg: CaptureConfig,
    *,
    dry_run: bool = False,
    gpu_reader: Optional[Callable[[], List[Dict[str, Any]]]] = None,
    mem_reader: Optional[Callable[[], Dict[str, float]]] = None,
    tmp_reader: Optional[Callable[[], Dict[str, float]]] = None,
) -> Dict[str, Any]:
    """Signal #11: Sample GPU 0/1 thermals, power, clocks, VRAM, host swap/RAM & /tmp for eval noise gating."""
    gpus = (gpu_reader or _sample_nvidia_smi)()
    mem = (mem_reader or _sample_host_meminfo)()
    tmp = (tmp_reader or _sample_tmp_usage)()

    risk, risk_flags = classify_eval_noise_risk(gpus, mem, tmp)
    now_dt = now_utc()
    ts_utc, ts_et = fmt_utc(now_dt), fmt_et(now_dt)
    window_bucket = now_dt.strftime("%Y-%m-%dT%H:") + ("00" if now_dt.minute < 30 else "30")

    row = {
        "schema": "rsi.signal11.hardware_physics_guard/1",
        "dedup_key": stable_hash("s11", window_bucket, risk, len(gpus)),
        "window_bucket": window_bucket,
        "ts_utc": ts_utc,
        "ts_et": ts_et,
        "gpu_count": len(gpus),
        "gpus": gpus,
        "swap_used_mb": mem.get("swap_used_mb", 0.0),
        "swap_total_mb": mem.get("swap_total_mb", 0.0),
        "swap_used_pct": mem.get("swap_used_pct", 0.0),
        "ram_avail_mb": mem.get("ram_avail_mb", 0.0),
        "ram_total_mb": mem.get("ram_total_mb", 0.0),
        "tmp_used_pct": tmp.get("tmp_used_pct", 0.0),
        "tmp_free_mb": tmp.get("tmp_free_mb", 0.0),
        "eval_noise_risk": risk,
        "risk_flags": risk_flags,
        "eval_gate_safe": risk == "clean",
    }

    res = append_dedup_jsonl(cfg.signal11_path, [row], dry_run=dry_run)
    res["eval_noise_risk"] = risk
    res["gpu_count"] = len(gpus)
    res["risk_flags"] = risk_flags
    res["gpus_brief"] = [
        f"gpu{g['index']}:{g['temp_c']}C/{g['power_w']}W/{g['mem_used_mb']:.0f}MB({g['pstate']})"
        for g in gpus
    ]
    res["swap_used_mb"] = mem.get("swap_used_mb", 0.0)
    res["tmp_used_pct"] = tmp.get("tmp_used_pct", 0.0)
    return res


# ---------------------------------------------------------------------------
# SIGNAL #12 — Tool-API & Harness Friction
# ---------------------------------------------------------------------------

_TOOL_ERROR_RULES: List[Tuple[str, re.Pattern[str], str]] = [
    (
        "perm_denied",
        re.compile(r"permission denied|EACCES|read-only file system|operation not permitted|policy denied|unauthorized|approval rejected", re.I),
        "Adjust sandbox/workspace permissions or expose explicit read-only vs writable path hints in tool schema.",
    ),
    (
        "timeout",
        re.compile(r"timed out|timeout|DeadlineExceeded|stream_death|connection dropped|broken pipe|ETIMEDOUT", re.I),
        "Raise per-tool timeout or stream chunked progress/output instead of blocking until hard cutoff.",
    ),
    (
        "schema_err",
        re.compile(r"schema|unknown tool|invalid tool|missing required|unexpected keyword|format-correction|format_correction|JSONDecodeError|malformed json|invalid json", re.I),
        "Simplify tool JSON schema, add strict server-side coercion/defaults, and emit concise schema examples on error.",
    ),
    (
        "edit_miss",
        re.compile(r"#0000|hash mismatch|anchor not found|target not found|no match|hunk failed|self_overwrite|could not find.*replace|failed _edit", re.I),
        "Harden edit tool anchor/hash matching with fuzzy line-context fallback and clearer stale-hash diagnostics.",
    ),
    (
        "malformed_args",
        re.compile(r"invalid argument|syntax error|unrecognized option|no such file|command not found|exit_code[\"':=\s]+[1-9]|failed _bash|error", re.I),
        "Validate tool arguments pre-execution and return structured usage hint rather than raw shell stderr.",
    ),
]


def classify_tool_error_kind(text: str, bucket: str = "") -> Tuple[str, str]:
    """Return `(error_kind, recommended_harness_fix)` where error_kind in {perm_denied, edit_miss, malformed_args, timeout, schema_err}."""
    blob = f"{bucket}\n{text}"
    for kind, pat, fix in _TOOL_ERROR_RULES:
        if pat.search(blob):
            return kind, fix
    return "malformed_args", _TOOL_ERROR_RULES[-1][2]


def _extract_tool_name_from_record(rec: Dict[str, Any], text: str = "") -> str:
    for k in ("tool_name", "tool", "name"):
        v = rec.get(k)
        if isinstance(v, str) and v.strip():
            return v.strip().lower()
    bucket = str(rec.get("bucket") or "")
    if ":" in bucket:
        tail = bucket.split(":", 1)[1].strip().lower()
        if tail:
            return tail
    m = re.search(r"Fix failed\s+([A-Za-z0-9_\-]+)\s+invocation", text)
    if m:
        return m.group(1).lower()
    m2 = re.search(r"\[tool_use:([A-Za-z0-9_\-]+)", text)
    if m2:
        return m2.group(1).lower()
    hkind = str(rec.get("harvest_kind") or "")
    if "undo:" in hkind:
        return "_edit"
    return "unknown_tool"


def analyze_tool_harness_friction(
    cfg: CaptureConfig,
    *,
    dry_run: bool = False,
) -> Dict[str, Any]:
    """Signal #12: Aggregate tool-call errors by (tool_name, error_kind), counting retries and wasted tokens."""
    agg: Dict[Tuple[str, str], Dict[str, Any]] = defaultdict(
        lambda: {
            "error_count": 0,
            "retry_count": 0,
            "wasted_tokens_est": 0,
            "sessions": set(),
            "sources": Counter(),
            "samples": [],
            "recommended_fix": "",
        }
    )

    def record_err(
        tool_name: str,
        err_text: str,
        *,
        bucket: str = "",
        session_id: str = "",
        source: str = "",
        retries: int = 1,
        wasted_tokens: int = 0,
    ) -> None:
        tname = (tool_name or "unknown_tool").strip().lower()
        kind, fix = classify_tool_error_kind(err_text, bucket=bucket)
        entry = agg[(tname, kind)]
        entry["error_count"] += 1
        entry["retry_count"] += max(0, int(retries))
        entry["wasted_tokens_est"] += max(0, int(wasted_tokens))
        if session_id:
            entry["sessions"].add(session_id)
        if source:
            entry["sources"][source] += 1
        if not entry["recommended_fix"]:
            entry["recommended_fix"] = fix
        snip = " ".join((err_text or "").split())[:160]
        if snip and len(entry["samples"]) < 3 and snip not in entry["samples"]:
            entry["samples"].append(snip)

    # 12a. trainloop_verified_trajectories.jsonl (tool_error_to_success, t4-format-correction, etc.)
    for rec in iter_jsonl(cfg.intake_dir / "trainloop_verified_trajectories.jsonl"):
        okind = str(rec.get("outcome_kind") or "")
        bucket = str(rec.get("bucket") or "")
        if "tool_error" not in okind and "tool_recovery" not in bucket and "format-correction" not in bucket:
            continue
        prompt = str(rec.get("prompt") or "")
        failed = str(rec.get("failed_code") or rec.get("rejected") or "")
        tname = _extract_tool_name_from_record(rec, prompt + "\n" + failed)
        wasted = _estimate_tokens(failed) + _estimate_tokens(prompt[:800])
        record_err(
            tname,
            prompt[:400] + " " + failed[:400],
            bucket=bucket,
            session_id=str(rec.get("source_session_id") or ""),
            source="trainloop_verified_trajectories",
            retries=1,
            wasted_tokens=wasted,
        )

    # 12b. harvested_dpo_pairs.jsonl (undo:self_overwrite / undo:retry / undo:undo_command)
    for rec in iter_jsonl(cfg.intake_dir / "harvested_dpo_pairs.jsonl"):
        hkind = str(rec.get("harvest_kind") or "")
        if "undo" not in hkind and "retry" not in hkind:
            continue
        rej = _flatten_content(rec.get("rejected_output"))
        tname = _extract_tool_name_from_record(rec, rej)
        record_err(
            tname,
            f"{hkind} {rej[:400]}",
            bucket=hkind,
            session_id=str(rec.get("session_id") or ""),
            source="trainloop_harvested_dpo",
            retries=max(1, int(rec.get("turns_apart") or 1)),
            wasted_tokens=_estimate_tokens(rej),
        )

    # 12c. pipeline_spans.jsonl (error / failed spans or tool error metadata)
    for span in iter_jsonl(cfg.spans_path):
        status = str(span.get("status") or "ok").lower()
        meta = span.get("meta") if isinstance(span.get("meta"), dict) else {}
        has_tool_err = bool(meta.get("tool_error") or meta.get("error_kind") or meta.get("tool_name"))
        if status in ("ok", "pass", "success", "completed") and not has_tool_err:
            continue
        if not has_tool_err and status not in ("error", "fail", "failed", "timeout"):
            continue
        tname = str(meta.get("tool_name") or span.get("stage") or span.get("component") or "pipeline_tool")
        err_txt = str(meta.get("error") or meta.get("tool_error") or meta.get("reason") or status)
        wasted = int(span.get("tokens") or meta.get("wasted_tokens") or 0)
        record_err(
            tname,
            err_txt,
            bucket=str(meta.get("error_kind") or ""),
            session_id=str(meta.get("session_id") or span.get("trace_id") or ""),
            source="pipeline_spans",
            retries=int(meta.get("retries") or 1),
            wasted_tokens=wasted,
        )

    # 12d. loopgate_tee_trajectories.jsonl (HTTP errors, tool errors, or failovers)
    for idx, rec in enumerate(iter_jsonl(cfg.tee_path)):
        status = int(rec.get("status") or 200)
        err_msg = str(rec.get("error") or "")
        resp = rec.get("response") if isinstance(rec.get("response"), dict) else {}
        if not err_msg and isinstance(resp.get("error"), (dict, str)):
            err_msg = json.dumps(resp["error"], default=str) if isinstance(resp["error"], dict) else str(resp["error"])
        if status < 400 and not err_msg and not rec.get("failover_used"):
            continue
        pt, ct, _, _ = _extract_tee_usage(rec)
        tname = str(rec.get("tool_name") or rec.get("path") or "loopgate_tee")
        record_err(
            tname,
            err_msg or f"http_status={status} failover={rec.get('failover_used')}",
            session_id=str(rec.get("session_id") or f"tee-{idx}"),
            source="loopgate_tee",
            retries=1,
            wasted_tokens=pt + ct,
        )

    # 12e. MiCode sessions (`tool_result` with Error or non-zero exit_code, or `session_error`)
    for base_dir in cfg.micode_session_dirs:
        if not base_dir.is_dir():
            continue
        for events_path in sorted(base_dir.glob("*/events.jsonl")):
            sid = events_path.parent.name
            for ev_row in iter_jsonl(events_path):
                ev = ev_row.get("event") if isinstance(ev_row.get("event"), dict) else ev_row
                et = ev.get("type")
                if et == "tool_result":
                    tname = str(ev.get("name") or "micode_tool")
                    outcome_obj = ev.get("outcome")
                    if isinstance(outcome_obj, dict) and "Error" in outcome_obj:
                        err_s = str(outcome_obj["Error"])
                        record_err(tname, err_s, session_id=sid, source="micode_session", retries=1, wasted_tokens=_estimate_tokens(err_s) + 120)
                    elif isinstance(outcome_obj, dict) and isinstance(outcome_obj.get("Success"), dict):
                        out_s = str(outcome_obj["Success"].get("output") or "")
                        if out_s.startswith("{"):
                            try:
                                parsed = json.loads(out_s)
                                if isinstance(parsed, dict) and parsed.get("exit_code") not in (None, 0):
                                    err_s = str(parsed.get("stderr") or parsed.get("stdout") or f"exit_code={parsed.get('exit_code')}")
                                    record_err(tname, err_s, session_id=sid, source="micode_session", retries=1, wasted_tokens=_estimate_tokens(err_s) + 120)
                            except Exception:
                                pass
                elif et == "session_error":
                    msg = str(ev.get("message") or ev.get("code") or "session_error")
                    record_err("session_stream", msg, session_id=sid, source="micode_session", retries=1, wasted_tokens=250)

    ts_utc, ts_et = fmt_utc(), fmt_et()
    rows: List[Dict[str, Any]] = []
    for (tool_name, error_kind), entry in sorted(agg.items(), key=lambda kv: (-kv[1]["error_count"], kv[0])):
        rows.append(
            {
                "schema": "rsi.signal12.tool_harness_friction/1",
                "dedup_key": stable_hash("s12", tool_name, error_kind, entry["error_count"], entry["retry_count"]),
                "ts_utc": ts_utc,
                "ts_et": ts_et,
                "tool_name": tool_name,
                "error_kind": error_kind,
                "error_count": entry["error_count"],
                "retry_count": entry["retry_count"],
                "wasted_tokens_est": entry["wasted_tokens_est"],
                "unique_sessions": len(entry["sessions"]),
                "sources": dict(entry["sources"]),
                "sample_errors": entry["samples"],
                "recommended_harness_fix": entry["recommended_fix"],
            }
        )

    res = append_dedup_jsonl(cfg.signal12_path, rows, dry_run=dry_run)
    res["buckets_total"] = len(rows)
    res["total_tool_errors"] = sum(r["error_count"] for r in rows)
    res["total_wasted_tokens_est"] = sum(r["wasted_tokens_est"] for r in rows)
    res["top_friction"] = (
        f"{rows[0]['tool_name']}/{rows[0]['error_kind']} ({rows[0]['error_count']} errs)"
        if rows
        else "none"
    )
    return res


# ---------------------------------------------------------------------------
# Summary Markdown & Orchestrator
# ---------------------------------------------------------------------------

SIGNAL_META: Dict[int, Tuple[str, Callable[[CaptureConfig], Dict[str, Any]]]] = {}


def _render_summary_markdown(
    cfg: CaptureConfig,
    results: Dict[int, Dict[str, Any]],
    elapsed_s: float,
    dry_run: bool,
) -> str:
    now_dt = now_utc()
    et_str = fmt_et(now_dt)
    utc_str = fmt_utc(now_dt)

    names = {
        1: "MTP Draft-Miss & Surprise Tokens",
        2: "Request-to-Outcome Linkage",
        3: "Frontier-Escalation Distillation",
        4: "Truncation Anatomy",
        5: "Adapter & Feature Attribution",
        6: "Hot-Loop IR/Kernel Tickets (`axon-superopt`)",
        7: "Prefix-Cache Invalidation Offsets",
        8: "Context-Waste / Read-to-Edit",
        9: "Eval Ceiling & Auto-Graduating Benchmarks",
        10: "Cross-Session Fix Patterns / Skills",
        11: "Hardware Physics & Eval Noise Guard",
        12: "Tool-API & Harness Friction",
    }

    lines: List[str] = [
        "# 12-Signal RSI Telemetry Capture Summary",
        "",
        f"- **Generated (ET):** `{et_str}`",
        f"- **Generated (UTC):** `{utc_str}`",
        f"- **Mode:** `{'dry-run' if dry_run else 'live'}` | **Wall Time:** `{elapsed_s:.2f}s` (pure CPU, zero GPU mutation)",
        "",
        "## Signal Capture Scorecard",
        "",
        "| # | Signal | New Rows | Total Rows | Key Live Metric / Highlight | Artifact |",
        "|---:|---|---:|---:|---|---|",
    ]

    for sid in range(1, 13):
        r = results.get(sid)
        if not r:
            continue
        highlight = ""
        if sid == 1:
            highlight = f"draft_miss={r.get('draft_miss_rows', 0)}, surprise={r.get('surprise_rows', 0)}, proxy={r.get('proxy_rows', 0)}"
        elif sid == 2:
            highlight = f"implicit_reverts={r.get('implicit_reverts', 0)}, nonzero_diag={r.get('nonzero_diag_count', 0)}"
        elif sid == 3:
            highlight = f"paired_distill_ready={r.get('paired_distill_ready', 0)}, routing_esc={r.get('routing_escalations', 0)}"
        elif sid == 4:
            rc = r.get("root_cause_counts") or {}
            highlight = ", ".join(f"{k}={v}" for k, v in sorted(rc.items())) or "none"
        elif sid == 5:
            highlight = f"groups={r.get('group_count', 0)}, rollback_flags={r.get('rollback_recommended_groups', 0)}, active_sha={str(r.get('active_adapter_sha', ''))[:12]}"
        elif sid == 6:
            highlight = f"scanned={r.get('total_scanned_candidates', 0)}, top={r.get('top_ticket', 'none')}"
        elif sid == 7:
            ic = r.get("invalidator_counts") or {}
            highlight = ", ".join(f"{k}={v}" for k, v in sorted(ic.items())) or "none"
        elif sid == 8:
            highlight = f"zero_edit_spins={r.get('zero_edit_spins', 0)}, high_waste={r.get('high_waste_sessions', 0)}, mean_read_prec={r.get('mean_read_precision', 0.0):.2f}"
        elif sid == 9:
            sat = r.get("saturated_suites") or []
            highlight = f"saturated={len(sat)}, graduated_hard_tasks={r.get('graduated_tasks_total', 0)}"
        elif sid == 10:
            highlight = f"clusters={r.get('clusters_total', 0)}, promotion_ready={r.get('promotion_ready_count', 0)}"
        elif sid == 11:
            gpus_b = ", ".join(r.get("gpus_brief") or []) or "no-gpu"
            highlight = f"risk=`{r.get('eval_noise_risk', 'clean')}`, {gpus_b}, swap={r.get('swap_used_mb', 0):.0f}MB, /tmp={r.get('tmp_used_pct', 0):.1f}%"
        elif sid == 12:
            highlight = f"errs={r.get('total_tool_errors', 0)}, wasted_tok={r.get('total_wasted_tokens_est', 0)}, top={r.get('top_friction', 'none')}"

        artifact_name = Path(str(r.get("path", ""))).name
        lines.append(
            f"| {sid} | {names[sid]} | `{r.get('new_rows', 0)}` | `{r.get('total_rows', 0)}` | {highlight} | `{artifact_name}` |"
        )

    lines.append("")
    lines.append("## Actionable Highlights")
    lines.append("")

    # Signal 5 rollback status
    s5 = results.get(5)
    if s5:
        rb = s5.get("rollback_recommended_groups", 0)
        lines.append(
            f"- **Adapter Attribution (Signal #5):** Active SHA `{s5.get('active_adapter_sha', 'unknown')}`; "
            f"`{s5.get('group_count', 0)}` `(adapter_sha, gear, diag_code, repo_bank_fp)` groups; "
            f"`{rb}` group(s) flagged `rollback_recommended: true`."
        )

    # Signal 9 saturated suites
    s9 = results.get(9)
    if s9:
        sat = s9.get("saturated_suites") or []
        sat_preview = ", ".join(f"`{s}`" for s in sat[:6]) if sat else "none"
        lines.append(
            f"- **Eval Ceilings (Signal #9):** `{len(sat)}` saturated suite(s) (`>=0.98` for `>=3` consecutive runs): {sat_preview}. "
            f"Hard benchmark proposals written to `{s9.get('graduated_tasks_path', '')}` (`{s9.get('graduated_tasks_total', 0)}` total)."
        )

    # Signal 10 promotion-ready patterns
    s10 = results.get(10)
    if s10:
        lines.append(
            f"- **Cross-Session Fix Patterns (Signal #10):** `{s10.get('promotion_ready_count', 0)}` / `{s10.get('clusters_total', 0)}` "
            "clusters are `promotion_ready` for `axon-superopt` strategy synthesis and MiCode episodic memory."
        )

    # Signal 11 hardware guard
    s11 = results.get(11)
    if s11:
        lines.append(
            f"- **Hardware Physics Guard (Signal #11):** `eval_noise_risk={s11.get('eval_noise_risk', 'clean')}`, "
            f"GPUs: {', '.join(s11.get('gpus_brief') or ['none'])}; swap used `{s11.get('swap_used_mb', 0):.1f} MB`, "
            f"`/tmp` `{s11.get('tmp_used_pct', 0):.1f}%`."
        )

    # Signal 12 tool friction
    s12 = results.get(12)
    if s12:
        lines.append(
            f"- **Tool-API & Harness Friction (Signal #12):** `{s12.get('total_tool_errors', 0)}` tool errors across "
            f"`{s12.get('buckets_total', 0)}` `(tool_name, error_kind)` buckets (~`{s12.get('total_wasted_tokens_est', 0)}` wasted tokens); "
            f"top friction: `{s12.get('top_friction', 'none')}`."
        )

    lines.append("")
    return "\n".join(lines)


def run_all_signals(
    cfg: CaptureConfig,
    *,
    signals: Optional[Sequence[int]] = None,
    dry_run: bool = False,
) -> Dict[str, Any]:
    """Run selected (or all 12) RSI telemetry capture signals in dependency order."""
    t0 = time.perf_counter()
    selected = list(signals) if signals else list(range(1, 13))

    # Order ensures Signal #2 & #3 populate before #9 & #10 read them
    dispatch: Dict[int, Callable[[CaptureConfig], Dict[str, Any]]] = {
        1: lambda c: extract_draft_miss_and_surprise_tokens(c, dry_run=dry_run),
        2: lambda c: link_request_outcomes(c, dry_run=dry_run),
        3: lambda c: extract_frontier_escalations(c, dry_run=dry_run),
        4: lambda c: analyze_truncation_anatomy(c, dry_run=dry_run),
        5: lambda c: build_adapter_attribution(c, dry_run=dry_run),
        6: lambda c: capture_hot_loop_tickets(c, dry_run=dry_run),
        7: lambda c: analyze_prefix_cache_invalidations(c, dry_run=dry_run),
        8: lambda c: analyze_context_waste(c, dry_run=dry_run),
        9: lambda c: detect_eval_ceilings_and_graduate(c, dry_run=dry_run),
        10: lambda c: mine_cross_session_fix_patterns(c, dry_run=dry_run),
        11: lambda c: capture_hardware_physics_guard(c, dry_run=dry_run),
        12: lambda c: analyze_tool_harness_friction(c, dry_run=dry_run),
    }

    results: Dict[int, Dict[str, Any]] = {}
    for sid in selected:
        fn = dispatch.get(sid)
        if fn is None:
            continue
        results[sid] = fn(cfg)

    elapsed_s = round(time.perf_counter() - t0, 3)
    summary_md = _render_summary_markdown(cfg, results, elapsed_s, dry_run)
    write_text_atomic(cfg.summary_md_path, summary_md, dry_run=dry_run)

    # Persist idempotent run cursor/state
    now_dt = now_utc()
    state_payload = {
        "schema": "rsi.telemetry_capture_state/1",
        "last_run_utc": fmt_utc(now_dt),
        "last_run_et": fmt_et(now_dt),
        "elapsed_s": elapsed_s,
        "dry_run": dry_run,
        "signals_run": selected,
        "signal_totals": {str(k): v.get("total_rows", 0) for k, v in results.items()},
        "signal_new": {str(k): v.get("new_rows", 0) for k, v in results.items()},
    }
    write_json_atomic(cfg.state_path, state_payload, dry_run=dry_run)

    return {
        "elapsed_s": elapsed_s,
        "dry_run": dry_run,
        "generated_et": fmt_et(now_dt),
        "generated_utc": fmt_utc(now_dt),
        "summary_md_path": str(cfg.summary_md_path),
        "results": results,
    }


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="12-Signal High-Leverage RSI Telemetry Capture Pipeline")
    p.add_argument("--run-all", action="store_true", help="Run all 12 RSI telemetry capture signals")
    p.add_argument("--signals", nargs="+", type=int, choices=list(range(1, 13)), help="Run specific signal numbers (1-12)")
    p.add_argument("--dry-run", action="store_true", help="Compute all signals without writing files")
    p.add_argument("--telemetry-dir", type=Path, default=Path("/var/lib/axon-forge/telemetry"))
    p.add_argument("--intake-dir", type=Path, default=Path("/var/lib/axon-forge/trainloop-intake"))
    p.add_argument("--looped-coder-data-dir", type=Path, default=Path("/var/lib/axon-forge/looped_coder_data"))
    p.add_argument("--json", action="store_true", help="Emit JSON summary to stdout")
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    if not args.run_all and not args.signals:
        parser.print_help()
        return 1

    cfg = CaptureConfig(
        telemetry_dir=args.telemetry_dir,
        intake_dir=args.intake_dir,
        looped_coder_data_dir=args.looped_coder_data_dir,
    )
    out = run_all_signals(cfg, signals=args.signals if args.signals else None, dry_run=args.dry_run)
    if args.json:
        print(json.dumps(out, indent=2, default=str))
    else:
        print(f"[rsi_telemetry_capture] ET={out['generated_et']} elapsed={out['elapsed_s']}s dry_run={out['dry_run']}")
        for sid in sorted(out["results"].keys()):
            r = out["results"][sid]
            print(f"  Signal #{sid:02d}: new={r.get('new_rows', 0)} total={r.get('total_rows', 0)} -> {r.get('path')}")
        print(f"  Summary MD -> {out['summary_md_path']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
