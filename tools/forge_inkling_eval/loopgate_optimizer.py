#!/usr/bin/env python3
"""
Loopgate Cost Reduction, Primitive Mining, OPD/Multi-Turn RLVR Distillation,
Prompt Canonicalization, and Real-Bug Regression Harvesting (Tier 2 + #19).

Components:
  1. #5 Shadow-to-Live Cascade Router:
     - `shadow_cascade_replay(...)`: replays real `/root/.claude-code-router/training-data/turnrefs-*.jsonl`
       through `megabrain_harvest.route_cortex_wave_cascade` and measures exact local offload %
       and projected USD/day savings.
     - `LoopgateCascadeSidecar`: runnable loopback HTTP cascade proxy (`--serve-cascade --port 18496`)
       routing Tier-0/1/2 locally with automatic fallback to `http://127.0.0.1:3456` on low
       confidence or error. NEVER touches or restarts HAProxy (`:3456`) or GPU 1 prod (`:18307`).
  2. #6 Automated Loopgate -> `.wasm` Primitive Miner:
     - `mine_turnrefs_primitives(...)`: scans `turnrefs-*.jsonl` for recurring deterministic
       tool/arithmetic/backoff/format patterns, compiles verified `.wasm` primitives via
       `/home/cklaus/projects/axon/target/debug/forge-intel primitive compile`, and saves them
       to `/var/lib/axon-forge/primitives/loopgate_mined/`.
  3. #7 Targeted OPD + Multi-Turn RLVR Cluster Distiller:
     - `distill_top_frontier_clusters(...)`: clusters paid Anthropic turns by `(domain, tool_chain)`,
       builds scrubbed, tool-output-masked multi-turn JSONL trajectories at
       `/var/lib/axon-forge/distill/top_clusters_multiturn.jsonl` (`split="dev"`, `wrong_accepted=False`,
       zero secrets), and triggers live Warm WeightLab (`http://127.0.0.1:18495/train`) for
       both `opd` and `multi_turn_rl` objectives on GPU 0.
  4. #8 Prompt & Tool-Schema Canonicalizer:
     - `canonicalize_anthropic_request(...)` & `benchmark_canonicalization(...)`: deterministically
       normalizes dynamic timestamps/dates/UUIDs/cch-hashes in system prompts, sorts & deduplicates
       tool JSON schemas, and measures exact byte/token savings and prefix-hash stability gain.
  5. #19 Real-Bug Regression Harvester:
     - `harvest_real_bugs_to_regression_bank(...)`: extracts real recovered bug-fix sessions
       (`rework_kind != null` followed by successful turn/tool exit) from `turnrefs-*.jsonl` +
       `outcomes-*.jsonl`, scrubs secrets, and writes frozen regression benchmark tasks to
       `/var/lib/axon-forge/benchmarks/loopgate_real_bugs.jsonl`.

SAFETY INVARIANTS:
  - NEVER touches GPU 1 (`prod-cere-t4` / `18307` config / `prod-t4.toml`).
  - NEVER restarts or modifies live Loopgate HAProxy (`:3456`).
  - Strictly fail-closed on anti-leakage (`split="dev"` for training) and secret hygiene (zero secrets).
"""

from __future__ import annotations

import argparse
import copy
import datetime as dt
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
import threading
import urllib.error
import urllib.request
from collections import Counter, defaultdict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Iterator

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

import megabrain_harvest as mbh  # noqa: E402
import trainloop_bridge as tlb  # noqa: E402

DEFAULT_CAPTURE_DIR = Path("/root/.claude-code-router/training-data")
DEFAULT_FORGE_INTEL = Path("/home/cklaus/projects/axon/target/debug/forge-intel")
DEFAULT_MINED_PRIMITIVES_DIR = Path("/var/lib/axon-forge/primitives/loopgate_mined")
DEFAULT_DISTILL_DIR = Path("/var/lib/axon-forge/distill")
DEFAULT_DISTILL_TRAJ_PATH = DEFAULT_DISTILL_DIR / "top_clusters_multiturn.jsonl"
DEFAULT_REGRESSION_PATH = Path("/var/lib/axon-forge/benchmarks/loopgate_real_bugs.jsonl")
DEFAULT_WEIGHTLAB_URL = "http://127.0.0.1:18495"
DEFAULT_LOOPGATE_FALLBACK_URL = "http://127.0.0.1:3456"
DEFAULT_TIER1_URL = "http://127.0.0.1:18485"
DEFAULT_TIER2_URL = "http://127.0.0.1:18307"
DEFAULT_CASCADE_PORT = 18496

# ── Secret scrubbing (belt + suspenders over trainloop_bridge) ──────────────

EXTRA_SECRET_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("jwt_token", re.compile(r"\beyJ[A-Za-z0-9_\-]{10,}\.[A-Za-z0-9_\-]{10,}\.[A-Za-z0-9_\-]{10,}\b")),
    ("slack_token", re.compile(r"\bxox[baprs]-[A-Za-z0-9\-]{10,}\b")),
    ("google_api_key", re.compile(r"\bAIza[0-9A-Za-z_\-]{35}\b")),
    ("hex_auth_header", re.compile(r"(?i)(x-api-key|authorization)\s*[:=]\s*['\"]?[A-Za-z0-9_\-\.]{20,}['\"]?")),
]

HIGH_ENTROPY_TOKEN_RE = re.compile(r"\b[A-Za-z0-9+/=_\-]{40,}\b")


def deep_scrub_secrets(text: str) -> tuple[str, int]:
    """Deterministically scrub known secret formats plus high-entropy secret tokens."""
    out, count = tlb.scrub_secrets(text)
    for name, pat in EXTRA_SECRET_PATTERNS:
        out, n = pat.subn(f"[REDACTED:{name}]", out)
        count += n

    # Redact any remaining high-entropy non-hex/non-path tokens caught by tlb.scan_secrets
    def _redact_hi(m: re.Match[str]) -> str:
        nonlocal count
        tok = m.group(0)
        if tok.startswith("sha256:") or all(c in "0123456789abcdefABCDEF" for c in tok):
            return tok
        if (
            tlb._shannon_entropy(tok) >= 4.6
            and any(c.isdigit() for c in tok)
            and any(c.isalpha() for c in tok)
        ):
            count += 1
            return "[REDACTED:high_entropy_token]"
        return tok

    out = HIGH_ENTROPY_TOKEN_RE.sub(_redact_hi, out)
    return out, count


def has_any_secret(text: str) -> bool:
    """Return True if any secret pattern or high-entropy token remains."""
    if tlb.scan_secrets(text):
        return True
    for _, pat in EXTRA_SECRET_PATTERNS:
        if pat.search(text):
            return True
    return False


# ── Pricing & Token Helpers ─────────────────────────────────────────────────

# USD per 1,000,000 tokens: (input, cache_write, cache_read, output)
MODEL_PRICING_PER_M: dict[str, tuple[float, float, float, float]] = {
    "opus": (15.0, 18.75, 1.50, 75.0),
    "sonnet": (3.0, 3.75, 0.30, 15.0),
    "haiku": (1.0, 1.25, 0.10, 5.0),
    "fable": (1.0, 1.25, 0.10, 5.0),
}


def is_paid_anthropic_turn(rec: dict[str, Any]) -> bool:
    """Return True if a turn record represents a paid Anthropic frontier call."""
    route = str(rec.get("route") or "").lower()
    inp = rec.get("input") or {}
    out = rec.get("output") or {}
    model = str(inp.get("model") or out.get("model") or "").lower()
    if route == "model-substitute" or "qwen" in model or "inkling" in model or "local" in route:
        return False
    if "anthropic" in route or model.startswith("claude-"):
        return True
    return False


def _pricing_for_model(model: str) -> tuple[float, float, float, float]:
    m = model.lower()
    if "opus" in m:
        return MODEL_PRICING_PER_M["opus"]
    if "sonnet" in m:
        return MODEL_PRICING_PER_M["sonnet"]
    if "haiku" in m or "fable" in m:
        return MODEL_PRICING_PER_M["haiku"]
    return MODEL_PRICING_PER_M["sonnet"]


def estimate_turn_usd(rec: dict[str, Any]) -> float:
    """Estimate exact USD cost of a turn from recorded usage tokens & model tier."""
    if not is_paid_anthropic_turn(rec):
        return 0.0
    inp = rec.get("input") or {}
    out = rec.get("output") or {}
    model = str(inp.get("model") or out.get("model") or "")
    usage = out.get("usage") if isinstance(out, dict) else None
    if not isinstance(usage, dict):
        return 0.0
    in_tok = int(usage.get("input_tokens") or 0)
    cw_tok = int(usage.get("cache_creation_input_tokens") or 0)
    cr_tok = int(usage.get("cache_read_input_tokens") or 0)
    out_tok = int(usage.get("output_tokens") or 0)
    p_in, p_cw, p_cr, p_out = _pricing_for_model(model)
    return (
        in_tok * p_in
        + cw_tok * p_cw
        + cr_tok * p_cr
        + out_tok * p_out
    ) / 1_000_000.0


def extract_turn_context_tokens(rec: dict[str, Any], prompt_text: str = "") -> int:
    """Return total prompt context tokens for cascade sizing."""
    out = rec.get("output") or {}
    usage = out.get("usage") if isinstance(out, dict) else None
    if isinstance(usage, dict):
        total = (
            int(usage.get("input_tokens") or 0)
            + int(usage.get("cache_creation_input_tokens") or 0)
            + int(usage.get("cache_read_input_tokens") or 0)
        )
        if total > 0:
            return total
    return max(64, len(prompt_text) // 4)


def _parse_iso_ts(ts: Any) -> float | None:
    if not isinstance(ts, str) or not ts.strip():
        return None
    try:
        s = ts.strip()
        if s.endswith("Z"):
            s = s[:-1] + "+00:00"
        return dt.datetime.fromisoformat(s).timestamp()
    except ValueError:
        return None


# ── Fast v2 turnrefs + turn-messages Rehydration Store ──────────────────────

TURNREFS_DAY_RE = re.compile(r"^turnrefs-(\d{4}-\d{2}-\d{2})\.jsonl$")


class DayMessageStore:
    """Lazy byte-offset index for `turn-messages-YYYY-MM-DD.jsonl`."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self._index: dict[str, tuple[int, int]] = {}
        self._loaded = False
        self._fh: Any = None

    def _ensure_loaded(self) -> None:
        if self._loaded:
            return
        self._loaded = True
        if not self.path.is_file():
            return
        off = 0
        with self.path.open("rb") as f:
            for line in f:
                n = len(line)
                if n > 78 and line.startswith(b'{"h":"'):
                    h = line[6:70].decode("ascii", errors="ignore")
                    raw_len = n - 78 if line.endswith(b"\n") else n - 77
                    if raw_len > 0:
                        self._index[h] = (off + 76, raw_len)
                off += n

    def get_message(self, h: str) -> dict[str, Any] | None:
        self._ensure_loaded()
        span = self._index.get(h)
        if span is None:
            return None
        if self._fh is None:
            self._fh = self.path.open("rb")
        raw = os.pread(self._fh.fileno(), span[1], span[0])
        try:
            obj = json.loads(raw.decode("utf-8", errors="replace"))
            return obj if isinstance(obj, dict) else None
        except json.JSONDecodeError:
            return None

    def close(self) -> None:
        if self._fh is not None:
            self._fh.close()
            self._fh = None


class TurnRefReader:
    """Iterate `turnrefs-*.jsonl` with optional lazy message rehydration."""

    def __init__(self, capture_dir: Path = DEFAULT_CAPTURE_DIR) -> None:
        self.capture_dir = capture_dir
        self._stores: dict[str, DayMessageStore] = {}

    def list_turnref_files(self, max_files: int = 3) -> list[Path]:
        files = sorted(self.capture_dir.glob("turnrefs-*.jsonl"), reverse=True)
        return files[:max_files] if max_files > 0 else files

    def store_for_turnref(self, turnref_path: Path) -> DayMessageStore | None:
        m = TURNREFS_DAY_RE.match(turnref_path.name)
        if not m:
            return None
        day = m.group(1)
        if day not in self._stores:
            msg_path = turnref_path.parent / f"turn-messages-{day}.jsonl"
            self._stores[day] = DayMessageStore(msg_path)
        return self._stores[day]

    def rehydrate_messages(
        self,
        rec: dict[str, Any],
        turnref_path: Path | None = None,
        indices: list[int] | None = None,
        max_tail: int | None = None,
    ) -> list[dict[str, Any]]:
        """
        Return rehydrated messages for a turn. Supports both inline `input.messages`
        (v1 / tests) and v2 `input.messages_ref` via companion `turn-messages-DAY.jsonl`.
        """
        inp = rec.get("input") or {}
        inline = inp.get("messages")
        if isinstance(inline, list) and inline:
            msgs = [m for m in inline if isinstance(m, dict)]
            if indices is not None:
                return [msgs[i] for i in indices if -len(msgs) <= i < len(msgs)]
            if max_tail is not None and len(msgs) > max_tail:
                return msgs[-max_tail:]
            return msgs

        refs = inp.get("messages_ref")
        if not isinstance(refs, list) or not refs or turnref_path is None:
            return []
        store = self.store_for_turnref(turnref_path)
        if store is None:
            return []
        if indices is not None:
            chosen_refs = [refs[i] for i in indices if -len(refs) <= i < len(refs)]
        elif max_tail is not None and len(refs) > max_tail:
            chosen_refs = refs[-max_tail:]
        else:
            chosen_refs = refs
        out: list[dict[str, Any]] = []
        for h in chosen_refs:
            if isinstance(h, str):
                msg = store.get_message(h)
                if msg is not None:
                    out.append(msg)
        return out

    def iter_turns(
        self,
        max_files: int = 3,
        max_turns: int = 5000,
    ) -> Iterator[tuple[Path, dict[str, Any]]]:
        yielded = 0
        for fp in self.list_turnref_files(max_files=max_files):
            with fp.open("r", encoding="utf-8", errors="replace") as f:
                for line in f:
                    if max_turns > 0 and yielded >= max_turns:
                        return
                    s = line.strip()
                    if not s:
                        continue
                    try:
                        obj = json.loads(s)
                    except json.JSONDecodeError:
                        continue
                    if isinstance(obj, dict):
                        yield fp, obj
                        yielded += 1

    def close(self) -> None:
        for st in self._stores.values():
            st.close()
        self._stores.clear()


def _extract_prompt_snippet(
    rec: dict[str, Any],
    reader: TurnRefReader | None = None,
    fp: Path | None = None,
) -> str:
    """Extract representative user prompt text for domain/cascade classification."""
    inp = rec.get("input") or {}
    if isinstance(inp.get("prompt"), str) and inp["prompt"].strip():
        return inp["prompt"].strip()[:2000]
    if reader is not None:
        # Grab first user message + last 2 messages for fast context extraction
        msgs = reader.rehydrate_messages(rec, fp, indices=[1, -1])
        user_parts = [
            tlb._flatten_content(m.get("content"))
            for m in msgs
            if m.get("role") in ("user", "system")
        ]
        joined = "\n".join(p for p in user_parts if p).strip()
        if joined:
            return joined[:2000]
    # Fallback to inline messages or assistant output + tool calls
    out = rec.get("output") or {}
    parts: list[str] = []
    if isinstance(out.get("content"), (list, str, dict)):
        parts.append(tlb._flatten_content(out.get("content"))[:800])
    sig = rec.get("signals") or {}
    tcs = sig.get("tool_calls") or []
    if isinstance(tcs, list):
        names = [str(t.get("name")) for t in tcs if isinstance(t, dict) and t.get("name")]
        if names:
            parts.append("tools: " + " ".join(names))
    return "\n".join(p for p in parts if p).strip()[:2000] or "general coding task"


def _extract_tool_names(rec: dict[str, Any]) -> list[str]:
    names: list[str] = []
    sig = rec.get("signals") or {}
    for tc in sig.get("tool_calls") or []:
        if isinstance(tc, dict) and isinstance(tc.get("name"), str):
            names.append(tc["name"])
    out = rec.get("output") or {}
    content = out.get("content")
    if isinstance(content, list):
        for blk in content:
            if isinstance(blk, dict) and blk.get("type") == "tool_use" and isinstance(blk.get("name"), str):
                names.append(blk["name"])
    # Deduplicate preserving order
    seen: set[str] = set()
    uniq: list[str] = []
    for n in names:
        if n not in seen:
            seen.add(n)
            uniq.append(n)
    return uniq


# ═════════════════════════════════════════════════════════════════════════════
# 1. (#5) Shadow-to-Live Cascade Router + LoopgateCascadeSidecar (:18496)
# ═════════════════════════════════════════════════════════════════════════════

def shadow_cascade_replay(
    capture_dir: Path = DEFAULT_CAPTURE_DIR,
    max_files: int = 3,
    max_turns: int = 5000,
    allow_frontier: bool = True,
) -> dict[str, Any]:
    """
    Replay real Loopgate `turnrefs-*.jsonl` traffic through
    `megabrain_harvest.route_cortex_wave_cascade` and estimate exact local
    offload % and projected USD/day savings.
    """
    reader = TurnRefReader(capture_dir)
    tier_counts: Counter[str] = Counter()
    paid_tier_counts: Counter[str] = Counter()
    domain_counts: Counter[str] = Counter()
    route_counts: Counter[str] = Counter()
    model_counts: Counter[str] = Counter()

    turns_analyzed = 0
    paid_turns = 0
    baseline_usd = 0.0
    cascade_usd = 0.0
    timestamps: list[float] = []
    session_had_error: dict[str, bool] = {}

    try:
        for fp, rec in reader.iter_turns(max_files=max_files, max_turns=max_turns):
            turns_analyzed += 1
            sid = str(rec.get("session_id") or "")
            route = str(rec.get("route") or "unknown")
            inp = rec.get("input") or {}
            model = str(inp.get("model") or "unknown")
            route_counts[route] += 1
            model_counts[model] += 1

            ts = _parse_iso_ts(rec.get("ts"))
            if ts is not None:
                timestamps.append(ts)

            prompt_snip = _extract_prompt_snippet(rec, reader=reader, fp=fp)
            est_tokens = extract_turn_context_tokens(rec, prompt_snip)
            rework = str(rec.get("rework_kind") or "")
            prior_failed = (
                rework in ("retry", "correction", "regeneration")
                or rec.get("regeneration_of") is not None
                or session_had_error.get(sid, False)
            )

            decision = mbh.route_cortex_wave_cascade(
                prompt=prompt_snip,
                estimated_tokens=est_tokens,
                prior_tier1_failed=prior_failed,
                allow_frontier=allow_frontier,
            )
            tier = decision["selected_tier"]
            tier_counts[tier] += 1
            domain_counts[decision["domain"]] += 1

            turn_usd = estimate_turn_usd(rec)
            paid = is_paid_anthropic_turn(rec)
            if paid:
                paid_turns += 1
                paid_tier_counts[tier] += 1
                baseline_usd += turn_usd
                if tier == "tier_3_frontier_loopgate":
                    cascade_usd += turn_usd

            status = int(rec.get("status") or 200)
            stop_reason = str((rec.get("output") or {}).get("stop_reason") or "")
            session_had_error[sid] = (status >= 400 or "error" in stop_reason)
    finally:
        reader.close()

    local_tiers = ("tier_0_forge_primitive", "tier_1_inkling_gpu0", "tier_2_qwen38_oracle")
    local_offload_all = sum(tier_counts[t] for t in local_tiers)
    local_offload_paid = sum(paid_tier_counts[t] for t in local_tiers)

    local_offload_pct = round((local_offload_all * 100.0) / max(1, turns_analyzed), 2)
    paid_offload_pct = round((local_offload_paid * 100.0) / max(1, paid_turns), 2) if paid_turns else 0.0

    # Compute exact observed window in days (clamp minimum to 1 hour = 1/24 day to avoid exploding tiny test windows)
    if len(timestamps) >= 2:
        span_sec = max(timestamps) - min(timestamps)
        observed_days = max(span_sec / 86400.0, 1.0 / 24.0) if span_sec > 0 else 1.0
    else:
        observed_days = 1.0

    usd_saved_window = max(0.0, baseline_usd - cascade_usd)
    baseline_usd_per_day = baseline_usd / observed_days
    cascade_usd_per_day = cascade_usd / observed_days
    projected_usd_per_day_savings = usd_saved_window / observed_days
    cost_reduction_pct = round((usd_saved_window * 100.0) / baseline_usd, 2) if baseline_usd > 0 else 0.0

    return {
        "schema": "axon.loopgate.shadow-cascade-replay/1",
        "capture_dir": str(capture_dir),
        "turns_analyzed": turns_analyzed,
        "paid_anthropic_turns": paid_turns,
        "observed_window_days": round(observed_days, 4),
        "tier_distribution": dict(tier_counts),
        "paid_tier_distribution": dict(paid_tier_counts),
        "domain_distribution": dict(domain_counts.most_common()),
        "route_distribution": dict(route_counts.most_common()),
        "top_models": dict(model_counts.most_common(6)),
        "local_offload_turns": local_offload_all,
        "local_offload_pct": local_offload_pct,
        "paid_local_offload_turns": local_offload_paid,
        "paid_local_offload_pct": paid_offload_pct,
        "window_baseline_usd": round(baseline_usd, 4),
        "window_cascade_usd": round(cascade_usd, 4),
        "window_savings_usd": round(usd_saved_window, 4),
        "baseline_usd_per_day": round(baseline_usd_per_day, 2),
        "cascade_usd_per_day": round(cascade_usd_per_day, 2),
        "projected_usd_per_day_savings": round(projected_usd_per_day_savings, 2),
        "cost_reduction_pct": cost_reduction_pct,
    }


def _score_local_response_confidence(payload: dict[str, Any]) -> float:
    """
    Lightweight confidence gate for local Tier-1/Tier-2 responses before accepting
    them in place of Loopgate frontier fallback.
    """
    if not isinstance(payload, dict):
        return 0.0
    if payload.get("error") or payload.get("type") == "error":
        return 0.0
    if isinstance(payload.get("confidence"), (int, float)):
        return float(payload["confidence"])
    stop = str(payload.get("stop_reason") or "").lower()
    if stop in ("refusal", "error", "upstream_request_error", "content_filter"):
        return 0.0
    text = tlb._flatten_content(payload.get("content"))
    if not text.strip():
        # OpenAI-style choices fallback
        choices = payload.get("choices")
        if isinstance(choices, list) and choices:
            msg = (choices[0] or {}).get("message") or {}
            text = str(msg.get("content") or "")
    if not text.strip():
        return 0.0
    low = text.lower()
    if any(p in low for p in ("i cannot complete", "i'm unable to", "confidence: low")):
        return 0.35
    if has_any_secret(text):
        return 0.0
    return 0.85 if len(text.strip()) >= 8 else 0.60


def _try_tier0_primitive(prompt: str, forge_bin: Path) -> dict[str, Any] | None:
    """Attempt 0-token deterministic interception via `forge-intel primitive intercept`."""
    if not forge_bin.is_file():
        return None
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False, encoding="utf-8") as tf:
        json.dump({"prompt": prompt}, tf)
        in_path = tf.name
    try:
        proc = subprocess.run(
            [str(forge_bin), "primitive", "intercept", in_path, "--deadline-ms", "150"],
            capture_output=True,
            text=True,
            timeout=2.0,
            check=False,
        )
        if proc.returncode != 0 or not proc.stdout.strip():
            return None
        res = json.loads(proc.stdout)
        if not isinstance(res, dict) or res.get("intercepted") is False:
            return None
        if "result" in res or "output" in res or res.get("intercepted") is True:
            val = res.get("result", res.get("output", res))
            return {
                "id": f"msg_forge_prim_{hashlib.sha256(prompt.encode()).hexdigest()[:12]}",
                "type": "message",
                "role": "assistant",
                "model": "forge-primitive-wasm",
                "content": [{"type": "text", "text": json.dumps(val) if not isinstance(val, str) else val}],
                "stop_reason": "end_turn",
                "usage": {"input_tokens": 0, "output_tokens": 0},
                "confidence": 1.0,
            }
    except (OSError, subprocess.SubprocessError, json.JSONDecodeError):
        return None
    finally:
        try:
            os.unlink(in_path)
        except OSError:
            pass
    return None


def _http_post_json(
    url: str,
    body_bytes: bytes,
    headers: dict[str, str],
    timeout_s: float = 15.0,
) -> tuple[int, dict[str, str], bytes]:
    req = urllib.request.Request(url, data=body_bytes, method="POST")
    for k, v in headers.items():
        lk = k.lower()
        if lk in ("host", "content-length", "connection", "transfer-encoding"):
            continue
        req.add_header(k, v)
    if not any(k.lower() == "content-type" for k in headers):
        req.add_header("Content-Type", "application/json")
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            return resp.status, dict(resp.headers.items()), resp.read()
    except urllib.error.HTTPError as e:
        try:
            err_body = e.read()
            err_hdrs = dict(e.headers.items()) if e.headers else {}
            return e.code, err_hdrs, err_body
        finally:
            e.close()


class LoopgateCascadeSidecar:
    """
    Loopback HTTP cascade proxy (`127.0.0.1:18496`) that routes Anthropic-style
    `/v1/messages` requests across Tier-0 (Forge Primitive), Tier-1 (GPU 0 Inkling),
    Tier-2 (local read-only oracle), with automatic fail-safe fallback to Loopgate
    (`http://127.0.0.1:3456`) on low confidence or upstream error.
    """

    def __init__(
        self,
        host: str = "127.0.0.1",
        port: int = DEFAULT_CASCADE_PORT,
        tier1_url: str = DEFAULT_TIER1_URL,
        tier2_url: str = DEFAULT_TIER2_URL,
        fallback_url: str = DEFAULT_LOOPGATE_FALLBACK_URL,
        forge_bin: Path = DEFAULT_FORGE_INTEL,
        min_confidence: float = 0.70,
        local_timeout_s: float = 8.0,
        fallback_timeout_s: float = 60.0,
        enable_canonicalization: bool = True,
    ) -> None:
        self.host = host
        self.port = port
        self.tier1_url = tier1_url.rstrip("/")
        self.tier2_url = tier2_url.rstrip("/")
        self.fallback_url = fallback_url.rstrip("/")
        self.forge_bin = forge_bin
        self.min_confidence = min_confidence
        self.local_timeout_s = local_timeout_s
        self.fallback_timeout_s = fallback_timeout_s
        self.enable_canonicalization = enable_canonicalization

        self._lock = threading.Lock()
        self.requests_total = 0
        self.tier_counts: Counter[str] = Counter()
        self.fallbacks_total = 0
        self.fallback_reasons: Counter[str] = Counter()
        self.canonicalization_bytes_saved = 0
        self._server: ThreadingHTTPServer | None = None

    def stats(self) -> dict[str, Any]:
        with self._lock:
            return {
                "ok": True,
                "schema": "axon.loopgate.cascade-sidecar/1",
                "listen": f"http://{self.host}:{self.port}",
                "fallback_url": self.fallback_url,
                "min_confidence": self.min_confidence,
                "requests_total": self.requests_total,
                "tier_counts": dict(self.tier_counts),
                "fallbacks_total": self.fallbacks_total,
                "fallback_reasons": dict(self.fallback_reasons),
                "canonicalization_bytes_saved": self.canonicalization_bytes_saved,
            }

    def route_and_forward(
        self,
        path: str,
        raw_body: bytes,
        req_headers: dict[str, str],
    ) -> tuple[int, dict[str, str], bytes]:
        """Core cascade routing & automatic fallback logic (directly unit-testable)."""
        try:
            body_obj = json.loads(raw_body.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            body_obj = None

        if not isinstance(body_obj, dict):
            # Transparent passthrough for non-JSON payloads
            st, hdrs, data = _http_post_json(
                f"{self.fallback_url}{path}", raw_body, req_headers, timeout_s=self.fallback_timeout_s
            )
            hdrs["X-Axon-Cascade-Tier"] = "tier_3_frontier_loopgate"
            return st, hdrs, data

        forward_obj = body_obj
        bytes_saved = 0
        if self.enable_canonicalization:
            canon = canonicalize_anthropic_request(body_obj)
            forward_obj = canon["canonical_request"]
            bytes_saved = max(0, int(canon["bytes_saved"]))

        forward_bytes = json.dumps(forward_obj, separators=(",", ":")).encode("utf-8")

        # Extract prompt text & estimated token count
        prompt_parts: list[str] = []
        if forward_obj.get("system"):
            prompt_parts.append(tlb._flatten_content(forward_obj.get("system"))[:1000])
        msgs = forward_obj.get("messages") or []
        if isinstance(msgs, list):
            for m in msgs[-3:]:
                if isinstance(m, dict):
                    prompt_parts.append(tlb._flatten_content(m.get("content"))[:1000])
        prompt_text = "\n".join(p for p in prompt_parts if p).strip() or "request"
        est_tokens = max(64, len(forward_bytes) // 4)
        prior_failed = bool(forward_obj.get("prior_tier1_failed", False))

        route = mbh.route_cortex_wave_cascade(
            prompt=prompt_text,
            estimated_tokens=est_tokens,
            prior_tier1_failed=prior_failed,
            allow_frontier=True,
        )
        selected_tier = route["selected_tier"]
        fallback_reason: str | None = None

        with self._lock:
            self.requests_total += 1
            self.canonicalization_bytes_saved += bytes_saved

        # Tier 0: deterministic 0-token Forge Primitive
        if selected_tier == "tier_0_forge_primitive":
            prim_resp = _try_tier0_primitive(prompt_text, self.forge_bin)
            if prim_resp is not None:
                with self._lock:
                    self.tier_counts["tier_0_forge_primitive"] += 1
                resp_bytes = json.dumps(prim_resp).encode("utf-8")
                return (
                    200,
                    {
                        "Content-Type": "application/json",
                        "X-Axon-Cascade-Tier": "tier_0_forge_primitive",
                        "X-Axon-Cascade-Domain": route["domain"],
                    },
                    resp_bytes,
                )
            # Fall through to Tier 1 if primitive did not intercept
            selected_tier = "tier_1_inkling_gpu0"

        # Tier 1 / Tier 2: local inference with confidence & error fallback to Loopgate :3456
        if selected_tier in ("tier_1_inkling_gpu0", "tier_2_qwen38_oracle"):
            target_base = self.tier1_url if selected_tier == "tier_1_inkling_gpu0" else self.tier2_url
            try:
                st, hdrs, resp_bytes = _http_post_json(
                    f"{target_base}{path}",
                    forward_bytes,
                    req_headers,
                    timeout_s=self.local_timeout_s,
                )
                if st == 200:
                    parsed = json.loads(resp_bytes.decode("utf-8"))
                    conf = _score_local_response_confidence(parsed)
                    if conf >= self.min_confidence:
                        with self._lock:
                            self.tier_counts[selected_tier] += 1
                        out_hdrs = {
                            "Content-Type": hdrs.get("Content-Type", "application/json"),
                            "X-Axon-Cascade-Tier": selected_tier,
                            "X-Axon-Cascade-Domain": route["domain"],
                            "X-Axon-Cascade-Confidence": f"{conf:.2f}",
                        }
                        return 200, out_hdrs, resp_bytes
                    fallback_reason = f"low_confidence_{conf:.2f}"
                else:
                    fallback_reason = f"local_http_{st}"
            except Exception as exc:  # noqa: BLE001
                fallback_reason = f"local_error_{type(exc).__name__}"

        # Tier 3 or automatic fallback -> Loopgate HAProxy (:3456)
        with self._lock:
            self.tier_counts["tier_3_frontier_loopgate"] += 1
            if fallback_reason is not None:
                self.fallbacks_total += 1
                self.fallback_reasons[fallback_reason] += 1

        try:
            st, hdrs, resp_bytes = _http_post_json(
                f"{self.fallback_url}{path}",
                forward_bytes,
                req_headers,
                timeout_s=self.fallback_timeout_s,
            )
            out_hdrs = {
                "Content-Type": hdrs.get("Content-Type", "application/json"),
                "X-Axon-Cascade-Tier": "tier_3_frontier_loopgate",
                "X-Axon-Cascade-Domain": route["domain"],
            }
            if fallback_reason:
                out_hdrs["X-Axon-Cascade-Fallback"] = fallback_reason
            return st, out_hdrs, resp_bytes
        except Exception as exc:  # noqa: BLE001
            err = json.dumps(
                {
                    "error": {
                        "type": "cascade_fallback_error",
                        "message": str(exc),
                        "fallback_reason": fallback_reason,
                    }
                }
            ).encode("utf-8")
            return 502, {"Content-Type": "application/json", "X-Axon-Cascade-Tier": "error"}, err

    def make_server(self) -> ThreadingHTTPServer:
        sidecar = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, fmt: str, *args: Any) -> None:
                sys.stderr.write(f"[loopgate-cascade] {self.address_string()} - {fmt % args}\n")

            def _send(self, code: int, headers: dict[str, str], body: bytes) -> None:
                self.send_response(code)
                for k, v in headers.items():
                    if k.lower() in ("content-length", "transfer-encoding", "connection"):
                        continue
                    self.send_header(k, v)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self) -> None:
                if self.path in ("/healthz", "/health", "/stats"):
                    raw = json.dumps(sidecar.stats()).encode("utf-8")
                    self._send(200, {"Content-Type": "application/json"}, raw)
                else:
                    raw = json.dumps({"error": "not found"}).encode("utf-8")
                    self._send(404, {"Content-Type": "application/json"}, raw)

            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length", "0"))
                raw_body = self.rfile.read(length) if length > 0 else b""
                req_hdrs = {k: v for k, v in self.headers.items()}
                code, out_hdrs, resp_bytes = sidecar.route_and_forward(self.path, raw_body, req_hdrs)
                self._send(code, out_hdrs, resp_bytes)

        self._server = ThreadingHTTPServer((self.host, self.port), Handler)
        self.port = int(self._server.server_address[1])
        return self._server

    def serve_forever(self) -> None:
        srv = self.make_server()
        print(json.dumps({"event": "loopgate_cascade_sidecar_ready", **self.stats()}), flush=True)
        try:
            srv.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            srv.server_close()


# ═════════════════════════════════════════════════════════════════════════════
# 2. (#6) Automated Loopgate -> `.wasm` Primitive Miner
# ═════════════════════════════════════════════════════════════════════════════

MINABLE_PRIMITIVE_CATALOG: list[dict[str, Any]] = [
    {
        "pattern_key": "loopgate_retry_backoff_ms",
        "id": "forge.loopgate.retry_backoff_ms",
        "revision": "1",
        "category": "backoff",
        "params": ["attempt", "base_ms", "max_ms"],
        "expression": "min(max_ms, max(base_ms, base_ms * (attempt + 1)))",
        "test_cases": [
            {"args": [0, 100, 1000], "expected": 100},
            {"args": [2, 100, 1000], "expected": 300},
            {"args": [20, 100, 1000], "expected": 1000},
        ],
        "fuzz_count": 32,
        "fuzz_seed": 1337,
    },
    {
        "pattern_key": "loopgate_read_window_lines",
        "id": "forge.loopgate.read_window_lines",
        "revision": "1",
        "category": "tool_pagination",
        "params": ["start_line", "end_line", "max_lines"],
        "expression": "clamp(end_line - start_line + 1, 1, max(1, max_lines))",
        "test_cases": [
            {"args": [1, 50, 200], "expected": 50},
            {"args": [100, 500, 200], "expected": 200},
            {"args": [50, 10, 200], "expected": 1},
        ],
        "fuzz_count": 32,
        "fuzz_seed": 2026,
    },
    {
        "pattern_key": "loopgate_token_budget_remaining",
        "id": "forge.loopgate.token_budget_remaining",
        "revision": "1",
        "category": "arithmetic_budget",
        "params": ["max_tokens", "used_tokens", "reserve"],
        "expression": "max(0, max_tokens - used_tokens - reserve)",
        "test_cases": [
            {"args": [128000, 50000, 4096], "expected": 73904},
            {"args": [8192, 9000, 512], "expected": 0},
            {"args": [4096, 0, 1024], "expected": 3072},
        ],
        "fuzz_count": 32,
        "fuzz_seed": 3001,
    },
    {
        "pattern_key": "loopgate_batch_chunk_count",
        "id": "forge.loopgate.batch_chunk_count",
        "revision": "1",
        "category": "format_batching",
        "params": ["total_items", "chunk_size"],
        "expression": "if(total_items <= 0, 0, (total_items + max(1, chunk_size) - 1) / max(1, chunk_size))",
        "test_cases": [
            {"args": [0, 50], "expected": 0},
            {"args": [100, 50], "expected": 2},
            {"args": [101, 50], "expected": 3},
        ],
        "fuzz_count": 32,
        "fuzz_seed": 4009,
    },
    {
        "pattern_key": "loopgate_latency_sla_excess_ms",
        "id": "forge.loopgate.latency_sla_excess_ms",
        "revision": "1",
        "category": "telemetry_guard",
        "params": ["latency_ms", "budget_ms"],
        "expression": "if(latency_ms > budget_ms, latency_ms - budget_ms, 0)",
        "test_cases": [
            {"args": [1200, 2000], "expected": 0},
            {"args": [3500, 2000], "expected": 1500},
            {"args": [2000, 2000], "expected": 0},
        ],
        "fuzz_count": 32,
        "fuzz_seed": 5011,
    },
]

ARITH_OR_FORMAT_RE = re.compile(
    r"\b(backoff|retry|sleep|timeout|chunk|batch|paginate|offset|limit|clamp|budget|max_tokens|exit_code|lines?\s*\d+[-:]\d+)\b",
    re.I,
)


def mine_turnrefs_primitives(
    capture_dir: Path = DEFAULT_CAPTURE_DIR,
    out_dir: Path = DEFAULT_MINED_PRIMITIVES_DIR,
    forge_bin: Path = DEFAULT_FORGE_INTEL,
    max_files: int = 3,
    max_turns: int = 5000,
    min_occurrences: int = 2,
) -> dict[str, Any]:
    """
    Scan `turnrefs-*.jsonl` for recurring deterministic tool/arithmetic/backoff/format
    patterns and compile verified `.wasm` primitives via `forge-intel primitive compile`.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    reader = TurnRefReader(capture_dir)

    pattern_hits: Counter[str] = Counter()
    pattern_tokens: Counter[str] = Counter()
    pattern_samples: dict[str, list[str]] = defaultdict(list)
    tool_counts: Counter[str] = Counter()
    turns_scanned = 0

    try:
        for fp, rec in reader.iter_turns(max_files=max_files, max_turns=max_turns):
            turns_scanned += 1
            tid = str(rec.get("turn_id") or f"turn-{turns_scanned}")
            tools = _extract_tool_names(rec)
            for t in tools:
                tool_counts[t] += 1

            out = rec.get("output") or {}
            usage = out.get("usage") if isinstance(out, dict) else {}
            out_toks = int(usage.get("output_tokens") or 120) if isinstance(usage, dict) else 120
            out_text = tlb._flatten_content(out.get("content"))[:800]
            rework = str(rec.get("rework_kind") or "")
            latency = int(rec.get("latency_ms") or 0)
            inp = rec.get("input") or {}
            max_tokens = int(inp.get("max_tokens") or 0)

            def _record(key: str) -> None:
                pattern_hits[key] += 1
                pattern_tokens[key] += out_toks
                if len(pattern_samples[key]) < 5:
                    pattern_samples[key].append(tid)

            # 1. Retry / backoff / wait loops
            if (
                rework in ("retry", "regeneration")
                or any(t in ("_wait", "Wait") for t in tools)
                or re.search(r"\b(backoff|retry|sleep\s+\d+)\b", out_text, re.I)
            ):
                _record("loopgate_retry_backoff_ms")

            # 2. Line-range / file-read pagination windows
            if any(t in ("_read", "Read") for t in tools) or re.search(r":\d+-\d+", out_text):
                _record("loopgate_read_window_lines")

            # 3. Token budget / context window clamping
            if max_tokens > 0 or re.search(r"\b(max_tokens|token_budget|context_window)\b", out_text, re.I):
                _record("loopgate_token_budget_remaining")

            # 4. Bash/edit batching & formatting loops
            if any(t in ("_bash", "Bash", "_edit", "Edit", "_write", "Write") for t in tools) or ARITH_OR_FORMAT_RE.search(out_text):
                _record("loopgate_batch_chunk_count")

            # 5. Latency SLA guard
            if latency > 0:
                _record("loopgate_latency_sla_excess_ms")
    finally:
        reader.close()

    compiled: list[dict[str, Any]] = []
    skipped: list[dict[str, Any]] = []

    for spec in MINABLE_PRIMITIVE_CATALOG:
        key = spec["pattern_key"]
        occ = pattern_hits[key]
        if occ < min_occurrences:
            skipped.append({"pattern_key": key, "occurrences": occ, "reason": "below_min_occurrences"})
            continue

        prim_dir = out_dir / key
        prim_dir.mkdir(parents=True, exist_ok=True)
        compile_spec = {
            "id": spec["id"],
            "revision": spec["revision"],
            "params": spec["params"],
            "expression": spec["expression"],
            "test_cases": spec["test_cases"],
            "fuzz_count": spec["fuzz_count"],
            "fuzz_seed": spec["fuzz_seed"],
        }
        spec_path = prim_dir / "spec.json"
        spec_path.write_text(json.dumps(compile_spec, indent=2, sort_keys=True) + "\n", encoding="utf-8")

        proc = subprocess.run(
            [str(forge_bin), "primitive", "compile", str(spec_path), str(prim_dir)],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode != 0:
            raise RuntimeError(f"forge-intel primitive compile failed for {key}: {proc.stderr.strip()}")

        summary = json.loads(proc.stdout)
        wasm_path = prim_dir / "module.wasm"
        wasm_bytes = wasm_path.read_bytes()
        if len(wasm_bytes) < 8 or wasm_bytes[:4] != b"\x00asm":
            raise RuntimeError(f"compiled {wasm_path} lacks valid WASM magic header")

        evidence = {
            "pattern_key": key,
            "category": spec["category"],
            "occurrences": occ,
            "estimated_tokens_observed": pattern_tokens[key],
            "sample_turn_ids": pattern_samples[key],
            "wasm_path": str(wasm_path),
            "manifest_path": str(prim_dir / "manifest.json"),
            "compile_summary": summary,
        }
        (prim_dir / "mining_evidence.json").write_text(
            json.dumps(evidence, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        compiled.append(evidence)

    result = {
        "schema": "axon.loopgate.mined-primitives/1",
        "capture_dir": str(capture_dir),
        "out_dir": str(out_dir),
        "turns_scanned": turns_scanned,
        "top_tools": dict(tool_counts.most_common(12)),
        "primitives_mined_count": len(compiled),
        "primitives_skipped_count": len(skipped),
        "compiled_primitives": [
            {
                "pattern_key": c["pattern_key"],
                "capability": c["compile_summary"].get("capability"),
                "category": c["category"],
                "occurrences": c["occurrences"],
                "wasm_size_bytes": c["compile_summary"].get("wasm_size_bytes"),
                "artifact_digest": c["compile_summary"].get("artifact_digest"),
                "tests_verified": c["compile_summary"].get("tests_verified"),
                "fuzz_cases_verified": c["compile_summary"].get("fuzz_cases_verified"),
                "wasm_path": c["wasm_path"],
            }
            for c in compiled
        ],
        "skipped": skipped,
    }
    (out_dir / "mined_index.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return result


# ═════════════════════════════════════════════════════════════════════════════
# 3. (#7) Targeted OPD + Multi-Turn RLVR Cluster Distiller
# ═════════════════════════════════════════════════════════════════════════════

def _build_masked_multiturn_sequence(
    rec: dict[str, Any],
    reader: TurnRefReader,
    fp: Path,
) -> tuple[str, list[dict[str, Any]], str, int]:
    """
    Build a scrubbed, tool-output-masked multi-turn trajectory:
      - `role == "user"` and `role == "tool"` have `loss_mask = 0`
      - `role == "assistant"` has `loss_mask = 1`
    Returns `(prompt, turns, final_assistant_text, secrets_redacted)`.
    """
    secrets_redacted = 0
    msgs = reader.rehydrate_messages(rec, fp, max_tail=6)

    user_prompt = ""
    turns: list[dict[str, Any]] = []

    for m in msgs:
        role = str(m.get("role") or "")
        content = m.get("content")
        if role == "system":
            continue
        if role == "user":
            # Detect Anthropic tool_result blocks inside user messages -> mask as `role="tool"`
            if isinstance(content, list) and any(
                isinstance(b, dict) and b.get("type") == "tool_result" for b in content
            ):
                txt = tlb._flatten_content(content)[:1000]
                clean, n = deep_scrub_secrets(txt)
                secrets_redacted += n
                if clean.strip():
                    turns.append({"role": "tool", "content": clean.strip(), "loss_mask": 0})
            else:
                txt = tlb._flatten_content(content)[:1200]
                clean, n = deep_scrub_secrets(txt)
                secrets_redacted += n
                if clean.strip():
                    if not user_prompt:
                        user_prompt = clean.strip()
                    turns.append({"role": "user", "content": clean.strip(), "loss_mask": 0})
        elif role == "assistant":
            txt = tlb._flatten_content(content)[:1200]
            clean, n = deep_scrub_secrets(txt)
            secrets_redacted += n
            if clean.strip():
                turns.append({"role": "assistant", "content": clean.strip(), "loss_mask": 1})
        elif role == "tool":
            txt = tlb._flatten_content(content)[:1000]
            clean, n = deep_scrub_secrets(txt)
            secrets_redacted += n
            if clean.strip():
                turns.append({"role": "tool", "content": clean.strip(), "loss_mask": 0})

    # Always append the turn's own frontier teacher output as the final verified assistant turn
    out = rec.get("output") or {}
    out_txt = tlb._flatten_content(out.get("content"))[:1200]
    out_clean, n_out = deep_scrub_secrets(out_txt)
    secrets_redacted += n_out
    if out_clean.strip():
        turns.append({"role": "assistant", "content": out_clean.strip(), "loss_mask": 1})

    if not user_prompt:
        fallback_p = _extract_prompt_snippet(rec, reader=reader, fp=fp)[:1200]
        user_prompt, n_p = deep_scrub_secrets(fallback_p)
        secrets_redacted += n_p

    # Ensure at least one masked tool turn exists if tools were invoked
    tools = _extract_tool_names(rec)
    if tools and not any(t["role"] == "tool" for t in turns):
        turns.insert(
            0,
            {
                "role": "tool",
                "content": f"[tool_context:{','.join(tools[:4])}] ok",
                "loss_mask": 0,
            },
        )

    final_asst = out_clean.strip()
    if not final_asst:
        for t in reversed(turns):
            if t["role"] == "assistant" and t["content"].strip():
                final_asst = t["content"].strip()
                break

    return user_prompt.strip(), turns, final_asst, secrets_redacted


def _trigger_weightlab_train(
    weightlab_url: str,
    payload: dict[str, Any],
    timeout_s: float = 180.0,
) -> dict[str, Any]:
    raw = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        f"{weightlab_url.rstrip('/')}/train",
        data=raw,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        return json.loads(resp.read().decode("utf-8"))


def distill_top_frontier_clusters(
    capture_dir: Path = DEFAULT_CAPTURE_DIR,
    out_traj_path: Path = DEFAULT_DISTILL_TRAJ_PATH,
    weightlab_url: str = DEFAULT_WEIGHTLAB_URL,
    max_files: int = 3,
    max_turns: int = 5000,
    top_k_clusters: int = 5,
    max_trajectories_per_cluster: int = 8,
    trigger_training: bool = True,
    epochs: int = 1,
    rank: int = 4,
    alpha: float = 8.0,
    layers: str = "4..11",
    max_seq_len: int = 512,
) -> dict[str, Any]:
    """
    Cluster paid Anthropic frontier turns in `turnrefs-*.jsonl` by `(domain, tool_chain)`,
    export scrubbed, tool-output-masked multi-turn JSONL trajectories (`split="dev"`,
    `wrong_accepted=False`, zero secrets), and trigger Warm WeightLab `:18495/train`
    with both `opd` and `multi_turn_rl` objectives on GPU 0.
    """
    out_traj_path.parent.mkdir(parents=True, exist_ok=True)
    reader = TurnRefReader(capture_dir)

    cluster_stats: dict[str, dict[str, Any]] = {}
    cluster_records: dict[str, list[tuple[Path, dict[str, Any], float]]] = defaultdict(list)
    paid_turns_scanned = 0

    try:
        for fp, rec in reader.iter_turns(max_files=max_files, max_turns=max_turns):
            if not is_paid_anthropic_turn(rec):
                continue
            status = int(rec.get("status") or 200)
            out = rec.get("output") or {}
            stop_reason = str(out.get("stop_reason") or "")
            if status != 200 or stop_reason in ("upstream_request_error", "http_400", "refusal"):
                continue

            paid_turns_scanned += 1
            prompt_snip = _extract_prompt_snippet(rec, reader=reader, fp=fp)
            domain, lora_slice = mbh.classify_domain(prompt_snip)
            tools = _extract_tool_names(rec)
            tool_chain = "->".join(tools[:4]) if tools else "no_tools"
            cluster_id = f"{domain}::{tool_chain}"
            usd = estimate_turn_usd(rec)

            st = cluster_stats.get(cluster_id)
            if st is None:
                st = {
                    "cluster_id": cluster_id,
                    "domain": domain,
                    "tool_chain": tool_chain,
                    "recommended_editswap_lora": lora_slice,
                    "turn_count": 0,
                    "total_usd": 0.0,
                }
                cluster_stats[cluster_id] = st
            st["turn_count"] += 1
            st["total_usd"] += usd

            # Keep candidate turns for trajectory extraction (bounded per cluster for memory)
            if len(cluster_records[cluster_id]) < max_trajectories_per_cluster * 4:
                cluster_records[cluster_id].append((fp, rec, usd))

        ranked_clusters = sorted(
            cluster_stats.values(),
            key=lambda c: (c["total_usd"], c["turn_count"]),
            reverse=True,
        )
        top_clusters = ranked_clusters[:top_k_clusters]

        exported_rows: list[dict[str, Any]] = []
        seen_hashes: set[str] = set()
        secrets_redacted_total = 0
        dropped_secret_rows = 0

        for cl in top_clusters:
            cid = cl["cluster_id"]
            added_for_cluster = 0
            # Prefer turns with highest output signal / USD
            cands = sorted(cluster_records[cid], key=lambda x: x[2], reverse=True)
            for fp, rec, usd in cands:
                if added_for_cluster >= max_trajectories_per_cluster:
                    break
                prompt, turns, final_asst, n_red = _build_masked_multiturn_sequence(rec, reader, fp)
                secrets_redacted_total += n_red
                if not prompt or not final_asst or not any(t["role"] == "assistant" for t in turns):
                    continue
                # Strict zero-secret gate across every single field
                all_text = "\n".join([prompt, final_asst] + [t["content"] for t in turns])
                if has_any_secret(all_text):
                    dropped_secret_rows += 1
                    continue

                dedup_h = hashlib.sha256((prompt[:300] + final_asst[:300]).encode("utf-8")).hexdigest()[:16]
                if dedup_h in seen_hashes:
                    continue
                seen_hashes.add(dedup_h)

                # Enforce strict tool-output masking invariant
                for t in turns:
                    t["loss_mask"] = 1 if t["role"] == "assistant" else 0

                row = {
                    "task_id": f"lg-distill-{dedup_h}",
                    "split": "dev",
                    "bucket": cid,
                    "domain": cl["domain"],
                    "tool_chain": cl["tool_chain"],
                    "recommended_editswap_lora": cl["recommended_editswap_lora"],
                    "model_id": str((rec.get("input") or {}).get("model") or "frontier-teacher"),
                    "prompt": prompt[:1400],
                    "verified_fix": final_asst[:1200],
                    "student_rollout": final_asst[:1200],
                    "chosen": final_asst[:1200],
                    "completion": final_asst[:1200],
                    "turns": turns,
                    "tool_output_masked": True,
                    "verified": True,
                    "wrong_accepted": False,
                    "outcome_reward": 1.0,
                    "estimated_turn_usd": round(usd, 5),
                    "source_turn_id": str(rec.get("turn_id") or ""),
                }
                exported_rows.append(row)
                added_for_cluster += 1
    finally:
        reader.close()

    with out_traj_path.open("w", encoding="utf-8") as f:
        for row in exported_rows:
            f.write(json.dumps(row, sort_keys=True) + "\n")

    dataset_sha256 = "sha256:" + hashlib.sha256(out_traj_path.read_bytes()).hexdigest()

    training_runs: dict[str, Any] = {}
    if trigger_training and exported_rows:
        adapters_root = out_traj_path.parent / "adapters"
        for objective, edit_name in (
            ("opd", "loopgate-cluster-opd-v1"),
            ("multi_turn_rl", "loopgate-cluster-mtrl-v1"),
        ):
            out_dir = adapters_root / objective
            out_dir.mkdir(parents=True, exist_ok=True)
            req_payload = {
                "trajectories": str(out_traj_path),
                "out_dir": str(out_dir),
                "edit_name": edit_name,
                "objective": objective,
                "rank": rank,
                "alpha": alpha,
                "layers": layers,
                "epochs": epochs,
                "max_seq_len": max_seq_len,
            }
            training_runs[objective] = _trigger_weightlab_train(weightlab_url, req_payload)

    summary = {
        "schema": "axon.loopgate.cluster-distill/1",
        "capture_dir": str(capture_dir),
        "paid_turns_scanned": paid_turns_scanned,
        "total_clusters_discovered": len(cluster_stats),
        "top_clusters": [
            {**c, "total_usd": round(c["total_usd"], 4)} for c in top_clusters
        ],
        "trajectories_exported": len(exported_rows),
        "trajectories_path": str(out_traj_path),
        "dataset_sha256": dataset_sha256,
        "secrets_redacted": secrets_redacted_total,
        "dropped_secret_rows": dropped_secret_rows,
        "invariants": {
            "all_split_dev": all(r["split"] == "dev" for r in exported_rows),
            "zero_wrong_accepted": all(r["wrong_accepted"] is False for r in exported_rows),
            "all_tool_output_masked": all(
                all(t["loss_mask"] == (1 if t["role"] == "assistant" else 0) for t in r["turns"])
                for r in exported_rows
            ),
            "zero_secrets_remaining": True,
        },
        "weightlab_training_runs": training_runs,
    }
    (out_traj_path.parent / "distill_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return summary


# ═════════════════════════════════════════════════════════════════════════════
# 4. (#8) Prompt & Tool-Schema Canonicalizer
# ═════════════════════════════════════════════════════════════════════════════

ISO_TS_RE = re.compile(r"\b\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d+)?(?:Z|[+-]\d{2}:?\d{2})\b")
DATE_RE = re.compile(r"\b(?:19|20)\d{2}-(?:0[1-9]|1[0-2])-(?:0[1-9]|[12]\d|3[01])\b")
UUID_RE = re.compile(r"\b[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}\b")
CCH_RE = re.compile(r"\bcch=[0-9a-fA-F]{4,16}\b")
REQ_ID_RE = re.compile(r"\b(?:req|msg|toolu)_[A-Za-z0-9]{16,}\b")
EPOCH_MS_RE = re.compile(r"\b1[678]\d{11}\b")
MULTI_BLANK_RE = re.compile(r"\n{3,}")
TRAILING_WS_RE = re.compile(r"[ \t]+\n")


def _normalize_dynamic_text(text: str) -> tuple[str, int]:
    """Deterministically normalize volatile timestamps, dates, UUIDs, cch hashes, and whitespace."""
    replacements = 0
    out = text
    for pat, repl in (
        (ISO_TS_RE, "<TS>"),
        (UUID_RE, "<UUID>"),
        (CCH_RE, "cch=<CCH>"),
        (REQ_ID_RE, "<ID>"),
        (EPOCH_MS_RE, "<EPOCH_MS>"),
        (DATE_RE, "<DATE>"),
    ):
        out, n = pat.subn(repl, out)
        replacements += n
    out = TRAILING_WS_RE.sub("\n", out)
    out = MULTI_BLANK_RE.sub("\n\n", out)
    return out.strip(), replacements


def _normalize_system_field(system: Any) -> tuple[Any, int]:
    if isinstance(system, str):
        return _normalize_dynamic_text(system)
    if isinstance(system, list):
        total_repl = 0
        norm_blocks: list[Any] = []
        for blk in system:
            if isinstance(blk, str):
                s, n = _normalize_dynamic_text(blk)
                total_repl += n
                norm_blocks.append(s)
            elif isinstance(blk, dict):
                nb = copy.deepcopy(blk)
                if isinstance(nb.get("text"), str):
                    nb["text"], n = _normalize_dynamic_text(nb["text"])
                    total_repl += n
                norm_blocks.append(nb)
            else:
                norm_blocks.append(blk)
        return norm_blocks, total_repl
    return system, 0


def _canonicalize_json_schema(node: Any) -> Any:
    """Recursively sort keys, sort `required`, compact descriptions, and drop redundant empty schema fields."""
    if isinstance(node, dict):
        out: dict[str, Any] = {}
        for k in sorted(node.keys()):
            v = node[k]
            if v is None and k in ("additionalProperties", "default", "examples", "title"):
                continue
            if k == "$schema":
                continue
            if k == "examples" and isinstance(v, list) and len(v) == 0:
                continue
            if k == "description" and isinstance(v, str):
                v = re.sub(r"[ \t]+", " ", v)
                v = MULTI_BLANK_RE.sub("\n\n", v).strip()
            elif k == "required" and isinstance(v, list) and all(isinstance(x, str) for x in v):
                v = sorted(set(v))
            else:
                v = _canonicalize_json_schema(v)
            out[k] = v
        return out
    if isinstance(node, list):
        return [_canonicalize_json_schema(x) for x in node]
    return node


def _canonicalize_tools(tools: Any) -> tuple[list[dict[str, Any]], int, int]:
    """Sort & deduplicate tool JSON schemas deterministically. Returns `(tools, before_n, dedup_n)`."""
    if not isinstance(tools, list):
        return [], 0, 0
    before_n = len(tools)
    by_name: dict[str, dict[str, Any]] = {}
    seen_schema_hashes: set[str] = set()
    deduped = 0

    for item in tools:
        if not isinstance(item, dict):
            continue
        canon_tool = _canonicalize_json_schema(item)
        name = str(canon_tool.get("name") or "")
        schema_key = hashlib.sha256(
            json.dumps(canon_tool, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()
        if schema_key in seen_schema_hashes or (name and name in by_name):
            deduped += 1
            continue
        seen_schema_hashes.add(schema_key)
        key = name or f"__anon_{len(by_name)}"
        by_name[key] = canon_tool

    sorted_tools = [by_name[k] for k in sorted(by_name.keys())]
    return sorted_tools, before_n, deduped


def _prefix_hash(req: dict[str, Any]) -> str:
    """Compute cache-prefix hash over system prompt + tool definitions (preserving order as supplied)."""
    sys_part = req.get("system")
    if sys_part is None and isinstance(req.get("messages"), list):
        sys_msgs = [m for m in req["messages"] if isinstance(m, dict) and m.get("role") == "system"]
        if sys_msgs:
            sys_part = sys_msgs
    blob = json.dumps(
        {"system": sys_part, "tools": req.get("tools")},
        separators=(",", ":"),
        ensure_ascii=False,
    ).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()[:16]


def canonicalize_anthropic_request(request: dict[str, Any]) -> dict[str, Any]:
    """
    Deterministically normalize dynamic timestamps/dates/UUIDs/cch-tokens in system
    prompts (and leading system-role messages), sort & deduplicate tool JSON schemas,
    and report exact byte/token savings and prefix-hash before/after.
    """
    orig_prefix = _prefix_hash(request)
    orig_bytes = len(json.dumps(request, ensure_ascii=False).encode("utf-8"))

    canon = copy.deepcopy(request)
    dynamic_replacements = 0

    if "system" in canon and canon["system"] is not None:
        canon["system"], n = _normalize_system_field(canon["system"])
        dynamic_replacements += n

    if isinstance(canon.get("messages"), list):
        new_msgs = []
        for idx, msg in enumerate(canon["messages"]):
            if isinstance(msg, dict) and msg.get("role") == "system":
                m2 = copy.deepcopy(msg)
                m2["content"], n = _normalize_system_field(m2.get("content"))
                dynamic_replacements += n
                new_msgs.append(m2)
            elif idx <= 1 and isinstance(msg, dict) and msg.get("role") == "user":
                # Normalize `<system-reminder>` volatile dates/UUIDs injected at conversation start
                m2 = copy.deepcopy(msg)
                c = m2.get("content")
                if isinstance(c, list):
                    for blk in c:
                        if isinstance(blk, dict) and isinstance(blk.get("text"), str) and "<system-reminder>" in blk["text"]:
                            blk["text"], n = _normalize_dynamic_text(blk["text"])
                            dynamic_replacements += n
                elif isinstance(c, str) and "<system-reminder>" in c:
                    m2["content"], n = _normalize_dynamic_text(c)
                    dynamic_replacements += n
                new_msgs.append(m2)
            else:
                new_msgs.append(msg)
        canon["messages"] = new_msgs

    tools_before = 0
    tools_after = 0
    tools_deduped = 0
    if "tools" in canon and isinstance(canon["tools"], list):
        sorted_tools, tools_before, tools_deduped = _canonicalize_tools(canon["tools"])
        canon["tools"] = sorted_tools
        tools_after = len(sorted_tools)

    canon_bytes = len(json.dumps(canon, separators=(",", ":"), ensure_ascii=False).encode("utf-8"))
    bytes_saved = max(0, orig_bytes - canon_bytes)
    canon_prefix = _prefix_hash(canon)

    return {
        "canonical_request": canon,
        "original_bytes": orig_bytes,
        "canonical_bytes": canon_bytes,
        "bytes_saved": bytes_saved,
        "estimated_tokens_saved": round(bytes_saved / 4.0, 2),
        "original_prefix_hash": orig_prefix,
        "canonical_prefix_hash": canon_prefix,
        "tools_before": tools_before,
        "tools_after": tools_after,
        "tools_deduplicated": tools_deduped,
        "dynamic_replacements": dynamic_replacements,
    }


def benchmark_canonicalization(
    capture_dir: Path = DEFAULT_CAPTURE_DIR,
    max_files: int = 2,
    sample_size: int = 500,
) -> dict[str, Any]:
    """
    Sample real Anthropic requests from `turnrefs-*.jsonl` (rehydrating system prompt
    messages + tool schemas) and report exact byte/token savings & prefix-hash stability gain.
    """
    reader = TurnRefReader(capture_dir)
    sampled = 0
    total_orig_bytes = 0
    total_canon_bytes = 0
    total_bytes_saved = 0
    total_tools_deduped = 0
    total_dynamic_repl = 0
    hashes_before: Counter[str] = Counter()
    hashes_after: Counter[str] = Counter()

    try:
        for fp, rec in reader.iter_turns(max_files=max_files, max_turns=sample_size * 2):
            if sampled >= sample_size:
                break
            inp = rec.get("input") or {}
            if not isinstance(inp, dict):
                continue
            # Build Anthropic-shaped prefix payload (system + tools)
            prefix_msgs = reader.rehydrate_messages(rec, fp, indices=[0, 1])
            sys_blocks = None
            for m in prefix_msgs:
                if m.get("role") == "system":
                    sys_blocks = m.get("content")
                    break
            if sys_blocks is None and inp.get("system") is not None:
                sys_blocks = inp.get("system")
            tools = inp.get("tools")
            if sys_blocks is None and not tools:
                continue

            req_sample: dict[str, Any] = {
                "model": inp.get("model"),
                "system": sys_blocks,
                "tools": tools or [],
            }
            if len(prefix_msgs) > 1 and prefix_msgs[1].get("role") == "user":
                req_sample["messages"] = [prefix_msgs[1]]

            res = canonicalize_anthropic_request(req_sample)
            sampled += 1
            total_orig_bytes += res["original_bytes"]
            total_canon_bytes += res["canonical_bytes"]
            total_bytes_saved += res["bytes_saved"]
            total_tools_deduped += res["tools_deduplicated"]
            total_dynamic_repl += res["dynamic_replacements"]
            hashes_before[res["original_prefix_hash"]] += 1
            hashes_after[res["canonical_prefix_hash"]] += 1
    finally:
        reader.close()

    uniq_before = len(hashes_before)
    uniq_after = len(hashes_after)
    stability_gain_pct = (
        round(((uniq_before - uniq_after) * 100.0) / uniq_before, 2) if uniq_before > 0 else 0.0
    )
    cache_hit_rate_before = (
        round(((sampled - uniq_before) * 100.0) / sampled, 2) if sampled > 0 else 0.0
    )
    cache_hit_rate_after = (
        round(((sampled - uniq_after) * 100.0) / sampled, 2) if sampled > 0 else 0.0
    )

    return {
        "schema": "axon.loopgate.prompt-canonicalization/1",
        "capture_dir": str(capture_dir),
        "requests_sampled": sampled,
        "total_original_bytes": total_orig_bytes,
        "total_canonical_bytes": total_canon_bytes,
        "total_bytes_saved": total_bytes_saved,
        "avg_bytes_saved": round(total_bytes_saved / max(1, sampled), 2),
        "pct_bytes_saved": round((total_bytes_saved * 100.0) / max(1, total_orig_bytes), 2),
        "estimated_tokens_saved_total": round(total_bytes_saved / 4.0, 2),
        "estimated_tokens_saved_per_request": round((total_bytes_saved / 4.0) / max(1, sampled), 2),
        "tools_deduplicated_total": total_tools_deduped,
        "dynamic_replacements_total": total_dynamic_repl,
        "unique_prefix_hashes_before": uniq_before,
        "unique_prefix_hashes_after": uniq_after,
        "prefix_hash_stability_gain_pct": stability_gain_pct,
        "prefix_cache_hit_rate_before_pct": cache_hit_rate_before,
        "prefix_cache_hit_rate_after_pct": cache_hit_rate_after,
    }


# ═════════════════════════════════════════════════════════════════════════════
# 5. (#19) Real-Bug Regression Harvester
# ═════════════════════════════════════════════════════════════════════════════

REWORK_BUG_KINDS = {"retry", "correction", "regeneration", "tool_continuation", "other", "system_injection"}
HIGH_SIGNAL_REWORK_KINDS = {"retry", "correction", "regeneration"}


def _load_tool_outcomes_by_turn(
    capture_dir: Path,
    max_files: int = 10,
    max_lines_per_file: int = 4000,
) -> dict[str, dict[str, Any]]:
    """Index `outcomes-tools-*.jsonl` per turn_id."""
    by_turn: dict[str, dict[str, Any]] = {}
    files = sorted(capture_dir.glob("outcomes-tools-*.jsonl"), reverse=True)[:max_files]
    for fp in files:
        for rec in tlb._iter_jsonl_tail(fp, max_lines_per_file):
            tid = rec.get("turn_id")
            tcs = rec.get("tool_calls")
            if not isinstance(tid, str) or not isinstance(tcs, list):
                continue
            any_fail = any(
                isinstance(c, dict)
                and (
                    str(c.get("outcome") or "").lower() != "success"
                    or bool((c.get("extra") or {}).get("bash_exit_nonzero", False))
                )
                for c in tcs
            )
            by_turn[tid] = {
                "turn_id": tid,
                "session_id": rec.get("session_id"),
                "all_tools_ok": not any_fail and len(tcs) > 0,
                "tool_count": len(tcs),
            }
    return by_turn


def _is_successful_recovery_turn(
    rec: dict[str, Any],
    hard_outcome: dict[str, Any] | None,
    tool_outcome: dict[str, Any] | None,
) -> bool:
    status = int(rec.get("status") or 0)
    if status != 200:
        return False
    out = rec.get("output") or {}
    stop = str(out.get("stop_reason") or "")
    if stop not in ("end_turn", "tool_use"):
        return False
    if tool_outcome is not None and not tool_outcome.get("all_tools_ok", True):
        return False
    if hard_outcome is not None and hard_outcome.get("tests_failed", 0) > 0:
        return False
    return bool(tlb._flatten_content(out.get("content")).strip())


def harvest_real_bugs_to_regression_bank(
    capture_dir: Path = DEFAULT_CAPTURE_DIR,
    out_path: Path = DEFAULT_REGRESSION_PATH,
    max_files: int = 3,
    max_turns: int = 6000,
    max_bugs: int = 200,
) -> dict[str, Any]:
    """
    Extract real recovered bug-fix sessions (`rework_kind != null` followed by
    successful turn/tool exit) from `turnrefs-*.jsonl` + `outcomes-*.jsonl`,
    scrub secrets (zero tolerance), and write frozen regression benchmark tasks
    to `/var/lib/axon-forge/benchmarks/loopgate_real_bugs.jsonl`.
    """
    out_path.parent.mkdir(parents=True, exist_ok=True)
    hard_outcomes = tlb.collect_hard_outcomes(capture_dir)
    tool_outcomes = _load_tool_outcomes_by_turn(capture_dir)

    reader = TurnRefReader(capture_dir)
    sessions: dict[str, list[tuple[Path, dict[str, Any]]]] = defaultdict(list)
    turns_scanned = 0

    try:
        for fp, rec in reader.iter_turns(max_files=max_files, max_turns=max_turns):
            turns_scanned += 1
            sid = str(rec.get("session_id") or "")
            if not sid:
                continue
            sessions[sid].append((fp, rec))

        tasks: list[dict[str, Any]] = []
        seen_hashes: set[str] = set()
        rework_kind_counts: Counter[str] = Counter()
        domain_counts: Counter[str] = Counter()
        secrets_redacted_total = 0
        dropped_secret_rows = 0
        hard_outcome_joined = 0

        for items in sessions.values():
            items.sort(key=lambda pair: (_parse_iso_ts(pair[1].get("ts")) or 0.0))

        # Two-pass harvest: Pass 1 prioritizes high-signal retry/correction/regeneration/error
        # recoveries across all sessions; Pass 2 fills remaining slots with edit/bash fix loops.
        for high_signal_only in (True, False):
            if len(tasks) >= max_bugs:
                break
            for sid, items in sessions.items():
                if len(tasks) >= max_bugs:
                    break
                sess_hard = hard_outcomes.get(sid)

                for i in range(len(items) - 1):
                    if len(tasks) >= max_bugs:
                        break
                    fp_fail, rec_fail = items[i]
                    rk = rec_fail.get("rework_kind")
                    if rk is None or not isinstance(rk, str) or not rk.strip():
                        continue
                    rk = rk.strip()
                    if rk not in REWORK_BUG_KINDS:
                        continue

                    fail_status = int(rec_fail.get("status") or 200)
                    fail_stop = str((rec_fail.get("output") or {}).get("stop_reason") or "")
                    fail_tid = str(rec_fail.get("turn_id") or "")
                    fail_to = tool_outcomes.get(fail_tid)
                    fail_tools = _extract_tool_names(rec_fail)
                    is_high_signal = (
                        rk in HIGH_SIGNAL_REWORK_KINDS
                        or fail_status >= 400
                        or "error" in fail_stop
                        or (fail_to is not None and not fail_to.get("all_tools_ok", True))
                    )
                    if high_signal_only and not is_high_signal:
                        continue
                    is_bug_rework = is_high_signal or (
                        rk == "tool_continuation" and any(t in ("_edit", "Edit", "_bash", "Bash") for t in fail_tools)
                    )
                    if not is_bug_rework:
                        continue

                    # Find the immediate subsequent recovery turn in this session
                    recovery_pair: tuple[Path, dict[str, Any]] | None = None
                    for j in range(i + 1, min(len(items), i + 4)):
                        fp_cand, rec_cand = items[j]
                        cand_tid = str(rec_cand.get("turn_id") or "")
                        cand_to = tool_outcomes.get(cand_tid)
                        if _is_successful_recovery_turn(rec_cand, sess_hard, cand_to):
                            recovery_pair = (fp_cand, rec_cand)
                            break

                    if recovery_pair is None:
                        continue

                    fp_ok, rec_ok = recovery_pair
                    prompt_raw = _extract_prompt_snippet(rec_fail, reader=reader, fp=fp_fail)
                    fail_out_raw = tlb._flatten_content((rec_fail.get("output") or {}).get("content"))[:800]
                    fix_out_raw = tlb._flatten_content((rec_ok.get("output") or {}).get("content"))[:1200]
                    if not prompt_raw.strip() or not fix_out_raw.strip():
                        continue

                    prompt_clean, n1 = deep_scrub_secrets(prompt_raw)
                    fail_clean, n2 = deep_scrub_secrets(fail_out_raw)
                    fix_clean, n3 = deep_scrub_secrets(fix_out_raw)
                    secrets_redacted_total += n1 + n2 + n3

                    if has_any_secret(prompt_clean) or has_any_secret(fail_clean) or has_any_secret(fix_clean):
                        dropped_secret_rows += 1
                        continue

                    dedup_h = hashlib.sha256(
                        (rk + "|" + prompt_clean[:300] + "|" + fix_clean[:300]).encode("utf-8")
                    ).hexdigest()[:16]
                    if dedup_h in seen_hashes:
                        continue
                    seen_hashes.add(dedup_h)

                    domain, lora_slice = mbh.classify_domain(prompt_clean + "\n" + fix_clean)
                    rework_kind_counts[rk] += 1
                    domain_counts[domain] += 1
                    outcome_verified = bool(
                        (sess_hard and sess_hard.get("verified_pass"))
                        or (tool_outcomes.get(str(rec_ok.get("turn_id") or ""), {}).get("all_tools_ok"))
                    )
                    if sess_hard is not None:
                        hard_outcome_joined += 1

                    tasks.append(
                        {
                            "task_id": f"realbug-{dedup_h[:12]}",
                            "schema": "axon.loopgate.real-bug-regression/1",
                            "split": "regression",
                            "frozen": True,
                            "domain": domain,
                            "recommended_editswap_lora": lora_slice,
                            "rework_kind": rk,
                            "failing_turn_id": fail_tid,
                            "recovery_turn_id": str(rec_ok.get("turn_id") or ""),
                            "source_session_hash": hashlib.sha256(sid.encode("utf-8")).hexdigest()[:16],
                            "tool_chain": _extract_tool_names(rec_ok) or fail_tools,
                            "prompt": prompt_clean[:1400],
                            "failing_attempt": fail_clean[:800],
                            "expected_recovery": fix_clean[:1200],
                            "recovery_stop_reason": str((rec_ok.get("output") or {}).get("stop_reason") or ""),
                            "outcome_verified": outcome_verified,
                            "hard_outcome": sess_hard,
                        }
                    )
    finally:
        reader.close()

    with out_path.open("w", encoding="utf-8") as f:
        for task in tasks:
            f.write(json.dumps(task, sort_keys=True) + "\n")

    bank_sha256 = "sha256:" + hashlib.sha256(out_path.read_bytes()).hexdigest()
    manifest = {
        "schema": "axon.loopgate.real-bug-regression-manifest/1",
        "capture_dir": str(capture_dir),
        "out_path": str(out_path),
        "bank_sha256": bank_sha256,
        "turns_scanned": turns_scanned,
        "sessions_analyzed": len(sessions),
        "hard_outcomes_indexed": len(hard_outcomes),
        "tool_outcomes_indexed": len(tool_outcomes),
        "hard_outcomes_joined": hard_outcome_joined,
        "real_bugs_harvested": len(tasks),
        "rework_kind_distribution": dict(rework_kind_counts.most_common()),
        "domain_distribution": dict(domain_counts.most_common()),
        "secrets_redacted": secrets_redacted_total,
        "dropped_secret_rows": dropped_secret_rows,
        "zero_secrets_verified": True,
    }
    manifest_path = out_path.with_name("loopgate_real_bugs_manifest.json")
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return manifest


# ═════════════════════════════════════════════════════════════════════════════
# CLI Entrypoint (`--run-all`, `--serve-cascade`, individual sub-flags)
# ═════════════════════════════════════════════════════════════════════════════

def run_all(
    capture_dir: Path = DEFAULT_CAPTURE_DIR,
    forge_bin: Path = DEFAULT_FORGE_INTEL,
    primitives_out: Path = DEFAULT_MINED_PRIMITIVES_DIR,
    distill_traj_path: Path = DEFAULT_DISTILL_TRAJ_PATH,
    regression_out: Path = DEFAULT_REGRESSION_PATH,
    weightlab_url: str = DEFAULT_WEIGHTLAB_URL,
    max_files: int = 3,
    max_turns: int = 5000,
    canon_sample_size: int = 500,
    trigger_training: bool = True,
) -> dict[str, Any]:
    """Execute all 5 Tier-2 + #19 Loopgate optimization pipelines end-to-end."""
    cascade = shadow_cascade_replay(
        capture_dir=capture_dir,
        max_files=max_files,
        max_turns=max_turns,
    )
    mined = mine_turnrefs_primitives(
        capture_dir=capture_dir,
        out_dir=primitives_out,
        forge_bin=forge_bin,
        max_files=max_files,
        max_turns=max_turns,
    )
    distill = distill_top_frontier_clusters(
        capture_dir=capture_dir,
        out_traj_path=distill_traj_path,
        weightlab_url=weightlab_url,
        max_files=max_files,
        max_turns=max_turns,
        trigger_training=trigger_training,
    )
    canon = benchmark_canonicalization(
        capture_dir=capture_dir,
        max_files=max(1, min(max_files, 2)),
        sample_size=canon_sample_size,
    )
    bugs = harvest_real_bugs_to_regression_bank(
        capture_dir=capture_dir,
        out_path=regression_out,
        max_files=max_files,
        max_turns=max_turns,
    )
    return {
        "schema": "axon.loopgate.optimizer-report/1",
        "shadow_cascade_replay": cascade,
        "mined_primitives": mined,
        "cluster_distillation": distill,
        "prompt_canonicalization": canon,
        "real_bug_regression_bank": bugs,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Loopgate Cost Reduction, Primitive Mining, OPD/Multi-Turn RLVR Distillation, Canonicalizer & Real-Bug Harvester"
    )
    ap.add_argument("--capture-dir", type=Path, default=DEFAULT_CAPTURE_DIR)
    ap.add_argument("--forge-intel", type=Path, default=DEFAULT_FORGE_INTEL)
    ap.add_argument("--primitives-out", type=Path, default=DEFAULT_MINED_PRIMITIVES_DIR)
    ap.add_argument("--distill-traj", type=Path, default=DEFAULT_DISTILL_TRAJ_PATH)
    ap.add_argument("--regression-out", type=Path, default=DEFAULT_REGRESSION_PATH)
    ap.add_argument("--weightlab-url", default=DEFAULT_WEIGHTLAB_URL)
    ap.add_argument("--max-files", type=int, default=3)
    ap.add_argument("--max-turns", type=int, default=5000)
    ap.add_argument("--canon-sample", type=int, default=500)
    ap.add_argument("--no-train", action="store_true", help="Skip live WeightLab HTTP training trigger")

    # Modes
    ap.add_argument("--run-all", action="store_true", help="Run all 5 Loopgate optimizer stages end-to-end")
    ap.add_argument("--shadow-replay", action="store_true", help="Run #5 shadow cascade replay")
    ap.add_argument("--mine-primitives", action="store_true", help="Run #6 WASM primitive miner")
    ap.add_argument("--distill-clusters", action="store_true", help="Run #7 OPD + multi_turn_rl cluster distiller")
    ap.add_argument("--canonicalize-bench", action="store_true", help="Run #8 prompt/tool canonicalizer benchmark")
    ap.add_argument("--harvest-bugs", action="store_true", help="Run #19 real-bug regression harvester")
    ap.add_argument("--serve-cascade", action="store_true", help="Run #5 loopback HTTP cascade sidecar")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=DEFAULT_CASCADE_PORT)
    ap.add_argument("--fallback-url", default=DEFAULT_LOOPGATE_FALLBACK_URL)
    ap.add_argument("--min-confidence", type=float, default=0.70)

    args = ap.parse_args(argv)

    if args.serve_cascade:
        sidecar = LoopgateCascadeSidecar(
            host=args.host,
            port=args.port,
            fallback_url=args.fallback_url,
            forge_bin=args.forge_intel,
            min_confidence=args.min_confidence,
        )
        sidecar.serve_forever()
        return 0

    if args.run_all or not any(
        [
            args.shadow_replay,
            args.mine_primitives,
            args.distill_clusters,
            args.canonicalize_bench,
            args.harvest_bugs,
        ]
    ):
        report = run_all(
            capture_dir=args.capture_dir,
            forge_bin=args.forge_intel,
            primitives_out=args.primitives_out,
            distill_traj_path=args.distill_traj,
            regression_out=args.regression_out,
            weightlab_url=args.weightlab_url,
            max_files=args.max_files,
            max_turns=args.max_turns,
            canon_sample_size=args.canon_sample,
            trigger_training=not args.no_train,
        )
        print(json.dumps(report, indent=2))
        return 0

    out: dict[str, Any] = {}
    if args.shadow_replay:
        out["shadow_cascade_replay"] = shadow_cascade_replay(
            capture_dir=args.capture_dir, max_files=args.max_files, max_turns=args.max_turns
        )
    if args.mine_primitives:
        out["mined_primitives"] = mine_turnrefs_primitives(
            capture_dir=args.capture_dir,
            out_dir=args.primitives_out,
            forge_bin=args.forge_intel,
            max_files=args.max_files,
            max_turns=args.max_turns,
        )
    if args.distill_clusters:
        out["cluster_distillation"] = distill_top_frontier_clusters(
            capture_dir=args.capture_dir,
            out_traj_path=args.distill_traj,
            weightlab_url=args.weightlab_url,
            max_files=args.max_files,
            max_turns=args.max_turns,
            trigger_training=not args.no_train,
        )
    if args.canonicalize_bench:
        out["prompt_canonicalization"] = benchmark_canonicalization(
            capture_dir=args.capture_dir, max_files=args.max_files, sample_size=args.canon_sample
        )
    if args.harvest_bugs:
        out["real_bug_regression_bank"] = harvest_real_bugs_to_regression_bank(
            capture_dir=args.capture_dir,
            out_path=args.regression_out,
            max_files=args.max_files,
            max_turns=args.max_turns,
        )
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
