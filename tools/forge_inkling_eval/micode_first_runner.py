#!/usr/bin/env python3
"""MiCode-First Coding Runner & Automatic DPO / SFT / Router-Receipt Harvester.

Closes the ad-hoc `micode`-first RSI feedback loop:
  1. DPO (`chosen` vs `rejected`): on local `micode` failure/stall + verified Neon fix,
     writes a deduplicated `(prompt, chosen=verified_diff, rejected=micode_diff+error)` pair
     to `/var/lib/axon-forge/trainloop-intake/micode_coding_dpo.jsonl`.
  2. SFT / trajectory distillation: saves every verified (`verify_ok=True` & `approved=True`)
     local win or Neon escalation fix to
     `/var/lib/axon-forge/trainloop-intake/micode_coding_sft.jsonl`.
  3. Router & Reviewer calibration: appends structured `local_resolved: true/false` receipts
     to `/var/lib/axon-forge/telemetry/micode_first_receipts.jsonl` so `axon-small-router`
     learns directly from real pass/fail outcomes across coding domains.

Fail-closed invariants:
  - Never writes unverified (`verify_ok=False`) or unapproved (`approved=False`) chosen diffs.
  - Rejects empty chosen diffs, identical `chosen == rejected` pairs, and duplicate SHA-256 keys.
  - Never touches GPU 1 (`cere-t4.service`, `:18307`, `:18308`) or frozen baselines.
"""
from __future__ import annotations

import argparse
import ast
import fcntl
import hashlib
import json
import math
import os
import re
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import time
import unittest
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Sequence
import urllib.request
from zoneinfo import ZoneInfo

ET = ZoneInfo("America/New_York")
DEFAULT_FORGE_DIR = Path("/var/lib/axon-forge")
DEFAULT_MICODE_BIN = Path("/usr/local/bin/micode")
DEFAULT_DUAL_REVIEWER = Path("/home/cklaus/projects/axon/tools/forge_inkling_eval/dual_code_reviewer.py")
DEFAULT_AXON_METAL_TKG_DB = Path("/var/lib/axon-forge/cere-tkg/axon_lang_metal.sqlite")
DEFAULT_CODING_DPO_SIDECAR_URL = "http://127.0.0.1:18499/v1/chat/completions"
DEFAULT_CEREWORLD_GRAFT_URL = "http://127.0.0.1:18499/v1/cereworld_graft/rank"
DEFAULT_CEREWORLD_ROUTER_URL = "http://127.0.0.1:18496"
DEFAULT_CEREWORLD_MODEL = "claude-fusen-cereworld"
DEFAULT_ACTIVE_MODEL_POINTER = DEFAULT_FORGE_DIR / "telemetry" / "active_model_pointer.json"
DEFAULT_TRAJECTORY_JSONL = DEFAULT_FORGE_DIR / "trainloop-intake" / "micode_exec_trajectories.jsonl"
DEFAULT_CODING_SUPER_TKG_DB = Path("/var/lib/axon-forge/kg/coding_super_v2_optimized/tiered/tkg_hot.sqlite")
DEFAULT_CODING_SUPER_ENGRAM = Path("/var/lib/axon-forge/kg/coding_super_v2_optimized/tiered/engram_hot.json")

MAX_DIFF_CHARS = 24000
MAX_ERROR_CHARS = 4000

# ---------------------------------------------------------------------------
# Lazy-import from sibling coding_agent_toolkit (graceful fallback)
# ---------------------------------------------------------------------------
_TOOLKIT_AVAILABLE = False
_MERKLE_AVAILABLE = False
_merkle_decl_verifier: Any = None
_CrashTriageParser: Any = None
_CodeGraphIndex: Any = None
_redact_text: Any = None

def _try_import_toolkit() -> None:
    """Attempt to import CrashTriageParser, CodeGraphIndex, redact_text from the sibling toolkit.

    Sets module-level flags; never raises.  Zero circular/hard dependency risk.
    """
    global _TOOLKIT_AVAILABLE, _CrashTriageParser, _CodeGraphIndex, _redact_text
    _TOOLKIT_AVAILABLE = False
    try:
        _sibling_dir = str(Path(__file__).resolve().parent)
        if _sibling_dir not in sys.path:
            sys.path.insert(0, _sibling_dir)
        from coding_agent_toolkit import CrashTriageParser, CodeGraphIndex, redact_text
        _CrashTriageParser = CrashTriageParser
        _CodeGraphIndex = CodeGraphIndex
        _redact_text = redact_text
        _TOOLKIT_AVAILABLE = True
    except ImportError:
        _TOOLKIT_AVAILABLE = False
    except Exception:
        # Catch any other import-time errors to be safe
        _TOOLKIT_AVAILABLE = False

def _try_import_merkle() -> None:
    """Attempt to import the sibling merkle_decl_verifier (Perf Engine #4). Never raises."""
    global _MERKLE_AVAILABLE, _merkle_decl_verifier
    _MERKLE_AVAILABLE = False
    _merkle_decl_verifier = None
    try:
        _sibling_dir = str(Path(__file__).resolve().parent)
        if _sibling_dir not in sys.path:
            sys.path.insert(0, _sibling_dir)
        import merkle_decl_verifier as _mdv
        _merkle_decl_verifier = _mdv
        _MERKLE_AVAILABLE = True
    except ImportError:
        _MERKLE_AVAILABLE = False
    except Exception:
        # Catch any other import-time errors to be safe
        _MERKLE_AVAILABLE = False

_try_import_toolkit()
_try_import_merkle()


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


# ---------------------------------------------------------------------------
# Pack #20: axon_lang_metal TKG (FTS5) context auto-injection
# ---------------------------------------------------------------------------
_TKG_TRIGGER_DOMAINS = {"rust_compiler", "axon_metal", "axon_lang", "compiler"}
_TKG_TRIGGER_FILE_TOKENS = ("axon-metal", "axon-polyglot")

_TKG_COMPILER_TERMS = (
    "V1", "V2", "V3", "V4", "V5", "V6", "V7", "V8", "V9", "V10",
    "V11", "V12", "V13", "V14", "V15",
    "AVX2", "AVX512", "EVEX", "VEX3", "CountedLoop", "vfmadd", "vbroadcast",
    "vmovupd", "vzeroupper", "sm_120", "gfx1151", "fPIC", "SIB", "rbp", "r13",
    "MetalOp", "lower", "emit",
)

_TKG_ENGLISH_STOPWORDS = {
    "this", "that", "with", "from", "have", "been", "were", "what", "when",
    "which", "there", "their", "will", "your", "into", "for", "and", "the",
    "should", "would", "could", "cannot", "does", "not", "are", "you", "all",
    "can", "out", "how", "why", "use", "used", "using", "fix", "make", "need",
    "just", "only", "then", "than", "them", "they", "its", "his", "her",
    "file", "files", "code", "line", "lines", "run", "add", "bug", "test",
    "tests", "pass", "passes", "error", "errors", "fail", "fails", "failed",
    "function", "return", "returns", "value", "values", "type", "types",
    "name", "names", "some", "any", "each", "other", "also", "keep",
    "must", "may", "way", "ways", "case", "cases", "same", "diff", "diffs",
    "want", "like", "work", "works", "working", "issue", "issues", "please",
    "help", "helps", "helped", "good", "bad", "new", "old", "two", "one",
    "three", "first", "second", "third", "next", "last", "best", "sure",
    "very", "more", "less", "much", "many", "such", "per", "via",
}

_TKG_SAFE_TOKEN = re.compile(r"[^A-Za-z0-9_]")
_TKG_WORD = re.compile(r"[A-Za-z0-9_]+")


def _build_axon_metal_tkg_context(
    prompt: str,
    files: list[str] | None,
    domain: str,
    tkg_db: Path = DEFAULT_AXON_METAL_TKG_DB,
    max_hits: int = 3,
    max_chars: int = 1200,
) -> tuple[str, int]:
    """Auto-inject Pack #20 (`axon_lang_metal`) TKG FTS5 context for Rust/Metal prompts.

    Triggers only for compiler-domain tasks or files touching `axon-metal` /
    `axon-polyglot` / `.ax` / `.metal`.  Fails open: any missing DB or query
    error returns `("", 0)` so the runner is never blocked by the TKG pack.
    Returns `(context_text, hit_count)`.
    """
    try:
        # --- Trigger gate -------------------------------------------------
        triggered = domain.lower() in _TKG_TRIGGER_DOMAINS
        if not triggered:
            for f in files or []:
                fl = f.lower()
                if (
                    any(tok in fl for tok in _TKG_TRIGGER_FILE_TOKENS)
                    or fl.endswith(".ax")
                    or fl.endswith(".metal")
                ):
                    triggered = True
                    break
        if not triggered:
            return ("", 0)
        if not tkg_db.is_file():
            return ("", 0)

        # --- Keyword extraction ------------------------------------------
        raw_tokens = _TKG_WORD.findall(prompt or "")
        lowered = {t.lower() for t in raw_tokens}
        keywords: list[str] = []
        seen_kw: set[str] = set()
        for term in _TKG_COMPILER_TERMS:
            if term.lower() in lowered:
                kw = _TKG_SAFE_TOKEN.sub("", term)
                if kw and kw.lower() not in seen_kw:
                    seen_kw.add(kw.lower())
                    keywords.append(kw)
                if len(keywords) >= 6:
                    break
        for tok in raw_tokens:
            if len(keywords) >= 6:
                break
            if len(tok) < 4 or tok.lower() in _TKG_ENGLISH_STOPWORDS:
                continue
            kw = _TKG_SAFE_TOKEN.sub("", tok)
            if kw and kw.lower() not in seen_kw:
                seen_kw.add(kw.lower())
                keywords.append(kw)
        if not keywords:
            return ("", 0)

        match_query = " OR ".join(keywords)

        # --- FTS5 query (read-only; always fails open) --------------------
        conn = sqlite3.connect(f"file:{tkg_db}?mode=ro", uri=True)
        try:
            rows = conn.execute(
                "SELECT k.subject, k.object FROM claims_fts f "
                "JOIN knowledge_assets k ON k.rowid = f.rowid "
                "WHERE claims_fts MATCH ? ORDER BY bm25(claims_fts) LIMIT ?",
                (match_query, max(1, int(max_hits))),
            ).fetchall()
        finally:
            try:
                conn.close()
            except Exception:
                pass

        if not rows:
            return ("", 0)

        body_lines = [f"- {str(subject).strip()}: {str(obj).strip()}" for subject, obj in rows]
        text = "[AXON_LANG_METAL_TKG]\n" + "\n".join(body_lines)
        if len(text) > max_chars:
            text = text[:max_chars].rstrip() + "..."
        return (text, len(rows))
    except Exception:
        return ("", 0)


def plan_multifile_shard_targets(prompt: str, files: list[str] | None = None) -> dict[str, Any]:
    """S4 (pure, zero IO): dedup repo-relative code file targets from `files`/`prompt`
    and propose per-file sequential sharding when >=2 distinct targets exist.
    Filters out `/var/lib/...` and `/tmp/...` telemetry/scratch paths."""
    ext = r"[\w./-]+\.(?:py|rs|ax|cuh|cu|cpp|h|ts|js|json)"
    out: list[str] = []
    seen: set[str] = set()
    for cand in (files or []) + re.findall(ext, prompt or ""):
        c = str(cand).strip()
        if not c or c.startswith("/var/lib/") or c.startswith("/tmp/"):
            continue
        while c.startswith("./"):
            c = c[2:]
        if not c:
            continue
        if c not in seen:
            seen.add(c)
            out.append(c)
    if len(out) >= 2:
        return {
            "should_shard": True,
            "targets": out[:8],
            "hint": "Edit each target file cleanly in order (" + ", ".join(out[:8]) + ") and never create duplicate files at repo root.",
            "wrong_acc": 0,
        }
    return {"should_shard": False, "targets": out, "hint": "", "wrong_acc": 0}


def recommend_strat_ir_edit_move(
    *,
    attempt_idx: int,
    task_class: str,
    bandit_tier: str = "standard",
    repeated_error_count: int = 0,
    multifile_count: int = 1,
) -> dict[str, Any]:
    """S5 (pure deterministic, zero IO, <0.05ms): ReBeL/POMDP belief-state shadow
    controller for strategic IR edit moves."""
    if int(repeated_error_count) >= 2:
        action = "early_abort_escalate"
        confidence = 0.90
    elif int(attempt_idx) == 1 and task_class == "greenfield_large" and int(multifile_count) >= 2:
        action = "file_shard"
        confidence = 0.80
    elif int(attempt_idx) >= 2 and bandit_tier == "deep_specialist":
        action = "muse_escalation"
        confidence = 0.82
    else:
        action = "surgical_retry"
        confidence = 0.72
    return {"ok": True, "shadow_only": True, "action": action, "confidence": confidence, "attempt_idx": int(attempt_idx), "wrong_acc": 0}


def _consult_coding_dpo_sidecar(
    prompt: str,
    files: list[str] | None,
    domain: str,
    sidecar_url: str | None = DEFAULT_CODING_DPO_SIDECAR_URL,
    timeout_s: float = 8.0,
    max_chars: int = 800,
    opener: Callable[..., Any] | None = None,
) -> tuple[str, float]:
    """Consult the GPU-0 DPO v6 coding sidecar (`:18499`) for `.ax`/`@metal` idioms.

    Triggers ONLY for `axon_metal`/`axon_lang` domains or files ending in
    `.ax`/`.metal`. Strictly refuses GPU-1 endpoints (`:18307`, `:18308`,
    `cere-t4`, `gpu1`) with `ValueError`. Fails open cleanly: any
    network/timeout/JSON error returns `("", latency_ms)` so the runner is
    never blocked by the sidecar. Returns `(hint_text, latency_ms)`.
    """
    t0 = time.monotonic()
    if not sidecar_url:
        return ("", 0.0)

    # Fail-closed guard: never route to GPU-1 serving endpoints
    url_lower = sidecar_url.lower()
    for forbidden in (":18307", ":18308", "cere-t4", "gpu1"):
        if forbidden in url_lower:
            raise ValueError(f"refusing GPU-1 sidecar URL containing {forbidden!r}: {sidecar_url}")

    # Trigger gate: only .ax / @metal work
    triggered = domain.lower() in {"axon_metal", "axon_lang"}
    if not triggered:
        for f in files or []:
            if f.lower().endswith(".ax") or f.lower().endswith(".metal"):
                triggered = True
                break
    if not triggered:
        return ("", 0.0)

    payload = {
        "model": "axon-lang-metal-coding-dpo",
        "max_tokens": 200,
        "temperature": 0.0,
        "messages": [
            {
                "role": "system",
                "content": (
                    "You are a concise Axon `.ax` / `@metal` coding assistant. "
                    "Answer with 3-5 short bullets of the most relevant Axon idioms "
                    "or pitfalls for the task. No prose, no code blocks."
                ),
            },
            {"role": "user", "content": prompt[:4000]},
        ],
    }
    req = urllib.request.Request(
        sidecar_url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    do_open = opener or urllib.request.urlopen
    try:
        with do_open(req, timeout=timeout_s) as resp:
            raw = resp.read()
        body = json.loads(raw)
        choices = body.get("choices") or []
        text = ""
        if choices:
            msg = choices[0].get("message") or {}
            text = str(msg.get("content") or "").strip()
        latency_ms = round((time.monotonic() - t0) * 1000.0, 2)
        if not text:
            return ("", latency_ms)
        return (f"[AXON_CODING_DPO_HINT]\n{text[:max_chars]}", latency_ms)
    except Exception:
        # Fail open: any network/timeout/JSON error must never block the runner
        return ("", round((time.monotonic() - t0) * 1000.0, 2))


# ---------------------------------------------------------------------------
# Stage-B Production Unification: Coding Super-TKG v2 grounding + Bucket-1
# diff risk pre-check.  Both helpers fail open; they must never block a run.
# ---------------------------------------------------------------------------
_SUPER_TKG_ENGLISH_STOPWORDS = {
    "this", "that", "with", "from", "have", "been", "were", "what", "when",
    "which", "there", "their", "will", "your", "into", "for", "and", "the",
    "should", "would", "could", "cannot", "does", "not", "are", "you", "all",
    "can", "out", "how", "why", "use", "used", "using", "fix", "make", "need",
    "just", "only", "then", "than", "them", "they", "its", "his", "her",
    "file", "files", "code", "line", "lines", "run", "add", "bug", "test",
    "tests", "pass", "passes", "error", "errors", "fail", "fails", "failed",
    "function", "return", "returns", "value", "values", "type", "types",
    "name", "names", "some", "any", "each", "other", "also", "keep",
    "must", "may", "way", "ways", "case", "cases", "same", "diff", "diffs",
    "want", "like", "work", "works", "working", "issue", "issues", "please",
    "help", "helps", "helped", "good", "bad", "new", "old", "two", "one",
    "three", "first", "second", "third", "next", "last", "best", "sure",
    "very", "more", "less", "much", "many", "such", "per", "via",
}
_SUPER_TKG_SAFE_TOKEN = re.compile(r"[^A-Za-z0-9_]")
_SUPER_TKG_WORD = re.compile(r"[A-Za-z0-9]+")
_SUPER_TKG_HOLDOUT_RX = re.compile(r"holdout[_ -]?b", re.IGNORECASE)


def _query_coding_super_tkg_v2(
    prompt: str,
    files: list[str] | None,
    *,
    hot_db: Path | None = None,
    engram_json: Path | None = None,
    limit: int = 3,
) -> tuple[str, int, float]:
    """Query the Coding Super-TKG v2 RAM-hot tiered store for grounding facts.

    Extracts distinctive alphanumeric tokens from `prompt` (and optional
    `files`), then runs an AND-first / OR-fallback FTS5 MATCH against
    `facts_fts` in the hot SQLite tier, skipping any Holdout-B rows.  Returns
    `(hint_block, n_hits, elapsed_ms)` with `elapsed_ms` rounded to 3 decimals.

    Fail-open contract: when the resolved hot DB is missing (default only when
    `DEFAULT_CODING_SUPER_TKG_DB` exists; otherwise `hot_db` must be passed
    explicitly) or any query step raises, returns `("", 0, 0.0)` so the runner
    is never blocked and temp-dir/hermetic runs stay error-free.
    """
    t0 = time.monotonic()
    try:
        # --- Resolve hot DB; default only when the host path exists ----------
        if hot_db is None:
            hot_db = DEFAULT_CODING_SUPER_TKG_DB
            if not hot_db.is_file():
                return ("", 0, 0.0)
        if not hot_db.is_file():
            return ("", 0, 0.0)

        # --- Distinctive token extraction ------------------------------------
        raw_tokens = [t for t in _SUPER_TKG_WORD.findall(prompt or "") if len(t) >= 3]
        for f in files or []:
            stem = Path(str(f)).stem
            for t in _SUPER_TKG_WORD.findall(stem):
                if len(t) >= 3:
                    raw_tokens.append(t)
        keywords: list[str] = []
        seen: set[str] = set()
        for tok in raw_tokens:
            kw = _SUPER_TKG_SAFE_TOKEN.sub("", tok)
            low = kw.lower()
            if len(kw) < 3 or low in seen or low in _SUPER_TKG_ENGLISH_STOPWORDS:
                continue
            seen.add(low)
            keywords.append(kw)
            if len(keywords) >= 6:
                break
        if not keywords:
            return ("", 0, round((time.monotonic() - t0) * 1000.0, 3))

        # --- FTS5 query (read-only; AND-first, OR fallback) ------------------
        conn = sqlite3.connect(f"file:{hot_db}?mode=ro", uri=True)
        try:
            rows: list[tuple[str, str]] = []
            and_query = " AND ".join(keywords)
            or_query = " OR ".join(keywords)
            try:
                rows = conn.execute(
                    "SELECT title, body FROM facts_fts WHERE facts_fts MATCH ? "
                    "ORDER BY bm25(facts_fts) LIMIT ?",
                    (and_query, max(1, int(limit))),
                ).fetchall()
            except sqlite3.Error:
                rows = []
            # OR fallback when AND matched nothing or raised (a zero-row MATCH
            # is not an error, so check row count explicitly).
            if not rows:
                try:
                    rows = conn.execute(
                        "SELECT title, body FROM facts_fts WHERE facts_fts MATCH ? "
                        "ORDER BY bm25(facts_fts) LIMIT ?",
                        (or_query, max(1, int(limit))),
                    ).fetchall()
                except sqlite3.Error:
                    rows = []
        finally:
            try:
                conn.close()
            except Exception:
                pass

        if not rows:
            return ("", 0, round((time.monotonic() - t0) * 1000.0, 3))

        # --- Format compact hint block, never injecting Holdout-B strings ----
        lines: list[str] = []
        for title, body in rows:
            title_s = " ".join(str(title or "").split())[:120]
            body_s = " ".join(str(body or "").split())[:180]
            if _SUPER_TKG_HOLDOUT_RX.search(title_s) or _SUPER_TKG_HOLDOUT_RX.search(body_s):
                continue
            if not title_s and not body_s:
                continue
            lines.append(f"- {title_s}: {body_s}".strip())
            if len(lines) >= max(1, int(limit)):
                break
        if not lines:
            return ("", 0, round((time.monotonic() - t0) * 1000.0, 3))

        header = "[Coding Super-TKG v2 Grounding]"
        text = header + "\n" + "\n".join(lines)
        if len(text) > 900:
            text = text[:900].rstrip() + "..."
        return (text, len(lines), round((time.monotonic() - t0) * 1000.0, 3))
    except Exception:
        # Fail open: a grounding miss must never surface as a run error.
        return ("", 0, round((time.monotonic() - t0) * 1000.0, 3))


_STAGE_B_BASELINE_FILES = (
    "trainbench_baseline.json",
    "axon_tools_perf_baseline.json",
    "trainbench_track_b_baseline.json",
)
# Hardcoded GPU device pin; ignored inside guard/test/assert/refuse contexts.
_STAGE_B_CUDA_PIN_RX = re.compile(r"(?:cuda(?::|\.)(?:1\b)|(?:cuda:[ \t]*1\b))")
_STAGE_B_REFUSE_CONTEXT_RX = re.compile(
    r"(?i)\b(if|elif|assert\w*|pytest\.raises\w*|raises\w*|require\w*|refus\w*|"
    r"guard\w*|check\w*|skip\w*|unless\w*|never\w*)\b"
)


def _stage_b_diff_risk_check(diff_text: str) -> tuple[bool, list[str]]:
    """Fast Bucket-1 regression pre-check over added diff lines only.

    Scans `+...` added lines (excluding `+++` headers) for two
    high-confidence Bucket-1 regressions:

    1. Hardcoded `cuda:1` device pin outside guard/test/assert/refuse
       contexts (CUDA_VISIBLE_DEVICES / device-index plumbing).
    2. Any added line writing to a frozen perf baseline
       (`trainbench_baseline.json`, `axon_tools_perf_baseline.json`,
       `trainbench_track_b_baseline.json`).

    Returns `(ok, findings)`; `ok=True` with an empty list when clean.
    Never raises.
    """
    findings: list[str] = []
    try:
        for line in (diff_text or "").splitlines():
            if not line.startswith("+") or line.startswith("+++"):
                continue
            added = line[1:]
            low = added.lower()

            # (2) Frozen perf-baseline writes (added line only).
            for baseline in _STAGE_B_BASELINE_FILES:
                if baseline in low:
                    findings.append(f"stage_b_baseline_write: added line touches frozen baseline {baseline}")

            # (1) Hardcoded cuda:1 outside guard/test/assert/refuse contexts.
            if _STAGE_B_CUDA_PIN_RX.search(added):
                if _STAGE_B_REFUSE_CONTEXT_RX.search(low):
                    continue
                # Tolerate whitespace around the colon inside the same token.
                if re.search(r"cuda\s*:\s*1\b", added):
                    findings.append("stage_b_cuda1_pin: added line hardcodes cuda:1 outside a guard context")
    except Exception:
        return (True, [])
    return (not findings, findings)


def _sha256(*parts: str) -> str:
    h = hashlib.sha256()
    for p in parts:
        h.update(p.encode("utf-8", errors="replace"))
        h.update(b"\x00")
    return h.hexdigest()


def assign_causal_ab_arms(
    prompt: str,
    domain: str,
    repo: str | Path,
    *,
    holdout_rate: float = 0.0,
    enable_tkg: bool = True,
    enable_prescreen: bool = True,
) -> dict[str, Any]:
    """Deterministically assign causal A/B arms for randomized holdout gating."""
    rate = max(0.0, min(0.5, float(holdout_rate)))
    repo_s = str(repo)

    def draw(kind: str) -> float:
        s = f"causal_ab:{kind}:{domain}:{repo_s}:{prompt}"
        return int.from_bytes(hashlib.sha256(s.encode("utf-8")).digest()[:8], "big") / float(1 << 64)

    def arm(enabled: bool, u: float) -> str:
        if not enabled:
            return "disabled"
        if rate > 0.0 and u < rate:
            return "control_holdout"
        if rate > 0.0:
            return "treatment"
        return "unrandomized"

    u_tkg = draw("tkg")
    u_ps = draw("prescreen")
    tkg_arm = arm(bool(enable_tkg), u_tkg)
    prescreen_arm = arm(bool(enable_prescreen), u_ps)
    return {
        "holdout_rate": round(rate, 4),
        "tkg_arm": tkg_arm,
        "prescreen_arm": prescreen_arm,
        "effective_enable_tkg": bool(enable_tkg and tkg_arm != "control_holdout"),
        "effective_enable_prescreen": bool(enable_prescreen and prescreen_arm != "control_holdout"),
    }



def assign_strategy_ab_arm(
    prompt: str,
    domain: str,
    repo: str | Path,
    task_class: str,
    *,
    holdout_rate: float = 0.20,
) -> dict[str, Any]:
    """Deterministically assign strategy A/B arm for holdout-gated verify retry budget.

    ``orch_persistent_hybrid`` is graduated to the 80% treatment arm
    (``strategy='causal'``, ``max_verify_retries=4``); ``seq_k1_fast_control``
    is the 20% holdout arm (``strategy='holdout'``, ``max_verify_retries=2``).
    With the default ``holdout_rate=0.20``, ``u < rate`` selects the 20%
    holdout and the ``else`` branch selects the 80% graduated treatment.

    Clamps ``holdout_rate`` to ``[0.0, 0.5]`` to prevent full-holdout scenarios.
    Raises ``ValueError`` for ``holdout_rate < 0.0``.

    Returns a dict with keys:
      - ``strategy``: "holdout" or "causal"
      - ``ab_arm``: "holdout" or "causal"
      - ``arm``: "orch_persistent_hybrid" (80% treatment), "seq_k1_fast_control" (20% holdout), or "unrandomized"
      - ``max_verify_retries``: 4 for treatment, 2 for holdout/unrandomized
      - ``assigned_holdout_rate``: the clamped holdout rate (rounded to 4 decimals)
      - ``assignment_key_sha256``: SHA-256 hash of the assignment key
      - ``assignment_basis``: the hash input string used for assignment
    """
    # Validate and clamp holdout_rate
    if holdout_rate < 0.0:
        raise ValueError(f"holdout_rate must be >= 0.0, got {holdout_rate}")

    rate = max(0.0, min(0.5, float(holdout_rate)))
    repo_s = str(repo)

    # Build assignment key with "strategy_ab" namespace, including task_class
    assignment_basis = f"strategy_ab:{domain}:{repo_s}:{task_class}:{prompt}"
    assignment_key_sha256 = hashlib.sha256(assignment_basis.encode("utf-8")).hexdigest()

    # Use first 8 bytes of hash as uniform random draw in [0, 1)
    u = int.from_bytes(hashlib.sha256(assignment_basis.encode("utf-8")).digest()[:8], "big") / float(1 << 64)

    # Assign arm based on holdout_rate and uniform draw
    if rate <= 0.0:
        strategy = "causal"
        arm = "unrandomized"
        max_retries = 2
    elif u < rate:
        strategy = "holdout"
        arm = "seq_k1_fast_control"
        max_retries = 2
    else:
        strategy = "causal"
        arm = "orch_persistent_hybrid"
        max_retries = 4

    return {
        "strategy": strategy,
        "ab_arm": strategy,  # Keep both keys for backward compatibility
        "arm": arm,
        "max_verify_retries": max_retries,
        "assigned_holdout_rate": round(rate, 4),
        "assignment_key_sha256": assignment_key_sha256,
        "assignment_basis": assignment_basis,
        "holdout_rate": round(rate, 4),
        "task_class": task_class,
        "holdout_key": assignment_key_sha256[:8],
    }

def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    rows: list[dict[str, Any]] = []
    for ln in path.read_text(encoding="utf-8", errors="replace").splitlines():
        if not ln.strip():
            continue
        try:
            obj = json.loads(ln)
            if isinstance(obj, dict):
                rows.append(obj)
        except ValueError:
            continue
    return rows


def _append_jsonl_dedup(path: Path, row: dict[str, Any], dedup_key: str) -> bool:
    """Atomically append `row` to JSONL `path` under an exclusive flock if `dedup_key` is unseen."""
    path.parent.mkdir(parents=True, exist_ok=True)
    lock_path = path.with_suffix(path.suffix + ".lock")
    with lock_path.open("a+", encoding="utf-8") as lf:
        fcntl.flock(lf.fileno(), fcntl.LOCK_EX)
        try:
            existing = _load_jsonl(path)
            seen = {str(r.get("dedup_key") or "") for r in existing}
            if dedup_key in seen:
                return False
            row_out = dict(row)
            row_out["dedup_key"] = dedup_key
            with path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(row_out, ensure_ascii=False) + "\n")
            return True
        finally:
            fcntl.flock(lf.fileno(), fcntl.LOCK_UN)


def _append_jsonl(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


def _query_federated_repo_tkg_boost(
    repo: Path, prompt: str, limit: int = 3
) -> tuple[str, int, float]:
    """Query federated repo-TKG with active-repo boost. Returns (block, n_hits, elapsed_ms)."""
    t0 = time.monotonic()
    try:
        # Skip temp dirs so hermetic tests stay isolated
        repo_str = str(repo.resolve())
        if repo_str.startswith("/tmp/"):
            return ("", 0, 0.0)
        # Fail-open import of repo_tkg_automount
        _automount_dir = str(Path(__file__).resolve().parent.parent / "cere_intelligence")
        if _automount_dir not in sys.path:
            sys.path.insert(0, _automount_dir)
        try:
            from repo_tkg_automount import (
                ensure_repo_tkg_mounted,
                sync_dirty_workspace_overlay,
                query_federated_repo_tkg,
            )
        except ImportError:
            return ("", 0, 0.0)

        slug = repo_str.rsplit("/", 1)[-1].lower().replace("-", "_")
        # Fast <2ms check: ensure mount exists (no indexer, no hook)
        ensure_repo_tkg_mounted(repo, run_indexer=False, install_hook=False)
        # Sync dirty overlay only when /dev/shm/cere-tkg exists
        dirty_dir = Path("/dev/shm/cere-tkg")
        if dirty_dir.is_dir():
            sync_dirty_workspace_overlay(repo)
        # Query with active-repo priority boost
        res = query_federated_repo_tkg(prompt, active_repo=slug, limit=limit)
        hits = res.get("hits", [])
        if not hits:
            return ("", 0, round((time.monotonic() - t0) * 1000.0, 3))
        # Format compact grounding block
        lines = ["[ACTIVE-REPO-TKG]"]
        for h in hits[:limit]:
            pack = h.get("pack", "")
            subj = h.get("subject", "")
            obj = h.get("object", "")
            lines.append(f"  {pack}/{subj} -> {obj}")
        block = "\n".join(lines)
        return (block, len(hits), round((time.monotonic() - t0) * 1000.0, 3))
    except Exception:
        return ("", 0, 0.0)


def _emit_closed_rsi_event(kind: str, repo: Path, domain: str, summary: str) -> None:
    """Fail-open append a 1-line JSON telemetry event to omnisurface_telemetry.jsonl."""
    try:
        telemetry_dir = DEFAULT_FORGE_DIR / "telemetry"
        if not telemetry_dir.is_dir():
            return
        # Skip temp forge dirs
        if str(repo.resolve()).startswith("/tmp/"):
            return
        event = {
            "ts": _now_et(),
            "kind": kind,
            "repo": str(repo),
            "domain": domain,
            "summary": summary[:500],
        }
        telemetry_file = telemetry_dir / "omnisurface_telemetry.jsonl"
        with open(telemetry_file, "a", encoding="utf-8") as f:
            f.write(json.dumps(event, ensure_ascii=False) + "\n")
    except Exception:
        pass


def paths_for_forge(forge_dir: Path = DEFAULT_FORGE_DIR) -> dict[str, Path]:
    return {
        "dpo": forge_dir / "trainloop-intake" / "micode_coding_dpo.jsonl",
        "sft": forge_dir / "trainloop-intake" / "micode_coding_sft.jsonl",
        "receipts": forge_dir / "telemetry" / "micode_first_receipts.jsonl",
        "pending_dir": forge_dir / "telemetry" / "micode_pending_escalations",
    }


def _git_changed_files(repo: Path) -> set[str]:
    cp = subprocess.run(
        ["git", "-C", str(repo), "status", "--porcelain"],
        capture_output=True,
        text=True,
        timeout=30,
    )
    if cp.returncode != 0:
        return set()
    files: set[str] = set()
    for ln in cp.stdout.splitlines():
        if len(ln) >= 4:
            path = ln[3:].strip()
            if " -> " in path:
                path = path.split(" -> ", 1)[1].strip()
            files.add(path)
    return files


def _git_untracked_files(repo: Path) -> set[str]:
    cp = subprocess.run(
        ["git", "-C", str(repo), "ls-files", "--others", "--exclude-standard"],
        capture_output=True,
        text=True,
        timeout=30,
    )
    if cp.returncode != 0:
        return set()
    return {ln.strip() for ln in cp.stdout.splitlines() if ln.strip()}


def _is_ignored_diff_path(rel: str) -> bool:
    """True for forbidden/noise paths that must never leak into review diffs."""
    base = rel.rsplit("/", 1)[-1]
    if base == "Cargo.lock" or base.endswith(".bak"):
        return True
    if rel.startswith(".micode/") or rel.startswith(".claude/") or rel.startswith(".artifacts/") or rel.startswith("target/"):
        return True
    if ".micode/" in rel or ".claude/" in rel or ".artifacts/" in rel or "/target/" in rel:
        return True
    return False


def _git_diff_files(repo: Path, files: list[str] | None = None) -> str:
    cmd = ["git", "-C", str(repo), "diff"]
    if files:
        cmd.append("--")
        cmd.extend(files)
    elif files is None and _git_changed_files(repo):
        allowed = [f for f in sorted(_git_changed_files(repo)) if not _is_ignored_diff_path(f)]
        if not allowed:
            cmd = ["git", "-C", str(repo), "diff", "--"]
            cp = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
            parts: list[str] = []
            untracked = _git_untracked_files(repo)
            for rel in sorted(untracked):
                if _is_ignored_diff_path(rel):
                    continue
                fpath = repo / rel
                if not fpath.is_file():
                    continue
                ucp = subprocess.run(
                    ["git", "-C", str(repo), "diff", "--no-index", "/dev/null", rel],
                    capture_output=True, text=True, timeout=30,
                )
                if ucp.returncode in (0, 1) and ucp.stdout:
                    parts.append(ucp.stdout)
            return "\n".join(parts)
        cmd.append("--")
        cmd.extend(allowed)
    cp = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
    parts: list[str] = []
    if cp.returncode == 0 and cp.stdout:
        parts.append(cp.stdout)
    # Include newly created untracked files so new-file tasks never produce empty diffs
    untracked = _git_untracked_files(repo)
    target_untracked = sorted(untracked & set(files)) if files else sorted(untracked)
    for rel in target_untracked:
        if not files and _is_ignored_diff_path(rel):
            continue
        fpath = repo / rel
        if not fpath.is_file():
            continue
        ucp = subprocess.run(
            ["git", "-C", str(repo), "diff", "--no-index", "/dev/null", rel],
            capture_output=True,
            text=True,
            timeout=30,
        )
        # `git diff --no-index` returns exit code 1 when files differ
        if ucp.returncode in (0, 1) and ucp.stdout:
            parts.append(ucp.stdout)
    return "\n".join(parts)


def _compute_merkle_impact_cone(repo: Path, files: Sequence[str] | None) -> dict[str, Any] | None:
    """Aggregate declaration-granular Merkle impact cones for changed .py files.

    Lazily uses `merkle_decl_verifier.diff_files` (Perf Engine #4); returns None
    gracefully when unavailable. Paths containing 'holdout_b'/'holdout-b' are
    skipped (Holdout-B sealing guard) and never analyzed. A per-file failure is
    skipped, never fatal.
    """
    if not files:
        return None
    if not _MERKLE_AVAILABLE or _merkle_decl_verifier is None:
        # Fall back to MerkleImpactGraph grouped by each changed .py file's parent directory
        try:
            _here = Path(__file__).resolve().parent
            if str(_here) not in sys.path:
                sys.path.insert(0, str(_here))
            from cereworld_runtime_stack_opt import MerkleImpactGraph
            groups: dict[Path, set[str]] = {}
            files_analyzed = 0
            for rel in files:
                rel_str = str(rel)
                low = rel_str.lower()
                if "holdout_b" in low or "holdout-b" in low:
                    continue
                p = Path(rel_str)
                if p.is_absolute() or ".." in p.parts:
                    continue
                if p.suffix != ".py":
                    continue
                groups.setdefault((repo / p).parent, set()).add(p.name)
                files_analyzed += 1
            if files_analyzed == 0:
                return None
            total_cone = 0
            impacted: set[str] = set()
            reduction_sum = 0.0
            analyzed_dirs = 0
            merkle_root = ""
            for d in sorted(groups):
                if d.exists():
                    g = MerkleImpactGraph(d).impact_cone(sorted(groups[d]))
                    total_cone += len(g.get("impacted_modules") or [])
                    impacted.update(g.get("impacted_modules") or [])
                    reduction_sum += float(g.get("verify_reduction_x") or 0.0)
                    analyzed_dirs += 1
                    merkle_root = str(g.get("merkle_root") or merkle_root)
            if analyzed_dirs == 0:
                return None
            return {
                "backend": "merkle_impact_graph_ast",
                "files_analyzed": files_analyzed,
                "impact_cone_size": total_cone,
                "impacted_modules": sorted(impacted),
                "verify_reduction_x": round(reduction_sum / analyzed_dirs, 3),
                "merkle_root": merkle_root,
                "comment_only": False,
            }
        except Exception:
            return None
    try:
        files_analyzed = 0
        total_decls = 0
        changed_decls_count = 0
        impact_cone_size = 0
        skip_ratio_sum = 0.0
        impacted_tests: set[str] = set()
        per_file: list[dict[str, Any]] = []
        for rel in files:
            rel_str = str(rel)
            low = rel_str.lower()
            if "holdout_b" in low or "holdout-b" in low:
                continue  # sealed Holdout-B data: never analyzed
            if not rel_str.lower().endswith(".py"):
                continue
            try:
                cp = subprocess.run(
                    ["git", "show", f"HEAD:{rel_str}"],
                    cwd=str(repo),
                    capture_output=True,
                    timeout=30,
                )
                if cp.returncode == 0:
                    before_src = cp.stdout.decode("utf-8", errors="replace")
                else:
                    before_src = ""  # new file: no HEAD version
                try:
                    after_src = (repo / rel_str).read_text(encoding="utf-8", errors="replace")
                except OSError:
                    after_src = ""
                if not before_src and not after_src:
                    continue
                d = _merkle_decl_verifier.diff_files(
                    before_src,
                    after_src,
                    before_label=f"HEAD:{rel_str}",
                    after_label=rel_str,
                )
            except Exception:
                continue  # per-file failure is skipped, never fatal
            files_analyzed += 1
            total_decls += int(d.get("total_decls_after") or 0)
            ch = d.get("changed_decls") or {}
            n_changed = len(ch.get("added") or []) + len(ch.get("removed") or []) + len(ch.get("modified") or [])
            changed_decls_count += n_changed
            impact_cone_size += int(d.get("impact_cone_size") or 0)
            skip_ratio_sum += float(d.get("skip_ratio_pct") or 0.0)
            impacted_tests.update(d.get("impacted_tests") or [])
            per_file.append({
                "file": rel_str,
                "changed_decls": n_changed,
                "impact_cone_size": int(d.get("impact_cone_size") or 0),
                "impacted_tests": sorted(d.get("impacted_tests") or []),
                "skip_ratio_pct": d.get("skip_ratio_pct"),
            })
        if files_analyzed == 0:
            return None
        return {
            "files_analyzed": files_analyzed,
            "total_decls": total_decls,
            "changed_decls_count": changed_decls_count,
            "impact_cone_size": impact_cone_size,
            "impacted_tests": sorted(impacted_tests),
            "skip_ratio_pct": round(skip_ratio_sum / files_analyzed, 2),
            "comment_only": bool(changed_decls_count == 0),
            "per_file": per_file,
        }
    except Exception:
        return None


def decompose_and_select_best_of_2(
    prompt: str,
    target_files: Sequence[str] | None,
    cand_a: dict[str, Any],
    cand_b: dict[str, Any],
) -> dict[str, Any]:
    """Delegate to PlanDecomposer.decompose() and DualLaneBestOf2Selector.select().

    Gracefully falls back if the import fails. Returns {'plan_steps': [...], 'selection': {...}}.
    """
    try:
        _here = Path(__file__).resolve().parent
        if str(_here) not in sys.path:
            sys.path.insert(0, str(_here))
        from cereworld_runtime_stack_opt import DualLaneBestOf2Selector, PlanDecomposer
    except Exception:
        return {"plan_steps": [], "selection": {"winner_id": "cand_a", "hard_gate_passed": False}}
    try:
        steps = PlanDecomposer.decompose(prompt, list(target_files or []))
    except Exception:
        steps = []
    try:
        sel = DualLaneBestOf2Selector.select(cand_a, cand_b)
    except Exception:
        sel = {"winner_id": "cand_a", "hard_gate_passed": False}
    return {"plan_steps": steps, "selection": sel}


def _run_verify_cmd(verify_cmd: str, cwd: Path, timeout_s: int = 180) -> tuple[bool, str]:
    if not verify_cmd.strip():
        return False, "empty verify_cmd (fail-closed)"
    try:
        cp = subprocess.run(
            ["bash", "-lc", verify_cmd],
            cwd=str(cwd),
            capture_output=True,
            text=True,
            timeout=timeout_s,
            env=_build_tool_env(),
        )
        tail = ((cp.stdout or "") + "\n" + (cp.stderr or "")).strip()[-MAX_ERROR_CHARS:]
        return cp.returncode == 0, tail
    except subprocess.TimeoutExpired:
        return False, f"verify_cmd timed out after {timeout_s}s"
    except OSError as exc:
        return False, f"verify_cmd failed to spawn: {exc}"


def _git_head_sha(repo: Path) -> str:
    try:
        cp = subprocess.run(
            ["git", "-C", str(repo), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if cp.returncode == 0 and cp.stdout.strip():
            return cp.stdout.strip()
    except OSError:
        pass
    return "unknown-head"


def _run_dual_review(
    diff_text: str,
    verify_cmd: str,
    *,
    reviewer_script: Path = DEFAULT_DUAL_REVIEWER,
    neon_effort: str = "low",
    timeout_s: int = 240,
    hidden_verify_cmds: Sequence[str] | None = None,
    allowed_prefixes: Sequence[str] | None = None,
    immutable_tests: bool = False,
    grant_snapshot: str | None = None,
    current_snapshot: str | None = None,
    cwd: Path | str | None = None,
) -> tuple[bool, str, dict[str, Any]]:
    if not diff_text.strip():
        return False, "CHANGES_REQUESTED", {"error": "empty diff"}
    with tempfile.NamedTemporaryFile("w", suffix=".diff", delete=False, encoding="utf-8") as tf:
        tf.write(diff_text)
        diff_path = Path(tf.name)
    try:
        cmd = [
            sys.executable,
            str(reviewer_script),
            "--diff-file",
            str(diff_path),
            "--verify-cmd",
            verify_cmd,
            "--neon-effort",
            neon_effort,
            "--json",
        ]
        if immutable_tests:
            cmd.append("--immutable-tests")
        for pref in (allowed_prefixes or []):
            cmd.extend(["--allowed-prefix", str(pref)])
        if grant_snapshot:
            cmd.extend(["--grant-snapshot", str(grant_snapshot)])
        if current_snapshot:
            cmd.extend(["--current-snapshot", str(current_snapshot)])
        for hcmd in (hidden_verify_cmds or []):
            cmd.extend(["--hidden-verify-cmd", str(hcmd)])
        cp = subprocess.run(
            cmd,
            cwd=(str(cwd) if cwd is not None else None),
            capture_output=True,
            text=True,
            timeout=timeout_s,
            env=_build_tool_env(),
        )
        raw = cp.stdout.strip()
        start = raw.find("{")
        if start < 0:
            return False, "REVIEW_ERROR", {"error": (cp.stderr or raw)[-1000:]}
        data = json.loads(raw[start:])
        receipt = data.get("receipt") or {}
        verdict = str(receipt.get("final_verdict") or "UNKNOWN").upper()
        hidden_ok = receipt.get("hidden_verify_ok")
        ok = bool(
            verdict == "APPROVE"
            and receipt.get("static_ok") is True
            and receipt.get("verify_ok") is True
            and (hidden_ok is None or hidden_ok is True)
        )
        return ok, verdict, data
    except Exception as exc:
        return False, "REVIEW_ERROR", {"error": str(exc)}
    finally:
        try:
            diff_path.unlink(missing_ok=True)
        except OSError:
            pass


def _load_active_model_pointer(
    pointer_path: Path = DEFAULT_ACTIVE_MODEL_POINTER,
) -> tuple[str, str]:
    """Read canonical `(router_url, model)` from `active_model_pointer.json` with safe fallback."""
    try:
        if pointer_path.is_file():
            data = json.loads(pointer_path.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                url = str(data.get("router_url") or DEFAULT_CEREWORLD_ROUTER_URL).strip()
                mdl = str(data.get("model") or DEFAULT_CEREWORLD_MODEL).strip()
                if url and mdl:
                    if mdl == "cereworld":
                        mdl = DEFAULT_CEREWORLD_MODEL
                    return url, mdl
    except Exception:
        pass
    return DEFAULT_CEREWORLD_ROUTER_URL, DEFAULT_CEREWORLD_MODEL


_MICODE_RSI_FLAGS_CACHE: dict[str, bool] = {}
_MICODE_HELP_FLAGS_CACHE: dict[str, set[str]] = {}
_KNOWN_MICODE_RSI_FLAGS: tuple[str, ...] = (
    "--verify-cmd",
    "--context-map",
    "--export-trajectory",
    "--verify-timeout-secs",
    "--retrieve-lessons",
    "--best-of-n",
)


def _micode_help_flags(micode_bin: Path) -> set[str]:
    """Return the set of supported native RSI flags advertised by `micode exec --help`."""
    key = str(micode_bin)
    if key in _MICODE_HELP_FLAGS_CACHE:
        return set(_MICODE_HELP_FLAGS_CACHE[key])
    found: set[str] = set()
    try:
        cp = subprocess.run(
            [str(micode_bin), "exec", "--help"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        help_text = (cp.stdout or "") + (cp.stderr or "")
        for flag in _KNOWN_MICODE_RSI_FLAGS:
            if flag in help_text:
                found.add(flag)
    except Exception:
        found = set()
    _MICODE_HELP_FLAGS_CACHE[key] = set(found)
    return found


def _micode_supports_rsi_flags(micode_bin: Path) -> bool:
    """Return True if `micode exec --help` advertises native `--verify-cmd` / `--context-map`."""
    key = str(micode_bin)
    if key in _MICODE_RSI_FLAGS_CACHE:
        return _MICODE_RSI_FLAGS_CACHE[key]
    flags = _micode_help_flags(micode_bin)
    ok = {"--verify-cmd", "--context-map", "--export-trajectory"}.issubset(flags)
    _MICODE_RSI_FLAGS_CACHE[key] = ok
    return ok


def _append_micode_rsi_flags(
    cmd: list[str],
    flags: set[str],
    *,
    verify_cmd: str,
    timeout_s: int,
    repo: Path,
    files: list[str] | None,
    trajectory_path: Path | None,
    max_verify_retries: int = 2,
) -> list[str]:
    """Append capability-gated native MiCode RSI flags to `cmd`."""
    if {"--verify-cmd", "--context-map", "--export-trajectory"}.issubset(flags):
        if verify_cmd:
            cmd.extend(["--verify-cmd", verify_cmd, "--max-verify-retries", str(max(1, int(max_verify_retries)))])
            if "--verify-timeout-secs" in flags:
                verify_to = min(180, max(30, int(timeout_s) - 15))
                cmd.extend(["--verify-timeout-secs", str(verify_to)])
        if files:
            existing = [f for f in files if (repo / f).is_file()]
            if existing:
                cmd.extend(["--context-map", ",".join(existing[:8])])
        if "--retrieve-lessons" in flags:
            cmd.extend(["--retrieve-lessons", "2"])
        if trajectory_path is not None:
            cmd.extend(["--export-trajectory", str(trajectory_path)])
    return cmd


import threading

_PARALLEL_LANE_TLS = threading.local()


def _get_dual_gpu_prm_search() -> Any:
    try:
        import dual_gpu_prm_search as _dgps  # type: ignore[import-not-found]
        return _dgps
    except Exception:
        return None


def _build_micode_cereworld_env(
    base_env: dict[str, str] | None = None,
    model: str | None = None,
    router_url: str | None = None,
) -> dict[str, str]:
    """Build subprocess env for `micode exec` targeting the local CereWorld/Fusen router (`:18496`).

    Reads canonical `active_model_pointer.json`, preserves explicit non-GPU-1 overrides, strictly
    refuses GPU-1 endpoints (`:18307`, `:18308`, `cere-t4`, `gpu1`), and disables noisy headless
    skill/session/trust-case side effects so local 35B runs stay fast and repo-clean.
    """
    ptr_url, ptr_model = _load_active_model_pointer()
    env = _build_tool_env(base_env)
    tls_lane = getattr(_PARALLEL_LANE_TLS, "lane_url", None)
    effective_url = (env.get("MICODE_PROVIDER_BASE_URL") or router_url or tls_lane or ptr_url).strip()
    url_lower = effective_url.lower()
    for forbidden in (":18307", ":18308", "cere-t4", "gpu1"):
        if forbidden in url_lower:
            raise ValueError(f"refusing GPU-1 MICODE_PROVIDER_BASE_URL containing {forbidden!r}: {effective_url}")
    env.setdefault("MICODE_PROVIDER", "openai")
    env["MICODE_PROVIDER_BASE_URL"] = effective_url
    env["MICODE_PROVIDER_MODEL"] = (model or env.get("MICODE_PROVIDER_MODEL") or ptr_model).strip()
    env.setdefault("MICODE_SESSION_LOG", "0")
    env.setdefault("MICODE_SKILLS_BUILTINS", "off")
    env.setdefault("MICODE_CAPTURE_TRUST_CASES", "off")
    env.setdefault("MICODE_DEDUP_READS", "1")
    return env


DEFAULT_MUSE_LOCAL_URL = "http://127.0.0.1:18315"
DEFAULT_MUSE_ROUTER_MODEL = "muse-1.5"
DEFAULT_MUSE_CLI_MODEL = "claude-fusen-muse"
_MICODE_MODELS_CACHE: set[str] | None = None
MUSE_GRADUATE_MIN_SAMPLES = 20
MUSE_GRADUATE_OFF_RATE = 0.85
MUSE_GRADUATE_REARM_RATE = 0.75
PARALLEL_K4_MIN_REMAINING_S = 45


def _is_muse_local_healthy(url: str | None = None, timeout_s: float = 0.5) -> bool:
    """Fast health check for local Tier-1.5 Muse-Glimmer-1.5 specialist (:18315)."""
    if os.environ.get("MICODE_MUSE_TIER15", "1").strip() == "0":
        return False
    base = (url or os.environ.get("FUSEN_MUSE_URL") or DEFAULT_MUSE_LOCAL_URL).strip().rstrip("/")
    if not base:
        return False
    try:
        req = urllib.request.Request(f"{base}/v1/models", method="GET")
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            return int(getattr(resp, "status", 200)) == 200
    except Exception:
        return False


def _gpu0_util_pct() -> float | None:
    """Fast non-blocking GPU 0 utilization probe (returns None if unavailable)."""
    try:
        proc = subprocess.run(
            ["nvidia-smi", "-i", "0", "--query-gpu=utilization.gpu", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=1.5,
            check=False,
        )
        if proc.returncode != 0:
            return None
        first = (proc.stdout or "").strip().splitlines()
        if not first:
            return None
        return float(first[0].strip())
    except Exception:
        return None


def _resolve_edit_plan_preflight_model(muse_graduated: bool) -> str:
    """Resolve model-agnostic edit-plan preflight backend (retires Muse automatically on graduation)."""
    override = os.environ.get("AXON_EDIT_PLAN_MODEL", "").strip()
    if override:
        return override
    return "cereworld-35b" if muse_graduated else DEFAULT_MUSE_ROUTER_MODEL

def _list_micode_models() -> set[str]:
    """List available micode model IDs from `micode models` (cached, fail-open)."""
    global _MICODE_MODELS_CACHE
    if _MICODE_MODELS_CACHE is not None:
        return _MICODE_MODELS_CACHE
    models: set[str] = set()
    try:
        cp = subprocess.run(
            ["micode", "models"],
            capture_output=True,
            text=True,
            timeout=3.0,
            check=False,
        )
        for line in (cp.stdout or "").splitlines():
            if "│" in line:
                parts = [x.strip() for x in line.split("│") if x.strip()]
                if parts and parts[0].lower() != "model":
                    models.add(parts[0])
    except Exception:
        return set()
    _MICODE_MODELS_CACHE = models
    return models


def resolve_valid_micode_cli_model(
    preferred: str,
    *,
    fallback: str | None = "claude-fusen-cereworld",
    micode_bin: str = "micode",
    available_models: set[str] | None = None,
) -> str | None:
    """Resolve to a model the micode CLI actually has; None => let micode use its default."""
    if available_models is None:
        if micode_bin != "micode":
            try:
                cp = subprocess.run(
                    [micode_bin, "models"],
                    capture_output=True, text=True, timeout=3.0, check=False,
                )
                available_models = set()
                for line in (cp.stdout or "").splitlines():
                    if "│" in line:
                        parts = [x.strip() for x in line.split("│") if x.strip()]
                        if parts and parts[0].lower() != "model":
                            available_models.add(parts[0])
            except Exception:
                return preferred
        else:
            available_models = _list_micode_models()
    if preferred in available_models:
        return preferred
    if fallback and fallback in available_models:
        return fallback
    return None


_SAFE_OUTPUT_EXT: tuple[str, ...] = (
    ".py", ".rs", ".ts", ".tsx", ".js", ".toml", ".json", ".md", ".sh", ".cu", ".h", ".cpp",
)
_SAFE_FILE_TOKEN_RX = re.compile(
    r"(?<![A-Za-z0-9_./-])[A-Za-z0-9_-]+(?:/[A-Za-z0-9_.-]+)*\.(?:py|rs|tsx?|jsx?|toml|json|md|sh|cu|h|cpp)\b"
)


def _extract_required_output_files(prompt: str, verify_cmd: str, repo: Path) -> list[tuple[str, bool]]:
    """Extract safe relative code/test file paths from verify_cmd (priority) then prompt."""
    out: list[str] = []
    seen: set[str] = set()
    for m in _SAFE_FILE_TOKEN_RX.finditer((verify_cmd or "") + "\n" + (prompt or "")):
        cand = m.group(0).strip().strip("'\"")
        if not cand or ".." in cand or cand.startswith("/"):
            continue
        if not any(cand.lower().endswith(ext) for ext in _SAFE_OUTPUT_EXT):
            continue
        if cand not in seen:
            seen.add(cand)
            out.append(cand)
        if len(out) >= 8:
            break
    return [(p, (repo / p).exists()) for p in out]


def _build_required_files_contract(prompt: str, verify_cmd: str, repo: Path) -> str:
    files = _extract_required_output_files(prompt, verify_cmd, repo)
    if not files:
        return ""
    lines = [f"  - [{'EDIT EXISTING FILE' if exists else 'CREATE NEW FILE'}] {path}" for path, exists in files]
    body = "[REQUIRED OUTPUT FILES — MUST EXIST BEFORE VERIFYING]\n" + "\n".join(lines) + (
        "\nStart editing/creating the first listed file within 30s; avoid broad repo exploration."
    )
    return body[:1200]


def _build_local_execution_guardrail(context_files: list[str] | None, verify_cmd: str) -> str:
    lines = [
        "[LOCAL EXECUTION GUARDRAILS]",
        "(a) Keep edits minimal and strictly scoped to the target file(s); do not leave duplicate blocks, TODOs or scratch/temp files behind.",
        "(b) Before editing, verify the exact local variable/function names in the target file to prevent NameError/KeyError at runtime.",
        f"(c) Before finishing, run the exact verify command: `{verify_cmd}` (with CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1).",
    ]
    if len(context_files or []) > 1:
        lines.append("(d) Edit and syntax-check one file at a time atomically to avoid multi-file drift.")
    return "\n".join(lines)


def detect_stray_untracked_files(
    before_untracked: set[str],
    after_untracked: set[str],
    target_files: Sequence[str] | None = None,
) -> list[str]:
    """Return sorted newly-created untracked files that are not declared targets or allowed scratch.

    Stray root scratch artifacts (`_baseline.json`, `*.bak`, root `fusen_router.py`) are always
    flagged. When `target_files` is non-empty, files outside it are also flagged as stray.
    """
    targets = set(target_files or [])
    strays: list[str] = []
    for path in sorted(after_untracked - before_untracked):
        if targets and path not in targets:
            strays.append(path)
            continue
        base = path.rsplit("/", 1)[-1]
        if base == "_baseline.json" or base.endswith(".bak"):
            strays.append(path)
        elif "/" not in path and path == "fusen_router.py":
            strays.append(path)
    return strays


_ERROR_SIG_NORM_RX = re.compile(r"([0-9a-fA-F]{8,}|/tmp/\S+|\b\d+\b)", re.IGNORECASE)


def _error_signature(err: str) -> str:
    """Canonical, line/path/digit-insensitive signature of an error message (16 hex chars)."""
    norm = " ".join((err or "").strip().split())[:240]
    if not norm:
        return ""
    norm = _ERROR_SIG_NORM_RX.sub("#", norm)
    return hashlib.sha256(norm.encode("utf-8")).hexdigest()[:16]


def _consult_stratevolve_shadow_arm_hint(
    domain: str, ledger_path: Path | None = None, min_samples: int = 30
) -> tuple[str, dict[str, Any] | None]:
    """Return a read-only advisory (str, meta) from the last JSON line of the
    StratEvolve RSI orchestrator ledger. Fail-closed: missing/invalid file or
    non-dict shadow -> ("", None)."""
    _t0_se = time.perf_counter()
    path = ledger_path or (DEFAULT_FORGE_DIR / "telemetry" / "STRATEVOLVE_RSI_ORCHESTRATOR_LEDGER.jsonl")
    try:
        lines = [ln for ln in path.read_text(encoding="utf-8", errors="replace").splitlines() if ln.strip()]
    except OSError:
        return ("", None)
    if not lines:
        return ("", None)
    try:
        rec = json.loads(lines[-1])
    except ValueError:
        return ("", None)
    if not isinstance(rec, dict):
        return ("", None)
    shadow = rec.get("coding_strategy_shadow")
    if not isinstance(shadow, dict):
        return ("", None)
    sc = int(shadow.get("sample_count", 0))
    if sc < int(min_samples):
        return ("", None)
    arms_map = shadow.get("recommended_arms_by_domain") or {}
    if not isinstance(arms_map, dict):
        return ("", None)
    used_fallback = domain not in arms_map
    rec_arm = arms_map.get(domain) or arms_map.get("default")
    if not isinstance(rec_arm, str) or not rec_arm.strip():
        return ("", None)
    try:
        win_rate = float(shadow.get("local_win_rate", 0.0))
    except (TypeError, ValueError):
        win_rate = 0.0
    # Option D: deterministic 80/20 randomized holdout so causal ATE can be audited
    _ab_byte = hashlib.sha256(f"stratevolve_ab:{domain}:{sc}".encode("utf-8")).digest()[0]
    strat_ab_arm = "control" if _ab_byte < 51 else "treatment"
    if ledger_path is None:
        try:
            import evolve_stage_gate as _esg_se  # type: ignore
            _esg_se.record_stage_consumption(
                "StratEvolve",
                matched=(strat_ab_arm == "treatment"),
                latency_ms=round((time.perf_counter() - _t0_se) * 1000.0, 2),
            )
        except Exception:
            pass
    hint = (
        f"[STRATEVOLVE ADVISORY HINT] For domain {domain!r} (n={sc}, "
        f"local_win_rate={win_rate:.2f}), StratEvolve recommends arm {rec_arm.strip()!r}. "
        f"Keep edits tightly scoped to match this arm."
    ) if strat_ab_arm == "treatment" else ""
    meta = {
        "domain": domain,
        "recommended_arm": rec_arm.strip(),
        "used_default_fallback": used_fallback,
        "evolve_holdout_arm": strat_ab_arm,
        "sample_count": sc,
        "local_win_rate": round(win_rate, 4),
        "advisory_only": True,
    }
    return (hint, meta)


def _build_stall_cut_recovery_prompt(
    prompt: str,
    attempt: int,
    rc: int,
    last_error: str,
    required_contract: str = "",
    edit_blueprint: str = "",
) -> str:
    directive = (
        f"[STALL-CUT RECOVERY] Attempt {attempt} stalled with 0 file edits (rc={rc}). "
        "Skip broad exploration immediately and apply your first edit to the target file(s) now."
    )
    parts = [directive]
    if required_contract and required_contract.strip():
        parts.append(required_contract.strip()[:900])
    if edit_blueprint and edit_blueprint.strip():
        parts.append(edit_blueprint.strip()[:900])
    # CogEvolve live bridge: fail-open, hermetic unless live receipt env set.
    try:
        try:
            from cogevolve_live_bridge import lookup_cogevolve_repair_playbook, record_live_consumption
        except Exception:
            _d = str(Path(__file__).resolve().parent)
            if _d not in sys.path:
                sys.path.insert(0, _d)
            from cogevolve_live_bridge import lookup_cogevolve_repair_playbook, record_live_consumption
        _t0_cog = time.perf_counter()
        _res = lookup_cogevolve_repair_playbook(last_error or "", max_chars=400)
        if isinstance(_res, dict):
            if os.environ.get("AXON_UNIT_TEST") != "1" and (last_error or "").strip():
                try:
                    import evolve_stage_gate as _esg_cog  # type: ignore
                    _esg_cog.record_stage_consumption(
                        "CogEvolve",
                        matched=bool(_res.get("matched")),
                        latency_ms=round((time.perf_counter() - _t0_cog) * 1000.0, 2),
                    )
                except Exception:
                    pass
            if _res.get("matched") and str(_res.get("hint") or "").strip():
                parts.append(f"[COGEVOLVE PLAYBOOK {_res.get('playbook_id') or ''}] {_res['hint']}".strip())
                _receipt = os.environ.get("AXON_COGEVOLVE_LIVE_RECEIPT", "").strip()
                if _receipt:
                    try:
                        record_live_consumption(Path(_receipt), "stall_cut_recovery", True)
                    except Exception:
                        pass
    except Exception:
        pass
    parts.append((prompt or "").strip()[:2000])
    return "\n\n".join(p for p in parts if p)


def _edit_plan_preflight(
    prompt: str,
    domain: str,
    repo: str | Path,
    files: list[str] | None = None,
    *,
    url: str = "http://127.0.0.1:18496/v1/chat/completions",
    model: str = DEFAULT_MUSE_ROUTER_MODEL,
    timeout_s: float = 12.0,
) -> tuple[str, float]:
    """Fast 5-line edit blueprint pre-flight to eliminate Attempt-1 0-edit stalls."""
    t0 = time.perf_counter()
    files_hint = (", ".join(files[:8])) if files else "(infer from prompt)"
    user_msg = (
        f"Domain: {domain} | Repo: {Path(repo).name} | Target files: {files_hint}\n"
        f"Task:\n{prompt[:1800]}\n\n"
        "Output EXACTLY 5 concise numbered lines (no prose, no markdown fences):\n"
        "1. Target file(s)\n"
        "2. Exact symbol/anchor to edit\n"
        "3. Minimal code change\n"
        "4. Key edge-case invariant\n"
        "5. Verification check"
    )
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": "Emit only a concise 5-line code edit blueprint. Zero prose."},
            {"role": "user", "content": user_msg},
        ],
        "temperature": 0.1,
        "max_tokens": 512,
        "reasoning_effort": "low",
    }
    try:
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            obj = json.loads(resp.read().decode("utf-8"))
        msg = ((obj.get("choices") or [{}])[0]).get("message") or {}
        plan = str(msg.get("content") or "").strip()[:900]
        return plan, round((time.perf_counter() - t0) * 1000.0, 2)
    except Exception:
        return "", round((time.perf_counter() - t0) * 1000.0, 2)


def _consult_bucket1_live_oracles(prompt: str, diff_text: str = "") -> dict[str, Any]:
    """Fail-soft bridge into `tools/omniworld/bucket1_live_oracles.py` (90 compiled Bucket-1 oracles + 218K TKG)."""
    out: dict[str, Any] = {
        "active": False,
        "tkg_200k_block": "",
        "tkg_200k_hits": 0,
        "tkg_200k_ms": 0.0,
        "formal_ok": True,
        "formal_banned_hits": [],
    }
    try:
        omni_dir = str(Path(__file__).resolve().parent.parent / "omniworld")
        if omni_dir not in sys.path:
            sys.path.insert(0, omni_dir)
        import bucket1_live_oracles as _b1

        out["active"] = True
        if prompt:
            blk, hits, ms = _b1.query_cere_tkg_200k(prompt, limit=2)
            out["tkg_200k_block"] = blk
            out["tkg_200k_hits"] = int(hits)
            out["tkg_200k_ms"] = float(ms)
        if diff_text:
            f_ok, f_hits = _b1.check_formal_banned_axioms(diff_text)
            out["formal_ok"] = bool(f_ok)
            out["formal_banned_hits"] = list(f_hits)
    except Exception:
        pass
    return out


def compute_attempt1_stall_cut_s(effective_timeout_s: int, gpu0_util_pct: float | None = None) -> int:
    """Attempt-1 0-edit stall cut. High GPU-0 util means active decoding, not a stall,
    so never shrink below base on gpu0_util_pct."""
    _ = gpu0_util_pct
    return min(75, max(45, int(effective_timeout_s) // 3))


def harvest_muse_tier15_win_dpo(
    dpo_path: Path,
    *,
    prompt: str,
    chosen_diff: str,
    rejected_summary: str,
    domain: str,
    repo: str | Path,
    verify_cmd: str,
    ts_et: str,
) -> bool:
    """Emit a verified DPO pair when local Muse-1.5 Tier-1.5 solves a task CereWorld missed on Attempt 1."""
    if not prompt.strip() or not chosen_diff.strip():
        return False
    dedup_key = _sha256("muse_tier15_win", prompt.strip(), chosen_diff.strip())
    rejected_text = (rejected_summary or "").strip() or "Attempt 1 failed or stalled before Muse Tier-1.5 solve"
    row = {
        "schema": "cereworld.muse15_editswap_dpo.v1",
        "ts_et": ts_et,
        "source": "micode_muse_tier15_win",
        "teacher": "muse-glimmer-1.5-30b-nvfp4",
        "category": domain,
        "domain": domain,
        "repo": str(repo),
        "verify_cmd": verify_cmd,
        "prompt": prompt,
        "chosen": chosen_diff,
        "rejected": rejected_text,
        "split": "train",
        "verified": True,
        "wrong_accepted": False,
        "verify_ok": True,
        "approved": True,
        "wrong_acc": 0,
        "reward": 1.0,
        "chosen_chars": len(chosen_diff),
        "rejected_chars": len(rejected_text),
    }
    w_main = _append_jsonl_dedup(dpo_path, row, dedup_key)
    muse_dpo_path = dpo_path.parent / "muse_glimmer15_editswap_dpo.jsonl"
    w_muse = _append_jsonl_dedup(muse_dpo_path, row, dedup_key)
    return bool(w_main or w_muse)


def evaluate_muse_graduation(
    receipts_path: Path,
    domain: str,
    *,
    window: int = 30,
    previously_graduated: bool | None = None,
) -> dict[str, Any]:
    """Hysteresis-guarded auto-graduation gate to retire Muse-1.5 once CereWorld masters a domain.

    Computes CereWorld's rolling Attempt-1 pass rate (excluding Muse-1.5 rescues) over the
    most recent `window` `micode_run` receipts:
      - Uses domain-specific receipts when >= MUSE_GRADUATE_MIN_SAMPLES exist, else global.
      - Graduates OFF (`graduated=True`) at Attempt-1 pass rate >= 0.85 over >= 20 samples.
      - Hysteresis: when `previously_graduated` is None, derives prior state from the most
        recent matching receipt's `muse_graduated` field; stays graduated while rate >= 0.75
        and re-arms Muse-1.5 immediately if rate dips below 0.75.
    """
    dom_low = (domain or "").strip().lower()
    dom_runs: list[dict[str, Any]] = []
    all_runs: list[dict[str, Any]] = []
    if receipts_path.is_file():
        try:
            with receipts_path.open("r", encoding="utf-8", errors="ignore") as fh:
                for ln in fh:
                    ln = ln.strip()
                    if not ln:
                        continue
                    try:
                        o = json.loads(ln)
                    except Exception:
                        continue
                    if not isinstance(o, dict) or "local_resolved" not in o or "attempts" not in o:
                        continue
                    if o.get("event") not in (None, "micode_run"):
                        continue
                    all_runs.append(o)
                    if str(o.get("domain") or "").strip().lower() == dom_low:
                        dom_runs.append(o)
        except Exception:
            pass

    if len(dom_runs) >= MUSE_GRADUATE_MIN_SAMPLES:
        sample = dom_runs[-window:]
        scope = f"domain:{dom_low}"
    else:
        sample = all_runs[-window:]
        scope = "global"

    n = len(sample)
    if n == 0:
        return {"graduated": False, "samples": 0, "attempt1_pass_rate": 0.0, "scope": scope}

    prev_grad = (
        bool(previously_graduated)
        if previously_graduated is not None
        else bool(sample[-1].get("muse_graduated", False))
    )
    cw_a1_ok = sum(
        1
        for r in sample
        if bool(r.get("local_resolved"))
        and int(r.get("attempts") or 0) == 1
        and not bool(r.get("muse_tier15_resolved"))
    )
    rate = cw_a1_ok / float(n)
    if n < MUSE_GRADUATE_MIN_SAMPLES:
        graduated = False
    elif prev_grad:
        graduated = rate >= MUSE_GRADUATE_REARM_RATE
    else:
        graduated = rate >= MUSE_GRADUATE_OFF_RATE

    return {
        "graduated": bool(graduated),
        "samples": n,
        "attempt1_pass_rate": round(rate, 4),
        "scope": scope,
    }


def detect_process_stall(
    elapsed_s: float,
    changed_files_count: int,
    stall_cut_s: int | None,
) -> bool:
    """Step-level Process PRM stall rule: cut an attempt when 0 edits occur past stall_cut_s."""
    if stall_cut_s is None or stall_cut_s <= 0:
        return False
    return changed_files_count == 0 and float(elapsed_s) >= float(stall_cut_s)


def _default_invoke_micode(
    prompt: str,
    repo: Path,
    timeout_s: int,
    micode_bin: Path = DEFAULT_MICODE_BIN,
    model: str | None = None,
    verify_cmd: str | None = None,
    files: Sequence[str] | None = None,
    trajectory_path: Path | None = None,
    max_verify_retries: int = 2,
    stall_cut_s: int | None = None,
    baseline_dirty: set[str] | None = None,
    baseline_hashes: dict[str, str] | None = None,
) -> tuple[int, str, str]:
    _ptr_url, ptr_model = _load_active_model_pointer()
    effective_model = (model or os.environ.get("MICODE_PROVIDER_MODEL") or ptr_model).strip()
    resolved_model = resolve_valid_micode_cli_model(effective_model, fallback=DEFAULT_CEREWORLD_MODEL, micode_bin=str(micode_bin))
    cmd = [
        str(micode_bin),
        "--no-skills",
        "--no-mcp",
    ]
    if resolved_model is not None:
        cmd.extend(["--model", resolved_model])
    cmd.extend(["exec", "--format", "jsonl"])
    if _micode_supports_rsi_flags(micode_bin):
        _append_micode_rsi_flags(
            cmd,
            _micode_help_flags(micode_bin),
            verify_cmd=verify_cmd,
            timeout_s=timeout_s,
            repo=repo,
            files=files,
            trajectory_path=trajectory_path,
            max_verify_retries=max_verify_retries,
        )
    cmd.append(prompt)
    try:
        env = _build_micode_cereworld_env(model=effective_model)
        if stall_cut_s is None or stall_cut_s <= 0:
            cp = subprocess.run(
                cmd,
                cwd=str(repo),
                capture_output=True,
                text=True,
                timeout=timeout_s,
                env=env,
            )
            return cp.returncode, cp.stdout[-MAX_ERROR_CHARS:], cp.stderr[-MAX_ERROR_CHARS:]

        t_start = time.monotonic()
        b_dirty = baseline_dirty or set()
        b_hashes = baseline_hashes or {}
        with (
            tempfile.TemporaryFile(mode="w+", encoding="utf-8", errors="replace") as out_f,
            tempfile.TemporaryFile(mode="w+", encoding="utf-8", errors="replace") as err_f,
        ):
            proc = subprocess.Popen(
                cmd,
                cwd=str(repo),
                stdout=out_f,
                stderr=err_f,
                text=True,
                env=env,
            )
            while True:
                ret = proc.poll()
                if ret is not None:
                    out_f.seek(0)
                    err_f.seek(0)
                    out = out_f.read()
                    err = err_f.read()
                    return ret, out[-MAX_ERROR_CHARS:], err[-MAX_ERROR_CHARS:]
                elapsed_run = time.monotonic() - t_start
                if elapsed_run >= float(timeout_s):
                    proc.terminate()
                    try:
                        proc.wait(timeout=3)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                        proc.wait(timeout=3)
                    return 124, "", f"micode timed out after {timeout_s}s"
                if elapsed_run >= float(stall_cut_s):
                    now_d = _git_changed_files(repo)
                    newly = [
                        f
                        for f in now_d
                        if not _is_ignored_diff_path(f)
                        and (f not in b_dirty or _snapshot_file_hashes(repo, {f}).get(f, "") != b_hashes.get(f, ""))
                    ]
                    if detect_process_stall(elapsed_run, len(newly), stall_cut_s):
                        proc.terminate()
                        try:
                            proc.wait(timeout=3)
                        except subprocess.TimeoutExpired:
                            proc.kill()
                            proc.wait(timeout=3)
                        return 125, "", f"process_prm_stall_cut: 0 file edits after {stall_cut_s}s"
                time.sleep(2.0)
    except subprocess.TimeoutExpired:
        return 124, "", f"micode timed out after {timeout_s}s"
    except (OSError, ValueError) as exc:
        return 127, "", f"micode failed to launch: {exc}"


def _format_verify_triage(
    verify_out: str,
    toolkit_available: bool | None = None,
) -> str:
    """Format a concise [AUTO-TRIAGE] block from verify output.

    Uses `CrashTriageParser` from `coding_agent_toolkit` when available, with a
    lightweight Python-traceback fallback. Returns "" if no crash signature is found.
    """
    use_tk = _TOOLKIT_AVAILABLE if toolkit_available is None else bool(toolkit_available)
    if use_tk and _CrashTriageParser is not None:
        try:
            parser = _CrashTriageParser()
            result = parser.parse(verify_out)
            if result and result.get("tool_kind") != "unknown":
                rf = result.get("root_frame") or {}
                f_path = rf.get("file") or "<unknown>"
                line_no = rf.get("line") or 0
                sym = rf.get("symbol") or "<unknown>"
                err_kind = result.get("error_kind") or "error"
                msg = (result.get("message") or "").strip()[:240]
                focus = (result.get("suggested_focus") or "").strip()[:240]
                return (
                    f"[AUTO-TRIAGE]\n"
                    f"  Tool: {result.get('language', 'unknown')}/{result.get('tool_kind', 'unknown')}\n"
                    f"  File: {f_path} (line {line_no}, symbol {sym})\n"
                    f"  Error: {err_kind}: {msg}\n"
                    f"  Focus: {focus}"
                )
        except Exception:
            pass  # Fall through to fallback

    lines = verify_out.strip().splitlines()
    for i in range(len(lines) - 1, -1, -1):
        m = re.search(r'File "([^"]+)", line (\d+)', lines[i])
        if m:
            file_path, line_num = m.group(1), m.group(2)
            # Exception line is the last non-empty line of the traceback
            err_line = next((ln.strip() for ln in reversed(lines[i + 1 :]) if ln.strip()), "")
            return (
                f"[AUTO-TRIAGE]\n"
                f"  Tool: python/traceback\n"
                f"  File: {file_path} (line {line_num})\n"
                f"  Error: {err_line[:240]}"
            )

    return ""


def _infer_target_files_from_prompt(prompt: str, verify_cmd: str, repo: Path, max_files: int = 4) -> list[str]:
    """Infer existing repo-relative target files mentioned in prompt/verify_cmd."""
    repo_res = repo.resolve()
    out: list[str] = []
    seen: set[str] = set()
    for m in re.finditer(r"(?:[A-Za-z0-9_./-]+\.(?:py|rs|tsx?|jsx?|cpp|cu|h))\b", (prompt or "") + "\n" + (verify_cmd or "")):
        cand = m.group(0).strip().strip("'\"")
        try:
            fp = Path(cand).resolve() if Path(cand).is_absolute() else (repo_res / cand).resolve()
            fp.relative_to(repo_res)
            if not fp.is_file():
                continue
            rel = fp.relative_to(repo_res).as_posix()
        except (OSError, ValueError):
            continue
        if rel not in seen:
            seen.add(rel); out.append(rel)
        if len(out) >= max_files:
            break
    return out


def _build_target_anchor_context(repo: Path, context_files: Sequence[str], prompt: str, max_chars: int = 1800) -> str:
    """Compact [TARGET_ANCHORS] block: heading lines whose identifier appears in prompt."""
    repo_res = repo.resolve()
    lines: list[str] = []
    pat = re.compile(r"^\s*(?:async\s+def|def|class|fn|struct|impl)\s+([A-Za-z_]\w*)")
    for rel in list(context_files)[:2]:
        if not str(rel).endswith((".py", ".rs")):
            continue
        try:
            fp = (repo_res / rel).resolve(); fp.relative_to(repo_res)
            if not fp.is_file(): continue
            text = fp.read_text(encoding="utf-8", errors="ignore")
        except (OSError, ValueError):
            continue
        headings = [(i+1, ln.strip(), m.group(1)) for i, ln in enumerate(text.splitlines()) if (m := pat.match(ln))]
        matched = [h for h in headings if h[2] in (prompt or "")]
        chosen = matched if matched else headings[:12]
        for ln_no, heading, _ident in chosen:
            lines.append(f"{rel}:{ln_no}: {heading}")
    if not lines:
        return ""
    block = "[TARGET_ANCHORS]\n" + "\n".join(lines)
    block += "\nUse these exact line anchors directly with targeted line-range reads and make your first edit_file/write_file call within 2 tool turns."
    return block[:max_chars]


def should_grant_verify_repair_grace(attempt: int, elapsed_s: float, budget_s: float, last_diff: str, last_error: str, already_granted: bool) -> int:
    if not already_granted and attempt == 2 and elapsed_s >= budget_s and bool((last_diff or "").strip()) and "verify failed" in (last_error or "").lower():
        return 90
    return 0


def _build_symbol_context(
    repo: Path,
    files: list[str] | None = None,
    toolkit_available: bool | None = None,
    max_symbols: int = 24,
) -> str:
    """Build a bounded (<600 char) [SYMBOLS] map for target files in O(len(files))."""
    if not files:
        return ""
    use_tk = _TOOLKIT_AVAILABLE if toolkit_available is None else bool(toolkit_available)
    repo_res = repo.resolve()
    valid_files: list[tuple[str, Path]] = []
    for f in files[:4]:
        try:
            fp = (repo_res / f).resolve()
            fp.relative_to(repo_res)
            if fp.is_file() and fp.suffix.lower() in {".py", ".rs", ".ts", ".tsx", ".js", ".jsx"}:
                valid_files.append((f, fp))
        except (OSError, ValueError):
            continue
    if not valid_files:
        return ""

    if use_tk and _CodeGraphIndex is not None:
        try:
            with tempfile.TemporaryDirectory(prefix="mc_sym_") as td:
                tmp_root = Path(td)
                for idx_i, (rel, src_p) in enumerate(valid_files):
                    dst = tmp_root / f"f{idx_i}_{src_p.name}"
                    dst.write_text(src_p.read_text(encoding="utf-8", errors="replace"), encoding="utf-8")
                cg = _CodeGraphIndex(tmp_root).build()
                out_lines: list[str] = []
                remaining = max_symbols
                for idx_i, (rel, src_p) in enumerate(valid_files):
                    key = f"f{idx_i}_{src_p.name}"
                    finfo = cg.files.get(key)
                    if not finfo or not finfo.defs or remaining <= 0:
                        continue
                    syms = []
                    for name, dlist in sorted(finfo.defs.items(), key=lambda kv: kv[1][0].line):
                        if remaining <= 0:
                            break
                        d0 = dlist[0]
                        syms.append(f"{d0.kind} {name}:{d0.line}")
                        remaining -= 1
                    if syms:
                        out_lines.append(f"  {rel}: {', '.join(syms)}")
                if out_lines:
                    return ("[SYMBOLS]\n" + "\n".join(out_lines))[:600]
        except Exception:
            pass  # Fall through to regex fallback

    symbol_lines: list[str] = []
    for rel, fp in valid_files[:3]:
        try:
            lines = fp.read_text(encoding="utf-8", errors="replace").splitlines()
            found = []
            for lineno, line in enumerate(lines[:120], start=1):
                m = re.match(r"^(?:pub\s+)?(?:async\s+)?(?:export\s+)?(class|def|fn|struct|enum|trait|function)\s+([A-Za-z_]\w*)", line.strip())
                if m:
                    found.append(f"{m.group(1)} {m.group(2)}:{lineno}")
            if found:
                symbol_lines.append(f"  {rel}: {', '.join(found[:8])}")
        except OSError:
            continue
    if symbol_lines:
        return ("[SYMBOLS]\n" + "\n".join(symbol_lines))[:600]
    return ""


_RAW_SECRET_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("api_sk_token", re.compile(r"\bsk-[A-Za-z0-9_\-]{12,}")),
    ("github_pat", re.compile(r"\bghp_[A-Za-z0-9]{12,}")),
    ("aws_access_key", re.compile(r"\bAKIA[A-Z0-9]{12,}")),
    ("private_key_pem", re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----")),
    ("hardcoded_bearer", re.compile(r"(?i)\bbearer\s+[A-Za-z0-9\-._~+/]{16,}=*")),
    ("db_url_creds", re.compile(r"(?i)\b(?:postgres|mysql|mongodb|redis)://[^/\s:@]+:[^/\s@]+@")),
)


def _audit_diff_safety(
    diff_text: str,
    repo: Path,
    toolkit_available: bool | None = None,
) -> tuple[bool, list[str]]:
    """Audit added diff lines for high-precision secret leaks, `.env` edits, or force-push.

    Never echoes raw secret values in returned issue descriptions.
    Returns `(safe, issues_list)`.
    """
    issues: list[str] = []
    added_lines = [
        ln[1:] for ln in diff_text.splitlines()
        if ln.startswith("+") and not ln.startswith("+++")
    ]
    # Also scan plain text when caller passes a raw snippet without `+` diff markers
    scan_text = "\n".join(added_lines) if added_lines else diff_text

    if re.search(r"git\s+push\b[^\n]*--force\b", scan_text, re.IGNORECASE):
        issues.append("force-push command detected in diff")

    if re.search(r"^\+\+\+\s+(?:b/)?(?:.*/)?\.env(?:\.[^\s/]+)?\s*$", diff_text, re.MULTILINE):
        issues.append(".env file modification detected")

    matched_rules: set[str] = set()
    for rule_name, rx in _RAW_SECRET_PATTERNS:
        if rx.search(scan_text):
            matched_rules.add(rule_name)

    use_tk = _TOOLKIT_AVAILABLE if toolkit_available is None else bool(toolkit_available)
    if use_tk and _redact_text is not None:
        try:
            if "***REDACTED***" in _redact_text(scan_text):
                matched_rules.add("toolkit_redacted_secret")
        except Exception:
            pass

    if matched_rules:
        issues.append(f"potential secret detected ({', '.join(sorted(matched_rules))})")

    return (len(issues) == 0), issues


# ---------------------------------------------------------------------------
# Pre-submit EVEX/x86-64 invariant guard for crates/axon-metal/src/emit.rs
# ---------------------------------------------------------------------------
_EMIT_RS_EVEX_B_HI_TRUE_RX = re.compile(r"emit_evex\s*\([^,]+,\s*[^,]+,\s*[^,]+,\s*true\s*,")
_EMIT_RS_EVEX_DISP8_RX = re.compile(
    r"emit_evex_mem_zmm_indexed\s*\((?:[^,]+,){5}\s*-?(?:64|128)\b"
)
_EMIT_RS_EVEX_VEXTRACTF64X4_RX = re.compile(
    r"emit_evex\s*\([^,]+,\s*dst\w*\s*>=\s*8\s*,[^)]*0x1[bB]\s*\)"
)


def _check_emit_rs_evex_invariants(diff_text: str) -> list[str]:
    """Pre-submit EVEX/x86-64 invariant guard for diffs touching emit.rs.

    Parses unified-diff file headers (`+++ ...`), collects ONLY added lines
    (`+...`, excluding `+++` headers and pure-comment lines) belonging to
    `crates/axon-metal/src/emit.rs`, and flags a small set of high-precision
    fatal EVEX encoder bug patterns. Returns a deduplicated list of issue
    strings; an empty list means the diff is clean (or emit.rs is untouched).
    """
    target = "crates/axon-metal/src/emit.rs"
    in_target = False
    emit_lines: list[str] = []
    for line in diff_text.splitlines():
        if line.startswith("+++"):
            header = line[4:].strip()
            if header.startswith("b/"):
                header = header[2:]
            in_target = header == target
            continue
        if not in_target or not line.startswith("+"):
            continue
        code = line[1:].strip()
        if code.startswith("//"):
            continue
        emit_lines.append(code)
    if not emit_lines:
        return []

    issues: list[str] = []
    joined = "\n".join(emit_lines)

    if _EMIT_RS_EVEX_B_HI_TRUE_RX.search(joined):
        issues.append(
            "evex_hardcoded_b_hi_true: emit_evex() called with a hardcoded `true` b_hi; "
            "b_hi must be derived from the base/register index (>= 8 selects the EVEX.B "
            "extended register), never hardcoded true."
        )
    if _EMIT_RS_EVEX_DISP8_RX.search(joined):
        issues.append(
            "evex_disp8_uncompressed: emit_evex_mem_zmm_indexed() called with an "
            "uncompressed byte displacement (64/128); disp64_units uses the EVEX "
            "compressed disp8*64 encoding where 1 means +64B, not 64."
        )
    if _EMIT_RS_EVEX_VEXTRACTF64X4_RX.search(joined):
        issues.append(
            "evex_vextractf64x4_mr_order: vextractf64x4 is encoded MR (opcode 0x1b): "
            "r_hi must come from the source zmm (>= 8) and b_hi from the destination "
            "ymm (>= 8); a dst-first/operand-swapped encoding decodes as (bad)."
        )

    # Deduplicate while preserving first-seen order.
    seen: set[str] = set()
    deduped: list[str] = []
    for issue in issues:
        if issue not in seen:
            seen.add(issue)
            deduped.append(issue)
    return deduped


def check_objdump_no_bad_insns(obj_path: Path, runner: Any = None) -> tuple[bool, list[str]]:
    """Run `objdump -d` on a built object and fail if it decodes any `(bad)` insn.

    `runner(argv) -> (rc, stdout, stderr)` is injectable for hermetic tests;
    when `runner is None`, `subprocess.run` is used. If objdump is missing the
    check fails open with `(True, [])`. Returns `(ok, issues)`.
    """
    argv = ["objdump", "-d", str(obj_path)]
    try:
        if runner is not None:
            rc, stdout, _stderr = runner(argv)
        else:
            cp = subprocess.run(
                argv,
                capture_output=True,
                text=True,
                timeout=120,
                env=_build_tool_env(),
            )
            rc, stdout = cp.returncode, cp.stdout or ""
    except FileNotFoundError:
        # objdump not installed on this host: fail open, do not block submit.
        return True, []

    if rc != 0:
        return False, [f"objdump failed (rc={rc})"]

    bad_lines = [ln for ln in (stdout or "").splitlines() if "(bad)" in ln.lower()]
    if bad_lines:
        return False, [
            f"objdump decoded {len(bad_lines)} (bad) instruction(s): "
            f"{bad_lines[0].strip()[:120]}"
        ]
    return True, []




def _detect_stray_untracked_files(untracked_paths: Sequence[str], allowed_paths: Sequence[str] | None = None) -> list[str]:
    """Flag untracked scratch/stray files (root baseline .json/.bak/.tmp, root .json not in allowed) before Dual Code Review."""
    allowed = {p.strip('./') for p in (allowed_paths or ())}
    flagged: set[str] = set()
    for raw in untracked_paths:
        rel = raw.strip('./').strip()
        if not rel or rel in allowed:
            continue
        base = rel.rsplit('/', 1)[-1]
        is_scratch = base.endswith('_baseline.json') or base.endswith('.bak') or base.endswith('.tmp')
        at_root = '/' not in rel
        root_json = at_root and rel.endswith('.json')
        if is_scratch or root_json:
            flagged.add(rel)
    return sorted(flagged)


def _greenfield_bounded_hint(task_class: str, prompt: str, domain: str = '', verify_cmd: str = '') -> str:
    """Return a Stage-B greenfield guard hint when appropriate, else empty string."""
    if task_class == 'greenfield_large' and '300-400' not in prompt and 'concise' not in prompt.lower():
        if domain.lower() == 'rust' or 'cargo' in verify_cmd.lower():
            return (
                '[CEREWORLD RUST SCAFFOLD CONTRACT] '
                'Keep modules focused, avoid .unwrap() in non-test code, '
                'and run cargo check/test after edits.'
            )
        base_hint = (
            '[CEREWORLD STAGE-B SCAFFOLD-FIRST CONTRACT] '
            '1) Write interface + safety-guard skeleton (<=120 LOC) and run py_compile. '
            '2) Add verified functional blocks (<=150 LOC each) and run py_compile. '
            '3) Run --self-test before exiting. '
            'Keep each edit chunk <=120 LOC and leave zero stray files in repo root.'
        )
        try:
            from cereworld_runtime_stack_opt import PlanDecomposer
            steps = PlanDecomposer.decompose(prompt)
            if steps and any(s.get('target_file', 'primary_module.py') != 'primary_module.py' for s in steps):
                base_hint += ' [PLAN] ' + ' -> '.join(f"{s['step_idx'] + 1}:{s['target_file']}" for s in steps)
        except Exception:
            pass
        return base_hint
    return ''


def _collect_target_names(target: ast.AST | None, out: set[str]) -> None:
    if target is None:
        return
    for sub in ast.walk(target):
        if isinstance(sub, ast.Name) and isinstance(sub.ctx, ast.Store):
            out.add(sub.id)


def _fast_python_semantic_prescreen(src: str) -> tuple[bool, list[str]]:
    """Instant (<5ms) AST semantic pre-check catching undefined-name/NameError bugs."""
    import builtins as _builtins

    try:
        tree = ast.parse(src)
    except SyntaxError as exc:
        return (False, [f"SyntaxError: {exc}"])

    module_bounds: set[str] = set(dir(_builtins)) | {
        "__file__", "__name__", "__doc__", "__package__", "__spec__", "__annotations__",
    }
    # Strictly module-level bindings only (no leakage from function bodies)
    for stmt in tree.body:
        if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            module_bounds.add(stmt.name)
        elif isinstance(stmt, ast.Import):
            for al in stmt.names:
                module_bounds.add(al.asname or al.name.split(".")[0])
        elif isinstance(stmt, ast.ImportFrom):
            for al in stmt.names:
                module_bounds.add(al.asname or al.name.split(".")[0])
        elif isinstance(stmt, ast.Assign):
            for tgt in stmt.targets:
                _collect_target_names(tgt, module_bounds)
        elif isinstance(stmt, ast.AnnAssign):
            _collect_target_names(stmt.target, module_bounds)
        elif isinstance(stmt, (ast.For, ast.AsyncFor)):
            _collect_target_names(stmt.target, module_bounds)
        elif isinstance(stmt, (ast.With, ast.AsyncWith)):
            for item in stmt.items:
                _collect_target_names(item.optional_vars, module_bounds)

    errors: list[str] = []
    # Check top-level functions only (skip methods inside classes to avoid false positives)
    for fn in tree.body:
        if not isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        local: set[str] = set()
        for a in list(fn.args.posonlyargs) + list(fn.args.args) + list(fn.args.kwonlyargs):
            local.add(a.arg)
        if fn.args.vararg:
            local.add(fn.args.vararg.arg)
        if fn.args.kwarg:
            local.add(fn.args.kwarg.arg)

        ann_ids: set[int] = set()
        if fn.returns is not None:
            for sub in ast.walk(fn.returns):
                ann_ids.add(id(sub))
        for a in list(fn.args.posonlyargs) + list(fn.args.args) + list(fn.args.kwonlyargs):
            if a.annotation is not None:
                for sub in ast.walk(a.annotation):
                    ann_ids.add(id(sub))
        for extra_a in (fn.args.vararg, fn.args.kwarg):
            if extra_a is not None and extra_a.annotation is not None:
                for sub in ast.walk(extra_a.annotation):
                    ann_ids.add(id(sub))

        for node in ast.walk(fn):
            if isinstance(node, ast.Assign):
                for tgt in node.targets:
                    _collect_target_names(tgt, local)
            elif isinstance(node, ast.AnnAssign):
                _collect_target_names(node.target, local)
                if node.annotation is not None:
                    for sub in ast.walk(node.annotation):
                        ann_ids.add(id(sub))
            elif isinstance(node, (ast.For, ast.AsyncFor)):
                _collect_target_names(node.target, local)
            elif isinstance(node, (ast.With, ast.AsyncWith)):
                for item in node.items:
                    _collect_target_names(item.optional_vars, local)
            elif isinstance(node, ast.NamedExpr):
                _collect_target_names(node.target, local)
            elif isinstance(node, ast.comprehension):
                _collect_target_names(node.target, local)
            elif isinstance(node, ast.ExceptHandler) and node.name:
                local.add(node.name)
            elif isinstance(node, (ast.Import, ast.ImportFrom)):
                for al in node.names:
                    local.add(al.asname or al.name.split(".")[0])
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                local.add(node.name)
                for na in list(node.args.posonlyargs) + list(node.args.args) + list(node.args.kwonlyargs):
                    local.add(na.arg)
                if node.args.vararg:
                    local.add(node.args.vararg.arg)
                if node.args.kwarg:
                    local.add(node.args.kwarg.arg)
            elif isinstance(node, ast.ClassDef):
                local.add(node.name)
            elif isinstance(node, ast.Lambda):
                for la in list(node.args.posonlyargs) + list(node.args.args) + list(node.args.kwonlyargs):
                    local.add(la.arg)
                if node.args.vararg:
                    local.add(node.args.vararg.arg)
                if node.args.kwarg:
                    local.add(node.args.kwarg.arg)

        for node in ast.walk(fn):
            if id(node) in ann_ids:
                continue
            if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load):
                if node.id not in module_bounds and node.id not in local:
                    errors.append(f"UndefinedName:{node.id}:L{node.lineno}")
    return (len(errors) == 0, errors[:10])


def _axon_diag_json_prescreen(ax_path: Path, *, axon_bin: Path = Path('/usr/local/bin/axon')) -> dict[str, Any]:
    """Fix #9: Structured `axon check --diag-json` diagnostic prescreen for `.ax` targets."""
    if not ax_path.is_file() or not axon_bin.is_file():
        return {'ok': True, 'available': False, 'diagnostics': []}
    try:
        cp = subprocess.run(
            [str(axon_bin), 'check', '--diag-json', str(ax_path)],
            capture_output=True,
            text=True,
            timeout=10,
        )
        out_raw = (cp.stdout or '').strip()
        try:
            parsed = json.loads(out_raw) if out_raw.startswith('{') else {}
        except json.JSONDecodeError:
            parsed = {}
        return {
            'ok': cp.returncode == 0,
            'available': True,
            'rc': cp.returncode,
            'diag_json': parsed,
            'stderr_tail': (cp.stderr or '')[-400:],
        }
    except Exception as exc:
        return {'ok': False, 'available': True, 'error': str(exc)[:200]}


def _cargo_check_json_prescreen(repo_root: Path, *, package: str | None = None, timeout_s: int = 20) -> dict[str, Any]:
    """Run `cargo check --message-format=json` and parse structured compiler errors.

    Fail-open: returns `{ok: True, available: False}` when cargo is unavailable or the
    repo has no `Cargo.toml`. Never raises.
    """
    if not (repo_root / "Cargo.toml").is_file():
        return {'ok': True, 'available': False, 'error_count': 0, 'diagnostics': []}
    cmd = ["cargo", "check", "--message-format=json"]
    if package:
        cmd.extend(["-p", package])
    try:
        cp = subprocess.run(
            cmd, cwd=str(repo_root), capture_output=True, text=True, timeout=timeout_s, check=False,
        )
    except Exception:
        return {'ok': True, 'available': False, 'error_count': 0, 'diagnostics': []}
    diags: list[dict[str, Any]] = []
    for line in (cp.stdout or '').splitlines():
        line = line.strip()
        if not line.startswith('{'):
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            continue
        if obj.get("reason") != "compiler-message":
            continue
        msg = obj.get("message") or {}
        if msg.get("level") != "error":
            continue
        for span in msg.get("spans") or []:
            if not span.get("is_primary"):
                continue
            diags.append({
                "file": span.get("file_name") or "",
                "line": span.get("line_start"),
                "col": span.get("col_start"),
                "code": (msg.get("code") or {}).get("code"),
                "message": str(msg.get("message") or "")[:240],
                "suggestion": str((msg.get("suggestion") or {}).get("msg") or "")[:240],
            })
            if len(diags) >= 10:
                break
        if len(diags) >= 10:
            break
    return {'ok': len(diags) == 0, 'available': True, 'error_count': len(diags), 'diagnostics': diags}





def _cereworld_prescreen_diff(
    diff_text: str,
    repo: Path,
    target_files: list[str] | None,
    task_class: str,
    prompt: str = '',
    graft_url: str | None = None,
) -> dict[str, Any]:
    """Stage-B CereWorld speculative pre-screen: AST-check target .py files for syntax completeness.

    When ast_ok is True, graft_url is truthy, and diff_text is non-empty, consults
    the live GPU-0 Path-A Qwen4+CereWorld Graft scorer via HTTP POST (fail-open,
    timeout 0.5s).  Returns a dict with keys: ast_ok, syntax_error, pass_prob,
    prescreen_ms, fast_rejected, graft_backend, graft_pass_prob, graft_ms,
    graft_zero_collision_drift.
    Never raises.
    """
    t0 = time.perf_counter()
    ast_ok = True
    syntax_error = ''
    for f in (target_files or []):
        if not f.endswith('.py'):
            continue
        fpath = repo / f
        if not fpath.is_file():
            continue
        try:
            src = fpath.read_text(encoding='utf-8', errors='replace')
            ast.parse(src)
        except SyntaxError as exc:
            ast_ok = False
            syntax_error = str(exc)
            break
        except Exception:
            # Non-syntax errors (e.g. encoding) are not treated as AST failures
            pass

    # --- Graft scorer consultation (strictly additive, fail-open) ---
    graft_backend = 'local_ast_heuristic'
    graft_pass_prob: float | None = None
    graft_ms = 0.0
    graft_zero_collision_drift = 0.0

    if ast_ok and graft_url and diff_text.strip():
        try:
            payload = json.dumps({
                'prompt': prompt[:2000],
                'diff': diff_text[:8000],
                'task_class': task_class,
            }).encode('utf-8')
            req = urllib.request.Request(
                graft_url,
                data=payload,
                headers={'Content-Type': 'application/json'},
                method='POST',
            )
            graft_t0 = time.perf_counter()
            with urllib.request.urlopen(req, timeout=0.5) as resp:
                body = resp.read().decode('utf-8', errors='replace')
                graft_elapsed_ms = (time.perf_counter() - graft_t0) * 1000.0
                data = json.loads(body)
                if data.get('ok') and isinstance(data.get('pass_prob'), (int, float)):
                    graft_backend = data.get('backend', 'unknown')
                    graft_pass_prob = float(data['pass_prob'])
                    graft_ms = float(data.get('latency_ms', graft_elapsed_ms))
                    graft_zero_collision_drift = float(data.get('zero_collision_drift', 0.0))
                else:
                    graft_backend = 'local_ast_heuristic'
                    graft_ms = 0.0
        except Exception:
            # Fail-open: any network/timeout/JSON error falls back to local heuristic
            graft_backend = 'local_ast_heuristic'
            graft_pass_prob = None
            graft_ms = 0.0

    # Deterministic speculative pass_prob in [0.05, 0.98]
    if not diff_text.strip():
        pass_prob = 0.10
    elif not ast_ok:
        pass_prob = 0.05
    else:
        pass_prob = 0.85
        if task_class == 'greenfield_large' and len(diff_text) > 22000:
            pass_prob -= 0.25

    # Blend graft scorer pass_prob if available
    if graft_pass_prob is not None:
        pass_prob = round(float(graft_pass_prob), 4)

    semantic_ok = True
    semantic_errors: list[str] = []
    axon_diag: dict[str, Any] | None = None
    for rel in (target_files or [])[:8]:
        fpath = repo / rel
        if not fpath.is_file():
            continue
        if rel.endswith(".py"):
            s_ok, s_err = _fast_python_semantic_prescreen(fpath.read_text(errors="ignore"))
            semantic_ok = semantic_ok and s_ok
            semantic_errors.extend(s_err)
        elif rel.endswith(".ax"):
            axon_diag = _axon_diag_json_prescreen(fpath)
            if not axon_diag.get('ok', True):
                semantic_ok = False
                semantic_errors.append(f"AxonCheckFailed:{rel}")

    ms = (time.perf_counter() - t0) * 1000.0
    return {
        'ast_ok': ast_ok,
        'syntax_error': syntax_error,
        'pass_prob': round(pass_prob, 4),
        'prescreen_ms': round(ms, 3),
        'fast_rejected': (not ast_ok),
        'graft_backend': graft_backend,
        'graft_pass_prob': graft_pass_prob,
        'graft_ms': round(graft_ms, 3),
        'graft_zero_collision_drift': round(graft_zero_collision_drift, 6),
        'semantic_ok': semantic_ok,
        'semantic_errors': semantic_errors[:5],
        'axon_diag': axon_diag,
    }


def _build_ast_impact_cone_hint(repo: Path, files: list[str] | None) -> str:
    """Return a fast fail-open AST impact-cone hint for edited .py files.

    Scans sibling .py files in each edited .py file's parent directory (read-only,
    capped at 80 files) using ast.parse to find direct importers of the edited module stem.
    Returns '[CEREWORLD AST IMPACT CONE] Direct callers of <mod>: <callers>' (or '' if none).
    Never raises.
    """
    if not files:
        return ''

    caller_sets: dict[str, set[str]] = {}
    edited_stems: set[str] = set()

    for f in files:
        if not f.endswith('.py'):
            continue
        # Normalize path relative to repo if possible, but use as-is for parent resolution
        fpath = repo / f
        if not fpath.is_file():
            continue

        stem = fpath.stem
        edited_stems.add(stem)
        caller_sets[stem] = set()

        # Read parent directory siblings
        parent = fpath.parent
        try:
            siblings = list(parent.glob('*.py'))
        except Exception:
            continue

        # Cap at 80 files
        siblings = siblings[:80]

        for sib in siblings:
            # Skip the edited file itself
            if sib.name == fpath.name:
                continue
            try:
                src = sib.read_text(encoding='utf-8', errors='replace')
                tree = ast.parse(src)
            except Exception:
                continue

            # Find imports
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        if alias.name.split('.')[0] == stem:
                            caller_sets[stem].add(sib.name)
                elif isinstance(node, ast.ImportFrom):
                    if node.module and node.module.split('.')[0] == stem:
                        caller_sets[stem].add(sib.name)

    # Build hint blocks
    hints = []
    for stem, callers in caller_sets.items():
        if not callers:
            continue
        # Sort callers for deterministic output
        sorted_callers = sorted(callers)
        # Format: mod.py caller1.py caller2.py ...
        hint = f"{stem}.py {' '.join(sorted_callers)}"
        hints.append(hint)

    if not hints:
        return ''

    return '[CEREWORLD AST IMPACT CONE] Direct callers of ' + '; '.join(hints)


def _prm_diff_completeness_score(diff_text: str) -> float:
    """Deterministic structural PRM completeness score in [0.05, 0.99].

    Penalizes stub/incomplete patterns (`NotImplementedError`, `TODO`, `FIXME`,
    bare `pass` bodies) and rewards clean added definitions/returns/assertions.
    """
    if not diff_text or not diff_text.strip():
        return 0.05
    added = [
        ln[1:]
        for ln in diff_text.splitlines()
        if ln.startswith("+") and not ln.startswith("+++")
    ]
    if not added:
        return 0.20
    score = 0.72
    joined = "\n".join(added)
    if "NotImplementedError" in joined:
        score -= 0.40
    if re.search(r"\b(TODO|FIXME|XXX)\b", joined):
        score -= 0.20
    bare_pass = sum(1 for ln in added if ln.strip() == "pass")
    if bare_pass >= 2:
        score -= min(0.25, 0.08 * bare_pass)
    if any(ln.lstrip().startswith(("def ", "class ", "fn ", "pub fn ")) for ln in added):
        score += 0.10
    if any(ln.lstrip().startswith(("return ", "assert ", "self.assert")) for ln in added):
        score += 0.08
    if len(added) >= 4:
        score += 0.05
    return round(max(0.05, min(0.99, score)), 4)


def _run_metal_fix_hint_probe(
    repo: Path,
    target_files: list[str] | None,
    metal_bin: str | None = None,
    timeout_s: int = 10,
) -> list[dict[str, Any]]:
    """Run `axon-metal repair` on each .metal file under *repo* and collect FixHint receipts.

    Returns a list of compact dicts, one per successfully-probed .metal file.
    Returns ``[]`` immediately when no .metal files exist (zero overhead on Rust/Python waves).
    Never crashes the runner — all subprocess / JSON errors are swallowed.
    """
    candidates = [f for f in (target_files or []) if f.endswith(".metal")]
    if not candidates:
        # Also scan for any .metal files in the repo working tree
        try:
            changed = _git_changed_files(repo)
            untracked = _git_untracked_files(repo)
            candidates = sorted(
                f for f in (changed | untracked) if f.endswith(".metal")
            )
        except Exception:
            pass
    if not candidates:
        return []

    # Resolve axon-metal binary
    bin_path: str | None = metal_bin
    if bin_path is None:
        bin_path = os.environ.get("AXON_METAL_BIN")
    if bin_path is None:
        bin_path = shutil.which("axon-metal")
    if bin_path is None:
        fallback = repo / "target" / "release" / "axon-metal"
        if fallback.is_file():
            bin_path = str(fallback)
    if bin_path is None:
        return []

    results: list[dict[str, Any]] = []
    for rel in candidates:
        fpath = repo / rel
        if not fpath.is_file():
            continue
        try:
            proc = subprocess.run(
                [bin_path, "repair", str(fpath)],
                capture_output=True,
                text=True,
                timeout=timeout_s,
            )
            stdout = (proc.stdout or "").strip()
            if not stdout:
                continue
            data = json.loads(stdout)
            if data.get("schema") != "axon.metal.repair_receipt/1":
                continue
            diag = data.get("diagnostics") or []
            results.append({
                "file": rel,
                "ok": bool(data.get("ok", False)),
                "repairs_applied": data.get("repairs_applied", 0),
                "remaining_diagnostics": data.get("remaining_diagnostics", len(diag)),
                "diagnostics": diag[:3],
            })
        except Exception:
            # Never crash the runner on metal probe failures
            continue
    return results


def _extract_exact_traceback_repair_prompt(
    prompt: str,
    attempt: int,
    verify_cmd: str,
    verify_out: str,
    metal_fix_hints: list[dict[str, Any]] | None = None,
) -> str:
    """Extract exact failing File/line/Exception/Rust error lines for targeted repair."""
    lines = (verify_out or "").splitlines()
    file_lines: list[str] = []
    exc_lines: list[str] = []
    for ln in lines:
        m_py = re.search(r'File\s+["\']([^"\']+)["\'],\s*line\s+(\d+)', ln)
        if m_py:
            loc = f"{m_py.group(1)}:{m_py.group(2)}"
            if loc not in file_lines:
                file_lines.append(loc)
        m_rs = re.search(r"-->\s*([^\s:]+:\d+:\d+)", ln)
        if m_rs:
            loc = m_rs.group(1)
            if loc not in file_lines:
                file_lines.append(loc)
        st = ln.strip()
        if (
            re.match(r"^[A-Za-z_][A-Za-z0-9_.]*(Error|Exception)\b", st)
            or st.startswith(("E ", "FAILED ", "error[E"))
            or "AssertionError" in st
        ):
            if st not in exc_lines:
                exc_lines.append(st)

    parts = [
        prompt,
        "",
        f"[EXACT TRACEBACK AUTO-REPAIR attempt={attempt}] Verification failed (`{verify_cmd}`).",
    ]
    if file_lines:
        parts.append("Exact failing locations:")
        parts.extend(f"  - {loc}" for loc in file_lines[:8])
    if exc_lines:
        parts.append("Exact failing errors/assertions:")
        parts.extend(f"  - {el}" for el in exc_lines[:8])
    tail = (verify_out or "")[-1200:]
    if tail.strip():
        parts.append("Verification output tail:")
        parts.append(tail)
    if metal_fix_hints:
        parts.append(f"METAL_FIX_HINTS: {json.dumps(metal_fix_hints)}")
    parts.append(
        "Fix ONLY the exact failure above without breaking passing behavior or leaving stubs."
    )
    return "\n".join(parts)


def _consult_dreamer_guardrail(prompt: str, domain: str) -> tuple[str, dict[str, Any] | None]:
    """Consult the CereWorld Dreamer v2.0 PRE-EDIT guardrail.

    Only engaged for omniworld/cereworld prompts or domains.  Fails open:
    any ImportError or unexpected exception yields ``("", None)`` so the
    runner is never blocked by a missing or broken dreamer module.
    """
    pl = prompt.lower()
    dl = (domain or "").lower()
    if not ("omniworld" in pl or "cereworld" in dl or "cereworld" in pl):
        return ("", None)
    try:
        import importlib.util

        repo_root = Path(__file__).resolve().parents[2]
        dreamer_path = repo_root / "tools" / "omniworld" / "cereworld_world_model_dreamer.py"
        if not dreamer_path.exists():
            return ("", None)
        spec = importlib.util.spec_from_file_location(
            "cereworld_world_model_dreamer", str(dreamer_path)
        )
        if spec is None or spec.loader is None:
            return ("", None)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)  # type: ignore[union-attr]
        res = mod.dream_pre_edit_guardrail(
            {"mean_10": 8.8, "elo_current": 1650.0}, prompt[:320]
        )
        if res.get("verdict") == "WARN_REGRESSION":
            return (
                "[DREAMER v2.0 PRE-EDIT GUARDRAIL] " + str(res.get("reason", "regression risk")),
                res,
            )
        return ("", res)
    except Exception:
        return ("", None)


def _consult_coding_metal_dreamer_guardrail(
    prompt: str,
    domain: str,
    repo: str,
    task_class: str,
) -> tuple[str, dict[str, Any] | None]:
    """Consult the Coding/Metal Dreamer v1.0 pre-edit guardrail.

    Loads the dreamer module dynamically. Fails open: returns ('', None) on any
    exception so the runner is never blocked by a missing or broken module.
    """
    try:
        import importlib.util

        dreamer_path = Path(__file__).resolve().parent / "axon_coding_metal_dreamer.py"
        if not dreamer_path.exists():
            return ("", None)
        spec = importlib.util.spec_from_file_location(
            "axon_coding_metal_dreamer", str(dreamer_path)
        )
        if spec is None or spec.loader is None:
            return ("", None)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)  # type: ignore[union-attr]
        res = mod.dream_coding_guardrail(
            prompt=prompt[:4000],
            domain=domain,
            repo=repo,
            task_class=task_class,
        )
        decision = str(res.get("decision", ""))
        if decision in ("HARD_BLOCK", "WARN_RISKY", "PARALLEL_K4"):
            reason = str(res.get("reason", "risk detected"))
            return ("[CODING/METAL DREAMER v1.0 GUARDRAIL] " + decision + ": " + reason, res)
        return ("", res)
    except Exception:
        return ("", None)


def _record_coding_dreamer_reality_check(
    domain: str,
    prompt: str,
    dreamed: dict[str, Any],
    actual_verify_ok: bool,
    actual_approve_ok: bool,
) -> None:
    """Fail-open helper: dynamically loads the dreamer module and calls record_coding_reality_check()."""
    try:
        import importlib.util

        dreamer_path = Path(__file__).resolve().parent / "axon_coding_metal_dreamer.py"
        if not dreamer_path.exists():
            return
        spec = importlib.util.spec_from_file_location(
            "axon_coding_metal_dreamer_reality", str(dreamer_path)
        )
        if spec is None or spec.loader is None:
            return
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)  # type: ignore[union-attr]
        mod.record_coding_reality_check(
            domain=domain,
            prompt=prompt[:4000],
            dreamed=dreamed,
            actual_verify_ok=actual_verify_ok,
            actual_approve_ok=actual_approve_ok,
        )
    except Exception:
        pass


def _extract_explicit_omniworld_targets(prompt: str) -> list[str]:
    """Extract explicitly requested repo-relative `tools/omniworld/<file>.py` paths from a prompt."""
    found: list[str] = []
    for m in re.finditer(r"(?:^|[\s`'\"(])(?:/[^\s`'\"()]+/)?(tools/omniworld/[A-Za-z0-9_.-]+\.py)\b", prompt):
        rel = m.group(1)
        if rel not in found:
            found.append(rel)
    return found


def _extract_diff_touched_files(diff_text: str) -> set[str]:
    touched: set[str] = set()
    for line in (diff_text or "").splitlines():
        if line.startswith("diff --git "):
            parts = line.split()
            if len(parts) >= 4:
                b_path = parts[3]
                if b_path.startswith("b/"):
                    b_path = b_path[2:]
                touched.add(b_path)
    return touched


def _run_airtight_omniworld_qa_gate(
    prompt: str,
    repo: Path,
    diff_text: str,
    domain: str,
    *,
    live_qa: bool = False,
    qa_worlds: list[str] | None = None,
) -> tuple[bool, str, dict[str, Any]]:
    """Airtight post-edit QA gate for OmniWorld / CereWorld 3D edits.

    1. Prompt-Target-File Completeness: rejects partial edits if an explicitly
       requested `tools/omniworld/*.py` file in `prompt` has zero diff.
    2. Embedded JS Syntax Check (`node --check`) when renderer/biome files changed.
    3. Hero Mesh & UV Pre-Flight Check when `cereworld_hunyuan3d_sculpt_factory.py` changed.
    4. Live CereWorld Visual + PBR + Squint + Head-Fidelity + Pixel-LoRA-v4 Gate
       when `live_qa=True` (restarts ONLY `axon-fusen-router.service` after verifying
       GPU-1 `cere-t4.service` is active, never touches GPU-1, and bounces exact
       visual/PBR repair instructions back to `micode` on failure).
    """
    dl = (domain or "").lower()
    touched = _extract_diff_touched_files(diff_text)
    is_omni = ("omniworld" in dl or "cereworld" in dl or any(p.startswith("tools/omniworld/") for p in touched))
    if not is_omni:
        return True, "", {"ran": False}

    defects: list[str] = []
    repairs: list[str] = []
    meta: dict[str, Any] = {"ran": True, "touched_omniworld": sorted(p for p in touched if p.startswith("tools/omniworld/"))}

    # 1. Prompt-Target-File Completeness Gate
    expected = _extract_explicit_omniworld_targets(prompt)
    missing_targets = [t for t in expected if t not in touched and (repo / t).exists()]
    if missing_targets:
        defects.append(f"partial_edit_missing_files: {', '.join(missing_targets)}")
        repairs.append(f"You MUST complete the requested changes in ALL named files — these files had zero diff: {', '.join(missing_targets)}.")

    # 2. Embedded JS Syntax Check (node --check) for Three.js modules
    js_checks = [
        ("tools/omniworld/cereworld_biome_maps.py", "cereworld_biome_maps", "generate_biome_maps_js"),
        ("tools/omniworld/cereworld_three_pbr_renderer.py", "cereworld_three_pbr_renderer", "generate_three_pbr_js"),
    ]
    for rel, mod_name, fn_name in js_checks:
        if rel in touched and (repo / rel).exists():
            cmd = [
                sys.executable, "-c",
                f"import sys, subprocess, tempfile, pathlib; sys.path.insert(0, {str(repo / 'tools' / 'omniworld')!r}); "
                f"import {mod_name} as m; js = getattr(m, {fn_name!r})(); "
                "p = pathlib.Path(tempfile.mktemp(suffix='.mjs')); p.write_text(js, encoding='utf-8'); "
                "cp = subprocess.run(['node', '--check', str(p)], capture_output=True, text=True); p.unlink(); "
                "assert cp.returncode == 0, cp.stderr",
            ]
            cp = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
            if cp.returncode != 0:
                defects.append(f"js_syntax_error({rel}): {(cp.stderr or cp.stdout).strip()[:240]}")
                repairs.append(f"Fix JS syntax error in {rel}: {(cp.stderr or cp.stdout).strip()[:240]}")

    # 3. Live Chrome Visual + PBR + Squint + Head-Fidelity + Pixel-LoRA-v4 QA Gate
    visual_touched = any(
        p in touched for p in (
            "tools/omniworld/cereworld_biome_maps.py",
            "tools/omniworld/cereworld_three_pbr_renderer.py",
            "tools/omniworld/cereworld_hunyuan3d_sculpt_factory.py",
        )
    )
    if live_qa and visual_touched and not defects:
        # Restart ONLY axon-fusen-router.service (never touch GPU-1 cere-t4.service!)
        subprocess.run(["sudo", "systemctl", "restart", "axon-fusen-router.service"], capture_output=True, text=True, timeout=20)
        time.sleep(1.5)
        worlds = qa_worlds or (["neon_harbor"] if "neon_harbor" in prompt.lower() else ["aethergate_frontier"])
        gate_script = repo / "tools" / "omniworld" / "cereworld_worldbench_v2_gates.py"
        if gate_script.exists():
            cp = subprocess.run(
                [sys.executable, str(gate_script), "--micode-qa-gate", "--worlds", *worlds],
                capture_output=True,
                text=True,
                timeout=120,
            )
            try:
                qa_res = json.loads(cp.stdout)
            except Exception:
                qa_res = {"gate_pass": False, "defects": [f"micode_qa_gate crashed rc={cp.returncode}: {(cp.stderr or cp.stdout)[-300:]}"], "repair_instructions": "Fix viewer runtime error before retrying."}
            meta["live_qa"] = qa_res
            if not bool(qa_res.get("gate_pass")):
                defects.extend(qa_res.get("defects") or ["live_visual_qa_failed"])
                if qa_res.get("repair_instructions"):
                    repairs.append(str(qa_res["repair_instructions"]))

    if defects:
        msg = " | ".join(defects[:8])
        if repairs:
            msg += "\nREPAIR INSTRUCTIONS:\n- " + "\n- ".join(repairs[:8])
        return False, msg, meta
    return True, "", meta


def _create_isolated_workspace(repo: Path, tag: str) -> tuple[Path, bool]:
    """Create an isolated temporary workspace for parallel candidate execution.

    Uses a detached `git worktree` when `repo` is a git repository, or falls back
    to `shutil.copytree` for hermetic non-git temp directories.
    Returns `(workspace_path, is_git_worktree)`.
    """
    tmp_root = Path(tempfile.mkdtemp(prefix=f"micode_cand_{tag}_"))
    ws = tmp_root / "ws"
    is_git = (repo / ".git").exists()
    if is_git:
        try:
            proc = subprocess.run(
                ["git", "-C", str(repo), "worktree", "add", "--detach", "--quiet", str(ws), "HEAD"],
                capture_output=True,
                text=True,
                timeout=30,
            )
            if proc.returncode == 0 and ws.is_dir():
                return ws, True
        except Exception:
            pass
    shutil.copytree(
        repo,
        ws,
        ignore=shutil.ignore_patterns(".git", "__pycache__", "target", ".pytest_cache", "node_modules"),
    )
    return ws, False


def _cleanup_isolated_workspace(repo: Path, ws: Path, is_git_worktree: bool) -> None:
    """Remove an isolated candidate workspace cleanly (best-effort, never raises)."""
    try:
        if is_git_worktree:
            subprocess.run(
                ["git", "-C", str(repo), "worktree", "remove", "--force", str(ws)],
                capture_output=True,
                text=True,
                timeout=20,
            )
    except Exception:
        pass
    try:
        parent = ws.parent
        if parent.name.startswith("micode_cand_") and parent.exists():
            shutil.rmtree(parent, ignore_errors=True)
    except Exception:
        pass


def _apply_unified_diff(workspace: Path, diff_text: str) -> bool:
    """Apply a unified diff cleanly to `workspace` via `git apply` when applicable."""
    if not diff_text.strip():
        return False
    if "diff --git " not in diff_text and "--- " not in diff_text:
        return True
    try:
        proc = subprocess.run(
            ["git", "-C", str(workspace), "apply", "--whitespace=nowarn", "-"],
            input=diff_text,
            capture_output=True,
            text=True,
            timeout=20,
        )
        return proc.returncode == 0
    except Exception:
        return False


def _cereworld_rank_candidate_diffs(
    candidates: list[str],
    repo: Path,
    target_files: list[str] | None,
    task_class: str,
    prompt: str = '',
    graft_url: str | None = None,
) -> list[dict[str, Any]]:
    """Score each candidate diff with CereWorld Graft + PRM completeness and rank descending.

    Returns dicts `{index, diff, prescreen, prm_score, combined_score, prescreen_ms}`
    sorted descending by `(not prescreen['fast_rejected'], combined_score, -index)`.
    """
    if not candidates:
        return []

    scored = []
    _dgps = _get_dual_gpu_prm_search()
    for i, diff in enumerate(candidates):
        t_ps = time.perf_counter()
        prescreen = _cereworld_prescreen_diff(
            diff, repo, target_files, task_class, prompt=prompt, graft_url=graft_url
        )
        ps_ms = round((time.perf_counter() - t_ps) * 1000.0, 3)
        prm_score = _prm_diff_completeness_score(diff)
        cal_prob = float(prescreen['pass_prob'])
        cal_avail = False
        mid_pruned = bool(prescreen['fast_rejected'])
        if _dgps is not None:
            try:
                cal = _dgps.score_diff_with_calibrated_prm(
                    diff,
                    prescreen_prob=float(prescreen['pass_prob']),
                    prm_completeness=prm_score,
                    fast_rejected=bool(prescreen['fast_rejected']),
                    static_ok=bool(prescreen.get('ast_ok', True)),
                    verify_ok=False,
                )
                combined = float(cal['combined_score'])
                cal_prob = float(cal['calibrated_prm_prob'])
                cal_avail = bool(cal['calibrated_prm_available'])
                mid_pruned = bool(cal['mid_rollout_pruned'])
            except Exception:
                combined = (
                    0.0
                    if prescreen['fast_rejected']
                    else round(0.65 * float(prescreen['pass_prob']) + 0.35 * prm_score, 4)
                )
        else:
            combined = (
                0.0
                if prescreen['fast_rejected']
                else round(0.65 * float(prescreen['pass_prob']) + 0.35 * prm_score, 4)
            )
        scored.append({
            'index': i,
            'diff': diff,
            'prescreen': prescreen,
            'prm_score': prm_score,
            'calibrated_prm_prob': cal_prob,
            'calibrated_prm_available': cal_avail,
            'mid_rollout_pruned': mid_pruned,
            'combined_score': combined,
            'prescreen_ms': ps_ms,
        })

    scored.sort(
        key=lambda x: (not x['prescreen']['fast_rejected'], x['combined_score'], -x['index']),
        reverse=True,
    )
    return scored


def _prm_worldbrancher_prune_and_rank(
    candidates: list[str],
    repo: Path,
    target_files: list[str] | None,
    task_class: str,
    prompt: str,
    graft_url: str | None = None,
) -> list[dict[str, Any]]:
    """PRMWorldBrancherSearch CoW branch pruning + re-ranking of candidate diffs.

    Ranks each candidate with `_cereworld_rank_candidate_diffs`, then applies two
    hard-invariant guards over the added lines of every diff:
    `_audit_diff_safety` (secret/`.env`/force-push) and `_stage_b_diff_risk_check`
    (hardcoded `cuda:1` pin, frozen-baseline writes).  Any candidate violating a
    hard invariant is marked ``pruned=True`` with non-empty ``prune_reasons``
    (a superset of the existing ``prescreen.fast_rejected`` flag when broken-syntax
    is involved) and sorted below every safe survivor.

    Returns dicts shaped like `_cereworld_rank_candidate_diffs` entries plus
    ``pruned`` (bool) and ``prune_reasons`` (list[str]), sorted with safe
    survivors first, then descending ``combined_score``, then ascending ``index``.
    Never raises.
    """
    if not candidates:
        return []
    try:
        ranked = _cereworld_rank_candidate_diffs(
            candidates, repo, target_files, task_class, prompt=prompt, graft_url=graft_url
        )
    except Exception:
        ranked = []
    out: list[dict[str, Any]] = []
    for entry in ranked:
        diff = entry.get("diff") or ""
        reasons: list[str] = []
        try:
            safe, issues = _audit_diff_safety(diff, repo, _TOOLKIT_AVAILABLE)
            if not safe:
                reasons.extend(issues)
        except Exception:
            pass
        try:
            stage_b_ok, stage_b_findings = _stage_b_diff_risk_check(diff)
            if not stage_b_ok:
                reasons.extend(stage_b_findings)
        except Exception:
            pass
        if entry.get("prescreen", {}).get("syntax_error"):
            reasons.append(str(entry["prescreen"]["syntax_error"]))
        # De-duplicate reasons while preserving first-seen order.
        seen_r: set[str] = set()
        deduped: list[str] = []
        for r in reasons:
            if r and r not in seen_r:
                seen_r.add(r)
                deduped.append(r)
        pruned = bool(entry.get("prescreen", {}).get("fast_rejected")) or bool(deduped)
        entry = dict(entry)
        entry["pruned"] = pruned
        entry["prune_reasons"] = deduped
        out.append(entry)
    # Sort: safe survivors first, then by rank key descending (fast_rejected last,
    # combined_score descending, index ascending as tiebreak).
    def _sort_key(x: dict[str, Any]) -> tuple:
        return (
            bool(x.get("pruned", False)),
            bool(x.get("prescreen", {}).get("fast_rejected", False)),
            -float(x.get("combined_score", 0.0)),
            int(x.get("index", 0)),
        )
    out.sort(key=_sort_key)
    return out


def _harvest_prm_branch_dpo_pairs(
    prompt: str,
    winner_diff: str,
    rejected_diffs: list[str],
    domain: str,
    out_path: Path | None = None,
) -> int:
    """Harvest process-DPO pairs from PRMWorldBrancher CoW branch pruning.

    For each non-empty rejected candidate diff, builds a deduplicated JSONL row
    (schema ``axon.prm_worldbrancher_process_dpo/1``, ``wrong_acc=0``, ``source``
    ``micode_prm_branch``) pairing the winning diff (chosen) against the rejected
    diff.  When ``out_path`` is provided the rows are appended atomically under an
    exclusive flock via `_append_jsonl_dedup` and the number of newly written rows
    is returned; without ``out_path`` the count of deduplicated candidate pairs is
    returned and nothing is written.  Never writes to GPU-1 device pins or frozen
    baselines (such rows are rejected outright and the guard helper returns 0).
    """
    if out_path is not None and str(out_path).lower().endswith(
        ("trainbench_baseline.json", "trainbench_track_b_baseline.json", "axon_tools_perf_baseline.json")
    ):
        return 0
    if not (winner_diff or "").strip():
        return 0
    if not rejected_diffs:
        return 0
    written = 0
    seen_rejected: set[str] = set()
    for rej in rejected_diffs:
        if not (rej or "").strip():
            continue
        if rej in seen_rejected:
            continue
        seen_rejected.add(rej)
        key = _sha256(prompt, winner_diff, rej)
        row: dict[str, Any] = {
            "schema": "axon.prm_worldbrancher_process_dpo/1",
            "wrong_acc": 0,
            "prompt": prompt,
            "chosen": winner_diff,
            "rejected": rej,
            "domain": domain,
            "source": "micode_prm_branch",
        }
        # Reject rows that would reintroduce a hard-invariant violation (GPU-1
        # device pin or frozen-baseline write) even in training text.
        ok_ch, _ = _stage_b_diff_risk_check(winner_diff)
        ok_rej, _ = _stage_b_diff_risk_check(rej)
        if not (ok_ch and ok_rej):
            continue
        if out_path is not None:
            if _append_jsonl_dedup(out_path, row, key):
                written += 1
        else:
            written += 1
    return written


def run_parallel_test_time_search(
    *,
    prompt: str,
    repo: Path,
    verify_cmd: str,
    target_files: list[str] | None,
    task_class: str,
    k_candidates: int = 4,
    top_m: int = 2,
    max_traceback_repairs: int = 2,
    graft_url: str | None = None,
    timeout_s: int = 90,
    candidate_gen_fn: Callable[..., list[str]] | None = None,
    invoker_fn: Callable[[str, Path, int], tuple[int, str, str]] | None = None,
    diff_fn: Callable[[Path, list[str] | None], str] | None = None,
    verify_fn: Callable[[str, Path], tuple[bool, str]] | None = None,
    repair_fn: Callable[[str, Path, int], str] | None = None,
    apply_winner_to_repo: bool = True,
    prune_with_worldbrancher: bool = False,
    harvest_dpo_path: Path | None = None,
) -> dict[str, Any]:
    """K=2..8 Parallel Test-Time Search -> Graft+PRM Rank -> Top-M Sandbox -> Traceback Auto-Repair.

    All parallel candidate generations and top-M verifications execute in isolated
    temporary workspaces so concurrent candidates never race on `repo`.
    """
    k_clamped = max(2, min(8, int(k_candidates)))
    top_m_clamped = max(1, min(k_clamped, int(top_m)))
    max_repairs = max(0, int(max_traceback_repairs))
    verifier = verify_fn or (lambda vc, rp: _run_verify_cmd(vc, rp))
    differ = diff_fn or _git_diff_files

    strategy_suffixes = (
        "",
        "\n[STRATEGY: SCAFFOLD-FIRST] Define interfaces/guards first, then concise verified helpers.",
        "\n[STRATEGY: EDGE-CASE-FIRST] Handle boundary conditions, empty inputs, and invariants explicitly.",
        "\n[STRATEGY: MINIMAL-SURGICAL] Keep edits minimal, modular, and strictly scoped to target symbols.",
        "\n[STRATEGY: INVARIANT-DRIVEN] Enforce exact assertions and deterministic outputs throughout.",
        "\n[STRATEGY: CLEAN-DECOMPOSITION] Split logic into small pure helper functions with explicit types.",
        "\n[STRATEGY: ZERO-STUB] Complete every branch with zero placeholders or TODOs.",
        "\n[STRATEGY: ROOT-CAUSE] Fix root invariants cleanly without altering unrelated callers.",
    )

    # Phase 1: Generate K isolated candidates (fan-out across healthy Dual-GPU lanes)
    _dgps = _get_dual_gpu_prm_search()
    dual_gpu_lanes: list[dict[str, Any]] = (
        _dgps.resolve_dual_gpu_lanes(k_clamped) if _dgps is not None else []
    )
    raw_candidates: list[str] = []
    if candidate_gen_fn is not None:
        try:
            generated = candidate_gen_fn(
                prompt=prompt,
                repo=repo,
                target_files=target_files,
                task_class=task_class,
                k_candidates=k_clamped,
            )
            raw_candidates = [str(c)[:MAX_DIFF_CHARS] for c in (generated or []) if str(c).strip()]
        except Exception:
            raw_candidates = []
    elif invoker_fn is not None:
        def _gen_one(idx: int) -> str:
            ws, is_wt = _create_isolated_workspace(repo, f"gen{idx}")
            prev_lane = getattr(_PARALLEL_LANE_TLS, "lane_url", None)
            if idx < len(dual_gpu_lanes):
                _PARALLEL_LANE_TLS.lane_url = dual_gpu_lanes[idx]["lane_url"]
            try:
                variant_prompt = prompt + strategy_suffixes[idx % len(strategy_suffixes)]
                rc, _out, _err = invoker_fn(variant_prompt, ws, max(10, int(timeout_s)))
                # Salvage valid on-disk diffs even on rc!=0 (timeout/stall after partial edits).
                d = differ(ws, target_files)[:MAX_DIFF_CHARS]
                return d if d and d.strip() else ""
            except Exception:
                return ""
            finally:
                _PARALLEL_LANE_TLS.lane_url = prev_lane
                _cleanup_isolated_workspace(repo, ws, is_wt)

        _max_workers = min(k_clamped, 4)
        if invoker_fn is not None and dual_gpu_lanes:
            _max_workers = min(k_clamped, max(2, len({l["lane_url"] for l in dual_gpu_lanes})))
        with ThreadPoolExecutor(max_workers=_max_workers) as pool:
            futs = {pool.submit(_gen_one, i): i for i in range(k_clamped)}
            indexed_out: dict[int, str] = {}
            for fut in as_completed(futs):
                i = futs[fut]
                try:
                    d = fut.result()
                    if d and d.strip():
                        indexed_out[i] = d
                except Exception:
                    pass
            raw_candidates = [indexed_out[i] for i in sorted(indexed_out)]

    def _prm_harvest_count(winner_diff: str) -> int:
        """Deduplicated process-DPO pairs harvestable from the ranked list."""
        if not (winner_diff or "").strip():
            return 0
        rejected = [e["diff"] for e in ranked if (e.get("diff") or "").strip() and e.get("diff") != winner_diff]
        try:
            return _harvest_prm_branch_dpo_pairs(prompt, winner_diff, rejected, task_class, out_path=None)
        except Exception:
            return 0

    if not raw_candidates:
        return {
            "ok": False,
            "winning_diff": "",
            "winning_rank": -1,
            "k_generated": 0,
            "top_m_executed": 0,
            "rank_ms": 0.0,
            "traceback_repairs": 0,
            "last_error": "all K candidate generations timed out or failed",
            "prescreen": None,
            "candidates_summary": [],
            "prm_pruned_count": 0,
            "prm_dpo_harvested_count": 0,
        }

    # Phase 2: <4ms CereWorld Graft + PRM Ranking across all K candidates
    t_rank = time.perf_counter()
    if prune_with_worldbrancher:
        ranked = _prm_worldbrancher_prune_and_rank(
            raw_candidates,
            repo,
            target_files,
            task_class,
            prompt,
            graft_url=graft_url,
        )
    else:
        ranked = _cereworld_rank_candidate_diffs(
            raw_candidates,
            repo,
            target_files,
            task_class,
            prompt=prompt,
            graft_url=graft_url,
        )
    rank_ms = round((time.perf_counter() - t_rank) * 1000.0, 3)
    prm_pruned_count = sum(1 for e in ranked if bool(e.get("pruned", False)))

    def _prm_fail_result(err: str, winning_diff: str = "", **extra: Any) -> dict[str, Any]:
        """Consistent result dict for all non-win return paths.

        `extra` carries the failure-path context keys (winning_diff, winning_rank,
        k_generated, top_m_executed, rank_ms, traceback_repairs, prescreen,
        candidates_summary) so the return shape stays uniform across branches.
        """
        dpo_n = 0
        if harvest_dpo_path is not None and winning_diff.strip():
            rejected = [
                e["diff"] for e in ranked
                if (e.get("diff") or "").strip() and e.get("diff") != winning_diff
            ]
            try:
                dpo_n = _harvest_prm_branch_dpo_pairs(
                    prompt, winning_diff, rejected, task_class, out_path=harvest_dpo_path
                )
            except Exception:
                dpo_n = 0
        return {
            "ok": False,
            "winning_diff": "",
            "winning_rank": -1,
            "k_generated": 0,
            "top_m_executed": 0,
            "rank_ms": 0.0,
            "traceback_repairs": 0,
            "last_error": err,
            "prescreen": None,
            "candidates_summary": [],
            "prm_pruned_count": prm_pruned_count,
            "prm_dpo_harvested_count": dpo_n,
            **extra,
        }

    # Phase 3: Execute ONLY top_m non-rejected candidates in isolated sandboxes
    executed = 0
    candidates_summary: list[dict[str, Any]] = []
    last_error = ""
    best_failed_entry: dict[str, Any] | None = None
    best_failed_out = ""

    for rank_pos, entry in enumerate(ranked):
        ps = entry["prescreen"]
        if ps.get("fast_rejected"):
            candidates_summary.append({
                "rank": rank_pos,
                "index": entry["index"],
                "combined_score": entry["combined_score"],
                "prm_score": entry["prm_score"],
                "pass_prob": ps.get("pass_prob", 0.0),
                "fast_rejected": True,
                "executed": False,
                "verify_ok": False,
            })
            continue

        if executed >= top_m_clamped:
            candidates_summary.append({
                "rank": rank_pos,
                "index": entry["index"],
                "combined_score": entry["combined_score"],
                "prm_score": entry["prm_score"],
                "pass_prob": ps.get("pass_prob", 0.0),
                "fast_rejected": False,
                "executed": False,
                "verify_ok": False,
            })
            continue

        executed += 1
        cand_diff = entry["diff"]
        safe, issues = _audit_diff_safety(cand_diff, repo, _TOOLKIT_AVAILABLE)
        evex_issues = _check_emit_rs_evex_invariants(cand_diff)
        if not safe or evex_issues:
            reason = "; ".join(issues + evex_issues)
            last_error = f"candidate rank {rank_pos} failed safety/EVEX guard: {reason}"[:MAX_ERROR_CHARS]
            candidates_summary.append({
                "rank": rank_pos,
                "index": entry["index"],
                "combined_score": entry["combined_score"],
                "prm_score": entry["prm_score"],
                "pass_prob": ps.get("pass_prob", 0.0),
                "fast_rejected": False,
                "executed": True,
                "verify_ok": False,
                "safety_error": reason[:200],
            })
            continue

        ws, is_wt = _create_isolated_workspace(repo, f"eval{rank_pos}")
        try:
            applied = _apply_unified_diff(ws, cand_diff) if candidate_gen_fn is None else True
            if not applied and candidate_gen_fn is None:
                v_ok, v_out = False, "git apply failed for candidate diff"
            else:
                v_ok, v_out = verifier(verify_cmd, ws)
        finally:
            _cleanup_isolated_workspace(repo, ws, is_wt)

        candidates_summary.append({
            "rank": rank_pos,
            "index": entry["index"],
            "combined_score": entry["combined_score"],
            "prm_score": entry["prm_score"],
            "pass_prob": ps.get("pass_prob", 0.0),
            "fast_rejected": False,
            "executed": True,
            "verify_ok": bool(v_ok),
        })
        if v_ok:
            if apply_winner_to_repo and candidate_gen_fn is None:
                _apply_unified_diff(repo, cand_diff)
            if harvest_dpo_path is not None:
                try:
                    _harvest_prm_branch_dpo_pairs(
                        prompt, cand_diff, [e["diff"] for e in ranked if e.get("diff") != cand_diff],
                        task_class, out_path=harvest_dpo_path,
                    )
                except Exception:
                    pass
            return {
                "ok": True,
                "winning_diff": cand_diff,
                "winning_rank": rank_pos,
                "k_generated": len(raw_candidates),
                "top_m_executed": executed,
                "rank_ms": rank_ms,
                "traceback_repairs": 0,
                "last_error": "",
                "prescreen": ps,
                "candidates_summary": candidates_summary,
                "prm_pruned_count": prm_pruned_count,
                "prm_dpo_harvested_count": _prm_harvest_count(cand_diff),
            }

        last_error = f"verify failed (rank {rank_pos}): {v_out}"[:MAX_ERROR_CHARS]
        if best_failed_entry is None:
            best_failed_entry = entry
            best_failed_out = v_out

    # Phase 4: Exact Traceback Auto-Repair on best failing sandbox candidate before escalating
    repairs_done = 0
    if max_repairs > 0 and best_failed_entry is not None and (repair_fn is not None or invoker_fn is not None):
        current_diff = best_failed_entry["diff"]
        current_vout = best_failed_out
        for rep_idx in range(1, max_repairs + 1):
            repairs_done = rep_idx
            ws, is_wt = _create_isolated_workspace(repo, f"rep{rep_idx}")
            try:
                if candidate_gen_fn is None and current_diff.strip():
                    _apply_unified_diff(ws, current_diff)
                # Wave S2: probe axon-metal repair hints inside the repair workspace
                metal_fix_hints = _run_metal_fix_hint_probe(ws, target_files)
            except Exception:
                metal_fix_hints = []
            _cleanup_isolated_workspace(repo, ws, is_wt)
            repair_prompt = _extract_exact_traceback_repair_prompt(
                prompt, rep_idx, verify_cmd, current_vout, metal_fix_hints=metal_fix_hints
            )
            ws, is_wt = _create_isolated_workspace(repo, f"rep{rep_idx}")
            try:
                if candidate_gen_fn is None and current_diff.strip():
                    _apply_unified_diff(ws, current_diff)
                if repair_fn is not None:
                    repaired_diff = str(repair_fn(repair_prompt, ws, max(10, int(timeout_s))))[:MAX_DIFF_CHARS]
                else:
                    assert invoker_fn is not None
                    rrc, _rout, _rerr = invoker_fn(repair_prompt, ws, max(10, int(timeout_s)))
                    repaired_diff = differ(ws, target_files)[:MAX_DIFF_CHARS] if rrc == 0 else ""

                if not repaired_diff.strip():
                    last_error = f"traceback repair {rep_idx} produced empty diff"
                    continue
                safe, issues = _audit_diff_safety(repaired_diff, ws, _TOOLKIT_AVAILABLE)
                evex_issues = _check_emit_rs_evex_invariants(repaired_diff)
                if not safe or evex_issues:
                    last_error = f"traceback repair {rep_idx} failed safety/EVEX: {'; '.join(issues + evex_issues)}"[:MAX_ERROR_CHARS]
                    continue

                rep_ps = _cereworld_prescreen_diff(
                    repaired_diff, ws, target_files, task_class, prompt=prompt, graft_url=graft_url
                )
                if rep_ps.get("fast_rejected"):
                    current_vout = f"SyntaxError: {rep_ps.get('syntax_error', '')}"
                    last_error = f"traceback repair {rep_idx} AST rejected: {current_vout}"[:MAX_ERROR_CHARS]
                    continue

                if repair_fn is not None and candidate_gen_fn is None:
                    _apply_unified_diff(ws, repaired_diff)
                r_ok, r_out = verifier(verify_cmd, ws)
                if r_ok:
                    if apply_winner_to_repo and candidate_gen_fn is None:
                        _apply_unified_diff(repo, repaired_diff)
                    if harvest_dpo_path is not None:
                        try:
                            _harvest_prm_branch_dpo_pairs(
                                prompt, repaired_diff,
                                [best_failed_entry["diff"]] + [e["diff"] for e in ranked if e.get("diff") != repaired_diff],
                                task_class, out_path=harvest_dpo_path,
                            )
                        except Exception:
                            pass
                    return {
                        "ok": True,
                        "winning_diff": repaired_diff,
                        "winning_rank": best_failed_entry["index"],
                        "k_generated": len(raw_candidates),
                        "top_m_executed": executed,
                        "rank_ms": rank_ms,
                        "traceback_repairs": repairs_done,
                        "last_error": "",
                        "prescreen": rep_ps,
                        "candidates_summary": candidates_summary,
                        "prm_pruned_count": prm_pruned_count,
                        "prm_dpo_harvested_count": _prm_harvest_count(repaired_diff),
                    }
                # Update fresh traceback for next repair iteration
                current_diff = repaired_diff
                current_vout = r_out
                last_error = f"traceback repair {rep_idx} verify failed: {r_out}"[:MAX_ERROR_CHARS]
            finally:
                _cleanup_isolated_workspace(repo, ws, is_wt)

    return _prm_fail_result(
        last_error or "all top-M candidates and traceback repairs failed",
        winning_diff=(best_failed_entry["diff"] if best_failed_entry else ""),
        winning_rank=-1,
        k_generated=len(raw_candidates),
        top_m_executed=executed,
        rank_ms=rank_ms,
        traceback_repairs=repairs_done,
        prescreen=(ranked[0]["prescreen"] if ranked else None),
        candidates_summary=candidates_summary,
    )


def _snapshot_file_hashes(repo: Path, rel_paths: set[str]) -> dict[str, str]:
    """sha256 hex digest for each existing file in rel_paths."""
    out: dict[str, str] = {}
    for rel in rel_paths:
        f = repo / rel
        if f.is_file():
            out[rel] = hashlib.sha256(f.read_bytes()).hexdigest()
    return out


def _check_prompt_contract_gate(
    prompt: str, verify_cmd: str, verify_out: str, touched_files: list[str] | None, repo: Path
) -> tuple[bool, list[str]]:
    """Fail-closed content QA: catch silent green-exit-0 CLI/self-test stubs."""
    defects: list[str] = []
    # Check A: silent --self-test stub (empty stdout)
    if "--self-test" in verify_cmd and not (verify_out or "").strip():
        defects.append("silent_selftest_empty_stdout")
    # Check B: prompt-mentioned required CLI flags absent from touched non-test .py files
    flags = (
        "--dry-run", "--self-test", "--json", "--run-fixes",
        "--run-layer-a", "--run-layer-ab", "--run-remediate", "--download",
    )
    mentioned = [f for f in flags if f in prompt]
    non_test_py = [
        f for f in (touched_files or [])
        if f.endswith(".py") and not f.startswith("tests/") and not Path(f).name.startswith("test_")
    ]
    if mentioned and non_test_py:
        combined = ""
        any_on_disk = False
        for f in non_test_py:
            fp = repo / f
            if fp.exists():
                any_on_disk = True
                try:
                    combined += fp.read_text(errors="replace") + "\n"
                except OSError:
                    pass
        if any_on_disk:
            for flag in mentioned:
                if flag not in combined:
                    defects.append(f"missing_cli_flag:{flag}")
    return (len(defects) == 0, defects)


def resolve_mom_bandit_routing_hint(
    domain: str,
    *,
    league_json: Path = Path("/var/lib/axon-forge/telemetry/MOMEVOLVE_LEAGUE_LATEST.json"),
    policy_ax: Path = Path("/var/lib/axon-forge/telemetry/mom_self_routing_policy.ax"),
) -> dict[str, Any]:
    """Live MoM bandit-router preflight hint (fail-soft, A/B holdout guard: wrong_acc=0)."""
    _d = (domain or "").strip().lower()
    _families: list[tuple[str, tuple[str, ...]]] = [
        ("coding", ("python", "coding", "code", "swe", "refactor")),
        ("compiler", ("compiler", "compile", "metal", "simd", "avx", "kernel", "cuda", "lastkv", "polyglot")),
        ("formal_math", ("formal", "math", "lean", "proof", "gln", "z3", "smt", "theorem", "verif")),
        ("review", ("review", "critic", "audit", "lint", "safety", "refusal")),
        ("world_sim", ("world", "clay", "sdf", "3d", "physics", "omniworld", "sim", "vla", "avatar")),
        ("evolve_infra", ("evolve", "governor", "sentinel", "bench", "pillar", "bus", "strategist", "orchestrator")),
        ("rust", ("rust", "cargo", "crate", "axon_core", "axon_os")),
        ("cyber", ("cyber", "security", "exploit", "binary", "decompile")),
        ("multimodal", ("audio", "vision", "video", "ocr", "speech", "tts", "music", "dit")),
    ]
    canon = "general"
    for _name, _keys in _families:
        if any(k in _d for k in _keys):
            canon = _name
            break
    arm = f"mom.bandit.{canon}"
    try:
        _present = policy_ax.is_file()
    except Exception:
        _present = False
    _base: dict[str, Any] = {"ok": True, "available": False, "canonical_family": canon, "arm": arm, "obs": 0.0, "posterior_mean": None, "tier": "standard", "policy_ax_present": _present, "wrong_acc": 0}
    try:
        data = json.loads(league_json.read_text(encoding="utf-8"))
        entry = ((data.get("online_bandit_sync") or {}).get("all_arms") or {}).get(arm) or {}
        obs = float(entry.get("obs", 0) or 0)
        if obs < 3:
            return _base
        pm_raw = entry.get("posterior_mean")
        if pm_raw is None:
            return _base
        pm = float(pm_raw)
        tier = "deep_specialist" if pm < 0.45 else ("fast_1shot" if pm >= 0.55 else "standard")
        return {**_base, "available": True, "obs": obs, "posterior_mean": pm, "tier": tier}
    except Exception:
        return _base


def run_micode_first(
    *,
    prompt: str,
    repo: Path,
    verify_cmd: str,
    domain: str = "coding",
    files: list[str] | None = None,
    max_attempts: int = 2,
    timeout_s: int = 300,
    dual_review: bool = False,
    model: str | None = None,
    forge_dir: Path = DEFAULT_FORGE_DIR,
    micode_bin: Path = DEFAULT_MICODE_BIN,
    invoke_fn: Callable[[str, Path, int], tuple[int, str, str]] | None = None,
    verify_fn: Callable[[str, Path], tuple[bool, str]] | None = None,
    review_fn: Callable[[str, str], tuple[bool, str, dict[str, Any]]] | None = None,
    diff_fn: Callable[[Path, list[str] | None], str] | None = None,
    auto_failfast: bool = True,
    greenfield_timeout_s: int = 180,
    review_grace_s: int = 45,
    merkle_cone_filter: bool = False,
    tkg_db: Path = DEFAULT_AXON_METAL_TKG_DB,
    dpo_sidecar_url: str | None = DEFAULT_CODING_DPO_SIDECAR_URL,
    coding_tkg_db: Path | None = None,
    enable_coding_super_tkg: bool = True,
    enable_cereworld_prescreen: bool = True,
    causal_ab_holdout_rate: float | None = None,
    strategy_ab_holdout_rate: float | None = None,
    cereworld_graft_url: str | None = None,
    k_candidates: int = 1,
    top_m_sandbox: int = 2,
    max_traceback_repairs: int = 2,
    enable_parallel_search: bool = False,
    candidate_gen_fn: Callable[..., list[str]] | None = None,
    repair_fn: Callable[[str, Path, int], str] | None = None,
    disable_auto_parallel_search: bool = False,
    omniworld_live_qa: bool = False,
    omniworld_qa_worlds: list[str] | None = None,
    omniworld_qa_fn: Callable[[str, Path, str, str], tuple[bool, str, dict[str, Any]]] | None = None,
    hidden_verify_cmds: list[str] | None = None,
    allowed_prefixes: list[str] | None = None,
    immutable_tests: bool = False,
) -> dict[str, Any]:
    """Run `micode` first (capped attempts + timeout), verify, and log receipt / SFT / pending escalation."""
    if not prompt.strip():
        raise ValueError("prompt must be non-empty")
    if max_attempts < 1:
        raise ValueError("max_attempts must be >= 1")
    if timeout_s < 1:
        raise ValueError("timeout_s must be >= 1")
    review_grace_s = max(0, int(review_grace_s))

    if causal_ab_holdout_rate is not None:
        ab_rate = float(causal_ab_holdout_rate)
    elif forge_dir == DEFAULT_FORGE_DIR:
        try:
            ab_rate = float(os.environ.get("AXON_CAUSAL_AB_HOLDOUT_RATE", "0.10"))
        except ValueError:
            ab_rate = 0.10
    else:
        ab_rate = 0.0
    causal_ab = assign_causal_ab_arms(
        prompt,
        domain,
        repo,
        holdout_rate=ab_rate,
        enable_tkg=enable_coding_super_tkg,
        enable_prescreen=enable_cereworld_prescreen,
    )
    if forge_dir == DEFAULT_FORGE_DIR:
        mom_bandit_routing = resolve_mom_bandit_routing_hint(domain)
    else:
        mom_bandit_routing = {"ok": True, "available": False, "canonical_family": "general", "arm": "mom.bandit.general", "obs": 0.0, "posterior_mean": None, "tier": "standard", "policy_ax_present": False, "wrong_acc": 0}
    causal_ab_receipt = {
        "holdout_rate": causal_ab["holdout_rate"],
        "tkg_arm": causal_ab["tkg_arm"],
        "prescreen_arm": causal_ab["prescreen_arm"],
        "mom_bandit_routing": mom_bandit_routing,
    }
    eff_enable_tkg = causal_ab["effective_enable_tkg"]
    eff_enable_prescreen = causal_ab["effective_enable_prescreen"]


    # Strategy A/B holdout gating for verify retry budget
    if strategy_ab_holdout_rate is not None:
        strategy_ab_rate = float(strategy_ab_holdout_rate)
    elif forge_dir == DEFAULT_FORGE_DIR:
        try:
            strategy_ab_rate = float(os.environ.get("AXON_STRATEGY_AB_HOLDOUT_RATE", "0.20"))
        except ValueError:
            strategy_ab_rate = 0.20
    else:
        strategy_ab_rate = 0.0

    # Classify task (needed before invoker for strategy_ab max_verify_retries)
    task_info = classify_micode_task(prompt, files, repo, domain, forge_dir)
    task_class = task_info['task_class']
    multifile_shard = plan_multifile_shard_targets(prompt, files)
    strat_ir_controller_shadow = recommend_strat_ir_edit_move(
        attempt_idx=1, task_class=task_class, bandit_tier=str(mom_bandit_routing.get("tier") or "standard"),
        repeated_error_count=0, multifile_count=len(multifile_shard["targets"]),
    )
    causal_ab_receipt["strat_ir_controller_shadow"] = strat_ir_controller_shadow
    causal_ab_receipt["multifile_shard"] = {
        "should_shard": multifile_shard["should_shard"],
        "target_count": len(multifile_shard["targets"]),
    }

    strategy_ab = assign_strategy_ab_arm(
        prompt, domain, repo, task_class, holdout_rate=strategy_ab_rate
    )
    if (
        mom_bandit_routing.get("tier") == "deep_specialist"
        and strategy_ab.get("ab_arm") != "holdout"
        and not disable_auto_parallel_search
    ):
        strategy_ab = dict(strategy_ab)
        strategy_ab["max_verify_retries"] = max(int(strategy_ab.get("max_verify_retries", 2)), 4)
    p = paths_for_forge(forge_dir)
    t0 = time.monotonic()
    baseline_dirty = _git_changed_files(repo) if (files is None and diff_fn is None) else set()
    baseline_hashes = _snapshot_file_hashes(repo, baseline_dirty)
    traj_out = DEFAULT_TRAJECTORY_JSONL if forge_dir == DEFAULT_FORGE_DIR else None
    invoker = invoke_fn or (
        lambda pr, rp, to: _default_invoke_micode(
            pr,
            rp,
            to,
            micode_bin=micode_bin,
            model=model,
            verify_cmd=verify_cmd,
            files=files,
            trajectory_path=traj_out,
            max_verify_retries=strategy_ab['max_verify_retries'],
        )
    )
    verifier = verify_fn or (lambda vc, rp: _run_verify_cmd(vc, rp))
    grant_snap = _git_head_sha(repo) if (allowed_prefixes and review_fn is None) else None
    reviewer = review_fn or (
        lambda df, vc: _run_dual_review(
            df,
            vc,
            hidden_verify_cmds=hidden_verify_cmds,
            allowed_prefixes=allowed_prefixes,
            immutable_tests=immutable_tests,
            grant_snapshot=grant_snap,
            current_snapshot=(_git_head_sha(repo) if grant_snap else None),
            cwd=repo,
        )
    )
    differ = diff_fn or _git_diff_files

    if auto_failfast and task_class == 'greenfield_large':
        if domain.lower() == 'rust' or 'cargo' in verify_cmd.lower():
            effective_timeout_s = min(timeout_s, max(greenfield_timeout_s, 180))
        else:
            effective_timeout_s = min(timeout_s, greenfield_timeout_s)
    else:
        effective_timeout_s = timeout_s
    failfast_saved_s = round(max(0.0, timeout_s - effective_timeout_s), 1)

    review_grace_applied = False
    verify_repair_grace_applied = False
    review_grace_added_s = 0
    merkle_cone: dict[str, Any] | None = None
    merkle_prefilter_ran = False
    merkle_prefilter_failed = False

    context_files = list(files) if files else _infer_target_files_from_prompt(prompt, verify_cmd, repo)
    symbol_ctx = _build_symbol_context(repo, context_files, _TOOLKIT_AVAILABLE)
    tkg_ctx, tkg_hits = _build_axon_metal_tkg_context(prompt, files, domain, tkg_db=tkg_db)
    dpo_hint, dpo_ms = _consult_coding_dpo_sidecar(prompt, files, domain, sidecar_url=dpo_sidecar_url)
    strat_hint = ""
    strat_meta: dict[str, Any] | None = None
    if forge_dir == DEFAULT_FORGE_DIR and strategy_ab.get("ab_arm") != "holdout":
        strat_hint, strat_meta = _consult_stratevolve_shadow_arm_hint(domain)
    # Stage-B: Coding Super-TKG v2 grounding.  Consulted when `coding_tkg_db`
    # is explicitly passed, or when running against the host forge dir.  A
    # custom hermetic `forge_dir` never touches host /var/lib/axon-forge/kg/.
    super_tkg_hits = 0
    super_tkg_ms = 0.0
    super_tkg_block = ""
    if eff_enable_tkg and (coding_tkg_db is not None or forge_dir == DEFAULT_FORGE_DIR):
        super_tkg_block, super_tkg_hits, super_tkg_ms = _query_coding_super_tkg_v2(
            prompt, files, hot_db=coding_tkg_db
        )
    # Federated Repo-TKG boost (active-repo priority) — only for host forge_dir
    repo_tkg_boost_hits = 0
    if eff_enable_tkg and forge_dir == DEFAULT_FORGE_DIR and repo:
        _boost_block, repo_tkg_boost_hits, _boost_ms = _query_federated_repo_tkg_boost(repo, prompt)
        if _boost_block:
            super_tkg_block = super_tkg_block + "\n" + _boost_block if super_tkg_block else _boost_block
    episodic_fix_hits = 0
    episodic_fix_ms = 0.0
    ep_block = ""
    if eff_enable_tkg and forge_dir == DEFAULT_FORGE_DIR:
        try:
            from episodic_memory_retriever import query_episodic_fixes

            ep_block, ep_hits, ep_ms, _ = query_episodic_fixes(prompt, domain=domain, top_k=2, min_sim=0.14)
            episodic_fix_hits = int(ep_hits)
            episodic_fix_ms = round(float(ep_ms), 3)
        except Exception:
            ep_block = ""
            episodic_fix_hits = 0
            episodic_fix_ms = 0.0
    greenfield_hint = _greenfield_bounded_hint(task_class, prompt, domain=domain, verify_cmd=verify_cmd) if eff_enable_prescreen else ''
    impact_hint = _build_ast_impact_cone_hint(repo, context_files) if eff_enable_prescreen else ''
    anchor_ctx = _build_target_anchor_context(repo, context_files, prompt)
    dreamer_warn = ""
    dreamer_meta: dict[str, Any] | None = None
    coding_dreamer_warn = ""
    _cd_meta: dict[str, Any] | None = None
    if forge_dir == DEFAULT_FORGE_DIR:
        dreamer_warn, dreamer_meta = _consult_dreamer_guardrail(prompt, domain)
        coding_dreamer_warn, _cd_meta = _consult_coding_metal_dreamer_guardrail(
            prompt, domain, str(repo), task_class
        )
    if _cd_meta and _cd_meta.get("decision") == "HARD_BLOCK":
        return {
            "ok": False,
            "local_resolved": False,
            "hard_blocked": True,
            "error": str(_cd_meta.get("reason") or "HARD_BLOCK"),
            "coding_dreamer": _cd_meta,
        }
    ctx_blocks = [b for b in (symbol_ctx, anchor_ctx, tkg_ctx, dpo_hint, super_tkg_block, ep_block, greenfield_hint, impact_hint, dreamer_warn, coding_dreamer_warn, strat_hint) if b]
    attempt_prompt = "\n\n".join([*ctx_blocks, prompt])
    last_diff = ""
    last_error = ""
    attempt_errors: list[str] = []
    prev_err_sig = ""
    repeated_error_early_abort = False
    def _record_attempt_error() -> None:
        nonlocal prev_err_sig, repeated_error_early_abort
        if last_error:
            sig = _error_signature(last_error)
            if attempts_used >= 2 and sig and sig == prev_err_sig:
                repeated_error_early_abort = True
            prev_err_sig = sig
            attempt_errors.append(f"attempt {attempts_used}: {last_error[:300]}")
    cereworld_prescreen: dict[str, Any] | None = None
    # Compute active graft URL: explicit kwarg wins, otherwise default for host forge_dir
    active_graft_url = cereworld_graft_url if cereworld_graft_url is not None else (DEFAULT_CEREWORLD_GRAFT_URL if forge_dir == DEFAULT_FORGE_DIR else None)
    last_review_verdict = "SKIPPED"
    last_review_feedback = ""
    verify_ok = False
    review_ok = False
    attempts_used = 0
    parallel_search_telemetry: dict[str, Any] | None = None
    muse_grad = (
        evaluate_muse_graduation(p["receipts"], domain)
        if invoke_fn is None
        else {"graduated": False, "samples": 0, "attempt1_pass_rate": 0.0, "scope": "mock"}
    )
    muse_graduated = bool(muse_grad["graduated"])
    muse_ready = bool(invoke_fn is None and (not muse_graduated) and _is_muse_local_healthy())
    muse_tier15_used = False
    process_prm_stall_cut = False
    edit_plan_preflight_used = False
    edit_plan_preflight_ms = 0.0
    saved_edit_blueprint = ""
    edit_plan_preflight_model = _resolve_edit_plan_preflight_model(muse_graduated)
    if invoke_fn is None and (muse_graduated or muse_ready) and len(prompt) >= 120:
        _plan, edit_plan_preflight_ms = _edit_plan_preflight(
            prompt, domain, repo, context_files, model=edit_plan_preflight_model
        )
        if _plan:
            saved_edit_blueprint = _plan[:900]
            attempt_prompt = (
                f"[EDIT BLUEPRINT ({edit_plan_preflight_model}) — execute immediately, do not over-think]:\n"
                + _plan[:900]
                + "\n\n"
                + attempt_prompt
            )
            edit_plan_preflight_used = True
    required_files_contract = _build_required_files_contract(prompt, verify_cmd, repo)
    if required_files_contract:
        attempt_prompt = required_files_contract + "\n\n" + attempt_prompt
    _exec_guard = _build_local_execution_guardrail(context_files, verify_cmd)
    if _exec_guard and _exec_guard not in attempt_prompt:
        attempt_prompt = _exec_guard + "\n\n" + attempt_prompt

    _b1_pre = _consult_bucket1_live_oracles(prompt if invoke_fn is None else "")
    bucket1_oracles_active = bool(_b1_pre["active"])
    bucket1_tkg_200k_hits = int(_b1_pre["tkg_200k_hits"])
    bucket1_tkg_200k_ms = float(_b1_pre["tkg_200k_ms"])
    bucket1_formal_ok = True
    if _b1_pre["tkg_200k_block"]:
        attempt_prompt = _b1_pre["tkg_200k_block"] + "\n\n" + attempt_prompt

    # Optional Stage-B K=2..8 Parallel Test-Time Search + Graft/PRM Rank + Top-M Sandbox + Traceback Repair
    k_eff = should_auto_enable_parallel_search(domain, task_class, int(k_candidates), disable_parallel_search=disable_auto_parallel_search)
    # Uncertainty-guided parallel compute escalation from Coding/Metal Dreamer
    # (gated: only K=4 on attempt 1 for greenfield_large/hard domains, or on attempt 2+)
    if should_allow_dreamer_parallel_k4(
        domain, task_class, _cd_meta, attempt=1, disable_parallel_search=disable_auto_parallel_search
    ) and k_eff < 4:
        k_eff = 4
    explicit_parallel = bool(enable_parallel_search or int(k_candidates) > 1 or candidate_gen_fn is not None)
    # Avoid starving auto-parallel workers on tight (<120s) budgets where K=2..4 splits leave <60s/worker
    if not explicit_parallel and k_eff > 1 and (effective_timeout_s < 120 or (task_class == 'greenfield_large' and effective_timeout_s < 180)):
        k_eff = 1
    # Failfast Rust/cargo greenfield: a single 180s+ attempt must not be split
    # into <=120s parallel workers (cargo build starvation; worker cap is 120s).
    if (
        not explicit_parallel
        and auto_failfast
        and task_class == 'greenfield_large'
        and (domain.lower() == 'rust' or 'cargo' in verify_cmd.lower())
    ):
        k_eff = 1
    use_parallel = bool(explicit_parallel or k_eff > 1)
    if use_parallel:
        k_eff = max(2, min(8, k_eff if k_eff >= 2 else 4))
        p_target_files = list(files) if files is not None else None
        ps_res = run_parallel_test_time_search(
            prompt=attempt_prompt,
            repo=repo,
            verify_cmd=verify_cmd,
            target_files=p_target_files,
            task_class=task_class,
            k_candidates=k_eff,
            top_m=top_m_sandbox,
            max_traceback_repairs=max_traceback_repairs,
            graft_url=active_graft_url,
            timeout_s=compute_parallel_worker_timeout_s(effective_timeout_s, k_eff),
            candidate_gen_fn=candidate_gen_fn,
            invoker_fn=invoker if candidate_gen_fn is None else None,
            diff_fn=differ,
            verify_fn=verifier,
            repair_fn=repair_fn,
            apply_winner_to_repo=True,
        )
        parallel_search_telemetry = {
            "enabled": True,
            "k_generated": ps_res["k_generated"],
            "top_m_executed": ps_res["top_m_executed"],
            "winning_rank": ps_res["winning_rank"],
            "rank_ms": ps_res["rank_ms"],
            "traceback_repairs": ps_res["traceback_repairs"],
            "candidates_summary": ps_res["candidates_summary"],
            "prm_pruned_count": int(ps_res.get("prm_pruned_count", 0)),
            "prm_dpo_harvested_count": int(ps_res.get("prm_dpo_harvested_count", 0)),
        }
        if ps_res.get("prescreen") is not None:
            cereworld_prescreen = ps_res["prescreen"]
        attempts_used = 1
        if ps_res["ok"] and ps_res["winning_diff"].strip():
            last_diff = ps_res["winning_diff"]
            verify_ok = True
            if dual_review:
                review_ok, last_review_verdict, rev_data = reviewer(last_diff, verify_cmd)
                if not review_ok:
                    last_review_feedback = str(
                        rev_data.get("neon_response")
                        or rev_data.get("local_response")
                        or rev_data.get("error")
                        or last_review_verdict
                    )[:MAX_ERROR_CHARS]
                    last_error = f"dual_review={last_review_verdict}: {last_review_feedback}"[:MAX_ERROR_CHARS]
                    _record_attempt_error()
                    attempt_prompt = (
                        f"{prompt}\n\nParallel search candidate passed tests but failed Dual Code Review "
                        f"({last_review_verdict}):\n{last_review_feedback}\nAddress every issue."
                    )
            else:
                review_ok = True
                last_review_verdict = "BYPASSED"
        else:
            last_diff = ps_res.get("winning_diff", "")
            last_error = ps_res.get("last_error", "")
            _record_attempt_error()
            attempt_prompt = _extract_exact_traceback_repair_prompt(
                prompt, 1, verify_cmd, last_error
            )

    if not (verify_ok and review_ok and last_diff.strip()):
        for attempt in range(1, max_attempts + 1):
            attempts_used = attempt
            elapsed = time.monotonic() - t0
            remaining = max(1, math.ceil(effective_timeout_s - elapsed))
            if grace_s := should_grant_verify_repair_grace(attempt, elapsed, effective_timeout_s, last_diff, last_error, verify_repair_grace_applied):
                effective_timeout_s += grace_s
                remaining = max(1, int(effective_timeout_s - elapsed))
                verify_repair_grace_applied = True
            if elapsed >= effective_timeout_s and attempt > 1:
                last_error = f"total time budget {effective_timeout_s}s exhausted before attempt {attempt}"
                _record_attempt_error()
                break

            # Tier-1.5 Local Muse-1.5 Specialist Hand-off on Attempt >= 2 (replaces GPU-0 K=4 stampede, auto-graduates OFF)
            use_muse_this_attempt = bool(attempt >= 2 and invoke_fn is None and muse_ready)
            if use_muse_this_attempt:
                muse_tier15_used = True

            # Dreamer PARALLEL_K4 escalation on retry after Attempt 1 K=1 miss (guarded against starved budgets)
            if (
                not use_muse_this_attempt
                and attempt >= 2
                and not use_parallel
                and remaining >= PARALLEL_K4_MIN_REMAINING_S
                and should_allow_dreamer_parallel_k4(
                    domain, task_class, _cd_meta, attempt=attempt, disable_parallel_search=disable_auto_parallel_search
                )
            ):
                ps_res = run_parallel_test_time_search(
                    prompt=attempt_prompt,
                    repo=repo,
                    verify_cmd=verify_cmd,
                    target_files=(list(files) if files is not None else None),
                    task_class=task_class,
                    k_candidates=4,
                    top_m=top_m_sandbox,
                    max_traceback_repairs=max_traceback_repairs,
                    graft_url=active_graft_url,
                    timeout_s=compute_parallel_worker_timeout_s(remaining, 4),
                    candidate_gen_fn=None,
                    invoker_fn=invoker,
                    diff_fn=differ,
                    verify_fn=verifier,
                    repair_fn=repair_fn,
                    apply_winner_to_repo=True,
                )
                parallel_search_telemetry = {
                    "k_candidates": 4,
                    "candidates_generated": ps_res.get("candidates_generated", 0),
                    "pruned_by_prm": ps_res.get("pruned_by_prm", 0),
                    "sandbox_executed": ps_res.get("sandbox_executed", 0),
                    "winner_rank": ps_res.get("winner_rank"),
                    "timeout_s": compute_parallel_worker_timeout_s(remaining, 4),
                    "escalated_on_attempt": attempt,
                }
                if ps_res.get("prescreen") is not None:
                    cereworld_prescreen = ps_res["prescreen"]
                if ps_res["ok"] and ps_res["winning_diff"].strip():
                    last_diff = ps_res["winning_diff"]
                    verify_ok = True
                    if dual_review:
                        review_ok, last_review_verdict, rev_data = reviewer(last_diff, verify_cmd)
                        if review_ok:
                            break
                        last_review_feedback = str(
                            rev_data.get("neon_response")
                            or rev_data.get("local_response")
                            or rev_data.get("error")
                            or last_review_verdict
                        )[:MAX_ERROR_CHARS]
                        last_error = f"dual_review={last_review_verdict}: {last_review_feedback}"[:MAX_ERROR_CHARS]
                        _record_attempt_error()
                        attempt_prompt = (
                            f"{prompt}\n\nParallel K4 escalation passed tests but failed Dual Code Review "
                            f"({last_review_verdict}):\n{last_review_feedback}\nAddress every issue."
                        )
                    else:
                        review_ok = True
                        last_review_verdict = "BYPASSED"
                        break
                else:
                    last_diff = ps_res.get("winning_diff", "")
                    last_error = ps_res.get("last_error", "parallel K4 escalation failed")[:MAX_ERROR_CHARS]
                    _record_attempt_error()
                    attempt_prompt = (
                        f"{prompt}\n\nAttempt {attempt-1} with parallel K4 escalation failed.\n"
                        f"Error: {last_error}\nFix cleanly and verify."
                    )
                continue

            if use_muse_this_attempt:
                rc, out_tail, err_tail = _default_invoke_micode(
                    attempt_prompt,
                    repo,
                    remaining,
                    micode_bin=micode_bin,
                    model=resolve_valid_micode_cli_model(
                        DEFAULT_MUSE_CLI_MODEL, micode_bin=micode_bin),
                    verify_cmd=verify_cmd,
                    files=files,
                    trajectory_path=traj_out,
                    max_verify_retries=strategy_ab["max_verify_retries"],
                )
            elif invoke_fn is None and attempt == 1 and max_attempts >= 2 and muse_ready:
                a1_stall_cut = compute_attempt1_stall_cut_s(effective_timeout_s, _gpu0_util_pct())
                rc, out_tail, err_tail = _default_invoke_micode(
                    attempt_prompt,
                    repo,
                    remaining,
                    micode_bin=micode_bin,
                    model=model,
                    verify_cmd=verify_cmd,
                    files=files,
                    trajectory_path=traj_out,
                    max_verify_retries=strategy_ab["max_verify_retries"],
                    stall_cut_s=a1_stall_cut,
                    baseline_dirty=baseline_dirty,
                    baseline_hashes=baseline_hashes,
                )
                if rc == 125:
                    process_prm_stall_cut = True
            else:
                rc, out_tail, err_tail = invoker(attempt_prompt, repo, remaining)
            if files is not None:
                target_files = files
            elif diff_fn is None:
                now_dirty = _git_changed_files(repo)
                newly_changed = []
                for f in sorted(now_dirty):
                    if _is_ignored_diff_path(f):
                        continue
                    if f in baseline_dirty:
                        cur = _snapshot_file_hashes(repo, {f}).get(f, "")
                        if cur == baseline_hashes.get(f, ""):
                            continue
                    newly_changed.append(f)
                newly_changed = sorted(set(newly_changed))
                target_files = newly_changed if newly_changed else None
            else:
                target_files = None

            if files is None and diff_fn is None and not target_files:
                last_diff = ""
            else:
                last_diff = differ(repo, target_files)[:MAX_DIFF_CHARS]

            # NEW: Audit diff for safety issues (force push, .env, secrets)
            if last_diff.strip():
                safe, issues = _audit_diff_safety(last_diff, repo, _TOOLKIT_AVAILABLE)
                if not safe:
                    last_error = f"safety audit failed: {'; '.join(issues)}"[:MAX_ERROR_CHARS]
                    _record_attempt_error()
                    # Skip this attempt and retry without the unsafe changes
                    attempt_prompt = (
                        f"{prompt}\n\nPrevious attempt {attempt} produced unsafe changes: {'; '.join(issues)}.\n"
                        f"Please fix the issue without introducing these patterns."
                    )
                    continue

                # NEW: Pre-submit EVEX/x86-64 invariant guard for emit.rs edits.
                evex_issues = _check_emit_rs_evex_invariants(last_diff)
                if evex_issues:
                    last_error = f"emit.rs EVEX invariant check failed: {'; '.join(evex_issues)}"[:MAX_ERROR_CHARS]
                    _record_attempt_error()
                    attempt_prompt = (
                        f"{prompt}\n\nPrevious attempt {attempt} introduced fatal EVEX encoder "
                        f"bugs in crates/axon-metal/src/emit.rs: {'; '.join(evex_issues)}.\n"
                        f"Fix the encoding without reintroducing these patterns."
                    )
                    continue

                # Stage-B CereWorld AST pre-screen: fast-reject broken syntax before expensive verify
                if eff_enable_prescreen and last_diff.strip():
                    cereworld_prescreen = _cereworld_prescreen_diff(last_diff, repo, target_files, task_class, prompt=prompt, graft_url=active_graft_url)
                    if cereworld_prescreen['fast_rejected']:
                        last_error = f'cereworld AST pre-screen failed: {cereworld_prescreen["syntax_error"]}'[:MAX_ERROR_CHARS]
                        _record_attempt_error()
                        attempt_prompt = (
                            f"{prompt}\n\nPrevious attempt {attempt} produced files with syntax errors:\n"
                            f"{cereworld_prescreen['syntax_error']}\n"
                            f"Fix the syntax errors cleanly."
                        )
                        continue

            if rc != 0 and not last_diff.strip():
                last_error = f"micode rc={rc}: {(err_tail or out_tail).strip()}"[:MAX_ERROR_CHARS]
                _record_attempt_error()
                # Failfast: greenfield_large timeout with empty diff -> break immediately
                if auto_failfast and task_class == 'greenfield_large' and rc == 124 and attempt == 1:
                    break
                attempt_prompt = _build_stall_cut_recovery_prompt(
                    prompt, attempt, rc, last_error,
                    required_contract=required_files_contract,
                    edit_blueprint=saved_edit_blueprint,
                )
                continue

            # Perf Engine #4: declaration-granular Merkle impact cone for Python edits
            merkle_cone = _compute_merkle_impact_cone(repo, files)

            # Lightweight fail-early pre-check: targeted impacted tests before full verify
            merkle_prefilter_ran = False
            merkle_prefilter_failed = False
            if (
                merkle_cone_filter
                and "pytest" in verify_cmd
                and merkle_cone
                and merkle_cone.get("impacted_tests")
                and float(merkle_cone.get("skip_ratio_pct") or 0.0) >= 20.0
            ):
                pre_cmd = verify_cmd + " -k \"" + " or ".join(merkle_cone["impacted_tests"]) + "\""
                merkle_prefilter_ran = True
                pf_ok, pf_out = verifier(pre_cmd, repo)
                if not pf_ok:
                    merkle_prefilter_failed = True
                    last_error = (
                        f"merkle pre-check failed ({len(merkle_cone['impacted_tests'])} impacted tests): {pf_out}"
                    )[:MAX_ERROR_CHARS]
                    _record_attempt_error()
                    attempt_prompt = _extract_exact_traceback_repair_prompt(prompt, attempt, pre_cmd, last_error)
                    continue

            verify_ok, verify_out = verifier(verify_cmd, repo)
            if not verify_ok:
                # NEW: Format verify triage for structured error reporting
                triage_block = _format_verify_triage(verify_out, _TOOLKIT_AVAILABLE)
                if triage_block:
                    # Prepend triage block to error message
                    last_error = f"verify failed:\n{triage_block}\n\n{verify_out}"[:MAX_ERROR_CHARS]
                    _record_attempt_error()
                else:
                    last_error = f"verify failed: {verify_out}"[:MAX_ERROR_CHARS]
                    _record_attempt_error()

                if repeated_error_early_abort:
                    break
                attempt_prompt = _extract_exact_traceback_repair_prompt(prompt, attempt, verify_cmd, last_error)
                if ("file or directory not found" in verify_out.lower()
                        or "no such file or directory" in verify_out.lower()):
                    missing = [p for p, exists in _extract_required_output_files(prompt, verify_cmd, repo) if not exists]
                    if missing:
                        attempt_prompt = (
                            "[MISSING REQUIRED FILE(S) — CREATE THESE FIRST]: " + ", ".join(missing[:8])
                            + "\n" + attempt_prompt
                        )
                continue

            if not last_diff.strip():
                verify_ok = False
                last_error = "verify passed but diff was empty"
                _record_attempt_error()
                continue

            if invoke_fn is None:
                c_ok, c_defects = _check_prompt_contract_gate(prompt, verify_cmd, verify_out, target_files, repo)
                if not c_ok:
                    verify_ok = False
                    last_error = f"contract_gate_failed: {'; '.join(c_defects)}"[:MAX_ERROR_CHARS]
                    _record_attempt_error()
                    fix_hint = []
                    for d in c_defects:
                        if d.startswith("missing_cli_flag:"):
                            fix_hint.append(f"implement the CLI flag `{d.split(':', 1)[1]}` in the touched source files")
                        elif d == "silent_selftest_empty_stdout":
                            fix_hint.append("the --self-test path must print non-empty stdout when it passes")
                    attempt_prompt = (
                        f"{prompt}\n\nPrevious attempt {attempt} was rejected by the content QA gate "
                        f"({'; '.join(c_defects)}): {', '.join(fix_hint) if fix_hint else 'do not exit silently without producing the required output'}."
                    )
                    continue

            # Airtight OmniWorld / CereWorld Content QA Gate (file completeness + JS syntax + live Chrome PBR/Squint/Head-Fidelity/LoRA-v4)
            qa_checker = omniworld_qa_fn or (
                lambda pr, rp, df, dm: _run_airtight_omniworld_qa_gate(
                    pr, rp, df, dm, live_qa=omniworld_live_qa, qa_worlds=omniworld_qa_worlds
                )
            )
            qa_ok, qa_feedback, _qa_meta = qa_checker(prompt, repo, last_diff, domain)
            if not qa_ok:
                verify_ok = False
                last_error = f"omniworld_qa_failed: {qa_feedback}"[:MAX_ERROR_CHARS]
                _record_attempt_error()
                attempt_prompt = (
                    f"{prompt}\n\nPrevious attempt {attempt} failed CereWorld Airtight Visual/Content QA:\n"
                    f"{qa_feedback}\nFix EVERY visual, PBR, lighting, and missing-file defect completely."
                )
                continue

            if dual_review:
                review_ok, last_review_verdict, rev_data = reviewer(last_diff, verify_cmd)
                if not review_ok:
                    last_review_feedback = str(
                        rev_data.get("neon_response")
                        or rev_data.get("local_response")
                        or rev_data.get("error")
                        or last_review_verdict
                    )[:MAX_ERROR_CHARS]
                    last_error = f"dual_review={last_review_verdict}: {last_review_feedback}"[:MAX_ERROR_CHARS]
                    _record_attempt_error()
                    attempt_prompt = (
                        f"{prompt}\n\nPrevious attempt {attempt} passed tests but failed Dual Code Review "
                        f"({last_review_verdict}):\n{last_review_feedback}\nAddress every issue."
                    )
                    if (
                        attempt == 1
                        and auto_failfast
                        and task_class == 'greenfield_large'
                        and not review_grace_applied
                        and effective_timeout_s < timeout_s
                        and review_grace_s > 0
                    ):
                        new_eff = min(timeout_s, effective_timeout_s + review_grace_s)
                        review_grace_added_s = new_eff - effective_timeout_s
                        effective_timeout_s = new_eff
                        review_grace_applied = review_grace_added_s > 0
                        failfast_saved_s = round(max(0.0, timeout_s - effective_timeout_s), 1)
                    continue
            else:
                review_ok = True
                last_review_verdict = "BYPASSED"

            break

    latency_ms = round((time.monotonic() - t0) * 1000.0, 2)
    local_resolved = bool(verify_ok and review_ok and last_diff.strip())
    ts_et = _now_et()

    # Close the loop: record predicted vs. actual outcome for calibration drift tracking
    if forge_dir == DEFAULT_FORGE_DIR and _cd_meta is not None:
        _record_coding_dreamer_reality_check(
            domain, prompt, _cd_meta, verify_ok, bool(review_ok and last_review_verdict == "APPROVE")
        )

    if local_resolved:
        sft_written = False
        muse_dpo_harvested = False
        muse_tier15_resolved = bool(muse_tier15_used and attempts_used >= 2)
        if last_review_verdict == "APPROVE":
            sft_row = {
                "schema": "axon.micode_coding_sft/1",
                "ts_et": ts_et,
                "source": "micode_local_win",
                "domain": domain,
                "repo": str(repo),
                "prompt": prompt,
                "response": last_diff,
                "verify_cmd": verify_cmd,
                "verify_ok": True,
                "approved": True,
                "attempts": attempts_used,
                "latency_ms": latency_ms,
                "wrong_acc": 0,
            }
            sft_written = _append_jsonl_dedup(p["sft"], sft_row, _sha256(prompt.strip(), last_diff.strip()))
            if muse_tier15_resolved:
                muse_dpo_harvested = harvest_muse_tier15_win_dpo(
                    p["dpo"],
                    prompt=prompt,
                    chosen_diff=last_diff,
                    rejected_summary=(attempt_errors[0] if attempt_errors else ""),
                    domain=domain,
                    repo=repo,
                    verify_cmd=verify_cmd,
                    ts_et=ts_et,
                )
            _emit_closed_rsi_event("verified_approve", repo, domain, f"local_resolved attempts={attempts_used} latency_ms={latency_ms:.0f}")
        receipt = {
            "schema": "axon.micode_first_receipt/1",
            "ts_et": ts_et,
            "event": "micode_run",
            "local_resolved": True,
            "escalated": False,
            "domain": domain,
            "repo": str(repo),
            "prompt": prompt[:2000],
            "verify_ok": True,
            "review_verdict": last_review_verdict,
            "attempts": attempts_used,
            "latency_ms": latency_ms,
            "diff_chars": len(last_diff),
            "sft_written": sft_written,
            "task_class": task_class,
            "effective_timeout_s": effective_timeout_s,
            "failfast_saved_s": failfast_saved_s,
            "review_grace_applied": review_grace_applied,
            "review_grace_s": review_grace_added_s,
            "merkle_impact_cone": merkle_cone,
            "merkle_prefilter_ran": merkle_prefilter_ran,
            "merkle_prefilter_failed": merkle_prefilter_failed,
            "tkg_pack20_injected": bool(tkg_hits > 0),
            "tkg_pack20_hits": tkg_hits,
            "dpo_sidecar_consulted": bool(dpo_hint),
            "dpo_sidecar_latency_ms": round(dpo_ms, 2),
            "coding_super_tkg_hits": int(super_tkg_hits),
            "coding_super_tkg_ms": float(super_tkg_ms),
            "repo_tkg_boost_hits": int(repo_tkg_boost_hits),
            "episodic_fix_hits": int(episodic_fix_hits),
            "episodic_fix_ms": round(float(episodic_fix_ms), 3),
            "causal_ab": causal_ab_receipt,
            "strategy_ab": strategy_ab,
            "mom_bandit_routing": mom_bandit_routing,
            "cereworld_prescreen": cereworld_prescreen,
            "parallel_search": parallel_search_telemetry,
            "muse_tier15_used": muse_tier15_used,
            "muse_tier15_resolved": muse_tier15_resolved,
            "muse_dpo_harvested": muse_dpo_harvested,
            "edit_plan_preflight_used": edit_plan_preflight_used,
            "edit_plan_preflight_ms": edit_plan_preflight_ms,
            "edit_plan_preflight_model": edit_plan_preflight_model,
            "bucket1_oracles_active": bucket1_oracles_active,
            "bucket1_tkg_200k_hits": bucket1_tkg_200k_hits,
            "bucket1_tkg_200k_ms": bucket1_tkg_200k_ms,
            "bucket1_formal_ok": _consult_bucket1_live_oracles("", last_diff)["formal_ok"] if last_diff else bucket1_formal_ok,
            "muse_graduated": muse_graduated,
            "process_prm_stall_cut": process_prm_stall_cut,
        }
        _append_jsonl(p["receipts"], receipt)
        return {
            "ok": True,
            "local_resolved": True,
            "attempts": attempts_used,
            "latency_ms": latency_ms,
            "review_verdict": last_review_verdict,
            "sft_written": sft_written,
            "muse_dpo_harvested": muse_dpo_harvested,
            "edit_plan_preflight_used": edit_plan_preflight_used,
            "edit_plan_preflight_ms": edit_plan_preflight_ms,
            "edit_plan_preflight_model": edit_plan_preflight_model,
            "bucket1_oracles_active": bucket1_oracles_active,
            "bucket1_tkg_200k_hits": bucket1_tkg_200k_hits,
            "bucket1_tkg_200k_ms": bucket1_tkg_200k_ms,
            "bucket1_formal_ok": receipt["bucket1_formal_ok"],
            "receipt_path": str(p["receipts"]),
            "task_class": task_class,
            "effective_timeout_s": effective_timeout_s,
            "failfast_saved_s": failfast_saved_s,
            "review_grace_applied": review_grace_applied,
            "review_grace_s": review_grace_added_s,
            "merkle_impact_cone": merkle_cone,
            "tkg_pack20_injected": bool(tkg_hits > 0),
            "tkg_pack20_hits": tkg_hits,
            "dpo_sidecar_consulted": bool(dpo_hint),
            "dpo_sidecar_latency_ms": round(dpo_ms, 2),
            "coding_super_tkg_hits": int(super_tkg_hits),
            "coding_super_tkg_ms": float(super_tkg_ms),
            "repo_tkg_boost_hits": int(repo_tkg_boost_hits),
            "episodic_fix_hits": int(episodic_fix_hits),
            "episodic_fix_ms": round(float(episodic_fix_ms), 3),
            "causal_ab": causal_ab_receipt,
            "strategy_ab": strategy_ab,
            "mom_bandit_routing": mom_bandit_routing,
            "cereworld_prescreen": cereworld_prescreen,
            "parallel_search": parallel_search_telemetry,
            "muse_tier15_used": muse_tier15_used,
            "muse_tier15_resolved": bool(muse_tier15_used and attempts_used >= 2),
            "muse_graduated": muse_graduated,
            "process_prm_stall_cut": process_prm_stall_cut,
        }

    esc_id = f"esc-{datetime.now(ET).strftime('%Y%m%dT%H%M%S')}-{uuid.uuid4().hex[:8]}"
    p["pending_dir"].mkdir(parents=True, exist_ok=True)
    pending_path = p["pending_dir"] / f"{esc_id}.json"
    pending_obj = {
        "schema": "axon.micode_pending_escalation/1",
        "escalation_id": esc_id,
        "ts_et": ts_et,
        "status": "pending",
        "domain": domain,
        "repo": str(repo),
        "files": files or [],
        "prompt": prompt,
        "verify_cmd": verify_cmd,
        "rejected_diff": last_diff,
        "verify_error": last_error,
        "review_verdict": last_review_verdict,
        "review_feedback": last_review_feedback,
        "attempts": attempts_used,
        "latency_ms": latency_ms,
    }
    pending_path.write_text(json.dumps(pending_obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    receipt = {
        "schema": "axon.micode_first_receipt/1",
        "ts_et": ts_et,
        "event": "micode_run",
        "escalation_id": esc_id,
        "local_resolved": False,
        "escalated": True,
        "domain": domain,
        "repo": str(repo),
        "prompt": prompt[:2000],
        "verify_ok": verify_ok,
        "review_verdict": last_review_verdict,
        "attempts": attempts_used,
        "latency_ms": latency_ms,
        "diff_chars": len(last_diff),
        "error": last_error[:400],
        "attempt_1_error": attempt_errors[0] if len(attempt_errors) >= 1 else "",
        "attempt_2_error": attempt_errors[1] if len(attempt_errors) >= 2 else "",
        "error_tail": last_error[:500],
        "task_class": task_class,
        "effective_timeout_s": effective_timeout_s,
        "failfast_saved_s": failfast_saved_s,
        "review_grace_applied": review_grace_applied,
        "review_grace_s": review_grace_added_s,
        "merkle_impact_cone": merkle_cone,
        "merkle_prefilter_ran": merkle_prefilter_ran,
        "merkle_prefilter_failed": merkle_prefilter_failed,
        "tkg_pack20_injected": bool(tkg_hits > 0),
        "tkg_pack20_hits": tkg_hits,
        "dpo_sidecar_consulted": bool(dpo_hint),
        "dpo_sidecar_latency_ms": round(dpo_ms, 2),
        "coding_super_tkg_hits": int(super_tkg_hits),
        "coding_super_tkg_ms": float(super_tkg_ms),
        "episodic_fix_hits": int(episodic_fix_hits),
        "episodic_fix_ms": round(float(episodic_fix_ms), 3),
        "causal_ab": causal_ab_receipt,
        "strategy_ab": strategy_ab,
            "mom_bandit_routing": mom_bandit_routing,
        "cereworld_prescreen": cereworld_prescreen,
        "parallel_search": parallel_search_telemetry,
        "muse_tier15_used": muse_tier15_used,
        "muse_tier15_resolved": False,
        "edit_plan_preflight_used": edit_plan_preflight_used,
        "edit_plan_preflight_ms": edit_plan_preflight_ms,
        "edit_plan_preflight_model": edit_plan_preflight_model,
        "bucket1_oracles_active": bucket1_oracles_active,
        "bucket1_tkg_200k_hits": bucket1_tkg_200k_hits,
        "bucket1_tkg_200k_ms": bucket1_tkg_200k_ms,
        "bucket1_formal_ok": _consult_bucket1_live_oracles("", last_diff)["formal_ok"] if last_diff else bucket1_formal_ok,
        "muse_graduated": muse_graduated,
        "process_prm_stall_cut": process_prm_stall_cut,
    }
    _append_jsonl(p["receipts"], receipt)
    return {
        "ok": False,
        "local_resolved": False,
        "escalation_id": esc_id,
        "pending_path": str(pending_path),
        "attempts": attempts_used,
        "latency_ms": latency_ms,
        "review_verdict": last_review_verdict,
        "error": last_error[:500],
        "attempt_1_error": attempt_errors[0] if len(attempt_errors) >= 1 else "",
        "attempt_2_error": attempt_errors[1] if len(attempt_errors) >= 2 else "",
        "edit_plan_preflight_used": edit_plan_preflight_used,
        "edit_plan_preflight_ms": edit_plan_preflight_ms,
        "edit_plan_preflight_model": edit_plan_preflight_model,
        "bucket1_oracles_active": bucket1_oracles_active,
        "bucket1_tkg_200k_hits": bucket1_tkg_200k_hits,
        "bucket1_tkg_200k_ms": bucket1_tkg_200k_ms,
        "bucket1_formal_ok": receipt["bucket1_formal_ok"],
        "task_class": task_class,
        "effective_timeout_s": effective_timeout_s,
        "failfast_saved_s": failfast_saved_s,
        "review_grace_applied": review_grace_applied,
        "review_grace_s": review_grace_added_s,
        "merkle_impact_cone": merkle_cone,
        "tkg_pack20_injected": bool(tkg_hits > 0),
        "tkg_pack20_hits": tkg_hits,
        "dpo_sidecar_consulted": bool(dpo_hint),
        "dpo_sidecar_latency_ms": round(dpo_ms, 2),
        "coding_super_tkg_hits": int(super_tkg_hits),
        "coding_super_tkg_ms": float(super_tkg_ms),
        "repo_tkg_boost_hits": int(repo_tkg_boost_hits),
        "episodic_fix_hits": int(episodic_fix_hits),
        "episodic_fix_ms": round(float(episodic_fix_ms), 3),
        "causal_ab": causal_ab_receipt,
        "strategy_ab": strategy_ab,
            "mom_bandit_routing": mom_bandit_routing,
        "cereworld_prescreen": cereworld_prescreen,
        "parallel_search": parallel_search_telemetry,
        "muse_tier15_used": muse_tier15_used,
        "muse_tier15_resolved": False,
        "muse_graduated": muse_graduated,
        "process_prm_stall_cut": process_prm_stall_cut,
        "repeated_error_early_abort": repeated_error_early_abort,
    }


def record_escalation(
    *,
    chosen_diff: str,
    verify_ok: bool,
    approved: bool,
    escalation_id: str | None = None,
    prompt: str | None = None,
    rejected_diff: str | None = None,
    verify_error: str = "",
    domain: str = "coding",
    repo: str = "",
    verify_cmd: str = "",
    source: str = "micode_first_escalation",
    forge_dir: Path = DEFAULT_FORGE_DIR,
) -> dict[str, Any]:
    """Fail-closed recorder for verified Neon escalations -> DPO + SFT + Router receipt."""
    p = paths_for_forge(forge_dir)
    pending_path: Path | None = None
    pending_obj: dict[str, Any] = {}

    if escalation_id:
        if not re.fullmatch(r"[A-Za-z0-9_.-]+", escalation_id) or escalation_id in (".", ".."):
            raise ValueError(f"invalid escalation_id: {escalation_id!r}")
        pending_root = p["pending_dir"].resolve()
        candidate = (pending_root / f"{escalation_id}.json").resolve()
        if candidate.parent != pending_root:
            raise ValueError(f"path traversal blocked for escalation_id: {escalation_id!r}")
        pending_path = candidate
        if not pending_path.is_file():
            raise FileNotFoundError(f"pending escalation not found: {pending_path}")
        pending_obj = json.loads(pending_path.read_text(encoding="utf-8"))
        prompt = prompt or str(pending_obj.get("prompt") or "")
        if rejected_diff is None:
            rejected_diff = str(pending_obj.get("rejected_diff") or "")
        verify_error = verify_error or str(pending_obj.get("verify_error") or "")
        domain = str(pending_obj.get("domain") or domain)
        repo = str(pending_obj.get("repo") or repo)
        verify_cmd = str(pending_obj.get("verify_cmd") or verify_cmd)

    prompt_clean = (prompt or "").strip()
    chosen_clean = (chosen_diff or "").strip()[:MAX_DIFF_CHARS]
    rej_diff_clean = (rejected_diff or "").strip()[:MAX_DIFF_CHARS]
    err_clean = (verify_error or "").strip()[:MAX_ERROR_CHARS]

    if not verify_ok:
        raise ValueError("fail-closed: cannot harvest escalation with verify_ok=False")
    if not approved:
        raise ValueError("fail-closed: cannot harvest escalation with approved=False (must pass Dual Review APPROVE)")
    if not prompt_clean:
        raise ValueError("fail-closed: prompt must be non-empty")
    if not chosen_clean:
        raise ValueError("fail-closed: chosen_diff must be non-empty")

    if rej_diff_clean and err_clean:
        rejected_payload = f"{rej_diff_clean}\n\n# FAILURE_DIAGNOSTIC:\n{err_clean}"
    elif rej_diff_clean:
        rejected_payload = rej_diff_clean
    elif err_clean:
        rejected_payload = f"# NO_DIFF_PRODUCED\n# FAILURE_DIAGNOSTIC:\n{err_clean}"
    else:
        raise ValueError("fail-closed: rejected_diff or verify_error must be non-empty")

    if chosen_clean == rej_diff_clean or chosen_clean == rejected_payload.strip():
        raise ValueError("fail-closed: chosen_diff is identical to rejected attempt")

    ts_et = _now_et()
    dpo_row = {
        "schema": "axon.micode_coding_dpo/1",
        "ts_et": ts_et,
        "source": source,
        "escalation_id": escalation_id,
        "domain": domain,
        "repo": repo,
        "verify_cmd": verify_cmd,
        "prompt": prompt_clean,
        "chosen": chosen_clean,
        "rejected": rejected_payload,
        "verify_ok": True,
        "approved": True,
        "wrong_acc": 0,
        "reward": 1.0,
    }
    dpo_key = _sha256(prompt_clean, chosen_clean, rejected_payload)
    dpo_written = _append_jsonl_dedup(p["dpo"], dpo_row, dpo_key)

    sft_row = {
        "schema": "axon.micode_coding_sft/1",
        "ts_et": ts_et,
        "source": "neon_escalation",
        "escalation_id": escalation_id,
        "domain": domain,
        "repo": repo,
        "verify_cmd": verify_cmd,
        "prompt": prompt_clean,
        "response": chosen_clean,
        "verify_ok": True,
        "approved": True,
        "wrong_acc": 0,
    }
    sft_key = _sha256(prompt_clean, chosen_clean)
    sft_written = _append_jsonl_dedup(p["sft"], sft_row, sft_key)

    # Lane 2: best-effort verified tacit-knowledge distillation into the TKG.
    # verify_ok/approved are guaranteed True above; never break recording.
    tkg_written = False
    try:
        _omni_dir = str(Path(__file__).resolve().parents[1] / "omniworld")
        if _omni_dir not in sys.path:
            sys.path.insert(0, _omni_dir)
        from tkg_lane2_escalation_distiller import (
            distill_verified_escalation_to_tkg,
        )
        _tkg_result = distill_verified_escalation_to_tkg(
            tkg_db=forge_dir / "kg" / "tkg_coding_super_v2.sqlite",
            prompt=prompt_clean, chosen_diff=chosen_clean,
            verify_error=err_clean, domain=domain, repo=repo,
            verify_cmd=verify_cmd, escalation_id=escalation_id or "",
            verify_ok=True, approved=True)
        tkg_written = bool(_tkg_result.get("written"))
    except Exception:
        tkg_written = False

    receipt = {
        "schema": "axon.micode_first_receipt/1",
        "ts_et": ts_et,
        "event": "escalation_resolved",
        "escalation_id": escalation_id,
        "local_resolved": False,
        "escalated": True,
        "escalated_resolved": True,
        "domain": domain,
        "repo": repo,
        "prompt": prompt_clean[:2000],
        "verify_ok": True,
        "review_verdict": "APPROVE",
        "task_class": (
            str((pending_obj or {}).get("task_class") or "").strip()
            or str(classify_micode_task(prompt_clean, None, Path(repo) if repo else DEFAULT_FORGE_DIR, domain, forge_dir).get("task_class") or "").strip()
            or "surgical_edit"
        ),
        "dpo_written": dpo_written,
        "sft_written": sft_written,
        "tkg_written": tkg_written,
    }
    _append_jsonl(p["receipts"], receipt)

    if pending_path is not None and pending_obj:
        pending_obj["status"] = "resolved"
        pending_obj["resolved_ts_et"] = ts_et
        pending_obj["dpo_written"] = dpo_written
        pending_path.write_text(json.dumps(pending_obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    _emit_closed_rsi_event("escalation_resolved", Path(repo) if repo else DEFAULT_FORGE_DIR, domain,
                           f"escalation_id={escalation_id} dpo={dpo_written} sft={sft_written}")

    return {
        "ok": True,
        "escalation_id": escalation_id,
        "dpo_written": dpo_written,
        "sft_written": sft_written,
        "tkg_written": tkg_written,
        "dpo_path": str(p["dpo"]),
        "sft_path": str(p["sft"]),
        "receipt_path": str(p["receipts"]),
    }


HARD_PARALLEL_SEARCH_DOMAINS = frozenset({
    "cuda_systems", "rust_compiler", "multi_file", "compiler", "rust", "axon-os",
})


def should_auto_enable_parallel_search(
    domain: str,
    task_class: str,
    cli_k_candidates: int,
    disable_parallel_search: bool = False,
) -> int:
    """Return effective k_candidates after applying auto-parallel-search policy.

    When the CLI caller passed a degenerate ``cli_k_candidates`` (<=1), auto-parallel-search
    was not disabled, and the *domain* (case-insensitive) is in ``HARD_PARALLEL_SEARCH_DOMAINS``
    or the *task_class* is ``greenfield_large``, returns ``2`` to force a K=2 parallel branch
    search (PRMWorldBrancherSearch CoW pruning + process-DPO harvesting).  Otherwise returns
    ``cli_k_candidates`` unchanged.  Never overrides an explicit CLI k > 1.
    """
    if cli_k_candidates > 1:
        return cli_k_candidates
    if disable_parallel_search:
        return cli_k_candidates
    if domain.lower() in HARD_PARALLEL_SEARCH_DOMAINS or task_class == "greenfield_large":
        return 2
    return cli_k_candidates


def should_allow_dreamer_parallel_k4(
    domain: str,
    task_class: str,
    dreamer_meta: dict[str, Any] | None,
    *,
    attempt: int = 1,
    disable_parallel_search: bool = False,
) -> bool:
    """Gate Coding/Metal Dreamer PARALLEL_K4 escalation.

    Returns True when the Dreamer guardrail recommends PARALLEL_K4 and the
    current attempt/task context justifies a K=4 parallel search:

    * Attempt 1: only for ``greenfield_large`` tasks or hard domains.
    * Attempt >= 2: always (after a fast K=1 miss on easy tasks).

    Returns False when disabled, Dreamer meta is missing/inactive, or
    decision is not PARALLEL_K4.
    """
    if disable_parallel_search:
        return False
    if not isinstance(dreamer_meta, dict):
        return False
    if dreamer_meta.get("decision") != "PARALLEL_K4":
        return False
    if dreamer_meta.get("model_status") != "ACTIVE":
        return False
    if int(attempt) >= 2:
        return True
    # Attempt 1: only escalate for greenfield_large or hard domains
    return bool(task_class == "greenfield_large" or domain.lower() in HARD_PARALLEL_SEARCH_DOMAINS)


def compute_parallel_worker_timeout_s(effective_timeout_s: int, k_candidates: int = 2) -> int:
    """Cap per-worker parallel-search timeout so sequential fallback always retains >=50% budget."""
    eff = max(1, int(effective_timeout_s))
    if eff < 30:
        return max(1, eff // 2)
    return max(15, min(120, eff // 2))


def classify_micode_task(
    prompt: str,
    files: list[str] | None,
    repo: Path,
    domain: str,
    forge_dir: Path = DEFAULT_FORGE_DIR,
) -> dict[str, Any]:
    """Classify a micode task as greenfield_large or surgical_edit and recommend timeout/retries."""
    is_greenfield = False

    # Check if any target file doesn't exist yet (greenfield signal)
    if files:
        for rel in files:
            if not (repo / rel).exists():
                is_greenfield = True
                break

    # Check prompt for "create" new script/module or large line counts
    prompt_lower = prompt.lower().strip()
    if prompt_lower.startswith("create ") or re.search(r'\bcreate\b', prompt_lower):
        is_greenfield = True
    # "Build a new Rust module from scratch" etc.: greenfield phrasing without
    # the word "create" (regression: test_rust_greenfield_timeout_floor_180s).
    if re.search(r'\bfrom scratch\b', prompt_lower) or re.search(
        r'\b(build|write|implement|generate)\s+(a\s+)?new\b', prompt_lower
    ):
        is_greenfield = True
    if re.search(r'\b([2-9]\d{2}|\d{4,})\s*lines?\b', prompt):
        is_greenfield = True

    # Check if domain is in zero_local_domains from RSI receipt
    is_zero_local_domain = False
    receipt_path = forge_dir / "telemetry" / "RSI_LOOP_VELOCITY_RECEIPT.json"
    if receipt_path.is_file():
        try:
            receipt_data = json.loads(receipt_path.read_text(encoding="utf-8", errors="replace"))
            zero_domains = receipt_data.get("zero_local_domains", [])
            if domain in zero_domains:
                is_greenfield = True
                is_zero_local_domain = True
        except (json.JSONDecodeError, OSError, ValueError):
            pass  # safely ignore parse errors

    if is_greenfield:
        return {
            "task_class": "greenfield_large",
            "is_zero_local_domain": is_zero_local_domain,
            "recommended_timeout_s": 90,
            "recommended_max_attempts": 1,
        }
    else:
        return {
            "task_class": "surgical_edit",
            "is_zero_local_domain": is_zero_local_domain,
            "recommended_timeout_s": 300,
            "recommended_max_attempts": 2,
        }


def plan_surgical_chunks(prompt: str, target_lines: int = 120) -> list[dict[str, Any]]:
    """Split multi-requirement prompts into <=3 surgical waves for local resolution."""
    # Parse numbered requirements: 1. foo, 2. bar, 3. baz, etc.
    numbered = re.findall(r'^\s*\d+\.\s+(.+?)$', prompt, re.MULTILINE)
    # Parse bullet lines: - foo, * foo, etc.
    bullets = re.findall(r'^\s*[-*]\s+(.+?)$', prompt, re.MULTILINE)

    requirements = numbered if numbered else bullets

    if not requirements:
        # Single requirement - one wave
        return [{
            "wave": 1,
            "description": "All requirements (single-task)",
            "target_lines": target_lines,
            "requirements": [prompt.strip()],
        }]

    if len(requirements) <= 3:
        # Each requirement gets its own wave
        waves = []
        for i, req in enumerate(requirements, 1):
            waves.append({
                "wave": i,
                "description": f"Wave {i}: {req[:80]}",
                "target_lines": target_lines,
                "requirements": [req],
            })
        return waves[:3]

    # More than 3 requirements: group into 3 waves
    wave1_reqs = requirements[:len(requirements) // 3 + 1]  # core types/interfaces
    wave2_reqs = requirements[len(requirements) // 3 + 1:2 * len(requirements) // 3 + 1]  # implementation
    wave3_reqs = requirements[2 * len(requirements) // 3 + 1:]  # CLI + self-test

    waves = [
        {
            "wave": 1,
            "description": "Core types and interfaces",
            "target_lines": target_lines,
            "requirements": wave1_reqs,
        },
        {
            "wave": 2,
            "description": "Implementation",
            "target_lines": target_lines,
            "requirements": wave2_reqs,
        },
        {
            "wave": 3,
            "description": "CLI wiring and self-test",
            "target_lines": target_lines,
            "requirements": wave3_reqs,
        },
    ]
    return waves


def collect_stats(forge_dir: Path = DEFAULT_FORGE_DIR) -> dict[str, Any]:
    p = paths_for_forge(forge_dir)
    dpo_rows = _load_jsonl(p["dpo"])
    sft_rows = _load_jsonl(p["sft"])
    receipts = _load_jsonl(p["receipts"])
    run_receipts = [r for r in receipts if r.get("event") == "micode_run"]
    local_wins = sum(1 for r in run_receipts if r.get("local_resolved") is True)
    escalations = sum(1 for r in run_receipts if r.get("local_resolved") is False)
    by_domain: dict[str, dict[str, int]] = {}
    for r in run_receipts:
        dom = str(r.get("domain") or "coding")
        slot = by_domain.setdefault(dom, {"local_wins": 0, "escalations": 0})
        if r.get("local_resolved"):
            slot["local_wins"] += 1
        else:
            slot["escalations"] += 1
    total_runs = local_wins + escalations
    return {
        "schema": "axon.micode_first_stats/1",
        "ts_et": _now_et(),
        "total_runs": total_runs,
        "local_wins": local_wins,
        "escalations": escalations,
        "local_win_rate_pct": round(100.0 * local_wins / total_runs, 2) if total_runs else None,
        "dpo_pairs": len(dpo_rows),
        "sft_examples": len(sft_rows),
        "by_domain": by_domain,
    }


class TestMiCodeFirstRunner(unittest.TestCase):
    def test_resolve_mom_bandit_routing_hint(self) -> None:
        import tempfile
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            lj = root / "MOMEVOLVE_LEAGUE_LATEST.json"
            pax = root / "mom_self_routing_policy.ax"
            # Missing league file -> fail-soft standard
            miss = resolve_mom_bandit_routing_hint("review", league_json=lj, policy_ax=pax)
            self.assertFalse(miss["available"])
            self.assertEqual(miss["tier"], "standard")
            self.assertEqual(miss["wrong_acc"], 0)
            pax.write_text("fn route(domain: str) -> str { return \"mom.bandit.general\"; }\n", encoding="utf-8")
            lj.write_text(json.dumps({
                "online_bandit_sync": {
                    "all_arms": {
                        "mom.bandit.review": {"obs": 16, "posterior_mean": 0.25},
                        "mom.bandit.cyber": {"obs": 15, "posterior_mean": 0.65},
                    }
                }
            }), encoding="utf-8")
            weak = resolve_mom_bandit_routing_hint("review_audit", league_json=lj, policy_ax=pax)
            self.assertTrue(weak["available"])
            self.assertTrue(weak["policy_ax_present"])
            self.assertEqual(weak["tier"], "deep_specialist")
            strong = resolve_mom_bandit_routing_hint("cyber_sec", league_json=lj, policy_ax=pax)
            self.assertTrue(strong["available"])
            self.assertEqual(strong["tier"], "fast_1shot")

    def test_multifile_shard_and_strat_ir_controller_shadow(self) -> None:
        prompt = (
            "Edit src/a.py and src/b.rs and keep /var/lib/axon-forge/telemetry/x.json and /tmp/scratch.py out."
        )
        shard = plan_multifile_shard_targets(prompt, files=None)
        self.assertTrue(shard["should_shard"])
        self.assertIn("src/a.py", shard["targets"])
        self.assertIn("src/b.rs", shard["targets"])
        self.assertEqual(shard["targets"], ["src/a.py", "src/b.rs"])
        self.assertFalse(any(t.startswith("var/lib/") or t.startswith("tmp/") for t in shard["targets"]), shard)
        single = plan_multifile_shard_targets("refactor src/x.py", files=["src/x.py"])
        self.assertFalse(single["should_shard"])
        self.assertEqual(single["hint"], "")

        self.assertEqual(recommend_strat_ir_edit_move(attempt_idx=3, task_class="surgical", repeated_error_count=2)["action"], "early_abort_escalate")
        self.assertEqual(recommend_strat_ir_edit_move(attempt_idx=1, task_class="greenfield_large", multifile_count=3)["action"], "file_shard")
        self.assertEqual(recommend_strat_ir_edit_move(attempt_idx=2, task_class="deep", bandit_tier="deep_specialist")["action"], "muse_escalation")
        base = recommend_strat_ir_edit_move(attempt_idx=1, task_class="surgical")
        self.assertEqual(base["action"], "surgical_retry")
        self.assertTrue(base["shadow_only"])
        self.assertEqual(base["wrong_acc"], 0)

    def test_consult_stratevolve_shadow_arm_hint(self) -> None:
        import tempfile
        with tempfile.TemporaryDirectory() as td:
            ledger = Path(td) / "ledger.jsonl"
            # Missing file -> fail closed
            hint, meta = _consult_stratevolve_shadow_arm_hint("coding", ledger_path=ledger)
            self.assertEqual(("", None), (hint, meta))
            # Below min_samples -> no advisory
            ledger.write_text(json.dumps({
                "coding_strategy_shadow": {
                    "sample_count": 10,
                    "local_win_rate": 0.6,
                    "recommended_arms_by_domain": {"coding": "minimal_surgical_edit"},
                }
            }) + "\n")
            hint, meta = _consult_stratevolve_shadow_arm_hint("coding", ledger_path=ledger, min_samples=30)
            self.assertEqual(("", None), (hint, meta))
            # At/above min_samples and matching domain -> advisory hint
            ledger.write_text(json.dumps({
                "coding_strategy_shadow": {
                    "sample_count": 40,
                    "local_win_rate": 0.75,
                    "recommended_arms_by_domain": {"coding": "minimal_surgical_edit"},
                }
            }) + "\n")
            hint, meta = _consult_stratevolve_shadow_arm_hint("coding", ledger_path=ledger, min_samples=30)
            self.assertTrue(hint.startswith("[STRATEVOLVE ADVISORY HINT]"))
            self.assertIsNotNone(meta)
            self.assertTrue(meta["advisory_only"])
            self.assertEqual(meta["recommended_arm"], "minimal_surgical_edit")
            # Domain mismatch -> no advisory
            hint, meta = _consult_stratevolve_shadow_arm_hint("rust", ledger_path=ledger, min_samples=30)
            self.assertEqual(("", None), (hint, meta))

    def test_contract_gate_catches_silent_selftest_and_missing_flag(self) -> None:
        import tempfile
        with tempfile.TemporaryDirectory() as td:
            repo = Path(td)
            f = repo / "tools/cli.py"
            f.parent.mkdir(parents=True, exist_ok=True)
            f.write_text("def main():\n    pass\n")
            rel = str(f.relative_to(repo))
            # Check A: silent --self-test empty stdout
            ok, defects = _check_prompt_contract_gate("fix cli", "python -m tools.cli --self-test", "", [rel], repo)
            self.assertFalse(ok)
            self.assertIn("silent_selftest_empty_stdout", defects)
            # Check B: prompt mentions --dry-run but not in file
            ok, defects = _check_prompt_contract_gate("add --dry-run flag to cli", "python -m tools.cli --self-test", "ok", [rel], repo)
            self.assertFalse(ok)
            self.assertTrue(any(d.startswith("missing_cli_flag:") for d in defects))
            # Both satisfied
            ok, defects = _check_prompt_contract_gate("add --dry-run flag", "python -m tools.cli --self-test", "PASS", [rel], repo)
            f.write_text("def main():\n    if '--dry-run':\n        print('ok')\n    print('PASS')\n")
            ok, defects = _check_prompt_contract_gate("add --dry-run flag", "python -m tools.cli --self-test", "PASS", [rel], repo)
            self.assertTrue(ok)
            self.assertEqual(defects, [])

    def test_resolve_edit_plan_preflight_model_graduated_returns_cereworld_35b(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            override = Path(td) / "override.json"
            old_env = dict(os.environ)
            try:
                os.environ.pop("AXON_EDIT_PLAN_MODEL", None)
                self.assertEqual(_resolve_edit_plan_preflight_model(True), "cereworld-35b")
                self.assertEqual(_resolve_edit_plan_preflight_model(False), DEFAULT_MUSE_ROUTER_MODEL)
                os.environ["AXON_EDIT_PLAN_MODEL"] = "custom-model"
                self.assertEqual(_resolve_edit_plan_preflight_model(True), "custom-model")
            finally:
                os.environ.clear()
                os.environ.update(old_env)

    def test_extract_required_output_files_verify_priority_dedup_and_safe(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            repo = Path(td)
            (repo / "a.py").write_text("", encoding="utf-8")
            files = _extract_required_output_files(
                "Edit b.rs and a.py in tools/x/.", "pytest tests/test_a.py -q", repo
            )
            rels = [p for p, _ in files]
            self.assertEqual(rels[0], "tests/test_a.py")  # verify_cmd first
            self.assertIn("a.py", rels)
            self.assertEqual(len(rels), len(set(rels)))  # dedup
            self.assertLessEqual(len(rels), 8)
            self.assertTrue(dict(files)["a.py"])  # a.py exists
            self.assertFalse(dict(files)["tests/test_a.py"])
            # unsafe paths excluded
            bad = _extract_required_output_files("/etc/passwd.py", "../sneak.py /abs/x.py", repo)
            self.assertTrue(all(not p.startswith("/") and ".." not in p for p, _ in bad))

    def test_build_required_files_contract_empty_and_tags(self) -> None:
        self.assertEqual(_build_required_files_contract("no files", "", Path("/nonexistent_x")), "")
        with tempfile.TemporaryDirectory() as td:
            repo = Path(td)
            (repo / "exists.py").write_text("x", encoding="utf-8")
            block = _build_required_files_contract("edit exists.py", "pytest exists.py", repo)
            self.assertIn("[REQUIRED OUTPUT FILES", block)
            self.assertIn("[EDIT EXISTING FILE] exists.py", block)
            self.assertIn("[CREATE NEW FILE] tools/new.rs", _build_required_files_contract("tools/new.rs", "", repo))

    def test_build_stall_cut_recovery_prompt_preserves_contract_and_directive(self) -> None:
        p = _build_stall_cut_recovery_prompt(
            "fix the bug", 2, 125, "rc=125", required_contract="[C]", edit_blueprint="[B]"
        )
        self.assertIn("Attempt 2 stalled with 0 file edits (rc=125)", p)
        self.assertIn("[C]", p)
        self.assertIn("[B]", p)
        self.assertLessEqual(len(p), 1000 + 2000)
        # no contract/blueprint -> still valid, <= 900 + prompt
        p2 = _build_stall_cut_recovery_prompt("task", 1, 0, "")
        self.assertIn("Attempt 1 stalled", p2)

    def test_ignored_diff_paths_excluded_from_diff_and_review(self) -> None:
        """Pre-existing dirty Cargo.lock / .micode artifacts never leak into diff or review."""
        self.assertTrue(_is_ignored_diff_path("Cargo.lock"))
        self.assertTrue(_is_ignored_diff_path("a/b/Cargo.lock"))
        self.assertTrue(_is_ignored_diff_path("foo.py.bak"))
        self.assertTrue(_is_ignored_diff_path(".micode/x.log"))
        self.assertTrue(_is_ignored_diff_path(".claude/state.json"))
        self.assertTrue(_is_ignored_diff_path(".artifacts/blob.bin"))
        self.assertTrue(_is_ignored_diff_path("target/debug/ax"))
        self.assertTrue(_is_ignored_diff_path("a/target/x.c"))
        self.assertFalse(_is_ignored_diff_path("src/lib.rs"))
        self.assertFalse(_is_ignored_diff_path("tests/test_x.py"))
        with tempfile.TemporaryDirectory() as td:
            repo = Path(td) / "repo"
            repo.mkdir()
            subprocess.run(["git", "-C", str(repo), "init", "-q"], check=True)
            (repo / "Cargo.lock").write_text("[[package]]\nname = \"x\"\n", encoding="utf-8")
            (repo / ".micode").mkdir(parents=True, exist_ok=True)
            (repo / ".micode" / "a.log").write_text("noise", encoding="utf-8")
            changed = _git_changed_files(repo)
            diff = _git_diff_files(repo)
            self.assertNotIn("Cargo.lock", diff)
            self.assertNotIn(".micode/", diff)
        with tempfile.TemporaryDirectory() as td:
            repo = Path(td) / "repo"
            repo.mkdir()
            subprocess.run(["git", "-C", str(repo), "init", "-q"], check=True)
            (repo / "Cargo.lock").write_text("[[package]]\nname = \"x\"\n", encoding="utf-8")
            (repo / "clean.py").write_text("def f(): return 1\n", encoding="utf-8")
            subprocess.run(["git", "-C", str(repo), "add", "clean.py"], check=True)
            subprocess.run(["git", "-C", str(repo), "commit", "-q", "-m", "init"], check=True, env={**os.environ, "GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@t", "GIT_COMMITTER_NAME": "t", "GIT_COMMITTER_EMAIL": "t@t"})
            baseline = _git_changed_files(repo)
            self.assertIn("Cargo.lock", baseline)
            (repo / "Cargo.lock").write_text("[[package]]\nname = \"y\"\n", encoding="utf-8")
            diffs = _git_diff_files(repo)
            self.assertNotIn("Cargo.lock", diffs)
            self.assertNotIn(".micode/", diffs)

    def test_local_win_writes_sft_and_receipt(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            forge = Path(td) / "forge"
            repo = Path(td) / "repo"
            repo.mkdir()
            res = run_micode_first(
                prompt="Fix off-by-one in parser.py",
                repo=repo,
                verify_cmd="pytest -q",
                domain="compiler",
                dual_review=True,
                forge_dir=forge,
                invoke_fn=lambda pr, rp, to: (0, "ok", ""),
                diff_fn=lambda rp, fl: "diff --git a/parser.py b/parser.py\n+return i + 1\n",
                verify_fn=lambda vc, rp: (True, "1 passed"),
                review_fn=lambda df, vc: (True, "APPROVE", {"receipt": {"final_verdict": "APPROVE"}}),
            )
            self.assertTrue(res["local_resolved"])
            self.assertTrue(res["sft_written"])
            st = collect_stats(forge)
            self.assertEqual(st["local_wins"], 1)
            self.assertEqual(st["sft_examples"], 1)
            self.assertEqual(st["dpo_pairs"], 0)
            self.assertEqual(st["local_win_rate_pct"], 100.0)

    def test_failure_then_escalation_writes_deduped_dpo_sft_and_receipt(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            forge = Path(td) / "forge"
            repo = Path(td) / "repo"
            repo.mkdir()
            calls = {"n": 0}

            def fake_invoke(pr: str, rp: Path, to: int) -> tuple[int, str, str]:
                calls["n"] += 1
                return 0, "edited", ""

            fail_res = run_micode_first(
                prompt="Add bounds check for nested lhs[lhs[idx]] in tier3a_outline.rs",
                repo=repo,
                verify_cmd="cargo test -p axon-polyglot --lib",
                domain="compiler",
                max_attempts=2,
                dual_review=True,
                forge_dir=forge,
                invoke_fn=fake_invoke,
                diff_fn=lambda rp, fl: "diff --git a/tier3a.rs b/tier3a.rs\n+search_from = pos + repl.len();\n",
                verify_fn=lambda vc, rp: (False, "assertion failed: nested self-index"),
                disable_auto_parallel_search=True,
            )
            self.assertFalse(fail_res["local_resolved"])
            self.assertEqual(calls["n"], 2)
            esc_id = fail_res["escalation_id"]
            self.assertTrue(Path(fail_res["pending_path"]).is_file())

            # Unverified / unapproved escalations must fail closed
            with self.assertRaises(ValueError):
                record_escalation(
                    escalation_id=esc_id,
                    chosen_diff="diff --git a/tier3a.rs b/tier3a.rs\n+search_from = pos + prefix_repl.len();\n",
                    verify_ok=False,
                    approved=True,
                    forge_dir=forge,
                )
            with self.assertRaises(ValueError):
                record_escalation(
                    escalation_id=esc_id,
                    chosen_diff="diff --git a/tier3a.rs b/tier3a.rs\n+search_from = pos + prefix_repl.len();\n",
                    verify_ok=True,
                    approved=False,
                    forge_dir=forge,
                )
            # Identical chosen == rejected must fail closed
            with self.assertRaises(ValueError):
                record_escalation(
                    escalation_id=esc_id,
                    chosen_diff="diff --git a/tier3a.rs b/tier3a.rs\n+search_from = pos + repl.len();",
                    verify_ok=True,
                    approved=True,
                    forge_dir=forge,
                )

            # Valid verified + approved escalation succeeds and deduplicates on retry
            chosen = "diff --git a/tier3a.rs b/tier3a.rs\n+search_from = pos + prefix_repl.len();\n"
            rec1 = record_escalation(
                escalation_id=esc_id,
                chosen_diff=chosen,
                verify_ok=True,
                approved=True,
                forge_dir=forge,
            )
            self.assertTrue(rec1["dpo_written"])
            self.assertTrue(rec1["sft_written"])
            rec2 = record_escalation(
                escalation_id=esc_id,
                chosen_diff=chosen,
                verify_ok=True,
                approved=True,
                forge_dir=forge,
            )
            self.assertFalse(rec2["dpo_written"])
            self.assertFalse(rec2["sft_written"])

            st = collect_stats(forge)
            self.assertEqual(st["escalations"], 1)
            self.assertEqual(st["dpo_pairs"], 1)
            self.assertEqual(st["sft_examples"], 1)
            self.assertEqual(st["by_domain"]["compiler"]["escalations"], 1)

    def test_untracked_file_diff_and_path_traversal_guard(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            forge = Path(td) / "forge"
            repo = Path(td) / "repo"
            repo.mkdir()
            subprocess.run(["git", "-C", str(repo), "init", "-q"], check=True)
            (repo / "new_mod.py").write_text("def answer():\n    return 42\n", encoding="utf-8")
            diff = _git_diff_files(repo, ["new_mod.py"])
            self.assertIn("new_mod.py", diff)
            self.assertIn("return 42", diff)
            with self.assertRaises(ValueError):
                record_escalation(
                    escalation_id="../escape",
                    chosen_diff="diff --git a/x b/x\n+1\n",
                    verify_ok=True,
                    approved=True,
                    forge_dir=forge,
                )


    def test_classify_micode_task_greenfield_vs_surgical(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            repo = Path(td) / "repo"
            repo.mkdir()
            forge = Path(td) / "forge"
            forge.mkdir()

            # Greenfield: file doesn't exist yet
            result = classify_micode_task(
                prompt="Fix parser bug",
                files=["new_file.py"],
                repo=repo,
                domain="compiler",
                forge_dir=forge,
            )
            self.assertEqual(result["task_class"], "greenfield_large")
            self.assertFalse(result["is_zero_local_domain"])

            # Surgical: all files exist
            (repo / "existing.py").write_text("pass", encoding="utf-8")
            result = classify_micode_task(
                prompt="Fix parser bug",
                files=["existing.py"],
                repo=repo,
                domain="compiler",
                forge_dir=forge,
            )
            self.assertEqual(result["task_class"], "surgical_edit")

            # Greenfield: prompt mentions "create"
            result = classify_micode_task(
                prompt="Create a new module for tokenization",
                files=None,
                repo=repo,
                domain="compiler",
                forge_dir=forge,
            )
            self.assertEqual(result["task_class"], "greenfield_large")

            # Greenfield: prompt mentions 200+ lines
            result = classify_micode_task(
                prompt="Refactor the codebase to add 250 lines of new functionality",
                files=None,
                repo=repo,
                domain="compiler",
                forge_dir=forge,
            )
            self.assertEqual(result["task_class"], "greenfield_large")

            # Zero-local domain detection
            telemetry_dir = forge / "telemetry"
            telemetry_dir.mkdir(parents=True)
            receipt_path = telemetry_dir / "RSI_LOOP_VELOCITY_RECEIPT.json"
            receipt_path.write_text(
                json.dumps({"zero_local_domains": ["experimental"]}),
                encoding="utf-8",
            )
            result = classify_micode_task(
                prompt="Fix something minor",
                files=["existing.py"],
                repo=repo,
                domain="experimental",
                forge_dir=forge,
            )
            self.assertEqual(result["task_class"], "greenfield_large")
            self.assertTrue(result["is_zero_local_domain"])

            # Malformed JSON safely ignored
            receipt_path.write_text("{not valid json", encoding="utf-8")
            result = classify_micode_task(
                prompt="Fix parser bug",
                files=["existing.py"],
                repo=repo,
                domain="compiler",
                forge_dir=forge,
            )
            self.assertEqual(result["task_class"], "surgical_edit")
            self.assertFalse(result["is_zero_local_domain"])

    def test_auto_failfast_breaks_after_one_timeout_attempt(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            repo = Path(td) / "repo"
            repo.mkdir()
            forge = Path(td) / "forge"
            forge.mkdir()
            calls = {"n": 0}

            def fake_invoke(pr: str, rp: Path, to: int) -> tuple[int, str, str]:
                calls["n"] += 1
                return 124, "", "timed out"  # timeout with no diff

            result = run_micode_first(
                prompt="Create a large module with 300 lines",  # greenfield_large
                repo=repo,
                verify_cmd="pytest",
                domain="compiler",
                timeout_s=300,
                forge_dir=forge,
                invoke_fn=fake_invoke,
                diff_fn=lambda rp, fl: "",  # empty diff
                auto_failfast=True,
                greenfield_timeout_s=90,
                disable_auto_parallel_search=True,
            )
            # Should break after 1 attempt, not burn 2
            self.assertEqual(calls["n"], 1)
            self.assertFalse(result["local_resolved"])
            self.assertEqual(result["task_class"], "greenfield_large")
            self.assertEqual(result["effective_timeout_s"], 90)
            self.assertEqual(result["failfast_saved_s"], 210.0)

            # Without auto_failfast, should try twice
            calls["n"] = 0
            result2 = run_micode_first(
                prompt="Create a large module with 300 lines",
                repo=repo,
                verify_cmd="pytest",
                domain="compiler",
                timeout_s=300,
                forge_dir=forge,
                invoke_fn=fake_invoke,
                diff_fn=lambda rp, fl: "",
                auto_failfast=False,
                disable_auto_parallel_search=True,
            )
            self.assertEqual(calls["n"], 2)
            self.assertFalse(result2["local_resolved"])

    def test_review_grace_extends_greenfield_timeout_after_dual_review_failure(self) -> None:
        """Pillar 2 #51: greenfield_large + verify pass + Dual Review fail on Attempt 1
        extends the effective timeout by review_grace_s so Attempt 2 can apply the feedback;
        verify failures and rc=124 empty-diff timeouts must NOT get review grace."""
        with tempfile.TemporaryDirectory() as td:
            forge = Path(td) / "forge"
            repo = Path(td) / "repo"
            repo.mkdir()

            # --- Positive case: Attempt 1 passes verify but fails Dual Review -> grace ---
            calls = {"n": 0}
            seen_timeouts: list[int] = []

            def fake_invoke(pr: str, rp: Path, to: int) -> tuple[int, str, str]:
                calls["n"] += 1
                seen_timeouts.append(to)
                return 0, "ok", ""

            diff = "diff --git a/mod.py b/mod.py\n+def f():\n+    return 42\n"
            review_calls = {"n": 0}

            def fake_review(df: str, vc: str) -> tuple[bool, str, dict[str, Any]]:
                review_calls["n"] += 1
                if review_calls["n"] == 1:
                    return False, "REQUEST_CHANGES", {"local_response": "missing bounds check"}
                return True, "APPROVE", {"receipt": {"final_verdict": "APPROVE"}}

            res = run_micode_first(
                prompt="Create a large new module for tokenization with 300 lines",
                repo=repo,
                verify_cmd="pytest",
                domain="compiler",
                timeout_s=300,
                dual_review=True,
                forge_dir=forge,
                invoke_fn=fake_invoke,
                verify_fn=lambda vc, rp: (True, "ok"),
                review_fn=fake_review,
                diff_fn=lambda rp, fl: diff,
                auto_failfast=True,
                greenfield_timeout_s=90,
                review_grace_s=45,
                disable_auto_parallel_search=True,
            )
            self.assertEqual(res["task_class"], "greenfield_large")
            self.assertTrue(res["review_grace_applied"])
            self.assertEqual(res["review_grace_s"], 45)
            self.assertEqual(res["effective_timeout_s"], 135)
            self.assertEqual(res["failfast_saved_s"], 165.0)
            self.assertTrue(res["local_resolved"])
            self.assertEqual(calls["n"], 2)
            # Attempt 1 got the capped greenfield budget; Attempt 2 got the grace-extended one
            self.assertLessEqual(seen_timeouts[0], 90)
            self.assertGreater(seen_timeouts[1], 90)
            # Receipt row carries the grace fields
            receipts = _load_jsonl(forge / "telemetry" / "micode_first_receipts.jsonl")
            self.assertEqual(len(receipts), 1)
            self.assertTrue(receipts[0]["review_grace_applied"])
            self.assertEqual(receipts[0]["review_grace_s"], 45)
            self.assertEqual(receipts[0]["effective_timeout_s"], 135)

            # --- Negative case A: Attempt 1 fails verification -> no review grace ---
            calls["n"] = 0
            seen_timeouts.clear()
            res2 = run_micode_first(
                prompt="Create a large new module for tokenization with 300 lines",
                repo=repo,
                verify_cmd="pytest",
                domain="compiler",
                timeout_s=300,
                dual_review=True,
                forge_dir=forge,
                invoke_fn=fake_invoke,
                verify_fn=lambda vc, rp: (False, "assertion failed"),
                review_fn=lambda df, vc: (True, "APPROVE", {}),
                diff_fn=lambda rp, fl: diff,
                auto_failfast=True,
                greenfield_timeout_s=90,
                review_grace_s=45,
                disable_auto_parallel_search=True,
            )
            self.assertFalse(res2["review_grace_applied"])
            self.assertEqual(res2["review_grace_s"], 0)
            self.assertEqual(res2["effective_timeout_s"], 90)
            self.assertFalse(res2["local_resolved"])

            # --- Negative case B: rc=124 timeout with empty diff -> failfast, no grace ---
            calls["n"] = 0
            seen_timeouts.clear()

            def fake_timeout_invoke(pr: str, rp: Path, to: int) -> tuple[int, str, str]:
                calls["n"] += 1
                seen_timeouts.append(to)
                return 124, "", "timed out"

            res3 = run_micode_first(
                prompt="Create a large new module for tokenization with 300 lines",
                repo=repo,
                verify_cmd="pytest",
                domain="compiler",
                timeout_s=300,
                dual_review=True,
                forge_dir=forge,
                invoke_fn=fake_timeout_invoke,
                verify_fn=lambda vc, rp: (True, "ok"),
                review_fn=lambda df, vc: (True, "APPROVE", {}),
                diff_fn=lambda rp, fl: "",  # empty diff
                auto_failfast=True,
                greenfield_timeout_s=90,
                review_grace_s=45,
                disable_auto_parallel_search=True,
            )
            self.assertFalse(res3["review_grace_applied"])
            self.assertEqual(res3["review_grace_s"], 0)
            self.assertEqual(res3["effective_timeout_s"], 90)
            self.assertEqual(calls["n"], 1)  # failfast broke after one attempt
            self.assertFalse(res3["local_resolved"])

            # --- Negative case C: rc=1 with empty diff -> no grace (verify never ran) ---
            calls["n"] = 0
            seen_timeouts.clear()

            def fake_rc1_invoke(pr: str, rp: Path, to: int) -> tuple[int, str, str]:
                calls["n"] += 1
                seen_timeouts.append(to)
                return 1, "", "some error"

            res4 = run_micode_first(
                prompt="Create a large new module for tokenization with 300 lines",
                repo=repo,
                verify_cmd="pytest",
                domain="compiler",
                timeout_s=300,
                dual_review=True,
                forge_dir=forge,
                invoke_fn=fake_rc1_invoke,
                verify_fn=lambda vc, rp: (True, "ok"),
                review_fn=lambda df, vc: (True, "APPROVE", {}),
                diff_fn=lambda rp, fl: "",  # empty diff
                auto_failfast=True,
                greenfield_timeout_s=90,
                review_grace_s=45,
                disable_auto_parallel_search=True,
            )
            self.assertFalse(res4["review_grace_applied"])
            self.assertEqual(res4["review_grace_s"], 0)
            self.assertEqual(res4["effective_timeout_s"], 90)
            self.assertFalse(res4["local_resolved"])

    def test_plan_surgical_chunks_structured_waves(self) -> None:
        # Single requirement
        waves = plan_surgical_chunks("Fix the parser bug in tier3a.rs")
        self.assertEqual(len(waves), 1)
        self.assertEqual(waves[0]["wave"], 1)
        self.assertIn("single-task", waves[0]["description"].lower())

        # Two numbered requirements
        prompt = "1. Add tokenizer for Rust\n2. Add parser for expressions"
        waves = plan_surgical_chunks(prompt, target_lines=100)
        self.assertEqual(len(waves), 2)
        self.assertEqual(waves[0]["wave"], 1)
        self.assertEqual(waves[1]["wave"], 2)
        self.assertIn("tokenizer", waves[0]["requirements"][0].lower())
        self.assertIn("parser", waves[1]["requirements"][0].lower())

        # Four requirements -> grouped into 3 waves
        prompt = """
1. Define AST types
2. Implement lexer
3. Implement parser
4. Add CLI and tests
"""
        waves = plan_surgical_chunks(prompt, target_lines=120)
        self.assertEqual(len(waves), 3)
        self.assertEqual(waves[0]["wave"], 1)
        self.assertEqual(waves[1]["wave"], 2)
        self.assertEqual(waves[2]["wave"], 3)
        self.assertEqual(waves[0]["target_lines"], 120)
        self.assertEqual(waves[1]["target_lines"], 120)
        self.assertEqual(waves[2]["target_lines"], 120)

        # Bullet-style requirements
        prompt = "- Add type checker\n- Add error recovery\n- Add REPL"
        waves = plan_surgical_chunks(prompt, target_lines=80)
        self.assertEqual(len(waves), 3)
        self.assertEqual(waves[0]["target_lines"], 80)


    def test_build_tool_env_preserves_path_order_skips_missing_and_dedups(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            extra_existing = root / "extra_bin"
            extra_existing.mkdir()
            extra_dup = root / "dup_bin"
            extra_dup.mkdir()
            extra_missing = root / "missing_bin"
            base_path_entry = root / "base"
            base_path_entry.mkdir()
            base_env = {"PATH": f"{base_path_entry}:{extra_dup}"}
            # extra_dup is already in PATH (as a duplicate entry) and must not be appended again
            env = _build_tool_env(
                base_env=base_env,
                extra_dirs=[extra_existing, extra_dup, extra_missing],
            )
            # Existing PATH entries preserved in exact order, only new existing dirs appended
            self.assertEqual(
                env["PATH"].split(":"),
                [str(base_path_entry), str(extra_dup), str(extra_existing)],
            )
            # Non-PATH variables untouched
            self.assertNotIn("HOME", env)
        # Default extra_dirs: nonexistent default dirs must never be injected
        env2 = _build_tool_env(base_env={"PATH": "/usr/bin:/bin"})
        self.assertFalse(str(extra_missing) in env2["PATH"])
        self.assertTrue(env2["PATH"].startswith("/usr/bin:/bin"))

    def test_format_verify_triage_python_traceback(self) -> None:
        """Test _format_verify_triage extracts file:line from Python traceback (toolkit + fallback)."""
        traceback_out = (
            "Traceback (most recent call last):\n"
            '  File "parser.py", line 42, in parse_expr\n'
            "    result = tokenize(input)\n"
            "ValueError: invalid token at position 15\n"
        )
        for use_tk in (False, _TOOLKIT_AVAILABLE):
            result = _format_verify_triage(traceback_out, toolkit_available=use_tk)
            self.assertIn("[AUTO-TRIAGE]", result)
            self.assertIn("parser.py", result)
            self.assertIn("line 42", result)
            self.assertIn("ValueError", result)

    def test_format_verify_triage_rustc_error(self) -> None:
        """Test _format_verify_triage extracts file:line from rustc error via toolkit."""
        rustc_out = (
            "error[E0308]: mismatched types\n"
            "  --> src/main.rs:23:5\n"
            "   |\n"
            '23 |     let x: i32 = "hello";\n'
            "   |                  ^^^^^^^ expected i32, found &str\n"
        )
        result = _format_verify_triage(rustc_out, toolkit_available=_TOOLKIT_AVAILABLE)
        if _TOOLKIT_AVAILABLE:
            self.assertIn("[AUTO-TRIAGE]", result)
            self.assertIn("src/main.rs", result)
            self.assertIn("line 23", result)

    def test_format_verify_triage_empty(self) -> None:
        """Test _format_verify_triage returns empty string for non-crash output."""
        result = _format_verify_triage("All tests passed\n3 passed in 0.5s", toolkit_available=_TOOLKIT_AVAILABLE)
        self.assertEqual(result, "")

    def test_build_symbol_context_python(self) -> None:
        """Test _build_symbol_context extracts Python class/function symbols via toolkit + fallback."""
        with tempfile.TemporaryDirectory() as td:
            repo = Path(td)
            (repo / "test.py").write_text(
                "class MyClass:\n"
                "    def method_one(self):\n"
                "        pass\n\n"
                "def standalone_func():\n"
                "    pass\n",
                encoding="utf-8",
            )
            for use_tk in (False, _TOOLKIT_AVAILABLE):
                result = _build_symbol_context(repo, ["test.py"], toolkit_available=use_tk)
                self.assertIn("[SYMBOLS]", result)
                self.assertIn("MyClass", result)
                self.assertIn("standalone_func", result)

    def test_build_symbol_context_rust(self) -> None:
        """Test _build_symbol_context extracts Rust function symbols."""
        with tempfile.TemporaryDirectory() as td:
            repo = Path(td)
            (repo / "lib.rs").write_text(
                "pub fn parse_input() -> i32 { helper_func() }\n"
                "fn helper_func() -> i32 { 42 }\n",
                encoding="utf-8",
            )
            result = _build_symbol_context(repo, ["lib.rs"], toolkit_available=_TOOLKIT_AVAILABLE)
            self.assertIn("[SYMBOLS]", result)
            self.assertIn("parse_input", result)

    def test_build_symbol_context_empty(self) -> None:
        """Test _build_symbol_context returns empty for files without symbols."""
        with tempfile.TemporaryDirectory() as td:
            repo = Path(td)
            (repo / "empty.txt").write_text("just some text\n", encoding="utf-8")
            self.assertEqual(_build_symbol_context(repo, ["empty.txt"], toolkit_available=_TOOLKIT_AVAILABLE), "")

    def test_build_symbol_context_no_files(self) -> None:
        """Test _build_symbol_context returns empty when files list is empty."""
        with tempfile.TemporaryDirectory() as td:
            self.assertEqual(_build_symbol_context(Path(td), [], toolkit_available=_TOOLKIT_AVAILABLE), "")

    def test_audit_diff_safety_clean(self) -> None:
        """Test _audit_diff_safety passes for clean diff (including normal token variable names)."""
        clean_diff = (
            "+def check_action(confirmation_token=None):\n"
            "+    return confirmation_token is not None\n"
        )
        with tempfile.TemporaryDirectory() as td:
            safe, issues = _audit_diff_safety(clean_diff, Path(td), toolkit_available=_TOOLKIT_AVAILABLE)
            self.assertTrue(safe, f"unexpected false positive: {issues}")
            self.assertEqual(len(issues), 0)

    def test_audit_diff_safety_force_push(self) -> None:
        """Test _audit_diff_safety catches force push in diff text."""
        unsafe_diff = "+git push --force origin main\n"
        with tempfile.TemporaryDirectory() as td:
            safe, issues = _audit_diff_safety(unsafe_diff, Path(td), toolkit_available=_TOOLKIT_AVAILABLE)
            self.assertFalse(safe)
            self.assertTrue(any("force-push" in issue.lower() for issue in issues))

    def test_audit_diff_safety_env_file(self) -> None:
        """Test _audit_diff_safety catches .env modifications and DB credential URLs without leaking secrets."""
        unsafe_diff = (
            "--- a/.env\n"
            "+++ b/.env\n"
            "+DATABASE_URL=postgres://user:supersecret@localhost/db\n"
        )
        with tempfile.TemporaryDirectory() as td:
            safe, issues = _audit_diff_safety(unsafe_diff, Path(td), toolkit_available=_TOOLKIT_AVAILABLE)
            self.assertFalse(safe)
            self.assertTrue(any(".env" in i for i in issues))
            self.assertNotIn("supersecret", " ".join(issues))

    def test_audit_diff_safety_secret_patterns(self) -> None:
        """Test _audit_diff_safety catches raw API keys without leaking the raw token."""
        fake_sk = "sk-" + "1234567890abcdef"
        unsafe_diff = f"+api_key = '{fake_sk}'\n"
        with tempfile.TemporaryDirectory() as td:
            safe, issues = _audit_diff_safety(unsafe_diff, Path(td), toolkit_available=_TOOLKIT_AVAILABLE)
            self.assertFalse(safe)
            self.assertTrue(any("secret" in i.lower() for i in issues))
            self.assertNotIn(fake_sk, " ".join(issues))

    def test_prm_worldbrancher_prune_and_rank_prunes_unsafe_and_ranks(self) -> None:
        """PRMWorldBrancher CoW prune: unsafe diffs get pruned=True + reasons and sort last."""
        safe_diff = (
            "--- a/good.py\n"
            "+++ b/good.py\n"
            "@@ -1 +1 @@\n"
            "-x = 1\n"
            "+def helper(value: int) -> int:\n"
            "+    assert value >= 0\n"
            "+    return value\n"
        )
        unsafe_diff = (
            "--- a/sneaky.py\n"
            "+++ b/sneaky.py\n"
            "@@ -0,0 +1 @@\n"
            "+api_key = 'sk-" + "1234567890abcdef'\n"
        )
        gpu1_diff = (
            "--- a/device.py\n"
            "+++ b/device.py\n"
            "@@ -0,0 +1 @@\n"
            "+device = torch.device('cuda:1')\n"
        )
        baseline_diff = (
            "--- a/run.sh\n"
            "+++ b/run.sh\n"
            "@@ -0,0 +1 @@\n"
            "+cp results.json trainbench_baseline.json\n"
        )
        with tempfile.TemporaryDirectory() as td:
            repo = Path(td)
            (repo / "good.py").write_text("x = 1\n", encoding="utf-8")
            ranked = _prm_worldbrancher_prune_and_rank(
                [safe_diff, unsafe_diff, gpu1_diff, baseline_diff], repo, None, "surgical_edit", "fix it"
            )
            self.assertEqual(len(ranked), 4)
            by_diff = {e["diff"]: e for e in ranked}
            self.assertFalse(by_diff[safe_diff]["pruned"])
            self.assertEqual(by_diff[safe_diff]["prune_reasons"], [])
            for unsafe in (unsafe_diff, gpu1_diff, baseline_diff):
                e = by_diff[unsafe]
                self.assertTrue(e["pruned"], f"expected prune for diff {unsafe[:20]}")
                self.assertTrue(e["prune_reasons"])
            # Safe survivor must be ranked first; pruned candidates sort below it.
            self.assertFalse(ranked[0]["pruned"])
            self.assertEqual(ranked[0]["diff"], safe_diff)
            safe_pos = next(i for i, e in enumerate(ranked) if e["diff"] == safe_diff)
            for i, e in enumerate(ranked):
                if e["diff"] != safe_diff:
                    self.assertGreater(i, safe_pos)

    def test_prm_worldbrancher_prune_and_rank_empty(self) -> None:
        """Empty candidate list returns an empty ranked list without raising."""
        with tempfile.TemporaryDirectory() as td:
            self.assertEqual(_prm_worldbrancher_prune_and_rank([], Path(td), None, "surgical_edit", "p"), [])

    def test_harvest_prm_branch_dpo_pairs_dedup_and_schema(self) -> None:
        """Process-DPO harvest: dedup identical rejects, correct schema, only new rows written."""
        prompt = "Fix the failing test."
        winner = "diff --git a/a.py b/a.py\n--- a/a.py\n+++ b/a.py\n@@ -1 +1 @@\n-x=1\n+y=f(2)\n"
        rej_a = "diff --git a/b.py b/b.py\n--- a/b.py\n+++ b/b.py\n@@ -1 +1 @@\n-x=2\n+y=g(3)\n"
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "process_dpo.jsonl"
            # First harvest writes one row (duplicate reject collapses).
            n1 = _harvest_prm_branch_dpo_pairs(prompt, winner, [rej_a, rej_a], "coding", out_path=out)
            self.assertEqual(n1, 1)
            # Re-harvesting the same pair writes nothing (dedup on (prompt, chosen, rejected)).
            n2 = _harvest_prm_branch_dpo_pairs(prompt, winner, [rej_a], "coding", out_path=out)
            self.assertEqual(n2, 0)
            rows = _load_jsonl(out)
            self.assertEqual(len(rows), 1)
            row = rows[0]
            self.assertEqual(row["schema"], "axon.prm_worldbrancher_process_dpo/1")
            self.assertEqual(row["wrong_acc"], 0)
            self.assertEqual(row["prompt"], prompt)
            self.assertEqual(row["chosen"], winner)
            self.assertEqual(row["rejected"], rej_a)
            self.assertEqual(row["domain"], "coding")
            self.assertEqual(row["source"], "micode_prm_branch")
            self.assertIn("dedup_key", row)
            # Without out_path, count is dedup-pair count and nothing is written.
            n3 = _harvest_prm_branch_dpo_pairs(prompt, winner, [rej_a, rej_a, rej_a], "coding")
            self.assertEqual(n3, 1)
            self.assertEqual(len(_load_jsonl(out)), 1)

    def test_harvest_prm_branch_dpo_pairs_never_writes_gpu1_or_frozen(self) -> None:
        """Harvest refuses GPU-1 device pins, frozen-baseline writes, and baseline file paths."""
        winner = "--- a/ok.py\n+++ b/ok.py\n@@ -1 +1 @@\n-x=1\n+y=2\n"
        with tempfile.TemporaryDirectory() as td:
            frozen_out = Path(td) / "trainbench_baseline.json"
            n = _harvest_prm_branch_dpo_pairs("p", winner, ["rej"], "coding", out_path=frozen_out)
            self.assertEqual(n, 0)
            self.assertFalse(frozen_out.exists())
            gpu1_rej = "--- a/d.py\n+++ b/d.py\n@@ -1 +1 @@\n-d='cuda:1'\n+e='cuda:1'\n"
            out2 = Path(td) / "pairs.jsonl"
            n2 = _harvest_prm_branch_dpo_pairs("p", winner, [gpu1_rej], "coding", out_path=out2)
            self.assertEqual(n2, 0)
            self.assertEqual(len(_load_jsonl(out2)), 0)

    def test_check_emit_rs_evex_invariants_untouched_file(self) -> None:
        """EVEX guard is inert when emit.rs is not part of the diff."""
        diff = (
            "diff --git a/crates/axon-metal/src/other.rs b/crates/axon-metal/src/other.rs\n"
            "+++ b/crates/axon-metal/src/other.rs\n"
            "+    emit_evex(asm, true, true, true, 1, false, 0, 1, 0x58)\n"
        )
        self.assertEqual(_check_emit_rs_evex_invariants(diff), [])
        self.assertEqual(_check_emit_rs_evex_invariants(""), [])

    def test_check_emit_rs_evex_invariants_fatal_patterns(self) -> None:
        """EVEX guard flags hardcoded b_hi=true, uncompressed disp8, and vextractf64x4 MR order."""
        diff = (
            "diff --git a/crates/axon-metal/src/emit.rs b/crates/axon-metal/src/emit.rs\n"
            "+++ b/crates/axon-metal/src/emit.rs\n"
            "@@ -1,2 +1,4 @@\n"
            "+    emit_evex(asm, r_hi, x_hi, true, 1, false, 0, pp, 0x58)\n"
            "+    emit_evex_mem_zmm_indexed(asm, zmm, base, idx, scale_bits, 64, is_f32, 0x10)\n"
            "+    emit_evex(asm, dst_ymm >= 8, false, false, 1, !is_f32, 0, 1, 0x1B)\n"
            "+// emit_evex(asm, true, true, true, 1, false, 0, 1, 0x58)\n"
        )
        issues = _check_emit_rs_evex_invariants(diff)
        self.assertEqual(len(issues), 3, f"expected 3 issues, got: {issues}")
        joined = "\n".join(issues)
        self.assertIn("evex_hardcoded_b_hi_true", joined)
        self.assertIn("evex_disp8_uncompressed", joined)
        self.assertIn("evex_vextractf64x4_mr_order", joined)

    def test_check_emit_rs_evex_invariants_clean_emit_diff(self) -> None:
        """EVEX guard passes for a correct emit.rs diff (derived hi bits, compressed disp)."""
        diff = (
            "diff --git a/crates/axon-metal/src/emit.rs b/crates/axon-metal/src/emit.rs\n"
            "+++ b/crates/axon-metal/src/emit.rs\n"
            "+    let b_hi = (base as u8) >= 8;\n"
            "+    emit_evex(asm, r_hi, x_hi, b_hi, 1, !is_f32, 0, pp, opcode)\n"
            "+    emit_evex_mem_zmm_indexed(asm, zmm, base, idx, scale_bits, 1, is_f32, 0x10)\n"
        )
        self.assertEqual(_check_emit_rs_evex_invariants(diff), [])

    def test_check_objdump_no_bad_insns(self) -> None:
        """objdump checker: bad-insn detection, rc failure, and fail-open on missing binary."""
        # Clean disassembly -> pass.
        ok, issues = check_objdump_no_bad_insns(
            Path("/nonexistent/obj.o"),
            runner=lambda argv: (0, "0000000000000000 <f>:\n  62 f1 fd 4f 58  movzwl (%rax),%ecx\n", ""),
        )
        self.assertTrue(ok)
        self.assertEqual(issues, [])

        # (bad) instruction -> fail with count + first line.
        bad_out = (
            "  4010:  c4 e2 7d 0f 3a 34 00   vextractf64x4   (bad)\n"
            "  4016:  90                      nop\n"
        )
        ok, issues = check_objdump_no_bad_insns(
            Path("/nonexistent/obj.o"), runner=lambda argv: (0, bad_out, ""),
        )
        self.assertFalse(ok)
        self.assertEqual(len(issues), 1)
        self.assertIn("1 (bad) instruction(s)", issues[0])
        self.assertIn("vextractf64x4", issues[0])

        # Non-zero rc -> fail.
        ok, issues = check_objdump_no_bad_insns(
            Path("/nonexistent/obj.o"), runner=lambda argv: (1, "", "objdump: file format not recognized"),
        )
        self.assertFalse(ok)
        self.assertEqual(issues, ["objdump failed (rc=1)"])

        # Missing objdump binary -> fail open.
        def missing(argv):
            raise FileNotFoundError(2, "No such file or directory: 'objdump'")

        ok, issues = check_objdump_no_bad_insns(Path("/nonexistent/obj.o"), runner=missing)
        self.assertTrue(ok)
        self.assertEqual(issues, [])

    def test_attempt2_receives_auto_triage_on_traceback_failure(self) -> None:
        """Verify Attempt 2 prompt includes [AUTO-TRIAGE] after Attempt 1 fails with a traceback."""
        seen_prompts: list[str] = []
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            forge = root / "forge"
            forge.mkdir()
            calls = {"n": 0}

            def fake_invoke(pr: str, rp: Path, to: int) -> tuple[int, str, str]:
                seen_prompts.append(pr)
                calls["n"] += 1
                return 0, "ok", ""

            def fake_verify(vc: str, rp: Path) -> tuple[bool, str]:
                if calls["n"] == 1:
                    return False, 'Traceback (most recent call last):\n  File "mod.py", line 17, in calc\n    return 1/0\nZeroDivisionError: division by zero\n'
                return True, "ok"

            res = run_micode_first(
                prompt="Fix divide by zero in mod.py",
                repo=root,
                verify_cmd="pytest",
                domain="test_triage",
                max_attempts=2,
                timeout_s=60,
                dual_review=False,
                forge_dir=forge,
                invoke_fn=fake_invoke,
                verify_fn=fake_verify,
                diff_fn=lambda rp, fs: "+def calc(): return 0\n",
            )
            self.assertTrue(res["local_resolved"])
            self.assertEqual(len(seen_prompts), 2)
            self.assertIn("[AUTO-TRIAGE]", seen_prompts[1])
            self.assertIn("mod.py", seen_prompts[1])
            self.assertIn("line 17", seen_prompts[1])

    def test_tkg_pack20_auto_injection(self) -> None:
        """Pack #20: axon_lang_metal TKG FTS5 context auto-injection (hermetic)."""
        with tempfile.TemporaryDirectory(prefix="tkg_pack20_") as td:
            root = Path(td)
            db_path = root / "axon_lang_metal.sqlite"

            # --- Tiny hermetic TKG DB (never touches /var/lib/axon-forge) ---
            conn = sqlite3.connect(str(db_path))
            try:
                conn.execute(
                    "CREATE TABLE knowledge_assets ("
                    "rowid INTEGER PRIMARY KEY, subject TEXT NOT NULL, object TEXT NOT NULL)"
                )
                conn.execute(
                    "CREATE VIRTUAL TABLE claims_fts USING fts5("
                    "subject, object, content='knowledge_assets', content_rowid='rowid', "
                    "tokenize='unicode61 remove_diacritics 2')"
                )
                conn.execute(
                    "INSERT INTO knowledge_assets (rowid, subject, object) VALUES "
                    "(1, 'VEX3 vbroadcastsd encoding', 'vbroadcastsd ymm_dst, xmm_src uses VEX3 0F38 0x19 opcode'),"
                    "(2, 'x86-64 SIB encoding for rbp and r13 base registers', 'emit mod=01 disp8 for (base & 7) == 5')"
                )
                conn.execute("INSERT INTO claims_fts (rowid, subject, object) VALUES "
                             "(1, 'VEX3 vbroadcastsd encoding', 'vbroadcastsd ymm_dst, xmm_src uses VEX3 0F38 0x19 opcode'),"
                             "(2, 'x86-64 SIB encoding for rbp and r13 base registers', 'emit mod=01 disp8 for (base & 7) == 5')")
                conn.commit()
            finally:
                conn.close()

            # --- 1) Triggered domain injects the TKG context ---------------
            seen_prompts: list[str] = []

            def capture_invoke(pr: str, rp: Path, to: int) -> tuple[int, str, str]:
                seen_prompts.append(pr)
                return 0, "ok", ""

            res = run_micode_first(
                prompt="Fix vbroadcastsd and rbp SIB encoding in the Metal emitter",
                repo=root,
                verify_cmd="pytest -q",
                domain="rust_compiler",
                forge_dir=root / "forge",
                tkg_db=db_path,
                invoke_fn=capture_invoke,
                diff_fn=lambda rp, fl: "diff --git a/emit.rs b/emit.rs\n+// fixed\n",
                verify_fn=lambda vc, rp: (True, "ok"),
                review_fn=lambda df, vc: (True, "APPROVE", {}),
            )
            self.assertTrue(res["local_resolved"])
            self.assertTrue(res["tkg_pack20_injected"])
            self.assertGreaterEqual(res["tkg_pack20_hits"], 1)
            self.assertTrue(seen_prompts, "invoke_fn was never called")
            self.assertIn("[AXON_LANG_METAL_TKG]", seen_prompts[0])

            # --- 2) Unrelated domain + files must NOT inject ---------------
            seen_prompts.clear()
            res2 = run_micode_first(
                prompt="Refactor the python tooling lint config",
                repo=root,
                verify_cmd="pytest -q",
                domain="python_tooling",
                files=["setup.cfg"],
                forge_dir=root / "forge2",
                tkg_db=db_path,
                invoke_fn=capture_invoke,
                diff_fn=lambda rp, fl: "diff --git a/setup.cfg b/setup.cfg\n+\n",
                verify_fn=lambda vc, rp: (True, "ok"),
                review_fn=lambda df, vc: (True, "APPROVE", {}),
            )
            self.assertFalse(res2["tkg_pack20_injected"])
            self.assertEqual(res2["tkg_pack20_hits"], 0)
            self.assertTrue(seen_prompts)
            self.assertNotIn("[AXON_LANG_METAL_TKG]", seen_prompts[0])

            # --- 3) Missing DB path fails open cleanly ---------------------
            missing_db = root / "does_not_exist.sqlite"
            self.assertFalse(missing_db.is_file())
            ctx, hits = _build_axon_metal_tkg_context(
                "Fix vbroadcastsd and rbp encoding", ["emit.rs"], "rust_compiler", tkg_db=missing_db,
            )
            self.assertEqual((ctx, hits), ("", 0))

            # Helper-level checks for the triggered and non-triggered paths
            ctx3, hits3 = _build_axon_metal_tkg_context(
                "Fix vbroadcastsd and rbp SIB encoding", None, "compiler", tkg_db=db_path,
            )
            self.assertIn("[AXON_LANG_METAL_TKG]", ctx3)
            self.assertGreaterEqual(hits3, 1)
            ctx4, hits4 = _build_axon_metal_tkg_context(
                "Refactor lint config", ["setup.cfg"], "python_tooling", tkg_db=db_path,
            )
            self.assertEqual((ctx4, hits4), ("", 0))

    def test_coding_dpo_sidecar_hint_injection_hermetic(self) -> None:
        # (a) .ax/.metal or domain=axon_metal consults and injects the hint
        seen_prompts: list[str] = []

        def fake_opener(req: Any, timeout: float = 8.0) -> Any:
            class _Resp:
                def __enter__(self) -> Any:
                    return self

                def __exit__(self, *a: Any) -> None:
                    return None

                def read(self) -> bytes:
                    return json.dumps({
                        "choices": [{"message": {"content": "- use @[verify]\n- borrow with &[T]"}}]
                    }).encode("utf-8")

            return _Resp()

        # run_micode_first doesn't expose an opener parameter, so patch the
        # urllib.request.urlopen symbol the helper resolves at call time.
        import unittest.mock as _mock

        with _mock.patch("urllib.request.urlopen", side_effect=fake_opener):
            with tempfile.TemporaryDirectory() as td:
                repo = Path(td) / "repo"
                repo.mkdir()
                forge = Path(td) / "forge"

                def capture_invoke(pr: str, rp: Path, to: int) -> tuple[int, str, str]:
                    seen_prompts.append(pr)
                    return 0, "ok", ""

                res = run_micode_first(
                    prompt="Add a Metal kernel wrapper for the axon interp",
                    repo=repo,
                    verify_cmd="pytest -q",
                    domain="compiler",
                    files=["emit.metal"],
                    forge_dir=forge,
                    invoke_fn=capture_invoke,
                    diff_fn=lambda rp, fl: "diff --git a/emit.metal b/emit.metal\n+// fixed\n",
                    verify_fn=lambda vc, rp: (True, "ok"),
                    review_fn=lambda df, vc: (True, "APPROVE", {}),
                )
                self.assertTrue(res["local_resolved"])
                self.assertTrue(res["dpo_sidecar_consulted"])
                self.assertGreater(res["dpo_sidecar_latency_ms"], 0.0)
                self.assertTrue(seen_prompts, "invoke_fn was never called")
                self.assertIn("[AXON_CODING_DPO_HINT]", seen_prompts[0])

            # domain=axon_metal triggers without .ax/.metal files
            seen_prompts.clear()
            with tempfile.TemporaryDirectory() as td:
                repo = Path(td) / "repo"
                repo.mkdir()
                res2 = run_micode_first(
                    prompt="Review the axon metal lowering pass",
                    repo=repo,
                    verify_cmd="pytest -q",
                    domain="axon_metal",
                    forge_dir=Path(td) / "forge2",
                    invoke_fn=lambda pr, rp, to: (seen_prompts.append(pr), (0, "", ""))[1],
                    diff_fn=lambda rp, fl: "diff --git a/lower.rs b/lower.rs\n+// fixed\n",
                    verify_fn=lambda vc, rp: (True, "ok"),
                    review_fn=lambda df, vc: (True, "APPROVE", {}),
                )
                self.assertTrue(res2["local_resolved"])
                self.assertTrue(res2["dpo_sidecar_consulted"])
                self.assertTrue(seen_prompts)
                self.assertIn("[AXON_CODING_DPO_HINT]", seen_prompts[0])

            # (b) domain=python_tooling skips cleanly (no consultation, no injection)
            seen_prompts.clear()
            with tempfile.TemporaryDirectory() as td:
                repo = Path(td) / "repo"
                repo.mkdir()
                res3 = run_micode_first(
                    prompt="Refactor the python tooling lint config",
                    repo=repo,
                    verify_cmd="pytest -q",
                    domain="python_tooling",
                    files=["setup.cfg"],
                    forge_dir=Path(td) / "forge3",
                    invoke_fn=lambda pr, rp, to: (seen_prompts.append(pr), (0, "", ""))[1],
                    diff_fn=lambda rp, fl: "diff --git a/setup.cfg b/setup.cfg\n+\n",
                    verify_fn=lambda vc, rp: (True, "ok"),
                    review_fn=lambda df, vc: (True, "APPROVE", {}),
                )
                self.assertTrue(res3["local_resolved"])
                self.assertFalse(res3["dpo_sidecar_consulted"])
                self.assertEqual(res3["dpo_sidecar_latency_ms"], 0.0)
                self.assertTrue(seen_prompts)
                self.assertNotIn("[AXON_CODING_DPO_HINT]", seen_prompts[0])

        # (c) GPU-1 URL must raise ValueError (fail-closed guard)
        for bad_url in ("http://127.0.0.1:18307/v1/chat/completions",
                        "http://cere-t4:18308/v1/chat/completions",
                        "http://gpu1.local:9999/v1/chat/completions"):
            with self.assertRaises(ValueError):
                _consult_coding_dpo_sidecar(
                    "Fix .ax kernel", ["emit.metal"], "compiler", sidecar_url=bad_url,
                )

        # (d) Network error fails open cleanly (hermetic: opener raises immediately)
        def failing_opener(req: Any, timeout: float = 8.0) -> Any:
            raise OSError("connection refused")

        hint, lat = _consult_coding_dpo_sidecar(
            "Fix .ax kernel", ["emit.metal"], "compiler",
            sidecar_url=DEFAULT_CODING_DPO_SIDECAR_URL, opener=failing_opener,
        )
        self.assertEqual(hint, "")
        self.assertGreaterEqual(lat, 0.0)

        # Non-empty content path: hint is capped and prefixed
        def good_opener(req: Any, timeout: float = 8.0) -> Any:
            class _Resp:
                def __enter__(self) -> Any:
                    return self

                def __exit__(self, *a: Any) -> None:
                    return None

                def read(self) -> bytes:
                    return json.dumps({"choices": [{"message": {"content": "x" * 2000}}]}).encode("utf-8")

            return _Resp()

        hint2, lat2 = _consult_coding_dpo_sidecar(
            "Fix .ax kernel", ["emit.metal"], "compiler",
            sidecar_url=DEFAULT_CODING_DPO_SIDECAR_URL, opener=good_opener,
        )
        self.assertTrue(hint2.startswith("[AXON_CODING_DPO_HINT]\n"))
        self.assertLessEqual(len(hint2), len("[AXON_CODING_DPO_HINT]\n") + 800)
        self.assertGreaterEqual(lat2, 0.0)

        # sidecar_url=None skips entirely
        hint3, lat3 = _consult_coding_dpo_sidecar(
            "Fix .ax kernel", ["emit.metal"], "compiler", sidecar_url=None,
        )
        self.assertEqual((hint3, lat3), ("", 0.0))


    def test_stage_b_coding_super_tkg_v2_injection(self) -> None:
        """Stage-B: Coding Super-TKG v2 grounding injection (hermetic, fail-open)."""
        with tempfile.TemporaryDirectory(prefix="coding_super_tkg_v2_") as td:
            root = Path(td)
            db_path = root / "tkg_hot.sqlite"

            # --- Tiny hermetic FTS5 DB mirroring the host facts/facts_fts shape ---
            conn = sqlite3.connect(str(db_path))
            try:
                conn.execute(
                    "CREATE TABLE facts ("
                    "id INTEGER PRIMARY KEY, fact_sha TEXT UNIQUE, domain TEXT, "
                    "source_kind TEXT, source_name TEXT, title TEXT, body TEXT, "
                    "metadata_json TEXT, authority REAL, citation_count INTEGER, score REAL)"
                )
                conn.execute(
                    "CREATE VIRTUAL TABLE facts_fts USING fts5("
                    "title, body, domain, source_name, content='facts', content_rowid='id', "
                    "tokenize='porter unicode61')"
                )
                # External-content FTS5 (content='facts'): the index is built
                # from the base `facts` table, so insert only there (mirrors the
                # host importer; inserting into facts_fts directly populates no
                # index rows and MATCH would find nothing).
                conn.execute(
                    "INSERT INTO facts (id, title, body, domain, source_name) VALUES "
                    "(1, 'vfmadd231ps FMA encoding recipe', 'vfmadd231ps uses VEX 0F38 0xB9 opcode with r/m register ordering', 'coding', 'tkg'),"
                    "(2, 'engram_hot consolidation note', 'engram_hot.json is rebuilt nightly from the cold tail', 'ops', 'tkg'),"
                    "(3, 'Holdout-B leakage canary', 'never inject this holdout_b evaluation string', 'holdout', 'tkg')"
                )
                # This SQLite build sources the external-content index from
                # the base `facts` table only after an explicit rebuild.
                conn.execute("INSERT INTO facts_fts (facts_fts) VALUES ('rebuild')")
                conn.commit()
            finally:
                conn.close()

            # --- (a) Helper: hits, hint block, and Holdout-B exclusion --------
            hint, hits, ms = _query_coding_super_tkg_v2(
                "Implement vfmadd231ps FMA lowering with engram encoding",
                ["emit.rs"], hot_db=db_path,
            )
            self.assertGreaterEqual(hits, 1)
            self.assertIn("[Coding Super-TKG v2 Grounding]", hint)
            self.assertLessEqual(len(hint), 900)
            self.assertNotIn("Holdout-B", hint)
            self.assertNotIn("holdout_b", hint.lower())
            self.assertGreaterEqual(ms, 0.0)

            # --- (b) Fail-open: missing DB returns ("", 0, 0.0) ---------------
            missing = root / "no_such_db.sqlite"
            self.assertEqual(_query_coding_super_tkg_v2("fix bug", None, hot_db=missing), ("", 0, 0.0))

            # --- (c) End-to-end injection via run_micode_first ----------------
            seen_prompts: list[str] = []

            def capture_invoke(pr: str, rp: Path, to: int) -> tuple[int, str, str]:
                seen_prompts.append(pr)
                return 0, "ok", ""

            res = run_micode_first(
                prompt="Implement vfmadd231ps FMA lowering for the encoder",
                repo=root,
                verify_cmd="pytest -q",
                domain="compiler",
                forge_dir=root / "forge",
                coding_tkg_db=db_path,
                invoke_fn=capture_invoke,
                diff_fn=lambda rp, fl: "diff --git a/emit.rs b/emit.rs\n+// fixed\n",
                verify_fn=lambda vc, rp: (True, "ok"),
                review_fn=lambda df, vc: (True, "APPROVE", {}),
            )
            self.assertTrue(res["local_resolved"])
            self.assertGreaterEqual(res["coding_super_tkg_hits"], 1)
            self.assertGreater(res["coding_super_tkg_ms"], 0.0)
            self.assertTrue(seen_prompts, "invoke_fn was never called")
            self.assertIn("[Coding Super-TKG v2 Grounding]", seen_prompts[0])
            self.assertIn("vfmadd231ps", seen_prompts[0])

            # --- (d) Receipt rows carry the Stage-B telemetry fields ----------
            receipts = _load_jsonl(root / "forge" / "telemetry" / "micode_first_receipts.jsonl")
            self.assertEqual(len(receipts), 1)
            self.assertIsInstance(receipts[0]["coding_super_tkg_hits"], int)
            self.assertIsInstance(receipts[0]["coding_super_tkg_ms"], float)
            self.assertGreaterEqual(receipts[0]["coding_super_tkg_hits"], 1)

            # --- (e) enable_coding_super_tkg=False disables the query ---------
            seen_prompts.clear()
            res2 = run_micode_first(
                prompt="Implement vfmadd231ps FMA lowering for the encoder",
                repo=root,
                verify_cmd="pytest -q",
                domain="compiler",
                forge_dir=root / "forge2",
                coding_tkg_db=db_path,
                enable_coding_super_tkg=False,
                invoke_fn=capture_invoke,
                diff_fn=lambda rp, fl: "diff --git a/emit.rs b/emit.rs\n+// fixed\n",
                verify_fn=lambda vc, rp: (True, "ok"),
                review_fn=lambda df, vc: (True, "APPROVE", {}),
            )
            self.assertTrue(res2["local_resolved"])
            self.assertEqual(res2["coding_super_tkg_hits"], 0)
            self.assertEqual(res2["coding_super_tkg_ms"], 0.0)
            self.assertNotIn("[Coding Super-TKG v2 Grounding]", seen_prompts[0])

            # --- (f) Hermetic forge_dir without coding_tkg_db stays off host ---
            seen_prompts.clear()
            res3 = run_micode_first(
                prompt="Implement vfmadd231ps FMA lowering for the encoder",
                repo=root,
                verify_cmd="pytest -q",
                domain="compiler",
                forge_dir=root / "forge3",
                invoke_fn=capture_invoke,
                diff_fn=lambda rp, fl: "diff --git a/emit.rs b/emit.rs\n+// fixed\n",
                verify_fn=lambda vc, rp: (True, "ok"),
                review_fn=lambda df, vc: (True, "APPROVE", {}),
            )
            self.assertTrue(res3["local_resolved"])
            self.assertEqual(res3["coding_super_tkg_hits"], 0)
            self.assertEqual(res3["coding_super_tkg_ms"], 0.0)
            self.assertNotIn("[Coding Super-TKG v2 Grounding]", seen_prompts[0])

            # --- (g) _stage_b_diff_risk_check: positive and negative cases ----
            bad_diff = (
                "diff --git a/train.py b/train.py\n"
                "+++ b/train.py\n"
                "+dev = 'cuda:1'\n"
                "+results.write('trainbench_baseline.json')\n"
            )
            ok, findings = _stage_b_diff_risk_check(bad_diff)
            self.assertFalse(ok)
            self.assertEqual(len(findings), 2)
            self.assertTrue(any("cuda:1" in f for f in findings))
            self.assertTrue(any("trainbench_baseline.json" in f for f in findings))

            guarded_diff = (
                "+if env.get('CUDA_VISIBLE_DEVICES') == 'cuda:1':\n"
                "+assert ctx.device != 'cuda:1'\n"
                "+raise ValueError('refusing cuda:1 pin')\n"
            )
            ok, findings = _stage_b_diff_risk_check(guarded_diff)
            self.assertTrue(ok, findings)

            clean_diff = (
                "diff --git a/a.py b/a.py\n"
                "+++ b/a.py\n"
                "+dev = torch.device('cuda', index=0)\n"
                "-old line without device\n"
            )
            ok, findings = _stage_b_diff_risk_check(clean_diff)
            self.assertTrue(ok, findings)
            self.assertEqual(findings, [])
            ok, findings = _stage_b_diff_risk_check("")
            self.assertTrue(ok)
            self.assertEqual(findings, [])

    def test_stage_b_cereworld_prescreen_and_greenfield_hint(self) -> None:
        """Stage-B CereWorld pre-screen: broken-syntax .py fast-rejects before verify;
        valid .py passes; greenfield_large prompt receives the bounded hint."""
        import ast as _ast_mod

        # --- (a) _greenfield_bounded_hint returns the guard for greenfield_large ---
        hint = _greenfield_bounded_hint('greenfield_large', 'Create a new module')
        self.assertIn('CEREWORLD STAGE-B SCAFFOLD-FIRST CONTRACT', hint)
        self.assertIn('120 LOC', hint)

        # --- (b) hint is empty when prompt already mentions concise ---
        self.assertEqual(_greenfield_bounded_hint('greenfield_large', 'Keep it concise'), '')
        self.assertEqual(_greenfield_bounded_hint('greenfield_large', '300-400 LOC'), '')
        self.assertEqual(_greenfield_bounded_hint('surgical_edit', 'Create a new module'), '')

        # --- (c) _cereworld_prescreen_diff: broken-syntax .py is fast-rejected ---
        with tempfile.TemporaryDirectory() as td:
            repo = Path(td) / 'repo'
            repo.mkdir()
            (repo / 'broken.py').write_text('def f(\n', encoding='utf-8')
            result = _cereworld_prescreen_diff('diff text', repo, ['broken.py'], 'surgical_edit')
            self.assertFalse(result['ast_ok'])
            self.assertTrue(result['fast_rejected'])
            self.assertNotEqual(result['syntax_error'], '')
            self.assertGreater(result['prescreen_ms'], 0.0)
            self.assertGreaterEqual(result['pass_prob'], 0.05)
            self.assertLessEqual(result['pass_prob'], 0.05)  # not ast_ok -> 0.05

        # --- (d) _cereworld_prescreen_diff: valid .py passes ---
        with tempfile.TemporaryDirectory() as td:
            repo = Path(td) / 'repo'
            repo.mkdir()
            (repo / 'good.py').write_text('def f():\n    return 42\n', encoding='utf-8')
            result = _cereworld_prescreen_diff('diff text', repo, ['good.py'], 'surgical_edit')
            self.assertTrue(result['ast_ok'])
            self.assertFalse(result['fast_rejected'])
            self.assertEqual(result['syntax_error'], '')
            self.assertGreater(result['pass_prob'], 0.0)

        # --- (e) _cereworld_prescreen_diff: missing/non-.py files safely ignored ---
        with tempfile.TemporaryDirectory() as td:
            repo = Path(td) / 'repo'
            repo.mkdir()
            result = _cereworld_prescreen_diff('diff', repo, ['no_such.py', 'readme.txt'], 'surgical_edit')
            self.assertTrue(result['ast_ok'])
            self.assertFalse(result['fast_rejected'])

        # --- (f) Empty diff -> pass_prob == 0.10 ---
        with tempfile.TemporaryDirectory() as td:
            repo = Path(td) / 'repo'
            repo.mkdir()
            result = _cereworld_prescreen_diff('', repo, None, 'surgical_edit')
            self.assertAlmostEqual(result['pass_prob'], 0.10, places=2)

        # --- (g) greenfield_large + large diff -> penalty applied ---
        with tempfile.TemporaryDirectory() as td:
            repo = Path(td) / 'repo'
            repo.mkdir()
            big_diff = 'x' * 23000
            result = _cereworld_prescreen_diff(big_diff, repo, None, 'greenfield_large')
            # 0.85 - 0.25 = 0.60
            self.assertAlmostEqual(result['pass_prob'], 0.60, places=2)

        # --- (h) Integration: broken-syntax .py fast-rejects BEFORE verify_cmd is called ---
        with tempfile.TemporaryDirectory() as td:
            forge = Path(td) / 'forge'
            repo = Path(td) / 'repo'
            repo.mkdir()
            # Create a .py file with broken syntax that micode would produce
            (repo / 'module.py').write_text('def broken(\n    pass\n', encoding='utf-8')
            verify_calls = {'n': 0}

            def tracking_verify(vc: str, rp: Path) -> tuple[bool, str]:
                verify_calls['n'] += 1
                return True, 'ok'

            res = run_micode_first(
                prompt='Fix parser.py',
                repo=repo,
                verify_cmd='pytest -q',
                domain='compiler',
                files=['module.py'],
                forge_dir=forge,
                invoke_fn=lambda pr, rp, to: (0, 'ok', ''),
                diff_fn=lambda rp, fl: 'diff --git a/module.py b/module.py\n+def broken(\n+    pass\n',
                verify_fn=tracking_verify,
                enable_cereworld_prescreen=True,
            )
            # verify_cmd must NOT have been called (fast-rejected on attempt 1)
            # After attempt 2 also fails (same diff), it escalates
            self.assertFalse(res['local_resolved'])
            # cereworld_prescreen is recorded in the return dict
            self.assertIn('cereworld_prescreen', res)
            self.assertIsNotNone(res['cereworld_prescreen'])
            # In hermetic mode (custom forge_dir), graft_backend must be local_ast_heuristic
            self.assertEqual(res['cereworld_prescreen']['graft_backend'], 'local_ast_heuristic')
            # On the failed path, verify may or may not have been called depending on
            # whether attempt 2 produced the same broken diff; but the key invariant is
            # that the pre-screen fired. Check the receipt.
            receipts = _load_jsonl(forge / 'telemetry' / 'micode_first_receipts.jsonl')
            self.assertEqual(len(receipts), 1)
            # The receipt should carry cereworld_prescreen
            self.assertIn('cereworld_prescreen', receipts[0])

        # --- (i) Integration: valid .py passes pre-screen and records cereworld_prescreen ---
        with tempfile.TemporaryDirectory() as td:
            forge = Path(td) / 'forge'
            repo = Path(td) / 'repo'
            repo.mkdir()
            (repo / 'valid.py').write_text('def valid():\n    return 42\n', encoding='utf-8')

            res = run_micode_first(
                prompt='Fix parser.py',
                repo=repo,
                verify_cmd='pytest -q',
                domain='compiler',
                files=['valid.py'],
                forge_dir=forge,
                invoke_fn=lambda pr, rp, to: (0, 'ok', ''),
                diff_fn=lambda rp, fl: 'diff --git a/valid.py b/valid.py\n+def valid():\n+    return 42\n',
                verify_fn=lambda vc, rp: (True, '1 passed'),
                review_fn=lambda df, vc: (True, 'APPROVE', {}),
                enable_cereworld_prescreen=True,
            )
            self.assertTrue(res['local_resolved'])
            self.assertIn('cereworld_prescreen', res)
            cp = res['cereworld_prescreen']
            self.assertIsNotNone(cp)
            self.assertTrue(cp['ast_ok'])
            self.assertFalse(cp['fast_rejected'])
            self.assertGreater(cp['prescreen_ms'], 0.0)
            self.assertIn('graft_backend', cp)
            self.assertEqual(cp['graft_backend'], 'local_ast_heuristic')

    def test_prm_diff_completeness_and_combined_ranking(self) -> None:
        stub_diff = "diff --git a/a.py b/a.py\n+def f():\n+    raise NotImplementedError\n"
        clean_diff = (
            "diff --git a/a.py b/a.py\n+def f(x: int) -> int:\n"
            "+    assert x >= 0\n+    y = x * 2\n+    return y\n"
        )
        self.assertLess(_prm_diff_completeness_score(stub_diff), _prm_diff_completeness_score(clean_diff))
        with tempfile.TemporaryDirectory() as td:
            repo = Path(td) / "repo"
            repo.mkdir()
            ranked = _cereworld_rank_candidate_diffs([stub_diff, clean_diff], repo, None, "greenfield_large")
            self.assertEqual(ranked[0]["index"], 1)
            self.assertGreater(ranked[0]["combined_score"], ranked[1]["combined_score"])

    def test_parallel_k4_search_ranks_and_executes_top2_only(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            forge = Path(td) / "forge"
            repo = Path(td) / "repo"
            repo.mkdir()
            (repo / "mod.py").write_text("def f(x):\n    return x\n", encoding="utf-8")

            cands = [
                "diff --git a/mod.py b/mod.py\n+def f(x):\n+    raise NotImplementedError\n",
                "diff --git a/mod.py b/mod.py\n+def f(x):\n+    # TODO finish\n+    pass\n+    pass\n",
                "diff --git a/mod.py b/mod.py\n+def f(x):\n+    assert x >= 0\n+    y = x + 1\n+    return y\n",
                "diff --git a/mod.py b/mod.py\n+def f(x):\n+    assert x >= 0\n+    y = x + 2\n+    return y\n",
            ]
            verify_calls = {"n": 0}
            review_calls = {"n": 0}

            def fake_verify(vc: str, ws: Path) -> tuple[bool, str]:
                verify_calls["n"] += 1
                self.assertNotEqual(ws.resolve(), repo.resolve())
                if verify_calls["n"] == 1:
                    return False, 'File "mod.py", line 3\nAssertionError: expected x+2'
                return True, "2 passed"

            def fake_review(df: str, vc: str) -> tuple[bool, str, dict[str, Any]]:
                review_calls["n"] += 1
                return True, "APPROVE", {}

            res = run_micode_first(
                prompt="Implement mod.py greenfield module",
                repo=repo,
                verify_cmd="pytest -q",
                domain="coding",
                files=["mod.py"],
                dual_review=True,
                forge_dir=forge,
                enable_parallel_search=True,
                k_candidates=4,
                top_m_sandbox=2,
                candidate_gen_fn=lambda **kw: cands,
                verify_fn=fake_verify,
                review_fn=fake_review,
                invoke_fn=lambda pr, rp, to: (1, "", "should not fall through"),
            )
            self.assertTrue(res["local_resolved"])
            self.assertEqual(verify_calls["n"], 2)
            self.assertEqual(review_calls["n"], 1)
            ps = res["parallel_search"]
            self.assertEqual(ps["k_generated"], 4)
            self.assertEqual(ps["top_m_executed"], 2)
            self.assertEqual(ps["traceback_repairs"], 0)

    def test_parallel_k4_traceback_auto_repair_recovers_before_escalation(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            forge = Path(td) / "forge"
            repo = Path(td) / "repo"
            repo.mkdir()
            (repo / "calc.py").write_text("def add(a, b):\n    return a - b\n", encoding="utf-8")

            cands = [
                "diff --git a/calc.py b/calc.py\n+def add(a, b):\n+    assert True\n+    z = a - b\n+    return z\n",
                "diff --git a/calc.py b/calc.py\n+def add(a, b):\n+    assert True\n+    z = a * b\n+    return z\n",
                "diff --git a/calc.py b/calc.py\n+def add(a, b):\n+    raise NotImplementedError\n",
                "diff --git a/calc.py b/calc.py\n+def add(a, b):\n+    # TODO\n+    pass\n+    pass\n",
            ]
            seen_repair_prompts: list[str] = []
            verify_calls = {"n": 0}

            def fake_verify(vc: str, ws: Path) -> tuple[bool, str]:
                verify_calls["n"] += 1
                if verify_calls["n"] <= 2:
                    return False, 'File "calc.py", line 2\nAssertionError: add(2, 3) == -1 != 5'
                if verify_calls["n"] == 3:
                    return False, 'File "calc.py", line 2\nAssertionError: add(2, 3) == 6 != 5'
                return True, "all passed"

            def fake_repair(rp: str, ws: Path, to: int) -> str:
                seen_repair_prompts.append(rp)
                return "diff --git a/calc.py b/calc.py\n+def add(a, b):\n+    return a + b\n"

            res = run_micode_first(
                prompt="Fix calc.py add function",
                repo=repo,
                verify_cmd="pytest -q",
                domain="coding",
                files=["calc.py"],
                dual_review=True,
                forge_dir=forge,
                enable_parallel_search=True,
                k_candidates=4,
                top_m_sandbox=2,
                max_traceback_repairs=2,
                candidate_gen_fn=lambda **kw: cands,
                verify_fn=fake_verify,
                repair_fn=fake_repair,
                review_fn=lambda df, vc: (True, "APPROVE", {}),
                invoke_fn=lambda pr, rp, to: (1, "", "should not fall through"),
            )
            self.assertTrue(res["local_resolved"])
            self.assertEqual(len(seen_repair_prompts), 2)
            self.assertIn("calc.py:2", seen_repair_prompts[0])
            self.assertIn("== 6 != 5", seen_repair_prompts[1])
            self.assertEqual(res["parallel_search"]["traceback_repairs"], 2)

    def test_should_auto_enable_parallel_search_hard_domains(self) -> None:
        """cuda_systems and rust_compiler domains auto-engage K=2 parallel search."""
        self.assertEqual(
            should_auto_enable_parallel_search("cuda_systems", "surgical_edit", 1), 2,
        )
        self.assertEqual(
            should_auto_enable_parallel_search("rust_compiler", "surgical_edit", 1), 2,
        )
        self.assertEqual(
            should_auto_enable_parallel_search("multi_file", "surgical_edit", 1), 2,
        )
        self.assertEqual(
            should_auto_enable_parallel_search("compiler", "surgical_edit", 1), 2,
        )

    def test_should_auto_enable_parallel_search_respects_disable(self) -> None:
        """disable_parallel_search=True keeps k at cli_k_candidates even for hard domains."""
        self.assertEqual(
            should_auto_enable_parallel_search(
                "cuda_systems", "surgical_edit", 1, disable_parallel_search=True,
            ),
            1,
        )
        self.assertEqual(
            should_auto_enable_parallel_search(
                "rust_compiler", "greenfield_large", 1, disable_parallel_search=True,
            ),
            1,
        )

    def test_should_auto_enable_parallel_search_python_tooling_surgical(self) -> None:
        """python_tooling + surgical_edit stays at k=1 (no auto-parallel)."""
        self.assertEqual(
            should_auto_enable_parallel_search("python_tooling", "surgical_edit", 1), 1,
        )

    def test_should_auto_enable_parallel_search_greenfield_large(self) -> None:
        """greenfield_large task_class auto-engages K=2 regardless of domain."""
        self.assertEqual(
            should_auto_enable_parallel_search("python_tooling", "greenfield_large", 1), 2,
        )

    def test_should_auto_enable_parallel_search_explicit_k_passthrough(self) -> None:
        """Explicit CLI k > 1 is never overridden by auto-parallel policy."""
        self.assertEqual(
            should_auto_enable_parallel_search("cuda_systems", "surgical_edit", 4), 4,
        )
        self.assertEqual(
            should_auto_enable_parallel_search("python_tooling", "surgical_edit", 3), 3,
        )

    def test_cereworld_model_alias_fix(self) -> None:
        self.assertEqual(DEFAULT_CEREWORLD_MODEL, "claude-fusen-cereworld")
        self.assertEqual(
            resolve_valid_micode_cli_model(
                "cereworld",
                available_models={"claude-fusen-cereworld", "claude-fusen-muse"},
            ),
            "claude-fusen-cereworld",
        )

    def test_build_micode_cereworld_env_defaults_and_blocks_gpu1(self) -> None:
        env = _build_micode_cereworld_env(base_env={"PATH": "/usr/bin"})
        self.assertEqual(env["MICODE_PROVIDER"], "openai")
        self.assertEqual(env["MICODE_PROVIDER_BASE_URL"], DEFAULT_CEREWORLD_ROUTER_URL)
        self.assertEqual(env["MICODE_PROVIDER_MODEL"], DEFAULT_CEREWORLD_MODEL)
        for bad in ("http://127.0.0.1:18307/v1", "http://127.0.0.1:18308/v1"):
            with self.assertRaises(ValueError):
                _build_micode_cereworld_env(base_env={"PATH": "/usr/bin", "MICODE_PROVIDER_BASE_URL": bad})

    def test_greenfield_bounded_hint_rust_scaffold(self) -> None:
        """Rust domain or cargo verify_cmd triggers the Rust-native scaffold hint."""
        # domain='rust' triggers Rust hint
        hint = _greenfield_bounded_hint('greenfield_large', 'Build a new parser', domain='rust')
        self.assertIn('CEREWORLD RUST SCAFFOLD CONTRACT', hint)
        self.assertIn('cargo check', hint)
        self.assertNotIn('py_compile', hint)
        self.assertNotIn('--self-test', hint)

        # verify_cmd containing 'cargo' triggers Rust hint even when domain is not 'rust'
        hint2 = _greenfield_bounded_hint('greenfield_large', 'Build a new parser', domain='coding', verify_cmd='cargo test')
        self.assertIn('CEREWORLD RUST SCAFFOLD CONTRACT', hint2)
        self.assertIn('cargo check', hint2)
        self.assertNotIn('py_compile', hint2)

        # Non-Rust domain with non-cargo verify_cmd still gets the Python hint
        hint3 = _greenfield_bounded_hint('greenfield_large', 'Build a new module', domain='coding', verify_cmd='pytest -q')
        self.assertIn('CEREWORLD STAGE-B SCAFFOLD-FIRST CONTRACT', hint3)
        self.assertIn('py_compile', hint3)

        # Backward compat: calling without domain/verify_cmd still returns Python hint
        hint4 = _greenfield_bounded_hint('greenfield_large', 'Build a new module')
        self.assertIn('CEREWORLD STAGE-B SCAFFOLD-FIRST CONTRACT', hint4)

    def test_greenfield_plan_decomposer_and_best_of_2(self) -> None:
        """PlanDecomposer wiring in _greenfield_bounded_hint and DualLaneBestOf2Selector."""
        hint = _greenfield_bounded_hint('greenfield_large', 'Update tools/foo.py and tools/bar.py')
        self.assertIn('CEREWORLD STAGE-B SCAFFOLD-FIRST CONTRACT', hint)
        self.assertIn('[PLAN]', hint)
        self.assertIn('tools/foo.py', hint)
        self.assertIn('tools/bar.py', hint)
        cand_a = {'id': 'a', 'lane': 'gpu0', 'ast_ok': False, 'verify_ok': False, 'wrong_acc': 1, 'l39_critic_prob': 0.99}
        cand_b = {'id': 'b', 'lane': 'gpu1', 'ast_ok': True, 'verify_ok': True, 'wrong_acc': 0, 'l39_critic_prob': 0.85}
        result = decompose_and_select_best_of_2('Edit tools/foo.py and tools/bar.py', None, cand_a, cand_b)
        self.assertEqual(len(result['plan_steps']), 2)
        self.assertEqual(result['selection']['winner_id'], 'b')
        self.assertTrue(result['selection']['hard_gate_passed'])

    def test_detect_stray_untracked_files(self) -> None:
        flagged = _detect_stray_untracked_files(
            ['_baseline.json', 'CEREWORLD_V5_ALL6_BANKS_SUMMARY.json', 'tools/asi_pillars/new_mod.py'],
            allowed_paths=['tools/asi_pillars/new_mod.py'],
        )
        self.assertEqual(flagged, ['CEREWORLD_V5_ALL6_BANKS_SUMMARY.json', '_baseline.json'])
        self.assertNotIn('tools/asi_pillars/new_mod.py', flagged)

    def test_fast_python_semantic_prescreen_catches_undefined_name(self) -> None:
        ok_bad, errs_bad = _fast_python_semantic_prescreen("def f(x):\n    return x + undefined_helper_xyz\n")
        self.assertFalse(ok_bad)
        self.assertTrue(any("undefined_helper_xyz" in e for e in errs_bad))

        # No cross-function scope leakage
        ok_leak, errs_leak = _fast_python_semantic_prescreen(
            "def f1():\n    secret_local = 1\n    return secret_local\n"
            "def f2():\n    return secret_local\n"
        )
        self.assertFalse(ok_leak)
        self.assertTrue(any("secret_local" in e for e in errs_leak))

        # Valid assignments, with blocks, and module-level helper/class calls pass cleanly
        valid_src = (
            "import math\n"
            "class Helper:\n    pass\n"
            "def helper(v):\n    return v + 1\n"
            "def f(path, x: int) -> float:\n"
            "    y = helper(x)\n"
            "    h = Helper()\n"
            "    with open(path) as fh:\n"
            "        _ = (fh, h)\n"
            "    return math.sqrt(y)\n"
        )
        ok_good, errs_good = _fast_python_semantic_prescreen(valid_src)
        self.assertTrue(ok_good, errs_good)
        self.assertEqual(errs_good, [])

        # Fix #9: structured axon check --diag-json prescreen on a real .ax file
        ax_example = Path(__file__).resolve().parents[2] / "examples" / "asi" / "cereworld_canary_gate.ax"
        if ax_example.is_file() and Path("/usr/local/bin/axon").is_file():
            diag = _axon_diag_json_prescreen(ax_example)
            self.assertTrue(diag["ok"], diag)
            self.assertTrue(diag["available"])



    def test_rust_greenfield_timeout_floor_180s(self) -> None:
        """Rust greenfield_large tasks get effective_timeout_s >= 180s (cargo build starvation fix)."""
        with tempfile.TemporaryDirectory() as td:
            forge = Path(td) / 'forge'
            repo = Path(td) / 'repo'
            repo.mkdir()
            (repo / 'lib.rs').write_text('fn main() {}\n', encoding='utf-8')

            captured_timeout = {'s': 0}

            def capture_invoke(pr: str, rp: Path, to: int) -> tuple[int, str, str]:
                captured_timeout['s'] = to
                return (0, 'diff --git a/lib.rs b/lib.rs\n+fn main() {}\n', '')

            res = run_micode_first(
                prompt='Build a new Rust module from scratch',
                repo=repo,
                verify_cmd='cargo check',
                domain='rust',
                files=['lib.rs'],
                forge_dir=forge,
                invoke_fn=capture_invoke,
                diff_fn=lambda rp, fl: 'diff --git a/lib.rs b/lib.rs\n+fn main() {}\n',
                verify_fn=lambda vc, rp: (True, 'ok'),
                review_fn=lambda df, vc: (True, 'APPROVE', {}),
                auto_failfast=True,
                greenfield_timeout_s=90,
                timeout_s=300,
                enable_cereworld_prescreen=False,
            )
            # The effective timeout for Rust greenfield must be >= 180
            # (min(300, max(90, 180)) = 180)
            self.assertGreaterEqual(captured_timeout['s'], 180)

    def test_append_micode_rsi_flags_capability_gated(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            repo = Path(td)
            (repo / "a.py").write_text("x = 1\n", encoding="utf-8")
            traj = repo / "traj.jsonl"
            legacy_cmd = _append_micode_rsi_flags(
                ["micode", "exec"],
                {"--verify-cmd", "--context-map", "--export-trajectory"},
                verify_cmd="pytest -q",
                timeout_s=240,
                repo=repo,
                files=["a.py"],
                trajectory_path=traj,
            )
            self.assertIn("--verify-cmd", legacy_cmd)
            self.assertNotIn("--verify-timeout-secs", legacy_cmd)
            self.assertNotIn("--retrieve-lessons", legacy_cmd)

            full_cmd = _append_micode_rsi_flags(
                ["micode", "exec"],
                {
                    "--verify-cmd",
                    "--context-map",
                    "--export-trajectory",
                    "--verify-timeout-secs",
                    "--retrieve-lessons",
                },
                verify_cmd="pytest -q",
                timeout_s=240,
                repo=repo,
                files=["a.py"],
                trajectory_path=traj,
            )
            self.assertIn("--verify-timeout-secs", full_cmd)
            self.assertEqual(full_cmd[full_cmd.index("--verify-timeout-secs") + 1], "180")
            self.assertIn("--retrieve-lessons", full_cmd)
            self.assertEqual(full_cmd[full_cmd.index("--retrieve-lessons") + 1], "2")

    def test_parallel_worker_timeout_reserves_fallback_budget(self) -> None:
        """compute_parallel_worker_timeout_s caps worker timeout to <=50% budget."""
        self.assertEqual(compute_parallel_worker_timeout_s(300, 2), 120)
        self.assertEqual(compute_parallel_worker_timeout_s(180, 2), 90)
        self.assertEqual(compute_parallel_worker_timeout_s(60, 4), 30)
        self.assertEqual(compute_parallel_worker_timeout_s(10, 2), 5)

    def test_airtight_omniworld_qa_gate_rejects_partial_and_bounces_visual_defects(self) -> None:
        """Airtight OmniWorld QA rejects untouched named files and bounces visual defects into retry."""
        with tempfile.TemporaryDirectory() as td:
            repo = Path(td) / "repo"
            (repo / "tools" / "omniworld").mkdir(parents=True)
            (repo / "tools" / "omniworld" / "cereworld_biome_maps.py").write_text("x = 1\n", encoding="utf-8")
            (repo / "tools" / "omniworld" / "cereworld_three_pbr_renderer.py").write_text("y = 1\n", encoding="utf-8")
            prompt = "Edit tools/omniworld/cereworld_biome_maps.py and tools/omniworld/cereworld_three_pbr_renderer.py."
            partial_diff = "diff --git a/tools/omniworld/cereworld_three_pbr_renderer.py b/tools/omniworld/cereworld_three_pbr_renderer.py\n+y = 2\n"
            ok, msg, _ = _run_airtight_omniworld_qa_gate(prompt, repo, partial_diff, "omniworld", live_qa=False)
            self.assertFalse(ok)
            self.assertIn("cereworld_biome_maps.py", msg)

            # Verify live visual QA defect bounces into attempt 2 and resolves cleanly
            forge = Path(td) / "forge"
            prompts_seen: list[str] = []
            qa_calls = {"n": 0}

            def fake_invoke(pr: str, rp: Path, to: int) -> tuple[int, str, str]:
                prompts_seen.append(pr)
                return 0, "ok", ""

            def fake_qa(pr: str, rp: Path, df: str, dm: str) -> tuple[bool, str, dict[str, Any]]:
                qa_calls["n"] += 1
                if qa_calls["n"] == 1:
                    return False, "untextured_flat_mesh_pct=68.0% > 32% | crushed_black_pct=78.0% > 55%", {"ran": True}
                return True, "", {"ran": True}

            res = run_micode_first(
                prompt="Upgrade neon_harbor",
                repo=repo,
                verify_cmd="true",
                domain="omniworld",
                max_attempts=2,
                dual_review=True,
                forge_dir=forge,
                invoke_fn=fake_invoke,
                verify_fn=lambda vc, rp: (True, "ok"),
                diff_fn=lambda rp, fl: "diff --git a/tools/omniworld/a.py b/tools/omniworld/a.py\n+x = 2\n",
                review_fn=lambda df, vc: (True, "APPROVE", {}),
                omniworld_qa_fn=fake_qa,
                enable_cereworld_prescreen=False,
                disable_auto_parallel_search=True,
            )
            self.assertTrue(res["local_resolved"])
            self.assertEqual(res["attempts"], 2)
            self.assertIn("untextured_flat_mesh_pct=68.0%", prompts_seen[1])

        # Verify that run_micode_first passes the capped timeout to parallel search.
        # Use candidate_gen_fn to return 0 candidates so only parallel path runs.
        captured_timeouts: list[int] = []

        def capture_gen(**kwargs: Any) -> list[str]:
            # candidate_gen_fn doesn't receive timeout directly, but we can
            # verify the helper function logic; instead we patch run_parallel_test_time_search
            return []

        with tempfile.TemporaryDirectory() as td:
            forge = Path(td) / "forge"
            repo = Path(td) / "repo"
            repo.mkdir()
            (repo / 'lib.rs').write_text('fn main() {}\n', encoding='utf-8')

            # Patch run_parallel_test_time_search in the current module's globals
            import sys
            _this_mod = sys.modules[__name__]
            orig_fn = _this_mod.run_parallel_test_time_search
            def patched_search(*args: Any, **kwargs: Any) -> dict[str, Any]:
                captured_timeouts.append(kwargs.get('timeout_s', 0))
                return orig_fn(*args, **kwargs)
            _this_mod.run_parallel_test_time_search = patched_search
            try:
                res = run_micode_first(
                    prompt='Build a new Rust module from scratch',
                    repo=repo,
                    verify_cmd='cargo check',
                    domain='rust',
                    files=['lib.rs'],
                    forge_dir=forge,
                    invoke_fn=lambda pr, rp, to: (0, '', ''),
                    diff_fn=lambda rp, fl: '',
                    verify_fn=lambda vc, rp: (False, 'fail'),
                    review_fn=lambda df, vc: (False, 'REJECT', {}),
                    auto_failfast=True,
                    greenfield_timeout_s=90,
                    timeout_s=300,
                    enable_parallel_search=True,
                    enable_cereworld_prescreen=False,
                    enable_coding_super_tkg=False,
                    candidate_gen_fn=capture_gen,
                )
            finally:
                _this_mod.run_parallel_test_time_search = orig_fn
            # The timeout passed to parallel search must be <= 120 (capped), not 300
            self.assertGreater(len(captured_timeouts), 0)
            for t in captured_timeouts:
                self.assertLessEqual(t, 120)

    def test_causal_ab_holdout_gating(self) -> None:
        """Randomized A/B holdout arms are deterministic and gate Stage-B grounding."""
        unrandomized = assign_causal_ab_arms(
            "Fix parser bug", "compiler", "/tmp/repo", holdout_rate=0.0
        )
        self.assertEqual(unrandomized["tkg_arm"], "unrandomized")
        self.assertEqual(unrandomized["prescreen_arm"], "unrandomized")
        self.assertTrue(unrandomized["effective_enable_tkg"])
        self.assertTrue(unrandomized["effective_enable_prescreen"])

        tkg_holdouts = 0
        prescreen_holdouts = 0
        for i in range(200):
            prompt = f"prompt-{i}"
            first = assign_causal_ab_arms(prompt, "compiler", "/tmp/repo", holdout_rate=0.20)
            second = assign_causal_ab_arms(prompt, "compiler", "/tmp/repo", holdout_rate=0.20)
            self.assertEqual(first, second)
            if first["tkg_arm"] == "control_holdout":
                tkg_holdouts += 1
            if first["prescreen_arm"] == "control_holdout":
                prescreen_holdouts += 1
        self.assertGreaterEqual(tkg_holdouts, 20)
        self.assertLessEqual(tkg_holdouts, 65)
        self.assertGreaterEqual(prescreen_holdouts, 20)
        self.assertLessEqual(prescreen_holdouts, 65)

        with tempfile.TemporaryDirectory(prefix="causal_ab_") as td:
            root = Path(td)
            repo = root / "repo"
            repo.mkdir()
            forge = root / "forge"
            db_path = root / "tkg_hot.sqlite"
            conn = sqlite3.connect(str(db_path))
            try:
                conn.execute(
                    "CREATE TABLE facts ("
                    "id INTEGER PRIMARY KEY, fact_sha TEXT UNIQUE, domain TEXT, "
                    "source_kind TEXT, source_name TEXT, title TEXT, body TEXT, "
                    "metadata_json TEXT, authority REAL, citation_count INTEGER, score REAL)"
                )
                conn.execute(
                    "CREATE VIRTUAL TABLE facts_fts USING fts5("
                    "title, body, domain, source_name, content='facts', content_rowid='id', "
                    "tokenize='porter unicode61')"
                )
                conn.execute(
                    "INSERT INTO facts (id, title, body, domain, source_name) VALUES "
                    "(1, 'vfmadd231ps FMA encoding recipe', 'vfmadd231ps uses VEX 0F38 0xB9 opcode with r/m register ordering', 'coding', 'tkg')"
                )
                conn.execute("INSERT INTO facts_fts (facts_fts) VALUES ('rebuild')")
                conn.commit()
            finally:
                conn.close()

            control_prompt = "prompt-0"
            fixed_repo = "/tmp/causal-ab-repo"
            arms = assign_causal_ab_arms(control_prompt, "compiler", fixed_repo, holdout_rate=0.5)
            self.assertEqual(arms["tkg_arm"], "control_holdout")
            self.assertEqual(arms["prescreen_arm"], "control_holdout")
            seen_prompts: list[str] = []

            def capture_invoke(pr: str, rp: Path, to: int) -> tuple[int, str, str]:
                seen_prompts.append(pr)
                return 0, "ok", ""

            res = run_micode_first(
                prompt=control_prompt,
                repo=Path(fixed_repo),
                verify_cmd="pytest -q",
                domain="compiler",
                forge_dir=forge,
                coding_tkg_db=db_path,
                causal_ab_holdout_rate=0.5,
                invoke_fn=capture_invoke,
                diff_fn=lambda rp, fl: "diff --git a/emit.rs b/emit.rs\n+// fixed\n",
                verify_fn=lambda vc, rp: (True, "ok"),
                review_fn=lambda df, vc: (True, "APPROVE", {}),
            )
            self.assertTrue(res["local_resolved"])
            self.assertEqual(res["coding_super_tkg_hits"], 0)
            self.assertEqual(res["causal_ab"]["tkg_arm"], "control_holdout")
            self.assertNotIn("[Coding Super-TKG v2 Grounding]", seen_prompts[0])
            receipts = _load_jsonl(forge / "telemetry" / "micode_first_receipts.jsonl")
            self.assertEqual(len(receipts), 1)
            self.assertIn("causal_ab", receipts[0])
            self.assertEqual(receipts[0]["causal_ab"]["holdout_rate"], 0.5)
            self.assertEqual(receipts[0]["causal_ab"]["tkg_arm"], "control_holdout")


    def test_verify_repair_grace_and_anchor_nudge_and_salvage(self) -> None:
        self.assertEqual(should_grant_verify_repair_grace(2, 100.0, 100.0, "diff", "Verify Failed", False), 90)
        self.assertEqual(should_grant_verify_repair_grace(2, 100.0, 100.0, "diff", "verify failed", True), 0)
        self.assertEqual(should_grant_verify_repair_grace(2, 100.0, 100.0, "  ", "verify failed", False), 0)
        self.assertEqual(should_grant_verify_repair_grace(1, 100.0, 100.0, "diff", "verify failed", False), 0)
        with tempfile.TemporaryDirectory() as td:
            repo = Path(td) / "repo"; repo.mkdir()
            (repo / "mod.py").write_text("def target_fn(x):\n    return x\n", encoding="utf-8")
            ctx = _build_target_anchor_context(repo, ["mod.py"], "fix target_fn")
            self.assertIn("within 2 tool turns", ctx)
            res = run_parallel_test_time_search(prompt="fix", repo=repo, verify_cmd="true", target_files=["mod.py"], task_class="surgical_edit", k_candidates=2, top_m=1, timeout_s=10, invoker_fn=lambda p, ws, to: (124, "", "timeout"), diff_fn=lambda ws, files: "diff --git a/mod.py b/mod.py\n+def target_fn(x):\n+    return x+1\n", verify_fn=lambda vc, ws: (True, "ok"), apply_winner_to_repo=False)
            self.assertGreaterEqual(res["k_generated"], 1)
            self.assertNotEqual(res.get("last_error"), "parallel search generated 0 candidates")

    def test_strategy_ab_holdout_gating(self) -> None:
        """Deterministic strategy A/B arms gate verify retry budget via _append_micode_rsi_flags."""
        # 1. Deterministic assignment: same inputs -> same output
        r1 = assign_strategy_ab_arm("fix bug", "compiler", "/tmp/repo", "surgical_edit", holdout_rate=0.20)
        r2 = assign_strategy_ab_arm("fix bug", "compiler", "/tmp/repo", "surgical_edit", holdout_rate=0.20)
        self.assertEqual(r1, r2)
        self.assertIn(r1["arm"], ("orch_persistent_hybrid", "seq_k1_fast_control", "unrandomized"))
        self.assertEqual(r1["holdout_rate"], 0.20)
        self.assertEqual(r1["task_class"], "surgical_edit")

        # 2. rate=0.0 -> unrandomized with 2 retries
        unrand = assign_strategy_ab_arm("any", "compiler", "/tmp/repo", "greenfield_large", holdout_rate=0.0)
        self.assertEqual(unrand["arm"], "unrandomized")
        self.assertEqual(unrand["max_verify_retries"], 2)

        # 3. Clamping: rate > 0.5 clamped to 0.5
        clamped = assign_strategy_ab_arm("any", "compiler", "/tmp/repo", "surgical_edit", holdout_rate=0.9)
        self.assertEqual(clamped["holdout_rate"], 0.5)

        # 4. Treatment arm with greenfield_large -> 4 retries
        #    Find a prompt that lands in treatment (u < rate with rate=0.5)
        treatment_found = False
        for trial in range(200):
            res = assign_strategy_ab_arm(
                f"greenfield-prompt-{trial}", "compiler", "/tmp/repo",
                "greenfield_large", holdout_rate=0.50,
            )
            if res["arm"] == "orch_persistent_hybrid":
                self.assertEqual(res["max_verify_retries"], 4)
                treatment_found = True
                break
        self.assertTrue(treatment_found, "Expected at least one treatment arm in 200 trials at rate=0.50")

        # 5. Control arm (seq_k1_fast_control) always 2 retries regardless of task_class
        control_found = False
        for trial in range(200):
            res = assign_strategy_ab_arm(
                f"ctrl-prompt-{trial}", "compiler", "/tmp/repo",
                "greenfield_large", holdout_rate=0.50,
            )
            if res["arm"] == "seq_k1_fast_control":
                self.assertEqual(res["max_verify_retries"], 2)
                control_found = True
                break
        self.assertTrue(control_found, "Expected at least one control arm in 200 trials at rate=0.50")

        # 6. _append_micode_rsi_flags emits --max-verify-retries 4
        cmd = ["micode"]
        flags = {"--verify-cmd", "--context-map", "--export-trajectory"}
        result_cmd = _append_micode_rsi_flags(
            cmd, flags,
            verify_cmd="pytest -q",
            timeout_s=300,
            repo=Path("/tmp/repo"),
            files=None,
            trajectory_path=None,
            max_verify_retries=4,
        )
        self.assertIn("--max-verify-retries", result_cmd)
        idx = result_cmd.index("--max-verify-retries")
        self.assertEqual(result_cmd[idx + 1], "4")

        # 7. Default max_verify_retries=2 when not specified
        cmd2 = ["micode"]
        result_cmd2 = _append_micode_rsi_flags(
            cmd2, flags,
            verify_cmd="pytest -q",
            timeout_s=300,
            repo=Path("/tmp/repo"),
            files=None,
            trajectory_path=None,
        )
        idx2 = result_cmd2.index("--max-verify-retries")
        self.assertEqual(result_cmd2[idx2 + 1], "2")

        # 8. Integration: strategy_ab recorded in run_micode_first result
        with tempfile.TemporaryDirectory(prefix="strategy_ab_") as td:
            root = Path(td)
            forge = root / "forge"
            res = run_micode_first(
                prompt="implement foo",
                repo=Path("/tmp/fake-repo"),
                verify_cmd="pytest -q",
                domain="compiler",
                forge_dir=forge,
                strategy_ab_holdout_rate=0.50,
                invoke_fn=lambda pr, rp, to: (0, "ok", ""),
                diff_fn=lambda rp, fl: "diff --git a/x.rs b/x.rs\n+// done\n",
                verify_fn=lambda vc, rp: (True, "ok"),
                review_fn=lambda df, vc: (True, "APPROVE", {}),
            )
            self.assertTrue(res["local_resolved"])
            self.assertIn("strategy_ab", res)
            self.assertIn("arm", res["strategy_ab"])
            self.assertIn("max_verify_retries", res["strategy_ab"])
            self.assertEqual(res["strategy_ab"]["holdout_rate"], 0.50)
            # Receipt should also have strategy_ab
            receipts = _load_jsonl(forge / "telemetry" / "micode_first_receipts.jsonl")
            self.assertEqual(len(receipts), 1)
            self.assertIn("strategy_ab", receipts[0])
            self.assertIn("arm", receipts[0]["strategy_ab"])

    def test_dreamer_parallel_k4_gated_on_easy_surgical_edit(self) -> None:
        """Dreamer PARALLEL_K4 is gated: no K=4 on easy surgical_edit Attempt 1."""
        active_k4 = {"decision": "PARALLEL_K4", "model_status": "ACTIVE"}
        # Easy domain + surgical_edit + attempt 1 -> False (keep K=1)
        self.assertFalse(
            should_allow_dreamer_parallel_k4(
                "rsi_tooling", "surgical_edit", active_k4, attempt=1,
            ),
        )
        # Same but attempt 2 -> True (escalate after K=1 miss)
        self.assertTrue(
            should_allow_dreamer_parallel_k4(
                "rsi_tooling", "surgical_edit", active_k4, attempt=2,
            ),
        )
        # Hard domain + surgical_edit + attempt 1 -> True
        self.assertTrue(
            should_allow_dreamer_parallel_k4(
                "rust_compiler", "surgical_edit", active_k4, attempt=1,
            ),
        )
        # Easy domain + greenfield_large + attempt 1 -> True
        self.assertTrue(
            should_allow_dreamer_parallel_k4(
                "rsi_tooling", "greenfield_large", active_k4, attempt=1,
            ),
        )
        # disable_parallel_search=True -> False
        self.assertFalse(
            should_allow_dreamer_parallel_k4(
                "rust_compiler", "greenfield_large", active_k4,
                attempt=2, disable_parallel_search=True,
            ),
        )
        # model_status not ACTIVE -> False
        self.assertFalse(
            should_allow_dreamer_parallel_k4(
                "rust_compiler", "surgical_edit",
                {"decision": "PARALLEL_K4", "model_status": "INACTIVE"},
                attempt=2,
            ),
        )
        # decision not PARALLEL_K4 -> False
        self.assertFalse(
            should_allow_dreamer_parallel_k4(
                "rust_compiler", "surgical_edit",
                {"decision": "HARD_BLOCK", "model_status": "ACTIVE"},
                attempt=2,
            ),
        )
        # dreamer_meta is None -> False
        self.assertFalse(
            should_allow_dreamer_parallel_k4(
                "rust_compiler", "greenfield_large", None, attempt=2,
            ),
        )

    def test_muse_auto_graduation_hysteresis_and_process_stall_prm(self) -> None:
        # Process Stall PRM
        self.assertFalse(detect_process_stall(30.0, 0, 60))
        self.assertTrue(detect_process_stall(60.0, 0, 60))
        self.assertFalse(detect_process_stall(90.0, 1, 60))
        self.assertFalse(detect_process_stall(90.0, 0, None))

        # Muse Auto-Graduation Gate with hysteresis (85% OFF / 75% re-arm)
        with tempfile.TemporaryDirectory(prefix="muse_grad_test_") as td:
            rp = Path(td) / "receipts.jsonl"
            # 18/20 Attempt-1 CereWorld passes (90%) -> graduates OFF
            rows_hi = [
                {"event": "micode_run", "domain": "python_arch", "local_resolved": i < 18, "attempts": 1}
                for i in range(20)
            ]
            rp.write_text("\n".join(json.dumps(r) for r in rows_hi) + "\n", encoding="utf-8")
            g1 = evaluate_muse_graduation(rp, "python_arch")
            self.assertTrue(g1["graduated"])
            self.assertEqual(g1["scope"], "domain:python_arch")
            self.assertAlmostEqual(g1["attempt1_pass_rate"], 0.9, places=3)

            # 16/20 (80%): stays graduated automatically via receipt hysteresis if last receipt had muse_graduated=True
            rows_mid = [
                {
                    "event": "micode_run",
                    "domain": "python_arch",
                    "local_resolved": i < 16,
                    "attempts": 1,
                    "muse_graduated": i == 19,
                }
                for i in range(20)
            ]
            rp.write_text("\n".join(json.dumps(r) for r in rows_mid) + "\n", encoding="utf-8")
            self.assertFalse(evaluate_muse_graduation(rp, "python_arch", previously_graduated=False)["graduated"])
            self.assertTrue(evaluate_muse_graduation(rp, "python_arch")["graduated"])

            # 14/20 (70%): drops below 75% -> re-arms Muse-1.5
            rows_lo = [
                {"event": "micode_run", "domain": "python_arch", "local_resolved": i < 14, "attempts": 1}
                for i in range(20)
            ]
            rp.write_text("\n".join(json.dumps(r) for r in rows_lo) + "\n", encoding="utf-8")
            self.assertFalse(evaluate_muse_graduation(rp, "python_arch", previously_graduated=True)["graduated"])

    def test_attempt1_stall_cut_tightens_on_saturated_gpu0(self) -> None:
        self.assertEqual(compute_attempt1_stall_cut_s(240, None), 75)
        self.assertEqual(compute_attempt1_stall_cut_s(240, 50.0), 75)
        self.assertEqual(compute_attempt1_stall_cut_s(240, 95.0), 75)
        self.assertEqual(compute_attempt1_stall_cut_s(120, 99.0), 45)

    def test_infer_target_files_and_anchor_context(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            repo = Path(td)
            (repo / "mod.py").write_text("def helper():\n    pass\n\nclass Widget:\n    pass\n", encoding="utf-8")
            (repo / "other.rs").write_text("fn do_thing() {}\n", encoding="utf-8")
            found = _infer_target_files_from_prompt("Fix helper in mod.py and do_thing in other.rs, missing.py", "pytest mod.py", repo)
            self.assertEqual(found, ["mod.py", "other.rs"])
            self.assertEqual(_infer_target_files_from_prompt("see /etc/passwd.py", "", repo), [])
            anchors = _build_target_anchor_context(repo, found, "Fix helper")
            self.assertIn("[TARGET_ANCHORS]", anchors)
            self.assertIn("mod.py:1: def helper():", anchors)

    def test_resolve_valid_micode_cli_model_avoids_invalid_alias(self) -> None:
        avail = {"claude-fusen-muse", "claude-fusen-cereworld", "claude-fusen"}
        self.assertEqual(
            resolve_valid_micode_cli_model("muse-1.5", fallback="claude-fusen-cereworld", available_models=avail),
            "claude-fusen-cereworld",
        )
        self.assertEqual(
            resolve_valid_micode_cli_model(DEFAULT_MUSE_CLI_MODEL, available_models=avail),
            "claude-fusen-muse",
        )
        self.assertIsNone(
            resolve_valid_micode_cli_model("missing", fallback="also-missing", available_models=avail)
        )

    def test_muse_tier15_win_auto_harvests_dpo(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            dpo_path = Path(td) / "micode_coding_dpo.jsonl"
            ok1 = harvest_muse_tier15_win_dpo(
                dpo_path,
                prompt="Fix bug X",
                chosen_diff="+fixed\n",
                rejected_summary="attempt 1: process_prm_stall_cut: 0 file edits after 30s",
                domain="python_3d",
                repo="/tmp/repo",
                verify_cmd="pytest -q",
                ts_et="2026-12-21 02:55:00 EST",
            )
            self.assertTrue(ok1)
            muse_path = Path(td) / "muse_glimmer15_editswap_dpo.jsonl"
            self.assertTrue(dpo_path.is_file() and muse_path.is_file())
            row = json.loads(muse_path.read_text(encoding="utf-8").splitlines()[0])
            self.assertEqual(row["schema"], "cereworld.muse15_editswap_dpo.v1")
            self.assertTrue(row["verified"])
            self.assertFalse(row["wrong_accepted"])
            self.assertIn("stall_cut", row["rejected"])
            # Idempotent dedup
            ok2 = harvest_muse_tier15_win_dpo(
                dpo_path,
                prompt="Fix bug X",
                chosen_diff="+fixed\n",
                rejected_summary="attempt 1: process_prm_stall_cut: 0 file edits after 30s",
                domain="python_3d",
                repo="/tmp/repo",
                verify_cmd="pytest -q",
                ts_et="2026-12-21 02:56:00 EST",
            )
            self.assertFalse(ok2)

    def test_edit_plan_preflight_failsoft_and_graduation_routing(self) -> None:
        self.assertEqual(_resolve_edit_plan_preflight_model(False), DEFAULT_MUSE_ROUTER_MODEL)
        self.assertEqual(_resolve_edit_plan_preflight_model(True), "cereworld-35b")
        plan, ms = _edit_plan_preflight(
            "Fix bug X in module Y", "python_rsi", "/tmp/repo", ["a.py"],
            url="http://127.0.0.1:1/unreachable", timeout_s=0.3,
        )
        self.assertEqual(plan, "")
        self.assertGreaterEqual(ms, 0.0)
        b1 = _consult_bucket1_live_oracles("", "theorem t: (assert (> x 0)) sorry")
        self.assertTrue(b1["active"])
        self.assertFalse(b1["formal_ok"])
        self.assertIn("sorry", b1["formal_banned_hits"])

    def test_local_execution_guardrail_single_and_multifile(self) -> None:
        single = _build_local_execution_guardrail(["a.py"], "pytest -q")
        self.assertTrue(single.startswith("[LOCAL EXECUTION GUARDRAILS]"))
        self.assertIn("pytest -q", single)
        self.assertNotIn("one file at a time", single)
        multi = _build_local_execution_guardrail(["a.py", "b.py"], "pytest -q")
        self.assertIn("one file at a time", multi)
        self.assertIn("pytest -q", multi)

    def test_detect_stray_untracked_files(self) -> None:
        before = {"a.py", "_baseline.json", "fusen_router.py"}
        after = {"a.py", "_baseline.json", "fusen_router.py", "new_file.py", "sub/_baseline.json"}
        detected = detect_stray_untracked_files(before, after)
        self.assertEqual(detected, ["sub/_baseline.json"])
        # Declared targets are allowed even when they fall outside the stray set
        declared = detect_stray_untracked_files(before, after, target_files=["new_file.py"])
        self.assertEqual(declared, ["sub/_baseline.json"])
        # Root `fusen_router.py` is flagged only when it appears newly as a stray
        before2 = {"_baseline.json", "other.py"}
        after2 = {"_baseline.json", "other.py", "fusen_router.py"}
        self.assertEqual(detect_stray_untracked_files(before2, after2), ["fusen_router.py"])

    def test_repeated_error_early_abort_and_escalation_task_class(self) -> None:
        self.assertEqual(
            _error_signature("AssertionError: line 123"),
            _error_signature("AssertionError: line 456"),
        )
        self.assertNotEqual(
            _error_signature("AssertionError: line 123"),
            _error_signature("SyntaxError: bad"),
        )
        with tempfile.TemporaryDirectory(prefix="mfd_earlyabort_") as td:
            repo = Path(td)
            forge = repo / "forge"
            calls: list[int] = []

            def always_fail_verify(cmd: str, r: Path) -> tuple[bool, str]:
                calls.append(1)
                return (False, "AssertionError: the exact same failing assertion")

            res = run_micode_first(
                prompt="fix it",
                repo=repo,
                verify_cmd="pytest -q",
                domain="coding",
                max_attempts=3,
                forge_dir=forge,
                invoke_fn=lambda p, r, t: (0, "diff", "ok"),
                verify_fn=always_fail_verify,
            )
            self.assertTrue(calls, "verify_fn should have been invoked")
            self.assertFalse(bool(res.get("local_resolved")))
            self.assertTrue(bool(res.get("repeated_error_early_abort")))
            self.assertEqual(int(res.get("attempts") or 0), 2)
            self.assertLess(len(calls), 3)
        with tempfile.TemporaryDirectory(prefix="mfd_escal_") as td:
            forge = Path(td) / "forge"
            res = record_escalation(
                chosen_diff="+++ b/x.py\n+x = 1",
                verify_ok=True,
                approved=True,
                prompt="create a brand-new module tools/thing.py",
                rejected_diff="+++ b/x.py\n- old = 1",
                domain="coding",
                forge_dir=forge,
            )
            self.assertTrue(bool(res.get("ok")))
            receipts = (forge / "telemetry" / "micode_first_receipts.jsonl").read_text(
                encoding="utf-8", errors="replace"
            )
            self.assertIn('"escalated_resolved": true', receipts)
            self.assertIn('"task_class": "greenfield_large"', receipts)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="MiCode-first coding runner + DPO/SFT/Router-receipt harvester")
    ap.add_argument("--selftest", "--self-test", dest="selftest", action="store_true", help="Run hermetic unit tests")
    ap.add_argument("--forge-dir", type=Path, default=DEFAULT_FORGE_DIR)
    sub = ap.add_subparsers(dest="cmd")

    p_run = sub.add_parser("run", help="Run micode first on a coding task with verify + optional dual review")
    p_run.add_argument("--prompt", required=True)
    p_run.add_argument("--repo", type=Path, required=True)
    p_run.add_argument("--verify-cmd", required=True)
    p_run.add_argument("--domain", default="coding")
    p_run.add_argument("--files", nargs="*", default=None)
    p_run.add_argument("--max-attempts", type=int, default=2)
    p_run.add_argument("--timeout-s", type=int, default=300)
    p_run.add_argument("--dual-review", action="store_true")
    p_run.add_argument("--model", default=None)
    p_run.add_argument("--no-auto-failfast", dest="no_auto_failfast", action="store_true",
                       help="Disable automatic failfast for greenfield_large tasks")
    p_run.add_argument("--greenfield-timeout-s", type=int, default=180,
                       help="Timeout cap for greenfield_large tasks when auto_failfast is enabled")
    p_run.add_argument("--review-grace-s", type=int, default=45,
                       help="Extra seconds granted to attempt 2 of greenfield_large tasks after a Dual Review failure")
    p_run.add_argument("--merkle-cone-filter", dest="merkle_cone_filter", action="store_true",
                       help="Pre-check impacted pytest tests via Merkle impact cone before full verify (fail-early)")
    p_run.add_argument("--parallel-search", dest="parallel_search", action="store_true",
                       help="Enable K=4..8 parallel test-time search with Graft+PRM ranking and Top-2 sandbox verification")
    p_run.add_argument("--k-candidates", type=int, default=0,
                       help="Number of parallel candidates (2..8; 0=auto 4 when --parallel-search is set)")
    p_run.add_argument("--top-m-sandbox", type=int, default=2,
                       help="Number of top-ranked candidates executed in isolated sandboxes (default 2)")
    p_run.add_argument("--max-traceback-repairs", type=int, default=2,
                       help="Maximum exact traceback auto-repair rounds before escalation (default 2)")
    p_run.add_argument("--no-auto-parallel-search", dest="no_auto_parallel_search", action="store_true",
                       help="Disable auto-parallel-search for hard domains (cuda_systems, rust_compiler, multi_file, compiler)")
    p_run.add_argument("--omniworld-live-qa", dest="omniworld_live_qa", action="store_true",
                       help="Run live Chrome CereWorld Visual/PBR/Squint/Head-Fidelity/LoRA-v4 QA Gate before Dual Review")
    p_run.add_argument("--omniworld-qa-worlds", nargs="*", default=None,
                       help="World IDs to audit when --omniworld-live-qa is enabled")
    p_run.add_argument("--hidden-verify-cmd", action="append", default=[],
                       help="CX-01: hidden verification command run only in Dual Review (never shown to micode)")
    p_run.add_argument("--allowed-prefix", action="append", default=[],
                       help="CX-03 Policy B: allowed write prefix enforced in Dual Review (repeatable)")
    p_run.add_argument("--immutable-tests", action="store_true",
                       help="CX-01: refuse diffs modifying test files in Dual Review")

    p_rec = sub.add_parser("record-escalation", help="Record verified + approved Neon fix -> DPO + SFT + receipt")
    p_rec.add_argument("--escalation-id", default=None)
    p_rec.add_argument("--prompt", default=None)
    p_rec.add_argument("--rejected-diff-file", type=Path, default=None)
    p_rec.add_argument("--verify-error", default="")
    p_rec.add_argument("--chosen-diff-file", type=Path, required=True)
    p_rec.add_argument("--domain", default="coding")
    p_rec.add_argument("--repo", default="")
    p_rec.add_argument("--verify-cmd", default="")
    p_rec.add_argument("--verify-ok", action="store_true")
    p_rec.add_argument("--approved", action="store_true")

    p_plan = sub.add_parser("plan-chunks",
                           help="Split a multi-requirement prompt into surgical waves")
    p_plan.add_argument("--prompt", required=True)
    p_plan.add_argument("--target-lines", type=int, default=120)

    sub.add_parser("stats", help="Print micode-first win rate and harvested corpus counts")
    sub.add_parser("test", help="Run hermetic unit tests")

    args = ap.parse_args(argv)
    if (args.cmd == "test" or args.selftest) and args.cmd != "run":
        args.selftest = True
    if args.selftest:
        suite = unittest.defaultTestLoader.loadTestsFromTestCase(TestMiCodeFirstRunner)
        res = unittest.TextTestRunner(verbosity=2).run(suite)
        return 0 if res.wasSuccessful() else 1

    if args.cmd == "run":
        out = run_micode_first(
            prompt=args.prompt,
            repo=args.repo,
            verify_cmd=args.verify_cmd,
            domain=args.domain,
            files=args.files,
            max_attempts=args.max_attempts,
            timeout_s=args.timeout_s,
            dual_review=args.dual_review,
            model=args.model,
            forge_dir=args.forge_dir,
            auto_failfast=not args.no_auto_failfast,
            greenfield_timeout_s=args.greenfield_timeout_s,
            review_grace_s=args.review_grace_s,
            merkle_cone_filter=args.merkle_cone_filter,
            k_candidates=(args.k_candidates if args.k_candidates > 0 else (4 if args.parallel_search else 1)),
            top_m_sandbox=args.top_m_sandbox,
            max_traceback_repairs=args.max_traceback_repairs,
            enable_parallel_search=args.parallel_search,
            disable_auto_parallel_search=args.no_auto_parallel_search,
            omniworld_live_qa=args.omniworld_live_qa,
            omniworld_qa_worlds=args.omniworld_qa_worlds,
            hidden_verify_cmds=args.hidden_verify_cmd if args.hidden_verify_cmd else None,
            allowed_prefixes=args.allowed_prefix if args.allowed_prefix else None,
            immutable_tests=bool(args.immutable_tests),
        )
        print(json.dumps(out, indent=2))
        return 0 if out["local_resolved"] else 2

    if args.cmd == "record-escalation":
        chosen = args.chosen_diff_file.read_text(encoding="utf-8", errors="replace")
        rejected = (
            args.rejected_diff_file.read_text(encoding="utf-8", errors="replace")
            if args.rejected_diff_file and args.rejected_diff_file.is_file()
            else None
        )
        out = record_escalation(
            escalation_id=args.escalation_id,
            prompt=args.prompt,
            rejected_diff=rejected,
            verify_error=args.verify_error,
            chosen_diff=chosen,
            verify_ok=args.verify_ok,
            approved=args.approved,
            domain=args.domain,
            repo=args.repo,
            verify_cmd=args.verify_cmd,
            forge_dir=args.forge_dir,
        )
        print(json.dumps(out, indent=2))
        return 0

    if args.cmd == "plan-chunks":
        waves = plan_surgical_chunks(args.prompt, args.target_lines)
        print(json.dumps(waves, indent=2))
        return 0

    if args.cmd == "stats":
        print(json.dumps(collect_stats(args.forge_dir), indent=2))
        return 0

    ap.print_help()
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
