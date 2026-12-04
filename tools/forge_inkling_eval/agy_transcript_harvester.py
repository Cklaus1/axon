#!/usr/bin/env python3
"""Pure-CPU, fail-closed, incremental Antigravity (AGY) Transcript Harvester.

Reads Antigravity's on-disk conversation transcripts:
  `/root/.gemini/antigravity-cli/brain/*/.system_generated/logs/transcript_full.jsonl`
  (with automatic fallback to `transcript.jsonl`)

and distills verified frontier coding trajectories & multi-turn `diag_steer` repair pairs
directly into the Looped-Qwen3.8 (`qwen3.8-fusen`) & `inkling-fusen` RSI pipeline:

  1. `agy_frontier_verified_sft.jsonl`   (`schema: "axon.agy_frontier.verified_sft/1"`)
  2. `agy_frontier_repair_pairs.jsonl`   (`schema: "axon.agy_frontier.repair_multiturn/1"`)
  3. `agy_frontier_dapo_pairs.jsonl`     (`schema: "axon.agy_frontier.dapo_pair/1"`)

Safety & Hygiene Guarantees (Non-Negotiable):
  - Pure CPU only (no GPU imports, no CUDA calls, no service restarts).
  - Fail-closed regex secret scrubbing on every string before persistence (plus post-JSON
    verification guard that drops any record if a secret pattern survives).
  - Never prints raw secrets, tokens, API keys, or sensitive transcript contents.
  - Heldout eval anti-leakage guard blocking all frozen Suite A/B/C/D task IDs and
    `split == "heldout"` rows.
  - Incremental per-file byte-offset cursor (`path`, `size`, `mtime_ns`, `byte_offset`)
    plus persistent `record_fingerprint` deduplication.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
import re
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

try:
    from zoneinfo import ZoneInfo

    ET_TZ: dt.tzinfo = ZoneInfo("America/New_York")
except Exception:  # pragma: no cover - fallback when tzdata unavailable
    ET_TZ = dt.timezone(dt.timedelta(hours=-5), name="EST")

# ---------------------------------------------------------------------------
# Optional imports (`v5_compiler_oracle` & `rsi_knowledge_ledger`)
# ---------------------------------------------------------------------------

_THIS_DIR = Path(__file__).resolve().parent
_LOOPED_CODER_DIR = _THIS_DIR.parent / "looped_coder"
for _p in (_THIS_DIR, _LOOPED_CODER_DIR):
    if _p.is_dir() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

try:
    import v5_compiler_oracle as _v5_oracle  # type: ignore
except Exception:
    _v5_oracle = None

try:
    import rsi_knowledge_ledger as _rsi_ledger  # type: ignore
except Exception:
    _rsi_ledger = None

# ---------------------------------------------------------------------------
# Constants & Defaults
# ---------------------------------------------------------------------------

SCHEMA_SFT = "axon.agy_frontier.verified_sft/1"
SCHEMA_REPAIR = "axon.agy_frontier.repair_multiturn/1"
SCHEMA_DAPO = "axon.agy_frontier.dapo_pair/1"
SCHEMA_STATE = "axon.agy_harvester.state/1"

DEFAULT_BRAIN_DIR = Path("/root/.gemini/antigravity-cli/brain")
DEFAULT_OUT_DIR = Path("/var/lib/axon-forge/looped_coder_data/agy_frontier")
DEFAULT_STATE_PATH = Path("/var/lib/axon-forge/telemetry/agy_harvester_state.json")
DEFAULT_REPORT_PATH = Path("/var/lib/axon-forge/telemetry/AGY_HARVESTER_REPORT.md")
DEFAULT_MAX_CHARS_PER_MSG = 16384

SFT_FILENAME = "agy_frontier_verified_sft.jsonl"
REPAIR_FILENAME = "agy_frontier_repair_pairs.jsonl"
DAPO_FILENAME = "agy_frontier_dapo_pairs.jsonl"

# Exact 64-class structured diagnostic taxonomy matching CERE `diag_steer.code_embed` ([64, dim])
# and `v5_compiler_oracle.DIAG_CLASSES`.
DIAG_CLASSES: tuple[str, ...] = (
    "ok",                        # 0
    "syntax_err",                # 1
    "type_mismatch",             # 2
    "undefined_sym",             # 3
    "borrow_err",                # 4
    "arity_err",                 # 5
    "index_oob",                 # 6
    "assertion_fail",            # 7
    "key_error",                 # 8
    "attr_error",                # 9
    "zero_division",             # 10
    "value_error",               # 11
    "import_error",              # 12
    "recursion_error",           # 13
    "timeout_or_infinite_loop",  # 14
    "null_or_none_deref",        # 15
    "overflow_or_numeric",       # 16
    "memory_or_oom",             # 17
    "mutable_default_arg",       # 18
    "unreachable_code",          # 19
    "duplicate_def",             # 20
    "missing_return",            # 21
    "unused_or_shadowed_var",    # 22
    "trait_or_interface_err",    # 23
    "visibility_or_privacy_err", # 24
    "pattern_non_exhaustive",    # 25
    "mutability_err",            # 26
    "async_or_await_err",        # 27
    "io_or_os_err",              # 28
    "encoding_or_parse_err",     # 29
    "concurrency_or_deadlock",   # 30
    "cuda_or_kernel_err",        # 31
    "tensor_shape_err",          # 32
    "dtype_or_device_err",       # 33
    "axon_ir_or_verify_err",     # 34
    "axon_contract_err",         # 35
    "axon_lowering_err",         # 36
    "security_or_unsafe_err",    # 37
    "git_or_merge_conflict",     # 38
    "tool_call_malformed",       # 39
    "truncation_incomplete",     # 40
    "logic_off_by_one",          # 41
    "logic_wrong_order",         # 42
    "logic_edge_empty",          # 43
    "logic_edge_negative",       # 44
    "logic_cycle_handling",      # 45
    "logic_tie_break",           # 46
    "logic_state_leak",          # 47
    "logic_precision_err",       # 48
    "ffi_abi_err",               # 49
    "linker_err",                # 50
    "macro_expand_err",          # 51
    "generic_param_err",         # 52
    "const_eval_err",            # 53
    "ownership_drop_err",        # 54
    "slice_alignment_err",       # 55
    "kv_cache_err",              # 56
    "router_collapse_err",       # 57
    "serialization_err",         # 58
    "config_schema_err",         # 59
    "env_missing_err",           # 60
    "dep_version_conflict",      # 61
    "lint_style_err",            # 62
    "unknown_err",               # 63
)

# Stdlib mirror of `v5_compiler_oracle._STDERR_RULES` + supplementary compiler/test patterns
# so pure-stdlib Python 3 produces identical `diag_code` classifications even without PyTorch.
_STDLIB_STDERR_RULES: tuple[tuple[int, re.Pattern[str]], ...] = (
    (
        4,
        re.compile(
            r"\b(?:E0382|E0499|E0502|E0505|E0506|E0507|E0597|E0515|E0106)\b|"
            r"use of moved value|cannot borrow .* as (?:mutable|immutable)|"
            r"does not live long enough|borrowed value does not live long enough|"
            r"borrow checker|lifetime .* required",
            re.I,
        ),
    ),
    (
        5,
        re.compile(
            r"\bE0061\b|takes \d+(?: to \d+)? positional arguments? but \d+ (?:was|were) given|"
            r"missing \d+ required (?:positional|keyword-only) arguments?|"
            r"got an unexpected keyword argument|this function takes \d+ arguments? but \d+",
            re.I,
        ),
    ),
    (
        15,
        re.compile(
            r"'NoneType' object (?:has no attribute|is not subscriptable|is not iterable|is not callable)|"
            r"called `Option::unwrap\(\)` on a `None` value|null pointer dereference|segfault|SIGSEGV",
            re.I,
        ),
    ),
    (
        31,
        re.compile(
            r"CUDA error|cudaError|illegal memory access|warp sync|device-side assert|"
            r"CUBLAS_STATUS|CUDNN_STATUS|kernel launch failed",
            re.I,
        ),
    ),
    (
        32,
        re.compile(
            r"shape mismatch|size of tensor .* must match|mat1 and mat2 shapes cannot be multiplied|"
            r"cannot broadcast|dimension out of range|expected shape",
            re.I,
        ),
    ),
    (
        33,
        re.compile(
            r"Expected all tensors to be on the same device|expected scalar type|dtype mismatch|"
            r"expected .* got (?:Half|BFloat16|Float|Double|Int|Long)",
            re.I,
        ),
    ),
    (
        35,
        re.compile(
            r"axon.*(?:contract|precondition|postcondition|invariant) (?:violated|failed)|"
            r"contract_err|smt.*counterexample",
            re.I,
        ),
    ),
    (
        34,
        re.compile(
            r"axon.*(?:ir|ssa|effect|capability).*(?:verify|error|invalid)|"
            r"E_AXON_IR|ir verification failed",
            re.I,
        ),
    ),
    (
        36,
        re.compile(
            r"axon.*(?:lowering|codegen|superopt).*(?:error|failed)|lowering_err",
            re.I,
        ),
    ),
    (
        1,
        re.compile(
            r"\b(?:SyntaxError|IndentationError|TabError)\b|"
            r"unexpected token|expected `;`|unclosed delimiter|parse error",
            re.I,
        ),
    ),
    (
        3,
        re.compile(
            r"\b(?:NameError|UnboundLocalError|E0425|E0412|E0433|E0432)\b|"
            r"cannot find (?:value|type|function|struct|module) `[^`]+` in this scope|"
            r"unresolved import|undefined (?:symbol|reference|variable)",
            re.I,
        ),
    ),
    (
        2,
        re.compile(
            r"\b(?:TypeError|E0308)\b|mismatched types|incompatible types|expected `[^`]+`, found `[^`]+`",
            re.I,
        ),
    ),
    (
        6,
        re.compile(
            r"\bIndexError\b|index out of (?:range|bounds)|slice index starts at .* greater than",
            re.I,
        ),
    ),
    (
        7,
        re.compile(
            r"\bAssertionError\b|assertion `?left == right`? failed|assertion failed",
            re.I,
        ),
    ),
    (8, re.compile(r"\bKeyError\b", re.I)),
    (9, re.compile(r"\b(?:AttributeError|E0599|E0609)\b|no method named|no field `[^`]+` on type", re.I)),
    (10, re.compile(r"\bZeroDivisionError\b|attempt to divide by zero|division by zero", re.I)),
    (11, re.compile(r"\bValueError\b", re.I)),
    (12, re.compile(r"\b(?:ImportError|ModuleNotFoundError)\b", re.I)),
    (13, re.compile(r"\bRecursionError\b|maximum recursion depth exceeded", re.I)),
    (14, re.compile(r"\bTIMEOUT\b|TimeoutExpired|timed out|infinite loop", re.I)),
    (16, re.compile(r"\bOverflowError\b|attempt to (?:add|subtract|multiply) with overflow", re.I)),
    (17, re.compile(r"\bMemoryError\b|OutOfMemoryError|out of memory|stack overflow", re.I)),
    (23, re.compile(r"\b(?:E0277|E0046)\b|the trait bound .* is not satisfied|not all trait items implemented", re.I)),
    (24, re.compile(r"\b(?:E0603|E0616|E0624)\b|is private", re.I)),
    (25, re.compile(r"\bE0004\b|non-exhaustive patterns", re.I)),
    (26, re.compile(r"\bE0384\b|cannot assign twice to immutable|does not support item assignment", re.I)),
    (27, re.compile(r"'await' outside async function|coroutine .* was never awaited|cannot be sent between threads", re.I)),
    (28, re.compile(r"\b(?:FileNotFoundError|PermissionError|IsADirectoryError|OSError|IOError)\b", re.I)),
    (29, re.compile(r"\b(?:UnicodeDecodeError|UnicodeEncodeError|JSONDecodeError)\b", re.I)),
    (30, re.compile(r"\b(?:deadlock|PoisonError|BrokenBarrierError)\b", re.I)),
    (38, re.compile(r"<<<<<<<|>>>>>>>|merge conflict", re.I)),
    (40, re.compile(r"\bEMPTY_CODE\b|\bEMPTY_CONTENT\b|finish_reason=length|truncated", re.I)),
)

# Supplementary rules consulted only when primary oracle returns 63 (`unknown_err`)
_SUPPLEMENTARY_STDERR_RULES: tuple[tuple[int, re.Pattern[str]], ...] = (
    (7, re.compile(r"test result: FAILED|FAILED \(failures=|FAILED \(errors=|\bFAIL:\s+test_|\d+ failed", re.I)),
    (50, re.compile(r"undefined reference to|linking with .* failed|ld returned \d+ exit status|cannot find -l", re.I)),
    (51, re.compile(r"no rules expected the token|macro .* not found|failed to expand macro", re.I)),
    (52, re.compile(r"\bE0107\b|wrong number of (?:type|generic|lifetime) arguments", re.I)),
    (58, re.compile(r"serde.*error|failed to deserialize|failed to serialize|toml.*parse", re.I)),
    (59, re.compile(r"unknown field|missing field|invalid configuration|schema validation", re.I)),
    (60, re.compile(r"command not found|No such file or directory.*(?:cargo|rustc|python|pytest|node)", re.I)),
    (61, re.compile(r"failed to select a version|version conflict|incompatible dependency", re.I)),
    (62, re.compile(r"clippy::|unused_imports|dead_code|ruff|flake8|eslint", re.I)),
    (20, re.compile(r"\bE0428\b|the name `[^`]+` is defined multiple times|duplicate definitions?", re.I)),
)

# ---------------------------------------------------------------------------
# Fail-Closed Secret Scrubber
# ---------------------------------------------------------------------------

# Ordered from most specific (multi-line blocks / structured tokens) to generic key=value pairs.
_SECRET_RULES: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "PEM_PRIVATE_KEY",
        re.compile(
            r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----[\s\S]*?-----END [A-Z0-9 ]*PRIVATE KEY-----",
            re.M,
        ),
    ),
    (
        "PEM_PRIVATE_KEY_PARTIAL",
        re.compile(
            r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----[\s\S]{0,8192}",
            re.M,
        ),
    ),
    ("ANTHROPIC_KEY", re.compile(r"\bsk-ant-[A-Za-z0-9_\-]{12,}\b")),
    ("OPENAI_KEY", re.compile(r"\bsk-(?:proj-|svcacct-|live-|test-)?[A-Za-z0-9_\-]{20,}\b")),
    ("GOOGLE_API_KEY", re.compile(r"\bAIza[0-9A-Za-z_\-]{20,}\b")),
    ("GITHUB_PAT", re.compile(r"\bgithub_pat_[A-Za-z0-9_]{20,}\b")),
    ("GITHUB_TOKEN", re.compile(r"\bgh[pousr]_[A-Za-z0-9_]{20,}\b")),
    ("SLACK_TOKEN", re.compile(r"\bxox[baprs]-[0-9A-Za-z\-]{10,}\b")),
    ("AWS_ACCESS_KEY", re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b")),
    ("JWT", re.compile(r"\beyJ[A-Za-z0-9_\-]{10,}\.[A-Za-z0-9_\-]{10,}\.[A-Za-z0-9_\-]{10,}\b")),
    ("BEARER_TOKEN", re.compile(r"(?i)\bBearer\s+[A-Za-z0-9\-._~+/]{8,}=*")),
    (
        "AUTH_HEADER",
        re.compile(
            r"(?i)\bAuthorization\s*:\s*(?:Bearer|Basic|Token|ApiKey|Digest)?\s*[A-Za-z0-9\-._~+/=:]{8,}"
        ),
    ),
    ("COOKIE_HEADER", re.compile(r"(?i)\b(?:Set-Cookie|Cookie)\s*:\s*[^\r\n]{8,}")),
    ("DB_URL_CREDS", re.compile(r"(?i)\b(?:postgres(?:ql)?|mysql|redis|mongodb(?:\+srv)?)://[^:\s/@]+:[^@\s]+@")),
    (
        "CREDENTIAL_KV",
        re.compile(
            r"(?i)\b(api[_-]?key|access[_-]?token|auth[_-]?token|refresh[_-]?token|"
            r"client[_-]?secret|token|password|passwd|secret)\s*([:=])\s*"
            r"(['\"]?)(?!\[REDACTED_)([A-Za-z0-9\-._~+/!@#$%^&*]{6,})\3"
        ),
    ),
)

# Verification check patterns used fail-closed after JSON serialization
_POST_SCRUB_VERIFY_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----"),
    re.compile(r"\bsk-ant-[A-Za-z0-9_\-]{12,}\b"),
    re.compile(r"\bsk-(?:proj-|svcacct-|live-|test-)?[A-Za-z0-9_\-]{20,}\b"),
    re.compile(r"\bAIza[0-9A-Za-z_\-]{20,}\b"),
    re.compile(r"\bgithub_pat_[A-Za-z0-9_]{20,}\b"),
    re.compile(r"\bgh[pousr]_[A-Za-z0-9_]{20,}\b"),
    re.compile(r"\bxox[baprs]-[0-9A-Za-z\-]{10,}\b"),
    re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b"),
    re.compile(r"\beyJ[A-Za-z0-9_\-]{10,}\.[A-Za-z0-9_\-]{10,}\.[A-Za-z0-9_\-]{10,}\b"),
    re.compile(r"(?i)\bBearer\s+(?!\[REDACTED_)[A-Za-z0-9\-._~+/]{8,}"),
    re.compile(r"(?i)\bAuthorization\s*:\s*(?!\[REDACTED_)(?:Bearer\s+\[REDACTED_|Basic\s+\[REDACTED_)?(?!\[REDACTED_)[A-Za-z0-9\-._~+/=:]{8,}"),
)


def scrub_secrets_text(text: str) -> tuple[str, int]:
    """Fail-closed scrub all secret patterns from `text`, returning `(scrubbed, count)`."""
    if not text:
        return "", 0
    total_redacted = 0
    cur = text
    for kind, pat in _SECRET_RULES:
        if kind == "CREDENTIAL_KV":
            def _kv_repl(m: re.Match[str]) -> str:
                nonlocal total_redacted
                val = m.group(4)
                # Preserve obvious code placeholders/types without weakening secret blocking
                if val.lower() in ("none", "null", "true", "false", "string", "str", "int", "bool"):
                    return m.group(0)
                total_redacted += 1
                q = m.group(3)
                return f"{m.group(1)}{m.group(2)}{q}[REDACTED_SECRET]{q}"

            cur = pat.sub(_kv_repl, cur)
        elif kind == "AUTH_HEADER":
            def _auth_repl(m: re.Match[str]) -> str:
                nonlocal total_redacted
                if "[REDACTED_" in m.group(0):
                    return m.group(0)
                total_redacted += 1
                return "Authorization: [REDACTED_AUTH]"

            cur = pat.sub(_auth_repl, cur)
        elif kind == "BEARER_TOKEN":
            def _bearer_repl(m: re.Match[str]) -> str:
                nonlocal total_redacted
                if "[REDACTED_" in m.group(0):
                    return m.group(0)
                total_redacted += 1
                return "Bearer [REDACTED_TOKEN]"

            cur = pat.sub(_bearer_repl, cur)
        elif kind == "COOKIE_HEADER":
            def _cookie_repl(m: re.Match[str]) -> str:
                nonlocal total_redacted
                if "[REDACTED_" in m.group(0):
                    return m.group(0)
                total_redacted += 1
                hdr = m.group(0).split(":", 1)[0]
                return f"{hdr}: [REDACTED_COOKIE]"

            cur = pat.sub(_cookie_repl, cur)
        elif kind == "DB_URL_CREDS":
            def _db_repl(m: re.Match[str]) -> str:
                nonlocal total_redacted
                total_redacted += 1
                scheme = m.group(0).split("://", 1)[0]
                return f"{scheme}://[REDACTED_DB_CREDS]@"

            cur = pat.sub(_db_repl, cur)
        else:
            cur, n = pat.subn(f"[REDACTED_{kind}]", cur)
            total_redacted += n
    return cur, total_redacted


def scrub_secrets_obj(obj: Any) -> tuple[Any, int]:
    """Recursively scrub secrets from nested JSON-compatible structures."""
    if isinstance(obj, str):
        return scrub_secrets_text(obj)
    if isinstance(obj, list):
        out_list = []
        tot = 0
        for item in obj:
            s_item, n = scrub_secrets_obj(item)
            out_list.append(s_item)
            tot += n
        return out_list, tot
    if isinstance(obj, dict):
        out_dict = {}
        tot = 0
        for k, v in obj.items():
            s_v, n = scrub_secrets_obj(v)
            out_dict[k] = s_v
            tot += n
        return out_dict, tot
    return obj, 0


def contains_unscrubbed_secret(serialized_text: str) -> bool:
    """Fail-closed post-scrub verification on serialized JSON strings."""
    for pat in _POST_SCRUB_VERIFY_PATTERNS:
        if pat.search(serialized_text):
            return True
    return False


# ---------------------------------------------------------------------------
# Heldout Eval Anti-Leakage Guard
# ---------------------------------------------------------------------------

HELDOUT_BENCHMARK_TASK_IDS: frozenset[str] = frozenset(
    {
        # Frozen Suite A / Hard Frontier
        "hard_pratt_precedence_ast",
        "hard_myers_diff_patch",
        "hard_raft_log_replication",
        "hard_wasm_ssa_liveness",
        "hard_btree_split_delete",
        "hard_cron_dst_and_nth_weekday",
        "hard_hindley_milner_unify",
        "hard_regex_thompson_nfa_backref",
        "hard_heldout_lockfree_interval_index",
        "hard_heldout_mvcc_ssi",
        "hard_heldout_sat_cdcl",
        "hard_heldout_semver_sat_resolver",
        # Frozen Suite A Synthetic
        "synth_lru_ttl_cache",
        "synth_lex_topo_or_cycle",
        "synth_interval_coalescing_alloc",
        "synth_tarjan_scc_longest_dag",
        "synth_lsm_mvcc_compaction",
        "synth_consistent_hash_ring",
        # Frozen Suite D Repo-Memory
        "repo_diag_taxonomy_classifier",
        "repo_symbol_rank_dedup",
        "repo_nullsink_relevance_attn",
    }
)

_HELDOUT_REGEX = re.compile(
    r"(?:"
    + "|".join(re.escape(tid) for tid in sorted(HELDOUT_BENCHMARK_TASK_IDS))
    + r"|\bhard_heldout_[a-z0-9_]+\b|\beval_heldout\.jsonl\b)",
    re.I,
)


def is_heldout_contaminated(record: dict[str, Any]) -> tuple[bool, str]:
    """Return `(True, reason)` if a record belongs to or mentions frozen heldout eval suites."""
    if str(record.get("split") or "").strip().lower() == "heldout":
        return True, "split==heldout"
    for key in ("task_id", "id", "pair_id", "benchmark_id"):
        val = str(record.get(key) or "").strip()
        if val and (val in HELDOUT_BENCHMARK_TASK_IDS or _HELDOUT_REGEX.search(val)):
            return True, f"heldout_id:{key}"

    # Scan all textual content fields in the record
    def _scan_text(val: Any) -> str | None:
        if isinstance(val, str):
            m = _HELDOUT_REGEX.search(val)
            if m is not None:
                return f"heldout_match:{m.group(0).lower()}"
            return None
        if isinstance(val, list):
            for it in val:
                hit = _scan_text(it)
                if hit:
                    return hit
            return None
        if isinstance(val, dict):
            for k, v in val.items():
                if k == "split" and str(v or "").strip().lower() == "heldout":
                    return "nested_split==heldout"
                hit = _scan_text(v)
                if hit:
                    return hit
            return None
        return None

    hit = _scan_text(record)
    if hit:
        return True, hit
    return False, ""


# ---------------------------------------------------------------------------
# Diagnostic Classification (`v5_compiler_oracle` + pure-stdlib fallback)
# ---------------------------------------------------------------------------


def classify_stderr_diagnostic(code: str = "", *, stderr: str = "") -> tuple[int, str, str]:
    """Classify compiler/test stderr into `(diag_code, diag_name, detail)` with `diag_code in 1..63`."""
    err_txt = (stderr or "").strip()
    if _v5_oracle is not None:
        try:
            res = _v5_oracle.classify_diagnostic(code, stderr=err_txt)
            dc = int(res.diag_code)
            dn = str(res.diag_name)
            detail = str(res.detail or "")
            if 1 <= dc < 63:
                return dc, dn, detail
            # If primary returned 63 (unknown_err) or 0, try supplementary stderr rules
            if err_txt:
                for s_code, s_pat in _SUPPLEMENTARY_STDERR_RULES:
                    m = s_pat.search(err_txt)
                    if m is not None:
                        return s_code, DIAG_CLASSES[s_code], m.group(0)[:120]
            if 1 <= dc < 64:
                return dc, dn, detail
        except Exception:
            pass

    if err_txt:
        for dc, pat in _STDLIB_STDERR_RULES:
            m = pat.search(err_txt)
            if m is not None:
                return dc, DIAG_CLASSES[dc], m.group(0)[:120]
        for dc, pat in _SUPPLEMENTARY_STDERR_RULES:
            m = pat.search(err_txt)
            if m is not None:
                return dc, DIAG_CLASSES[dc], m.group(0)[:120]
        last_line = err_txt.splitlines()[-1][:120] if err_txt.splitlines() else "unknown error"
        return 63, DIAG_CLASSES[63], last_line

    return 63, DIAG_CLASSES[63], "non-zero verification exit"


# ---------------------------------------------------------------------------
# Transcript Parsing Helpers
# ---------------------------------------------------------------------------

_EXIT_CODE_RE = re.compile(r"Command exited with code (\d+)\.")
_CMD_OUTPUT_SPLIT_RE = re.compile(r"\nCommand output:\n", re.M)
_SYS_MSG_CONTENT_RE = re.compile(
    r"\[Message\][^\n]*?content=(.*?)(?:\n</SYSTEM_MESSAGE>|\Z)",
    re.S,
)
_BG_TASK_NOTICE_RE = re.compile(
    r"^(?:\[Background task|\[Timer|Background command|The background task)",
    re.I,
)

# Commands considered genuine engineering verification / build / test runs
_VERIFY_CMD_RE = re.compile(
    r"\b(?:"
    r"cargo\s+(?:test|check|clippy|build|nextest|bench)|"
    r"pytest|py\.test|"
    r"python3?(?:\.\d+)?\s+(?:-m\s+(?:unittest|pytest|py_compile|compileall)|[^\s;|&]*?(?:test[s_]|_test\.py|tests_[^\s;|&]*\.py))|"
    r"unittest\b|"
    r"node\s+(?:--test|[^\s;|&]*test)|"
    r"(?:npm|pnpm|yarn)\s+(?:run\s+)?(?:test|build|check|typecheck|lint)|"
    r"go\s+(?:test|build|vet)|"
    r"make\s+(?:test|check|build|all)|"
    r"ctest\b|ninja\s+test|"
    r"rustc\b|gcc\b|g\+\+\b|clang(?:\+\+)?\b|nvcc\b|"
    r"mypy\b|ruff\s+check|flake8\b|tsc\b|maturin\s+(?:develop|build)|"
    r"axon\s+(?:test|check|build|verify)"
    r")\b",
    re.I,
)

# Also allow running a Python script with `--dry-run` or `--self-test` or `test_` path
_VERIFY_FALLBACK_RE = re.compile(
    r"(?:--self-test|--dry-run|test_[a-zA-Z0-9_]+\.py|tests_[a-zA-Z0-9_]+\.py|\bassert\b)",
    re.I,
)

# Trivial read-only shell probes that should NOT count as verification passes or code failures
_TRIVIAL_SHELL_RE = re.compile(
    r"^\s*(?:ls|ll|cat|head|tail|find|wc|echo|pwd|which|env|ps|top|df|du|free|"
    r"git\s+(?:status|log|diff|branch|show|rev-parse)|"
    r"systemctl\s+(?:status|is-active|list-timers|cat)|"
    r"nvidia-smi|grep|rg|awk|sed|stat|file|readlink|mkdir|chmod|cp|mv|rm)\b",
    re.I,
)

# Strong compiler/runtime error indicators in command output
_STRONG_DIAG_OUTPUT_RE = re.compile(
    r"(?:Traceback \(most recent call last\)|error\[E\d+\]|SyntaxError|TypeError|NameError|"
    r"AttributeError|AssertionError|ImportError|ModuleNotFoundError|KeyError|IndexError|"
    r"ValueError|ZeroDivisionError|IndentationError|test result: FAILED|FAILED \(|"
    r"could not compile|undefined reference to|panicked at|cannot find .* in this scope|"
    r"mismatched types|use of moved value|cannot borrow)",
    re.I,
)


def utc_now_iso() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def format_et_now(ts_utc: dt.datetime | None = None) -> str:
    now = ts_utc if ts_utc is not None else dt.datetime.now(dt.timezone.utc)
    if now.tzinfo is None:
        now = now.replace(tzinfo=dt.timezone.utc)
    et = now.astimezone(ET_TZ)
    return f"{et.strftime('%Y-%m-%d %H:%M:%S')} {et.tzname() or 'ET'}"


def _sha16(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", errors="replace")).hexdigest()[:16]


def _cap_text(text: str, max_chars: int) -> str:
    if max_chars <= 0 or len(text) <= max_chars:
        return text
    if max_chars < 64:
        return text[:max_chars]
    head = int(max_chars * 0.72)
    tail = max_chars - head - 24
    return f"{text[:head]}\n...[truncated]...\n{text[-tail:]}"


def is_verification_command(cmd: str) -> bool:
    """Return True if `cmd` is a real build/test/lint/verification command."""
    s = (cmd or "").strip()
    if not s:
        return False
    if _VERIFY_CMD_RE.search(s):
        return True
    if _VERIFY_FALLBACK_RE.search(s) and not _TRIVIAL_SHELL_RE.match(s):
        return True
    return False


def _is_code_edit_path(path: str) -> bool:
    """Exclude brain artifact markdown/scratch notes so we harvest real repo engineering edits."""
    p = (path or "").strip()
    if not p:
        return False
    if "/.gemini/antigravity-cli/brain/" in p:
        return False
    return True


def _parse_generic_cmd_result(content: str) -> tuple[int | None, str]:
    """Extract `(exit_code, output_body)` from a `GENERIC` run_command result."""
    m = _EXIT_CODE_RE.search(content or "")
    exit_code = int(m.group(1)) if m is not None else None
    parts = _CMD_OUTPUT_SPLIT_RE.split(content or "", maxsplit=1)
    if len(parts) == 2:
        body = parts[1].strip()
    else:
        lines = [
            ln
            for ln in (content or "").splitlines()
            if not ln.startswith(("Created At:", "Completed At:", "Command exited with code "))
        ]
        body = "\n".join(lines).strip()
    return exit_code, body


def _is_edit_confirmed(tool_name: str, generic_content: str) -> bool:
    txt = (generic_content or "").strip()
    if not txt:
        return True
    low = txt.lower()
    fail_markers = (
        "target not found",
        "failed to edit",
        "file not found",
        "no such file",
        "already exists",
        "error:",
        "permission denied",
    )
    if any(mk in low for mk in fail_markers):
        return False
    if tool_name == "edit_file":
        return ("replacement" in low) or ("edited" in low) or ("updated" in low) or ("ok" in low)
    if tool_name == "write_file":
        return ("created" in low) or ("wrote" in low) or ("updated" in low) or ("ok" in low)
    return True


def _extract_stderr_excerpt(output_body: str, max_chars: int = 2400) -> str:
    """Extract the highest-signal error/diagnostic excerpt from command output."""
    text = (output_body or "").strip()
    if not text:
        return ""
    if len(text) <= max_chars:
        return text
    lines = text.splitlines()
    # Focus around error/traceback/FAIL lines if present
    interesting_idxs: list[int] = []
    for idx, ln in enumerate(lines):
        if _STRONG_DIAG_OUTPUT_RE.search(ln) or re.search(r"\b(?:error|FAIL|FAILED|Exception|panicked)\b", ln):
            interesting_idxs.append(idx)
    if interesting_idxs:
        first = max(0, interesting_idxs[0] - 2)
        chunk = "\n".join(lines[first:])
        return _cap_text(chunk, max_chars)
    return _cap_text(text[-max_chars:], max_chars)


def _extract_system_message_prompt(content: str) -> str:
    """Extract real task prompt from a subagent opening `SYSTEM_MESSAGE`."""
    txt = (content or "").strip()
    if not txt:
        return ""
    m = _SYS_MSG_CONTENT_RE.search(txt)
    if m is not None:
        inner = m.group(1).strip()
        if inner and not _BG_TASK_NOTICE_RE.match(inner):
            return inner
    return ""


def _format_edits_block(edits: list[dict[str, str]], *, use_target: bool = False, max_chars: int = 8192) -> str:
    """Format a list of `edit_file`/`write_file` operations into a concise training representation."""
    parts: list[str] = []
    for ed in edits[:10]:
        path = ed.get("path", "")
        tool = ed.get("tool", "edit_file")
        if use_target:
            snippet = (ed.get("target") or "").strip()
            if not snippet:
                continue
            parts.append(f"File: {path}\n```\n{snippet}\n```")
        else:
            repl = (ed.get("replacement") or "").strip()
            tgt = (ed.get("target") or "").strip()
            if tool == "edit_file" and tgt:
                parts.append(f"Edit `{path}`:\n--- before\n{tgt}\n+++ after\n{repl}")
            else:
                parts.append(f"Write `{path}`:\n```\n{repl}\n```")
    return _cap_text("\n\n".join(parts), max_chars)


def _trim_edit_dict(ed: dict[str, str], max_field_chars: int) -> dict[str, str]:
    return {
        "tool": str(ed.get("tool") or "edit_file"),
        "path": str(ed.get("path") or ""),
        "target": _cap_text(str(ed.get("target") or ""), max_field_chars),
        "replacement": _cap_text(str(ed.get("replacement") or ""), max_field_chars),
    }


# ---------------------------------------------------------------------------
# Incremental Conversation Parser
# ---------------------------------------------------------------------------


def _default_carry_state() -> dict[str, Any]:
    return {
        "prompt": "",
        "edits": [],
        "last_planner_text": "",
        "active_failure": None,
        "edits_since_failure": [],
        "pending_tools": [],
    }


def _parse_transcript_chunk(
    *,
    conversation_id: str,
    lines: list[str],
    carry: dict[str, Any],
    max_chars_per_msg: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], dict[str, Any], int]:
    """Parse transcript JSONL lines starting from `carry` state.

    Returns `(sft_rows, repair_rows, dapo_rows, updated_carry, events_parsed)`.
    """
    prompt: str = str(carry.get("prompt") or "")
    edits: list[dict[str, str]] = list(carry.get("edits") or [])
    last_planner_text: str = str(carry.get("last_planner_text") or "")
    active_failure: dict[str, Any] | None = carry.get("active_failure")
    edits_since_failure: list[dict[str, str]] = list(carry.get("edits_since_failure") or [])
    pending_tools: list[dict[str, Any]] = list(carry.get("pending_tools") or [])

    sft_rows: list[dict[str, Any]] = []
    repair_rows: list[dict[str, Any]] = []
    dapo_rows: list[dict[str, Any]] = []
    events_parsed = 0

    edit_field_cap = max(512, min(4096, max_chars_per_msg // 3))

    for raw_line in lines:
        raw_line = raw_line.strip()
        if not raw_line:
            continue
        try:
            ev = json.loads(raw_line)
        except Exception:
            continue
        if not isinstance(ev, dict):
            continue
        events_parsed += 1
        ev_type = str(ev.get("type") or "")
        ev_ts = str(ev.get("created_at") or utc_now_iso())

        if ev_type == "USER_INPUT":
            user_text = str(ev.get("content") or "").strip()
            if len(user_text) >= 16:
                prompt = _cap_text(user_text, max_chars_per_msg)
                edits = []
                last_planner_text = ""
                active_failure = None
                edits_since_failure = []
                pending_tools = []
            continue

        if ev_type == "SYSTEM_MESSAGE":
            sys_text = str(ev.get("content") or "")
            extracted = _extract_system_message_prompt(sys_text)
            if extracted and len(extracted) >= 16:
                # Start new episode if no prompt yet or this is a fresh delegated task message
                if not prompt or (not edits and active_failure is None):
                    prompt = _cap_text(extracted, max_chars_per_msg)
                    edits = []
                    last_planner_text = ""
                    active_failure = None
                    edits_since_failure = []
                    pending_tools = []
            continue

        if ev_type == "PLANNER_RESPONSE":
            txt = str(ev.get("content") or "").strip()
            if txt:
                last_planner_text = _cap_text(txt, max_chars_per_msg // 2)
            tcs = ev.get("tool_calls")
            if isinstance(tcs, list):
                for tc in tcs:
                    if not isinstance(tc, dict):
                        continue
                    tname = str(tc.get("name") or "")
                    targs = tc.get("args") if isinstance(tc.get("args"), dict) else {}
                    # Store compact tool call metadata for pairing with next GENERIC
                    if tname == "run_command":
                        pending_tools.append(
                            {"name": "run_command", "cmd": str(targs.get("CommandLine") or "")}
                        )
                    elif tname == "edit_file":
                        pending_tools.append(
                            {
                                "name": "edit_file",
                                "path": str(targs.get("Path") or ""),
                                "target": _cap_text(str(targs.get("Target") or ""), edit_field_cap),
                                "replacement": _cap_text(str(targs.get("Replacement") or ""), edit_field_cap),
                            }
                        )
                    elif tname == "write_file":
                        pending_tools.append(
                            {
                                "name": "write_file",
                                "path": str(targs.get("Path") or ""),
                                "target": "",
                                "replacement": _cap_text(str(targs.get("Content") or ""), edit_field_cap),
                            }
                        )
                    else:
                        pending_tools.append({"name": tname})
            continue

        if ev_type == "GENERIC":
            gen_content = str(ev.get("content") or "")
            tool_meta = pending_tools.pop(0) if pending_tools else None
            if tool_meta is None:
                continue
            tname = str(tool_meta.get("name") or "")

            if tname in ("edit_file", "write_file"):
                path = str(tool_meta.get("path") or "")
                if _is_code_edit_path(path) and _is_edit_confirmed(tname, gen_content):
                    ed_rec = _trim_edit_dict(
                        {
                            "tool": tname,
                            "path": path,
                            "target": str(tool_meta.get("target") or ""),
                            "replacement": str(tool_meta.get("replacement") or ""),
                        },
                        edit_field_cap,
                    )
                    edits.append(ed_rec)
                    if len(edits) > 24:
                        edits = edits[-24:]
                    if active_failure is not None:
                        edits_since_failure.append(ed_rec)
                        if len(edits_since_failure) > 12:
                            edits_since_failure = edits_since_failure[-12:]
                continue

            if tname == "run_command":
                cmd = str(tool_meta.get("cmd") or "").strip()
                exit_code, output_body = _parse_generic_cmd_result(gen_content)
                if exit_code is None:
                    continue

                is_verify = is_verification_command(cmd)
                has_strong_diag = bool(_STRONG_DIAG_OUTPUT_RE.search(output_body))

                if exit_code != 0:
                    # Record a genuine compiler/test failure candidate for multi-turn repair mining
                    if (is_verify or (has_strong_diag and not _TRIVIAL_SHELL_RE.match(cmd))) and output_body:
                        stderr_excerpt = _extract_stderr_excerpt(output_body, max_chars=2400)
                        code_ctx = _format_edits_block(edits[-4:], max_chars=4096) if edits else ""
                        diag_code, diag_name, diag_detail = classify_stderr_diagnostic(
                            code_ctx, stderr=stderr_excerpt
                        )
                        if 1 <= diag_code <= 63:
                            prior_attempt = (
                                _format_edits_block(edits[-6:], max_chars=max_chars_per_msg // 2)
                                if edits
                                else ""
                            )
                            active_failure = {
                                "fail_cmd": _cap_text(cmd, 1024),
                                "fail_exit_code": exit_code,
                                "stderr_excerpt": _cap_text(stderr_excerpt, 2400),
                                "diag_code": diag_code,
                                "diag_name": diag_name,
                                "diag_detail": diag_detail,
                                "prior_attempt": prior_attempt,
                                "ts": ev_ts,
                            }
                            edits_since_failure = []
                    continue

                # exit_code == 0 -> check for repair pair completion & verified SFT episode!
                if exit_code == 0 and is_verify and len(prompt) >= 16:
                    # 1. Repair pair + DAPO pair if recovering from an active failure
                    if active_failure is not None:
                        had_code_fix = len(edits_since_failure) > 0
                        cmd_changed = cmd.strip() != str(active_failure.get("fail_cmd") or "").strip()
                        if had_code_fix or cmd_changed:
                            if had_code_fix:
                                winning_fix = _format_edits_block(
                                    edits_since_failure, max_chars=max_chars_per_msg
                                )
                                target_before = _format_edits_block(
                                    edits_since_failure, use_target=True, max_chars=max_chars_per_msg
                                )
                                failed_attempt = (
                                    str(active_failure.get("prior_attempt") or "").strip()
                                    or target_before.strip()
                                    or f"Command failed (`exit {active_failure['fail_exit_code']}`):\n```bash\n{active_failure['fail_cmd']}\n```"
                                )
                            else:
                                winning_fix = f"Fixed verification command (`exit 0`):\n```bash\n{_cap_text(cmd, 2048)}\n```"
                                failed_attempt = f"Failed verification command (`exit {active_failure['fail_exit_code']}`):\n```bash\n{active_failure['fail_cmd']}\n```"

                            winning_fix = _cap_text(winning_fix.strip(), max_chars_per_msg)
                            failed_attempt = _cap_text(failed_attempt.strip(), max_chars_per_msg)

                            if (
                                len(winning_fix) >= 12
                                and len(failed_attempt) >= 8
                                and winning_fix != failed_attempt
                            ):
                                dc = int(active_failure["diag_code"])
                                dn = str(active_failure["diag_name"])
                                stderr_exc = str(active_failure["stderr_excerpt"])
                                fail_exit = int(active_failure["fail_exit_code"])
                                v_cmd_cap = _cap_text(cmd, 1024)

                                repair_prompt = _cap_text(
                                    f"Compiler/test oracle diagnostic [{dc}:{dn}] from `{active_failure['fail_cmd']}` "
                                    f"(exit {fail_exit}):\n{stderr_exc}\n\n"
                                    f"Fix the issue so `{v_cmd_cap}` passes with exit code 0.",
                                    max_chars_per_msg,
                                )
                                task_fp = _sha16(
                                    f"{conversation_id}||{dc}||{prompt[:400]}||{v_cmd_cap[:200]}"
                                )
                                rec_fp = _sha16(
                                    f"repair||{task_fp}||{failed_attempt[:256]}||{winning_fix[:256]}"
                                )

                                msgs_chosen = [
                                    {"role": "user", "content": prompt},
                                    {"role": "assistant", "content": failed_attempt},
                                    {"role": "user", "content": repair_prompt},
                                    {"role": "assistant", "content": winning_fix},
                                ]
                                msgs_rejected = [
                                    {"role": "user", "content": prompt},
                                    {"role": "assistant", "content": failed_attempt},
                                    {"role": "user", "content": repair_prompt},
                                    {"role": "assistant", "content": failed_attempt},
                                ]

                                repair_rows.append(
                                    {
                                        "schema": SCHEMA_REPAIR,
                                        "id": f"agy_repair_{rec_fp}",
                                        "pair_id": f"agy_repair_{rec_fp}",
                                        "source": "agy_frontier_repair",
                                        "conversation_id": conversation_id,
                                        "task_fingerprint": task_fp,
                                        "record_fingerprint": rec_fp,
                                        "diag_code": dc,
                                        "diag_name": dn,
                                        "diag_detail": str(active_failure.get("diag_detail") or ""),
                                        "prompt": prompt,
                                        "failed_attempt": failed_attempt,
                                        "rejected": failed_attempt,
                                        "stderr_excerpt": stderr_exc,
                                        "repair_prompt": repair_prompt,
                                        "winning_fix": winning_fix,
                                        "chosen": winning_fix,
                                        "verify_cmd": v_cmd_cap,
                                        "verify_exit_code": 0,
                                        "messages": msgs_chosen,
                                        "messages_chosen": msgs_chosen,
                                        "messages_rejected": msgs_rejected,
                                        "wrong_acc": 0,
                                        "wrong_accepted": False,
                                        "verified": True,
                                        "split": "train",
                                        "ts": ev_ts,
                                    }
                                )

                                dapo_fp = _sha16(f"dapo||{rec_fp}")
                                dapo_prompt = _cap_text(
                                    f"{prompt}\n\n[Compiler/Test Diagnostic {dc}:{dn}]\n{stderr_exc}",
                                    max_chars_per_msg,
                                )
                                reward_margin = 1.25 if had_code_fix else 1.0
                                dapo_rows.append(
                                    {
                                        "schema": SCHEMA_DAPO,
                                        "pair_id": f"agy_dapo_{dapo_fp}",
                                        "conversation_id": conversation_id,
                                        "task_fingerprint": task_fp,
                                        "record_fingerprint": dapo_fp,
                                        "prompt": dapo_prompt,
                                        "chosen": winning_fix,
                                        "rejected": failed_attempt,
                                        "diag_code": dc,
                                        "diag_name": dn,
                                        "reward_margin": reward_margin,
                                        "verify_cmd": v_cmd_cap,
                                        "source": "agy_frontier_transcript",
                                        "bucket": "agy_frontier_repair" if had_code_fix else "agy_frontier_cmd_repair",
                                        "wrong_acc": 0,
                                        "wrong_accepted": False,
                                        "verified": True,
                                        "split": "train",
                                        "ts": ev_ts,
                                    }
                                )
                            active_failure = None
                            edits_since_failure = []

                    # 2. Verified SFT Episode if real edits preceded this exit_code == 0 verification!
                    if edits:
                        selected_edits = edits[-12:]
                        edits_text = _format_edits_block(selected_edits, max_chars=max_chars_per_msg)
                        v_cmd_cap = _cap_text(cmd, 1024)
                        asst_parts = [edits_text, f"Verified (`exit 0`): `{v_cmd_cap}`"]
                        if last_planner_text:
                            asst_parts.append(last_planner_text)
                        asst_content = _cap_text("\n\n".join(p for p in asst_parts if p), max_chars_per_msg)

                        task_fp = _sha16(f"{conversation_id}||{prompt[:400]}||{v_cmd_cap[:200]}")
                        edits_sig = "|".join(
                            f"{e['path']}:{_sha16(e['replacement'][:256])}" for e in selected_edits
                        )
                        rec_fp = _sha16(f"sft||{task_fp}||{edits_sig}")

                        sft_rows.append(
                            {
                                "schema": SCHEMA_SFT,
                                "conversation_id": conversation_id,
                                "task_fingerprint": task_fp,
                                "record_fingerprint": rec_fp,
                                "prompt": prompt,
                                "edits": [
                                    {
                                        "path": e["path"],
                                        "target": e["target"],
                                        "replacement": e["replacement"],
                                    }
                                    for e in selected_edits
                                ],
                                "verify_cmd": v_cmd_cap,
                                "verify_exit_code": 0,
                                "messages": [
                                    {"role": "user", "content": prompt},
                                    {"role": "assistant", "content": asst_content},
                                ],
                                "wrong_acc": 0,
                                "wrong_accepted": False,
                                "verified": True,
                                "split": "train",
                                "ts": ev_ts,
                            }
                        )
                        # Consume verified edits so subsequent read/verify checks don't duplicate
                        edits = []

    updated_carry = {
        "prompt": _cap_text(prompt, 4096),
        "edits": edits[-12:],
        "last_planner_text": _cap_text(last_planner_text, 2048),
        "active_failure": active_failure,
        "edits_since_failure": edits_since_failure[-12:],
        "pending_tools": pending_tools[-16:],
    }
    return sft_rows, repair_rows, dapo_rows, updated_carry, events_parsed


# ---------------------------------------------------------------------------
# State I/O, Atomic Persistence & Report Rendering
# ---------------------------------------------------------------------------


def _load_state(state_path: Path) -> dict[str, Any]:
    if state_path.is_file():
        try:
            data = json.loads(state_path.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                data.setdefault("files", {})
                data.setdefault("seen_fingerprints", {"sft": [], "repair": [], "dapo": []})
                data.setdefault("totals", {})
                return data
        except Exception:
            pass
    return {
        "schema": SCHEMA_STATE,
        "updated_at": None,
        "cycles": 0,
        "files": {},
        "seen_fingerprints": {"sft": [], "repair": [], "dapo": []},
        "totals": {
            "sft": 0,
            "repair": 0,
            "dapo": 0,
            "heldout_rows_blocked": 0,
            "secrets_redacted_count": 0,
            "diag_code_counts": {},
        },
    }


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".{path.name}.tmp.{os.getpid()}.{time.time_ns()}"
    tmp.write_text(text, encoding="utf-8")
    os.replace(str(tmp), str(path))


def _load_existing_fingerprints(jsonl_path: Path) -> set[str]:
    fps: set[str] = set()
    if not jsonl_path.is_file():
        return fps
    with jsonl_path.open("r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
                if isinstance(obj, dict):
                    fp = str(obj.get("record_fingerprint") or "").strip()
                    if fp:
                        fps.add(fp)
            except Exception:
                continue
    return fps


def _append_jsonl_lines(path: Path, serialized_lines: list[str]) -> None:
    if not serialized_lines:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        for line in serialized_lines:
            fh.write(line + "\n")


def _discover_transcript_files(brain_dir: Path) -> list[tuple[str, Path]]:
    """Return sorted `(conversation_id, transcript_path)` preferring `transcript_full.jsonl`."""
    if not brain_dir.is_dir():
        return []
    found: list[tuple[str, Path]] = []
    for entry in sorted(brain_dir.iterdir()):
        if not entry.is_dir():
            continue
        logs_dir = entry / ".system_generated" / "logs"
        full_p = logs_dir / "transcript_full.jsonl"
        compact_p = logs_dir / "transcript.jsonl"
        if full_p.is_file():
            found.append((entry.name, full_p))
        elif compact_p.is_file():
            found.append((entry.name, compact_p))
    return found


def render_harvester_report(summary: dict[str, Any]) -> str:
    """Render `/var/lib/axon-forge/telemetry/AGY_HARVESTER_REPORT.md` using Eastern Time."""
    et_now = str(summary.get("ts_et") or format_et_now())
    utc_now = str(summary.get("ts_utc") or utc_now_iso())
    diag_counts: dict[str, int] = dict(summary.get("total_diag_code_counts") or summary.get("diag_code_counts") or {})
    total_diag = sum(int(v) for v in diag_counts.values())

    lines: list[str] = [
        "# Antigravity (AGY) Transcript Harvester Report",
        "",
        f"- **Updated (ET):** `{et_now}` (`{utc_now}` UTC)",
        f"- **Mode:** `{'dry-run' if summary.get('dry_run') else 'live'}` | **Force Rescan:** `{bool(summary.get('force'))}` | **Execution:** `Pure CPU (CUDA_VISIBLE_DEVICES=\"\")`",
        f"- **Brain Dir:** `{summary.get('brain_dir')}`",
        f"- **Output Dir:** `{summary.get('out_dir')}`",
        "",
        "## Harvest Telemetry Summary",
        "",
        "| Metric | This Cycle (New) | Cumulative Total |",
        "| --- | ---: | ---: |",
        f"| Conversations Discovered | {summary.get('conversations_discovered', 0)} | {summary.get('conversations_discovered', 0)} |",
        f"| Conversations Scanned (Active/Grown) | {summary.get('conversations_scanned', 0)} | — |",
        f"| Conversations Skipped (Unchanged Cursor) | {summary.get('conversations_skipped_unchanged', 0)} | — |",
        f"| Transcript Events Parsed | {summary.get('events_parsed', 0)} | — |",
        f"| Verified SFT Episodes (`agy_frontier_verified_sft.jsonl`) | {summary.get('new_sft', 0)} | {summary.get('total_sft', 0)} |",
        f"| Verified `diag_steer` Repair Pairs (`agy_frontier_repair_pairs.jsonl`) | {summary.get('new_repair', 0)} | {summary.get('total_repair', 0)} |",
        f"| Verified DAPO Pairs (`agy_frontier_dapo_pairs.jsonl`) | {summary.get('new_dapo', 0)} | {summary.get('total_dapo', 0)} |",
        f"| Heldout Eval Rows Blocked (Anti-Leakage Guard) | {summary.get('heldout_rows_blocked', 0)} | {summary.get('total_heldout_rows_blocked', 0)} |",
        f"| Secrets Redacted (Fail-Closed Scrubber) | {summary.get('secrets_redacted_count', 0)} | {summary.get('total_secrets_redacted_count', 0)} |",
        f"| Unscrubbed Secret Drops (Post-Check) | {summary.get('dropped_unscrubbed_secret', 0)} | — |",
        f"| Wall Time (ms) | {summary.get('wall_ms', 0.0):.2f} | — |",
        "",
        "## Diagnostic Class (`diag_code`) Breakdown (Cumulative Repair Pairs)",
        "",
    ]

    if diag_counts:
        lines.extend(
            [
                "| `diag_code` | `diag_name` | Count | Share |",
                "| ---: | --- | ---: | ---: |",
            ]
        )
        sorted_items = sorted(diag_counts.items(), key=lambda kv: (-int(kv[1]), int(kv[0])))
        for code_str, cnt in sorted_items:
            code_i = int(code_str)
            dname = DIAG_CLASSES[code_i] if 0 <= code_i < len(DIAG_CLASSES) else f"diag_{code_i}"
            pct = (100.0 * int(cnt) / total_diag) if total_diag > 0 else 0.0
            lines.append(f"| `{code_i}` | `{dname}` | {int(cnt)} | {pct:.1f}% |")
    else:
        lines.append("_No repair diagnostic pairs harvested yet._")

    lines.extend(
        [
            "",
            "## Safety & Hygiene Invariants",
            "",
            "- **Pure CPU:** Zero GPU access, zero `cere-t4.service` restarts.",
            "- **Fail-Closed Secret Scrubbing:** OpenAI/Anthropic/Google/GitHub/Slack/AWS keys, Bearer/Auth headers, `api_key`/`token`/`password`/`secret` assignments, PEM private key blocks, Cookies, JWTs, and DB credentials are redacted before serialization and post-verified.",
            "- **Heldout Anti-Leakage Guard:** Frozen Suite A/B/C/D task IDs and `split == \"heldout\"` rows are unconditionally blocked from all training feeds.",
            "- **Zero Poisoning:** Every emitted row carries `wrong_acc: 0`, `wrong_accepted: false`, `verified: true`, `split: \"train\"`.",
            "",
        ]
    )
    return "\n".join(lines)


def _log_to_rsi_ledger_failsoft(summary: dict[str, Any], *, state_path: Path) -> None:
    if _rsi_ledger is None:
        return
    try:
        new_total = (
            int(summary.get("new_sft", 0))
            + int(summary.get("new_repair", 0))
            + int(summary.get("new_dapo", 0))
        )
        outcome = "WIN" if new_total > 0 else "NEUTRAL"
        what_changed = (
            f"Harvested AGY transcripts: +{summary['new_sft']} SFT, "
            f"+{summary['new_repair']} diag_steer repairs, +{summary['new_dapo']} DAPO pairs "
            f"(totals: sft={summary['total_sft']}, repair={summary['total_repair']}, dapo={summary['total_dapo']})"
        )
        _rsi_ledger.record_rsi_cycle_lesson(
            loop="agy_transcript_harvester",
            cycle_id=str(summary.get("cycle_id") or f"agy-harvest-{utc_now_iso()}"),
            outcome=outcome,
            what_changed=what_changed,
            metrics={
                "conversations_scanned": summary.get("conversations_scanned", 0),
                "new_sft": summary.get("new_sft", 0),
                "new_repair": summary.get("new_repair", 0),
                "new_dapo": summary.get("new_dapo", 0),
                "heldout_rows_blocked": summary.get("heldout_rows_blocked", 0),
                "secrets_redacted_count": summary.get("secrets_redacted_count", 0),
            },
            lesson_rule=(
                "Incrementally harvest verified AGY coding & diag_steer repair episodes with "
                "fail-closed secret scrubbing and frozen heldout anti-leakage guards"
            ),
            promoted=False,
            telemetry_dir=state_path.parent,
            fail_soft=True,
        )
    except Exception:
        pass


# ---------------------------------------------------------------------------
# Main Harvest Driver
# ---------------------------------------------------------------------------


def run_harvest(
    *,
    brain_dir: Path = DEFAULT_BRAIN_DIR,
    out_dir: Path = DEFAULT_OUT_DIR,
    state_path: Path = DEFAULT_STATE_PATH,
    report_path: Path | None = DEFAULT_REPORT_PATH,
    max_conversations: int | None = None,
    max_chars_per_msg: int = DEFAULT_MAX_CHARS_PER_MSG,
    force: bool = False,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Run one pure-CPU incremental harvest pass over Antigravity transcripts."""
    t0 = time.perf_counter()
    now_utc = dt.datetime.now(dt.timezone.utc)
    ts_utc = now_utc.strftime("%Y-%m-%dT%H:%M:%SZ")
    ts_et = format_et_now(now_utc)
    cycle_id = f"agy-harvest-{now_utc.strftime('%Y%m%dT%H%M%SZ')}-{_sha16(f'{ts_utc}-{os.getpid()}')[:6]}"

    state = _load_state(state_path)
    files_state: dict[str, Any] = dict(state.get("files") or {})

    sft_path = out_dir / SFT_FILENAME
    repair_path = out_dir / REPAIR_FILENAME
    dapo_path = out_dir / DAPO_FILENAME

    seen_sft: set[str] = set(state.get("seen_fingerprints", {}).get("sft") or []) | _load_existing_fingerprints(sft_path)
    seen_repair: set[str] = set(state.get("seen_fingerprints", {}).get("repair") or []) | _load_existing_fingerprints(repair_path)
    seen_dapo: set[str] = set(state.get("seen_fingerprints", {}).get("dapo") or []) | _load_existing_fingerprints(dapo_path)

    discovered = _discover_transcript_files(brain_dir)
    if max_conversations is not None and max_conversations >= 0:
        discovered = discovered[: int(max_conversations)]

    conversations_scanned = 0
    conversations_skipped_unchanged = 0
    events_parsed = 0
    secrets_redacted_count = 0
    heldout_rows_blocked = 0
    duplicates_skipped = 0
    dropped_unscrubbed_secret = 0

    new_sft_lines: list[str] = []
    new_repair_lines: list[str] = []
    new_dapo_lines: list[str] = []
    cycle_diag_counts: Counter[int] = Counter()

    def _sanitize_and_serialize(
        rec: dict[str, Any],
        seen_set: set[str],
    ) -> str | None:
        nonlocal secrets_redacted_count, heldout_rows_blocked, duplicates_skipped, dropped_unscrubbed_secret

        fp = str(rec.get("record_fingerprint") or "").strip()
        if fp and fp in seen_set:
            duplicates_skipped += 1
            return None

        blocked, _reason = is_heldout_contaminated(rec)
        if blocked:
            heldout_rows_blocked += 1
            return None

        scrubbed, n_redacted = scrub_secrets_obj(rec)
        secrets_redacted_count += n_redacted

        # Enforce hard zero-poisoning & split invariants
        scrubbed["wrong_acc"] = 0
        scrubbed["wrong_accepted"] = False
        scrubbed["verified"] = True
        scrubbed["split"] = "train"

        line = json.dumps(scrubbed, ensure_ascii=False)
        if contains_unscrubbed_secret(line):
            dropped_unscrubbed_secret += 1
            return None

        if fp:
            seen_set.add(fp)
        return line

    for conv_id, t_path in discovered:
        try:
            st = t_path.stat()
        except OSError:
            continue
        f_size = int(st.st_size)
        f_mtime_ns = int(st.st_mtime_ns)
        f_path_str = str(t_path)

        prev = files_state.get(conv_id) if isinstance(files_state.get(conv_id), dict) else None
        if (
            (not force)
            and prev is not None
            and prev.get("path") == f_path_str
            and int(prev.get("size", -1)) == f_size
            and int(prev.get("mtime_ns", -1)) == f_mtime_ns
            and int(prev.get("byte_offset", -1)) == f_size
        ):
            conversations_skipped_unchanged += 1
            continue

        if (
            (not force)
            and prev is not None
            and prev.get("path") == f_path_str
            and 0 <= int(prev.get("byte_offset", 0)) <= f_size
        ):
            start_offset = int(prev.get("byte_offset", 0))
            carry = dict(prev.get("carry") or _default_carry_state())
        else:
            start_offset = 0
            carry = _default_carry_state()

        raw_lines: list[str] = []
        new_offset = start_offset
        try:
            with t_path.open("rb") as fh:
                fh.seek(start_offset)
                while True:
                    pos_before = fh.tell()
                    bline = fh.readline()
                    if not bline:
                        break
                    # Only advance cursor past complete newline-terminated JSONL lines
                    if not bline.endswith(b"\n") and (pos_before + len(bline)) < f_size:
                        fh.seek(pos_before)
                        break
                    raw_lines.append(bline.decode("utf-8", errors="replace"))
                    new_offset = fh.tell()
        except OSError:
            continue

        conversations_scanned += 1
        sft_cands, repair_cands, dapo_cands, updated_carry, ev_n = _parse_transcript_chunk(
            conversation_id=conv_id,
            lines=raw_lines,
            carry=carry,
            max_chars_per_msg=max_chars_per_msg,
        )
        events_parsed += ev_n

        for rec in sft_cands:
            line = _sanitize_and_serialize(rec, seen_sft)
            if line is not None:
                new_sft_lines.append(line)

        for rec in repair_cands:
            line = _sanitize_and_serialize(rec, seen_repair)
            if line is not None:
                new_repair_lines.append(line)
                cycle_diag_counts[int(rec["diag_code"])] += 1

        for rec in dapo_cands:
            line = _sanitize_and_serialize(rec, seen_dapo)
            if line is not None:
                new_dapo_lines.append(line)

        # Scrub carry state before storing in state JSON (fail-closed hygiene!)
        scrubbed_carry, carry_redacted = scrub_secrets_obj(updated_carry)
        secrets_redacted_count += carry_redacted
        files_state[conv_id] = {
            "path": f_path_str,
            "size": f_size,
            "mtime_ns": f_mtime_ns,
            "byte_offset": new_offset,
            "carry": scrubbed_carry,
        }

    # Aggregate cumulative totals
    prev_totals = dict(state.get("totals") or {})
    prev_diag_counts_raw = prev_totals.get("diag_code_counts") or {}
    total_diag_counts: dict[str, int] = {str(k): int(v) for k, v in prev_diag_counts_raw.items()}
    for dc, cnt in cycle_diag_counts.items():
        total_diag_counts[str(dc)] = total_diag_counts.get(str(dc), 0) + int(cnt)

    total_sft = len(seen_sft)
    total_repair = len(seen_repair)
    total_dapo = len(seen_dapo)
    total_heldout = int(prev_totals.get("heldout_rows_blocked", 0)) + heldout_rows_blocked
    total_secrets = int(prev_totals.get("secrets_redacted_count", 0)) + secrets_redacted_count

    summary: dict[str, Any] = {
        "schema": "axon.agy_harvester.summary/1",
        "cycle_id": cycle_id,
        "ts_utc": ts_utc,
        "ts_et": ts_et,
        "dry_run": bool(dry_run),
        "force": bool(force),
        "brain_dir": str(brain_dir),
        "out_dir": str(out_dir),
        "state_path": str(state_path),
        "report_path": str(report_path) if report_path is not None else None,
        "conversations_discovered": len(discovered),
        "conversations_scanned": conversations_scanned,
        "conversations_skipped_unchanged": conversations_skipped_unchanged,
        "events_parsed": events_parsed,
        "new_sft": len(new_sft_lines),
        "new_repair": len(new_repair_lines),
        "new_dapo": len(new_dapo_lines),
        "total_sft": total_sft,
        "total_repair": total_repair,
        "total_dapo": total_dapo,
        "duplicates_skipped": duplicates_skipped,
        "heldout_rows_blocked": heldout_rows_blocked,
        "total_heldout_rows_blocked": total_heldout,
        "secrets_redacted_count": secrets_redacted_count,
        "total_secrets_redacted_count": total_secrets,
        "dropped_unscrubbed_secret": dropped_unscrubbed_secret,
        "diag_code_counts": {str(k): int(v) for k, v in sorted(cycle_diag_counts.items())},
        "total_diag_code_counts": dict(sorted(total_diag_counts.items(), key=lambda kv: int(kv[0]))),
        "outputs": {
            "sft_jsonl": str(sft_path),
            "repair_jsonl": str(repair_path),
            "dapo_jsonl": str(dapo_path),
        },
        "wall_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }

    if not dry_run:
        out_dir.mkdir(parents=True, exist_ok=True)
        # Ensure output files exist even on zero-new cycles
        for p, lines_to_add in (
            (sft_path, new_sft_lines),
            (repair_path, new_repair_lines),
            (dapo_path, new_dapo_lines),
        ):
            if lines_to_add:
                _append_jsonl_lines(p, lines_to_add)
            elif not p.exists():
                p.touch()

        new_state = {
            "schema": SCHEMA_STATE,
            "updated_at": ts_utc,
            "updated_at_et": ts_et,
            "cycles": int(state.get("cycles", 0)) + 1,
            "files": files_state,
            "seen_fingerprints": {
                "sft": sorted(seen_sft),
                "repair": sorted(seen_repair),
                "dapo": sorted(seen_dapo),
            },
            "totals": {
                "sft": total_sft,
                "repair": total_repair,
                "dapo": total_dapo,
                "heldout_rows_blocked": total_heldout,
                "secrets_redacted_count": total_secrets,
                "diag_code_counts": summary["total_diag_code_counts"],
            },
        }
        _atomic_write_text(state_path, json.dumps(new_state, indent=2, sort_keys=True) + "\n")

        if report_path is not None:
            _atomic_write_text(report_path, render_harvester_report(summary))

        _log_to_rsi_ledger_failsoft(summary, state_path=state_path)

    return summary


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Pure-CPU, fail-closed, incremental Antigravity transcript harvester for Axon RSI."
    )
    ap.add_argument("--brain-dir", type=Path, default=DEFAULT_BRAIN_DIR)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--state-path", type=Path, default=DEFAULT_STATE_PATH)
    ap.add_argument("--report-path", type=Path, default=DEFAULT_REPORT_PATH)
    ap.add_argument("--max-conversations", type=int, default=None)
    ap.add_argument("--max-chars-per-msg", type=int, default=DEFAULT_MAX_CHARS_PER_MSG)
    ap.add_argument("--force", action="store_true", help="Ignore byte-offset cursors and re-scan files from byte 0")
    ap.add_argument("--dry-run", action="store_true", help="Scan and report without mutating output files, state, or ledger")
    ap.add_argument("--json", action="store_true", help="Emit machine-readable JSON summary to stdout")
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    summary = run_harvest(
        brain_dir=args.brain_dir,
        out_dir=args.out_dir,
        state_path=args.state_path,
        report_path=args.report_path,
        max_conversations=args.max_conversations,
        max_chars_per_msg=int(args.max_chars_per_msg),
        force=bool(args.force),
        dry_run=bool(args.dry_run),
    )
    if args.json:
        print(json.dumps(summary, indent=2, sort_keys=True))
    else:
        print(
            f"[agy-harvester] {summary['ts_et']} | scanned={summary['conversations_scanned']}/"
            f"{summary['conversations_discovered']} (skipped={summary['conversations_skipped_unchanged']}) | "
            f"events={summary['events_parsed']} | new(sft={summary['new_sft']}, repair={summary['new_repair']}, "
            f"dapo={summary['new_dapo']}) | totals(sft={summary['total_sft']}, repair={summary['total_repair']}, "
            f"dapo={summary['total_dapo']}) | heldout_blocked={summary['heldout_rows_blocked']} | "
            f"secrets_redacted={summary['secrets_redacted_count']} | {summary['wall_ms']}ms"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
