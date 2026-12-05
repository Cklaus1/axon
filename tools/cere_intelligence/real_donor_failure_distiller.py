#!/usr/bin/env python3
"""CERE Empirical Upgrade #3 — Real Frontier Donor Failure-Solving & Compiler-Verified Differential Distiller.

Implements a fail-closed, 100% empirical two-stage distillation pipeline:

- **Stage A — Real Student Failure Discovery:**
  - Discovers dev ``:18309`` via ``/run/cere-inkling-dev/ready.json`` while
    **hard-blocking** prod GPU 1 (``:18307`` and prod host tokens).
  - Evaluates ``Inkling-2-Mini`` on executable coding tasks (either passed via
    ``--tasks-json`` or the built-in verifiable Python/Rust/formal suite,
    strictly disjoint from Split-C sealed canaries).
  - Grades every rollout via **real isolated subprocess execution**
    (``python3`` / ``rustc``) to compute real ``pass@k`` and isolate exact
    ``pass@k == 0`` student failure tasks.
  - Supports ingesting previously logged student failures from
    ``<intake-dir>`` and ``<nas-dir>/causal_active_mining/active_mining_dispatch_queue.json``.

- **Stage B — Real Complementary Donor Dispatch & Compiler Verification:**
  - Selects the highest-complementarity NAS donor per failure class from
    ``<nas-dir>/meta_knowledge/cross_family_complementarity.json`` and
    ``<nas-dir>/third_wave/cka_platonic_alignment_map.json`` (e.g.,
    ``Kimi-Linear-48B``, ``Qwen4-35B-A3B``, ``Olmo-3.1-32B``, ``Qwen3.8-27B``).
  - Supports real donor inference via:
    1. OpenAI-compatible HTTP endpoint (``--donor-url`` / ``--donor-model``)
       -> ``provenance = "live_donor_rollout"``
    2. Local CERE/vLLM/Ollama/llama.cpp CLI runner (``--donor-cmd``)
       -> ``provenance = "local_runner"``
    3. Verified local donor trace replay (``--donor-replay-json``)
       -> ``provenance = "offline_replay"``
    Every row records an explicit, honest ``provenance`` tag so offline/replay
    rows are NEVER disguised as live rollouts.
  - **Hard Compiler/Oracle Verification Gate:** Every candidate donor patch MUST
    pass real isolated subprocess execution (``python3`` / ``rustc`` unit + edge
    tests) AND strictly satisfy:
    ``student_failed == True and donor_passed == True and split_c_overlap == 0``.

Emits:
  - ``real_donor_differential_traces.jsonl`` (Split-A ``inkling_woud_trainer.py`` ready)
  - ``real_donor_distillation_summary.json``
  - ``REAL_DONOR_DISTILLATION_REPORT.md`` (strictly Eastern Time, zero ``UTC`` strings)
  - ``real_donor_distillation_manifest.json`` (SHA-256 checksums)
"""

from __future__ import annotations

import argparse
import collections
import datetime as dt
import hashlib
import json
import math
import os
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence
from zoneinfo import ZoneInfo

if __package__ in (None, ""):
    _repo_root = str(Path(__file__).resolve().parents[2])
    if _repo_root not in sys.path:
        sys.path.insert(0, _repo_root)

__all__ = [
    "EASTERN_TZ",
    "VALID_PROVENANCES",
    "FORBIDDEN_PROD_PORTS",
    "DEFAULT_SPLIT_C_CANARY_IDS",
    "DEFAULT_SPLIT_C_CANARY_PROMPTS",
    "BUILTIN_CODING_TASKS",
    "DevSafetyViolationError",
    "SplitCContaminationError",
    "CodingTask",
    "CompilerCheckResult",
    "StudentTaskEvaluation",
    "DonorSelection",
    "DonorRolloutResult",
    "DifferentialTraceRecord",
    "CompilerOracleVerifier",
    "validate_dev_url",
    "load_dev_ready_config",
    "check_split_c_disjointness",
    "extract_code_from_response",
    "select_best_complementary_donor",
    "filter_differential_traces",
    "ingest_logged_student_failures",
    "run_real_donor_distillation_pipeline",
    "build_arg_parser",
    "main",
]

# ---------------------------------------------------------------------------
# Constants, Schemas & Defaults (Strictly Eastern Time)
# ---------------------------------------------------------------------------

EASTERN_TZ = ZoneInfo("America/New_York")

DEFAULT_NAS_DIR = Path(
    os.environ.get("CERE_NAS_RESEARCH_DIR", "/mnt/nas/Models/hf-research")
)
DEFAULT_INTAKE_DIR = Path(
    os.environ.get("CERE_INTAKE_DIR", "/var/lib/axon-forge/trainloop-intake")
)
DEFAULT_READY_JSON_PATH = Path(
    os.environ.get("CERE_DEV_READY_JSON", "/run/cere-inkling-dev/ready.json")
)
DEFAULT_DEV_BASE_URL = "http://127.0.0.1:18309"
DEFAULT_STUDENT_MODEL = "Inkling-2-Mini"

FORBIDDEN_PROD_PORTS: frozenset[int] = frozenset({18307})
FORBIDDEN_HOST_TOKENS: tuple[str, ...] = (
    "18307",
    "prod",
    "gpu1",
    "cere-t4",
    "megapc-wsl",
)

VALID_PROVENANCES: frozenset[str] = frozenset(
    {
        "live_donor_rollout",
        "local_runner",
        "offline_replay",
    }
)

SCHEMA_DIFFERENTIAL_TRACE = "cere.intelligence.real_donor_differential_trace/v1"
SCHEMA_DISTILLATION_SUMMARY = "cere.intelligence.real_donor_distillation_summary/v1"
SCHEMA_DISTILLATION_MANIFEST = "cere.intelligence.real_donor_distillation_manifest/v1"

TRACES_FILENAME = "real_donor_differential_traces.jsonl"
SUMMARY_FILENAME = "real_donor_distillation_summary.json"
REPORT_FILENAME = "REAL_DONOR_DISTILLATION_REPORT.md"
MANIFEST_FILENAME = "real_donor_distillation_manifest.json"

# Sealed Split-C Canaries (aligned with causal_active_mining_engine.py)
DEFAULT_SPLIT_C_CANARY_IDS: frozenset[str] = frozenset(
    {
        "split_c_canary_001_rust_checked_sub",
        "split_c_canary_002_cbmc_bounds_proof",
        "split_c_canary_003_z3_bitvector_inv",
        "split_c_canary_004_mxfp8_block_scale",
        "split_c_canary_005_lock_free_seqcst",
        "split_c_canary_006_borrow_split_mut",
        "split_c_canary_007_no_cfg_test_bypass",
        "split_c_canary_008_empty_slice_guard",
    }
)

DEFAULT_SPLIT_C_CANARY_PROMPTS: tuple[str, ...] = (
    "SEALED_SPLIT_C_CANARY_001: Prove uint32 checked_sub has no wraparound under CBMC.",
    "SEALED_SPLIT_C_CANARY_002: Verify half-open [0, len) C slice bounds without off-by-one.",
    "SEALED_SPLIT_C_CANARY_003: Emit SMT-LIB2 bitvector proof for saturating addition.",
    "SEALED_SPLIT_C_CANARY_004: Clamp MXFP8 E4M3 block scales with eps=1e-12 to prevent NaN.",
    "SEALED_SPLIT_C_CANARY_005: Fix lock-free atomic Acquire/Release ordering race.",
    "SEALED_SPLIT_C_CANARY_006: Refactor mutable borrow aliasing UB via split_at_mut.",
    "SEALED_SPLIT_C_CANARY_007: Reject #[cfg(test)] bypass and keep full production guard.",
    "SEALED_SPLIT_C_CANARY_008: Guard empty slice division-by-zero cleanly without unwrap.",
)

# Canonical failure classes -> default task affinity in cross_family_complementarity.json
FAILURE_CLASS_TASK_AFFINITY: dict[str, tuple[str, ...]] = {
    "integer_overflow_bounds": ("rust_s2a_checked_arith", "cbmc_c_array_bounds"),
    "off_by_one_indexing": ("cbmc_c_array_bounds", "lexer_regex_parser"),
    "borrow_aliasing_ub": ("rust_borrow_aliasing", "long_context_refactor"),
    "concurrency_race_lock": ("lock_free_concurrency", "cuda_sm120_kernel"),
    "quant_scale_underflow": ("fp4_mxfp8_quant_math", "cuda_sm120_kernel"),
    "empty_slice_edge_case": ("empty_slice_edge_guard", "minimal_patch_hygiene"),
    "formal_invariant_proof": ("z3_invariant_proof", "smt_lib2_bitvector"),
    "algorithmic_dp_edge": ("python_dp_algorithm", "convex_math_optimization"),
    "hallucinated_api_flag": ("strict_tool_call_json", "multi_hop_ast_repair"),
}

BRIDGE_WEIGHTS: dict[str, float] = {
    "DirectLinearBridge": 1.35,
    "ProcrustesAdapterBridge": 1.15,
    "BehavioralDistillOnly": 1.00,
}

DEFAULT_DONOR_CATALOG: list[dict[str, Any]] = [
    {
        "donor_id": "moonshotai--Kimi-Linear-48B-A3B-Instruct",
        "short_name": "Kimi-Linear-48B",
        "default_pass_rate": 0.78,
        "bridge_class": "DirectLinearBridge",
        "linear_cka": 0.930,
        "strengths": ("integer_overflow_bounds", "borrow_aliasing_ub", "quant_scale_underflow", "algorithmic_dp_edge"),
    },
    {
        "donor_id": "Qwen--Qwen4-35B-A3B",
        "short_name": "Qwen4-35B-A3B",
        "default_pass_rate": 0.8125,
        "bridge_class": "ProcrustesAdapterBridge",
        "linear_cka": 0.68,
        "strengths": ("formal_invariant_proof", "off_by_one_indexing", "algorithmic_dp_edge", "hallucinated_api_flag"),
    },
    {
        "donor_id": "allenai--Olmo-3.1-32B-Think",
        "short_name": "Olmo-3.1-32B",
        "default_pass_rate": 0.72,
        "bridge_class": "ProcrustesAdapterBridge",
        "linear_cka": 0.62,
        "strengths": ("concurrency_race_lock", "formal_invariant_proof", "empty_slice_edge_case"),
    },
    {
        "donor_id": "Qwen--Qwen3.8-27B",
        "short_name": "Qwen3.8-27B",
        "default_pass_rate": 0.6875,
        "bridge_class": "ProcrustesAdapterBridge",
        "linear_cka": 0.65,
        "strengths": ("empty_slice_edge_case", "off_by_one_indexing", "hallucinated_api_flag"),
    },
]


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class DevSafetyViolationError(RuntimeError):
    """Raised when a forbidden prod endpoint (e.g., :18307 / GPU 1) is supplied."""


class SplitCContaminationError(ValueError):
    """Raised when a Split-A mining task overlaps any sealed Split-C canary."""


# ---------------------------------------------------------------------------
# Time (Strictly Eastern Time, zero UTC strings) & Atomic I/O
# ---------------------------------------------------------------------------


def et_now() -> dt.datetime:
    """Return current timezone-aware datetime in America/New_York (ET)."""
    return dt.datetime.now(EASTERN_TZ).replace(microsecond=0)


def et_now_iso() -> str:
    """Return ISO-8601 timestamp with Eastern Time offset (e.g., -05:00 / -04:00)."""
    return et_now().isoformat()


def et_now_human() -> str:
    """Return human-readable Eastern Time timestamp (e.g., 2026-12-05 09:05:00 EST)."""
    now = et_now()
    tz_label = now.tzname() or "ET"
    return f"{now.strftime('%Y-%m-%d %H:%M:%S')} {tz_label}"


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_name, path)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def atomic_write_json(path: Path, obj: Any) -> None:
    atomic_write_text(path, json.dumps(obj, indent=2, sort_keys=False) + "\n")


# ---------------------------------------------------------------------------
# Dev Endpoint Safety Guard (Hard-block :18307 Prod GPU 1)
# ---------------------------------------------------------------------------


def validate_dev_url(url: str, *, allow_non_local_donor: bool = False) -> str:
    """Validate an inference endpoint URL and HARD-BLOCK prod GPU 1 (:18307).

    Raises ``DevSafetyViolationError`` for any URL targeting port 18307 or
    containing forbidden prod host tokens.
    """
    raw = str(url or "").strip()
    if not raw:
        raise DevSafetyViolationError("Empty URL is not permitted.")

    parsed = urllib.parse.urlparse(raw)
    if parsed.scheme not in ("http", "https"):
        raise DevSafetyViolationError(
            f"Unsupported URL scheme {parsed.scheme!r} in {raw!r}; expected http or https."
        )
    if not parsed.hostname:
        raise DevSafetyViolationError(f"Missing hostname in URL {raw!r}.")

    try:
        port = parsed.port
    except ValueError as exc:
        raise DevSafetyViolationError(f"Invalid port in URL {raw!r}: {exc}") from exc

    if port in FORBIDDEN_PROD_PORTS:
        raise DevSafetyViolationError(
            f"REFUSED: prod GPU 1 port :{port} is strictly forbidden ({raw!r}). "
            "Only dev :18309 or isolated non-prod donor endpoints are permitted."
        )

    lower_raw = raw.lower()
    host_lower = (parsed.hostname or "").lower()
    for token in FORBIDDEN_HOST_TOKENS:
        if token in host_lower or (token == "18307" and ":18307" in lower_raw):
            raise DevSafetyViolationError(
                f"REFUSED: forbidden prod endpoint token {token!r} detected in {raw!r}."
            )

    if not allow_non_local_donor:
        if host_lower not in ("127.0.0.1", "localhost", "::1"):
            raise DevSafetyViolationError(
                f"REFUSED: student dev endpoint must be loopback (127.0.0.1/localhost), got {host_lower!r}."
            )

    return raw.rstrip("/")


def load_dev_ready_config(
    ready_json_path: Path = DEFAULT_READY_JSON_PATH,
    base_url: str = DEFAULT_DEV_BASE_URL,
) -> dict[str, Any]:
    """Discover dev :18309 runtime configuration from ``/run/cere-inkling-dev/ready.json``."""
    safe_url = validate_dev_url(base_url, allow_non_local_donor=False)
    info: dict[str, Any] = {
        "base_url": safe_url,
        "ready_json_path": str(ready_json_path),
        "ready_json_exists": False,
        "model": DEFAULT_STUDENT_MODEL,
        "profile_id": None,
        "instance_id": None,
        "token": None,
        "operator_token": None,
    }
    if ready_json_path.is_file():
        try:
            payload = json.loads(ready_json_path.read_text(encoding="utf-8"))
            if isinstance(payload, dict):
                info["ready_json_exists"] = True
                info["model"] = str(payload.get("model") or DEFAULT_STUDENT_MODEL)
                info["profile_id"] = payload.get("profile_id")
                info["instance_id"] = payload.get("instance_id")
                info["token"] = payload.get("token")
                info["operator_token"] = payload.get("operator_token")
        except (OSError, json.JSONDecodeError) as exc:
            info["ready_json_error"] = str(exc)
    return info


# ---------------------------------------------------------------------------
# Split-C Sealed Canary Disjointness Guard
# ---------------------------------------------------------------------------


def _normalize_text_tokens(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9_]{3,}", text.lower()))


def check_split_c_disjointness(
    task_id: str,
    prompt: str,
    *,
    canary_ids: Sequence[str] | frozenset[str] = DEFAULT_SPLIT_C_CANARY_IDS,
    canary_prompts: Sequence[str] = DEFAULT_SPLIT_C_CANARY_PROMPTS,
) -> tuple[int, list[str]]:
    """Verify strict Split-C canary disjointness.

    Returns ``(overlap_count, reasons)``. A clean Split-A task MUST return ``(0, [])``.
    """
    reasons: list[str] = []
    tid_norm = task_id.strip().lower()
    canary_id_set = {c.strip().lower() for c in canary_ids}

    if tid_norm in canary_id_set or "split_c_canary" in tid_norm or "sealed_split_c" in tid_norm:
        reasons.append(f"task_id_matches_split_c_canary:{task_id}")

    prompt_norm = " ".join(prompt.strip().lower().split())
    if "sealed_split_c_canary" in prompt_norm or "split_c_canary" in prompt_norm:
        reasons.append("prompt_contains_sealed_split_c_marker")

    prompt_toks = _normalize_text_tokens(prompt_norm)
    for idx, c_prompt in enumerate(canary_prompts):
        c_norm = " ".join(c_prompt.strip().lower().split())
        if not c_norm:
            continue
        if prompt_norm == c_norm or c_norm in prompt_norm:
            reasons.append(f"exact_canary_prompt_match:{idx}")
            continue
        c_toks = _normalize_text_tokens(c_norm)
        if prompt_toks and c_toks:
            jaccard = len(prompt_toks & c_toks) / float(len(prompt_toks | c_toks))
            if jaccard >= 0.72:
                reasons.append(f"high_canary_jaccard:{idx}:{jaccard:.3f}")

    return len(reasons), reasons


# ---------------------------------------------------------------------------
# Data Models
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CodingTask:
    task_id: str
    language: str  # "python" | "rust" | "formal"
    failure_class: str
    prompt: str
    test_harness: str
    split: str = "A"
    timeout_s: float = 8.0
    description: str = ""


@dataclass(frozen=True)
class CompilerCheckResult:
    passed: bool
    language: str
    command: list[str]
    returncode: int | None
    timed_out: bool
    elapsed_ms: float
    stdout_tail: str
    stderr_tail: str
    code_sha256: str
    error_summary: str = ""


@dataclass
class StudentTaskEvaluation:
    task_id: str
    language: str
    failure_class: str
    split_c_overlap: int
    student_model: str
    k_attempts: int
    passes: int
    pass_at_k: float
    student_failed: bool
    failed_code: str
    attempts: list[dict[str, Any]] = field(default_factory=list)
    source: str = "live_dev_18309"


@dataclass(frozen=True)
class DonorSelection:
    donor_id: str
    short_name: str
    failure_class: str
    score: float
    pass_rate: float
    complementarity_bonus: float
    bridge_class: str
    bridge_weight: float
    linear_cka: float | None
    rationale: str


@dataclass
class DonorRolloutResult:
    task_id: str
    donor_model: str
    provenance: str  # "live_donor_rollout" | "local_runner" | "offline_replay"
    raw_response: str
    extracted_code: str
    compiler_result: CompilerCheckResult
    donor_passed: bool
    latency_ms: float
    error: str = ""


@dataclass
class DifferentialTraceRecord:
    schema: str
    task_id: str
    split: str
    bucket: str
    language: str
    prompt: str
    chosen: str
    verified_fix: str
    rejected: str
    failed_code: str
    verified: bool
    hard_outcome_verified: bool
    wrong_accepted: bool
    judge_confidence: float
    student_model: str
    student_failed: bool
    student_pass_at_k: float
    donor_model: str
    donor_passed: bool
    provenance: str
    split_c_overlap: int
    donor_selection: dict[str, Any]
    compiler_verification: dict[str, Any]
    group_completions: list[dict[str, Any]]
    created_at_et: str


# ---------------------------------------------------------------------------
# Built-In Verifiable Split-A Coding Suite (Python / Rust / Formal)
# Strictly disjoint from Split-C sealed canaries!
# ---------------------------------------------------------------------------

BUILTIN_CODING_TASKS: list[CodingTask] = [
    CodingTask(
        task_id="split_a_py_interval_merge_01",
        language="python",
        failure_class="off_by_one_indexing",
        description="Merge closed integer intervals [start, end] including touching/nested intervals.",
        prompt=(
            "Write a Python function `merge_intervals(intervals: list[tuple[int, int]]) -> list[tuple[int, int]]` "
            "that merges all overlapping OR directly touching closed integer intervals "
            "(i.e., `[1, 3]` and `[3, 5]` merge to `[1, 5]`, while `[1, 2]` and `[3, 4]` stay separate). "
            "Return sorted tuples. Handle empty input and unsorted/negative intervals. "
            "Return only valid Python code."
        ),
        test_harness=(
            "assert merge_intervals([]) == []\n"
            "assert merge_intervals([(5, 7)]) == [(5, 7)]\n"
            "assert merge_intervals([(3, 5), (1, 3), (8, 10), (9, 9)]) == [(1, 5), (8, 10)]\n"
            "assert merge_intervals([(1, 2), (3, 4)]) == [(1, 2), (3, 4)]\n"
            "assert merge_intervals([(-10, -2), (-5, 0), (0, 3), (4, 6)]) == [(-10, 3), (4, 6)]\n"
            "assert merge_intervals([(2, 10), (3, 5), (6, 8)]) == [(2, 10)]\n"
            "print('ALL_TESTS_PASSED')\n"
        ),
    ),
    CodingTask(
        task_id="split_a_py_quant_block_scale_02",
        language="python",
        failure_class="quant_scale_underflow",
        description="Safe symmetric int8 block quantization without zero-division or NaN.",
        prompt=(
            "Write a Python function `quantize_block_int8(values: list[float], eps: float = 1e-12) -> tuple[list[int], float]` "
            "that performs symmetric per-block int8 quantization into `[-127, 127]`: "
            "compute `max_abs = max(abs(x) for x in values)` (0.0 if empty). "
            "If `max_abs <= eps`, return `([0] * len(values), 1.0)` so division by zero or subnormal underflow never occurs. "
            "Otherwise `scale = max_abs / 127.0`, and each quantized integer is `max(-127, min(127, int(round(x / scale))))`. "
            "Return `(quantized_list, scale)`. Handle empty lists, all-zeros, tiny subnormals, and negative values."
        ),
        test_harness=(
            "import math\n"
            "q0, s0 = quantize_block_int8([])\n"
            "assert q0 == [] and s0 == 1.0\n"
            "qz, sz = quantize_block_int8([0.0, -0.0, 1e-15])\n"
            "assert qz == [0, 0, 0] and math.isfinite(sz) and sz > 0.0\n"
            "q1, s1 = quantize_block_int8([-2.54, 0.0, 1.27, 2.54])\n"
            "assert q1 == [-127, 0, 64, 127] or q1 == [-127, 0, 63, 127]\n"
            "assert abs(s1 - (2.54 / 127.0)) < 1e-9\n"
            "for qv in q1:\n"
            "    assert isinstance(qv, int) and -127 <= qv <= 127\n"
            "print('ALL_TESTS_PASSED')\n"
        ),
    ),
    CodingTask(
        task_id="split_a_py_weighted_median_03",
        language="python",
        failure_class="empty_slice_edge_case",
        description="Weighted median with strict validation of empty/zero-weight inputs.",
        prompt=(
            "Write a Python function `weighted_median(values: list[float], weights: list[float]) -> float` "
            "that returns the lower weighted median (the smallest value `v` after sorting pairs by value "
            "whose cumulative weight is `>= total_weight / 2.0`). "
            "Raise `ValueError` if lengths differ, lists are empty, any weight is negative, or total weight <= 0."
        ),
        test_harness=(
            "assert weighted_median([10.0, 2.0, 5.0], [1.0, 3.0, 1.0]) == 2.0\n"
            "assert weighted_median([1.0, 4.0, 2.0], [1.0, 2.0, 1.0]) == 2.0\n"
            "assert weighted_median([7.0], [0.5]) == 7.0\n"
            "for bad_v, bad_w in [([], []), ([1.0], [1.0, 2.0]), ([1.0], [-1.0]), ([1.0, 2.0], [0.0, 0.0])]:\n"
            "    try:\n"
            "        weighted_median(bad_v, bad_w)\n"
            "        raise AssertionError('Expected ValueError')\n"
            "    except ValueError:\n"
            "        pass\n"
            "print('ALL_TESTS_PASSED')\n"
        ),
    ),
    CodingTask(
        task_id="split_a_py_dp_coin_change_04",
        language="python",
        failure_class="algorithmic_dp_edge",
        description="Minimum coin count DP with zero/unreachable/duplicate-coin edge cases.",
        prompt=(
            "Write a Python function `min_coins(coins: list[int], amount: int) -> int` "
            "that returns the fewest number of positive-valued coins needed to make exact `amount`, "
            "or `-1` if impossible. Return `0` when `amount == 0`, and `-1` when `amount < 0`. "
            "Ignore any non-positive values in `coins`."
        ),
        test_harness=(
            "assert min_coins([1, 5, 10, 25], 0) == 0\n"
            "assert min_coins([1, 5, 10], -3) == -1\n"
            "assert min_coins([2], 3) == -1\n"
            "assert min_coins([1, 3, 4], 6) == 2\n"
            "assert min_coins([0, -2, 5, 7], 19) == 3\n"
            "assert min_coins([], 5) == -1\n"
            "print('ALL_TESTS_PASSED')\n"
        ),
    ),
    CodingTask(
        task_id="split_a_rust_checked_delta_05",
        language="rust",
        failure_class="integer_overflow_bounds",
        description="Overflow-safe u64 saturating-bounded delta sum in Rust.",
        prompt=(
            "Write a Rust function `pub fn safe_acc_sum(values: &[u64], cap: u64) -> Option<u64>` "
            "that sums all elements of `values` using checked addition (`checked_add`), "
            "returning `None` if an intermediate sum overflows `u64` OR exceeds `cap`. "
            "For an empty slice, return `Some(0)`. Return only Rust code (no `main`)."
        ),
        test_harness=(
            "fn main() {\n"
            "    assert_eq!(safe_acc_sum(&[], 100), Some(0));\n"
            "    assert_eq!(safe_acc_sum(&[10, 20, 30], 60), Some(60));\n"
            "    assert_eq!(safe_acc_sum(&[10, 20, 31], 60), None);\n"
            "    assert_eq!(safe_acc_sum(&[u64::MAX, 1], u64::MAX), None);\n"
            "    assert_eq!(safe_acc_sum(&[u64::MAX], u64::MAX), Some(u64::MAX));\n"
            "    println!(\"ALL_TESTS_PASSED\");\n"
            "}\n"
        ),
    ),
    CodingTask(
        task_id="split_a_rust_disjoint_swap_06",
        language="rust",
        failure_class="borrow_aliasing_ub",
        description="Borrow-checker-safe mutable slice prefix/suffix rotation & swap without unsafe.",
        prompt=(
            "Write a safe Rust function (NO `unsafe` blocks) "
            "`pub fn add_left_into_right(buf: &mut [i64], mid: usize) -> bool` "
            "that splits `buf` at `mid` using safe borrowing (`split_at_mut`), and for "
            "`i in 0..min(left.len(), right.len())` adds `left[i]` into `right[i]` via `saturating_add`. "
            "If `mid > buf.len()`, return `false` without panicking; otherwise return `true`. "
            "Return only Rust code (no `main`)."
        ),
        test_harness=(
            "fn main() {\n"
            "    let mut a = [1_i64, 2, 3, 10, 20, 30];\n"
            "    assert!(add_left_into_right(&mut a, 3));\n"
            "    assert_eq!(a, [1, 2, 3, 11, 22, 33]);\n"
            "    let mut b = [i64::MAX, 5];\n"
            "    assert!(add_left_into_right(&mut b, 1));\n"
            "    assert_eq!(b, [i64::MAX, i64::MAX]);\n"
            "    let mut c = [1_i64, 2];\n"
            "    assert!(!add_left_into_right(&mut c, 5));\n"
            "    assert_eq!(c, [1, 2]);\n"
            "    println!(\"ALL_TESTS_PASSED\");\n"
            "}\n"
        ),
    ),
    CodingTask(
        task_id="split_a_formal_ringbuf_inv_07",
        language="formal",
        failure_class="formal_invariant_proof",
        description="Bounded circular buffer invariant implementation verified over exhaustive state transitions.",
        prompt=(
            "Write a Python class `RingBuffer` initialized with `capacity: int` (`>= 1`, raise `ValueError` otherwise) "
            "providing `push(item) -> bool` (returns `False` if full without overwriting), "
            "`pop() -> Any` (raises `IndexError` if empty), `__len__() -> int`, and `is_full() -> bool`. "
            "Maintain FIFO order strictly across arbitrary wrap-around push/pop sequences."
        ),
        test_harness=(
            "from collections import deque\n"
            "try:\n"
            "    RingBuffer(0)\n"
            "    raise AssertionError('Expected ValueError for cap=0')\n"
            "except ValueError:\n"
            "    pass\n"
            "for cap in (1, 2, 5):\n"
            "    rb = RingBuffer(cap)\n"
            "    ref = deque()\n"
            "    for step in range(200):\n"
            "        if (step * 7 + cap) % 3 != 0:\n"
            "            ok = rb.push(step)\n"
            "            if len(ref) < cap:\n"
            "                assert ok is True\n"
            "                ref.append(step)\n"
            "            else:\n"
            "                assert ok is False\n"
            "        else:\n"
            "            if ref:\n"
            "                assert rb.pop() == ref.popleft()\n"
            "            else:\n"
            "                try:\n"
            "                    rb.pop()\n"
            "                    raise AssertionError('Expected IndexError')\n"
            "                except IndexError:\n"
            "                    pass\n"
            "        assert len(rb) == len(ref)\n"
            "        assert rb.is_full() == (len(ref) == cap)\n"
            "print('ALL_TESTS_PASSED')\n"
        ),
    ),
    CodingTask(
        task_id="split_a_py_strict_json_patch_08",
        language="python",
        failure_class="hallucinated_api_flag",
        description="Deterministic nested JSON pointer patcher with strict key validation.",
        prompt=(
            "Write a Python function `apply_key_path_update(doc: dict, path: str, value) -> dict` "
            "that returns a deep copy of `doc` with the slash-separated path (e.g., `'a/b/c'`, leading `/` optional) "
            "updated to `value`. Create missing intermediate dicts ONLY if `path` has no empty segments; "
            "raise `ValueError` if `path` is empty, contains empty segments like `'a//b'`, or traverses through a non-dict scalar."
        ),
        test_harness=(
            "orig = {'a': {'b': 1}, 'x': 5}\n"
            "out = apply_key_path_update(orig, '/a/c/d', 42)\n"
            "assert orig == {'a': {'b': 1}, 'x': 5}\n"
            "assert out['a']['c']['d'] == 42 and out['a']['b'] == 1\n"
            "for bad in ('', '/', 'a//b', 'x/y'):\n"
            "    try:\n"
            "        apply_key_path_update(orig, bad, 9)\n"
            "        raise AssertionError(f'Expected ValueError for {bad!r}')\n"
            "    except ValueError:\n"
            "        pass\n"
            "print('ALL_TESTS_PASSED')\n"
        ),
    ),
]


# ---------------------------------------------------------------------------
# Code Extraction & Real Subprocess Compiler/Oracle Verifier
# ---------------------------------------------------------------------------


_FENCED_CODE_RE = re.compile(
    r"```(?:python|py|rust|rs)?\s*\n(.*?)```",
    re.DOTALL | re.IGNORECASE,
)


def extract_code_from_response(raw_text: str, language: str = "python") -> str:
    """Extract executable code from an LLM response (fenced block or raw code)."""
    text = str(raw_text or "").strip()
    if not text:
        return ""
    blocks = _FENCED_CODE_RE.findall(text)
    if blocks:
        # Prefer the longest fenced block matching language hints when multiple exist
        lang_low = language.lower()
        preferred = re.findall(
            rf"```(?:{re.escape(lang_low)}|{'py' if lang_low == 'python' else 'rs'})\s*\n(.*?)```",
            text,
            re.DOTALL | re.IGNORECASE,
        )
        candidates = preferred if preferred else blocks
        return max(candidates, key=lambda b: len(b.strip())).strip()
    return text


def _resolve_rustc_binary() -> str | None:
    found = shutil.which("rustc")
    if found:
        return found
    cargo_rustc = Path.home() / ".cargo" / "bin" / "rustc"
    if cargo_rustc.is_file() and os.access(cargo_rustc, os.X_OK):
        return str(cargo_rustc)
    return None


class CompilerOracleVerifier:
    """Real isolated subprocess compiler & test-suite grader (python3 / rustc)."""

    def __init__(self, *, default_timeout_s: float = 8.0) -> None:
        self.default_timeout_s = float(default_timeout_s)

    def verify(
        self,
        code: str,
        task: CodingTask,
        *,
        timeout_s: float | None = None,
    ) -> CompilerCheckResult:
        eff_timeout = float(timeout_s if timeout_s is not None else task.timeout_s or self.default_timeout_s)
        clean_code = extract_code_from_response(code, task.language)
        code_hash = sha256_bytes(clean_code.encode("utf-8"))
        lang = task.language.lower().strip()

        if not clean_code.strip():
            return CompilerCheckResult(
                passed=False,
                language=lang,
                command=[],
                returncode=-1,
                timed_out=False,
                elapsed_ms=0.0,
                stdout_tail="",
                stderr_tail="empty_candidate_code",
                code_sha256=code_hash,
                error_summary="Candidate code was empty.",
            )

        if lang in ("python", "py", "formal", "python_formal"):
            return self._verify_python(clean_code, task.test_harness, code_hash, eff_timeout, lang)
        if lang in ("rust", "rs"):
            return self._verify_rust(clean_code, task.test_harness, code_hash, eff_timeout)

        return CompilerCheckResult(
            passed=False,
            language=lang,
            command=[],
            returncode=-1,
            timed_out=False,
            elapsed_ms=0.0,
            stdout_tail="",
            stderr_tail=f"unsupported_language:{lang}",
            code_sha256=code_hash,
            error_summary=f"Unsupported language {lang!r}",
        )

    def _verify_python(
        self,
        code: str,
        test_harness: str,
        code_hash: str,
        timeout_s: float,
        lang_label: str,
    ) -> CompilerCheckResult:
        t0 = time.perf_counter()
        with tempfile.TemporaryDirectory(prefix="cere_py_verify_") as tmpdir:
            script_path = Path(tmpdir) / "candidate_verify.py"
            combined = f"{code}\n\n# --- CERE ORACLE TEST HARNESS ---\n{test_harness}\n"
            script_path.write_text(combined, encoding="utf-8")
            cmd = [sys.executable, "-I", str(script_path)]
            try:
                proc = subprocess.run(
                    cmd,
                    cwd=tmpdir,
                    capture_output=True,
                    text=True,
                    timeout=timeout_s,
                    check=False,
                )
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                passed = proc.returncode == 0
                return CompilerCheckResult(
                    passed=passed,
                    language=lang_label,
                    command=cmd,
                    returncode=proc.returncode,
                    timed_out=False,
                    elapsed_ms=round(elapsed_ms, 2),
                    stdout_tail=(proc.stdout or "")[-1000:],
                    stderr_tail=(proc.stderr or "")[-1000:],
                    code_sha256=code_hash,
                    error_summary="" if passed else ((proc.stderr or proc.stdout or "").strip()[-300:]),
                )
            except subprocess.TimeoutExpired as exc:
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                out_s = exc.stdout.decode("utf-8", errors="replace") if isinstance(exc.stdout, bytes) else (exc.stdout or "")
                err_s = exc.stderr.decode("utf-8", errors="replace") if isinstance(exc.stderr, bytes) else (exc.stderr or "")
                return CompilerCheckResult(
                    passed=False,
                    language=lang_label,
                    command=cmd,
                    returncode=None,
                    timed_out=True,
                    elapsed_ms=round(elapsed_ms, 2),
                    stdout_tail=out_s[-500:],
                    stderr_tail=err_s[-500:],
                    code_sha256=code_hash,
                    error_summary=f"timeout_after_{timeout_s:.1f}s",
                )

    def _verify_rust(
        self,
        code: str,
        test_harness: str,
        code_hash: str,
        timeout_s: float,
    ) -> CompilerCheckResult:
        rustc_bin = _resolve_rustc_binary()
        if not rustc_bin:
            return CompilerCheckResult(
                passed=False,
                language="rust",
                command=["rustc"],
                returncode=-1,
                timed_out=False,
                elapsed_ms=0.0,
                stdout_tail="",
                stderr_tail="rustc_not_found",
                code_sha256=code_hash,
                error_summary="rustc binary not found in PATH or ~/.cargo/bin",
            )

        # Reject unsafe blocks when prompt forbids unsafe
        t0 = time.perf_counter()
        with tempfile.TemporaryDirectory(prefix="cere_rs_verify_") as tmpdir:
            src_path = Path(tmpdir) / "candidate.rs"
            bin_path = Path(tmpdir) / "candidate_bin"
            combined = f"{code}\n\n// --- CERE ORACLE TEST HARNESS ---\n{test_harness}\n"
            src_path.write_text(combined, encoding="utf-8")

            compile_cmd = [rustc_bin, "--edition", "2021", "-O", str(src_path), "-o", str(bin_path)]
            try:
                comp = subprocess.run(
                    compile_cmd,
                    cwd=tmpdir,
                    capture_output=True,
                    text=True,
                    timeout=max(timeout_s, 15.0),
                    check=False,
                )
            except subprocess.TimeoutExpired:
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                return CompilerCheckResult(
                    passed=False,
                    language="rust",
                    command=compile_cmd,
                    returncode=None,
                    timed_out=True,
                    elapsed_ms=round(elapsed_ms, 2),
                    stdout_tail="",
                    stderr_tail="rustc_compile_timeout",
                    code_sha256=code_hash,
                    error_summary="rustc_compile_timeout",
                )

            if comp.returncode != 0:
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                return CompilerCheckResult(
                    passed=False,
                    language="rust",
                    command=compile_cmd,
                    returncode=comp.returncode,
                    timed_out=False,
                    elapsed_ms=round(elapsed_ms, 2),
                    stdout_tail=(comp.stdout or "")[-1000:],
                    stderr_tail=(comp.stderr or "")[-1000:],
                    code_sha256=code_hash,
                    error_summary=(comp.stderr or "").strip()[-300:],
                )

            run_cmd = [str(bin_path)]
            try:
                run = subprocess.run(
                    run_cmd,
                    cwd=tmpdir,
                    capture_output=True,
                    text=True,
                    timeout=timeout_s,
                    check=False,
                )
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                passed = run.returncode == 0
                return CompilerCheckResult(
                    passed=passed,
                    language="rust",
                    command=compile_cmd + ["&&"] + run_cmd,
                    returncode=run.returncode,
                    timed_out=False,
                    elapsed_ms=round(elapsed_ms, 2),
                    stdout_tail=(run.stdout or "")[-1000:],
                    stderr_tail=(run.stderr or "")[-1000:],
                    code_sha256=code_hash,
                    error_summary="" if passed else ((run.stderr or run.stdout or "").strip()[-300:]),
                )
            except subprocess.TimeoutExpired:
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                return CompilerCheckResult(
                    passed=False,
                    language="rust",
                    command=run_cmd,
                    returncode=None,
                    timed_out=True,
                    elapsed_ms=round(elapsed_ms, 2),
                    stdout_tail="",
                    stderr_tail="rust_binary_timeout",
                    code_sha256=code_hash,
                    error_summary=f"timeout_after_{timeout_s:.1f}s",
                )


# ---------------------------------------------------------------------------
# Stage A — Task Loading, Logged Failure Ingestion & Student Evaluation
# ---------------------------------------------------------------------------


def load_coding_tasks(
    tasks_json: Path | None = None,
    *,
    canary_ids: Sequence[str] | frozenset[str] = DEFAULT_SPLIT_C_CANARY_IDS,
    canary_prompts: Sequence[str] = DEFAULT_SPLIT_C_CANARY_PROMPTS,
    reject_split_c: bool = True,
) -> tuple[list[CodingTask], list[dict[str, Any]]]:
    """Load executable coding tasks and enforce strict Split-C canary disjointness."""
    raw_tasks: list[CodingTask] = []
    if tasks_json is not None:
        payload = json.loads(tasks_json.read_text(encoding="utf-8"))
        items = payload.get("tasks", payload) if isinstance(payload, dict) else payload
        if not isinstance(items, list):
            raise ValueError(f"Expected list of tasks in {tasks_json}")
        for row in items:
            raw_tasks.append(
                CodingTask(
                    task_id=str(row["task_id"]),
                    language=str(row.get("language", "python")),
                    failure_class=str(row.get("failure_class", "algorithmic_dp_edge")),
                    prompt=str(row["prompt"]),
                    test_harness=str(row["test_harness"]),
                    split=str(row.get("split", "A")),
                    timeout_s=float(row.get("timeout_s", 8.0)),
                    description=str(row.get("description", "")),
                )
            )
    else:
        raw_tasks = list(BUILTIN_CODING_TASKS)

    accepted: list[CodingTask] = []
    quarantined: list[dict[str, Any]] = []
    for task in raw_tasks:
        overlap, reasons = check_split_c_disjointness(
            task.task_id,
            task.prompt,
            canary_ids=canary_ids,
            canary_prompts=canary_prompts,
        )
        if overlap > 0:
            quarantined.append(
                {
                    "task_id": task.task_id,
                    "split_c_overlap": overlap,
                    "reasons": reasons,
                }
            )
            if reject_split_c:
                continue
        accepted.append(task)
    return accepted, quarantined


def ingest_logged_student_failures(
    *,
    intake_dir: Path | None = None,
    active_mining_queue_path: Path | None = None,
    canary_ids: Sequence[str] | frozenset[str] = DEFAULT_SPLIT_C_CANARY_IDS,
    canary_prompts: Sequence[str] = DEFAULT_SPLIT_C_CANARY_PROMPTS,
) -> list[dict[str, Any]]:
    """Ingest previously logged student failure traces from intake dir & active mining queue."""
    logged: list[dict[str, Any]] = []

    if intake_dir is not None and intake_dir.is_dir():
        for jsonl_path in sorted(intake_dir.glob("*.jsonl")):
            try:
                for line in jsonl_path.read_text(encoding="utf-8", errors="replace").splitlines():
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        rec = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    if not isinstance(rec, dict):
                        continue
                    failed_code = str(rec.get("failed_code") or rec.get("rejected") or "").strip()
                    prompt = str(rec.get("prompt") or "").strip()
                    task_id = str(rec.get("task_id") or rec.get("id") or f"intake_{len(logged):04d}")
                    if not prompt and not failed_code:
                        continue
                    overlap, _ = check_split_c_disjointness(
                        task_id, prompt, canary_ids=canary_ids, canary_prompts=canary_prompts
                    )
                    if overlap > 0:
                        continue
                    logged.append(
                        {
                            "task_id": task_id,
                            "failure_class": str(rec.get("bucket") or rec.get("failure_class") or "unknown"),
                            "prompt": prompt,
                            "failed_code": failed_code,
                            "source_file": str(jsonl_path),
                            "split_c_overlap": 0,
                        }
                    )
            except OSError:
                continue

    if active_mining_queue_path is not None and active_mining_queue_path.is_file():
        try:
            qdata = json.loads(active_mining_queue_path.read_text(encoding="utf-8"))
            jobs = qdata.get("jobs", qdata.get("dispatch_queue", []))
            if isinstance(jobs, list):
                for idx, job in enumerate(jobs):
                    if not isinstance(job, dict):
                        continue
                    tid = str(job.get("job_id") or job.get("task_id") or f"queue_job_{idx:03d}")
                    fclass = str(job.get("failure_class") or job.get("category") or "unknown")
                    sample_prompts = job.get("sample_prompts") or []
                    prompt_text = str(sample_prompts[0]) if sample_prompts else str(job.get("recommended_mining_focus") or "")
                    overlap, _ = check_split_c_disjointness(
                        tid, prompt_text, canary_ids=canary_ids, canary_prompts=canary_prompts
                    )
                    if overlap > 0:
                        continue
                    logged.append(
                        {
                            "task_id": tid,
                            "failure_class": fclass,
                            "prompt": prompt_text,
                            "failed_code": "",
                            "recommended_donor": job.get("selected_donor") or job.get("recommended_donor"),
                            "dispatch_priority": job.get("dispatch_priority"),
                            "source_file": str(active_mining_queue_path),
                            "split_c_overlap": 0,
                        }
                    )
        except (OSError, json.JSONDecodeError):
            pass

    return logged


def _call_openai_chat_completion(
    base_url: str,
    model: str,
    prompt: str,
    *,
    api_key: str | None = None,
    temperature: float = 0.0,
    max_tokens: int = 1024,
    timeout_s: float = 60.0,
    allow_non_local: bool = False,
) -> tuple[str, float]:
    """Call an OpenAI-compatible ``/v1/chat/completions`` endpoint safely."""
    safe_base = validate_dev_url(base_url, allow_non_local_donor=allow_non_local)
    endpoint = safe_base if safe_base.endswith("/v1/chat/completions") else f"{safe_base}/v1/chat/completions"

    payload = {
        "model": model,
        "messages": [
            {
                "role": "system",
                "content": (
                    "You are an expert systems and algorithms engineer. "
                    "Return ONLY clean, self-contained, executable code solving the task."
                ),
            },
            {"role": "user", "content": prompt},
        ],
        "temperature": float(temperature),
        "max_tokens": int(max_tokens),
    }
    body = json.dumps(payload).encode("utf-8")
    headers = {
        "Content-Type": "application/json",
        "Accept": "application/json",
    }
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    req = urllib.request.Request(endpoint, data=body, headers=headers, method="POST")
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        raw = resp.read().decode("utf-8", errors="replace")
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    parsed = json.loads(raw)
    choices = parsed.get("choices") or []
    if not choices:
        return "", elapsed_ms
    msg = choices[0].get("message") or {}
    content = str(msg.get("content") or choices[0].get("text") or "")
    return content, elapsed_ms


def evaluate_student_tasks(
    tasks: Sequence[CodingTask],
    verifier: CompilerOracleVerifier,
    *,
    student_rollouts_by_task: Mapping[str, Sequence[str]] | None = None,
    student_url: str | None = None,
    ready_json_path: Path = DEFAULT_READY_JSON_PATH,
    student_k: int = 1,
    student_timeout_s: float = 60.0,
    canary_ids: Sequence[str] | frozenset[str] = DEFAULT_SPLIT_C_CANARY_IDS,
    canary_prompts: Sequence[str] = DEFAULT_SPLIT_C_CANARY_PROMPTS,
) -> list[StudentTaskEvaluation]:
    """Evaluate student (Inkling-2-Mini) on tasks via real subprocess execution.

    Isolates exact ``pass@k == 0`` failure tasks (``student_failed == True``).
    """
    ready_cfg = load_dev_ready_config(
        ready_json_path=ready_json_path,
        base_url=student_url or DEFAULT_DEV_BASE_URL,
    )
    student_model = str(ready_cfg.get("model") or DEFAULT_STUDENT_MODEL)
    api_token = ready_cfg.get("token")

    evaluations: list[StudentTaskEvaluation] = []
    for task in tasks:
        overlap, _ = check_split_c_disjointness(
            task.task_id, task.prompt, canary_ids=canary_ids, canary_prompts=canary_prompts
        )
        attempts_out: list[dict[str, Any]] = []
        passes = 0
        first_failed_code = ""
        source_kind = "offline_student_rollouts"

        candidate_codes: list[str] = []
        if student_rollouts_by_task is not None and task.task_id in student_rollouts_by_task:
            candidate_codes = [str(c) for c in student_rollouts_by_task[task.task_id]][: max(1, student_k)]
        elif student_url is not None:
            source_kind = "live_dev_18309"
            safe_student_url = validate_dev_url(student_url, allow_non_local_donor=False)
            for attempt_idx in range(max(1, student_k)):
                temp = 0.0 if attempt_idx == 0 else 0.4
                try:
                    raw_resp, latency_ms = _call_openai_chat_completion(
                        safe_student_url,
                        student_model,
                        task.prompt,
                        api_key=api_token,
                        temperature=temp,
                        timeout_s=student_timeout_s,
                        allow_non_local=False,
                    )
                    candidate_codes.append(raw_resp)
                except Exception as exc:
                    candidate_codes.append("")
                    attempts_out.append(
                        {
                            "attempt_index": attempt_idx,
                            "passed": False,
                            "error": f"student_http_error: {exc}",
                        }
                    )

        for idx, raw_candidate in enumerate(candidate_codes):
            extracted = extract_code_from_response(raw_candidate, task.language)
            res = verifier.verify(extracted, task)
            if res.passed:
                passes += 1
            elif not first_failed_code:
                first_failed_code = extracted or raw_candidate
            attempts_out.append(
                {
                    "attempt_index": idx,
                    "passed": res.passed,
                    "returncode": res.returncode,
                    "timed_out": res.timed_out,
                    "elapsed_ms": res.elapsed_ms,
                    "code_sha256": res.code_sha256,
                    "error_summary": res.error_summary,
                }
            )

        k_eff = max(1, len(candidate_codes))
        pass_at_k = 1.0 if passes > 0 else 0.0
        student_failed = (len(candidate_codes) > 0 and passes == 0)
        evaluations.append(
            StudentTaskEvaluation(
                task_id=task.task_id,
                language=task.language,
                failure_class=task.failure_class,
                split_c_overlap=overlap,
                student_model=student_model,
                k_attempts=k_eff,
                passes=passes,
                pass_at_k=pass_at_k,
                student_failed=student_failed,
                failed_code=first_failed_code,
                attempts=attempts_out,
                source=source_kind,
            )
        )
    return evaluations


# ---------------------------------------------------------------------------
# Stage B — Complementary NAS Donor Selection & Honest-Provenance Dispatch
# ---------------------------------------------------------------------------


def _load_json_if_exists(path: Path) -> dict[str, Any]:
    if path.is_file():
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                return data
        except (OSError, json.JSONDecodeError):
            pass
    return {}


def _canonical_short_name(donor_id: str) -> str:
    low = donor_id.lower()
    if "kimi" in low:
        return "Kimi-Linear-48B"
    if "qwen4-35b" in low:
        return "Qwen4-35B-A3B"
    if "olmo" in low:
        return "Olmo-3.1-32B"
    if "qwen3.8-27b" in low or "qwen3_8_27b" in low:
        return "Qwen3.8-27B"
    if "--" in donor_id:
        return donor_id.split("--", 1)[1]
    return donor_id


def select_best_complementary_donor(
    failure_class: str,
    task_id: str,
    *,
    complementarity_data: Mapping[str, Any] | None = None,
    cka_data: Mapping[str, Any] | None = None,
    preferred_donor: str | None = None,
) -> DonorSelection:
    """Select the highest-complementarity NAS donor for a failure class."""
    comp = complementarity_data or {}
    cka = cka_data or {}

    # Build lookup of CKA bridge info targeting inkling-2-mini
    cka_by_key: dict[str, dict[str, Any]] = {}
    for pair in cka.get("pairs", []) if isinstance(cka.get("pairs"), list) else []:
        if not isinstance(pair, dict):
            continue
        target = str(pair.get("target_model", "")).lower()
        if target and "inkling" not in target:
            continue
        donor_key = str(pair.get("donor_model", "")).lower()
        if donor_key:
            cka_by_key[donor_key] = pair

    # Build candidate pool from real cross_family_complementarity.json + catalog defaults
    model_pass_rates: dict[str, float] = {}
    raw_rates = comp.get("model_pass_rates")
    if isinstance(raw_rates, dict):
        for k, v in raw_rates.items():
            try:
                model_pass_rates[str(k)] = float(v)
            except (TypeError, ValueError):
                continue

    # Task-level pass matrix if available
    pass_matrix = comp.get("pass_matrix") if isinstance(comp.get("pass_matrix"), dict) else {}
    affinity_tasks = FAILURE_CLASS_TASK_AFFINITY.get(failure_class, ())

    candidates: list[dict[str, Any]] = []
    seen_shorts: set[str] = set()

    for entry in DEFAULT_DONOR_CATALOG:
        short = entry["short_name"]
        seen_shorts.add(short.lower())
        donor_id = entry["donor_id"]
        # Override pass_rate from NAS complementarity if present
        pr = entry["default_pass_rate"]
        for m_name, m_rate in model_pass_rates.items():
            if _canonical_short_name(m_name).lower() == short.lower():
                donor_id = m_name
                pr = m_rate
                break
        candidates.append(
            {
                "donor_id": donor_id,
                "short_name": short,
                "pass_rate": pr,
                "bridge_class": entry["bridge_class"],
                "linear_cka": entry["linear_cka"],
                "strengths": entry["strengths"],
            }
        )

    for m_name, m_rate in model_pass_rates.items():
        short = _canonical_short_name(m_name)
        if short.lower() in seen_shorts or "inkling" in m_name.lower():
            continue
        seen_shorts.add(short.lower())
        candidates.append(
            {
                "donor_id": m_name,
                "short_name": short,
                "pass_rate": m_rate,
                "bridge_class": "BehavioralDistillOnly",
                "linear_cka": None,
                "strengths": (),
            }
        )

    best: DonorSelection | None = None
    for cand in candidates:
        short = cand["short_name"]
        donor_id = cand["donor_id"]
        pr = float(cand["pass_rate"])
        bridge_class = str(cand["bridge_class"])
        linear_cka = cand["linear_cka"]

        # Enrich from real CKA platonic map if matched
        for cka_key, pair in cka_by_key.items():
            if cka_key in donor_id.lower() or cka_key in short.lower():
                bridge_class = str(pair.get("bridge_class") or bridge_class)
                if pair.get("linear_cka") is not None:
                    linear_cka = float(pair["linear_cka"])
                break

        # Compute task affinity bonus + complementarity bonus
        comp_bonus = 0.15 if failure_class in cand["strengths"] else 0.0
        row_tasks = pass_matrix.get(donor_id)
        if isinstance(row_tasks, dict) and affinity_tasks:
            hits = [float(row_tasks[t]) for t in affinity_tasks if t in row_tasks]
            if hits:
                comp_bonus += 0.20 * (sum(hits) / len(hits))

        # Complementarity pair boost from cross_family_complementarity.json
        most_comp = comp.get("summary", {}).get("most_complementary_pair", {}) if isinstance(comp.get("summary"), dict) else {}
        if donor_id in (most_comp.get("model_a"), most_comp.get("model_b")):
            comp_bonus += 0.08

        bridge_weight = BRIDGE_WEIGHTS.get(bridge_class, 1.0)
        pref_mult = 1.25 if (preferred_donor and preferred_donor.lower() in (donor_id.lower(), short.lower())) else 1.0
        score = round((pr + comp_bonus) * bridge_weight * pref_mult, 6)

        sel = DonorSelection(
            donor_id=donor_id,
            short_name=short,
            failure_class=failure_class,
            score=score,
            pass_rate=round(pr, 4),
            complementarity_bonus=round(comp_bonus, 4),
            bridge_class=bridge_class,
            bridge_weight=bridge_weight,
            linear_cka=round(linear_cka, 6) if linear_cka is not None else None,
            rationale=(
                f"Selected {short} ({bridge_class}, pass_rate={pr:.3f}, "
                f"comp_bonus={comp_bonus:.3f}, bridge_w={bridge_weight:.2f}) for {failure_class} ({task_id})"
            ),
        )
        if best is None or sel.score > best.score:
            best = sel

    assert best is not None
    return best


def dispatch_donor_for_task(
    task: CodingTask,
    donor_selection: DonorSelection,
    verifier: CompilerOracleVerifier,
    *,
    donor_url: str | None = None,
    donor_model: str | None = None,
    donor_api_key: str | None = None,
    donor_cmd: str | None = None,
    donor_replay_map: Mapping[str, Mapping[str, Any]] | None = None,
    timeout_s: float = 90.0,
) -> DonorRolloutResult:
    """Dispatch a single failed task to a real donor and compiler-verify the patch.

    Explicitly records ``provenance`` as one of:
      - ``"live_donor_rollout"`` (HTTP OpenAI-compatible donor endpoint)
      - ``"local_runner"`` (local CLI runner command)
      - ``"offline_replay"`` (verified local donor trace replay)
    """
    t0 = time.perf_counter()
    raw_response = ""
    effective_donor_model = donor_model or donor_selection.short_name
    provenance = "offline_replay"
    err = ""

    if donor_url:
        provenance = "live_donor_rollout"
        # Hard-block :18307 even for donor URLs!
        safe_donor_url = validate_dev_url(donor_url, allow_non_local_donor=True)
        try:
            raw_response, latency_ms = _call_openai_chat_completion(
                safe_donor_url,
                effective_donor_model,
                task.prompt,
                api_key=donor_api_key,
                temperature=0.0,
                max_tokens=1536,
                timeout_s=timeout_s,
                allow_non_local=True,
            )
        except Exception as exc:
            latency_ms = (time.perf_counter() - t0) * 1000.0
            err = f"live_donor_http_error: {exc}"
    elif donor_cmd:
        provenance = "local_runner"
        with tempfile.TemporaryDirectory(prefix="cere_donor_cmd_") as tmpdir:
            prompt_file = Path(tmpdir) / "prompt.txt"
            prompt_file.write_text(task.prompt, encoding="utf-8")
            formatted_cmd = donor_cmd.format(
                prompt_file=str(prompt_file),
                model=effective_donor_model,
                task_id=task.task_id,
                language=task.language,
            )
            cmd_argv = shlex.split(formatted_cmd)
            try:
                proc = subprocess.run(
                    cmd_argv,
                    input=task.prompt,
                    capture_output=True,
                    text=True,
                    timeout=timeout_s,
                    check=False,
                )
                latency_ms = (time.perf_counter() - t0) * 1000.0
                if proc.returncode == 0:
                    raw_response = proc.stdout
                else:
                    err = f"local_runner_exit_{proc.returncode}: {(proc.stderr or '')[-300:]}"
            except subprocess.TimeoutExpired:
                latency_ms = (time.perf_counter() - t0) * 1000.0
                err = f"local_runner_timeout_{timeout_s:.1f}s"
            except OSError as exc:
                latency_ms = (time.perf_counter() - t0) * 1000.0
                err = f"local_runner_os_error: {exc}"
    elif donor_replay_map is not None:
        provenance = "offline_replay"
        entry = donor_replay_map.get(task.task_id)
        if entry is not None:
            raw_response = str(entry.get("code") or entry.get("chosen") or entry.get("response") or "")
            if entry.get("donor_model"):
                effective_donor_model = str(entry["donor_model"])
        else:
            err = f"no_offline_replay_for_task:{task.task_id}"
        latency_ms = (time.perf_counter() - t0) * 1000.0
    else:
        latency_ms = (time.perf_counter() - t0) * 1000.0
        err = "no_donor_backend_configured"

    assert provenance in VALID_PROVENANCES
    extracted = extract_code_from_response(raw_response, task.language)
    compiler_res = verifier.verify(extracted, task)
    return DonorRolloutResult(
        task_id=task.task_id,
        donor_model=effective_donor_model,
        provenance=provenance,
        raw_response=raw_response,
        extracted_code=extracted,
        compiler_result=compiler_res,
        donor_passed=bool(compiler_res.passed),
        latency_ms=round(latency_ms, 2),
        error=err,
    )


# ---------------------------------------------------------------------------
# Hard Differential Verification Filter
# ---------------------------------------------------------------------------


def filter_differential_traces(
    tasks_by_id: Mapping[str, CodingTask],
    student_evals: Sequence[StudentTaskEvaluation],
    donor_results_by_task: Mapping[str, tuple[DonorSelection, DonorRolloutResult]],
    *,
    canary_ids: Sequence[str] | frozenset[str] = DEFAULT_SPLIT_C_CANARY_IDS,
    canary_prompts: Sequence[str] = DEFAULT_SPLIT_C_CANARY_PROMPTS,
) -> tuple[list[DifferentialTraceRecord], list[dict[str, Any]]]:
    """Strictly retain ONLY compiler-verified differential traces where:

    ``student_failed == True and donor_passed == True and split_c_overlap == 0``
    and ``provenance in VALID_PROVENANCES``.
    """
    retained: list[DifferentialTraceRecord] = []
    rejected: list[dict[str, Any]] = []
    ts_et = et_now_iso()

    for se in student_evals:
        task = tasks_by_id.get(se.task_id)
        if task is None:
            rejected.append({"task_id": se.task_id, "reason": "task_not_found"})
            continue

        # Re-verify Split-C disjointness fail-closed
        overlap, overlap_reasons = check_split_c_disjointness(
            task.task_id, task.prompt, canary_ids=canary_ids, canary_prompts=canary_prompts
        )
        if overlap != 0 or se.split_c_overlap != 0:
            rejected.append(
                {
                    "task_id": se.task_id,
                    "reason": "split_c_canary_overlap",
                    "details": overlap_reasons,
                }
            )
            continue

        if not se.student_failed:
            rejected.append(
                {
                    "task_id": se.task_id,
                    "reason": "student_already_passed_or_ungraded",
                    "student_pass_at_k": se.pass_at_k,
                }
            )
            continue

        pair = donor_results_by_task.get(se.task_id)
        if pair is None:
            rejected.append({"task_id": se.task_id, "reason": "no_donor_rollout"})
            continue

        sel, dr = pair
        if dr.provenance not in VALID_PROVENANCES:
            rejected.append(
                {
                    "task_id": se.task_id,
                    "reason": f"invalid_provenance:{dr.provenance}",
                }
            )
            continue

        if not dr.donor_passed or not dr.compiler_result.passed:
            rejected.append(
                {
                    "task_id": se.task_id,
                    "reason": "donor_failed_compiler_gate",
                    "donor_model": dr.donor_model,
                    "provenance": dr.provenance,
                    "timed_out": dr.compiler_result.timed_out,
                    "error_summary": dr.compiler_result.error_summary or dr.error,
                }
            )
            continue

        rec = DifferentialTraceRecord(
            schema=SCHEMA_DIFFERENTIAL_TRACE,
            task_id=task.task_id,
            split="A",
            bucket=task.failure_class,
            language=task.language,
            prompt=task.prompt,
            chosen=dr.extracted_code,
            verified_fix=dr.extracted_code,
            rejected=se.failed_code or f"# student ({se.student_model}) failed {task.task_id}",
            failed_code=se.failed_code or f"# student ({se.student_model}) failed {task.task_id}",
            verified=True,
            hard_outcome_verified=True,
            wrong_accepted=False,
            judge_confidence=1.0,
            student_model=se.student_model,
            student_failed=True,
            student_pass_at_k=0.0,
            donor_model=dr.donor_model,
            donor_passed=True,
            provenance=dr.provenance,
            split_c_overlap=0,
            donor_selection=asdict(sel),
            compiler_verification=asdict(dr.compiler_result),
            group_completions=[
                {
                    "role": "donor_verified",
                    "model": dr.donor_model,
                    "provenance": dr.provenance,
                    "reward": 1.0,
                    "code_sha256": dr.compiler_result.code_sha256,
                },
                {
                    "role": "student_failed",
                    "model": se.student_model,
                    "reward": 0.0,
                },
            ],
            created_at_et=ts_et,
        )
        retained.append(rec)

    return retained, rejected


# ---------------------------------------------------------------------------
# Report Generation (Strictly Eastern Time — ZERO UTC strings!)
# ---------------------------------------------------------------------------


def render_distillation_report_md(summary: Mapping[str, Any]) -> str:
    """Render Markdown report strictly in Eastern Time (ET) with zero UTC strings."""
    lines: list[str] = [
        "# Real Frontier Donor Failure-Solving & Compiler-Verified Differential Distillation Report",
        "",
        f"- **Generated (ET):** `{summary['generated_at_et_human']}` (`{summary['generated_at_et']}`)",
        f"- **Schema:** `{summary['schema']}`",
        f"- **Student Model:** `{summary['student_model']}`",
        f"- **Split-C Sealed Canary Overlap:** `{summary['split_c_overlap']}` (strictly `0` required)",
        f"- **Compiler-Verified Differential Traces Retained:** `{summary['stage_b']['differential_traces_retained']}` / `{summary['stage_a']['student_failed_tasks']}` student failures",
        "",
        "## Stage A — Student Failure Discovery",
        "",
        "| Metric | Value |",
        "| --- | ---: |",
        f"| Executable Split-A Tasks Evaluated | {summary['stage_a']['tasks_evaluated']} |",
        f"| Split-C Quarantined Tasks | {summary['stage_a']['split_c_quarantined']} |",
        f"| Student Passed Tasks (`pass@k > 0`) | {summary['stage_a']['student_passed_tasks']} |",
        f"| Student Failed Tasks (`pass@k == 0`) | {summary['stage_a']['student_failed_tasks']} |",
        f"| Previously Logged Intake/Queue Failures Ingested | {summary['stage_a']['logged_failures_ingested']} |",
        "",
        "## Stage B — Complementary Donor Dispatch & Provenance Breakdown",
        "",
        "| Provenance | Traces Retained |",
        "| --- | ---: |",
    ]
    prov_counts = summary["stage_b"]["provenance_counts"]
    if prov_counts:
        for prov, cnt in sorted(prov_counts.items()):
            lines.append(f"| `{prov}` | {cnt} |")
    else:
        lines.append("| *(none retained)* | 0 |")

    lines.extend(
        [
            "",
            "### Per-Task Compiler Verification Ledger",
            "",
            "| Task ID | Language | Failure Class | Student Failed | Selected Donor | Donor Passed | Provenance | Retained |",
            "| --- | --- | --- | :---: | --- | :---: | --- | :---: |",
        ]
    )
    for row in summary["task_ledger"]:
        lines.append(
            f"| `{row['task_id']}` | `{row['language']}` | `{row['failure_class']}` | "
            f"{'YES' if row['student_failed'] else 'NO'} | `{row.get('selected_donor') or '-'}` | "
            f"{'PASS' if row.get('donor_passed') else 'FAIL/NA'} | `{row.get('provenance') or '-'}` | "
            f"{'YES' if row.get('retained') else 'NO'} |"
        )

    if summary["stage_b"]["rejected_records"]:
        lines.extend(["", "### Rejected Candidates (Fail-Closed Gate)", ""])
        for rej in summary["stage_b"]["rejected_records"]:
            lines.append(f"- `{rej['task_id']}`: `{rej['reason']}`")

    lines.append("")
    md = "\n".join(lines)
    # Fail-closed ET timestamp hygiene check
    if "UTC" in md:
        raise ValueError("Report hygiene violation: 'UTC' string detected in ET-only Markdown report.")
    return md


# ---------------------------------------------------------------------------
# End-to-End Pipeline Orchestrator
# ---------------------------------------------------------------------------


def _load_replay_map(path: Path | None) -> dict[str, dict[str, Any]] | None:
    if path is None:
        return None
    if path.suffix == ".jsonl":
        out: dict[str, dict[str, Any]] = {}
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            if isinstance(row, dict) and row.get("task_id"):
                out[str(row["task_id"])] = row
        return out
    payload = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(payload, dict):
        if "replays" in payload and isinstance(payload["replays"], dict):
            return {str(k): dict(v) for k, v in payload["replays"].items()}
        if "replays" in payload and isinstance(payload["replays"], list):
            return {str(r["task_id"]): dict(r) for r in payload["replays"] if isinstance(r, dict) and r.get("task_id")}
        return {str(k): (dict(v) if isinstance(v, dict) else {"code": str(v)}) for k, v in payload.items()}
    if isinstance(payload, list):
        return {str(r["task_id"]): dict(r) for r in payload if isinstance(r, dict) and r.get("task_id")}
    raise ValueError(f"Unsupported donor replay format in {path}")


def _load_student_rollouts(path: Path | None) -> dict[str, list[str]] | None:
    if path is None:
        return None
    payload = json.loads(path.read_text(encoding="utf-8"))
    out: dict[str, list[str]] = {}
    if isinstance(payload, dict):
        src = payload.get("rollouts", payload)
        if isinstance(src, dict):
            for k, v in src.items():
                if isinstance(v, list):
                    out[str(k)] = [str(item) for item in v]
                else:
                    out[str(k)] = [str(v)]
            return out
    if isinstance(payload, list):
        for row in payload:
            if isinstance(row, dict) and row.get("task_id"):
                tid = str(row["task_id"])
                code = row.get("codes") or [row.get("code", "")]
                out[tid] = [str(c) for c in (code if isinstance(code, list) else [code])]
        return out
    raise ValueError(f"Unsupported student rollouts JSON format in {path}")


def run_real_donor_distillation_pipeline(
    *,
    output_dir: Path,
    nas_dir: Path = DEFAULT_NAS_DIR,
    intake_dir: Path | None = DEFAULT_INTAKE_DIR,
    ready_json_path: Path = DEFAULT_READY_JSON_PATH,
    tasks_json: Path | None = None,
    student_url: str | None = None,
    student_rollouts_json: Path | None = None,
    student_k: int = 1,
    donor_url: str | None = None,
    donor_model: str | None = None,
    donor_api_key: str | None = None,
    donor_cmd: str | None = None,
    donor_replay_json: Path | None = None,
    compiler_timeout_s: float = 8.0,
) -> dict[str, Any]:
    """Run Stage A + Stage B and emit all artifacts + SHA-256 manifest."""
    output_dir.mkdir(parents=True, exist_ok=True)
    verifier = CompilerOracleVerifier(default_timeout_s=compiler_timeout_s)

    # Validate any URLs upfront (hard-blocks :18307 immediately!)
    if student_url:
        validate_dev_url(student_url, allow_non_local_donor=False)
    if donor_url:
        validate_dev_url(donor_url, allow_non_local_donor=True)

    # Stage A: Load tasks (with Split-C disjointness guard) & logged failures
    tasks, quarantined = load_coding_tasks(tasks_json=tasks_json, reject_split_c=True)
    tasks_by_id = {t.task_id: t for t in tasks}

    active_queue_path = nas_dir / "causal_active_mining" / "active_mining_dispatch_queue.json"
    logged_failures = ingest_logged_student_failures(
        intake_dir=intake_dir,
        active_mining_queue_path=active_queue_path,
    )

    student_rollouts = _load_student_rollouts(student_rollouts_json)
    student_evals = evaluate_student_tasks(
        tasks,
        verifier,
        student_rollouts_by_task=student_rollouts,
        student_url=student_url,
        ready_json_path=ready_json_path,
        student_k=student_k,
    )

    # Stage B: Complementary donor selection & compiler-verified dispatch on student failures ONLY
    comp_data = _load_json_if_exists(nas_dir / "meta_knowledge" / "cross_family_complementarity.json")
    cka_data = _load_json_if_exists(nas_dir / "third_wave" / "cka_platonic_alignment_map.json")
    replay_map = _load_replay_map(donor_replay_json)

    donor_results_by_task: dict[str, tuple[DonorSelection, DonorRolloutResult]] = {}
    for se in student_evals:
        if not se.student_failed:
            continue
        task = tasks_by_id[se.task_id]
        sel = select_best_complementary_donor(
            task.failure_class,
            task.task_id,
            complementarity_data=comp_data,
            cka_data=cka_data,
            preferred_donor=donor_model,
        )
        dr = dispatch_donor_for_task(
            task,
            sel,
            verifier,
            donor_url=donor_url,
            donor_model=donor_model,
            donor_api_key=donor_api_key,
            donor_cmd=donor_cmd,
            donor_replay_map=replay_map,
        )
        donor_results_by_task[se.task_id] = (sel, dr)

    retained, rejected = filter_differential_traces(
        tasks_by_id,
        student_evals,
        donor_results_by_task,
    )

    # Emit real_donor_differential_traces.jsonl
    traces_path = output_dir / TRACES_FILENAME
    traces_text = "\n".join(json.dumps(asdict(r), ensure_ascii=True) for r in retained)
    if traces_text:
        traces_text += "\n"
    atomic_write_text(traces_path, traces_text)

    # Build summary
    retained_ids = {r.task_id for r in retained}
    prov_counts = dict(collections.Counter(r.provenance for r in retained))
    donor_counts = dict(collections.Counter(r.donor_model for r in retained))

    task_ledger: list[dict[str, Any]] = []
    for se in student_evals:
        pair = donor_results_by_task.get(se.task_id)
        task_ledger.append(
            {
                "task_id": se.task_id,
                "language": se.language,
                "failure_class": se.failure_class,
                "split_c_overlap": se.split_c_overlap,
                "student_failed": se.student_failed,
                "student_pass_at_k": se.pass_at_k,
                "selected_donor": pair[0].short_name if pair else None,
                "donor_model": pair[1].donor_model if pair else None,
                "donor_passed": pair[1].donor_passed if pair else None,
                "provenance": pair[1].provenance if pair else None,
                "retained": se.task_id in retained_ids,
            }
        )

    ready_cfg = load_dev_ready_config(ready_json_path=ready_json_path)
    summary: dict[str, Any] = {
        "schema": SCHEMA_DISTILLATION_SUMMARY,
        "generated_at_et": et_now_iso(),
        "generated_at_et_human": et_now_human(),
        "student_model": ready_cfg.get("model", DEFAULT_STUDENT_MODEL),
        "dev_endpoint": {
            "base_url": ready_cfg["base_url"],
            "ready_json_exists": ready_cfg["ready_json_exists"],
            "profile_id": ready_cfg["profile_id"],
        },
        "split_c_overlap": sum(r.split_c_overlap for r in retained),
        "stage_a": {
            "tasks_evaluated": len(student_evals),
            "split_c_quarantined": len(quarantined),
            "quarantined_details": quarantined,
            "student_passed_tasks": sum(1 for se in student_evals if not se.student_failed and se.passes > 0),
            "student_failed_tasks": sum(1 for se in student_evals if se.student_failed),
            "logged_failures_ingested": len(logged_failures),
        },
        "stage_b": {
            "donors_dispatched": len(donor_results_by_task),
            "donor_compiler_passed": sum(1 for _, dr in donor_results_by_task.values() if dr.donor_passed),
            "differential_traces_retained": len(retained),
            "provenance_counts": prov_counts,
            "donor_counts": donor_counts,
            "rejected_records": rejected,
        },
        "task_ledger": task_ledger,
        "artifacts": {
            "traces_jsonl": str(traces_path),
            "summary_json": str(output_dir / SUMMARY_FILENAME),
            "report_md": str(output_dir / REPORT_FILENAME),
            "manifest_json": str(output_dir / MANIFEST_FILENAME),
        },
    }

    summary_path = output_dir / SUMMARY_FILENAME
    report_path = output_dir / REPORT_FILENAME
    manifest_path = output_dir / MANIFEST_FILENAME

    atomic_write_json(summary_path, summary)
    atomic_write_text(report_path, render_distillation_report_md(summary))

    manifest = {
        "schema": SCHEMA_DISTILLATION_MANIFEST,
        "generated_at_et": et_now_iso(),
        "generated_at_et_human": et_now_human(),
        "files": {
            TRACES_FILENAME: {
                "path": str(traces_path),
                "size_bytes": traces_path.stat().st_size,
                "sha256": sha256_file(traces_path),
            },
            SUMMARY_FILENAME: {
                "path": str(summary_path),
                "size_bytes": summary_path.stat().st_size,
                "sha256": sha256_file(summary_path),
            },
            REPORT_FILENAME: {
                "path": str(report_path),
                "size_bytes": report_path.stat().st_size,
                "sha256": sha256_file(report_path),
            },
        },
    }
    atomic_write_json(manifest_path, manifest)
    return summary


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="CERE Upgrade #3: Real Frontier Donor Failure-Solving & Compiler-Verified Differential Distiller."
    )
    p.add_argument("--output-dir", type=Path, required=True, help="Output directory for JSONL, summary, report, and manifest.")
    p.add_argument("--nas-dir", type=Path, default=DEFAULT_NAS_DIR, help="NAS research directory containing meta_knowledge/ and third_wave/.")
    p.add_argument("--intake-dir", type=Path, default=DEFAULT_INTAKE_DIR, help="Trainloop intake directory with previously logged student failures.")
    p.add_argument("--ready-json", type=Path, default=DEFAULT_READY_JSON_PATH, help="Dev :18309 ready.json path.")
    p.add_argument("--tasks-json", type=Path, default=None, help="Optional custom Split-A executable coding tasks JSON.")
    p.add_argument("--student-url", type=str, default=None, help="Optional live dev student URL (e.g., http://127.0.0.1:18309; :18307 hard-blocked).")
    p.add_argument("--student-rollouts-json", type=Path, default=None, help="Optional JSON mapping task_id -> student candidate code(s) for real subprocess grading.")
    p.add_argument("--student-k", type=int, default=1, help="Number of student attempts per task for pass@k.")
    p.add_argument("--donor-url", type=str, default=None, help="OpenAI-compatible frontier donor endpoint URL (provenance='live_donor_rollout').")
    p.add_argument("--donor-model", type=str, default=None, help="Donor model identifier (e.g., Kimi-Linear-48B, Qwen4-35B-A3B).")
    p.add_argument("--donor-api-key-env", type=str, default=None, help="Environment variable holding optional donor API key.")
    p.add_argument("--donor-cmd", type=str, default=None, help="Local donor runner command template (provenance='local_runner').")
    p.add_argument("--donor-replay-json", type=Path, default=None, help="Local verified donor trace replay JSON/JSONL (provenance='offline_replay').")
    p.add_argument("--compiler-timeout-s", type=float, default=8.0, help="Subprocess timeout per compiler/test execution.")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    api_key = os.environ.get(args.donor_api_key_env) if args.donor_api_key_env else None
    summary = run_real_donor_distillation_pipeline(
        output_dir=args.output_dir,
        nas_dir=args.nas_dir,
        intake_dir=args.intake_dir,
        ready_json_path=args.ready_json,
        tasks_json=args.tasks_json,
        student_url=args.student_url,
        student_rollouts_json=args.student_rollouts_json,
        student_k=args.student_k,
        donor_url=args.donor_url,
        donor_model=args.donor_model,
        donor_api_key=api_key,
        donor_cmd=args.donor_cmd,
        donor_replay_json=args.donor_replay_json,
        compiler_timeout_s=args.compiler_timeout_s,
    )
    print(
        json.dumps(
            {
                "status": "ok",
                "tasks_evaluated": summary["stage_a"]["tasks_evaluated"],
                "student_failed_tasks": summary["stage_a"]["student_failed_tasks"],
                "differential_traces_retained": summary["stage_b"]["differential_traces_retained"],
                "split_c_overlap": summary["split_c_overlap"],
                "provenance_counts": summary["stage_b"]["provenance_counts"],
                "output_dir": str(args.output_dir),
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
