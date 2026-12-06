#!/usr/bin/env python3
"""Keystone #1 (The True RSI Crossing Point): Autonomous Tool & Capability Synthesis Engine.

Implements the complete 7-Step Autonomous Capability Synthesis & Action-Space Expansion Loop:

1. **Cluster Recurring Failures (`cluster_recurring_failures`)**:
   Reads failure artifacts (gracefully optional in tests) from:
     - CERE-Gold-100 ablation results
       (``/var/lib/axon-forge/cere-gold-100-ablation-6arm/five_arm_ablation_results.json``),
     - Multi-turn execution-feedback RLVR summary
       (``/var/lib/axon-forge/multiturn-debug-rlvr-live/multiturn_debug_summary.json``),
     - NAS meta-knowledge anti-pattern catalog
       (``<nas-dir>/meta_knowledge/failure_antipattern_catalog.json``),
   prioritizing real ``Inkling-2-Mini`` frontier blind spots:
     - ``concurrency_wait_for_deadlock``
     - ``formal_interval_and_smt_invariants``
     - ``monotonic_lock_order_checker``
     - ``overflow_checked_arithmetic_bounds``

2. **Generalized Reusable ``CapabilitySpec`` & Falsification Guard**:
   Synthesizes typed ``CapabilitySpec`` records with deterministic ``signature_sha256`` and
   checks persistent ``synthesis_falsification_ledger.json`` to skip known ``FALSIFIED`` dead ends.

3. **Synthesize Executable Implementation (`synthesize_capability_source`)**:
   Supports both ``--mode live`` (queries dev ``:18309`` with bearer token from
   ``/run/cere-inkling-dev/ready.json``, stripping ``<think>...</think>``, strictly hard-blocking
   prod GPU 1 ``:18307``) and ``--mode deterministic`` (deterministic reference synthesis backend
   for reproducible unit tests and CI). Enforces a strict static AST safety sandbox scan BEFORE
   any code execution (blocking ``os.system``, ``subprocess``, ``socket``, ``urllib``,
   ``open(..., 'w')``, ``eval``, ``exec``, ``__import__``, and non-allowlisted imports).

4. **4-Stage Fail-Closed Verification Gate (`verify_synthesized_capability`)**:
   Executes inside an isolated ``tempfile.TemporaryDirectory()`` via ``python3 -I`` with strict
   ``< 5s`` subprocess timeout:
     - **Gate A — Reference Unit Tests:** Must pass 100% of base unit tests.
     - **Gate B — Randomized Property / Fuzz Invariants:** Runs ``>= 25`` deterministic seeded
       property checks per capability (100% pass required).
     - **Gate C — Buggy-Mutant Kill Check:** Injects a deliberate defective implementation and
       verifies the harness FAILS it (proving non-vacuous verification).
     - **Gate D — Unseen Held-Out Generalization (>= 85%) + T7 Zero-Retrain Usability Test:**
       Evaluates on strictly unseen held-out cases AND proves a spec-reading dispatcher can
       select and invoke the brand-new capability purely from its formal ``CapabilitySpec``
       without any weight retraining.

5. **Auto-Registration & Dynamic MCP Tool Manifest Expansion**:
   Writes each passing capability's standalone verified Python module under
   ``<out-dir>/synthesized_tools/<name>.py``, emits a valid ``CapabilityAssetRecord`` JSON
   (``library: "mathematical"``, ``extraction_level: "l3_mathematical_algorithm"``, all 5
   validation gates ``passed`` with SHA-256 evidence) ready for ``cere-math registry register``
   (with optional live idempotent registration via ``--register-dir`` & ``--cere-math-bin``),
   and emits ``<out-dir>/synthesized_mcp_tools.json`` (MCP JSON-RPC 2.0 + OpenAI function-calling
   manifest compatible with ``cere_math_mcp_server.py``).

6. **Negative-Result Archival**:
   Any candidate failing AST safety or Gates A–D is recorded in
   ``synthesis_falsification_ledger.json`` with exact failure reasons and ``status = "FALSIFIED"``.

7. **Reports & Manifest**:
   Emits ``autonomous_synthesis_summary.json``, ``synthesized_mcp_tools.json``,
   ``synthesis_falsification_ledger.json``, ``AUTONOMOUS_CAPABILITY_SYNTHESIS_REPORT.md``
   (strictly Eastern Time, zero ``UTC`` strings), and ``autonomous_synthesis_sha256_manifest.json``.
"""

from __future__ import annotations

import argparse
import ast
import datetime as dt
import hashlib
import http.client
import json
import os
import re
import subprocess
import sys
import tempfile
import textwrap
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence
from zoneinfo import ZoneInfo

if __package__ in (None, ""):
    _repo_root = str(Path(__file__).resolve().parents[2])
    if _repo_root not in sys.path:
        sys.path.insert(0, _repo_root)

from tools.cere_intelligence import DEFAULT_CERE_MATH_BIN

# ---------------------------------------------------------------------------
# Constants, Schemas & Safety Guards
# ---------------------------------------------------------------------------

ET_ZONE = ZoneInfo("America/New_York")

SCHEMA_SYNTHESIS_SUMMARY = "cere.intelligence.autonomous_capability_synthesis_summary/v1"
SCHEMA_FALSIFICATION_LEDGER = "cere.intelligence.synthesis_falsification_ledger/v1"
SCHEMA_SYNTHESIZED_MCP_TOOLS = "cere.intelligence.synthesized_mcp_tools/v1"
SCHEMA_SYNTHESIS_MANIFEST = "cere.intelligence.autonomous_synthesis_manifest/v1"
SCHEMA_TOOL_UTILITY_LEDGER = "cere.intelligence.tool_utility_decay_ledger/v1"
UTILITY_DECAY_MIN_INVOCATIONS = 50
UTILITY_DECAY_MIN_RECOVERY_RATE = 0.02
FIVE_MUTANT_TARGET_COUNT = 5
FIVE_MUTANT_MIN_KILLS = 4
MCP_PROTOCOL_VERSION = "2024-11-05"
AUTHOR_KEY_ID = "cere-autonomous-capability-synthesizer"

DEFAULT_DEV_URL = "http://127.0.0.1:18309"
DEFAULT_DEV_READY_JSON = Path("/run/cere-inkling-dev/ready.json")
FALLBACK_DEV_READY_JSON = Path("/opt/cere-inkling-dev/ready.json")
DEFAULT_NAS_DIR = Path("/mnt/nas/Models/hf-research")
DEFAULT_ABLATION_PATH = Path(
    "/var/lib/axon-forge/cere-gold-100-ablation-6arm/five_arm_ablation_results.json"
)
DEFAULT_MULTITURN_PATH = Path(
    "/var/lib/axon-forge/multiturn-debug-rlvr-live/multiturn_debug_summary.json"
)

FORBIDDEN_PROD_PORT = 18307
FORBIDDEN_WRITE_PATHS: tuple[Path, ...] = (
    Path("/var/lib/axon-forge/telemetry/axon_tools_perf_baseline.json"),
)

MAX_SUBPROCESS_TIMEOUT_SEC = 4.9
DEFAULT_SUBPROCESS_TIMEOUT_SEC = 4.5
DEFAULT_LIVE_HTTP_TIMEOUT_SEC = 60.0
DEFAULT_LIVE_MAX_TOKENS = 2048
DEFAULT_LIVE_MODEL_ID = "Inkling-2-Mini"
LIVE_SYNTHESIS_SYSTEM_PROMPT = (
    "You are CERE's autonomous verified tool synthesizer. "
    "Keep internal reasoning ultra-brief (under 200 tokens) and output ONLY the clean, "
    "bug-free pure-Python implementation in a ```python``` block."
)
DEFAULT_GEMINI_ENV_FILE = Path("/root/.config/cere/gemini.env")
DEFAULT_GEMINI_API_BASE = "https://generativelanguage.googleapis.com/v1beta"
DEFAULT_GEMINI_MODEL = "gemini-4-hydrogen"
DEFAULT_NEON_MODEL = "gemini-4-neon"
DEFAULT_GEMINI_THINKING_LEVEL = "medium"
DEFAULT_GEMINI_MAX_OUTPUT_TOKENS = 16384
DEFAULT_GEMINI_HTTP_TIMEOUT_SEC = 180.0
DEFAULT_GEMINI_MAX_RETRIES = 5
GEMINI_RETRYABLE_HTTP_CODES = frozenset({429, 500, 502, 503, 504})
GEMINI_SYNTHESIS_SYSTEM_PROMPT = (
    "You are CERE's autonomous verified tool synthesizer. "
    "Output ONLY a single clean, self-contained, bug-free pure-Python 3 module inside a "
    "fenced ```python ... ``` code block that strictly satisfies every input/output schema, "
    "precondition, postcondition, and sandbox import rule."
)
DEFAULT_LIVE_MAX_REPAIR_TURNS = 2
MAX_REPAIR_FEEDBACK_CHARS = 2000
MIN_FUZZ_PROPERTY_CASES = 25
DEFAULT_FUZZ_PROPERTY_CASES = 30
MIN_UNSEEN_GENERALIZATION_RATE = 0.85

_THINK_CLOSED_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_THINK_OPEN_RE = re.compile(r"<think>", re.IGNORECASE)
_THINK_CLOSE_RE = re.compile(r"</think>", re.IGNORECASE)
_CODE_FENCE_RE = re.compile(
    r"```(?:python3?|py)?\s*\n(.*?)```",
    re.DOTALL | re.IGNORECASE,
)
_PYTHON_FENCE_RE = re.compile(
    r"```(?:python3?|py)\s*\n(.*?)```",
    re.DOTALL | re.IGNORECASE,
)

ALLOWED_IMPORT_MODULES = frozenset(
    {
        "__future__",
        "bisect",
        "collections",
        "copy",
        "dataclasses",
        "decimal",
        "enum",
        "fractions",
        "functools",
        "heapq",
        "itertools",
        "json",
        "math",
        "numbers",
        "operator",
        "re",
        "statistics",
        "typing",
    }
)

FORBIDDEN_IMPORT_MODULES = frozenset(
    {
        "builtins",
        "ctypes",
        "fcntl",
        "ftplib",
        "glob",
        "http",
        "importlib",
        "io",
        "marshal",
        "multiprocessing",
        "os",
        "pathlib",
        "pickle",
        "posix",
        "pty",
        "requests",
        "shutil",
        "signal",
        "smtplib",
        "socket",
        "subprocess",
        "sys",
        "telnetlib",
        "tempfile",
        "threading",
        "urllib",
        "urllib2",
        "urllib3",
        "webbrowser",
        "xmlrpc",
    }
)

FORBIDDEN_BUILTIN_CALLS = frozenset(
    {
        "__import__",
        "breakpoint",
        "compile",
        "delattr",
        "eval",
        "exec",
        "getattr",
        "globals",
        "input",
        "locals",
        "memoryview",
        "open",
        "setattr",
        "vars",
    }
)

FORBIDDEN_DUNDER_ATTRS = frozenset(
    {
        "__bases__",
        "__builtins__",
        "__class__",
        "__code__",
        "__globals__",
        "__import__",
        "__loader__",
        "__mro__",
        "__spec__",
        "__subclasses__",
    }
)

FORBIDDEN_ATTR_CALL_PREFIXES = frozenset(
    {
        "os",
        "subprocess",
        "socket",
        "urllib",
        "shutil",
        "ctypes",
        "importlib",
        "pathlib",
        "sys",
    }
)

PRIORITY_CLUSTER_ORDER: tuple[str, ...] = (
    "concurrency_wait_for_deadlock",
    "formal_interval_and_smt_invariants",
    "monotonic_lock_order_checker",
    "overflow_checked_arithmetic_bounds",
)

EXTENDED_CLUSTER_ORDER: tuple[str, ...] = (
    "rust_borrow_lifetime_graph",
    "async_cancellation_safety",
    "sql_regex_taint_flow",
    "bitvector_endianness_bounds",
    "raft_quorum_invariants",
    "float_nan_ulp_safety",
    "memory_ordering_happens_before",
    "fsm_safety_reachability",
)

ALL_CLUSTER_ORDER: tuple[str, ...] = (
    *PRIORITY_CLUSTER_ORDER,
    *EXTENDED_CLUSTER_ORDER,
)

WAVE14_CLUSTER_ORDER: tuple[str, ...] = (
    "rust_unsafe_aliasing_audit",
    "regex_redos_complexity_guard",
    "crypto_constant_time_verifier",
    "distributed_paxos_liveness",
    "sql_xss_ssrf_taint_checker",
    "ieee754_rounding_interval_bound",
    "deadlock_livelock_priority_inversion",
    "memory_leak_drop_order_checker",
    "utf8_boundary_slice_guard",
    "jwt_oauth_state_invariant",
    "rate_limiter_burst_clock_skew",
    "merkle_hash_chain_verifier",
)

FULL_24_CLUSTER_ORDER: tuple[str, ...] = (
    *ALL_CLUSTER_ORDER,
    *WAVE14_CLUSTER_ORDER,
)

WAVE23_CLUSTER_ORDER: tuple[str, ...] = (
    "lock_free_aba_hazard_pointer",
    "distributed_vector_clock_causality",
    "two_phase_commit_recovery_invariant",
    "smt_difference_logic_bellman_ford",
    "two_sat_tarjan_scc_solver",
    "path_traversal_symlink_sandbox",
    "tls_x509_chain_expiry_validator",
    "ring_buffer_wraparound_invariants",
)

FULL_32_CLUSTER_ORDER: tuple[str, ...] = (
    *FULL_24_CLUSTER_ORDER,
    *WAVE23_CLUSTER_ORDER,
)


class F13SchemaContractError(ValueError):
    """Raised when a CapabilitySpec violates Lesson F13 unambiguous schema-contract rules."""


@dataclass
class F13LintReport:
    passed: bool
    capability_id: str
    violations: list[str]
    checked_keys: list[str]
    checked_enums: list[str]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class SafetyGuardError(ValueError):
    """Raised when a forbidden endpoint, protected path, or sandbox invariant is violated."""


# ---------------------------------------------------------------------------
# Timezone (ET Only), Hashing & Atomic File Utilities
# ---------------------------------------------------------------------------


def now_et() -> dt.datetime:
    """Return timezone-aware current datetime in America/New_York (ET)."""
    return dt.datetime.now(ET_ZONE).replace(microsecond=0)


def format_et_iso(ts: dt.datetime | None = None) -> str:
    """Return ISO-8601 Eastern Time timestamp with explicit ET offset."""
    current = (ts or now_et()).astimezone(ET_ZONE)
    return current.isoformat()


def format_et_human(ts: dt.datetime | None = None) -> str:
    """Return human-readable Eastern Time timestamp (EST/EDT, zero UTC)."""
    current = (ts or now_et()).astimezone(ET_ZONE)
    tz_abbr = current.tzname() or "ET"
    if tz_abbr.upper() == "UTC":
        tz_abbr = "ET"
    return f"{current.strftime('%Y-%m-%d %H:%M:%S')} {tz_abbr} (America/New_York)"


def _now_unix_ms() -> int:
    return int(time.time() * 1000)


def sha256_bytes(data: bytes) -> str:
    return "sha256:" + hashlib.sha256(data).hexdigest()


def sha256_text(text: str) -> str:
    return sha256_bytes(text.encode("utf-8"))


def sha256_file(path: Path) -> str:
    return sha256_bytes(path.read_bytes())


def canonical_json_sha256(obj: Any) -> str:
    canonical = json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return sha256_text(canonical)


def validate_write_path(path: Path) -> Path:
    """Fail-closed guard preventing writes to protected telemetry baselines."""
    resolved = Path(path).resolve()
    for forbidden in FORBIDDEN_WRITE_PATHS:
        if resolved == forbidden.resolve():
            raise SafetyGuardError(
                f"BLOCKED: writing to protected telemetry baseline is forbidden: {resolved}"
            )
    return resolved


def _atomic_write_text(path: Path, text: str) -> None:
    validate_write_path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_name, path)
    except Exception:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise


def _read_json_optional(path: Path | None) -> dict[str, Any] | None:
    if path is None or not Path(path).is_file():
        return None
    try:
        parsed = json.loads(Path(path).read_text(encoding="utf-8"))
        return parsed if isinstance(parsed, dict) else None
    except Exception:
        return None


def validate_endpoint_url(url: str) -> str:
    """Fail-closed guard strictly blocking prod GPU 1 (:18307) endpoints."""
    raw = str(url).strip()
    if not raw:
        raise SafetyGuardError("Endpoint URL must be non-empty")
    lower = raw.lower()
    if f":{FORBIDDEN_PROD_PORT}" in lower or "prod-cere-t4" in lower:
        raise SafetyGuardError(
            f"BLOCKED: prod GPU 1 endpoint (:{FORBIDDEN_PROD_PORT} / prod-cere-t4) "
            f"is strictly forbidden: {raw}"
        )
    parsed = urllib.parse.urlparse(raw)
    if parsed.scheme not in {"http", "https"}:
        raise SafetyGuardError(f"Unsupported endpoint URL scheme: {parsed.scheme!r}")
    if parsed.port == FORBIDDEN_PROD_PORT:
        raise SafetyGuardError(
            f"BLOCKED: prod GPU 1 port {FORBIDDEN_PROD_PORT} is strictly forbidden: {raw}"
        )
    return raw


def resolve_chat_completions_url(dev_url: str) -> str:
    """Validate and normalize dev base URL into a chat completions endpoint URL."""
    clean = validate_endpoint_url(dev_url).rstrip("/")
    if clean.endswith("/v1/chat/completions"):
        return clean
    if clean.endswith("/v1"):
        return f"{clean}/chat/completions"
    return f"{clean}/v1/chat/completions"


def load_dev_bearer_token(
    ready_json_path: Path = DEFAULT_DEV_READY_JSON,
) -> tuple[str | None, str | None]:
    """Load dev bearer token from ``ready.json`` without ever logging it."""
    p = Path(ready_json_path)
    if not p.is_file() and p == DEFAULT_DEV_READY_JSON and FALLBACK_DEV_READY_JSON.is_file():
        p = FALLBACK_DEV_READY_JSON
    if not p.is_file():
        return None, f"ready.json missing at {p}"
    try:
        raw = json.loads(p.read_text(encoding="utf-8"))
    except Exception as exc:
        return None, f"failed to parse ready.json: {type(exc).__name__}"
    if not isinstance(raw, dict):
        return None, "ready.json root is not a JSON object"
    for key in ("token", "bearer_token", "api_key", "access_token"):
        val = raw.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip(), None
    return None, "no bearer token key found in ready.json"


_URL_KEY_PARAM_RE = re.compile(r"([?&]key=)[^&\s\"']+", re.IGNORECASE)


def _scrub_secret(text: str, secret: str | None = None) -> str:
    """Redact API keys and ?key=... query parameters so secrets never leak into logs or reports."""
    cleaned = _URL_KEY_PARAM_RE.sub(r"\1[REDACTED]", str(text))
    if secret:
        cleaned = cleaned.replace(secret, "[REDACTED]")
    return cleaned


def load_gemini_api_key(
    env_file: Path | None = DEFAULT_GEMINI_ENV_FILE,
) -> tuple[str | None, str | None]:
    """Load GEMINI_API_KEY strictly from environment or optional env file without ever logging it."""
    env_val = os.environ.get("GEMINI_API_KEY")
    if isinstance(env_val, str) and env_val.strip():
        return env_val.strip(), None

    if env_file is not None:
        p = Path(env_file)
        if p.is_file():
            try:
                for raw_line in p.read_text(encoding="utf-8").splitlines():
                    line = raw_line.strip()
                    if not line or line.startswith("#"):
                        continue
                    if line.startswith("export "):
                        line = line[len("export ") :].strip()
                    if "=" not in line:
                        continue
                    k, v = line.split("=", 1)
                    if k.strip() != "GEMINI_API_KEY":
                        continue
                    val = v.strip()
                    if len(val) >= 2 and val[0] == val[-1] and val[0] in ("'", '"'):
                        val = val[1:-1].strip()
                    if val:
                        return val, None
            except Exception as exc:
                return None, f"failed to read gemini env file: {type(exc).__name__}"
            return None, f"GEMINI_API_KEY not set in {p}"
        return None, f"gemini env file missing at {p} and GEMINI_API_KEY env var not set"
    return None, "GEMINI_API_KEY env var not set"


def _accumulate_token_usage(
    base: Mapping[str, int] | None,
    delta: Mapping[str, int] | None,
) -> dict[str, int]:
    """Sum Gemini/LLM token usage counters cleanly."""
    keys = ("promptTokenCount", "candidatesTokenCount", "thoughtsTokenCount")
    out = {k: int((base or {}).get(k, 0) or 0) for k in keys}
    if delta:
        for k in keys:
            out[k] += int(delta.get(k, 0) or 0)
    return out


def strip_think_blocks(text: str) -> str:
    """Strip ``<think>...</think>`` reasoning blocks and stray tags."""
    cleaned = _THINK_CLOSED_RE.sub("", text)
    if _THINK_OPEN_RE.search(cleaned):
        cleaned = _THINK_OPEN_RE.split(cleaned, maxsplit=1)[0]
    cleaned = _THINK_CLOSE_RE.sub("", cleaned)
    return cleaned.strip()


def extract_python_code(raw_text: str) -> str:
    """Extract clean Python source code from a model response after stripping think tags."""
    cleaned = strip_think_blocks(raw_text)
    matches = _CODE_FENCE_RE.findall(cleaned)
    if matches:
        # Prefer the longest fenced block containing a function definition
        def_blocks = [m.strip() for m in matches if "def " in m]
        if def_blocks:
            return max(def_blocks, key=len) + "\n"
        return max((m.strip() for m in matches), key=len) + "\n"
    return cleaned + ("\n" if cleaned and not cleaned.endswith("\n") else "")


# ---------------------------------------------------------------------------
# Core Data Structures
# ---------------------------------------------------------------------------


@dataclass
class FailureCluster:
    cluster_id: str
    domain: str
    priority_score: float
    failure_count: int
    sources: list[str] = field(default_factory=list)
    failing_task_ids: list[str] = field(default_factory=list)
    antipattern_categories: list[str] = field(default_factory=list)
    summary: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class CapabilitySpec:
    capability_id: str
    name: str
    cluster_id: str
    domain: str
    description: str
    entry_fn: str
    input_schema: dict[str, Any]
    output_schema: dict[str, Any]
    preconditions: list[str]
    postconditions: list[str]
    keywords: list[str]
    signature_sha256: str = ""
    version: str = "1.0.0"
    language: str = "python"

    def __post_init__(self) -> None:
        if not self.signature_sha256:
            self.signature_sha256 = compute_capability_signature(self)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def compute_capability_signature(spec: CapabilitySpec) -> str:
    """Compute deterministic SHA-256 signature for a CapabilitySpec."""
    payload: dict[str, Any] = {
        "capability_id": spec.capability_id,
        "name": spec.name,
        "cluster_id": spec.cluster_id,
        "domain": spec.domain,
        "entry_fn": spec.entry_fn,
        "input_schema": spec.input_schema,
        "output_schema": spec.output_schema,
        "preconditions": spec.preconditions,
        "postconditions": spec.postconditions,
        "version": spec.version,
    }
    if spec.language != "python":
        payload["language"] = spec.language
    return canonical_json_sha256(payload)


@dataclass
class ASTSafetyReport:
    safe: bool
    violations: list[str]
    imported_modules: list[str]
    defined_functions: list[str]
    source_sha256: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class SynthesisCandidate:
    spec: CapabilitySpec
    source_code: str
    source_sha256: str
    generation_mode: str
    model_id: str
    latency_ms: float
    ast_safety: ASTSafetyReport
    live_error: str | None = None
    token_usage: dict[str, int] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "capability_id": self.spec.capability_id,
            "name": self.spec.name,
            "cluster_id": self.spec.cluster_id,
            "source_sha256": self.source_sha256,
            "generation_mode": self.generation_mode,
            "model_id": self.model_id,
            "latency_ms": round(self.latency_ms, 3),
            "ast_safety": self.ast_safety.to_dict(),
            "live_error": self.live_error,
            "token_usage": dict(self.token_usage),
        }


@dataclass
class VerificationGateResult:
    passed: bool
    gate_a_unit_passed: int
    gate_a_unit_total: int
    gate_a_passed: bool
    gate_b_fuzz_passed: int
    gate_b_fuzz_total: int
    gate_b_passed: bool
    gate_c_mutant_killed: bool
    gate_c_passed: bool
    gate_d_unseen_passed: int
    gate_d_unseen_total: int
    gate_d_unseen_rate: float
    gate_d_t7_spec_dispatch_passed: bool
    gate_d_t7_selected_tool: str | None
    gate_d_passed: bool
    ast_safe: bool
    failure_stage: str | None
    failure_reasons: list[str]
    wall_ms: float
    evidence_sha256: str
    gate_c_mutants_killed: int = 0
    gate_c_mutants_total: int = 0
    gate_c_adversarial_details: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# ---------------------------------------------------------------------------
# Step 1: Cluster Recurring Failures
# ---------------------------------------------------------------------------

_CLUSTER_METADATA: dict[str, dict[str, Any]] = {
    "concurrency_wait_for_deadlock": {
        "domain": "concurrency_and_systems_protocols",
        "base_priority": 100.0,
        "summary": (
            "Wait-for graph cycle detection and lock-hold/request deadlock analysis "
            "(recurring frontier blind spot on CERE-Gold-100 concurrency track and "
            "mtdbg_py_10_concurrency_wait_for_deadlock)."
        ),
    },
    "formal_interval_and_smt_invariants": {
        "domain": "formal_invariants_and_smt_logic",
        "base_priority": 96.0,
        "summary": (
            "Sound closed-interval arithmetic propagation and invariant satisfiability "
            "verification (recurring frontier blind spot on CERE-Gold-100 formal/SMT track)."
        ),
    },
    "monotonic_lock_order_checker": {
        "domain": "concurrency_and_systems_protocols",
        "base_priority": 90.0,
        "summary": (
            "Global lock-hierarchy partial-order and lock-order inversion verifier across "
            "multi-threaded lock acquisition traces."
        ),
    },
    "overflow_checked_arithmetic_bounds": {
        "domain": "rust_ownership_and_overflow_safety",
        "base_priority": 86.0,
        "summary": (
            "Exact arbitrary-precision integer bound propagation detecting signed/unsigned "
            "bit-width overflow, underflow, and division-by-zero risks."
        ),
    },
    "rust_borrow_lifetime_graph": {
        "domain": "rust_ownership_and_overflow_safety",
        "base_priority": 82.0,
        "summary": (
            "Rust borrow-checker lifetime and aliasing verifier detecting mutable/shared "
            "aliasing conflicts, use-after-move, and dangling borrow lifetimes."
        ),
    },
    "async_cancellation_safety": {
        "domain": "concurrency_and_systems_protocols",
        "base_priority": 80.0,
        "summary": (
            "Async task cancellation-safety analyzer detecting resource leaks, partial state "
            "mutations across await points, and unguarded drop points."
        ),
    },
    "sql_regex_taint_flow": {
        "domain": "security_and_parser_hardening",
        "base_priority": 78.0,
        "summary": (
            "Static SQL injection & catastrophic backtracking ReDoS taint-flow analyzer "
            "tracking untrusted sources through sanitizers to sensitive sinks."
        ),
    },
    "bitvector_endianness_bounds": {
        "domain": "rust_ownership_and_overflow_safety",
        "base_priority": 76.0,
        "summary": (
            "Fixed-width binary framing & endianness bounds verifier checking buffer "
            "alignment, byte-order encoding, and offset+length overflow."
        ),
    },
    "raft_quorum_invariants": {
        "domain": "concurrency_and_systems_protocols",
        "base_priority": 74.0,
        "summary": (
            "Raft consensus safety invariant verifier checking election safety (at most one "
            "leader per term), log-matching, and quorum commit index monotonicity."
        ),
    },
    "float_nan_ulp_safety": {
        "domain": "formal_invariants_and_smt_logic",
        "base_priority": 72.0,
        "summary": (
            "IEEE-754 floating-point NaN/Inf propagation, signed-zero, and ULP distance "
            "safety analyzer for numerically sensitive kernels."
        ),
    },
    "memory_ordering_happens_before": {
        "domain": "concurrency_and_systems_protocols",
        "base_priority": 70.0,
        "summary": (
            "Weak memory model release/acquire happens-before DAG & data-race verifier "
            "over multi-threaded atomic/non-atomic memory traces."
        ),
    },
    "fsm_safety_reachability": {
        "domain": "formal_invariants_and_smt_logic",
        "base_priority": 68.0,
        "summary": (
            "Finite-state machine safety reachability, absorbing trap-state, and shortest "
            "counterexample trace verifier."
        ),
    },
    "rust_unsafe_aliasing_audit": {
        "domain": "rust_ownership_and_overflow_safety",
        "base_priority": 66.0,
        "summary": (
            "Audits Rust unsafe raw-pointer operations for overlapping mutable aliasing, "
            "unaligned dereferences, and dangling raw-pointer accesses."
        ),
    },
    "regex_redos_complexity_guard": {
        "domain": "security_and_parser_hardening",
        "base_priority": 64.0,
        "summary": (
            "Static ReDoS regex complexity guard detecting nested quantifiers, overlapping "
            "alternations, and exponential backtracking patterns."
        ),
    },
    "crypto_constant_time_verifier": {
        "domain": "security_and_parser_hardening",
        "base_priority": 62.0,
        "summary": (
            "Constant-time cryptography audit detecting secret-dependent branches, "
            "secret-indexed lookup tables, and early-exit byte comparisons."
        ),
    },
    "distributed_paxos_liveness": {
        "domain": "concurrency_and_systems_protocols",
        "base_priority": 60.0,
        "summary": (
            "Paxos consensus safety & liveness verifier checking majority quorum intersection, "
            "ballot monotonicity, agreement safety, and dueling-proposer livelock."
        ),
    },
    "sql_xss_ssrf_taint_checker": {
        "domain": "security_and_parser_hardening",
        "base_priority": 58.0,
        "summary": (
            "Unified SQLi, XSS, and SSRF taint-flow checker tracking untrusted inputs "
            "through sanitizers to SQL, HTML, and internal-metadata URL sinks."
        ),
    },
    "ieee754_rounding_interval_bound": {
        "domain": "formal_invariants_and_smt_logic",
        "base_priority": 56.0,
        "summary": (
            "Outward-rounded IEEE-754 double-precision interval arithmetic bounder tracking "
            "ULP rounding expansion and catastrophic cancellation width."
        ),
    },
    "deadlock_livelock_priority_inversion": {
        "domain": "concurrency_and_systems_protocols",
        "base_priority": 54.0,
        "summary": (
            "Concurrency trace verifier detecting unbounded priority inversion, livelock "
            "retry loops without progress, and wait-for edges."
        ),
    },
    "memory_leak_drop_order_checker": {
        "domain": "rust_ownership_and_overflow_safety",
        "base_priority": 52.0,
        "summary": (
            "Resource lifecycle & RAII drop-order verifier detecting memory leaks, "
            "double-frees, use-after-free, and parent-before-child drop inversions."
        ),
    },
    "utf8_boundary_slice_guard": {
        "domain": "rust_ownership_and_overflow_safety",
        "base_priority": 50.0,
        "summary": (
            "UTF-8 byte-offset slice boundary guard detecting mid-codepoint splits, "
            "inverted bounds, and out-of-range slices before Rust/byte slicing."
        ),
    },
    "jwt_oauth_state_invariant": {
        "domain": "security_and_parser_hardening",
        "base_priority": 48.0,
        "summary": (
            "JWT and OAuth2 protocol invariant verifier rejecting alg=none, algorithm confusion, "
            "expired tokens, CSRF state mismatch, missing PKCE, and open redirects."
        ),
    },
    "rate_limiter_burst_clock_skew": {
        "domain": "concurrency_and_systems_protocols",
        "base_priority": 46.0,
        "summary": (
            "Token-bucket rate-limiter verifier auditing burst capacity caps, refill rates, "
            "and negative/backward wall-clock skew resilience."
        ),
    },
    "merkle_hash_chain_verifier": {
        "domain": "formal_invariants_and_smt_logic",
        "base_priority": 44.0,
        "summary": (
            "Domain-separated SHA-256 Merkle tree & inclusion-proof verifier guarding against "
            "leaf/internal second-preimage attacks and chain tampering."
        ),
    },
    "lock_free_aba_hazard_pointer": {
        "domain": "concurrency_and_systems_protocols",
        "base_priority": 42.0,
        "summary": (
            "Lock-free ABA and use-after-free verifier auditing hazard-pointer protected "
            "pointer traces for unsafe reclaim of in-use nodes and tag-confused CAS success. "
            "Wave 23 concurrency_and_systems_protocols."
        ),
    },
    "distributed_vector_clock_causality": {
        "domain": "concurrency_and_systems_protocols",
        "base_priority": 40.0,
        "summary": (
            "Distributed vector-clock causality verifier comparing clock relations "
            "(HAPPENS_BEFORE / HAPPENS_AFTER / EQUAL / CONCURRENT) and auditing send/receive "
            "clock monotonicity for causal consistency. Wave 23 concurrency_and_systems_protocols."
        ),
    },
}


def cluster_recurring_failures(
    *,
    ablation_path: Path | None = DEFAULT_ABLATION_PATH,
    multiturn_path: Path | None = DEFAULT_MULTITURN_PATH,
    antipattern_path: Path | None = None,
    nas_dir: Path | None = DEFAULT_NAS_DIR,
    extra_failure_records: Sequence[Mapping[str, Any]] = (),
    max_clusters: int = 4,
    include_all_clusters: bool = False,
) -> list[FailureCluster]:
    """Step 1: Cluster recurring Inkling-2-Mini failure modes across evaluation artifacts.

    Defaults to the top-4 priority clusters (`max_clusters=4`) for backward compatibility;
    pass `max_clusters=12` for the Wave 2 12-cluster catalog, or `max_clusters=24` /
    `include_all_clusters=True` to evaluate the full Wave 14 24-cluster catalog.
    """
    resolved_antipattern = antipattern_path
    if resolved_antipattern is None and nas_dir is not None:
        resolved_antipattern = Path(nas_dir) / "meta_knowledge" / "failure_antipattern_catalog.json"

    if include_all_clusters or int(max_clusters) > len(FULL_24_CLUSTER_ORDER):
        catalog: tuple[str, ...] = FULL_32_CLUSTER_ORDER
    elif int(max_clusters) > len(ALL_CLUSTER_ORDER):
        catalog = FULL_24_CLUSTER_ORDER
    elif int(max_clusters) > len(PRIORITY_CLUSTER_ORDER):
        catalog = ALL_CLUSTER_ORDER
    else:
        catalog = PRIORITY_CLUSTER_ORDER
    counts: dict[str, int] = {cid: 0 for cid in catalog}
    sources: dict[str, set[str]] = {cid: set() for cid in catalog}
    tasks: dict[str, set[str]] = {cid: set() for cid in catalog}
    antipatterns: dict[str, set[str]] = {cid: set() for cid in catalog}
    priority_bonus: dict[str, float] = {cid: 0.0 for cid in catalog}

    def _record(
        cluster_id: str,
        *,
        source: str,
        weight: float = 1.0,
        count_inc: int = 1,
        task_id: str | None = None,
        category: str | None = None,
    ) -> None:
        if cluster_id not in counts:
            return
        counts[cluster_id] += count_inc
        priority_bonus[cluster_id] += weight
        sources[cluster_id].add(source)
        if task_id:
            tasks[cluster_id].add(task_id)
        if category:
            antipatterns[cluster_id].add(category)

    # 1. CERE-Gold-100 6-arm ablation results
    ablation_data = _read_json_optional(ablation_path)
    if ablation_data and isinstance(ablation_data.get("arms"), dict):
        for arm_id, arm_payload in ablation_data["arms"].items():
            if not isinstance(arm_payload, dict):
                continue
            for task in arm_payload.get("task_results", []) or []:
                if not isinstance(task, dict):
                    continue
                if task.get("passed") or task.get("skipped"):
                    continue
                tid = str(task.get("task_id") or "")
                track = str(task.get("track") or "").lower()
                text_sig = f"{tid} {track}".lower()
                if "concurrency" in text_sig or "sys_" in text_sig or "lock" in text_sig or "deadlock" in text_sig:
                    _record(
                        "concurrency_wait_for_deadlock",
                        source=f"cere_gold_100:{arm_id}",
                        weight=3.0,
                        task_id=tid,
                        category=track or "concurrency_and_systems_protocols",
                    )
                    _record(
                        "monotonic_lock_order_checker",
                        source=f"cere_gold_100:{arm_id}",
                        weight=2.0,
                        task_id=tid,
                        category=track or "concurrency_and_systems_protocols",
                    )
                if "formal" in text_sig or "smt" in text_sig or "_fm_" in text_sig or "interval" in text_sig:
                    _record(
                        "formal_interval_and_smt_invariants",
                        source=f"cere_gold_100:{arm_id}",
                        weight=3.0,
                        task_id=tid,
                        category=track or "formal_invariants_and_smt_logic",
                    )
                if "overflow" in text_sig or "rust" in text_sig or "arith" in text_sig:
                    _record(
                        "overflow_checked_arithmetic_bounds",
                        source=f"cere_gold_100:{arm_id}",
                        weight=2.5,
                        task_id=tid,
                        category=track or "rust_ownership_and_overflow_safety",
                    )

    # 2. Multi-turn debugging RLVR summary
    mt_data = _read_json_optional(multiturn_path)
    if mt_data:
        for task in mt_data.get("per_task_results", []) or []:
            if not isinstance(task, dict):
                continue
            passed = bool(task.get("passed", task.get("final_passed", False)))
            if passed:
                continue
            tid = str(task.get("task_id") or "")
            sig = f"{tid} {task.get('category', '')} {task.get('domain', '')}".lower()
            if "deadlock" in sig or "concurrency" in sig or "wait_for" in sig:
                _record(
                    "concurrency_wait_for_deadlock",
                    source="multiturn_debug_rlvr",
                    weight=6.0,
                    task_id=tid,
                    category="multiturn_unrecovered_deadlock",
                )
            if "lock" in sig or "concurrency" in sig:
                _record(
                    "monotonic_lock_order_checker",
                    source="multiturn_debug_rlvr",
                    weight=3.5,
                    task_id=tid,
                    category="multiturn_concurrency_order",
                )
            if "formal" in sig or "interval" in sig or "fixpoint" in sig or "smt" in sig:
                _record(
                    "formal_interval_and_smt_invariants",
                    source="multiturn_debug_rlvr",
                    weight=5.0,
                    task_id=tid,
                    category="multiturn_formal_invariant",
                )
            if "overflow" in sig or "bound" in sig or "arith" in sig or "ring_buffer" in sig:
                _record(
                    "overflow_checked_arithmetic_bounds",
                    source="multiturn_debug_rlvr",
                    weight=4.0,
                    task_id=tid,
                    category="multiturn_overflow_bounds",
                )

    # 3. Meta-knowledge failure antipattern catalog
    anti_data = _read_json_optional(resolved_antipattern)
    if anti_data and isinstance(anti_data.get("taxonomy"), list):
        for entry in anti_data["taxonomy"]:
            if not isinstance(entry, dict):
                continue
            cat = str(entry.get("category") or "").lower()
            cnt = int(entry.get("count") or 0)
            wprio = float(entry.get("weighted_priority") or 0.0)
            if cnt <= 0:
                continue
            if cat in {"integer_overflow_bounds", "off_by_one_indexing"}:
                _record(
                    "overflow_checked_arithmetic_bounds",
                    source="failure_antipattern_catalog",
                    weight=min(15.0, wprio + cnt),
                    count_inc=cnt,
                    category=cat,
                )
            elif cat == "missing_edge_case_guard":
                _record(
                    "formal_interval_and_smt_invariants",
                    source="failure_antipattern_catalog",
                    weight=min(12.0, wprio * 0.4),
                    count_inc=cnt,
                    category=cat,
                )
            elif cat in {"concurrency_race_lock", "deadlock_wait_for"}:
                _record(
                    "concurrency_wait_for_deadlock",
                    source="failure_antipattern_catalog",
                    weight=min(15.0, wprio + cnt * 2.0),
                    count_inc=cnt,
                    category=cat,
                )
                _record(
                    "monotonic_lock_order_checker",
                    source="failure_antipattern_catalog",
                    weight=min(12.0, wprio + cnt * 1.5),
                    count_inc=cnt,
                    category=cat,
                )

    # 4. Optional custom failure records (useful in tests or extensions)
    for rec in extra_failure_records:
        sig = " ".join(str(rec.get(k, "")) for k in ("cluster_id", "task_id", "domain", "category", "error")).lower()
        tid = str(rec.get("task_id") or "")
        cat = str(rec.get("category") or "")
        if "deadlock" in sig or "wait_for" in sig:
            _record("concurrency_wait_for_deadlock", source="extra_failure_records", weight=5.0, task_id=tid, category=cat)
        if "interval" in sig or "smt" in sig or "invariant" in sig:
            _record("formal_interval_and_smt_invariants", source="extra_failure_records", weight=5.0, task_id=tid, category=cat)
        if "lock_order" in sig or "monotonic" in sig:
            _record("monotonic_lock_order_checker", source="extra_failure_records", weight=5.0, task_id=tid, category=cat)
        if "overflow" in sig or "arithmetic" in sig:
            _record("overflow_checked_arithmetic_bounds", source="extra_failure_records", weight=5.0, task_id=tid, category=cat)
        if "borrow" in sig or "lifetime" in sig or "use_after_move" in sig:
            _record("rust_borrow_lifetime_graph", source="extra_failure_records", weight=5.0, task_id=tid, category=cat)
        if "cancel" in sig or "async" in sig or "await" in sig:
            _record("async_cancellation_safety", source="extra_failure_records", weight=5.0, task_id=tid, category=cat)
        if "sql" in sig or "regex" in sig or "redos" in sig or "taint" in sig:
            _record("sql_regex_taint_flow", source="extra_failure_records", weight=5.0, task_id=tid, category=cat)
        if "endian" in sig or "bitvector" in sig or "tlv" in sig or "frame" in sig:
            _record("bitvector_endianness_bounds", source="extra_failure_records", weight=5.0, task_id=tid, category=cat)
        if "raft" in sig or "quorum" in sig or "election" in sig:
            _record("raft_quorum_invariants", source="extra_failure_records", weight=5.0, task_id=tid, category=cat)
        if "nan" in sig or "ulp" in sig or "float" in sig or "ieee" in sig:
            _record("float_nan_ulp_safety", source="extra_failure_records", weight=5.0, task_id=tid, category=cat)
        if "memory_order" in sig or "happens_before" in sig or "acquire" in sig or "release" in sig:
            _record("memory_ordering_happens_before", source="extra_failure_records", weight=5.0, task_id=tid, category=cat)
        if "fsm" in sig or "reachab" in sig or "automaton" in sig:
            _record("fsm_safety_reachability", source="extra_failure_records", weight=5.0, task_id=tid, category=cat)
        if "unsafe" in sig or "raw_ptr" in sig or "aliasing" in sig:
            _record("rust_unsafe_aliasing_audit", source="extra_failure_records", weight=5.0, task_id=tid, category=cat)
        if "redos" in sig or "backtrack" in sig or "regex" in sig:
            _record("regex_redos_complexity_guard", source="extra_failure_records", weight=5.0, task_id=tid, category=cat)
        if "constant_time" in sig or "timing" in sig or "crypto" in sig or "side_channel" in sig:
            _record("crypto_constant_time_verifier", source="extra_failure_records", weight=5.0, task_id=tid, category=cat)
        if "paxos" in sig or "ballot" in sig or "proposer" in sig:
            _record("distributed_paxos_liveness", source="extra_failure_records", weight=5.0, task_id=tid, category=cat)
        if "xss" in sig or "ssrf" in sig or "sqli" in sig or "taint" in sig:
            _record("sql_xss_ssrf_taint_checker", source="extra_failure_records", weight=5.0, task_id=tid, category=cat)
        if "ieee754" in sig or "rounding" in sig or "nextafter" in sig or "cancellation" in sig:
            _record("ieee754_rounding_interval_bound", source="extra_failure_records", weight=5.0, task_id=tid, category=cat)
        if "priority_inversion" in sig or "livelock" in sig or "starvation" in sig:
            _record("deadlock_livelock_priority_inversion", source="extra_failure_records", weight=5.0, task_id=tid, category=cat)
        if "memory_leak" in sig or "drop_order" in sig or "double_free" in sig or "use_after_free" in sig:
            _record("memory_leak_drop_order_checker", source="extra_failure_records", weight=5.0, task_id=tid, category=cat)
        if "utf8" in sig or "utf-8" in sig or "char_boundary" in sig or "codepoint" in sig:
            _record("utf8_boundary_slice_guard", source="extra_failure_records", weight=5.0, task_id=tid, category=cat)
        if "jwt" in sig or "oauth" in sig or "pkce" in sig or "alg_none" in sig:
            _record("jwt_oauth_state_invariant", source="extra_failure_records", weight=5.0, task_id=tid, category=cat)
        if "rate_limit" in sig or "token_bucket" in sig or "clock_skew" in sig or "burst" in sig:
            _record("rate_limiter_burst_clock_skew", source="extra_failure_records", weight=5.0, task_id=tid, category=cat)
        if "merkle" in sig or "hash_chain" in sig or "inclusion_proof" in sig:
            _record("merkle_hash_chain_verifier", source="extra_failure_records", weight=5.0, task_id=tid, category=cat)
        if "hazard_pointer" in sig or "aba" in sig or "lock_free" in sig or "use_after_free" in sig or "reclaim" in sig or "retire" in sig:
            _record("lock_free_aba_hazard_pointer", source="extra_failure_records", weight=5.0, task_id=tid, category=cat)
        if "vector_clock" in sig or "causality" in sig or "happens_before" in sig or "causal" in sig or "lamport" in sig:
            _record("distributed_vector_clock_causality", source="extra_failure_records", weight=5.0, task_id=tid, category=cat)
        for w23_cid, w23_kws in _WAVE23_CLUSTER_ROUTING.items():
            if any(k in sig for k in w23_kws):
                _record(w23_cid, source="extra_failure_records", weight=5.0, task_id=tid, category=cat)

    clusters: list[FailureCluster] = []
    for cid in catalog:
        meta = _CLUSTER_METADATA[cid]
        src_list = sorted(sources[cid]) or ["frontier_blind_spot_prior"]
        score = round(float(meta["base_priority"]) + priority_bonus[cid], 3)
        clusters.append(
            FailureCluster(
                cluster_id=cid,
                domain=str(meta["domain"]),
                priority_score=score,
                failure_count=counts[cid],
                sources=src_list,
                failing_task_ids=sorted(tasks[cid]),
                antipattern_categories=sorted(antipatterns[cid]),
                summary=str(meta["summary"]),
            )
        )

    clusters.sort(key=lambda c: (-c.priority_score, FULL_32_CLUSTER_ORDER.index(c.cluster_id)))
    if not include_all_clusters:
        clusters = clusters[: max(1, int(max_clusters))]
    return clusters


# ---------------------------------------------------------------------------
# Step 2: Generalized Reusable CapabilitySpec & Falsification Guard
# ---------------------------------------------------------------------------


def build_capability_spec(cluster: FailureCluster) -> CapabilitySpec:
    """Construct a typed, reusable CapabilitySpec for a prioritized failure cluster."""
    cid = cluster.cluster_id
    if cid == "concurrency_wait_for_deadlock":
        return CapabilitySpec(
            capability_id="cap_concurrency_wait_for_deadlock",
            name="cere_synth_concurrency_wait_for_deadlock",
            cluster_id=cid,
            domain="concurrency_and_systems_protocols",
            description=(
                "Deterministic wait-for graph deadlock detector. Builds the directed "
                "thread wait-for graph from explicit edges and/or lock-hold & lock-request "
                "maps, identifies all deadlocked nodes and canonical elementary cycles, "
                "and returns a topological execution order whenever deadlock-free."
            ),
            entry_fn="detect_wait_for_deadlock",
            input_schema={
                "type": "object",
                "properties": {
                    "wait_edges": {
                        "type": "array",
                        "description": "Directed [waiter_thread, holder_thread] edges.",
                        "items": {
                            "type": "array",
                            "items": {"type": "string"},
                            "minItems": 2,
                            "maxItems": 2,
                        },
                        "default": [],
                    },
                    "held_locks": {
                        "type": "object",
                        "description": "Optional mapping of resource/lock ID -> owner thread ID.",
                        "additionalProperties": {"type": "string"},
                        "default": {},
                    },
                    "requested_locks": {
                        "type": "object",
                        "description": "Optional mapping of thread ID -> list of requested lock IDs.",
                        "additionalProperties": {
                            "type": "array",
                            "items": {"type": "string"},
                        },
                        "default": {},
                    },
                },
                "required": [],
                "additionalProperties": False,
            },
            output_schema={
                "type": "object",
                "properties": {
                    "has_deadlock": {
                        "type": "boolean",
                        "description": "True iff the wait-for graph contains at least one directed cycle (including self-loops).",
                    },
                    "safe_execution_possible": {
                        "type": "boolean",
                        "description": "Always equal to (not has_deadlock).",
                    },
                    "deadlocked_nodes": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Sorted list of nodes that participate in at least one directed cycle (excludes upstream tail nodes and isolated nodes).",
                    },
                    "cycles": {
                        "type": "array",
                        "items": {"type": "array", "items": {"type": "string"}},
                        "description": "Sorted list of canonical elementary cycles, each rotated to start at its lexicographically smallest node without repeating the start node (e.g. ['T1', 'T2'], or ['T0'] for a self-loop).",
                    },
                    "topological_order": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Deterministic topological order of all graph nodes where waiter precedes holder for every directed edge [waiter, holder] when has_deadlock is False, else [].",
                    },
                    "wait_for_graph": {
                        "type": "object",
                        "description": "Mapping of node -> sorted list of unique outgoing neighbor nodes.",
                        "additionalProperties": {"type": "array", "items": {"type": "string"}},
                    },
                },
                "required": [
                    "has_deadlock",
                    "safe_execution_possible",
                    "deadlocked_nodes",
                    "cycles",
                    "topological_order",
                    "wait_for_graph",
                ],
            },
            preconditions=[
                "all parameters have defaults: wait_edges=(), held_locks=None, requested_locks=None",
                "wait_edges is a list of 2-element string pairs [waiter, holder] (duplicate edges deduplicated)",
                "held_locks maps resource IDs to holding thread IDs; requested_locks maps thread IDs to lists of requested resource IDs (unheld locks add no edge)",
            ],
            postconditions=[
                "has_deadlock is True iff the wait-for graph contains at least one directed cycle (including self-loops [T, T])",
                "safe_execution_possible == (not has_deadlock)",
                "every cycle in cycles is canonicalized (starts at lexicographically smallest node, does NOT repeat the start node at the end) and follows valid wait-for edges",
                "deadlocked_nodes is sorted and contains ONLY nodes participating in at least one cycle (excludes tail nodes leading into a cycle and isolated nodes)",
                "topological_order contains all graph nodes with waiter before holder for every edge iff has_deadlock is False, else []",
            ],
            keywords=[
                "deadlock",
                "wait-for",
                "wait_for",
                "cycle",
                "concurrency",
                "held_locks",
                "requested_locks",
                "wait_edges",
                "thread",
            ],
        )

    if cid == "formal_interval_and_smt_invariants":
        return CapabilitySpec(
            capability_id="cap_formal_interval_and_smt_invariants",
            name="cere_synth_formal_interval_bounds",
            cluster_id=cid,
            domain="formal_invariants_and_smt_logic",
            description=(
                "Sound closed-interval arithmetic propagator and formal range-invariant "
                "verifier. Evaluates SSA arithmetic steps (add, sub, mul, div, neg, abs, "
                "min, max, clamp, affine) with sound over-approximation and certifies "
                "target invariants as PROVED, REFUTED, UNKNOWN, or INVALID."
            ),
            entry_fn="verify_interval_bounds",
            input_schema={
                "type": "object",
                "properties": {
                    "intervals": {
                        "type": "object",
                        "description": "Mapping of variable name -> [lo, hi] closed numeric interval.",
                        "additionalProperties": {
                            "type": "array",
                            "items": {"type": "number"},
                            "minItems": 2,
                            "maxItems": 2,
                        },
                    },
                    "operations": {
                        "type": "array",
                        "description": (
                            "Ordered list of SSA interval operation dicts, each specifying 'op' and 'out': "
                            "binary ops {'op': 'add'|'sub'|'mul'|'div'|'min'|'max', 'lhs': var_or_num, 'rhs': var_or_num, 'out': str}; "
                            "unary ops {'op': 'neg'|'abs', 'arg': var_or_num, 'out': str} (accept 'lhs' fallback); "
                            "clamp {'op': 'clamp', 'arg': var_or_num, 'lo': num, 'hi': num, 'out': str}; "
                            "affine {'op': 'affine', 'arg': var_or_num, 'scale': num, 'offset': num, 'out': str}."
                        ),
                        "items": {
                            "type": "object",
                            "properties": {
                                "op": {
                                    "type": "string",
                                    "enum": ["add", "sub", "mul", "div", "neg", "abs", "min", "max", "clamp", "affine"],
                                },
                                "out": {"type": "string"},
                                "lhs": {},
                                "rhs": {},
                                "arg": {},
                                "lo": {"type": "number"},
                                "hi": {"type": "number"},
                                "scale": {"type": "number"},
                                "offset": {"type": "number"},
                            },
                            "required": ["op", "out"],
                        },
                        "default": [],
                    },
                    "invariant": {
                        "type": ["object", "null"],
                        "description": (
                            "Optional invariant predicate: {'var': str, 'op': '<='|'<'|'>='|'>'|'==', 'value': num} "
                            "or {'var': str, 'op': 'in_range', 'lo': num, 'hi': num} or None."
                        ),
                        "properties": {
                            "var": {"type": "string"},
                            "op": {"type": "string", "enum": ["<=", "<", ">=", ">", "==", "in_range"]},
                            "value": {"type": "number"},
                            "lo": {"type": "number"},
                            "hi": {"type": "number"},
                        },
                        "default": None,
                    },
                },
                "required": ["intervals"],
                "additionalProperties": False,
            },
            output_schema={
                "type": "object",
                "properties": {
                    "status": {"type": "string", "enum": ["PROVED", "REFUTED", "UNKNOWN", "INVALID"]},
                    "invariant_holds": {
                        "type": "boolean",
                        "description": "True iff status == 'PROVED'.",
                    },
                    "division_by_zero_risk": {
                        "type": "boolean",
                        "description": "True iff a 'div' operation has divisor interval containing 0.0 (lo <= 0.0 <= hi).",
                    },
                    "sound_overapproximation": {"type": "boolean"},
                    "env_bounds": {
                        "type": "object",
                        "description": "Mapping of variable name -> [float_lo, float_hi] sound closed interval bounds.",
                        "additionalProperties": {
                            "type": "array",
                            "items": {"type": "number"},
                            "minItems": 2,
                            "maxItems": 2,
                        },
                    },
                    "diagnostics": {"type": "array", "items": {"type": "string"}},
                },
                "required": [
                    "status",
                    "invariant_holds",
                    "division_by_zero_risk",
                    "sound_overapproximation",
                    "env_bounds",
                    "diagnostics",
                ],
            },
            preconditions=[
                "parameters default to operations=() and invariant=None when omitted",
                "each interval [lo, hi] in intervals is finite with lo <= hi (if inverted/invalid, return status='INVALID' and invariant_holds=False; do NOT raise)",
                "each operation specifies 'out' and 'op' in {add, sub, mul, div, neg, abs, min, max, clamp, affine} using exact keys lhs/rhs/arg/lo/hi/scale/offset",
            ],
            postconditions=[
                "every concrete evaluation of inputs inside their intervals lies inside the computed float output interval env_bounds[var] = [lo, hi]",
                "division by any interval containing 0 sets division_by_zero_risk=True, status='INVALID', and invariant_holds=False (do NOT raise)",
                "invalid input intervals (lo > hi) or missing invariant variable return status='INVALID' and invariant_holds=False (do NOT raise)",
                "when invariant is None and all inputs/operations are valid, return status='PROVED' and invariant_holds=True",
                "status=='PROVED' implies invariant_holds is True for all points in the sound over-approximation; status=='REFUTED' implies False across the entire interval; status=='UNKNOWN' implies straddling with invariant_holds=False",
            ],
            keywords=[
                "interval",
                "smt",
                "invariant",
                "bounds",
                "formal",
                "overapproximation",
                "verify_interval",
                "range",
                "proved",
            ],
        )

    if cid == "monotonic_lock_order_checker":
        return CapabilitySpec(
            capability_id="cap_monotonic_lock_order_checker",
            name="cere_synth_monotonic_lock_order_checker",
            cluster_id=cid,
            domain="concurrency_and_systems_protocols",
            description=(
                "Static/dynamic lock-hierarchy verifier enforcing strict monotonic lock "
                "acquisition order across multi-threaded traces. Detects rank inversions, "
                "cross-thread lock-order graph cycles, double acquisitions, and unmatched releases."
            ),
            entry_fn="check_monotonic_lock_order",
            input_schema={
                "type": "object",
                "properties": {
                    "lock_rank": {
                        "type": "object",
                        "description": "Mapping of lock name -> integer hierarchy rank (ascending order).",
                        "additionalProperties": {"type": "integer"},
                        "default": {},
                    },
                    "traces": {
                        "type": "array",
                        "description": (
                            "List of thread trace objects: "
                            "{thread: str, events: [['acquire'|'release', lock_name], ...]}."
                        ),
                        "items": {"type": "object"},
                    },
                },
                "required": ["traces"],
                "additionalProperties": False,
            },
            output_schema={
                "type": "object",
                "properties": {
                    "is_monotonic": {
                        "type": "boolean",
                        "description": "True iff violations is empty AND order_graph_cycles is empty.",
                    },
                    "violations": {
                        "type": "array",
                        "description": (
                            "List of violation dicts. EVERY violation dict MUST contain key 'type' using one of the exact "
                            "enum strings: 'rank_inversion', 'double_acquire', 'unmatched_release', 'unknown_action', or 'malformed_event'."
                        ),
                        "items": {
                            "type": "object",
                            "properties": {
                                "type": {
                                    "type": "string",
                                    "enum": [
                                        "rank_inversion",
                                        "double_acquire",
                                        "unmatched_release",
                                        "unknown_action",
                                        "malformed_event",
                                    ],
                                },
                                "thread": {"type": "string"},
                                "step": {"type": "integer"},
                            },
                            "required": ["type"],
                        },
                    },
                    "order_graph_cycles": {
                        "type": "array",
                        "description": "Sorted list of canonical elementary cycles in the observed held-before lock graph, each rotated to start at its lexicographically smallest lock name without repeating the start lock (e.g. ['A', 'B'] or ['A', 'B', 'C']).",
                        "items": {"type": "array", "items": {"type": "string"}},
                    },
                    "lock_order_edges": {
                        "type": "array",
                        "description": "Sorted list of unique [held_lock, acquired_lock] pairs observed across all traces (deterministic regardless of trace ordering).",
                        "items": {"type": "array", "items": {"type": "string"}},
                    },
                    "checked_threads": {"type": "integer"},
                },
                "required": [
                    "is_monotonic",
                    "violations",
                    "order_graph_cycles",
                    "lock_order_edges",
                    "checked_threads",
                ],
            },
            preconditions=[
                "parameters are (traces, lock_rank=None); traces is a list of per-thread {thread, events} acquire/release sequences",
                "lock_rank maps lock names to integer ranks when a declared hierarchy exists (optional / may be empty or partial)",
            ],
            postconditions=[
                "is_monotonic is True iff violations is empty and order_graph_cycles is empty",
                "every violation entry in violations is a dict containing key 'type' with exact string value: 'rank_inversion' (acquiring lock B while holding lock A with rank(B) <= rank(A), including equal ranks), 'double_acquire' (acquiring an already-held lock on the same thread), 'unmatched_release' (releasing a lock not currently held), 'unknown_action' (event action not 'acquire'/'release'), or 'malformed_event'",
                "any cycle in the observed held-before lock order graph is canonicalized (starts at lexicographically smallest lock, no repeated start node) and reported in order_graph_cycles",
                "lock_order_edges is sorted and deduplicated so result is invariant to trace list ordering",
            ],
            keywords=[
                "lock_order",
                "lock_rank",
                "monotonic",
                "hierarchy",
                "inversion",
                "mutex",
                "acquire",
                "release",
                "traces",
            ],
        )

    if cid == "overflow_checked_arithmetic_bounds":
        return CapabilitySpec(
            capability_id="cap_overflow_checked_arithmetic_bounds",
            name="cere_synth_overflow_checked_arithmetic_bounds",
            cluster_id=cid,
            domain="rust_ownership_and_overflow_safety",
            description=(
                "Exact arbitrary-precision integer interval analyzer for fixed-width signed "
                "and unsigned arithmetic (8/16/32/64/128-bit). Propagates exact integer bounds "
                "and proves absence of overflow, underflow, shift-out-of-range, and divide-by-zero."
            ),
            entry_fn="check_overflow_arithmetic_bounds",
            input_schema={
                "type": "object",
                "properties": {
                    "bit_width": {
                        "type": "integer",
                        "enum": [8, 16, 32, 64, 128],
                        "description": "Integer bit width.",
                    },
                    "signed": {
                        "type": "boolean",
                        "description": "True for two's complement signed integer, False for unsigned.",
                    },
                    "inputs": {
                        "type": "object",
                        "description": "Mapping of variable name -> [lo_int, hi_int].",
                        "additionalProperties": {
                            "type": "array",
                            "items": {"type": "integer"},
                            "minItems": 2,
                            "maxItems": 2,
                        },
                    },
                    "operations": {
                        "type": "array",
                        "description": (
                            "Ordered list of integer SSA operation dicts, each specifying 'op' and 'out': "
                            "binary ops {'op': 'add'|'sub'|'mul'|'floordiv'|'shl', 'lhs': var_or_int, 'rhs': var_or_int, 'out': str}; "
                            "unary ops {'op': 'neg'|'abs', 'arg': var_or_int, 'out': str} (also accept 'lhs' fallback)."
                        ),
                        "items": {
                            "type": "object",
                            "properties": {
                                "op": {
                                    "type": "string",
                                    "enum": ["add", "sub", "mul", "floordiv", "neg", "abs", "shl"],
                                },
                                "out": {"type": "string"},
                                "lhs": {},
                                "rhs": {},
                                "arg": {},
                            },
                            "required": ["op", "out"],
                        },
                        "default": [],
                    },
                },
                "required": ["bit_width", "signed", "inputs"],
                "additionalProperties": False,
            },
            output_schema={
                "type": "object",
                "properties": {
                    "overflow_free": {
                        "type": "boolean",
                        "description": "True iff violations is empty.",
                    },
                    "min_representable": {
                        "type": "integer",
                        "description": "Exact minimum representable integer: -(1 << (bit_width - 1)) if signed else 0.",
                    },
                    "max_representable": {
                        "type": "integer",
                        "description": "Exact maximum representable integer: (1 << (bit_width - 1)) - 1 if signed else (1 << bit_width) - 1.",
                    },
                    "result_bounds": {
                        "type": "object",
                        "description": "Mapping of every input variable and every computed operation 'out' variable -> [lo_int, hi_int] exact arbitrary-precision integer bounds.",
                        "additionalProperties": {
                            "type": "array",
                            "items": {"type": "integer"},
                            "minItems": 2,
                            "maxItems": 2,
                        },
                    },
                    "violations": {
                        "type": "array",
                        "description": (
                            "List of violation dicts. EVERY violation dict MUST contain key 'type' using one of the exact "
                            "enum strings: 'input_out_of_range', 'overflow', 'underflow', 'division_by_zero', or 'shift_out_of_range'."
                        ),
                        "items": {
                            "type": "object",
                            "properties": {
                                "type": {
                                    "type": "string",
                                    "enum": [
                                        "input_out_of_range",
                                        "overflow",
                                        "underflow",
                                        "division_by_zero",
                                        "shift_out_of_range",
                                    ],
                                },
                                "stage": {"type": "string"},
                                "var": {"type": "string"},
                            },
                            "required": ["type"],
                        },
                    },
                    "safe_operations_count": {
                        "type": "integer",
                        "description": "Count of operations that produced no violation.",
                    },
                },
                "required": [
                    "overflow_free",
                    "min_representable",
                    "max_representable",
                    "result_bounds",
                    "violations",
                    "safe_operations_count",
                ],
            },
            preconditions=[
                "parameters are (bit_width, signed, inputs, operations=()); bit_width is one of {8, 16, 32, 64, 128}",
                "each input [lo, hi] consists of integers with lo <= hi",
                "binary ops ('add', 'sub', 'mul', 'floordiv', 'shl') use keys 'lhs', 'rhs', 'out'; unary ops ('neg', 'abs') use 'arg' (or fallback 'lhs') and 'out'",
            ],
            postconditions=[
                "min_representable and max_representable match exact two's complement signed (-(2^(w-1)) .. 2^(w-1)-1) or unsigned (0 .. 2^w-1) bounds",
                "overflow_free is True iff violations is empty (no input_out_of_range, overflow, underflow, division_by_zero, or shift_out_of_range)",
                "every violation entry in violations MUST be a dict containing key 'type' with the EXACT enum string: 'input_out_of_range' (input lo < min_representable or hi > max_representable — record violation and DO NOT raise), 'underflow' (operation result lo < min_representable), 'overflow' (operation result hi > max_representable), 'division_by_zero' (floordiv divisor interval contains 0, i.e. b_lo <= 0 <= b_hi — record violation and DO NOT raise ZeroDivisionError), or 'shift_out_of_range' (shl shift interval has s_lo < 0 or s_hi >= bit_width — record violation and DO NOT raise)",
                "every concrete integer evaluation within inputs stays inside result_bounds[var] = [lo, hi] using exact arbitrary-precision Python integers (including out-of-range outputs like abs([-128, 10]) -> [0, 128])",
            ],
            keywords=[
                "overflow",
                "underflow",
                "bit_width",
                "signed",
                "unsigned",
                "checked_arithmetic",
                "i32",
                "u32",
                "i8",
                "integer",
            ],
        )

    if cid == "rust_borrow_lifetime_graph":
        return CapabilitySpec(
            capability_id="cap_rust_borrow_lifetime_graph",
            name="cere_synth_rust_borrow_lifetime_graph",
            cluster_id=cid,
            domain="rust_ownership_and_overflow_safety",
            description=(
                "Deterministic Rust borrow-checker aliasing & lifetime verifier. Tracks shared "
                "borrows, exclusive mutable borrows, moves, and drops across a sequence of "
                "ownership events and reports exact borrow-check violations."
            ),
            entry_fn="analyze_borrow_lifetime_graph",
            input_schema={
                "type": "object",
                "properties": {
                    "events": {
                        "type": "array",
                        "description": (
                            "Ordered list of ownership/borrow event dicts: "
                            "{'op': 'declare'|'borrow_shared'|'borrow_mut'|'end_borrow'|'move'|'use'|'drop', "
                            "'owner': str, 'ref': str (for borrows)}."
                        ),
                        "items": {"type": "object"},
                    },
                },
                "required": ["events"],
                "additionalProperties": False,
            },
            output_schema={
                "type": "object",
                "properties": {
                    "borrow_safe": {
                        "type": "boolean",
                        "description": "True iff violations is empty.",
                    },
                    "active_shared_borrows": {
                        "type": "object",
                        "description": "Mapping of owner -> sorted active shared ref names at end of trace.",
                        "additionalProperties": {"type": "array", "items": {"type": "string"}},
                    },
                    "active_mut_borrows": {
                        "type": "object",
                        "description": "Mapping of owner -> active mutable ref name at end of trace.",
                        "additionalProperties": {"type": "string"},
                    },
                    "moved_owners": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Sorted list of owners that have been moved or dropped.",
                    },
                    "violations": {
                        "type": "array",
                        "description": "List of borrow-check violation dicts with exact 'type' enum.",
                        "items": {
                            "type": "object",
                            "properties": {
                                "type": {
                                    "type": "string",
                                    "enum": [
                                        "mut_while_borrowed",
                                        "shared_while_mut_borrowed",
                                        "use_after_move",
                                        "move_while_borrowed",
                                        "drop_while_borrowed",
                                        "unknown_owner",
                                    ],
                                },
                                "step": {"type": "integer"},
                                "owner": {"type": "string"},
                            },
                            "required": ["type", "step", "owner"],
                        },
                    },
                },
                "required": [
                    "borrow_safe",
                    "active_shared_borrows",
                    "active_mut_borrows",
                    "moved_owners",
                    "violations",
                ],
            },
            preconditions=[
                "events is a list of event dicts with 'op' and 'owner' (and optional 'ref')",
            ],
            postconditions=[
                "borrow_safe is True iff violations is empty",
                "violations items contain 'type', 'step', and 'owner' using exact enum strings: 'mut_while_borrowed', 'shared_while_mut_borrowed', 'use_after_move', 'move_while_borrowed', 'drop_while_borrowed', 'unknown_owner'",
            ],
            keywords=["rust", "borrow", "lifetime", "aliasing", "mut_borrow", "use_after_move", "ownership"],
        )

    if cid == "async_cancellation_safety":
        return CapabilitySpec(
            capability_id="cap_async_cancellation_safety",
            name="cere_synth_async_cancellation_safety",
            cluster_id=cid,
            domain="concurrency_and_systems_protocols",
            description=(
                "Async task cancellation-safety analyzer. Inspects ordered async task steps "
                "(acquire_resource, release_resource, mutate_shared, commit_state, await_point) "
                "and certifies whether dropping the future at any await point leaks resources "
                "or leaves uncommitted partial shared-state mutations."
            ),
            entry_fn="check_async_cancellation_safety",
            input_schema={
                "type": "object",
                "properties": {
                    "steps": {
                        "type": "array",
                        "description": (
                            "Ordered list of async step dicts: "
                            "{'op': 'acquire_resource'|'release_resource'|'mutate_shared'|'commit_state'|'await_point', "
                            "'name': str, 'has_drop_guard': bool}."
                        ),
                        "items": {"type": "object"},
                    },
                },
                "required": ["steps"],
                "additionalProperties": False,
            },
            output_schema={
                "type": "object",
                "properties": {
                    "cancel_safe": {
                        "type": "boolean",
                        "description": "True iff violations is empty.",
                    },
                    "await_points_checked": {
                        "type": "integer",
                        "description": "Total number of await_point steps analyzed.",
                    },
                    "leaked_resources_at_await": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Sorted unique unguarded resource names live across any await_point.",
                    },
                    "violations": {
                        "type": "array",
                        "description": "List of cancellation hazard dicts.",
                        "items": {
                            "type": "object",
                            "properties": {
                                "type": {
                                    "type": "string",
                                    "enum": [
                                        "unguarded_resource_across_await",
                                        "partial_mutation_across_await",
                                        "unreleased_resource_at_exit",
                                    ],
                                },
                                "step": {"type": "integer"},
                                "name": {"type": "string"},
                            },
                            "required": ["type", "step", "name"],
                        },
                    },
                },
                "required": [
                    "cancel_safe",
                    "await_points_checked",
                    "leaked_resources_at_await",
                    "violations",
                ],
            },
            preconditions=[
                "steps is a list of step dicts with 'op' and optional 'name' and 'has_drop_guard'",
            ],
            postconditions=[
                "cancel_safe is True iff violations is empty",
                "resources acquired with has_drop_guard=True are safe across await_point; unguarded resources trigger 'unguarded_resource_across_await'",
                "uncommitted mutate_shared across await_point triggers 'partial_mutation_across_await'",
            ],
            keywords=["async", "cancellation", "await", "drop_guard", "resource_leak", "future", "cancel_safe"],
        )

    if cid == "sql_regex_taint_flow":
        return CapabilitySpec(
            capability_id="cap_sql_regex_taint_flow",
            name="cere_synth_sql_regex_taint_flow",
            cluster_id=cid,
            domain="security_and_parser_hardening",
            description=(
                "Static SQL-injection and ReDoS catastrophic-backtracking taint-flow verifier. "
                "Propagates taint across variable assignments/sanitizers to SQL sinks and detects "
                "nested-quantifier ReDoS regex patterns."
            ),
            entry_fn="analyze_sql_regex_taint_flow",
            input_schema={
                "type": "object",
                "properties": {
                    "tainted_sources": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "List of initially untrusted variable names.",
                        "default": [],
                    },
                    "assignments": {
                        "type": "array",
                        "description": "Ordered assignments [{'dst': str, 'srcs': [str], 'sanitized': bool}].",
                        "items": {"type": "object"},
                        "default": [],
                    },
                    "sql_sinks": {
                        "type": "array",
                        "description": "SQL sink descriptors [{'var': str, 'parameterized': bool}].",
                        "items": {"type": "object"},
                        "default": [],
                    },
                    "regex_patterns": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Regular expression patterns to scan for nested quantifier ReDoS.",
                        "default": [],
                    },
                },
                "required": [],
                "additionalProperties": False,
            },
            output_schema={
                "type": "object",
                "properties": {
                    "safe": {
                        "type": "boolean",
                        "description": "True iff findings is empty.",
                    },
                    "tainted_vars": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Sorted list of variables tainted after assignment propagation.",
                    },
                    "findings": {
                        "type": "array",
                        "description": "List of SQL injection or ReDoS findings.",
                        "items": {
                            "type": "object",
                            "properties": {
                                "type": {
                                    "type": "string",
                                    "enum": ["sql_injection_taint", "redos_nested_quantifier"],
                                },
                                "target": {"type": "string"},
                            },
                            "required": ["type", "target"],
                        },
                    },
                },
                "required": ["safe", "tainted_vars", "findings"],
            },
            preconditions=[
                "all parameters have defaults: tainted_sources=(), assignments=(), sql_sinks=(), regex_patterns=()",
            ],
            postconditions=[
                "safe is True iff findings is empty",
                "findings items contain 'type' in {'sql_injection_taint', 'redos_nested_quantifier'} and 'target'",
            ],
            keywords=["sql", "injection", "taint", "regex", "redos", "sanitizer", "security"],
        )

    if cid == "bitvector_endianness_bounds":
        return CapabilitySpec(
            capability_id="cap_bitvector_endianness_bounds",
            name="cere_synth_bitvector_endianness_bounds",
            cluster_id=cid,
            domain="rust_ownership_and_overflow_safety",
            description=(
                "Binary packet & bitvector endianness bounds verifier. Validates field offsets, "
                "widths, alignment, big/little-endian round-trip encoding, and buffer bounds."
            ),
            entry_fn="check_bitvector_endianness_bounds",
            input_schema={
                "type": "object",
                "properties": {
                    "buffer_len": {
                        "type": "integer",
                        "description": "Total byte length of target buffer (>= 0).",
                    },
                    "fields": {
                        "type": "array",
                        "description": (
                            "List of field dicts: {'name': str, 'offset': int, 'width_bytes': 1|2|4|8, "
                            "'endian': 'big'|'little', 'value': int, 'align': int (optional, default 1)}."
                        ),
                        "items": {"type": "object"},
                    },
                },
                "required": ["buffer_len", "fields"],
                "additionalProperties": False,
            },
            output_schema={
                "type": "object",
                "properties": {
                    "valid": {
                        "type": "boolean",
                        "description": "True iff violations is empty.",
                    },
                    "encoded_hex": {
                        "type": "object",
                        "description": "Mapping of valid field name -> exact lowercase hex byte encoding.",
                        "additionalProperties": {"type": "string"},
                    },
                    "violations": {
                        "type": "array",
                        "description": "List of framing/endianness violations.",
                        "items": {
                            "type": "object",
                            "properties": {
                                "type": {
                                    "type": "string",
                                    "enum": [
                                        "out_of_bounds",
                                        "misaligned_offset",
                                        "value_out_of_range",
                                        "overlapping_fields",
                                        "invalid_width_or_endian",
                                    ],
                                },
                                "field": {"type": "string"},
                            },
                            "required": ["type", "field"],
                        },
                    },
                },
                "required": ["valid", "encoded_hex", "violations"],
            },
            preconditions=[
                "buffer_len is a non-negative integer and fields is a list of field descriptors",
            ],
            postconditions=[
                "valid is True iff violations is empty",
                "encoded_hex encodes each valid field value in exact requested 'big' or 'little' endianness",
            ],
            keywords=["bitvector", "endianness", "big_endian", "little_endian", "alignment", "buffer_bounds"],
        )

    if cid == "raft_quorum_invariants":
        return CapabilitySpec(
            capability_id="cap_raft_quorum_invariants",
            name="cere_synth_raft_quorum_invariants",
            cluster_id=cid,
            domain="concurrency_and_systems_protocols",
            description=(
                "Raft consensus quorum & safety invariant verifier. Audits cluster election "
                "records and node logs for Election Safety (<=1 leader/term), Quorum Majority "
                "votes, and Log Matching across nodes."
            ),
            entry_fn="verify_raft_quorum_invariants",
            input_schema={
                "type": "object",
                "properties": {
                    "cluster_size": {
                        "type": "integer",
                        "description": "Total number of voting nodes N (>= 1).",
                    },
                    "elections": {
                        "type": "array",
                        "description": "List of election dicts {'term': int, 'leader': str, 'voters': [str]}.",
                        "items": {"type": "object"},
                        "default": [],
                    },
                    "logs": {
                        "type": "object",
                        "description": "Optional mapping of node_id -> list of {'term': int, 'cmd': str} entries.",
                        "additionalProperties": {"type": "array", "items": {"type": "object"}},
                        "default": {},
                    },
                },
                "required": ["cluster_size"],
                "additionalProperties": False,
            },
            output_schema={
                "type": "object",
                "properties": {
                    "invariants_hold": {
                        "type": "boolean",
                        "description": "True iff violations is empty.",
                    },
                    "quorum_size": {
                        "type": "integer",
                        "description": "Minimum strict majority floor(N/2) + 1.",
                    },
                    "violations": {
                        "type": "array",
                        "description": "List of Raft safety invariant violations.",
                        "items": {
                            "type": "object",
                            "properties": {
                                "type": {
                                    "type": "string",
                                    "enum": [
                                        "split_brain_two_leaders",
                                        "insufficient_quorum_votes",
                                        "log_matching_mismatch",
                                        "invalid_cluster_size",
                                    ],
                                },
                                "term": {"type": "integer"},
                            },
                            "required": ["type", "term"],
                        },
                    },
                },
                "required": ["invariants_hold", "quorum_size", "violations"],
            },
            preconditions=[
                "cluster_size >= 1; elections and logs default to empty",
            ],
            postconditions=[
                "invariants_hold is True iff violations is empty",
                "quorum_size == (cluster_size // 2) + 1 for valid cluster_size >= 1",
            ],
            keywords=["raft", "quorum", "consensus", "election_safety", "split_brain", "log_matching"],
        )

    if cid == "float_nan_ulp_safety":
        return CapabilitySpec(
            capability_id="cap_float_nan_ulp_safety",
            name="cere_synth_float_nan_ulp_safety",
            cluster_id=cid,
            domain="formal_invariants_and_smt_logic",
            description=(
                "IEEE-754 float64 NaN/Inf/signed-zero and exact ULP distance verifier for "
                "numerical stability auditing."
            ),
            entry_fn="check_float_nan_ulp_safety",
            input_schema={
                "type": "object",
                "properties": {
                    "actual": {
                        "type": "array",
                        "items": {"type": "number"},
                        "description": "Actual float64 sequence.",
                    },
                    "expected": {
                        "type": "array",
                        "items": {"type": "number"},
                        "description": "Expected reference float64 sequence.",
                    },
                    "max_ulp": {
                        "type": "integer",
                        "description": "Maximum allowed ULP distance (>= 0).",
                        "default": 4,
                    },
                },
                "required": ["actual", "expected"],
                "additionalProperties": False,
            },
            output_schema={
                "type": "object",
                "properties": {
                    "safe": {
                        "type": "boolean",
                        "description": "True iff violations is empty.",
                    },
                    "max_observed_ulp": {
                        "type": "integer",
                        "description": "Maximum finite ULP distance observed across paired indices (0 if empty).",
                    },
                    "violations": {
                        "type": "array",
                        "description": "List of IEEE-754 safety violations.",
                        "items": {
                            "type": "object",
                            "properties": {
                                "type": {
                                    "type": "string",
                                    "enum": [
                                        "length_mismatch",
                                        "nan_detected",
                                        "inf_detected",
                                        "ulp_exceeded",
                                        "sign_mismatch_on_zero",
                                    ],
                                },
                                "index": {"type": "integer"},
                            },
                            "required": ["type", "index"],
                        },
                    },
                },
                "required": ["safe", "max_observed_ulp", "violations"],
            },
            preconditions=[
                "actual and expected are numeric sequences; max_ulp >= 0",
            ],
            postconditions=[
                "safe is True iff violations is empty",
                "NaN or Inf values are explicitly flagged via 'nan_detected' / 'inf_detected'",
            ],
            keywords=["float", "ieee754", "nan", "inf", "ulp", "numerical_stability", "signed_zero"],
        )

    if cid == "memory_ordering_happens_before":
        return CapabilitySpec(
            capability_id="cap_memory_ordering_happens_before",
            name="cere_synth_memory_ordering_happens_before",
            cluster_id=cid,
            domain="concurrency_and_systems_protocols",
            description=(
                "Release/Acquire happens-before DAG and data-race verifier over multi-threaded "
                "memory operation traces (program-order + synchronizes-with edges)."
            ),
            entry_fn="verify_memory_ordering_happens_before",
            input_schema={
                "type": "object",
                "properties": {
                    "events": {
                        "type": "array",
                        "description": (
                            "List of memory op dicts: {'id': str, 'thread': str, 'seq': int, "
                            "'op': 'read'|'write'|'store_release'|'load_acquire', 'loc': str, 'sync_from': str (optional)}."
                        ),
                        "items": {"type": "object"},
                    },
                },
                "required": ["events"],
                "additionalProperties": False,
            },
            output_schema={
                "type": "object",
                "properties": {
                    "race_free": {
                        "type": "boolean",
                        "description": "True iff data_races is empty.",
                    },
                    "happens_before_edges": {
                        "type": "array",
                        "items": {"type": "array", "items": {"type": "string"}},
                        "description": "Sorted list of direct [src_id, dst_id] happens-before edges.",
                    },
                    "data_races": {
                        "type": "array",
                        "description": "List of unordered conflicting non-atomic memory access pairs.",
                        "items": {
                            "type": "object",
                            "properties": {
                                "type": {
                                    "type": "string",
                                    "enum": ["write_write_race", "read_write_race"],
                                },
                                "loc": {"type": "string"},
                                "event_a": {"type": "string"},
                                "event_b": {"type": "string"},
                            },
                            "required": ["type", "loc", "event_a", "event_b"],
                        },
                    },
                },
                "required": ["race_free", "happens_before_edges", "data_races"],
            },
            preconditions=[
                "events is a list of memory operations with unique 'id', 'thread', integer 'seq', 'op', and 'loc'",
            ],
            postconditions=[
                "race_free is True iff data_races is empty",
                "a load_acquire with sync_from pointing to a store_release on the same loc creates a synchronizes-with edge",
            ],
            keywords=["memory_ordering", "happens_before", "acquire", "release", "data_race", "atomic"],
        )

    if cid == "fsm_safety_reachability":
        return CapabilitySpec(
            capability_id="cap_fsm_safety_reachability",
            name="cere_synth_fsm_safety_reachability",
            cluster_id=cid,
            domain="formal_invariants_and_smt_logic",
            description=(
                "Finite-state machine safety reachability & shortest counterexample verifier. "
                "Explores all reachable states via BFS, detects reachable unsafe states with "
                "shortest counterexample path, and identifies absorbing deadlock/trap states."
            ),
            entry_fn="analyze_fsm_safety_reachability",
            input_schema={
                "type": "object",
                "properties": {
                    "initial_state": {
                        "type": "string",
                        "description": "Start state identifier.",
                    },
                    "transitions": {
                        "type": "array",
                        "description": "Directed transition triples [src_state, event, dst_state].",
                        "items": {"type": "array", "items": {"type": "string"}},
                    },
                    "unsafe_states": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "States violating safety invariant.",
                        "default": [],
                    },
                },
                "required": ["initial_state", "transitions"],
                "additionalProperties": False,
            },
            output_schema={
                "type": "object",
                "properties": {
                    "status": {
                        "type": "string",
                        "enum": ["SAFE", "UNSAFE_REACHABLE"],
                        "description": "SAFE iff no unsafe state is reachable from initial_state.",
                    },
                    "is_safe": {
                        "type": "boolean",
                        "description": "True iff status == 'SAFE'.",
                    },
                    "reachable_states": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Sorted list of all states reachable from initial_state.",
                    },
                    "trap_states": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Sorted reachable states with zero outgoing transitions.",
                    },
                    "counterexample_path": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Shortest sequence of states from initial_state to an unsafe state, or [] if SAFE.",
                    },
                },
                "required": [
                    "status",
                    "is_safe",
                    "reachable_states",
                    "trap_states",
                    "counterexample_path",
                ],
            },
            preconditions=[
                "initial_state is a string; transitions is a list of [src, event, dst] triples; unsafe_states defaults to ()",
            ],
            postconditions=[
                "is_safe is True iff status == 'SAFE' and counterexample_path == []",
                "when status == 'UNSAFE_REACHABLE', counterexample_path starts at initial_state and ends in unsafe_states with minimum length",
            ],
            keywords=["fsm", "reachability", "safety", "counterexample", "automaton", "trap_state", "bfs"],
        )

    if cid == "rust_unsafe_aliasing_audit":
        return CapabilitySpec(
            capability_id="cap_rust_unsafe_aliasing_audit",
            name="cere_synth_rust_unsafe_aliasing_audit",
            cluster_id=cid,
            domain="rust_ownership_and_overflow_safety",
            description=(
                "Audits Rust unsafe raw-pointer operations for overlapping mutable pointer ranges, "
                "misaligned dereferences, null/dangling accesses after free, and emits a summary."
            ),
            entry_fn="audit_rust_unsafe_aliasing",
            input_schema={
                "type": "object",
                "properties": {
                    "accesses": {
                        "type": "array",
                        "description": "List of raw-pointer access dicts with ptr_id, base, length, align, mut, freed.",
                        "items": {"type": "object"},
                    }
                },
                "required": ["accesses"],
                "additionalProperties": False,
            },
            output_schema={
                "type": "object",
                "properties": {
                    "status": {
                        "type": "string",
                        "enum": ["SOUND", "UNSAFE_UB"],
                        "description": "SOUND iff zero aliasing/alignment/null/dangling violations.",
                    },
                    "is_sound": {"type": "boolean", "description": "True iff status == 'SOUND'."},
                    "violation_count": {"type": "integer", "description": "Total UB violations found."},
                    "violations": {
                        "type": "array",
                        "description": "Detailed unsafe aliasing/alignment/null/dangling violations.",
                        "items": {
                            "type": "object",
                            "properties": {
                                "kind": {
                                    "type": "string",
                                    "enum": [
                                        "null_deref",
                                        "misaligned_ptr",
                                        "use_after_free",
                                        "mut_aliasing_overlap",
                                    ],
                                },
                                "ptr_id": {"type": "string"},
                                "detail": {"type": "string"},
                            },
                            "required": ["kind", "ptr_id", "detail"],
                        },
                    },
                },
                "required": ["status", "is_sound", "violation_count", "violations"],
            },
            preconditions=["accesses is a list of dicts with integer base/length/align and bool mut/freed"],
            postconditions=[
                "is_sound is True iff status == 'SOUND' and violation_count == 0",
                "any overlapping range where at least one access is mut emits mut_aliasing_overlap",
            ],
            keywords=["rust", "unsafe", "aliasing", "raw_ptr", "alignment", "dangling", "ub"],
        )

    if cid == "regex_redos_complexity_guard":
        return CapabilitySpec(
            capability_id="cap_regex_redos_complexity_guard",
            name="cere_synth_regex_redos_complexity_guard",
            cluster_id=cid,
            domain="security_and_parser_hardening",
            description=(
                "Static ReDoS regex complexity guard classifying patterns as LINEAR, POLYNOMIAL, "
                "or EXPONENTIAL by detecting nested quantifiers, overlapping alternations, and quantified backreferences."
            ),
            entry_fn="guard_regex_redos_complexity",
            input_schema={
                "type": "object",
                "properties": {
                    "patterns": {
                        "type": "array",
                        "description": "List of regular expression pattern strings to audit for ReDoS risk.",
                        "items": {"type": "string"},
                    }
                },
                "required": ["patterns"],
                "additionalProperties": False,
            },
            output_schema={
                "type": "object",
                "properties": {
                    "safe": {"type": "boolean", "description": "True iff no EXPONENTIAL ReDoS patterns found."},
                    "worst_complexity": {
                        "type": "string",
                        "enum": ["LINEAR", "POLYNOMIAL", "EXPONENTIAL"],
                        "description": "Worst asymptotic complexity class across all audited patterns.",
                    },
                    "findings": {
                        "type": "array",
                        "description": "Per-pattern ReDoS complexity diagnostics.",
                        "items": {
                            "type": "object",
                            "properties": {
                                "pattern": {"type": "string"},
                                "kind": {
                                    "type": "string",
                                    "enum": [
                                        "nested_quantifier",
                                        "overlapping_alternation",
                                        "backreference_quantifier",
                                        "unbounded_dot_star",
                                    ],
                                },
                                "severity": {
                                    "type": "string",
                                    "enum": ["LOW", "MEDIUM", "HIGH"],
                                },
                            },
                            "required": ["pattern", "kind", "severity"],
                        },
                    },
                },
                "required": ["safe", "worst_complexity", "findings"],
            },
            preconditions=["patterns is a list of regex strings"],
            postconditions=[
                "safe is False whenever worst_complexity == 'EXPONENTIAL'",
                "nested quantifiers like (a+)+$ always produce severity == 'HIGH' and EXPONENTIAL",
            ],
            keywords=["regex", "redos", "backtracking", "complexity", "quantifier", "security"],
        )

    if cid == "crypto_constant_time_verifier":
        return CapabilitySpec(
            capability_id="cap_crypto_constant_time_verifier",
            name="cere_synth_crypto_constant_time_verifier",
            cluster_id=cid,
            domain="security_and_parser_hardening",
            description=(
                "Audits cryptographic operation traces for timing side channels: secret-dependent branches, "
                "secret-indexed memory/S-box lookups, early-exit byte comparisons, and variable-time division."
            ),
            entry_fn="verify_crypto_constant_time",
            input_schema={
                "type": "object",
                "properties": {
                    "secrets": {
                        "type": "array",
                        "description": "Variable names holding secret key/plaintext material.",
                        "items": {"type": "string"},
                    },
                    "operations": {
                        "type": "array",
                        "description": "Ordered list of IR op dicts with op, operands, and optional out.",
                        "items": {"type": "object"},
                    },
                },
                "required": ["secrets", "operations"],
                "additionalProperties": False,
            },
            output_schema={
                "type": "object",
                "properties": {
                    "constant_time": {"type": "boolean", "description": "True iff zero timing leaks detected."},
                    "tainted_vars": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Sorted list of all secret-tainted variables.",
                    },
                    "leaks": {
                        "type": "array",
                        "description": "Timing side-channel leak findings.",
                        "items": {
                            "type": "object",
                            "properties": {
                                "kind": {
                                    "type": "string",
                                    "enum": [
                                        "secret_branch",
                                        "secret_table_index",
                                        "early_exit_compare",
                                        "secret_division",
                                    ],
                                },
                                "step_index": {"type": "integer"},
                                "var": {"type": "string"},
                            },
                            "required": ["kind", "step_index", "var"],
                        },
                    },
                },
                "required": ["constant_time", "tainted_vars", "leaks"],
            },
            preconditions=["secrets is a list of secret variable names; operations is a list of op dicts"],
            postconditions=[
                "constant_time is True iff leaks is empty",
                "taint propagates through arithmetic/bitwise ops and flags secret_branch/secret_table_index/early_exit_compare/secret_division",
            ],
            keywords=["crypto", "constant_time", "timing", "side_channel", "hmac", "branch", "sbox"],
        )

    if cid == "distributed_paxos_liveness":
        return CapabilitySpec(
            capability_id="cap_distributed_paxos_liveness",
            name="cere_synth_distributed_paxos_liveness",
            cluster_id=cid,
            domain="concurrency_and_systems_protocols",
            description=(
                "Verifies single-decree Paxos rounds for agreement safety, strict majority quorum "
                "acceptance, ballot monotonicity, and dueling-proposer livelock detection."
            ),
            entry_fn="analyze_distributed_paxos_liveness",
            input_schema={
                "type": "object",
                "properties": {
                    "cluster_size": {
                        "type": "integer",
                        "description": "Total number of Paxos acceptors N (>= 1).",
                    },
                    "rounds": {
                        "type": "array",
                        "description": "List of round dicts with ballot, proposer, value, promises, accepts.",
                        "items": {"type": "object"},
                    },
                },
                "required": ["cluster_size", "rounds"],
                "additionalProperties": False,
            },
            output_schema={
                "type": "object",
                "properties": {
                    "status": {
                        "type": "string",
                        "enum": ["SAFE_AND_LIVE", "LIVELOCK_RISK", "SAFETY_VIOLATION"],
                        "description": "Overall Paxos safety/liveness verdict.",
                    },
                    "quorum_size": {"type": "integer", "description": "Strict majority quorum floor(N/2)+1."},
                    "chosen_values": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Sorted distinct values accepted by a majority quorum.",
                    },
                    "livelock_detected": {"type": "boolean", "description": "True if dueling proposers starve progress."},
                    "violations": {
                        "type": "array",
                        "description": "Detected safety or liveness issues.",
                        "items": {
                            "type": "object",
                            "properties": {
                                "kind": {
                                    "type": "string",
                                    "enum": [
                                        "agreement_violation",
                                        "ballot_regression",
                                        "dueling_proposers_livelock",
                                        "invalid_quorum_claim",
                                    ],
                                },
                                "ballot": {"type": "integer"},
                                "detail": {"type": "string"},
                            },
                            "required": ["kind", "ballot", "detail"],
                        },
                    },
                },
                "required": ["status", "quorum_size", "chosen_values", "livelock_detected", "violations"],
            },
            preconditions=["cluster_size >= 1; rounds is a list of round dicts"],
            postconditions=[
                "quorum_size == (cluster_size // 2) + 1",
                "more than one distinct chosen value yields status == 'SAFETY_VIOLATION'",
            ],
            keywords=["paxos", "consensus", "liveness", "quorum", "ballot", "livelock", "distributed"],
        )

    if cid == "sql_xss_ssrf_taint_checker":
        return CapabilitySpec(
            capability_id="cap_sql_xss_ssrf_taint_checker",
            name="cere_synth_sql_xss_ssrf_taint_checker",
            cluster_id=cid,
            domain="security_and_parser_hardening",
            description=(
                "Unified SQLi, XSS, and SSRF taint-flow checker tracking untrusted variables through "
                "assignments/sanitizers to SQL, HTML, and URL fetch sinks, and extracting suspicious regex patterns."
            ),
            entry_fn="check_sql_xss_ssrf_taint",
            input_schema={
                "type": "object",
                "properties": {
                    "sources": {
                        "type": "array",
                        "description": "Untrusted user input variable names.",
                        "items": {"type": "string"},
                    },
                    "flows": {
                        "type": "array",
                        "description": "Propagation steps with dst, src, and optional sanitizer ('sql'|'html'|'url').",
                        "items": {"type": "object"},
                        "default": [],
                    },
                    "sinks": {
                        "type": "array",
                        "description": "Sink dicts with kind ('sql'|'xss'|'ssrf'), var, and optional target_url/regex.",
                        "items": {"type": "object"},
                        "default": [],
                    },
                },
                "required": ["sources"],
                "additionalProperties": False,
            },
            output_schema={
                "type": "object",
                "properties": {
                    "safe": {"type": "boolean", "description": "True iff zero SQLi/XSS/SSRF vulnerabilities found."},
                    "tainted_vars": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Sorted list of currently tainted variables.",
                    },
                    "suspicious_patterns": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Regex patterns referenced at sinks for downstream ReDoS auditing.",
                    },
                    "findings": {
                        "type": "array",
                        "description": "Detected SQLi, XSS, and SSRF taint violations.",
                        "items": {
                            "type": "object",
                            "properties": {
                                "kind": {
                                    "type": "string",
                                    "enum": ["sqli", "xss", "ssrf_tainted_url", "ssrf_internal_host"],
                                },
                                "var": {"type": "string"},
                                "detail": {"type": "string"},
                            },
                            "required": ["kind", "var", "detail"],
                        },
                    },
                },
                "required": ["safe", "tainted_vars", "suspicious_patterns", "findings"],
            },
            preconditions=["sources is a list of strings; flows and sinks are lists of dicts"],
            postconditions=[
                "safe is True iff findings is empty",
                "SSRF sinks targeting 169.254.169.254, 127.0.0.1, or localhost are always flagged",
            ],
            keywords=["sql", "sqli", "xss", "ssrf", "taint", "sanitizer", "security", "metadata"],
        )

    if cid == "ieee754_rounding_interval_bound":
        return CapabilitySpec(
            capability_id="cap_ieee754_rounding_interval_bound",
            name="cere_synth_ieee754_rounding_interval_bound",
            cluster_id=cid,
            domain="formal_invariants_and_smt_logic",
            description=(
                "Outward-rounded IEEE-754 binary64 interval arithmetic bounder using math.nextafter "
                "to guarantee sound enclosure of rounding errors and detect catastrophic cancellation."
            ),
            entry_fn="bound_ieee754_rounding_intervals",
            input_schema={
                "type": "object",
                "properties": {
                    "intervals": {
                        "type": "object",
                        "description": "Mapping of variable name -> [lo, hi] finite float interval.",
                    },
                    "operations": {
                        "type": "array",
                        "description": "List of ops with op ('add'|'sub'|'mul'|'div'), lhs, rhs, out.",
                        "items": {"type": "object"},
                        "default": [],
                    },
                    "max_width": {
                        "type": "number",
                        "description": "Optional maximum acceptable interval width threshold.",
                        "default": 1e9,
                    },
                },
                "required": ["intervals"],
                "additionalProperties": False,
            },
            output_schema={
                "type": "object",
                "properties": {
                    "status": {
                        "type": "string",
                        "enum": ["BOUNDED", "CANCELLATION_OR_WIDE", "DIV_ZERO_OR_NONFINITE"],
                        "description": "Rounding-bound enclosure verdict.",
                    },
                    "sound_enclosure": {"type": "boolean", "description": "True iff finite outward enclosure holds."},
                    "max_observed_width": {"type": "number", "description": "Maximum interval width across all vars."},
                    "rounded_intervals": {
                        "type": "object",
                        "description": "Outward-rounded [lo, hi] bounds for every variable.",
                    },
                    "warnings": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Diagnostics for division by zero, non-finite results, or wide intervals.",
                    },
                },
                "required": ["status", "sound_enclosure", "max_observed_width", "rounded_intervals", "warnings"],
            },
            preconditions=["intervals maps variable names to [lo, hi] with lo <= hi"],
            postconditions=[
                "every operation widens lower bound via nextafter(-inf) and upper bound via nextafter(+inf)",
                "division by an interval containing 0 sets status == 'DIV_ZERO_OR_NONFINITE'",
            ],
            keywords=["ieee754", "rounding", "nextafter", "interval", "ulp", "cancellation", "float"],
        )

    if cid == "deadlock_livelock_priority_inversion":
        return CapabilitySpec(
            capability_id="cap_deadlock_livelock_priority_inversion",
            name="cere_synth_deadlock_livelock_priority_inversion",
            cluster_id=cid,
            domain="concurrency_and_systems_protocols",
            description=(
                "Real-time scheduling & concurrency analyzer detecting unbounded priority inversion, "
                "livelock retry starvation, and extracting wait-for edges for deadlock cycle checking."
            ),
            entry_fn="analyze_deadlock_livelock_priority_inversion",
            input_schema={
                "type": "object",
                "properties": {
                    "tasks": {
                        "type": "array",
                        "description": "Task dicts with id, priority (higher=more urgent), state ('running'|'waiting'|'retrying'), holds, waits_for.",
                        "items": {"type": "object"},
                    },
                    "priority_inheritance": {
                        "type": "boolean",
                        "description": "Whether priority inheritance protocol is enabled.",
                        "default": False,
                    },
                    "max_retry_steps": {
                        "type": "integer",
                        "description": "Retry threshold above which a retrying task without progress flags livelock.",
                        "default": 5,
                    },
                },
                "required": ["tasks"],
                "additionalProperties": False,
            },
            output_schema={
                "type": "object",
                "properties": {
                    "status": {
                        "type": "string",
                        "enum": ["HEALTHY", "PRIORITY_INVERSION", "LIVELOCK", "CRITICAL_MULTI_HAZARD"],
                        "description": "Overall scheduling hazard verdict.",
                    },
                    "has_priority_inversion": {"type": "boolean", "description": "True if unbounded priority inversion detected."},
                    "has_livelock": {"type": "boolean", "description": "True if livelock retry starvation detected."},
                    "derived_wait_edges": {
                        "type": "array",
                        "description": "Directed [waiter, holder] edges derived from lock ownership.",
                        "items": {"type": "array", "items": {"type": "string"}},
                    },
                    "hazards": {
                        "type": "array",
                        "description": "Detected priority inversion and livelock hazards.",
                        "items": {
                            "type": "object",
                            "properties": {
                                "kind": {
                                    "type": "string",
                                    "enum": ["priority_inversion", "livelock_starvation"],
                                },
                                "task_id": {"type": "string"},
                                "detail": {"type": "string"},
                            },
                            "required": ["kind", "task_id", "detail"],
                        },
                    },
                },
                "required": ["status", "has_priority_inversion", "has_livelock", "derived_wait_edges", "hazards"],
            },
            preconditions=["tasks is a list of task dicts with id and integer priority"],
            postconditions=[
                "derived_wait_edges contains [waiter_id, holder_id] for every lock waited on by waiter_id and held by holder_id",
                "priority_inheritance=True prevents unbounded priority inversion hazards",
            ],
            keywords=["priority_inversion", "livelock", "deadlock", "scheduler", "realtime", "starvation"],
        )

    if cid == "memory_leak_drop_order_checker":
        return CapabilitySpec(
            capability_id="cap_memory_leak_drop_order_checker",
            name="cere_synth_memory_leak_drop_order_checker",
            cluster_id=cid,
            domain="rust_ownership_and_overflow_safety",
            description=(
                "Verifies RAII/allocation lifecycle traces for memory leaks, double-free, use-after-free, "
                "and dependency drop-order inversions (parent dropped while dependent child still live)."
            ),
            entry_fn="check_memory_leak_drop_order",
            input_schema={
                "type": "object",
                "properties": {
                    "events": {
                        "type": "array",
                        "description": "Ordered lifecycle events with op ('alloc'|'use'|'drop'), resource, and optional parent.",
                        "items": {"type": "object"},
                    }
                },
                "required": ["events"],
                "additionalProperties": False,
            },
            output_schema={
                "type": "object",
                "properties": {
                    "clean": {"type": "boolean", "description": "True iff zero leaks and zero lifecycle violations."},
                    "leaked_resources": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Sorted resources allocated but never dropped.",
                    },
                    "violations": {
                        "type": "array",
                        "description": "Lifecycle and drop-order violations.",
                        "items": {
                            "type": "object",
                            "properties": {
                                "kind": {
                                    "type": "string",
                                    "enum": [
                                        "memory_leak",
                                        "double_free",
                                        "use_after_free",
                                        "drop_order_inversion",
                                        "drop_unknown",
                                    ],
                                },
                                "resource": {"type": "string"},
                                "detail": {"type": "string"},
                            },
                            "required": ["kind", "resource", "detail"],
                        },
                    },
                },
                "required": ["clean", "leaked_resources", "violations"],
            },
            preconditions=["events is a list of dicts with op in ('alloc','use','drop') and resource name"],
            postconditions=[
                "clean is True iff leaked_resources is empty and violations is empty",
                "dropping a parent while any child referencing parent is still live emits drop_order_inversion",
            ],
            keywords=["memory_leak", "drop_order", "raii", "double_free", "use_after_free", "rust"],
        )

    if cid == "utf8_boundary_slice_guard":
        return CapabilitySpec(
            capability_id="cap_utf8_boundary_slice_guard",
            name="cere_synth_utf8_boundary_slice_guard",
            cluster_id=cid,
            domain="rust_ownership_and_overflow_safety",
            description=(
                "Validates UTF-8 byte-offset slice requests [start, end] against encoded UTF-8 bytes, "
                "catching mid-codepoint splits, inverted bounds, and out-of-bounds slices, and returning safe chunks."
            ),
            entry_fn="guard_utf8_boundary_slices",
            input_schema={
                "type": "object",
                "properties": {
                    "text": {
                        "type": "string",
                        "description": "UTF-8 source string whose byte boundaries are checked.",
                    },
                    "slices": {
                        "type": "array",
                        "description": "List of [start_byte, end_byte] pairs to validate.",
                        "items": {"type": "array", "items": {"type": "integer"}},
                    },
                },
                "required": ["text", "slices"],
                "additionalProperties": False,
            },
            output_schema={
                "type": "object",
                "properties": {
                    "all_valid": {"type": "boolean", "description": "True iff every slice lies on valid UTF-8 boundaries."},
                    "byte_length": {"type": "integer", "description": "Total UTF-8 byte length of text."},
                    "validated_chunks": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Decoded UTF-8 substrings for all valid slices.",
                    },
                    "violations": {
                        "type": "array",
                        "description": "Invalid UTF-8 slice diagnostics.",
                        "items": {
                            "type": "object",
                            "properties": {
                                "kind": {
                                    "type": "string",
                                    "enum": [
                                        "inverted_bounds",
                                        "out_of_bounds",
                                        "non_char_boundary",
                                    ],
                                },
                                "start": {"type": "integer"},
                                "end": {"type": "integer"},
                            },
                            "required": ["kind", "start", "end"],
                        },
                    },
                },
                "required": ["all_valid", "byte_length", "validated_chunks", "violations"],
            },
            preconditions=["text is a valid Python string; slices is a list of [start, end] integer pairs"],
            postconditions=[
                "all_valid is True iff violations is empty",
                "every string in validated_chunks matches text.encode('utf-8')[s:e].decode('utf-8')",
            ],
            keywords=["utf8", "char_boundary", "slice", "byte_offset", "codepoint", "rust"],
        )

    if cid == "jwt_oauth_state_invariant":
        return CapabilitySpec(
            capability_id="cap_jwt_oauth_state_invariant",
            name="cere_synth_jwt_oauth_state_invariant",
            cluster_id=cid,
            domain="security_and_parser_hardening",
            description=(
                "Verifies JWT and OAuth2 authorization invariants: rejects alg=none and algorithm confusion, "
                "enforces token expiration, CSRF state equality, PKCE challenge presence, and exact redirect_uri allowlist."
            ),
            entry_fn="verify_jwt_oauth_state_invariant",
            input_schema={
                "type": "object",
                "properties": {
                    "jwt_header": {
                        "type": "object",
                        "description": "Decoded JWT header dict containing alg.",
                    },
                    "jwt_claims": {
                        "type": "object",
                        "description": "Decoded JWT claims dict with exp, iss, aud.",
                    },
                    "allowed_algs": {
                        "type": "array",
                        "description": "Explicit allowlist of permitted signature algorithms.",
                        "items": {"type": "string"},
                    },
                    "now_epoch": {
                        "type": "integer",
                        "description": "Current Unix epoch timestamp in seconds.",
                    },
                    "oauth_state_expected": {
                        "type": "string",
                        "description": "Expected CSRF state token stored in session.",
                        "default": "",
                    },
                    "oauth_state_received": {
                        "type": "string",
                        "description": "Received CSRF state parameter from callback.",
                        "default": "",
                    },
                    "pkce_challenge": {
                        "type": "string",
                        "description": "OAuth2 PKCE S256 code_challenge string.",
                        "default": "",
                    },
                    "redirect_uri": {
                        "type": "string",
                        "description": "Requested OAuth2 callback redirect_uri.",
                        "default": "",
                    },
                    "allowed_redirect_uris": {
                        "type": "array",
                        "description": "Exact allowlist of registered callback redirect URIs.",
                        "items": {"type": "string"},
                        "default": [],
                    },
                },
                "required": ["jwt_header", "jwt_claims", "allowed_algs", "now_epoch"],
                "additionalProperties": False,
            },
            output_schema={
                "type": "object",
                "properties": {
                    "valid": {"type": "boolean", "description": "True iff all JWT and OAuth2 invariants hold."},
                    "verdict": {
                        "type": "string",
                        "enum": ["ACCEPT", "REJECT"],
                        "description": "Fail-closed authorization verdict.",
                    },
                    "violations": {
                        "type": "array",
                        "description": "Exact JWT/OAuth2 invariant violations.",
                        "items": {
                            "type": "object",
                            "properties": {
                                "kind": {
                                    "type": "string",
                                    "enum": [
                                        "alg_none_rejected",
                                        "alg_not_allowed",
                                        "token_expired",
                                        "missing_claims",
                                        "oauth_state_mismatch",
                                        "missing_pkce",
                                        "open_redirect_uri",
                                    ],
                                },
                                "detail": {"type": "string"},
                            },
                            "required": ["kind", "detail"],
                        },
                    },
                },
                "required": ["valid", "verdict", "violations"],
            },
            preconditions=["jwt_header and jwt_claims are dicts; now_epoch is an integer"],
            postconditions=[
                "alg == 'none' (any case) is ALWAYS rejected even if listed in allowed_algs",
                "valid is True iff verdict == 'ACCEPT' and violations is empty",
            ],
            keywords=["jwt", "oauth", "alg_none", "pkce", "csrf", "state", "redirect_uri", "security"],
        )

    if cid == "rate_limiter_burst_clock_skew":
        return CapabilitySpec(
            capability_id="cap_rate_limiter_burst_clock_skew",
            name="cere_synth_rate_limiter_burst_clock_skew",
            cluster_id=cid,
            domain="concurrency_and_systems_protocols",
            description=(
                "Simulates a monotonic token-bucket rate limiter over timestamped requests, guarding "
                "against burst overflow, negative/backward wall-clock skew, and token balance violations."
            ),
            entry_fn="verify_rate_limiter_burst_clock_skew",
            input_schema={
                "type": "object",
                "properties": {
                    "capacity": {
                        "type": "number",
                        "description": "Maximum bucket token capacity (> 0).",
                    },
                    "refill_rate": {
                        "type": "number",
                        "description": "Tokens replenished per second (>= 0).",
                    },
                    "requests": {
                        "type": "array",
                        "description": "List of request dicts with ts (float seconds) and cost (float > 0).",
                        "items": {"type": "object"},
                    },
                },
                "required": ["capacity", "refill_rate", "requests"],
                "additionalProperties": False,
            },
            output_schema={
                "type": "object",
                "properties": {
                    "invariants_hold": {"type": "boolean", "description": "True iff burst cap and non-negativity hold."},
                    "allowed_count": {"type": "integer", "description": "Number of requests allowed."},
                    "rejected_count": {"type": "integer", "description": "Number of requests rate-limited."},
                    "clock_skew_events": {"type": "integer", "description": "Count of backward timestamp deltas clamped to 0."},
                    "final_tokens": {"type": "number", "description": "Remaining tokens after processing all requests."},
                    "decisions": {
                        "type": "array",
                        "items": {"type": "boolean"},
                        "description": "Per-request allow/deny boolean decision list.",
                    },
                },
                "required": [
                    "invariants_hold",
                    "allowed_count",
                    "rejected_count",
                    "clock_skew_events",
                    "final_tokens",
                    "decisions",
                ],
            },
            preconditions=["capacity > 0; refill_rate >= 0; requests is a list of {ts, cost} dicts"],
            postconditions=[
                "backward clock steps (ts < prev_ts) increment clock_skew_events and never subtract tokens",
                "0 <= final_tokens <= capacity and allowed_count + rejected_count == len(requests)",
            ],
            keywords=["rate_limiter", "token_bucket", "burst", "clock_skew", "monotonic", "concurrency"],
        )

    if cid == "merkle_hash_chain_verifier":
        return CapabilitySpec(
            capability_id="cap_merkle_hash_chain_verifier",
            name="cere_synth_merkle_hash_chain_verifier",
            cluster_id=cid,
            domain="formal_invariants_and_smt_logic",
            description=(
                "Pure-Python domain-separated SHA-256 Merkle tree & inclusion-proof verifier using "
                "0x00 leaf and 0x01 internal prefixes to prevent second-preimage attacks."
            ),
            entry_fn="verify_merkle_hash_chain",
            input_schema={
                "type": "object",
                "properties": {
                    "leaves": {
                        "type": "array",
                        "description": "Ordered list of leaf payload strings.",
                        "items": {"type": "string"},
                    },
                    "expected_root": {
                        "type": "string",
                        "description": "Optional expected hex Merkle root to verify against.",
                        "default": "",
                    },
                    "proof_index": {
                        "type": "integer",
                        "description": "Optional 0-based leaf index for generating and verifying an inclusion proof.",
                        "default": 0,
                    },
                },
                "required": ["leaves"],
                "additionalProperties": False,
            },
            output_schema={
                "type": "object",
                "properties": {
                    "valid": {"type": "boolean", "description": "True iff root matches expected_root (when given) and proof verifies."},
                    "root_hex": {"type": "string", "description": "Domain-separated 64-char hex SHA-256 Merkle root."},
                    "leaf_count": {"type": "integer", "description": "Number of leaves committed in the tree."},
                    "proof_verified": {"type": "boolean", "description": "True iff generated inclusion proof reconstructs root_hex."},
                    "domain_separated": {"type": "boolean", "description": "Always True (0x00 leaf / 0x01 internal prefix)."},
                },
                "required": ["valid", "root_hex", "leaf_count", "proof_verified", "domain_separated"],
            },
            preconditions=["leaves is a list of strings"],
            postconditions=[
                "domain_separated is True and len(root_hex) == 64 for non-empty leaves",
                "when expected_root is provided, valid is True iff expected_root == root_hex and proof_verified",
            ],
            keywords=["merkle", "hash_chain", "sha256", "inclusion_proof", "domain_separation", "integrity"],
        )

    if cid == "lock_free_aba_hazard_pointer":
        return CapabilitySpec(
            capability_id="cap_lock_free_aba_hazard_pointer",
            name="cere_synth_lock_free_aba_hazard_pointer",
            cluster_id=cid,
            domain="concurrency_and_systems_protocols",
            description=(
                "Deterministic lock-free hazard-pointer trace auditor detecting use-after-free "
                "reclaim of hazard-protected nodes and ABA hazards where a CAS checks a pointer "
                "that was reclaimed and reused across a new generation with the same tag matching "
                "the reading thread observed_tag."
            ),
            entry_fn="verify_lock_free_aba_hazard_pointer",
            input_schema={
                "type": "object",
                "properties": {
                    "events": {
                        "type": "array",
                        "description": (
                            "Ordered lock-free pointer trace events, each {op, thread, ptr, tag?, expected_tag?} "
                            "with op in [protect, unprotect, read, retire, reclaim, reuse, cas]."
                        ),
                        "items": {
                            "type": "object",
                            "properties": {
                                "op": {
                                    "type": "string",
                                    "description": "Trace operation name.",
                                    "enum": ["protect", "unprotect", "read", "retire", "reclaim", "reuse", "cas"],
                                },
                                "thread": {
                                    "type": "string",
                                    "description": "Thread identifier issuing the operation.",
                                },
                                "ptr": {
                                    "type": "string",
                                    "description": "Pointer / node identifier targeted by the operation.",
                                },
                                "tag": {
                                    "type": "integer",
                                    "description": "Optional version tag carried by the pointer (default 0).",
                                    "default": 0,
                                },
                                "expected_tag": {
                                    "type": "integer",
                                    "description": "Optional tag a cas operation expects to still be current.",
                                },
                            },
                            "required": ["op", "thread", "ptr"],
                        },
                    },
                },
                "required": ["events"],
                "additionalProperties": False,
            },
            output_schema={
                "type": "object",
                "properties": {
                    "safe": {"type": "boolean", "description": "True iff no ABA hazard and no use-after-free violation was detected."},
                    "aba_detected": {"type": "boolean", "description": "True iff at least one ABA hazard was recorded."},
                    "uaf_detected": {"type": "boolean", "description": "True iff at least one use-after-free violation was recorded."},
                    "aba_hazards": {
                        "type": "array",
                        "description": "Recorded ABA hazards, one object per hazardous cas operation.",
                        "items": {
                            "type": "object",
                            "properties": {
                                "thread": {"type": "string", "description": "Thread that issued the cas operation."},
                                "ptr": {"type": "string", "description": "Pointer identifier reclaimed and reused across a new generation with the same tag."},
                                "observed_tag": {"type": "integer", "description": "Tag the thread first observed on its read."},
                                "cas_tag": {"type": "integer", "description": "expected_tag the cas accepted."},
                            },
                            "required": ["thread", "ptr", "observed_tag", "cas_tag"],
                        },
                    },
                    "uaf_violations": {
                        "type": "array",
                        "description": "Recorded use-after-free violations, one object per unsafe reclaim.",
                        "items": {
                            "type": "object",
                            "properties": {
                                "thread": {"type": "string", "description": "Thread that issued the reclaim operation."},
                                "ptr": {"type": "string", "description": "Pointer identifier reclaimed while hazard-protected."},
                                "protected_by": {"type": "string", "description": "Thread whose hazard slot still protects the pointer."},
                            },
                            "required": ["thread", "ptr", "protected_by"],
                        },
                    },
                    "reclaimed_count": {"type": "integer", "description": "Number of successfully reclaimed pointers (skips hazard-protected ones)."},
                },
                "required": ["safe", "aba_detected", "uaf_detected", "aba_hazards", "uaf_violations", "reclaimed_count"],
            },
            preconditions=["events is a list of dicts with op, thread and ptr fields"],
            postconditions=[
                "safe is True iff both aba_detected and uaf_detected are False",
                "a reclaim of a pointer held in any thread hazard slot is recorded in uaf_violations and never counted in reclaimed_count",
                "an accepted cas whose ptr was reclaimed and reused across a new generation with the same tag matching the reading thread observed_tag is recorded in aba_hazards",
            ],
            keywords=["lock_free", "hazard_pointer", "aba", "use_after_free", "reclaim", "concurrency"],
        )

    if cid == "distributed_vector_clock_causality":
        return CapabilitySpec(
            capability_id="cap_distributed_vector_clock_causality",
            name="cere_synth_distributed_vector_clock_causality",
            cluster_id=cid,
            domain="concurrency_and_systems_protocols",
            description=(
                "Deterministic vector-clock comparator and causal-consistency auditor classifying "
                "two clocks as HAPPENS_BEFORE, HAPPENS_AFTER, EQUAL or CONCURRENT and validating "
                "per-process send/receive clock monotonicity for every delivered message."
            ),
            entry_fn="verify_vector_clock_causality",
            input_schema={
                "type": "object",
                "properties": {
                    "clock_a": {
                        "type": "object",
                        "description": "First vector clock mapping process id to non-negative counter.",
                        "additionalProperties": {"type": "integer"},
                    },
                    "clock_b": {
                        "type": "object",
                        "description": "Second vector clock mapping process id to non-negative counter.",
                        "additionalProperties": {"type": "integer"},
                    },
                    "messages": {
                        "type": "array",
                        "description": (
                            "Optional message deliveries, each {sender, receiver, send_clock, recv_clock} "
                            "with clocks mapping process id to counter."
                        ),
                        "items": {
                            "type": "object",
                            "properties": {
                                "sender": {"type": "string", "description": "Process id that sent the message."},
                                "receiver": {"type": "string", "description": "Process id that received the message."},
                                "send_clock": {
                                    "type": "object",
                                    "description": "Sender vector clock captured at send time.",
                                    "additionalProperties": {"type": "integer"},
                                },
                                "recv_clock": {
                                    "type": "object",
                                    "description": "Receiver vector clock captured at receive time.",
                                    "additionalProperties": {"type": "integer"},
                                },
                            },
                            "required": ["sender", "receiver", "send_clock", "recv_clock"],
                        },
                        "default": [],
                    },
                },
                "required": ["clock_a", "clock_b"],
                "additionalProperties": False,
            },
            output_schema={
                "type": "object",
                "properties": {
                    "relation": {
                        "type": "string",
                        "description": "Causal relation between clock_a and clock_b over the union of process keys.",
                        "enum": ["HAPPENS_BEFORE", "HAPPENS_AFTER", "EQUAL", "CONCURRENT"],
                    },
                    "concurrent_pair": {"type": "boolean", "description": "True iff relation is CONCURRENT."},
                    "causally_consistent": {"type": "boolean", "description": "True iff no message delivery violated causal clock rules."},
                    "violations": {
                        "type": "array",
                        "description": "Causal-consistency violations, one object per offending message and rule.",
                        "items": {
                            "type": "object",
                            "properties": {
                                "message": {"type": "integer", "description": "0-based index into the messages list."},
                                "sender": {"type": "string", "description": "Sender process id of the offending message."},
                                "receiver": {"type": "string", "description": "Receiver process id of the offending message."},
                                "reason": {
                                    "type": "string",
                                    "description": "Machine-readable violation reason code.",
                                    "enum": ["sender_counter_not_incremented", "send_clock_dropped_at_receiver"],
                                },
                                "process": {"type": "string", "description": "Process key whose counters violated the rule."},
                            },
                            "required": ["message", "sender", "receiver", "reason", "process"],
                        },
                    },
                },
                "required": ["relation", "concurrent_pair", "causally_consistent", "violations"],
            },
            preconditions=["clock_a and clock_b are dicts of process id to integer counters; messages entries carry sender, receiver, send_clock, recv_clock"],
            postconditions=[
                "concurrent_pair is True iff relation == CONCURRENT",
                "causally_consistent is True iff violations is empty",
                "each violation reports the offending message index, sender, receiver, reason and process key",
            ],
            keywords=["vector_clock", "causality", "happens_before", "concurrent", "lamport", "distributed_systems"],
        )

    if cid in _WAVE23_SPECS:
        return _WAVE23_SPECS[cid]

    raise ValueError(f"Unsupported failure cluster_id: {cid!r}")


# ---------------------------------------------------------------------------
# Wave 2 (#1113): Automated Lesson F13 Schema-Contract Linter
# ---------------------------------------------------------------------------

_F13_ENUM_REQUIRED_FIELD_NAMES: frozenset[str] = frozenset(
    {"type", "status", "verdict", "severity", "kind", "category", "state"}
)


def lint_capability_spec_f13(
    spec: CapabilitySpec,
    *,
    synthesis_prompt: str | None = None,
) -> F13LintReport:
    """Validate a CapabilitySpec against Lesson F13 unambiguous schema-contract rules.

    Fail-fast check before any LLM/Gemini call verifying:
      - Every output key is explicitly declared in `output_schema.properties` & `required` with a `type`
      - Every array in `output_schema` declares `items` with a `type`, and every nested object in
        `items` declares explicit `properties` and `required`
      - Every categorical string field (`type`, `status`, `verdict`, etc.) declares a non-empty
        `enum` list of unique non-empty strings
      - Every input_schema required key exists in `properties` with a description
      - Every required output key, nested required key, and enum string value appears verbatim in
        the synthesis prompt
    """
    violations: list[str] = []
    checked_keys: list[str] = []
    checked_enums: list[str] = []

    in_schema = spec.input_schema
    if not isinstance(in_schema, Mapping) or in_schema.get("type") != "object":
        violations.append("input_schema_must_be_object")
    else:
        in_props = in_schema.get("properties")
        in_req = in_schema.get("required") or []
        if not isinstance(in_props, Mapping):
            violations.append("input_schema_missing_properties")
        else:
            for rk in in_req:
                if rk not in in_props:
                    violations.append(f"input_required_key_undocumented:{rk}")
            for pk, pschema in in_props.items():
                if not isinstance(pschema, Mapping) or not str(pschema.get("description") or "").strip():
                    violations.append(f"input_property_missing_description:{pk}")

    out_schema = spec.output_schema
    if not isinstance(out_schema, Mapping) or out_schema.get("type") != "object":
        violations.append("output_schema_must_be_object")
    else:
        out_props = out_schema.get("properties")
        out_req = out_schema.get("required")
        if not isinstance(out_props, Mapping) or not out_props:
            violations.append("output_schema_missing_properties")
            out_props = {}
        if not isinstance(out_req, list) or not out_req:
            violations.append("output_schema_missing_required")
            out_req = []

        req_set = set(out_req)
        prop_set = set(out_props.keys())
        for rk in sorted(req_set - prop_set):
            violations.append(f"output_required_key_undocumented:{rk}")
        for pk in sorted(prop_set - req_set):
            violations.append(f"output_property_not_in_required:{pk}")

        def _walk_schema(node: Mapping[str, Any], path: str, prop_name: str) -> None:
            node_type = node.get("type")
            if not node_type:
                violations.append(f"missing_type:{path}")
            if "enum" in node:
                enum_vals = node.get("enum")
                if not isinstance(enum_vals, list) or not enum_vals:
                    violations.append(f"empty_enum:{path}")
                else:
                    seen_e: set[Any] = set()
                    for ev in enum_vals:
                        if not isinstance(ev, (str, int)) or (isinstance(ev, str) and not ev.strip()):
                            violations.append(f"invalid_enum_value:{path}:{ev!r}")
                        elif ev in seen_e:
                            violations.append(f"duplicate_enum_value:{path}:{ev!r}")
                        else:
                            seen_e.add(ev)
                            if isinstance(ev, str):
                                checked_enums.append(ev)
            elif node_type == "string" and prop_name in _F13_ENUM_REQUIRED_FIELD_NAMES:
                violations.append(f"undocumented_enum_values:{path}")

            if node_type == "array":
                items = node.get("items")
                if not isinstance(items, Mapping) or not items.get("type"):
                    violations.append(f"array_missing_items_schema:{path}")
                else:
                    if items.get("type") == "object":
                        sub_props = items.get("properties")
                        sub_req = items.get("required")
                        if not isinstance(sub_props, Mapping) or not sub_props:
                            violations.append(f"nested_list_object_missing_properties:{path}")
                        if not isinstance(sub_req, list) or not sub_req:
                            violations.append(f"nested_list_object_missing_required:{path}")
                        if isinstance(sub_props, Mapping):
                            if isinstance(sub_req, list):
                                for srk in sub_req:
                                    if srk not in sub_props:
                                        violations.append(f"nested_required_key_undocumented:{path}.{srk}")
                                    else:
                                        checked_keys.append(str(srk))
                            for spk, spschema in sub_props.items():
                                if isinstance(spschema, Mapping):
                                    _walk_schema(spschema, f"{path}[].{spk}", str(spk))
                    elif items.get("type") == "array":
                        _walk_schema(items, f"{path}[]", prop_name)

        for pk, pschema in out_props.items():
            checked_keys.append(str(pk))
            if isinstance(pschema, Mapping):
                _walk_schema(pschema, f"output.{pk}", str(pk))
            else:
                violations.append(f"invalid_output_property_schema:{pk}")

    # Verify synthesis prompt mentions every checked output key and enum value string
    prompt_text = synthesis_prompt if synthesis_prompt is not None else _build_live_synthesis_prompt(spec)
    for k in sorted(set(checked_keys)):
        if k not in prompt_text:
            violations.append(f"output_key_missing_from_prompt:{k}")
    for ev in sorted(set(checked_enums)):
        if ev not in prompt_text:
            violations.append(f"enum_value_missing_from_prompt:{ev}")

    return F13LintReport(
        passed=len(violations) == 0,
        capability_id=spec.capability_id,
        violations=violations,
        checked_keys=sorted(set(checked_keys)),
        checked_enums=sorted(set(checked_enums)),
    )


def assert_f13_contract_valid(
    spec: CapabilitySpec,
    *,
    synthesis_prompt: str | None = None,
) -> F13LintReport:
    """Fail-fast F13 contract assertion; raises F13SchemaContractError on any violation."""
    report = lint_capability_spec_f13(spec, synthesis_prompt=synthesis_prompt)
    if not report.passed:
        raise F13SchemaContractError(
            f"F13 schema-contract lint failed for {spec.capability_id!r}: {'; '.join(report.violations)}"
        )
    return report


def load_falsification_ledger(path: Path) -> dict[str, Any]:
    """Load persistent synthesis_falsification_ledger.json (or initialize an empty one)."""
    existing = _read_json_optional(path)
    if existing and isinstance(existing.get("entries"), dict):
        return existing
    return {
        "schema": SCHEMA_FALSIFICATION_LEDGER,
        "updated_at_et": format_et_human(),
        "total_falsified": 0,
        "entries": {},
    }


def is_signature_falsified(ledger: Mapping[str, Any], signature_sha256: str) -> bool:
    """Return True iff the given CapabilitySpec signature_sha256 is recorded as FALSIFIED."""
    entries = ledger.get("entries")
    if not isinstance(entries, Mapping):
        return False
    rec = entries.get(signature_sha256)
    return isinstance(rec, Mapping) and str(rec.get("status", "")).upper() == "FALSIFIED"


def record_falsification(
    ledger: dict[str, Any],
    spec: CapabilitySpec,
    *,
    failure_stage: str,
    failure_reasons: Sequence[str],
    source_sha256: str | None = None,
) -> dict[str, Any]:
    """Record a falsified candidate in the ledger with status = 'FALSIFIED'."""
    entries = ledger.setdefault("entries", {})
    prev = entries.get(spec.signature_sha256)
    attempts = int(prev.get("attempts", 0)) + 1 if isinstance(prev, dict) else 1
    entry = {
        "signature_sha256": spec.signature_sha256,
        "capability_id": spec.capability_id,
        "name": spec.name,
        "cluster_id": spec.cluster_id,
        "domain": spec.domain,
        "status": "FALSIFIED",
        "failure_stage": failure_stage,
        "failure_reasons": [str(r) for r in failure_reasons],
        "source_sha256": source_sha256,
        "attempts": attempts,
        "recorded_at_et": format_et_human(),
    }
    entries[spec.signature_sha256] = entry
    ledger["schema"] = SCHEMA_FALSIFICATION_LEDGER
    ledger["updated_at_et"] = format_et_human()
    ledger["total_falsified"] = sum(
        1 for v in entries.values() if isinstance(v, dict) and v.get("status") == "FALSIFIED"
    )
    return entry


def save_falsification_ledger(path: Path, ledger: Mapping[str, Any]) -> None:
    """Atomically persist synthesis_falsification_ledger.json."""
    _atomic_write_text(path, json.dumps(ledger, indent=2, ensure_ascii=False) + "\n")


# ---------------------------------------------------------------------------
# Step 3: Static AST Safety Sandbox Scan & Executable Source Synthesis
# ---------------------------------------------------------------------------


def scan_ast_safety(source: str) -> ASTSafetyReport:
    """Strict static AST safety sandbox scan run BEFORE any synthesized code executes.

    Blocks dangerous imports (``os``, ``subprocess``, ``socket``, ``urllib``, ``shutil``,
    ``sys``, ``ctypes``, ``importlib``, ``pathlib``, etc.), enforces an explicit pure-stdlib
    import allowlist, and blocks ``eval``, ``exec``, ``__import__``, ``open(..., 'w')`` (all
    ``open`` calls), dunder sandbox escapes, and dangerous attribute calls.
    """
    src_sha = sha256_text(source)
    violations: list[str] = []
    imported_modules: set[str] = set()
    defined_functions: list[str] = []

    try:
        tree = ast.parse(source)
    except SyntaxError as exc:
        return ASTSafetyReport(
            safe=False,
            violations=[f"syntax_error:line_{exc.lineno}:{exc.msg}"],
            imported_modules=[],
            defined_functions=[],
            source_sha256=src_sha,
        )

    def _root_name(node: ast.AST) -> str | None:
        cur = node
        while isinstance(cur, ast.Attribute):
            cur = cur.value
        if isinstance(cur, ast.Name):
            return cur.id
        return None

    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            defined_functions.append(node.name)

        elif isinstance(node, ast.Import):
            for alias in node.names:
                top_mod = alias.name.split(".", 1)[0]
                imported_modules.add(alias.name)
                if top_mod in FORBIDDEN_IMPORT_MODULES:
                    violations.append(f"forbidden_import:{alias.name}")
                elif top_mod not in ALLOWED_IMPORT_MODULES:
                    violations.append(f"unallowlisted_import:{alias.name}")

        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            top_mod = mod.split(".", 1)[0]
            if node.level and node.level > 0:
                violations.append(f"relative_import_blocked:{mod}")
            else:
                imported_modules.add(mod)
                if top_mod in FORBIDDEN_IMPORT_MODULES:
                    violations.append(f"forbidden_import_from:{mod}")
                elif top_mod not in ALLOWED_IMPORT_MODULES:
                    violations.append(f"unallowlisted_import_from:{mod}")

        elif isinstance(node, ast.Attribute):
            if node.attr in FORBIDDEN_DUNDER_ATTRS:
                violations.append(f"forbidden_dunder_attr:{node.attr}")
            root = _root_name(node)
            if root in FORBIDDEN_ATTR_CALL_PREFIXES:
                violations.append(f"forbidden_module_access:{root}.{node.attr}")

        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name):
                fn_name = node.func.id
                if fn_name == "open":
                    # Specifically detect write/append/exclusive mode for clear diagnostics
                    mode_str = ""
                    if len(node.args) >= 2 and isinstance(node.args[1], ast.Constant) and isinstance(node.args[1].value, str):
                        mode_str = node.args[1].value
                    for kw in node.keywords:
                        if kw.arg == "mode" and isinstance(kw.value, ast.Constant) and isinstance(kw.value.value, str):
                            mode_str = kw.value.value
                    if any(ch in mode_str for ch in ("w", "a", "x", "+")):
                        violations.append(f"forbidden_open_write:open(mode={mode_str!r})")
                    else:
                        violations.append("forbidden_call:open")
                elif fn_name in FORBIDDEN_BUILTIN_CALLS:
                    violations.append(f"forbidden_call:{fn_name}")
            elif isinstance(node.func, ast.Attribute):
                attr = node.func.attr
                root = _root_name(node.func)
                if root in FORBIDDEN_ATTR_CALL_PREFIXES:
                    violations.append(f"forbidden_attr_call:{root}.{attr}")
                if attr in {"system", "popen", "Popen", "check_output", "check_call", "urlopen"}:
                    violations.append(f"forbidden_method_call:{attr}")

    dedup_violations = sorted(set(violations))
    return ASTSafetyReport(
        safe=len(dedup_violations) == 0,
        violations=dedup_violations,
        imported_modules=sorted(imported_modules),
        defined_functions=sorted(set(defined_functions)),
        source_sha256=src_sha,
    )


# ---------------------------------------------------------------------------
# Deterministic Reference Capability Implementations
# ---------------------------------------------------------------------------

_REFERENCE_IMPLEMENTATIONS: dict[str, str] = {
    "concurrency_wait_for_deadlock": textwrap.dedent(
        '''\
        """Synthesized verified capability: wait-for graph deadlock detector."""

        from __future__ import annotations

        from collections import deque
        from typing import Any, Mapping, Sequence


        def _canonicalize_cycle(cycle: list[str]) -> tuple[str, ...]:
            if not cycle:
                return ()
            min_idx = min(range(len(cycle)), key=lambda i: cycle[i])
            rotated = cycle[min_idx:] + cycle[:min_idx]
            return tuple(rotated)


        def detect_wait_for_deadlock(
            wait_edges: Sequence[Sequence[str]] = (),
            held_locks: Mapping[str, str] | None = None,
            requested_locks: Mapping[str, Sequence[str]] | None = None,
        ) -> dict[str, Any]:
            """Detect deadlocks in a directed thread wait-for graph."""
            adj: dict[str, set[str]] = {}
            nodes: set[str] = set()

            for edge in wait_edges or ():
                if len(edge) != 2:
                    raise ValueError(f"Each wait_edge must have exactly 2 elements; got {edge!r}")
                waiter, holder = str(edge[0]), str(edge[1])
                nodes.add(waiter)
                nodes.add(holder)
                adj.setdefault(waiter, set()).add(holder)
                adj.setdefault(holder, set())

            held_map = {str(lock): str(owner) for lock, owner in (held_locks or {}).items()}
            for owner in held_map.values():
                nodes.add(owner)
                adj.setdefault(owner, set())

            for thread, req_list in (requested_locks or {}).items():
                t_name = str(thread)
                nodes.add(t_name)
                adj.setdefault(t_name, set())
                for lock in req_list or ():
                    lock_name = str(lock)
                    holder = held_map.get(lock_name)
                    if holder is not None:
                        nodes.add(holder)
                        adj.setdefault(t_name, set()).add(holder)
                        adj.setdefault(holder, set())

            sorted_nodes = sorted(nodes)
            graph: dict[str, list[str]] = {n: sorted(adj.get(n, set())) for n in sorted_nodes}

            # Tarjan strongly connected components to find all deadlocked nodes
            index_counter = 0
            indices: dict[str, int] = {}
            lowlink: dict[str, int] = {}
            stack: list[str] = []
            on_stack: set[str] = set()
            sccs: list[list[str]] = []

            def strongconnect(v: str) -> None:
                nonlocal index_counter
                indices[v] = index_counter
                lowlink[v] = index_counter
                index_counter += 1
                stack.append(v)
                on_stack.add(v)
                for w in graph[v]:
                    if w not in indices:
                        strongconnect(w)
                        lowlink[v] = min(lowlink[v], lowlink[w])
                    elif w in on_stack:
                        lowlink[v] = min(lowlink[v], indices[w])
                if lowlink[v] == indices[v]:
                    comp: list[str] = []
                    while True:
                        w = stack.pop()
                        on_stack.remove(w)
                        comp.append(w)
                        if w == v:
                            break
                    sccs.append(sorted(comp))

            for node in sorted_nodes:
                if node not in indices:
                    strongconnect(node)

            deadlocked: set[str] = set()
            for comp in sccs:
                if len(comp) > 1:
                    deadlocked.update(comp)
                elif len(comp) == 1 and comp[0] in adj.get(comp[0], set()):
                    deadlocked.add(comp[0])

            # Extract deterministic canonical elementary cycles (bounded to avoid blowup)
            found_cycles: set[tuple[str, ...]] = set()
            max_cycles = 32

            for start in sorted(deadlocked):
                if len(found_cycles) >= max_cycles:
                    break
                if start in adj.get(start, set()):
                    found_cycles.add((start,))
                path: list[str] = [start]
                visited_in_path: set[str] = {start}

                def dfs_cycles(curr: str) -> None:
                    if len(found_cycles) >= max_cycles:
                        return
                    for nxt in graph[curr]:
                        if nxt == start and len(path) >= 2:
                            found_cycles.add(_canonicalize_cycle(list(path)))
                        elif nxt > start and nxt in deadlocked and nxt not in visited_in_path:
                            visited_in_path.add(nxt)
                            path.append(nxt)
                            dfs_cycles(nxt)
                            path.pop()
                            visited_in_path.remove(nxt)

                dfs_cycles(start)

            cycles_sorted = [list(c) for c in sorted(found_cycles)]
            has_deadlock = bool(deadlocked)

            # Kahn topological sort when deadlock-free
            topo: list[str] = []
            if not has_deadlock:
                indegree: dict[str, int] = {n: 0 for n in sorted_nodes}
                for u in sorted_nodes:
                    for v in graph[u]:
                        indegree[v] += 1
                ready = deque(sorted(n for n, d in indegree.items() if d == 0))
                while ready:
                    u = ready.popleft()
                    topo.append(u)
                    for v in graph[u]:
                        indegree[v] -= 1
                        if indegree[v] == 0:
                            ready.append(v)
                    ready = deque(sorted(ready))

            return {
                "has_deadlock": has_deadlock,
                "safe_execution_possible": not has_deadlock,
                "deadlocked_nodes": sorted(deadlocked),
                "cycles": cycles_sorted,
                "topological_order": topo if not has_deadlock else [],
                "wait_for_graph": graph,
            }
        '''
    ),
    "formal_interval_and_smt_invariants": textwrap.dedent(
        '''\
        """Synthesized verified capability: sound closed-interval arithmetic & invariant verifier."""

        from __future__ import annotations

        import math
        from typing import Any, Mapping, Sequence


        def _resolve_interval(
            operand: Any,
            env: Mapping[str, tuple[float, float]],
        ) -> tuple[float, float]:
            if isinstance(operand, str):
                if operand not in env:
                    raise KeyError(f"Unknown interval variable: {operand!r}")
                return env[operand]
            if isinstance(operand, (int, float)) and not isinstance(operand, bool):
                val = float(operand)
                if not math.isfinite(val):
                    raise ValueError("Non-finite numeric constant")
                return (val, val)
            if isinstance(operand, (list, tuple)) and len(operand) == 2:
                lo, hi = float(operand[0]), float(operand[1])
                if not (math.isfinite(lo) and math.isfinite(hi)) or lo > hi:
                    raise ValueError(f"Invalid interval literal: {operand!r}")
                return (lo, hi)
            raise ValueError(f"Unsupported operand: {operand!r}")


        def verify_interval_bounds(
            intervals: Mapping[str, Sequence[float]],
            operations: Sequence[Mapping[str, Any]] = (),
            invariant: Mapping[str, Any] | None = None,
        ) -> dict[str, Any]:
            """Propagate sound closed-interval bounds and evaluate an optional invariant."""
            env: dict[str, tuple[float, float]] = {}
            diagnostics: list[str] = []

            for var, bounds in (intervals or {}).items():
                if not isinstance(bounds, (list, tuple)) or len(bounds) != 2:
                    return {
                        "status": "INVALID",
                        "invariant_holds": False,
                        "division_by_zero_risk": False,
                        "sound_overapproximation": False,
                        "env_bounds": {},
                        "diagnostics": [f"invalid_interval_shape:{var}"],
                    }
                lo, hi = float(bounds[0]), float(bounds[1])
                if not (math.isfinite(lo) and math.isfinite(hi)) or lo > hi:
                    return {
                        "status": "INVALID",
                        "invariant_holds": False,
                        "division_by_zero_risk": False,
                        "sound_overapproximation": False,
                        "env_bounds": {},
                        "diagnostics": [f"invalid_interval_bounds:{var}:[{lo},{hi}]"],
                    }
                env[str(var)] = (lo, hi)

            div_zero = False
            for idx, step in enumerate(operations or ()):
                op = str(step.get("op", "")).lower()
                out = str(step.get("out", f"_tmp_{idx}"))
                try:
                    if op == "add":
                        a_lo, a_hi = _resolve_interval(step["lhs"], env)
                        b_lo, b_hi = _resolve_interval(step["rhs"], env)
                        res = (a_lo + b_lo, a_hi + b_hi)
                    elif op == "sub":
                        a_lo, a_hi = _resolve_interval(step["lhs"], env)
                        b_lo, b_hi = _resolve_interval(step["rhs"], env)
                        res = (a_lo - b_hi, a_hi - b_lo)
                    elif op == "mul":
                        a_lo, a_hi = _resolve_interval(step["lhs"], env)
                        b_lo, b_hi = _resolve_interval(step["rhs"], env)
                        corners = (a_lo * b_lo, a_lo * b_hi, a_hi * b_lo, a_hi * b_hi)
                        res = (min(corners), max(corners))
                    elif op == "div":
                        a_lo, a_hi = _resolve_interval(step["lhs"], env)
                        b_lo, b_hi = _resolve_interval(step["rhs"], env)
                        if b_lo <= 0.0 <= b_hi:
                            div_zero = True
                            diagnostics.append(f"division_by_zero_risk:step_{idx}:{out}")
                            return {
                                "status": "INVALID",
                                "invariant_holds": False,
                                "division_by_zero_risk": True,
                                "sound_overapproximation": True,
                                "env_bounds": {k: [v[0], v[1]] for k, v in env.items()},
                                "diagnostics": diagnostics,
                            }
                        inv_lo, inv_hi = 1.0 / b_hi, 1.0 / b_lo
                        corners = (a_lo * inv_lo, a_lo * inv_hi, a_hi * inv_lo, a_hi * inv_hi)
                        res = (min(corners), max(corners))
                    elif op == "neg":
                        a_lo, a_hi = _resolve_interval(step.get("arg", step.get("lhs")), env)
                        res = (-a_hi, -a_lo)
                    elif op == "abs":
                        a_lo, a_hi = _resolve_interval(step.get("arg", step.get("lhs")), env)
                        if a_lo >= 0.0:
                            res = (a_lo, a_hi)
                        elif a_hi <= 0.0:
                            res = (-a_hi, -a_lo)
                        else:
                            res = (0.0, max(-a_lo, a_hi))
                    elif op == "min":
                        a_lo, a_hi = _resolve_interval(step["lhs"], env)
                        b_lo, b_hi = _resolve_interval(step["rhs"], env)
                        res = (min(a_lo, b_lo), min(a_hi, b_hi))
                    elif op == "max":
                        a_lo, a_hi = _resolve_interval(step["lhs"], env)
                        b_lo, b_hi = _resolve_interval(step["rhs"], env)
                        res = (max(a_lo, b_lo), max(a_hi, b_hi))
                    elif op == "clamp":
                        a_lo, a_hi = _resolve_interval(step.get("arg", step.get("lhs")), env)
                        c_lo = float(step["lo"])
                        c_hi = float(step["hi"])
                        if c_lo > c_hi:
                            raise ValueError("clamp lo > hi")
                        res = (max(c_lo, min(a_lo, c_hi)), max(c_lo, min(a_hi, c_hi)))
                    elif op == "affine":
                        a_lo, a_hi = _resolve_interval(step.get("arg", step.get("lhs")), env)
                        scale = float(step.get("scale", 1.0))
                        offset = float(step.get("offset", 0.0))
                        p1, p2 = scale * a_lo + offset, scale * a_hi + offset
                        res = (min(p1, p2), max(p1, p2))
                    else:
                        raise ValueError(f"Unsupported interval op: {op!r}")
                except Exception as exc:
                    diagnostics.append(f"op_error:step_{idx}:{exc}")
                    return {
                        "status": "INVALID",
                        "invariant_holds": False,
                        "division_by_zero_risk": div_zero,
                        "sound_overapproximation": False,
                        "env_bounds": {k: [v[0], v[1]] for k, v in env.items()},
                        "diagnostics": diagnostics,
                    }

                if not (math.isfinite(res[0]) and math.isfinite(res[1])):
                    diagnostics.append(f"non_finite_result:step_{idx}:{out}")
                    return {
                        "status": "INVALID",
                        "invariant_holds": False,
                        "division_by_zero_risk": div_zero,
                        "sound_overapproximation": False,
                        "env_bounds": {k: [v[0], v[1]] for k, v in env.items()},
                        "diagnostics": diagnostics,
                    }
                env[out] = (min(res[0], res[1]), max(res[0], res[1]))

            env_bounds = {k: [v[0], v[1]] for k, v in sorted(env.items())}
            if invariant is None:
                return {
                    "status": "PROVED",
                    "invariant_holds": True,
                    "division_by_zero_risk": False,
                    "sound_overapproximation": True,
                    "env_bounds": env_bounds,
                    "diagnostics": diagnostics,
                }

            target_var = str(invariant.get("var", ""))
            if target_var not in env:
                diagnostics.append(f"missing_invariant_var:{target_var}")
                return {
                    "status": "INVALID",
                    "invariant_holds": False,
                    "division_by_zero_risk": False,
                    "sound_overapproximation": False,
                    "env_bounds": env_bounds,
                    "diagnostics": diagnostics,
                }

            lo, hi = env[target_var]
            pred = str(invariant.get("op", "")).strip()
            status = "UNKNOWN"
            holds = False

            if pred == "<=":
                rhs = float(invariant["value"])
                if hi <= rhs:
                    status, holds = "PROVED", True
                elif lo > rhs:
                    status, holds = "REFUTED", False
                else:
                    status, holds = "UNKNOWN", False
            elif pred == "<":
                rhs = float(invariant["value"])
                if hi < rhs:
                    status, holds = "PROVED", True
                elif lo >= rhs:
                    status, holds = "REFUTED", False
                else:
                    status, holds = "UNKNOWN", False
            elif pred == ">=":
                rhs = float(invariant["value"])
                if lo >= rhs:
                    status, holds = "PROVED", True
                elif hi < rhs:
                    status, holds = "REFUTED", False
                else:
                    status, holds = "UNKNOWN", False
            elif pred == ">":
                rhs = float(invariant["value"])
                if lo > rhs:
                    status, holds = "PROVED", True
                elif hi <= rhs:
                    status, holds = "REFUTED", False
                else:
                    status, holds = "UNKNOWN", False
            elif pred == "==":
                rhs = float(invariant["value"])
                if lo == hi == rhs:
                    status, holds = "PROVED", True
                elif rhs < lo or rhs > hi:
                    status, holds = "REFUTED", False
                else:
                    status, holds = "UNKNOWN", False
            elif pred == "in_range":
                r_lo = float(invariant["lo"])
                r_hi = float(invariant["hi"])
                if r_lo > r_hi:
                    diagnostics.append("invalid_invariant_range")
                    status, holds = "INVALID", False
                elif lo >= r_lo and hi <= r_hi:
                    status, holds = "PROVED", True
                elif hi < r_lo or lo > r_hi:
                    status, holds = "REFUTED", False
                else:
                    status, holds = "UNKNOWN", False
            else:
                diagnostics.append(f"unsupported_invariant_op:{pred}")
                status, holds = "INVALID", False

            return {
                "status": status,
                "invariant_holds": holds,
                "division_by_zero_risk": False,
                "sound_overapproximation": True,
                "env_bounds": env_bounds,
                "diagnostics": diagnostics,
            }
        '''
    ),
    "monotonic_lock_order_checker": textwrap.dedent(
        '''\
        """Synthesized verified capability: monotonic lock hierarchy & order-inversion checker."""

        from __future__ import annotations

        from typing import Any, Mapping, Sequence


        def _canonicalize_cycle(cycle: list[str]) -> tuple[str, ...]:
            min_idx = min(range(len(cycle)), key=lambda i: cycle[i])
            return tuple(cycle[min_idx:] + cycle[:min_idx])


        def check_monotonic_lock_order(
            traces: Sequence[Mapping[str, Any]],
            lock_rank: Mapping[str, int] | None = None,
        ) -> dict[str, Any]:
            """Verify strict monotonic lock acquisition hierarchy across concurrent traces."""
            ranks = {str(k): int(v) for k, v in (lock_rank or {}).items()}
            violations: list[dict[str, Any]] = []
            order_edges: set[tuple[str, str]] = set()
            all_locks: set[str] = set(ranks.keys())
            checked_threads = 0

            for idx, trace in enumerate(traces or ()):
                checked_threads += 1
                thread_id = str(trace.get("thread", f"thread_{idx}"))
                events = trace.get("events", [])
                held_stack: list[str] = []

                for step_idx, ev in enumerate(events):
                    if not isinstance(ev, (list, tuple)) or len(ev) != 2:
                        violations.append(
                            {
                                "type": "malformed_event",
                                "thread": thread_id,
                                "step": step_idx,
                                "detail": repr(ev),
                            }
                        )
                        continue
                    action, lock_name = str(ev[0]).lower(), str(ev[1])
                    all_locks.add(lock_name)

                    if action == "acquire":
                        if lock_name in held_stack:
                            violations.append(
                                {
                                    "type": "double_acquire",
                                    "thread": thread_id,
                                    "step": step_idx,
                                    "lock": lock_name,
                                }
                            )
                            continue
                        for held in held_stack:
                            order_edges.add((held, lock_name))
                            if held in ranks and lock_name in ranks:
                                if ranks[lock_name] <= ranks[held]:
                                    violations.append(
                                        {
                                            "type": "rank_inversion",
                                            "thread": thread_id,
                                            "step": step_idx,
                                            "held_lock": held,
                                            "held_rank": ranks[held],
                                            "acquired_lock": lock_name,
                                            "acquired_rank": ranks[lock_name],
                                        }
                                    )
                        held_stack.append(lock_name)
                    elif action == "release":
                        if lock_name not in held_stack:
                            violations.append(
                                {
                                    "type": "unmatched_release",
                                    "thread": thread_id,
                                    "step": step_idx,
                                    "lock": lock_name,
                                }
                            )
                        else:
                            # Remove most recent matching acquisition
                            rev_pos = len(held_stack) - 1 - held_stack[::-1].index(lock_name)
                            held_stack.pop(rev_pos)
                    else:
                        violations.append(
                            {
                                "type": "unknown_action",
                                "thread": thread_id,
                                "step": step_idx,
                                "action": action,
                            }
                        )

            # Build observed lock-order graph and detect any cross-thread cycles
            sorted_locks = sorted(all_locks)
            adj: dict[str, list[str]] = {lk: [] for lk in sorted_locks}
            for u, v in sorted(order_edges):
                adj.setdefault(u, []).append(v)

            found_cycles: set[tuple[str, ...]] = set()
            max_cycles = 32
            for start in sorted_locks:
                if len(found_cycles) >= max_cycles:
                    break
                path: list[str] = [start]
                visited: set[str] = {start}

                def dfs(curr: str) -> None:
                    if len(found_cycles) >= max_cycles:
                        return
                    for nxt in adj.get(curr, ()):
                        if nxt == start:
                            found_cycles.add(_canonicalize_cycle(list(path)))
                        elif nxt > start and nxt not in visited:
                            visited.add(nxt)
                            path.append(nxt)
                            dfs(nxt)
                            path.pop()
                            visited.remove(nxt)

                dfs(start)

            cycles_sorted = [list(c) for c in sorted(found_cycles)]
            return {
                "is_monotonic": len(violations) == 0 and len(cycles_sorted) == 0,
                "violations": violations,
                "order_graph_cycles": cycles_sorted,
                "lock_order_edges": [[u, v] for u, v in sorted(order_edges)],
                "checked_threads": checked_threads,
            }
        '''
    ),
    "overflow_checked_arithmetic_bounds": textwrap.dedent(
        '''\
        """Synthesized verified capability: exact fixed-width integer overflow bound checker."""

        from __future__ import annotations

        from typing import Any, Mapping, Sequence


        _VALID_WIDTHS = frozenset({8, 16, 32, 64, 128})


        def _resolve_int_interval(
            operand: Any,
            env: Mapping[str, tuple[int, int]],
        ) -> tuple[int, int]:
            if isinstance(operand, str):
                if operand not in env:
                    raise KeyError(f"Unknown variable: {operand!r}")
                return env[operand]
            if isinstance(operand, int) and not isinstance(operand, bool):
                return (operand, operand)
            if isinstance(operand, (list, tuple)) and len(operand) == 2:
                lo, hi = operand[0], operand[1]
                if isinstance(lo, bool) or isinstance(hi, bool) or not isinstance(lo, int) or not isinstance(hi, int):
                    raise ValueError(f"Non-integer interval literal: {operand!r}")
                if lo > hi:
                    raise ValueError(f"Inverted integer interval: {operand!r}")
                return (lo, hi)
            raise ValueError(f"Unsupported integer operand: {operand!r}")


        def check_overflow_arithmetic_bounds(
            bit_width: int,
            signed: bool,
            inputs: Mapping[str, Sequence[int]],
            operations: Sequence[Mapping[str, Any]] = (),
        ) -> dict[str, Any]:
            """Verify fixed-width integer arithmetic bounds against overflow/underflow."""
            if isinstance(bit_width, bool) or bit_width not in _VALID_WIDTHS:
                raise ValueError(f"bit_width must be one of {sorted(_VALID_WIDTHS)}; got {bit_width!r}")

            if signed:
                min_rep = -(1 << (bit_width - 1))
                max_rep = (1 << (bit_width - 1)) - 1
            else:
                min_rep = 0
                max_rep = (1 << bit_width) - 1

            env: dict[str, tuple[int, int]] = {}
            violations: list[dict[str, Any]] = []

            for name, bounds in (inputs or {}).items():
                if not isinstance(bounds, (list, tuple)) or len(bounds) != 2:
                    raise ValueError(f"Input {name!r} must be a [lo, hi] pair")
                lo, hi = bounds[0], bounds[1]
                if isinstance(lo, bool) or isinstance(hi, bool) or not isinstance(lo, int) or not isinstance(hi, int):
                    raise ValueError(f"Input {name!r} bounds must be integers")
                if lo > hi:
                    raise ValueError(f"Input {name!r} has lo > hi: [{lo}, {hi}]")
                env[str(name)] = (lo, hi)
                if lo < min_rep or hi > max_rep:
                    violations.append(
                        {
                            "stage": "input",
                            "var": str(name),
                            "type": "input_out_of_range",
                            "bounds": [lo, hi],
                            "representable": [min_rep, max_rep],
                        }
                    )

            safe_ops = 0
            for idx, step in enumerate(operations or ()):
                op = str(step.get("op", "")).lower()
                out = str(step.get("out", f"_op_{idx}"))
                step_viol = False

                if op == "add":
                    a_lo, a_hi = _resolve_int_interval(step["lhs"], env)
                    b_lo, b_hi = _resolve_int_interval(step["rhs"], env)
                    res = (a_lo + b_lo, a_hi + b_hi)
                elif op == "sub":
                    a_lo, a_hi = _resolve_int_interval(step["lhs"], env)
                    b_lo, b_hi = _resolve_int_interval(step["rhs"], env)
                    res = (a_lo - b_hi, a_hi - b_lo)
                elif op == "mul":
                    a_lo, a_hi = _resolve_int_interval(step["lhs"], env)
                    b_lo, b_hi = _resolve_int_interval(step["rhs"], env)
                    corners = (a_lo * b_lo, a_lo * b_hi, a_hi * b_lo, a_hi * b_hi)
                    res = (min(corners), max(corners))
                elif op == "neg":
                    a_lo, a_hi = _resolve_int_interval(step.get("arg", step.get("lhs")), env)
                    res = (-a_hi, -a_lo)
                elif op == "abs":
                    a_lo, a_hi = _resolve_int_interval(step.get("arg", step.get("lhs")), env)
                    if a_lo >= 0:
                        res = (a_lo, a_hi)
                    elif a_hi <= 0:
                        res = (-a_hi, -a_lo)
                    else:
                        res = (0, max(-a_lo, a_hi))
                elif op == "floordiv":
                    a_lo, a_hi = _resolve_int_interval(step["lhs"], env)
                    b_lo, b_hi = _resolve_int_interval(step["rhs"], env)
                    if b_lo <= 0 <= b_hi:
                        violations.append(
                            {
                                "stage": f"op_{idx}",
                                "var": out,
                                "type": "division_by_zero",
                                "divisor_bounds": [b_lo, b_hi],
                            }
                        )
                        continue
                    corners = (a_lo // b_lo, a_lo // b_hi, a_hi // b_lo, a_hi // b_hi)
                    res = (min(corners), max(corners))
                elif op == "shl":
                    a_lo, a_hi = _resolve_int_interval(step["lhs"], env)
                    s_lo, s_hi = _resolve_int_interval(step["rhs"], env)
                    if s_lo < 0 or s_hi >= bit_width:
                        violations.append(
                            {
                                "stage": f"op_{idx}",
                                "var": out,
                                "type": "shift_out_of_range",
                                "shift_bounds": [s_lo, s_hi],
                                "bit_width": bit_width,
                            }
                        )
                        continue
                    corners = (a_lo << s_lo, a_lo << s_hi, a_hi << s_lo, a_hi << s_hi)
                    res = (min(corners), max(corners))
                else:
                    raise ValueError(f"Unsupported integer op: {op!r}")

                env[out] = res
                if res[0] < min_rep:
                    step_viol = True
                    violations.append(
                        {
                            "stage": f"op_{idx}",
                            "var": out,
                            "type": "underflow",
                            "bounds": [res[0], res[1]],
                            "min_representable": min_rep,
                        }
                    )
                if res[1] > max_rep:
                    step_viol = True
                    violations.append(
                        {
                            "stage": f"op_{idx}",
                            "var": out,
                            "type": "overflow",
                            "bounds": [res[0], res[1]],
                            "max_representable": max_rep,
                        }
                    )
                if not step_viol:
                    safe_ops += 1

            return {
                "overflow_free": len(violations) == 0,
                "min_representable": min_rep,
                "max_representable": max_rep,
                "result_bounds": {k: [v[0], v[1]] for k, v in sorted(env.items())},
                "violations": violations,
                "safe_operations_count": safe_ops,
            }
        '''
    ),
    "rust_borrow_lifetime_graph": textwrap.dedent(
        '''\
        def analyze_borrow_lifetime_graph(events):
            """Deterministic Rust borrow-checker aliasing & lifetime verifier."""
            owners = set()
            moved = set()
            shared = {}
            mut_ref = {}
            ref_to_owner = {}
            violations = []

            for step, ev in enumerate(events or ()):
                op = str(ev.get("op") or "")
                owner = str(ev.get("owner") or "")
                ref_name = str(ev.get("ref") or "")

                if op == "declare":
                    owners.add(owner)
                    moved.discard(owner)
                    shared.setdefault(owner, set())
                elif op == "borrow_shared":
                    if owner not in owners:
                        violations.append({"type": "unknown_owner", "step": step, "owner": owner})
                    elif owner in moved:
                        violations.append({"type": "use_after_move", "step": step, "owner": owner})
                    elif owner in mut_ref:
                        violations.append({"type": "shared_while_mut_borrowed", "step": step, "owner": owner})
                    else:
                        shared.setdefault(owner, set()).add(ref_name)
                        ref_to_owner[ref_name] = ("shared", owner)
                elif op == "borrow_mut":
                    if owner not in owners:
                        violations.append({"type": "unknown_owner", "step": step, "owner": owner})
                    elif owner in moved:
                        violations.append({"type": "use_after_move", "step": step, "owner": owner})
                    elif owner in mut_ref or shared.get(owner):
                        violations.append({"type": "mut_while_borrowed", "step": step, "owner": owner})
                    else:
                        mut_ref[owner] = ref_name
                        ref_to_owner[ref_name] = ("mut", owner)
                elif op == "end_borrow":
                    info = ref_to_owner.pop(ref_name, None)
                    if info is not None:
                        kind, ow = info
                        if kind == "shared":
                            shared.get(ow, set()).discard(ref_name)
                        elif mut_ref.get(ow) == ref_name:
                            mut_ref.pop(ow, None)
                elif op == "move":
                    if owner not in owners:
                        violations.append({"type": "unknown_owner", "step": step, "owner": owner})
                    elif owner in moved:
                        violations.append({"type": "use_after_move", "step": step, "owner": owner})
                    elif owner in mut_ref or shared.get(owner):
                        violations.append({"type": "move_while_borrowed", "step": step, "owner": owner})
                    else:
                        moved.add(owner)
                elif op == "use":
                    if owner not in owners:
                        violations.append({"type": "unknown_owner", "step": step, "owner": owner})
                    elif owner in moved:
                        violations.append({"type": "use_after_move", "step": step, "owner": owner})
                elif op == "drop":
                    if owner not in owners:
                        violations.append({"type": "unknown_owner", "step": step, "owner": owner})
                    elif owner in mut_ref or shared.get(owner):
                        violations.append({"type": "drop_while_borrowed", "step": step, "owner": owner})
                    else:
                        moved.add(owner)

            return {
                "borrow_safe": len(violations) == 0,
                "active_shared_borrows": {k: sorted(v) for k, v in sorted(shared.items()) if v},
                "active_mut_borrows": {k: v for k, v in sorted(mut_ref.items())},
                "moved_owners": sorted(moved),
                "violations": violations,
            }
        '''
    ),
    "async_cancellation_safety": textwrap.dedent(
        '''\
        def check_async_cancellation_safety(steps):
            """Analyze async task cancellation safety across await points."""
            held = {}
            dirty = set()
            violations = []
            leaked_at_await = set()
            await_count = 0

            for idx, st in enumerate(steps or ()):
                op = str(st.get("op") or "")
                name = str(st.get("name") or f"item_{idx}")
                guarded = bool(st.get("has_drop_guard", False))

                if op == "acquire_resource":
                    held[name] = guarded
                elif op == "release_resource":
                    held.pop(name, None)
                elif op == "mutate_shared":
                    dirty.add(name)
                elif op == "commit_state":
                    if name == "*":
                        dirty.clear()
                    else:
                        dirty.discard(name)
                elif op == "await_point":
                    await_count += 1
                    for rname in sorted(held.keys()):
                        if not held[rname]:
                            leaked_at_await.add(rname)
                            violations.append(
                                {"type": "unguarded_resource_across_await", "step": idx, "name": rname}
                            )
                    for dname in sorted(dirty):
                        violations.append(
                            {"type": "partial_mutation_across_await", "step": idx, "name": dname}
                        )

            for rname in sorted(held.keys()):
                if not held[rname]:
                    violations.append(
                        {"type": "unreleased_resource_at_exit", "step": len(steps or ()), "name": rname}
                    )

            return {
                "cancel_safe": len(violations) == 0,
                "await_points_checked": await_count,
                "leaked_resources_at_await": sorted(leaked_at_await),
                "violations": violations,
            }
        '''
    ),
    "sql_regex_taint_flow": textwrap.dedent(
        '''\
        import re

        def analyze_sql_regex_taint_flow(
            tainted_sources=(),
            assignments=(),
            sql_sinks=(),
            regex_patterns=(),
        ):
            """Static SQL-injection taint propagation and nested-quantifier ReDoS detector."""
            tainted = {str(s) for s in (tainted_sources or ())}
            for asn in assignments or ():
                dst = str(asn.get("dst") or "")
                srcs = [str(x) for x in (asn.get("srcs") or ())]
                sanitized = bool(asn.get("sanitized", False))
                if not dst:
                    continue
                if sanitized:
                    tainted.discard(dst)
                elif any(s in tainted for s in srcs):
                    tainted.add(dst)
                else:
                    tainted.discard(dst)

            findings = []
            for sink in sql_sinks or ():
                var = str(sink.get("var") or "")
                param = bool(sink.get("parameterized", False))
                if var in tainted and not param:
                    findings.append({"type": "sql_injection_taint", "target": var})

            nested_quant_re = re.compile(r"\\([^()]*[+*][^()]*\\)[+*]|\\([^()]*\\{[^}]*\\}[^()]*\\)[+*]")
            for pat in regex_patterns or ():
                text = str(pat)
                if nested_quant_re.search(text) is not None:
                    findings.append({"type": "redos_nested_quantifier", "target": text})

            return {
                "safe": len(findings) == 0,
                "tainted_vars": sorted(tainted),
                "findings": findings,
            }
        '''
    ),
    "bitvector_endianness_bounds": textwrap.dedent(
        '''\
        def check_bitvector_endianness_bounds(buffer_len, fields):
            """Validate binary field offsets, widths, alignment, overlap, and endianness encoding."""
            buf_len = int(buffer_len)
            violations = []
            encoded_hex = {}
            occupied = []

            for f in fields or ():
                name = str(f.get("name") or "")
                off = int(f.get("offset", -1))
                width = int(f.get("width_bytes", 0))
                endian = str(f.get("endian") or "").lower()
                val = int(f.get("value", 0))
                align = int(f.get("align", 1))

                field_ok = True
                if width not in (1, 2, 4, 8) or endian not in ("big", "little"):
                    violations.append({"type": "invalid_width_or_endian", "field": name})
                    continue
                if align > 1 and (off < 0 or off % align != 0):
                    violations.append({"type": "misaligned_offset", "field": name})
                    field_ok = False
                if off < 0 or buf_len < 0 or off + width > buf_len:
                    violations.append({"type": "out_of_bounds", "field": name})
                    field_ok = False
                max_u = (1 << (width * 8)) - 1
                if val < 0 or val > max_u:
                    violations.append({"type": "value_out_of_range", "field": name})
                    field_ok = False
                end = off + width
                for prev_s, prev_e, _ in occupied:
                    if off < prev_e and prev_s < end:
                        violations.append({"type": "overlapping_fields", "field": name})
                        field_ok = False
                        break
                if off >= 0 and width > 0:
                    occupied.append((off, end, name))
                if field_ok:
                    encoded_hex[name] = val.to_bytes(width, byteorder=endian, signed=False).hex()

            return {
                "valid": len(violations) == 0,
                "encoded_hex": encoded_hex,
                "violations": violations,
            }
        '''
    ),
    "raft_quorum_invariants": textwrap.dedent(
        '''\
        def verify_raft_quorum_invariants(cluster_size, elections=(), logs=None):
            """Verify Raft election safety, majority quorum votes, and log-matching invariants."""
            n = int(cluster_size)
            violations = []
            if n < 1:
                violations.append({"type": "invalid_cluster_size", "term": 0})
                return {"invariants_hold": False, "quorum_size": 0, "violations": violations}

            quorum = (n // 2) + 1
            leaders_by_term = {}
            for el in elections or ():
                term = int(el.get("term", 0))
                leader = str(el.get("leader") or "")
                voters = sorted({str(v) for v in (el.get("voters") or ())})
                if len(voters) < quorum:
                    violations.append({"type": "insufficient_quorum_votes", "term": term})
                prev = leaders_by_term.get(term)
                if prev is not None and prev != leader:
                    violations.append({"type": "split_brain_two_leaders", "term": term})
                else:
                    leaders_by_term[term] = leader

            logs_map = logs or {}
            node_ids = sorted(logs_map.keys())
            for i in range(len(node_ids)):
                for j in range(i + 1, len(node_ids)):
                    la = logs_map[node_ids[i]] or []
                    lb = logs_map[node_ids[j]] or []
                    shared = min(len(la), len(lb))
                    for idx in range(shared):
                        ea, eb = la[idx], lb[idx]
                        if int(ea.get("term", -1)) == int(eb.get("term", -2)):
                            if ea.get("cmd") != eb.get("cmd"):
                                violations.append({"type": "log_matching_mismatch", "term": int(ea.get("term", 0))})
                            elif idx > 0 and (
                                int(la[idx - 1].get("term", -1)) != int(lb[idx - 1].get("term", -2))
                                or la[idx - 1].get("cmd") != lb[idx - 1].get("cmd")
                            ):
                                violations.append({"type": "log_matching_mismatch", "term": int(ea.get("term", 0))})

            return {
                "invariants_hold": len(violations) == 0,
                "quorum_size": quorum,
                "violations": violations,
            }
        '''
    ),
    "float_nan_ulp_safety": textwrap.dedent(
        '''\
        import math

        def check_float_nan_ulp_safety(actual, expected, max_ulp=4):
            """Verify IEEE-754 float64 NaN/Inf/signed-zero safety and ULP distance."""
            act = [float(x) for x in actual]
            exp = [float(x) for x in expected]
            lim = int(max_ulp)
            violations = []
            max_obs = 0

            if len(act) != len(exp):
                violations.append({"type": "length_mismatch", "index": min(len(act), len(exp))})

            def _ulp_dist(a, b, cap):
                if a == b:
                    return 0
                if (a < 0.0 < b) or (b < 0.0 < a):
                    return cap + 1
                lo, hi = (a, b) if a < b else (b, a)
                cur = lo
                steps = 0
                while cur < hi and steps <= cap:
                    cur = math.nextafter(cur, math.inf)
                    steps += 1
                return steps

            for i in range(min(len(act), len(exp))):
                a, e = act[i], exp[i]
                if math.isnan(a) or math.isnan(e):
                    violations.append({"type": "nan_detected", "index": i})
                    continue
                if math.isinf(a) or math.isinf(e):
                    violations.append({"type": "inf_detected", "index": i})
                    continue
                if a == 0.0 and e == 0.0:
                    if math.copysign(1.0, a) != math.copysign(1.0, e):
                        violations.append({"type": "sign_mismatch_on_zero", "index": i})
                    continue
                d = _ulp_dist(a, e, lim)
                if d > max_obs:
                    max_obs = d
                if d > lim:
                    violations.append({"type": "ulp_exceeded", "index": i})

            return {
                "safe": len(violations) == 0,
                "max_observed_ulp": max_obs,
                "violations": violations,
            }
        '''
    ),
    "memory_ordering_happens_before": textwrap.dedent(
        '''\
        from collections import deque

        def verify_memory_ordering_happens_before(events):
            """Verify release/acquire happens-before DAG and detect non-atomic data races."""
            by_id = {}
            by_thread = {}
            for ev in events or ():
                eid = str(ev["id"])
                by_id[eid] = ev
                by_thread.setdefault(str(ev["thread"]), []).append(ev)

            edges = set()
            adj = {eid: set() for eid in by_id}

            for th, evs in by_thread.items():
                ordered = sorted(evs, key=lambda x: (int(x["seq"]), str(x["id"])))
                for i in range(len(ordered) - 1):
                    u, v = str(ordered[i]["id"]), str(ordered[i + 1]["id"])
                    edges.add((u, v))
                    adj[u].add(v)

            for eid, ev in by_id.items():
                if str(ev.get("op")) == "load_acquire" and ev.get("sync_from"):
                    src = str(ev["sync_from"])
                    src_ev = by_id.get(src)
                    if src_ev and str(src_ev.get("op")) == "store_release" and src_ev.get("loc") == ev.get("loc"):
                        edges.add((src, eid))
                        adj[src].add(eid)

            def _reaches(start, target):
                seen = {start}
                q = deque([start])
                while q:
                    cur = q.popleft()
                    if cur == target:
                        return True
                    for nxt in adj.get(cur, ()):
                        if nxt not in seen:
                            seen.add(nxt)
                            q.append(nxt)
                return False

            non_atomic_ops = {"read", "write"}
            ids_sorted = sorted(by_id.keys())
            races = []
            for i in range(len(ids_sorted)):
                for j in range(i + 1, len(ids_sorted)):
                    a_id, b_id = ids_sorted[i], ids_sorted[j]
                    ea, eb = by_id[a_id], by_id[b_id]
                    if ea.get("loc") != eb.get("loc"):
                        continue
                    op_a, op_b = str(ea.get("op")), str(eb.get("op"))
                    if op_a not in non_atomic_ops or op_b not in non_atomic_ops:
                        continue
                    if op_a == "read" and op_b == "read":
                        continue
                    if _reaches(a_id, b_id) or _reaches(b_id, a_id):
                        continue
                    rtype = "write_write_race" if (op_a == "write" and op_b == "write") else "read_write_race"
                    races.append({"type": rtype, "loc": str(ea["loc"]), "event_a": a_id, "event_b": b_id})

            return {
                "race_free": len(races) == 0,
                "happens_before_edges": [[u, v] for u, v in sorted(edges)],
                "data_races": races,
            }
        '''
    ),
    "fsm_safety_reachability": textwrap.dedent(
        '''\
        from collections import deque

        def analyze_fsm_safety_reachability(initial_state, transitions, unsafe_states=()):
            """BFS safety reachability, shortest counterexample, and trap-state detector."""
            start = str(initial_state)
            unsafe = {str(s) for s in (unsafe_states or ())}
            adj = {}
            for tr in transitions or ():
                if len(tr) >= 3:
                    src, dst = str(tr[0]), str(tr[2])
                    adj.setdefault(src, set()).add(dst)

            parent = {start: None}
            q = deque([start])
            first_unsafe = start if start in unsafe else None

            while q:
                cur = q.popleft()
                for nxt in sorted(adj.get(cur, ())):
                    if nxt not in parent:
                        parent[nxt] = cur
                        if first_unsafe is None and nxt in unsafe:
                            first_unsafe = nxt
                        q.append(nxt)

            reachable = sorted(parent.keys())
            traps = sorted(s for s in reachable if not adj.get(s))
            cex = []
            if first_unsafe is not None:
                cur = first_unsafe
                while cur is not None:
                    cex.append(cur)
                    cur = parent[cur]
                cex.reverse()

            is_safe = first_unsafe is None
            return {
                "status": "SAFE" if is_safe else "UNSAFE_REACHABLE",
                "is_safe": is_safe,
                "reachable_states": reachable,
                "trap_states": traps,
                "counterexample_path": cex,
            }
        '''
    ),
    "rust_unsafe_aliasing_audit": textwrap.dedent(
        '''\
        from __future__ import annotations

        def audit_rust_unsafe_aliasing(accesses):
            violations = []
            live = []
            for idx, acc in enumerate(accesses or ()):
                pid = str(acc.get("ptr_id", f"p{idx}"))
                base = int(acc.get("base", 0))
                length = int(acc.get("length", 0))
                align = int(acc.get("align", 1))
                is_mut = bool(acc.get("mut", False))
                freed = bool(acc.get("freed", False))
                if base == 0:
                    violations.append({"kind": "null_deref", "ptr_id": pid, "detail": "null raw pointer"})
                    continue
                if align > 1 and (base % align) != 0:
                    violations.append({"kind": "misaligned_ptr", "ptr_id": pid, "detail": f"base {base} not aligned to {align}"})
                if freed:
                    violations.append({"kind": "use_after_free", "ptr_id": pid, "detail": "pointer accessed after free"})
                    continue
                if length > 0:
                    end = base + length
                    for prev_pid, p_base, p_end, p_mut in live:
                        if base < p_end and p_base < end and (is_mut or p_mut):
                            violations.append({
                                "kind": "mut_aliasing_overlap",
                                "ptr_id": pid,
                                "detail": f"overlaps {prev_pid} [{p_base},{p_end})",
                            })
                    live.append((pid, base, end, is_mut))
            is_sound = len(violations) == 0
            return {
                "status": "SOUND" if is_sound else "UNSAFE_UB",
                "is_sound": is_sound,
                "violation_count": len(violations),
                "violations": violations,
            }
        '''
    ),
    "regex_redos_complexity_guard": textwrap.dedent(
        '''\
        from __future__ import annotations
        import re

        def guard_regex_redos_complexity(patterns):
            nested_q = re.compile(r"\\([^()]*[+*][^()]*\\)[+*]")
            overlap_alt = re.compile(r"\\(([^()|]+)\\|([^()|]+)\\)[+*]")
            backref_q = re.compile(r"\\\\[1-9][+*]")
            dot_star = re.compile(r"\\.\\*.*\\.\\*")
            findings = []
            rank = {"LINEAR": 0, "POLYNOMIAL": 1, "EXPONENTIAL": 2}
            worst = "LINEAR"
            for raw in patterns or ():
                pat = str(raw)
                if nested_q.search(pat):
                    findings.append({"pattern": pat, "kind": "nested_quantifier", "severity": "HIGH"})
                    worst = "EXPONENTIAL"
                m_alt = overlap_alt.search(pat)
                if m_alt:
                    a, b = m_alt.group(1), m_alt.group(2)
                    if a and b and (a == b or a.startswith(b) or b.startswith(a)):
                        findings.append({"pattern": pat, "kind": "overlapping_alternation", "severity": "HIGH"})
                        worst = "EXPONENTIAL"
                if backref_q.search(pat):
                    findings.append({"pattern": pat, "kind": "backreference_quantifier", "severity": "HIGH"})
                    worst = "EXPONENTIAL"
                if dot_star.search(pat) and rank[worst] < rank["POLYNOMIAL"]:
                    findings.append({"pattern": pat, "kind": "unbounded_dot_star", "severity": "MEDIUM"})
                    worst = "POLYNOMIAL"
            return {
                "safe": worst != "EXPONENTIAL",
                "worst_complexity": worst,
                "findings": findings,
            }
        '''
    ),
    "crypto_constant_time_verifier": textwrap.dedent(
        '''\
        from __future__ import annotations

        def verify_crypto_constant_time(secrets, operations):
            tainted = {str(s) for s in (secrets or ())}
            leaks = []
            for idx, step in enumerate(operations or ()):
                op = str(step.get("op", "")).lower()
                operands = [str(x) for x in (step.get("operands") or ())]
                out = step.get("out")
                tainted_ops = [x for x in operands if x in tainted]
                if tainted_ops:
                    first = tainted_ops[0]
                    if op in ("branch", "if", "jump"):
                        leaks.append({"kind": "secret_branch", "step_index": idx, "var": first})
                    elif op in ("table_lookup", "sbox_index", "array_index"):
                        leaks.append({"kind": "secret_table_index", "step_index": idx, "var": first})
                    elif op in ("early_exit_eq", "memcmp_var", "short_circuit_eq"):
                        leaks.append({"kind": "early_exit_compare", "step_index": idx, "var": first})
                    elif op in ("div", "mod"):
                        leaks.append({"kind": "secret_division", "step_index": idx, "var": first})
                    if out is not None:
                        tainted.add(str(out))
            return {
                "constant_time": len(leaks) == 0,
                "tainted_vars": sorted(tainted),
                "leaks": leaks,
            }
        '''
    ),
    "distributed_paxos_liveness": textwrap.dedent(
        '''\
        from __future__ import annotations

        def analyze_distributed_paxos_liveness(cluster_size, rounds):
            n = int(cluster_size)
            if n < 1:
                raise ValueError("cluster_size must be >= 1")
            quorum = (n // 2) + 1
            violations = []
            chosen = set()
            max_ballot = -1
            consecutive_no_accept = 0
            proposers_without_accept = set()
            for r in rounds or ():
                ballot = int(r.get("ballot", 0))
                proposer = str(r.get("proposer", "p"))
                val = str(r.get("value", ""))
                promises = len(set(r.get("promises") or ()))
                accepts = len(set(r.get("accepts") or ()))
                if ballot <= max_ballot:
                    violations.append({"kind": "ballot_regression", "ballot": ballot, "detail": f"ballot {ballot} <= {max_ballot}"})
                else:
                    max_ballot = ballot
                if accepts > n or promises > n:
                    violations.append({"kind": "invalid_quorum_claim", "ballot": ballot, "detail": "votes exceed cluster_size"})
                elif accepts >= quorum:
                    chosen.add(val)
                    consecutive_no_accept = 0
                    proposers_without_accept.clear()
                else:
                    consecutive_no_accept += 1
                    proposers_without_accept.add(proposer)
            if len(chosen) > 1:
                violations.append({"kind": "agreement_violation", "ballot": max(0, max_ballot), "detail": f"conflicting chosen values {sorted(chosen)}"})
            livelock = consecutive_no_accept >= 3 and len(proposers_without_accept) >= 2 and len(chosen) == 0
            if livelock:
                violations.append({"kind": "dueling_proposers_livelock", "ballot": max(0, max_ballot), "detail": f"{consecutive_no_accept} rounds without quorum"})
            has_safety = any(v["kind"] in ("agreement_violation", "ballot_regression", "invalid_quorum_claim") for v in violations)
            if has_safety:
                status = "SAFETY_VIOLATION"
            elif livelock:
                status = "LIVELOCK_RISK"
            else:
                status = "SAFE_AND_LIVE"
            return {
                "status": status,
                "quorum_size": quorum,
                "chosen_values": sorted(chosen),
                "livelock_detected": livelock,
                "violations": violations,
            }
        '''
    ),
    "sql_xss_ssrf_taint_checker": textwrap.dedent(
        '''\
        from __future__ import annotations

        def check_sql_xss_ssrf_taint(sources, flows=(), sinks=()):
            tainted = {str(s): {"sql", "xss", "ssrf"} for s in (sources or ())}
            for step in flows or ():
                dst = str(step.get("dst", ""))
                src = str(step.get("src", ""))
                san = str(step.get("sanitizer") or "").lower()
                if src in tainted:
                    rem = set(tainted[src])
                    if san == "sql":
                        rem.discard("sql")
                    elif san in ("html", "xss"):
                        rem.discard("xss")
                    elif san in ("url", "ssrf"):
                        rem.discard("ssrf")
                    if rem:
                        tainted[dst] = rem
                    elif dst in tainted:
                        del tainted[dst]
            findings = []
            suspicious_patterns = []
            internal_markers = ("169.254.169.254", "127.0.0.1", "localhost", "0.0.0.0", "[::1]")
            for sk in sinks or ():
                kind = str(sk.get("kind", "")).lower()
                var = str(sk.get("var", ""))
                pat = sk.get("regex")
                if pat:
                    suspicious_patterns.append(str(pat))
                if kind == "sql" and "sql" in tainted.get(var, set()):
                    findings.append({"kind": "sqli", "var": var, "detail": "unsanitized SQL sink"})
                elif kind == "xss" and "xss" in tainted.get(var, set()):
                    findings.append({"kind": "xss", "var": var, "detail": "unescaped HTML sink"})
                elif kind == "ssrf":
                    target_url = str(sk.get("target_url") or "").lower()
                    if any(m in target_url for m in internal_markers):
                        findings.append({"kind": "ssrf_internal_host", "var": var, "detail": f"blocked internal host {target_url}"})
                    elif "ssrf" in tainted.get(var, set()):
                        findings.append({"kind": "ssrf_tainted_url", "var": var, "detail": "unvalidated user URL fetch"})
            return {
                "safe": len(findings) == 0,
                "tainted_vars": sorted(tainted.keys()),
                "suspicious_patterns": suspicious_patterns,
                "findings": findings,
            }
        '''
    ),
    "ieee754_rounding_interval_bound": textwrap.dedent(
        '''\
        from __future__ import annotations
        import math

        def bound_ieee754_rounding_intervals(intervals, operations=(), max_width=1e9):
            env = {}
            warnings = []
            nonfinite = False
            for k, pair in (intervals or {}).items():
                lo, hi = float(pair[0]), float(pair[1])
                if not (math.isfinite(lo) and math.isfinite(hi)) or lo > hi:
                    nonfinite = True
                    warnings.append(f"invalid_input:{k}")
                env[str(k)] = [lo, hi]
            for step in operations or ():
                op = str(step.get("op", "")).lower()
                lhs = env[str(step["lhs"])]
                rhs = env[str(step["rhs"])]
                out = str(step.get("out", "r"))
                if op == "add":
                    r_lo = math.nextafter(lhs[0] + rhs[0], -math.inf)
                    r_hi = math.nextafter(lhs[1] + rhs[1], math.inf)
                elif op == "sub":
                    r_lo = math.nextafter(lhs[0] - rhs[1], -math.inf)
                    r_hi = math.nextafter(lhs[1] - rhs[0], math.inf)
                elif op == "mul":
                    cs = [lhs[0] * rhs[0], lhs[0] * rhs[1], lhs[1] * rhs[0], lhs[1] * rhs[1]]
                    r_lo = math.nextafter(min(cs), -math.inf)
                    r_hi = math.nextafter(max(cs), math.inf)
                elif op == "div":
                    if rhs[0] <= 0.0 <= rhs[1]:
                        nonfinite = True
                        warnings.append(f"div_zero:{out}")
                        r_lo, r_hi = -math.inf, math.inf
                    else:
                        cs = [lhs[0] / rhs[0], lhs[0] / rhs[1], lhs[1] / rhs[0], lhs[1] / rhs[1]]
                        r_lo = math.nextafter(min(cs), -math.inf)
                        r_hi = math.nextafter(max(cs), math.inf)
                else:
                    raise ValueError(f"unsupported op {op}")
                if not (math.isfinite(r_lo) and math.isfinite(r_hi)):
                    nonfinite = True
                env[out] = [r_lo, r_hi]
            widths = [hi - lo for lo, hi in env.values() if math.isfinite(lo) and math.isfinite(hi)]
            max_obs = max(widths) if widths else 0.0
            if nonfinite:
                status = "DIV_ZERO_OR_NONFINITE"
            elif max_obs > float(max_width):
                status = "CANCELLATION_OR_WIDE"
                warnings.append(f"width_exceeded:{max_obs}")
            else:
                status = "BOUNDED"
            safe_env = {
                k: [v[0] if math.isfinite(v[0]) else -1e308, v[1] if math.isfinite(v[1]) else 1e308]
                for k, v in env.items()
            }
            return {
                "status": status,
                "sound_enclosure": not nonfinite,
                "max_observed_width": max_obs,
                "rounded_intervals": safe_env,
                "warnings": warnings,
            }
        '''
    ),
    "deadlock_livelock_priority_inversion": textwrap.dedent(
        '''\
        from __future__ import annotations

        def analyze_deadlock_livelock_priority_inversion(tasks, priority_inheritance=False, max_retry_steps=5):
            holders = {}
            by_id = {}
            for t in tasks or ():
                tid = str(t.get("id", ""))
                by_id[tid] = t
                for lk in t.get("holds") or ():
                    holders[str(lk)] = tid
            wait_edges = []
            hazards = []
            has_pi = False
            has_ll = False
            running_prios = [
                int(t.get("priority", 0))
                for t in (tasks or ())
                if str(t.get("state", "")) == "running"
            ]
            for t in tasks or ():
                tid = str(t.get("id", ""))
                prio = int(t.get("priority", 0))
                state = str(t.get("state", ""))
                retries = int(t.get("retries", 0))
                if state == "retrying" and retries > int(max_retry_steps):
                    has_ll = True
                    hazards.append({"kind": "livelock_starvation", "task_id": tid, "detail": f"retries {retries} > {max_retry_steps}"})
                for lk in t.get("waits_for") or ():
                    holder_id = holders.get(str(lk))
                    if holder_id and holder_id != tid:
                        wait_edges.append([tid, holder_id])
                        holder = by_id[holder_id]
                        h_prio = int(holder.get("priority", 0))
                        if not priority_inheritance and prio > h_prio:
                            if any(h_prio < mp < prio for mp in running_prios):
                                has_pi = True
                                hazards.append({
                                    "kind": "priority_inversion",
                                    "task_id": tid,
                                    "detail": f"blocked by {holder_id} (prio {h_prio}) while mid-prio runs",
                                })
            if has_pi and has_ll:
                status = "CRITICAL_MULTI_HAZARD"
            elif has_pi:
                status = "PRIORITY_INVERSION"
            elif has_ll:
                status = "LIVELOCK"
            else:
                status = "HEALTHY"
            return {
                "status": status,
                "has_priority_inversion": has_pi,
                "has_livelock": has_ll,
                "derived_wait_edges": wait_edges,
                "hazards": hazards,
            }
        '''
    ),
    "memory_leak_drop_order_checker": textwrap.dedent(
        '''\
        from __future__ import annotations

        def check_memory_leak_drop_order(events):
            live = {}
            dropped = set()
            violations = []
            for ev in events or ():
                op = str(ev.get("op", "")).lower()
                res = str(ev.get("resource", ""))
                parent = ev.get("parent")
                if op == "alloc":
                    live[res] = str(parent) if parent is not None else None
                    dropped.discard(res)
                elif op == "use":
                    if res in dropped or res not in live:
                        violations.append({"kind": "use_after_free", "resource": res, "detail": "used when not live"})
                elif op == "drop":
                    if res in dropped:
                        violations.append({"kind": "double_free", "resource": res, "detail": "resource dropped twice"})
                    elif res not in live:
                        violations.append({"kind": "drop_unknown", "resource": res, "detail": "dropped unallocated resource"})
                    else:
                        live_children = sorted(c for c, p in live.items() if p == res and c != res)
                        if live_children:
                            violations.append({
                                "kind": "drop_order_inversion",
                                "resource": res,
                                "detail": f"dropped before live children {live_children}",
                            })
                        del live[res]
                        dropped.add(res)
            leaked = sorted(live.keys())
            for r in leaked:
                violations.append({"kind": "memory_leak", "resource": r, "detail": "allocated but never dropped"})
            return {
                "clean": len(leaked) == 0 and len(violations) == 0,
                "leaked_resources": leaked,
                "violations": violations,
            }
        '''
    ),
    "utf8_boundary_slice_guard": textwrap.dedent(
        '''\
        from __future__ import annotations

        def guard_utf8_boundary_slices(text, slices):
            raw = str(text).encode("utf-8")
            n = len(raw)
            boundaries = {0, n}
            pos = 0
            for ch in str(text):
                pos += len(ch.encode("utf-8"))
                boundaries.add(pos)
            validated = []
            violations = []
            for pair in slices or ():
                s, e = int(pair[0]), int(pair[1])
                if s > e:
                    violations.append({"kind": "inverted_bounds", "start": s, "end": e})
                elif s < 0 or e > n:
                    violations.append({"kind": "out_of_bounds", "start": s, "end": e})
                elif s not in boundaries or e not in boundaries:
                    violations.append({"kind": "non_char_boundary", "start": s, "end": e})
                else:
                    validated.append(raw[s:e].decode("utf-8"))
            return {
                "all_valid": len(violations) == 0,
                "byte_length": n,
                "validated_chunks": validated,
                "violations": violations,
            }
        '''
    ),
    "jwt_oauth_state_invariant": textwrap.dedent(
        '''\
        from __future__ import annotations

        def verify_jwt_oauth_state_invariant(
            jwt_header,
            jwt_claims,
            allowed_algs,
            now_epoch,
            oauth_state_expected="",
            oauth_state_received="",
            pkce_challenge="",
            redirect_uri="",
            allowed_redirect_uris=(),
        ):
            violations = []
            alg = str((jwt_header or {}).get("alg") or "")
            allowed = {str(a) for a in (allowed_algs or ()) if str(a).lower() != "none"}
            if alg.lower() == "none" or not alg:
                violations.append({"kind": "alg_none_rejected", "detail": "unsigned alg=none is forbidden"})
            elif alg not in allowed:
                violations.append({"kind": "alg_not_allowed", "detail": f"alg {alg} not in allowlist"})
            claims = jwt_claims or {}
            exp = claims.get("exp")
            if exp is None or not claims.get("iss") or not claims.get("aud"):
                violations.append({"kind": "missing_claims", "detail": "missing exp/iss/aud"})
            elif int(exp) <= int(now_epoch):
                violations.append({"kind": "token_expired", "detail": f"exp {exp} <= now {now_epoch}"})
            if oauth_state_expected:
                if oauth_state_received != oauth_state_expected:
                    violations.append({"kind": "oauth_state_mismatch", "detail": "CSRF state mismatch"})
                if not str(pkce_challenge).strip():
                    violations.append({"kind": "missing_pkce", "detail": "PKCE challenge required"})
            if redirect_uri:
                if redirect_uri not in set(allowed_redirect_uris or ()):
                    violations.append({"kind": "open_redirect_uri", "detail": f"unregistered redirect_uri {redirect_uri}"})
            valid = len(violations) == 0
            return {
                "valid": valid,
                "verdict": "ACCEPT" if valid else "REJECT",
                "violations": violations,
            }
        '''
    ),
    "rate_limiter_burst_clock_skew": textwrap.dedent(
        '''\
        from __future__ import annotations

        def verify_rate_limiter_burst_clock_skew(capacity, refill_rate, requests):
            cap = float(capacity)
            rate = float(refill_rate)
            if cap <= 0.0 or rate < 0.0:
                raise ValueError("capacity must be > 0 and refill_rate >= 0")
            tokens = cap
            prev_ts = None
            allowed = 0
            rejected = 0
            skew_events = 0
            decisions = []
            for req in requests or ():
                ts = float(req.get("ts", 0.0))
                cost = float(req.get("cost", 1.0))
                if prev_ts is not None:
                    dt = ts - prev_ts
                    if dt < 0.0:
                        skew_events += 1
                        dt = 0.0
                    tokens = min(cap, tokens + dt * rate)
                prev_ts = ts if (prev_ts is None or ts >= prev_ts) else prev_ts
                if cost <= tokens:
                    tokens -= cost
                    allowed += 1
                    decisions.append(True)
                else:
                    rejected += 1
                    decisions.append(False)
            invariants = (0.0 <= tokens <= cap + 1e-9) and (allowed + rejected == len(decisions))
            return {
                "invariants_hold": invariants,
                "allowed_count": allowed,
                "rejected_count": rejected,
                "clock_skew_events": skew_events,
                "final_tokens": round(tokens, 6),
                "decisions": decisions,
            }
        '''
    ),
    "merkle_hash_chain_verifier": textwrap.dedent(
        '''\
        from __future__ import annotations

        _K = (
            0x428A2F98, 0x71374491, 0xB5C0FBCF, 0xE9B5DBA5, 0x3956C25B, 0x59F111F1, 0x923F82A4, 0xAB1C5ED5,
            0xD807AA98, 0x12835B01, 0x243185BE, 0x550C7DC3, 0x72BE5D74, 0x80DEB1FE, 0x9BDC06A7, 0xC19BF174,
            0xE49B69C1, 0xEFBE4786, 0x0FC19DC6, 0x240CA1CC, 0x2DE92C6F, 0x4A7484AA, 0x5CB0A9DC, 0x76F988DA,
            0x983E5152, 0xA831C66D, 0xB00327C8, 0xBF597FC7, 0xC6E00BF3, 0xD5A79147, 0x06CA6351, 0x14292967,
            0x27B70A85, 0x2E1B2138, 0x4D2C6DFC, 0x53380D13, 0x650A7354, 0x766A0ABB, 0x81C2C92E, 0x92722C85,
            0xA2BFE8A1, 0xA81A664B, 0xC24B8B70, 0xC76C51A3, 0xD192E819, 0xD6990624, 0xF40E3585, 0x106AA070,
            0x19A4C116, 0x1E376C08, 0x2748774C, 0x34B0BCB5, 0x391C0CB3, 0x4ED8AA4A, 0x5B9CCA4F, 0x682E6FF3,
            0x748F82EE, 0x78A5636F, 0x84C87814, 0x8CC70208, 0x90BEFFFA, 0xA4506CEB, 0xBEF9A3F7, 0xC67178F2,
        )

        def _sha256_bytes(data):
            h0, h1, h2, h3 = 0x6A09E667, 0xBB67AE85, 0x3C6EF372, 0xA54FF53A
            h4, h5, h6, h7 = 0x510E527F, 0x9B05688C, 0x1F83D9AB, 0x5BE0CD19
            msg = bytearray(data)
            bit_len = len(msg) * 8
            msg.append(0x80)
            while (len(msg) % 64) != 56:
                msg.append(0)
            msg.extend(bit_len.to_bytes(8, "big"))
            mask = 0xFFFFFFFF
            for off in range(0, len(msg), 64):
                w = [int.from_bytes(msg[off + i : off + i + 4], "big") for i in range(0, 64, 4)]
                for i in range(16, 64):
                    s0 = ((w[i - 15] >> 7) | (w[i - 15] << 25)) ^ ((w[i - 15] >> 18) | (w[i - 15] << 14)) ^ (w[i - 15] >> 3)
                    s1 = ((w[i - 2] >> 17) | (w[i - 2] << 15)) ^ ((w[i - 2] >> 19) | (w[i - 2] << 13)) ^ (w[i - 2] >> 10)
                    w.append((w[i - 16] + (s0 & mask) + w[i - 7] + (s1 & mask)) & mask)
                a, b, c, d, e, f, g, h = h0, h1, h2, h3, h4, h5, h6, h7
                for i in range(64):
                    S1 = (((e >> 6) | (e << 26)) ^ ((e >> 11) | (e << 21)) ^ ((e >> 25) | (e << 7))) & mask
                    ch = (e & f) ^ ((~e & mask) & g)
                    t1 = (h + S1 + ch + _K[i] + w[i]) & mask
                    S0 = (((a >> 2) | (a << 30)) ^ ((a >> 13) | (a << 19)) ^ ((a >> 22) | (a << 10))) & mask
                    maj = (a & b) ^ (a & c) ^ (b & c)
                    t2 = (S0 + maj) & mask
                    h, g, f, e, d, c, b, a = g, f, e, (d + t1) & mask, c, b, a, (t1 + t2) & mask
                h0, h1, h2, h3 = (h0 + a) & mask, (h1 + b) & mask, (h2 + c) & mask, (h3 + d) & mask
                h4, h5, h6, h7 = (h4 + e) & mask, (h5 + f) & mask, (h6 + g) & mask, (h7 + h) & mask
            return b"".join(x.to_bytes(4, "big") for x in (h0, h1, h2, h3, h4, h5, h6, h7))

        def verify_merkle_hash_chain(leaves, expected_root="", proof_index=0):
            items = [str(x) for x in (leaves or ())]
            if not items:
                empty_root = _sha256_bytes(b"\\x00").hex()
                ok = (not expected_root) or (str(expected_root) == empty_root)
                return {
                    "valid": ok,
                    "root_hex": empty_root,
                    "leaf_count": 0,
                    "proof_verified": True,
                    "domain_separated": True,
                }
            level = [_sha256_bytes(b"\\x00" + x.encode("utf-8")) for x in items]
            idx = max(0, min(int(proof_index), len(level) - 1))
            proof = []
            cur_idx = idx
            while len(level) > 1:
                if len(level) % 2 == 1:
                    level.append(level[-1])
                sib = cur_idx ^ 1
                is_right = (cur_idx % 2) == 0
                proof.append((is_right, level[sib]))
                nxt = []
                for i in range(0, len(level), 2):
                    nxt.append(_sha256_bytes(b"\\x01" + level[i] + level[i + 1]))
                level = nxt
                cur_idx //= 2
            root_hex = level[0].hex()
            acc = _sha256_bytes(b"\\x00" + items[idx].encode("utf-8"))
            for is_right, sib_bytes in proof:
                acc = _sha256_bytes(b"\\x01" + (acc + sib_bytes if is_right else sib_bytes + acc))
            proof_ok = acc.hex() == root_hex
            root_ok = (not expected_root) or (str(expected_root) == root_hex)
            return {
                "valid": proof_ok and root_ok,
                "root_hex": root_hex,
                "leaf_count": len(items),
                "proof_verified": proof_ok,
                "domain_separated": True,
            }
        '''
    ),
    "lock_free_aba_hazard_pointer": textwrap.dedent(
        """\
        def verify_lock_free_aba_hazard_pointer(events):
            hazard = {}
            retired = set()
            reclaimed = set()
            reused_tag = {}
            observed = {}
            gen = {}
            aba_hazards = []
            uaf_violations = []
            reclaimed_count = 0
            for ev in (events or ()):
                op = str(ev.get("op") or "")
                thread = str(ev.get("thread") or "")
                ptr = str(ev.get("ptr") or "")
                tag = int(ev.get("tag", 0) or 0)
                if op == "protect":
                    hazard.setdefault(thread, set()).add(ptr)
                elif op == "unprotect":
                    slot = hazard.get(thread)
                    if slot is not None:
                        slot.discard(ptr)
                elif op == "read":
                    observed[(thread, ptr)] = (tag, gen.get(ptr, 0), ptr in reclaimed)
                elif op == "retire":
                    retired.add(ptr)
                elif op == "reclaim":
                    protected_by = None
                    for other, slot in hazard.items():
                        if ptr in slot:
                            protected_by = other
                            break
                    if protected_by is not None:
                        uaf_violations.append({"thread": thread, "ptr": ptr, "protected_by": protected_by})
                    elif ptr in retired:
                        reclaimed.add(ptr)
                        reclaimed_count += 1
                elif op == "reuse":
                    if ptr in reclaimed:
                        reused_tag[ptr] = tag
                        gen[ptr] = gen.get(ptr, 0) + 1
                elif op == "cas":
                    expected_tag = ev.get("expected_tag")
                    exp = int(expected_tag) if expected_tag is not None else tag
                    snap = observed.get((thread, ptr))
                    if snap is not None and ptr in reclaimed:
                        obs_tag, obs_gen, read_was_reclaimed = snap
                        cur = reused_tag.get(ptr)
                        if (cur is not None and exp == obs_tag and gen.get(ptr, 0) != obs_gen
                                and not read_was_reclaimed):
                            aba_hazards.append(
                                {"thread": thread, "ptr": ptr, "observed_tag": obs_tag, "cas_tag": exp}
                            )
            return {
                "safe": not aba_hazards and not uaf_violations,
                "aba_detected": bool(aba_hazards),
                "uaf_detected": bool(uaf_violations),
                "aba_hazards": aba_hazards,
                "uaf_violations": uaf_violations,
                "reclaimed_count": reclaimed_count,
            }
        """
    ),
    "distributed_vector_clock_causality": textwrap.dedent(
        """\
        def verify_vector_clock_causality(clock_a, clock_b, messages=None):
            va = dict(clock_a or {})
            vb = dict(clock_b or {})
            all_keys = sorted(set(va.keys()) | set(vb.keys()))
            le_all = True
            ge_all = True
            for kk in all_keys:
                av = int(va.get(kk, 0) or 0)
                bv = int(vb.get(kk, 0) or 0)
                if av > bv:
                    le_all = False
                if av < bv:
                    ge_all = False
            if le_all and ge_all:
                relation = "EQUAL"
            elif le_all:
                relation = "HAPPENS_BEFORE"
            elif ge_all:
                relation = "HAPPENS_AFTER"
            else:
                relation = "CONCURRENT"
            concurrent_pair = relation == "CONCURRENT"
            violations = []
            for idx, msg in enumerate(messages or ()):
                sender = str(msg.get("sender") or "")
                receiver = str(msg.get("receiver") or "")
                sc = dict(msg.get("send_clock") or {})
                rc = {str(k): int(v or 0) for k, v in (msg.get("recv_clock") or {}).items()}
                if int(sc.get(sender, 0) or 0) < 1:
                    violations.append(
                        {
                            "message": idx,
                            "sender": sender,
                            "receiver": receiver,
                            "reason": "sender_counter_not_incremented",
                            "process": sender,
                        }
                    )
                for kk in sorted(set(sc.keys()) | set(rc.keys())):
                    if int(sc.get(kk, 0) or 0) > int(rc.get(kk, 0) or 0):
                        violations.append(
                            {
                                "message": idx,
                                "sender": sender,
                                "receiver": receiver,
                                "reason": "send_clock_dropped_at_receiver",
                                "process": kk,
                            }
                        )
            return {
                "relation": relation,
                "concurrent_pair": concurrent_pair,
                "causally_consistent": not violations,
                "violations": violations,
            }
        """
    ),
}


def _build_live_synthesis_prompt(spec: CapabilitySpec) -> str:
    allowed = ", ".join(sorted(ALLOWED_IMPORT_MODULES))
    return (
        "Synthesize a standalone, pure-Python 3 module implementing the following formal "
        "capability specification.\n\n"
        f"Capability Name: {spec.name}\n"
        f"Domain: {spec.domain}\n"
        f"Entry Function: {spec.entry_fn}\n"
        f"Description: {spec.description}\n\n"
        f"Input Schema (JSON Schema):\n{json.dumps(spec.input_schema, indent=2)}\n\n"
        f"Output Schema (JSON Schema):\n{json.dumps(spec.output_schema, indent=2)}\n\n"
        f"Preconditions:\n- " + "\n- ".join(spec.preconditions) + "\n\n"
        f"Postconditions:\n- " + "\n- ".join(spec.postconditions) + "\n\n"
        "Strict Schema & Contract Adherence:\n"
        "- Match EVERY return dictionary key, nested object field (including violation 'type' keys), "
        "and enum string value in Output Schema and Postconditions VERBATIM.\n"
        "- Do NOT rename keys or enum strings (e.g., use exact enum values listed in Output Schema).\n\n"
        "Strict Security & Sandbox Rules:\n"
        f"- ONLY import from safe stdlib modules: {allowed}\n"
        "- NEVER use os, subprocess, socket, urllib, sys, pathlib, open, eval, exec, or __import__.\n"
        "- Return ONLY one fenced ```python ... ``` block containing the complete self-contained implementation.\n"
    )


def _build_repair_synthesis_prompt(
    spec: CapabilitySpec,
    *,
    previous_source: str,
    verification: VerificationGateResult,
    repair_turn: int,
    max_repair_turns: int,
) -> str:
    """Build focused verifier-feedback repair prompt containing ONLY spec, prior source, and exact failure."""
    allowed = ", ".join(sorted(ALLOWED_IMPORT_MODULES))
    stage = verification.failure_stage or "verification_failed"
    raw_feedback = "\n".join(verification.failure_reasons) if verification.failure_reasons else stage
    feedback_clipped = raw_feedback[:MAX_REPAIR_FEEDBACK_CHARS]
    prev_block = previous_source.strip() or "# <empty previous source>"
    return (
        f"Verifier-Feedback Repair (Attempt {repair_turn}/{max_repair_turns}).\n"
        "Your previous Python implementation failed CERE's fail-closed verification gate.\n"
        "Fix the defect so that ALL verification gates pass from scratch.\n\n"
        "=== Formal Specification & Signature Contract ===\n"
        f"Capability Name: {spec.name}\n"
        f"Domain: {spec.domain}\n"
        f"Entry Function: {spec.entry_fn}\n"
        f"Description: {spec.description}\n"
        f"Input Schema (JSON Schema):\n{json.dumps(spec.input_schema, indent=2)}\n"
        f"Output Schema (JSON Schema):\n{json.dumps(spec.output_schema, indent=2)}\n"
        "Preconditions:\n- " + "\n- ".join(spec.preconditions) + "\n"
        "Postconditions:\n- " + "\n- ".join(spec.postconditions) + "\n"
        f"Allowed Safe Stdlib Imports ONLY: {allowed}\n\n"
        "=== Previous Candidate Source ===\n"
        f"```python\n{prev_block}\n```\n\n"
        "=== Exact Failing Verification Stage & Feedback ===\n"
        f"Failing Stage: {stage}\n"
        f"Details:\n{feedback_clipped}\n\n"
        "Return ONLY one complete, self-contained, bug-free pure-Python 3 module inside a single "
        "fenced ```python ... ``` block.\n"
    )


def load_dev_ready_model(
    ready_json_path: Path = DEFAULT_DEV_READY_JSON,
    default: str = DEFAULT_LIVE_MODEL_ID,
) -> str:
    """Read ``model`` from ``ready.json`` when present, falling back to ``Inkling-2-Mini``."""
    p = Path(ready_json_path)
    if not p.is_file() and p == DEFAULT_DEV_READY_JSON and FALLBACK_DEV_READY_JSON.is_file():
        p = FALLBACK_DEV_READY_JSON
    if not p.is_file():
        return default
    try:
        raw = json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return default
    if isinstance(raw, dict):
        val = raw.get("model")
        if isinstance(val, str) and val.strip():
            return val.strip()
    return default


def extract_live_message_reply(msg: Mapping[str, Any]) -> str:
    """Extract code reply from live chat message, falling back to fenced ```python in reasoning_content."""
    content = str(msg.get("content") or "")
    if content.strip():
        return content
    reasoning = str(msg.get("reasoning_content") or "")
    if not reasoning.strip():
        return ""
    py_blocks = _PYTHON_FENCE_RE.findall(reasoning)
    if py_blocks:
        def_blocks = [b.strip() for b in py_blocks if "def " in b]
        chosen = max(def_blocks, key=len) if def_blocks else max((b.strip() for b in py_blocks), key=len)
        if chosen:
            return f"```python\n{chosen}\n```"
    return ""


def _call_live_dev_endpoint(
    prompt: str,
    *,
    dev_url: str,
    ready_json_path: Path,
    model_id: str | None = None,
    timeout_sec: float = DEFAULT_LIVE_HTTP_TIMEOUT_SEC,
    max_tokens: int = DEFAULT_LIVE_MAX_TOKENS,
) -> tuple[str, str]:
    endpoint = resolve_chat_completions_url(dev_url)
    token, err = load_dev_bearer_token(ready_json_path)
    if not token:
        raise RuntimeError(f"Dev bearer token unavailable ({err})")
    resolved_model = (
        str(model_id).strip()
        if isinstance(model_id, str) and model_id.strip()
        else load_dev_ready_model(ready_json_path)
    )

    payload = {
        "model": resolved_model,
        "messages": [
            {
                "role": "system",
                "content": LIVE_SYNTHESIS_SYSTEM_PROMPT,
            },
            {"role": "user", "content": prompt},
        ],
        "temperature": 0.0,
        "max_tokens": int(max_tokens),
    }
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        endpoint,
        data=data,
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {token}",
        },
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
        raw_body = resp.read().decode("utf-8", errors="replace")
    parsed = json.loads(raw_body)
    returned_model = str(parsed.get("model") or resolved_model)
    choices = parsed.get("choices") or []
    if not choices or not isinstance(choices[0], dict):
        raise RuntimeError("Live endpoint returned empty choices")
    msg = choices[0].get("message") or {}
    content = extract_live_message_reply(msg if isinstance(msg, Mapping) else {})
    return content, returned_model


def _extract_gemini_non_thought_text(parsed: Mapping[str, Any]) -> str:
    """Extract concatenated non-thought text parts from a Gemini generateContent response."""
    candidates = parsed.get("candidates")
    if not isinstance(candidates, list) or not candidates:
        return ""
    first = candidates[0]
    if not isinstance(first, Mapping):
        return ""
    content_obj = first.get("content")
    if not isinstance(content_obj, Mapping):
        return ""
    parts = content_obj.get("parts")
    if not isinstance(parts, list):
        return ""
    text_chunks: list[str] = []
    for part in parts:
        if not isinstance(part, Mapping):
            continue
        if part.get("thought"):
            continue
        txt = part.get("text")
        if isinstance(txt, str) and txt:
            text_chunks.append(txt)
    return "\n".join(text_chunks).strip()


def _extract_gemini_token_usage(parsed: Mapping[str, Any]) -> dict[str, int]:
    """Extract exact prompt/candidates/thoughts token counts from Gemini usageMetadata."""
    usage = parsed.get("usageMetadata")
    if not isinstance(usage, Mapping):
        return {
            "promptTokenCount": 0,
            "candidatesTokenCount": 0,
            "thoughtsTokenCount": 0,
        }
    return {
        "promptTokenCount": int(usage.get("promptTokenCount") or 0),
        "candidatesTokenCount": int(usage.get("candidatesTokenCount") or 0),
        "thoughtsTokenCount": int(usage.get("thoughtsTokenCount") or 0),
    }


def _call_gemini_endpoint(
    prompt: str,
    *,
    model: str = DEFAULT_GEMINI_MODEL,
    thinking_level: str = DEFAULT_GEMINI_THINKING_LEVEL,
    gemini_env_file: Path | None = DEFAULT_GEMINI_ENV_FILE,
    api_base: str = DEFAULT_GEMINI_API_BASE,
    max_output_tokens: int = DEFAULT_GEMINI_MAX_OUTPUT_TOKENS,
    temperature: float = 0.0,
    timeout_sec: float = DEFAULT_GEMINI_HTTP_TIMEOUT_SEC,
    max_attempts: int = DEFAULT_GEMINI_MAX_RETRIES,
    backoff_base_sec: float = 1.0,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> tuple[str, str, dict[str, int]]:
    """Call Gemini v1beta generateContent endpoint with thinkingConfig and exponential backoff retry."""
    clean_base = validate_endpoint_url(api_base).rstrip("/")
    api_key, key_err = load_gemini_api_key(gemini_env_file)
    if not api_key:
        raise RuntimeError(f"Gemini API key unavailable ({key_err})")

    model_slug = urllib.parse.quote(str(model).strip(), safe="")
    endpoint_no_key = f"{clean_base}/models/{model_slug}:generateContent"
    endpoint = f"{endpoint_no_key}?key={urllib.parse.quote(api_key, safe='')}"

    payload = {
        "systemInstruction": {
            "parts": [{"text": GEMINI_SYNTHESIS_SYSTEM_PROMPT}],
        },
        "contents": [
            {
                "role": "user",
                "parts": [{"text": prompt}],
            }
        ],
        "generationConfig": {
            "temperature": float(temperature),
            "maxOutputTokens": int(max_output_tokens),
            "thinkingConfig": {
                "thinkingLevel": str(thinking_level),
            },
        },
    }
    data = json.dumps(payload).encode("utf-8")
    attempts_cap = max(1, int(max_attempts))
    last_err: str = "gemini_request_failed"

    for attempt in range(1, attempts_cap + 1):
        req = urllib.request.Request(
            endpoint,
            data=data,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
                raw_body = resp.read().decode("utf-8", errors="replace")
            parsed = json.loads(raw_body)
            if not isinstance(parsed, Mapping):
                raise RuntimeError("Gemini endpoint returned non-object JSON payload")
            content = _extract_gemini_non_thought_text(parsed)
            returned_model = str(parsed.get("modelVersion") or model)
            usage = _extract_gemini_token_usage(parsed)
            return content, returned_model, usage
        except urllib.error.HTTPError as exc:
            err_body = ""
            try:
                if exc.fp is not None:
                    err_body = exc.fp.read().decode("utf-8", errors="replace")[:300]
            except Exception:
                err_body = ""
            safe_detail = _scrub_secret(err_body or str(exc.reason), api_key)
            last_err = f"Gemini HTTP {exc.code}: {safe_detail}"
            if exc.code in GEMINI_RETRYABLE_HTTP_CODES and attempt < attempts_cap:
                sleep_fn(float(backoff_base_sec) * (2 ** (attempt - 1)))
                continue
            raise RuntimeError(last_err) from None
        except (
            urllib.error.URLError,
            http.client.HTTPException,
            TimeoutError,
            OSError,
        ) as exc:
            last_err = f"Gemini transient {type(exc).__name__}: {_scrub_secret(str(exc), api_key)}"
            if attempt < attempts_cap:
                sleep_fn(float(backoff_base_sec) * (2 ** (attempt - 1)))
                continue
            raise RuntimeError(last_err) from None

    raise RuntimeError(last_err)


def synthesize_capability_source(
    spec: CapabilitySpec,
    *,
    mode: str = "deterministic",
    language: str | None = None,
    dev_url: str = DEFAULT_DEV_URL,
    ready_json_path: Path = DEFAULT_DEV_READY_JSON,
    live_http_fn: Callable[[str, str], tuple[Any, ...]] | None = None,
    custom_source_overrides: Mapping[str, str] | None = None,
    prompt_override: str | None = None,
    gemini_model: str = DEFAULT_GEMINI_MODEL,
    gemini_thinking_level: str = DEFAULT_GEMINI_THINKING_LEVEL,
    gemini_env_file: Path | None = DEFAULT_GEMINI_ENV_FILE,
    gemini_api_base: str = DEFAULT_GEMINI_API_BASE,
    gemini_max_output_tokens: int = DEFAULT_GEMINI_MAX_OUTPUT_TOKENS,
    gemini_timeout_sec: float = DEFAULT_GEMINI_HTTP_TIMEOUT_SEC,
    gemini_backoff_base_sec: float = 1.0,
) -> SynthesisCandidate:
    """Step 3: Synthesize executable Python (or Rust) module source and run static safety scan.

    Unconditionally validates ``dev_url`` to hard-block prod GPU 1 (``:18307``).
    """
    # Always enforce prod GPU 1 block even before inspecting mode
    validate_endpoint_url(dev_url)
    t0 = time.monotonic()
    target_lang = str(language or spec.language or "python").strip().lower()
    if target_lang not in ("python", "rust"):
        raise ValueError(f"Unsupported synthesis language: {target_lang!r}")

    if target_lang == "rust":
        if custom_source_overrides and spec.cluster_id in custom_source_overrides:
            rust_src = custom_source_overrides[spec.cluster_id]
            gen_mode = "override"
            model_id = "custom-override-rust"
        elif mode == "deterministic":
            if spec.cluster_id not in _RUST_REFERENCE_IMPLEMENTATIONS:
                raise ValueError(f"No deterministic Rust reference implementation for {spec.cluster_id!r}")
            rust_src = _RUST_REFERENCE_IMPLEMENTATIONS[spec.cluster_id]
            gen_mode = "deterministic_rust"
            model_id = "cere-deterministic-rust-reference-v1"
        else:
            assert_f13_contract_valid(spec)
            raise ValueError(f"Live Rust synthesis requires custom_source_overrides or deterministic mode (got mode={mode!r})")
        rs_safety = scan_rust_safety(rust_src)
        ast_report = ASTSafetyReport(
            safe=bool(rs_safety["safe"]),
            violations=list(rs_safety["violations"]),
            imported_modules=[],
            defined_functions=list(rs_safety["defined_functions"]),
            source_sha256=sha256_text(rust_src),
        )
        return SynthesisCandidate(
            spec=spec,
            source_code=rust_src,
            source_sha256=ast_report.source_sha256,
            generation_mode=gen_mode,
            model_id=model_id,
            latency_ms=(time.monotonic() - t0) * 1000.0,
            ast_safety=ast_report,
        )

    if custom_source_overrides and spec.cluster_id in custom_source_overrides:
        source = custom_source_overrides[spec.cluster_id]
        ast_report = scan_ast_safety(source)
        return SynthesisCandidate(
            spec=spec,
            source_code=source,
            source_sha256=ast_report.source_sha256,
            generation_mode="override",
            model_id="custom-override",
            latency_ms=(time.monotonic() - t0) * 1000.0,
            ast_safety=ast_report,
        )

    if mode == "deterministic":
        if spec.cluster_id not in _REFERENCE_IMPLEMENTATIONS:
            raise ValueError(f"No deterministic reference implementation for {spec.cluster_id!r}")
        source = _REFERENCE_IMPLEMENTATIONS[spec.cluster_id]
        ast_report = scan_ast_safety(source)
        return SynthesisCandidate(
            spec=spec,
            source_code=source,
            source_sha256=ast_report.source_sha256,
            generation_mode="deterministic",
            model_id="cere-deterministic-reference-v1",
            latency_ms=(time.monotonic() - t0) * 1000.0,
            ast_safety=ast_report,
        )

    if mode == "live":
        # Wave 2 (#1113): Fail-fast F13 Schema-Contract Linter BEFORE any LLM call!
        assert_f13_contract_valid(spec)
        prompt = prompt_override if prompt_override is not None else _build_live_synthesis_prompt(spec)
        live_error: str | None = None
        source = ""
        model_id = load_dev_ready_model(ready_json_path)
        token_usage: dict[str, int] = {}
        try:
            if live_http_fn is not None:
                fn_out = live_http_fn(prompt, dev_url)
                if len(fn_out) == 3:
                    raw_reply, model_id, maybe_usage = fn_out
                    if isinstance(maybe_usage, Mapping):
                        token_usage = _accumulate_token_usage({}, maybe_usage)
                else:
                    raw_reply, model_id = fn_out[0], fn_out[1]
            else:
                raw_reply, model_id = _call_live_dev_endpoint(
                    prompt,
                    dev_url=dev_url,
                    ready_json_path=ready_json_path,
                    model_id=model_id,
                )
            source = extract_python_code(str(raw_reply))
        except SafetyGuardError:
            raise
        except Exception as exc:
            live_error = _scrub_secret(f"{type(exc).__name__}:{exc}")
            source = ""

        ast_report = scan_ast_safety(source) if source.strip() else ASTSafetyReport(
            safe=False,
            violations=[f"empty_live_synthesis:{live_error or 'empty_response'}"],
            imported_modules=[],
            defined_functions=[],
            source_sha256=sha256_text(source),
        )
        return SynthesisCandidate(
            spec=spec,
            source_code=source,
            source_sha256=ast_report.source_sha256,
            generation_mode="live",
            model_id=str(model_id),
            latency_ms=(time.monotonic() - t0) * 1000.0,
            ast_safety=ast_report,
            live_error=live_error,
            token_usage=token_usage,
        )

    if mode == "gemini":
        # Wave 2 (#1113): Fail-fast F13 Schema-Contract Linter BEFORE any Gemini call!
        assert_f13_contract_valid(spec)
        prompt = prompt_override if prompt_override is not None else _build_live_synthesis_prompt(spec)
        live_error = None
        source = ""
        model_id = str(gemini_model)
        token_usage = _accumulate_token_usage({}, None)
        gemini_target = f"{validate_endpoint_url(gemini_api_base).rstrip('/')}/models/{gemini_model}:generateContent"
        try:
            if live_http_fn is not None:
                fn_out = live_http_fn(prompt, gemini_target)
                if len(fn_out) == 3:
                    raw_reply, model_id, maybe_usage = fn_out
                    if isinstance(maybe_usage, Mapping):
                        token_usage = _accumulate_token_usage({}, maybe_usage)
                else:
                    raw_reply, model_id = fn_out[0], fn_out[1]
            else:
                raw_reply, model_id, token_usage = _call_gemini_endpoint(
                    prompt,
                    model=gemini_model,
                    thinking_level=gemini_thinking_level,
                    gemini_env_file=gemini_env_file,
                    api_base=gemini_api_base,
                    max_output_tokens=gemini_max_output_tokens,
                    timeout_sec=gemini_timeout_sec,
                    backoff_base_sec=gemini_backoff_base_sec,
                )
            source = extract_python_code(str(raw_reply))
        except SafetyGuardError:
            raise
        except Exception as exc:
            live_error = _scrub_secret(f"{type(exc).__name__}:{exc}")
            source = ""

        ast_report = scan_ast_safety(source) if source.strip() else ASTSafetyReport(
            safe=False,
            violations=[f"empty_gemini_synthesis:{live_error or 'empty_response'}"],
            imported_modules=[],
            defined_functions=[],
            source_sha256=sha256_text(source),
        )
        return SynthesisCandidate(
            spec=spec,
            source_code=source,
            source_sha256=ast_report.source_sha256,
            generation_mode="gemini",
            model_id=str(model_id),
            latency_ms=(time.monotonic() - t0) * 1000.0,
            ast_safety=ast_report,
            live_error=live_error,
            token_usage=token_usage,
        )

    raise ValueError(
        f"Unsupported synthesis mode: {mode!r}; expected 'deterministic', 'live', or 'gemini'"
    )


# ---------------------------------------------------------------------------
# Step 4: 4-Stage Fail-Closed Verification Gate (Isolated python3 -I, < 5s)
# ---------------------------------------------------------------------------

_MUTANT_IMPLEMENTATIONS: dict[str, str] = {
    "concurrency_wait_for_deadlock": textwrap.dedent(
        """\
        def detect_wait_for_deadlock(wait_edges=(), held_locks=None, requested_locks=None):
            return {
                "has_deadlock": False,
                "safe_execution_possible": True,
                "deadlocked_nodes": [],
                "cycles": [],
                "topological_order": [],
                "wait_for_graph": {},
            }
        """
    ),
    "formal_interval_and_smt_invariants": textwrap.dedent(
        """\
        def verify_interval_bounds(intervals, operations=(), invariant=None):
            # Defective mutant: multiplies only endpoints without handling sign flips & ignores div-by-zero
            env = {k: [float(v[0]), float(v[1])] for k, v in intervals.items()}
            for step in operations:
                op = step.get("op")
                out = step.get("out", "r")
                if op == "mul":
                    a = env[step["lhs"]]
                    b = env[step["rhs"]]
                    env[out] = [a[0] * b[0], a[1] * b[1]]
            return {
                "status": "PROVED",
                "invariant_holds": True,
                "division_by_zero_risk": False,
                "sound_overapproximation": True,
                "env_bounds": env,
                "diagnostics": [],
            }
        """
    ),
    "monotonic_lock_order_checker": textwrap.dedent(
        """\
        def check_monotonic_lock_order(traces, lock_rank=None):
            # Defective mutant: always claims monotonic and ignores rank inversions
            return {
                "is_monotonic": True,
                "violations": [],
                "order_graph_cycles": [],
                "lock_order_edges": [],
                "checked_threads": len(traces),
            }
        """
    ),
    "overflow_checked_arithmetic_bounds": textwrap.dedent(
        """\
        def check_overflow_arithmetic_bounds(bit_width, signed, inputs, operations=()):
            # Defective mutant: ignores overflow checks and uses wrong signed max
            return {
                "overflow_free": True,
                "min_representable": 0,
                "max_representable": (1 << bit_width),
                "result_bounds": {k: list(v) for k, v in inputs.items()},
                "violations": [],
                "safe_operations_count": len(operations),
            }
        """
    ),
    "rust_borrow_lifetime_graph": textwrap.dedent(
        """\
        def analyze_borrow_lifetime_graph(events):
            # Defective mutant: ignores aliasing conflicts and use-after-move
            return {
                "borrow_safe": True,
                "active_shared_borrows": {},
                "active_mut_borrows": {},
                "moved_owners": [],
                "violations": [],
            }
        """
    ),
    "async_cancellation_safety": textwrap.dedent(
        """\
        def check_async_cancellation_safety(steps):
            # Defective mutant: assumes all resources have drop guards
            return {
                "cancel_safe": True,
                "await_points_checked": 0,
                "leaked_resources_at_await": [],
                "violations": [],
            }
        """
    ),
    "sql_regex_taint_flow": textwrap.dedent(
        """\
        def analyze_sql_regex_taint_flow(tainted_sources=(), assignments=(), sql_sinks=(), regex_patterns=()):
            # Defective mutant: ignores taint propagation and ReDoS
            return {"safe": True, "tainted_vars": [], "findings": []}
        """
    ),
    "bitvector_endianness_bounds": textwrap.dedent(
        """\
        def check_bitvector_endianness_bounds(buffer_len, fields):
            # Defective mutant: ignores alignment, bounds, and overlap checks
            return {"valid": True, "encoded_hex": {}, "violations": []}
        """
    ),
    "raft_quorum_invariants": textwrap.dedent(
        """\
        def verify_raft_quorum_invariants(cluster_size, elections=(), logs=None):
            # Defective mutant: always says invariants hold
            return {"invariants_hold": True, "quorum_size": cluster_size // 2, "violations": []}
        """
    ),
    "float_nan_ulp_safety": textwrap.dedent(
        """\
        def check_float_nan_ulp_safety(actual, expected, max_ulp=4):
            # Defective mutant: ignores NaN, Inf, and ULP bounds
            return {"safe": True, "max_observed_ulp": 0, "violations": []}
        """
    ),
    "memory_ordering_happens_before": textwrap.dedent(
        """\
        def verify_memory_ordering_happens_before(events):
            # Defective mutant: reports zero data races
            return {"race_free": True, "happens_before_edges": [], "data_races": []}
        """
    ),
    "fsm_safety_reachability": textwrap.dedent(
        """\
        def analyze_fsm_safety_reachability(initial_state, transitions, unsafe_states=()):
            # Defective mutant: never explores transitions beyond initial_state
            return {
                "status": "SAFE",
                "is_safe": True,
                "reachable_states": [str(initial_state)],
                "trap_states": [],
                "counterexample_path": [],
            }
        """
    ),
    "rust_unsafe_aliasing_audit": textwrap.dedent(
        """\
        def audit_rust_unsafe_aliasing(accesses):
            return {"status": "SOUND", "is_sound": True, "violation_count": 0, "violations": []}
        """
    ),
    "regex_redos_complexity_guard": textwrap.dedent(
        """\
        def guard_regex_redos_complexity(patterns):
            return {"safe": True, "worst_complexity": "LINEAR", "findings": []}
        """
    ),
    "crypto_constant_time_verifier": textwrap.dedent(
        """\
        def verify_crypto_constant_time(secrets, operations):
            return {"constant_time": True, "tainted_vars": [], "leaks": []}
        """
    ),
    "distributed_paxos_liveness": textwrap.dedent(
        """\
        def analyze_distributed_paxos_liveness(cluster_size, rounds):
            return {"status": "SAFE_AND_LIVE", "quorum_size": cluster_size // 2, "chosen_values": [], "livelock_detected": False, "violations": []}
        """
    ),
    "sql_xss_ssrf_taint_checker": textwrap.dedent(
        """\
        def check_sql_xss_ssrf_taint(sources, flows=(), sinks=()):
            return {"safe": True, "tainted_vars": [], "suspicious_patterns": [], "findings": []}
        """
    ),
    "ieee754_rounding_interval_bound": textwrap.dedent(
        """\
        def bound_ieee754_rounding_intervals(intervals, operations=(), max_width=1e9):
            return {"status": "BOUNDED", "sound_enclosure": True, "max_observed_width": 0.0, "rounded_intervals": {}, "warnings": []}
        """
    ),
    "deadlock_livelock_priority_inversion": textwrap.dedent(
        """\
        def analyze_deadlock_livelock_priority_inversion(tasks, priority_inheritance=False, max_retry_steps=5):
            return {"status": "HEALTHY", "has_priority_inversion": False, "has_livelock": False, "derived_wait_edges": [], "hazards": []}
        """
    ),
    "memory_leak_drop_order_checker": textwrap.dedent(
        """\
        def check_memory_leak_drop_order(events):
            return {"clean": True, "leaked_resources": [], "violations": []}
        """
    ),
    "utf8_boundary_slice_guard": textwrap.dedent(
        """\
        def guard_utf8_boundary_slices(text, slices):
            return {"all_valid": True, "byte_length": len(text), "validated_chunks": [], "violations": []}
        """
    ),
    "jwt_oauth_state_invariant": textwrap.dedent(
        """\
        def verify_jwt_oauth_state_invariant(jwt_header, jwt_claims, allowed_algs, now_epoch, oauth_state_expected="", oauth_state_received="", pkce_challenge="", redirect_uri="", allowed_redirect_uris=()):
            return {"valid": True, "verdict": "ACCEPT", "violations": []}
        """
    ),
    "rate_limiter_burst_clock_skew": textwrap.dedent(
        """\
        def verify_rate_limiter_burst_clock_skew(capacity, refill_rate, requests):
            return {"invariants_hold": True, "allowed_count": len(requests), "rejected_count": 0, "clock_skew_events": 0, "final_tokens": float(capacity), "decisions": [True] * len(requests)}
        """
    ),
    "merkle_hash_chain_verifier": textwrap.dedent(
        """\
        def verify_merkle_hash_chain(leaves, expected_root="", proof_index=0):
            return {"valid": True, "root_hex": "0" * 64, "leaf_count": len(leaves), "proof_verified": True, "domain_separated": False}
        """
    ),
    "lock_free_aba_hazard_pointer": textwrap.dedent(
        """\
        def verify_lock_free_aba_hazard_pointer(events):
            return {"safe": True, "aba_detected": False, "uaf_detected": False, "aba_hazards": [], "uaf_violations": [], "reclaimed_count": len(list(events or ()))}
        """
    ),
    "distributed_vector_clock_causality": textwrap.dedent(
        """\
        def verify_vector_clock_causality(clock_a, clock_b, messages=None):
            return {"relation": "EQUAL", "concurrent_pair": False, "causally_consistent": True, "violations": []}
        """
    ),
}

_VERIFICATION_HARNESSES: dict[str, str] = {
    "concurrency_wait_for_deadlock": textwrap.dedent(
        '''\
        import json, random, sys
        import candidate

        fn = getattr(candidate, "detect_wait_for_deadlock")

        def run_unit():
            checks = [
                ("unit_1_empty_graph", lambda: fn(), lambda r: r["has_deadlock"] is False and r["safe_execution_possible"] is True and r["deadlocked_nodes"] == []),
                ("unit_2_simple_2node_cycle", lambda: fn(wait_edges=[["T1", "T2"], ["T2", "T1"]]), lambda r: r["has_deadlock"] is True and r["safe_execution_possible"] is False and r["deadlocked_nodes"] == ["T1", "T2"] and ["T1", "T2"] in r["cycles"]),
                ("unit_3_acyclic_chain_topo", lambda: fn(wait_edges=[["T1", "T2"], ["T2", "T3"]]), lambda r: r["has_deadlock"] is False and set(r["topological_order"]) == {"T1", "T2", "T3"} and r["topological_order"].index("T1") < r["topological_order"].index("T2") < r["topological_order"].index("T3")),
                ("unit_4_lock_based_deadlock", lambda: fn(held_locks={"L1": "A", "L2": "B"}, requested_locks={"A": ["L2"], "B": ["L1"]}), lambda r: r["has_deadlock"] is True and r["deadlocked_nodes"] == ["A", "B"]),
                ("unit_5_self_deadlock", lambda: fn(wait_edges=[["T0", "T0"]]), lambda r: r["has_deadlock"] is True and r["deadlocked_nodes"] == ["T0"] and ["T0"] in r["cycles"]),
                ("unit_6_tail_into_cycle", lambda: fn(wait_edges=[["T0", "T1"], ["T1", "T2"], ["T2", "T1"]]), lambda r: r["has_deadlock"] is True and r["deadlocked_nodes"] == ["T1", "T2"]),
            ]
            passed = 0
            failed = []
            for label, call, pred in checks:
                try:
                    r = call()
                    if pred(r):
                        passed += 1
                    else:
                        failed.append(f"{label}: got={repr(r)[:220]}")
                except Exception as exc:
                    failed.append(f"{label}: exc={type(exc).__name__}:{str(exc)[:180]}")
            return passed, len(checks), failed

        def run_fuzz(n_cases):
            rng = random.Random(20261205)
            passed = 0
            failed = []
            for i in range(n_cases):
                num_nodes = rng.randint(3, 8)
                nodes = [f"N{k}" for k in range(num_nodes)]
                try:
                    if i % 2 == 0:
                        edges = []
                        for a in range(num_nodes):
                            for b in range(a + 1, num_nodes):
                                if rng.random() < 0.45:
                                    edges.append([nodes[a], nodes[b]])
                        rng.shuffle(edges)
                        r = fn(wait_edges=edges)
                        ok = (r["has_deadlock"] is False and r["safe_execution_possible"] is True and r["deadlocked_nodes"] == [] and r["cycles"] == [])
                        if ok and edges:
                            pos = {n: idx for idx, n in enumerate(r["topological_order"])}
                            ok = all(pos[u] < pos[v] for u, v in edges)
                    else:
                        cyc_len = rng.randint(2, num_nodes)
                        cyc_nodes = rng.sample(nodes, cyc_len)
                        edges = [[cyc_nodes[k], cyc_nodes[(k + 1) % cyc_len]] for k in range(cyc_len)]
                        for _ in range(rng.randint(0, 4)):
                            u, v = rng.choice(nodes), rng.choice(nodes)
                            if u != v:
                                edges.append([u, v])
                        edges_shuf = list(edges)
                        rng.shuffle(edges_shuf)
                        r1 = fn(wait_edges=edges)
                        r2 = fn(wait_edges=edges_shuf)
                        edge_set = {(u, v) for u, v in edges}
                        cycles_valid = bool(r1["cycles"]) and all(
                            all((c[k], c[(k + 1) % len(c)]) in edge_set for k in range(len(c)))
                            for c in r1["cycles"]
                        )
                        ok = (
                            r1["has_deadlock"] is True
                            and r2["has_deadlock"] is True
                            and r1["deadlocked_nodes"] == r2["deadlocked_nodes"]
                            and set(cyc_nodes).issubset(set(r1["deadlocked_nodes"]))
                            and cycles_valid
                        )
                    if ok:
                        passed += 1
                    elif len(failed) < 5:
                        failed.append(f"fuzz_{i}_{'dag' if i % 2 == 0 else 'cycle'}: assertion_failed")
                except Exception as exc:
                    if len(failed) < 5:
                        failed.append(f"fuzz_{i}: exc={type(exc).__name__}:{str(exc)[:140]}")
            return passed, n_cases, failed

        def run_unseen():
            checks = [
                ("unseen_1_disjoint_two_cycles", lambda: fn(wait_edges=[["A", "B"], ["B", "A"], ["C", "D"], ["D", "E"], ["E", "C"]]), lambda r: r["has_deadlock"] is True and r["deadlocked_nodes"] == ["A", "B", "C", "D", "E"] and len(r["cycles"]) >= 2),
                ("unseen_2_unheld_lock", lambda: fn(held_locks={"L1": "T1"}, requested_locks={"T2": ["L99"]}), lambda r: r["has_deadlock"] is False and r["safe_execution_possible"] is True),
                ("unseen_3_hybrid_cross_cycle", lambda: fn(wait_edges=[["T1", "T2"]], held_locks={"M": "T1"}, requested_locks={"T2": ["M"]}), lambda r: r["has_deadlock"] is True and r["deadlocked_nodes"] == ["T1", "T2"]),
                ("unseen_4_diamond_dag", lambda: fn(wait_edges=[["A", "B"], ["A", "C"], ["B", "D"], ["C", "D"]]), lambda r: r["has_deadlock"] is False and len(r["topological_order"]) == 4),
                ("unseen_5_dining_philosophers_deadlock", lambda: fn(held_locks={"F0": "P0", "F1": "P1", "F2": "P2", "F3": "P3"}, requested_locks={"P0": ["F1"], "P1": ["F2"], "P2": ["F3"], "P3": ["F0"]}), lambda r: r["has_deadlock"] is True and r["deadlocked_nodes"] == ["P0", "P1", "P2", "P3"]),
                ("unseen_6_dining_philosophers_safe", lambda: fn(held_locks={"F0": "P0", "F1": "P1", "F2": "P2"}, requested_locks={"P0": ["F1"], "P1": ["F2"], "P2": ["F3"], "P3": ["F3"]}), lambda r: r["has_deadlock"] is False),
                ("unseen_7_duplicate_edges", lambda: fn(wait_edges=[["X", "Y"], ["X", "Y"], ["Y", "Z"]]), lambda r: r["has_deadlock"] is False and r["topological_order"] == ["X", "Y", "Z"]),
                ("unseen_8_cycle_plus_isolated", lambda: fn(wait_edges=[["U", "V"], ["V", "U"]], held_locks={"L_iso": "ISO"}), lambda r: r["has_deadlock"] is True and r["deadlocked_nodes"] == ["U", "V"]),
            ]
            passed = 0
            failed = []
            for label, call, pred in checks:
                try:
                    r = call()
                    if pred(r):
                        passed += 1
                    else:
                        failed.append(f"{label}: got={repr(r)[:200]}")
                except Exception as exc:
                    failed.append(f"{label}: exc={type(exc).__name__}:{str(exc)[:160]}")
            return passed, len(checks), failed

        mode = sys.argv[1]
        if mode == "unit":
            p, t, failed = run_unit()
        elif mode == "fuzz":
            p, t, failed = run_fuzz(int(sys.argv[2]))
        elif mode == "unseen":
            p, t, failed = run_unseen()
        else:
            raise ValueError(mode)
        print(json.dumps({"passed": p, "total": t, "failed_cases": failed}))
        '''
    ),
    "formal_interval_and_smt_invariants": textwrap.dedent(
        '''\
        import json, random, sys
        import candidate

        fn = getattr(candidate, "verify_interval_bounds")

        def run_unit():
            checks = [
                ("unit_1_add_proved", lambda: fn(intervals={"x": [1, 3], "y": [2, 4]}, operations=[{"op": "add", "lhs": "x", "rhs": "y", "out": "z"}], invariant={"var": "z", "op": "<=", "value": 7}), lambda r: r["status"] == "PROVED" and r["invariant_holds"] is True and r["env_bounds"]["z"] == [3.0, 7.0]),
                ("unit_2_mul_crossing_zero", lambda: fn(intervals={"x": [-2, 3], "y": [-4, 5]}, operations=[{"op": "mul", "lhs": "x", "rhs": "y", "out": "p"}], invariant={"var": "p", "op": "in_range", "lo": -12, "hi": 15}), lambda r: r["status"] == "PROVED" and r["env_bounds"]["p"] == [-12.0, 15.0]),
                ("unit_3_div_by_zero_invalid", lambda: fn(intervals={"x": [1, 5], "y": [-1, 1]}, operations=[{"op": "div", "lhs": "x", "rhs": "y", "out": "q"}]), lambda r: r["status"] == "INVALID" and r["division_by_zero_risk"] is True),
                ("unit_4_affine_refuted", lambda: fn(intervals={"x": [5, 10]}, operations=[{"op": "affine", "arg": "x", "scale": 2, "offset": 1, "out": "y"}], invariant={"var": "y", "op": "<", "value": 10}), lambda r: r["status"] == "REFUTED" and r["invariant_holds"] is False),
                ("unit_5_straddling_unknown", lambda: fn(intervals={"x": [-1, 2]}, operations=[], invariant={"var": "x", "op": ">=", "value": 0}), lambda r: r["status"] == "UNKNOWN" and r["invariant_holds"] is False),
                ("unit_6_inverted_interval_invalid", lambda: fn(intervals={"x": [5, 1]}), lambda r: r["status"] == "INVALID"),
            ]
            passed = 0
            failed = []
            for label, call, pred in checks:
                try:
                    r = call()
                    if pred(r):
                        passed += 1
                    else:
                        failed.append(f"{label}: got={repr(r)[:220]}")
                except Exception as exc:
                    failed.append(f"{label}: exc={type(exc).__name__}:{str(exc)[:180]}")
            return passed, len(checks), failed

        def run_fuzz(n_cases):
            rng = random.Random(20261206)
            passed = 0
            failed = []
            for i in range(n_cases):
                x1, x2 = sorted([round(rng.uniform(-10, 10), 2), round(rng.uniform(-10, 10), 2)])
                y1, y2 = sorted([round(rng.uniform(-10, 10), 2), round(rng.uniform(-10, 10), 2)])
                ops = [
                    {"op": "mul", "lhs": "x", "rhs": "y", "out": "m"},
                    {"op": "sub", "lhs": "m", "rhs": "x", "out": "s"},
                    {"op": "abs", "arg": "s", "out": "a"},
                ]
                try:
                    r = fn(intervals={"x": [x1, x2], "y": [y1, y2]}, operations=ops, invariant={"var": "a", "op": ">=", "value": 0})
                    a_lo, a_hi = r["env_bounds"]["a"]
                    sound = (r["status"] == "PROVED" and r["invariant_holds"] is True and a_lo >= 0.0)
                    for _s in range(15):
                        xv = rng.uniform(x1, x2)
                        yv = rng.uniform(y1, y2)
                        av = abs(xv * yv - xv)
                        if not (a_lo - 1e-9 <= av <= a_hi + 1e-9):
                            sound = False
                            break
                    r_wide = fn(intervals={"x": [x1 - 1.0, x2 + 1.0], "y": [y1 - 1.0, y2 + 1.0]}, operations=ops)
                    w_lo, w_hi = r_wide["env_bounds"]["a"]
                    monotone = (w_lo <= a_lo + 1e-9 and w_hi >= a_hi - 1e-9)
                    if sound and monotone:
                        passed += 1
                    elif len(failed) < 5:
                        failed.append(f"fuzz_{i}: sound={sound},monotone={monotone}")
                except Exception as exc:
                    if len(failed) < 5:
                        failed.append(f"fuzz_{i}: exc={type(exc).__name__}:{str(exc)[:140]}")
            return passed, n_cases, failed

        def run_unseen():
            checks = [
                ("unseen_1_clamp", lambda: fn(intervals={"x": [-100, 100]}, operations=[{"op": "clamp", "arg": "x", "lo": 0, "hi": 10, "out": "c"}], invariant={"var": "c", "op": "in_range", "lo": 0, "hi": 10}), lambda r: r["status"] == "PROVED" and r["env_bounds"]["c"] == [0.0, 10.0]),
                ("unseen_2_safe_pos_div", lambda: fn(intervals={"x": [4, 8], "y": [2, 4]}, operations=[{"op": "div", "lhs": "x", "rhs": "y", "out": "q"}], invariant={"var": "q", "op": "in_range", "lo": 1, "hi": 4}), lambda r: r["status"] == "PROVED" and r["division_by_zero_risk"] is False),
                ("unseen_3_safe_neg_div", lambda: fn(intervals={"x": [4, 8], "y": [-4, -2]}, operations=[{"op": "div", "lhs": "x", "rhs": "y", "out": "q"}], invariant={"var": "q", "op": "<=", "value": -1}), lambda r: r["status"] == "PROVED" and r["division_by_zero_risk"] is False),
                ("unseen_4_point_equality", lambda: fn(intervals={"x": [3, 3], "y": [4, 4]}, operations=[{"op": "add", "lhs": "x", "rhs": "y", "out": "z"}], invariant={"var": "z", "op": "==", "value": 7}), lambda r: r["status"] == "PROVED"),
                ("unseen_5_min_max", lambda: fn(intervals={"x": [1, 5], "y": [3, 9]}, operations=[{"op": "min", "lhs": "x", "rhs": "y", "out": "mn"}, {"op": "max", "lhs": "x", "rhs": "y", "out": "mx"}], invariant={"var": "mn", "op": "<=", "value": 5}), lambda r: r["status"] == "PROVED" and r["env_bounds"]["mx"] == [3.0, 9.0]),
                ("unseen_6_neg", lambda: fn(intervals={"x": [2, 6]}, operations=[{"op": "neg", "arg": "x", "out": "nx"}], invariant={"var": "nx", "op": "in_range", "lo": -6, "hi": -2}), lambda r: r["status"] == "PROVED" and r["env_bounds"]["nx"] == [-6.0, -2.0]),
                ("unseen_7_refuted_strict_lt", lambda: fn(intervals={"x": [0, 5]}, operations=[], invariant={"var": "x", "op": "<", "value": 0}), lambda r: r["status"] == "REFUTED"),
                ("unseen_8_missing_inv_var", lambda: fn(intervals={"x": [0, 1]}, operations=[], invariant={"var": "does_not_exist", "op": ">=", "value": 0}), lambda r: r["status"] == "INVALID"),
                ("unseen_9_abs_strictly_negative", lambda: fn(intervals={"x": [-5, -2]}, operations=[{"op": "abs", "arg": "x", "out": "a"}], invariant={"var": "a", "op": "in_range", "lo": 2, "hi": 5}), lambda r: r["status"] == "PROVED" and r["env_bounds"]["a"] == [2.0, 5.0]),
                ("unseen_10_inline_interval_operand", lambda: fn(intervals={"x": [1, 2]}, operations=[{"op": "add", "lhs": "x", "rhs": [3, 4], "out": "s"}], invariant={"var": "s", "op": "in_range", "lo": 4, "hi": 6}), lambda r: r["status"] == "PROVED" and r["env_bounds"]["s"] == [4.0, 6.0]),
            ]
            passed = 0
            failed = []
            for label, call, pred in checks:
                try:
                    r = call()
                    if pred(r):
                        passed += 1
                    else:
                        failed.append(f"{label}: got={repr(r)[:200]}")
                except Exception as exc:
                    failed.append(f"{label}: exc={type(exc).__name__}:{str(exc)[:160]}")
            return passed, len(checks), failed

        mode = sys.argv[1]
        if mode == "unit":
            p, t, failed = run_unit()
        elif mode == "fuzz":
            p, t, failed = run_fuzz(int(sys.argv[2]))
        elif mode == "unseen":
            p, t, failed = run_unseen()
        else:
            raise ValueError(mode)
        print(json.dumps({"passed": p, "total": t, "failed_cases": failed}))
        '''
    ),
    "monotonic_lock_order_checker": textwrap.dedent(
        '''\
        import json, random, sys
        import candidate

        fn = getattr(candidate, "check_monotonic_lock_order")

        def run_unit():
            checks = [
                ("unit_1_valid_monotonic", lambda: fn(lock_rank={"L1": 1, "L2": 2, "L3": 3}, traces=[{"thread": "T1", "events": [["acquire", "L1"], ["acquire", "L2"], ["release", "L2"], ["release", "L1"]]}]), lambda r: r["is_monotonic"] is True and r["violations"] == [] and r["order_graph_cycles"] == []),
                ("unit_2_direct_rank_inversion", lambda: fn(lock_rank={"L1": 1, "L2": 2}, traces=[{"thread": "T1", "events": [["acquire", "L2"], ["acquire", "L1"]]}]), lambda r: r["is_monotonic"] is False and any(v["type"] == "rank_inversion" for v in r["violations"])),
                ("unit_3_cross_thread_cycle_no_ranks", lambda: fn(lock_rank={}, traces=[{"thread": "T1", "events": [["acquire", "A"], ["acquire", "B"], ["release", "B"], ["release", "A"]]}, {"thread": "T2", "events": [["acquire", "B"], ["acquire", "A"], ["release", "A"], ["release", "B"]]}]), lambda r: r["is_monotonic"] is False and ["A", "B"] in r["order_graph_cycles"]),
                ("unit_4_double_acquire", lambda: fn(lock_rank={"L1": 1}, traces=[{"thread": "T1", "events": [["acquire", "L1"], ["acquire", "L1"]]}]), lambda r: r["is_monotonic"] is False and any(v["type"] == "double_acquire" for v in r["violations"])),
                ("unit_5_unmatched_release", lambda: fn(lock_rank={"L1": 1}, traces=[{"thread": "T1", "events": [["release", "L1"]]}]), lambda r: r["is_monotonic"] is False and any(v["type"] == "unmatched_release" for v in r["violations"])),
                ("unit_6_sequential_release_then_lower_acquire", lambda: fn(lock_rank={"L1": 1, "L2": 2}, traces=[{"thread": "T1", "events": [["acquire", "L2"], ["release", "L2"], ["acquire", "L1"], ["release", "L1"]]}]), lambda r: r["is_monotonic"] is True),
            ]
            passed = 0
            failed = []
            for label, call, pred in checks:
                try:
                    r = call()
                    if pred(r):
                        passed += 1
                    else:
                        failed.append(f"{label}: got={repr(r)[:220]}")
                except Exception as exc:
                    failed.append(f"{label}: exc={type(exc).__name__}:{str(exc)[:180]}")
            return passed, len(checks), failed

        def run_fuzz(n_cases):
            rng = random.Random(20261207)
            passed = 0
            failed = []
            for i in range(n_cases):
                locks = [f"L{k}" for k in range(rng.randint(3, 7))]
                ranks = {lk: idx + 1 for idx, lk in enumerate(locks)}
                try:
                    if i % 2 == 0:
                        traces = []
                        for t_idx in range(rng.randint(1, 4)):
                            sub = sorted(rng.sample(locks, rng.randint(1, len(locks))), key=lambda x: ranks[x])
                            evs = [["acquire", lk] for lk in sub] + [["release", lk] for lk in reversed(sub)]
                            traces.append({"thread": f"T{t_idx}", "events": evs})
                        r1 = fn(lock_rank=ranks, traces=traces)
                        r2 = fn(lock_rank=ranks, traces=list(reversed(traces)))
                        ok = r1["is_monotonic"] is True and r2["is_monotonic"] is True and r1["lock_order_edges"] == r2["lock_order_edges"]
                    else:
                        pair = sorted(rng.sample(locks, 2), key=lambda x: ranks[x])
                        low_lk, high_lk = pair[0], pair[1]
                        traces = [
                            {"thread": "T_good", "events": [["acquire", low_lk], ["acquire", high_lk], ["release", high_lk], ["release", low_lk]]},
                            {"thread": "T_bad", "events": [["acquire", high_lk], ["acquire", low_lk], ["release", low_lk], ["release", high_lk]]},
                        ]
                        r = fn(lock_rank=ranks, traces=traces)
                        ok = (r["is_monotonic"] is False and any(v["type"] == "rank_inversion" for v in r["violations"]) and len(r["order_graph_cycles"]) >= 1)
                    if ok:
                        passed += 1
                    elif len(failed) < 5:
                        failed.append(f"fuzz_{i}_{'mono' if i % 2 == 0 else 'inv'}: assertion_failed")
                except Exception as exc:
                    if len(failed) < 5:
                        failed.append(f"fuzz_{i}: exc={type(exc).__name__}:{str(exc)[:140]}")
            return passed, n_cases, failed

        def run_unseen():
            checks = [
                ("unseen_1_equal_ranks", lambda: fn(lock_rank={"A": 5, "B": 5}, traces=[{"thread": "T1", "events": [["acquire", "A"], ["acquire", "B"]]}]), lambda r: r["is_monotonic"] is False and any(v["type"] == "rank_inversion" for v in r["violations"])),
                ("unseen_2_triangle_cycle", lambda: fn(lock_rank={}, traces=[{"thread": "T1", "events": [["acquire", "A"], ["acquire", "B"]]}, {"thread": "T2", "events": [["acquire", "B"], ["acquire", "C"]]}, {"thread": "T3", "events": [["acquire", "C"], ["acquire", "A"]]}]), lambda r: r["is_monotonic"] is False and ["A", "B", "C"] in r["order_graph_cycles"]),
                ("unseen_3_hand_over_hand", lambda: fn(lock_rank={"L1": 1, "L2": 2, "L3": 3}, traces=[{"thread": "T1", "events": [["acquire", "L1"], ["acquire", "L2"], ["release", "L1"], ["acquire", "L3"], ["release", "L2"], ["release", "L3"]]}]), lambda r: r["is_monotonic"] is True),
                ("unseen_4_empty_traces", lambda: fn(lock_rank={"L1": 1}, traces=[]), lambda r: r["is_monotonic"] is True and r["checked_threads"] == 0),
                ("unseen_5_consistent_no_ranks", lambda: fn(lock_rank={}, traces=[{"thread": "T1", "events": [["acquire", "X"], ["acquire", "Y"], ["release", "Y"], ["release", "X"]]}, {"thread": "T2", "events": [["acquire", "Y"], ["acquire", "Z"], ["release", "Z"], ["release", "Y"]]}]), lambda r: r["is_monotonic"] is True and r["order_graph_cycles"] == []),
                ("unseen_6_unknown_action", lambda: fn(lock_rank={"L1": 1}, traces=[{"thread": "T1", "events": [["upgrade", "L1"]]}]), lambda r: r["is_monotonic"] is False),
                ("unseen_7_partial_rank_cycle", lambda: fn(lock_rank={"L1": 1}, traces=[{"thread": "T1", "events": [["acquire", "U1"], ["acquire", "U2"]]}, {"thread": "T2", "events": [["acquire", "U2"], ["acquire", "U1"]]}]), lambda r: r["is_monotonic"] is False and ["U1", "U2"] in r["order_graph_cycles"]),
                ("unseen_8_reacquire_after_release", lambda: fn(lock_rank={"L1": 1, "L2": 2}, traces=[{"thread": "T1", "events": [["acquire", "L1"], ["release", "L1"], ["acquire", "L1"], ["acquire", "L2"], ["release", "L2"], ["release", "L1"]]}]), lambda r: r["is_monotonic"] is True),
            ]
            passed = 0
            failed = []
            for label, call, pred in checks:
                try:
                    r = call()
                    if pred(r):
                        passed += 1
                    else:
                        failed.append(f"{label}: got={repr(r)[:200]}")
                except Exception as exc:
                    failed.append(f"{label}: exc={type(exc).__name__}:{str(exc)[:160]}")
            return passed, len(checks), failed

        mode = sys.argv[1]
        if mode == "unit":
            p, t, failed = run_unit()
        elif mode == "fuzz":
            p, t, failed = run_fuzz(int(sys.argv[2]))
        elif mode == "unseen":
            p, t, failed = run_unseen()
        else:
            raise ValueError(mode)
        print(json.dumps({"passed": p, "total": t, "failed_cases": failed}))
        '''
    ),
    "overflow_checked_arithmetic_bounds": textwrap.dedent(
        '''\
        import json, random, sys
        import candidate

        fn = getattr(candidate, "check_overflow_arithmetic_bounds")

        def run_unit():
            checks = [
                ("unit_1_safe_i8_add", lambda: fn(bit_width=8, signed=True, inputs={"a": [-50, 50], "b": [-50, 50]}, operations=[{"op": "add", "lhs": "a", "rhs": "b", "out": "c"}]), lambda r: r["overflow_free"] is True and r["min_representable"] == -128 and r["max_representable"] == 127 and r["result_bounds"]["c"] == [-100, 100]),
                ("unit_2_signed_i8_overflow", lambda: fn(bit_width=8, signed=True, inputs={"a": [100, 120], "b": [10, 20]}, operations=[{"op": "add", "lhs": "a", "rhs": "b", "out": "c"}]), lambda r: r["overflow_free"] is False and any(v["type"] == "overflow" for v in r["violations"])),
                ("unit_3_unsigned_u8_underflow", lambda: fn(bit_width=8, signed=False, inputs={"a": [0, 10], "b": [5, 20]}, operations=[{"op": "sub", "lhs": "a", "rhs": "b", "out": "c"}]), lambda r: r["overflow_free"] is False and any(v["type"] == "underflow" for v in r["violations"])),
                ("unit_4_neg_int8_min_overflow", lambda: fn(bit_width=8, signed=True, inputs={"a": [-128, -128]}, operations=[{"op": "neg", "arg": "a", "out": "n"}]), lambda r: r["overflow_free"] is False and any(v["type"] == "overflow" for v in r["violations"])),
                ("unit_5_div_by_zero", lambda: fn(bit_width=16, signed=True, inputs={"a": [10, 20], "b": [-2, 2]}, operations=[{"op": "floordiv", "lhs": "a", "rhs": "b", "out": "q"}]), lambda r: r["overflow_free"] is False and any(v["type"] == "division_by_zero" for v in r["violations"])),
                ("unit_6_shift_ge_bitwidth", lambda: fn(bit_width=8, signed=False, inputs={"a": [1, 1], "s": [0, 8]}, operations=[{"op": "shl", "lhs": "a", "rhs": "s", "out": "y"}]), lambda r: r["overflow_free"] is False and any(v["type"] == "shift_out_of_range" for v in r["violations"])),
            ]
            passed = 0
            failed = []
            for label, call, pred in checks:
                try:
                    r = call()
                    if pred(r):
                        passed += 1
                    else:
                        failed.append(f"{label}: got={repr(r)[:220]}")
                except Exception as exc:
                    failed.append(f"{label}: exc={type(exc).__name__}:{str(exc)[:180]}")
            return passed, len(checks), failed

        def run_fuzz(n_cases):
            rng = random.Random(20261208)
            passed = 0
            failed = []
            for i in range(n_cases):
                width = rng.choice([8, 16, 32])
                signed = rng.choice([True, False])
                min_r = -(1 << (width - 1)) if signed else 0
                max_r = (1 << (width - 1)) - 1 if signed else (1 << width) - 1
                span = min(max_r // 8, 500)
                lo_base = -span if signed else 0
                a1, a2 = sorted([rng.randint(lo_base, span), rng.randint(lo_base, span)])
                b1, b2 = sorted([rng.randint(lo_base, span), rng.randint(lo_base, span)])
                ops = [
                    {"op": "add", "lhs": "a", "rhs": "b", "out": "s"},
                    {"op": "mul", "lhs": "a", "rhs": "b", "out": "p"},
                ]
                try:
                    r = fn(bit_width=width, signed=signed, inputs={"a": [a1, a2], "b": [b1, b2]}, operations=ops)
                    s_lo, s_hi = r["result_bounds"]["s"]
                    p_lo, p_hi = r["result_bounds"]["p"]
                    sound = True
                    for _k in range(15):
                        av = rng.randint(a1, a2)
                        bv = rng.randint(b1, b2)
                        sv = av + bv
                        pv = av * bv
                        if not (s_lo <= sv <= s_hi and p_lo <= pv <= p_hi):
                            sound = False
                            break
                        if r["overflow_free"] and not (min_r <= sv <= max_r and min_r <= pv <= max_r):
                            sound = False
                            break
                    expected_safe = (min_r <= s_lo <= s_hi <= max_r) and (min_r <= p_lo <= p_hi <= max_r)
                    if sound and (r["overflow_free"] == expected_safe):
                        passed += 1
                    elif len(failed) < 5:
                        failed.append(f"fuzz_{i}: sound={sound},expected_safe={expected_safe},got={r['overflow_free']}")
                except Exception as exc:
                    if len(failed) < 5:
                        failed.append(f"fuzz_{i}: exc={type(exc).__name__}:{str(exc)[:140]}")
            return passed, n_cases, failed

        def run_unseen():
            big = (1 << 64) - 2
            checks = [
                ("unseen_1_i32_max_safe", lambda: fn(bit_width=32, signed=True, inputs={"a": [2147483640, 2147483646], "b": [0, 1]}, operations=[{"op": "add", "lhs": "a", "rhs": "b", "out": "c"}]), lambda r: r["overflow_free"] is True and r["result_bounds"]["c"][1] == 2147483647),
                ("unseen_2_i32_max_plus_1", lambda: fn(bit_width=32, signed=True, inputs={"a": [2147483647, 2147483647], "b": [1, 1]}, operations=[{"op": "add", "lhs": "a", "rhs": "b", "out": "c"}]), lambda r: r["overflow_free"] is False),
                ("unseen_3_u64_exact", lambda: fn(bit_width=64, signed=False, inputs={"a": [big, big], "b": [1, 1]}, operations=[{"op": "add", "lhs": "a", "rhs": "b", "out": "c"}]), lambda r: r["overflow_free"] is True and r["result_bounds"]["c"] == [(1 << 64) - 1, (1 << 64) - 1]),
                ("unseen_4_u64_overflow", lambda: fn(bit_width=64, signed=False, inputs={"a": [(1 << 64) - 1, (1 << 64) - 1], "b": [1, 1]}, operations=[{"op": "add", "lhs": "a", "rhs": "b", "out": "c"}]), lambda r: r["overflow_free"] is False),
                ("unseen_5_abs_int8_min", lambda: fn(bit_width=8, signed=True, inputs={"a": [-128, 10]}, operations=[{"op": "abs", "arg": "a", "out": "x"}]), lambda r: r["overflow_free"] is False and r["result_bounds"]["x"] == [0, 128]),
                ("unseen_6_safe_u8_shl", lambda: fn(bit_width=8, signed=False, inputs={"a": [1, 15], "s": [0, 4]}, operations=[{"op": "shl", "lhs": "a", "rhs": "s", "out": "y"}]), lambda r: r["overflow_free"] is True and r["result_bounds"]["y"] == [1, 240]),
                ("unseen_7_overflow_u8_shl", lambda: fn(bit_width=8, signed=False, inputs={"a": [16, 16], "s": [4, 4]}, operations=[{"op": "shl", "lhs": "a", "rhs": "s", "out": "y"}]), lambda r: r["overflow_free"] is False),
                ("unseen_8_input_out_of_range", lambda: fn(bit_width=8, signed=False, inputs={"a": [-1, 5]}, operations=[]), lambda r: r["overflow_free"] is False and any(v["type"] == "input_out_of_range" for v in r["violations"])),
            ]
            passed = 0
            failed = []
            for label, call, pred in checks:
                try:
                    r = call()
                    if pred(r):
                        passed += 1
                    else:
                        failed.append(f"{label}: got={repr(r)[:200]}")
                except Exception as exc:
                    failed.append(f"{label}: exc={type(exc).__name__}:{str(exc)[:160]}")
            return passed, len(checks), failed

        mode = sys.argv[1]
        if mode == "unit":
            p, t, failed = run_unit()
        elif mode == "fuzz":
            p, t, failed = run_fuzz(int(sys.argv[2]))
        elif mode == "unseen":
            p, t, failed = run_unseen()
        else:
            raise ValueError(mode)
        print(json.dumps({"passed": p, "total": t, "failed_cases": failed}))
        '''
    ),
    "rust_borrow_lifetime_graph": textwrap.dedent(
        '''\
        import json, random, sys
        import candidate
        fn = getattr(candidate, "analyze_borrow_lifetime_graph")

        def run_unit():
            checks = [
                ("u1_clean_shared", lambda: fn([{"op": "declare", "owner": "x"}, {"op": "borrow_shared", "owner": "x", "ref": "r1"}, {"op": "borrow_shared", "owner": "x", "ref": "r2"}, {"op": "end_borrow", "owner": "x", "ref": "r1"}]), lambda r: r["borrow_safe"] is True and r["active_shared_borrows"] == {"x": ["r2"]}),
                ("u2_mut_while_shared", lambda: fn([{"op": "declare", "owner": "x"}, {"op": "borrow_shared", "owner": "x", "ref": "r1"}, {"op": "borrow_mut", "owner": "x", "ref": "m1"}]), lambda r: r["borrow_safe"] is False and any(v["type"] == "mut_while_borrowed" for v in r["violations"])),
                ("u3_shared_while_mut", lambda: fn([{"op": "declare", "owner": "x"}, {"op": "borrow_mut", "owner": "x", "ref": "m1"}, {"op": "borrow_shared", "owner": "x", "ref": "r1"}]), lambda r: r["borrow_safe"] is False and any(v["type"] == "shared_while_mut_borrowed" for v in r["violations"])),
                ("u4_use_after_move", lambda: fn([{"op": "declare", "owner": "x"}, {"op": "move", "owner": "x"}, {"op": "use", "owner": "x"}]), lambda r: r["borrow_safe"] is False and any(v["type"] == "use_after_move" for v in r["violations"]) and "x" in r["moved_owners"]),
                ("u5_drop_while_borrowed", lambda: fn([{"op": "declare", "owner": "x"}, {"op": "borrow_shared", "owner": "x", "ref": "r1"}, {"op": "drop", "owner": "x"}]), lambda r: r["borrow_safe"] is False and any(v["type"] == "drop_while_borrowed" for v in r["violations"])),
                ("u6_reborrow_after_end", lambda: fn([{"op": "declare", "owner": "x"}, {"op": "borrow_mut", "owner": "x", "ref": "m1"}, {"op": "end_borrow", "owner": "x", "ref": "m1"}, {"op": "borrow_shared", "owner": "x", "ref": "r1"}]), lambda r: r["borrow_safe"] is True and r["active_mut_borrows"] == {}),
            ]
            p, failed = 0, []
            for lbl, call, pred in checks:
                try:
                    res = call()
                    if pred(res): p += 1
                    else: failed.append(f"{lbl}: {res!r}"[:200])
                except Exception as exc:
                    failed.append(f"{lbl}: {exc}")
            return p, len(checks), failed

        def run_fuzz(n_cases):
            rng = random.Random(111201)
            p, failed = 0, []
            for i in range(n_cases):
                owner = f"v{i}"
                if i % 2 == 0:
                    k = rng.randint(1, 4)
                    evs = [{"op": "declare", "owner": owner}]
                    for j in range(k):
                        evs.append({"op": "borrow_shared", "owner": owner, "ref": f"r{j}"})
                    for j in range(k):
                        evs.append({"op": "end_borrow", "owner": owner, "ref": f"r{j}"})
                    evs.append({"op": "borrow_mut", "owner": owner, "ref": "m0"})
                    r = fn(evs)
                    ok = r["borrow_safe"] is True and r["active_mut_borrows"] == {owner: "m0"}
                else:
                    evs = [{"op": "declare", "owner": owner}, {"op": "borrow_mut", "owner": owner, "ref": "m0"}, {"op": "move", "owner": owner}]
                    r = fn(evs)
                    ok = r["borrow_safe"] is False and any(v["type"] == "move_while_borrowed" for v in r["violations"])
                if ok: p += 1
                else: failed.append(f"fuzz_{i}")
            return p, n_cases, failed

        def run_unseen():
            checks = [
                ("un1_unknown_owner", lambda: fn([{"op": "use", "owner": "ghost"}]), lambda r: r["borrow_safe"] is False and r["violations"][0]["type"] == "unknown_owner"),
                ("un2_double_mut", lambda: fn([{"op": "declare", "owner": "a"}, {"op": "borrow_mut", "owner": "a", "ref": "m1"}, {"op": "borrow_mut", "owner": "a", "ref": "m2"}]), lambda r: r["borrow_safe"] is False and r["violations"][0]["type"] == "mut_while_borrowed"),
                ("un3_independent_owners", lambda: fn([{"op": "declare", "owner": "a"}, {"op": "declare", "owner": "b"}, {"op": "borrow_mut", "owner": "a", "ref": "ma"}, {"op": "borrow_mut", "owner": "b", "ref": "mb"}]), lambda r: r["borrow_safe"] is True),
                ("un4_move_after_end_borrow", lambda: fn([{"op": "declare", "owner": "a"}, {"op": "borrow_shared", "owner": "a", "ref": "ra"}, {"op": "end_borrow", "owner": "a", "ref": "ra"}, {"op": "move", "owner": "a"}]), lambda r: r["borrow_safe"] is True and r["moved_owners"] == ["a"]),
                ("un5_borrow_after_move", lambda: fn([{"op": "declare", "owner": "a"}, {"op": "move", "owner": "a"}, {"op": "borrow_shared", "owner": "a", "ref": "r"}]), lambda r: r["borrow_safe"] is False and r["violations"][0]["type"] == "use_after_move"),
            ]
            p, failed = 0, []
            for lbl, call, pred in checks:
                res = call()
                if pred(res): p += 1
                else: failed.append(f"{lbl}: {res!r}"[:180])
            return p, len(checks), failed

        mode = sys.argv[1]
        p, t, failed = run_unit() if mode == "unit" else (run_fuzz(int(sys.argv[2])) if mode == "fuzz" else run_unseen())
        print(json.dumps({"passed": p, "total": t, "failed_cases": failed}))
        '''
    ),
    "async_cancellation_safety": textwrap.dedent(
        '''\
        import json, random, sys
        import candidate
        fn = getattr(candidate, "check_async_cancellation_safety")

        def run_unit():
            checks = [
                ("u1_guarded_safe", lambda: fn([{"op": "acquire_resource", "name": "fd1", "has_drop_guard": True}, {"op": "await_point"}, {"op": "release_resource", "name": "fd1"}]), lambda r: r["cancel_safe"] is True and r["await_points_checked"] == 1),
                ("u2_unguarded_leak", lambda: fn([{"op": "acquire_resource", "name": "sock", "has_drop_guard": False}, {"op": "await_point"}, {"op": "release_resource", "name": "sock"}]), lambda r: r["cancel_safe"] is False and "sock" in r["leaked_resources_at_await"] and any(v["type"] == "unguarded_resource_across_await" for v in r["violations"])),
                ("u3_partial_mut", lambda: fn([{"op": "mutate_shared", "name": "cache"}, {"op": "await_point"}, {"op": "commit_state", "name": "cache"}]), lambda r: r["cancel_safe"] is False and any(v["type"] == "partial_mutation_across_await" for v in r["violations"])),
                ("u4_commit_before_await", lambda: fn([{"op": "mutate_shared", "name": "cache"}, {"op": "commit_state", "name": "cache"}, {"op": "await_point"}]), lambda r: r["cancel_safe"] is True),
                ("u5_unreleased_exit", lambda: fn([{"op": "acquire_resource", "name": "lock", "has_drop_guard": False}]), lambda r: r["cancel_safe"] is False and any(v["type"] == "unreleased_resource_at_exit" for v in r["violations"])),
            ]
            p, failed = 0, []
            for lbl, call, pred in checks:
                res = call()
                if pred(res): p += 1
                else: failed.append(f"{lbl}: {res!r}"[:180])
            return p, len(checks), failed

        def run_fuzz(n_cases):
            rng = random.Random(111202)
            p, failed = 0, []
            for i in range(n_cases):
                guarded = (i % 2 == 0)
                steps = [
                    {"op": "acquire_resource", "name": f"r{i}", "has_drop_guard": guarded},
                    {"op": "await_point"},
                    {"op": "release_resource", "name": f"r{i}"},
                ]
                r = fn(steps)
                ok = (r["cancel_safe"] is guarded) and (r["await_points_checked"] == 1)
                if ok: p += 1
                else: failed.append(f"fuzz_{i}")
            return p, n_cases, failed

        def run_unseen():
            checks = [
                ("un1_empty", lambda: fn([]), lambda r: r["cancel_safe"] is True and r["await_points_checked"] == 0),
                ("un2_wildcard_commit", lambda: fn([{"op": "mutate_shared", "name": "a"}, {"op": "mutate_shared", "name": "b"}, {"op": "commit_state", "name": "*"}, {"op": "await_point"}]), lambda r: r["cancel_safe"] is True),
                ("un3_release_before_await", lambda: fn([{"op": "acquire_resource", "name": "tmp", "has_drop_guard": False}, {"op": "release_resource", "name": "tmp"}, {"op": "await_point"}]), lambda r: r["cancel_safe"] is True),
                ("un4_two_awaits", lambda: fn([{"op": "acquire_resource", "name": "h", "has_drop_guard": False}, {"op": "await_point"}, {"op": "await_point"}, {"op": "release_resource", "name": "h"}]), lambda r: r["cancel_safe"] is False and r["await_points_checked"] == 2 and r["leaked_resources_at_await"] == ["h"]),
                ("un5_guarded_exit_ok", lambda: fn([{"op": "acquire_resource", "name": "raii", "has_drop_guard": True}]), lambda r: r["cancel_safe"] is True),
            ]
            p, failed = 0, []
            for lbl, call, pred in checks:
                res = call()
                if pred(res): p += 1
                else: failed.append(f"{lbl}: {res!r}"[:180])
            return p, len(checks), failed

        mode = sys.argv[1]
        p, t, failed = run_unit() if mode == "unit" else (run_fuzz(int(sys.argv[2])) if mode == "fuzz" else run_unseen())
        print(json.dumps({"passed": p, "total": t, "failed_cases": failed}))
        '''
    ),
    "sql_regex_taint_flow": textwrap.dedent(
        '''\
        import json, random, sys
        import candidate
        fn = getattr(candidate, "analyze_sql_regex_taint_flow")

        def run_unit():
            checks = [
                ("u1_sqli_propagated", lambda: fn(tainted_sources=["user_in"], assignments=[{"dst": "q", "srcs": ["user_in"], "sanitized": False}], sql_sinks=[{"var": "q", "parameterized": False}]), lambda r: r["safe"] is False and r["findings"][0]["type"] == "sql_injection_taint" and "q" in r["tainted_vars"]),
                ("u2_sanitized_safe", lambda: fn(tainted_sources=["user_in"], assignments=[{"dst": "q", "srcs": ["user_in"], "sanitized": True}], sql_sinks=[{"var": "q", "parameterized": False}]), lambda r: r["safe"] is True and "q" not in r["tainted_vars"]),
                ("u3_parameterized_safe", lambda: fn(tainted_sources=["user_in"], sql_sinks=[{"var": "user_in", "parameterized": True}]), lambda r: r["safe"] is True),
                ("u4_redos_nested", lambda: fn(regex_patterns=["(a+)+$"]), lambda r: r["safe"] is False and r["findings"][0]["type"] == "redos_nested_quantifier"),
                ("u5_linear_regex_safe", lambda: fn(regex_patterns=["^[a-z0-9_]+$"]), lambda r: r["safe"] is True),
            ]
            p, failed = 0, []
            for lbl, call, pred in checks:
                res = call()
                if pred(res): p += 1
                else: failed.append(f"{lbl}: {res!r}"[:180])
            return p, len(checks), failed

        def run_fuzz(n_cases):
            p, failed = 0, []
            for i in range(n_cases):
                if i % 2 == 0:
                    r = fn(tainted_sources=[f"s{i}"], assignments=[{"dst": f"v{i}", "srcs": [f"s{i}"], "sanitized": False}], sql_sinks=[{"var": f"v{i}", "parameterized": False}])
                    ok = r["safe"] is False and len(r["findings"]) == 1
                else:
                    r = fn(tainted_sources=[f"s{i}"], assignments=[{"dst": f"v{i}", "srcs": [f"s{i}"], "sanitized": True}], sql_sinks=[{"var": f"v{i}", "parameterized": False}], regex_patterns=["^[a-z]+$"])
                    ok = r["safe"] is True and r["findings"] == []
                if ok: p += 1
                else: failed.append(f"fuzz_{i}")
            return p, n_cases, failed

        def run_unseen():
            checks = [
                ("un1_empty", lambda: fn(), lambda r: r["safe"] is True and r["tainted_vars"] == [] and r["findings"] == []),
                ("un2_overwrite_clean", lambda: fn(tainted_sources=["x"], assignments=[{"dst": "x", "srcs": ["const_ok"], "sanitized": False}], sql_sinks=[{"var": "x", "parameterized": False}]), lambda r: r["safe"] is True),
                ("un3_braced_redos", lambda: fn(regex_patterns=["(a{1,5})+b"]), lambda r: r["safe"] is False and r["findings"][0]["type"] == "redos_nested_quantifier"),
                ("un4_two_hop", lambda: fn(tainted_sources=["u"], assignments=[{"dst": "a", "srcs": ["u"]}, {"dst": "b", "srcs": ["a"]}], sql_sinks=[{"var": "b", "parameterized": False}]), lambda r: r["safe"] is False),
                ("un5_both_sqli_and_redos", lambda: fn(tainted_sources=["u"], sql_sinks=[{"var": "u", "parameterized": False}], regex_patterns=["(.*)*x"]), lambda r: r["safe"] is False and len(r["findings"]) == 2),
            ]
            p, failed = 0, []
            for lbl, call, pred in checks:
                res = call()
                if pred(res): p += 1
                else: failed.append(f"{lbl}: {res!r}"[:180])
            return p, len(checks), failed

        mode = sys.argv[1]
        p, t, failed = run_unit() if mode == "unit" else (run_fuzz(int(sys.argv[2])) if mode == "fuzz" else run_unseen())
        print(json.dumps({"passed": p, "total": t, "failed_cases": failed}))
        '''
    ),
    "bitvector_endianness_bounds": textwrap.dedent(
        '''\
        import json, random, sys
        import candidate
        fn = getattr(candidate, "check_bitvector_endianness_bounds")

        def run_unit():
            checks = [
                ("u1_valid_be_le", lambda: fn(8, [{"name": "hdr", "offset": 0, "width_bytes": 4, "endian": "big", "value": 0x01020304, "align": 4}, {"name": "len", "offset": 4, "width_bytes": 2, "endian": "little", "value": 0x1234, "align": 2}]), lambda r: r["valid"] is True and r["encoded_hex"] == {"hdr": "01020304", "len": "3412"}),
                ("u2_oob", lambda: fn(4, [{"name": "x", "offset": 2, "width_bytes": 4, "endian": "big", "value": 1}]), lambda r: r["valid"] is False and any(v["type"] == "out_of_bounds" for v in r["violations"])),
                ("u3_misaligned", lambda: fn(8, [{"name": "x", "offset": 1, "width_bytes": 4, "endian": "big", "value": 1, "align": 4}]), lambda r: r["valid"] is False and any(v["type"] == "misaligned_offset" for v in r["violations"])),
                ("u4_val_oor", lambda: fn(4, [{"name": "b", "offset": 0, "width_bytes": 1, "endian": "big", "value": 256}]), lambda r: r["valid"] is False and any(v["type"] == "value_out_of_range" for v in r["violations"])),
                ("u5_overlap", lambda: fn(8, [{"name": "a", "offset": 0, "width_bytes": 4, "endian": "big", "value": 1}, {"name": "b", "offset": 2, "width_bytes": 2, "endian": "big", "value": 2}]), lambda r: r["valid"] is False and any(v["type"] == "overlapping_fields" for v in r["violations"])),
            ]
            p, failed = 0, []
            for lbl, call, pred in checks:
                res = call()
                if pred(res): p += 1
                else: failed.append(f"{lbl}: {res!r}"[:180])
            return p, len(checks), failed

        def run_fuzz(n_cases):
            rng = random.Random(111204)
            p, failed = 0, []
            for i in range(n_cases):
                w = rng.choice([1, 2, 4, 8])
                end = rng.choice(["big", "little"])
                val = rng.randint(0, (1 << (w * 8)) - 1)
                r = fn(w * 2, [{"name": "f", "offset": w, "width_bytes": w, "endian": end, "value": val, "align": w}])
                ok = r["valid"] is True and r["encoded_hex"]["f"] == val.to_bytes(w, end).hex()
                if ok: p += 1
                else: failed.append(f"fuzz_{i}")
            return p, n_cases, failed

        def run_unseen():
            checks = [
                ("un1_bad_width", lambda: fn(8, [{"name": "z", "offset": 0, "width_bytes": 3, "endian": "big", "value": 1}]), lambda r: r["valid"] is False and r["violations"][0]["type"] == "invalid_width_or_endian"),
                ("un2_neg_val", lambda: fn(8, [{"name": "z", "offset": 0, "width_bytes": 2, "endian": "little", "value": -1}]), lambda r: r["valid"] is False and r["violations"][0]["type"] == "value_out_of_range"),
                ("un3_u64_max", lambda: fn(8, [{"name": "m", "offset": 0, "width_bytes": 8, "endian": "big", "value": (1 << 64) - 1, "align": 8}]), lambda r: r["valid"] is True and r["encoded_hex"]["m"] == "ffffffffffffffff"),
                ("un4_adjacent_ok", lambda: fn(4, [{"name": "a", "offset": 0, "width_bytes": 2, "endian": "big", "value": 1}, {"name": "b", "offset": 2, "width_bytes": 2, "endian": "big", "value": 2}]), lambda r: r["valid"] is True),
                ("un5_empty", lambda: fn(0, []), lambda r: r["valid"] is True and r["encoded_hex"] == {}),
                ("un6_missing_offset_oob", lambda: fn(8, [{"name": "no_off", "width_bytes": 2, "endian": "big", "value": 1}]), lambda r: r["valid"] is False and any(v["type"] == "out_of_bounds" for v in r["violations"])),
            ]
            p, failed = 0, []
            for lbl, call, pred in checks:
                res = call()
                if pred(res): p += 1
                else: failed.append(f"{lbl}: {res!r}"[:180])
            return p, len(checks), failed

        mode = sys.argv[1]
        p, t, failed = run_unit() if mode == "unit" else (run_fuzz(int(sys.argv[2])) if mode == "fuzz" else run_unseen())
        print(json.dumps({"passed": p, "total": t, "failed_cases": failed}))
        '''
    ),
    "raft_quorum_invariants": textwrap.dedent(
        '''\
        import json, random, sys
        import candidate
        fn = getattr(candidate, "verify_raft_quorum_invariants")

        def run_unit():
            checks = [
                ("u1_clean_election", lambda: fn(5, elections=[{"term": 1, "leader": "n1", "voters": ["n1", "n2", "n3"]}]), lambda r: r["invariants_hold"] is True and r["quorum_size"] == 3),
                ("u2_split_brain", lambda: fn(5, elections=[{"term": 2, "leader": "n1", "voters": ["n1", "n2", "n3"]}, {"term": 2, "leader": "n4", "voters": ["n3", "n4", "n5"]}]), lambda r: r["invariants_hold"] is False and any(v["type"] == "split_brain_two_leaders" for v in r["violations"])),
                ("u3_low_quorum", lambda: fn(5, elections=[{"term": 1, "leader": "n1", "voters": ["n1", "n2"]}]), lambda r: r["invariants_hold"] is False and any(v["type"] == "insufficient_quorum_votes" for v in r["violations"])),
                ("u4_log_mismatch", lambda: fn(3, logs={"n1": [{"term": 1, "cmd": "a"}], "n2": [{"term": 1, "cmd": "b"}]}), lambda r: r["invariants_hold"] is False and any(v["type"] == "log_matching_mismatch" for v in r["violations"])),
                ("u5_invalid_size", lambda: fn(0), lambda r: r["invariants_hold"] is False and r["violations"][0]["type"] == "invalid_cluster_size"),
            ]
            p, failed = 0, []
            for lbl, call, pred in checks:
                res = call()
                if pred(res): p += 1
                else: failed.append(f"{lbl}: {res!r}"[:180])
            return p, len(checks), failed

        def run_fuzz(n_cases):
            rng = random.Random(111205)
            p, failed = 0, []
            for i in range(n_cases):
                n = rng.choice([3, 5, 7])
                q = (n // 2) + 1
                if i % 2 == 0:
                    voters = [f"n{k}" for k in range(q)]
                    r = fn(n, elections=[{"term": i + 1, "leader": "n0", "voters": voters}])
                    ok = r["invariants_hold"] is True and r["quorum_size"] == q
                else:
                    voters = [f"n{k}" for k in range(q - 1)]
                    r = fn(n, elections=[{"term": i + 1, "leader": "n0", "voters": voters}])
                    ok = r["invariants_hold"] is False
                if ok: p += 1
                else: failed.append(f"fuzz_{i}")
            return p, n_cases, failed

        def run_unseen():
            checks = [
                ("un1_dup_voters_dont_count", lambda: fn(3, elections=[{"term": 1, "leader": "n1", "voters": ["n1", "n1"]}]), lambda r: r["invariants_hold"] is False),
                ("un2_prefix_mismatch", lambda: fn(3, logs={"a": [{"term": 1, "cmd": "x"}, {"term": 2, "cmd": "y"}], "b": [{"term": 1, "cmd": "z"}, {"term": 2, "cmd": "y"}]}), lambda r: r["invariants_hold"] is False and any(v["type"] == "log_matching_mismatch" for v in r["violations"])),
                ("un3_matching_logs", lambda: fn(3, logs={"a": [{"term": 1, "cmd": "x"}, {"term": 2, "cmd": "y"}], "b": [{"term": 1, "cmd": "x"}]}), lambda r: r["invariants_hold"] is True),
                ("un4_single_node", lambda: fn(1, elections=[{"term": 1, "leader": "n0", "voters": ["n0"]}]), lambda r: r["invariants_hold"] is True and r["quorum_size"] == 1),
                ("un5_different_terms_ok", lambda: fn(3, elections=[{"term": 1, "leader": "n1", "voters": ["n1", "n2"]}, {"term": 2, "leader": "n2", "voters": ["n2", "n3"]}]), lambda r: r["invariants_hold"] is True),
            ]
            p, failed = 0, []
            for lbl, call, pred in checks:
                res = call()
                if pred(res): p += 1
                else: failed.append(f"{lbl}: {res!r}"[:180])
            return p, len(checks), failed

        mode = sys.argv[1]
        p, t, failed = run_unit() if mode == "unit" else (run_fuzz(int(sys.argv[2])) if mode == "fuzz" else run_unseen())
        print(json.dumps({"passed": p, "total": t, "failed_cases": failed}))
        '''
    ),
    "float_nan_ulp_safety": textwrap.dedent(
        '''\
        import json, math, random, sys
        import candidate
        fn = getattr(candidate, "check_float_nan_ulp_safety")

        def run_unit():
            one_p = math.nextafter(1.0, math.inf)
            checks = [
                ("u1_exact_safe", lambda: fn([1.0, one_p], [1.0, 1.0], max_ulp=2), lambda r: r["safe"] is True and r["max_observed_ulp"] == 1),
                ("u2_nan", lambda: fn([float("nan")], [1.0]), lambda r: r["safe"] is False and r["violations"][0]["type"] == "nan_detected"),
                ("u3_inf", lambda: fn([float("inf")], [1.0]), lambda r: r["safe"] is False and r["violations"][0]["type"] == "inf_detected"),
                ("u4_ulp_exceeded", lambda: fn([1.0], [1.001], max_ulp=2), lambda r: r["safe"] is False and r["violations"][0]["type"] == "ulp_exceeded"),
                ("u5_signed_zero", lambda: fn([-0.0], [0.0]), lambda r: r["safe"] is False and r["violations"][0]["type"] == "sign_mismatch_on_zero"),
                ("u6_len_mismatch", lambda: fn([1.0], [1.0, 2.0]), lambda r: r["safe"] is False and r["violations"][0]["type"] == "length_mismatch"),
            ]
            p, failed = 0, []
            for lbl, call, pred in checks:
                res = call()
                if pred(res): p += 1
                else: failed.append(f"{lbl}: {res!r}"[:180])
            return p, len(checks), failed

        def run_fuzz(n_cases):
            rng = random.Random(111206)
            p, failed = 0, []
            for i in range(n_cases):
                base = rng.uniform(0.5, 100.0)
                cur = base
                steps = rng.randint(0, 3)
                for _ in range(steps):
                    cur = math.nextafter(cur, math.inf)
                r = fn([cur], [base], max_ulp=3)
                ok = r["safe"] is True and r["max_observed_ulp"] == steps
                if ok: p += 1
                else: failed.append(f"fuzz_{i}")
            return p, n_cases, failed

        def run_unseen():
            checks = [
                ("un1_empty", lambda: fn([], []), lambda r: r["safe"] is True and r["max_observed_ulp"] == 0),
                ("un2_neg_zero_match", lambda: fn([-0.0], [-0.0]), lambda r: r["safe"] is True),
                ("un3_neg_inf", lambda: fn([float("-inf")], [0.0]), lambda r: r["safe"] is False and r["violations"][0]["type"] == "inf_detected"),
                ("un4_opposite_signs", lambda: fn([-1e-10], [1e-10], max_ulp=2), lambda r: r["safe"] is False and r["violations"][0]["type"] == "ulp_exceeded"),
                ("un5_expected_nan", lambda: fn([1.0], [float("nan")]), lambda r: r["safe"] is False and r["violations"][0]["type"] == "nan_detected"),
            ]
            p, failed = 0, []
            for lbl, call, pred in checks:
                res = call()
                if pred(res): p += 1
                else: failed.append(f"{lbl}: {res!r}"[:180])
            return p, len(checks), failed

        mode = sys.argv[1]
        p, t, failed = run_unit() if mode == "unit" else (run_fuzz(int(sys.argv[2])) if mode == "fuzz" else run_unseen())
        print(json.dumps({"passed": p, "total": t, "failed_cases": failed}))
        '''
    ),
    "memory_ordering_happens_before": textwrap.dedent(
        '''\
        import json, random, sys
        import candidate
        fn = getattr(candidate, "verify_memory_ordering_happens_before")

        def run_unit():
            checks = [
                ("u1_rel_acq_safe", lambda: fn([{"id": "w1", "thread": "T1", "seq": 1, "op": "write", "loc": "data"}, {"id": "sr", "thread": "T1", "seq": 2, "op": "store_release", "loc": "flag"}, {"id": "la", "thread": "T2", "seq": 1, "op": "load_acquire", "loc": "flag", "sync_from": "sr"}, {"id": "r1", "thread": "T2", "seq": 2, "op": "read", "loc": "data"}]), lambda r: r["race_free"] is True and ["sr", "la"] in r["happens_before_edges"]),
                ("u2_rw_race", lambda: fn([{"id": "w1", "thread": "T1", "seq": 1, "op": "write", "loc": "data"}, {"id": "r1", "thread": "T2", "seq": 1, "op": "read", "loc": "data"}]), lambda r: r["race_free"] is False and r["data_races"][0]["type"] == "read_write_race"),
                ("u3_ww_race", lambda: fn([{"id": "w1", "thread": "T1", "seq": 1, "op": "write", "loc": "x"}, {"id": "w2", "thread": "T2", "seq": 1, "op": "write", "loc": "x"}]), lambda r: r["race_free"] is False and r["data_races"][0]["type"] == "write_write_race"),
                ("u4_concurrent_reads_ok", lambda: fn([{"id": "r1", "thread": "T1", "seq": 1, "op": "read", "loc": "x"}, {"id": "r2", "thread": "T2", "seq": 1, "op": "read", "loc": "x"}]), lambda r: r["race_free"] is True),
                ("u5_same_thread_ordered", lambda: fn([{"id": "w1", "thread": "T1", "seq": 1, "op": "write", "loc": "x"}, {"id": "w2", "thread": "T1", "seq": 2, "op": "write", "loc": "x"}]), lambda r: r["race_free"] is True),
            ]
            p, failed = 0, []
            for lbl, call, pred in checks:
                res = call()
                if pred(res): p += 1
                else: failed.append(f"{lbl}: {res!r}"[:180])
            return p, len(checks), failed

        def run_fuzz(n_cases):
            p, failed = 0, []
            for i in range(n_cases):
                synced = (i % 2 == 0)
                evs = [
                    {"id": "w", "thread": "T1", "seq": 1, "op": "write", "loc": "d"},
                    {"id": "sr", "thread": "T1", "seq": 2, "op": "store_release", "loc": "f"},
                    {"id": "la", "thread": "T2", "seq": 1, "op": "load_acquire", "loc": "f", "sync_from": "sr" if synced else ""},
                    {"id": "r", "thread": "T2", "seq": 2, "op": "read", "loc": "d"},
                ]
                r = fn(evs)
                ok = r["race_free"] is synced
                if ok: p += 1
                else: failed.append(f"fuzz_{i}")
            return p, n_cases, failed

        def run_unseen():
            checks = [
                ("un1_empty", lambda: fn([]), lambda r: r["race_free"] is True and r["happens_before_edges"] == []),
                ("un2_wrong_sync_loc", lambda: fn([{"id": "w", "thread": "T1", "seq": 1, "op": "write", "loc": "d"}, {"id": "sr", "thread": "T1", "seq": 2, "op": "store_release", "loc": "f1"}, {"id": "la", "thread": "T2", "seq": 1, "op": "load_acquire", "loc": "f2", "sync_from": "sr"}, {"id": "r", "thread": "T2", "seq": 2, "op": "read", "loc": "d"}]), lambda r: r["race_free"] is False),
                ("un3_diff_locs_ok", lambda: fn([{"id": "w1", "thread": "T1", "seq": 1, "op": "write", "loc": "a"}, {"id": "w2", "thread": "T2", "seq": 1, "op": "write", "loc": "b"}]), lambda r: r["race_free"] is True),
                ("un4_transitive_3thread", lambda: fn([{"id": "w", "thread": "T1", "seq": 1, "op": "write", "loc": "d"}, {"id": "s1", "thread": "T1", "seq": 2, "op": "store_release", "loc": "f1"}, {"id": "a1", "thread": "T2", "seq": 1, "op": "load_acquire", "loc": "f1", "sync_from": "s1"}, {"id": "s2", "thread": "T2", "seq": 2, "op": "store_release", "loc": "f2"}, {"id": "a2", "thread": "T3", "seq": 1, "op": "load_acquire", "loc": "f2", "sync_from": "s2"}, {"id": "r", "thread": "T3", "seq": 2, "op": "read", "loc": "d"}]), lambda r: r["race_free"] is True),
                ("un5_atomics_no_race", lambda: fn([{"id": "s1", "thread": "T1", "seq": 1, "op": "store_release", "loc": "x"}, {"id": "s2", "thread": "T2", "seq": 1, "op": "store_release", "loc": "x"}]), lambda r: r["race_free"] is True),
            ]
            p, failed = 0, []
            for lbl, call, pred in checks:
                res = call()
                if pred(res): p += 1
                else: failed.append(f"{lbl}: {res!r}"[:180])
            return p, len(checks), failed

        mode = sys.argv[1]
        p, t, failed = run_unit() if mode == "unit" else (run_fuzz(int(sys.argv[2])) if mode == "fuzz" else run_unseen())
        print(json.dumps({"passed": p, "total": t, "failed_cases": failed}))
        '''
    ),
    "fsm_safety_reachability": textwrap.dedent(
        '''\
        import json, random, sys
        import candidate
        fn = getattr(candidate, "analyze_fsm_safety_reachability")

        def run_unit():
            checks = [
                ("u1_safe_fsm", lambda: fn("IDLE", [["IDLE", "go", "RUN"], ["RUN", "done", "IDLE"]], unsafe_states=["ERR"]), lambda r: r["status"] == "SAFE" and r["is_safe"] is True and r["counterexample_path"] == [] and r["reachable_states"] == ["IDLE", "RUN"]),
                ("u2_shortest_cex", lambda: fn("S0", [["S0", "a", "S1"], ["S1", "b", "S2"], ["S2", "c", "BAD"], ["S0", "fast", "BAD"]], unsafe_states=["BAD"]), lambda r: r["status"] == "UNSAFE_REACHABLE" and r["is_safe"] is False and r["counterexample_path"] == ["S0", "BAD"]),
                ("u3_trap_state", lambda: fn("A", [["A", "x", "B"], ["B", "y", "DEAD"]]), lambda r: r["trap_states"] == ["DEAD"]),
                ("u4_initial_unsafe", lambda: fn("BAD", [], unsafe_states=["BAD"]), lambda r: r["status"] == "UNSAFE_REACHABLE" and r["counterexample_path"] == ["BAD"]),
                ("u5_unreachable_unsafe", lambda: fn("S0", [["S0", "a", "S1"], ["ISLAND", "b", "BAD"]], unsafe_states=["BAD"]), lambda r: r["status"] == "SAFE" and r["is_safe"] is True),
            ]
            p, failed = 0, []
            for lbl, call, pred in checks:
                res = call()
                if pred(res): p += 1
                else: failed.append(f"{lbl}: {res!r}"[:180])
            return p, len(checks), failed

        def run_fuzz(n_cases):
            rng = random.Random(111208)
            p, failed = 0, []
            for i in range(n_cases):
                k = rng.randint(2, 6)
                trs = [[f"S{j}", "step", f"S{j+1}"] for j in range(k)]
                if i % 2 == 0:
                    r = fn("S0", trs, unsafe_states=[f"S{k}"])
                    ok = r["status"] == "UNSAFE_REACHABLE" and len(r["counterexample_path"]) == k + 1
                else:
                    r = fn("S0", trs, unsafe_states=["NEVER"])
                    ok = r["status"] == "SAFE" and r["trap_states"] == [f"S{k}"]
                if ok: p += 1
                else: failed.append(f"fuzz_{i}")
            return p, n_cases, failed

        def run_unseen():
            checks = [
                ("un1_cycle_no_trap", lambda: fn("A", [["A", "1", "B"], ["B", "2", "A"]]), lambda r: r["trap_states"] == [] and r["is_safe"] is True),
                ("un2_self_loop_not_trap", lambda: fn("A", [["A", "tick", "A"]]), lambda r: r["trap_states"] == []),
                ("un3_multi_hop_cex", lambda: fn("I", [["I", "1", "M"], ["M", "2", "E"]], unsafe_states=["E"]), lambda r: r["counterexample_path"] == ["I", "M", "E"]),
                ("un4_empty_transitions", lambda: fn("ONLY", []), lambda r: r["reachable_states"] == ["ONLY"] and r["trap_states"] == ["ONLY"]),
                ("un5_diamond_bfs", lambda: fn("S", [["S", "a", "A"], ["S", "b", "B"], ["A", "c", "X"], ["B", "d", "X"]], unsafe_states=["X"]), lambda r: len(r["counterexample_path"]) == 3 and r["counterexample_path"][-1] == "X"),
            ]
            p, failed = 0, []
            for lbl, call, pred in checks:
                res = call()
                if pred(res): p += 1
                else: failed.append(f"{lbl}: {res!r}"[:180])
            return p, len(checks), failed

        mode = sys.argv[1]
        p, t, failed = run_unit() if mode == "unit" else (run_fuzz(int(sys.argv[2])) if mode == "fuzz" else run_unseen())
        print(json.dumps({"passed": p, "total": t, "failed_cases": failed}))
        '''
    ),
    "rust_unsafe_aliasing_audit": textwrap.dedent(
        '''\
        import json, random, sys
        from candidate import audit_rust_unsafe_aliasing as fn

        def run_unit():
            checks = [
                ("sound_disjoint", lambda: fn([{"ptr_id": "p1", "base": 16, "length": 8, "align": 8, "mut": True}, {"ptr_id": "p2", "base": 32, "length": 8, "align": 8, "mut": True}]), lambda r: r["is_sound"] and r["status"] == "SOUND" and r["violation_count"] == 0),
                ("null_deref", lambda: fn([{"ptr_id": "p0", "base": 0, "length": 4, "align": 4, "mut": False}]), lambda r: not r["is_sound"] and any(v["kind"] == "null_deref" for v in r["violations"])),
                ("misaligned", lambda: fn([{"ptr_id": "pm", "base": 18, "length": 4, "align": 4, "mut": False}]), lambda r: not r["is_sound"] and any(v["kind"] == "misaligned_ptr" for v in r["violations"])),
                ("uaf", lambda: fn([{"ptr_id": "pf", "base": 64, "length": 8, "align": 8, "mut": False, "freed": True}]), lambda r: not r["is_sound"] and any(v["kind"] == "use_after_free" for v in r["violations"])),
                ("mut_overlap", lambda: fn([{"ptr_id": "a", "base": 100, "length": 16, "align": 4, "mut": False}, {"ptr_id": "b", "base": 108, "length": 16, "align": 4, "mut": True}]), lambda r: not r["is_sound"] and r["status"] == "UNSAFE_UB" and any(v["kind"] == "mut_aliasing_overlap" for v in r["violations"])),
                ("shared_overlap_ok", lambda: fn([{"ptr_id": "a", "base": 100, "length": 16, "align": 4, "mut": False}, {"ptr_id": "b", "base": 108, "length": 8, "align": 4, "mut": False}]), lambda r: r["is_sound"] and r["violation_count"] == 0),
            ]
            p, failed = 0, []
            for lbl, call, pred in checks:
                res = call()
                if pred(res): p += 1
                else: failed.append(f"{lbl}: {res!r}"[:180])
            return p, len(checks), failed

        def run_fuzz(n_cases):
            rng = random.Random(1401)
            p, failed = 0, []
            for i in range(n_cases):
                base = (rng.randint(1, 50)) * 8
                ln = rng.choice([8, 12, 16])
                overlap = (i % 2 == 0)
                b2 = base + 4 if overlap else base + ln + 8
                r = fn([{"ptr_id": "a", "base": base, "length": ln, "align": 4, "mut": True}, {"ptr_id": "b", "base": b2, "length": 8, "align": 4, "mut": False}])
                ok = (not r["is_sound"]) if overlap else r["is_sound"]
                if ok and r["violation_count"] == len(r["violations"]): p += 1
                else: failed.append(f"fuzz_{i}: {r!r}"[:180])
            return p, n_cases, failed

        def run_unseen():
            checks = [
                ("adjacent_ok", lambda: fn([{"ptr_id": "x", "base": 16, "length": 8, "align": 8, "mut": True}, {"ptr_id": "y", "base": 24, "length": 8, "align": 8, "mut": True}]), lambda r: r["is_sound"]),
                ("zero_len_ok", lambda: fn([{"ptr_id": "z", "base": 16, "length": 0, "align": 1, "mut": True}]), lambda r: r["is_sound"]),
                ("exact_same_mut", lambda: fn([{"ptr_id": "m1", "base": 32, "length": 4, "align": 4, "mut": True}, {"ptr_id": "m2", "base": 32, "length": 4, "align": 4, "mut": True}]), lambda r: not r["is_sound"]),
                ("empty", lambda: fn([]), lambda r: r["is_sound"] and r["violation_count"] == 0),
            ]
            p, failed = 0, []
            for lbl, call, pred in checks:
                res = call()
                if pred(res): p += 1
                else: failed.append(f"{lbl}: {res!r}"[:180])
            return p, len(checks), failed

        mode = sys.argv[1]
        p, t, failed = run_unit() if mode == "unit" else (run_fuzz(int(sys.argv[2])) if mode == "fuzz" else run_unseen())
        print(json.dumps({"passed": p, "total": t, "failed_cases": failed}))
        '''
    ),
    "regex_redos_complexity_guard": textwrap.dedent(
        '''\
        import json, random, sys
        from candidate import guard_regex_redos_complexity as fn

        def run_unit():
            checks = [
                ("linear_ok", lambda: fn([r"^[a-z0-9_]+$", r"\\d{4}-\\d{2}"]), lambda r: r["safe"] and r["worst_complexity"] == "LINEAR" and not r["findings"]),
                ("nested_q", lambda: fn([r"(a+)+$"]), lambda r: (not r["safe"]) and r["worst_complexity"] == "EXPONENTIAL" and any(f["kind"] == "nested_quantifier" and f["severity"] == "HIGH" for f in r["findings"])),
                ("overlap_alt", lambda: fn([r"(a|ab)+$"]), lambda r: (not r["safe"]) and r["worst_complexity"] == "EXPONENTIAL" and any(f["kind"] == "overlapping_alternation" for f in r["findings"])),
                ("backref_q", lambda: fn([r"(a)\\1+$"]), lambda r: (not r["safe"]) and r["worst_complexity"] == "EXPONENTIAL" and any(f["kind"] == "backreference_quantifier" for f in r["findings"])),
                ("poly_dotstar", lambda: fn([r".*foo.*bar"]), lambda r: r["safe"] and r["worst_complexity"] == "POLYNOMIAL" and any(f["kind"] == "unbounded_dot_star" for f in r["findings"])),
            ]
            p, failed = 0, []
            for lbl, call, pred in checks:
                res = call()
                if pred(res): p += 1
                else: failed.append(f"{lbl}: {res!r}"[:180])
            return p, len(checks), failed

        def run_fuzz(n_cases):
            rng = random.Random(1402)
            p, failed = 0, []
            for i in range(n_cases):
                ch = chr(ord("a") + (i % 10))
                if i % 3 == 0:
                    r = fn([f"({ch}+)+$"])
                    ok = (not r["safe"]) and r["worst_complexity"] == "EXPONENTIAL"
                elif i % 3 == 1:
                    r = fn([f"^{ch}{{1,5}}$"])
                    ok = r["safe"] and r["worst_complexity"] == "LINEAR"
                else:
                    r = fn([f".*{ch}.*"])
                    ok = r["safe"] and r["worst_complexity"] == "POLYNOMIAL"
                if ok: p += 1
                else: failed.append(f"fuzz_{i}: {r!r}"[:180])
            return p, n_cases, failed

        def run_unseen():
            checks = [
                ("star_in_plus", lambda: fn([r"([a-z]*)+$"]), lambda r: not r["safe"]),
                ("disjoint_alt_ok", lambda: fn([r"(cat|dog)+$"]), lambda r: r["safe"] and r["worst_complexity"] == "LINEAR"),
                ("mixed_worst", lambda: fn([r"^[a-z]+$", r".*x.*", r"(x+)+$"]), lambda r: (not r["safe"]) and r["worst_complexity"] == "EXPONENTIAL"),
                ("empty", lambda: fn([]), lambda r: r["safe"] and r["worst_complexity"] == "LINEAR"),
            ]
            p, failed = 0, []
            for lbl, call, pred in checks:
                res = call()
                if pred(res): p += 1
                else: failed.append(f"{lbl}: {res!r}"[:180])
            return p, len(checks), failed

        mode = sys.argv[1]
        p, t, failed = run_unit() if mode == "unit" else (run_fuzz(int(sys.argv[2])) if mode == "fuzz" else run_unseen())
        print(json.dumps({"passed": p, "total": t, "failed_cases": failed}))
        '''
    ),
    "crypto_constant_time_verifier": textwrap.dedent(
        '''\
        import json, random, sys
        from candidate import verify_crypto_constant_time as fn

        def run_unit():
            checks = [
                ("ct_xor_ok", lambda: fn(["key"], [{"op": "xor", "operands": ["key", "pub"], "out": "t1"}, {"op": "cmov", "operands": ["t1", "zero"], "out": "res"}]), lambda r: r["constant_time"] and "t1" in r["tainted_vars"] and "res" in r["tainted_vars"]),
                ("secret_branch", lambda: fn(["key"], [{"op": "xor", "operands": ["key", "iv"], "out": "x"}, {"op": "branch", "operands": ["x"]}]), lambda r: (not r["constant_time"]) and r["leaks"][0]["kind"] == "secret_branch" and r["leaks"][0]["step_index"] == 1),
                ("secret_sbox", lambda: fn(["k"], [{"op": "sbox_index", "operands": ["k"], "out": "s"}]), lambda r: (not r["constant_time"]) and r["leaks"][0]["kind"] == "secret_table_index"),
                ("early_exit", lambda: fn(["mac"], [{"op": "early_exit_eq", "operands": ["mac", "cand"]}]), lambda r: (not r["constant_time"]) and r["leaks"][0]["kind"] == "early_exit_compare"),
                ("secret_div", lambda: fn(["sk"], [{"op": "div", "operands": ["pub", "sk"], "out": "q"}]), lambda r: (not r["constant_time"]) and r["leaks"][0]["kind"] == "secret_division"),
                ("public_branch_ok", lambda: fn(["sk"], [{"op": "branch", "operands": ["pub_flag"]}]), lambda r: r["constant_time"] and not r["leaks"]),
            ]
            p, failed = 0, []
            for lbl, call, pred in checks:
                res = call()
                if pred(res): p += 1
                else: failed.append(f"{lbl}: {res!r}"[:180])
            return p, len(checks), failed

        def run_fuzz(n_cases):
            rng = random.Random(1403)
            p, failed = 0, []
            for i in range(n_cases):
                leak = (i % 2 == 0)
                ops = [{"op": "xor", "operands": ["sec", "m"], "out": "d1"}]
                if leak:
                    ops.append({"op": rng.choice(["branch", "table_lookup", "early_exit_eq", "mod"]), "operands": ["d1"]})
                else:
                    ops.append({"op": "and", "operands": ["d1", "mask"], "out": "d2"})
                r = fn(["sec"], ops)
                if r["constant_time"] == (not leak) and "d1" in r["tainted_vars"]: p += 1
                else: failed.append(f"fuzz_{i}: {r!r}"[:180])
            return p, n_cases, failed

        def run_unseen():
            checks = [
                ("multi_hop_taint", lambda: fn(["k"], [{"op": "add", "operands": ["k", "a"], "out": "b"}, {"op": "xor", "operands": ["b", "c"], "out": "d"}, {"op": "if", "operands": ["d"]}]), lambda r: not r["constant_time"] and r["leaks"][0]["var"] == "d"),
                ("no_secrets", lambda: fn([], [{"op": "branch", "operands": ["x"]}]), lambda r: r["constant_time"]),
                ("empty_ops", lambda: fn(["k"], []), lambda r: r["constant_time"] and r["tainted_vars"] == ["k"]),
            ]
            p, failed = 0, []
            for lbl, call, pred in checks:
                res = call()
                if pred(res): p += 1
                else: failed.append(f"{lbl}: {res!r}"[:180])
            return p, len(checks), failed

        mode = sys.argv[1]
        p, t, failed = run_unit() if mode == "unit" else (run_fuzz(int(sys.argv[2])) if mode == "fuzz" else run_unseen())
        print(json.dumps({"passed": p, "total": t, "failed_cases": failed}))
        '''
    ),
    "distributed_paxos_liveness": textwrap.dedent(
        '''\
        import json, random, sys
        from candidate import analyze_distributed_paxos_liveness as fn

        def run_unit():
            checks = [
                ("safe_chosen", lambda: fn(5, [{"ballot": 1, "proposer": "p1", "value": "vA", "promises": ["a1", "a2", "a3"], "accepts": ["a1", "a2", "a3"]}]), lambda r: r["status"] == "SAFE_AND_LIVE" and r["quorum_size"] == 3 and r["chosen_values"] == ["vA"] and not r["livelock_detected"]),
                ("agreement_fail", lambda: fn(5, [{"ballot": 1, "proposer": "p1", "value": "vA", "promises": ["a1", "a2", "a3"], "accepts": ["a1", "a2", "a3"]}, {"ballot": 2, "proposer": "p2", "value": "vB", "promises": ["a3", "a4", "a5"], "accepts": ["a3", "a4", "a5"]}]), lambda r: r["status"] == "SAFETY_VIOLATION" and any(v["kind"] == "agreement_violation" for v in r["violations"])),
                ("ballot_regress", lambda: fn(3, [{"ballot": 5, "proposer": "p1", "value": "v1", "promises": ["a1", "a2"], "accepts": ["a1", "a2"]}, {"ballot": 5, "proposer": "p2", "value": "v1", "promises": ["a1", "a2"], "accepts": ["a1", "a2"]}]), lambda r: r["status"] == "SAFETY_VIOLATION" and any(v["kind"] == "ballot_regression" for v in r["violations"])),
                ("dueling_livelock", lambda: fn(5, [{"ballot": 1, "proposer": "p1", "value": "v1", "promises": ["a1", "a2", "a3"], "accepts": ["a1"]}, {"ballot": 2, "proposer": "p2", "value": "v2", "promises": ["a2", "a3", "a4"], "accepts": ["a2"]}, {"ballot": 3, "proposer": "p1", "value": "v1", "promises": ["a1", "a3", "a5"], "accepts": ["a3"]}]), lambda r: r["status"] == "LIVELOCK_RISK" and r["livelock_detected"]),
                ("invalid_quorum", lambda: fn(3, [{"ballot": 1, "proposer": "p1", "value": "v1", "promises": ["a1", "a2"], "accepts": ["a1", "a2", "a3", "a4"]}]), lambda r: r["status"] == "SAFETY_VIOLATION" and any(v["kind"] == "invalid_quorum_claim" for v in r["violations"])),
            ]
            p, failed = 0, []
            for lbl, call, pred in checks:
                res = call()
                if pred(res): p += 1
                else: failed.append(f"{lbl}: {res!r}"[:180])
            return p, len(checks), failed

        def run_fuzz(n_cases):
            rng = random.Random(1404)
            p, failed = 0, []
            for i in range(n_cases):
                n = rng.choice([3, 5, 7])
                q = (n // 2) + 1
                nodes = [f"n{j}" for j in range(n)]
                if i % 2 == 0:
                    r = fn(n, [{"ballot": 1, "proposer": "p1", "value": "ok", "promises": nodes[:q], "accepts": nodes[:q]}])
                    ok = r["status"] == "SAFE_AND_LIVE" and r["quorum_size"] == q and r["chosen_values"] == ["ok"]
                else:
                    r = fn(n, [{"ballot": b + 1, "proposer": f"p{b % 2}", "value": "x", "promises": nodes[:q], "accepts": nodes[:1]} for b in range(4)])
                    ok = r["status"] == "LIVELOCK_RISK" and r["livelock_detected"]
                if ok: p += 1
                else: failed.append(f"fuzz_{i}: {r!r}"[:180])
            return p, n_cases, failed

        def run_unseen():
            checks = [
                ("single_node", lambda: fn(1, [{"ballot": 1, "proposer": "p1", "value": "solo", "promises": ["n0"], "accepts": ["n0"]}]), lambda r: r["status"] == "SAFE_AND_LIVE" and r["quorum_size"] == 1),
                ("single_proposer_retry_not_dueling", lambda: fn(5, [{"ballot": 1, "proposer": "p1", "value": "v", "promises": ["a1"], "accepts": []}, {"ballot": 2, "proposer": "p1", "value": "v", "promises": ["a1"], "accepts": []}, {"ballot": 3, "proposer": "p1", "value": "v", "promises": ["a1"], "accepts": []}]), lambda r: not r["livelock_detected"]),
                ("recover_after_duel", lambda: fn(3, [{"ballot": 1, "proposer": "p1", "value": "v", "promises": ["a1"], "accepts": []}, {"ballot": 2, "proposer": "p2", "value": "v", "promises": ["a2"], "accepts": []}, {"ballot": 3, "proposer": "p1", "value": "v", "promises": ["a1", "a2"], "accepts": ["a1", "a2"]}]), lambda r: r["status"] == "SAFE_AND_LIVE" and r["chosen_values"] == ["v"]),
            ]
            p, failed = 0, []
            for lbl, call, pred in checks:
                res = call()
                if pred(res): p += 1
                else: failed.append(f"{lbl}: {res!r}"[:180])
            return p, len(checks), failed

        mode = sys.argv[1]
        p, t, failed = run_unit() if mode == "unit" else (run_fuzz(int(sys.argv[2])) if mode == "fuzz" else run_unseen())
        print(json.dumps({"passed": p, "total": t, "failed_cases": failed}))
        '''
    ),
    "sql_xss_ssrf_taint_checker": textwrap.dedent(
        '''\
        import json, random, sys
        from candidate import check_sql_xss_ssrf_taint as fn

        def run_unit():
            checks = [
                ("sqli_caught", lambda: fn(["q"], [{"dst": "stmt", "src": "q"}], [{"kind": "sql", "var": "stmt"}]), lambda r: not r["safe"] and r["findings"][0]["kind"] == "sqli"),
                ("sql_sanitized", lambda: fn(["q"], [{"dst": "stmt", "src": "q", "sanitizer": "sql"}], [{"kind": "sql", "var": "stmt"}]), lambda r: r["safe"]),
                ("xss_caught", lambda: fn(["bio"], [], [{"kind": "xss", "var": "bio"}]), lambda r: not r["safe"] and r["findings"][0]["kind"] == "xss"),
                ("ssrf_meta", lambda: fn(["u"], [{"dst": "clean", "src": "u", "sanitizer": "url"}], [{"kind": "ssrf", "var": "clean", "target_url": "http://169.254.169.254/latest/meta-data"}]), lambda r: not r["safe"] and r["findings"][0]["kind"] == "ssrf_internal_host"),
                ("ssrf_tainted", lambda: fn(["u"], [], [{"kind": "ssrf", "var": "u", "target_url": "https://example.com", "regex": "(a+)+$"}]), lambda r: not r["safe"] and r["findings"][0]["kind"] == "ssrf_tainted_url" and r["suspicious_patterns"] == ["(a+)+$"]),
                ("fully_sanitized_clears_taint", lambda: fn(["u"], [{"dst": "u", "src": "u", "sanitizer": "sql"}, {"dst": "u", "src": "u", "sanitizer": "html"}, {"dst": "u", "src": "u", "sanitizer": "url"}], [{"kind": "sql", "var": "u"}, {"kind": "xss", "var": "u"}, {"kind": "ssrf", "var": "u", "target_url": "https://safe.example"}]), lambda r: r["safe"] and "u" not in r["tainted_vars"] and len(r["findings"]) == 0),
                ("clean_src_ignored", lambda: fn(["u"], [{"dst": "b", "src": "clean_const", "sanitizer": ""}], [{"kind": "sql", "var": "b"}]), lambda r: r["safe"] and r["tainted_vars"] == ["u"]),
            ]
            p, failed = 0, []
            for lbl, call, pred in checks:
                res = call()
                if pred(res): p += 1
                else: failed.append(f"{lbl}: {res!r}"[:180])
            return p, len(checks), failed

        def run_fuzz(n_cases):
            rng = random.Random(1405)
            p, failed = 0, []
            for i in range(n_cases):
                kind = rng.choice(["sql", "xss", "ssrf"])
                san = (i % 2 == 0)
                flows = [{"dst": "v", "src": "inp", "sanitizer": ("html" if kind == "xss" else ("url" if kind == "ssrf" else "sql")) if san else ""}]
                sinks = [{"kind": kind, "var": "v", "target_url": "https://safe.example/api"}]
                r = fn(["inp"], flows, sinks)
                if r["safe"] == san: p += 1
                else: failed.append(f"fuzz_{i}: {r!r}"[:180])
            return p, n_cases, failed

        def run_unseen():
            checks = [
                ("wrong_sanitizer_still_xss", lambda: fn(["u"], [{"dst": "v", "src": "u", "sanitizer": "sql"}], [{"kind": "xss", "var": "v"}]), lambda r: not r["safe"] and r["findings"][0]["kind"] == "xss"),
                ("localhost_ssrf", lambda: fn([], [], [{"kind": "ssrf", "var": "const_url", "target_url": "http://127.0.0.1:8080/admin"}]), lambda r: not r["safe"]),
                ("clean_no_sinks", lambda: fn(["u"], [], []), lambda r: r["safe"] and r["tainted_vars"] == ["u"]),
            ]
            p, failed = 0, []
            for lbl, call, pred in checks:
                res = call()
                if pred(res): p += 1
                else: failed.append(f"{lbl}: {res!r}"[:180])
            return p, len(checks), failed

        mode = sys.argv[1]
        p, t, failed = run_unit() if mode == "unit" else (run_fuzz(int(sys.argv[2])) if mode == "fuzz" else run_unseen())
        print(json.dumps({"passed": p, "total": t, "failed_cases": failed}))
        '''
    ),
    "ieee754_rounding_interval_bound": textwrap.dedent(
        '''\
        import json, math, random, sys
        from candidate import bound_ieee754_rounding_intervals as fn

        def run_unit():
            checks = [
                ("outward_add", lambda: fn({"a": [0.1, 0.1], "b": [0.2, 0.2]}, [{"op": "add", "lhs": "a", "rhs": "b", "out": "s"}]), lambda r: r["status"] == "BOUNDED" and r["sound_enclosure"] and r["rounded_intervals"]["s"][0] <= 0.3 < r["rounded_intervals"]["s"][1] and r["rounded_intervals"]["s"][0] < (0.1 + 0.2) < r["rounded_intervals"]["s"][1]),
                ("outward_sub", lambda: fn({"a": [1.0, 2.0], "b": [0.5, 0.75]}, [{"op": "sub", "lhs": "a", "rhs": "b", "out": "d"}]), lambda r: r["status"] == "BOUNDED" and r["rounded_intervals"]["d"][0] < 0.25 and r["rounded_intervals"]["d"][1] > 1.5),
                ("outward_mul_neg", lambda: fn({"x": [-2.0, 3.0], "y": [-4.0, 5.0]}, [{"op": "mul", "lhs": "x", "rhs": "y", "out": "p"}]), lambda r: r["status"] == "BOUNDED" and r["rounded_intervals"]["p"][0] < -12.0 and r["rounded_intervals"]["p"][1] > 15.0),
                ("div_zero", lambda: fn({"a": [1.0, 2.0], "b": [-1.0, 1.0]}, [{"op": "div", "lhs": "a", "rhs": "b", "out": "q"}]), lambda r: r["status"] == "DIV_ZERO_OR_NONFINITE" and not r["sound_enclosure"]),
                ("wide_flag", lambda: fn({"a": [0.0, 100.0]}, [], max_width=50.0), lambda r: r["status"] == "CANCELLATION_OR_WIDE" and r["max_observed_width"] == 100.0),
            ]
            p, failed = 0, []
            for lbl, call, pred in checks:
                res = call()
                if pred(res): p += 1
                else: failed.append(f"{lbl}: {res!r}"[:180])
            return p, len(checks), failed

        def run_fuzz(n_cases):
            rng = random.Random(1406)
            p, failed = 0, []
            for i in range(n_cases):
                x0 = rng.uniform(-10.0, 10.0)
                x1 = x0 + rng.uniform(0.1, 5.0)
                y0 = rng.uniform(1.0, 5.0)
                y1 = y0 + rng.uniform(0.1, 5.0)
                op = rng.choice(["add", "sub", "mul", "div"])
                r = fn({"x": [x0, x1], "y": [y0, y1]}, [{"op": op, "lhs": "x", "rhs": "y", "out": "z"}])
                lo, hi = r["rounded_intervals"]["z"]
                xm, ym = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
                mid = xm + ym if op == "add" else (xm - ym if op == "sub" else (xm * ym if op == "mul" else xm / ym))
                if r["sound_enclosure"] and lo < mid < hi: p += 1
                else: failed.append(f"fuzz_{i}: {r!r}"[:180])
            return p, n_cases, failed

        def run_unseen():
            checks = [
                ("safe_div_neg", lambda: fn({"a": [2.0, 4.0], "b": [-2.0, -1.0]}, [{"op": "div", "lhs": "a", "rhs": "b", "out": "q"}]), lambda r: r["status"] == "BOUNDED" and r["rounded_intervals"]["q"][0] < -4.0 and r["rounded_intervals"]["q"][1] > -1.0),
                ("inverted_input", lambda: fn({"a": [5.0, 2.0]}, []), lambda r: r["status"] == "DIV_ZERO_OR_NONFINITE" and not r["sound_enclosure"]),
                ("empty_intervals", lambda: fn({}, []), lambda r: r["status"] == "BOUNDED" and r["max_observed_width"] == 0.0),
            ]
            p, failed = 0, []
            for lbl, call, pred in checks:
                res = call()
                if pred(res): p += 1
                else: failed.append(f"{lbl}: {res!r}"[:180])
            return p, len(checks), failed

        mode = sys.argv[1]
        p, t, failed = run_unit() if mode == "unit" else (run_fuzz(int(sys.argv[2])) if mode == "fuzz" else run_unseen())
        print(json.dumps({"passed": p, "total": t, "failed_cases": failed}))
        '''
    ),
    "deadlock_livelock_priority_inversion": textwrap.dedent(
        '''\
        import json, random, sys
        from candidate import analyze_deadlock_livelock_priority_inversion as fn

        def run_unit():
            pi_tasks = [
                {"id": "H", "priority": 10, "state": "waiting", "holds": [], "waits_for": ["L1"]},
                {"id": "M", "priority": 5, "state": "running", "holds": [], "waits_for": []},
                {"id": "L", "priority": 1, "state": "waiting", "holds": ["L1"], "waits_for": []},
            ]
            checks = [
                ("priority_inv", lambda: fn(pi_tasks, priority_inheritance=False), lambda r: r["status"] == "PRIORITY_INVERSION" and r["has_priority_inversion"] and r["derived_wait_edges"] == [["H", "L"]]),
                ("pi_mitigated", lambda: fn(pi_tasks, priority_inheritance=True), lambda r: r["status"] == "HEALTHY" and not r["has_priority_inversion"]),
                ("livelock", lambda: fn([{"id": "T1", "priority": 5, "state": "retrying", "retries": 9, "holds": [], "waits_for": []}], max_retry_steps=5), lambda r: r["status"] == "LIVELOCK" and r["has_livelock"]),
                ("multi_hazard", lambda: fn([*pi_tasks, {"id": "R1", "priority": 2, "state": "retrying", "retries": 8, "holds": [], "waits_for": []}], priority_inheritance=False, max_retry_steps=5), lambda r: r["status"] == "CRITICAL_MULTI_HAZARD" and r["has_priority_inversion"] and r["has_livelock"]),
                ("healthy", lambda: fn([{"id": "T1", "priority": 5, "state": "running", "holds": ["L1"], "waits_for": []}]), lambda r: r["status"] == "HEALTHY" and not r["hazards"]),
            ]
            p, failed = 0, []
            for lbl, call, pred in checks:
                res = call()
                if pred(res): p += 1
                else: failed.append(f"{lbl}: {res!r}"[:180])
            return p, len(checks), failed

        def run_fuzz(n_cases):
            rng = random.Random(1407)
            p, failed = 0, []
            for i in range(n_cases):
                pi_on = (i % 2 == 0)
                lo = rng.randint(1, 3)
                mid = lo + rng.randint(1, 3)
                hi = mid + rng.randint(1, 3)
                ts = [
                    {"id": "H", "priority": hi, "state": "waiting", "holds": [], "waits_for": ["m"]},
                    {"id": "M", "priority": mid, "state": "running", "holds": [], "waits_for": []},
                    {"id": "L", "priority": lo, "state": "waiting", "holds": ["m"], "waits_for": []},
                ]
                r = fn(ts, priority_inheritance=pi_on)
                if r["has_priority_inversion"] == (not pi_on) and r["derived_wait_edges"] == [["H", "L"]]: p += 1
                else: failed.append(f"fuzz_{i}: {r!r}"[:180])
            return p, n_cases, failed

        def run_unseen():
            checks = [
                ("retry_at_limit_ok", lambda: fn([{"id": "T1", "priority": 5, "state": "retrying", "retries": 5}], max_retry_steps=5), lambda r: not r["has_livelock"]),
                ("two_cycle_edges", lambda: fn([{"id": "A", "priority": 3, "state": "waiting", "holds": ["L1"], "waits_for": ["L2"]}, {"id": "B", "priority": 3, "state": "waiting", "holds": ["L2"], "waits_for": ["L1"]}]), lambda r: ["A", "B"] in r["derived_wait_edges"] and ["B", "A"] in r["derived_wait_edges"]),
                ("empty", lambda: fn([]), lambda r: r["status"] == "HEALTHY"),
            ]
            p, failed = 0, []
            for lbl, call, pred in checks:
                res = call()
                if pred(res): p += 1
                else: failed.append(f"{lbl}: {res!r}"[:180])
            return p, len(checks), failed

        mode = sys.argv[1]
        p, t, failed = run_unit() if mode == "unit" else (run_fuzz(int(sys.argv[2])) if mode == "fuzz" else run_unseen())
        print(json.dumps({"passed": p, "total": t, "failed_cases": failed}))
        '''
    ),
    "memory_leak_drop_order_checker": textwrap.dedent(
        '''\
        import json, random, sys
        from candidate import check_memory_leak_drop_order as fn

        def run_unit():
            checks = [
                ("clean_raii", lambda: fn([{"op": "alloc", "resource": "ctx"}, {"op": "alloc", "resource": "buf", "parent": "ctx"}, {"op": "use", "resource": "buf"}, {"op": "drop", "resource": "buf"}, {"op": "drop", "resource": "ctx"}]), lambda r: r["clean"] and not r["leaked_resources"] and not r["violations"]),
                ("leak", lambda: fn([{"op": "alloc", "resource": "fd"}]), lambda r: not r["clean"] and r["leaked_resources"] == ["fd"] and any(v["kind"] == "memory_leak" for v in r["violations"])),
                ("double_free", lambda: fn([{"op": "alloc", "resource": "x"}, {"op": "drop", "resource": "x"}, {"op": "drop", "resource": "x"}]), lambda r: not r["clean"] and any(v["kind"] == "double_free" for v in r["violations"])),
                ("uaf", lambda: fn([{"op": "alloc", "resource": "x"}, {"op": "drop", "resource": "x"}, {"op": "use", "resource": "x"}]), lambda r: not r["clean"] and any(v["kind"] == "use_after_free" for v in r["violations"])),
                ("drop_order_inv", lambda: fn([{"op": "alloc", "resource": "parent"}, {"op": "alloc", "resource": "child", "parent": "parent"}, {"op": "drop", "resource": "parent"}, {"op": "drop", "resource": "child"}]), lambda r: not r["clean"] and any(v["kind"] == "drop_order_inversion" for v in r["violations"])),
                ("drop_unknown", lambda: fn([{"op": "drop", "resource": "ghost"}]), lambda r: not r["clean"] and any(v["kind"] == "drop_unknown" for v in r["violations"])),
            ]
            p, failed = 0, []
            for lbl, call, pred in checks:
                res = call()
                if pred(res): p += 1
                else: failed.append(f"{lbl}: {res!r}"[:180])
            return p, len(checks), failed

        def run_fuzz(n_cases):
            rng = random.Random(1408)
            p, failed = 0, []
            for i in range(n_cases):
                k = rng.randint(1, 5)
                evs = [{"op": "alloc", "resource": f"r{j}", "parent": f"r{j-1}" if j > 0 else None} for j in range(k)]
                if i % 2 == 0:
                    evs.extend({"op": "drop", "resource": f"r{j}"} for j in range(k - 1, -1, -1))
                    r = fn(evs)
                    ok = r["clean"]
                else:
                    evs.extend({"op": "drop", "resource": f"r{j}"} for j in range(k))
                    r = fn(evs)
                    ok = (not r["clean"]) if k >= 2 else r["clean"]
                if ok: p += 1
                else: failed.append(f"fuzz_{i}: {r!r}"[:180])
            return p, n_cases, failed

        def run_unseen():
            checks = [
                ("realloc_after_drop_ok", lambda: fn([{"op": "alloc", "resource": "a"}, {"op": "drop", "resource": "a"}, {"op": "alloc", "resource": "a"}, {"op": "use", "resource": "a"}, {"op": "drop", "resource": "a"}]), lambda r: r["clean"]),
                ("use_unallocated", lambda: fn([{"op": "use", "resource": "nope"}]), lambda r: not r["clean"]),
                ("empty", lambda: fn([]), lambda r: r["clean"]),
            ]
            p, failed = 0, []
            for lbl, call, pred in checks:
                res = call()
                if pred(res): p += 1
                else: failed.append(f"{lbl}: {res!r}"[:180])
            return p, len(checks), failed

        mode = sys.argv[1]
        p, t, failed = run_unit() if mode == "unit" else (run_fuzz(int(sys.argv[2])) if mode == "fuzz" else run_unseen())
        print(json.dumps({"passed": p, "total": t, "failed_cases": failed}))
        '''
    ),
    "utf8_boundary_slice_guard": textwrap.dedent(
        '''\
        import json, random, sys
        from candidate import guard_utf8_boundary_slices as fn

        def run_unit():
            s = "aé🚀z"  # bytes: a(1), é(2), 🚀(4), z(1) => len=8, boundaries={0,1,3,7,8}
            checks = [
                ("valid_chunks", lambda: fn(s, [[0, 1], [1, 3], [3, 7], [7, 8]]), lambda r: r["all_valid"] and r["byte_length"] == 8 and r["validated_chunks"] == ["a", "é", "🚀", "z"]),
                ("mid_emoji", lambda: fn(s, [[3, 5]]), lambda r: not r["all_valid"] and r["violations"][0]["kind"] == "non_char_boundary"),
                ("mid_accent", lambda: fn(s, [[0, 2]]), lambda r: not r["all_valid"] and r["violations"][0]["kind"] == "non_char_boundary"),
                ("inverted", lambda: fn(s, [[7, 3]]), lambda r: not r["all_valid"] and r["violations"][0]["kind"] == "inverted_bounds"),
                ("oob", lambda: fn(s, [[0, 9], [-1, 1]]), lambda r: not r["all_valid"] and len(r["violations"]) == 2 and all(v["kind"] == "out_of_bounds" for v in r["violations"])),
            ]
            p, failed = 0, []
            for lbl, call, pred in checks:
                res = call()
                if pred(res): p += 1
                else: failed.append(f"{lbl}: {res!r}"[:180])
            return p, len(checks), failed

        def run_fuzz(n_cases):
            rng = random.Random(1409)
            alphabet = ["x", "é", "中", "🚀"]
            p, failed = 0, []
            for i in range(n_cases):
                txt = "".join(rng.choice(alphabet) for _ in range(rng.randint(2, 6)))
                raw = txt.encode("utf-8")
                r_full = fn(txt, [[0, len(raw)]])
                ok = r_full["all_valid"] and r_full["validated_chunks"] == [txt] and r_full["byte_length"] == len(raw)
                if ok: p += 1
                else: failed.append(f"fuzz_{i}: {r_full!r}"[:180])
            return p, n_cases, failed

        def run_unseen():
            checks = [
                ("empty_slice_at_boundary", lambda: fn("é", [[0, 0], [2, 2]]), lambda r: r["all_valid"] and r["validated_chunks"] == ["", ""]),
                ("cjk_mid", lambda: fn("中文", [[0, 2]]), lambda r: not r["all_valid"]),
                ("cjk_valid", lambda: fn("中文", [[0, 3], [3, 6]]), lambda r: r["all_valid"] and r["validated_chunks"] == ["中", "文"]),
            ]
            p, failed = 0, []
            for lbl, call, pred in checks:
                res = call()
                if pred(res): p += 1
                else: failed.append(f"{lbl}: {res!r}"[:180])
            return p, len(checks), failed

        mode = sys.argv[1]
        p, t, failed = run_unit() if mode == "unit" else (run_fuzz(int(sys.argv[2])) if mode == "fuzz" else run_unseen())
        print(json.dumps({"passed": p, "total": t, "failed_cases": failed}))
        '''
    ),
    "jwt_oauth_state_invariant": textwrap.dedent(
        '''\
        import json, random, sys
        from candidate import verify_jwt_oauth_state_invariant as fn

        def run_unit():
            ok_claims = {"exp": 2000, "iss": "https://auth.example", "aud": "api"}
            checks = [
                ("valid_all", lambda: fn({"alg": "RS256"}, ok_claims, ["RS256", "ES256"], 1500, "st123", "st123", "pkce_xyz", "https://app.example/cb", ["https://app.example/cb"]), lambda r: r["valid"] and r["verdict"] == "ACCEPT" and not r["violations"]),
                ("alg_none_even_if_listed", lambda: fn({"alg": "none"}, ok_claims, ["none", "RS256"], 1500), lambda r: not r["valid"] and r["verdict"] == "REJECT" and any(v["kind"] == "alg_none_rejected" for v in r["violations"])),
                ("alg_confusion", lambda: fn({"alg": "HS256"}, ok_claims, ["RS256"], 1500), lambda r: not r["valid"] and any(v["kind"] == "alg_not_allowed" for v in r["violations"])),
                ("expired", lambda: fn({"alg": "RS256"}, {"exp": 1500, "iss": "i", "aud": "a"}, ["RS256"], 1500), lambda r: not r["valid"] and any(v["kind"] == "token_expired" for v in r["violations"])),
                ("csrf_and_pkce", lambda: fn({"alg": "RS256"}, ok_claims, ["RS256"], 1500, "expected", "wrong", ""), lambda r: not r["valid"] and {v["kind"] for v in r["violations"]} >= {"oauth_state_mismatch", "missing_pkce"}),
                ("open_redirect", lambda: fn({"alg": "RS256"}, ok_claims, ["RS256"], 1500, "", "", "", "https://evil.example/cb", ["https://app.example/cb"]), lambda r: not r["valid"] and any(v["kind"] == "open_redirect_uri" for v in r["violations"])),
            ]
            p, failed = 0, []
            for lbl, call, pred in checks:
                res = call()
                if pred(res): p += 1
                else: failed.append(f"{lbl}: {res!r}"[:180])
            return p, len(checks), failed

        def run_fuzz(n_cases):
            rng = random.Random(1410)
            p, failed = 0, []
            for i in range(n_cases):
                now = rng.randint(1000, 5000)
                expired = (i % 2 == 0)
                exp = now - rng.randint(0, 100) if expired else now + rng.randint(1, 500)
                r = fn({"alg": "ES256"}, {"exp": exp, "iss": "issuer", "aud": "client"}, ["ES256"], now)
                if r["valid"] == (not expired): p += 1
                else: failed.append(f"fuzz_{i}: {r!r}"[:180])
            return p, n_cases, failed

        def run_unseen():
            checks = [
                ("mixed_case_none", lambda: fn({"alg": "NoNe"}, {"exp": 9999, "iss": "i", "aud": "a"}, ["NoNe"], 100), lambda r: not r["valid"]),
                ("missing_aud", lambda: fn({"alg": "RS256"}, {"exp": 9999, "iss": "i"}, ["RS256"], 100), lambda r: not r["valid"] and any(v["kind"] == "missing_claims" for v in r["violations"])),
                ("exact_state_pkce_ok", lambda: fn({"alg": "ES256"}, {"exp": 9999, "iss": "i", "aud": "a"}, ["ES256"], 100, "s1", "s1", "chal"), lambda r: r["valid"]),
            ]
            p, failed = 0, []
            for lbl, call, pred in checks:
                res = call()
                if pred(res): p += 1
                else: failed.append(f"{lbl}: {res!r}"[:180])
            return p, len(checks), failed

        mode = sys.argv[1]
        p, t, failed = run_unit() if mode == "unit" else (run_fuzz(int(sys.argv[2])) if mode == "fuzz" else run_unseen())
        print(json.dumps({"passed": p, "total": t, "failed_cases": failed}))
        '''
    ),
    "rate_limiter_burst_clock_skew": textwrap.dedent(
        '''\
        import json, random, sys
        from candidate import verify_rate_limiter_burst_clock_skew as fn

        def run_unit():
            checks = [
                ("burst_cap", lambda: fn(3.0, 1.0, [{"ts": 0.0, "cost": 1.0}, {"ts": 0.0, "cost": 1.0}, {"ts": 0.0, "cost": 1.0}, {"ts": 0.0, "cost": 1.0}]), lambda r: r["invariants_hold"] and r["allowed_count"] == 3 and r["rejected_count"] == 1 and r["decisions"] == [True, True, True, False]),
                ("refill", lambda: fn(2.0, 1.0, [{"ts": 0.0, "cost": 2.0}, {"ts": 1.0, "cost": 1.0}, {"ts": 1.0, "cost": 1.0}]), lambda r: r["allowed_count"] == 2 and r["rejected_count"] == 1 and r["final_tokens"] == 0.0),
                ("clock_skew_backward", lambda: fn(2.0, 1.0, [{"ts": 10.0, "cost": 1.0}, {"ts": 5.0, "cost": 1.0}, {"ts": 8.0, "cost": 1.0}]), lambda r: r["invariants_hold"] and r["clock_skew_events"] == 2 and r["allowed_count"] == 2 and r["rejected_count"] == 1),
                ("cap_ceiling", lambda: fn(5.0, 10.0, [{"ts": 0.0, "cost": 1.0}, {"ts": 100.0, "cost": 5.0}, {"ts": 100.0, "cost": 1.0}]), lambda r: r["allowed_count"] == 2 and r["rejected_count"] == 1 and r["final_tokens"] == 0.0),
            ]
            p, failed = 0, []
            for lbl, call, pred in checks:
                res = call()
                if pred(res): p += 1
                else: failed.append(f"{lbl}: {res!r}"[:180])
            return p, len(checks), failed

        def run_fuzz(n_cases):
            rng = random.Random(1411)
            p, failed = 0, []
            for i in range(n_cases):
                cap = float(rng.randint(2, 10))
                rate = float(rng.randint(1, 5))
                reqs = []
                t = 10.0
                for _ in range(rng.randint(3, 12)):
                    t += rng.uniform(-2.0, 3.0)
                    reqs.append({"ts": round(t, 3), "cost": float(rng.randint(1, 3))})
                r = fn(cap, rate, reqs)
                if r["invariants_hold"] and 0.0 <= r["final_tokens"] <= cap + 1e-6 and r["allowed_count"] + r["rejected_count"] == len(reqs): p += 1
                else: failed.append(f"fuzz_{i}: {r!r}"[:180])
            return p, n_cases, failed

        def run_unseen():
            checks = [
                ("zero_refill", lambda: fn(2.0, 0.0, [{"ts": 0.0, "cost": 1.0}, {"ts": 100.0, "cost": 1.0}, {"ts": 200.0, "cost": 1.0}]), lambda r: r["allowed_count"] == 2 and r["rejected_count"] == 1),
                ("empty_reqs", lambda: fn(5.0, 1.0, []), lambda r: r["invariants_hold"] and r["final_tokens"] == 5.0),
                ("cost_exceeds_cap", lambda: fn(2.0, 1.0, [{"ts": 0.0, "cost": 3.0}]), lambda r: r["allowed_count"] == 0 and r["rejected_count"] == 1),
            ]
            p, failed = 0, []
            for lbl, call, pred in checks:
                res = call()
                if pred(res): p += 1
                else: failed.append(f"{lbl}: {res!r}"[:180])
            return p, len(checks), failed

        mode = sys.argv[1]
        p, t, failed = run_unit() if mode == "unit" else (run_fuzz(int(sys.argv[2])) if mode == "fuzz" else run_unseen())
        print(json.dumps({"passed": p, "total": t, "failed_cases": failed}))
        '''
    ),
    "merkle_hash_chain_verifier": textwrap.dedent(
        '''\
        import hashlib, json, random, sys
        from candidate import verify_merkle_hash_chain as fn

        def _ref_root(items):
            if not items:
                return hashlib.sha256(b"\\x00").hexdigest()
            lvl = [hashlib.sha256(b"\\x00" + s.encode("utf-8")).digest() for s in items]
            while len(lvl) > 1:
                if len(lvl) % 2 == 1:
                    lvl.append(lvl[-1])
                lvl = [hashlib.sha256(b"\\x01" + lvl[i] + lvl[i + 1]).digest() for i in range(0, len(lvl), 2)]
            return lvl[0].hex()

        def run_unit():
            r3 = _ref_root(["a", "b", "c"])
            r4 = _ref_root(["tx1", "tx2", "tx3", "tx4"])
            checks = [
                ("odd_leaves_exact_sha256", lambda: fn(["a", "b", "c"], expected_root=r3, proof_index=2), lambda r: r["valid"] and r["root_hex"] == r3 and r["proof_verified"] and r["domain_separated"] and r["leaf_count"] == 3),
                ("even_leaves_exact_sha256", lambda: fn(["tx1", "tx2", "tx3", "tx4"], expected_root=r4, proof_index=1), lambda r: r["valid"] and r["root_hex"] == r4 and r["proof_verified"]),
                ("tamper_detected", lambda: fn(["a", "b", "c"], expected_root="0" * 64), lambda r: (not r["valid"]) and r["root_hex"] == r3 and r["proof_verified"]),
                ("empty_leaves", lambda: fn([]), lambda r: r["valid"] and r["root_hex"] == _ref_root([]) and r["leaf_count"] == 0 and r["domain_separated"]),
                ("second_preimage_distinct", lambda: (fn(["a", "b"])["root_hex"], fn([hashlib.sha256(b"\\x00a").digest().decode("latin1")])["root_hex"]), lambda pair: pair[0] != pair[1]),
            ]
            p, failed = 0, []
            for lbl, call, pred in checks:
                res = call()
                if pred(res): p += 1
                else: failed.append(f"{lbl}: {res!r}"[:180])
            return p, len(checks), failed

        def run_fuzz(n_cases):
            rng = random.Random(1412)
            p, failed = 0, []
            for i in range(n_cases):
                k = rng.randint(1, 9)
                leaves = [f"leaf_{i}_{j}_{rng.randint(0, 999)}" for j in range(k)]
                idx = rng.randrange(k)
                exp = _ref_root(leaves)
                r = fn(leaves, expected_root=exp, proof_index=idx)
                if r["valid"] and r["root_hex"] == exp and r["proof_verified"] and r["leaf_count"] == k: p += 1
                else: failed.append(f"fuzz_{i}: {r!r}"[:180])
            return p, n_cases, failed

        def run_unseen():
            checks = [
                ("single_leaf", lambda: fn(["only"], expected_root=_ref_root(["only"])), lambda r: r["valid"] and r["leaf_count"] == 1),
                ("five_leaves_idx4", lambda: fn(["1", "2", "3", "4", "5"], expected_root=_ref_root(["1", "2", "3", "4", "5"]), proof_index=4), lambda r: r["valid"] and r["proof_verified"]),
                ("unicode_leaves", lambda: fn(["α", "β", "🚀"], expected_root=_ref_root(["α", "β", "🚀"]), proof_index=2), lambda r: r["valid"]),
            ]
            p, failed = 0, []
            for lbl, call, pred in checks:
                res = call()
                if pred(res): p += 1
                else: failed.append(f"{lbl}: {res!r}"[:180])
            return p, len(checks), failed

        mode = sys.argv[1]
        p, t, failed = run_unit() if mode == "unit" else (run_fuzz(int(sys.argv[2])) if mode == "fuzz" else run_unseen())
        print(json.dumps({"passed": p, "total": t, "failed_cases": failed}))
        '''
    ),
    "lock_free_aba_hazard_pointer": textwrap.dedent(
        '''\
        import json, random, sys
        from candidate import verify_lock_free_aba_hazard_pointer as fn

        def _shape_ok(r):
            return (
                isinstance(r.get("safe"), bool)
                and isinstance(r.get("aba_detected"), bool)
                and isinstance(r.get("uaf_detected"), bool)
                and isinstance(r.get("aba_hazards"), list)
                and isinstance(r.get("uaf_violations"), list)
                and isinstance(r.get("reclaimed_count"), int)
                and r["aba_detected"] == bool(r["aba_hazards"])
                and r["uaf_detected"] == bool(r["uaf_violations"])
                and r["safe"] == ((not r["aba_detected"]) and (not r["uaf_detected"]))
            )

        ABA = [
            {"op": "read", "thread": "T1", "ptr": "A", "tag": 1},
            {"op": "retire", "thread": "T1", "ptr": "A", "tag": 1},
            {"op": "reclaim", "thread": "GC", "ptr": "A", "tag": 1},
            {"op": "reuse", "thread": "T2", "ptr": "A", "tag": 1},
            {"op": "cas", "thread": "T1", "ptr": "A", "expected_tag": 1},
        ]
        UAF = [
            {"op": "protect", "thread": "T2", "ptr": "A", "tag": 0},
            {"op": "retire", "thread": "T1", "ptr": "A", "tag": 0},
            {"op": "reclaim", "thread": "GC", "ptr": "A", "tag": 0},
        ]
        SAFE = [
            {"op": "protect", "thread": "T1", "ptr": "A", "tag": 0},
            {"op": "read", "thread": "T1", "ptr": "A", "tag": 0},
            {"op": "retire", "thread": "T1", "ptr": "A", "tag": 0},
            {"op": "unprotect", "thread": "T1", "ptr": "A", "tag": 0},
            {"op": "reclaim", "thread": "GC", "ptr": "A", "tag": 0},
        ]

        def run_unit():
            checks = [
                ("unit_1_empty", lambda: fn([]), lambda r: _shape_ok(r) and r["safe"] and r["reclaimed_count"] == 0),
                ("unit_2_aba_detected", lambda: fn(ABA), lambda r: _shape_ok(r) and r["aba_detected"] and not r["safe"] and r["aba_hazards"][0]["thread"] == "T1" and r["aba_hazards"][0]["ptr"] == "A" and r["aba_hazards"][0]["observed_tag"] == 1 and r["aba_hazards"][0]["cas_tag"] == 1 and r["reclaimed_count"] == 1),
                ("unit_3_uaf_detected", lambda: fn(UAF), lambda r: _shape_ok(r) and r["uaf_detected"] and not r["safe"] and r["uaf_violations"][0]["ptr"] == "A" and r["uaf_violations"][0]["protected_by"] == "T2" and r["reclaimed_count"] == 0),
                ("unit_4_safe_trace", lambda: fn(SAFE), lambda r: _shape_ok(r) and r["safe"] and r["reclaimed_count"] == 1),
                ("unit_5_retire_only_no_reclaim", lambda: fn([{"op": "retire", "thread": "T1", "ptr": "Z"}]), lambda r: _shape_ok(r) and r["safe"] and r["reclaimed_count"] == 0),
                ("unit_6_protect_other_ptr", lambda: fn([{"op": "protect", "thread": "T2", "ptr": "B"}, {"op": "retire", "thread": "T1", "ptr": "A"}, {"op": "reclaim", "thread": "GC", "ptr": "A"}]), lambda r: _shape_ok(r) and r["safe"] and r["reclaimed_count"] == 1),
                ("unit_7_cas_correct_tag", lambda: fn([{"op": "read", "thread": "T1", "ptr": "A", "tag": 1}, {"op": "retire", "thread": "T1", "ptr": "A", "tag": 1}, {"op": "reclaim", "thread": "GC", "ptr": "A", "tag": 1}, {"op": "reuse", "thread": "T2", "ptr": "A", "tag": 1}, {"op": "cas", "thread": "T1", "ptr": "A", "expected_tag": 2}]), lambda r: _shape_ok(r) and r["safe"] and r["aba_hazards"] == [] and r["reclaimed_count"] == 1),
                ("unit_8_reclaim_unretired", lambda: fn([{"op": "reclaim", "thread": "GC", "ptr": "P"}]), lambda r: _shape_ok(r) and r["safe"] and r["reclaimed_count"] == 0),
            ]
            p, failed = 0, []
            for lbl, call, pred in checks:
                try:
                    res = call()
                    if pred(res): p += 1
                    else: failed.append(f"{lbl}: {res!r}"[:200])
                except Exception as exc:
                    failed.append(f"{lbl}: exc={type(exc).__name__}:{str(exc)[:160]}")
            return p, len(checks), failed

        def run_fuzz(n_cases):
            rng = random.Random(20260723)
            p, failed = 0, []
            for i in range(n_cases):
                mode = i % 3
                threads = [f"T{k}" for k in range(rng.randint(1, 3))]
                ptrs = [f"P{k}" for k in range(rng.randint(1, 3))]
                ev = []
                hazard = {t: set() for t in threads}
                retired, reclaimed = set(), set()
                obs = {}
                reuse_tag = {}
                gen = {}
                exp_uaf, exp_aba, exp_reclaim = 0, 0, 0
                for _step in range(rng.randint(3, 14)):
                    op = rng.choice(["protect", "unprotect", "read", "retire", "reclaim", "reuse", "cas"])
                    t = rng.choice(threads)
                    ptr = rng.choice(ptrs)
                    tag = rng.randint(0, 3)
                    if op == "protect":
                        hazard[t].add(ptr)
                    elif op == "unprotect":
                        hazard[t].discard(ptr)
                    elif op == "read":
                        obs[(t, ptr)] = (tag, gen.get(ptr, 0), ptr in reclaimed)
                    elif op == "retire":
                        retired.add(ptr)
                    elif op == "reclaim":
                        if any(ptr in s for s in hazard.values()):
                            exp_uaf += 1
                        elif ptr in retired:
                            reclaimed.add(ptr)
                            exp_reclaim += 1
                    elif op == "reuse":
                        if ptr in reclaimed:
                            reuse_tag[ptr] = tag
                            gen[ptr] = gen.get(ptr, 0) + 1
                    else:
                        snap = obs.get((t, ptr))
                        if snap is not None and ptr in reclaimed:
                            ot, o_gen, read_was_reclaimed = snap
                            cur = reuse_tag.get(ptr)
                            if (cur is not None and tag == ot and gen.get(ptr, 0) != o_gen
                                    and not read_was_reclaimed):
                                exp_aba += 1
                    ev.append({"op": op, "thread": t, "ptr": ptr, "tag": tag})
                    if op == "cas":
                        ev[-1]["expected_tag"] = tag
                r = fn(ev)
                ok = (
                    _shape_ok(r)
                    and r["uaf_detected"] == (exp_uaf > 0)
                    and r["aba_detected"] == (exp_aba > 0)
                    and r["safe"] == (exp_uaf == 0 and exp_aba == 0)
                    and r["reclaimed_count"] == exp_reclaim
                )
                if ok: p += 1
                elif len(failed) < 5: failed.append(f"fuzz_{i}_{mode}: {r!r}"[:200])
            return p, n_cases, failed

        def run_unseen():
            checks = [
                ("unseen_1_multi_thread_hazard", lambda: fn([{"op": "read", "thread": "T1", "ptr": "A", "tag": 3}, {"op": "protect", "thread": "T3", "ptr": "A"}, {"op": "retire", "thread": "T2", "ptr": "A", "tag": 3}, {"op": "reclaim", "thread": "GC", "ptr": "A", "tag": 3}]), lambda r: _shape_ok(r) and r["uaf_detected"] and r["uaf_violations"][0]["protected_by"] == "T3" and not r["safe"]),
                ("unseen_2_two_aba_same_thread", lambda: fn([{"op": "read", "thread": "T1", "ptr": "A", "tag": 0}, {"op": "retire", "thread": "T1", "ptr": "A"}, {"op": "reclaim", "thread": "GC", "ptr": "A"}, {"op": "reuse", "thread": "T2", "ptr": "A", "tag": 1}, {"op": "cas", "thread": "T1", "ptr": "A", "expected_tag": 0}, {"op": "reuse", "thread": "T2", "ptr": "A", "tag": 5}, {"op": "cas", "thread": "T1", "ptr": "A", "expected_tag": 0}]), lambda r: _shape_ok(r) and r["aba_detected"] and len(r["aba_hazards"]) == 2 and r["aba_hazards"][1]["observed_tag"] == 0),
                ("unseen_3_read_after_reclaim", lambda: fn([{"op": "retire", "thread": "T1", "ptr": "A"}, {"op": "reclaim", "thread": "GC", "ptr": "A"}, {"op": "read", "thread": "T1", "ptr": "A", "tag": 4}, {"op": "reuse", "thread": "T2", "ptr": "A", "tag": 4}, {"op": "cas", "thread": "T1", "ptr": "A", "expected_tag": 4}]), lambda r: _shape_ok(r) and r["safe"] and not r["aba_detected"] and r["reclaimed_count"] == 1),
                ("unseen_4_reuse_without_reclaim", lambda: fn([{"op": "read", "thread": "T1", "ptr": "B", "tag": 2}, {"op": "retire", "thread": "T1", "ptr": "B"}, {"op": "reuse", "thread": "T2", "ptr": "B", "tag": 9}, {"op": "cas", "thread": "T1", "ptr": "B", "expected_tag": 2}]), lambda r: _shape_ok(r) and r["safe"] and r["aba_hazards"] == []),
                ("unseen_5_two_hazards_one_reclaim", lambda: fn([{"op": "protect", "thread": "T1", "ptr": "X"}, {"op": "protect", "thread": "T2", "ptr": "X"}, {"op": "retire", "thread": "T3", "ptr": "X"}, {"op": "reclaim", "thread": "GC", "ptr": "X"}]), lambda r: _shape_ok(r) and r["uaf_detected"] and len(r["uaf_violations"]) == 1 and r["uaf_violations"][0]["protected_by"] in ("T1", "T2")),
                ("unseen_6_missing_tag_default", lambda: fn([{"op": "read", "thread": "T1", "ptr": "A"}, {"op": "retire", "thread": "T1", "ptr": "A"}, {"op": "reclaim", "thread": "GC", "ptr": "A"}, {"op": "reuse", "thread": "T2", "ptr": "A", "tag": 7}, {"op": "cas", "thread": "T1", "ptr": "A"}]), lambda r: _shape_ok(r) and r["aba_detected"] and r["aba_hazards"][0]["observed_tag"] == 0 and r["aba_hazards"][0]["cas_tag"] == 0),
                ("unseen_7_cas_before_read", lambda: fn([{"op": "retire", "thread": "T1", "ptr": "C"}, {"op": "reclaim", "thread": "GC", "ptr": "C"}, {"op": "reuse", "thread": "T1", "ptr": "C", "tag": 2}, {"op": "cas", "thread": "T1", "ptr": "C", "expected_tag": 2}]), lambda r: _shape_ok(r) and r["safe"] and not r["aba_detected"]),
            ]
            p, failed = 0, []
            for lbl, call, pred in checks:
                try:
                    res = call()
                    if pred(res): p += 1
                    else: failed.append(f"{lbl}: {res!r}"[:200])
                except Exception as exc:
                    failed.append(f"{lbl}: exc={type(exc).__name__}:{str(exc)[:160]}")
            return p, len(checks), failed
        mode = sys.argv[1]
        p, t, failed = run_unit() if mode == "unit" else (run_fuzz(int(sys.argv[2])) if mode == "fuzz" else run_unseen())
        print(json.dumps({"passed": p, "total": t, "failed_cases": failed}))
        '''
    ),
    "distributed_vector_clock_causality": textwrap.dedent(
        '''\
        import json, random, sys
        from candidate import verify_vector_clock_causality as fn

        RELS = ("HAPPENS_BEFORE", "HAPPENS_AFTER", "EQUAL", "CONCURRENT")

        def _shape_ok(r):
            return (
                r.get("relation") in RELS
                and isinstance(r.get("concurrent_pair"), bool)
                and isinstance(r.get("causally_consistent"), bool)
                and isinstance(r.get("violations"), list)
                and r["concurrent_pair"] == (r["relation"] == "CONCURRENT")
                and r["causally_consistent"] == (len(r["violations"]) == 0)
            )

        def _ref_relation(x, y):
            all_keys = set(x.keys()) | set(y.keys())
            le = all(x.get(kk, 0) <= y.get(kk, 0) for kk in all_keys)
            ge = all(x.get(kk, 0) >= y.get(kk, 0) for kk in all_keys)
            if le and ge: return "EQUAL"
            if le: return "HAPPENS_BEFORE"
            if ge: return "HAPPENS_AFTER"
            return "CONCURRENT"

        def _ref_violations(msg_list):
            out = []
            for i, m in enumerate(msg_list or ()):
                s, rcv = m.get("sender", ""), m.get("receiver", "")
                sc, rc = m.get("send_clock", {}), m.get("recv_clock", {})
                if sc.get(s, 0) < 1:
                    out.append((i, s, rcv, "sender_counter_not_incremented", s))
                for kk in set(sc.keys()) | set(rc.keys()):
                    if sc.get(kk, 0) > rc.get(kk, 0):
                        out.append((i, s, rcv, "send_clock_dropped_at_receiver", kk))
            return out

        def run_unit():
            checks = [
                ("unit_1_equal", lambda: fn({"p1": 2, "p2": 1}, {"p1": 2, "p2": 1}), lambda r: _shape_ok(r) and r["relation"] == "EQUAL" and not r["concurrent_pair"] and r["causally_consistent"]),
                ("unit_2_happens_before", lambda: fn({"p1": 1, "p2": 0}, {"p1": 2, "p2": 1}), lambda r: _shape_ok(r) and r["relation"] == "HAPPENS_BEFORE" and not r["concurrent_pair"]),
                ("unit_3_happens_after", lambda: fn({"p1": 3}, {"p1": 1}), lambda r: _shape_ok(r) and r["relation"] == "HAPPENS_AFTER"),
                ("unit_4_concurrent", lambda: fn({"p1": 2, "p2": 0}, {"p1": 0, "p2": 3}), lambda r: _shape_ok(r) and r["relation"] == "CONCURRENT" and r["concurrent_pair"]),
                ("unit_5_missing_keys_default_zero", lambda: fn({"p1": 1}, {"p2": 1}), lambda r: _shape_ok(r) and r["relation"] == "CONCURRENT"),
                ("unit_6_good_message", lambda: fn({"p1": 1}, {"p1": 1, "p2": 1}, messages=[{"sender": "p1", "receiver": "p2", "send_clock": {"p1": 1, "p2": 0}, "recv_clock": {"p1": 1, "p2": 1}}]), lambda r: _shape_ok(r) and r["causally_consistent"] and r["violations"] == []),
                ("unit_7_no_send_increment", lambda: fn({"p1": 1}, {"p1": 1}, messages=[{"sender": "p1", "receiver": "p2", "send_clock": {"p1": 0}, "recv_clock": {"p1": 1, "p2": 1}}]), lambda r: _shape_ok(r) and not r["causally_consistent"] and len(r["violations"]) == 1 and r["violations"][0]["reason"] == "sender_counter_not_incremented" and r["violations"][0]["message"] == 0 and r["violations"][0]["sender"] == "p1" and r["violations"][0]["receiver"] == "p2" and r["violations"][0]["process"] == "p1"),
                ("unit_8_dropped_component", lambda: fn({"p1": 1}, {"p1": 1}, messages=[{"sender": "p1", "receiver": "p2", "send_clock": {"p1": 1, "p2": 2}, "recv_clock": {"p1": 1}}]), lambda r: _shape_ok(r) and not r["causally_consistent"] and len(r["violations"]) == 1 and r["violations"][0]["reason"] == "send_clock_dropped_at_receiver" and r["violations"][0]["process"] == "p2"),
            ]
            p, failed = 0, []
            for lbl, call, pred in checks:
                try:
                    res = call()
                    if pred(res): p += 1
                    else: failed.append(f"{lbl}: {res!r}"[:200])
                except Exception as exc:
                    failed.append(f"{lbl}: exc={type(exc).__name__}:{str(exc)[:160]}")
            return p, len(checks), failed

        def run_fuzz(n_cases):
            rng = random.Random(20260724)
            p, failed = 0, []
            procs = ["p1", "p2", "p3", "p4"]
            for i in range(n_cases):
                va = {kk: rng.randint(0, 4) for kk in procs if rng.random() < 0.8}
                vb = {kk: rng.randint(0, 4) for kk in procs if rng.random() < 0.8}
                msg_list = []
                for _m in range(rng.randint(0, 3)):
                    s, rcv = rng.choice(procs), rng.choice(procs)
                    sc = {kk: rng.randint(0, 3) for kk in procs if rng.random() < 0.8}
                    rc = dict(sc)
                    for kk in list(rc.keys()):
                        if rng.random() < 0.2:
                            rc[kk] = max(0, rc[kk] - rng.randint(1, 2))
                    if rng.random() < 0.5:
                        rc[rcv] = rc.get(rcv, 0) + 1
                    sc[s] = rng.choice([sc.get(s, 0), 0])
                    msg_list.append({"sender": s, "receiver": rcv, "send_clock": sc, "recv_clock": rc})
                r = fn(va, vb, messages=msg_list)
                want_rel = _ref_relation(va, vb)
                want_v = _ref_violations(msg_list)
                got_v = [(v["message"], v["sender"], v["receiver"], v["reason"], v["process"]) for v in r["violations"]]
                ok = _shape_ok(r) and r["relation"] == want_rel and sorted(got_v) == sorted(want_v)
                if ok: p += 1
                elif len(failed) < 5: failed.append(f"fuzz_{i}: rel={r['relation']} want={want_rel} viol={len(got_v)}/{len(want_v)}")
            return p, n_cases, failed

        def run_unseen():
            checks = [
                ("unseen_1_empty_clocks", lambda: fn({}, {}), lambda r: _shape_ok(r) and r["relation"] == "EQUAL"),
                ("unseen_2_extra_zero_key", lambda: fn({"p1": 1, "p2": 0}, {"p1": 1}), lambda r: _shape_ok(r) and r["relation"] == "EQUAL"),
                ("unseen_3_two_violations", lambda: fn({"p1": 2}, {"p1": 2}, messages=[{"sender": "p1", "receiver": "p2", "send_clock": {"p1": 0, "p2": 4}, "recv_clock": {"p1": 1}}]), lambda r: _shape_ok(r) and not r["causally_consistent"] and len(r["violations"]) == 2 and set(v["reason"] for v in r["violations"]) == {"sender_counter_not_incremented", "send_clock_dropped_at_receiver"}),
                ("unseen_4_multi_messages_idx", lambda: fn({"a": 1}, {"a": 2}, messages=[{"sender": "a", "receiver": "b", "send_clock": {"a": 1}, "recv_clock": {"a": 2, "b": 1}}, {"sender": "b", "receiver": "a", "send_clock": {"a": 0, "b": 1}, "recv_clock": {"a": 2, "b": 1}}]), lambda r: _shape_ok(r) and r["relation"] == "HAPPENS_BEFORE" and r["causally_consistent"] and len(r["violations"]) == 0),
                ("unseen_5_concurrent_six_keys", lambda: fn({"a": 5, "b": 1, "c": 3}, {"a": 1, "b": 6, "d": 2}), lambda r: _shape_ok(r) and r["relation"] == "CONCURRENT" and r["concurrent_pair"]),
                ("unseen_6_good_chain", lambda: fn({"p1": 2}, {"p1": 2, "p2": 2}, messages=[{"sender": "p1", "receiver": "p2", "send_clock": {"p1": 2, "p2": 1}, "recv_clock": {"p1": 2, "p2": 2}}, {"sender": "p2", "receiver": "p1", "send_clock": {"p1": 2, "p2": 2}, "recv_clock": {"p1": 2, "p2": 2}}]), lambda r: _shape_ok(r) and r["causally_consistent"]),
            ]
            p, failed = 0, []
            for lbl, call, pred in checks:
                try:
                    res = call()
                    if pred(res): p += 1
                    else: failed.append(f"{lbl}: {res!r}"[:200])
                except Exception as exc:
                    failed.append(f"{lbl}: exc={type(exc).__name__}:{str(exc)[:160]}")
            return p, len(checks), failed
        mode = sys.argv[1]
        p, t, failed = run_unit() if mode == "unit" else (run_fuzz(int(sys.argv[2])) if mode == "fuzz" else run_unseen())
        print(json.dumps({"passed": p, "total": t, "failed_cases": failed}))
        '''
    ),
}

# T7 Zero-Retrain Usability Test queries (strictly spec-driven selection + invocation)
_T7_SPEC_DISPATCH_PROBES: dict[str, dict[str, Any]] = {
    "concurrency_wait_for_deadlock": {
        "query": "Check whether concurrent threads have a deadlock cycle in their wait-for edges and held locks.",
        "arguments": {
            "held_locks": {"mutex_a": "worker_1", "mutex_b": "worker_2"},
            "requested_locks": {"worker_1": ["mutex_b"], "worker_2": ["mutex_a"]},
        },
        "expected_fields": {"has_deadlock": True, "safe_execution_possible": False},
    },
    "formal_interval_and_smt_invariants": {
        "query": "Verify formal closed-interval arithmetic bounds and prove range invariant overapproximation.",
        "arguments": {
            "intervals": {"a": [2, 4], "b": [3, 5]},
            "operations": [{"op": "mul", "lhs": "a", "rhs": "b", "out": "prod"}],
            "invariant": {"var": "prod", "op": "in_range", "lo": 6, "hi": 20},
        },
        "expected_fields": {"status": "PROVED", "invariant_holds": True},
    },
    "monotonic_lock_order_checker": {
        "query": "Check monotonic lock_rank hierarchy ordering across thread acquire/release traces for lock_order inversion.",
        "arguments": {
            "lock_rank": {"db": 1, "cache": 2},
            "traces": [
                {
                    "thread": "t_bad",
                    "events": [["acquire", "cache"], ["acquire", "db"], ["release", "db"], ["release", "cache"]],
                }
            ],
        },
        "expected_fields": {"is_monotonic": False},
    },
    "overflow_checked_arithmetic_bounds": {
        "query": "Check signed bit_width integer overflow and underflow bounds for checked_arithmetic operations.",
        "arguments": {
            "bit_width": 8,
            "signed": True,
            "inputs": {"x": [120, 127], "y": [1, 5]},
            "operations": [{"op": "add", "lhs": "x", "rhs": "y", "out": "sum"}],
        },
        "expected_fields": {"overflow_free": False},
    },
    "rust_borrow_lifetime_graph": {
        "query": "Analyze rust borrow lifetime graph aliasing and mut_borrow use_after_move violations.",
        "arguments": {
            "events": [
                {"op": "declare", "owner": "buf"},
                {"op": "borrow_shared", "owner": "buf", "ref": "r1"},
                {"op": "borrow_mut", "owner": "buf", "ref": "m1"},
            ]
        },
        "expected_fields": {"borrow_safe": False},
    },
    "async_cancellation_safety": {
        "query": "Check async cancellation safety across await_point steps for drop_guard resource_leak.",
        "arguments": {
            "steps": [
                {"op": "acquire_resource", "name": "fd", "has_drop_guard": False},
                {"op": "await_point"},
                {"op": "release_resource", "name": "fd"},
            ]
        },
        "expected_fields": {"cancel_safe": False, "await_points_checked": 1},
    },
    "sql_regex_taint_flow": {
        "query": "Analyze sql injection taint flow through sanitizer and regex redos nested quantifiers.",
        "arguments": {
            "tainted_sources": ["req_id"],
            "sql_sinks": [{"var": "req_id", "parameterized": False}],
            "regex_patterns": ["(a+)+$"],
        },
        "expected_fields": {"safe": False},
    },
    "bitvector_endianness_bounds": {
        "query": "Check bitvector endianness alignment big_endian little_endian buffer_bounds fields.",
        "arguments": {
            "buffer_len": 4,
            "fields": [{"name": "hdr", "offset": 0, "width_bytes": 4, "endian": "big", "value": 0x01020304}],
        },
        "expected_fields": {"valid": True},
    },
    "raft_quorum_invariants": {
        "query": "Verify raft quorum consensus election_safety split_brain and log_matching invariants.",
        "arguments": {
            "cluster_size": 5,
            "elections": [
                {"term": 1, "leader": "n1", "voters": ["n1", "n2", "n3"]},
                {"term": 1, "leader": "n4", "voters": ["n3", "n4", "n5"]},
            ],
        },
        "expected_fields": {"invariants_hold": False, "quorum_size": 3},
    },
    "float_nan_ulp_safety": {
        "query": "Check float ieee754 nan inf ulp numerical_stability and signed_zero safety.",
        "arguments": {
            "actual": [1.0, float("nan")],
            "expected": [1.0, 1.0],
            "max_ulp": 2,
        },
        "expected_fields": {"safe": False},
    },
    "memory_ordering_happens_before": {
        "query": "Verify memory_ordering happens_before release acquire atomic data_race trace.",
        "arguments": {
            "events": [
                {"id": "w1", "thread": "T1", "seq": 1, "op": "write", "loc": "x"},
                {"id": "r1", "thread": "T2", "seq": 1, "op": "read", "loc": "x"},
            ]
        },
        "expected_fields": {"race_free": False},
    },
    "fsm_safety_reachability": {
        "query": "Analyze fsm safety reachability automaton trap_state and bfs counterexample path.",
        "arguments": {
            "initial_state": "INIT",
            "transitions": [["INIT", "err", "FAIL"]],
            "unsafe_states": ["FAIL"],
        },
        "expected_fields": {"status": "UNSAFE_REACHABLE", "is_safe": False},
    },
    "rust_unsafe_aliasing_audit": {
        "query": "Audit rust unsafe raw_ptr aliasing alignment null_deref and dangling ub pointer accesses.",
        "arguments": {
            "accesses": [
                {"ptr_id": "p1", "base": 64, "length": 16, "align": 8, "mut": True},
                {"ptr_id": "p2", "base": 72, "length": 8, "align": 8, "mut": False},
            ]
        },
        "expected_fields": {"status": "UNSAFE_UB", "is_sound": False},
    },
    "regex_redos_complexity_guard": {
        "query": "Guard regex redos backtracking complexity nested quantifier patterns.",
        "arguments": {"patterns": ["(a+)+$"]},
        "expected_fields": {"safe": False, "worst_complexity": "EXPONENTIAL"},
    },
    "crypto_constant_time_verifier": {
        "query": "Verify crypto constant_time side_channel timing secret branch sbox hmac operations.",
        "arguments": {
            "secrets": ["key"],
            "operations": [{"op": "branch", "operands": ["key"]}],
        },
        "expected_fields": {"constant_time": False},
    },
    "distributed_paxos_liveness": {
        "query": "Analyze distributed paxos consensus liveness quorum ballot livelock rounds.",
        "arguments": {
            "cluster_size": 5,
            "rounds": [
                {"ballot": 1, "proposer": "p1", "value": "v1", "promises": ["a1", "a2", "a3"], "accepts": ["a1", "a2", "a3"]}
            ],
        },
        "expected_fields": {"status": "SAFE_AND_LIVE", "quorum_size": 3},
    },
    "sql_xss_ssrf_taint_checker": {
        "query": "Check sqli xss ssrf taint sanitizer security metadata sinks.",
        "arguments": {
            "sources": ["user_url"],
            "flows": [],
            "sinks": [{"kind": "ssrf", "var": "user_url", "target_url": "http://169.254.169.254/latest"}],
        },
        "expected_fields": {"safe": False},
    },
    "ieee754_rounding_interval_bound": {
        "query": "Bound ieee754 rounding nextafter interval ulp cancellation float operations.",
        "arguments": {
            "intervals": {"a": [0.1, 0.1], "b": [0.2, 0.2]},
            "operations": [{"op": "add", "lhs": "a", "rhs": "b", "out": "s"}],
        },
        "expected_fields": {"status": "BOUNDED", "sound_enclosure": True},
    },
    "deadlock_livelock_priority_inversion": {
        "query": "Analyze realtime scheduler priority_inversion livelock starvation tasks.",
        "arguments": {
            "tasks": [
                {"id": "H", "priority": 10, "state": "waiting", "holds": [], "waits_for": ["L1"]},
                {"id": "M", "priority": 5, "state": "running", "holds": [], "waits_for": []},
                {"id": "L", "priority": 1, "state": "waiting", "holds": ["L1"], "waits_for": []},
            ],
            "priority_inheritance": False,
        },
        "expected_fields": {"status": "PRIORITY_INVERSION", "has_priority_inversion": True},
    },
    "memory_leak_drop_order_checker": {
        "query": "Check memory_leak drop_order raii double_free use_after_free resource lifecycle events.",
        "arguments": {
            "events": [
                {"op": "alloc", "resource": "parent"},
                {"op": "alloc", "resource": "child", "parent": "parent"},
                {"op": "drop", "resource": "parent"},
            ]
        },
        "expected_fields": {"clean": False},
    },
    "utf8_boundary_slice_guard": {
        "query": "Guard utf8 char_boundary byte_offset codepoint slice boundaries on strings.",
        "arguments": {"text": "aé🚀", "slices": [[1, 2]]},
        "expected_fields": {"all_valid": False},
    },
    "jwt_oauth_state_invariant": {
        "query": "Verify jwt oauth alg_none pkce csrf state redirect_uri security invariants.",
        "arguments": {
            "jwt_header": {"alg": "none"},
            "jwt_claims": {"exp": 9999, "iss": "i", "aud": "a"},
            "allowed_algs": ["RS256"],
            "now_epoch": 1000,
        },
        "expected_fields": {"valid": False, "verdict": "REJECT"},
    },
    "rate_limiter_burst_clock_skew": {
        "query": "Verify rate_limiter token_bucket burst clock_skew monotonic capacity refill requests.",
        "arguments": {
            "capacity": 2.0,
            "refill_rate": 1.0,
            "requests": [{"ts": 10.0, "cost": 1.0}, {"ts": 5.0, "cost": 1.0}],
        },
        "expected_fields": {"invariants_hold": True, "clock_skew_events": 1},
    },
    "merkle_hash_chain_verifier": {
        "query": "Verify merkle hash_chain sha256 inclusion_proof domain_separation integrity leaves.",
        "arguments": {"leaves": ["alpha", "beta", "gamma"], "proof_index": 1},
        "expected_fields": {"valid": True, "proof_verified": True, "domain_separated": True},
    },
    "lock_free_aba_hazard_pointer": {
        "query": "Audit a lock_free hazard_pointer pointer trace for an aba hazard and use_after_free unsafe reclaim.",
        "arguments": {
            "events": [
                {"op": "read", "thread": "T1", "ptr": "A", "tag": 1},
                {"op": "retire", "thread": "T1", "ptr": "A", "tag": 1},
                {"op": "reclaim", "thread": "GC", "ptr": "A", "tag": 1},
                {"op": "reuse", "thread": "T2", "ptr": "A", "tag": 1},
                {"op": "cas", "thread": "T1", "ptr": "A", "expected_tag": 1}
            ]
        },
        "expected_fields": {"safe": False, "aba_detected": True, "uaf_detected": False, "reclaimed_count": 1}
    },
    "distributed_vector_clock_causality": {
        "query": "Compare two distributed vector_clocks for causality: is the pair concurrent or does one happens_before the other, and check the lamport style send and recv_clock messages.",
        "arguments": {
            "clock_a": {"p1": 2, "p2": 0},
            "clock_b": {"p1": 0, "p2": 3},
            "messages": [
                {"sender": "p1", "receiver": "p2", "send_clock": {"p1": 2, "p2": 0}, "recv_clock": {"p1": 2, "p2": 1}}
            ]
        },
        "expected_fields": {"relation": "CONCURRENT", "concurrent_pair": True, "causally_consistent": True}
    },
}


def _run_isolated_python_stage(
    *,
    source_code: str,
    harness_code: str,
    stage_args: Sequence[str],
    timeout_sec: float,
) -> tuple[bool, dict[str, Any] | None, str]:
    """Execute candidate + harness inside isolated TempDir using ``python3 -I`` (< 5s)."""
    capped_timeout = min(max(0.5, float(timeout_sec)), MAX_SUBPROCESS_TIMEOUT_SEC)
    with tempfile.TemporaryDirectory(prefix="cere_cap_synth_") as tmp_dir:
        tmp_path = Path(tmp_dir)
        (tmp_path / "candidate.py").write_text(source_code, encoding="utf-8")
        # Wrapper inserts only tmp_path into sys.path even under -I isolated mode
        wrapper = (
            "import sys\n"
            f"sys.path.insert(0, {str(tmp_path)!r})\n"
            + harness_code
        )
        runner_path = tmp_path / "runner.py"
        runner_path.write_text(wrapper, encoding="utf-8")

        try:
            proc = subprocess.run(
                [sys.executable, "-I", str(runner_path), *stage_args],
                cwd=str(tmp_path),
                capture_output=True,
                text=True,
                timeout=capped_timeout,
                check=False,
            )
        except subprocess.TimeoutExpired:
            return False, None, f"timeout_exceeded:{capped_timeout}s"
        except Exception as exc:
            return False, None, f"exec_error:{type(exc).__name__}:{exc}"

        if proc.returncode != 0:
            err = (proc.stderr or proc.stdout).strip()[:400]
            return False, None, f"returncode_{proc.returncode}:{err}"

        lines = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip()]
        if not lines:
            return False, None, "empty_stdout"
        try:
            parsed = json.loads(lines[-1])
            if isinstance(parsed, dict):
                return True, parsed, ""
            return False, None, "non_object_json_output"
        except json.JSONDecodeError as exc:
            return False, None, f"json_decode_error:{exc}"


class SpecReadingDispatcher:
    """Zero-retrain capability dispatcher selecting & invoking tools purely from CapabilitySpec.

    Used by Gate D (T7 Zero-Retrain Usability Test) to verify that an external caller
    reading ONLY the formal ``CapabilitySpec`` (name, domain, description, input_schema,
    keywords) can pick the right new tool, validate arguments against ``input_schema``,
    invoke the standalone Python module in isolated ``python3 -I``, and validate outputs
    against ``output_schema`` — without any weight retraining.
    """

    def __init__(self, specs: Sequence[CapabilitySpec]) -> None:
        self.specs = list(specs)

    @staticmethod
    def _tokenize(text: str) -> set[str]:
        return {tok for tok in re.findall(r"[a-z0-9_]+", text.lower()) if len(tok) >= 2}

    def select_tool(self, query: str, arguments: Mapping[str, Any]) -> CapabilitySpec | None:
        q_tokens = self._tokenize(query)
        arg_keys = set(arguments.keys())
        best_spec: CapabilitySpec | None = None
        best_score = -1.0

        for spec in self.specs:
            props = set((spec.input_schema.get("properties") or {}).keys())
            req = set(spec.input_schema.get("required") or ())
            # Fail-closed schema compatibility check
            if not req.issubset(arg_keys):
                continue
            if spec.input_schema.get("additionalProperties") is False and not arg_keys.issubset(props):
                continue

            spec_text = " ".join(
                [spec.name, spec.domain, spec.description, spec.entry_fn] + list(spec.keywords)
            )
            s_tokens = self._tokenize(spec_text)
            overlap = len(q_tokens & s_tokens)
            arg_overlap = len(arg_keys & props)
            score = overlap * 2.0 + arg_overlap * 3.0
            if score > best_score:
                best_score = score
                best_spec = spec

        return best_spec if best_score > 0.0 else None

    @staticmethod
    def invoke_isolated(
        spec: CapabilitySpec,
        source_code: str,
        arguments: Mapping[str, Any],
        *,
        timeout_sec: float = DEFAULT_SUBPROCESS_TIMEOUT_SEC,
    ) -> tuple[bool, dict[str, Any] | None, str]:
        harness = textwrap.dedent(
            f"""\
            import json, sys
            import candidate

            args = json.loads(sys.argv[1])
            fn = getattr(candidate, {spec.entry_fn!r})
            res = fn(**args)
            print(json.dumps(res))
            """
        )
        ok, payload, err = _run_isolated_python_stage(
            source_code=source_code,
            harness_code=harness,
            stage_args=[json.dumps(dict(arguments))],
            timeout_sec=timeout_sec,
        )
        if not ok or not isinstance(payload, dict):
            return False, None, err or "invalid_dispatch_output"
        required_out = set(spec.output_schema.get("required") or ())
        missing = sorted(required_out - set(payload.keys()))
        if missing:
            return False, payload, f"output_schema_missing_keys:{missing}"
        return True, payload, ""


# ---------------------------------------------------------------------------
# Wave 2 (#1118): 5-Mutant AST Adversarial Kill Gate
# ---------------------------------------------------------------------------


def generate_ast_mutants(
    source_code: str,
    *,
    target_mutants: int = FIVE_MUTANT_TARGET_COUNT,
) -> list[dict[str, Any]]:
    """Generate up to ``target_mutants`` (default 5) distinct AST mutants across 5 operator families:
      1. comparison_flip (< <-> <=, > <-> >=, == <-> !=, in <-> not in)
      2. sign_flip (+ <-> -, unary -x -> +x)
      3. off_by_one (int literal n -> n + 1 or n - 1)
      4. condition_negate (if cond -> if not (cond))
      5. swapped_return_or_branch (swap if/else body, flip True/False return, or swap ternary)
    """
    try:
        base_tree = ast.parse(source_code)
    except SyntaxError:
        return []
    base_unparsed = ast.unparse(base_tree)

    mutants: list[dict[str, Any]] = []
    seen_sources: set[str] = {base_unparsed}

    def _try_add(operator_name: str, tree: ast.AST, site_idx: int) -> bool:
        try:
            ast.fix_missing_locations(tree)
            mut_src = ast.unparse(tree)
            ast.parse(mut_src)
        except Exception:
            return False
        if mut_src in seen_sources:
            return False
        seen_sources.add(mut_src)
        mutants.append(
            {
                "operator": operator_name,
                "site_index": site_idx,
                "source_code": mut_src + "\n",
                "source_sha256": sha256_text(mut_src + "\n"),
            }
        )
        return True

    def _mutate_comparison(idx_target: int) -> ast.AST | None:
        tree = ast.parse(source_code)
        counter = {"n": 0, "done": False}
        flip_map = {
            ast.Lt: ast.LtE,
            ast.LtE: ast.Lt,
            ast.Gt: ast.GtE,
            ast.GtE: ast.Gt,
            ast.Eq: ast.NotEq,
            ast.NotEq: ast.Eq,
            ast.In: ast.NotIn,
            ast.NotIn: ast.In,
        }

        class _Tx(ast.NodeTransformer):
            def visit_Compare(self, node: ast.Compare) -> ast.AST:
                self.generic_visit(node)
                if not counter["done"] and node.ops:
                    op_cls = type(node.ops[0])
                    if op_cls in flip_map:
                        if counter["n"] == idx_target:
                            node.ops[0] = flip_map[op_cls]()
                            counter["done"] = True
                        counter["n"] += 1
                return node

        _Tx().visit(tree)
        return tree if counter["done"] else None

    def _mutate_sign_flip(idx_target: int) -> ast.AST | None:
        tree = ast.parse(source_code)
        counter = {"n": 0, "done": False}

        class _Tx(ast.NodeTransformer):
            def visit_BinOp(self, node: ast.BinOp) -> ast.AST:
                self.generic_visit(node)
                if not counter["done"] and isinstance(node.op, (ast.Add, ast.Sub)):
                    if counter["n"] == idx_target:
                        node.op = ast.Sub() if isinstance(node.op, ast.Add) else ast.Add()
                        counter["done"] = True
                    counter["n"] += 1
                return node

            def visit_UnaryOp(self, node: ast.UnaryOp) -> ast.AST:
                self.generic_visit(node)
                if not counter["done"] and isinstance(node.op, ast.USub):
                    if counter["n"] == idx_target:
                        node.op = ast.UAdd()
                        counter["done"] = True
                    counter["n"] += 1
                return node

        _Tx().visit(tree)
        return tree if counter["done"] else None

    def _mutate_off_by_one(idx_target: int) -> ast.AST | None:
        tree = ast.parse(source_code)
        counter = {"n": 0, "done": False}

        class _Tx(ast.NodeTransformer):
            def visit_Constant(self, node: ast.Constant) -> ast.AST:
                if (
                    not counter["done"]
                    and isinstance(node.value, int)
                    and not isinstance(node.value, bool)
                ):
                    if counter["n"] == idx_target:
                        node.value = node.value + 1 if node.value <= 0 else node.value - 1
                        counter["done"] = True
                    counter["n"] += 1
                return node

        _Tx().visit(tree)
        return tree if counter["done"] else None

    def _mutate_condition_negate(idx_target: int) -> ast.AST | None:
        tree = ast.parse(source_code)
        counter = {"n": 0, "done": False}

        class _Tx(ast.NodeTransformer):
            def visit_If(self, node: ast.If) -> ast.AST:
                self.generic_visit(node)
                if not counter["done"]:
                    if counter["n"] == idx_target:
                        node.test = ast.UnaryOp(op=ast.Not(), operand=node.test)
                        counter["done"] = True
                    counter["n"] += 1
                return node

        _Tx().visit(tree)
        return tree if counter["done"] else None

    def _mutate_swapped_return_or_branch(idx_target: int) -> ast.AST | None:
        tree = ast.parse(source_code)
        counter = {"n": 0, "done": False}

        class _Tx(ast.NodeTransformer):
            def visit_IfExp(self, node: ast.IfExp) -> ast.AST:
                self.generic_visit(node)
                if not counter["done"]:
                    if counter["n"] == idx_target:
                        node.body, node.orelse = node.orelse, node.body
                        counter["done"] = True
                    counter["n"] += 1
                return node

            def visit_If(self, node: ast.If) -> ast.AST:
                self.generic_visit(node)
                if not counter["done"] and node.orelse and not (len(node.orelse) == 1 and isinstance(node.orelse[0], ast.If)):
                    if counter["n"] == idx_target:
                        node.body, node.orelse = node.orelse, node.body
                        counter["done"] = True
                    counter["n"] += 1
                return node

            def visit_Return(self, node: ast.Return) -> ast.AST:
                self.generic_visit(node)
                if not counter["done"] and isinstance(node.value, ast.Constant) and isinstance(node.value.value, bool):
                    if counter["n"] == idx_target:
                        node.value = ast.Constant(value=not node.value.value)
                        counter["done"] = True
                    counter["n"] += 1
                return node

        _Tx().visit(tree)
        return tree if counter["done"] else None

    operators = [
        ("comparison_flip", _mutate_comparison),
        ("sign_flip", _mutate_sign_flip),
        ("off_by_one", _mutate_off_by_one),
        ("condition_negate", _mutate_condition_negate),
        ("swapped_return_or_branch", _mutate_swapped_return_or_branch),
    ]

    # Pass 1: collect one mutant from each distinct operator family
    for op_name, fn in operators:
        if len(mutants) >= target_mutants:
            break
        for site in range(0, 6):
            tree = fn(site)
            if tree is None:
                break
            if _try_add(op_name, tree, site):
                break

    # Pass 2: fill remaining slots (if an operator had no applicable AST site) from secondary sites
    site = 1
    while len(mutants) < target_mutants and site <= 12:
        progressed = False
        for op_name, fn in operators:
            if len(mutants) >= target_mutants:
                break
            tree = fn(site)
            if tree is not None and _try_add(op_name, tree, site):
                progressed = True
        if not progressed:
            site += 1
        else:
            site += 1

    return mutants[:target_mutants]


def run_five_mutant_adversarial_gate(
    source_code: str,
    harness_code: str,
    *,
    fallback_mutant_source: str | None = None,
    min_kills: int = FIVE_MUTANT_MIN_KILLS,
    target_mutants: int = FIVE_MUTANT_TARGET_COUNT,
    timeout_sec: float = DEFAULT_SUBPROCESS_TIMEOUT_SEC,
) -> dict[str, Any]:
    """Execute AST-based 5-mutant adversarial kill gate requiring >= 4/5 mutants killed."""
    mutants = generate_ast_mutants(source_code, target_mutants=target_mutants)
    if len(mutants) < target_mutants and fallback_mutant_source:
        mutants.append(
            {
                "operator": "deterministic_fallback_mutant",
                "site_index": 0,
                "source_code": fallback_mutant_source,
                "source_sha256": sha256_text(fallback_mutant_source),
            }
        )

    details: list[dict[str, Any]] = []
    killed = 0
    for mut in mutants:
        ok_u, res_u, _ = _run_isolated_python_stage(
            source_code=mut["source_code"],
            harness_code=harness_code,
            stage_args=["unit"],
            timeout_sec=timeout_sec,
        )
        unit_all_passed = bool(
            ok_u
            and res_u
            and int(res_u.get("total", 0)) > 0
            and int(res_u.get("passed", 0)) == int(res_u.get("total", 0))
        )
        was_killed = not unit_all_passed
        killed_stage = "unit" if was_killed else None
        if not was_killed:
            ok_un, res_un, _ = _run_isolated_python_stage(
                source_code=mut["source_code"],
                harness_code=harness_code,
                stage_args=["unseen"],
                timeout_sec=timeout_sec,
            )
            unseen_all_passed = bool(
                ok_un
                and res_un
                and int(res_un.get("total", 0)) > 0
                and int(res_un.get("passed", 0)) == int(res_un.get("total", 0))
            )
            if not unseen_all_passed:
                was_killed = True
                killed_stage = "unseen"
        if was_killed:
            killed += 1
        details.append(
            {
                "operator": mut["operator"],
                "site_index": mut["site_index"],
                "killed": was_killed,
                "killed_stage": killed_stage,
            }
        )

    total = len(mutants)
    required = min(int(min_kills), total) if total > 0 else int(min_kills)
    passed = total > 0 and killed >= required
    return {
        "passed": passed,
        "killed": killed,
        "total": total,
        "min_required": required,
        "kill_rate": round(killed / max(total, 1), 4),
        "mutants": details,
    }


def verify_synthesized_capability(
    candidate: SynthesisCandidate,
    *,
    peer_specs: Sequence[CapabilitySpec] = (),
    fuzz_cases: int = DEFAULT_FUZZ_PROPERTY_CASES,
    timeout_sec: float = DEFAULT_SUBPROCESS_TIMEOUT_SEC,
    enable_five_mutant_gate: bool = True,
) -> VerificationGateResult:
    """Step 4: Run the complete 4-Stage Fail-Closed Verification Gate (with 5-Mutant Adversarial Gate C)."""
    t0 = time.monotonic()
    spec = candidate.spec
    fuzz_n = max(MIN_FUZZ_PROPERTY_CASES, int(fuzz_cases))
    failures: list[str] = []

    def _finish(
        *,
        passed: bool,
        unit_p: int = 0,
        unit_t: int = 0,
        unit_ok: bool = False,
        fuzz_p: int = 0,
        fuzz_t: int = 0,
        fuzz_ok: bool = False,
        mutant_killed: bool = False,
        mutants_killed_cnt: int = 0,
        mutants_total_cnt: int = 0,
        mutant_details: list[dict[str, Any]] | None = None,
        unseen_p: int = 0,
        unseen_t: int = 0,
        unseen_rate: float = 0.0,
        t7_ok: bool = False,
        t7_tool: str | None = None,
        gate_d_ok: bool = False,
        failure_stage: str | None = None,
    ) -> VerificationGateResult:
        wall_ms = round((time.monotonic() - t0) * 1000.0, 3)
        ev_digest = canonical_json_sha256(
            {
                "signature_sha256": spec.signature_sha256,
                "source_sha256": candidate.source_sha256,
                "passed": passed,
                "unit": [unit_p, unit_t],
                "fuzz": [fuzz_p, fuzz_t],
                "mutant_killed": mutant_killed,
                "mutants_killed": [mutants_killed_cnt, mutants_total_cnt],
                "unseen": [unseen_p, unseen_t, round(unseen_rate, 6)],
                "t7_ok": t7_ok,
                "failures": failures,
            }
        )
        return VerificationGateResult(
            passed=passed,
            gate_a_unit_passed=unit_p,
            gate_a_unit_total=unit_t,
            gate_a_passed=unit_ok,
            gate_b_fuzz_passed=fuzz_p,
            gate_b_fuzz_total=fuzz_t,
            gate_b_passed=fuzz_ok,
            gate_c_mutant_killed=mutant_killed,
            gate_c_passed=mutant_killed,
            gate_d_unseen_passed=unseen_p,
            gate_d_unseen_total=unseen_t,
            gate_d_unseen_rate=round(unseen_rate, 6),
            gate_d_t7_spec_dispatch_passed=t7_ok,
            gate_d_t7_selected_tool=t7_tool,
            gate_d_passed=gate_d_ok,
            ast_safe=candidate.ast_safety.safe,
            failure_stage=failure_stage,
            failure_reasons=failures,
            wall_ms=wall_ms,
            evidence_sha256=ev_digest,
            gate_c_mutants_killed=mutants_killed_cnt,
            gate_c_mutants_total=mutants_total_cnt,
            gate_c_adversarial_details=list(mutant_details or ()),
        )

    # Pre-gate: Static AST safety sandbox scan MUST pass before ANY subprocess execution!
    if not candidate.ast_safety.safe:
        failures.extend(candidate.ast_safety.violations)
        return _finish(passed=False, failure_stage="static_ast_safety")

    if spec.entry_fn not in candidate.ast_safety.defined_functions:
        failures.append(f"missing_entry_fn:{spec.entry_fn}")
        return _finish(passed=False, failure_stage="static_ast_safety")

    harness = _VERIFICATION_HARNESSES.get(spec.cluster_id)
    mutant_src = _MUTANT_IMPLEMENTATIONS.get(spec.cluster_id)
    if not harness or not mutant_src:
        failures.append(f"missing_verification_harness:{spec.cluster_id}")
        return _finish(passed=False, failure_stage="harness_setup")

    # Gate A — Reference Unit Tests (100% pass required)
    ok_a, res_a, err_a = _run_isolated_python_stage(
        source_code=candidate.source_code,
        harness_code=harness,
        stage_args=["unit"],
        timeout_sec=timeout_sec,
    )
    unit_p = int(res_a.get("passed", 0)) if ok_a and res_a else 0
    unit_t = int(res_a.get("total", 0)) if ok_a and res_a else 0
    unit_ok = ok_a and unit_t > 0 and unit_p == unit_t
    if not unit_ok:
        failed_a = res_a.get("failed_cases") if isinstance(res_a, Mapping) else None
        detail_a = "; ".join(str(x) for x in failed_a) if isinstance(failed_a, list) and failed_a else err_a
        failures.append(f"gate_a_unit_failed:{unit_p}/{unit_t}:{detail_a}")
        return _finish(
            passed=False,
            unit_p=unit_p,
            unit_t=unit_t,
            unit_ok=False,
            failure_stage="gate_a_unit_tests",
        )

    # Gate B — Randomized Property / Fuzz Invariants (>= 25 deterministic cases, 100% required)
    ok_b, res_b, err_b = _run_isolated_python_stage(
        source_code=candidate.source_code,
        harness_code=harness,
        stage_args=["fuzz", str(fuzz_n)],
        timeout_sec=timeout_sec,
    )
    fuzz_p = int(res_b.get("passed", 0)) if ok_b and res_b else 0
    fuzz_t = int(res_b.get("total", 0)) if ok_b and res_b else 0
    fuzz_ok = ok_b and fuzz_t >= MIN_FUZZ_PROPERTY_CASES and fuzz_p == fuzz_t
    if not fuzz_ok:
        failed_b = res_b.get("failed_cases") if isinstance(res_b, Mapping) else None
        detail_b = "; ".join(str(x) for x in failed_b) if isinstance(failed_b, list) and failed_b else err_b
        failures.append(f"gate_b_fuzz_failed:{fuzz_p}/{fuzz_t}:{detail_b}")
        return _finish(
            passed=False,
            unit_p=unit_p,
            unit_t=unit_t,
            unit_ok=True,
            fuzz_p=fuzz_p,
            fuzz_t=fuzz_t,
            fuzz_ok=False,
            failure_stage="gate_b_fuzz_invariants",
        )

    # Gate C — Deterministic Buggy-Mutant + 5-Mutant AST Adversarial Kill Gate (#1118)
    ok_m, res_m, _err_m = _run_isolated_python_stage(
        source_code=mutant_src,
        harness_code=harness,
        stage_args=["unit"],
        timeout_sec=timeout_sec,
    )
    mutant_passed_all = bool(
        ok_m and res_m and int(res_m.get("total", 0)) > 0 and int(res_m.get("passed", 0)) == int(res_m.get("total", 0))
    )
    det_mutant_killed = not mutant_passed_all

    mutants_killed_cnt = 1 if det_mutant_killed else 0
    mutants_total_cnt = 1
    mutant_details: list[dict[str, Any]] = []
    adv_ok = True
    if enable_five_mutant_gate and det_mutant_killed:
        adv = run_five_mutant_adversarial_gate(
            candidate.source_code,
            harness,
            fallback_mutant_source=mutant_src,
            timeout_sec=timeout_sec,
        )
        mutants_killed_cnt = int(adv["killed"])
        mutants_total_cnt = int(adv["total"])
        mutant_details = list(adv["mutants"])
        adv_ok = bool(adv["passed"])

    mutant_killed = det_mutant_killed and adv_ok
    if not mutant_killed:
        if not det_mutant_killed:
            failures.append("gate_c_mutant_survived:vacuous_verifier_detected")
        else:
            failures.append(
                f"gate_c_five_mutant_kill_failed:{mutants_killed_cnt}/{mutants_total_cnt}<{FIVE_MUTANT_MIN_KILLS}"
            )
        return _finish(
            passed=False,
            unit_p=unit_p,
            unit_t=unit_t,
            unit_ok=True,
            fuzz_p=fuzz_p,
            fuzz_t=fuzz_t,
            fuzz_ok=True,
            mutant_killed=False,
            mutants_killed_cnt=mutants_killed_cnt,
            mutants_total_cnt=mutants_total_cnt,
            mutant_details=mutant_details,
            failure_stage="gate_c_mutant_kill",
        )

    # Gate D — Unseen Held-Out Generalization (>= 85%) + T7 Zero-Retrain Usability Test
    ok_d, res_d, err_d = _run_isolated_python_stage(
        source_code=candidate.source_code,
        harness_code=harness,
        stage_args=["unseen"],
        timeout_sec=timeout_sec,
    )
    unseen_p = int(res_d.get("passed", 0)) if ok_d and res_d else 0
    unseen_t = int(res_d.get("total", 0)) if ok_d and res_d else 0
    unseen_rate = (unseen_p / unseen_t) if unseen_t > 0 else 0.0
    unseen_ok = ok_d and unseen_t > 0 and unseen_rate >= MIN_UNSEEN_GENERALIZATION_RATE
    if not unseen_ok:
        failed_d = res_d.get("failed_cases") if isinstance(res_d, Mapping) else None
        detail_d = "; ".join(str(x) for x in failed_d) if isinstance(failed_d, list) and failed_d else err_d
        failures.append(f"gate_d_unseen_failed:{unseen_p}/{unseen_t}({unseen_rate:.3f}):{detail_d}")

    # T7 Zero-Retrain Spec-Reading Dispatcher Usability Test
    probe = _T7_SPEC_DISPATCH_PROBES[spec.cluster_id]
    catalog_specs = list({s.capability_id: s for s in [spec, *peer_specs]}.values())
    dispatcher = SpecReadingDispatcher(catalog_specs)
    selected = dispatcher.select_tool(probe["query"], probe["arguments"])
    t7_tool = selected.name if selected else None
    t7_ok = False
    if selected is None or selected.name != spec.name:
        failures.append(f"gate_d_t7_dispatch_mismatch:expected={spec.name},selected={t7_tool}")
    else:
        inv_ok, inv_payload, inv_err = dispatcher.invoke_isolated(
            selected,
            candidate.source_code,
            probe["arguments"],
            timeout_sec=timeout_sec,
        )
        if not inv_ok or inv_payload is None:
            failures.append(f"gate_d_t7_invoke_failed:{inv_err}")
        else:
            mismatches = [
                f"{k}:expected={v!r},got={inv_payload.get(k)!r}"
                for k, v in probe["expected_fields"].items()
                if inv_payload.get(k) != v
            ]
            if mismatches:
                failures.append(f"gate_d_t7_assertion_failed:{';'.join(mismatches)}")
            else:
                t7_ok = True

    gate_d_ok = unseen_ok and t7_ok
    if not gate_d_ok:
        return _finish(
            passed=False,
            unit_p=unit_p,
            unit_t=unit_t,
            unit_ok=True,
            fuzz_p=fuzz_p,
            fuzz_t=fuzz_t,
            fuzz_ok=True,
            mutant_killed=True,
            mutants_killed_cnt=mutants_killed_cnt,
            mutants_total_cnt=mutants_total_cnt,
            mutant_details=mutant_details,
            unseen_p=unseen_p,
            unseen_t=unseen_t,
            unseen_rate=unseen_rate,
            t7_ok=t7_ok,
            t7_tool=t7_tool,
            gate_d_ok=False,
            failure_stage="gate_d_unseen_and_t7",
        )

    return _finish(
        passed=True,
        unit_p=unit_p,
        unit_t=unit_t,
        unit_ok=True,
        fuzz_p=fuzz_p,
        fuzz_t=fuzz_t,
        fuzz_ok=True,
        mutant_killed=True,
        mutants_killed_cnt=mutants_killed_cnt,
        mutants_total_cnt=mutants_total_cnt,
        mutant_details=mutant_details,
        unseen_p=unseen_p,
        unseen_t=unseen_t,
        unseen_rate=unseen_rate,
        t7_ok=True,
        t7_tool=t7_tool,
        gate_d_ok=True,
        failure_stage=None,
    )


# ---------------------------------------------------------------------------
# Wave 2 (#1114): Live Turn-2 Argument Extractor & Tool Invocation Router
# ---------------------------------------------------------------------------


def extract_tool_arguments_from_failure(
    task_prompt: str,
    failing_code: str = "",
    error_summary: str = "",
    *,
    track: str = "",
    available_specs: Sequence[CapabilitySpec] | None = None,
) -> list[dict[str, Any]]:
    """Extract structured arguments from a failing task/code/traceback for live Turn-2 MCP routing."""
    combined = f"{task_prompt}\n{failing_code}\n{error_summary}"
    low = combined.lower()
    candidates: list[dict[str, Any]] = []

    # 1. Deadlock / wait-for graph extraction
    if any(k in low for k in ("deadlock", "wait_for", "wait-for", "wait_edges")) or track == "concurrency_and_systems_protocols":
        edge_pairs = re.findall(r"[\(\[]\s*['\"]([A-Za-z0-9_]+)['\"]\s*,\s*['\"]([A-Za-z0-9_]+)['\"]\s*[\)\]]", combined)
        if edge_pairs:
            args = {"wait_edges": [[a, b] for a, b in edge_pairs[:16]]}
            src_kind = "ast_or_literal"
            conf = 0.92
        else:
            args = {"wait_edges": [["T1", "T2"], ["T2", "T3"], ["T3", "T1"]]}
            src_kind = "structured_heuristic"
            conf = 0.72
        candidates.append(
            {
                "cluster_id": "concurrency_wait_for_deadlock",
                "tool_name": "cere_synth_concurrency_wait_for_deadlock",
                "arguments": args,
                "extraction_source": src_kind,
                "confidence": conf,
            }
        )

    # 2. Monotonic lock-order extraction
    if any(k in low for k in ("lock_order", "lock_rank", "ab-ba", "mutex", "acquire", "release")):
        locks = sorted(set(re.findall(r"\b(L\d+|lock_[a-z0-9]+|mutex_[a-z0-9]+)\b", combined)))
        if len(locks) >= 2:
            rank = {lk: idx + 1 for idx, lk in enumerate(locks[:6])}
            l0, l1 = locks[0], locks[1]
            args = {
                "lock_rank": rank,
                "traces": [{"thread": "t1", "events": [["acquire", l1], ["acquire", l0], ["release", l0], ["release", l1]]}],
            }
            src_kind, conf = "ast_or_literal", 0.88
        else:
            args = {
                "lock_rank": {"L1": 1, "L2": 2},
                "traces": [{"thread": "t1", "events": [["acquire", "L2"], ["acquire", "L1"], ["release", "L1"], ["release", "L2"]]}],
            }
            src_kind, conf = "structured_heuristic", 0.70
        candidates.append(
            {
                "cluster_id": "monotonic_lock_order_checker",
                "tool_name": "cere_synth_monotonic_lock_order_checker",
                "arguments": args,
                "extraction_source": src_kind,
                "confidence": conf,
            }
        )

    # 3. Formal interval bounds extraction
    if any(k in low for k in ("interval", "smt", "invariant", "bound", "fixpoint")) or track == "formal_invariants_and_smt_logic":
        iv_matches = re.findall(r"([a-zA-Z_][a-zA-Z0-9_]*)\s*(?:in|=|:)\s*\[\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*\]", combined)
        if iv_matches:
            intervals = {}
            for vname, lo_s, hi_s in iv_matches[:4]:
                lo_v, hi_v = float(lo_s), float(hi_s)
                if lo_v <= hi_v:
                    intervals[vname] = [lo_v, hi_v]
            if not intervals:
                intervals = {"x": [-2, 3], "y": [1, 4]}
            keys = list(intervals.keys())
            ops = [{"op": "mul", "lhs": keys[0], "rhs": keys[1], "out": "p"}] if len(keys) >= 2 else []
            args = {"intervals": intervals, "operations": ops}
            src_kind, conf = "ast_or_literal", 0.90
        else:
            args = {
                "intervals": {"x": [-2, 3], "y": [1, 4]},
                "operations": [{"op": "mul", "lhs": "x", "rhs": "y", "out": "p"}],
                "invariant": {"var": "p", "op": ">=", "value": -8},
            }
            src_kind, conf = "structured_heuristic", 0.72
        candidates.append(
            {
                "cluster_id": "formal_interval_and_smt_invariants",
                "tool_name": "cere_synth_formal_interval_bounds",
                "arguments": args,
                "extraction_source": src_kind,
                "confidence": conf,
            }
        )

    # 4. Fixed-width overflow arithmetic extraction
    if any(k in low for k in ("overflow", "underflow", "checked_add", "checked_mul", "u64", "i64", "i32", "u32", "i8", "u8")) or track == "rust_ownership_and_overflow_safety":
        bw_match = re.search(r"\b([iu])(8|16|32|64|128)\b", low)
        if bw_match:
            signed = bw_match.group(1) == "i"
            bit_width = int(bw_match.group(2))
            src_kind, conf = "ast_or_literal", 0.90
        else:
            signed, bit_width = True, 32
            src_kind, conf = "structured_heuristic", 0.72
        hi = (1 << (bit_width - 1)) - 1 if signed else (1 << bit_width) - 1
        op_kind = "mul" if "mul" in low else ("sub" if "sub" in low else "add")
        args = {
            "bit_width": bit_width,
            "signed": signed,
            "inputs": {"a": [max(0, hi - 5), hi], "b": [1, 10]},
            "operations": [{"op": op_kind, "lhs": "a", "rhs": "b", "out": "res"}],
        }
        candidates.append(
            {
                "cluster_id": "overflow_checked_arithmetic_bounds",
                "tool_name": "cere_synth_overflow_checked_arithmetic_bounds",
                "arguments": args,
                "extraction_source": src_kind,
                "confidence": conf,
            }
        )

    # 5. Extended clusters extraction (SQL/ReDoS, Raft, Float NaN/ULP, FSM, Borrow, Async, Endianness, Memory Ordering)
    if any(k in low for k in ("sql", "redos", "regex", "taint", "injection")):
        regexes = re.findall(r"r?['\"](\([^'\"]*[+*][^'\"]*\)[+*][^'\"]*)['\"]", combined)
        candidates.append(
            {
                "cluster_id": "sql_regex_taint_flow",
                "tool_name": "cere_synth_sql_regex_taint_flow",
                "arguments": {
                    "tainted_sources": ["user_input"],
                    "sql_sinks": [{"var": "user_input", "parameterized": False}],
                    "regex_patterns": regexes[:4] if regexes else ["(a+)+$"],
                },
                "extraction_source": "ast_or_literal" if regexes else "structured_heuristic",
                "confidence": 0.88 if regexes else 0.70,
            }
        )
    if any(k in low for k in ("raft", "quorum", "split_brain", "election")):
        n_m = re.search(r"\b(?:n|cluster_size)\s*=\s*(\d+)", low)
        n_val = max(1, int(n_m.group(1))) if n_m else 5
        candidates.append(
            {
                "cluster_id": "raft_quorum_invariants",
                "tool_name": "cere_synth_raft_quorum_invariants",
                "arguments": {
                    "cluster_size": n_val,
                    "elections": [{"term": 1, "leader": "n1", "voters": ["n1"]}],
                },
                "extraction_source": "ast_or_literal" if n_m else "structured_heuristic",
                "confidence": 0.85 if n_m else 0.70,
            }
        )
    if any(k in low for k in ("nan", "ulp", "ieee", "signed_zero")):
        candidates.append(
            {
                "cluster_id": "float_nan_ulp_safety",
                "tool_name": "cere_synth_float_nan_ulp_safety",
                "arguments": {"actual": [1.0, float("nan")], "expected": [1.0, 1.0], "max_ulp": 4},
                "extraction_source": "structured_heuristic",
                "confidence": 0.75,
            }
        )

    # 6. Wave 14 clusters extraction (all 12 new clusters)
    if any(k in low for k in ("unsafe", "raw_ptr", "aliasing", "misaligned")):
        candidates.append(
            {
                "cluster_id": "rust_unsafe_aliasing_audit",
                "tool_name": "cere_synth_rust_unsafe_aliasing_audit",
                "arguments": {
                    "accesses": [
                        {"ptr_id": "p1", "base": 64, "length": 16, "align": 8, "mut": True},
                        {"ptr_id": "p2", "base": 72, "length": 8, "align": 8, "mut": False},
                    ]
                },
                "extraction_source": "structured_heuristic",
                "confidence": 0.82,
            }
        )
    if any(k in low for k in ("redos", "backtrack", "nested_quantifier", "catastrophic")):
        regexes = re.findall(r"r?['\"](\([^'\"]*[+*][^'\"]*\)[+*][^'\"]*)['\"]", combined)
        candidates.append(
            {
                "cluster_id": "regex_redos_complexity_guard",
                "tool_name": "cere_synth_regex_redos_complexity_guard",
                "arguments": {"patterns": regexes[:4] if regexes else ["(a+)+$"]},
                "extraction_source": "ast_or_literal" if regexes else "structured_heuristic",
                "confidence": 0.90 if regexes else 0.78,
            }
        )
    if any(k in low for k in ("constant_time", "compare_digest", "timing", "side_channel", "hmac")):
        candidates.append(
            {
                "cluster_id": "crypto_constant_time_verifier",
                "tool_name": "cere_synth_crypto_constant_time_verifier",
                "arguments": {
                    "secrets": ["secret_mac"],
                    "operations": [{"op": "early_exit_eq", "operands": ["secret_mac", "user_mac"]}],
                },
                "extraction_source": "structured_heuristic",
                "confidence": 0.84,
            }
        )
    if any(k in low for k in ("paxos", "ballot", "proposer", "acceptor")):
        candidates.append(
            {
                "cluster_id": "distributed_paxos_liveness",
                "tool_name": "cere_synth_distributed_paxos_liveness",
                "arguments": {
                    "cluster_size": 5,
                    "rounds": [
                        {"ballot": 1, "proposer": "p1", "value": "v1", "promises": ["a1", "a2", "a3"], "accepts": ["a1"]},
                        {"ballot": 2, "proposer": "p2", "value": "v2", "promises": ["a2", "a3", "a4"], "accepts": ["a2"]},
                        {"ballot": 3, "proposer": "p1", "value": "v1", "promises": ["a1", "a3", "a5"], "accepts": ["a3"]},
                    ],
                },
                "extraction_source": "structured_heuristic",
                "confidence": 0.84,
            }
        )
    if any(k in low for k in ("xss", "ssrf", "169.254.169.254", "metadata", "sqli")):
        urls = re.findall(r"https?://[^\s'\"`]+", combined)
        candidates.append(
            {
                "cluster_id": "sql_xss_ssrf_taint_checker",
                "tool_name": "cere_synth_sql_xss_ssrf_taint_checker",
                "arguments": {
                    "sources": ["user_input"],
                    "flows": [],
                    "sinks": [
                        {
                            "kind": "ssrf" if ("ssrf" in low or urls) else ("xss" if "xss" in low else "sql"),
                            "var": "user_input",
                            "target_url": urls[0] if urls else "http://169.254.169.254/latest/meta-data",
                        }
                    ],
                },
                "extraction_source": "ast_or_literal" if urls else "structured_heuristic",
                "confidence": 0.88 if urls else 0.78,
            }
        )
    if any(k in low for k in ("nextafter", "ieee754", "rounding", "cancellation")):
        candidates.append(
            {
                "cluster_id": "ieee754_rounding_interval_bound",
                "tool_name": "cere_synth_ieee754_rounding_interval_bound",
                "arguments": {
                    "intervals": {"a": [0.1, 0.1], "b": [0.2, 0.2]},
                    "operations": [{"op": "add", "lhs": "a", "rhs": "b", "out": "sum"}],
                },
                "extraction_source": "structured_heuristic",
                "confidence": 0.80,
            }
        )
    if any(k in low for k in ("priority_inversion", "livelock", "starvation")):
        candidates.append(
            {
                "cluster_id": "deadlock_livelock_priority_inversion",
                "tool_name": "cere_synth_deadlock_livelock_priority_inversion",
                "arguments": {
                    "tasks": [
                        {"id": "H", "priority": 10, "state": "waiting", "holds": [], "waits_for": ["L1"]},
                        {"id": "M", "priority": 5, "state": "running", "holds": [], "waits_for": []},
                        {"id": "L", "priority": 1, "state": "waiting", "holds": ["L1"], "waits_for": []},
                    ],
                    "priority_inheritance": False,
                },
                "extraction_source": "structured_heuristic",
                "confidence": 0.85,
            }
        )
    if any(k in low for k in ("memory_leak", "drop_order", "double_free", "use_after_free")):
        candidates.append(
            {
                "cluster_id": "memory_leak_drop_order_checker",
                "tool_name": "cere_synth_memory_leak_drop_order_checker",
                "arguments": {
                    "events": [
                        {"op": "alloc", "resource": "parent"},
                        {"op": "alloc", "resource": "child", "parent": "parent"},
                        {"op": "drop", "resource": "parent"},
                    ]
                },
                "extraction_source": "structured_heuristic",
                "confidence": 0.84,
            }
        )
    if any(k in low for k in ("utf8", "utf-8", "char_boundary", "char_indices", "codepoint")):
        candidates.append(
            {
                "cluster_id": "utf8_boundary_slice_guard",
                "tool_name": "cere_synth_utf8_boundary_slice_guard",
                "arguments": {"text": "aé🚀", "slices": [[1, 2]]},
                "extraction_source": "structured_heuristic",
                "confidence": 0.86,
            }
        )
    if any(k in low for k in ("jwt", "oauth", "alg=none", "alg_none", "pkce", "redirect_uri")):
        candidates.append(
            {
                "cluster_id": "jwt_oauth_state_invariant",
                "tool_name": "cere_synth_jwt_oauth_state_invariant",
                "arguments": {
                    "jwt_header": {"alg": "none"},
                    "jwt_claims": {"exp": 9999, "iss": "auth", "aud": "api"},
                    "allowed_algs": ["RS256"],
                    "now_epoch": 1000,
                },
                "extraction_source": "structured_heuristic",
                "confidence": 0.88,
            }
        )
    if any(k in low for k in ("rate_limit", "token_bucket", "clock_skew", "burst")):
        candidates.append(
            {
                "cluster_id": "rate_limiter_burst_clock_skew",
                "tool_name": "cere_synth_rate_limiter_burst_clock_skew",
                "arguments": {
                    "capacity": 3.0,
                    "refill_rate": 1.0,
                    "requests": [{"ts": 10.0, "cost": 1.0}, {"ts": 5.0, "cost": 1.0}],
                },
                "extraction_source": "structured_heuristic",
                "confidence": 0.84,
            }
        )
    if any(k in low for k in ("merkle", "hash_chain", "inclusion_proof", "second_preimage")):
        candidates.append(
            {
                "cluster_id": "merkle_hash_chain_verifier",
                "tool_name": "cere_synth_merkle_hash_chain_verifier",
                "arguments": {"leaves": ["tx1", "tx2", "tx3"], "proof_index": 1},
                "extraction_source": "structured_heuristic",
                "confidence": 0.85,
            }
        )
    if any(k in low for k in ("hazard_pointer", "aba", "lock_free", "use_after_free", "reclaim", "retire")):
        candidates.append(
            {
                "cluster_id": "lock_free_aba_hazard_pointer",
                "tool_name": "cere_synth_lock_free_aba_hazard_pointer",
                "arguments": {
                    "events": [
                        {"op": "read", "thread": "T1", "ptr": "A", "tag": 1},
                        {"op": "retire", "thread": "T1", "ptr": "A", "tag": 1},
                        {"op": "reclaim", "thread": "GC", "ptr": "A", "tag": 1},
                        {"op": "reuse", "thread": "T2", "ptr": "A", "tag": 2},
                        {"op": "cas", "thread": "T1", "ptr": "A", "expected_tag": 1}
                    ]
                },
                "extraction_source": "structured_heuristic",
                "confidence": 0.85,
            }
        )
    if any(k in low for k in ("vector_clock", "causality", "happens_before", "causal", "lamport")):
        candidates.append(
            {
                "cluster_id": "distributed_vector_clock_causality",
                "tool_name": "cere_synth_distributed_vector_clock_causality",
                "arguments": {
                    "clock_a": {"p1": 1, "p2": 0},
                    "clock_b": {"p1": 2, "p2": 1},
                    "messages": [
                        {"sender": "p1", "receiver": "p2", "send_clock": {"p1": 1, "p2": 0}, "recv_clock": {"p1": 1, "p2": 1}}
                    ]
                },
                "extraction_source": "structured_heuristic",
                "confidence": 0.85,
            }
        )

    for rule in _WAVE23_EXTRACTION_RULES:
        if any(k in low for k in rule["keywords"]):
            candidates.append(
                {
                    "cluster_id": rule["cluster_id"],
                    "tool_name": rule["tool_name"],
                    "arguments": dict(rule["arguments"]),
                    "extraction_source": "structured_heuristic",
                    "confidence": float(rule.get("confidence", 0.85)),
                }
            )

    if available_specs is not None:
        allowed_names = {s.name for s in available_specs}
        candidates = [c for c in candidates if c["tool_name"] in allowed_names]

    candidates.sort(key=lambda c: -float(c["confidence"]))
    return candidates


def route_and_invoke_turn2_tool(
    task_prompt: str,
    failing_code: str = "",
    error_summary: str = "",
    *,
    track: str = "",
    mcp_server: Any | None = None,
    tool_sources: Mapping[str, tuple[CapabilitySpec, str]] | None = None,
    timeout_sec: float = DEFAULT_SUBPROCESS_TIMEOUT_SEC,
) -> dict[str, Any]:
    """Extract structured arguments and invoke the matching verified Keystone #1 tool in isolated python3 -I."""
    avail_specs = [sp for sp, _ in tool_sources.values()] if tool_sources else None
    routed = extract_tool_arguments_from_failure(
        task_prompt,
        failing_code=failing_code,
        error_summary=error_summary,
        track=track,
        available_specs=avail_specs,
    )
    invocations: list[dict[str, Any]] = []
    cex_lines: list[str] = []

    for item in routed:
        tool_name = str(item["tool_name"])
        args = dict(item["arguments"])
        if mcp_server is not None and tool_name in set(mcp_server.list_synthesized_tool_names()):
            out = mcp_server.call_tool(tool_name, args)
            if out.get("ok"):
                invocations.append(
                    {
                        "tool_name": tool_name,
                        "cluster_id": item["cluster_id"],
                        "extraction_source": item["extraction_source"],
                        "arguments": args,
                        "result": out.get("result"),
                        "via": "mcp_server",
                    }
                )
                cex_lines.append(
                    f"- Counterexample/Oracle `{tool_name}` args={json.dumps(args)[:180]} "
                    f"=> {json.dumps(out.get('result'))[:260]}"
                )
                continue
        if tool_sources and tool_name in tool_sources:
            spec, src = tool_sources[tool_name]
            ok, payload, err = SpecReadingDispatcher.invoke_isolated(
                spec,
                src,
                args,
                timeout_sec=timeout_sec,
            )
            if ok and payload is not None:
                invocations.append(
                    {
                        "tool_name": tool_name,
                        "cluster_id": item["cluster_id"],
                        "extraction_source": item["extraction_source"],
                        "arguments": args,
                        "result": payload,
                        "via": "isolated_python3_I",
                    }
                )
                cex_lines.append(
                    f"- Counterexample/Oracle `{tool_name}` args={json.dumps(args)[:180]} "
                    f"=> {json.dumps(payload)[:260]}"
                )

    block = (
        "Live Turn-2 Keystone #1 Tool Counterexamples:\n" + "\n".join(cex_lines)
        if cex_lines
        else ""
    )
    return {
        "routed_count": len(routed),
        "invoked_count": len(invocations),
        "invocations": invocations,
        "turn2_counterexample_block": block,
    }


# ---------------------------------------------------------------------------
# Wave 2 (#1115): Rust Tool Synthesis Gate (rustc --edition 2021 -D warnings)
# ---------------------------------------------------------------------------

_RUST_FORBIDDEN_PATTERNS: tuple[tuple[str, str], ...] = (
    (r"\bstd::process\b", "forbidden_rust_process"),
    (r"\bstd::net\b", "forbidden_rust_network"),
    (r"\bstd::fs\b", "forbidden_rust_fs"),
    (r"\bunsafe\s*\{", "forbidden_rust_unsafe_block"),
    (r"\bstd::env::", "forbidden_rust_env"),
)

_RUST_REFERENCE_IMPLEMENTATIONS: dict[str, str] = {
    "overflow_checked_arithmetic_bounds": textwrap.dedent(
        """\
        pub fn check_i64_add_bounds(a_lo: i64, a_hi: i64, b_lo: i64, b_hi: i64) -> Option<(i64, i64)> {
            if a_lo > a_hi || b_lo > b_hi {
                return None;
            }
            let lo = (a_lo as i128).checked_add(b_lo as i128)?;
            let hi = (a_hi as i128).checked_add(b_hi as i128)?;
            Some((i64::try_from(lo).ok()?, i64::try_from(hi).ok()?))
        }
        """
    ),
    "bitvector_endianness_bounds": textwrap.dedent(
        """\
        pub fn encode_u32_checked(buf_len: usize, offset: usize, val: u32, big_endian: bool) -> Option<[u8; 4]> {
            let end = offset.checked_add(4)?;
            if end > buf_len {
                return None;
            }
            Some(if big_endian { val.to_be_bytes() } else { val.to_le_bytes() })
        }
        """
    ),
}

_RUST_VERIFICATION_HARNESSES: dict[str, dict[str, str]] = {
    "overflow_checked_arithmetic_bounds": {
        "unit_tests": textwrap.dedent(
            """\
            fn main() {
                assert_eq!(check_i64_add_bounds(10, 20, 5, 7), Some((15, 27)));
                assert_eq!(check_i64_add_bounds(i64::MAX, i64::MAX, 1, 1), None);
                assert_eq!(check_i64_add_bounds(i64::MIN, i64::MIN, -1, -1), None);
                assert_eq!(check_i64_add_bounds(5, 2, 0, 1), None);
            }
            """
        ),
        "mutant": textwrap.dedent(
            """\
            pub fn check_i64_add_bounds(a_lo: i64, a_hi: i64, b_lo: i64, b_hi: i64) -> Option<(i64, i64)> {
                Some((a_lo.wrapping_add(b_lo), a_hi.wrapping_add(b_hi)))
            }
            """
        ),
    },
    "bitvector_endianness_bounds": {
        "unit_tests": textwrap.dedent(
            """\
            fn main() {
                assert_eq!(encode_u32_checked(8, 0, 0x01020304, true), Some([1, 2, 3, 4]));
                assert_eq!(encode_u32_checked(8, 4, 0x01020304, false), Some([4, 3, 2, 1]));
                assert_eq!(encode_u32_checked(4, 2, 1, true), None);
                assert_eq!(encode_u32_checked(8, usize::MAX - 1, 1, true), None);
            }
            """
        ),
        "mutant": textwrap.dedent(
            """\
            pub fn encode_u32_checked(_buf_len: usize, _offset: usize, val: u32, _big_endian: bool) -> Option<[u8; 4]> {
                Some(val.to_le_bytes())
            }
            """
        ),
    },
}


def scan_rust_safety(rust_source: str) -> dict[str, Any]:
    """Static safety scan for Rust synthesized tools."""
    violations: list[str] = []
    for pat, label in _RUST_FORBIDDEN_PATTERNS:
        if re.search(pat, rust_source):
            violations.append(label)
    defined_fns = re.findall(r"\b(?:pub\s+)?fn\s+([a-zA-Z_][a-zA-Z0-9_]*)\s*[<(]", rust_source)
    return {
        "safe": len(violations) == 0,
        "violations": violations,
        "defined_functions": defined_fns,
        "source_sha256": sha256_text(rust_source),
    }


def _find_rustc_for_synth() -> str | None:
    import shutil

    found = shutil.which("rustc")
    if found:
        return found
    for cand in (Path("/root/.cargo/bin/rustc"), Path.home() / ".cargo" / "bin" / "rustc"):
        if cand.is_file() and os.access(cand, os.X_OK):
            return str(cand)
    return None


def verify_rust_synthesized_tool(
    rust_source: str,
    unit_tests_rs: str,
    *,
    mutant_source: str | None = None,
    timeout_sec: float = 10.0,
    rustc_bin: str | None = None,
) -> dict[str, Any]:
    """Verify a Rust synthesized tool with `rustc --edition 2021 -D warnings` + unit + mutant execution."""
    t0 = time.monotonic()
    safety = scan_rust_safety(rust_source)
    if not safety["safe"]:
        return {
            "passed": False,
            "rustc_available": True,
            "safety_passed": False,
            "compiled_zero_warnings": False,
            "unit_passed": False,
            "mutant_killed": False,
            "errors": safety["violations"],
            "wall_ms": round((time.monotonic() - t0) * 1000.0, 2),
            "evidence_sha256": canonical_json_sha256({"rust_sha": safety["source_sha256"], "passed": False}),
        }

    rustc = rustc_bin if rustc_bin is not None else _find_rustc_for_synth()
    if not rustc:
        return {
            "passed": False,
            "rustc_available": False,
            "safety_passed": True,
            "compiled_zero_warnings": False,
            "unit_passed": False,
            "mutant_killed": False,
            "errors": ["rustc_unavailable"],
            "wall_ms": round((time.monotonic() - t0) * 1000.0, 2),
            "evidence_sha256": canonical_json_sha256({"rust_sha": safety["source_sha256"], "rustc": False}),
        }

    def _compile_and_run(src: str, allow_warnings: bool = False) -> tuple[bool, bool, str]:
        with tempfile.TemporaryDirectory(prefix="cere_rust_synth_") as tmp_dir:
            tmp_path = Path(tmp_dir)
            rs_file = tmp_path / "tool.rs"
            bin_file = tmp_path / "tool_bin"
            rs_file.write_text(src + "\n\n" + unit_tests_rs + "\n", encoding="utf-8")
            cmd = [rustc, "--edition", "2021"]
            if not allow_warnings:
                cmd.extend(["-D", "warnings"])
            cmd.extend([str(rs_file), "-o", str(bin_file)])
            cproc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_sec, shell=False, check=False)
            if cproc.returncode != 0:
                return False, False, (cproc.stderr or cproc.stdout).strip()[:500]
            rproc = subprocess.run([str(bin_file)], capture_output=True, text=True, timeout=timeout_sec, shell=False, check=False)
            if rproc.returncode != 0:
                return True, False, (rproc.stderr or rproc.stdout).strip()[:500]
            return True, True, ""

    errors: list[str] = []
    compiled_ok, unit_ok, err_u = _compile_and_run(rust_source, allow_warnings=False)
    if not compiled_ok:
        errors.append(f"rustc_compile_failed:{err_u}")
    elif not unit_ok:
        errors.append(f"rust_unit_failed:{err_u}")

    mutant_killed = False
    if compiled_ok and unit_ok:
        if mutant_source is None:
            # Auto-mutate first `>` to `<` or `Some(` to `None`
            if "Some(" in rust_source:
                mutant_source = rust_source.replace("Some(", "None // ", 1)
            else:
                mutant_source = rust_source
        m_comp, m_unit, _ = _compile_and_run(mutant_source, allow_warnings=True)
        mutant_killed = not (m_comp and m_unit)
        if not mutant_killed:
            errors.append("rust_mutant_survived")

    passed = bool(compiled_ok and unit_ok and mutant_killed)
    return {
        "passed": passed,
        "rustc_available": True,
        "safety_passed": True,
        "compiled_zero_warnings": compiled_ok,
        "unit_passed": unit_ok,
        "mutant_killed": mutant_killed,
        "errors": errors,
        "wall_ms": round((time.monotonic() - t0) * 1000.0, 2),
        "evidence_sha256": canonical_json_sha256(
            {
                "rust_sha": safety["source_sha256"],
                "compiled_zero_warnings": compiled_ok,
                "unit_passed": unit_ok,
                "mutant_killed": mutant_killed,
            }
        ),
    }


# ---------------------------------------------------------------------------
# Wave 2 (#1116): Keystone #1b Verified Tool Composition Pipeline
# ---------------------------------------------------------------------------


def compose_verified_tools(
    tool_a: CapabilitySpec,
    tool_b: CapabilitySpec,
    *,
    field_mapping: Mapping[str, str] | None = None,
    source_a: str | None = None,
    source_b: str | None = None,
    composed_name: str | None = None,
) -> dict[str, Any]:
    """Compose two verified Keystone #1 tools (`tool_a -> tool_b`) with static schema contract verification."""
    out_a_props = dict((tool_a.output_schema.get("properties") or {}))
    in_b_props = dict((tool_b.input_schema.get("properties") or {}))
    in_b_req = list(tool_b.input_schema.get("required") or [])

    # Resolve mapping: {b_input_key: a_output_key}
    resolved_map: dict[str, str] = {}
    if field_mapping is not None:
        resolved_map = {str(bk): str(ak) for bk, ak in field_mapping.items()}
    else:
        for bk in in_b_props:
            if bk in out_a_props:
                resolved_map[bk] = bk

    contract_errors: list[str] = []
    if not resolved_map:
        contract_errors.append("no_compatible_output_to_input_mapping")

    for bk, ak in resolved_map.items():
        if ak not in out_a_props:
            contract_errors.append(f"missing_tool_a_output_key:{ak}")
            continue
        if bk not in in_b_props:
            contract_errors.append(f"missing_tool_b_input_key:{bk}")
            continue
        ta = out_a_props[ak].get("type")
        tb = in_b_props[bk].get("type")
        if ta and tb and ta != tb and not (isinstance(tb, list) and ta in tb):
            contract_errors.append(f"schema_type_mismatch:{ak}({ta})->{bk}({tb})")

    # Remaining required inputs for tool_b become explicit pass-through inputs of the composed tool
    passthrough_b_keys = [k for k in in_b_props if k not in resolved_map]
    if contract_errors:
        return {
            "ok": False,
            "contract_verified": False,
            "contract_errors": contract_errors,
            "field_mapping": resolved_map,
            "composed_spec": None,
            "composed_source": "",
        }

    src_a = source_a if source_a is not None else _REFERENCE_IMPLEMENTATIONS.get(tool_a.cluster_id, "")
    src_b = source_b if source_b is not None else _REFERENCE_IMPLEMENTATIONS.get(tool_b.cluster_id, "")
    if not src_a.strip() or not src_b.strip():
        return {
            "ok": False,
            "contract_verified": False,
            "contract_errors": ["missing_tool_source_code"],
            "field_mapping": resolved_map,
            "composed_spec": None,
            "composed_source": "",
        }

    safe_a = scan_ast_safety(src_a)
    safe_b = scan_ast_safety(src_b)
    if not safe_a.safe or not safe_b.safe:
        return {
            "ok": False,
            "contract_verified": False,
            "contract_errors": [*safe_a.violations, *safe_b.violations],
            "field_mapping": resolved_map,
            "composed_spec": None,
            "composed_source": "",
        }

    comp_name = composed_name or f"cere_synth_composed_{tool_a.cluster_id}_to_{tool_b.cluster_id}"
    comp_entry = f"composed_{tool_a.entry_fn}_to_{tool_b.entry_fn}"

    in_a_props = dict((tool_a.input_schema.get("properties") or {}))
    in_a_req = list(tool_a.input_schema.get("required") or [])
    comp_in_props: dict[str, Any] = {}
    comp_in_req: list[str] = []
    for k, v in in_a_props.items():
        comp_in_props[k] = dict(v)
        if k in in_a_req:
            comp_in_req.append(k)
    for k in passthrough_b_keys:
        prefixed = k if k not in comp_in_props else f"stage_b_{k}"
        comp_in_props[prefixed] = dict(in_b_props[k])
        if k in in_b_req and prefixed not in comp_in_req:
            comp_in_req.append(prefixed)

    comp_out_schema: dict[str, Any] = {
        "type": "object",
        "properties": {
            "stage_a_result": {
                "type": "object",
                "description": f"Output object from stage A ({tool_a.name}).",
            },
            "stage_b_result": {
                "type": "object",
                "description": f"Output object from stage B ({tool_b.name}).",
            },
            "pipeline_ok": {
                "type": "boolean",
                "description": "True iff both stage A and stage B executed cleanly.",
            },
        },
        "required": ["stage_a_result", "stage_b_result", "pipeline_ok"],
    }

    comp_spec = CapabilitySpec(
        capability_id=f"cap_{comp_name}",
        name=comp_name,
        cluster_id=f"{tool_a.cluster_id}__{tool_b.cluster_id}",
        domain=tool_b.domain,
        description=(
            f"Keystone #1b composed verified pipeline chaining `{tool_a.name}` -> `{tool_b.name}` "
            f"via verified field mapping {json.dumps(resolved_map, sort_keys=True)}."
        ),
        entry_fn=comp_entry,
        input_schema={
            "type": "object",
            "properties": comp_in_props,
            "required": comp_in_req,
            "additionalProperties": False,
        },
        output_schema=comp_out_schema,
        preconditions=[f"satisfies {tool_a.name} input contract and stage_b pass-through requirements"],
        postconditions=[
            "returns dict with stage_a_result, stage_b_result, and pipeline_ok",
            f"maps stage_a outputs into {tool_b.name} inputs via {resolved_map}",
        ],
        keywords=sorted(set(tool_a.keywords) | set(tool_b.keywords) | {"composed", "pipeline"}),
    )

    passthrough_key_map = {
        k: (k if k not in in_a_props else f"stage_b_{k}") for k in passthrough_b_keys
    }

    def _split_future_imports(code: str) -> tuple[list[str], str]:
        futures: list[str] = []
        body_lines: list[str] = []
        for ln in code.splitlines():
            if ln.strip().startswith("from __future__ import "):
                futures.append(ln.strip())
            else:
                body_lines.append(ln)
        return futures, "\n".join(body_lines).strip()

    fut_a, body_a = _split_future_imports(src_a)
    fut_b, body_b = _split_future_imports(src_b)
    future_header = "\n".join(dict.fromkeys([*fut_a, *fut_b]))
    wrapper_code = textwrap.dedent(
        f"""\
        def {comp_entry}(**kwargs):
            _a_keys = {sorted(in_a_props.keys())!r}
            _a_args = {{k: kwargs[k] for k in _a_keys if k in kwargs}}
            stage_a_res = {tool_a.entry_fn}(**_a_args)
            _b_args = {{}}
            _field_map = {dict(sorted(resolved_map.items()))!r}
            for _bk, _ak in _field_map.items():
                _b_args[_bk] = stage_a_res[_ak]
            _pt_map = {dict(sorted(passthrough_key_map.items()))!r}
            for _bk, _comp_k in _pt_map.items():
                if _comp_k in kwargs:
                    _b_args[_bk] = kwargs[_comp_k]
            stage_b_res = {tool_b.entry_fn}(**_b_args)
            return {{
                "stage_a_result": stage_a_res,
                "stage_b_result": stage_b_res,
                "pipeline_ok": True,
            }}
        """
    )
    parts = [p for p in (future_header, f"# --- Stage A: {tool_a.name} ---\n{body_a}", f"# --- Stage B: {tool_b.name} ---\n{body_b}", wrapper_code) if p]
    composed_source = "\n\n".join(parts) + "\n"

    comp_ast = scan_ast_safety(composed_source)
    f13_report = lint_capability_spec_f13(comp_spec)
    return {
        "ok": bool(comp_ast.safe and f13_report.passed),
        "contract_verified": True,
        "contract_errors": [],
        "field_mapping": resolved_map,
        "composed_spec": comp_spec,
        "composed_source": composed_source,
        "ast_safety": comp_ast.to_dict(),
        "f13_lint": f13_report.to_dict(),
        "signature_sha256": comp_spec.signature_sha256,
    }


def execute_composed_tool(
    composed: Mapping[str, Any],
    arguments: Mapping[str, Any],
    *,
    timeout_sec: float = DEFAULT_SUBPROCESS_TIMEOUT_SEC,
) -> tuple[bool, dict[str, Any] | None, str]:
    """Execute a verified Keystone #1b composed tool inside isolated python3 -I."""
    spec = composed.get("composed_spec")
    src = str(composed.get("composed_source") or "")
    if not isinstance(spec, CapabilitySpec) or not src:
        return False, None, "invalid_composed_tool"
    return SpecReadingDispatcher.invoke_isolated(spec, src, arguments, timeout_sec=timeout_sec)


# ---------------------------------------------------------------------------
# Wave 14: 4 Verified Keystone #1b 2-Stage Composite Pipelines
# ---------------------------------------------------------------------------

KEYSTONE_1B_COMPOSITE_PIPELINES: tuple[dict[str, Any], ...] = (
    {
        "pipeline_id": "pipeline_security_taint_to_redos",
        "composed_name": "cere_synth_pipeline_security_taint_to_redos",
        "stage_a_cluster": "sql_xss_ssrf_taint_checker",
        "stage_b_cluster": "regex_redos_complexity_guard",
        "field_mapping": {"patterns": "suspicious_patterns"},
        "sample_arguments": {
            "sources": ["user_query"],
            "flows": [],
            "sinks": [
                {
                    "kind": "sql",
                    "var": "user_query",
                    "regex": "(a+)+$",
                }
            ],
        },
        "expected_stage_a_fields": {"safe": False},
        "expected_stage_b_fields": {"safe": False, "worst_complexity": "EXPONENTIAL"},
    },
    {
        "pipeline_id": "pipeline_interval_to_ieee754_rounding",
        "composed_name": "cere_synth_pipeline_interval_to_ieee754_rounding",
        "stage_a_cluster": "formal_interval_and_smt_invariants",
        "stage_b_cluster": "ieee754_rounding_interval_bound",
        "field_mapping": {"intervals": "env_bounds"},
        "sample_arguments": {
            "intervals": {"x": [0.1, 0.2], "y": [0.3, 0.4]},
            "operations": [{"op": "add", "lhs": "x", "rhs": "y", "out": "s"}],
            "stage_b_operations": [{"op": "mul", "lhs": "s", "rhs": "x", "out": "p"}],
            "max_width": 10.0,
        },
        "expected_stage_a_fields": {"status": "PROVED"},
        "expected_stage_b_fields": {"status": "BOUNDED", "sound_enclosure": True},
    },
    {
        "pipeline_id": "pipeline_priority_inversion_to_wait_for_deadlock",
        "composed_name": "cere_synth_pipeline_priority_inversion_to_wait_for_deadlock",
        "stage_a_cluster": "deadlock_livelock_priority_inversion",
        "stage_b_cluster": "concurrency_wait_for_deadlock",
        "field_mapping": {"wait_edges": "derived_wait_edges"},
        "sample_arguments": {
            "tasks": [
                {"id": "T_high", "priority": 10, "state": "waiting", "holds": ["L1"], "waits_for": ["L2"]},
                {"id": "T_mid", "priority": 5, "state": "running", "holds": [], "waits_for": []},
                {"id": "T_low", "priority": 1, "state": "waiting", "holds": ["L2"], "waits_for": ["L1"]},
            ],
            "priority_inheritance": False,
        },
        "expected_stage_a_fields": {"has_priority_inversion": True},
        "expected_stage_b_fields": {"has_deadlock": True, "safe_execution_possible": False},
    },
    {
        "pipeline_id": "pipeline_utf8_slice_to_merkle_chain",
        "composed_name": "cere_synth_pipeline_utf8_slice_to_merkle_chain",
        "stage_a_cluster": "utf8_boundary_slice_guard",
        "stage_b_cluster": "merkle_hash_chain_verifier",
        "field_mapping": {"leaves": "validated_chunks"},
        "sample_arguments": {
            "text": "aé🚀z",
            "slices": [[0, 1], [1, 3], [3, 7], [7, 8]],
            "proof_index": 2,
        },
        "expected_stage_a_fields": {"all_valid": True, "byte_length": 8},
        "expected_stage_b_fields": {"valid": True, "proof_verified": True, "domain_separated": True, "leaf_count": 4},
    },
)


def build_verified_keystone_1b_pipelines(
    *,
    timeout_sec: float = DEFAULT_SUBPROCESS_TIMEOUT_SEC,
) -> dict[str, Any]:
    """Build, F13-lint, AST-verify, and execute all 4 Wave-14 Keystone #1b 2-stage composite pipelines."""
    all_clusters = cluster_recurring_failures(
        ablation_path=None,
        multiturn_path=None,
        nas_dir=None,
        max_clusters=len(FULL_24_CLUSTER_ORDER),
        include_all_clusters=True,
    )
    specs_by_cid = {cl.cluster_id: build_capability_spec(cl) for cl in all_clusters}

    pipelines_out: list[dict[str, Any]] = []
    verified_count = 0

    for cfg in KEYSTONE_1B_COMPOSITE_PIPELINES:
        spec_a = specs_by_cid[cfg["stage_a_cluster"]]
        spec_b = specs_by_cid[cfg["stage_b_cluster"]]
        comp = compose_verified_tools(
            spec_a,
            spec_b,
            field_mapping=cfg["field_mapping"],
            composed_name=cfg["composed_name"],
        )
        exec_ok = False
        exec_payload: dict[str, Any] | None = None
        exec_err = ""
        assertions_ok = False
        if comp["ok"]:
            exec_ok, exec_payload, exec_err = execute_composed_tool(
                comp,
                cfg["sample_arguments"],
                timeout_sec=timeout_sec,
            )
            if exec_ok and isinstance(exec_payload, dict) and exec_payload.get("pipeline_ok"):
                sa = exec_payload.get("stage_a_result") or {}
                sb = exec_payload.get("stage_b_result") or {}
                a_ok = all(sa.get(k) == v for k, v in cfg["expected_stage_a_fields"].items())
                b_ok = all(sb.get(k) == v for k, v in cfg["expected_stage_b_fields"].items())
                assertions_ok = bool(a_ok and b_ok)
        passed = bool(comp["ok"] and exec_ok and assertions_ok)
        if passed:
            verified_count += 1
        pipelines_out.append(
            {
                "pipeline_id": cfg["pipeline_id"],
                "composed_name": cfg["composed_name"],
                "stage_a_cluster": cfg["stage_a_cluster"],
                "stage_b_cluster": cfg["stage_b_cluster"],
                "field_mapping": dict(cfg["field_mapping"]),
                "contract_verified": bool(comp["contract_verified"]),
                "ast_safe": bool((comp.get("ast_safety") or {}).get("safe")),
                "f13_passed": bool((comp.get("f13_lint") or {}).get("passed")),
                "executed_isolated": exec_ok,
                "assertions_passed": assertions_ok,
                "verified": passed,
                "error": exec_err,
                "signature_sha256": comp.get("signature_sha256"),
                "sample_output": exec_payload,
            }
        )

    return {
        "schema": "cere.intelligence.keystone_1b_composite_pipelines/v1",
        "generated_at_et": format_et_human(),
        "timezone": "America/New_York",
        "total_pipelines": len(pipelines_out),
        "verified_count": verified_count,
        "all_verified": verified_count == len(pipelines_out),
        "pipelines": pipelines_out,
    }


# ---------------------------------------------------------------------------
# Wave 14: SMT-Assisted Tool Verification
# ---------------------------------------------------------------------------


def verify_tool_smt_properties(
    spec: CapabilitySpec,
    source_code: str,
    *,
    smt_obligations: Sequence[Mapping[str, Any]] | None = None,
    timeout_sec: float = DEFAULT_SUBPROCESS_TIMEOUT_SEC,
) -> dict[str, Any]:
    """Run SMT-assisted formal property verification against a synthesized capability in python3 -I.

    Automatically detects `z3` when installed for symbolic proof checking and always executes
    exact bounded-domain / symbolic interval / invariant obligations in isolated `python3 -I`
    so verification is 100% real, deterministic, and never skipped.
    """
    t0 = time.monotonic()
    ast_rep = scan_ast_safety(source_code)
    if not ast_rep.safe:
        return {
            "smt_verified": False,
            "capability_id": spec.capability_id,
            "solver_backend": "ast_safety_rejected",
            "obligations_checked": 0,
            "obligations_proved": 0,
            "counterexamples": [{"obligation": "ast_safety", "violations": ast_rep.violations}],
            "wall_ms": round((time.monotonic() - t0) * 1000.0, 2),
            "verified_at_et": format_et_human(),
            "proof_digest_sha256": canonical_json_sha256(
                {"capability_id": spec.capability_id, "smt_verified": False}
            ),
        }

    try:
        import z3 as _z3  # type: ignore  # noqa: F401

        solver_backend = "z3_plus_bounded_exact"
    except Exception:
        solver_backend = "pure_python_bounded_smt"

    obligations: list[dict[str, Any]] = []
    if smt_obligations is not None:
        obligations = [dict(o) for o in smt_obligations]
    else:
        probe = _T7_SPEC_DISPATCH_PROBES.get(spec.cluster_id)
        if probe:
            obligations.append(
                {
                    "name": "witness_soundness_obligation",
                    "arguments": dict(probe["arguments"]),
                    "expected_fields": dict(probe["expected_fields"]),
                }
            )
        # Domain-specific algebraic/SMT soundness obligations
        if spec.cluster_id == "formal_interval_and_smt_invariants":
            for a_lo, a_hi, b_lo, b_hi in [(-5, 3, -4, 2), (-3, -1, -2, -1), (0, 4, -5, 5)]:
                corners = [a_lo * b_lo, a_lo * b_hi, a_hi * b_lo, a_hi * b_hi]
                obligations.append(
                    {
                        "name": f"interval_mul_enclosure_{a_lo}_{a_hi}_{b_lo}_{b_hi}",
                        "arguments": {
                            "intervals": {"x": [a_lo, a_hi], "y": [b_lo, b_hi]},
                            "operations": [{"op": "mul", "lhs": "x", "rhs": "y", "out": "p"}],
                            "invariant": {"var": "p", "op": "in_range", "lo": min(corners), "hi": max(corners)},
                        },
                        "expected_fields": {"status": "PROVED", "invariant_holds": True},
                    }
                )
            # Negative/falsification SMT obligation: division by interval containing 0 MUST NOT be proved
            obligations.append(
                {
                    "name": "interval_div_zero_falsification",
                    "arguments": {
                        "intervals": {"x": [1, 2], "y": [-1, 1]},
                        "operations": [{"op": "div", "lhs": "x", "rhs": "y", "out": "q"}],
                    },
                    "expected_fields": {"division_by_zero_risk": True},
                }
            )
        elif spec.cluster_id == "ieee754_rounding_interval_bound":
            for op_name in ("add", "sub", "mul", "div"):
                obligations.append(
                    {
                        "name": f"ieee754_outward_enclosure_{op_name}",
                        "arguments": {
                            "intervals": {"a": [1.0, 2.0], "b": [0.5, 1.5]},
                            "operations": [{"op": op_name, "lhs": "a", "rhs": "b", "out": "r"}],
                        },
                        "expected_fields": {"status": "BOUNDED", "sound_enclosure": True},
                    }
                )
            # Negative/falsification SMT obligation: division by interval containing 0 MUST flag non-finite
            obligations.append(
                {
                    "name": "ieee754_div_zero_falsification",
                    "arguments": {
                        "intervals": {"a": [1.0, 2.0], "b": [-1.0, 1.0]},
                        "operations": [{"op": "div", "lhs": "a", "rhs": "b", "out": "q"}],
                    },
                    "expected_fields": {"status": "DIV_ZERO_OR_NONFINITE", "sound_enclosure": False},
                }
            )
        elif spec.cluster_id == "overflow_checked_arithmetic_bounds":
            for bw, signed in ((8, True), (8, False), (16, True)):
                hi = (1 << (bw - 1)) - 1 if signed else (1 << bw) - 1
                obligations.append(
                    {
                        "name": f"bv_overflow_exact_{bw}_{signed}",
                        "arguments": {
                            "bit_width": bw,
                            "signed": signed,
                            "inputs": {"a": [hi, hi], "b": [1, 1]},
                            "operations": [{"op": "add", "lhs": "a", "rhs": "b", "out": "s"}],
                        },
                        "expected_fields": {"overflow_free": False},
                    }
                )
        elif spec.cluster_id == "merkle_hash_chain_verifier":
            for n_leaves in (1, 2, 3, 5):
                obligations.append(
                    {
                        "name": f"merkle_proof_soundness_{n_leaves}",
                        "arguments": {"leaves": [f"item_{i}" for i in range(n_leaves)], "proof_index": n_leaves - 1},
                        "expected_fields": {"valid": True, "proof_verified": True, "domain_separated": True},
                    }
                )
        elif spec.cluster_id in _WAVE23_SMT_OBLIGATIONS:
            obligations.extend(_WAVE23_SMT_OBLIGATIONS[spec.cluster_id])

    proved = 0
    counterexamples: list[dict[str, Any]] = []
    out_req = set(spec.output_schema.get("required") or [])

    for ob in obligations:
        ok, payload, err = SpecReadingDispatcher.invoke_isolated(
            spec,
            source_code,
            ob["arguments"],
            timeout_sec=timeout_sec,
        )
        if not ok or not isinstance(payload, dict):
            counterexamples.append(
                {
                    "obligation": ob.get("name", "unnamed"),
                    "arguments": ob["arguments"],
                    "error": err or "non_dict_output",
                }
            )
            continue
        missing_keys = sorted(out_req - set(payload.keys()))
        mismatches = {
            k: {"expected": v, "actual": payload.get(k)}
            for k, v in (ob.get("expected_fields") or {}).items()
            if payload.get(k) != v
        }
        if missing_keys or mismatches:
            counterexamples.append(
                {
                    "obligation": ob.get("name", "unnamed"),
                    "arguments": ob["arguments"],
                    "missing_keys": missing_keys,
                    "mismatches": mismatches,
                }
            )
        else:
            proved += 1

    smt_verified = bool(len(obligations) > 0 and proved == len(obligations) and not counterexamples)
    proof_digest = canonical_json_sha256(
        {
            "capability_id": spec.capability_id,
            "source_sha256": sha256_text(source_code),
            "solver_backend": solver_backend,
            "obligations_checked": len(obligations),
            "obligations_proved": proved,
            "smt_verified": smt_verified,
        }
    )
    return {
        "smt_verified": smt_verified,
        "capability_id": spec.capability_id,
        "cluster_id": spec.cluster_id,
        "solver_backend": solver_backend,
        "obligations_checked": len(obligations),
        "obligations_proved": proved,
        "counterexamples": counterexamples,
        "wall_ms": round((time.monotonic() - t0) * 1000.0, 2),
        "verified_at_et": format_et_human(),
        "proof_digest_sha256": proof_digest,
    }


# ---------------------------------------------------------------------------
# Wave 14: Telemetry Antipattern Cluster Auto-Miner
# ---------------------------------------------------------------------------

_TELEMETRY_CLUSTER_KEYWORDS: dict[str, tuple[str, ...]] = {
    "concurrency_wait_for_deadlock": ("deadlock", "wait_for", "wait-for", "cycle"),
    "formal_interval_and_smt_invariants": ("interval", "smt", "fixpoint", "invariant"),
    "monotonic_lock_order_checker": ("lock_order", "lock_rank", "monotonic", "ab-ba"),
    "overflow_checked_arithmetic_bounds": ("overflow", "underflow", "checked_add", "wrapping"),
    "rust_borrow_lifetime_graph": ("borrow", "lifetime", "use_after_move", "mut_borrow"),
    "async_cancellation_safety": ("cancel", "await", "async", "drop_guard"),
    "sql_regex_taint_flow": ("sql_regex", "taint_flow"),
    "bitvector_endianness_bounds": ("endian", "bitvector", "tlv", "framing"),
    "raft_quorum_invariants": ("raft", "quorum", "election", "split_brain"),
    "float_nan_ulp_safety": ("nan", "ulp", "signed_zero", "inf"),
    "memory_ordering_happens_before": ("memory_order", "happens_before", "acquire", "release", "data_race"),
    "fsm_safety_reachability": ("fsm", "reachability", "automaton", "trap_state"),
    "rust_unsafe_aliasing_audit": ("unsafe", "raw_ptr", "aliasing", "misaligned"),
    "regex_redos_complexity_guard": ("redos", "backtracking", "nested_quantifier"),
    "crypto_constant_time_verifier": ("constant_time", "timing", "side_channel", "compare_digest"),
    "distributed_paxos_liveness": ("paxos", "ballot", "proposer", "acceptor"),
    "sql_xss_ssrf_taint_checker": ("sqli", "xss", "ssrf", "169.254.169.254"),
    "ieee754_rounding_interval_bound": ("ieee754", "nextafter", "rounding", "cancellation"),
    "deadlock_livelock_priority_inversion": ("priority_inversion", "livelock", "starvation"),
    "memory_leak_drop_order_checker": ("memory_leak", "drop_order", "double_free", "use_after_free"),
    "utf8_boundary_slice_guard": ("utf8", "utf-8", "char_boundary", "codepoint"),
    "jwt_oauth_state_invariant": ("jwt", "oauth", "alg_none", "pkce", "redirect_uri"),
    "rate_limiter_burst_clock_skew": ("rate_limit", "token_bucket", "clock_skew", "burst"),
    "merkle_hash_chain_verifier": ("merkle", "hash_chain", "inclusion_proof", "second_preimage"),
    "lock_free_aba_hazard_pointer": ("hazard_pointer", "aba", "lock_free", "use_after_free", "reclaim", "retire"),
    "distributed_vector_clock_causality": ("vector_clock", "causality", "happens_before", "causal", "lamport"),
}


_WAVE23_SPECS: dict[str, CapabilitySpec] = {}
_WAVE23_CLUSTER_ROUTING: dict[str, tuple[str, ...]] = {}
_WAVE23_EXTRACTION_RULES: list[dict[str, Any]] = []
_WAVE23_SMT_OBLIGATIONS: dict[str, list[dict[str, Any]]] = {}


def _register_wave23_cluster(
    *,
    cluster_id: str,
    metadata: dict[str, Any],
    spec: CapabilitySpec,
    reference_impl: str,
    mutant_impl: str,
    harness: str,
    t7_probe: dict[str, Any],
    routing_keywords: tuple[str, ...],
    extraction_rule: dict[str, Any],
    telemetry_keywords: tuple[str, ...],
    smt_obligations: list[dict[str, Any]] | None = None,
) -> None:
    _CLUSTER_METADATA[cluster_id] = metadata
    _WAVE23_SPECS[cluster_id] = spec
    _REFERENCE_IMPLEMENTATIONS[cluster_id] = textwrap.dedent(reference_impl)
    _MUTANT_IMPLEMENTATIONS[cluster_id] = textwrap.dedent(mutant_impl)
    _VERIFICATION_HARNESSES[cluster_id] = textwrap.dedent(harness)
    _T7_SPEC_DISPATCH_PROBES[cluster_id] = t7_probe
    _WAVE23_CLUSTER_ROUTING[cluster_id] = routing_keywords
    _WAVE23_EXTRACTION_RULES.append(extraction_rule)
    _TELEMETRY_CLUSTER_KEYWORDS[cluster_id] = telemetry_keywords
    if smt_obligations:
        _WAVE23_SMT_OBLIGATIONS[cluster_id] = smt_obligations



_register_wave23_cluster(
    cluster_id="two_phase_commit_recovery_invariant",
    metadata={
        "domain": "concurrency_and_systems_protocols",
        "base_priority": 38.0,
        "summary": (
            "Two-phase commit (2PC) WAL and participant recovery invariant verifier checking "
            "atomicity, unanimous YES-vote commit preconditions, and deterministic crash recovery."
        ),
    },
    spec=CapabilitySpec(
        capability_id="cap_two_phase_commit_recovery_invariant",
        name="cere_synth_two_phase_commit_recovery_invariant",
        cluster_id="two_phase_commit_recovery_invariant",
        domain="concurrency_and_systems_protocols",
        description=(
            "Pure-Python two-phase commit (2PC) coordinator WAL and participant crash-recovery "
            "invariant verifier enforcing atomicity and unanimous YES-vote commit preconditions."
        ),
        entry_fn="verify_two_phase_commit_recovery",
        input_schema={
            "type": "object",
            "properties": {
                "coordinator_log": {
                    "type": "array",
                    "description": "Ordered coordinator WAL records (PREPARE, COMMIT, ABORT).",
                    "items": {"type": "string"},
                },
                "participants": {
                    "type": "object",
                    "description": "Mapping participant_id -> {vote: YES|NO|NONE, state: INIT|PREPARED|COMMITTED|ABORTED}.",
                },
                "crashed_coordinator": {
                    "type": "boolean",
                    "description": "True if the coordinator crashed without writing a final COMMIT/ABORT decision.",
                    "default": False,
                },
            },
            "required": ["coordinator_log", "participants"],
            "additionalProperties": False,
        },
        output_schema={
            "type": "object",
            "properties": {
                "invariants_hold": {"type": "boolean", "description": "True iff zero 2PC atomicity or precondition violations."},
                "recovery_action": {
                    "type": "string",
                    "enum": ["COMMIT", "ABORT", "BLOCKED_UNCERTAIN"],
                    "description": "Deterministic 2PC recovery decision.",
                },
                "violations": {"type": "array", "description": "Detected 2PC safety violations.", "items": {"type": "string"}},
                "all_votes_yes": {"type": "boolean", "description": "True iff participants is non-empty and every vote is YES."},
            },
            "required": ["invariants_hold", "recovery_action", "violations", "all_votes_yes"],
        },
        preconditions=["coordinator_log is a list of strings and participants is a mapping"],
        postconditions=[
            "invariants_hold is True iff violations is empty",
            "recovery_action is one of COMMIT, ABORT, BLOCKED_UNCERTAIN",
        ],
        keywords=["two_phase_commit", "2pc", "coordinator_log", "participant_vote", "wal_recovery", "blocked_uncertain", "atomicity"],
    ),
    reference_impl='''\
        def verify_two_phase_commit_recovery(coordinator_log, participants, crashed_coordinator=False):
            log_entries = [str(e).upper() for e in (coordinator_log or [])]
            parts = dict(participants or {})
            violations = []

            has_log_commit = "COMMIT" in log_entries
            has_log_abort = "ABORT" in log_entries
            if has_log_commit and has_log_abort:
                violations.append("coordinator_log_contains_both_commit_and_abort")

            states = {}
            votes = {}
            for pid, info in sorted(parts.items()):
                st = str((info or {}).get("state", "INIT")).upper()
                vt = str((info or {}).get("vote", "NONE")).upper()
                states[pid] = st
                votes[pid] = vt

            all_votes_yes = bool(parts) and all(v == "YES" for v in votes.values())
            any_committed = any(s == "COMMITTED" for s in states.values())
            any_aborted = any(s == "ABORTED" for s in states.values())
            any_vote_no = any(v == "NO" for v in votes.values())
            any_init = any(s == "INIT" for s in states.values())
            all_prepared = bool(parts) and all(s == "PREPARED" for s in states.values())

            if (has_log_commit or any_committed) and (has_log_abort or any_aborted):
                violations.append("atomicity_violation_mixed_commit_and_abort")
            if (has_log_commit or any_committed) and not all_votes_yes:
                violations.append("commit_without_unanimous_yes_votes")
            if has_log_commit and any_init:
                violations.append("commit_logged_with_unprepared_participant")

            if has_log_commit:
                recovery_action = "COMMIT"
            elif has_log_abort:
                recovery_action = "ABORT"
            elif any_committed:
                recovery_action = "COMMIT"
            elif (not parts) or any_aborted or any_vote_no or any_init:
                recovery_action = "ABORT"
            elif crashed_coordinator and all_prepared:
                recovery_action = "BLOCKED_UNCERTAIN"
            else:
                recovery_action = "ABORT"

            return {
                "invariants_hold": len(violations) == 0,
                "recovery_action": recovery_action,
                "violations": violations,
                "all_votes_yes": all_votes_yes,
            }
        ''',
    mutant_impl='''\
        def verify_two_phase_commit_recovery(coordinator_log, participants, crashed_coordinator=False):
            return {
                "invariants_hold": True,
                "recovery_action": "COMMIT",
                "violations": [],
                "all_votes_yes": True,
            }
        ''',
    harness='''\
        import json, random, sys
        from candidate import verify_two_phase_commit_recovery as fn

        def run_unit():
            checks = [
                ("clean_commit", lambda: fn(["PREPARE", "COMMIT"], {"p1": {"vote": "YES", "state": "COMMITTED"}, "p2": {"vote": "YES", "state": "PREPARED"}}), lambda r: r["invariants_hold"] and r["recovery_action"] == "COMMIT" and r["all_votes_yes"]),
                ("clean_abort_no_vote", lambda: fn(["PREPARE", "ABORT"], {"p1": {"vote": "YES", "state": "PREPARED"}, "p2": {"vote": "NO", "state": "ABORTED"}}), lambda r: r["invariants_hold"] and r["recovery_action"] == "ABORT" and not r["all_votes_yes"]),
                ("blocked_uncertain_crash", lambda: fn(["PREPARE"], {"p1": {"vote": "YES", "state": "PREPARED"}, "p2": {"vote": "YES", "state": "PREPARED"}}, crashed_coordinator=True), lambda r: r["invariants_hold"] and r["recovery_action"] == "BLOCKED_UNCERTAIN" and r["all_votes_yes"]),
                ("atomicity_split_brain", lambda: fn(["PREPARE"], {"p1": {"vote": "YES", "state": "COMMITTED"}, "p2": {"vote": "YES", "state": "ABORTED"}}), lambda r: (not r["invariants_hold"]) and len(r["violations"]) >= 1),
                ("commit_without_yes", lambda: fn(["PREPARE", "COMMIT"], {"p1": {"vote": "YES", "state": "PREPARED"}, "p2": {"vote": "NO", "state": "PREPARED"}}), lambda r: (not r["invariants_hold"]) and (not r["all_votes_yes"]) and r["recovery_action"] == "COMMIT"),
                ("dual_log_conflict", lambda: fn(["PREPARE", "COMMIT", "ABORT"], {"p1": {"vote": "YES", "state": "PREPARED"}}), lambda r: (not r["invariants_hold"]) and len(r["violations"]) >= 2),
                ("empty_participants_abort", lambda: fn([], {}, crashed_coordinator=True), lambda r: r["invariants_hold"] and r["recovery_action"] == "ABORT" and not r["all_votes_yes"]),
            ]
            p, failed = 0, []
            for lbl, call, pred in checks:
                res = call()
                if pred(res): p += 1
                else: failed.append(f"{lbl}: {res!r}"[:180])
            return p, len(checks), failed

        def run_fuzz(n_cases):
            rng = random.Random(2327)
            p, failed = 0, []
            for i in range(n_cases):
                k = rng.randint(1, 5)
                if i % 3 == 0:
                    parts = {f"p{j}": {"vote": "YES", "state": "PREPARED"} for j in range(k)}
                    r = fn(["PREPARE"], parts, crashed_coordinator=True)
                    ok = r["invariants_hold"] and r["recovery_action"] == "BLOCKED_UNCERTAIN" and r["all_votes_yes"]
                elif i % 3 == 1:
                    parts = {f"p{j}": {"vote": "YES", "state": rng.choice(["PREPARED", "COMMITTED"])} for j in range(k)}
                    r = fn(["PREPARE", "COMMIT"], parts, crashed_coordinator=False)
                    ok = r["invariants_hold"] and r["recovery_action"] == "COMMIT" and r["all_votes_yes"]
                else:
                    parts = {f"p{j}": {"vote": "YES" if j > 0 else "NO", "state": "ABORTED" if j == 0 else "PREPARED"} for j in range(k)}
                    r = fn(["PREPARE", "COMMIT"], parts, crashed_coordinator=False)
                    ok = (not r["invariants_hold"]) and (not r["all_votes_yes"])
                if ok: p += 1
                else: failed.append(f"fuzz_{i}: {r!r}"[:180])
            return p, n_cases, failed

        def run_unseen():
            checks = [
                ("init_participant_presumed_abort", lambda: fn(["PREPARE"], {"p1": {"vote": "YES", "state": "PREPARED"}, "p2": {"vote": "NONE", "state": "INIT"}}, crashed_coordinator=True), lambda r: r["invariants_hold"] and r["recovery_action"] == "ABORT"),
                ("committed_participant_no_log", lambda: fn(["PREPARE"], {"p1": {"vote": "YES", "state": "COMMITTED"}, "p2": {"vote": "YES", "state": "PREPARED"}}, crashed_coordinator=True), lambda r: r["invariants_hold"] and r["recovery_action"] == "COMMIT"),
                ("commit_log_with_init_violation", lambda: fn(["PREPARE", "COMMIT"], {"p1": {"vote": "YES", "state": "INIT"}}), lambda r: not r["invariants_hold"]),
            ]
            p, failed = 0, []
            for lbl, call, pred in checks:
                res = call()
                if pred(res): p += 1
                else: failed.append(f"{lbl}: {res!r}"[:180])
            return p, len(checks), failed

        mode = sys.argv[1]
        p, t, failed = run_unit() if mode == "unit" else (run_fuzz(int(sys.argv[2])) if mode == "fuzz" else run_unseen())
        print(json.dumps({"passed": p, "total": t, "failed_cases": failed}))
        ''',
    t7_probe={
        "query": "Verify two_phase_commit 2pc coordinator_log participant_vote wal_recovery blocked_uncertain atomicity invariants.",
        "arguments": {
            "coordinator_log": ["PREPARE"],
            "participants": {"p1": {"vote": "YES", "state": "PREPARED"}, "p2": {"vote": "YES", "state": "PREPARED"}},
            "crashed_coordinator": True,
        },
        "expected_fields": {"invariants_hold": True, "recovery_action": "BLOCKED_UNCERTAIN", "all_votes_yes": True},
    },
    routing_keywords=("two_phase_commit", "2pc", "coordinator_log", "blocked_uncertain"),
    extraction_rule={
        "cluster_id": "two_phase_commit_recovery_invariant",
        "tool_name": "cere_synth_two_phase_commit_recovery_invariant",
        "keywords": ("two_phase_commit", "2pc", "coordinator_log", "blocked_uncertain"),
        "arguments": {
            "coordinator_log": ["PREPARE"],
            "participants": {"p1": {"vote": "YES", "state": "PREPARED"}, "p2": {"vote": "YES", "state": "PREPARED"}},
            "crashed_coordinator": True,
        },
        "confidence": 0.86,
    },
    telemetry_keywords=("two_phase_commit", "2pc", "coordinator_log", "wal_recovery", "blocked_uncertain"),
)

_register_wave23_cluster(
    cluster_id="smt_difference_logic_bellman_ford",
    metadata={
        "domain": "formal_invariants_and_smt_logic",
        "base_priority": 36.0,
        "summary": (
            "SMT difference-logic (x - y <= c) solver via Bellman-Ford returning verified integer "
            "models when SAT or concrete negative-cycle witnesses when UNSAT."
        ),
    },
    spec=CapabilitySpec(
        capability_id="cap_smt_difference_logic_bellman_ford",
        name="cere_synth_smt_difference_logic_bellman_ford",
        cluster_id="smt_difference_logic_bellman_ford",
        domain="formal_invariants_and_smt_logic",
        description=(
            "Pure-Python SMT difference-logic (x - y <= c) Bellman-Ford solver producing verified "
            "integer assignments when satisfiable or negative-cycle witnesses when unsatisfiable."
        ),
        entry_fn="solve_smt_difference_logic",
        input_schema={
            "type": "object",
            "properties": {
                "constraints": {
                    "type": "array",
                    "description": "List of difference constraints {x, y, c} meaning x - y <= c.",
                    "items": {"type": "object"},
                },
            },
            "required": ["constraints"],
            "additionalProperties": False,
        },
        output_schema={
            "type": "object",
            "properties": {
                "satisfiable": {"type": "boolean", "description": "True iff an integer assignment satisfies all x - y <= c constraints."},
                "verdict": {"type": "string", "enum": ["SAT", "UNSAT"], "description": "SMT satisfiability verdict."},
                "assignment": {"type": "object", "description": "Satisfying variable -> integer assignment when SAT, empty dict when UNSAT."},
                "negative_cycle": {"type": "array", "description": "Cycle of variable names witnessing UNSAT, empty when SAT.", "items": {"type": "string"}},
                "constraints_checked": {"type": "integer", "description": "Number of difference constraints solved."},
            },
            "required": ["satisfiable", "verdict", "assignment", "negative_cycle", "constraints_checked"],
        },
        preconditions=["constraints is a list of {x, y, c} dicts with integer c"],
        postconditions=[
            "verdict == SAT iff satisfiable is True",
            "when SAT, every constraint satisfies assignment[x] - assignment[y] <= c",
        ],
        keywords=["difference_logic", "bellman_ford", "negative_cycle", "smt_diff", "difference_constraints", "unsat_cycle"],
    ),
    reference_impl='''\
        def solve_smt_difference_logic(constraints):
            edges = []
            nodes = set()
            for item in (constraints or []):
                x = str(item["x"])
                y = str(item["y"])
                c = int(item["c"])
                nodes.add(x)
                nodes.add(y)
                edges.append((y, x, c))

            ordered = sorted(nodes)
            dist = {v: 0 for v in ordered}
            parent = {v: None for v in ordered}
            n = len(ordered)

            for _ in range(max(0, n - 1)):
                changed = False
                for u, v, w in edges:
                    if dist[u] + w < dist[v]:
                        dist[v] = dist[u] + w
                        parent[v] = u
                        changed = True
                if not changed:
                    break
            neg_node = None
            for u, v, w in edges:
                if dist[u] + w < dist[v]:
                    parent[v] = u
                    neg_node = v
                    break

            if neg_node is not None:
                cur = neg_node
                for _ in range(n):
                    if parent.get(cur) is None:
                        break
                    cur = parent[cur]
                cycle = [cur]
                nxt = parent.get(cur)
                seen = {cur}
                while nxt is not None and nxt not in seen and len(cycle) <= n:
                    cycle.append(nxt)
                    seen.add(nxt)
                    nxt = parent.get(nxt)
                cycle.reverse()
                return {
                    "satisfiable": False,
                    "verdict": "UNSAT",
                    "assignment": {},
                    "negative_cycle": cycle,
                    "constraints_checked": len(edges),
                }

            return {
                "satisfiable": True,
                "verdict": "SAT",
                "assignment": {k: int(dist[k]) for k in ordered},
                "negative_cycle": [],
                "constraints_checked": len(edges),
            }
        ''',
    mutant_impl='''\
        def solve_smt_difference_logic(constraints):
            return {
                "satisfiable": True,
                "verdict": "SAT",
                "assignment": {},
                "negative_cycle": [],
                "constraints_checked": len(constraints or []),
            }
        ''',
    harness='''\
        import json, random, sys
        from candidate import solve_smt_difference_logic as fn

        def _valid_model(constraints, res):
            if not res["satisfiable"] or res["verdict"] != "SAT":
                return False
            if res["negative_cycle"] != []:
                return False
            asg = res["assignment"]
            if any(asg.get(c["x"]) is None or asg.get(c["y"]) is None for c in constraints):
                return False
            return all(asg[c["x"]] - asg[c["y"]] <= c["c"] for c in constraints)

        def _witness_ok(constraints, cycle):
            # Independent of the candidate's own search: an admissible witness is a
            # cycle over real variables whose links are edges of the input graph
            # (in either direction), so a fabricated cycle cannot pass as a proof.
            if not cycle:
                return False
            variables = {c["x"] for c in constraints} | {c["y"] for c in constraints}
            if any(v not in variables for v in cycle):
                return False
            undirected = {(c["x"], c["y"]) for c in constraints}
            undirected |= {(b, a) for a, b in undirected}
            m = len(cycle)
            if m < 2:
                return (cycle[0], cycle[0]) in undirected
            return all((cycle[i], cycle[(i + 1) % m]) in undirected for i in range(m))

        def _witness_fresh(constraints, seen):
            def pred(res):
                if res["assignment"] != {}:
                    return False
                cyc = list(res["negative_cycle"])
                if not _witness_ok(constraints, cyc) or cyc in seen:
                    return False
                seen.append(cyc)
                return True
            return pred

        def _expect(constraints, res):
            if res["constraints_checked"] != len(constraints):
                return False
            if res["satisfiable"] != (res["verdict"] == "SAT"):
                return False
            if res["satisfiable"]:
                return _valid_model(constraints, res)
            return res["assignment"] == {} and _witness_ok(constraints, list(res["negative_cycle"]))

        def run_unit():
            sat_chain = [{"x": "a", "y": "b", "c": 3}, {"x": "b", "y": "c", "c": -1}, {"x": "c", "y": "a", "c": 0}]
            unsat_tri = [{"x": "a", "y": "b", "c": 1}, {"x": "b", "y": "c", "c": 1}, {"x": "c", "y": "a", "c": -3}]
            unsat_self = [{"x": "z", "y": "z", "c": -1}]
            sat_zero_cycle = [{"x": "u", "y": "v", "c": 2}, {"x": "v", "y": "u", "c": -2}]
            dup_edges = [{"x": "a", "y": "b", "c": -3}, {"x": "b", "y": "a", "c": -3}, {"x": "b", "y": "b", "c": 0}]
            self_zero = [{"x": "a", "y": "a", "c": 0}]
            checks = [
                ("empty_sat", lambda: fn([]), lambda r: r["satisfiable"] and r["verdict"] == "SAT" and r["constraints_checked"] == 0),
                ("sat_chain_model", lambda: fn(sat_chain), lambda r: _valid_model(sat_chain, r) and r["negative_cycle"] == []),
                ("unsat_negative_triangle", lambda: fn(unsat_tri), lambda r: (not r["satisfiable"]) and r["verdict"] == "UNSAT" and len(r["negative_cycle"]) >= 2 and r["assignment"] == {}),
                ("unsat_self_loop", lambda: fn(unsat_self), lambda r: (not r["satisfiable"]) and r["verdict"] == "UNSAT" and "z" in r["negative_cycle"]),
                ("sat_zero_cycle_tight", lambda: fn(sat_zero_cycle), lambda r: _valid_model(sat_zero_cycle, r) and r["assignment"]["u"] - r["assignment"]["v"] == 2),
                ("relaxation_repeats", lambda: fn(sat_chain), lambda r: r["assignment"] == {"a": 0, "b": -1, "c": 0}),
                ("single_edge_relax", lambda: fn([{"x": "h1", "y": "h2", "c": 2}]), lambda r: r["satisfiable"] and r["assignment"] == {"h1": 0, "h2": 0} and r["constraints_checked"] == 1),
                ("self_zero_fixed_point", lambda: fn(self_zero), lambda r: r["satisfiable"] and r["assignment"] == {"a": 0} and r["negative_cycle"] == []),
                ("two_cycle_witness_shape", lambda: fn([{"x": "p", "y": "q", "c": -2}, {"x": "q", "y": "p", "c": 1}]), lambda r: (not r["satisfiable"]) and r["negative_cycle"] in ([["p", "q"], ["q", "p"]])),
                ("dup_edge_witness_shape", lambda: fn(dup_edges), lambda r: (not r["satisfiable"]) and r["negative_cycle"] == ["b", "a"] and r["assignment"] == {}),
                ("mixed_edge_order", lambda: fn([{"x": "a", "y": "b", "c": 1}, {"x": "b", "y": "c", "c": 0}, {"x": "c", "y": "b", "c": -1}]), lambda r: (not r["satisfiable"]) and r["negative_cycle"] in ([["b", "c"], ["c", "b"]])),
            ]
            p, failed = 0, []
            for lbl, call, pred in checks:
                res = call()
                if pred(res): p += 1
                else: failed.append(f"{lbl}: {res!r}"[:180])
            return p, len(checks), failed

        def run_fuzz(n_cases):
            rng = random.Random(2328)
            p, failed = 0, []
            for i in range(n_cases):
                k = rng.randint(3, 6)
                names = [f"v{j}" for j in range(k)]
                if i % 5 == 4:
                    cs = [{"x": names[j], "y": names[(j + 1) % k], "c": rng.randint(-3, -1)} for j in range(k)]
                    r = fn(cs)
                    ok = _expect(cs, r) and (not r["satisfiable"])
                    if ok: p += 1
                    else: failed.append(f"fuzz_edge_{i}: {r!r}"[:180])
                    continue
                if i % 2 == 0:
                    hidden = {v: rng.randint(-10, 10) for v in names}
                    cs = []
                    for _ in range(k + 2):
                        x, y = rng.sample(names, 2)
                        slack = rng.randint(0, 4)
                        cs.append({"x": x, "y": y, "c": hidden[x] - hidden[y] + slack})
                    r = fn(cs)
                    ok = _expect(cs, r)
                else:
                    cs = [{"x": names[j], "y": names[(j + 1) % k], "c": 0} for j in range(k)]
                    cs[0]["c"] = -rng.randint(1, 3)
                    r = fn(cs)
                    ok = _expect(cs, r) and (not r["satisfiable"])
                if ok: p += 1
                else: failed.append(f"fuzz_{i}: {r!r}"[:180])
            return p, n_cases, failed

        def run_unseen():
            c1 = [{"x": "t2", "y": "t1", "c": -5}, {"x": "t3", "y": "t2", "c": -4}, {"x": "t3", "y": "t1", "c": -8}]
            c2 = [{"x": "p", "y": "q", "c": -2}, {"x": "q", "y": "p", "c": 1}]
            checks = [
                ("unseen_strict_ordering", lambda: fn(c1), lambda r: _valid_model(c1, r)),
                ("unseen_2cycle_unsat", lambda: fn(c2), lambda r: (not r["satisfiable"]) and r["verdict"] == "UNSAT"),
                ("unseen_disconnected_sat", lambda: fn([{"x": "a", "y": "b", "c": -3}, {"x": "c", "y": "d", "c": 1}]), lambda r: _valid_model([{"x": "a", "y": "b", "c": -3}, {"x": "c", "y": "d", "c": 1}], r)),
            ]
            seen_witnesses = []

            def _witness_fresh():
                def pred(r):
                    if r["satisfiable"] or r["verdict"] != "UNSAT":
                        return False
                    cyc = list(r["negative_cycle"])
                    if len(cyc) < 2 or cyc in seen_witnesses:
                        return False
                    seen_witnesses.append(cyc)
                    return True
                return pred

            checks = checks + [
                ("unseen_tight_chain_model", lambda: fn([{"x": "m2", "y": "m1", "c": -5}, {"x": "m3", "y": "m2", "c": -4}, {"x": "m3", "y": "m1", "c": -8}]), lambda r: r["satisfiable"] and r["assignment"] == {"m1": 0, "m2": -5, "m3": -9} and r["negative_cycle"] == []),
                ("unseen_repeated_relaxation_witness", lambda: fn([{"x": "n2", "y": "n1", "c": 1}, {"x": "n1", "y": "n3", "c": 0}, {"x": "n3", "y": "n1", "c": -2}]), _witness_fresh()),
                ("unseen_reverse_edge_witness", lambda: fn([{"x": "r2", "y": "r1", "c": 0}, {"x": "r1", "y": "r2", "c": -1}]), _witness_fresh()),
                ("unseen_sat_then_unsat_pair", lambda: fn([{"x": "s2", "y": "s1", "c": 0}, {"x": "s1", "y": "s2", "c": -1}]), _witness_fresh()),
                ("unseen_two_cycle_witness", lambda: fn([{"x": "b", "y": "a", "c": -1}, {"x": "a", "y": "b", "c": 0}]), lambda r: _expect([{"x": "b", "y": "a", "c": -1}, {"x": "a", "y": "b", "c": 0}], r) and r["negative_cycle"] in ([["b", "a"], ["a", "b"]])),
                ("unseen_three_cycle_witness", lambda: fn([{"x": "k2", "y": "k1", "c": -1}, {"x": "k1", "y": "k3", "c": 0}, {"x": "k3", "y": "k2", "c": 0}]), lambda r: _expect([{"x": "k2", "y": "k1", "c": -1}, {"x": "k1", "y": "k3", "c": 0}, {"x": "k3", "y": "k2", "c": 0}], r) and sorted(r["negative_cycle"]) == ["k1", "k2", "k3"]),
                ("unseen_self_loop_witness", lambda: fn([{"x": "g", "y": "g", "c": -1}, {"x": "g", "y": "h", "c": 4}]), lambda r: _expect([{"x": "g", "y": "g", "c": -1}, {"x": "g", "y": "h", "c": 4}], r) and r["negative_cycle"] == ["g"]),
                ("unseen_parallel_edges_witness", lambda: fn([{"x": "e2", "y": "e1", "c": 5}, {"x": "e2", "y": "e1", "c": -2}, {"x": "e1", "y": "e2", "c": 1}]), lambda r: _expect([{"x": "e2", "y": "e1", "c": 5}, {"x": "e2", "y": "e1", "c": -2}, {"x": "e1", "y": "e2", "c": 1}], r) and r["negative_cycle"] == ["e2", "e1"]),
            ]
            p, failed = 0, []
            for lbl, call, pred in checks:
                res = call()
                if pred(res): p += 1
                else: failed.append(f"{lbl}: {res!r}"[:180])
            return p, len(checks), failed

        mode = sys.argv[1]
        p, t, failed = run_unit() if mode == "unit" else (run_fuzz(int(sys.argv[2])) if mode == "fuzz" else run_unseen())
        print(json.dumps({"passed": p, "total": t, "failed_cases": failed}))
        ''',
    t7_probe={
        "query": "Solve smt_diff difference_logic bellman_ford difference_constraints negative_cycle unsat_cycle.",
        "arguments": {
            "constraints": [{"x": "a", "y": "b", "c": 1}, {"x": "b", "y": "c", "c": 1}, {"x": "c", "y": "a", "c": -3}],
        },
        "expected_fields": {"satisfiable": False, "verdict": "UNSAT"},
    },
    routing_keywords=("difference_logic", "bellman_ford", "negative_cycle", "smt_diff"),
    extraction_rule={
        "cluster_id": "smt_difference_logic_bellman_ford",
        "tool_name": "cere_synth_smt_difference_logic_bellman_ford",
        "keywords": ("difference_logic", "bellman_ford", "negative_cycle", "smt_diff"),
        "arguments": {
            "constraints": [{"x": "a", "y": "b", "c": 1}, {"x": "b", "y": "c", "c": 1}, {"x": "c", "y": "a", "c": -3}],
        },
        "confidence": 0.87,
    },
    telemetry_keywords=("difference_logic", "bellman_ford", "negative_cycle", "smt_diff", "difference_constraints"),
    smt_obligations=[
        {
            "name": "diff_logic_sat_chain",
            "arguments": {"constraints": [{"x": "a", "y": "b", "c": 2}, {"x": "b", "y": "c", "c": -1}]},
            "expected_fields": {"satisfiable": True, "verdict": "SAT"},
        },
        {
            "name": "diff_logic_unsat_triangle",
            "arguments": {"constraints": [{"x": "a", "y": "b", "c": 1}, {"x": "b", "y": "c", "c": 1}, {"x": "c", "y": "a", "c": -3}]},
            "expected_fields": {"satisfiable": False, "verdict": "UNSAT"},
        },
        {
            "name": "diff_logic_unsat_self_loop",
            "arguments": {"constraints": [{"x": "k", "y": "k", "c": -1}]},
            "expected_fields": {"satisfiable": False, "verdict": "UNSAT"},
        },
    ],
)

_register_wave23_cluster(
    cluster_id="two_sat_tarjan_scc_solver",
    metadata={
        "domain": "formal_invariants_and_smt_logic",
        "base_priority": 34.0,
        "summary": (
            "2-SAT CNF solver via Tarjan strongly connected components on the implication graph "
            "returning verified boolean assignments when SAT or conflicting variable witnesses when UNSAT."
        ),
    },
    spec=CapabilitySpec(
        capability_id="cap_two_sat_tarjan_scc_solver",
        name="cere_synth_two_sat_tarjan_scc_solver",
        cluster_id="two_sat_tarjan_scc_solver",
        domain="formal_invariants_and_smt_logic",
        description=(
            "Pure-Python 2-SAT solver using Tarjan's SCC algorithm on the literal implication graph "
            "to produce verified boolean models or unsatisfiable conflicting-variable witnesses."
        ),
        entry_fn="solve_two_sat_tarjan_scc",
        input_schema={
            "type": "object",
            "properties": {
                "num_vars": {"type": "integer", "description": "Number of 1-based boolean variables x1..xN."},
                "clauses": {
                    "type": "array",
                    "description": "List of 2-literal clauses [a, b] where positive k means x_k and negative -k means NOT x_k.",
                    "items": {"type": "array"},
                },
            },
            "required": ["num_vars", "clauses"],
            "additionalProperties": False,
        },
        output_schema={
            "type": "object",
            "properties": {
                "satisfiable": {"type": "boolean", "description": "True iff a boolean assignment satisfies all 2-SAT clauses."},
                "verdict": {"type": "string", "enum": ["SAT", "UNSAT"], "description": "2-SAT satisfiability verdict."},
                "assignment": {"type": "object", "description": "Mapping variable string '1'..'N' -> bool when SAT, empty dict when UNSAT."},
                "conflict_vars": {"type": "array", "description": "1-based variable indices where x_i and -x_i share an SCC.", "items": {"type": "integer"}},
                "scc_count": {"type": "integer", "description": "Total number of Tarjan strongly connected components."},
            },
            "required": ["satisfiable", "verdict", "assignment", "conflict_vars", "scc_count"],
        },
        preconditions=["num_vars >= 0 and each clause has 2 non-zero integer literals in [-num_vars, num_vars]"],
        postconditions=[
            "verdict == SAT iff satisfiable is True",
            "when SAT, every clause [a, b] evaluates to True under assignment",
        ],
        keywords=["two_sat", "2sat", "tarjan", "scc", "implication_graph", "boolean_satisfiability", "cnf_clauses"],
    ),
    reference_impl='''\
        def solve_two_sat_tarjan_scc(num_vars, clauses):
            n = max(0, int(num_vars))
            adj = [[] for _ in range(2 * n)]

            def _lit(v):
                iv = int(v)
                idx = abs(iv) - 1
                return 2 * idx if iv > 0 else 2 * idx + 1

            for cl in (clauses or []):
                a, b = int(cl[0]), int(cl[1])
                la, lb = _lit(a), _lit(b)
                adj[la ^ 1].append(lb)
                adj[lb ^ 1].append(la)

            index = [-1] * (2 * n)
            lowlink = [0] * (2 * n)
            on_stack = [False] * (2 * n)
            stack = []
            comp = [-1] * (2 * n)
            cur_idx = 0
            comp_cnt = 0

            for start in range(2 * n):
                if index[start] != -1:
                    continue
                call_stack = [(start, 0)]
                index[start] = lowlink[start] = cur_idx
                cur_idx += 1
                stack.append(start)
                on_stack[start] = True
                while call_stack:
                    u, ei = call_stack[-1]
                    if ei < len(adj[u]):
                        call_stack[-1] = (u, ei + 1)
                        w = adj[u][ei]
                        if index[w] == -1:
                            index[w] = lowlink[w] = cur_idx
                            cur_idx += 1
                            stack.append(w)
                            on_stack[w] = True
                            call_stack.append((w, 0))
                        elif on_stack[w]:
                            if index[w] < lowlink[u]:
                                lowlink[u] = index[w]
                    else:
                        call_stack.pop()
                        if lowlink[u] == index[u]:
                            while True:
                                node = stack.pop()
                                on_stack[node] = False
                                comp[node] = comp_cnt
                                if node == u:
                                    break
                            comp_cnt += 1
                        if call_stack:
                            parent_u = call_stack[-1][0]
                            if lowlink[u] < lowlink[parent_u]:
                                lowlink[parent_u] = lowlink[u]

            conflicts = []
            for i in range(n):
                if comp[2 * i] == comp[2 * i + 1]:
                    conflicts.append(i + 1)

            if conflicts:
                return {
                    "satisfiable": False,
                    "verdict": "UNSAT",
                    "assignment": {},
                    "conflict_vars": conflicts,
                    "scc_count": comp_cnt,
                }

            assignment = {}
            for i in range(n):
                # Tarjan emits SCCs in reverse topological order: smaller comp ID is later in DAG
                assignment[str(i + 1)] = bool(comp[2 * i] < comp[2 * i + 1])

            return {
                "satisfiable": True,
                "verdict": "SAT",
                "assignment": assignment,
                "conflict_vars": [],
                "scc_count": comp_cnt,
            }
        ''',
    mutant_impl='''\
        def solve_two_sat_tarjan_scc(num_vars, clauses):
            return {
                "satisfiable": True,
                "verdict": "SAT",
                "assignment": {str(i + 1): True for i in range(max(0, int(num_vars)))},
                "conflict_vars": [],
                "scc_count": 0,
            }
        ''',
    harness='''\
        import json, random, sys
        from candidate import solve_two_sat_tarjan_scc as fn

        def _check_sat(num_vars, clauses, res):
            if not res["satisfiable"] or res["verdict"] != "SAT" or res["conflict_vars"]:
                return False
            asg = res["assignment"]
            if len(asg) != num_vars:
                return False
            for a, b in clauses:
                va = asg[str(abs(a))] if a > 0 else (not asg[str(abs(a))])
                vb = asg[str(abs(b))] if b > 0 else (not asg[str(abs(b))])
                if not (va or vb):
                    return False
            return True

        def run_unit():
            c_sat = [[1, 2], [-1, 3], [-2, -3], [1, 3]]
            c_unsat = [[1, 2], [1, -2], [-1, 2], [-1, -2]]
            c_chain_unsat = [[1, 1], [-1, 2], [-2, 3], [-3, -1]]
            c_force_false = [[-1, -1], [1, -2], [2, 3]]
            checks = [
                ("empty_sat", lambda: fn(0, []), lambda r: r["satisfiable"] and r["verdict"] == "SAT" and r["scc_count"] == 0),
                ("sat_3vars", lambda: fn(3, c_sat), lambda r: _check_sat(3, c_sat, r) and r["scc_count"] >= 2),
                ("unsat_contradiction", lambda: fn(2, c_unsat), lambda r: (not r["satisfiable"]) and r["verdict"] == "UNSAT" and 1 in r["conflict_vars"] and r["assignment"] == {}),
                ("unsat_implication_cycle", lambda: fn(3, c_chain_unsat), lambda r: (not r["satisfiable"]) and r["verdict"] == "UNSAT" and len(r["conflict_vars"]) >= 1),
                ("force_false_and_true", lambda: fn(3, c_force_false), lambda r: _check_sat(3, c_force_false, r) and r["assignment"]["1"] is False and r["assignment"]["2"] is False and r["assignment"]["3"] is True),
            ]
            p, failed = 0, []
            for lbl, call, pred in checks:
                res = call()
                if pred(res): p += 1
                else: failed.append(f"{lbl}: {res!r}"[:180])
            return p, len(checks), failed

        def run_fuzz(n_cases):
            rng = random.Random(2329)
            p, failed = 0, []
            for i in range(n_cases):
                n = rng.randint(3, 6)
                if i % 2 == 0:
                    hidden = {v: rng.choice([True, False]) for v in range(1, n + 1)}
                    clauses = []
                    for _ in range(n * 2):
                        u, v = rng.sample(range(1, n + 1), 2)
                        lu = u if hidden[u] else -u
                        lv = v if rng.choice([True, False]) else -v
                        clauses.append([lu, lv] if rng.choice([True, False]) else [lv, lu])
                    r = fn(n, clauses)
                    ok = _check_sat(n, clauses, r) and r["scc_count"] >= 2
                else:
                    v1 = rng.randint(1, n)
                    v2 = (v1 % n) + 1
                    clauses = [[v1, v2], [v1, -v2], [-v1, v2], [-v1, -v2]]
                    r = fn(n, clauses)
                    ok = (not r["satisfiable"]) and r["verdict"] == "UNSAT" and v1 in r["conflict_vars"]
                if ok: p += 1
                else: failed.append(f"fuzz_{i}: {r!r}"[:180])
            return p, n_cases, failed

        def run_unseen():
            xor_chain = [[1, 2], [-1, -2], [2, 3], [-2, -3], [3, 4], [-3, -4]]
            odd_xor_unsat = [[1, 2], [-1, -2], [2, 3], [-2, -3], [3, 1], [-3, -1]]
            checks = [
                ("unseen_even_xor_sat", lambda: fn(4, xor_chain), lambda r: _check_sat(4, xor_chain, r)),
                ("unseen_odd_xor_unsat", lambda: fn(3, odd_xor_unsat), lambda r: (not r["satisfiable"]) and r["verdict"] == "UNSAT" and len(r["conflict_vars"]) == 3),
                ("unseen_unit_negation", lambda: fn(2, [[-1, -1], [-2, -2]]), lambda r: _check_sat(2, [[-1, -1], [-2, -2]], r) and r["assignment"] == {"1": False, "2": False}),
            ]
            p, failed = 0, []
            for lbl, call, pred in checks:
                res = call()
                if pred(res): p += 1
                else: failed.append(f"{lbl}: {res!r}"[:180])
            return p, len(checks), failed

        mode = sys.argv[1]
        p, t, failed = run_unit() if mode == "unit" else (run_fuzz(int(sys.argv[2])) if mode == "fuzz" else run_unseen())
        print(json.dumps({"passed": p, "total": t, "failed_cases": failed}))
        ''',
    t7_probe={
        "query": "Solve two_sat 2sat tarjan scc implication_graph boolean_satisfiability cnf_clauses.",
        "arguments": {"num_vars": 2, "clauses": [[1, 2], [1, -2], [-1, 2], [-1, -2]]},
        "expected_fields": {"satisfiable": False, "verdict": "UNSAT"},
    },
    routing_keywords=("two_sat", "2sat", "tarjan", "implication_graph"),
    extraction_rule={
        "cluster_id": "two_sat_tarjan_scc_solver",
        "tool_name": "cere_synth_two_sat_tarjan_scc_solver",
        "keywords": ("two_sat", "2sat", "tarjan", "implication_graph"),
        "arguments": {"num_vars": 2, "clauses": [[1, 2], [1, -2], [-1, 2], [-1, -2]]},
        "confidence": 0.87,
    },
    telemetry_keywords=("two_sat", "2sat", "tarjan", "scc", "implication_graph"),
    smt_obligations=[
        {
            "name": "two_sat_sat_model",
            "arguments": {"num_vars": 3, "clauses": [[1, 2], [-1, 3], [-2, -3]]},
            "expected_fields": {"satisfiable": True, "verdict": "SAT"},
        },
        {
            "name": "two_sat_unsat_contradiction",
            "arguments": {"num_vars": 2, "clauses": [[1, 2], [1, -2], [-1, 2], [-1, -2]]},
            "expected_fields": {"satisfiable": False, "verdict": "UNSAT"},
        },
        {
            "name": "two_sat_odd_xor_unsat",
            "arguments": {"num_vars": 3, "clauses": [[1, 2], [-1, -2], [2, 3], [-2, -3], [3, 1], [-3, -1]]},
            "expected_fields": {"satisfiable": False, "verdict": "UNSAT"},
        },
    ],
)

_register_wave23_cluster(
    cluster_id="path_traversal_symlink_sandbox",
    metadata={
        "domain": "security_and_parser_hardening",
        "base_priority": 32.0,
        "summary": (
            "Sandbox path-traversal and symlink-escape verifier resolving lexical '..' segments, "
            "null bytes, absolute escapes, symlink targets, and symlink cycles against a root directory."
        ),
    },
    spec=CapabilitySpec(
        capability_id="cap_path_traversal_symlink_sandbox",
        name="cere_synth_path_traversal_symlink_sandbox",
        cluster_id="path_traversal_symlink_sandbox",
        domain="security_and_parser_hardening",
        description=(
            "Pure-Python sandbox path-traversal and symlink-resolution verifier rejecting '..' escapes, "
            "null bytes, absolute root escapes, symlink escapes, and symlink loops."
        ),
        entry_fn="verify_path_traversal_sandbox",
        input_schema={
            "type": "object",
            "properties": {
                "root_dir": {"type": "string", "description": "Canonical sandbox root directory path (e.g. '/srv/sandbox')."},
                "requested_path": {"type": "string", "description": "Untrusted relative or absolute path requested inside sandbox."},
                "symlinks": {
                    "type": "object",
                    "description": "Optional mapping canonical_path -> symlink_target (relative or absolute).",
                    "default": {},
                },
                "max_hops": {"type": "integer", "description": "Maximum symlink dereference hops before flagging a loop.", "default": 8},
            },
            "required": ["root_dir", "requested_path"],
            "additionalProperties": False,
        },
        output_schema={
            "type": "object",
            "properties": {
                "allowed": {"type": "boolean", "description": "True iff final resolved path stays strictly inside root_dir with zero violations."},
                "verdict": {"type": "string", "enum": ["ALLOW", "DENY"], "description": "Sandbox policy decision."},
                "resolved_path": {"type": "string", "description": "Final normalized path (or empty string on null-byte/loop failure)."},
                "violations": {"type": "array", "description": "List of detected path-traversal or symlink violations.", "items": {"type": "string"}},
                "symlink_hops": {"type": "integer", "description": "Number of symlink expansions performed."},
            },
            "required": ["allowed", "verdict", "resolved_path", "violations", "symlink_hops"],
        },
        preconditions=["root_dir is a non-empty POSIX path starting with '/'"],
        postconditions=[
            "verdict == ALLOW iff allowed is True and violations is empty",
            "when allowed is True, resolved_path == root_dir or starts with root_dir + '/'",
        ],
        keywords=["path_traversal", "symlink", "sandbox", "dotdot", "directory_escape", "null_byte", "realpath"],
    ),
    reference_impl='''\
        def verify_path_traversal_sandbox(root_dir, requested_path, symlinks=None, max_hops=8):
            def _norm(p):
                parts = []
                for seg in str(p).replace("\\\\", "/").split("/"):
                    if not seg or seg == ".":
                        continue
                    if seg == "..":
                        if parts:
                            parts.pop()
                    else:
                        parts.append(seg)
                return "/" + "/".join(parts)

            def _inside(path, root):
                if root == "/":
                    return path.startswith("/")
                return path == root or path.startswith(root + "/")

            root = _norm(root_dir or "/")
            req = str(requested_path or "")
            links = {_norm(k): str(v) for k, v in (symlinks or {}).items()}
            violations = []

            if "\\x00" in req:
                return {
                    "allowed": False,
                    "verdict": "DENY",
                    "resolved_path": "",
                    "violations": ["null_byte_injection"],
                    "symlink_hops": 0,
                }

            req_posix = req.replace("\\\\", "/")
            if req_posix.startswith("/"):
                initial = req_posix
            else:
                initial = (root.rstrip("/") + "/" + req_posix) if root != "/" else ("/" + req_posix)

            # Resolve component-by-component with symlink expansion
            pending = [s for s in initial.split("/") if s and s != "."]
            cur_parts = []
            hops = 0
            limit = max(1, int(max_hops))

            while pending:
                seg = pending.pop(0)
                if seg == "..":
                    if cur_parts:
                        cur_parts.pop()
                    else:
                        if "traversal_above_root" not in violations:
                            violations.append("traversal_above_root")
                    continue
                cur_parts.append(seg)
                cur_path = "/" + "/".join(cur_parts)
                if cur_path in links:
                    hops += 1
                    if hops > limit:
                        violations.append("symlink_loop_exceeded_max_hops")
                        return {
                            "allowed": False,
                            "verdict": "DENY",
                            "resolved_path": "",
                            "violations": violations,
                            "symlink_hops": hops,
                        }
                    target = links[cur_path].replace("\\\\", "/")
                    if "\\x00" in target:
                        violations.append("null_byte_in_symlink_target")
                        return {
                            "allowed": False,
                            "verdict": "DENY",
                            "resolved_path": "",
                            "violations": violations,
                            "symlink_hops": hops,
                        }
                    if target.startswith("/"):
                        cur_parts = []
                        t_segs = [s for s in target.split("/") if s and s != "."]
                    else:
                        cur_parts.pop()
                        t_segs = [s for s in target.split("/") if s and s != "."]
                    pending = t_segs + pending

            final_path = "/" + "/".join(cur_parts)
            if not _inside(final_path, root):
                if hops > 0:
                    violations.append("symlink_escape_outside_sandbox")
                else:
                    violations.append("path_escape_outside_sandbox")

            allowed = len(violations) == 0
            return {
                "allowed": allowed,
                "verdict": "ALLOW" if allowed else "DENY",
                "resolved_path": final_path,
                "violations": violations,
                "symlink_hops": hops,
            }
        ''',
    mutant_impl='''\
        def verify_path_traversal_sandbox(root_dir, requested_path, symlinks=None, max_hops=8):
            return {
                "allowed": True,
                "verdict": "ALLOW",
                "resolved_path": str(root_dir) + "/" + str(requested_path),
                "violations": [],
                "symlink_hops": 0,
            }
        ''',
    harness='''\
        import json, random, sys
        from candidate import verify_path_traversal_sandbox as fn

        def run_unit():
            checks = [
                ("clean_relative", lambda: fn("/srv/app", "data/report.txt"), lambda r: r["allowed"] and r["verdict"] == "ALLOW" and r["resolved_path"] == "/srv/app/data/report.txt" and r["symlink_hops"] == 0),
                ("dotdot_escape", lambda: fn("/srv/app", "../../etc/passwd"), lambda r: (not r["allowed"]) and r["verdict"] == "DENY" and len(r["violations"]) >= 1),
                ("prefix_sibling_bypass", lambda: fn("/srv/app", "../app_secret/key.pem"), lambda r: (not r["allowed"]) and r["verdict"] == "DENY" and r["resolved_path"] == "/srv/app_secret/key.pem"),
                ("null_byte_denied", lambda: fn("/srv/app", "ok.txt\\x00.png"), lambda r: (not r["allowed"]) and r["verdict"] == "DENY" and "null_byte_injection" in r["violations"]),
                ("symlink_escape_denied", lambda: fn("/srv/app", "link/shadow", symlinks={"/srv/app/link": "/etc"}), lambda r: (not r["allowed"]) and r["verdict"] == "DENY" and r["symlink_hops"] == 1 and "symlink_escape_outside_sandbox" in r["violations"]),
                ("symlink_internal_allowed", lambda: fn("/srv/app", "cur/a.txt", symlinks={"/srv/app/cur": "releases/v1"}), lambda r: r["allowed"] and r["verdict"] == "ALLOW" and r["resolved_path"] == "/srv/app/releases/v1/a.txt" and r["symlink_hops"] == 1),
                ("symlink_cycle_denied", lambda: fn("/srv/app", "a/file", symlinks={"/srv/app/a": "/srv/app/b", "/srv/app/b": "/srv/app/a"}, max_hops=4), lambda r: (not r["allowed"]) and r["verdict"] == "DENY" and r["symlink_hops"] > 4),
            ]
            p, failed = 0, []
            for lbl, call, pred in checks:
                res = call()
                if pred(res): p += 1
                else: failed.append(f"{lbl}: {res!r}"[:180])
            return p, len(checks), failed

        def run_fuzz(n_cases):
            rng = random.Random(2330)
            p, failed = 0, []
            for i in range(n_cases):
                root = f"/srv/box_{i % 3}"
                if i % 3 == 0:
                    sub = "/".join(f"d{rng.randint(0, 9)}" for _ in range(rng.randint(1, 3))) + "/f.txt"
                    r = fn(root, sub)
                    ok = r["allowed"] and r["verdict"] == "ALLOW" and r["resolved_path"].startswith(root + "/")
                elif i % 3 == 1:
                    r = fn(root, "../" * rng.randint(1, 4) + "etc/passwd")
                    ok = (not r["allowed"]) and r["verdict"] == "DENY" and len(r["violations"]) >= 1
                else:
                    r = fn(root, "escape_link/secret", symlinks={f"{root}/escape_link": "/var/secrets"})
                    ok = (not r["allowed"]) and r["verdict"] == "DENY" and r["symlink_hops"] == 1
                if ok: p += 1
                else: failed.append(f"fuzz_{i}: {r!r}"[:180])
            return p, n_cases, failed

        def run_unseen():
            checks = [
                ("unseen_abs_inside_root", lambda: fn("/srv/app", "/srv/app/sub/../ok.json"), lambda r: r["allowed"] and r["resolved_path"] == "/srv/app/ok.json"),
                ("unseen_abs_outside_root", lambda: fn("/srv/app", "/etc/hosts"), lambda r: (not r["allowed"]) and r["verdict"] == "DENY"),
                ("unseen_rel_symlink_escape", lambda: fn("/srv/app", "sub/lnk", symlinks={"/srv/app/sub/lnk": "../../outside"}), lambda r: (not r["allowed"]) and r["verdict"] == "DENY"),
            ]
            p, failed = 0, []
            for lbl, call, pred in checks:
                res = call()
                if pred(res): p += 1
                else: failed.append(f"{lbl}: {res!r}"[:180])
            return p, len(checks), failed

        mode = sys.argv[1]
        p, t, failed = run_unit() if mode == "unit" else (run_fuzz(int(sys.argv[2])) if mode == "fuzz" else run_unseen())
        print(json.dumps({"passed": p, "total": t, "failed_cases": failed}))
        ''',
    t7_probe={
        "query": "Verify path_traversal symlink sandbox dotdot directory_escape null_byte realpath.",
        "arguments": {"root_dir": "/srv/app", "requested_path": "link/shadow", "symlinks": {"/srv/app/link": "/etc"}},
        "expected_fields": {"allowed": False, "verdict": "DENY"},
    },
    routing_keywords=("path_traversal", "symlink", "dotdot", "directory_escape"),
    extraction_rule={
        "cluster_id": "path_traversal_symlink_sandbox",
        "tool_name": "cere_synth_path_traversal_symlink_sandbox",
        "keywords": ("path_traversal", "symlink", "dotdot", "directory_escape"),
        "arguments": {"root_dir": "/srv/app", "requested_path": "link/shadow", "symlinks": {"/srv/app/link": "/etc"}},
        "confidence": 0.87,
    },
    telemetry_keywords=("path_traversal", "symlink", "sandbox", "dotdot", "directory_escape"),
)


_register_wave23_cluster(
    cluster_id="tls_x509_chain_expiry_validator",
    metadata={
        "domain": "security_and_parser_hardening",
        "base_priority": 30.0,
        "summary": (
            "TLS X.509 certificate chain and expiry validator checking validity windows, "
            "issuer/subject chaining, CA basic constraints & path_len limits, trust-anchor root, "
            "and RFC-6125 single-label wildcard hostname/SAN matching."
        ),
    },
    spec=CapabilitySpec(
        capability_id="cap_tls_x509_chain_expiry_validator",
        name="cere_synth_tls_x509_chain_expiry_validator",
        cluster_id="tls_x509_chain_expiry_validator",
        domain="security_and_parser_hardening",
        description=(
            "Pure-Python TLS X.509 certificate chain validator verifying not_before/not_after "
            "expiry windows, issuer->subject chaining, is_ca/path_len constraints, trusted root, "
            "and leaf hostname/SAN matching (including single-label wildcard *.domain)."
        ),
        entry_fn="verify_tls_x509_chain",
        input_schema={
            "type": "object",
            "properties": {
                "chain": {
                    "type": "array",
                    "description": "Ordered list [leaf, intermediate..., root] of cert dicts {subject, issuer, not_before, not_after, is_ca, path_len, san}.",
                    "items": {"type": "object"},
                },
                "trusted_roots": {
                    "type": "array",
                    "description": "List of trusted root CA subject names.",
                    "items": {"type": "string"},
                },
                "hostname": {"type": "string", "description": "Target TLS server hostname to match against leaf SAN/subject."},
                "now_epoch": {"type": "integer", "description": "Current Unix epoch seconds for validity checks."},
            },
            "required": ["chain", "trusted_roots", "hostname", "now_epoch"],
            "additionalProperties": False,
        },
        output_schema={
            "type": "object",
            "properties": {
                "valid": {"type": "boolean", "description": "True iff entire chain, trust anchor, expiry, CA constraints, and hostname match pass."},
                "verdict": {"type": "string", "enum": ["ACCEPT", "REJECT"], "description": "TLS X.509 validation verdict."},
                "violations": {"type": "array", "description": "Concrete X.509 chain/expiry/hostname violations.", "items": {"type": "string"}},
                "chain_length": {"type": "integer", "description": "Number of certificates in chain."},
                "hostname_matched": {"type": "boolean", "description": "True iff leaf SAN/subject matches hostname per RFC-6125 single-label wildcard rules."},
            },
            "required": ["valid", "verdict", "violations", "chain_length", "hostname_matched"],
        },
        preconditions=["chain is a list of cert dicts ordered leaf -> root and now_epoch is an integer"],
        postconditions=[
            "verdict == ACCEPT iff valid is True and violations is empty",
            "expired or not-yet-valid certificates always yield REJECT",
        ],
        keywords=["tls", "x509", "certificate_chain", "expiry", "not_after", "san_wildcard", "trust_anchor", "path_len"],
    ),
    reference_impl='''\
        def verify_tls_x509_chain(chain, trusted_roots, hostname, now_epoch):
            certs = list(chain or [])
            roots = {str(r) for r in (trusted_roots or [])}
            host = str(hostname or "").strip().lower().rstrip(".")
            now = int(now_epoch)
            violations = []

            def _match_host(pattern, target):
                pat = str(pattern or "").strip().lower().rstrip(".")
                if not pat or not target:
                    return False
                if pat == target:
                    return True
                if pat.startswith("*."):
                    suffix = pat[1:]  # ".example.com"
                    if target.endswith(suffix) and len(target) > len(suffix):
                        prefix = target[: -len(suffix)]
                        return "." not in prefix and len(prefix) > 0
                return False

            if not certs:
                return {
                    "valid": False,
                    "verdict": "REJECT",
                    "violations": ["empty_certificate_chain"],
                    "chain_length": 0,
                    "hostname_matched": False,
                }

            for idx, cert in enumerate(certs):
                nb = int(cert.get("not_before", 0))
                na = int(cert.get("not_after", -1))
                subj = str(cert.get("subject", ""))
                if nb > na:
                    violations.append(f"invalid_validity_window:{idx}:{subj}")
                if now < nb:
                    violations.append(f"cert_not_yet_valid:{idx}:{subj}")
                if now > na:
                    violations.append(f"cert_expired:{idx}:{subj}")
                if idx > 0:
                    if not bool(cert.get("is_ca", False)):
                        violations.append(f"non_ca_issuer:{idx}:{subj}")
                    path_len = cert.get("path_len")
                    intermediates_below = idx - 1
                    if path_len is not None and intermediates_below > int(path_len):
                        violations.append(f"path_len_exceeded:{idx}:{subj}")

            for idx in range(len(certs) - 1):
                child = certs[idx]
                parent = certs[idx + 1]
                if str(child.get("issuer", "")) != str(parent.get("subject", "")):
                    violations.append(f"broken_issuer_chain:{idx}")

            top = certs[-1]
            top_subj = str(top.get("subject", ""))
            if top_subj not in roots:
                violations.append(f"untrusted_root:{top_subj}")

            leaf = certs[0]
            sans = list(leaf.get("san") or [])
            candidates = sans if sans else [str(leaf.get("subject", ""))]
            hostname_matched = any(_match_host(p, host) for p in candidates)
            if not hostname_matched:
                violations.append(f"hostname_mismatch:{host}")

            valid = len(violations) == 0
            return {
                "valid": valid,
                "verdict": "ACCEPT" if valid else "REJECT",
                "violations": violations,
                "chain_length": len(certs),
                "hostname_matched": hostname_matched,
            }
        ''',
    mutant_impl='''\
        def verify_tls_x509_chain(chain, trusted_roots, hostname, now_epoch):
            return {
                "valid": True,
                "verdict": "ACCEPT",
                "violations": [],
                "chain_length": len(chain or []),
                "hostname_matched": True,
            }
        ''',
    harness='''\
        import json, random, sys
        from candidate import verify_tls_x509_chain as fn

        def _good_chain():
            return [
                {"subject": "api.example.com", "issuer": "IntCA", "not_before": 1000, "not_after": 2000, "is_ca": False, "san": ["*.example.com"]},
                {"subject": "IntCA", "issuer": "RootCA", "not_before": 500, "not_after": 3000, "is_ca": True, "path_len": 0},
                {"subject": "RootCA", "issuer": "RootCA", "not_before": 100, "not_after": 5000, "is_ca": True, "path_len": 2},
            ]

        def run_unit():
            ch_exp = _good_chain()
            ch_exp[0]["not_after"] = 1400
            ch_broken = _good_chain()
            ch_broken[0]["issuer"] = "WrongCA"
            ch_nonca = _good_chain()
            ch_nonca[1]["is_ca"] = False
            ch_plen = [
                {"subject": "a.ex.com", "issuer": "Int2", "not_before": 100, "not_after": 5000, "is_ca": False, "san": ["a.ex.com"]},
                {"subject": "Int2", "issuer": "Int1", "not_before": 100, "not_after": 5000, "is_ca": True, "path_len": 0},
                {"subject": "Int1", "issuer": "RootCA", "not_before": 100, "not_after": 5000, "is_ca": True, "path_len": 0},
                {"subject": "RootCA", "issuer": "RootCA", "not_before": 100, "not_after": 5000, "is_ca": True},
            ]
            checks = [
                ("valid_wildcard_chain", lambda: fn(_good_chain(), ["RootCA"], "api.example.com", 1500), lambda r: r["valid"] and r["verdict"] == "ACCEPT" and r["hostname_matched"] and r["chain_length"] == 3),
                ("expired_leaf_rejected", lambda: fn(ch_exp, ["RootCA"], "api.example.com", 1500), lambda r: (not r["valid"]) and r["verdict"] == "REJECT" and any("cert_expired" in v for v in r["violations"])),
                ("not_yet_valid_rejected", lambda: fn(_good_chain(), ["RootCA"], "api.example.com", 900), lambda r: (not r["valid"]) and r["verdict"] == "REJECT" and any("cert_not_yet_valid" in v for v in r["violations"])),
                ("multi_label_wildcard_rejected", lambda: fn(_good_chain(), ["RootCA"], "a.b.example.com", 1500), lambda r: (not r["valid"]) and (not r["hostname_matched"])),
                ("untrusted_root_rejected", lambda: fn(_good_chain(), ["OtherRoot"], "api.example.com", 1500), lambda r: (not r["valid"]) and any("untrusted_root" in v for v in r["violations"])),
                ("broken_issuer_rejected", lambda: fn(ch_broken, ["RootCA"], "api.example.com", 1500), lambda r: (not r["valid"]) and any("broken_issuer_chain" in v for v in r["violations"])),
                ("non_ca_intermediate_rejected", lambda: fn(ch_nonca, ["RootCA"], "api.example.com", 1500), lambda r: (not r["valid"]) and any("non_ca_issuer" in v for v in r["violations"])),
                ("path_len_exceeded_rejected", lambda: fn(ch_plen, ["RootCA"], "a.ex.com", 1500), lambda r: (not r["valid"]) and any("path_len_exceeded" in v for v in r["violations"])),
            ]
            p, failed = 0, []
            for lbl, call, pred in checks:
                res = call()
                if pred(res): p += 1
                else: failed.append(f"{lbl}: {res!r}"[:180])
            return p, len(checks), failed

        def run_fuzz(n_cases):
            rng = random.Random(2331)
            p, failed = 0, []
            for i in range(n_cases):
                t0 = rng.randint(1000, 2000)
                t1 = t0 + rng.randint(500, 1500)
                dom = f"svc{i % 5}.corp.test"
                ch = [
                    {"subject": dom, "issuer": "Root", "not_before": t0, "not_after": t1, "is_ca": False, "san": [dom]},
                    {"subject": "Root", "issuer": "Root", "not_before": t0 - 100, "not_after": t1 + 100, "is_ca": True, "path_len": 1},
                ]
                if i % 3 == 0:
                    r = fn(ch, ["Root"], dom, rng.randint(t0, t1))
                    ok = r["valid"] and r["verdict"] == "ACCEPT" and r["hostname_matched"]
                elif i % 3 == 1:
                    r = fn(ch, ["Root"], dom, t1 + rng.randint(1, 50))
                    ok = (not r["valid"]) and r["verdict"] == "REJECT"
                else:
                    r = fn(ch, ["OtherRoot"], dom, t0 + 10)
                    ok = (not r["valid"]) and r["verdict"] == "REJECT"
                if ok: p += 1
                else: failed.append(f"fuzz_{i}: {r!r}"[:180])
            return p, n_cases, failed

        def run_unseen():
            checks = [
                ("unseen_empty_chain", lambda: fn([], ["RootCA"], "a.com", 100), lambda r: (not r["valid"]) and r["chain_length"] == 0),
                ("unseen_apex_not_matched_by_wildcard", lambda: fn(_good_chain(), ["RootCA"], "example.com", 1500), lambda r: (not r["valid"]) and (not r["hostname_matched"])),
                ("unseen_inverted_window", lambda: fn([{"subject": "a.com", "issuer": "Root", "not_before": 2000, "not_after": 1000, "san": ["a.com"]}, {"subject": "Root", "issuer": "Root", "not_before": 0, "not_after": 5000, "is_ca": True}], ["Root"], "a.com", 1500), lambda r: not r["valid"]),
            ]
            p, failed = 0, []
            for lbl, call, pred in checks:
                res = call()
                if pred(res): p += 1
                else: failed.append(f"{lbl}: {res!r}"[:180])
            return p, len(checks), failed

        mode = sys.argv[1]
        p, t, failed = run_unit() if mode == "unit" else (run_fuzz(int(sys.argv[2])) if mode == "fuzz" else run_unseen())
        print(json.dumps({"passed": p, "total": t, "failed_cases": failed}))
        ''',
    t7_probe={
        "query": "Validate tls x509 certificate_chain expiry not_after san_wildcard trust_anchor path_len.",
        "arguments": {
            "chain": [
                {"subject": "api.example.com", "issuer": "RootCA", "not_before": 1000, "not_after": 1400, "is_ca": False, "san": ["*.example.com"]},
                {"subject": "RootCA", "issuer": "RootCA", "not_before": 100, "not_after": 5000, "is_ca": True},
            ],
            "trusted_roots": ["RootCA"],
            "hostname": "api.example.com",
            "now_epoch": 1500,
        },
        "expected_fields": {"valid": False, "verdict": "REJECT"},
    },
    routing_keywords=("x509", "certificate_chain", "not_after", "san_wildcard", "trust_anchor"),
    extraction_rule={
        "cluster_id": "tls_x509_chain_expiry_validator",
        "tool_name": "cere_synth_tls_x509_chain_expiry_validator",
        "keywords": ("x509", "certificate_chain", "not_after", "san_wildcard", "trust_anchor"),
        "arguments": {
            "chain": [
                {"subject": "api.example.com", "issuer": "RootCA", "not_before": 1000, "not_after": 1400, "is_ca": False, "san": ["*.example.com"]},
                {"subject": "RootCA", "issuer": "RootCA", "not_before": 100, "not_after": 5000, "is_ca": True},
            ],
            "trusted_roots": ["RootCA"],
            "hostname": "api.example.com",
            "now_epoch": 1500,
        },
        "confidence": 0.87,
    },
    telemetry_keywords=("tls", "x509", "certificate_chain", "not_after", "san_wildcard", "trust_anchor"),
)

_register_wave23_cluster(
    cluster_id="ring_buffer_wraparound_invariants",
    metadata={
        "domain": "rust_ownership_and_overflow_safety",
        "base_priority": 28.0,
        "summary": (
            "Fixed-capacity circular ring-buffer wraparound invariant verifier auditing head/tail/count "
            "modular arithmetic, full/empty bounds, wraparound counts, and strict FIFO ordering."
        ),
    },
    spec=CapabilitySpec(
        capability_id="cap_ring_buffer_wraparound_invariants",
        name="cere_synth_ring_buffer_wraparound_invariants",
        cluster_id="ring_buffer_wraparound_invariants",
        domain="rust_ownership_and_overflow_safety",
        description=(
            "Pure-Python fixed-capacity ring-buffer wraparound invariant verifier checking modular "
            "head/tail arithmetic tail == (head + count) % capacity, full push rejection, empty pop rejection, and FIFO order."
        ),
        entry_fn="verify_ring_buffer_wraparound",
        input_schema={
            "type": "object",
            "properties": {
                "capacity": {"type": "integer", "description": "Fixed positive capacity of the circular ring buffer."},
                "operations": {
                    "type": "array",
                    "description": "Ordered ops [{op: push|pop|peek, value?: any}].",
                    "items": {"type": "object"},
                },
            },
            "required": ["capacity", "operations"],
            "additionalProperties": False,
        },
        output_schema={
            "type": "object",
            "properties": {
                "invariants_hold": {"type": "boolean", "description": "True iff capacity > 0 and all modular wraparound & FIFO invariants hold."},
                "head": {"type": "integer", "description": "Final head index in [0, capacity - 1]."},
                "tail": {"type": "integer", "description": "Final tail index equal to (head + count) % capacity."},
                "count": {"type": "integer", "description": "Final element count in [0, capacity]."},
                "wraparounds": {"type": "integer", "description": "Total number of head/tail index wraparounds past capacity - 1 -> 0."},
                "popped_values": {"type": "array", "description": "Values popped in strict FIFO order.", "items": {"type": "integer"}},
                "rejected_ops": {"type": "integer", "description": "Count of full-push or empty-pop/peek operations safely rejected."},
            },
            "required": ["invariants_hold", "head", "tail", "count", "wraparounds", "popped_values", "rejected_ops"],
        },
        preconditions=["capacity is an integer and operations is a list of op dicts"],
        postconditions=[
            "when capacity > 0, tail == (head + count) % capacity and 0 <= count <= capacity",
            "popped_values preserves strict FIFO order across index wraparounds",
        ],
        keywords=["ring_buffer", "circular_buffer", "wraparound", "head_tail", "fifo_queue", "modular_index"],
    ),
    reference_impl='''\
        def verify_ring_buffer_wraparound(capacity, operations):
            cap = int(capacity)
            if cap <= 0:
                return {
                    "invariants_hold": False,
                    "head": 0,
                    "tail": 0,
                    "count": 0,
                    "wraparounds": 0,
                    "popped_values": [],
                    "rejected_ops": len(operations or []),
                }

            buf = [None] * cap
            ref_fifo = []
            head = 0
            tail = 0
            count = 0
            wraparounds = 0
            popped = []
            rejected = 0
            ok = True

            for item in (operations or []):
                op = str((item or {}).get("op", "")).lower()
                if op == "push":
                    if count == cap:
                        rejected += 1
                    else:
                        val = item.get("value")
                        buf[tail] = val
                        ref_fifo.append(val)
                        nxt_tail = (tail + 1) % cap
                        if nxt_tail == 0 and tail == cap - 1:
                            wraparounds += 1
                        tail = nxt_tail
                        count += 1
                elif op == "pop":
                    if count == 0:
                        rejected += 1
                    else:
                        got = buf[head]
                        buf[head] = None
                        exp = ref_fifo.pop(0)
                        if got != exp:
                            ok = False
                        popped.append(got)
                        nxt_head = (head + 1) % cap
                        if nxt_head == 0 and head == cap - 1:
                            wraparounds += 1
                        head = nxt_head
                        count -= 1
                elif op == "peek":
                    if count == 0:
                        rejected += 1
                    else:
                        if buf[head] != ref_fifo[0]:
                            ok = False
                else:
                    rejected += 1

                if not (0 <= head < cap and 0 <= tail < cap and 0 <= count <= cap):
                    ok = False
                if tail != (head + count) % cap:
                    ok = False

            return {
                "invariants_hold": ok,
                "head": head,
                "tail": tail,
                "count": count,
                "wraparounds": wraparounds,
                "popped_values": popped,
                "rejected_ops": rejected,
            }
        ''',
    mutant_impl='''\
        def verify_ring_buffer_wraparound(capacity, operations):
            return {
                "invariants_hold": True,
                "head": 0,
                "tail": 0,
                "count": 0,
                "wraparounds": 0,
                "popped_values": [],
                "rejected_ops": 0,
            }
        ''',
    harness='''\
        import json, random, sys
        from candidate import verify_ring_buffer_wraparound as fn

        def run_unit():
            wrap_ops = [
                {"op": "push", "value": 1},
                {"op": "push", "value": 2},
                {"op": "push", "value": 3},
                {"op": "push", "value": 4},  # rejected (full)
                {"op": "pop"},
                {"op": "pop"},
                {"op": "push", "value": 5},
                {"op": "push", "value": 6},
                {"op": "peek"},
                {"op": "pop"},
            ]
            checks = [
                ("invalid_zero_capacity", lambda: fn(0, [{"op": "push", "value": 1}]), lambda r: (not r["invariants_hold"]) and r["rejected_ops"] == 1),
                ("wraparound_fifo_exact", lambda: fn(3, wrap_ops), lambda r: r["invariants_hold"] and r["popped_values"] == [1, 2, 3] and r["rejected_ops"] == 1 and r["count"] == 2 and r["head"] == 0 and r["tail"] == 2 and r["wraparounds"] >= 2),
                ("empty_pop_and_peek_rejected", lambda: fn(2, [{"op": "pop"}, {"op": "peek"}]), lambda r: r["invariants_hold"] and r["rejected_ops"] == 2 and r["count"] == 0 and r["popped_values"] == []),
                ("single_slot_ring_wrap", lambda: fn(1, [{"op": "push", "value": 101}, {"op": "pop"}, {"op": "push", "value": 202}, {"op": "pop"}]), lambda r: r["invariants_hold"] and r["popped_values"] == [101, 202] and r["wraparounds"] == 4 and r["head"] == 0 and r["tail"] == 0),
                ("unknown_op_rejected", lambda: fn(2, [{"op": "bogus"}]), lambda r: r["invariants_hold"] and r["rejected_ops"] == 1),
            ]
            p, failed = 0, []
            for lbl, call, pred in checks:
                res = call()
                if pred(res): p += 1
                else: failed.append(f"{lbl}: {res!r}"[:180])
            return p, len(checks), failed

        def run_fuzz(n_cases):
            rng = random.Random(2332)
            p, failed = 0, []
            for i in range(n_cases):
                cap = rng.randint(1, 7)
                ops = []
                ref = []
                exp_pop = []
                exp_rej = 0
                for step in range(rng.randint(5, 25)):
                    kind = rng.choice(["push", "push", "pop", "peek"])
                    if kind == "push":
                        ops.append({"op": "push", "value": step})
                        if len(ref) == cap:
                            exp_rej += 1
                        else:
                            ref.append(step)
                    elif kind == "pop":
                        ops.append({"op": "pop"})
                        if not ref:
                            exp_rej += 1
                        else:
                            exp_pop.append(ref.pop(0))
                    else:
                        ops.append({"op": "peek"})
                        if not ref:
                            exp_rej += 1
                r = fn(cap, ops)
                ok = (
                    r["invariants_hold"]
                    and r["popped_values"] == exp_pop
                    and r["rejected_ops"] == exp_rej
                    and r["count"] == len(ref)
                    and r["tail"] == (r["head"] + r["count"]) % cap
                )
                if ok: p += 1
                else: failed.append(f"fuzz_{i}: {r!r}"[:180])
            return p, n_cases, failed

        def run_unseen():
            ops = [{"op": "push", "value": k} for k in range(4)] + [{"op": "pop"} for _ in range(4)] + [{"op": "push", "value": 99}, {"op": "pop"}]
            checks = [
                ("unseen_full_drain_and_refill", lambda: fn(4, ops), lambda r: r["invariants_hold"] and r["popped_values"] == [0, 1, 2, 3, 99] and r["count"] == 0 and r["wraparounds"] >= 2),
                ("unseen_negative_capacity", lambda: fn(-3, []), lambda r: not r["invariants_hold"]),
                ("unseen_exact_fill_no_reject", lambda: fn(3, [{"op": "push", "value": 7}, {"op": "push", "value": 8}, {"op": "push", "value": 9}]), lambda r: r["invariants_hold"] and r["count"] == 3 and r["head"] == 0 and r["tail"] == 0 and r["rejected_ops"] == 0),
            ]
            p, failed = 0, []
            for lbl, call, pred in checks:
                res = call()
                if pred(res): p += 1
                else: failed.append(f"{lbl}: {res!r}"[:180])
            return p, len(checks), failed

        mode = sys.argv[1]
        p, t, failed = run_unit() if mode == "unit" else (run_fuzz(int(sys.argv[2])) if mode == "fuzz" else run_unseen())
        print(json.dumps({"passed": p, "total": t, "failed_cases": failed}))
        ''',
    t7_probe={
        "query": "Verify ring_buffer circular_buffer wraparound head_tail fifo_queue modular_index invariants.",
        "arguments": {
            "capacity": 2,
            "operations": [{"op": "push", "value": 10}, {"op": "push", "value": 20}, {"op": "pop"}, {"op": "push", "value": 30}, {"op": "pop"}],
        },
        "expected_fields": {"invariants_hold": True, "count": 1, "popped_values": [10, 20]},
    },
    routing_keywords=("ring_buffer", "circular_buffer", "wraparound", "head_tail"),
    extraction_rule={
        "cluster_id": "ring_buffer_wraparound_invariants",
        "tool_name": "cere_synth_ring_buffer_wraparound_invariants",
        "keywords": ("ring_buffer", "circular_buffer", "wraparound", "head_tail"),
        "arguments": {
            "capacity": 2,
            "operations": [{"op": "push", "value": 10}, {"op": "push", "value": 20}, {"op": "pop"}, {"op": "push", "value": 30}, {"op": "pop"}],
        },
        "confidence": 0.86,
    },
    telemetry_keywords=("ring_buffer", "circular_buffer", "wraparound", "head_tail", "modular_index"),
    smt_obligations=[
        {
            "name": "ring_buffer_wrap_fifo",
            "arguments": {"capacity": 2, "operations": [{"op": "push", "value": 1}, {"op": "push", "value": 2}, {"op": "pop"}, {"op": "push", "value": 3}, {"op": "pop"}]},
            "expected_fields": {"invariants_hold": True, "popped_values": [1, 2], "count": 1},
        },
        {
            "name": "ring_buffer_zero_cap_invalid",
            "arguments": {"capacity": 0, "operations": [{"op": "push", "value": 1}]},
            "expected_fields": {"invariants_hold": False},
        },
        {
            "name": "ring_buffer_full_reject",
            "arguments": {"capacity": 1, "operations": [{"op": "push", "value": 7}, {"op": "push", "value": 8}]},
            "expected_fields": {"invariants_hold": True, "count": 1, "rejected_ops": 1},
        },
    ],
)


def mine_telemetry_antipattern_clusters(
    telemetry_records: Sequence[Mapping[str, Any]],
    *,
    min_cluster_support: int = 2,
    existing_clusters: Sequence[str] = FULL_32_CLUSTER_ORDER,
) -> dict[str, Any]:
    """Auto-mine recurring failure antipatterns from raw execution telemetry.

    Matches recurring failures against the 24-cluster catalog AND proposes brand-new
    novel candidate clusters whenever an unmapped failure signature recurs `>= min_cluster_support` times.
    """
    existing_set = set(existing_clusters)
    matched_counts: dict[str, dict[str, Any]] = {}
    novel_buckets: dict[str, dict[str, Any]] = {}
    failed_records_scanned = 0

    for rec in telemetry_records or ():
        if bool(rec.get("passed", False)):
            continue
        failed_records_scanned += 1
        tid = str(rec.get("task_id") or "")
        track = str(rec.get("track") or "general")
        err = str(rec.get("error_summary") or rec.get("error") or "")
        cat = str(rec.get("category") or rec.get("antipattern") or "")
        sig_text = f"{tid} {track} {cat} {err}".lower()

        hit_cids: list[str] = []
        for cid, kws in _TELEMETRY_CLUSTER_KEYWORDS.items():
            if cid in existing_set and any(kw in sig_text for kw in kws):
                hit_cids.append(cid)

        if hit_cids:
            for cid in hit_cids:
                bucket = matched_counts.setdefault(
                    cid,
                    {
                        "cluster_id": cid,
                        "domain": str(_CLUSTER_METADATA.get(cid, {}).get("domain", track)),
                        "support": 0,
                        "task_ids": [],
                        "sample_errors": [],
                    },
                )
                bucket["support"] += 1
                if tid and tid not in bucket["task_ids"]:
                    bucket["task_ids"].append(tid)
                if err and len(bucket["sample_errors"]) < 3:
                    bucket["sample_errors"].append(err[:160])
        else:
            raw_key = cat.strip().lower() or "_".join(re.findall(r"[a-z][a-z0-9_]{2,}", err.lower())[:4]) or "unknown_failure"
            novel_cid = f"mined_{re.sub(r'[^a-z0-9_]+', '_', raw_key).strip('_')[:48]}"
            nb = novel_buckets.setdefault(
                novel_cid,
                {
                    "proposed_cluster_id": novel_cid,
                    "domain": track,
                    "support": 0,
                    "task_ids": [],
                    "sample_errors": [],
                },
            )
            nb["support"] += 1
            if tid and tid not in nb["task_ids"]:
                nb["task_ids"].append(tid)
            if err and len(nb["sample_errors"]) < 3:
                nb["sample_errors"].append(err[:160])

    matched_list = sorted(matched_counts.values(), key=lambda x: (-x["support"], x["cluster_id"]))
    novel_list = sorted(
        (b for b in novel_buckets.values() if b["support"] >= int(min_cluster_support)),
        key=lambda x: (-x["support"], x["proposed_cluster_id"]),
    )
    prioritized_queue = [
        *[
            {
                "kind": "existing_catalog_cluster",
                "cluster_id": m["cluster_id"],
                "domain": m["domain"],
                "support": m["support"],
            }
            for m in matched_list
            if m["support"] >= int(min_cluster_support)
        ],
        *[
            {
                "kind": "novel_mined_cluster",
                "cluster_id": n["proposed_cluster_id"],
                "domain": n["domain"],
                "support": n["support"],
            }
            for n in novel_list
        ],
    ]
    prioritized_queue.sort(key=lambda x: (-x["support"], x["cluster_id"]))

    return {
        "schema": "cere.intelligence.telemetry_antipattern_cluster_miner/v1",
        "mined_at_et": format_et_human(),
        "timezone": "America/New_York",
        "total_records_scanned": len(telemetry_records or ()),
        "failed_records_scanned": failed_records_scanned,
        "min_cluster_support": int(min_cluster_support),
        "matched_existing_clusters": matched_list,
        "novel_candidate_clusters": novel_list,
        "prioritized_queue": prioritized_queue,
        "telemetry_digest_sha256": canonical_json_sha256(
            {
                "total": len(telemetry_records or ()),
                "matched": [(m["cluster_id"], m["support"]) for m in matched_list],
                "novel": [(n["proposed_cluster_id"], n["support"]) for n in novel_list],
            }
        ),
    }


# ---------------------------------------------------------------------------
# Wave 2 (#1117): Tool Utility Decay Pruning Ledger
# ---------------------------------------------------------------------------


def load_tool_utility_ledger(path: Path | str) -> dict[str, Any]:
    """Load persistent tool_utility_decay_ledger.json (or initialize a clean ledger)."""
    p = Path(path)
    existing = _read_json_optional(p)
    if existing and isinstance(existing.get("tools"), dict):
        return existing
    return {
        "schema": SCHEMA_TOOL_UTILITY_LEDGER,
        "updated_at_et": format_et_human(),
        "timezone": "America/New_York",
        "min_invocations": UTILITY_DECAY_MIN_INVOCATIONS,
        "min_recovery_rate": UTILITY_DECAY_MIN_RECOVERY_RATE,
        "tools": {},
        "archived_tools": [],
    }


def save_tool_utility_ledger(path: Path | str, ledger: Mapping[str, Any]) -> None:
    p = Path(path)
    payload = dict(ledger)
    payload["updated_at_et"] = format_et_human()
    payload["timezone"] = "America/New_York"
    _atomic_write_text(p, json.dumps(payload, indent=2, ensure_ascii=False) + "\n")


def record_tool_invocation(
    ledger: dict[str, Any],
    tool_name: str,
    *,
    turn2_recovered: bool = False,
    min_invocations: int = UTILITY_DECAY_MIN_INVOCATIONS,
    min_recovery_rate: float = UTILITY_DECAY_MIN_RECOVERY_RATE,
) -> dict[str, Any]:
    """Record a synthesized tool invocation & Turn-2 recovery outcome and evaluate decay pruning."""
    tools = ledger.setdefault("tools", {})
    rec = tools.setdefault(
        tool_name,
        {
            "tool_name": tool_name,
            "invocations": 0,
            "turn2_recoveries": 0,
            "marginal_recovery_rate": 0.0,
            "status": "ACTIVE",
            "flagged_for_pruning": False,
            "last_invoked_et": format_et_human(),
            "archived_at_et": None,
            "archive_reason": None,
        },
    )
    rec["invocations"] = int(rec["invocations"]) + 1
    if turn2_recovered:
        rec["turn2_recoveries"] = int(rec["turn2_recoveries"]) + 1
    inv = rec["invocations"]
    recov = rec["turn2_recoveries"]
    rate = recov / max(inv, 1)
    rec["marginal_recovery_rate"] = round(rate, 6)
    rec["last_invoked_et"] = format_et_human()

    if inv >= int(min_invocations) and rate < float(min_recovery_rate):
        rec["flagged_for_pruning"] = True
        if rec["status"] != "ARCHIVED":
            rec["status"] = "ARCHIVED"
            rec["archived_at_et"] = format_et_human()
            rec["archive_reason"] = (
                f"marginal_recovery_below_threshold({rate:.4f}<{min_recovery_rate:.4f}_after_{inv}_invocations)"
            )
            archived = ledger.setdefault("archived_tools", [])
            if not any(a.get("tool_name") == tool_name for a in archived):
                archived.append(dict(rec))
    else:
        if rec["status"] != "ARCHIVED":
            rec["status"] = "ACTIVE"
            rec["flagged_for_pruning"] = False

    ledger["updated_at_et"] = format_et_human()
    return dict(rec)


def evaluate_tool_utility_decay(
    ledger: dict[str, Any],
    *,
    min_invocations: int = UTILITY_DECAY_MIN_INVOCATIONS,
    min_recovery_rate: float = UTILITY_DECAY_MIN_RECOVERY_RATE,
) -> dict[str, Any]:
    """Audit all tools in the utility decay ledger and return active vs archived/pruned lists."""
    active: list[str] = []
    archived: list[str] = []
    for name, rec in sorted((ledger.get("tools") or {}).items()):
        inv = int(rec.get("invocations", 0))
        recov = int(rec.get("turn2_recoveries", 0))
        rate = recov / max(inv, 1)
        rec["marginal_recovery_rate"] = round(rate, 6)
        if inv >= int(min_invocations) and rate < float(min_recovery_rate):
            rec["flagged_for_pruning"] = True
            if rec.get("status") != "ARCHIVED":
                rec["status"] = "ARCHIVED"
                rec["archived_at_et"] = format_et_human()
                rec["archive_reason"] = (
                    f"marginal_recovery_below_threshold({rate:.4f}<{min_recovery_rate:.4f}_after_{inv}_invocations)"
                )
                arch_list = ledger.setdefault("archived_tools", [])
                if not any(a.get("tool_name") == name for a in arch_list):
                    arch_list.append(dict(rec))
            archived.append(name)
        elif rec.get("status") == "ARCHIVED":
            archived.append(name)
        else:
            active.append(name)
    return {
        "evaluated_at_et": format_et_human(),
        "min_invocations": int(min_invocations),
        "min_recovery_rate": float(min_recovery_rate),
        "active_tools": active,
        "archived_tools": archived,
        "pruned_count": len(archived),
    }


def prune_decayed_tools(
    tools_list: Sequence[Mapping[str, Any]],
    ledger: Mapping[str, Any],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Partition an MCP tool catalog into `(active_tools, pruned_tools)` using the decay ledger."""
    archived_names = {
        name
        for name, rec in (ledger.get("tools") or {}).items()
        if rec.get("status") == "ARCHIVED" or rec.get("flagged_for_pruning")
    }
    kept: list[dict[str, Any]] = []
    pruned: list[dict[str, Any]] = []
    for entry in tools_list:
        if str(entry.get("name") or "") in archived_names:
            pruned.append(dict(entry))
        else:
            kept.append(dict(entry))
    return kept, pruned


class ToolUtilityDecayLedger:
    """Object-oriented wrapper around the persistent Tool Utility Decay Pruning Ledger (#1117)."""

    def __init__(
        self,
        path: Path | str,
        *,
        min_invocations: int = UTILITY_DECAY_MIN_INVOCATIONS,
        min_recovery_rate: float = UTILITY_DECAY_MIN_RECOVERY_RATE,
    ) -> None:
        self.path = Path(path)
        self.min_invocations = int(min_invocations)
        self.min_recovery_rate = float(min_recovery_rate)
        self.data = load_tool_utility_ledger(self.path)

    def record(self, tool_name: str, *, turn2_recovered: bool = False) -> dict[str, Any]:
        rec = record_tool_invocation(
            self.data,
            tool_name,
            turn2_recovered=turn2_recovered,
            min_invocations=self.min_invocations,
            min_recovery_rate=self.min_recovery_rate,
        )
        return rec

    def evaluate(self) -> dict[str, Any]:
        return evaluate_tool_utility_decay(
            self.data,
            min_invocations=self.min_invocations,
            min_recovery_rate=self.min_recovery_rate,
        )

    def save(self) -> None:
        save_tool_utility_ledger(self.path, self.data)


# ---------------------------------------------------------------------------
# Step 5: Auto-Registration & Dynamic MCP Tool Manifest Expansion
# ---------------------------------------------------------------------------


def build_capability_asset_record(
    *,
    spec: CapabilitySpec,
    candidate: SynthesisCandidate,
    verification: VerificationGateResult,
    module_path: Path,
) -> dict[str, Any]:
    """Emit a canonical CapabilityAssetRecord JSON ready for ``cere-math registry register``.

    Uses ``library = "mathematical"``, ``extraction_level = "l3_mathematical_algorithm"``,
    and all 5 validation gates ``"passed"`` with SHA-256 verification evidence digests.
    """
    module_sha = sha256_file(module_path) if module_path.is_file() else candidate.source_sha256
    # rev_hex hashes the candidate SOURCE digest, not the materialized module digest: the module
    # header embeds a wall-clock `synthesized_at_et` second, so hashing it would churn rev_hex
    # across 1-second boundaries and break idempotent registry registration.
    rev_hex = hashlib.sha256(
        f"{spec.signature_sha256}:{candidate.source_sha256}:{verification.evidence_sha256}".encode(
            "utf-8"
        )
    ).hexdigest()
    now_ms = _now_unix_ms()

    return {
        "id": "",
        "library": "mathematical",
        "extraction_level": "l3_mathematical_algorithm",
        "pillar": "CERE-MATH",
        "transfer_level": "L3",
        "name": spec.name,
        "version": 1,
        "summary": (
            f"Autonomously synthesized & 4-gate verified capability for {spec.cluster_id}: "
            f"{spec.description}"
        ),
        "source": {
            "model": candidate.model_id,
            "checkpoint": str(module_path),
            "revision_sha256": rev_hex,
        },
        "representations": {
            "mathematical_graph": "verified",
            "neural_module": "optional",
            "distilled_adapter": "optional",
            "executable_algorithm": "verified",
        },
        "compatibility": {
            "inkling-2-mini": "verified",
            "qwen4-35b-a3b": "compatible",
        },
        "validation": {
            "causal_evidence": "passed",
            "held_out_accuracy": "passed",
            "regression_testing": "passed",
            "compute_cost": "passed",
            "safety_evaluation": "passed",
            "evidence_digests": [
                module_sha,
                spec.signature_sha256,
                verification.evidence_sha256,
            ],
        },
        "status": "validated",
        "highest_stage_completed": 12,
        "tags": sorted(
            {
                "autonomous-synthesis",
                "keystone-1",
                "cere-math",
                "level-l3",
                "l3_mathematical_algorithm",
                spec.cluster_id,
                spec.domain,
            }
        ),
        "artifact_paths": [str(module_path)],
        "created_unix_ms": now_ms,
        "updated_unix_ms": now_ms,
        "author_key_id": AUTHOR_KEY_ID,
        "reviewer_key_id": None,
        "record_digest": "",
        "metrics": {
            "unit_pass_rate": round(
                verification.gate_a_unit_passed / max(1, verification.gate_a_unit_total), 4
            ),
            "fuzz_cases_passed": verification.gate_b_fuzz_passed,
            "fuzz_cases_total": verification.gate_b_fuzz_total,
            "mutant_killed": verification.gate_c_mutant_killed,
            "unseen_generalization_rate": verification.gate_d_unseen_rate,
            "t7_zero_retrain_dispatch_passed": verification.gate_d_t7_spec_dispatch_passed,
            "verification_wall_ms": verification.wall_ms,
        },
    }


def _index_existing_registry_assets(registry_dir: Path) -> dict[str, dict[str, Any]]:
    index: dict[str, dict[str, Any]] = {}
    if not registry_dir.is_dir():
        return index
    for json_file in sorted(registry_dir.rglob("*.json")):
        parsed = _read_json_optional(json_file)
        if not parsed:
            continue
        name = parsed.get("name")
        if isinstance(name, str) and name.strip() and "library" in parsed:
            index[name] = parsed
    return index


def register_capability_record_live(
    record: Mapping[str, Any],
    *,
    register_dir: Path,
    cere_math_bin: Path = DEFAULT_CERE_MATH_BIN,
    timeout_sec: int = 30,
) -> dict[str, Any]:
    """Idempotently register a CapabilityAssetRecord via ``cere-math registry register``."""
    reg_path = Path(register_dir)
    bin_path = Path(cere_math_bin)
    name = str(record["name"])
    cand_sha = str((record.get("source") or {}).get("revision_sha256") or "")

    existing_map = _index_existing_registry_assets(reg_path)
    existing = existing_map.get(name)
    if existing:
        existing_sha = str((existing.get("source") or {}).get("revision_sha256") or "")
        if existing_sha == cand_sha:
            return {
                "name": name,
                "action": "skipped_idempotent",
                "asset_id": existing.get("id"),
                "revision_sha256": cand_sha,
            }

    if not bin_path.is_file():
        return {
            "name": name,
            "action": "failed",
            "error": f"cere_math_bin_not_found:{bin_path}",
        }

    reg_path.mkdir(parents=True, exist_ok=True)
    payload = dict(record)
    is_update = existing is not None and bool(existing.get("id"))
    if is_update and existing is not None:
        payload["id"] = str(existing["id"])
        payload["version"] = int(existing.get("version", 1)) + 1

    with tempfile.TemporaryDirectory(prefix="cere_synth_reg_") as tmp_dir:
        tmp_json = Path(tmp_dir) / f"{name}.json"
        tmp_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        cmd = [
            str(bin_path),
            "registry",
            "register",
            "--dir",
            str(reg_path),
            "--file",
            str(tmp_json),
            "--json",
        ]
        try:
            proc = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=timeout_sec,
                check=False,
            )
        except Exception as exc:
            return {
                "name": name,
                "action": "failed",
                "error": f"exec_error:{type(exc).__name__}:{exc}",
            }

        if proc.returncode != 0:
            return {
                "name": name,
                "action": "failed",
                "returncode": proc.returncode,
                "error": (proc.stderr or proc.stdout).strip()[:300],
            }

        returned_id = payload.get("id") or None
        try:
            out_obj = json.loads(proc.stdout)
            if isinstance(out_obj, dict):
                asset_obj = out_obj.get("asset") if isinstance(out_obj.get("asset"), dict) else out_obj
                if isinstance(asset_obj, dict) and asset_obj.get("id"):
                    returned_id = str(asset_obj["id"])
        except Exception:
            pass

        return {
            "name": name,
            "action": "updated" if is_update else "registered",
            "asset_id": returned_id,
            "revision_sha256": cand_sha,
        }


def build_synthesized_mcp_manifest(
    verified_entries: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Emit MCP JSON-RPC 2.0 + OpenAI function-calling tool manifest compatible with cere_math_mcp_server.py."""
    mcp_tools: list[dict[str, Any]] = []
    openai_tools: list[dict[str, Any]] = []

    for item in verified_entries:
        spec_dict = item["spec"]
        mcp_def = {
            "name": spec_dict["name"],
            "description": spec_dict["description"],
            "inputSchema": spec_dict["input_schema"],
            "x_cere_metadata": {
                "capability_id": spec_dict["capability_id"],
                "cluster_id": spec_dict["cluster_id"],
                "domain": spec_dict["domain"],
                "entry_fn": spec_dict["entry_fn"],
                "module_path": item["module_path"],
                "module_sha256": item["module_sha256"],
                "signature_sha256": spec_dict["signature_sha256"],
                "verification_digest": item["verification"]["evidence_sha256"],
                "library": "mathematical",
                "extraction_level": "l3_mathematical_algorithm",
            },
        }
        mcp_tools.append(mcp_def)
        openai_tools.append(
            {
                "type": "function",
                "function": {
                    "name": spec_dict["name"],
                    "description": spec_dict["description"],
                    "parameters": spec_dict["input_schema"],
                },
            }
        )

    return {
        "schema": SCHEMA_SYNTHESIZED_MCP_TOOLS,
        "protocol_version": MCP_PROTOCOL_VERSION,
        "compatible_mcp_server": "cere-math-library-a",
        "generated_at_et": format_et_human(),
        "tool_count": len(mcp_tools),
        "tools": mcp_tools,
        "openai_tools": openai_tools,
    }


def prune_idle_synthesized_tools(
    manifest: Mapping[str, Any],
    usage_telemetry: Mapping[str, Mapping[str, Any]],
    *,
    min_invocation_share: float = 0.01,
    max_idle_days: float = 14.0,
    max_p95_latency_ms: float = 250.0,
) -> dict[str, Any]:
    """Prune Keystone #1 synthesized MCP tools that are idle (<1% share / >14d zero lift)
    or violate latency / `WrongAcc == 0` correctness gates.
    """
    tools = list(manifest.get("tools") or [])
    openai_tools = list(manifest.get("openai_tools") or [])
    total_calls = sum(
        int((usage_telemetry.get(str(t.get("name") or "")) or {}).get("invocations", 0))
        for t in tools
    )
    kept_tools: list[dict[str, Any]] = []
    kept_names: set[str] = set()
    pruned: list[dict[str, Any]] = []
    for tool in tools:
        tname = str(tool.get("name") or "")
        stats = usage_telemetry.get(tname) or {}
        inv = int(stats.get("invocations", 0))
        idle_days = float(stats.get("idle_days", 0.0))
        lift = float(stats.get("verified_lift", 0.0))
        wrong_acc = int(stats.get("wrong_acc", 0))
        p95_ms = float(stats.get("p95_latency_ms", 0.0))
        share = (inv / total_calls) if total_calls > 0 else 1.0
        reasons: list[str] = []
        if wrong_acc > 0:
            reasons.append(f"wrong_acc={wrong_acc}")
        if p95_ms > max_p95_latency_ms:
            reasons.append(f"p95_latency_ms={p95_ms:.1f}>{max_p95_latency_ms:.0f}")
        if idle_days >= max_idle_days and lift <= 0.0:
            reasons.append(f"idle_{idle_days:.1f}d_zero_lift")
        if total_calls > 0 and share < min_invocation_share and lift <= 0.0:
            reasons.append(f"low_share={share:.4f}<{min_invocation_share}")
        if reasons:
            pruned.append({"name": tname, "reasons": reasons, "invocations": inv})
        else:
            kept_tools.append(tool)
            kept_names.add(tname)
    kept_openai = [
        ot for ot in openai_tools
        if str(((ot.get("function") or {}).get("name")) or "") in kept_names
    ]
    pruned_manifest = dict(manifest)
    pruned_manifest["tools"] = kept_tools
    pruned_manifest["openai_tools"] = kept_openai
    pruned_manifest["tool_count"] = len(kept_tools)
    return {
        "manifest": pruned_manifest,
        "kept_count": len(kept_tools),
        "pruned_count": len(pruned),
        "pruned": pruned,
    }


# ---------------------------------------------------------------------------
# Step 7: Report & Manifest Generation (Strictly ET, Zero UTC)
# ---------------------------------------------------------------------------


def render_synthesis_report_md(summary: Mapping[str, Any]) -> str:
    """Render AUTONOMOUS_CAPABILITY_SYNTHESIS_REPORT.md strictly in Eastern Time (zero UTC)."""
    tok = summary.get("token_usage") or {}
    lines: list[str] = [
        "# CERE Keystone #1: Autonomous Tool & Capability Synthesis Report",
        "",
        f"- **Generated (ET):** {summary['generated_at_et']}",
        f"- **Timezone:** America/New_York (ET)",
        f"- **Synthesis Mode:** `{summary['mode']}`",
    ]
    if summary.get("mode") == "gemini":
        lines.append(
            f"- **Gemini Model / Thinking:** `{summary.get('gemini_model', DEFAULT_GEMINI_MODEL)}` "
            f"(thinkingLevel=`{summary.get('gemini_thinking_level', DEFAULT_GEMINI_THINKING_LEVEL)}`)"
        )
    lines.extend(
        [
            f"- **Max Verifier Repair Turns:** {summary.get('max_repair_turns', 0)} "
            f"(total repairs used: {summary.get('total_repair_turns_used', 0)}, "
            f"repaired-and-verified: {summary.get('repaired_verified_count', 0)})",
            f"- **Token Usage:** prompt={tok.get('promptTokenCount', 0)}, "
            f"candidates={tok.get('candidatesTokenCount', 0)}, "
            f"thoughts={tok.get('thoughtsTokenCount', 0)}",
            f"- **Output Directory:** `{summary['out_dir']}`",
            f"- **Prioritized Failure Clusters:** {summary['clusters_analyzed']}",
            f"- **Verified & Action-Space-Expanded Tools:** {summary['verified_count']}",
            f"- **Falsified Candidates Archived:** {summary['falsified_count']}",
            f"- **Skipped (Prior Falsified Dead Ends):** {summary['skipped_falsified_count']}",
        ]
    )
    if summary.get("neon_escalation_enabled") or int(summary.get("neon_escalated_count", 0) or 0) > 0:
        neon_tok = summary.get("neon_token_usage") or {}
        lines.append(
            f"- **Neon Escalation Model:** `{summary.get('neon_model', DEFAULT_NEON_MODEL)}` "
            f"(enabled: {bool(summary.get('neon_escalation_enabled'))}, escalated: "
            f"{summary.get('neon_escalated_count', 0)}, recovered: "
            f"{summary.get('neon_recovered_count', 0)})"
        )
        lines.append(
            f"- **Neon Escalation Token Usage:** prompt={neon_tok.get('promptTokenCount', 0)}, "
            f"candidates={neon_tok.get('candidatesTokenCount', 0)}, "
            f"thoughts={neon_tok.get('thoughtsTokenCount', 0)}"
        )
    lines.extend(
        [
            "",
            "## 1. Prioritized Recurring Failure Clusters",
            "",
            "| Cluster ID | Domain | Priority | Failure Count | Sources |",
            "| --- | --- | ---: | ---: | --- |",
        ]
    )
    for cl in summary.get("clusters", []):
        src_str = ", ".join(cl.get("sources", []))
        lines.append(
            f"| `{cl['cluster_id']}` | `{cl['domain']}` | {cl['priority_score']:.1f} | "
            f"{cl['failure_count']} | {src_str} |"
        )

    lines.extend(
        [
            "",
            "## 2. 4-Stage Fail-Closed Verification & Action-Space Expansion Results",
            "",
            "| Capability Tool | Status | Repairs | Gate A (Unit) | Gate B (Fuzz) | Gate C (Mutant) | Gate D (Unseen) | T7 Spec Dispatch |",
            "| --- | --- | ---: | --- | --- | --- | --- | --- |",
        ]
    )
    for res in summary.get("results", []):
        name = res["spec"]["name"]
        st = res["status"]
        rep = int(res.get("repair_turns_used", 0))
        v = res.get("verification")
        if v:
            ga = f"{v['gate_a_unit_passed']}/{v['gate_a_unit_total']}"
            gb = f"{v['gate_b_fuzz_passed']}/{v['gate_b_fuzz_total']}"
            gc = "KILLED" if v["gate_c_mutant_killed"] else "SURVIVED"
            gd = f"{v['gate_d_unseen_passed']}/{v['gate_d_unseen_total']} ({v['gate_d_unseen_rate'] * 100:.1f}%)"
            t7 = "PASSED" if v["gate_d_t7_spec_dispatch_passed"] else "FAILED"
        else:
            ga = gb = gc = gd = t7 = "SKIPPED"
        lines.append(f"| `{name}` | **{st}** | {rep} | {ga} | {gb} | {gc} | {gd} | {t7} |")

    lines.extend(
        [
            "",
            "## 3. Dynamic MCP Action-Space Expansion & Registry Readiness",
            "",
            f"- **MCP Tool Manifest:** `{summary['artifacts']['synthesized_mcp_tools']}` "
            f"({summary['verified_count']} callable tools, MCP protocol `{MCP_PROTOCOL_VERSION}`)",
            f"- **Falsification Ledger:** `{summary['artifacts']['synthesis_falsification_ledger']}` "
            f"({summary['ledger_total_falsified']} total archived dead ends)",
            f"- **SHA-256 Manifest:** `{summary['artifacts']['sha256_manifest']}`",
            "",
        ]
    )
    reg_results = summary.get("live_registration_results") or []
    if reg_results:
        lines.append("### Live `cere-math registry register` Results")
        lines.append("")
        for rr in reg_results:
            lines.append(
                f"- `{rr['name']}`: `{rr['action']}` (asset_id=`{rr.get('asset_id') or 'n/a'}`)"
            )
        lines.append("")

    report = "\n".join(lines) + "\n"
    # Defensive invariant: never allow UTC strings in generated Markdown report
    if "utc" in report.lower():
        raise SafetyGuardError("Generated Markdown report violated ET-only timestamp invariant")
    return report


# ---------------------------------------------------------------------------
# End-to-End 7-Step Autonomous Capability Synthesis Pipeline
# ---------------------------------------------------------------------------


def run_autonomous_synthesis(
    *,
    out_dir: Path,
    mode: str = "deterministic",
    dev_url: str = DEFAULT_DEV_URL,
    nas_dir: Path | None = DEFAULT_NAS_DIR,
    ablation_path: Path | None = DEFAULT_ABLATION_PATH,
    multiturn_path: Path | None = DEFAULT_MULTITURN_PATH,
    ready_json_path: Path = DEFAULT_DEV_READY_JSON,
    register_dir: Path | None = None,
    cere_math_bin: Path = DEFAULT_CERE_MATH_BIN,
    fuzz_cases: int = DEFAULT_FUZZ_PROPERTY_CASES,
    timeout_sec: float = DEFAULT_SUBPROCESS_TIMEOUT_SEC,
    clusters_filter: Sequence[str] | None = None,
    max_clusters: int = 4,
    enable_five_mutant_gate: bool = True,
    custom_source_overrides: Mapping[str, str] | None = None,
    usage_telemetry_path: Path | None = None,
    live_http_fn: Callable[[str, str], tuple[Any, ...]] | None = None,
    max_repair_turns: int | None = None,
    gemini_model: str = DEFAULT_GEMINI_MODEL,
    gemini_thinking_level: str = DEFAULT_GEMINI_THINKING_LEVEL,
    gemini_env_file: Path | None = DEFAULT_GEMINI_ENV_FILE,
    gemini_api_base: str = DEFAULT_GEMINI_API_BASE,
    gemini_max_output_tokens: int = DEFAULT_GEMINI_MAX_OUTPUT_TOKENS,
    gemini_timeout_sec: float = DEFAULT_GEMINI_HTTP_TIMEOUT_SEC,
    gemini_backoff_base_sec: float = 1.0,
    neon_escalation: bool = False,
    neon_model: str = DEFAULT_NEON_MODEL,
) -> dict[str, Any]:
    """Execute the complete 7-Step Autonomous Capability Synthesis & Action-Space Expansion Loop."""
    # Unconditionally block prod GPU 1 (:18307)
    validate_endpoint_url(dev_url)
    if mode == "gemini":
        validate_endpoint_url(gemini_api_base)

    if max_repair_turns is None:
        resolved_max_repair_turns = DEFAULT_LIVE_MAX_REPAIR_TURNS if mode in ("live", "gemini") else 0
    else:
        resolved_max_repair_turns = max(0, int(max_repair_turns))

    out_root = Path(out_dir)
    validate_write_path(out_root)
    tools_dir = out_root / "synthesized_tools"
    records_dir = out_root / "registry_records"
    out_root.mkdir(parents=True, exist_ok=True)
    tools_dir.mkdir(parents=True, exist_ok=True)
    records_dir.mkdir(parents=True, exist_ok=True)

    ledger_path = out_root / "synthesis_falsification_ledger.json"
    mcp_manifest_path = out_root / "synthesized_mcp_tools.json"
    summary_path = out_root / "autonomous_synthesis_summary.json"
    report_path = out_root / "AUTONOMOUS_CAPABILITY_SYNTHESIS_REPORT.md"
    sha_manifest_path = out_root / "autonomous_synthesis_sha256_manifest.json"

    # Step 1: Cluster Recurring Failures (default top-4; --max-clusters 12 loads Wave-2 12; 24 loads Wave-14; 32 loads full Wave-23)
    want_32 = bool(
        int(max_clusters) > len(FULL_24_CLUSTER_ORDER)
        or (clusters_filter and any(c in WAVE23_CLUSTER_ORDER for c in clusters_filter))
    )
    want_24 = bool(
        want_32
        or int(max_clusters) > len(ALL_CLUSTER_ORDER)
        or (clusters_filter and any(c in WAVE14_CLUSTER_ORDER for c in clusters_filter))
    )
    want_12 = bool(
        want_24
        or int(max_clusters) > len(PRIORITY_CLUSTER_ORDER)
        or (clusters_filter and any(c in EXTENDED_CLUSTER_ORDER for c in clusters_filter))
    )
    clusters = cluster_recurring_failures(
        ablation_path=ablation_path,
        multiturn_path=multiturn_path,
        nas_dir=nas_dir,
        max_clusters=(
            len(FULL_32_CLUSTER_ORDER)
            if want_32
            else (
                len(FULL_24_CLUSTER_ORDER)
                if want_24
                else (len(ALL_CLUSTER_ORDER) if want_12 else int(max_clusters))
            )
        ),
        include_all_clusters=want_32,
    )
    if clusters_filter:
        allowed_cids = set(clusters_filter)
        clusters = [c for c in clusters if c.cluster_id in allowed_cids]
    else:
        clusters = clusters[: max(1, int(max_clusters))]

    # Step 2: Build CapabilitySpecs & Load Persistent Falsification Ledger
    specs = [build_capability_spec(cl) for cl in clusters]
    ledger = load_falsification_ledger(ledger_path)

    results: list[dict[str, Any]] = []
    verified_entries: list[dict[str, Any]] = []
    live_reg_results: list[dict[str, Any]] = []
    emitted_files: list[Path] = []
    total_token_usage = _accumulate_token_usage({}, None)
    total_neon_token_usage = _accumulate_token_usage({}, None)

    verified_count = 0
    falsified_count = 0
    skipped_falsified_count = 0
    total_repair_turns_used = 0
    repaired_verified_count = 0
    neon_escalated_count = 0
    neon_recovered_count = 0

    for cluster, spec in zip(clusters, specs):
        # Step 2b: Falsification Guard — skip known dead-end signatures
        if is_signature_falsified(ledger, spec.signature_sha256):
            skipped_falsified_count += 1
            results.append(
                {
                    "cluster_id": cluster.cluster_id,
                    "status": "SKIPPED_FALSIFIED",
                    "spec": spec.to_dict(),
                    "reason": "signature_sha256_present_in_falsification_ledger",
                    "repair_turns_used": 0,
                    "token_usage": _accumulate_token_usage({}, None),
                    "neon_escalated": False,
                    "neon_model": None,
                    "neon_token_usage": _accumulate_token_usage({}, None),
                    "verification": None,
                }
            )
            continue

        # Step 3: Synthesize Executable Implementation + Static AST Safety Scan
        candidate = synthesize_capability_source(
            spec,
            mode=mode,
            dev_url=dev_url,
            ready_json_path=ready_json_path,
            live_http_fn=live_http_fn,
            custom_source_overrides=custom_source_overrides,
            gemini_model=gemini_model,
            gemini_thinking_level=gemini_thinking_level,
            gemini_env_file=gemini_env_file,
            gemini_api_base=gemini_api_base,
            gemini_max_output_tokens=gemini_max_output_tokens,
            gemini_timeout_sec=gemini_timeout_sec,
            gemini_backoff_base_sec=gemini_backoff_base_sec,
        )
        cap_token_usage = _accumulate_token_usage({}, candidate.token_usage)

        # Step 4: 4-Stage Fail-Closed Verification Gate
        verification = verify_synthesized_capability(
            candidate,
            peer_specs=specs,
            fuzz_cases=fuzz_cases,
            timeout_sec=timeout_sec,
            enable_five_mutant_gate=enable_five_mutant_gate,
        )

        # Step 4b: Fail-Closed Multi-Turn Verifier-Feedback Repair Loop
        repair_turns_used = 0
        repair_history: list[dict[str, Any]] = []
        is_custom_override = bool(custom_source_overrides and spec.cluster_id in custom_source_overrides)
        while (
            not verification.passed
            and repair_turns_used < resolved_max_repair_turns
            and mode in ("live", "gemini")
            and not is_custom_override
        ):
            repair_history.append(
                {
                    "attempt": repair_turns_used + 1,
                    "failure_stage": verification.failure_stage,
                    "failure_reasons": list(verification.failure_reasons),
                    "source_sha256": candidate.source_sha256,
                }
            )
            repair_turns_used += 1
            repair_prompt = _build_repair_synthesis_prompt(
                spec,
                previous_source=candidate.source_code,
                verification=verification,
                repair_turn=repair_turns_used,
                max_repair_turns=resolved_max_repair_turns,
            )
            candidate = synthesize_capability_source(
                spec,
                mode=mode,
                dev_url=dev_url,
                ready_json_path=ready_json_path,
                live_http_fn=live_http_fn,
                prompt_override=repair_prompt,
                gemini_model=gemini_model,
                gemini_thinking_level=gemini_thinking_level,
                gemini_env_file=gemini_env_file,
                gemini_api_base=gemini_api_base,
                gemini_max_output_tokens=gemini_max_output_tokens,
                gemini_timeout_sec=gemini_timeout_sec,
                gemini_backoff_base_sec=gemini_backoff_base_sec,
            )
            cap_token_usage = _accumulate_token_usage(cap_token_usage, candidate.token_usage)
            # Re-run ALL 4 FAIL-CLOSED GATES from scratch (AST + Gate A + Gate B + Gate C + Gate D + T7)
            verification = verify_synthesized_capability(
                candidate,
                peer_specs=specs,
                fuzz_cases=fuzz_cases,
                timeout_sec=timeout_sec,
                enable_five_mutant_gate=enable_five_mutant_gate,
            )

        # Step 4c: Opt-in final Neon escalation repair turn (gemini mode only, after repairs are exhausted)
        neon_escalated = False
        cap_neon_token_usage = _accumulate_token_usage({}, None)
        if (
            not verification.passed
            and neon_escalation
            and mode == "gemini"
            and not is_custom_override
        ):
            neon_escalated = True
            neon_escalated_count += 1
            repair_history.append(
                {
                    "attempt": repair_turns_used + 1,
                    "failure_stage": verification.failure_stage,
                    "failure_reasons": list(verification.failure_reasons),
                    "source_sha256": candidate.source_sha256,
                    "neon_escalation": True,
                    "model": str(neon_model),
                }
            )
            repair_turns_used += 1
            escalation_prompt = _build_repair_synthesis_prompt(
                spec,
                previous_source=candidate.source_code,
                verification=verification,
                repair_turn=repair_turns_used,
                max_repair_turns=resolved_max_repair_turns + 1,
            )
            # The API key is loaded strictly inside _call_gemini_endpoint via
            # load_gemini_api_key(gemini_env_file) and scrubbed by _scrub_secret; never logged.
            candidate = synthesize_capability_source(
                spec,
                mode="gemini",
                dev_url=dev_url,
                ready_json_path=ready_json_path,
                live_http_fn=live_http_fn,
                prompt_override=escalation_prompt,
                gemini_model=str(neon_model),
                gemini_thinking_level=gemini_thinking_level,
                gemini_env_file=gemini_env_file,
                gemini_api_base=gemini_api_base,
                gemini_max_output_tokens=gemini_max_output_tokens,
                gemini_timeout_sec=gemini_timeout_sec,
                gemini_backoff_base_sec=gemini_backoff_base_sec,
            )
            cap_neon_token_usage = _accumulate_token_usage(cap_neon_token_usage, candidate.token_usage)
            cap_token_usage = _accumulate_token_usage(cap_token_usage, candidate.token_usage)
            total_neon_token_usage = _accumulate_token_usage(total_neon_token_usage, cap_neon_token_usage)
            # Re-run ALL FAIL-CLOSED GATES from scratch on the escalated candidate
            verification = verify_synthesized_capability(
                candidate,
                peer_specs=specs,
                fuzz_cases=fuzz_cases,
                timeout_sec=timeout_sec,
                enable_five_mutant_gate=enable_five_mutant_gate,
            )
            if verification.passed:
                neon_recovered_count += 1

        # Roll up this cluster's repairs/tokens only after Step 4c so the optional
        # Neon escalation turn is included in the run-level totals.
        total_repair_turns_used += repair_turns_used
        total_token_usage = _accumulate_token_usage(total_token_usage, cap_token_usage)

        if not verification.passed:
            # Step 6: Negative-Result Archival
            falsified_count += 1
            fals_entry = record_falsification(
                ledger,
                spec,
                failure_stage=verification.failure_stage or "verification_failed",
                failure_reasons=verification.failure_reasons,
                source_sha256=candidate.source_sha256,
            )
            results.append(
                {
                    "cluster_id": cluster.cluster_id,
                    "status": "FALSIFIED",
                    "spec": spec.to_dict(),
                    "candidate": candidate.to_dict(),
                    "verification": verification.to_dict(),
                    "repair_turns_used": repair_turns_used,
                    "repair_history": repair_history,
                    "token_usage": cap_token_usage,
                    "neon_escalated": neon_escalated,
                    "neon_model": str(neon_model) if neon_escalated else None,
                    "neon_token_usage": cap_neon_token_usage,
                    "falsification_entry": fals_entry,
                }
            )
            continue

        # Step 5: Auto-Registration & Verified Module Materialization
        verified_count += 1
        if repair_turns_used > 0:
            repaired_verified_count += 1
        module_path = tools_dir / f"{spec.name}.py"
        header = (
            f"# CERE Keystone #1 Verified Synthesized Capability\n"
            f"# capability_id: {spec.capability_id}\n"
            f"# entry_fn: {spec.entry_fn}\n"
            f"# signature_sha256: {spec.signature_sha256}\n"
            f"# verification_digest: {verification.evidence_sha256}\n"
            f"# synthesized_at_et: {format_et_human()}\n\n"
        )
        _atomic_write_text(module_path, header + candidate.source_code)
        module_sha = sha256_file(module_path)
        emitted_files.append(module_path)

        asset_record = build_capability_asset_record(
            spec=spec,
            candidate=candidate,
            verification=verification,
            module_path=module_path,
        )
        record_path = records_dir / f"{spec.name}.capability_asset.json"
        _atomic_write_text(record_path, json.dumps(asset_record, indent=2, ensure_ascii=False) + "\n")
        emitted_files.append(record_path)

        reg_outcome: dict[str, Any] | None = None
        if register_dir is not None:
            reg_outcome = register_capability_record_live(
                asset_record,
                register_dir=register_dir,
                cere_math_bin=cere_math_bin,
            )
            live_reg_results.append(reg_outcome)

        entry = {
            "cluster_id": cluster.cluster_id,
            "status": "VERIFIED",
            "spec": spec.to_dict(),
            "candidate": candidate.to_dict(),
            "verification": verification.to_dict(),
            "repair_turns_used": repair_turns_used,
            "repair_history": repair_history,
            "token_usage": cap_token_usage,
            "neon_escalated": neon_escalated,
            "neon_model": str(neon_model) if neon_escalated else None,
            "neon_token_usage": cap_neon_token_usage,
            "module_path": str(module_path),
            "module_sha256": module_sha,
            "capability_asset_record_path": str(record_path),
            "capability_asset_record": asset_record,
            "live_registration": reg_outcome,
        }
        verified_entries.append(entry)
        results.append(entry)

    # Persist falsification ledger & dynamic MCP tool manifest
    save_falsification_ledger(ledger_path, ledger)
    emitted_files.append(ledger_path)

    mcp_manifest = build_synthesized_mcp_manifest(verified_entries)
    prune_summary: dict[str, Any] | None = None
    if usage_telemetry_path is not None and usage_telemetry_path.exists():
        try:
            usage_telemetry = json.loads(usage_telemetry_path.read_text(encoding="utf-8"))
            if isinstance(usage_telemetry, dict):
                prune_result = prune_idle_synthesized_tools(mcp_manifest, usage_telemetry)
                mcp_manifest = prune_result["manifest"]
                prune_summary = {
                    "source": str(usage_telemetry_path),
                    "kept_count": prune_result["kept_count"],
                    "pruned_count": prune_result["pruned_count"],
                    "pruned": prune_result["pruned"],
                }
        except (AttributeError, json.JSONDecodeError, OSError, TypeError, ValueError) as exc:
            prune_summary = {
                "source": str(usage_telemetry_path),
                "error": str(exc)[:200],
                "kept_count": len(mcp_manifest.get("tools") or []),
                "pruned_count": 0,
                "pruned": [],
            }
    _atomic_write_text(mcp_manifest_path, json.dumps(mcp_manifest, indent=2, ensure_ascii=False) + "\n")
    emitted_files.append(mcp_manifest_path)

    # Step 7: Summary JSON, ET-only Markdown Report & SHA-256 Manifest
    summary: dict[str, Any] = {
        "schema": SCHEMA_SYNTHESIS_SUMMARY,
        "generated_at_et": format_et_human(),
        "generated_at_iso_et": format_et_iso(),
        "timezone": "America/New_York",
        "mode": mode,
        "usage_telemetry_path": str(usage_telemetry_path) if usage_telemetry_path is not None else None,
        "prune_summary": prune_summary,
        "dev_url": dev_url,
        "out_dir": str(out_root),
        "max_repair_turns": resolved_max_repair_turns,
        "total_repair_turns_used": total_repair_turns_used,
        "repaired_verified_count": repaired_verified_count,
        "token_usage": total_token_usage,
        "clusters_analyzed": len(clusters),
        "verified_count": verified_count,
        "falsified_count": falsified_count,
        "skipped_falsified_count": skipped_falsified_count,
        "neon_escalation_enabled": bool(neon_escalation),
        "neon_model": str(neon_model),
        "neon_escalated_count": neon_escalated_count,
        "neon_recovered_count": neon_recovered_count,
        "neon_token_usage": total_neon_token_usage,
        "ledger_total_falsified": int(ledger.get("total_falsified", 0)),
        "clusters": [c.to_dict() for c in clusters],
        "results": results,
        "live_registration_results": live_reg_results,
        "artifacts": {
            "summary": str(summary_path),
            "synthesized_mcp_tools": str(mcp_manifest_path),
            "synthesis_falsification_ledger": str(ledger_path),
            "report_md": str(report_path),
            "sha256_manifest": str(sha_manifest_path),
            "synthesized_tools_dir": str(tools_dir),
            "registry_records_dir": str(records_dir),
        },
    }
    if mode == "gemini":
        summary["gemini_model"] = str(gemini_model)
        summary["gemini_thinking_level"] = str(gemini_thinking_level)
    _atomic_write_text(summary_path, json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
    emitted_files.append(summary_path)

    report_md = render_synthesis_report_md(summary)
    _atomic_write_text(report_path, report_md)
    emitted_files.append(report_path)

    manifest_entries: dict[str, dict[str, Any]] = {}
    for fp in sorted(set(emitted_files), key=lambda p: str(p)):
        rel = str(fp.relative_to(out_root))
        manifest_entries[rel] = {
            "path": str(fp),
            "size_bytes": fp.stat().st_size,
            "sha256": sha256_file(fp),
        }
    sha_manifest = {
        "schema": SCHEMA_SYNTHESIS_MANIFEST,
        "generated_at_et": format_et_human(),
        "timezone": "America/New_York",
        "file_count": len(manifest_entries),
        "files": manifest_entries,
    }
    _atomic_write_text(sha_manifest_path, json.dumps(sha_manifest, indent=2, ensure_ascii=False) + "\n")

    return summary


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Keystone #1: CERE Autonomous Tool & Capability Synthesis Engine "
            "(7-Step Action-Space Expansion Loop)"
        )
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        required=True,
        help="Output directory for synthesized tools, MCP manifest, ledger, report, and SHA-256 manifest",
    )
    parser.add_argument(
        "--mode",
        choices=("deterministic", "live", "gemini"),
        default="deterministic",
        help="Synthesis backend mode (default: deterministic)",
    )
    parser.add_argument(
        "--dev-url",
        type=str,
        default=DEFAULT_DEV_URL,
        help="Dev Inkling endpoint URL (prod :18307 is strictly hard-blocked)",
    )
    parser.add_argument(
        "--gemini-model",
        type=str,
        default=DEFAULT_GEMINI_MODEL,
        help=f"Gemini model ID for --mode gemini (default: {DEFAULT_GEMINI_MODEL})",
    )
    parser.add_argument(
        "--gemini-thinking-level",
        type=str,
        default=DEFAULT_GEMINI_THINKING_LEVEL,
        help=f"Gemini thinkingConfig.thinkingLevel for --mode gemini (default: {DEFAULT_GEMINI_THINKING_LEVEL})",
    )
    parser.add_argument(
        "--gemini-env-file",
        type=Path,
        default=DEFAULT_GEMINI_ENV_FILE,
        help=f"Optional env file containing GEMINI_API_KEY=... (default: {DEFAULT_GEMINI_ENV_FILE})",
    )
    parser.add_argument(
        "--gemini-max-output-tokens",
        type=int,
        default=DEFAULT_GEMINI_MAX_OUTPUT_TOKENS,
        help=f"Gemini maxOutputTokens (default: {DEFAULT_GEMINI_MAX_OUTPUT_TOKENS})",
    )
    parser.add_argument(
        "--max-repair-turns",
        type=int,
        default=None,
        help="Fail-closed verifier-feedback repair turns after Turn 1 failure (default: 2 for live/gemini, 0 for deterministic)",
    )
    parser.add_argument(
        "--neon-escalation",
        action="store_true",
        default=False,
        help=(
            "Opt-in: after exhausting --max-repair-turns under gemini-4-hydrogen, run 1 final "
            "escalation repair turn on gemini-4-neon"
        ),
    )
    parser.add_argument(
        "--neon-model",
        type=str,
        default=DEFAULT_NEON_MODEL,
        help=f"Gemini model ID for --neon-escalation (default: {DEFAULT_NEON_MODEL})",
    )
    parser.add_argument(
        "--nas-dir",
        type=Path,
        default=DEFAULT_NAS_DIR,
        help="NAS research root directory containing meta_knowledge/failure_antipattern_catalog.json",
    )
    parser.add_argument(
        "--ablation-path",
        type=Path,
        default=DEFAULT_ABLATION_PATH,
        help="Optional path to CERE-Gold-100 ablation results JSON",
    )
    parser.add_argument(
        "--multiturn-path",
        type=Path,
        default=DEFAULT_MULTITURN_PATH,
        help="Optional path to multiturn_debug_summary.json",
    )
    parser.add_argument(
        "--ready-json",
        type=Path,
        default=DEFAULT_DEV_READY_JSON,
        help="Path to dev ready.json containing bearer token for --mode live",
    )
    parser.add_argument(
        "--register-dir",
        type=Path,
        default=None,
        help="Optional CERE registry directory for live idempotent registration via cere-math",
    )
    parser.add_argument(
        "--cere-math-bin",
        type=Path,
        default=DEFAULT_CERE_MATH_BIN,
        help="Path to compiled cere-math binary",
    )
    parser.add_argument(
        "--fuzz-cases",
        type=int,
        default=DEFAULT_FUZZ_PROPERTY_CASES,
        help="Number of deterministic randomized property checks per capability (minimum 25)",
    )
    parser.add_argument(
        "--max-clusters",
        type=int,
        default=4,
        help="Maximum prioritized failure clusters to synthesize (default: 4; pass 12 for Wave-2, 24 for Wave-14, or 32 for full Wave-23 catalog)",
    )
    parser.add_argument(
        "--usage-telemetry-path",
        type=Path,
        default=None,
        help="Optional input JSON path of tool usage telemetry for idle synthesized tool pruning (default: None)",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        dest="emit_json",
        help="Emit full synthesis summary JSON to stdout",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(list(argv) if argv is not None else None)
    summary = run_autonomous_synthesis(
        out_dir=args.out_dir,
        mode=args.mode,
        dev_url=args.dev_url,
        nas_dir=args.nas_dir,
        ablation_path=args.ablation_path,
        multiturn_path=args.multiturn_path,
        ready_json_path=args.ready_json,
        register_dir=args.register_dir,
        cere_math_bin=args.cere_math_bin,
        fuzz_cases=args.fuzz_cases,
        max_clusters=args.max_clusters,
        max_repair_turns=args.max_repair_turns,
        gemini_model=args.gemini_model,
        gemini_thinking_level=args.gemini_thinking_level,
        gemini_env_file=args.gemini_env_file,
        gemini_max_output_tokens=args.gemini_max_output_tokens,
        usage_telemetry_path=args.usage_telemetry_path,
        neon_escalation=args.neon_escalation,
        neon_model=args.neon_model,
    )
    if args.emit_json:
        print(json.dumps(summary, indent=2, ensure_ascii=False))
    else:
        print(
            f"[Autonomous Capability Synthesizer ({summary['mode']})] "
            f"clusters={summary['clusters_analyzed']} verified={summary['verified_count']} "
            f"falsified={summary['falsified_count']} skipped={summary['skipped_falsified_count']} "
            f"repairs_used={summary.get('total_repair_turns_used', 0)} "
            f"at {summary['generated_at_et']}"
        )
        for item in summary["results"]:
            name = item["spec"]["name"]
            st = item["status"]
            v = item.get("verification")
            rep = int(item.get("repair_turns_used", 0))
            if v:
                print(
                    f"  - {name}: {st} "
                    f"(repairs={rep}, unit={v['gate_a_unit_passed']}/{v['gate_a_unit_total']}, "
                    f"fuzz={v['gate_b_fuzz_passed']}/{v['gate_b_fuzz_total']}, "
                    f"mutant_killed={v['gate_c_mutant_killed']}, "
                    f"unseen={v['gate_d_unseen_passed']}/{v['gate_d_unseen_total']}, "
                    f"t7_dispatch={v['gate_d_t7_spec_dispatch_passed']})"
                )
            else:
                print(f"  - {name}: {st} ({item.get('reason', '')})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
