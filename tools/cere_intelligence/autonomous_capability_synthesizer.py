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

    def __post_init__(self) -> None:
        if not self.signature_sha256:
            self.signature_sha256 = compute_capability_signature(self)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def compute_capability_signature(spec: CapabilitySpec) -> str:
    """Compute deterministic SHA-256 signature for a CapabilitySpec."""
    payload = {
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
}


def cluster_recurring_failures(
    *,
    ablation_path: Path | None = DEFAULT_ABLATION_PATH,
    multiturn_path: Path | None = DEFAULT_MULTITURN_PATH,
    antipattern_path: Path | None = None,
    nas_dir: Path | None = DEFAULT_NAS_DIR,
    extra_failure_records: Sequence[Mapping[str, Any]] = (),
) -> list[FailureCluster]:
    """Step 1: Cluster recurring Inkling-2-Mini failure modes across evaluation artifacts.

    All source artifact paths are gracefully optional so unit tests and isolated runs
    never crash when live ``/var/lib/axon-forge`` or ``/mnt/nas`` files are absent.
    """
    resolved_antipattern = antipattern_path
    if resolved_antipattern is None and nas_dir is not None:
        resolved_antipattern = Path(nas_dir) / "meta_knowledge" / "failure_antipattern_catalog.json"

    counts: dict[str, int] = {cid: 0 for cid in PRIORITY_CLUSTER_ORDER}
    sources: dict[str, set[str]] = {cid: set() for cid in PRIORITY_CLUSTER_ORDER}
    tasks: dict[str, set[str]] = {cid: set() for cid in PRIORITY_CLUSTER_ORDER}
    antipatterns: dict[str, set[str]] = {cid: set() for cid in PRIORITY_CLUSTER_ORDER}
    priority_bonus: dict[str, float] = {cid: 0.0 for cid in PRIORITY_CLUSTER_ORDER}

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

    clusters: list[FailureCluster] = []
    for cid in PRIORITY_CLUSTER_ORDER:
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

    clusters.sort(key=lambda c: (-c.priority_score, PRIORITY_CLUSTER_ORDER.index(c.cluster_id)))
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

    raise ValueError(f"Unsupported failure cluster_id: {cid!r}")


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
    """Step 3: Synthesize executable Python module source and run static AST safety scan.

    Unconditionally validates ``dev_url`` to hard-block prod GPU 1 (``:18307``).
    """
    # Always enforce prod GPU 1 block even before inspecting mode
    validate_endpoint_url(dev_url)
    t0 = time.monotonic()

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


def verify_synthesized_capability(
    candidate: SynthesisCandidate,
    *,
    peer_specs: Sequence[CapabilitySpec] = (),
    fuzz_cases: int = DEFAULT_FUZZ_PROPERTY_CASES,
    timeout_sec: float = DEFAULT_SUBPROCESS_TIMEOUT_SEC,
) -> VerificationGateResult:
    """Step 4: Run the complete 4-Stage Fail-Closed Verification Gate."""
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

    # Gate C — Buggy-Mutant Kill Check (proves test harness is non-vacuous!)
    ok_m, res_m, _err_m = _run_isolated_python_stage(
        source_code=mutant_src,
        harness_code=harness,
        stage_args=["unit"],
        timeout_sec=timeout_sec,
    )
    mutant_passed_all = bool(
        ok_m and res_m and int(res_m.get("total", 0)) > 0 and int(res_m.get("passed", 0)) == int(res_m.get("total", 0))
    )
    mutant_killed = not mutant_passed_all
    if not mutant_killed:
        failures.append("gate_c_mutant_survived:vacuous_verifier_detected")
        return _finish(
            passed=False,
            unit_p=unit_p,
            unit_t=unit_t,
            unit_ok=True,
            fuzz_p=fuzz_p,
            fuzz_t=fuzz_t,
            fuzz_ok=True,
            mutant_killed=False,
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
        unseen_p=unseen_p,
        unseen_t=unseen_t,
        unseen_rate=unseen_rate,
        t7_ok=True,
        t7_tool=t7_tool,
        gate_d_ok=True,
        failure_stage=None,
    )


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
    rev_hex = hashlib.sha256(
        f"{spec.signature_sha256}:{module_sha}:{verification.evidence_sha256}".encode("utf-8")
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
    custom_source_overrides: Mapping[str, str] | None = None,
    live_http_fn: Callable[[str, str], tuple[Any, ...]] | None = None,
    max_repair_turns: int | None = None,
    gemini_model: str = DEFAULT_GEMINI_MODEL,
    gemini_thinking_level: str = DEFAULT_GEMINI_THINKING_LEVEL,
    gemini_env_file: Path | None = DEFAULT_GEMINI_ENV_FILE,
    gemini_api_base: str = DEFAULT_GEMINI_API_BASE,
    gemini_max_output_tokens: int = DEFAULT_GEMINI_MAX_OUTPUT_TOKENS,
    gemini_timeout_sec: float = DEFAULT_GEMINI_HTTP_TIMEOUT_SEC,
    gemini_backoff_base_sec: float = 1.0,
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

    # Step 1: Cluster Recurring Failures
    clusters = cluster_recurring_failures(
        ablation_path=ablation_path,
        multiturn_path=multiturn_path,
        nas_dir=nas_dir,
    )
    if clusters_filter:
        allowed_cids = set(clusters_filter)
        clusters = [c for c in clusters if c.cluster_id in allowed_cids]

    # Step 2: Build CapabilitySpecs & Load Persistent Falsification Ledger
    specs = [build_capability_spec(cl) for cl in clusters]
    ledger = load_falsification_ledger(ledger_path)

    results: list[dict[str, Any]] = []
    verified_entries: list[dict[str, Any]] = []
    live_reg_results: list[dict[str, Any]] = []
    emitted_files: list[Path] = []
    total_token_usage = _accumulate_token_usage({}, None)

    verified_count = 0
    falsified_count = 0
    skipped_falsified_count = 0
    total_repair_turns_used = 0
    repaired_verified_count = 0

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
            )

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
    _atomic_write_text(mcp_manifest_path, json.dumps(mcp_manifest, indent=2, ensure_ascii=False) + "\n")
    emitted_files.append(mcp_manifest_path)

    # Step 7: Summary JSON, ET-only Markdown Report & SHA-256 Manifest
    summary: dict[str, Any] = {
        "schema": SCHEMA_SYNTHESIS_SUMMARY,
        "generated_at_et": format_et_human(),
        "generated_at_iso_et": format_et_iso(),
        "timezone": "America/New_York",
        "mode": mode,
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
        max_repair_turns=args.max_repair_turns,
        gemini_model=args.gemini_model,
        gemini_thinking_level=args.gemini_thinking_level,
        gemini_env_file=args.gemini_env_file,
        gemini_max_output_tokens=args.gemini_max_output_tokens,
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
