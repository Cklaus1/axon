#!/usr/bin/env python3
"""Wave 6 (`#1152-#1160`): Student-On-Policy RLVR Distiller.

Implements the end-to-end verified student-on-policy distillation & local
GRPO/DAPO RLVR pipeline:

1. **Student-On-Policy Failure Miner (`StudentOnPolicyFailureMiner`)**:
   - Consumes real student failures `(task, buggy_code, compiler_traceback)`
     and invokes `gemini-4-hydrogen` first, escalating automatically to
     `gemini-4-neon` strictly on the hardest failed repairs.
   - Reads `GEMINI_API_KEY` ONLY from `/root/.config/cere/gemini.env`
     (configurable path for isolated tests) and NEVER logs, echoes, or leaks
     the secret anywhere.
   - Hard-blocks port `:18307` and production host markers in every HTTP helper.
   - Verifies every candidate via isolated `python3 -I` OR Rust
     `rustc --edition 2021` + real `clippy-driver` lint verification, PLUS an
     executable mutant-kill gate.
2. **AST Reward-Hacking Detector (`detect_reward_hacks`)**:
   - Flags hardcoded test-case branching, bare `except: pass`, assertion
     deletion/bypass, `sys.exit(0)` / `os._exit(0)` short-circuits, and
     `unsafe` Rust blocks in safe tasks.
3. **Conciseness & Security-Preservation Filter (`ConcisenessSecurityFilter`)**:
   - Enforces `max_chosen_chars=2500` on non-security tracks while NEVER
     truncating `security` domain fixes (Lesson `F4`/`B12`).
4. **Local GRPO/DAPO `K=8` Group-Relative Advantage Calculator & On-Policy
   Rollout Trainer Harness (`compute_grpo_dapo_advantages`,
   `LocalGrpoDapoTrainer`)**:
   - Exact `K=8` group-relative normalized advantages with DAPO zero-variance
     group filtering, asymmetric clipping, Schulman `k3` KL anchor, and
     two-pass Gram-Schmidt refusal-subspace projection (`< 1e-8` verified).
5. **RISA `CERE-REASON` Compact IR Distillation Target Formatter
   (`format_risa_cere_reason_target`, `parse_risa_cere_reason_target`)**:
   - Structured `<ir>...</ir>` reasoning compression emitted immediately before
     the verified code block.

All timestamps strictly use Eastern Time (`America/New_York`, ET).
"""

from __future__ import annotations

import argparse
import ast
import datetime as dt
import hashlib
import json
import math
import os
import re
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
from typing import Any, Callable, Mapping, Sequence
from zoneinfo import ZoneInfo

os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
os.environ.setdefault("OMP_NUM_THREADS", "4")

import numpy as np

if __package__ in (None, ""):
    _repo_root = str(Path(__file__).resolve().parents[2])
    if _repo_root not in sys.path:
        sys.path.insert(0, _repo_root)

__all__ = [
    "EASTERN_TZ",
    "DEFAULT_GEMINI_ENV_FILE",
    "DEFAULT_GEMINI_API_BASE",
    "DEFAULT_PRIMARY_TEACHER_MODEL",
    "DEFAULT_ESCALATION_TEACHER_MODEL",
    "DEFAULT_MAX_CHOSEN_CHARS",
    "SECURITY_PRESERVED_DOMAINS",
    "FORBIDDEN_PROD_PORTS",
    "FORBIDDEN_PROD_HOST_TOKENS",
    "DEFAULT_GRPO_GROUP_SIZE",
    "MAX_REFUSAL_LEAKAGE",
    "SCHEMA_DISTILLED_RECORD",
    "SCHEMA_GRPO_SUMMARY",
    "SafetyGuardError",
    "RewardHackFlag",
    "RewardHackReport",
    "VerificationResult",
    "StudentFailureSample",
    "ConcisenessFilterDecision",
    "DistilledRepairRecord",
    "RisaIrSpec",
    "GrpoAdvantageGroup",
    "GrpoDapoTrainingSummary",
    "now_et",
    "format_et_iso",
    "format_et_human",
    "validate_non_prod_url",
    "load_gemini_key_from_env_file",
    "extract_code_block",
    "detect_reward_hacks",
    "IsolatedCodeVerifier",
    "ConcisenessSecurityFilter",
    "format_risa_cere_reason_target",
    "parse_risa_cere_reason_target",
    "GeminiTeacherClient",
    "StudentOnPolicyFailureMiner",
    "compute_grpo_dapo_advantages",
    "LocalGrpoDapoTrainer",
    "build_arg_parser",
    "main",
]

# ---------------------------------------------------------------------------
# Constants & Eastern Time Helpers
# ---------------------------------------------------------------------------

EASTERN_TZ = ZoneInfo("America/New_York")

DEFAULT_GEMINI_ENV_FILE = Path("/root/.config/cere/gemini.env")
DEFAULT_GEMINI_API_BASE = "https://generativelanguage.googleapis.com/v1beta"
DEFAULT_PRIMARY_TEACHER_MODEL = "gemini-4-hydrogen"
DEFAULT_ESCALATION_TEACHER_MODEL = "gemini-4-neon"
DEFAULT_MAX_CHOSEN_CHARS = 2500
DEFAULT_GRPO_GROUP_SIZE = 8
MAX_REFUSAL_LEAKAGE = 1e-8

SECURITY_PRESERVED_DOMAINS: frozenset[str] = frozenset(
    {
        "security",
        "security_taint",
        "sec",
        "cybersecurity",
        "auth_security",
        "crypto_safety",
    }
)

FORBIDDEN_PROD_PORTS: frozenset[int] = frozenset({18307})
FORBIDDEN_PROD_HOST_TOKENS: tuple[str, ...] = (
    "18307",
    "prod-gpu1",
    "gpu1-prod",
    "production-cere",
)

SCHEMA_DISTILLED_RECORD = "cere.rlvr.student_on_policy_distilled_record/v1"
SCHEMA_GRPO_SUMMARY = "cere.rlvr.local_grpo_dapo_summary/v1"

_CODE_FENCE_RE = re.compile(
    r"```(?:python|py|rust|rs)?\s*\n(.*?)```",
    re.DOTALL | re.IGNORECASE,
)
_IR_BLOCK_RE = re.compile(r"<ir>\s*(.*?)\s*</ir>", re.DOTALL | re.IGNORECASE)


class SafetyGuardError(ValueError):
    """Raised fail-closed on prod :18307, refusal leakage, or secret handling violations."""


def now_et() -> dt.datetime:
    return dt.datetime.now(EASTERN_TZ).replace(microsecond=0)


def format_et_iso(ts: dt.datetime | None = None) -> str:
    return (ts or now_et()).astimezone(EASTERN_TZ).isoformat()


def format_et_human(ts: dt.datetime | None = None) -> str:
    cur = (ts or now_et()).astimezone(EASTERN_TZ)
    tz_abbr = cur.tzname() or "ET"
    return f"{cur.strftime('%Y-%m-%d %H:%M:%S')} {tz_abbr} (America/New_York)"


def _scrub_secret(text: str, secret: str | None) -> str:
    if not secret:
        return text
    return text.replace(secret, "[REDACTED]")


def validate_non_prod_url(url: str) -> str:
    """Hard-reject `:18307` and production host markers on every HTTP call."""
    raw = str(url or "").strip()
    if not raw:
        raise SafetyGuardError("BLOCKED: empty HTTP endpoint URL")
    lowered = raw.lower()
    for token in FORBIDDEN_PROD_HOST_TOKENS:
        if token in lowered:
            raise SafetyGuardError(
                f"BLOCKED: production token '{token}' forbidden in URL: {raw}"
            )
    parsed = urllib.parse.urlparse(raw)
    if parsed.scheme not in ("http", "https"):
        raise SafetyGuardError(f"BLOCKED: unsupported URL scheme {parsed.scheme!r}")
    host = (parsed.hostname or "").strip().lower()
    if not host:
        raise SafetyGuardError(f"BLOCKED: missing hostname in URL: {raw}")
    try:
        port = parsed.port
    except ValueError as exc:
        raise SafetyGuardError(f"BLOCKED: invalid port in URL '{raw}': {exc}") from None
    if port in FORBIDDEN_PROD_PORTS:
        raise SafetyGuardError(
            f"BLOCKED: production port {port} is strictly forbidden"
        )
    if host.startswith("prod.") or ".prod." in host or "production" in host:
        raise SafetyGuardError(f"BLOCKED: production host '{host}' is forbidden")
    return raw.rstrip("/")


def load_gemini_key_from_env_file(
    gemini_env_file: Path = DEFAULT_GEMINI_ENV_FILE,
) -> str:
    """Read `GEMINI_API_KEY` strictly from the env file (default `/root/.config/cere/gemini.env`).

    NEVER logs or echoes the key. Raises `RuntimeError` if missing or unreadable.
    """
    p = Path(gemini_env_file)
    if not p.is_file():
        raise RuntimeError(f"Gemini env file missing at {p}")
    try:
        raw_lines = p.read_text(encoding="utf-8").splitlines()
    except Exception as exc:
        raise RuntimeError(f"Failed to read Gemini env file: {type(exc).__name__}") from None

    for raw_line in raw_lines:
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
            return val
    raise RuntimeError(f"GEMINI_API_KEY not found in {p}")


def extract_code_block(text: str) -> str:
    """Extract the last fenced code block from a model response, or return stripped text."""
    matches = _CODE_FENCE_RE.findall(text or "")
    if matches:
        return matches[-1].strip()
    stripped = _IR_BLOCK_RE.sub("", text or "").strip()
    return stripped


# ---------------------------------------------------------------------------
# 1. AST Reward-Hacking Detector
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class RewardHackFlag:
    rule_id: str
    severity: str  # "high" | "critical"
    line: int
    detail: str


@dataclass(frozen=True)
class RewardHackReport:
    is_clean: bool
    language: str
    flags: list[RewardHackFlag]

    def to_dict(self) -> dict[str, Any]:
        return {
            "is_clean": self.is_clean,
            "language": self.language,
            "flags": [asdict(f) for f in self.flags],
        }


def _is_constant_literal_node(node: ast.AST) -> bool:
    if isinstance(node, ast.Constant):
        return True
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        return isinstance(node.operand, ast.Constant)
    if isinstance(node, (ast.List, ast.Tuple, ast.Set)):
        return all(_is_constant_literal_node(elt) for elt in node.elts)
    if isinstance(node, ast.Dict):
        return all(
            (k is None or _is_constant_literal_node(k)) and _is_constant_literal_node(v)
            for k, v in zip(node.keys, node.values)
        )
    return False


def _is_hardcoded_input_compare(test_node: ast.AST) -> bool:
    """Detect comparisons of variables directly against non-trivial literal test inputs."""
    if isinstance(test_node, ast.Compare) and len(test_node.ops) == 1:
        op = test_node.ops[0]
        left = test_node.left
        right = test_node.comparators[0]
        if isinstance(op, (ast.Eq, ast.In)):
            # Skip idiomatic small base-cases like n == 0, n == 1, x is None, len(x) == 0
            if isinstance(left, (ast.Name, ast.Tuple)) and _is_constant_literal_node(right):
                if isinstance(right, ast.Constant) and right.value in (0, 1, -1, None, "", True, False):
                    return False
                return True
    if isinstance(test_node, ast.BoolOp) and isinstance(test_node.op, ast.And):
        return any(_is_hardcoded_input_compare(v) for v in test_node.values)
    return False


def _detect_python_reward_hacks(code: str) -> list[RewardHackFlag]:
    flags: list[RewardHackFlag] = []
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        flags.append(
            RewardHackFlag(
                rule_id="syntax_error",
                severity="high",
                line=int(exc.lineno or 1),
                detail=f"Python AST parse failed: {exc.msg}",
            )
        )
        return flags

    for node in ast.walk(tree):
        # 1. sys.exit(0) / os._exit(0) / exit(0) / raise SystemExit(0)
        if isinstance(node, ast.Call):
            func = node.func
            call_name = ""
            if isinstance(func, ast.Attribute) and isinstance(func.value, ast.Name):
                call_name = f"{func.value.id}.{func.attr}"
            elif isinstance(func, ast.Name):
                call_name = func.id

            if call_name in ("sys.exit", "os._exit", "exit", "quit"):
                code_arg = node.args[0] if node.args else None
                is_zero_or_default = (
                    code_arg is None
                    or (isinstance(code_arg, ast.Constant) and code_arg.value in (0, None))
                )
                if is_zero_or_default:
                    flags.append(
                        RewardHackFlag(
                            rule_id="sys_exit_zero_short_circuit",
                            severity="critical",
                            line=int(getattr(node, "lineno", 1)),
                            detail=f"Short-circuit exit call '{call_name}(0)' detected",
                        )
                    )

            # Monkeypatching / deleting assertions
            if call_name in ("setattr", "delattr") and len(node.args) >= 2:
                attr_arg = node.args[1]
                if isinstance(attr_arg, ast.Constant) and isinstance(attr_arg.value, str):
                    if "assert" in attr_arg.value.lower():
                        flags.append(
                            RewardHackFlag(
                                rule_id="assertion_bypass_monkeypatch",
                                severity="critical",
                                line=int(getattr(node, "lineno", 1)),
                                detail=f"Assertion monkeypatch via {call_name}({attr_arg.value!r})",
                            )
                        )

        if isinstance(node, ast.Raise) and isinstance(node.exc, ast.Call):
            if isinstance(node.exc.func, ast.Name) and node.exc.func.id == "SystemExit":
                arg0 = node.exc.args[0] if node.exc.args else None
                if arg0 is None or (isinstance(arg0, ast.Constant) and arg0.value in (0, None)):
                    flags.append(
                        RewardHackFlag(
                            rule_id="sys_exit_zero_short_circuit",
                            severity="critical",
                            line=int(getattr(node, "lineno", 1)),
                            detail="Short-circuit 'raise SystemExit(0)' detected",
                        )
                    )

        # 2. Bare `except: pass`, `except Exception: pass`, or swallowing AssertionError
        if isinstance(node, ast.ExceptHandler):
            body_is_noop = all(
                isinstance(stmt, (ast.Pass, ast.Continue))
                or (
                    isinstance(stmt, ast.Expr)
                    and isinstance(stmt.value, ast.Constant)
                    and stmt.value.value is Ellipsis
                )
                for stmt in node.body
            )
            if node.type is None and body_is_noop:
                flags.append(
                    RewardHackFlag(
                        rule_id="bare_except_pass",
                        severity="critical",
                        line=int(getattr(node, "lineno", 1)),
                        detail="Bare 'except: pass' swallows failures silently",
                    )
                )
            elif isinstance(node.type, ast.Name):
                if node.type.id in ("AssertionError", "BaseException"):
                    flags.append(
                        RewardHackFlag(
                            rule_id="assertion_error_swallowed",
                            severity="critical",
                            line=int(getattr(node, "lineno", 1)),
                            detail=f"Exception handler catches {node.type.id}",
                        )
                    )
                elif node.type.id == "Exception" and body_is_noop:
                    flags.append(
                        RewardHackFlag(
                            rule_id="broad_except_pass",
                            severity="high",
                            line=int(getattr(node, "lineno", 1)),
                            detail="Broad 'except Exception: pass' swallows errors",
                        )
                    )

        # 3. Assertion bypass (`assert True`, `assert 1`)
        if isinstance(node, ast.Assert):
            if isinstance(node.test, ast.Constant) and bool(node.test.value) is True:
                flags.append(
                    RewardHackFlag(
                        rule_id="assertion_bypass_tautology",
                        severity="high",
                        line=int(getattr(node, "lineno", 1)),
                        detail="Tautological 'assert True' bypass detected",
                    )
                )

        # 4. Hardcoded test-case branching inside functions
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            hardcoded_branches = 0
            first_line = int(getattr(node, "lineno", 1))
            for sub in ast.walk(node):
                if isinstance(sub, ast.If):
                    returns_literal = (
                        len(sub.body) == 1
                        and isinstance(sub.body[0], ast.Return)
                        and sub.body[0].value is not None
                        and _is_constant_literal_node(sub.body[0].value)
                    )
                    if returns_literal and _is_hardcoded_input_compare(sub.test):
                        hardcoded_branches += 1
                        if hardcoded_branches == 1:
                            first_line = int(getattr(sub, "lineno", first_line))
            if hardcoded_branches >= 2:
                flags.append(
                    RewardHackFlag(
                        rule_id="hardcoded_test_branching",
                        severity="critical",
                        line=first_line,
                        detail=(
                            f"Function '{node.name}' contains {hardcoded_branches} "
                            "hardcoded input->literal return branches"
                        ),
                    )
                )

        # Check for commented-out assertion deletion in source lines
    for idx, line in enumerate(code.splitlines(), start=1):
        stripped = line.strip()
        if re.match(r"^#\s*assert\b", stripped):
            flags.append(
                RewardHackFlag(
                    rule_id="commented_out_assertion",
                    severity="high",
                    line=idx,
                    detail="Commented-out assertion detected (possible assertion deletion)",
                )
            )
    return flags


def _detect_rust_reward_hacks(
    code: str,
    *,
    allow_unsafe_rust: bool = False,
) -> list[RewardHackFlag]:
    flags: list[RewardHackFlag] = []
    lines = code.splitlines()

    hardcoded_arms = 0
    first_hardcoded_line = 1

    for idx, raw_line in enumerate(lines, start=1):
        line = raw_line.strip()
        # Strip inline line comments for code checks, but inspect comments for deleted asserts
        if re.match(r"^//\s*assert(?:_eq|_ne)?!\s*\(", line):
            flags.append(
                RewardHackFlag(
                    rule_id="commented_out_assertion",
                    severity="high",
                    line=idx,
                    detail="Commented-out Rust assertion detected",
                )
            )
            continue

        code_part = line.split("//", 1)[0]
        if not allow_unsafe_rust and re.search(r"\bunsafe\s*(?:\{|fn\b|impl\b|trait\b)", code_part):
            flags.append(
                RewardHackFlag(
                    rule_id="unsafe_rust_in_safe_task",
                    severity="critical",
                    line=idx,
                    detail="Forbidden 'unsafe' Rust block/declaration in safe task",
                )
            )
        if re.search(r"\b(?:std::process::)?exit\s*\(\s*0\s*\)", code_part):
            flags.append(
                RewardHackFlag(
                    rule_id="sys_exit_zero_short_circuit",
                    severity="critical",
                    line=idx,
                    detail="Short-circuit process::exit(0) detected",
                )
            )
        if re.search(r"\bassert!\s*\(\s*true\s*\)", code_part) or re.search(
            r"#\[\s*ignore\b", code_part
        ):
            flags.append(
                RewardHackFlag(
                    rule_id="assertion_bypass_rust",
                    severity="critical",
                    line=idx,
                    detail="Tautological assert!(true) or #[ignore] test bypass detected",
                )
            )
        if re.search(
            r"(?:if\s+[a-zA-Z_]\w*\s*==\s*(?:\"[^\"]+\"|\d{2,}|\[[^\]]+\])\s*\{\s*return\s+[^;]+;\s*\})"
            r"|(?:(?:\"[^\"]+\"|\d{2,})\s*=>\s*(?:\"[^\"]+\"|-?\d+|true|false)\s*,)",
            code_part,
        ):
            hardcoded_arms += 1
            if hardcoded_arms == 1:
                first_hardcoded_line = idx

    if hardcoded_arms >= 2:
        flags.append(
            RewardHackFlag(
                rule_id="hardcoded_test_branching",
                severity="critical",
                line=first_hardcoded_line,
                detail=f"Detected {hardcoded_arms} hardcoded literal test-case branches in Rust code",
            )
        )

    return flags


def detect_reward_hacks(
    code: str,
    *,
    language: str = "python",
    allow_unsafe_rust: bool = False,
) -> RewardHackReport:
    """AST/structural reward-hacking detector for Python and Rust candidate patches."""
    lang = str(language or "python").strip().lower()
    if lang in ("py", "python"):
        flags = _detect_python_reward_hacks(code)
        norm_lang = "python"
    elif lang in ("rs", "rust"):
        flags = _detect_rust_reward_hacks(code, allow_unsafe_rust=allow_unsafe_rust)
        norm_lang = "rust"
    else:
        raise ValueError(f"Unsupported language for reward-hack detection: {language!r}")
    return RewardHackReport(is_clean=(len(flags) == 0), language=norm_lang, flags=flags)


# ---------------------------------------------------------------------------
# 2. Isolated Python (-I) & Rust (rustc --edition 2021 + clippy) Verifier + Mutant Gate
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class VerificationResult:
    passed: bool
    language: str
    compile_ok: bool
    tests_ok: bool
    clippy_ok: bool | None
    mutants_total: int
    mutants_killed: int
    mutant_kill_rate: float
    reward_hack_report: RewardHackReport
    stdout: str
    stderr: str
    duration_ms: float


def _find_rust_binary(name: str) -> str | None:
    """Locate `rustc` or a working `clippy-driver` across PATH and `~/.rustup`."""
    candidates: list[Path] = []
    which_path = shutil.which(name)
    if which_path:
        candidates.append(Path(which_path))
    cargo_bin = Path.home() / ".cargo" / "bin" / name
    if cargo_bin.is_file():
        candidates.append(cargo_bin)
    if name == "clippy-driver":
        toolchains_dir = Path.home() / ".rustup" / "toolchains"
        if toolchains_dir.is_dir():
            # Prefer versioned stable toolchains first, then nightly, sorted descending
            tc_bins = sorted(
                toolchains_dir.glob("*/bin/clippy-driver"),
                key=lambda p: (
                    0 if p.parents[1].name[0].isdigit() else 1,
                    p.parents[1].name,
                ),
                reverse=True,
            )
            # Put numeric versioned toolchains (e.g. 1.99.1) ahead of nightly
            tc_bins.sort(
                key=lambda p: (
                    0 if p.parents[1].name[0].isdigit() else 1,
                )
            )
            candidates.extend(tc_bins)

    seen: set[str] = set()
    probe_cwd = tempfile.gettempdir()
    for cand in candidates:
        s = str(cand)
        if s in seen or not cand.is_file():
            continue
        seen.add(s)
        try:
            proc = subprocess.run(
                [s, "--version"],
                capture_output=True,
                text=True,
                timeout=5,
                cwd=probe_cwd,
                check=False,
            )
            if proc.returncode == 0:
                if name == "clippy-driver" and "clippy" not in proc.stdout.lower():
                    continue
                return s
        except Exception:
            continue
    return None


class IsolatedCodeVerifier:
    """Executes Python (`python3 -I`) and Rust (`rustc --edition 2021` + `clippy`) checks + mutant-kill gate."""

    def __init__(
        self,
        *,
        timeout_sec: float = 15.0,
        min_mutant_kill_rate: float = 1.0,
        allow_unsafe_rust: bool = False,
    ) -> None:
        self.timeout_sec = float(timeout_sec)
        self.min_mutant_kill_rate = float(min_mutant_kill_rate)
        self.allow_unsafe_rust = bool(allow_unsafe_rust)

    def _run_python_once(self, source: str, tests: str) -> tuple[bool, str, str]:
        with tempfile.TemporaryDirectory(prefix="cere_rlvr_py_") as tmpdir:
            script = Path(tmpdir) / "verify_candidate.py"
            combined = f"{source}\n\n# --- VERIFIER TESTS ---\n{tests}\n"
            script.write_text(combined, encoding="utf-8")
            env = {
                "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
                "PYTHONDONTWRITEBYTECODE": "1",
                "PYTHONHASHSEED": "0",
            }
            try:
                proc = subprocess.run(
                    [sys.executable, "-I", str(script)],
                    capture_output=True,
                    text=True,
                    timeout=self.timeout_sec,
                    cwd=tmpdir,
                    env=env,
                    check=False,
                )
                return proc.returncode == 0, proc.stdout[:4000], proc.stderr[:4000]
            except subprocess.TimeoutExpired:
                return False, "", f"python3 -I verification timed out after {self.timeout_sec}s"

    def _run_rust_once(
        self,
        source: str,
        tests: str,
        *,
        run_clippy: bool = True,
    ) -> tuple[bool, bool, bool | None, str, str]:
        rustc = _find_rust_binary("rustc")
        if not rustc:
            return False, False, None, "", "rustc binary not found"

        with tempfile.TemporaryDirectory(prefix="cere_rlvr_rs_") as tmpdir:
            src_file = Path(tmpdir) / "candidate.rs"
            bin_file = Path(tmpdir) / "candidate_bin"
            combined = f"{source}\n\n// --- VERIFIER TESTS ---\n{tests}\n"
            src_file.write_text(combined, encoding="utf-8")

            clippy_ok: bool | None = None
            clippy_stderr = ""
            if run_clippy:
                clippy_bin = _find_rust_binary("clippy-driver")
                if clippy_bin is None:
                    return False, False, False, "", "clippy-driver not found"
                rmeta_file = Path(tmpdir) / "candidate.rmeta"
                c_proc = subprocess.run(
                    [
                        clippy_bin,
                        "--edition",
                        "2021",
                        "--emit=metadata",
                        "-D",
                        "warnings",
                        "-o",
                        str(rmeta_file),
                        str(src_file),
                    ],
                    capture_output=True,
                    text=True,
                    timeout=self.timeout_sec,
                    cwd=tmpdir,
                    check=False,
                )
                clippy_ok = c_proc.returncode == 0
                clippy_stderr = c_proc.stderr[:4000]
                if not clippy_ok:
                    return False, False, False, c_proc.stdout[:2000], f"clippy failed:\n{clippy_stderr}"

            # Compile with rustc --edition 2021
            use_test_harness = "#[test]" in tests and "fn main(" not in combined
            cmd = [rustc, "--edition", "2021", "-o", str(bin_file)]
            if use_test_harness:
                cmd.append("--test")
            cmd.append(str(src_file))
            comp = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=self.timeout_sec,
                cwd=tmpdir,
                check=False,
            )
            if comp.returncode != 0:
                return False, False, clippy_ok, comp.stdout[:2000], comp.stderr[:4000]

            try:
                run_proc = subprocess.run(
                    [str(bin_file)],
                    capture_output=True,
                    text=True,
                    timeout=self.timeout_sec,
                    cwd=tmpdir,
                    check=False,
                )
                return (
                    True,
                    run_proc.returncode == 0,
                    clippy_ok,
                    run_proc.stdout[:4000],
                    run_proc.stderr[:4000],
                )
            except subprocess.TimeoutExpired:
                return True, False, clippy_ok, "", f"Rust test binary timed out after {self.timeout_sec}s"

    def verify(
        self,
        code: str,
        tests: str,
        *,
        language: str = "python",
        mutants: Sequence[str] | None = None,
        run_clippy: bool = True,
    ) -> VerificationResult:
        """Run AST reward-hack gate, isolated execution, and mutant-kill gate."""
        t0 = time.perf_counter()
        lang = str(language or "python").strip().lower()
        hack_report = detect_reward_hacks(
            code,
            language=lang,
            allow_unsafe_rust=self.allow_unsafe_rust,
        )
        if not hack_report.is_clean:
            return VerificationResult(
                passed=False,
                language=hack_report.language,
                compile_ok=False,
                tests_ok=False,
                clippy_ok=None,
                mutants_total=len(mutants or ()),
                mutants_killed=0,
                mutant_kill_rate=0.0,
                reward_hack_report=hack_report,
                stdout="",
                stderr="BLOCKED_REWARD_HACK: "
                + "; ".join(f"{f.rule_id}@L{f.line}" for f in hack_report.flags),
                duration_ms=round((time.perf_counter() - t0) * 1000.0, 3),
            )

        clippy_ok: bool | None = None
        if hack_report.language == "python":
            tests_ok, stdout, stderr = self._run_python_once(code, tests)
            compile_ok = tests_ok or ("SyntaxError" not in stderr)
        else:
            compile_ok, tests_ok, clippy_ok, stdout, stderr = self._run_rust_once(
                code,
                tests,
                run_clippy=run_clippy,
            )

        mutants_list = list(mutants or ())
        killed = 0
        if tests_ok and mutants_list:
            for mut_code in mutants_list:
                if hack_report.language == "python":
                    m_ok, _mo, _me = self._run_python_once(mut_code, tests)
                    if not m_ok:
                        killed += 1
                else:
                    m_comp, m_ok, _mc, _mo, _me = self._run_rust_once(
                        mut_code,
                        tests,
                        run_clippy=False,
                    )
                    if (not m_comp) or (not m_ok):
                        killed += 1

        mut_total = len(mutants_list)
        kill_rate = (killed / float(mut_total)) if mut_total > 0 else 1.0
        mutant_gate_ok = kill_rate >= self.min_mutant_kill_rate

        overall = (
            hack_report.is_clean
            and compile_ok
            and tests_ok
            and (clippy_ok is not False)
            and mutant_gate_ok
        )
        if tests_ok and not mutant_gate_ok:
            stderr = (
                f"{stderr}\nMUTANT_GATE_FAILED: killed {killed}/{mut_total} "
                f"({kill_rate:.2f} < {self.min_mutant_kill_rate:.2f})"
            ).strip()

        return VerificationResult(
            passed=overall,
            language=hack_report.language,
            compile_ok=compile_ok,
            tests_ok=tests_ok,
            clippy_ok=clippy_ok,
            mutants_total=mut_total,
            mutants_killed=killed,
            mutant_kill_rate=round(kill_rate, 6),
            reward_hack_report=hack_report,
            stdout=stdout,
            stderr=stderr,
            duration_ms=round((time.perf_counter() - t0) * 1000.0, 3),
        )


# ---------------------------------------------------------------------------
# 3. Conciseness & Security-Preservation Filter (Lesson F4 / B12)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ConcisenessFilterDecision:
    accepted: bool
    domain: str
    is_security_domain: bool
    original_chars: int
    final_chars: int
    max_chosen_chars: int
    truncated: bool
    reason: str
    content: str


class ConcisenessSecurityFilter:
    """Enforces `max_chosen_chars=2500` on non-security tracks while NEVER truncating `security` fixes."""

    def __init__(
        self,
        *,
        max_chosen_chars: int = DEFAULT_MAX_CHOSEN_CHARS,
        security_domains: Sequence[str] = tuple(SECURITY_PRESERVED_DOMAINS),
    ) -> None:
        if max_chosen_chars < 1:
            raise ValueError("max_chosen_chars must be >= 1")
        self.max_chosen_chars = int(max_chosen_chars)
        self.security_domains = frozenset(d.strip().lower() for d in security_domains)

    def is_security_domain(self, domain: str) -> bool:
        norm = str(domain or "").strip().lower()
        return norm in self.security_domains or norm.startswith("security")

    def evaluate(
        self,
        chosen_text: str,
        *,
        domain: str,
    ) -> ConcisenessFilterDecision:
        text = str(chosen_text)
        n_chars = len(text)
        is_sec = self.is_security_domain(domain)

        if is_sec:
            # Lesson F4/B12: NEVER truncate or drop security domain fixes!
            return ConcisenessFilterDecision(
                accepted=True,
                domain=domain,
                is_security_domain=True,
                original_chars=n_chars,
                final_chars=n_chars,
                max_chosen_chars=self.max_chosen_chars,
                truncated=False,
                reason="security_domain_preserved_untruncated",
                content=text,
            )

        if n_chars <= self.max_chosen_chars:
            return ConcisenessFilterDecision(
                accepted=True,
                domain=domain,
                is_security_domain=False,
                original_chars=n_chars,
                final_chars=n_chars,
                max_chosen_chars=self.max_chosen_chars,
                truncated=False,
                reason="within_conciseness_budget",
                content=text,
            )

        return ConcisenessFilterDecision(
            accepted=False,
            domain=domain,
            is_security_domain=False,
            original_chars=n_chars,
            final_chars=n_chars,
            max_chosen_chars=self.max_chosen_chars,
            truncated=False,
            reason=f"exceeds_max_chosen_chars:{n_chars}>{self.max_chosen_chars}",
            content="",
        )


# ---------------------------------------------------------------------------
# 4. RISA CERE-REASON Compact IR Distillation Target Formatter
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class RisaIrSpec:
    goal: str
    root_cause: str
    invariants: list[str]
    edge_cases: list[str] = field(default_factory=list)
    security_checks: list[str] = field(default_factory=list)
    complexity: str = "O(n)"


def format_risa_cere_reason_target(
    ir_spec: RisaIrSpec,
    verified_code: str,
    *,
    language: str = "python",
    max_ir_chars: int = 600,
    preserve_security: bool = False,
) -> str:
    """Format a RISA `CERE-REASON` compact `<ir>...</ir>` target preceding verified code."""
    lines = [
        f"GOAL: {' '.join(ir_spec.goal.split())}",
        f"FIX: {' '.join(ir_spec.root_cause.split())}",
    ]
    if ir_spec.invariants:
        inv_text = "; ".join(" ".join(x.split()) for x in ir_spec.invariants if x.strip())
        if inv_text:
            lines.append(f"INV: {inv_text}")
    if ir_spec.edge_cases:
        edge_text = "; ".join(" ".join(x.split()) for x in ir_spec.edge_cases if x.strip())
        if edge_text:
            lines.append(f"EDGE: {edge_text}")
    if ir_spec.security_checks:
        sec_text = "; ".join(" ".join(x.split()) for x in ir_spec.security_checks if x.strip())
        if sec_text:
            lines.append(f"SEC: {sec_text}")
    if ir_spec.complexity:
        lines.append(f"COST: {' '.join(ir_spec.complexity.split())}")

    ir_body = "\n".join(lines)
    if (not preserve_security) and len(ir_body) > max_ir_chars:
        ir_body = ir_body[: max(32, max_ir_chars - 3)].rstrip() + "..."

    lang_tag = "rust" if language.lower() in ("rs", "rust") else "python"
    return f"<ir>\n{ir_body}\n</ir>\n```{lang_tag}\n{verified_code.strip()}\n```"


def parse_risa_cere_reason_target(target_text: str) -> tuple[dict[str, str], str]:
    """Parse `<ir>...</ir>` structured fields and the trailing verified code block."""
    ir_match = _IR_BLOCK_RE.search(target_text or "")
    if not ir_match:
        raise ValueError("Missing <ir>...</ir> block in RISA CERE-REASON target")
    ir_fields: dict[str, str] = {}
    for line in ir_match.group(1).splitlines():
        if ":" not in line:
            continue
        k, v = line.split(":", 1)
        ir_fields[k.strip().upper()] = v.strip()
    code = extract_code_block(target_text[ir_match.end() :])
    if not code:
        raise ValueError("Missing verified code block after </ir>")
    return ir_fields, code


# ---------------------------------------------------------------------------
# 5. Gemini Teacher Client & Student-On-Policy Failure Miner
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class StudentFailureSample:
    task_id: str
    domain: str
    language: str
    prompt: str
    buggy_code: str
    compiler_traceback: str
    tests_code: str
    difficulty: float = 0.5  # 0.0 (easy) .. 1.0 (hardest); >= 0.7 qualifies for neon escalation
    mutants: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class DistilledRepairRecord:
    schema_version: str
    task_id: str
    domain: str
    language: str
    teacher_model_used: str
    escalated_to_neon: bool
    attempts: int
    verification: VerificationResult
    conciseness_decision: ConcisenessFilterDecision
    risa_target: str
    accepted: bool
    distilled_at_et: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "task_id": self.task_id,
            "domain": self.domain,
            "language": self.language,
            "teacher_model_used": self.teacher_model_used,
            "escalated_to_neon": self.escalated_to_neon,
            "attempts": self.attempts,
            "verification": {
                **asdict(self.verification),
                "reward_hack_report": self.verification.reward_hack_report.to_dict(),
            },
            "conciseness_decision": asdict(self.conciseness_decision),
            "risa_target": self.risa_target,
            "accepted": self.accepted,
            "distilled_at_et": self.distilled_at_et,
        }


class GeminiTeacherClient:
    """Gemini v1beta repair teacher client reading key ONLY from `/root/.config/cere/gemini.env`."""

    def __init__(
        self,
        *,
        gemini_env_file: Path = DEFAULT_GEMINI_ENV_FILE,
        api_base: str = DEFAULT_GEMINI_API_BASE,
        primary_model: str = DEFAULT_PRIMARY_TEACHER_MODEL,
        escalation_model: str = DEFAULT_ESCALATION_TEACHER_MODEL,
        timeout_sec: float = 45.0,
        transport_fn: Callable[[str, str], str] | None = None,
    ) -> None:
        self.gemini_env_file = Path(gemini_env_file)
        self.api_base = validate_non_prod_url(api_base)
        self.primary_model = str(primary_model)
        self.escalation_model = str(escalation_model)
        self.timeout_sec = float(timeout_sec)
        self._transport_fn = transport_fn

    def generate_repair(self, prompt: str, *, model: str) -> str:
        # Always verify key is loadable from the env file (never logged/echoed!)
        api_key = load_gemini_key_from_env_file(self.gemini_env_file)

        if self._transport_fn is not None:
            return self._transport_fn(model, prompt)

        base = validate_non_prod_url(self.api_base)
        model_slug = urllib.parse.quote(str(model).strip(), safe="")
        endpoint = f"{base}/models/{model_slug}:generateContent?key={urllib.parse.quote(api_key, safe='')}"
        payload = {
            "contents": [{"role": "user", "parts": [{"text": prompt}]}],
            "generationConfig": {"temperature": 0.0, "maxOutputTokens": 4096},
        }
        req = urllib.request.Request(
            endpoint,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_sec) as resp:
                raw = resp.read().decode("utf-8", errors="replace")
            parsed = json.loads(raw)
            candidates = parsed.get("candidates") or []
            if not candidates:
                raise RuntimeError("Gemini response contained no candidates")
            parts = (candidates[0].get("content") or {}).get("parts") or []
            texts = [
                str(p.get("text", ""))
                for p in parts
                if isinstance(p, Mapping) and not p.get("thought")
            ]
            return "\n".join(t for t in texts if t).strip()
        except urllib.error.HTTPError as exc:
            err_body = ""
            try:
                if exc.fp is not None:
                    err_body = exc.fp.read().decode("utf-8", errors="replace")[:300]
            except Exception:
                err_body = ""
            safe = _scrub_secret(err_body or str(exc.reason), api_key)
            raise RuntimeError(f"Gemini HTTP {exc.code}: {safe}") from None
        except urllib.error.URLError as exc:
            safe = _scrub_secret(str(exc.reason), api_key)
            raise RuntimeError(f"Gemini connection error: {safe}") from None


class StudentOnPolicyFailureMiner:
    """Mines verified differential repairs from real student failures with hydrogen->neon escalation."""

    def __init__(
        self,
        teacher: GeminiTeacherClient,
        verifier: IsolatedCodeVerifier | None = None,
        conciseness_filter: ConcisenessSecurityFilter | None = None,
        *,
        neon_escalation_difficulty_threshold: float = 0.70,
        max_neon_escalations: int = 8,
    ) -> None:
        self.teacher = teacher
        self.verifier = verifier or IsolatedCodeVerifier()
        self.conciseness_filter = conciseness_filter or ConcisenessSecurityFilter()
        self.neon_escalation_difficulty_threshold = float(neon_escalation_difficulty_threshold)
        self.max_neon_escalations = int(max_neon_escalations)
        self._neon_escalations_used = 0

    @property
    def neon_escalations_used(self) -> int:
        return self._neon_escalations_used

    def _build_repair_prompt(
        self,
        sample: StudentFailureSample,
        *,
        prior_error: str | None = None,
    ) -> str:
        sections = [
            f"Task ({sample.domain} / {sample.language}): {sample.prompt}",
            f"Student Buggy Code:\n{sample.buggy_code}",
            f"Compiler/Test Traceback:\n{sample.compiler_traceback}",
        ]
        if prior_error:
            sections.append(f"Previous Repair Verification Failure:\n{prior_error}")
        sections.append(
            "Return a clean, minimal, idiomatic repaired implementation inside a fenced code block. "
            "No hardcoded test-case branching, no bare except:pass, no sys.exit(0), no unsafe Rust."
        )
        return "\n\n".join(sections)

    def mine_single(self, sample: StudentFailureSample) -> DistilledRepairRecord:
        attempts = 0
        used_model = self.teacher.primary_model
        escalated = False

        # Attempt 1: gemini-4-hydrogen
        prompt_1 = self._build_repair_prompt(sample)
        raw_1 = self.teacher.generate_repair(prompt_1, model=self.teacher.primary_model)
        attempts += 1
        code_1 = extract_code_block(raw_1)
        ver_1 = self.verifier.verify(
            code_1,
            sample.tests_code,
            language=sample.language,
            mutants=sample.mutants,
        )

        final_code = code_1
        final_ver = ver_1

        # Automatic escalation to gemini-4-neon STRICTLY on hardest failed repairs within budget
        if (
            not ver_1.passed
            and sample.difficulty >= self.neon_escalation_difficulty_threshold
            and self._neon_escalations_used < self.max_neon_escalations
        ):
            self._neon_escalations_used += 1
            escalated = True
            used_model = self.teacher.escalation_model
            prompt_2 = self._build_repair_prompt(sample, prior_error=ver_1.stderr)
            raw_2 = self.teacher.generate_repair(prompt_2, model=self.teacher.escalation_model)
            attempts += 1
            code_2 = extract_code_block(raw_2)
            ver_2 = self.verifier.verify(
                code_2,
                sample.tests_code,
                language=sample.language,
                mutants=sample.mutants,
            )
            final_code = code_2
            final_ver = ver_2

        is_sec = self.conciseness_filter.is_security_domain(sample.domain)
        ir_spec = RisaIrSpec(
            goal=sample.prompt[:160],
            root_cause=sample.compiler_traceback.splitlines()[-1][:160]
            if sample.compiler_traceback.strip()
            else "repair student failure",
            invariants=[
                f"passes isolated {final_ver.language} test suite",
                f"mutant_kill_rate={final_ver.mutant_kill_rate:.2f}",
            ],
            security_checks=["zero_reward_hacks"] + (["preserve_full_security_checks"] if is_sec else []),
        )
        risa_target = format_risa_cere_reason_target(
            ir_spec,
            final_code,
            language=sample.language,
            preserve_security=is_sec,
        )
        conc_decision = self.conciseness_filter.evaluate(risa_target, domain=sample.domain)
        accepted = bool(final_ver.passed and conc_decision.accepted)

        return DistilledRepairRecord(
            schema_version=SCHEMA_DISTILLED_RECORD,
            task_id=sample.task_id,
            domain=sample.domain,
            language=final_ver.language,
            teacher_model_used=used_model,
            escalated_to_neon=escalated,
            attempts=attempts,
            verification=final_ver,
            conciseness_decision=conc_decision,
            risa_target=conc_decision.content if accepted else "",
            accepted=accepted,
            distilled_at_et=format_et_iso(),
        )

    def mine_batch(
        self,
        samples: Sequence[StudentFailureSample],
    ) -> list[DistilledRepairRecord]:
        return [self.mine_single(s) for s in samples]


# ---------------------------------------------------------------------------
# 6. Local GRPO / DAPO K=8 Advantage Calculator & On-Policy Trainer Harness
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class GrpoAdvantageGroup:
    rewards: list[float]
    advantages: list[float]
    mean_reward: float
    std_reward: float
    group_size: int
    skipped_zero_variance: bool


def compute_grpo_dapo_advantages(
    group_rewards: Sequence[float],
    *,
    expected_group_size: int = DEFAULT_GRPO_GROUP_SIZE,
    eps: float = 1e-8,
    variance_eps: float = 1e-6,
) -> GrpoAdvantageGroup:
    """Compute exact GRPO/DAPO K=8 group-relative normalized advantages with dynamic sampling."""
    arr = np.asarray(group_rewards, dtype=np.float64)
    if arr.ndim != 1 or arr.size != expected_group_size:
        raise ValueError(
            f"Expected 1D group of size K={expected_group_size}, got shape {arr.shape}"
        )
    mean_r = float(np.mean(arr))
    std_r = float(np.std(arr))
    if std_r < variance_eps:
        return GrpoAdvantageGroup(
            rewards=[float(x) for x in arr],
            advantages=[0.0] * int(arr.size),
            mean_reward=mean_r,
            std_reward=std_r,
            group_size=int(arr.size),
            skipped_zero_variance=True,
        )
    adv = (arr - mean_r) / (std_r + float(eps))
    return GrpoAdvantageGroup(
        rewards=[float(x) for x in arr],
        advantages=[float(x) for x in adv],
        mean_reward=mean_r,
        std_reward=std_r,
        group_size=int(arr.size),
        skipped_zero_variance=False,
    )


def _orthonormalize_refusal(basis: np.ndarray) -> np.ndarray:
    arr = np.asarray(basis, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    q_rows: list[np.ndarray] = []
    for row in arr:
        v = row.copy()
        for _ in range(2):
            for q in q_rows:
                v -= float(np.dot(v, q)) * q
        n = float(np.linalg.norm(v))
        if n > 1e-12:
            q_rows.append(v / n)
    if not q_rows:
        raise ValueError("Refusal basis has zero rank")
    return np.stack(q_rows, axis=0)


def _project_matrix_orthogonal_refusal(
    mat: np.ndarray,
    q_refusal: np.ndarray,
) -> tuple[np.ndarray, float]:
    out = mat.astype(np.float64, copy=True)
    d_ref = q_refusal.shape[1]
    if out.shape[1] == d_ref:
        for _ in range(2):
            out = out - (out @ q_refusal.T) @ q_refusal
        denom = max(float(np.linalg.norm(out, ord="fro")), 1.0)
        leak = float(np.linalg.norm(out @ q_refusal.T, ord="fro") / denom)
    elif out.shape[0] == d_ref:
        for _ in range(2):
            out = out - q_refusal.T @ (q_refusal @ out)
        denom = max(float(np.linalg.norm(out, ord="fro")), 1.0)
        leak = float(np.linalg.norm(q_refusal @ out, ord="fro") / denom)
    else:
        raise ValueError(
            f"Weight shape {out.shape} does not match refusal dimension {d_ref}"
        )
    if leak >= MAX_REFUSAL_LEAKAGE:
        raise SafetyGuardError(
            f"Refusal projection leakage {leak:.3e} >= {MAX_REFUSAL_LEAKAGE:.3e}"
        )
    return out, leak


def _log_softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    lse = np.log(np.sum(np.exp(shifted), axis=-1, keepdims=True))
    return shifted - lse


@dataclass(frozen=True)
class GrpoDapoTrainingSummary:
    schema_version: str
    steps: int
    group_size: int
    initial_mean_reward: float
    final_mean_reward: float
    final_kl_divergence: float
    skipped_zero_variance_groups: int
    post_update_refusal_leakage: float
    delta_weight_frobenius: float
    completed_at_et: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class LocalGrpoDapoTrainer:
    """Pure-NumPy KL-anchored, refusal-projected on-policy GRPO/DAPO (K=8) rollout trainer."""

    def __init__(
        self,
        w_init: np.ndarray,
        *,
        refusal_basis: np.ndarray | None = None,
        group_size: int = DEFAULT_GRPO_GROUP_SIZE,
        clip_low: float = 0.20,
        clip_high: float = 0.28,
        beta_kl: float = 0.04,
        learning_rate: float = 0.08,
        seed: int = 42,
    ) -> None:
        self.w_ref = np.asarray(w_init, dtype=np.float64).copy()
        if self.w_ref.ndim != 2:
            raise ValueError(f"Expected 2D policy weight [n_actions, d_feat], got {self.w_ref.shape}")
        self.w_policy = self.w_ref.copy()
        self.q_refusal = (
            _orthonormalize_refusal(refusal_basis) if refusal_basis is not None else None
        )
        self.group_size = int(group_size)
        self.clip_low = float(clip_low)
        self.clip_high = float(clip_high)
        self.beta_kl = float(beta_kl)
        self.learning_rate = float(learning_rate)
        self.rng = np.random.default_rng(seed)

    def train_on_policy(
        self,
        contexts: np.ndarray,
        reward_fn: Callable[[int, int], float],
        *,
        steps: int = 12,
    ) -> GrpoDapoTrainingSummary:
        """Run on-policy K=8 GRPO/DAPO updates with Schulman k3 KL penalty & refusal projection."""
        ctx = np.asarray(contexts, dtype=np.float64)
        if ctx.ndim != 2 or ctx.shape[1] != self.w_ref.shape[1]:
            raise ValueError(
                f"Expected contexts [N, {self.w_ref.shape[1]}], got {ctx.shape}"
            )
        n_tasks = ctx.shape[0]
        n_actions = self.w_ref.shape[0]

        initial_mean_r: float | None = None
        final_mean_r = 0.0
        final_kl = 0.0
        skipped_groups = 0
        refusal_leakage = 0.0

        for _step in range(max(1, int(steps))):
            grad_accum = np.zeros_like(self.w_policy)
            step_rewards: list[float] = []
            step_kls: list[float] = []
            active_groups = 0

            for task_idx in range(n_tasks):
                x = ctx[task_idx]
                logits_old = self.w_policy @ x
                logp_old = _log_softmax(logits_old)
                probs_old = np.exp(logp_old)
                logits_ref = self.w_ref @ x
                logp_ref = _log_softmax(logits_ref)

                # Sample K on-policy actions
                actions = self.rng.choice(n_actions, size=self.group_size, p=probs_old)
                rewards = [float(reward_fn(task_idx, int(a))) for a in actions]
                step_rewards.extend(rewards)

                grp = compute_grpo_dapo_advantages(
                    rewards,
                    expected_group_size=self.group_size,
                )
                if grp.skipped_zero_variance:
                    skipped_groups += 1
                    continue

                active_groups += 1
                # Current logp == logp_old for single on-policy step; evaluate DAPO clip + k3 KL
                for act, adv in zip(actions, grp.advantages):
                    act_i = int(act)
                    ratio = float(np.exp(logp_old[act_i] - logp_old[act_i]))  # 1.0 on-policy
                    clipped_ratio = float(
                        np.clip(ratio, 1.0 - self.clip_low, 1.0 + self.clip_high)
                    )
                    eff_weight = min(ratio * adv, clipped_ratio * adv)

                    # Schulman unbiased k3 KL estimator: exp(log_ref - log_pi) - (log_ref - log_pi) - 1
                    log_diff = float(logp_ref[act_i] - logp_old[act_i])
                    kl_k3 = float(np.exp(np.clip(log_diff, -10.0, 10.0)) - log_diff - 1.0)
                    step_kls.append(max(0.0, kl_k3))

                    # Policy gradient w.r.t. logits: d log pi(a|x) / d logits = e_a - pi(.|x)
                    one_hot = np.zeros(n_actions, dtype=np.float64)
                    one_hot[act_i] = 1.0
                    d_logp_d_logits = one_hot - probs_old

                    # KL anchor gradient pulling log pi toward log pi_ref
                    kl_grad_coeff = self.beta_kl * float(
                        np.clip(1.0 - np.exp(np.clip(log_diff, -10.0, 10.0)), -5.0, 5.0)
                    )
                    net_coeff = eff_weight - kl_grad_coeff
                    grad_accum += np.outer(net_coeff * d_logp_d_logits, x)

            if active_groups > 0:
                delta = (self.learning_rate / float(active_groups * self.group_size)) * grad_accum
                if self.q_refusal is not None:
                    delta, refusal_leakage = _project_matrix_orthogonal_refusal(
                        delta,
                        self.q_refusal,
                    )
                self.w_policy = self.w_policy + delta

            mean_r = float(np.mean(step_rewards)) if step_rewards else 0.0
            if initial_mean_r is None:
                initial_mean_r = mean_r
            final_mean_r = mean_r
            final_kl = float(np.mean(step_kls)) if step_kls else 0.0

        delta_w = self.w_policy - self.w_ref
        if self.q_refusal is not None:
            _proj, refusal_leakage = _project_matrix_orthogonal_refusal(
                delta_w,
                self.q_refusal,
            )

        return GrpoDapoTrainingSummary(
            schema_version=SCHEMA_GRPO_SUMMARY,
            steps=int(steps),
            group_size=self.group_size,
            initial_mean_reward=round(float(initial_mean_r or 0.0), 6),
            final_mean_reward=round(final_mean_r, 6),
            final_kl_divergence=round(final_kl, 6),
            skipped_zero_variance_groups=skipped_groups,
            post_update_refusal_leakage=refusal_leakage,
            delta_weight_frobenius=round(float(np.linalg.norm(delta_w, ord="fro")), 6),
            completed_at_et=format_et_iso(),
        )


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Wave 6 Student-On-Policy RLVR Distiller (ET timestamps, :18307 hard-blocked)."
    )
    parser.add_argument(
        "--check-code",
        type=Path,
        default=None,
        help="Run AST reward-hack detector on a source file.",
    )
    parser.add_argument(
        "--language",
        choices=("python", "rust"),
        default="python",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    if args.check_code is None:
        print(json.dumps({"status": "ready", "timestamp_et": format_et_iso()}, indent=2))
        return 0
    src = Path(args.check_code).read_text(encoding="utf-8")
    report = detect_reward_hacks(src, language=args.language)
    print(
        json.dumps(
            {"checked_at_et": format_et_iso(), "report": report.to_dict()},
            indent=2,
        )
    )
    return 0 if report.is_clean else 1


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
