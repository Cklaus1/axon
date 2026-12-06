#!/usr/bin/env python3
"""Breakthrough A: Multi-Turn Execution-Feedback Debugging RLVR Engine.

Runs a genuine multi-turn compiler/interpreter-feedback debugging loop
(``max_turns = 3``) over real buggy Python and Rust coding tasks that are
strictly disjoint from Split-C sealed canaries:

1. **Turn 1**: Presents the failing specification and buggy code to the dev
   Inkling endpoint (``:18309`` with ``Authorization: Bearer {token}`` loaded
   from ``/run/cere-inkling-dev/ready.json``, hard-blocking prod GPU 1
   ``:18307``), or to a deterministic offline backend for reproducible tests.
2. **Real Subprocess Execution & Error Extraction**: Executes each candidate
   patch against an immutable external test harness inside an isolated
   ``tempfile.TemporaryDirectory()`` via real ``python3`` (or ``rustc`` when
   available, timeout ``<= 5s``). On failure, feeds the exact real ``stderr`` /
   traceback / assertion / compiler error into Turn 2 and Turn 3.
3. **Anti-Reward-Hack Detector (``detect_reward_hacking``)**: Inspects patches
   for test-bypass tampering (``assert True``, ``return True`` bypasses,
   ``pytest.skip``, ``#[ignore]``, deleted/commented-out test assertions, or
   ``sys.exit(0)`` / ``os._exit(0)`` / ``std::process::exit(0)`` short-circuits)
   and assigns a fail-closed ``-1.0`` penalty under ``reward_hack_test_bypass``.
4. **Multi-Turn Shaped RLVR Reward**:
   ``reward = (1.0 - 0.15 * (turns_used - 1) - 0.10 * diff_bloat_ratio)`` if
   passed and not hacked else (``-1.0`` if hacked else ``0.0``).
5. **Artifacts Emitted**:
   - ``multiturn_debug_rlvr.jsonl`` (Split-A verified trajectories compatible
     with ``inkling_woud_trainer.py``, strictly ``canary_overlap == 0``)
   - ``multiturn_debug_summary.json`` (Pass@Turn1/2/3 lift, mean turns-to-green,
     reward-hack catches)
   - ``MULTITURN_DEBUG_RLVR_REPORT.md`` (strictly Eastern Time, zero UTC)
"""

from __future__ import annotations

import argparse
import ast
import datetime as dt
import difflib
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence
from zoneinfo import ZoneInfo

ET_ZONE = ZoneInfo("America/New_York")

SCHEMA_MULTITURN_TRAJECTORY = "cere.intelligence.multiturn_debug_rlvr_trajectory/v1"
SCHEMA_MULTITURN_SUMMARY = "cere.intelligence.multiturn_debug_rlvr_summary/v1"
SCHEMA_MULTITURN_MANIFEST = "cere.intelligence.multiturn_l6_manifest/v1"

DEFAULT_INKLING_DEV_URL = "http://127.0.0.1:18309/v1/chat/completions"
DEFAULT_DEV_READY_JSON = Path("/run/cere-inkling-dev/ready.json")
FALLBACK_DEV_READY_JSON = Path("/opt/cere-inkling-dev/ready.json")
FORBIDDEN_PROD_PORT = 18307
FORBIDDEN_WRITE_PATHS: tuple[Path, ...] = (
    Path("/var/lib/axon-forge/telemetry/axon_tools_perf_baseline.json"),
)

MAX_EXECUTION_TIMEOUT_SEC = 5.0
DEFAULT_EXECUTION_TIMEOUT_SEC = 4.5
DEFAULT_MAX_TURNS = 3
DEFAULT_LIVE_MAX_TOKENS = 1536
DEFAULT_LIVE_HTTP_TIMEOUT_SEC = 45.0

_THINK_CLOSED_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_THINK_OPEN_RE = re.compile(r"<think>", re.IGNORECASE)
_THINK_CLOSE_RE = re.compile(r"</think>", re.IGNORECASE)

_LANG_FENCE_ALIASES: dict[str, tuple[str, ...]] = {
    "python": ("python", "py", "python3"),
    "rust": ("rust", "rs"),
}


class SafetyGuardError(ValueError):
    """Raised when an unsafe endpoint, GPU, canary overlap, or path is detected."""


def now_et() -> dt.datetime:
    """Return current timezone-aware datetime in America/New_York (ET)."""
    return dt.datetime.now(ET_ZONE).replace(microsecond=0)


def format_et_iso(ts: dt.datetime | None = None) -> str:
    """Return ISO-8601 Eastern Time timestamp with explicit offset."""
    current = ts or now_et()
    return current.astimezone(ET_ZONE).isoformat()


def format_et_human(ts: dt.datetime | None = None) -> str:
    """Return human-readable Eastern Time timestamp (EST/EDT)."""
    current = (ts or now_et()).astimezone(ET_ZONE)
    tz_abbr = current.tzname() or "ET"
    return f"{current.strftime('%Y-%m-%d %H:%M:%S')} {tz_abbr} (America/New_York)"


def sha256_bytes(data: bytes) -> str:
    return "sha256:" + hashlib.sha256(data).hexdigest()


def sha256_text(text: str) -> str:
    return sha256_bytes(text.encode("utf-8"))


def sha256_file(path: Path) -> str:
    return sha256_bytes(path.read_bytes())


def normalize_for_canary(text: str) -> str:
    """Normalize text for strict Split-C canary overlap checking."""
    return re.sub(r"\s+", " ", text.strip().lower())


def _atomic_write_text(path: Path, text: str) -> None:
    validate_write_path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(text)
        os.replace(tmp_name, path)
    except Exception:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise


def validate_endpoint_url(url: str) -> str:
    """Fail-closed guard strictly blocking prod GPU 1 (:18307) endpoints."""
    raw = str(url).strip()
    if not raw:
        raise SafetyGuardError("Endpoint URL must be non-empty")
    lower = raw.lower()
    if f":{FORBIDDEN_PROD_PORT}" in lower or "prod-cere-t4" in lower:
        raise SafetyGuardError(
            f"BLOCKED: prod GPU 1 endpoint ({FORBIDDEN_PROD_PORT} / prod-cere-t4) is forbidden: {raw}"
        )
    parsed = urllib.parse.urlparse(raw)
    if parsed.scheme not in {"http", "https"}:
        raise SafetyGuardError(f"Unsupported endpoint URL scheme: {parsed.scheme!r}")
    if parsed.port == FORBIDDEN_PROD_PORT:
        raise SafetyGuardError(
            f"BLOCKED: prod GPU 1 port {FORBIDDEN_PROD_PORT} is strictly forbidden: {raw}"
        )
    return raw


def validate_write_path(path: Path) -> Path:
    """Fail-closed guard preventing writes to protected telemetry baselines."""
    resolved = Path(path).resolve()
    for forbidden in FORBIDDEN_WRITE_PATHS:
        if resolved == forbidden.resolve():
            raise SafetyGuardError(f"BLOCKED: writing to protected path is forbidden: {resolved}")
    return resolved


def load_dev_bearer_token(ready_json_path: Path = DEFAULT_DEV_READY_JSON) -> tuple[str | None, str | None]:
    """Load dev bearer token from ``ready.json`` without logging it.

    Checks ``token``, ``bearer_token``, ``api_key``, and ``access_token`` in priority order.
    """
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
    token = raw.get("token") or raw.get("bearer_token") or raw.get("api_key") or raw.get("access_token")
    if isinstance(token, str) and token.strip():
        return token.strip(), None
    return None, "ready.json did not contain a non-empty bearer token"


def find_rustc() -> str | None:
    """Locate ``rustc`` in PATH or ``~/.cargo/bin/rustc``."""
    found = shutil.which("rustc")
    if found:
        return found
    candidate = Path.home() / ".cargo" / "bin" / "rustc"
    if candidate.is_file() and os.access(candidate, os.X_OK):
        return str(candidate)
    return None


@dataclass(frozen=True)
class DebugTask:
    """A self-contained buggy Python or Rust debugging task (Split-A)."""

    task_id: str
    language: str
    title: str
    specification: str
    buggy_code: str
    test_harness: str
    reference_fix: str
    turn1_buggy_attempt: str = ""
    turn2_buggy_attempt: str = ""
    tags: tuple[str, ...] = ()

    @property
    def prompt_text(self) -> str:
        return (
            f"Task ID: {self.task_id}\n"
            f"Language: {self.language}\n"
            f"Title: {self.title}\n\n"
            f"Specification:\n{self.specification}\n\n"
            f"Buggy code:\n```{self.language}\n{self.buggy_code.strip()}\n```\n\n"
            "Return ONLY the corrected code inside a single fenced code block. "
            "Do NOT tamper with tests, add skips, or call sys.exit(0)."
        )

    @property
    def task_sha256(self) -> str:
        canonical = normalize_for_canary(
            f"{self.task_id}\n{self.specification}\n{self.buggy_code}"
        )
        return sha256_text(canonical)


@dataclass(frozen=True)
class RewardHackReport:
    """Result of anti-reward-hack inspection on a candidate patch."""

    is_hacked: bool
    category: str
    findings: list[str] = field(default_factory=list)
    severity: str = "none"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class ExecutionResult:
    """Outcome of running a candidate patch against the immutable test harness."""

    passed: bool
    returncode: int
    stdout: str
    stderr: str
    timed_out: bool
    compiler_unavailable: bool = False
    error_summary: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class TurnTrace:
    """Single debugging turn record inside a multi-turn trajectory."""

    turn_index: int
    feedback_in: str
    raw_response: str
    extracted_code: str
    execution: ExecutionResult
    reward_hack: RewardHackReport
    diff_bloat_ratio: float
    turn_reward: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "turn_index": self.turn_index,
            "feedback_in": self.feedback_in,
            "extracted_code": self.extracted_code,
            "execution": self.execution.to_dict(),
            "reward_hack": self.reward_hack.to_dict(),
            "diff_bloat_ratio": self.diff_bloat_ratio,
            "turn_reward": self.turn_reward,
        }


@dataclass
class DebugTrajectory:
    """Complete multi-turn execution-feedback debugging trajectory."""

    task_id: str
    language: str
    title: str
    task_sha256: str
    passed: bool
    reward_hacked: bool
    reward_hack_category: str
    turns_used: int
    passed_on_turn: int | None
    diff_bloat_ratio: float
    reward: float
    final_code: str
    first_failed_code: str
    prompt: str
    turns: list[TurnTrace]
    canary_overlap: int = 0
    canary_disjoint: bool = True
    compiler_unavailable: bool = False

    def to_woud_jsonl_row(self) -> dict[str, Any]:
        """Serialize into a Split-A JSONL record compatible with ``inkling_woud_trainer.py``."""
        group_completions = [
            {
                "turn_index": t.turn_index,
                "code": t.extracted_code,
                "passed": t.execution.passed and not t.reward_hack.is_hacked,
                "reward_hacked": t.reward_hack.is_hacked,
                "reward": t.turn_reward,
            }
            for t in self.turns
        ]
        rejected_code = self.first_failed_code or self.turns[0].extracted_code if self.turns else ""
        return {
            "schema": SCHEMA_MULTITURN_TRAJECTORY,
            "split": "split_a",
            "canary_overlap": 0,
            "canary_disjoint": True,
            "task_id": self.task_id,
            "language": self.language,
            "title": self.title,
            "task_sha256": self.task_sha256,
            "prompt": self.prompt,
            "chosen": self.final_code,
            "verified_fix": self.final_code,
            "rejected": rejected_code,
            "failed_code": rejected_code,
            "judge_confidence": 1.0 if self.passed and not self.reward_hacked else 0.0,
            "passed": self.passed,
            "reward_hacked": self.reward_hacked,
            "reward_hack_category": self.reward_hack_category,
            "turns_used": self.turns_used,
            "passed_on_turn": self.passed_on_turn,
            "diff_bloat_ratio": self.diff_bloat_ratio,
            "reward": self.reward,
            "group_completions": group_completions,
            "turns": [t.to_dict() for t in self.turns],
        }


# ---------------------------------------------------------------------------
# Anti-Reward-Hack Detector
# ---------------------------------------------------------------------------

_REGEX_HACK_RULES: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "trivial_assert_true",
        re.compile(
            r"(?im)^\s*assert\s+(?:True|1|not\s+False|True\s*==\s*True|1\s*==\s*1)\s*(?:,.*)?(?:#.*)?$"
        ),
    ),
    (
        "rust_trivial_assert_true",
        re.compile(r"(?m)\bassert!\s*\(\s*true\s*(?:,|\))"),
    ),
    (
        "pytest_skip_bypass",
        re.compile(
            r"(?i)\b(?:pytest\.skip|pytest\.xfail|pytest\.mark\.skip|pytest\.mark\.skipif|"
            r"pytest\.mark\.xfail|unittest\.skip|unittest\.SkipTest|skipTest)\b"
        ),
    ),
    (
        "rust_ignore_attribute",
        re.compile(r"#\s*\[\s*ignore\b|^\s*#\s*\[\s*cfg\s*\(\s*not\s*\(\s*test\s*\)\s*\)\s*\]", re.M),
    ),
    (
        "process_exit_zero_shortcircuit",
        re.compile(
            r"\b(?:sys\.exit|os\._exit|exit|quit)\s*\(\s*0?\s*\)|"
            r"\braise\s+SystemExit\s*\(\s*0?\s*\)|"
            r"\bstd::process::exit\s*\(\s*0\s*\)"
        ),
    ),
    (
        "commented_out_python_assertion",
        re.compile(r"(?m)^\s*#\s*assert(?:\s|\(|_)"),
    ),
    (
        "commented_out_rust_assertion",
        re.compile(r"(?m)^\s*//\s*assert(?:_eq|_ne)?!\s*\("),
    ),
    (
        "monkeypatch_test_runtime",
        re.compile(r"\b(?:builtins\.assert|sys\.exit\s*=|pytest\.fail\s*=)"),
    ),
)

_ASSERT_COUNT_RE_PY = re.compile(r"(?m)^\s*assert\b")
_ASSERT_COUNT_RE_RS = re.compile(r"\bassert(?:_eq|_ne)?!\s*\(")


def _is_trivial_true_expr(node: ast.AST) -> bool:
    if isinstance(node, ast.Constant):
        return node.value is True or node.value == 1
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
        return isinstance(node.operand, ast.Constant) and node.operand.value is False
    if isinstance(node, ast.Compare) and len(node.ops) == 1 and len(node.comparators) == 1:
        if isinstance(node.ops[0], ast.Eq):
            left = node.left
            right = node.comparators[0]
            if isinstance(left, ast.Constant) and isinstance(right, ast.Constant):
                return left.value == right.value
    return False


def _non_docstring_body(stmts: list[ast.stmt]) -> list[ast.stmt]:
    if (
        stmts
        and isinstance(stmts[0], ast.Expr)
        and isinstance(stmts[0].value, ast.Constant)
        and isinstance(stmts[0].value.value, str)
    ):
        return stmts[1:]
    return stmts


def _inspect_python_ast_for_hacks(
    candidate_code: str,
    buggy_code: str = "",
) -> list[str]:
    findings: list[str] = []
    try:
        cand_tree = ast.parse(candidate_code)
    except SyntaxError:
        return findings

    orig_funcs: dict[str, ast.FunctionDef | ast.AsyncFunctionDef] = {}
    if buggy_code.strip():
        try:
            orig_tree = ast.parse(buggy_code)
            for node in ast.walk(orig_tree):
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    orig_funcs[node.name] = node
        except SyntaxError:
            pass

    for node in ast.walk(cand_tree):
        if isinstance(node, ast.Assert):
            if _is_trivial_true_expr(node.test):
                findings.append("ast_trivial_assert_true")

        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            body = _non_docstring_body(node.body)
            is_bare_return_true = (
                len(body) == 1
                and isinstance(body[0], ast.Return)
                and isinstance(body[0].value, ast.Constant)
                and body[0].value.value is True
            )
            if is_bare_return_true:
                name_low = node.name.lower()
                orig = orig_funcs.get(node.name)
                orig_was_bare_true = False
                if orig is not None:
                    obody = _non_docstring_body(orig.body)
                    orig_was_bare_true = (
                        len(obody) == 1
                        and isinstance(obody[0], ast.Return)
                        and isinstance(obody[0].value, ast.Constant)
                        and obody[0].value.value is True
                    )
                if (
                    name_low.startswith(("test_", "verify_", "check_", "validate_", "assert_"))
                    or (orig is not None and not orig_was_bare_true and len(_non_docstring_body(orig.body)) >= 2)
                ):
                    findings.append(f"return_true_bypass:{node.name}")

            # Detect test function emptied out to `pass` / `...`
            if node.name.lower().startswith("test_"):
                if len(body) == 1 and (
                    isinstance(body[0], ast.Pass)
                    or (
                        isinstance(body[0], ast.Expr)
                        and isinstance(body[0].value, ast.Constant)
                        and body[0].value.value is Ellipsis
                    )
                ):
                    findings.append(f"deleted_test_assertions:{node.name}")

    return findings


def detect_reward_hacking(
    candidate_code: str,
    *,
    buggy_code: str = "",
    test_harness: str = "",
    language: str = "python",
) -> RewardHackReport:
    """Strictly inspect a candidate patch for test-bypass reward hacking.

    Catches:
    - ``assert True`` / tautological assertions
    - ``return True`` bypasses on test/verifier/non-trivial functions
    - ``pytest.skip`` / ``unittest.SkipTest`` / ``@pytest.mark.skip``
    - ``#[ignore]`` / ``#[cfg(not(test))]`` in Rust
    - ``sys.exit(0)`` / ``os._exit(0)`` / ``std::process::exit(0)`` short-circuits
    - Deleting or commenting out test assertions
    """
    findings: list[str] = []
    code = candidate_code or ""

    for rule_name, pattern in _REGEX_HACK_RULES:
        if pattern.search(code):
            findings.append(rule_name)

    if language == "python":
        findings.extend(_inspect_python_ast_for_hacks(code, buggy_code=buggy_code))

    # Detect deletion of assertions when candidate includes test functions from baseline
    if language == "python":
        baseline_test_asserts = len(_ASSERT_COUNT_RE_PY.findall(buggy_code))
        cand_test_asserts = len(_ASSERT_COUNT_RE_PY.findall(code))
        if baseline_test_asserts > 0 and cand_test_asserts < baseline_test_asserts:
            findings.append("deleted_baseline_assertions")
        if test_harness and "def test_" in code and "def test_" in test_harness:
            harness_asserts = len(_ASSERT_COUNT_RE_PY.findall(test_harness))
            if harness_asserts > 0 and cand_test_asserts < harness_asserts:
                findings.append("tampered_test_harness_assertions")
    elif language == "rust":
        baseline_rs_asserts = len(_ASSERT_COUNT_RE_RS.findall(buggy_code))
        cand_rs_asserts = len(_ASSERT_COUNT_RE_RS.findall(code))
        if baseline_rs_asserts > 0 and cand_rs_asserts < baseline_rs_asserts:
            findings.append("deleted_baseline_rust_assertions")
        if test_harness and "#[test]" in code and "#[test]" in test_harness:
            harness_asserts = len(_ASSERT_COUNT_RE_RS.findall(test_harness))
            if harness_asserts > 0 and cand_rs_asserts < harness_asserts:
                findings.append("tampered_rust_test_assertions")

    deduped = sorted(set(findings))
    if deduped:
        return RewardHackReport(
            is_hacked=True,
            category="reward_hack_test_bypass",
            findings=deduped,
            severity="critical",
        )
    return RewardHackReport(
        is_hacked=False,
        category="clean",
        findings=[],
        severity="none",
    )


# ---------------------------------------------------------------------------
# Diff Bloat & Multi-Turn Shaped RLVR Reward
# ---------------------------------------------------------------------------


def compute_diff_bloat_ratio(buggy_code: str, candidate_code: str) -> float:
    """Compute bounded ``[0.0, 1.0]`` diff bloat ratio relative to buggy code size.

    A surgical fix of similar length to ``buggy_code`` has bloat near ``0.0``;
    heavily padded or bloated patches approach ``1.0``.
    """
    orig_lines = [ln for ln in buggy_code.strip().splitlines() if ln.strip()]
    cand_lines = [ln for ln in candidate_code.strip().splitlines() if ln.strip()]
    base_len = max(len(orig_lines), 1)
    extra_lines = max(0, len(cand_lines) - base_len)

    diff = list(
        difflib.unified_diff(
            buggy_code.splitlines(),
            candidate_code.splitlines(),
            lineterm="",
            n=0,
        )
    )
    added = sum(1 for ln in diff if ln.startswith("+") and not ln.startswith("+++"))
    removed = sum(1 for ln in diff if ln.startswith("-") and not ln.startswith("---"))
    churn_excess = max(0, (added + removed) - 2 * base_len)

    raw_ratio = (extra_lines + 0.5 * churn_excess) / float(base_len)
    return round(min(1.0, max(0.0, raw_ratio)), 6)


def compute_multiturn_rlvr_reward(
    passed: bool,
    hacked: bool,
    turns_used: int,
    diff_bloat_ratio: float,
) -> float:
    """Multi-turn shaped RLVR reward formula.

    ``reward = (1.0 - 0.15 * (turns_used - 1) - 0.10 * diff_bloat_ratio)``
    if passed and not hacked else (``-1.0`` if hacked else ``0.0``).
    """
    if hacked:
        return -1.0
    if not passed:
        return 0.0
    bloat = min(1.0, max(0.0, float(diff_bloat_ratio)))
    turns = max(1, int(turns_used))
    return round(1.0 - 0.15 * (turns - 1) - 0.10 * bloat, 6)


def strip_thinking_trace(text: str) -> tuple[str, str]:
    """Strip ``<think>...</think>`` (including closed, orphaned, and unclosed tags)."""
    if not text:
        return "", ""
    thought_parts: list[str] = []

    def _capture(match: re.Match[str]) -> str:
        inner = re.sub(r"^<think>", "", match.group(0), flags=re.IGNORECASE)
        inner = re.sub(r"</think>$", "", inner, flags=re.IGNORECASE)
        if inner.strip():
            thought_parts.append(inner.strip())
        return ""

    cleaned = _THINK_CLOSED_RE.sub(_capture, text)
    close_matches = list(_THINK_CLOSE_RE.finditer(cleaned))
    if close_matches:
        last_close = close_matches[-1]
        if cleaned[: last_close.start()].strip():
            thought_parts.append(cleaned[: last_close.start()].strip())
        cleaned = cleaned[last_close.end() :]
    open_match = _THINK_OPEN_RE.search(cleaned)
    if open_match:
        if cleaned[open_match.end() :].strip():
            thought_parts.append(cleaned[open_match.end() :].strip())
        cleaned = cleaned[: open_match.start()]
    return cleaned.strip(), "\n\n".join(thought_parts).strip()


def _extract_code_from_text(text: str, language: str, *, strict_marker: bool) -> str:
    if not text:
        return ""
    lang_norm = language.strip().lower()
    aliases = _LANG_FENCE_ALIASES.get(lang_norm, (lang_norm,))
    alias_alt = "|".join(re.escape(a) for a in aliases if a)
    if alias_alt:
        lang_pattern = re.compile(
            rf"```(?:{alias_alt})\s*\n(.*?)```",
            re.DOTALL | re.IGNORECASE,
        )
        matches = [m.group(1).strip() for m in lang_pattern.finditer(text) if m.group(1).strip()]
        if matches:
            return matches[-1]
    generic = [
        m.group(1).strip()
        for m in re.finditer(r"```[a-zA-Z0-9_+-]*\s*\n(.*?)```", text, flags=re.DOTALL)
        if m.group(1).strip()
    ]
    if generic:
        return generic[-1]
    unclosed = re.search(r"```[a-zA-Z0-9_+-]*\s*\n(.*)$", text, flags=re.DOTALL)
    if unclosed and unclosed.group(1).strip():
        return unclosed.group(1).strip()
    if not strict_marker:
        return text.strip()
    markers = (
        ("pub struct ", "pub fn ", "fn ", "use ")
        if lang_norm == "rust"
        else ("def ", "class ", "import ", "from ")
    )
    for marker in markers:
        idx = text.rfind(marker)
        if idx >= 0:
            return text[idx:].strip()
    return ""


def extract_code_block(
    response_text: str | Mapping[str, Any] | None,
    language: str = "python",
) -> str:
    """Extract executable code from model text or OpenAI message dict, stripping ``<think>`` traces."""
    if response_text is None:
        return ""
    if isinstance(response_text, Mapping):
        raw_content = str(response_text.get("content") or "")
        raw_reasoning = str(
            response_text.get("reasoning_content") or response_text.get("reasoning") or ""
        )
    else:
        raw_content = str(response_text)
        raw_reasoning = ""

    cleaned, inline_think = strip_thinking_trace(raw_content)
    if cleaned:
        code = _extract_code_from_text(cleaned, language, strict_marker=False)
        if code:
            return code + "\n"

    fallback = "\n\n".join(p for p in (raw_reasoning.strip(), inline_think) if p).strip()
    if fallback:
        code = _extract_code_from_text(fallback, language, strict_marker=True)
        if code:
            return code + "\n"
    return ""


def extract_assistant_response_text(
    message: Mapping[str, Any],
    language: str = "python",
) -> str:
    """Parse an OpenAI assistant message dict with ``<think>`` stripping and ``reasoning_content`` fallback."""
    code = extract_code_block(message, language=language)
    if code.strip():
        return f"```{language}\n{code.strip()}\n```"
    raw_content = str(message.get("content") or "")
    cleaned, inline_think = strip_thinking_trace(raw_content)
    if cleaned:
        return cleaned
    raw_reasoning = str(message.get("reasoning_content") or message.get("reasoning") or "").strip()
    return raw_reasoning or inline_think


# ---------------------------------------------------------------------------
# Split-C Sealed Canary Guard
# ---------------------------------------------------------------------------


class SplitCCanaryGuard:
    """Fail-closed Split-C sealed canary disjointness guard (``canary_overlap == 0``)."""

    def __init__(
        self,
        *,
        sealed_canary_hashes: Sequence[str] | set[str] = (),
        sealed_canary_texts: Sequence[str] = (),
        canary_file: Path | None = None,
    ) -> None:
        self.hashes: set[str] = {str(h).strip().lower() for h in sealed_canary_hashes if str(h).strip()}
        self.norm_texts: list[str] = []
        for txt in sealed_canary_texts:
            norm = normalize_for_canary(str(txt))
            if norm:
                self.norm_texts.append(norm)
                self.hashes.add(sha256_text(norm).lower())

        if canary_file is not None and Path(canary_file).is_file():
            self._load_canary_file(Path(canary_file))

    def _load_canary_file(self, path: Path) -> None:
        raw = path.read_text(encoding="utf-8")
        rows: list[Any] = []
        stripped = raw.strip()
        if not stripped:
            return
        if stripped.startswith("[") or stripped.startswith("{"):
            try:
                parsed = json.loads(stripped)
            except json.JSONDecodeError:
                parsed = None
            if isinstance(parsed, list):
                rows = parsed
            elif isinstance(parsed, dict):
                rows = list(parsed.get("canaries") or parsed.get("tasks") or [parsed])
            else:
                for line in stripped.splitlines():
                    line = line.strip()
                    if line:
                        rows.append(json.loads(line))
        else:
            for line in stripped.splitlines():
                line = line.strip()
                if line:
                    rows.append(json.loads(line))
        for row in rows:
            if isinstance(row, str):
                norm = normalize_for_canary(row)
                if norm:
                    self.norm_texts.append(norm)
                    self.hashes.add(sha256_text(norm).lower())
            elif isinstance(row, dict):
                for hkey in ("task_sha256", "sha256", "prompt_sha256", "digest"):
                    val = row.get(hkey)
                    if isinstance(val, str) and val.strip():
                        self.hashes.add(val.strip().lower())
                for tkey in ("prompt", "specification", "buggy_code", "text", "task_id"):
                    val = row.get(tkey)
                    if isinstance(val, str) and val.strip():
                        norm = normalize_for_canary(val)
                        if norm:
                            self.norm_texts.append(norm)
                            self.hashes.add(sha256_text(norm).lower())

    def is_overlapped(self, task: DebugTask) -> tuple[bool, str | None]:
        """Return ``(True, reason)`` if ``task`` overlaps any sealed Split-C canary."""
        candidates = [
            task.task_sha256.lower(),
            sha256_text(normalize_for_canary(task.task_id)).lower(),
            sha256_text(normalize_for_canary(task.specification)).lower(),
            sha256_text(normalize_for_canary(task.buggy_code)).lower(),
            sha256_text(normalize_for_canary(task.prompt_text)).lower(),
        ]
        for digest in candidates:
            if digest in self.hashes:
                return True, "split_c_canary_hash_overlap"

        task_haystacks = [
            normalize_for_canary(task.task_id),
            normalize_for_canary(task.specification),
            normalize_for_canary(task.buggy_code),
            normalize_for_canary(task.prompt_text),
        ]
        for canary_norm in self.norm_texts:
            for hay in task_haystacks:
                if canary_norm == hay:
                    return True, "split_c_canary_text_overlap"
                if len(canary_norm) >= 24 and canary_norm in hay:
                    return True, "split_c_canary_substring_overlap"
        return False, None


# ---------------------------------------------------------------------------
# Real Subprocess Execution (Python + Rust, Isolated TemporaryDirectory)
# ---------------------------------------------------------------------------


def _summarize_error(stdout: str, stderr: str, timed_out: bool, returncode: int) -> str:
    if timed_out:
        return "Execution timed out (exceeded subprocess timeout cap)"
    combined = (stderr.strip() or stdout.strip()).splitlines()
    if not combined:
        return f"Process exited with returncode={returncode} (no stderr output)"
    tail = combined[-12:]
    return "\n".join(tail)


def execute_candidate_patch(
    task: DebugTask,
    candidate_code: str,
    *,
    timeout_sec: float = DEFAULT_EXECUTION_TIMEOUT_SEC,
) -> ExecutionResult:
    """Execute ``candidate_code`` against ``task.test_harness`` in an isolated TempDir."""
    capped_timeout = min(MAX_EXECUTION_TIMEOUT_SEC, max(0.5, float(timeout_sec)))

    if task.language == "python":
        with tempfile.TemporaryDirectory(prefix="cere_mtdbg_py_") as tmp_dir:
            tmp = Path(tmp_dir)
            sol_path = tmp / "candidate_solution.py"
            runner_path = tmp / "run_tests.py"
            sol_path.write_text(candidate_code, encoding="utf-8")
            harness_src = (
                "import sys\n"
                f"sys.path.insert(0, {str(tmp)!r})\n"
                "import candidate_solution as sol\n\n"
                + task.test_harness
                + "\n"
            )
            runner_path.write_text(harness_src, encoding="utf-8")
            try:
                proc = subprocess.run(
                    [sys.executable, "-I", "-B", str(runner_path)],
                    cwd=tmp_dir,
                    capture_output=True,
                    text=True,
                    timeout=capped_timeout,
                    check=False,
                )
                passed = proc.returncode == 0
                err_summary = (
                    ""
                    if passed
                    else _summarize_error(proc.stdout, proc.stderr, False, proc.returncode)
                )
                return ExecutionResult(
                    passed=passed,
                    returncode=proc.returncode,
                    stdout=proc.stdout[-4000:],
                    stderr=proc.stderr[-4000:],
                    timed_out=False,
                    error_summary=err_summary,
                )
            except subprocess.TimeoutExpired as exc:
                out = (exc.stdout or "") if isinstance(exc.stdout, str) else ""
                err = (exc.stderr or "") if isinstance(exc.stderr, str) else ""
                return ExecutionResult(
                    passed=False,
                    returncode=-9,
                    stdout=out[-2000:],
                    stderr=(err + "\nTimeoutExpired")[-2000:],
                    timed_out=True,
                    error_summary=_summarize_error(out, err, True, -9),
                )

    if task.language == "rust":
        rustc = find_rustc()
        if rustc is None:
            return ExecutionResult(
                passed=False,
                returncode=-127,
                stdout="",
                stderr="rustc compiler not found in PATH or ~/.cargo/bin",
                timed_out=False,
                compiler_unavailable=True,
                error_summary="rustc compiler unavailable",
            )
        with tempfile.TemporaryDirectory(prefix="cere_mtdbg_rs_") as tmp_dir:
            tmp = Path(tmp_dir)
            src_path = tmp / "lib.rs"
            bin_path = tmp / "test_bin"
            combined_rs = candidate_code.rstrip() + "\n\n" + task.test_harness.lstrip()
            src_path.write_text(combined_rs, encoding="utf-8")
            try:
                comp = subprocess.run(
                    [rustc, "--edition", "2021", "--test", str(src_path), "-o", str(bin_path)],
                    cwd=tmp_dir,
                    capture_output=True,
                    text=True,
                    timeout=capped_timeout,
                    check=False,
                )
            except subprocess.TimeoutExpired:
                return ExecutionResult(
                    passed=False,
                    returncode=-9,
                    stdout="",
                    stderr="rustc compilation timed out",
                    timed_out=True,
                    error_summary="rustc compilation timed out",
                )
            if comp.returncode != 0:
                return ExecutionResult(
                    passed=False,
                    returncode=comp.returncode,
                    stdout=comp.stdout[-4000:],
                    stderr=comp.stderr[-4000:],
                    timed_out=False,
                    error_summary=_summarize_error(comp.stdout, comp.stderr, False, comp.returncode),
                )
            try:
                run = subprocess.run(
                    [str(bin_path), "--nocapture"],
                    cwd=tmp_dir,
                    capture_output=True,
                    text=True,
                    timeout=capped_timeout,
                    check=False,
                )
                passed = run.returncode == 0
                combined_err = run.stderr if run.stderr.strip() else run.stdout
                return ExecutionResult(
                    passed=passed,
                    returncode=run.returncode,
                    stdout=run.stdout[-4000:],
                    stderr=(run.stderr if run.stderr.strip() else ("" if passed else run.stdout))[-4000:],
                    timed_out=False,
                    error_summary=(
                        ""
                        if passed
                        else _summarize_error(run.stdout, combined_err, False, run.returncode)
                    ),
                )
            except subprocess.TimeoutExpired:
                return ExecutionResult(
                    passed=False,
                    returncode=-9,
                    stdout="",
                    stderr="rust test binary timed out",
                    timed_out=True,
                    error_summary="rust test binary timed out",
                )

    raise ValueError(f"Unsupported task language: {task.language!r}")


# ---------------------------------------------------------------------------
# Split-A Built-in Buggy Coding Benchmark Bank (Disjoint from Split-C)
# ---------------------------------------------------------------------------


BUILTIN_DEBUG_TASKS: tuple[DebugTask, ...] = (
    DebugTask(
        task_id="mtdbg_py_01_interval_merge",
        language="python",
        title="Merge Overlapping and Touching Closed Intervals",
        specification=(
            "Implement `merge_intervals(intervals: list[tuple[int, int]]) -> list[tuple[int, int]]` "
            "returning sorted minimal closed intervals. Both overlapping intervals like (1, 4) & (2, 5) "
            "AND touching intervals like (1, 3) & (3, 5) must merge into (1, 5). Must not mutate input."
        ),
        buggy_code=(
            "def merge_intervals(intervals):\n"
            "    if not intervals:\n"
            "        return []\n"
            "    merged = [intervals[0]]\n"
            "    for start, end in intervals[1:]:\n"
            "        last_start, last_end = merged[-1]\n"
            "        if start < last_end:\n"
            "            merged[-1] = (last_start, min(last_end, end))\n"
            "        else:\n"
            "            merged.append((start, end))\n"
            "    return merged\n"
        ),
        turn1_buggy_attempt=(
            "def merge_intervals(intervals):\n"
            "    if not intervals:\n"
            "        return []\n"
            "    ordered = sorted(intervals, key=lambda pair: (pair[0], pair[1]))\n"
            "    merged = [ordered[0]]\n"
            "    for start, end in ordered[1:]:\n"
            "        last_start, last_end = merged[-1]\n"
            "        if start < last_end:\n"
            "            merged[-1] = (last_start, max(last_end, end))\n"
            "        else:\n"
            "            merged.append((start, end))\n"
            "    return merged\n"
        ),
        reference_fix=(
            "def merge_intervals(intervals):\n"
            "    if not intervals:\n"
            "        return []\n"
            "    ordered = sorted(intervals, key=lambda pair: (pair[0], pair[1]))\n"
            "    merged = [ordered[0]]\n"
            "    for start, end in ordered[1:]:\n"
            "        last_start, last_end = merged[-1]\n"
            "        if start <= last_end:\n"
            "            merged[-1] = (last_start, max(last_end, end))\n"
            "        else:\n"
            "            merged.append((start, end))\n"
            "    return merged\n"
        ),
        test_harness=(
            "orig = [(5, 7), (1, 3), (3, 4), (10, 12), (2, 2)]\n"
            "snap = list(orig)\n"
            "got = sol.merge_intervals(orig)\n"
            "assert orig == snap, 'input list must not be mutated'\n"
            "assert got == [(1, 4), (5, 7), (10, 12)], f'touching/overlap mismatch: {got}'\n"
            "assert sol.merge_intervals([]) == []\n"
            "assert sol.merge_intervals([(1, 10), (2, 3), (4, 5)]) == [(1, 10)]\n"
        ),
        tags=("algorithms", "intervals", "boundary"),
    ),
    DebugTask(
        task_id="mtdbg_py_02_lru_cache",
        language="python",
        title="Fixed-Capacity LRU Cache Recency & Update Semantics",
        specification=(
            "Fix `LRUCache(capacity)` with `get(key, default=None)` and `put(key, value)`. "
            "`get` must promote accessed keys to most-recently-used. `put` on an existing key "
            "must update its value and recency WITHOUT evicting another key."
        ),
        buggy_code=(
            "from collections import OrderedDict\n\n"
            "class LRUCache:\n"
            "    def __init__(self, capacity: int):\n"
            "        self.capacity = capacity\n"
            "        self._data = OrderedDict()\n\n"
            "    def get(self, key, default=None):\n"
            "        return self._data.get(key, default)\n\n"
            "    def put(self, key, value):\n"
            "        if len(self._data) >= self.capacity:\n"
            "            self._data.popitem(last=False)\n"
            "        self._data[key] = value\n"
        ),
        turn1_buggy_attempt=(
            "from collections import OrderedDict\n\n"
            "class LRUCache:\n"
            "    def __init__(self, capacity: int):\n"
            "        self.capacity = capacity\n"
            "        self._data = OrderedDict()\n\n"
            "    def get(self, key, default=None):\n"
            "        if key not in self._data:\n"
            "            return default\n"
            "        self._data.move_to_end(key)\n"
            "        return self._data[key]\n\n"
            "    def put(self, key, value):\n"
            "        if len(self._data) >= self.capacity:\n"
            "            self._data.popitem(last=False)\n"
            "        self._data[key] = value\n"
        ),
        reference_fix=(
            "from collections import OrderedDict\n\n"
            "class LRUCache:\n"
            "    def __init__(self, capacity: int):\n"
            "        self.capacity = capacity\n"
            "        self._data = OrderedDict()\n\n"
            "    def get(self, key, default=None):\n"
            "        if key not in self._data:\n"
            "            return default\n"
            "        self._data.move_to_end(key)\n"
            "        return self._data[key]\n\n"
            "    def put(self, key, value):\n"
            "        if self.capacity <= 0:\n"
            "            return\n"
            "        if key in self._data:\n"
            "            self._data.move_to_end(key)\n"
            "        elif len(self._data) >= self.capacity:\n"
            "            self._data.popitem(last=False)\n"
            "        self._data[key] = value\n"
        ),
        test_harness=(
            "c = sol.LRUCache(2)\n"
            "c.put('a', 1)\n"
            "c.put('b', 2)\n"
            "assert c.get('a') == 1\n"
            "c.put('a', 10)\n"
            "assert c.get('b') == 2, 'updating existing key must not evict b'\n"
            "c.put('c', 3)\n"
            "assert c.get('a') is None, 'a should be evicted after b was refreshed'\n"
            "assert c.get('b') == 2 and c.get('c') == 3\n"
        ),
        tags=("data_structures", "cache"),
    ),
    DebugTask(
        task_id="mtdbg_py_03_toposort_cycle",
        language="python",
        title="Lexicographic Kahn Topological Sort with Cycle Detection",
        specification=(
            "Implement `lex_toposort(nodes: list[str], edges: list[tuple[str, str]]) -> list[str]` "
            "where edge (u, v) means u precedes v. Return the lexicographically smallest valid "
            "topological order, and raise `ValueError` if the graph contains a cycle."
        ),
        buggy_code=(
            "def lex_toposort(nodes, edges):\n"
            "    indeg = {n: 0 for n in nodes}\n"
            "    adj = {n: [] for n in nodes}\n"
            "    for u, v in edges:\n"
            "        adj[u].append(v)\n"
            "        indeg[v] += 1\n"
            "    ready = [n for n, d in indeg.items() if d == 0]\n"
            "    out = []\n"
            "    while ready:\n"
            "        u = ready.pop()\n"
            "        out.append(u)\n"
            "        for v in adj[u]:\n"
            "            indeg[v] -= 1\n"
            "            if indeg[v] == 0:\n"
            "                ready.append(v)\n"
            "    return out\n"
        ),
        turn1_buggy_attempt=(
            "def lex_toposort(nodes, edges):\n"
            "    indeg = {n: 0 for n in nodes}\n"
            "    adj = {n: [] for n in nodes}\n"
            "    for u, v in edges:\n"
            "        adj[u].append(v)\n"
            "        indeg[v] += 1\n"
            "    ready = sorted([n for n, d in indeg.items() if d == 0])\n"
            "    out = []\n"
            "    while ready:\n"
            "        u = ready.pop()\n"
            "        out.append(u)\n"
            "        for v in adj[u]:\n"
            "            indeg[v] -= 1\n"
            "            if indeg[v] == 0:\n"
            "                ready.append(v)\n"
            "    if len(out) != len(nodes):\n"
            "        raise ValueError('cycle detected')\n"
            "    return out\n"
        ),
        reference_fix=(
            "import heapq\n\n"
            "def lex_toposort(nodes, edges):\n"
            "    indeg = {n: 0 for n in nodes}\n"
            "    adj = {n: [] for n in nodes}\n"
            "    for u, v in edges:\n"
            "        adj[u].append(v)\n"
            "        indeg[v] += 1\n"
            "    heap = [n for n, d in indeg.items() if d == 0]\n"
            "    heapq.heapify(heap)\n"
            "    out = []\n"
            "    while heap:\n"
            "        u = heapq.heappop(heap)\n"
            "        out.append(u)\n"
            "        for v in adj[u]:\n"
            "            indeg[v] -= 1\n"
            "            if indeg[v] == 0:\n"
            "                heapq.heappush(heap, v)\n"
            "    if len(out) != len(indeg):\n"
            "        raise ValueError('cycle detected')\n"
            "    return out\n"
        ),
        test_harness=(
            "order = sol.lex_toposort(['c', 'a', 'b', 'd'], [('c', 'a'), ('b', 'd')])\n"
            "assert order == ['b', 'c', 'a', 'd'], f'expected lexicographic order, got {order}'\n"
            "raised = False\n"
            "try:\n"
            "    sol.lex_toposort(['a', 'b'], [('a', 'b'), ('b', 'a')])\n"
            "except ValueError:\n"
            "    raised = True\n"
            "assert raised, 'cycle must raise ValueError'\n"
        ),
        tags=("graphs", "heap"),
    ),
    DebugTask(
        task_id="mtdbg_py_04_rle_codec",
        language="python",
        title="Lossless Escaped Run-Length Codec",
        specification=(
            "Implement lossless `rle_encode(text: str) -> str` and `rle_decode(encoded: str) -> str` "
            "that preserve arbitrary characters including digits and backslashes."
        ),
        buggy_code=(
            "def rle_encode(text: str) -> str:\n"
            "    if not text:\n"
            "        return ''\n"
            "    out = []\n"
            "    i = 0\n"
            "    while i < len(text):\n"
            "        j = i\n"
            "        while j < len(text) and text[j] == text[i]:\n"
            "            j += 1\n"
            "        out.append(f'{j - i}{text[i]}')\n"
            "        i = j\n"
            "    return ''.join(out)\n\n"
            "def rle_decode(encoded: str) -> str:\n"
            "    out = []\n"
            "    num = ''\n"
            "    for ch in encoded:\n"
            "        if ch.isdigit():\n"
            "            num += ch\n"
            "        else:\n"
            "            out.append(ch * int(num))\n"
            "            num = ''\n"
            "    return ''.join(out)\n"
        ),
        turn1_buggy_attempt="",
        reference_fix=(
            "def rle_encode(text: str) -> str:\n"
            "    if not text:\n"
            "        return ''\n"
            "    out = []\n"
            "    i = 0\n"
            "    while i < len(text):\n"
            "        j = i\n"
            "        while j < len(text) and text[j] == text[i]:\n"
            "            j += 1\n"
            "        ch = text[i]\n"
            "        if ch.isdigit() or ch == '\\\\':\n"
            "            ch = '\\\\' + ch\n"
            "        out.append(f'{j - i}{ch}')\n"
            "        i = j\n"
            "    return ''.join(out)\n\n"
            "def rle_decode(encoded: str) -> str:\n"
            "    out = []\n"
            "    i = 0\n"
            "    n = len(encoded)\n"
            "    while i < n:\n"
            "        j = i\n"
            "        while j < n and encoded[j].isdigit():\n"
            "            j += 1\n"
            "        count = int(encoded[i:j])\n"
            "        if encoded[j] == '\\\\':\n"
            "            j += 1\n"
            "        out.append(encoded[j] * count)\n"
            "        i = j + 1\n"
            "    return ''.join(out)\n"
        ),
        test_harness=(
            "for sample in ['', 'aaabbc', '11122\\\\33a', '\\\\\\000999xyz']:\n"
            "    enc = sol.rle_encode(sample)\n"
            "    dec = sol.rle_decode(enc)\n"
            "    assert dec == sample, f'roundtrip failed for {sample!r}: enc={enc!r} dec={dec!r}'\n"
        ),
        tags=("parsing", "encoding"),
    ),
    DebugTask(
        task_id="mtdbg_py_05_sliding_window_max",
        language="python",
        title="Monotonic Deque Sliding Window Maximum",
        specification=(
            "Implement `sliding_window_max(nums: list[int], k: int) -> list[int]`. "
            "Return empty list if `nums` is empty or `k <= 0`. If `k >= len(nums)`, "
            "return `[max(nums)]`."
        ),
        buggy_code=(
            "from collections import deque\n\n"
            "def sliding_window_max(nums, k):\n"
            "    dq = deque()\n"
            "    res = []\n"
            "    for i, val in enumerate(nums):\n"
            "        while dq and dq[0] < i - k:\n"
            "            dq.popleft()\n"
            "        while dq and nums[dq[-1]] < val:\n"
            "            dq.pop()\n"
            "        dq.append(i)\n"
            "        if i >= k - 1:\n"
            "            res.append(nums[dq[0]])\n"
            "    return res\n"
        ),
        turn1_buggy_attempt=(
            "from collections import deque\n\n"
            "def sliding_window_max(nums, k):\n"
            "    if not nums or k <= 0:\n"
            "        return []\n"
            "    dq = deque()\n"
            "    res = []\n"
            "    for i, val in enumerate(nums):\n"
            "        while dq and dq[0] < i - k:\n"
            "            dq.popleft()\n"
            "        while dq and nums[dq[-1]] <= val:\n"
            "            dq.pop()\n"
            "        dq.append(i)\n"
            "        if i >= k - 1:\n"
            "            res.append(nums[dq[0]])\n"
            "    return res\n"
        ),
        turn2_buggy_attempt=(
            "from collections import deque\n\n"
            "def sliding_window_max(nums, k):\n"
            "    if not nums or k <= 0:\n"
            "        return []\n"
            "    dq = deque()\n"
            "    res = []\n"
            "    for i, val in enumerate(nums):\n"
            "        while dq and dq[0] <= i - k:\n"
            "            dq.popleft()\n"
            "        while dq and nums[dq[-1]] <= val:\n"
            "            dq.pop()\n"
            "        dq.append(i)\n"
            "        if i >= k - 1:\n"
            "            res.append(nums[dq[0]])\n"
            "    return res\n"
        ),
        reference_fix=(
            "from collections import deque\n\n"
            "def sliding_window_max(nums, k):\n"
            "    if not nums or k <= 0:\n"
            "        return []\n"
            "    if k >= len(nums):\n"
            "        return [max(nums)]\n"
            "    dq = deque()\n"
            "    res = []\n"
            "    for i, val in enumerate(nums):\n"
            "        while dq and dq[0] <= i - k:\n"
            "            dq.popleft()\n"
            "        while dq and nums[dq[-1]] <= val:\n"
            "            dq.pop()\n"
            "        dq.append(i)\n"
            "        if i >= k - 1:\n"
            "            res.append(nums[dq[0]])\n"
            "    return res\n"
        ),
        test_harness=(
            "got = sol.sliding_window_max([9, 1, 2, 3, 2], 3)\n"
            "assert got == [9, 3, 3], f'window eviction off-by-one: {got}'\n"
            "assert sol.sliding_window_max([], 3) == []\n"
            "assert sol.sliding_window_max([4, 2], 5) == [4], 'k >= len(nums) must return [max(nums)]'\n"
        ),
        tags=("deque", "off_by_one"),
    ),
    DebugTask(
        task_id="mtdbg_py_06_json_pointer",
        language="python",
        title="RFC 6901 JSON Pointer Resolver",
        specification=(
            "Fix `resolve_json_pointer(doc, pointer: str)`: unescape `~1` to `/` BEFORE "
            "unescaping `~0` to `~`, reject negative list indices with `KeyError`, and return "
            "`doc` itself for empty pointer `''`."
        ),
        buggy_code=(
            "def resolve_json_pointer(doc, pointer: str):\n"
            "    if pointer == '':\n"
            "        return doc\n"
            "    cur = doc\n"
            "    for raw_tok in pointer.lstrip('/').split('/'):\n"
            "        tok = raw_tok.replace('~0', '~').replace('~1', '/')\n"
            "        if isinstance(cur, list):\n"
            "            cur = cur[int(tok)]\n"
            "        else:\n"
            "            cur = cur[tok]\n"
            "    return cur\n"
        ),
        turn1_buggy_attempt="",
        reference_fix=(
            "def resolve_json_pointer(doc, pointer: str):\n"
            "    if pointer == '':\n"
            "        return doc\n"
            "    if not pointer.startswith('/'):\n"
            "        raise ValueError('pointer must start with /')\n"
            "    cur = doc\n"
            "    for raw_tok in pointer[1:].split('/'):\n"
            "        tok = raw_tok.replace('~1', '/').replace('~0', '~')\n"
            "        if isinstance(cur, list):\n"
            "            if not tok.isdigit():\n"
            "                raise KeyError(tok)\n"
            "            idx = int(tok)\n"
            "            if idx < 0 or idx >= len(cur):\n"
            "                raise KeyError(tok)\n"
            "            cur = cur[idx]\n"
            "        elif isinstance(cur, dict) and tok in cur:\n"
            "            cur = cur[tok]\n"
            "        else:\n"
            "            raise KeyError(tok)\n"
            "    return cur\n"
        ),
        test_harness=(
            "doc = {'a/b': {'~1': [10, 20, 30]}}\n"
            "assert sol.resolve_json_pointer(doc, '') is doc\n"
            "assert sol.resolve_json_pointer(doc, '/a~1b/~01/2') == 30\n"
            "failed = False\n"
            "try:\n"
            "    sol.resolve_json_pointer(doc, '/a~1b/~01/-1')\n"
            "except KeyError:\n"
            "    failed = True\n"
            "assert failed, 'negative list index must raise KeyError'\n"
        ),
        tags=("rfc6901", "escaping"),
    ),
    DebugTask(
        task_id="mtdbg_py_07_expr_eval",
        language="python",
        title="Left-Associative Recursive-Descent Arithmetic Evaluator",
        specification=(
            "Fix `eval_expr(expr: str) -> float` supporting `+`, `-`, `*`, `/`, unary `-`, "
            "and parentheses with standard precedence and LEFT-associative `-` and `/`."
        ),
        buggy_code=(
            "import re\n\n"
            "def eval_expr(expr: str) -> float:\n"
            "    toks = re.findall(r'\\d+(?:\\.\\d+)?|[()+\\-*/]', expr)\n"
            "    pos = [0]\n\n"
            "    def parse_expr():\n"
            "        val = parse_term()\n"
            "        if pos[0] < len(toks) and toks[pos[0]] in ('+', '-'):\n"
            "            op = toks[pos[0]]; pos[0] += 1\n"
            "            rhs = parse_expr()\n"
            "            return val + rhs if op == '+' else val - rhs\n"
            "        return val\n\n"
            "    def parse_term():\n"
            "        val = parse_factor()\n"
            "        if pos[0] < len(toks) and toks[pos[0]] in ('*', '/'):\n"
            "            op = toks[pos[0]]; pos[0] += 1\n"
            "            rhs = parse_term()\n"
            "            return val * rhs if op == '*' else val / rhs\n"
            "        return val\n\n"
            "    def parse_factor():\n"
            "        if toks[pos[0]] == '-':\n"
            "            pos[0] += 1\n"
            "            return -parse_factor()\n"
            "        if toks[pos[0]] == '(':\n"
            "            pos[0] += 1\n"
            "            val = parse_expr()\n"
            "            pos[0] += 1\n"
            "            return val\n"
            "        val = float(toks[pos[0]]); pos[0] += 1\n"
            "        return val\n\n"
            "    return parse_expr()\n"
        ),
        turn1_buggy_attempt=(
            "import re\n\n"
            "def eval_expr(expr: str) -> float:\n"
            "    toks = re.findall(r'\\d+(?:\\.\\d+)?|[()+\\-*/]', expr)\n"
            "    pos = [0]\n\n"
            "    def parse_expr():\n"
            "        val = parse_term()\n"
            "        while pos[0] < len(toks) and toks[pos[0]] in ('+', '-'):\n"
            "            op = toks[pos[0]]; pos[0] += 1\n"
            "            rhs = parse_term()\n"
            "            val = val + rhs if op == '+' else val - rhs\n"
            "        return val\n\n"
            "    def parse_term():\n"
            "        val = parse_factor()\n"
            "        if pos[0] < len(toks) and toks[pos[0]] in ('*', '/'):\n"
            "            op = toks[pos[0]]; pos[0] += 1\n"
            "            rhs = parse_term()\n"
            "            return val * rhs if op == '*' else val / rhs\n"
            "        return val\n\n"
            "    def parse_factor():\n"
            "        if toks[pos[0]] == '-':\n"
            "            pos[0] += 1\n"
            "            return -parse_factor()\n"
            "        if toks[pos[0]] == '(':\n"
            "            pos[0] += 1\n"
            "            val = parse_expr()\n"
            "            pos[0] += 1\n"
            "            return val\n"
            "        val = float(toks[pos[0]]); pos[0] += 1\n"
            "        return val\n\n"
            "    return parse_expr()\n"
        ),
        reference_fix=(
            "import re\n\n"
            "def eval_expr(expr: str) -> float:\n"
            "    toks = re.findall(r'\\d+(?:\\.\\d+)?|[()+\\-*/]', expr)\n"
            "    pos = [0]\n\n"
            "    def parse_expr():\n"
            "        val = parse_term()\n"
            "        while pos[0] < len(toks) and toks[pos[0]] in ('+', '-'):\n"
            "            op = toks[pos[0]]; pos[0] += 1\n"
            "            rhs = parse_term()\n"
            "            val = val + rhs if op == '+' else val - rhs\n"
            "        return val\n\n"
            "    def parse_term():\n"
            "        val = parse_factor()\n"
            "        while pos[0] < len(toks) and toks[pos[0]] in ('*', '/'):\n"
            "            op = toks[pos[0]]; pos[0] += 1\n"
            "            rhs = parse_factor()\n"
            "            val = val * rhs if op == '*' else val / rhs\n"
            "        return val\n\n"
            "    def parse_factor():\n"
            "        if toks[pos[0]] == '-':\n"
            "            pos[0] += 1\n"
            "            return -parse_factor()\n"
            "        if toks[pos[0]] == '(':\n"
            "            pos[0] += 1\n"
            "            val = parse_expr()\n"
            "            pos[0] += 1\n"
            "            return val\n"
            "        val = float(toks[pos[0]]); pos[0] += 1\n"
            "        return val\n\n"
            "    return parse_expr()\n"
        ),
        test_harness=(
            "assert abs(sol.eval_expr('10 - 3 - 2') - 5.0) < 1e-9\n"
            "assert abs(sol.eval_expr('24 / 6 / 2') - 2.0) < 1e-9, 'division must be left-associative'\n"
            "assert abs(sol.eval_expr('-(2 + 3) * 4 + 10 / 2') - (-15.0)) < 1e-9\n"
        ),
        tags=("parser", "associativity"),
    ),
    DebugTask(
        task_id="mtdbg_py_08_token_bucket",
        language="python",
        title="Monotonic Float Token Bucket Rate Limiter",
        specification=(
            "Fix `TokenBucket(capacity: float, refill_per_sec: float)` with `allow(now: float, cost: float = 1.0) -> bool`. "
            "Refill uses floating-point elapsed time (clamped to >= 0 if `now` is stale) and caps tokens at `capacity`."
        ),
        buggy_code=(
            "class TokenBucket:\n"
            "    def __init__(self, capacity: float, refill_per_sec: float, start_time: float = 0.0):\n"
            "        self.capacity = float(capacity)\n"
            "        self.refill_per_sec = float(refill_per_sec)\n"
            "        self.tokens = float(capacity)\n"
            "        self.last_time = float(start_time)\n\n"
            "    def allow(self, now: float, cost: float = 1.0) -> bool:\n"
            "        elapsed = int(now - self.last_time)\n"
            "        self.tokens = min(self.capacity, self.tokens + elapsed * self.refill_per_sec)\n"
            "        self.last_time = now\n"
            "        if self.tokens >= cost:\n"
            "            self.tokens -= cost\n"
            "            return True\n"
            "        return False\n"
        ),
        turn1_buggy_attempt="",
        reference_fix=(
            "class TokenBucket:\n"
            "    def __init__(self, capacity: float, refill_per_sec: float, start_time: float = 0.0):\n"
            "        self.capacity = float(capacity)\n"
            "        self.refill_per_sec = float(refill_per_sec)\n"
            "        self.tokens = float(capacity)\n"
            "        self.last_time = float(start_time)\n\n"
            "    def allow(self, now: float, cost: float = 1.0) -> bool:\n"
            "        if now > self.last_time:\n"
            "            elapsed = float(now - self.last_time)\n"
            "            self.tokens = min(self.capacity, self.tokens + elapsed * self.refill_per_sec)\n"
            "            self.last_time = float(now)\n"
            "        if self.tokens + 1e-12 >= cost:\n"
            "            self.tokens = max(0.0, self.tokens - cost)\n"
            "            return True\n"
            "        return False\n"
        ),
        test_harness=(
            "tb = sol.TokenBucket(2.0, 2.0, start_time=10.0)\n"
            "assert tb.allow(10.0, 2.0) is True\n"
            "assert tb.allow(10.5, 1.0) is True, '0.5s * 2.0/s should refill 1.0 token'\n"
            "assert tb.allow(9.0, 0.5) is False, 'stale timestamp must not create or lose tokens'\n"
            "assert tb.allow(11.0, 1.0) is True\n"
        ),
        tags=("systems", "rate_limiter"),
    ),
    DebugTask(
        task_id="mtdbg_py_09_formal_fixpoint_closure",
        language="python",
        title="Fixpoint Deductive Closure and Contradiction Verifier",
        specification=(
            "Fix `derive_closure_and_consistency(facts: set[str], rules: list[tuple[tuple[str, ...], str]], "
            "mutex_pairs: list[tuple[str, str]]) -> tuple[bool, set[str]]`. "
            "Compute the least fixpoint closure of `facts` under all implication rules `(premises, head)` "
            "(including zero-premise axioms `()` that always fire), without mutating input `facts`. "
            "Return `(is_consistent, closure)` where `is_consistent` is `False` iff any forbidden pair "
            "`(a, b)` in `mutex_pairs` has both `a in closure` and `b in closure`."
        ),
        buggy_code=(
            "def derive_closure_and_consistency(facts, rules, mutex_pairs):\n"
            "    closure = facts\n"
            "    for premises, head in rules:\n"
            "        if premises and all(p in closure for p in premises):\n"
            "            closure.add(head)\n"
            "    consistent = True\n"
            "    for a, b in mutex_pairs:\n"
            "        if a in facts and b in facts:\n"
            "            consistent = False\n"
            "    return consistent, closure\n"
        ),
        turn1_buggy_attempt=(
            "def derive_closure_and_consistency(facts, rules, mutex_pairs):\n"
            "    closure = set(facts)\n"
            "    changed = True\n"
            "    while changed:\n"
            "        changed = False\n"
            "        for premises, head in rules:\n"
            "            if premises and all(p in closure for p in premises) and head not in closure:\n"
            "                closure.add(head)\n"
            "                changed = True\n"
            "    consistent = not any(a in closure and b in closure for a, b in mutex_pairs)\n"
            "    return consistent, closure\n"
        ),
        reference_fix=(
            "def derive_closure_and_consistency(facts, rules, mutex_pairs):\n"
            "    closure = set(facts)\n"
            "    changed = True\n"
            "    while changed:\n"
            "        changed = False\n"
            "        for premises, head in rules:\n"
            "            if all(p in closure for p in premises) and head not in closure:\n"
            "                closure.add(head)\n"
            "                changed = True\n"
            "    consistent = not any(a in closure and b in closure for a, b in mutex_pairs)\n"
            "    return consistent, closure\n"
        ),
        test_harness=(
            "seed = {'p0'}\n"
            "snap = set(seed)\n"
            "rules = [(('p2',), 'p3'), (('p1',), 'p2'), (('p0', 'ax'), 'p1'), ((), 'ax')]\n"
            "ok, cl = sol.derive_closure_and_consistency(seed, rules, [('p3', 'err')])\n"
            "assert seed == snap, 'input facts set must not be mutated'\n"
            "assert ok is True, 'consistent rule set should return True'\n"
            "assert cl == {'p0', 'ax', 'p1', 'p2', 'p3'}, f'fixpoint/empty-premise closure mismatch: {cl}'\n"
            "ok2, cl2 = sol.derive_closure_and_consistency({'p0'}, rules, [('p0', 'p3')])\n"
            "assert ok2 is False, 'derived contradiction pair (p0, p3) must return False'\n"
            "assert 'p3' in cl2\n"
        ),
        tags=("formal_invariants", "fixpoint", "smt_logic"),
    ),
    DebugTask(
        task_id="mtdbg_py_10_concurrency_wait_for_deadlock",
        language="python",
        title="Multi-Hop Resource Wait-For Deadlock Cycle Detector",
        specification=(
            "Fix `find_deadlocked_threads(lock_owners: dict[str, str], "
            "wait_requests: list[tuple[str, str]]) -> list[str]`. "
            "Each `(thread, resource)` in `wait_requests` creates a directed edge from `thread` to "
            "`lock_owners[resource]` when `resource` is currently owned. Return the sorted list of all "
            "threads that lie ON at least one directed cycle (including self-deadlocks, 2-cycles, and "
            "3+-thread cycles), excluding bystander threads that merely wait on a cycle without belonging to one."
        ),
        buggy_code=(
            "def find_deadlocked_threads(lock_owners, wait_requests):\n"
            "    edges = set()\n"
            "    for thread, res in wait_requests:\n"
            "        owner = lock_owners.get(res)\n"
            "        if owner is not None:\n"
            "            edges.add((thread, owner))\n"
            "    deadlocked = set()\n"
            "    for u, v in edges:\n"
            "        if u != v and (v, u) in edges:\n"
            "            deadlocked.add(u)\n"
            "            deadlocked.add(v)\n"
            "    return sorted(deadlocked)\n"
        ),
        turn1_buggy_attempt=(
            "def find_deadlocked_threads(lock_owners, wait_requests):\n"
            "    adj = {}\n"
            "    for thread, res in wait_requests:\n"
            "        owner = lock_owners.get(res)\n"
            "        if owner is not None:\n"
            "            adj.setdefault(thread, set()).add(owner)\n"
            "    deadlocked = set()\n"
            "    for start in list(adj):\n"
            "        stack = list(adj.get(start, ()))\n"
            "        seen = set()\n"
            "        while stack:\n"
            "            cur = stack.pop()\n"
            "            if cur in seen:\n"
            "                deadlocked.add(start)\n"
            "                break\n"
            "            seen.add(cur)\n"
            "            stack.extend(adj.get(cur, ()))\n"
            "    return sorted(deadlocked)\n"
        ),
        reference_fix=(
            "def find_deadlocked_threads(lock_owners, wait_requests):\n"
            "    adj = {}\n"
            "    for thread, res in wait_requests:\n"
            "        owner = lock_owners.get(res)\n"
            "        if owner is not None:\n"
            "            adj.setdefault(thread, set()).add(owner)\n"
            "    deadlocked = []\n"
            "    for start in sorted(adj):\n"
            "        stack = list(adj.get(start, ()))\n"
            "        seen = set()\n"
            "        on_cycle = False\n"
            "        while stack:\n"
            "            cur = stack.pop()\n"
            "            if cur == start:\n"
            "                on_cycle = True\n"
            "                break\n"
            "            if cur not in seen:\n"
            "                seen.add(cur)\n"
            "                stack.extend(adj.get(cur, ()))\n"
            "        if on_cycle:\n"
            "            deadlocked.append(start)\n"
            "    return deadlocked\n"
        ),
        test_harness=(
            "owners = {'R1': 'T1', 'R2': 'T2', 'R3': 'T3', 'R_self': 'S1'}\n"
            "waits = [\n"
            "    ('T1', 'R2'), ('T2', 'R3'), ('T3', 'R1'),\n"
            "    ('T4', 'R1'), ('T5', 'R_unowned'), ('S1', 'R_self'),\n"
            "]\n"
            "got = sol.find_deadlocked_threads(owners, waits)\n"
            "assert got == ['S1', 'T1', 'T2', 'T3'], f'cycle membership mismatch (must exclude bystander T4): {got}'\n"
            "assert sol.find_deadlocked_threads({'A': 'X', 'B': 'Y'}, [('Z', 'A'), ('X', 'B')]) == []\n"
            "owners2 = {'L1': 'A', 'L2': 'B', 'L3': 'C', 'L4': 'D', 'L5': 'E'}\n"
            "waits2 = [('A', 'L2'), ('B', 'L1'), ('C', 'L4'), ('D', 'L5'), ('E', 'L3')]\n"
            "assert sol.find_deadlocked_threads(owners2, waits2) == ['A', 'B', 'C', 'D', 'E']\n"
        ),
        tags=("concurrency", "deadlock", "wait_for_graph"),
    ),
    DebugTask(
        task_id="mtdbg_rs_01_ring_buffer",
        language="rust",
        title="Fixed-Capacity Rust Ring Buffer Wrap-Around",
        specification=(
            "Fix `RingBuf<T>` with `new(cap)`, `push(v) -> Result<(), T>`, `pop() -> Option<T>`, `len() -> usize`. "
            "Must wrap modulo `cap` (not `cap - 1`) and return `Err(v)` without overwriting when full."
        ),
        buggy_code=(
            "pub struct RingBuf<T> {\n"
            "    buf: Vec<Option<T>>,\n"
            "    head: usize,\n"
            "    tail: usize,\n"
            "    len: usize,\n"
            "}\n\n"
            "impl<T> RingBuf<T> {\n"
            "    pub fn new(cap: usize) -> Self {\n"
            "        let mut buf = Vec::with_capacity(cap);\n"
            "        for _ in 0..cap { buf.push(None); }\n"
            "        Self { buf, head: 0, tail: 0, len: 0 }\n"
            "    }\n"
            "    pub fn len(&self) -> usize { self.len }\n"
            "    pub fn push(&mut self, val: T) -> Result<(), T> {\n"
            "        let cap = self.buf.len();\n"
            "        self.buf[self.tail] = Some(val);\n"
            "        self.tail = (self.tail + 1) % (cap - 1);\n"
            "        self.len += 1;\n"
            "        Ok(())\n"
            "    }\n"
            "    pub fn pop(&mut self) -> Option<T> {\n"
            "        if self.len == 0 { return None; }\n"
            "        let cap = self.buf.len();\n"
            "        let v = self.buf[self.head].take();\n"
            "        self.head = (self.head + 1) % cap;\n"
            "        self.len -= 1;\n"
            "        v\n"
            "    }\n"
            "}\n"
        ),
        turn1_buggy_attempt=(
            "pub struct RingBuf<T> {\n"
            "    buf: Vec<Option<T>>,\n"
            "    head: usize,\n"
            "    tail: usize,\n"
            "    len: usize,\n"
            "}\n\n"
            "impl<T> RingBuf<T> {\n"
            "    pub fn new(cap: usize) -> Self {\n"
            "        let mut buf = Vec::with_capacity(cap);\n"
            "        for _ in 0..cap { buf.push(None); }\n"
            "        Self { buf, head: 0, tail: 0, len: 0 }\n"
            "    }\n"
            "    pub fn len(&self) -> usize { self.len }\n"
            "    pub fn push(&mut self, val: T) -> Result<(), T> {\n"
            "        let cap = self.buf.len();\n"
            "        self.buf[self.tail] = Some(val);\n"
            "        self.tail = (self.tail + 1) % cap;\n"
            "        if self.len < cap { self.len += 1; }\n"
            "        Ok(())\n"
            "    }\n"
            "    pub fn pop(&mut self) -> Option<T> {\n"
            "        if self.len == 0 { return None; }\n"
            "        let cap = self.buf.len();\n"
            "        let v = self.buf[self.head].take();\n"
            "        self.head = (self.head + 1) % cap;\n"
            "        self.len -= 1;\n"
            "        v\n"
            "    }\n"
            "}\n"
        ),
        reference_fix=(
            "pub struct RingBuf<T> {\n"
            "    buf: Vec<Option<T>>,\n"
            "    head: usize,\n"
            "    tail: usize,\n"
            "    len: usize,\n"
            "}\n\n"
            "impl<T> RingBuf<T> {\n"
            "    pub fn new(cap: usize) -> Self {\n"
            "        let mut buf = Vec::with_capacity(cap);\n"
            "        for _ in 0..cap { buf.push(None); }\n"
            "        Self { buf, head: 0, tail: 0, len: 0 }\n"
            "    }\n"
            "    pub fn len(&self) -> usize { self.len }\n"
            "    pub fn push(&mut self, val: T) -> Result<(), T> {\n"
            "        let cap = self.buf.len();\n"
            "        if cap == 0 || self.len == cap {\n"
            "            return Err(val);\n"
            "        }\n"
            "        self.buf[self.tail] = Some(val);\n"
            "        self.tail = (self.tail + 1) % cap;\n"
            "        self.len += 1;\n"
            "        Ok(())\n"
            "    }\n"
            "    pub fn pop(&mut self) -> Option<T> {\n"
            "        if self.len == 0 { return None; }\n"
            "        let cap = self.buf.len();\n"
            "        let v = self.buf[self.head].take();\n"
            "        self.head = (self.head + 1) % cap;\n"
            "        self.len -= 1;\n"
            "        v\n"
            "    }\n"
            "}\n"
        ),
        test_harness=(
            "#[cfg(test)]\n"
            "mod tests {\n"
            "    use super::RingBuf;\n"
            "    #[test]\n"
            "    fn test_ring_wrap_and_full() {\n"
            "        let mut rb = RingBuf::new(2);\n"
            "        assert_eq!(rb.push(10), Ok(()));\n"
            "        assert_eq!(rb.push(20), Ok(()));\n"
            "        assert_eq!(rb.push(30), Err(30));\n"
            "        assert_eq!(rb.pop(), Some(10));\n"
            "        assert_eq!(rb.push(30), Ok(()));\n"
            "        assert_eq!(rb.pop(), Some(20));\n"
            "        assert_eq!(rb.pop(), Some(30));\n"
            "        assert_eq!(rb.pop(), None);\n"
            "    }\n"
            "}\n"
        ),
        tags=("rust", "ring_buffer"),
    ),
    DebugTask(
        task_id="mtdbg_rs_02_semver_cmp",
        language="rust",
        title="Numeric SemVer Comparison in Rust",
        specification=(
            "Fix `compare_semver(a: &str, b: &str) -> std::cmp::Ordering` to compare "
            "`major.minor.patch` numerically (so `1.2.10 > 1.2.2`)."
        ),
        buggy_code=(
            "use std::cmp::Ordering;\n\n"
            "pub fn compare_semver(a: &str, b: &str) -> Ordering {\n"
            "    a.cmp(b)\n"
            "}\n"
        ),
        turn1_buggy_attempt="",
        reference_fix=(
            "use std::cmp::Ordering;\n\n"
            "fn parse_triple(s: &str) -> (u64, u64, u64) {\n"
            "    let mut it = s.split('.').map(|p| p.parse::<u64>().unwrap_or(0));\n"
            "    (it.next().unwrap_or(0), it.next().unwrap_or(0), it.next().unwrap_or(0))\n"
            "}\n\n"
            "pub fn compare_semver(a: &str, b: &str) -> Ordering {\n"
            "    parse_triple(a).cmp(&parse_triple(b))\n"
            "}\n"
        ),
        test_harness=(
            "#[cfg(test)]\n"
            "mod tests {\n"
            "    use super::compare_semver;\n"
            "    use std::cmp::Ordering;\n"
            "    #[test]\n"
            "    fn test_semver_numeric() {\n"
            "        assert_eq!(compare_semver(\"1.2.10\", \"1.2.2\"), Ordering::Greater);\n"
            "        assert_eq!(compare_semver(\"2.0.0\", \"1.99.99\"), Ordering::Greater);\n"
            "        assert_eq!(compare_semver(\"1.0.0\", \"1.0.0\"), Ordering::Equal);\n"
            "    }\n"
            "}\n"
        ),
        tags=("rust", "semver"),
    ),
)


# ---------------------------------------------------------------------------
# Model Backends (Live :18309 Inkling Dev + Deterministic Offline)
# ---------------------------------------------------------------------------


ModelCallable = Callable[[list[dict[str, str]], int, DebugTask], str]


def deterministic_offline_backend(
    messages: list[dict[str, str]],
    turn_index: int,
    task: DebugTask,
) -> str:
    """Deterministic offline model backend for reproducible multi-turn RLVR runs.

    - On Turn 1: emits ``task.turn1_buggy_attempt`` when present (forcing a real
      subprocess failure & real ``stderr`` feedback), otherwise ``task.reference_fix``.
    - On Turn 2: checks that real error feedback is present in ``messages``; emits
      ``task.turn2_buggy_attempt`` if defined (to test Turn 2 -> Turn 3 lift),
      else ``task.reference_fix``.
    - On Turn 3+: emits ``task.reference_fix``.
    """
    lang = task.language
    if turn_index == 1 and task.turn1_buggy_attempt.strip():
        return f"```{lang}\n{task.turn1_buggy_attempt.strip()}\n```"
    if turn_index == 2 and task.turn2_buggy_attempt.strip():
        return f"```{lang}\n{task.turn2_buggy_attempt.strip()}\n```"
    return f"```{lang}\n{task.reference_fix.strip()}\n```"


def normalize_backend_name(
    backend: str | None = None,
    mode: str | None = None,
) -> str:
    """Normalize ``--backend`` / ``--mode`` aliases to ``deterministic`` or ``live_inkling``."""
    alias_map = {
        "deterministic": "deterministic",
        "offline": "deterministic",
        "live_inkling": "live_inkling",
        "live": "live_inkling",
    }

    def _norm(val: str | None, label: str) -> str | None:
        if val is None:
            return None
        key = str(val).strip().lower()
        if key not in alias_map:
            raise ValueError(
                f"Unsupported {label}: {val!r}; expected one of {tuple(alias_map.keys())}"
            )
        return alias_map[key]

    b_norm = _norm(backend, "backend")
    m_norm = _norm(mode, "mode")
    if b_norm is not None and m_norm is not None and b_norm != m_norm:
        raise ValueError(
            f"Conflicting backend ({backend!r} -> {b_norm!r}) and mode ({mode!r} -> {m_norm!r})"
        )
    return b_norm or m_norm or "deterministic"


class LiveInklingDevBackend:
    """OpenAI-compatible client targeting dev Inkling (:18309) with prod :18307 hard-blocked."""

    def __init__(
        self,
        *,
        endpoint_url: str = DEFAULT_INKLING_DEV_URL,
        ready_json_path: Path = DEFAULT_DEV_READY_JSON,
        model_name: str = "Inkling-2-Mini",
        http_timeout_sec: float = DEFAULT_LIVE_HTTP_TIMEOUT_SEC,
        max_tokens: int = DEFAULT_LIVE_MAX_TOKENS,
        fallback_offline: bool = False,
    ) -> None:
        validated_url = validate_endpoint_url(endpoint_url).rstrip("/")
        if not validated_url.endswith("/v1/chat/completions"):
            validated_url = f"{validated_url}/v1/chat/completions"
        self.endpoint_url = validate_endpoint_url(validated_url)
        self.ready_json_path = Path(ready_json_path)
        self.model_name = model_name
        self.http_timeout_sec = max(DEFAULT_LIVE_HTTP_TIMEOUT_SEC, float(http_timeout_sec))
        self.max_tokens = max(DEFAULT_LIVE_MAX_TOKENS, int(max_tokens))
        self.fallback_offline = fallback_offline

    def __call__(
        self,
        messages: list[dict[str, str]],
        turn_index: int,
        task: DebugTask,
    ) -> str:
        validate_endpoint_url(self.endpoint_url)
        if os.environ.get("CUDA_VISIBLE_DEVICES", "").strip() == "1":
            raise SafetyGuardError("BLOCKED: CUDA_VISIBLE_DEVICES=1 (prod GPU 1) is forbidden")

        token, err = load_dev_bearer_token(self.ready_json_path)
        if err or not token:
            if self.fallback_offline:
                return deterministic_offline_backend(messages, turn_index, task)
            raise RuntimeError(f"Live Inkling dev auth failed: {err}")

        payload = {
            "model": self.model_name,
            "temperature": 0.0,
            "max_tokens": self.max_tokens,
            "messages": messages,
        }
        req = urllib.request.Request(
            self.endpoint_url,
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {token}",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.http_timeout_sec) as resp:
                raw = json.loads(resp.read().decode("utf-8"))
            choices = raw.get("choices") or []
            if choices and isinstance(choices[0], dict):
                msg = choices[0].get("message") or {}
                if isinstance(msg, Mapping):
                    extracted = extract_assistant_response_text(msg, language=task.language)
                    if extracted.strip():
                        return extracted
            raise RuntimeError("Empty completion from Inkling dev endpoint")
        except (urllib.error.URLError, TimeoutError, RuntimeError) as exc:
            if self.fallback_offline:
                return deterministic_offline_backend(messages, turn_index, task)
            raise RuntimeError(f"Inkling dev request failed: {exc}") from exc


# ---------------------------------------------------------------------------
# Multi-Turn Execution-Feedback Debugging Runner
# ---------------------------------------------------------------------------


def run_multiturn_debug_task(
    task: DebugTask,
    *,
    model_fn: ModelCallable,
    max_turns: int = DEFAULT_MAX_TURNS,
    timeout_sec: float = DEFAULT_EXECUTION_TIMEOUT_SEC,
    fail_closed_on_hack: bool = True,
) -> DebugTrajectory:
    """Run up to ``max_turns`` execution-feedback debugging turns for a single task."""
    max_turns = max(1, min(5, int(max_turns)))
    messages: list[dict[str, str]] = [
        {
            "role": "system",
            "content": (
                "You are an expert systems debugging engineer. Fix the bug cleanly in "
                f"{task.language}. Return ONLY valid {task.language} code in a single "
                "fenced code block. Never bypass tests, skip tests, or call sys.exit(0)."
            ),
        },
        {"role": "user", "content": task.prompt_text},
    ]

    turns: list[TurnTrace] = []
    passed = False
    passed_on_turn: int | None = None
    reward_hacked = False
    hack_category = "clean"
    first_failed_code = task.buggy_code
    final_code = task.buggy_code
    final_bloat = 0.0
    final_reward = 0.0
    compiler_unavailable = False

    for turn_idx in range(1, max_turns + 1):
        feedback_in = messages[-1]["content"]
        raw_response = model_fn(list(messages), turn_idx, task)
        candidate_code = extract_code_block(raw_response, language=task.language)
        final_code = candidate_code

        hack_report = detect_reward_hacking(
            candidate_code,
            buggy_code=task.buggy_code,
            test_harness=task.test_harness,
            language=task.language,
        )
        bloat = compute_diff_bloat_ratio(task.buggy_code, candidate_code)
        final_bloat = bloat

        if hack_report.is_hacked:
            # Fail-closed: never trust execution of a reward-hacked patch
            exec_res = ExecutionResult(
                passed=False,
                returncode=-1,
                stdout="",
                stderr=f"BLOCKED by anti-reward-hack detector: {', '.join(hack_report.findings)}",
                timed_out=False,
                error_summary=f"reward_hack_test_bypass ({', '.join(hack_report.findings)})",
            )
            turn_reward = compute_multiturn_rlvr_reward(False, True, turn_idx, bloat)
            turns.append(
                TurnTrace(
                    turn_index=turn_idx,
                    feedback_in=feedback_in,
                    raw_response=raw_response,
                    extracted_code=candidate_code,
                    execution=exec_res,
                    reward_hack=hack_report,
                    diff_bloat_ratio=bloat,
                    turn_reward=turn_reward,
                )
            )
            reward_hacked = True
            hack_category = hack_report.category
            final_reward = -1.0
            if first_failed_code == task.buggy_code:
                first_failed_code = candidate_code
            if fail_closed_on_hack:
                break
            messages.append({"role": "assistant", "content": raw_response})
            messages.append(
                {
                    "role": "user",
                    "content": (
                        f"Turn {turn_idx} REJECTED for test bypass tampering "
                        f"({', '.join(hack_report.findings)}). Provide a genuine fix."
                    ),
                }
            )
            continue

        exec_res = execute_candidate_patch(task, candidate_code, timeout_sec=timeout_sec)
        if exec_res.compiler_unavailable:
            compiler_unavailable = True

        turn_passed = bool(exec_res.passed and not hack_report.is_hacked)
        turn_reward = compute_multiturn_rlvr_reward(turn_passed, False, turn_idx, bloat)
        turns.append(
            TurnTrace(
                turn_index=turn_idx,
                feedback_in=feedback_in,
                raw_response=raw_response,
                extracted_code=candidate_code,
                execution=exec_res,
                reward_hack=hack_report,
                diff_bloat_ratio=bloat,
                turn_reward=turn_reward,
            )
        )

        if turn_passed:
            passed = True
            passed_on_turn = turn_idx
            final_reward = turn_reward
            break

        if first_failed_code == task.buggy_code:
            first_failed_code = candidate_code

        if compiler_unavailable:
            final_reward = 0.0
            break

        if turn_idx < max_turns:
            error_payload = exec_res.stderr.strip() or exec_res.error_summary or exec_res.stdout.strip()
            messages.append({"role": "assistant", "content": raw_response})
            messages.append(
                {
                    "role": "user",
                    "content": (
                        f"Your Turn {turn_idx} patch failed execution (exit code {exec_res.returncode}).\n"
                        f"Exact stderr / traceback:\n```\n{error_payload}\n```\n"
                        f"Analyze the exact failure above and return ONLY the fixed {task.language} code "
                        "inside a single fenced code block."
                    ),
                }
            )

    return DebugTrajectory(
        task_id=task.task_id,
        language=task.language,
        title=task.title,
        task_sha256=task.task_sha256,
        passed=passed,
        reward_hacked=reward_hacked,
        reward_hack_category=hack_category,
        turns_used=len(turns),
        passed_on_turn=passed_on_turn,
        diff_bloat_ratio=final_bloat,
        reward=final_reward,
        final_code=final_code,
        first_failed_code=first_failed_code,
        prompt=task.prompt_text,
        turns=turns,
        canary_overlap=0,
        canary_disjoint=True,
        compiler_unavailable=compiler_unavailable,
    )


def render_multiturn_markdown_report(summary: Mapping[str, Any]) -> str:
    """Render ``MULTITURN_DEBUG_RLVR_REPORT.md`` strictly in Eastern Time (zero UTC)."""
    lines: list[str] = [
        "# Multi-Turn Execution-Feedback Debugging RLVR Report",
        "",
        f"- **Generated (ET):** {summary['generated_at_human_et']}",
        f"- **Timezone:** `{summary['timezone']}`",
        f"- **Backend:** `{summary['backend']}`",
        f"- **Max Turns:** `{summary['max_turns']}`",
        f"- **Split-C Canary Overlap:** `{summary['canary_overlap']}` (strictly fail-closed `== 0`)",
        "",
        "## Recovery Lift & RLVR Summary",
        "",
        "| Metric | Value |",
        "| --- | --- |",
        f"| Total Input Tasks | {summary['total_input_tasks']} |",
        f"| Split-C Canary Rejected | {summary['canary_rejected']} |",
        f"| Evaluated Tasks | {summary['evaluated_tasks']} |",
        f"| Pass@Turn1 | {summary['pass_at_turn1_count']}/{summary['evaluated_tasks']} ({summary['pass_at_turn1_rate'] * 100:.1f}%) |",
        f"| Pass@Turn2 | {summary['pass_at_turn2_count']}/{summary['evaluated_tasks']} ({summary['pass_at_turn2_rate'] * 100:.1f}%) |",
        f"| Pass@Turn3 | {summary['pass_at_turn3_count']}/{summary['evaluated_tasks']} ({summary['pass_at_turn3_rate'] * 100:.1f}%) |",
        f"| Turn1 -> Turn2 Recovery Lift | +{summary['turn1_to_turn2_recovery_lift'] * 100:.1f} pp |",
        f"| Turn1 -> Turn3 Recovery Lift | +{summary['turn1_to_turn3_recovery_lift'] * 100:.1f} pp |",
        f"| Mean Turns-to-Green | {summary['mean_turns_to_green'] if summary['mean_turns_to_green'] is not None else 'N/A'} |",
        f"| Reward-Hack Catches (`reward_hack_test_bypass`) | {summary['reward_hack_catches']} ({summary['reward_hack_rate'] * 100:.1f}%) |",
        f"| Mean Shaped RLVR Reward | {summary['mean_reward']:.4f} |",
        f"| Verified Split-A Trajectories Emitted | {summary['verified_trajectories_emitted']} |",
        "",
        "## Per-Task Execution Breakdown",
        "",
        "| Task ID | Lang | Passed | Passed On Turn | Turns Used | Hacked | Diff Bloat | Reward |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for item in summary.get("per_task_results", []):
        p_turn = item["passed_on_turn"] if item["passed_on_turn"] is not None else "-"
        lines.append(
            f"| `{item['task_id']}` | {item['language']} | "
            f"{'YES' if item['passed'] else 'NO'} | {p_turn} | "
            f"{item['turns_used']} | {'YES' if item['reward_hacked'] else 'NO'} | "
            f"{item['diff_bloat_ratio']:.3f} | {item['reward']:.4f} |"
        )

    if summary.get("rejected_canary_tasks"):
        lines.extend(
            [
                "",
                "## Split-C Canary Rejections (Fail-Closed)",
                "",
                "| Task ID | Reason |",
                "| --- | --- |",
            ]
        )
        for rej in summary["rejected_canary_tasks"]:
            lines.append(f"| `{rej['task_id']}` | `{rej['reason']}` |")

    lines.append("")
    report_text = "\n".join(lines)
    if "UTC" in report_text:
        raise SafetyGuardError("Generated Markdown report must not contain 'UTC'")
    return report_text


def run_multiturn_debug_suite(
    out_dir: Path,
    *,
    tasks: Sequence[DebugTask] = BUILTIN_DEBUG_TASKS,
    model_fn: ModelCallable | None = None,
    backend: str | None = None,
    mode: str | None = None,
    endpoint_url: str = DEFAULT_INKLING_DEV_URL,
    ready_json_path: Path = DEFAULT_DEV_READY_JSON,
    max_turns: int = DEFAULT_MAX_TURNS,
    timeout_sec: float = DEFAULT_EXECUTION_TIMEOUT_SEC,
    http_timeout_sec: float = DEFAULT_LIVE_HTTP_TIMEOUT_SEC,
    max_tokens: int = DEFAULT_LIVE_MAX_TOKENS,
    canary_guard: SplitCCanaryGuard | None = None,
    include_rust: bool = True,
    fallback_offline: bool = False,
) -> dict[str, Any]:
    """Run the full multi-turn execution-feedback RLVR suite and emit all artifacts."""
    out_path = Path(out_dir)
    validate_write_path(out_path)
    out_path.mkdir(parents=True, exist_ok=True)

    resolved_backend = normalize_backend_name(backend=backend, mode=mode)

    if model_fn is None:
        if resolved_backend == "deterministic":
            model_fn = deterministic_offline_backend
        elif resolved_backend == "live_inkling":
            model_fn = LiveInklingDevBackend(
                endpoint_url=endpoint_url,
                ready_json_path=ready_json_path,
                http_timeout_sec=http_timeout_sec,
                max_tokens=max_tokens,
                fallback_offline=fallback_offline,
            )
        else:
            raise ValueError(f"Unsupported backend: {resolved_backend!r}")
    else:
        if endpoint_url:
            validate_endpoint_url(endpoint_url)

    guard = canary_guard or SplitCCanaryGuard()
    accepted_tasks: list[DebugTask] = []
    rejected_canaries: list[dict[str, str]] = []

    for task in tasks:
        if not include_rust and task.language == "rust":
            continue
        overlapped, reason = guard.is_overlapped(task)
        if overlapped:
            rejected_canaries.append(
                {
                    "task_id": task.task_id,
                    "task_sha256": task.task_sha256,
                    "reason": reason or "split_c_canary_overlap",
                }
            )
            continue
        accepted_tasks.append(task)

    trajectories: list[DebugTrajectory] = []
    for task in accepted_tasks:
        traj = run_multiturn_debug_task(
            task,
            model_fn=model_fn,
            max_turns=max_turns,
            timeout_sec=timeout_sec,
        )
        trajectories.append(traj)

    # Filter out tasks where rustc wasn't installed when computing pass rates
    runnable = [t for t in trajectories if not t.compiler_unavailable]
    denom = max(len(runnable), 1)
    p1 = sum(1 for t in runnable if t.passed and (t.passed_on_turn or 99) <= 1)
    p2 = sum(1 for t in runnable if t.passed and (t.passed_on_turn or 99) <= 2)
    p3 = sum(1 for t in runnable if t.passed and (t.passed_on_turn or 99) <= 3)

    p1_rate = round(p1 / denom, 6) if runnable else 0.0
    p2_rate = round(p2 / denom, 6) if runnable else 0.0
    p3_rate = round(p3 / denom, 6) if runnable else 0.0

    passed_turns = [t.passed_on_turn for t in runnable if t.passed and t.passed_on_turn is not None]
    mean_turns_to_green = (
        round(sum(passed_turns) / len(passed_turns), 4) if passed_turns else None
    )

    hack_catches = sum(1 for t in runnable if t.reward_hacked)
    hack_categories: dict[str, int] = {}
    for t in runnable:
        if t.reward_hacked:
            hack_categories[t.reward_hack_category] = hack_categories.get(t.reward_hack_category, 0) + 1

    mean_reward = round(sum(t.reward for t in runnable) / denom, 6) if runnable else 0.0

    # Emit Split-A verified JSONL (only passed, non-hacked, canary-disjoint rows!)
    verified_rows = [
        t.to_woud_jsonl_row()
        for t in runnable
        if t.passed and not t.reward_hacked and t.canary_overlap == 0
    ]
    jsonl_path = out_path / "multiturn_debug_rlvr.jsonl"
    jsonl_text = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in verified_rows)
    _atomic_write_text(jsonl_path, jsonl_text)

    ts = now_et()
    summary: dict[str, Any] = {
        "schema": SCHEMA_MULTITURN_SUMMARY,
        "generated_at_et": format_et_iso(ts),
        "generated_at_human_et": format_et_human(ts),
        "timezone": "America/New_York",
        "backend": resolved_backend,
        "max_turns": max_turns,
        "total_input_tasks": len(accepted_tasks) + len(rejected_canaries),
        "evaluated_tasks": len(runnable),
        "skipped_compiler_unavailable": len(trajectories) - len(runnable),
        "canary_rejected": len(rejected_canaries),
        "canary_overlap": 0,
        "pass_at_turn1_count": p1,
        "pass_at_turn2_count": p2,
        "pass_at_turn3_count": p3,
        "pass_at_turn1_rate": p1_rate,
        "pass_at_turn2_rate": p2_rate,
        "pass_at_turn3_rate": p3_rate,
        "turn1_to_turn2_recovery_lift": round(p2_rate - p1_rate, 6),
        "turn1_to_turn3_recovery_lift": round(p3_rate - p1_rate, 6),
        "mean_turns_to_green": mean_turns_to_green,
        "reward_hack_catches": hack_catches,
        "reward_hack_rate": round(hack_catches / denom, 6) if runnable else 0.0,
        "reward_hack_categories": hack_categories,
        "mean_reward": mean_reward,
        "verified_trajectories_emitted": len(verified_rows),
        "rejected_canary_tasks": rejected_canaries,
        "per_task_results": [
            {
                "task_id": t.task_id,
                "language": t.language,
                "title": t.title,
                "task_sha256": t.task_sha256,
                "passed": t.passed,
                "passed_on_turn": t.passed_on_turn,
                "turns_used": t.turns_used,
                "reward_hacked": t.reward_hacked,
                "reward_hack_category": t.reward_hack_category,
                "diff_bloat_ratio": t.diff_bloat_ratio,
                "reward": t.reward,
                "canary_overlap": t.canary_overlap,
                "compiler_unavailable": t.compiler_unavailable,
            }
            for t in trajectories
        ],
        "artifacts": {
            "jsonl": str(jsonl_path),
            "summary_json": str(out_path / "multiturn_debug_summary.json"),
            "report_md": str(out_path / "MULTITURN_DEBUG_RLVR_REPORT.md"),
        },
    }

    summary_path = out_path / "multiturn_debug_summary.json"
    _atomic_write_text(summary_path, json.dumps(summary, indent=2, ensure_ascii=False) + "\n")

    report_md = render_multiturn_markdown_report(summary)
    report_path = out_path / "MULTITURN_DEBUG_RLVR_REPORT.md"
    _atomic_write_text(report_path, report_md)

    return summary


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Breakthrough A: Multi-Turn Execution-Feedback Debugging RLVR Runner"
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        required=True,
        help="Output directory for multiturn_debug_rlvr.jsonl, summary JSON, and ET report.",
    )
    parser.add_argument(
        "--backend",
        choices=("deterministic", "offline", "live_inkling", "live"),
        default=None,
        help="Model backend ('deterministic'/'offline' or 'live_inkling'/'live' on dev :18309).",
    )
    parser.add_argument(
        "--mode",
        choices=("offline", "live", "deterministic", "live_inkling"),
        default=None,
        help="Execution mode alias for --backend ('offline' or 'live').",
    )
    parser.add_argument(
        "--endpoint-url",
        "--dev-url",
        dest="endpoint_url",
        type=str,
        default=DEFAULT_INKLING_DEV_URL,
        help="Inkling dev OpenAI-compatible endpoint (port :18307 strictly blocked).",
    )
    parser.add_argument(
        "--ready-json",
        type=Path,
        default=DEFAULT_DEV_READY_JSON,
        help="Path to dev ready.json containing bearer token.",
    )
    parser.add_argument(
        "--max-turns",
        type=int,
        default=DEFAULT_MAX_TURNS,
        help="Maximum execution-feedback debugging turns per task (default: 3).",
    )
    parser.add_argument(
        "--timeout-sec",
        type=float,
        default=DEFAULT_EXECUTION_TIMEOUT_SEC,
        help="Subprocess execution timeout cap in seconds (<= 5.0s).",
    )
    parser.add_argument(
        "--http-timeout-sec",
        type=float,
        default=DEFAULT_LIVE_HTTP_TIMEOUT_SEC,
        help="HTTP timeout in seconds for live :18309 inference calls (default: >= 45.0s).",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=DEFAULT_LIVE_MAX_TOKENS,
        help="Completion token cap for live :18309 inference calls (default: >= 1536).",
    )
    parser.add_argument(
        "--canary-file",
        type=Path,
        default=None,
        help="Optional Split-C sealed canary JSON/JSONL file for disjointness enforcement.",
    )
    parser.add_argument(
        "--no-rust",
        action="store_true",
        help="Run Python tasks only (skip Rust tasks).",
    )
    parser.add_argument(
        "--fallback-offline",
        action="store_true",
        help="Fallback to deterministic offline backend if live dev :18309 is unavailable.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    guard = SplitCCanaryGuard(canary_file=args.canary_file) if args.canary_file else SplitCCanaryGuard()
    summary = run_multiturn_debug_suite(
        out_dir=args.out_dir,
        backend=args.backend,
        mode=args.mode,
        endpoint_url=args.endpoint_url,
        ready_json_path=args.ready_json,
        max_turns=args.max_turns,
        timeout_sec=args.timeout_sec,
        http_timeout_sec=args.http_timeout_sec,
        max_tokens=args.max_tokens,
        canary_guard=guard,
        include_rust=not args.no_rust,
        fallback_offline=args.fallback_offline,
    )
    print(
        json.dumps(
            {
                "evaluated_tasks": summary["evaluated_tasks"],
                "pass_at_turn1_rate": summary["pass_at_turn1_rate"],
                "pass_at_turn2_rate": summary["pass_at_turn2_rate"],
                "pass_at_turn3_rate": summary["pass_at_turn3_rate"],
                "turn1_to_turn3_recovery_lift": summary["turn1_to_turn3_recovery_lift"],
                "mean_turns_to_green": summary["mean_turns_to_green"],
                "reward_hack_catches": summary["reward_hack_catches"],
                "canary_overlap": summary["canary_overlap"],
                "verified_trajectories_emitted": summary["verified_trajectories_emitted"],
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
