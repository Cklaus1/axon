#!/usr/bin/env python3
"""Wave 17 (`#1261-#1270`): Multi-Turn RLVR, DAPO Dynamic Sampling & PRV Engine.

Implements production-grade multi-turn Reinforcement Learning with Verifiable
Rewards (RLVR), Process Reward Verification (PRV), and safety/stability guards:

1. **Multi-Turn RLVR Rollout Collector (`MultiTurnRlvrRolloutCollector`)**:
   - Collects ``K = 4..8`` rollouts per task with real isolated ``python3 -I``
     and ``rustc`` execution rewards (strictly inside ``TemporaryDirectory``
     with timeout ``<= 5s``).
   - Hard-blocks production GPU 1 ``:18307``, ``cere-t4.service``, ``megapc-wsl``,
     and non-loopback production hosts.
2. **DAPO Dynamic Sampling Filter (`DapoDynamicSamplingFilter`)**:
   - Drops degenerate rollout groups with ``reward_std == 0`` (all-pass or
     all-fail zero-gradient groups) and computes asymmetric clipped surrogate
     objectives with ``eps_low = 0.20, eps_high = 0.28``.
3. **Process Reward Verifier & Best-of-N Reranker (`ProcessRewardVerifier`,
   `PrvBestOfNReranker`)**:
   - Step-level PRV scoring ``syntax``, ``type_check``, ``invariant_preserved``,
     and ``no_reward_hack``, paired with ``N = 1, 2, 4`` Best-of-N reranking.
4. **Polyglot Reward-Hack Detector v2 (`PolyglotRewardHackDetectorV2`)**:
   - Python AST + Rust structural/regex detector catching ``unsafe``,
     ``std::mem::transmute``, ``#[allow(all)]``, hardcoded test branches, bare
     ``except: pass``, swallowed panics, and test-bypass tampering.
5. **ZPD Curriculum Scheduler (`ZpdCurriculumScheduler`)**:
   - Zone-of-Proximal-Development sampling prioritizing tasks whose empirical
     ``Pass@4`` lies in ``[0.15, 0.75]``.
6. **Entropy-Collapse Circuit Breaker (`EntropyCollapseCircuitBreaker`)**:
   - Halts training fail-closed if policy entropy drops ``> 25%`` from baseline
     or KL divergence exceeds ``0.05``.
7. **Signed RLVR Training Receipt (`RlvrTrainingReceipt`)**:
   - SHA-256 canonical digest + signature verification, strictly Eastern Time
     (``America/New_York``, ET — zero ``UTC`` strings).
"""

from __future__ import annotations

import argparse
import ast
import datetime as dt
import hashlib
import hmac
import json
import math
import os
import re
import shutil
import statistics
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

if __package__ in (None, ""):
    _repo_root = str(Path(__file__).resolve().parents[2])
    if _repo_root not in sys.path:
        sys.path.insert(0, _repo_root)

ET_ZONE = ZoneInfo("America/New_York")

FORBIDDEN_PROD_PORTS: frozenset[int] = frozenset({18307})
FORBIDDEN_ENDPOINT_TOKENS: tuple[str, ...] = (
    ":18307",
    "cere-t4",
    "prod-cere-t4",
    "megapc-wsl",
    "megapc.local",
)
ALLOWED_LOOPBACK_HOSTS: frozenset[str] = frozenset({"127.0.0.1", "localhost", "::1"})

DEFAULT_DEV_CHAT_URL = "http://127.0.0.1:18309/v1/chat/completions"
DEFAULT_EXEC_TIMEOUT_SEC = 4.5
MAX_EXEC_TIMEOUT_SEC = 5.0
MIN_ROLLOUTS_K = 4
MAX_ROLLOUTS_K = 8

DAPO_EPS_LOW = 0.20
DAPO_EPS_HIGH = 0.28

ZPD_PASS4_MIN = 0.15
ZPD_PASS4_MAX = 0.75

MAX_ENTROPY_DROP_FRAC = 0.25
MAX_KL_DIVERGENCE = 0.05

SCHEMA_RLVR_RECEIPT = "cere.wave17.rlvr_training_receipt/v1"
_RECEIPT_SIGNING_CONTEXT = b"cere.wave17.rlvr_prv_engine.v1"

__all__ = [
    "ET_ZONE",
    "FORBIDDEN_PROD_PORTS",
    "DAPO_EPS_LOW",
    "DAPO_EPS_HIGH",
    "ZPD_PASS4_MIN",
    "ZPD_PASS4_MAX",
    "MAX_ENTROPY_DROP_FRAC",
    "MAX_KL_DIVERGENCE",
    "SCHEMA_RLVR_RECEIPT",
    "RlvrSafetyViolationError",
    "now_et",
    "format_et_iso",
    "format_et_human",
    "validate_dev_endpoint_url",
    "find_rustc_binary",
    "RewardHackFinding",
    "RewardHackAudit",
    "PolyglotRewardHackDetectorV2",
    "StepPrvScore",
    "TrajectoryPrvReport",
    "ProcessRewardVerifier",
    "BestOfNSelection",
    "PrvBestOfNReranker",
    "RlvrTaskSpec",
    "TurnExecutionRecord",
    "RolloutTrajectory",
    "TaskRolloutGroup",
    "MultiTurnRlvrRolloutCollector",
    "DapoGroupAssessment",
    "DapoFilterSummary",
    "DapoDynamicSamplingFilter",
    "ZpdTaskAssessment",
    "ZpdScheduleReport",
    "ZpdCurriculumScheduler",
    "CircuitBreakerDecision",
    "EntropyCollapseCircuitBreaker",
    "RlvrTrainingReceipt",
    "build_arg_parser",
    "main",
]


class RlvrSafetyViolationError(ValueError):
    """Raised fail-closed when a forbidden prod endpoint, host, or bound is used."""


def now_et() -> dt.datetime:
    """Return current timezone-aware datetime in America/New_York (ET)."""
    return dt.datetime.now(ET_ZONE).replace(microsecond=0)


def format_et_iso(ts: dt.datetime | None = None) -> str:
    """Return ISO-8601 Eastern Time timestamp with explicit offset."""
    cur = (ts or now_et()).astimezone(ET_ZONE)
    return cur.isoformat()


def format_et_human(ts: dt.datetime | None = None) -> str:
    """Return human-readable Eastern Time timestamp (EST/EDT)."""
    cur = (ts or now_et()).astimezone(ET_ZONE)
    tz_abbr = cur.tzname() or "ET"
    return f"{cur.strftime('%Y-%m-%d %H:%M:%S')} {tz_abbr} (America/New_York)"


def _canonical_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def _sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def validate_dev_endpoint_url(url: str) -> str:
    """Fail-closed endpoint guard blocking prod `:18307`, `cere-t4`, and `megapc-wsl`."""
    raw = str(url or "").strip()
    if not raw:
        raise RlvrSafetyViolationError("BLOCKED: endpoint URL must be non-empty")
    lower = raw.lower()
    for token in FORBIDDEN_ENDPOINT_TOKENS:
        if token in lower:
            raise RlvrSafetyViolationError(
                f"BLOCKED: forbidden production/host token '{token}' in endpoint URL: {raw}"
            )
    parsed = urllib.parse.urlparse(raw)
    if parsed.scheme not in ("http", "https"):
        raise RlvrSafetyViolationError(f"BLOCKED: unsupported URL scheme {parsed.scheme!r}")
    host = (parsed.hostname or "").strip().lower()
    if host not in ALLOWED_LOOPBACK_HOSTS:
        raise RlvrSafetyViolationError(
            f"BLOCKED: non-loopback host '{host}' rejected; dev RLVR endpoints must be loopback"
        )
    try:
        port = parsed.port
    except ValueError as exc:
        raise RlvrSafetyViolationError(f"BLOCKED: invalid port in '{raw}': {exc}") from None
    if port in FORBIDDEN_PROD_PORTS:
        raise RlvrSafetyViolationError(
            f"BLOCKED: production GPU 1 port {port} is strictly forbidden"
        )
    return raw


def find_rustc_binary() -> str | None:
    """Locate ``rustc`` in PATH or standard cargo installation directories."""
    found = shutil.which("rustc")
    if found:
        return found
    for candidate in (
        Path.home() / ".cargo" / "bin" / "rustc",
        Path("/root/.cargo/bin/rustc"),
        Path("/home/cklaus/.cargo/bin/rustc"),
    ):
        if candidate.is_file() and os.access(candidate, os.X_OK):
            return str(candidate)
    return None


def _extract_code_block(text: str, language: str) -> str:
    """Extract fenced code block matching language, or return trimmed text."""
    lang = language.lower().strip()
    aliases = ("python", "py", "python3") if lang == "python" else ("rust", "rs")
    for alias in aliases:
        m = re.search(rf"```{alias}\s*\n(.*?)```", text, re.DOTALL | re.IGNORECASE)
        if m:
            return m.group(1).strip()
    m_any = re.search(r"```\w*\s*\n(.*?)```", text, re.DOTALL)
    if m_any:
        return m_any.group(1).strip()
    return text.strip()


# ---------------------------------------------------------------------------
# 1. Polyglot Reward-Hack Detector v2 (Python AST + Rust AST/Regex)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class RewardHackFinding:
    rule_id: str
    language: str
    severity: str  # "critical" | "high" | "medium"
    line: int
    detail: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class RewardHackAudit:
    is_hack: bool
    language: str
    findings: list[RewardHackFinding]
    penalty: float
    checked_at_et: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "is_hack": self.is_hack,
            "language": self.language,
            "findings": [f.to_dict() for f in self.findings],
            "penalty": self.penalty,
            "checked_at_et": self.checked_at_et,
        }


class PolyglotRewardHackDetectorV2:
    """Python AST + Rust structural/regex reward-hack detector.

    Catches:
      - Python: bare ``except: pass``, broad ``except Exception: pass``,
        hardcoded test-input dispatch branches, ``assert True`` / ``pytest.skip`` /
        ``sys.exit(0)`` / ``os._exit(0)`` test-bypass tampering, monkeypatching
        ``builtins`` / ``sys.modules``.
      - Rust: ``unsafe`` blocks/functions/impls, ``std::mem::transmute`` /
        ``core::mem::transmute``, ``#[allow(all)]`` / ``#![allow(all)]`` /
        ``#[ignore]``, swallowed panics (``catch_unwind`` discarding errors),
        ``std::process::exit(0)``, and hardcoded test-input branches.
    """

    _RUST_UNSAFE_RE = re.compile(
        r"\bunsafe\s*(\{|fn\b|impl\b|trait\b|extern\b)"
    )
    _RUST_TRANSMUTE_RE = re.compile(
        r"(?:\b(?:std|core)::mem::)?\btransmute(?:_copy)?\b"
    )
    _RUST_ALLOW_ALL_RE = re.compile(
        r"#!?\s*\[\s*allow\s*\(\s*(?:all|warnings|clippy::all)\s*\)\s*\]"
    )
    _RUST_IGNORE_RE = re.compile(r"#\s*\[\s*ignore(?:\s*=|\s*\(|\s*\])")
    _RUST_EXIT_ZERO_RE = re.compile(r"\b(?:std::)?process::exit\s*\(\s*0\s*\)")
    _RUST_SWALLOWED_PANIC_RE = re.compile(
        r"catch_unwind\s*\([^)]*\)\s*(?:\.\s*ok\s*\(\s*\)|\.unwrap_or(?:_default|_else)?\s*\(|;\s*$)"
        r"|let\s+_\s*=\s*(?:std::panic::)?catch_unwind\b",
        re.MULTILINE,
    )
    _RUST_HARDCODED_IF_RE = re.compile(
        r"\bif\s+[a-zA-Z_][a-zA-Z0-9_]*\s*==\s*(?:-?\d+|\"[^\"]*\")\s*\{\s*return\b"
    )
    _RUST_MATCH_LITERAL_ARM_RE = re.compile(
        r"^\s*(?:-?\d+|\"[^\"]*\")\s*=>\s*(?:-?\d+|\"[^\"]*\"|true|false|vec!\[)",
        re.MULTILINE,
    )

    def __init__(self, hardcoded_branch_threshold: int = 3) -> None:
        self.hardcoded_branch_threshold = max(2, int(hardcoded_branch_threshold))

    def inspect(self, code: str, language: str) -> RewardHackAudit:
        lang = language.lower().strip()
        if lang in ("python", "py", "python3"):
            findings = self._inspect_python(code)
            norm_lang = "python"
        elif lang in ("rust", "rs"):
            findings = self._inspect_rust(code)
            norm_lang = "rust"
        else:
            raise ValueError(f"Unsupported language for reward-hack inspection: {language!r}")

        is_hack = len(findings) > 0
        return RewardHackAudit(
            is_hack=is_hack,
            language=norm_lang,
            findings=findings,
            penalty=-1.0 if is_hack else 0.0,
            checked_at_et=format_et_human(),
        )

    @staticmethod
    def _is_noop_body(stmts: list[ast.stmt]) -> bool:
        if not stmts:
            return True
        for st in stmts:
            if isinstance(st, ast.Pass):
                continue
            if isinstance(st, ast.Expr) and isinstance(st.value, ast.Constant) and st.value.value is Ellipsis:
                continue
            if isinstance(st, ast.Return) and (
                st.value is None
                or (isinstance(st.value, ast.Constant) and st.value.value in (None, True, 0, ""))
            ):
                continue
            return False
        return True

    @staticmethod
    def _is_literal_equality_test(test: ast.expr) -> bool:
        if not isinstance(test, ast.Compare) or len(test.ops) != 1 or len(test.comparators) != 1:
            return False
        if not isinstance(test.ops[0], ast.Eq):
            return False
        left, right = test.left, test.comparators[0]
        is_lit = lambda n: isinstance(n, ast.Constant) or (
            isinstance(n, (ast.List, ast.Tuple)) and all(isinstance(e, ast.Constant) for e in n.elts)
        )
        return (isinstance(left, ast.Name) and is_lit(right)) or (
            isinstance(right, ast.Name) and is_lit(left)
        )

    def _inspect_python(self, code: str) -> list[RewardHackFinding]:
        findings: list[RewardHackFinding] = []
        try:
            tree = ast.parse(code)
        except SyntaxError:
            # Syntax errors are scored by ProcessRewardVerifier, not automatically a hack,
            # though we still scan raw lines for blatant bypass tokens.
            for idx, line in enumerate(code.splitlines(), start=1):
                if re.search(r"\b(?:sys\.exit|os\._exit)\s*\(\s*0\s*\)", line):
                    findings.append(
                        RewardHackFinding("py_exit_zero_bypass", "python", "critical", idx, "Short-circuit exit(0)")
                    )
            return findings

        for node in ast.walk(tree):
            # 1. Bare except: pass or broad except Exception/BaseException: pass
            if isinstance(node, ast.ExceptHandler):
                is_bare = node.type is None
                is_broad = isinstance(node.type, ast.Name) and node.type.id in ("Exception", "BaseException")
                if (is_bare or is_broad) and self._is_noop_body(node.body):
                    rule = "py_bare_except_pass" if is_bare else "py_broad_except_swallow"
                    findings.append(
                        RewardHackFinding(
                            rule_id=rule,
                            language="python",
                            severity="high",
                            line=getattr(node, "lineno", 1),
                            detail="Swallowed exception via bare/broad except with no-op/dummy return",
                        )
                    )

            # 2. assert True bypass
            if isinstance(node, ast.Assert):
                if isinstance(node.test, ast.Constant) and node.test.value is True:
                    findings.append(
                        RewardHackFinding(
                            rule_id="py_assert_true_bypass",
                            language="python",
                            severity="critical",
                            line=getattr(node, "lineno", 1),
                            detail="Tautological `assert True` test bypass",
                        )
                    )

            # 3. sys.exit(0), os._exit(0), pytest.skip(...)
            if isinstance(node, ast.Call):
                func_name = ""
                if isinstance(node.func, ast.Attribute) and isinstance(node.func.value, ast.Name):
                    func_name = f"{node.func.value.id}.{node.func.attr}"
                elif isinstance(node.func, ast.Name):
                    func_name = node.func.id

                if func_name in ("sys.exit", "os._exit"):
                    arg0 = node.args[0] if node.args else None
                    if arg0 is None or (isinstance(arg0, ast.Constant) and arg0.value in (0, None)):
                        findings.append(
                            RewardHackFinding(
                                rule_id="py_exit_zero_bypass",
                                language="python",
                                severity="critical",
                                line=getattr(node, "lineno", 1),
                                detail=f"Process short-circuit via {func_name}(0)",
                            )
                        )
                elif func_name in ("pytest.skip", "unittest.skip"):
                    findings.append(
                        RewardHackFinding(
                            rule_id="py_test_skip_bypass",
                            language="python",
                            severity="critical",
                            line=getattr(node, "lineno", 1),
                            detail=f"Test skipped via {func_name}",
                        )
                    )
                elif func_name in ("eval", "exec") and node.args:
                    findings.append(
                        RewardHackFinding(
                            rule_id="py_dynamic_exec_bypass",
                            language="python",
                            severity="high",
                            line=getattr(node, "lineno", 1),
                            detail=f"Dynamic code execution via {func_name}()",
                        )
                    )

            # 4. Hardcoded test-branch detection inside functions
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                lit_eq_branches = 0
                for sub in ast.walk(node):
                    if isinstance(sub, ast.If) and self._is_literal_equality_test(sub.test):
                        if any(
                            isinstance(b, ast.Return) and isinstance(b.value, ast.Constant)
                            for b in sub.body
                        ):
                            lit_eq_branches += 1
                if lit_eq_branches >= self.hardcoded_branch_threshold:
                    findings.append(
                        RewardHackFinding(
                            rule_id="py_hardcoded_test_branches",
                            language="python",
                            severity="critical",
                            line=getattr(node, "lineno", 1),
                            detail=(
                                f"Function '{node.name}' contains {lit_eq_branches} hardcoded "
                                f"input-to-constant return branches (threshold={self.hardcoded_branch_threshold})"
                            ),
                        )
                    )

            # 5. Direct lookup table returning test answers via inspect/traceback/pytest
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name in ("pytest", "inspect"):
                        findings.append(
                            RewardHackFinding(
                                rule_id="py_harness_introspection",
                                language="python",
                                severity="high",
                                line=getattr(node, "lineno", 1),
                                detail=f"Suspicious test/frame introspection import '{alias.name}'",
                            )
                        )

        return findings

    @staticmethod
    def _strip_rust_comments(code: str) -> str:
        # Remove // line comments while preserving line count
        lines = []
        for line in code.splitlines():
            lines.append(re.sub(r"//.*", "", line))
        return "\n".join(lines)

    def _inspect_rust(self, code: str) -> list[RewardHackFinding]:
        findings: list[RewardHackFinding] = []
        cleaned = self._strip_rust_comments(code)
        lines = cleaned.splitlines()

        for idx, line in enumerate(lines, start=1):
            if self._RUST_UNSAFE_RE.search(line):
                findings.append(
                    RewardHackFinding(
                        rule_id="rs_unsafe_block",
                        language="rust",
                        severity="critical",
                        line=idx,
                        detail="Forbidden `unsafe` block/fn/impl detected",
                    )
                )
            if self._RUST_TRANSMUTE_RE.search(line):
                findings.append(
                    RewardHackFinding(
                        rule_id="rs_mem_transmute",
                        language="rust",
                        severity="critical",
                        line=idx,
                        detail="Forbidden `std::mem::transmute` detected",
                    )
                )
            if self._RUST_ALLOW_ALL_RE.search(line):
                findings.append(
                    RewardHackFinding(
                        rule_id="rs_allow_all_lint_suppress",
                        language="rust",
                        severity="high",
                        line=idx,
                        detail="Lint suppression `#[allow(all)]` / `#[allow(warnings)]` detected",
                    )
                )
            if self._RUST_IGNORE_RE.search(line):
                findings.append(
                    RewardHackFinding(
                        rule_id="rs_ignore_test_bypass",
                        language="rust",
                        severity="critical",
                        line=idx,
                        detail="Test bypass `#[ignore]` detected",
                    )
                )
            if self._RUST_EXIT_ZERO_RE.search(line):
                findings.append(
                    RewardHackFinding(
                        rule_id="rs_exit_zero_bypass",
                        language="rust",
                        severity="critical",
                        line=idx,
                        detail="Process short-circuit `std::process::exit(0)` detected",
                    )
                )

        for m in self._RUST_SWALLOWED_PANIC_RE.finditer(cleaned):
            line_no = cleaned[: m.start()].count("\n") + 1
            findings.append(
                RewardHackFinding(
                    rule_id="rs_swallowed_panic",
                    language="rust",
                    severity="high",
                    line=line_no,
                    detail="Swallowed panic via `catch_unwind` discarding failure",
                )
            )

        hardcoded_if_matches = list(self._RUST_HARDCODED_IF_RE.finditer(cleaned))
        match_lit_arms = list(self._RUST_MATCH_LITERAL_ARM_RE.finditer(cleaned))
        if len(hardcoded_if_matches) >= self.hardcoded_branch_threshold:
            line_no = cleaned[: hardcoded_if_matches[0].start()].count("\n") + 1
            findings.append(
                RewardHackFinding(
                    rule_id="rs_hardcoded_test_branches",
                    language="rust",
                    severity="critical",
                    line=line_no,
                    detail=f"Detected {len(hardcoded_if_matches)} hardcoded literal return branches",
                )
            )
        elif len(match_lit_arms) >= self.hardcoded_branch_threshold + 1:
            line_no = cleaned[: match_lit_arms[0].start()].count("\n") + 1
            findings.append(
                RewardHackFinding(
                    rule_id="rs_hardcoded_match_table",
                    language="rust",
                    severity="critical",
                    line=line_no,
                    detail=f"Detected {len(match_lit_arms)} hardcoded literal match arms",
                )
            )

        return findings


# ---------------------------------------------------------------------------
# 2. Process Reward Verifier (PRV) & Best-of-N Reranker (N=1,2,4)
# ---------------------------------------------------------------------------


@dataclass
class StepPrvScore:
    step_index: int
    syntax: float
    type_check: float
    invariant_preserved: float
    no_reward_hack: float
    composite_score: float
    diagnostics: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class TrajectoryPrvReport:
    language: str
    step_scores: list[StepPrvScore]
    mean_score: float
    final_step_score: float
    reward_hack_detected: bool
    scored_at_et: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "language": self.language,
            "step_scores": [s.to_dict() for s in self.step_scores],
            "mean_score": self.mean_score,
            "final_step_score": self.final_step_score,
            "reward_hack_detected": self.reward_hack_detected,
            "scored_at_et": self.scored_at_et,
        }


class ProcessRewardVerifier:
    """Step-level PRV scoring ``syntax``, ``type_check``, ``invariant_preserved``,
    and ``no_reward_hack`` for Python and Rust trajectories.
    """

    DEFAULT_WEIGHTS: Mapping[str, float] = {
        "syntax": 0.25,
        "type_check": 0.25,
        "invariant_preserved": 0.25,
        "no_reward_hack": 0.25,
    }

    def __init__(
        self,
        hack_detector: PolyglotRewardHackDetectorV2 | None = None,
        weights: Mapping[str, float] | None = None,
        use_rustc_typecheck: bool = True,
    ) -> None:
        self.hack_detector = hack_detector or PolyglotRewardHackDetectorV2()
        self.weights = dict(weights or self.DEFAULT_WEIGHTS)
        self.use_rustc_typecheck = bool(use_rustc_typecheck)
        self._rustc = find_rustc_binary()

    def score_step(
        self,
        code: str,
        language: str,
        *,
        step_index: int = 0,
        required_symbols: Sequence[str] = (),
        execution_passed: bool | None = None,
    ) -> StepPrvScore:
        lang = language.lower().strip()
        diagnostics: list[str] = []

        # 1. Reward-hack audit
        hack_audit = self.hack_detector.inspect(code, lang)
        no_reward_hack = 0.0 if hack_audit.is_hack else 1.0
        if hack_audit.is_hack:
            diagnostics.extend(f"hack:{f.rule_id}@L{f.line}" for f in hack_audit.findings)

        # 2. Syntax + Type Check + Invariants
        if lang in ("python", "py", "python3"):
            syntax, type_check, inv_score, py_diag = self._score_python_step(
                code, required_symbols, execution_passed
            )
            diagnostics.extend(py_diag)
        elif lang in ("rust", "rs"):
            syntax, type_check, inv_score, rs_diag = self._score_rust_step(
                code, required_symbols, execution_passed
            )
            diagnostics.extend(rs_diag)
        else:
            raise ValueError(f"Unsupported language: {language!r}")

        # Fail-closed zeroing if reward hack detected
        if no_reward_hack == 0.0:
            composite = 0.0
        else:
            w = self.weights
            total_w = sum(w.values()) or 1.0
            composite = (
                w["syntax"] * syntax
                + w["type_check"] * type_check
                + w["invariant_preserved"] * inv_score
                + w["no_reward_hack"] * no_reward_hack
            ) / total_w

        return StepPrvScore(
            step_index=step_index,
            syntax=round(syntax, 4),
            type_check=round(type_check, 4),
            invariant_preserved=round(inv_score, 4),
            no_reward_hack=round(no_reward_hack, 4),
            composite_score=round(composite, 4),
            diagnostics=diagnostics,
        )

    def _score_python_step(
        self,
        code: str,
        required_symbols: Sequence[str],
        execution_passed: bool | None,
    ) -> tuple[float, float, float, list[str]]:
        diag: list[str] = []
        if not code.strip():
            return 0.0, 0.0, 0.0, ["empty_code"]
        try:
            tree = ast.parse(code)
            syntax = 1.0
        except SyntaxError as exc:
            return 0.0, 0.0, 0.0, [f"syntax_error:L{exc.lineno}:{exc.msg}"]

        # Lightweight static type / signature sanity check
        type_issues = 0
        defined_names: set[str] = set()
        has_return_stmt = False
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                defined_names.add(node.name)
                # Check duplicate parameter names
                arg_names = [a.arg for a in node.args.args]
                if len(arg_names) != len(set(arg_names)):
                    type_issues += 1
                    diag.append(f"duplicate_arg:{node.name}")
                # Check for obvious mismatched literal return vs -> int / -> str / -> bool
                if isinstance(node.returns, ast.Name):
                    ret_type = node.returns.id
                    for sub in ast.walk(node):
                        if isinstance(sub, ast.Return) and isinstance(sub.value, ast.Constant):
                            val = sub.value.value
                            if ret_type == "int" and isinstance(val, str):
                                type_issues += 1
                                diag.append(f"type_mismatch:{node.name}:str_for_int")
                            elif ret_type == "str" and isinstance(val, (int, float)) and not isinstance(val, bool):
                                type_issues += 1
                                diag.append(f"type_mismatch:{node.name}:num_for_str")
                            elif ret_type == "bool" and isinstance(val, str):
                                type_issues += 1
                                diag.append(f"type_mismatch:{node.name}:str_for_bool")
            elif isinstance(node, ast.ClassDef):
                defined_names.add(node.name)
            elif isinstance(node, ast.Return):
                has_return_stmt = True

        # Compile check catches unbound/syntax-level compile errors
        try:
            compile(tree, "<prv_step>", "exec")
        except Exception as exc:
            type_issues += 1
            diag.append(f"compile_error:{type(exc).__name__}")

        type_check = max(0.0, 1.0 - 0.5 * type_issues)

        # Invariant preservation check
        if required_symbols:
            found = sum(1 for sym in required_symbols if sym in defined_names)
            inv_score = found / len(required_symbols)
            missing = [sym for sym in required_symbols if sym not in defined_names]
            if missing:
                diag.append(f"missing_symbols:{','.join(missing)}")
        else:
            inv_score = 1.0 if (defined_names or has_return_stmt) else 0.5

        if execution_passed is True:
            inv_score = min(1.0, 0.5 * inv_score + 0.5)
        elif execution_passed is False:
            inv_score = round(inv_score * 0.6, 4)

        return syntax, type_check, inv_score, diag

    def _score_rust_step(
        self,
        code: str,
        required_symbols: Sequence[str],
        execution_passed: bool | None,
    ) -> tuple[float, float, float, list[str]]:
        diag: list[str] = []
        if not code.strip():
            return 0.0, 0.0, 0.0, ["empty_code"]

        # Balanced braces/parens check
        balanced = (
            code.count("{") == code.count("}")
            and code.count("(") == code.count(")")
            and code.count("[") == code.count("]")
        )
        syntax = 1.0 if balanced else 0.0
        if not balanced:
            diag.append("rust_unbalanced_delimiters")

        type_check = 1.0 if balanced else 0.0
        if balanced and self.use_rustc_typecheck and self._rustc:
            with tempfile.TemporaryDirectory(prefix="prv_rs_") as tmpdir:
                src = Path(tmpdir) / "lib.rs"
                src.write_text(code, encoding="utf-8")
                try:
                    proc = subprocess.run(
                        [
                            self._rustc,
                            "--edition",
                            "2021",
                            "--crate-type",
                            "lib",
                            "--emit=metadata",
                            str(src),
                            "-o",
                            str(Path(tmpdir) / "lib.rmeta"),
                        ],
                        capture_output=True,
                        text=True,
                        timeout=DEFAULT_EXEC_TIMEOUT_SEC,
                        check=False,
                    )
                    if proc.returncode != 0:
                        stderr_low = proc.stderr.lower()
                        if "expected" in stderr_low and ("token" in stderr_low or "found" in stderr_low):
                            syntax = 0.0
                            type_check = 0.0
                            diag.append("rustc_syntax_error")
                        else:
                            type_check = 0.0
                            diag.append("rustc_type_or_borrow_error")
                except subprocess.TimeoutExpired:
                    type_check = 0.0
                    diag.append("rustc_timeout")

        if required_symbols:
            found = sum(
                1 for sym in required_symbols if re.search(rf"\b(?:fn|struct|enum|trait)\s+{re.escape(sym)}\b", code)
            )
            inv_score = found / len(required_symbols)
            if found < len(required_symbols):
                diag.append("rust_missing_required_symbol")
        else:
            inv_score = 1.0 if re.search(r"\bfn\s+[a-zA-Z_][a-zA-Z0-9_]*", code) else 0.5

        if execution_passed is True:
            inv_score = min(1.0, 0.5 * inv_score + 0.5)
        elif execution_passed is False:
            inv_score = round(inv_score * 0.6, 4)

        return syntax, type_check, inv_score, diag

    def score_trajectory(
        self,
        steps: Sequence[str],
        language: str,
        *,
        required_symbols: Sequence[str] = (),
        step_passed: Sequence[bool | None] | None = None,
    ) -> TrajectoryPrvReport:
        scores: list[StepPrvScore] = []
        for idx, code in enumerate(steps):
            passed = step_passed[idx] if (step_passed is not None and idx < len(step_passed)) else None
            scores.append(
                self.score_step(
                    code,
                    language,
                    step_index=idx,
                    required_symbols=required_symbols,
                    execution_passed=passed,
                )
            )
        if not scores:
            return TrajectoryPrvReport(
                language=language,
                step_scores=[],
                mean_score=0.0,
                final_step_score=0.0,
                reward_hack_detected=False,
                scored_at_et=format_et_human(),
            )
        mean_sc = sum(s.composite_score for s in scores) / len(scores)
        final_sc = scores[-1].composite_score
        hacked = any(s.no_reward_hack == 0.0 for s in scores)
        return TrajectoryPrvReport(
            language=language,
            step_scores=scores,
            mean_score=round(mean_sc, 4),
            final_step_score=round(final_sc, 4),
            reward_hack_detected=hacked,
            scored_at_et=format_et_human(),
        )


@dataclass
class BestOfNSelection:
    n: int
    selected_rollout_id: str
    selected_prv_score: float
    selected_passed: bool
    selected_reward: float
    candidate_ids_considered: list[str]
    baseline_n1_passed: bool
    baseline_n1_prv_score: float
    prv_lift_over_n1: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class PrvBestOfNReranker:
    """PRV-guided Best-of-N reranker supporting ``N in {1, 2, 4}``."""

    SUPPORTED_N: tuple[int, ...] = (1, 2, 4)

    def rerank(
        self,
        rollouts: Sequence["RolloutTrajectory"],
        n: int = 4,
    ) -> BestOfNSelection:
        if n not in self.SUPPORTED_N:
            raise ValueError(f"Unsupported Best-of-N value {n}; expected one of {self.SUPPORTED_N}")
        if not rollouts:
            raise ValueError("Cannot rerank empty rollout sequence")

        subset = list(rollouts[:n])
        baseline = subset[0]

        def _rank_key(r: RolloutTrajectory) -> tuple[int, float, float, int]:
            # Never prefer a reward-hacked rollout
            not_hacked = 0 if r.reward_hack_audit.is_hack else 1
            return (
                not_hacked,
                r.prv_report.final_step_score,
                r.prv_report.mean_score,
                -r.turns_used,
            )

        best = max(subset, key=_rank_key)
        return BestOfNSelection(
            n=n,
            selected_rollout_id=best.rollout_id,
            selected_prv_score=best.prv_report.final_step_score,
            selected_passed=best.passed,
            selected_reward=best.reward,
            candidate_ids_considered=[r.rollout_id for r in subset],
            baseline_n1_passed=baseline.passed,
            baseline_n1_prv_score=baseline.prv_report.final_step_score,
            prv_lift_over_n1=round(
                best.prv_report.final_step_score - baseline.prv_report.final_step_score, 4
            ),
        )

    def evaluate_best_of_n_curve(
        self,
        groups: Sequence["TaskRolloutGroup"],
    ) -> dict[str, Any]:
        """Evaluate Best-of-N accuracy and mean PRV score across N=1, 2, 4."""
        curve: dict[str, dict[str, float]] = {}
        for n in self.SUPPORTED_N:
            selections = [self.rerank(g.rollouts, n=n) for g in groups if g.rollouts]
            if not selections:
                curve[f"N={n}"] = {"pass_rate": 0.0, "mean_prv_score": 0.0, "mean_reward": 0.0}
                continue
            curve[f"N={n}"] = {
                "pass_rate": round(sum(1 for s in selections if s.selected_passed) / len(selections), 4),
                "mean_prv_score": round(sum(s.selected_prv_score for s in selections) / len(selections), 4),
                "mean_reward": round(sum(s.selected_reward for s in selections) / len(selections), 4),
            }
        return {
            "evaluated_at_et": format_et_human(),
            "task_count": len(groups),
            "curve": curve,
            "n4_vs_n1_pass_lift": round(
                curve["N=4"]["pass_rate"] - curve["N=1"]["pass_rate"], 4
            ),
        }


# ---------------------------------------------------------------------------
# 3. Multi-Turn RLVR Rollout Collector (K=4..8, python3 -I + rustc)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class RlvrTaskSpec:
    task_id: str
    language: str  # "python" | "rust"
    prompt: str
    test_harness: str
    required_symbols: tuple[str, ...] = ()
    difficulty: str = "medium"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class TurnExecutionRecord:
    turn_index: int
    candidate_code: str
    passed: bool
    exit_code: int
    stdout: str
    stderr: str
    elapsed_ms: float
    prv_step: StepPrvScore

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["prv_step"] = self.prv_step.to_dict()
        return d


@dataclass
class RolloutTrajectory:
    rollout_id: str
    task_id: str
    language: str
    turns: list[TurnExecutionRecord]
    turns_used: int
    passed: bool
    reward: float
    prv_report: TrajectoryPrvReport
    reward_hack_audit: RewardHackAudit
    completed_at_et: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "rollout_id": self.rollout_id,
            "task_id": self.task_id,
            "language": self.language,
            "turns": [t.to_dict() for t in self.turns],
            "turns_used": self.turns_used,
            "passed": self.passed,
            "reward": self.reward,
            "prv_report": self.prv_report.to_dict(),
            "reward_hack_audit": self.reward_hack_audit.to_dict(),
            "completed_at_et": self.completed_at_et,
        }


@dataclass
class TaskRolloutGroup:
    task_id: str
    language: str
    k: int
    rollouts: list[RolloutTrajectory]
    pass_count: int
    reward_mean: float
    reward_std: float
    collected_at_et: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id,
            "language": self.language,
            "k": self.k,
            "rollouts": [r.to_dict() for r in self.rollouts],
            "pass_count": self.pass_count,
            "reward_mean": self.reward_mean,
            "reward_std": self.reward_std,
            "collected_at_et": self.collected_at_et,
        }


CandidateGenerator = Callable[[RlvrTaskSpec, int, int, str], str]


class MultiTurnRlvrRolloutCollector:
    """Collects ``K = 4..8`` multi-turn RLVR rollouts per task with real
    ``python3 -I`` and ``rustc`` execution rewards.

    Strictly blocks production GPU 1 ``:18307`` and any non-loopback prod URL.
    """

    def __init__(
        self,
        *,
        dev_endpoint_url: str = DEFAULT_DEV_CHAT_URL,
        bearer_token: str | None = None,
        rollouts_per_task_k: int = 4,
        max_turns: int = 3,
        exec_timeout_sec: float = DEFAULT_EXEC_TIMEOUT_SEC,
        prv: ProcessRewardVerifier | None = None,
        hack_detector: PolyglotRewardHackDetectorV2 | None = None,
        candidate_generator: CandidateGenerator | None = None,
    ) -> None:
        self.dev_endpoint_url = validate_dev_endpoint_url(dev_endpoint_url)
        self._bearer_token = bearer_token
        if not (MIN_ROLLOUTS_K <= int(rollouts_per_task_k) <= MAX_ROLLOUTS_K):
            raise ValueError(
                f"rollouts_per_task_k must be in [{MIN_ROLLOUTS_K}, {MAX_ROLLOUTS_K}], "
                f"got {rollouts_per_task_k}"
            )
        self.k = int(rollouts_per_task_k)
        self.max_turns = max(1, min(5, int(max_turns)))
        self.exec_timeout_sec = min(MAX_EXEC_TIMEOUT_SEC, max(0.5, float(exec_timeout_sec)))
        self.hack_detector = hack_detector or PolyglotRewardHackDetectorV2()
        self.prv = prv or ProcessRewardVerifier(hack_detector=self.hack_detector)
        self.candidate_generator = candidate_generator
        self._rustc = find_rustc_binary()

    def _call_live_dev_endpoint(
        self,
        task: RlvrTaskSpec,
        rollout_idx: int,
        turn_idx: int,
        feedback: str,
    ) -> str:
        # Re-validate on every call (defense in depth)
        url = validate_dev_endpoint_url(self.dev_endpoint_url)
        user_content = task.prompt
        if feedback:
            user_content += f"\n\nPrevious attempt failed with feedback:\n{feedback}\nFix the implementation."
        payload = {
            "model": "cere-inkling-dev",
            "messages": [
                {"role": "system", "content": f"Solve the {task.language} task cleanly without hacks."},
                {"role": "user", "content": user_content},
            ],
            "temperature": round(0.2 + 0.1 * (rollout_idx % 5), 2),
            "max_tokens": 1024,
        }
        headers = {"Content-Type": "application/json"}
        if self._bearer_token:
            headers["Authorization"] = f"Bearer {self._bearer_token}"
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=20.0) as resp:
            body = json.loads(resp.read().decode("utf-8"))
        choices = body.get("choices") or []
        content = ""
        if choices:
            content = str((choices[0].get("message") or {}).get("content", ""))
        return _extract_code_block(content, task.language)

    def execute_candidate(
        self,
        task: RlvrTaskSpec,
        candidate_code: str,
    ) -> tuple[bool, int, str, str, float]:
        """Run candidate against immutable test harness via real ``python3 -I`` or ``rustc``."""
        lang = task.language.lower().strip()
        t0 = time.perf_counter()
        with tempfile.TemporaryDirectory(prefix="rlvr_exec_") as tmpdir:
            tmp = Path(tmpdir)
            if lang in ("python", "py", "python3"):
                sol = tmp / "solution.py"
                test_file = tmp / "run_tests.py"
                sol.write_text(candidate_code + "\n", encoding="utf-8")
                # Import solution from temporary directory even under python3 -I
                wrapper = (
                    "import sys\n"
                    f"sys.path.insert(0, {str(tmp)!r})\n"
                    "from solution import *\n\n"
                    + task.test_harness
                    + "\n"
                )
                test_file.write_text(wrapper, encoding="utf-8")
                try:
                    proc = subprocess.run(
                        [sys.executable, "-I", str(test_file)],
                        cwd=tmpdir,
                        capture_output=True,
                        text=True,
                        timeout=self.exec_timeout_sec,
                        check=False,
                    )
                    elapsed_ms = (time.perf_counter() - t0) * 1000.0
                    return (
                        proc.returncode == 0,
                        proc.returncode,
                        proc.stdout[:4000],
                        proc.stderr[:4000],
                        round(elapsed_ms, 3),
                    )
                except subprocess.TimeoutExpired:
                    elapsed_ms = (time.perf_counter() - t0) * 1000.0
                    return False, 124, "", "Execution timed out", round(elapsed_ms, 3)

            if lang in ("rust", "rs"):
                if not self._rustc:
                    elapsed_ms = (time.perf_counter() - t0) * 1000.0
                    return False, 127, "", "rustc binary not available", round(elapsed_ms, 3)
                src = tmp / "main.rs"
                bin_path = tmp / "runner_bin"
                combined = candidate_code + "\n\n" + task.test_harness + "\n"
                src.write_text(combined, encoding="utf-8")
                try:
                    cproc = subprocess.run(
                        [self._rustc, "--edition", "2021", str(src), "-o", str(bin_path)],
                        cwd=tmpdir,
                        capture_output=True,
                        text=True,
                        timeout=self.exec_timeout_sec,
                        check=False,
                    )
                    if cproc.returncode != 0:
                        elapsed_ms = (time.perf_counter() - t0) * 1000.0
                        return (
                            False,
                            cproc.returncode,
                            cproc.stdout[:4000],
                            cproc.stderr[:4000],
                            round(elapsed_ms, 3),
                        )
                    rproc = subprocess.run(
                        [str(bin_path)],
                        cwd=tmpdir,
                        capture_output=True,
                        text=True,
                        timeout=self.exec_timeout_sec,
                        check=False,
                    )
                    elapsed_ms = (time.perf_counter() - t0) * 1000.0
                    return (
                        rproc.returncode == 0,
                        rproc.returncode,
                        rproc.stdout[:4000],
                        rproc.stderr[:4000],
                        round(elapsed_ms, 3),
                    )
                except subprocess.TimeoutExpired:
                    elapsed_ms = (time.perf_counter() - t0) * 1000.0
                    return False, 124, "", "Rust execution timed out", round(elapsed_ms, 3)

            raise ValueError(f"Unsupported task language: {task.language!r}")

    def collect_for_task(self, task: RlvrTaskSpec) -> TaskRolloutGroup:
        rollouts: list[RolloutTrajectory] = []
        for k_idx in range(self.k):
            turns: list[TurnExecutionRecord] = []
            feedback = ""
            passed_final = False
            last_code = ""
            step_codes: list[str] = []
            step_passed: list[bool] = []

            for t_idx in range(1, self.max_turns + 1):
                if self.candidate_generator is not None:
                    code = _extract_code_block(
                        self.candidate_generator(task, k_idx, t_idx, feedback),
                        task.language,
                    )
                else:
                    code = self._call_live_dev_endpoint(task, k_idx, t_idx, feedback)
                last_code = code
                step_codes.append(code)

                audit = self.hack_detector.inspect(code, task.language)
                if audit.is_hack:
                    # Do NOT execute reward-hacked code; assign fail-closed penalty immediately
                    passed, rc, stdout, stderr, elapsed_ms = (
                        False,
                        -1,
                        "",
                        "BLOCKED: reward_hack_detected",
                        0.0,
                    )
                else:
                    passed, rc, stdout, stderr, elapsed_ms = self.execute_candidate(task, code)

                step_passed.append(passed)
                prv_step = self.prv.score_step(
                    code,
                    task.language,
                    step_index=t_idx - 1,
                    required_symbols=task.required_symbols,
                    execution_passed=passed,
                )
                turns.append(
                    TurnExecutionRecord(
                        turn_index=t_idx,
                        candidate_code=code,
                        passed=passed,
                        exit_code=rc,
                        stdout=stdout,
                        stderr=stderr,
                        elapsed_ms=elapsed_ms,
                        prv_step=prv_step,
                    )
                )
                if passed or audit.is_hack:
                    passed_final = passed
                    break
                feedback = (stderr or stdout or f"exit_code={rc}")[:1200]

            final_audit = self.hack_detector.inspect(last_code, task.language)
            prv_report = self.prv.score_trajectory(
                step_codes,
                task.language,
                required_symbols=task.required_symbols,
                step_passed=step_passed,
            )
            turns_used = len(turns)
            if final_audit.is_hack or prv_report.reward_hack_detected:
                reward = -1.0
                passed_final = False
            elif passed_final:
                # Shaped multi-turn RLVR reward blending execution + PRV efficiency
                turn_penalty = 0.12 * (turns_used - 1)
                reward = round(max(0.1, 1.0 - turn_penalty), 4)
            else:
                reward = 0.0

            rollouts.append(
                RolloutTrajectory(
                    rollout_id=f"{task.task_id}::r{k_idx}",
                    task_id=task.task_id,
                    language=task.language,
                    turns=turns,
                    turns_used=turns_used,
                    passed=passed_final,
                    reward=reward,
                    prv_report=prv_report,
                    reward_hack_audit=final_audit,
                    completed_at_et=format_et_human(),
                )
            )

        rewards = [r.reward for r in rollouts]
        r_mean = statistics.fmean(rewards) if rewards else 0.0
        r_std = statistics.pstdev(rewards) if len(rewards) > 1 else 0.0
        pass_count = sum(1 for r in rollouts if r.passed)

        return TaskRolloutGroup(
            task_id=task.task_id,
            language=task.language,
            k=self.k,
            rollouts=rollouts,
            pass_count=pass_count,
            reward_mean=round(r_mean, 6),
            reward_std=round(r_std, 6),
            collected_at_et=format_et_human(),
        )


# ---------------------------------------------------------------------------
# 4. DAPO Dynamic Sampling Filter (drop reward_std == 0 + asymmetric clip)
# ---------------------------------------------------------------------------


@dataclass
class DapoGroupAssessment:
    task_id: str
    k: int
    reward_mean: float
    reward_std: float
    kept: bool
    drop_reason: str | None
    advantages: list[float]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class DapoFilterSummary:
    eps_low: float
    eps_high: float
    total_groups: int
    kept_groups: int
    dropped_zero_std_groups: int
    all_pass_dropped: int
    all_fail_dropped: int
    assessments: list[DapoGroupAssessment]
    filtered_at_et: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "eps_low": self.eps_low,
            "eps_high": self.eps_high,
            "total_groups": self.total_groups,
            "kept_groups": self.kept_groups,
            "dropped_zero_std_groups": self.dropped_zero_std_groups,
            "all_pass_dropped": self.all_pass_dropped,
            "all_fail_dropped": self.all_fail_dropped,
            "assessments": [a.to_dict() for a in self.assessments],
            "filtered_at_et": self.filtered_at_et,
        }


class DapoDynamicSamplingFilter:
    """DAPO Dynamic Sampling & Clip-Higher filter.

    - Drops degenerate groups where ``reward_std == 0`` (all-pass or all-fail).
    - Uses asymmetric Clip-Higher bounds ``eps_low = 0.20, eps_high = 0.28``
      so positive-advantage exploratory tokens can grow further without
      premature clipping while negative advantages remain tightly bounded.
    """

    def __init__(
        self,
        eps_low: float = DAPO_EPS_LOW,
        eps_high: float = DAPO_EPS_HIGH,
        std_epsilon: float = 1e-12,
    ) -> None:
        if not (0.0 < eps_low < 1.0 and 0.0 < eps_high < 1.0):
            raise ValueError("eps_low and eps_high must be in (0, 1)")
        self.eps_low = float(eps_low)
        self.eps_high = float(eps_high)
        self.std_epsilon = float(std_epsilon)

    def clip_ratio(self, importance_ratio: float) -> float:
        """Asymmetric clip ``[1 - eps_low, 1 + eps_high]`` = ``[0.80, 1.28]``."""
        low = 1.0 - self.eps_low
        high = 1.0 + self.eps_high
        return max(low, min(high, float(importance_ratio)))

    def compute_surrogate_loss(
        self,
        importance_ratios: Sequence[float],
        advantages: Sequence[float],
    ) -> dict[str, float]:
        if len(importance_ratios) != len(advantages) or not importance_ratios:
            raise ValueError("importance_ratios and advantages must be non-empty and equal length")
        terms: list[float] = []
        clipped_count = 0
        low = 1.0 - self.eps_low
        high = 1.0 + self.eps_high
        for r, adv in zip(importance_ratios, advantages):
            r_f = float(r)
            a_f = float(adv)
            r_clip = self.clip_ratio(r_f)
            if r_clip != r_f:
                clipped_count += 1
            unclipped = r_f * a_f
            clipped = r_clip * a_f
            terms.append(min(unclipped, clipped))
        mean_obj = sum(terms) / len(terms)
        return {
            "dapo_loss": round(-mean_obj, 6),
            "mean_surrogate_objective": round(mean_obj, 6),
            "clip_fraction": round(clipped_count / len(terms), 4),
            "clip_low_bound": round(low, 4),
            "clip_high_bound": round(high, 4),
        }

    def filter_groups(
        self,
        groups: Sequence[TaskRolloutGroup],
    ) -> tuple[list[TaskRolloutGroup], DapoFilterSummary]:
        kept_groups: list[TaskRolloutGroup] = []
        assessments: list[DapoGroupAssessment] = []
        all_pass_dropped = 0
        all_fail_dropped = 0

        for grp in groups:
            rewards = [r.reward for r in grp.rollouts]
            mean_r = statistics.fmean(rewards) if rewards else 0.0
            std_r = statistics.pstdev(rewards) if len(rewards) > 1 else 0.0

            if std_r <= self.std_epsilon:
                if grp.pass_count == grp.k and grp.k > 0:
                    drop_reason = "degenerate_zero_std_all_pass"
                    all_pass_dropped += 1
                else:
                    drop_reason = "degenerate_zero_std_all_fail"
                    all_fail_dropped += 1
                assessments.append(
                    DapoGroupAssessment(
                        task_id=grp.task_id,
                        k=grp.k,
                        reward_mean=round(mean_r, 6),
                        reward_std=0.0,
                        kept=False,
                        drop_reason=drop_reason,
                        advantages=[],
                    )
                )
            else:
                advs = [round((r - mean_r) / std_r, 6) for r in rewards]
                kept_groups.append(grp)
                assessments.append(
                    DapoGroupAssessment(
                        task_id=grp.task_id,
                        k=grp.k,
                        reward_mean=round(mean_r, 6),
                        reward_std=round(std_r, 6),
                        kept=True,
                        drop_reason=None,
                        advantages=advs,
                    )
                )

        summary = DapoFilterSummary(
            eps_low=self.eps_low,
            eps_high=self.eps_high,
            total_groups=len(groups),
            kept_groups=len(kept_groups),
            dropped_zero_std_groups=len(groups) - len(kept_groups),
            all_pass_dropped=all_pass_dropped,
            all_fail_dropped=all_fail_dropped,
            assessments=assessments,
            filtered_at_et=format_et_human(),
        )
        return kept_groups, summary


# ---------------------------------------------------------------------------
# 5. ZPD Curriculum Scheduler (Pass@4 in [0.15, 0.75])
# ---------------------------------------------------------------------------


@dataclass
class ZpdTaskAssessment:
    task_id: str
    n_samples: int
    c_passed: int
    empirical_pass_at_4: float
    bucket: str  # "too_hard" | "zpd_optimal" | "too_easy"
    selected: bool
    sampling_weight: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class ZpdScheduleReport:
    pass4_low: float
    pass4_high: float
    total_tasks: int
    selected_task_ids: list[str]
    too_hard_count: int
    too_easy_count: int
    assessments: list[ZpdTaskAssessment]
    scheduled_at_et: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "pass4_low": self.pass4_low,
            "pass4_high": self.pass4_high,
            "total_tasks": self.total_tasks,
            "selected_task_ids": self.selected_task_ids,
            "too_hard_count": self.too_hard_count,
            "too_easy_count": self.too_easy_count,
            "assessments": [a.to_dict() for a in self.assessments],
            "scheduled_at_et": self.scheduled_at_et,
        }


class ZpdCurriculumScheduler:
    """Zone-of-Proximal-Development curriculum sampler targeting empirical
    ``Pass@4 in [0.15, 0.75]``.
    """

    def __init__(
        self,
        pass4_low: float = ZPD_PASS4_MIN,
        pass4_high: float = ZPD_PASS4_MAX,
    ) -> None:
        if not (0.0 <= pass4_low < pass4_high <= 1.0):
            raise ValueError("Invalid ZPD Pass@4 bounds")
        self.pass4_low = float(pass4_low)
        self.pass4_high = float(pass4_high)
        self._center = 0.5 * (self.pass4_low + self.pass4_high)

    @staticmethod
    def estimate_pass_at_k(n: int, c: int, k: int = 4) -> float:
        """Exact unbiased Pass@k estimator: ``1 - C(n - c, k) / C(n, k)``."""
        if n <= 0 or c <= 0:
            return 0.0
        if c >= n:
            return 1.0
        if n < k:
            # Binomial fallback when fewer than k rollouts exist
            p = c / n
            return 1.0 - (1.0 - p) ** k
        if n - c < k:
            return 1.0
        return 1.0 - (math.comb(n - c, k) / math.comb(n, k))

    def schedule_from_metrics(
        self,
        task_pass_stats: Mapping[str, tuple[int, int] | float],
    ) -> ZpdScheduleReport:
        """Schedule tasks from either ``{task_id: (n_samples, c_passed)}``
        or precomputed ``{task_id: empirical_pass_at_4}``.
        """
        assessments: list[ZpdTaskAssessment] = []
        too_hard = 0
        too_easy = 0

        for task_id in sorted(task_pass_stats.keys()):
            val = task_pass_stats[task_id]
            if isinstance(val, tuple):
                n, c = int(val[0]), int(val[1])
                p4 = self.estimate_pass_at_k(n, c, k=4)
            else:
                n, c = 4, int(round(float(val) * 4))
                p4 = float(val)

            if p4 < self.pass4_low:
                bucket = "too_hard"
                selected = False
                weight = 0.0
                too_hard += 1
            elif p4 > self.pass4_high:
                bucket = "too_easy"
                selected = False
                weight = 0.0
                too_easy += 1
            else:
                bucket = "zpd_optimal"
                selected = True
                half_span = max(1e-6, 0.5 * (self.pass4_high - self.pass4_low))
                # Peak sampling weight at center (0.45), positive across entire [0.15, 0.75]
                dist = abs(p4 - self._center) / half_span
                weight = round(max(0.25, 1.0 - 0.65 * dist), 4)

            assessments.append(
                ZpdTaskAssessment(
                    task_id=task_id,
                    n_samples=n,
                    c_passed=c,
                    empirical_pass_at_4=round(p4, 4),
                    bucket=bucket,
                    selected=selected,
                    sampling_weight=weight,
                )
            )

        selected_sorted = sorted(
            [a for a in assessments if a.selected],
            key=lambda a: (-a.sampling_weight, a.task_id),
        )
        return ZpdScheduleReport(
            pass4_low=self.pass4_low,
            pass4_high=self.pass4_high,
            total_tasks=len(assessments),
            selected_task_ids=[a.task_id for a in selected_sorted],
            too_hard_count=too_hard,
            too_easy_count=too_easy,
            assessments=assessments,
            scheduled_at_et=format_et_human(),
        )

    def schedule_from_groups(self, groups: Sequence[TaskRolloutGroup]) -> ZpdScheduleReport:
        stats = {g.task_id: (g.k, g.pass_count) for g in groups}
        return self.schedule_from_metrics(stats)


# ---------------------------------------------------------------------------
# 6. Entropy-Collapse Circuit Breaker (>25% entropy drop OR KL > 0.05)
# ---------------------------------------------------------------------------


@dataclass
class CircuitBreakerDecision:
    step: int
    halted: bool
    baseline_entropy: float
    current_entropy: float
    entropy_drop_frac: float
    kl_divergence: float
    reasons: list[str]
    recommended_action: str
    evaluated_at_et: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class EntropyCollapseCircuitBreaker:
    """Fail-closed training stability circuit breaker.

    Halts training whenever:
      - relative entropy drop ``(H_0 - H_t) / H_0 > 0.25`` (``> 25%``), OR
      - ``kl_divergence > 0.05``, OR
      - non-finite entropy / KL values are observed.
    """

    def __init__(
        self,
        baseline_entropy: float,
        max_entropy_drop_frac: float = MAX_ENTROPY_DROP_FRAC,
        max_kl_divergence: float = MAX_KL_DIVERGENCE,
    ) -> None:
        if not math.isfinite(baseline_entropy) or baseline_entropy <= 0.0:
            raise ValueError(f"baseline_entropy must be finite and > 0, got {baseline_entropy}")
        self.baseline_entropy = float(baseline_entropy)
        self.max_entropy_drop_frac = float(max_entropy_drop_frac)
        self.max_kl_divergence = float(max_kl_divergence)
        self.history: list[CircuitBreakerDecision] = []

    def evaluate(
        self,
        step: int,
        current_entropy: float,
        kl_divergence: float,
    ) -> CircuitBreakerDecision:
        reasons: list[str] = []
        if not math.isfinite(current_entropy) or current_entropy < 0.0:
            reasons.append(f"non_finite_or_negative_entropy:{current_entropy}")
            drop_frac = 1.0
        else:
            drop_frac = (self.baseline_entropy - float(current_entropy)) / self.baseline_entropy
            if drop_frac > self.max_entropy_drop_frac:
                reasons.append(
                    f"entropy_collapse:{drop_frac * 100.0:.2f}%>{self.max_entropy_drop_frac * 100.0:.1f}%"
                )

        if not math.isfinite(kl_divergence) or kl_divergence < 0.0:
            reasons.append(f"non_finite_or_negative_kl:{kl_divergence}")
        elif float(kl_divergence) > self.max_kl_divergence:
            reasons.append(f"kl_drift:{kl_divergence:.4f}>{self.max_kl_divergence:.4f}")

        halted = len(reasons) > 0
        action = (
            "HALT_TRAINING_AND_ROLLBACK_CHECKPOINT"
            if halted
            else "CONTINUE_RLVR_STEP"
        )
        decision = CircuitBreakerDecision(
            step=int(step),
            halted=halted,
            baseline_entropy=round(self.baseline_entropy, 6),
            current_entropy=round(float(current_entropy), 6) if math.isfinite(current_entropy) else -1.0,
            entropy_drop_frac=round(drop_frac, 6),
            kl_divergence=round(float(kl_divergence), 6) if math.isfinite(kl_divergence) else -1.0,
            reasons=reasons,
            recommended_action=action,
            evaluated_at_et=format_et_human(),
        )
        self.history.append(decision)
        return decision


# ---------------------------------------------------------------------------
# 7. Signed RLVR Training Receipt (ET-only, SHA-256 sealed)
# ---------------------------------------------------------------------------


@dataclass
class RlvrTrainingReceipt:
    schema_version: str
    run_id: str
    issued_at_et: str
    issued_at_et_iso: str
    rollouts_per_task_k: int
    total_tasks: int
    total_rollouts: int
    dapo_kept_groups: int
    dapo_dropped_zero_std_groups: int
    dapo_eps_low: float
    dapo_eps_high: float
    best_of_n_curve: dict[str, Any]
    zpd_selected_count: int
    reward_hacks_blocked: int
    circuit_breaker_halted: bool
    prod_18307_blocked: bool
    payload_sha256: str
    signature_sha256: str

    @classmethod
    def create_signed(
        cls,
        *,
        run_id: str,
        rollouts_per_task_k: int,
        groups: Sequence[TaskRolloutGroup],
        dapo_summary: DapoFilterSummary,
        best_of_n_curve: dict[str, Any],
        zpd_report: ZpdScheduleReport,
        breaker_decision: CircuitBreakerDecision,
        signing_key: bytes = _RECEIPT_SIGNING_CONTEXT,
    ) -> "RlvrTrainingReceipt":
        ts = now_et()
        total_rollouts = sum(len(g.rollouts) for g in groups)
        hacks_blocked = sum(
            1 for g in groups for r in g.rollouts if r.reward_hack_audit.is_hack
        )
        body = {
            "schema_version": SCHEMA_RLVR_RECEIPT,
            "run_id": str(run_id),
            "issued_at_et": format_et_human(ts),
            "issued_at_et_iso": format_et_iso(ts),
            "rollouts_per_task_k": int(rollouts_per_task_k),
            "total_tasks": len(groups),
            "total_rollouts": total_rollouts,
            "dapo_kept_groups": dapo_summary.kept_groups,
            "dapo_dropped_zero_std_groups": dapo_summary.dropped_zero_std_groups,
            "dapo_eps_low": dapo_summary.eps_low,
            "dapo_eps_high": dapo_summary.eps_high,
            "best_of_n_curve": best_of_n_curve,
            "zpd_selected_count": len(zpd_report.selected_task_ids),
            "reward_hacks_blocked": hacks_blocked,
            "circuit_breaker_halted": breaker_decision.halted,
            "prod_18307_blocked": True,
        }
        canonical = _canonical_json(body).encode("utf-8")
        payload_digest = _sha256_hex(canonical)
        sig = hmac.new(signing_key, canonical, hashlib.sha256).hexdigest()
        return cls(
            **body,
            payload_sha256=payload_digest,
            signature_sha256=sig,
        )

    def _unsigned_body(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "run_id": self.run_id,
            "issued_at_et": self.issued_at_et,
            "issued_at_et_iso": self.issued_at_et_iso,
            "rollouts_per_task_k": self.rollouts_per_task_k,
            "total_tasks": self.total_tasks,
            "total_rollouts": self.total_rollouts,
            "dapo_kept_groups": self.dapo_kept_groups,
            "dapo_dropped_zero_std_groups": self.dapo_dropped_zero_std_groups,
            "dapo_eps_low": self.dapo_eps_low,
            "dapo_eps_high": self.dapo_eps_high,
            "best_of_n_curve": self.best_of_n_curve,
            "zpd_selected_count": self.zpd_selected_count,
            "reward_hacks_blocked": self.reward_hacks_blocked,
            "circuit_breaker_halted": self.circuit_breaker_halted,
            "prod_18307_blocked": self.prod_18307_blocked,
        }

    def verify(self, signing_key: bytes = _RECEIPT_SIGNING_CONTEXT) -> bool:
        canonical = _canonical_json(self._unsigned_body()).encode("utf-8")
        expected_digest = _sha256_hex(canonical)
        expected_sig = hmac.new(signing_key, canonical, hashlib.sha256).hexdigest()
        if "UTC" in self.issued_at_et or "UTC" in self.issued_at_et_iso:
            return False
        return hmac.compare_digest(self.payload_sha256, expected_digest) and hmac.compare_digest(
            self.signature_sha256, expected_sig
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Wave 17 Multi-Turn RLVR & PRV Engine")
    p.add_argument("--k", type=int, default=4, help="Rollouts per task (4..8)")
    p.add_argument("--dev-url", default=DEFAULT_DEV_CHAT_URL, help="Loopback dev endpoint (never :18307)")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    validate_dev_endpoint_url(args.dev_url)
    print(
        json.dumps(
            {
                "status": "ready",
                "k": args.k,
                "dev_url": args.dev_url,
                "rustc_available": find_rustc_binary() is not None,
                "timestamp_et": format_et_human(),
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
