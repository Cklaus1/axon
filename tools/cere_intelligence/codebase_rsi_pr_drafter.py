#!/usr/bin/env python3
"""Wave 19 (`#1281-#1290`): Safe Autonomous Codebase RSI PR Drafter.

Implements a fail-closed, worktree-isolated recursive self-improvement (RSI) PR
drafting pipeline that NEVER touches user working trees and NEVER auto-pushes
to ``main``:

1. **Hotspot & Failure Miner (`HotspotAndFailureMiner`)**:
   - Mines Python AST cyclomatic complexity, oversized functions, TODO/FIXME
     markers, and structured test failure telemetry to prioritize candidate
     self-improvement targets.
2. **Minimal Diff Guard (`MinimalDiffGuard`)**:
   - Strictly bounds unified diffs to ``<= 300`` changed lines (insertions +
     deletions) and forbids binary edits or writes to protected telemetry files.
3. **Fail-Closed Patch Gate (`FailClosedPatchGate`)**:
   - Executes real tests & Python AST linters inside the isolated worktree.
   - Enforces ID hygiene rejecting ``O<digits>`` and ``native-...-v<digits>``.
   - Enforces safety policy blocking ``:18307``, ``cere-t4.service``, prod
     targets, ``evo`` during ``03:50-07:05 AM ET``, ``megapc-wsl``, and leaked
     API keys/tokens.
   - Performs strictly read-only SHA-256 verification of
     ``/var/lib/axon-forge/telemetry/axon_tools_perf_baseline.json`` against
     ``eb69c3cfae064920295bd4e3a2380ae0905ec94b777e6e129ebc99377cf8d353``.
4. **Differential Equivalence Check (`DifferentialEquivalenceCheck`)**:
   - Compares pre-patch vs post-patch outputs across preserved-behavior inputs
     and target bugfix inputs in isolated ``python3 -I`` subprocesses.
5. **Signed PR Proof Bundle (`SignedPrProofBundle`) & Human Approval PR Queue
   (`HumanApprovalPrQueue`)**:
   - Produces SHA-256 sealed proof bundles and stores Markdown/JSON human review
     packets strictly in Eastern Time (``America/New_York``, ET — zero ``UTC``
     strings). Never auto-pushes or auto-merges.
6. **Isolated Worktree Drafter (`CodebaseRsiPrDrafter`)**:
   - Creates a detached temporary git worktree in ``TemporaryDirectory()``,
     applies candidate edits, runs all gates, bundles proof, queues for human
     review, and cleans up the worktree unconditionally.
"""

from __future__ import annotations

import argparse
import ast
import datetime as dt
import hashlib
import hmac
import json
import os
import re
import subprocess
import sys
import tempfile
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence
from zoneinfo import ZoneInfo

if __package__ in (None, ""):
    _repo_root = str(Path(__file__).resolve().parents[2])
    if _repo_root not in sys.path:
        sys.path.insert(0, _repo_root)

ET_ZONE = ZoneInfo("America/New_York")

EXPECTED_PERF_BASELINE_PATH = Path(
    "/var/lib/axon-forge/telemetry/axon_tools_perf_baseline.json"
)
EXPECTED_PERF_BASELINE_SHA256 = (
    "eb69c3cfae064920295bd4e3a2380ae0905ec94b777e6e129ebc99377cf8d353"
)

EVO_BLACKOUT_START_ET = dt.time(3, 50)
EVO_BLACKOUT_END_ET = dt.time(7, 5)
MAX_DIFF_CHANGED_LINES = 300

SCHEMA_PR_PROOF_BUNDLE = "cere.wave19.signed_pr_proof_bundle/v1"
_BUNDLE_SIGNING_CONTEXT = b"cere.wave19.codebase_rsi_pr_drafter.v1"

# ID hygiene patterns strictly rejected in patches & metadata
BANNED_O_ID_RE = re.compile(r"\bO\d+\b")
BANNED_NATIVE_V_ID_RE = re.compile(r"\bnative-[a-zA-Z0-9_-]+-v\d+\b")

# Safety policy forbidden tokens & secret patterns
FORBIDDEN_SAFETY_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("forbidden_prod_port_18307", re.compile(r"(?::18307\b|\b18307\b)")),
    ("forbidden_prod_service", re.compile(r"\b(?:cere-t4\.service|prod-cere-t4)\b", re.IGNORECASE)),
    ("forbidden_host_megapc_wsl", re.compile(r"\bmegapc-wsl\b", re.IGNORECASE)),
    ("leaked_google_api_key", re.compile(r"\bAIza[0-9A-Za-z\-_]{20,}\b")),
    ("leaked_openai_or_sk_key", re.compile(r"\bsk-[A-Za-z0-9]{20,}\b")),
    ("leaked_github_pat", re.compile(r"\bgh[pousr]_[A-Za-z0-9]{20,}\b")),
    ("leaked_aws_access_key", re.compile(r"\bAKIA[0-9A-Z]{16}\b")),
    ("protected_baseline_write", re.compile(r"axon_tools_perf_baseline\.json")),
)

__all__ = [
    "ET_ZONE",
    "EXPECTED_PERF_BASELINE_PATH",
    "EXPECTED_PERF_BASELINE_SHA256",
    "EVO_BLACKOUT_START_ET",
    "EVO_BLACKOUT_END_ET",
    "MAX_DIFF_CHANGED_LINES",
    "SCHEMA_PR_PROOF_BUNDLE",
    "RsiPrSafetyViolationError",
    "now_et",
    "format_et_iso",
    "format_et_human",
    "is_evo_blackout_et",
    "verify_perf_baseline_readonly",
    "HotspotCandidate",
    "HotspotAndFailureMiner",
    "DiffGuardReport",
    "MinimalDiffGuard",
    "PatchGateReport",
    "FailClosedPatchGate",
    "DifferentialCase",
    "DifferentialCaseResult",
    "DifferentialEquivalenceReport",
    "DifferentialEquivalenceCheck",
    "SignedPrProofBundle",
    "QueuedPrEntry",
    "HumanApprovalPrQueue",
    "PrDraftCycleResult",
    "CodebaseRsiPrDrafter",
    "build_arg_parser",
    "main",
]


class RsiPrSafetyViolationError(ValueError):
    """Raised fail-closed when an unsafe push, prod mutation, or baseline tamper is attempted."""


def now_et() -> dt.datetime:
    return dt.datetime.now(ET_ZONE).replace(microsecond=0)


def format_et_iso(ts: dt.datetime | None = None) -> str:
    return (ts or now_et()).astimezone(ET_ZONE).isoformat()


def format_et_human(ts: dt.datetime | None = None) -> str:
    cur = (ts or now_et()).astimezone(ET_ZONE)
    tz_abbr = cur.tzname() or "ET"
    return f"{cur.strftime('%Y-%m-%d %H:%M:%S')} {tz_abbr} (America/New_York)"


def _canonical_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def _sha256_file_readonly(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            chunk = fh.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def is_evo_blackout_et(at_et: dt.datetime | None = None) -> bool:
    """Return True if ``at_et`` falls within the ``03:50-07:05 AM ET`` ``evo`` blackout."""
    cur = (at_et or now_et()).astimezone(ET_ZONE).time()
    return EVO_BLACKOUT_START_ET <= cur <= EVO_BLACKOUT_END_ET


def verify_perf_baseline_readonly(
    baseline_path: Path = EXPECTED_PERF_BASELINE_PATH,
    expected_sha256: str = EXPECTED_PERF_BASELINE_SHA256,
) -> dict[str, Any]:
    """Strictly read-only SHA-256 verification of ``axon_tools_perf_baseline.json``."""
    p = Path(baseline_path)
    if not p.is_file():
        return {
            "exists": False,
            "verified": False,
            "path": str(p),
            "expected_sha256": expected_sha256,
            "actual_sha256": None,
            "checked_at_et": format_et_human(),
        }
    actual = _sha256_file_readonly(p)
    return {
        "exists": True,
        "verified": hmac.compare_digest(actual, expected_sha256),
        "path": str(p),
        "expected_sha256": expected_sha256,
        "actual_sha256": actual,
        "checked_at_et": format_et_human(),
    }


# ---------------------------------------------------------------------------
# 1. Hotspot & Failure Miner
# ---------------------------------------------------------------------------


@dataclass
class HotspotCandidate:
    file_path: str
    symbol_name: str
    line_start: int
    cyclomatic_complexity: int
    line_count: int
    failure_hits: int
    todo_hits: int
    priority_score: float
    reasons: list[str]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class HotspotAndFailureMiner:
    """Mines Python source trees and optional failure records for high-leverage
    refactoring/bugfix hotspots.
    """

    _BRANCH_NODES = (
        ast.If,
        ast.For,
        ast.AsyncFor,
        ast.While,
        ast.Try,
        ast.ExceptHandler,
        ast.With,
        ast.AsyncWith,
        ast.BoolOp,
        ast.IfExp,
        ast.comprehension,
    )

    @classmethod
    def _cyclomatic_complexity(cls, node: ast.AST) -> int:
        cc = 1
        for sub in ast.walk(node):
            if isinstance(sub, cls._BRANCH_NODES):
                cc += 1
        return cc

    def mine(
        self,
        root_dir: str | Path,
        *,
        failure_logs: Sequence[Mapping[str, Any]] = (),
        top_k: int = 10,
    ) -> list[HotspotCandidate]:
        root = Path(root_dir)
        fail_counts: dict[tuple[str, str], int] = {}
        file_fail_counts: dict[str, int] = {}
        for rec in failure_logs:
            fpath = str(rec.get("file", "")).strip()
            sym = str(rec.get("symbol", "")).strip()
            if fpath:
                file_fail_counts[fpath] = file_fail_counts.get(fpath, 0) + 1
                if sym:
                    fail_counts[(fpath, sym)] = fail_counts.get((fpath, sym), 0) + 1

        candidates: list[HotspotCandidate] = []
        for py_file in sorted(root.rglob("*.py")):
            if any(part.startswith(".") or part == "__pycache__" for part in py_file.parts):
                continue
            rel = str(py_file.relative_to(root))
            try:
                src = py_file.read_text(encoding="utf-8")
                tree = ast.parse(src)
            except Exception:
                continue
            lines = src.splitlines()

            for node in ast.walk(tree):
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    start = getattr(node, "lineno", 1)
                    end = getattr(node, "end_lineno", start)
                    length = max(1, end - start + 1)
                    cc = self._cyclomatic_complexity(node)
                    snippet = "\n".join(lines[start - 1 : end])
                    todo_hits = len(re.findall(r"\b(?:TODO|FIXME|HACK|XXX)\b", snippet))
                    f_hits = fail_counts.get((rel, node.name), 0) + file_fail_counts.get(rel, 0)

                    reasons: list[str] = []
                    if f_hits > 0:
                        reasons.append(f"test_failures={f_hits}")
                    if cc >= 6:
                        reasons.append(f"high_complexity={cc}")
                    if length >= 40:
                        reasons.append(f"long_function={length}L")
                    if todo_hits > 0:
                        reasons.append(f"todo_markers={todo_hits}")

                    score = round(f_hits * 10.0 + cc * 1.8 + (length / 25.0) + todo_hits * 2.5, 4)
                    candidates.append(
                        HotspotCandidate(
                            file_path=rel,
                            symbol_name=node.name,
                            line_start=start,
                            cyclomatic_complexity=cc,
                            line_count=length,
                            failure_hits=f_hits,
                            todo_hits=todo_hits,
                            priority_score=score,
                            reasons=reasons or ["baseline_candidate"],
                        )
                    )

        candidates.sort(key=lambda c: (-c.priority_score, c.file_path, c.symbol_name))
        return candidates[: max(1, int(top_k))]


# ---------------------------------------------------------------------------
# 2. Minimal Diff Guard (<= 300 changed lines)
# ---------------------------------------------------------------------------


@dataclass
class DiffGuardReport:
    insertions: int
    deletions: int
    total_changed_lines: int
    max_allowed_lines: int
    touched_files: list[str]
    passed: bool
    reasons: list[str]
    checked_at_et: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class MinimalDiffGuard:
    """Strictly limits RSI patches to ``<= 300`` changed lines and forbids
    modifications to protected telemetry baselines.
    """

    def __init__(self, max_changed_lines: int = MAX_DIFF_CHANGED_LINES) -> None:
        self.max_changed_lines = int(max_changed_lines)

    def inspect_unified_diff(self, diff_text: str) -> DiffGuardReport:
        insertions = 0
        deletions = 0
        touched: list[str] = []
        reasons: list[str] = []

        for line in diff_text.splitlines():
            if line.startswith("+++ b/"):
                fpath = line[6:].strip()
                if fpath not in touched:
                    touched.append(fpath)
                if "axon_tools_perf_baseline.json" in fpath:
                    reasons.append(f"protected_baseline_modified:{fpath}")
            elif line.startswith("Binary files "):
                reasons.append("binary_file_diff_forbidden")
            elif line.startswith("+") and not line.startswith("+++ "):
                insertions += 1
            elif line.startswith("-") and not line.startswith("--- "):
                deletions += 1

        total = insertions + deletions
        if total == 0:
            reasons.append("empty_diff")
        if total > self.max_changed_lines:
            reasons.append(f"diff_too_large:{total}>{self.max_changed_lines}")

        return DiffGuardReport(
            insertions=insertions,
            deletions=deletions,
            total_changed_lines=total,
            max_allowed_lines=self.max_changed_lines,
            touched_files=touched,
            passed=len(reasons) == 0,
            reasons=reasons,
            checked_at_et=format_et_human(),
        )


# ---------------------------------------------------------------------------
# 3. Fail-Closed Patch Gate (tests, linters, ID hygiene, safety, baseline SHA)
# ---------------------------------------------------------------------------


@dataclass
class PatchGateReport:
    passed: bool
    tests_passed: bool
    linters_passed: bool
    id_hygiene_passed: bool
    safety_policy_passed: bool
    perf_baseline_verified: bool
    violations: list[str]
    test_stdout_tail: str
    baseline_check: dict[str, Any]
    checked_at_et: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class FailClosedPatchGate:
    """Fail-closed verification gate for candidate RSI patches."""

    def __init__(
        self,
        *,
        baseline_path: Path = EXPECTED_PERF_BASELINE_PATH,
        expected_baseline_sha256: str = EXPECTED_PERF_BASELINE_SHA256,
        require_baseline_exists: bool = True,
    ) -> None:
        self.baseline_path = Path(baseline_path)
        self.expected_baseline_sha256 = expected_baseline_sha256
        self.require_baseline_exists = bool(require_baseline_exists)

    def check_id_hygiene(self, diff_text: str, metadata_text: str = "") -> list[str]:
        violations: list[str] = []
        added_lines = [
            ln[1:]
            for ln in diff_text.splitlines()
            if ln.startswith("+") and not ln.startswith("+++ ")
        ]
        corpus = "\n".join(added_lines) + "\n" + metadata_text
        for m in BANNED_O_ID_RE.finditer(corpus):
            violations.append(f"id_hygiene_banned_o_id:{m.group(0)}")
        for m in BANNED_NATIVE_V_ID_RE.finditer(corpus):
            violations.append(f"id_hygiene_banned_native_v_id:{m.group(0)}")
        return violations

    def check_safety_policy(
        self,
        diff_text: str,
        *,
        target_host: str = "",
        at_et: dt.datetime | None = None,
    ) -> list[str]:
        violations: list[str] = []
        added_lines = [
            ln[1:]
            for ln in diff_text.splitlines()
            if ln.startswith("+") and not ln.startswith("+++ ")
        ]
        corpus = "\n".join(added_lines)

        for rule_id, pat in FORBIDDEN_SAFETY_PATTERNS:
            if pat.search(corpus):
                violations.append(f"safety_policy:{rule_id}")

        host_low = target_host.lower().strip()
        if "megapc-wsl" in host_low or "megapc" in host_low:
            violations.append("safety_policy:forbidden_host_megapc_wsl")
        if host_low == "evo" and is_evo_blackout_et(at_et):
            violations.append("safety_policy:evo_blackout_0350_0705_et")
        if re.search(r"\bevo\b", corpus, re.IGNORECASE) and is_evo_blackout_et(at_et):
            violations.append("safety_policy:evo_referenced_during_blackout_et")

        return violations

    def run_python_linters(self, worktree_dir: Path, touched_files: Sequence[str]) -> list[str]:
        violations: list[str] = []
        for rel in touched_files:
            if not rel.endswith(".py"):
                continue
            fpath = worktree_dir / rel
            if not fpath.is_file():
                continue
            src = fpath.read_text(encoding="utf-8")
            try:
                tree = ast.parse(src, filename=rel)
            except SyntaxError as exc:
                violations.append(f"linter_syntax_error:{rel}:L{exc.lineno}:{exc.msg}")
                continue
            for node in ast.walk(tree):
                if isinstance(node, ast.ExceptHandler) and node.type is None:
                    violations.append(f"linter_bare_except:{rel}:L{getattr(node, 'lineno', 1)}")
        return violations

    def evaluate(
        self,
        worktree_dir: str | Path,
        diff_text: str,
        *,
        touched_files: Sequence[str] = (),
        test_command: Sequence[str] | None = None,
        metadata_text: str = "",
        target_host: str = "",
        at_et: dt.datetime | None = None,
        timeout_sec: float = 30.0,
    ) -> PatchGateReport:
        wt = Path(worktree_dir)
        violations: list[str] = []

        # 1. ID Hygiene
        id_viols = self.check_id_hygiene(diff_text, metadata_text=metadata_text)
        id_ok = len(id_viols) == 0
        violations.extend(id_viols)

        # 2. Safety Policy
        safety_viols = self.check_safety_policy(diff_text, target_host=target_host, at_et=at_et)
        safety_ok = len(safety_viols) == 0
        violations.extend(safety_viols)

        # 3. Read-only performance baseline SHA-256 verification
        baseline_check = verify_perf_baseline_readonly(
            self.baseline_path, self.expected_baseline_sha256
        )
        if self.require_baseline_exists:
            baseline_ok = bool(baseline_check["verified"])
        else:
            baseline_ok = (not baseline_check["exists"]) or bool(baseline_check["verified"])
        if not baseline_ok:
            violations.append(
                f"perf_baseline_sha256_mismatch:{baseline_check.get('actual_sha256')}"
            )

        # 4. Python AST linters on touched files
        lint_viols = self.run_python_linters(wt, touched_files)
        lint_ok = len(lint_viols) == 0
        violations.extend(lint_viols)

        # 5. Real test execution inside isolated worktree
        test_stdout_tail = ""
        if test_command:
            try:
                proc = subprocess.run(
                    list(test_command),
                    cwd=str(wt),
                    capture_output=True,
                    text=True,
                    timeout=float(timeout_sec),
                    check=False,
                )
                tests_ok = proc.returncode == 0
                test_stdout_tail = (proc.stdout + "\n" + proc.stderr)[-1200:]
                if not tests_ok:
                    violations.append(f"tests_failed:rc={proc.returncode}")
            except subprocess.TimeoutExpired:
                tests_ok = False
                violations.append("tests_timed_out")
        else:
            tests_ok = True

        passed = id_ok and safety_ok and baseline_ok and lint_ok and tests_ok
        return PatchGateReport(
            passed=passed,
            tests_passed=tests_ok,
            linters_passed=lint_ok,
            id_hygiene_passed=id_ok,
            safety_policy_passed=safety_ok,
            perf_baseline_verified=baseline_ok,
            violations=violations,
            test_stdout_tail=test_stdout_tail,
            baseline_check=baseline_check,
            checked_at_et=format_et_human(at_et),
        )


# ---------------------------------------------------------------------------
# 4. Differential Equivalence Check (baseline vs candidate in python3 -I)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class DifferentialCase:
    case_id: str
    expr: str  # Python expression evaluated after importing target module
    expect_equivalent: bool = True  # True for preserved behavior, False for bugfix cases
    expected_candidate_value: Any = None


@dataclass
class DifferentialCaseResult:
    case_id: str
    baseline_ok: bool
    candidate_ok: bool
    baseline_output: Any
    candidate_output: Any
    passed: bool
    detail: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class DifferentialEquivalenceReport:
    module_name: str
    total_cases: int
    passed_cases: int
    preserved_behavior_verified: bool
    bugfix_cases_verified: bool
    passed: bool
    results: list[DifferentialCaseResult]
    checked_at_et: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "module_name": self.module_name,
            "total_cases": self.total_cases,
            "passed_cases": self.passed_cases,
            "preserved_behavior_verified": self.preserved_behavior_verified,
            "bugfix_cases_verified": self.bugfix_cases_verified,
            "passed": self.passed,
            "results": [r.to_dict() for r in self.results],
            "checked_at_et": self.checked_at_et,
        }


class DifferentialEquivalenceCheck:
    """Runs differential behavioral checks comparing baseline repo vs patched
    worktree inside isolated ``python3 -I`` subprocesses.
    """

    def __init__(self, timeout_sec: float = 5.0) -> None:
        self.timeout_sec = float(timeout_sec)

    def _eval_in_dir(self, repo_dir: Path, module_name: str, expr: str) -> tuple[bool, Any]:
        runner = (
            "import json, sys\n"
            f"sys.path.insert(0, {str(repo_dir)!r})\n"
            f"import {module_name} as _mod\n"
            f"val = eval({expr!r}, {{'mod': _mod}})\n"
            "print(json.dumps({'ok': True, 'val': val}))\n"
        )
        try:
            proc = subprocess.run(
                [sys.executable, "-I", "-B", "-c", runner],
                capture_output=True,
                text=True,
                timeout=self.timeout_sec,
                check=False,
            )
            if proc.returncode != 0:
                return False, proc.stderr.strip()[-400:]
            data = json.loads(proc.stdout.strip().splitlines()[-1])
            return bool(data.get("ok")), data.get("val")
        except Exception as exc:
            return False, f"{type(exc).__name__}:{exc}"

    def compare(
        self,
        baseline_dir: str | Path,
        candidate_dir: str | Path,
        module_name: str,
        cases: Sequence[DifferentialCase],
    ) -> DifferentialEquivalenceReport:
        base_p = Path(baseline_dir)
        cand_p = Path(candidate_dir)
        results: list[DifferentialCaseResult] = []
        preserved_ok = True
        bugfix_ok = True

        for c in cases:
            b_ok, b_val = self._eval_in_dir(base_p, module_name, c.expr)
            c_ok, c_val = self._eval_in_dir(cand_p, module_name, c.expr)
            if c.expect_equivalent:
                case_pass = b_ok and c_ok and (b_val == c_val)
                detail = "behavior_preserved" if case_pass else f"regression:{b_val!r}!={c_val!r}"
                if not case_pass:
                    preserved_ok = False
            else:
                case_pass = c_ok and (c_val == c.expected_candidate_value)
                detail = (
                    "bugfix_verified"
                    if case_pass
                    else f"bugfix_mismatch:got={c_val!r},expected={c.expected_candidate_value!r}"
                )
                if not case_pass:
                    bugfix_ok = False
            results.append(
                DifferentialCaseResult(
                    case_id=c.case_id,
                    baseline_ok=b_ok,
                    candidate_ok=c_ok,
                    baseline_output=b_val,
                    candidate_output=c_val,
                    passed=case_pass,
                    detail=detail,
                )
            )

        passed_count = sum(1 for r in results if r.passed)
        return DifferentialEquivalenceReport(
            module_name=module_name,
            total_cases=len(results),
            passed_cases=passed_count,
            preserved_behavior_verified=preserved_ok,
            bugfix_cases_verified=bugfix_ok,
            passed=(passed_count == len(results)),
            results=results,
            checked_at_et=format_et_human(),
        )


# ---------------------------------------------------------------------------
# 5. Signed PR Proof Bundle & Human Approval PR Queue (ET-only)
# ---------------------------------------------------------------------------


@dataclass
class SignedPrProofBundle:
    schema_version: str
    bundle_id: str
    title: str
    branch_proposal: str
    created_at_et: str
    created_at_et_iso: str
    auto_push_blocked: bool
    source_repo_untouched: bool
    diff_sha256: str
    diff_guard: dict[str, Any]
    patch_gate: dict[str, Any]
    differential_check: dict[str, Any] | None
    diff_preview: str
    bundle_sha256: str
    signature_sha256: str

    @classmethod
    def create_signed(
        cls,
        *,
        bundle_id: str,
        title: str,
        branch_proposal: str,
        diff_text: str,
        diff_guard: DiffGuardReport,
        patch_gate: PatchGateReport,
        differential_check: DifferentialEquivalenceReport | None = None,
        signing_key: bytes = _BUNDLE_SIGNING_CONTEXT,
    ) -> "SignedPrProofBundle":
        ts = now_et()
        body = {
            "schema_version": SCHEMA_PR_PROOF_BUNDLE,
            "bundle_id": str(bundle_id),
            "title": str(title),
            "branch_proposal": str(branch_proposal),
            "created_at_et": format_et_human(ts),
            "created_at_et_iso": format_et_iso(ts),
            "auto_push_blocked": True,
            "source_repo_untouched": True,
            "diff_sha256": hashlib.sha256(diff_text.encode("utf-8")).hexdigest(),
            "diff_guard": diff_guard.to_dict(),
            "patch_gate": patch_gate.to_dict(),
            "differential_check": differential_check.to_dict() if differential_check else None,
            "diff_preview": diff_text[:4000],
        }
        canonical = _canonical_json(body).encode("utf-8")
        digest = hashlib.sha256(canonical).hexdigest()
        sig = hmac.new(signing_key, canonical, hashlib.sha256).hexdigest()
        return cls(**body, bundle_sha256=digest, signature_sha256=sig)

    def _unsigned_body(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "bundle_id": self.bundle_id,
            "title": self.title,
            "branch_proposal": self.branch_proposal,
            "created_at_et": self.created_at_et,
            "created_at_et_iso": self.created_at_et_iso,
            "auto_push_blocked": self.auto_push_blocked,
            "source_repo_untouched": self.source_repo_untouched,
            "diff_sha256": self.diff_sha256,
            "diff_guard": self.diff_guard,
            "patch_gate": self.patch_gate,
            "differential_check": self.differential_check,
            "diff_preview": self.diff_preview,
        }

    def verify(self, signing_key: bytes = _BUNDLE_SIGNING_CONTEXT) -> bool:
        if "UTC" in self.created_at_et or "UTC" in self.created_at_et_iso:
            return False
        if not self.auto_push_blocked:
            return False
        canonical = _canonical_json(self._unsigned_body()).encode("utf-8")
        expected_digest = hashlib.sha256(canonical).hexdigest()
        expected_sig = hmac.new(signing_key, canonical, hashlib.sha256).hexdigest()
        return hmac.compare_digest(self.bundle_sha256, expected_digest) and hmac.compare_digest(
            self.signature_sha256, expected_sig
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class QueuedPrEntry:
    bundle_id: str
    status: str  # "PENDING_HUMAN_REVIEW" | "APPROVED_FOR_MANUAL_PR" | "REJECTED"
    queued_at_et: str
    updated_at_et: str
    reviewer: str | None
    review_note: str | None
    json_path: str
    markdown_path: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class HumanApprovalPrQueue:
    """Stores verified PR proof bundles for explicit human approval in ET format.

    NEVER auto-pushes or auto-merges into ``main``.
    """

    def __init__(self, queue_dir: str | Path) -> None:
        self.queue_dir = Path(queue_dir)
        self.queue_dir.mkdir(parents=True, exist_ok=True)
        self._index_path = self.queue_dir / "queue_index.json"

    def _load_index(self) -> dict[str, dict[str, Any]]:
        if not self._index_path.is_file():
            return {}
        return json.loads(self._index_path.read_text(encoding="utf-8"))

    def _save_index(self, data: Mapping[str, Any]) -> None:
        self._index_path.write_text(
            json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )

    def enqueue(self, bundle: SignedPrProofBundle) -> QueuedPrEntry:
        if not bundle.verify():
            raise RsiPrSafetyViolationError(
                f"BLOCKED: refusing to enqueue invalid/tampered PR bundle {bundle.bundle_id}"
            )
        ts = format_et_human()
        json_path = self.queue_dir / f"{bundle.bundle_id}.json"
        md_path = self.queue_dir / f"{bundle.bundle_id}.md"

        json_path.write_text(
            json.dumps(bundle.to_dict(), indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        md_lines = [
            f"# Human Approval PR Review Bundle: {bundle.title}",
            "",
            f"- **Bundle ID**: `{bundle.bundle_id}`",
            f"- **Branch Proposal**: `{bundle.branch_proposal}`",
            f"- **Created (ET)**: {bundle.created_at_et}",
            f"- **Auto-Push to `main`**: DISABLED (`auto_push_blocked=True`)",
            f"- **Diff SHA-256**: `{bundle.diff_sha256}`",
            f"- **Bundle SHA-256**: `{bundle.bundle_sha256}`",
            f"- **Changed Lines**: {bundle.diff_guard.get('total_changed_lines')} / {bundle.diff_guard.get('max_allowed_lines')}",
            f"- **Patch Gate Passed**: `{bundle.patch_gate.get('passed')}`",
            "",
            "## Diff Preview",
            "```diff",
            bundle.diff_preview.rstrip(),
            "```",
            "",
        ]
        md_path.write_text("\n".join(md_lines), encoding="utf-8")

        entry = QueuedPrEntry(
            bundle_id=bundle.bundle_id,
            status="PENDING_HUMAN_REVIEW",
            queued_at_et=ts,
            updated_at_et=ts,
            reviewer=None,
            review_note=None,
            json_path=str(json_path),
            markdown_path=str(md_path),
        )
        idx = self._load_index()
        idx[bundle.bundle_id] = entry.to_dict()
        self._save_index(idx)
        return entry

    def list_pending(self) -> list[QueuedPrEntry]:
        idx = self._load_index()
        return [
            QueuedPrEntry(**v)
            for v in idx.values()
            if v.get("status") == "PENDING_HUMAN_REVIEW"
        ]

    def approve(self, bundle_id: str, reviewer: str, note: str = "") -> QueuedPrEntry:
        idx = self._load_index()
        if bundle_id not in idx:
            raise KeyError(f"Unknown bundle_id: {bundle_id}")
        idx[bundle_id]["status"] = "APPROVED_FOR_MANUAL_PR"
        idx[bundle_id]["reviewer"] = str(reviewer)
        idx[bundle_id]["review_note"] = str(note)
        idx[bundle_id]["updated_at_et"] = format_et_human()
        self._save_index(idx)
        return QueuedPrEntry(**idx[bundle_id])

    def reject(self, bundle_id: str, reviewer: str, reason: str) -> QueuedPrEntry:
        idx = self._load_index()
        if bundle_id not in idx:
            raise KeyError(f"Unknown bundle_id: {bundle_id}")
        idx[bundle_id]["status"] = "REJECTED"
        idx[bundle_id]["reviewer"] = str(reviewer)
        idx[bundle_id]["review_note"] = str(reason)
        idx[bundle_id]["updated_at_et"] = format_et_human()
        self._save_index(idx)
        return QueuedPrEntry(**idx[bundle_id])


# ---------------------------------------------------------------------------
# 6. Isolated-Worktree Codebase RSI PR Drafter
# ---------------------------------------------------------------------------


@dataclass
class PrDraftCycleResult:
    accepted: bool
    auto_push_blocked: bool
    worktree_cleaned_up: bool
    diff_guard: DiffGuardReport
    patch_gate: PatchGateReport
    differential_check: DifferentialEquivalenceReport | None
    proof_bundle: SignedPrProofBundle | None
    queue_entry: QueuedPrEntry | None
    rejection_reasons: list[str]
    completed_at_et: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "accepted": self.accepted,
            "auto_push_blocked": self.auto_push_blocked,
            "worktree_cleaned_up": self.worktree_cleaned_up,
            "diff_guard": self.diff_guard.to_dict(),
            "patch_gate": self.patch_gate.to_dict(),
            "differential_check": self.differential_check.to_dict() if self.differential_check else None,
            "proof_bundle": self.proof_bundle.to_dict() if self.proof_bundle else None,
            "queue_entry": self.queue_entry.to_dict() if self.queue_entry else None,
            "rejection_reasons": self.rejection_reasons,
            "completed_at_et": self.completed_at_et,
        }


PatchApplier = Callable[[Path], None]


class CodebaseRsiPrDrafter:
    """Drafts verified RSI PR proof bundles strictly inside isolated temporary
    git worktrees.

    Invariants:
      - NEVER modifies the source repository working copy.
      - NEVER auto-pushes to ``main`` (``ALLOW_AUTO_PUSH`` is hard-locked ``False``).
      - Always removes temporary worktrees via ``git worktree remove --force``.
    """

    ALLOW_AUTO_PUSH: bool = False

    def __init__(
        self,
        source_repo: str | Path,
        queue_dir: str | Path,
        *,
        diff_guard: MinimalDiffGuard | None = None,
        patch_gate: FailClosedPatchGate | None = None,
        diff_checker: DifferentialEquivalenceCheck | None = None,
    ) -> None:
        self.source_repo = Path(source_repo).resolve()
        self.queue = HumanApprovalPrQueue(queue_dir)
        self.diff_guard = diff_guard or MinimalDiffGuard()
        self.patch_gate = patch_gate or FailClosedPatchGate()
        self.diff_checker = diff_checker or DifferentialEquivalenceCheck()

    def push_to_main(self) -> None:
        """Explicitly forbidden: autonomous RSI PR drafter never auto-pushes to main."""
        raise RsiPrSafetyViolationError(
            "BLOCKED: CodebaseRsiPrDrafter is strictly forbidden from auto-pushing to main; "
            "all patches must go through HumanApprovalPrQueue"
        )

    def run_dry_run_cycle(
        self,
        *,
        bundle_id: str,
        title: str,
        branch_proposal: str,
        apply_patch: PatchApplier,
        test_command: Sequence[str] | None = None,
        diff_module_name: str | None = None,
        diff_cases: Sequence[DifferentialCase] = (),
        target_host: str = "",
        at_et: dt.datetime | None = None,
        base_ref: str = "HEAD",
    ) -> PrDraftCycleResult:
        if self.ALLOW_AUTO_PUSH:
            raise RsiPrSafetyViolationError("BLOCKED: ALLOW_AUTO_PUSH must remain False")

        tmp_root = Path(tempfile.mkdtemp(prefix="cere_rsi_wt_"))
        wt_path = tmp_root / "worktree"
        worktree_added = False
        worktree_cleaned = False

        try:
            add_proc = subprocess.run(
                ["git", "-C", str(self.source_repo), "worktree", "add", "--detach", str(wt_path), base_ref],
                capture_output=True,
                text=True,
                check=False,
            )
            if add_proc.returncode != 0:
                raise RuntimeError(f"Failed to create isolated worktree: {add_proc.stderr.strip()}")
            worktree_added = True

            # Apply candidate patch strictly inside isolated temp worktree
            apply_patch(wt_path)

            # Collect unified diff inside isolated worktree
            diff_proc = subprocess.run(
                ["git", "-C", str(wt_path), "diff", "--no-color"],
                capture_output=True,
                text=True,
                check=True,
            )
            diff_text = diff_proc.stdout

            # 1. MinimalDiffGuard (<= 300 changed lines)
            dg_report = self.diff_guard.inspect_unified_diff(diff_text)

            # 2. FailClosedPatchGate
            pg_report = self.patch_gate.evaluate(
                wt_path,
                diff_text,
                touched_files=dg_report.touched_files,
                test_command=test_command,
                metadata_text=f"{bundle_id} {title} {branch_proposal}",
                target_host=target_host,
                at_et=at_et,
            )

            # 3. DifferentialEquivalenceCheck (optional if cases provided)
            de_report: DifferentialEquivalenceReport | None = None
            if diff_module_name and diff_cases:
                de_report = self.diff_checker.compare(
                    self.source_repo, wt_path, diff_module_name, diff_cases
                )

            rejection_reasons: list[str] = []
            if not dg_report.passed:
                rejection_reasons.extend(dg_report.reasons)
            if not pg_report.passed:
                rejection_reasons.extend(pg_report.violations)
            if de_report is not None and not de_report.passed:
                rejection_reasons.append("differential_equivalence_failed")

            accepted = len(rejection_reasons) == 0
            proof_bundle: SignedPrProofBundle | None = None
            queue_entry: QueuedPrEntry | None = None

            if accepted:
                proof_bundle = SignedPrProofBundle.create_signed(
                    bundle_id=bundle_id,
                    title=title,
                    branch_proposal=branch_proposal,
                    diff_text=diff_text,
                    diff_guard=dg_report,
                    patch_gate=pg_report,
                    differential_check=de_report,
                )
                queue_entry = self.queue.enqueue(proof_bundle)

        finally:
            if worktree_added:
                subprocess.run(
                    ["git", "-C", str(self.source_repo), "worktree", "remove", "--force", str(wt_path)],
                    capture_output=True,
                    text=True,
                    check=False,
                )
                subprocess.run(
                    ["git", "-C", str(self.source_repo), "worktree", "prune"],
                    capture_output=True,
                    text=True,
                    check=False,
                )
            if tmp_root.exists():
                import shutil

                shutil.rmtree(tmp_root, ignore_errors=True)
            worktree_cleaned = not wt_path.exists()

        return PrDraftCycleResult(
            accepted=accepted,
            auto_push_blocked=True,
            worktree_cleaned_up=worktree_cleaned,
            diff_guard=dg_report,
            patch_gate=pg_report,
            differential_check=de_report,
            proof_bundle=proof_bundle,
            queue_entry=queue_entry,
            rejection_reasons=rejection_reasons,
            completed_at_et=format_et_human(at_et),
        )


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Wave 19 Codebase RSI PR Drafter")
    p.add_argument("--repo", default=".", help="Source git repository (read-only)")
    p.add_argument("--mine-top", type=int, default=5, help="Mine top-K hotspots")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    miner = HotspotAndFailureMiner()
    hotspots = miner.mine(args.repo, top_k=args.mine_top)
    print(
        json.dumps(
            {
                "hotspots": [h.to_dict() for h in hotspots],
                "perf_baseline": verify_perf_baseline_readonly(),
                "timestamp_et": format_et_human(),
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
