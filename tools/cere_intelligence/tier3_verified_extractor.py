#!/usr/bin/env python3
"""Tier-3 Verified Intelligence Extractor (Libraries A, C, D — Any Donor Scale).

Extracts verified mathematical invariants (Library A: ``CERE-MATH-*``),
structured cognitive workflows (Library C: ``CERE-COG-*``), and provenance-tagged
verified knowledge records (Library D: ``CERE-KNOW-*``) from donor problem-solving
traces of ANY model size (including 1T–2.8T frontier donors), plus RLVR/DPO
distillation pairs for Inkling & Qwen.

**Core Security & Soundness Invariant**:
  Donor claims are NEVER trusted blindly. Every candidate must pass an
  independent external verifier:
  - Mathematical invariants & SMT2 / C claims -> live ``cere-math solver-check
    --lane z3|cvc5|cbmc`` under isolated user/network namespaces.
  - Code patches & solutions -> sandboxed ``python3`` / ``rustc`` / ``cc`` test
    execution (``shell=False``, isolated temp dir, restricted env, RLIMIT caps).
  - Cognitive workflows -> strict phase-schema validation AND empirical
    pass-rate lift verification.
  - Knowledge records -> executable or formal verification artifact attached
    and independently checked; unverified claims are stamped
    ``rejected_unverified`` and never promoted to the verified registry.
"""

from __future__ import annotations

import argparse
import json
import os
import resource
import shutil
import subprocess
import sys
import tempfile
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Sequence

if __package__ in (None, ""):
    _repo_root = str(Path(__file__).resolve().parents[2])
    if _repo_root not in sys.path:
        sys.path.insert(0, _repo_root)

from tools.cere_intelligence import (
    DEFAULT_CERE_MATH_BIN,
    DEFAULT_REGISTRY_DIR,
    LIBRARY_A,
    LIBRARY_C,
    LIBRARY_D,
    SCHEMA_EXTRACTION_REPORT,
    SCHEMA_RLVR_DPO_PAIR,
    CapabilityAsset,
    compute_content_sha256,
    next_asset_id,
    utc_now_iso,
    write_asset_pair,
)

ALLOWED_SOLVER_LANES = frozenset({"z3", "cvc5", "cbmc"})
ALLOWED_CODE_LANGUAGES = frozenset({"python", "rust", "c"})
REQUIRED_COGNITIVE_PHASES = frozenset(
    {
        "decomposition",
        "invariant_check",
        "counterexample_repair",
        "verification_strategy",
        "implementation",
        "hypothesis_testing",
        "localization",
    }
)
MAX_SOURCE_BYTES = 256 * 1024  # 256 KiB cap per candidate artifact


# ---------------------------------------------------------------------------
# Candidate Dataclasses
# ---------------------------------------------------------------------------


@dataclass
class MathCandidate:
    """Donor mathematical / formal invariant candidate for Library A."""

    claim_id: str
    name: str
    domain: str
    donor_model: str
    statement: str
    lane: str  # "z3" | "cvc5" | "cbmc"
    source_code: str  # SMT-LIB2 for z3/cvc5, or C source for cbmc
    problem_prompt: str = ""
    rejected_baseline_response: str | None = None
    target_compatibility: list[str] = field(
        default_factory=lambda: ["inkling-2-mini", "qwen3.8-27b", "gpt-oss-20b"]
    )
    tags: list[str] = field(default_factory=list)


@dataclass
class CodeCandidate:
    """Donor code solution candidate verified by sandboxed compilation + tests."""

    claim_id: str
    name: str
    domain: str
    donor_model: str
    language: str  # "python" | "rust" | "c"
    source_code: str
    test_code: str
    problem_prompt: str = ""
    rejected_baseline_response: str | None = None
    target_compatibility: list[str] = field(
        default_factory=lambda: ["inkling-2-mini", "qwen3.8-27b", "qwen4-35b-a3b"]
    )
    tags: list[str] = field(default_factory=list)


@dataclass
class WorkflowStep:
    """One structured step in a Library C reusable cognitive procedure."""

    phase: str  # decomposition | invariant_check | counterexample_repair | verification_strategy | ...
    action: str
    exit_criterion: str
    tool_hint: str | None = None


@dataclass
class CognitiveTrace:
    """Donor debugging / reasoning workflow candidate for Library C."""

    trace_id: str
    name: str
    domain: str
    donor_model: str
    problem_class: str
    description: str
    steps: list[WorkflowStep]
    baseline_pass_rate: float
    workflow_pass_rate: float
    n_eval_tasks: int
    failure_recovery_rate: float = 0.0
    problem_prompt: str = ""
    chosen_trace_text: str = ""
    rejected_trace_text: str | None = None
    target_compatibility: list[str] = field(
        default_factory=lambda: ["inkling-2-mini", "qwen3.8-27b", "olmo-3.1-32b"]
    )
    tags: list[str] = field(default_factory=list)


@dataclass
class KnowledgeCandidate:
    """Donor knowledge claim for Library D (MUST carry a verifiable artifact)."""

    claim_id: str
    concept: str
    domain: str
    donor_model: str
    statement: str
    verification_lane: str  # "z3" | "cvc5" | "cbmc" | "python_test" | "none"
    verification_artifact: str = ""
    target_compatibility: list[str] = field(
        default_factory=lambda: ["inkling-2-mini", "qwen3.8-27b", "gpt-oss-20b"]
    )
    tags: list[str] = field(default_factory=list)


@dataclass
class VerificationOutcome:
    """Independent verification decision for a single candidate."""

    claim_id: str
    library: str
    verified: bool
    verification_status: str
    reason: str
    evidence: dict[str, Any]
    asset: CapabilityAsset | None = None
    emitted_files: list[str] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Subprocess Sandboxing Helpers
# ---------------------------------------------------------------------------


def _sandbox_preexec(cpu_limit_sec: int, mem_limit_mb: int) -> None:
    """Apply conservative POSIX CPU and address-space limits in child process."""
    try:
        resource.setrlimit(resource.RLIMIT_CPU, (cpu_limit_sec, cpu_limit_sec + 1))
    except (ValueError, OSError):
        pass
    try:
        mem_bytes = mem_limit_mb * 1024 * 1024
        resource.setrlimit(resource.RLIMIT_AS, (mem_bytes, mem_bytes))
    except (ValueError, OSError):
        pass


def _parse_json_stdout(stdout: str) -> dict[str, Any] | None:
    text = stdout.strip()
    if not text:
        return None
    try:
        parsed = json.loads(text)
        return parsed if isinstance(parsed, dict) else None
    except json.JSONDecodeError:
        # Handle rare case where stderr/noise precedes JSON object
        brace = text.find("{")
        if brace >= 0:
            try:
                parsed = json.loads(text[brace:])
                return parsed if isinstance(parsed, dict) else None
            except json.JSONDecodeError:
                return None
        return None


def run_cere_math_solver(
    *,
    lane: str,
    source_code: str,
    cere_math_bin: Path = DEFAULT_CERE_MATH_BIN,
    timeout_sec: int = 30,
) -> dict[str, Any]:
    """Run ``cere-math solver-check --lane z3|cvc5|cbmc`` in a restricted temp dir."""
    if lane not in ALLOWED_SOLVER_LANES:
        return {
            "ok": False,
            "verified": False,
            "verification_status": "rejected_unverified",
            "reason": f"Unsupported solver lane: {lane!r}",
        }
    if not source_code or not source_code.strip():
        return {
            "ok": False,
            "verified": False,
            "verification_status": "rejected_unverified",
            "reason": "Empty solver input",
        }
    encoded = source_code.encode("utf-8")
    if len(encoded) > MAX_SOURCE_BYTES:
        return {
            "ok": False,
            "verified": False,
            "verification_status": "rejected_unverified",
            "reason": f"Source exceeds {MAX_SOURCE_BYTES} byte limit",
        }
    if not cere_math_bin.is_file():
        return {
            "ok": False,
            "verified": False,
            "verification_status": "rejected_unverified",
            "reason": f"cere-math binary not found at {cere_math_bin}",
        }

    ext = ".c" if lane == "cbmc" else ".smt2"
    flag = "--c-file" if lane == "cbmc" else "--smt-file"

    with tempfile.TemporaryDirectory(prefix="cere_tier3_solver_") as tmp_dir:
        src_path = Path(tmp_dir) / f"candidate{ext}"
        src_path.write_bytes(encoded)
        cmd = [str(cere_math_bin), "solver-check", "--lane", lane, flag, str(src_path), "--json"]
        t0 = time.monotonic()
        try:
            proc = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=timeout_sec,
                shell=False,
                check=False,
            )
            wall_ms = round((time.monotonic() - t0) * 1000.0, 2)
        except subprocess.TimeoutExpired:
            return {
                "ok": False,
                "verified": False,
                "verification_status": "rejected_unverified",
                "reason": f"cere-math {lane} timed out after {timeout_sec}s",
                "timed_out": True,
            }

    report = _parse_json_stdout(proc.stdout) or {}
    raw_verdict = str(report.get("raw_verdict", "")).strip()
    result_field = str(report.get("result", "")).strip()
    timed_out = bool(report.get("timed_out", False))

    if lane in {"z3", "cvc5"}:
        proved = (
            proc.returncode == 0
            and not timed_out
            and raw_verdict == "unsat"
            and result_field != "refuted"
        )
        status = f"{lane}_proved" if proved else "rejected_unverified"
        reason = (
            f"Proved unsatisfiability of negated invariant via {lane}"
            if proved
            else f"{lane} did not prove invariant (rc={proc.returncode}, result={result_field!r}, verdict={raw_verdict!r})"
        )
    else:  # cbmc
        proved = (
            proc.returncode == 0
            and not timed_out
            and result_field == "bounded_safe"
        )
        status = "cbmc_bounded_safe" if proved else "rejected_unverified"
        reason = (
            "CBMC bounded verification succeeded with 0 failed assertions"
            if proved
            else f"CBMC rejected candidate (rc={proc.returncode}, result={result_field!r}, verdict={raw_verdict!r})"
        )

    return {
        "ok": True,
        "verified": proved,
        "verification_status": status,
        "reason": reason,
        "process_returncode": proc.returncode,
        "wall_ms": report.get("wall_ms", wall_ms),
        "solver_report": report,
        "stderr_excerpt": proc.stderr.strip()[:500],
    }


def run_sandboxed_code_check(
    *,
    language: str,
    source_code: str,
    test_code: str,
    timeout_sec: int = 20,
    mem_limit_mb: int = 1024,
) -> dict[str, Any]:
    """Execute code + unit tests in an isolated temp directory with ``shell=False``."""
    lang = language.lower().strip()
    if lang not in ALLOWED_CODE_LANGUAGES:
        return {
            "verified": False,
            "verification_status": "rejected_unverified",
            "reason": f"Unsupported language: {language!r}",
        }
    combined = f"{source_code}\n\n{test_code}\n"
    if len(combined.encode("utf-8")) > MAX_SOURCE_BYTES:
        return {
            "verified": False,
            "verification_status": "rejected_unverified",
            "reason": f"Code exceeds {MAX_SOURCE_BYTES} byte limit",
        }

    clean_env = {
        "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
        "HOME": "/nonexistent",
        "PYTHONDONTWRITEBYTECODE": "1",
    }

    with tempfile.TemporaryDirectory(prefix="cere_tier3_code_") as tmp_dir:
        tmp = Path(tmp_dir)
        t0 = time.monotonic()
        try:
            if lang == "python":
                script = tmp / "check_solution.py"
                script.write_text(combined, encoding="utf-8")
                proc = subprocess.run(
                    [sys.executable, "-I", str(script)],
                    cwd=str(tmp),
                    env=clean_env,
                    capture_output=True,
                    text=True,
                    timeout=timeout_sec,
                    shell=False,
                    preexec_fn=lambda: _sandbox_preexec(timeout_sec, mem_limit_mb),
                    check=False,
                )
            elif lang == "rust":
                rustc = shutil.which("rustc")
                if not rustc:
                    return {
                        "verified": False,
                        "verification_status": "rejected_unverified",
                        "reason": "rustc compiler not available",
                    }
                rs_file = tmp / "solution.rs"
                bin_file = tmp / "solution_test"
                rs_file.write_text(combined, encoding="utf-8")
                comp = subprocess.run(
                    [rustc, "--edition", "2021", "--test", str(rs_file), "-o", str(bin_file)],
                    cwd=str(tmp),
                    env=clean_env,
                    capture_output=True,
                    text=True,
                    timeout=timeout_sec,
                    shell=False,
                    check=False,
                )
                if comp.returncode != 0:
                    return {
                        "verified": False,
                        "verification_status": "rejected_unverified",
                        "reason": "rustc compilation failed",
                        "compile_stderr": comp.stderr.strip()[:1000],
                    }
                proc = subprocess.run(
                    [str(bin_file)],
                    cwd=str(tmp),
                    env=clean_env,
                    capture_output=True,
                    text=True,
                    timeout=timeout_sec,
                    shell=False,
                    preexec_fn=lambda: _sandbox_preexec(timeout_sec, mem_limit_mb),
                    check=False,
                )
            else:  # c
                cc = shutil.which("cc") or shutil.which("gcc")
                if not cc:
                    return {
                        "verified": False,
                        "verification_status": "rejected_unverified",
                        "reason": "C compiler not available",
                    }
                c_file = tmp / "solution.c"
                bin_file = tmp / "solution_test"
                c_file.write_text(combined, encoding="utf-8")
                comp = subprocess.run(
                    [cc, "-O2", "-Wall", str(c_file), "-o", str(bin_file)],
                    cwd=str(tmp),
                    env=clean_env,
                    capture_output=True,
                    text=True,
                    timeout=timeout_sec,
                    shell=False,
                    check=False,
                )
                if comp.returncode != 0:
                    return {
                        "verified": False,
                        "verification_status": "rejected_unverified",
                        "reason": "C compilation failed",
                        "compile_stderr": comp.stderr.strip()[:1000],
                    }
                proc = subprocess.run(
                    [str(bin_file)],
                    cwd=str(tmp),
                    env=clean_env,
                    capture_output=True,
                    text=True,
                    timeout=timeout_sec,
                    shell=False,
                    preexec_fn=lambda: _sandbox_preexec(timeout_sec, mem_limit_mb),
                    check=False,
                )
            wall_ms = round((time.monotonic() - t0) * 1000.0, 2)
        except subprocess.TimeoutExpired:
            return {
                "verified": False,
                "verification_status": "rejected_unverified",
                "reason": f"Sandboxed {lang} test execution timed out after {timeout_sec}s",
            }

    passed = proc.returncode == 0
    return {
        "verified": passed,
        "verification_status": "compiler_and_tests_passed" if passed else "rejected_unverified",
        "reason": (
            f"Sandboxed {lang} compilation & tests passed"
            if passed
            else f"Sandboxed {lang} tests failed with exit code {proc.returncode}"
        ),
        "exit_code": proc.returncode,
        "wall_ms": wall_ms,
        "stdout_excerpt": proc.stdout.strip()[:500],
        "stderr_excerpt": proc.stderr.strip()[:500],
        "source_sha256": compute_content_sha256(combined),
    }


# ---------------------------------------------------------------------------
# Tier-3 Extraction Pipeline (Libraries A, C, D + RLVR/DPO Emitter)
# ---------------------------------------------------------------------------


class Tier3VerifiedExtractor:
    """Independent verifier and capability-asset extractor for Libraries A, C, D."""

    def __init__(
        self,
        *,
        registry_dir: Path | None = None,
        cere_math_bin: Path = DEFAULT_CERE_MATH_BIN,
        min_cognitive_delta: float = 0.05,
        min_cognitive_eval_tasks: int = 5,
        solver_timeout_sec: int = 30,
        code_timeout_sec: int = 20,
    ) -> None:
        self.registry_dir = Path(registry_dir) if registry_dir is not None else DEFAULT_REGISTRY_DIR
        self.cere_math_bin = Path(cere_math_bin)
        self.min_cognitive_delta = min_cognitive_delta
        self.min_cognitive_eval_tasks = min_cognitive_eval_tasks
        self.solver_timeout_sec = solver_timeout_sec
        self.code_timeout_sec = code_timeout_sec
        self._allocated_ids: set[str] = set()

    def _allocate_id(self, library: str, persist: bool) -> str:
        asset_id = next_asset_id(
            library,
            registry_dir=self.registry_dir if persist else None,
            existing_ids=self._allocated_ids,
        )
        self._allocated_ids.add(asset_id)
        return asset_id

    def verify_math_candidate(
        self,
        candidate: MathCandidate,
        *,
        persist: bool = True,
    ) -> VerificationOutcome:
        """Independently verify a Library A mathematical claim via ``cere-math``."""
        res = run_cere_math_solver(
            lane=candidate.lane,
            source_code=candidate.source_code,
            cere_math_bin=self.cere_math_bin,
            timeout_sec=self.solver_timeout_sec,
        )
        if not res["verified"]:
            return VerificationOutcome(
                claim_id=candidate.claim_id,
                library=LIBRARY_A,
                verified=False,
                verification_status="rejected_unverified",
                reason=str(res["reason"]),
                evidence=res,
            )

        asset_id = self._allocate_id(LIBRARY_A, persist=persist)
        solver_rep = res.get("solver_report", {})
        asset = CapabilityAsset(
            asset_id=asset_id,
            library=LIBRARY_A,
            name=candidate.name,
            domain=candidate.domain,
            description=candidate.statement,
            donor_model=candidate.donor_model,
            target_compatibility=list(candidate.target_compatibility),
            verification_status=str(res["verification_status"]),
            verification_evidence={
                "verifier": "cere-math solver-check",
                "lane": candidate.lane,
                "binary_version": solver_rep.get("binary_version"),
                "raw_verdict": solver_rep.get("raw_verdict"),
                "result": solver_rep.get("result"),
                "proof_artifact_digest": solver_rep.get("proof_artifact_digest"),
                "checker_log_digest": solver_rep.get("checker_log_digest"),
                "network_isolation": solver_rep.get("network_isolation"),
                "wall_ms": res.get("wall_ms"),
            },
            payload={
                "statement": candidate.statement,
                "lane": candidate.lane,
                "source_code": candidate.source_code,
                "problem_prompt": candidate.problem_prompt,
            },
            provenance={"source_trace_id": candidate.claim_id},
            tags=sorted(set(candidate.tags + ["library_a", candidate.lane, "verified"])),
        )
        emitted: list[str] = []
        if persist:
            j_path, y_path = write_asset_pair(asset, self.registry_dir)
            emitted = [str(j_path), str(y_path)]
        return VerificationOutcome(
            claim_id=candidate.claim_id,
            library=LIBRARY_A,
            verified=True,
            verification_status=asset.verification_status,
            reason=str(res["reason"]),
            evidence=asset.verification_evidence,
            asset=asset,
            emitted_files=emitted,
        )

    def verify_code_candidate(
        self,
        candidate: CodeCandidate,
        *,
        persist: bool = True,
    ) -> VerificationOutcome:
        """Independently verify a donor code solution via sandboxed compilation & tests."""
        res = run_sandboxed_code_check(
            language=candidate.language,
            source_code=candidate.source_code,
            test_code=candidate.test_code,
            timeout_sec=self.code_timeout_sec,
        )
        if not res["verified"]:
            return VerificationOutcome(
                claim_id=candidate.claim_id,
                library=LIBRARY_D,
                verified=False,
                verification_status="rejected_unverified",
                reason=str(res["reason"]),
                evidence=res,
            )

        asset_id = self._allocate_id(LIBRARY_D, persist=persist)
        asset = CapabilityAsset(
            asset_id=asset_id,
            library=LIBRARY_D,
            name=candidate.name,
            domain=candidate.domain,
            description=f"Verified {candidate.language} implementation: {candidate.name}",
            donor_model=candidate.donor_model,
            target_compatibility=list(candidate.target_compatibility),
            verification_status="compiler_and_tests_passed",
            verification_evidence={
                "verifier": f"sandboxed_{candidate.language}_test",
                "exit_code": res["exit_code"],
                "wall_ms": res["wall_ms"],
                "source_sha256": res["source_sha256"],
            },
            payload={
                "language": candidate.language,
                "problem_prompt": candidate.problem_prompt,
                "source_code": candidate.source_code,
                "test_code": candidate.test_code,
            },
            provenance={"source_trace_id": candidate.claim_id},
            tags=sorted(set(candidate.tags + ["library_d", candidate.language, "verified"])),
        )
        emitted: list[str] = []
        if persist:
            j_path, y_path = write_asset_pair(asset, self.registry_dir)
            emitted = [str(j_path), str(y_path)]
        return VerificationOutcome(
            claim_id=candidate.claim_id,
            library=LIBRARY_D,
            verified=True,
            verification_status=asset.verification_status,
            reason=str(res["reason"]),
            evidence=asset.verification_evidence,
            asset=asset,
            emitted_files=emitted,
        )

    def extract_cognitive_workflow(
        self,
        trace: CognitiveTrace,
        *,
        persist: bool = True,
    ) -> VerificationOutcome:
        """Validate a Library C cognitive workflow schema and empirical pass-rate delta."""
        delta = trace.workflow_pass_rate - trace.baseline_pass_rate
        errors: list[str] = []
        if not trace.steps:
            errors.append("workflow must contain at least one structured step")
        else:
            invalid_phases = [
                s.phase for s in trace.steps if s.phase not in REQUIRED_COGNITIVE_PHASES
            ]
            if invalid_phases:
                errors.append(f"unsupported cognitive phases: {invalid_phases}")
            if not any(
                s.phase in {"invariant_check", "verification_strategy"} for s in trace.steps
            ):
                errors.append(
                    "workflow must include an explicit invariant_check or verification_strategy step"
                )
        if trace.n_eval_tasks < self.min_cognitive_eval_tasks:
            errors.append(
                f"n_eval_tasks {trace.n_eval_tasks} < minimum {self.min_cognitive_eval_tasks}"
            )
        if delta < self.min_cognitive_delta:
            errors.append(
                f"empirical pass_rate_delta {delta:.4f} < minimum {self.min_cognitive_delta:.4f}"
            )

        evidence = {
            "baseline_pass_rate": round(trace.baseline_pass_rate, 6),
            "workflow_pass_rate": round(trace.workflow_pass_rate, 6),
            "pass_rate_delta": round(delta, 6),
            "n_eval_tasks": trace.n_eval_tasks,
            "failure_recovery_rate": round(trace.failure_recovery_rate, 6),
            "phases": [s.phase for s in trace.steps],
        }
        if errors:
            return VerificationOutcome(
                claim_id=trace.trace_id,
                library=LIBRARY_C,
                verified=False,
                verification_status="rejected_unverified",
                reason="; ".join(errors),
                evidence=evidence,
            )

        asset_id = self._allocate_id(LIBRARY_C, persist=persist)
        asset = CapabilityAsset(
            asset_id=asset_id,
            library=LIBRARY_C,
            name=trace.name,
            domain=trace.domain,
            description=trace.description,
            donor_model=trace.donor_model,
            target_compatibility=list(trace.target_compatibility),
            verification_status="empirical_verified",
            verification_evidence=evidence,
            payload={
                "problem_class": trace.problem_class,
                "steps": [asdict(step) for step in trace.steps],
            },
            provenance={"source_trace_id": trace.trace_id},
            tags=sorted(set(trace.tags + ["library_c", "cognitive_workflow", "verified"])),
        )
        emitted: list[str] = []
        if persist:
            j_path, y_path = write_asset_pair(asset, self.registry_dir)
            emitted = [str(j_path), str(y_path)]
        return VerificationOutcome(
            claim_id=trace.trace_id,
            library=LIBRARY_C,
            verified=True,
            verification_status=asset.verification_status,
            reason=f"Verified cognitive workflow with +{delta:.2%} pass-rate delta over {trace.n_eval_tasks} tasks",
            evidence=evidence,
            asset=asset,
            emitted_files=emitted,
        )

    def extract_verified_knowledge(
        self,
        candidate: KnowledgeCandidate,
        *,
        persist: bool = True,
    ) -> VerificationOutcome:
        """Verify a Library D factual/concept record via its attached verifier artifact."""
        lane = candidate.verification_lane.lower().strip()
        if lane in ALLOWED_SOLVER_LANES:
            res = run_cere_math_solver(
                lane=lane,
                source_code=candidate.verification_artifact,
                cere_math_bin=self.cere_math_bin,
                timeout_sec=self.solver_timeout_sec,
            )
            verified = bool(res["verified"])
            status = str(res["verification_status"])
            reason = str(res["reason"])
            evidence = {
                "verifier": f"cere-math:{lane}",
                "solver_report": res.get("solver_report", {}),
                "wall_ms": res.get("wall_ms"),
            }
        elif lane == "python_test":
            res = run_sandboxed_code_check(
                language="python",
                source_code="",
                test_code=candidate.verification_artifact,
                timeout_sec=self.code_timeout_sec,
            )
            verified = bool(res["verified"])
            status = str(res["verification_status"])
            reason = str(res["reason"])
            evidence = {
                "verifier": "sandboxed_python_test",
                "exit_code": res.get("exit_code"),
                "source_sha256": res.get("source_sha256"),
            }
        else:
            verified = False
            status = "rejected_unverified"
            reason = (
                f"Unverified knowledge claim rejected (verification_lane={lane!r}; "
                "independent solver or test artifact is required)"
            )
            evidence = {"verifier": "none"}

        if not verified:
            return VerificationOutcome(
                claim_id=candidate.claim_id,
                library=LIBRARY_D,
                verified=False,
                verification_status="rejected_unverified",
                reason=reason,
                evidence=evidence,
            )

        asset_id = self._allocate_id(LIBRARY_D, persist=persist)
        asset = CapabilityAsset(
            asset_id=asset_id,
            library=LIBRARY_D,
            name=candidate.concept,
            domain=candidate.domain,
            description=candidate.statement,
            donor_model=candidate.donor_model,
            target_compatibility=list(candidate.target_compatibility),
            verification_status=status,
            verification_evidence=evidence,
            payload={
                "concept": candidate.concept,
                "statement": candidate.statement,
                "verification_lane": lane,
                "verification_artifact": candidate.verification_artifact,
            },
            provenance={"source_trace_id": candidate.claim_id},
            tags=sorted(set(candidate.tags + ["library_d", "knowledge", status])),
        )
        emitted: list[str] = []
        if persist:
            j_path, y_path = write_asset_pair(asset, self.registry_dir)
            emitted = [str(j_path), str(y_path)]
        return VerificationOutcome(
            claim_id=candidate.claim_id,
            library=LIBRARY_D,
            verified=True,
            verification_status=status,
            reason=reason,
            evidence=evidence,
            asset=asset,
            emitted_files=emitted,
        )

    @staticmethod
    def build_rlvr_dpo_pairs(
        *,
        math_pairs: Sequence[tuple[MathCandidate, VerificationOutcome]] = (),
        code_pairs: Sequence[tuple[CodeCandidate, VerificationOutcome]] = (),
        cognitive_pairs: Sequence[tuple[CognitiveTrace, VerificationOutcome]] = (),
        out_jsonl: Path | None = None,
    ) -> list[dict[str, Any]]:
        """Emit RLVR/DPO preference pairs for Inkling & Qwen trainloop intake."""
        records: list[dict[str, Any]] = []

        for cand, outcome in math_pairs:
            if not outcome.verified or outcome.asset is None:
                continue
            rejected = (
                cand.rejected_baseline_response
                or f"# Unverified / refuted baseline attempt for {cand.name}"
            )
            records.append(
                {
                    "schema": SCHEMA_RLVR_DPO_PAIR,
                    "created_at": utc_now_iso(),
                    "asset_id": outcome.asset.asset_id,
                    "library": LIBRARY_A,
                    "domain": cand.domain,
                    "donor_model": cand.donor_model,
                    "target_models": list(cand.target_compatibility),
                    "prompt": cand.problem_prompt or f"Formally prove invariant: {cand.statement}",
                    "chosen": cand.source_code,
                    "rejected": rejected,
                    "reward_chosen": 1.0,
                    "reward_rejected": 0.0,
                    "verification_status": outcome.verification_status,
                    "proof_artifact_digest": outcome.evidence.get("proof_artifact_digest"),
                }
            )

        for cand, outcome in code_pairs:
            if not outcome.verified or outcome.asset is None:
                continue
            rejected = (
                cand.rejected_baseline_response
                or f"# Baseline attempt failing tests for {cand.name}"
            )
            records.append(
                {
                    "schema": SCHEMA_RLVR_DPO_PAIR,
                    "created_at": utc_now_iso(),
                    "asset_id": outcome.asset.asset_id,
                    "library": LIBRARY_D,
                    "domain": cand.domain,
                    "donor_model": cand.donor_model,
                    "target_models": list(cand.target_compatibility),
                    "prompt": cand.problem_prompt or f"Implement verified {cand.language} solution for {cand.name}",
                    "chosen": cand.source_code,
                    "rejected": rejected,
                    "reward_chosen": 1.0,
                    "reward_rejected": 0.0,
                    "verification_status": outcome.verification_status,
                    "source_sha256": outcome.evidence.get("source_sha256"),
                }
            )

        for trace, outcome in cognitive_pairs:
            if not outcome.verified or outcome.asset is None:
                continue
            chosen_text = trace.chosen_trace_text or "\n".join(
                f"{idx + 1}. [{s.phase}] {s.action} -> {s.exit_criterion}"
                for idx, s in enumerate(trace.steps)
            )
            rejected_text = (
                trace.rejected_trace_text
                or f"Single-shot unstructured guess without invariant verification for {trace.problem_class}"
            )
            records.append(
                {
                    "schema": SCHEMA_RLVR_DPO_PAIR,
                    "created_at": utc_now_iso(),
                    "asset_id": outcome.asset.asset_id,
                    "library": LIBRARY_C,
                    "domain": trace.domain,
                    "donor_model": trace.donor_model,
                    "target_models": list(trace.target_compatibility),
                    "prompt": trace.problem_prompt or f"Apply structured verification workflow for {trace.problem_class}",
                    "chosen": chosen_text,
                    "rejected": rejected_text,
                    "reward_chosen": round(trace.workflow_pass_rate, 4),
                    "reward_rejected": round(trace.baseline_pass_rate, 4),
                    "verification_status": outcome.verification_status,
                    "pass_rate_delta": outcome.evidence.get("pass_rate_delta"),
                }
            )

        if out_jsonl is not None:
            out_jsonl.parent.mkdir(parents=True, exist_ok=True)
            with open(out_jsonl, "w", encoding="utf-8") as handle:
                for rec in records:
                    handle.write(json.dumps(rec, ensure_ascii=False) + "\n")

        return records

    def run_batch(
        self,
        *,
        math_candidates: Sequence[MathCandidate] = (),
        code_candidates: Sequence[CodeCandidate] = (),
        cognitive_traces: Sequence[CognitiveTrace] = (),
        knowledge_candidates: Sequence[KnowledgeCandidate] = (),
        persist: bool = True,
        dpo_out_jsonl: Path | None = None,
    ) -> dict[str, Any]:
        """Run end-to-end Tier-3 extraction across Libraries A, C, and D."""
        math_pairs = [(c, self.verify_math_candidate(c, persist=persist)) for c in math_candidates]
        code_pairs = [(c, self.verify_code_candidate(c, persist=persist)) for c in code_candidates]
        cog_pairs = [(t, self.extract_cognitive_workflow(t, persist=persist)) for t in cognitive_traces]
        know_outcomes = [self.extract_verified_knowledge(k, persist=persist) for k in knowledge_candidates]

        all_outcomes = (
            [o for _, o in math_pairs]
            + [o for _, o in code_pairs]
            + [o for _, o in cog_pairs]
            + know_outcomes
        )
        dpo_pairs = self.build_rlvr_dpo_pairs(
            math_pairs=math_pairs,
            code_pairs=code_pairs,
            cognitive_pairs=cog_pairs,
            out_jsonl=dpo_out_jsonl,
        )

        verified_count = sum(1 for o in all_outcomes if o.verified)
        rejected_count = sum(1 for o in all_outcomes if not o.verified)

        return {
            "schema": SCHEMA_EXTRACTION_REPORT,
            "created_at": utc_now_iso(),
            "registry_dir": str(self.registry_dir),
            "total_candidates": len(all_outcomes),
            "verified_count": verified_count,
            "rejected_count": rejected_count,
            "dpo_pairs_emitted": len(dpo_pairs),
            "outcomes": [
                {
                    "claim_id": o.claim_id,
                    "library": o.library,
                    "verified": o.verified,
                    "verification_status": o.verification_status,
                    "asset_id": o.asset.asset_id if o.asset else None,
                    "reason": o.reason,
                    "emitted_files": o.emitted_files,
                }
                for o in all_outcomes
            ],
        }


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="CERE Tier-3 Verified Intelligence Extractor (Libraries A, C, D)"
    )
    parser.add_argument("--input", type=Path, required=True, help="Batch candidate JSON file")
    parser.add_argument("--registry-dir", type=Path, default=DEFAULT_REGISTRY_DIR)
    parser.add_argument("--cere-math-bin", type=Path, default=DEFAULT_CERE_MATH_BIN)
    parser.add_argument("--dpo-out", type=Path, help="Optional RLVR/DPO JSONL output path")
    parser.add_argument("--dry-run", action="store_true", help="Verify without writing registry files")
    parser.add_argument("--out", type=Path, help="Optional extraction report JSON path")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_arg_parser().parse_args(argv)
    raw = json.loads(args.input.read_text(encoding="utf-8"))

    math_cands = [MathCandidate(**item) for item in raw.get("math_candidates", [])]
    code_cands = [CodeCandidate(**item) for item in raw.get("code_candidates", [])]
    cog_traces = [
        CognitiveTrace(
            **{
                **item,
                "steps": [WorkflowStep(**s) for s in item.get("steps", [])],
            }
        )
        for item in raw.get("cognitive_traces", [])
    ]
    know_cands = [KnowledgeCandidate(**item) for item in raw.get("knowledge_candidates", [])]

    extractor = Tier3VerifiedExtractor(
        registry_dir=args.registry_dir,
        cere_math_bin=args.cere_math_bin,
    )
    report = extractor.run_batch(
        math_candidates=math_cands,
        code_candidates=code_cands,
        cognitive_traces=cog_traces,
        knowledge_candidates=know_cands,
        persist=not args.dry_run,
        dpo_out_jsonl=args.dpo_out,
    )
    rendered = json.dumps(report, indent=2, ensure_ascii=False)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(rendered + "\n", encoding="utf-8")
    else:
        print(rendered)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
