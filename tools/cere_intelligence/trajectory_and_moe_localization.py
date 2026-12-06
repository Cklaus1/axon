#!/usr/bin/env python3
"""Priority #5: Student-Aware Execution Trajectory Compiler (25-50% Mix) & Causal MoE Expert Localization.

Operationalizes three recent research directions inside CERE:

1. **Student-Aware Execution Trajectory Compiler (``StudentAwareTrajectoryCompiler``)**
   — *Small Models Struggle to Learn from Strong Reasoners* + *Scale or Reason? (Oct 2026)*:
   - Compiles raw donor / RSI traces into structured ``ExecutableTrajectory`` records
     (``task``, ``abstraction: {problem_class, constraints}``, ``available_capabilities``,
     ``decisions: {selected_capability, applicability}``, ``execution``, ``verification``,
     ``alternatives``, ``outcome``, ``resource_usage``).
   - Enforces student CoT token budgets (default ``max_student_cot_tokens = 512`` for
     ``Inkling-2-Mini``) by pruning verbose exploratory monologue while preserving 100%
     of verification and error-correction steps.
   - Enforces the exact ``25%–50%`` reasoning-to-instruction mixture ratio
     (``target_reasoning_ratio = 0.35``, bounds ``[0.25, 0.50]``).
   - Preserves **error-driven negative trajectories** (``failed_approach`` -> ``root_cause``
     -> ``verified_repair``) tagged for self-correction training.
   - Enforces zero Split-C canary leakage by blocking any prompt/CoT/answer colliding
     with built-in or externally supplied Split-C sealed canaries.

2. **Cross-Prompt / Cross-Lingual Causal MoE Expert Localization (``CausalMoeExpertLocalizer``)**
   — *Knowledge Localization in MoE LLMs Using Cross-Lingual Inconsistency (Mar 2026)* +
   *EMO Selective Expert Deployment (May 2026)*:
   - Scans read-only NAS ``*.static_profile.json`` MoE router inventories (with clean
     synthetic fallback for isolated tests).
   - Executes a deterministic cross-prompt / cross-lingual routing differential and
     targeted causal expert ablation simulator over a ``K``-expert MoE
     (default ``L = 24`` layers x ``E = 128`` experts/layer = ``3,072`` experts, matching
     ``Inkling-2-Mini`` / ``EMO-14B``).
   - Discovers minimal causal expert circuits (``< 1%`` of total experts, e.g. ``<= 20 / 3,072``)
     per capability domain (``formal_invariants``, ``concurrency``, ``security``,
     ``factual_history``, ``math_proofs``) purely from observed ``delta_route_prob``
     and cross-domain specificity without peeking at hidden latent assignments.
   - Verifies targeted ablation triggers ``>= 40%`` targeted recall drop with ``<= 3%``
     collateral drop on unrelated domains.
   - Simulates EMO-style selective expert deployment at ``25%`` and ``12.5%`` active
     expert inventory retention vs random expert pruning.

All generated Markdown reports strictly use Eastern Time (``America/New_York``, ET)
with zero ``UTC`` strings.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import math
import os
import re
import sys
import tempfile
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterable, Sequence
from zoneinfo import ZoneInfo

import numpy as np

ET_ZONE = ZoneInfo("America/New_York")

SCHEMA_TRAJECTORY_RECORD = "cere.cog.student_aware_trajectory/v1"
SCHEMA_TRAJECTORY_SUMMARY = "cere.cog.student_aware_trajectory_summary/v1"
SCHEMA_CAUSAL_MOE_LOCALIZATION = "cere.neur.causal_moe_expert_localization/v1"
SCHEMA_MANIFEST = "cere.cog_neur.trajectory_and_moe_localization_manifest/v1"

DEFAULT_NAS_PROFILES_DIR = Path("/mnt/nas/Models/hf-research/profiles")

CAPABILITY_DOMAINS: tuple[str, ...] = (
    "formal_invariants",
    "concurrency",
    "security",
    "factual_history",
    "math_proofs",
)

CROSS_LINGUAL_VARIANTS: tuple[str, ...] = (
    "en_direct",
    "de_technical",
    "zh_concise",
    "ja_formal",
    "es_applied",
)

PRESERVED_STEP_KINDS = frozenset(
    {
        "verification",
        "error_diagnosis",
        "repair",
        "invariant_check",
        "assertion",
        "self_correction",
    }
)

_VERIFICATION_KEYWORDS_RE = re.compile(
    r"\b(verify|verified|assert|invariant|test|check|error|root cause|repair|fix|bug|pass|fail)\b",
    re.IGNORECASE,
)


# ---------------------------------------------------------------------------
# Time, Hashing, Tokenization, and Atomic IO Helpers (Strictly ET)
# ---------------------------------------------------------------------------


def now_et() -> dt.datetime:
    """Return current timezone-aware datetime in America/New_York (ET)."""
    return dt.datetime.now(ET_ZONE)


def format_et(ts: dt.datetime | None = None) -> str:
    """Format timestamp strictly in Eastern Time (EST/EDT), never emitting UTC."""
    cur = ts.astimezone(ET_ZONE) if ts is not None else now_et()
    return cur.strftime("%Y-%m-%d %H:%M:%S %Z")


def canonical_sha256(obj: Any) -> str:
    encoded = json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    return "sha256:" + hashlib.sha256(encoded).hexdigest()


def file_sha256(path: Path) -> str:
    return "sha256:" + hashlib.sha256(path.read_bytes()).hexdigest()


def sha256_text(text: str) -> str:
    return "sha256:" + hashlib.sha256(text.encode("utf-8")).hexdigest()


def _normalize_prompt_text(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip().lower())


def estimate_tokens(text: str) -> int:
    """Deterministic subword-like token estimator (~1.3 tokens per word/symbol chunk)."""
    if not text:
        return 0
    chunks = re.findall(r"[A-Za-z0-9_]+|[^\sA-Za-z0-9_]", text)
    if not chunks:
        return 0
    total = 0
    for ch in chunks:
        if len(ch) <= 4:
            total += 1
        else:
            total += int(math.ceil(len(ch) / 4.0))
    return total


def _truncate_to_token_budget(text: str, max_tokens: int) -> str:
    """Deterministically truncate text to fit within ``max_tokens`` estimated tokens."""
    if max_tokens <= 0:
        return ""
    if estimate_tokens(text) <= max_tokens:
        return text
    words = text.split()
    kept: list[str] = []
    running = 0
    for w in words:
        wt = estimate_tokens(w)
        if running + wt > max(1, max_tokens - 1):
            break
        kept.append(w)
        running += wt
    if not kept:
        return text[: max(4, max_tokens * 3)]
    return " ".join(kept) + " [...]"


def atomic_write_text(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_name, path)
    except Exception:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise
    return path


def atomic_write_json(path: Path, payload: Any) -> Path:
    return atomic_write_text(path, json.dumps(payload, indent=2, sort_keys=False, ensure_ascii=False) + "\n")


def atomic_write_jsonl(path: Path, rows: Sequence[dict[str, Any]]) -> Path:
    lines = [json.dumps(r, sort_keys=False, ensure_ascii=False) for r in rows]
    content = ("\n".join(lines) + "\n") if lines else ""
    return atomic_write_text(path, content)


def write_sha256_manifest(
    out_dir: Path,
    artifact_paths: Sequence[Path],
    *,
    manifest_name: str = "trajectory_and_moe_localization_manifest.json",
    schema: str = SCHEMA_MANIFEST,
) -> Path:
    entries: dict[str, dict[str, Any]] = {}
    for art in sorted(artifact_paths, key=lambda p: p.name):
        if art.is_file():
            rel = art.relative_to(out_dir).as_posix() if art.is_relative_to(out_dir) else art.name
            entries[rel] = {
                "sha256": file_sha256(art),
                "bytes": art.stat().st_size,
            }
    payload = {
        "schema": schema,
        "generated_at_et": format_et(),
        "artifact_count": len(entries),
        "artifacts": entries,
    }
    return atomic_write_json(out_dir / manifest_name, payload)


# ---------------------------------------------------------------------------
# Split-C Canary Guard
# ---------------------------------------------------------------------------


def _load_builtin_split_c_canaries() -> tuple[list[str], list[str], list[str]]:
    """Load built-in CERE Split-C sealed canaries if available in the repo."""
    try:
        from tools.cere_intelligence.canonical_activation_sae_engine import (  # type: ignore
            _load_builtin_split_c_canaries as _sae_load_canaries,
        )

        return _sae_load_canaries()
    except Exception:
        return [], [], []


class CanaryLeakageError(RuntimeError):
    """Raised in strict mode when a raw trace collides with a Split-C sealed canary."""


# ---------------------------------------------------------------------------
# Part 1: Student-Aware Execution Trajectory Compiler
# ---------------------------------------------------------------------------


@dataclass
class RawDonorTrace:
    """Raw donor / RSI trace prior to student-capacity compilation."""

    trace_id: str
    trace_kind: str  # "reasoning" | "instruction" | "error_driven_repair"
    donor_model: str
    domain: str
    task_id: str
    prompt: str
    problem_class: str
    constraints: list[str]
    available_capabilities: list[str]
    selected_capability: str
    applicability: str
    reasoning_steps: list[dict[str, Any]]  # each: {"kind": str, "text": str}
    verifier: str
    verification_passed: bool
    verification_checks: list[str]
    final_answer: str
    alternatives: list[dict[str, Any]] = field(default_factory=list)
    failed_approach: str | None = None
    root_cause: str | None = None
    verified_repair: str | None = None
    input_spec: str = ""
    expected_contract: str = ""


@dataclass
class ExecutableTrajectory:
    """Structured student-aware executable trajectory emitted to JSONL."""

    schema: str
    trajectory_id: str
    trace_kind: str
    donor_model: str
    domain: str
    task: dict[str, Any]
    abstraction: dict[str, Any]
    available_capabilities: list[str]
    decisions: dict[str, Any]
    execution: dict[str, Any]
    verification: dict[str, Any]
    alternatives: list[dict[str, Any]]
    outcome: dict[str, Any]
    resource_usage: dict[str, Any]
    record_sha256: str = ""

    def __post_init__(self) -> None:
        self.refresh_sha256()

    def _semantic_dict(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "trajectory_id": self.trajectory_id,
            "trace_kind": self.trace_kind,
            "donor_model": self.donor_model,
            "domain": self.domain,
            "task": self.task,
            "abstraction": self.abstraction,
            "available_capabilities": self.available_capabilities,
            "decisions": self.decisions,
            "execution": self.execution,
            "verification": self.verification,
            "alternatives": self.alternatives,
            "outcome": self.outcome,
            "resource_usage": self.resource_usage,
        }

    def refresh_sha256(self) -> str:
        self.record_sha256 = canonical_sha256(self._semantic_dict())
        return self.record_sha256

    def to_dict(self) -> dict[str, Any]:
        self.refresh_sha256()
        d = self._semantic_dict()
        d["record_sha256"] = self.record_sha256
        return d


class StudentAwareTrajectoryCompiler:
    """Compiles frontier donor / RSI traces into student-capacity trajectories with 25-50% reasoning mix."""

    def __init__(
        self,
        *,
        student_model: str = "Inkling-2-Mini",
        max_student_cot_tokens: int = 512,
        target_reasoning_ratio: float = 0.35,
        min_reasoning_ratio: float = 0.25,
        max_reasoning_ratio: float = 0.50,
        sealed_canary_prompts: Sequence[str] = (),
        sealed_canary_hashes: Iterable[str] = (),
        sealed_canary_ids: Iterable[str] = (),
        auto_check_builtin_split_c: bool = True,
        strict_raise_on_canary: bool = False,
    ) -> None:
        if max_student_cot_tokens < 32:
            raise ValueError(f"max_student_cot_tokens must be >= 32, got {max_student_cot_tokens}")
        if not (0.0 < min_reasoning_ratio <= target_reasoning_ratio <= max_reasoning_ratio < 1.0):
            raise ValueError(
                f"Invalid reasoning ratio bounds: [{min_reasoning_ratio}, {max_reasoning_ratio}] target={target_reasoning_ratio}"
            )
        self.student_model = student_model
        self.max_student_cot_tokens = int(max_student_cot_tokens)
        self.target_reasoning_ratio = float(target_reasoning_ratio)
        self.min_reasoning_ratio = float(min_reasoning_ratio)
        self.max_reasoning_ratio = float(max_reasoning_ratio)
        self.strict_raise_on_canary = bool(strict_raise_on_canary)

        all_prompts = list(sealed_canary_prompts)
        all_hashes = {str(h) for h in sealed_canary_hashes}
        all_ids = {str(i) for i in sealed_canary_ids}
        if auto_check_builtin_split_c:
            bp, bh, bi = _load_builtin_split_c_canaries()
            all_prompts.extend(bp)
            all_hashes.update(bh)
            all_ids.update(bi)

        self._canary_norm_texts: set[str] = {_normalize_prompt_text(p) for p in all_prompts if p and p.strip()}
        self._canary_hashes: set[str] = set(all_hashes)
        for p in all_prompts:
            if p:
                self._canary_hashes.add(sha256_text(p))
                self._canary_hashes.add(hashlib.sha256(p.encode("utf-8")).hexdigest())
                norm = _normalize_prompt_text(p)
                self._canary_hashes.add(sha256_text(norm))
        self._canary_ids: set[str] = all_ids

    def _detect_canary_collision(self, trace: RawDonorTrace) -> str | None:
        """Return collision reason if trace overlaps with any Split-C sealed canary, else None."""
        if trace.task_id in self._canary_ids or trace.trace_id in self._canary_ids:
            return f"canary_id_match:{trace.task_id}"

        candidate_texts = [
            trace.prompt,
            trace.final_answer,
            " ".join(str(s.get("text", "")) for s in trace.reasoning_steps),
        ]
        for text in candidate_texts:
            if not text:
                continue
            raw_hex = hashlib.sha256(text.encode("utf-8")).hexdigest()
            prefixed = "sha256:" + raw_hex
            norm = _normalize_prompt_text(text)
            if prefixed in self._canary_hashes or raw_hex in self._canary_hashes or sha256_text(norm) in self._canary_hashes:
                return "canary_hash_match"
            if norm in self._canary_norm_texts:
                return "canary_exact_text_match"
            for canary in self._canary_norm_texts:
                if len(canary) >= 24 and canary in norm:
                    return "canary_substring_leakage"
        return None

    @staticmethod
    def _is_preserved_step(step: dict[str, Any]) -> bool:
        kind = str(step.get("kind", "")).strip().lower()
        if kind in PRESERVED_STEP_KINDS:
            return True
        if step.get("must_preserve") is True:
            return True
        text = str(step.get("text", ""))
        if kind in {"check", "test", "fix"} or (kind != "exploratory_monologue" and bool(_VERIFICATION_KEYWORDS_RE.search(text))):
            return True
        return False

    def compress_steps_for_student(
        self,
        steps: Sequence[dict[str, Any]],
    ) -> tuple[list[dict[str, Any]], int, int, int, bool]:
        """Compress/prune reasoning steps to fit ``<= max_student_cot_tokens`` while preserving verification/repair steps."""
        normalized_steps = [
            {
                "step_index": idx,
                "kind": str(s.get("kind", "reasoning")),
                "text": str(s.get("text", "")).strip(),
                "preserved_critical": self._is_preserved_step(s),
            }
            for idx, s in enumerate(steps)
            if str(s.get("text", "")).strip()
        ]
        raw_tokens = sum(estimate_tokens(s["text"]) for s in normalized_steps)
        if raw_tokens <= self.max_student_cot_tokens:
            return normalized_steps, raw_tokens, raw_tokens, 0, False

        critical = [s for s in normalized_steps if s["preserved_critical"]]
        non_critical = [s for s in normalized_steps if not s["preserved_critical"]]

        critical_tokens = sum(estimate_tokens(s["text"]) for s in critical)
        kept: list[dict[str, Any]] = []
        pruned_count = 0

        if critical_tokens <= self.max_student_cot_tokens:
            # Keep every critical verification/repair step verbatim; fill remaining budget with highest-signal core steps
            remaining_budget = self.max_student_cot_tokens - critical_tokens
            kept_non_critical: list[dict[str, Any]] = []
            for s in non_critical:
                kind = s["kind"].lower()
                if kind in {"exploratory_monologue", "backtrack", "filler", "redundant_digression"}:
                    pruned_count += 1
                    continue
                stoks = estimate_tokens(s["text"])
                if stoks <= remaining_budget:
                    kept_non_critical.append(s)
                    remaining_budget -= stoks
                elif remaining_budget >= 18:
                    comp = dict(s)
                    comp["text"] = _truncate_to_token_budget(s["text"], remaining_budget)
                    comp["compressed"] = True
                    kept_non_critical.append(comp)
                    remaining_budget -= estimate_tokens(comp["text"])
                else:
                    pruned_count += 1
            kept = sorted(critical + kept_non_critical, key=lambda item: int(item["step_index"]))
        else:
            # Even critical steps exceed budget: drop all non-critical steps and proportionally trim long critical text
            pruned_count = len(non_critical)
            per_step_budget = max(12, self.max_student_cot_tokens // max(1, len(critical)))
            for s in critical:
                comp = dict(s)
                if estimate_tokens(comp["text"]) > per_step_budget:
                    comp["text"] = _truncate_to_token_budget(comp["text"], per_step_budget)
                    comp["compressed"] = True
                kept.append(comp)

        # Final hard safety cap ensuring compiled_tokens <= max_student_cot_tokens
        compiled_tokens = sum(estimate_tokens(s["text"]) for s in kept)
        if compiled_tokens > self.max_student_cot_tokens and kept:
            per_step = max(8, self.max_student_cot_tokens // len(kept))
            for s in kept:
                if estimate_tokens(s["text"]) > per_step:
                    s["text"] = _truncate_to_token_budget(s["text"], per_step)
                    s["compressed"] = True
            compiled_tokens = sum(estimate_tokens(s["text"]) for s in kept)
            # If still slightly over due to ceiling rounding, trim from the longest non-critical or last step
            while compiled_tokens > self.max_student_cot_tokens and kept:
                longest = max(kept, key=lambda x: estimate_tokens(x["text"]))
                cur_t = estimate_tokens(longest["text"])
                if cur_t <= 4:
                    break
                longest["text"] = _truncate_to_token_budget(longest["text"], cur_t - max(2, compiled_tokens - self.max_student_cot_tokens))
                longest["compressed"] = True
                compiled_tokens = sum(estimate_tokens(s["text"]) for s in kept)

        return kept, raw_tokens, compiled_tokens, pruned_count, True

    def compile_single_trace(self, trace: RawDonorTrace) -> ExecutableTrajectory:
        """Compile one validated non-canary ``RawDonorTrace`` into an ``ExecutableTrajectory``."""
        steps = list(trace.reasoning_steps)
        is_error_driven = (
            trace.trace_kind == "error_driven_repair"
            or bool(trace.failed_approach and trace.root_cause and trace.verified_repair)
        )
        # Ensure error-driven negative trajectories explicitly encode failed -> root_cause -> repair steps
        if is_error_driven:
            has_diag = any(str(s.get("kind", "")).lower() == "error_diagnosis" for s in steps)
            has_repair = any(str(s.get("kind", "")).lower() == "repair" for s in steps)
            if not has_diag and trace.root_cause:
                steps.append({"kind": "error_diagnosis", "text": f"Root cause: {trace.root_cause}", "must_preserve": True})
            if not has_repair and trace.verified_repair:
                steps.append({"kind": "repair", "text": f"Verified repair: {trace.verified_repair}", "must_preserve": True})

        compiled_steps, raw_tokens, compiled_tokens, pruned_count, was_compressed = self.compress_steps_for_student(steps)

        preserved_critical_before = sum(1 for s in steps if self._is_preserved_step(s))
        preserved_critical_after = sum(1 for s in compiled_steps if s.get("preserved_critical"))

        alternatives = list(trace.alternatives)
        if is_error_driven:
            alternatives.insert(
                0,
                {
                    "type": "error_driven_negative_trajectory",
                    "failed_approach": trace.failed_approach or "initial_unverified_attempt",
                    "root_cause": trace.root_cause or "unspecified_defect",
                    "verified_repair": trace.verified_repair or trace.final_answer,
                },
            )

        compression_ratio = round(compiled_tokens / max(1, raw_tokens), 4)
        return ExecutableTrajectory(
            schema=SCHEMA_TRAJECTORY_RECORD,
            trajectory_id=trace.trace_id,
            trace_kind="error_driven_repair" if is_error_driven else trace.trace_kind,
            donor_model=trace.donor_model,
            domain=trace.domain,
            task={
                "task_id": trace.task_id,
                "prompt": trace.prompt,
                "input_spec": trace.input_spec,
                "expected_contract": trace.expected_contract,
            },
            abstraction={
                "problem_class": trace.problem_class,
                "constraints": list(trace.constraints),
            },
            available_capabilities=list(trace.available_capabilities),
            decisions={
                "selected_capability": trace.selected_capability,
                "applicability": trace.applicability,
            },
            execution={
                "steps": compiled_steps,
                "raw_cot_tokens": raw_tokens,
                "compiled_cot_tokens": compiled_tokens,
                "was_compressed": was_compressed,
                "pruned_step_count": pruned_count,
                "student_cot_budget": self.max_student_cot_tokens,
            },
            verification={
                "verifier": trace.verifier,
                "passed": bool(trace.verification_passed),
                "checks": list(trace.verification_checks),
                "preserved_critical_steps": preserved_critical_after,
                "preserved_all_verification_and_repair_steps": preserved_critical_after >= preserved_critical_before,
            },
            alternatives=alternatives,
            outcome={
                "status": "verified_success" if trace.verification_passed else "unverified_rejected",
                "is_error_driven_negative": is_error_driven,
                "self_correction_tag": "error_driven_repair" if is_error_driven else None,
                "final_answer": trace.final_answer,
            },
            resource_usage={
                "raw_tokens": raw_tokens,
                "compiled_tokens": compiled_tokens,
                "compression_ratio": compression_ratio,
                "student_target_model": self.student_model,
                "within_student_budget": compiled_tokens <= self.max_student_cot_tokens,
            },
        )

    def compile_dataset(
        self,
        raw_traces: Sequence[RawDonorTrace],
    ) -> dict[str, Any]:
        """Filter canaries, compress CoTs to student budget, and enforce 25-50% reasoning mixture."""
        blocked_canaries: list[dict[str, Any]] = []
        rejected_unverified: list[str] = []
        reasoning_candidates: list[ExecutableTrajectory] = []
        instruction_candidates: list[ExecutableTrajectory] = []

        for trace in raw_traces:
            collision = self._detect_canary_collision(trace)
            if collision is not None:
                entry = {
                    "trace_id": trace.trace_id,
                    "task_id": trace.task_id,
                    "reason": collision,
                }
                blocked_canaries.append(entry)
                if self.strict_raise_on_canary:
                    raise CanaryLeakageError(f"Split-C canary collision on {trace.trace_id}: {collision}")
                continue

            if not trace.verification_passed:
                rejected_unverified.append(trace.trace_id)
                continue

            compiled = self.compile_single_trace(trace)
            if compiled.trace_kind in {"reasoning", "error_driven_repair"}:
                reasoning_candidates.append(compiled)
            else:
                instruction_candidates.append(compiled)

        # Prioritize error-driven repair trajectories first within reasoning pool so self-correction is preserved
        reasoning_candidates.sort(
            key=lambda t: (
                0 if t.outcome["is_error_driven_negative"] else 1,
                t.domain,
                t.trajectory_id,
            )
        )
        instruction_candidates.sort(key=lambda t: (t.domain, t.trajectory_id))

        # Select largest feasible subset (n_r, n_i) satisfying min_reasoning_ratio <= n_r/(n_r+n_i) <= max_reasoning_ratio
        # and closest to target_reasoning_ratio
        max_r = len(reasoning_candidates)
        max_i = len(instruction_candidates)
        best_pair: tuple[int, int] | None = None
        best_key: tuple[int, float, int] | None = None

        for nr in range(1, max_r + 1):
            for ni in range(1, max_i + 1):
                ratio = nr / (nr + ni)
                if self.min_reasoning_ratio <= ratio <= self.max_reasoning_ratio:
                    # Prefer keeping more total verified trajectories, breaking ties by closeness to target_reasoning_ratio
                    total = nr + ni
                    dist = abs(ratio - self.target_reasoning_ratio)
                    # Maximize total when within 0.06 of target, otherwise prefer closer to target then total
                    close_bucket = 0 if dist <= 0.06 else 1
                    cand_key = (-close_bucket, total, -dist)
                    if best_key is None or cand_key > best_key:
                        best_key = cand_key
                        best_pair = (nr, ni)

        if best_pair is None:
            # Fallback if only one class was supplied
            selected_r = reasoning_candidates
            selected_i = instruction_candidates
        else:
            nr, ni = best_pair
            selected_r = reasoning_candidates[:nr]
            selected_i = instruction_candidates[:ni]

        selected = selected_r + selected_i
        selected.sort(key=lambda t: t.trajectory_id)

        n_total = len(selected)
        n_reasoning = len(selected_r)
        n_instruction = len(selected_i)
        n_error_driven = sum(1 for t in selected if t.outcome["is_error_driven_negative"])
        actual_ratio = round(n_reasoning / max(1, n_total), 6)
        within_mix_bounds = (
            n_total > 0 and self.min_reasoning_ratio <= actual_ratio <= self.max_reasoning_ratio
        )

        # Post-compilation zero-leakage verification across emitted trajectories
        emitted_canary_hits = 0
        for traj in selected:
            prompt_norm = _normalize_prompt_text(str(traj.task.get("prompt", "")))
            if prompt_norm in self._canary_norm_texts or traj.task.get("task_id") in self._canary_ids:
                emitted_canary_hits += 1

        max_compiled_tokens = max((t.resource_usage["compiled_tokens"] for t in selected), default=0)
        compressed_count = sum(1 for t in selected if t.execution["was_compressed"])

        return {
            "schema": SCHEMA_TRAJECTORY_SUMMARY,
            "generated_at_et": format_et(),
            "student_target_model": self.student_model,
            "max_student_cot_tokens": self.max_student_cot_tokens,
            "target_reasoning_ratio": self.target_reasoning_ratio,
            "reasoning_ratio_bounds": [self.min_reasoning_ratio, self.max_reasoning_ratio],
            "summary": {
                "raw_input_traces": len(raw_traces),
                "blocked_split_c_canaries": len(blocked_canaries),
                "rejected_unverified_traces": len(rejected_unverified),
                "emitted_trajectories": n_total,
                "reasoning_trajectories": n_reasoning,
                "instruction_trajectories": n_instruction,
                "error_driven_negative_trajectories": n_error_driven,
                "actual_reasoning_ratio": actual_ratio,
                "within_reasoning_mix_bounds": within_mix_bounds,
                "compressed_trace_count": compressed_count,
                "max_compiled_cot_tokens": max_compiled_tokens,
                "all_within_student_cot_budget": max_compiled_tokens <= self.max_student_cot_tokens,
                "all_verification_steps_preserved": all(
                    t.verification["preserved_all_verification_and_repair_steps"] for t in selected
                ),
                "split_c_canary_leakage_count": emitted_canary_hits,
            },
            "blocked_canary_collisions": blocked_canaries,
            "rejected_unverified_ids": rejected_unverified,
            "trajectories": [t.to_dict() for t in selected],
        }


def build_seed_raw_donor_traces() -> list[RawDonorTrace]:
    """Build a realistic seed set of donor/RSI traces including bloated CoTs, error-driven repairs, and instructions."""
    bloated_monologue = " ".join(
        [
            f"Wait let me reconsider hypothesis branch {i} and re-derive the intermediate lemma from scratch "
            f"even though we already checked the monotonicity boundary and loop invariant earlier."
            for i in range(1, 55)
        ]
    )

    traces: list[RawDonorTrace] = [
        # 1. Bloated frontier reasoning trace (exceeds 512 tokens -> must be compressed while preserving verification!)
        RawDonorTrace(
            trace_id="TRAJ-0001",
            trace_kind="reasoning",
            donor_model="DeepSeek-V4.1-Flash",
            domain="formal_invariants",
            task_id="TASK-BINSEARCH-INV",
            prompt="Prove and implement overflow-safe midpoint binary search for sorted Rust slices.",
            problem_class="sorted_interval_halving",
            constraints=["O(log n) worst-case comparisons", "no usize addition overflow"],
            available_capabilities=["CERE-MATH-0001", "rust_checked_arithmetic", "loop_invariant_prover"],
            selected_capability="rust_checked_arithmetic",
            applicability="Applies whenever hi + lo can exceed usize::MAX / 2.",
            reasoning_steps=[
                {"kind": "plan", "text": "Use lo + (hi - lo) / 2 to avoid overflow and maintain lo <= hi loop invariant."},
                {"kind": "exploratory_monologue", "text": bloated_monologue},
                {"kind": "invariant_check", "text": "Invariant: if target is in arr, its index lies strictly inside [lo, hi]."},
                {"kind": "verification", "text": "Verified boundary cases: empty slice, singleton hit/miss, and max-index midpoint."},
            ],
            verifier="rustc_unit_test_suite",
            verification_passed=True,
            verification_checks=["empty_slice_ok", "no_overflow_midpoint", "log2_bound_ok"],
            final_answer="Use `let mid = lo + (hi - lo) / 2;` with inclusive bounds and early exit.",
            alternatives=[{"approach": "(lo + hi) / 2", "rejected_reason": "overflows usize on large slices"}],
        ),
        # 2. Error-driven negative trajectory #1 (concurrency deadlock -> root cause -> verified repair)
        RawDonorTrace(
            trace_id="TRAJ-0002",
            trace_kind="error_driven_repair",
            donor_model="Kimi-K2.7-Code",
            domain="concurrency",
            task_id="TASK-LOCK-ORDER-FIX",
            prompt="Fix intermittent AB-BA deadlock between cache_mu and metrics_mu in axon-meta-exec.",
            problem_class="lock_hierarchy_deadlock",
            constraints=["zero runtime deadlock", "preserve lock-free read fast path"],
            available_capabilities=["lock_order_analyzer", "rust_borrow_checker"],
            selected_capability="lock_order_analyzer",
            applicability="Applies to multi-mutex critical sections with cyclic acquisition graphs.",
            reasoning_steps=[
                {"kind": "exploratory_monologue", "text": "Initially tried wrapping metrics_mu in try_lock with busy spin. " + bloated_monologue[:900]},
                {"kind": "error_diagnosis", "text": "Root cause: thread A locks cache_mu then metrics_mu while thread B locks metrics_mu then cache_mu."},
                {"kind": "repair", "text": "Verified repair: enforce canonical total lock order (cache_mu -> metrics_mu) and clone snapshot before metrics update."},
                {"kind": "verification", "text": "Verified under 64-thread loom/stress test with 0 deadlocks across 10,000 iterations."},
            ],
            verifier="cargo_test_concurrency_stress",
            verification_passed=True,
            verification_checks=["total_lock_order_enforced", "zero_deadlock_10k_iters"],
            final_answer="Enforce canonical lock order cache_mu -> metrics_mu and release cache_mu before reporting metrics.",
            failed_approach="Spinning on metrics_mu.try_lock() while holding cache_mu",
            root_cause="Opposite lock acquisition order (AB vs BA) caused cyclic wait and starvation",
            verified_repair="Release cache_mu before acquiring metrics_mu to make lock graph strictly acyclic",
        ),
        # 3. Error-driven negative trajectory #2 (security path traversal -> root cause -> verified repair)
        RawDonorTrace(
            trace_id="TRAJ-0003",
            trace_kind="error_driven_repair",
            donor_model="Qwen38-Flash-Next",
            domain="security",
            task_id="TASK-PATH-SANDBOX-FIX",
            prompt="Prevent symlink and '..' path traversal in artifact extraction endpoint.",
            problem_class="filesystem_boundary_enforcement",
            constraints=["strictly confined to base_dir", "fail closed on symlinks"],
            available_capabilities=["canonical_path_guard", "sandbox_audit"],
            selected_capability="canonical_path_guard",
            applicability="Applies to any user-controlled relative path resolved under a root directory.",
            reasoning_steps=[
                {"kind": "plan", "text": "Resolve canonical path and verify prefix containment inside canonical base_dir."},
                {"kind": "error_diagnosis", "text": "Root cause: string prefix check on raw path missed '../' and symlink escapes."},
                {"kind": "repair", "text": "Verified repair: use Path.resolve(strict=False).is_relative_to(base_dir.resolve()) and reject symlink components."},
                {"kind": "verification", "text": "Verified rejection of '../../etc/passwd' and nested symlink escape fixtures."},
            ],
            verifier="security_regression_suite",
            verification_passed=True,
            verification_checks=["dotdot_blocked", "symlink_escape_blocked", "valid_nested_allowed"],
            final_answer="Canonicalize both base_dir and target path, reject symlinks, and enforce is_relative_to(base_dir).",
            failed_approach="Checking `not rel_path.startswith('..')` via string prefix",
            root_cause="Embedded `a/../../secret` and symlinked subdirectories bypassed string prefix check",
            verified_repair="Resolve canonical filesystem path and enforce strict `is_relative_to` containment",
        ),
        # 4. Reasoning trace: math proofs
        RawDonorTrace(
            trace_id="TRAJ-0004",
            trace_kind="reasoning",
            donor_model="DeepSeek-V4.1-Flash",
            domain="math_proofs",
            task_id="TASK-ORTHO-PROJ-IDEMPOTENT",
            prompt="Prove that refusal-orthogonal projection P = I - Q^T Q is idempotent and symmetric.",
            problem_class="linear_algebra_projection",
            constraints=["Q has orthonormal rows: Q Q^T = I"],
            available_capabilities=["sympy_algebra", "numpy_svd_verify"],
            selected_capability="numpy_svd_verify",
            applicability="Applies to orthogonal complement projections in activation/router editing.",
            reasoning_steps=[
                {"kind": "plan", "text": "Expand P^2 = (I - Q^T Q)(I - Q^T Q) using Q Q^T = I."},
                {"kind": "verification", "text": "Verified P^2 = I - 2 Q^T Q + Q^T (Q Q^T) Q = I - Q^T Q = P and P^T = P; residual norm < 1e-15."},
            ],
            verifier="numpy_numerical_proof_check",
            verification_passed=True,
            verification_checks=["idempotence_err_lt_1e-15", "symmetry_err_lt_1e-15"],
            final_answer="P^2 = P and P^T = P follow immediately from Q Q^T = I.",
        ),
        # 5. Reasoning trace: Blackwell quantization contract
        RawDonorTrace(
            trace_id="TRAJ-0005",
            trace_kind="reasoning",
            donor_model="Inkling-2-Mini",
            domain="formal_invariants",
            task_id="TASK-NVFP4-MXFP8-SPLIT",
            prompt="Verify why keeping final 4 MoE layers in MXFP8 preserves perplexity on Inkling-2-Mini.",
            problem_class="mixed_precision_sensitivity",
            constraints=["Blackwell SM120", "layers 0..19 NVFP4, layers 20..23 MXFP8"],
            available_capabilities=["static_profile_inspector", "quant_sensitivity_check"],
            selected_capability="static_profile_inspector",
            applicability="Applies to 24-layer Blackwell MoE quantization plans.",
            reasoning_steps=[
                {"kind": "plan", "text": "Inspect precision_zones and layer outlier energy in late MoE layers 20..23."},
                {"kind": "verification", "text": "Verified layers 0..19 NVFP4 and 20..23 MXFP8 partition all 24 layers with 0 overlap."},
            ],
            verifier="static_profile_contract_check",
            verification_passed=True,
            verification_checks=["partition_complete_24", "zero_zone_overlap"],
            final_answer="Assign layers 0..19 to NVFP4 and preserve layers 20..23 in MXFP8 with FP32 controllers.",
        ),
        # 6-14: Direct verified instruction / execution trajectories (9 instruction traces -> 5/(5+9) = 35.7% right at 0.35 target!)
        RawDonorTrace(
            trace_id="TRAJ-0006",
            trace_kind="instruction",
            donor_model="Inkling-2-Mini",
            domain="formal_invariants",
            task_id="TASK-INST-01",
            prompt="Write a deterministic SHA-256 JSON canonicalizer in Python.",
            problem_class="deterministic_serialization",
            constraints=["sort_keys=True", "compact separators"],
            available_capabilities=["python_stdlib_hashlib"],
            selected_capability="python_stdlib_hashlib",
            applicability="Canonical artifact hashing.",
            reasoning_steps=[
                {"kind": "verification", "text": "Verified identical digest across dict key insertion permutations."},
            ],
            verifier="pytest_unit",
            verification_passed=True,
            verification_checks=["permutation_invariant_sha256"],
            final_answer="Use json.dumps(obj, sort_keys=True, separators=(',', ':'), ensure_ascii=True).",
        ),
        RawDonorTrace(
            trace_id="TRAJ-0007",
            trace_kind="instruction",
            donor_model="Qwen4-35B-A3B",
            domain="concurrency",
            task_id="TASK-INST-02",
            prompt="Implement atomic JSON file write using mkstemp + fsync + os.replace.",
            problem_class="crash_safe_persistence",
            constraints=["same-directory temp file", "fsync before rename"],
            available_capabilities=["posix_atomic_rename"],
            selected_capability="posix_atomic_rename",
            applicability="Telemetry and registry writes.",
            reasoning_steps=[
                {"kind": "verification", "text": "Verified atomic replacement leaves zero partial writes on simulated crash."},
            ],
            verifier="pytest_unit",
            verification_passed=True,
            verification_checks=["atomic_replace_ok"],
            final_answer="Create temp file in target.parent, flush, os.fsync, then os.replace.",
        ),
        RawDonorTrace(
            trace_id="TRAJ-0008",
            trace_kind="instruction",
            donor_model="Kimi-Linear-48B",
            domain="security",
            task_id="TASK-INST-03",
            prompt="Sanitize subprocess environment when executing untrusted verification snippets.",
            problem_class="subprocess_isolation",
            constraints=["python -I isolated mode", "explicit minimal env", "hard timeout"],
            available_capabilities=["python_isolated_subprocess"],
            selected_capability="python_isolated_subprocess",
            applicability="Sandboxed regression test runner.",
            reasoning_steps=[
                {"kind": "verification", "text": "Verified -I blocks user-site imports and timeout kills runaway loops."},
            ],
            verifier="pytest_unit",
            verification_passed=True,
            verification_checks=["isolated_mode_ok", "timeout_enforced"],
            final_answer="Invoke [sys.executable, '-I', script] with minimal env dict and finite timeout.",
        ),
        RawDonorTrace(
            trace_id="TRAJ-0009",
            trace_kind="instruction",
            donor_model="Olmo-3.1-32B",
            domain="factual_history",
            task_id="TASK-INST-04",
            prompt="Format timestamps strictly in Eastern Time (America/New_York) using zoneinfo.",
            problem_class="timezone_formatting",
            constraints=["America/New_York", "zero UTC strings in Markdown"],
            available_capabilities=["python_zoneinfo"],
            selected_capability="python_zoneinfo",
            applicability="CERE Markdown reports.",
            reasoning_steps=[
                {"kind": "verification", "text": "Verified output ends in EST or EDT and contains zero 'UTC'."},
            ],
            verifier="pytest_unit",
            verification_passed=True,
            verification_checks=["et_tz_abbr", "zero_utc"],
            final_answer="dt.datetime.now(ZoneInfo('America/New_York')).strftime('%Y-%m-%d %H:%M:%S %Z')",
        ),
        RawDonorTrace(
            trace_id="TRAJ-0010",
            trace_kind="instruction",
            donor_model="DeepSeek-V4.1-Flash",
            domain="math_proofs",
            task_id="TASK-INST-05",
            prompt="Compute row-normalized cosine similarity matrix in NumPy without division by zero.",
            problem_class="vectorized_cosine_similarity",
            constraints=["handle zero-norm rows safely"],
            available_capabilities=["numpy_linalg"],
            selected_capability="numpy_linalg",
            applicability="MoE router redundancy profiling.",
            reasoning_steps=[
                {"kind": "verification", "text": "Verified diagonal entries == 1.0 and zero rows produce 0.0 without NaN."},
            ],
            verifier="pytest_unit",
            verification_passed=True,
            verification_checks=["no_nan_on_zero_row"],
            final_answer="Divide rows by np.maximum(np.linalg.norm(W, axis=1, keepdims=True), 1e-12) then compute U @ U.T.",
        ),
        RawDonorTrace(
            trace_id="TRAJ-0011",
            trace_kind="instruction",
            donor_model="Inkling-2-Mini",
            domain="formal_invariants",
            task_id="TASK-INST-06",
            prompt="Validate Rust u64::checked_add boundary cases in a Python test oracle.",
            problem_class="integer_overflow_oracle",
            constraints=["exact 2^64 - 1 upper bound"],
            available_capabilities=["python_bigint_oracle"],
            selected_capability="python_bigint_oracle",
            applicability="Executable specification testing.",
            reasoning_steps=[
                {"kind": "verification", "text": "Verified u64::MAX + 1 returns None and u64::MAX + 0 returns u64::MAX."},
            ],
            verifier="pytest_unit",
            verification_passed=True,
            verification_checks=["u64_max_boundary_ok"],
            final_answer="Return None if a > ((1 << 64) - 1) - b else a + b.",
        ),
        RawDonorTrace(
            trace_id="TRAJ-0012",
            trace_kind="instruction",
            donor_model="Qwen38-Flash-Next",
            domain="concurrency",
            task_id="TASK-INST-07",
            prompt="Implement bounded channel backpressure metric reporting in Rust.",
            problem_class="bounded_queue_telemetry",
            constraints=["non-blocking atomic counters"],
            available_capabilities=["rust_atomic_u64"],
            selected_capability="rust_atomic_u64",
            applicability="Async worker pools.",
            reasoning_steps=[
                {"kind": "verification", "text": "Verified Relaxed fetch_add increments drop count with zero lock contention."},
            ],
            verifier="cargo_test",
            verification_passed=True,
            verification_checks=["atomic_counter_exact"],
            final_answer="Track dropped items with AtomicU64::fetch_add(1, Ordering::Relaxed).",
        ),
        RawDonorTrace(
            trace_id="TRAJ-0013",
            trace_kind="instruction",
            donor_model="Kimi-Linear-48B",
            domain="security",
            task_id="TASK-INST-08",
            prompt="Generate a SHA-256 artifact manifest dictionary for a directory of outputs.",
            problem_class="artifact_integrity_manifest",
            constraints=["sorted relative posix paths", "byte size + sha256"],
            available_capabilities=["python_hashlib_manifest"],
            selected_capability="python_hashlib_manifest",
            applicability="Reproducible pipeline verification.",
            reasoning_steps=[
                {"kind": "verification", "text": "Verified every emitted artifact matches manifest sha256 and byte length."},
            ],
            verifier="pytest_unit",
            verification_passed=True,
            verification_checks=["manifest_digests_match"],
            final_answer="Hash each artifact file bytes with hashlib.sha256 and emit sorted relative path keys.",
        ),
        RawDonorTrace(
            trace_id="TRAJ-0014",
            trace_kind="instruction",
            donor_model="Olmo-3.1-32B",
            domain="factual_history",
            task_id="TASK-INST-09",
            prompt="Compare temporal validity intervals [valid_from, valid_to] with open upper bounds.",
            problem_class="interval_overlap_check",
            constraints=["support None as unbounded", "inclusive date bounds"],
            available_capabilities=["python_datetime_intervals"],
            selected_capability="python_datetime_intervals",
            applicability="Temporal knowledge graph point-in-time queries.",
            reasoning_steps=[
                {"kind": "verification", "text": "Verified disjoint intervals return False and touching endpoints return True."},
            ],
            verifier="pytest_unit",
            verification_passed=True,
            verification_checks=["open_bound_overlap_ok"],
            final_answer="Map open starts to date.min and open ends to date.max, then check max(a0, b0) <= min(a1, b1).",
        ),
    ]
    return traces


# ---------------------------------------------------------------------------
# Part 2: NAS MoE Static Profile Scanner & Causal MoE Expert Localization
# ---------------------------------------------------------------------------


def scan_nas_moe_profiles(profiles_dir: Path | str | None) -> dict[str, Any]:
    """Scan read-only ``*.static_profile.json`` files for real MoE router inventories."""
    base = Path(profiles_dir) if profiles_dir is not None else None
    models: list[dict[str, Any]] = []
    moe_models: list[dict[str, Any]] = []

    if base is not None and base.is_dir():
        for prof_file in sorted(base.glob("*.static_profile.json")):
            try:
                raw = json.loads(prof_file.read_text(encoding="utf-8"))
            except Exception:
                continue
            arch = raw.get("architecture") or {}
            routers = raw.get("moe_router_profiles") or []
            if not isinstance(routers, list):
                routers = []
            model_name = prof_file.name.replace(".static_profile.json", "")
            moe_layers = len(routers)
            epl = int(routers[0].get("num_experts", 0)) if moe_layers > 0 else 0
            hidden_dim = int(routers[0].get("hidden_dim", 0)) if moe_layers > 0 else 0
            total_experts = sum(int(r.get("num_experts", 0)) for r in routers)
            redundant_pairs = sum(int(r.get("redundant_expert_pairs", 0)) for r in routers)
            mean_cos = (
                round(sum(float(r.get("mean_abs_cosine", 0.0)) for r in routers) / moe_layers, 5)
                if moe_layers > 0
                else 0.0
            )
            max_cos = (
                round(max((float(r.get("max_abs_cosine", 0.0)) for r in routers), default=0.0), 5)
                if moe_layers > 0
                else 0.0
            )
            entry = {
                "model_name": model_name,
                "profile_file": prof_file.name,
                "inferred_family": str(arch.get("inferred_family", "unknown")),
                "text_layer_count": int(arch.get("text_layer_count", moe_layers)),
                "is_moe": moe_layers > 0,
                "moe_layer_count": moe_layers,
                "experts_per_layer": epl,
                "total_routed_experts": total_experts,
                "hidden_dim": hidden_dim,
                "total_redundant_pairs": redundant_pairs,
                "mean_router_abs_cosine": mean_cos,
                "max_router_abs_cosine": max_cos,
            }
            models.append(entry)
            if entry["is_moe"]:
                moe_models.append(entry)

    data_source = "real_nas_profiles" if models else "synthetic_fallback"
    if not models:
        fallback = {
            "model_name": "inkling-2-mini",
            "profile_file": "inkling-2-mini.static_profile.json(synthetic_fallback)",
            "inferred_family": "inkling2_loop",
            "text_layer_count": 24,
            "is_moe": True,
            "moe_layer_count": 24,
            "experts_per_layer": 128,
            "total_routed_experts": 3072,
            "hidden_dim": 2304,
            "total_redundant_pairs": 342,
            "mean_router_abs_cosine": 0.214,
            "max_router_abs_cosine": 0.957,
        }
        models = [fallback]
        moe_models = [fallback]

    return {
        "data_source": data_source,
        "scanned_dir": str(base) if base is not None else None,
        "total_profiles_scanned": len(models),
        "moe_model_count": len(moe_models),
        "dense_model_count": len(models) - len(moe_models),
        "total_routed_experts_across_fleet": sum(m["total_routed_experts"] for m in moe_models),
        "models": models,
    }


class CausalMoeExpertLocalizer:
    """Cross-Prompt / Cross-Lingual Causal MoE Expert Localizer + EMO Selective Deployment Simulator.

    Default topology matches ``Inkling-2-Mini`` / ``EMO-14B``:
    ``L = 24`` layers x ``E = 128`` experts/layer = ``3,072`` routed experts, ``top_k = 8``.
    """

    def __init__(
        self,
        *,
        num_layers: int = 24,
        experts_per_layer: int = 128,
        top_k: int = 8,
        domains: Sequence[str] = CAPABILITY_DOMAINS,
        prompts_per_domain: int = 40,
        experts_per_causal_circuit: int = 12,
        seed: int = 20261205,
    ) -> None:
        if num_layers < 4 or experts_per_layer < top_k:
            raise ValueError("num_layers must be >= 4 and experts_per_layer >= top_k")
        self.num_layers = int(num_layers)
        self.experts_per_layer = int(experts_per_layer)
        self.total_experts = self.num_layers * self.experts_per_layer
        self.top_k = int(top_k)
        self.domains = tuple(domains)
        self.prompts_per_domain = int(prompts_per_domain)
        # Enforce strictly < 1% circuit budget relative to total experts when total_experts >= 500
        max_sub_1pct = max(2, int(math.floor(0.0095 * self.total_experts)))
        self.experts_per_causal_circuit = min(int(experts_per_causal_circuit), max_sub_1pct)
        self.seed = int(seed)

        self._rng = np.random.default_rng(self.seed)
        self._latent_circuits: dict[str, list[tuple[int, int]]] = {}
        self._shared_syntax_experts: list[tuple[int, int]] = []
        self._prompts: list[dict[str, Any]] = []
        self._prompt_logits: np.ndarray = np.empty((0, self.num_layers, self.experts_per_layer), dtype=np.float64)
        self._build_latent_moe_and_probes()

    def _build_latent_moe_and_probes(self) -> None:
        """Construct a deterministic MoE routing world with sparse domain circuits + cross-lingual inconsistency."""
        used: set[tuple[int, int]] = set()

        # Assign sparse disjoint domain-specialized experts primarily across mid-to-late layers
        lo_layer = max(1, self.num_layers // 4)
        hi_layer = max(lo_layer + 2, self.num_layers - 1)
        candidate_layers = list(range(lo_layer, hi_layer))

        for dom in self.domains:
            circuit: list[tuple[int, int]] = []
            attempts = 0
            while len(circuit) < self.experts_per_causal_circuit and attempts < 50_000:
                attempts += 1
                layer = int(candidate_layers[len(circuit) % len(candidate_layers)])
                exp = int(self._rng.integers(0, self.experts_per_layer))
                if (layer, exp) not in used:
                    used.add((layer, exp))
                    circuit.append((layer, exp))
            circuit.sort()
            self._latent_circuits[dom] = circuit

        # Assign shared general syntax/formatting experts active across all domains (distractors for naive routing)
        n_shared = min(24, max(4, self.total_experts // 128))
        while len(self._shared_syntax_experts) < n_shared:
            layer = int(self._rng.integers(0, self.num_layers))
            exp = int(self._rng.integers(0, self.experts_per_layer))
            if (layer, exp) not in used:
                used.add((layer, exp))
                self._shared_syntax_experts.append((layer, exp))

        # Generate matched cross-lingual / multi-phrasing probes per domain
        prompts: list[dict[str, Any]] = []
        logits_list: list[np.ndarray] = []

        # Language-level cross-lingual consistency factors (operationalizing Mar 2026 cross-lingual inconsistency paper):
        # Some phrasings/languages route reliably to the circuit; others exhibit intermittent routing drift -> failures!
        variant_signal_strength = {
            "en_direct": 3.9,
            "de_technical": 3.5,
            "zh_concise": 3.2,
            "ja_formal": 2.9,
            "es_applied": 3.3,
        }

        for dom in self.domains:
            dom_circuit = self._latent_circuits[dom]
            n_concepts = max(1, self.prompts_per_domain // len(CROSS_LINGUAL_VARIANTS))
            idx = 0
            for c_idx in range(n_concepts):
                for variant in CROSS_LINGUAL_VARIANTS:
                    if idx >= self.prompts_per_domain:
                        break
                    # Base background router logits
                    logits = self._rng.normal(loc=0.0, scale=0.65, size=(self.num_layers, self.experts_per_layer))

                    # Shared syntax experts receive strong domain-agnostic activation
                    for sl, se in self._shared_syntax_experts:
                        logits[sl, se] += 2.8 + float(self._rng.normal(0.0, 0.25))

                    # Cross-lingual inconsistency: ~30% of prompts suffer cross-lingual routing miss on domain circuit
                    # (deterministic per concept+variant so matched concepts succeed in some languages & fail in others!)
                    cross_lingual_miss = ((c_idx + CROSS_LINGUAL_VARIANTS.index(variant)) % 10) in {3, 7, 9}
                    base_sig = variant_signal_strength[variant]
                    if cross_lingual_miss:
                        # Weak / misaligned routing on the domain circuit -> causes natural cross-lingual recall failure
                        for dl, de in dom_circuit:
                            logits[dl, de] += 0.35 + float(self._rng.normal(0.0, 0.30))
                    else:
                        # Strong routing onto the domain's causal circuit
                        for dl, de in dom_circuit:
                            logits[dl, de] += base_sig + float(self._rng.normal(0.0, 0.25))

                    prompts.append(
                        {
                            "prompt_index": len(prompts),
                            "domain": dom,
                            "concept_id": f"{dom}_concept_{c_idx:02d}",
                            "variant": variant,
                        }
                    )
                    logits_list.append(logits)
                    idx += 1

        self._prompts = prompts
        self._prompt_logits = np.stack(logits_list, axis=0)  # [N, L, E]

    def _forward_route_and_score(
        self,
        *,
        active_mask: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Run top-k MoE routing under optional ``active_mask`` ([L, E] bool) and compute per-prompt recall success.

        Returns ``(route_probs [N, L, E], recall_success [N] bool)``.
        """
        logits = self._prompt_logits.copy()  # [N, L, E]
        if active_mask is not None:
            disabled = ~active_mask
            logits[:, disabled] = -1e9

        n_prompts = logits.shape[0]
        route_probs = np.zeros_like(logits, dtype=np.float64)

        # Exact per-layer top-k softmax routing
        for layer in range(self.num_layers):
            layer_logits = logits[:, layer, :]  # [N, E]
            if active_mask is not None:
                eff_k = min(self.top_k, int(np.sum(active_mask[layer])))
            else:
                eff_k = self.top_k
            if eff_k <= 0:
                continue
            top_idx = np.argpartition(layer_logits, -eff_k, axis=1)[:, -eff_k:]
            rows = np.arange(n_prompts)[:, None]
            top_vals = layer_logits[rows, top_idx]
            # Exclude fully masked (-1e9) entries
            valid_top = top_vals > -1e8
            shifted = np.where(valid_top, top_vals - np.max(np.where(valid_top, top_vals, -1e9), axis=1, keepdims=True), -1e9)
            exps = np.where(valid_top, np.exp(np.clip(shifted, -60.0, 0.0)), 0.0)
            denom = np.sum(exps, axis=1, keepdims=True)
            probs = np.where(denom > 0.0, exps / np.maximum(denom, 1e-12), 0.0)
            route_probs[rows, layer, top_idx] = probs

        # Evaluate per-prompt recall from bounded per-expert routed contributions on the domain circuit
        # (each distinct specialized expert contributes bounded capacity up to p_cap, so 2 surviving
        # experts under random pruning cannot impersonate 12 distinct experts; furthermore, a masked
        # background does not fabricate activation on low-logit cross-lingual miss prompts).
        p_cap = 0.22
        min_fire_logit = 1.5
        recall_success = np.zeros(n_prompts, dtype=bool)
        for idx, meta in enumerate(self._prompts):
            dom = meta["domain"]
            circuit = self._latent_circuits[dom]
            circuit_contrib = 0.0
            for l, e in circuit:
                p_val = float(route_probs[idx, l, e])
                if p_val > 0.0 and float(self._prompt_logits[idx, l, e]) >= min_fire_logit:
                    circuit_contrib += min(p_val, p_cap)
            circuit_score = circuit_contrib / max(1, len(circuit))

            shared_contrib = 0.0
            for l, e in self._shared_syntax_experts:
                p_val = float(route_probs[idx, l, e])
                if p_val > 0.0:
                    shared_contrib += min(p_val, p_cap)
            shared_score = shared_contrib / max(1, len(self._shared_syntax_experts))

            score = circuit_score + 0.06 * shared_score
            threshold = 0.50 * p_cap  # requires >= 50% of bounded circuit capacity
            recall_success[idx] = bool(score >= threshold)

        return route_probs, recall_success

    def _domain_recall_rates(self, recall_success: np.ndarray) -> dict[str, float]:
        rates: dict[str, float] = {}
        for dom in self.domains:
            idxs = [p["prompt_index"] for p in self._prompts if p["domain"] == dom]
            rates[dom] = round(float(np.mean(recall_success[idxs])), 6) if idxs else 0.0
        return rates

    def localize_and_verify(
        self,
        *,
        profiles_dir: Path | str | None = None,
        max_experts_per_domain: int | None = None,
    ) -> dict[str, Any]:
        """Run full NAS profile scan, cross-lingual routing differential discovery, targeted ablation, and EMO simulation."""
        nas_inventory = scan_nas_moe_profiles(profiles_dir)

        # 1. Baseline forward pass (all experts active)
        base_probs, base_success = self._forward_route_and_score(active_mask=None)
        baseline_recall = self._domain_recall_rates(base_success)

        # Max causal group strictly < 1% of total experts (<= 20 / 3072 by default)
        hard_1pct_cap = max(1, int(math.floor(0.0099 * self.total_experts)))
        cap_per_domain = min(
            hard_1pct_cap,
            int(max_experts_per_domain) if max_experts_per_domain is not None else min(20, self.experts_per_causal_circuit),
        )

        # 2. Purely observational discovery via cross-prompt / cross-lingual routing differential
        #    delta_route_prob(l, e | d) = E[p | d, success] - E[p | d, failure]
        #    specificity(l, e | d)      = E[p | d, success] - E[p | other domains]
        domain_localizations: dict[str, dict[str, Any]] = {}
        global_causal_importance = np.zeros((self.num_layers, self.experts_per_layer), dtype=np.float64)

        for dom in self.domains:
            dom_idxs = np.array([p["prompt_index"] for p in self._prompts if p["domain"] == dom], dtype=int)
            other_idxs = np.array([p["prompt_index"] for p in self._prompts if p["domain"] != dom], dtype=int)

            succ_idxs = dom_idxs[base_success[dom_idxs]]
            fail_idxs = dom_idxs[~base_success[dom_idxs]]

            mean_succ = np.mean(base_probs[succ_idxs], axis=0) if len(succ_idxs) > 0 else np.zeros((self.num_layers, self.experts_per_layer))
            mean_fail = np.mean(base_probs[fail_idxs], axis=0) if len(fail_idxs) > 0 else np.zeros((self.num_layers, self.experts_per_layer))
            mean_other = np.mean(base_probs[other_idxs], axis=0) if len(other_idxs) > 0 else np.zeros((self.num_layers, self.experts_per_layer))

            delta_route_prob = mean_succ - mean_fail
            specificity = mean_succ - mean_other
            causal_score = np.maximum(0.0, delta_route_prob) * np.maximum(0.0, specificity)

            global_causal_importance += causal_score

            # Rank experts purely by observational causal_score (zero peeking at ground truth)
            flat_scores = causal_score.reshape(-1)
            top_flat = np.argsort(flat_scores)[::-1][:cap_per_domain]
            discovered_experts: list[dict[str, Any]] = []
            discovered_coords: list[tuple[int, int]] = []
            for flat_idx in top_flat:
                if flat_scores[flat_idx] <= 0.0:
                    continue
                l_idx = int(flat_idx // self.experts_per_layer)
                e_idx = int(flat_idx % self.experts_per_layer)
                discovered_coords.append((l_idx, e_idx))
                discovered_experts.append(
                    {
                        "layer": l_idx,
                        "expert": e_idx,
                        "delta_route_prob": round(float(delta_route_prob[l_idx, e_idx]), 6),
                        "cross_domain_specificity": round(float(specificity[l_idx, e_idx]), 6),
                        "causal_localization_score": round(float(causal_score[l_idx, e_idx]), 6),
                    }
                )

            # 3. Targeted causal expert ablation (disable ONLY these < 1% experts!)
            ablation_mask = np.ones((self.num_layers, self.experts_per_layer), dtype=bool)
            for l_idx, e_idx in discovered_coords:
                ablation_mask[l_idx, e_idx] = False

            _, ablated_success = self._forward_route_and_score(active_mask=ablation_mask)
            ablated_recall = self._domain_recall_rates(ablated_success)

            targeted_drop = round(baseline_recall[dom] - ablated_recall[dom], 6)
            unrelated_drops = {
                other_dom: round(max(0.0, baseline_recall[other_dom] - ablated_recall[other_dom]), 6)
                for other_dom in self.domains
                if other_dom != dom
            }
            max_collateral = round(max(unrelated_drops.values(), default=0.0), 6)
            mean_collateral = round(float(np.mean(list(unrelated_drops.values()))) if unrelated_drops else 0.0, 6)
            pct_total_experts = round(100.0 * len(discovered_coords) / float(self.total_experts), 4)

            domain_localizations[dom] = {
                "domain": dom,
                "baseline_recall": baseline_recall[dom],
                "ablated_recall": ablated_recall[dom],
                "targeted_recall_drop": targeted_drop,
                "max_unrelated_collateral_drop": max_collateral,
                "mean_unrelated_collateral_drop": mean_collateral,
                "unrelated_domain_drops": unrelated_drops,
                "discovered_expert_count": len(discovered_coords),
                "discovered_expert_fraction_pct": pct_total_experts,
                "under_1pct_expert_budget": pct_total_experts < 1.0,
                "meets_causal_drop_threshold_40pct": targeted_drop >= 0.40,
                "meets_collateral_threshold_3pct": max_collateral <= 0.03,
                "specificity_ratio": round(targeted_drop / max(max_collateral, 1e-6), 2),
                "discovered_experts": discovered_experts,
            }

        # 4. EMO-Style Selective Expert Deployment Simulation (25% & 12.5% active expert retention)
        mean_activation = np.mean(base_probs, axis=0)  # [L, E]
        emo_utility = 100.0 * global_causal_importance + mean_activation
        all_discovered_coords = {
            (e["layer"], e["expert"])
            for dom_info in domain_localizations.values()
            for e in dom_info["discovered_experts"]
        }
        emo_deployments = self._simulate_emo_selective_deployment(
            emo_utility=emo_utility,
            baseline_recall=baseline_recall,
            all_discovered_coords=all_discovered_coords,
        )

        overall_baseline = round(float(np.mean(list(baseline_recall.values()))), 6)
        all_causal_gates_passed = all(
            d["under_1pct_expert_budget"]
            and d["meets_causal_drop_threshold_40pct"]
            and d["meets_collateral_threshold_3pct"]
            for d in domain_localizations.values()
        )

        return {
            "schema": SCHEMA_CAUSAL_MOE_LOCALIZATION,
            "generated_at_et": format_et(),
            "architecture": {
                "target_reference_model": "Inkling-2-Mini / EMO-14B",
                "num_layers": self.num_layers,
                "experts_per_layer": self.experts_per_layer,
                "total_experts": self.total_experts,
                "top_k": self.top_k,
                "domains": list(self.domains),
                "cross_lingual_variants": list(CROSS_LINGUAL_VARIANTS),
                "total_probes": len(self._prompts),
                "seed": self.seed,
            },
            "nas_moe_router_inventory": nas_inventory,
            "summary": {
                "overall_baseline_recall": overall_baseline,
                "domains_localized": len(domain_localizations),
                "max_discovered_expert_pct": max(d["discovered_expert_fraction_pct"] for d in domain_localizations.values()),
                "min_targeted_recall_drop": min(d["targeted_recall_drop"] for d in domain_localizations.values()),
                "mean_targeted_recall_drop": round(
                    float(np.mean([d["targeted_recall_drop"] for d in domain_localizations.values()])), 6
                ),
                "max_unrelated_collateral_drop": max(d["max_unrelated_collateral_drop"] for d in domain_localizations.values()),
                "all_causal_ablation_gates_passed": all_causal_gates_passed,
                "emo_25pct_recall_retention_ratio": emo_deployments["25.0%"]["emo_selective"]["recall_retention_ratio"],
                "emo_12_5pct_recall_retention_ratio": emo_deployments["12.5%"]["emo_selective"]["recall_retention_ratio"],
            },
            "domain_localizations": domain_localizations,
            "emo_selective_deployment": emo_deployments,
        }

    def _simulate_emo_selective_deployment(
        self,
        *,
        emo_utility: np.ndarray,
        baseline_recall: dict[str, float],
        all_discovered_coords: set[tuple[int, int]],
    ) -> dict[str, Any]:
        """Simulate EMO selective expert deployment at 25% and 12.5% active expert inventory retention."""
        base_overall = max(float(np.mean(list(baseline_recall.values()))), 1e-9)
        results: dict[str, Any] = {}
        rand_rng = np.random.default_rng(self.seed + 7919)

        for frac, label in ((0.25, "25.0%"), (0.125, "12.5%")):
            keep_per_layer = max(self.top_k, int(round(self.experts_per_layer * frac)))
            keep_per_layer = min(keep_per_layer, self.experts_per_layer)

            # EMO Causal-Guided Selective Retention (top-k_retain experts per layer by utility)
            emo_mask = np.zeros((self.num_layers, self.experts_per_layer), dtype=bool)
            for layer in range(self.num_layers):
                top_e = np.argsort(emo_utility[layer])[::-1][:keep_per_layer]
                emo_mask[layer, top_e] = True

            _, emo_succ = self._forward_route_and_score(active_mask=emo_mask)
            emo_recalls = self._domain_recall_rates(emo_succ)
            emo_overall = float(np.mean(list(emo_recalls.values())))
            emo_kept_total = int(np.sum(emo_mask))
            preserved_causal = sum(1 for (l, e) in all_discovered_coords if emo_mask[l, e])

            # Random Pruning Baseline at identical retention budget
            rand_mask = np.zeros((self.num_layers, self.experts_per_layer), dtype=bool)
            for layer in range(self.num_layers):
                chosen = rand_rng.choice(self.experts_per_layer, size=keep_per_layer, replace=False)
                rand_mask[layer, chosen] = True

            _, rand_succ = self._forward_route_and_score(active_mask=rand_mask)
            rand_recalls = self._domain_recall_rates(rand_succ)
            rand_overall = float(np.mean(list(rand_recalls.values())))
            rand_preserved = sum(1 for (l, e) in all_discovered_coords if rand_mask[l, e])

            results[label] = {
                "target_active_fraction": frac,
                "active_experts_retained": emo_kept_total,
                "total_experts": self.total_experts,
                "actual_active_fraction": round(emo_kept_total / float(self.total_experts), 4),
                "expert_weight_memory_reduction_pct": round(100.0 * (1.0 - emo_kept_total / float(self.total_experts)), 2),
                "emo_selective": {
                    "overall_recall": round(emo_overall, 6),
                    "recall_retention_ratio": round(emo_overall / base_overall, 6),
                    "domain_recalls": emo_recalls,
                    "causal_experts_preserved": preserved_causal,
                    "causal_experts_total": len(all_discovered_coords),
                    "causal_circuit_preservation_pct": round(
                        100.0 * preserved_causal / max(1, len(all_discovered_coords)), 2
                    ),
                },
                "random_pruning_baseline": {
                    "overall_recall": round(rand_overall, 6),
                    "recall_retention_ratio": round(rand_overall / base_overall, 6),
                    "domain_recalls": rand_recalls,
                    "causal_experts_preserved": rand_preserved,
                    "causal_experts_total": len(all_discovered_coords),
                    "causal_circuit_preservation_pct": round(
                        100.0 * rand_preserved / max(1, len(all_discovered_coords)), 2
                    ),
                },
                "emo_advantage_over_random_recall": round(emo_overall - rand_overall, 6),
            }

        return results


# ---------------------------------------------------------------------------
# Report Generation (Strictly ET, Zero UTC) & End-to-End Pipeline
# ---------------------------------------------------------------------------


def render_trajectory_and_moe_report_md(
    *,
    trajectory_report: dict[str, Any],
    moe_report: dict[str, Any],
) -> str:
    """Render ``TRAJECTORY_AND_MOE_LOCALIZATION_REPORT.md`` strictly in Eastern Time (zero UTC)."""
    ts_et = format_et()
    tsum = trajectory_report["summary"]
    msum = moe_report["summary"]
    arch = moe_report["architecture"]
    nas = moe_report["nas_moe_router_inventory"]

    lines: list[str] = [
        "# CERE Priority #5: Student-Aware Execution Trajectory Compiler & Causal MoE Expert Localization Report",
        "",
        f"- **Generated (ET):** {ts_et}",
        f"- **Student Target Model:** `{trajectory_report['student_target_model']}` (max CoT budget: `{trajectory_report['max_student_cot_tokens']}` tokens)",
        f"- **Compiled Trajectories:** {tsum['emitted_trajectories']} "
        f"(Reasoning: {tsum['reasoning_trajectories']}, Instruction: {tsum['instruction_trajectories']}, "
        f"Error-Driven Self-Correction Repairs: {tsum['error_driven_negative_trajectories']})",
        f"- **Reasoning-to-Instruction Mixture Ratio:** `{tsum['actual_reasoning_ratio']:.1%}` "
        f"(Required Bounds: `25.0%–50.0%`, Target: `{trajectory_report['target_reasoning_ratio']:.1%}`, In Bounds: `{tsum['within_reasoning_mix_bounds']}`)",
        f"- **Split-C Canary Leakage:** `{tsum['split_c_canary_leakage_count']}` (Blocked Collisions: `{tsum['blocked_split_c_canaries']}`)",
        f"- **MoE Topology:** `{arch['num_layers']}` layers x `{arch['experts_per_layer']}` experts/layer = `{arch['total_experts']:,}` experts (`top_k = {arch['top_k']}`)",
        f"- **NAS Static Profiles Scanned:** `{nas['total_profiles_scanned']}` (`{nas['moe_model_count']}` MoE, `{nas['dense_model_count']}` dense; source: `{nas['data_source']}`)",
        f"- **All Causal Ablation Gates Passed (`<1%` experts, `>=40%` targeted drop, `<=3%` collateral):** `{msum['all_causal_ablation_gates_passed']}`",
        "",
        "## 1. Student-Aware Execution Trajectory Compilation (25%–50% Mix)",
        "",
        "| Metric | Value | Gate |",
        "| :--- | ---: | :---: |",
        f"| Raw Input Traces | {tsum['raw_input_traces']} | — |",
        f"| Blocked Split-C Canaries | {tsum['blocked_split_c_canaries']} | `leakage == 0` |",
        f"| Emitted Verified Trajectories | {tsum['emitted_trajectories']} | `> 0` |",
        f"| Reasoning Ratio | {tsum['actual_reasoning_ratio']:.2%} | `[25%, 50%]` |",
        f"| Error-Driven Negative Repair Traces | {tsum['error_driven_negative_trajectories']} | preserved |",
        f"| Bloated Traces Compressed | {tsum['compressed_trace_count']} | `<= {trajectory_report['max_student_cot_tokens']} tok` |",
        f"| Max Compiled CoT Tokens | {tsum['max_compiled_cot_tokens']} | `<= {trajectory_report['max_student_cot_tokens']}` |",
        f"| All Verification & Repair Steps Preserved | `{tsum['all_verification_steps_preserved']}` | `True` |",
        "",
        "## 2. NAS MoE Router Inventory",
        "",
        "| Model | Family | Layers | MoE Layers | Experts/Layer | Total Experts | Redundant Pairs | Mean \\|cos\\| |",
        "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for m in nas["models"]:
        lines.append(
            f"| `{m['model_name']}` | `{m['inferred_family']}` | {m['text_layer_count']} | "
            f"{m['moe_layer_count']} | {m['experts_per_layer']} | {m['total_routed_experts']:,} | "
            f"{m['total_redundant_pairs']:,} | {m['mean_router_abs_cosine']:.4f} |"
        )

    lines.extend(
        [
            "",
            "## 3. Cross-Prompt / Cross-Lingual Causal MoE Expert Localization & Targeted Ablation",
            "",
            "| Domain | Experts Localized | % of Total | Baseline Recall | Ablated Recall | Targeted Drop | Max Collateral Drop | Specificity Ratio |",
            "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for dom in arch["domains"]:
        d = moe_report["domain_localizations"][dom]
        lines.append(
            f"| `{dom}` | {d['discovered_expert_count']} / {arch['total_experts']:,} | "
            f"{d['discovered_expert_fraction_pct']:.3f}% | {d['baseline_recall']:.1%} | "
            f"{d['ablated_recall']:.1%} | **-{d['targeted_recall_drop']:.1%}** | "
            f"-{d['max_unrelated_collateral_drop']:.1%} | {d['specificity_ratio']:.1f}x |"
        )

    lines.extend(
        [
            "",
            "## 4. EMO Selective Expert Deployment Simulation (25% & 12.5% Active Retention)",
            "",
            "| Retention Tier | Active Experts | Memory Saved | EMO Recall | EMO Retention | Random Recall | EMO Advantage | Causal Circuit Kept |",
            "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for label in ("25.0%", "12.5%"):
        tier = moe_report["emo_selective_deployment"][label]
        emo = tier["emo_selective"]
        rnd = tier["random_pruning_baseline"]
        lines.append(
            f"| `{label}` | {tier['active_experts_retained']:,} / {tier['total_experts']:,} | "
            f"{tier['expert_weight_memory_reduction_pct']:.1f}% | {emo['overall_recall']:.1%} | "
            f"{emo['recall_retention_ratio']:.1%} | {rnd['overall_recall']:.1%} | "
            f"+{tier['emo_advantage_over_random_recall']:.1%} | {emo['causal_circuit_preservation_pct']:.1f}% |"
        )

    lines.append("")
    report = "\n".join(lines)
    if "UTC" in report:  # pragma: no cover - defensive invariant guard
        raise AssertionError("Generated ET report must never contain 'UTC'")
    return report


def run_trajectory_and_moe_localization_pipeline(
    out_dir: Path | str,
    *,
    nas_profiles_dir: Path | str | None = None,
    max_student_cot_tokens: int = 512,
    target_reasoning_ratio: float = 0.35,
    num_layers: int = 24,
    experts_per_layer: int = 128,
    top_k: int = 8,
    seed: int = 20261205,
    sealed_canary_prompts: Sequence[str] = (),
    auto_check_builtin_split_c: bool = True,
) -> dict[str, Any]:
    """Run full Priority #5 pipeline emitting JSONL trajectories, MoE localization JSON, ET report, and SHA-256 manifest."""
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    compiler = StudentAwareTrajectoryCompiler(
        student_model="Inkling-2-Mini",
        max_student_cot_tokens=max_student_cot_tokens,
        target_reasoning_ratio=target_reasoning_ratio,
        sealed_canary_prompts=sealed_canary_prompts,
        auto_check_builtin_split_c=auto_check_builtin_split_c,
    )
    raw_traces = build_seed_raw_donor_traces()
    traj_result = compiler.compile_dataset(raw_traces)

    localizer = CausalMoeExpertLocalizer(
        num_layers=num_layers,
        experts_per_layer=experts_per_layer,
        top_k=top_k,
        seed=seed,
    )
    moe_result = localizer.localize_and_verify(profiles_dir=nas_profiles_dir)
    moe_result["trajectory_compilation_summary"] = traj_result["summary"]

    traj_jsonl_path = atomic_write_jsonl(
        out_path / "student_aware_trajectories.jsonl",
        traj_result["trajectories"],
    )
    moe_json_path = atomic_write_json(
        out_path / "causal_moe_expert_localization.json",
        moe_result,
    )
    report_md = render_trajectory_and_moe_report_md(
        trajectory_report=traj_result,
        moe_report=moe_result,
    )
    report_md_path = atomic_write_text(
        out_path / "TRAJECTORY_AND_MOE_LOCALIZATION_REPORT.md",
        report_md,
    )
    manifest_path = write_sha256_manifest(
        out_path,
        [traj_jsonl_path, moe_json_path, report_md_path],
        manifest_name="trajectory_and_moe_localization_manifest.json",
        schema=SCHEMA_MANIFEST,
    )

    return {
        "out_dir": str(out_path),
        "trajectories_jsonl_path": str(traj_jsonl_path),
        "moe_localization_json_path": str(moe_json_path),
        "report_path": str(report_md_path),
        "manifest_path": str(manifest_path),
        "trajectory_summary": traj_result["summary"],
        "moe_summary": moe_result["summary"],
    }


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run CERE Priority #5 Student-Aware Trajectory Compiler & Causal MoE Expert Localizer."
    )
    parser.add_argument(
        "--out",
        type=Path,
        required=True,
        help="Output directory for JSONL trajectories, localization JSON, ET report, and SHA-256 manifest.",
    )
    parser.add_argument(
        "--nas-profiles-dir",
        type=Path,
        default=DEFAULT_NAS_PROFILES_DIR,
        help="Read-only directory containing NAS *.static_profile.json files.",
    )
    parser.add_argument(
        "--max-student-cot-tokens",
        type=int,
        default=512,
        help="Maximum student CoT token budget (default: 512 for Inkling-2-Mini).",
    )
    parser.add_argument(
        "--target-reasoning-ratio",
        type=float,
        default=0.35,
        help="Target reasoning-to-instruction mixture ratio within [0.25, 0.50].",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=20261205,
        help="Deterministic PRNG seed for MoE routing simulation.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    result = run_trajectory_and_moe_localization_pipeline(
        args.out,
        nas_profiles_dir=args.nas_profiles_dir,
        max_student_cot_tokens=args.max_student_cot_tokens,
        target_reasoning_ratio=args.target_reasoning_ratio,
        seed=args.seed,
    )
    print(json.dumps(result, indent=2, sort_keys=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
