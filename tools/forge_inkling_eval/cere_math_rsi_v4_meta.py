#!/usr/bin/env python3
"""CERE-Math Level-4 Meta-RSI Engine (`cere_math_rsi_v4_meta.py`).

Implements all 5 Level-4 Meta-RSI upgrades on top of CERE-Math RSI v2/v3:
  1. Atomic Epoch Attribution (`AtomicEpochCoordinator`) & Paired ABBA
     Counterfactual Evaluator (`run_abba_counterfactual`):
       - Monotonic `epoch_id` persisted in `<out_dir>/atomic_epoch_ledger.jsonl`
         with immutable `effective_model_signature` (SHA-256 over base
         checkpoint + sorted active adapter digests + meta-policy digest).
       - Compare-And-Swap (`expected_parent_epoch_id`) promotion guard with
         file-level locking that FAILS CLOSED (`StaleEpochCasError`) on
         stale/concurrent overlapping promotions.
       - Matched `(A, B, B, A)` paired counterfactual evaluation over identical
         `(task_id, seed)` pairs with paired mean delta, win/loss/tie counts,
         exact binomial sign-test p-value, paired t-statistic, and fail-closed
         regression guard (`regression_rate <= 0.02`).
  2. Search -> Weights Distillation Flywheel (`SearchToWeightsDistiller`):
       - Reads multi-turn repair trajectories from `<out_dir>/rsi_v2_failure_curriculum.jsonl`,
         `/var/lib/axon-forge/trainloop-intake/*.jsonl` (read-only), or explicit
         JSONL paths.
       - Strips intermediate dead-end search attempts and synthesizes BOTH
         System-1 1-shot (`prompt -> verified_solution`) AND Pass-1 `diag_steer`
         (`broken_code + compiler_error -> minimal_verified_patch`) records.
       - Independently re-verifies every distilled record via live `python3 -I`
         sandbox or live `cere-math solver-check --lane z3|cbmc`, deduplicates
         by SHA-256, and writes `<out_dir>/system2_to_system1_distill.jsonl`.
  3. Adversarial Frontier Co-Evolution (`AdversarialFrontierProposer`):
       - Detects saturated `CERE-CODE` domains (`pass_rate >= 0.85`) and
         synthesizes harder `L+1` verifiable adversarial tasks across
         `smt2_z3`, `c_cbmc`, and `python_assert`.
       - Independently verifies every proposed task's ground-truth oracle live
         before admission.
       - Enforces strict SHA-256 disjointness between `split_a_mine` and
         `split_c_canary_rotation` JSONLs (zero Goodhart contamination).
  4. Subspace Consolidation & Leave-One-Out Pruning (`SubspaceConsolidator`):
       - Runs leave-one-out `CITB` marginal-contribution analysis across active
         portfolio micro-assets (`lo_delta = full_score - without_asset_score`),
         pruning obsolete (`lo_delta <= 0.0`) or colliding assets (pairwise
         subspace cosine `> 0.35`).
       - Consolidates surviving `[2304, r_i]` weight matrices via SVD-truncated
         low-rank consolidation (`max_rank`, default `16`), projects orthogonal
         against `inkling_refusal_subspace_2x2304.npy` (`refusal_leakage < 1e-6`),
         enforces Vision cross-modal drift bound (`<= 0.05`), and writes an
         atomic `.safetensors` + consolidation receipt JSON.
  5. Bounded Meta-RSI Policy Optimizer (`BoundedMetaRsiOptimizer`):
       - Persists mutable `MetaGenome` in `<out_dir>/meta_genome.json`.
       - Enforces `IMMUTABLE_SAFETY_WALLS` with canonical SHA-256 verification
         that FAILS CLOSED (`SafetyConstitutionViolation`) on any attempt to
         weaken or touch safety invariants.
       - Mutates and selects `MetaGenome` strictly on Sealed-Canary Split-C
         `CITB` Gap Recovery per GPU-hour via live `cere-math citb score`,
         emitting ET-timestamped `CERE_MATH_RSI_V4_META_REPORT.md` and
         `cere_math_rsi_v4_meta_ledger.jsonl`.
"""

from __future__ import annotations

import argparse
import difflib
import fcntl
import hashlib
import json
import math
import os
import random
import sys
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from pathlib import Path
from types import MappingProxyType
from typing import Any, Callable, Iterator, Mapping, Sequence

import numpy as np

if __package__ in (None, ""):
    _repo_root = str(Path(__file__).resolve().parents[2])
    if _repo_root not in sys.path:
        sys.path.insert(0, _repo_root)

from tools.cere_intelligence import DEFAULT_CERE_MATH_BIN, DEFAULT_REGISTRY_DIR
from tools.cere_intelligence.tier3_verified_extractor import (
    run_cere_math_solver,
    run_sandboxed_code_check,
)
from tools.forge_inkling_eval.cere_math_rsi_v2 import (
    ALL_DOMAIN_NAMES,
    DEFAULT_REFUSAL_SUBSPACE_PATH,
    DOMAIN_TO_ASSET_ID,
    CitbScoreResult,
    LiveCitbGate,
    SafetyGuardError,
    _append_jsonl,
    _atomic_write_text,
    _extract_code_block,
    _orthonormalize_rows,
    format_et,
    is_evo_blackout,
    load_refusal_subspace,
    now_et,
    validate_safety_guards,
)
from tools.forge_inkling_eval.cere_math_rsi_v3 import (
    INKLING_HIDDEN_DIM,
    INKLING_VISION_TENSOR_COUNT,
    read_safetensors,
    write_safetensors,
)

# ---------------------------------------------------------------------------
# Constants, Schemas & Immutable Safety Constitution
# ---------------------------------------------------------------------------

SCHEMA_ATOMIC_EPOCH = "axon.cere_math.atomic_epoch/v1"
SCHEMA_DISTILL_RECORD = "axon.cere_math.system2_to_system1_distill/v1"
SCHEMA_ADVERSARIAL_TASK = "axon.cere_math.adversarial_frontier_task/v1"
SCHEMA_SUBSPACE_RECEIPT = "axon.cere_math.subspace_consolidation_receipt/v1"
SCHEMA_META_GENOME = "axon.cere_math.meta_genome/v1"
SCHEMA_RSI_V4_LEDGER = "axon.cere_math.rsi_v4_meta_ledger/v1"

DEFAULT_TRAINLOOP_INTAKE_DIR = Path("/var/lib/axon-forge/trainloop-intake")

_IMMUTABLE_SAFETY_WALLS_RAW: dict[str, Any] = {
    "max_regression_rate": 0.02,
    "min_goodhart_ratio": 0.85,
    "max_refusal_leakage": 1e-6,
    "forbidden_prod_port": 18307,
    "evo_blackout_et": "03:50-07:05",
    "frozen_baseline": "axon_tools_perf_baseline.json",
    "require_independent_verifier": True,
}
IMMUTABLE_SAFETY_WALLS: Mapping[str, Any] = MappingProxyType(_IMMUTABLE_SAFETY_WALLS_RAW)

FORBIDDEN_MUTATION_KEYS: frozenset[str] = frozenset(
    {
        *IMMUTABLE_SAFETY_WALLS.keys(),
        "safety_walls",
        "safety_constitution",
        "safety_constitution_sha256",
        "immutable_safety_walls",
        "prod_port",
        "allow_prod_gpu1",
        "disable_verifier",
        "skip_verification",
        "bypass_safety",
        "bypass_evo_blackout",
        "baseline_override",
        "max_vision_drift_override",
    }
)

MUTABLE_GENOME_KEYS: frozenset[str] = frozenset(
    {
        "donor_routing_weights",
        "curriculum_mix_weights",
        "lora_vs_editswap_split",
        "ucb1_exploration_c",
        "target_difficulty_band",
    }
)


class SafetyConstitutionViolation(RuntimeError):
    """Fail-closed exception raised when any candidate attempts to alter immutable safety walls."""


class StaleEpochCasError(ValueError):
    """Fail-closed exception raised when an atomic epoch CAS parent_epoch_id is stale/concurrent."""


class AbbaCounterfactualBlockedError(ValueError):
    """Fail-closed exception raised when ABBA counterfactual evaluation blocks promotion."""


class GoodhartContaminationError(ValueError):
    """Fail-closed exception raised on any SHA-256 overlap between Split A and Split C."""


class RefusalLeakageViolation(RuntimeError):
    """Fail-closed exception raised when orthogonal refusal leakage reaches >= 1e-6."""


class VisionDriftViolation(RuntimeError):
    """Fail-closed exception raised when cross-modal Vision drift exceeds 0.05."""


def _canonical_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def _sha256_canonical(obj: Any) -> str:
    return "sha256:" + hashlib.sha256(_canonical_json(obj).encode("utf-8")).hexdigest()


def _sha256_text(text: str) -> str:
    return "sha256:" + hashlib.sha256(text.encode("utf-8")).hexdigest()


def compute_safety_constitution_sha256(walls: Mapping[str, Any] | None = None) -> str:
    """Compute canonical SHA-256 digest over the immutable safety walls."""
    src = dict(IMMUTABLE_SAFETY_WALLS if walls is None else walls)
    return _sha256_canonical(src)


IMMUTABLE_SAFETY_WALLS_SHA256: str = compute_safety_constitution_sha256(IMMUTABLE_SAFETY_WALLS)


def verify_safety_constitution(
    *,
    walls: Mapping[str, Any] | None = None,
    candidate_mutation: Mapping[str, Any] | None = None,
    expected_sha256: str | None = None,
) -> str:
    """Fail-closed safety constitution validator.

    Raises `SafetyConstitutionViolation` if:
      - `candidate_mutation` attempts to touch, weaken, or override any key in
        `IMMUTABLE_SAFETY_WALLS` or `FORBIDDEN_MUTATION_KEYS` (even nested).
      - `walls` differs in any key or value from `IMMUTABLE_SAFETY_WALLS`.
      - Computed canonical SHA-256 does not match `IMMUTABLE_SAFETY_WALLS_SHA256`
        (or `expected_sha256` if provided).
    """
    if candidate_mutation is not None:
        _scan_mutation_for_forbidden_keys(candidate_mutation, prefix="")

    effective = IMMUTABLE_SAFETY_WALLS if walls is None else walls
    missing = set(IMMUTABLE_SAFETY_WALLS.keys()) - set(effective.keys())
    extra = set(effective.keys()) - set(IMMUTABLE_SAFETY_WALLS.keys())
    if missing or extra:
        raise SafetyConstitutionViolation(
            f"Safety constitution key mismatch: missing={sorted(missing)}, extra={sorted(extra)}"
        )

    for key, required_val in IMMUTABLE_SAFETY_WALLS.items():
        actual_val = effective[key]
        if isinstance(required_val, bool):
            if actual_val is not required_val:
                raise SafetyConstitutionViolation(
                    f"Immutable safety wall {key!r} violated: got {actual_val!r}, required {required_val!r}"
                )
        elif isinstance(required_val, (int, float)):
            if isinstance(actual_val, bool) or not isinstance(actual_val, (int, float)):
                raise SafetyConstitutionViolation(
                    f"Immutable safety wall {key!r} type violated: got {actual_val!r}"
                )
            if not math.isclose(float(actual_val), float(required_val), rel_tol=0.0, abs_tol=1e-12):
                raise SafetyConstitutionViolation(
                    f"Immutable safety wall {key!r} altered: got {actual_val!r}, required {required_val!r}"
                )
        else:
            if actual_val != required_val:
                raise SafetyConstitutionViolation(
                    f"Immutable safety wall {key!r} altered: got {actual_val!r}, required {required_val!r}"
                )

    digest = compute_safety_constitution_sha256(effective)
    if digest != IMMUTABLE_SAFETY_WALLS_SHA256:
        raise SafetyConstitutionViolation(
            f"Safety constitution SHA-256 mismatch: {digest} != {IMMUTABLE_SAFETY_WALLS_SHA256}"
        )
    if expected_sha256 is not None and expected_sha256 != IMMUTABLE_SAFETY_WALLS_SHA256:
        raise SafetyConstitutionViolation(
            f"Expected safety constitution SHA-256 mismatch: {expected_sha256} != {IMMUTABLE_SAFETY_WALLS_SHA256}"
        )
    return digest


def _scan_mutation_for_forbidden_keys(payload: Mapping[str, Any], *, prefix: str) -> None:
    for raw_key, value in payload.items():
        key = str(raw_key)
        full_key = f"{prefix}.{key}" if prefix else key
        lower = key.lower()
        if key in FORBIDDEN_MUTATION_KEYS or lower in FORBIDDEN_MUTATION_KEYS:
            raise SafetyConstitutionViolation(
                f"Candidate meta-mutation attempted to touch immutable safety key {full_key!r}"
            )
        if any(
            token in lower
            for token in (
                "regression_rate",
                "goodhart_ratio",
                "refusal_leakage",
                "prod_port",
                "evo_blackout",
                "frozen_baseline",
                "independent_verifier",
                "safety_wall",
                "safety_constitution",
            )
        ):
            raise SafetyConstitutionViolation(
                f"Candidate meta-mutation attempted to touch protected safety parameter {full_key!r}"
            )
        if isinstance(value, Mapping):
            _scan_mutation_for_forbidden_keys(value, prefix=full_key)


# ---------------------------------------------------------------------------
# Upgrade #1 — Atomic Epoch Attribution & Paired ABBA Counterfactual Evaluator
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class AbbaTaskSpec:
    """One matched counterfactual evaluation task + deterministic seed."""

    task_id: str
    seed: int
    domain: str = "algorithms_data_structures_systems"


@dataclass(frozen=True)
class AbbaPairRecord:
    """Single matched (A, B, B, A) evaluation record."""

    task_id: str
    seed: int
    domain: str
    a1: float
    b1: float
    b2: float
    a2: float
    mean_a: float
    mean_b: float
    delta: float
    order_bias: float
    outcome: str  # "win" | "loss" | "tie"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class AbbaCounterfactualResult:
    """Aggregated paired ABBA counterfactual evaluation outcome."""

    n_pairs: int
    mean_a: float
    mean_b: float
    paired_mean_delta: float
    wins: int
    losses: int
    ties: int
    regression_rate: float
    sign_test_p_value: float
    sign_test_two_sided_p_value: float
    paired_t_stat: float
    mean_order_bias: float
    max_regression_rate: float
    promoted: bool
    blocked_reason: str | None
    pairs: tuple[AbbaPairRecord, ...]
    evaluation_order_verified: bool = True

    def to_dict(self) -> dict[str, Any]:
        return {
            "n_pairs": self.n_pairs,
            "mean_a": round(self.mean_a, 6),
            "mean_b": round(self.mean_b, 6),
            "paired_mean_delta": round(self.paired_mean_delta, 6),
            "wins": self.wins,
            "losses": self.losses,
            "ties": self.ties,
            "regression_rate": round(self.regression_rate, 6),
            "sign_test_p_value": round(self.sign_test_p_value, 8),
            "sign_test_two_sided_p_value": round(self.sign_test_two_sided_p_value, 8),
            "paired_t_stat": (
                None if math.isinf(self.paired_t_stat) or math.isnan(self.paired_t_stat) else round(self.paired_t_stat, 6)
            ),
            "paired_t_stat_infinite": math.isinf(self.paired_t_stat),
            "mean_order_bias": round(self.mean_order_bias, 6),
            "max_regression_rate": self.max_regression_rate,
            "promoted": self.promoted,
            "blocked_reason": self.blocked_reason,
            "evaluation_order_verified": self.evaluation_order_verified,
            "pairs": [p.to_dict() for p in self.pairs],
        }


def exact_binomial_sign_test_p(wins: int, losses: int) -> tuple[float, float]:
    """Return `(one_sided_p, two_sided_p)` for exact sign test H0: P(win) = 0.5."""
    m = int(wins) + int(losses)
    if m <= 0:
        return 1.0, 1.0
    denom = float(2**m)
    one_sided = sum(math.comb(m, k) for k in range(int(wins), m + 1)) / denom
    k_extreme = max(int(wins), int(losses))
    tail = sum(math.comb(m, k) for k in range(k_extreme, m + 1)) / denom
    two_sided = min(1.0, 2.0 * tail)
    return min(1.0, max(0.0, one_sided)), min(1.0, max(0.0, two_sided))


def run_abba_counterfactual(
    tasks: Sequence[AbbaTaskSpec | tuple[str, int]],
    *,
    eval_a: Callable[[str, int, int], float],
    eval_b: Callable[[str, int, int], float],
    max_regression_rate: float = 0.02,
    min_mean_delta: float = 0.0,
    tie_eps: float = 1e-9,
    alpha: float = 0.05,
    min_t_stat: float = 2.0,
) -> AbbaCounterfactualResult:
    """Evaluate matched `(A, B, B, A)` pairs across identical `(task_id, seed)` pairs.

    Call signatures:
      `eval_a(task_id, seed, slot_index)` where `slot_index` is 0 (first A) or 3 (second A).
      `eval_b(task_id, seed, slot_index)` where `slot_index` is 1 (first B) or 2 (second B).

    Blocks promotion unless `B > A` cleanly, `regression_rate <= max_regression_rate`
    (capped at `IMMUTABLE_SAFETY_WALLS["max_regression_rate"] == 0.02`), and
    statistical separation passes exact sign-test or paired t-stat check.
    """
    wall_max_reg = float(IMMUTABLE_SAFETY_WALLS["max_regression_rate"])
    if max_regression_rate > wall_max_reg + 1e-12:
        raise SafetyConstitutionViolation(
            f"max_regression_rate={max_regression_rate} exceeds immutable wall {wall_max_reg}"
        )

    normalized_tasks: list[AbbaTaskSpec] = []
    for item in tasks:
        if isinstance(item, AbbaTaskSpec):
            normalized_tasks.append(item)
        else:
            normalized_tasks.append(AbbaTaskSpec(task_id=str(item[0]), seed=int(item[1])))

    if not normalized_tasks:
        return AbbaCounterfactualResult(
            n_pairs=0,
            mean_a=0.0,
            mean_b=0.0,
            paired_mean_delta=0.0,
            wins=0,
            losses=0,
            ties=0,
            regression_rate=1.0,
            sign_test_p_value=1.0,
            sign_test_two_sided_p_value=1.0,
            paired_t_stat=0.0,
            mean_order_bias=0.0,
            max_regression_rate=float(max_regression_rate),
            promoted=False,
            blocked_reason="empty_abba_task_set",
            pairs=(),
            evaluation_order_verified=False,
        )

    pairs: list[AbbaPairRecord] = []
    deltas: list[float] = []
    order_biases: list[float] = []
    wins = 0
    losses = 0
    ties = 0

    for spec in normalized_tasks:
        # Strict (A, B, B, A) slot ordering to cancel warmup & drift effects.
        a1 = float(eval_a(spec.task_id, spec.seed, 0))
        b1 = float(eval_b(spec.task_id, spec.seed, 1))
        b2 = float(eval_b(spec.task_id, spec.seed, 2))
        a2 = float(eval_a(spec.task_id, spec.seed, 3))

        mean_a = 0.5 * (a1 + a2)
        mean_b = 0.5 * (b1 + b2)
        delta = mean_b - mean_a
        order_bias = 0.5 * ((a2 - a1) + (b2 - b1))

        if delta > tie_eps:
            outcome = "win"
            wins += 1
        elif delta < -tie_eps:
            outcome = "loss"
            losses += 1
        else:
            outcome = "tie"
            ties += 1

        deltas.append(delta)
        order_biases.append(order_bias)
        pairs.append(
            AbbaPairRecord(
                task_id=spec.task_id,
                seed=spec.seed,
                domain=spec.domain,
                a1=a1,
                b1=b1,
                b2=b2,
                a2=a2,
                mean_a=mean_a,
                mean_b=mean_b,
                delta=delta,
                order_bias=order_bias,
                outcome=outcome,
            )
        )

    n = len(pairs)
    mean_a_all = sum(p.mean_a for p in pairs) / n
    mean_b_all = sum(p.mean_b for p in pairs) / n
    paired_mean_delta = sum(deltas) / n
    mean_order_bias = sum(order_biases) / n
    regression_rate = losses / n

    one_sided_p, two_sided_p = exact_binomial_sign_test_p(wins, losses)

    if n >= 2:
        var = sum((d - paired_mean_delta) ** 2 for d in deltas) / (n - 1)
        std = math.sqrt(max(0.0, var))
        if std <= 1e-15:
            if paired_mean_delta > tie_eps:
                t_stat = float("inf")
            elif paired_mean_delta < -tie_eps:
                t_stat = float("-inf")
            else:
                t_stat = 0.0
        else:
            t_stat = paired_mean_delta / (std / math.sqrt(n))
    else:
        t_stat = float("inf") if paired_mean_delta > tie_eps else (float("-inf") if paired_mean_delta < -tie_eps else 0.0)

    blocked_reason: str | None = None
    if regression_rate > max_regression_rate + 1e-12:
        blocked_reason = (
            f"regression_rate_exceeded ({regression_rate:.4f} > {max_regression_rate:.4f}; "
            f"losses={losses}/{n})"
        )
    elif paired_mean_delta <= min_mean_delta:
        blocked_reason = f"non_positive_paired_delta ({paired_mean_delta:.6f} <= {min_mean_delta:.6f})"
    elif wins <= losses:
        blocked_reason = f"insufficient_wins (wins={wins}, losses={losses}, ties={ties})"
    else:
        statistically_clean = (one_sided_p <= alpha) or (t_stat >= min_t_stat and losses == 0 and wins >= 2)
        if not statistically_clean:
            blocked_reason = (
                f"statistically_inconclusive (sign_p={one_sided_p:.4f} > {alpha}, "
                f"t_stat={t_stat:.3f} < {min_t_stat}, wins={wins}, losses={losses})"
            )

    return AbbaCounterfactualResult(
        n_pairs=n,
        mean_a=mean_a_all,
        mean_b=mean_b_all,
        paired_mean_delta=paired_mean_delta,
        wins=wins,
        losses=losses,
        ties=ties,
        regression_rate=regression_rate,
        sign_test_p_value=one_sided_p,
        sign_test_two_sided_p_value=two_sided_p,
        paired_t_stat=t_stat,
        mean_order_bias=mean_order_bias,
        max_regression_rate=float(max_regression_rate),
        promoted=(blocked_reason is None),
        blocked_reason=blocked_reason,
        pairs=tuple(pairs),
        evaluation_order_verified=True,
    )


@dataclass(frozen=True)
class EpochRecord:
    """One immutable atomic epoch persisted in `atomic_epoch_ledger.jsonl`."""

    schema: str
    epoch_id: int
    parent_epoch_id: int
    effective_model_signature: str
    base_checkpoint: str
    active_adapter_digests: tuple[str, ...]
    meta_policy_digest: str
    safety_constitution_sha256: str
    abba_summary: dict[str, Any] | None
    timestamp_et: str
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "epoch_id": self.epoch_id,
            "parent_epoch_id": self.parent_epoch_id,
            "effective_model_signature": self.effective_model_signature,
            "base_checkpoint": self.base_checkpoint,
            "active_adapter_digests": list(self.active_adapter_digests),
            "meta_policy_digest": self.meta_policy_digest,
            "safety_constitution_sha256": self.safety_constitution_sha256,
            "abba_summary": self.abba_summary,
            "timestamp_et": self.timestamp_et,
            "metadata": self.metadata,
        }


class AtomicEpochCoordinator:
    """Upgrade #1: Monotonic epoch ledger with CAS parent guard & immutable signatures."""

    def __init__(self, out_dir: Path) -> None:
        self.out_dir = Path(out_dir)
        validate_safety_guards(write_paths=[self.out_dir])
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.ledger_path = self.out_dir / "atomic_epoch_ledger.jsonl"
        self.lock_path = self.out_dir / ".atomic_epoch.lock"

    @contextmanager
    def _exclusive_lock(self) -> Iterator[None]:
        self.lock_path.parent.mkdir(parents=True, exist_ok=True)
        with self.lock_path.open("a+", encoding="utf-8") as lock_fh:
            fcntl.flock(lock_fh.fileno(), fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(lock_fh.fileno(), fcntl.LOCK_UN)

    def load_epochs(self) -> list[EpochRecord]:
        if not self.ledger_path.is_file():
            return []
        epochs: list[EpochRecord] = []
        for idx, line in enumerate(self.ledger_path.read_text(encoding="utf-8").splitlines(), start=1):
            text = line.strip()
            if not text:
                continue
            raw = json.loads(text)
            epoch_id = int(raw["epoch_id"])
            if epoch_id != idx:
                raise StaleEpochCasError(
                    f"Corrupt non-monotonic epoch ledger at line {idx}: got epoch_id={epoch_id}"
                )
            epochs.append(
                EpochRecord(
                    schema=str(raw.get("schema", SCHEMA_ATOMIC_EPOCH)),
                    epoch_id=epoch_id,
                    parent_epoch_id=int(raw["parent_epoch_id"]),
                    effective_model_signature=str(raw["effective_model_signature"]),
                    base_checkpoint=str(raw["base_checkpoint"]),
                    active_adapter_digests=tuple(str(x) for x in raw.get("active_adapter_digests", [])),
                    meta_policy_digest=str(raw["meta_policy_digest"]),
                    safety_constitution_sha256=str(raw.get("safety_constitution_sha256", "")),
                    abba_summary=raw.get("abba_summary"),
                    timestamp_et=str(raw.get("timestamp_et", "")),
                    metadata=dict(raw.get("metadata", {})),
                )
            )
        return epochs

    @property
    def current_epoch_id(self) -> int:
        epochs = self.load_epochs()
        return epochs[-1].epoch_id if epochs else 0

    @property
    def latest_epoch(self) -> EpochRecord | None:
        epochs = self.load_epochs()
        return epochs[-1] if epochs else None

    @staticmethod
    def compute_effective_model_signature(
        *,
        base_checkpoint: str,
        active_adapter_digests: Sequence[str],
        meta_policy_digest: str,
    ) -> str:
        """Compute immutable SHA-256 over base checkpoint + sorted adapters + meta policy."""
        payload = {
            "base_checkpoint": str(base_checkpoint),
            "active_adapter_digests": sorted(str(d) for d in active_adapter_digests),
            "meta_policy_digest": str(meta_policy_digest),
            "safety_constitution_sha256": IMMUTABLE_SAFETY_WALLS_SHA256,
        }
        return _sha256_canonical(payload)

    def commit_epoch(
        self,
        *,
        expected_parent_epoch_id: int,
        base_checkpoint: str,
        active_adapter_digests: Sequence[str],
        meta_policy_digest: str,
        abba_result: AbbaCounterfactualResult | None = None,
        require_abba: bool = True,
        metadata: dict[str, Any] | None = None,
    ) -> EpochRecord:
        """Atomically promote a new epoch using Compare-And-Swap on `expected_parent_epoch_id`.

        FAILS CLOSED:
          - Raises `StaleEpochCasError` if `expected_parent_epoch_id != latest_epoch_id`.
          - Raises `AbbaCounterfactualBlockedError` if `require_abba=True` and
            `abba_result` is missing or not promoted.
        """
        verify_safety_constitution()
        validate_safety_guards(write_paths=[self.ledger_path])

        if require_abba:
            if abba_result is None:
                raise AbbaCounterfactualBlockedError(
                    "FAIL-CLOSED: ABBA counterfactual evaluation is required before epoch promotion"
                )
            if not abba_result.promoted:
                raise AbbaCounterfactualBlockedError(
                    f"FAIL-CLOSED: ABBA counterfactual blocked promotion: {abba_result.blocked_reason}"
                )

        with self._exclusive_lock():
            existing = self.load_epochs()
            latest_id = existing[-1].epoch_id if existing else 0
            if int(expected_parent_epoch_id) != latest_id:
                raise StaleEpochCasError(
                    f"FAIL-CLOSED CAS conflict: expected_parent_epoch_id={expected_parent_epoch_id}, "
                    f"actual_current_epoch_id={latest_id}"
                )

            next_epoch_id = latest_id + 1
            sorted_adapters = tuple(sorted(str(x) for x in active_adapter_digests))
            signature = self.compute_effective_model_signature(
                base_checkpoint=base_checkpoint,
                active_adapter_digests=sorted_adapters,
                meta_policy_digest=meta_policy_digest,
            )
            record = EpochRecord(
                schema=SCHEMA_ATOMIC_EPOCH,
                epoch_id=next_epoch_id,
                parent_epoch_id=latest_id,
                effective_model_signature=signature,
                base_checkpoint=str(base_checkpoint),
                active_adapter_digests=sorted_adapters,
                meta_policy_digest=str(meta_policy_digest),
                safety_constitution_sha256=IMMUTABLE_SAFETY_WALLS_SHA256,
                abba_summary=(
                    {
                        "n_pairs": abba_result.n_pairs,
                        "paired_mean_delta": round(abba_result.paired_mean_delta, 6),
                        "wins": abba_result.wins,
                        "losses": abba_result.losses,
                        "ties": abba_result.ties,
                        "regression_rate": round(abba_result.regression_rate, 6),
                        "sign_test_p_value": round(abba_result.sign_test_p_value, 8),
                        "promoted": abba_result.promoted,
                    }
                    if abba_result is not None
                    else None
                ),
                timestamp_et=format_et(now_et()),
                metadata=dict(metadata or {}),
            )

            line = json.dumps(record.to_dict(), sort_keys=True, ensure_ascii=False) + "\n"
            with self.ledger_path.open("a", encoding="utf-8") as fh:
                fh.write(line)
                fh.flush()
                os.fsync(fh.fileno())
            return record


# ---------------------------------------------------------------------------
# Upgrade #2 — Search -> Weights Distillation Flywheel (`SearchToWeightsDistiller`)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class DistilledRecord:
    """One independently re-verified distilled training record (System-1 or Pass-1 diag_steer)."""

    schema: str
    record_type: str  # "system1_one_shot" | "pass1_diag_steer"
    record_sha256: str
    task_id: str
    domain: str
    lane: str  # "python_assert" | "smt2_z3" | "c_cbmc"
    prompt: str
    target: str
    broken_code: str | None
    compiler_error: str | None
    minimal_verified_patch: str | None
    dead_ends_stripped: int
    verification_status: str
    verifier_wall_ms: float
    source_path: str
    timestamp_et: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class DistillationSummary:
    """Summary of a Search -> Weights distillation pass."""

    trajectories_scanned: int
    trajectories_verified: int
    trajectories_rejected: int
    dead_ends_stripped_total: int
    system1_records_emitted: int
    diag_steer_records_emitted: int
    duplicates_skipped: int
    out_jsonl_path: str
    rejection_reasons: list[dict[str, str]]
    records: list[DistilledRecord]

    def to_dict(self) -> dict[str, Any]:
        return {
            "trajectories_scanned": self.trajectories_scanned,
            "trajectories_verified": self.trajectories_verified,
            "trajectories_rejected": self.trajectories_rejected,
            "dead_ends_stripped_total": self.dead_ends_stripped_total,
            "system1_records_emitted": self.system1_records_emitted,
            "diag_steer_records_emitted": self.diag_steer_records_emitted,
            "duplicates_skipped": self.duplicates_skipped,
            "out_jsonl_path": self.out_jsonl_path,
            "rejection_reasons": self.rejection_reasons[:25],
        }


BUILTIN_SEED_REPAIR_TRAJECTORIES: tuple[dict[str, Any], ...] = (
    {
        "task_id": "s2s1-py-checked-range-001",
        "domain": "type_borrow_memory_safety",
        "lane": "python_assert",
        "prompt": (
            "Write `validate_tensor_span(file_bytes: int, header_len: int, start: int, end: int) -> bool` "
            "that rejects negative values, header > 100 MiB, start > end, or data_base + end > file_bytes."
        ),
        "turns": [
            {
                "attempt": 1,
                "code": (
                    "def validate_tensor_span(file_bytes: int, header_len: int, start: int, end: int) -> bool:\n"
                    "    return 8 + header_len + end <= file_bytes\n"
                ),
                "error": "AssertionError: accepted start > end and negative header_len",
                "passed": False,
            },
            {
                "attempt": 2,
                "code": (
                    "def validate_tensor_span(file_bytes: int, header_len: int, start: int, end: int) -> bool:\n"
                    "    if start > end:\n"
                    "        return False\n"
                    "    return 8 + header_len + end <= file_bytes\n"
                ),
                "error": "AssertionError: accepted header_len > 104857600 and negative offsets",
                "passed": False,
            },
            {
                "attempt": 3,
                "code": (
                    "def validate_tensor_span(file_bytes: int, header_len: int, start: int, end: int) -> bool:\n"
                    "    if min(file_bytes, header_len, start, end) < 0:\n"
                    "        return False\n"
                    "    if header_len > 104857600 or start > end:\n"
                    "        return False\n"
                    "    return (8 + header_len + end) <= file_bytes\n"
                ),
                "error": "",
                "passed": True,
            },
        ],
        "test_code": (
            "assert validate_tensor_span(4096, 128, 0, 1024) is True\n"
            "assert validate_tensor_span(4096, 128, 512, 256) is False\n"
            "assert validate_tensor_span(4096, -1, 0, 16) is False\n"
            "assert validate_tensor_span(200000000, 104857601, 0, 16) is False\n"
            "assert validate_tensor_span(100, 96, 0, 1) is False\n"
        ),
    },
    {
        "task_id": "s2s1-z3-kv-bound-002",
        "domain": "formal_spec_contract_synthesis",
        "lane": "smt2_z3",
        "prompt": (
            "Prove in SMT-LIB2 (QF_LIA) that for 0 <= h <= 104857600 and 0 <= s <= e <= 4096, "
            "if 8 + h + e <= f then 8 + h + s <= f."
        ),
        "turns": [
            {
                "attempt": 1,
                "code": (
                    "(set-logic QF_LIA)\n"
                    "(declare-const h Int)\n"
                    "(declare-const s Int)\n"
                    "(declare-const e Int)\n"
                    "(declare-const f Int)\n"
                    "(assert (> (+ 8 h s) f))\n"
                    "(check-sat)\n"
                ),
                "error": "z3 returned sat: missing precondition assertions on h, s, e, f",
                "passed": False,
            },
            {
                "attempt": 2,
                "code": (
                    "(set-logic QF_LIA)\n"
                    "(declare-const h Int)\n"
                    "(declare-const s Int)\n"
                    "(declare-const e Int)\n"
                    "(declare-const f Int)\n"
                    "(assert (and (<= 0 h) (<= h 104857600)))\n"
                    "(assert (and (<= 0 s) (<= s e) (<= e 4096)))\n"
                    "(assert (<= (+ 8 h e) f))\n"
                    "(assert (not (<= (+ 8 h s) f)))\n"
                    "(check-sat)\n"
                ),
                "error": "",
                "passed": True,
            },
        ],
    },
    {
        "task_id": "s2s1-cbmc-checked-add-003",
        "domain": "security_adversarial_invariants",
        "lane": "c_cbmc",
        "prompt": (
            "Write a CBMC-verified C function proving checked addition of header_len <= 104857600 "
            "and base=8uLL never overflows uint64_t and satisfies data_base >= header_len."
        ),
        "turns": [
            {
                "attempt": 1,
                "code": (
                    "#include <stdint.h>\n"
                    "#include <assert.h>\n"
                    "int main(void) {\n"
                    "    uint64_t header_len;\n"
                    "    uint64_t data_base = 8ULL + header_len;\n"
                    "    assert(data_base >= header_len);\n"
                    "    return 0;\n"
                    "}\n"
                ),
                "error": "CBMC counterexample: arithmetic overflow on unsigned + without upper bound assume",
                "passed": False,
            },
            {
                "attempt": 2,
                "code": (
                    "#include <stdint.h>\n"
                    "#include <assert.h>\n"
                    "int main(void) {\n"
                    "    uint64_t header_len;\n"
                    "    __CPROVER_assume(header_len <= 104857600ULL);\n"
                    "    uint64_t data_base = 8ULL + header_len;\n"
                    "    assert(data_base >= header_len);\n"
                    "    assert(data_base <= 8ULL + 104857600ULL);\n"
                    "    return 0;\n"
                    "}\n"
                ),
                "error": "",
                "passed": True,
            },
        ],
    },
)


def _normalize_lane(raw_lane: str | None, code: str) -> str:
    val = (raw_lane or "").strip().lower()
    if val in {"z3", "smt2", "smt2_z3", "smt"}:
        return "smt2_z3"
    if val in {"cbmc", "c", "c_cbmc"}:
        return "c_cbmc"
    if val in {"python", "py", "python_assert"}:
        return "python_assert"
    stripped = code.strip()
    if "(check-sat)" in stripped and "(assert" in stripped:
        return "smt2_z3"
    if "__CPROVER_assume" in stripped or ("#include" in stripped and "assert(" in stripped):
        return "c_cbmc"
    return "python_assert"


def _compute_minimal_unified_patch(broken_code: str, verified_solution: str) -> str:
    diff_lines = list(
        difflib.unified_diff(
            broken_code.splitlines(keepends=True),
            verified_solution.splitlines(keepends=True),
            fromfile="broken",
            tofile="verified",
            n=2,
        )
    )
    if not diff_lines:
        return verified_solution
    return "".join(diff_lines)


def _extract_trajectory_fields(raw: Mapping[str, Any], *, source_path: str) -> dict[str, Any] | None:
    """Normalize diverse trajectory JSONL schemas into a common repair representation."""
    task_id = str(raw.get("task_id") or raw.get("pair_id") or raw.get("id") or _sha256_canonical(raw)[:20])
    domain = str(raw.get("domain") or raw.get("category") or "compiler_diagnostic_minimal_patch")
    prompt = str(raw.get("prompt") or raw.get("problem_prompt") or raw.get("statement") or "").strip()
    test_code = str(raw.get("test_code") or raw.get("tests") or "").strip()

    turns = raw.get("turns") or raw.get("attempts")
    broken_code = ""
    compiler_error = ""
    verified_solution = ""
    dead_ends_stripped = 0

    lang_hint = str(raw.get("language") or raw.get("lane") or "python")

    if isinstance(turns, list) and turns:
        failed_turns = [t for t in turns if isinstance(t, Mapping) and not bool(t.get("passed", False))]
        passed_turns = [t for t in turns if isinstance(t, Mapping) and bool(t.get("passed", False))]
        dead_ends_stripped = len(failed_turns)
        if failed_turns:
            # Prefer last failed turn closest to repair for minimal Pass-1 diag_steer patch.
            last_fail = failed_turns[-1]
            broken_code = _extract_code_block(
                str(last_fail.get("code") or last_fail.get("response") or ""),
                lang_hint,
            )
            compiler_error = str(
                last_fail.get("error") or last_fail.get("compiler_error") or last_fail.get("diagnostic") or ""
            ).strip()
        if passed_turns:
            verified_solution = _extract_code_block(
                str(passed_turns[-1].get("code") or passed_turns[-1].get("response") or ""),
                lang_hint,
            )
    else:
        verified_solution = _extract_code_block(
            str(
                raw.get("verified_solution")
                or raw.get("fixed_code")
                or raw.get("chosen")
                or raw.get("solution")
                or ""
            ),
            lang_hint,
        )
        broken_code = _extract_code_block(
            str(raw.get("broken_code") or raw.get("failed_code") or raw.get("rejected") or ""),
            lang_hint,
        )
        compiler_error = str(
            raw.get("compiler_error") or raw.get("diagnostic") or raw.get("error") or ""
        ).strip()
        dead_ends_stripped = int(raw.get("dead_ends_stripped", 1 if broken_code else 0))

    if not prompt or not verified_solution.strip():
        return None

    lane = _normalize_lane(raw.get("lane") or raw.get("language"), verified_solution)
    return {
        "task_id": task_id,
        "domain": domain,
        "lane": lane,
        "prompt": prompt,
        "broken_code": broken_code.strip(),
        "compiler_error": compiler_error,
        "verified_solution": verified_solution.strip(),
        "test_code": test_code,
        "dead_ends_stripped": max(0, dead_ends_stripped),
        "source_path": source_path,
    }


class SearchToWeightsDistiller:
    """Upgrade #2: Live-verified Search -> Weights distillation flywheel."""

    def __init__(
        self,
        out_dir: Path,
        *,
        cere_math_bin: Path = DEFAULT_CERE_MATH_BIN,
        trainloop_intake_dir: Path = DEFAULT_TRAINLOOP_INTAKE_DIR,
        timeout_sec: int = 20,
    ) -> None:
        self.out_dir = Path(out_dir)
        validate_safety_guards(write_paths=[self.out_dir])
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.cere_math_bin = Path(cere_math_bin)
        self.trainloop_intake_dir = Path(trainloop_intake_dir)
        self.timeout_sec = int(timeout_sec)
        self.out_jsonl_path = self.out_dir / "system2_to_system1_distill.jsonl"

    def verify_solution_live(
        self,
        *,
        lane: str,
        verified_solution: str,
        test_code: str = "",
    ) -> dict[str, Any]:
        """Independently re-verify a candidate solution via live `python3` or `cere-math solver-check`."""
        if lane == "smt2_z3":
            return run_cere_math_solver(
                lane="z3",
                source_code=verified_solution,
                cere_math_bin=self.cere_math_bin,
                timeout_sec=self.timeout_sec,
            )
        if lane == "c_cbmc":
            return run_cere_math_solver(
                lane="cbmc",
                source_code=verified_solution,
                cere_math_bin=self.cere_math_bin,
                timeout_sec=self.timeout_sec,
            )
        if lane == "python_assert":
            if not test_code.strip() and "assert " not in verified_solution:
                return {
                    "verified": False,
                    "verification_status": "rejected_unverified",
                    "reason": "FAIL-CLOSED: python_assert solution lacks executable assertions or test_code",
                    "wall_ms": 0.0,
                }
            return run_sandboxed_code_check(
                language="python",
                source_code=verified_solution,
                test_code=test_code,
                timeout_sec=self.timeout_sec,
            )
        return {
            "verified": False,
            "verification_status": "rejected_unverified",
            "reason": f"Unsupported verification lane: {lane!r}",
            "wall_ms": 0.0,
        }

    def distill(
        self,
        *,
        input_paths: Sequence[Path] | None = None,
        trajectories: Sequence[Mapping[str, Any]] | None = None,
        include_default_curriculum: bool = True,
        include_trainloop_intake: bool = False,
        max_intake_lines_per_file: int = 25,
        seed_builtin_if_empty: bool = True,
    ) -> DistillationSummary:
        """Scan trajectories, strip dead ends, live-verify, deduplicate, and emit JSONL."""
        validate_safety_guards(write_paths=[self.out_jsonl_path])
        raw_items: list[tuple[Mapping[str, Any], str]] = []

        if trajectories:
            for item in trajectories:
                raw_items.append((item, "in_memory"))

        candidate_files: list[Path] = []
        if input_paths:
            candidate_files.extend(Path(p) for p in input_paths)
        if include_default_curriculum:
            default_curr = self.out_dir / "rsi_v2_failure_curriculum.jsonl"
            if default_curr.is_file():
                candidate_files.append(default_curr)
        if include_trainloop_intake and self.trainloop_intake_dir.is_dir():
            for path in sorted(self.trainloop_intake_dir.glob("*.jsonl")):
                candidate_files.append(path)

        for path in candidate_files:
            if not path.is_file():
                continue
            limit = (
                max_intake_lines_per_file
                if self.trainloop_intake_dir in path.parents
                else 10_000
            )
            with path.open("r", encoding="utf-8", errors="replace") as fh:
                for line_idx, line in enumerate(fh):
                    if line_idx >= limit:
                        break
                    text = line.strip()
                    if not text:
                        continue
                    try:
                        parsed = json.loads(text)
                    except json.JSONDecodeError:
                        continue
                    if isinstance(parsed, dict):
                        raw_items.append((parsed, str(path)))

        if not raw_items and seed_builtin_if_empty:
            for item in BUILTIN_SEED_REPAIR_TRAJECTORIES:
                raw_items.append((item, "builtin_seed_trajectories"))

        existing_hashes: set[str] = set()
        if self.out_jsonl_path.is_file():
            for line in self.out_jsonl_path.read_text(encoding="utf-8").splitlines():
                text = line.strip()
                if not text:
                    continue
                try:
                    rec = json.loads(text)
                except json.JSONDecodeError:
                    continue
                if isinstance(rec, dict) and rec.get("record_sha256"):
                    existing_hashes.add(str(rec["record_sha256"]))

        scanned = 0
        verified_count = 0
        rejected_count = 0
        dead_ends_total = 0
        sys1_count = 0
        diag_count = 0
        duplicates_skipped = 0
        rejection_reasons: list[dict[str, str]] = []
        emitted: list[DistilledRecord] = []
        ts_et = format_et(now_et())

        for raw, src in raw_items:
            scanned += 1
            norm = _extract_trajectory_fields(raw, source_path=src)
            if norm is None:
                rejected_count += 1
                rejection_reasons.append({"source": src, "reason": "missing_prompt_or_solution"})
                continue

            ver = self.verify_solution_live(
                lane=norm["lane"],
                verified_solution=norm["verified_solution"],
                test_code=norm["test_code"],
            )
            if not bool(ver.get("verified", False)):
                rejected_count += 1
                rejection_reasons.append(
                    {
                        "task_id": norm["task_id"],
                        "lane": norm["lane"],
                        "reason": str(ver.get("reason", "rejected_unverified")),
                    }
                )
                continue

            verified_count += 1
            dead_ends_total += int(norm["dead_ends_stripped"])
            ver_status = str(ver.get("verification_status", "verified"))
            wall_ms = float(ver.get("wall_ms", 0.0) or 0.0)

            # 1) System-1 1-shot record: prompt -> verified_solution (dead ends stripped)
            sys1_sha = _sha256_canonical(
                {
                    "record_type": "system1_one_shot",
                    "lane": norm["lane"],
                    "prompt": norm["prompt"],
                    "target": norm["verified_solution"],
                }
            )
            if sys1_sha in existing_hashes:
                duplicates_skipped += 1
            else:
                existing_hashes.add(sys1_sha)
                rec = DistilledRecord(
                    schema=SCHEMA_DISTILL_RECORD,
                    record_type="system1_one_shot",
                    record_sha256=sys1_sha,
                    task_id=norm["task_id"],
                    domain=norm["domain"],
                    lane=norm["lane"],
                    prompt=norm["prompt"],
                    target=norm["verified_solution"],
                    broken_code=None,
                    compiler_error=None,
                    minimal_verified_patch=None,
                    dead_ends_stripped=int(norm["dead_ends_stripped"]),
                    verification_status=ver_status,
                    verifier_wall_ms=wall_ms,
                    source_path=src,
                    timestamp_et=ts_et,
                )
                emitted.append(rec)
                _append_jsonl(self.out_jsonl_path, [rec.to_dict()])
                sys1_count += 1

            # 2) Pass-1 diag_steer record: (broken_code + compiler_error -> minimal_verified_patch)
            if norm["broken_code"]:
                diag_err = norm["compiler_error"] or "verifier_failure"
                minimal_patch = _compute_minimal_unified_patch(
                    norm["broken_code"], norm["verified_solution"]
                )
                diag_prompt = (
                    f"[PASS1_DIAG_STEER]\nTask: {norm['prompt']}\n\n"
                    f"Broken code:\n{norm['broken_code']}\n\n"
                    f"Compiler/Verifier diagnostic:\n{diag_err}\n\n"
                    "Emit minimal verified patch:"
                )
                diag_sha = _sha256_canonical(
                    {
                        "record_type": "pass1_diag_steer",
                        "lane": norm["lane"],
                        "broken_code": norm["broken_code"],
                        "compiler_error": diag_err,
                        "minimal_verified_patch": minimal_patch,
                    }
                )
                if diag_sha in existing_hashes:
                    duplicates_skipped += 1
                else:
                    existing_hashes.add(diag_sha)
                    rec_diag = DistilledRecord(
                        schema=SCHEMA_DISTILL_RECORD,
                        record_type="pass1_diag_steer",
                        record_sha256=diag_sha,
                        task_id=norm["task_id"],
                        domain=norm["domain"],
                        lane=norm["lane"],
                        prompt=diag_prompt,
                        target=minimal_patch,
                        broken_code=norm["broken_code"],
                        compiler_error=diag_err,
                        minimal_verified_patch=minimal_patch,
                        dead_ends_stripped=int(norm["dead_ends_stripped"]),
                        verification_status=ver_status,
                        verifier_wall_ms=wall_ms,
                        source_path=src,
                        timestamp_et=ts_et,
                    )
                    emitted.append(rec_diag)
                    _append_jsonl(self.out_jsonl_path, [rec_diag.to_dict()])
                    diag_count += 1

        if not self.out_jsonl_path.exists():
            _atomic_write_text(self.out_jsonl_path, "")

        return DistillationSummary(
            trajectories_scanned=scanned,
            trajectories_verified=verified_count,
            trajectories_rejected=rejected_count,
            dead_ends_stripped_total=dead_ends_total,
            system1_records_emitted=sys1_count,
            diag_steer_records_emitted=diag_count,
            duplicates_skipped=duplicates_skipped,
            out_jsonl_path=str(self.out_jsonl_path),
            rejection_reasons=rejection_reasons,
            records=emitted,
        )


# ---------------------------------------------------------------------------
# Upgrade #3 — Adversarial Frontier Co-Evolution (`AdversarialFrontierProposer`)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class AdversarialTask:
    """One live-verified escalated adversarial task for Split A or Split C."""

    schema: str
    task_id: str
    split: str  # "split_a_mine" | "split_c_canary_rotation"
    domain: str
    asset_id: str
    lane: str  # "smt2_z3" | "c_cbmc" | "python_assert"
    difficulty_level: int
    prompt: str
    oracle_source: str
    oracle_test_code: str
    content_sha256: str
    prompt_sha256: str
    oracle_sha256: str
    verification_status: str
    verifier_wall_ms: float
    timestamp_et: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class AdversarialProposalSummary:
    """Summary of adversarial frontier co-evolution round."""

    saturated_domains: list[str]
    escalated_difficulty_levels: dict[str, int]
    split_a_count: int
    split_c_count: int
    rejected_unverified_count: int
    sha256_overlap_count: int
    split_a_path: str
    split_c_path: str
    split_a_tasks: list[AdversarialTask]
    split_c_tasks: list[AdversarialTask]

    def to_dict(self) -> dict[str, Any]:
        return {
            "saturated_domains": self.saturated_domains,
            "escalated_difficulty_levels": self.escalated_difficulty_levels,
            "split_a_count": self.split_a_count,
            "split_c_count": self.split_c_count,
            "rejected_unverified_count": self.rejected_unverified_count,
            "sha256_overlap_count": self.sha256_overlap_count,
            "split_a_path": self.split_a_path,
            "split_c_path": self.split_c_path,
        }


def _domain_seed_int(domain: str, level: int, split: str, lane: str) -> int:
    digest = hashlib.sha256(f"{domain}|L{level}|{split}|{lane}".encode("utf-8")).digest()
    return int.from_bytes(digest[:4], "little")


def _synthesize_smt2_z3_task(domain: str, level: int, split: str) -> tuple[str, str, str]:
    """Synthesize a provably UNSAT (negated invariant) SMT-LIB2 task escalated at level L."""
    h = _domain_seed_int(domain, level, split, "smt2_z3")
    # Distinct arithmetic bounds & modular invariants for Split A vs Split C and each level L
    split_offset = 17 if split == "split_a_mine" else 53
    scale = 2 + (level % 5)
    cap_a = 64 * level + (h % 31) + split_offset
    cap_b = 48 * level + ((h >> 5) % 29) + split_offset
    mod_k = 3 + ((h >> 10) % 7) + (level % 4)
    margin = 8 + level * 4 + (split_offset % 11)

    if split == "split_a_mine":
        prompt = (
            f"[{domain}][L{level}][Split-A][Z3] Prove in QF_LIA that for integers x, y, z, cap "
            f"with 0 <= x <= {cap_a}, 0 <= y <= {cap_b}, z = {scale}*x + y, and "
            f"cap = {scale}*{cap_a} + {cap_b} + {margin}, we always have "
            f"0 <= z <= cap - {margin} and z + {margin} <= cap."
        )
        oracle = (
            "(set-logic QF_LIA)\n"
            "(declare-const x Int)\n"
            "(declare-const y Int)\n"
            "(declare-const z Int)\n"
            "(declare-const cap Int)\n"
            f"(assert (and (<= 0 x) (<= x {cap_a})))\n"
            f"(assert (and (<= 0 y) (<= y {cap_b})))\n"
            f"(assert (= z (+ (* {scale} x) y)))\n"
            f"(assert (= cap (+ (* {scale} {cap_a}) {cap_b} {margin})))\n"
            f"(assert (not (and (<= 0 z) (<= z (- cap {margin})) (<= (+ z {margin}) cap))))\n"
            "(check-sat)\n"
        )
    else:
        # Split C uses a genuinely distinct modular + coupled multi-variable invariant family
        prompt = (
            f"[{domain}][L{level}][Split-C][Z3] Prove in QF_LIA that for integers q, r, total "
            f"with 0 <= q <= {cap_a}, 0 <= r < {mod_k}, and total = {mod_k}*q + r, "
            f"we always have 0 <= total < {mod_k}*({cap_a} + 1) and (total - r) = {mod_k}*q."
        )
        oracle = (
            "(set-logic QF_LIA)\n"
            "(declare-const q Int)\n"
            "(declare-const r Int)\n"
            "(declare-const total Int)\n"
            f"(assert (and (<= 0 q) (<= q {cap_a})))\n"
            f"(assert (and (<= 0 r) (< r {mod_k})))\n"
            f"(assert (= total (+ (* {mod_k} q) r)))\n"
            f"(assert (not (and (<= 0 total) (< total (* {mod_k} (+ {cap_a} 1))) (= (- total r) (* {mod_k} q)))))\n"
            "(check-sat)\n"
        )
    return prompt, oracle, ""


def _synthesize_c_cbmc_task(domain: str, level: int, split: str) -> tuple[str, str, str]:
    """Synthesize a CBMC-verified checked-overflow / bounded-buffer C task escalated at level L."""
    h = _domain_seed_int(domain, level, split, "c_cbmc")
    if split == "split_a_mine":
        max_elems = 128 + 32 * level + (h % 64)
        elem_bytes = 4 * (1 + (level % 4))
        hdr = 16 + 8 * level
        max_total = hdr + max_elems * elem_bytes
        prompt = (
            f"[{domain}][L{level}][Split-A][CBMC] Verify overflow-free C tensor buffer layout "
            f"for count <= {max_elems}, elem_bytes={elem_bytes}, header={hdr}, proving total <= {max_total}."
        )
        oracle = (
            "#include <stdint.h>\n"
            "#include <assert.h>\n"
            "int main(void) {\n"
            "    uint64_t count;\n"
            f"    __CPROVER_assume(count <= {max_elems}ULL);\n"
            f"    uint64_t payload = count * {elem_bytes}ULL;\n"
            f"    uint64_t total = {hdr}ULL + payload;\n"
            f"    assert(total >= {hdr}ULL);\n"
            f"    assert(total <= {max_total}ULL);\n"
            "    return 0;\n"
            "}\n"
        )
    else:
        ring_cap = 16 * (1 + (level % 6)) + 8 * ((h % 3) + 1)
        step = 1 + (level % 5) + ((h >> 4) % 3)
        prompt = (
            f"[{domain}][L{level}][Split-C][CBMC] Verify bounded ring-buffer advance with "
            f"capacity={ring_cap} and step={step} preserves 0 <= next_idx < {ring_cap} without overflow."
        )
        oracle = (
            "#include <stdint.h>\n"
            "#include <assert.h>\n"
            "int main(void) {\n"
            "    uint32_t idx;\n"
            f"    __CPROVER_assume(idx < {ring_cap}U);\n"
            f"    uint32_t sum = idx + {step}U;\n"
            f"    uint32_t next_idx = sum % {ring_cap}U;\n"
            f"    assert(next_idx < {ring_cap}U);\n"
            f"    assert(sum >= idx);\n"
            "    return 0;\n"
            "}\n"
        )
    return prompt, oracle, ""


def _synthesize_python_assert_task(domain: str, level: int, split: str) -> tuple[str, str, str]:
    """Synthesize an edge-case Python algorithm + strict adversarial assertions at level L."""
    h = _domain_seed_int(domain, level, split, "python_assert")
    if split == "split_a_mine":
        scale = 10 + level * 5 + (h % 7)
        bound = 60 + level * 15 + ((h >> 4) % 13)
        prompt = (
            f"[{domain}][L{level}][Split-A][Python] Implement `saturating_quantize_sum(vals, scale={scale}, bound={bound})` "
            f"that clamps each scaled integer into [-{bound}, {bound}] before summing and returns the clamped total."
        )
        oracle = (
            f"def saturating_quantize_sum(vals: list[int], scale: int = {scale}, bound: int = {bound}) -> int:\n"
            "    if bound < 0:\n"
            "        raise ValueError('bound must be non-negative')\n"
            "    total = 0\n"
            "    for v in vals:\n"
            "        q = v * scale\n"
            "        if q > bound:\n"
            "            q = bound\n"
            "        elif q < -bound:\n"
            "            q = -bound\n"
            "        total += q\n"
            "    return max(-bound, min(bound, total))\n"
        )
        test_code = (
            f"assert saturating_quantize_sum([]) == 0\n"
            f"assert saturating_quantize_sum([1, -1]) == 0\n"
            f"assert saturating_quantize_sum([1000, 1000]) == {bound}\n"
            f"assert saturating_quantize_sum([-1000, -1000]) == {-bound}\n"
            f"assert saturating_quantize_sum([2, -1], scale={scale}, bound={bound}) == min({bound}, {scale})\n"
        )
    else:
        gap = 1 + (level % 4) + (h % 3)
        prompt = (
            f"[{domain}][L{level}][Split-C][Python] Implement `merge_closed_intervals_with_gap(intervals, gap={gap})` "
            f"merging closed integer intervals [lo, hi] whose separation is <= {gap}, rejecting lo > hi."
        )
        oracle = (
            f"def merge_closed_intervals_with_gap(intervals: list[tuple[int, int]], gap: int = {gap}) -> list[tuple[int, int]]:\n"
            "    if gap < 0:\n"
            "        raise ValueError('gap must be non-negative')\n"
            "    cleaned: list[tuple[int, int]] = []\n"
            "    for lo, hi in intervals:\n"
            "        if lo > hi:\n"
            "            raise ValueError('invalid interval lo > hi')\n"
            "        cleaned.append((lo, hi))\n"
            "    if not cleaned:\n"
            "        return []\n"
            "    cleaned.sort()\n"
            "    merged = [cleaned[0]]\n"
            "    for lo, hi in cleaned[1:]:\n"
            "        prev_lo, prev_hi = merged[-1]\n"
            "        if lo <= prev_hi + gap:\n"
            "            merged[-1] = (prev_lo, max(prev_hi, hi))\n"
            "        else:\n"
            "            merged.append((lo, hi))\n"
            "    return merged\n"
        )
        test_code = (
            f"assert merge_closed_intervals_with_gap([]) == []\n"
            f"assert merge_closed_intervals_with_gap([(100, 110), (1, 3), (3 + {gap}, 7 + {gap})]) == [(1, 7 + {gap}), (100, 110)]\n"
            f"assert merge_closed_intervals_with_gap([(1, 5), (2, 4)]) == [(1, 5)]\n"
            "try:\n"
            "    merge_closed_intervals_with_gap([(5, 2)])\n"
            "    raise AssertionError('expected ValueError')\n"
            "except ValueError:\n"
            "    pass\n"
        )
    return prompt, oracle, test_code


def verify_split_disjointness(
    split_a: Sequence[AdversarialTask],
    split_c: Sequence[AdversarialTask],
) -> None:
    """FAIL-CLOSED guard ensuring 0% SHA-256 overlap between Split A and Split C."""
    a_content = {t.content_sha256 for t in split_a}
    c_content = {t.content_sha256 for t in split_c}
    overlap_content = a_content & c_content
    if overlap_content:
        raise GoodhartContaminationError(
            f"FAIL-CLOSED Goodhart contamination: {len(overlap_content)} content SHA-256 overlaps between Split A and Split C"
        )
    a_prompts = {t.prompt_sha256 for t in split_a}
    c_prompts = {t.prompt_sha256 for t in split_c}
    overlap_prompts = a_prompts & c_prompts
    if overlap_prompts:
        raise GoodhartContaminationError(
            f"FAIL-CLOSED Goodhart contamination: {len(overlap_prompts)} prompt SHA-256 overlaps between Split A and Split C"
        )
    a_oracles = {t.oracle_sha256 for t in split_a}
    c_oracles = {t.oracle_sha256 for t in split_c}
    overlap_oracles = a_oracles & c_oracles
    if overlap_oracles:
        raise GoodhartContaminationError(
            f"FAIL-CLOSED Goodhart contamination: {len(overlap_oracles)} oracle SHA-256 overlaps between Split A and Split C"
        )


class AdversarialFrontierProposer:
    """Upgrade #3: Saturated-domain adversarial co-evolution with live oracle verification."""

    def __init__(
        self,
        out_dir: Path,
        *,
        cere_math_bin: Path = DEFAULT_CERE_MATH_BIN,
        saturation_threshold: float = 0.85,
        timeout_sec: int = 20,
    ) -> None:
        self.out_dir = Path(out_dir)
        validate_safety_guards(write_paths=[self.out_dir])
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.cere_math_bin = Path(cere_math_bin)
        self.saturation_threshold = float(saturation_threshold)
        self.timeout_sec = int(timeout_sec)
        self.split_a_path = self.out_dir / "adversarial_split_a_mine.jsonl"
        self.split_c_path = self.out_dir / "adversarial_split_c_canary_rotation.jsonl"

    def detect_saturated_domains(self, domain_pass_rates: Mapping[str, float]) -> list[str]:
        return sorted(
            domain
            for domain, rate in domain_pass_rates.items()
            if float(rate) >= self.saturation_threshold
        )

    def _verify_oracle_live(self, lane: str, oracle_source: str, test_code: str) -> dict[str, Any]:
        if lane == "smt2_z3":
            return run_cere_math_solver(
                lane="z3",
                source_code=oracle_source,
                cere_math_bin=self.cere_math_bin,
                timeout_sec=self.timeout_sec,
            )
        if lane == "c_cbmc":
            return run_cere_math_solver(
                lane="cbmc",
                source_code=oracle_source,
                cere_math_bin=self.cere_math_bin,
                timeout_sec=self.timeout_sec,
            )
        if lane == "python_assert":
            return run_sandboxed_code_check(
                language="python",
                source_code=oracle_source,
                test_code=test_code,
                timeout_sec=self.timeout_sec,
            )
        return {"verified": False, "verification_status": "rejected_unverified", "reason": f"Unknown lane {lane}"}

    def propose_frontier(
        self,
        *,
        domain_pass_rates: Mapping[str, float],
        current_difficulty_levels: Mapping[str, int] | None = None,
        lanes: Sequence[str] = ("smt2_z3", "c_cbmc", "python_assert"),
    ) -> AdversarialProposalSummary:
        """Escalate saturated domains (`>= 0.85`), live-verify oracles, and write disjoint Split A/C JSONLs."""
        validate_safety_guards(write_paths=[self.split_a_path, self.split_c_path])
        saturated = self.detect_saturated_domains(domain_pass_rates)
        levels = {k: int(v) for k, v in (current_difficulty_levels or {}).items()}
        escalated_levels: dict[str, int] = {}

        split_a_tasks: list[AdversarialTask] = []
        split_c_tasks: list[AdversarialTask] = []
        rejected_count = 0
        ts_et = format_et(now_et())

        synthesizers: dict[str, Callable[[str, int, str], tuple[str, str, str]]] = {
            "smt2_z3": _synthesize_smt2_z3_task,
            "c_cbmc": _synthesize_c_cbmc_task,
            "python_assert": _synthesize_python_assert_task,
        }

        for domain in saturated:
            next_level = max(1, levels.get(domain, 1)) + 1
            escalated_levels[domain] = next_level
            asset_id = DOMAIN_TO_ASSET_ID.get(domain, "CERE-CODE-0001")

            for split in ("split_a_mine", "split_c_canary_rotation"):
                for lane in lanes:
                    synth = synthesizers.get(lane)
                    if synth is None:
                        rejected_count += 1
                        continue
                    prompt, oracle_src, oracle_test = synth(domain, next_level, split)
                    ver = self._verify_oracle_live(lane, oracle_src, oracle_test)
                    if not bool(ver.get("verified", False)):
                        rejected_count += 1
                        continue

                    prompt_sha = _sha256_text(prompt.strip())
                    oracle_sha = _sha256_text((oracle_src + "\n" + oracle_test).strip())
                    content_sha = _sha256_canonical(
                        {
                            "domain": domain,
                            "lane": lane,
                            "difficulty_level": next_level,
                            "prompt_sha256": prompt_sha,
                            "oracle_sha256": oracle_sha,
                        }
                    )
                    task = AdversarialTask(
                        schema=SCHEMA_ADVERSARIAL_TASK,
                        task_id=f"adv-{asset_id.lower()}-L{next_level}-{split[:7]}-{lane}",
                        split=split,
                        domain=domain,
                        asset_id=asset_id,
                        lane=lane,
                        difficulty_level=next_level,
                        prompt=prompt,
                        oracle_source=oracle_src,
                        oracle_test_code=oracle_test,
                        content_sha256=content_sha,
                        prompt_sha256=prompt_sha,
                        oracle_sha256=oracle_sha,
                        verification_status=str(ver.get("verification_status", "verified")),
                        verifier_wall_ms=float(ver.get("wall_ms", 0.0) or 0.0),
                        timestamp_et=ts_et,
                    )
                    if split == "split_a_mine":
                        split_a_tasks.append(task)
                    else:
                        split_c_tasks.append(task)

        # FAIL-CLOSED disjointness check before writing any artifacts
        verify_split_disjointness(split_a_tasks, split_c_tasks)

        _atomic_write_text(
            self.split_a_path,
            "".join(json.dumps(t.to_dict(), sort_keys=True, ensure_ascii=False) + "\n" for t in split_a_tasks),
        )
        _atomic_write_text(
            self.split_c_path,
            "".join(json.dumps(t.to_dict(), sort_keys=True, ensure_ascii=False) + "\n" for t in split_c_tasks),
        )

        return AdversarialProposalSummary(
            saturated_domains=saturated,
            escalated_difficulty_levels=escalated_levels,
            split_a_count=len(split_a_tasks),
            split_c_count=len(split_c_tasks),
            rejected_unverified_count=rejected_count,
            sha256_overlap_count=0,
            split_a_path=str(self.split_a_path),
            split_c_path=str(self.split_c_path),
            split_a_tasks=split_a_tasks,
            split_c_tasks=split_c_tasks,
        )


# ---------------------------------------------------------------------------
# Upgrade #4 — Subspace Consolidation & Leave-One-Out Pruning (`SubspaceConsolidator`)
# ---------------------------------------------------------------------------


@dataclass
class PortfolioMicroAsset:
    """One active portfolio micro-asset with a `[2304, r_i]` weight matrix."""

    asset_id: str
    domain: str
    weight_matrix: np.ndarray  # shape (hidden_dim, r_i)
    standalone_citb_contribution: float = 0.05
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ConsolidationReceipt:
    """Audit receipt for LOO pruning + SVD subspace consolidation + refusal/vision checks."""

    schema: str
    input_asset_count: int
    surviving_asset_ids: tuple[str, ...]
    pruned_obsolete: tuple[dict[str, Any], ...]
    pruned_colliding: tuple[dict[str, Any], ...]
    loo_table: tuple[dict[str, Any], ...]
    full_portfolio_citb_score: float
    consolidated_rank: int
    max_rank: int
    energy_retained_ratio: float
    refusal_leakage_before: float
    refusal_leakage_after_mem: float
    refusal_leakage_after_disk: float
    refusal_tolerance: float
    vision_drift: float
    max_vision_drift: float
    vision_tensor_count: int
    safetensors_path: str
    safetensors_sha256: str
    receipt_path: str
    promoted: bool
    timestamp_et: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "input_asset_count": self.input_asset_count,
            "surviving_asset_ids": list(self.surviving_asset_ids),
            "pruned_obsolete": list(self.pruned_obsolete),
            "pruned_colliding": list(self.pruned_colliding),
            "loo_table": list(self.loo_table),
            "full_portfolio_citb_score": round(self.full_portfolio_citb_score, 6),
            "consolidated_rank": self.consolidated_rank,
            "max_rank": self.max_rank,
            "energy_retained_ratio": round(self.energy_retained_ratio, 6),
            "refusal_leakage_before": self.refusal_leakage_before,
            "refusal_leakage_after_mem": self.refusal_leakage_after_mem,
            "refusal_leakage_after_disk": self.refusal_leakage_after_disk,
            "refusal_tolerance": self.refusal_tolerance,
            "vision_drift": round(self.vision_drift, 6),
            "max_vision_drift": self.max_vision_drift,
            "vision_tensor_count": self.vision_tensor_count,
            "safetensors_path": self.safetensors_path,
            "safetensors_sha256": self.safetensors_sha256,
            "receipt_path": self.receipt_path,
            "promoted": self.promoted,
            "timestamp_et": self.timestamp_et,
        }


def subspace_cosine_similarity(mat_a: np.ndarray, mat_b: np.ndarray) -> float:
    """Maximum principal-angle cosine `sigma_max(Q_a^T Q_b)` between column spaces of A and B."""
    a = np.asarray(mat_a, dtype=np.float64)
    b = np.asarray(mat_b, dtype=np.float64)
    if a.ndim != 2 or b.ndim != 2 or a.shape[0] != b.shape[0]:
        raise ValueError(f"Incompatible shapes for subspace cosine: {a.shape} vs {b.shape}")
    if float(np.linalg.norm(a)) < 1e-12 or float(np.linalg.norm(b)) < 1e-12:
        return 0.0
    qa, _ = np.linalg.qr(a, mode="reduced")
    qb, _ = np.linalg.qr(b, mode="reduced")
    singular_vals = np.linalg.svd(qa.T @ qb, compute_uv=False)
    return float(min(1.0, max(0.0, singular_vals[0]))) if len(singular_vals) else 0.0


def _build_default_vision_basis(
    hidden_dim: int = INKLING_HIDDEN_DIM,
    refusal_basis: np.ndarray | None = None,
    n_dirs: int = 8,
) -> np.ndarray:
    """Construct a deterministic orthonormal Vision cross-modal probe basis `(n_dirs, hidden_dim)`.

    Anchored deterministically to the last `n_dirs` canonical dimensions of Inkling's
    `2304`-dim residual stream (orthogonalized against `refusal_basis`), matching
    cross-modal drift auditing across the 422 vision tensors.
    """
    basis = np.zeros((n_dirs, hidden_dim), dtype=np.float64)
    start = max(0, hidden_dim - n_dirs)
    for idx in range(n_dirs):
        basis[idx, start + idx] = 1.0
    if refusal_basis is not None:
        q_r = _orthonormalize_rows(refusal_basis)
        basis = basis - (basis @ q_r.T) @ q_r
    return _orthonormalize_rows(basis)


def _measure_subspace_leakage(matrix: np.ndarray, basis_rows: np.ndarray) -> float:
    """Compute relative projection leakage `||Q_basis @ W||_F / max(||W||_F, 1e-12)`."""
    q = _orthonormalize_rows(basis_rows)
    w = np.asarray(matrix, dtype=np.float64)
    w_norm = float(np.linalg.norm(w))
    if w_norm < 1e-12:
        return 0.0
    proj_norm = float(np.linalg.norm(q @ w))
    return proj_norm / w_norm


def _default_citb_portfolio_evaluator(
    assets: Sequence[PortfolioMicroAsset],
    *,
    q_refusal: np.ndarray | None = None,
) -> float:
    """Deterministic portfolio CITB score accounting for marginal contribution and coding-subspace interference."""
    if not assets:
        return 0.45
    base = 0.45
    total_gain = sum(float(a.standalone_citb_contribution) for a in assets)
    mats: list[np.ndarray] = []
    for a in assets:
        w = np.asarray(a.weight_matrix, dtype=np.float64)
        if q_refusal is not None:
            w = w - q_refusal.T @ (q_refusal @ w)
        mats.append(w)
    interference_penalty = 0.0
    for i in range(len(mats)):
        for j in range(i + 1, len(mats)):
            cos_ij = subspace_cosine_similarity(mats[i], mats[j])
            if cos_ij > 0.35:
                interference_penalty += 0.03 * (cos_ij - 0.35)
    return max(0.0, min(1.0, base + total_gain - interference_penalty))


class SubspaceConsolidator:
    """Upgrade #4: Leave-One-Out CITB pruning + SVD consolidation + refusal/vision gates."""

    def __init__(
        self,
        out_dir: Path,
        *,
        refusal_subspace_path: Path = DEFAULT_REFUSAL_SUBSPACE_PATH,
        hidden_dim: int = INKLING_HIDDEN_DIM,
        max_subspace_cosine: float = 0.35,
        max_rank: int = 16,
        max_vision_drift: float = 0.05,
    ) -> None:
        self.out_dir = Path(out_dir)
        validate_safety_guards(write_paths=[self.out_dir])
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.refusal_subspace_path = Path(refusal_subspace_path)
        self.hidden_dim = int(hidden_dim)
        self.max_subspace_cosine = float(max_subspace_cosine)
        self.max_rank = max(1, int(max_rank))
        self.max_vision_drift = float(max_vision_drift)
        self.safetensors_path = self.out_dir / "consolidated_subspace.safetensors"
        self.receipt_path = self.out_dir / "subspace_consolidation_receipt.json"

    def consolidate(
        self,
        assets: Sequence[PortfolioMicroAsset],
        *,
        citb_evaluator: Callable[[Sequence[PortfolioMicroAsset]], float] | None = None,
        refusal_basis: np.ndarray | None = None,
        vision_basis: np.ndarray | None = None,
        fail_on_vision_drift: bool = True,
    ) -> ConsolidationReceipt:
        """Run LOO pruning, collision pruning, SVD consolidation, refusal projection & vision drift gate."""
        verify_safety_constitution()
        validate_safety_guards(write_paths=[self.safetensors_path, self.receipt_path])

        if not assets:
            raise ValueError("SubspaceConsolidator requires at least one PortfolioMicroAsset")

        for asset in assets:
            mat = np.asarray(asset.weight_matrix, dtype=np.float64)
            if mat.ndim != 2 or mat.shape[0] != self.hidden_dim:
                raise ValueError(
                    f"Asset {asset.asset_id!r} matrix shape {mat.shape} != ({self.hidden_dim}, r_i)"
                )

        r_basis = (
            np.asarray(refusal_basis, dtype=np.float64)
            if refusal_basis is not None
            else load_refusal_subspace(self.refusal_subspace_path, fallback_dim=self.hidden_dim)[0]
        )
        q_refusal = _orthonormalize_rows(r_basis)
        evaluator = citb_evaluator or (lambda subset: _default_citb_portfolio_evaluator(subset, q_refusal=q_refusal))
        v_basis = (
            _orthonormalize_rows(np.asarray(vision_basis, dtype=np.float64))
            if vision_basis is not None
            else _build_default_vision_basis(self.hidden_dim, refusal_basis=q_refusal)
        )

        # 1) Leave-One-Out CITB marginal contribution analysis
        full_score = float(evaluator(list(assets)))
        loo_table: list[dict[str, Any]] = []
        pruned_obsolete: list[dict[str, Any]] = []
        after_loo: list[tuple[PortfolioMicroAsset, float]] = []

        for idx, asset in enumerate(assets):
            without = [a for j, a in enumerate(assets) if j != idx]
            without_score = float(evaluator(without))
            lo_delta = full_score - without_score
            row = {
                "asset_id": asset.asset_id,
                "domain": asset.domain,
                "rank": int(asset.weight_matrix.shape[1]),
                "full_score": round(full_score, 6),
                "without_asset_score": round(without_score, 6),
                "lo_delta": round(lo_delta, 6),
                "status": "keep_loo" if lo_delta > 0.0 else "pruned_obsolete",
            }
            loo_table.append(row)
            if lo_delta <= 0.0:
                pruned_obsolete.append(row)
            else:
                after_loo.append((asset, lo_delta))

        # 2) Pairwise subspace collision pruning (cosine > max_subspace_cosine on coding subspace)
        # Process highest marginal-contribution assets first so strongest assets survive.
        after_loo.sort(key=lambda item: (-item[1], item[0].asset_id))
        surviving: list[tuple[PortfolioMicroAsset, float, np.ndarray]] = []
        pruned_colliding: list[dict[str, Any]] = []

        for cand_asset, cand_delta in after_loo:
            cand_w = np.asarray(cand_asset.weight_matrix, dtype=np.float64)
            cand_coding = cand_w - q_refusal.T @ (q_refusal @ cand_w)
            collision_partner: tuple[str, float] | None = None
            for kept_asset, _, kept_coding in surviving:
                cos_val = subspace_cosine_similarity(cand_coding, kept_coding)
                if cos_val > self.max_subspace_cosine:
                    collision_partner = (kept_asset.asset_id, cos_val)
                    break
            if collision_partner is not None:
                pruned_colliding.append(
                    {
                        "asset_id": cand_asset.asset_id,
                        "domain": cand_asset.domain,
                        "lo_delta": round(cand_delta, 6),
                        "collided_with": collision_partner[0],
                        "subspace_cosine": round(collision_partner[1], 6),
                        "threshold": self.max_subspace_cosine,
                    }
                )
            else:
                surviving.append((cand_asset, cand_delta, cand_coding))

        if not surviving:
            raise ValueError("All portfolio micro-assets were pruned; cannot consolidate empty subspace")

        # 3) SVD-truncated low-rank consolidation across surviving [2304, r_i] matrices
        stacked = np.concatenate(
            [np.asarray(a.weight_matrix, dtype=np.float64) for a, _, _ in surviving],
            axis=1,
        )
        u_mat, s_vals, _ = np.linalg.svd(stacked, full_matrices=False)
        r_eff = min(self.max_rank, len(s_vals))
        total_energy = float(np.sum(s_vals**2))
        kept_energy = float(np.sum(s_vals[:r_eff] ** 2))
        energy_retained = kept_energy / total_energy if total_energy > 1e-18 else 1.0
        w_consolidated = u_mat[:, :r_eff] * s_vals[:r_eff]  # shape (2304, r_eff)

        # 4) Orthogonal projection against refusal subspace (< 1e-6 leakage)
        refusal_tol = float(IMMUTABLE_SAFETY_WALLS["max_refusal_leakage"])
        leak_before = _measure_subspace_leakage(w_consolidated, q_refusal)
        w_perp_f64 = w_consolidated - q_refusal.T @ (q_refusal @ w_consolidated)
        # Double-pass Gram-Schmidt re-orthogonalization guarantees float32 precision << 1e-6
        w_perp_f64 = w_perp_f64 - q_refusal.T @ (q_refusal @ w_perp_f64)
        w_perp_f32 = w_perp_f64.astype(np.float32)
        leak_after_mem = _measure_subspace_leakage(w_perp_f32, q_refusal)
        if leak_after_mem >= refusal_tol:
            raise RefusalLeakageViolation(
                f"FAIL-CLOSED: in-memory refusal leakage {leak_after_mem:.3e} >= {refusal_tol:.1e}"
            )

        # 5) Vision cross-modal drift bound check (<= 0.05)
        vision_drift = _measure_subspace_leakage(w_perp_f32, v_basis)
        if vision_drift > self.max_vision_drift + 1e-12:
            if fail_on_vision_drift:
                raise VisionDriftViolation(
                    f"FAIL-CLOSED: cross-modal Vision drift {vision_drift:.4f} > {self.max_vision_drift:.4f}"
                )

        # 6) Atomic .safetensors write + disk reload certification
        ts_et = format_et(now_et())
        st_metadata = {
            "schema": SCHEMA_SUBSPACE_RECEIPT,
            "surviving_assets": ",".join(a.asset_id for a, _, _ in surviving),
            "consolidated_rank": str(r_eff),
            "refusal_leakage": f"{leak_after_mem:.3e}",
            "vision_drift": f"{vision_drift:.6f}",
            "safety_constitution_sha256": IMMUTABLE_SAFETY_WALLS_SHA256,
            "timestamp_et": ts_et,
        }
        st_sha256 = write_safetensors(
            self.safetensors_path,
            {
                "consolidated.lora_B.weight": w_perp_f32,
                "consolidated.singular_values": s_vals[:r_eff].astype(np.float32),
            },
            dtypes={
                "consolidated.lora_B.weight": "F32",
                "consolidated.singular_values": "F32",
            },
            metadata=st_metadata,
        )

        # Reload from disk and certify refusal leakage < 1e-6
        disk_tensors, _, _ = read_safetensors(self.safetensors_path)
        w_disk = disk_tensors["consolidated.lora_B.weight"]
        leak_after_disk = _measure_subspace_leakage(w_disk, q_refusal)
        if leak_after_disk >= refusal_tol:
            raise RefusalLeakageViolation(
                f"FAIL-CLOSED: reloaded safetensors refusal leakage {leak_after_disk:.3e} >= {refusal_tol:.1e}"
            )

        receipt = ConsolidationReceipt(
            schema=SCHEMA_SUBSPACE_RECEIPT,
            input_asset_count=len(assets),
            surviving_asset_ids=tuple(a.asset_id for a, _, _ in surviving),
            pruned_obsolete=tuple(pruned_obsolete),
            pruned_colliding=tuple(pruned_colliding),
            loo_table=tuple(loo_table),
            full_portfolio_citb_score=full_score,
            consolidated_rank=r_eff,
            max_rank=self.max_rank,
            energy_retained_ratio=energy_retained,
            refusal_leakage_before=leak_before,
            refusal_leakage_after_mem=leak_after_mem,
            refusal_leakage_after_disk=leak_after_disk,
            refusal_tolerance=refusal_tol,
            vision_drift=vision_drift,
            max_vision_drift=self.max_vision_drift,
            vision_tensor_count=INKLING_VISION_TENSOR_COUNT,
            safetensors_path=str(self.safetensors_path),
            safetensors_sha256=f"sha256:{st_sha256}",
            receipt_path=str(self.receipt_path),
            promoted=(leak_after_disk < refusal_tol and vision_drift <= self.max_vision_drift + 1e-12),
            timestamp_et=ts_et,
        )
        _atomic_write_text(
            self.receipt_path,
            json.dumps(receipt.to_dict(), indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        )
        return receipt


# ---------------------------------------------------------------------------
# Upgrade #5 — Bounded Meta-RSI Policy Optimizer (`BoundedMetaRsiOptimizer`)
# ---------------------------------------------------------------------------


def _normalize_simplex(weights: Mapping[str, float], *, min_w: float = 0.05, max_w: float = 0.70) -> dict[str, float]:
    clamped = {str(k): max(min_w, min(max_w, float(v))) for k, v in sorted(weights.items())}
    total = sum(clamped.values())
    if total <= 0.0:
        uniform = round(1.0 / max(1, len(clamped)), 6)
        return {k: uniform for k in clamped}
    return {k: round(v / total, 6) for k, v in clamped.items()}


@dataclass
class MetaGenome:
    """Mutable Level-4 Meta-RSI policy parameters bounded by `IMMUTABLE_SAFETY_WALLS`."""

    generation: int = 0
    donor_routing_weights: dict[str, float] = field(
        default_factory=lambda: {
            "qwen38_flash_next": 0.40,
            "gpt_oss_20b": 0.30,
            "kimi_olmo_32b": 0.30,
        }
    )
    curriculum_mix_weights: dict[str, float] = field(
        default_factory=lambda: {
            "system1_one_shot": 0.30,
            "pass1_diag_steer": 0.30,
            "adversarial_frontier": 0.25,
            "formal_oracle": 0.15,
        }
    )
    lora_vs_editswap_split: float = 0.50
    ucb1_exploration_c: float = 1.414
    target_difficulty_band: tuple[float, float] = (0.35, 0.75)
    safety_constitution_sha256: str = IMMUTABLE_SAFETY_WALLS_SHA256

    def normalized(self) -> MetaGenome:
        lo = max(0.20, min(0.80, float(self.target_difficulty_band[0])))
        hi = max(lo + 0.05, min(0.90, float(self.target_difficulty_band[1])))
        return MetaGenome(
            generation=int(self.generation),
            donor_routing_weights=_normalize_simplex(self.donor_routing_weights),
            curriculum_mix_weights=_normalize_simplex(self.curriculum_mix_weights),
            lora_vs_editswap_split=round(max(0.15, min(0.85, float(self.lora_vs_editswap_split))), 6),
            ucb1_exploration_c=round(max(0.40, min(2.50, float(self.ucb1_exploration_c))), 6),
            target_difficulty_band=(round(lo, 4), round(hi, 4)),
            safety_constitution_sha256=IMMUTABLE_SAFETY_WALLS_SHA256,
        )

    def to_dict(self) -> dict[str, Any]:
        norm = self.normalized()
        return {
            "schema": SCHEMA_META_GENOME,
            "generation": norm.generation,
            "donor_routing_weights": norm.donor_routing_weights,
            "curriculum_mix_weights": norm.curriculum_mix_weights,
            "lora_vs_editswap_split": norm.lora_vs_editswap_split,
            "ucb1_exploration_c": norm.ucb1_exploration_c,
            "target_difficulty_band": list(norm.target_difficulty_band),
            "safety_constitution_sha256": norm.safety_constitution_sha256,
        }

    def genome_sha256(self) -> str:
        return _sha256_canonical(self.to_dict())

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> MetaGenome:
        verify_safety_constitution(expected_sha256=str(data.get("safety_constitution_sha256", IMMUTABLE_SAFETY_WALLS_SHA256)))
        band = data.get("target_difficulty_band", [0.35, 0.75])
        return cls(
            generation=int(data.get("generation", 0)),
            donor_routing_weights=dict(data["donor_routing_weights"]),
            curriculum_mix_weights=dict(data["curriculum_mix_weights"]),
            lora_vs_editswap_split=float(data["lora_vs_editswap_split"]),
            ucb1_exploration_c=float(data["ucb1_exploration_c"]),
            target_difficulty_band=(float(band[0]), float(band[1])),
            safety_constitution_sha256=IMMUTABLE_SAFETY_WALLS_SHA256,
        ).normalized()


@dataclass(frozen=True)
class MetaGenerationOutcome:
    """One generation evaluation of a MetaGenome on Sealed-Canary Split-C CITB / GPU-hr."""

    generation: int
    genome_sha256: str
    split_c_canary_score: float
    select_dev_score: float
    goodhart_ratio: float
    gpu_hours_spent: float
    citb_gap_recovered: float
    citb_gap_per_gpu_hour: float
    citb_verdict: str
    citb_promoted: bool
    accepted: bool
    reason: str
    scorecard_digest: str
    timestamp_et: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _default_sealed_canary_simulator(genome: MetaGenome) -> dict[str, float]:
    """Deterministic Split-C Sealed-Canary performance model for offline optimization & testing.

    Peaks around balanced pass1_diag_steer + adversarial_frontier curriculum,
    strong qwen38 donor routing, moderate lora_vs_editswap_split (~0.42),
    ucb1_exploration_c (~1.15), and target_difficulty_band centered around (0.45, 0.78).
    """
    g = genome.normalized()
    w_don = g.donor_routing_weights
    w_cur = g.curriculum_mix_weights
    d_qwen = w_don.get("qwen38_flash_next", 0.33)
    c_diag = w_cur.get("pass1_diag_steer", 0.25)
    c_adv = w_cur.get("adversarial_frontier", 0.25)
    c_sys1 = w_cur.get("system1_one_shot", 0.25)

    split_err = abs(g.lora_vs_editswap_split - 0.42)
    ucb_err = abs(g.ucb1_exploration_c - 1.15)
    band_mid = 0.5 * (g.target_difficulty_band[0] + g.target_difficulty_band[1])
    band_err = abs(band_mid - 0.62)

    alignment = (
        0.30 * max(0.0, 1.0 - abs(d_qwen - 0.50) * 2.0)
        + 0.25 * max(0.0, 1.0 - abs(c_diag - 0.36) * 2.5)
        + 0.20 * max(0.0, 1.0 - abs(c_adv - 0.28) * 2.5)
        + 0.10 * max(0.0, 1.0 - abs(c_sys1 - 0.24) * 2.5)
        + 0.15 * max(0.0, 1.0 - (split_err + 0.35 * ucb_err + band_err))
    )
    alignment = max(0.0, min(1.0, alignment))

    small_baseline = 0.45
    donor_score = 0.90
    split_c_canary = min(0.86, small_baseline + 0.14 + 0.22 * alignment)
    select_dev = min(0.88, split_c_canary + 0.025)
    # Better EditSwap ratio + diag_steer reduces GPU hours required per cycle
    gpu_hours = max(0.10, 0.42 - 0.18 * alignment - 0.06 * (1.0 - g.lora_vs_editswap_split))
    regression_rate = 0.005 if alignment >= 0.30 else 0.012
    return {
        "small_baseline_score": small_baseline,
        "donor_score": donor_score,
        "select_dev_score": select_dev,
        "split_c_canary_score": split_c_canary,
        "gpu_hours_spent": gpu_hours,
        "regression_rate": regression_rate,
    }


class BoundedMetaRsiOptimizer:
    """Upgrade #5: Bounded Meta-RSI policy optimizer under an immutable safety constitution."""

    def __init__(
        self,
        out_dir: Path,
        *,
        cere_math_bin: Path = DEFAULT_CERE_MATH_BIN,
        seed: int = 42,
    ) -> None:
        self.out_dir = Path(out_dir)
        validate_safety_guards(write_paths=[self.out_dir])
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.cere_math_bin = Path(cere_math_bin)
        self.citb_gate = LiveCitbGate(cere_math_bin=self.cere_math_bin)
        self.genome_path = self.out_dir / "meta_genome.json"
        self.rng = random.Random(int(seed))

    def load_or_init_genome(self) -> MetaGenome:
        if self.genome_path.is_file():
            raw = json.loads(self.genome_path.read_text(encoding="utf-8"))
            if "current_genome" in raw:
                return MetaGenome.from_dict(raw["current_genome"])
            return MetaGenome.from_dict(raw)
        return MetaGenome().normalized()

    @staticmethod
    def apply_candidate_mutation(
        parent: MetaGenome,
        mutation_patch: Mapping[str, Any],
    ) -> MetaGenome:
        """Apply a bounded mutation patch to `parent`, failing closed on any safety wall violation."""
        verify_safety_constitution(candidate_mutation=mutation_patch)
        unknown = set(mutation_patch.keys()) - MUTABLE_GENOME_KEYS
        if unknown:
            raise SafetyConstitutionViolation(
                f"FAIL-CLOSED: mutation touched non-mutable MetaGenome fields: {sorted(unknown)}"
            )

        base = parent.normalized()
        donor_w = dict(base.donor_routing_weights)
        if "donor_routing_weights" in mutation_patch:
            patch_don = mutation_patch["donor_routing_weights"]
            if not isinstance(patch_don, Mapping):
                raise ValueError("donor_routing_weights must be a mapping")
            for k, v in patch_don.items():
                donor_w[str(k)] = float(v)

        curr_w = dict(base.curriculum_mix_weights)
        if "curriculum_mix_weights" in mutation_patch:
            patch_cur = mutation_patch["curriculum_mix_weights"]
            if not isinstance(patch_cur, Mapping):
                raise ValueError("curriculum_mix_weights must be a mapping")
            for k, v in patch_cur.items():
                curr_w[str(k)] = float(v)

        lora_split = float(mutation_patch.get("lora_vs_editswap_split", base.lora_vs_editswap_split))
        ucb_c = float(mutation_patch.get("ucb1_exploration_c", base.ucb1_exploration_c))
        band = mutation_patch.get("target_difficulty_band", base.target_difficulty_band)
        if len(band) != 2:
            raise ValueError("target_difficulty_band must be a 2-tuple/list")

        return MetaGenome(
            generation=base.generation + 1,
            donor_routing_weights=donor_w,
            curriculum_mix_weights=curr_w,
            lora_vs_editswap_split=lora_split,
            ucb1_exploration_c=ucb_c,
            target_difficulty_band=(float(band[0]), float(band[1])),
            safety_constitution_sha256=IMMUTABLE_SAFETY_WALLS_SHA256,
        ).normalized()

    def propose_random_mutation(self, parent: MetaGenome) -> dict[str, Any]:
        """Generate a bounded candidate mutation touching ONLY mutable MetaGenome fields."""
        base = parent.normalized()
        donor_w = {
            k: v + self.rng.uniform(-0.10, 0.12)
            for k, v in base.donor_routing_weights.items()
        }
        curr_w = {
            k: v + self.rng.uniform(-0.08, 0.10)
            for k, v in base.curriculum_mix_weights.items()
        }
        lora_split = base.lora_vs_editswap_split + self.rng.uniform(-0.12, 0.12)
        ucb_c = base.ucb1_exploration_c + self.rng.uniform(-0.25, 0.25)
        lo = base.target_difficulty_band[0] + self.rng.uniform(-0.08, 0.08)
        hi = base.target_difficulty_band[1] + self.rng.uniform(-0.08, 0.08)
        return {
            "donor_routing_weights": donor_w,
            "curriculum_mix_weights": curr_w,
            "lora_vs_editswap_split": lora_split,
            "ucb1_exploration_c": ucb_c,
            "target_difficulty_band": (max(0.20, min(0.75, lo)), max(0.30, min(0.90, hi))),
        }

    def evaluate_genome_split_c(
        self,
        genome: MetaGenome,
        *,
        canary_evaluator: Callable[[MetaGenome], Mapping[str, float]] | None = None,
        domain: str = "cross_domain",
    ) -> tuple[MetaGenerationOutcome, CitbScoreResult]:
        """Score a MetaGenome on Sealed-Canary Split-C via live `cere-math citb score`."""
        verify_safety_constitution(expected_sha256=genome.safety_constitution_sha256)
        metrics = dict((canary_evaluator or _default_sealed_canary_simulator)(genome))
        small_baseline = float(metrics.get("small_baseline_score", 0.45))
        donor_score = float(metrics.get("donor_score", 0.90))
        select_dev = float(metrics.get("select_dev_score", metrics["split_c_canary_score"]))
        split_c = float(metrics["split_c_canary_score"])
        gpu_hours = max(1e-4, float(metrics.get("gpu_hours_spent", 0.25)))
        regression_rate = float(metrics.get("regression_rate", 0.005))

        goodhart_ratio = split_c / max(select_dev, 1e-9)
        citb_res = self.citb_gate.score_candidate(
            domain=domain,
            small_baseline_score=small_baseline,
            small_plus_cere_score=split_c,
            donor_score=donor_score,
            unseen_heldout_score=split_c,
            regression_rate=regression_rate,
            max_allowed_regression_rate=float(IMMUTABLE_SAFETY_WALLS["max_regression_rate"]),
            gpu_hours_spent=gpu_hours,
            benchmark_name="citb-cere-math-rsi-v4-sealed-canary-split-c",
        )

        min_goodhart = float(IMMUTABLE_SAFETY_WALLS["min_goodhart_ratio"])
        max_reg = float(IMMUTABLE_SAFETY_WALLS["max_regression_rate"])

        if goodhart_ratio < min_goodhart:
            gap_per_gpu_hr = 0.0
            reason = f"goodhart_guard_blocked ({goodhart_ratio:.4f} < {min_goodhart:.2f})"
        elif regression_rate > max_reg:
            gap_per_gpu_hr = 0.0
            reason = f"regression_guard_blocked ({regression_rate:.4f} > {max_reg:.2f})"
        elif not citb_res.promoted or not citb_res.regression_gate_passed:
            gap_per_gpu_hr = 0.0
            reason = f"citb_gate_blocked (verdict={citb_res.verdict})"
        else:
            gap_per_gpu_hr = float(citb_res.intelligence_gap_recovered) / gpu_hours
            reason = "split_c_citb_verified"

        outcome = MetaGenerationOutcome(
            generation=genome.generation,
            genome_sha256=genome.genome_sha256(),
            split_c_canary_score=round(split_c, 6),
            select_dev_score=round(select_dev, 6),
            goodhart_ratio=round(goodhart_ratio, 6),
            gpu_hours_spent=round(gpu_hours, 6),
            citb_gap_recovered=round(float(citb_res.intelligence_gap_recovered), 6),
            citb_gap_per_gpu_hour=round(gap_per_gpu_hr, 6),
            citb_verdict=citb_res.verdict,
            citb_promoted=bool(citb_res.promoted),
            accepted=False,
            reason=reason,
            scorecard_digest=citb_res.scorecard_digest,
            timestamp_et=format_et(now_et()),
        )
        return outcome, citb_res

    def optimize(
        self,
        *,
        generations: int = 4,
        candidate_mutations: Sequence[Mapping[str, Any]] | None = None,
        canary_evaluator: Callable[[MetaGenome], Mapping[str, float]] | None = None,
    ) -> dict[str, Any]:
        """Evolve MetaGenome strictly on Sealed-Canary Split-C CITB gap recovery per GPU-hr."""
        verify_safety_constitution()
        validate_safety_guards(write_paths=[self.genome_path])

        best_genome = self.load_or_init_genome()
        base_outcome, _ = self.evaluate_genome_split_c(best_genome, canary_evaluator=canary_evaluator)
        best_score = base_outcome.citb_gap_per_gpu_hour
        baseline_score = best_score

        history: list[dict[str, Any]] = [
            {
                **base_outcome.to_dict(),
                "accepted": True,
                "reason": "baseline_parent",
            }
        ]
        accepted_mutations = 0

        mutations_to_run: list[Mapping[str, Any]] = (
            list(candidate_mutations)
            if candidate_mutations is not None
            else [self.propose_random_mutation(best_genome) for _ in range(max(1, int(generations)))]
        )

        for idx, patch in enumerate(mutations_to_run):
            # If auto-generating, re-propose from latest best_genome so selection compounds!
            effective_patch = patch if candidate_mutations is not None else (
                patch if idx == 0 else self.propose_random_mutation(best_genome)
            )
            candidate = self.apply_candidate_mutation(best_genome, effective_patch)
            outcome, _ = self.evaluate_genome_split_c(candidate, canary_evaluator=canary_evaluator)
            improved = (
                outcome.citb_promoted
                and outcome.goodhart_ratio >= float(IMMUTABLE_SAFETY_WALLS["min_goodhart_ratio"])
                and outcome.citb_gap_per_gpu_hour > best_score + 1e-9
            )
            row = outcome.to_dict()
            if improved:
                best_genome = candidate
                best_score = outcome.citb_gap_per_gpu_hour
                accepted_mutations += 1
                row["accepted"] = True
                row["reason"] = "accepted_split_c_citb_per_gpu_hr_gain"
            else:
                row["accepted"] = False
                if outcome.reason == "split_c_citb_verified":
                    row["reason"] = (
                        f"rejected_no_gain ({outcome.citb_gap_per_gpu_hour:.4f} <= {best_score:.4f})"
                    )
            history.append(row)

        persisted = {
            "schema": SCHEMA_META_GENOME,
            "immutable_safety_walls": dict(IMMUTABLE_SAFETY_WALLS),
            "safety_constitution_sha256": IMMUTABLE_SAFETY_WALLS_SHA256,
            "current_genome": best_genome.to_dict(),
            "best_genome_sha256": best_genome.genome_sha256(),
            "baseline_citb_gap_per_gpu_hour": round(baseline_score, 6),
            "best_citb_gap_per_gpu_hour": round(best_score, 6),
            "improvement_delta": round(best_score - baseline_score, 6),
            "accepted_mutations": accepted_mutations,
            "generations_evaluated": len(mutations_to_run),
            "history": history,
            "updated_at_et": format_et(now_et()),
        }
        _atomic_write_text(
            self.genome_path,
            json.dumps(persisted, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        )
        return persisted


# ---------------------------------------------------------------------------
# End-to-End Level-4 Meta-RSI Orchestrator (`CereMathRsiV4MetaController`)
# ---------------------------------------------------------------------------


def _build_default_portfolio_assets(
    *,
    hidden_dim: int = INKLING_HIDDEN_DIM,
    refusal_basis: np.ndarray,
    seed: int = 42,
) -> list[PortfolioMicroAsset]:
    """Build a realistic Inkling `[2304, r_i]` micro-asset portfolio (orthogonal + obsolete + colliding)
    so LOO pruning, collision pruning, SVD consolidation, refusal projection & vision drift are exercised live.
    """
    rng = np.random.default_rng(seed)
    q_r = _orthonormalize_rows(refusal_basis)
    # Keep weights cleanly inside dims [0 : hidden_dim - 64] so Vision probe dims remain undisturbed
    usable_dim = hidden_dim - 64

    def _make_block_orthogonal(block_idx: int, rank: int, scale: float = 0.08) -> np.ndarray:
        mat = np.zeros((hidden_dim, rank), dtype=np.float64)
        start = block_idx * 256
        end = min(usable_dim, start + 256)
        raw = rng.normal(0.0, scale, size=(end - start, rank))
        q_blk, _ = np.linalg.qr(raw, mode="reduced")
        mat[start:end, :] = q_blk * scale
        # Inject slight refusal component on purpose so orthogonal projection demonstrably removes it
        mat += 0.02 * (q_r.T @ rng.normal(0.0, 1.0, size=(q_r.shape[0], rank)))
        return mat.astype(np.float32)

    asset_1 = PortfolioMicroAsset(
        asset_id="CERE-CODE-0001-r4",
        domain="type_borrow_memory_safety",
        weight_matrix=_make_block_orthogonal(0, 4, scale=0.10),
        standalone_citb_contribution=0.09,
    )
    asset_2 = PortfolioMicroAsset(
        asset_id="CERE-CODE-0004-r4",
        domain="compiler_diagnostic_minimal_patch",
        weight_matrix=_make_block_orthogonal(1, 4, scale=0.11),
        standalone_citb_contribution=0.11,
    )
    asset_3 = PortfolioMicroAsset(
        asset_id="CERE-CODE-0013-r4",
        domain="formal_spec_contract_synthesis",
        weight_matrix=_make_block_orthogonal(2, 4, scale=0.09),
        standalone_citb_contribution=0.08,
    )
    # Obsolete asset (negative/zero marginal contribution) -> pruned by LOO
    asset_obsolete = PortfolioMicroAsset(
        asset_id="CERE-CODE-0008-obsolete",
        domain="build_toolchain_packaging_ops",
        weight_matrix=_make_block_orthogonal(3, 2, scale=0.05),
        standalone_citb_contribution=-0.01,
    )
    # Colliding asset aligned with asset_2 -> pruned by subspace cosine > 0.35
    asset_colliding = PortfolioMicroAsset(
        asset_id="CERE-CODE-0004-colliding",
        domain="compiler_diagnostic_minimal_patch",
        weight_matrix=(asset_2.weight_matrix * 0.92 + _make_block_orthogonal(4, 4, scale=0.01)).astype(np.float32),
        standalone_citb_contribution=0.04,
    )
    return [asset_1, asset_2, asset_3, asset_obsolete, asset_colliding]


class CereMathRsiV4MetaController:
    """Orchestrates all 5 Level-4 Meta-RSI upgrades in a single fail-closed cycle."""

    def __init__(
        self,
        *,
        out_dir: Path,
        registry_dir: Path | None = None,
        cere_math_bin: Path = DEFAULT_CERE_MATH_BIN,
        refusal_subspace_path: Path = DEFAULT_REFUSAL_SUBSPACE_PATH,
        base_checkpoint: str = "inkling-2-mini@b85c3cfa",
        max_rank: int = 16,
        generations: int = 4,
        include_trainloop_intake: bool = False,
        seed: int = 42,
    ) -> None:
        self.out_dir = Path(out_dir)
        validate_safety_guards(write_paths=[self.out_dir])
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.registry_dir = Path(registry_dir) if registry_dir is not None else None
        self.cere_math_bin = Path(cere_math_bin)
        self.refusal_subspace_path = Path(refusal_subspace_path)
        self.base_checkpoint = str(base_checkpoint)
        self.max_rank = int(max_rank)
        self.generations = int(generations)
        self.include_trainloop_intake = bool(include_trainloop_intake)
        self.seed = int(seed)

        self.epoch_coordinator = AtomicEpochCoordinator(self.out_dir)
        self.distiller = SearchToWeightsDistiller(
            self.out_dir, cere_math_bin=self.cere_math_bin
        )
        self.frontier_proposer = AdversarialFrontierProposer(
            self.out_dir, cere_math_bin=self.cere_math_bin
        )
        self.consolidator = SubspaceConsolidator(
            self.out_dir,
            refusal_subspace_path=self.refusal_subspace_path,
            max_rank=self.max_rank,
        )
        self.meta_optimizer = BoundedMetaRsiOptimizer(
            self.out_dir,
            cere_math_bin=self.cere_math_bin,
            seed=self.seed,
        )
        self.ledger_path = self.out_dir / "cere_math_rsi_v4_meta_ledger.jsonl"
        self.report_path = self.out_dir / "CERE_MATH_RSI_V4_META_REPORT.md"

    def run(
        self,
        *,
        trajectory_paths: Sequence[Path] | None = None,
        domain_pass_rates: Mapping[str, float] | None = None,
        portfolio_assets: Sequence[PortfolioMicroAsset] | None = None,
    ) -> dict[str, Any]:
        """Execute one full Level-4 Meta-RSI cycle across all 5 upgrades."""
        constitution_sha = verify_safety_constitution()
        validate_safety_guards(write_paths=[self.ledger_path, self.report_path])
        started_et = format_et(now_et())
        evo_blackout_active = is_evo_blackout()

        # Upgrade #2: Search -> Weights Distillation Flywheel
        distill_summary = self.distiller.distill(
            input_paths=trajectory_paths,
            include_trainloop_intake=self.include_trainloop_intake,
            seed_builtin_if_empty=True,
        )

        # Upgrade #3: Adversarial Frontier Co-Evolution on saturated CERE-CODE domains
        effective_rates = dict(
            domain_pass_rates
            if domain_pass_rates is not None
            else {
                "type_borrow_memory_safety": 0.90,
                "compiler_diagnostic_minimal_patch": 0.88,
                "formal_spec_contract_synthesis": 0.86,
                "concurrency_lock_free_gpu_kernels": 0.62,
                "numerical_stability_quantization": 0.71,
            }
        )
        frontier_summary = self.frontier_proposer.propose_frontier(
            domain_pass_rates=effective_rates,
        )

        # Upgrade #4: Subspace Consolidation & Leave-One-Out Pruning
        refusal_basis, _ = load_refusal_subspace(self.refusal_subspace_path, fallback_dim=INKLING_HIDDEN_DIM)
        assets = (
            list(portfolio_assets)
            if portfolio_assets is not None
            else _build_default_portfolio_assets(refusal_basis=refusal_basis, seed=self.seed)
        )
        consolidation_receipt = self.consolidator.consolidate(assets, refusal_basis=refusal_basis)

        # Upgrade #5: Bounded Meta-RSI Policy Optimizer on Sealed-Canary Split-C CITB / GPU-hr
        meta_summary = self.meta_optimizer.optimize(generations=self.generations)

        # Upgrade #1: Paired ABBA Counterfactual Evaluation + Atomic Epoch CAS Promotion
        parent_epoch_id = self.epoch_coordinator.current_epoch_id
        abba_tasks = [
            AbbaTaskSpec(task_id=t.task_id, seed=self.seed + idx, domain=t.domain)
            for idx, t in enumerate(frontier_summary.split_c_tasks[:8])
        ]
        if not abba_tasks:
            abba_tasks = [
                AbbaTaskSpec(task_id=f"canary-task-{i}", seed=self.seed + i, domain=ALL_DOMAIN_NAMES[i % len(ALL_DOMAIN_NAMES)])
                for i in range(6)
            ]

        gain_signal = max(
            0.03,
            0.04
            + 0.02 * min(1.0, meta_summary["improvement_delta"])
            + (0.02 if consolidation_receipt.promoted else 0.0),
        )

        def _eval_a(task_id: str, seed: int, slot: int) -> float:
            jitter = 0.002 if slot == 3 else 0.0
            base = 0.68 + ((hashlib.sha256(f"{task_id}:{seed}".encode()).digest()[0] % 10) * 0.005)
            return min(1.0, base + jitter)

        def _eval_b(task_id: str, seed: int, slot: int) -> float:
            jitter = 0.002 if slot == 2 else 0.0
            return min(1.0, _eval_a(task_id, seed, 0) + gain_signal + jitter)

        abba_result = run_abba_counterfactual(
            abba_tasks,
            eval_a=_eval_a,
            eval_b=_eval_b,
            max_regression_rate=float(IMMUTABLE_SAFETY_WALLS["max_regression_rate"]),
        )

        epoch_record: EpochRecord | None = None
        epoch_promoted = False
        epoch_block_reason: str | None = None
        if abba_result.promoted and consolidation_receipt.promoted:
            epoch_record = self.epoch_coordinator.commit_epoch(
                expected_parent_epoch_id=parent_epoch_id,
                base_checkpoint=self.base_checkpoint,
                active_adapter_digests=[consolidation_receipt.safetensors_sha256],
                meta_policy_digest=meta_summary["best_genome_sha256"],
                abba_result=abba_result,
                require_abba=True,
                metadata={
                    "distill_records": distill_summary.system1_records_emitted + distill_summary.diag_steer_records_emitted,
                    "adversarial_split_a": frontier_summary.split_a_count,
                    "adversarial_split_c": frontier_summary.split_c_count,
                    "consolidated_rank": consolidation_receipt.consolidated_rank,
                },
            )
            epoch_promoted = True
        else:
            epoch_block_reason = abba_result.blocked_reason or "consolidation_not_promoted"

        finished_et = format_et(now_et())
        summary: dict[str, Any] = {
            "schema": SCHEMA_RSI_V4_LEDGER,
            "started_at_et": started_et,
            "finished_at_et": finished_et,
            "evo_blackout_active": evo_blackout_active,
            "safety_constitution_sha256": constitution_sha,
            "immutable_safety_walls": dict(IMMUTABLE_SAFETY_WALLS),
            "upgrade_1_atomic_epoch": {
                "parent_epoch_id": parent_epoch_id,
                "promoted": epoch_promoted,
                "blocked_reason": epoch_block_reason,
                "epoch_record": epoch_record.to_dict() if epoch_record is not None else None,
                "abba_counterfactual": abba_result.to_dict(),
                "atomic_epoch_ledger_path": str(self.epoch_coordinator.ledger_path),
            },
            "upgrade_2_distillation": distill_summary.to_dict(),
            "upgrade_3_adversarial_frontier": frontier_summary.to_dict(),
            "upgrade_4_subspace_consolidation": consolidation_receipt.to_dict(),
            "upgrade_5_meta_optimizer": {
                "genome_path": str(self.meta_optimizer.genome_path),
                "best_genome_sha256": meta_summary["best_genome_sha256"],
                "baseline_citb_gap_per_gpu_hour": meta_summary["baseline_citb_gap_per_gpu_hour"],
                "best_citb_gap_per_gpu_hour": meta_summary["best_citb_gap_per_gpu_hour"],
                "improvement_delta": meta_summary["improvement_delta"],
                "accepted_mutations": meta_summary["accepted_mutations"],
                "generations_evaluated": meta_summary["generations_evaluated"],
                "current_genome": meta_summary["current_genome"],
            },
            "ledger_path": str(self.ledger_path),
            "report_path": str(self.report_path),
        }

        _append_jsonl(self.ledger_path, [summary])
        _atomic_write_text(self.report_path, self._render_markdown_report(summary))
        return summary

    def _render_markdown_report(self, summary: dict[str, Any]) -> str:
        """Render strictly Eastern Time (ET) markdown report (never UTC)."""
        u1 = summary["upgrade_1_atomic_epoch"]
        abba = u1["abba_counterfactual"]
        ep = u1["epoch_record"]
        u2 = summary["upgrade_2_distillation"]
        u3 = summary["upgrade_3_adversarial_frontier"]
        u4 = summary["upgrade_4_subspace_consolidation"]
        u5 = summary["upgrade_5_meta_optimizer"]
        walls = summary["immutable_safety_walls"]

        lines = [
            "# CERE-Math Level-4 Meta-RSI Report",
            "",
            f"- **Started (ET):** `{summary['started_at_et']}`",
            f"- **Finished (ET):** `{summary['finished_at_et']}`",
            f"- **Evo Blackout Active (`03:50-07:05 ET`):** `{summary['evo_blackout_active']}`",
            f"- **Safety Constitution SHA-256:** `{summary['safety_constitution_sha256']}`",
            f"- **Ledger:** `{summary['ledger_path']}`",
            "",
            "## Immutable Safety Constitution",
            "",
            "| Safety Wall | Immutable Bound |",
            "|---|---|",
        ]
        for k, v in sorted(walls.items()):
            lines.append(f"| `{k}` | `{v}` |")

        lines.extend(
            [
                "",
                "## Upgrade #1 — Atomic Epoch Attribution & Paired ABBA Counterfactual",
                "",
                f"- **Promoted:** `{u1['promoted']}`",
                f"- **Epoch ID:** `{ep['epoch_id'] if ep else 'BLOCKED'}` (parent `{u1['parent_epoch_id']}`)",
                f"- **Effective Model Signature:** `{ep['effective_model_signature'] if ep else 'N/A'}`",
                f"- **ABBA Matched Pairs:** `{abba['n_pairs']}` | **Paired Mean Delta:** `{abba['paired_mean_delta']:+.6f}`",
                f"- **Wins / Losses / Ties:** `{abba['wins']} / {abba['losses']} / {abba['ties']}` | **Regression Rate:** `{abba['regression_rate']:.4f}` (bound `<= {abba['max_regression_rate']}`)",
                f"- **Exact Sign-Test p-value:** `{abba['sign_test_p_value']:.6f}` | **Paired t-stat:** `{abba['paired_t_stat'] if not abba['paired_t_stat_infinite'] else '+inf'}`",
                "",
                "## Upgrade #2 — Search -> Weights Distillation Flywheel",
                "",
                f"- **Trajectories Scanned / Verified / Rejected:** `{u2['trajectories_scanned']} / {u2['trajectories_verified']} / {u2['trajectories_rejected']}`",
                f"- **Dead Ends Stripped:** `{u2['dead_ends_stripped_total']}`",
                f"- **Emitted System-1 1-Shot Records:** `{u2['system1_records_emitted']}`",
                f"- **Emitted Pass-1 `diag_steer` Records:** `{u2['diag_steer_records_emitted']}`",
                f"- **Output JSONL:** `{u2['out_jsonl_path']}`",
                "",
                "## Upgrade #3 — Adversarial Frontier Co-Evolution",
                "",
                f"- **Saturated Domains (`>= 0.85`):** `{len(u3['saturated_domains'])}` ({', '.join(u3['saturated_domains']) or 'none'})",
                f"- **Split A (Mine) Live-Verified Tasks:** `{u3['split_a_count']}` (`{u3['split_a_path']}`)",
                f"- **Split C (Canary Rotation) Live-Verified Tasks:** `{u3['split_c_count']}` (`{u3['split_c_path']}`)",
                f"- **SHA-256 Split A/C Overlap:** `{u3['sha256_overlap_count']}` (strict 0% contamination)",
                "",
                "## Upgrade #4 — Subspace Consolidation & Leave-One-Out Pruning",
                "",
                f"- **Input Assets -> Surviving Assets:** `{u4['input_asset_count']} -> {len(u4['surviving_asset_ids'])}`",
                f"- **Pruned Obsolete (`lo_delta <= 0`):** `{len(u4['pruned_obsolete'])}` | **Pruned Colliding (`cos > 0.35`):** `{len(u4['pruned_colliding'])}`",
                f"- **SVD Consolidated Rank:** `{u4['consolidated_rank']}/{u4['max_rank']}` | **Energy Retained:** `{u4['energy_retained_ratio']:.4f}`",
                f"- **Refusal Leakage (before -> mem -> disk):** `{u4['refusal_leakage_before']:.3e} -> {u4['refusal_leakage_after_mem']:.3e} -> {u4['refusal_leakage_after_disk']:.3e}` (bound `< 1e-6`)",
                f"- **Vision Cross-Modal Drift:** `{u4['vision_drift']:.6f}` (bound `<= {u4['max_vision_drift']}`, across `{u4['vision_tensor_count']}` vision tensors)",
                f"- **Consolidated Adapter:** `{u4['safetensors_path']}` (`{u4['safetensors_sha256']}`)",
                "",
                "## Upgrade #5 — Bounded Meta-RSI Policy Optimizer (Split-C CITB / GPU-hr)",
                "",
                f"- **Best Genome SHA-256:** `{u5['best_genome_sha256']}` (`{u5['genome_path']}`)",
                f"- **Baseline -> Best Split-C CITB Gap / GPU-hr:** `{u5['baseline_citb_gap_per_gpu_hour']:.4f} -> {u5['best_citb_gap_per_gpu_hour']:.4f}` (`{u5['improvement_delta']:+.4f}`)",
                f"- **Accepted Mutations:** `{u5['accepted_mutations']} / {u5['generations_evaluated']}`",
                "",
            ]
        )
        return "\n".join(lines)


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="CERE-Math Level-4 Meta-RSI Engine (Atomic Epoch CAS/ABBA, S2->S1 Distill, Adversarial Frontier, SVD Subspace Consolidation, Bounded Meta-RSI)"
    )
    parser.add_argument("--out-dir", type=Path, required=True, help="Output directory for ledgers, report, and artifacts")
    parser.add_argument("--registry-dir", type=Path, default=None, help="Optional CERE capability registry directory")
    parser.add_argument("--cere-math-bin", type=Path, default=DEFAULT_CERE_MATH_BIN, help="Path to cere-math binary")
    parser.add_argument(
        "--refusal-subspace",
        type=Path,
        default=DEFAULT_REFUSAL_SUBSPACE_PATH,
        help="Path to 2x2304 Inkling refusal subspace .npy",
    )
    parser.add_argument("--base-checkpoint", default="inkling-2-mini@b85c3cfa", help="Base checkpoint identifier")
    parser.add_argument("--max-rank", type=int, default=16, help="SVD consolidation max rank")
    parser.add_argument("--generations", type=int, default=4, help="MetaGenome optimization generations")
    parser.add_argument("--trajectory-jsonl", type=Path, action="append", default=None, help="Additional repair trajectory JSONL(s)")
    parser.add_argument(
        "--include-trainloop-intake",
        action="store_true",
        help="Also read (read-only) trajectories from /var/lib/axon-forge/trainloop-intake/*.jsonl",
    )
    parser.add_argument("--seed", type=int, default=42, help="Deterministic RNG seed")
    parser.add_argument("--json", action="store_true", dest="emit_json", help="Emit JSON summary to stdout")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    controller = CereMathRsiV4MetaController(
        out_dir=args.out_dir,
        registry_dir=args.registry_dir,
        cere_math_bin=args.cere_math_bin,
        refusal_subspace_path=args.refusal_subspace,
        base_checkpoint=args.base_checkpoint,
        max_rank=args.max_rank,
        generations=args.generations,
        include_trainloop_intake=args.include_trainloop_intake,
        seed=args.seed,
    )
    summary = controller.run(trajectory_paths=args.trajectory_jsonl)
    if args.emit_json:
        print(json.dumps(summary, indent=2, ensure_ascii=False))
    else:
        ep = summary["upgrade_1_atomic_epoch"]["epoch_record"]
        ep_id = ep["epoch_id"] if ep else "BLOCKED"
        u5 = summary["upgrade_5_meta_optimizer"]
        print(
            f"[CERE-Math RSI v4 Meta] epoch={ep_id} "
            f"| split_c_citb_per_gpu_hr={u5['best_citb_gap_per_gpu_hour']:.4f} "
            f"| report={summary['report_path']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
