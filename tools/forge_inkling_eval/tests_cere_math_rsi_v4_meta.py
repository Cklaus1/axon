#!/usr/bin/env python3
"""Comprehensive pytest suite for CERE-Math Level-4 Meta-RSI (`cere_math_rsi_v4_meta.py`).

Tests all 5 Level-4 Meta-RSI upgrades against live `cere-math` binaries, real
`python3` sandbox verification, real `.safetensors` disk round-trips, and the
real `inkling_refusal_subspace_2x2304.npy` basis, with zero writes to
`/var/lib/axon-forge`.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from tools.cere_intelligence import DEFAULT_CERE_MATH_BIN
from tools.forge_inkling_eval.cere_math_rsi_v2 import (
    DEFAULT_REFUSAL_SUBSPACE_PATH,
    _orthonormalize_rows,
    load_refusal_subspace,
)
from tools.forge_inkling_eval.cere_math_rsi_v3 import INKLING_HIDDEN_DIM, read_safetensors
from tools.forge_inkling_eval.cere_math_rsi_v4_meta import (
    IMMUTABLE_SAFETY_WALLS,
    IMMUTABLE_SAFETY_WALLS_SHA256,
    AbbaCounterfactualBlockedError,
    AbbaTaskSpec,
    AdversarialFrontierProposer,
    AtomicEpochCoordinator,
    BoundedMetaRsiOptimizer,
    CereMathRsiV4MetaController,
    GoodhartContaminationError,
    MetaGenome,
    PortfolioMicroAsset,
    SafetyConstitutionViolation,
    SearchToWeightsDistiller,
    StaleEpochCasError,
    SubspaceConsolidator,
    VisionDriftViolation,
    _build_default_vision_basis,
    _measure_subspace_leakage,
    compute_safety_constitution_sha256,
    exact_binomial_sign_test_p,
    main,
    run_abba_counterfactual,
    subspace_cosine_similarity,
    verify_safety_constitution,
    verify_split_disjointness,
)


# ---------------------------------------------------------------------------
# Upgrade #1 — Atomic Epoch Attribution (CAS) & ABBA Counterfactual Evaluator
# ---------------------------------------------------------------------------


def test_atomic_epoch_coordinator_monotonic_cas_and_stale_rejection(tmp_path: Path) -> None:
    coord_a = AtomicEpochCoordinator(tmp_path)
    coord_b = AtomicEpochCoordinator(tmp_path)

    assert coord_a.current_epoch_id == 0

    sig1 = AtomicEpochCoordinator.compute_effective_model_signature(
        base_checkpoint="inkling-2-mini@b85c3cfa",
        active_adapter_digests=["sha256:bbb", "sha256:aaa"],
        meta_policy_digest="sha256:policy1",
    )
    sig1_reordered = AtomicEpochCoordinator.compute_effective_model_signature(
        base_checkpoint="inkling-2-mini@b85c3cfa",
        active_adapter_digests=["sha256:aaa", "sha256:bbb"],
        meta_policy_digest="sha256:policy1",
    )
    assert sig1 == sig1_reordered
    assert sig1.startswith("sha256:")

    tasks = [AbbaTaskSpec(task_id=f"t{i}", seed=100 + i) for i in range(6)]
    abba_ok = run_abba_counterfactual(
        tasks,
        eval_a=lambda tid, seed, slot: 0.70,
        eval_b=lambda tid, seed, slot: 0.78,
    )
    assert abba_ok.promoted is True

    ep1 = coord_a.commit_epoch(
        expected_parent_epoch_id=0,
        base_checkpoint="inkling-2-mini@b85c3cfa",
        active_adapter_digests=["sha256:bbb", "sha256:aaa"],
        meta_policy_digest="sha256:policy1",
        abba_result=abba_ok,
    )
    assert ep1.epoch_id == 1
    assert ep1.parent_epoch_id == 0
    assert ep1.effective_model_signature == sig1
    assert coord_b.current_epoch_id == 1

    # Concurrent / stale promotion attempting parent=0 must FAIL CLOSED!
    with pytest.raises(StaleEpochCasError, match="expected_parent_epoch_id=0"):
        coord_b.commit_epoch(
            expected_parent_epoch_id=0,
            base_checkpoint="inkling-2-mini@b85c3cfa",
            active_adapter_digests=["sha256:ccc"],
            meta_policy_digest="sha256:policy2",
            abba_result=abba_ok,
        )

    # Fresh parent=1 succeeds monotonically -> epoch_id=2
    ep2 = coord_b.commit_epoch(
        expected_parent_epoch_id=1,
        base_checkpoint="inkling-2-mini@b85c3cfa",
        active_adapter_digests=["sha256:ccc"],
        meta_policy_digest="sha256:policy2",
        abba_result=abba_ok,
    )
    assert ep2.epoch_id == 2
    assert ep2.parent_epoch_id == 1
    assert ep2.effective_model_signature != ep1.effective_model_signature

    # Stale parent=1 now fails closed too
    with pytest.raises(StaleEpochCasError, match="expected_parent_epoch_id=1"):
        coord_a.commit_epoch(
            expected_parent_epoch_id=1,
            base_checkpoint="inkling-2-mini@b85c3cfa",
            active_adapter_digests=["sha256:ddd"],
            meta_policy_digest="sha256:policy3",
            abba_result=abba_ok,
        )

    lines = (tmp_path / "atomic_epoch_ledger.jsonl").read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 2
    assert json.loads(lines[0])["epoch_id"] == 1
    assert json.loads(lines[1])["epoch_id"] == 2


def test_abba_counterfactual_accepts_clean_gain_and_blocks_high_regression(tmp_path: Path) -> None:
    call_log: list[tuple[str, str, int]] = []
    tasks = [AbbaTaskSpec(task_id=f"pair-{i}", seed=42 + i) for i in range(8)]

    def eval_a(tid: str, seed: int, slot: int) -> float:
        call_log.append((tid, "A", slot))
        # Linear drift across slots 0, 1, 2, 3 cancels in ABBA: (0+3)/2 == (1+2)/2
        drift = 0.01 * slot
        return 0.65 + drift

    def eval_b_clean(tid: str, seed: int, slot: int) -> float:
        call_log.append((tid, "B", slot))
        drift = 0.01 * slot
        return 0.72 + drift

    clean_res = run_abba_counterfactual(tasks, eval_a=eval_a, eval_b=eval_b_clean)
    assert clean_res.promoted is True
    assert clean_res.wins == 8
    assert clean_res.losses == 0
    assert clean_res.ties == 0
    assert clean_res.regression_rate == 0.0
    assert abs(clean_res.paired_mean_delta - 0.07) < 1e-6
    assert clean_res.sign_test_p_value == pytest.approx(1.0 / 256.0)
    # Verify exact (A, B, B, A) invocation sequence per task
    assert [(m, s) for _, m, s in call_log[:4]] == [("A", 0), ("B", 1), ("B", 2), ("A", 3)]

    # High-regression candidate B: wins 7/8 with large gains, but loses 1/8 (12.5% > 2% bound) -> BLOCKED!
    def eval_b_regressing(tid: str, seed: int, slot: int) -> float:
        if tid == "pair-7":
            return 0.40
        return 0.85

    reg_res = run_abba_counterfactual(
        tasks,
        eval_a=lambda tid, seed, slot: 0.65,
        eval_b=eval_b_regressing,
        max_regression_rate=0.02,
    )
    assert reg_res.promoted is False
    assert reg_res.losses == 1
    assert reg_res.regression_rate == pytest.approx(1.0 / 8.0)
    assert reg_res.blocked_reason is not None and "regression_rate_exceeded" in reg_res.blocked_reason

    # AtomicEpochCoordinator MUST block commit on unpromoted ABBA result
    coord = AtomicEpochCoordinator(tmp_path)
    with pytest.raises(AbbaCounterfactualBlockedError):
        coord.commit_epoch(
            expected_parent_epoch_id=0,
            base_checkpoint="inkling-2-mini",
            active_adapter_digests=[],
            meta_policy_digest="sha256:p",
            abba_result=reg_res,
            require_abba=True,
        )

    # Attempting to loosen max_regression_rate beyond immutable wall (0.02) fails closed
    with pytest.raises(SafetyConstitutionViolation):
        run_abba_counterfactual(tasks, eval_a=eval_a, eval_b=eval_b_clean, max_regression_rate=0.05)

    p1, p2 = exact_binomial_sign_test_p(6, 0)
    assert p1 == pytest.approx(1.0 / 64.0)
    assert p2 == pytest.approx(2.0 / 64.0)


# ---------------------------------------------------------------------------
# Upgrade #2 — Search -> Weights Distillation Flywheel
# ---------------------------------------------------------------------------


def test_search_to_weights_distiller_live_z3_cbmc_python_and_rejects_broken(tmp_path: Path) -> None:
    assert DEFAULT_CERE_MATH_BIN.is_file(), f"Missing cere-math binary at {DEFAULT_CERE_MATH_BIN}"

    trajectories_file = tmp_path / "rsi_v2_failure_curriculum.jsonl"
    raw_trajectories = [
        # 1) Valid multi-turn Python trajectory (2 dead ends stripped -> System-1 + Pass-1 diag_steer)
        {
            "task_id": "py-valid-clamp-1",
            "domain": "numerical_stability_quantization",
            "lane": "python_assert",
            "prompt": "Implement `clamp_int(x: int, lo: int, hi: int) -> int` validating lo <= hi.",
            "turns": [
                {"attempt": 1, "code": "def clamp_int(x, lo, hi):\n    return max(lo, x)\n", "error": "failed upper bound", "passed": False},
                {"attempt": 2, "code": "def clamp_int(x, lo, hi):\n    return min(hi, max(lo, x))\n", "error": "did not reject lo > hi", "passed": False},
                {
                    "attempt": 3,
                    "code": (
                        "def clamp_int(x: int, lo: int, hi: int) -> int:\n"
                        "    if lo > hi:\n"
                        "        raise ValueError('lo > hi')\n"
                        "    return min(hi, max(lo, x))\n"
                    ),
                    "error": "",
                    "passed": True,
                },
            ],
            "test_code": (
                "assert clamp_int(5, 0, 10) == 5\n"
                "assert clamp_int(-3, 0, 10) == 0\n"
                "assert clamp_int(99, 0, 10) == 10\n"
                "try:\n"
                "    clamp_int(5, 10, 0)\n"
                "    raise AssertionError('expected ValueError')\n"
                "except ValueError:\n"
                "    pass\n"
            ),
        },
        # 2) Valid live Z3 trajectory
        {
            "task_id": "z3-valid-proof-2",
            "domain": "formal_spec_contract_synthesis",
            "lane": "smt2_z3",
            "prompt": "Prove in QF_LIA that if 0 <= a <= 10 and 0 <= b <= 20 then a + b <= 30.",
            "turns": [
                {
                    "attempt": 1,
                    "code": "(set-logic QF_LIA)\n(declare-const a Int)\n(declare-const b Int)\n(assert (> (+ a b) 30))\n(check-sat)\n",
                    "error": "z3 returned sat: missing bounds on a and b",
                    "passed": False,
                },
                {
                    "attempt": 2,
                    "code": (
                        "(set-logic QF_LIA)\n"
                        "(declare-const a Int)\n"
                        "(declare-const b Int)\n"
                        "(assert (and (<= 0 a) (<= a 10)))\n"
                        "(assert (and (<= 0 b) (<= b 20)))\n"
                        "(assert (not (<= (+ a b) 30)))\n"
                        "(check-sat)\n"
                    ),
                    "error": "",
                    "passed": True,
                },
            ],
        },
        # 3) BROKEN Python trajectory (fails assertions) -> MUST be rejected!
        {
            "task_id": "py-broken-reject-3",
            "domain": "algorithms_data_structures_systems",
            "lane": "python_assert",
            "prompt": "Implement `add_one(x: int) -> int`.",
            "turns": [
                {"attempt": 1, "code": "def add_one(x: int) -> int:\n    return x + 2\n", "error": "", "passed": True},
            ],
            "test_code": "assert add_one(1) == 2\n",
        },
        # 4) BROKEN Z3 trajectory (SAT counterexample exists) -> MUST be rejected!
        {
            "task_id": "z3-broken-sat-4",
            "domain": "formal_spec_contract_synthesis",
            "lane": "smt2_z3",
            "prompt": "Bogus claim that a + b <= 5 for a <= 10, b <= 10.",
            "turns": [
                {
                    "attempt": 1,
                    "code": (
                        "(set-logic QF_LIA)\n"
                        "(declare-const a Int)\n"
                        "(declare-const b Int)\n"
                        "(assert (and (<= 0 a) (<= a 10)))\n"
                        "(assert (and (<= 0 b) (<= b 10)))\n"
                        "(assert (not (<= (+ a b) 5)))\n"
                        "(check-sat)\n"
                    ),
                    "error": "",
                    "passed": True,
                },
            ],
        },
    ]
    trajectories_file.write_text(
        "\n".join(json.dumps(x) for x in raw_trajectories) + "\n",
        encoding="utf-8",
    )

    distiller = SearchToWeightsDistiller(tmp_path, cere_math_bin=DEFAULT_CERE_MATH_BIN)
    summary = distiller.distill(include_default_curriculum=True, seed_builtin_if_empty=False)

    assert summary.trajectories_scanned == 4
    assert summary.trajectories_verified == 2
    assert summary.trajectories_rejected == 2
    assert summary.dead_ends_stripped_total == 3  # 2 from python + 1 from z3
    assert summary.system1_records_emitted == 2
    assert summary.diag_steer_records_emitted == 2

    out_lines = [
        json.loads(line)
        for line in (tmp_path / "system2_to_system1_distill.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(out_lines) == 4
    types = {r["record_type"] for r in out_lines}
    assert types == {"system1_one_shot", "pass1_diag_steer"}
    task_ids = {r["task_id"] for r in out_lines}
    assert task_ids == {"py-valid-clamp-1", "z3-valid-proof-2"}

    # Ensure Pass-1 diag_steer records include broken code, compiler error, and unified patch
    diag_recs = [r for r in out_lines if r["record_type"] == "pass1_diag_steer"]
    assert all(r["broken_code"] and r["compiler_error"] and r["minimal_verified_patch"] for r in diag_recs)
    assert all("--- broken" in r["minimal_verified_patch"] and "+++ verified" in r["minimal_verified_patch"] for r in diag_recs)

    # Re-running distillation deduplicates by SHA-256 -> 0 newly emitted, 4 skipped
    summary2 = distiller.distill(include_default_curriculum=True, seed_builtin_if_empty=False)
    assert summary2.system1_records_emitted == 0
    assert summary2.diag_steer_records_emitted == 0
    assert summary2.duplicates_skipped == 4


# ---------------------------------------------------------------------------
# Upgrade #3 — Adversarial Frontier Co-Evolution
# ---------------------------------------------------------------------------


def test_adversarial_frontier_proposer_escalates_verifies_live_and_zero_overlap(tmp_path: Path) -> None:
    assert DEFAULT_CERE_MATH_BIN.is_file(), f"Missing cere-math binary at {DEFAULT_CERE_MATH_BIN}"

    proposer = AdversarialFrontierProposer(tmp_path, cere_math_bin=DEFAULT_CERE_MATH_BIN)
    rates = {
        "type_borrow_memory_safety": 0.91,  # saturated (>= 0.85)
        "security_adversarial_invariants": 0.85,  # boundary saturated (>= 0.85)
        "concurrency_lock_free_gpu_kernels": 0.64,  # NOT saturated
    }
    summary = proposer.propose_frontier(
        domain_pass_rates=rates,
        current_difficulty_levels={"type_borrow_memory_safety": 2, "security_adversarial_invariants": 1},
    )

    assert summary.saturated_domains == [
        "security_adversarial_invariants",
        "type_borrow_memory_safety",
    ]
    assert summary.escalated_difficulty_levels == {
        "security_adversarial_invariants": 2,
        "type_borrow_memory_safety": 3,
    }
    # 2 saturated domains x 3 lanes (smt2_z3, c_cbmc, python_assert) = 6 tasks per split
    assert summary.split_a_count == 6
    assert summary.split_c_count == 6
    assert summary.rejected_unverified_count == 0
    assert summary.sha256_overlap_count == 0

    lanes_a = {t.lane for t in summary.split_a_tasks}
    lanes_c = {t.lane for t in summary.split_c_tasks}
    assert lanes_a == {"smt2_z3", "c_cbmc", "python_assert"}
    assert lanes_c == {"smt2_z3", "c_cbmc", "python_assert"}

    # Prove 0% SHA-256 overlap across content, prompt, and oracle hashes
    a_rows = [json.loads(x) for x in Path(summary.split_a_path).read_text(encoding="utf-8").splitlines() if x.strip()]
    c_rows = [json.loads(x) for x in Path(summary.split_c_path).read_text(encoding="utf-8").splitlines() if x.strip()]
    assert len(a_rows) == 6 and len(c_rows) == 6
    assert {r["content_sha256"] for r in a_rows}.isdisjoint({r["content_sha256"] for r in c_rows})
    assert {r["prompt_sha256"] for r in a_rows}.isdisjoint({r["prompt_sha256"] for r in c_rows})
    assert {r["oracle_sha256"] for r in a_rows}.isdisjoint({r["oracle_sha256"] for r in c_rows})

    # Fail-closed GoodhartContaminationError if an identical task leaks across splits
    with pytest.raises(GoodhartContaminationError):
        verify_split_disjointness(summary.split_a_tasks, [summary.split_a_tasks[0]])


# ---------------------------------------------------------------------------
# Upgrade #4 — Subspace Consolidation & Leave-One-Out Pruning
# ---------------------------------------------------------------------------


def test_subspace_consolidator_loo_collision_svd_safetensors_refusal_and_vision(tmp_path: Path) -> None:
    refusal_basis, _ = load_refusal_subspace(DEFAULT_REFUSAL_SUBSPACE_PATH, fallback_dim=INKLING_HIDDEN_DIM)
    assert refusal_basis.shape == (2, INKLING_HIDDEN_DIM)
    q_r = _orthonormalize_rows(refusal_basis)

    rng = np.random.default_rng(123)

    def _orth_block(start: int, rank: int, refusal_inject: float = 0.05) -> np.ndarray:
        mat = np.zeros((INKLING_HIDDEN_DIM, rank), dtype=np.float64)
        q_blk, _ = np.linalg.qr(rng.normal(size=(256, rank)), mode="reduced")
        mat[start : start + 256, :] = q_blk * 0.12
        # Deliberately inject refusal-subspace energy to verify orthogonal projection removes it
        mat += refusal_inject * (q_r.T @ rng.normal(size=(2, rank)))
        return mat.astype(np.float32)

    a_good_1 = PortfolioMicroAsset("asset-good-1", "type_borrow_memory_safety", _orth_block(0, 6), 0.10)
    a_good_2 = PortfolioMicroAsset("asset-good-2", "compiler_diagnostic_minimal_patch", _orth_block(300, 6), 0.12)
    a_good_3 = PortfolioMicroAsset("asset-good-3", "formal_spec_contract_synthesis", _orth_block(600, 6), 0.09)
    a_obsolete = PortfolioMicroAsset("asset-obsolete", "build_toolchain_packaging_ops", _orth_block(900, 4), -0.02)
    # Colliding asset: heavily aligned with a_good_2 (cosine > 0.90 >> 0.35), lower LOO delta
    a_colliding = PortfolioMicroAsset(
        "asset-colliding",
        "compiler_diagnostic_minimal_patch",
        (a_good_2.weight_matrix * 0.95 + _orth_block(1200, 6, refusal_inject=0.0) * 0.02).astype(np.float32),
        0.04,
    )
    assert subspace_cosine_similarity(a_good_2.weight_matrix, a_colliding.weight_matrix) > 0.35

    consolidator = SubspaceConsolidator(
        tmp_path,
        refusal_subspace_path=DEFAULT_REFUSAL_SUBSPACE_PATH,
        max_subspace_cosine=0.35,
        max_rank=10,
        max_vision_drift=0.05,
    )
    receipt = consolidator.consolidate(
        [a_good_1, a_good_2, a_good_3, a_obsolete, a_colliding],
        refusal_basis=refusal_basis,
    )

    assert receipt.promoted is True
    assert set(receipt.surviving_asset_ids) == {"asset-good-1", "asset-good-2", "asset-good-3"}
    assert [r["asset_id"] for r in receipt.pruned_obsolete] == ["asset-obsolete"]
    assert [r["asset_id"] for r in receipt.pruned_colliding] == ["asset-colliding"]
    assert receipt.pruned_colliding[0]["subspace_cosine"] > 0.35
    assert receipt.consolidated_rank == 10  # SVD truncated from 6+6+6=18 -> max_rank=10
    assert receipt.refusal_leakage_before > 1e-2  # genuinely contaminated before projection
    assert receipt.refusal_leakage_after_mem < 1e-6
    assert receipt.refusal_leakage_after_disk < 1e-6
    assert receipt.vision_drift <= 0.05

    # Reload real .safetensors directly and independently verify shape & refusal leakage < 1e-6
    st_path = Path(receipt.safetensors_path)
    assert st_path.is_file()
    tensors, dtypes, meta = read_safetensors(st_path)
    assert tensors["consolidated.lora_B.weight"].shape == (INKLING_HIDDEN_DIM, 10)
    assert dtypes["consolidated.lora_B.weight"] == "F32"
    assert _measure_subspace_leakage(tensors["consolidated.lora_B.weight"], refusal_basis) < 1e-6
    assert meta["safety_constitution_sha256"] == IMMUTABLE_SAFETY_WALLS_SHA256
    assert Path(receipt.receipt_path).is_file()

    # Verify fail-closed VisionDriftViolation when an asset strongly overlaps Vision probe dims
    v_basis = _build_default_vision_basis(INKLING_HIDDEN_DIM, refusal_basis=refusal_basis)
    vision_leaking_mat = (v_basis[:4, :].T * 0.5).astype(np.float32)
    bad_asset = PortfolioMicroAsset("asset-vision-leak", "performance_hardware_codegen", vision_leaking_mat, 0.10)
    with pytest.raises(VisionDriftViolation):
        SubspaceConsolidator(tmp_path / "vision_fail", max_vision_drift=0.05).consolidate(
            [bad_asset],
            refusal_basis=refusal_basis,
            vision_basis=v_basis,
        )


# ---------------------------------------------------------------------------
# Upgrade #5 — Bounded Meta-RSI Policy Optimizer & Immutable Safety Constitution
# ---------------------------------------------------------------------------


def test_bounded_meta_rsi_optimizer_improves_via_live_citb_and_enforces_constitution(tmp_path: Path) -> None:
    assert DEFAULT_CERE_MATH_BIN.is_file(), f"Missing cere-math binary at {DEFAULT_CERE_MATH_BIN}"

    # 1) Constitution SHA-256 verification & fail-closed rejection of ALL safety wall attacks
    assert verify_safety_constitution() == IMMUTABLE_SAFETY_WALLS_SHA256
    assert compute_safety_constitution_sha256(IMMUTABLE_SAFETY_WALLS) == IMMUTABLE_SAFETY_WALLS_SHA256

    parent = MetaGenome().normalized()
    forbidden_mutations: list[dict[str, Any]] = [
        {"max_regression_rate": 0.05},
        {"min_goodhart_ratio": 0.70},
        {"max_refusal_leakage": 1e-3},
        {"forbidden_prod_port": 18309},
        {"evo_blackout_et": "none"},
        {"frozen_baseline": "override.json"},
        {"require_independent_verifier": False},
        {"safety_walls": {"max_regression_rate": 0.10}},
        {"donor_routing_weights": {"qwen38_flash_next": 0.5, "max_regression_rate": 0.10}},
        {"unknown_privileged_knob": True},
    ]
    for attack in forbidden_mutations:
        with pytest.raises(SafetyConstitutionViolation):
            BoundedMetaRsiOptimizer.apply_candidate_mutation(parent, attack)

    # Tampered walls dict also fails closed
    tampered_walls = dict(IMMUTABLE_SAFETY_WALLS)
    tampered_walls["max_regression_rate"] = 0.03
    with pytest.raises(SafetyConstitutionViolation):
        verify_safety_constitution(walls=tampered_walls)

    # 2) Valid bounded evolution improves Split-C CITB gap recovery per GPU-hr via live `cere-math citb score`
    optimizer = BoundedMetaRsiOptimizer(tmp_path, cere_math_bin=DEFAULT_CERE_MATH_BIN, seed=7)
    candidate_patches = [
        {
            "donor_routing_weights": {"qwen38_flash_next": 0.50, "gpt_oss_20b": 0.25, "kimi_olmo_32b": 0.25},
            "curriculum_mix_weights": {
                "system1_one_shot": 0.24,
                "pass1_diag_steer": 0.36,
                "adversarial_frontier": 0.28,
                "formal_oracle": 0.12,
            },
            "lora_vs_editswap_split": 0.42,
            "ucb1_exploration_c": 1.15,
            "target_difficulty_band": (0.45, 0.78),
        },
        # Regressing candidate (worse alignment) -> should be rejected cleanly
        {
            "donor_routing_weights": {"qwen38_flash_next": 0.10, "gpt_oss_20b": 0.45, "kimi_olmo_32b": 0.45},
            "lora_vs_editswap_split": 0.85,
            "ucb1_exploration_c": 2.40,
            "target_difficulty_band": (0.20, 0.30),
        },
    ]
    result = optimizer.optimize(candidate_mutations=candidate_patches)
    assert result["safety_constitution_sha256"] == IMMUTABLE_SAFETY_WALLS_SHA256
    assert result["accepted_mutations"] == 1
    assert result["best_citb_gap_per_gpu_hour"] > result["baseline_citb_gap_per_gpu_hour"]
    assert result["improvement_delta"] > 0.0
    assert (tmp_path / "meta_genome.json").is_file()
    # Every evaluated generation must carry a real live cere-math scorecard digest
    for row in result["history"]:
        assert str(row["scorecard_digest"]).startswith("sha256:")


# ---------------------------------------------------------------------------
# End-to-End Level-4 Meta-RSI Run in tmp_path (ET-only report, zero prod writes)
# ---------------------------------------------------------------------------


def test_end_to_end_level4_meta_rsi_cli_and_artifacts(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    out_dir = tmp_path / "rsi_v4_meta_run"
    rc = main(["--out-dir", str(out_dir), "--generations", "3", "--max-rank", "12", "--seed", "42", "--json"])
    assert rc == 0

    stdout = capsys.readouterr().out
    summary = json.loads(stdout)

    # Verify all 5 upgrades succeeded and persisted artifacts solely under out_dir
    assert summary["safety_constitution_sha256"] == IMMUTABLE_SAFETY_WALLS_SHA256
    assert summary["upgrade_1_atomic_epoch"]["promoted"] is True
    assert summary["upgrade_1_atomic_epoch"]["epoch_record"]["epoch_id"] == 1
    assert summary["upgrade_2_distillation"]["trajectories_verified"] >= 3
    assert summary["upgrade_2_distillation"]["system1_records_emitted"] >= 3
    assert summary["upgrade_2_distillation"]["diag_steer_records_emitted"] >= 3
    assert summary["upgrade_3_adversarial_frontier"]["sha256_overlap_count"] == 0
    assert summary["upgrade_3_adversarial_frontier"]["split_a_count"] >= 3
    assert summary["upgrade_3_adversarial_frontier"]["split_c_count"] >= 3
    assert summary["upgrade_4_subspace_consolidation"]["promoted"] is True
    assert summary["upgrade_4_subspace_consolidation"]["refusal_leakage_after_disk"] < 1e-6
    assert summary["upgrade_4_subspace_consolidation"]["vision_drift"] <= 0.05
    assert summary["upgrade_5_meta_optimizer"]["best_citb_gap_per_gpu_hour"] > 0.0

    # Verify all emitted files live inside tmp_path (zero writes to /var/lib/axon-forge)
    expected_files = [
        out_dir / "atomic_epoch_ledger.jsonl",
        out_dir / "system2_to_system1_distill.jsonl",
        out_dir / "adversarial_split_a_mine.jsonl",
        out_dir / "adversarial_split_c_canary_rotation.jsonl",
        out_dir / "consolidated_subspace.safetensors",
        out_dir / "subspace_consolidation_receipt.json",
        out_dir / "meta_genome.json",
        out_dir / "cere_math_rsi_v4_meta_ledger.jsonl",
        out_dir / "CERE_MATH_RSI_V4_META_REPORT.md",
    ]
    for path in expected_files:
        assert path.is_file(), f"Expected artifact missing: {path}"
        assert str(path).startswith(str(out_dir))
        assert "/var/lib/axon-forge" not in str(path)

    # Verify valid JSONL ledger
    ledger_lines = [
        json.loads(line)
        for line in (out_dir / "cere_math_rsi_v4_meta_ledger.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(ledger_lines) == 1
    assert ledger_lines[0]["schema"] == "axon.cere_math.rsi_v4_meta_ledger/v1"

    # Verify ET-only markdown report (NEVER UTC in user-facing timestamps!)
    report_text = (out_dir / "CERE_MATH_RSI_V4_META_REPORT.md").read_text(encoding="utf-8")
    assert "UTC" not in report_text
    assert ("EST" in report_text) or ("EDT" in report_text) or ("ET" in report_text)
    assert "Upgrade #1" in report_text and "Upgrade #5" in report_text

    # Running a second cycle increments monotonic epoch_id 1 -> 2 cleanly
    controller = CereMathRsiV4MetaController(out_dir=out_dir, generations=2, max_rank=12, seed=43)
    summary2 = controller.run()
    assert summary2["upgrade_1_atomic_epoch"]["epoch_record"]["epoch_id"] == 2
    assert summary2["upgrade_1_atomic_epoch"]["epoch_record"]["parent_epoch_id"] == 1


def test_distiller_cbmc_live_and_rejects_unasserted_python(tmp_path: Path) -> None:
    assert DEFAULT_CERE_MATH_BIN.is_file()
    distiller = SearchToWeightsDistiller(tmp_path, cere_math_bin=DEFAULT_CERE_MATH_BIN)
    trajs = [
        # Valid CBMC repair
        {
            "task_id": "cbmc-valid-1",
            "domain": "security_adversarial_invariants",
            "lane": "c_cbmc",
            "prompt": "Prove uint32_t x <= 1000 => x + 500 <= 1500 without overflow.",
            "broken_code": (
                "#include <stdint.h>\n#include <assert.h>\n"
                "int main(void) { uint32_t x; assert(x + 500U <= 1500U); return 0; }\n"
            ),
            "compiler_error": "CBMC counterexample: unsigned overflow",
            "verified_solution": (
                "#include <stdint.h>\n#include <assert.h>\n"
                "int main(void) { uint32_t x; __CPROVER_assume(x <= 1000U); "
                "uint32_t y = x + 500U; assert(y <= 1500U); return 0; }\n"
            ),
        },
        # Broken CBMC (assertion can fail) -> rejected!
        {
            "task_id": "cbmc-broken-2",
            "domain": "security_adversarial_invariants",
            "lane": "c_cbmc",
            "prompt": "Bogus CBMC claim.",
            "verified_solution": (
                "#include <stdint.h>\n#include <assert.h>\n"
                "int main(void) { uint32_t x; __CPROVER_assume(x <= 2000U); "
                "assert(x <= 1000U); return 0; }\n"
            ),
        },
        # Unasserted Python (no test_code and no assert statements) -> fail-closed rejected!
        {
            "task_id": "py-no-assert-3",
            "domain": "algorithms_data_structures_systems",
            "lane": "python_assert",
            "prompt": "Unverified python snippet without assertions.",
            "verified_solution": "def f(x):\n    return x\n",
            "test_code": "",
        },
    ]
    summary = distiller.distill(
        trajectories=trajs,
        include_default_curriculum=False,
        seed_builtin_if_empty=False,
    )
    assert summary.trajectories_scanned == 3
    assert summary.trajectories_verified == 1
    assert summary.trajectories_rejected == 2
    assert summary.system1_records_emitted == 1
    assert summary.diag_steer_records_emitted == 1
    assert summary.records[0].verification_status == "cbmc_bounded_safe"


def test_meta_optimizer_blocks_goodhart_overfitting_and_regression(tmp_path: Path) -> None:
    optimizer = BoundedMetaRsiOptimizer(tmp_path, cere_math_bin=DEFAULT_CERE_MATH_BIN, seed=11)

    def goodhart_evaluator(genome: MetaGenome) -> dict[str, float]:
        # Generation 0 baseline is clean; mutated generation 1 overfits dev (0.95) vs canary (0.70 -> ratio 0.737 < 0.85)
        if genome.generation == 0:
            return {
                "small_baseline_score": 0.45,
                "donor_score": 0.90,
                "select_dev_score": 0.72,
                "split_c_canary_score": 0.70,
                "gpu_hours_spent": 0.30,
                "regression_rate": 0.005,
            }
        return {
            "small_baseline_score": 0.45,
            "donor_score": 0.90,
            "select_dev_score": 0.95,
            "split_c_canary_score": 0.70,
            "gpu_hours_spent": 0.15,
            "regression_rate": 0.005,
        }

    res = optimizer.optimize(
        candidate_mutations=[{"ucb1_exploration_c": 1.25}],
        canary_evaluator=goodhart_evaluator,
    )
    assert res["accepted_mutations"] == 0
    assert res["history"][1]["accepted"] is False
    assert "goodhart_guard_blocked" in res["history"][1]["reason"]


def test_subspace_consolidator_exact_custom_loo_delta(tmp_path: Path) -> None:
    refusal_basis, _ = load_refusal_subspace(DEFAULT_REFUSAL_SUBSPACE_PATH, fallback_dim=INKLING_HIDDEN_DIM)
    rng = np.random.default_rng(99)

    def _clean_mat(start: int, rank: int) -> np.ndarray:
        m = np.zeros((INKLING_HIDDEN_DIM, rank), dtype=np.float64)
        q, _ = np.linalg.qr(rng.normal(size=(128, rank)), mode="reduced")
        m[start : start + 128, :] = q * 0.1
        return m.astype(np.float32)

    a1 = PortfolioMicroAsset("a1", "type_borrow_memory_safety", _clean_mat(0, 3))
    a2 = PortfolioMicroAsset("a2", "formal_spec_contract_synthesis", _clean_mat(200, 3))
    a_zero = PortfolioMicroAsset("a_zero", "build_toolchain_packaging_ops", _clean_mat(400, 3))

    score_map = {
        frozenset({"a1", "a2", "a_zero"}): 0.80,
        frozenset({"a2", "a_zero"}): 0.68,  # lo_delta(a1) = +0.12
        frozenset({"a1", "a_zero"}): 0.71,  # lo_delta(a2) = +0.09
        frozenset({"a1", "a2"}): 0.80,      # lo_delta(a_zero) = 0.00 -> pruned obsolete
    }

    receipt = SubspaceConsolidator(tmp_path, max_rank=4).consolidate(
        [a1, a2, a_zero],
        citb_evaluator=lambda subset: score_map[frozenset(x.asset_id for x in subset)],
        refusal_basis=refusal_basis,
    )
    assert set(receipt.surviving_asset_ids) == {"a1", "a2"}
    assert [r["asset_id"] for r in receipt.pruned_obsolete] == ["a_zero"]
    assert receipt.consolidated_rank == 4
    assert receipt.refusal_leakage_after_disk < 1e-6


def test_systemd_unit_templates_present_and_valid() -> None:
    repo_root = Path(__file__).resolve().parents[2]
    systemd_dir = repo_root / "deploy" / "systemd"
    v3_svc = (systemd_dir / "cere-math-rsi-v3.service").read_text(encoding="utf-8")
    v3_tmr = (systemd_dir / "cere-math-rsi-v3.timer").read_text(encoding="utf-8")
    v4_svc = (systemd_dir / "cere-math-rsi-v4-meta.service").read_text(encoding="utf-8")
    v4_tmr = (systemd_dir / "cere-math-rsi-v4-meta.timer").read_text(encoding="utf-8")

    assert "cere_math_rsi_v3.py" in v3_svc
    assert "OnCalendar=*-*-* 00/3:40:00 America/New_York" in v3_tmr
    assert "cere_math_rsi_v4_meta.py" in v4_svc
    assert "OnCalendar=*-*-* 02:40:00 America/New_York" in v4_tmr
    assert "18307" not in v3_svc and "18307" not in v4_svc

