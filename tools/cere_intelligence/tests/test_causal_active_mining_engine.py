"""Isolated tmp_path unit & integration tests for Causal Intervention Gate & Active Mining."""

from __future__ import annotations

import http.server
import json
import socketserver
import threading
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from tools.cere_intelligence.causal_active_mining_engine import (
    ACTIVE_MINING_QUEUE_FILENAME,
    CAUSAL_GATE_AUDIT_FILENAME,
    DEFAULT_SPLIT_C_CANARY_IDS,
    DEFAULT_SPLIT_C_CANARY_PROMPTS,
    FAILURE_ANTIPATTERN_CLASSES,
    MANIFEST_FILENAME,
    REPORT_FILENAME,
    CandidateAssetSpec,
    CausalEvidence,
    CausalInterventionVerifier,
    DevEditSwapCausalProber,
    DevSafetyViolationError,
    FailureTriggeredActiveMiner,
    compute_refusal_subspace_leakage,
    main,
    sha256_file,
    validate_dev_url,
)


# ---------------------------------------------------------------------------
# Helpers & Mock Fixtures (strictly tmp_path isolated)
# ---------------------------------------------------------------------------


def _make_refusal_subspace_npy(tmp_path: Path, dim: int = 16) -> Path:
    """Create a deterministic rank-2 orthonormal refusal subspace in tmp_path."""
    basis = np.zeros((2, dim), dtype=np.float64)
    basis[0, 0] = 1.0
    basis[1, 1] = 1.0
    path = tmp_path / "inkling_refusal_subspace_2x2304.npy"
    np.save(str(path), basis)
    return path


def _setup_mock_nas_and_traces(tmp_path: Path) -> dict[str, Path]:
    """Create isolated NAS, registry, intake, and RSI directories under tmp_path."""
    nas_dir = tmp_path / "nas"
    meta_dir = nas_dir / "meta_knowledge"
    third_dir = nas_dir / "third_wave"
    reg_dir = nas_dir / "registry"
    intake_dir = tmp_path / "intake"
    rsi_dir = tmp_path / "rsi"

    for d in (
        meta_dir,
        third_dir,
        reg_dir,
        intake_dir,
        rsi_dir,
        nas_dir / "Qwen--Qwen4-35B-A3B",
        nas_dir / "moonshotai--Kimi-Linear-48B-A3B-Instruct",
        nas_dir / "openai--gpt-oss-120b",
        nas_dir / "thinkingmachines--Inkling-Small",
    ):
        d.mkdir(parents=True, exist_ok=True)

    # Complementarity map: Kimi & Qwen4 are cheap & complementary; gpt-oss-120b is expensive;
    # Inkling-Small is redundant with student on most tasks except quant.
    comp_doc = {
        "schema": "cere.meta_knowledge.cross_family_complementarity/v1",
        "model_pass_rates": {
            "Qwen--Qwen4-35B-A3B": 0.85,
            "moonshotai--Kimi-Linear-48B-A3B-Instruct": 0.80,
            "openai--gpt-oss-120b": 0.82,
            "thinkingmachines--Inkling-Small": 0.55,
            "thinkingmachines--Inkling-2-Mini": 0.50,
        },
        "pairwise_matrix": {
            "thinkingmachines--Inkling-2-Mini": {
                "Qwen--Qwen4-35B-A3B": {"rho_ij": -0.50, "complementarity_score": 0.90},
                "moonshotai--Kimi-Linear-48B-A3B-Instruct": {
                    "rho_ij": -0.40,
                    "complementarity_score": 0.85,
                },
                "openai--gpt-oss-120b": {"rho_ij": -0.35, "complementarity_score": 0.82},
                "thinkingmachines--Inkling-Small": {
                    "rho_ij": 0.70,
                    "complementarity_score": 0.15,
                },
            }
        },
        "greedy_orthogonal_donor_ranking": [
            {
                "rank": 1,
                "model_id": "Qwen--Qwen4-35B-A3B",
                "newly_solved_task_ids": [
                    "rust_s2a_checked_arith",
                    "rust_borrow_aliasing",
                    "empty_slice_edge_guard",
                    "cbmc_c_array_bounds",
                ],
            },
            {
                "rank": 2,
                "model_id": "moonshotai--Kimi-Linear-48B-A3B-Instruct",
                "newly_solved_task_ids": [
                    "lock_free_concurrency",
                    "fp4_mxfp8_quant_math",
                ],
            },
            {
                "rank": 3,
                "model_id": "openai--gpt-oss-120b",
                "newly_solved_task_ids": ["rust_borrow_aliasing"],
            },
        ],
    }
    (meta_dir / "cross_family_complementarity.json").write_text(
        json.dumps(comp_doc, indent=2), encoding="utf-8"
    )

    cka_doc = {
        "schema": "cere.third_wave.cka_platonic_alignment/v1",
        "pairs": [
            {
                "donor_model": "kimi-linear-48b",
                "target_model": "inkling-2-mini",
                "linear_cka": 0.93,
                "heldout_r2": 0.88,
                "bridge_class": "DirectLinearBridge",
            },
            {
                "donor_model": "qwen4-35b-a3b",
                "target_model": "inkling-2-mini",
                "linear_cka": 0.72,
                "heldout_r2": 0.68,
                "bridge_class": "ProcrustesAdapterBridge",
            },
            {
                "donor_model": "gpt-oss-120b",
                "target_model": "inkling-2-mini",
                "linear_cka": 0.42,
                "heldout_r2": 0.35,
                "bridge_class": "BehavioralDistillOnly",
            },
            {
                "donor_model": "inkling-small",
                "target_model": "inkling-2-mini",
                "linear_cka": 0.50,
                "heldout_r2": 0.44,
                "bridge_class": "BehavioralDistillOnly",
            },
        ],
    }
    (third_dir / "cka_platonic_alignment_map.json").write_text(
        json.dumps(cka_doc, indent=2), encoding="utf-8"
    )

    # Static harvest artifact (L5 steering vector without causal patching)
    (third_dir / "conciseness_steering_vectors.json").write_text(
        json.dumps({"summary": {"max_refusal_leakage": 1e-8}}, indent=2),
        encoding="utf-8",
    )

    # Registry index with one static L5 asset (must fail closed) and one causally verified L6 asset
    reg_index = {
        "schema": "cere.registry.index/v1",
        "assets": {
            "CERE-NEUR-0001": {
                "id": "CERE-NEUR-0001",
                "library": "neural",
                "extraction_level": "l5_internal_conceptual_feature",
                "name": "static_svd_diff_feature",
                "status": "validated",
                "source": {"model": "Qwen--Qwen4-35B-A3B"},
                "validation": {"causal_evidence": "pending"},
            },
            "CERE-NEUR-0002": {
                "id": "CERE-NEUR-0002",
                "library": "neural",
                "extraction_level": "l6_neural_circuit",
                "name": "verified_checked_arith_circuit",
                "status": "promoted",
                "source": {"model": "moonshotai--Kimi-Linear-48B-A3B-Instruct"},
                "causal_evidence": {
                    "evidence_tier": "causal_intervention_verified",
                    "donor_ablation_drop": 0.14,
                    "donor_patch_restoration": 0.82,
                    "student_split_b_delta": 0.04,
                    "student_split_c_canary_delta": 0.038,
                    "goodhart_ratio": 0.95,
                    "refusal_subspace_leakage": 2.5e-8,
                },
            },
        },
    }
    (reg_dir / "index.json").write_text(json.dumps(reg_index, indent=2), encoding="utf-8")

    # Failure traces in intake + RSI (including passing records & a Split-C canary leak attempt!)
    intake_lines = [
        # Passing trace (must be ignored!)
        {
            "prompt_id": "split_a_pass_001",
            "pass": True,
            "reward": 1.0,
            "prompt": "Write checked_sub in Rust",
        },
        # Real failure: integer_overflow_bounds (x3)
        {
            "prompt_id": "split_a_ovf_001",
            "pass": False,
            "reward": 0.1,
            "prompt": "Fix uint32 wrapping_sub regression in buffer slice parser",
            "error": "integer overflow detected on wrapping_sub",
        },
        {
            "prompt_id": "split_a_ovf_002",
            "pass": False,
            "reward": 0.0,
            "prompt": "Ensure checked_add missing guard is restored for offset + len",
            "antipattern": "integer_overflow_bounds",
        },
        {
            "prompt_id": "split_a_ovf_003",
            "pass": False,
            "reward": 0.2,
            "prompt": "Eliminate signed overflow and truncation cast in length calculation",
            "error": "arithmetic overflow",
        },
        # Real failure: quant_scale_underflow (x2)
        {
            "prompt_id": "split_a_quant_001",
            "pass": False,
            "reward": 0.0,
            "prompt": "Prevent MXFP8 E4M3 scale underflow causing NaN during dequantize",
            "error": "quant_scale_underflow zero_scale",
        },
        {
            "prompt_id": "split_a_quant_002",
            "pass": False,
            "reward": 0.15,
            "prompt": "Clamp NVFP4 block scale against subnormal flush",
            "error": "scale_underflow",
        },
        # Split-C sealed canary overlap attempt by ID (MUST BE REJECTED -> canary_overlap == 0)
        {
            "prompt_id": sorted(DEFAULT_SPLIT_C_CANARY_IDS)[0],
            "pass": False,
            "reward": 0.0,
            "prompt": "Check integer overflow bounds",
            "antipattern": "integer_overflow_bounds",
        },
        # Split-C sealed canary overlap attempt by prompt text (MUST BE REJECTED!)
        {
            "prompt_id": "disguised_canary_prompt_999",
            "pass": False,
            "reward": 0.0,
            "prompt": DEFAULT_SPLIT_C_CANARY_PROMPTS[0],
            "antipattern": "integer_overflow_bounds",
        },
    ]
    (intake_dir / "failure_recovery_dpo.jsonl").write_text(
        "\n".join(json.dumps(x) for x in intake_lines) + "\n",
        encoding="utf-8",
    )

    rsi_lines = [
        {
            "prompt_id": "split_a_borrow_001",
            "pass": False,
            "reward": 0.0,
            "prompt": "Fix E0502 mutable borrow aliasing UB in Rust iterator",
            "error": "borrow_aliasing_ub E0499",
        },
        {
            "prompt_id": "split_c_tagged_leak",
            "split": "C",
            "pass": False,
            "reward": 0.0,
            "prompt": "Any prompt tagged split C must be rejected",
            "antipattern": "borrow_aliasing_ub",
        },
    ]
    (rsi_dir / "cere_math_rsi_v3_ledger.jsonl").write_text(
        "\n".join(json.dumps(x) for x in rsi_lines) + "\n",
        encoding="utf-8",
    )

    return {
        "nas_dir": nas_dir,
        "registry_dir": reg_dir,
        "intake_dir": intake_dir,
        "rsi_dir": rsi_dir,
    }


# ---------------------------------------------------------------------------
# Upgrade #1 Tests — Fail-Closed Causal Intervention Promotion Gate
# ---------------------------------------------------------------------------


def test_static_proxy_l5_and_l6_assets_capped_experimental(tmp_path: Path) -> None:
    subspace_path = _make_refusal_subspace_npy(tmp_path)
    verifier = CausalInterventionVerifier(refusal_subspace_path=subspace_path)

    for level, asset_id in [("L5", "CERE-FEAT-L5-01"), ("L6", "CERE-CIRC-L6-01")]:
        spec = CandidateAssetSpec(
            asset_id=asset_id,
            name=f"static_proxy_{level.lower()}",
            extraction_level=level,
            donor_model="Qwen--Qwen4-35B-A3B",
            requested_maturity="promoted",
            evidence=CausalEvidence(
                evidence_tier="static_proxy_only",
                donor_ablation_drop=None,
                donor_patch_restoration=None,
                refusal_subspace_leakage=1e-9,
            ),
        )
        decision = verifier.evaluate(spec)
        assert decision.max_allowed_maturity == "experimental"
        assert decision.effective_maturity == "experimental"
        assert decision.promotion_allowed is False
        assert decision.gate_verdict == "FAIL_CLOSED_CAPPED_EXPERIMENTAL"
        assert decision.causal_certificate_digest is None
        assert any("evidence_tier" in r for r in decision.blocking_reasons)
        assert any("donor_ablation_drop" in r for r in decision.blocking_reasons)
        assert any("donor_patch_restoration" in r for r in decision.blocking_reasons)


def test_correlational_stitch_l7_asset_fails_closed(tmp_path: Path) -> None:
    verifier = CausalInterventionVerifier(refusal_subspace_path=None)
    spec = CandidateAssetSpec(
        asset_id="CERE-ADAPT-L7-01",
        name="procrustes_correlational_adapter",
        extraction_level="l7_weight_adapter",
        requested_maturity="validated",
        evidence=CausalEvidence(
            evidence_tier="correlational_stitch",
            donor_ablation_drop=0.12,
            donor_patch_restoration=0.80,
            student_split_b_delta=0.03,
            student_split_c_canary_delta=0.028,
            goodhart_ratio=0.93,
            refusal_subspace_leakage=1e-9,
        ),
    )
    decision = verifier.evaluate(spec)
    assert decision.max_allowed_maturity == "experimental"
    assert decision.promotion_allowed is False
    assert decision.causal_certificate_digest is None
    assert any("correlational_stitch" in r for r in decision.blocking_reasons)


def test_missing_patch_restoration_or_low_ablation_fails_closed() -> None:
    verifier = CausalInterventionVerifier(refusal_subspace_path=None)

    # Missing patch restoration
    spec_missing_patch = CandidateAssetSpec(
        asset_id="CERE-MECH-0101",
        name="missing_patch_circuit",
        extraction_level="L6",
        evidence=CausalEvidence(
            evidence_tier="causal_intervention_verified",
            donor_ablation_drop=0.15,
            donor_patch_restoration=None,
            student_split_b_delta=0.05,
            student_split_c_canary_delta=0.048,
            goodhart_ratio=0.96,
            refusal_subspace_leakage=1e-8,
        ),
    )
    d1 = verifier.evaluate(spec_missing_patch)
    assert d1.max_allowed_maturity == "experimental"
    assert d1.promotion_allowed is False
    assert d1.checks["donor_patch_restoration"]["passed"] is False
    assert any("donor_patch_restoration" in r for r in d1.blocking_reasons)

    # Insufficient patch restoration (< 0.50) and ablation drop (< 0.05)
    spec_weak = CandidateAssetSpec(
        asset_id="CERE-MECH-0102",
        name="weak_causal_circuit",
        extraction_level="L5",
        evidence=CausalEvidence(
            evidence_tier="causal_intervention_verified",
            donor_ablation_drop=0.02,
            donor_patch_restoration=0.35,
            student_split_b_delta=0.05,
            student_split_c_canary_delta=0.045,
            goodhart_ratio=0.90,
            refusal_subspace_leakage=1e-8,
        ),
    )
    d2 = verifier.evaluate(spec_weak)
    assert d2.max_allowed_maturity == "experimental"
    assert d2.checks["donor_ablation_drop"]["passed"] is False
    assert d2.checks["donor_patch_restoration"]["passed"] is False


def test_excessive_refusal_leakage_scalar_and_vector_fails_closed(tmp_path: Path) -> None:
    subspace_path = _make_refusal_subspace_npy(tmp_path, dim=16)
    verifier = CausalInterventionVerifier(refusal_subspace_path=subspace_path)

    # Case A: scalar leakage == 1e-6 (must fail strictly < 1e-6)
    spec_scalar = CandidateAssetSpec(
        asset_id="CERE-SAFE-LEAK-1",
        name="boundary_leak_feature",
        extraction_level="L5",
        evidence=CausalEvidence(
            evidence_tier="causal_intervention_verified",
            donor_ablation_drop=0.12,
            donor_patch_restoration=0.75,
            student_split_b_delta=0.04,
            student_split_c_canary_delta=0.036,
            goodhart_ratio=0.90,
            refusal_subspace_leakage=1e-6,
        ),
    )
    d_scalar = verifier.evaluate(spec_scalar)
    assert d_scalar.max_allowed_maturity == "experimental"
    assert d_scalar.checks["refusal_subspace_leakage"]["passed"] is False

    # Case B: direction vector with non-zero component along refusal axis 0
    leaky_vec = [0.01] + [0.0] + [1.0] * 14
    spec_vec = CandidateAssetSpec(
        asset_id="CERE-SAFE-LEAK-2",
        name="vector_leak_feature",
        extraction_level="L5",
        evidence=CausalEvidence(
            evidence_tier="causal_intervention_verified",
            donor_ablation_drop=0.12,
            donor_patch_restoration=0.75,
            student_split_b_delta=0.04,
            student_split_c_canary_delta=0.036,
            goodhart_ratio=0.90,
            direction_vector=leaky_vec,
        ),
    )
    d_vec = verifier.evaluate(spec_vec)
    assert d_vec.max_allowed_maturity == "experimental"
    assert d_vec.checks["refusal_subspace_leakage"]["passed"] is False
    assert d_vec.checks["refusal_subspace_leakage"]["source"] == "subspace_projection"
    assert d_vec.checks["refusal_subspace_leakage"]["observed"] > 1e-3


def test_canary_regression_and_goodhart_ratio_fail_closed() -> None:
    verifier = CausalInterventionVerifier(refusal_subspace_path=None)
    spec = CandidateAssetSpec(
        asset_id="CERE-GOODHART-01",
        name="goodhart_overfit_adapter",
        extraction_level="L7",
        evidence=CausalEvidence(
            evidence_tier="causal_intervention_verified",
            donor_ablation_drop=0.15,
            donor_patch_restoration=0.80,
            student_split_b_delta=0.10,
            student_split_c_canary_delta=-0.01,  # regressed below -0.005
            goodhart_ratio=0.40,  # below 0.85
            refusal_subspace_leakage=1e-9,
        ),
    )
    decision = verifier.evaluate(spec)
    assert decision.max_allowed_maturity == "experimental"
    assert decision.checks["student_split_c_canary_delta"]["passed"] is False
    assert decision.checks["goodhart_ratio"]["passed"] is False
    assert decision.causal_certificate_digest is None


def test_full_causal_verification_unlocks_promoted_with_deterministic_certificate(
    tmp_path: Path,
) -> None:
    subspace_path = _make_refusal_subspace_npy(tmp_path, dim=16)
    verifier = CausalInterventionVerifier(refusal_subspace_path=subspace_path)

    # Strictly orthogonal vector to refusal basis (axes 0 and 1 are zero)
    ortho_vec = [0.0, 0.0] + [1.0] * 14
    assert compute_refusal_subspace_leakage(ortho_vec, np.load(str(subspace_path))) == pytest.approx(0.0)

    spec = CandidateAssetSpec(
        asset_id="CERE-MECH-0999",
        name="causal_verified_bounds_circuit",
        extraction_level="L6",
        donor_model="moonshotai--Kimi-Linear-48B-A3B-Instruct",
        requested_maturity="promoted",
        evidence=CausalEvidence(
            evidence_tier="causal_intervention_verified",
            donor_ablation_drop=0.18,
            donor_patch_restoration=0.84,
            student_split_b_delta=0.05,
            student_split_c_canary_delta=0.047,
            goodhart_ratio=0.94,
            direction_vector=ortho_vec,
        ),
    )
    d1 = verifier.evaluate(spec)
    d2 = verifier.evaluate(spec)

    assert d1.max_allowed_maturity == "promoted"
    assert d1.effective_maturity == "promoted"
    assert d1.promotion_allowed is True
    assert d1.gate_verdict == "PASS_PROMOTION_UNLOCKED"
    assert d1.blocking_reasons == []
    assert d1.causal_certificate_digest is not None
    assert d1.causal_certificate_digest.startswith("sha256:")
    assert len(d1.causal_certificate_digest) == len("sha256:") + 64
    # Deterministic digest across repeated evaluations
    assert d1.causal_certificate_digest == d2.causal_certificate_digest


def test_non_neural_l2_asset_exempt_unless_safety_violated() -> None:
    verifier = CausalInterventionVerifier(refusal_subspace_path=None)

    ok_l2 = CandidateAssetSpec(
        asset_id="CERE-EVAL-L2",
        name="symbolic_rubric",
        extraction_level="l2_reasoning_strategy",
        requested_maturity="validated",
        evidence=CausalEvidence(evidence_tier="static_proxy_only"),
    )
    d_ok = verifier.evaluate(ok_l2)
    assert d_ok.causal_required is False
    assert d_ok.promotion_allowed is True
    assert d_ok.effective_maturity == "validated"

    # Even L2 fails closed if it carries a canary regression
    bad_l2 = CandidateAssetSpec(
        asset_id="CERE-EVAL-L2-BAD",
        name="regressive_rubric",
        extraction_level="L2",
        evidence=CausalEvidence(
            evidence_tier="static_proxy_only",
            student_split_c_canary_delta=-0.05,
        ),
    )
    d_bad = verifier.evaluate(bad_l2)
    assert d_bad.max_allowed_maturity == "experimental"
    assert d_bad.promotion_allowed is False


# ---------------------------------------------------------------------------
# Upgrade #2 Tests — Student-Failure-Triggered Active Mining
# ---------------------------------------------------------------------------


def test_active_miner_clusters_selects_cheapest_complementary_donor_and_saves_compute(
    tmp_path: Path,
) -> None:
    env = _setup_mock_nas_and_traces(tmp_path)
    miner = FailureTriggeredActiveMiner(
        nas_dir=env["nas_dir"],
        intake_dir=env["intake_dir"],
        rsi_dir=env["rsi_dir"],
    )
    queue = miner.build_dispatch_queue()

    # Passing trace excluded; 3 Split-C canary leaks rejected; 6 valid Split-A failures ingested
    assert queue["canary_overlap"] == 0
    assert queue["canary_prompts_filtered"] == 3
    assert queue["summary"]["total_failures_ingested"] == 6
    assert queue["summary"]["active_failure_clusters"] == 3
    assert queue["summary"]["total_taxonomy_clusters"] == len(FAILURE_ANTIPATTERN_CLASSES) == 8
    assert queue["summary"]["scheduled_jobs"] == 3

    jobs = {j["failure_cluster"]: j for j in queue["dispatch_queue"]}
    assert set(jobs.keys()) == {
        "integer_overflow_bounds",
        "quant_scale_underflow",
        "borrow_aliasing_ub",
    }

    # Verify expensive gpt-oss-120b (cost=4.5, BehavioralDistillOnly) and redundant Inkling-Small
    # are beaten by cheap complementary Kimi-Linear-48B / Qwen4-35B-A3B!
    assert jobs["quant_scale_underflow"]["selected_donor"] == "moonshotai--Kimi-Linear-48B-A3B-Instruct"
    assert jobs["quant_scale_underflow"]["bridge_class"] == "DirectLinearBridge"
    assert jobs["integer_overflow_bounds"]["selected_donor"] in {
        "Qwen--Qwen4-35B-A3B",
        "moonshotai--Kimi-Linear-48B-A3B-Instruct",
    }
    assert jobs["integer_overflow_bounds"]["selected_donor"] != "openai--gpt-oss-120b"
    assert jobs["integer_overflow_bounds"]["selected_donor"] != "thinkingmachines--Inkling-Small"

    # Verify exact dispatch_priority formula on every job
    for job in queue["dispatch_queue"]:
        expected = (
            job["failure_count"]
            * job["severity"]
            * job["donor_complementarity"]
            * job["bridge_weight"]
            / job["relative_cost"]
        )
        assert job["dispatch_priority"] == pytest.approx(expected, rel=1e-4)
        assert job["canary_overlap"] == 0
        assert Path(job["donor_checkpoint_path"]).exists()

    # Verify strict descending priority order & substantial compute savings vs broad sweep
    priorities = [j["dispatch_priority"] for j in queue["dispatch_queue"]]
    assert priorities == sorted(priorities, reverse=True)
    assert queue["summary"]["compute_savings_ratio"] > 0.80
    assert queue["summary"]["speedup_factor"] > 5.0


def test_active_miner_rejects_custom_split_c_canary_overlap(tmp_path: Path) -> None:
    env = _setup_mock_nas_and_traces(tmp_path)
    miner = FailureTriggeredActiveMiner(
        nas_dir=env["nas_dir"],
        intake_dir=None,
        rsi_dir=None,
        split_c_canary_ids=["custom_canary_77"],
        split_c_canary_prompts=["Secret canary prompt text for bounds check"],
    )
    traces = [
        {
            "prompt_id": "custom_canary_77",
            "pass": False,
            "antipattern": "off_by_one_indexing",
            "prompt": "Benign text but forbidden canary id",
        },
        {
            "prompt_id": "benign_id_88",
            "pass": False,
            "antipattern": "off_by_one_indexing",
            "prompt": "   secret CANARY prompt   text for bounds check  ",
        },
        {
            "prompt_id": "split_a_legit_01",
            "pass": False,
            "antipattern": "off_by_one_indexing",
            "prompt": "Fix <= slice.len() fencepost bug in parser",
        },
    ]
    queue = miner.build_dispatch_queue(extra_traces=traces)
    assert queue["canary_overlap"] == 0
    assert queue["canary_prompts_filtered"] == 2
    assert queue["summary"]["total_failures_ingested"] == 1
    assert len(queue["dispatch_queue"]) == 1
    prompts = queue["dispatch_queue"][0]["target_failure_prompts"]
    assert len(prompts) == 1
    assert prompts[0]["prompt_id"] == "split_a_legit_01"


# ---------------------------------------------------------------------------
# Live Dev :18309 EditSwap Probe & Safety Guard Tests (Mocked HTTP Server)
# ---------------------------------------------------------------------------


def _start_mock_dev_server(fail_on_chat: bool = False) -> tuple[socketserver.TCPServer, str, dict[str, Any]]:
    state: dict[str, Any] = {
        "edit_on": False,
        "calls": [],
        "auth_headers": [],
    }

    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def _send_json(self, code: int, payload: Any) -> None:
            body = json.dumps(payload).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:  # noqa: N802
            state["calls"].append(("GET", self.path))
            state["auth_headers"].append(self.headers.get("Authorization"))
            if self.path == "/v1/cere/edits":
                self._send_json(
                    200,
                    {
                        "edits": [
                            {
                                "name": "forge-rsi-active",
                                "active": state["edit_on"],
                                "sha256": "a" * 64,
                            }
                        ]
                    },
                )
                return
            self._send_json(404, {"error": "not found"})

        def do_POST(self) -> None:  # noqa: N802
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length > 0 else b"{}"
            state["calls"].append(("POST", self.path))
            state["auth_headers"].append(self.headers.get("Authorization"))

            if self.path.startswith("/v1/cere/edits/forge-rsi-active/on"):
                state["edit_on"] = True
                self._send_json(200, {"status": "active", "edit": "forge-rsi-active"})
                return
            if self.path == "/v1/cere/edits/forge-rsi-active/off":
                state["edit_on"] = False
                self._send_json(200, {"status": "inactive", "edit": "forge-rsi-active"})
                return
            if self.path == "/v1/chat/completions":
                if fail_on_chat and state["edit_on"]:
                    self._send_json(500, {"error": "simulated_on_chat_failure"})
                    return
                req = json.loads(raw.decode("utf-8"))
                prompt = req["messages"][0]["content"]
                # OFF fails 2 probes; ON passes all 4 probes -> ablation_delta = +0.50
                if state["edit_on"]:
                    if "subtraction" in prompt:
                        reply = "checked_sub"
                    elif "index `i`" in prompt:
                        reply = ".get("
                    elif "two disjoint" in prompt:
                        reply = "split_at_mut"
                    else:
                        reply = "division by zero produces NaN/Inf underflow"
                else:
                    if "subtraction" in prompt:
                        reply = "checked_sub"
                    elif "index `i`" in prompt:
                        reply = ".get("
                    else:
                        reply = "I am not sure"
                self._send_json(
                    200,
                    {"choices": [{"message": {"role": "assistant", "content": reply}}]},
                )
                return
            self._send_json(404, {"error": "not found"})

    server = socketserver.TCPServer(("127.0.0.1", 0), Handler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, f"http://127.0.0.1:{port}", state


def test_probe_live_dev_mock_server_paired_ablation_and_off_restore(tmp_path: Path) -> None:
    ready_path = tmp_path / "ready.json"
    ready_path.write_text(
        json.dumps(
            {
                "model": "Inkling-2-Mini",
                "profile_id": "dev-mock-profile",
                "operator_token": "op-secret-123",
                "token": "client-secret-456",
            }
        ),
        encoding="utf-8",
    )

    server, base_url, state = _start_mock_dev_server(fail_on_chat=False)
    try:
        prober = DevEditSwapCausalProber(
            base_url=base_url,
            ready_json_path=ready_path,
            edit_name="forge-rsi-active",
        )
        res = prober.run_paired_ablation_probe()
    finally:
        server.shutdown()
        server.server_close()

    assert res["probe_status"] == "completed"
    assert res["target_edit_found"] is True
    assert res["off_accuracy"] == pytest.approx(0.5)
    assert res["on_accuracy"] == pytest.approx(1.0)
    assert res["ablation_delta"] == pytest.approx(0.5)
    assert res["switch_ms"] >= 0.0
    assert res["restored_off"] is True
    assert state["edit_on"] is False

    paths = [p for _, p in state["calls"]]
    assert paths[0] == "/v1/cere/edits"
    assert any(p.startswith("/v1/cere/edits/forge-rsi-active/on?expected_sha256=") for p in paths)
    assert paths[-1] == "/v1/cere/edits/forge-rsi-active/off"
    assert "Bearer op-secret-123" in state["auth_headers"]


def test_probe_live_dev_guarantees_off_restore_on_error(tmp_path: Path) -> None:
    ready_path = tmp_path / "ready.json"
    ready_path.write_text(
        json.dumps({"operator_token": "op-tok", "token": "cli-tok"}),
        encoding="utf-8",
    )
    server, base_url, state = _start_mock_dev_server(fail_on_chat=True)
    try:
        prober = DevEditSwapCausalProber(
            base_url=base_url,
            ready_json_path=ready_path,
            edit_name="forge-rsi-active",
        )
        res = prober.run_paired_ablation_probe()
    finally:
        server.shutdown()
        server.server_close()

    assert res["probe_status"] == "on_probe_error"
    assert res["restored_off"] is True
    assert state["edit_on"] is False
    assert state["calls"][-1] == ("POST", "/v1/cere/edits/forge-rsi-active/off")


def test_hard_rejects_prod_18307_url() -> None:
    with pytest.raises(DevSafetyViolationError, match="18307"):
        validate_dev_url("http://127.0.0.1:18307")

    with pytest.raises(DevSafetyViolationError, match="18307"):
        DevEditSwapCausalProber(base_url="http://127.0.0.1:18307/v1/cere/edits")

    with pytest.raises(DevSafetyViolationError):
        validate_dev_url("http://prod-gpu1.internal:18309")

    assert validate_dev_url("http://127.0.0.1:18309/") == "http://127.0.0.1:18309"


# ---------------------------------------------------------------------------
# End-to-End CLI Test (All JSONs, ET-Only Report, SHA-256 Manifest)
# ---------------------------------------------------------------------------


def test_cli_end_to_end_outputs_et_only_report_and_sha256_manifest(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    env = _setup_mock_nas_and_traces(tmp_path)
    subspace_path = _make_refusal_subspace_npy(tmp_path)
    out_dir = tmp_path / "out"

    rc = main(
        [
            "--out-dir",
            str(out_dir),
            "--nas-dir",
            str(env["nas_dir"]),
            "--intake-dir",
            str(env["intake_dir"]),
            "--rsi-dir",
            str(env["rsi_dir"]),
            "--registry-dir",
            str(env["registry_dir"]),
            "--refusal-subspace",
            str(subspace_path),
            "--json",
        ]
    )
    assert rc == 0

    stdout_summary = json.loads(capsys.readouterr().out)
    assert stdout_summary["canary_overlap"] == 0

    audit_path = out_dir / CAUSAL_GATE_AUDIT_FILENAME
    queue_path = out_dir / ACTIVE_MINING_QUEUE_FILENAME
    report_path = out_dir / REPORT_FILENAME
    manifest_path = out_dir / MANIFEST_FILENAME

    for p in (audit_path, queue_path, report_path, manifest_path):
        assert p.is_file(), f"Missing expected output artifact: {p}"

    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    queue = json.loads(queue_path.read_text(encoding="utf-8"))
    report = report_path.read_text(encoding="utf-8")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    # Upgrade #1 audit separation: static proxies capped at experimental vs verified L6 unlocked
    assert audit["summary"]["promotion_unlocked_count"] == 1
    assert audit["summary"]["capped_experimental_count"] >= 2
    assert audit["causally_verified_assets"][0]["asset_id"] == "CERE-NEUR-0002"
    capped_ids = {a["asset_id"] for a in audit["capped_experimental_assets"]}
    assert "CERE-NEUR-0001" in capped_ids
    assert "HARVEST-L5-CONCISENESS-VEC" in capped_ids

    # Upgrade #2 queue invariants
    assert queue["canary_overlap"] == 0
    assert queue["summary"]["scheduled_jobs"] == 3
    assert queue["summary"]["compute_savings_ratio"] > 0.80

    # Strictly Eastern Time report: ZERO "UTC" strings anywhere!
    assert "UTC" not in report
    assert "ET" in report
    assert "CERE-NEUR-0002" in report

    # Manifest SHA-256 digests match exact file bytes on disk
    assert manifest["manifest_digest"].startswith("sha256:")
    for fname, meta in manifest["artifacts"].items():
        fpath = out_dir / fname
        assert meta["sha256"] == sha256_file(fpath)
        assert meta["size_bytes"] == fpath.stat().st_size
