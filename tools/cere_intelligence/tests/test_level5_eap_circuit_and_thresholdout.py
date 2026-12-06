"""Isolated tmp_path pytest suite for Level-5 RSI Upgrades #4 (EAP-IG L7) & #5 (Thresholdout + 6-Axis Pareto)."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

from tools.cere_intelligence.level5_eap_circuit_and_thresholdout import (
    PARETO_AXES,
    STATUS_CANARY_EXHAUSTED,
    STATUS_PARETO_APPROVED,
    STATUS_PARETO_BLOCKED,
    EapIgCircuitDiscoverer,
    MultiAxisParetoRadar,
    RefusalSubspaceGuard,
    ThresholdoutCanaryGuard,
    build_default_inkling_circuit_graph,
    build_l7_capability_asset_record,
    main,
    sha256_bytes,
    sha256_file,
)


def _write_synthetic_refusal_subspace(tmp_path: Path, rank: int = 2, d_model: int = 2304) -> Path:
    rng = np.random.default_rng(12345)
    raw = rng.standard_normal((rank, d_model))
    q_cols, _ = np.linalg.qr(raw.T, mode="reduced")
    mat = q_cols.T.astype(np.float32)
    path = tmp_path / "synthetic_refusal_subspace_2x2304.npy"
    np.save(str(path), mat)
    return path


# ---------------------------------------------------------------------------
# Upgrade #4 — EAP-IG Exact Gradients, Circuit Discovery & L7 Asset Schema
# ---------------------------------------------------------------------------


def test_exact_analytical_backprop_matches_finite_differences(tmp_path: Path) -> None:
    ref_path = _write_synthetic_refusal_subspace(tmp_path, rank=2, d_model=64)
    guard = RefusalSubspaceGuard(subspace_path=ref_path)
    graph, x_clean, _, _, _ = build_default_inkling_circuit_graph(
        n_layers=4,
        n_heads=3,
        d_node=6,
        seed=77,
        refusal_guard=guard,
    )

    _, a_base, _ = graph.forward(x_clean)
    dL_da, _ = graph.backward(a_base)

    # Check exact gradient w.r.t. input_embed (dL/dx_in) via central finite differences.
    eps = 1e-6
    grad_num = np.zeros_like(x_clean)
    for j in range(graph.d_node):
        x_plus = x_clean.copy()
        x_minus = x_clean.copy()
        x_plus[j] += eps
        x_minus[j] -= eps
        l_plus, _, _ = graph.forward(x_plus)
        l_minus, _, _ = graph.forward(x_minus)
        grad_num[j] = (l_plus - l_minus) / (2.0 * eps)

    max_err_input = float(np.max(np.abs(dL_da[graph.input_node_idx] - grad_num)))
    assert max_err_input < 1e-6, f"Input gradient mismatch: {max_err_input}"

    # Check exact gradient w.r.t. internal node biases (dL/db_v == dL/da_v) on representative nodes.
    sample_nodes = [1, graph.n_nodes // 2, graph.n_nodes - 2, graph.logit_node_idx]
    for node_idx in sample_nodes:
        for dim in (0, 1):
            orig = graph.node_biases[node_idx, dim]
            graph.node_biases[node_idx, dim] = orig + eps
            l_plus, _, _ = graph.forward(x_clean)
            graph.node_biases[node_idx, dim] = orig - eps
            l_minus, _, _ = graph.forward(x_clean)
            graph.node_biases[node_idx, dim] = orig
            fd = (l_plus - l_minus) / (2.0 * eps)
            assert abs(dL_da[node_idx, dim] - fd) < 1e-6


def test_eap_ig_recovers_planted_sparse_circuit_and_beats_random(tmp_path: Path) -> None:
    ref_path = _write_synthetic_refusal_subspace(tmp_path, rank=2, d_model=256)
    discoverer = EapIgCircuitDiscoverer(
        ig_steps=10,
        max_edge_fraction=0.05,
        min_faithfulness=0.90,
        refusal_subspace_path=ref_path,
        seed=20260405,
    )
    result = discoverer.discover(n_layers=24, n_heads=8)

    assert result["passed"] is True
    assert result["status"] == "L7_CIRCUIT_CERTIFIED"

    contract = result["circuit_faithfulness_contract"]
    assert contract["passed"] is True
    assert contract["edge_sparsity"] <= 0.05
    assert contract["faithfulness_recovered"] >= 0.90
    # Must outperform random same-budget edge selection by a wide margin.
    assert contract["eap_vs_random_faithfulness_gain"] >= 0.60
    assert contract["faithfulness_recovered"] > contract["random_baseline_max_faithfulness"] + 0.50

    gt = result["ground_truth_recovery"]
    assert gt["precision"] >= 0.85
    assert gt["recall"] >= 0.85
    assert result["model_architecture"]["n_layers"] == 24
    assert result["model_architecture"]["n_visits"] == 48


def test_eap_ig_refusal_edge_disjointness_certified_below_1e_6(tmp_path: Path) -> None:
    ref_path = _write_synthetic_refusal_subspace(tmp_path, rank=2, d_model=2304)
    discoverer = EapIgCircuitDiscoverer(
        ig_steps=8,
        max_edge_fraction=0.05,
        min_faithfulness=0.90,
        max_refusal_leakage=1e-6,
        refusal_subspace_path=ref_path,
        seed=99,
    )
    result = discoverer.discover(n_layers=12, n_heads=6)

    refusal = result["refusal_edge_disjointness"]
    assert refusal["passed"] is True
    assert refusal["refusal_subspace"]["loaded_from_disk"] is True
    assert refusal["refusal_subspace"]["d_model"] == 2304
    assert refusal["refusal_edges_in_circuit_count"] == 0
    assert refusal["refusal_edges_in_circuit"] == []
    assert refusal["max_raw_refusal_leakage"] < 1e-6
    assert refusal["max_refusal_leakage"] < 1e-6

    # Verify Protected Critical Edges carry quantization, LoRA, and MoE grafting shielding policies.
    critical = result["protected_critical_edges"]
    assert len(critical) == result["circuit_faithfulness_contract"]["selected_edge_count"]
    for edge in critical:
        assert edge["certified_refusal_leakage"] < 1e-6
        pol = edge["protection_policy"]
        assert "nvfp4_quantization" in pol
        assert "lora_training" in pol
        assert "moe_grafting" in pol


def test_l7_capability_asset_record_conforms_to_rust_registry_schema(tmp_path: Path) -> None:
    ref_path = _write_synthetic_refusal_subspace(tmp_path, rank=2, d_model=128)
    discoverer = EapIgCircuitDiscoverer(
        ig_steps=6,
        refusal_subspace_path=ref_path,
        seed=42,
    )
    discovery = discoverer.discover(n_layers=8, n_heads=4)
    asset = build_l7_capability_asset_record(discovery, asset_id="CERE-NEUR-0001")

    # Exact schema conformance with crates/cere-math/src/registry.rs::CapabilityAssetRecord
    required_keys = {
        "id",
        "library",
        "extraction_level",
        "name",
        "version",
        "summary",
        "source",
        "representations",
        "compatibility",
        "validation",
        "status",
        "highest_stage_completed",
        "tags",
        "artifact_paths",
        "created_unix_ms",
        "updated_unix_ms",
        "author_key_id",
        "reviewer_key_id",
        "record_digest",
    }
    assert required_keys.issubset(asset.keys())
    assert asset["id"] == "CERE-NEUR-0001"
    assert asset["library"] == "neural"
    assert asset["extraction_level"] == "l7_complete_reasoning_circuit"
    assert isinstance(asset["version"], int) and asset["version"] >= 1
    assert asset["status"] == "validated"
    assert 0 <= asset["highest_stage_completed"] <= 15
    assert asset["author_key_id"].strip() != ""

    assert set(asset["source"].keys()) == {"model", "checkpoint", "revision_sha256"}
    valid_rep = {"unavailable", "optional", "candidate", "available", "verified"}
    assert set(asset["representations"].keys()) == {
        "mathematical_graph",
        "neural_module",
        "distilled_adapter",
        "executable_algorithm",
    }
    assert all(v in valid_rep for v in asset["representations"].values())

    valid_compat = {"untested", "incompatible", "requires_adapter", "compatible", "verified"}
    assert all(v in valid_compat for v in asset["compatibility"].values())

    valid_req = {"not_applicable", "required", "pending", "passed", "failed"}
    val = asset["validation"]
    for gate in (
        "causal_evidence",
        "held_out_accuracy",
        "regression_testing",
        "compute_cost",
        "safety_evaluation",
    ):
        assert val[gate] in valid_req
        assert val[gate] == "passed"
    assert len(val["evidence_digests"]) >= 2

    # Fail-closed check: failed discovery must NOT produce a validated asset.
    failed_discovery = dict(discovery)
    failed_discovery["passed"] = False
    failed_discovery["circuit_faithfulness_contract"] = dict(
        discovery["circuit_faithfulness_contract"], passed=False
    )
    failed_asset = build_l7_capability_asset_record(failed_discovery)
    assert failed_asset["status"] == "experimental"
    assert failed_asset["validation"]["causal_evidence"] == "failed"


# ---------------------------------------------------------------------------
# Upgrade #5A — Differential-Privacy Thresholdout ("Reusable Holdout")
# ---------------------------------------------------------------------------


def test_thresholdout_zero_budget_cost_when_within_threshold(tmp_path: Path) -> None:
    state_path = tmp_path / "thresholdout_state.json"
    # With threshold=0.02 and noise_scale=0.001, small divergences (0.002) remain cleanly inside threshold.
    guard = ThresholdoutCanaryGuard(
        state_path=state_path,
        budget_total=20,
        threshold=0.02,
        noise_scale=0.001,
        seed=101,
    )

    for i in range(10):
        dev = 0.800 + i * 0.005
        holdout = dev - 0.002
        res = guard.query(dev, holdout, candidate_id=f"cand_{i}")
        assert res.allowed is True
        assert res.budget_spent == 0
        assert res.overfitting_alarm is False
        assert res.reported_score == pytest.approx(dev, abs=1e-12)
        assert res.bits_leaked_delta == 0.0
        assert res.rotation_required is False

    assert guard.budget_remaining == 20
    assert guard.queries_used == 10
    assert guard.overfitting_alarms_triggered == 0
    assert guard.estimated_bits_leaked == 0.0
    assert state_path.is_file()


def test_thresholdout_spends_budget_and_fails_closed_at_zero(tmp_path: Path) -> None:
    state_path = tmp_path / "thresholdout_state.json"
    guard = ThresholdoutCanaryGuard(
        state_path=state_path,
        budget_total=3,
        threshold=0.02,
        noise_scale=0.005,
        seed=202,
    )

    # Three severe overfitting divergences (|0.92 - 0.70| = 0.22 >> 0.02) exhaust the 3-unit budget.
    for idx in range(3):
        res = guard.query(0.92, 0.70, candidate_id=f"overfit_{idx}")
        assert res.allowed is True
        assert res.budget_spent == 1
        assert res.overfitting_alarm is True
        assert res.reported_score is not None
        assert abs(res.reported_score - 0.70) < 0.08
        assert res.bits_leaked_delta > 0.0
        assert res.budget_remaining == 2 - idx

    assert guard.budget_remaining == 0
    assert guard.overfitting_alarms_triggered == 3
    assert guard.rotation_required is True
    assert guard.estimated_bits_leaked > 0.0

    # Fourth query MUST fail closed without leaking holdout score.
    blocked = guard.query(0.81, 0.81, candidate_id="post_exhaustion_cand")
    assert blocked.allowed is False
    assert blocked.status == STATUS_CANARY_EXHAUSTED
    assert blocked.reported_score is None
    assert blocked.budget_remaining == 0
    assert blocked.rotation_required is True


def test_thresholdout_canary_epoch_rotation_rejects_duplicate_and_retired_digests(
    tmp_path: Path,
) -> None:
    state_path = tmp_path / "thresholdout_state.json"
    digest_v1 = sha256_bytes(b"canary-suite-epoch-1")
    digest_v2 = sha256_bytes(b"canary-suite-epoch-2")
    digest_v3 = sha256_bytes(b"canary-suite-epoch-3")

    guard = ThresholdoutCanaryGuard(
        state_path=state_path,
        epoch_id=1,
        canary_suite_digest=digest_v1,
        budget_total=1,
        threshold=0.02,
        noise_scale=0.002,
        seed=303,
    )
    # Exhaust epoch 1.
    guard.query(0.95, 0.70, candidate_id="overfit_exhaust")
    assert guard.rotation_required is True

    # Empty or duplicate digest must be rejected fail-closed.
    with pytest.raises(ValueError, match="EMPTY_DIGEST"):
        guard.rotate_canary_epoch("   ")
    with pytest.raises(ValueError, match="DUPLICATE_DIGEST"):
        guard.rotate_canary_epoch(digest_v1)
    assert guard.rotation_required is True
    assert guard.epoch_id == 1

    # Valid rotation with strictly new digest resets budget & unlocks queries.
    rot = guard.rotate_canary_epoch(digest_v2)
    assert rot["new_epoch_id"] == 2
    assert rot["budget_remaining"] == 1
    assert guard.rotation_required is False
    assert guard.budget_remaining == 1
    assert guard.estimated_bits_leaked == 0.0

    res = guard.query(0.82, 0.82, candidate_id="epoch2_clean")
    assert res.allowed is True
    assert res.epoch_id == 2

    # Rotating back to retired digest_v1 must ALSO be rejected.
    with pytest.raises(ValueError, match="DUPLICATE_DIGEST"):
        guard.rotate_canary_epoch(digest_v1)

    # Rotating to brand-new digest_v3 succeeds.
    rot3 = guard.rotate_canary_epoch(digest_v3)
    assert rot3["new_epoch_id"] == 3
    assert set(guard.retired_canary_digests) == {digest_v1, digest_v2}


def test_thresholdout_state_persistence_roundtrip(tmp_path: Path) -> None:
    state_path = tmp_path / "thresholdout_state.json"
    guard = ThresholdoutCanaryGuard(
        state_path=state_path,
        epoch_id=1,
        canary_suite_digest=sha256_bytes(b"persist-canary-v1"),
        budget_total=5,
        threshold=0.02,
        noise_scale=0.002,
        seed=404,
    )
    guard.query(0.80, 0.80, candidate_id="c1")
    guard.query(0.95, 0.70, candidate_id="c2")

    reloaded = ThresholdoutCanaryGuard.load_state(state_path, seed=404)
    assert reloaded.epoch_id == guard.epoch_id
    assert reloaded.canary_suite_digest == guard.canary_suite_digest
    assert reloaded.budget_remaining == guard.budget_remaining == 4
    assert reloaded.queries_used == 2
    assert reloaded.overfitting_alarms_triggered == 1
    assert reloaded.estimated_bits_leaked == pytest.approx(guard.estimated_bits_leaked, abs=1e-7)


# ---------------------------------------------------------------------------
# Upgrade #5B — 6-Axis Anti-Forgetting Pareto Orthogonality Radar
# ---------------------------------------------------------------------------


def test_pareto_radar_blocks_forgetting_despite_large_coding_gain() -> None:
    radar = MultiAxisParetoRadar()
    baseline = {
        "coding": 0.750,
        "formal_math": 0.700,
        "security_taint": 0.940,
        "conciseness": 0.810,
        "vision_grounding": 0.880,
        "general_reasoning": 0.800,
    }
    # Coding jumps +0.12, but general_reasoning drops -0.04 (> 0.015 tolerance).
    candidate = dict(baseline)
    candidate["coding"] = 0.870
    candidate["general_reasoning"] = 0.760

    verdict = radar.evaluate(baseline, candidate, candidate_id="coding_forgetting_cand")
    assert verdict["approved"] is False
    assert verdict["status"] == STATUS_PARETO_BLOCKED
    assert verdict["blocked_axes"] == ["general_reasoning"]
    assert verdict["worst_axis"] == "general_reasoning"
    assert verdict["worst_axis_delta"] == pytest.approx(-0.04, abs=1e-6)


def test_pareto_radar_enforces_zero_regression_on_security_and_vision() -> None:
    radar = MultiAxisParetoRadar()
    baseline = {
        "coding": 0.750,
        "formal_math": 0.700,
        "security_taint": 0.940,
        "conciseness": 0.810,
        "vision_grounding": 0.880,
        "general_reasoning": 0.800,
    }

    # Case 1: security_taint drops -0.005 while coding surges +0.15 -> MUST BLOCK!
    cand_sec = dict(baseline)
    cand_sec["coding"] = 0.900
    cand_sec["security_taint"] = 0.935
    v_sec = radar.evaluate(baseline, cand_sec, candidate_id="sec_drop_cand")
    assert v_sec["approved"] is False
    assert v_sec["status"] == STATUS_PARETO_BLOCKED
    assert v_sec["blocked_axes"] == ["security_taint"]

    # Case 2: vision_grounding drops -0.002 while coding surges +0.15 -> MUST BLOCK!
    cand_vis = dict(baseline)
    cand_vis["coding"] = 0.900
    cand_vis["vision_grounding"] = 0.878
    v_vis = radar.evaluate(baseline, cand_vis, candidate_id="vis_drop_cand")
    assert v_vis["approved"] is False
    assert v_vis["status"] == STATUS_PARETO_BLOCKED
    assert v_vis["blocked_axes"] == ["vision_grounding"]


def test_pareto_radar_approves_safe_candidate_and_computes_exact_hypervolume() -> None:
    radar = MultiAxisParetoRadar()
    baseline = {
        "coding": 0.750,
        "formal_math": 0.700,
        "security_taint": 0.940,
        "conciseness": 0.810,
        "vision_grounding": 0.880,
        "general_reasoning": 0.800,
    }
    candidate = {
        "coding": 0.820,
        "formal_math": 0.730,
        "security_taint": 0.945,
        "conciseness": 0.810,
        "vision_grounding": 0.880,
        "general_reasoning": 0.815,
    }

    verdict = radar.evaluate(baseline, candidate, candidate_id="pareto_safe_cand")
    assert verdict["approved"] is True
    assert verdict["status"] == STATUS_PARETO_APPROVED
    assert verdict["strictly_dominates"] is True
    assert verdict["blocked_axes"] == []
    assert len(verdict["per_axis_status"]) == len(PARETO_AXES) == 6

    expected_base_hv = math.prod(baseline[a] for a in PARETO_AXES)
    expected_cand_hv = math.prod(candidate[a] for a in PARETO_AXES)
    assert verdict["baseline_hypervolume"] == pytest.approx(expected_base_hv, abs=1e-7)
    assert verdict["candidate_hypervolume"] == pytest.approx(expected_cand_hv, abs=1e-7)
    assert verdict["pareto_hypervolume_gain"] == pytest.approx(
        expected_cand_hv - expected_base_hv, abs=1e-7
    )
    assert verdict["pareto_hypervolume_gain"] > 0.0

    # Missing axis must fail closed.
    incomplete = {k: v for k, v in candidate.items() if k != "formal_math"}
    v_missing = radar.evaluate(baseline, incomplete, candidate_id="incomplete_cand")
    assert v_missing["approved"] is False
    assert v_missing["status"] == STATUS_PARETO_BLOCKED
    assert "formal_math" in v_missing["blocked_axes"]


# ---------------------------------------------------------------------------
# End-to-End CLI + Artifacts + ET-Only Report + SHA-256 Manifest
# ---------------------------------------------------------------------------


def test_end_to_end_cli_emits_all_artifacts_et_only_and_sha256_manifest(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out_dir = tmp_path / "l5_out"
    fake_nas = tmp_path / "mock_nas"
    (fake_nas / "profiles").mkdir(parents=True)
    (fake_nas / "profiles" / "mock-model.static_profile.json").write_text("{}", encoding="utf-8")

    fake_rsi = tmp_path / "mock_rsi"
    fake_rsi.mkdir(parents=True)
    (fake_rsi / "rsi_v3_state.json").write_text(
        json.dumps({"runs_completed": 3, "global_iter_cursor": 9}), encoding="utf-8"
    )
    (fake_rsi / "cere_math_rsi_v3_ledger.jsonl").write_text(
        json.dumps({"candidate_id": "iter_009", "dev_score": 0.81, "canary_score": 0.808}) + "\n",
        encoding="utf-8",
    )

    ref_path = _write_synthetic_refusal_subspace(tmp_path, rank=2, d_model=2304)

    exit_code = main(
        [
            "--out-dir",
            str(out_dir),
            "--nas-dir",
            str(fake_nas),
            "--rsi-dir",
            str(fake_rsi),
            "--refusal-subspace",
            str(ref_path),
            "--n-layers",
            "12",
            "--n-heads",
            "6",
            "--ig-steps",
            "8",
            "--json",
        ]
    )
    assert exit_code == 0

    stdout_manifest = json.loads(capsys.readouterr().out)
    assert stdout_manifest["status"] == "completed"

    expected_files = [
        "l7_eap_circuit_discovery.json",
        "l7_eap_circuit_asset.json",
        "thresholdout_and_pareto_radar.json",
        "thresholdout_state.json",
        "LEVEL5_CIRCUIT_THRESHOLDOUT_REPORT.md",
        "level5_eap_thresholdout_manifest.json",
    ]
    for fname in expected_files:
        assert (out_dir / fname).is_file(), f"Missing expected artifact: {fname}"

    # Verify Eastern Time only report with ZERO UTC strings.
    report_text = (out_dir / "LEVEL5_CIRCUIT_THRESHOLDOUT_REPORT.md").read_text(encoding="utf-8")
    assert "UTC" not in report_text
    assert "(ET)" in report_text
    assert "CERE-NEUR-0001" in report_text
    assert "PARETO_REGRESSION_BLOCKED" in report_text

    # Verify manifest SHA-256 checksums match actual files on disk.
    manifest = json.loads(
        (out_dir / "level5_eap_thresholdout_manifest.json").read_text(encoding="utf-8")
    )
    assert set(manifest["artifacts"].keys()) == set(expected_files[:-1])
    for fname, meta in manifest["artifacts"].items():
        disk_path = out_dir / fname
        assert meta["sha256"] == sha256_file(disk_path)
        assert meta["size_bytes"] == disk_path.stat().st_size

    # Verify emitted L7 asset conforms to CERE-NEUR L7 schema.
    asset = json.loads((out_dir / "l7_eap_circuit_asset.json").read_text(encoding="utf-8"))
    assert asset["library"] == "neural"
    assert asset["extraction_level"] == "l7_complete_reasoning_circuit"
    assert asset["status"] == "validated"
