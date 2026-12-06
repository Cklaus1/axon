"""Comprehensive pytest suite for Fourth-Wave Frontier Harvester (Signals #1–#4)."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import pytest

from tools.cere_intelligence.fourth_wave_frontier_harvester import (
    DEFAULT_CERE_MATH_BIN,
    DEFAULT_DESCRIPTORS,
    DEFAULT_HW_PROFILES,
    DEFAULT_MODEL_DESCRIPTOR_DIR,
    DEFAULT_NAS_DIR,
    EmpiricalInitScalingMiner,
    HardwareKernelCodesignProfiler,
    MultiAgentProtocolHarvester,
    MultimodalCodeGroundingHarvester,
    SCHEMA_EMPIRICAL_INIT_SCALING,
    SCHEMA_FOURTH_WAVE_MANIFEST,
    SCHEMA_HARDWARE_KERNEL_CODESIGN,
    SCHEMA_MULTI_AGENT_PROTOCOLS,
    SCHEMA_MULTIMODAL_GROUNDING,
    main,
    sha256_file,
    verify_projector_alignment,
    verify_sharding_plan,
)

LIVE_NAS_AVAILABLE = (DEFAULT_NAS_DIR / "profiles").is_dir()
LIVE_CERE_MATH_AVAILABLE = (
    DEFAULT_CERE_MATH_BIN.is_file()
    and all((DEFAULT_MODEL_DESCRIPTOR_DIR / d).is_file() for d in DEFAULT_DESCRIPTORS)
)


# ---------------------------------------------------------------------------
# Signal #1 — Multimodal Vision/Audio -> Code Grounding
# ---------------------------------------------------------------------------


def test_signal1_multimodal_inventory_extracts_vision_and_audio_towers(
    tmp_path: Path,
) -> None:
    profiles_dir = tmp_path / "profiles"
    profiles_dir.mkdir(parents=True)

    audit_payload = {
        "schema": "cere.math.checkpoint_audit/v1",
        "detected_profile": {
            "inferred_family": "multimodal_moe_transformer",
            "has_vision_encoder": True,
            "has_audio_encoder": True,
        },
        "capabilities_unlocked": [
            "multimodal_vision_encoder",
            "vit_vision_encoder",
            "multimodal_audio_encoder",
            "conformer_audio_encoder",
            "qk_l2_clipping",
        ],
        "subsystems": [
            {
                "subsystem": "vision_encoder",
                "tensor_count": 422,
                "total_bytes": 655386624,
                "dtypes": ["BF16"],
                "dtype_counts": {"BF16": 422},
                "layer_indices": list(range(23)),
                "capabilities_unlocked": [
                    "multimodal_vision_encoder",
                    "vit_vision_encoder",
                ],
            },
            {
                "subsystem": "audio_encoder",
                "tensor_count": 48,
                "total_bytes": 33554432,
                "dtypes": ["BF16", "F32"],
                "dtype_counts": {"BF16": 44, "F32": 4},
                "layer_indices": list(range(12)),
                "capabilities_unlocked": [
                    "multimodal_audio_encoder",
                    "conformer_audio_encoder",
                ],
            },
        ],
    }
    static_payload = {
        "schema": "cere.math.checkpoint_static_profile/v1",
        "architecture": {
            "inferred_family": "multimodal_moe_transformer",
            "text_layer_count": 32,
            "vision_layer_count": 23,
            "draft_layer_count": 0,
            "subsystems": [],
        },
        "matrix_profiles": [
            {
                "tensor_name": "model.visual.merger.linear_fc1.weight",
                "rows": 2048,
                "cols": 1024,
                "dtype": "BF16",
                "subsystem": "vision_encoder",
                "layer_index": None,
                "l2_norm": 42.5,
                "stable_rank": 38.2,
                "outlier_fraction_6sigma": 0.00012,
                "std": 0.02,
            }
        ],
        "moe_router_profiles": [],
    }
    (profiles_dir / "synth-omni-v1.audit.json").write_text(
        json.dumps(audit_payload), encoding="utf-8"
    )
    (profiles_dir / "synth-omni-v1.static_profile.json").write_text(
        json.dumps(static_payload), encoding="utf-8"
    )

    result = MultimodalCodeGroundingHarvester(nas_dir=tmp_path).harvest()
    assert result["schema"] == SCHEMA_MULTIMODAL_GROUNDING
    assert result["summary"]["models_scanned"] == 1
    assert result["summary"]["multimodal_models"] == 1
    assert result["summary"]["vision_enabled_models"] == ["synth-omni-v1"]
    assert result["summary"]["audio_enabled_models"] == ["synth-omni-v1"]

    entry = result["model_inventory"][0]
    assert entry["vision_encoder"]["tensor_count"] == 422
    assert entry["vision_encoder"]["total_bytes"] == 655386624
    assert entry["vision_encoder"]["dtypes"] == ["BF16"]
    assert entry["audio_encoder"]["tensor_count"] == 48
    assert entry["audio_encoder"]["total_bytes"] == 33554432
    assert entry["audio_encoder"]["dtypes"] == ["BF16", "F32"]

    caps = set(entry["multimodal_capabilities"])
    assert {
        "vit_vision_encoder",
        "conformer_audio_encoder",
        "activation_range_clipping",
        "vision_patch_merge_mlp",
    }.issubset(caps)

    task_ids = {t["task_id"] for t in result["task_schemas"]}
    assert task_ids == {
        "ui_screenshot_diff",
        "terminal_traceback_image",
        "architecture_diagram_to_code",
    }
    inv = result["projector_alignment_invariants"]
    assert inv["max_norm_ratio_drift"] == 0.05
    assert inv["max_subspace_drift"] == 0.05
    assert inv["vision_weights_frozen"] is True


def test_signal1_projector_alignment_fails_closed_on_drift_or_unfrozen() -> None:
    ok = verify_projector_alignment(
        norm_ratio_drift=0.049,
        subspace_drift=0.045,
        vision_weights_frozen=True,
    )
    assert ok.passed is True
    assert ok.status == "verified"
    assert ok.violations == []

    # Direct norm_ratio_drift > 0.05 fails closed
    bad_norm = verify_projector_alignment(
        norm_ratio_drift=0.051,
        subspace_drift=0.01,
        vision_weights_frozen=True,
    )
    assert bad_norm.passed is False
    assert bad_norm.status == "rejected_fail_closed"
    assert any("norm_ratio_drift" in v for v in bad_norm.violations)

    # Pre/post norm drift exceeding 5% fails closed
    bad_ratio = verify_projector_alignment(
        pre_norm=10.0,
        post_norm=10.8,
        subspace_drift=0.01,
        vision_weights_frozen=True,
    )
    assert bad_ratio.passed is False
    assert bad_ratio.norm_ratio_drift == pytest.approx(0.08, abs=1e-6)

    # Subspace drift > 0.05 fails closed
    bad_subspace = verify_projector_alignment(
        norm_ratio_drift=0.01,
        subspace_drift=0.075,
        vision_weights_frozen=True,
    )
    assert bad_subspace.passed is False
    assert any("subspace_drift" in v for v in bad_subspace.violations)

    # Unfrozen vision tower fails closed
    unfrozen = verify_projector_alignment(
        norm_ratio_drift=0.01,
        subspace_drift=0.01,
        vision_weights_frozen=False,
    )
    assert unfrozen.passed is False
    assert any("vision_weights_unfrozen" in v for v in unfrozen.violations)


# ---------------------------------------------------------------------------
# Signal #2 — Multi-Agent Delegation & Conflict-Resolution Protocols
# ---------------------------------------------------------------------------


def test_signal2_verify_sharding_plan_accepts_disjoint_acyclic_plan() -> None:
    workers = [
        {
            "worker_id": "w_core",
            "write_set": ["pkg/core.py"],
            "depends_on": [],
            "worktree_path": "/tmp/wt-core",
            "branch": "feat/core",
            "isolated_worktree": True,
        },
        {
            "worker_id": "w_cli",
            "write_set": ["pkg/cli.py"],
            "depends_on": ["w_core"],
            "worktree_path": "/tmp/wt-cli",
            "branch": "feat/cli",
            "isolated_worktree": True,
        },
        {
            "worker_id": "w_tests",
            "write_set": ["tests/test_pkg.py"],
            "depends_on": ["w_core"],
            "worktree_path": "/tmp/wt-tests",
            "branch": "feat/tests",
            "isolated_worktree": True,
        },
        {
            "worker_id": "w_docs",
            "write_set": ["docs/guide.md"],
            "depends_on": ["w_cli", "w_tests"],
            "worktree_path": "/tmp/wt-docs",
            "branch": "feat/docs",
            "isolated_worktree": True,
        },
    ]
    res = verify_sharding_plan(workers)
    assert res.valid is True
    assert res.status == "verified"
    assert res.write_set_disjoint is True
    assert res.dag_acyclic is True
    assert res.worktree_isolation_compliant is True
    assert res.topological_order == ["w_core", "w_cli", "w_tests", "w_docs"]
    assert res.execution_waves == [["w_core"], ["w_cli", "w_tests"], ["w_docs"]]
    assert [step["worker_id"] for step in res.atomic_merge_order] == [
        "w_core",
        "w_cli",
        "w_tests",
        "w_docs",
    ]


def test_signal2_verify_sharding_plan_fails_closed_on_overlapping_writes() -> None:
    overlapping_workers = [
        {
            "worker_id": "worker_a",
            "write_set": ["tools/shared.py", "tools/a.py"],
            "depends_on": [],
            "worktree_path": "/tmp/wt-a",
            "branch": "feat/a",
        },
        {
            "worker_id": "worker_b",
            "write_set": ["./tools/shared.py", "tools/b.py"],
            "depends_on": [],
            "worktree_path": "/tmp/wt-b",
            "branch": "feat/b",
        },
    ]
    res = verify_sharding_plan(overlapping_workers)
    assert res.valid is False
    assert res.status == "rejected_fail_closed"
    assert res.write_set_disjoint is False
    assert len(res.write_set_conflicts) == 1
    assert res.write_set_conflicts[0]["overlapping_paths"] == ["tools/shared.py"]
    assert res.write_set_conflicts[0]["concurrent"] is True

    # Directory prefix overlap also fails closed
    dir_overlap = [
        {"worker_id": "w1", "write_set": ["tools/sub/"], "depends_on": []},
        {"worker_id": "w2", "write_set": ["tools/sub/file.py"], "depends_on": []},
    ]
    dir_res = verify_sharding_plan(dir_overlap)
    assert dir_res.valid is False
    assert dir_res.write_set_disjoint is False


def test_signal2_verify_sharding_plan_fails_closed_on_dependency_cycles() -> None:
    cyclic_workers = [
        {"worker_id": "w1", "write_set": ["a.py"], "depends_on": ["w3"]},
        {"worker_id": "w2", "write_set": ["b.py"], "depends_on": ["w1"]},
        {"worker_id": "w3", "write_set": ["c.py"], "depends_on": ["w2"]},
    ]
    res = verify_sharding_plan(cyclic_workers)
    assert res.valid is False
    assert res.status == "rejected_fail_closed"
    assert res.dag_acyclic is False
    assert res.cycle_nodes == ["w1", "w2", "w3"]
    assert res.atomic_merge_order == []

    # Worktree isolation violation also fails closed
    shared_wt = [
        {
            "worker_id": "w1",
            "write_set": ["a.py"],
            "depends_on": [],
            "worktree_path": "/tmp/wt-same",
            "branch": "feat/w1",
        },
        {
            "worker_id": "w2",
            "write_set": ["b.py"],
            "depends_on": [],
            "worktree_path": "/tmp/wt-same",
            "branch": "feat/w2",
        },
    ]
    wt_res = verify_sharding_plan(shared_wt)
    assert wt_res.valid is False
    assert wt_res.worktree_isolation_compliant is False


def test_signal2_protocol_harvester_emits_verified_templates_and_fsm() -> None:
    data = MultiAgentProtocolHarvester().harvest()
    assert data["schema"] == SCHEMA_MULTI_AGENT_PROTOCOLS
    assert data["summary"]["all_templates_formally_verified"] is True
    assert data["summary"]["verified_template_count"] >= 2
    assert "CONFLICT_DETECTED" in data["conflict_recovery_fsm"]["states"]
    assert "ABORTED_FAIL_CLOSED" in data["conflict_recovery_fsm"]["terminal_states"]


# ---------------------------------------------------------------------------
# Signal #3 — Empirical Initialization & Depth-Scaling Laws
# ---------------------------------------------------------------------------


def test_signal3_empirical_init_miner_fits_exact_synthetic_slopes(
    tmp_path: Path,
) -> None:
    profiles_dir = tmp_path / "profiles"
    profiles_dir.mkdir(parents=True)

    # Exact synthetic law:
    #   l2_norm(d) = 10.0 * exp(1.5 * d)   => d(log_norm)/d(depth_frac) == +1.5
    #   stable_rank(d) = 20.0 + 40.0 * d   => d(stable_rank)/d(depth_frac) == +40.0
    #   router_norm(d) = 1.0 * exp(-0.5 * d) => d(log_router_norm)/d(depth_frac) == -0.5
    num_layers = 11  # depth_frac in {0.0, 0.1, ..., 1.0}
    matrix_profiles: list[dict[str, Any]] = []
    router_profiles: list[dict[str, Any]] = []

    for layer_idx in range(num_layers):
        d = layer_idx / float(num_layers - 1)
        matrix_profiles.append(
            {
                "tensor_name": f"model.layers.{layer_idx}.self_attn.k_proj.weight",
                "rows": 512,
                "cols": 2048,
                "dtype": "BF16",
                "subsystem": "attention_and_norms",
                "layer_index": layer_idx,
                "l2_norm": 10.0 * math.exp(1.5 * d),
                "stable_rank": 20.0 + 40.0 * d,
                "outlier_fraction_6sigma": 0.0005 + 0.001 * d,
                "std": 0.02,
            }
        )
        router_profiles.append(
            {
                "tensor_name": f"model.layers.{layer_idx}.mlp.gate.weight",
                "layer_index": layer_idx,
                "num_experts": 32,
                "hidden_dim": 2048,
                "dtype": "BF16",
                "expert_row_norm_mean": math.exp(-0.5 * d),
                "expert_row_norm_std": 0.05,
                "mean_abs_cosine": 0.06,
                "max_abs_cosine": 0.25,
                "redundant_expert_pairs": 0,
            }
        )

    # Second model with a 3x larger width intercept (ln(30) vs ln(10)) but SAME slope 1.5
    # to confirm within-model fixed-effects removes cross-model width confounding.
    model2_matrices = [
        {
            "tensor_name": f"model.layers.{layer_idx}.self_attn.k_proj.weight",
            "rows": 1024,
            "cols": 4096,
            "dtype": "BF16",
            "subsystem": "attention_and_norms",
            "layer_index": layer_idx,
            "l2_norm": 30.0 * math.exp(1.5 * (layer_idx / float(num_layers - 1))),
            "stable_rank": 50.0 + 40.0 * (layer_idx / float(num_layers - 1)),
            "outlier_fraction_6sigma": 0.001,
            "std": 0.015,
        }
        for layer_idx in range(num_layers)
    ]

    for name, mps, rps in (
        ("synth-a", matrix_profiles, router_profiles),
        ("synth-b", model2_matrices, []),
    ):
        payload = {
            "schema": "cere.math.checkpoint_static_profile/v1",
            "architecture": {
                "inferred_family": "sparse_moe_transformer",
                "text_layer_count": num_layers,
                "vision_layer_count": 0,
                "draft_layer_count": 0,
            },
            "matrix_profiles": mps,
            "moe_router_profiles": rps,
            "profile_digest": f"sha256:{name}",
        }
        (profiles_dir / f"{name}.static_profile.json").write_text(
            json.dumps(payload), encoding="utf-8"
        )

    result = EmpiricalInitScalingMiner(nas_dir=tmp_path).harvest()
    assert result["schema"] == SCHEMA_EMPIRICAL_INIT_SCALING
    assert result["summary"]["models_profiled"] == 2

    attn_law = result["subsystem_scaling_laws"]["attention_and_norms"]
    assert attn_law["depth_fit_status"] == "within_model_fixed_effects"
    assert attn_law["d_log_norm_d_depth_frac"] == pytest.approx(1.5, abs=1e-5)
    assert attn_law["within_model_centered_log_norm_fit"]["r_squared"] == pytest.approx(
        1.0, abs=1e-5
    )
    assert attn_law["stable_rank_trajectory"]["d_stable_rank_d_depth_frac"] == pytest.approx(
        40.0, abs=1e-4
    )
    assert attn_law["outlier_6sigma_bounds"]["fail_closed_upper_bound"] >= 0.0015

    router_priors = result["moe_router_priors"]
    assert router_priors["d_log_router_norm_d_depth_frac"] == pytest.approx(-0.5, abs=1e-5)

    synth_priors = result["cere_math_synthesize_priors"]
    assert synth_priors["subsystems"]["attention_and_norms"]["depth_log_norm_slope"] == pytest.approx(
        1.5, abs=1e-5
    )


@pytest.mark.skipif(not LIVE_NAS_AVAILABLE, reason="Live NAS profiles not mounted")
def test_signal3_empirical_init_miner_on_live_nas_profiles() -> None:
    result = EmpiricalInitScalingMiner(nas_dir=DEFAULT_NAS_DIR).harvest()
    expected_models = {
        "gpt-oss-20b",
        "gpt-oss-120b",
        "qwen38-27b",
        "olmo-3.1-32b",
        "kimi-linear-48b",
        "qwen4-35b-a3b",
        "minimax-m3.1-flash",
        "qwen38-flash-next",
        "inkling-2-mini",
        "inkling-2-small",
        "inkling-small",
    }
    assert expected_models.issubset(set(result["summary"]["model_ids"]))
    assert result["summary"]["total_moe_routers_mined"] >= 200
    assert "attention_and_norms" in result["cere_math_synthesize_priors"]["subsystems"]


# ---------------------------------------------------------------------------
# Signal #4 — Hardware-Algorithm Kernel Co-Design Profiler (Live cere-math)
# ---------------------------------------------------------------------------


@pytest.mark.skipif(
    not LIVE_CERE_MATH_AVAILABLE, reason="Live cere-math binary or descriptors unavailable"
)
def test_signal4_live_cere_math_physics_and_motif_pareto_ranking() -> None:
    profiler = HardwareKernelCodesignProfiler(
        cere_math_bin=DEFAULT_CERE_MATH_BIN,
        descriptor_dir=DEFAULT_MODEL_DESCRIPTOR_DIR,
        nas_dir=DEFAULT_NAS_DIR,
        descriptors=DEFAULT_DESCRIPTORS,
        hw_profiles=DEFAULT_HW_PROFILES,
    )
    result = profiler.harvest()
    assert result["schema"] == SCHEMA_HARDWARE_KERNEL_CODESIGN
    assert result["summary"]["live_physics_runs"] == 9
    assert result["summary"]["motifs_evaluated"] == 8
    assert result["summary"]["motif_hardware_pairs"] == 24

    expected_motifs = {
        "kimi_delta_attention_kda",
        "gdn_linear_recurrent_attention",
        "mxfp4_moe_blocks",
        "nvfp4_group16",
        "attention_sinks",
        "dflash2_codebook_drafter",
        "recurrent_loop_controllers",
        "hyper_connections",
    }
    seen_motifs = {e["motif_id"] for e in result["global_pareto_ranking"]}
    assert seen_motifs == expected_motifs

    # Check exact roofline bottleneck labels & L2 loop-core residency on inkling-2-mini
    inkling_sm120 = next(
        r
        for r in result["live_physics_matrix"]
        if r["model_id"] == "inkling-2-mini" and r["hardware_profile"] == "blackwell_sm120"
    )
    assert inkling_sm120["decode_c1_bottleneck"] == "MemoryBandwidthBound"
    assert inkling_sm120["prefill_4096_bottleneck"] == "ComputeBound"
    assert inkling_sm120["cuda_graph_safe"] is True
    assert inkling_sm120["l2_loop_core_residency"]["loop_core_shared_l2_hit_rate"] > 0.0

    # Verify exact effective_intelligence_per_sec = tok_s * citb_gap_proxy & ordering
    global_list = result["global_pareto_ranking"]
    prev_score = float("inf")
    for rank_idx, entry in enumerate(global_list, start=1):
        assert entry["global_pareto_rank"] == rank_idx
        expected_score = round(entry["tok_s"] * entry["citb_gap_proxy"], 4)
        assert entry["effective_intelligence_per_sec"] == pytest.approx(
            expected_score, rel=1e-4, abs=1e-3
        )
        assert entry["effective_intelligence_per_sec"] <= prev_score + 1e-9
        prev_score = entry["effective_intelligence_per_sec"]

    # Verify true 2D Pareto non-dominance per hardware profile
    for hw in DEFAULT_HW_PROFILES:
        hw_items = result["pareto_by_hardware"][hw]
        assert len(hw_items) == 8
        frontier = [e for e in hw_items if e["hw_pareto_optimal"]]
        assert len(frontier) >= 1
        for opt in frontier:
            for other in hw_items:
                if other["entry_id"] == opt["entry_id"]:
                    continue
                dominates = (
                    other["tok_s"] >= opt["tok_s"]
                    and other["citb_gap_proxy"] >= opt["citb_gap_proxy"]
                    and (
                        other["tok_s"] > opt["tok_s"]
                        or other["citb_gap_proxy"] > opt["citb_gap_proxy"]
                    )
                )
                assert not dominates, f"{other['entry_id']} dominates {opt['entry_id']}"


# ---------------------------------------------------------------------------
# Full CLI End-to-End Test (tmp_path isolated, ET-only report, SHA-256 manifest)
# ---------------------------------------------------------------------------


@pytest.mark.skipif(
    not (LIVE_NAS_AVAILABLE and LIVE_CERE_MATH_AVAILABLE),
    reason="Live NAS profiles and cere-math binary required for full E2E CLI test",
)
def test_cli_e2e_produces_all_artifacts_et_only_report_and_zero_external_writes(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out_dir = tmp_path / "fourth_wave_out"
    exit_code = main(
        [
            "--out-dir",
            str(out_dir),
            "--nas-dir",
            str(DEFAULT_NAS_DIR),
            "--cere-math-bin",
            str(DEFAULT_CERE_MATH_BIN),
            "--descriptor-dir",
            str(DEFAULT_MODEL_DESCRIPTOR_DIR),
            "--json",
        ]
    )
    assert exit_code == 0

    stdout_payload = json.loads(capsys.readouterr().out)
    assert stdout_payload["schema"] == SCHEMA_FOURTH_WAVE_MANIFEST
    assert stdout_payload["status"] == "completed"

    expected_files = (
        "multimodal_code_grounding.json",
        "multi_agent_protocols.json",
        "empirical_init_scaling_laws.json",
        "hardware_kernel_codesign.json",
        "FOURTH_WAVE_FRONTIER_REPORT.md",
        "fourth_wave_manifest.json",
    )
    for fname in expected_files:
        fpath = out_dir / fname
        assert fpath.is_file(), f"Missing expected artifact: {fname}"
        assert str(fpath.resolve()).startswith(str(out_dir.resolve()))

    # Verify manifest SHA-256 digests match files on disk and stay inside tmp_path
    manifest = json.loads((out_dir / "fourth_wave_manifest.json").read_text(encoding="utf-8"))
    for fname, meta in manifest["artifacts"].items():
        art_path = Path(meta["path"])
        assert str(art_path.resolve()).startswith(str(out_dir.resolve()))
        assert "/var/lib/axon-forge" not in str(art_path)
        assert "/mnt/nas/Models" not in str(art_path)
        assert meta["sha256"] == sha256_file(art_path)
        assert meta["size_bytes"] == art_path.stat().st_size

    # Verify Eastern Time only in markdown report (ZERO UTC anywhere)
    report_text = (out_dir / "FOURTH_WAVE_FRONTIER_REPORT.md").read_text(encoding="utf-8")
    assert "America/New_York" in report_text
    assert "(ET)" in report_text
    assert "UTC" not in report_text
