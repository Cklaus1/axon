#!/usr/bin/env python3
"""Unit tests for the 9-Pillar x 7-Level NAS Harvest Registry Auto-Ingestor (strictly tmp_path)."""

from __future__ import annotations

import json
import os
import re
import stat
import sys
from pathlib import Path

import pytest

from tools.cere_intelligence import nas_registry_ingestor as nri


def _populate_synthetic_nas_harvest(nas_root: Path, *, cka_val: float = 0.930352) -> None:
    (nas_root / "meta_knowledge").mkdir(parents=True, exist_ok=True)
    (nas_root / "third_wave").mkdir(parents=True, exist_ok=True)
    (nas_root / "fourth_wave").mkdir(parents=True, exist_ok=True)

    (nas_root / "meta_knowledge" / "failure_antipattern_catalog.json").write_text(
        json.dumps(
            {
                "summary": {
                    "total_records_scanned": 654,
                    "total_classified_records": 62,
                    "top_priority_category": "missing_edge_case_guard",
                }
            }
        ),
        encoding="utf-8",
    )
    (nas_root / "meta_knowledge" / "metacognitive_calibration_profiles.json").write_text(
        json.dumps(
            {
                "summary": {
                    "profiles_analyzed": 9,
                    "mean_ece_10bin": 0.117671,
                    "mean_brier_score": 0.019813,
                }
            }
        ),
        encoding="utf-8",
    )
    (nas_root / "meta_knowledge" / "cross_family_complementarity.json").write_text(
        json.dumps(
            {
                "summary": {
                    "num_models": 10,
                    "full_fleet_oracle_pass_rate": 1.0,
                    "most_complementary_pair": {
                        "model_a": "MiniMaxAI--MiniMax-M3.1-Flash",
                        "model_b": "openai--gpt-oss-120b",
                        "pair_oracle_pass_rate": 1.0,
                    },
                }
            }
        ),
        encoding="utf-8",
    )
    (nas_root / "meta_knowledge" / "fleet_tokenizer_benchmark.json").write_text(
        json.dumps(
            {
                "summary": {
                    "checkpoints_benchmarked": 27,
                    "with_think_tags": 25,
                    "with_tool_call_delimiters": 27,
                    "most_compact_code_tokenizer": "allenai--Olmo-3.1-32B-Instruct",
                    "best_overall_tokens_per_loc": 12.2553,
                }
            }
        ),
        encoding="utf-8",
    )
    (nas_root / "third_wave" / "cka_platonic_alignment_map.json").write_text(
        json.dumps(
            {
                "pairs": [
                    {
                        "donor_model": "kimi-linear-48b",
                        "target_model": "inkling-2-mini",
                        "donor_hidden_dim": 2304,
                        "linear_cka": cka_val,
                        "heldout_r2": 0.884086,
                        "bridge_class": "DirectLinearBridge",
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    (nas_root / "third_wave" / "universal_moe_expert_atlas.json").write_text(
        json.dumps(
            {
                "fleet_summary": {
                    "total_profiles_scanned": 11,
                    "total_routers_indexed": 345,
                    "total_expert_slots_indexed": 86736,
                    "total_redundant_expert_pairs_gt_0_70": 92369,
                    "highest_redundancy_model": "qwen4-35b-a3b",
                }
            }
        ),
        encoding="utf-8",
    )
    (nas_root / "third_wave" / "security_boundary_geometry.json").write_text(
        json.dumps(
            {
                "model_dim": 2304,
                "orthogonality_certification": {
                    "certified_refusal_subspace_overlap": 1.388e-17,
                    "certified_coding_subspace_overlap": 3.816e-17,
                    "all_constraints_certified": True,
                },
                "separation_metrics": {
                    "separation_roc_auc": 1.0,
                    "separation_fisher_snr": 186.255363,
                },
            }
        ),
        encoding="utf-8",
    )
    (nas_root / "third_wave" / "conciseness_steering_vectors.json").write_text(
        json.dumps(
            {
                "model_dim": 2304,
                "orthogonality_certification": {
                    "certified_refusal_subspace_overlap": 3.903e-18,
                    "certified_reasoning_subspace_overlap": 3.057e-17,
                    "all_constraints_certified": True,
                },
                "projected_efficiency_savings": {"latency_reduction_pct": 57.37},
            }
        ),
        encoding="utf-8",
    )
    (nas_root / "third_wave" / "ast_speculative_spectra.json").write_text(
        json.dumps(
            {
                "drafters": {
                    "DFlash2": {
                        "ast_adaptive_policy": {"adaptive_corpus_weighted_speedup": 2.67076}
                    }
                }
            }
        ),
        encoding="utf-8",
    )
    (nas_root / "fourth_wave" / "empirical_init_scaling_laws.json").write_text(
        json.dumps(
            {
                "summary": {"models_profiled": 11},
                "moe_router_priors": {
                    "d_log_router_norm_d_depth_frac": -0.623232,
                    "expert_row_norm_mean": {"count": 345},
                },
            }
        ),
        encoding="utf-8",
    )
    (nas_root / "fourth_wave" / "hardware_kernel_codesign.json").write_text(
        json.dumps(
            {
                "summary": {
                    "top_motif_hardware_pair": {
                        "entry_id": "mxfp4_moe_blocks@blackwell_sm120",
                        "effective_intelligence_per_sec": 717.0329,
                        "tok_s": 793.7645,
                    }
                }
            }
        ),
        encoding="utf-8",
    )
    (nas_root / "fourth_wave" / "multimodal_code_grounding.json").write_text(
        json.dumps(
            {
                "summary": {
                    "models_scanned": 11,
                    "multimodal_models": 7,
                    "total_vision_encoder_mib": 5594.892,
                    "total_audio_encoder_mib": 10.008,
                },
                "model_inventory": [
                    {"model_id": "inkling-2-mini", "vision_encoder": {"tensor_count": 422}}
                ],
            }
        ),
        encoding="utf-8",
    )


def _create_mock_cere_math_bin(tmp_path: Path) -> Path:
    """Create a standalone executable mock `cere-math` implementing `registry register`."""
    script = tmp_path / "mock-cere-math"
    script.write_text(
        f"""#!{sys.executable}
import json, sys
from pathlib import Path

args = sys.argv[1:]
if len(args) < 2 or args[0] != "registry" or args[1] != "register":
    print("unsupported command", file=sys.stderr)
    sys.exit(2)

dir_idx = args.index("--dir") + 1
file_idx = args.index("--file") + 1
reg_dir = Path(args[dir_idx])
payload = json.loads(Path(args[file_idx]).read_text(encoding="utf-8"))

assets_dir = reg_dir / "assets"
assets_dir.mkdir(parents=True, exist_ok=True)
index_path = reg_dir / "index.json"
if index_path.is_file():
    index = json.loads(index_path.read_text(encoding="utf-8"))
else:
    index = {{"schema": "cere.intelligence_registry.index/v1", "asset_count": 0, "assets": {{}}}}

assets = index["assets"]
asset_id = payload.get("id") or ""
if not asset_id:
    prefix = payload.get("pillar") or "CERE-MATH"
    existing_nums = [
        int(k.split("-")[-1])
        for k in assets
        if k.startswith(prefix + "-") and k.split("-")[-1].isdigit()
    ]
    next_n = max(existing_nums, default=0) + 1
    asset_id = f"{{prefix}}-{{next_n:04d}}"
    payload["id"] = asset_id

assets[asset_id] = payload
index["asset_count"] = len(assets)
(assets_dir / f"{{asset_id}}.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
index_path.write_text(json.dumps(index, indent=2), encoding="utf-8")
print(json.dumps({{"status": "ok", "asset": payload}}))
""",
        encoding="utf-8",
    )
    os.chmod(script, os.stat(script).st_mode | stat.S_IEXEC)
    return script


def test_dry_run_builds_all_9_pillars_and_never_mutates_registry(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    nas_dir = tmp_path / "nas_harvest"
    reg_dir = tmp_path / "registry"
    dry_out = tmp_path / "dry_payloads"
    _populate_synthetic_nas_harvest(nas_dir)

    rc = nri.main(
        [
            "--nas-dir",
            str(nas_dir),
            "--registry-dir",
            str(reg_dir),
            "--dry-run",
            "--out",
            str(dry_out),
            "--json",
        ]
    )
    assert rc == 0
    assert not reg_dir.exists()  # Dry-run NEVER mutates registry_dir!

    report = json.loads(capsys.readouterr().out)
    assert report["dry_run"] is True
    assert report["records_built"] == 9
    assert report["failed"] == 0
    assert re.search(r"\b(?:EST|EDT)\b", report["generated_at_et"]) is not None
    assert "UTC" not in json.dumps(report)

    pairs = {(r["pillar"], r["transfer_level"]) for r in report["records"]}
    assert pairs == {
        ("CERE-EVAL", "L2"),
        ("CERE-NEUR", "L5"),
        ("CERE-NEUR", "L6"),
        ("CERE-SAFE", "L5"),
        ("CERE-COG", "L5"),
        ("CERE-OPT", "L4"),
        ("CERE-EXEC", "L3"),
        ("CERE-KNOW", "L1"),
        ("CERE-ARCH", "L6"),
    }

    by_name = {r["name"]: r for r in report["records"]}
    assert by_name["nas_neur_kimi_to_inkling_direct_linear_bridge_cka"]["metrics"]["linear_cka"] == pytest.approx(0.930352, abs=1e-6)
    assert by_name["nas_neur_universal_moe_expert_atlas"]["metrics"]["total_redundant_expert_pairs_gt_0_70"] == 92369
    assert by_name["nas_safe_orthogonal_tool_boundary_security_guard"]["metrics"]["certified_refusal_subspace_overlap"] < 1e-6
    assert by_name["nas_cog_orthogonal_conciseness_steering_vector"]["metrics"]["latency_reduction_pct"] == pytest.approx(57.37, abs=0.01)
    assert by_name["nas_opt_empirical_init_depth_scaling_laws"]["metrics"]["d_log_router_norm_d_depth_frac"] == pytest.approx(-0.623232, abs=1e-6)
    assert by_name["nas_exec_hw_motif_pareto_and_ast_speculative_codesign"]["metrics"]["top_motif_hardware_pair"] == "mxfp4_moe_blocks@blackwell_sm120"
    assert by_name["nas_exec_hw_motif_pareto_and_ast_speculative_codesign"]["metrics"]["ast_adaptive_speedup"] == pytest.approx(2.6708, abs=1e-3)
    assert by_name["nas_know_fleet_tokenizer_efficiency_benchmark"]["metrics"]["best_overall_tokens_per_loc"] == pytest.approx(12.2553, abs=1e-4)
    assert by_name["nas_arch_multimodal_encoder_freeze_contract"]["metrics"]["inkling_vision_freeze_tensors"] == 422

    # Dry-run emitted 9 JSON payloads to --out
    assert len(list(dry_out.glob("*.json"))) == 9


def test_live_registration_is_idempotent_and_updates_in_place_on_change(tmp_path: Path) -> None:
    nas_dir = tmp_path / "nas_harvest"
    reg_dir = tmp_path / "registry"
    _populate_synthetic_nas_harvest(nas_dir, cka_val=0.930352)
    mock_bin = _create_mock_cere_math_bin(tmp_path)

    # 1) First live run registers all 9 assets cleanly
    rep1 = nri.ingest_nas_records(
        nas_dir=nas_dir,
        registry_dir=reg_dir,
        cere_math_bin=mock_bin,
        dry_run=False,
    )
    assert rep1["records_built"] == 9
    assert rep1["registered"] == 9
    assert rep1["updated"] == 0
    assert rep1["skipped_idempotent"] == 0
    assert rep1["failed"] == 0

    idx1 = json.loads((reg_dir / "index.json").read_text(encoding="utf-8"))
    assert idx1["asset_count"] == 9

    # 2) Second live run with unchanged NAS files skips ALL 9 idempotently (ZERO duplicates!)
    rep2 = nri.ingest_nas_records(
        nas_dir=nas_dir,
        registry_dir=reg_dir,
        cere_math_bin=mock_bin,
        dry_run=False,
    )
    assert rep2["registered"] == 0
    assert rep2["updated"] == 0
    assert rep2["skipped_idempotent"] == 9
    assert rep2["failed"] == 0
    idx2 = json.loads((reg_dir / "index.json").read_text(encoding="utf-8"))
    assert idx2["asset_count"] == 9

    # 3) Mutating ONE NAS file updates ONLY that asset in-place by its existing ID (still 9 total!)
    _populate_synthetic_nas_harvest(nas_dir, cka_val=0.941200)
    rep3 = nri.ingest_nas_records(
        nas_dir=nas_dir,
        registry_dir=reg_dir,
        cere_math_bin=mock_bin,
        dry_run=False,
    )
    assert rep3["registered"] == 0
    assert rep3["updated"] == 1
    assert rep3["skipped_idempotent"] == 8
    assert rep3["failed"] == 0
    idx3 = json.loads((reg_dir / "index.json").read_text(encoding="utf-8"))
    assert idx3["asset_count"] == 9
    updated_item = next(r for r in rep3["results"] if r["action"] == "updated")
    assert updated_item["name"] == "nas_neur_kimi_to_inkling_direct_linear_bridge_cka"
    assert idx3["assets"][updated_item["asset_id"]]["version"] == 2


def test_empty_nas_dir_and_missing_binary_fail_closed_cleanly(tmp_path: Path) -> None:
    empty = tmp_path / "empty_nas"
    empty.mkdir()
    rep_empty = nri.ingest_nas_records(
        nas_dir=empty,
        registry_dir=tmp_path / "reg_empty",
        cere_math_bin=tmp_path / "missing-bin",
        dry_run=False,
    )
    assert rep_empty["records_built"] == 0
    assert rep_empty["failed"] == 0

    nas_dir = tmp_path / "nas_with_data"
    reg_dir = tmp_path / "reg_fail"
    _populate_synthetic_nas_harvest(nas_dir)
    rep_fail = nri.ingest_nas_records(
        nas_dir=nas_dir,
        registry_dir=reg_dir,
        cere_math_bin=tmp_path / "definitely_missing_cere_math",
        dry_run=False,
    )
    assert rep_fail["records_built"] == 9
    assert rep_fail["failed"] == 9
    assert not (reg_dir / "index.json").exists()


def test_extraction_level_snake_case_and_backfill_from_l4_default(tmp_path: Path) -> None:
    nas_dir = tmp_path / "nas_harvest"
    reg_dir = tmp_path / "registry"
    _populate_synthetic_nas_harvest(nas_dir)
    mock_bin = _create_mock_cere_math_bin(tmp_path)

    # 1) All 9 records emit canonical snake_case extraction_level expected by cere-math registry.rs
    recs = nri.build_nas_capability_records(nas_dir)
    assert len(recs) == 9
    expected_levels = {
        "nas_eval_antipattern_calibration_complementarity": "l2_reasoning_strategy",
        "nas_neur_kimi_to_inkling_direct_linear_bridge_cka": "l5_internal_conceptual_feature",
        "nas_neur_universal_moe_expert_atlas": "l6_expert_group",
        "nas_safe_orthogonal_tool_boundary_security_guard": "l5_internal_conceptual_feature",
        "nas_cog_orthogonal_conciseness_steering_vector": "l5_internal_conceptual_feature",
        "nas_opt_empirical_init_depth_scaling_laws": "l4_learned_behavior",
        "nas_exec_hw_motif_pareto_and_ast_speculative_codesign": "l3_mathematical_algorithm",
        "nas_know_fleet_tokenizer_efficiency_benchmark": "l1_factual_knowledge",
        "nas_arch_multimodal_encoder_freeze_contract": "l6_expert_group",
    }
    assert {r["name"]: r["extraction_level"] for r in recs} == expected_levels

    # 2) Initial live registration populates registry
    rep1 = nri.ingest_nas_records(
        nas_dir=nas_dir,
        registry_dir=reg_dir,
        cere_math_bin=mock_bin,
        dry_run=False,
    )
    assert rep1["registered"] == 9
    assert rep1["failed"] == 0

    # 3) Simulate legacy RSI v3.6 Run 2 bug where all 9 assets defaulted to l4_learned_behavior
    index_path = reg_dir / "index.json"
    idx = json.loads(index_path.read_text(encoding="utf-8"))
    for asset_id, asset in idx["assets"].items():
        asset["extraction_level"] = "l4_learned_behavior"
        (reg_dir / "assets" / f"{asset_id}.json").write_text(json.dumps(asset, indent=2), encoding="utf-8")
    index_path.write_text(json.dumps(idx, indent=2), encoding="utf-8")

    # 4) Re-running ingestor MUST update the 8 non-L4 assets in-place and skip only the true L4 asset!
    rep_fix = nri.ingest_nas_records(
        nas_dir=nas_dir,
        registry_dir=reg_dir,
        cere_math_bin=mock_bin,
        dry_run=False,
    )
    assert rep_fix["registered"] == 0
    assert rep_fix["updated"] == 8
    assert rep_fix["skipped_idempotent"] == 1
    assert rep_fix["failed"] == 0

    fixed_idx = json.loads(index_path.read_text(encoding="utf-8"))
    assert fixed_idx["asset_count"] == 9
    assert {a["name"]: a["extraction_level"] for a in fixed_idx["assets"].values()} == expected_levels

    # 5) Subsequent run skips all 9 idempotently
    rep_idem = nri.ingest_nas_records(
        nas_dir=nas_dir,
        registry_dir=reg_dir,
        cere_math_bin=mock_bin,
        dry_run=False,
    )
    assert rep_idem["updated"] == 0
    assert rep_idem["skipped_idempotent"] == 9
