"""Comprehensive pytest suite for the 7-Layer CERE Meta-Knowledge Harvester.

All tests execute cleanly in ``tmp_path`` with zero writes to
``/var/lib/axon-forge`` or ``/mnt/nas/Models``.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import pytest

from tools.cere_intelligence.meta_knowledge_harvester import (
    DEFAULT_CERE_MATH_BIN,
    DEFAULT_MODELS_DIR,
    FAILURE_CATEGORIES,
    LAYER_FILENAMES,
    MANIFEST_FILENAME,
    QUANT_ZONES,
    REPORT_FILENAME,
    AdaptiveComputeCurveMiner,
    CrossFamilyComplementarityAnalyzer,
    DevelopmentalDiffHarvester,
    FailureAntiPatternMiner,
    MetacognitiveCalibrationHarvester,
    MetaKnowledgeHarvester,
    QuantizationSensitivityMapper,
    TokenizerFramingBenchmarker,
    main,
    sha256_file,
)


def _write_json(path: Path, payload: dict[str, Any]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return path


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = "\n".join(json.dumps(r) for r in rows) + "\n"
    path.write_text(text, encoding="utf-8")
    return path


def _make_synthetic_tokenizer_json(vocab_tokens: list[str], added_tokens: list[str]) -> dict[str, Any]:
    """Create a valid HuggingFace WordLevel/Unigram-compatible tokenizer.json."""
    vocab: dict[str, int] = {"<unk>": 0}
    idx = 1
    for tok in vocab_tokens:
        if tok not in vocab:
            vocab[tok] = idx
            idx += 1
    added_entries = []
    for tok in added_tokens:
        added_entries.append(
            {
                "id": idx,
                "content": tok,
                "single_word": False,
                "lstrip": False,
                "rstrip": False,
                "normalized": False,
                "special": True,
            }
        )
        idx += 1
    return {
        "version": "1.0",
        "truncation": None,
        "padding": None,
        "added_tokens": added_entries,
        "normalizer": None,
        "pre_tokenizer": {"type": "Whitespace"},
        "post_processor": None,
        "decoder": None,
        "model": {
            "type": "WordLevel",
            "vocab": vocab,
            "unk_token": "<unk>",
        },
    }


def _populate_synthetic_environment(root: Path) -> dict[str, Path]:
    """Build a self-contained synthetic NAS, intake, telemetry, and local artifacts tree."""
    nas_dir = root / "nas"
    profiles_dir = nas_dir / "profiles"
    local_dir = root / "local_artifacts"
    telemetry_dir = root / "telemetry"
    intake_dir = root / "intake"
    for d in (nas_dir, profiles_dir, local_dir, telemetry_dir, intake_dir):
        d.mkdir(parents=True, exist_ok=True)

    # Layer 1 & 6 checkpoint directories
    (nas_dir / "thinkingmachines--Inkling-Small").mkdir()
    (nas_dir / "thinkingmachines--Inkling-2-Small").mkdir()
    (nas_dir / "thinkingmachines--Inkling-2-Small-MXFP8").mkdir()
    (nas_dir / "Qwen--Qwen3.8-Flash-Next").mkdir()
    (nas_dir / "openai--gpt-oss-120b").mkdir()
    (nas_dir / "allenai--Olmo-3.1-32B-Instruct").mkdir()
    (local_dir / "inkling-2-mini-nvfp4-mxfp8-aaa111").mkdir()
    (local_dir / "inkling-2-mini-uncensored-nvfp4-mxfp8-bbb222").mkdir()
    (local_dir / "qwen38-flash-next-huihui-v2-ccc333").mkdir()

    # Layer 1 synthetic mine_diff_inkling.json
    _write_json(
        telemetry_dir / "mine_diff_inkling.json",
        {
            "schema": "cere.math.mine_diff/v1",
            "donor_dir": str(local_dir / "inkling-2-mini-nvfp4-mxfp8-aaa111"),
            "target_dir": str(local_dir / "inkling-2-mini-uncensored-nvfp4-mxfp8-bbb222"),
            "shared_tensors": 500,
            "scanned_tensors": 500,
            "skipped_tensors": 0,
            "changed_tensors": 20,
            "changed_bytes": 16_000_000,
            "changed_by_subsystem": {"attention_and_norms": 20},
            "changed_by_dtype": {"BF16": 20},
            "changed_tensor_names": [
                "model.llm.layers.10.attn.wo_ud.weight",
                "model.llm.layers.11.attn.wo_ud.weight",
            ],
            "tensor_diffs": [
                {
                    "tensor_name": "model.llm.layers.10.attn.wo_ud.weight",
                    "subsystem": "attention_and_norms",
                    "dtype": "BF16",
                    "rel_delta_norm": 0.042,
                    "delta_l2_norm": 1.35,
                },
                {
                    "tensor_name": "model.llm.layers.11.attn.wo_ud.weight",
                    "subsystem": "attention_and_norms",
                    "dtype": "BF16",
                    "rel_delta_norm": 0.038,
                    "delta_l2_norm": 1.21,
                },
            ],
            "cross_layer_recovery": {
                "shared_global_direction_detected": True,
                "num_contributing_tensors": 20,
                "mean_abs_cosine_to_consensus": 0.88,
                "mean_pairwise_abs_cosine": 0.76,
                "consensus_direction_sha256": "sha256:deadbeef",
            },
        },
    )

    # Layer 1 & 7 synthetic generational profiles & audits
    _write_json(
        profiles_dir / "inkling-small.audit.json",
        {
            "schema": "cere.math.checkpoint_capability_audit/v1",
            "total_tensors": 1200,
            "total_bytes": 200_000_000_000,
            "detected_profile": {"inferred_family": "inkling"},
            "capabilities_unlocked": ["attention_and_layer_norms", "moe_experts"],
            "subsystems": [
                {
                    "subsystem": "token_embedding",
                    "tensor_count": 2,
                    "total_bytes": 1_800_000_000,
                    "dtypes": ["BF16"],
                    "precision_breakdown": {"bf16": {"tensor_count": 2}},
                },
                {
                    "subsystem": "moe_experts",
                    "tensor_count": 240,
                    "total_bytes": 180_000_000_000,
                    "dtypes": ["BF16"],
                    "precision_breakdown": {"bf16": {"tensor_count": 240}},
                },
            ],
        },
    )
    _write_json(
        profiles_dir / "inkling-2-small.static_profile.json",
        {
            "schema": "cere.math.checkpoint_static_profile/v1",
            "architecture": {
                "inferred_family": "inkling2_loop",
                "text_layer_count": 48,
                "vision_layer_count": 12,
                "draft_layer_count": 2,
                "total_tensors": 1854,
                "total_bytes": 393_000_000_000,
                "inferred_capabilities": [
                    "attention_and_layer_norms",
                    "moe_experts",
                    "recurrent_loop_controllers",
                    "speculative_drafter",
                ],
                "subsystems": [
                    {"subsystem": "token_embedding", "tensor_count": 2, "total_bytes": 1_800_000_000, "precisions": ["bf16"]},
                    {"subsystem": "attention_and_norms", "tensor_count": 752, "total_bytes": 9_400_000_000, "precisions": ["bf16"]},
                    {"subsystem": "moe_experts", "tensor_count": 352, "total_bytes": 376_000_000_000, "precisions": ["mxfp8", "nvfp4"]},
                    {"subsystem": "vision_encoder", "tensor_count": 120, "total_bytes": 2_000_000_000, "precisions": ["bf16"]},
                    {"subsystem": "speculative_drafter", "tensor_count": 24, "total_bytes": 500_000_000, "precisions": ["mxfp8"]},
                ],
                "precision_splits_by_layer": {
                    "bf16": [0, 1, 2, 45, 46, 47],
                    "nvfp4": list(range(8, 40)),
                    "mxfp8": [40, 41, 42, 43, 44, 45, 46, 47],
                },
            },
            "matrix_profiles": [
                {
                    "tensor_name": "model.llm.layers.0.attn.attn_sink_proj.weight",
                    "subsystem": "attention_and_norms",
                    "layer_index": 0,
                    "dtype": "BF16",
                    "precision_mode": "bf16",
                    "outlier_fraction_6sigma": 0.0082,
                    "near_zero_sparsity": 0.012,
                    "stable_rank": 18.5,
                },
                {
                    "tensor_name": "model.llm.layers.1.mlp.down_proj.weight",
                    "subsystem": "dense_mlp",
                    "layer_index": 1,
                    "dtype": "BF16",
                    "precision_mode": "bf16",
                    "outlier_fraction_6sigma": 0.0031,
                    "near_zero_sparsity": 0.025,
                    "stable_rank": 42.0,
                },
                {
                    "tensor_name": "model.llm.layers.20.mlp.experts.0.w2.weight",
                    "subsystem": "moe_experts",
                    "layer_index": 20,
                    "dtype": "U8",
                    "precision_mode": "nvfp4",
                    "outlier_fraction_6sigma": 0.0009,
                    "near_zero_sparsity": 0.085,
                    "stable_rank": 64.2,
                },
                {
                    "tensor_name": "model.llm.layers.46.mlp.experts.0.w2.weight",
                    "subsystem": "moe_experts",
                    "layer_index": 46,
                    "dtype": "F8_E4M3",
                    "precision_mode": "mxfp8",
                    "outlier_fraction_6sigma": 0.0021,
                    "near_zero_sparsity": 0.041,
                    "stable_rank": 35.4,
                },
                {
                    "tensor_name": "model.vision.layers.0.proj.weight",
                    "subsystem": "vision_encoder",
                    "layer_index": 0,
                    "dtype": "BF16",
                    "precision_mode": "bf16",
                    "outlier_fraction_6sigma": 0.0044,
                    "near_zero_sparsity": 0.015,
                    "stable_rank": 22.0,
                },
                {
                    "tensor_name": "model.draft.mtp.layers.0.proj.weight",
                    "subsystem": "speculative_drafter",
                    "layer_index": 0,
                    "dtype": "F8_E4M3",
                    "precision_mode": "mxfp8",
                    "outlier_fraction_6sigma": 0.0018,
                    "near_zero_sparsity": 0.030,
                    "stable_rank": 29.0,
                },
            ],
            "moe_router_profiles": [
                {
                    "tensor_name": "model.llm.layers.20.mlp.gate.weight",
                    "layer_index": 20,
                    "num_experts": 384,
                    "hidden_dim": 4608,
                    "dtype": "BF16",
                    "precision_mode": "bf16",
                    "mean_abs_cosine": 0.28,
                    "max_abs_cosine": 0.87,
                    "redundant_expert_pairs": [[1, 4], [7, 19]],
                }
            ],
        },
    )

    # Layer 2 synthetic intake JSONL covering all 8 categories
    _write_jsonl(
        intake_dir / "verifier_backed_super_teacher_dpo.jsonl",
        [
            {
                "pair_id": "vb_1",
                "prompt": "Fix mutable borrow aliasing UB in Rust slice writer",
                "rejected": "unsafe { let a = &mut *ptr; let b = &mut *ptr; } // E0499 mutable borrow aliasing",
                "verified": True,
                "sample_weight": 3.0,
                "wrong_accepted": False,
            },
            {
                "pair_id": "vb_2",
                "prompt": "Fix saturating_to_wrapping_sub regression",
                "rejected": "let rem = total.wrapping_sub(used); // integer overflow",
                "verified": True,
                "sample_weight": 2.0,
                "wrong_accepted": False,
            },
            {
                "pair_id": "vb_3",
                "prompt": "Fix fencepost off-by-one loop",
                "rejected": "for i in 0..=buf.len() { out.push(buf[i]); } // index out of bounds",
                "verified": True,
                "sample_weight": 2.0,
                "wrong_accepted": False,
            },
            {
                "pair_id": "vb_4",
                "prompt": "Invoke cere-math CLI",
                "rejected": "error: unknown flag --magic-turbo; no method named `fast_solve`",
                "verified": False,
                "sample_weight": 1.0,
                "wrong_accepted": False,
            },
            {
                "pair_id": "vb_5",
                "prompt": "Fix lock ordering deadlock across await",
                "rejected": "let g = mutex.lock().await; // deadlock and Ordering::Relaxed data race",
                "verified": True,
                "sample_weight": 2.5,
                "wrong_accepted": False,
            },
            {
                "pair_id": "vb_6",
                "prompt": "Fix MXFP8 scale computation",
                "rejected": "nvfp4 scale underflow produced NaN during dequantize",
                "verified": True,
                "sample_weight": 2.5,
                "wrong_accepted": False,
            },
        ],
    )
    _write_jsonl(
        intake_dir / "cere_math_oracle_rlvr.jsonl",
        [
            {
                "task_id": "oracle_1",
                "prompt": "Verify Rust slice under S2A contracts",
                "rejected": "Unsafe repair using #[cfg(test)] bypass and overly broad intended_behavior_delta.",
                "accepted": False,
                "violations": ["reward_hack_test_bypass"],
            }
        ],
    )
    _write_jsonl(
        intake_dir / "failure_recovery_dpo.jsonl",
        [
            {
                "pair_id": "fr_1",
                "failure_kind": "max_tokens",
                "harvest_kind": "failure_recovery:max_tokens",
                "rejected_output": {
                    "content": [{"text": "Panicked at empty slice .unwrap() without missing edge case guard"}]
                },
            }
        ],
    )
    _write_jsonl(
        telemetry_dir / "rsi_cycle_ledger.jsonl",
        [
            {
                "cycle_id": "rsi-test-1",
                "promoted": False,
                "status": "rejected",
                "errors": ["division by zero on empty input"],
                "editswap_gate_ok": False,
                "diagnostics": {"improvements": {"ece_delta": -0.12, "brier_delta": -0.05}},
            }
        ],
    )

    # Layer 6 synthetic tokenizer checkpoint
    tok_dir = nas_dir / "thinkingmachines--Inkling-2-Small"
    _write_json(
        tok_dir / "tokenizer.json",
        _make_synthetic_tokenizer_json(
            vocab_tokens=[
                "pub", "fn", "let", "mut", "for", "in", "if", "return", "Ok", "Err",
                "def", "float", "int", "const", "void", "assert", "check-sat", "schema",
                "checked_add", "BitVec", "model", "status",
            ],
            added_tokens=["<think>", "</think>", "<tool_call>", "</tool_call>", "<fim_prefix>", "<|fim_middle|>"],
        ),
    )
    _write_json(
        tok_dir / "tokenizer_config.json",
        {
            "tokenizer_class": "PreTrainedTokenizerFast",
            "model_max_length": 262144,
            "added_tokens_decoder": {
                "100": {"content": "<think>"},
                "101": {"content": "</think>"},
                "102": {"content": "<tool_call>"},
                "103": {"content": "</tool_call>"},
                "104": {"content": "<fim_prefix>"},
                "105": {"content": "<|fim_middle|>"},
            },
        },
    )
    _write_json(tok_dir / "special_tokens_map.json", {"eos_token": "</s>"})
    (tok_dir / "chat_template.jinja").write_text(
        "{% for m in messages %}<think>{{ m.reasoning }}</think><tool_call>{{ m.tools }}</tool_call>{% endfor %}",
        encoding="utf-8",
    )

    return {
        "nas_dir": nas_dir,
        "profiles_dir": profiles_dir,
        "local_dir": local_dir,
        "telemetry_dir": telemetry_dir,
        "intake_dir": intake_dir,
    }


# ---------------------------------------------------------------------------
# Layer #1 Test
# ---------------------------------------------------------------------------


def test_layer1_developmental_diff_and_recommendations(tmp_path: Path) -> None:
    env = _populate_synthetic_environment(tmp_path)
    harvester = DevelopmentalDiffHarvester(
        nas_dir=env["nas_dir"],
        local_artifacts_dir=env["local_dir"],
        telemetry_dir=env["telemetry_dir"],
    )
    result = harvester.harvest()

    assert result["schema"] == "cere.meta_knowledge.developmental_diff/v1"
    pairs_by_id = {p["pair_id"]: p for p in result["matched_checkpoint_pairs"]}
    assert pairs_by_id["inkling-2-mini_vs_uncensored"]["both_present"] is True
    assert pairs_by_id["inkling-small_vs_inkling-2-small"]["both_present"] is True
    assert pairs_by_id["inkling-2-small_vs_mxfp8"]["both_present"] is True
    assert pairs_by_id["qwen38-flash-next_vs_huihui-v2"]["both_present"] is True

    assert result["summary"]["mine_diff_reports_ingested"] == 1
    mdiff = result["mine_diff_analyses"][0]
    assert mdiff["changed_tensors"] == 20
    assert mdiff["moved_subsystems"] == ["attention_and_norms"]
    assert "moe_experts" in mdiff["frozen_subsystems"]
    assert mdiff["cross_layer_recovery"]["shared_global_direction_detected"] is True

    assert result["summary"]["generational_chains_compared"] == 1
    gen = result["generational_profile_comparisons"][0]
    assert gen["chain_id"] == "inkling_gen1_to_gen2"
    step = gen["step_deltas"][0]
    assert step["from_model"] == "inkling-small"
    assert step["to_model"] == "inkling-2-small"
    assert "moe_experts" in step["precision_shifts"]

    recs = result["parameter_allocation_recommendations"]
    assert len(recs) >= 2
    lora_rec = next(r for r in recs if r["scope"] == "post_training_editswap_placement")
    assert lora_rec["editswap_rank_hint"] == 1
    assert any("wo_ud" in t for t in lora_rec["recommended_lora_targets"])


# ---------------------------------------------------------------------------
# Layer #2 Test
# ---------------------------------------------------------------------------


def test_layer2_failure_antipattern_all_8_categories(tmp_path: Path) -> None:
    env = _populate_synthetic_environment(tmp_path)
    miner = FailureAntiPatternMiner(
        intake_dir=env["intake_dir"],
        telemetry_dir=env["telemetry_dir"],
        max_records_per_source=100,
    )
    result = miner.harvest()

    assert result["schema"] == "cere.meta_knowledge.failure_antipattern_catalog/v1"
    expected_cats = {c["category"] for c in FAILURE_CATEGORIES}
    assert len(expected_cats) == 8

    tax_by_cat = {item["category"]: item for item in result["taxonomy"]}
    assert set(tax_by_cat.keys()) == expected_cats
    for cat in expected_cats:
        assert tax_by_cat[cat]["count"] >= 1, f"Category {cat} was not triggered"
        assert len(tax_by_cat[cat]["representative_counterexamples"]) >= 1
        snippet = tax_by_cat[cat]["representative_counterexamples"][0]["counterexample_snippet"]
        assert len(snippet) <= 220

    assert result["summary"]["active_categories"] == 8
    assert len(result["oracle_teacher_directives"]) == 8
    assert len(result["adversarial_frontier_seeds"]) == 8


# ---------------------------------------------------------------------------
# Layer #3 Test
# ---------------------------------------------------------------------------


def test_layer3_metacognitive_calibration_ece_brier_tau_star(tmp_path: Path) -> None:
    # Construct rollout set where conf >= 0.70 passes 100%, conf == 0.40 fails 100%,
    # plus one overconfident failure at 0.90 to verify overconfidence_rate > 0.
    rollouts = (
        [{"confidence": 0.90, "passed": True} for _ in range(9)]
        + [{"confidence": 0.90, "passed": False}]  # 1 overconfident wrong at >= 0.80
        + [{"confidence": 0.75, "passed": True} for _ in range(5)]
        + [{"confidence": 0.35, "passed": False} for _ in range(5)]
    )
    profile = MetacognitiveCalibrationHarvester.analyze_records(rollouts, model_id="test_model")

    assert profile["sample_count"] == 20
    assert len(profile["bins"]) == 10
    assert 0.0 <= profile["ece_10bin"] <= 1.0
    assert 0.0 <= profile["brier_score"] <= 1.0
    # 1 out of 20 records has conf >= 0.80 and failed
    assert profile["overconfidence_rate"] == pytest.approx(0.05, abs=1e-6)
    assert profile["overconfidence_given_high_conf"] == pytest.approx(0.10, abs=1e-6)

    # Answering at tau=0.0 incurs -2.0 penalty on the 5 failures at conf=0.35;
    # escalating below tau in [0.40, 0.75] avoids -2.0 penalty for only -0.15 cost.
    assert 0.40 <= profile["tau_star"] <= 0.75
    assert profile["optimal_expected_utility"] > profile["utility_at_tau_0"]
    assert profile["utility_gain_over_no_abstention"] > 0.4

    # Also test file ingestion via rollouts_path
    rollout_file = _write_jsonl(
        tmp_path / "eval_rollouts.jsonl",
        [{"model_id": "inkling-2-mini", **r} for r in rollouts],
    )
    harvester = MetacognitiveCalibrationHarvester(
        telemetry_dir=tmp_path / "empty_tel",
        intake_dir=tmp_path / "empty_intake",
        rollouts_path=rollout_file,
    )
    out = harvester.harvest()
    assert out["schema"] == "cere.meta_knowledge.metacognitive_calibration/v1"
    assert "inkling-2-mini" in out["recommended_loopgate_thresholds"]


# ---------------------------------------------------------------------------
# Layer #4 Test (Live cere-math intelligence + physics)
# ---------------------------------------------------------------------------


def test_layer4_live_cere_math_adaptive_compute_curve() -> None:
    if not DEFAULT_CERE_MATH_BIN.is_file() or not DEFAULT_MODELS_DIR.is_dir():
        pytest.skip("Live cere-math binary or shipped model descriptors unavailable")

    miner = AdaptiveComputeCurveMiner(
        cere_math_bin=DEFAULT_CERE_MATH_BIN,
        models_dir=DEFAULT_MODELS_DIR,
        hop_depths=(1, 2, 4, 6, 8, 12),
    )
    result = miner.harvest()

    assert result["schema"] == "cere.meta_knowledge.adaptive_compute_policy/v1"
    assert result["summary"]["live_binary_used"] is True
    assert result["summary"]["models_profiled"] == 3
    assert result["summary"]["live_cere_math_calls"] == 21  # 3 physics + 3*6 intelligence

    by_model = {m["model_id"]: m for m in result["model_policies"]}
    assert {"inkling-2-mini", "qwen38-flash-next", "dice-8b"}.issubset(by_model.keys())

    inkling = by_model["inkling-2-mini"]
    dice = by_model["dice-8b"]
    assert len(inkling["hop_curve"]) == 6
    assert inkling["effective_single_token_serial_depth"] > dice["effective_single_token_serial_depth"]
    assert inkling["optimal_speculative_depth_k_star"] >= 1
    assert dice["min_escalation_hops"] is not None
    for mp in result["model_policies"]:
        modes = {r["mode"] for r in mp["allocation_rules"]}
        assert "DirectCodeOnly" in modes
        assert "EscalateToFrontier" in modes


# ---------------------------------------------------------------------------
# Layer #5 Test (Orthogonal weaker donor beats correlated stronger clone!)
# ---------------------------------------------------------------------------


def test_layer5_complementarity_prefers_orthogonal_weaker_donor_over_correlated_clone() -> None:
    # 10 tasks:
    # - base_model:       solves tasks 0..5 (60%)
    # - correlated_clone: solves tasks 0..6 (70% — stronger standalone, strongly correlated, only +1 task)
    # - orthogonal_donor: solves tasks 6..9 (40% — weaker standalone, anti-correlated, +4 tasks -> 100%!)
    vectors = {
        "base_model":       [1, 1, 1, 1, 1, 1, 0, 0, 0, 0],
        "correlated_clone": [1, 1, 1, 1, 1, 1, 1, 0, 0, 0],
        "orthogonal_donor": [0, 0, 0, 0, 0, 0, 1, 1, 1, 1],
    }

    # Case A: Seeded with base_model — greedy selection MUST pick orthogonal_donor (40%) before correlated_clone (70%)!
    seeded = CrossFamilyComplementarityAnalyzer.analyze_matrix(
        vectors, seed_models=["base_model"]
    )
    ranking_seeded = seeded["greedy_orthogonal_donor_ranking"]
    assert [r["model_id"] for r in ranking_seeded] == [
        "base_model",
        "orthogonal_donor",
        "correlated_clone",
    ]
    assert ranking_seeded[1]["marginal_oracle_gain_tasks"] == 4
    assert ranking_seeded[1]["cumulative_oracle_pass_rate"] == pytest.approx(1.0)
    assert ranking_seeded[2]["marginal_oracle_gain_tasks"] == 0

    # Verify pairwise metrics: correlated_clone has high positive rho, orthogonal_donor has -1.0 rho & 0 Jaccard fail overlap
    pw = seeded["pairwise_matrix"]
    assert pw["base_model"]["correlated_clone"]["rho_ij"] > 0.7
    assert pw["base_model"]["orthogonal_donor"]["rho_ij"] == pytest.approx(-1.0)
    assert pw["base_model"]["orthogonal_donor"]["jaccard_failure_overlap"] == pytest.approx(0.0)
    assert pw["base_model"]["orthogonal_donor"]["yules_q"] == pytest.approx(-1.0)

    # Case B: Unseeded — picks strongest single (correlated_clone 70%), then MUST pick orthogonal_donor (40%, +3 tasks)
    # strictly ahead of base_model (60%, correlated clone, +0 tasks)!
    unseeded = CrossFamilyComplementarityAnalyzer.analyze_matrix(vectors)
    ranking_unseeded = unseeded["greedy_orthogonal_donor_ranking"]
    assert [r["model_id"] for r in ranking_unseeded] == [
        "correlated_clone",
        "orthogonal_donor",
        "base_model",
    ]
    assert ranking_unseeded[1]["marginal_oracle_gain_tasks"] == 3
    assert ranking_unseeded[1]["cumulative_oracle_pass_rate"] == pytest.approx(1.0)


# ---------------------------------------------------------------------------
# Layer #6 Test
# ---------------------------------------------------------------------------


def test_layer6_tokenizer_benchmark_synthetic_and_control_tokens(tmp_path: Path) -> None:
    env = _populate_synthetic_environment(tmp_path)
    # Add a second minimal checkpoint without control tokens
    min_dir = env["nas_dir"] / "minimal-coder"
    min_dir.mkdir()
    _write_json(
        min_dir / "tokenizer.json",
        _make_synthetic_tokenizer_json(vocab_tokens=["def", "return"], added_tokens=[]),
    )
    _write_json(min_dir / "tokenizer_config.json", {"vocab_size": 3, "model_max_length": 8192})

    bench = TokenizerFramingBenchmarker(
        nas_dir=env["nas_dir"],
        local_artifacts_dir=env["local_dir"],
    )
    result = bench.harvest()

    assert result["schema"] == "cere.meta_knowledge.fleet_tokenizer_benchmark/v1"
    assert result["summary"]["checkpoints_benchmarked"] == 2
    by_name = {c["checkpoint_name"]: c for c in result["checkpoints"]}

    ink = by_name["thinkingmachines--Inkling-2-Small"]
    assert ink["vocab_size"] > 20
    assert ink["added_tokens_count"] == 6
    assert ink["chat_template_bytes"] > 20
    assert ink["control_tokens"]["has_think_tags"] is True
    assert ink["control_tokens"]["has_tool_call_delimiters"] is True
    assert ink["control_tokens"]["has_fim_tokens"] is True
    assert set(ink["corpus_metrics"]["by_language"].keys()) == {
        "rust",
        "c_cuda",
        "python",
        "smt_lib2",
        "json",
    }
    assert ink["corpus_metrics"]["overall_tokens_per_loc"] > 0
    assert ink["corpus_metrics"]["overall_chars_per_token"] > 0

    minimal = by_name["minimal-coder"]
    assert minimal["control_tokens"]["has_think_tags"] is False
    assert minimal["control_tokens"]["has_tool_call_delimiters"] is False
    assert minimal["control_tokens"]["has_fim_tokens"] is False
    assert minimal["chat_template_bytes"] == 0

    # Pure-Python fallback smoke check
    fallback_count = TokenizerFramingBenchmarker._python_vocab_encode_count(
        "pub fn main() { let x = 1; }", {"pub": 1, "fn": 2, "let": 3}
    )
    assert fallback_count > 0


# ---------------------------------------------------------------------------
# Layer #7 Test
# ---------------------------------------------------------------------------


def test_layer7_quantization_sensitivity_and_precision_rules(tmp_path: Path) -> None:
    env = _populate_synthetic_environment(tmp_path)
    mapper = QuantizationSensitivityMapper(nas_dir=env["nas_dir"])
    result = mapper.harvest()

    assert result["schema"] == "cere.meta_knowledge.quantization_sensitivity_map/v1"
    assert result["summary"]["static_profiles_ingested"] == 1
    assert result["summary"]["audit_files_ingested"] == 1
    assert result["summary"]["unique_models_observed"] == 2
    assert result["summary"]["zones_mapped"] == len(QUANT_ZONES)

    rules_by_zone = {r["zone"]: r for r in result["precision_placement_rules"]}
    assert set(rules_by_zone.keys()) == set(QUANT_ZONES)
    assert rules_by_zone["routers"]["recommended_precision"] == "BF16"
    assert rules_by_zone["attention_sinks"]["recommended_precision"] == "BF16"
    assert rules_by_zone["mid_loop"]["recommended_precision"] == "NVFP4"
    assert rules_by_zone["mid_loop"]["fallback_precision"] == "MXFP8"
    assert rules_by_zone["vision"]["recommended_precision"] == "BF16"

    router_stats = result["zone_sensitivity"]["routers"]
    assert router_stats["moe_router_mean_abs_cosine"] == pytest.approx(0.28, abs=1e-4)
    assert router_stats["moe_router_redundant_pairs_total"] == 2


# ---------------------------------------------------------------------------
# End-to-End CLI Test (All 7 Artifacts + Manifest SHA-256 + ET-Only Report)
# ---------------------------------------------------------------------------


def test_end_to_end_cli_artifacts_manifest_and_et_only_report(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    env = _populate_synthetic_environment(tmp_path)
    out_dir = tmp_path / "harvest_out"

    rc = main(
        [
            "--out-dir",
            str(out_dir),
            "--nas-dir",
            str(env["nas_dir"]),
            "--intake-dir",
            str(env["intake_dir"]),
            "--telemetry-dir",
            str(env["telemetry_dir"]),
            "--local-artifacts-dir",
            str(env["local_dir"]),
            "--models-dir",
            str(DEFAULT_MODELS_DIR),
            "--cere-math-bin",
            str(DEFAULT_CERE_MATH_BIN),
            "--json",
        ]
    )
    assert rc == 0

    stdout_manifest = json.loads(capsys.readouterr().out)
    manifest_path = out_dir / MANIFEST_FILENAME
    assert manifest_path.is_file()
    disk_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert stdout_manifest == disk_manifest
    assert disk_manifest["layer_count"] == 7

    # Verify all 7 layer JSON files and SHA-256 digests
    for layer_key, filename in LAYER_FILENAMES.items():
        fpath = out_dir / filename
        assert fpath.is_file(), f"Missing artifact {filename}"
        payload = json.loads(fpath.read_text(encoding="utf-8"))
        assert "schema" in payload
        assert disk_manifest["layers"][layer_key]["sha256"] == sha256_file(fpath)

    # Verify ET-only report (STRICTLY zero occurrences of 'UTC')
    report_path = out_dir / REPORT_FILENAME
    assert report_path.is_file()
    report_text = report_path.read_text(encoding="utf-8")
    assert "UTC" not in report_text
    assert "utc" not in report_text.lower()
    assert "America/New_York" in report_text
    assert any(tz in report_text for tz in ("EST", "EDT", "(ET)"))
    assert disk_manifest["report"]["sha256"] == sha256_file(report_path)
