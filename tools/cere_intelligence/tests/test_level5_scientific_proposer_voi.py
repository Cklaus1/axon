"""Isolated tmp_path unit & end-to-end tests for Level-5 RSI Upgrades #1, #2, and #3.

Strictly isolated to ``tmp_path`` — never writes to ``/mnt/nas/Models`` or touches
any production service or telemetry baseline.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from tools.cere_intelligence.level5_scientific_proposer_voi import (
    DEFAULT_RESEARCH_ACTIONS,
    TEMPLATE_NAMES,
    VERDICT_CONFIRMED,
    VERDICT_FALSIFIED,
    VERDICT_INCONCLUSIVE,
    FormalSelfPlayProposer,
    ScientificHypothesis,
    ScientificMethodController,
    VoiResearchPortfolioOptimizer,
    atomic_write_json,
    main,
    sha256_file,
)


def _sample_hypothesis(
    *,
    hypothesis_id: str = "HYP-TEST-001",
    domain: str = "formal_selfplay_proposer",
    h1_claim: str = "Goldilocks self-play improves Split-B pass@4",
    h0_null: str = "Goldilocks self-play produces <= 0 improvement",
    metric_name: str = "split_b_pass_at_4",
    min_effect_size: float = 0.40,
    min_samples: int = 8,
    max_gpu_seconds: float = 300.0,
) -> ScientificHypothesis:
    return ScientificHypothesis(
        hypothesis_id=hypothesis_id,
        domain=domain,
        h1_claim=h1_claim,
        h0_null=h0_null,
        metric_name=metric_name,
        min_effect_size=min_effect_size,
        alpha_significance=0.05,
        min_samples=min_samples,
        max_gpu_seconds=max_gpu_seconds,
    )


# ---------------------------------------------------------------------------
# Upgrade #1: Autonomous Hypothesis -> Experiment -> Falsification Controller
# ---------------------------------------------------------------------------


def test_scientific_method_confirmed_hypothesis(tmp_path: Path) -> None:
    controller = ScientificMethodController(
        nas_dir=tmp_path / "nas",
        rsi_dir=tmp_path / "rsi",
        ledger_path=tmp_path / "hypothesis_falsification_ledger.json",
    )
    hyp = _sample_hypothesis()
    control = [0.50, 0.52, 0.48, 0.55, 0.51, 0.49, 0.53, 0.50, 0.54, 0.52]
    treatment = [0.68, 0.71, 0.65, 0.73, 0.69, 0.67, 0.72, 0.66, 0.74, 0.70]

    res = controller.evaluate_experiment(hyp, control, treatment)
    assert res.verdict == VERDICT_CONFIRMED
    assert res.p_value_permutation <= 0.05
    assert res.cohens_d >= hyp.min_effect_size
    assert res.mean_delta > 0.0
    assert res.promoted is True
    assert res.recorded_as_negative_result is False
    assert not controller.is_already_falsified(hyp)


def test_scientific_method_falsified_negative_and_tiny_ci(tmp_path: Path) -> None:
    controller = ScientificMethodController(
        nas_dir=tmp_path / "nas",
        rsi_dir=tmp_path / "rsi",
        ledger_path=tmp_path / "hypothesis_falsification_ledger.json",
    )

    # Case 1: negative mean delta -> FALSIFIED & archived as Negative Result
    hyp_neg = _sample_hypothesis(
        hypothesis_id="HYP-NEG-001",
        h1_claim="Uniform 2-bit KV quant improves AST recall",
    )
    control = [0.80, 0.79, 0.82, 0.78, 0.81, 0.80, 0.79, 0.83, 0.81, 0.80]
    treatment = [0.74, 0.75, 0.76, 0.73, 0.74, 0.75, 0.72, 0.77, 0.75, 0.74]
    res_neg = controller.evaluate_experiment(hyp_neg, control, treatment)
    assert res_neg.verdict == VERDICT_FALSIFIED
    assert res_neg.mean_delta < 0.0
    assert res_neg.promoted is False
    assert res_neg.recorded_as_negative_result is True
    assert controller.is_already_falsified(hyp_neg.hypothesis_signature_sha256)

    # Case 2: tiny positive mean delta whose upper 95% CI on d < min_effect_size -> FALSIFIED
    hyp_tiny = _sample_hypothesis(
        hypothesis_id="HYP-TINY-002",
        h1_claim="Micro-jitter bias improves accuracy by huge margin",
        min_effect_size=0.90,
        min_samples=16,
    )
    ctrl_tiny = [0.50] * 24
    # Alternating +0.011 / -0.009 gives tiny mean +0.001, std ~0.0102 -> d ~ 0.098, CI_high ~ 0.52 < 0.90
    treat_tiny = [0.511 if i % 2 == 0 else 0.491 for i in range(24)]
    res_tiny = controller.evaluate_experiment(hyp_tiny, ctrl_tiny, treat_tiny)
    assert res_tiny.verdict == VERDICT_FALSIFIED
    assert res_tiny.mean_delta > 0.0
    assert res_tiny.ci_95_high_d < hyp_tiny.min_effect_size
    assert res_tiny.promoted is False
    assert res_tiny.recorded_as_negative_result is True
    assert controller.is_already_falsified(hyp_tiny)


def test_scientific_method_inconclusive_underpowered_never_promotes(tmp_path: Path) -> None:
    controller = ScientificMethodController(
        nas_dir=tmp_path / "nas",
        rsi_dir=tmp_path / "rsi",
        ledger_path=tmp_path / "hypothesis_falsification_ledger.json",
    )

    # Case 1: Too few samples (n < min_samples)
    hyp_small = _sample_hypothesis(hypothesis_id="HYP-SMALL-001", min_samples=10)
    res_small = controller.evaluate_experiment(
        hyp_small,
        [0.50, 0.51, 0.49, 0.52],
        [0.56, 0.57, 0.55, 0.58],
    )
    assert res_small.verdict == VERDICT_INCONCLUSIVE
    assert res_small.promoted is False
    assert res_small.additional_samples_requested >= 6
    assert not controller.is_already_falsified(hyp_small)

    # Case 2: n >= min_samples, positive mean, noisy p > 0.05, upper CI >= min_effect_size
    hyp_noisy = _sample_hypothesis(
        hypothesis_id="HYP-NOISY-002",
        h1_claim="Experimental steering vector improves noisy benchmark",
        min_effect_size=0.35,
        min_samples=8,
    )
    ctrl_noisy = [0.60, 0.62, 0.58, 0.61, 0.59, 0.63, 0.60, 0.59]
    treat_noisy = [0.66, 0.58, 0.64, 0.59, 0.65, 0.64, 0.56, 0.66]
    res_noisy = controller.evaluate_experiment(hyp_noisy, ctrl_noisy, treat_noisy)
    assert res_noisy.verdict == VERDICT_INCONCLUSIVE
    assert res_noisy.mean_delta > 0.0
    assert res_noisy.p_value_permutation > 0.05
    assert res_noisy.promoted is False
    assert res_noisy.additional_samples_requested > 0
    assert not controller.is_already_falsified(hyp_noisy)


def test_persistent_falsification_ledger_blocks_rerun_across_cycles(tmp_path: Path) -> None:
    ledger_path = tmp_path / "hypothesis_falsification_ledger.json"

    # Cycle 1: falsify hypothesis and persist to disk
    c1 = ScientificMethodController(
        nas_dir=tmp_path / "nas",
        rsi_dir=tmp_path / "rsi",
        ledger_path=ledger_path,
    )
    hyp1 = _sample_hypothesis(
        hypothesis_id="HYP-DEAD-END-001",
        domain="quantization_sensitivity",
        h1_claim="Random weight pruning improves CITB",
        h0_null="Random weight pruning yields <= 0 CITB gain",
        max_gpu_seconds=450.0,
    )
    res1 = c1.evaluate_experiment(
        hyp1,
        [0.70, 0.72, 0.71, 0.69, 0.73, 0.70, 0.71, 0.72],
        [0.65, 0.64, 0.66, 0.62, 0.67, 0.63, 0.65, 0.64],
    )
    assert res1.verdict == VERDICT_FALSIFIED
    assert ledger_path.is_file()

    # Cycle 2: fresh controller instance reloads ledger and blocks semantically identical hypothesis
    c2 = ScientificMethodController(
        nas_dir=tmp_path / "nas",
        rsi_dir=tmp_path / "rsi",
        ledger_path=ledger_path,
    )
    # Different hypothesis_id and extra whitespace/casing -> SAME canonical SHA-256 signature!
    hyp_dup = _sample_hypothesis(
        hypothesis_id="HYP-DEAD-END-RETRY-999",
        domain="  Quantization_Sensitivity ",
        h1_claim="  random   weight pruning improves CITB ",
        h0_null="random weight pruning yields <= 0 citb gain",
        max_gpu_seconds=450.0,
    )
    assert hyp_dup.hypothesis_signature_sha256 == hyp1.hypothesis_signature_sha256
    assert c2.is_already_falsified(hyp_dup.hypothesis_signature_sha256) is True
    assert c2.is_already_falsified(hyp_dup) is True

    outcome = c2.submit_or_skip(hyp_dup, [0.7] * 8, [0.9] * 8)
    assert outcome["blocked"] is True
    assert outcome["gpu_seconds_saved"] == 450.0
    assert c2.gpu_seconds_saved_by_dedup == 450.0


def test_scientific_method_formulates_hypotheses_from_optional_telemetry(tmp_path: Path) -> None:
    nas_dir = tmp_path / "nas"
    rsi_dir = tmp_path / "rsi"

    # Empty directories gracefully fall back to baseline hypotheses
    c_empty = ScientificMethodController(nas_dir=nas_dir, rsi_dir=rsi_dir)
    fallback_hyps = c_empty.formulate_hypotheses_from_telemetry()
    assert len(fallback_hyps) >= 3

    # Populated mock NAS + RSI telemetry produces grounded hypotheses
    atomic_write_json(
        nas_dir / "meta_knowledge" / "failure_antipattern_catalog.json",
        {"summary": {"top_priority_category": "missing_edge_case_guard", "total_category_hits": 42}},
    )
    atomic_write_json(
        nas_dir / "meta_knowledge" / "metacognitive_calibration_profiles.json",
        {"summary": {"mean_ece_10bin": 0.145}},
    )
    atomic_write_json(
        nas_dir / "third_wave" / "long_context_ast_decay.json",
        {"recall_horizon_threshold": 0.85},
    )
    atomic_write_json(
        nas_dir / "fourth_wave" / "hardware_kernel_codesign.json",
        {"summary": {"top_motif_hardware_pair": {"entry_id": "mxfp4_moe_blocks@blackwell_sm120"}}},
    )
    atomic_write_json(
        rsi_dir / "rsi_v3_state.json",
        {
            "portfolio": {
                "winners": {
                    "performance_hardware_codegen": {"citb_gap_recovered": 0.46},
                    "databases_distributed_systems": {"citb_gap_recovered": 0.94},
                }
            }
        },
    )

    c_live = ScientificMethodController(nas_dir=nas_dir, rsi_dir=rsi_dir)
    live_hyps = c_live.formulate_hypotheses_from_telemetry()
    assert len(live_hyps) == 5
    domains = {h.domain for h in live_hyps}
    assert "failure_active_mining" in domains
    assert "performance_hardware_codegen" in domains
    assert "hardware_kernel_codesign" in domains
    assert len(c_live.telemetry_sources_ingested) == 5


# ---------------------------------------------------------------------------
# Upgrade #2: Asymmetric Formal Self-Play Proposer
# ---------------------------------------------------------------------------


def test_formal_selfplay_real_oracle_reference_passes_mutant_fails() -> None:
    proposer = FormalSelfPlayProposer(seed=101)
    result = proposer.propose_and_verify(
        n_proposals=len(TEMPLATE_NAMES),
        student_eval_fn=lambda _spec: 0.50,
    )
    all_tasks = result["all_tasks"]
    assert len(all_tasks) == len(TEMPLATE_NAMES)

    seen_templates = set()
    for task in all_tasks:
        seen_templates.add(task["template_name"])
        assert task["oracle_verified"] is True, f"Oracle failed on {task['template_name']}"
        assert task["reference_passed"] is True
        assert task["mutant_failed"] is True
        assert task["reference_exit_code"] == 0
        assert task["mutant_exit_code"] != 0
        assert task["oracle_runtime_ms"] > 0.0
        assert task["goldilocks_accepted"] is True

    assert seen_templates == set(TEMPLATE_NAMES)
    assert result["summary"]["counts"]["oracle_verified"] == len(TEMPLATE_NAMES)
    assert result["summary"]["counts"]["canary_overlap"] == 0


def test_formal_selfplay_goldilocks_frontier_strict_boundaries() -> None:
    proposer = FormalSelfPlayProposer(seed=202, prefer_rustc=False)
    pass_rates = [0.0, 0.19, 0.20, 0.50, 0.80, 0.81, 1.0]

    def eval_fn(spec: dict[str, Any]) -> float:
        return pass_rates[int(spec["index"])]

    result = proposer.propose_and_verify(
        n_proposals=len(pass_rates),
        student_eval_fn=eval_fn,
    )
    accepted = result["accepted_tasks"]
    accepted_rates = [t["student_pass_at_4"] for t in accepted]
    assert accepted_rates == [0.20, 0.50, 0.80]
    for task in accepted:
        assert 0.20 <= task["student_pass_at_4"] <= 0.80

    counts = result["summary"]["counts"]
    assert counts["goldilocks_accepted"] == 3
    assert counts["too_hard_rejected"] == 2  # 0.0 and 0.19
    assert counts["too_easy_rejected"] == 2  # 0.81 and 1.0


def test_formal_selfplay_rejects_split_c_canary_overlap() -> None:
    # First run discovers exact prompt and task SHA-256 of tasks 0 and 1
    probe = FormalSelfPlayProposer(seed=303, prefer_rustc=False)
    baseline = probe.propose_and_verify(
        n_proposals=5,
        student_eval_fn=lambda _spec: 0.50,
    )
    assert len(baseline["accepted_tasks"]) == 5
    canary_task_sha = baseline["accepted_tasks"][0]["task_sha256"]
    canary_prompt_text = baseline["accepted_tasks"][1]["prompt"]

    # Second run injects those into Split-C sealed canaries -> must reject both!
    guarded = FormalSelfPlayProposer(
        seed=303,
        prefer_rustc=False,
        sealed_canary_hashes={canary_task_sha},
        sealed_canary_texts=[canary_prompt_text],
    )
    filtered = guarded.propose_and_verify(
        n_proposals=5,
        student_eval_fn=lambda _spec: 0.50,
    )
    counts = filtered["summary"]["counts"]
    assert counts["canary_rejected"] == 2
    assert counts["canary_overlap"] == 0
    assert counts["goldilocks_accepted"] == 3

    rejected_reasons = [r["rejection_reason"] for r in filtered["summary"]["rejected_tasks"]]
    assert rejected_reasons.count("split_c_canary_overlap") == 2


# ---------------------------------------------------------------------------
# Upgrade #3: Information-Theoretic VoI (ΔCITB / GPU-sec) Portfolio Optimizer
# ---------------------------------------------------------------------------


def test_voi_optimizer_budget_constraint_and_density_ranking() -> None:
    opt = VoiResearchPortfolioOptimizer(seed=42, exploration_weight=0.25)

    # High-efficiency mover: +0.085 ΔCITB in only 100 GPU-sec (~8.5e-4 ΔCITB/s)
    for _ in range(6):
        opt.update_observation("formal_selfplay_proposer", delta_citb=0.085, gpu_seconds=100.0)

    # Low-efficiency mover: +0.010 ΔCITB in 500 GPU-sec (~2.0e-5 ΔCITB/s)
    for _ in range(6):
        opt.update_observation("microlab_arch_init_ablation", delta_citb=0.010, gpu_seconds=500.0)

    plan = opt.optimize_portfolio(budget_gpu_sec=600.0)
    assert plan["budget"]["allocated_gpu_sec"] <= 600.0 + 1e-6
    assert plan["budget"]["allocated_gpu_sec"] > 0.0

    by_action = {row["action"]: row for row in plan["allocations"]}
    assert set(by_action.keys()) == set(DEFAULT_RESEARCH_ACTIONS)
    assert by_action["formal_selfplay_proposer"]["rank"] < by_action["microlab_arch_init_ablation"]["rank"]
    assert (
        by_action["formal_selfplay_proposer"]["voi_per_gpu_sec"]
        > by_action["microlab_arch_init_ablation"]["voi_per_gpu_sec"]
    )
    assert by_action["formal_selfplay_proposer"]["allocated_gpu_sec"] > 0.0


def test_voi_optimizer_marks_persistently_zero_negative_actions_starved() -> None:
    opt = VoiResearchPortfolioOptimizer(seed=77)

    # Persistently negative & zero-yield actions
    for val in (-0.02, -0.015, -0.01, -0.025):
        opt.update_observation("kimi_l5_l6_stitching", delta_citb=val, gpu_seconds=320.0)
    for val in (0.0, 0.0, -0.005, 0.0):
        opt.update_observation("canonical_actcache_sae", delta_citb=val, gpu_seconds=250.0)

    # Strong positive-yield actions
    for val in (0.07, 0.08, 0.065):
        opt.update_observation("inkling_woud_lora_train", delta_citb=val, gpu_seconds=260.0)
    for val in (0.05, 0.055, 0.06):
        opt.update_observation("editswap_loo_pruning", delta_citb=val, gpu_seconds=180.0)

    plan = opt.optimize_portfolio(budget_gpu_sec=1200.0)
    by_action = {row["action"]: row for row in plan["allocations"]}

    for dead_action in ("kimi_l5_l6_stitching", "canonical_actcache_sae"):
        assert by_action[dead_action]["status"] == "STARVED"
        assert by_action[dead_action]["allocated_gpu_sec"] == 0.0
        assert dead_action in plan["summary"]["starved_actions"]

    assert by_action["inkling_woud_lora_train"]["status"] == "ALLOCATED"
    assert by_action["inkling_woud_lora_train"]["allocated_gpu_sec"] > 0.0
    assert by_action["editswap_loo_pruning"]["status"] == "ALLOCATED"
    assert by_action["editswap_loo_pruning"]["allocated_gpu_sec"] > 0.0
    assert plan["budget"]["allocated_gpu_sec"] <= 1200.0


def test_voi_optimizer_persists_posteriors_across_cycles(tmp_path: Path) -> None:
    state_path = tmp_path / "voi_portfolio_allocation.json"
    opt1 = VoiResearchPortfolioOptimizer(seed=11)
    opt1.update_observation("failure_active_mining", delta_citb=0.06, gpu_seconds=150.0)
    opt1.update_observation("failure_active_mining", delta_citb=0.08, gpu_seconds=170.0)
    plan1 = opt1.optimize_portfolio(budget_gpu_sec=1800.0)
    atomic_write_json(state_path, plan1)

    opt2 = VoiResearchPortfolioOptimizer(seed=11, state_path=state_path)
    b1 = opt1.beliefs["failure_active_mining"]
    b2 = opt2.beliefs["failure_active_mining"]
    assert b2.n_observations == b1.n_observations == 2
    assert pytest.approx(b2.mu, abs=1e-5) == b1.mu
    assert pytest.approx(b2.mean_gpu_seconds, abs=0.05) == b1.mean_gpu_seconds


def test_voi_optimizer_concentrates_compute_and_never_overshoots_rounding() -> None:
    opt = VoiResearchPortfolioOptimizer(seed=99, exploration_weight=0.1)
    # Create repeating decimal GPU-second means (e.g., 123.3333...) across actions
    for act in DEFAULT_RESEARCH_ACTIONS:
        opt.update_observation(act, delta_citb=0.04, gpu_seconds=123.333333)
        opt.update_observation(act, delta_citb=0.04, gpu_seconds=123.333333)
    # Boost top mover clearly above the rest
    for _ in range(5):
        opt.update_observation("formal_selfplay_proposer", delta_citb=0.11, gpu_seconds=95.0)

    plan = opt.optimize_portfolio(budget_gpu_sec=900.0)
    assert plan["budget"]["allocated_gpu_sec"] <= 900.0
    assert sum(r["allocated_gpu_sec"] for r in plan["allocations"]) <= 900.0 + 1e-9

    top = plan["allocations"][0]
    bottom = plan["allocations"][-1]
    assert top["action"] == "formal_selfplay_proposer"
    assert top["allocated_gpu_sec"] > bottom["allocated_gpu_sec"]
    assert bottom["status"] == "DEFERRED_BUDGET"
    assert bottom["allocated_gpu_sec"] == 0.0


# ---------------------------------------------------------------------------
# End-to-End CLI, Artifacts, Eastern-Time-Only Report & SHA-256 Manifest
# ---------------------------------------------------------------------------


def test_end_to_end_cli_emits_all_artifacts_et_only_and_sha256_manifest(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    out_dir = tmp_path / "l5_out"
    nas_dir = tmp_path / "mock_nas"
    rsi_dir = tmp_path / "mock_rsi"

    atomic_write_json(
        nas_dir / "meta_knowledge" / "failure_antipattern_catalog.json",
        {"summary": {"top_priority_category": "missing_edge_case_guard", "total_category_hits": 25}},
    )
    atomic_write_json(
        rsi_dir / "rsi_v3_state.json",
        {
            "portfolio": {
                "winners": {
                    "type_borrow_memory_safety": {"citb_gap_recovered": 0.58},
                }
            },
            "scheduler": {
                "gpu0": {
                    "arms": {
                        "inkling_woud_lora_train": {"pulls": 2, "last_incremental_reward": 0.85},
                        "inkling_per_visit_editswap": {"pulls": 2, "last_incremental_reward": 0.75},
                    }
                },
                "cpu": {
                    "arms": {
                        "formal_oracle_mining": {"pulls": 2, "last_incremental_reward": 0.65},
                    }
                },
            },
        },
    )

    rc = main(
        [
            "--out-dir",
            str(out_dir),
            "--nas-dir",
            str(nas_dir),
            "--rsi-dir",
            str(rsi_dir),
            "--budget-gpu-sec",
            "1200",
            "--n-proposals",
            "10",
            "--seed",
            "42",
            "--json",
        ]
    )
    assert rc == 0
    stdout_payload = json.loads(capsys.readouterr().out)
    assert stdout_payload["status"] == "completed"

    expected_files = [
        "hypothesis_falsification_ledger.json",
        "formal_selfplay_goldilocks.jsonl",
        "formal_selfplay_summary.json",
        "voi_portfolio_allocation.json",
        "LEVEL5_SCIENTIFIC_PROPOSER_VOI_REPORT.md",
        "level5_scientific_proposer_voi_manifest.json",
    ]
    for fname in expected_files:
        assert (out_dir / fname).is_file(), f"Missing expected artifact: {fname}"

    # Verify SHA-256 manifest matches every emitted artifact byte-for-byte
    manifest = json.loads((out_dir / "level5_scientific_proposer_voi_manifest.json").read_text())
    assert len(manifest["artifacts"]) == 5
    for fname, meta in manifest["artifacts"].items():
        fpath = out_dir / fname
        assert fpath.is_file()
        assert meta["sha256"] == sha256_file(fpath)
        assert meta["size_bytes"] == fpath.stat().st_size

    # Verify Goldilocks JSONL tasks
    jsonl_lines = [
        json.loads(line)
        for line in (out_dir / "formal_selfplay_goldilocks.jsonl").read_text().splitlines()
        if line.strip()
    ]
    assert len(jsonl_lines) > 0
    for row in jsonl_lines:
        assert row["split"] == "split_a_selfplay"
        assert row["oracle_verified"] is True
        assert row["canary_disjoint"] is True
        assert 0.20 <= row["student_pass_at_4"] <= 0.80

    # Verify Eastern-Time-only Markdown report with ZERO UTC strings
    report_text = (out_dir / "LEVEL5_SCIENTIFIC_PROPOSER_VOI_REPORT.md").read_text(encoding="utf-8")
    assert "(ET)" in report_text
    assert "UTC" not in report_text
    assert "utc" not in report_text.lower()

    # Verify VoI budget constraint respected
    voi_data = json.loads((out_dir / "voi_portfolio_allocation.json").read_text())
    assert voi_data["budget"]["budget_gpu_sec"] == 1200.0
    assert voi_data["budget"]["allocated_gpu_sec"] <= 1200.0
