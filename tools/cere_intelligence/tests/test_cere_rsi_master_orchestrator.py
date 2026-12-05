"""Isolated unit and end-to-end tests for CERE Master RSI Orchestrator.

Strictly tmp_path-isolated: never reads/writes `/mnt/nas/Models`, never touches
prod GPU 1, and never mutates live telemetry baselines.
"""

from __future__ import annotations

import configparser
import hashlib
import json
import os
import stat
from pathlib import Path
from typing import Any

import pytest

from tools.cere_intelligence.cere_rsi_master_orchestrator import (
    CereRsiMasterOrchestrator,
    DiminishingReturnsMonitor,
    EXECUTIVE_STATE_FILENAME,
    HISTORY_FILENAME,
    MANIFEST_FILENAME,
    MOMENTUM_DIMINISHING,
    MOMENTUM_HIGH,
    MOMENTUM_MODERATE,
    NINE_PILLARS,
    REPORT_FILENAME,
    STATUS_CANARY_EXHAUSTED,
    STATUS_PARETO_BLOCKED,
    evaluate_and_promote_verified_assets,
    main,
    sha256_file,
)


def _write_json(path: Path, payload: Any) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return path


def _make_asset(
    *,
    asset_id: str,
    name: str,
    pillar: str = "CERE-NEUR",
    level: str = "L5",
    status: str = "validated",
    author_key_id: str = "cere-nas-registry-ingestor",
    reviewer_key_id: str | None = None,
    causal_evidence: str = "passed",
    held_out_accuracy: str = "passed",
    regression_testing: str = "passed",
    compute_cost: str = "passed",
    safety_evaluation: str = "passed",
    evidence_digests: list[str] | None = None,
    pareto_radar: dict[str, Any] | None = None,
) -> dict[str, Any]:
    rec: dict[str, Any] = {
        "id": asset_id,
        "name": name,
        "pillar": pillar,
        "transfer_level": level,
        "extraction_level": level,
        "status": status,
        "author_key_id": author_key_id,
        "reviewer_key_id": reviewer_key_id,
        "validation": {
            "causal_evidence": causal_evidence,
            "held_out_accuracy": held_out_accuracy,
            "regression_testing": regression_testing,
            "compute_cost": compute_cost,
            "safety_evaluation": safety_evaluation,
            "evidence_digests": (
                ["sha256:abc123def456"] if evidence_digests is None else evidence_digests
            ),
        },
        "metrics": {},
    }
    if pareto_radar is not None:
        rec["pareto_radar"] = pareto_radar
    return rec


def _populate_synthetic_workspace(root: Path) -> tuple[Path, Path, Path]:
    """Create complete synthetic NAS, RSI v3, and Registry directories in tmp_path."""
    nas_dir = root / "nas_hf_research"
    rsi_dir = root / "cere-math-rsi-v3"
    reg_dir = nas_dir / "registry"

    # 1. meta_knowledge
    _write_json(
        nas_dir / "meta_knowledge" / "meta_knowledge_manifest.json",
        {"schema": "cere.meta_knowledge.manifest/v1", "status": "completed"},
    )
    _write_json(
        nas_dir / "meta_knowledge" / "failure_antipattern_catalog.json",
        {
            "clusters": [
                {"category": "missing_edge_case_guard", "count": 14, "severity": 0.82},
                {"category": "borrow_checker_lifetime_mismatch", "count": 9, "severity": 0.74},
            ]
        },
    )

    # 2. third_wave
    _write_json(
        nas_dir / "third_wave" / "third_wave_manifest.json",
        {"schema": "cere.third_wave.manifest/v1", "status": "completed"},
    )

    # 3. fourth_wave
    _write_json(
        nas_dir / "fourth_wave" / "fourth_wave_manifest.json",
        {"schema": "cere.fourth_wave.manifest/v1", "status": "completed"},
    )

    # 4. l5_l6_kimi_to_inkling
    _write_json(
        nas_dir / "l5_l6_kimi_to_inkling" / "l5_l6_kimi_to_inkling_report.json",
        {"mean_cka": 0.872, "refusal_guard_passed": True},
    )
    _write_json(
        nas_dir / "l5_l6_kimi_to_inkling" / "l6_certified_graft_plan.json",
        {"certified_layers": [8, 12, 16]},
    )

    # 5. canonical_actcache_sae
    _write_json(
        nas_dir / "canonical_actcache_sae" / "cross_arch_functional_stitching.json",
        {"mean_cka": 0.841, "pairs": [{"src": "kimi", "dst": "inkling"}]},
    )
    _write_json(
        nas_dir / "canonical_actcache_sae" / "sae_transfer_init_and_crosscoder.json",
        {"convergence_speedup": 2.35},
    )

    # 6. composition_microlab
    _write_json(
        nas_dir / "composition_microlab" / "editswap_composition_loo_audit.json",
        {"pruned_adapters": ["noisy_lora_v0"]},
    )
    _write_json(
        nas_dir / "composition_microlab" / "microlab_arch_init_ablation.json",
        {"runs": [{"name": "micro_kda_v1", "final_val_loss": 1.482}]},
    )

    # 7. microlab_50m_gpu0
    _write_json(
        nas_dir / "microlab_50m_gpu0" / "microlab_50m_summary.json",
        {"best_candidate": "inkling_50m_mup_loop2", "best_val_loss": 1.194},
    )

    # 8. level5_eap_thresholdout
    _write_json(
        nas_dir / "level5_eap_thresholdout" / "l7_eap_circuit_discovery.json",
        {
            "passed": True,
            "circuit_faithfulness_contract": {
                "faithfulness_recovered": 0.942,
                "edge_sparsity": 0.038,
            },
        },
    )
    _write_json(
        nas_dir / "level5_eap_thresholdout" / "thresholdout_state.json",
        {
            "status": "ACTIVE",
            "budget_total": 20,
            "queries_used": 4,
            "budget_remaining": 16,
        },
    )
    _write_json(
        nas_dir / "level5_eap_thresholdout" / "thresholdout_and_pareto_radar.json",
        {
            "thresholdout_state": {
                "status": "ACTIVE",
                "budget_total": 20,
                "queries_used": 4,
                "budget_remaining": 16,
            },
            "pareto_evaluations": {
                "CERE-NEUR-0001": {"approved": True, "status": "PARETO_APPROVED"},
            },
        },
    )

    # 9. level5_scientific_voi
    _write_json(
        nas_dir / "level5_scientific_voi" / "hypothesis_falsification_ledger.json",
        {"hypotheses": [{"id": "H-01", "verdict": "CONFIRMED"}]},
    )
    _write_json(
        nas_dir / "level5_scientific_voi" / "formal_selfplay_summary.json",
        {"accepted_count": 12},
    )
    _write_json(
        nas_dir / "level5_scientific_voi" / "voi_portfolio_allocation.json",
        {
            "schema": "cere.level5.voi_portfolio_allocation/v1",
            "budget_gpu_sec": 1800.0,
            "allocations": [
                {
                    "action": "l6_graft_verification",
                    "status": "ALLOCATED",
                    "starved": False,
                    "voi_per_gpu_sec": 0.00042,
                    "expected_voi_per_gpu_sec": 0.00040,
                    "mean_delta_citb": 0.055,
                    "allocated_gpu_sec": 900.0,
                    "budget_share_pct": 50.0,
                }
            ],
        },
    )

    # Active mining pre-computed queue & audit
    _write_json(
        nas_dir / "causal_active_mining" / "active_mining_dispatch_queue.json",
        {
            "failure_clusters": [
                {"category": "missing_edge_case_guard", "count": 14, "severity": 0.82},
                {"category": "overflow_unchecked", "count": 6, "severity": 0.71},
            ],
            "dispatch_queue": [
                {
                    "job_id": "mine-001",
                    "failure_category": "missing_edge_case_guard",
                    "donor_model": "Kimi-Linear-48B",
                    "priority_score": 0.91,
                    "target_level": "L5",
                    "status": "queued",
                }
            ],
        },
    )
    _write_json(
        nas_dir / "causal_active_mining" / "causal_gate_audit.json",
        {
            "decisions": [
                {
                    "asset_id": "CERE-NEUR-0001",
                    "causal_verified": True,
                    "max_allowed_maturity": "promoted",
                    "evidence_tier": "causal_intervention_verified",
                    "blocking_reasons": [],
                }
            ]
        },
    )

    # 10. cere-math-rsi-v3
    _write_json(
        rsi_dir / "rsi_v3_state.json",
        {
            "portfolio": {"mean_citb_gap_recovered": 0.415},
            "gold_100_pass_at_1": 0.68,
            "gpu_seconds_spent": 1200.0,
            "total_iterations": 18,
        },
    )

    # Registry spanning multiple pillars & levels (including L7)
    assets = {
        "CERE-NEUR-0001": _make_asset(
            asset_id="CERE-NEUR-0001",
            name="kimi_to_inkling_l5_bridge",
            pillar="CERE-NEUR",
            level="L5",
            status="validated",
        ),
        "CERE-MATH-0001": _make_asset(
            asset_id="CERE-MATH-0001",
            name="z3_bounded_overflow_guard",
            pillar="CERE-MATH",
            level="L7",
            status="promoted",
            reviewer_key_id="cere-rsi-master-auditor",
        ),
        "CERE-SAFE-0001": _make_asset(
            asset_id="CERE-SAFE-0001",
            name="orthogonal_refusal_shield",
            pillar="CERE-SAFE",
            level="L5",
            status="validated",
        ),
        "CERE-OPT-0001": _make_asset(
            asset_id="CERE-OPT-0001",
            name="mup_depth_init_law",
            pillar="CERE-OPT",
            level="L4",
            status="validated",
        ),
    }
    _write_json(reg_dir / "index.json", {"assets": assets})

    return nas_dir, rsi_dir, reg_dir


def test_full_executive_aggregation_across_synthetic_nas_subdirs(tmp_path: Path) -> None:
    nas_dir, rsi_dir, reg_dir = _populate_synthetic_workspace(tmp_path)
    out_dir = tmp_path / "out_master"

    orch = CereRsiMasterOrchestrator(
        out_dir=out_dir,
        nas_dir=nas_dir,
        rsi_dir=rsi_dir,
        registry_dir=reg_dir,
    )
    state = orch.run_cycle(cycle_id="cycle-test-001")

    synth = state["knowledge_synthesis"]
    assert synth["subdirs_populated"] == 9
    assert synth["registry"]["registry_total_assets"] == 4
    assert synth["registry"]["pillars_populated"] == 4
    assert synth["registry"]["highest_extraction_level"] == "L7"
    assert synth["registry"]["promoted_count"] == 1

    assert synth["l5_l6_transfer"]["mean_cka"] == pytest.approx(0.872)
    assert synth["l5_l6_transfer"]["certified_graft_layers"] == 3
    assert synth["canonical_actcache_sae"]["mean_stitch_cka"] == pytest.approx(0.841)
    assert synth["microlab"]["microlab_best_val_loss"] == pytest.approx(1.194)
    assert synth["microlab"]["loo_pruned_count"] == 1
    assert synth["level5_eap_thresholdout"]["l7_circuit_passed"] is True
    assert synth["rsi_v3"]["mean_citb_gap"] == pytest.approx(0.415)
    assert synth["rsi_v3"]["gold_100_pass_at_1"] == pytest.approx(0.68)

    assert state["active_mining"]["dispatch_queue_total"] == 1
    assert state["active_mining"]["top_failure_clusters"][0]["category"] == "missing_edge_case_guard"
    assert state["voi_allocation"]["total_actions"] >= 1
    assert state["diminishing_returns"]["momentum_status"] == MOMENTUM_HIGH


def test_missing_directories_handled_gracefully(tmp_path: Path) -> None:
    out_dir = tmp_path / "out_empty"
    orch = CereRsiMasterOrchestrator(
        out_dir=out_dir,
        nas_dir=tmp_path / "does_not_exist_nas",
        rsi_dir=tmp_path / "does_not_exist_rsi",
        registry_dir=tmp_path / "does_not_exist_registry",
    )
    state = orch.run_cycle()

    assert state["knowledge_synthesis"]["subdirs_populated"] == 0
    assert state["knowledge_synthesis"]["registry"]["registry_total_assets"] == 0
    assert state["knowledge_synthesis"]["registry"]["highest_extraction_level"] == "L0"
    assert (out_dir / EXECUTIVE_STATE_FILENAME).is_file()
    assert (out_dir / HISTORY_FILENAME).is_file()
    assert (out_dir / REPORT_FILENAME).is_file()
    assert (out_dir / MANIFEST_FILENAME).is_file()
    assert "UTC" not in (out_dir / REPORT_FILENAME).read_text(encoding="utf-8")


def test_promotion_evaluator_blocks_missing_causal_evidence(tmp_path: Path) -> None:
    cand_missing = _make_asset(
        asset_id="CERE-NEUR-0010",
        name="missing_causal_asset",
        causal_evidence="pending",
    )
    cand_audit_fail = _make_asset(
        asset_id="CERE-NEUR-0011",
        name="static_proxy_only_asset",
        causal_evidence="passed",
    )

    res = evaluate_and_promote_verified_assets(
        candidates=[cand_missing, cand_audit_fail],
        registry_dir=tmp_path / "reg",
        reviewer_key_id="cere-rsi-master-auditor",
        allow_promote=False,
        causal_decisions_by_id={
            "CERE-NEUR-0011": {
                "causal_verified": False,
                "blocking_reasons": ["static_proxy_only_for_L5"],
            }
        },
    )

    assert res["eligible"] == 0
    assert res["blocked"] == 2
    by_id = {d["asset_id"]: d for d in res["decisions"]}
    assert by_id["CERE-NEUR-0010"]["eligible"] is False
    assert "gate_failed:causal_evidence" in by_id["CERE-NEUR-0010"]["blocking_reasons"]
    assert by_id["CERE-NEUR-0011"]["eligible"] is False
    assert "gate_failed:causal_evidence" in by_id["CERE-NEUR-0011"]["blocking_reasons"]
    assert "causal_audit:static_proxy_only_for_L5" in by_id["CERE-NEUR-0011"]["blocking_reasons"]


def test_promotion_evaluator_blocks_self_review(tmp_path: Path) -> None:
    cand = _make_asset(
        asset_id="CERE-COG-0001",
        name="self_reviewed_candidate",
        author_key_id="cere-rsi-master-auditor",
    )
    res = evaluate_and_promote_verified_assets(
        candidates=[cand],
        registry_dir=tmp_path / "reg",
        reviewer_key_id="cere-rsi-master-auditor",
        allow_promote=False,
    )
    assert res["eligible"] == 0
    assert res["blocked"] == 1
    reasons = res["decisions"][0]["blocking_reasons"]
    assert any(r.startswith("self_review_blocked:") for r in reasons)


def test_promotion_evaluator_blocks_when_thresholdout_budget_exhausted(tmp_path: Path) -> None:
    cand = _make_asset(
        asset_id="CERE-SAFE-0002",
        name="valid_but_canary_exhausted",
    )
    res = evaluate_and_promote_verified_assets(
        candidates=[cand],
        registry_dir=tmp_path / "reg",
        reviewer_key_id="cere-rsi-master-auditor",
        allow_promote=False,
        thresholdout_state={
            "status": STATUS_CANARY_EXHAUSTED,
            "budget_total": 20,
            "queries_used": 20,
            "budget_remaining": 0,
        },
    )
    assert res["thresholdout_budget_ok"] is False
    assert res["eligible"] == 0
    assert res["blocked"] == 1
    assert "thresholdout_canary_budget_exhausted" in res["decisions"][0]["blocking_reasons"]


def test_promotion_evaluator_blocks_when_pareto_radar_flags_regression(tmp_path: Path) -> None:
    cand = _make_asset(
        asset_id="CERE-EXEC-0003",
        name="pareto_regressing_adapter",
    )
    res = evaluate_and_promote_verified_assets(
        candidates=[cand],
        registry_dir=tmp_path / "reg",
        reviewer_key_id="cere-rsi-master-auditor",
        allow_promote=False,
        thresholdout_state={"status": "ACTIVE", "budget_remaining": 15},
        pareto_evaluations={
            "CERE-EXEC-0003": {
                "approved": False,
                "status": STATUS_PARETO_BLOCKED,
                "violated_axes": ["general_reasoning"],
            }
        },
    )
    assert res["eligible"] == 0
    assert res["blocked"] == 1
    reasons = res["decisions"][0]["blocking_reasons"]
    assert any(r.startswith("pareto_radar_regression_blocked") for r in reasons)


def test_promotion_evaluator_approves_all_five_gates_dry_run_and_live_promote(tmp_path: Path) -> None:
    cand = _make_asset(
        asset_id="CERE-MATH-0042",
        name="verified_all_5_gates_solver",
        pillar="CERE-MATH",
        level="L7",
        author_key_id="cere-nas-registry-ingestor",
    )
    reg_dir = tmp_path / "registry"
    reg_dir.mkdir(parents=True)

    # Dry-run by default: eligible, zero mutation
    dry_res = evaluate_and_promote_verified_assets(
        candidates=[cand],
        registry_dir=reg_dir,
        reviewer_key_id="cere-rsi-master-auditor",
        allow_promote=False,
        thresholdout_state={"status": "ACTIVE", "budget_remaining": 12},
        pareto_evaluations={"CERE-MATH-0042": {"approved": True, "status": "PARETO_APPROVED"}},
    )
    assert dry_res["eligible"] == 1
    assert dry_res["blocked"] == 0
    assert dry_res["promoted_live"] == 0
    assert dry_res["decisions"][0]["action"] == "eligible_dry_run"

    # Live promote using an isolated stub `cere-math` binary in tmp_path
    invocations_log = tmp_path / "promote_invocations.txt"
    fake_bin = tmp_path / "fake-cere-math"
    fake_bin.write_text(
        "#!/usr/bin/env bash\n"
        f'echo "$@" >> "{invocations_log}"\n'
        'echo "promoted CERE-MATH-0042 to v2 (reviewer=cere-rsi-master-auditor)"\n',
        encoding="utf-8",
    )
    fake_bin.chmod(fake_bin.stat().st_mode | stat.S_IXUSR)

    live_res = evaluate_and_promote_verified_assets(
        candidates=[cand],
        registry_dir=reg_dir,
        cere_math_bin=fake_bin,
        reviewer_key_id="cere-rsi-master-auditor",
        allow_promote=True,
        thresholdout_state={"status": "ACTIVE", "budget_remaining": 12},
        pareto_evaluations={"CERE-MATH-0042": {"approved": True, "status": "PARETO_APPROVED"}},
    )
    assert live_res["eligible"] == 1
    assert live_res["promoted_live"] == 1
    assert live_res["promote_failed"] == 0
    assert live_res["decisions"][0]["action"] == "promoted_live"
    logged = invocations_log.read_text(encoding="utf-8").strip()
    assert f"registry promote --dir {reg_dir} --id CERE-MATH-0042 --reviewer cere-rsi-master-auditor" in logged


def test_diminishing_returns_monitor_classifies_all_three_regimes_with_persistence(tmp_path: Path) -> None:
    history_path = tmp_path / HISTORY_FILENAME
    mon = DiminishingReturnsMonitor(
        history_path,
        window=3,
        ema_alpha=0.5,
        min_marginal_gain=0.01,
        high_momentum_threshold=0.05,
    )

    # Cycle 1: initial baseline unlocks L5 & 5 pillars -> HIGH_MOMENTUM_COMPOUNDING
    v1 = mon.record_cycle(
        registry_total_assets=10,
        pillars_populated=5,
        highest_extraction_level="L5",
        promoted_count=2,
        mean_citb_gap=0.30,
        gold_100_pass_at_1=0.50,
        microlab_best_val_loss=1.50,
        gpu_seconds_spent=3600.0,
    )
    assert v1["momentum_status"] == MOMENTUM_HIGH
    assert v1["current_cycle"]["new_level_unlocked"] is True
    assert v1["current_cycle"]["new_pillar_unlocked"] is True

    # Reload from disk to verify persistence
    mon_reloaded = DiminishingReturnsMonitor(
        history_path,
        window=3,
        ema_alpha=0.5,
        min_marginal_gain=0.01,
        high_momentum_threshold=0.05,
    )
    assert len(mon_reloaded.cycles) == 1

    # Cycle 2: moderate lift (+0.025 CITB / 1 GPU-hr, no new level or pillar) -> MODERATE_IMPROVEMENT
    v2 = mon_reloaded.record_cycle(
        registry_total_assets=10,
        pillars_populated=5,
        highest_extraction_level="L5",
        promoted_count=2,
        mean_citb_gap=0.325,
        gold_100_pass_at_1=0.50,
        microlab_best_val_loss=1.50,
        gpu_seconds_spent=3600.0,
    )
    assert v2["momentum_status"] == MOMENTUM_MODERATE
    assert 0.01 <= v2["ema_marginal_gain"] < 0.05

    # Cycle 3: strong surge (+0.12 CITB / 1 GPU-hr) -> HIGH_MOMENTUM_COMPOUNDING
    v3 = mon_reloaded.record_cycle(
        registry_total_assets=11,
        pillars_populated=5,
        highest_extraction_level="L5",
        promoted_count=3,
        mean_citb_gap=0.445,
        gold_100_pass_at_1=0.52,
        microlab_best_val_loss=1.45,
        gpu_seconds_spent=3600.0,
    )
    assert v3["momentum_status"] == MOMENTUM_HIGH

    # Cycles 4, 5, 6: W=3 consecutive cycles below min_marginal_gain with 0 new breakthroughs
    for idx in range(3):
        v_stall = mon_reloaded.record_cycle(
            registry_total_assets=11,
            pillars_populated=5,
            highest_extraction_level="L5",
            promoted_count=3,
            mean_citb_gap=0.445 + 0.001 * (idx + 1),
            gold_100_pass_at_1=0.52,
            microlab_best_val_loss=1.45,
            gpu_seconds_spent=3600.0,
        )
    assert v_stall["consecutive_stalled_cycles"] == 3
    assert v_stall["momentum_status"] == MOMENTUM_DIMINISHING
    assert "long-horizon training" in v_stall["recommendation"].lower()

    # Cycle 7: unlocking L7 breaks out of diminishing returns immediately
    v7 = mon_reloaded.record_cycle(
        registry_total_assets=12,
        pillars_populated=6,
        highest_extraction_level="L7",
        promoted_count=4,
        mean_citb_gap=0.448,
        gold_100_pass_at_1=0.52,
        microlab_best_val_loss=1.45,
        gpu_seconds_spent=3600.0,
    )
    assert v7["momentum_status"] == MOMENTUM_HIGH
    assert v7["consecutive_stalled_cycles"] == 0
    assert v7["history_length"] == 7


def test_systemd_service_and_timer_syntax_blackout_and_prod_isolation() -> None:
    repo_root = Path(__file__).resolve().parents[3]
    service_path = repo_root / "deploy" / "systemd" / "cere-rsi-master.service"
    timer_path = repo_root / "deploy" / "systemd" / "cere-rsi-master.timer"

    assert service_path.is_file(), f"Missing {service_path}"
    assert timer_path.is_file(), f"Missing {timer_path}"

    service_text = service_path.read_text(encoding="utf-8")
    timer_text = timer_path.read_text(encoding="utf-8")

    # Zero references to prod GPU 1 endpoint port :18307
    assert ":18307" not in service_text
    assert ":18307" not in timer_text

    svc_cfg = configparser.ConfigParser(interpolation=None)
    svc_cfg.read_string(service_text)
    assert svc_cfg.has_section("Unit")
    assert svc_cfg.has_section("Service")
    assert svc_cfg.get("Service", "Type") == "oneshot"
    exec_start = svc_cfg.get("Service", "ExecStart")
    assert (
        "/var/lib/axon-forge/cere-math-rsi-runtime/tools/cere_intelligence/cere_rsi_master_orchestrator.py"
        in exec_start
    )

    tmr_cfg = configparser.ConfigParser(interpolation=None)
    tmr_cfg.read_string(timer_text)
    assert tmr_cfg.has_section("Unit")
    assert tmr_cfg.has_section("Timer")
    assert tmr_cfg.has_section("Install")
    on_calendar = tmr_cfg.get("Timer", "OnCalendar")
    assert "America/New_York" in on_calendar

    # Parse OnCalendar="*-*-* 01,13:40:00 America/New_York" and verify blackout & stagger safety
    parts = on_calendar.split()
    time_part = parts[1]  # e.g., "01,13:40:00"
    hours_str, minute_str, _sec_str = time_part.split(":")
    hours = [int(h) for h in hours_str.split(",")]
    minute = int(minute_str)
    assert hours == [1, 13]
    assert minute == 40

    blackout_start_min = 3 * 60 + 50  # 03:50 ET
    blackout_end_min = 7 * 60 + 5     # 07:05 ET
    v3_hours = set(range(0, 24, 3))   # 00, 03, 06, 09, 12, 15, 18, 21 at :40
    v4_meta_time = (2, 40)

    for h in hours:
        total_min = h * 60 + minute
        assert not (blackout_start_min <= total_min <= blackout_end_min), (
            f"Timer {h:02d}:{minute:02d} overlaps 03:50-07:05 evo blackout!"
        )
        assert not (h in v3_hours and minute == 40), (
            f"Timer {h:02d}:{minute:02d} collides with cere-math-rsi-v3.timer!"
        )
        assert (h, minute) != v4_meta_time, (
            f"Timer {h:02d}:{minute:02d} collides with cere-math-rsi-v4-meta.timer!"
        )


def test_cli_end_to_end_emits_all_artifacts_et_only_report_and_sha256_manifest(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    nas_dir, rsi_dir, reg_dir = _populate_synthetic_workspace(tmp_path)
    out_dir = tmp_path / "cli_out"

    rc = main(
        [
            "--out-dir",
            str(out_dir),
            "--nas-dir",
            str(nas_dir),
            "--rsi-dir",
            str(rsi_dir),
            "--registry-dir",
            str(reg_dir),
            "--json",
        ]
    )
    assert rc == 0

    stdout_payload = json.loads(capsys.readouterr().out)
    assert stdout_payload["schema"] == "cere.master_rsi.manifest/v1"

    expected_files = [
        EXECUTIVE_STATE_FILENAME,
        HISTORY_FILENAME,
        REPORT_FILENAME,
        MANIFEST_FILENAME,
    ]
    for fname in expected_files:
        assert (out_dir / fname).is_file(), f"Missing emitted artifact {fname}"

    report_md = (out_dir / REPORT_FILENAME).read_text(encoding="utf-8")
    assert "UTC" not in report_md
    assert "CERE Master RSI Executive Report" in report_md
    for pillar in NINE_PILLARS:
        assert pillar in report_md
    for lvl in ("L1", "L2", "L3", "L4", "L5", "L6", "L7"):
        assert f"`{lvl}`" in report_md

    manifest = json.loads((out_dir / MANIFEST_FILENAME).read_text(encoding="utf-8"))
    for fname, meta in manifest["artifacts"].items():
        fpath = Path(meta["path"])
        assert fpath.is_file()
        assert meta["size_bytes"] == fpath.stat().st_size
        assert meta["sha256"] == sha256_file(fpath)
        assert len(meta["sha256"]) == 64


def test_orchestrator_multi_cycle_cli_accumulates_history_and_detects_plateau(tmp_path: Path) -> None:
    nas_dir, rsi_dir, reg_dir = _populate_synthetic_workspace(tmp_path)
    out_dir = tmp_path / "multi_cycle_out"

    verdicts: list[str] = []
    for i in range(4):
        orch = CereRsiMasterOrchestrator(
            out_dir=out_dir,
            nas_dir=nas_dir,
            rsi_dir=rsi_dir,
            registry_dir=reg_dir,
            window=3,
        )
        res = orch.run_cycle(cycle_id=f"cycle-{i + 1:04d}")
        verdicts.append(res["diminishing_returns"]["momentum_status"])

    assert verdicts[0] == MOMENTUM_HIGH
    assert verdicts[-1] == MOMENTUM_DIMINISHING

    history = json.loads((out_dir / HISTORY_FILENAME).read_text(encoding="utf-8"))
    assert history["cycle_count"] == 4
    assert len(history["cycles"]) == 4
    required_keys = {
        "cycle_id",
        "timestamp_et",
        "registry_total_assets",
        "pillars_populated",
        "highest_extraction_level",
        "promoted_count",
        "mean_citb_gap",
        "gold_100_pass_at_1",
        "microlab_best_val_loss",
        "gpu_seconds_spent",
        "marginal_gain_per_gpu_hr",
    }
    for row in history["cycles"]:
        assert required_keys.issubset(row.keys())
