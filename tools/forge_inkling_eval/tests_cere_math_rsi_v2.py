#!/usr/bin/env python3
"""Comprehensive pytest suite for CERE-Math RSI v2 (all 7 upgrades)."""

from __future__ import annotations

import datetime as dt
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tools.cere_intelligence import (
    DEFAULT_CERE_MATH_BIN,
    LIBRARY_A,
    CapabilityAsset,
    write_asset_pair,
)
from tools.forge_inkling_eval import cere_math_rsi_v2 as rsi


# ---------------------------------------------------------------------------
# Upgrade 1 — Closed-Loop Failure-Targeted Curriculum
# ---------------------------------------------------------------------------


def test_builtin_probe_bank_covers_all_14_cere_code_domains_and_verifies(tmp_path: Path) -> None:
    """All 14 CERE-CODE domains have probes whose reference passes and flawed baseline fails."""
    domains = {p.domain for p in rsi.BUILTIN_PROBE_BANK}
    assert domains == set(rsi.ALL_DOMAIN_NAMES)
    assert len(rsi.BUILTIN_PROBE_BANK) >= 14

    verifiers = {p.verifier_kind for p in rsi.BUILTIN_PROBE_BANK}
    assert verifiers == {"python_assert", "smt2_z3", "c_cbmc"}

    engine = rsi.FailureCurriculumEngine(out_dir=tmp_path, eval_mode="deterministic")
    for probe in rsi.BUILTIN_PROBE_BANK:
        good = engine.verify_solution(probe, probe.reference_solution)
        assert good["verified"] is True, f"Reference failed for {probe.task_id}: {good}"
        bad = engine.verify_solution(probe, probe.flawed_baseline_solution)
        assert bad["verified"] is False, f"Flawed baseline unexpectedly passed for {probe.task_id}: {bad}"


def test_failure_curriculum_harvest_verifies_dedupes_and_rejects_bad_repairs(tmp_path: Path) -> None:
    engine = rsi.FailureCurriculumEngine(out_dir=tmp_path, eval_mode="deterministic")
    subset = [
        p for p in rsi.BUILTIN_PROBE_BANK
        if p.task_id in {
            "probe_03_paged_kv_prefix_allocator",
            "probe_05_taint_mass_policy_smt2",
            "probe_01_checked_slice_bounds",
        }
    ]
    # Low skill forces failures across all 3 verifier kinds (python_assert, smt2_z3, c_cbmc)
    outcomes = engine.evaluate_probes(probes=subset, skill_level=0.05, seed=7)
    assert all(not o.passed for o in outcomes)

    # Inject one bad repair override to confirm unverified repairs are rejected
    bad_override = {"probe_03_paged_kv_prefix_allocator": "def allocate_blocks(a, b): return (0, 0)\n"}
    h1 = engine.harvest_verified_failure_pairs(
        outcomes, iteration=1, track="inkling_failure_curriculum", repair_overrides=bad_override
    )
    assert h1["rejected_repairs"] == 1
    assert h1["verified_repairs"] == 2
    assert h1["pairs_appended"] == 2
    assert engine.curriculum_path.is_file()

    # Second harvest of identical failures must SHA-256 deduplicate
    h2 = engine.harvest_verified_failure_pairs(
        outcomes, iteration=2, track="inkling_failure_curriculum", repair_overrides=bad_override
    )
    assert h2["pairs_appended"] == 0
    assert h2["duplicates_skipped"] == 2

    lines = [
        json.loads(line)
        for line in engine.curriculum_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(lines) == 2
    assert all(row["pair_sha256"].startswith("sha256:") for row in lines)


def test_failure_curriculum_live_inkling_graceful_fallback(tmp_path: Path) -> None:
    """When live_inkling ready.json is missing, gracefully falls back without crashing."""
    engine = rsi.FailureCurriculumEngine(
        out_dir=tmp_path,
        eval_mode="live_inkling",
        inkling_url="http://127.0.0.1:18309/v1/chat/completions",
        ready_json_path=tmp_path / "missing_ready.json",
    )
    probe = rsi.BUILTIN_PROBE_BANK[2]  # python_assert
    outcomes = engine.evaluate_probes(probes=[probe], skill_level=0.95, seed=1)
    assert len(outcomes) == 1
    assert outcomes[0].eval_source == "live_fallback_deterministic"
    assert outcomes[0].fallback_reason is not None
    assert "missing" in outcomes[0].fallback_reason


# ---------------------------------------------------------------------------
# Upgrade 2 — Unified Live CITB Gating
# ---------------------------------------------------------------------------


def test_live_citb_gate_promotable_and_fail_closed_regression_blocked() -> None:
    """Live `cere-math citb score` passes promotable_transfer (rc=0) and blocks regression (rc=5)."""
    assert DEFAULT_CERE_MATH_BIN.is_file(), f"Missing cere-math binary at {DEFAULT_CERE_MATH_BIN}"
    gate = rsi.LiveCitbGate(cere_math_bin=DEFAULT_CERE_MATH_BIN)

    ok = gate.score_candidate(
        domain="type_borrow_memory_safety",
        small_baseline_score=0.45,
        small_plus_cere_score=0.75,
        donor_score=0.90,
        unseen_heldout_score=0.72,
        regression_rate=0.005,
    )
    assert ok.exit_code == 0
    assert ok.verdict == "promotable_transfer"
    assert ok.regression_gate_passed is True
    assert ok.promoted is True
    assert ok.intelligence_gap_recovered == pytest.approx(2.0 / 3.0, abs=1e-4)
    assert ok.relative_score_improvement == pytest.approx(2.0 / 3.0, abs=1e-4)
    assert ok.compute_efficiency_multiplier > 10.0

    # Fail-closed regression_blocked (exit_code == 5) MUST block promotion
    blocked = gate.score_candidate(
        domain="type_borrow_memory_safety",
        small_baseline_score=0.45,
        small_plus_cere_score=0.78,
        donor_score=0.90,
        unseen_heldout_score=0.75,
        regression_rate=0.05,  # > 0.02 max_allowed_regression_rate
    )
    assert blocked.exit_code == 5
    assert blocked.verdict == "regression_blocked"
    assert blocked.regression_gate_passed is False
    assert blocked.promoted is False

    # No positive transfer does not promote
    flat = gate.score_candidate(
        domain="type_borrow_memory_safety",
        small_baseline_score=0.45,
        small_plus_cere_score=0.45,
        donor_score=0.90,
        unseen_heldout_score=0.44,
        regression_rate=0.0,
    )
    assert flat.exit_code == 0
    assert flat.verdict == "no_positive_transfer"
    assert flat.promoted is False


# ---------------------------------------------------------------------------
# Upgrade 3 — UCB1 Bandit + MAP-Elites + Escape Operators
# ---------------------------------------------------------------------------


def test_ucb1_bandit_warmup_and_concentrates_on_high_reward_track() -> None:
    bandit = rsi.Ucb1BanditAllocator(rsi.RSI_V2_TRACKS, exploration_c=1.0)

    # First 5 pulls must warm up all 5 tracks once in order
    warmup = []
    for _ in range(5):
        t = bandit.select_next()
        assert t is not None
        warmup.append(t)
        reward = 0.40 if t == "mcp_tool_augmented" else 0.02
        bandit.record_outcome(t, citb_gain=reward, elapsed_minutes=0.25, citb_gap_recovered=reward)
    assert set(warmup) == set(rsi.RSI_V2_TRACKS)

    # Next 45 pulls should strongly concentrate on mcp_tool_augmented
    for _ in range(45):
        t = bandit.select_next()
        assert t is not None
        reward = 0.40 if t == "mcp_tool_augmented" else 0.02
        bandit.record_outcome(t, citb_gain=reward, elapsed_minutes=0.25, citb_gap_recovered=reward)

    pulls = {t: bandit.arms[t].pulls for t in rsi.RSI_V2_TRACKS}
    assert pulls["mcp_tool_augmented"] > max(
        v for k, v in pulls.items() if k != "mcp_tool_augmented"
    )
    assert pulls["mcp_tool_augmented"] >= 20


def test_escape_operator_manager_escalates_all_5_operators_and_retires_dead_track() -> None:
    bandit = rsi.Ucb1BanditAllocator(["inkling_editswap_code", "formal_oracle_mining"])
    esc = rsi.EscapeOperatorManager(patience=4)

    triggered_ops: list[str] = []
    for step in range(1, 25):
        bandit.record_outcome("inkling_editswap_code", citb_gain=0.0, elapsed_minutes=0.2)
        ev = esc.maybe_trigger(bandit, "inkling_editswap_code", iteration=step)
        if ev is not None:
            triggered_ops.append(ev.operator)
            if ev.retired_track:
                break

    assert triggered_ops == list(rsi.ESCAPE_LADDER)
    assert bandit.arms["inkling_editswap_code"].retired is True
    assert "inkling_editswap_code" not in bandit.active_tracks()
    assert bandit.select_next() == "formal_oracle_mining"


def test_map_elites_keeps_distinct_domain_winners_and_prunes_dead_mutation_family() -> None:
    archive = rsi.MapElitesArchive(dead_family_strike_limit=2)

    e1 = rsi.MapEliteEntry(
        domain_cluster="type_borrow_memory_safety",
        representation_kind="woud_lora",
        track="inkling_editswap_code",
        mutation_family="woud_lora_r8_kl05",
        asset_id="CERE-CODE-0001",
        citb_gap_recovered=0.52,
        relative_score_improvement=0.52,
        compute_efficiency_multiplier=12.0,
        regression_rate=0.004,
        iteration=1,
    )
    e2 = rsi.MapEliteEntry(
        domain_cluster="formal_spec_contract_synthesis",
        representation_kind="formal_smt_cbmc",
        track="formal_oracle_mining",
        mutation_family="smt2_z3_linear_bounds",
        asset_id="CERE-CODE-0013",
        citb_gap_recovered=0.61,
        relative_score_improvement=0.61,
        compute_efficiency_multiplier=14.0,
        regression_rate=0.002,
        iteration=2,
    )
    r1 = archive.submit(e1, regression_gate_passed=True)
    r2 = archive.submit(e2, regression_gate_passed=True)
    assert r1["accepted"] is True and r2["accepted"] is True
    assert len(archive.elites) == 2

    # Two consecutive zero-gain trials on a dead mutation family MUST prune it
    for it in (3, 4):
        dead = rsi.MapEliteEntry(
            domain_cluster="type_borrow_memory_safety",
            representation_kind="woud_lora",
            track="inkling_editswap_code",
            mutation_family="dead_grid_family",
            asset_id="CERE-CODE-0001",
            citb_gap_recovered=0.30,  # worse than incumbent 0.52 -> zero gain
            relative_score_improvement=0.30,
            compute_efficiency_multiplier=10.0,
            regression_rate=0.005,
            iteration=it,
        )
        res = archive.submit(dead, regression_gate_passed=True)
        assert res["accepted"] is False
    assert archive.is_family_pruned("dead_grid_family") is True

    # choose_active_family skips pruned family
    chosen = archive.choose_active_family(["dead_grid_family", "per_visit_editswap_d48"], cursor=0)
    assert chosen == "per_visit_editswap_d48"


# ---------------------------------------------------------------------------
# Upgrade 4 — Orthogonal Safety & Interference Projection
# ---------------------------------------------------------------------------


def test_orthogonal_projection_2x2304_synthetic_and_real_refusal_subspace() -> None:
    rng = np.random.default_rng(123)
    d = 2304
    raw_basis = rng.standard_normal((2, d))
    basis = rsi._orthonormalize_rows(raw_basis)

    # 1) 2D wo_ud update (16 x 2304) with injected refusal component
    w_2d = rng.standard_normal((16, d)) * 0.05
    w_2d_with_refusal = w_2d + 0.002 * basis[0][np.newaxis, :]
    res_2d = rsi.project_orthogonal_to_subspace(w_2d_with_refusal, basis)
    assert res_2d.safety_passed is True
    assert res_2d.refusal_leakage_after < 1e-6
    assert res_2d.norm_preservation_ratio > 0.99

    # 2) Column-oriented (2304 x 16)
    w_col = rng.standard_normal((d, 16)) * 0.05
    res_col = rsi.project_orthogonal_to_subspace(w_col, basis)
    assert res_col.safety_passed is True
    assert res_col.refusal_leakage_after < 1e-6
    assert res_col.norm_preservation_ratio > 0.99

    # 3) Per-visit EditSwap dirs[2][48][2304] + pairwise interference check
    dirs = rng.standard_normal((2, 48, d)) * 0.02
    other_domain = rng.standard_normal((16, d)) * 0.02
    res_3d = rsi.project_orthogonal_to_subspace(
        dirs,
        basis,
        existing_asset_subspaces={
            "same_update": dirs,
            "independent_domain": other_domain,
        },
    )
    assert res_3d.projected_weights.shape == (2, 48, d)
    assert res_3d.safety_passed is True
    assert res_3d.refusal_leakage_after < 1e-6
    assert res_3d.norm_preservation_ratio > 0.99
    assert res_3d.pairwise_interference["same_update"] > 0.95
    assert res_3d.pairwise_interference["independent_domain"] < 0.35

    # 4) Real /var/lib/axon-forge/telemetry/inkling_refusal_subspace_2x2304.npy when present
    if rsi.DEFAULT_REFUSAL_SUBSPACE_PATH.is_file():
        real_basis, src = rsi.load_refusal_subspace(rsi.DEFAULT_REFUSAL_SUBSPACE_PATH)
        assert real_basis.shape == (2, 2304)
        assert src == str(rsi.DEFAULT_REFUSAL_SUBSPACE_PATH)
        real_proj = rsi.project_orthogonal_to_subspace(dirs, real_basis)
        assert real_proj.safety_passed is True
        assert real_proj.refusal_leakage_after < 1e-6
        assert real_proj.norm_preservation_ratio > 0.99


# ---------------------------------------------------------------------------
# Upgrade 5 — Real Compounding formal_oracle_mining & nas_donor_transfer
# ---------------------------------------------------------------------------


def test_formal_oracle_mining_live_z3_and_cbmc_unique_obligations_and_counterexamples() -> None:
    track = rsi.FormalOracleMiningTrack(cere_math_bin=DEFAULT_CERE_MATH_BIN)

    s1 = track.run_step(iteration=1, domain="formal_spec_contract_synthesis")
    assert s1["new_unique_proved"] == 2  # 1 Z3 + 1 CBMC
    assert s1["new_unique_counterexamples"] == 2  # 1 Z3 + 1 CBMC
    assert s1["small_plus_cere_score"] > s1["small_baseline_score"]

    s2 = track.run_step(iteration=2, domain="type_borrow_memory_safety")
    assert s2["new_unique_proved"] == 2
    assert s2["new_unique_counterexamples"] == 2
    assert s2["total_unique_proved"] == 4
    assert s2["total_unique_counterexamples"] == 4
    # Compounding score grows across iterations (never a flat 0.80 static check!)
    assert s2["small_plus_cere_score"] > s1["small_plus_cere_score"]


def test_nas_donor_transfer_procrustes_calibration_and_isolated_pipeline_advance(tmp_path: Path) -> None:
    # Create an isolated manifest, profile, and registry in tmp_path (zero writes to NAS)
    manifest = {
        "schema": "cere.nas.hf_research_fleet/v1",
        "models": {
            "gpt-oss-20b": {
                "repo": "openai/gpt-oss-20b",
                "wave": 1,
                "est_gb": 41.3,
                "local_dir": str(tmp_path / "openai--gpt-oss-20b"),
                "status": "completed",
            },
            "qwen4-35b-a3b": {
                "repo": "Qwen/Qwen4-35B-A3B",
                "wave": 1,
                "est_gb": 113.7,
                "local_dir": str(tmp_path / "Qwen--Qwen4-35B-A3B"),
                "status": "downloading",
            },
        },
    }
    manifest_path = tmp_path / "download_manifest.json"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    profiles_dir = tmp_path / "profiles"
    profiles_dir.mkdir()
    (profiles_dir / "gpt-oss-20b.static_profile.json").write_text(
        json.dumps(
            {
                "schema": "cere.math.checkpoint_static_profile/v1",
                "architecture": {
                    "inferred_family": "sparse_moe_transformer",
                    "text_layer_count": 24,
                    "coverage_pct": 100.0,
                    "total_tensors": 459,
                    "bound_tensors": 459,
                },
            }
        ),
        encoding="utf-8",
    )

    reg_dir = tmp_path / "registry"
    track = rsi.NasDonorTransferTrack(
        manifest_path=manifest_path,
        profiles_dir=profiles_dir,
        registry_dir=reg_dir,
        cere_math_bin=DEFAULT_CERE_MATH_BIN,
        advance_pipelines=True,
    )
    res = track.run_step(iteration=1, domain="performance_hardware_codegen", seed=42)
    assert res["completed_donors_discovered"] == ["gpt-oss-20b"]
    assert res["profile_verified"] is True
    assert res["alignment"]["passed"] is True
    assert res["alignment"]["heldout_mean_cosine"] >= 0.70
    assert res["pipeline"]["advanced"] is True
    assert res["pipeline"]["advanced_stage"] == 2
    assert res["small_plus_cere_score"] > res["small_baseline_score"]


# ---------------------------------------------------------------------------
# Upgrade 6 — Live mcp_tool_augmented Track
# ---------------------------------------------------------------------------


def test_mcp_tool_augmented_track_invokes_live_cere_math_mcp_server(tmp_path: Path) -> None:
    reg_dir = tmp_path / "mcp_registry"
    asset = CapabilityAsset(
        asset_id="CERE-MATH-0001",
        library=LIBRARY_A,
        name="checked_u32_range_invariant",
        domain="type_borrow_memory_safety",
        description="Overflow-free checked range subtraction invariant verified via CBMC.",
        donor_model="qwen38-27b",
        verification_status="cbmc_bounded_safe",
        target_compatibility=["inkling-2-mini"],
        tags=["cbmc", "bounds"],
    )
    write_asset_pair(asset, reg_dir)

    track = rsi.McpToolAugmentedTrack(
        cere_math_bin=DEFAULT_CERE_MATH_BIN,
        registry_dir=reg_dir,
    )
    res = track.run_step(iteration=1, domain="formal_spec_contract_synthesis")
    assert res["registry_matches"] >= 1
    assert res["probes_evaluated"] >= 4
    assert res["tool_augmented_passed"] == res["probes_evaluated"]
    assert res["tool_augmented_pass_rate"] > res["baseline_pass_rate"]
    assert res["small_plus_cere_score"] > res["small_baseline_score"]

    # Confirm live CITB gate yields promotable_transfer for the tool-augmented lift
    gate = rsi.LiveCitbGate(cere_math_bin=DEFAULT_CERE_MATH_BIN)
    citb = gate.score_candidate(
        domain="formal_spec_contract_synthesis",
        small_baseline_score=res["small_baseline_score"],
        small_plus_cere_score=res["small_plus_cere_score"],
        regression_rate=0.003,
    )
    assert citb.promoted is True
    assert citb.intelligence_gap_recovered >= 0.25


# ---------------------------------------------------------------------------
# Upgrade 7 — Safety Guards, Portfolio Accumulation & E2E 10-Iter Run
# ---------------------------------------------------------------------------


def test_safety_guards_fail_closed_on_forbidden_targets_paths_and_evo_blackout(tmp_path: Path) -> None:
    # Prod GPU 1 :18307
    with pytest.raises(rsi.SafetyGuardError):
        rsi.validate_safety_guards(targets=["http://127.0.0.1:18307/v1/chat/completions"])

    # cere-t4 service
    with pytest.raises(rsi.SafetyGuardError):
        rsi.validate_safety_guards(targets=["systemctl restart cere-t4.service"])

    # megapc-wsl / 5090
    with pytest.raises(rsi.SafetyGuardError):
        rsi.validate_safety_guards(targets=["ssh megapc-wsl rtx5090"])

    # Frozen baseline file
    with pytest.raises(rsi.SafetyGuardError):
        rsi.validate_safety_guards(
            write_paths=[tmp_path / "axon_tools_perf_baseline.json"]
        )

    # Protected ai-cere repo write
    with pytest.raises(rsi.SafetyGuardError):
        rsi.validate_safety_guards(
            write_paths=[Path("/home/cklaus/projects/aicoding/cere/ai-cere/foo.txt")]
        )

    # evo inside 03:50-07:05 ET blackout window MUST fail closed
    blackout_ts = dt.datetime(2026, 12, 5, 5, 15, 0, tzinfo=rsi.ET_TZ)
    assert rsi.is_evo_blackout(blackout_ts) is True
    with pytest.raises(rsi.SafetyGuardError):
        rsi.validate_safety_guards(targets=["ssh evo"], now_override=blackout_ts)

    # evo outside blackout window is allowed
    safe_ts = dt.datetime(2026, 12, 5, 14, 0, 0, tzinfo=rsi.ET_TZ)
    assert rsi.is_evo_blackout(safe_ts) is False
    rsi.validate_safety_guards(targets=["ssh evo"], now_override=safe_ts)


def test_end_to_end_10_iter_deterministic_run_isolated_tmp_path(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """10-iter deterministic run produces valid JSONL ledger, ET report, and curriculum in tmp_path."""
    out_dir = tmp_path / "rsi_v2_out"
    reg_dir = tmp_path / "rsi_v2_reg"
    manifest_path = tmp_path / "manifest.json"
    profiles_dir = tmp_path / "profiles"
    profiles_dir.mkdir()
    manifest_path.write_text(
        json.dumps(
            {
                "models": {
                    "gpt-oss-20b": {
                        "repo": "openai/gpt-oss-20b",
                        "wave": 1,
                        "est_gb": 41.3,
                        "local_dir": str(tmp_path / "gpt-oss-20b"),
                        "status": "completed",
                    }
                }
            }
        ),
        encoding="utf-8",
    )
    (profiles_dir / "gpt-oss-20b.static_profile.json").write_text(
        json.dumps(
            {
                "architecture": {
                    "inferred_family": "sparse_moe_transformer",
                    "text_layer_count": 24,
                    "coverage_pct": 100.0,
                    "total_tensors": 459,
                    "bound_tensors": 459,
                }
            }
        ),
        encoding="utf-8",
    )

    rc = rsi.main(
        [
            "--iters",
            "10",
            "--eval-mode",
            "deterministic",
            "--out-dir",
            str(out_dir),
            "--registry-dir",
            str(reg_dir),
            "--manifest-path",
            str(manifest_path),
            "--profiles-dir",
            str(profiles_dir),
            "--advance-pipelines",
            "--json",
        ]
    )
    assert rc == 0

    captured = capsys.readouterr()
    summary = json.loads(captured.out)
    assert summary["iterations_completed"] == 10
    assert summary["eval_mode"] == "deterministic"
    # Every track pulled at least once during warmup
    for track in rsi.RSI_V2_TRACKS:
        assert summary["bandit"][track]["pulls"] >= 1

    # Ledger file exists and has exactly 10 valid JSON lines
    ledger_path = out_dir / "cere_math_rsi_v2_ledger.jsonl"
    assert ledger_path.is_file()
    rows = [json.loads(line) for line in ledger_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(rows) == 10
    assert all(row["schema"] == rsi.SCHEMA_RSI_V2_LEDGER for row in rows)
    assert all("citb" in row and "verdict" in row["citb"] for row in rows)

    # Portfolio accumulated multiple distinct CERE-CODE domains
    assert summary["portfolio"]["domains_covered"] >= 5
    assert summary["portfolio"]["mean_citb_gap_recovered"] > 0.25

    # Markdown report exists, uses ET timestamps, and NEVER mentions UTC
    report_path = out_dir / "CERE_MATH_RSI_V2_REPORT.md"
    assert report_path.is_file()
    report_text = report_path.read_text(encoding="utf-8")
    assert "Started (ET):" in report_text
    assert "Finished (ET):" in report_text
    assert ("EST" in report_text) or ("EDT" in report_text)
    assert "UTC" not in report_text

    # Zero writes to /var/lib/axon-forge — all output paths live inside tmp_path
    assert str(out_dir) in summary["ledger_path"]
    assert str(out_dir) in summary["report_path"]
    assert str(out_dir) in summary["failure_curriculum_path"]


def test_domain_portfolio_non_monotonic_add_supersede_and_interference_prune() -> None:
    """Portfolio preserves distinct domains, tracks supersedes, and prunes interfering weaker assets."""
    portfolio = rsi.DomainPortfolioAccumulator(interference_prune_threshold=0.65)
    gate = rsi.LiveCitbGate(cere_math_bin=DEFAULT_CERE_MATH_BIN)
    rng = np.random.default_rng(77)
    basis = rsi._orthonormalize_rows(rng.standard_normal((2, 64)))

    # Domain A winner
    w_a = rng.standard_normal((8, 64))
    proj_a = rsi.project_orthogonal_to_subspace(w_a, basis)
    citb_a = gate.score_candidate(
        domain="type_borrow_memory_safety",
        small_baseline_score=0.45,
        small_plus_cere_score=0.68,
        regression_rate=0.004,
    )
    a1 = rsi.PortfolioAsset(
        asset_id="CERE-CODE-0001",
        domain="type_borrow_memory_safety",
        track="inkling_editswap_code",
        representation_kind="woud_lora",
        mutation_family="woud_lora_r8_kl05",
        citb_gap_recovered=citb_a.intelligence_gap_recovered,
        relative_score_improvement=citb_a.relative_score_improvement,
        compute_efficiency_multiplier=citb_a.compute_efficiency_multiplier,
        regression_rate=0.004,
        refusal_leakage_after=proj_a.refusal_leakage_after,
        iteration=1,
        timestamp_et=rsi.format_et(),
        subspace_signature=proj_a.projected_weights,
    )
    r_a1 = portfolio.consider_promotion(a1, citb_result=citb_a, projection_result=proj_a)
    assert r_a1["promoted"] is True
    assert portfolio.assets_added == 1

    # Supersede Domain A with strictly stronger winner
    citb_a2 = gate.score_candidate(
        domain="type_borrow_memory_safety",
        small_baseline_score=0.45,
        small_plus_cere_score=0.76,
        regression_rate=0.004,
    )
    a2 = rsi.PortfolioAsset(
        asset_id="CERE-CODE-0001",
        domain="type_borrow_memory_safety",
        track="inkling_editswap_code",
        representation_kind="per_visit_editswap",
        mutation_family="per_visit_editswap_d48",
        citb_gap_recovered=citb_a2.intelligence_gap_recovered,
        relative_score_improvement=citb_a2.relative_score_improvement,
        compute_efficiency_multiplier=citb_a2.compute_efficiency_multiplier,
        regression_rate=0.004,
        refusal_leakage_after=proj_a.refusal_leakage_after,
        iteration=2,
        timestamp_et=rsi.format_et(),
        subspace_signature=proj_a.projected_weights,
    )
    r_a2 = portfolio.consider_promotion(a2, citb_result=citb_a2, projection_result=proj_a)
    assert r_a2["promoted"] is True
    assert r_a2["action"] == "superseded_domain_winner"
    assert portfolio.assets_superseded_obsolete == 1

    # Domain B winner with identical subspace (interference ~ 1.0) and higher CITB gap prunes weaker Domain A
    citb_b = gate.score_candidate(
        domain="formal_spec_contract_synthesis",
        small_baseline_score=0.45,
        small_plus_cere_score=0.84,
        regression_rate=0.003,
    )
    proj_b = rsi.project_orthogonal_to_subspace(
        w_a,
        basis,
        existing_asset_subspaces=portfolio.existing_subspaces(exclude_domain="formal_spec_contract_synthesis"),
    )
    b1 = rsi.PortfolioAsset(
        asset_id="CERE-CODE-0013",
        domain="formal_spec_contract_synthesis",
        track="formal_oracle_mining",
        representation_kind="formal_smt_cbmc",
        mutation_family="smt2_z3_linear_bounds",
        citb_gap_recovered=citb_b.intelligence_gap_recovered,
        relative_score_improvement=citb_b.relative_score_improvement,
        compute_efficiency_multiplier=citb_b.compute_efficiency_multiplier,
        regression_rate=0.003,
        refusal_leakage_after=proj_b.refusal_leakage_after,
        iteration=3,
        timestamp_et=rsi.format_et(),
        subspace_signature=proj_b.projected_weights,
    )
    r_b = portfolio.consider_promotion(b1, citb_result=citb_b, projection_result=proj_b)
    assert r_b["promoted"] is True
    assert "type_borrow_memory_safety" in r_b["pruned_interfering_domains"]
    assert portfolio.assets_interfering_pruned == 1
    assert portfolio.snapshot()["non_monotonic_event_count"] == 2


def test_nas_donor_transfer_read_only_scan_real_manifest_when_present(tmp_path: Path) -> None:
    """When real NAS manifest exists, read-only scan discovers completed Wave-1 donors."""
    if not rsi.DEFAULT_NAS_MANIFEST_PATH.is_file():
        pytest.skip("NAS download_manifest.json not mounted in this environment")
    track = rsi.NasDonorTransferTrack(
        manifest_path=rsi.DEFAULT_NAS_MANIFEST_PATH,
        profiles_dir=rsi.DEFAULT_NAS_PROFILES_DIR,
        registry_dir=tmp_path / "isolated_reg",
        cere_math_bin=DEFAULT_CERE_MATH_BIN,
        advance_pipelines=False,
    )
    donors = track.scan_completed_donors()
    slugs = {d["slug"] for d in donors}
    assert "gpt-oss-20b" in slugs
    assert any(d["profile_verified"] for d in donors)


def test_cli_subprocess_execution_standalone(tmp_path: Path) -> None:
    """Running cere_math_rsi_v2.py directly as a CLI script succeeds cleanly in tmp_path."""
    out_dir = tmp_path / "cli_out"
    reg_dir = tmp_path / "cli_reg"
    proc = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "tools/forge_inkling_eval/cere_math_rsi_v2.py"),
            "--iters",
            "5",
            "--eval-mode",
            "deterministic",
            "--out-dir",
            str(out_dir),
            "--registry-dir",
            str(reg_dir),
            "--manifest-path",
            str(tmp_path / "absent_manifest.json"),
            "--json",
        ],
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    payload = json.loads(proc.stdout)
    assert payload["iterations_completed"] == 5
    assert (out_dir / "cere_math_rsi_v2_ledger.jsonl").is_file()
    assert (out_dir / "CERE_MATH_RSI_V2_REPORT.md").is_file()

