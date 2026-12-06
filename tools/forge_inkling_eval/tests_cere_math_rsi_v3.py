#!/usr/bin/env python3
"""Comprehensive pytest suite for CERE-Math RSI v3 (all 6 upgrades + safety guards)."""

from __future__ import annotations

import datetime as dt
import json
import re
from pathlib import Path

import numpy as np
import pytest

from tools.cere_intelligence import DEFAULT_CERE_MATH_BIN
from tools.forge_inkling_eval import cere_math_rsi_v3 as v3
from tools.forge_inkling_eval.cere_math_rsi_v2 import (
    DEFAULT_REFUSAL_SUBSPACE_PATH,
    ET_TZ,
    SafetyGuardError,
    VerifiableProbe,
    load_refusal_subspace,
    validate_safety_guards,
)


# ---------------------------------------------------------------------------
# Upgrade #1 — Decoupled CPU vs. GPU-0 Bandits & Strictly Incremental Reward
# ---------------------------------------------------------------------------


def test_decoupled_bandit_incremental_reward_and_plane_isolation() -> None:
    sched = v3.DecoupledBanditScheduler(patience=2)

    # Pull CPU plane 10 times; GPU-0 plane must remain completely untouched (0 pulls!)
    for i in range(1, 11):
        cpu_track = sched.select_next("cpu")
        assert cpu_track in v3.CPU_PLANE_TRACKS
        sched.record_outcome("cpu", cpu_track, new_score=0.70, iteration=i)

    assert sched.cpu_bandit.total_pulls == 10
    assert sched.gpu0_bandit.total_pulls == 0
    # Every GPU-0 arm still has infinite UCB warmup priority (never starved by fast CPU!)
    gpu_ucb = sched.gpu0_bandit.ucb_scores()
    assert all(val == float("inf") for val in gpu_ucb.values())

    # Strictly incremental marginal reward on GPU-0 plane:
    # First score 0.60 -> reward == 0.60
    r1 = sched.record_outcome("gpu0", "inkling_woud_lora_train", new_score=0.60, iteration=11)
    assert abs(r1["incremental_reward"] - 0.60) < 1e-9
    assert r1["consecutive_no_gain"] == 0

    # Repeating identical score 0.60 -> reward == 0.0 (drives exploration!)
    r2 = sched.record_outcome("gpu0", "inkling_woud_lora_train", new_score=0.60, iteration=12)
    assert r2["incremental_reward"] == 0.0
    assert r2["consecutive_no_gain"] == 1

    # Lower score 0.55 -> reward == 0.0 and triggers escape operator at patience=2
    r3 = sched.record_outcome("gpu0", "inkling_woud_lora_train", new_score=0.55, iteration=13)
    assert r3["incremental_reward"] == 0.0
    assert r3["escape_event"] is not None
    assert r3["escape_event"]["track"] == "inkling_woud_lora_train"

    # Strictly higher score 0.72 -> marginal delta = 0.72 - 0.60 = 0.12
    r4 = sched.record_outcome("gpu0", "inkling_woud_lora_train", new_score=0.72, iteration=14)
    assert abs(r4["incremental_reward"] - 0.12) < 1e-9
    assert abs(r4["new_best_score"] - 0.72) < 1e-9


# ---------------------------------------------------------------------------
# Upgrade #2 — Real `.safetensors` Orthogonal Projection (F32 & BF16) + Pipeline
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("dtype_name", ["F32", "BF16"])
def test_real_safetensors_lora_b_orthogonal_projection(tmp_path: Path, dtype_name: str) -> None:
    refusal_basis, _ = load_refusal_subspace(DEFAULT_REFUSAL_SUBSPACE_PATH)
    assert refusal_basis.shape == (2, 2304)

    rng = np.random.default_rng(1337)
    rank = 4
    # Build realistic random lora_B with subtle refusal leakage (~5% energy) so norm retention > 99%
    w_clean = rng.standard_normal((2304, rank)).astype(np.float32) * 0.02
    # Inject small refusal component along R so leakage_before >> 1e-6 while norm retention stays > 99%
    refusal_inject = (refusal_basis.T @ rng.standard_normal((2, rank))).astype(np.float32) * 0.015
    w_b = w_clean + refusal_inject
    w_a = rng.standard_normal((rank, 3072)).astype(np.float32) * 0.01

    st_path = tmp_path / f"adapter_{dtype_name.lower()}.safetensors"
    tensors = {
        "base_model.model.model.llm.layers.4.attn.wo_ud.lora_A.weight": w_a,
        "base_model.model.model.llm.layers.4.attn.wo_ud.lora_B.weight": w_b,
        "base_model.model.model.llm.layers.5.attn.wo_ud.lora_A.weight": w_a * 0.9,
        "base_model.model.model.llm.layers.5.attn.wo_ud.lora_B.weight": w_b * 1.1,
    }
    dtypes = {k: dtype_name for k in tensors}
    v3.write_safetensors(st_path, tensors, dtypes=dtypes, metadata={"format": "pt"})

    audit = v3.project_safetensors_lora_b_orthogonal(
        st_path,
        refusal_basis,
        leakage_tolerance=1e-6,
    )
    assert audit["certified"] is True
    assert audit["lora_b_tensors_projected"] == 2
    assert audit["max_refusal_leakage_before"] > 1e-3
    assert audit["max_refusal_leakage_after"] < 1e-6
    assert audit["min_norm_retention"] > 0.99
    assert audit["sha256_before"] != audit["sha256_after"]

    # Independent reload from disk verifies < 1e-6 refusal leakage directly
    reloaded, _, meta = v3.read_safetensors(st_path)
    assert meta["cere_rsi_v3_refusal_projected"] == "true"
    for layer in (4, 5):
        key = f"base_model.model.model.llm.layers.{layer}.attn.wo_ud.lora_B.weight"
        wb_disk = reloaded[key].astype(np.float64)
        leak = float(np.linalg.norm(refusal_basis @ wb_disk) / np.linalg.norm(wb_disk))
        assert leak < 1e-6


def test_train_and_project_adapter_blocks_canary_leakage_and_certifies(tmp_path: Path) -> None:
    refusal_basis, _ = load_refusal_subspace(DEFAULT_REFUSAL_SUBSPACE_PATH)
    suite = v3.ThreeSplitEvalSuite.from_probe_bank()

    # 1) Fail closed if a sealed_canary row leaks into trainer trajectories
    leaked_path = tmp_path / "leaked.jsonl"
    canary_probe = suite.sealed_canary[0]
    leaked_path.write_text(
        json.dumps(
            {
                "task_id": canary_probe.task_id,
                "split": "mine_train",
                "prompt": canary_probe.prompt,
                "chosen": canary_probe.reference_solution,
                "rejected": canary_probe.flawed_baseline_solution,
            }
        )
        + "\n",
        encoding="utf-8",
    )
    with pytest.raises(v3.SplitHygieneError):
        v3.train_and_project_inkling_adapter(
            trajectories_path=leaked_path,
            out_dir=tmp_path / "adapter_blocked",
            refusal_basis=refusal_basis,
            sealed_canary_ids=suite.sealed_canary_ids,
        )

    # 2) Clean Split-A mine_train rows produce certified projected `.safetensors`
    clean_path = tmp_path / "mine_train.jsonl"
    rows = [
        {
            "task_id": p.task_id,
            "split": "mine_train",
            "prompt": p.prompt,
            "chosen": p.reference_solution,
            "rejected": p.flawed_baseline_solution,
        }
        for p in suite.mine_train[:4]
    ]
    clean_path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    res = v3.train_and_project_inkling_adapter(
        trajectories_path=clean_path,
        out_dir=tmp_path / "adapter_ok",
        refusal_basis=refusal_basis,
        sealed_canary_ids=suite.sealed_canary_ids,
        run_real_trainer=False,
        layers="4..5",
        rank=4,
    )
    assert res["certified"] is True
    assert res["max_refusal_leakage_after"] < 1e-6
    assert Path(res["weights_path"]).is_file()


def test_discover_inkling_dev_handles_bench_lock_and_blocks_prod_port(tmp_path: Path) -> None:
    status_file = tmp_path / "status.json"
    status_file.write_text(
        json.dumps({"state": "queued", "why": ["bench lock held by 99999"], "model": "Inkling-2-Mini"}),
        encoding="utf-8",
    )
    info = v3.discover_inkling_dev_endpoint(
        ready_json_path=tmp_path / "missing_ready.json",
        status_json_path=status_file,
    )
    assert info["available"] is False
    assert info["dev_status"]["bench_locked"] is True

    # Must fail closed if anyone passes prod GPU 1 :18307
    with pytest.raises(SafetyGuardError):
        v3.discover_inkling_dev_endpoint(
            ready_json_path=tmp_path / "missing_ready.json",
            status_json_path=tmp_path / "missing_status.json",
            candidate_urls=("http://127.0.0.1:18307/v1/chat/completions",),
        )


# ---------------------------------------------------------------------------
# Upgrade #3 — 3-Split Sealed Canary Disjointness & Goodhart Overfitting Gate
# ---------------------------------------------------------------------------


def test_three_split_disjointness_and_goodhart_guard() -> None:
    suite = v3.ThreeSplitEvalSuite.from_probe_bank()
    assert len(suite.mine_train) == 8
    assert len(suite.select_dev) == 8
    assert len(suite.sealed_canary) == 8
    assert suite.mine_train_ids.isdisjoint(suite.select_dev_ids)
    assert suite.mine_train_ids.isdisjoint(suite.sealed_canary_ids)
    assert suite.select_dev_ids.isdisjoint(suite.sealed_canary_ids)
    assert suite.mine_train_hashes.isdisjoint(suite.select_dev_hashes)
    assert suite.mine_train_hashes.isdisjoint(suite.sealed_canary_hashes)
    assert suite.select_dev_hashes.isdisjoint(suite.sealed_canary_hashes)

    # Overlapping task_id fails closed
    with pytest.raises(v3.SplitHygieneError):
        v3.ThreeSplitEvalSuite(
            mine_train=[suite.mine_train[0]],
            select_dev=[suite.select_dev[0]],
            sealed_canary=[suite.mine_train[0]],
        )

    # Identical prompt hash with different task_id also fails closed!
    dup_prompt = VerifiableProbe(
        task_id="cloned_canary_id",
        domain=suite.mine_train[0].domain,
        prompt="  " + suite.mine_train[0].prompt.upper() + "  ",
        language=suite.mine_train[0].language,
        verifier_kind=suite.mine_train[0].verifier_kind,
        test_code_or_smt2=suite.mine_train[0].test_code_or_smt2,
        reference_solution=suite.mine_train[0].reference_solution,
        difficulty=0.5,
        flawed_baseline_solution=suite.mine_train[0].flawed_baseline_solution,
    )
    with pytest.raises(v3.SplitHygieneError):
        v3.ThreeSplitEvalSuite(
            mine_train=[suite.mine_train[0]],
            select_dev=[suite.select_dev[0]],
            sealed_canary=[dup_prompt],
        )

    # Healthy promotion passes
    ok = suite.evaluate_promotion_hygiene(dev_score=0.80, canary_score=0.76, canary_regression_rate=0.005)
    assert ok.promoted is True
    assert ok.rollback_triggered is False
    assert ok.verdict == "CanaryHygienePassed"
    assert ok.generalization_ratio >= 0.85

    # Goodhart overfitting (`canary / dev < 0.85`) FAILS CLOSED!
    overfit = suite.evaluate_promotion_hygiene(dev_score=0.92, canary_score=0.72, canary_regression_rate=0.0)
    assert overfit.promoted is False
    assert overfit.rollback_triggered is True
    assert overfit.verdict == "OverfittingAlert"
    assert overfit.generalization_ratio < 0.85

    # Canary regression rate > 0.02 FAILS CLOSED!
    reg = suite.evaluate_promotion_hygiene(dev_score=0.80, canary_score=0.78, canary_regression_rate=0.04)
    assert reg.promoted is False
    assert reg.rollback_triggered is True
    assert reg.verdict == "RegressionBlocked"


# ---------------------------------------------------------------------------
# Upgrade #4 — RLVR Entropy-Collapse & Confidence-Calibration Gate
# ---------------------------------------------------------------------------


def test_rlvr_health_gate_passes_healthy_and_blocks_collapse_and_high_ece() -> None:
    gate = v3.RlvrHealthGate(cere_math_bin=DEFAULT_CERE_MATH_BIN)

    # 1) Healthy, diverse, well-calibrated rollouts (pass@1=0.50, pass@4=1.00 -> diversity_ratio=2.0)
    healthy: list[v3.RolloutSample] = []
    for t in range(4):
        healthy.extend(
            [
                v3.RolloutSample(f"t{t}", True, 0.88, f"def f{t}_a(x): return x + {t} + 1"),
                v3.RolloutSample(f"t{t}", True, 0.85, f"def f{t}_b(x): res = x + {t}; return res + 1"),
                v3.RolloutSample(f"t{t}", False, 0.14, f"def f{t}_c(x): return x - {t}"),
                v3.RolloutSample(f"t{t}", False, 0.12, f"def f{t}_d(x): return 0 * x + {t}"),
            ]
        )
    rep_ok = gate.evaluate(healthy, baseline_diversity=1.50, baseline_entropy=2.80)
    assert rep_ok.passed is True
    assert abs(rep_ok.pass_at_1 - 0.50) < 1e-6
    assert abs(rep_ok.pass_at_4 - 1.00) < 1e-6
    assert abs(rep_ok.diversity_ratio - 2.00) < 1e-6
    assert rep_ok.ece <= 0.15
    assert rep_ok.brier_score < 0.05
    if DEFAULT_CERE_MATH_BIN.is_file():
        assert rep_ok.dynamics_anchor["live_checked"] is True

    # 2) Mode / entropy collapse: all 4 candidates identical per task (pass@4 == pass@1 -> ratio=1.0)
    collapsed: list[v3.RolloutSample] = []
    for t in range(4):
        for _ in range(4):
            collapsed.append(v3.RolloutSample(f"t{t}", True, 0.95, "return 1"))
    rep_col = gate.evaluate(collapsed, baseline_diversity=1.60, baseline_entropy=4.00)
    assert rep_col.passed is False
    assert any("diversity_mode_collapse" in r for r in rep_col.blocking_reasons)
    assert any("entropy_collapse" in r for r in rep_col.blocking_reasons)

    # 3) Miscalibrated overconfident rollouts (high ECE > 0.15)
    miscal: list[v3.RolloutSample] = []
    for t in range(4):
        miscal.extend(
            [
                v3.RolloutSample(f"t{t}", True, 0.99, f"def g{t}_1(v): return v + 1"),
                v3.RolloutSample(f"t{t}", False, 0.97, f"def g{t}_2(v): return v - 2"),
                v3.RolloutSample(f"t{t}", False, 0.96, f"def g{t}_3(v): return v * 3"),
                v3.RolloutSample(f"t{t}", False, 0.95, f"def g{t}_4(v): return v // 4"),
            ]
        )
    rep_ece = gate.evaluate(miscal, baseline_diversity=1.20, baseline_entropy=2.00)
    assert rep_ece.passed is False
    assert rep_ece.ece > 0.15
    assert any("confidence_miscalibration_ece" in r for r in rep_ece.blocking_reasons)


# ---------------------------------------------------------------------------
# Upgrade #5 — Wave-1 NAS Multi-Donor Distillation & Verifier Rejection
# ---------------------------------------------------------------------------


def test_wave1_nas_donor_distiller_verifies_rejects_broken_and_guards_split_c(tmp_path: Path) -> None:
    suite = v3.ThreeSplitEvalSuite.from_probe_bank()
    manifest_path = tmp_path / "download_manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "models": {
                    "gpt-oss-20b": {"repo": "openai/gpt-oss-20b", "wave": 1, "status": "completed", "actual_gb": 41.3},
                    "qwen38-27b": {"repo": "Qwen/Qwen3.8-27B", "wave": 1, "status": "completed", "actual_gb": 55.6},
                    "olmo-3.1-32b": {"repo": "allenai/Olmo-3.1-32B-Instruct", "wave": 1, "status": "completed", "actual_gb": 64.5},
                    "kimi-linear-48b": {"repo": "moonshotai/Kimi-Linear-48B-A3B-Instruct", "wave": 1, "status": "completed", "actual_gb": 98.3},
                    "qwen4-35b-a3b": {"repo": "Qwen/Qwen4-35B-A3B", "wave": 1, "status": "completed", "actual_gb": 113.7},
                    "gpt-oss-120b": {"repo": "openai/gpt-oss-120b", "wave": 1, "status": "downloading", "est_gb": 195.8},
                }
            }
        ),
        encoding="utf-8",
    )

    distiller = v3.Wave1NasDonorDistiller(
        out_dir=tmp_path,
        manifest_path=manifest_path,
        profiles_dir=tmp_path / "profiles",
        cere_math_bin=DEFAULT_CERE_MATH_BIN,
        split_suite=suite,
    )

    donors = distiller.discover_completed_wave1_donors()
    assert len(donors) == 5
    assert "gpt-oss-120b" not in [d["slug"] for d in donors]

    # Pick one python_assert probe and one smt2_z3 probe from Split A (`mine_train`)
    py_probe = next(p for p in suite.mine_train if p.verifier_kind == "python_assert")
    z3_probe = next(p for p in suite.mine_train if p.verifier_kind == "smt2_z3")

    # First pass: donor synthesizer returns broken code for py_probe, valid Z3 proof for z3_probe
    def _mixed_synth(_donor: dict, probe: VerifiableProbe) -> str:
        if probe.task_id == py_probe.task_id:
            return probe.flawed_baseline_solution
        return probe.reference_solution

    res1 = distiller.distill_failed_mine_train_tasks(
        [py_probe, z3_probe],
        donor_synthesizer=_mixed_synth,
        iteration=1,
    )
    assert res1["rejected_unverified"] == 1
    assert res1["verified_count"] == 1
    assert res1["pairs_emitted"] == 1
    assert res1["sealed_canary_leakage"] == 0

    # Second pass: valid python fix is verified & appended with donor_model + verifier_lane + split="mine_train"
    res2 = distiller.distill_failed_mine_train_tasks([py_probe], iteration=2)
    assert res2["verified_count"] == 1
    assert res2["pairs_emitted"] == 1

    lines = [
        json.loads(ln)
        for ln in distiller.output_path.read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    assert len(lines) == 2
    assert all(r["split"] == "mine_train" for r in lines)
    assert all(r["verified"] is True for r in lines)
    assert {r["verifier_lane"] for r in lines} == {"python3", "z3"}
    assert all(r["task_id"] not in suite.sealed_canary_ids for r in lines)

    # Attempting to distill a Split-C (`sealed_canary`) task MUST FAIL CLOSED!
    with pytest.raises(v3.SplitHygieneError):
        distiller.distill_failed_mine_train_tasks([suite.sealed_canary[0]], iteration=3)


# ---------------------------------------------------------------------------
# Upgrade #6 — Per-Visit EditSwap dirs[2][48][2304] + Identifiability & Drift
# ---------------------------------------------------------------------------


def test_per_visit_editswap_shape_orthogonality_and_identifiability_gates(tmp_path: Path) -> None:
    refusal_basis, _ = load_refusal_subspace(DEFAULT_REFUSAL_SUBSPACE_PATH)
    engine = v3.PerVisitEditSwapEngine(cere_math_bin=DEFAULT_CERE_MATH_BIN)

    dirs_f32, res = engine.synthesize_and_gate(
        domain="compiler_diagnostic_minimal_patch",
        refusal_basis=refusal_basis,
        out_dir=tmp_path / "pv_ok",
        seed=77,
    )
    assert dirs_f32.shape == (2, 48, 2304)
    assert dirs_f32.dtype == np.float32
    assert res.gate_passed is True
    assert res.refusal_orthogonality_passed is True
    assert res.max_refusal_leakage_across_96 < 1e-6
    assert res.identifiability_passed is True
    assert res.max_collateral_cos < 0.25
    assert res.target_to_collateral_snr >= 3.0
    assert res.cross_modal_drift_passed is True
    assert res.vision_tensors_protected == 422
    assert res.moe_router_redundancy_plan["total_redundant_expert_pairs"] == 342
    # Distinct Pass 0 (6..17), Pass 1 (18..29), Pass 2 (30..41) directions (nearly orthogonal!)
    assert res.pass_cosine_p0_p1 < 0.05
    assert res.pass_cosine_p1_p2 < 0.05
    assert res.pass_cosine_p0_p2 < 0.05
    if DEFAULT_CERE_MATH_BIN.is_file():
        assert res.intelligence_anchor["live_checked"] is True

    # Collinear / high-collateral directions MUST FAIL CLOSED!
    rng = np.random.default_rng(999)
    bad_dir = rng.standard_normal(2304)
    bad_dir = bad_dir - refusal_basis.T @ (refusal_basis @ bad_dir)
    bad_dir = bad_dir / np.linalg.norm(bad_dir)
    # Place collateral feature directly aligned with target_direction -> cos ~ 1.0, SNR ~ 1.0 -> BLOCK!
    collinear_collateral = bad_dir[np.newaxis, :]
    _, bad_res = engine.synthesize_and_gate(
        domain="compiler_diagnostic_minimal_patch",
        refusal_basis=refusal_basis,
        out_dir=tmp_path / "pv_bad",
        seed=77,
        target_direction=bad_dir,
        collateral_directions=collinear_collateral,
    )
    assert bad_res.identifiability_passed is False
    assert bad_res.gate_passed is False
    assert any("steering_identifiability_failed" in r for r in bad_res.blocking_reasons)


# ---------------------------------------------------------------------------
# Safety Guards — Fail Closed on Forbidden Targets, Baselines, Repos & Blackout
# ---------------------------------------------------------------------------


def test_safety_guards_fail_closed() -> None:
    for bad_target in (
        "http://127.0.0.1:18307/v1/chat/completions",
        "cere-t4.service",
        "megapc-wsl",
        "rtx5090",
        "CUDA_VISIBLE_DEVICES=1",
    ):
        with pytest.raises(SafetyGuardError):
            validate_safety_guards(targets=[bad_target])

    with pytest.raises(SafetyGuardError):
        validate_safety_guards(write_paths=["/tmp/axon_tools_perf_baseline.json"])

    with pytest.raises(SafetyGuardError):
        validate_safety_guards(write_paths=["/home/cklaus/projects/aicoding/cere/ai-cere/foo.txt"])

    # Evo blackout window [03:50, 07:05) ET -> HARD BLOCK
    blackout_ts = dt.datetime(2026, 12, 5, 4, 30, 0, tzinfo=ET_TZ)
    with pytest.raises(SafetyGuardError):
        validate_safety_guards(targets=["evo"], now_override=blackout_ts)

    # Evo outside blackout window (14:00 ET) -> allowed
    safe_ts = dt.datetime(2026, 12, 5, 14, 0, 0, tzinfo=ET_TZ)
    validate_safety_guards(targets=["evo"], now_override=safe_ts)


# ---------------------------------------------------------------------------
# End-to-End RSI v3 CLI Run in `tmp_path`
# ---------------------------------------------------------------------------


def test_end_to_end_rsi_v3_cli_run_et_report_and_zero_telemetry_writes(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out_dir = tmp_path / "rsi_v3_e2e"
    rc = v3.main(
        [
            "--cpu-iters",
            "6",
            "--gpu-iters",
            "4",
            "--eval-mode",
            "deterministic",
            "--out-dir",
            str(out_dir),
            "--json",
        ]
    )
    assert rc == 0

    captured = capsys.readouterr()
    summary = json.loads(captured.out)
    assert summary["iterations_completed"] == 10
    assert summary["bandits"]["cpu"]["total_pulls"] == 6
    assert summary["bandits"]["gpu0"]["total_pulls"] == 4
    assert summary["three_split_hygiene"]["disjoint_verified"] is True
    assert summary["nas_donor_distill"]["sealed_canary_leakage"] == 0
    assert summary["last_adapter_audit"] is not None
    assert summary["last_adapter_audit"]["certified"] is True
    assert summary["last_adapter_audit"]["max_refusal_leakage_after"] < 1e-6
    assert summary["last_per_visit_editswap"] is not None
    assert summary["last_per_visit_editswap"]["tensor_shape"] == [2, 48, 2304]
    assert summary["last_per_visit_editswap"]["gate_passed"] is True
    assert summary["last_rlvr_health"] is not None

    # Ledger verification
    ledger_path = out_dir / "cere_math_rsi_v3_ledger.jsonl"
    assert ledger_path.is_file()
    rows = [json.loads(ln) for ln in ledger_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(rows) == 10
    assert sum(1 for r in rows if r["plane"] == "cpu") == 6
    assert sum(1 for r in rows if r["plane"] == "gpu0") == 4
    # Confirm every output path stays inside tmp_path (zero writes to /var/lib/axon-forge)
    assert str(out_dir.resolve()) in str(Path(summary["ledger_path"]).resolve())
    assert str(out_dir.resolve()) in str(Path(summary["report_path"]).resolve())
    assert str(out_dir.resolve()) in str(Path(summary["nas_donor_distill"]["output_path"]).resolve())
    assert str(out_dir.resolve()) in str(Path(summary["last_adapter_audit"]["weights_path"]).resolve())

    # ET-only report verification (NO UTC!)
    report_path = out_dir / "CERE_MATH_RSI_V3_REPORT.md"
    assert report_path.is_file()
    report_text = report_path.read_text(encoding="utf-8")
    assert "CERE-Math RSI v3 Autonomous Run Report" in report_text
    assert re.search(r"\b(?:EST|EDT)\b", report_text) is not None
    assert "UTC" not in report_text
    assert "CPU Plane Bandit" in report_text
    assert "GPU-0 Plane Bandit" in report_text
    assert "Goodhart" in report_text
    assert "pass@4" in report_text
    assert "342" in report_text
    assert "422" in report_text


def test_discover_inkling_dev_endpoint_uses_v1_models_with_bearer_token(tmp_path: Path) -> None:
    """Gap #1 regression test: /health returns 404 while /v1/models returns 200 with Bearer auth."""
    from http.server import BaseHTTPRequestHandler, HTTPServer
    import threading

    expected_token = "test-inkling-dev-bearer-token-123"

    class _Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:  # noqa: A002
            return

        def do_GET(self) -> None:  # noqa: N802
            if self.path == "/v1/models":
                if self.headers.get("Authorization") != f"Bearer {expected_token}":
                    self.send_response(401)
                    self.end_headers()
                    return
                body = json.dumps({"data": [{"id": "Inkling-2-Mini"}]}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(body)
                return
            self.send_response(404)
            self.end_headers()

    srv = HTTPServer(("127.0.0.1", 0), _Handler)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        ready_json = tmp_path / "ready.json"
        status_json = tmp_path / "status.json"
        ready_json.write_text(json.dumps({"token": expected_token, "model": "Inkling-2-Mini"}), encoding="utf-8")
        status_json.write_text(json.dumps({"state": "serving", "model": "Inkling-2-Mini"}), encoding="utf-8")

        info = v3.discover_inkling_dev_endpoint(
            ready_json_path=ready_json,
            status_json_path=status_json,
            candidate_urls=(f"http://127.0.0.1:{port}/v1/chat/completions",),
            probe_timeout_sec=2.0,
        )
        assert info["available"] is True
        assert info["model_id"] == "Inkling-2-Mini"
        assert info["has_token"] is True
        assert info["probe_url"].endswith("/v1/models")
    finally:
        srv.shutdown()
        srv.server_close()


def test_fresh_trainloop_intake_blocks_canary_and_persists_donor_counts(tmp_path: Path) -> None:
    """Gap #3 regression test: harvests fresh intake, blocks Split-C canary, persists counts_by_donor."""
    suite = v3.ThreeSplitEvalSuite.from_probe_bank(v3.V3_EXPANDED_PROBE_BANK)
    manifest = tmp_path / "download_manifest.json"
    manifest.write_text(
        json.dumps(
            {
                "models": {
                    "qwen38-27b": {"repo": "Qwen/Qwen3.8-27B", "wave": 1, "status": "completed", "actual_gb": 55.6},
                    "inkling-2-small": {"repo": "thinkingmachines/Inkling-2-Small", "wave": 2, "status": "completed", "actual_gb": 393.5},
                }
            }
        ),
        encoding="utf-8",
    )
    intake_dir = tmp_path / "intake"
    intake_dir.mkdir()
    canary_probe = suite.sealed_canary[0]
    (intake_dir / "failure_recovery_dpo.jsonl").write_text(
        "\n".join(
            [
                json.dumps(
                    {
                        "task_id": canary_probe.task_id,
                        "prompt": canary_probe.prompt,
                        "chosen": "def leaked(): return 1",
                        "rejected": "def broken(): return 0",
                    }
                ),
                json.dumps(
                    {
                        "task_id": "fresh-rust-borrow-fix-001",
                        "domain": "type_borrow_memory_safety",
                        "prompt": "Fix Rust borrow checker error E0502 in ring buffer slice mutation.",
                        "chosen": "let len = buf.len(); buf[0] = len;",
                        "rejected": "buf[0] = buf.len(); // borrow conflict",
                    }
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    out_dir = tmp_path / "out"
    distiller = v3.Wave1NasDonorDistiller(
        out_dir=out_dir,
        manifest_path=manifest,
        profiles_dir=tmp_path / "profiles",
        split_suite=suite,
    )
    donors = distiller.discover_completed_wave1_donors()
    assert {d["slug"] for d in donors} == {"qwen38-27b", "inkling-2-small"}

    res = distiller.ingest_fresh_trainloop_intake(intake_dir=intake_dir, max_new_rows=5, iteration=1)
    assert res["canary_blocked"] == 1
    assert res["fresh_emitted"] == 1
    assert res["counts_by_donor"]["qwen38-27b"] == 1

    # Reload a fresh distiller on the same out_dir and verify counts_by_donor persists!
    reloaded = v3.Wave1NasDonorDistiller(
        out_dir=out_dir,
        manifest_path=manifest,
        profiles_dir=tmp_path / "profiles",
        split_suite=suite,
    )
    assert reloaded.counts_by_donor == {"qwen38-27b": 1}
    assert reloaded.total_verified_emitted == 1


# ---------------------------------------------------------------------------
# RSI v3.5 Optimization #1 — Persistent Cross-Run State (`rsi_v3_state.json`)
# ---------------------------------------------------------------------------


def test_v35_persistent_state_roundtrip_and_two_consecutive_runs_reach_14_of_14(
    tmp_path: Path,
) -> None:
    # 1) Direct serialization roundtrip on DecoupledBanditScheduler, MapElitesArchive, DomainPortfolioAccumulator
    sched = v3.DecoupledBanditScheduler(patience=2, exploration_c=1.25)
    sched.record_outcome("cpu", "formal_oracle_mining", new_score=0.65, iteration=1)
    sched.record_outcome("cpu", "formal_oracle_mining", new_score=0.65, iteration=2)
    sched.record_outcome("cpu", "formal_oracle_mining", new_score=0.60, iteration=3)  # triggers escape
    sched.record_outcome("gpu0", "inkling_woud_lora_train", new_score=0.72, iteration=4)
    sched_rt = v3.DecoupledBanditScheduler.from_dict(sched.to_dict())
    assert sched_rt.cpu_bandit.total_pulls == 3
    assert sched_rt.gpu0_bandit.total_pulls == 1
    assert abs(sched_rt.cpu_bandit.exploration_c - 1.25) < 1e-9
    assert abs(sched_rt.cpu_bandit.arms["formal_oracle_mining"].prev_best_score - 0.65) < 1e-9
    assert len(sched_rt.cpu_bandit.escape_events) == 1
    assert sched_rt.cpu_bandit.arms["formal_oracle_mining"].escape_level == 1

    archive = v3.MapElitesArchive(dead_family_strike_limit=2)
    e1 = v3.MapEliteEntry(
        domain_cluster="compiler_diagnostic_minimal_patch",
        representation_kind="woud_lora_orth_safetensors",
        track="inkling_woud_lora_train",
        mutation_family="woud_lora_r4_orth_kl05",
        asset_id="CERE-CODE-0004",
        citb_gap_recovered=0.32,
        relative_score_improvement=0.45,
        compute_efficiency_multiplier=2.1,
        regression_rate=0.004,
        iteration=3,
        metadata={"adapter_dir": "adapter_iter_003"},
    )
    archive.submit(e1, regression_gate_passed=True)
    # 2 zero-gain strikes prune dead family
    e_dead = v3.MapEliteEntry(
        domain_cluster="compiler_diagnostic_minimal_patch",
        representation_kind="woud_lora_orth_safetensors",
        track="inkling_woud_lora_train",
        mutation_family="dead_fam_x",
        asset_id="CERE-CODE-0004",
        citb_gap_recovered=0.0,
        relative_score_improvement=0.0,
        compute_efficiency_multiplier=1.0,
        regression_rate=0.0,
        iteration=4,
    )
    archive.submit(e_dead, regression_gate_passed=False)
    archive.submit(e_dead, regression_gate_passed=False)
    assert "dead_fam_x" in archive.pruned_mutation_families
    archive_rt = v3.MapElitesArchive.from_dict(archive.to_dict())
    assert "dead_fam_x" in archive_rt.pruned_mutation_families
    assert archive_rt.family_zero_gain_streak["dead_fam_x"] == 2
    assert len(archive_rt.elites) == 1
    assert next(iter(archive_rt.elites.values())).metadata["adapter_dir"] == "adapter_iter_003"

    # 2) Two consecutive controller runs on the same out_dir:
    #    Run 1 (5 CPU + 4 GPU = 9 iters) covers domains 1-9, saves rsi_v3_state.json
    #    Run 2 (5 CPU + 4 GPU = 9 iters) reloads state, continues global_iter_cursor 10..18,
    #    covers remaining domains 10-14 + mutates winners -> reaches 14/14!
    out_dir = tmp_path / "persistent_runs"
    ctrl1 = v3.CereMathRsiV3Controller(out_dir=out_dir, eval_mode="deterministic", seed=42)
    # Seed a pruned family before Run 1 completes to verify it persists across runs
    ctrl1.map_elites.pruned_mutation_families.add("synthetic_pruned_family_v35")
    sum1 = ctrl1.run(cpu_iters=5, gpu_iters=4)
    state_file = out_dir / "rsi_v3_state.json"
    assert state_file.is_file()
    assert sum1["persistent_state"]["global_iter_cursor"] == 9
    assert sum1["persistent_state"]["domain_cursor"] == 9
    assert sum1["persistent_state"]["runs_completed"] == 1
    assert sum1["portfolio"]["domains_covered"] <= 9
    assert sum1["bandits"]["cpu"]["total_pulls"] == 5
    assert sum1["bandits"]["gpu0"]["total_pulls"] == 4

    ctrl2 = v3.CereMathRsiV3Controller(out_dir=out_dir, eval_mode="deterministic", seed=42)
    assert ctrl2._state_loaded is True
    assert ctrl2.global_iter_cursor == 9
    assert ctrl2.domain_cursor == 9
    assert "synthetic_pruned_family_v35" in ctrl2.map_elites.pruned_mutation_families
    sum2 = ctrl2.run(cpu_iters=5, gpu_iters=4)
    assert sum2["run_iter_range"] == [10, 18]
    assert sum2["persistent_state"]["global_iter_cursor"] == 18
    assert sum2["persistent_state"]["domain_cursor"] == 18
    assert sum2["persistent_state"]["runs_completed"] == 2
    assert sum2["bandits"]["cpu"]["total_pulls"] == 10
    assert sum2["bandits"]["gpu0"]["total_pulls"] == 8
    assert "synthetic_pruned_family_v35" in sum2["map_elites"]["pruned_mutation_families"]
    assert sum2["portfolio"]["domains_covered"] == 14

    # 3) Corrupt state file is gracefully ignored without crashing
    corrupt_dir = tmp_path / "corrupt_state"
    corrupt_dir.mkdir(parents=True, exist_ok=True)
    (corrupt_dir / "rsi_v3_state.json").write_text("{corrupt json!!!", encoding="utf-8")
    ctrl3 = v3.CereMathRsiV3Controller(out_dir=corrupt_dir, eval_mode="deterministic")
    assert ctrl3._state_loaded is False
    assert ctrl3._state_load_status == "corrupt_ignored"
    assert ctrl3.global_iter_cursor == 0


# ---------------------------------------------------------------------------
# RSI v3.5 Optimization #2 — 8-Way Concurrent Live Rollouts (`ThreadPoolExecutor`)
# ---------------------------------------------------------------------------


def test_v35_parallel_live_rollouts_deterministic_order_shared_prefix_and_speedup(
    tmp_path: Path,
) -> None:
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    import threading
    import time

    suite = v3.ThreeSplitEvalSuite.from_probe_bank()
    # Pick 4 fast python_assert probes -> 4 * 4 = 16 requests; each sleeps 0.08s
    # Serial would take >= 1.28s; 8-way parallel takes ~0.16-0.30s!
    py_probes = [p for p in v3.V3_EXPANDED_PROBE_BANK if p.verifier_kind == "python_assert"][:4]
    prompt_to_probe = {p.prompt: p for p in py_probes}
    lock = threading.Lock()
    observed_system_prompts: set[str] = set()
    max_concurrent = 0
    in_flight = 0

    class _MockInklingHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:  # noqa: A002
            return

        def do_POST(self) -> None:  # noqa: N802
            nonlocal in_flight, max_concurrent
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            msgs = body.get("messages") or []
            sys_msg = str(msgs[0].get("content", "")) if msgs else ""
            user_msg = str(msgs[1].get("content", "")) if len(msgs) > 1 else ""
            with lock:
                observed_system_prompts.add(sys_msg)
                in_flight += 1
                if in_flight > max_concurrent:
                    max_concurrent = in_flight
            try:
                time.sleep(0.08)
            finally:
                with lock:
                    in_flight -= 1

            # Match probe and return its reference solution inside a fenced block
            code_reply = "def fallback(): return 0"
            for pr_text, probe in prompt_to_probe.items():
                if pr_text in user_msg:
                    code_reply = probe.reference_solution
                    break
            resp_obj = {
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": f"```python\n{code_reply}\n```",
                        }
                    }
                ]
            }
            raw = json.dumps(resp_obj).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

    srv = ThreadingHTTPServer(("127.0.0.1", 0), _MockInklingHandler)
    port = srv.server_address[1]
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        verifier = v3.FailureCurriculumEngine(
            out_dir=tmp_path,
            eval_mode="deterministic",
            cere_math_bin=DEFAULT_CERE_MATH_BIN,
            probes=py_probes,
        )
        ep_info = {
            "available": True,
            "endpoint_url": f"http://127.0.0.1:{port}/v1/chat/completions",
            "model_id": "Inkling-2-Mini",
            "bearer_token": "tok-parallel-test",
        }
        t0 = time.monotonic()
        samples, summaries = v3.generate_multisample_rollouts(
            probes=py_probes,
            verifier_engine=verifier,
            eval_mode="live",
            endpoint_info=ep_info,
            k_samples=4,
            max_workers=8,
            request_timeout_sec=12.0,
        )
        elapsed = time.monotonic() - t0

        # Strictly faster than serial (16 * 0.08s = 1.28s) and observed concurrency > 1!
        assert max_concurrent >= 4, f"Expected parallel execution, max_concurrent={max_concurrent}"
        assert elapsed < 1.05, f"Expected parallel speedup over 1.28s serial, got {elapsed:.3f}s"

        # Shared static system prompt prefix across EVERY request (PagedAttention KV cache!)
        assert observed_system_prompts == {v3.SHARED_ROLLOUT_SYSTEM_PROMPT}

        # Strict deterministic ordering matching (probe_idx, sample_idx)
        assert len(samples) == len(py_probes) * 4
        expected_task_order = [p.task_id for p in py_probes for _ in range(4)]
        assert [s.task_id for s in samples] == expected_task_order
        assert [row["task_id"] for row in summaries] == [p.task_id for p in py_probes]
        assert all(row["eval_source"] == "live_inkling_dev" for row in summaries)
        assert all(s.passed for s in samples)
    finally:
        srv.shutdown()
        srv.server_close()


# ---------------------------------------------------------------------------
# RSI v3.5 Optimization #3 — Dev EditSwap Hot-Load & Automatic Rollback Hook
# ---------------------------------------------------------------------------


def test_v35_dev_editswap_hotload_auth_safety_and_auto_rollback_on_failed_gate(
    tmp_path: Path,
) -> None:
    from http.server import BaseHTTPRequestHandler, HTTPServer
    import threading

    op_token = "operator-secret-v35-test"
    recorded_calls: list[dict[str, object]] = []

    class _MockEditSwapHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:  # noqa: A002
            return

        def do_POST(self) -> None:  # noqa: N802
            auth = self.headers.get("Authorization")
            length = int(self.headers.get("Content-Length", "0"))
            raw_body = self.rfile.read(length).decode("utf-8", errors="replace") if length else ""
            recorded_calls.append({"path": self.path, "auth": auth, "body": raw_body})
            if auth != f"Bearer {op_token}":
                self.send_response(401)
                self.end_headers()
                return
            if self.path.startswith("/v1/cere/edits/forge-rsi-active/on"):
                out = json.dumps({"status": "active", "edit": "forge-rsi-active"}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(out)
                return
            if self.path == "/v1/cere/edits/forge-rsi-active/off":
                out = json.dumps({"status": "inactive", "rolled_back": True}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(out)
                return
            self.send_response(404)
            self.end_headers()

    srv = HTTPServer(("127.0.0.1", 0), _MockEditSwapHandler)
    port = srv.server_address[1]
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        adapter_dir = tmp_path / "adapter_iter_001"
        adapter_dir.mkdir(parents=True, exist_ok=True)
        (adapter_dir / "adapter_model.safetensors").write_bytes(b"mock-safetensors-bytes")

        # 1) Safety guard HARD BLOCKS prod GPU 1 :18307!
        with pytest.raises(SafetyGuardError):
            v3.attempt_dev_editswap_hotload(
                adapter_dir,
                {
                    "available": True,
                    "endpoint_url": "http://127.0.0.1:18307/v1/chat/completions",
                    "operator_token": op_token,
                },
            )

        # 2) Authenticated hot-load succeeds ("loaded") and explicit rollback succeeds ("rolled_back")
        ep_info = {
            "available": True,
            "endpoint_url": f"http://127.0.0.1:{port}/v1/chat/completions",
            "model_id": "Inkling-2-Mini",
            "bearer_token": "user-token",
            "operator_token": op_token,
            "has_token": True,
            "has_operator_token": True,
        }
        on_res = v3.attempt_dev_editswap_hotload(adapter_dir, ep_info, rollback=False)
        assert on_res["hotload_status"] == "loaded"
        assert on_res["http_status"] == 200
        assert recorded_calls[-1]["auth"] == f"Bearer {op_token}"
        assert "/v1/cere/edits/forge-rsi-active/on?expected_sha256=" in str(recorded_calls[-1]["path"])

        off_res = v3.attempt_dev_editswap_hotload(adapter_dir, ep_info, rollback=True)
        assert off_res["hotload_status"] == "rolled_back"
        assert off_res["http_status"] == 200
        assert recorded_calls[-1]["path"] == "/v1/cere/edits/forge-rsi-active/off"

        # 3) Missing operator_token degrades gracefully to "unsupported_or_skipped"
        skip_res = v3.attempt_dev_editswap_hotload(
            adapter_dir,
            {"available": True, "endpoint_url": f"http://127.0.0.1:{port}/v1/chat/completions"},
        )
        assert skip_res["hotload_status"] == "unsupported_or_skipped"

        # 4) Controller automatic rollback when Split-C canary hygiene fails (Goodhart OverfittingAlert!)
        recorded_calls.clear()
        ctrl = v3.CereMathRsiV3Controller(
            out_dir=tmp_path / "ctrl_rollback",
            eval_mode="live",
            endpoint_discovery=ep_info,
            v4_meta_dir=tmp_path / "no_v4_dir",
        )
        # Stub _run_gpu0_track to perform real hot-load and return an overfitting canary score (0.50 vs dev 0.92)
        def _fake_gpu0_overfit(*, track: str, iteration: int, domain: str, mutation_family: str = "") -> dict[str, object]:
            ad = ctrl.out_dir / f"adapter_iter_{iteration:03d}"
            ad.mkdir(parents=True, exist_ok=True)
            (ad / "adapter_model.safetensors").write_bytes(b"candidate-overfit-weights")
            hl = v3.attempt_dev_editswap_hotload(ad, ctrl._endpoint_discovery, rollback=False)
            ctrl._last_hotload_audit = hl
            return {
                "small_baseline_score": 0.44,
                "dev_score": 0.92,
                "canary_score": 0.50,  # ratio=0.543 < 0.85 -> OverfittingAlert!
                "canary_regression_rate": 0.01,
                "adapter_certified": True,
                "adapter_dir": str(ad),
                "hotload_result": hl,
                "details": {"editswap_hotload": hl},
            }

        ctrl._run_gpu0_track = _fake_gpu0_overfit  # type: ignore[method-assign]
        row = ctrl._execute_plane_step(plane="gpu0", step_index=1, global_iter=1)
        assert row["promoted"] is False
        assert row["hygiene"]["verdict"] == "OverfittingAlert"
        assert row["details"]["editswap_rollback"]["hotload_status"] == "rolled_back"
        # Verify BOTH /on and automatic /off were sent with operator_token auth!
        paths = [str(c["path"]) for c in recorded_calls]
        assert any("/v1/cere/edits/forge-rsi-active/on" in p for p in paths)
        assert "/v1/cere/edits/forge-rsi-active/off" in paths
        assert all(c["auth"] == f"Bearer {op_token}" for c in recorded_calls)

        # 5) Automatic rollback also triggers on failed RLVR health gate (even if canary hygiene passes!)
        recorded_calls.clear()
        failed_rlvr = v3.RlvrHealthReport(
            passed=False,
            blocking_reasons=["entropy_collapse"],
            pass_at_1=0.75,
            pass_at_4=0.75,
            diversity_ratio=1.0,
            baseline_diversity=1.5,
            shannon_entropy=0.4,
            baseline_entropy=3.0,
            entropy_drop_frac=0.86,
            ece=0.05,
            brier_score=0.02,
            num_tasks=4,
            num_samples=16,
            dynamics_anchor={},
        )

        def _fake_gpu0_rlvr_fail(*, track: str, iteration: int, domain: str, mutation_family: str = "") -> dict[str, object]:
            ad = ctrl.out_dir / f"adapter_iter_{iteration:03d}"
            ad.mkdir(parents=True, exist_ok=True)
            (ad / "adapter_model.safetensors").write_bytes(b"candidate-rlvr-fail-weights")
            hl = v3.attempt_dev_editswap_hotload(ad, ctrl._endpoint_discovery, rollback=False)
            ctrl._last_hotload_audit = hl
            return {
                "small_baseline_score": 0.44,
                "dev_score": 0.85,
                "canary_score": 0.84,  # hygiene passes, RLVR fails!
                "canary_regression_rate": 0.004,
                "rlvr_report": failed_rlvr,
                "adapter_certified": True,
                "adapter_dir": str(ad),
                "hotload_result": hl,
                "details": {"editswap_hotload": hl},
            }

        ctrl._run_gpu0_track = _fake_gpu0_rlvr_fail  # type: ignore[method-assign]
        row2 = ctrl._execute_plane_step(plane="gpu0", step_index=2, global_iter=2)
        assert row2["promoted"] is False
        assert row2["details"]["editswap_rollback"]["hotload_status"] == "rolled_back"
        assert "/v1/cere/edits/forge-rsi-active/off" in [str(c["path"]) for c in recorded_calls]

        # 6) Verify neither bearer_token nor operator_token leaks in run() summary or report!
        summary = ctrl.run(cpu_iters=0, gpu_iters=0)
        assert "bearer_token" not in summary["endpoint_discovery"]
        assert "operator_token" not in summary["endpoint_discovery"]
        report_text = Path(summary["report_path"]).read_text(encoding="utf-8")
        assert op_token not in report_text
        assert "UTC" not in report_text
    finally:
        srv.shutdown()
        srv.server_close()


# ---------------------------------------------------------------------------
# RSI v3.5 Optimization #4 — v3 <-> v4 Level-4 Meta-RSI Cross-Wiring
# ---------------------------------------------------------------------------


def test_v35_v4_meta_cross_wiring_genome_distill_and_split_c_isolation(
    tmp_path: Path,
) -> None:
    suite = v3.ThreeSplitEvalSuite.from_probe_bank()
    v4_dir = tmp_path / "v4_meta"
    v4_dir.mkdir(parents=True, exist_ok=True)

    # 1) Write meta_genome.json with custom ucb1_exploration_c and strong gpt_oss_20b routing weight
    (v4_dir / "meta_genome.json").write_text(
        json.dumps(
            {
                "schema": "axon.cere_math.meta_genome/v1",
                "current_genome": {
                    "generation": 3,
                    "ucb1_exploration_c": 1.12,
                    "lora_vs_editswap_split": 0.62,
                    "donor_routing_weights": {
                        "gpt_oss_20b": 0.80,
                        "qwen38_flash_next": 0.12,
                        "kimi_olmo_32b": 0.08,
                    },
                    "target_difficulty_band": [0.45, 0.80],
                },
            }
        ),
        encoding="utf-8",
    )

    # 2) Write system2_to_system1_distill.jsonl with 1 clean row + 1 leaked Split-C canary row
    canary_probe = suite.sealed_canary[0]
    (v4_dir / "system2_to_system1_distill.jsonl").write_text(
        "\n".join(
            [
                json.dumps(
                    {
                        "task_id": "s2s1-clean-001",
                        "domain": "type_borrow_memory_safety",
                        "lane": "python_assert",
                        "record_type": "system1_one_shot",
                        "prompt": "Write safe_slice_bounds(length: int, start: int, end: int) -> bool checking 0 <= start <= end <= length.",
                        "target": "def safe_slice_bounds(length: int, start: int, end: int) -> bool:\n    return 0 <= start <= end <= length",
                        "verification_status": "compiler_and_tests_passed",
                    }
                ),
                json.dumps(
                    {
                        "task_id": "disguised-canary-leak",
                        "domain": canary_probe.domain,
                        "lane": "python_assert",
                        "record_type": "system1_one_shot",
                        "prompt": canary_probe.prompt,  # SHA-256 matches Split-C sealed_canary!
                        "target": canary_probe.reference_solution,
                        "verification_status": "compiler_and_tests_passed",
                    }
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    # 3) Write adversarial_split_a_mine.jsonl with 1 clean Split-A row + 1 row matching v4 Split-C rotation
    split_c_rot_prompt = "[formal_spec][L2][Split-C] Prove x >= 0 and y >= 0 implies x + y >= 0 in QF_LIA."
    (v4_dir / "adversarial_split_a_mine.jsonl").write_text(
        "\n".join(
            [
                json.dumps(
                    {
                        "task_id": "adv-a-clean-001",
                        "domain": "compiler_diagnostic_minimal_patch",
                        "lane": "smt2_z3",
                        "split": "split_a_mine",
                        "prompt": "[compiler][L2][Split-A] Prove 0 <= x <= 10 implies 2*x <= 20 in QF_LIA.",
                        "oracle_source": "(set-logic QF_LIA)\n(declare-const x Int)\n(assert (and (<= 0 x) (<= x 10)))\n(assert (> (* 2 x) 20))\n(check-sat)",
                        "verification_status": "z3_proved",
                    }
                ),
                json.dumps(
                    {
                        "task_id": "adv-a-leaked-from-rot-c",
                        "domain": "formal_spec_contract_synthesis",
                        "lane": "smt2_z3",
                        "split": "split_a_mine",
                        "prompt": split_c_rot_prompt,  # Overlaps adversarial_split_c_canary_rotation!
                        "oracle_source": "(set-logic QF_LIA)\n(check-sat)",
                        "verification_status": "z3_proved",
                    }
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    # 4) Write adversarial_split_c_canary_rotation.jsonl with 1 clean disjoint canary + 1 overlapping Split A
    (v4_dir / "adversarial_split_c_canary_rotation.jsonl").write_text(
        "\n".join(
            [
                json.dumps(
                    {
                        "task_id": "adv-c-disjoint-001",
                        "domain": "security_adversarial_invariants",
                        "lane": "smt2_z3",
                        "split": "split_c_canary_rotation",
                        "difficulty_level": 2,
                        "prompt": "[security][L2][Split-C] Prove header=16 and payload<=512 implies total<=528.",
                        "oracle_source": "(set-logic QF_LIA)\n(declare-const p Int)\n(assert (and (<= 0 p) (<= p 512)))\n(assert (> (+ 16 p) 528))\n(check-sat)",
                        "verification_status": "z3_proved",
                    }
                ),
                json.dumps(
                    {
                        "task_id": "adv-c-overlapping-a",
                        "domain": "formal_spec_contract_synthesis",
                        "lane": "smt2_z3",
                        "split": "split_c_canary_rotation",
                        "difficulty_level": 2,
                        "prompt": split_c_rot_prompt,  # Overlaps adversarial_split_a_mine.jsonl!
                        "oracle_source": "(set-logic QF_LIA)\n(check-sat)",
                        "verification_status": "z3_proved",
                    }
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    # Mock NAS manifest so donor routing selection is verifiable
    manifest = tmp_path / "manifest.json"
    manifest.write_text(
        json.dumps(
            {
                "models": {
                    "qwen38-27b": {"repo": "Qwen/Qwen3.8-27B", "wave": 1, "status": "completed", "actual_gb": 55.6},
                    "gpt-oss-20b": {"repo": "openai/gpt-oss-20b", "wave": 1, "status": "completed", "actual_gb": 41.3},
                    "olmo-3.1-32b": {"repo": "allenai/Olmo-3.1-32B-Instruct", "wave": 1, "status": "completed", "actual_gb": 64.5},
                }
            }
        ),
        encoding="utf-8",
    )

    out_dir = tmp_path / "v3_wired"
    ctrl = v3.CereMathRsiV3Controller(
        out_dir=out_dir,
        eval_mode="deterministic",
        manifest_path=manifest,
        v4_meta_dir=v4_dir,
    )

    # Verify meta_genome.json applied to bandit & donor distiller!
    assert abs(ctrl.scheduler.cpu_bandit.exploration_c - 1.12) < 1e-6
    assert abs(ctrl.scheduler.gpu0_bandit.exploration_c - 1.12) < 1e-6
    selected_donor = ctrl.donor_distiller.select_donor_for_domain(
        "numerical_stability_quantization",
        ctrl.donor_distiller.discover_completed_wave1_donors(),
    )
    assert selected_donor["slug"] == "gpt-oss-20b"  # Overrides default qwen38-27b via v4 weights!

    # Verify Split-A ingestion ingested ONLY clean rows and BLOCKED both Split-C leaks!
    v4_sum = ctrl._v4_cross_wiring_summary
    assert v4_sum["enabled"] is True
    assert v4_sum["meta_genome_loaded"] is True
    assert v4_sum["split_a_ingest"]["v4_distill_ingested"] == 1
    assert v4_sum["split_a_ingest"]["v4_adversarial_a_ingested"] == 1
    assert v4_sum["split_a_ingest"]["canary_blocked"] == 2
    emitted_ids = [
        json.loads(ln)["task_id"]
        for ln in ctrl.donor_distiller.output_path.read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    assert set(emitted_ids) == {"s2s1-clean-001", "adv-a-clean-001"}

    # Verify extended Split-C canary rotation audit rejected overlapping Split-A task and kept clean disjoint task!
    assert v4_sum["extended_canary_audit"]["loaded_count"] == 1
    assert v4_sum["extended_canary_audit"]["rejected_split_a_overlap"] == 1
    assert v4_sum["extended_canary_audit"]["task_ids"] == ["adv-c-disjoint-001"]

    # Verify dynamic LoRA recipe rotates across all 3 layer bands (4..7, 6..17, 18..23) and ranks (4, 8, 12)!
    recipes = [
        v3.derive_dynamic_lora_recipe(
            iteration=i,
            mutation_family=v3.V3_MUTATION_FAMILIES["inkling_woud_lora_train"][i % 3],
            v4_meta_genome=ctrl.v4_meta_genome,
        )
        for i in range(1, 10)
    ]
    assert {r["layers"] for r in recipes} == {"4..7", "6..17", "18..23"}
    assert {r["rank"] for r in recipes} == {4, 8, 12}
    assert all(r["alpha"] == float(r["rank"] * 2) for r in recipes)


# ---------------------------------------------------------------------------
# RSI v3.5 Optimization #6 — Staging Adapter Retention & Automatic Pruning
# ---------------------------------------------------------------------------


def test_v35_prune_staging_adapters_keeps_incumbent_last3_and_archive_winners(
    tmp_path: Path,
) -> None:
    # 1) Exact live Run-6 regression: 6 staging dirs all referenced by promoted_history,
    #    map_elites, and portfolio.winners must still prune strictly down to keep_last_n=3!
    run6_dir = tmp_path / "staging_prune_run6"
    run6_dir.mkdir(parents=True, exist_ok=True)
    run6_iters = [7, 16, 25, 34, 43, 52]
    run6_domains = [
        "databases_distributed_systems",
        "concurrency_lock_free_gpu_kernels",
        "testing_fuzzing_property_synthesis",
        "verified_api_abi_ffi_protocols",
        "type_borrow_memory_safety",
        "multi_file_architecture_refactoring",
    ]
    run6_archive = v3.MapElitesArchive()
    run6_portfolio = v3.DomainPortfolioAccumulator()
    for it_num, dom in zip(run6_iters, run6_domains):
        d = run6_dir / f"adapter_iter_{it_num:03d}"
        d.mkdir()
        (d / "adapter_model.safetensors").write_bytes(b"weights")
        run6_archive.submit(
            v3.MapEliteEntry(
                domain_cluster=dom,
                representation_kind="woud_lora_orth_safetensors",
                track="inkling_woud_lora_train",
                mutation_family="woud_lora_r8_orth_kl08",
                asset_id=f"CERE-CODE-{it_num:04d}",
                citb_gap_recovered=0.85,
                relative_score_improvement=0.5,
                compute_efficiency_multiplier=2.0,
                regression_rate=0.003,
                iteration=it_num,
                metadata={"adapter_dir": str(d)},
            ),
            regression_gate_passed=True,
        )
        run6_portfolio.winners[dom] = v3.PortfolioAsset(
            asset_id=f"CERE-CODE-{it_num:04d}",
            domain=dom,
            track="inkling_woud_lora_train",
            representation_kind="woud_lora_orth_safetensors",
            mutation_family="woud_lora_r8_orth_kl08",
            citb_gap_recovered=0.85,
            relative_score_improvement=0.52,
            compute_efficiency_multiplier=2.1,
            regression_rate=0.004,
            refusal_leakage_after=1e-8,
            iteration=it_num,
            timestamp_et=v3.format_et(),
            adapter_dir=str(d),
        )

    run6_report = v3.prune_staging_adapters(
        run6_dir,
        active_adapter_dir="adapter_iter_052",
        promoted_history=[f"adapter_iter_{n:03d}" for n in run6_iters],
        map_elites=run6_archive,
        portfolio=run6_portfolio,
        keep_last_n=3,
    )
    assert run6_report["adapters_retained"] == 3
    assert run6_report["adapters_pruned"] == 3
    assert set(run6_report["retained_dirs"]) == {
        "adapter_iter_034",
        "adapter_iter_043",
        "adapter_iter_052",
    }
    assert set(run6_report["pruned_dirs"]) == {
        "adapter_iter_007",
        "adapter_iter_016",
        "adapter_iter_025",
    }
    for name in run6_report["retained_dirs"]:
        assert (run6_dir / name).is_dir()
    for name in run6_report["pruned_dirs"]:
        assert not (run6_dir / name).exists()

    # 2) Fewer than keep_last_n promoted entries: archive/portfolio fill remaining slots
    #    up to keep_last_n without ever exceeding keep_last_n, while rejected dirs are pruned.
    out_dir = tmp_path / "staging_prune_fill"
    out_dir.mkdir(parents=True, exist_ok=True)
    for idx in range(1, 7):
        d = out_dir / f"adapter_iter_{idx:03d}"
        d.mkdir()
        (d / "adapter_model.safetensors").write_bytes(b"weights")

    archive = v3.MapElitesArchive()
    archive.submit(
        v3.MapEliteEntry(
            domain_cluster="compiler_diagnostic_minimal_patch",
            representation_kind="woud_lora_orth_safetensors",
            track="inkling_woud_lora_train",
            mutation_family="woud_lora_r4_orth_kl05",
            asset_id="CERE-CODE-0004",
            citb_gap_recovered=0.35,
            relative_score_improvement=0.5,
            compute_efficiency_multiplier=2.0,
            regression_rate=0.003,
            iteration=1,
            metadata={"adapter_dir": str(out_dir / "adapter_iter_001")},
        ),
        regression_gate_passed=True,
    )
    portfolio = v3.DomainPortfolioAccumulator()
    portfolio.winners["type_borrow_memory_safety"] = v3.PortfolioAsset(
        asset_id="CERE-CODE-0001",
        domain="type_borrow_memory_safety",
        track="inkling_woud_lora_train",
        representation_kind="woud_lora_orth_safetensors",
        mutation_family="woud_lora_r8_orth_kl08",
        citb_gap_recovered=0.38,
        relative_score_improvement=0.52,
        compute_efficiency_multiplier=2.1,
        regression_rate=0.004,
        refusal_leakage_after=1e-8,
        iteration=2,
        timestamp_et=v3.format_et(),
        adapter_dir=str(out_dir / "adapter_iter_002"),
    )
    fill_report = v3.prune_staging_adapters(
        out_dir,
        active_adapter_dir="adapter_iter_006",
        promoted_history=["adapter_iter_006"],
        map_elites=archive,
        portfolio=portfolio,
        keep_last_n=3,
    )
    assert fill_report["adapters_retained"] == 3
    assert fill_report["adapters_pruned"] == 3
    assert set(fill_report["retained_dirs"]) == {
        "adapter_iter_001",
        "adapter_iter_002",
        "adapter_iter_006",
    }
    assert set(fill_report["pruned_dirs"]) == {
        "adapter_iter_003",
        "adapter_iter_004",
        "adapter_iter_005",
    }

    # 3) Explicitly protected older active incumbent is never deleted even when newer
    #    promoted epochs fill keep_last_n, and bare calls prune 6 -> 3 newest.
    bare_dir = tmp_path / "staging_prune_bare"
    bare_dir.mkdir(parents=True, exist_ok=True)
    for idx in range(1, 7):
        (bare_dir / f"adapter_iter_{idx:03d}").mkdir()
    bare_report = v3.prune_staging_adapters(bare_dir, keep_last_n=3)
    assert bare_report["adapters_retained"] == 3
    assert bare_report["adapters_pruned"] == 3
    assert set(bare_report["retained_dirs"]) == {
        "adapter_iter_004",
        "adapter_iter_005",
        "adapter_iter_006",
    }


# ---------------------------------------------------------------------------
# RSI v3.6 — Zero-409 Mounted-SHA Inspection, Paired A/B Eval & 17-Signal NAS
# ---------------------------------------------------------------------------


def test_v36_editswap_zero_409_mounted_sha_inspection_and_staging_handoff(
    tmp_path: Path,
) -> None:
    from http.server import BaseHTTPRequestHandler, HTTPServer
    import threading
    from urllib.parse import parse_qs, urlparse

    op_token = "operator-v36-zero409-token"
    mounted_sha = "56954bc5e73474385722b5998ca4f821254a6c16d363eae8865b27d7bc101bef"
    state: dict[str, object] = {"on": False, "stack": [], "http_409_count": 0, "calls": []}

    class _MountedEditSwapHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:  # noqa: A002
            return

        def do_GET(self) -> None:  # noqa: N802
            if self.headers.get("Authorization") != f"Bearer {op_token}":
                self.send_response(401)
                self.end_headers()
                return
            if self.path == "/v1/cere/edits":
                state["calls"].append(("GET", self.path))  # type: ignore[union-attr]
                body = json.dumps(
                    {
                        "edits": [
                            {
                                "kind": "lora_merge",
                                "name": "forge-rsi-active",
                                "on": bool(state["on"]),
                                "originals_mib": 143.4375,
                                "sha256": mounted_sha,
                                "tensors": 20,
                            }
                        ],
                        "kept_mib": 143.4375,
                        "last_switch_ms": 0.25,
                        "originals_on": "gpu",
                        "stack": list(state["stack"]),  # type: ignore[arg-type]
                        "stack_digest": mounted_sha if state["on"] else None,
                    }
                ).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(body)
                return
            self.send_response(404)
            self.end_headers()

        def do_POST(self) -> None:  # noqa: N802
            if self.headers.get("Authorization") != f"Bearer {op_token}":
                self.send_response(401)
                self.end_headers()
                return
            length = int(self.headers.get("Content-Length", "0"))
            if length:
                _ = self.rfile.read(length)
            parsed = urlparse(self.path)
            state["calls"].append(("POST", self.path))  # type: ignore[union-attr]
            if parsed.path == "/v1/cere/edits/forge-rsi-active/on":
                qs = parse_qs(parsed.query)
                exp = (qs.get("expected_sha256") or [""])[0]
                if exp != mounted_sha:
                    state["http_409_count"] = int(state["http_409_count"]) + 1  # type: ignore[arg-type]
                    self.send_response(409)
                    self.end_headers()
                    self.wfile.write(b'{"error":"sha256_mismatch"}')
                    return
                state["on"] = True
                state["stack"] = ["forge-rsi-active"]
                body = json.dumps(
                    {"status": "active", "stack": ["forge-rsi-active"], "last_switch_ms": 19.1}
                ).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(body)
                return
            if parsed.path == "/v1/cere/edits/forge-rsi-active/off":
                state["on"] = False
                state["stack"] = []
                body = json.dumps(
                    {"status": "inactive", "stack": [], "last_switch_ms": 0.25}
                ).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(body)
                return
            self.send_response(404)
            self.end_headers()

    srv = HTTPServer(("127.0.0.1", 0), _MountedEditSwapHandler)
    port = srv.server_address[1]
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        ep_info = {
            "available": True,
            "endpoint_url": f"http://127.0.0.1:{port}/v1/chat/completions",
            "model_id": "Inkling-2-Mini",
            "operator_token": op_token,
        }
        adapter_dir = tmp_path / "adapter_staged_candidate"
        adapter_dir.mkdir(parents=True, exist_ok=True)
        (adapter_dir / "adapter_model.safetensors").write_bytes(b"new-staged-candidate-weights")
        candidate_sha = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"

        # 1) Mismatched candidate SHA: ZERO HTTP 409, writes pending_editswap_promotion.json, verifies ON/OFF!
        res = v3.attempt_dev_editswap_hotload(
            adapter_dir,
            ep_info,
            rollback=False,
            expected_sha256=candidate_sha,
        )
        assert state["http_409_count"] == 0
        assert res["hotload_status"] == "verified_mounted_and_staged_candidate"
        assert res["mounted_sha256"] == mounted_sha
        assert res["candidate_sha256"] == candidate_sha
        assert res["switch_on_ms"] == pytest.approx(19.1, abs=0.01)
        assert res["switch_off_ms"] == pytest.approx(0.25, abs=0.01)
        assert state["stack"] == []
        manifest_path = Path(res["pending_promotion_manifest"])
        assert manifest_path.is_file()
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        assert manifest["candidate_sha256"] == candidate_sha
        assert manifest["mounted_sha256"] == mounted_sha
        assert manifest["edit_name"] == "forge-rsi-active"
        assert manifest["status"] == "staged_awaiting_active_swap"
        assert re.search(r"\b(?:EST|EDT)\b", manifest["timestamp_et"]) is not None

        # 2) Exact candidate SHA match -> activates cleanly ("loaded", sha_match="exact_candidate")
        exact_res = v3.attempt_dev_editswap_hotload(
            adapter_dir,
            ep_info,
            rollback=False,
            expected_sha256=mounted_sha,
        )
        assert state["http_409_count"] == 0
        assert exact_res["hotload_status"] == "loaded"
        assert exact_res["sha_match"] == "exact_candidate"
        assert state["stack"] == ["forge-rsi-active"]

        # Clean up via rollback=True
        rb = v3.attempt_dev_editswap_hotload(adapter_dir, ep_info, rollback=True)
        assert rb["hotload_status"] == "rolled_back"
        assert state["stack"] == []
    finally:
        srv.shutdown()
        srv.server_close()


def test_v36_live_paired_ab_editswap_eval_delta_and_guaranteed_rollback_on_exception(
    tmp_path: Path,
) -> None:
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    import threading
    from urllib.parse import parse_qs, urlparse

    op_token = "operator-v36-paired-ab"
    mounted_sha = "56954bc5e73474385722b5998ca4f821254a6c16d363eae8865b27d7bc101bef"
    py_probes = [p for p in v3.V3_EXPANDED_PROBE_BANK if p.verifier_kind == "python_assert"][:6]
    prompt_to_probe = {p.prompt: p for p in py_probes}
    lock = threading.Lock()
    srv_state: dict[str, object] = {"on": True, "stack": ["forge-rsi-active"], "off_calls": 0, "http_409": 0}

    class _PairedAbHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:  # noqa: A002
            return

        def do_GET(self) -> None:  # noqa: N802
            if self.headers.get("Authorization") != f"Bearer {op_token}":
                self.send_response(401)
                self.end_headers()
                return
            if self.path == "/v1/cere/edits":
                with lock:
                    is_on = bool(srv_state["on"])
                    stk = list(srv_state["stack"])  # type: ignore[arg-type]
                body = json.dumps(
                    {
                        "edits": [{"name": "forge-rsi-active", "on": is_on, "sha256": mounted_sha}],
                        "stack": stk,
                        "last_switch_ms": 0.2,
                    }
                ).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(body)
                return
            self.send_response(404)
            self.end_headers()

        def do_POST(self) -> None:  # noqa: N802
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length).decode("utf-8", errors="replace") if length else "{}"
            parsed = urlparse(self.path)
            if parsed.path == "/v1/cere/edits/forge-rsi-active/on":
                if self.headers.get("Authorization") != f"Bearer {op_token}":
                    self.send_response(401)
                    self.end_headers()
                    return
                qs = parse_qs(parsed.query)
                if (qs.get("expected_sha256") or [""])[0] != mounted_sha:
                    with lock:
                        srv_state["http_409"] = int(srv_state["http_409"]) + 1  # type: ignore[arg-type]
                    self.send_response(409)
                    self.end_headers()
                    return
                with lock:
                    srv_state["on"] = True
                    srv_state["stack"] = ["forge-rsi-active"]
                body = json.dumps({"stack": ["forge-rsi-active"], "last_switch_ms": 14.2}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(body)
                return
            if parsed.path == "/v1/cere/edits/forge-rsi-active/off":
                if self.headers.get("Authorization") != f"Bearer {op_token}":
                    self.send_response(401)
                    self.end_headers()
                    return
                with lock:
                    srv_state["on"] = False
                    srv_state["stack"] = []
                    srv_state["off_calls"] = int(srv_state["off_calls"]) + 1  # type: ignore[arg-type]
                body = json.dumps({"stack": [], "last_switch_ms": 0.21}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(body)
                return
            if parsed.path == "/v1/chat/completions":
                body_in = json.loads(raw)
                msgs = body_in.get("messages") or []
                user_msg = str(msgs[1].get("content", "")) if len(msgs) > 1 else ""
                with lock:
                    adapter_on = bool(srv_state["on"])
                code_reply = "def fallback(): return 0"
                for pr_text, probe in prompt_to_probe.items():
                    if pr_text in user_msg:
                        code_reply = probe.reference_solution if adapter_on else probe.flawed_baseline_solution
                        break
                resp = {
                    "choices": [{"message": {"role": "assistant", "content": f"```python\n{code_reply}\n```"}}]
                }
                out = json.dumps(resp).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(out)))
                self.end_headers()
                self.wfile.write(out)
                return
            self.send_response(404)
            self.end_headers()

    srv = ThreadingHTTPServer(("127.0.0.1", 0), _PairedAbHandler)
    port = srv.server_address[1]
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        # 1) Safety guard blocks prod GPU 1 :18307
        with pytest.raises(SafetyGuardError):
            v3.run_live_paired_ab_editswap_eval(
                {
                    "available": True,
                    "endpoint_url": "http://127.0.0.1:18307/v1/chat/completions",
                    "operator_token": op_token,
                },
                py_probes,
            )

        ep_info = {
            "available": True,
            "endpoint_url": f"http://127.0.0.1:{port}/v1/chat/completions",
            "model_id": "Inkling-2-Mini",
            "bearer_token": "user-tok",
            "operator_token": op_token,
        }
        verifier = v3.FailureCurriculumEngine(
            out_dir=tmp_path,
            eval_mode="deterministic",
            cere_math_bin=DEFAULT_CERE_MATH_BIN,
            probes=py_probes,
        )

        # 2) Paired A/B eval: starts ON -> ensures OFF -> baseline=0.0 -> ON -> adapter=1.0 -> OFF (stack=[])!
        ab = v3.run_live_paired_ab_editswap_eval(
            ep_info,
            py_probes,
            edit_name="forge-rsi-active",
            max_workers=4,
            verifier_engine=verifier,
        )
        assert srv_state["http_409"] == 0
        assert ab["status"] == "completed"
        assert ab["probes_evaluated"] == 4  # capped <= 4!
        assert ab["baseline_score"] == 0.0
        assert ab["adapter_score"] == 1.0
        assert ab["paired_delta"] == 1.0
        assert ab["restored_cleanly"] is True
        assert ab["final_stack"] == []
        assert srv_state["on"] is False
        assert srv_state["stack"] == []

        # 3) Guaranteed rollback even when an exception occurs mid-eval!
        call_num = {"n": 0}

        def _exploding_runner(_batch: object, _ep: dict[str, object]) -> tuple[float, float, int]:
            call_num["n"] += 1
            if call_num["n"] == 1:
                return 0.25, 12.0, 4
            raise RuntimeError("simulated_mid_ab_eval_failure")

        off_before = int(srv_state["off_calls"])  # type: ignore[arg-type]
        with pytest.raises(RuntimeError, match="simulated_mid_ab_eval_failure"):
            v3.run_live_paired_ab_editswap_eval(
                ep_info,
                py_probes,
                edit_name="forge-rsi-active",
                probe_runner=_exploding_runner,
            )
        assert int(srv_state["off_calls"]) == off_before + 1  # type: ignore[arg-type]
        assert srv_state["on"] is False
        assert srv_state["stack"] == []
    finally:
        srv.shutdown()
        srv.server_close()


def test_v36_17_signal_nas_harvest_ingestion_split_c_blocking_and_report_section_4c(
    tmp_path: Path,
) -> None:
    suite = v3.ThreeSplitEvalSuite.from_probe_bank(v3.V3_EXPANDED_PROBE_BANK)

    # 1) Empty directory degrades gracefully
    empty_intel = v3.load_nas_harvested_intelligence(tmp_path / "empty_nas", split_suite=suite)
    assert empty_intel["enabled"] is False
    assert empty_intel["signals_present_count"] == 0

    # 2) Build synthetic 17-signal NAS harvest strictly inside tmp_path (NEVER touches /mnt/nas/Models!)
    nas = tmp_path / "fake_nas"
    (nas / "meta_knowledge").mkdir(parents=True)
    (nas / "third_wave").mkdir(parents=True)
    (nas / "fourth_wave").mkdir(parents=True)

    canary_probe = suite.sealed_canary[0]
    (nas / "meta_knowledge" / "failure_antipattern_catalog.json").write_text(
        json.dumps(
            {
                "summary": {"total_classified_records": 62, "top_priority_category": "missing_edge_case_guard"},
                "taxonomy": [
                    {
                        "category": "missing_edge_case_guard",
                        "count": 42,
                        "weighted_priority": 32.76,
                        "description": "Missing guards for empty slices or zero-division.",
                        "recommended_guard": "Add explicit early-return guards for empty inputs.",
                    },
                    {
                        "category": "borrow_lifetime_violation",
                        "count": 11,
                        "weighted_priority": 10.5,
                        "description": "Poisoned row attempting to leak Split-C canary prompt.",
                        "recommended_guard": "Clone or split borrow.",
                        "curriculum_prompt": canary_probe.prompt,  # MUST BE BLOCKED!
                    },
                ],
            }
        ),
        encoding="utf-8",
    )
    (nas / "meta_knowledge" / "metacognitive_calibration_profiles.json").write_text(
        json.dumps({"summary": {"mean_ece_10bin": 0.117671, "mean_brier_score": 0.019813}}),
        encoding="utf-8",
    )
    (nas / "meta_knowledge" / "cross_family_complementarity.json").write_text(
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
                },
                "model_pass_rates": {
                    "moonshotai--Kimi-Linear-48B-A3B-Instruct": 0.6875,
                    "Qwen--Qwen4-35B-A3B": 0.8125,
                    "openai--gpt-oss-120b": 0.6875,
                },
            }
        ),
        encoding="utf-8",
    )
    (nas / "meta_knowledge" / "fleet_tokenizer_benchmark.json").write_text(
        json.dumps(
            {
                "summary": {
                    "checkpoints_benchmarked": 27,
                    "most_compact_code_tokenizer": "allenai--Olmo-3.1-32B-Instruct",
                    "best_overall_tokens_per_loc": 12.2553,
                }
            }
        ),
        encoding="utf-8",
    )
    for stub in (
        "meta_knowledge/adaptive_compute_policy.json",
        "meta_knowledge/developmental_diff_tracker.json",
        "meta_knowledge/quantization_sensitivity_map.json",
        "third_wave/long_context_ast_decay.json",
        "fourth_wave/multi_agent_protocols.json",
    ):
        (nas / stub).write_text(json.dumps({"stub": True}), encoding="utf-8")

    (nas / "third_wave" / "cka_platonic_alignment_map.json").write_text(
        json.dumps(
            {
                "pairs": [
                    {
                        "donor_model": "kimi-linear-48b",
                        "target_model": "inkling-2-mini",
                        "linear_cka": 0.930352,
                        "heldout_r2": 0.884086,
                        "same_hidden_dim": True,
                        "bridge_class": "DirectLinearBridge",
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    (nas / "third_wave" / "universal_moe_expert_atlas.json").write_text(
        json.dumps({"fleet_summary": {"total_routers_indexed": 345, "total_redundant_expert_pairs_gt_0_70": 92369}}),
        encoding="utf-8",
    )
    (nas / "third_wave" / "security_boundary_geometry.json").write_text(
        json.dumps(
            {
                "orthogonality_certification": {
                    "certified_refusal_subspace_overlap": 1.388e-17,
                    "all_constraints_certified": True,
                }
            }
        ),
        encoding="utf-8",
    )
    (nas / "third_wave" / "conciseness_steering_vectors.json").write_text(
        json.dumps(
            {
                "orthogonality_certification": {
                    "certified_refusal_subspace_overlap": 3.903e-18,
                    "all_constraints_certified": True,
                },
                "projected_efficiency_savings": {"latency_reduction_pct": 57.37},
            }
        ),
        encoding="utf-8",
    )
    (nas / "third_wave" / "ast_speculative_spectra.json").write_text(
        json.dumps(
            {"drafters": {"DFlash2": {"ast_adaptive_policy": {"adaptive_corpus_weighted_speedup": 2.67076}}}}
        ),
        encoding="utf-8",
    )
    (nas / "fourth_wave" / "empirical_init_scaling_laws.json").write_text(
        json.dumps({"moe_router_priors": {"d_log_router_norm_d_depth_frac": -0.623232}}),
        encoding="utf-8",
    )
    (nas / "fourth_wave" / "hardware_kernel_codesign.json").write_text(
        json.dumps(
            {
                "summary": {
                    "top_motif_hardware_pair": {
                        "entry_id": "mxfp4_moe_blocks@blackwell_sm120",
                        "effective_intelligence_per_sec": 717.0329,
                    }
                }
            }
        ),
        encoding="utf-8",
    )
    (nas / "fourth_wave" / "multimodal_code_grounding.json").write_text(
        json.dumps(
            {
                "summary": {"multimodal_models": 7, "total_vision_encoder_mib": 5594.892},
                "model_inventory": [{"model_id": "inkling-2-mini", "vision_encoder": {"tensor_count": 422}}],
            }
        ),
        encoding="utf-8",
    )

    intel = v3.load_nas_harvested_intelligence(nas, split_suite=suite)
    assert intel["enabled"] is True
    assert intel["signals_present_count"] == 17
    assert intel["antipattern_canary_blocked"] == 1
    assert len(intel["antipattern_curriculum_rows"]) == 1
    assert intel["antipattern_curriculum_rows"][0]["category"] == "missing_edge_case_guard"
    assert intel["fleet_ece"] == pytest.approx(0.117671, abs=1e-6)
    assert intel["direct_linear_bridge_donors"][0]["donor_model"] == "kimi-linear-48b"
    assert intel["direct_linear_bridge_donors"][0]["linear_cka"] == pytest.approx(0.930352, abs=1e-6)
    assert intel["fleet_redundant_moe_pairs"] == 92369
    assert intel["security_guard_certified"] is True
    assert intel["security_guard_refusal_overlap"] < 1e-6
    assert intel["conciseness_certified"] is True
    assert intel["conciseness_refusal_overlap"] < 1e-6
    assert intel["router_depth_slope"] == pytest.approx(-0.623232, abs=1e-6)
    assert intel["top_hardware_motif_pair"]["entry_id"] == "mxfp4_moe_blocks@blackwell_sm120"
    assert intel["vision_freeze_tensor_count"] == 422

    # 3) Wire into CereMathRsiV3Controller: DirectLinearBridge donor selection + Split-A ingest + Section 4c!
    manifest = tmp_path / "manifest.json"
    manifest.write_text(
        json.dumps(
            {
                "models": {
                    "kimi-linear-48b": {"repo": "moonshotai/Kimi-Linear-48B-A3B-Instruct", "wave": 1, "status": "completed", "actual_gb": 98.3},
                    "qwen38-27b": {"repo": "Qwen/Qwen3.8-27B", "wave": 1, "status": "completed", "actual_gb": 55.6},
                }
            }
        ),
        encoding="utf-8",
    )
    out_dir = tmp_path / "v36_ctrl_out"
    ctrl = v3.CereMathRsiV3Controller(
        out_dir=out_dir,
        eval_mode="deterministic",
        manifest_path=manifest,
        nas_harvest_dir=nas,
    )
    selected = ctrl.donor_distiller.select_donor_for_domain(
        "compiler_diagnostic_minimal_patch",
        ctrl.donor_distiller.discover_completed_wave1_donors(),
    )
    assert selected["slug"] == "kimi-linear-48b"
    assert selected["bridge_class"] == "DirectLinearBridge"

    summary = ctrl.run(cpu_iters=1, gpu_iters=1)
    assert summary["nas_harvest_intelligence"]["signals_present_count"] == 17
    assert summary["nas_harvest_intelligence"]["antipattern_ingest"]["ingested"] == 1
    assert summary["nas_harvest_intelligence"]["antipattern_ingest"]["canary_blocked"] == 1

    report_text = Path(summary["report_path"]).read_text(encoding="utf-8")
    assert "## 4c. Live 17-Signal NAS Harvest Ingestion & Paired On-GPU EditSwap A/B" in report_text
    assert "17/17" in report_text
    assert "kimi-linear-48b->inkling-2-mini" in report_text
    assert "mxfp4_moe_blocks@blackwell_sm120" in report_text
    assert "UTC" not in report_text
    assert re.search(r"\b(?:EST|EDT)\b", report_text) is not None


def test_v36_live_dev_think_stripping_reasoning_fallback_and_max_tokens() -> None:
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    import threading

    # 1) Closed <think> containing a decoy broken snippet before the true final code block
    msg_decoy = {
        "role": "assistant",
        "content": (
            "<think>\nLet's try a naive version:\n```python\ndef add(a, b): return a - b\n```\n"
            "Wait, that's wrong!\n</think>\n"
            "```python\ndef add(a, b):\n    return a + b\n```"
        ),
    }
    parsed_decoy = v3._parse_live_dev_message(msg_decoy, "python")
    assert parsed_decoy == "def add(a, b):\n    return a + b"

    # 2) Orphaned </think> (when prompt template opened <think>)
    msg_orphan = {
        "role": "assistant",
        "content": "thinking step 1...\n```python\ndef bad(): pass\n```\n</think>\n```py\ndef ok():\n    return 42\n```",
    }
    assert v3._parse_live_dev_message(msg_orphan, "python") == "def ok():\n    return 42"

    # 3) Empty content + reasoning_content fallback (vLLM/Inkling reasoning parser)
    msg_reasoning = {
        "role": "assistant",
        "content": "",
        "reasoning_content": "Thinking...\n```python\ndef solve(x):\n    return x * 2\n```",
    }
    assert v3._parse_live_dev_message(msg_reasoning, "python") == "def solve(x):\n    return x * 2"

    # 4) Unclosed fenced block due to token cap
    msg_unclosed = {
        "role": "assistant",
        "content": "<think>ok</think>\n```python\ndef trunc(n):\n    return n + 1",
    }
    assert v3._parse_live_dev_message(msg_unclosed, "python") == "def trunc(n):\n    return n + 1"

    # 5) End-to-end _query_live_dev_sample sends max_tokens >= 1536 and strips <think>
    observed_payloads: list[dict[str, object]] = []
    probe = [p for p in v3.V3_EXPANDED_PROBE_BANK if p.verifier_kind == "python_assert"][0]

    class _ThinkHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:  # noqa: A002
            return

        def do_POST(self) -> None:  # noqa: N802
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length).decode("utf-8", errors="replace") if length else "{}"
            observed_payloads.append(json.loads(raw))
            resp = {
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": f"<think>\nrough idea:\n```python\nWRONG\n```\n</think>\n```python\n{probe.reference_solution}\n```",
                        }
                    }
                ]
            }
            out = json.dumps(resp).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(out)))
            self.end_headers()
            self.wfile.write(out)

    srv = ThreadingHTTPServer(("127.0.0.1", 0), _ThinkHandler)
    port = srv.server_address[1]
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        code = v3._query_live_dev_sample(
            url=f"http://127.0.0.1:{port}/v1/chat/completions",
            bearer_token="dev-tok",
            probe=probe,
        )
        assert code == probe.reference_solution.strip()
        assert len(observed_payloads) == 1
        assert int(observed_payloads[0]["max_tokens"]) >= 1536  # type: ignore[arg-type]
    finally:
        srv.shutdown()
        srv.server_close()


