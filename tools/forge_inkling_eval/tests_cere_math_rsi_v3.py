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
