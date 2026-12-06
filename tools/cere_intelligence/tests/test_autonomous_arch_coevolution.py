"""Isolated unit and end-to-end tests for Keystone #2 Autonomous Arch Co-Evolution.

Strictly tmp_path-isolated: never reads/writes `/mnt/nas/Models`, never touches
production GPU 1 (`:18307`), and never mutates live telemetry baselines.
"""

from __future__ import annotations

import json
import sys
import time
import types
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from tools.cere_intelligence.autonomous_arch_coevolution import (
    ArchFalsificationLedger,
    ArchGenome,
    EvalResult,
    LEDGER_FILENAME,
    MANIFEST_FILENAME,
    QUEUE_FILENAME,
    REPORT_FILENAME,
    SUMMARY_FILENAME,
    VERDICT_FALSIFIED_BASELINE,
    VERDICT_FALSIFIED_STAGE_A,
    VERDICT_FALSIFIED_STAGE_B,
    VERDICT_PROMOTED_STAGE_B,
    default_incumbent_genome,
    emit_system2_to_system1_queue,
    evaluate_genome_gpu0_pytorch,
    evaluate_genome_numpy_micro,
    main,
    propose_single_factor_mutations,
    run_two_stage_coevolution,
    sha256_file,
)
from tools.cere_intelligence.cere_rsi_master_orchestrator import (
    evaluate_and_promote_verified_assets,
)


def _write_json(path: Path, payload: Any) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return path


def test_arch_genome_signature_determinism_validation_and_hamming_distance() -> None:
    g1 = default_incumbent_genome()
    g2 = ArchGenome.from_dict(g1.to_dict())

    assert g1.qk_norm is True
    assert g1 == g2
    assert g1.genome_signature_sha256() == g2.genome_signature_sha256()
    assert len(g1.genome_signature_sha256()) == 64
    assert g1.hamming_distance(g2) == 0

    g_mut1 = replace(g1, attention_motif="kda")
    g_mut2 = replace(g1, attention_motif="kda", looped_passes=2)
    assert g1.hamming_distance(g_mut1) == 1
    assert g1.hamming_distance(g_mut2) == 2
    assert g_mut1.genome_signature_sha256() != g1.genome_signature_sha256()

    # Tuple normalization & invalid field rejection
    g_eng = ArchGenome(engram_layers=(4, 1), engram_buckets=2048, engram_dropout=0.2, engram_conv=True)
    assert g_eng.engram_layers == (1, 4)

    with pytest.raises(ValueError):
        ArchGenome(attention_motif="invalid_motif")
    with pytest.raises(ValueError):
        ArchGenome(engram_buckets=123)
    with pytest.raises(ValueError):
        ArchGenome(init_regime="random_noise")


def test_preseeded_falsification_ledger_contains_h1_and_h5_and_persists(tmp_path: Path) -> None:
    inc = default_incumbent_genome()
    ledger_path = tmp_path / LEDGER_FILENAME
    ledger = ArchFalsificationLedger(ledger_path, preseed=True, incumbent=inc)

    h1 = replace(inc, init_regime="depth_slope")
    h5 = replace(inc, engram_layers=(1, 4))
    assert ledger.is_falsified(h1)
    assert ledger.is_falsified(h5)

    h1_entry = ledger.get(h1)
    h5_entry = ledger.get(h5)
    assert h1_entry is not None and h1_entry["delta_nats"] == pytest.approx(0.0142)
    assert h1_entry["verdict"] == VERDICT_FALSIFIED_BASELINE
    assert h5_entry is not None and h5_entry["delta_nats"] == pytest.approx(0.1173)
    assert h5_entry["verdict"] == VERDICT_FALSIFIED_BASELINE

    ledger.save(ledger_path)
    reloaded = ArchFalsificationLedger(ledger_path, preseed=False)
    assert reloaded.is_falsified(h1)
    assert reloaded.is_falsified(h5)
    assert len(reloaded) == len(ledger)


def test_propose_single_factor_mutations_enforces_hamming_one_and_skips_falsified(
    tmp_path: Path,
) -> None:
    inc = default_incumbent_genome()
    ledger = ArchFalsificationLedger(tmp_path / LEDGER_FILENAME, preseed=True, incumbent=inc)

    # Also falsify attention_motif='gqa' explicitly
    extra_falsified = replace(inc, attention_motif="gqa")
    ledger.record_falsification(
        genome=extra_falsified,
        verdict=VERDICT_FALSIFIED_STAGE_A,
        reason="synthetic_regression",
        delta_nats=0.02,
    )

    proposals = propose_single_factor_mutations(inc, ledger)
    assert len(proposals) > 0

    h1_sig = replace(inc, init_regime="depth_slope").genome_signature_sha256()
    h5_sig = replace(inc, engram_layers=(1, 4)).genome_signature_sha256()
    extra_sig = extra_falsified.genome_signature_sha256()

    proposed_sigs: set[str] = set()
    for p in proposals:
        assert p.hamming_distance == 1
        assert inc.hamming_distance(p.child_genome) == 1
        assert p.child_signature_sha256 not in {h1_sig, h5_sig, extra_sig}
        assert not ledger.is_falsified(p.child_genome)
        proposed_sigs.add(p.child_signature_sha256)

    assert len(proposed_sigs) == len(proposals)


def test_stage_a_prunes_regressing_mutations_into_falsification_ledger(tmp_path: Path) -> None:
    inc = default_incumbent_genome()
    out_dir = tmp_path / "coev_stage_a_prune"
    stage_b_seen: list[int] = []

    def fake_eval(genome: ArchGenome, seed: int) -> EvalResult:
        if seed != 42:
            stage_b_seen.append(seed)
        if genome == inc:
            return EvalResult(seed=seed, backend="mock", val_loss_nats=2.0, train_loss_nats=2.1, max_grad_norm=1.2, has_nan=False, steps=4, elapsed_sec=0.01)
        # Every candidate regresses or barely moves (+0.01 or -0.002 > -0.005)
        delta = -0.002 if genome.attention_motif == "kda" else 0.015
        return EvalResult(
            seed=seed,
            backend="mock",
            val_loss_nats=2.0 + delta,
            train_loss_nats=2.1,
            max_grad_norm=1.5,
            has_nan=False,
            steps=4,
            elapsed_sec=0.01,
        )

    summary = run_two_stage_coevolution(
        out_dir=out_dir,
        nas_dir=tmp_path / "nas",
        incumbent=inc,
        evaluator=fake_eval,
        allowed_fields=("attention_motif", "looped_passes"),
    )

    assert summary["stage_a_pruned_count"] == 4
    assert summary["stage_a_advanced_count"] == 0
    assert summary["stage_b_promoted_count"] == 0
    assert summary["incumbent_updated"] is False

    # Confirm pruned candidates were archived in arch_falsification_ledger.json with FALSIFIED_STAGE_A
    ledger = ArchFalsificationLedger(out_dir / LEDGER_FILENAME, preseed=False)
    for motif in ("gqa", "gdn", "kda"):
        entry = ledger.get(replace(inc, attention_motif=motif))
        assert entry is not None
        assert entry["verdict"] == VERDICT_FALSIFIED_STAGE_A


def test_stage_a_prunes_unstable_grad_norm_and_nan_mutations(tmp_path: Path) -> None:
    inc = default_incumbent_genome()
    out_dir = tmp_path / "coev_unstable"

    def unstable_eval(genome: ArchGenome, seed: int) -> EvalResult:
        if genome == inc:
            return EvalResult(seed=seed, backend="mock", val_loss_nats=2.0, train_loss_nats=2.1, max_grad_norm=1.0, has_nan=False, steps=4, elapsed_sec=0.01)
        if genome.attention_motif == "gdn":
            # Huge loss improvement, BUT gradient explosion (> 100.0) -> MUST be pruned!
            return EvalResult(seed=seed, backend="mock", val_loss_nats=1.5, train_loss_nats=1.6, max_grad_norm=142.5, has_nan=False, steps=4, elapsed_sec=0.01)
        if genome.attention_motif == "kda":
            # NaN gradient/loss -> MUST be pruned!
            return EvalResult(seed=seed, backend="mock", val_loss_nats=float("nan"), train_loss_nats=float("nan"), max_grad_norm=float("nan"), has_nan=True, steps=4, elapsed_sec=0.01)
        return EvalResult(seed=seed, backend="mock", val_loss_nats=2.05, train_loss_nats=2.1, max_grad_norm=1.1, has_nan=False, steps=4, elapsed_sec=0.01)

    summary = run_two_stage_coevolution(
        out_dir=out_dir,
        nas_dir=tmp_path / "nas",
        incumbent=inc,
        evaluator=unstable_eval,
        allowed_fields=("attention_motif",),
    )

    assert summary["stage_a_pruned_count"] == 3
    assert summary["stage_a_advanced_count"] == 0
    ledger = ArchFalsificationLedger(out_dir / LEDGER_FILENAME, preseed=False)
    gdn_entry = ledger.get(replace(inc, attention_motif="gdn"))
    kda_entry = ledger.get(replace(inc, attention_motif="kda"))
    assert gdn_entry is not None and gdn_entry["verdict"] == VERDICT_FALSIFIED_STAGE_A
    assert "grad_norm" in gdn_entry["reason"]
    assert kda_entry is not None and kda_entry["verdict"] == VERDICT_FALSIFIED_STAGE_A
    assert "nan" in kda_entry["reason"].lower()


def test_stage_b_rejects_partial_wins_low_cohen_d_and_small_mean_delta(tmp_path: Path) -> None:
    inc = default_incumbent_genome()
    out_dir = tmp_path / "coev_stage_b_reject"

    # 3 candidates advance Stage A (seed=42 delta <= -0.005), each failing a distinct Stage B gate:
    # - gqa: only 2/3 wins (seed 2026 loses)
    # - gdn: 3/3 wins & mean_delta <= -0.01, but high variance -> cohen_d < 1.5
    # - kda: 3/3 wins & high cohen_d, but mean_delta = -0.007 > -0.01
    deltas_by_motif: dict[str, dict[int, float]] = {
        "gqa": {42: -0.05, 1337: -0.04, 2026: +0.02},      # 2/3 wins -> REJECT
        "gdn": {42: -0.10, 1337: -0.001, 2026: -0.001},    # mean=-0.034, sd=0.057, d=0.59 < 1.5 -> REJECT
        "kda": {42: -0.007, 1337: -0.007, 2026: -0.007},   # mean=-0.007 > -0.01 -> REJECT
    }

    def stage_b_trap_eval(genome: ArchGenome, seed: int) -> EvalResult:
        base = 2.0
        if genome == inc:
            return EvalResult(seed=seed, backend="mock", val_loss_nats=base, train_loss_nats=2.1, max_grad_norm=1.1, has_nan=False, steps=4, elapsed_sec=0.01)
        d = deltas_by_motif[genome.attention_motif][seed]
        return EvalResult(seed=seed, backend="mock", val_loss_nats=base + d, train_loss_nats=2.1, max_grad_norm=1.2, has_nan=False, steps=4, elapsed_sec=0.01)

    summary = run_two_stage_coevolution(
        out_dir=out_dir,
        nas_dir=tmp_path / "nas",
        incumbent=inc,
        evaluator=stage_b_trap_eval,
        allowed_fields=("attention_motif",),
    )

    assert summary["stage_a_advanced_count"] == 3
    assert summary["stage_b_promoted_count"] == 0
    assert summary["stage_b_rejected_count"] == 3
    assert summary["incumbent_updated"] is False
    assert summary["promoted_records"] == []

    ledger = ArchFalsificationLedger(out_dir / LEDGER_FILENAME, preseed=False)
    for motif in ("gqa", "gdn", "kda"):
        entry = ledger.get(replace(inc, attention_motif=motif))
        assert entry is not None
        assert entry["verdict"] == VERDICT_FALSIFIED_STAGE_B


def test_stage_b_promotes_on_3_of_3_wins_cohen_d_ge_1_5_and_emits_receipt_and_cere_arch_asset(
    tmp_path: Path,
) -> None:
    inc = default_incumbent_genome()
    out_dir = tmp_path / "coev_promote"

    def winning_eval(genome: ArchGenome, seed: int) -> EvalResult:
        base = 2.50
        if genome == inc:
            return EvalResult(seed=seed, backend="mock", val_loss_nats=base, train_loss_nats=2.6, max_grad_norm=1.2, has_nan=False, steps=4, elapsed_sec=0.01)
        if genome.attention_motif == "kda":
            # Consistent strong improvement across all 3 seeds: mean=-0.08, cohen_d > 10
            seed_delta = {42: -0.075, 1337: -0.082, 2026: -0.083}[seed]
            return EvalResult(seed=seed, backend="mock", val_loss_nats=base + seed_delta, train_loss_nats=2.4, max_grad_norm=1.5, has_nan=False, steps=4, elapsed_sec=0.01)
        return EvalResult(seed=seed, backend="mock", val_loss_nats=base + 0.03, train_loss_nats=2.6, max_grad_norm=1.3, has_nan=False, steps=4, elapsed_sec=0.01)

    summary = run_two_stage_coevolution(
        out_dir=out_dir,
        nas_dir=tmp_path / "nas",
        incumbent=inc,
        evaluator=winning_eval,
        allowed_fields=("attention_motif",),
    )

    assert summary["stage_b_promoted_count"] == 1
    assert summary["incumbent_updated"] is True
    expected_new_inc = replace(inc, attention_motif="kda")
    assert summary["incumbent_after_signature_sha256"] == expected_new_inc.genome_signature_sha256()

    assert len(summary["promoted_records"]) == 1
    rec_meta = summary["promoted_records"][0]
    assert rec_meta["wins"] == 3
    assert rec_meta["mean_delta_nats"] <= -0.01
    assert rec_meta["cohen_d"] >= 1.5

    receipt_path = Path(rec_meta["receipt_path"])
    asset_path = Path(rec_meta["asset_path"])
    assert receipt_path.is_file()
    assert asset_path.is_file()

    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    assert receipt["verdict"] == VERDICT_PROMOTED_STAGE_B
    assert len(receipt["receipt_sha256"]) == 64
    assert receipt["wins"] == 3
    assert receipt["hamming_distance"] == 1

    asset = json.loads(asset_path.read_text(encoding="utf-8"))
    assert asset["pillar"] == "CERE-ARCH"
    assert asset["library"] == "architectural"
    assert asset["extraction_level"] == "l6_expert_group"
    assert asset["status"] == "validated"
    val = asset["validation"]
    for gate in (
        "causal_evidence",
        "held_out_accuracy",
        "regression_testing",
        "compute_cost",
        "safety_evaluation",
    ):
        assert val[gate] == "passed"
    assert any(d == f"sha256:{receipt['receipt_sha256']}" for d in val["evidence_digests"])


def test_promoted_cere_arch_asset_passes_master_orchestrator_promotion_evaluator(
    tmp_path: Path,
) -> None:
    inc = default_incumbent_genome()
    out_dir = tmp_path / "coev_master_compat"

    def winning_eval(genome: ArchGenome, seed: int) -> EvalResult:
        if genome == inc:
            return EvalResult(seed=seed, backend="mock", val_loss_nats=2.2, train_loss_nats=2.3, max_grad_norm=1.0, has_nan=False, steps=4, elapsed_sec=0.01)
        if genome.looped_passes == 2:
            d = {42: -0.06, 1337: -0.062, 2026: -0.058}[seed]
            return EvalResult(seed=seed, backend="mock", val_loss_nats=2.2 + d, train_loss_nats=2.2, max_grad_norm=1.4, has_nan=False, steps=4, elapsed_sec=0.01)
        return EvalResult(seed=seed, backend="mock", val_loss_nats=2.25, train_loss_nats=2.3, max_grad_norm=1.0, has_nan=False, steps=4, elapsed_sec=0.01)

    summary = run_two_stage_coevolution(
        out_dir=out_dir,
        nas_dir=tmp_path / "nas",
        incumbent=inc,
        evaluator=winning_eval,
        allowed_fields=("looped_passes",),
    )
    asset = json.loads(Path(summary["promoted_records"][0]["asset_path"]).read_text(encoding="utf-8"))

    promo = evaluate_and_promote_verified_assets(
        candidates=[asset],
        registry_dir=tmp_path / "registry",
        reviewer_key_id="cere-rsi-master-auditor",
        allow_promote=False,
    )
    assert promo["eligible"] == 1
    assert promo["blocked"] == 0
    assert promo["decisions"][0]["action"] == "eligible_dry_run"


def test_system2_to_system1_queue_ingests_synthesized_mcp_tools_and_ranks_l6_l4(
    tmp_path: Path,
) -> None:
    nas_dir = tmp_path / "nas"
    out_dir = tmp_path / "out_queue"
    _write_json(
        nas_dir / "autonomous_capability_synthesis" / "synthesized_mcp_tools.json",
        {
            "tools": [
                {
                    "name": "solve_modular_diophantine",
                    "domain": "number_theory",
                    "frequency": 24,
                    "pass_rate": 0.96,
                    "avg_tool_tokens": 320,
                    "verified": True,
                },
                {
                    "name": "check_rust_lifetime_alias",
                    "domain": "rust_systems",
                    "frequency": 4,
                    "pass_rate": 0.90,
                    "avg_tool_tokens": 180,
                    "verified": True,
                },
                {
                    "name": "unverified_hallucinated_tool",
                    "domain": "general",
                    "frequency": 99,
                    "pass_rate": 0.1,
                    "verified": False,
                },
            ]
        },
    )

    queue = emit_system2_to_system1_queue(nas_dir=nas_dir, out_dir=out_dir)
    assert queue["source_present"] is True
    assert queue["queued_targets_count"] == 2
    assert queue["l6_target_count"] == 1
    assert queue["l4_target_count"] == 1
    assert queue["targets"][0]["tool_name"] == "solve_modular_diophantine"
    assert queue["targets"][0]["target_level"] == "L6"
    assert queue["targets"][0]["extraction_level"] == "l6_expert_group"
    assert queue["targets"][1]["tool_name"] == "check_rust_lifetime_alias"
    assert queue["targets"][1]["target_level"] == "L4"
    assert queue["targets"][1]["extraction_level"] == "l4_learned_behavior"
    assert (out_dir / QUEUE_FILENAME).is_file()


def test_system2_to_system1_queue_handles_missing_file_gracefully(tmp_path: Path) -> None:
    queue = emit_system2_to_system1_queue(
        nas_dir=tmp_path / "nonexistent_nas",
        out_dir=tmp_path / "out_empty_queue",
    )
    assert queue["source_present"] is False
    assert queue["queued_targets_count"] == 0
    assert queue["targets"] == []
    assert (tmp_path / "out_empty_queue" / QUEUE_FILENAME).is_file()


def test_numpy_micro_backend_fast_deterministic_single_epoch_eval() -> None:
    inc = default_incumbent_genome()
    t0 = time.perf_counter()
    r1 = evaluate_genome_numpy_micro(inc, seed=42)
    r2 = evaluate_genome_numpy_micro(inc, seed=42)
    elapsed = time.perf_counter() - t0

    assert elapsed < 3.0
    assert r1.val_loss_nats == pytest.approx(r2.val_loss_nats, abs=1e-12)
    assert r1.max_grad_norm == pytest.approx(r2.max_grad_norm, abs=1e-12)
    assert r1.is_stable()
    assert r1.backend == "numpy_micro"


def test_gpu0_pytorch_backend_gracefully_errors_when_cuda_unavailable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_torch = types.ModuleType("torch")
    fake_cuda = types.SimpleNamespace(is_available=lambda: False)
    fake_nn = types.ModuleType("torch.nn")
    fake_nn_func = types.ModuleType("torch.nn.functional")
    fake_torch.cuda = fake_cuda  # type: ignore[attr-defined]
    fake_torch.nn = fake_nn  # type: ignore[attr-defined]

    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "torch.nn", fake_nn)
    monkeypatch.setitem(sys.modules, "torch.nn.functional", fake_nn_func)

    with pytest.raises(RuntimeError, match="CUDA"):
        evaluate_genome_gpu0_pytorch(default_incumbent_genome(), seed=42)


def test_cli_end_to_end_emits_all_artifacts_et_only_report_and_sha256_manifest(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    nas_dir = tmp_path / "nas"
    out_dir = tmp_path / "cli_out"
    _write_json(
        nas_dir / "autonomous_capability_synthesis" / "synthesized_mcp_tools.json",
        {
            "tools": [
                {
                    "name": "z3_bitvector_overflow_verifier",
                    "domain": "formal_verification",
                    "frequency": 15,
                    "pass_rate": 1.0,
                    "verified": True,
                }
            ]
        },
    )

    t0 = time.perf_counter()
    rc = main(
        [
            "--out-dir",
            str(out_dir),
            "--nas-dir",
            str(nas_dir),
            "--backend",
            "numpy_micro",
            "--json",
        ]
    )
    elapsed = time.perf_counter() - t0
    assert rc == 0
    assert elapsed < 3.0

    stdout_manifest = json.loads(capsys.readouterr().out)
    assert stdout_manifest["schema"] == "cere.arch_coevolution.manifest/v1"

    for fname in (
        SUMMARY_FILENAME,
        LEDGER_FILENAME,
        QUEUE_FILENAME,
        REPORT_FILENAME,
        MANIFEST_FILENAME,
    ):
        assert (out_dir / fname).is_file(), f"Missing artifact {fname}"

    report_md = (out_dir / REPORT_FILENAME).read_text(encoding="utf-8")
    assert "UTC" not in report_md
    assert "Generated (ET):" in report_md
    assert "Autonomous Architecture & Memory Co-Evolution Report" in report_md
    assert "z3_bitvector_overflow_verifier" in report_md

    manifest = json.loads((out_dir / MANIFEST_FILENAME).read_text(encoding="utf-8"))
    assert len(manifest["artifacts"]) >= 4
    for _rel_name, meta in manifest["artifacts"].items():
        fpath = Path(meta["path"])
        assert fpath.is_file()
        assert meta["size_bytes"] == fpath.stat().st_size
        assert meta["sha256"] == sha256_file(fpath)
        assert len(meta["sha256"]) == 64
