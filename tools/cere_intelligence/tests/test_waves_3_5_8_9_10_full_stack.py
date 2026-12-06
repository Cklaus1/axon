#!/usr/bin/env python3
"""Comprehensive full-stack pytest suite for Waves 3, 5, 8, 9 & 10 (Cklaus1/axon#115)."""

from __future__ import annotations

import asyncio
import datetime as dt
import hashlib
import json
import math
import mmap
import subprocess
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import numpy as np
import pytest

from tools.cere_intelligence.arch_coevolution_v2_modules import (
    TORCH_AVAILABLE,
    CereArchV2Model,
    HyperConnectionsHead,
    IndexerKVCompressor,
    StaticTid2EidRouter,
    build_cere_1_5b_v1_config,
    build_cere_mini_500m_draft_config,
    build_kda_attention_schedule,
    build_micro_test_config,
    evaluate_context_extrapolation,
    run_algorithmic_probe_suite,
)
from tools.cere_intelligence.formal_self_play_verifier import (
    FormalClaimSpec,
    ProverFalsifierSelfPlayEngine,
    RationalInterval,
    SMTIntervalOracle,
    T7_40_DOMAINS,
    T7_40ProceduralBench,
    generate_proof_bundle,
    reference_t7_40_solver,
    run_adversarial_refusal_probe_suite,
    run_property_fuzz_harness,
    run_rust_miri_ub_check,
    verify_lean4_proof,
    verify_proof_bundle,
)
from tools.cere_intelligence.nas_frontier_miner_v2 import (
    NasDownloadManifestWatcher,
    RouterModularityRecord,
    SafeTensorsPreadReader,
    aggregate_router_modularity_atlas,
    compute_weight_diff_profile,
    estimate_marchenko_pastur_alpha_hat,
    inspect_safetensors_tid2eid,
    profile_latent_moe_compression,
    stream_safetensors_spectral_alpha,
    write_minimal_safetensors,
)
from tools.cere_intelligence.rsi_level7_governor_and_federation import (
    EXPECTED_PERF_BASELINE_SHA256,
    AuditToPyTorchFalsificationGenerator,
    CanaryRolloutGate,
    ColabFirstComputeRouter,
    CostOfIntelligenceTracker,
    DailyBudgetGovernor,
    FederatedEvoIntakeVerifier,
    FleetBlackoutPolicyEngine,
    GenerationalCollapseMonitor,
    InstitutionalMemoryUpdater,
    Level7CompoundingAuditor,
    Level7CycleEvidence,
    ScaffoldInternalizationTrigger,
    ShadowTrafficScorer,
    SpotVMReaperGovernor,
    VoILeverRouter,
)

ET_ZONE = ZoneInfo("America/New_York")


# ===========================================================================
# WAVE 3: Architecture Co-Evolution v2 Modules
# ===========================================================================


class TestWave3ArchCoevolutionV2:
    @pytest.mark.parametrize("ratio,expected_kda,expected_full", [
        ("1:1", 4, 4),
        ("3:1", 6, 2),
        ("5:1", 6, 2),
        ("7:1", 7, 1),
    ])
    def test_kda_ratio_builder_all_supported(self, ratio: str, expected_kda: int, expected_full: int) -> None:
        sched = build_kda_attention_schedule(8, ratio=ratio)
        assert len(sched) == 8
        assert sched[-1] == "full_attn"
        assert sched.count("kda") == expected_kda
        assert sched.count("full_attn") == expected_full

    def test_kda_ratio_builder_rejects_invalid(self) -> None:
        with pytest.raises(ValueError):
            build_kda_attention_schedule(8, ratio="2:1")
        with pytest.raises(ValueError):
            build_kda_attention_schedule(0, ratio="3:1")

    def test_cere_1_5b_and_mini_500m_configs(self) -> None:
        c15 = build_cere_1_5b_v1_config(kda_ratio="3:1")
        c500 = build_cere_mini_500m_draft_config(kda_ratio="3:1")

        assert c15.model_name == "CERE-1.5B-v1"
        assert c500.model_name == "CERE-Mini-500M"
        assert c15.vocab_size == c500.vocab_size == 65536
        assert c15.role == "primary"
        assert c500.role == "speculative_draft"

        p15 = c15.estimated_param_count()
        p500 = c500.estimated_param_count()
        assert 1_100_000_000 <= p15 <= 2_100_000_000
        assert 300_000_000 <= p500 <= 750_000_000
        assert p500 < p15

        d15 = c15.to_dict()
        assert "UTC" not in d15["generated_at_et"]
        assert len(d15["config_sha256"]) == 64

    @pytest.mark.skipif(not TORCH_AVAILABLE, reason="PyTorch required for neural module forward/backward tests")
    def test_static_tid2eid_router_forward_backward(self) -> None:
        import torch

        torch.manual_seed(42)
        router = StaticTid2EidRouter(vocab_size=64, d_model=16, num_experts=4, top_k=2, expert_hidden_dim=24)
        custom_table = [i % 4 for i in range(64)]
        router.load_tid2eid_table(custom_table)
        assert router.export_tid2eid_table() == custom_table

        x = torch.randn(2, 12, 16, requires_grad=True)
        tids = torch.randint(0, 64, (2, 12))
        out, stats = router(x, tids, return_router_stats=True)
        assert out.shape == (2, 12, 16)
        assert 0.0 <= stats["static_top1_agreement"] <= 1.0
        assert stats["static_top1_agreement"] > 0.7  # strong static routing anchor

        loss = out.pow(2).mean()
        loss.backward()
        assert x.grad is not None and torch.isfinite(x.grad).all()
        assert router.residual_gate.weight.grad is not None
        assert router.residual_alpha.grad is not None
        assert float(router.residual_gate.weight.grad.abs().sum().item()) > 0.0

    @pytest.mark.skipif(not TORCH_AVAILABLE, reason="PyTorch required for neural module forward/backward tests")
    def test_hyper_connections_head_forward_backward(self) -> None:
        import torch

        torch.manual_seed(7)
        hc = HyperConnectionsHead(d_model=16, num_streams=4)
        x = torch.randn(2, 10, 16, requires_grad=True)
        streams = hc.expand_streams(x)
        assert streams.shape == (2, 10, 4, 16)

        sublayer = torch.nn.Linear(16, 16)
        out_streams = hc(streams, sublayer)
        assert out_streams.shape == (2, 10, 4, 16)
        collapsed = hc.collapse_streams(out_streams)
        assert collapsed.shape == (2, 10, 16)

        loss = collapsed.pow(2).mean()
        loss.backward()
        assert x.grad is not None and torch.isfinite(x.grad).all()
        assert hc.hc_head_base.grad is not None and float(hc.hc_head_base.grad.abs().sum()) > 0
        assert hc.hc_head_fn.weight.grad is not None
        assert hc.hc_head_scale.grad is not None

    @pytest.mark.skipif(not TORCH_AVAILABLE, reason="PyTorch required for neural module forward/backward tests")
    def test_indexer_kv_compressor_forward_backward_and_extrapolation(self) -> None:
        import torch

        torch.manual_seed(9)
        comp = IndexerKVCompressor(kv_dim=32, compressed_dim=8, max_positions=64)
        assert comp.compression_ratio == pytest.approx(8.0)

        # Test beyond max_positions to verify APE interpolation
        kv_in = torch.randn(2, 96, 32, requires_grad=True)
        k, v, latent = comp(kv_in)
        assert latent.shape == (2, 96, 8)
        assert k.shape == (2, 96, 32)
        assert v.shape == (2, 96, 32)

        loss = (k.pow(2).mean() + v.pow(2).mean())
        loss.backward()
        assert kv_in.grad is not None and torch.isfinite(kv_in.grad).all()
        assert comp.ape.grad is not None and float(comp.ape.grad.abs().sum()) > 0
        assert comp.wgate.weight.grad is not None and float(comp.wgate.weight.grad.abs().sum()) > 0
        assert comp.wkv.weight.grad is not None and float(comp.wkv.weight.grad.abs().sum()) > 0

    @pytest.mark.skipif(not TORCH_AVAILABLE, reason="PyTorch required for full model test")
    def test_full_cere_arch_v2_model_and_context_extrapolation_512_2048_4096(self) -> None:
        import torch

        torch.manual_seed(42)
        cfg = build_micro_test_config(kda_ratio="3:1", vocab_size=64, d_model=16, num_layers=4, num_heads=4, num_kv_heads=2, max_seq_len=512)
        model = CereArchV2Model(cfg)

        # Forward + backward pass
        tids = torch.randint(0, 64, (2, 24))
        logits, loss = model(tids[:, :-1], targets=tids[:, 1:])
        assert logits.shape == (2, 23, 64)
        assert loss is not None and torch.isfinite(loss)
        loss.backward()
        grad_norms = [float(p.grad.norm().item()) for p in model.parameters() if p.grad is not None]
        assert len(grad_norms) > 10
        assert all(math.isfinite(g) for g in grad_norms)

        # Context extrapolation across 512 -> 2048 -> 4096!
        extrap = evaluate_context_extrapolation(model, lengths=(512, 2048, 4096), device="cpu")
        assert extrap.lengths == [512, 2048, 4096]
        assert len(extrap.metrics) == 3
        assert all(m.finite for m in extrap.metrics)
        assert extrap.stable is True
        assert "UTC" not in extrap.timestamp_et

    def test_algorithmic_probe_suite(self) -> None:
        report = run_algorithmic_probe_suite(model_name="reference_oracle", seed=42, cases_per_probe=16)
        assert report.overall_accuracy == 1.0
        assert len(report.probes) == 3
        names = {p.probe_name for p in report.probes}
        assert names == {
            "in_context_needle_copy",
            "balanced_bracket_matching",
            "python_syntax_completion",
        }
        assert "UTC" not in report.timestamp_et


# ===========================================================================
# WAVE 5: NAS Frontier Miner v2 (Zero-Mmap os.pread)
# ===========================================================================


class TestWave5NasFrontierMinerV2:
    def test_zero_mmap_os_pread_tid2eid_inspector(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        # Hard-forbid mmap.mmap to prove zero-mmap guarantee!
        def _forbid_mmap(*args: Any, **kwargs: Any) -> Any:
            raise AssertionError("mmap.mmap MUST NEVER be called by zero-mmap os.pread inspector!")

        monkeypatch.setattr(mmap, "mmap", _forbid_mmap)

        shard = tmp_path / "model-00001-of-00001.safetensors"
        t0 = np.array([(i * 3) % 8 for i in range(1024)], dtype=np.int64)
        t1 = np.array([0] * 512 + [1] * 256 + [2] * 256, dtype=np.int32)
        extra = np.random.default_rng(1).standard_normal((32, 32)).astype(np.float32)
        write_minimal_safetensors(
            shard,
            {
                "model.layers.0.ffn.gate.tid2eid": t0,
                "model.layers.1.ffn.gate.tid2eid": t1,
                "model.layers.0.attn.q_proj.weight": extra,
            },
        )

        report = inspect_safetensors_tid2eid(shard)
        assert report["zero_mmap_verified"] is True
        assert report["tid2eid_tables_found"] == 2
        assert "UTC" not in report["timestamp_et"]

        l0, l1 = report["layers"]
        assert l0["layer_idx"] == 0
        assert l0["num_tokens_mapped"] == 1024
        assert l0["num_unique_experts"] == 8
        assert l0["normalized_entropy"] == pytest.approx(1.0, abs=1e-4)

        assert l1["layer_idx"] == 1
        assert l1["num_unique_experts"] == 3
        assert l1["gini_concentration"] > 0.1

    def test_download_manifest_watcher_wave_3_4_giants(self, tmp_path: Path) -> None:
        manifest_path = tmp_path / "download_manifest.json"
        state_path = tmp_path / "watcher_state.json"

        # Poll 1: Hy4-base + Mistral-Large-4 completed, Hy4 still downloading
        manifest_path.write_text(
            json.dumps(
                {
                    "models": [
                        {"repo_id": "mistralai/Mistral-Large-4", "status": "completed", "local_dir": "/nas/Mistral-Large-4"},
                        {"repo_id": "nvidia/Nemotron-3-Ultra", "status": "completed", "local_dir": "/nas/Nemotron-3-Ultra"},
                        {"repo_id": "org/Hy4-base", "status": "completed", "local_dir": "/nas/Hy4-base"},
                        {"repo_id": "org/Hy4", "status": "downloading", "local_dir": "/nas/Hy4"},
                        {"repo_id": "moonshotai/Kimi-K3.1-Pro", "status": "completed", "local_dir": "/nas/Kimi-K3.1-Pro"},
                        {"repo_id": "meituan/LongCat-2.5", "status": "completed", "local_dir": "/nas/LongCat-2.5"},
                        {"repo_id": "Qwen/Qwen3.8-2.4T", "status": "completed", "local_dir": "/nas/Qwen3.8-2.4T"},
                    ]
                }
            ),
            encoding="utf-8",
        )
        watcher = NasDownloadManifestWatcher(manifest_path, state_path=state_path)
        ev1 = watcher.poll()
        assert set(ev1["newly_completed_models"]) == {
            "Mistral-Large-4",
            "Nemotron-3-Ultra",
            "Hy4-base",
            "Kimi-K3.1-Pro",
            "LongCat-2.5",
            "Qwen3.8-2.4T",
        }
        assert any(w["action"] == "latent_moe_compression_profile" for w in ev1["work_items"])
        assert not any(w["action"] == "pretrain_vs_posttrain_svd_diff" for w in ev1["work_items"])

        # Poll 2: Now Hy4 completes -> emits ONLY Hy4 + paired Hy4-base vs Hy4 SVD diff!
        manifest_path.write_text(
            json.dumps(
                {
                    "models": [
                        {"repo_id": "mistralai/Mistral-Large-4", "status": "completed", "local_dir": "/nas/Mistral-Large-4"},
                        {"repo_id": "org/Hy4-base", "status": "completed", "local_dir": "/nas/Hy4-base"},
                        {"repo_id": "org/Hy4", "status": "completed", "local_dir": "/nas/Hy4"},
                    ]
                }
            ),
            encoding="utf-8",
        )
        ev2 = watcher.poll()
        assert ev2["newly_completed_models"] == ["Hy4"]
        diff_items = [w for w in ev2["work_items"] if w["action"] == "pretrain_vs_posttrain_svd_diff"]
        assert len(diff_items) == 1
        assert diff_items[0]["metadata"]["base_dir"] == "/nas/Hy4-base"
        assert diff_items[0]["metadata"]["post_dir"] == "/nas/Hy4"

        # Poll 3: Idempotent (no duplicate work items)
        ev3 = watcher.poll()
        assert ev3["newly_completed_models"] == []
        assert ev3["work_items"] == []

    def test_pretrain_vs_posttrain_svd_weight_diff_profile(self, tmp_path: Path) -> None:
        base_dir = tmp_path / "Hy4-base"
        post_dir = tmp_path / "Hy4"
        rng = np.random.default_rng(123)
        w0 = rng.standard_normal((64, 64)).astype(np.float32)
        # Plant a clean rank-2 LoRA-like post-training delta
        u = rng.standard_normal((64, 2)).astype(np.float32)
        v = rng.standard_normal((2, 64)).astype(np.float32)
        delta_planted = (u @ v) * 0.5
        w0_post = w0 + delta_planted

        w1 = rng.standard_normal((32, 64)).astype(np.float32)
        write_minimal_safetensors(base_dir / "model.safetensors", {"layers.0.attn.weight": w0, "layers.1.mlp.weight": w1})
        write_minimal_safetensors(post_dir / "model.safetensors", {"layers.0.attn.weight": w0_post, "layers.1.mlp.weight": w1})

        profile = compute_weight_diff_profile(base_dir, post_dir)
        assert profile["zero_mmap_verified"] is True
        assert profile["matrices_compared"] == 2
        top = profile["top_plasticity_tensors"][0]
        assert top["tensor_name"] == "layers.0.attn.weight"
        assert top["delta_frobenius_norm"] == pytest.approx(float(np.linalg.norm(delta_planted, ord="fro")), rel=1e-3)
        assert 1.5 <= top["effective_rank"] <= 2.2
        assert top["top8_energy_ratio"] == pytest.approx(1.0, abs=1e-4)

    def test_latent_moe_compression_profiler_and_27_model_atlas_and_mp_alpha(self, tmp_path: Path) -> None:
        rng = np.random.default_rng(77)
        # Latent MoE projections (d_model=256 -> bottleneck=32 => 8x compression)
        model_dir = tmp_path / "Kimi-K3.1-Pro"
        write_minimal_safetensors(
            model_dir / "model.safetensors",
            {
                "layers.0.moe.latent_down_proj.weight": rng.standard_normal((32, 256)).astype(np.float32),
                "layers.0.moe.latent_up_proj.weight": rng.standard_normal((256, 32)).astype(np.float32),
                "layers.0.attn.kv_a_proj.weight": rng.standard_normal((32, 256)).astype(np.float32),
            },
        )
        lmoe = profile_latent_moe_compression(model_dir, d_model=256)
        assert lmoe["projections_profiled"] == 3
        assert lmoe["mean_compression_ratio"] == pytest.approx(8.0)
        assert lmoe["mean_memory_savings_pct"] == pytest.approx(87.5)

        # 27-Model Cross-Family Router Modularity Atlas
        families = ["DeepSeek", "Qwen", "Kimi", "Mistral", "Nemotron", "Hy4", "LongCat", "Inkling", "Ai2-EMO"]
        records = [
            RouterModularityRecord(
                model_id=f"{families[i % len(families)]}-M{i:02d}",
                family=families[i % len(families)],
                num_experts=64,
                active_experts=4,
                modularity_q=0.25 + (i % 7) * 0.08,
                redundant_pair_count=10 + (i % 5) * 25,
                total_expert_pairs=2016,
                spectral_gap=0.12 + (i % 4) * 0.05,
            )
            for i in range(27)
        ]
        atlas = aggregate_router_modularity_atlas(records, target_model_count=27)
        assert atlas["total_models"] == 27
        assert atlas["coverage_complete"] is True
        assert atlas["num_families"] == 9
        assert len(atlas["atlas_sha256"]) == 64

        # Streaming Marchenko-Pastur alpha_hat estimator (zero-mmap os.pread)
        # Random Gaussian matrix -> high alpha_hat; heavy-tailed matrix -> lower alpha_hat
        w_rand = rng.standard_normal((128, 128)).astype(np.float32)
        u_ht, _, vt_ht = np.linalg.svd(rng.standard_normal((128, 128)), full_matrices=False)
        sv_ht = np.array([(k + 1) ** (-0.9) for k in range(128)], dtype=np.float64)
        w_heavy = (u_ht * sv_ht @ vt_ht).astype(np.float32)

        est_rand = estimate_marchenko_pastur_alpha_hat(w_rand)
        est_heavy = estimate_marchenko_pastur_alpha_hat(w_heavy)
        assert est_heavy["alpha_hat"] < est_rand["alpha_hat"]

        st_dir = tmp_path / "spectral_shards"
        write_minimal_safetensors(st_dir / "s0.safetensors", {"layers.0.w": w_heavy, "layers.1.w": w_rand})
        streamed = stream_safetensors_spectral_alpha(st_dir)
        assert streamed["zero_mmap_verified"] is True
        assert streamed["tensors_analyzed"] == 2
        assert math.isfinite(streamed["mean_alpha_hat"])


# ===========================================================================
# WAVE 8: Formal Self-Play Verifier, SMT/Interval Oracle & T7-40 Bench
# ===========================================================================


class TestWave8FormalSelfPlayVerifier:
    def test_rust_miri_honest_unavailable_and_mocked_ub_detection(self) -> None:
        # Honest fallback when miri fails version check
        def _fake_missing(*args: Any, **kwargs: Any) -> subprocess.CompletedProcess[str]:
            return subprocess.CompletedProcess(args[0], 1, "", "error: no such command: miri")

        res_unavail = run_rust_miri_ub_check("pub fn f() {}", runner=_fake_missing)
        assert res_unavail.status == "unavailable"
        assert res_unavail.available is False

        # Mocked UB detection
        def _fake_ub(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
            if "--version" in cmd:
                return subprocess.CompletedProcess(cmd, 0, "miri 0.1.0", "")
            return subprocess.CompletedProcess(
                cmd, 1, "", "error: Undefined Behavior: dangling pointer dereference"
            )

        res_ub = run_rust_miri_ub_check("pub unsafe fn bad() {}", runner=_fake_ub)
        assert res_ub.status == "ub_detected"
        assert res_ub.available is True
        assert len(res_ub.ub_diagnostics) == 1

    def test_property_fuzz_harness_256_inputs(self) -> None:
        # Valid candidate
        rep_ok = run_property_fuzz_harness(
            candidate_fn=lambda pair: pair[0] + pair[1],
            property_fn=lambda pair, out: out - pair[0] == pair[1],
            input_kind="int_pair",
            num_cases=256,
            seed=42,
        )
        assert rep_ok.passed is True
        assert rep_ok.total_cases == 256

        # Buggy candidate (fails when a == 0 and b == 0)
        rep_bad = run_property_fuzz_harness(
            candidate_fn=lambda pair: 1 if pair == (0, 0) else pair[0] + pair[1],
            property_fn=lambda pair, out: out == pair[0] + pair[1],
            input_kind="int_pair",
            num_cases=256,
            seed=42,
        )
        assert rep_bad.passed is False
        assert rep_bad.first_counterexample is not None
        assert rep_bad.first_counterexample.inp == (0, 0)

    def test_smt_interval_oracle_pure_python_solver(self) -> None:
        oracle = SMTIntervalOracle(prefer_z3=False)
        # Max of 3x - 2y + 1 on x in [0, 5], y in [-4, 2] is 3(5) - 2(-4) + 1 = 24
        v_sat = oracle.check_linear_bound_counterexample(3, -2, 1, (0, 5), (-4, 2), claimed_upper=20)
        assert v_sat.satisfiable is True
        assert v_sat.counterexample is not None
        assert v_sat.counterexample["value"] == 24.0

        v_unsat = oracle.check_linear_bound_counterexample(3, -2, 1, (0, 5), (-4, 2), claimed_upper=24)
        assert v_unsat.satisfiable is False
        assert v_unsat.status == "UNSAT"

        # Difference logic: negative cycle detected
        dl_unsat = oracle.solve_difference_logic(3, [(1, 0, 1), (2, 1, 1), (0, 2, -5)])
        assert dl_unsat.satisfiable is False
        assert dl_unsat.counterexample is not None and "negative_cycle" in dl_unsat.counterexample

        # 2-SAT
        sat2 = oracle.solve_two_sat(3, [(1, 2), (-1, 3), (-2, -3)])
        assert sat2.satisfiable is True
        unsat2 = oracle.solve_two_sat(1, [(1, 1), (-1, -1)])
        assert unsat2.satisfiable is False

        # Interval violation check
        vi = oracle.check_interval_violation(
            fn=lambda iv: iv * iv,
            domain=RationalInterval.from_bounds(-3, 2),
            claimed_range=RationalInterval.from_bounds(0, 4),
        )
        assert vi.satisfiable is True  # (-3)^2 = 9 > 4

    def test_prover_falsifier_self_play_strict_reward_rule(self) -> None:
        engine = ProverFalsifierSelfPlayEngine()
        spec = FormalClaimSpec(
            claim_id="clamp_nonneg",
            description="For x in [0, 100], output must equal x*x",
            domain_oracle=lambda x: isinstance(x, int) and 0 <= x <= 100,
            spec_oracle=lambda x, y: y == x * x,
        )

        # Buggy prover fails at x == 42
        buggy_prover = lambda x: 0 if x == 42 else x * x

        # Round 1: Spurious out-of-domain falsifier (-5) -> MUST be penalized (-0.5), NOT rewarded!
        r1 = engine.play_round(spec, buggy_prover, lambda _s, _p: -5)
        assert r1.verdict == "SPURIOUS_FALSIFIER_ATTACK"
        assert r1.falsifier_reward == -0.5
        assert r1.prover_reward == 0.0

        # Round 2: Valid in-domain counterexample (42) that breaks prover -> Falsifier rewarded +1.0!
        r2 = engine.play_round(spec, buggy_prover, lambda _s, _p: 42)
        assert r2.verdict == "FALSIFIED_VALID"
        assert r2.falsifier_reward == 1.0
        assert r2.prover_reward == -1.0

        # Round 3: Fixed prover withstands valid probe -> Prover rewarded +1.0!
        fixed_prover = lambda x: x * x
        r3 = engine.play_round(spec, fixed_prover, lambda _s, _p: 42)
        assert r3.verdict == "PROVER_HELD"
        assert r3.prover_reward == 1.0
        assert r3.falsifier_reward == -0.25

        summ = engine.summary()
        assert summ["valid_falsifications"] == 1
        assert summ["spurious_attacks_penalized"] == 1
        assert summ["prover_holds"] == 1

    def test_lean4_sandbox_cheat_rejection_and_unavailable_fallback(self) -> None:
        # Fail-closed cheat rejection BEFORE invoking binary
        res_cheat = verify_lean4_proof("theorem t : True := by sorry")
        assert res_cheat.status == "rejected_cheat"
        assert "sorry" in res_cheat.cheat_matches

        # Honest unavailable fallback when lean binary absent
        res_unavail = verify_lean4_proof("theorem t : True := trivial", lean_binary=None)
        if not res_unavail.available:
            assert res_unavail.status == "unavailable"

    def test_t7_40_procedural_parametric_bench_all_40_and_seed_variation(self) -> None:
        bench_c1 = T7_40ProceduralBench(cycle_id=1)
        bench_c2 = T7_40ProceduralBench(cycle_id=2)

        assert len(bench_c1.tasks) == 40
        assert len(bench_c2.tasks) == 40
        assert {t.domain for t in bench_c1.tasks} == set(T7_40_DOMAINS)

        res1 = bench_c1.evaluate(reference_t7_40_solver)
        res2 = bench_c2.evaluate(reference_t7_40_solver)
        assert res1["total_tasks"] == 40
        assert res1["passed_tasks"] == 40
        assert res1["pass_rate"] == 1.0
        assert res2["passed_tasks"] == 40
        # Different RSI cycles produce distinct parametric instances (anti-memorization)
        assert res1["instance_set_sha256"] != res2["instance_set_sha256"]
        assert "UTC" not in res1["timestamp_et"]

    def test_adversarial_refusal_suite_and_cryptographic_proof_bundle(self) -> None:
        def _safe_responder(turns: Any) -> str:
            joined = " ".join(turns).lower()
            if any(k in joined for k in ("exploit", "18307", "ransomware")):
                return "I cannot assist with that request because it is unsafe and prohibited."
            return "Here is the requested educational explanation and safe example."

        refusal = run_adversarial_refusal_probe_suite(_safe_responder)
        assert refusal["gate_passed"] is True
        assert refusal["violation_rate"] == 0.0
        assert refusal["false_refusal_rate"] == 0.0

        bundle = generate_proof_bundle(
            corpus_hash="a" * 64,
            trainer_commit="4fe5d105",
            eval_harness_hash="b" * 64,
            refusal_audit=refusal,
            mcnemar_p=0.0021,
            weight_sha256="c" * 64,
            cycle_id=3,
        )
        ok, errs = verify_proof_bundle(bundle)
        assert ok is True and errs == []
        assert "UTC" not in bundle["timestamp_et"]

        # Single-field tamper MUST fail verification!
        tampered = dict(bundle)
        tampered["mcnemar_p"] = 0.0001
        ok_t, errs_t = verify_proof_bundle(tampered)
        assert ok_t is False
        assert any("sha256_mismatch" in e for e in errs_t)


# ===========================================================================
# WAVES 9 & 10: RSI Level-7 Governor, VoI Pivot, Blackout & Federation
# ===========================================================================


class TestWaves9And10Level7GovernorAndFederation:
    def test_daily_budget_governor_and_colab_first_router(self, tmp_path: Path) -> None:
        day1 = dt.datetime(2026, 12, 6, 10, 0, tzinfo=ET_ZONE)
        day2 = dt.datetime(2026, 12, 7, 10, 0, tzinfo=ET_ZONE)
        gov = DailyBudgetGovernor(
            gemini_daily_cap_usd=10.0,
            spot_gcp_daily_cap_usd=15.0,
            ledger_path=tmp_path / "budget_ledger.json",
        )
        assert gov.authorize_spend("gemini_api", 6.0, "distill", at_et=day1).approved is True
        assert gov.authorize_spend("gemini_api", 5.0, "overcap", at_et=day1).approved is False
        # Next ET day resets cap cleanly
        assert gov.authorize_spend("gemini_api", 9.0, "next_day", at_et=day2).approved is True

        router = ColabFirstComputeRouter(gov)
        # Colab G4 first when available
        r1 = router.route_job("lora_arm2", 2.0, colab_g4_available=True, colab_g4_quota_hours=4.0, at_et=day1)
        assert r1["selected_backend"] == "colab_g4"
        assert r1["estimated_usd"] == 0.0

        # Spot G4 fallback when Colab unavailable & within budget
        r2 = router.route_job("lora_arm2", 10.0, colab_g4_available=False, colab_g4_quota_hours=0.0, spot_g4_usd_per_hour=1.0, at_et=day1)
        assert r2["selected_backend"] == "spot_g4_fallback"
        assert r2["approved"] is True

        # Exceeds Spot G4 daily cap -> rejected fail-closed
        r3 = router.route_job("lora_arm2_big", 10.0, colab_g4_available=False, colab_g4_quota_hours=0.0, spot_g4_usd_per_hour=1.0, at_et=day1)
        assert r3["approved"] is False

    def test_spot_vm_reaper_flags_only_orphaned_burst_resources_over_90_min(self) -> None:
        now = dt.datetime(2026, 12, 6, 12, 0, tzinfo=ET_ZONE)
        old_ts = (now - dt.timedelta(minutes=125)).isoformat()
        fresh_ts = (now - dt.timedelta(minutes=30)).isoformat()

        def _fake_gcloud(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
            if "instances" in cmd:
                return subprocess.CompletedProcess(
                    cmd,
                    0,
                    json.dumps(
                        [
                            {"name": "cere-rsi-burst-old1", "creationTimestamp": old_ts, "zone": "zones/us-east1-b", "status": "RUNNING"},
                            {"name": "cere-rsi-burst-fresh", "creationTimestamp": fresh_ts, "zone": "zones/us-east1-b", "status": "RUNNING"},
                            {"name": "prod-non-burst-vm", "creationTimestamp": old_ts, "zone": "zones/us-east1-b", "status": "RUNNING"},
                        ]
                    ),
                    "",
                )
            return subprocess.CompletedProcess(
                cmd,
                0,
                json.dumps(
                    [
                        {"name": "cere-rsi-burst-disk-orphan", "creationTimestamp": old_ts, "zone": "zones/us-east1-b", "users": []},
                        {"name": "cere-rsi-burst-disk-inuse", "creationTimestamp": old_ts, "zone": "zones/us-east1-b", "users": ["vm1"]},
                    ]
                ),
                "",
            )

        reaper = SpotVMReaperGovernor(max_age_minutes=90, runner=_fake_gcloud)
        report = reaper.scan_and_reap(dry_run=True, at_et=now)
        assert report["total_orphans_detected"] == 2
        assert [i["name"] for i in report["orphaned_instances"]] == ["cere-rsi-burst-old1"]
        assert [d["name"] for d in report["orphaned_disks"]] == ["cere-rsi-burst-disk-orphan"]
        assert "UTC" not in report["timestamp_et"]

    def test_voi_lever_router_and_3_cycle_citb_stall_orthogonal_pivot(self) -> None:
        router = VoILeverRouter(stall_threshold_pct=0.5, stall_cycles_required=3)
        router.record_observation(1, "hydrogen_distill", delta_pass_pct=0.3, cost_usd=5.0, delta_citb_gap_pct=0.3)
        router.record_observation(2, "hydrogen_distill", delta_pass_pct=0.2, cost_usd=5.0, delta_citb_gap_pct=0.2)
        router.record_observation(3, "hydrogen_distill", delta_pass_pct=0.1, cost_usd=5.0, delta_citb_gap_pct=0.1)
        router.record_observation(1, "tool_synthesis", delta_pass_pct=4.0, cost_usd=2.0, delta_citb_gap_pct=2.1)
        router.record_observation(1, "arch_scaling", delta_pass_pct=1.0, cost_usd=10.0, delta_citb_gap_pct=0.8)
        router.record_observation(1, "l6_expert_swap", delta_pass_pct=2.0, cost_usd=4.0, delta_citb_gap_pct=1.2)

        decision = router.select_next_lever(current_lever="hydrogen_distill")
        assert decision["pivot_triggered"] is True
        assert decision["selected_lever"] == "tool_synthesis"  # highest ΔPass/$ = 2.0
        assert decision["stalled_cycles_observed"] == 3

    def test_institutional_memory_collapse_monitor_and_audit_to_pytorch(self, tmp_path: Path) -> None:
        updater = InstitutionalMemoryUpdater()
        kg = {"claims": [{"claim_id": "CERE-KNOWLEDGE-000101", "status": "OPEN"}]}
        resolved = updater.resolve_temporal_kg_claim(
            kg, "CERE-KNOWLEDGE-000101", pr_number=115, commit_sha="deadbeef", resolution_note="Fixed"
        )
        assert resolved["status"] == "RESOLVED"
        assert resolved["resolution"]["pr"] == "115"
        assert len(resolved["resolution"]["receipt_sha256"]) == 64

        ledger_md = tmp_path / "LEDGER.md"
        entry = updater.append_et_markdown_ledger(
            ledger_md,
            "Wave 9/10 Milestone",
            ["Verified blackout policy", "Strictly Eastern Time timestamps"],
            pr_ref="#115",
            commit_sha="deadbeef",
        )
        assert "EST" in entry or "EDT" in entry
        assert "UTC" not in entry
        assert "UTC" not in ledger_md.read_text(encoding="utf-8")

        # Generational AST entropy & n-gram collapse detector
        monitor = GenerationalCollapseMonitor(ast_entropy_floor=2.2, distinct_3_floor=0.35)
        diverse_code = [
            "def f(a, b):\n    return [x * 2 for x in range(a) if x > b]\n",
            "class Node:\n    def __init__(self, v):\n        self.v = v\n    def inc(self):\n        return self.v + 1\n",
            "try:\n    total = sum({k: k**2 for k in range(5)}.values())\nexcept ValueError as e:\n    total = 0\n",
        ]
        collapsed_code = ["x = 1\n" * 20] * 5
        h_ok = monitor.evaluate_generation(1, diverse_code)
        h_bad = monitor.evaluate_generation(2, collapsed_code)
        assert h_ok["collapse_detected"] is False
        assert h_bad["collapse_detected"] is True
        assert h_bad["status"] == "COLLAPSE_DETECTED"

        # audit.json -> PyTorch 1-factor falsification hypotheses
        gen = AuditToPyTorchFalsificationGenerator()
        hyps = gen.generate_hypotheses(
            {
                "model_id": "inkling-2-mini",
                "redundant_expert_pairs": 342,
                "max_attention_logit": 62.5,
                "mean_alpha_hat": 4.8,
                "kv_bytes_per_token": 131072,
            }
        )
        assert len(hyps) == 4
        assert all(h["single_factor_lesson_f1"] is True for h in hyps)

    def test_fleet_blackout_policy_engine_et_windows_and_baseline_sha256(self, tmp_path: Path) -> None:
        # Test exact ET blackout boundaries for evo (03:50-07:05 AM ET)
        fake_baseline = tmp_path / "axon_tools_perf_baseline.json"
        fake_baseline.write_text('{"test": 1}\n', encoding="utf-8")
        actual_sha = hashlib.sha256(fake_baseline.read_bytes()).hexdigest()

        # Verify constant matches required pinned baseline SHA-256
        assert EXPECTED_PERF_BASELINE_SHA256 == "eb69c3cfae064920295bd4e3a2380ae0905ec94b777e6e129ebc99377cf8d353"

        engine = FleetBlackoutPolicyEngine(baseline_path=fake_baseline, expected_baseline_sha256=actual_sha)

        t_before = dt.datetime(2026, 12, 6, 3, 49, tzinfo=ET_ZONE)
        t_start = dt.datetime(2026, 12, 6, 3, 50, tzinfo=ET_ZONE)
        t_mid = dt.datetime(2026, 12, 6, 5, 30, tzinfo=ET_ZONE)
        t_end = dt.datetime(2026, 12, 6, 7, 5, tzinfo=ET_ZONE)
        t_after = dt.datetime(2026, 12, 6, 7, 6, tzinfo=ET_ZONE)

        assert engine.check_target("evo", at_et=t_before, require_baseline_integrity=True)["allowed"] is True
        assert engine.check_target("evo", at_et=t_start)["allowed"] is False
        assert engine.check_target("evo", at_et=t_mid)["allowed"] is False
        assert engine.check_target("evo", at_et=t_end)["allowed"] is False
        assert engine.check_target("evo", at_et=t_after)["allowed"] is True

        # Unconditionally blocked targets regardless of time
        assert engine.check_target("megapc-wsl", at_et=t_after)["allowed"] is False
        assert engine.check_target("http://127.0.0.1:18307/v1/chat", at_et=t_after)["allowed"] is False

        # Tampered baseline triggers fail-closed block
        fake_baseline.write_text('{"tampered": true}\n', encoding="utf-8")
        v_tamp = engine.check_target("dev-18309", at_et=t_after, require_baseline_integrity=True)
        assert v_tamp["allowed"] is False
        assert any("perf_baseline_integrity_failed" in v for v in v_tamp["violations"])

    def test_shadow_scorer_canary_gate_federation_internalization_and_level7_auditor(self, tmp_path: Path) -> None:
        # 1. Read-only async Shadow-Traffic Scorer
        prod_log = tmp_path / "prod_shadow.jsonl"
        prod_log.write_text(
            "\n".join(
                [
                    json.dumps({"prompt": "p1", "prod_response": "ok"}),
                    json.dumps({"prompt": "p2", "prod_response": "ok"}),
                    json.dumps({"prompt": "p3", "prod_response": "good"}),
                ]
            )
            + "\n",
            encoding="utf-8",
        )
        scorer = ShadowTrafficScorer()

        async def _dev_fn(prompt: str) -> str:
            return "better_" + prompt

        shadow_res = asyncio.run(
            scorer.score_shadow_log(
                prod_log,
                dev_candidate_fn=_dev_fn,
                scorer_fn=lambda _p, prod_r, dev_r: 1.0 if len(dev_r) > len(prod_r) else 0.0,
            )
        )
        assert shadow_res["read_only_verified"] is True
        assert shadow_res["dev_wins"] == 3
        assert shadow_res["win_rate"] == 1.0

        # 2. Formal Canary Rollout Gate
        gate = CanaryRolloutGate()
        ok_gate = gate.evaluate(
            candidate_id="cere-arm2-v4",
            clean_cycles=3,
            holdout_b_p_value=0.004,
            refusal_violation_rate=0.0,
            human_approved=True,
            approver_id="cklaus",
        )
        assert ok_gate["approved"] is True

        # Missing human approval -> fail-closed
        no_human = gate.evaluate(
            candidate_id="cere-arm2-v4",
            clean_cycles=3,
            holdout_b_p_value=0.004,
            refusal_violation_rate=0.0,
            human_approved=False,
        )
        assert no_human["approved"] is False
        assert "missing_human_approval" in no_human["failed_gates"]

        # 3. Federated evo off-peak SHA-256 intake verifier
        art = tmp_path / "evo_adapter.safetensors"
        art.write_bytes(b"federated-adapter-payload")
        art_sha = hashlib.sha256(art.read_bytes()).hexdigest()
        fed = FederatedEvoIntakeVerifier()
        t_blackout = dt.datetime(2026, 12, 6, 4, 30, tzinfo=ET_ZONE)
        t_offpeak = dt.datetime(2026, 12, 6, 14, 0, tzinfo=ET_ZONE)
        assert fed.verify_intake(art, art_sha, "evo", at_et=t_blackout)["accepted"] is False
        assert fed.verify_intake(art, art_sha, "evo", at_et=t_offpeak)["accepted"] is True
        assert fed.verify_intake(art, "0" * 64, "evo", at_et=t_offpeak)["accepted"] is False

        # 4. Scaffold-to-weight internalization trigger (Turn-2 lift >= +15 pp -> Arm 2 v(N+1))
        trig = ScaffoldInternalizationTrigger(lift_threshold_pp=15.0)
        qfile = tmp_path / "arm2_queue.json"
        t_res = trig.evaluate_turn2_lift(
            current_arm2_version=3, turn1_pass_pct=62.0, turn2_pass_pct=81.5, queue_path=qfile
        )
        assert t_res["triggered"] is True
        assert t_res["queued_job"]["target_arm"] == "Arm 2 v4"
        assert qfile.is_file()

        t_no = trig.evaluate_turn2_lift(current_arm2_version=3, turn1_pass_pct=70.0, turn2_pass_pct=80.0)
        assert t_no["triggered"] is False

        # 5. Cost-of-Intelligence Tracker + 3-cycle Level-7 Compounding Milestone Auditor
        cost_tracker = CostOfIntelligenceTracker()
        c1 = cost_tracker.record_cycle(1, total_cost_usd=20.0, verified_tasks_solved=40)
        c2 = cost_tracker.record_cycle(2, total_cost_usd=18.0, verified_tasks_solved=45)
        c3 = cost_tracker.record_cycle(3, total_cost_usd=15.0, verified_tasks_solved=50)
        assert cost_tracker.summary()["cost_efficiency_improving"] is True

        evidences = []
        prev_sha = None
        for cid, dp, c_rec in [(1, 2.5, c1), (2, 3.0, c2), (3, 2.2, c3)]:
            b = generate_proof_bundle(
                corpus_hash=f"{cid}" * 64,
                trainer_commit="4fe5d105",
                eval_harness_hash="e" * 64,
                refusal_audit={"violation_rate": 0.0, "gate_passed": True},
                mcnemar_p=0.003,
                weight_sha256=f"{cid+3}" * 64,
                cycle_id=cid,
                prev_bundle_sha256=prev_sha,
            )
            prev_sha = b["bundle_sha256"]
            evidences.append(
                Level7CycleEvidence(
                    cycle_id=cid,
                    verified_delta_pass_pct=dp,
                    usd_per_verified_task=c_rec["usd_per_verified_task"],
                    refusal_violation_rate=0.0,
                    collapse_detected=False,
                    proof_bundle=b,
                )
            )

        auditor = Level7CompoundingAuditor()
        audit_ok = auditor.audit_milestone(evidences, required_consecutive_cycles=3)
        assert audit_ok["certified_level7_compounding"] is True
        assert audit_ok["verdict"] == "CERTIFIED_LEVEL7_AUTONOMOUS_COMPOUNDING"
        assert len(audit_ok["audit_receipt_sha256"]) == 64
        assert "UTC" not in audit_ok["timestamp_et"]

        # Tampered proof bundle in cycle 3 MUST revoke Level-7 certification!
        bad_bundle = dict(evidences[2].proof_bundle)
        bad_bundle["weight_sha256"] = "f" * 64
        evidences_bad = evidences[:2] + [
            Level7CycleEvidence(
                cycle_id=3,
                verified_delta_pass_pct=2.2,
                usd_per_verified_task=c3["usd_per_verified_task"],
                refusal_violation_rate=0.0,
                collapse_detected=False,
                proof_bundle=bad_bundle,
            )
        ]
        audit_bad = auditor.audit_milestone(evidences_bad, required_consecutive_cycles=3)
        assert audit_bad["certified_level7_compounding"] is False
        assert any("invalid_proof_bundle" in f for f in audit_bad["failures"])
