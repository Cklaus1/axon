#!/usr/bin/env python3
"""Comprehensive pytest suite for Waves 11, 15 & 16 (Cklaus1/axon#116).

Exercises:
  - Wave 11: Mistral-Large-4 Scalable-Softmax (ssmax_scaling.{s, b}),
    Nemotron-3-Ultra Latent MoE (fc1_latent_proj, E latent experts,
    e_score_correction_bias, fc2_latent_proj, shared_expert), 4:1 KDA/SSM
    scheduler, full CereArchV3Model (CERE-ARCH-0009) forward/backward,
    long-context entropy retention (512 -> 2048 -> 4096), iso-FLOP/iso-VRAM
    fairness normalizer, Muon/Newton-Schulz step, 28M->1.3B scaling tracker,
    and CERE-1.3B-v1 Chinchilla manifest generator.
  - Wave 15: Zero-mmap os.pread SafeTensors physical slicing (12.5% & 25%,
    per-expert & packed 3D, F32 & BF16), router re-indexing [0..E-1]->[0..k-1],
    < 1e-4 differential output equivalence, 4-domain expert calibration,
    Rust ∪ Math union packing, VRAM/disk/bandwidth savings estimator,
    PyTorch DocumentModularMoELoss + backward, and GPU-0 deployment spec.
  - Wave 16: Wave-4 landing watcher & paired Hy4-base vs Hy4 work dispatcher,
    zero-mmap os.pread Pretrain-vs-RL weight-diff & top-8 SVD RL layer
    isolation, zero-mmap Mistral-Large-4 ssmax_scaling law mining, zero-mmap
    Latent MoE profiling, 27-model Cross-Family Architecture Atlas + depth
    allocation laws, checkpoint_audit.rs Rust match-arm drafter, and live
    execution of generated H10 & H11 PyTorch hypothesis scripts.
"""

from __future__ import annotations

import ast
import json
import math
import mmap
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from tools.cere_intelligence.arch_coevolution_v3_frontier import (
    TORCH_AVAILABLE,
    CereArch0009ScalingLawTracker,
    CereArchV3Config,
    CereArchV3Model,
    LatentMoEBlock,
    ScalableSoftmaxAttention,
    build_cere_arch_0009_1_3b_config,
    build_cere_arch_0009_micro_config,
    build_v3_hybrid_schedule,
    evaluate_long_context_entropy_retention,
    format_et as v3_format_et,
    generate_cere_1_3b_chinchilla_manifest,
    muon_optimizer_step,
    newton_schulz_orthogonalize,
    normalize_iso_flop_vram,
)
from tools.cere_intelligence.emo_submodel_materializer import (
    CANONICAL_CALIBRATION_DOMAINS,
    DocumentModularMoELoss,
    ZeroMmapSafeTensorsIndex,
    document_modular_moe_loss_numpy,
    estimate_submodel_savings,
    format_et as emo_format_et,
    generate_gpu0_deployment_spec,
    materialize_emo_submodel,
    pack_union_of_domains,
    profile_domain_experts,
    verify_differential_output_equivalence,
    write_synthetic_moe_safetensors_checkpoint,
)
from tools.cere_intelligence.nas_wave4_auto_miner import (
    CURATED_27_MODEL_REGISTRY,
    Wave4LandingWatcher,
    build_nas_architecture_atlas,
    compute_pretrain_rl_weight_diff,
    draft_checkpoint_audit_match_arms,
    extract_depth_allocation_law,
    format_et as nas_format_et,
    generate_h10_h11_hypothesis_scripts,
    mine_ssmax_scaling_law,
    profile_latent_moe_checkpoint,
    write_test_safetensors,
)

if TORCH_AVAILABLE:
    import torch


def _assert_strict_et(ts_str: str) -> None:
    assert "UTC" not in ts_str
    assert "America/New_York" in ts_str or "EST" in ts_str or "EDT" in ts_str


def _poison_mmap(monkeypatch: pytest.MonkeyPatch) -> None:
    def _forbidden_mmap(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("mmap.mmap is strictly forbidden — must use zero-mmap os.pread only!")

    monkeypatch.setattr(mmap, "mmap", _forbidden_mmap)


# ===========================================================================
# WAVE 11: Architecture Co-Evolution v3 Frontier (CERE-ARCH-0009)
# ===========================================================================


class TestWave11ArchCoevolutionV3Frontier:
    @pytest.mark.parametrize(
        "ratio,num_layers,expected_kda,expected_full",
        [
            ("4:1", 10, 8, 2),
            ("4:1", 25, 20, 5),
            ("3:1", 8, 6, 2),
            ("1:1", 6, 3, 3),
            ("5:1", 12, 10, 2),
            ("7:1", 8, 7, 1),
        ],
    )
    def test_v3_hybrid_schedule_ratios(
        self, ratio: str, num_layers: int, expected_kda: int, expected_full: int
    ) -> None:
        sched = build_v3_hybrid_schedule(num_layers, ratio=ratio)
        assert len(sched) == num_layers
        assert sched[-1] == "full_attn_ssmax"
        assert sched.count("kda_ssm") == expected_kda
        assert sched.count("full_attn_ssmax") == expected_full

    def test_v3_hybrid_schedule_rejects_invalid(self) -> None:
        with pytest.raises(ValueError):
            build_v3_hybrid_schedule(0, ratio="4:1")
        with pytest.raises(ValueError):
            build_v3_hybrid_schedule(8, ratio="2:1")

    def test_eastern_time_strictly_used(self) -> None:
        _assert_strict_et(v3_format_et())
        _assert_strict_et(emo_format_et())
        _assert_strict_et(nas_format_et())

    @pytest.mark.skipif(not TORCH_AVAILABLE, reason="PyTorch not installed")
    def test_scalable_softmax_attention_exact_formula_and_grad(self) -> None:
        torch.manual_seed(11)
        attn = ScalableSoftmaxAttention(
            d_model=32,
            num_heads=4,
            num_kv_heads=2,
            qk_rmsnorm=True,
            use_ssmax_scaling=True,
            ssmax_s_init=0.4,
            ssmax_b_init=1.1,
        )
        sd = attn.state_dict()
        assert "ssmax_scaling.s" in sd
        assert "ssmax_scaling.b" in sd
        assert tuple(sd["ssmax_scaling.s"].shape) == (4,)
        assert tuple(sd["ssmax_scaling.b"].shape) == (4,)

        # Verify scaling formula s * log(pos + 1) + b exactly
        scale = attn.ssmax_scaling.compute_scale(seq_len=16, device=torch.device("cpu"), dtype=torch.float32)
        for pos in (0, 1, 7, 15):
            expected = 0.4 * math.log(pos + 1.0) + 1.1
            assert abs(float(scale[0, 0, pos, 0].item()) - expected) < 1e-6

        x = torch.randn(2, 16, 32, requires_grad=True)
        out_fast = attn(x, return_attention_weights=False)
        out_explicit, weights = attn(x, return_attention_weights=True)
        assert out_fast.shape == (2, 16, 32)
        assert weights.shape == (2, 4, 16, 16)
        assert torch.allclose(out_fast, out_explicit, atol=1e-5)

        out_fast.pow(2).mean().backward()
        assert attn.ssmax_scaling.s.grad is not None and torch.isfinite(attn.ssmax_scaling.s.grad).all()
        assert attn.ssmax_scaling.b.grad is not None and torch.isfinite(attn.ssmax_scaling.b.grad).all()
        assert float(attn.ssmax_scaling.s.grad.abs().sum().item()) > 0.0

    @pytest.mark.skipif(not TORCH_AVAILABLE, reason="PyTorch not installed")
    def test_latent_moe_block_structure_grad_and_aux_free_balancing(self) -> None:
        torch.manual_seed(17)
        moe = LatentMoEBlock(
            d_model=32,
            d_latent=12,
            num_experts=8,
            top_k=2,
            expert_latent_hidden_dim=24,
            shared_expert_hidden_dim=32,
            aux_free_bias_gamma=0.02,
        )
        sd = moe.state_dict()
        assert "fc1_latent_proj.weight" in sd and tuple(sd["fc1_latent_proj.weight"].shape) == (12, 32)
        assert "fc2_latent_proj.weight" in sd and tuple(sd["fc2_latent_proj.weight"].shape) == (32, 12)
        assert "e_score_correction_bias" in sd and tuple(sd["e_score_correction_bias"].shape) == (8,)
        assert "shared_expert.gate_proj.weight" in sd
        assert len(moe.experts) == 8

        # Deliberately create a strong directional router skew toward experts 0 & 1
        x = torch.randn(4, 16, 32)
        mean_dir = x.mean(dim=(0, 1))
        with torch.no_grad():
            moe.gate.weight[0] = mean_dir * 4.0
            moe.gate.weight[1] = mean_dir * 3.5

        _, stats_init = moe(x, update_bias=True, return_router_stats=True)
        for _ in range(25):
            y, stats_final = moe(x, update_bias=True, return_router_stats=True)

        assert stats_final["load_cv"] < stats_init["load_cv"]
        assert float(moe.e_score_correction_bias.abs().sum().item()) > 0.0

        y.pow(2).mean().backward()
        for pname in ("fc1_latent_proj.weight", "fc2_latent_proj.weight", "shared_expert.down_proj.weight"):
            p = dict(moe.named_parameters())[pname]
            assert p.grad is not None and torch.isfinite(p.grad).all() and float(p.grad.abs().sum()) > 0.0

    @pytest.mark.skipif(not TORCH_AVAILABLE, reason="PyTorch not installed")
    def test_full_cere_arch_v3_model_forward_backward_with_emo_loss(self) -> None:
        torch.manual_seed(23)
        cfg = build_cere_arch_0009_micro_config(kda_ratio="4:1", num_layers=5)
        model = CereArchV3Model(cfg)
        sd = model.state_dict()

        # Verify canonical CERE-ARCH-0009 tensor hierarchy
        assert "layers.0.tid2eid" in sd
        assert "layers.1.tid2eid" in sd
        assert "layers.2.tid2eid" in sd
        assert "layers.3.tid2eid" not in sd
        assert "layers.4.attn.ssmax_scaling.s" in sd
        assert "layers.4.attn.ssmax_scaling.b" in sd
        assert "layers.0.hc_head_attn.hc_head_base" in sd
        assert "layers.0.ffn.fc1_latent_proj.weight" in sd
        assert "layers.0.ffn.fc2_latent_proj.weight" in sd
        assert "layers.0.ffn.e_score_correction_bias" in sd
        assert "layers.0.ffn.shared_expert.gate_proj.weight" in sd
        assert "layers.1.engram.table.weight" in sd

        input_ids = torch.randint(0, cfg.vocab_size, (4, 16))
        out = model(input_ids, labels=input_ids, update_moe_bias=True, return_router_stats=True)
        assert out["logits"].shape == (4, 16, cfg.vocab_size)
        assert out["loss"] is not None and torch.isfinite(out["loss"]).item()
        assert len(out["router_probs_per_layer"]) == 5

        # Combine LM cross-entropy with Wave 15 DocumentModularMoELoss!
        emo_loss_fn = DocumentModularMoELoss(from_logits=False)
        emo_aux = sum(emo_loss_fn(p) for p in out["router_probs_per_layer"]) / 5.0
        total_loss = out["loss"] + 0.1 * emo_aux
        total_loss.backward()

        # Verify Muon + AdamW hybrid step runs cleanly and updates weights
        opt_state: dict[str, dict[str, Any]] = {}
        step_diag = muon_optimizer_step(list(model.named_parameters()), opt_state, lr=0.01, aux_lr=1e-3)
        assert step_diag["muon_param_count"] > 10
        assert step_diag["aux_adamw_param_count"] > 5
        assert step_diag["mean_orthogonality_error"] < 0.35
        assert step_diag["global_update_l2_norm"] > 0.0
        _assert_strict_et(step_diag["stepped_at_et"])

    def test_newton_schulz_orthogonalization_numpy_and_torch(self) -> None:
        rng = np.random.default_rng(9)
        mat = rng.standard_normal((16, 24)).astype(np.float32)
        ortho_np = newton_schulz_orthogonalize(mat, steps=6)
        assert ortho_np.shape == mat.shape
        gram_np = ortho_np @ ortho_np.T
        err_np = float(np.linalg.norm(gram_np - np.eye(16)) / math.sqrt(16))
        assert err_np < 0.25

        if TORCH_AVAILABLE:
            t_mat = torch.from_numpy(mat.copy())
            ortho_t = newton_schulz_orthogonalize(t_mat, steps=6)
            assert torch.allclose(ortho_t, torch.from_numpy(ortho_np), atol=1e-4)

    def test_long_context_entropy_retention_512_2048_4096(self) -> None:
        report = evaluate_long_context_entropy_retention(
            seq_lengths=(512, 2048, 4096),
            ssmax_s=0.6,
            ssmax_b=1.0,
        )
        assert report["seq_lengths"] == [512, 2048, 4096]
        assert len(report["per_length"]) == 3
        assert report["ssmax_beats_vanilla_at_max_len"] is True
        last = report["per_length"][-1]
        assert last["ssmax_normalized_entropy"] < last["vanilla_normalized_entropy"]
        assert last["ssmax_needle_mass"] > last["vanilla_needle_mass"]
        assert last["needle_retention_gain_x"] > 2.0
        _assert_strict_et(report["generated_at_et"])

    def test_iso_flop_iso_vram_fairness_normalizer(self) -> None:
        arch9 = build_cere_arch_0009_1_3b_config(kda_ratio="4:1")
        arch9_3to1 = build_cere_arch_0009_1_3b_config(kda_ratio="3:1")
        dense_big = CereArchV3Config(
            model_name="Dense-Baseline",
            d_model=2048,
            num_layers=24,
            num_heads=16,
            num_kv_heads=4,
            use_latent_moe=False,
            ffn_hidden_dim=6144,
        )
        norm = normalize_iso_flop_vram(
            {"arch9_4to1": arch9, "arch9_3to1": arch9_3to1, "dense_big": dense_big},
            reference_name="arch9_4to1",
            tolerance=0.05,
        )
        assert norm["profiles"]["arch9_4to1"]["iso_flop_fair"] is True
        assert norm["profiles"]["arch9_4to1"]["iso_vram_fair"] is True
        assert norm["profiles"]["dense_big"]["iso_flop_fair"] is False
        assert 0.0 < norm["profiles"]["dense_big"]["recommended_width_scale"] < 1.0
        _assert_strict_et(norm["generated_at_et"])

    def test_scaling_law_tracker_28m_to_1_3b_and_chinchilla_manifest(self, tmp_path: Path) -> None:
        tracker = CereArch0009ScalingLawTracker()
        # Synthetic Hoffmann power-law points: L(N) = 1.45 + 120 * N^(-0.28)
        true_l_inf, true_a, true_alpha = 1.45, 120.0, 0.28
        for label, n_params in [
            ("28M", 28_000_000),
            ("85M", 85_000_000),
            ("210M", 210_000_000),
            ("520M", 520_000_000),
        ]:
            val_loss = true_l_inf + true_a * (n_params ** (-true_alpha))
            tracker.add_observation(label=label, params=n_params, tokens=n_params * 20, val_loss=val_loss)

        fit = tracker.fit(target_params=1_300_000_000)
        assert fit["monotonic_loss_improvement"] is True
        assert fit["fitted_law"]["r_squared"] > 0.999
        expected_1_3b = true_l_inf + true_a * (1_300_000_000 ** (-true_alpha))
        assert abs(fit["target_prediction"]["predicted_val_loss"] - expected_1_3b) < 0.02
        _assert_strict_et(fit["generated_at_et"])

        out_manifest = tmp_path / "cere_1_3b_v1_chinchilla_manifest.json"
        manifest = generate_cere_1_3b_chinchilla_manifest(out_path=out_manifest)
        assert out_manifest.is_file()
        assert 1_100_000_000 <= manifest["param_counts"]["total_params"] <= 1_600_000_000
        assert manifest["chinchilla_plan"]["total_training_tokens_billions"] >= 22.0
        assert manifest["hardware_and_vram"]["fits_single_gpu"] is True
        assert manifest["manifest_sha256"].startswith("sha256:")
        _assert_strict_et(manifest["generated_at_et"])


# ===========================================================================
# WAVE 15: EMO Sub-Model Materializer & Document-Modular MoE
# ===========================================================================


class TestWave15EmoSubmodelMaterializer:
    @pytest.mark.parametrize("packed_experts,dtype", [(False, "F32"), (True, "F32"), (False, "BF16")])
    def test_zero_mmap_materialize_and_differential_equivalence(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        packed_experts: bool,
        dtype: str,
    ) -> None:
        _poison_mmap(monkeypatch)
        src_dir = write_synthetic_moe_safetensors_checkpoint(
            tmp_path / f"src_{packed_experts}_{dtype}",
            num_layers=2,
            d_model=24,
            expert_hidden_dim=32,
            num_experts=16,
            top_k=2,
            packed_experts=packed_experts,
            include_shared_expert=True,
            dtype=dtype,
            seed=42,
        )
        # Select 25% (4/16) non-contiguous experts per layer
        selected = {0: [1, 5, 9, 14], 1: [0, 3, 11, 15]}
        dst_dir = tmp_path / f"mat_{packed_experts}_{dtype}"
        manifest = materialize_emo_submodel(src_dir, dst_dir, selected, domain_label="systems_rust_code")

        assert manifest["zero_mmap_io_mode"] == "os.pread"
        assert manifest["source_num_experts"] == 16
        assert manifest["materialized_num_experts"] == 4
        assert abs(manifest["retention_fraction"] - 0.25) < 1e-6
        assert manifest["disk_reduction_pct"] > 55.0
        assert manifest["output_safetensors_sha256"].startswith("sha256:")
        _assert_strict_et(manifest["generated_at_et"])

        # Verify updated config.json & re-indexed router weights [0..k-1]
        cfg = json.loads((dst_dir / "config.json").read_text(encoding="utf-8"))
        assert cfg["num_experts"] == 4
        assert cfg["emo_materialized"] is True

        mat_idx = ZeroMmapSafeTensorsIndex(dst_dir)
        assert mat_idx.entries["model.layers.0.mlp.gate.weight"].shape == (4, 24)
        assert mat_idx.entries["model.layers.0.mlp.gate.e_score_correction_bias"].shape == (4,)
        if not packed_experts:
            assert "model.layers.0.mlp.experts.0.gate_proj.weight" in mat_idx.entries
            assert "model.layers.0.mlp.experts.3.gate_proj.weight" in mat_idx.entries
            assert "model.layers.0.mlp.experts.4.gate_proj.weight" not in mat_idx.entries

        # Verify < 1e-4 differential output equivalence!
        equiv = verify_differential_output_equivalence(src_dir, dst_dir, top_k=2, max_abs_tol=1e-4)
        assert equiv["passed"] is True
        assert equiv["global_max_abs_error"] < 1e-4
        for layer_res in equiv["per_layer"]:
            assert layer_res["routing_top1_exact_match_rate"] == 1.0
            assert layer_res["routing_topk_exact_match_rate"] == 1.0
            assert layer_res["cosine_similarity"] > 0.999999
        _assert_strict_et(equiv["verified_at_et"])

    def test_domain_calibration_and_rust_union_math_packer(self) -> None:
        rng = np.random.default_rng(101)
        num_experts = 128
        domain_counts: dict[str, dict[int, list[float]]] = {}
        # Give each of the 4 canonical domains a distinct specialist expert band
        domain_bands = {
            "systems_rust_code": range(0, 16),
            "math_and_proofs": range(12, 28),  # deliberate 4-expert overlap with Rust
            "security_hardening": range(32, 48),
            "concurrency_protocols": range(64, 80),
        }
        for dom in CANONICAL_CALIBRATION_DOMAINS:
            domain_counts[dom] = {}
            for layer in range(3):
                vec = rng.uniform(0.5, 1.5, size=num_experts)
                for eid in domain_bands[dom]:
                    vec[eid] += 35.0
                domain_counts[dom][layer] = vec.tolist()

        # 12.5% = 16/128 per domain
        profiles = profile_domain_experts(domain_counts, retention_fraction=0.125)
        assert set(profiles.keys()) == set(CANONICAL_CALIBRATION_DOMAINS)
        for dom, prof in profiles.items():
            assert prof.target_k == 16
            assert prof.mean_domain_mass_captured > 0.70
            assert set(prof.selected_experts_by_layer[0]) == set(domain_bands[dom])

        # Pack Rust ∪ Math (16 + 16 - 4 overlap = 28 experts -> 21.875%)
        union_pack = pack_union_of_domains(
            profiles, domains=("systems_rust_code", "math_and_proofs")
        )
        assert union_pack["pack_label"] == "systems_rust_code ∪ math_and_proofs"
        assert len(union_pack["selected_experts_by_layer"][0]) == 28
        assert abs(union_pack["mean_jaccard_overlap"] - (4.0 / 28.0)) < 1e-5

        # Budget-capped union pack to 25% (32) or 18.75% (24)
        capped = pack_union_of_domains(
            profiles,
            domains=("systems_rust_code", "math_and_proofs"),
            max_experts_per_layer=24,
        )
        assert len(capped["selected_experts_by_layer"][0]) == 24
        _assert_strict_et(capped["generated_at_et"])

    def test_savings_estimator_and_gpu0_deployment_spec(self, tmp_path: Path) -> None:
        est_12_5 = estimate_submodel_savings(total_experts=128, kept_experts=16, gpu_vram_gb=32.0)
        est_25 = estimate_submodel_savings(total_experts=128, kept_experts=32, gpu_vram_gb=32.0)
        assert est_12_5["disk_reduction_pct"] > 80.0
        assert est_25["disk_reduction_pct"] > 68.0
        assert est_12_5["submodel_vram_gb"] < est_25["submodel_vram_gb"] < est_12_5["full_vram_gb"]
        assert est_12_5["fits_gpu0_submodel"] is True
        assert est_12_5["est_batched_decode_speedup_x"] > 2.0
        _assert_strict_et(est_12_5["generated_at_et"])

        dummy_manifest = {
            "domain_label": "systems_rust_code ∪ math_and_proofs",
            "output_dir": str(tmp_path / "submodel"),
            "output_safetensors_sha256": "sha256:deadbeef",
            "materialized_num_experts": 16,
        }
        spec_path = tmp_path / "gpu0_spec.json"
        spec = generate_gpu0_deployment_spec(dummy_manifest, est_12_5, out_path=spec_path)
        assert spec_path.is_file()
        assert spec["hardware_target"]["fits_gpu0"] is True
        assert spec["serving_config"]["num_experts"] == 16
        assert spec["spec_sha256"].startswith("sha256:")
        _assert_strict_et(spec["generated_at_et"])

    def test_document_modular_moe_loss_numpy_and_pytorch(self) -> None:
        # 4 documents, 8 tokens each, 8 experts
        # Modular routing: doc b routes strictly to experts {2b, 2b+1}
        modular = np.full((4, 8, 8), 1e-4, dtype=np.float32)
        for b in range(4):
            modular[b, :, 2 * b] = 0.5
            modular[b, :, 2 * b + 1] = 0.5
        modular /= modular.sum(axis=-1, keepdims=True)

        # Uniform routing: every token uses all 8 experts uniformly
        uniform = np.full((4, 8, 8), 1.0 / 8.0, dtype=np.float32)

        # Collapsed routing: every document collapses onto expert 0
        collapsed = np.full((4, 8, 8), 1e-4, dtype=np.float32)
        collapsed[:, :, 0] = 1.0
        collapsed /= collapsed.sum(axis=-1, keepdims=True)

        l_mod, m_mod = document_modular_moe_loss_numpy(modular)
        l_uni, m_uni = document_modular_moe_loss_numpy(uniform)
        l_col, m_col = document_modular_moe_loss_numpy(collapsed)

        assert l_mod < l_uni
        assert l_mod < l_col
        assert m_mod["normalized_modularity_score"] > 0.60
        assert m_uni["normalized_modularity_score"] < 0.01
        assert m_col["normalized_modularity_score"] < 0.01

        if TORCH_AVAILABLE:
            loss_fn = DocumentModularMoELoss(from_logits=False)
            t_mod = torch.tensor(modular, requires_grad=True)
            t_loss, t_metrics = loss_fn(t_mod, return_metrics=True)
            assert abs(float(t_loss.item()) - l_mod) < 1e-4
            assert abs(t_metrics["mutual_information_nats"] - m_mod["mutual_information_nats"]) < 1e-4
            t_loss.backward()
            assert t_mod.grad is not None and torch.isfinite(t_mod.grad).all()


# ===========================================================================
# WAVE 16: Automated NAS Wave-4 Auto-Miner & 27-Model Architecture Atlas
# ===========================================================================


class TestWave16NasWave4AutoMiner:
    def test_wave4_landing_watcher_and_paired_hy4_dispatch(self, tmp_path: Path) -> None:
        nas_dir = tmp_path / "hf-research"
        nas_dir.mkdir()
        # Create download_manifest.json with Wave-4 targets
        manifest = {
            "models": [
                {"name": "tencent--Hy4-base", "status": "completed", "local_dir": str(nas_dir / "Hy4-base")},
                {"name": "tencent--Hy4", "status": "completed", "local_dir": str(nas_dir / "Hy4")},
                {"name": "moonshotai--Kimi-K3.1-Pro", "status": "completed", "local_dir": str(nas_dir / "Kimi-K3.1-Pro")},
                {"name": "meituan--LongCat-2.5", "status": "downloading"},
                {"name": "Qwen--Qwen3.8-2.4T", "status": "queued"},
                {"name": "mistralai--Mistral-Large-4", "status": "completed", "local_dir": str(nas_dir / "Mistral-Large-4")},
                {"name": "nvidia--Nemotron-3-Ultra", "status": "completed", "local_dir": str(nas_dir / "Nemotron-3-Ultra")},
            ]
        }
        (nas_dir / "download_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

        watcher = Wave4LandingWatcher(nas_dir)
        res1 = watcher.scan_and_dispatch(persist_state=True)
        assert set(res1["landed_targets"]) == {
            "Hy4",
            "Hy4-base",
            "Kimi-K3.1-Pro",
            "Mistral-Large-4",
            "Nemotron-3-Ultra",
        }
        assert res1["target_statuses"]["LongCat-2.5"]["status"] == "DOWNLOADING"
        assert res1["target_statuses"]["Qwen3.8-2.4T"]["status"] == "QUEUED"

        job_types = {w["job_type"] for w in res1["dispatched_work_items"]}
        assert "pretrain_rl_weight_diff" in job_types
        assert "latent_moe_profile" in job_types
        assert "ssmax_scaling_law_mine" in job_types
        # Paired Hy4-base vs Hy4 diff must be highest priority (priority == 1)
        assert res1["dispatched_work_items"][0]["job_type"] == "pretrain_rl_weight_diff"
        assert res1["dispatched_work_items"][0]["target_models"] == ("Hy4-base", "Hy4")
        _assert_strict_et(res1["scanned_at_et"])

        # Re-scanning with no new landings must be idempotent (0 duplicate jobs)
        res2 = watcher.scan_and_dispatch(persist_state=True)
        assert res2["total_new_jobs"] == 0

    def test_zero_mmap_pretrain_rl_weight_diff_isolates_rl_layers(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _poison_mmap(monkeypatch)
        rng = np.random.default_rng(77)
        base_tensors: dict[str, np.ndarray] = {}
        rl_tensors: dict[str, np.ndarray] = {}

        # 6 layers: inject strong rank-2 RL reasoning update specifically into layers 4 & 5
        for l in range(6):
            w_attn = rng.standard_normal((24, 24)).astype(np.float32) * 0.1
            w_mlp = rng.standard_normal((24, 24)).astype(np.float32) * 0.1
            base_tensors[f"model.layers.{l}.self_attn.q_proj.weight"] = w_attn
            base_tensors[f"model.layers.{l}.mlp.down_proj.weight"] = w_mlp

            if l in (4, 5):
                u = rng.standard_normal((24, 2)).astype(np.float32)
                v = rng.standard_normal((2, 24)).astype(np.float32)
                rl_delta = (u @ v) * 0.25
            else:
                rl_delta = rng.standard_normal((24, 24)).astype(np.float32) * 0.002

            rl_tensors[f"model.layers.{l}.self_attn.q_proj.weight"] = w_attn + rl_delta
            rl_tensors[f"model.layers.{l}.mlp.down_proj.weight"] = w_mlp + rl_delta * 0.8

        base_dir = tmp_path / "Hy4-base"
        rl_dir = tmp_path / "Hy4"
        write_test_safetensors(base_dir / "model.safetensors", base_tensors)
        write_test_safetensors(rl_dir / "model.safetensors", rl_tensors)

        diff_report = compute_pretrain_rl_weight_diff(base_dir, rl_dir, top_svd_k=8)
        assert diff_report["zero_mmap_io_mode"] == "os.pread"
        assert diff_report["tensors_compared"] == 12
        assert set(diff_report["rl_reasoning_layers"]) == {4, 5}
        assert diff_report["peak_rl_layer"] in (4, 5)
        # Verify top-8 SVD singular values are present and capture ~100% energy on rank-2 RL layers
        l4_recs = [r for r in diff_report["per_tensor_diffs"] if r["layer_idx"] == 4]
        assert len(l4_recs[0]["svd_top8"]) == 8
        assert l4_recs[0]["svd_top8_energy_ratio"] > 0.99
        assert l4_recs[0]["effective_rank"] < 2.2
        _assert_strict_et(diff_report["computed_at_et"])

    def test_zero_mmap_mistral_ssmax_scaling_law_miner(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _poison_mmap(monkeypatch)
        ckpt_dir = tmp_path / "Mistral-Large-4"
        tensors: dict[str, np.ndarray] = {}
        num_layers = 9
        for l in range(num_layers):
            depth = l / float(num_layers - 1)
            # Known linear depth laws: s(d) = 0.25 + 0.40 * d, b(d) = 0.90 + 0.30 * d
            s_vec = np.full((8,), 0.25 + 0.40 * depth, dtype=np.float32)
            b_vec = np.full((8,), 0.90 + 0.30 * depth, dtype=np.float32)
            tensors[f"model.layers.{l}.self_attn.ssmax_scaling.s"] = s_vec
            tensors[f"model.layers.{l}.self_attn.ssmax_scaling.b"] = b_vec
        write_test_safetensors(ckpt_dir / "model.safetensors", tensors)

        law = mine_ssmax_scaling_law(ckpt_dir)
        assert law["zero_mmap_io_mode"] == "os.pread"
        assert law["num_ssmax_layers"] == 9
        assert abs(law["s_depth_law"]["slope"] - 0.40) < 1e-4
        assert abs(law["s_depth_law"]["intercept"] - 0.25) < 1e-4
        assert law["s_depth_law"]["r_squared"] > 0.9999
        assert abs(law["b_depth_law"]["slope"] - 0.30) < 1e-4
        assert abs(law["b_depth_law"]["intercept"] - 0.90) < 1e-4
        _assert_strict_et(law["mined_at_et"])

    def test_zero_mmap_latent_moe_checkpoint_profiler(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _poison_mmap(monkeypatch)
        ckpt_dir = tmp_path / "Nemotron-3-Ultra"
        rng = np.random.default_rng(55)
        tensors: dict[str, np.ndarray] = {}
        for l in range(2):
            tensors[f"model.layers.{l}.mlp.fc1_latent_proj.weight"] = rng.standard_normal((16, 64)).astype(np.float32)
            tensors[f"model.layers.{l}.mlp.fc2_latent_proj.weight"] = rng.standard_normal((64, 16)).astype(np.float32)
            tensors[f"model.layers.{l}.mlp.gate.e_score_correction_bias"] = rng.standard_normal((32,)).astype(np.float32) * 0.1
            tensors[f"model.layers.{l}.mlp.shared_expert.gate_proj.weight"] = rng.standard_normal((32, 64)).astype(np.float32)
            for e in range(32):
                tensors[f"model.layers.{l}.mlp.experts.{e}.down_proj.weight"] = rng.standard_normal((16, 32)).astype(np.float32)
        write_test_safetensors(ckpt_dir / "model.safetensors", tensors)

        prof = profile_latent_moe_checkpoint(ckpt_dir)
        assert prof["zero_mmap_io_mode"] == "os.pread"
        assert prof["d_model"] == 64
        assert prof["d_latent"] == 16
        assert abs(prof["latent_compression_ratio"] - 0.25) < 1e-6
        assert abs(prof["expert_param_compression_factor_x"] - 4.0) < 1e-4
        assert prof["expert_count"] == 32
        assert prof["has_shared_expert"] is True
        assert prof["e_score_correction_bias_global"]["num_layers_with_bias"] == 2
        _assert_strict_et(prof["profiled_at_et"])

    def test_27_model_architecture_atlas_and_depth_allocation_law(self, tmp_path: Path) -> None:
        assert len(CURATED_27_MODEL_REGISTRY) == 27
        # Verify live profile override works cleanly
        prof_dir = tmp_path / "profiles"
        prof_dir.mkdir()
        (prof_dir / "ai2-emo-1b14b-1t.static_profile.json").write_text(
            json.dumps({"router_modularity_q": 0.68, "redundant_pair_rate": 0.011}),
            encoding="utf-8",
        )

        atlas = build_nas_architecture_atlas(profiles_dir=prof_dir)
        assert atlas["total_models"] == 27
        assert atlas["live_profiles_ingested"] == 1
        assert atlas["router_modularity_ranking"][0]["model_id"] == "ai2-emo-1b14b-1t"
        assert atlas["router_modularity_ranking"][0]["router_modularity_q"] == 0.68
        assert atlas["motif_adoption"]["latent_moe_models"] >= 3
        assert atlas["motif_adoption"]["ssmax_scaling_models"] >= 2
        assert atlas["atlas_sha256"].startswith("sha256:")
        _assert_strict_et(atlas["generated_at_et"])

        depth_law = extract_depth_allocation_law(atlas)
        assert depth_law["models_analyzed"] == 27
        assert depth_law["laws"]["final_layer_full_attn_anchor_rate"] == 1.0
        assert 2.5 <= depth_law["laws"]["hybrid_linear_to_full_ratio"]["median"] <= 5.0
        assert depth_law["cere_arch_0009_alignment"]["uses_4_to_1_hybrid_kda"] is True
        _assert_strict_et(depth_law["extracted_at_et"])

    def test_checkpoint_audit_rs_match_arm_drafter(self) -> None:
        unbound = [
            "model.layers.0.self_attn.ssmax_scaling.s",
            "model.layers.1.self_attn.ssmax_scaling.s",
            "model.layers.0.self_attn.ssmax_scaling.b",
            "model.layers.0.mlp.fc1_latent_proj.weight",
            "model.layers.3.mlp.fc1_latent_proj.weight",
            "model.layers.0.mlp.gate.e_score_correction_bias",
            "model.layers.0.ffn.gate.tid2eid",
            "model.layers.2.hc_head_base",
            "model.layers.4.mlp.experts.0.latent_gate_proj.weight",
            "model.layers.4.mlp.experts.17.latent_gate_proj.weight",
        ]
        draft = draft_checkpoint_audit_match_arms(unbound, model_family="CERE-ARCH-0009")
        assert draft["input_unbound_count"] == 10
        assert draft["deduplicated_arm_count"] == 7
        rust_code = draft["rust_match_snippet"]
        assert "CapabilitySubsystem::AttentionAndNorms" in rust_code
        assert "CapabilitySubsystem::MoeExperts" in rust_code
        assert "CapabilitySubsystem::MoeRouterAndSharedExpert" in rust_code
        assert "CapabilitySubsystem::DepthAndResidualMixing" in rust_code
        assert "make_ct(" in rust_code
        assert "ssmax_scaling.s" in rust_code
        assert "fc1_latent_proj.weight" in rust_code
        assert "assert_eq!(classify_tensor(" in draft["rust_unit_test_snippet"]
        _assert_strict_et(draft["drafted_at_et"])

    def test_h10_h11_pytorch_hypothesis_script_generator_and_execution(self, tmp_path: Path) -> None:
        bundle = generate_h10_h11_hypothesis_scripts(
            ssmax_law={"s_global_mean": 0.52, "b_global_mean": 1.05},
            latent_moe_profile={"latent_compression_ratio": 0.3333, "expert_count": 12},
            out_dir=tmp_path / "hypotheses",
        )
        assert set(bundle["scripts"].keys()) == {"H10", "H11"}
        for key in ("H10", "H11"):
            src = bundle["scripts"][key]["source"]
            ast.parse(src)
            script_path = Path(bundle["scripts"][key]["path"])
            assert script_path.is_file()

            if TORCH_AVAILABLE:
                proc = subprocess.run(
                    [sys.executable, str(script_path), "--micro"],
                    capture_output=True,
                    text=True,
                    timeout=30,
                    check=True,
                )
                verdict = json.loads(proc.stdout)
                assert verdict["hypothesis"] == key
                assert verdict["passed"] is True
                _assert_strict_et(verdict["evaluated_at_et"])
