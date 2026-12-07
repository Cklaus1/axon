#!/usr/bin/env python3
"""Wave 43 comprehensive real-PyTorch unit tests for the Qwen4-35B-A3B Maximization Stack.

Covers all 6 Pillars (Tier 1 #1-#5 + Tier 2 #6), the Qwen3.8 -> Qwen4-35B-A3B shape delta
blueprint, safety invariants (prod :18307 / cere-t4 hard-block, baseline file guard, Eastern
Time timestamps), and CLI entrypoints.  Zero mocks; real PyTorch tensors & autograd throughout.
"""

from __future__ import annotations

import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

_REPO_ROOT = str(Path(__file__).resolve().parents[1])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from tools.cere_intelligence.wave43_qwen4_maximization_stack import (  # noqa: E402
    ET,
    QWEN4_CANONICAL_DOMAINS,
    QWEN4_EDITSWAP_PROJ_SUFFIXES,
    QWEN4_EXP_MODEL_TYPE,
    QWEN4_FULL_ATTN_LAYER_IDS,
    QWEN4_HIDDEN_SIZE,
    QWEN4_LINEAR_ATTN_LAYER_IDS,
    QWEN4_MODEL_TYPE,
    QWEN4_NUM_LAYERS,
    QWEN4_PLE_LAYER_ID,
    WAVE,
    DarkKnowledgeRule,
    LinearAttnMutationBlockedError,
    LoRALinearAdapter,
    MicroFullAttnLayer,
    MicroGdnLayer,
    ProdEndpointBlockedError,
    Qwen4AdaptiveConfidenceLoopBlock,
    Qwen4DFlashBlockDrafter,
    Qwen4FullAttnGrpoEditSwap,
    Qwen4MaximizationBlueprint,
    Qwen4PleDarkKnowledgeInjector,
    Qwen4PleHostOffloadIndex,
    Qwen4PostTrainDflyHead,
    UnverifiedRuleError,
    assert_not_prod_endpoint,
    assert_safe_output_path,
    compute_ece,
    compute_grpo_loss,
    compute_qwen4_vram_ram_budget,
    compute_roc_auc,
    dequantize_rows_symmetric,
    hash_3gram_tokens,
    main,
    now_et_iso,
    now_et_str,
    prove_lossless_distribution_identity,
    quantize_rows_symmetric,
    qwen4_full_attn_target_names,
    run_demo,
    run_self_test,
    select_qwen4_full_attn_targets,
    validate_no_linear_attn_targets,
    verify_draft_block_lossless,
)


# ===========================================================================
# 1. Safety Invariants, Eastern Time, and Exact Qwen4 Constants
# ===========================================================================


class TestSafetyAndConstants:
    def test_eastern_time_only_and_naive_refused(self) -> None:
        stamp = now_et_str()
        iso = now_et_iso()
        assert "UTC" not in stamp
        assert stamp.endswith(("EST", "EDT"))
        assert iso.endswith(("-05:00", "-04:00"))

        aware_utc = datetime(2026, 12, 7, 12, 0, 0, tzinfo=timezone.utc)
        assert now_et_str(aware_utc) == "2026-12-07 07:00:00 EST"

        with pytest.raises(ValueError, match="naive"):
            now_et_str(datetime(2026, 12, 7, 12, 0, 0))
        with pytest.raises(TypeError):
            now_et_str("2026-12-07")  # type: ignore[arg-type]

    @pytest.mark.parametrize(
        "target",
        [
            18307,
            "18307",
            "http://127.0.0.1:18307/v1",
            "http://[::1]:18307/v1",
            "http://localhost:018307/chat",
            "cere-t4",
            "cere-t4.service",
        ],
    )
    def test_prod_endpoint_hard_blocked(self, target: str | int) -> None:
        with pytest.raises(ProdEndpointBlockedError):
            assert_not_prod_endpoint(target)

    def test_dev_endpoints_allowed_and_bool_rejected(self) -> None:
        assert_not_prod_endpoint(18308)
        assert_not_prod_endpoint("http://127.0.0.1:18309/v1")
        assert_not_prod_endpoint("http://127.0.0.1:183070/v1")
        with pytest.raises(TypeError):
            assert_not_prod_endpoint(True)  # type: ignore[arg-type]

    def test_protected_baseline_path_hard_blocked(self, tmp_path: Path) -> None:
        with pytest.raises(PermissionError):
            assert_safe_output_path(tmp_path / "axon_tools_perf_baseline.json")
        safe = tmp_path / "wave43_receipt.json"
        assert assert_safe_output_path(safe) == safe

    def test_qwen4_exact_40_layer_partition(self) -> None:
        assert QWEN4_NUM_LAYERS == 40
        assert QWEN4_FULL_ATTN_LAYER_IDS == (3, 7, 11, 15, 19, 23, 27, 31, 35, 39)
        assert len(QWEN4_FULL_ATTN_LAYER_IDS) == 10
        assert len(QWEN4_LINEAR_ATTN_LAYER_IDS) == 30
        assert set(QWEN4_FULL_ATTN_LAYER_IDS).isdisjoint(set(QWEN4_LINEAR_ATTN_LAYER_IDS))
        assert sorted(QWEN4_FULL_ATTN_LAYER_IDS + QWEN4_LINEAR_ATTN_LAYER_IDS) == list(range(40))
        assert QWEN4_PLE_LAYER_ID == 2
        assert QWEN4_HIDDEN_SIZE == 2048


# ===========================================================================
# 2. Pillar 1: Qwen4PleHostOffloadIndex
# ===========================================================================


class TestPillar1PleHostOffload:
    def test_exact_vram_ram_budget_105_84_to_22_36_gib(self) -> None:
        bf16_res = compute_qwen4_vram_ram_budget(
            backbone_precision="bf16",
            ple_precision="bf16",
            ple_host_offload=False,
            kv_gdn_overhead_gib=0.0,
        )
        assert abs(bf16_res.total_bf16_gib - 105.84) < 0.05
        assert abs(bf16_res.total_vram_gib - 105.84) < 0.05
        assert bf16_res.ple_host_ram_gib == 0.0

        fp8_off = compute_qwen4_vram_ram_budget(
            backbone_precision="fp8",
            ple_precision="fp8",
            ple_host_offload=True,
            kv_gdn_overhead_gib=2.0,
        )
        assert fp8_off.ple_vram_gib == 0.0
        assert 33.0 <= fp8_off.total_vram_gib <= 36.5
        assert 18.5 <= fp8_off.ple_host_ram_gib <= 20.0
        assert fp8_off.vram_reduction_ratio > 2.9

        fp4_off = compute_qwen4_vram_ram_budget(
            backbone_precision="nvfp4",
            ple_precision="int8",
            ple_host_offload=True,
            kv_gdn_overhead_gib=3.0,
        )
        assert fp4_off.ple_vram_gib == 0.0
        assert 20.5 <= fp4_off.total_vram_gib <= 23.5
        assert fp4_off.vram_reduction_ratio > 4.5

        with pytest.raises(ValueError):
            compute_qwen4_vram_ram_budget(backbone_precision="fp3")
        with pytest.raises(ValueError):
            compute_qwen4_vram_ram_budget(ple_precision="int2")

    def test_causal_3gram_hashing_zero_future_leakage(self) -> None:
        ids_a = torch.tensor([[10, 20, 30, 40, 50, 60]])
        ids_b = torch.tensor([[10, 20, 30, 999, 888, 777]])
        h_a = hash_3gram_tokens(ids_a, num_buckets=4096)
        h_b = hash_3gram_tokens(ids_b, num_buckets=4096)
        assert torch.equal(h_a[:, :3], h_b[:, :3])
        assert not torch.equal(h_a[:, 3:], h_b[:, 3:])

        # Multi-head 3-gram hashing (Qwen4 heads_per_ngram=8)
        mh = hash_3gram_tokens(ids_a, num_buckets=4096, heads_per_ngram=8)
        assert mh.shape == (1, 6, 8)
        assert int(mh.min().item()) >= 0
        assert int(mh.max().item()) < 4096

    def test_int8_symmetric_per_row_quant_dequant_accuracy(self) -> None:
        torch.manual_seed(7)
        w = torch.randn(128, 64) * torch.linspace(0.05, 3.0, 128).unsqueeze(-1)
        q, scales = quantize_rows_symmetric(w, mode="int8")
        assert q.dtype == torch.int8
        assert scales.shape == (128,)
        deq = dequantize_rows_symmetric(q, scales)
        cos = F.cosine_similarity(w.reshape(-1), deq.reshape(-1), dim=0).item()
        assert cos > 0.9999
        rel_err = (w - deq).abs().mean().item() / w.abs().mean().item()
        assert rel_err < 0.01

    def test_fp8_symmetric_per_row_quant_dequant_accuracy(self) -> None:
        torch.manual_seed(11)
        w = torch.randn(128, 64) * torch.linspace(0.1, 2.5, 128).unsqueeze(-1)
        q, scales = quantize_rows_symmetric(w, mode="fp8")
        assert q.dtype == torch.float8_e4m3fn
        deq = dequantize_rows_symmetric(q, scales)
        cos = F.cosine_similarity(w.reshape(-1), deq.reshape(-1), dim=0).item()
        assert cos > 0.998

        with Qwen4PleHostOffloadIndex(
            d_model=64, num_buckets=256, heads_per_ngram=4, quant_mode="fp8", seed=11
        ) as ple:
            assert ple.host_table_device.type == "cpu"
            ids = torch.randint(0, 1000, (2, 10))
            out = ple(torch.randn(2, 10, 64), ids)
            assert out.shape == (2, 10, 64)
            assert torch.isfinite(out).all()

    def test_unique_row_lookup_matches_naive_full_dequant(self) -> None:
        torch.manual_seed(13)
        ple = Qwen4PleHostOffloadIndex(d_model=32, num_buckets=128, quant_mode="int8", seed=13)
        raw = torch.randn(128, 32)
        ple.load_float_table(raw)
        ids = torch.tensor([[5, 5, 12, 5, 12, 99], [12, 99, 5, 5, 12, 5]])
        buckets = hash_3gram_tokens(ids, num_buckets=128)
        got = ple.lookup_buckets(buckets)

        # Reference full dequantization
        full_deq = dequantize_rows_symmetric(ple._host_table, ple._host_scales)  # type: ignore[arg-type]
        ref = F.embedding(buckets, full_deq)
        assert torch.allclose(got, ref, atol=1e-6)
        assert ple.host_table_nbytes == (128 * 32 * 1) + (128 * 4)

    def test_async_prefetch_matches_sync_forward_bitwise(self) -> None:
        torch.manual_seed(17)
        with Qwen4PleHostOffloadIndex(
            d_model=32, num_buckets=256, heads_per_ngram=4, quant_mode="int8", seed=17
        ) as ple:
            ids = torch.randint(0, 500, (3, 12))
            hidden = torch.randn(3, 12, 32)
            sync_out = ple(hidden, ids)
            handle = ple.prefetch_async(ids)
            assert handle.input_shape == (3, 12)
            assert handle.unique_rows_requested >= 1
            async_out = ple(hidden, ids, prefetch_handle=handle)
            assert torch.equal(sync_out, async_out)
        assert ple._executor is None

    def test_layer2_ple_strictly_causal_conv_and_gate(self) -> None:
        torch.manual_seed(19)
        ple = Qwen4PleHostOffloadIndex(d_model=32, num_buckets=128, quant_mode="fp32", seed=19)
        ids_a = torch.tensor([[1, 2, 3, 4, 5, 6, 7, 8]])
        ids_b = ids_a.clone()
        ids_b[:, 5:] = torch.tensor([[90, 91, 92]])
        h_a = torch.randn(1, 8, 32)
        h_b = h_a.clone()
        h_b[:, 5:, :] = torch.randn(1, 3, 32)

        out_a = ple(h_a, ids_a)
        out_b = ple(h_b, ids_b)
        assert float((out_a[:, :5] - out_b[:, :5]).abs().max().item()) == 0.0
        assert float((out_a[:, 5:] - out_b[:, 5:]).abs().max().item()) > 0.0

    def test_layer2_ple_gate_backward_gradients_finite_and_table_on_cpu(self) -> None:
        torch.manual_seed(23)
        ple = Qwen4PleHostOffloadIndex(d_model=32, num_buckets=128, quant_mode="int8", seed=23)
        ids = torch.randint(0, 200, (2, 6))
        h = torch.randn(2, 6, 32, requires_grad=True)
        out = ple(h, ids)
        out.pow(2).mean().backward()
        assert h.grad is not None and torch.isfinite(h.grad).all()
        for name, param in ple.named_parameters():
            assert param.grad is not None, f"missing grad for {name}"
            assert torch.isfinite(param.grad).all()
        assert ple.host_table_device.type == "cpu"


# ===========================================================================
# 3. Pillar 2: Qwen4DFlashBlockDrafter + Lossless Speculative Verification
# ===========================================================================


class TestPillar2DFlashDrafter:
    def test_pure_bidirectional_attention_zero_gdn_layers(self) -> None:
        drafter = Qwen4DFlashBlockDrafter(
            vocab_size=128, d_model=64, target_d_model=128, num_layers=4, num_heads=4, block_size=8
        )
        assert len(drafter.blocks) == 4
        for blk in drafter.blocks:
            assert blk.is_causal is False
            assert blk.layer_type == "bidirectional_full_attention"
        for name, mod in drafter.named_modules():
            assert "linear_attn" not in name.lower()
            assert not isinstance(mod, MicroGdnLayer)

    def test_true_bidirectionality_last_token_affects_first_token(self) -> None:
        torch.manual_seed(29)
        drafter = Qwen4DFlashBlockDrafter(vocab_size=64, d_model=32, num_layers=2, num_heads=4, block_size=6)
        drafter.eval()
        target_h = torch.randn(1, 5, 32)
        toks_a = torch.tensor([[1, 2, 3, 4, 5, 6]])
        toks_b = torch.tensor([[1, 2, 3, 4, 5, 42]])
        logits_a = drafter(toks_a, target_h)
        logits_b = drafter(toks_b, target_h)
        # Bidirectional self-attention MUST let position 5 influence position 0
        assert float((logits_a[:, 0] - logits_b[:, 0]).abs().max().item()) > 1e-5

    def test_draft_block_single_and_multistep_and_training_grads(self) -> None:
        torch.manual_seed(31)
        drafter = Qwen4DFlashBlockDrafter(
            vocab_size=64, d_model=32, target_d_model=48, num_layers=2, num_heads=4, block_size=8
        )
        target_h = torch.randn(2, 6, 48)
        target_h_copy = target_h.clone()
        gen = torch.Generator(device="cpu").manual_seed(31)

        ids1, probs1 = drafter.draft_block(target_h, block_size=8, num_denoise_steps=1, generator=gen)
        ids2, probs2 = drafter.draft_block(target_h, block_size=6, num_denoise_steps=3, generator=gen)
        assert ids1.shape == (2, 8) and probs1.shape == (2, 8, 64)
        assert ids2.shape == (2, 6) and probs2.shape == (2, 6, 64)
        assert torch.allclose(probs1.sum(dim=-1), torch.ones(2, 8), atol=1e-5)
        assert torch.equal(target_h, target_h_copy)  # Target states untouched

        # Real autograd backward pass
        logits = drafter(ids1, target_h)
        loss = F.cross_entropy(logits.reshape(-1, 64), ids1.reshape(-1))
        loss.backward()
        for name, p in drafter.named_parameters():
            assert p.grad is not None, f"missing grad on {name}"
            assert torch.isfinite(p.grad).all()

    def test_verify_lossless_full_accept_and_bonus_token(self) -> None:
        torch.manual_seed(37)
        k, v = 6, 16
        q = F.softmax(torch.randn(k, v), dim=-1)
        bonus_p = F.softmax(torch.randn(1, v), dim=-1)
        p_with_bonus = torch.cat([q, bonus_p], dim=0)
        draft_ids = torch.argmax(q, dim=-1)
        gen = torch.Generator(device="cpu").manual_seed(37)

        res = verify_draft_block_lossless(draft_ids, q, p_with_bonus, generator=gen)
        assert res.accepted_draft_count == k
        assert res.rejected_at is None
        assert res.bonus_token_sampled is True
        assert res.emitted_tokens.shape == (k + 1,)
        assert torch.equal(res.emitted_tokens[:k], draft_ids)

        # Without bonus distribution (shape K, V)
        res_no_bonus = verify_draft_block_lossless(draft_ids, q, q, generator=gen)
        assert res_no_bonus.accepted_draft_count == k
        assert res_no_bonus.bonus_token_sampled is False
        assert res_no_bonus.emitted_tokens.shape == (k,)

    def test_verify_lossless_disjoint_support_rejects_and_corrects(self) -> None:
        # Draft puts 100% mass on tokens 0..3; target puts 100% mass on tokens 4..7
        q = torch.tensor([[0.25, 0.25, 0.25, 0.25, 0.0, 0.0, 0.0, 0.0]] * 4)
        p = torch.tensor([[0.0, 0.0, 0.0, 0.0, 0.25, 0.25, 0.25, 0.25]] * 5)
        draft_ids = torch.tensor([0, 1, 2, 3])
        gen = torch.Generator(device="cpu").manual_seed(41)
        for _ in range(30):
            res = verify_draft_block_lossless(draft_ids, q, p, generator=gen)
            assert res.accepted_draft_count == 0
            assert res.rejected_at == 0
            assert res.bonus_token_sampled is False
            assert res.emitted_tokens.shape == (1,)
            assert int(res.emitted_tokens[0].item()) in (4, 5, 6, 7)

    def test_prove_lossless_distribution_identity_mismatched_distributions(self) -> None:
        gen = torch.Generator(device="cpu").manual_seed(43)
        k, v = 4, 12
        # Deliberately divergent temperatures so rejection happens frequently
        logits_base = torch.randn(k, v, generator=gen)
        q = F.softmax(logits_base * 0.5, dim=-1)
        p = F.softmax(logits_base * 1.8 + torch.randn(k, v, generator=gen) * 0.6, dim=-1)

        proof = prove_lossless_distribution_identity(q, p, n_samples=25_000, seed=43)
        assert proof.analytical_max_abs_error < 1e-6
        assert proof.analytical_tv_distance < 1e-6
        assert proof.empirical_tv_distance < 0.02
        assert proof.is_lossless is True

    def test_drafter_and_verifier_validation_errors(self) -> None:
        drafter = Qwen4DFlashBlockDrafter(vocab_size=16, d_model=16, num_layers=1, num_heads=2, block_size=4)
        with pytest.raises(ValueError):
            drafter(torch.zeros(1, 5, dtype=torch.long), torch.zeros(1, 3, 16))
        with pytest.raises(ValueError):
            verify_draft_block_lossless(torch.tensor([99]), torch.ones(1, 4) / 4, torch.ones(1, 4) / 4)
        with pytest.raises(ValueError):
            verify_draft_block_lossless(torch.tensor([0]), torch.tensor([[-0.1, 1.1]]), torch.tensor([[0.5, 0.5]]))


# ===========================================================================
# 4. Pillar 3: Qwen4PostTrainDflyHead
# ===========================================================================


class TestPillar3PostTrainDflyHead:
    def test_default_qwen4_d_model_2048_and_forward_shapes(self) -> None:
        head_2048 = Qwen4PostTrainDflyHead()
        assert head_2048.d_model == 2048
        h = torch.randn(1, 3, 2048)
        out = head_2048(h)
        assert out["corrected_hidden"].shape == (1, 3, 2048)
        assert out["token_confidence"].shape == (1, 3)
        assert out["sequence_confidence"].shape == (1,)
        assert bool(((out["token_confidence"] > 0.0) & (out["token_confidence"] < 1.0)).all())
        # Zero-init residual_scale preserves hidden states at step 0
        assert float((out["corrected_hidden"] - h).abs().max().item()) == 0.0

    def test_frozen_backbone_post_training_zero_backbone_delta(self) -> None:
        torch.manual_seed(47)
        d, v = 32, 16
        backbone = nn.Sequential(nn.Linear(d, d), nn.SiLU(), nn.Linear(d, d))
        lm_head = nn.Linear(d, v, bias=False)
        for p in lm_head.parameters():
            p.requires_grad_(False)
        frozen_count = Qwen4PostTrainDflyHead.freeze_backbone(backbone)
        assert frozen_count == 4
        backbone_before = {k: p.detach().clone() for k, p in backbone.named_parameters()}

        dfly = Qwen4PostTrainDflyHead(d_model=d, corr_hidden_dim=32, conf_hidden_dim=16)
        opt = torch.optim.Adam(dfly.parameters(), lr=0.05)

        x = torch.randn(4, 10, d)
        labels = torch.randint(0, v, (4, 10))
        losses: list[float] = []
        for _ in range(15):
            opt.zero_grad(set_to_none=True)
            with torch.no_grad():
                h = backbone(x)
                lm_logits = lm_head(h)
            out = dfly(h)
            loss = dfly.compute_calibration_loss(out["confidence_logits"], lm_logits, labels)
            loss.backward()
            opt.step()
            losses.append(float(loss.item()))

        assert losses[-1] < losses[0]
        # Every frozen backbone weight must have EXACT 0.0 delta
        for name, p in backbone.named_parameters():
            assert p.grad is None
            assert float((p.detach() - backbone_before[name]).abs().max().item()) == 0.0

    def test_calibration_loss_all_ignored_returns_connected_finite_zero(self) -> None:
        dfly = Qwen4PostTrainDflyHead(d_model=16, corr_hidden_dim=16, conf_hidden_dim=8)
        out = dfly(torch.randn(2, 5, 16))
        lm_logits = torch.randn(2, 5, 10)
        labels = torch.full((2, 5), -100, dtype=torch.long)
        loss = dfly.compute_calibration_loss(out["confidence_logits"], lm_logits, labels)
        assert float(loss.item()) == 0.0
        loss.backward()
        assert dfly.conf_fc2.weight.grad is not None
        assert torch.isfinite(dfly.conf_fc2.weight.grad).all()

    def test_early_exit_controller_compute_savings(self) -> None:
        high_conf = torch.tensor([[0.95, 0.90, 0.92, 0.88]])
        dec_high = Qwen4PostTrainDflyHead.decide_early_exit(high_conf, threshold=0.85, exit_layer=20, total_layers=40)
        assert dec_high.exit_fraction == 1.0
        assert math.isclose(dec_high.estimated_compute_ratio, 0.5, rel_tol=1e-6)

        mixed_conf = torch.tensor([[0.95, 0.20, 0.90, 0.10]])
        dec_mix = Qwen4PostTrainDflyHead.decide_early_exit(mixed_conf, threshold=0.85, exit_layer=20, total_layers=40)
        assert dec_mix.exit_fraction == 0.5
        assert math.isclose(dec_mix.estimated_compute_ratio, 0.75, rel_tol=1e-6)

    def test_adaptive_draft_length_monotonic(self) -> None:
        confs = [0.0, 0.25, 0.5, 0.75, 1.0]
        lens = [Qwen4PostTrainDflyHead.adapt_draft_length(c, min_len=2, max_len=16, base_len=8) for c in confs]
        assert lens[0] == 2
        assert lens[2] == 8
        assert lens[-1] == 16
        assert lens == sorted(lens)

    def test_exact_roc_auc_with_ties(self) -> None:
        assert math.isclose(compute_roc_auc([0.9, 0.8, 0.2, 0.1], [1, 1, 0, 0]), 1.0, abs_tol=1e-12)
        assert math.isclose(compute_roc_auc([0.1, 0.2, 0.8, 0.9], [1, 1, 0, 0]), 0.0, abs_tol=1e-12)
        assert math.isclose(compute_roc_auc([0.5, 0.5, 0.5, 0.5], [1, 0, 1, 0]), 0.5, abs_tol=1e-12)
        # Hand-verified partial tie: scores [0.1, 0.5, 0.5, 0.9], labels [0, 0, 1, 1]
        # ranks: [1, 2.5, 2.5, 4] -> pos rank sum = 6.5 -> U = 6.5 - 3 = 3.5 -> AUC = 3.5 / 4 = 0.875
        assert math.isclose(compute_roc_auc([0.1, 0.5, 0.5, 0.9], [0, 0, 1, 1]), 0.875, abs_tol=1e-12)
        with pytest.raises(ValueError):
            compute_roc_auc([0.5, 0.6], [1, 1])

    def test_exact_ece_calibration_error(self) -> None:
        # Perfectly calibrated: bin [0.0,0.1] has 0/10 positives (conf=0.0), bin (0.9,1.0] has 10/10 (conf=1.0)
        assert math.isclose(compute_ece([0.0, 0.0, 1.0, 1.0], [0, 0, 1, 1], num_bins=10), 0.0, abs_tol=1e-12)
        # Maximally miscalibrated
        assert math.isclose(compute_ece([0.0, 0.0, 1.0, 1.0], [1, 1, 0, 0], num_bins=10), 1.0, abs_tol=1e-12)
        # Two bins: [0.2, 0.2] with labels [0, 1] -> |0.5 - 0.2| = 0.3; [0.8, 0.8] with [1, 1] -> |1.0 - 0.8| = 0.2
        # Weighted ECE = 0.5 * 0.3 + 0.5 * 0.2 = 0.25
        assert math.isclose(compute_ece([0.2, 0.2, 0.8, 0.8], [0, 1, 1, 1], num_bins=5), 0.25, abs_tol=1e-12)


# ===========================================================================
# 5. Pillar 4: Qwen4FullAttnGrpoEditSwap
# ===========================================================================


class TestPillar4FullAttnGrpoEditSwap:
    def test_strict_10_layer_full_attn_selector_excludes_all_30_gdn_layers(self) -> None:
        # Build synthetic complete 40-layer Qwen4 module list
        all_modules: list[str] = ["model.embed_tokens", "model.layers.2.ple.value_proj"]
        for i in range(40):
            if i in QWEN4_FULL_ATTN_LAYER_IDS:
                for p in ("q_proj", "k_proj", "v_proj", "o_proj"):
                    all_modules.append(f"model.layers.{i}.self_attn.{p}")
            else:
                for p in ("q_proj", "k_proj", "v_proj", "o_proj", "in_proj_qkv"):
                    all_modules.append(f"model.layers.{i}.linear_attn.{p}")
            all_modules.append(f"model.layers.{i}.mlp.gate")

        selected = select_qwen4_full_attn_targets(all_modules)
        assert len(selected) == 30  # 10 Full-Attn layers x 3 projections (q, v, o)
        assert all("linear_attn" not in s for s in selected)
        assert all("k_proj" not in s for s in selected)
        for lid in QWEN4_FULL_ATTN_LAYER_IDS:
            for suf in QWEN4_EDITSWAP_PROJ_SUFFIXES:
                assert f"model.layers.{lid}.self_attn.{suf}" in selected

    def test_linear_attn_gdn_layers_strictly_hard_blocked(self) -> None:
        # Every single one of the 30 GDN layers must raise LinearAttnMutationBlockedError
        for gdn_lid in QWEN4_LINEAR_ATTN_LAYER_IDS:
            with pytest.raises(LinearAttnMutationBlockedError):
                qwen4_full_attn_target_names([gdn_lid])
            with pytest.raises(LinearAttnMutationBlockedError):
                validate_no_linear_attn_targets([f"layers.{gdn_lid}.linear_attn.q_proj"])
            with pytest.raises(LinearAttnMutationBlockedError):
                validate_no_linear_attn_targets([f"layers.{gdn_lid}.self_attn.q_proj"])

        with pytest.raises(LinearAttnMutationBlockedError):
            Qwen4FullAttnGrpoEditSwap(d_model=32, layer_ids=(0, 3))
        with pytest.raises(LinearAttnMutationBlockedError):
            validate_no_linear_attn_targets(["layers.3.self_attn.k_proj"])

    def test_canonical_domains_and_zero_delta_init(self) -> None:
        es = Qwen4FullAttnGrpoEditSwap(d_model=32, rank=4)
        assert es.list_domains() == QWEN4_CANONICAL_DOMAINS
        assert len(es.target_names) == 30
        for dom in QWEN4_CANONICAL_DOMAINS:
            adapter = es.get_adapter(dom, 3, "q_proj")
            assert adapter.rank == 4
            assert float(adapter.delta_weight().abs().max().item()) == 0.0

    def test_domain_hot_swap_zero_cross_domain_bleed(self) -> None:
        torch.manual_seed(53)
        d = 32
        es = Qwen4FullAttnGrpoEditSwap(d_model=d, rank=4, layer_ids=(3, 7))
        base_w = torch.randn(d, d)
        x = torch.randn(2, 5, d)
        base_out = F.linear(x, base_w)

        # Mutate ONLY coding domain layer 3 q_proj adapter
        coding_adapter = es.get_adapter("coding", 3, "q_proj")
        with torch.no_grad():
            coding_adapter.lora_b.fill_(0.25)

        es.swap_domain("coding")
        out_coding = es.forward_proj(3, "q_proj", x, base_w)
        assert float((out_coding - base_out).abs().max().item()) > 1e-3

        # Swapping to gpu_cuda or None must yield exact base_out (0.0 bleed)
        es.swap_domain("gpu_cuda")
        out_cuda = es.forward_proj(3, "q_proj", x, base_w)
        assert float((out_cuda - base_out).abs().max().item()) == 0.0

        es.swap_domain(None)
        out_none = es.forward_proj(3, "q_proj", x, base_w)
        assert float((out_none - base_out).abs().max().item()) == 0.0

    def test_deepseek_r1_unbiased_reverse_kl_exact_formula(self) -> None:
        cur = torch.tensor([[-1.0, -2.0, -0.5], [-1.5, -0.8, -1.2]])
        old = cur.clone()
        rewards = torch.tensor([1.0, 1.0])  # identical -> zero advantages

        # Exact 0.0 when ref == cur
        out_zero = compute_grpo_loss(cur, old, cur.clone(), rewards, kl_coef=1.0)
        assert float(out_zero.kl_penalty.item()) == 0.0
        assert float(out_zero.loss.item()) == 0.0

        # Non-zero shift: verify exact exp(ref - cur) - (ref - cur) - 1 > 0
        ref = cur + torch.tensor([[0.3, -0.4, 0.7], [-0.2, 0.5, -0.6]])
        d = ref - cur
        expected_kl = (torch.exp(d) - d - 1.0).mean().item()
        out_shift = compute_grpo_loss(cur, old, ref, rewards, kl_coef=1.0)
        assert out_shift.kl_penalty.item() > 0.0
        assert math.isclose(float(out_shift.kl_penalty.item()), expected_kl, rel_tol=1e-6)

    def test_grpo_surrogate_clipping_and_response_mask(self) -> None:
        old = torch.zeros(4, 6)
        # Large shift on cur -> ratio = exp(0.8) ~= 2.225 > 1 + 0.2 -> must clip!
        cur = torch.full((4, 6), 0.8)
        ref = torch.zeros(4, 6)
        rewards = torch.tensor([2.0, 1.0, -1.0, -2.0])
        mask = torch.tensor(
            [
                [1, 1, 1, 0, 0, 0],
                [1, 1, 1, 1, 0, 0],
                [1, 1, 0, 0, 0, 0],
                [1, 1, 1, 1, 1, 1],
            ],
            dtype=torch.float32,
        )
        out = compute_grpo_loss(cur, old, ref, rewards, response_mask=mask, clip_eps=0.2, kl_coef=0.04)
        assert out.clip_fraction > 0.99
        assert math.isclose(float(out.advantages[:, 0].mean().item()), 0.0, abs_tol=1e-5)
        assert torch.isfinite(out.loss)

    def test_grpo_end_to_end_finite_gradients_into_lora_adapters(self) -> None:
        torch.manual_seed(59)
        d, v, g, t = 32, 16, 4, 6
        es = Qwen4FullAttnGrpoEditSwap(d_model=d, rank=4, layer_ids=(3, 7))
        es.swap_domain("security_crypto")
        base_q = torch.randn(d, d)
        lm_head = nn.Linear(d, v, bias=False)
        for p in lm_head.parameters():
            p.requires_grad_(False)

        x = torch.randn(g, t, d)
        targets = torch.randint(0, v, (g, t))
        rewards = torch.tensor([1.5, 0.5, -0.5, -1.5])

        with torch.no_grad():
            ref_logits = lm_head(F.linear(x, base_q))
            ref_lp = F.log_softmax(ref_logits, dim=-1).gather(-1, targets.unsqueeze(-1)).squeeze(-1)
            old_lp = ref_lp.clone()

        opt = torch.optim.Adam(es.domain_parameters("security_crypto"), lr=1e-2)
        opt.zero_grad(set_to_none=True)
        h_q = es.forward_proj(3, "q_proj", x, base_q)
        cur_logits = lm_head(h_q)
        cur_lp = F.log_softmax(cur_logits, dim=-1).gather(-1, targets.unsqueeze(-1)).squeeze(-1)
        grpo = compute_grpo_loss(cur_lp, old_lp, ref_lp, rewards, clip_eps=0.2, kl_coef=0.04)
        grpo.loss.backward()

        q_adapter = es.get_adapter("security_crypto", 3, "q_proj")
        assert q_adapter.lora_b.grad is not None
        assert torch.isfinite(q_adapter.lora_b.grad).all()
        assert float(q_adapter.lora_b.grad.abs().max().item()) > 0.0
        opt.step()
        # After 1 step, delta weight is non-zero and finite
        dw = q_adapter.delta_weight()
        assert torch.isfinite(dw).all() and float(dw.abs().max().item()) > 0.0

    def test_domain_registry_error_paths(self) -> None:
        es = Qwen4FullAttnGrpoEditSwap(d_model=16, layer_ids=(3,))
        with pytest.raises(ValueError):
            es.register_domain("coding")  # duplicate
        with pytest.raises(KeyError):
            es.swap_domain("nonexistent_domain")
        with pytest.raises(LinearAttnMutationBlockedError):
            es.get_adapter("coding", 2, "q_proj")


# ===========================================================================
# 6. Pillar 5: Qwen4PleDarkKnowledgeInjector
# ===========================================================================


class TestPillar5PleDarkKnowledgeInjector:
    def test_sparse_ple_injection_exact_zero_delta_untouched_and_backbone(self) -> None:
        torch.manual_seed(61)
        d = 32
        inj = Qwen4PleDarkKnowledgeInjector(d_model=d, num_buckets=512, seed=61)
        backbone = nn.Sequential(nn.Linear(d, d), nn.RMSNorm(d), nn.Linear(d, d))
        rule = DarkKnowledgeRule(
            rule_id="tkg-v2-dk-001",
            domain="gpu_cuda",
            trigger_tokens=(101, 202, 303, 404, 505),
            target_vector=torch.linspace(-0.5, 0.5, d),
            confidence=0.95,
            tkg_verified=True,
        )
        rep = inj.inject_rules([rule], backbone=backbone, steps=30, lr=0.05)

        assert rep.rules_injected == 1
        assert len(rep.touched_bucket_ids) <= 5
        assert rep.untouched_bucket_count == 512 - len(rep.touched_bucket_ids)
        assert rep.final_loss < rep.initial_loss
        assert rep.touched_max_abs_delta > 0.0
        assert rep.gate_max_abs_delta > 0.0
        # CRITICAL INVARIANTS: exact 0.0 delta on untouched PLE rows and all backbone weights!
        assert rep.untouched_ple_max_abs_delta == 0.0
        assert rep.backbone_max_abs_delta == 0.0
        assert rep.strict_zero_delta_verified is True

    def test_multi_rule_injection_preserves_exact_zero_on_all_other_rows(self) -> None:
        torch.manual_seed(67)
        d = 24
        inj = Qwen4PleDarkKnowledgeInjector(d_model=d, num_buckets=256, seed=67)
        rules = [
            DarkKnowledgeRule("r1", "coding", (1, 2, 3), torch.ones(d) * 0.4, 1.0, True),
            DarkKnowledgeRule("r2", "security_crypto", (7, 8, 9, 10), torch.ones(d) * -0.4, 0.9, True),
            DarkKnowledgeRule("r3", "game_world", (1, 2, 3, 15), torch.ones(d) * 0.2, 0.8, True),
        ]
        rep = inj.inject_rules(rules, steps=20, lr=0.05)
        assert rep.rules_injected == 3
        assert rep.untouched_ple_max_abs_delta == 0.0
        assert rep.strict_zero_delta_verified is True
        assert rep.final_loss < rep.initial_loss

    def test_unverified_tkg_rule_blocked_fail_closed(self) -> None:
        inj = Qwen4PleDarkKnowledgeInjector(d_model=16, num_buckets=128, seed=71)
        before = inj.ple_table.detach().clone()
        bad_rule = DarkKnowledgeRule(
            rule_id="unverified-999",
            domain="coding",
            trigger_tokens=(5, 6, 7),
            target_vector=torch.ones(16),
            confidence=0.9,
            tkg_verified=False,
        )
        with pytest.raises(UnverifiedRuleError):
            inj.inject_rules([bad_rule])
        assert torch.equal(inj.ple_table.detach(), before)

    def test_forward_layer2_ple_reflects_injected_signal(self) -> None:
        torch.manual_seed(73)
        d = 16
        inj = Qwen4PleDarkKnowledgeInjector(d_model=d, num_buckets=256, seed=73)
        toks = torch.tensor([[42, 43, 44]])
        h = torch.zeros(1, 3, d)
        before_out = inj.forward_layer2_ple(h, toks).detach().clone()

        rule = DarkKnowledgeRule("r-sig", "coding", (42, 43, 44), torch.ones(d) * 1.0, 1.0, True)
        inj.inject_rules([rule], steps=25, lr=0.08)
        after_out = inj.forward_layer2_ple(h, toks).detach()
        assert float((after_out - before_out).abs().mean().item()) > 0.1

    def test_injector_validation_errors(self) -> None:
        inj = Qwen4PleDarkKnowledgeInjector(d_model=16, num_buckets=64)
        with pytest.raises(ValueError):
            inj.inject_rules([])
        wrong_dim = DarkKnowledgeRule("bad", "coding", (1, 2), torch.ones(8), 1.0, True)
        with pytest.raises(ValueError):
            inj.inject_rules([wrong_dim])


# ===========================================================================
# 7. Pillar 6 (Tier 2): Qwen4AdaptiveConfidenceLoopBlock
# ===========================================================================


class TestPillar6AdaptiveConfidenceLoopBlock:
    def test_zero_init_rank64_gate_exact_zero_step0_identity(self) -> None:
        torch.manual_seed(79)
        blk = Qwen4AdaptiveConfidenceLoopBlock(d_model=64, num_heads=4, gate_rank=64)
        assert blk.gate_rank == 64
        assert float(blk.gate_up.weight.abs().max().item()) == 0.0

        h = torch.randn(2, 8, 64)
        # Force 100% of tokens to loop through Pass 2!
        all_hard = torch.zeros(2, 8)
        out = blk(h, confidence_override=all_hard)
        assert out.looped_fraction == 1.0
        # Exact 0.0 output delta at step 0!
        assert float((out.hidden_states - out.pass1_hidden).abs().max().item()) == 0.0

    def test_pass2_never_mutates_pass1_gdn_recurrent_state(self) -> None:
        torch.manual_seed(83)
        blk = Qwen4AdaptiveConfidenceLoopBlock(d_model=32, num_heads=4, gate_rank=16)
        # Verify default stage has 3 GDN + 1 Full-Attn layers
        assert sum(isinstance(l, MicroGdnLayer) for l in blk.core_layers) == 3
        assert sum(isinstance(l, MicroFullAttnLayer) for l in blk.core_layers) == 1

        h_step1 = torch.randn(2, 6, 32)
        hard_conf = torch.full((2, 6), 0.1)

        # Run a baseline Pass-1-only reference with zero looping (all easy)
        easy_conf = torch.full((2, 6), 0.99)
        ref_out = blk(h_step1, confidence_override=easy_conf)

        # Now run with Pass 2 active on all tokens
        loop_out = blk(h_step1, confidence_override=hard_conf)

        # state_pass1 with looping MUST be bitwise/numerically identical to Pass-1-only reference
        assert set(loop_out.state_pass1.keys()) == {0, 1, 2}
        assert set(loop_out.state_pass2.keys()) == {0, 1, 2}
        for idx in (0, 1, 2):
            assert loop_out.state_pass1[idx] is not loop_out.state_pass2[idx]
            assert torch.allclose(loop_out.state_pass1[idx], ref_out.state_pass1[idx], atol=0.0)
            # And state_pass2 evolved differently from state_pass1
            assert not torch.allclose(loop_out.state_pass1[idx], loop_out.state_pass2[idx], atol=1e-5)

        # Step 2: pass saved state_pass1 and state_pass2 into next chunk and ensure caller dicts aren't mutated
        s1_before = {k: v.clone() for k, v in loop_out.state_pass1.items()}
        s2_before = {k: v.clone() for k, v in loop_out.state_pass2.items()}
        _ = blk(
            torch.randn(2, 4, 32),
            state_pass1=loop_out.state_pass1,
            state_pass2=loop_out.state_pass2,
            confidence_override=torch.full((2, 4), 0.1),
        )
        for idx in (0, 1, 2):
            assert torch.equal(loop_out.state_pass1[idx], s1_before[idx])
            assert torch.equal(loop_out.state_pass2[idx], s2_before[idx])

    def test_dfly_sparse_token_looping_under_1_3x_compute(self) -> None:
        torch.manual_seed(89)
        blk = Qwen4AdaptiveConfidenceLoopBlock(
            d_model=32, num_heads=4, gate_rank=16, confidence_threshold=0.65
        )
        h = torch.randn(2, 16, 32)
        # Only 3 out of 16 tokens per sequence (18.75%) are hard
        conf = torch.full((2, 16), 0.92)
        conf[:, [2, 7, 13]] = 0.25
        out = blk(h, confidence_override=conf)
        assert math.isclose(out.looped_fraction, 3.0 / 16.0, rel_tol=1e-6)
        assert out.effective_compute_multiplier < 1.3

    def test_trained_gate_refines_only_hard_tokens_with_finite_grads(self) -> None:
        torch.manual_seed(97)
        blk = Qwen4AdaptiveConfidenceLoopBlock(
            d_model=32, num_heads=4, gate_rank=16, confidence_threshold=0.65
        )
        # Set small non-zero gate_up to simulate trained post-step-0 state
        with torch.no_grad():
            blk.gate_up.weight.normal_(0.0, 0.1)

        h = torch.randn(2, 8, 32, requires_grad=True)
        conf = torch.full((2, 8), 0.95)
        conf[:, [1, 5]] = 0.15  # Only positions 1 and 5 are hard
        out = blk(h, confidence_override=conf)

        diff = (out.hidden_states - out.pass1_hidden).abs()
        easy_positions = [0, 2, 3, 4, 6, 7]
        hard_positions = [1, 5]
        # Easy tokens MUST receive exact 0.0 refinement delta
        assert float(diff[:, easy_positions, :].max().item()) == 0.0
        # Hard tokens MUST receive non-zero refinement delta
        assert float(diff[:, hard_positions, :].max().item()) > 1e-4

        # Full autograd backward through sparse Pass 2 & low-rank gate
        out.hidden_states.pow(2).mean().backward()
        assert h.grad is not None and torch.isfinite(h.grad).all()
        assert blk.gate_up.weight.grad is not None and torch.isfinite(blk.gate_up.weight.grad).all()
        assert blk.gate_down.weight.grad is not None and torch.isfinite(blk.gate_down.weight.grad).all()

    def test_mixed_batch_zero_hard_row_preserves_state_pass2(self) -> None:
        torch.manual_seed(101)
        blk = Qwen4AdaptiveConfidenceLoopBlock(d_model=32, num_heads=4, gate_rank=16)
        with torch.no_grad():
            blk.gate_up.weight.normal_(0.0, 0.1)
        h = torch.randn(2, 6, 32)
        prior_s2 = {idx: torch.randn(2, 4, 8, 8) for idx in (0, 1, 2)}
        prior_s2_snap = {k: v.clone() for k, v in prior_s2.items()}
        conf = torch.full((2, 6), 0.95)
        conf[1, 0] = 0.10  # Row 0 has 0 hard tokens; Row 1 has 1 hard token

        out = blk(h, state_pass2=prior_s2, confidence_override=conf)
        assert float((out.hidden_states[0] - out.pass1_hidden[0]).abs().max().item()) == 0.0
        for idx in (0, 1, 2):
            assert torch.equal(out.state_pass2[idx][0], prior_s2_snap[idx][0])
            assert not torch.equal(out.state_pass2[idx][1], prior_s2_snap[idx][1])

    def test_unequal_hard_token_counts_do_not_decay_padded_state_pass2(self) -> None:
        torch.manual_seed(102)
        blk = Qwen4AdaptiveConfidenceLoopBlock(d_model=32, num_heads=4, gate_rank=16)
        h = torch.randn(2, 6, 32)
        # Row 0 has 1 hard token; Row 1 has 4 hard tokens
        conf = torch.full((2, 6), 0.95)
        conf[0, 2] = 0.10
        conf[1, :4] = 0.10

        out_batched = blk(h, confidence_override=conf)
        out_row0_solo = blk(h[0:1], confidence_override=conf[0:1])

        # Padded steps on row 0 MUST NOT decay state_pass2!
        for idx in (0, 1, 2):
            assert torch.allclose(out_batched.state_pass2[idx][0:1], out_row0_solo.state_pass2[idx], atol=1e-6)

    def test_all_easy_tokens_skip_pass2_exact_1x_compute(self) -> None:
        torch.manual_seed(103)
        blk = Qwen4AdaptiveConfidenceLoopBlock(d_model=32, num_heads=4, gate_rank=16)
        out = blk(torch.randn(2, 6, 32), confidence_override=torch.full((2, 6), 0.99))
        assert out.looped_fraction == 0.0
        assert out.effective_compute_multiplier == 1.0
        assert torch.equal(out.hidden_states, out.pass1_hidden)


# ===========================================================================
# 8. Blueprint, Shape Delta Table, Demo & CLI
# ===========================================================================


class TestBlueprintAndCli:
    def test_blueprint_covers_all_6_pillars_and_shape_delta_table(self) -> None:
        bp = Qwen4MaximizationBlueprint()
        data = bp.to_dict()
        assert data["wave"] == WAVE == 43
        assert data["model_type"] == QWEN4_MODEL_TYPE
        assert data["source_exp_type"] == QWEN4_EXP_MODEL_TYPE
        assert len(data["pillars"]) == 6
        assert [p["pillar_id"] for p in data["pillars"]] == [1, 2, 3, 4, 5, 6]
        assert sum(1 for p in data["pillars"] if p["tier"] == "Tier 1") == 5
        assert sum(1 for p in data["pillars"] if p["tier"] == "Tier 2") == 1
        assert len(data["shape_delta_table"]) >= 10
        assert data["editswap_target_count"] == 30
        assert data["linear_attention_layer_count"] == 30
        assert len(data["receipt_sha256"]) == 64
        assert "UTC" not in data["generated_at_et"]

        md = bp.to_markdown_table()
        assert "`qwen4_exp`" in md
        assert "`qwen4_moe_text`" in md
        assert "105.84 GiB" in md

    def test_demo_and_self_test_pass_deterministically(self) -> None:
        st = run_self_test()
        assert st["passed"] is True
        assert all(st["checks"].values())
        demo = run_demo()
        assert demo["pillar5"]["untouched_ple_max_abs_delta"] == 0.0
        assert demo["pillar6"]["step0_identity_max_delta"] == 0.0
        assert demo["pillar6"]["effective_compute_multiplier"] < 1.3

    def test_cli_self_test_and_blueprint_json_output(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        out_path = tmp_path / "wave43_blueprint.json"
        rc = main(["--blueprint", "--json", "--out", str(out_path)])
        assert rc == 0
        captured = capsys.readouterr().out
        parsed = json.loads(captured)
        assert parsed["wave"] == 43
        assert out_path.exists()
        assert json.loads(out_path.read_text(encoding="utf-8"))["wave"] == 43

        rc_st = main(["--self-test", "--json"])
        assert rc_st == 0
        assert json.loads(capsys.readouterr().out)["passed"] is True

    def test_cli_refuses_baseline_overwrite(self, tmp_path: Path) -> None:
        with pytest.raises(PermissionError):
            main(["--blueprint", "--out", str(tmp_path / "axon_tools_perf_baseline.json")])
