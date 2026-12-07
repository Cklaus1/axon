#!/usr/bin/env python3
"""Wave 41 tests: fused/vectorized LatentMoEBlock, PLE n-gram memory (H10), Dfly head (H11).

Non-torch tests run under plain stdlib/numpy pytest; torch tests are skipped when torch is
absent. Everything is CPU-only (no CUDA required). Timestamps are strictly Eastern Time.
"""

from __future__ import annotations

import dataclasses
import types
from typing import Any

import pytest

from tools.cere_intelligence.arch_coevolution_v3_frontier import (
    TORCH_AVAILABLE,
    CereArchV3Config,
    LatentMoEBlock,
    build_cere_arch_0009_micro_config,
    format_et,
    prepare_grouped_moe_dispatch,
)
from tools.cere_intelligence.wave41_gpu_h10_h11_blocks import (
    PLE_HASH_M0,
    PLE_HASH_M1,
    PLE_HASH_M2,
    SUPPORTED_V4_VARIANTS,
    CereArchV4Config,
    CereArchV4Model,
    DflyConfidenceHead,
    PleNgramMemoryLayer,
    build_cere_arch_v4_micro_config,
)

if TORCH_AVAILABLE:
    import torch
    import torch.nn.functional as F

needs_torch = pytest.mark.skipif(not TORCH_AVAILABLE, reason="PyTorch not installed")


# ---------------------------------------------------------------------------
# Non-torch tests
# ---------------------------------------------------------------------------


class TestNonTorch:
    def test_use_fused_moe_default_true(self) -> None:
        assert CereArchV3Config().use_fused_moe is True
        assert build_cere_arch_0009_micro_config().use_fused_moe is True
        assert dataclasses.replace(CereArchV3Config(), use_fused_moe=False).use_fused_moe is False

    def test_v4_config_variants_and_validation(self) -> None:
        assert SUPPORTED_V4_VARIANTS == ("h9", "h10", "h11")
        for variant in SUPPORTED_V4_VARIANTS:
            cfg = build_cere_arch_v4_micro_config(variant)
            assert cfg.variant == variant
            assert cfg.v3_config().use_fused_moe is True
        assert not build_cere_arch_v4_micro_config("h9").uses_ple
        assert build_cere_arch_v4_micro_config("h10").uses_ple
        assert not build_cere_arch_v4_micro_config("h10").uses_dfly
        assert build_cere_arch_v4_micro_config("h11").uses_dfly
        assert build_cere_arch_v4_micro_config("h11").dfly_aux_loss_weight == pytest.approx(0.05)
        with pytest.raises(ValueError):
            build_cere_arch_v4_micro_config("h12")
        with pytest.raises(ValueError):
            CereArchV4Config(variant="nope")
        with pytest.raises(ValueError):
            dataclasses.replace(build_cere_arch_v4_micro_config("h10"), ple_layer_idx=99)
        with pytest.raises(ValueError):
            dataclasses.replace(build_cere_arch_v4_micro_config("h11"), dfly_aux_loss_weight=-1.0)

    def test_fused_toggle_propagates_to_v3_config(self) -> None:
        cfg = build_cere_arch_v4_micro_config("h9", use_fused_moe=False)
        assert cfg.v3_config().use_fused_moe is False

    def test_eastern_time_strictly_used(self) -> None:
        stamp = format_et()
        assert "UTC" not in stamp
        assert "America/New_York" in stamp
        assert stamp.split(" ")[2] in ("EST", "EDT")
        d = build_cere_arch_v4_micro_config("h11").to_dict()
        assert "UTC" not in d["generated_at_et"] and "America/New_York" in d["generated_at_et"]
        iso = d["generated_at_et_iso"]
        assert iso.endswith("-05:00") or iso.endswith("-04:00")
        assert d["base"]["use_fused_moe"] is True


# ---------------------------------------------------------------------------
# Helpers (torch)
# ---------------------------------------------------------------------------


def _make_moe_pair(
    seed: int = 0,
    d_model: int = 32,
    d_latent: int = 16,
    num_experts: int = 8,
    top_k: int = 2,
    hidden: int = 32,
) -> tuple[Any, Any]:
    torch.manual_seed(seed)
    ref = LatentMoEBlock(
        d_model=d_model,
        d_latent=d_latent,
        num_experts=num_experts,
        top_k=top_k,
        expert_latent_hidden_dim=hidden,
        shared_expert_hidden_dim=d_model,
        use_fused_moe=False,
    )
    fused = LatentMoEBlock(
        d_model=d_model,
        d_latent=d_latent,
        num_experts=num_experts,
        top_k=top_k,
        expert_latent_hidden_dim=hidden,
        shared_expert_hidden_dim=d_model,
        use_fused_moe=True,
    )
    fused.load_state_dict(ref.state_dict())
    return ref, fused


def _max_grad_diff(a: Any, b: Any) -> float:
    worst = 0.0
    pb = dict(b.named_parameters())
    for name, pa in a.named_parameters():
        # Experts that received no tokens have grad=None in the reference loop and a
        # zero grad when packed; treat None as zero.
        ga = torch.zeros_like(pa) if pa.grad is None else pa.grad
        gb = torch.zeros_like(pb[name]) if pb[name].grad is None else pb[name].grad
        worst = max(worst, float((ga.float() - gb.float()).abs().max()))
    return worst


# ---------------------------------------------------------------------------
# LatentMoEBlock parity / regression
# ---------------------------------------------------------------------------


@needs_torch
class TestLatentMoEFused:
    def test_canonical_attributes_and_state_dict_unchanged(self) -> None:
        ref, fused = _make_moe_pair()
        assert fused.use_fused_moe is True and ref.use_fused_moe is False
        assert fused.expert_latent_hidden_dim == 32
        assert set(ref.state_dict()) == set(fused.state_dict())
        sd = fused.state_dict()
        for key in (
            "fc1_latent_proj.weight",
            "fc2_latent_proj.weight",
            "gate.weight",
            "e_score_correction_bias",
            "shared_expert.gate_proj.weight",
            "experts.0.gate_proj.weight",
            "experts.7.down_proj.weight",
        ):
            assert key in sd
        assert not any("w_gate_up" in k or "w_down" in k for k in sd)
        assert LatentMoEBlock(32, 16).use_fused_moe is True

    def test_pack_expert_weights_layout_and_autograd(self) -> None:
        _, fused = _make_moe_pair()
        w_gate_up, w_down = fused._pack_expert_weights(torch.float32)
        assert tuple(w_gate_up.shape) == (8, 64, 16)
        assert tuple(w_down.shape) == (8, 16, 32)
        assert w_gate_up.is_contiguous() and w_down.is_contiguous()
        for e in (0, 5):
            ex = fused.experts[e]
            assert torch.equal(w_gate_up[e, :32], ex.gate_proj.weight)
            assert torch.equal(w_gate_up[e, 32:], ex.up_proj.weight)
            assert torch.equal(w_down[e], ex.down_proj.weight)
        (w_gate_up.sum() + w_down.pow(2).sum()).backward()
        for e in range(8):
            ex = fused.experts[e]
            assert ex.gate_proj.weight.grad is not None
            assert ex.up_proj.weight.grad is not None
            assert ex.down_proj.weight.grad is not None
        w16, _ = fused._pack_expert_weights(torch.bfloat16)
        assert w16.dtype == torch.bfloat16

    @pytest.mark.parametrize("skew", [False, True])
    def test_fp32_forward_backward_parity(self, skew: bool) -> None:
        ref, fused = _make_moe_pair(seed=3)
        torch.manual_seed(4)
        x = torch.randn(3, 20, 32)
        if skew:  # extreme skew exercises the tight sorted-slice path
            with torch.no_grad():
                for m in (ref, fused):
                    m.gate.weight.zero_()
                    m.gate.weight[0] = x.mean(dim=(0, 1)) * 50.0
                    m.gate.weight[1] = x.mean(dim=(0, 1)) * 40.0
        xr = x.clone().requires_grad_(True)
        xf = x.clone().requires_grad_(True)
        yr, sr = ref(xr, return_router_stats=True)
        yf, sf = fused(xf, return_router_stats=True)
        assert float((yr - yf).detach().abs().max()) < 1e-4
        assert sr["expert_counts"] == sf["expert_counts"]
        assert sr["load_cv"] == pytest.approx(sf["load_cv"])
        if skew:
            assert max(sr["expert_counts"]) > 3 * (sum(sr["expert_counts"]) / 8)
        yr.pow(2).mean().backward()
        yf.pow(2).mean().backward()
        assert float((xr.grad - xf.grad).abs().max()) < 1e-4
        assert _max_grad_diff(ref, fused) < 1e-4
        for e in range(8):
            if sr["expert_counts"][e] > 0:
                assert fused.experts[e].down_proj.weight.grad is not None
                assert float(fused.experts[e].down_proj.weight.grad.abs().sum()) > 0.0

    def test_bf16_module_parity_forward_backward(self) -> None:
        ref, fused = _make_moe_pair(seed=5)
        ref, fused = ref.to(torch.bfloat16), fused.to(torch.bfloat16)
        torch.manual_seed(6)
        x = torch.randn(2, 24, 32).to(torch.bfloat16)
        yr = ref(x)
        yf = fused(x)
        assert yf.dtype == torch.bfloat16
        assert float((yr.float() - yf.float()).detach().abs().max()) < 2e-2
        yr.float().pow(2).mean().backward()
        yf.float().pow(2).mean().backward()
        assert _max_grad_diff(ref, fused) < 2e-2

    def test_cpu_bf16_autocast_parity(self) -> None:
        ref, fused = _make_moe_pair(seed=7)
        torch.manual_seed(8)
        x = torch.randn(2, 24, 32)
        with torch.autocast("cpu", dtype=torch.bfloat16):
            yr = ref(x)
            yf = fused(x)
        assert float((yr.float() - yf.float()).detach().abs().max()) < 2e-2

    @pytest.mark.parametrize("fused_flag", [False, True])
    def test_regression_bf16_latent_out_with_fp32_router_weights(self, fused_flag: bool) -> None:
        """The exact autocast crash: bf16 expert output * fp32 router weights -> index_add_."""

        class _FP32Gate(torch.nn.Module):
            def __init__(self, gate: torch.nn.Linear) -> None:
                super().__init__()
                self.gate = gate

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return F.linear(x.float(), self.gate.weight.float())

        ref, fused = _make_moe_pair(seed=9)
        moe = fused if fused_flag else ref
        moe.gate = _FP32Gate(moe.gate)
        torch.manual_seed(10)
        x = torch.randn(2, 12, 32)
        with torch.autocast("cpu", dtype=torch.bfloat16):
            y = moe(x)
        assert y.dtype in (torch.bfloat16, torch.float32)
        assert torch.isfinite(y.float()).all()
        y.float().pow(2).mean().backward()
        assert moe.experts[0].gate_proj.weight.grad is not None or any(
            e.gate_proj.weight.grad is not None for e in moe.experts
        )

    def test_router_stats_and_bias_update_identical(self) -> None:
        ref, fused = _make_moe_pair(seed=11)
        torch.manual_seed(12)
        x = torch.randn(2, 16, 32)
        for _ in range(3):
            _, sr = ref(x, update_bias=True, return_router_stats=True)
            _, sf = fused(x, update_bias=True, return_router_stats=True)
            assert sr["expert_counts"] == sf["expert_counts"]
        assert torch.equal(ref.e_score_correction_bias, fused.e_score_correction_bias)

    def test_empty_sequence(self) -> None:
        _, fused = _make_moe_pair()
        y, stats = fused(torch.randn(2, 0, 32), return_router_stats=True)
        assert tuple(y.shape) == (2, 0, 32)
        assert sum(stats["expert_counts"]) == 0

    def test_fused_forward_equivalent_across_top_k(self) -> None:
        for top_k in (1, 3, 8):
            ref, fused = _make_moe_pair(seed=13 + top_k, top_k=top_k)
            x = torch.randn(2, 10, 32)
            assert float((ref(x) - fused(x)).detach().abs().max()) < 1e-4


# ---------------------------------------------------------------------------
# prepare_grouped_moe_dispatch + grouped_mm mock
# ---------------------------------------------------------------------------


@needs_torch
class TestGroupedDispatch:
    def test_dispatch_sorting_offsets_and_empty_experts(self) -> None:
        flat_idx = torch.tensor([[3, 1], [1, 3], [0, 3], [3, 1]])
        flat_w = torch.tensor([[0.6, 0.4], [0.7, 0.3], [0.5, 0.5], [0.9, 0.1]])
        tok, eid, w, counts, offs = prepare_grouped_moe_dispatch(flat_idx, flat_w, 5)
        assert eid.tolist() == sorted(eid.tolist())
        assert counts.tolist() == [1, 3, 0, 4, 0]  # experts 2 and 4 empty
        assert offs.dtype == torch.int32
        assert offs.tolist() == [1, 4, 4, 8, 8]
        assert bool((offs[1:] >= offs[:-1]).all())
        assert int(offs[-1]) == flat_idx.numel() == tok.numel() == w.numel()
        # stable: within expert 3, token order is preserved
        assert tok[eid == 3].tolist() == [0, 1, 2, 3]
        assert tok[eid == 1].tolist() == [0, 1, 3]
        # weights follow their assignments
        for t, e, ww in zip(tok.tolist(), eid.tolist(), w.tolist()):
            slot = flat_idx[t].tolist().index(e)
            assert ww == pytest.approx(float(flat_w[t, slot]))

    def test_dispatch_matches_reference_counts_and_validates(self) -> None:
        torch.manual_seed(0)
        idx = torch.stack([torch.randperm(8)[:2] for _ in range(50)])
        w = torch.rand(50, 2)
        _, _, _, counts, offs = prepare_grouped_moe_dispatch(idx, w, 8)
        ref = torch.tensor([(idx == e).sum() for e in range(8)])
        assert torch.equal(counts, ref)
        assert torch.equal(offs, torch.cumsum(ref, 0).to(torch.int32))
        with pytest.raises(ValueError):
            prepare_grouped_moe_dispatch(idx, w[:, :1], 8)

    def test_dispatch_empty_input(self) -> None:
        tok, eid, w, counts, offs = prepare_grouped_moe_dispatch(
            torch.zeros(0, 2, dtype=torch.long), torch.zeros(0, 2), 4
        )
        assert tok.numel() == eid.numel() == w.numel() == 0
        assert counts.tolist() == [0, 0, 0, 0] and offs.tolist() == [0, 0, 0, 0]

    def test_eligibility_gate_alignment_dtype_and_device(self) -> None:
        _, fused = _make_moe_pair()  # d_latent=16, hidden=32 -> aligned

        def proxy(cuda: bool, dtype: Any, rows: int) -> Any:
            return types.SimpleNamespace(
                is_cuda=cuda, dtype=dtype, size=lambda i, r=rows: r
            )

        has = hasattr(F, "grouped_mm")
        assert fused._grouped_mm_eligible(proxy(True, torch.bfloat16, 5)) is has
        assert not fused._grouped_mm_eligible(proxy(False, torch.bfloat16, 5))
        assert not fused._grouped_mm_eligible(proxy(True, torch.float32, 5))
        assert not fused._grouped_mm_eligible(proxy(True, torch.bfloat16, 0))
        bad = LatentMoEBlock(32, 12, num_experts=4, top_k=2, expert_latent_hidden_dim=24)
        assert not bad._grouped_mm_eligible(proxy(True, torch.bfloat16, 5))
        bad2 = LatentMoEBlock(32, 16, num_experts=4, top_k=2, expert_latent_hidden_dim=20)
        assert not bad2._grouped_mm_eligible(proxy(True, torch.bfloat16, 5))

    @staticmethod
    def _install_mock(monkeypatch: pytest.MonkeyPatch, calls: list[dict[str, Any]], fail: bool):
        def fake_grouped_mm(x: Any, w: Any, offs: Any = None, **_: Any) -> Any:
            calls.append(
                {"x": tuple(x.shape), "w": tuple(w.shape), "offs": offs.clone(), "w_stride": w.stride()}
            )
            if fail:
                raise RuntimeError("grouped_mm: unsupported alignment")
            assert x.dim() == 2 and w.dim() == 3 and offs.dtype == torch.int32
            out = x.new_zeros(x.size(0), w.size(-1))
            start = 0
            for e in range(w.size(0)):
                end = int(offs[e])
                if end > start:
                    out[start:end] = x[start:end] @ w[e]
                start = end
            return out

        monkeypatch.setattr(F, "grouped_mm", fake_grouped_mm, raising=False)
        orig = LatentMoEBlock._grouped_mm_eligible

        def eligible(self: Any, sorted_x: Any) -> bool:
            proxy = types.SimpleNamespace(
                is_cuda=True, dtype=sorted_x.dtype, size=sorted_x.size
            )
            return orig(self, proxy)

        monkeypatch.setattr(LatentMoEBlock, "_grouped_mm_eligible", eligible)

    def test_grouped_mm_fast_path_shapes_layout_and_parity(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        ref, fused = _make_moe_pair(seed=21)
        ref, fused = ref.to(torch.bfloat16), fused.to(torch.bfloat16)
        torch.manual_seed(22)
        x = torch.randn(2, 16, 32).to(torch.bfloat16)
        calls: list[dict[str, Any]] = []
        self._install_mock(monkeypatch, calls, fail=False)
        y_ref = ref(x)
        y = fused(x)
        assert len(calls) == 2
        rows = 2 * 16 * 2  # N * top_k
        gu, dn = calls
        assert gu["x"] == (rows, 16) and gu["w"] == (8, 16, 64)  # [E, d_latent, 2H] (transposed view)
        assert dn["x"] == (rows, 32) and dn["w"] == (8, 32, 16)  # [E, H, d_latent]
        # weights are transposed views of contiguous [E, 2H, d] / [E, d, H] packs
        assert gu["w_stride"] == (64 * 16, 1, 16)
        assert dn["w_stride"] == (16 * 32, 1, 32)
        for c in calls:
            assert c["offs"].dtype == torch.int32 and c["offs"].shape == (8,)
            assert int(c["offs"][-1]) == rows
            assert bool((c["offs"][1:] >= c["offs"][:-1]).all())
        assert float((y.float() - y_ref.float()).detach().abs().max()) < 2e-2
        # backward through the mocked fast path reaches canonical expert weights
        y.float().pow(2).mean().backward()
        assert any(e.down_proj.weight.grad is not None for e in fused.experts)

    def test_grouped_mm_failure_falls_back_to_vectorized(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        ref, fused = _make_moe_pair(seed=23)
        ref, fused = ref.to(torch.bfloat16), fused.to(torch.bfloat16)
        x = torch.randn(2, 16, 32).to(torch.bfloat16)
        calls: list[dict[str, Any]] = []
        self._install_mock(monkeypatch, calls, fail=True)
        y = fused(x)
        assert len(calls) == 1  # first call raised, fallback took over
        assert float((y.float() - ref(x).float()).detach().abs().max()) < 2e-2

    def test_grouped_mm_not_implemented_also_falls_back(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        ref, fused = _make_moe_pair(seed=24)
        ref, fused = ref.to(torch.bfloat16), fused.to(torch.bfloat16)
        x = torch.randn(1, 8, 32).to(torch.bfloat16)
        calls: list[dict[str, Any]] = []
        self._install_mock(monkeypatch, calls, fail=False)

        def boom(*a: Any, **k: Any) -> Any:
            raise NotImplementedError("no kernel")

        monkeypatch.setattr(F, "grouped_mm", boom, raising=False)
        assert float((fused(x).float() - ref(x).float()).detach().abs().max()) < 2e-2

    def test_fp32_never_uses_grouped_mm(self, monkeypatch: pytest.MonkeyPatch) -> None:
        _, fused = _make_moe_pair(seed=25)
        calls: list[dict[str, Any]] = []
        self._install_mock(monkeypatch, calls, fail=False)
        fused(torch.randn(1, 8, 32))
        assert calls == []


# ---------------------------------------------------------------------------
# PleNgramMemoryLayer (H10)
# ---------------------------------------------------------------------------


@needs_torch
class TestPleNgramMemory:
    def test_hash_prime_constants(self) -> None:
        assert (PLE_HASH_M0, PLE_HASH_M1, PLE_HASH_M2) == (1000003, 1000033, 1000037)

    def test_hash_formula_and_causality(self) -> None:
        from tools.cere_intelligence.wave41_gpu_h10_h11_blocks import ple_ngram_hashes

        ids = torch.tensor([[5, 9, 2, 7]])
        bi, tri = ple_ngram_hashes(ids, 4096)
        x = [5, 9, 2, 7]
        for t in range(4):
            p1 = x[t - 1] if t >= 1 else 0
            p2 = x[t - 2] if t >= 2 else 0
            assert int(bi[0, t]) == (x[t] * 1000003 + p1 * 1000033) % 4096
            assert int(tri[0, t]) == (x[t] * 1000003 + p1 * 1000033 + p2 * 1000037) % 4096
        assert int(bi.max()) < 4096 and int(tri.min()) >= 0

    def test_strict_causality_multiple_cut_points(self) -> None:
        torch.manual_seed(0)
        layer = PleNgramMemoryLayer(d_model=24, num_buckets=64, mem_dim=8).eval()
        # Make conv/gates non-trivial so any leak would show up.
        with torch.no_grad():
            layer.conv.weight.normal_(0, 0.5)
            layer.conv.bias.normal_(0, 0.5)
            layer.out_proj.weight.normal_(0, 0.5)
        b, t_len = 3, 12
        ids = torch.randint(0, 200, (b, t_len))
        hidden = torch.randn(b, t_len, 24)
        y = layer(hidden, ids)
        for t in (1, 2, 3, 4, 7, 11):
            ids2 = ids.clone()
            ids2[:, t:] = torch.randint(0, 200, (b, t_len - t)) + 1000
            h2 = hidden.clone()
            h2[:, t:] = torch.randn(b, t_len - t, 24)  # hidden is also causal-by-construction
            y2 = layer(h2, ids2)
            assert torch.equal(y[:, :t], y2[:, :t]), f"leak at cut {t}"
            assert not torch.equal(y[:, t:], y2[:, t:])

    @pytest.mark.parametrize("seq_len", [1, 2, 3])
    def test_short_sequences(self, seq_len: int) -> None:
        layer = PleNgramMemoryLayer(d_model=16, num_buckets=32, mem_dim=8)
        ids = torch.randint(0, 50, (2, seq_len))
        h = torch.randn(2, seq_len, 16, requires_grad=True)
        y = layer(h, ids)
        assert y.shape == h.shape and torch.isfinite(y).all()
        y.sum().backward()
        assert h.grad is not None and torch.isfinite(h.grad).all()

    def test_4d_streams_and_dtype(self) -> None:
        layer = PleNgramMemoryLayer(d_model=16, num_buckets=32, mem_dim=8)
        ids = torch.randint(0, 50, (2, 6))
        streams = torch.randn(2, 6, 4, 16)
        y = layer(streams, ids)
        assert y.shape == streams.shape
        with pytest.raises(ValueError):
            layer(torch.randn(16), ids)
        with torch.autocast("cpu", dtype=torch.bfloat16):
            yb = layer(torch.randn(2, 6, 16), ids)
        assert yb.dtype == torch.float32  # residual matches hidden.dtype
        hb = torch.randn(2, 6, 16).to(torch.bfloat16)
        with torch.autocast("cpu", dtype=torch.bfloat16):
            assert layer(hb, ids).dtype == torch.bfloat16

    def test_gradient_flow_all_params(self) -> None:
        torch.manual_seed(1)
        layer = PleNgramMemoryLayer(d_model=16, num_buckets=32, mem_dim=8)
        ids = torch.randint(0, 50, (4, 10))
        h = torch.randn(4, 10, 16)
        layer(h, ids).pow(2).sum().backward()
        for name, p in layer.named_parameters():
            assert p.grad is not None and torch.isfinite(p.grad).all(), name
            assert float(p.grad.abs().sum()) > 0.0, name


# ---------------------------------------------------------------------------
# DflyConfidenceHead (H11)
# ---------------------------------------------------------------------------


@needs_torch
class TestDflyConfidenceHead:
    def test_bounded_probabilities_and_shapes(self) -> None:
        head = DflyConfidenceHead(16, corr_hidden_dim=24, conf_hidden_dim=8)
        h = torch.randn(3, 9, 16) * 5
        out = head(h)
        assert out["corrected_hidden"].shape == h.shape
        assert out["confidence_logits"].shape == (3, 9)
        assert out["token_confidence"].shape == (3, 9)
        assert out["sequence_confidence"].shape == (3,)
        for k in ("token_confidence", "sequence_confidence"):
            assert float(out[k].detach().min()) >= 0.0 and float(out[k].detach().max()) <= 1.0
        assert head.residual_scale.item() != 0.0

    def test_gradient_flow_on_all_parameters(self) -> None:
        torch.manual_seed(2)
        head = DflyConfidenceHead(16, corr_hidden_dim=24, conf_hidden_dim=8)
        h = torch.randn(4, 10, 16)
        lm_logits = torch.randn(4, 10, 50)
        labels = torch.randint(0, 50, (4, 10))
        out = head(h)
        aux = head.compute_calibration_loss(out["confidence_logits"], lm_logits, labels)
        lm_like = out["corrected_hidden"].pow(2).mean()
        (aux + lm_like).backward()
        for name, p in head.named_parameters():
            assert p.grad is not None and torch.isfinite(p.grad).all(), name
            assert float(p.grad.abs().sum()) > 0.0, name

    def test_calibration_loss_finite_masking_and_targets(self) -> None:
        head = DflyConfidenceHead(8)
        logits = torch.zeros(1, 4, 5)
        logits[0, 0, 2] = 5.0  # predicts 2 at t=0 -> label[1]
        logits[0, 1, 3] = 5.0  # predicts 3 at t=1 -> label[2]
        labels = torch.tensor([[0, 2, 1, 4]])
        conf_logits = torch.zeros(1, 4)
        loss = head.compute_calibration_loss(conf_logits, logits, labels)
        assert torch.isfinite(loss)
        assert float(loss) == pytest.approx(0.6931, abs=1e-3)  # BCE at p=0.5
        # confident-and-correct beats confident-and-wrong
        good = head.compute_calibration_loss(
            torch.tensor([[6.0, -6.0, 0.0, 0.0]]), logits, labels
        )
        bad = head.compute_calibration_loss(
            torch.tensor([[-6.0, 6.0, 0.0, 0.0]]), logits, labels
        )
        assert float(good) < float(loss) < float(bad)
        # ignore_index masking removes positions from the mean
        masked = labels.clone()
        masked[0, 2] = -100
        masked[0, 3] = -100
        only_first = head.compute_calibration_loss(
            torch.tensor([[6.0, -6.0, 0.0, 0.0]]), logits, masked
        )
        assert float(only_first) < 0.01  # only t=0 (correct + confident) remains
        # all ignored -> finite, zero, differentiable
        cl = torch.zeros(1, 4, requires_grad=True)
        all_ign = head.compute_calibration_loss(cl, logits, torch.full((1, 4), -100))
        assert float(all_ign.detach()) == 0.0 and torch.isfinite(all_ign)
        all_ign.backward()
        assert cl.grad is not None and float(cl.grad.abs().sum()) == 0.0
        # seq_len 1 has no next-token targets
        one = head.compute_calibration_loss(torch.zeros(2, 1), torch.zeros(2, 1, 5), torch.zeros(2, 1, dtype=torch.long))
        assert float(one) == 0.0

    def test_calibration_loss_is_fp32_under_autocast_and_detached_targets(self) -> None:
        head = DflyConfidenceHead(8)
        lm_logits = torch.randn(2, 6, 11, requires_grad=True)
        labels = torch.randint(0, 11, (2, 6))
        conf = torch.randn(2, 6, requires_grad=True)
        with torch.autocast("cpu", dtype=torch.bfloat16):
            loss = head.compute_calibration_loss(conf.to(torch.bfloat16), lm_logits.to(torch.bfloat16), labels)
        assert loss.dtype == torch.float32 and torch.isfinite(loss)
        loss.backward()
        assert conf.grad is not None
        assert lm_logits.grad is None or float(lm_logits.grad.abs().sum()) == 0.0


# ---------------------------------------------------------------------------
# CereArchV4Model
# ---------------------------------------------------------------------------


def _train_5_steps(model: Any, ids: Any) -> list[float]:
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    losses: list[float] = []
    for _ in range(5):
        opt.zero_grad()
        out = model(ids, labels=ids)
        out["loss"].backward()
        for n, p in model.named_parameters():
            if p.grad is not None:
                assert torch.isfinite(p.grad).all(), n
        opt.step()
        losses.append(float(out["loss"].detach()))
    return losses


@needs_torch
class TestCereArchV4Model:
    @pytest.mark.parametrize("variant", ["h9", "h10", "h11"])
    def test_forward_backward_and_loss_decreases(self, variant: str) -> None:
        torch.manual_seed(31)
        cfg = build_cere_arch_v4_micro_config(variant)
        model = CereArchV4Model(cfg)
        assert all(
            layer.ffn.use_fused_moe for layer in model.backbone.layers if layer.use_latent_moe
        )
        assert (model.ple is not None) == (variant in ("h10", "h11"))
        assert (model.dfly is not None) == (variant == "h11")
        ids = torch.randint(0, cfg.base.vocab_size, (4, 16))
        out = model(ids, labels=ids, update_moe_bias=True, return_router_stats=True)
        assert out["logits"].shape == (4, 16, cfg.base.vocab_size)
        assert torch.isfinite(out["loss"])
        assert out["variant"] == variant
        assert len(out["router_probs_per_layer"]) == cfg.base.num_layers
        assert ("token_confidence" in out) == (variant == "h11")
        losses = _train_5_steps(model, ids)
        assert losses[-1] < losses[0], losses

    def test_h11_loss_composition_and_outputs(self) -> None:
        torch.manual_seed(32)
        cfg = build_cere_arch_v4_micro_config("h11")
        model = CereArchV4Model(cfg).eval()
        ids = torch.randint(0, cfg.base.vocab_size, (3, 12))
        out = model(ids, labels=ids)
        expected = out["lm_loss"] + 0.05 * out["dfly_aux_loss"]
        assert torch.allclose(out["loss"], expected, atol=1e-6)
        assert float(out["dfly_aux_loss"].detach()) > 0.0
        assert out["confidence_logits"].shape == (3, 12)
        assert out["token_confidence"].shape == (3, 12)
        assert out["sequence_confidence"].shape == (3,)
        assert float(out["token_confidence"].detach().min()) >= 0.0
        assert float(out["token_confidence"].detach().max()) <= 1.0
        assert float(out["sequence_confidence"].detach().min()) >= 0.0
        assert float(out["sequence_confidence"].detach().max()) <= 1.0
        # No labels -> no losses.
        out2 = model(ids)
        assert out2["loss"] is None and out2["lm_loss"] is None and out2["dfly_aux_loss"] is None

    def test_h10_h9_have_no_dfly_outputs(self) -> None:
        for variant in ("h9", "h10"):
            cfg = build_cere_arch_v4_micro_config(variant)
            out = CereArchV4Model(cfg)(torch.randint(0, 256, (2, 8)), labels=torch.randint(0, 256, (2, 8)))
            assert out["dfly_aux_loss"] is None
            assert torch.equal(out["loss"], out["lm_loss"])

    @pytest.mark.parametrize("variant", ["h9", "h10", "h11"])
    def test_cpu_bf16_autocast(self, variant: str) -> None:
        torch.manual_seed(33)
        cfg = build_cere_arch_v4_micro_config(variant)
        model = CereArchV4Model(cfg)
        ids = torch.randint(0, cfg.base.vocab_size, (2, 16))
        with torch.autocast("cpu", dtype=torch.bfloat16):
            out = model(ids, labels=ids, return_router_stats=True)
        assert torch.isfinite(out["loss"].float())
        out["loss"].float().backward()
        for n, p in model.named_parameters():
            if p.grad is not None:
                assert torch.isfinite(p.grad.float()).all(), n

    def test_v3_model_cpu_bf16_autocast_clean(self) -> None:
        from tools.cere_intelligence.arch_coevolution_v3_frontier import CereArchV3Model

        torch.manual_seed(34)
        for fused in (False, True):
            cfg = dataclasses.replace(build_cere_arch_0009_micro_config(), use_fused_moe=fused)
            model = CereArchV3Model(cfg)
            ids = torch.randint(0, cfg.vocab_size, (2, 16))
            with torch.autocast("cpu", dtype=torch.bfloat16):
                out = model(ids, labels=ids)
            out["loss"].float().backward()
            assert torch.isfinite(out["loss"].float())

    def test_fused_and_reference_models_agree(self) -> None:
        torch.manual_seed(35)
        cfg_f = build_cere_arch_v4_micro_config("h9", use_fused_moe=True)
        cfg_r = build_cere_arch_v4_micro_config("h9", use_fused_moe=False)
        mf, mr = CereArchV4Model(cfg_f), CereArchV4Model(cfg_r)
        mr.load_state_dict(mf.state_dict())
        ids = torch.randint(0, 256, (2, 16))
        lf = mf(ids, labels=ids)["logits"]
        lr = mr(ids, labels=ids)["logits"]
        assert float((lf - lr).detach().abs().max()) < 1e-4

    def test_h10_end_to_end_causality(self) -> None:
        torch.manual_seed(36)
        cfg = build_cere_arch_v4_micro_config("h10")
        model = CereArchV4Model(cfg).eval()
        ids = torch.randint(0, cfg.base.vocab_size, (2, 16))
        with torch.no_grad():
            base = model(ids)["logits"]
            for t in (3, 8, 13):
                ids2 = ids.clone()
                ids2[:, t:] = (ids2[:, t:] + 37) % cfg.base.vocab_size
                got = model(ids2)["logits"]
                assert float((base[:, :t] - got[:, :t]).abs().max()) < 1e-5, f"leak at {t}"
                assert float((base[:, t:] - got[:, t:]).abs().max()) > 1e-6

    def test_ple_applied_at_layer_one_changes_output(self) -> None:
        torch.manual_seed(37)
        cfg9 = build_cere_arch_v4_micro_config("h9")
        cfg10 = build_cere_arch_v4_micro_config("h10")
        m9, m10 = CereArchV4Model(cfg9).eval(), CereArchV4Model(cfg10).eval()
        m10.backbone.load_state_dict(m9.backbone.state_dict())
        ids = torch.randint(0, 256, (2, 10))
        with torch.no_grad():
            m10.ple.out_proj.weight.normal_(0, 0.5)
            assert float((m9(ids)["logits"] - m10(ids)["logits"]).detach().abs().max()) > 1e-6
        assert cfg10.ple_layer_idx == 1
