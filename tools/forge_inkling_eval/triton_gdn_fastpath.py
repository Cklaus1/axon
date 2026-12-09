#!/usr/bin/env python3
"""Blackwell Triton fused GDN verify fastpath (`triton_gdn_fastpath.py`) — EAGLE-717 bundle.

Fused Triton CUDA kernel for ``Qwen3_5GatedDeltaNet``'s gated delta rule recurrence, matching
``transformers``' ``torch_recurrent_gated_delta_rule`` reference mathematically with FP32 state
precision:

    S  = S * exp(g_t)
    kv = sum_k(S * k_t)
    delta = (v_t - kv) * beta_t
    S  = S + k_t[:, None] * delta[None, :]
    out_t = sum_k(S * q_t)

Shapes: ``query/key [B, T, Hk, K]``, ``value [B, T, Hv, V]``, ``g/beta [B, T, Hv]``,
``initial_state [B, Hv, K, V]`` (optional). GQA (``Hv != Hk``) is handled inside the kernel via
``kh = vh // (Hv // Hk)`` — no ``repeat_interleave`` copy. ``use_qk_l2norm_in_kernel`` L2-normalizes
Q/K over K in FP32 (``eps=1e-6``, then ``q *= K ** -0.5``).

``patch_qwen35_triton_gdn()`` swaps ``torch_recurrent_gated_delta_rule`` in
``transformers.models.qwen3_5.modeling_qwen3_5`` for the fused path (restored on exit).
Strictly GPU 0 or CPU; refuses GPU 1 (`cuda:1`, `cere-t4`, `:18307`).
"""
from __future__ import annotations

import argparse
import contextlib
import importlib
import importlib.util
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
import axon_train_smallmodel as asm  # noqa: E402

BLOCK_V = 32
_EPS = 1e-6

# ---------------------------------------------------------------------------
# Optional imports: the module must stay importable (and CPU-fallback usable)
# without torch, triton or transformers installed.
# ---------------------------------------------------------------------------
_HAS_TRITON = importlib.util.find_spec("triton") is not None
if _HAS_TRITON:
    try:
        import triton  # type: ignore
        import triton.language as tl  # type: ignore
        from triton.language.extra import libdevice as _libdevice  # precise FP32 exp/log
    except Exception:  # pragma: no cover - partial/broken triton installs
        _HAS_TRITON = False
else:
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    _libdevice = None  # type: ignore[assignment]

_HAS_TORCH = importlib.util.find_spec("torch") is not None


# ---------------------------------------------------------------------------
# Triton fused kernel
# ---------------------------------------------------------------------------
if _HAS_TRITON:

    @triton.autotune(
        configs=[
            triton.Config({"BLOCK_T": 1}, num_warps=4),
            triton.Config({"BLOCK_T": 2}, num_warps=4),
            triton.Config({"BLOCK_T": 4}, num_warps=8),
        ],
        key=["K", "V"],
    )
    @triton.jit
    def _triton_gdn_recurrence_kernel(
        q_ptr, k_ptr, v_ptr, g_ptr, beta_ptr, init_ptr, out_ptr, final_ptr,
        T, Hk, Hv, K, V,
        stride_qb, stride_qt, stride_qh,
        stride_kb, stride_kt, stride_kh,
        stride_vb, stride_vt, stride_vh,
        stride_gb, stride_gt,
        stride_ib, stride_ih,
        stride_ob, stride_ot, stride_oh,
        stride_fb, stride_fh,
        HAS_INIT: tl.constexpr,
        OUT_FINAL: tl.constexpr,
        L2_NORM: tl.constexpr,
        BLOCK_K: tl.constexpr,
        BLOCK_V: tl.constexpr,
        BLOCK_T: tl.constexpr,
    ):
        # One program per (batch, value-head, V-tile). The K dim is fully resident in
        # registers; the FP32 state tile S[BLOCK_V, BLOCK_K] (v-major) lives across the
        # whole T loop. Math (per value-head h, key-head kh = h // (Hv // Hk)):
        #   S  = S * exp(g_t)                       # decay
        #   kv = S @ k_t                            # [V]
        #   delta = (v_t - kv) * beta_t
        #   S  = S + delta[:, None] * k_t[None, :]  # rank-1 update
        #   out_t = S @ q_t                         # [V]
        pid_b = tl.program_id(0)
        pid_h = tl.program_id(1)
        pid_v = tl.program_id(2)

        kh = pid_h // (Hv // Hk)  # GQA: head map without any repeat_interleave copy

        vs = pid_v * BLOCK_V + tl.arange(0, BLOCK_V)
        ks = tl.arange(0, BLOCK_K)
        v_mask = vs < V
        k_mask = ks < K

        # --- state tile S[BLOCK_V, BLOCK_K] in FP32 registers for the entire loop ---
        if HAS_INIT:
            init_off = (
                pid_b * stride_ib
                + pid_h * stride_ih
                + ks[None, :] * V
                + vs[:, None]
            )
            S = tl.load(
                init_ptr + init_off,
                mask=v_mask[:, None] & k_mask[None, :],
                other=0.0,
            ).to(tl.float32)
        else:
            S = tl.zeros([BLOCK_V, BLOCK_K], dtype=tl.float32)

        inv_sqrt_k = 1.0 / tl.sqrt(K.to(tl.float32))

        for t0 in range(0, T, BLOCK_T):
            for i in tl.static_range(BLOCK_T):
                t = t0 + i
                if t < T:
                    # ---- load this step's q/k/v/g/beta in FP32 ----
                    qb_off = pid_b * stride_qb + t * stride_qt + kh * stride_qh
                    kb_off = pid_b * stride_kb + t * stride_kt + kh * stride_kh
                    vb_off = pid_b * stride_vb + t * stride_vt + pid_h * stride_vh
                    q = tl.load(q_ptr + qb_off + ks, mask=k_mask, other=0.0).to(tl.float32)
                    k = tl.load(k_ptr + kb_off + ks, mask=k_mask, other=0.0).to(tl.float32)
                    v = tl.load(v_ptr + vb_off + vs, mask=v_mask, other=0.0).to(tl.float32)
                    g = tl.load(g_ptr + pid_b * stride_gb + t * stride_gt + pid_h).to(tl.float32)
                    beta = tl.load(beta_ptr + pid_b * stride_gb + t * stride_gt + pid_h).to(tl.float32)

                    # ---- optional in-kernel QK L2 norm (FP32) + 1/sqrt(K) q scale ----
                    if L2_NORM:
                        q = q * (1.0 / tl.sqrt(tl.sum(q * q) + 1e-6))
                        k = k * (1.0 / tl.sqrt(tl.sum(k * k) + 1e-6))
                        q = q * inv_sqrt_k

                    # ---- gated delta rule recurrence (FP32 state) ----
                    # libdevice.exp: precise FP32 exp (tl.exp is a fast approximation
                    # with ~1e-1 relative error, too coarse for state recurrence).
                    S = S * _libdevice.exp(g)
                    kv_mem = tl.sum(S * k[None, :], axis=1)          # [BLOCK_V]
                    delta = (v - kv_mem) * beta                      # [BLOCK_V]
                    S = S + delta[:, None] * k[None, :]              # rank-1 update
                    out_t = tl.sum(S * q[None, :], axis=1)           # [BLOCK_V]

                    tl.store(
                        out_ptr
                        + pid_b * stride_ob
                        + t * stride_ot
                        + pid_h * stride_oh
                        + vs,
                        out_t.to(out_ptr.dtype.element_ty),
                        mask=v_mask,
                    )

        if OUT_FINAL:
            f_off = (
                pid_b * stride_fb
                + pid_h * stride_fh
                + ks[None, :] * V
                + vs[:, None]
            )
            tl.store(
                final_ptr + f_off,
                S.to(final_ptr.dtype.element_ty),
                mask=v_mask[:, None] & k_mask[None, :],
            )


def _triton_available_for(tensors: list[Any]) -> bool:
    """Fused kernel requires importable Triton AND at least one CUDA tensor."""
    if not _HAS_TRITON:
        return False
    try:
        return any(t.is_cuda for t in tensors)
    except Exception:
        return False


# ---------------------------------------------------------------------------
# Pure-PyTorch FP32 reference (CPU fallback / parity oracle)
# ---------------------------------------------------------------------------
def _torch_reference_gated_delta_rule(
    query: Any,
    key: Any,
    value: Any,
    g: Any,
    beta: Any,
    initial_state: Any = None,
    output_final_state: bool = False,
    use_qk_l2norm_in_kernel: bool = False,
    **kwargs: Any,
) -> tuple[Any, Any]:
    """``torch_recurrent_gated_delta_rule``-equivalent, computed in FP32 throughout."""
    import torch

    B, T, Hk, K = query.shape
    Hv, V = value.shape[2], value.shape[3]
    if Hk != Hv:
        # GQA: logical repeat_interleave of the K/Q heads across value heads (reference path only).
        reps = Hv // Hk
        query = query.repeat_interleave(reps, dim=2)
        key = key.repeat_interleave(reps, dim=2)

    q = query.to(torch.float32)
    k = key.to(torch.float32)
    v = value.to(torch.float32)
    gg = g.to(torch.float32)
    bb = beta.to(torch.float32)

    if use_qk_l2norm_in_kernel:
        q = q / torch.sqrt((q * q).sum(dim=-1, keepdim=True) + _EPS)
        k = k / torch.sqrt((k * k).sum(dim=-1, keepdim=True) + _EPS)
        q = q * (K ** -0.5)

    if initial_state is None:
        state = torch.zeros(B, Hv, K, V, dtype=torch.float32, device=query.device)
    else:
        state = initial_state.to(torch.float32)

    # Flatten (B, Hv) so the recurrence is plain batched matmuls over [B*Hv, K, V].
    state_flat = state.reshape(B * Hv, K, V)
    g_flat = gg.reshape(B, T, Hv)
    b_flat = bb.reshape(B, T, Hv)
    k_t_all = k.permute(0, 2, 1, 3)  # [B, Hv, T, K]
    q_t_all = q.permute(0, 2, 1, 3)  # [B, Hv, T, K]
    v_t_all = v.permute(0, 2, 1, 3)  # [B, Hv, T, V]

    outs: list[Any] = []
    for t in range(T):
        k_t = k_t_all[:, :, t, :].reshape(B * Hv, K)   # [B*Hv, K]
        q_t = q_t_all[:, :, t, :].reshape(B * Hv, K)
        v_t = v_t_all[:, :, t, :].reshape(B * Hv, V)   # [B*Hv, V]
        decay = torch.exp(g_flat[:, t, :]).reshape(B * Hv)  # [B*Hv]
        beta_t = b_flat[:, t, :].reshape(B * Hv)            # [B*Hv]

        state_flat = state_flat * decay[:, None, None]
        # kv_mem[b, v] = sum_k state[b, k, v] * k_t[b, k]
        kv_mem = torch.einsum("bkv,bk->bv", state_flat, k_t)
        delta = (v_t - kv_mem) * beta_t[:, None]                      # [B*Hv, V]
        # S[b, k, v] += k_t[b, k] * delta[b, v]
        state_flat = state_flat + torch.einsum("bk,bv->bkv", k_t, delta)
        # out[b, v] = sum_k state[b, k, v] * q_t[b, k]
        out_t = torch.einsum("bkv,bk->bv", state_flat, q_t)
        outs.append(out_t.reshape(B, Hv, V))

    state = state_flat.reshape(B, Hv, K, V)

    core_attn_out = torch.stack(outs, dim=1).to(value.dtype)
    last_state = state if output_final_state else None
    return core_attn_out, last_state


# ---------------------------------------------------------------------------
# Public fused entry point
# ---------------------------------------------------------------------------
def triton_recurrent_gated_delta_rule(
    query: Any,
    key: Any,
    value: Any,
    g: Any,
    beta: Any,
    initial_state: Any = None,
    output_final_state: bool = False,
    use_qk_l2norm_in_kernel: bool = False,
    **kwargs: Any,
) -> tuple[Any, Any]:
    """Fused gated delta rule; falls back to the pure-PyTorch FP32 reference off-CUDA."""
    if hasattr(query, "is_cuda") and query.is_cuda:
        asm.assert_gpu0_only(str(query.device))
    if not _triton_available_for([query, key, value, g, beta] + ([initial_state] if initial_state is not None else [])):
        return _torch_reference_gated_delta_rule(
            query, key, value, g, beta,
            initial_state=initial_state,
            output_final_state=output_final_state,
            use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
            **kwargs,
        )

    import torch

    B, T, Hk, K = query.shape
    Hv, V = value.shape[2], value.shape[3]
    assert Hk > 0 and Hv % Hk == 0, f"expected Hv divisible by Hk, got Hk={Hk} Hv={Hv}"
    q = query.contiguous()
    k = key.contiguous()
    v = value.contiguous()
    gg = g.contiguous()
    bb = beta.contiguous()
    if initial_state is not None:
        init = initial_state.to(torch.float32).contiguous()
    else:
        init = None

    out = torch.empty(B, T, Hv, V, dtype=value.dtype, device=value.device)
    if output_final_state:
        final_state = torch.empty(B, Hv, K, V, dtype=torch.float32, device=value.device)
    else:
        final_state = None

    grid = (B, Hv, (V + BLOCK_V - 1) // BLOCK_V)
    _triton_gdn_recurrence_kernel[grid](
        q, k, v, gg, bb,
        init if init is not None else q,  # dummy pointer when unused
        out,
        final_state if final_state is not None else q,
        T, Hk, Hv, K, V,
        q.stride(0), q.stride(1), q.stride(2),
        k.stride(0), k.stride(1), k.stride(2),
        v.stride(0), v.stride(1), v.stride(2),
        gg.stride(0), gg.stride(1),
        init.stride(0) if init is not None else 0,
        init.stride(1) if init is not None else 0,
        out.stride(0), out.stride(1), out.stride(2),
        final_state.stride(0) if final_state is not None else 0,
        final_state.stride(1) if final_state is not None else 0,
        HAS_INIT=init is not None,
        OUT_FINAL=output_final_state,
        L2_NORM=bool(use_qk_l2norm_in_kernel),
        BLOCK_K=triton.next_power_of_2(K),
        BLOCK_V=BLOCK_V,
    )
    return out, final_state


# ---------------------------------------------------------------------------
# transformers monkeypatch context manager
# ---------------------------------------------------------------------------
_QWEN35_MOD_PATH = "transformers.models.qwen3_5.modeling_qwen3_5"


@contextlib.contextmanager
def patch_qwen35_triton_gdn(enabled: bool = True):
    """Patch (and restore) ``torch_recurrent_gated_delta_rule`` and short-verify ``torch_chunk_gated_delta_rule`` in Qwen3.5."""
    if not enabled:
        yield False
        return
    asm.assert_gpu0_only("cuda:0")
    try:
        mod = importlib.import_module(_QWEN35_MOD_PATH)
    except Exception as exc:  # transformers missing / module absent: clean no-op
        raise RuntimeError(
            f"{_QWEN35_MOD_PATH} is not importable; cannot patch the Qwen3.5 GDN fastpath"
        ) from exc
    if not hasattr(mod, "torch_recurrent_gated_delta_rule"):
        raise RuntimeError(f"{_QWEN35_MOD_PATH} has no torch_recurrent_gated_delta_rule to patch")
    original_rec = mod.torch_recurrent_gated_delta_rule
    original_chunk = getattr(mod, "torch_chunk_gated_delta_rule", None)

    def _chunk_or_triton(
        query: Any,
        key: Any,
        value: Any,
        g: Any,
        beta: Any,
        chunk_size: int = 64,
        initial_state: Any = None,
        output_final_state: bool = False,
        use_qk_l2norm_in_kernel: bool = False,
        **kwargs: Any,
    ) -> tuple[Any, Any]:
        # Avoid 64-token chunk padding overhead on short speculative verify sequences (T <= 16).
        if query.shape[1] <= 16 and query.shape[1] > 0:
            return triton_recurrent_gated_delta_rule(
                query,
                key,
                value,
                g=g,
                beta=beta,
                initial_state=initial_state,
                output_final_state=output_final_state,
                use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
                **kwargs,
            )
        return original_chunk(
            query,
            key,
            value,
            g=g,
            beta=beta,
            chunk_size=chunk_size,
            initial_state=initial_state,
            output_final_state=output_final_state,
            use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
            **kwargs,
        )

    mod.torch_recurrent_gated_delta_rule = triton_recurrent_gated_delta_rule
    if original_chunk is not None:
        mod.torch_chunk_gated_delta_rule = _chunk_or_triton
    try:
        yield True
    finally:
        mod.torch_recurrent_gated_delta_rule = original_rec
        if original_chunk is not None:
            mod.torch_chunk_gated_delta_rule = original_chunk


# ---------------------------------------------------------------------------
# Self-test
# ---------------------------------------------------------------------------
def _run_self_test() -> int:
    import torch

    failures: list[str] = []
    dev0_ok = torch.cuda.is_available() and torch.cuda.device_count() > 0
    if dev0_ok:
        torch.cuda.set_device(0)  # GPU 0 only; never touch cuda:1

    def _check(name: str, fn: Any) -> None:
        try:
            fn()
            print(f"  PASS  {name}")
        except Exception as exc:  # pragma: no cover
            failures.append(name)
            print(f"  FAIL  {name}: {exc}")

    def _make_inputs(T: int, device: str, dtype: Any, seed: int) -> tuple[Any, ...]:
        gen = torch.Generator(device="cpu").manual_seed(seed)
        B, Hk, Hv, K, V = 1, 16, 32, 128, 128

        def _rand(*shape: int) -> Any:
            return torch.rand(*shape, generator=gen).to(device=device, dtype=dtype)

        query = _rand(B, T, Hk, K)
        key = _rand(B, T, Hk, K)
        value = _rand(B, T, Hv, V)
        g = -torch.rand(B, T, Hv, generator=gen).to(device=device, dtype=torch.float32) * 0.2
        beta = torch.rand(B, T, Hv, generator=gen).to(device=device, dtype=torch.float32) * 0.9 + 0.05
        return query, key, value, g.to(device), beta.to(device)

    def _case_cpu_reference_parity() -> None:
        # CPU: public entry must fall back to the FP32 reference bit-exactly.
        for T in (1, 6):
            query, key, value, g, beta = _make_inputs(T, "cpu", torch.float32, seed=42 + T)
            out_fused, state_fused = triton_recurrent_gated_delta_rule(
                query, key, value, g, beta,
                output_final_state=True, use_qk_l2norm_in_kernel=True,
            )
            out_ref, state_ref = _torch_reference_gated_delta_rule(
                query, key, value, g, beta,
                output_final_state=True, use_qk_l2norm_in_kernel=True,
            )
            assert torch.equal(out_fused, out_ref), f"CPU parity broke at T={T} (out)"
            assert state_fused is not None and torch.equal(state_fused, state_ref), f"CPU parity broke at T={T} (state)"
            assert out_fused.dtype == torch.float32
            assert state_fused.dtype == torch.float32

    def _case_triton_vs_reference() -> None:
        if not dev0_ok:
            print("  SKIP  triton vs torch reference (no CUDA GPU 0)")
            return
        device = "cuda:0"
        for dtype, tol in ((torch.float32, 5e-4), (torch.bfloat16, 5e-3)):
            for T in (1, 6):
                for use_init in (False, True):
                    query, key, value, g, beta = _make_inputs(T, device, dtype, seed=7 + T + int(use_init))
                    init_state = None
                    if use_init:
                        gen = torch.Generator(device="cpu").manual_seed(101 + T)
                        init_state = (torch.randn(1, 32, 128, 128, generator=gen) * 0.1).to(
                            device=device, dtype=torch.float32
                        )
                    out_ref, state_ref = _torch_reference_gated_delta_rule(
                        query, key, value, g, beta,
                        initial_state=init_state,
                        output_final_state=True, use_qk_l2norm_in_kernel=True,
                    )
                    out_tri, state_tri = triton_recurrent_gated_delta_rule(
                        query, key, value, g, beta,
                        initial_state=init_state,
                        output_final_state=True, use_qk_l2norm_in_kernel=True,
                    )
                    torch.cuda.synchronize(0)
                    max_abs_diff = float((out_tri.float() - out_ref.float()).abs().max())
                    max_state_diff = float((state_tri - state_ref).abs().max())
                    assert out_tri.dtype == dtype, "triton output must preserve input dtype"
                    assert state_tri.dtype == torch.float32, "final state must be FP32"
                    assert max_abs_diff < tol, f"dtype={dtype} T={T} init={use_init}: max_abs_diff={max_abs_diff:.3e} >= {tol}"
                    assert max_state_diff < tol, f"dtype={dtype} T={T} init={use_init}: state_diff={max_state_diff:.3e} >= {tol}"
                    print(f"        dtype={str(dtype).split('.')[-1]} T={T} init={use_init}: max_abs_diff={max_abs_diff:.3e} state_diff={max_state_diff:.3e}")

    def _case_gpu1_refusal() -> None:
        try:
            asm.assert_gpu0_only("cuda:1")
        except ValueError:
            return
        raise AssertionError("patch_qwen35_triton_gdn must refuse cuda:1 via assert_gpu0_only")

    print("triton_gdn_fastpath --self-test")
    _check("cpu_reference_parity", _case_cpu_reference_parity)
    _check("triton_vs_torch_reference", _case_triton_vs_reference)
    _check("gpu1_refusal", _case_gpu1_refusal)
    if failures:
        print(f"FAILED ({len(failures)}): {failures}")
        return 1
    print("OK")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Blackwell Triton fused GDN verify fastpath")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args(argv)
    if args.self_test:
        return _run_self_test()
    ap.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
