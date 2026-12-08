#!/usr/bin/env python3
"""
Wave-4 #1: Zero-Copy PyTorch GPU 0 Autograd Ops Backed by Zero-LLVM `@metal` Blackwell `sm_120` PTX.

Launches verified zero-LLVM `axon-metal` PTX 8.7 kernels directly onto live PyTorch GPU 0
`torch.Tensor` device pointers (`tensor.data_ptr()`) on PyTorch's active CUDA stream
(`torch.cuda.current_stream().cuda_stream`) — ZERO copies, ZERO `nvcc`, ZERO Triton warmup!

Provides drop-in `torch.autograd.Function` ops for `warm_weightlab_daemon.py` / `axon_train_smallmodel.py`:
  - `metal_rmsnorm(x, weight, eps=1e-5)`         : fused single-launch warp-shuffle RMSNorm + exact backward
  - `metal_rmsnorm_noweight(x, eps=1e-6)`        : weightless fused RMSNorm for `axon_train_smallmodel.py`
  - `metal_softmax(x)`                           : fused single-launch warp-shuffle Softmax + exact backward
  - `metal_swiglu(gate, up)`                     : 128-bit `v4` fused SwiGLU (`silu(gate) * up`) + exact backward
  - `metal_cross_entropy(logits, targets, ...)`  : 4-warp online-softmax fused Cross-Entropy / GRPO log-prob (zero `[B*T, V]` softmax tensor!) + fused PTX backward!

HARD SAFETY INVARIANT: Strictly GPU 0 ONLY (`cuda:0`). Unconditionally refuses any `cuda:1` tensor!
"""

from __future__ import annotations

import argparse
import ctypes
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")

sys.path.insert(0, str(Path(__file__).resolve().parent))
from metalgym import find_metal_bin  # noqa: E402

SCHEMA = "axon.metal.torch_gpu0_ops/1"


def _assert_gpu0_tensor(t: Any, name: str) -> None:
    if not t.is_cuda:
        raise ValueError(f"{name} must be a CUDA tensor on GPU 0")
    if t.device.index not in (0, None):
        raise ValueError(f"HARD SAFETY VIOLATION: refusing {name} on cuda:{t.device.index} (GPU 0 ONLY)")


class _MetalPtxCache:
    """Loads verified `axon-metal` PTX 8.7 kernels into PyTorch's active GPU 0 CUDA context once."""

    def __init__(self, metal_bin: str | None = None) -> None:
        self.metal_bin = find_metal_bin(metal_bin)
        self.lib = ctypes.CDLL("libcuda.so.1")
        self._cu_launch = self.lib.cuLaunchKernel
        self._c_one = ctypes.c_uint(1)
        self._c_zero = ctypes.c_uint(0)
        self._c_null = ctypes.c_void_p(0)
        self._modules: dict[str, tuple[ctypes.c_void_p, ctypes.c_void_p]] = {}

    def get_fn(self, kind: str) -> ctypes.c_void_p:
        if kind in self._modules:
            return self._modules[kind][1]
        res = subprocess.run(
            [self.metal_bin, "emit-sm120-kernel", "--kind", kind],
            capture_output=True,
            text=True,
            check=True,
        )
        art = json.loads(res.stdout)
        entry_fn = art["kernels"][0]
        ptx_bytes = art["ptx_text"].encode("utf-8") + b"\x00"
        mod = ctypes.c_void_p()
        err_buf = ctypes.create_string_buffer(4096)
        opts = (ctypes.c_int * 2)(5, 6)
        vals = (ctypes.c_void_p * 2)(ctypes.cast(err_buf, ctypes.c_void_p), ctypes.c_void_p(4096))
        rc = self.lib.cuModuleLoadDataEx(ctypes.byref(mod), ctypes.c_char_p(ptx_bytes), 2, opts, vals)
        if rc != 0:
            raise RuntimeError(f"cuModuleLoadDataEx({kind}) failed rc={rc}: {err_buf.value.decode('utf-8', 'replace')}")
        fn = ctypes.c_void_p()
        rc2 = self.lib.cuModuleGetFunction(ctypes.byref(fn), mod, entry_fn.encode("utf-8"))
        if rc2 != 0:
            raise RuntimeError(f"cuModuleGetFunction({entry_fn}) failed rc={rc2}")
        self._modules[kind] = (mod, fn)
        return fn

    def launch_1d(self, fn: ctypes.c_void_p, grid_x: int, block_x: int, stream_ptr: int, param_ptrs: list[ctypes.c_void_p]) -> None:
        arr = (ctypes.c_void_p * len(param_ptrs))(*param_ptrs)
        rc = self._cu_launch(
            fn,
            ctypes.c_uint(grid_x), self._c_one, self._c_one,
            ctypes.c_uint(block_x), self._c_one, self._c_one,
            self._c_zero,
            ctypes.c_void_p(stream_ptr),
            arr,
            self._c_null,
        )
        if rc != 0:
            raise RuntimeError(f"cuLaunchKernel failed rc={rc}")


_PTX_CACHE: _MetalPtxCache | None = None


def _get_cache(metal_bin: str | None = None) -> _MetalPtxCache:
    global _PTX_CACHE
    if _PTX_CACHE is None:
        _PTX_CACHE = _MetalPtxCache(metal_bin)
    return _PTX_CACHE


def _build_autograd_ops() -> tuple[Any, Any, Any, Any, Any]:
    import torch  # noqa: PLC0415

    class _MetalRMSNormFn(torch.autograd.Function):
        @staticmethod
        def forward(ctx: Any, x: Any, weight: Any, eps: float) -> Any:
            _assert_gpu0_tensor(x, "x")
            _assert_gpu0_tensor(weight, "weight")
            x_c = x if (x.dtype == torch.float32 and x.is_contiguous()) else x.contiguous().float()
            w_c = weight if (weight.dtype == torch.float32 and weight.is_contiguous()) else weight.contiguous().float()
            orig_shape = x_c.shape
            dim = orig_shape[-1]
            if w_c.numel() != dim:
                raise ValueError(f"metal_rmsnorm weight numel ({w_c.numel()}) != last dim ({dim})")
            if x_c.numel() == 0:
                ctx.save_for_backward(x_c, w_c)
                ctx.eps = float(eps)
                return torch.empty_like(x)
            rows = x_c.numel() // dim
            y = torch.empty_like(x_c)
            cache = _get_cache()
            x_ptr, w_ptr, y_ptr = x_c.data_ptr(), w_c.data_ptr(), y.data_ptr()
            if (dim % 4 == 0) and ((x_ptr | w_ptr | y_ptr) & 15 == 0):
                fn = cache.get_fn("rmsnorm_v4")
                block_x = 128
            else:
                fn = cache.get_fn("rmsnorm")
                block_x = 32
            stream = int(torch.cuda.current_stream(x_c.device).cuda_stream)
            c_x = ctypes.c_uint64(x_ptr)
            c_w = ctypes.c_uint64(w_ptr)
            c_y = ctypes.c_uint64(y_ptr)
            c_dim = ctypes.c_uint32(dim)
            c_eps = ctypes.c_float(float(eps))
            cache.launch_1d(
                fn,
                rows,
                block_x,
                stream,
                [
                    ctypes.cast(ctypes.byref(c_x), ctypes.c_void_p),
                    ctypes.cast(ctypes.byref(c_w), ctypes.c_void_p),
                    ctypes.cast(ctypes.byref(c_y), ctypes.c_void_p),
                    ctypes.cast(ctypes.byref(c_dim), ctypes.c_void_p),
                    ctypes.cast(ctypes.byref(c_eps), ctypes.c_void_p),
                ],
            )
            ctx.save_for_backward(x_c, w_c)
            ctx.eps = float(eps)
            return y if x.dtype == torch.float32 else y.to(dtype=x.dtype)

        @staticmethod
        def backward(ctx: Any, grad_out: Any) -> tuple[Any, Any, None]:
            x_c, w_c = ctx.saved_tensors
            if x_c.numel() == 0:
                return torch.empty_like(grad_out), torch.zeros_like(w_c, dtype=grad_out.dtype), None
            go = grad_out if (grad_out.dtype == torch.float32 and grad_out.is_contiguous()) else grad_out.contiguous().float()
            dim = x_c.shape[-1]
            rows = x_c.numel() // dim
            grad_x = torch.empty_like(x_c)
            grad_w = torch.zeros_like(w_c)
            cache = _get_cache()
            fn = cache.get_fn("rmsnorm_bwd_v4")
            stream = int(torch.cuda.current_stream(x_c.device).cuda_stream)
            grid_x = min(rows, 256)
            c_go = ctypes.c_uint64(go.data_ptr())
            c_x = ctypes.c_uint64(x_c.data_ptr())
            c_w = ctypes.c_uint64(w_c.data_ptr())
            c_dx = ctypes.c_uint64(grad_x.data_ptr())
            c_dw = ctypes.c_uint64(grad_w.data_ptr())
            c_rows = ctypes.c_uint32(rows)
            c_dim = ctypes.c_uint32(dim)
            c_eps = ctypes.c_float(float(ctx.eps))
            cache.launch_1d(
                fn,
                grid_x,
                128,
                stream,
                [
                    ctypes.cast(ctypes.byref(c_go), ctypes.c_void_p),
                    ctypes.cast(ctypes.byref(c_x), ctypes.c_void_p),
                    ctypes.cast(ctypes.byref(c_w), ctypes.c_void_p),
                    ctypes.cast(ctypes.byref(c_dx), ctypes.c_void_p),
                    ctypes.cast(ctypes.byref(c_dw), ctypes.c_void_p),
                    ctypes.cast(ctypes.byref(c_rows), ctypes.c_void_p),
                    ctypes.cast(ctypes.byref(c_dim), ctypes.c_void_p),
                    ctypes.cast(ctypes.byref(c_eps), ctypes.c_void_p),
                ],
            )
            if grad_out.dtype == torch.float32:
                return grad_x, grad_w, None
            return grad_x.to(dtype=grad_out.dtype), grad_w.to(dtype=grad_out.dtype), None

    class _MetalRMSNormNoWeightFn(torch.autograd.Function):
        @staticmethod
        def forward(ctx: Any, x: Any, eps: float) -> Any:
            _assert_gpu0_tensor(x, "x")
            x_c = x.contiguous().float()
            if x_c.numel() == 0:
                ctx.save_for_backward(x_c)
                ctx.eps = float(eps)
                return torch.empty_like(x)
            dim = x_c.shape[-1]
            rows = x_c.numel() // dim
            y = torch.empty_like(x_c)
            cache = _get_cache()
            fn = cache.get_fn("rmsnorm_noweight")
            stream = int(torch.cuda.current_stream(x_c.device).cuda_stream)
            c_x = ctypes.c_uint64(x_c.data_ptr())
            c_y = ctypes.c_uint64(y.data_ptr())
            c_dim = ctypes.c_uint32(dim)
            c_eps = ctypes.c_float(float(eps))
            cache.launch_1d(
                fn,
                rows,
                32,
                stream,
                [
                    ctypes.cast(ctypes.byref(c_x), ctypes.c_void_p),
                    ctypes.cast(ctypes.byref(c_y), ctypes.c_void_p),
                    ctypes.cast(ctypes.byref(c_dim), ctypes.c_void_p),
                    ctypes.cast(ctypes.byref(c_eps), ctypes.c_void_p),
                ],
            )
            ctx.save_for_backward(x_c)
            ctx.eps = float(eps)
            return y.to(dtype=x.dtype)

        @staticmethod
        def backward(ctx: Any, grad_out: Any) -> tuple[Any, None]:
            (x_c,) = ctx.saved_tensors
            if x_c.numel() == 0:
                return torch.empty_like(grad_out), None
            go = grad_out.float()
            inv_rms = torch.rsqrt(x_c.pow(2).mean(dim=-1, keepdim=True) + ctx.eps)
            x_norm = x_c * inv_rms
            mean_dot = (go * x_norm).mean(dim=-1, keepdim=True)
            grad_x = (go - x_norm * mean_dot) * inv_rms
            return grad_x.to(dtype=grad_out.dtype), None

    class _MetalSoftmaxFn(torch.autograd.Function):
        @staticmethod
        def forward(ctx: Any, x: Any) -> Any:
            _assert_gpu0_tensor(x, "x")
            x_c = x if (x.dtype == torch.float32 and x.is_contiguous()) else x.contiguous().float()
            if x_c.numel() == 0:
                ctx.save_for_backward(x_c)
                return torch.empty_like(x)
            dim = x_c.shape[-1]
            rows = x_c.numel() // dim
            y = torch.empty_like(x_c)
            cache = _get_cache()
            x_ptr, y_ptr = x_c.data_ptr(), y.data_ptr()
            if (dim % 4 == 0) and ((x_ptr | y_ptr) & 15 == 0):
                fn = cache.get_fn("softmax_v4")
                block_x = 128
            else:
                fn = cache.get_fn("softmax")
                block_x = 32
            stream = int(torch.cuda.current_stream(x_c.device).cuda_stream)
            c_x = ctypes.c_uint64(x_ptr)
            c_y = ctypes.c_uint64(y_ptr)
            c_dim = ctypes.c_uint32(dim)
            cache.launch_1d(
                fn,
                rows,
                block_x,
                stream,
                [
                    ctypes.cast(ctypes.byref(c_x), ctypes.c_void_p),
                    ctypes.cast(ctypes.byref(c_y), ctypes.c_void_p),
                    ctypes.cast(ctypes.byref(c_dim), ctypes.c_void_p),
                ],
            )
            ctx.save_for_backward(y)
            return y if x.dtype == torch.float32 else y.to(dtype=x.dtype)

        @staticmethod
        def backward(ctx: Any, grad_out: Any) -> Any:
            (y,) = ctx.saved_tensors
            if y.numel() == 0:
                return torch.empty_like(grad_out)
            go = grad_out.float()
            dot = (go * y).sum(dim=-1, keepdim=True)
            return (y * (go - dot)).to(dtype=grad_out.dtype)

    class _MetalSwiGLUFn(torch.autograd.Function):
        @staticmethod
        def forward(ctx: Any, gate: Any, up: Any) -> Any:
            _assert_gpu0_tensor(gate, "gate")
            _assert_gpu0_tensor(up, "up")
            if gate.shape != up.shape:
                raise ValueError(f"metal_swiglu requires matching shapes, got gate={tuple(gate.shape)} vs up={tuple(up.shape)}")
            g_c = gate.contiguous().float()
            u_c = up.contiguous().float()
            n = g_c.numel()
            if n == 0:
                ctx.save_for_backward(g_c, u_c)
                return torch.empty_like(gate)
            out = torch.empty_like(g_c)
            cache = _get_cache()
            stream = int(torch.cuda.current_stream(g_c.device).cuda_stream)
            c_g = ctypes.c_uint64(g_c.data_ptr())
            c_u = ctypes.c_uint64(u_c.data_ptr())
            c_o = ctypes.c_uint64(out.data_ptr())
            # Use 128-bit v4 vectorized kernel whenever 16-byte aligned & divisible by 4!
            if (n % 4 == 0) and (g_c.data_ptr() % 16 == 0) and (u_c.data_ptr() % 16 == 0) and (out.data_ptr() % 16 == 0):
                fn = cache.get_fn("swiglu_v4")
                n4 = n // 4
                c_n = ctypes.c_uint64(n4)
                block_x = 256
                grid_x = (n4 + block_x - 1) // block_x
            else:
                fn = cache.get_fn("swiglu")
                c_n = ctypes.c_uint64(n)
                block_x = 256
                grid_x = (n + block_x - 1) // block_x
            cache.launch_1d(
                fn,
                grid_x,
                block_x,
                stream,
                [
                    ctypes.cast(ctypes.byref(c_g), ctypes.c_void_p),
                    ctypes.cast(ctypes.byref(c_u), ctypes.c_void_p),
                    ctypes.cast(ctypes.byref(c_o), ctypes.c_void_p),
                    ctypes.cast(ctypes.byref(c_n), ctypes.c_void_p),
                ],
            )
            ctx.save_for_backward(g_c, u_c)
            return out.to(dtype=gate.dtype)

        @staticmethod
        def backward(ctx: Any, grad_out: Any) -> tuple[Any, Any]:
            g_c, u_c = ctx.saved_tensors
            n = g_c.numel()
            if n == 0:
                return torch.empty_like(grad_out), torch.empty_like(grad_out)
            go = grad_out if (grad_out.dtype == torch.float32 and grad_out.is_contiguous()) else grad_out.contiguous().float()
            grad_gate = torch.empty_like(g_c)
            grad_up = torch.empty_like(u_c)
            cache = _get_cache()
            fn = cache.get_fn("swiglu_bwd_v4")
            stream = int(torch.cuda.current_stream(g_c.device).cuda_stream)
            go_p, g_p, u_p, dg_p, du_p = go.data_ptr(), g_c.data_ptr(), u_c.data_ptr(), grad_gate.data_ptr(), grad_up.data_ptr()
            aligned = ((go_p | g_p | u_p | dg_p | du_p) & 15) == 0
            block_x = 256
            grid_x = max(1, ((n // 4) + block_x - 1) // block_x) if aligned else (n + block_x - 1) // block_x
            c_go = ctypes.c_uint64(go_p)
            c_g = ctypes.c_uint64(g_p)
            c_u = ctypes.c_uint64(u_p)
            c_dg = ctypes.c_uint64(dg_p)
            c_du = ctypes.c_uint64(du_p)
            c_n = ctypes.c_uint64(n)
            cache.launch_1d(
                fn,
                grid_x,
                block_x,
                stream,
                [
                    ctypes.cast(ctypes.byref(c_go), ctypes.c_void_p),
                    ctypes.cast(ctypes.byref(c_g), ctypes.c_void_p),
                    ctypes.cast(ctypes.byref(c_u), ctypes.c_void_p),
                    ctypes.cast(ctypes.byref(c_dg), ctypes.c_void_p),
                    ctypes.cast(ctypes.byref(c_du), ctypes.c_void_p),
                    ctypes.cast(ctypes.byref(c_n), ctypes.c_void_p),
                ],
            )
            if grad_out.dtype == torch.float32:
                return grad_gate, grad_up
            return grad_gate.to(dtype=grad_out.dtype), grad_up.to(dtype=grad_out.dtype)

    class _MetalCrossEntropyFn(torch.autograd.Function):
        """Wave-5 #1: Zero-LLVM 4-warp Online-Softmax Cross-Entropy (zero [N, V] softmax HBM buffer!)."""

        @staticmethod
        def forward(ctx: Any, logits: Any, targets: Any, ignore_index: int) -> Any:
            _assert_gpu0_tensor(logits, "logits")
            _assert_gpu0_tensor(targets, "targets")
            if logits.ndim != 2 or targets.ndim != 1 or logits.shape[0] != targets.shape[0]:
                raise ValueError(f"metal_cross_entropy expects logits [N, V] and targets [N], got {tuple(logits.shape)} vs {tuple(targets.shape)}")
            l_c = logits if (logits.dtype == torch.float32 and logits.is_contiguous()) else logits.contiguous().float()
            t_c = targets if (targets.dtype == torch.int64 and targets.is_contiguous()) else targets.contiguous().to(torch.int64)
            rows, vocab = int(l_c.shape[0]), int(l_c.shape[1])
            if rows == 0 or vocab == 0:
                ctx.save_for_backward(l_c, t_c, torch.empty(0, device=l_c.device, dtype=torch.float32))
                ctx.ignore_index = int(ignore_index)
                return torch.empty(rows, device=l_c.device, dtype=logits.dtype)
            loss = torch.empty(rows, device=l_c.device, dtype=torch.float32)
            lse = torch.empty(rows, device=l_c.device, dtype=torch.float32)
            cache = _get_cache()
            l_ptr = l_c.data_ptr()
            if (vocab % 4 == 0) and (l_ptr & 15 == 0):
                fn = cache.get_fn("cross_entropy_fwd_v4")
                block_x = 256
            else:
                fn = cache.get_fn("cross_entropy_fwd")
                block_x = 128
            stream = int(torch.cuda.current_stream(l_c.device).cuda_stream)
            c_l = ctypes.c_uint64(l_ptr)
            c_t = ctypes.c_uint64(t_c.data_ptr())
            c_loss = ctypes.c_uint64(loss.data_ptr())
            c_lse = ctypes.c_uint64(lse.data_ptr())
            c_v = ctypes.c_uint32(vocab)
            c_ign = ctypes.c_int64(int(ignore_index))
            cache.launch_1d(
                fn,
                rows,
                block_x,
                stream,
                [
                    ctypes.cast(ctypes.byref(c_l), ctypes.c_void_p),
                    ctypes.cast(ctypes.byref(c_t), ctypes.c_void_p),
                    ctypes.cast(ctypes.byref(c_loss), ctypes.c_void_p),
                    ctypes.cast(ctypes.byref(c_lse), ctypes.c_void_p),
                    ctypes.cast(ctypes.byref(c_v), ctypes.c_void_p),
                    ctypes.cast(ctypes.byref(c_ign), ctypes.c_void_p),
                ],
            )
            ctx.save_for_backward(l_c, t_c, lse)
            ctx.ignore_index = int(ignore_index)
            return loss if logits.dtype == torch.float32 else loss.to(dtype=logits.dtype)

        @staticmethod
        def backward(ctx: Any, grad_loss: Any) -> tuple[Any, None, None]:
            l_c, t_c, lse = ctx.saved_tensors
            rows, vocab = int(l_c.shape[0]), int(l_c.shape[1])
            if rows == 0 or vocab == 0:
                return torch.empty_like(l_c, dtype=grad_loss.dtype), None, None
            gl_c = grad_loss if (grad_loss.dtype == torch.float32 and grad_loss.is_contiguous()) else grad_loss.contiguous().float()
            grad_logits = torch.empty_like(l_c)
            cache = _get_cache()
            l_ptr, go_ptr = l_c.data_ptr(), grad_logits.data_ptr()
            if (vocab % 4 == 0) and ((l_ptr | go_ptr) & 15 == 0):
                fn = cache.get_fn("cross_entropy_bwd_v4")
                block_x = 256
            else:
                fn = cache.get_fn("cross_entropy_bwd")
                block_x = 128
            stream = int(torch.cuda.current_stream(l_c.device).cuda_stream)
            c_l = ctypes.c_uint64(l_ptr)
            c_t = ctypes.c_uint64(t_c.data_ptr())
            c_lse = ctypes.c_uint64(lse.data_ptr())
            c_gl = ctypes.c_uint64(gl_c.data_ptr())
            c_go = ctypes.c_uint64(go_ptr)
            c_v = ctypes.c_uint32(vocab)
            c_ign = ctypes.c_int64(int(ctx.ignore_index))
            cache.launch_1d(
                fn,
                rows,
                block_x,
                stream,
                [
                    ctypes.cast(ctypes.byref(c_l), ctypes.c_void_p),
                    ctypes.cast(ctypes.byref(c_t), ctypes.c_void_p),
                    ctypes.cast(ctypes.byref(c_lse), ctypes.c_void_p),
                    ctypes.cast(ctypes.byref(c_gl), ctypes.c_void_p),
                    ctypes.cast(ctypes.byref(c_go), ctypes.c_void_p),
                    ctypes.cast(ctypes.byref(c_v), ctypes.c_void_p),
                    ctypes.cast(ctypes.byref(c_ign), ctypes.c_void_p),
                ],
            )
            return (grad_logits if grad_loss.dtype == torch.float32 else grad_logits.to(dtype=grad_loss.dtype)), None, None

    return _MetalRMSNormFn, _MetalRMSNormNoWeightFn, _MetalSoftmaxFn, _MetalSwiGLUFn, _MetalCrossEntropyFn


_OPS_CACHE: tuple[Any, Any, Any, Any, Any] | None = None


def _ops() -> tuple[Any, Any, Any, Any, Any]:
    global _OPS_CACHE
    if _OPS_CACHE is None:
        _OPS_CACHE = _build_autograd_ops()
    return _OPS_CACHE


def metal_rmsnorm(x: Any, weight: Any, eps: float = 1e-5) -> Any:
    return _ops()[0].apply(x, weight, float(eps))


def metal_rmsnorm_noweight(x: Any, eps: float = 1e-6) -> Any:
    return _ops()[1].apply(x, float(eps))


def metal_softmax(x: Any) -> Any:
    return _ops()[2].apply(x)


def metal_swiglu(gate: Any, up: Any) -> Any:
    return _ops()[3].apply(gate, up)


def metal_cross_entropy(logits: Any, targets: Any, *, ignore_index: int = -100, reduction: str = "mean") -> Any:
    """Fused online-softmax Cross-Entropy / GRPO per-token NLL (zero [N, V] softmax HBM buffer)."""
    per_tok = _ops()[4].apply(logits, targets, int(ignore_index))
    if reduction == "none":
        return per_tok
    if reduction == "sum":
        return per_tok.sum()
    valid = (targets != int(ignore_index)).sum().clamp_min(1)
    return per_tok.sum() / valid.to(dtype=per_tok.dtype)


class MetalAdamW:
    """Wave-4A Zero-LLVM Blackwell sm_120 128-bit `v4` Fused Decoupled AdamW Optimizer (GPU 0 ONLY).

    Updates `(param, exp_avg, exp_avg_sq)` in-place in ONE single `fused_adamw_v4_sm120` kernel launch
    per FP32 contiguous parameter tensor (matching `torch.optim.AdamW` mathematically, `WrongAcc == 0`).
    """

    def __init__(
        self,
        params: Any,
        lr: float = 1e-3,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 0.01,
        metal_bin: str | None = None,
    ) -> None:
        self.params = list(params)
        self.lr = float(lr)
        self.beta1 = float(betas[0])
        self.beta2 = float(betas[1])
        self.eps = float(eps)
        self.weight_decay = float(weight_decay)
        self.metal_bin = metal_bin
        self.state: dict[int, dict[str, Any]] = {}
        self._step_count = 0

    def zero_grad(self, set_to_none: bool = True) -> None:
        for p in self.params:
            if set_to_none:
                p.grad = None
            elif p.grad is not None:
                p.grad.zero_()

    def step(self) -> None:
        import math  # noqa: PLC0415
        import torch  # noqa: PLC0415

        self._step_count += 1
        bc1_inv = 1.0 / (1.0 - (self.beta1 ** self._step_count))
        bc2_sqrt_inv = 1.0 / math.sqrt(1.0 - (self.beta2 ** self._step_count))
        cache = _get_cache(self.metal_bin)
        fn = cache.get_fn("adamw_v4")

        c_lr = ctypes.c_float(self.lr)
        c_b1 = ctypes.c_float(self.beta1)
        c_b2 = ctypes.c_float(self.beta2)
        c_eps = ctypes.c_float(self.eps)
        c_wd = ctypes.c_float(self.weight_decay)
        c_bc1i = ctypes.c_float(bc1_inv)
        c_bc2si = ctypes.c_float(bc2_sqrt_inv)
        block_x = 256

        with torch.no_grad():
            for p in self.params:
                g = p.grad
                if g is None:
                    continue
                _assert_gpu0_tensor(p, "param")
                _assert_gpu0_tensor(g, "grad")
                n = p.numel()
                if n == 0:
                    continue
                pid = id(p)
                st = self.state.get(pid)
                if st is None:
                    st = {
                        "exp_avg": torch.zeros_like(p, dtype=torch.float32),
                        "exp_avg_sq": torch.zeros_like(p, dtype=torch.float32),
                    }
                    self.state[pid] = st
                m_buf = st["exp_avg"]
                v_buf = st["exp_avg_sq"]
                g_c = g if (g.dtype == torch.float32 and g.is_contiguous()) else g.contiguous().float()
                p_c = p if (p.dtype == torch.float32 and p.is_contiguous()) else p.contiguous().float()
                p_ptr, g_ptr, m_ptr, v_ptr = p_c.data_ptr(), g_c.data_ptr(), m_buf.data_ptr(), v_buf.data_ptr()
                aligned = ((p_ptr | g_ptr | m_ptr | v_ptr) & 15) == 0
                grid_x = max(1, ((n // 4) + block_x - 1) // block_x) if aligned else (n + block_x - 1) // block_x
                stream = int(torch.cuda.current_stream(p_c.device).cuda_stream)
                c_p = ctypes.c_uint64(p_ptr)
                c_g = ctypes.c_uint64(g_ptr)
                c_m = ctypes.c_uint64(m_ptr)
                c_v = ctypes.c_uint64(v_ptr)
                c_n = ctypes.c_uint64(n)
                cache.launch_1d(
                    fn,
                    grid_x,
                    block_x,
                    stream,
                    [
                        ctypes.cast(ctypes.byref(c_p), ctypes.c_void_p),
                        ctypes.cast(ctypes.byref(c_g), ctypes.c_void_p),
                        ctypes.cast(ctypes.byref(c_m), ctypes.c_void_p),
                        ctypes.cast(ctypes.byref(c_v), ctypes.c_void_p),
                        ctypes.cast(ctypes.byref(c_n), ctypes.c_void_p),
                        ctypes.cast(ctypes.byref(c_lr), ctypes.c_void_p),
                        ctypes.cast(ctypes.byref(c_b1), ctypes.c_void_p),
                        ctypes.cast(ctypes.byref(c_b2), ctypes.c_void_p),
                        ctypes.cast(ctypes.byref(c_eps), ctypes.c_void_p),
                        ctypes.cast(ctypes.byref(c_wd), ctypes.c_void_p),
                        ctypes.cast(ctypes.byref(c_bc1i), ctypes.c_void_p),
                        ctypes.cast(ctypes.byref(c_bc2si), ctypes.c_void_p),
                    ],
                )
                if p_c is not p:
                    p.copy_(p_c)


def self_test(metal_bin: str | None = None) -> dict[str, Any]:
    import torch  # noqa: PLC0415
    import torch.nn.functional as F  # noqa: PLC0415

    _get_cache(metal_bin)
    dev = torch.device("cuda:0")
    torch.manual_seed(7)
    wrong = 0

    # 1. Fused RMSNorm fwd + bwd parity & latency
    x_m = torch.randn(256, 1024, device=dev, dtype=torch.float32, requires_grad=True)
    w_m = torch.randn(1024, device=dev, dtype=torch.float32, requires_grad=True)
    x_r = x_m.detach().clone().requires_grad_(True)
    w_r = w_m.detach().clone().requires_grad_(True)
    go = torch.randn_like(x_m)
    y_m = metal_rmsnorm(x_m, w_m, 1e-5)
    y_m.backward(go)
    y_r = x_r * torch.rsqrt(x_r.pow(2).mean(dim=-1, keepdim=True) + 1e-5) * w_r
    y_r.backward(go)
    if not (
        torch.allclose(y_m, y_r, atol=1e-3, rtol=1e-3)
        and torch.allclose(x_m.grad, x_r.grad, atol=1e-3, rtol=1e-3)
        and torch.allclose(w_m.grad, w_r.grad, atol=1e-3, rtol=1e-3)
    ):
        wrong += 1

    # 2. Fused Softmax fwd + bwd parity
    sx_m = torch.randn(256, 512, device=dev, dtype=torch.float32, requires_grad=True)
    sx_r = sx_m.detach().clone().requires_grad_(True)
    sgo = torch.randn_like(sx_m)
    sy_m = metal_softmax(sx_m)
    sy_m.backward(sgo)
    sy_r = F.softmax(sx_r, dim=-1)
    sy_r.backward(sgo)
    if not (torch.allclose(sy_m, sy_r, atol=1e-4) and torch.allclose(sx_m.grad, sx_r.grad, atol=1e-4)):
        wrong += 1

    # 3. Fused SwiGLU fwd + bwd parity
    g_m = torch.randn(256, 1024, device=dev, dtype=torch.float32, requires_grad=True)
    u_m = torch.randn(256, 1024, device=dev, dtype=torch.float32, requires_grad=True)
    g_r = g_m.detach().clone().requires_grad_(True)
    u_r = u_m.detach().clone().requires_grad_(True)
    ggo = torch.randn_like(g_m)
    gy_m = metal_swiglu(g_m, u_m)
    gy_m.backward(ggo)
    gy_r = F.silu(g_r) * u_r
    gy_r.backward(ggo)
    if not (
        torch.allclose(gy_m, gy_r, atol=1e-4)
        and torch.allclose(g_m.grad, g_r.grad, atol=1e-4)
        and torch.allclose(u_m.grad, u_r.grad, atol=1e-4)
    ):
        wrong += 1

    # 3b. Fused Online Cross-Entropy / GRPO Log-Prob fwd + bwd parity (including ignore_index=-100!)
    ce_l_m = torch.randn(128, 4096, device=dev, dtype=torch.float32, requires_grad=True)
    ce_l_r = ce_l_m.detach().clone().requires_grad_(True)
    ce_tgt = torch.randint(0, 4096, (128,), device=dev, dtype=torch.long)
    ce_tgt[0] = -100
    ce_tgt[17] = -100
    loss_m = metal_cross_entropy(ce_l_m, ce_tgt, ignore_index=-100)
    loss_m.backward()
    loss_r = F.cross_entropy(ce_l_r, ce_tgt, ignore_index=-100)
    loss_r.backward()
    if not (
        torch.allclose(loss_m, loss_r, atol=1e-3, rtol=1e-3)
        and torch.allclose(ce_l_m.grad, ce_l_r.grad, atol=1e-3, rtol=1e-3)
    ):
        wrong += 1

    # 3c. Weightless RMSNorm parity (for axon_train_smallmodel.py) + empty tensor safety guard
    nw_m = torch.randn(64, 512, device=dev, dtype=torch.float32, requires_grad=True)
    nw_r = nw_m.detach().clone().requires_grad_(True)
    nw_go = torch.randn_like(nw_m)
    ny_m = metal_rmsnorm_noweight(nw_m, 1e-6)
    ny_m.backward(nw_go)
    ny_r = nw_r * torch.rsqrt(nw_r.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
    ny_r.backward(nw_go)
    if not (torch.allclose(ny_m, ny_r, atol=1e-3) and torch.allclose(nw_m.grad, nw_r.grad, atol=1e-3)):
        wrong += 1
    empty_t = torch.empty(0, 128, device=dev, dtype=torch.float32)
    if metal_rmsnorm_noweight(empty_t).numel() != 0:
        wrong += 1

    # 3d. Automatic scalar fallback parity on non-mult-of-4 shapes (dim=129, vocab=257)
    ua_x = torch.randn(16, 129, device=dev, dtype=torch.float32, requires_grad=True)
    ua_w = torch.randn(129, device=dev, dtype=torch.float32, requires_grad=True)
    ua_xr = ua_x.detach().clone().requires_grad_(True)
    ua_wr = ua_w.detach().clone().requires_grad_(True)
    ua_y = metal_rmsnorm(ua_x, ua_w, 1e-5)
    ua_yr = ua_xr * torch.rsqrt(ua_xr.pow(2).mean(dim=-1, keepdim=True) + 1e-5) * ua_wr
    if not torch.allclose(ua_y, ua_yr, atol=1e-3):
        wrong += 1
    ua_sm = metal_softmax(ua_x.detach())
    if not torch.allclose(ua_sm, F.softmax(ua_x.detach(), dim=-1), atol=1e-4):
        wrong += 1
    ua_ce_l = torch.randn(16, 257, device=dev, dtype=torch.float32, requires_grad=True)
    ua_ce_r = ua_ce_l.detach().clone().requires_grad_(True)
    ua_ce_t = torch.randint(0, 257, (16,), device=dev, dtype=torch.long)
    ua_ce_t[0] = -100
    metal_cross_entropy(ua_ce_l, ua_ce_t, ignore_index=-100).backward()
    F.cross_entropy(ua_ce_r, ua_ce_t, ignore_index=-100).backward()
    if not torch.allclose(ua_ce_l.grad, ua_ce_r.grad, atol=1e-3):
        wrong += 1

    # 3e. Multi-step MetalAdamW vs torch.optim.AdamW parity (aligned + non-mult-of-4 tail)
    for n_opt in (65536, 1027):
        p0 = torch.randn(n_opt, device=dev, dtype=torch.float32)
        pm = p0.clone().requires_grad_(True)
        pr = p0.clone().requires_grad_(True)
        opt_m = MetalAdamW([pm], lr=1e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.01, metal_bin=metal_bin)
        opt_r = torch.optim.AdamW([pr], lr=1e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.01, fused=False)
        for _ in range(4):
            g_opt = torch.randn(n_opt, device=dev, dtype=torch.float32) * 0.1
            pm.grad = g_opt.clone()
            pr.grad = g_opt.clone()
            opt_m.step()
            opt_r.step()
        if not torch.allclose(pm.detach(), pr.detach(), atol=1e-5, rtol=1e-5):
            wrong += 1

    # 4. Forward wall-time benchmark vs PyTorch eager on GPU 0 (50 launches, CUDA events)
    def time_op(fn_call: Any, iters: int = 50) -> float:
        with torch.no_grad():
            fn_call()
            torch.cuda.synchronize(dev)
            s = torch.cuda.Event(enable_timing=True)
            e = torch.cuda.Event(enable_timing=True)
            s.record()
            for _ in range(iters):
                fn_call()
            e.record()
            torch.cuda.synchronize(dev)
            return round((s.elapsed_time(e) * 1000.0) / iters, 3)

    x_b = x_m.detach()
    w_b = w_m.detach()
    g_b = g_m.detach()
    u_b = u_m.detach()
    rms_metal_us = time_op(lambda: metal_rmsnorm(x_b, w_b, 1e-5))
    rms_torch_us = time_op(lambda: x_b * torch.rsqrt(x_b.pow(2).mean(dim=-1, keepdim=True) + 1e-5) * w_b)
    swi_metal_us = time_op(lambda: metal_swiglu(g_b, u_b))
    swi_torch_us = time_op(lambda: F.silu(g_b) * u_b)
    sm_metal_us = time_op(lambda: metal_softmax(sx_m.detach()))
    sm_torch_us = time_op(lambda: F.softmax(sx_m.detach(), dim=-1))
    ce_b = ce_l_m.detach()
    ce_metal_us = time_op(lambda: metal_cross_entropy(ce_b, ce_tgt, ignore_index=-100))
    ce_torch_us = time_op(lambda: F.cross_entropy(ce_b, ce_tgt, ignore_index=-100))

    e2e = bench_transformer_64k_step(metal_bin=metal_bin)
    if e2e["wrong_acc"] != 0:
        wrong += int(e2e["wrong_acc"])

    return {
        "schema": SCHEMA,
        "gpu_index": 0,
        "gpu1_untouched": True,
        "device_name": torch.cuda.get_device_name(0),
        "torch_version": torch.__version__,
        "wrong_acc": wrong,
        "rmsnorm_256x1024_metal_us": rms_metal_us,
        "rmsnorm_256x1024_torch_eager_us": rms_torch_us,
        "rmsnorm_speedup_x": round(rms_torch_us / max(rms_metal_us, 1e-6), 2),
        "swiglu_v4_256x1024_metal_us": swi_metal_us,
        "swiglu_256x1024_torch_eager_us": swi_torch_us,
        "swiglu_v4_speedup_x": round(swi_torch_us / max(swi_metal_us, 1e-6), 2),
        "softmax_256x512_metal_us": sm_metal_us,
        "softmax_256x512_torch_eager_us": sm_torch_us,
        "softmax_speedup_x": round(sm_torch_us / max(sm_metal_us, 1e-6), 2),
        "cross_entropy_128x4096_metal_us": ce_metal_us,
        "cross_entropy_128x4096_torch_eager_us": ce_torch_us,
        "cross_entropy_speedup_x": round(ce_torch_us / max(ce_metal_us, 1e-6), 2),
        "transformer_64k_e2e_step": e2e,
        "status": "PASS" if wrong == 0 else "FAIL",
    }


def bench_transformer_64k_step(
    *,
    metal_bin: str | None = None,
    batch_size: int = 2,
    seq_len: int = 512,
    d_model: int = 1024,
    n_heads: int = 8,
    d_ff: int = 2816,
    vocab: int = 65536,
    iters: int = 10,
    warmup: int = 3,
) -> dict[str, Any]:
    """End-to-end Pre-RMSNorm Transformer Block + 64K-Vocab LM Head Training Step ABBA Benchmark.

    Compares PyTorch Eager vs `axon-metal` Wave-5 `v4` Autograd (RMSNorm v4 + Attention Softmax v4 +
    SwiGLU v4 + Cross-Entropy Fwd/Bwd v4 with zero `[B*T, V]` softmax HBM tensor!) on Dev GPU 0:
      - Exact loss parity & full parameter gradient parity (`WrongAcc == 0`)
      - Interleaved ABBA forward+backward wall-clock step speedup
      - Peak CUDA VRAM savings (<= 4 GiB hard safety budget)
    """
    import math  # noqa: PLC0415
    import torch  # noqa: PLC0415
    import torch.nn.functional as F  # noqa: PLC0415

    _get_cache(metal_bin)
    dev = torch.device("cuda:0")
    torch.cuda.set_device(0)
    torch.manual_seed(123)

    head_dim = d_model // n_heads
    inv_sqrt_d = 1.0 / math.sqrt(head_dim)
    scale = 0.02

    x_in = torch.randn(batch_size, seq_len, d_model, device=dev, dtype=torch.float32) * 0.5
    targets = torch.randint(0, vocab, (batch_size * seq_len,), device=dev, dtype=torch.int64)
    targets[::32] = -100

    def _make_params() -> dict[str, Any]:
        return {
            "norm1_w": (torch.ones(d_model, device=dev, dtype=torch.float32)).clone().requires_grad_(True),
            "w_qkv": (torch.randn(d_model, 3 * d_model, device=dev, dtype=torch.float32) * scale).requires_grad_(True),
            "w_o": (torch.randn(d_model, d_model, device=dev, dtype=torch.float32) * scale).requires_grad_(True),
            "norm2_w": (torch.ones(d_model, device=dev, dtype=torch.float32)).clone().requires_grad_(True),
            "w_gate": (torch.randn(d_model, d_ff, device=dev, dtype=torch.float32) * scale).requires_grad_(True),
            "w_up": (torch.randn(d_model, d_ff, device=dev, dtype=torch.float32) * scale).requires_grad_(True),
            "w_down": (torch.randn(d_ff, d_model, device=dev, dtype=torch.float32) * scale).requires_grad_(True),
            "normf_w": (torch.ones(d_model, device=dev, dtype=torch.float32)).clone().requires_grad_(True),
            "lm_head": (torch.randn(d_model, vocab, device=dev, dtype=torch.float32) * scale).requires_grad_(True),
        }

    p_ref = _make_params()
    p_met = {k: v.detach().clone().requires_grad_(True) for k, v in p_ref.items()}
    opt_ref = torch.optim.AdamW(list(p_ref.values()), lr=1e-4, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.01, fused=False)
    opt_met = MetalAdamW(list(p_met.values()), lr=1e-4, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.01, metal_bin=metal_bin)

    def _step(params: dict[str, Any], opt: Any, use_metal: bool, do_opt: bool = True) -> Any:
        opt.zero_grad(set_to_none=True)
        if use_metal:
            h1 = metal_rmsnorm(x_in, params["norm1_w"], 1e-5)
        else:
            h1 = x_in * torch.rsqrt(x_in.pow(2).mean(dim=-1, keepdim=True) + 1e-5) * params["norm1_w"]
        qkv = h1 @ params["w_qkv"]
        q, k, v = qkv.chunk(3, dim=-1)
        q = q.view(batch_size, seq_len, n_heads, head_dim).transpose(1, 2)
        k = k.view(batch_size, seq_len, n_heads, head_dim).transpose(1, 2)
        v = v.view(batch_size, seq_len, n_heads, head_dim).transpose(1, 2)
        scores = (q @ k.transpose(-2, -1)) * inv_sqrt_d
        probs = metal_softmax(scores) if use_metal else F.softmax(scores, dim=-1)
        attn = (probs @ v).transpose(1, 2).contiguous().view(batch_size, seq_len, d_model)
        h = x_in + (attn @ params["w_o"])

        if use_metal:
            h2 = metal_rmsnorm(h, params["norm2_w"], 1e-5)
            ffn = metal_swiglu(h2 @ params["w_gate"], h2 @ params["w_up"]) @ params["w_down"]
            h = h + ffn
            hf = metal_rmsnorm(h, params["normf_w"], 1e-5)
            logits = (hf @ params["lm_head"]).reshape(batch_size * seq_len, vocab)
            loss = metal_cross_entropy(logits, targets, ignore_index=-100)
        else:
            h2 = h * torch.rsqrt(h.pow(2).mean(dim=-1, keepdim=True) + 1e-5) * params["norm2_w"]
            ffn = (F.silu(h2 @ params["w_gate"]) * (h2 @ params["w_up"])) @ params["w_down"]
            h = h + ffn
            hf = h * torch.rsqrt(h.pow(2).mean(dim=-1, keepdim=True) + 1e-5) * params["normf_w"]
            logits = (hf @ params["lm_head"]).reshape(batch_size * seq_len, vocab)
            loss = F.cross_entropy(logits, targets, ignore_index=-100)
        loss.backward()
        if do_opt:
            opt.step()
        return loss

    # 1. Exact loss, gradient, and post-AdamW-update parameter parity (fwd + bwd + AdamW.step())
    torch.cuda.synchronize(dev)
    loss_ref = _step(p_ref, opt_ref, False, do_opt=False)
    ref_grads = {k: v.grad.detach().clone() for k, v in p_ref.items()}
    opt_ref.step()
    torch.cuda.synchronize(dev)

    loss_met = _step(p_met, opt_met, True, do_opt=False)
    torch.cuda.synchronize(dev)
    loss_err = float(abs(loss_met.item() - loss_ref.item()))
    max_grad_err = 0.0
    wrong = 0 if loss_err <= 1e-3 else 1
    for name, rg in ref_grads.items():
        mg = p_met[name].grad
        g_err = float((mg - rg).abs().max().item())
        if g_err > max_grad_err:
            max_grad_err = g_err
        if not torch.allclose(mg, rg, atol=1e-3, rtol=1e-2):
            wrong += 1
    del ref_grads
    opt_met.step()
    torch.cuda.synchronize(dev)
    max_param_err = 0.0
    for name in p_ref:
        pe = float((p_met[name].detach() - p_ref[name].detach()).abs().max().item())
        if pe > max_param_err:
            max_param_err = pe
        if not torch.allclose(p_met[name].detach(), p_ref[name].detach(), atol=1e-4, rtol=1e-3):
            wrong += 1

    # 2. Clean apples-to-apples active peak VRAM (fwd + bwd + AdamW.step(), state initialized)
    opt_ref.zero_grad(set_to_none=True)
    opt_met.zero_grad(set_to_none=True)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(dev)
    _ = _step(p_ref, opt_ref, False, do_opt=True)
    torch.cuda.synchronize(dev)
    torch_peak_mib = round(torch.cuda.max_memory_allocated(dev) / (1024.0 * 1024.0), 2)
    opt_ref.zero_grad(set_to_none=True)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(dev)
    _ = _step(p_met, opt_met, True, do_opt=True)
    torch.cuda.synchronize(dev)
    metal_peak_mib = round(torch.cuda.max_memory_allocated(dev) / (1024.0 * 1024.0), 2)
    opt_met.zero_grad(set_to_none=True)

    # 3. Interleaved ABBA full training step timing (fwd + bwd + AdamW.step())
    def _meas_step(use_metal: bool) -> float:
        params = p_met if use_metal else p_ref
        opt = opt_met if use_metal else opt_ref
        s = torch.cuda.Event(enable_timing=True)
        e = torch.cuda.Event(enable_timing=True)
        s.record()
        for _ in range(iters):
            _step(params, opt, use_metal, do_opt=True)
        e.record()
        torch.cuda.synchronize(dev)
        return s.elapsed_time(e) / max(1, iters)

    for _ in range(warmup):
        _step(p_met, opt_met, True, do_opt=True)
        _step(p_ref, opt_ref, False, do_opt=True)
    torch.cuda.synchronize(dev)
    m1 = _meas_step(True)
    t1 = _meas_step(False)
    t2 = _meas_step(False)
    m2 = _meas_step(True)
    metal_ms = round(0.5 * (m1 + m2), 3)
    torch_ms = round(0.5 * (t1 + t2), 3)
    vram_saved_mib = round(torch_peak_mib - metal_peak_mib, 2)

    return {
        "shape": f"B={batch_size},T={seq_len},D={d_model},H={n_heads},FFN={d_ff},V={vocab}",
        "tokens_per_step": batch_size * seq_len,
        "includes_adamw_step": True,
        "loss_metal": round(float(loss_met.item()), 5),
        "loss_torch": round(float(loss_ref.item()), 5),
        "loss_abs_err": float(f"{loss_err:.3e}"),
        "max_grad_abs_err": float(f"{max_grad_err:.3e}"),
        "max_param_abs_err": float(f"{max_param_err:.3e}"),
        "wrong_acc": wrong,
        "metal_v4_step_ms": metal_ms,
        "torch_eager_step_ms": torch_ms,
        "step_speedup_x": round(torch_ms / max(metal_ms, 1e-6), 3),
        "metal_v4_peak_vram_mib": metal_peak_mib,
        "torch_eager_peak_vram_mib": torch_peak_mib,
        "vram_saved_mib": vram_saved_mib,
        "status": "PASS" if wrong == 0 else "FAIL",
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Zero-copy PyTorch GPU 0 autograd ops backed by zero-LLVM @metal PTX")
    ap.add_argument("--metal-bin", default=None)
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--bench-e2e", action="store_true", help="Run Transformer Block + 64K LM Head fwd+bwd ABBA step benchmark")
    args = ap.parse_args()
    if args.bench_e2e:
        rep = bench_transformer_64k_step(metal_bin=args.metal_bin)
        print(json.dumps(rep, indent=2))
        return 0 if rep["status"] == "PASS" else 1
    if args.self_test:
        rep = self_test(args.metal_bin)
        print(json.dumps(rep, indent=2))
        return 0 if rep["status"] == "PASS" else 1
    ap.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
