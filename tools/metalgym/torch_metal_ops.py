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

    def launch_2d(
        self,
        fn: ctypes.c_void_p,
        grid_x: int,
        grid_y: int,
        block_x: int,
        stream_ptr: int,
        param_ptrs: list[ctypes.c_void_p],
    ) -> None:
        arr = (ctypes.c_void_p * len(param_ptrs))(*param_ptrs)
        rc = self._cu_launch(
            fn,
            ctypes.c_uint(grid_x), ctypes.c_uint(grid_y), self._c_one,
            ctypes.c_uint(block_x), self._c_one, self._c_one,
            self._c_zero,
            ctypes.c_void_p(stream_ptr),
            arr,
            self._c_null,
        )
        if rc != 0:
            raise RuntimeError(f"cuLaunchKernel(2d) failed rc={rc}")


_PTX_CACHE: _MetalPtxCache | None = None


def _get_cache(metal_bin: str | None = None) -> _MetalPtxCache:
    global _PTX_CACHE
    if _PTX_CACHE is None:
        _PTX_CACHE = _MetalPtxCache(metal_bin)
    return _PTX_CACHE


def _build_autograd_ops() -> tuple[Any, Any, Any, Any, Any, Any, Any]:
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

    class _MetalRoPEFn(torch.autograd.Function):
        """Wave-4B: Single-launch 128-bit v4 fused Rotary Position Embedding (fwd +sin, bwd -sin)."""

        @staticmethod
        def _launch(x_in: Any, cos_in: Any, sin_in: Any, sign: float) -> Any:
            _assert_gpu0_tensor(x_in, "x")
            _assert_gpu0_tensor(cos_in, "cos")
            _assert_gpu0_tensor(sin_in, "sin")
            if x_in.ndim < 2:
                raise ValueError(f"metal_rope expects x with ndim >= 2 (..., T, D), got {tuple(x_in.shape)}")
            x_c = x_in if (x_in.dtype == torch.float32 and x_in.is_contiguous()) else x_in.contiguous().float()
            cos_c = cos_in if (cos_in.dtype == torch.float32 and cos_in.is_contiguous()) else cos_in.contiguous().float()
            sin_c = sin_in if (sin_in.dtype == torch.float32 and sin_in.is_contiguous()) else sin_in.contiguous().float()
            seq_len = int(x_c.shape[-2])
            head_dim = int(x_c.shape[-1])
            if (head_dim & 1) != 0:
                raise ValueError(f"metal_rope requires even head_dim, got {head_dim}")
            half_dim = head_dim // 2
            cos_stride = int(cos_c.shape[-1])
            if cos_stride < half_dim or sin_c.shape[-1] != cos_stride:
                raise ValueError(f"metal_rope cos/sin last dim ({cos_stride}, {sin_c.shape[-1]}) incompatible with half_dim={half_dim}")
            total_rows = x_c.numel() // head_dim
            if total_rows == 0 or head_dim == 0:
                return torch.empty_like(x_in)
            out = torch.empty_like(x_c)
            cache = _get_cache()
            fn = cache.get_fn("rope_v4")
            x_p, c_p, s_p, o_p = x_c.data_ptr(), cos_c.data_ptr(), sin_c.data_ptr(), out.data_ptr()
            v4_ok = ((half_dim & 3) == 0) and ((cos_stride & 3) == 0) and (((x_p | c_p | s_p | o_p) & 15) == 0)
            block_x = 256
            if v4_ok:
                tot_vecs = total_rows * (half_dim // 4)
                grid_x = (tot_vecs + block_x - 1) // block_x
            else:
                grid_x = min(65535, max(1, (total_rows * half_dim + block_x - 1) // block_x))
            stream = int(torch.cuda.current_stream(x_c.device).cuda_stream)
            c_x = ctypes.c_uint64(x_p)
            c_cos = ctypes.c_uint64(c_p)
            c_sin = ctypes.c_uint64(s_p)
            c_o = ctypes.c_uint64(o_p)
            c_rows = ctypes.c_uint32(total_rows)
            c_seq = ctypes.c_uint32(seq_len)
            c_dim = ctypes.c_uint32(head_dim)
            c_cstr = ctypes.c_uint32(cos_stride)
            c_sign = ctypes.c_float(float(sign))
            cache.launch_1d(
                fn,
                grid_x,
                block_x,
                stream,
                [
                    ctypes.cast(ctypes.byref(c_x), ctypes.c_void_p),
                    ctypes.cast(ctypes.byref(c_cos), ctypes.c_void_p),
                    ctypes.cast(ctypes.byref(c_sin), ctypes.c_void_p),
                    ctypes.cast(ctypes.byref(c_o), ctypes.c_void_p),
                    ctypes.cast(ctypes.byref(c_rows), ctypes.c_void_p),
                    ctypes.cast(ctypes.byref(c_seq), ctypes.c_void_p),
                    ctypes.cast(ctypes.byref(c_dim), ctypes.c_void_p),
                    ctypes.cast(ctypes.byref(c_cstr), ctypes.c_void_p),
                    ctypes.cast(ctypes.byref(c_sign), ctypes.c_void_p),
                ],
            )
            return out if x_in.dtype == torch.float32 else out.to(dtype=x_in.dtype)

        @staticmethod
        def forward(ctx: Any, x: Any, cos: Any, sin: Any) -> Any:
            cos_c = cos if (cos.dtype == torch.float32 and cos.is_contiguous()) else cos.contiguous().float()
            sin_c = sin if (sin.dtype == torch.float32 and sin.is_contiguous()) else sin.contiguous().float()
            ctx.save_for_backward(cos_c, sin_c)
            return _MetalRoPEFn._launch(x, cos_c, sin_c, 1.0)

        @staticmethod
        def backward(ctx: Any, grad_out: Any) -> tuple[Any, None, None]:
            cos_c, sin_c = ctx.saved_tensors
            return _MetalRoPEFn._launch(grad_out, cos_c, sin_c, -1.0), None, None

    class _MetalSparseGkdReverseKLFn(torch.autograd.Function):
        """Wave-4B: Single-launch 0-HBM-softmax Sparse-Top-K Reverse-KL + JSD over Qwen4 V=248,320."""

        @staticmethod
        def forward(
            ctx: Any,
            logits: Any,
            topk_indices: Any,
            topk_logprobs: Any,
            rkl_weight: float,
            jsd_weight: float,
            reduction: str,
        ) -> Any:
            _assert_gpu0_tensor(logits, "logits")
            _assert_gpu0_tensor(topk_indices, "topk_indices")
            _assert_gpu0_tensor(topk_logprobs, "topk_logprobs")
            if logits.ndim != 2 or topk_indices.ndim != 2 or topk_logprobs.ndim != 2:
                raise ValueError("metal_sparse_gkd_reverse_kl expects 2D [B, V], [B, K], [B, K]")
            rows, vocab = int(logits.shape[0]), int(logits.shape[1])
            top_k = int(topk_indices.shape[1])
            if topk_indices.shape[0] != rows or tuple(topk_logprobs.shape) != (rows, top_k):
                raise ValueError("mismatched batch/top_k shapes for metal_sparse_gkd_reverse_kl")
            l_c = logits if (logits.dtype == torch.float32 and logits.is_contiguous()) else logits.contiguous().float()
            ti_c = topk_indices if (topk_indices.dtype == torch.int32 and topk_indices.is_contiguous()) else topk_indices.contiguous().to(torch.int32)
            tl_c = topk_logprobs if (topk_logprobs.dtype == torch.float32 and topk_logprobs.is_contiguous()) else topk_logprobs.contiguous().float()
            loss_rows = torch.empty(rows, device=l_c.device, dtype=torch.float32)
            need_grad = bool(logits.requires_grad)
            if need_grad:
                grad_logits = torch.empty_like(l_c)
                grad_ptr = grad_logits.data_ptr()
                grad_scale = (1.0 / max(rows, 1)) if reduction == "mean" else 1.0
            else:
                grad_logits = None
                grad_ptr = 0
                grad_scale = 0.0
            cache = _get_cache()
            fn = cache.get_fn("gkd_rkl_v4")
            block_x = 1024 if (vocab >= 65536 and rows <= 128) else 256
            stream = int(torch.cuda.current_stream(l_c.device).cuda_stream)
            c_l = ctypes.c_uint64(l_c.data_ptr())
            c_ti = ctypes.c_uint64(ti_c.data_ptr())
            c_tl = ctypes.c_uint64(tl_c.data_ptr())
            c_lo = ctypes.c_uint64(loss_rows.data_ptr())
            c_go = ctypes.c_uint64(grad_ptr)
            c_rows = ctypes.c_uint32(rows)
            c_v = ctypes.c_uint32(vocab)
            c_k = ctypes.c_uint32(top_k)
            c_rw = ctypes.c_float(float(rkl_weight))
            c_jw = ctypes.c_float(float(jsd_weight))
            c_gs = ctypes.c_float(float(grad_scale))
            cache.launch_1d(
                fn,
                rows,
                block_x,
                stream,
                [
                    ctypes.cast(ctypes.byref(c_l), ctypes.c_void_p),
                    ctypes.cast(ctypes.byref(c_ti), ctypes.c_void_p),
                    ctypes.cast(ctypes.byref(c_tl), ctypes.c_void_p),
                    ctypes.cast(ctypes.byref(c_lo), ctypes.c_void_p),
                    ctypes.cast(ctypes.byref(c_go), ctypes.c_void_p),
                    ctypes.cast(ctypes.byref(c_rows), ctypes.c_void_p),
                    ctypes.cast(ctypes.byref(c_v), ctypes.c_void_p),
                    ctypes.cast(ctypes.byref(c_k), ctypes.c_void_p),
                    ctypes.cast(ctypes.byref(c_rw), ctypes.c_void_p),
                    ctypes.cast(ctypes.byref(c_jw), ctypes.c_void_p),
                    ctypes.cast(ctypes.byref(c_gs), ctypes.c_void_p),
                ],
            )
            ctx.reduction = reduction
            ctx.orig_dtype = logits.dtype
            ctx.save_for_backward(grad_logits if grad_logits is not None else torch.empty(0, device=l_c.device))
            if reduction == "none":
                out_loss = loss_rows
            elif reduction == "sum":
                out_loss = loss_rows.sum()
            else:
                out_loss = loss_rows.mean()
            return out_loss if logits.dtype == torch.float32 else out_loss.to(dtype=logits.dtype)

        @staticmethod
        def backward(ctx: Any, grad_out: Any) -> tuple[Any, None, None, None, None, None]:
            (grad_logits,) = ctx.saved_tensors
            if ctx.reduction == "none":
                g = grad_logits.mul_(grad_out.to(dtype=torch.float32).unsqueeze(-1))
            else:
                g = grad_logits.mul_(grad_out.to(dtype=torch.float32))
            if ctx.orig_dtype != torch.float32:
                g = g.to(dtype=ctx.orig_dtype)
            return g, None, None, None, None, None

    return (
        _MetalRMSNormFn,
        _MetalRMSNormNoWeightFn,
        _MetalSoftmaxFn,
        _MetalSwiGLUFn,
        _MetalCrossEntropyFn,
        _MetalRoPEFn,
        _MetalSparseGkdReverseKLFn,
    )


_OPS_CACHE: tuple[Any, Any, Any, Any, Any, Any, Any] | None = None


def _ops() -> tuple[Any, Any, Any, Any, Any, Any, Any]:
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


def metal_rope(x: Any, cos: Any, sin: Any) -> Any:
    """Fused 128-bit v4 Rotary Position Embedding (fwd +sin, bwd -sin)."""
    return _ops()[5].apply(x, cos, sin)


def metal_sparse_gkd_reverse_kl(
    logits: Any,
    topk_indices: Any,
    topk_logprobs: Any,
    *,
    rkl_weight: float = 0.5,
    jsd_weight: float = 0.5,
    reduction: str = "mean",
) -> Any:
    """Single-launch 0-HBM-softmax Sparse-Top-K Reverse-KL + JSD over arbitrary vocab (Qwen4 248,320)."""
    return _ops()[6].apply(logits, topk_indices, topk_logprobs, float(rkl_weight), float(jsd_weight), str(reduction))


class MetalRoPE:
    """Drop-in callable wrapper for `fused_rope_v4_sm120` (fwd +sin / bwd -sin)."""

    def __call__(self, x: Any, cos: Any, sin: Any) -> Any:
        return metal_rope(x, cos, sin)


class MetalSparseGkdReverseKL:
    """Drop-in callable wrapper for `fused_gkd_rkl_fwd_bwd_v4_sm120` (0-HBM-softmax Qwen4 GKD RKL+JSD)."""

    def __init__(self, *, rkl_weight: float = 0.5, jsd_weight: float = 0.5, reduction: str = "mean") -> None:
        self.rkl_weight = float(rkl_weight)
        self.jsd_weight = float(jsd_weight)
        self.reduction = str(reduction)

    def __call__(self, logits: Any, topk_indices: Any, topk_logprobs: Any) -> Any:
        return metal_sparse_gkd_reverse_kl(
            logits,
            topk_indices,
            topk_logprobs,
            rkl_weight=self.rkl_weight,
            jsd_weight=self.jsd_weight,
            reduction=self.reduction,
        )


def metal_moe_router_topk8(logits: Any, *, renorm: bool = True, metal_bin: str | None = None) -> tuple[Any, Any]:
    """Wave-7B: Single-launch fused MoE Router Softmax + Top-8 + Renorm (supports E=256 & E=288, E<=320)."""
    import torch  # noqa: PLC0415

    _assert_gpu0_tensor(logits, "logits")
    if logits.ndim < 2:
        raise ValueError(f"metal_moe_router_topk8 expects [..., E], got {tuple(logits.shape)}")
    num_experts = int(logits.shape[-1])
    if num_experts < 8 or num_experts > 320:
        raise ValueError(f"metal_moe_router_topk8 supports 8 <= E <= 320, got {num_experts}")
    lead_shape = logits.shape[:-1]
    l_c = logits if (logits.dtype == torch.float32 and logits.is_contiguous()) else logits.contiguous().float()
    rows = l_c.numel() // num_experts
    top_idx = torch.empty(*lead_shape, 8, device=l_c.device, dtype=torch.int32)
    top_w = torch.empty(*lead_shape, 8, device=l_c.device, dtype=torch.float32)
    if rows == 0:
        return top_idx, top_w
    cache = _get_cache(metal_bin)
    fn = cache.get_fn("moe_router_topk8")
    stream = int(torch.cuda.current_stream(l_c.device).cuda_stream)
    c_l = ctypes.c_uint64(l_c.data_ptr())
    c_i = ctypes.c_uint64(top_idx.data_ptr())
    c_w = ctypes.c_uint64(top_w.data_ptr())
    c_r = ctypes.c_uint32(rows)
    c_e = ctypes.c_uint32(num_experts)
    c_ren = ctypes.c_uint32(1 if renorm else 0)
    cache.launch_1d(
        fn,
        (rows + 3) // 4,
        128,
        stream,
        [
            ctypes.cast(ctypes.byref(c_l), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(c_i), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(c_w), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(c_r), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(c_e), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(c_ren), ctypes.c_void_p),
        ],
    )
    return top_idx, (top_w if logits.dtype == torch.float32 else top_w.to(dtype=logits.dtype))


def metal_gdn_recurrence(
    S: Any,
    q: Any,
    k: Any,
    v: Any,
    g: Any,
    beta: Any,
    *,
    metal_bin: str | None = None,
) -> Any:
    """Wave-7B: Single-launch 1-pass Qwen4 Gated DeltaNet (GDN) single-token recurrence step (updates S in-place)."""
    import torch  # noqa: PLC0415

    for name, t in (("S", S), ("q", q), ("k", k), ("v", v), ("g", g), ("beta", beta)):
        _assert_gpu0_tensor(t, name)
    if S.ndim < 3 or S.shape[-1] != S.shape[-2]:
        raise ValueError(f"metal_gdn_recurrence expects S [..., D, D], got {tuple(S.shape)}")
    dim = int(S.shape[-1])
    if dim > 256:
        raise ValueError(f"metal_gdn_recurrence supports D <= 256, got {dim}")
    num_bh = S.numel() // (dim * dim)
    s_c = S if (S.dtype == torch.float32 and S.is_contiguous()) else S.contiguous().float()
    q_c = q if (q.dtype == torch.float32 and q.is_contiguous()) else q.contiguous().float()
    k_c = k if (k.dtype == torch.float32 and k.is_contiguous()) else k.contiguous().float()
    v_c = v if (v.dtype == torch.float32 and v.is_contiguous()) else v.contiguous().float()
    g_c = g if (g.dtype == torch.float32 and g.is_contiguous()) else g.contiguous().float()
    b_c = beta if (beta.dtype == torch.float32 and beta.is_contiguous()) else beta.contiguous().float()
    out = torch.empty_like(v_c)
    if num_bh == 0 or dim == 0:
        return out
    cache = _get_cache(metal_bin)
    fn = cache.get_fn("gdn_recurrence")
    stream = int(torch.cuda.current_stream(s_c.device).cuda_stream)
    c_s = ctypes.c_uint64(s_c.data_ptr())
    c_q = ctypes.c_uint64(q_c.data_ptr())
    c_k = ctypes.c_uint64(k_c.data_ptr())
    c_v = ctypes.c_uint64(v_c.data_ptr())
    c_g = ctypes.c_uint64(g_c.data_ptr())
    c_b = ctypes.c_uint64(b_c.data_ptr())
    c_o = ctypes.c_uint64(out.data_ptr())
    c_nbh = ctypes.c_uint32(num_bh)
    c_d = ctypes.c_uint32(dim)
    cache.launch_2d(
        fn,
        (dim + 31) // 32,
        num_bh,
        128,
        stream,
        [
            ctypes.cast(ctypes.byref(c_s), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(c_q), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(c_k), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(c_v), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(c_g), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(c_b), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(c_o), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(c_nbh), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(c_d), ctypes.c_void_p),
        ],
    )
    if s_c is not S:
        S.copy_(s_c)
    return out if v.dtype == torch.float32 else out.to(dtype=v.dtype)


def metal_nvfp4_gemv(
    w_q: Any,
    w_s: Any,
    x: Any,
    *,
    tensor_scale: float = 1.0,
    metal_bin: str | None = None,
) -> Any:
    """Wave-7B: Single-launch 128-bit v4 CerePack NVFP4-g16 (E2M1 + E4M3 block-16) dequant GEMV (`y = W @ x`)."""
    import torch  # noqa: PLC0415

    _assert_gpu0_tensor(w_q, "w_q")
    _assert_gpu0_tensor(w_s, "w_s")
    _assert_gpu0_tensor(x, "x")
    if w_q.ndim != 2 or w_s.ndim != 2 or x.ndim != 1:
        raise ValueError(f"metal_nvfp4_gemv expects w_q [M,K/2], w_s [M,K/16], x [K]")
    m, k_half = int(w_q.shape[0]), int(w_q.shape[1])
    k = k_half * 2
    if (k % 16) != 0 or tuple(w_s.shape) != (m, k // 16) or int(x.shape[0]) != k:
        raise ValueError(f"incompatible NVFP4-g16 shapes: w_q={tuple(w_q.shape)}, w_s={tuple(w_s.shape)}, x={tuple(x.shape)}")
    wq_c = w_q if (w_q.dtype == torch.uint8 and w_q.is_contiguous()) else w_q.contiguous().view(torch.uint8)
    ws_u8 = w_s.view(torch.uint8) if w_s.dtype == torch.float8_e4m3fn else w_s
    ws_c = ws_u8 if (ws_u8.dtype == torch.uint8 and ws_u8.is_contiguous()) else ws_u8.contiguous().to(torch.uint8)
    x_c = x if (x.dtype == torch.float32 and x.is_contiguous()) else x.contiguous().float()
    y = torch.empty(m, device=x_c.device, dtype=torch.float32)
    if m == 0 or k == 0:
        return y
    cache = _get_cache(metal_bin)
    fn = cache.get_fn("nvfp4_gemv")
    stream = int(torch.cuda.current_stream(x_c.device).cuda_stream)
    c_wq = ctypes.c_uint64(wq_c.data_ptr())
    c_ws = ctypes.c_uint64(ws_c.data_ptr())
    c_x = ctypes.c_uint64(x_c.data_ptr())
    c_y = ctypes.c_uint64(y.data_ptr())
    c_m = ctypes.c_uint32(m)
    c_k = ctypes.c_uint32(k)
    c_ts = ctypes.c_float(float(tensor_scale))
    cache.launch_1d(
        fn,
        (m + 3) // 4,
        128,
        stream,
        [
            ctypes.cast(ctypes.byref(c_wq), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(c_ws), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(c_x), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(c_y), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(c_m), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(c_k), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(c_ts), ctypes.c_void_p),
        ],
    )
    return y if x.dtype == torch.float32 else y.to(dtype=x.dtype)


class MetalMoERouterTopK8:
    """Drop-in callable wrapper for `fused_moe_router_topk8_sm120` (E=256 & E=288)."""

    def __init__(self, *, renorm: bool = True, metal_bin: str | None = None) -> None:
        self.renorm = bool(renorm)
        self.metal_bin = metal_bin

    def __call__(self, logits: Any) -> tuple[Any, Any]:
        return metal_moe_router_topk8(logits, renorm=self.renorm, metal_bin=self.metal_bin)


class MetalGDNRecurrence:
    """Drop-in callable wrapper for `fused_gdn_recurrence_sm120` (Qwen4 Gated DeltaNet step)."""

    def __init__(self, *, metal_bin: str | None = None) -> None:
        self.metal_bin = metal_bin

    def __call__(self, S: Any, q: Any, k: Any, v: Any, g: Any, beta: Any) -> Any:
        return metal_gdn_recurrence(S, q, k, v, g, beta, metal_bin=self.metal_bin)


class MetalNVFP4Gemv:
    """Drop-in callable wrapper for `fused_nvfp4_gemv_sm120` (CerePack NVFP4-g16 dequant GEMV)."""

    def __init__(self, *, metal_bin: str | None = None) -> None:
        self.metal_bin = metal_bin

    def __call__(self, w_q: Any, w_s: Any, x: Any, *, tensor_scale: float = 1.0) -> Any:
        return metal_nvfp4_gemv(w_q, w_s, x, tensor_scale=tensor_scale, metal_bin=self.metal_bin)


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


class MetalBF16AdamW:
    """Wave-4B Zero-LLVM Blackwell sm_120 Mixed-Precision BF16 Param/Grad + FP32 Master Weights AdamW (GPU 0 ONLY).

    For BF16 parameters, maintains FP32 `(master_param, exp_avg, exp_avg_sq)` and updates all 4 buffers
    (FP32 master, FP32 moments, and round-to-nearest-even BF16 param) in ONE `fused_bf16_adamw_v4_sm120`
    kernel launch. FP32 parameters seamlessly dispatch to `fused_adamw_v4_sm120`.
    """

    def __init__(
        self,
        params: Any,
        lr: float = 1e-3,
        betas: tuple[float, float] = (0.9, 0.95),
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
        fn_bf16 = cache.get_fn("bf16_adamw_v4")
        fn_fp32 = cache.get_fn("adamw_v4")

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
                if p.dtype == torch.bfloat16:
                    if st is None:
                        st = {
                            "master_param": p.detach().float().contiguous().clone(),
                            "exp_avg": torch.zeros(p.shape, device=p.device, dtype=torch.float32),
                            "exp_avg_sq": torch.zeros(p.shape, device=p.device, dtype=torch.float32),
                        }
                        self.state[pid] = st
                    mp_buf = st["master_param"]
                    m_buf = st["exp_avg"]
                    v_buf = st["exp_avg_sq"]
                    p_c = p if p.is_contiguous() else p.contiguous()
                    g_c = g if (g.dtype == torch.bfloat16 and g.is_contiguous()) else g.contiguous().to(torch.bfloat16)
                    bp_ptr, bg_ptr = p_c.data_ptr(), g_c.data_ptr()
                    mp_ptr, m_ptr, v_ptr = mp_buf.data_ptr(), m_buf.data_ptr(), v_buf.data_ptr()
                    aligned = (((mp_ptr | m_ptr | v_ptr) & 15) == 0) and (((bp_ptr | bg_ptr) & 7) == 0)
                    grid_x = max(1, ((n // 4) + block_x - 1) // block_x) if aligned else (n + block_x - 1) // block_x
                    stream = int(torch.cuda.current_stream(p_c.device).cuda_stream)
                    c_bp = ctypes.c_uint64(bp_ptr)
                    c_bg = ctypes.c_uint64(bg_ptr)
                    c_mp = ctypes.c_uint64(mp_ptr)
                    c_m = ctypes.c_uint64(m_ptr)
                    c_v = ctypes.c_uint64(v_ptr)
                    c_n = ctypes.c_uint32(n)
                    cache.launch_1d(
                        fn_bf16,
                        grid_x,
                        block_x,
                        stream,
                        [
                            ctypes.cast(ctypes.byref(c_bp), ctypes.c_void_p),
                            ctypes.cast(ctypes.byref(c_bg), ctypes.c_void_p),
                            ctypes.cast(ctypes.byref(c_mp), ctypes.c_void_p),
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
                else:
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
                    c_n64 = ctypes.c_uint64(n)
                    cache.launch_1d(
                        fn_fp32,
                        grid_x,
                        block_x,
                        stream,
                        [
                            ctypes.cast(ctypes.byref(c_p), ctypes.c_void_p),
                            ctypes.cast(ctypes.byref(c_g), ctypes.c_void_p),
                            ctypes.cast(ctypes.byref(c_m), ctypes.c_void_p),
                            ctypes.cast(ctypes.byref(c_v), ctypes.c_void_p),
                            ctypes.cast(ctypes.byref(c_n64), ctypes.c_void_p),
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

    # 6. Wave-4B: MetalRoPE fwd+bwd parity + ABBA ([4, 32, 512, 128] & D=130 scalar fallback)
    rope_op = MetalRoPE()
    def _torch_rope_ref(x_: Any, cos_: Any, sin_: Any) -> Any:
        hd = x_.shape[-1] // 2
        x1, x2 = x_[..., :hd], x_[..., hd:]
        c = cos_[None, None, :, :hd]
        s = sin_[None, None, :, :hd]
        return torch.cat([x1 * c - x2 * s, x2 * c + x1 * s], dim=-1)

    rx_m = torch.randn(4, 32, 512, 128, device=dev, dtype=torch.float32, requires_grad=True)
    rx_r = rx_m.detach().clone().requires_grad_(True)
    r_ang = torch.randn(512, 64, device=dev, dtype=torch.float32)
    r_cos, r_sin = torch.cos(r_ang).contiguous(), torch.sin(r_ang).contiguous()
    r_go = torch.randn_like(rx_m)
    ry_m = rope_op(rx_m, r_cos, r_sin)
    ry_m.backward(r_go)
    ry_r = _torch_rope_ref(rx_r, r_cos, r_sin)
    ry_r.backward(r_go)
    rope_fwd_err = float((ry_m.detach() - ry_r.detach()).abs().max().item())
    rope_bwd_err = float((rx_m.grad - rx_r.grad).abs().max().item())
    if rope_fwd_err > 1e-5 or rope_bwd_err > 1e-5:
        wrong += 1
    # Scalar fallback check (D=130 -> half=65)
    rxs = torch.randn(2, 4, 32, 130, device=dev, dtype=torch.float32)
    rcs = torch.cos(torch.randn(32, 65, device=dev))
    rss = torch.sin(torch.randn(32, 65, device=dev))
    if float((rope_op(rxs, rcs, rss) - _torch_rope_ref(rxs, rcs, rss)).abs().max().item()) > 1e-5:
        wrong += 1
    rx_b = rx_m.detach()
    rope_m_us = time_op(lambda: rope_op(rx_b, r_cos, r_sin), iters=40)
    rope_t_us = time_op(lambda: _torch_rope_ref(rx_b, r_cos, r_sin), iters=40)
    del rx_m, rx_r, ry_m, ry_r, r_go, rx_b, rxs, rcs, rss

    # 7. Wave-4B: MetalBF16AdamW 5-step parity (N=4,194,304 + tail N=1027) & ABBA
    import math as _math  # noqa: PLC0415
    bf16_adamw_report: dict[str, Any] = {}
    for n_bf in (1027, 4_194_304):
        p_init_f32 = torch.randn(n_bf, device=dev, dtype=torch.float32)
        p_met_bf = p_init_f32.to(torch.bfloat16).clone().requires_grad_(True)
        opt_bf = MetalBF16AdamW([p_met_bf], lr=3e-4, betas=(0.9, 0.95), eps=1e-8, weight_decay=0.01, metal_bin=metal_bin)
        # Initialize state from exact p_init_f32 so master weights match reference bit-for-bit
        p_ref_bf = p_met_bf.detach().clone()
        master_ref = p_ref_bf.float().clone()
        m_ref = torch.zeros(n_bf, device=dev, dtype=torch.float32)
        v_ref = torch.zeros(n_bf, device=dev, dtype=torch.float32)
        for st_i in range(1, 6):
            g_bf = torch.randn(n_bf, device=dev, dtype=torch.bfloat16)
            p_met_bf.grad = g_bf
            opt_bf.step()
            bc1_i = 1.0 / (1.0 - (0.9 ** st_i))
            bc2_si = 1.0 / _math.sqrt(1.0 - (0.95 ** st_i))
            gf = g_bf.float()
            m_ref.mul_(0.9).add_(gf, alpha=0.1)
            v_ref.mul_(0.95).addcmul_(gf, gf, value=0.05)
            den = v_ref.sqrt().mul_(bc2_si).add_(1e-8)
            master_ref.mul_(1.0 - 3e-4 * 0.01).addcdiv_(m_ref, den, value=-3e-4 * bc1_i)
            p_ref_bf.copy_(master_ref.to(torch.bfloat16))
        torch.cuda.synchronize(dev)
        bp_err = float((p_met_bf.detach().float() - p_ref_bf.float()).abs().max().item())
        mp_err = float((opt_bf.state[id(p_met_bf)]["master_param"] - master_ref).abs().max().item())
        if bp_err > 1e-4 or mp_err > 1e-5:
            wrong += 1
        if n_bf == 4_194_304:
            g_bench = torch.randn(n_bf, device=dev, dtype=torch.bfloat16)
            p_met_bf.grad = g_bench
            def _torch_bf16_step() -> None:
                gf = g_bench.float()
                m_ref.mul_(0.9).add_(gf, alpha=0.1)
                v_ref.mul_(0.95).addcmul_(gf, gf, value=0.05)
                den = v_ref.sqrt().mul_(bc2_si).add_(1e-8)
                master_ref.mul_(1.0 - 3e-4 * 0.01).addcdiv_(m_ref, den, value=-3e-4 * bc1_i)
                p_ref_bf.copy_(master_ref.to(torch.bfloat16))
            bf_m_us = time_op(lambda: opt_bf.step(), iters=40)
            bf_t_us = time_op(_torch_bf16_step, iters=40)
            bf16_adamw_report = {
                "n": n_bf,
                "steps_verified": 5,
                "bf16_param_max_abs_err": float(f"{bp_err:.3e}"),
                "master_param_max_abs_err": float(f"{mp_err:.3e}"),
                "metal_us": bf_m_us,
                "torch_eager_us": bf_t_us,
                "speedup_x": round(bf_t_us / max(bf_m_us, 1e-6), 3),
                "effective_bw_gb_s": round((n_bf * 28.0) / (bf_m_us * 1e3), 2),
            }
        del p_init_f32, p_met_bf, opt_bf, p_ref_bf, master_ref, m_ref, v_ref

    # 8. Wave-4B: MetalSparseGkdReverseKL on REAL Qwen4 V=248,320, K=20 (B=16 & B=64) + HBM saved!
    gkd_op = MetalSparseGkdReverseKL(rkl_weight=0.5, jsd_weight=0.5, reduction="mean")
    gkd_reports: dict[str, Any] = {}
    for g_b_rows, g_v, g_k in ((16, 248320, 20), (64, 248320, 20), (8, 50257, 20)):
        torch.cuda.empty_cache()
        z_base = torch.randn(g_b_rows, g_v, device=dev, dtype=torch.float32) * 2.0
        t_lp = F.log_softmax(torch.randn(g_b_rows, g_k, device=dev, dtype=torch.float32) * 2.0, dim=-1).contiguous()
        t_idx = torch.stack(
            [torch.randperm(g_v, device=dev, dtype=torch.int32)[:g_k] for _ in range(g_b_rows)], dim=0
        ).contiguous()

        def _run_metal_gkd() -> tuple[Any, Any]:
            z_in = z_base.detach().requires_grad_(True)
            loss = gkd_op(z_in, t_idx, t_lp)
            loss.backward()
            return loss, z_in.grad

        def _run_torch_gkd() -> tuple[Any, Any]:
            z_in = z_base.detach().requires_grad_(True)
            log_p_all = F.log_softmax(z_in, dim=-1)
            lp_k = log_p_all.gather(1, t_idx.long())
            p_k = lp_k.exp()
            q_k = t_lp.exp()
            lm_k = torch.logaddexp(lp_k, t_lp) - _math.log(2.0)
            rkl = (p_k * (lp_k - t_lp)).sum(dim=-1)
            jsd = 0.5 * (p_k * (lp_k - lm_k) + q_k * (t_lp - lm_k)).sum(dim=-1)
            loss = (0.5 * rkl + 0.5 * jsd).mean()
            loss.backward()
            return loss, z_in.grad

        lm_t, gm_t = _run_metal_gkd()
        lr_t, gr_t = _run_torch_gkd()
        torch.cuda.synchronize(dev)
        g_loss_err = float(abs(lm_t.item() - lr_t.item()))
        g_grad_err = float((gm_t - gr_t).abs().max().item())
        if g_loss_err > 1e-5 or g_grad_err > 1e-5:
            wrong += 1
        del lm_t, gm_t, lr_t, gr_t

        # Clean extra HBM measurement (peak delta during fwd+bwd)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(dev)
        base_m = torch.cuda.memory_allocated(dev)
        _lm, _gm = _run_metal_gkd()
        torch.cuda.synchronize(dev)
        metal_extra_mib = round((torch.cuda.max_memory_allocated(dev) - base_m) / (1024.0 * 1024.0), 2)
        del _lm, _gm

        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(dev)
        base_t = torch.cuda.memory_allocated(dev)
        _lt, _gt = _run_torch_gkd()
        torch.cuda.synchronize(dev)
        torch_extra_mib = round((torch.cuda.max_memory_allocated(dev) - base_t) / (1024.0 * 1024.0), 2)
        del _lt, _gt

        # Interleaved ABBA fwd+bwd timing
        def _t_gkd(fn_c: Any, n_it: int = 16) -> float:
            s_ev, e_ev = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            s_ev.record()
            for _ in range(n_it):
                fn_c()
            e_ev.record()
            torch.cuda.synchronize(dev)
            return (s_ev.elapsed_time(e_ev) * 1000.0) / n_it

        for _ in range(4):
            _run_metal_gkd()
            _run_torch_gkd()
        torch.cuda.synchronize(dev)
        gm1 = _t_gkd(_run_metal_gkd)
        gt1 = _t_gkd(_run_torch_gkd)
        gt2 = _t_gkd(_run_torch_gkd)
        gm2 = _t_gkd(_run_metal_gkd)
        g_m_us = round(0.5 * (gm1 + gm2), 2)
        g_t_us = round(0.5 * (gt1 + gt2), 2)
        gkd_reports[f"{g_b_rows}x{g_v}_k{g_k}"] = {
            "rows": g_b_rows,
            "vocab": g_v,
            "top_k": g_k,
            "loss_abs_err": float(f"{g_loss_err:.3e}"),
            "grad_max_abs_err": float(f"{g_grad_err:.3e}"),
            "metal_us": g_m_us,
            "torch_eager_us": g_t_us,
            "speedup_x": round(g_t_us / max(g_m_us, 1e-6), 3),
            "effective_bw_gb_s": round((g_b_rows * g_v * 12.0) / (g_m_us * 1e3), 2),
            "metal_extra_hbm_mib": metal_extra_mib,
            "torch_extra_hbm_mib": torch_extra_mib,
            "hbm_saved_mib": round(torch_extra_mib - metal_extra_mib, 2),
        }
        del z_base, t_lp, t_idx
    torch.cuda.empty_cache()

    # 9. Wave-7B: Qwen4-35B-A3B & 288E Native Inference Kernels (MoE Router Top-8, GDN Recurrence, NVFP4-g16 GEMV)
    moe_op = MetalMoERouterTopK8(renorm=True, metal_bin=metal_bin)
    moe_reports: dict[str, Any] = {}
    for m_rows, m_E in ((1024, 256), (1024, 288)):
        mlog = torch.randn(m_rows, m_E, device=dev, dtype=torch.float32) * 1.5
        mi, mw = moe_op(mlog)
        def _torch_moe() -> tuple[Any, Any]:
            p = F.softmax(mlog, dim=-1)
            w, idx = torch.topk(p, 8, dim=-1)
            return idx, w / w.sum(dim=-1, keepdim=True)
        ri, rw = _torch_moe()
        torch.cuda.synchronize(dev)
        idx_mis = int((mi.long() != ri).sum().item())
        w_err = float((mw - rw).abs().max().item())
        if idx_mis != 0 or w_err > 1e-5:
            wrong += 1
        m_us = time_op(lambda: moe_op(mlog), iters=40)
        t_us = time_op(_torch_moe, iters=40)
        moe_reports[f"{m_rows}x{m_E}"] = {
            "rows": m_rows,
            "num_experts": m_E,
            "idx_mismatch": idx_mis,
            "weight_max_abs_err": float(f"{w_err:.3e}"),
            "metal_us": m_us,
            "torch_eager_us": t_us,
            "speedup_x": round(t_us / max(m_us, 1e-6), 3),
        }
        del mlog, mi, mw, ri, rw

    gdn_op = MetalGDNRecurrence(metal_bin=metal_bin)
    gdn_reports: dict[str, Any] = {}
    for g_b, g_h, g_d in ((1, 32, 128), (8, 32, 128)):
        s_init = torch.randn(g_b, g_h, g_d, g_d, device=dev, dtype=torch.float32) * 0.1
        gq = F.normalize(torch.randn(g_b, g_h, g_d, device=dev, dtype=torch.float32), dim=-1)
        gk = F.normalize(torch.randn(g_b, g_h, g_d, device=dev, dtype=torch.float32), dim=-1)
        gv = torch.randn(g_b, g_h, g_d, device=dev, dtype=torch.float32)
        gg = torch.sigmoid(torch.randn(g_b, g_h, device=dev, dtype=torch.float32)).contiguous()
        gb = torch.sigmoid(torch.randn(g_b, g_h, device=dev, dtype=torch.float32)).contiguous()
        sm, st = s_init.clone(), s_init.clone()
        def _torch_gdn(s_buf: Any) -> Any:
            s_buf.mul_(gg[:, :, None, None])
            vp = torch.einsum("bhij,bhi->bhj", s_buf, gk)
            dl = gb[:, :, None] * (gv - vp)
            s_buf.add_(gk[:, :, :, None] * dl[:, :, None, :])
            return torch.einsum("bhij,bhi->bhj", s_buf, gq)
        om = gdn_op(sm, gq, gk, gv, gg, gb)
        ot = _torch_gdn(st)
        torch.cuda.synchronize(dev)
        s_err = float((sm - st).abs().max().item())
        o_err = float((om - ot).abs().max().item())
        if s_err > 1e-5 or o_err > 1e-5:
            wrong += 1
        m_us = time_op(lambda: gdn_op(sm, gq, gk, gv, gg, gb), iters=40)
        t_us = time_op(lambda: _torch_gdn(st), iters=40)
        gdn_reports[f"{g_b}x{g_h}x{g_d}"] = {
            "S_max_abs_err": float(f"{s_err:.3e}"),
            "o_max_abs_err": float(f"{o_err:.3e}"),
            "metal_us": m_us,
            "torch_eager_us": t_us,
            "speedup_x": round(t_us / max(m_us, 1e-6), 3),
            "effective_bw_gb_s": round((2.0 * sm.numel() * 4.0) / (m_us * 1e3), 2),
        }
        del s_init, gq, gk, gv, gg, gb, sm, st, om, ot

    fp4_op = MetalNVFP4Gemv(metal_bin=metal_bin)
    e2m1_lut = torch.tensor(
        [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
        device=dev, dtype=torch.float32,
    )
    nvfp4_reports: dict[str, Any] = {}
    for fm, fk in ((512, 144), (4096, 4096)):
        wq = torch.randint(0, 256, (fm, fk // 2), device=dev, dtype=torch.uint8)
        ws_e4 = (torch.rand(fm, fk // 16, device=dev, dtype=torch.float32) * 1.5 + 0.05).to(torch.float8_e4m3fn)
        fx = torch.randn(fk, device=dev, dtype=torch.float32) * 0.2
        ym = fp4_op(wq, ws_e4, fx, tensor_scale=0.75)
        def _torch_fp4() -> Any:
            lo = e2m1_lut[(wq & 0x0F).long()]
            hi = e2m1_lut[((wq >> 4) & 0x0F).long()]
            wf = torch.stack([lo, hi], dim=-1).view(fm, fk // 16, 16)
            return ((wf * ws_e4.float().unsqueeze(-1)).view(fm, fk) @ fx) * 0.75
        yr = _torch_fp4()
        torch.cuda.synchronize(dev)
        y_err = float((ym - yr).abs().max().item())
        if y_err > 1e-3:
            wrong += 1
        m_us = time_op(lambda: fp4_op(wq, ws_e4, fx, tensor_scale=0.75), iters=40)
        t_us = time_op(_torch_fp4, iters=40)
        nvfp4_reports[f"{fm}x{fk}"] = {
            "y_max_abs_err": float(f"{y_err:.3e}"),
            "metal_us": m_us,
            "torch_eager_us": t_us,
            "speedup_x": round(t_us / max(m_us, 1e-6), 3),
            "effective_bw_gb_s": round((wq.numel() + ws_e4.numel() + (fm + fk) * 4.0) / (m_us * 1e3), 2),
        }
        del wq, ws_e4, fx, ym, yr
    del e2m1_lut
    torch.cuda.empty_cache()

    e2e = bench_transformer_64k_step(
        metal_bin=metal_bin, batch_size=1, seq_len=256, d_model=512, n_heads=8, d_ff=1408, vocab=32768
    )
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
        "rope_v4_4x32x512x128": {
            "fwd_max_abs_err": float(f"{rope_fwd_err:.3e}"),
            "bwd_max_abs_err": float(f"{rope_bwd_err:.3e}"),
            "metal_us": rope_m_us,
            "torch_eager_us": rope_t_us,
            "speedup_x": round(rope_t_us / max(rope_m_us, 1e-6), 3),
        },
        "bf16_adamw_v4": bf16_adamw_report,
        "gkd_rkl_v4_qwen4": gkd_reports,
        "moe_router_topk8": moe_reports,
        "gdn_recurrence": gdn_reports,
        "nvfp4_gemv": nvfp4_reports,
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
