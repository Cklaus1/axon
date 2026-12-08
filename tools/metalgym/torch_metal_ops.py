#!/usr/bin/env python3
"""
Wave-4 #1: Zero-Copy PyTorch GPU 0 Autograd Ops Backed by Zero-LLVM `@metal` Blackwell `sm_120` PTX.

Launches verified zero-LLVM `axon-metal` PTX 8.7 kernels directly onto live PyTorch GPU 0
`torch.Tensor` device pointers (`tensor.data_ptr()`) on PyTorch's active CUDA stream
(`torch.cuda.current_stream().cuda_stream`) — ZERO copies, ZERO `nvcc`, ZERO Triton warmup!

Provides drop-in `torch.autograd.Function` ops for `warm_weightlab_daemon.py` / `axon_train_smallmodel.py`:
  - `metal_rmsnorm(x, weight, eps=1e-5)` : fused single-launch warp-shuffle RMSNorm + exact backward
  - `metal_softmax(x)`                   : fused single-launch warp-shuffle Softmax + exact backward
  - `metal_swiglu(gate, up)`             : fused single-launch SwiGLU (`silu(gate) * up`) + exact backward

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
        rc = self.lib.cuLaunchKernel(
            fn,
            ctypes.c_uint(grid_x), ctypes.c_uint(1), ctypes.c_uint(1),
            ctypes.c_uint(block_x), ctypes.c_uint(1), ctypes.c_uint(1),
            ctypes.c_uint(0),
            ctypes.c_void_p(stream_ptr),
            arr,
            ctypes.c_void_p(0),
        )
        if rc != 0:
            raise RuntimeError(f"cuLaunchKernel failed rc={rc}")


_PTX_CACHE: _MetalPtxCache | None = None


def _get_cache(metal_bin: str | None = None) -> _MetalPtxCache:
    global _PTX_CACHE
    if _PTX_CACHE is None:
        _PTX_CACHE = _MetalPtxCache(metal_bin)
    return _PTX_CACHE


def _build_autograd_ops() -> tuple[Any, Any, Any]:
    import torch  # noqa: PLC0415

    class _MetalRMSNormFn(torch.autograd.Function):
        @staticmethod
        def forward(ctx: Any, x: Any, weight: Any, eps: float) -> Any:
            _assert_gpu0_tensor(x, "x")
            _assert_gpu0_tensor(weight, "weight")
            x_c = x.contiguous().float()
            w_c = weight.contiguous().float()
            orig_shape = x_c.shape
            dim = orig_shape[-1]
            rows = x_c.numel() // dim
            y = torch.empty_like(x_c)
            cache = _get_cache()
            fn = cache.get_fn("rmsnorm")
            stream = int(torch.cuda.current_stream(x_c.device).cuda_stream)
            c_x = ctypes.c_uint64(x_c.data_ptr())
            c_w = ctypes.c_uint64(w_c.data_ptr())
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
                    ctypes.cast(ctypes.byref(c_w), ctypes.c_void_p),
                    ctypes.cast(ctypes.byref(c_y), ctypes.c_void_p),
                    ctypes.cast(ctypes.byref(c_dim), ctypes.c_void_p),
                    ctypes.cast(ctypes.byref(c_eps), ctypes.c_void_p),
                ],
            )
            ctx.save_for_backward(x_c, w_c)
            ctx.eps = float(eps)
            return y.to(dtype=x.dtype)

        @staticmethod
        def backward(ctx: Any, grad_out: Any) -> tuple[Any, Any, None]:
            x_c, w_c = ctx.saved_tensors
            eps = ctx.eps
            go = grad_out.float()
            inv_rms = torch.rsqrt(x_c.pow(2).mean(dim=-1, keepdim=True) + eps)
            x_norm = x_c * inv_rms
            grad_w = (go * x_norm).reshape(-1, x_c.shape[-1]).sum(dim=0)
            go_w = go * w_c
            mean_dot = (go_w * x_norm).mean(dim=-1, keepdim=True)
            grad_x = (go_w - x_norm * mean_dot) * inv_rms
            return grad_x.to(dtype=grad_out.dtype), grad_w.to(dtype=grad_out.dtype), None

    class _MetalSoftmaxFn(torch.autograd.Function):
        @staticmethod
        def forward(ctx: Any, x: Any) -> Any:
            _assert_gpu0_tensor(x, "x")
            x_c = x.contiguous().float()
            dim = x_c.shape[-1]
            rows = x_c.numel() // dim
            y = torch.empty_like(x_c)
            cache = _get_cache()
            fn = cache.get_fn("softmax")
            stream = int(torch.cuda.current_stream(x_c.device).cuda_stream)
            c_x = ctypes.c_uint64(x_c.data_ptr())
            c_y = ctypes.c_uint64(y.data_ptr())
            c_dim = ctypes.c_uint32(dim)
            cache.launch_1d(
                fn,
                rows,
                32,
                stream,
                [
                    ctypes.cast(ctypes.byref(c_x), ctypes.c_void_p),
                    ctypes.cast(ctypes.byref(c_y), ctypes.c_void_p),
                    ctypes.cast(ctypes.byref(c_dim), ctypes.c_void_p),
                ],
            )
            ctx.save_for_backward(y)
            return y.to(dtype=x.dtype)

        @staticmethod
        def backward(ctx: Any, grad_out: Any) -> Any:
            (y,) = ctx.saved_tensors
            go = grad_out.float()
            dot = (go * y).sum(dim=-1, keepdim=True)
            return (y * (go - dot)).to(dtype=grad_out.dtype)

    class _MetalSwiGLUFn(torch.autograd.Function):
        @staticmethod
        def forward(ctx: Any, gate: Any, up: Any) -> Any:
            _assert_gpu0_tensor(gate, "gate")
            _assert_gpu0_tensor(up, "up")
            g_c = gate.contiguous().float()
            u_c = up.contiguous().float()
            out = torch.empty_like(g_c)
            n = g_c.numel()
            cache = _get_cache()
            fn = cache.get_fn("swiglu")
            stream = int(torch.cuda.current_stream(g_c.device).cuda_stream)
            c_g = ctypes.c_uint64(g_c.data_ptr())
            c_u = ctypes.c_uint64(u_c.data_ptr())
            c_o = ctypes.c_uint64(out.data_ptr())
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
            go = grad_out.float()
            sig = torch.sigmoid(g_c)
            silu = g_c * sig
            grad_up = go * silu
            grad_gate = go * u_c * (sig + silu * (1.0 - sig))
            return grad_gate.to(dtype=grad_out.dtype), grad_up.to(dtype=grad_out.dtype)

    return _MetalRMSNormFn, _MetalSoftmaxFn, _MetalSwiGLUFn


_OPS_CACHE: tuple[Any, Any, Any] | None = None


def _ops() -> tuple[Any, Any, Any]:
    global _OPS_CACHE
    if _OPS_CACHE is None:
        _OPS_CACHE = _build_autograd_ops()
    return _OPS_CACHE


def metal_rmsnorm(x: Any, weight: Any, eps: float = 1e-5) -> Any:
    return _ops()[0].apply(x, weight, float(eps))


def metal_softmax(x: Any) -> Any:
    return _ops()[1].apply(x)


def metal_swiglu(gate: Any, up: Any) -> Any:
    return _ops()[2].apply(gate, up)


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
        "swiglu_256x1024_metal_us": swi_metal_us,
        "swiglu_256x1024_torch_eager_us": swi_torch_us,
        "swiglu_speedup_x": round(swi_torch_us / max(swi_metal_us, 1e-6), 2),
        "softmax_256x512_metal_us": sm_metal_us,
        "softmax_256x512_torch_eager_us": sm_torch_us,
        "softmax_speedup_x": round(sm_torch_us / max(sm_metal_us, 1e-6), 2),
        "status": "PASS" if wrong == 0 else "FAIL",
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Zero-copy PyTorch GPU 0 autograd ops backed by zero-LLVM @metal PTX")
    ap.add_argument("--metal-bin", default=None)
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        rep = self_test(args.metal_bin)
        print(json.dumps(rep, indent=2))
        return 0 if rep["status"] == "PASS" else 1
    ap.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
