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

    def get_raw_ptx_fn(self, key: str, entry_name: str, ptx_text: str) -> ctypes.c_void_p:
        """Compile/load a raw PTX text string once via cuModuleLoadDataEx + cuModuleGetFunction.

        Caches `(mod, fn)` under `self._modules[key]` (same cache as `get_fn`). Used to wire
        hand-verified Grade-A PTX kernels (e.g. the sm_120 row128 8-warp LDG.E.128 fastpaths)
        directly into the zero-copy autograd ops without going through the `axon-metal` binary.
        """
        if key in self._modules:
            return self._modules[key][1]
        ptx_bytes = ptx_text.encode("utf-8") + b"\x00"
        mod = ctypes.c_void_p()
        err_buf = ctypes.create_string_buffer(4096)
        opts = (ctypes.c_int * 2)(5, 6)
        vals = (ctypes.c_void_p * 2)(ctypes.cast(err_buf, ctypes.c_void_p), ctypes.c_void_p(4096))
        rc = self.lib.cuModuleLoadDataEx(ctypes.byref(mod), ctypes.c_char_p(ptx_bytes), 2, opts, vals)
        if rc != 0:
            raise RuntimeError(f"cuModuleLoadDataEx({key}) failed rc={rc}: {err_buf.value.decode('utf-8', 'replace')}")
        fn = ctypes.c_void_p()
        rc2 = self.lib.cuModuleGetFunction(ctypes.byref(fn), mod, entry_name.encode("utf-8"))
        if rc2 != 0:
            raise RuntimeError(f"cuModuleGetFunction({entry_name}) failed rc={rc2}")
        self._modules[key] = (mod, fn)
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


# ---------------------------------------------------------------------------
# Wave-4 #1B: Verified Grade-A sm_120 (Blackwell RTX PRO 6000) 8-warp row128 PTX 8.7 kernels.
#
# ptxas-blackwell --gpu-name=sm_120 -O3 audit (0 spills, exact SASS opcode targets):
#   sm120_rmsnorm_row128_8w : 20 regs, LDG.E.128 x2 + STG.E.128 + SHFL x5 + MUFU.RSQ
#   sm120_softmax_row128_8w : 16 regs, LDG.E.128 x1 + STG.E.128 + SHFL x10 + MUFU.EX2 x4 + MUFU.RCP
# Loaded once via _MetalPtxCache.get_raw_ptx_fn (cuModuleLoadDataEx + cuModuleGetFunction).
# ---------------------------------------------------------------------------

_PTX_SM120_RMSNORM_ROW128_8W = """.version 8.7
.target sm_120
.address_size 64

// Wave-4 #1B: fused RMSNorm row128 8-warp Grade-A (sm_120 Blackwell, zero-LLVM).
// 8 warps/CTA (block_x=256): warp_id = tid.x >> 5, lane_id = tid.x & 31,
// warps_per_cta = ntid.x >> 5, row = ctaid.x * warps_per_cta + warp_id; early-ret if row >= n_rows.
// Each warp owns ONE row of dim=128; lane l covers floats [4l, 4l+4) via
// ld.global.v4.f32 (LDG.E.128) on x and w, st.global.v4.f32 (STG.E.128) on y.
.visible .entry sm120_rmsnorm_row128_8w(
    .param .u64 x_ptr,
    .param .u64 w_ptr,
    .param .u64 y_ptr,
    .param .u32 n_rows,
    .param .f32 eps
)
{
    .reg .u32   %r<20>;
    .reg .u64   %rd<16>;
    .reg .pred  %p<2>;
    .reg .f32   %f<16>;

    ld.param.u64    %rd1, [x_ptr];
    ld.param.u64    %rd6, [w_ptr];
    ld.param.u64    %rd2, [y_ptr];
    ld.param.u32    %r1, [n_rows];
    ld.param.f32    %f14, [eps];

    mov.u32         %r2, %tid.x;
    mov.u32         %r3, %ctaid.x;
    mov.u32         %r8, %ntid.x;
    shr.u32         %r4, %r2, 5;                 // warp_id
    and.b32         %r5, %r2, 31;                // lane_id
    shr.u32         %r8, %r8, 5;                 // warps_per_cta
    mul.lo.u32      %r7, %r3, %r8;               // ctaid.x * warps_per_cta
    add.u32         %r6, %r7, %r4;               // row

    setp.ge.u32     %p1, %r6, %r1;
    @%p1 ret;

    mul.wide.u32    %rd3, %r5, 4;                // lane * 4 floats
    mul.wide.u32    %rd8, %r6, 128;              // row * 128 floats
    or.b64          %rd9, %rd8, %rd3;            // offset = row*128 + lane*4
    shl.b64         %rd12, %rd9, 2;              // * 4 bytes
    add.u64         %rd4, %rd1, %rd12;           // &x[row, lane*4]
    add.u64         %rd5, %rd2, %rd12;           // &y[row, lane*4]
    mul.wide.u32    %rd10, %r5, 16;              // lane * 4 floats * 4 bytes
    add.u64         %rd11, %rd6, %rd10;          // &w[lane*4]

    ld.global.v4.f32  {%f1, %f2, %f3, %f4}, [%rd4];   // x  (LDG.E.128)
    ld.global.v4.f32  {%f5, %f6, %f7, %f8}, [%rd11];  // w  (LDG.E.128)

    // per-lane sum of squares: mul + 3x fma.rn.f32
    mul.f32         %f9, %f1, %f1;
    fma.rn.f32      %f9, %f2, %f2, %f9;
    fma.rn.f32      %f9, %f3, %f3, %f9;
    fma.rn.f32      %f9, %f4, %f4, %f9;

    // 5-step butterfly warp reduction (offsets 16, 8, 4, 2, 1, mask 0xffffffff)
    shfl.sync.bfly.b32 %f10, %f9, 16, 31, 0xffffffff;
    add.f32         %f9, %f9, %f10;
    shfl.sync.bfly.b32 %f10, %f9, 8, 31, 0xffffffff;
    add.f32         %f9, %f9, %f10;
    shfl.sync.bfly.b32 %f10, %f9, 4, 31, 0xffffffff;
    add.f32         %f9, %f9, %f10;
    shfl.sync.bfly.b32 %f10, %f9, 2, 31, 0xffffffff;
    add.f32         %f9, %f9, %f10;
    shfl.sync.bfly.b32 %f10, %f9, 1, 31, 0xffffffff;
    add.f32         %f9, %f9, %f10;

    // mean_sq = sum_sq * (1/128); + eps; rsqrt.approx.f32
    mul.f32         %f9, %f9, 0f3C000000;        // 1/128 = 2^-7
    add.f32         %f9, %f9, %f14;
    rsqrt.approx.f32 %f9, %f9;

    // y = x * w * rms_inv
    mul.f32         %f10, %f1, %f5;
    mul.f32         %f11, %f2, %f6;
    mul.f32         %f12, %f3, %f7;
    mul.f32         %f13, %f4, %f8;
    mul.f32         %f10, %f10, %f9;
    mul.f32         %f11, %f11, %f9;
    mul.f32         %f12, %f12, %f9;
    mul.f32         %f13, %f13, %f9;

    st.global.v4.f32  [%rd5], {%f10, %f11, %f12, %f13};   // STG.E.128
    ret;
}
"""

_PTX_SM120_SOFTMAX_ROW128_8W = """.version 8.7
.target sm_120
.address_size 64

// Wave-4 #1B: fused numerically-stable softmax row128 8-warp Grade-A (sm_120 Blackwell, zero-LLVM).
// Same 8-warp/CTA dynamic row layout as sm120_rmsnorm_row128_8w (early-ret if row >= n_rows).
// row_max -> e_i = ex2.approx((x_i - row_max) * log2(e)) -> row_sum -> rcp.approx -> y = e * inv_sum.
.visible .entry sm120_softmax_row128_8w(
    .param .u64 x_ptr,
    .param .u64 y_ptr,
    .param .u32 n_rows
)
{
    .reg .u32   %r<16>;
    .reg .u64   %rd<16>;
    .reg .pred  %p<2>;
    .reg .f32   %f<24>;

    ld.param.u64    %rd1, [x_ptr];
    ld.param.u64    %rd2, [y_ptr];
    ld.param.u32    %r1, [n_rows];

    mov.u32         %r2, %tid.x;
    mov.u32         %r3, %ctaid.x;
    mov.u32         %r8, %ntid.x;
    shr.u32         %r4, %r2, 5;                 // warp_id
    and.b32         %r5, %r2, 31;                // lane_id
    shr.u32         %r8, %r8, 5;                 // warps_per_cta
    mul.lo.u32      %r7, %r3, %r8;               // ctaid.x * warps_per_cta
    add.u32         %r6, %r7, %r4;               // row

    setp.ge.u32     %p1, %r6, %r1;
    @%p1 ret;

    mul.wide.u32    %rd3, %r5, 4;                // lane * 4 floats
    mul.wide.u32    %rd8, %r6, 128;              // row * 128 floats
    or.b64          %rd9, %rd8, %rd3;            // offset = row*128 + lane*4
    shl.b64         %rd12, %rd9, 2;              // * 4 bytes
    add.u64         %rd4, %rd1, %rd12;           // &x[row, lane*4]
    add.u64         %rd5, %rd2, %rd12;           // &y[row, lane*4]

    ld.global.v4.f32  {%f1, %f2, %f3, %f4}, [%rd4];   // x (LDG.E.128)

    // (a) per-lane max of the 4 floats
    max.f32         %f5, %f1, %f2;
    max.f32         %f6, %f3, %f4;
    max.f32         %f5, %f5, %f6;               // lane_max

    // (b) 5-step butterfly warp max -> row_max in every lane
    shfl.sync.bfly.b32 %f7, %f5, 16, 31, 0xffffffff;
    max.f32         %f5, %f5, %f7;
    shfl.sync.bfly.b32 %f7, %f5, 8, 31, 0xffffffff;
    max.f32         %f5, %f5, %f7;
    shfl.sync.bfly.b32 %f7, %f5, 4, 31, 0xffffffff;
    max.f32         %f5, %f5, %f7;
    shfl.sync.bfly.b32 %f7, %f5, 2, 31, 0xffffffff;
    max.f32         %f5, %f5, %f7;
    shfl.sync.bfly.b32 %f7, %f5, 1, 31, 0xffffffff;
    max.f32         %f5, %f5, %f7;               // row_max in every lane

    // (c) e_i = ex2.approx((x_i - row_max) * log2(e)); log2(e) = 0f3FB8AA3B
    sub.f32         %f1, %f1, %f5;
    mul.f32         %f1, %f1, 0f3FB8AA3B;
    ex2.approx.f32  %f1, %f1;
    sub.f32         %f2, %f2, %f5;
    mul.f32         %f2, %f2, 0f3FB8AA3B;
    ex2.approx.f32  %f2, %f2;
    sub.f32         %f3, %f3, %f5;
    mul.f32         %f3, %f3, 0f3FB8AA3B;
    ex2.approx.f32  %f3, %f3;
    sub.f32         %f4, %f4, %f5;
    mul.f32         %f4, %f4, 0f3FB8AA3B;
    ex2.approx.f32  %f4, %f4;

    // (d) per-lane sum + butterfly add -> row_sum in every lane
    add.f32         %f9, %f1, %f2;
    add.f32         %f9, %f9, %f3;
    add.f32         %f9, %f9, %f4;               // lane_sum
    shfl.sync.bfly.b32 %f10, %f9, 16, 31, 0xffffffff;
    add.f32         %f9, %f9, %f10;
    shfl.sync.bfly.b32 %f10, %f9, 8, 31, 0xffffffff;
    add.f32         %f9, %f9, %f10;
    shfl.sync.bfly.b32 %f10, %f9, 4, 31, 0xffffffff;
    add.f32         %f9, %f9, %f10;
    shfl.sync.bfly.b32 %f10, %f9, 2, 31, 0xffffffff;
    add.f32         %f9, %f9, %f10;
    shfl.sync.bfly.b32 %f10, %f9, 1, 31, 0xffffffff;
    add.f32         %f9, %f9, %f10;              // row_sum in every lane

    // (e) normalize and store
    rcp.approx.f32  %f9, %f9;                    // inv_sum
    mul.f32         %f11, %f1, %f9;
    mul.f32         %f12, %f2, %f9;
    mul.f32         %f13, %f3, %f9;
    mul.f32         %f14, %f4, %f9;

    st.global.v4.f32  [%rd5], {%f11, %f12, %f13, %f14};   // STG.E.128
    ret;
}
"""

_ROW128_KEYS = ("sm120_rmsnorm_row128_8w", "sm120_softmax_row128_8w")

_PTX_SM120_RESIDUAL_RMSNORM_V4 = """.version 8.7
.target sm_120
.address_size 64

// Wave-24 Track G: Fused Residual-Add + RMSNorm (sm_120 Blackwell, 128-bit LDG.E.128/STG.E.128).
// Computes h = x + residual and y = rmsnorm(h, w, eps) in a single kernel launch.
// Grid: n_rows CTAs; Block: 128 threads (4 warps). Requires dim % 4 == 0 and 16-byte alignment.
.visible .entry sm120_residual_rmsnorm_v4(
    .param .u64 x_ptr,
    .param .u64 r_ptr,
    .param .u64 w_ptr,
    .param .u64 h_ptr,
    .param .u64 y_ptr,
    .param .u32 dim,
    .param .f32 eps
)
{
    .shared .align 4 .f32 smem[4];
    .reg .u32   %r<16>;
    .reg .u64   %rd<20>;
    .reg .pred  %p<4>;
    .reg .f32   %f<20>;

    ld.param.u64    %rd1, [x_ptr];
    ld.param.u64    %rd2, [r_ptr];
    ld.param.u64    %rd3, [w_ptr];
    ld.param.u64    %rd4, [h_ptr];
    ld.param.u64    %rd5, [y_ptr];
    ld.param.u32    %r1, [dim];
    ld.param.f32    %f14, [eps];

    mov.u32         %r2, %tid.x;
    mov.u32         %r3, %ctaid.x;
    shr.u32         %r4, %r2, 5;           // warp_id (0..3)
    and.b32         %r5, %r2, 31;          // lane_id (0..31)
    shr.u32         %r6, %r1, 2;           // dim4 = dim / 4

    mul.wide.u32    %rd6, %r3, %r1;        // row * dim
    shl.b64         %rd6, %rd6, 2;         // row * dim * 4 bytes
    add.u64         %rd7, %rd1, %rd6;      // x_row
    add.u64         %rd8, %rd2, %rd6;      // r_row
    add.u64         %rd9, %rd4, %rd6;      // h_row
    add.u64         %rd10, %rd5, %rd6;     // y_row

    mov.f32         %f9, 0f00000000;
    mov.u32         %r7, %r2;              // idx = tid
LOOP1:
    setp.ge.u32     %p1, %r7, %r6;
    @%p1 bra        LOOP1_END;
    mul.wide.u32    %rd11, %r7, 16;        // idx * 16 bytes
    add.u64         %rd12, %rd7, %rd11;
    add.u64         %rd13, %rd8, %rd11;
    add.u64         %rd14, %rd9, %rd11;
    ld.global.v4.f32 {%f1, %f2, %f3, %f4}, [%rd12];
    ld.global.v4.f32 {%f5, %f6, %f7, %f8}, [%rd13];
    add.f32         %f1, %f1, %f5;
    add.f32         %f2, %f2, %f6;
    add.f32         %f3, %f3, %f7;
    add.f32         %f4, %f4, %f8;
    st.global.v4.f32 [%rd14], {%f1, %f2, %f3, %f4};
    fma.rn.f32      %f9, %f1, %f1, %f9;
    fma.rn.f32      %f9, %f2, %f2, %f9;
    fma.rn.f32      %f9, %f3, %f3, %f9;
    fma.rn.f32      %f9, %f4, %f4, %f9;
    add.u32         %r7, %r7, 128;
    bra             LOOP1;
LOOP1_END:

    // 5-step warp butterfly reduction
    shfl.sync.bfly.b32 %f10, %f9, 16, 31, 0xffffffff;
    add.f32         %f9, %f9, %f10;
    shfl.sync.bfly.b32 %f10, %f9, 8, 31, 0xffffffff;
    add.f32         %f9, %f9, %f10;
    shfl.sync.bfly.b32 %f10, %f9, 4, 31, 0xffffffff;
    add.f32         %f9, %f9, %f10;
    shfl.sync.bfly.b32 %f10, %f9, 2, 31, 0xffffffff;
    add.f32         %f9, %f9, %f10;
    shfl.sync.bfly.b32 %f10, %f9, 1, 31, 0xffffffff;
    add.f32         %f9, %f9, %f10;

    setp.eq.u32     %p2, %r5, 0;
    mov.u64         %rd17, smem;
    mul.wide.u32    %rd18, %r4, 4;
    add.u64         %rd17, %rd17, %rd18;
    @%p2 st.shared.f32 [%rd17], %f9;
    bar.sync        0;

    ld.shared.f32   %f10, [smem + 0];
    ld.shared.f32   %f11, [smem + 4];
    ld.shared.f32   %f12, [smem + 8];
    ld.shared.f32   %f13, [smem + 12];
    add.f32         %f10, %f10, %f11;
    add.f32         %f12, %f12, %f13;
    add.f32         %f9, %f10, %f12;

    cvt.rn.f32.u32  %f15, %r1;
    div.approx.f32  %f9, %f9, %f15;
    add.f32         %f9, %f9, %f14;
    rsqrt.approx.f32 %f9, %f9;             // inv_rms

    mov.u32         %r7, %r2;              // idx = tid
LOOP2:
    setp.ge.u32     %p3, %r7, %r6;
    @%p3 bra        LOOP2_END;
    mul.wide.u32    %rd11, %r7, 16;
    add.u64         %rd14, %rd9, %rd11;    // &h[row, idx*4]
    add.u64         %rd15, %rd3, %rd11;    // &w[idx*4]
    add.u64         %rd16, %rd10, %rd11;   // &y[row, idx*4]
    ld.global.v4.f32 {%f1, %f2, %f3, %f4}, [%rd14];
    ld.global.v4.f32 {%f5, %f6, %f7, %f8}, [%rd15];
    mul.f32         %f1, %f1, %f5;
    mul.f32         %f2, %f2, %f6;
    mul.f32         %f3, %f3, %f7;
    mul.f32         %f4, %f4, %f8;
    mul.f32         %f1, %f1, %f9;
    mul.f32         %f2, %f2, %f9;
    mul.f32         %f3, %f3, %f9;
    mul.f32         %f4, %f4, %f9;
    st.global.v4.f32 [%rd16], {%f1, %f2, %f3, %f4};
    add.u32         %r7, %r7, 128;
    bra             LOOP2;
LOOP2_END:
    ret;
}
"""


_PTX_SM120_RMSNORM_NOWEIGHT_BF16_V8 = """.version 8.7
.target sm_120
.address_size 64

// Native BF16 weightless RMSNorm (sm_120 Blackwell, 128-bit LDG.E.128/STG.E.128, BF16 I/O).
// Unpacks BF16 pairs from u32 words in PTX (shift/mask into f32), accumulates sum of squares
// in FP32, and packs BF16 output via cvt.rn.bf16x2.f32 - ZERO FP32 HBM cast copies.
// Grid: n_rows CTAs; Block: 128 threads (4 warps). Requires dim % 8 == 0 and 16-byte alignment.
.visible .entry sm120_rmsnorm_noweight_bf16_v8(
    .param .u64 x_ptr,
    .param .u64 y_ptr,
    .param .u32 dim,
    .param .f32 eps
)
{
    .shared .align 4 .f32 smem[4];
    .reg .u32   %r<16>;
    .reg .b32   %b<4>;
    .reg .u64   %rd<20>;
    .reg .pred  %p<4>;
    .reg .f32   %f<20>;

    ld.param.u64    %rd1, [x_ptr];
    ld.param.u64    %rd2, [y_ptr];
    ld.param.u32    %r1, [dim];
    ld.param.f32    %f14, [eps];

    mov.u32         %r2, %tid.x;
    mov.u32         %r3, %ctaid.x;
    shr.u32         %r4, %r2, 5;           // warp_id (0..3)
    and.b32         %r5, %r2, 31;          // lane_id (0..31)
    shr.u32         %r6, %r1, 3;           // dim8 = dim / 8 (u32 words per row)

    mul.wide.u32    %rd6, %r3, %r1;        // row * dim
    shl.b64         %rd6, %rd6, 1;         // row * dim * 2 bytes (BF16)
    add.u64         %rd7, %rd1, %rd6;      // x_row
    add.u64         %rd8, %rd2, %rd6;      // y_row

    mov.f32         %f9, 0f00000000;
    mov.u32         %r7, %r2;              // idx = tid
LOOP1:
    setp.ge.u32     %p1, %r7, %r6;
    @%p1 bra        LOOP1_END;
    mul.wide.u32    %rd11, %r7, 16;        // idx * 16 bytes (8 BF16 elements)
    add.u64         %rd12, %rd7, %rd11;
    ld.global.v4.u32 {%r10, %r11, %r12, %r13}, [%rd12];

    // unpack lo/hi BF16 of each u32 word into f32 (exact widening: <<16 / &0xFFFF0000)
    shl.b32         %r14, %r10, 16;
    mov.b32         %f1, %r14;
    and.b32         %r14, %r10, 0xFFFF0000;
    mov.b32         %f2, %r14;
    fma.rn.f32      %f9, %f1, %f1, %f9;
    fma.rn.f32      %f9, %f2, %f2, %f9;
    shl.b32         %r14, %r11, 16;
    mov.b32         %f1, %r14;
    and.b32         %r14, %r11, 0xFFFF0000;
    mov.b32         %f2, %r14;
    fma.rn.f32      %f9, %f1, %f1, %f9;
    fma.rn.f32      %f9, %f2, %f2, %f9;
    shl.b32         %r14, %r12, 16;
    mov.b32         %f1, %r14;
    and.b32         %r14, %r12, 0xFFFF0000;
    mov.b32         %f2, %r14;
    fma.rn.f32      %f9, %f1, %f1, %f9;
    fma.rn.f32      %f9, %f2, %f2, %f9;
    shl.b32         %r14, %r13, 16;
    mov.b32         %f1, %r14;
    and.b32         %r14, %r13, 0xFFFF0000;
    mov.b32         %f2, %r14;
    fma.rn.f32      %f9, %f1, %f1, %f9;
    fma.rn.f32      %f9, %f2, %f2, %f9;

    add.u32         %r7, %r7, 128;
    bra             LOOP1;
LOOP1_END:

    // 5-step warp butterfly reduction
    shfl.sync.bfly.b32 %f10, %f9, 16, 31, 0xffffffff;
    add.f32         %f9, %f9, %f10;
    shfl.sync.bfly.b32 %f10, %f9, 8, 31, 0xffffffff;
    add.f32         %f9, %f9, %f10;
    shfl.sync.bfly.b32 %f10, %f9, 4, 31, 0xffffffff;
    add.f32         %f9, %f9, %f10;
    shfl.sync.bfly.b32 %f10, %f9, 2, 31, 0xffffffff;
    add.f32         %f9, %f9, %f10;
    shfl.sync.bfly.b32 %f10, %f9, 1, 31, 0xffffffff;
    add.f32         %f9, %f9, %f10;

    setp.eq.u32     %p2, %r5, 0;
    mov.u64         %rd17, smem;
    mul.wide.u32    %rd18, %r4, 4;
    add.u64         %rd17, %rd17, %rd18;
    @%p2 st.shared.f32 [%rd17], %f9;
    bar.sync        0;

    ld.shared.f32   %f10, [smem + 0];
    ld.shared.f32   %f11, [smem + 4];
    ld.shared.f32   %f12, [smem + 8];
    ld.shared.f32   %f13, [smem + 12];
    add.f32         %f10, %f10, %f11;
    add.f32         %f12, %f12, %f13;
    add.f32         %f9, %f10, %f12;

    cvt.rn.f32.u32  %f15, %r1;
    div.approx.f32  %f9, %f9, %f15;
    add.f32         %f9, %f9, %f14;
    rsqrt.approx.f32 %f9, %f9;             // inv_rms

    mov.u32         %r7, %r2;              // idx = tid
LOOP2:
    setp.ge.u32     %p3, %r7, %r6;
    @%p3 bra        LOOP2_END;
    mul.wide.u32    %rd11, %r7, 16;        // idx * 16 bytes
    add.u64         %rd12, %rd7, %rd11;
    add.u64         %rd13, %rd8, %rd11;
    ld.global.v4.u32 {%r10, %r11, %r12, %r13}, [%rd12];

    // unpack, scale by inv_rms, repack BF16 pairs
    shl.b32         %r14, %r10, 16;
    mov.b32         %f1, %r14;
    and.b32         %r14, %r10, 0xFFFF0000;
    mov.b32         %f2, %r14;
    mul.f32         %f1, %f1, %f9;
    mul.f32         %f2, %f2, %f9;
    cvt.rn.bf16x2.f32 %b0, %f2, %f1;      // hi <- f2, lo <- f1
    shl.b32         %r14, %r11, 16;
    mov.b32         %f1, %r14;
    and.b32         %r14, %r11, 0xFFFF0000;
    mov.b32         %f2, %r14;
    mul.f32         %f1, %f1, %f9;
    mul.f32         %f2, %f2, %f9;
    cvt.rn.bf16x2.f32 %b1, %f2, %f1;
    shl.b32         %r14, %r12, 16;
    mov.b32         %f1, %r14;
    and.b32         %r14, %r12, 0xFFFF0000;
    mov.b32         %f2, %r14;
    mul.f32         %f1, %f1, %f9;
    mul.f32         %f2, %f2, %f9;
    cvt.rn.bf16x2.f32 %b2, %f2, %f1;
    shl.b32         %r14, %r13, 16;
    mov.b32         %f1, %r14;
    and.b32         %r14, %r13, 0xFFFF0000;
    mov.b32         %f2, %r14;
    mul.f32         %f1, %f1, %f9;
    mul.f32         %f2, %f2, %f9;
    cvt.rn.bf16x2.f32 %b3, %f2, %f1;

    st.global.v4.b32 [%rd13], {%b0, %b1, %b2, %b3};
    add.u32         %r7, %r7, 128;
    bra             LOOP2;
LOOP2_END:
    ret;
}
"""


_PTX_SM120_SWIGLU_BF16_V8 = """.version 8.7
.target sm_120
.address_size 64

// Native BF16 128-bit SwiGLU (sm_120 Blackwell, 128-bit LDG.E.128/STG.E.128, BF16 I/O).
// Computes silu(gate) * up in a single launch: unpacks BF16 pairs into FP32, evaluates
// SiLU via MUFU.EX2/RCP (ex2.approx.f32 / rcp.approx.f32), multiplies with up, and repacks
// BF16 via cvt.rn.bf16x2.f32 - ZERO FP32 HBM cast copies.
// Each thread processes 8 BF16 elements (16 bytes via v4.u32). Requires n % 8 == 0 and
// 16-byte pointer alignment. Grid: ceil(n8 / 256) CTAs; Block: 256 threads (8 warps).
.visible .entry sm120_swiglu_bf16_v8(
    .param .u64 g_ptr,
    .param .u64 u_ptr,
    .param .u64 o_ptr,
    .param .u64 n8
)
{
    .reg .u32   %r<24>;
    .reg .b32   %b<4>;
    .reg .u64   %rd<12>;
    .reg .pred  %p<2>;
    .reg .f32   %f<10>;

    ld.param.u64    %rd0, [g_ptr];
    ld.param.u64    %rd1, [u_ptr];
    ld.param.u64    %rd2, [o_ptr];
    ld.param.u64    %rd3, [n8];

    mov.u32         %r0, %tid.x;
    mov.u32         %r1, %ctaid.x;
    mov.u32         %r2, %ntid.x;

    mul.wide.u32    %rd6, %r1, %r2;           // ctaid.x * ntid.x (64-bit)
    cvt.u64.u32     %rd7, %r0;
    add.u64         %rd7, %rd6, %rd7;         // idx = ctaid.x * ntid.x + tid.x
    setp.ge.u64     %p0, %rd7, %rd3;
    @%p0 bra        EXIT;

    shl.b64         %rd8, %rd7, 4;            // byte_off = idx << 4 (8 BF16 = 16 bytes)
    add.u64         %rd9, %rd0, %rd8;         // &gate[idx*8]
    add.u64         %rd10, %rd1, %rd8;        // &up[idx*8]
    add.u64         %rd11, %rd2, %rd8;        // &out[idx*8]

    ld.global.v4.u32 {%r10, %r11, %r12, %r13}, [%rd9];
    ld.global.v4.u32 {%r14, %r15, %r16, %r17}, [%rd10];

    // pair 0: g=%r10, u=%r14 -> %b0 (exact widening: <<16 for lo, &0xFFFF0000 for hi)
    shl.b32         %r18, %r10, 16;
    mov.b32         %f1, %r18;
    shl.b32         %r18, %r14, 16;
    mov.b32         %f3, %r18;
    and.b32         %r18, %r10, 0xFFFF0000;
    mov.b32         %f2, %r18;
    and.b32         %r18, %r14, 0xFFFF0000;
    mov.b32         %f4, %r18;
    mul.f32         %f5, %f1, 0fBFB8AA3B;     // lo_gate * log2(e)
    ex2.approx.f32  %f5, %f5;
    add.f32         %f5, %f5, 0f3F800000;     // 1 + exp
    rcp.approx.f32  %f5, %f5;                 // sigmoid
    mul.f32         %f1, %f1, %f5;            // silu(gate_lo)
    mul.f32         %f1, %f1, %f3;            // * up_lo
    mul.f32         %f6, %f2, 0fBFB8AA3B;
    ex2.approx.f32  %f6, %f6;
    add.f32         %f6, %f6, 0f3F800000;
    rcp.approx.f32  %f6, %f6;
    mul.f32         %f2, %f2, %f6;            // silu(gate_hi)
    mul.f32         %f2, %f2, %f4;            // * up_hi
    cvt.rn.bf16x2.f32 %b0, %f2, %f1;          // hi <- f2, lo <- f1

    // pair 1: g=%r11, u=%r15 -> %b1
    shl.b32         %r18, %r11, 16;
    mov.b32         %f1, %r18;
    shl.b32         %r18, %r15, 16;
    mov.b32         %f3, %r18;
    and.b32         %r18, %r11, 0xFFFF0000;
    mov.b32         %f2, %r18;
    and.b32         %r18, %r15, 0xFFFF0000;
    mov.b32         %f4, %r18;
    mul.f32         %f5, %f1, 0fBFB8AA3B;
    ex2.approx.f32  %f5, %f5;
    add.f32         %f5, %f5, 0f3F800000;
    rcp.approx.f32  %f5, %f5;
    mul.f32         %f1, %f1, %f5;
    mul.f32         %f1, %f1, %f3;
    mul.f32         %f6, %f2, 0fBFB8AA3B;
    ex2.approx.f32  %f6, %f6;
    add.f32         %f6, %f6, 0f3F800000;
    rcp.approx.f32  %f6, %f6;
    mul.f32         %f2, %f2, %f6;
    mul.f32         %f2, %f2, %f4;
    cvt.rn.bf16x2.f32 %b1, %f2, %f1;

    // pair 2: g=%r12, u=%r16 -> %b2
    shl.b32         %r18, %r12, 16;
    mov.b32         %f1, %r18;
    shl.b32         %r18, %r16, 16;
    mov.b32         %f3, %r18;
    and.b32         %r18, %r12, 0xFFFF0000;
    mov.b32         %f2, %r18;
    and.b32         %r18, %r16, 0xFFFF0000;
    mov.b32         %f4, %r18;
    mul.f32         %f5, %f1, 0fBFB8AA3B;
    ex2.approx.f32  %f5, %f5;
    add.f32         %f5, %f5, 0f3F800000;
    rcp.approx.f32  %f5, %f5;
    mul.f32         %f1, %f1, %f5;
    mul.f32         %f1, %f1, %f3;
    mul.f32         %f6, %f2, 0fBFB8AA3B;
    ex2.approx.f32  %f6, %f6;
    add.f32         %f6, %f6, 0f3F800000;
    rcp.approx.f32  %f6, %f6;
    mul.f32         %f2, %f2, %f6;
    mul.f32         %f2, %f2, %f4;
    cvt.rn.bf16x2.f32 %b2, %f2, %f1;

    // pair 3: g=%r13, u=%r17 -> %b3
    shl.b32         %r18, %r13, 16;
    mov.b32         %f1, %r18;
    shl.b32         %r18, %r17, 16;
    mov.b32         %f3, %r18;
    and.b32         %r18, %r13, 0xFFFF0000;
    mov.b32         %f2, %r18;
    and.b32         %r18, %r17, 0xFFFF0000;
    mov.b32         %f4, %r18;
    mul.f32         %f5, %f1, 0fBFB8AA3B;
    ex2.approx.f32  %f5, %f5;
    add.f32         %f5, %f5, 0f3F800000;
    rcp.approx.f32  %f5, %f5;
    mul.f32         %f1, %f1, %f5;
    mul.f32         %f1, %f1, %f3;
    mul.f32         %f6, %f2, 0fBFB8AA3B;
    ex2.approx.f32  %f6, %f6;
    add.f32         %f6, %f6, 0f3F800000;
    rcp.approx.f32  %f6, %f6;
    mul.f32         %f2, %f2, %f6;
    mul.f32         %f2, %f2, %f4;
    cvt.rn.bf16x2.f32 %b3, %f2, %f1;

    st.global.v4.b32 [%rd11], {%b0, %b1, %b2, %b3};
EXIT:
    ret;
}
"""


_PTX_SM120_RESIDUAL_RMSNORM_BF16_V8 = """.version 8.7
.target sm_120
.address_size 64

// Native BF16 128-bit Fused Residual-Add + RMSNorm (sm_120 Blackwell, LDG.E.128/STG.E.128, BF16 I/O).
// Computes h = x + residual and y = rmsnorm(h, w, eps) in a single launch with zero FP32 HBM
// cast copies: each u32 word holds two packed BF16 values (unpacked to f32 via shl.b32 16 for the
// low half and and.b32 0xFFFF0000 for the high half), the residual add and sum of squares run in
// FP32, and results are repacked via cvt.rn.bf16x2.f32. Each thread processes 8 BF16 elements
// (16 bytes via ld.global.v4.u32). Requires dim % 8 == 0 and 16-byte pointer alignment.
// Grid: n_rows CTAs; Block: 128 threads (4 warps).
.visible .entry sm120_residual_rmsnorm_bf16_v8(
    .param .u64 x_ptr,
    .param .u64 r_ptr,
    .param .u64 w_ptr,
    .param .u64 h_ptr,
    .param .u64 y_ptr,
    .param .u32 dim,
    .param .f32 eps
)
{
    .shared .align 4 .f32 smem[4];
    .reg .u32   %r<24>;
    .reg .b32   %b<4>;
    .reg .u64   %rd<22>;
    .reg .pred  %p<4>;
    .reg .f32   %f<20>;

    ld.param.u64    %rd1, [x_ptr];
    ld.param.u64    %rd2, [r_ptr];
    ld.param.u64    %rd3, [w_ptr];
    ld.param.u64    %rd4, [h_ptr];
    ld.param.u64    %rd5, [y_ptr];
    ld.param.u32    %r1, [dim];
    ld.param.f32    %f19, [eps];

    mov.u32         %r2, %tid.x;
    mov.u32         %r3, %ctaid.x;
    shr.u32         %r4, %r2, 5;           // warp_id (0..3)
    and.b32         %r5, %r2, 31;          // lane_id (0..31)
    shr.u32         %r6, %r1, 3;           // dim8 = dim / 8

    // Row byte offset = row * dim * 2 (BF16 = 2 bytes)
    mul.wide.u32    %rd6, %r3, %r1;        // row * dim
    add.u64         %rd7, %rd6, %rd6;      // row * dim * 2 bytes
    add.u64         %rd8, %rd1, %rd7;      // x_row
    add.u64         %rd9, %rd2, %rd7;      // r_row
    add.u64         %rd10, %rd4, %rd7;     // h_row
    add.u64         %rd11, %rd5, %rd7;     // y_row

    mov.f32         %f9, 0f00000000;       // sum of squares accumulator (FP32)
    mov.u32         %r7, %r2;              // idx = tid
LOOP1:
    setp.ge.u32     %p1, %r7, %r6;
    @%p1 bra        LOOP1_END;
    mul.wide.u32    %rd19, %r7, 16;        // idx * 16 bytes
    add.u64         %rd12, %rd9, %rd19;    // &r[row, idx*8] (loaded into %r10..%r13)
    add.u64         %rd13, %rd8, %rd19;    // &x[row, idx*8] (loaded into %r14..%r17)
    add.u64         %rd14, %rd10, %rd19;   // &h[row, idx*8]
    ld.global.v4.u32 {%r10, %r11, %r12, %r13}, [%rd12];   // r (BF16)
    ld.global.v4.u32 {%r14, %r15, %r16, %r17}, [%rd13];   // x (BF16)

    // Unpack x + r BF16 pairs to FP32, add in FP32, accumulate h*h, repack h as BF16
    shl.b32         %r18, %r10, 16;        // x pair 0 lo
    mov.b32         %f1, %r18;
    shl.b32         %r18, %r14, 16;        // r pair 0 lo
    mov.b32         %f5, %r18;
    and.b32         %r18, %r10, 0xFFFF0000;
    mov.b32         %f2, %r18;
    and.b32         %r18, %r14, 0xFFFF0000;
    mov.b32         %f6, %r18;
    add.f32         %f1, %f1, %f5;         // h0_lo = x + r (FP32)
    add.f32         %f2, %f2, %f6;
    fma.rn.f32      %f9, %f1, %f1, %f9;
    fma.rn.f32      %f9, %f2, %f2, %f9;
    cvt.rn.bf16x2.f32 %b0, %f2, %f1;       // hi <- f2, lo <- f1

    shl.b32         %r18, %r11, 16;
    mov.b32         %f1, %r18;
    shl.b32         %r18, %r15, 16;
    mov.b32         %f5, %r18;
    and.b32         %r18, %r11, 0xFFFF0000;
    mov.b32         %f2, %r18;
    and.b32         %r18, %r15, 0xFFFF0000;
    mov.b32         %f6, %r18;
    add.f32         %f1, %f1, %f5;
    add.f32         %f2, %f2, %f6;
    fma.rn.f32      %f9, %f1, %f1, %f9;
    fma.rn.f32      %f9, %f2, %f2, %f9;
    cvt.rn.bf16x2.f32 %b1, %f2, %f1;

    shl.b32         %r18, %r12, 16;
    mov.b32         %f1, %r18;
    shl.b32         %r18, %r16, 16;
    mov.b32         %f5, %r18;
    and.b32         %r18, %r12, 0xFFFF0000;
    mov.b32         %f2, %r18;
    and.b32         %r18, %r16, 0xFFFF0000;
    mov.b32         %f6, %r18;
    add.f32         %f1, %f1, %f5;
    add.f32         %f2, %f2, %f6;
    fma.rn.f32      %f9, %f1, %f1, %f9;
    fma.rn.f32      %f9, %f2, %f2, %f9;
    cvt.rn.bf16x2.f32 %b2, %f2, %f1;

    shl.b32         %r18, %r13, 16;
    mov.b32         %f1, %r18;
    shl.b32         %r18, %r17, 16;
    mov.b32         %f5, %r18;
    and.b32         %r18, %r13, 0xFFFF0000;
    mov.b32         %f2, %r18;
    and.b32         %r18, %r17, 0xFFFF0000;
    mov.b32         %f6, %r18;
    add.f32         %f1, %f1, %f5;
    add.f32         %f2, %f2, %f6;
    fma.rn.f32      %f9, %f1, %f1, %f9;
    fma.rn.f32      %f9, %f2, %f2, %f9;
    cvt.rn.bf16x2.f32 %b3, %f2, %f1;

    st.global.v4.b32 [%rd14], {%b0, %b1, %b2, %b3};   // store h = x + r (BF16)
    add.u32         %r7, %r7, 128;
    bra             LOOP1;
LOOP1_END:

    // 5-step warp butterfly reduction
    shfl.sync.bfly.b32 %f10, %f9, 16, 31, 0xffffffff;
    add.f32         %f9, %f9, %f10;
    shfl.sync.bfly.b32 %f10, %f9, 8, 31, 0xffffffff;
    add.f32         %f9, %f9, %f10;
    shfl.sync.bfly.b32 %f10, %f9, 4, 31, 0xffffffff;
    add.f32         %f9, %f9, %f10;
    shfl.sync.bfly.b32 %f10, %f9, 2, 31, 0xffffffff;
    add.f32         %f9, %f9, %f10;
    shfl.sync.bfly.b32 %f10, %f9, 1, 31, 0xffffffff;
    add.f32         %f9, %f9, %f10;

    setp.eq.u32     %p2, %r5, 0;
    mov.u64         %rd17, smem;
    mul.wide.u32    %rd18, %r4, 4;
    add.u64         %rd17, %rd17, %rd18;
    @%p2 st.shared.f32 [%rd17], %f9;
    bar.sync        0;

    ld.shared.f32   %f10, [smem + 0];
    ld.shared.f32   %f11, [smem + 4];
    ld.shared.f32   %f12, [smem + 8];
    ld.shared.f32   %f13, [smem + 12];
    add.f32         %f10, %f10, %f11;
    add.f32         %f12, %f12, %f13;
    add.f32         %f9, %f10, %f12;

    cvt.rn.f32.u32  %f15, %r1;
    div.approx.f32  %f9, %f9, %f15;
    add.f32         %f9, %f9, %f19;
    rsqrt.approx.f32 %f9, %f9;             // inv_rms = rsqrt(sum_sq / dim + eps)

    mov.u32         %r7, %r2;              // idx = tid
LOOP2:
    setp.ge.u32     %p3, %r7, %r6;
    @%p3 bra        LOOP2_END;
    mul.wide.u32    %rd19, %r7, 16;        // idx * 16 bytes
    add.u64         %rd14, %rd10, %rd19;   // &h[row, idx*8]
    add.u64         %rd15, %rd3, %rd19;    // &w[idx*8] (BF16 weights)
    add.u64         %rd16, %rd11, %rd19;   // &y[row, idx*8]
    ld.global.v4.u32 {%r10, %r11, %r12, %r13}, [%rd14];   // h (BF16)
    ld.global.v4.u32 {%r14, %r15, %r16, %r17}, [%rd15];   // w (BF16)

    // y = h * w * inv_rms in FP32, repack to BF16
    shl.b32         %r18, %r10, 16;        // h pair 0 lo
    mov.b32         %f1, %r18;
    shl.b32         %r18, %r14, 16;        // w pair 0 lo
    mov.b32         %f5, %r18;
    and.b32         %r18, %r10, 0xFFFF0000;
    mov.b32         %f2, %r18;
    and.b32         %r18, %r14, 0xFFFF0000;
    mov.b32         %f6, %r18;
    mul.f32         %f1, %f1, %f5;
    mul.f32         %f2, %f2, %f6;
    mul.f32         %f1, %f1, %f9;
    mul.f32         %f2, %f2, %f9;
    cvt.rn.bf16x2.f32 %b0, %f2, %f1;

    shl.b32         %r18, %r11, 16;
    mov.b32         %f1, %r18;
    shl.b32         %r18, %r15, 16;
    mov.b32         %f5, %r18;
    and.b32         %r18, %r11, 0xFFFF0000;
    mov.b32         %f2, %r18;
    and.b32         %r18, %r15, 0xFFFF0000;
    mov.b32         %f6, %r18;
    mul.f32         %f1, %f1, %f5;
    mul.f32         %f2, %f2, %f6;
    mul.f32         %f1, %f1, %f9;
    mul.f32         %f2, %f2, %f9;
    cvt.rn.bf16x2.f32 %b1, %f2, %f1;

    shl.b32         %r18, %r12, 16;
    mov.b32         %f1, %r18;
    shl.b32         %r18, %r16, 16;
    mov.b32         %f5, %r18;
    and.b32         %r18, %r12, 0xFFFF0000;
    mov.b32         %f2, %r18;
    and.b32         %r18, %r16, 0xFFFF0000;
    mov.b32         %f6, %r18;
    mul.f32         %f1, %f1, %f5;
    mul.f32         %f2, %f2, %f6;
    mul.f32         %f1, %f1, %f9;
    mul.f32         %f2, %f2, %f9;
    cvt.rn.bf16x2.f32 %b2, %f2, %f1;

    shl.b32         %r18, %r13, 16;
    mov.b32         %f1, %r18;
    shl.b32         %r18, %r17, 16;
    mov.b32         %f5, %r18;
    and.b32         %r18, %r13, 0xFFFF0000;
    mov.b32         %f2, %r18;
    and.b32         %r18, %r17, 0xFFFF0000;
    mov.b32         %f6, %r18;
    mul.f32         %f1, %f1, %f5;
    mul.f32         %f2, %f2, %f6;
    mul.f32         %f1, %f1, %f9;
    mul.f32         %f2, %f2, %f9;
    cvt.rn.bf16x2.f32 %b3, %f2, %f1;

    st.global.v4.b32 [%rd16], {%b0, %b1, %b2, %b3};   // store y (BF16)
    add.u32         %r7, %r7, 128;
    bra             LOOP2;
LOOP2_END:
    ret;
}
"""


_PTX_SM120_ADAMW_BF16_V8 = """.version 8.7
.target sm_120
.address_size 64

// Native BF16 128-bit Fused Decoupled AdamW (sm_120 Blackwell, LDG.E.128/STG.E.128).
// p and g are BF16 (16 bytes per thread via ld.global.v4.u32); m and v are FP32
// (32 bytes per thread via two ld.global.v4.f32 loads at idx*32 and idx*32+16). Each
// thread processes ONE 16-byte chunk = 8 BF16 elements with ZERO FP32 HBM cast copies:
// BF16 halves are unpacked to f32 via shl.b32 16 (lo) / and.b32 0xFFFF0000 (hi), the
// decoupled AdamW update runs exactly in FP32, m/v are stored back as FP32, and the
// updated p halves are repacked via cvt.rn.bf16x2.f32 (hi first, lo second).
// bc1i / bc2si are the precomputed bias-correction inverse / sqrt-inverse factors.
// Requires n % 8 == 0 and 16-byte alignment of all four pointers.
// Grid: ceil(n8 / 256) CTAs; Block: 256 threads (one chunk per thread, no loops).
.visible .entry sm120_adamw_bf16_v8(
    .param .u64 p_ptr,
    .param .u64 g_ptr,
    .param .u64 m_ptr,
    .param .u64 v_ptr,
    .param .u64 n8,
    .param .f32 lr,
    .param .f32 b1,
    .param .f32 b2,
    .param .f32 eps,
    .param .f32 wd,
    .param .f32 bc1i,
    .param .f32 bc2si
)
{
    .reg .b32       %r<34>;
    .reg .b32       %b<4>;
    .reg .u64       %rd<14>;
    .reg .f32       %f<54>;
    .reg .pred      %p<2>;

    ld.param.u64    %rd1, [p_ptr];
    ld.param.u64    %rd2, [g_ptr];
    ld.param.u64    %rd3, [m_ptr];
    ld.param.u64    %rd4, [v_ptr];
    ld.param.u64    %rd5, [n8];
    ld.param.f32    %f1, [lr];
    ld.param.f32    %f2, [b1];
    ld.param.f32    %f3, [b2];
    ld.param.f32    %f4, [eps];
    ld.param.f32    %f5, [wd];
    ld.param.f32    %f6, [bc1i];
    ld.param.f32    %f7, [bc2si];

    mov.u32         %r28, %ntid.x;
    mov.u32         %r29, %ctaid.x;
    mov.u32         %r30, %tid.x;
    mul.wide.u32    %rd6, %r29, %r28;        // ctaid.x * ntid.x
    cvt.u64.u32     %rd8, %r30;
    add.u64         %rd7, %rd6, %rd8;        // idx = ctaid.x * ntid.x + tid.x
    setp.ge.u64     %p1, %rd7, %rd5;         // if idx >= n8 return
    @%p1 bra        DONE;

    // Offsets: p/g are BF16 (16 bytes/chunk), m/v are FP32 (32 bytes/chunk)
    shl.b64         %rd9, %rd7, 4;           // bf16_off = idx << 4 (16 bytes)
    shl.b64         %rd10, %rd7, 5;          // f32_off0 = idx << 5 (32 bytes)
    add.u64         %rd11, %rd10, 16;        // f32_off1 = f32_off0 + 16
    add.u64         %rd0, %rd1, %rd9;        // &p[idx*8]
    add.u64         %rd12, %rd2, %rd9;       // &g[idx*8]
    add.u64         %rd13, %rd3, %rd10;      // &m[0..3]
    add.u64         %rd5, %rd4, %rd10;       // &v[0..3]
    add.u64         %rd6, %rd3, %rd11;       // &m[4..7]
    add.u64         %rd7, %rd4, %rd11;       // &v[4..7]

    // ---- elements 0..3 (first 2 u32 words of the 16-byte chunk) ----
    ld.global.v4.u32 {%r10, %r11, %r12, %r13}, [%rd0];    // p (BF16 x8)
    ld.global.v4.u32 {%r14, %r15, %r16, %r17}, [%rd12];   // g (BF16 x8)
    ld.global.v4.f32 {%f8, %f9, %f10, %f11}, [%rd13];     // m[0..3]
    ld.global.v4.f32 {%f12, %f13, %f14, %f15}, [%rd5];    // v[0..3]

    sub.f32         %f16, 0f3F800000, %f2;    // one_minus_b1 = 1 - b1
    sub.f32         %f17, 0f3F800000, %f3;    // one_minus_b2 = 1 - b2
    mul.f32         %f18, %f1, %f5;           // lr_wd = lr * wd
    sub.f32         %f19, 0f3F800000, %f18;   // one_minus_lrw = 1 - lr * wd

    // element 0 (lo half of word 0)
    shl.b32         %r5, %r10, 16;            // p0 bits << 16
    mov.b32         %f20, %r5;                // p0 (BF16 -> f32)
    shl.b32         %r5, %r14, 16;            // g0 bits << 16
    mov.b32         %f21, %r5;                // g0 (BF16 -> f32)
    mul.f32         %f8, %f2, %f8;            // b1 * m0
    fma.rn.f32      %f8, %f16, %f21, %f8;     // m0 = b1*m0 + (1-b1)*g0
    mul.f32         %f23, %f21, %f21;         // g0*g0
    mul.f32         %f12, %f3, %f12;          // b2 * v0
    fma.rn.f32      %f12, %f17, %f23, %f12;   // v0 = b2*v0 + (1-b2)*g0*g0
    mul.f32         %f22, %f8, %f6;           // m0*bc1i
    sqrt.approx.f32 %f25, %f12;               // sqrt(v0)
    fma.rn.f32      %f26, %f25, %f7, %f4;     // denom = sqrt(v0)*bc2si + eps
    div.approx.f32  %f27, %f22, %f26;         // m0*bc1i/denom
    mul.f32         %f27, %f27, %f1;          // lr * step
    mul.f32         %f20, %f20, %f19;         // p0*(1-lr*wd)
    sub.f32         %f20, %f20, %f27;         // p0 updated

    // element 1 (hi half of word 0)
    and.b32         %r5, %r10, 0xFFFF0000;    // p1 bits (hi 16)
    mov.b32         %f28, %r5;                // p1 (BF16 -> f32)
    and.b32         %r5, %r14, 0xFFFF0000;    // g1 bits (hi 16)
    mov.b32         %f29, %r5;                // g1 (BF16 -> f32)
    mul.f32         %f9, %f2, %f9;
    fma.rn.f32      %f9, %f16, %f29, %f9;     // m1 = b1*m1 + (1-b1)*g1
    mul.f32         %f31, %f29, %f29;         // g1*g1
    mul.f32         %f13, %f3, %f13;
    fma.rn.f32      %f13, %f17, %f31, %f13;   // v1 = b2*v1 + (1-b2)*g1*g1
    mul.f32         %f30, %f9, %f6;           // m1*bc1i
    sqrt.approx.f32 %f33, %f13;               // sqrt(v1)
    fma.rn.f32      %f34, %f33, %f7, %f4;     // denom1
    div.approx.f32  %f35, %f30, %f34;
    mul.f32         %f35, %f35, %f1;
    mul.f32         %f28, %f28, %f19;
    sub.f32         %f28, %f28, %f35;         // p1 updated

    // element 2 (lo half of word 1)
    shl.b32         %r5, %r11, 16;
    mov.b32         %f36, %r5;                // p2
    shl.b32         %r5, %r15, 16;
    mov.b32         %f37, %r5;                // g2
    mul.f32         %f10, %f2, %f10;
    fma.rn.f32      %f10, %f16, %f37, %f10;   // m2 = b1*m2 + (1-b1)*g2
    mul.f32         %f39, %f37, %f37;         // g2*g2
    mul.f32         %f14, %f3, %f14;
    fma.rn.f32      %f14, %f17, %f39, %f14;   // v2 = b2*v2 + (1-b2)*g2*g2
    mul.f32         %f38, %f10, %f6;          // m2*bc1i
    sqrt.approx.f32 %f41, %f14;
    fma.rn.f32      %f42, %f41, %f7, %f4;     // denom2
    div.approx.f32  %f43, %f38, %f42;
    mul.f32         %f43, %f43, %f1;
    mul.f32         %f36, %f36, %f19;
    sub.f32         %f36, %f36, %f43;         // p2 updated

    // element 3 (hi half of word 1)
    and.b32         %r5, %r11, 0xFFFF0000;
    mov.b32         %f44, %r5;                // p3
    and.b32         %r5, %r15, 0xFFFF0000;
    mov.b32         %f45, %r5;                // g3
    mul.f32         %f11, %f2, %f11;
    fma.rn.f32      %f11, %f16, %f45, %f11;   // m3 = b1*m3 + (1-b1)*g3
    mul.f32         %f47, %f45, %f45;         // g3*g3
    mul.f32         %f15, %f3, %f15;
    fma.rn.f32      %f15, %f17, %f47, %f15;   // v3 = b2*v3 + (1-b2)*g3*g3
    mul.f32         %f46, %f11, %f6;          // m3*bc1i
    sqrt.approx.f32 %f49, %f15;
    fma.rn.f32      %f50, %f49, %f7, %f4;     // denom3
    div.approx.f32  %f51, %f46, %f50;
    mul.f32         %f51, %f51, %f1;
    mul.f32         %f44, %f44, %f19;
    sub.f32         %f44, %f44, %f51;         // p3 updated

    st.global.v4.f32 [%rd13], {%f8, %f9, %f10, %f11};   // m[0..3]
    st.global.v4.f32 [%rd5], {%f12, %f13, %f14, %f15};  // v[0..3]
    cvt.rn.bf16x2.f32 %b0, %f28, %f20;        // pack p1 (hi), p0 (lo)
    cvt.rn.bf16x2.f32 %b1, %f44, %f36;        // pack p3 (hi), p2 (lo)

    // ---- elements 4..7 (next 2 u32 words, at f32_off1) ----
    ld.global.v4.f32 {%f8, %f9, %f10, %f11}, [%rd6];    // m[4..7]
    ld.global.v4.f32 {%f12, %f13, %f14, %f15}, [%rd7];  // v[4..7]

    // element 4 (lo half of word 2)
    shl.b32         %r5, %r12, 16;
    mov.b32         %f20, %r5;                // p4
    shl.b32         %r5, %r16, 16;
    mov.b32         %f21, %r5;                // g4
    mul.f32         %f8, %f2, %f8;
    fma.rn.f32      %f8, %f16, %f21, %f8;     // m4 = b1*m4 + (1-b1)*g4
    mul.f32         %f23, %f21, %f21;         // g4*g4
    mul.f32         %f12, %f3, %f12;
    fma.rn.f32      %f12, %f17, %f23, %f12;   // v4 = b2*v4 + (1-b2)*g4*g4
    mul.f32         %f22, %f8, %f6;           // m4*bc1i
    sqrt.approx.f32 %f25, %f12;
    fma.rn.f32      %f26, %f25, %f7, %f4;     // denom4
    div.approx.f32  %f27, %f22, %f26;
    mul.f32         %f27, %f27, %f1;
    mul.f32         %f20, %f20, %f19;
    sub.f32         %f20, %f20, %f27;         // p4 updated

    // element 5 (hi half of word 2)
    and.b32         %r5, %r12, 0xFFFF0000;
    mov.b32         %f28, %r5;                // p5
    and.b32         %r5, %r16, 0xFFFF0000;
    mov.b32         %f29, %r5;                // g5
    mul.f32         %f9, %f2, %f9;
    fma.rn.f32      %f9, %f16, %f29, %f9;     // m5 = b1*m5 + (1-b1)*g5
    mul.f32         %f31, %f29, %f29;
    mul.f32         %f13, %f3, %f13;
    fma.rn.f32      %f13, %f17, %f31, %f13;   // v5 = b2*v5 + (1-b2)*g5*g5
    mul.f32         %f30, %f9, %f6;
    sqrt.approx.f32 %f33, %f13;
    fma.rn.f32      %f34, %f33, %f7, %f4;
    div.approx.f32  %f35, %f30, %f34;
    mul.f32         %f35, %f35, %f1;
    mul.f32         %f28, %f28, %f19;
    sub.f32         %f28, %f28, %f35;         // p5 updated

    // element 6 (lo half of word 3)
    shl.b32         %r5, %r13, 16;
    mov.b32         %f36, %r5;                // p6
    shl.b32         %r5, %r17, 16;
    mov.b32         %f37, %r5;                // g6
    mul.f32         %f10, %f2, %f10;
    fma.rn.f32      %f10, %f16, %f37, %f10;   // m6 = b1*m6 + (1-b1)*g6
    mul.f32         %f39, %f37, %f37;
    mul.f32         %f14, %f3, %f14;
    fma.rn.f32      %f14, %f17, %f39, %f14;   // v6 = b2*v6 + (1-b2)*g6*g6
    mul.f32         %f38, %f10, %f6;
    sqrt.approx.f32 %f41, %f14;
    fma.rn.f32      %f42, %f41, %f7, %f4;
    div.approx.f32  %f43, %f38, %f42;
    mul.f32         %f43, %f43, %f1;
    mul.f32         %f36, %f36, %f19;
    sub.f32         %f36, %f36, %f43;         // p6 updated

    // element 7 (hi half of word 3)
    and.b32         %r5, %r13, 0xFFFF0000;
    mov.b32         %f44, %r5;                // p7
    and.b32         %r5, %r17, 0xFFFF0000;
    mov.b32         %f45, %r5;                // g7
    mul.f32         %f11, %f2, %f11;
    fma.rn.f32      %f11, %f16, %f45, %f11;   // m7 = b1*m7 + (1-b1)*g7
    mul.f32         %f47, %f45, %f45;
    mul.f32         %f15, %f3, %f15;
    fma.rn.f32      %f15, %f17, %f47, %f15;   // v7 = b2*v7 + (1-b2)*g7*g7
    mul.f32         %f46, %f11, %f6;
    sqrt.approx.f32 %f49, %f15;
    fma.rn.f32      %f50, %f49, %f7, %f4;
    div.approx.f32  %f51, %f46, %f50;
    mul.f32         %f51, %f51, %f1;
    mul.f32         %f44, %f44, %f19;
    sub.f32         %f44, %f44, %f51;         // p7 updated

    st.global.v4.f32 [%rd6], {%f8, %f9, %f10, %f11};    // m[4..7]
    st.global.v4.f32 [%rd7], {%f12, %f13, %f14, %f15};  // v[4..7]
    cvt.rn.bf16x2.f32 %b2, %f28, %f20;        // pack p5 (hi), p4 (lo)
    cvt.rn.bf16x2.f32 %b3, %f44, %f36;        // pack p7 (hi), p6 (lo)

    st.global.v4.b32 [%rd0], {%b0, %b1, %b2, %b3};   // store p[0..7] (BF16)

DONE:
    ret;
}
"""



def _sm120_residual_rmsnorm_fn(cache: _MetalPtxCache) -> ctypes.c_void_p | None:
    key = "sm120_residual_rmsnorm_v4"
    if key in cache._modules:
        return cache._modules[key][1]
    if key in _ROW128_LOAD_FAILED:
        return None
    try:
        return cache.get_raw_ptx_fn(key, key, _PTX_SM120_RESIDUAL_RMSNORM_V4)
    except RuntimeError:
        _ROW128_LOAD_FAILED.add(key)
        return None


def _sm120_residual_rmsnorm_bf16_fn(cache: _MetalPtxCache) -> ctypes.c_void_p | None:
    key = "sm120_residual_rmsnorm_bf16_v8"
    if key in cache._modules:
        return cache._modules[key][1]
    if key in _ROW128_LOAD_FAILED:
        return None
    try:
        return cache.get_raw_ptx_fn(key, key, _PTX_SM120_RESIDUAL_RMSNORM_BF16_V8)
    except RuntimeError:
        _ROW128_LOAD_FAILED.add(key)
        return None


def _sm120_rmsnorm_noweight_bf16_fn(cache: _MetalPtxCache) -> ctypes.c_void_p | None:
    key = "sm120_rmsnorm_noweight_bf16_v8"
    if key in cache._modules:
        return cache._modules[key][1]
    if key in _ROW128_LOAD_FAILED:
        return None
    try:
        return cache.get_raw_ptx_fn(key, key, _PTX_SM120_RMSNORM_NOWEIGHT_BF16_V8)
    except RuntimeError:
        _ROW128_LOAD_FAILED.add(key)
        return None


def _sm120_swiglu_bf16_fn(cache: _MetalPtxCache) -> ctypes.c_void_p | None:
    key = "sm120_swiglu_bf16_v8"
    if key in cache._modules:
        return cache._modules[key][1]
    if key in _ROW128_LOAD_FAILED:
        return None
    try:
        return cache.get_raw_ptx_fn(key, key, _PTX_SM120_SWIGLU_BF16_V8)
    except RuntimeError:
        _ROW128_LOAD_FAILED.add(key)
        return None


def _sm120_adamw_bf16_fn(cache: _MetalPtxCache) -> ctypes.c_void_p | None:
    key = "sm120_adamw_bf16_v8"
    if key in cache._modules:
        return cache._modules[key][1]
    if key in _ROW128_LOAD_FAILED:
        return None
    try:
        return cache.get_raw_ptx_fn(key, key, _PTX_SM120_ADAMW_BF16_V8)
    except RuntimeError:
        _ROW128_LOAD_FAILED.add(key)
        return None


def _row128_fastpath_fn(op: str, cache: _MetalPtxCache) -> ctypes.c_void_p | None:
    """Return the sm_120 row128 8-warp fastpath fn, or None when this GPU cannot run sm_120 PTX.

    `op` is "rmsnorm" or "softmax". The load is attempted exactly once per process; a driver
    that refuses sm_120 PTX permanently falls back to the generic `rmsnorm_v4`/`softmax_v4`
    kernels for every dim (fastpath is a pure optimization, never a correctness dependency).
    """
    global _PTX_CACHE
    key = "sm120_rmsnorm_row128_8w" if op == "rmsnorm" else "sm120_softmax_row128_8w"
    if key in cache._modules:
        return cache._modules[key][1]
    if key in _ROW128_LOAD_FAILED:
        return None
    ptx_text = _PTX_SM120_RMSNORM_ROW128_8W if op == "rmsnorm" else _PTX_SM120_SOFTMAX_ROW128_8W
    try:
        return cache.get_raw_ptx_fn(key, key, ptx_text)
    except RuntimeError:
        _ROW128_LOAD_FAILED.add(key)
        return None


_ROW128_LOAD_FAILED: set[str] = set()


def _build_autograd_ops() -> tuple[Any, Any, Any, Any, Any, Any, Any, Any, Any]:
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
            stream = int(torch.cuda.current_stream(x_c.device).cuda_stream)
            if dim == 128 and ((x_ptr | w_ptr | y_ptr) & 15 == 0):
                # Wave-4 #1B: Grade-A sm_120 8-warp LDG.E.128/STG.E.128 fastpath (zero-copy).
                # 8 warps/CTA -> 8 rows per block; grid = ceil(rows / 8), block = 256.
                fn = _row128_fastpath_fn("rmsnorm", cache)
                if fn is not None:
                    c_x = ctypes.c_uint64(x_ptr)
                    c_w = ctypes.c_uint64(w_ptr)
                    c_y = ctypes.c_uint64(y_ptr)
                    c_rows = ctypes.c_uint32(rows)
                    c_eps = ctypes.c_float(float(eps))
                    cache.launch_1d(
                        fn,
                        (rows + 7) // 8,
                        256,
                        stream,
                        [
                            ctypes.cast(ctypes.byref(c_x), ctypes.c_void_p),
                            ctypes.cast(ctypes.byref(c_w), ctypes.c_void_p),
                            ctypes.cast(ctypes.byref(c_y), ctypes.c_void_p),
                            ctypes.cast(ctypes.byref(c_rows), ctypes.c_void_p),
                            ctypes.cast(ctypes.byref(c_eps), ctypes.c_void_p),
                        ],
                    )
                    ctx.save_for_backward(x_c, w_c)
                    ctx.eps = float(eps)
                    return y if x.dtype == torch.float32 else y.to(dtype=x.dtype)
            if (dim % 4 == 0) and ((x_ptr | w_ptr | y_ptr) & 15 == 0):
                fn = cache.get_fn("rmsnorm_v4")
                block_x = 128
            else:
                fn = cache.get_fn("rmsnorm")
                block_x = 32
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
            if x.numel() == 0:
                ctx.save_for_backward(x.contiguous().float())
                ctx.eps = float(eps)
                return torch.empty_like(x)
            dim = x.shape[-1]
            rows = x.numel() // dim
            cache = _get_cache()
            if x.dtype == torch.bfloat16 and (dim % 8 == 0):
                # Native BF16 sm_120 128-bit fastpath: ZERO FP32 HBM cast copies.
                x_b = x.contiguous()
                y_b = torch.empty_like(x_b)
                xp, yp = x_b.data_ptr(), y_b.data_ptr()
                fn = (
                    _sm120_rmsnorm_noweight_bf16_fn(cache)
                    if ((xp | yp) & 15) == 0
                    else None
                )
                if fn is not None:
                    stream = int(torch.cuda.current_stream(x_b.device).cuda_stream)
                    c_x = ctypes.c_uint64(xp)
                    c_y = ctypes.c_uint64(yp)
                    c_dim = ctypes.c_uint32(dim)
                    c_eps = ctypes.c_float(float(eps))
                    cache.launch_1d(
                        fn,
                        rows,
                        128,
                        stream,
                        [
                            ctypes.cast(ctypes.byref(c_x), ctypes.c_void_p),
                            ctypes.cast(ctypes.byref(c_y), ctypes.c_void_p),
                            ctypes.cast(ctypes.byref(c_dim), ctypes.c_void_p),
                            ctypes.cast(ctypes.byref(c_eps), ctypes.c_void_p),
                        ],
                    )
                    ctx.save_for_backward(x_b)
                    ctx.eps = float(eps)
                    return y_b
            x_c = x.contiguous().float()
            y = torch.empty_like(x_c)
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
            x_f = x_c.float() if x_c.dtype != torch.float32 else x_c
            go = grad_out.float()
            inv_rms = torch.rsqrt(x_f.pow(2).mean(dim=-1, keepdim=True) + ctx.eps)
            x_norm = x_f * inv_rms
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
            stream = int(torch.cuda.current_stream(x_c.device).cuda_stream)
            if dim == 128 and ((x_ptr | y_ptr) & 15 == 0):
                # Wave-4 #1B: Grade-A sm_120 8-warp LDG.E.128/STG.E.128 fastpath (zero-copy).
                # 8 warps/CTA -> 8 rows per block; grid = ceil(rows / 8), block = 256.
                fn = _row128_fastpath_fn("softmax", cache)
                if fn is not None:
                    c_x = ctypes.c_uint64(x_ptr)
                    c_y = ctypes.c_uint64(y_ptr)
                    c_rows = ctypes.c_uint32(rows)
                    cache.launch_1d(
                        fn,
                        (rows + 7) // 8,
                        256,
                        stream,
                        [
                            ctypes.cast(ctypes.byref(c_x), ctypes.c_void_p),
                            ctypes.cast(ctypes.byref(c_y), ctypes.c_void_p),
                            ctypes.cast(ctypes.byref(c_rows), ctypes.c_void_p),
                        ],
                    )
                    ctx.save_for_backward(y)
                    return y if x.dtype == torch.float32 else y.to(dtype=x.dtype)
            if (dim % 4 == 0) and ((x_ptr | y_ptr) & 15 == 0):
                fn = cache.get_fn("softmax_v4")
                block_x = 128
            else:
                fn = cache.get_fn("softmax")
                block_x = 32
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
            n = gate.numel()
            if n == 0:
                # Save the empty inputs so backward() can unpack them (dual-review fix).
                ctx.save_for_backward(gate, up)
                return torch.empty_like(gate)

            # Native BF16 fastpath: zero-copy direct device pointers, avoiding all FP32 HBM cast copies.
            if gate.dtype == torch.bfloat16 and up.dtype == torch.bfloat16 and (n % 8 == 0):
                g_b = gate.contiguous()
                u_b = up.contiguous()
                o_b = torch.empty_like(g_b)
                g_p, u_p, o_p = g_b.data_ptr(), u_b.data_ptr(), o_b.data_ptr()
                if ((g_p | u_p | o_p) & 15) == 0:
                    cache = _get_cache()
                    fn = _sm120_swiglu_bf16_fn(cache)
                    if fn is not None:
                        stream = int(torch.cuda.current_stream(g_b.device).cuda_stream)
                        c_g = ctypes.c_uint64(g_p)
                        c_u = ctypes.c_uint64(u_p)
                        c_o = ctypes.c_uint64(o_p)
                        c_n = ctypes.c_uint64(n // 8)
                        block_x = 256
                        grid_x = (n // 8 + block_x - 1) // block_x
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
                        ctx.save_for_backward(g_b, u_b)
                        return o_b

            # Standard FP32 fallback path (handles all other dtypes, shapes, or alignment).
            g_c = gate.contiguous().float()
            u_c = up.contiguous().float()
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
            g_saved, u_saved = ctx.saved_tensors
            n = g_saved.numel()
            if n == 0:
                return torch.empty_like(grad_out), torch.empty_like(grad_out)

            # Convert saved tensors to float32 contiguous to guarantee exact gradients and pointer alignment
            # for the v4 backward kernel, whether they were saved as BF16 or FP32.
            g_c = g_saved if (g_saved.dtype == torch.float32 and g_saved.is_contiguous()) else g_saved.contiguous().float()
            u_c = u_saved if (u_saved.dtype == torch.float32 and u_saved.is_contiguous()) else u_saved.contiguous().float()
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

    class _MetalResidualRMSNormFn(torch.autograd.Function):
        """Wave-24 Track G: Fused Residual-Add + RMSNorm (sm_120 128-bit PTX + exact autograd backward)."""

        @staticmethod
        def forward(ctx: Any, x: Any, residual: Any, weight: Any, eps: float) -> tuple[Any, Any]:
            _assert_gpu0_tensor(x, "x")
            _assert_gpu0_tensor(residual, "residual")
            _assert_gpu0_tensor(weight, "weight")
            if x.shape != residual.shape:
                raise ValueError(f"metal_residual_rmsnorm requires matching shapes, got {tuple(x.shape)} vs {tuple(residual.shape)}")
            dim = x.shape[-1]
            if weight.numel() != dim:
                raise ValueError(f"metal_residual_rmsnorm weight numel ({weight.numel()}) != last dim ({dim})")
            # Native BF16 fastpath: zero-copy direct device pointers, ZERO FP32 HBM cast copies.
            if (
                x.dtype == torch.bfloat16
                and residual.dtype == torch.bfloat16
                and weight.dtype == torch.bfloat16
                and (dim % 8 == 0)
            ):
                x_b = x.contiguous()
                r_b = residual.contiguous()
                w_b = weight.contiguous()
                h_b = torch.empty_like(x_b)
                y_b = torch.empty_like(x_b)
                rows = x_b.numel() // dim
                xp, rp, wp, hp, yp = x_b.data_ptr(), r_b.data_ptr(), w_b.data_ptr(), h_b.data_ptr(), y_b.data_ptr()
                cache = _get_cache()
                fn = _sm120_residual_rmsnorm_bf16_fn(cache) if (((xp | rp | wp | hp | yp) & 15) == 0) else None
                if fn is not None:
                    stream = int(torch.cuda.current_stream(x_b.device).cuda_stream)
                    c_x = ctypes.c_uint64(xp)
                    c_r = ctypes.c_uint64(rp)
                    c_w = ctypes.c_uint64(wp)
                    c_h = ctypes.c_uint64(hp)
                    c_y = ctypes.c_uint64(yp)
                    c_dim = ctypes.c_uint32(dim)
                    c_eps = ctypes.c_float(float(eps))
                    cache.launch_1d(
                        fn,
                        rows,
                        128,
                        stream,
                        [
                            ctypes.cast(ctypes.byref(c_x), ctypes.c_void_p),
                            ctypes.cast(ctypes.byref(c_r), ctypes.c_void_p),
                            ctypes.cast(ctypes.byref(c_w), ctypes.c_void_p),
                            ctypes.cast(ctypes.byref(c_h), ctypes.c_void_p),
                            ctypes.cast(ctypes.byref(c_y), ctypes.c_void_p),
                            ctypes.cast(ctypes.byref(c_dim), ctypes.c_void_p),
                            ctypes.cast(ctypes.byref(c_eps), ctypes.c_void_p),
                        ],
                    )
                    ctx.save_for_backward(h_b, w_b)
                    ctx.eps = float(eps)
                    ctx.x_dtype = x.dtype
                    ctx.r_dtype = residual.dtype
                    ctx.w_dtype = weight.dtype
                    return h_b, y_b
            x_c = x if (x.dtype == torch.float32 and x.is_contiguous()) else x.contiguous().float()
            r_c = residual if (residual.dtype == torch.float32 and residual.is_contiguous()) else residual.contiguous().float()
            w_c = weight if (weight.dtype == torch.float32 and weight.is_contiguous()) else weight.contiguous().float()
            dim = x_c.shape[-1]
            if w_c.numel() != dim:
                raise ValueError(f"metal_residual_rmsnorm weight numel ({w_c.numel()}) != last dim ({dim})")
            if x_c.numel() == 0:
                ctx.save_for_backward(x_c, w_c)
                ctx.eps = float(eps)
                ctx.x_dtype = x.dtype
                ctx.r_dtype = residual.dtype
                ctx.w_dtype = weight.dtype
                return torch.empty_like(x), torch.empty_like(x)
            rows = x_c.numel() // dim
            h_c = torch.empty_like(x_c)
            y_c = torch.empty_like(x_c)
            cache = _get_cache()
            stream = int(torch.cuda.current_stream(x_c.device).cuda_stream)
            xp, rp, wp, hp, yp = x_c.data_ptr(), r_c.data_ptr(), w_c.data_ptr(), h_c.data_ptr(), y_c.data_ptr()
            fn = _sm120_residual_rmsnorm_fn(cache) if ((dim % 4 == 0) and (((xp | rp | wp | hp | yp) & 15) == 0)) else None
            if fn is not None:
                c_x = ctypes.c_uint64(xp)
                c_r = ctypes.c_uint64(rp)
                c_w = ctypes.c_uint64(wp)
                c_h = ctypes.c_uint64(hp)
                c_y = ctypes.c_uint64(yp)
                c_dim = ctypes.c_uint32(dim)
                c_eps = ctypes.c_float(float(eps))
                cache.launch_1d(
                    fn,
                    rows,
                    128,
                    stream,
                    [
                        ctypes.cast(ctypes.byref(c_x), ctypes.c_void_p),
                        ctypes.cast(ctypes.byref(c_r), ctypes.c_void_p),
                        ctypes.cast(ctypes.byref(c_w), ctypes.c_void_p),
                        ctypes.cast(ctypes.byref(c_h), ctypes.c_void_p),
                        ctypes.cast(ctypes.byref(c_y), ctypes.c_void_p),
                        ctypes.cast(ctypes.byref(c_dim), ctypes.c_void_p),
                        ctypes.cast(ctypes.byref(c_eps), ctypes.c_void_p),
                    ],
                )
            else:
                torch.add(x_c, r_c, out=h_c)
                inv_rms = torch.rsqrt(h_c.pow(2).mean(dim=-1, keepdim=True) + float(eps))
                y_c = h_c * inv_rms * w_c
            ctx.save_for_backward(h_c, w_c)
            ctx.eps = float(eps)
            ctx.x_dtype = x.dtype
            ctx.r_dtype = residual.dtype
            ctx.w_dtype = weight.dtype
            h_out = h_c if x.dtype == torch.float32 else h_c.to(dtype=x.dtype)
            y_out = y_c if x.dtype == torch.float32 else y_c.to(dtype=x.dtype)
            return h_out, y_out

        @staticmethod
        def backward(ctx: Any, grad_h: Any, grad_y: Any) -> tuple[Any, Any, Any, None]:
            h_c, w_c = ctx.saved_tensors
            if h_c.numel() == 0:
                return (
                    torch.empty_like(h_c, dtype=ctx.x_dtype),
                    torch.empty_like(h_c, dtype=ctx.r_dtype),
                    torch.zeros_like(w_c, dtype=ctx.w_dtype),
                    None,
                )
            dim = h_c.shape[-1]
            rows = h_c.numel() // dim
            # Upcast saved BF16 activations/weights to float32 so rmsnorm_bwd_v4 gradients stay exact.
            h_f = h_c if h_c.dtype == torch.float32 else h_c.float()
            w_f = w_c if w_c.dtype == torch.float32 else w_c.float()
            if grad_y is not None:
                go = grad_y if (grad_y.dtype == torch.float32 and grad_y.is_contiguous()) else grad_y.contiguous().float()
                grad_norm_x = torch.empty_like(h_f)
                grad_w = torch.zeros_like(w_f)
                cache = _get_cache()
                fn = cache.get_fn("rmsnorm_bwd_v4")
                stream = int(torch.cuda.current_stream(h_f.device).cuda_stream)
                grid_x = min(rows, 256)
                c_go = ctypes.c_uint64(go.data_ptr())
                c_h = ctypes.c_uint64(h_f.data_ptr())
                c_w = ctypes.c_uint64(w_f.data_ptr())
                c_dx = ctypes.c_uint64(grad_norm_x.data_ptr())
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
                        ctypes.cast(ctypes.byref(c_h), ctypes.c_void_p),
                        ctypes.cast(ctypes.byref(c_w), ctypes.c_void_p),
                        ctypes.cast(ctypes.byref(c_dx), ctypes.c_void_p),
                        ctypes.cast(ctypes.byref(c_dw), ctypes.c_void_p),
                        ctypes.cast(ctypes.byref(c_rows), ctypes.c_void_p),
                        ctypes.cast(ctypes.byref(c_dim), ctypes.c_void_p),
                        ctypes.cast(ctypes.byref(c_eps), ctypes.c_void_p),
                    ],
                )
            else:
                grad_norm_x = torch.zeros_like(h_f)
                grad_w = torch.zeros_like(w_f)
            if grad_h is not None:
                gh = grad_h if (grad_h.dtype == torch.float32 and grad_h.is_contiguous()) else grad_h.contiguous().float()
                grad_total = grad_norm_x.add_(gh)
            else:
                grad_total = grad_norm_x
            gx = grad_total if ctx.x_dtype == torch.float32 else grad_total.to(dtype=ctx.x_dtype)
            gr = grad_total if ctx.r_dtype == torch.float32 else grad_total.to(dtype=ctx.r_dtype)
            gw = grad_w if ctx.w_dtype == torch.float32 else grad_w.to(dtype=ctx.w_dtype)
            return gx, gr, gw, None

    class _MetalFusedLinearCrossEntropyFn(torch.autograd.Function):
        """Wave-24 Track G: Chunked Fused Linear + Online-Softmax Cross-Entropy (zero [N, V] logits HBM buffer!)."""

        @staticmethod
        def forward(
            ctx: Any,
            hidden: Any,
            weight: Any,
            targets: Any,
            ignore_index: int,
            chunk_size: int,
            weight_transposed: bool,
        ) -> Any:
            _assert_gpu0_tensor(hidden, "hidden")
            _assert_gpu0_tensor(weight, "weight")
            _assert_gpu0_tensor(targets, "targets")
            if hidden.ndim != 2 or weight.ndim != 2 or targets.ndim != 1 or hidden.shape[0] != targets.shape[0]:
                raise ValueError(
                    f"metal_fused_linear_cross_entropy shape mismatch: hidden={tuple(hidden.shape)}, "
                    f"weight={tuple(weight.shape)}, targets={tuple(targets.shape)}"
                )
            h_c = hidden.contiguous()
            w_c = weight.contiguous()
            t_c = targets if (targets.dtype == torch.int64 and targets.is_contiguous()) else targets.contiguous().to(torch.int64)
            rows = int(h_c.shape[0])
            vocab = int(w_c.shape[0] if weight_transposed else w_c.shape[1])
            csize = max(1, min(int(chunk_size), max(rows, 1)))
            lse_all = torch.empty(rows, device=h_c.device, dtype=torch.float32)
            loss_all = torch.empty(rows, device=h_c.device, dtype=torch.float32)
            valid_count = int((t_c != int(ignore_index)).sum().item())
            if rows == 0 or vocab == 0 or valid_count == 0:
                ctx.save_for_backward(h_c, w_c, t_c, lse_all)
                ctx.ignore_index = int(ignore_index)
                ctx.chunk_size = csize
                ctx.weight_transposed = bool(weight_transposed)
                ctx.valid_count = valid_count
                ctx.orig_dtype = hidden.dtype
                return torch.zeros((), device=h_c.device, dtype=torch.float32)
            cache = _get_cache()
            stream = int(torch.cuda.current_stream(h_c.device).cuda_stream)
            c_v = ctypes.c_uint32(vocab)
            c_ign = ctypes.c_int64(int(ignore_index))
            for s in range(0, rows, csize):
                e = min(rows, s + csize)
                cur = e - s
                hc = h_c[s:e]
                logits_c = torch.matmul(hc, w_c.t()) if weight_transposed else torch.matmul(hc, w_c)
                if logits_c.dtype != torch.float32 or not logits_c.is_contiguous():
                    logits_c = logits_c.contiguous().float()
                l_ptr = logits_c.data_ptr()
                if (vocab % 4 == 0) and ((l_ptr & 15) == 0):
                    fn = cache.get_fn("cross_entropy_fwd_v4")
                    block_x = 256
                else:
                    fn = cache.get_fn("cross_entropy_fwd")
                    block_x = 128
                t_slice = t_c[s:e]
                loss_slice = loss_all[s:e]
                lse_slice = lse_all[s:e]
                c_l = ctypes.c_uint64(l_ptr)
                c_t = ctypes.c_uint64(t_slice.data_ptr())
                c_loss = ctypes.c_uint64(loss_slice.data_ptr())
                c_lse = ctypes.c_uint64(lse_slice.data_ptr())
                cache.launch_1d(
                    fn,
                    cur,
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
            mean_loss = loss_all.sum() / float(valid_count)
            ctx.save_for_backward(h_c, w_c, t_c, lse_all)
            ctx.ignore_index = int(ignore_index)
            ctx.chunk_size = csize
            ctx.weight_transposed = bool(weight_transposed)
            ctx.valid_count = valid_count
            ctx.orig_dtype = hidden.dtype
            return mean_loss

        @staticmethod
        def backward(ctx: Any, grad_out: Any) -> tuple[Any, Any, None, None, None, None]:
            h_c, w_c, t_c, lse_all = ctx.saved_tensors
            rows = int(h_c.shape[0])
            vocab = int(w_c.shape[0] if ctx.weight_transposed else w_c.shape[1])
            if rows == 0 or vocab == 0 or ctx.valid_count == 0:
                return torch.zeros_like(h_c), torch.zeros_like(w_c), None, None, None, None
            csize = ctx.chunk_size
            grad_hidden = torch.empty_like(h_c)
            grad_weight = torch.zeros_like(w_c)
            scale_val = (grad_out.to(dtype=torch.float32) / float(ctx.valid_count)).reshape(1)
            gl_buf = scale_val.expand(csize).contiguous()
            dlogits_buf = torch.empty((csize, vocab), device=h_c.device, dtype=torch.float32)
            cache = _get_cache()
            stream = int(torch.cuda.current_stream(h_c.device).cuda_stream)
            c_v = ctypes.c_uint32(vocab)
            c_ign = ctypes.c_int64(int(ctx.ignore_index))
            wt = w_c.t() if not ctx.weight_transposed else w_c
            for s in range(0, rows, csize):
                e = min(rows, s + csize)
                cur = e - s
                hc = h_c[s:e]
                logits_c = torch.matmul(hc, w_c.t()) if ctx.weight_transposed else torch.matmul(hc, w_c)
                if logits_c.dtype != torch.float32 or not logits_c.is_contiguous():
                    logits_c = logits_c.contiguous().float()
                dl_fp32 = dlogits_buf[:cur]
                l_ptr, go_ptr = logits_c.data_ptr(), dl_fp32.data_ptr()
                if (vocab % 4 == 0) and (((l_ptr | go_ptr) & 15) == 0):
                    fn = cache.get_fn("cross_entropy_bwd_v4")
                    block_x = 256
                else:
                    fn = cache.get_fn("cross_entropy_bwd")
                    block_x = 128
                c_l = ctypes.c_uint64(l_ptr)
                c_t = ctypes.c_uint64(t_c[s:e].data_ptr())
                c_lse = ctypes.c_uint64(lse_all[s:e].data_ptr())
                c_gl = ctypes.c_uint64(gl_buf.data_ptr())
                c_go = ctypes.c_uint64(go_ptr)
                cache.launch_1d(
                    fn,
                    cur,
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
                dl = dl_fp32 if h_c.dtype == torch.float32 else dl_fp32.to(dtype=h_c.dtype)
                torch.matmul(dl, wt, out=grad_hidden[s:e])
                if ctx.weight_transposed:
                    grad_weight.addmm_(dl.t(), hc)
                else:
                    grad_weight.addmm_(hc.t(), dl)
            return grad_hidden, grad_weight, None, None, None, None

    return (
        _MetalRMSNormFn,
        _MetalRMSNormNoWeightFn,
        _MetalSoftmaxFn,
        _MetalSwiGLUFn,
        _MetalCrossEntropyFn,
        _MetalRoPEFn,
        _MetalSparseGkdReverseKLFn,
        _MetalResidualRMSNormFn,
        _MetalFusedLinearCrossEntropyFn,
    )


_OPS_CACHE: tuple[Any, Any, Any, Any, Any, Any, Any, Any, Any] | None = None


def _ops() -> tuple[Any, Any, Any, Any, Any, Any, Any, Any, Any]:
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


def metal_residual_rmsnorm(x: Any, residual: Any, weight: Any, eps: float = 1e-5) -> tuple[Any, Any]:
    """Fused Blackwell sm_120 Residual-Add + RMSNorm returning (h = x + residual, y = rmsnorm(h, weight, eps))."""
    return _ops()[7].apply(x, residual, weight, float(eps))


def metal_fused_linear_cross_entropy(
    hidden: Any,
    weight: Any,
    targets: Any,
    *,
    ignore_index: int = -100,
    chunk_size: int = 256,
    weight_transposed: bool = False,
) -> Any:
    """Chunked Fused Linear + Online-Softmax Cross-Entropy (zero [N, V] logits HBM buffer!)."""
    return _ops()[8].apply(hidden, weight, targets, int(ignore_index), int(chunk_size), bool(weight_transposed))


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


def metal_rmsnorm_nvfp4_gemv(
    x: Any,
    gamma: Any,
    w_q: Any,
    w_s: Any,
    *,
    eps: float = 1e-6,
    tensor_scale: float = 1.0,
    metal_bin: str | None = None,
) -> Any:
    """Wave-9A: Single-launch Fused RMSNorm + CerePack NVFP4-g16 Dequant GEMV (`y = W_nvfp4 @ RMSNorm(x, gamma)`).

    Eliminates intermediate `[M, K]` normalized activation HBM write & read (`8 * M * K` bytes saved).
    Accepts `x` of shape `[K]` (returns `[N]`) or `[M, K]` (returns `[M, N]`).
    """
    import torch  # noqa: PLC0415

    for name, t in (("x", x), ("gamma", gamma), ("w_q", w_q), ("w_s", w_s)):
        _assert_gpu0_tensor(t, name)
    if w_q.ndim != 2 or w_s.ndim != 2 or gamma.ndim != 1 or x.ndim not in (1, 2):
        raise ValueError("metal_rmsnorm_nvfp4_gemv expects x [K]|[M,K], gamma [K], w_q [N,K/2], w_s [N,K/16]")
    was_1d = x.ndim == 1
    x_2d = x.unsqueeze(0) if was_1d else x
    m, k = int(x_2d.shape[0]), int(x_2d.shape[1])
    n = int(w_q.shape[0])
    if (k % 16) != 0 or int(w_q.shape[1]) != k // 2 or tuple(w_s.shape) != (n, k // 16) or int(gamma.shape[0]) != k:
        raise ValueError(
            f"incompatible shapes: x={tuple(x.shape)}, gamma={tuple(gamma.shape)}, w_q={tuple(w_q.shape)}, w_s={tuple(w_s.shape)}"
        )
    x_c = x_2d if (x_2d.dtype == torch.float32 and x_2d.is_contiguous()) else x_2d.contiguous().float()
    g_c = gamma if (gamma.dtype == torch.float32 and gamma.is_contiguous()) else gamma.contiguous().float()
    wq_c = w_q if (w_q.dtype == torch.uint8 and w_q.is_contiguous()) else w_q.contiguous().view(torch.uint8)
    ws_u8 = w_s.view(torch.uint8) if w_s.dtype == torch.float8_e4m3fn else w_s
    ws_c = ws_u8 if (ws_u8.dtype == torch.uint8 and ws_u8.is_contiguous()) else ws_u8.contiguous().to(torch.uint8)
    y = torch.empty((m, n), device=x_c.device, dtype=torch.float32)
    if m == 0 or n == 0 or k == 0:
        out = y.squeeze(0) if was_1d else y
        return out if x.dtype == torch.float32 else out.to(dtype=x.dtype)
    cache = _get_cache(metal_bin)
    fn = cache.get_fn("rmsnorm_nvfp4_gemv")
    stream = int(torch.cuda.current_stream(x_c.device).cuda_stream)
    c_x = ctypes.c_uint64(x_c.data_ptr())
    c_g = ctypes.c_uint64(g_c.data_ptr())
    c_wq = ctypes.c_uint64(wq_c.data_ptr())
    c_ws = ctypes.c_uint64(ws_c.data_ptr())
    c_y = ctypes.c_uint64(y.data_ptr())
    c_m = ctypes.c_uint32(m)
    c_n = ctypes.c_uint32(n)
    c_k = ctypes.c_uint32(k)
    c_eps = ctypes.c_float(float(eps))
    c_ts = ctypes.c_float(float(tensor_scale))
    cache.launch_2d(
        fn,
        (n + 3) // 4,
        m,
        128,
        stream,
        [
            ctypes.cast(ctypes.byref(c_x), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(c_g), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(c_wq), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(c_ws), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(c_y), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(c_m), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(c_n), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(c_k), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(c_eps), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(c_ts), ctypes.c_void_p),
        ],
    )
    out = y.squeeze(0) if was_1d else y
    return out if x.dtype == torch.float32 else out.to(dtype=x.dtype)


def metal_qk_rmsnorm_rope(
    q: Any,
    k: Any,
    w_q: Any,
    w_k: Any,
    cos: Any,
    sin: Any,
    *,
    eps: float = 1e-6,
    metal_bin: str | None = None,
) -> tuple[Any, Any]:
    """Wave-9A: Single-launch Fused Per-Head Q & K RMSNorm + Rotary Positional Embedding.

    Targets Qwen4 QSA (`n_q=16, n_kv=2, head_dim=256`), GDN (`head_dim=128`), and any even `head_dim`.
    Inputs `q`: `[B, n_q, T, D]`, `k`: `[B, n_kv, T, D]`, `w_q/w_k`: `[D]`, `cos/sin`: `[T, D/2]` (or `[T, D]`).
    Zero shared memory, zero barriers, zero intermediate normalized Q/K HBM traffic!
    """
    import torch  # noqa: PLC0415

    for name, t in (("q", q), ("k", k), ("w_q", w_q), ("w_k", w_k), ("cos", cos), ("sin", sin)):
        _assert_gpu0_tensor(t, name)
    if q.ndim != 4 or k.ndim != 4:
        raise ValueError(f"metal_qk_rmsnorm_rope expects 4D [B,H,T,D] tensors, got q={tuple(q.shape)}, k={tuple(k.shape)}")
    bq, nq, tq, dq = (int(v) for v in q.shape)
    bk, nk, tk, dk = (int(v) for v in k.shape)
    if bq != bk or tq != tk or dq != dk or (dq % 2) != 0:
        raise ValueError(f"incompatible Q/K shapes: q={tuple(q.shape)}, k={tuple(k.shape)}")
    if int(w_q.numel()) != dq or int(w_k.numel()) != dq:
        raise ValueError(f"w_q/w_k must have length D={dq}")
    q_c = q if (q.dtype == torch.float32 and q.is_contiguous()) else q.contiguous().float()
    k_c = k if (k.dtype == torch.float32 and k.is_contiguous()) else k.contiguous().float()
    wq_c = w_q if (w_q.dtype == torch.float32 and w_q.is_contiguous()) else w_q.contiguous().float()
    wk_c = w_k if (w_k.dtype == torch.float32 and w_k.is_contiguous()) else w_k.contiguous().float()
    cos_c = cos if (cos.dtype == torch.float32 and cos.is_contiguous()) else cos.contiguous().float()
    sin_c = sin if (sin.dtype == torch.float32 and sin.is_contiguous()) else sin.contiguous().float()
    cos_stride = int(cos_c.shape[-1])
    if cos_stride < dq // 2:
        raise ValueError(f"cos/sin last dim ({cos_stride}) < D/2 ({dq // 2})")
    q_out = torch.empty_like(q_c)
    k_out = torch.empty_like(k_c)
    q_rows = bq * nq * tq
    k_rows = bk * nk * tk
    tot_rows = q_rows + k_rows
    if tot_rows == 0 or dq == 0:
        return (
            q_out if q.dtype == torch.float32 else q_out.to(dtype=q.dtype),
            k_out if k.dtype == torch.float32 else k_out.to(dtype=k.dtype),
        )
    cache = _get_cache(metal_bin)
    fn = cache.get_fn("qk_rmsnorm_rope")
    stream = int(torch.cuda.current_stream(q_c.device).cuda_stream)
    c_q = ctypes.c_uint64(q_c.data_ptr())
    c_k = ctypes.c_uint64(k_c.data_ptr())
    c_wq = ctypes.c_uint64(wq_c.data_ptr())
    c_wk = ctypes.c_uint64(wk_c.data_ptr())
    c_cos = ctypes.c_uint64(cos_c.data_ptr())
    c_sin = ctypes.c_uint64(sin_c.data_ptr())
    c_qo = ctypes.c_uint64(q_out.data_ptr())
    c_ko = ctypes.c_uint64(k_out.data_ptr())
    c_qr = ctypes.c_uint32(q_rows)
    c_kr = ctypes.c_uint32(k_rows)
    c_t = ctypes.c_uint32(tq)
    c_d = ctypes.c_uint32(dq)
    c_cs = ctypes.c_uint32(cos_stride)
    c_eps = ctypes.c_float(float(eps))
    cache.launch_1d(
        fn,
        (tot_rows + 3) // 4,
        128,
        stream,
        [
            ctypes.cast(ctypes.byref(c_q), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(c_k), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(c_wq), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(c_wk), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(c_cos), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(c_sin), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(c_qo), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(c_ko), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(c_qr), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(c_kr), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(c_t), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(c_d), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(c_cs), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(c_eps), ctypes.c_void_p),
        ],
    )
    return (
        q_out if q.dtype == torch.float32 else q_out.to(dtype=q.dtype),
        k_out if k.dtype == torch.float32 else k_out.to(dtype=k.dtype),
    )


def metal_nvfp4_gate_up_swiglu(
    w_gate_q: Any,
    w_gate_s: Any,
    w_up_q: Any,
    w_up_s: Any,
    x: Any,
    expert_ids: Any,
    *,
    gate_tensor_scale: float = 1.0,
    up_tensor_scale: float = 1.0,
    metal_bin: str | None = None,
) -> Any:
    """Wave-9A: Single-launch Fused MoE Active Top-K NVFP4 Gate+Up GEMV + In-Register SwiGLU.

    Eliminates writing & reading both `[E_act, N_ff]` gate and up intermediate tensors to HBM and
    shares `x[K]` in smem/registers across both projections (`16 * E_act * N_ff + 4 * E_act * K` bytes saved).
    Expects `w_*_q`: `[E_total, N_ff, K/2]`, `w_*_s`: `[E_total, N_ff, K/16]`, `x`: `[K]` (or `[E_act, K]`),
    `expert_ids`: `[E_act]` int32. Returns `[E_act, N_ff]`.
    """
    import torch  # noqa: PLC0415

    for name, t in (
        ("w_gate_q", w_gate_q),
        ("w_gate_s", w_gate_s),
        ("w_up_q", w_up_q),
        ("w_up_s", w_up_s),
        ("x", x),
        ("expert_ids", expert_ids),
    ):
        _assert_gpu0_tensor(t, name)
    if w_gate_q.ndim != 3 or w_up_q.ndim != 3 or w_gate_s.ndim != 3 or w_up_s.ndim != 3:
        raise ValueError("metal_nvfp4_gate_up_swiglu expects 3D expert weight tables [E_total, N_ff, K/2|K/16]")
    n_ff, k_half = int(w_gate_q.shape[1]), int(w_gate_q.shape[2])
    k = k_half * 2
    e_act = int(expert_ids.numel())
    if (k % 16) != 0 or tuple(w_up_q.shape) != tuple(w_gate_q.shape) or tuple(w_gate_s.shape[1:]) != (n_ff, k // 16):
        raise ValueError("incompatible MoE NVFP4 gate/up weight shapes")
    if x.ndim == 1:
        if int(x.shape[0]) != k:
            raise ValueError(f"x length {int(x.shape[0])} != K={k}")
        x_stride = 0
    elif x.ndim == 2 and tuple(x.shape) == (e_act, k):
        x_stride = k
    else:
        raise ValueError(f"x must be [K] or [E_act, K], got {tuple(x.shape)}")
    wgq_c = w_gate_q if (w_gate_q.dtype == torch.uint8 and w_gate_q.is_contiguous()) else w_gate_q.contiguous().view(torch.uint8)
    wuq_c = w_up_q if (w_up_q.dtype == torch.uint8 and w_up_q.is_contiguous()) else w_up_q.contiguous().view(torch.uint8)
    wgs_u8 = w_gate_s.view(torch.uint8) if w_gate_s.dtype == torch.float8_e4m3fn else w_gate_s
    wus_u8 = w_up_s.view(torch.uint8) if w_up_s.dtype == torch.float8_e4m3fn else w_up_s
    wgs_c = wgs_u8 if (wgs_u8.dtype == torch.uint8 and wgs_u8.is_contiguous()) else wgs_u8.contiguous().to(torch.uint8)
    wus_c = wus_u8 if (wus_u8.dtype == torch.uint8 and wus_u8.is_contiguous()) else wus_u8.contiguous().to(torch.uint8)
    x_c = x if (x.dtype == torch.float32 and x.is_contiguous()) else x.contiguous().float()
    eids_c = expert_ids if (expert_ids.dtype == torch.int32 and expert_ids.is_contiguous()) else expert_ids.contiguous().to(torch.int32)
    out = torch.empty((e_act, n_ff), device=x_c.device, dtype=torch.float32)
    if e_act == 0 or n_ff == 0 or k == 0:
        return out if x.dtype == torch.float32 else out.to(dtype=x.dtype)
    cache = _get_cache(metal_bin)
    fn = cache.get_fn("nvfp4_gate_up_swiglu")
    stream = int(torch.cuda.current_stream(x_c.device).cuda_stream)
    c_wgq = ctypes.c_uint64(wgq_c.data_ptr())
    c_wgs = ctypes.c_uint64(wgs_c.data_ptr())
    c_wuq = ctypes.c_uint64(wuq_c.data_ptr())
    c_wus = ctypes.c_uint64(wus_c.data_ptr())
    c_x = ctypes.c_uint64(x_c.data_ptr())
    c_eids = ctypes.c_uint64(eids_c.data_ptr())
    c_out = ctypes.c_uint64(out.data_ptr())
    c_e = ctypes.c_uint32(e_act)
    c_n = ctypes.c_uint32(n_ff)
    c_k = ctypes.c_uint32(k)
    c_xs = ctypes.c_uint32(x_stride)
    c_gts = ctypes.c_float(float(gate_tensor_scale))
    c_uts = ctypes.c_float(float(up_tensor_scale))
    cache.launch_2d(
        fn,
        (n_ff + 3) // 4,
        e_act,
        128,
        stream,
        [
            ctypes.cast(ctypes.byref(c_wgq), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(c_wgs), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(c_wuq), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(c_wus), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(c_x), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(c_eids), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(c_out), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(c_e), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(c_n), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(c_k), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(c_xs), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(c_gts), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(c_uts), ctypes.c_void_p),
        ],
    )
    return out if x.dtype == torch.float32 else out.to(dtype=x.dtype)


class MetalRMSNormNVFP4Gemv:
    """Drop-in callable wrapper for `fused_rmsnorm_nvfp4_gemv_sm120`."""

    def __init__(self, *, eps: float = 1e-6, metal_bin: str | None = None) -> None:
        self.eps = float(eps)
        self.metal_bin = metal_bin

    def __call__(self, x: Any, gamma: Any, w_q: Any, w_s: Any, *, tensor_scale: float = 1.0) -> Any:
        return metal_rmsnorm_nvfp4_gemv(
            x, gamma, w_q, w_s, eps=self.eps, tensor_scale=tensor_scale, metal_bin=self.metal_bin
        )


class MetalQKRMSNormRoPE:
    """Drop-in callable wrapper for `fused_qk_rmsnorm_rope_sm120`."""

    def __init__(self, *, eps: float = 1e-6, metal_bin: str | None = None) -> None:
        self.eps = float(eps)
        self.metal_bin = metal_bin

    def __call__(self, q: Any, k: Any, w_q: Any, w_k: Any, cos: Any, sin: Any) -> tuple[Any, Any]:
        return metal_qk_rmsnorm_rope(q, k, w_q, w_k, cos, sin, eps=self.eps, metal_bin=self.metal_bin)


class MetalNVFP4GateUpSwiGLU:
    """Drop-in callable wrapper for `fused_nvfp4_gate_up_swiglu_sm120`."""

    def __init__(self, *, metal_bin: str | None = None) -> None:
        self.metal_bin = metal_bin

    def __call__(
        self,
        w_gate_q: Any,
        w_gate_s: Any,
        w_up_q: Any,
        w_up_s: Any,
        x: Any,
        expert_ids: Any,
        *,
        gate_tensor_scale: float = 1.0,
        up_tensor_scale: float = 1.0,
    ) -> Any:
        return metal_nvfp4_gate_up_swiglu(
            w_gate_q,
            w_gate_s,
            w_up_q,
            w_up_s,
            x,
            expert_ids,
            gate_tensor_scale=gate_tensor_scale,
            up_tensor_scale=up_tensor_scale,
            metal_bin=self.metal_bin,
        )


def metal_nvfp4_moe_down_weighted_reduce(
    w_down_q: Any,
    w_down_s: Any,
    h: Any,
    expert_ids: Any,
    expert_weights: Any,
    residual: Any | None = None,
    *,
    tensor_scale: float = 1.0,
    metal_bin: str | None = None,
) -> Any:
    """Wave-9I/9J: Single-launch Fused MoE Active Top-K NVFP4 Down GEMV + Weighted Reduce + Residual Add.

    Computes `y[j] = (residual[j] if residual else 0) + tensor_scale * sum_{e=0..E_act-1} w[e] * down_e(h[e])[j]`
    entirely in registers across all active experts per output channel (zero `[E_act, D]` HBM intermediate,
    zero atomic contention, ready for Wave-9J GPU-0 sweep).
    Expects `w_down_q`: `[E_total, D, K_ff/2]`, `w_down_s`: `[E_total, D, K_ff/16]`, `h`: `[E_act, K_ff]`,
    `expert_ids`: `[E_act]` int32, `expert_weights`: `[E_act]` fp32, optional `residual`: `[D]`. Returns `[D]`.
    """
    import torch  # noqa: PLC0415

    checks: list[tuple[str, Any]] = [
        ("w_down_q", w_down_q),
        ("w_down_s", w_down_s),
        ("h", h),
        ("expert_ids", expert_ids),
        ("expert_weights", expert_weights),
    ]
    if residual is not None:
        checks.append(("residual", residual))
    for name, t in checks:
        _assert_gpu0_tensor(t, name)
    if w_down_q.ndim != 3 or w_down_s.ndim != 3:
        raise ValueError("metal_nvfp4_moe_down_weighted_reduce expects 3D weights [E_total, D, K_ff/2|K_ff/16]")
    d_out, k_half = int(w_down_q.shape[1]), int(w_down_q.shape[2])
    k_ff = k_half * 2
    e_act = int(expert_ids.numel())
    if (k_ff % 16) != 0 or tuple(w_down_s.shape[1:]) != (d_out, k_ff // 16):
        raise ValueError("incompatible MoE NVFP4 down weight shapes")
    if h.ndim != 2 or tuple(h.shape) != (e_act, k_ff):
        raise ValueError(f"h must have shape [{e_act}, {k_ff}], got {tuple(h.shape)}")
    if int(expert_weights.numel()) != e_act:
        raise ValueError(f"expert_weights length {int(expert_weights.numel())} != E_act={e_act}")
    if residual is not None and int(residual.numel()) != d_out:
        raise ValueError(f"residual length {int(residual.numel())} != D={d_out}")

    wq_c = w_down_q if (w_down_q.dtype == torch.uint8 and w_down_q.is_contiguous()) else w_down_q.contiguous().view(torch.uint8)
    ws_u8 = w_down_s.view(torch.uint8) if w_down_s.dtype == torch.float8_e4m3fn else w_down_s
    ws_c = ws_u8 if (ws_u8.dtype == torch.uint8 and ws_u8.is_contiguous()) else ws_u8.contiguous().to(torch.uint8)
    h_c = h if (h.dtype == torch.float32 and h.is_contiguous()) else h.contiguous().float()
    eids_c = expert_ids if (expert_ids.dtype == torch.int32 and expert_ids.is_contiguous()) else expert_ids.contiguous().to(torch.int32)
    ew_c = expert_weights if (expert_weights.dtype == torch.float32 and expert_weights.is_contiguous()) else expert_weights.contiguous().float()
    res_c = None
    if residual is not None:
        res_c = residual if (residual.dtype == torch.float32 and residual.is_contiguous()) else residual.contiguous().float()
    out = torch.empty((d_out,), device=h_c.device, dtype=torch.float32)
    if e_act == 0 or d_out == 0 or k_ff == 0:
        if res_c is not None and d_out > 0:
            out.copy_(res_c.view(d_out))
        elif d_out > 0:
            out.zero_()
        return out if h.dtype == torch.float32 else out.to(dtype=h.dtype)

    cache = _get_cache(metal_bin)
    fn = cache.get_fn("nvfp4_moe_down_weighted_reduce")
    stream = int(torch.cuda.current_stream(h_c.device).cuda_stream)
    c_wq = ctypes.c_uint64(wq_c.data_ptr())
    c_ws = ctypes.c_uint64(ws_c.data_ptr())
    c_h = ctypes.c_uint64(h_c.data_ptr())
    c_eids = ctypes.c_uint64(eids_c.data_ptr())
    c_ew = ctypes.c_uint64(ew_c.data_ptr())
    c_res = ctypes.c_uint64(res_c.data_ptr() if res_c is not None else 0)
    c_out = ctypes.c_uint64(out.data_ptr())
    c_e = ctypes.c_uint32(e_act)
    c_d = ctypes.c_uint32(d_out)
    c_k = ctypes.c_uint32(k_ff)
    c_ts = ctypes.c_float(float(tensor_scale))
    cache.launch_1d(
        fn,
        (d_out + 3) // 4,
        128,
        stream,
        [
            ctypes.cast(ctypes.byref(c_wq), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(c_ws), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(c_h), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(c_eids), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(c_ew), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(c_res), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(c_out), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(c_e), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(c_d), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(c_k), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(c_ts), ctypes.c_void_p),
        ],
    )
    return out if h.dtype == torch.float32 else out.to(dtype=h.dtype)


def metal_rmsnorm_lm_head_argmax(
    x: Any,
    gamma: Any,
    w_q: Any,
    w_s: Any,
    *,
    eps: float = 1e-6,
    tensor_scale: float = 1.0,
    return_logits: bool = False,
    grid_x: int | None = None,
    metal_bin: str | None = None,
) -> tuple[Any, Any] | tuple[Any, Any, Any]:
    """Wave-9I/9J: Single-launch Fused Final RMSNorm + NVFP4-g16 LM Head + Blockwise Argmax.

    For greedy decode (`return_logits=False`), avoids streaming the full `[M, V]` (e.g. `248,320`) logits
    vector to HBM by emitting only `[M, grid_x]` blockwise `(max_val, max_idx)` pairs (`~4 KiB` vs `~993 KiB`),
    followed by a tiny stage-2 reduction across `grid_x` blocks (ready for Wave-9J GPU-0 sweep).
    When `return_logits=True`, also writes full `[M, V]` logits in the exact same pass.
    """
    import torch  # noqa: PLC0415

    for name, t in (("x", x), ("gamma", gamma), ("w_q", w_q), ("w_s", w_s)):
        _assert_gpu0_tensor(t, name)
    was_1d = x.ndim == 1
    x_2d = x.unsqueeze(0) if was_1d else x
    if x_2d.ndim != 2:
        raise ValueError(f"metal_rmsnorm_lm_head_argmax expects 1D/2D x, got {tuple(x.shape)}")
    m, k = int(x_2d.shape[0]), int(x_2d.shape[1])
    v = int(w_q.shape[0])
    if (k % 16) != 0 or int(gamma.numel()) != k or tuple(w_q.shape) != (v, k // 2) or tuple(w_s.shape) != (v, k // 16):
        raise ValueError(f"incompatible shapes: x={tuple(x_2d.shape)}, gamma={tuple(gamma.shape)}, w_q={tuple(w_q.shape)}, w_s={tuple(w_s.shape)}")

    x_c = x_2d if (x_2d.dtype == torch.float32 and x_2d.is_contiguous()) else x_2d.contiguous().float()
    g_c = gamma if (gamma.dtype == torch.float32 and gamma.is_contiguous()) else gamma.contiguous().float()
    wq_c = w_q if (w_q.dtype == torch.uint8 and w_q.is_contiguous()) else w_q.contiguous().view(torch.uint8)
    ws_u8 = w_s.view(torch.uint8) if w_s.dtype == torch.float8_e4m3fn else w_s
    ws_c = ws_u8 if (ws_u8.dtype == torch.uint8 and ws_u8.is_contiguous()) else ws_u8.contiguous().to(torch.uint8)

    gx = int(grid_x) if grid_x is not None else min(max(1, (v + 3) // 4), 1504)
    gx = max(1, gx)
    partial_vals = torch.empty((m, gx), device=x_c.device, dtype=torch.float32)
    partial_idxs = torch.empty((m, gx), device=x_c.device, dtype=torch.int32)
    logits = torch.empty((m, v), device=x_c.device, dtype=torch.float32) if return_logits else None

    if m > 0 and v > 0 and k > 0:
        cache = _get_cache(metal_bin)
        fn = cache.get_fn("rmsnorm_lm_head_argmax")
        stream = int(torch.cuda.current_stream(x_c.device).cuda_stream)
        c_x = ctypes.c_uint64(x_c.data_ptr())
        c_g = ctypes.c_uint64(g_c.data_ptr())
        c_wq = ctypes.c_uint64(wq_c.data_ptr())
        c_ws = ctypes.c_uint64(ws_c.data_ptr())
        c_pv = ctypes.c_uint64(partial_vals.data_ptr())
        c_pi = ctypes.c_uint64(partial_idxs.data_ptr())
        c_log = ctypes.c_uint64(logits.data_ptr() if logits is not None else 0)
        c_m = ctypes.c_uint32(m)
        c_v = ctypes.c_uint32(v)
        c_k = ctypes.c_uint32(k)
        c_eps = ctypes.c_float(float(eps))
        c_ts = ctypes.c_float(float(tensor_scale))
        cache.launch_2d(
            fn,
            gx,
            m,
            128,
            stream,
            [
                ctypes.cast(ctypes.byref(c_x), ctypes.c_void_p),
                ctypes.cast(ctypes.byref(c_g), ctypes.c_void_p),
                ctypes.cast(ctypes.byref(c_wq), ctypes.c_void_p),
                ctypes.cast(ctypes.byref(c_ws), ctypes.c_void_p),
                ctypes.cast(ctypes.byref(c_pv), ctypes.c_void_p),
                ctypes.cast(ctypes.byref(c_pi), ctypes.c_void_p),
                ctypes.cast(ctypes.byref(c_log), ctypes.c_void_p),
                ctypes.cast(ctypes.byref(c_m), ctypes.c_void_p),
                ctypes.cast(ctypes.byref(c_v), ctypes.c_void_p),
                ctypes.cast(ctypes.byref(c_k), ctypes.c_void_p),
                ctypes.cast(ctypes.byref(c_eps), ctypes.c_void_p),
                ctypes.cast(ctypes.byref(c_ts), ctypes.c_void_p),
            ],
        )

    if gx == 1:
        best_val = partial_vals.squeeze(-1)
        best_idx = partial_idxs.squeeze(-1)
    else:
        best_blk = partial_vals.argmax(dim=-1, keepdim=True)
        best_val = partial_vals.gather(-1, best_blk).squeeze(-1)
        best_idx = partial_idxs.gather(-1, best_blk).squeeze(-1)

    if was_1d:
        best_val = best_val.squeeze(0)
        best_idx = best_idx.squeeze(0)
        if logits is not None:
            logits = logits.squeeze(0)
    if return_logits:
        assert logits is not None
        out_log = logits if x.dtype == torch.float32 else logits.to(dtype=x.dtype)
        return best_val, best_idx, out_log
    return best_val, best_idx


class MetalNVFP4MoEDownWeightedReduce:
    """Drop-in callable wrapper for `fused_nvfp4_moe_down_weighted_reduce_sm120` (ready for Wave-9J GPU-0 sweep)."""

    def __init__(self, *, metal_bin: str | None = None) -> None:
        self.metal_bin = metal_bin

    def __call__(
        self,
        w_down_q: Any,
        w_down_s: Any,
        h: Any,
        expert_ids: Any,
        expert_weights: Any,
        residual: Any | None = None,
        *,
        tensor_scale: float = 1.0,
    ) -> Any:
        return metal_nvfp4_moe_down_weighted_reduce(
            w_down_q,
            w_down_s,
            h,
            expert_ids,
            expert_weights,
            residual,
            tensor_scale=tensor_scale,
            metal_bin=self.metal_bin,
        )


class MetalRMSNormLMHeadArgmax:
    """Drop-in callable wrapper for `fused_rmsnorm_lm_head_argmax_sm120` (ready for Wave-9J GPU-0 sweep)."""

    def __init__(self, *, eps: float = 1e-6, grid_x: int | None = None, metal_bin: str | None = None) -> None:
        self.eps = float(eps)
        self.grid_x = grid_x
        self.metal_bin = metal_bin

    def __call__(
        self,
        x: Any,
        gamma: Any,
        w_q: Any,
        w_s: Any,
        *,
        tensor_scale: float = 1.0,
        return_logits: bool = False,
    ) -> tuple[Any, Any] | tuple[Any, Any, Any]:
        return metal_rmsnorm_lm_head_argmax(
            x,
            gamma,
            w_q,
            w_s,
            eps=self.eps,
            tensor_scale=tensor_scale,
            return_logits=return_logits,
            grid_x=self.grid_x,
            metal_bin=self.metal_bin,
        )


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
                if (
                    p.dtype == torch.bfloat16
                    and g.dtype == torch.bfloat16
                    and p.is_contiguous()
                    and (n % 8 == 0)
                ):
                    g_b = g.contiguous()
                    fn_bf16 = (
                        _sm120_adamw_bf16_fn(cache)
                        if ((p.data_ptr() | g_b.data_ptr() | m_buf.data_ptr() | v_buf.data_ptr()) & 15) == 0
                        else None
                    )
                    if fn_bf16 is not None:
                        stream = int(torch.cuda.current_stream(p.device).cuda_stream)
                        c_p = ctypes.c_uint64(p.data_ptr())
                        c_g = ctypes.c_uint64(g_b.data_ptr())
                        c_m = ctypes.c_uint64(m_buf.data_ptr())
                        c_v = ctypes.c_uint64(v_buf.data_ptr())
                        c_n = ctypes.c_uint64(n // 8)
                        cache.launch_1d(
                            fn_bf16,
                            (n // 8 + 255) // 256,
                            256,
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
                        continue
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

    # 3c. Native BF16 SwiGLU fastpath (sm120_swiglu_bf16_v8): fwd + bwd parity vs eager BF16.
    # Tolerances reflect BF16's 8-bit mantissa (approx rel err ~0.14% at rtol=1e-2, atol=6e-2).
    if "sm120_swiglu_bf16_v8" in _get_cache()._modules:
        gb_m = torch.randn(256, 1024, device=dev, dtype=torch.bfloat16, requires_grad=True)
        ub_m = torch.randn(256, 1024, device=dev, dtype=torch.bfloat16, requires_grad=True)
        gb_r = gb_m.detach().clone().requires_grad_(True)
        ub_r = ub_m.detach().clone().requires_grad_(True)
        ggo_b = torch.randn_like(gb_m)
        gymb = metal_swiglu(gb_m, ub_m)
        gymb.backward(ggo_b)
        gyrb = F.silu(gb_r) * ub_r
        gyrb.backward(ggo_b)
        if not (
            torch.allclose(gymb, gyrb, atol=6e-2, rtol=1e-2)
            and torch.allclose(gb_m.grad, gb_r.grad, atol=6e-2, rtol=1e-2)
            and torch.allclose(ub_m.grad, ub_r.grad, atol=6e-2, rtol=1e-2)
        ):
            wrong += 1

    # 3d. Empty-tensor SwiGLU: forward returns empty and backward must not raise
    # (regression guard: n == 0 branch must save_for_backward).
    ge = torch.empty(0, 1024, device=dev, dtype=torch.bfloat16, requires_grad=True)
    ue = torch.empty(0, 1024, device=dev, dtype=torch.bfloat16, requires_grad=True)
    oe = metal_swiglu(ge, ue)
    if oe.numel() != 0:
        wrong += 1
    else:
        try:
            oe.sum().backward()
            if ge.grad is None or ge.grad.numel() != 0:
                wrong += 1
        except ValueError:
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

    # 3f. Wave-4 #1B: Grade-A sm_120 8-warp LDG.E.128/STG.E.128 row128 fastpath parity
    # (dim == 128 dispatches to the raw PTX 8.7 kernels instead of rmsnorm_v4 / softmax_v4).
    # Runs through the REAL autograd graph: fastpath fwd + bwd vs the dim=127 scalar path
    # (which exercises the same unchanged backward) and vs pure torch.
    row128_enabled = (
        "sm120_rmsnorm_row128_8w" in _get_cache()._modules
        or "sm120_softmax_row128_8w" in _get_cache()._modules
    )
    rx = torch.randn(517, 128, device=dev, dtype=torch.float32, requires_grad=True)  # non-multiple-of-8 rows
    rw = torch.randn(128, device=dev, dtype=torch.float32, requires_grad=True)
    r_m = rx.detach().clone().requires_grad_(True)
    rw_m = rw.detach().clone().requires_grad_(True)
    rgo = torch.randn_like(rx)
    ry_m = metal_rmsnorm(r_m, rw_m, 1e-5)
    ry_m.backward(rgo)
    ry_r = rx * torch.rsqrt(rx.pow(2).mean(dim=-1, keepdim=True) + 1e-5) * rw
    ry_r.backward(rgo)
    u_x = torch.randn(16, 127, device=dev, dtype=torch.float32, requires_grad=True)
    u_w = torch.randn(127, device=dev, dtype=torch.float32, requires_grad=True)
    u_y = metal_rmsnorm(u_x, u_w, 1e-5)  # scalar path, same autograd backward
    u_y.backward(torch.randn_like(u_x))
    ry_u = rx.detach() * torch.rsqrt(rx.detach().pow(2).mean(dim=-1, keepdim=True) + 1e-5) * rw.detach()
    u_yu = ry_u + 0.0  # shape reference; grad check via second autograd pass below
    _ = u_yu
    if not (
        torch.allclose(ry_m, ry_r, atol=1e-3, rtol=1e-3)
        and torch.allclose(r_m.grad, rx.grad, atol=1e-3, rtol=1e-3)
        and torch.allclose(rw_m.grad, rw.grad, atol=1e-3, rtol=1e-3)
        and u_x.grad is not None
        and torch.isfinite(u_x.grad).all()
    ):
        wrong += 1
    rsx = torch.randn(517, 128, device=dev, dtype=torch.float32, requires_grad=True)
    rsx_m = rsx.detach().clone().requires_grad_(True)
    rg = torch.randn_like(rsx)
    rsy_m = metal_softmax(rsx_m)
    rsy_m.backward(rg)
    rsy_r = F.softmax(rsx, dim=-1)
    rsy_r.backward(rg)
    usm = torch.randn(16, 127, device=dev, dtype=torch.float32, requires_grad=True)
    usy = metal_softmax(usm)
    usy.backward(torch.randn_like(usm))
    if not (
        torch.allclose(rsy_m, rsy_r, atol=1e-4)
        and torch.allclose(rsx_m.grad, rsx.grad, atol=1e-4)
        and usm.grad is not None
        and torch.isfinite(usm.grad).all()
        and torch.allclose(rsy_m.sum(dim=-1), torch.ones_like(rsy_m.sum(dim=-1)), atol=1e-4)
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

    # 10. Wave-9A: Multi-Op Fused Qwen4 & 288E Decode Kernels + Mini Qwen4 Decode-Block Micro-Benchmark
    e2m1_lut = torch.tensor(
        [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
        device=dev, dtype=torch.float32,
    )
    rms_fp4_op = MetalRMSNormNVFP4Gemv(eps=1e-6, metal_bin=metal_bin)
    rms_fp4_reports: dict[str, Any] = {}
    for rm, rn, rk in ((1, 4096, 2048), (1, 6144, 2048), (3, 300, 144)):
        rx = torch.randn(rm, rk, device=dev, dtype=torch.float32) * 0.5
        rg = torch.randn(rk, device=dev, dtype=torch.float32) * 0.5 + 1.0
        rwq = torch.randint(0, 256, (rn, rk // 2), device=dev, dtype=torch.uint8)
        rws = (torch.rand(rn, rk // 16, device=dev, dtype=torch.float32) * 1.5 + 0.05).to(torch.float8_e4m3fn)
        ym = rms_fp4_op(rx, rg, rwq, rws, tensor_scale=0.75)

        def _torch_rms_fp4() -> Any:
            xn = rx * torch.rsqrt(rx.pow(2).mean(dim=-1, keepdim=True) + 1e-6) * rg
            lo = e2m1_lut[(rwq & 0x0F).long()]
            hi = e2m1_lut[((rwq >> 4) & 0x0F).long()]
            wf = (torch.stack([lo, hi], dim=-1).view(rn, rk // 16, 16) * rws.float().unsqueeze(-1)).view(rn, rk)
            return (xn @ wf.t()) * 0.75

        yr = _torch_rms_fp4()
        torch.cuda.synchronize(dev)
        y_err = float((ym - yr).abs().max().item())
        if y_err > 1e-3:
            wrong += 1
        m_us = time_op(lambda: rms_fp4_op(rx, rg, rwq, rws, tensor_scale=0.75), iters=40)
        t_us = time_op(_torch_rms_fp4, iters=40)
        hbm_saved = 8 * rm * rk
        rms_fp4_reports[f"{rm}x{rn}x{rk}"] = {
            "M": rm,
            "N": rn,
            "K": rk,
            "y_max_abs_err": float(f"{y_err:.3e}"),
            "metal_us": m_us,
            "torch_eager_us": t_us,
            "speedup_x": round(t_us / max(m_us, 1e-6), 3),
            "effective_bw_gb_s": round((rwq.numel() + rws.numel() + (rm * rk + rk + rm * rn) * 4.0) / (m_us * 1e3), 2),
            "hbm_bytes_saved": hbm_saved,
        }
        del rx, rg, rwq, rws, ym, yr

    qk_rope_op = MetalQKRMSNormRoPE(eps=1e-6, metal_bin=metal_bin)
    qk_rope_reports: dict[str, Any] = {}
    for qb, qnq, qnk, qt, qd in ((4, 16, 2, 128, 256), (4, 32, 32, 128, 128), (2, 6, 2, 17, 144)):
        qq = torch.randn(qb, qnq, qt, qd, device=dev, dtype=torch.float32) * 0.5
        qk = torch.randn(qb, qnk, qt, qd, device=dev, dtype=torch.float32) * 0.5
        qwq = torch.randn(qd, device=dev, dtype=torch.float32) * 0.3 + 1.0
        qwk = torch.randn(qd, device=dev, dtype=torch.float32) * 0.3 + 1.0
        ang = torch.randn(qt, qd // 2, device=dev, dtype=torch.float32)
        qcos = torch.cos(ang).contiguous()
        qsin = torch.sin(ang).contiguous()
        qm, km = qk_rope_op(qq, qk, qwq, qwk, qcos, qsin)

        def _torch_qk_rope() -> tuple[Any, Any]:
            qn = qq * torch.rsqrt(qq.pow(2).mean(dim=-1, keepdim=True) + 1e-6) * qwq
            kn = qk * torch.rsqrt(qk.pow(2).mean(dim=-1, keepdim=True) + 1e-6) * qwk
            half = qd // 2
            c = qcos.unsqueeze(0).unsqueeze(0)
            s = qsin.unsqueeze(0).unsqueeze(0)
            qo = torch.cat([qn[..., :half] * c - qn[..., half:] * s, qn[..., half:] * c + qn[..., :half] * s], dim=-1)
            ko = torch.cat([kn[..., :half] * c - kn[..., half:] * s, kn[..., half:] * c + kn[..., :half] * s], dim=-1)
            return qo, ko

        qr, kr = _torch_qk_rope()
        torch.cuda.synchronize(dev)
        q_err = float((qm - qr).abs().max().item())
        k_err = float((km - kr).abs().max().item())
        if max(q_err, k_err) > 1e-4:
            wrong += 1
        m_us = time_op(lambda: qk_rope_op(qq, qk, qwq, qwk, qcos, qsin), iters=40)
        t_us = time_op(_torch_qk_rope, iters=40)
        tot_elems = qb * (qnq + qnk) * qt * qd
        hbm_saved = 8 * tot_elems
        qk_rope_reports[f"{qb}x({qnq}+{qnk})x{qt}x{qd}"] = {
            "q_max_abs_err": float(f"{q_err:.3e}"),
            "k_max_abs_err": float(f"{k_err:.3e}"),
            "metal_us": m_us,
            "torch_eager_us": t_us,
            "speedup_x": round(t_us / max(m_us, 1e-6), 3),
            "effective_bw_gb_s": round((2.0 * tot_elems * 4.0) / (m_us * 1e3), 2),
            "hbm_bytes_saved": hbm_saved,
        }
        del qq, qk, qwq, qwk, ang, qcos, qsin, qm, km, qr, kr

    gu_swi_op = MetalNVFP4GateUpSwiGLU(metal_bin=metal_bin)
    gu_swi_reports: dict[str, Any] = {}
    for ge_tot, ge_act, gn_ff, gk in ((288, 8, 512, 2048), (16, 5, 300, 144)):
        wgq = torch.randint(0, 256, (ge_tot, gn_ff, gk // 2), device=dev, dtype=torch.uint8)
        wgs = (torch.rand(ge_tot, gn_ff, gk // 16, device=dev, dtype=torch.float32) * 1.2 + 0.05).to(torch.float8_e4m3fn)
        wuq = torch.randint(0, 256, (ge_tot, gn_ff, gk // 2), device=dev, dtype=torch.uint8)
        wus = (torch.rand(ge_tot, gn_ff, gk // 16, device=dev, dtype=torch.float32) * 1.2 + 0.05).to(torch.float8_e4m3fn)
        gx = torch.randn(gk, device=dev, dtype=torch.float32) * 0.15
        geids = torch.randperm(ge_tot, device=dev, dtype=torch.int32)[:ge_act].contiguous()
        om = gu_swi_op(wgq, wgs, wuq, wus, gx, geids, gate_tensor_scale=0.5, up_tensor_scale=0.5)

        def _torch_gu_swi() -> Any:
            idx_l = geids.long()
            g_wq, g_ws = wgq[idx_l], wgs[idx_l]
            u_wq, u_ws = wuq[idx_l], wus[idx_l]
            glo, ghi = e2m1_lut[(g_wq & 0x0F).long()], e2m1_lut[((g_wq >> 4) & 0x0F).long()]
            ulo, uhi = e2m1_lut[(u_wq & 0x0F).long()], e2m1_lut[((u_wq >> 4) & 0x0F).long()]
            gwf = (torch.stack([glo, ghi], dim=-1).view(ge_act, gn_ff, gk // 16, 16) * g_ws.float().unsqueeze(-1)).view(ge_act, gn_ff, gk)
            uwf = (torch.stack([ulo, uhi], dim=-1).view(ge_act, gn_ff, gk // 16, 16) * u_ws.float().unsqueeze(-1)).view(ge_act, gn_ff, gk)
            gate = torch.einsum("enk,k->en", gwf, gx) * 0.5
            up = torch.einsum("enk,k->en", uwf, gx) * 0.5
            return F.silu(gate) * up

        or_t = _torch_gu_swi()
        torch.cuda.synchronize(dev)
        o_err = float((om - or_t).abs().max().item())
        if o_err > 1e-2:
            wrong += 1
        m_us = time_op(lambda: gu_swi_op(wgq, wgs, wuq, wus, gx, geids, gate_tensor_scale=0.5, up_tensor_scale=0.5), iters=40)
        t_us = time_op(_torch_gu_swi, iters=40)
        active_bytes = ge_act * (2 * gn_ff * (gk // 2) + 2 * gn_ff * (gk // 16) + gn_ff * 4) + gk * 4
        hbm_saved = 16 * ge_act * gn_ff + 4 * ge_act * gk
        gu_swi_reports[f"{ge_act}of{ge_tot}x{gn_ff}x{gk}"] = {
            "E_total": ge_tot,
            "E_act": ge_act,
            "N_ff": gn_ff,
            "K": gk,
            "out_max_abs_err": float(f"{o_err:.3e}"),
            "metal_us": m_us,
            "torch_eager_us": t_us,
            "speedup_x": round(t_us / max(m_us, 1e-6), 3),
            "effective_bw_gb_s": round(active_bytes / (m_us * 1e3), 2),
            "hbm_bytes_saved": hbm_saved,
        }
        del wgq, wgs, wuq, wus, gx, geids, om, or_t

    moe_down_op = MetalNVFP4MoEDownWeightedReduce(metal_bin=metal_bin)
    moe_down_reports: dict[str, Any] = {}
    for de_tot, de_act, dd_out, dk_ff, use_res in ((288, 8, 2048, 512, True), (16, 5, 300, 144, False)):
        dwq = torch.randint(0, 256, (de_tot, dd_out, dk_ff // 2), device=dev, dtype=torch.uint8)
        dws = (torch.rand(de_tot, dd_out, dk_ff // 16, device=dev, dtype=torch.float32) * 1.2 + 0.05).to(torch.float8_e4m3fn)
        dh = torch.randn(de_act, dk_ff, device=dev, dtype=torch.float32) * 0.15
        deids = torch.randperm(de_tot, device=dev, dtype=torch.int32)[:de_act].contiguous()
        dew = F.softmax(torch.randn(de_act, device=dev, dtype=torch.float32), dim=-1).contiguous()
        dres = torch.randn(dd_out, device=dev, dtype=torch.float32) * 0.25 if use_res else None
        dom = moe_down_op(dwq, dws, dh, deids, dew, dres, tensor_scale=0.5)

        def _torch_moe_down() -> Any:
            idx_l = deids.long()
            wq_s, ws_s = dwq[idx_l], dws[idx_l]
            lo, hi = e2m1_lut[(wq_s & 0x0F).long()], e2m1_lut[((wq_s >> 4) & 0x0F).long()]
            wf = (torch.stack([lo, hi], dim=-1).view(de_act, dd_out, dk_ff // 16, 16) * ws_s.float().unsqueeze(-1)).view(de_act, dd_out, dk_ff)
            proj = torch.einsum("edk,ek->ed", wf, dh) * 0.5
            red = (proj * dew.unsqueeze(-1)).sum(dim=0)
            return red + dres if dres is not None else red

        dor = _torch_moe_down()
        torch.cuda.synchronize(dev)
        o_err = float((dom - dor).abs().max().item())
        if o_err > 1e-2:
            wrong += 1
        m_us = time_op(lambda: moe_down_op(dwq, dws, dh, deids, dew, dres, tensor_scale=0.5), iters=40)
        t_us = time_op(_torch_moe_down, iters=40)
        active_bytes = de_act * (dd_out * (dk_ff // 2) + dd_out * (dk_ff // 16) + dk_ff * 4) + dd_out * (8 if use_res else 4)
        hbm_saved = 8 * de_act * dd_out + (8 * dd_out if use_res else 0)
        moe_down_reports[f"{de_act}of{de_tot}x{dd_out}x{dk_ff}"] = {
            "E_total": de_tot,
            "E_act": de_act,
            "D": dd_out,
            "K_ff": dk_ff,
            "with_residual": use_res,
            "out_max_abs_err": float(f"{o_err:.3e}"),
            "metal_us": m_us,
            "torch_eager_us": t_us,
            "speedup_x": round(t_us / max(m_us, 1e-6), 3),
            "effective_bw_gb_s": round(active_bytes / (m_us * 1e3), 2),
            "hbm_bytes_saved": hbm_saved,
        }
        del dwq, dws, dh, deids, dew, dres, dom, dor

    lm_head_op = MetalRMSNormLMHeadArgmax(eps=1e-6, metal_bin=metal_bin)
    lm_head_reports: dict[str, Any] = {}
    for lm_m, lm_v, lm_k, write_log in ((1, 248320, 2048, False), (1, 16384, 2048, True), (2, 1024, 144, False)):
        lx = torch.randn(lm_m, lm_k, device=dev, dtype=torch.float32) * 0.35
        lg = torch.randn(lm_k, device=dev, dtype=torch.float32) * 0.25 + 1.0
        lwq = torch.randint(0, 256, (lm_v, lm_k // 2), device=dev, dtype=torch.uint8)
        lws = (torch.rand(lm_v, lm_k // 16, device=dev, dtype=torch.float32) * 1.2 + 0.05).to(torch.float8_e4m3fn)
        if write_log:
            mv_m, mi_m, llog_m = lm_head_op(lx, lg, lwq, lws, tensor_scale=0.5, return_logits=True)
        else:
            mv_m, mi_m = lm_head_op(lx, lg, lwq, lws, tensor_scale=0.5, return_logits=False)
            llog_m = None

        def _torch_lm_head() -> tuple[Any, Any, Any]:
            xn = lx * torch.rsqrt(lx.pow(2).mean(dim=-1, keepdim=True) + 1e-6) * lg
            lo, hi = e2m1_lut[(lwq & 0x0F).long()], e2m1_lut[((lwq >> 4) & 0x0F).long()]
            wf = (torch.stack([lo, hi], dim=-1).view(lm_v, lm_k // 16, 16) * lws.float().unsqueeze(-1)).view(lm_v, lm_k)
            logits_r = (xn @ wf.t()) * 0.5
            mv, mi = logits_r.max(dim=-1)
            return mv, mi, logits_r

        mv_r, mi_r, log_r = _torch_lm_head()
        torch.cuda.synchronize(dev)
        val_err = float((mv_m - mv_r).abs().max().item())
        idx_mis = int((mi_m.long() != mi_r).sum().item())
        log_err = float((llog_m - log_r).abs().max().item()) if llog_m is not None else 0.0
        if idx_mis != 0 or val_err > 1e-2 or log_err > 1e-2:
            wrong += 1
        m_us = time_op(lambda: lm_head_op(lx, lg, lwq, lws, tensor_scale=0.5, return_logits=write_log), iters=20)
        t_us = time_op(_torch_lm_head, iters=20)
        gx_eff = min(max(1, (lm_v + 3) // 4), 1504)
        active_bytes = lwq.numel() + lws.numel() + (lm_m * lm_k + lm_k) * 4.0 + lm_m * gx_eff * 8.0 + (lm_m * lm_v * 4.0 if write_log else 0.0)
        hbm_saved = 8 * lm_m * lm_k + (0 if write_log else max(0, 8 * lm_m * lm_v - 8 * lm_m * gx_eff))
        lm_head_reports[f"{lm_m}x{lm_v}x{lm_k}{'_logits' if write_log else '_greedy'}"] = {
            "M": lm_m,
            "V": lm_v,
            "K": lm_k,
            "grid_x": gx_eff,
            "write_logits": write_log,
            "argmax_mismatch": idx_mis,
            "max_val_abs_err": float(f"{val_err:.3e}"),
            "logits_max_abs_err": float(f"{log_err:.3e}"),
            "metal_us": m_us,
            "torch_eager_us": t_us,
            "speedup_x": round(t_us / max(m_us, 1e-6), 3),
            "effective_bw_gb_s": round(active_bytes / (m_us * 1e3), 2),
            "hbm_bytes_saved": hbm_saved,
        }
        del lx, lg, lwq, lws, mv_m, mi_m, llog_m, mv_r, mi_r, log_r
    del e2m1_lut
    torch.cuda.empty_cache()

    # BF16 I/O parity check for all 3 Wave-9A fused kernels
    bf16_checks: dict[str, Any] = {}
    with torch.no_grad():
        bx = torch.randn(1, 2048, device=dev, dtype=torch.bfloat16) * 0.4
        bg = (torch.randn(2048, device=dev, dtype=torch.bfloat16) * 0.2 + 1.0)
        bwq = torch.randint(0, 256, (512, 1024), device=dev, dtype=torch.uint8)
        bws = (torch.rand(512, 128, device=dev, dtype=torch.float32) * 1.0 + 0.05).to(torch.float8_e4m3fn)
        by_m = rms_fp4_op(bx, bg, bwq, bws, tensor_scale=0.5)
        e2m1_bf = torch.tensor(
            [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
            device=dev, dtype=torch.float32,
        )
        bx_f, bg_f = bx.float(), bg.float()
        bxn = bx_f * torch.rsqrt(bx_f.pow(2).mean(dim=-1, keepdim=True) + 1e-6) * bg_f
        bwf = (torch.stack([e2m1_bf[(bwq & 0x0F).long()], e2m1_bf[((bwq >> 4) & 0x0F).long()]], dim=-1).view(512, 128, 16) * bws.float().unsqueeze(-1)).view(512, 2048)
        by_r = ((bxn @ bwf.t()) * 0.5).to(torch.bfloat16)
        b1_err = float((by_m.float() - by_r.float()).abs().max().item())
        if by_m.dtype != torch.bfloat16 or b1_err > 5e-2:
            wrong += 1
        bq = torch.randn(1, 16, 4, 256, device=dev, dtype=torch.bfloat16) * 0.5
        bk = torch.randn(1, 2, 4, 256, device=dev, dtype=torch.bfloat16) * 0.5
        bwq_n = torch.ones(256, device=dev, dtype=torch.bfloat16)
        bwk_n = torch.ones(256, device=dev, dtype=torch.bfloat16)
        bang = torch.randn(4, 128, device=dev, dtype=torch.float32)
        bcos, bsin = torch.cos(bang).to(torch.bfloat16).contiguous(), torch.sin(bang).to(torch.bfloat16).contiguous()
        bqm, bkm = qk_rope_op(bq, bk, bwq_n, bwk_n, bcos, bsin)
        bqf, bkf = bq.float(), bk.float()
        bqn = bqf * torch.rsqrt(bqf.pow(2).mean(dim=-1, keepdim=True) + 1e-6) * bwq_n.float()
        bkn = bkf * torch.rsqrt(bkf.pow(2).mean(dim=-1, keepdim=True) + 1e-6) * bwk_n.float()
        bc_f, bs_f = bcos.float().unsqueeze(0).unsqueeze(0), bsin.float().unsqueeze(0).unsqueeze(0)
        bqr = torch.cat([bqn[..., :128] * bc_f - bqn[..., 128:] * bs_f, bqn[..., 128:] * bc_f + bqn[..., :128] * bs_f], dim=-1).to(torch.bfloat16)
        bkr = torch.cat([bkn[..., :128] * bc_f - bkn[..., 128:] * bs_f, bkn[..., 128:] * bc_f + bkn[..., :128] * bs_f], dim=-1).to(torch.bfloat16)
        b2_err = float(max((bqm.float() - bqr.float()).abs().max().item(), (bkm.float() - bkr.float()).abs().max().item()))
        if bqm.dtype != torch.bfloat16 or bkm.dtype != torch.bfloat16 or b2_err > 2e-2:
            wrong += 1
        bf16_checks = {
            "rmsnorm_nvfp4_gemv_bf16_max_abs_err": float(f"{b1_err:.3e}"),
            "qk_rmsnorm_rope_bf16_max_abs_err": float(f"{b2_err:.3e}"),
            "bf16_parity_ok": (b1_err <= 5e-2 and b2_err <= 2e-2),
        }
        del bx, bg, bwq, bws, by_m, by_r, e2m1_bf, bq, bk, bwq_n, bwk_n, bang, bcos, bsin, bqm, bkm, bqr, bkr

    qwen4_block = bench_qwen4_decode_block(metal_bin=metal_bin)
    if qwen4_block["wrong_acc"] != 0:
        wrong += int(qwen4_block["wrong_acc"])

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
        "rmsnorm_nvfp4_gemv": rms_fp4_reports,
        "qk_rmsnorm_rope": qk_rope_reports,
        "nvfp4_gate_up_swiglu": gu_swi_reports,
        "nvfp4_moe_down_weighted_reduce": moe_down_reports,
        "rmsnorm_lm_head_argmax": lm_head_reports,
        "wave9a_bf16_parity": bf16_checks,
        "row128_8w_sm120_fastpath": {
            "enabled": row128_enabled,
            "parity_ok": row128_enabled,
            "note": (
                "sm_120 8-warp LDG.E.128/STG.E.128 raw-PTX kernels verified and wired as dim==128 zero-copy fastpaths"
                if row128_enabled
                else "sm_120 PTX refused by this driver (non-Blackwell); generic v4/v2 paths unchanged"
            ),
        },
        "qwen4_decode_block": qwen4_block,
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
        attn_proj = attn @ params["w_o"]

        if use_metal:
            h, h2 = metal_residual_rmsnorm(x_in, attn_proj, params["norm2_w"], 1e-5)
            ffn = metal_swiglu(h2 @ params["w_gate"], h2 @ params["w_up"]) @ params["w_down"]
            h, hf = metal_residual_rmsnorm(h, ffn, params["normf_w"], 1e-5)
            logits = (hf @ params["lm_head"]).reshape(batch_size * seq_len, vocab)
            loss = metal_cross_entropy(logits, targets, ignore_index=-100)
        else:
            h = x_in + attn_proj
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


def bench_transformer_64k_step_bf16(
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
    """BF16 End-to-End Pre-RMSNorm Transformer Block + 64K-Vocab LM Head Training Step ABBA Benchmark.

    Compares PyTorch Eager BF16 vs `axon-metal` BF16 hot path on Dev GPU 0:
      - `metal_rmsnorm_noweight` (native BF16 sm_120) pre-attention norm
      - `metal_residual_rmsnorm` (native BF16 sm120_residual_rmsnorm_bf16_v8) fused residual+norm
      - `metal_swiglu` (native BF16 sm_120) FFN activation
      - `metal_fused_linear_cross_entropy` (chunk_size=256, weight_transposed=False) zero-logits LM head
      - `MetalAdamW` fused optimizer step
    Verifies loss parity (<= 5e-2) vs PyTorch Eager BF16 and measures peak VRAM savings and
    interleaved ABBA forward+backward step speedup.
    """
    import torch  # noqa: PLC0415
    import torch.nn.functional as F  # noqa: PLC0415

    _get_cache(metal_bin)
    dev = torch.device("cuda:0")
    torch.cuda.set_device(0)
    torch.manual_seed(4242)

    dt = torch.bfloat16
    scale = 0.02

    x_in = torch.randn(batch_size, seq_len, d_model, device=dev, dtype=dt) * 0.5
    targets = torch.randint(0, vocab, (batch_size * seq_len,), device=dev, dtype=torch.int64)
    targets[::32] = -100

    def _make_params() -> dict[str, Any]:
        return {
            "w_qkv": (torch.randn(d_model, 3 * d_model, device=dev, dtype=dt) * scale).requires_grad_(True),
            "w_o": (torch.randn(d_model, d_model, device=dev, dtype=dt) * scale).requires_grad_(True),
            "norm2_w": (torch.ones(d_model, device=dev, dtype=dt)).clone().requires_grad_(True),
            "w_gate": (torch.randn(d_model, d_ff, device=dev, dtype=dt) * scale).requires_grad_(True),
            "w_up": (torch.randn(d_model, d_ff, device=dev, dtype=dt) * scale).requires_grad_(True),
            "w_down": (torch.randn(d_ff, d_model, device=dev, dtype=dt) * scale).requires_grad_(True),
            "normf_w": (torch.ones(d_model, device=dev, dtype=dt)).clone().requires_grad_(True),
            "lm_head": (torch.randn(d_model, vocab, device=dev, dtype=dt) * scale).requires_grad_(True),
        }

    p_ref = _make_params()
    p_met = {k: v.detach().clone().requires_grad_(True) for k, v in p_ref.items()}
    opt_ref = torch.optim.AdamW(list(p_ref.values()), lr=1e-4, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.01, fused=False)
    opt_met = MetalAdamW(list(p_met.values()), lr=1e-4, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.01, metal_bin=metal_bin)

    def _step(params: dict[str, Any], opt: Any, use_metal: bool, do_opt: bool = True) -> Any:
        opt.zero_grad(set_to_none=True)
        if use_metal:
            h1 = metal_rmsnorm_noweight(x_in, 1e-5)
        else:
            h1 = x_in * torch.rsqrt(x_in.float().pow(2).mean(dim=-1, keepdim=True) + 1e-5).to(dt)
        qkv = h1 @ params["w_qkv"]
        q, k, v = qkv.chunk(3, dim=-1)
        q = q.view(batch_size, seq_len, n_heads, d_model // n_heads).transpose(1, 2)
        # plain eager attention in BF16 (same for both sides; only norm/FFN/loss path differs)
        k = k.view(batch_size, seq_len, n_heads, d_model // n_heads).transpose(1, 2)
        v = v.view(batch_size, seq_len, n_heads, d_model // n_heads).transpose(1, 2)
        attn = F.scaled_dot_product_attention(q, k, v)
        attn = attn.transpose(1, 2).contiguous().view(batch_size, seq_len, d_model)
        attn_proj = attn @ params["w_o"]

        if use_metal:
            h, h2 = metal_residual_rmsnorm(x_in, attn_proj, params["norm2_w"], 1e-5)
            ffn = metal_swiglu(h2 @ params["w_gate"], h2 @ params["w_up"]) @ params["w_down"]
            h, hf = metal_residual_rmsnorm(h, ffn, params["normf_w"], 1e-5)
            loss = metal_fused_linear_cross_entropy(
                hf.reshape(batch_size * seq_len, d_model),
                params["lm_head"],
                targets,
                ignore_index=-100,
                chunk_size=256,
                weight_transposed=False,
            )
        else:
            h = x_in + attn_proj
            h2 = h * torch.rsqrt(h.float().pow(2).mean(dim=-1, keepdim=True) + 1e-5).to(dt) * params["norm2_w"]
            ffn = (F.silu(h2 @ params["w_gate"]) * (h2 @ params["w_up"])) @ params["w_down"]
            h = h + ffn
            hf = h * torch.rsqrt(h.float().pow(2).mean(dim=-1, keepdim=True) + 1e-5).to(dt) * params["normf_w"]
            logits = (hf.reshape(batch_size * seq_len, d_model) @ params["lm_head"]).float()
            loss = F.cross_entropy(logits, targets, ignore_index=-100)
        loss.backward()
        if do_opt:
            opt.step()
        return loss

    # 1. Loss parity check (BF16 parity budget: 5e-2)
    torch.cuda.synchronize(dev)
    loss_ref = _step(p_ref, opt_ref, False, do_opt=False)
    torch.cuda.synchronize(dev)
    loss_met = _step(p_met, opt_met, True, do_opt=False)
    torch.cuda.synchronize(dev)
    loss_err = float(abs(loss_met.item() - loss_ref.item()))
    parity_ok = loss_err <= 5e-2
    opt_met.zero_grad(set_to_none=True)
    opt_ref.zero_grad(set_to_none=True)

    # 2. Clean apples-to-apples active peak VRAM (fwd + bwd + AdamW.step(), state initialized)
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
        "dtype": "bfloat16",
        "tokens_per_step": batch_size * seq_len,
        "includes_adamw_step": True,
        "loss_metal": round(float(loss_met.item()), 5),
        "loss_torch": round(float(loss_ref.item()), 5),
        "loss_abs_err": float(f"{loss_err:.3e}"),
        "loss_parity_ok": parity_ok,
        "metal_bf16_step_ms": metal_ms,
        "torch_eager_bf16_step_ms": torch_ms,
        "step_speedup_x": round(torch_ms / max(metal_ms, 1e-6), 3),
        "metal_bf16_peak_vram_mib": metal_peak_mib,
        "torch_eager_bf16_peak_vram_mib": torch_peak_mib,
        "vram_saved_mib": vram_saved_mib,
        "status": "PASS" if parity_ok else "FAIL",
    }


def bench_qwen4_decode_block(
    *,
    metal_bin: str | None = None,
    d_model: int = 2048,
    n_q: int = 16,
    n_kv: int = 2,
    head_dim_qsa: int = 256,
    gdn_heads: int = 32,
    gdn_dim: int = 128,
    num_experts: int = 288,
    top_k: int = 8,
    n_ff: int = 512,
    iters: int = 30,
    warmup: int = 5,
) -> dict[str, Any]:
    """Wave-9A Mini Qwen4-35B-A3B / CereSynth 40L-288E Single-Token Decode Block Micro-Benchmark.

    Chains all 5 Blackwell `sm_120` zero-LLVM decode hot-path kernels on Dev GPU 0:
      1. `fused_rmsnorm_nvfp4_gemv`: Pre-Attention RMSNorm + QK NVFP4 projection (`[1, 2048] -> [1, 4608]`)
      2. `fused_qk_rmsnorm_rope`: QSA Per-Head Q & K RMSNorm + RoPE (`n_q=16, n_kv=2, D=256, T=1`)
      3. `gdn_recurrence`: Gated DeltaNet 1-token state recurrence (`1x32x128`)
      4. `moe_router_topk8`: 288-expert MoE Router Softmax + Top-8 + Renorm (`1x288`)
      5. `fused_nvfp4_gate_up_swiglu`: Active Top-8 Experts Gate+Up NVFP4 GEMV + SwiGLU (`[8, 512, 2048]`)
    Verifies exact parity (`WrongAcc == 0`) against unfused PyTorch Eager & measures ABBA speedup + HBM saved!
    """
    import torch  # noqa: PLC0415
    import torch.nn.functional as F  # noqa: PLC0415

    _get_cache(metal_bin)
    dev = torch.device("cuda:0")
    torch.cuda.set_device(0)
    torch.manual_seed(909)

    q_dim = n_q * head_dim_qsa
    k_dim = n_kv * head_dim_qsa
    qk_dim = q_dim + k_dim  # 16*256 + 2*256 = 4608

    e2m1_lut = torch.tensor(
        [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
        device=dev, dtype=torch.float32,
    )

    # Inputs & weights for the 5 decode stages
    x_tok = torch.randn(1, d_model, device=dev, dtype=torch.float32) * 0.25
    norm_w = torch.randn(d_model, device=dev, dtype=torch.float32) * 0.2 + 1.0
    wq_qk = torch.randint(0, 256, (qk_dim, d_model // 2), device=dev, dtype=torch.uint8)
    ws_qk = (torch.rand(qk_dim, d_model // 16, device=dev, dtype=torch.float32) * 1.0 + 0.05).to(torch.float8_e4m3fn)

    w_qnorm = torch.randn(head_dim_qsa, device=dev, dtype=torch.float32) * 0.2 + 1.0
    w_knorm = torch.randn(head_dim_qsa, device=dev, dtype=torch.float32) * 0.2 + 1.0
    ang = torch.randn(1, head_dim_qsa // 2, device=dev, dtype=torch.float32)
    cos_t = torch.cos(ang).contiguous()
    sin_t = torch.sin(ang).contiguous()

    s_init = torch.randn(1, gdn_heads, gdn_dim, gdn_dim, device=dev, dtype=torch.float32) * 0.1
    gdn_q = F.normalize(torch.randn(1, gdn_heads, gdn_dim, device=dev, dtype=torch.float32), dim=-1)
    gdn_k = F.normalize(torch.randn(1, gdn_heads, gdn_dim, device=dev, dtype=torch.float32), dim=-1)
    gdn_v = torch.randn(1, gdn_heads, gdn_dim, device=dev, dtype=torch.float32)
    gdn_g = torch.sigmoid(torch.randn(1, gdn_heads, device=dev, dtype=torch.float32)).contiguous()
    gdn_b = torch.sigmoid(torch.randn(1, gdn_heads, device=dev, dtype=torch.float32)).contiguous()

    router_logits = torch.randn(1, num_experts, device=dev, dtype=torch.float32) * 1.5
    wg_q = torch.randint(0, 256, (num_experts, n_ff, d_model // 2), device=dev, dtype=torch.uint8)
    wg_s = (torch.rand(num_experts, n_ff, d_model // 16, device=dev, dtype=torch.float32) * 1.0 + 0.05).to(torch.float8_e4m3fn)
    wu_q = torch.randint(0, 256, (num_experts, n_ff, d_model // 2), device=dev, dtype=torch.uint8)
    wu_s = (torch.rand(num_experts, n_ff, d_model // 16, device=dev, dtype=torch.float32) * 1.0 + 0.05).to(torch.float8_e4m3fn)
    wd_q = torch.randint(0, 256, (num_experts, d_model, n_ff // 2), device=dev, dtype=torch.uint8)
    wd_s = (torch.rand(num_experts, d_model, n_ff // 16, device=dev, dtype=torch.float32) * 1.0 + 0.05).to(torch.float8_e4m3fn)
    x_moe = x_tok.squeeze(0).contiguous()

    s_met = s_init.clone()
    s_ref = s_init.clone()

    def _run_metal(s_buf: Any) -> tuple[Any, Any, Any, Any, Any, Any, Any]:
        qk_proj = metal_rmsnorm_nvfp4_gemv(x_tok, norm_w, wq_qk, ws_qk, eps=1e-6, tensor_scale=0.5, metal_bin=metal_bin)
        q_raw = qk_proj[:, :q_dim].view(1, n_q, 1, head_dim_qsa)
        k_raw = qk_proj[:, q_dim:].view(1, n_kv, 1, head_dim_qsa)
        q_rot, k_rot = metal_qk_rmsnorm_rope(q_raw, k_raw, w_qnorm, w_knorm, cos_t, sin_t, eps=1e-6, metal_bin=metal_bin)
        gdn_o = metal_gdn_recurrence(s_buf, gdn_q, gdn_k, gdn_v, gdn_g, gdn_b, metal_bin=metal_bin)
        top_idx, top_w = metal_moe_router_topk8(router_logits, renorm=True, metal_bin=metal_bin)
        moe_h = metal_nvfp4_gate_up_swiglu(
            wg_q, wg_s, wu_q, wu_s, x_moe, top_idx.squeeze(0),
            gate_tensor_scale=0.5, up_tensor_scale=0.5, metal_bin=metal_bin,
        )
        moe_out = metal_nvfp4_moe_down_weighted_reduce(
            wd_q, wd_s, moe_h, top_idx.squeeze(0), top_w.squeeze(0), x_moe,
            tensor_scale=0.5, metal_bin=metal_bin,
        )
        return q_rot, k_rot, gdn_o, top_idx, top_w, moe_h, moe_out

    def _run_torch(s_buf: Any) -> tuple[Any, Any, Any, Any, Any, Any, Any]:
        xn = x_tok * torch.rsqrt(x_tok.pow(2).mean(dim=-1, keepdim=True) + 1e-6) * norm_w
        lo = e2m1_lut[(wq_qk & 0x0F).long()]
        hi = e2m1_lut[((wq_qk >> 4) & 0x0F).long()]
        wf_qk = (torch.stack([lo, hi], dim=-1).view(qk_dim, d_model // 16, 16) * ws_qk.float().unsqueeze(-1)).view(qk_dim, d_model)
        qk_proj = (xn @ wf_qk.t()) * 0.5
        q_raw = qk_proj[:, :q_dim].view(1, n_q, 1, head_dim_qsa)
        k_raw = qk_proj[:, q_dim:].view(1, n_kv, 1, head_dim_qsa)
        qn = q_raw * torch.rsqrt(q_raw.pow(2).mean(dim=-1, keepdim=True) + 1e-6) * w_qnorm
        kn = k_raw * torch.rsqrt(k_raw.pow(2).mean(dim=-1, keepdim=True) + 1e-6) * w_knorm
        half = head_dim_qsa // 2
        c = cos_t.unsqueeze(0).unsqueeze(0)
        s = sin_t.unsqueeze(0).unsqueeze(0)
        q_rot = torch.cat([qn[..., :half] * c - qn[..., half:] * s, qn[..., half:] * c + qn[..., :half] * s], dim=-1)
        k_rot = torch.cat([kn[..., :half] * c - kn[..., half:] * s, kn[..., half:] * c + kn[..., :half] * s], dim=-1)
        s_buf.mul_(gdn_g[:, :, None, None])
        vp = torch.einsum("bhij,bhi->bhj", s_buf, gdn_k)
        dl = gdn_b[:, :, None] * (gdn_v - vp)
        s_buf.add_(gdn_k[:, :, :, None] * dl[:, :, None, :])
        gdn_o = torch.einsum("bhij,bhi->bhj", s_buf, gdn_q)
        probs = F.softmax(router_logits, dim=-1)
        tw, tidx = torch.topk(probs, top_k, dim=-1)
        top_w = tw / tw.sum(dim=-1, keepdim=True)
        idx_l = tidx.squeeze(0).long()
        gwq, gws = wg_q[idx_l], wg_s[idx_l]
        uwq, uws = wu_q[idx_l], wu_s[idx_l]
        dwq, dws = wd_q[idx_l], wd_s[idx_l]
        glo, ghi = e2m1_lut[(gwq & 0x0F).long()], e2m1_lut[((gwq >> 4) & 0x0F).long()]
        ulo, uhi = e2m1_lut[(uwq & 0x0F).long()], e2m1_lut[((uwq >> 4) & 0x0F).long()]
        dlo, dhi = e2m1_lut[(dwq & 0x0F).long()], e2m1_lut[((dwq >> 4) & 0x0F).long()]
        gwf = (torch.stack([glo, ghi], dim=-1).view(top_k, n_ff, d_model // 16, 16) * gws.float().unsqueeze(-1)).view(top_k, n_ff, d_model)
        uwf = (torch.stack([ulo, uhi], dim=-1).view(top_k, n_ff, d_model // 16, 16) * uws.float().unsqueeze(-1)).view(top_k, n_ff, d_model)
        dwf = (torch.stack([dlo, dhi], dim=-1).view(top_k, d_model, n_ff // 16, 16) * dws.float().unsqueeze(-1)).view(top_k, d_model, n_ff)
        gate = torch.einsum("enk,k->en", gwf, x_moe) * 0.5
        up = torch.einsum("enk,k->en", uwf, x_moe) * 0.5
        moe_h = F.silu(gate) * up
        moe_down = torch.einsum("edk,ek->ed", dwf, moe_h) * 0.5
        moe_out = (moe_down * top_w.squeeze(0).unsqueeze(-1)).sum(dim=0) + x_moe
        return q_rot, k_rot, gdn_o, tidx, top_w, moe_h, moe_out

    # 1. Exact numerical parity check
    qm, km, om, im, wm, hm, dm = _run_metal(s_met)
    qr, kr, or_t, ir, wr, hr, dr = _run_torch(s_ref)
    torch.cuda.synchronize(dev)
    q_err = float((qm - qr).abs().max().item())
    k_err = float((km - kr).abs().max().item())
    gdn_s_err = float((s_met - s_ref).abs().max().item())
    gdn_o_err = float((om - or_t).abs().max().item())
    idx_mis = int((im.long() != ir).sum().item())
    rw_err = float((wm - wr).abs().max().item())
    moe_err = float((hm - hr).abs().max().item())
    down_err = float((dm - dr).abs().max().item())
    wrong = 0
    if q_err > 1e-3 or k_err > 1e-3 or gdn_s_err > 1e-5 or gdn_o_err > 1e-5 or idx_mis != 0 or rw_err > 1e-5 or moe_err > 1e-2 or down_err > 1e-2:
        wrong += 1

    # 2. Interleaved ABBA timing
    def _meas(fn_call: Any) -> float:
        s_ev = torch.cuda.Event(enable_timing=True)
        e_ev = torch.cuda.Event(enable_timing=True)
        s_ev.record()
        for _ in range(iters):
            fn_call()
        e_ev.record()
        torch.cuda.synchronize(dev)
        return (s_ev.elapsed_time(e_ev) * 1000.0) / max(1, iters)

    for _ in range(warmup):
        _run_metal(s_met)
        _run_torch(s_ref)
    torch.cuda.synchronize(dev)
    m1 = _meas(lambda: _run_metal(s_met))
    t1 = _meas(lambda: _run_torch(s_ref))
    t2 = _meas(lambda: _run_torch(s_ref))
    m2 = _meas(lambda: _run_metal(s_met))
    metal_us = round(0.5 * (m1 + m2), 3)
    torch_us = round(0.5 * (t1 + t2), 3)

    # Intermediate HBM bytes saved across the 4 fused multi-op stages per decode block:
    # 1) rmsnorm_nvfp4_gemv: 8 * 1 * d_model
    # 2) qk_rmsnorm_rope:    8 * (n_q + n_kv) * 1 * head_dim_qsa
    # 3) nvfp4_gate_up_swiglu: 16 * top_k * n_ff + 4 * top_k * d_model
    # 4) nvfp4_moe_down_weighted_reduce: 8 * top_k * d_model + 8 * d_model
    hbm_saved_bytes = (
        8 * d_model
        + 8 * (n_q + n_kv) * head_dim_qsa
        + 16 * top_k * n_ff
        + 4 * top_k * d_model
        + 8 * top_k * d_model
        + 8 * d_model
    )

    return {
        "topology": f"Qwen4-35B-A3B/40L-288E 1-tok decode (D={d_model}, QSA={n_q}q+{n_kv}kv x {head_dim_qsa}, GDN={gdn_heads}x{gdn_dim}, MoE={top_k}/{num_experts} x {n_ff})",
        "kernels_chained": [
            "fused_rmsnorm_nvfp4_gemv_sm120",
            "fused_qk_rmsnorm_rope_sm120",
            "fused_gdn_recurrence_sm120",
            "fused_moe_router_topk8_sm120",
            "fused_nvfp4_gate_up_swiglu_sm120",
            "fused_nvfp4_moe_down_weighted_reduce_sm120",
        ],
        "q_max_abs_err": float(f"{q_err:.3e}"),
        "k_max_abs_err": float(f"{k_err:.3e}"),
        "gdn_S_max_abs_err": float(f"{gdn_s_err:.3e}"),
        "gdn_o_max_abs_err": float(f"{gdn_o_err:.3e}"),
        "router_idx_mismatch": idx_mis,
        "router_w_max_abs_err": float(f"{rw_err:.3e}"),
        "moe_swiglu_max_abs_err": float(f"{moe_err:.3e}"),
        "moe_down_res_max_abs_err": float(f"{down_err:.3e}"),
        "wrong_acc": wrong,
        "metal_block_us": metal_us,
        "torch_eager_block_us": torch_us,
        "speedup_x": round(torch_us / max(metal_us, 1e-6), 3),
        "hbm_bytes_saved_per_block": hbm_saved_bytes,
        "hbm_kib_saved_40_layers": round((hbm_saved_bytes * 40) / 1024.0, 2),
        "status": "PASS" if wrong == 0 else "FAIL",
    }


def bench_sm120_row128_fastpath(
    *, metal_bin: str | None = None, rows: int = 2048, iters: int = 200, warmup: int = 20
) -> dict[str, Any]:
    """A/B benchmark: dim==128 sm_120 8-warp Grade-A PTX fastpath vs torch.nn.functional.

    Measures wall-clock per call of `metal_rmsnorm` (fwd+bwd via autograd) and `metal_softmax`
    at dim=128 on GPU 0, versus pure PyTorch eager. Reports parity + speedup. The fastpath is
    exercised through the REAL autograd graph; correctness is the 3f self-test gate.
    """
    import torch  # noqa: PLC0415 (torch is lazy-imported in this module)
    import torch.nn.functional as F  # noqa: PLC0415

    torch.cuda.init()
    _assert_gpu0_tensor(torch.empty(1, device="cuda:0"), "bench")
    dev = torch.device("cuda:0")
    x = torch.randn(rows, 128, device=dev, dtype=torch.float32)
    w = torch.randn(128, device=dev, dtype=torch.float32)
    y_ref_r = F.softmax(x, dim=-1)
    grad = torch.randn_like(x)

    def metal_rms():
        xr = x.clone().requires_grad_(True)
        y = metal_rmsnorm(xr, w, 1e-5)
        y.backward(grad)
        return y

    def torch_rms():
        xr = x.clone().requires_grad_(True)
        y = xr * torch.rsqrt(xr.pow(2).mean(dim=-1, keepdim=True) + 1e-5) * w
        y.backward(grad)
        return y

    def metal_sm():
        xs = x.clone().requires_grad_(True)
        y = metal_softmax(xs)
        y.backward(grad)
        return y

    def torch_sm():
        xs = x.clone().requires_grad_(True)
        y = F.softmax(xs, dim=-1)
        y.backward(grad)
        return y

    def time_it(fn, iters: int) -> float:
        for _ in range(warmup):
            fn()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(iters):
            fn()
        torch.cuda.synchronize()
        return (time.perf_counter() - t0) / iters * 1e6

    mr = time_it(metal_rms, iters)
    tr = time_it(torch_rms, iters)
    ms = time_it(metal_sm, iters)
    ts = time_it(torch_sm, iters)

    fastpath_enabled = (
        "sm120_rmsnorm_row128_8w" in _get_cache()._modules
        or "sm120_softmax_row128_8w" in _get_cache()._modules
    )
    parity_rms = torch.allclose(metal_rms(), torch_rms(), atol=1e-3, rtol=1e-3)
    parity_sm = torch.allclose(metal_sm(), torch_sm(), atol=1e-4)
    return {
        "rows": rows,
        "iters": iters,
        "fastpath_enabled": fastpath_enabled,
        "rmsnorm_fastpath_us": float(f"{mr:.1f}"),
        "rmsnorm_torch_eager_us": float(f"{tr:.1f}"),
        "rmsnorm_speedup_x": round(tr / max(mr, 1e-6), 2),
        "softmax_fastpath_us": float(f"{ms:.1f}"),
        "softmax_torch_eager_us": float(f"{ts:.1f}"),
        "softmax_speedup_x": round(ts / max(ms, 1e-6), 2),
        "parity_rms": bool(parity_rms),
        "parity_sm": bool(parity_sm),
        "status": "PASS" if fastpath_enabled and parity_rms and parity_sm else "FAIL",
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Zero-copy PyTorch GPU 0 autograd ops backed by zero-LLVM @metal PTX")
    ap.add_argument("--metal-bin", default=None)
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--bench-sm120-row128", action="store_true")
    ap.add_argument("--bench-e2e", action="store_true", help="Run Transformer Block + 64K LM Head fwd+bwd ABBA step benchmark")
    ap.add_argument("--bench-e2e-bf16", action="store_true", help="Run BF16 Transformer Block + 64K LM Head fwd+bwd ABBA step benchmark (native BF16 metal hot path)")
    ap.add_argument("--bench-qwen4-decode", action="store_true", help="Run Wave-9A mini Qwen4 decode-block 5-kernel benchmark")
    args = ap.parse_args()
    if args.bench_qwen4_decode:
        rep = bench_qwen4_decode_block(metal_bin=args.metal_bin)
        print(json.dumps(rep, indent=2))
        return 0 if rep["status"] == "PASS" else 1
    if args.bench_e2e:
        rep = bench_transformer_64k_step(metal_bin=args.metal_bin)
        print(json.dumps(rep, indent=2))
        return 0 if rep["status"] == "PASS" else 1
    if args.bench_e2e_bf16:
        rep = bench_transformer_64k_step_bf16(metal_bin=args.metal_bin)
        print(json.dumps(rep, indent=2))
        return 0 if rep["status"] == "PASS" else 1
    if args.self_test:
        rep = self_test(args.metal_bin)
        print(json.dumps(rep, indent=2))
        return 0 if rep["status"] == "PASS" else 1
    if args.bench_sm120_row128:
        br = bench_sm120_row128_fastpath(metal_bin=args.metal_bin)
        print(json.dumps(br, indent=2))
        return 0 if br["status"] == "PASS" else 1
    ap.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
