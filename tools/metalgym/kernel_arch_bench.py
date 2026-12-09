#!/usr/bin/env python3
"""kernel_arch_bench: Data-driven ISA/PTX + Blackwell sm_120 SASS GPU Kernel Architecture Benchmark.

Compiles hand-written PTX → CUBIN (sm_120) → SASS, audits instruction mix for Blackwell-
specific opcodes (LDG.E.128, STG, SHFL.BFLY, MUFU, FFMA, BAR.SYNC, etc.), launches the
CUBIN via the CUDA Driver API (ctypes + libcuda), measures achieved GB/s against the
analytical HBM peak, and grades every toggle combination on a composite score.

STRICT SAFETY:
  - GPU 0 ONLY. ``assert_gpu0_only`` raises ValueError for ``cuda:1``, ``gpu1``, ``cere-t4``,
    ``:18307``, ``:18308`` (and any device index > 0). The CUDA context is pinned to device 0
    via ``torch.cuda.set_device(0)`` before any allocation; nothing ever touches GPU 1.
  - Default output dir is /var/lib/axon-forge/telemetry; outputs are emitted only with --write.
  - No frozen baseline files are written.

Usage:
  python3 kernel_arch_bench.py --self-test
  python3 kernel_arch_bench.py --profile sm120_native --device cuda:0 --write
  python3 kernel_arch_bench.py --ablate vectorization
  python3 kernel_arch_bench.py --evolve --evolve-budget 4
"""
from __future__ import annotations

import argparse
import ctypes
import dataclasses
import json
import math
import os
import re
import struct
import subprocess
import sys
import tempfile
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Callable
from zoneinfo import ZoneInfo

os.environ["CUDA_VISIBLE_DEVICES"] = "0"

import torch

# ---------------------------------------------------------------------------
# Constants & safety
# ---------------------------------------------------------------------------
ET = ZoneInfo("America/New_York")
DEFAULT_TELEMETRY_DIR = Path("/var/lib/axon-forge/telemetry")

FORBIDDEN_GPU1_TOKENS = (
    "cuda:1", "gpu1", "cere-t4", ":18307", ":18308", "gpu-1", "prod-t4", "cuda1",
)

# Locate ptxas-blackwell & nvdisasm (Triton-shipped; supports sm_120)
def _discover_triton_bin(name: str, fallback: str) -> str:
    import importlib.util
    import shutil
    candidates: list[Path] = []
    spec = importlib.util.find_spec("triton")
    if spec and spec.origin:
        triton_bin = Path(spec.origin).resolve().parent / "backends" / "nvidia" / "bin"
        candidates.append(triton_bin / name)
        candidates.append(triton_bin / fallback)
    for py_ver in ("python3.12", "python3.13", "python3.14", "python3.11"):
        for root in (
            Path(f"/home/cklaus/projects/aicoding/cere/wt/tmp/agent-lora/venv/lib/{py_ver}/site-packages"),
            Path(f"/home/cklaus/.venvs/weightlab-cuda/lib/{py_ver}/site-packages"),
            Path(f"/usr/local/lib/{py_ver}/dist-packages"),
        ):
            candidates.append(root / "triton" / "backends" / "nvidia" / "bin" / name)
            candidates.append(root / "triton" / "backends" / "nvidia" / "bin" / fallback)
    for c in candidates:
        if c.is_file() and os.access(c, os.X_OK):
            return str(c)
    found = shutil.which(name) or shutil.which(fallback)
    return found or fallback


# RTX PRO 6000 Blackwell: GDDR7 ~1792 GB/s peak HBM bandwidth
_HBM_PEAK_GBPS = 1792.0
_SM_COUNT = 170
_WARP_SIZE = 32


def assert_gpu0_only(device: str) -> None:
    """Refuse any device string that references GPU 1 or the production endpoint."""
    d = str(device).lower()
    for tok in FORBIDDEN_GPU1_TOKENS:
        if tok in d:
            raise ValueError(f"REFUSED: device '{device}' references GPU 1 / forbidden token '{tok}'")
    m = re.search(r"cuda:(\d+)", d)
    if m and int(m.group(1)) != 0:
        raise ValueError(f"REFUSED: device '{device}' has index {m.group(1)} != 0")


PTXAS = _discover_triton_bin("ptxas-blackwell", "ptxas")
NVDISASM = _discover_triton_bin("nvdisasm", "nvdisasm")


# ---------------------------------------------------------------------------
# KernelSpec
# ---------------------------------------------------------------------------
@dataclasses.dataclass(frozen=True)
class KernelSpec:
    """Data-driven composable kernel specification with orthogonal ISA/architecture toggles."""
    name: str
    category: str = "sm120_native"
    ptx_version: str = "8.5"
    opt_level: int = 3
    vectorization: int = 4
    cache_hint: str = "cg"
    store_hint: str = "cs"
    fast_math: bool = True
    warp_size: int = 32
    block_size: int = 128
    register_budget: int = 64
    shared_memory: int = 0
    occupancy_target: float = 0.5
    arch_target: str = "sm_120"
    ptxas_path: str = ""
    disasm_path: str = ""


def toggle_signature(spec: KernelSpec) -> tuple[Any, ...]:
    return (
        spec.ptx_version, spec.opt_level, spec.vectorization,
        spec.cache_hint, spec.store_hint, spec.fast_math,
        spec.warp_size, spec.block_size, spec.register_budget,
        spec.shared_memory, spec.occupancy_target, spec.arch_target,
    )


def spec_to_dict(spec: KernelSpec) -> dict[str, Any]:
    return dataclasses.asdict(spec)


TOGGLE_SPACE: dict[str, tuple[Any, ...]] = {
    "ptx_version": ("7.8", "8.0", "8.5"),
    "opt_level": (0, 1, 2, 3),
    "vectorization": (1, 2, 4),
    "cache_hint": ("ca", "cg", "cs"),
    "store_hint": ("wb", "cg", "cs"),
    "fast_math": (False, True),
    "warp_size": (32,),
    "block_size": (64, 128, 256),
    "register_budget": (32, 64, 128),
    "shared_memory": (0, 4096, 8192),
    "occupancy_target": (0.25, 0.5, 0.75, 1.0),
    "arch_target": ("sm_100", "sm_120", "sm_120a"),
}

ABLATION_BASELINE_VALUES: dict[str, Any] = {
    "ptx_version": "8.5",
    "opt_level": 3,
    "vectorization": 4,
    "cache_hint": "cg",
    "store_hint": "cs",
    "fast_math": True,
    "warp_size": 32,
    "block_size": 128,
    "register_budget": 64,
    "shared_memory": 0,
    "occupancy_target": 0.5,
    "arch_target": "sm_120",
}


# ---------------------------------------------------------------------------
# Kernel presets
# ---------------------------------------------------------------------------
KERNEL_PRESETS: dict[str, KernelSpec] = {
    "cuda_driver": KernelSpec(
        name="cuda_driver", category="cuda_driver",
        ptx_version="8.5", opt_level=0, vectorization=1,
        cache_hint="ca", store_hint="wb", fast_math=False,
        warp_size=32, block_size=256, register_budget=32,
        shared_memory=0, occupancy_target=0.25, arch_target="sm_120",
    ),
    "ptx_inline": KernelSpec(
        name="ptx_inline", category="ptx_inline",
        ptx_version="8.0", opt_level=1, vectorization=1,
        cache_hint="ca", store_hint="wb", fast_math=False,
        warp_size=32, block_size=128, register_budget=32,
        shared_memory=0, occupancy_target=0.25, arch_target="sm_120",
    ),
    "sm120_native": KernelSpec(
        name="sm120_native", category="sm120_native",
        ptx_version="8.5", opt_level=3, vectorization=4,
        cache_hint="cg", store_hint="cs", fast_math=True,
        warp_size=32, block_size=128, register_budget=64,
        shared_memory=0, occupancy_target=0.5, arch_target="sm_120",
    ),
}


# ---------------------------------------------------------------------------
# PTX generation helpers
# ---------------------------------------------------------------------------
def _ptx_header(spec: KernelSpec) -> str:
    return f""".version {spec.ptx_version}
.target sm_80
.address_size 64
"""


def _cache_str(spec: KernelSpec) -> str:
    ch = spec.cache_hint if spec.cache_hint != "ca" else ""
    return f".{ch}" if ch else ""


def _store_str(spec: KernelSpec) -> str:
    sh = spec.store_hint if spec.store_hint != "wb" else ""
    return f".{sh}" if sh else ""


# ---------------------------------------------------------------------------
# PTX: scale kernel  (out[i] = x[i] * scale)
# ---------------------------------------------------------------------------
def _gen_ptx_scale(spec: KernelSpec) -> str:
    v = spec.vectorization
    ch = _cache_str(spec)
    sh = _store_str(spec)

    n_f = max(10, v * 2 + 4)
    # Build load/mul/store instructions as plain strings (no f-string brace escaping issues)
    if v == 1:
        load_ins = "    ld.global" + ch + ".f32   %f1, [%rd4];"
        mul_lines = "    mul.f32         %f2, %f1, %f3;"
        store_ins = "    st.global" + sh + ".f32   [%rd5], %f2;"
        stride = 4
        scale_reg = "f3"
    elif v == 2:
        load_ins = "    ld.global" + ch + ".v2.f32  {%f1, %f2}, [%rd4];"
        mul_lines = "    mul.f32         %f1, %f1, %f3;\n    mul.f32         %f2, %f2, %f3;"
        store_ins = "    st.global" + sh + ".v2.f32  [%rd5], {%f1, %f2};"
        stride = 8
        scale_reg = "f3"
    else:  # v == 4
        load_ins = "    ld.global" + ch + ".v4.f32  {%f1, %f2, %f3, %f4}, [%rd4];"
        mul_lines = ("    mul.f32         %f1, %f1, %f5;\n"
                     "    mul.f32         %f2, %f2, %f5;\n"
                     "    mul.f32         %f3, %f3, %f5;\n"
                     "    mul.f32         %f4, %f4, %f5;")
        store_ins = "    st.global" + sh + ".v4.f32  [%rd5], {%f1, %f2, %f3, %f4};"
        stride = 16
        scale_reg = "f5"

    # Build the final PTX using .format() with escaped braces
    ptx_template = """{header}
.visible .entry scale_kernel(
    .param .u64 x_ptr,
    .param .u64 out_ptr,
    .param .u32 n_vecs,
    .param .f32 scale
)
{{
    .reg .u32   %r<10>;
    .reg .u64   %rd<10>;
    .reg .pred  %p<2>;
    .reg .f32   %f<{n_f}>;

    ld.param.u64    %rd1, [x_ptr];
    ld.param.u64    %rd2, [out_ptr];
    ld.param.u32    %r1, [n_vecs];
    ld.param.f32    %{scale_reg}, [scale];

    mov.u32         %r2, %tid.x;
    mov.u32         %r3, %ctaid.x;
    mov.u32         %r4, %ntid.x;
    mul.lo.u32      %r5, %r3, %r4;
    add.u32         %r6, %r5, %r2;

    setp.ge.u32     %p1, %r6, %r1;
    @%p1 ret;

    mul.wide.u32    %rd3, %r6, {stride};
    add.u64         %rd4, %rd1, %rd3;
    add.u64         %rd5, %rd2, %rd3;

{load_ins}
{mul_lines}
{store_ins}
    ret;
}}
"""
    return ptx_template.format(
        header=_ptx_header(spec),
        n_f=n_f,
        scale_reg=scale_reg,
        stride=stride,
        load_ins=load_ins,
        mul_lines=mul_lines,
        store_ins=store_ins,
    )


# ---------------------------------------------------------------------------
# PTX: fused RMSNorm + scale  (out[i] = x[i] * w[i] * rms * scale)
# Warp-level reduction via shfl.down only (no dynamic shared mem indexing).
# ---------------------------------------------------------------------------
def _gen_ptx_fused_rmsnorm_scale(spec: KernelSpec) -> str:
    ch = _cache_str(spec)
    sh = _store_str(spec)
    rsqrt_op = "rsqrt.approx.ftz.f32" if spec.fast_math else "rsqrt.approx.f32"

    return f"""{_ptx_header(spec)}
.visible .entry fused_rmsnorm_scale_kernel(
    .param .u64 x_ptr,
    .param .u64 out_ptr,
    .param .u64 w_ptr,
    .param .u32 dim,
    .param .f32 scale
)
{{
    .reg .u32   %r<20>;
    .reg .u64   %rd<10>;
    .reg .pred  %p<2>;
    .reg .f32   %f<20>;

    ld.param.u64    %rd1, [x_ptr];
    ld.param.u64    %rd2, [out_ptr];
    ld.param.u64    %rd6, [w_ptr];
    ld.param.u32    %r1, [dim];
    ld.param.f32    %f10, [scale];

    // legacy 1-warp variant: row = ctaid.x, lane = tid.x (0..31), 1 float per lane (dim=32).
    // Occupancy-bound (~145 GB/s on sm_120); use fused_rmsnorm_v2 for 8 warps/block.
    mov.u32         %r2, %tid.x;
    mov.u32         %r3, %ctaid.x;
    setp.ge.u32     %p1, %r2, %r1;
    @%p1 ret;

    mul.lo.u32      %r4, %r3, %r1;
    add.u32         %r5, %r4, %r2;
    mul.wide.u32    %rd3, %r5, 4;
    mul.wide.u32    %rd8, %r2, 4;
    add.u64         %rd4, %rd1, %rd3;
    add.u64         %rd7, %rd6, %rd8;

    ld.global{ch}.f32   %f1, [%rd4];
    ld.global{ch}.f32   %f2, [%rd7];

    // x[i]^2 for sum-of-squares
    mul.f32         %f3, %f1, %f1;

    // warp butterfly reduction (all lanes get full sum of squares)
    shfl.sync.bfly.b32 %f4, %f3, 16, 31, 0xffffffff;
    add.f32         %f3, %f3, %f4;
    shfl.sync.bfly.b32 %f4, %f3, 8, 31, 0xffffffff;
    add.f32         %f3, %f3, %f4;
    shfl.sync.bfly.b32 %f4, %f3, 4, 31, 0xffffffff;
    add.f32         %f3, %f3, %f4;
    shfl.sync.bfly.b32 %f4, %f3, 2, 31, 0xffffffff;
    add.f32         %f3, %f3, %f4;
    shfl.sync.bfly.b32 %f4, %f3, 1, 31, 0xffffffff;
    add.f32         %f3, %f3, %f4;

    // mean_sq = sum_sq / 32.0 + 1e-6; rms_inv = rsqrt(mean_sq)
    mul.f32         %f3, %f3, 0f3D000000;
    add.f32         %f3, %f3, 0f358637BD;
    {rsqrt_op} %f5, %f3;

    // out = x * w * rms * scale
    mul.f32         %f6, %f1, %f2;
    mul.f32         %f7, %f6, %f5;
    mul.f32         %f8, %f7, %f10;

    add.u64         %rd5, %rd2, %rd3;
    st.global{sh}.f32   [%rd5], %f8;
    ret;
}}
"""


# ---------------------------------------------------------------------------
# PTX: fused RMSNorm + scale, multi-warp + 128-bit vectorized (v2)
#
#  - block_size = 256 = 8 warps per CTA -> 8 independent rows per block
#    (fixes the 1-warp-per-block SM occupancy cliff / 145 GB/s bottleneck).
#  - dim = 128: each warp covers one row; lane l owns floats [4l, 4l+4) loaded with
#    ld.global{ch}.v4.f32 -> 128-bit LDG.E.128; stored with st.global{sh}.v4.f32 ->
#    128-bit STG.E.128.
#  - Per-lane sum of squares accumulated with fma.rn.f32, reduced across the 32 lanes
#    with 5x shfl.sync.bfly.b32 (butterfly), then mean = sum * (1/128), mean + eps
#    (1e-6), rsqrt, and out = x * w * rms_inv * scale.
# ---------------------------------------------------------------------------
def _gen_ptx_fused_rmsnorm_v2(spec: KernelSpec) -> str:
    if spec.vectorization != 4:
        raise ValueError(
            f"fused_rmsnorm_v2 requires vectorization=4 (128-bit LDG.E.128/STG.E.128), "
            f"got vectorization={spec.vectorization}")
    ch = _cache_str(spec)
    sh = _store_str(spec)
    rsqrt_op = "rsqrt.approx.ftz.f32" if spec.fast_math else "rsqrt.approx.f32"

    return f"""{_ptx_header(spec)}
.visible .entry fused_rmsnorm_v2_kernel(
    .param .u64 x_ptr,
    .param .u64 out_ptr,
    .param .u64 w_ptr,
    .param .u32 n_rows,
    .param .f32 scale
)
{{
    .reg .u32   %r<20>;
    .reg .u64   %rd<16>;
    .reg .pred  %p<2>;
    .reg .f32   %f<16>;

    ld.param.u64    %rd1, [x_ptr];
    ld.param.u64    %rd2, [out_ptr];
    ld.param.u64    %rd6, [w_ptr];
    ld.param.u32    %r1, [n_rows];
    ld.param.f32    %f14, [scale];

    // Multi-warp per CTA: warp_id = tid.x >> 5, lane_id = tid.x & 31,
    // warps_per_cta = ntid.x >> 5, row = ctaid.x * warps_per_cta + warp_id.
    // Each warp owns ONE row of dim=128; lane l covers floats [4l, 4l+4)
    // via 128-bit LDG.E.128 / STG.E.128.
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
    add.u64         %rd5, %rd2, %rd12;           // &out[row, lane*4]
    mul.wide.u32    %rd10, %r5, 16;              // lane * 4 floats * 4 bytes
    add.u64         %rd11, %rd6, %rd10;          // &w[lane*4]

    ld.global{ch}.v4.f32  {{%f1, %f2, %f3, %f4}}, [%rd4];   // x  (LDG.E.128)
    ld.global{ch}.v4.f32  {{%f5, %f6, %f7, %f8}}, [%rd11];  // w  (LDG.E.128)

    // per-lane sum of squares: fma.rn.f32 accumulation over the 4 floats
    mul.f32         %f9, %f1, %f1;
    fma.rn.f32      %f9, %f2, %f2, %f9;
    fma.rn.f32      %f9, %f3, %f3, %f9;
    fma.rn.f32      %f9, %f4, %f4, %f9;

    // 5-step butterfly warp reduction (offsets 16, 8, 4, 2, 1): every lane ends with sum_sq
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

    // mean_sq = sum_sq / 128; mean_sq += eps (1e-6); rms_inv = rsqrt(mean_sq) * scale
    mul.f32         %f9, %f9, 0f3C000000;        // 1/128 (2^-7)
    add.f32         %f9, %f9, 0f358637BD;        // + 1e-6
    {rsqrt_op} %f9, %f9;
    mul.f32         %f9, %f9, %f14;              // rms_inv * scale

    // out = x * w * (rms_inv * scale)
    mul.f32         %f10, %f1, %f5;
    mul.f32         %f11, %f2, %f6;
    mul.f32         %f12, %f3, %f7;
    mul.f32         %f13, %f4, %f8;
    mul.f32         %f10, %f10, %f9;
    mul.f32         %f11, %f11, %f9;
    mul.f32         %f12, %f12, %f9;
    mul.f32         %f13, %f13, %f9;

    st.global{sh}.v4.f32  [%rd5], {{%f10, %f11, %f12, %f13}};   // STG.E.128
    ret;
}}
"""


# ---------------------------------------------------------------------------
# PTX: vectorized SwiGLU  (out[i] = silu(gate[i]) * up[i] = gate/(1+exp(-gate)) * up)
#
#  - 128-bit vectorized: ld.global{ch}.v4.f32 on gate and up (LDG.E.128),
#    st.global{sh}.v4.f32 on out (STG.E.128).
#  - exp(-g) via ex2.approx[.ftz] with -log2(e) = 0fBFB8AA3B; sigmoid via
#    rcp.approx[.ftz].f32.
# ---------------------------------------------------------------------------
def _gen_ptx_swiglu_v4(spec: KernelSpec) -> str:
    if spec.vectorization != 4:
        raise ValueError(
            f"swiglu_v4 requires vectorization=4 (128-bit LDG.E.128/STG.E.128), "
            f"got vectorization={spec.vectorization}")
    ch = _cache_str(spec)
    sh = _store_str(spec)
    exp_op = "ex2.approx.ftz.f32" if spec.fast_math else "ex2.approx.f32"
    rcp_op = "rcp.approx.ftz.f32" if spec.fast_math else "rcp.approx.f32"

    return f"""{_ptx_header(spec)}
.visible .entry swiglu_v4_kernel(
    .param .u64 gate_ptr,
    .param .u64 up_ptr,
    .param .u64 out_ptr,
    .param .u32 n_vecs
)
{{
    .reg .u32   %r<10>;
    .reg .u64   %rd<10>;
    .reg .pred  %p<2>;
    .reg .f32   %f<24>;

    ld.param.u64    %rd1, [gate_ptr];
    ld.param.u64    %rd2, [up_ptr];
    ld.param.u64    %rd6, [out_ptr];
    ld.param.u32    %r1, [n_vecs];

    mov.u32         %r2, %tid.x;
    mov.u32         %r3, %ctaid.x;
    mov.u32         %r4, %ntid.x;
    mul.lo.u32      %r5, %r3, %r4;
    add.u32         %r6, %r5, %r2;

    setp.ge.u32     %p1, %r6, %r1;
    @%p1 ret;

    mul.wide.u32    %rd3, %r6, 16;
    add.u64         %rd4, %rd1, %rd3;
    add.u64         %rd5, %rd2, %rd3;
    add.u64         %rd7, %rd6, %rd3;

    ld.global{ch}.v4.f32  {{%f1, %f2, %f3, %f4}}, [%rd4];   // gate (LDG.E.128)
    ld.global{ch}.v4.f32  {{%f5, %f6, %f7, %f8}}, [%rd5];   // up   (LDG.E.128)

    // silu(g) = g / (1 + exp(-g));  exp(-g) = ex2(-g * log2(e)), -log2(e) = 0fBFB8AA3B
    mul.f32         %f9, %f1, 0fBFB8AA3B;
    {exp_op} %f9, %f9;
    add.f32         %f9, %f9, 0f3F800000;        // + 1.0
    {rcp_op} %f9, %f9;                            // sigmoid(g)
    mul.f32         %f10, %f1, %f9;               // silu(g)
    mul.f32         %f10, %f10, %f5;

    mul.f32         %f11, %f2, 0fBFB8AA3B;
    {exp_op} %f11, %f11;
    add.f32         %f11, %f11, 0f3F800000;
    {rcp_op} %f11, %f11;
    mul.f32         %f12, %f2, %f11;
    mul.f32         %f12, %f12, %f6;

    mul.f32         %f13, %f3, 0fBFB8AA3B;
    {exp_op} %f13, %f13;
    add.f32         %f13, %f13, 0f3F800000;
    {rcp_op} %f13, %f13;
    mul.f32         %f14, %f3, %f13;
    mul.f32         %f14, %f14, %f7;

    mul.f32         %f15, %f4, 0fBFB8AA3B;
    {exp_op} %f15, %f15;
    add.f32         %f15, %f15, 0f3F800000;
    {rcp_op} %f15, %f15;
    mul.f32         %f16, %f4, %f15;
    mul.f32         %f16, %f16, %f8;

    st.global{sh}.v4.f32  [%rd7], {{%f10, %f12, %f14, %f16}};   // STG.E.128
    ret;
}}
"""


# ---------------------------------------------------------------------------
# PTX: SiLU  (out[i] = x[i] * sigmoid(x[i]))
# sigmoid(x) = 1/(1+exp(-x)); exp via ex2.approx[.ftz]
# ---------------------------------------------------------------------------
def _gen_ptx_silu(spec: KernelSpec) -> str:
    ch = _cache_str(spec)
    sh = _store_str(spec)
    exp_op = "ex2.approx.ftz.f32" if spec.fast_math else "ex2.approx.f32"
    rcp_op = "rcp.approx.ftz.f32" if spec.fast_math else "rcp.approx.f32"

    return f"""{_ptx_header(spec)}
.visible .entry silu_kernel(
    .param .u64 x_ptr,
    .param .u64 out_ptr,
    .param .u32 n
)
{{
    .reg .u32   %r<10>;
    .reg .u64   %rd<10>;
    .reg .pred  %p<2>;
    .reg .f32   %f<10>;

    ld.param.u64    %rd1, [x_ptr];
    ld.param.u64    %rd2, [out_ptr];
    ld.param.u32    %r1, [n];

    mov.u32         %r2, %tid.x;
    mov.u32         %r3, %ctaid.x;
    mov.u32         %r4, %ntid.x;
    mul.lo.u32      %r5, %r3, %r4;
    add.u32         %r6, %r5, %r2;

    setp.ge.u32     %p1, %r6, %r1;
    @%p1 ret;

    mul.wide.u32    %rd3, %r6, 4;
    add.u64         %rd4, %rd1, %rd3;
    add.u64         %rd5, %rd2, %rd3;

    ld.global{ch}.f32   %f1, [%rd4];

    // exp(-x) = ex2(-x * log2(e)),  -log2(e) = -1.4426950408 (0xBFB8AA3B)
    mul.f32         %f2, %f1, 0fBFB8AA3B;  // -x * log2(e)
    {exp_op} %f3, %f2;                        // exp(-x)

    // sigmoid = 1 / (1 + exp(-x))
    add.f32         %f4, %f3, 0f3F800000;   // 1.0
    {rcp_op} %f5, %f4;

    // SiLU = x * sigmoid(x)
    mul.f32         %f6, %f1, %f5;

    st.global{sh}.f32   [%rd5], %f6;
    ret;
}}
"""


# ---------------------------------------------------------------------------
# PTX: GELU (tanh approximation)
# gelu(x) ≈ 0.5*x*(1+tanh(sqrt(2/pi)*(x+0.044715*x^3)))
# tanh(y) = 1 - 2/(exp(2y)+1)
# ---------------------------------------------------------------------------
def _gen_ptx_gelu(spec: KernelSpec) -> str:
    ch = _cache_str(spec)
    sh = _store_str(spec)
    exp_op = "ex2.approx.ftz.f32" if spec.fast_math else "ex2.approx.f32"
    rcp_op = "rcp.approx.ftz.f32" if spec.fast_math else "rcp.approx.f32"

    return f"""{_ptx_header(spec)}
.visible .entry gelu_kernel(
    .param .u64 x_ptr,
    .param .u64 out_ptr,
    .param .u32 n
)
{{
    .reg .u32   %r<10>;
    .reg .u64   %rd<10>;
    .reg .pred  %p<2>;
    .reg .f32   %f<20>;

    ld.param.u64    %rd1, [x_ptr];
    ld.param.u64    %rd2, [out_ptr];
    ld.param.u32    %r1, [n];

    mov.u32         %r2, %tid.x;
    mov.u32         %r3, %ctaid.x;
    mov.u32         %r4, %ntid.x;
    mul.lo.u32      %r5, %r3, %r4;
    add.u32         %r6, %r5, %r2;

    setp.ge.u32     %p1, %r6, %r1;
    @%p1 ret;

    mul.wide.u32    %rd3, %r6, 4;
    add.u64         %rd4, %rd1, %rd3;
    add.u64         %rd5, %rd2, %rd3;

    ld.global{ch}.f32   %f1, [%rd4];

    // x^3
    mul.f32         %f2, %f1, %f1;   // x^2
    mul.f32         %f3, %f2, %f1;   // x^3

    // inner = sqrt(2/pi) * (x + 0.044715 * x^3)
    // 0.044715 = 0x3D372713, sqrt(2/pi) = 0.79788456 = 0x3F4C422A
    mul.f32         %f4, %f3, 0f3D372713;
    add.f32         %f5, %f1, %f4;
    mul.f32         %f6, %f5, 0f3F4C422A;

    // tanh(inner) = 1 - 2/(exp(2*inner)+1)
    // 2*log2(e) = 2.88539008 = 0x4038AA3B
    mul.f32         %f7, %f6, 0f4038AA3B;
    {exp_op} %f8, %f7;
    add.f32         %f9, %f8, 0f3F800000;  // +1.0
    {rcp_op} %f10, %f9;                      // 1/(exp+1)
    // tanh = 1 - 2*rcp = (rcp*2 - 1) * (-1) ... simpler: 1 - 2*rcp
    mul.f32         %f11, %f10, 0f40000000;  // 2*rcp
    sub.f32         %f12, 0f3F800000, %f11;   // 1 - 2*rcp = tanh

    // 0.5 * x * (1 + tanh)
    add.f32         %f13, %f12, 0f3F800000;   // 1 + tanh
    mul.f32         %f14, %f1, %f13;
    mul.f32         %f15, %f14, 0f3F000000;   // * 0.5

    st.global{sh}.f32   [%rd5], %f15;
    ret;
}}
"""


# ---------------------------------------------------------------------------
# PTX: vectorized online-softmax over rows of dim=128, multi-warp per CTA
#
#   out[r, :] = softmax(x[r, :])   with  dim = 128 = 32 lanes * 4 floats
#
#  - Exactly the fused_rmsnorm_v2 row layout: warp_id = tid.x >> 5,
#    lane_id = tid.x & 31, warps_per_cta = ntid.x >> 5,
#    row = ctaid.x * warps_per_cta + warp_id, early-return when row >= n_rows.
#  - Each warp owns ONE row; lane l covers floats [4l, 4l+4) via a single
#    128-bit ld.global{ch}.v4.f32 (LDG.E.128) and writes back via a single
#    st.global{sh}.v4.f32 (STG.E.128).
#  - Numerically stable online softmax:
#      row_max  via max.f32 over the 4 lane floats + 5-step shfl.sync.bfly
#      e_i      = ex2.approx[.ftz]((x_i - row_max) * log2(e)),
#                 log2(e) = 1.4426950408889634 = 0x3FB8AA3B (exact f32)
#      row_sum  via add.f32 over the 4 e_i + 5-step shfl.sync.bfly
#      out_i    = e_i * rcp.approx[.ftz](row_sum)
#    Subtracting row_max before exp keeps every exponent <= 0, so no overflow.
# ---------------------------------------------------------------------------
def _gen_ptx_fused_softmax_row128(spec: KernelSpec) -> str:
    if spec.vectorization != 4:
        raise ValueError(
            f"fused_softmax_row128 requires vectorization=4 (128-bit LDG.E.128/STG.E.128), "
            f"got vectorization={spec.vectorization}")
    if spec.block_size % 32 != 0 or spec.block_size < 32:
        raise ValueError(
            f"fused_softmax_row128 needs block_size >= 32 and a multiple of 32 "
            f"(8 warps/CTA at block=256), got {spec.block_size}")
    ch = _cache_str(spec)
    sh = _store_str(spec)
    ex2_op = "ex2.approx.ftz.f32" if spec.fast_math else "ex2.approx.f32"
    rcp_op = "rcp.approx.ftz.f32" if spec.fast_math else "rcp.approx.f32"

    return f"""{_ptx_header(spec)}
.visible .entry fused_softmax_row128_kernel(
    .param .u64 x_ptr,
    .param .u64 out_ptr,
    .param .u32 n_rows
)
{{
    .reg .u32   %r<16>;
    .reg .u64   %rd<16>;
    .reg .pred  %p<2>;
    .reg .f32   %f<24>;

    ld.param.u64    %rd1, [x_ptr];
    ld.param.u64    %rd2, [out_ptr];
    ld.param.u32    %r1, [n_rows];

    // Multi-warp per CTA: warp_id = tid.x >> 5, lane_id = tid.x & 31,
    // warps_per_cta = ntid.x >> 5, row = ctaid.x * warps_per_cta + warp_id.
    // Each warp owns ONE row of dim=128; lane l covers floats [4l, 4l+4)
    // via 128-bit LDG.E.128 / STG.E.128.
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

    // byte offset = (row * 128 + lane * 4) * 4
    mul.wide.u32    %rd3, %r5, 4;                // lane * 4 floats
    mul.wide.u32    %rd8, %r6, 128;              // row * 128 floats
    or.b64          %rd9, %rd8, %rd3;            // offset = row*128 + lane*4
    shl.b64         %rd12, %rd9, 2;              // * 4 bytes
    add.u64         %rd4, %rd1, %rd12;           // &x[row, lane*4]
    add.u64         %rd5, %rd2, %rd12;           // &out[row, lane*4]

    ld.global{ch}.v4.f32  {{%f1, %f2, %f3, %f4}}, [%rd4];   // x (LDG.E.128)

    // ---- (a) per-lane max of the 4 floats -------------------------------
    max.f32         %f5, %f1, %f2;
    max.f32         %f6, %f3, %f4;
    max.f32         %f5, %f5, %f6;               // lane_max

    // ---- (b) 5-step butterfly warp max -> every lane holds row_max ------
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

    // ---- (c) e_i = ex2((x_i - row_max) * log2(e)), log2(e) = 0f3FB8AA3B --
    sub.f32         %f1, %f1, %f5;
    mul.f32         %f1, %f1, 0f3FB8AA3B;
    {ex2_op} %f1, %f1;
    sub.f32         %f2, %f2, %f5;
    mul.f32         %f2, %f2, 0f3FB8AA3B;
    {ex2_op} %f2, %f2;
    sub.f32         %f3, %f3, %f5;
    mul.f32         %f3, %f3, 0f3FB8AA3B;
    {ex2_op} %f3, %f3;
    sub.f32         %f4, %f4, %f5;
    mul.f32         %f4, %f4, 0f3FB8AA3B;
    {ex2_op} %f4, %f4;

    // ---- (d) per-lane sum, then butterfly add -> row_sum in every lane --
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

    // ---- (e) normalize and write back ----------------------------------
    {rcp_op} %f9, %f9;                           // inv_sum
    mul.f32         %f11, %f1, %f9;
    mul.f32         %f12, %f2, %f9;
    mul.f32         %f13, %f3, %f9;
    mul.f32         %f14, %f4, %f9;

    st.global{sh}.v4.f32  [%rd5], {{%f11, %f12, %f13, %f14}};   // STG.E.128
    ret;
}}
"""


# ---------------------------------------------------------------------------
# PTX: vectorized SiLU  (out[i] = silu(x[i]) = x[i] * sigmoid(x[i]))
#
#  - Exact swiglu_v4 128-bit layout: ld.global{ch}.v4.f32 on x (LDG.E.128),
#    st.global{sh}.v4.f32 on out (STG.E.128); one v4 of floats per thread.
#  - sigmoid via exp(-x) = ex2(-x * log2(e)), -log2(e) = 0fBFB8AA3B,
#    + 1.0, then rcp.approx[.ftz].f32, then mul by x.
# ---------------------------------------------------------------------------
def _gen_ptx_silu_v4(spec: KernelSpec) -> str:
    if spec.vectorization != 4:
        raise ValueError(
            f"silu_v4 requires vectorization=4 (128-bit LDG.E.128/STG.E.128), "
            f"got vectorization={spec.vectorization}")
    ch = _cache_str(spec)
    sh = _store_str(spec)
    exp_op = "ex2.approx.ftz.f32" if spec.fast_math else "ex2.approx.f32"
    rcp_op = "rcp.approx.ftz.f32" if spec.fast_math else "rcp.approx.f32"

    return f"""{_ptx_header(spec)}
.visible .entry silu_v4_kernel(
    .param .u64 x_ptr,
    .param .u64 out_ptr,
    .param .u32 n_vecs
)
{{
    .reg .u32   %r<10>;
    .reg .u64   %rd<10>;
    .reg .pred  %p<2>;
    .reg .f32   %f<24>;

    ld.param.u64    %rd1, [x_ptr];
    ld.param.u64    %rd2, [out_ptr];
    ld.param.u32    %r1, [n_vecs];

    mov.u32         %r2, %tid.x;
    mov.u32         %r3, %ctaid.x;
    mov.u32         %r4, %ntid.x;
    mul.lo.u32      %r5, %r3, %r4;
    add.u32         %r6, %r5, %r2;

    setp.ge.u32     %p1, %r6, %r1;
    @%p1 ret;

    mul.wide.u32    %rd3, %r6, 16;
    add.u64         %rd4, %rd1, %rd3;
    add.u64         %rd5, %rd2, %rd3;

    ld.global{ch}.v4.f32  {{%f1, %f2, %f3, %f4}}, [%rd4];   // x (LDG.E.128)

    // silu(x) = x / (1 + exp(-x));  exp(-x) = ex2(-x * log2(e)), -log2(e) = 0fBFB8AA3B
    mul.f32         %f5, %f1, 0fBFB8AA3B;
    {exp_op} %f5, %f5;
    add.f32         %f5, %f5, 0f3F800000;        // + 1.0
    {rcp_op} %f5, %f5;                            // sigmoid(x)
    mul.f32         %f9, %f1, %f5;                // silu(x)
    mul.f32         %f10, %f2, 0fBFB8AA3B;
    {exp_op} %f10, %f10;
    add.f32         %f10, %f10, 0f3F800000;
    {rcp_op} %f10, %f10;
    mul.f32         %f11, %f2, %f10;
    mul.f32         %f12, %f3, 0fBFB8AA3B;
    {exp_op} %f12, %f12;
    add.f32         %f12, %f12, 0f3F800000;
    {rcp_op} %f12, %f12;
    mul.f32         %f13, %f3, %f12;
    mul.f32         %f14, %f4, 0fBFB8AA3B;
    {exp_op} %f14, %f14;
    add.f32         %f14, %f14, 0f3F800000;
    {rcp_op} %f14, %f14;
    mul.f32         %f15, %f4, %f14;

    st.global{sh}.v4.f32  [%rd5], {{%f9, %f11, %f13, %f15}};   // STG.E.128
    ret;
}}
"""


# ---------------------------------------------------------------------------
# PTX: Fused RoPE v4  (interleaved pairwise rotary position embeddings, 128-bit)
# Each thread handles 4 floats = 2 complex pairs (x0,x1) and (x2,x3).
#   y0 = x0*cos0 - x1*sin0
#   y1 = x0*sin0 + x1*cos0
#   y2 = x2*cos1 - x3*sin1
#   y3 = x2*sin1 + x3*cos1
# Reads: x (4 floats via LDG.E.128) + cs (4 floats: cos0,sin0,cos1,sin1 via LDG.E.128)
# Writes: out (4 floats via STG.E.128)
# ---------------------------------------------------------------------------
def _gen_ptx_fused_rope_v4(spec: KernelSpec) -> str:
    if spec.vectorization != 4:
        raise ValueError(
            f"fused_rope_v4 requires vectorization=4 (128-bit LDG.E.128/STG.E.128), "
            f"got vectorization={spec.vectorization}")
    ch = _cache_str(spec)
    sh = _store_str(spec)

    return f"""{_ptx_header(spec)}
.visible .entry fused_rope_v4_kernel(
    .param .u64 x_ptr,
    .param .u64 cs_ptr,
    .param .u64 out_ptr,
    .param .u32 n_vecs
)
{{
    .reg .u32   %r<10>;
    .reg .u64   %rd<10>;
    .reg .pred  %p<2>;
    .reg .f32   %f<24>;

    ld.param.u64    %rd1, [x_ptr];
    ld.param.u64    %rd2, [cs_ptr];
    ld.param.u64    %rd6, [out_ptr];
    ld.param.u32    %r1, [n_vecs];

    mov.u32         %r2, %tid.x;
    mov.u32         %r3, %ctaid.x;
    mov.u32         %r4, %ntid.x;
    mul.lo.u32      %r5, %r3, %r4;
    add.u32         %r6, %r5, %r2;

    setp.ge.u32     %p1, %r6, %r1;
    @%p1 ret;

    // Each vec = 4 floats (16 bytes)
    mul.wide.u32    %rd3, %r6, 16;
    add.u64         %rd4, %rd1, %rd3;   // x pointer
    add.u64         %rd5, %rd2, %rd3;   // cs pointer (cos0,sin0,cos1,sin1)
    add.u64         %rd7, %rd6, %rd3;   // out pointer

    // Load input vector: x0, x1, x2, x3
    ld.global{ch}.v4.f32  {{%f1, %f2, %f3, %f4}}, [%rd4];   // LDG.E.128

    // Load cos/sin vector: cos0, sin0, cos1, sin1
    ld.global{ch}.v4.f32  {{%f5, %f6, %f7, %f8}}, [%rd5];   // LDG.E.128

    // Pair 0: y0 = x0*cos0 - x1*sin0,  y1 = x0*sin0 + x1*cos0
    // y0 = x0*cos0 + x1*(-sin0)
    mul.f32         %f9, %f1, %f5;           // x0*cos0
    neg.f32         %f10, %f6;               // -sin0
    fma.rn.f32      %f9, %f2, %f10, %f9;     // y0 = x0*cos0 + x1*(-sin0)

    // y1 = x0*sin0 + x1*cos0
    mul.f32         %f11, %f1, %f6;          // x0*sin0
    fma.rn.f32      %f11, %f2, %f5, %f11;    // y1 = x0*sin0 + x1*cos0

    // Pair 1: y2 = x2*cos1 - x3*sin1,  y3 = x2*sin1 + x3*cos1
    // y2 = x2*cos1 + x3*(-sin1)
    mul.f32         %f12, %f3, %f7;          // x2*cos1
    neg.f32         %f13, %f8;               // -sin1
    fma.rn.f32      %f12, %f4, %f13, %f12;   // y2 = x2*cos1 + x3*(-sin1)

    // y3 = x2*sin1 + x3*cos1
    mul.f32         %f14, %f3, %f8;          // x2*sin1
    fma.rn.f32      %f14, %f4, %f7, %f14;    // y3 = x2*sin1 + x3*cos1

    st.global{sh}.v4.f32  [%rd7], {{%f9, %f11, %f12, %f14}};   // STG.E.128
    ret;
}}
"""


# ---------------------------------------------------------------------------
# Kernel generator dispatch
# ---------------------------------------------------------------------------
_KERNEL_GENERATORS: dict[str, Callable[[KernelSpec], str]] = {
    "scale": _gen_ptx_scale,
    "fused_rmsnorm_scale": _gen_ptx_fused_rmsnorm_scale,
    "fused_rmsnorm_v2": _gen_ptx_fused_rmsnorm_v2,
    "silu": _gen_ptx_silu,
    "gelu": _gen_ptx_gelu,
    "swiglu_v4": _gen_ptx_swiglu_v4,
    "fused_softmax_row128": _gen_ptx_fused_softmax_row128,
    "silu_v4": _gen_ptx_silu_v4,
    "fused_rope_v4": _gen_ptx_fused_rope_v4,
}


def generate_ptx(kernel_name: str, spec: KernelSpec) -> str:
    gen = _KERNEL_GENERATORS.get(kernel_name)
    if gen is None:
        raise ValueError(f"Unknown kernel: {kernel_name}. Available: {list(_KERNEL_GENERATORS)}")
    return gen(spec)


# ---------------------------------------------------------------------------
# Compile PTX → CUBIN → SASS
# ---------------------------------------------------------------------------
def compile_ptx_to_cubin(
    ptx_src: str,
    spec: KernelSpec,
    *,
    ptxas_path: str | None = None,
) -> tuple[bytes, dict[str, Any]]:
    ptxas = ptxas_path or spec.ptxas_path or PTXAS
    arch = spec.arch_target

    with tempfile.NamedTemporaryFile(suffix=".ptx", mode="w", delete=False) as f:
        f.write(ptx_src)
        ptx_path = f.name

    cubin_path = ptx_path.replace(".ptx", ".cubin")

    try:
        cmd = [ptxas, f"--gpu-name={arch}", f"-O{spec.opt_level}"]
        if spec.register_budget and spec.register_budget > 0:
            cmd.append(f"--maxrregcount={spec.register_budget}")
        cmd.extend(["-v", ptx_path, "-o", cubin_path])
        t0 = time.monotonic()
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
        elapsed = time.monotonic() - t0

        if result.returncode != 0:
            raise RuntimeError(
                f"ptxas failed (exit {result.returncode}):\n{result.stderr}\n{result.stdout}")

        info: dict[str, Any] = {
            "compile_time_ms": round(elapsed * 1000, 2),
            "ptxas_path": ptxas,
            "arch": arch,
            "opt_level": spec.opt_level,
        }
        stderr = result.stderr + result.stdout
        for pat, key, cast in [
            (r"Used (\d+) registers", "registers", int),
            (r"(\d+) bytes spill stores", "spill_stores", int),
            (r"(\d+) bytes spill loads", "spill_loads", int),
            (r"(\d+) bytes smem", "smem_bytes", int),
            (r"Compile time = ([\d.]+) ms", "ptxas_compile_time_ms", float),
        ]:
            m = re.search(pat, stderr)
            if m:
                info[key] = cast(m.group(1))

        cubin_bytes = Path(cubin_path).read_bytes()
        return cubin_bytes, info

    finally:
        for p in (ptx_path, cubin_path):
            try:
                os.unlink(p)
            except OSError:
                pass


def disassemble_cubin(cubin_bytes: bytes, spec: KernelSpec, *, disasm_path: str | None = None) -> str:
    nvdisasm = disasm_path or spec.disasm_path or NVDISASM
    with tempfile.NamedTemporaryFile(suffix=".cubin", delete=False) as f:
        f.write(cubin_bytes)
        cubin_path = f.name
    try:
        result = subprocess.run([nvdisasm, "-c", cubin_path], capture_output=True, text=True, timeout=60)
        if result.returncode != 0:
            raise RuntimeError(f"nvdisasm failed: {result.stderr}")
        return result.stdout
    finally:
        os.unlink(cubin_path)


# ---------------------------------------------------------------------------
# SASS instruction audit
# ---------------------------------------------------------------------------
_SASS_OPCODE_PATTERNS: dict[str, str] = {
    "LDG.E.128": r"LDG\.\s*E?\.?128",
    "LDG.E.64": r"LDG\.\s*E?\.?64",
    "LDG.E": r"LDG\b",
    "STG.E.128": r"STG\.\s*E?\.(?:\w+\.)*128",
    "STG.E": r"STG\b",
    "FFMA": r"FFMA\b",
    "FMUL": r"FMUL\b",
    "FADD": r"FADD\b",
    "MUFU.EX2": r"MUFU\.EX2",
    "MUFU.RSQ": r"MUFU\.RSQ",
    "MUFU.RCP": r"MUFU\.RCP",
    "SHFL.DOWN": r"SHFL\.DOWN",
    "SHFL.BFLY": r"SHFL\.BFLY",
    "BAR.SYNC": r"BAR\.SYNC",
    "STS": r"STS\b",
    "LDS": r"LDS\b",
    "IMAD": r"IMAD\b",
    "IADD3": r"IADD3\b",
    "MOV": r"MOV\b",
    "ISETP": r"ISETP\b",
}


def audit_sass(sass_text: str) -> dict[str, Any]:
    counts: dict[str, int] = {}
    for name, pattern in _SASS_OPCODE_PATTERNS.items():
        counts[name] = len(re.findall(pattern, sass_text))

    instr_lines = re.findall(r"/\*[0-9a-f]+\*/\s+(\S+)", sass_text)
    total_instructions = len(instr_lines)
    spill_stores = len(re.findall(r"STL\b", sass_text))
    spill_loads = len(re.findall(r"LDL\b", sass_text))

    blackwell_features: dict[str, bool] = {
        "ldg_present": counts.get("LDG.E", 0) > 0,
        "stg_present": counts.get("STG.E", 0) > 0,
        "ffma_or_fmul": counts.get("FFMA", 0) > 0 or counts.get("FMUL", 0) > 0,
        "mufu_present": any(counts.get(k, 0) > 0 for k in ("MUFU.EX2", "MUFU.RSQ", "MUFU.RCP")),
        "shfl_present": counts.get("SHFL.DOWN", 0) > 0 or counts.get("SHFL.BFLY", 0) > 0,
    }

    return {
        "opcode_counts": counts,
        "total_instructions": total_instructions,
        "blackwell_features": blackwell_features,
        "spill_stores": spill_stores,
        "spill_loads": spill_loads,
        "has_spills": spill_stores > 0 or spill_loads > 0,
    }


# ---------------------------------------------------------------------------
# CUDA Driver API launch via ctypes + libcuda
# ---------------------------------------------------------------------------
_libcuda: Any = None


def _get_libcuda():
    global _libcuda
    if _libcuda is None:
        _libcuda = ctypes.CDLL("libcuda.so.1")
    return _libcuda


def launch_cubin_kernel(
    cubin_bytes: bytes,
    kernel_name: str,
    grid: tuple[int, int, int],
    block: tuple[int, int, int],
    args: list[Any],
    *,
    device: str = "cuda:0",
) -> dict[str, Any]:
    """Launch a CUBIN kernel via CUDA Driver API (ctypes).

    Args: list of torch.Tensor (passed as u64 data_ptr), int (u32), or float (f32).
    """
    assert_gpu0_only(device)
    torch.cuda.set_device(0)

    cu = _get_libcuda()

    # Ensure context is current (PyTorch already set it up)
    # Force a tensor allocation to ensure the context is initialized
    _ = torch.empty(1, device=device)

    # cuModuleLoadData
    module = ctypes.c_void_p()
    ret = cu.cuModuleLoadData(ctypes.byref(module), cubin_bytes)
    if ret != 0:
        raise RuntimeError(f"cuModuleLoadData failed: error {ret}")

    # cuModuleGetFunction
    func = ctypes.c_void_p()
    ret = cu.cuModuleGetFunction(ctypes.byref(func), module, kernel_name.encode())
    if ret != 0:
        cu.cuModuleUnload(module)
        raise RuntimeError(f"cuModuleGetFunction failed: error {ret}")

    # Build kernel params: array of void* pointers, each pointing to the arg value
    param_storage: list[ctypes.c_uint64] = []
    param_ptrs: list[ctypes.c_void_p] = []

    for arg in args:
        if isinstance(arg, torch.Tensor):
            val = ctypes.c_uint64(arg.data_ptr())
        elif isinstance(arg, int):
            val = ctypes.c_uint64(arg)  # u32 stored in 64-bit slot
        elif isinstance(arg, float):
            # Pack float into uint64 (lower 32 bits)
            val = ctypes.c_uint64(struct.unpack("I", struct.pack("f", arg))[0])
        else:
            raise TypeError(f"Unsupported arg type: {type(arg)}")
        param_storage.append(val)
        param_ptrs.append(ctypes.cast(ctypes.byref(val), ctypes.c_void_p))

    # Build the params array (void*[])
    ParamsArray = ctypes.c_void_p * len(param_ptrs)
    params = ParamsArray(*[ctypes.cast(p, ctypes.c_void_p) for p in param_ptrs])

    stream = torch.cuda.current_stream().cuda_stream

    ret = cu.cuLaunchKernel(
        func,
        grid[0], grid[1], grid[2],
        block[0], block[1], block[2],
        0,
        ctypes.c_void_p(stream),
        params,
        None,
    )
    if ret != 0:
        cu.cuModuleUnload(module)
        raise RuntimeError(f"cuLaunchKernel failed: error {ret}")

    torch.cuda.synchronize(0)

    # Timing: run 100 iterations
    n_iters = 100
    start_event = torch.cuda.Event(enable_timing=True)
    end_event = torch.cuda.Event(enable_timing=True)

    start_event.record()
    for _ in range(n_iters):
        cu.cuLaunchKernel(
            func,
            grid[0], grid[1], grid[2],
            block[0], block[1], block[2],
            0,
            ctypes.c_void_p(stream),
            params,
            None,
        )
    end_event.record()
    torch.cuda.synchronize(0)

    elapsed_ms = start_event.elapsed_time(end_event)
    avg_ms = elapsed_ms / n_iters

    cu.cuModuleUnload(module)

    return {
        "avg_kernel_ms": round(avg_ms, 4),
        "total_ms": round(elapsed_ms, 2),
        "n_iters": n_iters,
        "grid": grid,
        "block": block,
    }


# ---------------------------------------------------------------------------
# Correctness verification
# ---------------------------------------------------------------------------
def verify_scale_kernel(cubin_bytes: bytes, spec: KernelSpec, *, n: int = 16_777_216, scale: float = 2.5, device: str = "cuda:0") -> dict[str, Any]:
    assert_gpu0_only(device)
    torch.cuda.set_device(0)

    v = spec.vectorization
    n = (n // v) * v
    x = torch.randn(n, dtype=torch.float32, device=device)
    out = torch.zeros(n, dtype=torch.float32, device=device)

    n_threads = n // v
    block_size = spec.block_size
    grid_size = (n_threads + block_size - 1) // block_size

    timing = launch_cubin_kernel(
        cubin_bytes, "scale_kernel",
        grid=(grid_size, 1, 1), block=(block_size, 1, 1),
        args=[x, out, n_threads, scale], device=device,
    )

    expected = x * scale
    actual = out[:n]
    max_err = (actual - expected).abs().max().item()
    mean_err = (actual - expected).abs().mean().item()

    bytes_transferred = n * 8  # read + write, f32
    achieved_gbps = (bytes_transferred / (timing["avg_kernel_ms"] / 1000.0)) / 1e9

    return {
        "correct": max_err < 1e-5,
        "wrong_acc": 0 if max_err < 1e-5 else 1,
        "max_error": max_err,
        "mean_error": mean_err,
        "n_elements": n,
        "achieved_gbps": round(achieved_gbps, 2),
        "bandwidth_ratio": round(achieved_gbps / _HBM_PEAK_GBPS, 4),
        **timing,
    }


def verify_fused_rmsnorm_scale(cubin_bytes: bytes, spec: KernelSpec, *, n_rows: int = 131_072, dim: int = 32, scale: float = 1.0, device: str = "cuda:0") -> dict[str, Any]:
    assert_gpu0_only(device)
    torch.cuda.set_device(0)

    x = torch.randn((n_rows, dim), dtype=torch.float32, device=device)
    w = torch.ones(dim, dtype=torch.float32, device=device)
    out = torch.zeros_like(x)

    timing = launch_cubin_kernel(
        cubin_bytes, "fused_rmsnorm_scale_kernel",
        grid=(n_rows, 1, 1), block=(dim, 1, 1),
        args=[x, out, w, dim, scale], device=device,
    )

    rms_inv = torch.rsqrt((x ** 2).mean(dim=-1, keepdim=True) + 1e-6)
    expected = x * w * rms_inv * scale
    max_err = (out - expected).abs().max().item()
    bytes_transferred = n_rows * dim * 8 + dim * 4  # read x + write out (+ cached w)
    achieved_gbps = (bytes_transferred / (timing["avg_kernel_ms"] / 1000.0)) / 1e9

    return {
        "correct": max_err < 1e-4,
        "wrong_acc": 0 if max_err < 1e-4 else 1,
        "max_error": max_err,
        "n_elements": n_rows * dim,
        "achieved_gbps": round(achieved_gbps, 2),
        "bandwidth_ratio": round(achieved_gbps / _HBM_PEAK_GBPS, 4),
        **timing,
    }


def verify_fused_rmsnorm_v2(cubin_bytes: bytes, spec: KernelSpec, *, n_rows: int = 131_072, dim: int = 128, scale: float = 1.0, device: str = "cuda:0") -> dict[str, Any]:
    assert_gpu0_only(device)
    torch.cuda.set_device(0)

    if dim != 128:
        raise ValueError(f"fused_rmsnorm_v2 is compiled for dim=128, got dim={dim}")

    x = torch.randn((n_rows, dim), dtype=torch.float32, device=device)
    w = torch.randn(dim, dtype=torch.float32, device=device)
    out = torch.zeros_like(x)

    block_size = spec.block_size
    if block_size % 32 != 0 or block_size < 32:
        raise ValueError(f"fused_rmsnorm_v2 needs block_size >= 32 and a multiple of 32, got {block_size}")
    rows_per_block = block_size // 32
    grid_size = (n_rows + rows_per_block - 1) // rows_per_block

    timing = launch_cubin_kernel(
        cubin_bytes, "fused_rmsnorm_v2_kernel",
        grid=(grid_size, 1, 1), block=(block_size, 1, 1),
        args=[x, out, w, n_rows, scale], device=device,
    )

    rms_inv = torch.rsqrt((x ** 2).mean(dim=-1, keepdim=True) + 1e-6)
    expected = x * w * rms_inv * scale
    max_err = (out - expected).abs().max().item()
    # Honest HBM traffic: read x (n_rows*dim*4) + write out (n_rows*dim*4) + read w once (dim*4, L1/L2 cached)
    bytes_transferred = n_rows * dim * 8 + dim * 4
    achieved_gbps = (bytes_transferred / (timing["avg_kernel_ms"] / 1000.0)) / 1e9

    return {
        "correct": max_err < 1e-4,
        "wrong_acc": 0 if max_err < 1e-4 else 1,
        "max_error": max_err,
        "n_elements": n_rows * dim,
        "achieved_gbps": round(achieved_gbps, 2),
        "bandwidth_ratio": round(achieved_gbps / _HBM_PEAK_GBPS, 4),
        **timing,
    }


def verify_silu_kernel(cubin_bytes: bytes, spec: KernelSpec, *, n: int = 16_777_216, device: str = "cuda:0") -> dict[str, Any]:
    assert_gpu0_only(device)
    torch.cuda.set_device(0)

    x = torch.randn(n, dtype=torch.float32, device=device)
    out = torch.zeros(n, dtype=torch.float32, device=device)

    block_size = spec.block_size
    grid_size = (n + block_size - 1) // block_size

    timing = launch_cubin_kernel(
        cubin_bytes, "silu_kernel",
        grid=(grid_size, 1, 1), block=(block_size, 1, 1),
        args=[x, out, n], device=device,
    )

    expected = torch.nn.functional.silu(x)
    max_err = (out - expected).abs().max().item()
    mean_err = (out - expected).abs().mean().item()

    bytes_transferred = n * 8
    achieved_gbps = (bytes_transferred / (timing["avg_kernel_ms"] / 1000.0)) / 1e9

    return {
        "correct": max_err < 0.01,
        "wrong_acc": 0 if max_err < 0.01 else 1,
        "max_error": max_err,
        "mean_error": mean_err,
        "n_elements": n,
        "achieved_gbps": round(achieved_gbps, 2),
        "bandwidth_ratio": round(achieved_gbps / _HBM_PEAK_GBPS, 4),
        **timing,
    }


def verify_gelu_kernel(cubin_bytes: bytes, spec: KernelSpec, *, n: int = 16_777_216, device: str = "cuda:0") -> dict[str, Any]:
    assert_gpu0_only(device)
    torch.cuda.set_device(0)

    x = torch.randn(n, dtype=torch.float32, device=device)
    out = torch.zeros(n, dtype=torch.float32, device=device)

    block_size = spec.block_size
    grid_size = (n + block_size - 1) // block_size

    timing = launch_cubin_kernel(
        cubin_bytes, "gelu_kernel",
        grid=(grid_size, 1, 1), block=(block_size, 1, 1),
        args=[x, out, n], device=device,
    )

    expected = torch.nn.functional.gelu(x)
    max_err = (out - expected).abs().max().item()
    mean_err = (out - expected).abs().mean().item()

    bytes_transferred = n * 8
    achieved_gbps = (bytes_transferred / (timing["avg_kernel_ms"] / 1000.0)) / 1e9

    return {
        "correct": max_err < 0.05,
        "wrong_acc": 0 if max_err < 0.05 else 1,
        "max_error": max_err,
        "mean_error": mean_err,
        "n_elements": n,
        "achieved_gbps": round(achieved_gbps, 2),
        "bandwidth_ratio": round(achieved_gbps / _HBM_PEAK_GBPS, 4),
        **timing,
    }


def verify_swiglu_v4(cubin_bytes: bytes, spec: KernelSpec, *, n: int = 16_777_216, device: str = "cuda:0") -> dict[str, Any]:
    assert_gpu0_only(device)
    torch.cuda.set_device(0)

    n = (n // 4) * 4
    gate = torch.randn(n, dtype=torch.float32, device=device)
    up = torch.randn(n, dtype=torch.float32, device=device)
    out = torch.zeros(n, dtype=torch.float32, device=device)

    n_vecs = n // 4
    block_size = spec.block_size
    grid_size = (n_vecs + block_size - 1) // block_size

    timing = launch_cubin_kernel(
        cubin_bytes, "swiglu_v4_kernel",
        grid=(grid_size, 1, 1), block=(block_size, 1, 1),
        args=[gate, up, out, n_vecs], device=device,
    )

    expected = torch.nn.functional.silu(gate) * up
    max_err = (out - expected).abs().max().item()
    mean_err = (out - expected).abs().mean().item()

    # traffic: read gate + read up + write out = 3 * n * 4 bytes
    bytes_transferred = 3 * n * 4
    achieved_gbps = (bytes_transferred / (timing["avg_kernel_ms"] / 1000.0)) / 1e9

    return {
        "correct": max_err < 5e-4,
        "wrong_acc": 0 if max_err < 5e-4 else 1,
        "max_error": max_err,
        "mean_error": mean_err,
        "n_elements": n,
        "achieved_gbps": round(achieved_gbps, 2),
        "bandwidth_ratio": round(achieved_gbps / _HBM_PEAK_GBPS, 4),
        **timing,
    }


def verify_fused_softmax_row128(cubin_bytes: bytes, spec: KernelSpec, *, n_rows: int = 131_072, dim: int = 128, device: str = "cuda:0") -> dict[str, Any]:
    assert_gpu0_only(device)
    torch.cuda.set_device(0)

    if dim != 128:
        raise ValueError(f"fused_softmax_row128 is compiled for dim=128, got dim={dim}")

    x = torch.randn((n_rows, dim), dtype=torch.float32, device=device)
    out = torch.zeros_like(x)

    block_size = spec.block_size
    if block_size % 32 != 0 or block_size < 32:
        raise ValueError(f"fused_softmax_row128 needs block_size >= 32 and a multiple of 32, got {block_size}")
    rows_per_block = block_size // 32
    grid_size = (n_rows + rows_per_block - 1) // rows_per_block

    timing = launch_cubin_kernel(
        cubin_bytes, "fused_softmax_row128_kernel",
        grid=(grid_size, 1, 1), block=(block_size, 1, 1),
        args=[x, out, n_rows], device=device,
    )

    expected = torch.softmax(x, dim=-1)
    max_err = (out - expected).abs().max().item()
    # Honest HBM traffic: read x (n_rows*dim*4) + write out (n_rows*dim*4)
    bytes_transferred = n_rows * dim * 8
    achieved_gbps = (bytes_transferred / (timing["avg_kernel_ms"] / 1000.0)) / 1e9

    return {
        "correct": max_err < 1e-4,
        "wrong_acc": 0 if max_err < 1e-4 else 1,
        "max_error": max_err,
        "n_elements": n_rows * dim,
        "achieved_gbps": round(achieved_gbps, 2),
        "bandwidth_ratio": round(achieved_gbps / _HBM_PEAK_GBPS, 4),
        **timing,
    }


def verify_silu_v4(cubin_bytes: bytes, spec: KernelSpec, *, n: int = 16_777_216, device: str = "cuda:0") -> dict[str, Any]:
    assert_gpu0_only(device)
    torch.cuda.set_device(0)

    n = (n // 4) * 4
    x = torch.randn(n, dtype=torch.float32, device=device)
    out = torch.zeros(n, dtype=torch.float32, device=device)

    n_vecs = n // 4
    block_size = spec.block_size
    grid_size = (n_vecs + block_size - 1) // block_size

    timing = launch_cubin_kernel(
        cubin_bytes, "silu_v4_kernel",
        grid=(grid_size, 1, 1), block=(block_size, 1, 1),
        args=[x, out, n_vecs], device=device,
    )

    expected = torch.nn.functional.silu(x)
    max_err = (out - expected).abs().max().item()
    mean_err = (out - expected).abs().mean().item()

    # traffic: read x + write out = 2 * n * 4 bytes
    bytes_transferred = 2 * n * 4
    achieved_gbps = (bytes_transferred / (timing["avg_kernel_ms"] / 1000.0)) / 1e9

    return {
        "correct": max_err < 5e-4,
        "wrong_acc": 0 if max_err < 5e-4 else 1,
        "max_error": max_err,
        "mean_error": mean_err,
        "n_elements": n,
        "achieved_gbps": round(achieved_gbps, 2),
        "bandwidth_ratio": round(achieved_gbps / _HBM_PEAK_GBPS, 4),
        **timing,
    }


def verify_fused_rope_v4(cubin_bytes: bytes, spec: KernelSpec, *, n: int = 16_777_216, device: str = "cuda:0") -> dict[str, Any]:
    assert_gpu0_only(device)
    torch.cuda.set_device(0)

    n = (n // 4) * 4
    n_vecs = n // 4
    # x: n floats, reshaped as (n_vecs, 4) for interleaved pairs
    x = torch.randn(n, dtype=torch.float32, device=device)

    # Random angles: n//2 floats -> reshape to (n_vecs, 2) pairs
    theta = torch.randn(n // 2, dtype=torch.float32, device=device)
    # Build interleaved cs: [cos(theta_0), sin(theta_0), cos(theta_1), sin(theta_1), ...]
    # Each vec has 2 pairs, so cs has n_vecs * 4 = n elements
    # theta has n//2 elements = n_vecs * 2 (2 angles per vec)
    cos_t = torch.cos(theta).reshape(n_vecs, 2)   # (n_vecs, 2)
    sin_t = torch.sin(theta).reshape(n_vecs, 2)   # (n_vecs, 2)
    # Interleave: [cos0, sin0, cos1, sin1] per vec
    cs = torch.stack([cos_t, sin_t], dim=-1).reshape(n_vecs, 4)  # (n_vecs, 4)
    cs = cs.contiguous().flatten()

    out = torch.zeros(n, dtype=torch.float32, device=device)

    block_size = spec.block_size
    grid_size = (n_vecs + block_size - 1) // block_size

    timing = launch_cubin_kernel(
        cubin_bytes, "fused_rope_v4_kernel",
        grid=(grid_size, 1, 1), block=(block_size, 1, 1),
        args=[x, cs, out, n_vecs], device=device,
    )

    # Exact PyTorch pairwise rotation reference
    # Each vec of 4 floats = 2 complex pairs
    x_pairs = x.reshape(n_vecs, 2, 2)   # (n_vecs, 2 pairs, 2 elements)
    cos_pairs = torch.cos(theta).reshape(n_vecs, 2)  # (n_vecs, 2) -> cos for each pair
    sin_pairs = torch.sin(theta).reshape(n_vecs, 2)  # (n_vecs, 2) -> sin for each pair

    # For pair j in vec i: (x[i,j,0], x[i,j,1]) rotated by (cos[i,j], sin[i,j])
    # y0 = x0*cos - x1*sin
    # y1 = x0*sin + x1*cos
    x0 = x_pairs[:, :, 0]  # (n_vecs, 2)
    x1 = x_pairs[:, :, 1]  # (n_vecs, 2)
    expected_0 = x0 * cos_pairs - x1 * sin_pairs
    expected_1 = x0 * cos_pairs + x1 * sin_pairs  # Actually: x0*sin + x1*cos
    # Fix: y1 = x0*sin + x1*cos
    expected_1 = x0 * sin_pairs + x1 * cos_pairs

    expected = torch.stack([expected_0, expected_1], dim=-1).reshape(n_vecs, 4)
    expected = expected.flatten()

    max_err = (out - expected).abs().max().item()
    mean_err = (out - expected).abs().mean().item()

    # Honest HBM traffic: read x (n*4) + read cs (n*4) + write out (n*4) = 3*n*4
    bytes_transferred = 3 * n * 4
    achieved_gbps = (bytes_transferred / (timing["avg_kernel_ms"] / 1000.0)) / 1e9

    return {
        "correct": max_err < 1e-4,
        "wrong_acc": 0 if max_err < 1e-4 else 1,
        "max_error": max_err,
        "mean_error": mean_err,
        "n_elements": n,
        "achieved_gbps": round(achieved_gbps, 2),
        "bandwidth_ratio": round(achieved_gbps / _HBM_PEAK_GBPS, 4),
        **timing,
    }


_VERIFY_FUNCS: dict[str, Callable[..., dict[str, Any]]] = {
    "scale": verify_scale_kernel,
    "fused_rmsnorm_scale": verify_fused_rmsnorm_scale,
    "fused_rmsnorm_v2": verify_fused_rmsnorm_v2,
    "silu": verify_silu_kernel,
    "gelu": verify_gelu_kernel,
    "swiglu_v4": verify_swiglu_v4,
    "fused_softmax_row128": verify_fused_softmax_row128,
    "silu_v4": verify_silu_v4,
    "fused_rope_v4": verify_fused_rope_v4,
}


# ---------------------------------------------------------------------------
# Score / grade
# ---------------------------------------------------------------------------
def compute_score(sass_audit: dict[str, Any], correctness: dict[str, Any], compile_info: dict[str, Any]) -> dict[str, Any]:
    features = sass_audit.get("blackwell_features", {})
    features_present = sum(1 for v in features.values() if v)
    total_features = max(len(features), 1)
    sass_score = features_present / total_features

    opcode_counts = sass_audit.get("opcode_counts", {})
    interesting = sum(opcode_counts.get(k, 0) for k in ("LDG.E.128", "STG.E.128", "FFMA", "MUFU.EX2", "MUFU.RSQ", "SHFL.BFLY"))
    total = max(sass_audit.get("total_instructions", 1), 1)
    mix_score = min(interesting / total * 5.0, 1.0)

    has_spills = sass_audit.get("has_spills", False)
    compile_quality = 0.0 if has_spills else 1.0

    correct = correctness.get("correct", False)
    correctness_score = 1.0 if correct else 0.0

    bw_ratio = correctness.get("bandwidth_ratio", 0)
    bw_score = min(bw_ratio * 2.0, 1.0)

    scores = [sass_score, mix_score, compile_quality, correctness_score, bw_score]
    composite = 1.0
    for s in scores:
        composite *= max(s, 1e-6)
    composite = composite ** (1.0 / len(scores))

    if composite >= 0.9:
        grade = "A"
    elif composite >= 0.8:
        grade = "B"
    elif composite >= 0.7:
        grade = "C"
    elif composite >= 0.6:
        grade = "D"
    else:
        grade = "F"

    return {
        "sass_score": round(sass_score, 4),
        "mix_score": round(mix_score, 4),
        "compile_quality": compile_quality,
        "correctness_score": correctness_score,
        "bw_score": round(bw_score, 4),
        "composite": round(composite, 4),
        "grade": grade,
    }


# ---------------------------------------------------------------------------
# Full benchmark pipeline
# ---------------------------------------------------------------------------
def bench_one(kernel_name: str, spec: KernelSpec, *, device: str = "cuda:0", write_sass: bool = False, sass_dir: Path | None = None) -> dict[str, Any]:
    assert_gpu0_only(device)

    result: dict[str, Any] = {
        "kernel": kernel_name,
        "spec": spec_to_dict(spec),
        "spec_signature": str(hash(toggle_signature(spec))),
        "timestamp": datetime.now(ET).isoformat(),
    }

    # 1. Generate PTX
    ptx_src = generate_ptx(kernel_name, spec)
    result["ptx_source"] = ptx_src
    result["ptx_lines"] = len(ptx_src.splitlines())

    # 2. Compile
    try:
        cubin_bytes, compile_info = compile_ptx_to_cubin(ptx_src, spec)
        result["compile_info"] = compile_info
        result["compile_ok"] = True
    except Exception as e:
        result["compile_ok"] = False
        result["compile_error"] = str(e)
        result["score"] = {"composite": 0.0, "grade": "F", "error": str(e)}
        return result

    # 3. Disassemble + audit SASS
    try:
        sass_text = disassemble_cubin(cubin_bytes, spec)
        result["sass_audit"] = audit_sass(sass_text)
        if write_sass and sass_dir:
            sass_dir.mkdir(parents=True, exist_ok=True)
            sass_path = sass_dir / f"{kernel_name}_{spec.name}.sass"
            sass_path.write_text(sass_text)
            result["sass_path"] = str(sass_path)
    except Exception as e:
        result["sass_ok"] = False
        result["sass_error"] = str(e)

    # 4. Verify + measure bandwidth
    verify_fn = _VERIFY_FUNCS.get(kernel_name)
    if verify_fn:
        try:
            result["correctness"] = verify_fn(cubin_bytes, spec, device=device)
        except Exception as e:
            result["correctness"] = {"correct": False, "error": str(e)}
    else:
        result["correctness"] = {"correct": False, "error": "no verify function"}

    # 5. Score
    result["score"] = compute_score(result.get("sass_audit", {}), result.get("correctness", {}), result.get("compile_info", {}))

    return result


# ---------------------------------------------------------------------------
# Ablation
# ---------------------------------------------------------------------------
_FIXED_VEC4_KERNELS = frozenset({
    "fused_rmsnorm_v2",
    "swiglu_v4",
    "fused_softmax_row128",
    "silu_v4",
    "fused_rope_v4",
})


def run_ablation(kernel_name: str, *, device: str = "cuda:0", write_sass: bool = False, sass_dir: Path | None = None) -> list[dict[str, Any]]:
    baseline = KERNEL_PRESETS["sm120_native"]
    results = [bench_one(kernel_name, baseline, device=device, write_sass=write_sass, sass_dir=sass_dir)]

    for toggle, baseline_val in ABLATION_BASELINE_VALUES.items():
        if toggle in ("arch_target", "ptxas_path", "disasm_path"):
            continue
        if kernel_name in _FIXED_VEC4_KERNELS and toggle == "vectorization":
            continue
        if toggle not in TOGGLE_SPACE:
            continue
        for alt_val in TOGGLE_SPACE[toggle]:
            if alt_val == baseline_val:
                continue
            altered = dataclasses.replace(baseline, **{toggle: alt_val})
            r = bench_one(kernel_name, altered, device=device, write_sass=write_sass, sass_dir=sass_dir)
            r["ablation_toggle"] = toggle
            r["ablation_value"] = alt_val
            results.append(r)

    return results


# ---------------------------------------------------------------------------
# Evolutionary search
# ---------------------------------------------------------------------------
def run_evolve(kernel_name: str, *, budget: int = 4, device: str = "cuda:0", write_sass: bool = False, sass_dir: Path | None = None) -> list[dict[str, Any]]:
    import random
    baseline = KERNEL_PRESETS["sm120_native"]
    best = bench_one(kernel_name, baseline, device=device, write_sass=write_sass, sass_dir=sass_dir)
    best_score = best["score"]["composite"]
    results = [best]

    toggles = [
        k for k in TOGGLE_SPACE
        if k not in ("arch_target",) and not (kernel_name in _FIXED_VEC4_KERNELS and k == "vectorization")
    ]
    for _ in range(budget):
        n_mutations = random.randint(1, 3)
        mutated_toggles = random.sample(toggles, min(n_mutations, len(toggles)))
        changes: dict[str, Any] = {}
        for t in mutated_toggles:
            changes[t] = random.choice(TOGGLE_SPACE[t])
        candidate = dataclasses.replace(baseline, **changes)
        r = bench_one(kernel_name, candidate, device=device, write_sass=write_sass, sass_dir=sass_dir)
        r["evolve_mutations"] = changes
        results.append(r)
        if r["score"]["composite"] > best_score:
            best_score = r["score"]["composite"]
            best = r

    results.sort(key=lambda r: r["score"]["composite"], reverse=True)
    return results


# ---------------------------------------------------------------------------
# Telemetry output
# ---------------------------------------------------------------------------
def write_telemetry(results: list[dict[str, Any]], output_dir: Path = DEFAULT_TELEMETRY_DIR, *, profile_name: str = "sm120_bench") -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now(ET).strftime("%Y%m%d_%H%M%S")
    out_path = output_dir / f"kernel_arch_bench_{profile_name}_{ts}.json"
    serializable = []
    for r in results:
        r_copy = dict(r)
        r_copy.pop("ptx_source", None)
        serializable.append(r_copy)
    payload = {
        "schema": "axon.metalgym.kernel_arch_leaderboard/1",
        "generated_at_et": datetime.now(ET).strftime("%Y-%m-%d %H:%M:%S %Z"),
        "profile": profile_name,
        "ptxas": PTXAS,
        "nvdisasm": NVDISASM,
        "hbm_peak_gbps": _HBM_PEAK_GBPS,
        "results": sorted(serializable, key=lambda x: x.get("score", {}).get("composite", 0.0), reverse=True),
    }
    out_path.write_text(json.dumps(payload, indent=2, default=str))
    (output_dir / "KERNEL_ARCH_LEADERBOARD.json").write_text(json.dumps(payload, indent=2, default=str))
    md_lines = [
        "# KernelArchBench — ISA/PTX + Blackwell `sm_120` SASS Leaderboard",
        f"_generated {payload['generated_at_et']}_  (`ptxas={Path(PTXAS).name}`, peak={_HBM_PEAK_GBPS} GB/s)",
        "",
        "| Rank | Kernel | Spec | Vec | Block | Regs | SASS Insns | LDG.128 | Achieved GB/s | % Peak | Max Err | WrongAcc | Score | Grade |",
        "|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for rank, r in enumerate(payload["results"], 1):
        sp = r.get("spec", {})
        ci = r.get("compile_info", {})
        sa = r.get("sass_audit", {})
        co = r.get("correctness", {})
        sc = r.get("score", {})
        oc = sa.get("opcode_counts", {})
        wrong_acc = 0 if co.get("correct", False) else 1
        md_lines.append(
            f"| {rank} | `{r.get('kernel')}` | `{sp.get('name', '?')}` | {sp.get('vectorization', '?')} "
            f"| {sp.get('block_size', '?')} | {ci.get('registers', '?')} | {sa.get('total_instructions', '?')} "
            f"| {oc.get('LDG.E.128', 0)} | {co.get('achieved_gbps', '—')} | {round(co.get('bandwidth_ratio', 0.0) * 100.0, 1)}% "
            f"| {co.get('max_error', '—'):.2e} | {wrong_acc} | {sc.get('composite', 0.0):.4f} | {sc.get('grade', 'F')} |"
            if isinstance(co.get("max_error"), (int, float))
            else f"| {rank} | `{r.get('kernel')}` | `{sp.get('name', '?')}` | {sp.get('vectorization', '?')} "
            f"| {sp.get('block_size', '?')} | {ci.get('registers', '?')} | {sa.get('total_instructions', '?')} "
            f"| {oc.get('LDG.E.128', 0)} | {co.get('achieved_gbps', '—')} | {round(co.get('bandwidth_ratio', 0.0) * 100.0, 1)}% "
            f"| — | {wrong_acc} | {sc.get('composite', 0.0):.4f} | {sc.get('grade', 'F')} |"
        )
    (output_dir / "KERNEL_ARCH_LEADERBOARD.md").write_text("\n".join(md_lines) + "\n")
    return out_path


# ---------------------------------------------------------------------------
# Self-test
# ---------------------------------------------------------------------------
def self_test() -> int:
    print("=" * 72)
    print("kernel_arch_bench self-test")
    print("=" * 72)

    failures = 0
    spec = KERNEL_PRESETS["sm120_native"]

    for kernel_name in _KERNEL_GENERATORS:
        print(f"\n--- {kernel_name} ---")

        # 1. Generate PTX
        ptx_src = generate_ptx(kernel_name, spec)
        print(f"  PTX generated: {len(ptx_src)} bytes, {len(ptx_src.splitlines())} lines")

        # 2. Compile
        try:
            cubin_bytes, compile_info = compile_ptx_to_cubin(ptx_src, spec)
            print(f"  Compiled OK: regs={compile_info.get('registers', '?')}, "
                  f"smem={compile_info.get('smem_bytes', '?')}, "
                  f"time={compile_info.get('compile_time_ms', '?')}ms")
        except Exception as e:
            print(f"  COMPILE FAILED: {e}")
            failures += 1
            continue

        # 3. Disassemble + audit
        try:
            sass_text = disassemble_cubin(cubin_bytes, spec)
            audit = audit_sass(sass_text)
            print(f"  SASS: {audit['total_instructions']} instructions, "
                  f"spills={audit['spill_stores']}st/{audit['spill_loads']}ld")
            for op_name, count in audit["opcode_counts"].items():
                if count > 0:
                    print(f"    {op_name}: {count}")
        except Exception as e:
            print(f"  DISASM FAILED: {e}")
            failures += 1
            continue

        # 4. Verify correctness
        try:
            verify_fn = _VERIFY_FUNCS.get(kernel_name)
            if verify_fn:
                correctness = verify_fn(cubin_bytes, spec, device="cuda:0")
                print(f"  Correctness: correct={correctness['correct']}, "
                      f"wrong_acc={correctness.get('wrong_acc', 0)}, "
                      f"max_err={correctness.get('max_error', '?')}")
                if "achieved_gbps" in correctness:
                    print(f"  Bandwidth: {correctness['achieved_gbps']} GB/s "
                          f"({correctness.get('bandwidth_ratio', 0)*100:.1f}% of peak)")
                if not correctness.get("correct", False) or correctness.get("wrong_acc", 0) != 0:
                    print(f"  CORRECTNESS FAILED for {kernel_name}")
                    failures += 1
            else:
                print(f"  No verify function for {kernel_name}")
                correctness = {"correct": False}
                failures += 1
        except Exception as e:
            print(f"  VERIFY FAILED: {e}")
            failures += 1
            continue

        # 5. Score
        score = compute_score(audit, correctness, compile_info)
        print(f"  Score: composite={score['composite']}, grade={score['grade']}")

    # 6. Safety guard
    print("\n--- Safety guard test ---")
    for bad_dev in ("cuda:1", "cere-t4", "gpu1", ":18307"):
        try:
            assert_gpu0_only(bad_dev)
            print(f"  FAIL: {bad_dev} was not refused!")
            failures += 1
        except ValueError:
            print(f"  OK: {bad_dev} refused")

    try:
        assert_gpu0_only("cuda:0")
        print("  OK: cuda:0 accepted")
    except ValueError:
        print("  FAIL: cuda:0 was refused!")
        failures += 1

    # 7. Quick ablation test
    print("\n--- Quick ablation test (scale, 2 toggles) ---")
    baseline = KERNEL_PRESETS["sm120_native"]
    for toggle, val in [("vectorization", 1), ("fast_math", False)]:
        altered = dataclasses.replace(baseline, **{toggle: val})
        r = bench_one("scale", altered, device="cuda:0")
        print(f"  {toggle}={val}: grade={r['score']['grade']}, composite={r['score']['composite']}")

    print("\n" + "=" * 72)
    if failures == 0:
        print(f"SELF-TEST PASSED: all {len(_KERNEL_GENERATORS)} kernels OK")
    else:
        print(f"SELF-TEST FAILED: {failures} failures")
    print("=" * 72)
    return 0 if failures == 0 else 1


# ---------------------------------------------------------------------------
# Main CLI
# ---------------------------------------------------------------------------
def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--self-test", action="store_true", help="Run self-test")
    parser.add_argument("--profile", type=str, default="sm120_native", help="Kernel preset profile")
    parser.add_argument("--device", type=str, default="cuda:0", help="CUDA device (GPU 0 only)")
    parser.add_argument("--kernels", type=str, default="all", help="Comma-separated kernel names or 'all'")
    parser.add_argument("--ablate", type=str, default=None, help="Run ablation on this toggle")
    parser.add_argument("--evolve", action="store_true", help="Run evolutionary search")
    parser.add_argument("--evolve-budget", type=int, default=4, help="Evolution budget")
    parser.add_argument("--write", action="store_true", help="Write telemetry output")
    parser.add_argument("--write-sass", action="store_true", help="Write SASS files")
    parser.add_argument("--output-dir", type=str, default=str(DEFAULT_TELEMETRY_DIR), help="Telemetry output dir")

    args = parser.parse_args()

    if args.self_test:
        return self_test()

    assert_gpu0_only(args.device)
    torch.cuda.set_device(0)

    if args.kernels == "all":
        kernel_names = list(_KERNEL_GENERATORS.keys())
    else:
        kernel_names = args.kernels.split(",")

    spec = KERNEL_PRESETS.get(args.profile, KERNEL_PRESETS["sm120_native"])
    output_dir = Path(args.output_dir)
    sass_dir = output_dir / "sass" if args.write_sass else None

    all_results: list[dict[str, Any]] = []

    if args.ablate:
        print(f"Running ablation on toggle: {args.ablate}")
        for kernel_name in kernel_names:
            results = run_ablation(kernel_name, device=args.device, write_sass=args.write_sass, sass_dir=sass_dir)
            all_results.extend(results)
    elif args.evolve:
        print(f"Running evolutionary search (budget={args.evolve_budget})")
        for kernel_name in kernel_names:
            results = run_evolve(kernel_name, budget=args.evolve_budget, device=args.device, write_sass=args.write_sass, sass_dir=sass_dir)
            all_results.extend(results)
    else:
        print(f"Running benchmark: kernels={kernel_names}, profile={args.profile}")
        for kernel_name in kernel_names:
            r = bench_one(kernel_name, spec, device=args.device, write_sass=args.write_sass, sass_dir=sass_dir)
            all_results.append(r)
            score = r["score"]
            bw = r.get("correctness", {}).get("achieved_gbps", "?")
            print(f"  {kernel_name}: grade={score['grade']} composite={score['composite']} bw={bw} GB/s")

    # Leaderboard
    print("\n" + "=" * 72)
    print(f"{'Kernel':<25} {'Grade':<6} {'Score':<8} {'BW (GB/s)':<12} {'Correct':<8}")
    print("-" * 72)
    for r in sorted(all_results, key=lambda x: x["score"]["composite"], reverse=True):
        score = r["score"]
        bw = r.get("correctness", {}).get("achieved_gbps", "N/A")
        correct = r.get("correctness", {}).get("correct", False)
        print(f"{r['kernel']:<25} {score['grade']:<6} {score['composite']:<8.4f} {str(bw):<12} {str(correct):<8}")

    if args.write:
        out_path = write_telemetry(all_results, output_dir, profile_name=args.profile)
        print(f"\nTelemetry written to: {out_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())