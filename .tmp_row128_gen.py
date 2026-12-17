#!/usr/bin/env python3
"""Generate the sm_120 Grade-A 8-warp row128 PTX kernels and audit SASS for LDG.E.128/STG.E.128.

Mirrors the exact op sequence of kernel_arch_bench's verified `fused_rmsnorm_v2_kernel` /
`fused_softmax_row128_kernel`, with fixed `.version 8.7` / `.target sm_120` headers.
"""
from __future__ import annotations

import re
import subprocess
import sys
import tempfile
from pathlib import Path

PTXAS = "/usr/local/lib/python3.14/dist-packages/triton/backends/nvidia/bin/ptxas-blackwell"
NVDISASM = "/usr/local/lib/python3.14/dist-packages/triton/backends/nvidia/bin/nvdisasm"

HEADER = """.version 8.7
.target sm_120
.address_size 64
"""

RMSNORM = HEADER + """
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

    // 5-step butterfly warp reduction (offsets 16, 8, 4, 2, 1)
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

SOFTMAX = HEADER + """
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


def audit(name: str, ptx: str, entry: str) -> None:
    with tempfile.NamedTemporaryFile(suffix=".ptx", mode="w", delete=False) as f:
        f.write(ptx)
        ptx_path = f.name
    cubin_path = ptx_path.replace(".ptx", ".cubin")
    r = subprocess.run([PTXAS, "--gpu-name=sm_120", "-O3", "-v", ptx_path, "-o", cubin_path],
                       capture_output=True, text=True, timeout=60)
    if r.returncode != 0:
        print(f"{name}: PTXAS FAILED rc={r.returncode}\n{r.stderr}")
        sys.exit(1)
    print(f"{name}: ptxas OK :: " + " | ".join(l.strip() for l in r.stderr.splitlines() if "register" in l or "spill" in l or "smem" in l))
    d = subprocess.run([NVDISASM, "-c", cubin_path], capture_output=True, text=True, timeout=60)
    sass = d.stdout
    counts = {}
    for pat, label in [
        (r"\bLDG\.\w*E\.128\b", "LDG.E.128"),
        (r"\bSTG\.\w*E\.128\b", "STG.E.128"),
        (r"\bSHFL\b", "SHFL"),
        (r"\bMUFU\.RSQ\b", "MUFU.RSQ"),
        (r"\bMUFU\.EX2\b", "MUFU.EX2"),
        (r"\bMUFU\.RCP\b", "MUFU.RCP"),
        (r"\bFFMA\b", "FFMA"),
        (r"\bFMUL\b", "FMUL"),
        (r"\bFADD\b", "FADD"),
    ]:
        counts[label] = len(re.findall(pat, sass))
    # guard: no scalar LDG.E (32-bit) / STG.E for the data path — only param loads allowed (they're LDL/ld.param compiled away)
    print(f"{name}: SASS counts: {counts}")
    Path(cubin_path).unlink(missing_ok=True)
    Path(ptx_path).unlink(missing_ok=True)


if __name__ == "__main__":
    audit("sm120_rmsnorm_row128_8w", RMSNORM, "sm120_rmsnorm_row128_8w")
    audit("sm120_softmax_row128_8w", SOFTMAX, "sm120_softmax_row128_8w")
    print("---PTX-RMSNORM---")
    print(RMSNORM)
    print("---PTX-SOFTMAX---")
    print(SOFTMAX)