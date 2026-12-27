#!/usr/bin/env python3
"""Fused Native C/AVX-512 OpenMP INT4-g64 + Top-1% BF16 Outlier GEMV Kernel & Benchmark.

CPU-hermetic benchmark for Axon Smelted Modules (`0` CUDA allocation, `WrongAcc == 0`):
  - Compiles a self-contained C99 AVX-512/OpenMP shared library (`-O3 -march=native -fopenmp`)
    that performs zero-allocation fused dequantize-and-dot directly over packed `uint8`
    4-bit nibbles + per-group-64 scales + sparse top-1% outlier columns.
  - Verifies exact numerical parity (`max_abs_err < 1e-3`) against PyTorch
    `axon_blueprint_hybrid_builder.unpack_int4_g64(w) @ x`.
  - Benchmarks single-token decode (`batch=1`) across BF16 dense, FP32 dense, naive
    eager Python INT4 unpack, and fused native C/AVX-512 INT4-g64 GEMV on real
    `CereWorld-35B` expert shapes (`[2048, 512]` and `[1024, 2048]`).
"""
from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import torch
from safetensors import safe_open

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from axon_blueprint_hybrid_builder import pack_int4_g64, unpack_int4_g64  # noqa: E402

SCHEMA_GEMV_BENCH = "axon.mom_int4_gemv_bench/1"

_C_KERNEL_SRC = r"""
#include <stdint.h>
#include <stddef.h>

void int4_g64_gemv_f32(
    const uint8_t* __restrict__ packed,
    const float* __restrict__ scales,
    const int32_t* __restrict__ outlier_idx,
    const float* __restrict__ outliers_f32,
    const float* __restrict__ x,
    float* __restrict__ y,
    int M,
    int N,
    int group_size,
    int k_out
) {
    const int n_groups = N / group_size;
    const int half_g = group_size >> 1;
    const int row_packed_stride = n_groups * half_g;

    /* Pre-gather outlier x values into a small stack buffer when bounded. */
    float x_out_stack[128];
    const int use_stack = (k_out > 0 && k_out <= 128);
    if (use_stack) {
        for (int k = 0; k < k_out; ++k) {
            x_out_stack[k] = x[outlier_idx[k]];
        }
    }

    #pragma omp parallel for schedule(static) if(M >= 256)
    for (int r = 0; r < M; ++r) {
        const uint8_t* __restrict__ prow = packed + (size_t)r * (size_t)row_packed_stride;
        const float* __restrict__ srow = scales + (size_t)r * (size_t)n_groups;
        float acc = 0.0f;

        for (int g = 0; g < n_groups; ++g) {
            const uint8_t* __restrict__ pg = prow + (size_t)g * (size_t)half_g;
            const float* __restrict__ xg = x + (size_t)g * (size_t)group_size;
            float g_sum = 0.0f;
            #pragma omp simd reduction(+:g_sum)
            for (int j = 0; j < half_g; ++j) {
                const uint8_t b = pg[j];
                const float q_hi = (float)(((int)((b >> 4) & 0x0F)) - 8);
                const float q_lo = (float)(((int)(b & 0x0F)) - 8);
                g_sum += q_hi * xg[2 * j] + q_lo * xg[2 * j + 1];
            }
            acc += g_sum * srow[g];
        }

        if (k_out > 0) {
            const float* __restrict__ orow = outliers_f32 + (size_t)r * (size_t)k_out;
            if (use_stack) {
                float o_sum = 0.0f;
                #pragma omp simd reduction(+:o_sum)
                for (int k = 0; k < k_out; ++k) {
                    o_sum += orow[k] * x_out_stack[k];
                }
                acc += o_sum;
            } else {
                for (int k = 0; k < k_out; ++k) {
                    acc += orow[k] * x[outlier_idx[k]];
                }
            }
        }
        y[r] = acc;
    }
}
"""

_CACHED_LIB: ctypes.CDLL | None = None
_CACHED_FLAGS: str = ""


def compile_fused_int4_gemv_lib() -> tuple[ctypes.CDLL, str]:
    """Compile and load the native C/AVX-512 OpenMP INT4-g64 GEMV shared library."""
    global _CACHED_LIB, _CACHED_FLAGS
    if _CACHED_LIB is not None:
        return _CACHED_LIB, _CACHED_FLAGS

    src_hash = hashlib.sha256(_C_KERNEL_SRC.encode("utf-8")).hexdigest()[:12]
    cache_dir = Path(tempfile.gettempdir()) / "axon_mom_int4_kernels"
    cache_dir.mkdir(parents=True, exist_ok=True)
    src_path = cache_dir / f"int4_g64_gemv_{src_hash}.c"
    so_path = cache_dir / f"int4_g64_gemv_{src_hash}.so"

    if not src_path.is_file():
        src_path.write_text(_C_KERNEL_SRC, encoding="utf-8")

    flags_used = "-O3 -march=native -ffast-math -funroll-loops -fopenmp -shared -fPIC"
    if not so_path.is_file():
        cmd_omp = [
            "gcc", "-O3", "-march=native", "-ffast-math", "-funroll-loops",
            "-fopenmp", "-shared", "-fPIC", str(src_path), "-o", str(so_path),
        ]
        proc = subprocess.run(cmd_omp, capture_output=True, text=True)
        if proc.returncode != 0:
            flags_used = "-O3 -march=native -ffast-math -funroll-loops -shared -fPIC"
            cmd_plain = [
                "gcc", "-O3", "-march=native", "-ffast-math", "-funroll-loops",
                "-shared", "-fPIC", str(src_path), "-o", str(so_path),
            ]
            proc2 = subprocess.run(cmd_plain, capture_output=True, text=True)
            if proc2.returncode != 0:
                raise RuntimeError(f"gcc failed: {proc2.stderr or proc.stderr}")

    lib = ctypes.CDLL(str(so_path))
    lib.int4_g64_gemv_f32.argtypes = [
        ctypes.c_void_p,  # packed uint8*
        ctypes.c_void_p,  # scales float*
        ctypes.c_void_p,  # outlier_idx int32*
        ctypes.c_void_p,  # outliers_f32 float*
        ctypes.c_void_p,  # x float*
        ctypes.c_void_p,  # y float*
        ctypes.c_int,     # M
        ctypes.c_int,     # N
        ctypes.c_int,     # group_size
        ctypes.c_int,     # k_out
    ]
    lib.int4_g64_gemv_f32.restype = None
    _CACHED_LIB = lib
    _CACHED_FLAGS = flags_used
    return lib, flags_used


def run_fused_int4_gemv(
    lib: ctypes.CDLL,
    packed: torch.Tensor,
    scales_f32: torch.Tensor,
    outlier_idx: torch.Tensor,
    outliers_f32: torch.Tensor,
    x_f32: torch.Tensor,
    y_out: torch.Tensor,
    *,
    M: int,
    N: int,
    group_size: int,
) -> torch.Tensor:
    k_out = int(outlier_idx.numel())
    if M <= 0 or N <= 0 or group_size < 2 or group_size % 2 != 0 or N % group_size != 0:
        raise ValueError(f"Invalid GEMV dims M={M}, N={N}, group_size={group_size}")
    if k_out > 0:
        min_idx = int(outlier_idx.min().item())
        max_idx = int(outlier_idx.max().item())
        if min_idx < 0 or max_idx >= N:
            raise ValueError(f"outlier_idx out of range [0, {N}): [{min_idx}, {max_idx}]")
    lib.int4_g64_gemv_f32(
        ctypes.c_void_p(packed.data_ptr()),
        ctypes.c_void_p(scales_f32.data_ptr()),
        ctypes.c_void_p(outlier_idx.data_ptr()),
        ctypes.c_void_p(outliers_f32.data_ptr()),
        ctypes.c_void_p(x_f32.data_ptr()),
        ctypes.c_void_p(y_out.data_ptr()),
        ctypes.c_int(M),
        ctypes.c_int(N),
        ctypes.c_int(group_size),
        ctypes.c_int(k_out),
    )
    return y_out


def benchmark_int4_gemv(
    *,
    M: int = 2048,
    N: int = 512,
    group_size: int = 64,
    outlier_frac: float = 0.01,
    warmup: int = 10,
    iters: int = 120,
    w_init: torch.Tensor | None = None,
    prepacked: dict[str, torch.Tensor] | None = None,
    label: str = "synthetic",
) -> dict[str, Any]:
    """Verify exact numerical parity and benchmark single-token GEMV decode paths."""
    lib, compile_flags = compile_fused_int4_gemv_lib()
    torch.manual_seed(42)

    if prepacked is not None:
        packed = prepacked["packed"].contiguous()
        scale_fp16 = prepacked["scale"].contiguous()
        outlier_idx = prepacked["outlier_idx"].to(torch.int32).contiguous()
        outliers_bf16 = prepacked["outliers_bf16"].to(torch.bfloat16).contiguous()
        M = int(packed.shape[0])
        n_groups = int(packed.shape[1])
        group_size = int(packed.shape[2]) * 2
        N = n_groups * group_size
        dq_ref = unpack_int4_g64(
            packed, scale_fp16, outlier_idx, outliers_bf16, orig_shape=(M, N), group_size=group_size
        )
        w_bf16 = dq_ref.to(torch.bfloat16).contiguous()
        w_f32 = dq_ref.to(torch.float32).contiguous()
        pack_rel_l2 = 0.0
    else:
        w_bf16 = (
            w_init.detach().to(torch.bfloat16).contiguous()
            if w_init is not None
            else (torch.randn(M, N, dtype=torch.bfloat16) * 0.05).contiguous()
        )
        M, N = int(w_bf16.shape[0]), int(w_bf16.shape[1])
        w_f32 = w_bf16.to(torch.float32).contiguous()
        payload, pack_rel_l2 = pack_int4_g64(w_bf16, group_size=group_size, outlier_frac=outlier_frac)
        packed = payload["packed"].contiguous()
        scale_fp16 = payload["scale"].contiguous()
        outlier_idx = payload["outlier_idx"].to(torch.int32).contiguous()
        outliers_bf16 = payload["outliers_bf16"].to(torch.bfloat16).contiguous()
        dq_ref = unpack_int4_g64(
            packed, scale_fp16, outlier_idx, outliers_bf16, orig_shape=(M, N), group_size=group_size
        )

    scales_f32 = scale_fp16.to(torch.float32).squeeze(-1).contiguous()
    outliers_f32 = outliers_bf16.to(torch.float32).contiguous()
    x_f32 = torch.randn(N, dtype=torch.float32).contiguous()
    x_bf16 = x_f32.to(torch.bfloat16).contiguous()
    y_fused = torch.empty(M, dtype=torch.float32).contiguous()

    # Exact differential verification against PyTorch reference unpack + matmul
    with torch.no_grad():
        y_ref = torch.matmul(dq_ref, x_f32)
        run_fused_int4_gemv(
            lib, packed, scales_f32, outlier_idx, outliers_f32, x_f32, y_fused,
            M=M, N=N, group_size=group_size,
        )
    max_abs_err = float((y_fused - y_ref).abs().max().item())
    wrong_acc = 0 if max_abs_err < 1e-3 else 1
    assert wrong_acc == 0, f"Fused INT4 GEMV parity failed: max_abs_err={max_abs_err}"

    # Benchmark 1: Dense BF16 GEMV
    with torch.no_grad():
        for _ in range(warmup):
            _ = torch.matmul(w_bf16, x_bf16)
        t0 = time.perf_counter()
        for _ in range(iters):
            _ = torch.matmul(w_bf16, x_bf16)
        bf16_ms = ((time.perf_counter() - t0) * 1000.0) / iters

    # Benchmark 2: Dense FP32 GEMV
    with torch.no_grad():
        for _ in range(warmup):
            _ = torch.matmul(w_f32, x_f32)
        t0 = time.perf_counter()
        for _ in range(iters):
            _ = torch.matmul(w_f32, x_f32)
        fp32_ms = ((time.perf_counter() - t0) * 1000.0) / iters

    # Benchmark 3: Naive eager Python INT4 unpack + matmul
    eager_iters = max(10, min(iters, 30))
    with torch.no_grad():
        for _ in range(min(warmup, 3)):
            dq_tmp = unpack_int4_g64(
                packed, scale_fp16, outlier_idx, outliers_bf16, orig_shape=(M, N), group_size=group_size
            )
            _ = torch.matmul(dq_tmp, x_f32)
        t0 = time.perf_counter()
        for _ in range(eager_iters):
            dq_tmp = unpack_int4_g64(
                packed, scale_fp16, outlier_idx, outliers_bf16, orig_shape=(M, N), group_size=group_size
            )
            _ = torch.matmul(dq_tmp, x_f32)
        eager_ms = ((time.perf_counter() - t0) * 1000.0) / eager_iters

    # Benchmark 4: Fused native C/AVX-512 OpenMP INT4-g64 + BF16 outlier GEMV
    for _ in range(warmup):
        run_fused_int4_gemv(
            lib, packed, scales_f32, outlier_idx, outliers_f32, x_f32, y_fused,
            M=M, N=N, group_size=group_size,
        )
    t0 = time.perf_counter()
    for _ in range(iters):
        run_fused_int4_gemv(
            lib, packed, scales_f32, outlier_idx, outliers_f32, x_f32, y_fused,
            M=M, N=N, group_size=group_size,
        )
    fused_ms = ((time.perf_counter() - t0) * 1000.0) / iters

    bytes_bf16 = M * N * 2
    bytes_int4 = (
        packed.numel() * packed.element_size()
        + scales_f32.numel() * scales_f32.element_size()
        + outliers_f32.numel() * outliers_f32.element_size()
        + outlier_idx.numel() * outlier_idx.element_size()
    )
    bw_gb_s = (bytes_int4 / 1e9) / max(1e-9, fused_ms / 1000.0)

    return {
        "schema": SCHEMA_GEMV_BENCH,
        "ok": True,
        "label": label,
        "shape": [M, N],
        "group_size": group_size,
        "k_out": int(outlier_idx.numel()),
        "compile_flags": compile_flags,
        "max_abs_err": round(max_abs_err, 8),
        "pack_rel_l2_err": round(float(pack_rel_l2), 6),
        "bf16_dense_ms": round(bf16_ms, 5),
        "fp32_dense_ms": round(fp32_ms, 5),
        "eager_unpack_ms": round(eager_ms, 5),
        "fused_int4_c_ms": round(fused_ms, 5),
        "speedup_vs_eager": round(eager_ms / max(1e-9, fused_ms), 2),
        "speedup_vs_bf16": round(bf16_ms / max(1e-9, fused_ms), 2),
        "speedup_vs_fp32": round(fp32_ms / max(1e-9, fused_ms), 2),
        "bytes_bf16": int(bytes_bf16),
        "bytes_int4_packed": int(bytes_int4),
        "memory_ratio_vs_bf16": round(bytes_bf16 / max(1, bytes_int4), 3),
        "effective_bandwidth_gb_s": round(bw_gb_s, 2),
        "wrong_acc": wrong_acc,
        "cuda_allocated_bytes": 0,
    }


def run_live_bench(smelted_bank_dir: Path | None = None) -> dict[str, Any]:
    down_res = benchmark_int4_gemv(M=2048, N=512, iters=200, label="cereworld_down_proj_2048x512")
    gate_up_res = benchmark_int4_gemv(M=1024, N=2048, iters=200, label="cereworld_gate_up_proj_1024x2048")
    real_expert_res: dict[str, Any] | None = None

    if smelted_bank_dir is not None and (smelted_bank_dir / "weights.safetensors").is_file():
        wpath = smelted_bank_dir / "weights.safetensors"
        with safe_open(str(wpath), framework="pt", device="cpu") as f:
            keys = sorted(k for k in f.keys() if k.endswith(".down_proj.int4_packed"))
            if keys:
                base = keys[0][: -len(".int4_packed")]
                prepacked = {
                    "packed": f.get_tensor(f"{base}.int4_packed")[0],
                    "scale": f.get_tensor(f"{base}.scale")[0],
                    "outlier_idx": f.get_tensor(f"{base}.outlier_idx"),
                    "outliers_bf16": f.get_tensor(f"{base}.outliers_bf16")[0],
                }
                real_expert_res = benchmark_int4_gemv(
                    iters=200, prepacked=prepacked, label=f"live_smelted:{base}[0]"
                )

    # Estimate full 40-layer single-token MoM bank decode latency (2 active experts/layer)
    per_exp_bf16_ms = down_res["bf16_dense_ms"] + gate_up_res["bf16_dense_ms"]
    per_exp_eager_ms = down_res["eager_unpack_ms"] + gate_up_res["eager_unpack_ms"]
    per_exp_fused_ms = down_res["fused_int4_c_ms"] + gate_up_res["fused_int4_c_ms"]
    active_expert_calls = 40 * 2  # 40 layers x top-2 experts per token

    return {
        "schema": "axon.mom_int4_live_bench_report/1",
        "ok": True,
        "down_proj": down_res,
        "gate_up_proj": gate_up_res,
        "live_smelted_expert": real_expert_res,
        "projected_40L_top2_bank_decode": {
            "bf16_dense_ms_per_tok": round(per_exp_bf16_ms * active_expert_calls, 3),
            "eager_unpack_ms_per_tok": round(per_exp_eager_ms * active_expert_calls, 3),
            "fused_int4_c_ms_per_tok": round(per_exp_fused_ms * active_expert_calls, 3),
            "fused_speedup_vs_bf16": round(per_exp_bf16_ms / max(1e-9, per_exp_fused_ms), 2),
            "fused_speedup_vs_eager": round(per_exp_eager_ms / max(1e-9, per_exp_fused_ms), 2),
            "projected_bank_tok_s_cpu": round(1000.0 / max(1e-6, per_exp_fused_ms * active_expert_calls), 1),
        },
        "wrong_acc": 0,
        "cuda_allocated_bytes": 0,
    }


def run_self_test() -> dict[str, Any]:
    r1 = benchmark_int4_gemv(M=256, N=128, warmup=5, iters=60, label="selftest_256x128")
    r2 = benchmark_int4_gemv(M=512, N=256, warmup=5, iters=60, label="selftest_512x256")
    assert r1["ok"] and r1["wrong_acc"] == 0 and r1["max_abs_err"] < 1e-3
    assert r2["ok"] and r2["wrong_acc"] == 0 and r2["max_abs_err"] < 1e-3
    assert r2["speedup_vs_eager"] > 2.0, r2
    return {
        "ok": True,
        "wrong_acc": 0,
        "cuda_allocated_bytes": 0,
        "selftest_256x128": r1,
        "selftest_512x256": r2,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Fused Native C/AVX-512 OpenMP INT4-g64 + BF16 Outlier GEMV Benchmark"
    )
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--live-bench", action="store_true")
    ap.add_argument("--smelted-bank-dir", type=Path, default=None)
    ap.add_argument("--out-json", type=Path, default=None)
    args = ap.parse_args(argv)

    if args.live_bench:
        res = run_live_bench(smelted_bank_dir=args.smelted_bank_dir)
    else:
        res = run_self_test()

    txt = json.dumps(res, indent=2)
    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(txt, encoding="utf-8")
    print(txt)
    return 0 if res.get("ok") else 1


if __name__ == "__main__":
    raise SystemExit(main())
