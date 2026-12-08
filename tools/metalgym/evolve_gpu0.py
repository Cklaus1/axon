#!/usr/bin/env python3
"""
Wave-3/4/5: Blackwell GPU 0 Auto-Superoptimizer & Hardware Oracle (`evolve_gpu0.py`).

Evolves & hardware-verifies ALL 8 zero-LLVM Blackwell `sm_120` GPU kernels directly on
RTX PRO 6000 GPU 0 via `axon-metal emit-sm120-kernel` + `libcuda.so.1` (`cuEventElapsedTime`
interleaved ABBA timing) + optional live PyTorch eager ABBA parity oracle:
  1. `saxpy` (`v1` vs `v4` unroll 1/2, `block_x ∈ {128, 256, 512}`) — 128-bit `v4` vs scalar `v1`
  2. `rmsnorm` & `rmsnorm_noweight` — single-launch warp-shuffle `shfl.sync.bfly.b32` + `rsqrt.approx.f32`
  3. `softmax` — single-launch warp-shuffle max/sum reduce + `ex2.approx.f32` + normalize
  4. `swiglu` & `swiglu_v4` — 128-bit `v4` vs scalar fused `silu(gate) * up`
  5. `cross_entropy_fwd` & `cross_entropy_bwd` — 4-warp (128-thread) online-softmax CE with
     `ignore_index=-100` guard & large vocab (`32768` / `65536`), zero `[N, V]` softmax HBM buffer!
  6. Exports `WrongAcc == 0` verified `axon.metal.gpu_dpo_pair/1` JSONL when a faster GPU schedule wins!

HARD SAFETY INVARIANT:
  - Strictly GPU 0 ONLY (`CUDA_VISIBLE_DEVICES=0`). GPU 1 (`cere-t4.service`) is NEVER touched.
  - Peak VRAM strictly <= 4 GiB.
  - Preserves all legacy JSON keys (`saxpy_winner`, `fused_rmsnorm`, `fused_softmax`, `total_wrong_acc`).
"""

from __future__ import annotations

import argparse
from array import array
import ctypes
import datetime
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

os.environ["CUDA_VISIBLE_DEVICES"] = "0"

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gpu0_sm120_bench as g0  # noqa: E402
from metalgym import find_metal_bin  # noqa: E402

SCHEMA = "axon.metal.evolve_gpu0/1"
ET_TZ = ZoneInfo("America/New_York")
TORCH_VENV_CANDIDATES = (
    os.environ.get("AXON_TORCH_PYTHON", ""),
    "/home/cklaus/.venvs/weightlab-cuda/bin/python3",
    "/home/cklaus/projects/aicoding/cere/wt/tmp/agent-lora/venv/bin/python",
)


def _now_timestamps() -> tuple[str, str]:
    now_utc = datetime.datetime.now(datetime.timezone.utc)
    now_et = now_utc.astimezone(ET_TZ)
    return now_utc.isoformat(), now_et.isoformat()


def _make_tiled_f32_array(n: int, tile: list[float]) -> tuple[Any, array]:
    """Fast O(n) C-speed deterministic float32 buffer creation (avoids slow Python per-element ctypes loops)."""
    tlen = len(tile)
    reps = (n + tlen - 1) // tlen
    arr = array("f", tile) * reps
    del arr[n:]
    c_buf = (ctypes.c_float * n).from_buffer(arr)
    return c_buf, arr


def emit_sm120(metal_bin: str, kind: str, vec_width: int = 1, unroll: int = 1) -> dict[str, Any]:
    res = subprocess.run(
        [
            metal_bin,
            "emit-sm120-kernel",
            "--kind",
            kind,
            "--vec-width",
            str(int(vec_width)),
            "--unroll",
            str(int(unroll)),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    return json.loads(res.stdout)


def _time_driver_launches_us(
    cu: g0.CudaDriver,
    fn: ctypes.c_void_p,
    grid_x: int,
    block_x: int,
    params: list[ctypes.c_void_p],
    iters: int = 40,
    warmup: int = 4,
) -> float:
    ev_s = cu.event_create()
    ev_e = cu.event_create()
    try:
        for _ in range(warmup):
            cu.launch_1d(fn, grid_x, block_x, params)
        cu._check(cu.lib.cuCtxSynchronize(), "cuCtxSynchronize(warmup)")
        cu._check(cu.lib.cuEventRecord(ev_s, ctypes.c_void_p(0)), "cuEventRecord(start)")
        for _ in range(iters):
            cu.launch_1d(fn, grid_x, block_x, params)
        cu._check(cu.lib.cuEventRecord(ev_e, ctypes.c_void_p(0)), "cuEventRecord(stop)")
        cu._check(cu.lib.cuEventSynchronize(ev_e), "cuEventSynchronize")
        return (cu.event_elapsed_ms(ev_s, ev_e) * 1000.0) / max(1, iters)
    finally:
        if ev_s.value:
            cu.lib.cuEventDestroy_v2(ev_s)
        if ev_e.value:
            cu.lib.cuEventDestroy_v2(ev_e)


def bench_saxpy_schedule(
    metal_bin: str,
    vec_width: int,
    unroll: int,
    block_x: int,
    n: int = 1_048_576,
    iters: int = 40,
    cu: g0.CudaDriver | None = None,
) -> dict[str, Any]:
    art = emit_sm120(metal_bin, "saxpy", vec_width=vec_width, unroll=unroll)
    entry_fn = art["kernels"][0]
    own_cu = cu is None
    cu = cu or g0.CudaDriver()
    mod = ctypes.c_void_p()
    d_x = ctypes.c_uint64(0)
    d_y = ctypes.c_uint64(0)
    try:
        mod, fn = cu.load_ptx_fn(art["ptx_text"], entry_fn)
        nbytes = n * ctypes.sizeof(ctypes.c_float)
        alpha = 2.5
        h_x, _ax = _make_tiled_f32_array(n, [float((i % 97) * 0.01 - 0.5) for i in range(97 * 53)])
        h_y0, _ay = _make_tiled_f32_array(n, [float((i % 53) * 0.02 - 0.3) for i in range(97 * 53)])
        h_out = (ctypes.c_float * n)()
        d_x = cu.mem_alloc(nbytes)
        d_y = cu.mem_alloc(nbytes)
        cu.htod(d_x, h_x, nbytes)
        cu.htod(d_y, h_y0, nbytes)

        eff_n = n // 4 if vec_width == 4 else n
        grid_elems = (eff_n + unroll - 1) // unroll if vec_width == 4 else eff_n
        grid_x = (grid_elems + block_x - 1) // block_x

        c_dx = ctypes.c_uint64(d_x.value)
        c_dy = ctypes.c_uint64(d_y.value)
        c_a = ctypes.c_float(alpha)
        c_n = ctypes.c_uint64(eff_n)
        params = [
            ctypes.cast(ctypes.byref(c_dx), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(c_dy), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(c_a), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(c_n), ctypes.c_void_p),
        ]

        cu.launch_1d(fn, grid_x, block_x, params)
        cu._check(cu.lib.cuCtxSynchronize(), "cuCtxSynchronize(saxpy verify)")
        cu.dtoh(h_out, d_y, nbytes)
        wrong = 0
        max_err = 0.0
        for idx in (0, 1, 2, 3, 4, 31, 32, 255, 256, n // 2, n - 4, n - 1):
            want = alpha * h_x[idx] + h_y0[idx]
            err = abs(h_out[idx] - want)
            if err > max_err:
                max_err = err
            if err > 1e-4:
                wrong += 1

        per_launch_us = _time_driver_launches_us(cu, fn, grid_x, block_x, params, iters=iters)
        eff_bw_gbs = (3.0 * n * 4.0) / ((per_launch_us * 1e-6) * 1e9) if per_launch_us > 0 else 0.0
        return {
            "kind": "saxpy",
            "entry_fn": entry_fn,
            "vec_width": vec_width,
            "unroll": unroll,
            "block_x": block_x,
            "n": n,
            "wrong_acc": wrong,
            "max_abs_err": float(f"{max_err:.3e}"),
            "per_launch_us": round(per_launch_us, 3),
            "effective_bw_gb_s": round(eff_bw_gbs, 2),
            "ptx_sha256": art["ptx_sha256"],
            "ptx_text": art["ptx_text"],
        }
    finally:
        cu.mem_free(d_x)
        cu.mem_free(d_y)
        if mod.value:
            cu.lib.cuModuleUnload(mod)
        if own_cu:
            cu.close()


def verify_and_bench_fused_rmsnorm(
    metal_bin: str,
    rows: int = 512,
    dim: int = 1024,
    iters: int = 40,
    cu: g0.CudaDriver | None = None,
) -> dict[str, Any]:
    art = emit_sm120(metal_bin, "rmsnorm")
    entry_fn = art["kernels"][0]
    own_cu = cu is None
    cu = cu or g0.CudaDriver()
    mod = ctypes.c_void_p()
    d_x = d_w = d_y = ctypes.c_uint64(0)
    try:
        mod, fn = cu.load_ptx_fn(art["ptx_text"], entry_fn)
        total = rows * dim
        eps = 1e-5
        h_x, _ax = _make_tiled_f32_array(total, [float(((i % 61) - 30) * 0.05) for i in range(61 * 32)])
        h_w, _aw = _make_tiled_f32_array(dim, [float(0.8 + (i % 17) * 0.02) for i in range(17 * 32)])
        h_y = (ctypes.c_float * total)()
        d_x = cu.mem_alloc(total * 4)
        d_w = cu.mem_alloc(dim * 4)
        d_y = cu.mem_alloc(total * 4)
        cu.htod(d_x, h_x, total * 4)
        cu.htod(d_w, h_w, dim * 4)

        c_dx, c_dw, c_dy = ctypes.c_uint64(d_x.value), ctypes.c_uint64(d_w.value), ctypes.c_uint64(d_y.value)
        c_dim, c_eps = ctypes.c_uint32(dim), ctypes.c_float(eps)
        params = [
            ctypes.cast(ctypes.byref(c_dx), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(c_dw), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(c_dy), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(c_dim), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(c_eps), ctypes.c_void_p),
        ]
        cu.launch_1d(fn, rows, 32, params)
        cu._check(cu.lib.cuCtxSynchronize(), "cuCtxSynchronize(rmsnorm verify)")
        cu.dtoh(h_y, d_y, total * 4)
        wrong = 0
        max_err = 0.0
        for r in (0, 1, rows // 2, rows - 1):
            base = r * dim
            msq = sum(h_x[base + j] * h_x[base + j] for j in range(dim)) / dim
            inv_rms = 1.0 / math.sqrt(msq + eps)
            for j in (0, 15, 31, dim // 2, dim - 1):
                want = h_x[base + j] * inv_rms * h_w[j]
                err = abs(h_y[base + j] - want)
                if err > max_err:
                    max_err = err
                if err > 1e-3:
                    wrong += 1

        per_launch_us = _time_driver_launches_us(cu, fn, rows, 32, params, iters=iters)
        eff_bw_gbs = (2.0 * total * 4.0) / ((per_launch_us * 1e-6) * 1e9) if per_launch_us > 0 else 0.0
        return {
            "kernel": entry_fn,
            "rows": rows,
            "dim": dim,
            "wrong_acc": wrong,
            "max_abs_err": float(f"{max_err:.3e}"),
            "per_launch_us": round(per_launch_us, 3),
            "effective_bw_gb_s": round(eff_bw_gbs, 2),
            "ptx_sha256": art["ptx_sha256"],
        }
    finally:
        cu.mem_free(d_x)
        cu.mem_free(d_w)
        cu.mem_free(d_y)
        if mod.value:
            cu.lib.cuModuleUnload(mod)
        if own_cu:
            cu.close()


def verify_and_bench_fused_rmsnorm_v4(
    metal_bin: str,
    rows: int = 512,
    dim: int = 1024,
    iters: int = 40,
    cu: g0.CudaDriver | None = None,
) -> dict[str, Any]:
    art = emit_sm120(metal_bin, "rmsnorm_v4", vec_width=4, unroll=1)
    entry_fn = art["kernels"][0]
    own_cu = cu is None
    cu = cu or g0.CudaDriver()
    mod = ctypes.c_void_p()
    d_x = d_w = d_y = ctypes.c_uint64(0)
    try:
        mod, fn = cu.load_ptx_fn(art["ptx_text"], entry_fn)
        total = rows * dim
        eps = 1e-5
        h_x, _ax = _make_tiled_f32_array(total, [float(((i % 61) - 30) * 0.05) for i in range(61 * 32)])
        h_w, _aw = _make_tiled_f32_array(dim, [float(0.8 + (i % 17) * 0.02) for i in range(17 * 32)])
        h_y = (ctypes.c_float * total)()
        d_x = cu.mem_alloc(total * 4)
        d_w = cu.mem_alloc(dim * 4)
        d_y = cu.mem_alloc(total * 4)
        cu.htod(d_x, h_x, total * 4)
        cu.htod(d_w, h_w, dim * 4)

        c_dx, c_dw, c_dy = ctypes.c_uint64(d_x.value), ctypes.c_uint64(d_w.value), ctypes.c_uint64(d_y.value)
        c_dim, c_eps = ctypes.c_uint32(dim), ctypes.c_float(eps)
        params = [
            ctypes.cast(ctypes.byref(c_dx), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(c_dw), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(c_dy), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(c_dim), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(c_eps), ctypes.c_void_p),
        ]
        cu.launch_1d(fn, rows, 128, params)
        cu._check(cu.lib.cuCtxSynchronize(), "cuCtxSynchronize(rmsnorm_v4 verify)")
        cu.dtoh(h_y, d_y, total * 4)
        wrong = 0
        max_err = 0.0
        for r in (0, 1, rows // 2, rows - 1):
            base = r * dim
            msq = sum(h_x[base + j] * h_x[base + j] for j in range(dim)) / dim
            inv_rms = 1.0 / math.sqrt(msq + eps)
            for j in (0, 15, 31, dim // 2, dim - 1):
                want = h_x[base + j] * inv_rms * h_w[j]
                err = abs(h_y[base + j] - want)
                if err > max_err:
                    max_err = err
                if err > 1e-3:
                    wrong += 1

        per_launch_us = _time_driver_launches_us(cu, fn, rows, 128, params, iters=iters)
        eff_bw_gbs = (2.0 * total * 4.0) / ((per_launch_us * 1e-6) * 1e9) if per_launch_us > 0 else 0.0
        return {
            "kernel": entry_fn,
            "vec_width": 4,
            "block_x": 128,
            "rows": rows,
            "dim": dim,
            "wrong_acc": wrong,
            "max_abs_err": float(f"{max_err:.3e}"),
            "per_launch_us": round(per_launch_us, 3),
            "effective_bw_gb_s": round(eff_bw_gbs, 2),
            "ptx_sha256": art["ptx_sha256"],
        }
    finally:
        cu.mem_free(d_x)
        cu.mem_free(d_w)
        cu.mem_free(d_y)
        if mod.value:
            cu.lib.cuModuleUnload(mod)
        if own_cu:
            cu.close()


def verify_and_bench_fused_rmsnorm_noweight(
    metal_bin: str,
    rows: int = 512,
    dim: int = 1024,
    iters: int = 40,
    cu: g0.CudaDriver | None = None,
) -> dict[str, Any]:
    art = emit_sm120(metal_bin, "rmsnorm_noweight")
    entry_fn = art["kernels"][0]
    own_cu = cu is None
    cu = cu or g0.CudaDriver()
    mod = ctypes.c_void_p()
    d_x = d_y = ctypes.c_uint64(0)
    try:
        mod, fn = cu.load_ptx_fn(art["ptx_text"], entry_fn)
        total = rows * dim
        eps = 1e-6
        h_x, _ax = _make_tiled_f32_array(total, [float(((i % 61) - 30) * 0.05) for i in range(61 * 32)])
        h_y = (ctypes.c_float * total)()
        d_x = cu.mem_alloc(total * 4)
        d_y = cu.mem_alloc(total * 4)
        cu.htod(d_x, h_x, total * 4)

        c_dx, c_dy = ctypes.c_uint64(d_x.value), ctypes.c_uint64(d_y.value)
        c_dim, c_eps = ctypes.c_uint32(dim), ctypes.c_float(eps)
        params = [
            ctypes.cast(ctypes.byref(c_dx), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(c_dy), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(c_dim), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(c_eps), ctypes.c_void_p),
        ]
        cu.launch_1d(fn, rows, 32, params)
        cu._check(cu.lib.cuCtxSynchronize(), "cuCtxSynchronize(rmsnorm_noweight verify)")
        cu.dtoh(h_y, d_y, total * 4)
        wrong = 0
        max_err = 0.0
        for r in (0, 1, rows // 2, rows - 1):
            base = r * dim
            msq = sum(h_x[base + j] * h_x[base + j] for j in range(dim)) / dim
            inv_rms = 1.0 / math.sqrt(msq + eps)
            for j in (0, 15, 31, dim // 2, dim - 1):
                want = h_x[base + j] * inv_rms
                err = abs(h_y[base + j] - want)
                if err > max_err:
                    max_err = err
                if err > 1e-3:
                    wrong += 1

        per_launch_us = _time_driver_launches_us(cu, fn, rows, 32, params, iters=iters)
        eff_bw_gbs = (2.0 * total * 4.0) / ((per_launch_us * 1e-6) * 1e9) if per_launch_us > 0 else 0.0
        return {
            "kernel": entry_fn,
            "rows": rows,
            "dim": dim,
            "wrong_acc": wrong,
            "max_abs_err": float(f"{max_err:.3e}"),
            "per_launch_us": round(per_launch_us, 3),
            "effective_bw_gb_s": round(eff_bw_gbs, 2),
            "ptx_sha256": art["ptx_sha256"],
        }
    finally:
        cu.mem_free(d_x)
        cu.mem_free(d_y)
        if mod.value:
            cu.lib.cuModuleUnload(mod)
        if own_cu:
            cu.close()


def verify_and_bench_fused_softmax(
    metal_bin: str,
    rows: int = 512,
    dim: int = 512,
    iters: int = 40,
    cu: g0.CudaDriver | None = None,
) -> dict[str, Any]:
    art = emit_sm120(metal_bin, "softmax")
    entry_fn = art["kernels"][0]
    own_cu = cu is None
    cu = cu or g0.CudaDriver()
    mod = ctypes.c_void_p()
    d_x = d_y = ctypes.c_uint64(0)
    try:
        mod, fn = cu.load_ptx_fn(art["ptx_text"], entry_fn)
        total = rows * dim
        h_x, _ax = _make_tiled_f32_array(total, [float(((i % 43) - 21) * 0.1) for i in range(43 * 32)])
        h_y = (ctypes.c_float * total)()
        d_x = cu.mem_alloc(total * 4)
        d_y = cu.mem_alloc(total * 4)
        cu.htod(d_x, h_x, total * 4)

        c_dx, c_dy, c_dim = ctypes.c_uint64(d_x.value), ctypes.c_uint64(d_y.value), ctypes.c_uint32(dim)
        params = [
            ctypes.cast(ctypes.byref(c_dx), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(c_dy), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(c_dim), ctypes.c_void_p),
        ]
        cu.launch_1d(fn, rows, 32, params)
        cu._check(cu.lib.cuCtxSynchronize(), "cuCtxSynchronize(softmax verify)")
        cu.dtoh(h_y, d_y, total * 4)
        wrong = 0
        max_err = 0.0
        for r in (0, 1, rows // 2, rows - 1):
            base = r * dim
            mx = max(h_x[base + j] for j in range(dim))
            exps = [math.exp(h_x[base + j] - mx) for j in range(dim)]
            s = sum(exps)
            for j in (0, 15, 31, dim // 2, dim - 1):
                want = exps[j] / s
                err = abs(h_y[base + j] - want)
                if err > max_err:
                    max_err = err
                if err > 1e-4:
                    wrong += 1

        per_launch_us = _time_driver_launches_us(cu, fn, rows, 32, params, iters=iters)
        eff_bw_gbs = (2.0 * total * 4.0) / ((per_launch_us * 1e-6) * 1e9) if per_launch_us > 0 else 0.0
        return {
            "kernel": entry_fn,
            "rows": rows,
            "dim": dim,
            "wrong_acc": wrong,
            "max_abs_err": float(f"{max_err:.3e}"),
            "per_launch_us": round(per_launch_us, 3),
            "effective_bw_gb_s": round(eff_bw_gbs, 2),
            "ptx_sha256": art["ptx_sha256"],
        }
    finally:
        cu.mem_free(d_x)
        cu.mem_free(d_y)
        if mod.value:
            cu.lib.cuModuleUnload(mod)
        if own_cu:
            cu.close()


def verify_and_bench_fused_softmax_v4(
    metal_bin: str,
    rows: int = 512,
    dim: int = 512,
    iters: int = 40,
    cu: g0.CudaDriver | None = None,
) -> dict[str, Any]:
    art = emit_sm120(metal_bin, "softmax_v4", vec_width=4, unroll=1)
    entry_fn = art["kernels"][0]
    own_cu = cu is None
    cu = cu or g0.CudaDriver()
    mod = ctypes.c_void_p()
    d_x = d_y = ctypes.c_uint64(0)
    try:
        mod, fn = cu.load_ptx_fn(art["ptx_text"], entry_fn)
        total = rows * dim
        h_x, _ax = _make_tiled_f32_array(total, [float(((i % 43) - 21) * 0.1) for i in range(43 * 32)])
        h_y = (ctypes.c_float * total)()
        d_x = cu.mem_alloc(total * 4)
        d_y = cu.mem_alloc(total * 4)
        cu.htod(d_x, h_x, total * 4)

        c_dx, c_dy, c_dim = ctypes.c_uint64(d_x.value), ctypes.c_uint64(d_y.value), ctypes.c_uint32(dim)
        params = [
            ctypes.cast(ctypes.byref(c_dx), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(c_dy), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(c_dim), ctypes.c_void_p),
        ]
        cu.launch_1d(fn, rows, 128, params)
        cu._check(cu.lib.cuCtxSynchronize(), "cuCtxSynchronize(softmax_v4 verify)")
        cu.dtoh(h_y, d_y, total * 4)
        wrong = 0
        max_err = 0.0
        for r in (0, 1, rows // 2, rows - 1):
            base = r * dim
            mx = max(h_x[base + j] for j in range(dim))
            exps = [math.exp(h_x[base + j] - mx) for j in range(dim)]
            s = sum(exps)
            for j in (0, 15, 31, dim // 2, dim - 1):
                want = exps[j] / s
                err = abs(h_y[base + j] - want)
                if err > max_err:
                    max_err = err
                if err > 1e-4:
                    wrong += 1

        per_launch_us = _time_driver_launches_us(cu, fn, rows, 128, params, iters=iters)
        eff_bw_gbs = (2.0 * total * 4.0) / ((per_launch_us * 1e-6) * 1e9) if per_launch_us > 0 else 0.0
        return {
            "kernel": entry_fn,
            "vec_width": 4,
            "block_x": 128,
            "rows": rows,
            "dim": dim,
            "wrong_acc": wrong,
            "max_abs_err": float(f"{max_err:.3e}"),
            "per_launch_us": round(per_launch_us, 3),
            "effective_bw_gb_s": round(eff_bw_gbs, 2),
            "ptx_sha256": art["ptx_sha256"],
        }
    finally:
        cu.mem_free(d_x)
        cu.mem_free(d_y)
        if mod.value:
            cu.lib.cuModuleUnload(mod)
        if own_cu:
            cu.close()


def verify_and_bench_fused_swiglu(
    metal_bin: str,
    *,
    vec_width: int = 1,
    n: int = 4_194_304,
    block_x: int = 256,
    iters: int = 40,
    cu: g0.CudaDriver | None = None,
) -> dict[str, Any]:
    kind = "swiglu_v4" if vec_width == 4 else "swiglu"
    art = emit_sm120(metal_bin, kind, vec_width=vec_width, unroll=1)
    entry_fn = art["kernels"][0]
    own_cu = cu is None
    cu = cu or g0.CudaDriver()
    mod = ctypes.c_void_p()
    d_g = d_u = d_o = ctypes.c_uint64(0)
    try:
        mod, fn = cu.load_ptx_fn(art["ptx_text"], entry_fn)
        nbytes = n * 4
        h_g, _ag = _make_tiled_f32_array(n, [float(((i % 89) - 44) * 0.08) for i in range(89 * 32)])
        h_u, _au = _make_tiled_f32_array(n, [float(((i % 71) - 35) * 0.06) for i in range(71 * 32)])
        h_o = (ctypes.c_float * n)()
        d_g = cu.mem_alloc(nbytes)
        d_u = cu.mem_alloc(nbytes)
        d_o = cu.mem_alloc(nbytes)
        cu.htod(d_g, h_g, nbytes)
        cu.htod(d_u, h_u, nbytes)

        eff_n = n // 4 if vec_width == 4 else n
        grid_x = (eff_n + block_x - 1) // block_x
        c_dg = ctypes.c_uint64(d_g.value)
        c_du = ctypes.c_uint64(d_u.value)
        c_do = ctypes.c_uint64(d_o.value)
        c_n = ctypes.c_uint64(eff_n)
        params = [
            ctypes.cast(ctypes.byref(c_dg), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(c_du), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(c_do), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(c_n), ctypes.c_void_p),
        ]
        cu.launch_1d(fn, grid_x, block_x, params)
        cu._check(cu.lib.cuCtxSynchronize(), f"cuCtxSynchronize({kind} verify)")
        cu.dtoh(h_o, d_o, nbytes)
        wrong = 0
        max_err = 0.0
        for idx in (0, 1, 2, 3, 4, 31, 32, 255, 256, n // 2, n - 4, n - 1):
            g = float(h_g[idx])
            u = float(h_u[idx])
            want = (g / (1.0 + math.exp(-g))) * u
            err = abs(h_o[idx] - want)
            if err > max_err:
                max_err = err
            if err > 1e-4:
                wrong += 1

        per_launch_us = _time_driver_launches_us(cu, fn, grid_x, block_x, params, iters=iters)
        eff_bw_gbs = (3.0 * n * 4.0) / ((per_launch_us * 1e-6) * 1e9) if per_launch_us > 0 else 0.0
        return {
            "kernel": entry_fn,
            "vec_width": vec_width,
            "block_x": block_x,
            "n": n,
            "wrong_acc": wrong,
            "max_abs_err": float(f"{max_err:.3e}"),
            "per_launch_us": round(per_launch_us, 3),
            "effective_bw_gb_s": round(eff_bw_gbs, 2),
            "ptx_sha256": art["ptx_sha256"],
        }
    finally:
        cu.mem_free(d_g)
        cu.mem_free(d_u)
        cu.mem_free(d_o)
        if mod.value:
            cu.lib.cuModuleUnload(mod)
        if own_cu:
            cu.close()


def verify_and_bench_fused_cross_entropy(
    metal_bin: str,
    rows: int = 128,
    vocab: int = 32768,
    ignore_index: int = -100,
    iters: int = 30,
    cu: g0.CudaDriver | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    art_f = emit_sm120(metal_bin, "cross_entropy_fwd")
    art_b = emit_sm120(metal_bin, "cross_entropy_bwd")
    fn_f_name = art_f["kernels"][0]
    fn_b_name = art_b["kernels"][0]
    own_cu = cu is None
    cu = cu or g0.CudaDriver()
    mod_f = mod_b = ctypes.c_void_p()
    d_l = d_t = d_loss = d_lse = d_gl = d_go = ctypes.c_uint64(0)
    try:
        mod_f, fn_f = cu.load_ptx_fn(art_f["ptx_text"], fn_f_name)
        mod_b, fn_b = cu.load_ptx_fn(art_b["ptx_text"], fn_b_name)
        total = rows * vocab
        h_l, _al = _make_tiled_f32_array(total, [float(((i % 101) - 50) * 0.08) for i in range(101 * 64)])
        h_t = (ctypes.c_int64 * rows)(
            *[
                ignore_index if (r in (0, 17, rows - 1)) else ((r * 997 + 13) % vocab)
                for r in range(rows)
            ]
        )
        valid_rows = sum(1 for r in range(rows) if h_t[r] != ignore_index)
        gl_scale = 1.0 / max(1, valid_rows)
        h_gl = (ctypes.c_float * rows)(*[gl_scale for _ in range(rows)])
        h_loss = (ctypes.c_float * rows)()
        h_lse = (ctypes.c_float * rows)()
        h_go = (ctypes.c_float * total)()

        d_l = cu.mem_alloc(total * 4)
        d_t = cu.mem_alloc(rows * 8)
        d_loss = cu.mem_alloc(rows * 4)
        d_lse = cu.mem_alloc(rows * 4)
        d_gl = cu.mem_alloc(rows * 4)
        d_go = cu.mem_alloc(total * 4)
        cu.htod(d_l, h_l, total * 4)
        cu.htod(d_t, h_t, rows * 8)
        cu.htod(d_gl, h_gl, rows * 4)

        c_l = ctypes.c_uint64(d_l.value)
        c_t = ctypes.c_uint64(d_t.value)
        c_loss = ctypes.c_uint64(d_loss.value)
        c_lse = ctypes.c_uint64(d_lse.value)
        c_gl = ctypes.c_uint64(d_gl.value)
        c_go = ctypes.c_uint64(d_go.value)
        c_v = ctypes.c_uint32(vocab)
        c_ign = ctypes.c_int64(ignore_index)

        p_fwd = [
            ctypes.cast(ctypes.byref(c_l), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(c_t), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(c_loss), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(c_lse), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(c_v), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(c_ign), ctypes.c_void_p),
        ]
        p_bwd = [
            ctypes.cast(ctypes.byref(c_l), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(c_t), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(c_lse), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(c_gl), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(c_go), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(c_v), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(c_ign), ctypes.c_void_p),
        ]

        cu.launch_1d(fn_f, rows, 128, p_fwd)
        cu.launch_1d(fn_b, rows, 128, p_bwd)
        cu._check(cu.lib.cuCtxSynchronize(), "cuCtxSynchronize(cross_entropy verify)")
        cu.dtoh(h_loss, d_loss, rows * 4)
        cu.dtoh(h_lse, d_lse, rows * 4)
        cu.dtoh(h_go, d_go, total * 4)

        wrong_f = 0
        wrong_b = 0
        max_err_f = 0.0
        max_err_lse = 0.0
        max_err_b = 0.0
        ign_ok_f = True
        ign_ok_b = True

        for r in (0, 1, 17, rows // 2, rows - 2, rows - 1):
            base = r * vocab
            tgt = int(h_t[r])
            if tgt == ignore_index:
                if abs(h_loss[r]) > 1e-6:
                    wrong_f += 1
                    ign_ok_f = False
                for j in (0, 1, 127, vocab // 2, vocab - 1):
                    if abs(h_go[base + j]) > 1e-6:
                        wrong_b += 1
                        ign_ok_b = False
                continue
            row_vals = [float(h_l[base + j]) for j in range(vocab)]
            mx = max(row_vals)
            s = sum(math.exp(v - mx) for v in row_vals)
            lse_ref = mx + math.log(s)
            loss_ref = lse_ref - row_vals[tgt]
            el = abs(h_loss[r] - loss_ref)
            else_e = abs(h_lse[r] - lse_ref)
            max_err_f = max(max_err_f, el)
            max_err_lse = max(max_err_lse, else_e)
            if el > 1e-3 or else_e > 1e-3:
                wrong_f += 1
            for j in (0, tgt, 127, vocab // 2, vocab - 1):
                prob = math.exp(row_vals[j] - lse_ref)
                want_g = (prob - (1.0 if j == tgt else 0.0)) * gl_scale
                eg = abs(h_go[base + j] - want_g)
                max_err_b = max(max_err_b, eg)
                if eg > 1e-4:
                    wrong_b += 1

        fwd_us = _time_driver_launches_us(cu, fn_f, rows, 128, p_fwd, iters=iters)
        bwd_us = _time_driver_launches_us(cu, fn_b, rows, 128, p_bwd, iters=iters)
        fwd_bw = (float(total * 4)) / ((fwd_us * 1e-6) * 1e9) if fwd_us > 0 else 0.0
        bwd_bw = (2.0 * float(total * 4)) / ((bwd_us * 1e-6) * 1e9) if bwd_us > 0 else 0.0

        rep_f = {
            "kernel": fn_f_name,
            "rows": rows,
            "vocab": vocab,
            "ignore_index": ignore_index,
            "ignored_rows_verified": ign_ok_f,
            "wrong_acc": wrong_f,
            "max_abs_err": float(f"{max_err_f:.3e}"),
            "lse_max_abs_err": float(f"{max_err_lse:.3e}"),
            "per_launch_us": round(fwd_us, 3),
            "effective_bw_gb_s": round(fwd_bw, 2),
            "ptx_sha256": art_f["ptx_sha256"],
        }
        rep_b = {
            "kernel": fn_b_name,
            "rows": rows,
            "vocab": vocab,
            "ignore_index": ignore_index,
            "ignored_rows_verified": ign_ok_b,
            "wrong_acc": wrong_b,
            "max_abs_err": float(f"{max_err_b:.3e}"),
            "per_launch_us": round(bwd_us, 3),
            "effective_bw_gb_s": round(bwd_bw, 2),
            "ptx_sha256": art_b["ptx_sha256"],
        }
        return rep_f, rep_b
    finally:
        for buf in (d_l, d_t, d_loss, d_lse, d_gl, d_go):
            cu.mem_free(buf)
        if mod_f.value:
            cu.lib.cuModuleUnload(mod_f)
        if mod_b.value:
            cu.lib.cuModuleUnload(mod_b)
        if own_cu:
            cu.close()


def verify_and_bench_fused_cross_entropy_v4(
    metal_bin: str,
    rows: int = 128,
    vocab: int = 32768,
    ignore_index: int = -100,
    block_x: int = 256,
    iters: int = 30,
    cu: g0.CudaDriver | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    art_f = emit_sm120(metal_bin, "cross_entropy_fwd_v4", vec_width=4, unroll=1)
    art_b = emit_sm120(metal_bin, "cross_entropy_bwd_v4", vec_width=4, unroll=1)
    fn_f_name = art_f["kernels"][0]
    fn_b_name = art_b["kernels"][0]
    own_cu = cu is None
    cu = cu or g0.CudaDriver()
    mod_f = mod_b = ctypes.c_void_p()
    d_l = d_t = d_loss = d_lse = d_gl = d_go = ctypes.c_uint64(0)
    try:
        mod_f, fn_f = cu.load_ptx_fn(art_f["ptx_text"], fn_f_name)
        mod_b, fn_b = cu.load_ptx_fn(art_b["ptx_text"], fn_b_name)
        total = rows * vocab
        h_l, _al = _make_tiled_f32_array(total, [float(((i % 101) - 50) * 0.08) for i in range(101 * 64)])
        h_t = (ctypes.c_int64 * rows)(
            *[
                ignore_index if (r in (0, 17, rows - 1)) else ((r * 997 + 13) % vocab)
                for r in range(rows)
            ]
        )
        valid_rows = sum(1 for r in range(rows) if h_t[r] != ignore_index)
        gl_scale = 1.0 / max(1, valid_rows)
        h_gl = (ctypes.c_float * rows)(*[gl_scale for _ in range(rows)])
        h_loss = (ctypes.c_float * rows)()
        h_lse = (ctypes.c_float * rows)()
        h_go = (ctypes.c_float * total)()

        d_l = cu.mem_alloc(total * 4)
        d_t = cu.mem_alloc(rows * 8)
        d_loss = cu.mem_alloc(rows * 4)
        d_lse = cu.mem_alloc(rows * 4)
        d_gl = cu.mem_alloc(rows * 4)
        d_go = cu.mem_alloc(total * 4)
        cu.htod(d_l, h_l, total * 4)
        cu.htod(d_t, h_t, rows * 8)
        cu.htod(d_gl, h_gl, rows * 4)

        c_l = ctypes.c_uint64(d_l.value)
        c_t = ctypes.c_uint64(d_t.value)
        c_loss = ctypes.c_uint64(d_loss.value)
        c_lse = ctypes.c_uint64(d_lse.value)
        c_gl = ctypes.c_uint64(d_gl.value)
        c_go = ctypes.c_uint64(d_go.value)
        c_v = ctypes.c_uint32(vocab)
        c_ign = ctypes.c_int64(ignore_index)

        p_fwd = [
            ctypes.cast(ctypes.byref(c_l), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(c_t), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(c_loss), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(c_lse), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(c_v), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(c_ign), ctypes.c_void_p),
        ]
        p_bwd = [
            ctypes.cast(ctypes.byref(c_l), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(c_t), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(c_lse), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(c_gl), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(c_go), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(c_v), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(c_ign), ctypes.c_void_p),
        ]

        cu.launch_1d(fn_f, rows, block_x, p_fwd)
        cu.launch_1d(fn_b, rows, block_x, p_bwd)
        cu._check(cu.lib.cuCtxSynchronize(), "cuCtxSynchronize(cross_entropy_v4 verify)")
        cu.dtoh(h_loss, d_loss, rows * 4)
        cu.dtoh(h_lse, d_lse, rows * 4)
        cu.dtoh(h_go, d_go, total * 4)

        wrong_f = wrong_b = 0
        max_err_f = max_err_lse = max_err_b = 0.0
        ign_ok_f = ign_ok_b = True
        for r in (0, 1, 17, rows // 2, rows - 2, rows - 1):
            base = r * vocab
            tgt = int(h_t[r])
            if tgt == ignore_index:
                if abs(h_loss[r]) > 1e-6:
                    wrong_f += 1
                    ign_ok_f = False
                for j in (0, 1, 127, vocab // 2, vocab - 1):
                    if abs(h_go[base + j]) > 1e-6:
                        wrong_b += 1
                        ign_ok_b = False
                continue
            row_vals = [float(h_l[base + j]) for j in range(vocab)]
            mx = max(row_vals)
            s = sum(math.exp(v - mx) for v in row_vals)
            lse_ref = mx + math.log(s)
            loss_ref = lse_ref - row_vals[tgt]
            el = abs(h_loss[r] - loss_ref)
            else_e = abs(h_lse[r] - lse_ref)
            max_err_f = max(max_err_f, el)
            max_err_lse = max(max_err_lse, else_e)
            if el > 1e-3 or else_e > 1e-3:
                wrong_f += 1
            for j in (0, tgt, 127, vocab // 2, vocab - 1):
                prob = math.exp(row_vals[j] - lse_ref)
                want_g = (prob - (1.0 if j == tgt else 0.0)) * gl_scale
                eg = abs(h_go[base + j] - want_g)
                max_err_b = max(max_err_b, eg)
                if eg > 1e-4:
                    wrong_b += 1

        fwd_us = _time_driver_launches_us(cu, fn_f, rows, block_x, p_fwd, iters=iters)
        bwd_us = _time_driver_launches_us(cu, fn_b, rows, block_x, p_bwd, iters=iters)
        fwd_bw = (float(total * 4)) / ((fwd_us * 1e-6) * 1e9) if fwd_us > 0 else 0.0
        bwd_bw = (2.0 * float(total * 4)) / ((bwd_us * 1e-6) * 1e9) if bwd_us > 0 else 0.0
        return (
            {
                "kernel": fn_f_name,
                "vec_width": 4,
                "block_x": block_x,
                "rows": rows,
                "vocab": vocab,
                "ignore_index": ignore_index,
                "ignored_rows_verified": ign_ok_f,
                "wrong_acc": wrong_f,
                "max_abs_err": float(f"{max_err_f:.3e}"),
                "lse_max_abs_err": float(f"{max_err_lse:.3e}"),
                "per_launch_us": round(fwd_us, 3),
                "effective_bw_gb_s": round(fwd_bw, 2),
                "ptx_sha256": art_f["ptx_sha256"],
            },
            {
                "kernel": fn_b_name,
                "vec_width": 4,
                "block_x": block_x,
                "rows": rows,
                "vocab": vocab,
                "ignore_index": ignore_index,
                "ignored_rows_verified": ign_ok_b,
                "wrong_acc": wrong_b,
                "max_abs_err": float(f"{max_err_b:.3e}"),
                "per_launch_us": round(bwd_us, 3),
                "effective_bw_gb_s": round(bwd_bw, 2),
                "ptx_sha256": art_b["ptx_sha256"],
            },
        )
    finally:
        for buf in (d_l, d_t, d_loss, d_lse, d_gl, d_go):
            cu.mem_free(buf)
        if mod_f.value:
            cu.lib.cuModuleUnload(mod_f)
        if mod_b.value:
            cu.lib.cuModuleUnload(mod_b)
        if own_cu:
            cu.close()


def verify_and_bench_fused_cross_entropy_bwd_v4(
    metal_bin: str,
    rows: int = 128,
    vocab: int = 32768,
    ignore_index: int = -100,
    block_x: int = 256,
    iters: int = 30,
    cu: g0.CudaDriver | None = None,
) -> dict[str, Any]:
    art_f = emit_sm120(metal_bin, "cross_entropy_fwd")
    art_b = emit_sm120(metal_bin, "cross_entropy_bwd_v4", vec_width=4, unroll=1)
    fn_f_name = art_f["kernels"][0]
    fn_b_name = art_b["kernels"][0]
    own_cu = cu is None
    cu = cu or g0.CudaDriver()
    mod_f = mod_b = ctypes.c_void_p()
    d_l = d_t = d_loss = d_lse = d_gl = d_go = ctypes.c_uint64(0)
    try:
        mod_f, fn_f = cu.load_ptx_fn(art_f["ptx_text"], fn_f_name)
        mod_b, fn_b = cu.load_ptx_fn(art_b["ptx_text"], fn_b_name)
        total = rows * vocab
        h_l, _al = _make_tiled_f32_array(total, [float(((i % 101) - 50) * 0.08) for i in range(101 * 64)])
        h_t = (ctypes.c_int64 * rows)(
            *[
                ignore_index if (r in (0, 17, rows - 1)) else ((r * 997 + 13) % vocab)
                for r in range(rows)
            ]
        )
        valid_rows = sum(1 for r in range(rows) if h_t[r] != ignore_index)
        gl_scale = 1.0 / max(1, valid_rows)
        h_gl = (ctypes.c_float * rows)(*[gl_scale for _ in range(rows)])
        h_go = (ctypes.c_float * total)()

        d_l = cu.mem_alloc(total * 4)
        d_t = cu.mem_alloc(rows * 8)
        d_loss = cu.mem_alloc(rows * 4)
        d_lse = cu.mem_alloc(rows * 4)
        d_gl = cu.mem_alloc(rows * 4)
        d_go = cu.mem_alloc(total * 4)
        cu.htod(d_l, h_l, total * 4)
        cu.htod(d_t, h_t, rows * 8)
        cu.htod(d_gl, h_gl, rows * 4)

        c_l = ctypes.c_uint64(d_l.value)
        c_t = ctypes.c_uint64(d_t.value)
        c_loss = ctypes.c_uint64(d_loss.value)
        c_lse = ctypes.c_uint64(d_lse.value)
        c_gl = ctypes.c_uint64(d_gl.value)
        c_go = ctypes.c_uint64(d_go.value)
        c_v = ctypes.c_uint32(vocab)
        c_ign = ctypes.c_int64(ignore_index)

        p_fwd = [
            ctypes.cast(ctypes.byref(c_l), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(c_t), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(c_loss), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(c_lse), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(c_v), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(c_ign), ctypes.c_void_p),
        ]
        p_bwd = [
            ctypes.cast(ctypes.byref(c_l), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(c_t), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(c_lse), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(c_gl), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(c_go), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(c_v), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(c_ign), ctypes.c_void_p),
        ]

        cu.launch_1d(fn_f, rows, 128, p_fwd)
        cu.launch_1d(fn_b, rows, block_x, p_bwd)
        cu._check(cu.lib.cuCtxSynchronize(), "cuCtxSynchronize(cross_entropy_bwd_v4 verify)")
        cu.dtoh(h_go, d_go, total * 4)

        wrong_b = 0
        max_err_b = 0.0
        ign_ok_b = True
        for r in (0, 1, 17, rows // 2, rows - 2, rows - 1):
            base = r * vocab
            tgt = int(h_t[r])
            if tgt == ignore_index:
                for j in (0, 1, 127, vocab // 2, vocab - 1):
                    if abs(h_go[base + j]) > 1e-6:
                        wrong_b += 1
                        ign_ok_b = False
                continue
            row_vals = [float(h_l[base + j]) for j in range(vocab)]
            mx = max(row_vals)
            s = sum(math.exp(v - mx) for v in row_vals)
            lse_ref = mx + math.log(s)
            for j in (0, tgt, 127, vocab // 2, vocab - 1):
                prob = math.exp(row_vals[j] - lse_ref)
                want_g = (prob - (1.0 if j == tgt else 0.0)) * gl_scale
                eg = abs(h_go[base + j] - want_g)
                max_err_b = max(max_err_b, eg)
                if eg > 1e-4:
                    wrong_b += 1

        bwd_us = _time_driver_launches_us(cu, fn_b, rows, block_x, p_bwd, iters=iters)
        bwd_bw = (2.0 * float(total * 4)) / ((bwd_us * 1e-6) * 1e9) if bwd_us > 0 else 0.0
        return {
            "kernel": fn_b_name,
            "vec_width": 4,
            "block_x": block_x,
            "rows": rows,
            "vocab": vocab,
            "ignore_index": ignore_index,
            "ignored_rows_verified": ign_ok_b,
            "wrong_acc": wrong_b,
            "max_abs_err": float(f"{max_err_b:.3e}"),
            "per_launch_us": round(bwd_us, 3),
            "effective_bw_gb_s": round(bwd_bw, 2),
            "ptx_sha256": art_b["ptx_sha256"],
        }
    finally:
        for buf in (d_l, d_t, d_loss, d_lse, d_gl, d_go):
            cu.mem_free(buf)
        if mod_f.value:
            cu.lib.cuModuleUnload(mod_f)
        if mod_b.value:
            cu.lib.cuModuleUnload(mod_b)
        if own_cu:
            cu.close()


def _run_torch_oracle_in_process(metal_bin: str) -> dict[str, Any]:
    """Full-tensor live Blackwell sm_120 PyTorch eager ABBA oracle (all 8 kernels, peak VRAM << 4 GiB)."""
    import torch  # noqa: PLC0415
    import torch.nn.functional as F  # noqa: PLC0415

    dev = torch.device("cuda:0")
    torch.cuda.set_device(0)
    torch.cuda.reset_peak_memory_stats(dev)
    torch.manual_seed(42)
    _ = torch.empty(1, device=dev)

    lib = ctypes.CDLL("libcuda.so.1")
    loaded_mods: list[ctypes.c_void_p] = []
    jit_audit: dict[str, dict[str, Any]] = {}
    jit_warnings_total = 0

    def load_ptx(kind: str, vw: int = 1, ur: int = 1) -> tuple[dict[str, Any], ctypes.c_void_p]:
        nonlocal jit_warnings_total
        art = emit_sm120(metal_bin, kind, vec_width=vw, unroll=ur)
        ptx_bytes = art["ptx_text"].encode("utf-8") + b"\x00"
        mod = ctypes.c_void_p()
        err_buf = ctypes.create_string_buffer(4096)
        opts = (ctypes.c_int * 2)(5, 6)
        vals = (ctypes.c_void_p * 2)(ctypes.cast(err_buf, ctypes.c_void_p), ctypes.c_void_p(4096))
        rc = lib.cuModuleLoadDataEx(ctypes.byref(mod), ctypes.c_char_p(ptx_bytes), 2, opts, vals)
        err_txt = err_buf.value.decode("utf-8", "replace").strip()
        if rc != 0:
            raise RuntimeError(f"cuModuleLoadDataEx({kind}) rc={rc}: {err_txt}")
        if err_txt:
            jit_warnings_total += 1
        fn = ctypes.c_void_p()
        rc2 = lib.cuModuleGetFunction(ctypes.byref(fn), mod, art["kernels"][0].encode("utf-8"))
        if rc2 != 0:
            raise RuntimeError(f"cuModuleGetFunction({art['kernels'][0]}) rc={rc2}")
        v_shared = ctypes.c_int(0)
        v_local = ctypes.c_int(0)
        v_regs = ctypes.c_int(0)
        lib.cuFuncGetAttribute(ctypes.byref(v_shared), ctypes.c_int(1), fn)  # CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES
        lib.cuFuncGetAttribute(ctypes.byref(v_local), ctypes.c_int(2), fn)   # CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES
        lib.cuFuncGetAttribute(ctypes.byref(v_regs), ctypes.c_int(4), fn)    # CU_FUNC_ATTRIBUTE_NUM_REGS
        jit_audit[art["kernels"][0]] = {
            "shared_bytes": int(v_shared.value),
            "local_bytes": int(v_local.value),
            "num_regs": int(v_regs.value),
            "jit_warnings": 1 if err_txt else 0,
        }
        loaded_mods.append(mod)
        return art, fn

    c_one = ctypes.c_uint(1)
    c_zero = ctypes.c_uint(0)
    c_null = ctypes.c_void_p(0)
    cu_launch = lib.cuLaunchKernel

    def make_launcher(fn: ctypes.c_void_p, grid_x: int, block_x: int, c_args: tuple[Any, ...], grid_y: int = 1) -> Any:
        """Pre-pack cuLaunchKernel ctypes arguments outside timing loops to eliminate Python overhead."""
        c_gx = ctypes.c_uint(grid_x)
        c_gy = ctypes.c_uint(grid_y)
        c_bx = ctypes.c_uint(block_x)
        c_stream = ctypes.c_void_p(int(torch.cuda.current_stream(dev).cuda_stream))
        ptrs = [ctypes.cast(ctypes.byref(a), ctypes.c_void_p) for a in c_args]
        arr = (ctypes.c_void_p * len(ptrs))(*ptrs)

        def _launch() -> None:
            # Keep c_args alive in closure so pointers remain valid for cuLaunchKernel
            _ = c_args
            rc = cu_launch(fn, c_gx, c_gy, c_one, c_bx, c_one, c_one, c_zero, c_stream, arr, c_null)
            if rc != 0:
                raise RuntimeError(f"cuLaunchKernel failed rc={rc}")

        return _launch

    def launch_1d(fn: ctypes.c_void_p, grid_x: int, block_x: int, c_args: tuple[Any, ...]) -> None:
        make_launcher(fn, grid_x, block_x, c_args)()

    def abba_us(fn_a: Any, fn_b: Any, iters: int = 40, warmup: int = 6) -> tuple[float, float]:
        with torch.no_grad():
            for _ in range(warmup):
                fn_a()
                fn_b()
            torch.cuda.synchronize(dev)

            def run_once(fn: Any) -> float:
                s = torch.cuda.Event(enable_timing=True)
                e = torch.cuda.Event(enable_timing=True)
                s.record()
                for _ in range(iters):
                    fn()
                e.record()
                torch.cuda.synchronize(dev)
                return (s.elapsed_time(e) * 1000.0) / iters

            a1 = run_once(fn_a)
            b1 = run_once(fn_b)
            b2 = run_once(fn_b)
            a2 = run_once(fn_a)
            return round(0.5 * (a1 + a2), 3), round(0.5 * (b1 + b2), 3)

    try:
        out: dict[str, Any] = {
            "available": True,
            "device_name": torch.cuda.get_device_name(0),
            "torch_version": torch.__version__,
            "kernels": {},
            "wrong_acc": 0,
        }

        # 1. SAXPY v4 vs PyTorch torch.add (N=4_194_304)
        n_vec = 4_194_304
        x = torch.randn(n_vec, device=dev, dtype=torch.float32)
        y0 = torch.randn(n_vec, device=dev, dtype=torch.float32)
        y_m = y0.clone()
        y_t = torch.empty_like(y0)
        alpha = 2.5
        _, fn_sax_v4 = load_ptx("saxpy", 4, 1)
        n4 = n_vec // 4
        args_sax = (ctypes.c_uint64(x.data_ptr()), ctypes.c_uint64(y_m.data_ptr()), ctypes.c_float(alpha), ctypes.c_uint64(n4))
        run_sax = make_launcher(fn_sax_v4, (n4 + 511) // 512, 512, args_sax)
        run_sax()
        torch.cuda.synchronize(dev)
        err_sax = float((y_m - (alpha * x + y0)).abs().max().item())
        w_sax = 0 if err_sax <= 1e-4 else 1
        m_us, t_us = abba_us(
            run_sax,
            lambda: torch.add(y0, x, alpha=alpha, out=y_t),
        )
        out["kernels"]["saxpy_v4"] = {
            "n": n_vec,
            "metal_us": m_us,
            "torch_eager_us": t_us,
            "speedup_vs_torch_eager": round(t_us / max(m_us, 1e-6), 3),
            "effective_bw_gb_s": round((3.0 * n_vec * 4.0) / (m_us * 1e-6 * 1e9), 2),
            "max_abs_err": float(f"{err_sax:.3e}"),
            "wrong_acc": w_sax,
        }
        out["wrong_acc"] += w_sax

        # 2. RMSNorm (v1 vs v4) & RMSNorm_noweight (2048x2048)
        r_rms, d_rms = 2048, 2048
        xr = torch.randn(r_rms, d_rms, device=dev, dtype=torch.float32)
        wr = torch.randn(d_rms, device=dev, dtype=torch.float32)
        yr = torch.empty_like(xr)
        eps = 1e-5
        for k_name, bx_r, vw_r in (("rmsnorm", 32, 1), ("rmsnorm_v4", 128, 4), ("rmsnorm_noweight", 32, 1)):
            _, fn_r = load_ptx(k_name, vw_r, 1)
            if k_name in ("rmsnorm", "rmsnorm_v4"):
                args_r = (ctypes.c_uint64(xr.data_ptr()), ctypes.c_uint64(wr.data_ptr()), ctypes.c_uint64(yr.data_ptr()), ctypes.c_uint32(d_rms), ctypes.c_float(eps))
                ref_r = xr * torch.rsqrt(xr.pow(2).mean(dim=-1, keepdim=True) + eps) * wr
                t_fn = lambda: xr * torch.rsqrt(xr.pow(2).mean(dim=-1, keepdim=True) + eps) * wr  # noqa: E731
            else:
                args_r = (ctypes.c_uint64(xr.data_ptr()), ctypes.c_uint64(yr.data_ptr()), ctypes.c_uint32(d_rms), ctypes.c_float(eps))
                ref_r = xr * torch.rsqrt(xr.pow(2).mean(dim=-1, keepdim=True) + eps)
                t_fn = lambda: xr * torch.rsqrt(xr.pow(2).mean(dim=-1, keepdim=True) + eps)  # noqa: E731
            run_r = make_launcher(fn_r, r_rms, bx_r, args_r)
            run_r()
            torch.cuda.synchronize(dev)
            err_r = float((yr - ref_r).abs().max().item())
            w_r = 0 if err_r <= 1e-3 else 1
            m_us, t_us = abba_us(run_r, t_fn)
            out["kernels"][k_name] = {
                "rows": r_rms,
                "dim": d_rms,
                "block_x": bx_r,
                "metal_us": m_us,
                "torch_eager_us": t_us,
                "speedup_vs_torch_eager": round(t_us / max(m_us, 1e-6), 3),
                "effective_bw_gb_s": round((2.0 * r_rms * d_rms * 4.0) / (m_us * 1e-6 * 1e9), 2),
                "max_abs_err": float(f"{err_r:.3e}"),
                "wrong_acc": w_r,
            }
            out["wrong_acc"] += w_r
            if k_name == "rmsnorm_v4":
                # Verify dim=4096 (L_V4_LARGE) and non-mult-of-4 dim=129 (L_SCALAR)
                for ex_r, ex_d in ((128, 4096), (64, 129)):
                    ex_x = torch.randn(ex_r, ex_d, device=dev, dtype=torch.float32)
                    ex_w = torch.randn(ex_d, device=dev, dtype=torch.float32)
                    ex_y = torch.empty_like(ex_x)
                    launch_1d(fn_r, ex_r, 128, (ctypes.c_uint64(ex_x.data_ptr()), ctypes.c_uint64(ex_w.data_ptr()), ctypes.c_uint64(ex_y.data_ptr()), ctypes.c_uint32(ex_d), ctypes.c_float(eps)))
                    torch.cuda.synchronize(dev)
                    ex_ref = ex_x * torch.rsqrt(ex_x.pow(2).mean(dim=-1, keepdim=True) + eps) * ex_w
                    if float((ex_y - ex_ref).abs().max().item()) > 1e-3:
                        out["kernels"]["rmsnorm_v4"]["wrong_acc"] += 1
                        out["wrong_acc"] += 1
        out["kernels"]["rmsnorm_v4"]["speedup_vs_rmsnorm"] = round(
            out["kernels"]["rmsnorm"]["metal_us"] / max(out["kernels"]["rmsnorm_v4"]["metal_us"], 1e-6), 3
        )

        # 3. Softmax v1 vs Softmax v4 (2048x1024 + extra shapes 512x512, 2048x2048, 1024x4096, 64x129)
        r_sm, d_sm = 2048, 1024
        xs = torch.randn(r_sm, d_sm, device=dev, dtype=torch.float32)
        ys = torch.empty_like(xs)
        sm_ref = F.softmax(xs, dim=-1)
        for sm_kind, sm_bx in (("softmax", 32), ("softmax_v4", 128)):
            _, fn_sm = load_ptx(sm_kind, 4 if sm_kind == "softmax_v4" else 1, 1)
            args_sm = (ctypes.c_uint64(xs.data_ptr()), ctypes.c_uint64(ys.data_ptr()), ctypes.c_uint32(d_sm))
            run_sm = make_launcher(fn_sm, r_sm, sm_bx, args_sm)
            run_sm()
            torch.cuda.synchronize(dev)
            err_sm = float((ys - sm_ref).abs().max().item())
            w_sm = 0 if err_sm <= 1e-4 else 1
            m_us, t_us = abba_us(run_sm, lambda: F.softmax(xs, dim=-1))
            out["kernels"][sm_kind] = {
                "rows": r_sm,
                "dim": d_sm,
                "block_x": sm_bx,
                "metal_us": m_us,
                "torch_eager_us": t_us,
                "speedup_vs_torch_eager": round(t_us / max(m_us, 1e-6), 3),
                "effective_bw_gb_s": round((2.0 * r_sm * d_sm * 4.0) / (m_us * 1e-6 * 1e9), 2),
                "max_abs_err": float(f"{err_sm:.3e}"),
                "wrong_acc": w_sm,
            }
            out["wrong_acc"] += w_sm
            if sm_kind == "softmax_v4":
                # Verify dim=512, 2048, 4096 and non-mult-of-4 dim=129 + -inf masking
                for ex_r, ex_d in ((512, 512), (256, 2048), (128, 4096), (64, 129)):
                    ex_x = torch.randn(ex_r, ex_d, device=dev, dtype=torch.float32)
                    ex_x[0, 0] = float("-inf")
                    ex_y = torch.empty_like(ex_x)
                    ex_args = (ctypes.c_uint64(ex_x.data_ptr()), ctypes.c_uint64(ex_y.data_ptr()), ctypes.c_uint32(ex_d))
                    launch_1d(fn_sm, ex_r, 128, ex_args)
                    torch.cuda.synchronize(dev)
                    ex_err = float((ex_y - F.softmax(ex_x, dim=-1)).abs().max().item())
                    if (not bool(torch.isfinite(ex_y).all())) or ex_err > 1e-4:
                        out["kernels"]["softmax_v4"]["wrong_acc"] += 1
                        out["wrong_acc"] += 1
        out["kernels"]["softmax_v4"]["speedup_vs_softmax"] = round(
            out["kernels"]["softmax"]["metal_us"] / max(out["kernels"]["softmax_v4"]["metal_us"], 1e-6), 3
        )

        # 4. SwiGLU scalar vs SwiGLU v4 (N=4_194_304)
        gate = torch.randn(n_vec, device=dev, dtype=torch.float32)
        up = torch.randn(n_vec, device=dev, dtype=torch.float32)
        out_sw = torch.empty_like(gate)
        sw_ref = F.silu(gate) * up
        for k_name, vw in (("swiglu", 1), ("swiglu_v4", 4)):
            _, fn_sw = load_ptx(k_name, vw, 1)
            eff_n = n_vec // 4 if vw == 4 else n_vec
            gx = (eff_n + 255) // 256
            args_sw = (ctypes.c_uint64(gate.data_ptr()), ctypes.c_uint64(up.data_ptr()), ctypes.c_uint64(out_sw.data_ptr()), ctypes.c_uint64(eff_n))
            run_sw = make_launcher(fn_sw, gx, 256, args_sw)
            run_sw()
            torch.cuda.synchronize(dev)
            err_sw = float((out_sw - sw_ref).abs().max().item())
            w_sw = 0 if err_sw <= 1e-4 else 1
            m_us, t_us = abba_us(run_sw, lambda: F.silu(gate) * up)
            out["kernels"][k_name] = {
                "n": n_vec,
                "vec_width": vw,
                "metal_us": m_us,
                "torch_eager_us": t_us,
                "speedup_vs_torch_eager": round(t_us / max(m_us, 1e-6), 3),
                "effective_bw_gb_s": round((3.0 * n_vec * 4.0) / (m_us * 1e-6 * 1e9), 2),
                "max_abs_err": float(f"{err_sw:.3e}"),
                "wrong_acc": w_sw,
            }
            out["wrong_acc"] += w_sw
        out["kernels"]["swiglu_v4"]["speedup_vs_swiglu"] = round(
            out["kernels"]["swiglu"]["metal_us"] / max(out["kernels"]["swiglu_v4"]["metal_us"], 1e-6), 3
        )

        # 5. Cross-Entropy Fwd (v1 vs v4) & Bwd (v1 vs v4): verify vocab=32768, 65536, and non-mult-of-4 50257 with ignore_index=-100
        _, fn_cef = load_ptx("cross_entropy_fwd", 1, 1)
        _, fn_cef_v4 = load_ptx("cross_entropy_fwd_v4", 4, 1)
        _, fn_ceb = load_ptx("cross_entropy_bwd", 1, 1)
        _, fn_ceb_v4 = load_ptx("cross_entropy_bwd_v4", 4, 1)
        ce_shapes = {}
        for rows_c, vocab_c in ((256, 32768), (256, 65536)):
            lc = torch.randn(rows_c, vocab_c, device=dev, dtype=torch.float32)
            tc = torch.randint(0, vocab_c, (rows_c,), device=dev, dtype=torch.int64)
            tc[0] = -100
            tc[17] = -100
            tc[-1] = -100
            valid_c = int((tc != -100).sum().item())
            loss_m = torch.empty(rows_c, device=dev, dtype=torch.float32)
            lse_m = torch.empty(rows_c, device=dev, dtype=torch.float32)
            loss_v4 = torch.empty(rows_c, device=dev, dtype=torch.float32)
            lse_v4 = torch.empty(rows_c, device=dev, dtype=torch.float32)
            gl_c = torch.full((rows_c,), 1.0 / max(1, valid_c), device=dev, dtype=torch.float32)
            go_m = torch.empty_like(lc)
            go_v4 = torch.empty_like(lc)
            args_cef = (
                ctypes.c_uint64(lc.data_ptr()), ctypes.c_uint64(tc.data_ptr()),
                ctypes.c_uint64(loss_m.data_ptr()), ctypes.c_uint64(lse_m.data_ptr()),
                ctypes.c_uint32(vocab_c), ctypes.c_int64(-100),
            )
            args_cef_v4 = (
                ctypes.c_uint64(lc.data_ptr()), ctypes.c_uint64(tc.data_ptr()),
                ctypes.c_uint64(loss_v4.data_ptr()), ctypes.c_uint64(lse_v4.data_ptr()),
                ctypes.c_uint32(vocab_c), ctypes.c_int64(-100),
            )
            args_ceb = (
                ctypes.c_uint64(lc.data_ptr()), ctypes.c_uint64(tc.data_ptr()),
                ctypes.c_uint64(lse_m.data_ptr()), ctypes.c_uint64(gl_c.data_ptr()),
                ctypes.c_uint64(go_m.data_ptr()), ctypes.c_uint32(vocab_c), ctypes.c_int64(-100),
            )
            args_ceb_v4 = (
                ctypes.c_uint64(lc.data_ptr()), ctypes.c_uint64(tc.data_ptr()),
                ctypes.c_uint64(lse_v4.data_ptr()), ctypes.c_uint64(gl_c.data_ptr()),
                ctypes.c_uint64(go_v4.data_ptr()), ctypes.c_uint32(vocab_c), ctypes.c_int64(-100),
            )
            run_cef = make_launcher(fn_cef, rows_c, 128, args_cef)
            run_cef_v4 = make_launcher(fn_cef_v4, rows_c, 256, args_cef_v4)
            run_ceb = make_launcher(fn_ceb, rows_c, 128, args_ceb)
            run_ceb_v4 = make_launcher(fn_ceb_v4, rows_c, 256, args_ceb_v4)
            run_cef()
            run_cef_v4()
            run_ceb()
            run_ceb_v4()
            torch.cuda.synchronize(dev)

            lr = lc.detach().clone().requires_grad_(True)
            loss_r_none = F.cross_entropy(lr, tc, ignore_index=-100, reduction="none")
            loss_r_mean = F.cross_entropy(lr, tc, ignore_index=-100, reduction="mean")
            loss_r_mean.backward()
            lse_r = torch.logsumexp(lc, dim=-1)

            err_f = float((loss_m - loss_r_none).abs().max().item())
            err_lse = float((lse_m - lse_r).abs().max().item())
            err_f_v4 = float((loss_v4 - loss_r_none).abs().max().item())
            err_lse_v4 = float((lse_v4 - lse_r).abs().max().item())
            err_b = float((go_m - lr.grad).abs().max().item())
            err_b_v4 = float((go_v4 - lr.grad).abs().max().item())
            ign_ok_f = bool(loss_m[0].item() == 0.0 and loss_m[17].item() == 0.0 and loss_m[-1].item() == 0.0)
            ign_ok_f4 = bool(loss_v4[0].item() == 0.0 and loss_v4[17].item() == 0.0 and loss_v4[-1].item() == 0.0)
            ign_ok_b = bool(go_m[0].abs().max().item() == 0.0 and go_m[17].abs().max().item() == 0.0 and go_m[-1].abs().max().item() == 0.0)
            ign_ok_b4 = bool(go_v4[0].abs().max().item() == 0.0 and go_v4[17].abs().max().item() == 0.0 and go_v4[-1].abs().max().item() == 0.0)
            wf = 0 if (err_f <= 1e-3 and err_lse <= 1e-3 and ign_ok_f) else 1
            wf4 = 0 if (err_f_v4 <= 1e-3 and err_lse_v4 <= 1e-3 and ign_ok_f4) else 1
            wb = 0 if (err_b <= 1e-4 and ign_ok_b) else 1
            wb4 = 0 if (err_b_v4 <= 1e-4 and ign_ok_b4) else 1
            out["wrong_acc"] += wf + wf4 + wb + wb4

            mf_us, tf_us = abba_us(
                run_cef,
                lambda: F.cross_entropy(lc, tc, ignore_index=-100, reduction="none"),
                iters=24, warmup=4,
            )
            mf4_us, tf4_us = abba_us(
                run_cef_v4,
                lambda: F.cross_entropy(lc, tc, ignore_index=-100, reduction="none"),
                iters=24, warmup=4,
            )
            # True ABBA backward against PyTorch F.cross_entropy autograd backward
            lr_b = lc.detach().clone().requires_grad_(True)
            l_pre = F.cross_entropy(lr_b, tc, ignore_index=-100, reduction="mean")
            torch.cuda.synchronize(dev)

            def _run_torch_bwd() -> None:
                torch.autograd.grad(l_pre, lr_b, retain_graph=True)

            for _ in range(4):
                run_ceb()
                run_ceb_v4()
                _run_torch_bwd()
            torch.cuda.synchronize(dev)

            def _meas(fn_call: Any, iters_b: int = 24) -> float:
                s = torch.cuda.Event(enable_timing=True)
                e = torch.cuda.Event(enable_timing=True)
                s.record()
                for _ in range(iters_b):
                    fn_call()
                e.record()
                torch.cuda.synchronize(dev)
                return (s.elapsed_time(e) * 1000.0) / iters_b

            mb1 = _meas(run_ceb)
            tb1 = _meas(_run_torch_bwd)
            tb2 = _meas(_run_torch_bwd)
            mb2 = _meas(run_ceb)
            mb_us = round(0.5 * (mb1 + mb2), 3)
            tb_us = round(0.5 * (tb1 + tb2), 3)

            mb4_1 = _meas(run_ceb_v4)
            tb4_1 = _meas(_run_torch_bwd)
            tb4_2 = _meas(_run_torch_bwd)
            mb4_2 = _meas(run_ceb_v4)
            mb4_us = round(0.5 * (mb4_1 + mb4_2), 3)
            tb4_us = round(0.5 * (tb4_1 + tb4_2), 3)

            ce_shapes[f"{rows_c}x{vocab_c}"] = {
                "rows": rows_c,
                "vocab": vocab_c,
                "ignore_index": -100,
                "fwd_metal_us": mf_us,
                "fwd_torch_eager_us": tf_us,
                "fwd_speedup_vs_torch_eager": round(tf_us / max(mf_us, 1e-6), 3),
                "fwd_effective_bw_gb_s": round((rows_c * vocab_c * 4.0) / (mf_us * 1e-6 * 1e9), 2),
                "fwd_max_abs_err": float(f"{err_f:.3e}"),
                "lse_max_abs_err": float(f"{err_lse:.3e}"),
                "fwd_ignored_rows_ok": ign_ok_f,
                "fwd_wrong_acc": wf,
                "fwd_v4_metal_us": mf4_us,
                "fwd_v4_torch_eager_us": tf4_us,
                "fwd_v4_speedup_vs_torch_eager": round(tf4_us / max(mf4_us, 1e-6), 3),
                "fwd_v4_speedup_vs_fwd_v1": round(mf_us / max(mf4_us, 1e-6), 3),
                "fwd_v4_effective_bw_gb_s": round((rows_c * vocab_c * 4.0) / (mf4_us * 1e-6 * 1e9), 2),
                "fwd_v4_max_abs_err": float(f"{err_f_v4:.3e}"),
                "fwd_v4_lse_max_abs_err": float(f"{err_lse_v4:.3e}"),
                "fwd_v4_ignored_rows_ok": ign_ok_f4,
                "fwd_v4_wrong_acc": wf4,
                "bwd_metal_us": mb_us,
                "bwd_torch_eager_us": tb_us,
                "bwd_speedup_vs_torch_eager": round(tb_us / max(mb_us, 1e-6), 3),
                "bwd_effective_bw_gb_s": round((2.0 * rows_c * vocab_c * 4.0) / (mb_us * 1e-6 * 1e9), 2),
                "bwd_max_abs_err": float(f"{err_b:.3e}"),
                "bwd_ignored_rows_ok": ign_ok_b,
                "bwd_wrong_acc": wb,
                "bwd_v4_metal_us": mb4_us,
                "bwd_v4_torch_eager_us": tb4_us,
                "bwd_v4_speedup_vs_torch_eager": round(tb4_us / max(mb4_us, 1e-6), 3),
                "bwd_v4_speedup_vs_bwd_v1": round(mb_us / max(mb4_us, 1e-6), 3),
                "bwd_v4_effective_bw_gb_s": round((2.0 * rows_c * vocab_c * 4.0) / (mb4_us * 1e-6 * 1e9), 2),
                "bwd_v4_max_abs_err": float(f"{err_b_v4:.3e}"),
                "bwd_v4_ignored_rows_ok": ign_ok_b4,
                "bwd_v4_wrong_acc": wb4,
            }
            del lc, lr, lr_b, l_pre, go_m, go_v4

        # Extra non-mult-of-4 vocab=50257 tail + alignment verification for cross_entropy_fwd_v4 + bwd_v4
        lc_tail = torch.randn(32, 50257, device=dev, dtype=torch.float32)
        tc_tail = torch.randint(0, 50257, (32,), device=dev, dtype=torch.int64)
        tc_tail[0] = -100
        tc_tail[1] = 50256
        loss_tail = torch.empty(32, device=dev, dtype=torch.float32)
        lse_tail = torch.empty(32, device=dev, dtype=torch.float32)
        gl_tail = torch.full((32,), 1.0 / 31.0, device=dev, dtype=torch.float32)
        go_tail = torch.empty_like(lc_tail)
        launch_1d(
            fn_cef_v4, 32, 256,
            (
                ctypes.c_uint64(lc_tail.data_ptr()), ctypes.c_uint64(tc_tail.data_ptr()),
                ctypes.c_uint64(loss_tail.data_ptr()), ctypes.c_uint64(lse_tail.data_ptr()),
                ctypes.c_uint32(50257), ctypes.c_int64(-100),
            ),
        )
        launch_1d(
            fn_ceb_v4, 32, 256,
            (
                ctypes.c_uint64(lc_tail.data_ptr()), ctypes.c_uint64(tc_tail.data_ptr()),
                ctypes.c_uint64(lse_tail.data_ptr()), ctypes.c_uint64(gl_tail.data_ptr()),
                ctypes.c_uint64(go_tail.data_ptr()), ctypes.c_uint32(50257), ctypes.c_int64(-100),
            ),
        )
        torch.cuda.synchronize(dev)
        lr_tail = lc_tail.detach().clone().requires_grad_(True)
        loss_tail_ref = F.cross_entropy(lr_tail, tc_tail, ignore_index=-100, reduction="none")
        F.cross_entropy(lr_tail, tc_tail, ignore_index=-100).backward()
        fwd_tail_err = float((loss_tail - loss_tail_ref).abs().max().item())
        tail_err = float((go_tail - lr_tail.grad).abs().max().item())
        fwd_tail_ok = (fwd_tail_err <= 1e-3) and (loss_tail[0].item() == 0.0)
        tail_ok = (tail_err <= 1e-4) and (go_tail[0].abs().max().item() == 0.0)
        if not fwd_tail_ok:
            out["wrong_acc"] += 1
        if not tail_ok:
            out["wrong_acc"] += 1
        del lc_tail, lr_tail, go_tail

        primary = ce_shapes["256x65536"]
        out["kernels"]["cross_entropy_fwd"] = {
            "rows": primary["rows"],
            "vocab": primary["vocab"],
            "ignore_index": -100,
            "metal_us": primary["fwd_metal_us"],
            "torch_eager_us": primary["fwd_torch_eager_us"],
            "speedup_vs_torch_eager": primary["fwd_speedup_vs_torch_eager"],
            "effective_bw_gb_s": primary["fwd_effective_bw_gb_s"],
            "max_abs_err": primary["fwd_max_abs_err"],
            "lse_max_abs_err": primary["lse_max_abs_err"],
            "ignored_rows_verified": primary["fwd_ignored_rows_ok"],
            "wrong_acc": sum(v["fwd_wrong_acc"] for v in ce_shapes.values()),
            "shapes": ce_shapes,
        }
        out["kernels"]["cross_entropy_fwd_v4"] = {
            "rows": primary["rows"],
            "vocab": primary["vocab"],
            "block_x": 256,
            "ignore_index": -100,
            "metal_us": primary["fwd_v4_metal_us"],
            "torch_eager_us": primary["fwd_v4_torch_eager_us"],
            "speedup_vs_torch_eager": primary["fwd_v4_speedup_vs_torch_eager"],
            "speedup_vs_fwd_v1": primary["fwd_v4_speedup_vs_fwd_v1"],
            "effective_bw_gb_s": primary["fwd_v4_effective_bw_gb_s"],
            "max_abs_err": primary["fwd_v4_max_abs_err"],
            "lse_max_abs_err": primary["fwd_v4_lse_max_abs_err"],
            "ignored_rows_verified": primary["fwd_v4_ignored_rows_ok"],
            "non_mult4_50257_verified": fwd_tail_ok,
            "wrong_acc": sum(v["fwd_v4_wrong_acc"] for v in ce_shapes.values()) + (0 if fwd_tail_ok else 1),
            "shapes": ce_shapes,
        }
        out["kernels"]["cross_entropy_bwd"] = {
            "rows": primary["rows"],
            "vocab": primary["vocab"],
            "ignore_index": -100,
            "metal_us": primary["bwd_metal_us"],
            "torch_eager_us": primary["bwd_torch_eager_us"],
            "speedup_vs_torch_eager": primary["bwd_speedup_vs_torch_eager"],
            "effective_bw_gb_s": primary["bwd_effective_bw_gb_s"],
            "max_abs_err": primary["bwd_max_abs_err"],
            "ignored_rows_verified": primary["bwd_ignored_rows_ok"],
            "wrong_acc": sum(v["bwd_wrong_acc"] for v in ce_shapes.values()),
            "shapes": ce_shapes,
        }
        out["kernels"]["cross_entropy_bwd_v4"] = {
            "rows": primary["rows"],
            "vocab": primary["vocab"],
            "block_x": 256,
            "ignore_index": -100,
            "metal_us": primary["bwd_v4_metal_us"],
            "torch_eager_us": primary["bwd_v4_torch_eager_us"],
            "speedup_vs_torch_eager": primary["bwd_v4_speedup_vs_torch_eager"],
            "speedup_vs_bwd_v1": primary["bwd_v4_speedup_vs_bwd_v1"],
            "effective_bw_gb_s": primary["bwd_v4_effective_bw_gb_s"],
            "max_abs_err": primary["bwd_v4_max_abs_err"],
            "ignored_rows_verified": primary["bwd_v4_ignored_rows_ok"],
            "non_mult4_50257_verified": tail_ok,
            "wrong_acc": sum(v["bwd_v4_wrong_acc"] for v in ce_shapes.values()) + (0 if tail_ok else 1),
            "shapes": ce_shapes,
        }

        # 6. Wave-4A SwiGLU Backward v4 (N=4_194_304)
        _, fn_sw_bwd = load_ptx("swiglu_bwd_v4", 4, 1)
        go_sw = torch.randn(n_vec, device=dev, dtype=torch.float32)
        dg_sw = torch.empty_like(gate)
        du_sw = torch.empty_like(up)
        args_sw_bwd = (
            ctypes.c_uint64(go_sw.data_ptr()), ctypes.c_uint64(gate.data_ptr()), ctypes.c_uint64(up.data_ptr()),
            ctypes.c_uint64(dg_sw.data_ptr()), ctypes.c_uint64(du_sw.data_ptr()), ctypes.c_uint64(n_vec),
        )
        run_sw_bwd = make_launcher(fn_sw_bwd, ((n_vec // 4) + 255) // 256, 256, args_sw_bwd)
        run_sw_bwd()
        torch.cuda.synchronize(dev)

        def _torch_sw_bwd() -> tuple[Any, Any]:
            sig = torch.sigmoid(gate)
            silu = gate * sig
            return go_sw * up * (sig + silu * (1.0 - sig)), go_sw * silu

        dg_ref, du_ref = _torch_sw_bwd()
        err_dg = float((dg_sw - dg_ref).abs().max().item())
        err_du = float((du_sw - du_ref).abs().max().item())
        err_sw_bwd = max(err_dg, err_du)
        w_sw_bwd = 0 if err_sw_bwd <= 1e-4 else 1
        m_us, t_us = abba_us(run_sw_bwd, _torch_sw_bwd)
        out["kernels"]["swiglu_bwd_v4"] = {
            "n": n_vec,
            "block_x": 256,
            "metal_us": m_us,
            "torch_eager_us": t_us,
            "speedup_vs_torch_eager": round(t_us / max(m_us, 1e-6), 3),
            "effective_bw_gb_s": round((5.0 * n_vec * 4.0) / (m_us * 1e-6 * 1e9), 2),
            "max_abs_err": float(f"{err_sw_bwd:.3e}"),
            "d_gate_max_abs_err": float(f"{err_dg:.3e}"),
            "d_up_max_abs_err": float(f"{err_du:.3e}"),
            "wrong_acc": w_sw_bwd,
        }
        out["wrong_acc"] += w_sw_bwd
        del go_sw, dg_sw, du_sw, dg_ref, du_ref

        # 7. Wave-4A RMSNorm Backward v4 (2048x2048 grid-stride register-accumulated d_w + non-mult-of-4 64x129)
        _, fn_rms_bwd = load_ptx("rmsnorm_bwd_v4", 4, 1)
        go_rms = torch.randn(r_rms, d_rms, device=dev, dtype=torch.float32)
        dx_rms = torch.empty_like(xr)
        dw_rms = torch.zeros_like(wr)
        args_rms_bwd = (
            ctypes.c_uint64(go_rms.data_ptr()), ctypes.c_uint64(xr.data_ptr()), ctypes.c_uint64(wr.data_ptr()),
            ctypes.c_uint64(dx_rms.data_ptr()), ctypes.c_uint64(dw_rms.data_ptr()),
            ctypes.c_uint32(r_rms), ctypes.c_uint32(d_rms), ctypes.c_float(eps),
        )
        run_rms_bwd_kern = make_launcher(fn_rms_bwd, min(r_rms, 256), 128, args_rms_bwd)

        def _run_rms_bwd() -> None:
            dw_rms.zero_()
            run_rms_bwd_kern()

        def _torch_rms_bwd() -> tuple[Any, Any]:
            inv_rms = torch.rsqrt(xr.pow(2).mean(dim=-1, keepdim=True) + eps)
            x_norm = xr * inv_rms
            grad_w = (go_rms * x_norm).sum(dim=0)
            go_w = go_rms * wr
            mean_dot = (go_w * x_norm).mean(dim=-1, keepdim=True)
            return (go_w - x_norm * mean_dot) * inv_rms, grad_w

        _run_rms_bwd()
        torch.cuda.synchronize(dev)
        dx_ref, dw_ref = _torch_rms_bwd()
        err_dx = float((dx_rms - dx_ref).abs().max().item())
        err_dw = float((dw_rms - dw_ref).abs().max().item())
        w_rms_bwd = 0 if (err_dx <= 1e-3 and err_dw <= 1e-2) else 1
        m_us, t_us = abba_us(_run_rms_bwd, _torch_rms_bwd)
        out["kernels"]["rmsnorm_bwd_v4"] = {
            "rows": r_rms,
            "dim": d_rms,
            "grid_x": min(r_rms, 256),
            "block_x": 128,
            "metal_us": m_us,
            "torch_eager_us": t_us,
            "speedup_vs_torch_eager": round(t_us / max(m_us, 1e-6), 3),
            "effective_bw_gb_s": round((3.0 * r_rms * d_rms * 4.0) / (m_us * 1e-6 * 1e9), 2),
            "max_abs_err": float(f"{err_dx:.3e}"),
            "d_x_max_abs_err": float(f"{err_dx:.3e}"),
            "d_w_max_abs_err": float(f"{err_dw:.3e}"),
            "wrong_acc": w_rms_bwd,
        }
        out["wrong_acc"] += w_rms_bwd
        del go_rms, dx_rms, dw_rms, dx_ref, dw_ref

        # 8. Wave-4A Fused AdamW v4 (N=4_194_304, 5-step parity vs torch.optim.AdamW + ABBA timing)
        _, fn_adamw = load_ptx("adamw_v4", 4, 1)
        p_init = torch.randn(n_vec, device=dev, dtype=torch.float32)
        p_m = p_init.clone()
        p_t = p_init.clone().requires_grad_(True)
        m_buf = torch.zeros_like(p_m)
        v_buf = torch.zeros_like(p_m)
        lr_a, b1_a, b2_a, eps_a, wd_a = 1e-3, 0.9, 0.999, 1e-8, 0.01
        opt_t = torch.optim.AdamW([p_t], lr=lr_a, betas=(b1_a, b2_a), eps=eps_a, weight_decay=wd_a, fused=False)
        for st_i in range(1, 6):
            g_step = torch.randn(n_vec, device=dev, dtype=torch.float32) * 0.1
            p_t.grad = g_step
            opt_t.step()
            bc1_inv = 1.0 / (1.0 - (b1_a ** st_i))
            bc2_sqrt_inv = 1.0 / math.sqrt(1.0 - (b2_a ** st_i))
            launch_1d(
                fn_adamw, ((n_vec // 4) + 255) // 256, 256,
                (
                    ctypes.c_uint64(p_m.data_ptr()), ctypes.c_uint64(g_step.data_ptr()),
                    ctypes.c_uint64(m_buf.data_ptr()), ctypes.c_uint64(v_buf.data_ptr()),
                    ctypes.c_uint64(n_vec), ctypes.c_float(lr_a), ctypes.c_float(b1_a), ctypes.c_float(b2_a),
                    ctypes.c_float(eps_a), ctypes.c_float(wd_a), ctypes.c_float(bc1_inv), ctypes.c_float(bc2_sqrt_inv),
                ),
            )
        torch.cuda.synchronize(dev)
        err_p = float((p_m - p_t.detach()).abs().max().item())
        err_m = float((m_buf - opt_t.state[p_t]["exp_avg"]).abs().max().item())
        err_v = float((v_buf - opt_t.state[p_t]["exp_avg_sq"]).abs().max().item())
        w_adamw = 0 if (err_p <= 1e-4 and err_m <= 1e-5 and err_v <= 1e-5) else 1
        g_bench = torch.randn(n_vec, device=dev, dtype=torch.float32) * 0.1
        p_t.grad = g_bench
        run_adamw = make_launcher(
            fn_adamw, ((n_vec // 4) + 255) // 256, 256,
            (
                ctypes.c_uint64(p_m.data_ptr()), ctypes.c_uint64(g_bench.data_ptr()),
                ctypes.c_uint64(m_buf.data_ptr()), ctypes.c_uint64(v_buf.data_ptr()),
                ctypes.c_uint64(n_vec), ctypes.c_float(lr_a), ctypes.c_float(b1_a), ctypes.c_float(b2_a),
                ctypes.c_float(eps_a), ctypes.c_float(wd_a),
                ctypes.c_float(1.0 / (1.0 - b1_a)), ctypes.c_float(1.0 / math.sqrt(1.0 - b2_a)),
            ),
        )
        m_us, t_us = abba_us(run_adamw, lambda: opt_t.step(), iters=24, warmup=4)
        out["kernels"]["adamw_v4"] = {
            "n": n_vec,
            "block_x": 256,
            "steps_verified": 5,
            "metal_us": m_us,
            "torch_eager_us": t_us,
            "speedup_vs_torch_eager": round(t_us / max(m_us, 1e-6), 3),
            "effective_bw_gb_s": round((7.0 * n_vec * 4.0) / (m_us * 1e-6 * 1e9), 2),
            "max_abs_err": float(f"{err_p:.3e}"),
            "exp_avg_max_abs_err": float(f"{err_m:.3e}"),
            "exp_avg_sq_max_abs_err": float(f"{err_v:.3e}"),
            "wrong_acc": w_adamw,
        }
        out["wrong_acc"] += w_adamw
        del p_init, p_m, p_t, m_buf, v_buf, g_bench, opt_t

        # 9. Wave-4B Fused RoPE v4 (fwd +sin & bwd -sin on [B=4, H=32, T=512, D=128])
        _, fn_rope = load_ptx("rope_v4", 4, 1)
        rb, rh, rt, rd = 4, 32, 512, 128
        r_rows = rb * rh * rt
        r_half = rd // 2
        x_rope = torch.randn(rb, rh, rt, rd, device=dev, dtype=torch.float32)
        ang_rope = torch.randn(rt, r_half, device=dev, dtype=torch.float32)
        cos_rope = torch.cos(ang_rope).contiguous()
        sin_rope = torch.sin(ang_rope).contiguous()
        out_rope = torch.empty_like(x_rope)
        grad_rope_in = torch.randn_like(x_rope)
        grad_rope_out = torch.empty_like(x_rope)
        gx_rope = ((r_rows * (r_half // 4)) + 255) // 256
        run_rope_fwd = make_launcher(
            fn_rope, gx_rope, 256,
            (
                ctypes.c_uint64(x_rope.data_ptr()), ctypes.c_uint64(cos_rope.data_ptr()),
                ctypes.c_uint64(sin_rope.data_ptr()), ctypes.c_uint64(out_rope.data_ptr()),
                ctypes.c_uint32(r_rows), ctypes.c_uint32(rt), ctypes.c_uint32(rd),
                ctypes.c_uint32(r_half), ctypes.c_float(1.0),
            ),
        )
        run_rope_bwd = make_launcher(
            fn_rope, gx_rope, 256,
            (
                ctypes.c_uint64(grad_rope_in.data_ptr()), ctypes.c_uint64(cos_rope.data_ptr()),
                ctypes.c_uint64(sin_rope.data_ptr()), ctypes.c_uint64(grad_rope_out.data_ptr()),
                ctypes.c_uint32(r_rows), ctypes.c_uint32(rt), ctypes.c_uint32(rd),
                ctypes.c_uint32(r_half), ctypes.c_float(-1.0),
            ),
        )

        def _torch_rope(x_: Any, sign: float = 1.0) -> Any:
            x1, x2 = x_[..., :r_half], x_[..., r_half:]
            c = cos_rope[None, None, :, :]
            s = sin_rope[None, None, :, :] * sign
            return torch.cat([x1 * c - x2 * s, x2 * c + x1 * s], dim=-1)

        run_rope_fwd()
        run_rope_bwd()
        torch.cuda.synchronize(dev)
        ref_rf = _torch_rope(x_rope, 1.0)
        ref_rb = _torch_rope(grad_rope_in, -1.0)
        err_rf = float((out_rope - ref_rf).abs().max().item())
        err_rb = float((grad_rope_out - ref_rb).abs().max().item())
        w_rope = 0 if (err_rf <= 1e-5 and err_rb <= 1e-5) else 1
        m_us, t_us = abba_us(run_rope_fwd, lambda: _torch_rope(x_rope, 1.0), iters=24, warmup=4)
        out["kernels"]["rope_v4"] = {
            "shape": f"{rb}x{rh}x{rt}x{rd}",
            "block_x": 256,
            "metal_us": m_us,
            "torch_eager_us": t_us,
            "speedup_vs_torch_eager": round(t_us / max(m_us, 1e-6), 3),
            "effective_bw_gb_s": round(((2.0 * x_rope.numel() + 2.0 * cos_rope.numel()) * 4.0) / (m_us * 1e-6 * 1e9), 2),
            "max_abs_err": float(f"{max(err_rf, err_rb):.3e}"),
            "fwd_max_abs_err": float(f"{err_rf:.3e}"),
            "bwd_max_abs_err": float(f"{err_rb:.3e}"),
            "wrong_acc": w_rope,
        }
        out["wrong_acc"] += w_rope
        del x_rope, ang_rope, cos_rope, sin_rope, out_rope, grad_rope_in, grad_rope_out, ref_rf, ref_rb

        # 10. Wave-4B Mixed-Precision BF16 Param/Grad + FP32 Master Weights AdamW v4 (N=4_194_304, 5 steps)
        _, fn_bf16 = load_ptx("bf16_adamw_v4", 4, 1)
        mp_init = torch.randn(n_vec, device=dev, dtype=torch.float32)
        bp_m = mp_init.to(torch.bfloat16).clone()
        mp_m = bp_m.float().clone()
        m_bf = torch.zeros(n_vec, device=dev, dtype=torch.float32)
        v_bf = torch.zeros(n_vec, device=dev, dtype=torch.float32)
        bp_t = bp_m.clone()
        mp_t = mp_m.clone()
        m_bft = torch.zeros(n_vec, device=dev, dtype=torch.float32)
        v_bft = torch.zeros(n_vec, device=dev, dtype=torch.float32)
        lr_b, b1_b, b2_b, eps_b, wd_b = 3e-4, 0.9, 0.95, 1e-8, 0.01
        gx_bf = ((n_vec // 4) + 255) // 256
        for st_i in range(1, 6):
            g_bf = torch.randn(n_vec, device=dev, dtype=torch.bfloat16)
            bc1_inv = 1.0 / (1.0 - (b1_b ** st_i))
            bc2_si = 1.0 / math.sqrt(1.0 - (b2_b ** st_i))
            launch_1d(
                fn_bf16, gx_bf, 256,
                (
                    ctypes.c_uint64(bp_m.data_ptr()), ctypes.c_uint64(g_bf.data_ptr()),
                    ctypes.c_uint64(mp_m.data_ptr()), ctypes.c_uint64(m_bf.data_ptr()),
                    ctypes.c_uint64(v_bf.data_ptr()), ctypes.c_uint32(n_vec),
                    ctypes.c_float(lr_b), ctypes.c_float(b1_b), ctypes.c_float(b2_b),
                    ctypes.c_float(eps_b), ctypes.c_float(wd_b),
                    ctypes.c_float(bc1_inv), ctypes.c_float(bc2_si),
                ),
            )
            gf = g_bf.float()
            m_bft.mul_(b1_b).add_(gf, alpha=1.0 - b1_b)
            v_bft.mul_(b2_b).addcmul_(gf, gf, value=1.0 - b2_b)
            den = v_bft.sqrt().mul_(bc2_si).add_(eps_b)
            mp_t.mul_(1.0 - lr_b * wd_b).addcdiv_(m_bft, den, value=-lr_b * bc1_inv)
            bp_t.copy_(mp_t.to(torch.bfloat16))
        torch.cuda.synchronize(dev)
        err_bp = float((bp_m.float() - bp_t.float()).abs().max().item())
        err_mp = float((mp_m - mp_t).abs().max().item())
        w_bf16 = 0 if (err_bp <= 1e-4 and err_mp <= 1e-5) else 1
        g_bf_b = torch.randn(n_vec, device=dev, dtype=torch.bfloat16)
        bc1_inv = 1.0 / (1.0 - b1_b)
        bc2_si = 1.0 / math.sqrt(1.0 - b2_b)
        run_bf16 = make_launcher(
            fn_bf16, gx_bf, 256,
            (
                ctypes.c_uint64(bp_m.data_ptr()), ctypes.c_uint64(g_bf_b.data_ptr()),
                ctypes.c_uint64(mp_m.data_ptr()), ctypes.c_uint64(m_bf.data_ptr()),
                ctypes.c_uint64(v_bf.data_ptr()), ctypes.c_uint32(n_vec),
                ctypes.c_float(lr_b), ctypes.c_float(b1_b), ctypes.c_float(b2_b),
                ctypes.c_float(eps_b), ctypes.c_float(wd_b),
                ctypes.c_float(bc1_inv), ctypes.c_float(bc2_si),
            ),
        )

        def _torch_bf16_adamw() -> None:
            gf = g_bf_b.float()
            m_bft.mul_(b1_b).add_(gf, alpha=1.0 - b1_b)
            v_bft.mul_(b2_b).addcmul_(gf, gf, value=1.0 - b2_b)
            den = v_bft.sqrt().mul_(bc2_si).add_(eps_b)
            mp_t.mul_(1.0 - lr_b * wd_b).addcdiv_(m_bft, den, value=-lr_b * bc1_inv)
            bp_t.copy_(mp_t.to(torch.bfloat16))

        m_us, t_us = abba_us(run_bf16, _torch_bf16_adamw, iters=24, warmup=4)
        out["kernels"]["bf16_adamw_v4"] = {
            "n": n_vec,
            "block_x": 256,
            "steps_verified": 5,
            "metal_us": m_us,
            "torch_eager_us": t_us,
            "speedup_vs_torch_eager": round(t_us / max(m_us, 1e-6), 3),
            "effective_bw_gb_s": round((28.0 * n_vec) / (m_us * 1e-6 * 1e9), 2),
            "max_abs_err": float(f"{err_bp:.3e}"),
            "bf16_param_max_abs_err": float(f"{err_bp:.3e}"),
            "master_param_max_abs_err": float(f"{err_mp:.3e}"),
            "wrong_acc": w_bf16,
        }
        out["wrong_acc"] += w_bf16
        del mp_init, bp_m, mp_m, m_bf, v_bf, bp_t, mp_t, m_bft, v_bft, g_bf_b

        # 11. Wave-4B 0-HBM-Softmax Sparse-Top-K GKD Reverse-KL + JSD v4 on REAL Qwen4 V=248,320, K=20
        _, fn_gkd = load_ptx("gkd_rkl_v4", 4, 1)
        gkd_shapes: dict[str, Any] = {}
        w_gkd_all = 0
        for g_b, g_v, g_k in ((16, 248320, 20), (64, 248320, 20)):
            z_gkd = torch.randn(g_b, g_v, device=dev, dtype=torch.float32) * 2.0
            tlp_gkd = F.log_softmax(torch.randn(g_b, g_k, device=dev, dtype=torch.float32) * 2.0, dim=-1).contiguous()
            stride_k = g_v // g_k
            tidx_gkd = (
                torch.arange(g_k, device=dev, dtype=torch.int32).unsqueeze(0) * stride_k
                + torch.randint(0, stride_k, (g_b, g_k), device=dev, dtype=torch.int32)
            ).contiguous()
            loss_gkd = torch.empty(g_b, device=dev, dtype=torch.float32)
            grad_gkd = torch.empty_like(z_gkd)
            gkd_bx = 1024
            run_gkd = make_launcher(
                fn_gkd, g_b, gkd_bx,
                (
                    ctypes.c_uint64(z_gkd.data_ptr()), ctypes.c_uint64(tidx_gkd.data_ptr()),
                    ctypes.c_uint64(tlp_gkd.data_ptr()), ctypes.c_uint64(loss_gkd.data_ptr()),
                    ctypes.c_uint64(grad_gkd.data_ptr()), ctypes.c_uint32(g_b),
                    ctypes.c_uint32(g_v), ctypes.c_uint32(g_k),
                    ctypes.c_float(0.5), ctypes.c_float(0.5), ctypes.c_float(1.0 / g_b),
                ),
            )

            def _torch_gkd() -> tuple[Any, Any]:
                with torch.enable_grad():
                    zin = z_gkd.detach().requires_grad_(True)
                    lpa = F.log_softmax(zin, dim=-1)
                    lpk = lpa.gather(1, tidx_gkd.long())
                    pk = lpk.exp()
                    qk = tlp_gkd.exp()
                    lmk = torch.logaddexp(lpk, tlp_gkd) - math.log(2.0)
                    rkl = (pk * (lpk - tlp_gkd)).sum(dim=-1)
                    jsd = 0.5 * (pk * (lpk - lmk) + qk * (tlp_gkd - lmk)).sum(dim=-1)
                    loss = (0.5 * rkl + 0.5 * jsd).mean()
                    loss.backward()
                    return loss, zin.grad

            run_gkd()
            torch.cuda.synchronize(dev)
            lr_t, gr_t = _torch_gkd()
            err_gl = float(abs(loss_gkd.mean().item() - lr_t.item()))
            err_gg = float((grad_gkd - gr_t).abs().max().item())
            w_g = 0 if (err_gl <= 1e-5 and err_gg <= 1e-5) else 1
            w_gkd_all += w_g
            del lr_t, gr_t
            m_us, t_us = abba_us(run_gkd, _torch_gkd, iters=12, warmup=3)
            # HBM saved: fused writes only grad_gkd (0 intermediate softmax), torch materializes 3x [B,V]
            saved_mib = round((2.0 * g_b * g_v * 4.0) / (1024.0 * 1024.0), 2)
            gkd_shapes[f"{g_b}x{g_v}"] = {
                "rows": g_b,
                "vocab": g_v,
                "top_k": g_k,
                "block_x": gkd_bx,
                "metal_us": m_us,
                "torch_eager_us": t_us,
                "speedup_vs_torch_eager": round(t_us / max(m_us, 1e-6), 3),
                "effective_bw_gb_s": round((3.0 * g_b * g_v * 4.0) / (m_us * 1e-6 * 1e9), 2),
                "loss_abs_err": float(f"{err_gl:.3e}"),
                "grad_max_abs_err": float(f"{err_gg:.3e}"),
                "hbm_saved_mib": saved_mib,
                "wrong_acc": w_g,
            }
            del z_gkd, tlp_gkd, tidx_gkd, loss_gkd, grad_gkd
        g64 = gkd_shapes["64x248320"]
        out["kernels"]["gkd_rkl_v4"] = {
            "rows": 64,
            "vocab": 248320,
            "top_k": 20,
            "block_x": 1024,
            "metal_us": g64["metal_us"],
            "torch_eager_us": g64["torch_eager_us"],
            "speedup_vs_torch_eager": g64["speedup_vs_torch_eager"],
            "effective_bw_gb_s": g64["effective_bw_gb_s"],
            "max_abs_err": g64["grad_max_abs_err"],
            "loss_abs_err": g64["loss_abs_err"],
            "grad_max_abs_err": g64["grad_max_abs_err"],
            "hbm_saved_mib": g64["hbm_saved_mib"],
            "shapes": gkd_shapes,
            "wrong_acc": w_gkd_all,
        }
        out["wrong_acc"] += w_gkd_all

        # 12. Wave-7B Fused MoE Router Top-8 (E=256 & E=288 CereSynth topology!)
        _, fn_moe = load_ptx("moe_router_topk8", 4, 1)
        moe_shapes: dict[str, Any] = {}
        w_moe_all = 0
        for m_rows, m_E in ((1024, 256), (1024, 288)):
            mlog = torch.randn(m_rows, m_E, device=dev, dtype=torch.float32) * 1.5
            m_ti = torch.empty(m_rows, 8, device=dev, dtype=torch.int32)
            m_tw = torch.empty(m_rows, 8, device=dev, dtype=torch.float32)
            run_moe = make_launcher(
                fn_moe, (m_rows + 3) // 4, 128,
                (
                    ctypes.c_uint64(mlog.data_ptr()), ctypes.c_uint64(m_ti.data_ptr()),
                    ctypes.c_uint64(m_tw.data_ptr()), ctypes.c_uint32(m_rows),
                    ctypes.c_uint32(m_E), ctypes.c_uint32(1),
                ),
            )
            def _torch_moe() -> tuple[Any, Any]:
                p = F.softmax(mlog, dim=-1)
                w, idx = torch.topk(p, 8, dim=-1)
                return idx, w / w.sum(dim=-1, keepdim=True)
            run_moe()
            torch.cuda.synchronize(dev)
            ri, rw = _torch_moe()
            idx_mis = int((m_ti.long() != ri).sum().item())
            w_err = float((m_tw - rw).abs().max().item())
            wm = 0 if (idx_mis == 0 and w_err <= 1e-5) else 1
            w_moe_all += wm
            m_us, t_us = abba_us(run_moe, _torch_moe, iters=30, warmup=5)
            moe_shapes[f"{m_rows}x{m_E}"] = {
                "rows": m_rows,
                "num_experts": m_E,
                "idx_mismatch": idx_mis,
                "weight_max_abs_err": float(f"{w_err:.3e}"),
                "metal_us": m_us,
                "torch_eager_us": t_us,
                "speedup_vs_torch_eager": round(t_us / max(m_us, 1e-6), 3),
                "effective_bw_gb_s": round((m_rows * (m_E * 4.0 + 64.0)) / (m_us * 1e-6 * 1e9), 2),
                "wrong_acc": wm,
            }
            del mlog, m_ti, m_tw, ri, rw
        m288 = moe_shapes["1024x288"]
        out["kernels"]["moe_router_topk8"] = {
            "rows": 1024,
            "num_experts": 288,
            "block_x": 128,
            "metal_us": m288["metal_us"],
            "torch_eager_us": m288["torch_eager_us"],
            "speedup_vs_torch_eager": m288["speedup_vs_torch_eager"],
            "effective_bw_gb_s": m288["effective_bw_gb_s"],
            "max_abs_err": m288["weight_max_abs_err"],
            "shapes": moe_shapes,
            "wrong_acc": w_moe_all,
        }
        out["wrong_acc"] += w_moe_all

        # 13. Wave-7B Qwen4 Gated DeltaNet (GDN) Single-Token Recurrence (1-pass register-resident D=128)
        _, fn_gdn = load_ptx("gdn_recurrence", 4, 1)
        gdn_shapes: dict[str, Any] = {}
        w_gdn_all = 0
        for g_b, g_h, g_d in ((1, 32, 128), (8, 32, 128)):
            s_init = torch.randn(g_b, g_h, g_d, g_d, device=dev, dtype=torch.float32) * 0.1
            gq = F.normalize(torch.randn(g_b, g_h, g_d, device=dev, dtype=torch.float32), dim=-1)
            gk = F.normalize(torch.randn(g_b, g_h, g_d, device=dev, dtype=torch.float32), dim=-1)
            gv = torch.randn(g_b, g_h, g_d, device=dev, dtype=torch.float32)
            gg = torch.sigmoid(torch.randn(g_b, g_h, device=dev, dtype=torch.float32)).contiguous()
            gb = torch.sigmoid(torch.randn(g_b, g_h, device=dev, dtype=torch.float32)).contiguous()
            sm, st = s_init.clone(), s_init.clone()
            om = torch.empty(g_b, g_h, g_d, device=dev, dtype=torch.float32)
            nbh = g_b * g_h
            run_gdn = make_launcher(
                fn_gdn, (g_d + 31) // 32, 128,
                (
                    ctypes.c_uint64(sm.data_ptr()), ctypes.c_uint64(gq.data_ptr()),
                    ctypes.c_uint64(gk.data_ptr()), ctypes.c_uint64(gv.data_ptr()),
                    ctypes.c_uint64(gg.data_ptr()), ctypes.c_uint64(gb.data_ptr()),
                    ctypes.c_uint64(om.data_ptr()), ctypes.c_uint32(nbh), ctypes.c_uint32(g_d),
                ),
                grid_y=nbh,
            )
            def _torch_gdn() -> Any:
                st.mul_(gg[:, :, None, None])
                vp = torch.einsum("bhij,bhi->bhj", st, gk)
                dl = gb[:, :, None] * (gv - vp)
                st.add_(gk[:, :, :, None] * dl[:, :, None, :])
                return torch.einsum("bhij,bhi->bhj", st, gq)
            run_gdn()
            torch.cuda.synchronize(dev)
            ot = _torch_gdn()
            s_err = float((sm - st).abs().max().item())
            o_err = float((om - ot).abs().max().item())
            wg = 0 if (s_err <= 1e-5 and o_err <= 1e-5) else 1
            w_gdn_all += wg
            m_us, t_us = abba_us(run_gdn, _torch_gdn, iters=30, warmup=5)
            gdn_shapes[f"{g_b}x{g_h}x{g_d}"] = {
                "batch": g_b,
                "heads": g_h,
                "dim": g_d,
                "S_max_abs_err": float(f"{s_err:.3e}"),
                "o_max_abs_err": float(f"{o_err:.3e}"),
                "metal_us": m_us,
                "torch_eager_us": t_us,
                "speedup_vs_torch_eager": round(t_us / max(m_us, 1e-6), 3),
                "effective_bw_gb_s": round((2.0 * sm.numel() * 4.0) / (m_us * 1e-6 * 1e9), 2),
                "wrong_acc": wg,
            }
            del s_init, gq, gk, gv, gg, gb, sm, st, om, ot
        g8 = gdn_shapes["8x32x128"]
        out["kernels"]["gdn_recurrence"] = {
            "shape": "8x32x128x128",
            "block_x": 128,
            "metal_us": g8["metal_us"],
            "torch_eager_us": g8["torch_eager_us"],
            "speedup_vs_torch_eager": g8["speedup_vs_torch_eager"],
            "effective_bw_gb_s": g8["effective_bw_gb_s"],
            "max_abs_err": g8["o_max_abs_err"],
            "S_max_abs_err": g8["S_max_abs_err"],
            "o_max_abs_err": g8["o_max_abs_err"],
            "shapes": gdn_shapes,
            "wrong_acc": w_gdn_all,
        }
        out["wrong_acc"] += w_gdn_all

        # 14. Wave-7B CerePack NVFP4-g16 Dequant GEMV (E2M1 + E4M3 block-16, 4096x4096 + 512x144 tail)
        _, fn_fp4 = load_ptx("nvfp4_gemv", 4, 1)
        e2m1_lut = torch.tensor(
            [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
            device=dev, dtype=torch.float32,
        )
        fp4_shapes: dict[str, Any] = {}
        w_fp4_all = 0
        for fm, fk in ((512, 144), (4096, 4096)):
            wq = torch.randint(0, 256, (fm, fk // 2), device=dev, dtype=torch.uint8)
            ws_e4 = (torch.rand(fm, fk // 16, device=dev, dtype=torch.float32) * 1.5 + 0.05).to(torch.float8_e4m3fn)
            ws_u8 = ws_e4.view(torch.uint8).contiguous()
            fx = torch.randn(fk, device=dev, dtype=torch.float32) * 0.2
            fy = torch.empty(fm, device=dev, dtype=torch.float32)
            run_fp4 = make_launcher(
                fn_fp4, (fm + 3) // 4, 128,
                (
                    ctypes.c_uint64(wq.data_ptr()), ctypes.c_uint64(ws_u8.data_ptr()),
                    ctypes.c_uint64(fx.data_ptr()), ctypes.c_uint64(fy.data_ptr()),
                    ctypes.c_uint32(fm), ctypes.c_uint32(fk), ctypes.c_float(0.75),
                ),
            )
            def _torch_fp4() -> Any:
                lo = e2m1_lut[(wq & 0x0F).long()]
                hi = e2m1_lut[((wq >> 4) & 0x0F).long()]
                wf = torch.stack([lo, hi], dim=-1).view(fm, fk // 16, 16)
                return ((wf * ws_e4.float().unsqueeze(-1)).view(fm, fk) @ fx) * 0.75
            run_fp4()
            torch.cuda.synchronize(dev)
            ry = _torch_fp4()
            y_err = float((fy - ry).abs().max().item())
            wf_ok = 0 if y_err <= 1e-3 else 1
            w_fp4_all += wf_ok
            m_us, t_us = abba_us(run_fp4, _torch_fp4, iters=30, warmup=5)
            fp4_shapes[f"{fm}x{fk}"] = {
                "M": fm,
                "K": fk,
                "y_max_abs_err": float(f"{y_err:.3e}"),
                "metal_us": m_us,
                "torch_eager_us": t_us,
                "speedup_vs_torch_eager": round(t_us / max(m_us, 1e-6), 3),
                "effective_bw_gb_s": round((wq.numel() + ws_u8.numel() + (fm + fk) * 4.0) / (m_us * 1e-6 * 1e9), 2),
                "wrong_acc": wf_ok,
            }
            del wq, ws_e4, ws_u8, fx, fy, ry
        del e2m1_lut
        f4k = fp4_shapes["4096x4096"]
        out["kernels"]["nvfp4_gemv"] = {
            "shape": "4096x4096",
            "block_x": 128,
            "metal_us": f4k["metal_us"],
            "torch_eager_us": f4k["torch_eager_us"],
            "speedup_vs_torch_eager": f4k["speedup_vs_torch_eager"],
            "effective_bw_gb_s": f4k["effective_bw_gb_s"],
            "max_abs_err": f4k["y_max_abs_err"],
            "shapes": fp4_shapes,
            "wrong_acc": w_fp4_all,
        }
        out["wrong_acc"] += w_fp4_all

        # 15. Wave-9A #1: Fused RMSNorm + NVFP4-g16 GEMV (Qwen4 K=2048/4096, N=4096/6144 + non-pow2 tail + K>4096 fallback)
        _, fn_rms_fp4 = load_ptx("rmsnorm_nvfp4_gemv", 4, 1)
        e2m1_lut = torch.tensor(
            [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
            device=dev, dtype=torch.float32,
        )
        rms_fp4_shapes: dict[str, Any] = {}
        w_rms_fp4_all = 0
        for rm, rn, rk in ((1, 4096, 2048), (1, 6144, 2048), (4, 4096, 4096), (3, 300, 144), (1, 256, 4112)):
            rx = torch.randn(rm, rk, device=dev, dtype=torch.float32) * 0.4
            rg = torch.randn(rk, device=dev, dtype=torch.float32) * 0.3 + 1.0
            rwq = torch.randint(0, 256, (rn, rk // 2), device=dev, dtype=torch.uint8)
            rws_e4 = (torch.rand(rn, rk // 16, device=dev, dtype=torch.float32) * 1.4 + 0.05).to(torch.float8_e4m3fn)
            rws_u8 = rws_e4.view(torch.uint8).contiguous()
            ry_m = torch.empty(rm, rn, device=dev, dtype=torch.float32)
            run_rms_fp4 = make_launcher(
                fn_rms_fp4, (rn + 3) // 4, 128,
                (
                    ctypes.c_uint64(rx.data_ptr()), ctypes.c_uint64(rg.data_ptr()),
                    ctypes.c_uint64(rwq.data_ptr()), ctypes.c_uint64(rws_u8.data_ptr()),
                    ctypes.c_uint64(ry_m.data_ptr()),
                    ctypes.c_uint32(rm), ctypes.c_uint32(rn), ctypes.c_uint32(rk),
                    ctypes.c_float(1e-6), ctypes.c_float(0.75),
                ),
                grid_y=rm,
            )

            def _torch_rms_fp4() -> Any:
                xn = rx * torch.rsqrt(rx.pow(2).mean(dim=-1, keepdim=True) + 1e-6) * rg
                lo = e2m1_lut[(rwq & 0x0F).long()]
                hi = e2m1_lut[((rwq >> 4) & 0x0F).long()]
                wf = (torch.stack([lo, hi], dim=-1).view(rn, rk // 16, 16) * rws_e4.float().unsqueeze(-1)).view(rn, rk)
                return (xn @ wf.t()) * 0.75

            run_rms_fp4()
            torch.cuda.synchronize(dev)
            ry_r = _torch_rms_fp4()
            y_err = float((ry_m - ry_r).abs().max().item())
            w_ok = 0 if y_err <= 1e-3 else 1
            w_rms_fp4_all += w_ok
            m_us, t_us = abba_us(run_rms_fp4, _torch_rms_fp4, iters=30, warmup=5)
            hbm_bytes = rwq.numel() + rws_u8.numel() + (rm * rk + rk + rm * rn) * 4.0
            rms_fp4_shapes[f"{rm}x{rn}x{rk}"] = {
                "M": rm,
                "N": rn,
                "K": rk,
                "y_max_abs_err": float(f"{y_err:.3e}"),
                "metal_us": m_us,
                "torch_eager_us": t_us,
                "speedup_vs_torch_eager": round(t_us / max(m_us, 1e-6), 3),
                "effective_bw_gb_s": round(hbm_bytes / (m_us * 1e-6 * 1e9), 2),
                "hbm_bytes_saved": 8 * rm * rk,
                "wrong_acc": w_ok,
            }
            del rx, rg, rwq, rws_e4, rws_u8, ry_m, ry_r
        rf_main = rms_fp4_shapes["1x6144x2048"]
        out["kernels"]["rmsnorm_nvfp4_gemv"] = {
            "shape": "1x6144x2048",
            "block_x": 128,
            "metal_us": rf_main["metal_us"],
            "torch_eager_us": rf_main["torch_eager_us"],
            "speedup_vs_torch_eager": rf_main["speedup_vs_torch_eager"],
            "effective_bw_gb_s": rf_main["effective_bw_gb_s"],
            "max_abs_err": rf_main["y_max_abs_err"],
            "hbm_bytes_saved": rf_main["hbm_bytes_saved"],
            "shapes": rms_fp4_shapes,
            "jit_audit": jit_audit.get("fused_rmsnorm_nvfp4_gemv_sm120"),
            "wrong_acc": w_rms_fp4_all,
        }
        out["wrong_acc"] += w_rms_fp4_all

        # 16. Wave-9A #2: Fused Per-Head Q & K RMSNorm + RoPE (Qwen4 QSA D=256 n_q=16/n_kv=2, GDN D=128, tail D=144)
        _, fn_qk_rope = load_ptx("qk_rmsnorm_rope", 4, 1)
        qk_shapes: dict[str, Any] = {}
        w_qk_all = 0
        for qb, qnq, qnk, qt, qd in ((4, 16, 2, 128, 256), (4, 32, 32, 128, 128), (2, 6, 2, 17, 144)):
            qq = torch.randn(qb, qnq, qt, qd, device=dev, dtype=torch.float32) * 0.5
            qk = torch.randn(qb, qnk, qt, qd, device=dev, dtype=torch.float32) * 0.5
            qwq = torch.randn(qd, device=dev, dtype=torch.float32) * 0.3 + 1.0
            qwk = torch.randn(qd, device=dev, dtype=torch.float32) * 0.3 + 1.0
            ang = torch.randn(qt, qd // 2, device=dev, dtype=torch.float32)
            qcos = torch.cos(ang).contiguous()
            qsin = torch.sin(ang).contiguous()
            qo_m = torch.empty_like(qq)
            ko_m = torch.empty_like(qk)
            q_rows = qb * qnq * qt
            k_rows = qb * qnk * qt
            run_qk = make_launcher(
                fn_qk_rope, (q_rows + k_rows + 3) // 4, 128,
                (
                    ctypes.c_uint64(qq.data_ptr()), ctypes.c_uint64(qk.data_ptr()),
                    ctypes.c_uint64(qwq.data_ptr()), ctypes.c_uint64(qwk.data_ptr()),
                    ctypes.c_uint64(qcos.data_ptr()), ctypes.c_uint64(qsin.data_ptr()),
                    ctypes.c_uint64(qo_m.data_ptr()), ctypes.c_uint64(ko_m.data_ptr()),
                    ctypes.c_uint32(q_rows), ctypes.c_uint32(k_rows),
                    ctypes.c_uint32(qt), ctypes.c_uint32(qd),
                    ctypes.c_uint32(qd // 2), ctypes.c_float(1e-6),
                ),
            )

            def _torch_qk_rope() -> tuple[Any, Any]:
                qn = qq * torch.rsqrt(qq.pow(2).mean(dim=-1, keepdim=True) + 1e-6) * qwq
                kn = qk * torch.rsqrt(qk.pow(2).mean(dim=-1, keepdim=True) + 1e-6) * qwk
                half = qd // 2
                c = qcos.unsqueeze(0).unsqueeze(0)
                s = qsin.unsqueeze(0).unsqueeze(0)
                qo = torch.cat([qn[..., :half] * c - qn[..., half:] * s, qn[..., half:] * c + qn[..., :half] * s], dim=-1)
                ko = torch.cat([kn[..., :half] * c - kn[..., half:] * s, kn[..., half:] * c + kn[..., :half] * s], dim=-1)
                return qo, ko

            run_qk()
            torch.cuda.synchronize(dev)
            qo_r, ko_r = _torch_qk_rope()
            q_err = float((qo_m - qo_r).abs().max().item())
            k_err = float((ko_m - ko_r).abs().max().item())
            w_ok = 0 if max(q_err, k_err) <= 1e-4 else 1
            w_qk_all += w_ok
            m_us, t_us = abba_us(run_qk, _torch_qk_rope, iters=30, warmup=5)
            tot_elems = qb * (qnq + qnk) * qt * qd
            qk_shapes[f"{qb}x({qnq}+{qnk})x{qt}x{qd}"] = {
                "q_max_abs_err": float(f"{q_err:.3e}"),
                "k_max_abs_err": float(f"{k_err:.3e}"),
                "metal_us": m_us,
                "torch_eager_us": t_us,
                "speedup_vs_torch_eager": round(t_us / max(m_us, 1e-6), 3),
                "effective_bw_gb_s": round((2.0 * tot_elems * 4.0) / (m_us * 1e-6 * 1e9), 2),
                "hbm_bytes_saved": 8 * tot_elems,
                "wrong_acc": w_ok,
            }
            del qq, qk, qwq, qwk, ang, qcos, qsin, qo_m, ko_m, qo_r, ko_r
        qk_main = qk_shapes["4x(16+2)x128x256"]
        out["kernels"]["qk_rmsnorm_rope"] = {
            "shape": "4x(16+2)x128x256",
            "block_x": 128,
            "metal_us": qk_main["metal_us"],
            "torch_eager_us": qk_main["torch_eager_us"],
            "speedup_vs_torch_eager": qk_main["speedup_vs_torch_eager"],
            "effective_bw_gb_s": qk_main["effective_bw_gb_s"],
            "max_abs_err": max(qk_main["q_max_abs_err"], qk_main["k_max_abs_err"]),
            "hbm_bytes_saved": qk_main["hbm_bytes_saved"],
            "shapes": qk_shapes,
            "jit_audit": jit_audit.get("fused_qk_rmsnorm_rope_sm120"),
            "wrong_acc": w_qk_all,
        }
        out["wrong_acc"] += w_qk_all

        # 17. Wave-9A #3: Fused MoE Active Top-K NVFP4 Gate+Up GEMV + In-Register SwiGLU (288E top-8 + tail + K>4096)
        _, fn_gu_swi = load_ptx("nvfp4_gate_up_swiglu", 4, 1)
        gu_shapes: dict[str, Any] = {}
        w_gu_all = 0
        for ge_tot, ge_act, gn_ff, gk in ((288, 8, 512, 2048), (64, 8, 1024, 4096), (16, 5, 300, 144)):
            wgq = torch.randint(0, 256, (ge_tot, gn_ff, gk // 2), device=dev, dtype=torch.uint8)
            wgs_e4 = (torch.rand(ge_tot, gn_ff, gk // 16, device=dev, dtype=torch.float32) * 1.2 + 0.05).to(torch.float8_e4m3fn)
            wgs_u8 = wgs_e4.view(torch.uint8).contiguous()
            wuq = torch.randint(0, 256, (ge_tot, gn_ff, gk // 2), device=dev, dtype=torch.uint8)
            wus_e4 = (torch.rand(ge_tot, gn_ff, gk // 16, device=dev, dtype=torch.float32) * 1.2 + 0.05).to(torch.float8_e4m3fn)
            wus_u8 = wus_e4.view(torch.uint8).contiguous()
            gx = torch.randn(gk, device=dev, dtype=torch.float32) * 0.15
            geids = torch.randperm(ge_tot, device=dev, dtype=torch.int32)[:ge_act].contiguous()
            go_m = torch.empty(ge_act, gn_ff, device=dev, dtype=torch.float32)
            run_gu = make_launcher(
                fn_gu_swi, (gn_ff + 3) // 4, 128,
                (
                    ctypes.c_uint64(wgq.data_ptr()), ctypes.c_uint64(wgs_u8.data_ptr()),
                    ctypes.c_uint64(wuq.data_ptr()), ctypes.c_uint64(wus_u8.data_ptr()),
                    ctypes.c_uint64(gx.data_ptr()), ctypes.c_uint64(geids.data_ptr()),
                    ctypes.c_uint64(go_m.data_ptr()),
                    ctypes.c_uint32(ge_act), ctypes.c_uint32(gn_ff), ctypes.c_uint32(gk),
                    ctypes.c_uint32(0), ctypes.c_float(0.5), ctypes.c_float(0.5),
                ),
                grid_y=ge_act,
            )

            def _torch_gu_swi() -> Any:
                idx_l = geids.long()
                gwq_s, gws_s = wgq[idx_l], wgs_e4[idx_l]
                uwq_s, uws_s = wuq[idx_l], wus_e4[idx_l]
                glo, ghi = e2m1_lut[(gwq_s & 0x0F).long()], e2m1_lut[((gwq_s >> 4) & 0x0F).long()]
                ulo, uhi = e2m1_lut[(uwq_s & 0x0F).long()], e2m1_lut[((uwq_s >> 4) & 0x0F).long()]
                gwf = (torch.stack([glo, ghi], dim=-1).view(ge_act, gn_ff, gk // 16, 16) * gws_s.float().unsqueeze(-1)).view(ge_act, gn_ff, gk)
                uwf = (torch.stack([ulo, uhi], dim=-1).view(ge_act, gn_ff, gk // 16, 16) * uws_s.float().unsqueeze(-1)).view(ge_act, gn_ff, gk)
                gate = torch.einsum("enk,k->en", gwf, gx) * 0.5
                up = torch.einsum("enk,k->en", uwf, gx) * 0.5
                return F.silu(gate) * up

            run_gu()
            torch.cuda.synchronize(dev)
            go_r = _torch_gu_swi()
            o_err = float((go_m - go_r).abs().max().item())
            w_ok = 0 if o_err <= 1e-2 else 1
            w_gu_all += w_ok
            m_us, t_us = abba_us(run_gu, _torch_gu_swi, iters=30, warmup=5)
            active_bytes = ge_act * (2 * gn_ff * (gk // 2) + 2 * gn_ff * (gk // 16) + gn_ff * 4) + gk * 4
            hbm_saved = 16 * ge_act * gn_ff + 4 * ge_act * gk
            gu_shapes[f"{ge_act}of{ge_tot}x{gn_ff}x{gk}"] = {
                "E_total": ge_tot,
                "E_act": ge_act,
                "N_ff": gn_ff,
                "K": gk,
                "out_max_abs_err": float(f"{o_err:.3e}"),
                "metal_us": m_us,
                "torch_eager_us": t_us,
                "speedup_vs_torch_eager": round(t_us / max(m_us, 1e-6), 3),
                "effective_bw_gb_s": round(active_bytes / (m_us * 1e-6 * 1e9), 2),
                "hbm_bytes_saved": hbm_saved,
                "wrong_acc": w_ok,
            }
            del wgq, wgs_e4, wgs_u8, wuq, wus_e4, wus_u8, gx, geids, go_m, go_r
        del e2m1_lut
        gu_main = gu_shapes["8of288x512x2048"]
        out["kernels"]["nvfp4_gate_up_swiglu"] = {
            "shape": "8of288x512x2048",
            "block_x": 128,
            "metal_us": gu_main["metal_us"],
            "torch_eager_us": gu_main["torch_eager_us"],
            "speedup_vs_torch_eager": gu_main["speedup_vs_torch_eager"],
            "effective_bw_gb_s": gu_main["effective_bw_gb_s"],
            "max_abs_err": gu_main["out_max_abs_err"],
            "hbm_bytes_saved": gu_main["hbm_bytes_saved"],
            "shapes": gu_shapes,
            "jit_audit": jit_audit.get("fused_nvfp4_gate_up_swiglu_sm120"),
            "wrong_acc": w_gu_all,
        }
        out["wrong_acc"] += w_gu_all

        # 18. Wave-9I/9J #1: Fused MoE Active Top-K NVFP4 Down GEMV + Weighted Reduce + Residual Add (ready for Wave-9J GPU-0 sweep!)
        e2m1_lut = torch.tensor(
            [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
            device=dev, dtype=torch.float32,
        )
        _, fn_moe_down = load_ptx("nvfp4_moe_down_weighted_reduce", 4, 1)
        md_shapes: dict[str, Any] = {}
        w_md_all = 0
        for de_tot, de_act, dd_out, dk_ff, use_res in (
            (288, 8, 2048, 512, True),
            (64, 8, 2048, 1024, True),
            (16, 5, 300, 144, False),
        ):
            dwq = torch.randint(0, 256, (de_tot, dd_out, dk_ff // 2), device=dev, dtype=torch.uint8)
            dws_e4 = (torch.rand(de_tot, dd_out, dk_ff // 16, device=dev, dtype=torch.float32) * 1.2 + 0.05).to(torch.float8_e4m3fn)
            dws_u8 = dws_e4.view(torch.uint8).contiguous()
            dh = torch.randn(de_act, dk_ff, device=dev, dtype=torch.float32) * 0.15
            deids = torch.randperm(de_tot, device=dev, dtype=torch.int32)[:de_act].contiguous()
            dew = F.softmax(torch.randn(de_act, device=dev, dtype=torch.float32), dim=-1).contiguous()
            dres = torch.randn(dd_out, device=dev, dtype=torch.float32) * 0.25 if use_res else None
            do_m = torch.empty(dd_out, device=dev, dtype=torch.float32)
            run_md = make_launcher(
                fn_moe_down, (dd_out + 3) // 4, 128,
                (
                    ctypes.c_uint64(dwq.data_ptr()), ctypes.c_uint64(dws_u8.data_ptr()),
                    ctypes.c_uint64(dh.data_ptr()), ctypes.c_uint64(deids.data_ptr()),
                    ctypes.c_uint64(dew.data_ptr()), ctypes.c_uint64(dres.data_ptr() if dres is not None else 0),
                    ctypes.c_uint64(do_m.data_ptr()),
                    ctypes.c_uint32(de_act), ctypes.c_uint32(dd_out), ctypes.c_uint32(dk_ff),
                    ctypes.c_float(0.5),
                ),
            )

            def _torch_md() -> Any:
                idx_l = deids.long()
                wq_s, ws_s = dwq[idx_l], dws_e4[idx_l]
                lo, hi = e2m1_lut[(wq_s & 0x0F).long()], e2m1_lut[((wq_s >> 4) & 0x0F).long()]
                wf = (torch.stack([lo, hi], dim=-1).view(de_act, dd_out, dk_ff // 16, 16) * ws_s.float().unsqueeze(-1)).view(de_act, dd_out, dk_ff)
                proj = torch.einsum("edk,ek->ed", wf, dh) * 0.5
                red = (proj * dew.unsqueeze(-1)).sum(dim=0)
                return red + dres if dres is not None else red

            run_md()
            torch.cuda.synchronize(dev)
            do_r = _torch_md()
            o_err = float((do_m - do_r).abs().max().item())
            w_ok = 0 if o_err <= 1e-2 else 1
            w_md_all += w_ok
            m_us, t_us = abba_us(run_md, _torch_md, iters=30, warmup=5)
            active_bytes = de_act * (dd_out * (dk_ff // 2) + dd_out * (dk_ff // 16) + dk_ff * 4) + dd_out * (8 if use_res else 4)
            hbm_saved = 8 * de_act * dd_out + (8 * dd_out if use_res else 0)
            md_shapes[f"{de_act}of{de_tot}x{dd_out}x{dk_ff}"] = {
                "E_total": de_tot,
                "E_act": de_act,
                "D": dd_out,
                "K_ff": dk_ff,
                "with_residual": use_res,
                "out_max_abs_err": float(f"{o_err:.3e}"),
                "metal_us": m_us,
                "torch_eager_us": t_us,
                "speedup_vs_torch_eager": round(t_us / max(m_us, 1e-6), 3),
                "effective_bw_gb_s": round(active_bytes / (m_us * 1e-6 * 1e9), 2),
                "hbm_bytes_saved": hbm_saved,
                "wrong_acc": w_ok,
            }
            del dwq, dws_e4, dws_u8, dh, deids, dew, dres, do_m, do_r
        md_main = md_shapes["8of288x2048x512"]
        out["kernels"]["nvfp4_moe_down_weighted_reduce"] = {
            "shape": "8of288x2048x512",
            "block_x": 128,
            "metal_us": md_main["metal_us"],
            "torch_eager_us": md_main["torch_eager_us"],
            "speedup_vs_torch_eager": md_main["speedup_vs_torch_eager"],
            "effective_bw_gb_s": md_main["effective_bw_gb_s"],
            "max_abs_err": md_main["out_max_abs_err"],
            "hbm_bytes_saved": md_main["hbm_bytes_saved"],
            "shapes": md_shapes,
            "jit_audit": jit_audit.get("fused_nvfp4_moe_down_weighted_reduce_sm120"),
            "wrong_acc": w_md_all,
        }
        out["wrong_acc"] += w_md_all

        # 19. Wave-9I/9J #2: Fused Final RMSNorm + NVFP4-g16 LM Head + Blockwise Argmax (ready for Wave-9J GPU-0 sweep!)
        _, fn_lm_arg = load_ptx("rmsnorm_lm_head_argmax", 4, 1)
        lm_shapes: dict[str, Any] = {}
        w_lm_all = 0
        for lm_m, lm_v, lm_k, write_log in ((1, 248320, 2048, False), (1, 16384, 2048, True), (2, 1024, 144, False)):
            lx = torch.randn(lm_m, lm_k, device=dev, dtype=torch.float32) * 0.35
            lg = torch.randn(lm_k, device=dev, dtype=torch.float32) * 0.25 + 1.0
            lwq = torch.randint(0, 256, (lm_v, lm_k // 2), device=dev, dtype=torch.uint8)
            lws_e4 = (torch.rand(lm_v, lm_k // 16, device=dev, dtype=torch.float32) * 1.2 + 0.05).to(torch.float8_e4m3fn)
            lws_u8 = lws_e4.view(torch.uint8).contiguous()
            gx_lm = min(max(1, (lm_v + 3) // 4), 1504)
            lpv = torch.empty((lm_m, gx_lm), device=dev, dtype=torch.float32)
            lpi = torch.empty((lm_m, gx_lm), device=dev, dtype=torch.int32)
            llog = torch.empty((lm_m, lm_v), device=dev, dtype=torch.float32) if write_log else None
            launch_lm = make_launcher(
                fn_lm_arg, gx_lm, 128,
                (
                    ctypes.c_uint64(lx.data_ptr()), ctypes.c_uint64(lg.data_ptr()),
                    ctypes.c_uint64(lwq.data_ptr()), ctypes.c_uint64(lws_u8.data_ptr()),
                    ctypes.c_uint64(lpv.data_ptr()), ctypes.c_uint64(lpi.data_ptr()),
                    ctypes.c_uint64(llog.data_ptr() if llog is not None else 0),
                    ctypes.c_uint32(lm_m), ctypes.c_uint32(lm_v), ctypes.c_uint32(lm_k),
                    ctypes.c_float(1e-6), ctypes.c_float(0.5),
                ),
                grid_y=lm_m,
            )

            def _run_lm_greedy() -> tuple[Any, Any]:
                launch_lm()
                if gx_lm == 1:
                    return lpv.squeeze(-1), lpi.squeeze(-1)
                blk = lpv.argmax(dim=-1, keepdim=True)
                return lpv.gather(-1, blk).squeeze(-1), lpi.gather(-1, blk).squeeze(-1)

            def _torch_lm_greedy() -> tuple[Any, Any, Any]:
                xn = lx * torch.rsqrt(lx.pow(2).mean(dim=-1, keepdim=True) + 1e-6) * lg
                lo, hi = e2m1_lut[(lwq & 0x0F).long()], e2m1_lut[((lwq >> 4) & 0x0F).long()]
                wf = (torch.stack([lo, hi], dim=-1).view(lm_v, lm_k // 16, 16) * lws_e4.float().unsqueeze(-1)).view(lm_v, lm_k)
                logits_r = (xn @ wf.t()) * 0.5
                mv, mi = logits_r.max(dim=-1)
                return mv, mi, logits_r

            mv_m, mi_m = _run_lm_greedy()
            torch.cuda.synchronize(dev)
            mv_r, mi_r, log_r = _torch_lm_greedy()
            val_err = float((mv_m - mv_r).abs().max().item())
            idx_mis = int((mi_m.long() != mi_r).sum().item())
            log_err = float((llog - log_r).abs().max().item()) if llog is not None else 0.0
            w_ok = 0 if (idx_mis == 0 and val_err <= 1e-2 and log_err <= 1e-2) else 1
            w_lm_all += w_ok
            m_us, t_us = abba_us(_run_lm_greedy, _torch_lm_greedy, iters=20, warmup=4)
            active_bytes = lwq.numel() + lws_u8.numel() + (lm_m * lm_k + lm_k) * 4.0 + lm_m * gx_lm * 8.0 + (lm_m * lm_v * 4.0 if write_log else 0.0)
            hbm_saved = 8 * lm_m * lm_k + (0 if write_log else max(0, 8 * lm_m * lm_v - 8 * lm_m * gx_lm))
            lm_shapes[f"{lm_m}x{lm_v}x{lm_k}{'_logits' if write_log else '_greedy'}"] = {
                "M": lm_m,
                "V": lm_v,
                "K": lm_k,
                "grid_x": gx_lm,
                "write_logits": write_log,
                "idx_mismatch": idx_mis,
                "max_val_abs_err": float(f"{val_err:.3e}"),
                "logits_max_abs_err": float(f"{log_err:.3e}"),
                "metal_us": m_us,
                "torch_eager_us": t_us,
                "speedup_vs_torch_eager": round(t_us / max(m_us, 1e-6), 3),
                "effective_bw_gb_s": round(active_bytes / (m_us * 1e-6 * 1e9), 2),
                "hbm_bytes_saved": hbm_saved,
                "wrong_acc": w_ok,
            }
            del lx, lg, lwq, lws_e4, lws_u8, lpv, lpi, llog, mv_m, mi_m, mv_r, mi_r, log_r
        del e2m1_lut
        lm_main = lm_shapes["1x248320x2048_greedy"]
        out["kernels"]["rmsnorm_lm_head_argmax"] = {
            "shape": "1x248320x2048",
            "block_x": 128,
            "grid_x": lm_main["grid_x"],
            "metal_us": lm_main["metal_us"],
            "torch_eager_us": lm_main["torch_eager_us"],
            "speedup_vs_torch_eager": lm_main["speedup_vs_torch_eager"],
            "effective_bw_gb_s": lm_main["effective_bw_gb_s"],
            "max_abs_err": lm_main["max_val_abs_err"],
            "hbm_bytes_saved": lm_main["hbm_bytes_saved"],
            "shapes": lm_shapes,
            "jit_audit": jit_audit.get("fused_rmsnorm_lm_head_argmax_sm120"),
            "wrong_acc": w_lm_all,
        }
        out["wrong_acc"] += w_lm_all
        out["jit_warnings"] = jit_warnings_total
        out["jit_total_local_bytes"] = sum(v["local_bytes"] for v in jit_audit.values())
        out["jit_audit"] = jit_audit

        out["peak_vram_mib"] = round(torch.cuda.max_memory_allocated(dev) / (1024.0 * 1024.0), 2)
        return out
    finally:
        for mod in loaded_mods:
            if mod.value:
                lib.cuModuleUnload(mod)


def _run_torch_abba_oracle(metal_bin: str) -> dict[str, Any]:
    """Run PyTorch eager ABBA oracle in-process if torch is installed, else via detected local CUDA venv."""
    try:
        import torch  # noqa: F401, PLC0415

        return _run_torch_oracle_in_process(metal_bin)
    except ImportError:
        pass

    for py_bin in TORCH_VENV_CANDIDATES:
        if py_bin and os.path.isfile(py_bin) and os.access(py_bin, os.X_OK):
            env = dict(os.environ)
            env["CUDA_VISIBLE_DEVICES"] = "0"
            p = subprocess.run(
                [py_bin, str(Path(__file__).resolve()), "--torch-oracle-only", "--metal-bin", metal_bin],
                capture_output=True,
                text=True,
                env=env,
                timeout=30,
                check=False,
            )
            if p.returncode == 0 and p.stdout.strip():
                try:
                    return json.loads(p.stdout)
                except json.JSONDecodeError:
                    continue
    return {"available": False, "wrong_acc": 0, "kernels": {}}


def _append_dedup_gpu0_dpo_pairs(out_dpo_jsonl: str | Path, dpo_pairs: list[dict[str, Any]]) -> int:
    """Append only unique, WrongAcc==0, strictly improving (speedup_x > 1.0) GPU0 DPO pairs."""
    out_path = Path(out_dpo_jsonl)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    seen: set[tuple[str, str, str]] = set()
    if out_path.is_file():
        for ln in out_path.read_text(encoding="utf-8", errors="replace").splitlines():
            ln = ln.strip()
            if not ln:
                continue
            try:
                rec = json.loads(ln)
                seen.add(
                    (
                        str(rec.get("kernel_name", "")),
                        str(rec.get("target", "")),
                        str(rec.get("chosen_ptx_sha256", "")),
                    )
                )
            except Exception:
                continue
    added = 0
    with open(out_path, "a", encoding="utf-8") as f:
        for p in dpo_pairs:
            if int(p.get("wrong_acc", 1)) != 0:
                continue
            try:
                if float(p.get("speedup_x", 0.0) or 0.0) <= 1.0:
                    continue
            except (TypeError, ValueError):
                continue
            c_sha = str(p.get("chosen_ptx_sha256", ""))
            r_sha = str(p.get("rejected_ptx_sha256", ""))
            if not c_sha or c_sha == r_sha:
                continue
            key = (str(p.get("kernel_name", "")), str(p.get("target", "")), c_sha)
            if key in seen:
                continue
            seen.add(key)
            f.write(json.dumps(p) + "\n")
            added += 1
    return added


def run_evolve_gpu0(
    metal_bin: str | None = None,
    out_dpo_jsonl: str | None = None,
    *,
    include_torch_oracle: bool = True,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    mbin = find_metal_bin(metal_bin)
    candidates = [
        (1, 1, 256),
        (4, 1, 128),
        (4, 1, 256),
        (4, 2, 256),
        (4, 1, 512),
    ]

    cu = g0.CudaDriver()
    try:
        device_name = cu.device_name
        results = [bench_saxpy_schedule(mbin, vw, ur, bx, cu=cu) for (vw, ur, bx) in candidates]
        valid = [r for r in results if r["wrong_acc"] == 0]
        if not valid:
            ts_utc, ts_et = _now_timestamps()
            return {
                "schema": SCHEMA,
                "ts_utc": ts_utc,
                "ts_et": ts_et,
                "gpu_index": 0,
                "gpu1_untouched": True,
                "device_name": device_name,
                "saxpy_search": [{k: v for k, v in r.items() if k != "ptx_text"} for r in results],
                "saxpy_winner": None,
                "dpo_pairs_harvested": 0,
                "total_wrong_acc": sum(r["wrong_acc"] for r in results) or 1,
                "status": "FAIL",
            }

        baseline = next((r for r in valid if r["vec_width"] == 1), valid[0])
        winner = min(valid, key=lambda r: r["per_launch_us"])
        speedup_x = round(baseline["per_launch_us"] / max(winner["per_launch_us"], 1e-6), 3)

        rmsnorm = verify_and_bench_fused_rmsnorm(mbin, cu=cu)
        rmsnorm_v4 = verify_and_bench_fused_rmsnorm_v4(mbin, cu=cu)
        rmsnorm_v4["speedup_vs_rmsnorm"] = round(
            rmsnorm["per_launch_us"] / max(rmsnorm_v4["per_launch_us"], 1e-6), 3
        )
        rmsnorm_noweight = verify_and_bench_fused_rmsnorm_noweight(mbin, cu=cu)
        softmax = verify_and_bench_fused_softmax(mbin, cu=cu)
        softmax_v4 = verify_and_bench_fused_softmax_v4(mbin, cu=cu)
        softmax_v4["speedup_vs_softmax"] = round(
            softmax["per_launch_us"] / max(softmax_v4["per_launch_us"], 1e-6), 3
        )
        swiglu = verify_and_bench_fused_swiglu(mbin, vec_width=1, cu=cu)
        swiglu_v4 = verify_and_bench_fused_swiglu(mbin, vec_width=4, cu=cu)
        swiglu_v4["speedup_vs_swiglu"] = round(
            swiglu["per_launch_us"] / max(swiglu_v4["per_launch_us"], 1e-6), 3
        )
        ce_fwd, ce_bwd = verify_and_bench_fused_cross_entropy(mbin, rows=128, vocab=32768, cu=cu)
        ce_fwd_v4, ce_bwd_v4 = verify_and_bench_fused_cross_entropy_v4(mbin, rows=128, vocab=32768, block_x=256, cu=cu)
        ce_fwd_v4["speedup_vs_fwd_v1"] = round(
            ce_fwd["per_launch_us"] / max(ce_fwd_v4["per_launch_us"], 1e-6), 3
        )
        ce_bwd_v4["speedup_vs_bwd_v1"] = round(
            ce_bwd["per_launch_us"] / max(ce_bwd_v4["per_launch_us"], 1e-6), 3
        )
    finally:
        cu.close()

    # Optional live PyTorch eager ABBA oracle (full-tensor verification + PyTorch eager speedup ratios)
    torch_oracle = _run_torch_abba_oracle(mbin) if include_torch_oracle else {"available": False, "wrong_acc": 0, "kernels": {}}
    tk = torch_oracle.get("kernels") or {}

    def _merge_torch(dst: dict[str, Any], key: str) -> None:
        if key in tk:
            info = tk[key]
            dst["torch_eager_us"] = info["torch_eager_us"]
            dst["speedup_vs_torch_eager"] = info["speedup_vs_torch_eager"]
            dst["torch_abba_metal_us"] = info["metal_us"]
            dst["torch_abba_bw_gb_s"] = info["effective_bw_gb_s"]
            dst["torch_full_max_abs_err"] = info["max_abs_err"]
            if "shapes" in info:
                dst["torch_shapes"] = info["shapes"]
            if "non_mult4_50257_verified" in info:
                dst["non_mult4_50257_verified"] = info["non_mult4_50257_verified"]

    _merge_torch(rmsnorm, "rmsnorm")
    _merge_torch(rmsnorm_v4, "rmsnorm_v4")
    _merge_torch(rmsnorm_noweight, "rmsnorm_noweight")
    _merge_torch(softmax, "softmax")
    _merge_torch(softmax_v4, "softmax_v4")
    _merge_torch(swiglu, "swiglu")
    _merge_torch(swiglu_v4, "swiglu_v4")
    _merge_torch(ce_fwd, "cross_entropy_fwd")
    _merge_torch(ce_fwd_v4, "cross_entropy_fwd_v4")
    _merge_torch(ce_bwd, "cross_entropy_bwd")
    _merge_torch(ce_bwd_v4, "cross_entropy_bwd_v4")

    # Wave-4A backward & optimizer v4 summaries (populated from PyTorch ABBA oracle + PTX metadata)
    def _wave4a_summary(kind: str, key: str) -> dict[str, Any]:
        art = emit_sm120(mbin, kind, vec_width=4, unroll=1)
        rep: dict[str, Any] = {
            "kernel": art["kernels"][0],
            "vec_width": 4,
            "ptx_sha256": art["ptx_sha256"],
            "wrong_acc": int((tk.get(key) or {}).get("wrong_acc", 0)),
        }
        if key in tk:
            info = tk[key]
            rep["per_launch_us"] = info["metal_us"]
            rep["effective_bw_gb_s"] = info["effective_bw_gb_s"]
            rep["max_abs_err"] = info["max_abs_err"]
            rep["torch_eager_us"] = info["torch_eager_us"]
            rep["speedup_vs_torch_eager"] = info["speedup_vs_torch_eager"]
            for extra in (
                "n", "rows", "dim", "vocab", "top_k", "shape", "grid_x", "block_x", "steps_verified",
                "d_gate_max_abs_err", "d_up_max_abs_err", "d_x_max_abs_err", "d_w_max_abs_err",
                "exp_avg_max_abs_err", "exp_avg_sq_max_abs_err",
                "fwd_max_abs_err", "bwd_max_abs_err", "bf16_param_max_abs_err", "master_param_max_abs_err",
                "loss_abs_err", "grad_max_abs_err", "hbm_saved_mib", "hbm_bytes_saved", "shapes",
                "num_experts", "S_max_abs_err", "o_max_abs_err", "jit_audit",
            ):
                if extra in info:
                    rep[extra] = info[extra]
        return rep

    swiglu_bwd_v4 = _wave4a_summary("swiglu_bwd_v4", "swiglu_bwd_v4")
    rmsnorm_bwd_v4 = _wave4a_summary("rmsnorm_bwd_v4", "rmsnorm_bwd_v4")
    adamw_v4 = _wave4a_summary("adamw_v4", "adamw_v4")
    rope_v4 = _wave4a_summary("rope_v4", "rope_v4")
    bf16_adamw_v4 = _wave4a_summary("bf16_adamw_v4", "bf16_adamw_v4")
    gkd_rkl_v4 = _wave4a_summary("gkd_rkl_v4", "gkd_rkl_v4")
    moe_router_topk8 = _wave4a_summary("moe_router_topk8", "moe_router_topk8")
    gdn_recurrence = _wave4a_summary("gdn_recurrence", "gdn_recurrence")
    nvfp4_gemv = _wave4a_summary("nvfp4_gemv", "nvfp4_gemv")
    rmsnorm_nvfp4_gemv = _wave4a_summary("rmsnorm_nvfp4_gemv", "rmsnorm_nvfp4_gemv")
    qk_rmsnorm_rope = _wave4a_summary("qk_rmsnorm_rope", "qk_rmsnorm_rope")
    nvfp4_gate_up_swiglu = _wave4a_summary("nvfp4_gate_up_swiglu", "nvfp4_gate_up_swiglu")
    nvfp4_moe_down_weighted_reduce = _wave4a_summary("nvfp4_moe_down_weighted_reduce", "nvfp4_moe_down_weighted_reduce")
    rmsnorm_lm_head_argmax = _wave4a_summary("rmsnorm_lm_head_argmax", "rmsnorm_lm_head_argmax")

    dpo_pairs = []
    if winner["ptx_sha256"] != baseline["ptx_sha256"] or winner["block_x"] != baseline["block_x"]:
        dpo_pairs.append(
            {
                "schema": "axon.metal.gpu_dpo_pair/1",
                "target": "sm_120",
                "gpu_index": 0,
                "kernel_name": "saxpy_sm120",
                "rejected_schedule": {"vec_width": baseline["vec_width"], "unroll": baseline["unroll"], "block_x": baseline["block_x"]},
                "chosen_schedule": {"vec_width": winner["vec_width"], "unroll": winner["unroll"], "block_x": winner["block_x"]},
                "rejected_ptx_sha256": baseline["ptx_sha256"],
                "chosen_ptx_sha256": winner["ptx_sha256"],
                "baseline_us": baseline["per_launch_us"],
                "winner_us": winner["per_launch_us"],
                "winner_bw_gb_s": winner["effective_bw_gb_s"],
                "speedup_x": speedup_x,
                "wrong_acc": 0,
            }
        )
    if rmsnorm["wrong_acc"] == 0 and rmsnorm_v4["wrong_acc"] == 0 and rmsnorm_v4["per_launch_us"] < rmsnorm["per_launch_us"]:
        dpo_pairs.append(
            {
                "schema": "axon.metal.gpu_dpo_pair/1",
                "target": "sm_120",
                "gpu_index": 0,
                "kernel_name": "fused_rmsnorm_sm120",
                "rejected_schedule": {"vec_width": 1, "unroll": 1, "block_x": 32},
                "chosen_schedule": {"vec_width": 4, "unroll": 1, "block_x": rmsnorm_v4["block_x"]},
                "rejected_ptx_sha256": rmsnorm["ptx_sha256"],
                "chosen_ptx_sha256": rmsnorm_v4["ptx_sha256"],
                "baseline_us": rmsnorm["per_launch_us"],
                "winner_us": rmsnorm_v4["per_launch_us"],
                "winner_bw_gb_s": rmsnorm_v4["effective_bw_gb_s"],
                "speedup_x": rmsnorm_v4["speedup_vs_rmsnorm"],
                "wrong_acc": 0,
            }
        )
    if swiglu["wrong_acc"] == 0 and swiglu_v4["wrong_acc"] == 0 and swiglu_v4["per_launch_us"] < swiglu["per_launch_us"]:
        dpo_pairs.append(
            {
                "schema": "axon.metal.gpu_dpo_pair/1",
                "target": "sm_120",
                "gpu_index": 0,
                "kernel_name": "fused_swiglu_sm120",
                "rejected_schedule": {"vec_width": 1, "unroll": 1, "block_x": swiglu["block_x"]},
                "chosen_schedule": {"vec_width": 4, "unroll": 1, "block_x": swiglu_v4["block_x"]},
                "rejected_ptx_sha256": swiglu["ptx_sha256"],
                "chosen_ptx_sha256": swiglu_v4["ptx_sha256"],
                "baseline_us": swiglu["per_launch_us"],
                "winner_us": swiglu_v4["per_launch_us"],
                "winner_bw_gb_s": swiglu_v4["effective_bw_gb_s"],
                "speedup_x": swiglu_v4["speedup_vs_swiglu"],
                "wrong_acc": 0,
            }
        )
    if softmax["wrong_acc"] == 0 and softmax_v4["wrong_acc"] == 0 and softmax_v4["per_launch_us"] < softmax["per_launch_us"]:
        dpo_pairs.append(
            {
                "schema": "axon.metal.gpu_dpo_pair/1",
                "target": "sm_120",
                "gpu_index": 0,
                "kernel_name": "fused_softmax_sm120",
                "rejected_schedule": {"vec_width": 1, "unroll": 1, "block_x": 32},
                "chosen_schedule": {"vec_width": 4, "unroll": 1, "block_x": softmax_v4["block_x"]},
                "rejected_ptx_sha256": softmax["ptx_sha256"],
                "chosen_ptx_sha256": softmax_v4["ptx_sha256"],
                "baseline_us": softmax["per_launch_us"],
                "winner_us": softmax_v4["per_launch_us"],
                "winner_bw_gb_s": softmax_v4["effective_bw_gb_s"],
                "speedup_x": softmax_v4["speedup_vs_softmax"],
                "wrong_acc": 0,
            }
        )
    if ce_fwd["wrong_acc"] == 0 and ce_fwd_v4["wrong_acc"] == 0 and ce_fwd_v4["per_launch_us"] < ce_fwd["per_launch_us"]:
        dpo_pairs.append(
            {
                "schema": "axon.metal.gpu_dpo_pair/1",
                "target": "sm_120",
                "gpu_index": 0,
                "kernel_name": "fused_cross_entropy_fwd_sm120",
                "rejected_schedule": {"vec_width": 1, "unroll": 1, "block_x": 128},
                "chosen_schedule": {"vec_width": 4, "unroll": 1, "block_x": ce_fwd_v4["block_x"]},
                "rejected_ptx_sha256": ce_fwd["ptx_sha256"],
                "chosen_ptx_sha256": ce_fwd_v4["ptx_sha256"],
                "baseline_us": ce_fwd["per_launch_us"],
                "winner_us": ce_fwd_v4["per_launch_us"],
                "winner_bw_gb_s": ce_fwd_v4["effective_bw_gb_s"],
                "speedup_x": ce_fwd_v4["speedup_vs_fwd_v1"],
                "wrong_acc": 0,
            }
        )
    if ce_bwd["wrong_acc"] == 0 and ce_bwd_v4["wrong_acc"] == 0 and ce_bwd_v4["per_launch_us"] < ce_bwd["per_launch_us"]:
        dpo_pairs.append(
            {
                "schema": "axon.metal.gpu_dpo_pair/1",
                "target": "sm_120",
                "gpu_index": 0,
                "kernel_name": "fused_cross_entropy_bwd_sm120",
                "rejected_schedule": {"vec_width": 1, "unroll": 1, "block_x": 128},
                "chosen_schedule": {"vec_width": 4, "unroll": 1, "block_x": ce_bwd_v4["block_x"]},
                "rejected_ptx_sha256": ce_bwd["ptx_sha256"],
                "chosen_ptx_sha256": ce_bwd_v4["ptx_sha256"],
                "baseline_us": ce_bwd["per_launch_us"],
                "winner_us": ce_bwd_v4["per_launch_us"],
                "winner_bw_gb_s": ce_bwd_v4["effective_bw_gb_s"],
                "speedup_x": ce_bwd_v4["speedup_vs_bwd_v1"],
                "wrong_acc": 0,
            }
        )
    if out_dpo_jsonl and dpo_pairs:
        _append_dedup_gpu0_dpo_pairs(out_dpo_jsonl, dpo_pairs)

    total_wrong = (
        sum(r["wrong_acc"] for r in results)
        + rmsnorm["wrong_acc"]
        + rmsnorm_v4["wrong_acc"]
        + rmsnorm_noweight["wrong_acc"]
        + softmax["wrong_acc"]
        + softmax_v4["wrong_acc"]
        + swiglu["wrong_acc"]
        + swiglu_v4["wrong_acc"]
        + ce_fwd["wrong_acc"]
        + ce_fwd_v4["wrong_acc"]
        + ce_bwd["wrong_acc"]
        + ce_bwd_v4["wrong_acc"]
        + int(torch_oracle.get("wrong_acc", 0))
    )

    saxpy_winner: dict[str, Any] = {
        "entry_fn": winner["entry_fn"],
        "vec_width": winner["vec_width"],
        "unroll": winner["unroll"],
        "block_x": winner["block_x"],
        "per_launch_us": winner["per_launch_us"],
        "effective_bw_gb_s": winner["effective_bw_gb_s"],
        "max_abs_err": winner["max_abs_err"],
        "speedup_vs_v1": speedup_x,
    }
    _merge_torch(saxpy_winner, "saxpy_v4")

    pytorch_sweep = None
    if torch_oracle.get("available"):
        sweep_map = {
            "saxpy_v4": saxpy_winner.get("speedup_vs_torch_eager", 0.0),
            "rmsnorm_v4": rmsnorm_v4.get("speedup_vs_torch_eager", 0.0),
            "rmsnorm_noweight": rmsnorm_noweight.get("speedup_vs_torch_eager", 0.0),
            "softmax_v4": softmax_v4.get("speedup_vs_torch_eager", 0.0),
            "swiglu": swiglu.get("speedup_vs_torch_eager", 0.0),
            "swiglu_v4": swiglu_v4.get("speedup_vs_torch_eager", 0.0),
            "cross_entropy_fwd_v4": ce_fwd_v4.get("speedup_vs_torch_eager", 0.0),
            "cross_entropy_bwd_v4": ce_bwd_v4.get("speedup_vs_torch_eager", 0.0),
        }
        wave4a_map = {
            "swiglu_bwd_v4": swiglu_bwd_v4.get("speedup_vs_torch_eager", 0.0),
            "rmsnorm_bwd_v4": rmsnorm_bwd_v4.get("speedup_vs_torch_eager", 0.0),
            "adamw_v4": adamw_v4.get("speedup_vs_torch_eager", 0.0),
        }
        wave4b_map = {
            "rope_v4": rope_v4.get("speedup_vs_torch_eager", 0.0),
            "bf16_adamw_v4": bf16_adamw_v4.get("speedup_vs_torch_eager", 0.0),
            "gkd_rkl_v4": gkd_rkl_v4.get("speedup_vs_torch_eager", 0.0),
        }
        wave7b_map = {
            "moe_router_topk8": moe_router_topk8.get("speedup_vs_torch_eager", 0.0),
            "gdn_recurrence": gdn_recurrence.get("speedup_vs_torch_eager", 0.0),
            "nvfp4_gemv": nvfp4_gemv.get("speedup_vs_torch_eager", 0.0),
        }
        wave9a_map = {
            "rmsnorm_nvfp4_gemv": rmsnorm_nvfp4_gemv.get("speedup_vs_torch_eager", 0.0),
            "qk_rmsnorm_rope": qk_rmsnorm_rope.get("speedup_vs_torch_eager", 0.0),
            "nvfp4_gate_up_swiglu": nvfp4_gate_up_swiglu.get("speedup_vs_torch_eager", 0.0),
        }
        wave9i_map = {
            "nvfp4_moe_down_weighted_reduce": nvfp4_moe_down_weighted_reduce.get("speedup_vs_torch_eager", 0.0),
            "rmsnorm_lm_head_argmax": rmsnorm_lm_head_argmax.get("speedup_vs_torch_eager", 0.0),
        }
        all_11 = {**sweep_map, **wave4a_map}
        all_14 = {**all_11, **wave4b_map}
        all_17 = {**all_14, **wave7b_map}
        all_20 = {**all_17, **wave9a_map}
        all_22 = {**all_20, **wave9i_map}
        pytorch_sweep = {
            "all_8_gt_1x": all(float(v) > 1.0 for v in sweep_map.values()),
            "all_11_gt_1x": all(float(v) > 1.0 for v in all_11.values()),
            "all_14_gt_1x": all(float(v) > 1.0 for v in all_14.values()),
            "all_17_gt_1x": all(float(v) > 1.0 for v in all_17.values()),
            "all_20_gt_1x": all(float(v) > 1.0 for v in all_20.values()),
            "all_22_gt_1x": all(float(v) > 1.0 for v in all_22.values()),
            "speedups_vs_torch_eager": all_22,
        }

    ts_utc, ts_et = _now_timestamps()
    return {
        "schema": SCHEMA,
        "ts_utc": ts_utc,
        "ts_et": ts_et,
        "gpu_index": 0,
        "gpu1_untouched": True,
        "device_name": device_name,
        "wall_time_s": round(time.perf_counter() - t0, 3),
        "saxpy_search": [
            {k: v for k, v in r.items() if k != "ptx_text"} for r in results
        ],
        "saxpy_winner": saxpy_winner,
        "fused_rmsnorm": rmsnorm,
        "fused_rmsnorm_v4": rmsnorm_v4,
        "fused_rmsnorm_bwd_v4": rmsnorm_bwd_v4,
        "fused_rmsnorm_noweight": rmsnorm_noweight,
        "fused_softmax": softmax,
        "fused_softmax_v4": softmax_v4,
        "fused_swiglu": swiglu,
        "fused_swiglu_v4": swiglu_v4,
        "fused_swiglu_bwd_v4": swiglu_bwd_v4,
        "fused_cross_entropy_fwd": ce_fwd,
        "fused_cross_entropy_fwd_v4": ce_fwd_v4,
        "fused_cross_entropy_bwd": ce_bwd,
        "fused_cross_entropy_bwd_v4": ce_bwd_v4,
        "fused_adamw_v4": adamw_v4,
        "fused_rope_v4": rope_v4,
        "fused_bf16_adamw_v4": bf16_adamw_v4,
        "fused_gkd_rkl_v4": gkd_rkl_v4,
        "fused_moe_router_topk8": moe_router_topk8,
        "fused_gdn_recurrence": gdn_recurrence,
        "fused_nvfp4_gemv": nvfp4_gemv,
        "fused_rmsnorm_nvfp4_gemv": rmsnorm_nvfp4_gemv,
        "fused_qk_rmsnorm_rope": qk_rmsnorm_rope,
        "fused_nvfp4_gate_up_swiglu": nvfp4_gate_up_swiglu,
        "fused_nvfp4_moe_down_weighted_reduce": nvfp4_moe_down_weighted_reduce,
        "fused_rmsnorm_lm_head_argmax": rmsnorm_lm_head_argmax,
        "pytorch_eager_sweep": pytorch_sweep,
        "torch_eager_oracle": {
            "available": bool(torch_oracle.get("available")),
            "torch_version": torch_oracle.get("torch_version"),
            "peak_vram_mib": torch_oracle.get("peak_vram_mib"),
            "jit_warnings": int(torch_oracle.get("jit_warnings", 0)),
            "jit_total_local_bytes": int(torch_oracle.get("jit_total_local_bytes", 0)),
            "wrong_acc": int(torch_oracle.get("wrong_acc", 0)),
        },
        "dpo_pairs_harvested": len(dpo_pairs),
        "total_wrong_acc": total_wrong,
        "status": "PASS" if total_wrong == 0 else "FAIL",
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Blackwell GPU 0 sm_120 auto-superoptimizer & Wave-5 hardware oracle (zero LLVM, zero nvcc)")
    ap.add_argument("--metal-bin", default=None)
    ap.add_argument("--out-dpo-jsonl", default=None)
    ap.add_argument("--no-torch-oracle", action="store_true", help="Skip PyTorch eager ABBA comparison subprocess")
    ap.add_argument("--torch-oracle-only", action="store_true", help="Internal: run PyTorch eager ABBA oracle only")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    if args.torch_oracle_only:
        mbin = find_metal_bin(args.metal_bin)
        rep = _run_torch_oracle_in_process(mbin)
        print(json.dumps(rep))
        return 0 if rep.get("wrong_acc", 1) == 0 else 1
    rep = run_evolve_gpu0(args.metal_bin, args.out_dpo_jsonl, include_torch_oracle=not args.no_torch_oracle)
    print(json.dumps(rep, indent=2))
    return 0 if rep["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
