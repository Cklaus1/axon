#!/usr/bin/env python3
"""
Wave-3 #3: Blackwell GPU 0 Auto-Superoptimizer (`evolve_gpu0.py`).

Evolves real Blackwell `sm_120` GPU kernels directly on RTX PRO 6000 GPU 0 via zero-LLVM
`axon-metal emit-sm120-kernel` + `libcuda.so.1` (`cuEventElapsedTime` ABBA timing):
  1. Searches `(vec_width ∈ {1, 4}, unroll ∈ {1, 2}, block_x ∈ {128, 256, 512})` for `saxpy`
     and verifies `WrongAcc == 0` on GPU 0 (128-bit `v4` loads vs scalar `v1`).
  2. Benchmarks & verifies `WrongAcc == 0` on true single-launch warp-shuffle Blackwell kernels:
     - `fused_rmsnorm_sm120` (`shfl.sync.bfly.b32` + `rsqrt.approx.f32` + fused weight scale)
     - `fused_softmax_sm120` (`shfl.sync.bfly.b32` max/sum reduce + `ex2.approx.f32` + normalize)
  3. Exports `WrongAcc == 0` verified `axon.metal.gpu_dpo_pair/1` JSONL when a faster GPU schedule wins!

HARD SAFETY INVARIANT: Strictly GPU 0 ONLY (`CUDA_VISIBLE_DEVICES=0`). GPU 1 (`cere-t4.service`) is NEVER touched.
"""

from __future__ import annotations

import argparse
import ctypes
import datetime
import json
import math
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

os.environ["CUDA_VISIBLE_DEVICES"] = "0"

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gpu0_sm120_bench as g0  # noqa: E402
from metalgym import find_metal_bin  # noqa: E402

SCHEMA = "axon.metal.evolve_gpu0/1"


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


def bench_saxpy_schedule(
    metal_bin: str,
    vec_width: int,
    unroll: int,
    block_x: int,
    n: int = 1_048_576,
    iters: int = 40,
) -> dict[str, Any]:
    art = emit_sm120(metal_bin, "saxpy", vec_width=vec_width, unroll=unroll)
    entry_fn = art["kernels"][0]
    cu = g0.CudaDriver()
    mod = ctypes.c_void_p()
    d_x = ctypes.c_uint64(0)
    d_y = ctypes.c_uint64(0)
    ev_s = ctypes.c_void_p()
    ev_e = ctypes.c_void_p()
    try:
        mod, fn = cu.load_ptx_fn(art["ptx_text"], entry_fn)
        nbytes = n * ctypes.sizeof(ctypes.c_float)
        alpha = 2.5
        h_x = (ctypes.c_float * n)(*[float((i % 97) * 0.01 - 0.5) for i in range(n)])
        h_y0 = (ctypes.c_float * n)(*[float((i % 53) * 0.02 - 0.3) for i in range(n)])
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
        for idx in (0, 1, 2, 3, 4, 31, 32, 255, 256, n // 2, n - 4, n - 1):
            want = alpha * h_x[idx] + h_y0[idx]
            if abs(h_out[idx] - want) > 1e-4:
                wrong += 1

        ev_s = cu.event_create()
        ev_e = cu.event_create()
        # Warmup
        cu.launch_1d(fn, grid_x, block_x, params)
        cu._check(cu.lib.cuCtxSynchronize(), "cuCtxSynchronize(warmup)")
        cu._check(cu.lib.cuEventRecord(ev_s, ctypes.c_void_p(0)), "cuEventRecord(start)")
        for _ in range(iters):
            cu.launch_1d(fn, grid_x, block_x, params)
        cu._check(cu.lib.cuEventRecord(ev_e, ctypes.c_void_p(0)), "cuEventRecord(stop)")
        cu._check(cu.lib.cuEventSynchronize(ev_e), "cuEventSynchronize")
        per_launch_us = (cu.event_elapsed_ms(ev_s, ev_e) * 1000.0) / max(1, iters)
        eff_bw_gbs = (3.0 * n * 4.0) / ((per_launch_us * 1e-6) * 1e9) if per_launch_us > 0 else 0.0
        return {
            "kind": "saxpy",
            "entry_fn": entry_fn,
            "vec_width": vec_width,
            "unroll": unroll,
            "block_x": block_x,
            "n": n,
            "wrong_acc": wrong,
            "per_launch_us": round(per_launch_us, 3),
            "effective_bw_gb_s": round(eff_bw_gbs, 2),
            "ptx_sha256": art["ptx_sha256"],
            "ptx_text": art["ptx_text"],
        }
    finally:
        if ev_s.value:
            cu.lib.cuEventDestroy_v2(ev_s)
        if ev_e.value:
            cu.lib.cuEventDestroy_v2(ev_e)
        cu.mem_free(d_x)
        cu.mem_free(d_y)
        if mod.value:
            cu.lib.cuModuleUnload(mod)
        cu.close()


def verify_and_bench_fused_rmsnorm(metal_bin: str, rows: int = 512, dim: int = 1024, iters: int = 40) -> dict[str, Any]:
    art = emit_sm120(metal_bin, "rmsnorm")
    entry_fn = art["kernels"][0]
    cu = g0.CudaDriver()
    mod = ctypes.c_void_p()
    d_x = d_w = d_y = ctypes.c_uint64(0)
    ev_s = ev_e = ctypes.c_void_p()
    try:
        mod, fn = cu.load_ptx_fn(art["ptx_text"], entry_fn)
        total = rows * dim
        eps = 1e-5
        h_x = (ctypes.c_float * total)(*[float(((i % 61) - 30) * 0.05) for i in range(total)])
        h_w = (ctypes.c_float * dim)(*[float(0.8 + (i % 17) * 0.02) for i in range(dim)])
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
        for r in (0, 1, rows // 2, rows - 1):
            base = r * dim
            msq = sum(h_x[base + j] * h_x[base + j] for j in range(dim)) / dim
            inv_rms = 1.0 / math.sqrt(msq + eps)
            for j in (0, 15, 31, dim // 2, dim - 1):
                want = h_x[base + j] * inv_rms * h_w[j]
                if abs(h_y[base + j] - want) > 1e-3:
                    wrong += 1

        ev_s, ev_e = cu.event_create(), cu.event_create()
        cu.launch_1d(fn, rows, 32, params)
        cu._check(cu.lib.cuCtxSynchronize(), "cuCtxSynchronize(rmsnorm warmup)")
        cu._check(cu.lib.cuEventRecord(ev_s, ctypes.c_void_p(0)), "cuEventRecord(start)")
        for _ in range(iters):
            cu.launch_1d(fn, rows, 32, params)
        cu._check(cu.lib.cuEventRecord(ev_e, ctypes.c_void_p(0)), "cuEventRecord(stop)")
        cu._check(cu.lib.cuEventSynchronize(ev_e), "cuEventSynchronize")
        per_launch_us = (cu.event_elapsed_ms(ev_s, ev_e) * 1000.0) / max(1, iters)
        return {
            "kernel": entry_fn,
            "rows": rows,
            "dim": dim,
            "wrong_acc": wrong,
            "per_launch_us": round(per_launch_us, 3),
            "ptx_sha256": art["ptx_sha256"],
        }
    finally:
        if ev_s.value:
            cu.lib.cuEventDestroy_v2(ev_s)
        if ev_e.value:
            cu.lib.cuEventDestroy_v2(ev_e)
        cu.mem_free(d_x)
        cu.mem_free(d_w)
        cu.mem_free(d_y)
        if mod.value:
            cu.lib.cuModuleUnload(mod)
        cu.close()


def verify_and_bench_fused_softmax(metal_bin: str, rows: int = 512, dim: int = 512, iters: int = 40) -> dict[str, Any]:
    art = emit_sm120(metal_bin, "softmax")
    entry_fn = art["kernels"][0]
    cu = g0.CudaDriver()
    mod = ctypes.c_void_p()
    d_x = d_y = ctypes.c_uint64(0)
    ev_s = ev_e = ctypes.c_void_p()
    try:
        mod, fn = cu.load_ptx_fn(art["ptx_text"], entry_fn)
        total = rows * dim
        h_x = (ctypes.c_float * total)(*[float(((i % 43) - 21) * 0.1) for i in range(total)])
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
        for r in (0, 1, rows // 2, rows - 1):
            base = r * dim
            mx = max(h_x[base + j] for j in range(dim))
            exps = [math.exp(h_x[base + j] - mx) for j in range(dim)]
            s = sum(exps)
            for j in (0, 15, 31, dim // 2, dim - 1):
                want = exps[j] / s
                if abs(h_y[base + j] - want) > 1e-4:
                    wrong += 1

        ev_s, ev_e = cu.event_create(), cu.event_create()
        cu.launch_1d(fn, rows, 32, params)
        cu._check(cu.lib.cuCtxSynchronize(), "cuCtxSynchronize(softmax warmup)")
        cu._check(cu.lib.cuEventRecord(ev_s, ctypes.c_void_p(0)), "cuEventRecord(start)")
        for _ in range(iters):
            cu.launch_1d(fn, rows, 32, params)
        cu._check(cu.lib.cuEventRecord(ev_e, ctypes.c_void_p(0)), "cuEventRecord(stop)")
        cu._check(cu.lib.cuEventSynchronize(ev_e), "cuEventSynchronize")
        per_launch_us = (cu.event_elapsed_ms(ev_s, ev_e) * 1000.0) / max(1, iters)
        return {
            "kernel": entry_fn,
            "rows": rows,
            "dim": dim,
            "wrong_acc": wrong,
            "per_launch_us": round(per_launch_us, 3),
            "ptx_sha256": art["ptx_sha256"],
        }
    finally:
        if ev_s.value:
            cu.lib.cuEventDestroy_v2(ev_s)
        if ev_e.value:
            cu.lib.cuEventDestroy_v2(ev_e)
        cu.mem_free(d_x)
        cu.mem_free(d_y)
        if mod.value:
            cu.lib.cuModuleUnload(mod)
        cu.close()


def run_evolve_gpu0(metal_bin: str | None = None, out_dpo_jsonl: str | None = None) -> dict[str, Any]:
    mbin = find_metal_bin(metal_bin)
    candidates = [
        (1, 1, 256),
        (4, 1, 128),
        (4, 1, 256),
        (4, 2, 256),
        (4, 1, 512),
    ]
    results = [bench_saxpy_schedule(mbin, vw, ur, bx) for (vw, ur, bx) in candidates]
    valid = [r for r in results if r["wrong_acc"] == 0]
    if not valid:
        return {
            "schema": SCHEMA,
            "ts_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            "gpu_index": 0,
            "gpu1_untouched": True,
            "saxpy_search": [{k: v for k, v in r.items() if k != "ptx_text"} for r in results],
            "saxpy_winner": None,
            "dpo_pairs_harvested": 0,
            "total_wrong_acc": sum(r["wrong_acc"] for r in results) or 1,
            "status": "FAIL",
        }
    baseline = next((r for r in valid if r["vec_width"] == 1), valid[0])
    winner = min(valid, key=lambda r: r["per_launch_us"])
    speedup_x = round(baseline["per_launch_us"] / max(winner["per_launch_us"], 1e-6), 3)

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
    if out_dpo_jsonl and dpo_pairs:
        Path(out_dpo_jsonl).parent.mkdir(parents=True, exist_ok=True)
        with open(out_dpo_jsonl, "a", encoding="utf-8") as f:
            for p in dpo_pairs:
                f.write(json.dumps(p) + "\n")

    rmsnorm = verify_and_bench_fused_rmsnorm(mbin)
    softmax = verify_and_bench_fused_softmax(mbin)
    total_wrong = sum(r["wrong_acc"] for r in results) + rmsnorm["wrong_acc"] + softmax["wrong_acc"]

    return {
        "schema": SCHEMA,
        "ts_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "gpu_index": 0,
        "gpu1_untouched": True,
        "saxpy_search": [
            {k: v for k, v in r.items() if k != "ptx_text"} for r in results
        ],
        "saxpy_winner": {
            "entry_fn": winner["entry_fn"],
            "vec_width": winner["vec_width"],
            "unroll": winner["unroll"],
            "block_x": winner["block_x"],
            "per_launch_us": winner["per_launch_us"],
            "effective_bw_gb_s": winner["effective_bw_gb_s"],
            "speedup_vs_v1": speedup_x,
        },
        "fused_rmsnorm": rmsnorm,
        "fused_softmax": softmax,
        "dpo_pairs_harvested": len(dpo_pairs),
        "total_wrong_acc": total_wrong,
        "status": "PASS" if total_wrong == 0 else "FAIL",
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Blackwell GPU 0 sm_120 auto-superoptimizer (zero LLVM, zero nvcc)")
    ap.add_argument("--metal-bin", default=None)
    ap.add_argument("--out-dpo-jsonl", default=None)
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    rep = run_evolve_gpu0(args.metal_bin, args.out_dpo_jsonl)
    print(json.dumps(rep, indent=2))
    return 0 if rep["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
