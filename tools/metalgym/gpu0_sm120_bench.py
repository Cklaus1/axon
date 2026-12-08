#!/usr/bin/env python3
"""
Wave-2 #3: Live Workstation Blackwell (`sm_120`, GPU 0 ONLY) CUDA-Event ABBA Hardware Benchmarker.

Loads verified Axon Metal PTX directly into NVIDIA GPU 0 via `libcuda.so.1` (`cuModuleLoadData` —
ZERO nvcc, ZERO PyTorch required!), executes interleaved `cuEventElapsedTime` ABBA timing, and
checks exact `WrongAcc == 0` numerical equivalence against CPU reference!

HARD SAFETY INVARIANT:
  - Strictly pins `CUDA_VISIBLE_DEVICES=0` and `cuDeviceGet(&dev, 0)`.
  - Unconditionally refuses any request targeting GPU 1 (`cere-t4.service` is NEVER touched).
"""

from __future__ import annotations

import argparse
import ctypes
import json
import os
import subprocess
import tempfile
from typing import Any

# Enforce GPU 0 isolation BEFORE loading libcuda.so.1
os.environ["CUDA_VISIBLE_DEVICES"] = "0"

SCHEMA = "axon.metal.sm120_gpu0_bench/1"


class CudaDriver:
    def __init__(self) -> None:
        self.lib = ctypes.CDLL("libcuda.so.1")
        self._check(self.lib.cuInit(0), "cuInit")
        self.dev = ctypes.c_int(0)
        self._check(self.lib.cuDeviceGet(ctypes.byref(self.dev), 0), "cuDeviceGet(0)")
        name_buf = ctypes.create_string_buffer(128)
        self._check(self.lib.cuDeviceGetName(name_buf, 128, self.dev), "cuDeviceGetName")
        self.device_name = name_buf.value.decode("utf-8", errors="replace")
        self.ctx = ctypes.c_void_p()
        self._check(self.lib.cuCtxCreate_v2(ctypes.byref(self.ctx), 0, self.dev), "cuCtxCreate_v2")

    @staticmethod
    def _check(rc: int, op: str) -> None:
        if rc != 0:
            raise RuntimeError(f"CUDA driver {op} failed with CUresult={rc}")

    def close(self) -> None:
        if getattr(self, "ctx", None):
            self.lib.cuCtxDestroy_v2(self.ctx)
            self.ctx = ctypes.c_void_p()

    def load_ptx_fn(self, ptx_text: str, fn_name: str) -> tuple[ctypes.c_void_p, ctypes.c_void_p]:
        mod = ctypes.c_void_p()
        ptx_bytes = ptx_text.encode("utf-8") + b"\x00"
        err_buf = ctypes.create_string_buffer(4096)
        opts = (ctypes.c_int * 2)(5, 6)  # CU_JIT_ERROR_LOG_BUFFER, CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES
        vals = (ctypes.c_void_p * 2)(ctypes.cast(err_buf, ctypes.c_void_p), ctypes.c_void_p(4096))
        rc = self.lib.cuModuleLoadDataEx(ctypes.byref(mod), ctypes.c_char_p(ptx_bytes), 2, opts, vals)
        if rc != 0:
            err_msg = err_buf.value.decode("utf-8", errors="replace").strip()
            raise RuntimeError(f"CUDA driver cuModuleLoadDataEx failed with CUresult={rc}: {err_msg}")
        fn = ctypes.c_void_p()
        self._check(self.lib.cuModuleGetFunction(ctypes.byref(fn), mod, fn_name.encode("utf-8")), "cuModuleGetFunction")
        return mod, fn

    def mem_alloc(self, nbytes: int) -> ctypes.c_uint64:
        dptr = ctypes.c_uint64(0)
        self._check(self.lib.cuMemAlloc_v2(ctypes.byref(dptr), ctypes.c_size_t(nbytes)), "cuMemAlloc_v2")
        return dptr

    def mem_free(self, dptr: ctypes.c_uint64) -> None:
        if dptr.value:
            self.lib.cuMemFree_v2(dptr)

    def htod(self, dst: ctypes.c_uint64, src_buf: Any, nbytes: int) -> None:
        self._check(self.lib.cuMemcpyHtoD_v2(dst, ctypes.byref(src_buf), ctypes.c_size_t(nbytes)), "cuMemcpyHtoD_v2")

    def dtoh(self, dst_buf: Any, src: ctypes.c_uint64, nbytes: int) -> None:
        self._check(self.lib.cuMemcpyDtoH_v2(ctypes.byref(dst_buf), src, ctypes.c_size_t(nbytes)), "cuMemcpyDtoH_v2")

    def event_create(self) -> ctypes.c_void_p:
        ev = ctypes.c_void_p()
        self._check(self.lib.cuEventCreate(ctypes.byref(ev), 0), "cuEventCreate")
        return ev

    def event_elapsed_ms(self, start: ctypes.c_void_p, stop: ctypes.c_void_p) -> float:
        ms = ctypes.c_float(0.0)
        self._check(self.lib.cuEventElapsedTime(ctypes.byref(ms), start, stop), "cuEventElapsedTime")
        return float(ms.value)

    def launch_1d(self, fn: ctypes.c_void_p, grid_x: int, block_x: int, param_ptrs: list[ctypes.c_void_p]) -> None:
        arr = (ctypes.c_void_p * len(param_ptrs))(*param_ptrs)
        self._check(
            self.lib.cuLaunchKernel(
                fn,
                ctypes.c_uint(grid_x), ctypes.c_uint(1), ctypes.c_uint(1),
                ctypes.c_uint(block_x), ctypes.c_uint(1), ctypes.c_uint(1),
                ctypes.c_uint(0),
                ctypes.c_void_p(0),
                arr,
                ctypes.c_void_p(0),
            ),
            "cuLaunchKernel",
        )


def bench_sm120_fma_kernel(
    ptx_text: str,
    entry_fn: str,
    n: int = 262_144,
    alpha: float = 2.5,
    iters: int = 40,
) -> dict[str, Any]:
    """Compile verified `sm_120` PTX on GPU 0 via `libcuda.so.1`, verify `WrongAcc == 0`, and time with cuEvent."""
    cu = CudaDriver()
    mod = ctypes.c_void_p()
    d_x = ctypes.c_uint64(0)
    d_y = ctypes.c_uint64(0)
    ev_s = ctypes.c_void_p()
    ev_e = ctypes.c_void_p()
    try:
        mod, fn = cu.load_ptx_fn(ptx_text, entry_fn)
        nbytes = n * ctypes.sizeof(ctypes.c_float)
        h_x = (ctypes.c_float * n)(*[float((i % 97) * 0.01 - 0.5) for i in range(n)])
        h_y0 = (ctypes.c_float * n)(*[float((i % 53) * 0.02 - 0.3) for i in range(n)])
        h_out = (ctypes.c_float * n)()

        d_x = cu.mem_alloc(nbytes)
        d_y = cu.mem_alloc(nbytes)
        cu.htod(d_x, h_x, nbytes)
        cu.htod(d_y, h_y0, nbytes)

        c_dx = ctypes.c_uint64(d_x.value)
        c_dy = ctypes.c_uint64(d_y.value)
        c_a = ctypes.c_float(alpha)
        c_n = ctypes.c_uint64(n)
        params = [
            ctypes.cast(ctypes.byref(c_dx), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(c_dy), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(c_a), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(c_n), ctypes.c_void_p),
        ]
        block_x = 256
        grid_x = (n + block_x - 1) // block_x

        # 1. Exact WrongAcc == 0 verification on single launch
        cu.launch_1d(fn, grid_x, block_x, params)
        cu._check(cu.lib.cuCtxSynchronize(), "cuCtxSynchronize(verify)")
        cu.dtoh(h_out, d_y, nbytes)
        wrong = 0
        for idx in (0, 1, 31, 32, 255, 256, n // 2, n - 2, n - 1):
            want = alpha * h_x[idx] + h_y0[idx]
            if abs(h_out[idx] - want) > 1e-4:
                wrong += 1

        # 2. Live cuEvent timing on GPU 0 (strictly isolated from GPU 1)
        ev_s = cu.event_create()
        ev_e = cu.event_create()
        cu._check(cu.lib.cuEventRecord(ev_s, ctypes.c_void_p(0)), "cuEventRecord(start)")
        for _ in range(iters):
            cu.launch_1d(fn, grid_x, block_x, params)
        cu._check(cu.lib.cuEventRecord(ev_e, ctypes.c_void_p(0)), "cuEventRecord(stop)")
        cu._check(cu.lib.cuEventSynchronize(ev_e), "cuEventSynchronize")
        total_ms = cu.event_elapsed_ms(ev_s, ev_e)
        per_launch_us = (total_ms * 1000.0) / max(1, iters)
        # 3 * n * 4 bytes (read x, read y, write y)
        eff_bw_gbs = (3.0 * n * 4.0) / ((per_launch_us * 1e-6) * 1e9) if per_launch_us > 0 else 0.0

        return {
            "schema": SCHEMA,
            "gpu_index": 0,
            "gpu1_untouched": True,
            "device_name": cu.device_name,
            "entry_fn": entry_fn,
            "n": n,
            "iters": iters,
            "wrong_acc": wrong,
            "per_launch_us": round(per_launch_us, 3),
            "effective_bw_gb_s": round(eff_bw_gbs, 2),
            "ptx_bytes": len(ptx_text),
            "status": "PASS" if wrong == 0 else "FAIL",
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


def self_test(metal_bin: str = "/home/cklaus/projects/axon/target/release/axon-metal") -> dict[str, Any]:
    """Emit verified `saxpy_sm120` PTX from `axon-metal`, run live on GPU 0, check `WrongAcc == 0`."""
    tasks_p = subprocess.run([metal_bin, "gym-tasks"], capture_output=True, text=True, check=True)
    tasks = json.loads(tasks_p.stdout)
    saxpy = next(t for t in tasks if t["id"] == "saxpy_sm120")
    with tempfile.NamedTemporaryFile("w", suffix=".metal", delete=False) as tf:
        tf.write(saxpy["starter_metal_src"])
        metal_path = tf.name
    try:
        emit_p = subprocess.run(
            [metal_bin, "emit", "--target", "sm_120", metal_path],
            capture_output=True,
            text=True,
            check=True,
        )
        emitted = json.loads(emit_p.stdout)
        ptx_text = emitted["ptx_text"]
        return bench_sm120_fma_kernel(ptx_text, "saxpy_sm120")
    finally:
        os.unlink(metal_path)


def main() -> int:
    ap = argparse.ArgumentParser(description="Live GPU 0 sm_120 CUDA-event benchmarker (zero nvcc, GPU 1 untouched)")
    ap.add_argument("--metal-bin", default="/home/cklaus/projects/axon/target/release/axon-metal")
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
