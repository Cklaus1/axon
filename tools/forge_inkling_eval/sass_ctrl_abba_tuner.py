#!/usr/bin/env python3
"""Closed-Loop Blackwell sm_120 SASS 23-Bit Control-Code Paired ABBA Auto-Tuner (GPU 0 Only).

Benchmarks `axon-superopt sass-patch` strategies (`yield_on_long_stall`, `no_yield_tight_alu`,
`sched_ext_on_independent`, `tighten_stall_by_one`) directly on live Blackwell `sm_120` GPU 0
via CUDA Driver API (`libcuda.so.1`) hardware `cuEventElapsedTime` paired interleaved ABBA trials:
  - Enforces strict `WrongAcc == 0` bit-exact output parity against the unpatched `.cubin`.
  - Refuses GPU 1 (`cere-t4.service` prod isolation) fail-closed.
  - Emits `/var/lib/axon-forge/telemetry/sass_ctrl_abba_latest.json`.
"""
from __future__ import annotations

import argparse
import ctypes
import json
import math
import os
import statistics
import subprocess
import sys
import tempfile
import unittest
from datetime import datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

ET = ZoneInfo("America/New_York")
DEFAULT_POLYGLOT_BIN = Path("/home/cklaus/projects/axon/target/release/axon-polyglot")
DEFAULT_SUPEROPT_BIN = Path("/home/cklaus/projects/axon/target/release/axon-superopt")
DEFAULT_OUT_JSON = Path("/var/lib/axon-forge/telemetry/sass_ctrl_abba_latest.json")
STRATEGIES = (
    "yield_on_long_stall",
    "no_yield_tight_alu",
    "sched_ext_on_independent",
    "tighten_stall_by_one",
)


def _now_et() -> str:
    return datetime.now(ET).strftime("%Y-%m-%d %H:%M:%S %Z")


def assert_gpu0_only(device_id: int) -> None:
    if int(device_id) != 0:
        raise ValueError(f"GPU 1 isolation violation: sass_ctrl_abba_tuner only permits device 0, got {device_id}")


def discover_ptxas() -> Path | None:
    env_p = os.environ.get("AXON_PTXAS")
    if env_p and Path(env_p).is_file():
        return Path(env_p)
    for cand in (
        "/usr/local/cuda/bin/ptxas",
        "/usr/bin/ptxas",
        "/home/cklaus/projects/aicoding/cere/wt/tmp/agent-lora/venv/lib/python3.12/site-packages/triton/backends/nvidia/bin/ptxas",
    ):
        p = Path(cand)
        if p.is_file():
            return p
    return None


def compute_abba_ratio(a_ms: list[float], b_ms: list[float]) -> dict[str, float]:
    """Compute paired interleaved ABBA median speedup (`baseline / candidate`) cleanly."""
    if not a_ms or not b_ms or len(a_ms) != len(b_ms):
        raise ValueError("ABBA requires equal non-empty baseline and candidate timing lists")
    med_a = statistics.median(a_ms)
    med_b = statistics.median(b_ms)
    ratios = [a / b for a, b in zip(a_ms, b_ms) if a > 0 and b > 0]
    if not ratios or med_b <= 0:
        raise ValueError("Invalid non-positive ABBA timing")
    return {
        "baseline_median_ms": round(med_a, 6),
        "candidate_median_ms": round(med_b, 6),
        "paired_median_speedup_x": round(statistics.median(ratios), 4),
        "median_ratio_speedup_x": round(med_a / med_b, 4),
    }


def build_cere_compute_ptx_sm120() -> tuple[str, str]:
    """Return a compute-heavy CERE-style Blackwell sm_120 PTX kernel (multi-step FMA + polynomial activation)."""
    kernel_name = "cere_fma_chain_kernel"
    ptx = f"""
.version 8.7
.target sm_120
.address_size 64

.visible .entry {kernel_name}(
    .param .u64 p_x,
    .param .u64 p_y,
    .param .f64 p_a,
    .param .u64 p_n,
    .param .u64 p_iters
) {{
    .reg .b64 %rd<16>;
    .reg .b32 %r<8>;
    .reg .f64 %fd<16>;
    .reg .pred %p<4>;

    ld.param.u64 %rd1, [p_x];
    ld.param.u64 %rd2, [p_y];
    ld.param.f64 %fd1, [p_a];
    ld.param.u64 %rd3, [p_n];
    ld.param.u64 %rd4, [p_iters];

    mov.u32 %r1, %ctaid.x;
    mov.u32 %r2, %ntid.x;
    mov.u32 %r3, %tid.x;
    mad.lo.s32 %r4, %r1, %r2, %r3;
    cvt.s64.s32 %rd5, %r4;

    setp.lt.s64 %p1, %rd5, %rd3;
    @!%p1 bra $L_exit;

    shl.b64 %rd6, %rd5, 3;
    add.s64 %rd7, %rd1, %rd6;
    add.s64 %rd8, %rd2, %rd6;
    ld.global.f64 %fd2, [%rd7];
    ld.global.f64 %fd3, [%rd8];

    mov.s64 %rd9, 0;
    mov.f64 %fd4, 0d3fe0000000000000; // 0.5
    mov.f64 %fd5, 0d3fc0000000000000; // 0.125
$L_loop:
    setp.lt.s64 %p2, %rd9, %rd4;
    @!%p2 bra $L_store;
    fma.rn.f64 %fd3, %fd2, %fd1, %fd3;
    fma.rn.f64 %fd2, %fd3, %fd5, %fd4;
    fma.rn.f64 %fd3, %fd2, %fd4, %fd3;
    add.s64 %rd9, %rd9, 1;
    bra $L_loop;

$L_store:
    st.global.f64 [%rd8], %fd3;
$L_exit:
    ret;
}}
"""
    return kernel_name, ptx.strip() + "\n"


def run_gpu0_sass_abba_tune(
    *,
    device_id: int = 0,
    n_elems: int = 262144,
    iters: int = 64,
    abba_rounds: int = 24,
    warmup: int = 12,
    out_json: Path = DEFAULT_OUT_JSON,
) -> dict[str, Any]:
    """Compile sm_120 cubin, sweep all 4 SASS 23-bit control-code strategies on GPU 0 via ABBA, enforce WrongAcc==0."""
    assert_gpu0_only(device_id)
    ptxas = discover_ptxas()
    if ptxas is None:
        raise FileNotFoundError("ptxas not found (set AXON_PTXAS)")
    if not DEFAULT_SUPEROPT_BIN.is_file():
        raise FileNotFoundError(f"axon-superopt binary missing at {DEFAULT_SUPEROPT_BIN}")

    cuda = ctypes.CDLL("libcuda.so.1")

    def cu_ok(rc: int, op: str) -> None:
        if rc != 0:
            raise RuntimeError(f"CUDA {op} failed with rc={rc}")

    cu_ok(cuda.cuInit(0), "cuInit")
    dev = ctypes.c_int()
    cu_ok(cuda.cuDeviceGet(ctypes.byref(dev), 0), "cuDeviceGet(0)")
    ctx = ctypes.c_void_p()
    cu_ok(cuda.cuCtxCreate_v2(ctypes.byref(ctx), 0, dev), "cuCtxCreate")

    kernel_name, ptx_text = build_cere_compute_ptx_sm120()
    nbytes = n_elems * 8
    hx = (ctypes.c_double * n_elems)(*[(i % 97) * 0.01 - 0.5 for i in range(n_elems)])
    hy_init = (ctypes.c_double * n_elems)(*[(i % 53) * 0.02 + 0.1 for i in range(n_elems)])
    a_val = 0.75

    dx = ctypes.c_uint64()
    dy = ctypes.c_uint64()
    cu_ok(cuda.cuMemAlloc_v2(ctypes.byref(dx), nbytes), "MemAlloc dx")
    cu_ok(cuda.cuMemAlloc_v2(ctypes.byref(dy), nbytes), "MemAlloc dy")
    cu_ok(cuda.cuMemcpyHtoD_v2(dx, hx, nbytes), "HtoD x")

    ev_start = ctypes.c_void_p()
    ev_stop = ctypes.c_void_p()
    cu_ok(cuda.cuEventCreate(ctypes.byref(ev_start), 0), "EventCreate start")
    cu_ok(cuda.cuEventCreate(ctypes.byref(ev_stop), 0), "EventCreate stop")

    def load_fn(cubin_bytes: bytes) -> tuple[ctypes.c_void_p, ctypes.c_void_p]:
        mod = ctypes.c_void_p()
        cu_ok(cuda.cuModuleLoadData(ctypes.byref(mod), ctypes.c_char_p(cubin_bytes)), "ModuleLoadData")
        fn = ctypes.c_void_p()
        cu_ok(cuda.cuModuleGetFunction(ctypes.byref(fn), mod, kernel_name.encode("utf-8")), "ModuleGetFunction")
        return mod, fn

    grid_x = (n_elems + 255) // 256
    p_dx = ctypes.c_uint64(dx.value)
    p_dy = ctypes.c_uint64(dy.value)
    p_a = ctypes.c_double(a_val)
    p_n = ctypes.c_uint64(n_elems)
    p_it = ctypes.c_uint64(iters)
    params = (ctypes.c_void_p * 5)(
        ctypes.addressof(p_dx),
        ctypes.addressof(p_dy),
        ctypes.addressof(p_a),
        ctypes.addressof(p_n),
        ctypes.addressof(p_it),
    )

    def launch_and_time(fn: ctypes.c_void_p) -> float:
        cu_ok(cuda.cuEventRecord(ev_start, None), "EventRecord start")
        cu_ok(cuda.cuLaunchKernel(fn, grid_x, 1, 1, 256, 1, 1, 0, None, params, None), "LaunchKernel")
        cu_ok(cuda.cuEventRecord(ev_stop, None), "EventRecord stop")
        cu_ok(cuda.cuEventSynchronize(ev_stop), "EventSync")
        ms = ctypes.c_float()
        cu_ok(cuda.cuEventElapsedTime(ctypes.byref(ms), ev_start, ev_stop), "EventElapsedTime")
        return float(ms.value)

    def run_for_verify(fn: ctypes.c_void_p) -> list[float]:
        cu_ok(cuda.cuMemcpyHtoD_v2(dy, hy_init, nbytes), "HtoD y_init")
        cu_ok(cuda.cuLaunchKernel(fn, grid_x, 1, 1, 256, 1, 1, 0, None, params, None), "LaunchVerify")
        cu_ok(cuda.cuCtxSynchronize(), "SyncVerify")
        out = (ctypes.c_double * n_elems)()
        cu_ok(cuda.cuMemcpyDtoH_v2(out, dy, nbytes), "DtoH verify")
        return list(out)

    try:
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            ptx_p = td_p / f"{kernel_name}.ptx"
            orig_cubin_p = td_p / f"{kernel_name}_orig.cubin"
            ptx_p.write_text(ptx_text, encoding="utf-8")
            subprocess.check_call([str(ptxas), "--gpu-name", "sm_120", "-O3", str(ptx_p), "-o", str(orig_cubin_p)])
            orig_bytes = orig_cubin_p.read_bytes()
            audit = json.loads(subprocess.check_output([str(DEFAULT_SUPEROPT_BIN), "sass-audit", str(orig_cubin_p)], text=True))

            mod_a, fn_a = load_fn(orig_bytes)
            ref_out = run_for_verify(fn_a)

            results: list[dict[str, Any]] = []
            for strat in STRATEGIES:
                cand_p = td_p / f"{kernel_name}_{strat}.cubin"
                patch_rep = json.loads(
                    subprocess.check_output(
                        [str(DEFAULT_SUPEROPT_BIN), "sass-patch", str(orig_cubin_p), "--strategy", strat, "-o", str(cand_p)],
                        text=True,
                    )
                )
                insns_patched = sum(int(r.get("instructions_patched", 0)) for r in patch_rep)
                if insns_patched == 0:
                    results.append({
                        "strategy": strat,
                        "instructions_patched": 0,
                        "skipped": True,
                        "wrong_acc": 0,
                    })
                    continue

                cand_bytes = cand_p.read_bytes()
                mod_b, fn_b = load_fn(cand_bytes)
                try:
                    cand_out = run_for_verify(fn_b)
                    wrong_acc = sum(1 for u, v in zip(ref_out, cand_out) if u != v and not (math.isnan(u) and math.isnan(v)))
                    if wrong_acc != 0:
                        results.append({
                            "strategy": strat,
                            "instructions_patched": insns_patched,
                            "wrong_acc": wrong_acc,
                            "rejected": True,
                        })
                        continue
                    # Interleaved ABBA GPU-event timing
                    for _ in range(warmup):
                        launch_and_time(fn_a)
                        launch_and_time(fn_b)
                    a_times: list[float] = []
                    b_times: list[float] = []
                    for r_idx in range(abba_rounds):
                        if r_idx % 2 == 0:
                            ta = launch_and_time(fn_a)
                            tb = launch_and_time(fn_b)
                        else:
                            tb = launch_and_time(fn_b)
                            ta = launch_and_time(fn_a)
                        a_times.append(ta)
                        b_times.append(tb)
                    abba = compute_abba_ratio(a_times, b_times)
                    results.append({
                        "strategy": strat,
                        "instructions_patched": insns_patched,
                        "wrong_acc": 0,
                        **abba,
                    })
                finally:
                    cuda.cuModuleUnload(mod_b)

            cuda.cuModuleUnload(mod_a)
    finally:
        cuda.cuEventDestroy_v2(ev_start)
        cuda.cuEventDestroy_v2(ev_stop)
        cuda.cuMemFree_v2(dx)
        cuda.cuMemFree_v2(dy)
        cuda.cuCtxDestroy_v2(ctx)

    valid = [r for r in results if not r.get("skipped") and not r.get("rejected") and r.get("wrong_acc") == 0]
    best = max(valid, key=lambda r: float(r.get("paired_median_speedup_x", 0.0)), default=None)
    report = {
        "schema": "axon.sass_ctrl_abba/1",
        "ts_et": _now_et(),
        "device": device_id,
        "kernel_name": kernel_name,
        "n_elems": n_elems,
        "iters": iters,
        "abba_rounds": abba_rounds,
        "audit": audit,
        "strategies": results,
        "best_verified": best,
        "wrong_acc_all_zero": all(int(r.get("wrong_acc", 0)) == 0 for r in valid),
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_json.parent / f".{out_json.name}.{os.getpid()}.tmp"
    tmp.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    tmp.replace(out_json)
    return report


class _SelfTest(unittest.TestCase):
    def test_gpu1_refusal_and_abba_math(self) -> None:
        with self.assertRaises(ValueError):
            assert_gpu0_only(1)
        assert_gpu0_only(0)
        res = compute_abba_ratio([1.00, 1.02, 0.98], [0.90, 0.92, 0.88])
        self.assertGreater(res["paired_median_speedup_x"], 1.10)
        kname, ptx = build_cere_compute_ptx_sm120()
        self.assertIn(".target sm_120", ptx)
        self.assertIn(kname, ptx)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--device", type=int, default=0)
    ap.add_argument("--n-elems", type=int, default=262144)
    ap.add_argument("--iters", type=int, default=64)
    ap.add_argument("--abba-rounds", type=int, default=24)
    ap.add_argument("--out-json", type=Path, default=DEFAULT_OUT_JSON)
    args = ap.parse_args(argv)
    if args.self_test:
        suite = unittest.defaultTestLoader.loadTestsFromTestCase(_SelfTest)
        res = unittest.TextTestRunner(verbosity=2).run(suite)
        return 0 if res.wasSuccessful() else 1
    rep = run_gpu0_sass_abba_tune(
        device_id=args.device,
        n_elems=args.n_elems,
        iters=args.iters,
        abba_rounds=args.abba_rounds,
        out_json=args.out_json,
    )
    print(json.dumps(rep, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
