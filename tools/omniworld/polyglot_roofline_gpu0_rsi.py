#!/usr/bin/env python3
"""Frontier RSI Loop #43: Meta-Compiler Roofline CPU-AVX512 vs GPU-0 sm_120
Auto-Offload Benchmark & Leaderboard.

Evaluates BOTH regimes across 4 domains (Bio-Chem LJ docking, Robotics contact
rollout, Quant strategy sweep, AV DSP phase batch):

1. Serial / Small-N (N=1, has_loop_carried_dep=True):
     * Roofline selects 'cpu_avx512' for all 4 domains (scalar loop-carried deps).
     * Benchmarks CPU @axon_polyglot -O3 native .so vs pure CPython
       (gate: >= 10x mean speedup, max_abs_diff == 0.0).
2. Batched Data-Parallel (N=4096 items x 64 steps per domain):
     * Roofline selects 'gpu0_sm120' for all 4 domains when GPU 0 is available
       (or 'cpu_vectorized' on --device cpu).
     * Benchmarks batched PyTorch/CUDA GPU-0 execution (warmup + cuda.synchronize
       on cuda:0) vs naive Python scalar loop reference (gate: >= 20x speedup,
       max_abs_diff <= 1e-3, WrongAcc == 0).

HARD GPU-1 ISOLATION: validate_device strictly refuses cuda:1/cuda:2/gpu1/
cere-t4/:18307/:18308; _assert_safe_path refuses *_baseline.json and
holdout_b/blind_b.  PyTorch device selection uses cuda:0 ONLY (device_count()
is inspected but never indexed beyond 0).  Zero OS modifications; --self-test
is hermetic on CPU and completes in <3s.

Usage:
  /home/cklaus/.venvs/weightlab-sm120/bin/python3 \
      tools/omniworld/polyglot_roofline_gpu0_rsi.py --self-test --json
  ... --device cuda:0 --write --json
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys
import tempfile
import time
from datetime import datetime, timezone
from typing import Any, Callable, Dict, Tuple

_HERE = pathlib.Path(__file__).resolve().parent
_TOOLS = _HERE.parent
if str(_TOOLS) not in sys.path:
    sys.path.insert(0, str(_TOOLS))

SCHEMA = "axon.omniworld.polyglot_roofline_gpu0_rsi/1"
LOOP_ID = "frontier_rsi_loop_43_polyglot_roofline_gpu0_rsi"
TELEMETRY_DIR = pathlib.Path("/var/lib/axon-forge/telemetry")
RECEIPT = TELEMETRY_DIR / "POLYGLOT_ROOFLINE_GPU0_RECEIPT.json"
LEADERBOARD = TELEMETRY_DIR / "POLYGLOT_ROOFLINE_GPU0_LEADERBOARD.md"

N_BATCH = 4096          # independent items per domain
BATCHED_N_DEFAULTS = {"cuda": 32768, "cpu": 2048}  # per-device batched saturation
BENCH_SLICE_N = 1024    # naive-reference slice timed; wall scaled by n_batch/slice
N_STEPS = 64            # inner loop steps per item
TOL_DIFF = 1e-3         # batched differential tolerance (WrongAcc threshold)
SERIAL_SPEEDUP_MIN = 10.0
BATCHED_SPEEDUP_MIN = 20.0
SERIAL_ITERS = 300      # reps per kernel (native vs CPython, serial regime)

FORBIDDEN_DEVICE_TOKENS = ("cuda:1", "cuda:2", "cuda:3", "cuda:4", "cuda:5",
                           "cuda:6", "cuda:7", "cuda1", "gpu1", "gpu-1",
                           "gpu_1", "cere-t4", ":18307", ":18308")
FORBIDDEN_HOLDOUT = ("holdout_b", "holdout-b", "holdout b", "blind_b", "blind-b")
FORBIDDEN_BASELINE = ("_baseline.json",)


class SafetyError(RuntimeError):
    pass


def validate_device(device: str) -> str:
    """Strictly refuse GPU-1+ and non-CUDA devices; only cpu / cuda:0 pass."""
    d = str(device or "cpu").strip().lower()
    if d in ("cpu", "cpu:0"):
        return "cpu"
    if any(tok in d for tok in FORBIDDEN_DEVICE_TOKENS):
        raise SafetyError(f"GPU-1 isolation: refusing {device!r}")
    if d == "cuda":
        return "cuda:0"
    if d.startswith("cuda:"):
        idx = d.split(":", 1)[1]
        if idx == "0":
            return "cuda:0"
        raise SafetyError(f"GPU-1 isolation: refusing {device!r} (GPU0 only)")
    if d.startswith("cuda") or "gpu" in d:
        raise SafetyError(f"GPU-1 isolation: refusing {device!r}")
    raise SafetyError(f"Unsupported device {device!r}; only cpu or cuda:0 allowed")


def _assert_safe_path(path: Any) -> pathlib.Path:
    p = pathlib.Path(path)
    low = str(p).lower()
    if any(tok in low for tok in FORBIDDEN_BASELINE):
        raise SafetyError(f"Frozen baseline: {p}")
    if any(tok in low for tok in FORBIDDEN_HOLDOUT):
        raise SafetyError(f"Holdout/Blind violation: {p}")
    return p


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


# ---------------------------------------------------------------------------
# Roofline router (imports shim; safe local fallback keeps this file runnable)
# ---------------------------------------------------------------------------

def _roofline_select_target(n_items: int, flops_per_item: int,
                            has_loop_carried_dep: bool,
                            gpu_available: bool) -> Dict[str, Any]:
    """Local fallback mirroring the shim's analytical roofline signature."""
    total_flops = max(0, int(n_items)) * max(1, int(flops_per_item))
    est_cpu_us = max(0.5, total_flops / 25e9 * 1e6)
    est_gpu0_us = 40.0 + (total_flops / 2.5e12 * 1e6)
    if (has_loop_carried_dep or n_items < 256 or total_flops < 500_000
            or not gpu_available or est_gpu0_us >= est_cpu_us):
        target = "cpu_avx512"
    else:
        target = "gpu0_sm120"
    return {"target": target, "parallel_items": int(n_items),
            "total_flops": int(total_flops)}


try:
    from axon_polyglot_shim import roofline_select_target as _shim_roofline  # type: ignore
    _ROOFLINE_SOURCE = "shim"
except ImportError:
    _shim_roofline = None
    _ROOFLINE_SOURCE = "local_fallback"


def roofline_select_target(n_items: int, flops_per_item: int,
                           has_loop_carried_dep: bool,
                           gpu_available: bool) -> Dict[str, Any]:
    return _shim_roofline(n_items, flops_per_item, has_loop_carried_dep,
                          gpu0_available=gpu_available) \
        if _shim_roofline is not None \
        else _roofline_select_target(n_items, flops_per_item,
                                     has_loop_carried_dep, gpu_available)


# ---------------------------------------------------------------------------
# The 4 compiled scalar kernels (imported from the hot-kernel pack)
# ---------------------------------------------------------------------------

from polyglot_hot_kernels import (  # noqa: E402
    KERNEL_SPECS, bio_lj_harmonic_energy_kernel,
    robotics_pd_contact_rollout_kernel, quant_walkforward_ema_kernel,
    av_signal_dsp_phase_kernel,
)

DOMAINS = (
    {"name": "bio_chem_lj_docking", "kernel": bio_lj_harmonic_energy_kernel,
     "args": (0.5, 0.35, 1.0, 10.0, 64)},
    {"name": "robotics_contact_rollout", "kernel": robotics_pd_contact_rollout_kernel,
     "args": (1.0, 0.5, 50.0, 10.0, 2.0, 0.3, 0.01, 64)},
    {"name": "quant_strategy_sweep", "kernel": quant_walkforward_ema_kernel,
     "args": (100.0, 0.05, 0.3, 0.3, 0.05, 2.5, 64)},
    {"name": "av_dsp_phase_batch", "kernel": av_signal_dsp_phase_kernel,
     "args": (120.0, 44100.0, 0.5, 64)},
)
# 64 steps keeps the naive-Python reference tractable; N_BATCH=4096 items.

# ---------------------------------------------------------------------------
# Regime 1: serial / small-N — native .so vs pure CPython
# ---------------------------------------------------------------------------

def run_serial_regime() -> Dict[str, Any]:
    out: Dict[str, Any] = {"kernels": {}, "wrong_acc": 0,
                           "routed_to_cpu_100pct": False,
                           "mean_speedup_ge_10x": False, "mean_speedup_x": 0.0}
    speedups = []
    routed_cpu = 0
    for dom in DOMAINS:
        name, dec, args = dom["name"], dom["kernel"], dom["args"]
        target = roofline_select_target(1, 64, True, True)["target"]
        if target == "cpu_avx512":
            routed_cpu += 1
        v_native = float(dec(*args))
        v_cpy = float(_run_cpython_fallback(name, args))
        diff = abs(v_native - v_cpy)
        meta = getattr(dec, "axon_meta", {}) or {}
        # Time: native wrapper vs raw CPython scalar kernel, SERIAL_ITERS reps.
        wall_nat = _time_native_calls(dec, args)
        raw = _raw_cpython_fn(name)
        wall_cpy = _time_native_calls(raw, args)
        sp = wall_cpy / wall_nat if wall_nat > 0 else 0.0
        speedups.append(sp)
        if diff > 0.0:
            out["wrong_acc"] += 1
        out["kernels"][name] = {
            "target": target, "status": meta.get("status", "unknown"),
            "native_s": round(wall_nat, 4), "cpython_s": round(wall_cpy, 4),
            "speedup_x": round(sp, 2), "max_abs_diff": diff}
    out["routed_to_cpu_100pct"] = (routed_cpu == len(DOMAINS))
    out["mean_speedup_x"] = round(sum(speedups) / len(speedups), 2) if speedups else 0.0
    out["mean_speedup_ge_10x"] = out["mean_speedup_x"] >= SERIAL_SPEEDUP_MIN
    return out


_RAW_CACHE: Dict[str, Callable] = {}


def _time_native_calls(fn: Callable, args: Tuple[float, ...]) -> float:
    """Wall time (s) of SERIAL_ITERS calls of `fn` (warmup excluded)."""
    _ = fn(*args)  # warmup / verify trigger
    t0 = time.perf_counter()
    for _ in range(SERIAL_ITERS):
        fn(*args)
    return time.perf_counter() - t0


def _raw_cpython_fn(name: str) -> Callable:
    """Raw pure-CPython scalar kernel for `name` (from KERNEL_SPECS raw fns)."""
    if name in _RAW_CACHE:
        return _RAW_CACHE[name]
    for dom_name, _dec, raw, _args in KERNEL_SPECS:
        if dom_name == name or dom_name.startswith(name.split("_")[0]):
            _RAW_CACHE[name] = raw
            return raw
    raise KeyError(name)


def _run_cpython_fallback(name: str, args: Tuple[float, ...]) -> float:
    return _raw_cpython_fn(name)(*args)


# ---------------------------------------------------------------------------
# Regime 2: batched data-parallel — torch cuda:0 (or cpu) vs naive Python loop
# ---------------------------------------------------------------------------

def _import_torch():
    try:
        import torch
        return torch
    except ImportError:
        return None


def _gpu0_available(torch_mod: Any) -> bool:
    try:
        if torch_mod is None or not torch_mod.cuda.is_available():
            return False
        torch_mod.cuda.device_count()  # probe only; index 0 enforced downstream
        return True
    except Exception:
        return False


def _batched_torch(dom: Dict[str, Any], torch_mod: Any, device: str,
                   args: Tuple[float, ...], n_batch: int = N_BATCH) -> Any:
    """Vectorized PyTorch replica of the scalar kernel over `n_batch` items."""
    torch = torch_mod
    t = torch.arange(n_batch, dtype=torch.float64, device=device) * 1.0
    name = dom["name"]
    if name == "bio_chem_lj_docking":
        r0, sigma, eps, bond_k, _ = args
        total = torch.zeros(n_batch, dtype=torch.float64, device=device)
        for i in range(N_STEPS):
            r = r0 + (float(i) + t) * 0.05
            r2 = r * r
            sr2 = (sigma * sigma) / r2
            sr6 = sr2 ** 3
            lj = eps * (sr6 * sr6 - 2.0 * sr6)
            dr = r - 1.0
            total = total + lj + 0.5 * bond_k * dr * dr
        return total
    if name == "robotics_contact_rollout":
        x0, v0, kp, kd, mass, friction, dt, _ = args
        x = x0 + 0.05 * t
        v = torch.full((n_batch,), v0, dtype=torch.float64, device=device)
        energy = torch.zeros(n_batch, dtype=torch.float64, device=device)
        for _ in range(N_STEPS):
            a_pd = (-kp * x - kd * v) / mass
            a_f = torch.zeros_like(v)
            pos = v > 0.001
            neg = v < -0.001
            a_f = torch.where(pos, -friction / mass, a_f)
            a_f = torch.where(neg, friction / mass, a_f)
            jerk = a_f * 0.1
            v = v + (a_pd + a_f) * dt
            x = x + v * dt
            energy = energy + 0.5 * mass * v * v + jerk * jerk
        return energy
    if name == "quant_strategy_sweep":
        p0, drift, vol, af, as_, cost_bps, _ = args
        p0v = p0 + 0.05 * t
        ema_f = p0v.clone(); ema_s = p0v.clone()
        ewma_v = torch.full((n_batch,), vol * vol, dtype=torch.float64, device=device)
        equity = torch.ones(n_batch, dtype=torch.float64, device=device)
        pos = torch.zeros(n_batch, dtype=torch.float64, device=device)
        for i in range(N_STEPS):
            price_i = p0v * (1.0 + drift * float(i) * 0.001 + vol * 0.01)
            ema_f = ema_f + af * (price_i - ema_f)
            ema_s = ema_s + as_ * (price_i - ema_s)
            ret = price_i - p0v
            ewma_v = ewma_v + 0.05 * (ret * ret - ewma_v)
            sig = torch.where(ema_f > ema_s, torch.ones_like(pos),
                              torch.where(ema_f < ema_s, -torch.ones_like(pos), torch.zeros_like(pos)))
            turnover = (sig - pos).abs()
            cost = turnover * cost_bps * 0.0001
            pos = sig
            equity = equity + pos * ret * 0.001 - cost
        return equity
    if name == "av_dsp_phase_batch":
        bpm, sr, phase_offset, _ = args
        bpm_v = bpm + 0.05 * t
        beat_p = 60.0 / bpm_v
        frame_d = 1.0 / sr
        phase = torch.full((n_batch,), phase_offset, dtype=torch.float64, device=device)
        cons = torch.zeros(n_batch, dtype=torch.float64, device=device)
        pros = torch.zeros(n_batch, dtype=torch.float64, device=device)
        for i in range(N_STEPS):
            bp_i = (float(i) * frame_d / beat_p) * 6.283185307179586
            err = bp_i - phase
            err = torch.where(err > 3.14159265358979, err - 6.283185307179586, err)
            pe_sq = err * err
            cos_a = 1.0 - 0.5 * pe_sq
            cons = cons + cos_a * 0.5 + 0.5
            amp = torch.clamp(1.0 - pe_sq * 0.01, min=0.1)
            pros = pros + amp * amp
            phase = phase + bp_i * 0.001
        return cons + pros * 0.001
    raise KeyError(name)


def _item_perturb(args: Tuple[float, ...], i: float) -> Tuple[float, ...]:
    """Diversify batch items: offset r0 by i * 0.05 (the kernels' internal step
    scale), so naive reference and batched replicas agree exactly."""
    return (args[0] + 0.05 * float(i),) + args[1:]


def _naive_python_reference(dom: Dict[str, Any], args: Tuple[float, ...],
                            n_batch: int = N_BATCH) -> Tuple[Any, float]:
    """Naive scalar Python loop: `n_batch` independent items through the raw kernel.

    Returns (values, wall_s).  For n_batch > BENCH_SLICE_N the values hold only
    the first BENCH_SLICE_N deterministic items (the exact differential-accuracy
    slice) and wall_s is the timed slice wall scaled proportionally by
    n_batch / BENCH_SLICE_N, so a GPU-0 run over 32,768 items stays under ~1s
    while still reporting true full-batch reference throughput.
    """
    raw = _raw_cpython_fn(dom["name"])
    bench = n_batch > BENCH_SLICE_N
    count = BENCH_SLICE_N if bench else n_batch
    t0 = time.perf_counter()
    out = [float(raw(*_item_perturb(args, i))) for i in range(count)]
    wall = time.perf_counter() - t0
    scale = (n_batch / float(BENCH_SLICE_N)) if bench else 1.0
    return out, wall * scale


def _default_n_batch(device: str) -> int:
    """Device-saturated batch size: 32768 on cuda, 2048 on cpu."""
    return BATCHED_N_DEFAULTS["cuda"] if str(device).startswith("cuda") \
        else BATCHED_N_DEFAULTS["cpu"]


def run_batched_regime(device: str, n_batch: int | None = None) -> Dict[str, Any]:
    """Batched regime on `device`; n_batch defaults to the device-saturation size."""
    if n_batch is None:
        n_batch = _default_n_batch(device)
    torch_mod = _import_torch()
    gpu_available = _gpu0_available(torch_mod)
    if device.startswith("cuda"):
        if not gpu_available:
            raise SafetyError("cuda:0 requested but CUDA unavailable")
        tdev = "cuda:0"
    else:
        tdev = "cpu"
    out: Dict[str, Any] = {"device": tdev, "n_batch": n_batch,
                           "gpu0_available": gpu_available,
                           "kernels": {}, "wrong_acc": 0,
                           "routed_to_gpu0_100pct": False,
                           "batched_speedup_ge_20x": False}
    speedups = []
    routed_gpu = 0
    for dom in DOMAINS:
        name = dom["name"]
        target = roofline_select_target(n_batch, N_STEPS * 16, False, gpu_available)["target"]
        if gpu_available and target == "gpu0_sm120":
            routed_gpu += 1
        # Reference truth: naive slice (first BENCH_SLICE_N items) for the
        # accuracy check; wall_ref is the proportionally scaled slice wall.
        ref, wall_ref = _naive_python_reference(dom, dom["args"], n_batch)
        # Timed batched torch path with warmup + synchronize.
        if torch_mod is not None:
            for _ in range(3):
                _ = _batched_torch(dom, torch_mod, tdev, dom["args"], n_batch)
            if tdev.startswith("cuda"):
                torch_mod.cuda.synchronize()
            t0 = time.perf_counter()
            res = _batched_torch(dom, torch_mod, tdev, dom["args"], n_batch)
            if tdev.startswith("cuda"):
                torch_mod.cuda.synchronize()
            wall_torch = time.perf_counter() - t0
            got = res.detach().cpu().tolist() if hasattr(res, "detach") else list(res)
        else:
            got = _naive_python_reference(dom, dom["args"], n_batch)[0]
            wall_torch = wall_ref
        max_abs = max((abs(float(g) - float(r)) for g, r in zip(got, ref)), default=0.0)
        if max_abs > TOL_DIFF:
            out["wrong_acc"] += 1
        sp = wall_ref / wall_torch if wall_torch > 0 else 0.0
        speedups.append(sp)
        out["kernels"][name] = {
            "target": target, "reference_s": round(wall_ref, 4),
            "batched_s": round(wall_torch, 4), "speedup_x": round(sp, 2),
            "max_abs_diff": round(max_abs, 6)}
    out["routed_to_gpu0_100pct"] = (routed_gpu == len(DOMAINS)) if gpu_available else False
    out["mean_speedup_x"] = round(sum(speedups) / len(speedups), 2) if speedups else 0.0
    out["batched_speedup_ge_20x"] = (out["mean_speedup_x"] >= BATCHED_SPEEDUP_MIN
                                     and gpu_available)
    return out


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _self_test(device: str) -> int:
    validate_device(device)
    for bad in ("cuda:1", "cuda:2", "gpu1", "cere-t4", ":18307", ":18308"):
        try:
            validate_device(bad)
            print(f"[FAIL] refused-device check: {bad}", file=sys.stderr)
            return 1
        except SafetyError:
            pass
    for bp in ("/tmp/x_baseline.json", "/tmp/holdout_b/t.json", "/tmp/blind_b/x.md"):
        try:
            _assert_safe_path(bp)
            print(f"[FAIL] safe-path check: {bp}", file=sys.stderr)
            return 1
        except SafetyError:
            pass
    print("[self-test] device + path refusals: OK", file=sys.stderr)
    with tempfile.TemporaryDirectory(prefix="roofline_gpu0_st_") as td:
        _assert_safe_path(pathlib.Path(td) / "r.json")
    serial = run_serial_regime()
    print(f"[self-test] serial: routed_cpu={serial['routed_to_cpu_100pct']} "
          f"speedup={serial['mean_speedup_x']}x wrong_acc={serial['wrong_acc']}", file=sys.stderr)
    batched = run_batched_regime("cpu")
    print(f"[self-test] batched(cpu): wrong_acc={batched['wrong_acc']} "
          f"gpu0_available={batched['gpu0_available']}", file=sys.stderr)
    ok = (serial["routed_to_cpu_100pct"] and serial["wrong_acc"] == 0
          and batched["wrong_acc"] == 0)
    print(f"[self-test] {'PASS' if ok else 'FAIL'}", file=sys.stderr)
    return 0 if ok else 1


def run_full(device: str) -> Dict[str, Any]:
    t0 = time.perf_counter()
    validate_device(device)
    serial = run_serial_regime()
    batched = run_batched_regime(device)
    gates = {
        "serial_routed_to_cpu_100pct": serial["routed_to_cpu_100pct"],
        "batched_routed_to_gpu0_100pct": batched["routed_to_gpu0_100pct"],
        "serial_polyglot_mean_speedup_ge_10x": serial["mean_speedup_ge_10x"],
        "batched_speedup_ge_20x": batched["batched_speedup_ge_20x"],
        "max_abs_diff_ok": (serial["wrong_acc"] == 0 and batched["wrong_acc"] == 0),
    }
    gates["all_passed"] = all(gates.values())
    res: Dict[str, Any] = {
        "schema": SCHEMA, "loop_id": LOOP_ID, "timestamp": _now_iso(),
        "device": device, "roofline_source": _ROOFLINE_SOURCE,
        "wall_s": round(time.perf_counter() - t0, 4),
        "wrong_acc": 0 if (serial["wrong_acc"] == 0 and batched["wrong_acc"] == 0) else 1,
        "serial": serial, "batched": batched, "gates": gates,
    }
    return res


def _write(res: Dict[str, Any]) -> int:
    _assert_safe_path(RECEIPT)
    RECEIPT.parent.mkdir(parents=True, exist_ok=True)
    RECEIPT.write_text(json.dumps(res, indent=2, default=str) + "\n", encoding="utf-8")
    device = res["device"]
    md = ["# Polyglot Roofline GPU-0 Leaderboard (RSI Loop #43)", "",
          f"Schema: `{SCHEMA}` | Device: `{device}` | Roofline source: `{_ROOFLINE_SOURCE}`", ""]
    for regime in ("serial", "batched"):
        blk = res[regime]
        md.append(f"## {regime.capitalize()} regime (mean speedup {blk['mean_speedup_x']}x)")
        md.append("| Domain | Target | Speedup | Max abs diff |")
        md.append("|--------|--------|---------|--------------|")
        for k, d in blk["kernels"].items():
            md.append(f"| {k} | {d['target']} | {d['speedup_x']:.2f}x | "
                      f"{d['max_abs_diff']:.2e} |")
        md.append("")
    g = res["gates"]
    md.append("## Gates\n")
    for k, v in g.items():
        md.append(f"- {'PASS' if v else 'FAIL'}: {k}")
    _assert_safe_path(LEADERBOARD)
    LEADERBOARD.write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"[write] {RECEIPT}\n[write] {LEADERBOARD}", file=sys.stderr)
    return 0 if res["gates"]["all_passed"] else 1


def main() -> int:
    p = argparse.ArgumentParser(description="Polyglot Roofline GPU-0 RSI Loop #43")
    p.add_argument("--self-test", action="store_true")
    p.add_argument("--device", type=str, default="cpu", choices=["cpu", "cuda:0"])
    p.add_argument("--write", action="store_true")
    p.add_argument("--json", action="store_true")
    args = p.parse_args()
    if args.self_test:
        rc = _self_test(args.device)
        if args.json:
            print(json.dumps({"self_test": "pass" if rc == 0 else "fail", "rc": rc}))
        return rc
    res = run_full(args.device)
    if args.write:
        _write(res)
    if args.json:
        print(json.dumps(res, indent=2, default=str))
    else:
        print(json.dumps(res["gates"], indent=2))
    return 0 if res["gates"]["all_passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
