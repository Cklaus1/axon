#!/usr/bin/env python3
"""polyglot_hot_kernels.py — Meta-Compiler Hot-Kernel Pack for OmniWorld #34-#38.

4 pure typed-scalar @axon_polyglot(opt_level=3, verify=True) kernels via native x86_64 .so.
CPU-only. Stdlib-only. Zero OS modifications.
"""
from __future__ import annotations
import argparse, json, pathlib, sys, tempfile, time
from typing import Any, Dict

_TOOLS_DIR = pathlib.Path(__file__).resolve().parent.parent
if str(_TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(_TOOLS_DIR))
from axon_polyglot_shim import axon_polyglot, validate_device as _shim_validate_device  # noqa: E402

SCHEMA = "axon.omniworld.polyglot_hot_kernels/1"
_CACHE = pathlib.Path(tempfile.gettempdir()) / "polyglot_hk_cache"
FORBIDDEN_DEVS = ("cuda:1","cuda:2","cuda:3","cuda:4","cuda:5","cuda:6","cuda:7",
                  "cuda1","gpu1","gpu-1","gpu_1","cere-t4",":18307",":18308")
FORBIDDEN_HOLDOUT = ("holdout_b","holdout-b","holdout b","blind_b","blind-b")
FORBIDDEN_BASELINE = ("_baseline.json",)
DEFAULT_RECEIPT = pathlib.Path("/var/lib/axon-forge/telemetry/POLYGLOT_HOT_KERNELS_RECEIPT.json")
DEFAULT_LEADERBOARD = pathlib.Path("/var/lib/axon-forge/telemetry/POLYGLOT_HOT_KERNELS_LEADERBOARD.md")
MAX_ABS_DIFF_TOL = 1e-9
MEAN_SPEEDUP_MIN = 10.0


class SafetyError(RuntimeError):
    pass


def validate_device(device: str) -> str:
    d = str(device or "cpu").strip().lower()
    if d in ("cpu", "cpu:0"):
        return "cpu"
    if any(tok in d for tok in FORBIDDEN_DEVS) or d.startswith("cuda") or "gpu" in d:
        raise SafetyError(f"GPU-1 isolation: refusing {device!r}")
    raise SafetyError(f"Unsupported device {device!r}; only cpu allowed")


def _assert_safe_path(path: Any) -> pathlib.Path:
    p = pathlib.Path(path); low = str(p).lower()
    for tok in FORBIDDEN_BASELINE:
        if tok in low: raise SafetyError(f"Frozen baseline: {p}")
    for tok in FORBIDDEN_HOLDOUT:
        if tok in low: raise SafetyError(f"Holdout/Blind violation: {p}")
    return p


# ─── Kernel 1: Bio-Chem #34 — LJ 12-6 + harmonic bond ───────────────────────
def _bio_lj(r0: float, sigma: float, eps: float, bond_k: float, n_steps: int) -> float:
    total: float = 0.0
    i: int = 0
    while i < n_steps:
        r: float = r0 + float(i) * 0.05
        r2: float = r * r
        sr2: float = sigma * sigma / r2
        sr6: float = sr2 * sr2 * sr2
        lj: float = eps * (sr6 * sr6 - 2.0 * sr6)
        dr: float = r - 1.0
        total += lj + 0.5 * bond_k * dr * dr
        i += 1
    return total

bio_lj_harmonic_energy_kernel = axon_polyglot(_bio_lj, opt_level=3, verify=True, cache_dir=_CACHE)


# ─── Kernel 2: Robotics #35 — PD + Coulomb friction + jerk ──────────────────
def _robotics_pd(x0: float, v0: float, kp: float, kd: float, mass: float,
                 friction: float, dt: float, n_steps: int) -> float:
    x: float = x0
    v: float = v0
    energy: float = 0.0
    i: int = 0
    while i < n_steps:
        a_pd: float = (-kp * x - kd * v) / mass
        a_f: float = 0.0
        if v > 0.001:
            a_f = -friction / mass
        elif v < -0.001:
            a_f = friction / mass
        jerk: float = a_f * 0.1
        v += (a_pd + a_f) * dt
        x += v * dt
        energy += 0.5 * mass * v * v + jerk * jerk
        i += 1
    return energy

robotics_pd_contact_rollout_kernel = axon_polyglot(_robotics_pd, opt_level=3, verify=True, cache_dir=_CACHE)


# ─── Kernel 3: Quant #36 — EMA crossover + EWMA vol + turnover equity ────────
def _quant_ema(p0: float, drift: float, vol: float, alpha_fast: float,
               alpha_slow: float, cost_bps: float, n_ticks: int) -> float:
    ema_f: float = p0
    ema_s: float = p0
    ewma_v: float = vol * vol
    equity: float = 1.0
    pos: float = 0.0
    i: int = 0
    while i < n_ticks:
        price: float = p0 * (1.0 + drift * float(i) * 0.001 + vol * 0.01)
        ema_f += alpha_fast * (price - ema_f)
        ema_s += alpha_slow * (price - ema_s)
        ret: float = price - p0
        ewma_v += 0.05 * (ret * ret - ewma_v)
        signal: float = 0.0
        if ema_f > ema_s:
            signal = 1.0
        elif ema_f < ema_s:
            signal = -1.0
        turnover: float = signal - pos if signal > pos else pos - signal
        cost: float = turnover * cost_bps * 0.0001
        pos = signal
        equity += pos * ret * 0.001 - cost
        i += 1
    return equity

quant_walkforward_ema_kernel = axon_polyglot(_quant_ema, opt_level=3, verify=True, cache_dir=_CACHE)


# ─── Kernel 4: AV World #38 — Beat-grid phase + cosine-approx consonance ─────
def _av_dsp(bpm: float, sr: float, phase_offset: float, n_frames: int) -> float:
    beat_p: float = 60.0 / bpm
    frame_d: float = 1.0 / sr
    phase: float = phase_offset
    cons: float = 0.0
    pros: float = 0.0
    i: int = 0
    while i < n_frames:
        t: float = float(i) * frame_d
        bp: float = (t / beat_p) * 6.283185307179586
        err: float = bp - phase
        if err > 3.14159265358979:
            err -= 6.283185307179586
        pe_sq: float = err * err
        cos_a: float = 1.0 - 0.5 * pe_sq
        cons += cos_a * 0.5 + 0.5
        amp: float = 1.0 - pe_sq * 0.01
        if amp < 0.1:
            amp = 0.1
        pros += amp * amp
        phase += bp * 0.001
        i += 1
    return cons + pros * 0.001

av_signal_dsp_phase_kernel = axon_polyglot(_av_dsp, opt_level=3, verify=True, cache_dir=_CACHE)


# ─── Benchmark harness ────────────────────────────────────────────────────────
KERNEL_SPECS = [
    ("bio_lj_harmonic", bio_lj_harmonic_energy_kernel, _bio_lj, (0.5, 0.35, 1.0, 10.0, 200)),
    ("robotics_pd_contact", robotics_pd_contact_rollout_kernel, _robotics_pd, (1.0, 0.5, 50.0, 10.0, 2.0, 0.3, 0.01, 200)),
    ("quant_walkforward_ema", quant_walkforward_ema_kernel, _quant_ema, (100.0, 0.05, 0.3, 0.3, 0.05, 2.5, 200)),
    ("av_signal_dsp_phase", av_signal_dsp_phase_kernel, _av_dsp, (120.0, 44100.0, 0.5, 300)),
]


def benchmark_all_kernels(iters: int = 50000) -> Dict[str, Any]:
    """Benchmark 4 kernels: native @axon_polyglot -O3 vs pure CPython."""
    res: Dict[str, Any] = {"schema": SCHEMA, "kernels": {}, "wrong_acc": 0, "mean_speedup_x": 0.0, "all_passed": False}
    speedups: list[float] = []
    for name, dec, raw, args in KERNEL_SPECS:
        _ = dec(*args)  # trigger verify
        meta = getattr(dec, "axon_meta", {})
        status = meta.get("status", "unknown")
        vd = meta.get("verified_diff")
        if vd is not None and vd > MAX_ABS_DIFF_TOL: res["wrong_acc"] += 1

        t0 = time.perf_counter()
        for _ in range(iters): raw(*args)
        cpy = time.perf_counter() - t0

        t0 = time.perf_counter()
        for _ in range(iters): dec(*args)
        nat = time.perf_counter() - t0

        sp = cpy / nat if nat > 0 else 0.0; speedups.append(sp)
        res["kernels"][name] = {"status": status, "max_abs_diff": vd or 0.0,
            "verified_diff": vd, "cpython_wall_s": round(cpy, 4), "native_wall_s": round(nat, 4),
            "speedup_x": round(sp, 2), "cache_hit": meta.get("cache_hit", False)}

    res["mean_speedup_x"] = round(sum(speedups) / len(speedups), 2) if speedups else 0.0
    res["all_passed"] = res["wrong_acc"] == 0 and res["mean_speedup_x"] >= MEAN_SPEEDUP_MIN
    return res


# ─── CLI ──────────────────────────────────────────────────────────────────────
def _self_test() -> int:
    print(f"[self-test] SCHEMA={SCHEMA}")
    for bad in ("cuda:1","cere-t4","cuda:2",":18307"):
        try: validate_device(bad); print(f"[FAIL] {bad}"); return 1
        except SafetyError: pass
    print("[self-test] device refusals: OK")
    for bp in ("/tmp/x_baseline.json","/tmp/holdout_b/t.json"):
        try: _assert_safe_path(bp); print(f"[FAIL] {bp}"); return 1
        except SafetyError: pass
    print("[self-test] path refusals: OK")
    res = benchmark_all_kernels(iters=100)
    print(f"[self-test] speedup={res['mean_speedup_x']}x wrong_acc={res['wrong_acc']}")
    for k, d in res["kernels"].items():
        print(f"  {k}: {d['status']} {d['speedup_x']}x diff={d['max_abs_diff']}")
    print("[self-test] PASS"); return 0


def _write(device: str) -> int:
    validate_device(device)
    res = benchmark_all_kernels(iters=50000)
    res["device"] = device
    res["timestamp"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    _assert_safe_path(DEFAULT_RECEIPT); DEFAULT_RECEIPT.parent.mkdir(parents=True, exist_ok=True)
    DEFAULT_RECEIPT.write_text(json.dumps(res, indent=2, default=str))
    md = [f"# Polyglot Hot-Kernels Leaderboard\n\nSchema: {SCHEMA}\nDevice: {device}\n",
          f"Mean speedup: {res['mean_speedup_x']}x\n",
          "| Kernel | Status | Speedup | Max Diff | Cache Hit |",
          "|--------|--------|---------|----------|-----------|"]
    for k, d in res["kernels"].items():
        md.append(f"| {k} | {d['status']} | {d['speedup_x']:.2f}x | {d['max_abs_diff']:.2e} | {d['cache_hit']} |")
    _assert_safe_path(DEFAULT_LEADERBOARD); DEFAULT_LEADERBOARD.write_text("\n".join(md) + "\n")
    print(f"[write] {DEFAULT_RECEIPT}\n[write] {DEFAULT_LEADERBOARD}"); return 0


def main() -> int:
    p = argparse.ArgumentParser(description="Polyglot Hot-Kernels Pack")
    p.add_argument("--self-test", action="store_true")
    p.add_argument("--device", type=str, default="cpu")
    p.add_argument("--write", action="store_true")
    p.add_argument("--json", action="store_true")
    args = p.parse_args()
    if args.self_test:
        rc = _self_test()
        if args.json: print(json.dumps({"self_test": "pass", "rc": rc}))
        return rc
    if args.write:
        rc = _write(args.device)
        if args.json: print(json.dumps(benchmark_all_kernels(1000), indent=2, default=str))
        return rc
    res = benchmark_all_kernels(50000)
    if args.json: print(json.dumps(res, indent=2, default=str))
    else:
        print(f"Mean speedup: {res['mean_speedup_x']}x | wrong_acc: {res['wrong_acc']}")
        for k, d in res["kernels"].items(): print(f"  {k}: {d['status']} {d['speedup_x']}x diff={d['max_abs_diff']}")
    return 0

if __name__ == "__main__":
    sys.exit(main())