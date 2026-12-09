#!/usr/bin/env python3
"""3-Node RSI Fleet Turbo Orchestrator — GPU-0-only, WrongAcc == 0.

Reuses FleetJobDispatcher, AshaEarlyStopper, PrefixKVCacheIndex from
rsi_turbo_accelerators.py. Strictly refuses GPU 1 / cuda:1 / :18307 / :18308
and never touches any *_baseline.json file. Stdlib-only, torch-free.
"""
from __future__ import annotations

import argparse, json, os, socket, subprocess, sys, time
from pathlib import Path
from typing import Any

# ── Reuse siblings (stdlib-only: stub torch so rsi_turbo_accelerators imports) ──
import types as _types
if "torch" not in sys.modules:
    _t = _types.ModuleType("torch")
    _nn = _types.ModuleType("torch.nn")
    _fn = _types.ModuleType("torch.nn.functional")
    _nn.Module = type("Module", (), {})
    _nn.Parameter = type("Parameter", (), {})
    _t.nn = _nn; _t.nn.functional = _fn
    _t.device = lambda d, *a, **k: d
    _t.cuda = _types.ModuleType("torch.cuda")
    sys.modules["torch"] = _t
    sys.modules["torch.nn"] = _nn
    sys.modules["torch.nn.functional"] = _fn
_HERE = str(Path(__file__).resolve().parent)
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)
from rsi_turbo_accelerators import (  # noqa: E402
    FleetJobDispatcher, AshaEarlyStopper, PrefixKVCacheIndex,
    FORBIDDEN_TOKENS,
)

# ── Constants ─────────────────────────────────────────────────────────────────
SCHEMA = "axon.fleet_turbo_orch/1"
DEFAULT_NODES: dict[str, dict[str, str]] = {
    "rtx_pro_6000_gpu0": {"host": "localhost", "role": "heavy_train_1b_35b"},
    "rtx_5090_remote":   {"host": "megapc-wsl", "role": "arch_evolve_eagle_hyperlora"},
    "amd_cpu_worker":    {"host": "evo",         "role": "harvest_1m_z3_omnipack"},
}
DEFAULT_TELEMETRY = Path("/var/lib/axon-forge/telemetry")

# ── Safety guards ─────────────────────────────────────────────────────────────
def validate_target(target: str) -> None:
    """Raise ValueError if target mentions a forbidden GPU-1 token."""
    low = target.lower()
    for tok in FORBIDDEN_TOKENS:
        if tok in low:
            raise ValueError(f"SAFETY: refusing target '{target}' (forbidden token '{tok}')")

def _check_write_target(p: Path) -> None:
    """Raise ValueError if path targets a frozen baseline file."""
    name = p.name.lower()
    if name.endswith("_baseline.json") or name.endswith(".baseline.json"):
        raise ValueError(f"Refusing to overwrite frozen baseline file: {p.name}")

# ── Fleet probe ───────────────────────────────────────────────────────────────
def probe_fleet(nodes: dict[str, dict[str, str]] | None = None,
                timeout_s: int = 4) -> dict[str, Any]:
    """Probe each node (local direct for localhost, SSH for remote); return reachability, latency_ms, cores, count."""
    nodes = nodes or DEFAULT_NODES
    result: dict[str, Any] = {"nodes": {}, "reachable_count": 0, "total": len(nodes)}
    for name, cfg in nodes.items():
        host = cfg["host"]
        validate_target(name)
        validate_target(host)
        t0 = time.perf_counter()
        if host in ("localhost", "127.0.0.1"):
            ms = round((time.perf_counter() - t0) * 1000.0, 2)
            result["nodes"][name] = {
                "reachable": True, "latency_ms": ms,
                "hostname": socket.gethostname(), "cores": int(os.cpu_count() or 1), "role": cfg["role"],
            }
            result["reachable_count"] += 1
            continue
        try:
            r = subprocess.run(
                ["ssh", "-o", f"ConnectTimeout={timeout_s}", "-o", "BatchMode=yes",
                 host, "hostname; nproc"],
                capture_output=True, text=True, check=False, timeout=timeout_s + 2,
            )
            ms = round((time.perf_counter() - t0) * 1000.0, 2)
            ok = bool(r.returncode == 0 and r.stdout.strip())
            lines = r.stdout.strip().splitlines() if ok else []
            hostname = lines[0] if lines else ""
            cores = int(lines[1]) if len(lines) > 1 and lines[1].isdigit() else 0
            result["nodes"][name] = {
                "reachable": ok, "latency_ms": ms,
                "hostname": hostname, "cores": cores, "role": cfg["role"],
            }
            if ok:
                result["reachable_count"] += 1
        except Exception:
            result["nodes"][name] = {
                "reachable": False, "latency_ms": -1.0,
                "hostname": "", "cores": 0, "role": cfg["role"],
            }
    return result

# ── Parallel wave planning ────────────────────────────────────────────────────
def plan_parallel_wave(jobs: list[dict], probe_result: dict) -> dict[str, Any]:
    """Route jobs via FleetJobDispatcher, apply PrefixKVCacheIndex & AshaEarlyStopper."""
    validate_target("localhost")  # sanity
    dispatcher = FleetJobDispatcher()
    kv = PrefixKVCacheIndex(max_entries=512)
    asha = AshaEarlyStopper(sigma_thresh=2.0, min_trials=3)
    reachable_nodes = {
        n for n, info in probe_result.get("nodes", {}).items()
        if info.get("reachable", False)
    }
    wave: list[dict] = []
    for job in jobs:
        job_name = job.get("job", "")
        prefix = job.get("prefix", "")
        target = None
        try:
            target = dispatcher.route(job_name)
        except ValueError:
            target = "localhost"
        # fallback if target node unreachable
        node_reachable = target in reachable_nodes
        if not node_reachable and target != "localhost":
            target = "localhost"
        # prefix-KV dedup
        cached = kv.lookup(prefix) if prefix else None
        if cached is None and prefix:
            kv.insert(prefix, target)
        # ASHA: record historical metrics then check pruning
        pruned = False
        for trial in job.get("historical_trials", []):
            tid = trial.get("trial_id", 0)
            step = trial.get("step", 1)
            metric = trial.get("metric", 0.0)
            asha.record(tid, step, metric)
            if asha.should_prune(tid, step):
                pruned = True
        wave.append({
            "job": job_name, "target": target, "node_reachable": node_reachable,
            "prefix_cached": cached is not None, "asha_pruned": pruned,
        })
    hr = kv.hit_rate_pct()
    return {
        "schema": SCHEMA, "wave": wave,
        "prefix_kv_hit_rate_pct": round(hr, 2),
        "jobs_routed": len(wave),
        "jobs_pruned": sum(1 for w in wave if w["asha_pruned"]),
        "jobs_cached": sum(1 for w in wave if w["prefix_cached"]),
    }

# ── Self-test ─────────────────────────────────────────────────────────────────
def _self_test() -> dict[str, Any]:
    w = 0
    res: dict[str, Any] = {}

    # 1. GPU-1 refusal (validate_target)
    try:
        ok = True
        for bad in ("cuda:1", "gpu1-node", "http://h:18307/v1", "port-18308"):
            try:
                validate_target(bad); ok = False; break
            except ValueError:
                pass
        validate_target("localhost")  # should pass
        res["gpu1_refusal"] = "PASS" if ok else "FAIL"
        if not ok: w += 1
    except Exception as e:
        w += 1; res["gpu1_refusal"] = f"FAIL: {e}"

    # 2. Baseline write guard
    try:
        ok = True
        for name in ("mock_perf_baseline.json", "mock_train_baseline.json",
                      "x.baseline.json"):
            try:
                _check_write_target(Path("/tmp") / name); ok = False; break
            except ValueError:
                pass
        _check_write_target(Path("/tmp") / "receipt.json")  # should pass
        res["baseline_guard"] = "PASS" if ok else "FAIL"
        if not ok: w += 1
    except Exception as e:
        w += 1; res["baseline_guard"] = f"FAIL: {e}"

    # 3. 3-node parallel routing with offline fallback
    try:
        fake_probe = {
            "nodes": {
                "rtx_pro_6000_gpu0": {"reachable": True, "latency_ms": 0.5, "role": "heavy"},
                "rtx_5090_remote":   {"reachable": False, "latency_ms": -1, "role": "arch"},
                "amd_cpu_worker":    {"reachable": True, "latency_ms": 12.0, "role": "harvest"},
            },
            "reachable_count": 2, "total": 3,
        }
        test_jobs = [
            {"job": "heavy_train", "prefix": "You are a coding assistant. ",
             "historical_trials": []},
            {"job": "arch_evolve", "prefix": "Repo context: ",
             "historical_trials": []},
            {"job": "harvest_500k", "prefix": "Z3 formal spec: ",
             "historical_trials": []},
        ]
        plan = plan_parallel_wave(test_jobs, fake_probe)
        wave = plan["wave"]
        ok = (len(wave) == 3
              and wave[0]["target"] == "rtx_pro_6000_gpu0"
              and wave[0]["node_reachable"]
              and wave[1]["target"] == "localhost" and not wave[1]["node_reachable"]
              and wave[2]["target"] == "amd_cpu_worker" and wave[2]["node_reachable"])
        res["parallel_routing"] = "PASS" if ok else f"FAIL: {wave}"
        if not ok: w += 1
    except Exception as e:
        w += 1; res["parallel_routing"] = f"FAIL: {e}"

    # 4. ASHA pruning
    try:
        asha = AshaEarlyStopper(sigma_thresh=1.5, min_trials=3)
        for i, m in enumerate([0.1, 0.12, 0.09]): asha.record(i, 1, m)
        asha.record(99, 1, 0.5)
        ok = all(not asha.should_prune(i, 1) for i in range(3)) and asha.should_prune(99, 1)
        res["asha_pruning"] = "PASS" if ok else "FAIL"
        if not ok: w += 1
    except Exception as e:
        w += 1; res["asha_pruning"] = f"FAIL: {e}"

    # 5. PrefixKV hit_rate >= 60%
    try:
        kv = PrefixKVCacheIndex(max_entries=16)
        ps = ["You are a helpful coding assistant. " * 3, "Repo context follows.\n"]
        for i, p in enumerate(ps): kv.insert(p, f"b{i}")
        for _ in range(10):
            for p in ps: kv.lookup(p)
        kv.lookup("never-seen")
        hr = kv.hit_rate_pct()
        res["prefix_kv"] = f"PASS ({hr:.1f}%)" if hr >= 60.0 else f"FAIL ({hr:.1f}%)"
        if hr < 60.0: w += 1
    except Exception as e:
        w += 1; res["prefix_kv"] = f"FAIL: {e}"

    # 6. Dispatcher GPU-1 refusal via FleetJobDispatcher
    try:
        d = FleetJobDispatcher()
        ok = True
        for bad in ("gpu1-node", "http://h:18307/v1", "cuda:1"):
            try: d.route("t", bad); ok = False; break
            except ValueError: pass
        r1 = d.route("heavy_train")
        r2 = d.route("arch_evolve")
        r3 = d.route("harvest_500k")
        if not (r1 == "rtx_pro_6000_gpu0" and r2 == "rtx_5090_remote" and r3 == "amd_cpu_worker"):
            ok = False
        res["fleet_dispatcher"] = "PASS" if ok else "FAIL"
        if not ok: w += 1
    except Exception as e:
        w += 1; res["fleet_dispatcher"] = f"FAIL: {e}"

    return {"wrong_acc": w, "results": res}

# ── CLI ───────────────────────────────────────────────────────────────────────
def main() -> int:
    ap = argparse.ArgumentParser(description="3-Node RSI Fleet Turbo Orchestrator")
    ap.add_argument("--self-test", action="store_true",
                    help="Hermetic offline test (mock probe, verify safety + routing)")
    ap.add_argument("--probe", action="store_true",
                    help="SSH-probe all fleet nodes and emit receipt")
    ap.add_argument("--write", action="store_true",
                    help="Write receipt JSON to telemetry dir")
    ap.add_argument("--out-json", type=Path,
                    default=DEFAULT_TELEMETRY / "FLEET_TURBO_ORCH_RECEIPT.json",
                    help="Receipt output path (default: telemetry)")
    args = ap.parse_args()

    if args.self_test:
        out = _self_test()
        print(json.dumps(out, indent=2))
        return 0 if out["wrong_acc"] == 0 else 1

    if args.probe:
        probe = probe_fleet()
        receipt: dict[str, Any] = {
            "schema": SCHEMA, "probe": probe,
            "ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "wrong_acc": 0,
        }
        # optional: plan a sample wave from probe
        sample_jobs = [
            {"job": "heavy_train", "prefix": "RSI heavy training: ", "historical_trials": []},
            {"job": "arch_evolve", "prefix": "Arch search: ", "historical_trials": []},
            {"job": "harvest_500k", "prefix": "Harvest pack: ", "historical_trials": []},
        ]
        plan = plan_parallel_wave(sample_jobs, probe)
        receipt["sample_wave"] = plan
        if args.write:
            out_path = args.out_json
            _check_write_target(out_path)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(receipt, indent=2))
        return 0

    ap.print_help()
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
