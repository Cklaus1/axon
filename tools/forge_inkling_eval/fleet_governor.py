#!/usr/bin/env python3
"""
Pillar F — Multi-Node Fleet Economics, VRAM Coordination & Distributed Trace Waterfall (#46, #47, #48, #50).

  - #46 `Gpu0VramCoordinator`: Dynamically balances GPU 0 VRAM between live `cered` KV pool
    and persistent Warm WeightLab so training never OOMs or starves live inference concurrency
    (NEVER touches GPU 1 `prod-cere-t4`).
  - #47 `EvoPreemptibleSweepGuard`: Opportunistic daytime `evo` preemption guard strictly
    outside `07:25Z..09:55Z` with `<2s` graceful stop if interactive work requests `/tmp/cere-gpu.lock`.
  - #48 `compute_north_star_economics`: Computes `$/Verified Solve` by domain and `Pass@1 / kWh`
    from live GPU 0 power telemetry + Loopgate frontier spend + `axon-loop` verified solves.
  - #50 `DistributedTraceWaterfall`: Propagates `X-Axon-Trace-Id` across
    MiCode -> Loopgate -> CERE -> forge-intel -> axon-vm -> WeightLab -> axon-loop and renders
    the exact millisecond + token + dollar waterfall for any trace ID.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import uuid
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

DEFAULT_SPAN_LOG = Path("/var/lib/axon-forge/telemetry/pipeline_spans.jsonl")
DEFAULT_HEALTH_JSON = Path("/var/lib/axon-forge/telemetry/pipeline_health.json")
TRACE_HEADER_NAME = "X-Axon-Trace-Id"


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


# ── #46 Dynamic GPU 0 VRAM Coordinator ───────────────────────────────────────

def query_gpu0_telemetry() -> dict[str, Any]:
    """Read live GPU 0 memory, utilization, temp, and power draw (strictly read-only; GPU 0 only)."""
    proc = subprocess.run(
        [
            "nvidia-smi",
            "-i", "0",
            "--query-gpu=index,name,memory.used,memory.total,utilization.gpu,temperature.gpu,power.draw",
            "--format=csv,noheader,nounits",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0 or not proc.stdout.strip():
        return {"ok": False, "error": proc.stderr.strip() or "nvidia-smi unavailable"}
    parts = [x.strip() for x in proc.stdout.strip().splitlines()[0].split(",")]
    used = int(float(parts[2]))
    total = int(float(parts[3]))
    return {
        "ok": True,
        "index": int(parts[0]),
        "name": parts[1],
        "mem_used_mib": used,
        "mem_total_mib": total,
        "mem_free_mib": max(0, total - used),
        "util_pct": int(float(parts[4])),
        "temp_c": int(float(parts[5])),
        "power_watts": round(float(parts[6]), 2) if parts[6] not in ("N/A", "[N/A]", "") else 120.0,
    }


def plan_gpu0_vram_allocation(
    mem_used_mib: int,
    mem_total_mib: int,
    reserved_cered_floor_mib: int = 12288,
) -> dict[str, Any]:
    """
    Dynamically size Warm WeightLab batch/seq_len envelope from live GPU 0 VRAM headroom
    so offline training NEVER starves live `cered` inference concurrency.
    """
    free_mib = max(0, mem_total_mib - mem_used_mib)
    usable_mib = max(0, free_mib - reserved_cered_floor_mib)
    if usable_mib >= 32768:
        pressure = "low"
        allow = True
        max_seq = 2048
        micro_batch = 8
        concurrency = 4
    elif usable_mib >= 16384:
        pressure = "moderate"
        allow = True
        max_seq = 1024
        micro_batch = 4
        concurrency = 4
    elif usable_mib >= 6144:
        pressure = "high"
        allow = True
        max_seq = 512
        micro_batch = 2
        concurrency = 2
    else:
        pressure = "defer"
        allow = False
        max_seq = 0
        micro_batch = 0
        concurrency = 2
    return {
        "schema": "axon.fleet.gpu0-vram-plan/1",
        "mem_used_mib": mem_used_mib,
        "mem_total_mib": mem_total_mib,
        "mem_free_mib": free_mib,
        "reserved_cered_floor_mib": reserved_cered_floor_mib,
        "usable_weightlab_mib": usable_mib,
        "pressure_level": pressure,
        "allow_weightlab_train": allow,
        "recommended_max_seq_len": max_seq,
        "recommended_micro_batch": micro_batch,
        "recommended_cered_concurrency": concurrency,
    }


# ── #47 Opportunistic Daytime `evo` Preemptible Sweep Guard ──────────────────

def evaluate_evo_preemptible_window(
    now_utc: datetime | None = None,
    lock_contended: bool = False,
    preempt_flag_exists: bool = False,
) -> dict[str, Any]:
    """
    Strictly enforces the `09:55Z..07:25Z` safe window on `evo` and immediately yields
    (`<2s` graceful stop) if an interactive workload requests `/tmp/cere-gpu.lock`.
    """
    now = now_utc or datetime.now(timezone.utc)
    mins = now.hour * 60 + now.minute
    in_blackout = (7 * 60 + 25) <= mins < (9 * 60 + 55)
    if in_blackout:
        return {
            "allowed": False,
            "action": "defer_judge_blackout",
            "graceful_stop_budget_s": 0,
            "reason": "Inside evo judge failover blackout (07:25Z..09:55Z)",
        }
    if lock_contended or preempt_flag_exists:
        return {
            "allowed": False,
            "action": "preempt_graceful_stop",
            "graceful_stop_budget_s": 2,
            "reason": "Interactive workload claimed /tmp/cere-gpu.lock or preempt sentinel present",
        }
    return {
        "allowed": True,
        "action": "run_opportunistic_sweep",
        "graceful_stop_budget_s": 2,
        "reason": "Outside judge blackout and evo GPU lock is uncontended",
    }


# ── #48 North-Star Economics Metrics (`$/Verified Solve` & `Pass@1 / kWh`) ───

def compute_north_star_economics(
    span_log: Path = DEFAULT_SPAN_LOG,
    health_json: Path = DEFAULT_HEALTH_JSON,
    electricity_usd_per_kwh: float = 0.14,
) -> dict[str, Any]:
    """
    Compute North-Star RSI economics across domains:
      - Local GPU 0 energy (`kWh`) and `$/Verified Solve` (vs. Loopgate paid frontier `$/turn`).
      - `Pass@1 / kWh` (intelligence efficiency per kilowatt-hour).
      - Domain-segmented verified solves & token efficiency (`coding`, `math`, `systems`, `cybersecurity`, `agentic_loopgate`).
    """
    gpu0 = query_gpu0_telemetry()
    watts = float(gpu0.get("power_watts", 180.0)) if gpu0.get("ok") else 180.0
    # Conservative active inference average wattage floor (RTX PRO 6000 Max-Q ~220W under load)
    active_watts = max(180.0, watts)

    inf_ms_total = 0.0
    inf_calls = 0
    inf_passes = 0
    inf_tokens = 0
    domain_stats: dict[str, dict[str, float]] = defaultdict(lambda: {"calls": 0, "passes": 0, "wall_ms": 0.0, "tokens": 0})

    if span_log.is_file():
        for line in span_log.read_text(encoding="utf-8", errors="replace").splitlines():
            if not line.strip():
                continue
            try:
                sp = json.loads(line)
            except json.JSONDecodeError:
                continue
            if sp.get("component") == "cere" and sp.get("stage") == "wave_infer_gpu0":
                ms = float(sp.get("duration_ms", 0.0))
                tok = int(sp.get("tokens", 0))
                ok = sp.get("status") == "ok"
                tid = str(sp.get("meta", {}).get("task_id", "")).lower()
                if any(k in tid for k in ("raft", "mvcc", "lockfree", "cron", "semver", "cidr")):
                    dom = "systems"
                elif any(k in tid for k in ("sat", "cdcl", "math", "exact", "coin", "dijkstra")):
                    dom = "math"
                elif any(k in tid for k in ("sec", "vuln", "auth", "crypto")):
                    dom = "cybersecurity"
                else:
                    dom = "coding"
                inf_ms_total += ms
                inf_calls += 1
                inf_passes += int(ok)
                inf_tokens += tok
                domain_stats[dom]["calls"] += 1
                domain_stats[dom]["passes"] += int(ok)
                domain_stats[dom]["wall_ms"] += ms
                domain_stats[dom]["tokens"] += tok

    gpu_hours = (inf_ms_total / 1000.0) / 3600.0
    kwh = (active_watts * gpu_hours) / 1000.0
    local_energy_usd = kwh * electricity_usd_per_kwh
    pass_rate = (inf_passes / inf_calls) if inf_calls else 0.0
    local_usd_per_solve = (local_energy_usd / inf_passes) if inf_passes > 0 else 0.0
    pass_at_1_per_kwh = ((pass_rate * 100.0) / kwh) if kwh > 1e-6 else 0.0

    # Compare against live Loopgate frontier cost per turn from latest health report
    frontier_usd_per_turn = 0.28
    est_daily_frontier_usd = 0.0
    if health_json.is_file():
        try:
            hd = json.loads(health_json.read_text(encoding="utf-8"))
            cm = hd.get("components", {}).get("loopgate_3456", {}).get("daily_cost_mix", {})
            est_daily_frontier_usd = float(cm.get("est_daily_frontier_usd", 0.0))
            ft = int(cm.get("frontier_turns", 0))
            if ft > 0 and est_daily_frontier_usd > 0:
                frontier_usd_per_turn = est_daily_frontier_usd / ft
        except Exception:
            pass

    by_domain: dict[str, Any] = {}
    for dom, st in sorted(domain_stats.items()):
        d_kwh = (active_watts * ((st["wall_ms"] / 1000.0) / 3600.0)) / 1000.0
        d_usd = d_kwh * electricity_usd_per_kwh
        by_domain[dom] = {
            "calls": int(st["calls"]),
            "verified_solves": int(st["passes"]),
            "pass_rate_pct": round((st["passes"] / max(1, st["calls"])) * 100.0, 1),
            "kwh": round(d_kwh, 5),
            "usd_per_verified_solve": round(d_usd / st["passes"], 6) if st["passes"] > 0 else None,
            "tokens_per_solve": int(st["tokens"] // st["passes"]) if st["passes"] > 0 else int(st["tokens"]),
        }

    return {
        "schema": "axon.fleet.north-star-economics/1",
        "ts_utc": utc_now(),
        "gpu0_active_watts_assumed": round(active_watts, 1),
        "local_gpu_hours": round(gpu_hours, 4),
        "local_kwh": round(kwh, 5),
        "local_energy_usd": round(local_energy_usd, 5),
        "verified_solves": inf_passes,
        "total_eval_calls": inf_calls,
        "overall_pass_rate_pct": round(pass_rate * 100.0, 1),
        "local_usd_per_verified_solve": round(local_usd_per_solve, 6),
        "frontier_usd_per_turn": round(frontier_usd_per_turn, 4),
        "local_vs_frontier_cost_ratio_x": round(frontier_usd_per_turn / max(1e-6, local_usd_per_solve), 1) if local_usd_per_solve > 0 else 0.0,
        "pass_pct_per_kwh": round(pass_at_1_per_kwh, 1),
        "est_daily_frontier_usd": round(est_daily_frontier_usd, 2),
        "by_domain": by_domain,
    }


# ── #50 End-to-End `X-Axon-Trace-Id` Distributed Waterfall ───────────────────

def make_trace_headers(trace_id: str | None = None, parent_span: str | None = None) -> dict[str, str]:
    """Build standard propagation headers for MiCode -> Loopgate -> CERE -> forge-intel -> axon-vm -> WeightLab -> axon-loop."""
    tid = trace_id or f"axon-{uuid.uuid4().hex[:12]}"
    hdrs = {TRACE_HEADER_NAME: tid}
    if parent_span:
        hdrs["X-Axon-Parent-Span"] = parent_span
    return hdrs


def render_trace_waterfall(
    trace_id: str | None = None,
    span_log: Path = DEFAULT_SPAN_LOG,
) -> dict[str, Any]:
    """Reconstruct exact millisecond + token + estimated USD waterfall for any trace_id (or latest)."""
    if not span_log.is_file():
        return {"error": f"span log not found: {span_log}"}
    all_spans: list[dict[str, Any]] = []
    for ln in span_log.read_text(encoding="utf-8", errors="replace").splitlines():
        if not ln.strip():
            continue
        try:
            all_spans.append(json.loads(ln))
        except json.JSONDecodeError:
            continue
    if not all_spans:
        return {"error": "span log empty"}

    if not trace_id or trace_id == "latest":
        # Pick the most recent multi-span trace if available, else the latest span's trace_id
        counts: dict[str, int] = defaultdict(int)
        for s in all_spans:
            counts[str(s.get("trace_id", ""))] += 1
        multi = [s.get("trace_id") for s in reversed(all_spans) if counts[str(s.get("trace_id", ""))] >= 2]
        trace_id = str(multi[0] if multi else all_spans[-1].get("trace_id"))

    matched = [s for s in all_spans if s.get("trace_id") == trace_id]
    total_ms = sum(float(s.get("duration_ms", 0.0)) for s in matched)
    total_tokens = sum(int(s.get("tokens", 0)) for s in matched)
    # Local GPU 0 energy cost @ 220W, $0.14/kWh (~$0.00000855/s)
    est_local_usd = (total_ms / 1000.0) * (220.0 / 3_600_000.0) * 0.14

    stages = []
    ascii_lines = [f"Trace Waterfall: {trace_id} | total={total_ms:.2f} ms | tokens={total_tokens} | est_usd=${est_local_usd:.6f}"]
    for s in matched:
        dur = float(s.get("duration_ms", 0.0))
        pct = (dur / total_ms * 100.0) if total_ms > 0 else 0.0
        bar = "#" * max(1, int(round(pct / 4.0)))
        stages.append(
            {
                "component": s.get("component"),
                "stage": s.get("stage"),
                "duration_ms": round(dur, 2),
                "share_pct": round(pct, 1),
                "tokens": int(s.get("tokens", 0)),
                "cache_hit": bool(s.get("cache_hit", False)),
                "status": s.get("status"),
            }
        )
        ascii_lines.append(
            f"  {str(s.get('component')):<15} {str(s.get('stage')):<28} {dur:>9.2f} ms ({pct:>5.1f}%) |{bar:<25}| tok={s.get('tokens', 0)} [{s.get('status')}]"
        )

    return {
        "schema": "axon.trace.waterfall/1",
        "trace_id": trace_id,
        "span_count": len(matched),
        "total_ms": round(total_ms, 2),
        "total_tokens": total_tokens,
        "est_local_usd": round(est_local_usd, 6),
        "stages": stages,
        "ascii": "\n".join(ascii_lines),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Axon Fleet Governor, Economics & Trace Waterfall")
    ap.add_argument("--vram-plan", action="store_true")
    ap.add_argument("--economics", action="store_true")
    ap.add_argument("--waterfall", default=None, help="Trace ID (or 'latest')")
    ap.add_argument("--all", action="store_true")
    args = ap.parse_args()

    out: dict[str, Any] = {}
    if args.vram_plan or args.all:
        g0 = query_gpu0_telemetry()
        out["gpu0_vram_plan"] = (
            plan_gpu0_vram_allocation(g0["mem_used_mib"], g0["mem_total_mib"]) if g0.get("ok") else g0
        )
    if args.economics or args.all:
        out["north_star_economics"] = compute_north_star_economics()
    if args.waterfall is not None or args.all:
        wf = render_trace_waterfall(args.waterfall or "latest")
        out["waterfall"] = wf
        if "ascii" in wf and not args.all:
            print(wf["ascii"])
            return 0
    if not out:
        out["gpu0_vram_plan"] = query_gpu0_telemetry()
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
