#!/usr/bin/env python3
"""
Axon Ecosystem-Wide Pipeline Telemetry Span Ledger & Health/Performance Profiler.

Unifies end-to-end observability across EVERY component in the Axon RSI stack:
  - Loopgate (`trainloop` :3456 gateway + capture JSONL drift/rework)
  - MiCode (`micode-verify` Code Mode bridge & trajectory sink)
  - CERE (GPU 0 Inkling :18485, GPU 1 Qwen3.8 :18307 read-only, `evo` :18351 tunnel)
  - Forge Compiler & Primitives (`forge-intel` WASM/SIMD/superopt micro-bench)
  - Cortex Wave (route, KV-tree fork, prefill/decode, PRM abort, Tier-2 escalation)
  - MicroVM / Verify (`firecracker`, `jailer`, `/dev/kvm`, `WarmSnapshotPool`)
  - WeightLab (NVMe cache, warm daemon, cold-load vs train ms)
  - Axon Loop & Federation (`axon-loop` ledger invariants, `evo` peer health)

Outputs:
  - Append-only JSONL span ledger (`trace_id`, `component`, `stage`, `duration_ms`, `tokens`, `cache_hit`, `status`)
  - Automatic 80/20 Pareto bottleneck ranker (`analyze_bottlenecks`)
  - Live ecosystem health & speedup dashboard (`PIPELINE_HEALTH_REPORT.md` + JSON)
"""

from __future__ import annotations

import argparse
import json
import os
import socket
import subprocess
import sys
import threading
import time
import urllib.request
import uuid
from collections import defaultdict
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

HERE = Path(__file__).resolve().parent
AXON_ROOT = HERE.parent.parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import megabrain_harvest as mbh  # noqa: E402

DEFAULT_SPAN_LOG = Path("/var/lib/axon-forge/telemetry/pipeline_spans.jsonl")
DEFAULT_HEALTH_OUT = Path("/var/lib/axon-forge/telemetry")
DEFAULT_FORGE_INTEL = AXON_ROOT / "target" / "debug" / "forge-intel"
DEFAULT_AXON_LOOP = AXON_ROOT / "target" / "debug" / "axon-loop"


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


class PipelineSpanLedger:
    """Thread-safe JSONL span recorder uniting all Axon ecosystem stages under `trace_id`."""

    def __init__(self, path: Path = DEFAULT_SPAN_LOG) -> None:
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()

    def new_trace_id(self, prefix: str = "tr") -> str:
        return f"{prefix}-{uuid.uuid4().hex[:12]}"

    def record(
        self,
        trace_id: str,
        component: str,
        stage: str,
        duration_ms: float,
        tokens: int = 0,
        cache_hit: bool = False,
        status: str = "ok",
        meta: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        span = {
            "schema": "axon.pipeline.span/1",
            "ts_utc": utc_now(),
            "trace_id": trace_id,
            "component": component,
            "stage": stage,
            "duration_ms": round(float(duration_ms), 3),
            "tokens": int(tokens),
            "cache_hit": bool(cache_hit),
            "status": status,
            "meta": meta or {},
        }
        line = json.dumps(span, sort_keys=True) + "\n"
        with self._lock:
            with self.path.open("a", encoding="utf-8") as f:
                f.write(line)
        return span

    @contextmanager
    def span(
        self,
        trace_id: str,
        component: str,
        stage: str,
        meta: dict[str, Any] | None = None,
    ) -> Iterator[dict[str, Any]]:
        ctx: dict[str, Any] = {"tokens": 0, "cache_hit": False, "status": "ok", "meta": dict(meta or {})}
        t0 = time.perf_counter()
        try:
            yield ctx
        except Exception as exc:
            ctx["status"] = "error"
            ctx["meta"]["error"] = str(exc)[:200]
            raise
        finally:
            ms = (time.perf_counter() - t0) * 1000.0
            self.record(
                trace_id=trace_id,
                component=component,
                stage=stage,
                duration_ms=ms,
                tokens=int(ctx.get("tokens", 0)),
                cache_hit=bool(ctx.get("cache_hit", False)),
                status=str(ctx.get("status", "ok")),
                meta=ctx.get("meta"),
            )


def _percentile(vals: list[float], p: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    idx = min(len(s) - 1, max(0, int(round((len(s) - 1) * p))))
    return round(s[idx], 2)


def analyze_bottlenecks(span_log: Path = DEFAULT_SPAN_LOG, top_k: int = 10) -> dict[str, Any]:
    """Automatic 80/20 Pareto bottleneck ranker over the unified Pipeline Span Ledger."""
    if not span_log.is_file():
        return {"schema": "axon.pipeline.bottlenecks/1", "total_spans": 0, "total_wall_ms": 0.0, "ranked_stages": []}

    by_key: dict[tuple[str, str], list[float]] = defaultdict(list)
    toks_by_key: dict[tuple[str, str], int] = defaultdict(int)
    err_by_key: dict[tuple[str, str], int] = defaultdict(int)
    hits_by_key: dict[tuple[str, str], int] = defaultdict(int)
    total_spans = 0
    total_ms = 0.0

    with span_log.open("r", encoding="utf-8", errors="replace") as f:
        for line in f:
            s = line.strip()
            if not s:
                continue
            try:
                rec = json.loads(s)
            except json.JSONDecodeError:
                continue
            key = (str(rec.get("component", "?")), str(rec.get("stage", "?")))
            dur = float(rec.get("duration_ms", 0.0))
            by_key[key].append(dur)
            toks_by_key[key] += int(rec.get("tokens", 0))
            if rec.get("status") != "ok":
                err_by_key[key] += 1
            if rec.get("cache_hit"):
                hits_by_key[key] += 1
            total_spans += 1
            total_ms += dur

    rows = []
    for (comp, stg), durs in by_key.items():
        tot = sum(durs)
        share = (tot / total_ms * 100.0) if total_ms > 0 else 0.0
        rows.append(
            {
                "component": comp,
                "stage": stg,
                "calls": len(durs),
                "total_ms": round(tot, 2),
                "share_pct": round(share, 2),
                "p50_ms": _percentile(durs, 0.50),
                "p95_ms": _percentile(durs, 0.95),
                "tokens": toks_by_key[(comp, stg)],
                "cache_hit_pct": round((hits_by_key[(comp, stg)] / max(1, len(durs))) * 100.0, 1),
                "errors": err_by_key[(comp, stg)],
            }
        )
    rows.sort(key=lambda r: r["total_ms"], reverse=True)
    cum = 0.0
    pareto_80: list[str] = []
    for r in rows:
        if cum < 80.0:
            pareto_80.append(f"{r['component']}.{r['stage']} ({r['share_pct']}%)")
        cum += r["share_pct"]

    return {
        "schema": "axon.pipeline.bottlenecks/1",
        "total_spans": total_spans,
        "total_wall_ms": round(total_ms, 2),
        "pareto_80pct_drivers": pareto_80,
        "ranked_stages": rows[:top_k],
    }


def _probe_tcp(host: str, port: int, timeout_s: float = 1.5) -> tuple[bool, float]:
    t0 = time.perf_counter()
    try:
        with socket.create_connection((host, port), timeout=timeout_s):
            return True, round((time.perf_counter() - t0) * 1000.0, 2)
    except OSError:
        return False, round((time.perf_counter() - t0) * 1000.0, 2)


def _probe_http(url: str, headers: dict[str, str] | None = None, timeout_s: float = 3.0) -> dict[str, Any]:
    t0 = time.perf_counter()
    try:
        req = urllib.request.Request(url, headers=headers or {})
        with urllib.request.urlopen(req, timeout=timeout_s) as r:
            return {"ok": r.status == 200, "http": r.status, "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2)}
    except Exception as exc:
        return {"ok": False, "error": str(exc)[:120], "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2)}


def collect_ecosystem_health(
    span_log: Path = DEFAULT_SPAN_LOG,
    out_dir: Path = DEFAULT_HEALTH_OUT,
) -> dict[str, Any]:
    """Probe live health & latency across EVERY subsystem in the Axon ecosystem (strictly read-only)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    ledger = PipelineSpanLedger(span_log)
    tr = ledger.new_trace_id("health")

    # 1. GPU telemetry (nvidia-smi)
    gpus: list[dict[str, Any]] = []
    p_gpu = subprocess.run(
        ["nvidia-smi", "--query-gpu=index,name,utilization.gpu,memory.used,memory.total,temperature.gpu", "--format=csv,noheader,nounits"],
        capture_output=True,
        text=True,
        check=False,
    )
    if p_gpu.returncode == 0:
        for ln in p_gpu.stdout.strip().splitlines():
            parts = [x.strip() for x in ln.split(",")]
            if len(parts) >= 6:
                gpus.append(
                    {
                        "index": int(parts[0]),
                        "name": parts[1],
                        "util_pct": int(parts[2]),
                        "mem_used_mib": int(parts[3]),
                        "mem_total_mib": int(parts[4]),
                        "temp_c": int(parts[5]),
                    }
                )

    # 2. CERE endpoints (GPU 0 dev, GPU 1 prod read-only healthz, evo tunnel)
    tok_path = Path("/etc/cere-inkling-dev/client.token")
    hdr0 = {"Authorization": f"Bearer {tok_path.read_text().strip()}"} if tok_path.is_file() else {}
    with ledger.span(tr, "cere", "probe_gpu0_inkling") as s:
        cere_g0 = _probe_http("http://127.0.0.1:18485/v1/models", headers=hdr0)
        s["status"] = "ok" if cere_g0["ok"] else "degraded"
    with ledger.span(tr, "cere", "probe_gpu1_prod_healthz") as s:
        cere_g1 = _probe_http("http://127.0.0.1:18307/healthz")
        s["status"] = "ok" if cere_g1["ok"] else "degraded"
    evo_tcp, evo_ms = _probe_tcp("127.0.0.1", 18351)

    # 3. Loopgate (trainloop :3456 + live drift governor)
    lg_tcp, lg_ms = _probe_tcp("127.0.0.1", 3456)
    with ledger.span(tr, "loopgate", "drift_security_audit"):
        lg_drift = mbh.evaluate_live_drift_and_security(max_files=1, max_lines_per_file=1000)

    # 4. Forge Compiler micro-bench (`forge-intel`)
    forge_ok = False
    forge_ms = 0.0
    if DEFAULT_FORGE_INTEL.is_file():
        with ledger.span(tr, "forge_compiler", "exact_calculator_microbench") as s:
            t0 = time.perf_counter()
            tmp_in = out_dir / ".probe_calc.json"
            tmp_in.write_text('{"expression":"(19/7 + 31/11) * 5/3"}', encoding="utf-8")
            pr = subprocess.run(
                [str(DEFAULT_FORGE_INTEL), "primitive", "run", "forge.intel.exact_calculator@1", str(tmp_in)],
                capture_output=True,
                text=True,
                check=False,
            )
            forge_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            forge_ok = pr.returncode == 0
            s["status"] = "ok" if forge_ok else "error"

    # 5. MiCode Code Mode bridge & verifier presence
    micode_bridge = Path("/home/cklaus/projects/aicoding/micode/crates/micode-verify/src/code_mode_bridge.rs")
    micode_assembly = Path("/home/cklaus/projects/aicoding/micode/crates/micode/src/assembly.rs")
    micode_health = {
        "code_mode_bridge_present": micode_bridge.is_file(),
        "assembly_hook_wired": micode_assembly.is_file() and "run_code_mode_gate_and_record" in micode_assembly.read_text(encoding="utf-8", errors="ignore"),
    }

    # 6. MicroVM host readiness
    microvm_health = {
        "kvm_present": Path("/dev/kvm").exists(),
        "firecracker_present": Path("/usr/local/bin/firecracker").is_file(),
        "jailer_present": Path("/usr/local/bin/jailer").is_file(),
    }

    # 7. WeightLab NVMe cache & Warm Daemon (:18495)
    wl_daemon = _probe_http("http://127.0.0.1:18495/healthz", timeout_s=1.5)
    nvme_qwen = Path("/var/cache/axon-weightlab/Qwen3.5-4B@851bf6e8/config.json").is_file()
    weightlab_health = {
        "cuda_venv_present": Path("/home/cklaus/.venvs/weightlab-cuda/bin/python").is_file(),
        "nvme_base_model_cached": nvme_qwen,
        "warm_daemon_live": wl_daemon["ok"],
        "warm_daemon_latency_ms": wl_daemon["latency_ms"],
    }

    # 8. Axon Loop durable campaigns summary
    campaigns: dict[str, Any] = {}
    for cname, cdir in [
        ("gpumaster-overnight-g10", Path("/var/lib/axon-forge/campaigns/overnight-g10/loop_store")),
        ("gpumaster-hard-frontier-v1", Path("/var/lib/axon-forge/campaigns/hard-frontier-g2/loop_store")),
    ]:
        if cdir.is_dir() and DEFAULT_AXON_LOOP.is_file():
            pr = subprocess.run(
                [str(DEFAULT_AXON_LOOP), "--store", str(cdir), "cortex-loop", "archive", "--campaign", cname],
                capture_output=True,
                text=True,
                check=False,
            )
            if pr.returncode == 0:
                d = json.loads(pr.stdout)
                campaigns[cname] = {
                    "epoch": d.get("campaign_epoch"),
                    "generations": len(d.get("generations", [])),
                    "consolidations": len(d.get("consolidations", [])),
                    "federated_imports": len(d.get("federated_imports", [])),
                    "wrong_acc_zero": d.get("ratchet_summary", {}).get("monotonic_wrong_acc_zero"),
                }

    bottlenecks = analyze_bottlenecks(span_log)
    report = {
        "schema": "axon.ecosystem.health-perf/1",
        "ts_utc": utc_now(),
        "gpus": gpus,
        "components": {
            "cere_gpu0_inkling": cere_g0,
            "cere_gpu1_prod": cere_g1,
            "evo_tunnel_18351": {"tcp_listening": evo_tcp, "latency_ms": evo_ms},
            "loopgate_3456": {"tcp_listening": lg_tcp, "latency_ms": lg_ms, "drift": lg_drift},
            "forge_compiler": {"ok": forge_ok, "microbench_ms": forge_ms},
            "micode": micode_health,
            "microvm": microvm_health,
            "weightlab": weightlab_health,
            "axon_loop_campaigns": campaigns,
        },
        "bottlenecks": bottlenecks,
    }
    (out_dir / "pipeline_health.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    md_lines = [
        "# Axon Ecosystem Health & Pipeline Performance Report",
        "",
        f"- **Generated (UTC):** `{report['ts_utc']}`",
        f"- **Spans Analyzed:** `{bottlenecks['total_spans']}` (Total Stage Wall: `{bottlenecks['total_wall_ms']} ms`)",
        f"- **Top 80% Bottlenecks:** `{', '.join(bottlenecks.get('pareto_80pct_drivers', [])) or 'collecting...'}`",
        "",
        "## Component Health",
        f"- **CERE GPU 0 (`Inkling-2-Mini` :18485):** `{'OK' if cere_g0['ok'] else 'DOWN'}` ({cere_g0['latency_ms']} ms)",
        f"- **CERE GPU 1 (`prod-cere-t4` :18307):** `{'OK' if cere_g1['ok'] else 'DOWN'}` ({cere_g1['latency_ms']} ms)",
        f"- **Loopgate (`trainloop` :3456):** `{'OK' if lg_tcp else 'DOWN'}` | Tool Success: `{lg_drift['tool_success_bps']/100:.1f}%` | Security Violations: `{lg_drift['security_violations_count']}`",
        f"- **Forge Compiler (`forge-intel`):** `{'OK' if forge_ok else 'DOWN'}` ({forge_ms} ms micro-bench)",
        f"- **MiCode Hook:** bridge=`{micode_health['code_mode_bridge_present']}`, assembly=`{micode_health['assembly_hook_wired']}`",
        f"- **MicroVM (`firecracker`/`jailer`/`/dev/kvm`):** `{all(microvm_health.values())}`",
        f"- **WeightLab:** NVMe cached=`{nvme_qwen}`, Warm Daemon=`{wl_daemon['ok']}`",
        f"- **Evo Tunnel (:18351):** `{evo_tcp}`",
        "",
        "## Ranked Pipeline Stages",
        "| Component | Stage | Calls | Total ms | Share % | P50 ms | P95 ms | Tokens | Cache Hit % |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in bottlenecks.get("ranked_stages", []):
        md_lines.append(
            f"| {r['component']} | {r['stage']} | {r['calls']} | {r['total_ms']} | {r['share_pct']}% | "
            f"{r['p50_ms']} | {r['p95_ms']} | {r['tokens']} | {r['cache_hit_pct']}% |"
        )
    (out_dir / "PIPELINE_HEALTH_REPORT.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    return report


def main() -> int:
    ap = argparse.ArgumentParser(description="Axon Ecosystem Pipeline Telemetry & Health Monitor")
    ap.add_argument("--span-log", type=Path, default=DEFAULT_SPAN_LOG)
    ap.add_argument("--out", type=Path, default=DEFAULT_HEALTH_OUT)
    args = ap.parse_args()
    rep = collect_ecosystem_health(args.span_log, args.out)
    print(json.dumps(rep, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
