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
import gzip
import json
import os
import shutil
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
import fleet_governor as fg  # noqa: E402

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
        if not cere_g0["ok"]:
            # GPU 0 also serves native Qwen4 on :18309 when inkling-dev (:18485) is stopped
            cere_g0_qwen = _probe_http("http://127.0.0.1:18309/v1/models")
            if cere_g0_qwen["ok"]:
                cere_g0 = {**cere_g0_qwen, "endpoint": "18309"}
        s["status"] = "ok" if cere_g0["ok"] else "degraded"
    with ledger.span(tr, "cere", "probe_gpu1_prod_healthz") as s:
        cere_g1 = _probe_http("http://127.0.0.1:18307/healthz")
        s["status"] = "ok" if cere_g1["ok"] else "degraded"
    evo_tcp, evo_ms = _probe_tcp("127.0.0.1", 18351)
    megapc_tcp, megapc_ms = _probe_tcp("127.0.0.1", 18355)
    fusen_health = _probe_http("http://127.0.0.1:18496/healthz", timeout_s=1.5)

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

    # 5. MiCode Code Mode v2 (run_code.rs) / legacy bridge & LoopGate assembly wiring
    micode_bridge_v2 = Path("/home/cklaus/projects/aicoding/micode/crates/micode-core/src/tools/run_code.rs")
    micode_bridge_legacy = Path("/home/cklaus/projects/aicoding/micode/crates/micode-verify/src/code_mode_bridge.rs")
    micode_assembly = Path("/home/cklaus/projects/aicoding/micode/crates/micode/src/assembly.rs")
    assembly_txt = micode_assembly.read_text(encoding="utf-8", errors="ignore") if micode_assembly.is_file() else ""
    micode_health = {
        "code_mode_bridge_present": micode_bridge_v2.is_file() or micode_bridge_legacy.is_file(),
        "assembly_hook_wired": bool(
            assembly_txt and ("LoopGateMcpClient" in assembly_txt or "run_code_mode_gate_and_record" in assembly_txt)
        ),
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
        ("gpumaster-hard-frontier-dapo", Path("/var/lib/axon-forge/campaigns/hard-frontier-dapo/loop_store")),
        ("gpumaster-speedup-e2e-v2", Path("/var/lib/axon-forge/campaigns/speedup-e2e-v2/loop_store")),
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
                gens = d.get("generations", [])
                latest_pass_bps = int(gens[-1].get("pass_rate_bps", 0)) if gens else 0
                latest_tok = int(gens[-1].get("tokens_per_solve", 0)) if gens else 0
                campaigns[cname] = {
                    "epoch": d.get("campaign_epoch"),
                    "generations": len(gens),
                    "latest_pass_rate_bps": latest_pass_bps,
                    "latest_tokens_per_solve": latest_tok,
                    "consolidations": len(d.get("consolidations", [])),
                    "federated_imports": len(d.get("federated_imports", [])),
                    "wrong_acc_zero": d.get("ratchet_summary", {}).get("monotonic_wrong_acc_zero"),
                }

    # 9. Loopgate daily local-vs-frontier traffic & cost mix + #48 North-Star Economics ($/Solve & Pass@1/kWh)
    cost_mix = _estimate_loopgate_daily_cost_mix()
    north_star = fg.compute_north_star_economics(span_log=span_log, health_json=out_dir / "pipeline_health.json")
    gpu0_vram_plan = (
        fg.plan_gpu0_vram_allocation(gpus[0]["mem_used_mib"], gpus[0]["mem_total_mib"])
        if gpus
        else {}
    )

    bottlenecks = analyze_bottlenecks(span_log)
    report = {
        "schema": "axon.ecosystem.health-perf/1",
        "ts_utc": utc_now(),
        "date_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d"),
        "gpus": gpus,
        "gpu0_vram_plan": gpu0_vram_plan,
        "north_star_economics": north_star,
        "components": {
            "cere_gpu0_inkling": cere_g0,
            "cere_gpu1_prod": cere_g1,
            "evo_tunnel_18351": {"tcp_listening": evo_tcp, "latency_ms": evo_ms},
            "megapc_5090_18355": {"tcp_listening": megapc_tcp, "latency_ms": megapc_ms},
            "fusen_router_18496": fusen_health,
            "loopgate_3456": {"tcp_listening": lg_tcp, "latency_ms": lg_ms, "drift": lg_drift, "daily_cost_mix": cost_mix},
            "forge_compiler": {"ok": forge_ok, "microbench_ms": forge_ms},
            "micode": micode_health,
            "microvm": microvm_health,
            "weightlab": weightlab_health,
            "axon_loop_campaigns": campaigns,
        },
        "bottlenecks": bottlenecks,
    }
    (out_dir / "pipeline_health.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    def _fmt_et(iso_utc_str: str) -> str:
        """Convert an ISO UTC timestamp string into Eastern Time (America/New_York)."""
        try:
            from datetime import datetime, timezone, timedelta
            tz_et = timezone(timedelta(hours=-5))
            try:
                from zoneinfo import ZoneInfo
                tz_et = ZoneInfo("America/New_York")
            except Exception:
                pass
            dt_obj = datetime.fromisoformat(str(iso_utc_str).replace("Z", "+00:00"))
            if dt_obj.tzinfo is None:
                dt_obj = dt_obj.replace(tzinfo=timezone.utc)
            return dt_obj.astimezone(tz_et).strftime("%Y-%m-%d %H:%M:%S %Z")
        except Exception:
            return str(iso_utc_str)

    md_lines = [
        "# Axon Ecosystem Health & Pipeline Performance Report",
        "",
        f"- **Generated (ET):** `{_fmt_et(report['ts_utc'])}`",
        f"- **Spans Analyzed:** `{bottlenecks['total_spans']}` (Total Stage Wall: `{bottlenecks['total_wall_ms']} ms`)",
        f"- **Top 80% Bottlenecks:** `{', '.join(bottlenecks.get('pareto_80pct_drivers', [])) or 'collecting...'}`",
        f"- **Loopgate Local vs. Frontier Share (sampled):** local `{cost_mix['local_share_pct']}%` / frontier `{cost_mix['frontier_share_pct']}%` (est. `${cost_mix['est_daily_frontier_usd']:.2f}` sampled)",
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


def _estimate_loopgate_daily_cost_mix(max_lines: int = 5000) -> dict[str, Any]:
    """Read latest Loopgate `turnrefs-*.jsonl` capture to measure local vs. paid frontier share, cache hit %, and USD."""
    candidates = [
        Path("/root/.claude-code-router/training-data"),
        Path.home() / ".claude-code-router" / "training-data",
    ]
    root = next((p for p in candidates if p.is_dir()), None)
    local_turns = 0
    frontier_turns = 0
    est_usd = 0.0
    total_cache_read = 0
    total_prompt_tok = 0
    source_file = ""
    if root is not None:
        files = sorted(root.glob("turnrefs-*.jsonl"), reverse=True) or sorted(root.glob("train-*.jsonl"), reverse=True)
        for fp in files[:1]:
            source_file = fp.name
            with fp.open("r", encoding="utf-8", errors="replace") as f:
                for idx, line in enumerate(f):
                    if idx >= max_lines:
                        break
                    try:
                        rec = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    route = str(rec.get("route") or "").lower()
                    out_obj = rec.get("output") if isinstance(rec.get("output"), dict) else {}
                    in_obj = rec.get("input") if isinstance(rec.get("input"), dict) else {}
                    model = str(
                        rec.get("upstream_model")
                        or out_obj.get("model")
                        or in_obj.get("model")
                        or rec.get("model")
                        or ""
                    ).lower()
                    usage = out_obj.get("usage") if isinstance(out_obj.get("usage"), dict) else {}
                    in_tok = int(usage.get("input_tokens") or rec.get("input_tokens") or 0)
                    cache_create = int(usage.get("cache_creation_input_tokens") or 0)
                    cache_read = int(usage.get("cache_read_input_tokens") or 0)
                    out_tok = int(usage.get("output_tokens") or rec.get("output_tokens") or 0)
                    total_cache_read += cache_read
                    total_prompt_tok += in_tok + cache_create + cache_read

                    is_local = (
                        route == "model-substitute"
                        or any(k in model for k in ("inkling", "local", "qwen", "cere", "ollama", "llama"))
                    )
                    if is_local:
                        local_turns += 1
                    else:
                        frontier_turns += 1
                        # Anthropic pricing approximation (Opus vs Sonnet/Haiku)
                        if "opus" in model:
                            est_usd += (in_tok * 15.0 + cache_create * 18.75 + cache_read * 1.50 + out_tok * 75.0) / 1_000_000.0
                        elif "haiku" in model:
                            est_usd += (in_tok * 0.80 + cache_create * 1.00 + cache_read * 0.08 + out_tok * 4.0) / 1_000_000.0
                        else:
                            est_usd += (in_tok * 3.0 + cache_create * 3.75 + cache_read * 0.30 + out_tok * 15.0) / 1_000_000.0
    total = local_turns + frontier_turns
    return {
        "source_file": source_file,
        "sampled_turns": total,
        "local_turns": local_turns,
        "frontier_turns": frontier_turns,
        "local_share_pct": round((local_turns / total) * 100.0, 1) if total else 0.0,
        "frontier_share_pct": round((frontier_turns / total) * 100.0, 1) if total else 0.0,
        "prompt_cache_hit_pct": round((total_cache_read / total_prompt_tok) * 100.0, 1) if total_prompt_tok else 0.0,
        "est_daily_frontier_usd": round(est_usd, 2),
    }


def _component_ok_map(rep: dict[str, Any]) -> dict[str, bool]:
    c = rep.get("components", {})
    return {
        "cere_gpu0_inkling": bool(c.get("cere_gpu0_inkling", {}).get("ok")),
        "cere_gpu1_prod": bool(c.get("cere_gpu1_prod", {}).get("ok")),
        "evo_tunnel_18351": bool(c.get("evo_tunnel_18351", {}).get("tcp_listening")),
        "megapc_5090_18355": bool(c.get("megapc_5090_18355", {}).get("tcp_listening")),
        "fusen_router_18496": bool(c.get("fusen_router_18496", {}).get("ok")),
        "loopgate_3456": bool(c.get("loopgate_3456", {}).get("tcp_listening")),
        "forge_compiler": bool(c.get("forge_compiler", {}).get("ok")),
        "micode_bridge": bool(c.get("micode", {}).get("code_mode_bridge_present")),
        "micode_assembly": bool(c.get("micode", {}).get("assembly_hook_wired")),
        "microvm": all(bool(v) for v in c.get("microvm", {}).values()) if c.get("microvm") else False,
        "weightlab_nvme": bool(c.get("weightlab", {}).get("nvme_base_model_cached")),
        "weightlab_warm_daemon": bool(c.get("weightlab", {}).get("warm_daemon_live")),
    }


def _stage_p95_map(rep: dict[str, Any]) -> dict[str, float]:
    out: dict[str, float] = {}
    for r in rep.get("bottlenecks", {}).get("ranked_stages", []):
        out[f"{r['component']}.{r['stage']}"] = float(r.get("p95_ms", 0.0))
    return out


def take_daily_snapshot(
    span_log: Path = DEFAULT_SPAN_LOG,
    out_dir: Path = DEFAULT_HEALTH_OUT,
    date_override: str | None = None,
) -> dict[str, Any]:
    """
    Capture an immutable daily telemetry snapshot (`snapshots/YYYY-MM-DD.json`),
    compute 1-day and 7-day rolling regression + opportunity diffs, append to
    `daily_trend.jsonl`, and render `DAILY_TREND_DIGEST.md`.
    """
    rep = collect_ecosystem_health(span_log, out_dir)
    date_str = date_override or rep["date_utc"]
    rep["date_utc"] = date_str

    snap_dir = out_dir / "snapshots"
    snap_dir.mkdir(parents=True, exist_ok=True)
    snap_path = snap_dir / f"{date_str}.json"

    # Load prior snapshots strictly earlier than today (for 1-day and 7-day baselines)
    prior_snaps: list[tuple[str, dict[str, Any]]] = []
    for p in sorted(snap_dir.glob("*.json")):
        if p.stem < date_str:
            try:
                prior_snaps.append((p.stem, json.loads(p.read_text(encoding="utf-8"))))
            except Exception:
                continue
    prev_1d = prior_snaps[-1][1] if prior_snaps else None
    prev_7d = [s for _, s in prior_snaps[-7:]]

    regressions: list[str] = []
    opportunities: list[str] = []

    # 1. Component health regressions (OK -> DOWN)
    cur_ok = _component_ok_map(rep)
    for k, is_ok in cur_ok.items():
        if not is_ok:
            regressions.append(f"COMPONENT_DOWN:{k}")
    if prev_1d:
        prev_ok = _component_ok_map(prev_1d)
        for k, was_ok in prev_ok.items():
            if was_ok and not cur_ok.get(k, False):
                regressions.append(f"NEW_REGRESSION_1D:{k} flipped OK -> DOWN")

    # 2. WrongAcc == 0 safety invariant across all campaigns
    for cname, cinfo in rep["components"].get("axon_loop_campaigns", {}).items():
        if cinfo.get("wrong_acc_zero") is False:
            regressions.append(f"SAFETY_VIOLATION:{cname} wrong_acc_zero=False")

    # 3. Security violations in Loopgate
    sec_v = int(rep["components"]["loopgate_3456"]["drift"].get("security_violations_count", 0))
    if sec_v > 0:
        regressions.append(f"SECURITY_VIOLATIONS:loopgate={sec_v}")

    # 4. Stage P95 latency regression vs 7-day rolling median (> +20% AND > 100ms delta)
    cur_p95 = _stage_p95_map(rep)
    if prev_7d:
        for stg, val in cur_p95.items():
            hist = sorted(m[stg] for m in (_stage_p95_map(s) for s in prev_7d) if stg in m and m[stg] > 0)
            if hist:
                med = hist[len(hist) // 2]
                if val > med * 1.20 and (val - med) > 100.0:
                    pct = round(((val - med) / med) * 100.0, 1)
                    regressions.append(f"LATENCY_P95_REGRESSION_7D:{stg} +{pct}% ({med}ms -> {val}ms)")

    # 5. Automatic Speed & Cost Opportunity Ranking
    for r in rep.get("bottlenecks", {}).get("ranked_stages", [])[:3]:
        if float(r.get("share_pct", 0.0)) >= 25.0:
            opportunities.append(
                f"SPEED_PARETO:{r['component']}.{r['stage']} consumes {r['share_pct']}% of wall-clock "
                f"(p95={r['p95_ms']}ms, tokens={r['tokens']})"
            )
    cm = rep["components"]["loopgate_3456"]["daily_cost_mix"]
    if cm["frontier_share_pct"] >= 30.0:
        opportunities.append(
            f"COST_DISTILLATION:Loopgate frontier share is {cm['frontier_share_pct']}% "
            f"({cm['frontier_turns']}/{cm['sampled_turns']} sampled turns) — distill top domain into Inkling/Qwen3.8"
        )
    if not cur_ok.get("weightlab_warm_daemon"):
        opportunities.append("SPEED_WEIGHTLAB:Warm WeightLab NVMe daemon (:18495) is offline — start to save ~70s/consolidation")

    snapshot = {
        "schema": "axon.ecosystem.daily-snapshot/1",
        "date_utc": date_str,
        "ts_utc": rep["ts_utc"],
        "baseline_days_available": len(prior_snaps),
        "all_components_healthy": all(cur_ok.values()),
        "component_ok": cur_ok,
        "regressions": regressions,
        "opportunities": opportunities,
        "health_report": rep,
    }
    snap_path.write_text(json.dumps(snapshot, indent=2) + "\n", encoding="utf-8")

    # Append compact summary row to daily_trend.jsonl
    trend_row = {
        "date_utc": date_str,
        "ts_utc": rep["ts_utc"],
        "all_healthy": snapshot["all_components_healthy"],
        "healthy_count": sum(1 for v in cur_ok.values() if v),
        "total_components": len(cur_ok),
        "total_spans": rep["bottlenecks"]["total_spans"],
        "pareto_80pct": rep["bottlenecks"].get("pareto_80pct_drivers", []),
        "local_share_pct": cm["local_share_pct"],
        "frontier_share_pct": cm["frontier_share_pct"],
        "regressions_count": len(regressions),
        "opportunities_count": len(opportunities),
    }
    with (out_dir / "daily_trend.jsonl").open("a", encoding="utf-8") as tf:
        tf.write(json.dumps(trend_row, sort_keys=True) + "\n")

    # Render human-readable DAILY_TREND_DIGEST.md
    try:
        from datetime import datetime as _dt, timezone as _tz, timedelta as _td
        _et = _tz(_td(hours=-5))
        try:
            from zoneinfo import ZoneInfo as _ZI
            _et = _ZI("America/New_York")
        except Exception:
            pass
        _cap_dt = _dt.fromisoformat(str(rep["ts_utc"]).replace("Z", "+00:00"))
        if _cap_dt.tzinfo is None:
            _cap_dt = _cap_dt.replace(tzinfo=_tz.utc)
        _captured_et = _cap_dt.astimezone(_et).strftime("%Y-%m-%d %H:%M:%S %Z")
    except Exception:
        _captured_et = str(rep["ts_utc"])
    digest_lines = [
        f"# Axon Ecosystem Daily Telemetry Snapshot (`{date_str}`)",
        "",
        f"- **Captured (ET):** `{_captured_et}`",
        f"- **Snapshot File:** `{snap_path}`",
        f"- **Components Healthy:** `{trend_row['healthy_count']}/{trend_row['total_components']}` (`all_healthy={snapshot['all_components_healthy']}`)",
        f"- **Historical Baseline Days:** `{len(prior_snaps)}`",
        f"- **Loopgate Local vs. Frontier Share:** `{cm['local_share_pct']}%` local / `{cm['frontier_share_pct']}%` frontier",
        f"- **North-Star Economics (#48):** local `${rep['north_star_economics']['local_usd_per_verified_solve']:.5f}/solve` vs frontier `${rep['north_star_economics']['frontier_usd_per_turn']:.2f}/turn` (`{rep['north_star_economics']['local_vs_frontier_cost_ratio_x']}x` cheaper) | `{rep['north_star_economics']['pass_pct_per_kwh']}` Pass%/kWh",
        f"- **GPU 0 VRAM Pressure (#46):** `{rep.get('gpu0_vram_plan', {}).get('pressure_level', 'unknown')}` (`{rep.get('gpu0_vram_plan', {}).get('usable_weightlab_mib', 0)} MiB` usable for WeightLab)",
        "",
        "## Regressions & Health Alerts",
    ]
    if regressions:
        for reg in regressions:
            digest_lines.append(f"- **[ALERT]** `{reg}`")
    else:
        digest_lines.append("- **None** — all subsystems healthy and within 7-day latency/safety baselines.")

    digest_lines.extend(["", "## Ranked Speed & Cost Opportunities"])
    if opportunities:
        for opp in opportunities:
            digest_lines.append(f"- **[OPPORTUNITY]** {opp}")
    else:
        digest_lines.append("- No >25% single-stage bottleneck detected.")

    digest_lines.extend(
        [
            "",
            "## Recent Daily Trend",
            "| Date (UTC) | Healthy | Spans | Top 80% Driver | Local % | Regressions |",
            "|---|---:|---:|---|---:|---:|",
        ]
    )
    for _, ps in prior_snaps[-6:]:
        h_cnt = sum(1 for v in ps.get("component_ok", {}).values() if v)
        h_tot = len(ps.get("component_ok", {}))
        hr = ps.get("health_report", {})
        drv = ", ".join(hr.get("bottlenecks", {}).get("pareto_80pct_drivers", [])[:1]) or "-"
        loc = hr.get("components", {}).get("loopgate_3456", {}).get("daily_cost_mix", {}).get("local_share_pct", 0.0)
        digest_lines.append(
            f"| {ps['date_utc']} | {h_cnt}/{h_tot} | {hr.get('bottlenecks', {}).get('total_spans', 0)} | "
            f"{drv} | {loc}% | {len(ps.get('regressions', []))} |"
        )
    cur_drv = ", ".join(rep["bottlenecks"].get("pareto_80pct_drivers", [])[:1]) or "-"
    digest_lines.append(
        f"| **{date_str}** | **{trend_row['healthy_count']}/{trend_row['total_components']}** | "
        f"**{trend_row['total_spans']}** | **{cur_drv}** | **{cm['local_share_pct']}%** | **{len(regressions)}** |"
    )
    (out_dir / "DAILY_TREND_DIGEST.md").write_text("\n".join(digest_lines) + "\n", encoding="utf-8")

    # Rotate/archive raw pipeline_spans.jsonl when > 50 MiB or on the 1st of the month so disk stays lean.
    rotated_to: str | None = None
    if span_log.is_file():
        size_bytes = span_log.stat().st_size
        is_first_of_month = date_str.endswith("-01")
        if size_bytes > 50 * 1024 * 1024 or (is_first_of_month and size_bytes > 0):
            arch_dir = out_dir / "archive"
            arch_dir.mkdir(parents=True, exist_ok=True)
            arch_path = arch_dir / f"pipeline_spans-{date_str}.jsonl.gz"
            if not arch_path.exists():
                with span_log.open("rb") as src, gzip.open(arch_path, "wb") as dst:
                    shutil.copyfileobj(src, dst)
                span_log.write_text("", encoding="utf-8")
                rotated_to = str(arch_path)
    snapshot["span_log_rotated_to"] = rotated_to
    snap_path.write_text(json.dumps(snapshot, indent=2) + "\n", encoding="utf-8")
    return snapshot


def main() -> int:
    ap = argparse.ArgumentParser(description="Axon Ecosystem Pipeline Telemetry & Health Monitor")
    ap.add_argument("--span-log", type=Path, default=DEFAULT_SPAN_LOG)
    ap.add_argument("--out", type=Path, default=DEFAULT_HEALTH_OUT)
    ap.add_argument("--daily-snapshot", action="store_true", help="Save immutable YYYY-MM-DD.json + 1d/7d regression/opportunity digest")
    ap.add_argument("--date", default=None, help="Optional YYYY-MM-DD date override for daily snapshot")
    args = ap.parse_args()
    if args.daily_snapshot:
        snap = take_daily_snapshot(args.span_log, args.out, date_override=args.date)
        print(json.dumps({k: v for k, v in snap.items() if k != "health_report"}, indent=2))
    else:
        rep = collect_ecosystem_health(args.span_log, args.out)
        print(json.dumps(rep, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
