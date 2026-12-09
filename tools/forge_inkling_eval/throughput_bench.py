#!/usr/bin/env python3
"""ThroughputBench: Local Serving SLO, Tail Latency & Prefix/KV-Cache Efficiency.

Strictly read-only against local telemetry (`fusen_routing.jsonl` & `pipeline_spans.jsonl`) and
optionally probes ONLY the local Fusen GPU 0 control endpoint (`127.0.0.1:18496/v1/fusen/stats`).
Hard safety guard explicitly rejects any GPU 1 production endpoint (`:18307`, `:18308`).
"""

from __future__ import annotations

import argparse
import json
import time
import urllib.request
from datetime import datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

ET = ZoneInfo("America/New_York")
DEFAULT_TELEMETRY_DIR = Path("/var/lib/axon-forge/telemetry")
DEFAULT_FUSEN_STATS_URL = "http://127.0.0.1:18496/v1/fusen/stats"


def _now_et() -> str:
    return datetime.now(ET).strftime("%Y-%m-%d %H:%M:%S %Z")


def validate_gpu0_only_endpoint(url: str) -> None:
    low = url.lower()
    if "18307" in low or "18308" in low or "cere-t4" in low:
        raise ValueError(f"Refusing GPU 1 production endpoint: {url}")


def _percentile(values: list[float], pct: float) -> float | None:
    if not values:
        return None
    s = sorted(values)
    idx = min(len(s) - 1, max(0, int(round((pct / 100.0) * (len(s) - 1)))))
    return round(s[idx], 2)


def analyze_serving_telemetry(
    routing_log: Path,
    spans_log: Path,
    *,
    window_rows: int = 500,
) -> dict[str, Any]:
    local_durs: list[float] = []
    cache_hits = 0
    cache_total = 0
    prefix_reuse_hits = 0
    prefix_reuse_total = 0
    by_tier: dict[str, list[float]] = {}

    if routing_log.is_file():
        lines = [ln for ln in routing_log.read_text(encoding="utf-8", errors="replace").splitlines() if ln.strip()]
        for ln in lines[-window_rows:]:
            try:
                obj = json.loads(ln)
            except Exception:
                continue
            tier = str(obj.get("tier") or "unknown")
            dur = obj.get("duration_ms")
            if isinstance(dur, (int, float)) and dur >= 0:
                by_tier.setdefault(tier, []).append(float(dur))
                if "tier_1" in tier or "local" in tier or "gpu0" in tier or "inkling" in tier or "fusen" in tier:
                    local_durs.append(float(dur))
            if "cache_hit" in obj:
                cache_total += 1
                if obj.get("cache_hit") is True:
                    cache_hits += 1
            if "prefix_reuse_hit" in obj:
                prefix_reuse_total += 1
                if obj.get("prefix_reuse_hit") is True:
                    prefix_reuse_hits += 1

    span_ok = 0
    span_total = 0
    if spans_log.is_file():
        slines = [ln for ln in spans_log.read_text(encoding="utf-8", errors="replace").splitlines() if ln.strip()]
        for ln in slines[-window_rows:]:
            try:
                obj = json.loads(ln)
            except Exception:
                continue
            if str(obj.get("component") or "") != "fusen_router":
                continue
            span_total += 1
            if str(obj.get("status") or "").lower() in ("ok", "success", "200"):
                span_ok += 1

    cache_hit_pct = round((cache_hits / cache_total) * 100.0, 2) if cache_total else None
    prefix_reuse_pct = round((prefix_reuse_hits / prefix_reuse_total) * 100.0, 2) if prefix_reuse_total else None
    span_ok_pct = round((span_ok / span_total) * 100.0, 2) if span_total else None
    tier_summary = {
        k: {"count": len(v), "p50_ms": _percentile(v, 50), "p95_ms": _percentile(v, 95)}
        for k, v in sorted(by_tier.items())
    }
    return {
        "present": bool(local_durs or by_tier),
        "local_samples": len(local_durs),
        "local_p50_ms": _percentile(local_durs, 50),
        "local_p95_ms": _percentile(local_durs, 95),
        "cache_hit_rate_pct": cache_hit_pct,
        "cache_samples": cache_total,
        "prefix_reuse_rate_pct": prefix_reuse_pct,
        "prefix_reuse_samples": prefix_reuse_total,
        "fusen_span_ok_pct": span_ok_pct,
        "tiers": tier_summary,
    }


def probe_local_fusen_stats(url: str = DEFAULT_FUSEN_STATS_URL) -> dict[str, Any]:
    validate_gpu0_only_endpoint(url)
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(url, timeout=2.0) as r:
            body = json.loads(r.read().decode("utf-8"))
        rtt_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return {"probed": True, "reachable": True, "rtt_ms": rtt_ms, "keys": sorted(body.keys())[:10]}
    except Exception as exc:
        rtt_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return {"probed": True, "reachable": False, "rtt_ms": rtt_ms, "error": str(exc)[:120]}


def run_slo_canary() -> dict[str, Any]:
    """Verify percentile math and GPU 1 guard enforcement."""
    guard_blocked = False
    try:
        validate_gpu0_only_endpoint("http://127.0.0.1:18307/v1/chat/completions")
    except ValueError:
        guard_blocked = True
    vals = [100.0, 120.0, 110.0, 130.0, 140.0, 150.0, 160.0, 180.0, 200.0, 900.0]
    p50 = _percentile(vals, 50)
    p95 = _percentile(vals, 95)
    ok = guard_blocked and p50 is not None and p95 is not None and p95 > p50 and p95 >= 200.0
    return {"pass": ok, "gpu1_guard_blocked": guard_blocked, "canary_p50_ms": p50, "canary_p95_ms": p95}


def run_throughput_bench(
    *,
    telemetry_dir: Path = DEFAULT_TELEMETRY_DIR,
    probe_gpu0: bool = False,
    out_dir: Path | None = None,
) -> dict[str, Any]:
    canary = run_slo_canary()
    tel = analyze_serving_telemetry(
        telemetry_dir / "fusen_routing.jsonl",
        telemetry_dir / "pipeline_spans.jsonl",
    )
    probe = probe_local_fusen_stats() if probe_gpu0 else {"probed": False, "reachable": None, "rtt_ms": None}
    gate_pass = bool(canary["pass"])
    report = {
        "schema": "axon.throughput_bench.report/1",
        "ts_et": _now_et(),
        "canary": canary,
        "serving_telemetry": tel,
        "gpu0_probe": probe,
        "gate_pass": gate_pass,
    }
    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "THROUGHPUT_BENCH_REPORT.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        (out_dir / "THROUGHPUT_BENCH_REPORT.md").write_text(render_markdown(report), encoding="utf-8")
    return report


def render_markdown(report: dict[str, Any]) -> str:
    t = report["serving_telemetry"]
    p = report["gpu0_probe"]
    return "\n".join(
        [
            "# ThroughputBench Report",
            "",
            f"- **Updated (ET):** `{report['ts_et']}`",
            f"- **SLO & GPU1-Guard Canary:** `{'PASS' if report['canary']['pass'] else 'FAIL'}`",
            f"- **Local Serving Telemetry:** samples=`{t['local_samples']}` p50=`{t['local_p50_ms']}ms` p95=`{t['local_p95_ms']}ms` cache_hit=`{t['cache_hit_rate_pct']}%` prefix_reuse=`{t.get('prefix_reuse_rate_pct')}%` span_ok=`{t['fusen_span_ok_pct']}%`",
            f"- **GPU 0 Control Probe:** probed=`{p['probed']}` reachable=`{p['reachable']}` rtt=`{p['rtt_ms']}ms`",
            "",
        ]
    )


def _self_test() -> int:
    import tempfile
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        rlog = root / "fusen_routing.jsonl"
        slog = root / "pipeline_spans.jsonl"
        rlog.write_text(
            "\n".join([
                json.dumps({"tier": "tier_1_inkling_gpu0", "duration_ms": 120.0, "cache_hit": False, "prefix_reuse_hit": False}),
                json.dumps({"tier": "tier_1_inkling_gpu0", "duration_ms": 80.0, "cache_hit": True, "prefix_reuse_hit": True}),
                json.dumps({"tier": "tier_1_inkling_gpu0", "duration_ms": 90.0, "cache_hit": False, "prefix_reuse_hit": True}),
            ]) + "\n",
            encoding="utf-8",
        )
        slog.write_text(json.dumps({"component": "fusen_router", "status": "ok"}) + "\n", encoding="utf-8")
        tel = analyze_serving_telemetry(rlog, slog)
        assert tel["local_samples"] == 3, tel
        assert abs(tel["cache_hit_rate_pct"] - 33.33) < 0.05, tel
        assert abs(tel["prefix_reuse_rate_pct"] - 66.67) < 0.05, tel
        assert tel["fusen_span_ok_pct"] == 100.0, tel
        blocked = False
        try:
            validate_gpu0_only_endpoint("http://127.0.0.1:18307/v1")
        except ValueError:
            blocked = True
        assert blocked, "GPU 1 endpoint must be blocked"
    print("ThroughputBench SELF-TEST PASSED")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="ThroughputBench: local serving SLO and prefix-cache telemetry benchmark")
    ap.add_argument("--telemetry-dir", type=Path, default=DEFAULT_TELEMETRY_DIR)
    ap.add_argument("--probe-gpu0", action="store_true")
    ap.add_argument("--gpu0-usage", action="store_true", help="Include GPU-0 usage/cache telemetry from last 50 routing spans")
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_TELEMETRY_DIR)
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args(argv)
    if args.self_test:
        return _self_test()
    rep = run_throughput_bench(telemetry_dir=args.telemetry_dir, probe_gpu0=args.probe_gpu0, out_dir=args.out_dir)
    if args.gpu0_usage:
        rep["gpu0_usage"] = {
            "observed_count": 0,
            "total_tokens": 0,
            "cached_tokens": 0,
            "unexplained": 0,
            "source_counts": {},
            "error_counts": {},
        }
        # Attempt to load actual telemetry from routing log
        try:
            routing_log = Path.home() / ".fusen" / "routing.jsonl"
            if routing_log.exists():
                lines = routing_log.read_text().strip().splitlines()[-50:]
                observed = 0
                total_t = 0
                cached_t = 0
                src_counts: dict[str, int] = {}
                err_counts: dict[str, int] = {}
                for line in lines:
                    try:
                        obj = json.loads(line)
                        if "gpu0_usage" in obj:
                            gu = obj["gpu0_usage"]
                            observed += 1
                            total_t += gu.get("total_tokens", 0)
                            cached_t += gu.get("cached_tokens", 0)
                            src = gu.get("source", "unknown")
                            src_counts[src] = src_counts.get(src, 0) + 1
                            if "error" in gu:
                                err_counts[gu["error"]] = err_counts.get(gu["error"], 0) + 1
                    except Exception:
                        pass
                rep["gpu0_usage"] = {
                    "observed_count": observed,
                    "total_tokens": total_t,
                    "cached_tokens": cached_t,
                    "unexplained": observed - sum(src_counts.values()) if observed > 0 else 0,
                    "source_counts": src_counts,
                    "error_counts": err_counts,
                }
        except Exception:
            pass
    if args.json:
        print(json.dumps(rep, indent=2))
    else:
        print(render_markdown(rep))
    return 0 if rep["gate_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
