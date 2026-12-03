#!/usr/bin/env python3
"""
fleet_flywheel_v4.py — Wave 4 Pillar 10: Multi-Host Fleet Orchestration, Cloud
Economics & Autonomous Flywheel, items #391-#400 (pure stdlib, no network, no
live-service mutation at import time or in tests).

Companion to `fusen_tier0_v4.py` / `autonomous_flywheel_p300.py`. Every class is
opt-in and side-effect free unless handed a path / callable.

  #391 QueueAwareFleetRouter          GPU0 / megapc-wsl / cloud overflow by live
                                      TTFT, queue depth and $/1K tok
  #392 TOUElectricityJobScheduler     nightly bursts only in off-peak TOU windows,
                                      hard evo 07:25Z-09:55Z blackout
  #393 UnifiedLeaderboardAggregator   compilebench + harnessbench + fusen savings +
                                      RSI_LOOP_REPORT + live SLAs -> :18499 JSON/MD
  #394 DistributedTraceCorrelator     trace_id across MiCode -> Loopgate -> Fusen ->
                                      CERE -> WeightLab; ms waterfall + bottleneck
  #395 AutonomousPRProposalPlanner    DAILY_TREND_DIGEST / RSI_LOOP_REPORT -> bounded,
                                      test-gated draft PR specs, 80/20 ranked
  #396 PreemptibleCloudBurstPlanner   corpus vs local off-peak GPU0 window -> spot
                                      H100/B200 plan, checkpoint sync, teardown cap
  #397 CanaryDeployController         5% shadow canary -> gate -> atomic promote or
                                      instant rollback (router/loopgate/adapter)
  #398 EngineeringEfficiencyKPI       merged PRs x Loopgate USD x NVML Wh -> weekly
                                      $/merged-PR and Wh/merged-PR trends
  #399 CrossRepoContractCanary        live JSON contracts across MiCode headers,
                                      Loopgate v4 outcomes, trainloop_bridge, Fusen
                                      headers, WeightLab ledger; 30-min drift SLA
  #400 ClosedLoopCoDesignCoordinator  compilebench TMA + harnessbench token waste ->
                                      axon-improve + WeightLab curriculum, WrongAcc==0

CLI:  python3 fleet_flywheel_v4.py --summary | --self-test
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import math
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Callable, Iterable

# ---------------------------------------------------------------------------
# Shared constants
# ---------------------------------------------------------------------------

LEADERBOARD_PORT = 18499
HOSTS = ("gpu0", "megapc-wsl", "cloud")
LOCAL_HOSTS = ("gpu0", "megapc-wsl")
CLOUD_HOST = "cloud"

TTFT_TARGET_MS = 750.0
QUEUE_DEPTH_TARGET = 4
CLOUD_USD_PER_1K_TARGET = 0.02
OVERFLOW_QUEUE_DEPTH = 8

# evo judge blackout, minutes-of-day UTC, half-open [start, end)
BLACKOUT_START_MIN = 7 * 60 + 25
BLACKOUT_END_MIN = 9 * 60 + 55
BLACKOUT_LABEL = "07:25Z-09:55Z"

# Off-peak TOU windows as (start_min, end_min) minutes-of-day UTC, end<=1440.
DEFAULT_TOU_WINDOWS = ((0, 7 * 60 + 25), (22 * 60, 24 * 60))
PEAK_RATE_USD_PER_KWH = 0.34
OFFPEAK_RATE_USD_PER_KWH = 0.09
GPU0_POWER_W = 300.0
LOCAL_TOK_PER_S = 40_000.0
LOCAL_GPU0_BUDGET_MIN = 8 * 60.0

SPOT_CATALOG: tuple[dict[str, Any], ...] = (
    {"sku": "h100-spot", "gpu": "H100", "usd_per_hr": 1.89, "tok_per_s": 60_000.0,
     "interrupt_prob_per_hr": 0.12},
    {"sku": "b200-spot", "gpu": "B200", "usd_per_hr": 2.75, "tok_per_s": 110_000.0,
     "interrupt_prob_per_hr": 0.05},
)

TRACE_STAGES = ("micode", "loopgate", "fusen", "cere", "weightlab")
TRACE_ORDER = {s: i for i, s in enumerate(TRACE_STAGES)}
SLOW_STAGE_MS = 250.0

MAX_PR_PROPOSALS = 5
CANARY_TRAFFIC_PCT = 5.0
CANARY_MIN_SAMPLES = 20
CANARY_MAX_ERROR_PCT = 1.0
CANARY_MAX_P95_REGRESS_PCT = 5.0
CANARY_COMPONENTS = ("router", "loopgate", "adapter")
CONTRACT_SLA_MIN = 30.0

ITEMS: dict[str, str] = {
    "391": "QueueAwareFleetRouter", "392": "TOUElectricityJobScheduler",
    "393": "UnifiedLeaderboardAggregator", "394": "DistributedTraceCorrelator",
    "395": "AutonomousPRProposalPlanner", "396": "PreemptibleCloudBurstPlanner",
    "397": "CanaryDeployController", "398": "EngineeringEfficiencyKPI",
    "399": "CrossRepoContractCanary", "400": "ClosedLoopCoDesignCoordinator",
}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _percentile(values: Iterable[float], pct: float) -> float:
    data = sorted(values)
    if not data:
        return 0.0
    rank = max(1, math.ceil(pct / 100.0 * len(data)))
    return float(data[min(rank, len(data)) - 1])


def _r(value: float, digits: int = 6) -> float:
    return round(float(value), digits)


def _stable_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _f(value: Any, default: float = 0.0) -> float:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return default
    return out if math.isfinite(out) else default


def _i(value: Any, default: int = 0) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _load_json(src: Any) -> Any:
    """Return decoded JSON from a path, or `src` itself if already decoded."""
    if isinstance(src, (dict, list)):
        return src
    try:
        with Path(str(src)).open("r", encoding="utf-8", errors="replace") as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return None


def _load_jsonl(src: Any, max_rows: int = 20_000) -> list[dict[str, Any]]:
    """Tolerant row loader: list of dicts, or a JSONL path (junk lines skipped)."""
    if isinstance(src, (list, tuple)):
        return [r for r in src if isinstance(r, dict)][:max_rows]
    rows: list[dict[str, Any]] = []
    try:
        p = Path(str(src))
        if not p.is_file():
            return rows
        with p.open("r", encoding="utf-8", errors="replace") as fh:
            for line in fh:
                line = line.strip()
                if not line.startswith("{"):
                    continue
                try:
                    rec = json.loads(line)
                except ValueError:
                    continue
                if isinstance(rec, dict):
                    rows.append(rec)
                if len(rows) >= max_rows:
                    break
    except OSError:
        pass
    return rows


def _utc(value: Any) -> dt.datetime:
    if isinstance(value, dt.datetime):
        return value.astimezone(dt.timezone.utc) if value.tzinfo else value.replace(tzinfo=dt.timezone.utc)
    if isinstance(value, (int, float)):
        return dt.datetime.fromtimestamp(float(value), dt.timezone.utc)
    try:
        parsed = dt.datetime.fromisoformat(str(value).strip().replace("Z", "+00:00"))
    except ValueError:
        return dt.datetime(1970, 1, 1, tzinfo=dt.timezone.utc)
    return parsed.astimezone(dt.timezone.utc) if parsed.tzinfo else parsed.replace(tzinfo=dt.timezone.utc)


def _iso(value: dt.datetime) -> str:
    return value.astimezone(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def in_blackout(now: dt.datetime) -> bool:
    """True inside the hard evo judge blackout 07:25Z <= t < 09:55Z (UTC)."""
    t = _utc(now)
    minute = t.hour * 60 + t.minute
    return BLACKOUT_START_MIN <= minute < BLACKOUT_END_MIN


def offpeak_segments(windows: Iterable[Iterable[int]] = DEFAULT_TOU_WINDOWS) -> list[tuple[int, int]]:
    """Off-peak windows minus the evo blackout, as sorted minute-of-day segments."""
    segs: list[tuple[int, int]] = []
    for a, b in windows:
        a, b = int(a), int(b)
        if not 0 <= a < b <= 1440:
            raise ValueError("bad TOU window (%s, %s): need 0<=start<end<=1440" % (a, b))
        left_end = min(b, BLACKOUT_START_MIN)
        if a < left_end:
            segs.append((a, left_end))
        right_start = max(a, BLACKOUT_END_MIN)
        if right_start < b:
            segs.append((right_start, b))
    return sorted(set(segs))


# ===========================================================================
# #391 — QueueAwareFleetRouter
# ===========================================================================

class QueueAwareFleetRouter:
    """#391: dispatch parallel work across GPU0, megapc-wsl and cloud overflow.

    Fed live host observations (`observe`); `route` scores every eligible host from
    TTFT, queue depth and $/1K tok. Cloud is considered only when both local hosts
    are unhealthy or the local queue hits `overflow_depth`. Pure bookkeeping.
    """

    def __init__(self, ttft_target_ms: float = TTFT_TARGET_MS,
                 queue_target: int = QUEUE_DEPTH_TARGET,
                 cloud_usd_per_1k_target: float = CLOUD_USD_PER_1K_TARGET,
                 overflow_depth: int = OVERFLOW_QUEUE_DEPTH) -> None:
        self.ttft_target_ms = float(ttft_target_ms)
        self.queue_target = max(1, int(queue_target))
        self.cloud_usd_per_1k_target = float(cloud_usd_per_1k_target)
        self.overflow_depth = int(overflow_depth)
        self._hosts: dict[str, dict[str, Any]] = {}
        self._hist: dict[str, list[float]] = defaultdict(list)
        self._decisions: list[dict[str, Any]] = []
        for h in HOSTS:
            self.register(h, usd_per_1k_tok=0.0)

    def register(self, host: str, *, usd_per_1k_tok: float = 0.0, enabled: bool = True) -> None:
        if host not in HOSTS:
            raise ValueError("unknown host %r (expected %s)" % (host, ",".join(HOSTS)))
        self._hosts[host] = {"usd_per_1k_tok": max(0.0, float(usd_per_1k_tok)),
                             "enabled": bool(enabled), "ttft_ms": math.inf,
                             "queue_depth": 0, "cloud": host == CLOUD_HOST}

    def observe(self, host: str, ttft_ms: float, queue_depth: int,
                usd_per_1k_tok: float | None = None) -> None:
        if host not in self._hosts:
            raise ValueError("unknown host %r" % host)
        h = self._hosts[host]
        h["ttft_ms"] = max(0.0, _f(ttft_ms, math.inf))
        h["queue_depth"] = max(0, _i(queue_depth))
        if usd_per_1k_tok is not None:
            h["usd_per_1k_tok"] = max(0.0, _f(usd_per_1k_tok))
        self._hist[host] = (self._hist[host] + [h["ttft_ms"]])[-256:]

    def set_enabled(self, host: str, enabled: bool) -> None:
        self._hosts[host]["enabled"] = bool(enabled)

    def eligible(self, host: str) -> bool:
        h = self._hosts[host]
        return h["enabled"] and math.isfinite(h["ttft_ms"])

    def score(self, host: str) -> float:
        """Lower is better: TTFT ratio + queue ratio + (cloud only) price ratio."""
        h = self._hosts[host]
        if not math.isfinite(h["ttft_ms"]):
            return math.inf
        price = h["usd_per_1k_tok"] / self.cloud_usd_per_1k_target if h["cloud"] else 0.0
        return _r(h["ttft_ms"] / self.ttft_target_ms + h["queue_depth"] / self.queue_target + price)

    def local_pressure(self) -> int:
        return max(self._hosts[h]["queue_depth"] for h in LOCAL_HOSTS if self.eligible(h)) \
            if any(self.eligible(h) for h in LOCAL_HOSTS) else 0

    def route(self, tokens: int = 1, force_cloud: bool = False) -> dict[str, Any]:
        tokens = max(0, _i(tokens))
        local = [h for h in LOCAL_HOSTS if self.eligible(h)]
        reasons: list[str] = []
        if force_cloud:
            reasons.append("force_cloud")
        if not local:
            reasons.append("no_healthy_local_host")
        elif self.local_pressure() >= self.overflow_depth:
            reasons.append("local_queue>=%d" % self.overflow_depth)
        spill = bool(reasons)
        cloud_ok = self.eligible(CLOUD_HOST)
        pool = list(local)
        if spill and cloud_ok:
            pool.append(CLOUD_HOST)
        if not pool:
            d = {"host": None, "tokens": tokens, "usd": 0.0, "overflowed": False,
                 "reasons": reasons + ["no_host"], "scores": {}}
            self._decisions.append(d)
            return d
        ranked = sorted(pool, key=lambda k: (self.score(k), k))
        host = ranked[0]
        h = self._hosts[host]
        h["queue_depth"] += 1
        d = {"host": host, "tokens": tokens, "usd": _r(tokens / 1000.0 * h["usd_per_1k_tok"]),
             "ttft_ms": _r(h["ttft_ms"], 3), "queue_depth": h["queue_depth"],
             "overflowed": h["cloud"], "reasons": reasons,
             "scores": {k: self.score(k) for k in ranked}}
        self._decisions.append(d)
        return d

    def complete(self, host: str, ttft_ms: float | None = None) -> None:
        h = self._hosts[host]
        h["queue_depth"] = max(0, h["queue_depth"] - 1)
        if ttft_ms is not None:
            self.observe(host, ttft_ms, h["queue_depth"])

    def stats(self) -> dict[str, Any]:
        over = [d for d in self._decisions if d["overflowed"]]
        n = len(self._decisions)
        return {
            "hosts": {k: {"ttft_ms": None if not math.isfinite(v["ttft_ms"]) else _r(v["ttft_ms"], 3),
                          "ttft_p95_ms": _r(_percentile(self._hist.get(k, []), 95), 3),
                          "queue_depth": v["queue_depth"], "usd_per_1k_tok": _r(v["usd_per_1k_tok"]),
                          "enabled": v["enabled"], "eligible": self.eligible(k)}
                      for k, v in self._hosts.items()},
            "requests": n, "overflow_requests": len(over), "local_served": n - len(over),
            "overflow_share_pct": _r(100.0 * len(over) / n, 2) if n else 0.0,
            "cloud_usd": _r(sum(d["usd"] for d in over)),
            "targets": {"ttft_ms": self.ttft_target_ms, "queue_depth": self.queue_target,
                        "cloud_usd_per_1k_tok": self.cloud_usd_per_1k_target,
                        "overflow_depth": self.overflow_depth},
        }


# ===========================================================================
# #392 — TOUElectricityJobScheduler
# ===========================================================================

class TOUElectricityJobScheduler:
    """#392: place heavy nightly WeightLab / compilebench bursts strictly inside
    off-peak TOU windows, never inside the evo 07:25Z-09:55Z blackout.

    A burst must fit entirely inside one off-peak segment (window minus blackout); it is
    deferred to the next such segment, never truncated, and refused if none exists
    within `horizon_days`.
    """

    HEAVY_CLASSES = ("weightlab", "compilebench", "nightly")

    def __init__(self, windows: Iterable[Iterable[int]] = DEFAULT_TOU_WINDOWS,
                 peak_rate: float = PEAK_RATE_USD_PER_KWH,
                 offpeak_rate: float = OFFPEAK_RATE_USD_PER_KWH,
                 power_w: float = GPU0_POWER_W, horizon_days: int = 3) -> None:
        self.windows = tuple((int(a), int(b)) for a, b in windows)
        self.segments = offpeak_segments(self.windows)
        self.peak_rate, self.offpeak_rate = float(peak_rate), float(offpeak_rate)
        self.power_w, self.horizon_days = float(power_w), int(horizon_days)
        self.scheduled: list[dict[str, Any]] = []
        self.refused: list[dict[str, Any]] = []

    def in_offpeak(self, when: dt.datetime) -> bool:
        t = _utc(when)
        m = t.hour * 60 + t.minute
        return any(a <= m < b for a, b in self.segments)

    def next_legal_start(self, earliest: dt.datetime, duration_min: float) -> dt.datetime | None:
        earliest = _utc(earliest).replace(second=0, microsecond=0)
        dur = dt.timedelta(minutes=duration_min)
        day0 = earliest.replace(hour=0, minute=0)
        for d in range(self.horizon_days + 1):
            base = day0 + dt.timedelta(days=d)
            for a, b in self.segments:
                seg_start = base + dt.timedelta(minutes=a)
                seg_end = base + dt.timedelta(minutes=b)
                start = max(seg_start, earliest)
                if start + dur <= seg_end:
                    return start
        return None

    def schedule(self, job: dict[str, Any], now: dt.datetime | None = None) -> dict[str, Any]:
        name = str(job.get("job") or job.get("name") or "job")
        klass = str(job.get("class", "weightlab"))
        dur = max(1.0, _f(job.get("duration_min"), 60.0))
        earliest = _utc(job.get("earliest", now or dt.datetime.now(dt.timezone.utc)))
        rec: dict[str, Any] = {"job": name, "class": klass, "duration_min": _r(dur, 3),
                               "earliest": _iso(earliest)}
        if not job.get("offpeak_only", klass in self.HEAVY_CLASSES):
            rec.update({"status": "exempt", "reason": "interactive_class_not_tou_managed"})
            return rec
        start = self.next_legal_start(earliest, dur)
        if start is None:
            rec.update({"status": "refused", "reason": "no_offpeak_window_within_horizon"})
            self.refused.append(rec)
            return rec
        kwh = self.power_w / 1000.0 * dur / 60.0
        rec.update({
            "status": "scheduled", "start": _iso(start),
            "end": _iso(start + dt.timedelta(minutes=dur)),
            "deferred": start > earliest, "defer_min": _r((start - earliest).total_seconds() / 60.0, 2),
            "kwh": _r(kwh, 4), "usd": _r(kwh * self.offpeak_rate, 4),
            "peak_usd": _r(kwh * self.peak_rate, 4),
            "saved_usd": _r(kwh * (self.peak_rate - self.offpeak_rate), 4),
            "blackout_respected": True,
        })
        self.scheduled.append(rec)
        return rec

    def report(self) -> dict[str, Any]:
        ok = all(not in_blackout(_utc(j["start"])) and not in_blackout(_utc(j["end"]) - dt.timedelta(minutes=1))
                 and self.in_offpeak(_utc(j["start"])) for j in self.scheduled)
        return {
            "windows_min": [list(w) for w in self.windows],
            "segments_min": [list(s) for s in self.segments],
            "offpeak_minutes_per_day": sum(b - a for a, b in self.segments),
            "blackout_utc": BLACKOUT_LABEL,
            "rates_usd_per_kwh": {"offpeak": self.offpeak_rate, "peak": self.peak_rate},
            "scheduled": len(self.scheduled), "refused": len(self.refused),
            "jobs": list(self.scheduled), "refused_jobs": list(self.refused),
            "kwh": _r(sum(j["kwh"] for j in self.scheduled), 4),
            "usd": _r(sum(j["usd"] for j in self.scheduled), 4),
            "saved_usd": _r(sum(j["saved_usd"] for j in self.scheduled), 4),
            "all_offpeak_and_outside_blackout": ok,
        }


# ===========================================================================
# #393 — UnifiedLeaderboardAggregator
# ===========================================================================

def _rows(data: Any) -> list[dict[str, Any]]:
    """Normalise dict / list / JSON path / JSONL path into a list of row dicts."""
    if data is None:
        return []
    if isinstance(data, dict):
        for key in ("rows", "records", "results", "entries", "samples"):
            if isinstance(data.get(key), list):
                return [r for r in data[key] if isinstance(r, dict)]
        return [data]
    if isinstance(data, (list, tuple)):
        return [r for r in data if isinstance(r, dict)]
    loaded = _load_json(data)
    return _rows(loaded) if loaded is not None else _load_jsonl(data)


def _geomean(values: Iterable[float]) -> float:
    vals = [v for v in values if v > 0]
    return math.exp(sum(math.log(v) for v in vals) / len(vals)) if vals else 0.0


class UnifiedLeaderboardAggregator:
    """#393: join compilebench, harnessbench, fusen savings, RSI_LOOP_REPORT and live
    service SLAs into one :18499 JSON/Markdown snapshot.

    Pillars are fed as plain data (dict / rows / path). A missing pillar is reported
    `available: false` instead of raising, so the snapshot always renders.
    """

    PILLARS = ("compilebench", "harnessbench", "fusen", "rsi", "sla")

    def __init__(self, port: int = LEADERBOARD_PORT, now: dt.datetime | None = None) -> None:
        self.port = int(port)
        self.now = _utc(now or dt.datetime.now(dt.timezone.utc))
        self.pillars: dict[str, dict[str, Any]] = {p: {"available": False} for p in self.PILLARS}

    def add_compilebench(self, data: Any) -> "UnifiedLeaderboardAggregator":
        rows = _rows(data)
        best: dict[str, dict[str, Any]] = {}
        for r in rows:
            target = str(r.get("target") or r.get("bench") or r.get("task") or "unknown")
            sp = _f(r.get("speedup_x", r.get("vs_c_x", 0.0)))
            if target not in best or sp > best[target]["speedup_x"]:
                best[target] = {"target": target, "speedup_x": _r(sp, 3)}
        entries = sorted(best.values(), key=lambda e: (-e["speedup_x"], e["target"]))
        self.pillars["compilebench"] = {
            "available": bool(rows), "rows": len(rows), "entries": entries[:20],
            "geomean_speedup_x": _r(_geomean(e["speedup_x"] for e in entries), 3),
            "regressions": [e["target"] for e in entries if e["speedup_x"] < 1.0]}
        return self

    def add_harnessbench(self, data: Any) -> "UnifiedLeaderboardAggregator":
        rows = _rows(data)
        cells: dict[str, list[float]] = defaultdict(list)
        for r in rows:
            cells["%s/%s" % (r.get("harness", "harness"), r.get("task", "task"))].append(
                _f(r.get("pass_at_1_pct", r.get("pass_rate_pct", 0.0))))
        entries = sorted(({"cell": k, "pass_at_1_pct": _r(sum(v) / len(v), 2), "samples": len(v)}
                          for k, v in cells.items()), key=lambda e: (-e["pass_at_1_pct"], e["cell"]))
        self.pillars["harnessbench"] = {
            "available": bool(rows), "rows": len(rows), "entries": entries[:20],
            "mean_pass_at_1_pct": _r(sum(e["pass_at_1_pct"] for e in entries) / len(entries), 2)
            if entries else 0.0}
        return self

    def add_fusen_savings(self, data: Any) -> "UnifiedLeaderboardAggregator":
        rows = _rows(data)
        actual = sum(_f(r.get("usd", r.get("usd_actual", 0.0))) for r in rows)
        base = sum(_f(r.get("usd_baseline", 0.0)) for r in rows)
        saved = max(0.0, base - actual)
        by_route: Counter = Counter()
        for r in rows:
            by_route[str(r.get("route", "unknown"))] += _f(r.get("usd", 0.0))
        self.pillars["fusen"] = {
            "available": bool(rows), "requests": len(rows), "usd_actual": _r(actual),
            "usd_baseline": _r(base), "usd_saved": _r(saved),
            "savings_pct": _r(100.0 * saved / base, 2) if base > 0 else 0.0,
            "top_routes": [{"route": k, "usd": _r(v)} for k, v in by_route.most_common(5)]}
        return self

    def add_rsi_loop_report(self, data: Any) -> "UnifiedLeaderboardAggregator":
        rep = _load_json(data) or {}
        norm = _norm_bottlenecks(rep)
        self.pillars["rsi"] = {
            "available": bool(rep), "iteration": _i(rep.get("iteration")),
            "cycle": str(rep.get("cycle", "unknown")), "bottlenecks": norm[:10],
            "wrong_acc": _i(rep.get("WrongAcc", rep.get("wrong_acc", 0))),
            "trend": str(rep.get("trend", "flat"))}
        return self

    def add_service_sla(self, data: Any) -> "UnifiedLeaderboardAggregator":
        rows = _rows(data)
        svc: dict[str, dict[str, Any]] = {}
        for r in rows:
            s = svc.setdefault(str(r.get("service", "service")),
                               {"lat": [], "err": 0, "slo_ok": True})
            s["lat"].append(_f(r.get("p95_ms", r.get("latency_ms", 0.0))))
            if _f(r.get("error_rate_pct", 0.0)) > CANARY_MAX_ERROR_PCT:
                s["err"] += 1
            if r.get("slo_ok") is False:
                s["slo_ok"] = False
        entries = [{"service": k, "samples": len(v["lat"]), "p95_ms": _r(_percentile(v["lat"], 95), 3),
                    "error_samples": v["err"], "slo_ok": v["slo_ok"] and v["err"] == 0}
                   for k, v in sorted(svc.items())]
        self.pillars["sla"] = {"available": bool(rows), "rows": len(rows), "services": entries,
                               "slo_breaches": [e["service"] for e in entries if not e["slo_ok"]]}
        return self

    def snapshot(self) -> dict[str, Any]:
        avail = [p for p in self.PILLARS if self.pillars[p]["available"]]
        p = self.pillars
        return {
            "generated_at": _iso(self.now), "port": self.port, "wave": 4, "pillar": 10,
            "items": "391-400", "pillars": p, "pillars_available": avail,
            "pillars_missing": [x for x in self.PILLARS if x not in avail],
            "headline": {
                "compilebench_geomean_speedup_x": p["compilebench"].get("geomean_speedup_x", 0.0),
                "harnessbench_mean_pass_at_1_pct": p["harnessbench"].get("mean_pass_at_1_pct", 0.0),
                "fusen_usd_saved": p["fusen"].get("usd_saved", 0.0),
                "rsi_iteration": p["rsi"].get("iteration", 0),
                "slo_breaches": p["sla"].get("slo_breaches", [])}}

    def render_markdown(self, snap: dict[str, Any] | None = None) -> str:
        snap = snap or self.snapshot()
        h, p = snap["headline"], snap["pillars"]
        heads = {"compilebench": "geomean %.2fx vs C" % h["compilebench_geomean_speedup_x"],
                 "harnessbench": "pass@1 %.1f%%" % h["harnessbench_mean_pass_at_1_pct"],
                 "fusen": "$%.2f saved" % h["fusen_usd_saved"],
                 "rsi": "iter %s, %s" % (h["rsi_iteration"], p["rsi"].get("trend", "-")),
                 "sla": "%d breach(es)" % len(h["slo_breaches"])}
        lines = ["# Unified Fleet Leaderboard (#393)",
                 "_generated %s · :%d · wave 4 / pillar 10_" % (snap["generated_at"], snap["port"]),
                 "", "| pillar | available | headline |", "| --- | --- | --- |"]
        lines += ["| %s | %s | %s |" % (k, "yes" if p[k]["available"] else "no", heads[k])
                  for k in self.PILLARS]
        if p["rsi"].get("bottlenecks"):
            lines += ["", "## RSI bottlenecks", ""]
            lines += ["- `%s` — %s (%.1f%% share)" % (b["name"], b["severity"], b["share_pct"])
                      for b in p["rsi"]["bottlenecks"][:5]]
        if p["sla"].get("services"):
            lines += ["", "## Live service SLAs", "", "| service | p95 ms | samples | slo_ok |",
                      "| --- | --- | --- | --- |"]
            lines += ["| %s | %.1f | %d | %s |" % (s["service"], s["p95_ms"], s["samples"],
                                                   "yes" if s["slo_ok"] else "NO")
                      for s in p["sla"]["services"]]
        if snap["pillars_missing"]:
            lines += ["", "_missing pillars: %s_" % ", ".join(snap["pillars_missing"])]
        return "\n".join(lines) + "\n"


def _norm_bottlenecks(rep: Any) -> list[dict[str, Any]]:
    """Normalise RSI_LOOP_REPORT bottlenecks (strings or dicts), highest share first."""
    if not isinstance(rep, dict):
        return []
    out = []
    for b in rep.get("bottlenecks") or rep.get("top_bottlenecks") or []:
        if isinstance(b, str):
            b = {"name": b}
        if not isinstance(b, dict):
            continue
        name = str(b.get("name") or b.get("component") or "")
        if not name:
            continue
        out.append({"name": name, "severity": str(b.get("severity", "medium")),
                    "share_pct": _r(_f(b.get("share_pct", b.get("impact_pct", 0.0))), 2),
                    "kind": str(b.get("kind", "bottleneck")), "repo": b.get("repo"),
                    "files": list(b.get("files") or []), "evidence": str(b.get("evidence", ""))})
    return sorted(out, key=lambda b: (-b["share_pct"], b["name"]))


# ===========================================================================
# #394 — DistributedTraceCorrelator
# ===========================================================================

class DistributedTraceCorrelator:
    """#394: correlate `trace_id` across MiCode -> Loopgate -> Fusen -> CERE -> WeightLab.

    Spans are dicts: trace_id, stage, start_ms, duration_ms, optional span_id and
    parent_span. Produces the exact millisecond waterfall per trace, the inter-stage
    gaps, the bottleneck stage and its share of end-to-end wall time.
    """

    def __init__(self, slow_stage_ms: float = SLOW_STAGE_MS) -> None:
        self.slow_stage_ms = float(slow_stage_ms)
        self._spans: list[dict[str, Any]] = []
        self._seen: set[str] = set()

    def add_span(self, span: dict[str, Any]) -> bool:
        """Ingest one span; False if invalid or an exact duplicate (idempotent)."""
        trace_id = str(span.get("trace_id") or "")
        stage = str(span.get("stage") or "").lower()
        if not trace_id or stage not in TRACE_ORDER:
            return False
        span_id = str(span.get("span_id") or "")
        key = "%s|%s|%s|%s" % (trace_id, stage, span_id, span.get("start_ms"))
        if key in self._seen:
            return False
        self._seen.add(key)
        self._spans.append({"trace_id": trace_id, "stage": stage, "span_id": span_id,
                            "parent_span": str(span.get("parent_span") or ""),
                            "start_ms": _f(span.get("start_ms")),
                            "duration_ms": max(0.0, _f(span.get("duration_ms")))})
        return True

    def add_spans(self, spans: Iterable[dict[str, Any]]) -> int:
        return sum(1 for s in spans if self.add_span(s))

    def traces(self) -> list[str]:
        return sorted({s["trace_id"] for s in self._spans})

    def waterfall(self, trace_id: str) -> dict[str, Any]:
        spans = sorted((s for s in self._spans if s["trace_id"] == trace_id),
                       key=lambda s: (s["start_ms"], TRACE_ORDER[s["stage"]]))
        if not spans:
            return {"trace_id": trace_id, "found": False, "stages": [], "gaps": [],
                    "total_ms": 0.0, "bottleneck": None, "bottleneck_share_pct": 0.0,
                    "missing_stages": list(TRACE_STAGES), "out_of_order": [], "orphan_spans": [],
                    "slow": False}
        t0 = spans[0]["start_ms"]
        rows, gaps, frontier = [], [], None
        for s in spans:
            end = s["start_ms"] + s["duration_ms"]
            rows.append({"stage": s["stage"], "span_id": s["span_id"],
                         "offset_ms": _r(s["start_ms"] - t0, 3), "start_ms": _r(s["start_ms"], 3),
                         "duration_ms": _r(s["duration_ms"], 3), "end_ms": _r(end, 3)})
            if frontier is not None and s["start_ms"] > frontier[0]:
                gaps.append({"after": frontier[1], "before": s["stage"],
                             "gap_ms": _r(s["start_ms"] - frontier[0], 3)})
            if frontier is None or end > frontier[0]:
                frontier = (end, s["stage"])
        total = frontier[0] - t0
        by_stage: dict[str, float] = defaultdict(float)
        for s in spans:
            by_stage[s["stage"]] += s["duration_ms"]
        bott = max(by_stage, key=lambda k: (by_stage[k], -TRACE_ORDER[k]))
        share = 100.0 * by_stage[bott] / total if total > 0 else 0.0
        ids = {s["span_id"] for s in spans if s["span_id"]}
        orders = [TRACE_ORDER[s["stage"]] for s in spans]
        return {
            "trace_id": trace_id, "found": True, "stages": rows, "gaps": gaps,
            "total_ms": _r(total, 3), "span_ms": _r(sum(by_stage.values()), 3),
            "bottleneck": bott, "bottleneck_ms": _r(by_stage[bott], 3),
            "bottleneck_share_pct": _r(share, 2),
            "stage_share_pct": {k: _r(100.0 * v / total, 2) if total > 0 else 0.0
                                for k, v in sorted(by_stage.items(), key=lambda kv: TRACE_ORDER[kv[0]])},
            "missing_stages": [s for s in TRACE_STAGES if s not in by_stage],
            "out_of_order": [spans[i]["stage"] for i in range(1, len(spans)) if orders[i] < orders[i - 1]],
            "orphan_spans": [s["span_id"] for s in spans if s["parent_span"] and s["parent_span"] not in ids],
            "slow": by_stage[bott] >= self.slow_stage_ms}

    def report(self) -> dict[str, Any]:
        wf = [self.waterfall(t) for t in self.traces()]
        roll: dict[str, list[float]] = defaultdict(list)
        for w in wf:
            for row in w["stages"]:
                roll[row["stage"]].append(row["duration_ms"])
        return {
            "spans": len(self._spans), "traces": len(wf),
            "complete_traces": sum(1 for w in wf if not w["missing_stages"]),
            "stage_rollup": {k: {"samples": len(v), "p50_ms": _r(_percentile(v, 50), 3),
                                 "p95_ms": _r(_percentile(v, 95), 3), "total_ms": _r(sum(v), 3)}
                             for k, v in roll.items()},
            "bottleneck_counts": dict(Counter(w["bottleneck"] for w in wf if w["bottleneck"])),
            "slow_traces": [w["trace_id"] for w in wf if w["slow"]],
            "slow_stage_ms": self.slow_stage_ms}


# ===========================================================================
# #395 — AutonomousPRProposalPlanner
# ===========================================================================

class AutonomousPRProposalPlanner:
    """#395: turn DAILY_TREND_DIGEST / RSI_LOOP_REPORT bottlenecks into bounded,
    test-gated draft optimization PR specs ranked by 80/20 impact.

    Specs only: never touches a repo, never opens a PR, never auto-merges. A candidate
    below `min_impact_pct` is dropped; at most `max_proposals` are kept and at most
    `per_repo_cap` per repo.
    """

    SEVERITY_WEIGHT = {"critical": 4.0, "high": 3.0, "medium": 2.0, "low": 1.0}
    REPO_HINTS = (("cere", "ai-cere"), ("weightlab", "ai-cere"), ("fusen", "axon-forge"),
                  ("loopgate", "axon-forge"), ("micode", "micode"), ("axon", "axon"))

    def __init__(self, max_proposals: int = MAX_PR_PROPOSALS, min_impact_pct: float = 1.0,
                 per_repo_cap: int = 2) -> None:
        self.max_proposals = max(1, int(max_proposals))
        self.min_impact_pct = float(min_impact_pct)
        self.per_repo_cap = max(1, int(per_repo_cap))
        self._candidates: list[dict[str, Any]] = []
        self.rejected: list[dict[str, Any]] = []

    def add_trend_digest(self, data: Any) -> int:
        rep = _load_json(data) or {}
        rows = rep.get("trends") or rep.get("digest") or rep.get("items") or [] \
            if isinstance(rep, dict) else []
        n = 0
        for row in rows:
            if not isinstance(row, dict) or not (row.get("metric") or row.get("name")):
                continue
            n += self._add("daily_trend_digest", str(row.get("metric") or row.get("name")),
                           str(row.get("kind", "regression")), row.get("repo"),
                           _f(row.get("impact_pct", row.get("delta_pct", 0.0))),
                           str(row.get("severity", "medium")), str(row.get("evidence", "trend regression")),
                           row.get("files") or [])
        return n

    def add_rsi_loop_report(self, data: Any) -> int:
        n = 0
        for b in _norm_bottlenecks(_load_json(data) or {}):
            n += self._add("rsi_loop_report", b["name"], b["kind"], b["repo"], b["share_pct"],
                           b["severity"], b["evidence"] or "RSI loop bottleneck", b["files"])
        return n

    def _repo_for(self, name: str) -> str:
        low = name.lower()
        return next((repo for tok, repo in self.REPO_HINTS if tok in low), "axon-forge")

    @staticmethod
    def gates_for(kind: str) -> list[str]:
        """Every proposal is test-gated; the gate set depends on the change kind."""
        k = (kind or "").lower()
        if "schema" in k or "contract" in k:
            return ["contract", "smoke"]
        if "perf" in k or "bottleneck" in k or "latency" in k:
            return ["unit", "perf", "smoke"]
        return ["unit", "contract", "smoke"]

    def gain_score(self, impact_pct: float, severity: str, kind: str) -> float:
        w = self.SEVERITY_WEIGHT.get((severity or "").lower(), 2.0)
        leverage = 1.5 if impact_pct >= 20.0 else 1.0     # 80/20: the head dominates
        bonus = 1.2 if ("perf" in kind or "bottleneck" in kind) else 1.0
        return _r(math.log1p(max(0.0, impact_pct)) * w * leverage * bonus, 4)

    def _add(self, source: str, metric: str, kind: str, repo: Any, impact: float,
             severity: str, evidence: str, files: list[Any]) -> int:
        if impact < self.min_impact_pct:
            self.rejected.append({"metric": metric, "source": source,
                                  "reason": "impact %.2f%% < %.2f%%" % (impact, self.min_impact_pct)})
            return 0
        repo = str(repo or self._repo_for(metric))
        self._candidates.append({
            "id": "%s-%s" % (re.sub(r"[^a-z0-9]+", "-", metric.lower()).strip("-"),
                             _stable_hash("%s|%s|%s" % (source, repo, metric))[:8]),
            "source": source, "kind": kind, "repo": repo, "metric": metric, "severity": severity,
            "impact_pct": _r(impact, 3), "title": "Optimize %s (%s, %.1f%%)" % (metric, repo, impact),
            "diagnosis": evidence, "target_files": [str(f) for f in files][:6],
            "test_gates": self.gates_for(kind),
            "verify_cmd": "python3 -m unittest -v tools/forge_inkling_eval/tests_fleet_flywheel_v4.py",
            "draft_only": True, "auto_merge": False, "human_audit": True,
            "gain_score": self.gain_score(impact, severity, kind)})
        return 1

    def plan(self) -> dict[str, Any]:
        kept: list[dict[str, Any]] = []
        per_repo: Counter = Counter()
        rejected = list(self.rejected)
        for p in sorted(self._candidates, key=lambda c: (-c["gain_score"], c["id"])):
            if len(kept) >= self.max_proposals:
                rejected.append({"metric": p["metric"], "source": p["source"], "reason": "over_bound"})
            elif per_repo[p["repo"]] >= self.per_repo_cap:
                rejected.append({"metric": p["metric"], "source": p["source"], "reason": "repo_fanout_cap"})
            else:
                kept.append(dict(p, rank=len(kept) + 1))
                per_repo[p["repo"]] += 1
        total = sum(p["impact_pct"] for p in kept)
        head_n = max(1, math.ceil(len(kept) * 0.2)) if kept else 0
        head = sum(p["impact_pct"] for p in kept[:head_n])
        return {"proposals": kept, "rejected": rejected, "summary": {
            "candidates": len(self._candidates) + len(self.rejected), "proposals": len(kept),
            "max_proposals": self.max_proposals,
            "all_test_gated": all(p["test_gates"] for p in kept),
            "all_draft_only": all(p["draft_only"] and not p["auto_merge"] for p in kept),
            "head_impact_share_pct": _r(100.0 * head / total, 2) if total > 0 else 0.0,
            "repos": dict(per_repo)}}


# ===========================================================================
# #396 — PreemptibleCloudBurstPlanner
# ===========================================================================

class PreemptibleCloudBurstPlanner:
    """#396: decide when the nightly corpus exceeds the local off-peak GPU0 window and
    plan a spot H100/B200 burst with checkpoint sync and an auto-teardown cost cap.

    Plans only; never calls a cloud API. The local window is the off-peak TOU minutes
    (blackout already excluded) capped by the GPU0 nightly budget.
    """

    def __init__(self, catalog: Iterable[dict[str, Any]] = SPOT_CATALOG,
                 local_tok_per_s: float = LOCAL_TOK_PER_S,
                 local_budget_min: float = LOCAL_GPU0_BUDGET_MIN,
                 cost_cap_usd: float = 40.0, checkpoint_every_min: float = 15.0,
                 teardown_grace_min: float = 10.0, interrupt_risk_max: float = 0.15,
                 windows: Iterable[Iterable[int]] = DEFAULT_TOU_WINDOWS) -> None:
        self.catalog = tuple(dict(s) for s in catalog)
        self.local_tok_per_s = max(1.0, float(local_tok_per_s))
        self.cost_cap_usd = float(cost_cap_usd)
        self.checkpoint_every_min = max(1.0, float(checkpoint_every_min))
        self.teardown_grace_min = float(teardown_grace_min)
        self.interrupt_risk_max = float(interrupt_risk_max)
        offpeak = sum(b - a for a, b in offpeak_segments(windows))
        self.local_window_min = float(min(offpeak, local_budget_min))
        self.plans: list[dict[str, Any]] = []

    def decide(self, corpus_tokens: int) -> dict[str, Any]:
        tokens = max(0, _i(corpus_tokens))
        need = tokens / self.local_tok_per_s / 60.0
        fits = need <= self.local_window_min
        over = 0 if fits else int(round((need - self.local_window_min) * self.local_tok_per_s * 60.0))
        return {"corpus_tokens": tokens, "local_window_min": _r(self.local_window_min, 2),
                "local_needed_min": _r(need, 2), "fits_local": fits, "burst_required": not fits,
                "overflow_tokens": over,
                "reason": "fits_offpeak_gpu0" if fits else "corpus_exceeds_offpeak_gpu0_window"}

    def plan(self, corpus_tokens: int) -> dict[str, Any]:
        out = self.decide(corpus_tokens)
        if not out["burst_required"]:
            out.update({"action": "local_only", "sku": None, "usd": 0.0})
            self.plans.append(out)
            return out
        tokens = out["overflow_tokens"]
        cands = []
        for sku in self.catalog:
            rate = _f(sku.get("usd_per_hr"))
            hours = tokens / max(1.0, _f(sku.get("tok_per_s"))) / 3600.0 + self.teardown_grace_min / 60.0
            risk = _f(sku.get("interrupt_prob_per_hr"))
            cands.append({"sku": sku["sku"], "gpu": sku["gpu"], "hours": _r(hours, 4),
                          "usd": _r(hours * rate, 4), "usd_per_hr": rate,
                          "interrupt_prob_per_hr": risk, "expected_retries": _r(risk * hours, 4),
                          "within_cost_cap": hours * rate <= self.cost_cap_usd,
                          "within_risk": risk <= self.interrupt_risk_max})
        ok = [c for c in cands if c["within_cost_cap"]]
        pool = [c for c in ok if c["within_risk"]] or ok
        if not pool:
            out.update({"action": "refused", "sku": None, "usd": 0.0, "reason": "over_cost_cap",
                        "cost_cap_usd": self.cost_cap_usd, "candidates": cands})
            self.plans.append(out)
            return out
        best = min(pool, key=lambda c: (c["usd"], c["sku"]))
        n_ck = max(1, math.ceil(best["hours"] * 60.0 / self.checkpoint_every_min))
        out.update({
            "action": "spot_burst", "sku": best["sku"], "gpu": best["gpu"], "hours": best["hours"],
            "usd": best["usd"], "cost_cap_usd": self.cost_cap_usd,
            "within_cost_cap": best["usd"] <= self.cost_cap_usd,
            "auto_teardown": {"grace_min": self.teardown_grace_min, "hard_cap_usd": self.cost_cap_usd,
                              "max_runtime_hours": _r(self.cost_cap_usd / best["usd_per_hr"], 3),
                              "on_cap": "delete_instance"},
            "checkpoint_sync": {"every_min": self.checkpoint_every_min, "checkpoints": n_ck,
                                "tokens_per_checkpoint": int(round(tokens / n_ck)),
                                "sync_target": "gpu0:/var/lib/axon-forge/weightlab/inbound",
                                "resume_on_interrupt": True},
            "start_window_min": [list(s) for s in offpeak_segments()][0],
            "blackout_utc": BLACKOUT_LABEL, "candidates": cands})
        self.plans.append(out)
        return out

    def report(self) -> dict[str, Any]:
        return {"local_window_min": _r(self.local_window_min, 2),
                "local_tok_per_s": self.local_tok_per_s, "cost_cap_usd": self.cost_cap_usd,
                "catalog": [{k: s[k] for k in ("sku", "gpu", "usd_per_hr", "tok_per_s")}
                            for s in self.catalog],
                "plans": len(self.plans),
                "bursts": sum(1 for p in self.plans if p["action"] == "spot_burst"),
                "refused": sum(1 for p in self.plans if p["action"] == "refused"),
                "planned_usd": _r(sum(_f(p.get("usd")) for p in self.plans), 4)}


# ===========================================================================
# #397 — CanaryDeployController
# ===========================================================================

class CanaryDeployController:
    """#397: 5% live shadow-traffic canary -> metric gate -> atomic zero-downtime promote
    or instant rollback for router / loopgate / adapter releases.

    Never restarts a service: it drives injected `promote` / `rollback` callables, so
    tests use fakes. Promotion is a single atomic state flip that requires a passed gate;
    any breach after `min_samples` (or an error-rate breach at any point once past 5
    samples) rolls back immediately.
    """

    def __init__(self, traffic_pct: float = CANARY_TRAFFIC_PCT,
                 min_samples: int = CANARY_MIN_SAMPLES,
                 max_error_pct: float = CANARY_MAX_ERROR_PCT,
                 max_p95_regress_pct: float = CANARY_MAX_P95_REGRESS_PCT,
                 promote_fn: Callable[[dict[str, Any]], Any] | None = None,
                 rollback_fn: Callable[[dict[str, Any]], Any] | None = None) -> None:
        if not 0.0 < traffic_pct <= CANARY_TRAFFIC_PCT:
            raise ValueError("canary traffic must be in (0, %.1f]%%" % CANARY_TRAFFIC_PCT)
        self.traffic_pct = float(traffic_pct)
        self.min_samples = max(1, int(min_samples))
        self.max_error_pct = float(max_error_pct)
        self.max_p95_regress_pct = float(max_p95_regress_pct)
        self._promote_fn, self._rollback_fn = promote_fn, rollback_fn
        self.releases: dict[str, dict[str, Any]] = {}
        self.audit: list[dict[str, Any]] = []

    def _log(self, rec: dict[str, Any], event: str, **extra: Any) -> None:
        self.audit.append({"release": "%s:%s" % (rec["component"], rec["release"]),
                           "event": event, **extra})

    def start(self, component: str, release: str, baseline_p95_ms: float) -> dict[str, Any]:
        if component not in CANARY_COMPONENTS:
            raise ValueError("component must be one of %s" % ",".join(CANARY_COMPONENTS))
        rec = {"component": component, "release": release, "state": "canary",
               "traffic_pct": self.traffic_pct, "baseline_p95_ms": _r(_f(baseline_p95_ms), 3),
               "samples": 0, "errors": 0, "lat_ms": [], "gate": None, "rollback_reason": None,
               "shadow_total": 0, "shadow_mirrored": 0}
        self.releases["%s:%s" % (component, release)] = rec
        self._log(rec, "canary_start", traffic_pct=self.traffic_pct)
        return rec

    def _rec(self, component: str, release: str) -> dict[str, Any]:
        try:
            return self.releases["%s:%s" % (component, release)]
        except KeyError:
            raise KeyError("no such canary %s:%s" % (component, release)) from None

    def is_shadow(self, req: dict[str, Any], index: int) -> bool:
        """Deterministic mirror decision: exactly `traffic_pct` of hash space."""
        key = "%s|%s|%d" % (req.get("trace_id", ""), req.get("route", ""), index)
        return int(_stable_hash(key)[:8], 16) % 10_000 < int(round(self.traffic_pct * 100.0))

    def evaluate(self, rec: dict[str, Any]) -> dict[str, Any]:
        n = rec["samples"]
        err = 100.0 * rec["errors"] / n if n else 0.0
        p95 = _percentile(rec["lat_ms"], 95)
        base = rec["baseline_p95_ms"]
        reg = 100.0 * (p95 - base) / base if base > 0 else 0.0
        blocked = []
        if n < self.min_samples:
            blocked.append("insufficient_samples %d<%d" % (n, self.min_samples))
        if err > self.max_error_pct:
            blocked.append("error_rate %.2f%%>%.2f%%" % (err, self.max_error_pct))
        if reg > self.max_p95_regress_pct:
            blocked.append("p95_regress %.2f%%>%.2f%%" % (reg, self.max_p95_regress_pct))
        return {"pass": not blocked, "blocked_by": blocked, "samples": n,
                "error_pct": _r(err, 3), "p95_ms": _r(p95, 3), "p95_regress_pct": _r(reg, 3)}

    def sample(self, component: str, release: str, latency_ms: float, ok: bool = True) -> dict[str, Any]:
        rec = self._rec(component, release)
        if rec["state"] != "canary":
            return rec
        rec["samples"] += 1
        rec["lat_ms"].append(max(0.0, _f(latency_ms)))
        rec["errors"] += 0 if ok else 1
        gate = rec["gate"] = self.evaluate(rec)
        hard = [b for b in gate["blocked_by"] if not b.startswith("insufficient")]
        if hard and rec["samples"] >= 5:                 # instant rollback: don't wait for the window
            self.rollback(component, release, reason=hard[0])
        elif rec["samples"] >= self.min_samples and gate["pass"]:
            rec["state"] = "gated"
            self._log(rec, "gate_passed", **{k: gate[k] for k in ("error_pct", "p95_ms")})
        return rec

    def shadow(self, component: str, release: str, requests: Iterable[dict[str, Any]]) -> dict[str, Any]:
        """Mirror a request batch; only the deterministic `traffic_pct` slice hits the canary."""
        rec = self._rec(component, release)
        for idx, req in enumerate(requests):
            rec["shadow_total"] += 1
            if rec["state"] == "canary" and self.is_shadow(req, idx):
                rec["shadow_mirrored"] += 1
                self.sample(component, release, _f(req.get("latency_ms")), bool(req.get("ok", True)))
        return rec

    def rollback(self, component: str, release: str, reason: str = "manual") -> dict[str, Any]:
        rec = self._rec(component, release)
        if rec["state"] == "promoted":
            raise RuntimeError("cannot roll back a promoted release via canary path")
        rec.update({"state": "rolled_back", "traffic_pct": 0.0, "rollback_reason": reason})
        if self._rollback_fn:
            self._rollback_fn(rec)
        self._log(rec, "rollback", reason=reason)
        return rec

    def promote(self, component: str, release: str) -> dict[str, Any]:
        rec = self._rec(component, release)
        if rec["state"] != "gated" or not (rec["gate"] or {}).get("pass"):
            raise RuntimeError("promote refused for %s:%s: gate not passed (state=%s)"
                               % (component, release, rec["state"]))
        if self._promote_fn:
            self._promote_fn(rec)
        rec.update({"state": "promoted", "traffic_pct": 100.0, "atomic": True, "downtime_ms": 0})
        self._log(rec, "promote", atomic=True, downtime_ms=0)
        return rec

    def report(self) -> dict[str, Any]:
        recs = list(self.releases.values())
        return {"traffic_pct": self.traffic_pct, "min_samples": self.min_samples,
                "thresholds": {"max_error_pct": self.max_error_pct,
                               "max_p95_regress_pct": self.max_p95_regress_pct},
                "states": dict(Counter(r["state"] for r in recs)),
                "releases": {k: {x: v[x] for x in ("state", "samples", "errors", "traffic_pct",
                                                    "rollback_reason", "gate")}
                             for k, v in self.releases.items()},
                "audit": list(self.audit)}


# ===========================================================================
# #398 — EngineeringEfficiencyKPI
# ===========================================================================

class EngineeringEfficiencyKPI:
    """#398: join merged-PR counts with Loopgate USD spend and NVML Wh energy to compute
    weekly $/merged-PR and Wh/merged-PR and their trends (ISO weeks, UTC).

    A week with spend but zero merged PRs reports `None` for the ratios (never a fake 0)
    and is flagged `idle_spend`.
    """

    def __init__(self, weeks: int = 8) -> None:
        self.weeks = max(2, int(weeks))
        self._prs: Counter = Counter()
        self._usd: dict[str, float] = defaultdict(float)
        self._wh: dict[str, float] = defaultdict(float)

    @staticmethod
    def week_of(ts: Any) -> str:
        iso = _utc(ts).isocalendar()
        return "%04d-W%02d" % (iso[0], iso[1])

    def add_merged_pr(self, merged_at: Any, count: int = 1) -> None:
        self._prs[self.week_of(merged_at)] += max(0, _i(count))

    def add_loopgate_usd(self, ts: Any, usd: float) -> None:
        self._usd[self.week_of(ts)] += max(0.0, _f(usd))

    def add_nvml_wh(self, ts: Any, wh: float | None = None, *, watts: float | None = None,
                    seconds: float | None = None) -> None:
        """Energy either directly in Wh, or integrated from NVML watts x seconds."""
        if wh is None:
            wh = _f(watts) * _f(seconds) / 3600.0
        self._wh[self.week_of(ts)] += max(0.0, _f(wh))

    def weekly(self) -> list[dict[str, Any]]:
        keys = sorted(set(self._prs) | set(self._usd) | set(self._wh))[-self.weeks:]
        out = []
        for k in keys:
            prs, usd, wh = self._prs.get(k, 0), self._usd.get(k, 0.0), self._wh.get(k, 0.0)
            out.append({"week": k, "merged_prs": prs, "loopgate_usd": _r(usd, 4),
                        "nvml_wh": _r(wh, 3),
                        "usd_per_pr": _r(usd / prs, 4) if prs else None,
                        "wh_per_pr": _r(wh / prs, 3) if prs else None,
                        "idle_spend": prs == 0 and (usd > 0 or wh > 0)})
        return out

    @staticmethod
    def _trend(values: list[float | None]) -> dict[str, Any]:
        pts = [(i, v) for i, v in enumerate(values) if v is not None]
        if len(pts) < 2:
            return {"direction": "insufficient_data", "slope_per_week": 0.0, "wow_pct": 0.0}
        n = len(pts)
        mx, my = sum(i for i, _ in pts) / n, sum(v for _, v in pts) / n
        den = sum((i - mx) ** 2 for i, _ in pts)
        slope = sum((i - mx) * (v - my) for i, v in pts) / den if den else 0.0
        prev, last = pts[-2][1], pts[-1][1]
        wow = 100.0 * (last - prev) / prev if prev else 0.0
        tol = 0.01 * (abs(my) or 1.0)
        direction = "improving" if slope < -tol else "regressing" if slope > tol else "flat"
        return {"direction": direction, "slope_per_week": _r(slope, 4), "wow_pct": _r(wow, 2)}

    def report(self) -> dict[str, Any]:
        wk = self.weekly()
        prs = sum(w["merged_prs"] for w in wk)
        usd = sum(w["loopgate_usd"] for w in wk)
        wh = sum(w["nvml_wh"] for w in wk)
        return {"weeks": wk, "total_merged_prs": prs,
                "usd_per_pr": _r(usd / prs, 4) if prs else None,
                "wh_per_pr": _r(wh / prs, 3) if prs else None,
                "usd_trend": self._trend([w["usd_per_pr"] for w in wk]),
                "wh_trend": self._trend([w["wh_per_pr"] for w in wk]),
                "idle_spend_weeks": [w["week"] for w in wk if w["idle_spend"]]}


# ===========================================================================
# #399 — CrossRepoContractCanary
# ===========================================================================

LOOPGATE_V4_OUTCOMES = ("success", "failure", "error", "plan_created", "escalated_resolved",
                        "local_passed", "local_retry", "escalate_requested")

# field -> expected type name ("str", "num", "int", "bool", "list", "dict"); "enum" pins values.
CONTRACTS: dict[str, dict[str, Any]] = {
    "micode_headers": {"repo": "micode", "required": {"x-micode-gen": "str", "x-micode-session": "str"},
                       "enums": {}},
    "loopgate_v4": {"repo": "loopgate", "required": {"trace_id": "str", "outcome": "str",
                                                     "usd": "num", "model": "str"},
                    "enums": {"outcome": LOOPGATE_V4_OUTCOMES}},
    "trainloop_bridge": {"repo": "axon-forge", "required": {"session_id": "str", "outcome": "str",
                                                            "messages": "list"},
                         "enums": {"outcome": LOOPGATE_V4_OUTCOMES}},
    "fusen_headers": {"repo": "axon-forge", "required": {"x-fusen-tier": "str",
                                                         "x-fusen-trace-id": "str",
                                                         "x-fusen-resolved-model": "str"},
                      "enums": {}},
    "weightlab_ledger": {"repo": "ai-cere", "required": {"ts": "str", "adapter": "str",
                                                         "wrong_acc": "int", "loss": "num"},
                         "enums": {}},
}
_TYPES: dict[str, Callable[[Any], bool]] = {
    "str": lambda v: isinstance(v, str) and v != "",
    "num": lambda v: isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v),
    "int": lambda v: isinstance(v, int) and not isinstance(v, bool),
    "bool": lambda v: isinstance(v, bool),
    "list": lambda v: isinstance(v, list),
    "dict": lambda v: isinstance(v, dict),
}


class CrossRepoContractCanary:
    """#399: validate live JSON contracts across MiCode headers, Loopgate v4 string
    outcomes, trainloop_bridge, Fusen headers and the WeightLab ledger so silent
    schema-drift drops are caught within `sla_min` (30) minutes.

    Header contracts are matched case-insensitively. `check` validates one sample;
    `run_cycle` validates the newest samples per contract and tracks when each drift was
    first seen, so `detected_within_sla` can be asserted against the sample timestamps.
    """

    def __init__(self, contracts: dict[str, dict[str, Any]] | None = None,
                 sla_min: float = CONTRACT_SLA_MIN, cycle_min: float = 10.0) -> None:
        self.contracts = contracts or CONTRACTS
        self.sla_min = float(sla_min)
        self.cycle_min = float(cycle_min)
        self.first_seen: dict[str, dt.datetime] = {}
        self.history: list[dict[str, Any]] = []

    def check(self, name: str, sample: Any) -> list[dict[str, str]]:
        spec = self.contracts.get(name)
        if spec is None:
            return [{"field": "*", "kind": "unknown_contract", "detail": name}]
        if not isinstance(sample, dict):
            return [{"field": "*", "kind": "not_an_object", "detail": type(sample).__name__}]
        headers = name.endswith("headers")
        data = {str(k).lower(): v for k, v in sample.items()} if headers else sample
        bad: list[dict[str, str]] = []
        for field, tname in spec["required"].items():
            if field not in data:
                bad.append({"field": field, "kind": "missing", "detail": "required %s absent" % tname})
            elif not _TYPES[tname](data[field]):
                bad.append({"field": field, "kind": "type",
                            "detail": "expected %s got %s" % (tname, type(data[field]).__name__)})
        for field, allowed in spec.get("enums", {}).items():
            if field in data and isinstance(data[field], str) and data[field] not in allowed:
                bad.append({"field": field, "kind": "enum",
                            "detail": "%r not in %s" % (data[field], list(allowed))})
        return bad

    def run_cycle(self, samples: dict[str, Any], now: Any) -> dict[str, Any]:
        """`samples`: contract -> dict (or list of dicts, each with optional `_observed_at`)."""
        now = _utc(now)
        results: dict[str, Any] = {}
        for name in self.contracts:
            raw = samples.get(name)
            batch = raw if isinstance(raw, list) else ([raw] if raw is not None else [])
            if not batch:
                viol = [{"field": "*", "kind": "no_samples", "detail": "silent drop: no traffic observed"}]
                n = 0
            else:
                n = len(batch)
                viol = [dict(v, sample=i) for i, s in enumerate(batch) for v in self.check(name, s)]
            if viol:
                self.first_seen.setdefault(name, now)
            else:
                self.first_seen.pop(name, None)
            age = (now - self.first_seen[name]).total_seconds() / 60.0 if name in self.first_seen else 0.0
            results[name] = {"repo": self.contracts[name]["repo"], "ok": not viol, "samples": n,
                             "violations": viol, "drift_age_min": _r(age, 2),
                             "detected_within_sla": age <= self.sla_min}
        drifted = sorted(k for k, v in results.items() if not v["ok"])
        rep = {"at": _iso(now), "ok": not drifted, "drifted": drifted, "contracts": results,
               "sla_min": self.sla_min, "cycle_min": self.cycle_min,
               "cadence_meets_sla": self.cycle_min <= self.sla_min}
        self.history.append(rep)
        return rep

    @staticmethod
    def samples_from_jsonl(path: Any) -> dict[str, list[dict[str, Any]]]:
        """Group JSONL rows carrying a `contract` key into per-contract sample lists."""
        out: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for r in _load_jsonl(path):
            if r.get("contract"):
                out[str(r["contract"])].append(r.get("sample", {}))
        return dict(out)


# ===========================================================================
# #400 — ClosedLoopCoDesignCoordinator
# ===========================================================================

class ClosedLoopCoDesignCoordinator:
    """#400: map compilebench TMA bottlenecks and harnessbench token waste into
    prioritised axon-improve tasks and WeightLab curriculum updates, behind the
    `WrongAcc == 0` gate.

    The gate is hard: if any adapter reports `wrong_acc > 0` (or the figure is missing),
    curriculum updates are held (`gate_open: false`); axon-improve tasks are still listed
    because they are source patches that go through their own PR tests.
    """

    TMA_ACTIONS = {
        "backend_bound": ("memory/cache layout & loop tiling", "axon-improve: reduce memory stalls"),
        "frontend_bound": ("code size / inlining pressure", "axon-improve: shrink hot-path code"),
        "bad_speculation": ("branch mispredict hot spots", "axon-improve: branchless lowering"),
        "retiring": ("vectorisation headroom", "axon-improve: SIMD widen"),
    }

    def __init__(self, tma_floor_pct: float = 25.0, waste_floor_pct: float = 15.0,
                 max_tasks: int = 6) -> None:
        self.tma_floor_pct = float(tma_floor_pct)
        self.waste_floor_pct = float(waste_floor_pct)
        self.max_tasks = max(1, int(max_tasks))

    def tma_tasks(self, rows: Any) -> list[dict[str, Any]]:
        out = []
        for r in _rows(rows):
            tma = r.get("tma") if isinstance(r.get("tma"), dict) else {}
            cats = {k: _f(tma.get(k)) for k in self.TMA_ACTIONS if k in tma}
            if not cats:
                continue
            top = max(sorted(cats), key=lambda k: cats[k])
            if top == "retiring" or cats[top] < self.tma_floor_pct:
                continue            # retiring-dominant = healthy; below floor = noise
            target = str(r.get("target") or r.get("bench") or "unknown")
            slow = max(0.0, _f(r.get("slowdown_vs_c_x", r.get("slowdown_x", 1.0))) - 1.0)
            out.append({"kind": "axon-improve", "target": target, "bottleneck": top,
                        "share_pct": _r(cats[top], 2), "focus": self.TMA_ACTIONS[top][0],
                        "action": self.TMA_ACTIONS[top][1],
                        "priority": _r(cats[top] * (1.0 + slow), 3), "source": "compilebench_tma"})
        return out

    def waste_tasks(self, rows: Any) -> list[dict[str, Any]]:
        out = []
        for r in _rows(rows):
            used, ideal = _f(r.get("tokens_used")), _f(r.get("tokens_ideal", r.get("tokens_min")))
            if used <= 0 or ideal < 0 or ideal >= used:
                continue
            waste = 100.0 * (used - ideal) / used
            if waste < self.waste_floor_pct:
                continue
            out.append({"kind": "weightlab-curriculum", "harness": str(r.get("harness", "harness")),
                        "task": str(r.get("task", "task")), "waste_pct": _r(waste, 2),
                        "wasted_tokens": int(used - ideal),
                        "action": "add concise-trajectory curriculum slice for %s/%s" % (
                            r.get("harness", "harness"), r.get("task", "task")),
                        "priority": _r(waste * math.log1p(used - ideal) / 10.0, 3),
                        "source": "harnessbench_token_waste"})
        return out

    def coordinate(self, compilebench: Any, harnessbench: Any, wrong_acc: Any) -> dict[str, Any]:
        acc = _i(wrong_acc, -1) if wrong_acc is not None else -1
        gate_open = acc == 0
        improve = sorted(self.tma_tasks(compilebench), key=lambda t: (-t["priority"], t["target"]))
        curric = sorted(self.waste_tasks(harnessbench),
                        key=lambda t: (-t["priority"], t["harness"], t["task"]))
        held = [] if gate_open else curric
        live = curric if gate_open else []
        merged = sorted(improve + live, key=lambda t: -t["priority"])[:self.max_tasks]
        for n, t in enumerate(merged, 1):
            t["rank"] = n
        return {"gate": "WrongAcc==0", "wrong_acc": None if acc < 0 else acc, "gate_open": gate_open,
                "gate_reason": "ok" if gate_open else
                ("wrong_acc_missing" if acc < 0 else "wrong_acc=%d>0" % acc),
                "tasks": merged, "axon_improve": [t for t in merged if t["kind"] == "axon-improve"],
                "curriculum_updates": [t for t in merged if t["kind"] == "weightlab-curriculum"],
                "curriculum_held": held, "candidates": len(improve) + len(curric)}


# ===========================================================================
# CLI
# ===========================================================================

def _fixture_now() -> dt.datetime:
    return dt.datetime(2026, 1, 14, 12, 0, tzinfo=dt.timezone.utc)


def build_summary() -> dict[str, Any]:
    """Deterministic offline demo of all ten items (no network, no files written)."""
    now = _fixture_now()
    out: dict[str, Any] = {"wave": 4, "pillar": 10, "items": ITEMS}

    r = QueueAwareFleetRouter()
    r.observe("gpu0", 300, 2)
    r.observe("megapc-wsl", 420, 1)
    r.observe("cloud", 650, 0, usd_per_1k_tok=0.015)
    first = r.route(tokens=2000)
    r.observe("gpu0", 900, 9)
    r.observe("megapc-wsl", 950, 9)
    out["391"] = {"first": first["host"], "spill": r.route(tokens=2000)["host"], "stats": r.stats()}

    s = TOUElectricityJobScheduler()
    s.schedule({"job": "weightlab-nightly", "class": "weightlab", "duration_min": 120,
                "earliest": "2026-01-14T07:30:00Z"})
    out["392"] = s.report()

    agg = UnifiedLeaderboardAggregator(now=now)
    agg.add_compilebench([{"target": "fib", "speedup_x": 1.4}, {"target": "nbody", "speedup_x": 0.9}])
    agg.add_harnessbench([{"harness": "micode", "task": "swe", "pass_at_1_pct": 61.0}])
    agg.add_fusen_savings([{"usd": 0.4, "usd_baseline": 1.0, "route": "tier0"}])
    rsi = {"iteration": 300, "trend": "up", "WrongAcc": 0,
           "bottlenecks": [{"name": "fusen_decide_latency", "share_pct": 32.0, "severity": "high",
                            "kind": "perf"}, {"name": "weightlab_queue", "share_pct": 11.0}]}
    agg.add_rsi_loop_report(rsi)
    agg.add_service_sla([{"service": "fusen", "p95_ms": 42, "slo_ok": True}])
    out["393"] = agg.snapshot()

    tc = DistributedTraceCorrelator()
    tc.add_spans([{"trace_id": "t1", "stage": st, "span_id": st, "start_ms": 1000 + off, "duration_ms": d}
                  for st, off, d in (("micode", 0, 40), ("loopgate", 40, 20), ("fusen", 60, 30),
                                     ("cere", 90, 400), ("weightlab", 490, 60))])
    out["394"] = tc.waterfall("t1")

    pl = AutonomousPRProposalPlanner()
    pl.add_rsi_loop_report(rsi)
    out["395"] = pl.plan()["summary"]

    out["396"] = PreemptibleCloudBurstPlanner().plan(3_000_000_000)

    c = CanaryDeployController()
    c.start("router", "v4.1", baseline_p95_ms=100.0)
    for _ in range(CANARY_MIN_SAMPLES):
        c.sample("router", "v4.1", 101.0, True)
    c.promote("router", "v4.1")
    out["397"] = c.report()

    k = EngineeringEfficiencyKPI()
    k.add_merged_pr("2026-01-05T10:00:00Z", 4)
    k.add_loopgate_usd("2026-01-05T10:00:00Z", 8.0)
    k.add_nvml_wh("2026-01-05T10:00:00Z", 400.0)
    k.add_merged_pr("2026-01-12T10:00:00Z", 5)
    k.add_loopgate_usd("2026-01-12T10:00:00Z", 7.5)
    k.add_nvml_wh("2026-01-12T10:00:00Z", 380.0)
    out["398"] = k.report()

    cn = CrossRepoContractCanary()
    good = {"micode_headers": {"X-MiCode-Gen": "1", "X-MiCode-Session": "s"},
            "loopgate_v4": {"trace_id": "t", "outcome": "success", "usd": 0.1, "model": "m"},
            "trainloop_bridge": {"session_id": "s", "outcome": "failure", "messages": []},
            "fusen_headers": {"X-Fusen-Tier": "0", "X-Fusen-Trace-Id": "t", "X-Fusen-Resolved-Model": "m"},
            "weightlab_ledger": {"ts": "2026-01-14T12:00:00Z", "adapter": "a", "wrong_acc": 0, "loss": 0.2}}
    out["399"] = cn.run_cycle(good, now)

    co = ClosedLoopCoDesignCoordinator()
    out["400"] = co.coordinate(
        [{"target": "nbody", "slowdown_vs_c_x": 1.5, "tma": {"backend_bound": 55, "retiring": 20,
                                                              "frontend_bound": 15, "bad_speculation": 10}}],
        [{"harness": "micode", "task": "swe", "tokens_used": 10000, "tokens_ideal": 6000}], 0)
    return out


def self_test() -> dict[str, Any]:
    """Cheap invariant checks over the offline fixtures; deterministic, no I/O."""
    s = build_summary()
    checks = {
        "391_overflow_to_cloud_only_when_local_loaded":
            s["391"]["first"] != "cloud" and s["391"]["spill"] == "cloud",
        "392_blackout_and_offpeak":
            s["392"]["all_offpeak_and_outside_blackout"] and s["392"]["scheduled"] == 1,
        "393_all_pillars": not s["393"]["pillars_missing"],
        "394_bottleneck_cere": s["394"]["bottleneck"] == "cere" and s["394"]["total_ms"] == 550.0,
        "395_test_gated_draft_only": s["395"]["all_test_gated"] and s["395"]["all_draft_only"],
        "396_spot_burst_capped": s["396"]["action"] == "spot_burst" and s["396"]["within_cost_cap"],
        "397_canary_promoted": s["397"]["states"] == {"promoted": 1},
        "398_kpi_improving": s["398"]["usd_trend"]["direction"] == "improving",
        "399_contracts_ok": s["399"]["ok"],
        "400_gate_open": s["400"]["gate_open"] and bool(s["400"]["tasks"]),
    }
    # negative controls: the canary must catch drift and the blackout must refuse
    bad = CrossRepoContractCanary().check("loopgate_v4", {"trace_id": "t", "outcome": True, "usd": 1})
    checks["399_catches_drift"] = {"type", "missing"} <= {v["kind"] for v in bad}
    checks["392_blackout_refuses_start"] = in_blackout(dt.datetime(2026, 1, 14, 8, 0, tzinfo=dt.timezone.utc))
    return {"ok": all(checks.values()), "checks": checks,
            "passed": sum(1 for v in checks.values() if v), "total": len(checks)}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[1] if __doc__ else "")
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--summary", action="store_true", help="print offline demo of #391-#400 as JSON")
    g.add_argument("--self-test", action="store_true", help="run invariant checks; exit 1 on failure")
    args = ap.parse_args(argv)
    if args.summary:
        print(json.dumps(build_summary(), indent=2, sort_keys=True, default=str))
        return 0
    res = self_test()
    print(json.dumps(res, indent=2, sort_keys=True))
    return 0 if res["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
