#!/usr/bin/env python3
"""Pillar #6 — ROI-Driven UCB Meta-Scheduler (Dynamic Compute Allocation vs. Static Cron).

Reads rolling 7-day ledgers across all Axon/Loopgate/CERE RSI loops, computes:
  - Marginal verified capability gain (`WrongAcc == 0` promotions, superopt wins, new RLVR
    pairs, opened PRs, Brier/ECE improvements)
  - Compute cost (`GPU-kWh` estimated from Joules/wall time + `CPU-min`)
  - UCB1 priority score (`mean_roi + c * sqrt(ln(N) / max(1, n_i))`)
  - Host RAM/swap pressure guard (`/proc/meminfo`: throttles concurrency when swap > 85%)

Emits concrete scheduling directives (`boost` / `maintain` / `backoff_saturated`) into:
  - `/var/lib/axon-forge/telemetry/rsi_roi_schedule.json`
  - `/var/lib/axon-forge/telemetry/RSI_ROI_META_SCHEDULER.md`

Pure CPU, read-only against ledgers, NEVER touches GPU 0/1 or frozen baselines.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import os
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

SCHEMA_SCHEDULE = "axon.rsi_roi_meta_scheduler.schedule/1"
ET_TZ = ZoneInfo("America/New_York")
UTC_TZ = dt.timezone.utc

DEFAULT_TELEMETRY_DIR = Path("/var/lib/axon-forge/telemetry")
DEFAULT_SCHEDULE_OUT = DEFAULT_TELEMETRY_DIR / "rsi_roi_schedule.json"
DEFAULT_REPORT_OUT = DEFAULT_TELEMETRY_DIR / "RSI_ROI_META_SCHEDULER.md"

UCB_EXPLORATION_C = 0.75
SATURATED_ZERO_STREAK = 3
HIBERNATE_ZERO_STREAK = 20
SWAP_PRESSURE_PCT_THRESHOLD = 85.0


def _read_jsonl(path: Path, max_rows: int = 5000) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    try:
        with path.open("r", encoding="utf-8", errors="replace") as fh:
            for ln in fh:
                s = ln.strip()
                if not s:
                    continue
                try:
                    obj = json.loads(s)
                except ValueError:
                    continue
                if isinstance(obj, dict):
                    rows.append(obj)
    except OSError:
        return []
    return rows[-max_rows:]


def _parse_ts(row: dict[str, Any]) -> dt.datetime | None:
    for k in ("ts", "ts_utc", "finished_utc", "created_utc"):
        v = row.get(k)
        if isinstance(v, str) and v.strip():
            try:
                d = dt.datetime.fromisoformat(v.strip().replace("Z", "+00:00"))
                return d.astimezone(UTC_TZ) if d.tzinfo else d.replace(tzinfo=UTC_TZ)
            except ValueError:
                continue
    return None


def read_host_swap_pressure(meminfo_path: Path = Path("/proc/meminfo")) -> dict[str, Any]:
    total_kb = free_kb = mem_avail_kb = 0
    try:
        for ln in meminfo_path.read_text(encoding="utf-8").splitlines():
            parts = ln.split()
            if len(parts) < 2:
                continue
            if parts[0] == "SwapTotal:":
                total_kb = int(parts[1])
            elif parts[0] == "SwapFree:":
                free_kb = int(parts[1])
            elif parts[0] == "MemAvailable:":
                mem_avail_kb = int(parts[1])
    except OSError:
        pass
    used_kb = max(0, total_kb - free_kb)
    pct = round(100.0 * used_kb / total_kb, 2) if total_kb > 0 else 0.0
    mem_avail_gb = round(mem_avail_kb / (1024.0 * 1024.0), 2)
    # Cold anonymous pages sitting in swap on a host with abundant free RAM (>= 16 GB available)
    # are normal Linux pagecache behavior, not active OOM/swap thrashing pressure.
    swap_saturated = bool(pct >= SWAP_PRESSURE_PCT_THRESHOLD and mem_avail_gb < 16.0)
    return {
        "swap_total_mb": round(total_kb / 1024.0, 1),
        "swap_used_mb": round(used_kb / 1024.0, 1),
        "swap_used_pct": pct,
        "mem_available_gb": mem_avail_gb,
        "swap_saturated": swap_saturated,
    }


def _extract_loop_metrics(
    loop_name: str,
    rows: list[dict[str, Any]],
    *,
    default_cadence_min: int,
    gpu_loop: bool,
) -> dict[str, Any]:
    """Extract verified gain, compute cost, and trailing zero-gain streak for one loop."""
    n = len(rows)
    total_gain = 0.0
    total_gpu_kwh = 0.0
    total_cpu_min = 0.0
    gains_per_run: list[float] = []

    for r in rows:
        wall_ms = float(
            r.get("wall_ms")
            or (r.get("stage_timings_ms") or {}).get("total_ms")
            or 1000.0
        )
        total_cpu_min += max(0.001, wall_ms / 60000.0)
        res_block = r.get("resources") if isinstance(r.get("resources"), dict) else {}
        joules = float(res_block.get("est_gpu_energy_j") or r.get("est_gpu_energy_j") or 0.0)
        if joules > 0:
            total_gpu_kwh += joules / 3_600_000.0
        elif gpu_loop:
            total_gpu_kwh += (wall_ms / 3_600_000.0) * 0.15  # conservative 150W est

        gain = 0.0
        if loop_name in ("loopgate_rsi_fast", "loopgate_rsi_nightly"):
            ln = r.get("learning") if isinstance(r.get("learning"), dict) else {}
            if ln.get("promoted") is True and int(ln.get("wrong_acc", 0) or 0) == 0:
                gain += 5.0
            bd = ln.get("brier_delta")
            if isinstance(bd, (int, float)) and bd < -0.01 and loop_name == "loopgate_rsi_nightly":
                gain += min(2.0, abs(float(bd)) * 10.0)
        elif loop_name == "axon_superopt_worker":
            gain += float(r.get("wins_new") or r.get("verified_wins") or 0) * 3.0
        elif loop_name == "axon_gpu_superopt_worker":
            dapo_app = r.get("dapo_append") if isinstance(r.get("dapo_append"), dict) else {}
            appended = float(dapo_app.get("appended_new") or 0)
            promoted_or_dapo = float(r.get("wins_promoted") or r.get("dapo_written") or 0)
            accepted = (
                float(r.get("candidates_accepted") or 0)
                if str(r.get("status") or "") == "completed_verified" and int(r.get("wrong_acc_rejections") or 0) == 0
                else 0.0
            )
            gain += (promoted_or_dapo + appended) * 4.0 + (
                accepted * 0.5 if promoted_or_dapo == 0 and appended == 0 else 0.0
            )
        elif loop_name == "axon_archevolve":
            if int(r.get("wrong_acc") or 0) == 0:
                gain += float(r.get("new_niche_wins") or 0) * 4.0
        elif loop_name == "axon_recipe_evolve":
            if int(r.get("wrong_acc") or 0) == 0:
                promoted_n = float(r.get("promotions") or r.get("promoted_count") or (1 if r.get("promoted") else 0))
                gain += promoted_n * 6.0
        elif loop_name == "axon_metal_rsi":
            if int(r.get("wrong_acc") or 0) == 0 and str(r.get("status") or "") == "PASS":
                im = r.get("intake_merge") if isinstance(r.get("intake_merge"), dict) else {}
                ap = r.get("autopromote") if isinstance(r.get("autopromote"), dict) else {}
                hv4 = r.get("holdout_v4_from_scratch") if isinstance(r.get("holdout_v4_from_scratch"), dict) else {}
                gain += float(im.get("added") or 0) * 1.5
                if ap.get("promoted") is True:
                    gain += 3.0
                gain += float(hv4.get("passed_count") or 0) * 2.0
        elif loop_name == "axon_superopt_pr_factory":
            if str(r.get("status") or "") in ("pr_opened", "merged"):
                gain += 5.0
        elif loop_name == "cere_math_rsi":
            rlvr = r.get("rlvr_export") if isinstance(r.get("rlvr_export"), dict) else {}
            gain += float(rlvr.get("appended_new") or 0) * 2.0
        elif loop_name == "axon_looped_v5_rsi":
            if r.get("promoted") is True:
                gain += 6.0
            gain += float(r.get("new_pairs_delta") or 0) * 0.05
        elif loop_name == "on_policy_rlvr":
            gain += float(r.get("pairs_emitted") or 0) * 2.5
        elif loop_name == "autoresearch_axon":
            if r.get("auto_graduated") or r.get("keep_or_revert") == "revert":
                gain += 1.0
        elif loop_name == "autoresearch_micode":
            if not r.get("ceiling_saturated"):
                gain += 1.0
        elif loop_name == "axon_cyber_rsi":
            if int(r.get("wrong_acc") or 0) == 0 and r.get("gate_pass") is not False:
                g_val = float(r.get("gain") or 0.0)
                if g_val <= 0.0 and r.get("improved") is True:
                    g_val = 2.0
                gain += g_val
        elif loop_name == "axon_cyber_discovery":
            if int(r.get("wrong_acc") or 0) == 0:
                g_val = float(r.get("gain") or 0.0)
                if g_val <= 0.0 and int(r.get("proposals_emitted") or 0) > 0:
                    g_val = float(r.get("proposals_emitted") or 0) * 1.5
                gain += g_val
        gains_per_run.append(gain)
        total_gain += gain

    zero_streak = 0
    for g in reversed(gains_per_run):
        if g <= 0.0:
            zero_streak += 1
        else:
            break

    mean_gain = total_gain / max(1, n)
    cost_units = (total_gpu_kwh * 100.0) + (total_cpu_min * 0.1) + 0.05
    roi = total_gain / cost_units
    return {
        "loop": loop_name,
        "runs_7d": n,
        "gpu_loop": gpu_loop,
        "default_cadence_min": default_cadence_min,
        "total_verified_gain": round(total_gain, 3),
        "mean_gain_per_run": round(mean_gain, 4),
        "total_gpu_kwh": round(total_gpu_kwh, 6),
        "total_cpu_min": round(total_cpu_min, 3),
        "roi_score": round(roi, 4),
        "zero_gain_streak": zero_streak,
    }


def compute_roi_schedule(
    *,
    telemetry_dir: Path = DEFAULT_TELEMETRY_DIR,
    now_utc: dt.datetime | None = None,
    window_days: int = 7,
    meminfo_path: Path = Path("/proc/meminfo"),
    schedule_out: Path | None = None,
    report_out: Path | None = None,
    dry_run: bool = False,
    paper_catalog_path: Path | None = None,
) -> dict[str, Any]:
    """Compute UCB1 ROI priority rankings and dynamic backoff/boost directives across RSI loops."""
    now = now_utc or dt.datetime.now(UTC_TZ)
    cutoff = now - dt.timedelta(days=max(1, int(window_days)))
    ts_utc = now.strftime("%Y-%m-%dT%H:%M:%SZ")
    ts_et = now.astimezone(ET_TZ).strftime("%Y-%m-%d %H:%M:%S %Z")
    tdir = Path(telemetry_dir)

    def _recent_path(path: Path, filt: Any = None) -> list[dict[str, Any]]:
        rows = _read_jsonl(path)
        out = []
        for r in rows:
            ts = _parse_ts(r)
            if ts is not None and ts < cutoff:
                continue
            if filt is not None and not filt(r):
                continue
            out.append(r)
        return out

    def _recent(fname: str, filt: Any = None) -> list[dict[str, Any]]:
        return _recent_path(tdir / fname, filt=filt)

    loop_specs: list[tuple[str, list[dict[str, Any]], int, bool]] = [
        ("loopgate_rsi_fast", _recent("rsi_cycle_ledger.jsonl", lambda r: r.get("mode") == "fast"), 30, False),
        ("loopgate_rsi_nightly", _recent("rsi_cycle_ledger.jsonl", lambda r: r.get("mode") == "nightly"), 180, True),
        ("axon_superopt_worker", _recent("superopt_worker_ledger.jsonl"), 180, False),
        ("axon_gpu_superopt_worker", _recent("gpu_superopt_worker_ledger.jsonl"), 1440, True),
        ("axon_metal_rsi", _recent_path(tdir.parent / "metal_rsi" / "compounding_history.jsonl"), 60, True),
        ("axon_superopt_pr_factory", _recent("superopt_pr_factory_ledger.jsonl"), 360, False),
        ("axon_archevolve", _recent("archevolve_rsi_ledger.jsonl"), 120, False),
        ("axon_recipe_evolve", _recent("recipe_evolve_ledger.jsonl"), 360, True),
        ("cere_math_rsi", _recent("cere_math_rsi_ledger.jsonl"), 180, False),
        ("axon_looped_v5_rsi", _recent("looped_rsi_ledger.jsonl"), 180, True),
        ("on_policy_rlvr", _recent("on_policy_rlvr_ledger.jsonl"), 180, True),
        ("autoresearch_axon", _recent("autoresearch_axon_ledger.jsonl"), 60, False),
        ("autoresearch_micode", _recent("autoresearch_micode_ledger.jsonl"), 60, False),
        ("axon_cyber_rsi", _recent("axon_cyber_rsi_ledger.jsonl"), 60, True),
        ("axon_cyber_discovery", _recent("axon_cyber_discovery_ledger.jsonl"), 180, False),
    ]

    metrics = [
        _extract_loop_metrics(name, rows, default_cadence_min=cad, gpu_loop=gpu)
        for name, rows, cad, gpu in loop_specs
    ]
    total_runs = max(2, sum(m["runs_7d"] for m in metrics))
    swap_info = read_host_swap_pressure(meminfo_path)

    ranked: list[dict[str, Any]] = []
    for m in metrics:
        n_i = max(1, int(m["runs_7d"]))
        ucb = m["roi_score"] + UCB_EXPLORATION_C * math.sqrt(math.log(total_runs) / n_i)
        if m["zero_gain_streak"] >= HIBERNATE_ZERO_STREAK and m["runs_7d"] >= HIBERNATE_ZERO_STREAK:
            directive = "hibernate_exhausted"
            rec_cadence = 1440
            attention_mode = "hibernate_exhausted"
            reason = f'zero_gain_streak={m["zero_gain_streak"]}>={HIBERNATE_ZERO_STREAK}_hibernated'
        elif m["zero_gain_streak"] >= SATURATED_ZERO_STREAK and m["runs_7d"] >= SATURATED_ZERO_STREAK:
            directive = "backoff_saturated"
            rec_cadence = min(1440, m["default_cadence_min"] * 3)
            reason = f"zero_gain_streak={m['zero_gain_streak']}>={SATURATED_ZERO_STREAK}"
        elif m["roi_score"] >= 1.5:
            directive = "boost"
            rec_cadence = max(30, m["default_cadence_min"] // 2)
            reason = f"high_marginal_roi={m['roi_score']:.2f}"
        elif m["runs_7d"] == 0:
            directive = "explore_cold_start"
            rec_cadence = m["default_cadence_min"]
            reason = "unexplored_7d_window"
        else:
            directive = "maintain"
            rec_cadence = m["default_cadence_min"]
            reason = "steady_state"

        if swap_info["swap_saturated"] and m["gpu_loop"] and directive == "boost":
            directive = "maintain_swap_capped"
            rec_cadence = m["default_cadence_min"]
            reason += "; swap_saturated>=85%"

        if directive == "boost":
            if m["roi_score"] >= 5.0:
                attention_mode = "burst"
                burst_cadence = max(15, m["default_cadence_min"] // 4)
            else:
                attention_mode = "burst"
                burst_cadence = max(30, m["default_cadence_min"] // 2)
            rec_cadence = burst_cadence
        elif directive == "backoff_saturated":
            attention_mode = "backoff_saturated"
        elif directive == "hibernate_exhausted":
            attention_mode = "hibernate_exhausted"
        elif directive == "explore_cold_start":
            attention_mode = "explore"
        else:
            attention_mode = "steady"

        ranked.append(
            {
                **m,
                "ucb_priority": round(ucb, 4),
                "directive": directive,
                "recommended_cadence_min": rec_cadence,
                "attention_mode": attention_mode,
                "reason": reason,
            }
        )

    ranked.sort(key=lambda x: (-x["ucb_priority"], x["loop"]))
    max_gpu0_concurrency = 1 if swap_info["swap_saturated"] else 2

    # --- Attention Schema (AST) tracking layer ---
    _PAPER_QUEUE_BY_LOOP: dict[str, str] = {
        "axon_archevolve": "axon_archevolve",
        "axon_recipe_evolve": "on_policy_rlvr",
        "cere_math_rsi": "cere_math_rsi",
        "axon_superopt_worker": "compilebench_metalbench",
        "axon_metal_rsi": "compilebench_metalbench",
        "axon_superopt_pr_factory": "compilebench_metalbench",
        "autoresearch_micode": "micode_coding_tkg",
        "loopgate_rsi_fast": "micode_coding_tkg",
        "loopgate_rsi_nightly": "micode_coding_tkg",
        "axon_cyber_rsi": "axon_cyber_rsi",
        "axon_cyber_discovery": "axon_cyber_discovery",
    }
    _DEFAULT_QUEUE_KEY = "axon_archevolve"

    # --- EvolveGovernor state bridge (fail-open) ---
    _GOVERNOR_LOOP_MAP: dict[str, str] = {
        "axon_archevolve": "ArchEvolve",
        "axon_momevolve": "MoMEvolve",
        "axon_stratevolve": "StratEvolve",
    }
    evolve_governor_bridge: dict[str, Any] = {
        "loaded": False, "stalled_below_ceiling": [], "saturated_at_ceiling": [], "hibernated_loops": [],
        "benchmark_hardening_recommended": [],
    }
    governor_by_loop: dict[str, dict[str, Any]] = {}
    try:
        _g = json.loads((tdir / "EVOLVE_GOVERNOR_STATE.json").read_text(encoding="utf-8"))
        if isinstance(_g, dict):
            evolve_governor_bridge["loaded"] = True
            _src = _g.get('engines') if isinstance(_g.get('engines'), dict) else _g
            for _k, _v in _src.items():
                if isinstance(_v, dict):
                    governor_by_loop[_k] = _v
                    _cs = str(_v.get('ceiling_status') or '').strip().lower()
                    if _cs == 'stalled_below_ceiling':
                        evolve_governor_bridge["stalled_below_ceiling"].append(_k)
                    elif _cs == 'saturated_at_ceiling':
                        evolve_governor_bridge["saturated_at_ceiling"].append(_k)
                    if _v.get("governor_hibernated"):
                        evolve_governor_bridge["hibernated_loops"].append(_k)
                    if _v.get('benchmark_hardening_recommended') is True:
                        evolve_governor_bridge["benchmark_hardening_recommended"].append(_k)
    except (OSError, ValueError, KeyError):
        pass
    for _r in ranked:
        _gname = _GOVERNOR_LOOP_MAP.get(_r["loop"])
        if _gname and _gname in governor_by_loop:
            _gv = governor_by_loop[_gname]
            _r["govern_mode"] = _gv.get("govern_mode") or _gv.get("mode")
            _r["govern_ceiling_status"] = _gv.get("ceiling_status")
            _r["govern_voi_share"] = _gv.get("voi_share")

    paper_queue: dict[str, list[str]] = {}
    top_code_backed: list[str] = []

    def _as_paper_ids(items: list[Any]) -> list[str]:
        ids: list[str] = []
        for item in items:
            if isinstance(item, dict) and "paper_id" in item:
                ids.append(str(item["paper_id"]))
            else:
                ids.append(str(item))
        return ids

    pq_path = tdir / "rsi_paper_intake_queue.json"
    try:
        pq_raw = json.loads(pq_path.read_text(encoding="utf-8"))
        if isinstance(pq_raw, dict):
            nested = pq_raw.get("by_rsi_loop")
            if isinstance(nested, dict):
                # Production nested schema: {"by_rsi_loop": {loop_key: [paper_ids]}}
                for k, v in nested.items():
                    if isinstance(v, list):
                        paper_queue[k] = _as_paper_ids(v)
                if isinstance(pq_raw.get("top_code_backed"), list):
                    top_code_backed = _as_paper_ids(pq_raw["top_code_backed"])
            # Flat legacy/test schema: top-level {loop_key: [paper_ids]}
            for k, v in pq_raw.items():
                if isinstance(v, list) and k not in paper_queue:
                    paper_queue[k] = _as_paper_ids(v)
    except (OSError, ValueError, KeyError):
        pass

    # Best-effort paper catalog lookup: {paper_id: title}.
    # Hermetic: only read the host NAS catalog when explicitly asked or when
    # running against the default telemetry dir.
    title_by_id: dict[str, str] = {}
    catalog_path = paper_catalog_path if paper_catalog_path is not None else (
        Path("/mnt/nas/AI-Dev/research/daily_papers/catalog.jsonl") if tdir == DEFAULT_TELEMETRY_DIR else None
    )
    if catalog_path is not None:
        try:
            for row in _read_jsonl(catalog_path):
                pid = row.get("paper_id") or row.get("id")
                title = row.get("title") or ""
                if pid and title:
                    title_by_id[str(pid)] = str(title)
        except (OSError, ValueError):
            pass

    burst_loops = [r["loop"] for r in ranked if r["attention_mode"] == "burst"]
    saturated_loops = [r["loop"] for r in ranked if r["attention_mode"] == "backoff_saturated"]

    total_all_runs = sum(r["runs_7d"] for r in ranked)
    attention_concentration_hhi = 0.0
    if total_all_runs > 0:
        attention_concentration_hhi = sum(
            (r["runs_7d"] / total_all_runs) ** 2 for r in ranked
        )

    gain_burst_steady = sum(
        r["total_verified_gain"] for r in ranked if r["attention_mode"] in ("burst", "steady")
    )
    gain_all = sum(r["total_verified_gain"] for r in ranked)
    voi_efficiency_ratio = round(gain_burst_steady / max(1e-6, gain_all), 4)

    outer_loop_triggers: list[dict[str, Any]] = []
    for r in ranked:
        if r["attention_mode"] == "backoff_saturated":
            qkey = _PAPER_QUEUE_BY_LOOP.get(r["loop"], _DEFAULT_QUEUE_KEY)
            papers = (paper_queue.get(qkey) or top_code_backed)[:3]
            outer_loop_triggers.append({
                "loop": r["loop"],
                "trigger_reason": f"zero_gain_streak={r['zero_gain_streak']}, attention_mode=backoff_saturated",
                "action": "synthesize_new_candidates_from_papers",
                "recommended_papers": papers,
                "recommended_paper_details": [
                    {"paper_id": pid, "title": title_by_id.get(pid, "")} for pid in papers
                ],
            })
        elif r["attention_mode"] == "explore" and r["runs_7d"] == 0:
            qkey = _PAPER_QUEUE_BY_LOOP.get(r["loop"], _DEFAULT_QUEUE_KEY)
            papers = (paper_queue.get(qkey) or top_code_backed)[:3]
            outer_loop_triggers.append({
                "loop": r["loop"],
                "trigger_reason": "explore_cold_start with 0 runs in 7d window",
                "action": "synthesize_new_candidates_from_papers",
                "recommended_papers": papers,
                "recommended_paper_details": [
                    {"paper_id": pid, "title": title_by_id.get(pid, "")} for pid in papers
                ],
            })

    attention_schema = {
        "burst_loops": burst_loops,
        "saturated_loops": saturated_loops,
        "attention_concentration_hhi": round(attention_concentration_hhi, 4),
        "voi_efficiency_ratio": voi_efficiency_ratio,
        "outer_loop_triggers": outer_loop_triggers,
    }

    schedule = {
        "schema": SCHEMA_SCHEDULE,
        "ts_utc": ts_utc,
        "ts_et": ts_et,
        "window_days": window_days,
        "host_memory": swap_info,
        "max_gpu0_concurrency": max_gpu0_concurrency,
        "boosted_loops": [r["loop"] for r in ranked if r["directive"] == "boost"],
        "backed_off_loops": [r["loop"] for r in ranked if r["directive"] in ("backoff_saturated", "hibernate_exhausted")],
        "evolve_governor_bridge": evolve_governor_bridge,
        "attention_schema": attention_schema,
        "loops": ranked,
    }

    s_out = schedule_out or (tdir / "rsi_roi_schedule.json")
    r_out = report_out or (tdir / "RSI_ROI_META_SCHEDULER.md")
    if not dry_run:
        tdir.mkdir(parents=True, exist_ok=True)
        stmp = s_out.with_suffix(f".json.tmp.{os.getpid()}")
        stmp.write_text(json.dumps(schedule, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        os.replace(stmp, s_out)

        lines = [
            "# Axon RSI ROI-Driven UCB Meta-Scheduler",
            "",
            f"- **Generated (ET):** `{ts_et}` (`{ts_utc}`) | **Window:** `{window_days}d`",
            f"- **Host Swap Pressure:** `{swap_info['swap_used_mb']} / {swap_info['swap_total_mb']} MB` (`{swap_info['swap_used_pct']}%`, saturated=`{swap_info['swap_saturated']}`) | `max_gpu0_concurrency={max_gpu0_concurrency}`",
            f"- **Boosted:** `{', '.join(schedule['boosted_loops']) or 'none'}` | **Backed Off (Saturated):** `{', '.join(schedule['backed_off_loops']) or 'none'}`",
            "",
            "| Rank | Loop | Runs (7d) | Gain | GPU kWh | ROI | UCB Priority | Zero Streak | Directive | Cadence (min) |",
            "|---:|---|---:|---:|---:|---:|---:|---:|---|---:|",
        ]
        for idx, r in enumerate(ranked, 1):
            lines.append(
                f"| {idx} | `{r['loop']}` | {r['runs_7d']} | {r['total_verified_gain']:.2f} | "
                f"{r['total_gpu_kwh']:.4f} | {r['roi_score']:.3f} | **{r['ucb_priority']:.3f}** | "
                f"{r['zero_gain_streak']} | `{r['directive']}` | {r['default_cadence_min']} -> {r['recommended_cadence_min']} |"
            )

        # Attention Schema & Outer-Loop Triggers section
        lines.extend([
            "",
            "## Attention Schema & Outer-Loop Triggers",
            "",
            f"- **Burst loops:** `{', '.join(attention_schema['burst_loops']) or 'none'}`",
            f"- **Saturated loops:** `{', '.join(attention_schema['saturated_loops']) or 'none'}`",
            f"- **Attention concentration (HHI):** `{attention_schema['attention_concentration_hhi']:.4f}`",
            f"- **VOI efficiency ratio:** `{attention_schema['voi_efficiency_ratio']:.4f}`",
            "",
        ])
        if attention_schema["outer_loop_triggers"]:
            lines.append("| Loop | Trigger Reason | Action | Recommended Papers |")
            lines.append("|---|---|---|---|")
            for trig in attention_schema["outer_loop_triggers"]:
                paper_cells = []
                for p in trig["recommended_papers"]:
                    detail = next(
                        (d for d in trig.get("recommended_paper_details", []) if d.get("paper_id") == p),
                        None,
                    )
                    title = (detail or {}).get("title") or ""
                    if title:
                        paper_cells.append(f"`{p}` ({title[:48]})")
                    else:
                        paper_cells.append(f"`{p}`")
                papers_str = ", ".join(paper_cells) or "none"
                lines.append(
                    f"| `{trig['loop']}` | {trig['trigger_reason']} | `{trig['action']}` | {papers_str} |"
                )
        else:
            lines.append("_No outer-loop triggers active._")

        rtmp = r_out.with_suffix(f".md.tmp.{os.getpid()}")
        rtmp.write_text("\n".join(lines) + "\n", encoding="utf-8")
        os.replace(rtmp, r_out)
    return schedule


class _SelfTest(unittest.TestCase):
    def test_ucb_ranking_backoff_and_swap_guard(self) -> None:
        now = dt.datetime(2026, 12, 5, 6, 0, tzinfo=UTC_TZ)
        with tempfile.TemporaryDirectory(prefix="roi_meta_") as td:
            tmp = Path(td)
            # Saturated cere_math_rsi (4 zero-new runs)
            (tmp / "cere_math_rsi_ledger.jsonl").write_text(
                "\n".join(
                    json.dumps({"ts_utc": now.strftime("%Y-%m-%dT%H:%M:%SZ"), "wall_ms": 500, "rlvr_export": {"appended_new": 0}})
                    for _ in range(4)
                )
                + "\n",
                encoding="utf-8",
            )
            # High-ROI on_policy_rlvr
            (tmp / "on_policy_rlvr_ledger.jsonl").write_text(
                json.dumps({"ts_utc": now.strftime("%Y-%m-%dT%H:%M:%SZ"), "wall_ms": 2000, "pairs_emitted": 6}) + "\n",
                encoding="utf-8",
            )
            # Verified GPU superopt worker (schema uses candidates_accepted + dapo_append)
            (tmp / "gpu_superopt_worker_ledger.jsonl").write_text(
                json.dumps({
                    "ts_utc": now.strftime("%Y-%m-%dT%H:%M:%SZ"),
                    "status": "completed_verified",
                    "candidates_accepted": 8,
                    "wrong_acc_rejections": 0,
                    "dapo_append": {"appended_new": 0},
                }) + "\n",
                encoding="utf-8",
            )
            # Archevolve RSI: 2 niche wins, wrong_acc=0
            (tmp / "archevolve_rsi_ledger.jsonl").write_text(
                json.dumps({"ts_utc": now.strftime("%Y-%m-%dT%H:%M:%SZ"), "wall_ms": 1200, "wrong_acc": 0, "new_niche_wins": 2}) + "\n",
                encoding="utf-8",
            )
            mem = tmp / "meminfo"
            mem.write_text("MemAvailable: 60000000 kB\nSwapTotal: 8000000 kB\nSwapFree: 4000000 kB\n", encoding="utf-8")
            # Synthetic paper intake queue for attention schema
            (tmp / "rsi_paper_intake_queue.json").write_text(
                json.dumps({
                    "cere_math_rsi": ["paper_001", "paper_002", "paper_003", "paper_004"],
                    "axon_archevolve": ["ax_paper_01", "ax_paper_02"],
                    "compilebench_metalbench": ["cb_paper_01"],
                    "micode_coding_tkg": ["mc_paper_01", "mc_paper_02"],
                }) + "\n",
                encoding="utf-8",
            )
            sched = compute_roi_schedule(telemetry_dir=tmp, now_utc=now, meminfo_path=mem)
            by_name = {r["loop"]: r for r in sched["loops"]}
            self.assertEqual(by_name["cere_math_rsi"]["directive"], "backoff_saturated")
            self.assertEqual(by_name["on_policy_rlvr"]["directive"], "boost")
            self.assertGreater(by_name["on_policy_rlvr"]["ucb_priority"], by_name["cere_math_rsi"]["ucb_priority"])
            self.assertGreater(by_name["axon_gpu_superopt_worker"]["total_verified_gain"], 0.0)
            self.assertEqual(by_name["axon_gpu_superopt_worker"]["zero_gain_streak"], 0)
            self.assertIn("axon_metal_rsi", by_name)
            self.assertIn("axon_archevolve", by_name)
            self.assertGreater(by_name["axon_archevolve"]["total_verified_gain"], 0.0)
            self.assertEqual(by_name["axon_archevolve"]["zero_gain_streak"], 0)

            # Attention schema assertions
            self.assertIn("attention_schema", sched)
            self.assertEqual(by_name["on_policy_rlvr"]["attention_mode"], "burst")

            trig_loops = [t["loop"] for t in sched["attention_schema"]["outer_loop_triggers"]]
            self.assertIn("cere_math_rsi", trig_loops)
            cere_trig = next(t for t in sched["attention_schema"]["outer_loop_triggers"] if t["loop"] == "cere_math_rsi")
            self.assertEqual(cere_trig["recommended_papers"], ["paper_001", "paper_002", "paper_003"])

    def test_hibernate_exhausted_and_governor_bridge(self) -> None:
        now = dt.datetime(2026, 12, 5, 6, 0, tzinfo=UTC_TZ)
        with tempfile.TemporaryDirectory(prefix="roi_hibernate_") as td:
            tmp = Path(td)
            ts = now.strftime("%Y-%m-%dT%H:%M:%SZ")
            (tmp / "archevolve_rsi_ledger.jsonl").write_text(
                "\n".join(json.dumps({"ts_utc": ts, "wall_ms": 500, "wrong_acc": 0, "new_niche_wins": 0}) for _ in range(20)) + "\n",
                encoding="utf-8",
            )
            (tmp / "EVOLVE_GOVERNOR_STATE.json").write_text(json.dumps({
                "ArchEvolve": {"govern_mode": "hibernate", "ceiling_status": "stalled_below_ceiling", "voi_share": 0.42, "governor_hibernated": True},
                "MoMEvolve": {"govern_mode": "saturated", "ceiling_status": "saturated_at_ceiling", "voi_share": 0.1},
            }), encoding="utf-8")
            mem = tmp / "meminfo"
            mem.write_text("MemAvailable: 60000000 kB\nSwapTotal: 8000000 kB\nSwapFree: 4000000 kB\n", encoding="utf-8")
            sched = compute_roi_schedule(telemetry_dir=tmp, now_utc=now, meminfo_path=mem)
            by_name = {r["loop"]: r for r in sched["loops"]}
            self.assertEqual(by_name["axon_archevolve"]["directive"], "hibernate_exhausted")
            self.assertEqual(by_name["axon_archevolve"]["recommended_cadence_min"], 1440)
            self.assertEqual(by_name["axon_archevolve"]["attention_mode"], "hibernate_exhausted")
            self.assertEqual(by_name["axon_archevolve"]["govern_mode"], "hibernate")
            self.assertEqual(by_name["axon_archevolve"]["govern_ceiling_status"], "stalled_below_ceiling")
            self.assertEqual(by_name["axon_archevolve"]["govern_voi_share"], 0.42)
            bridge = sched["evolve_governor_bridge"]
            self.assertTrue(bridge["loaded"])
            self.assertIn("ArchEvolve", bridge["stalled_below_ceiling"])
            self.assertIn("MoMEvolve", bridge["saturated_at_ceiling"])
            self.assertIn("ArchEvolve", bridge["hibernated_loops"])

    def test_nested_production_governor_schema(self) -> None:
        now = dt.datetime(2026, 12, 5, 6, 0, tzinfo=UTC_TZ)
        with tempfile.TemporaryDirectory(prefix="roi_gov_nested_") as td:
            tmp = Path(td)
            (tmp / "EVOLVE_GOVERNOR_STATE.json").write_text(json.dumps({
                'schema': 'axon.evolve_governor/1',
                'engines': {
                    'ArchEvolve': {'mode': 'FRONTIER_MUTATE', 'ceiling_status': 'STALLED_BELOW_CEILING'},
                    'EvalEvolve': {'mode': 'SATURATED_HOLD', 'ceiling_status': 'SATURATED_AT_CEILING', 'benchmark_hardening_recommended': True},
                },
            }), encoding="utf-8")
            mem = tmp / "meminfo"
            mem.write_text("MemAvailable: 60000000 kB\nSwapTotal: 8000000 kB\nSwapFree: 4000000 kB\n", encoding="utf-8")
            sched = compute_roi_schedule(telemetry_dir=tmp, now_utc=now, meminfo_path=mem)
            bridge = sched["evolve_governor_bridge"]
            self.assertTrue(bridge["loaded"])
            self.assertIn("ArchEvolve", bridge["stalled_below_ceiling"])
            self.assertIn("EvalEvolve", bridge["saturated_at_ceiling"])
            self.assertIn("EvalEvolve", bridge["benchmark_hardening_recommended"])
            by_name = {r["loop"]: r for r in sched["loops"]}
            self.assertEqual(by_name["axon_archevolve"]["govern_mode"], "FRONTIER_MUTATE")

    def test_recipe_evolve_promotions_gain(self) -> None:
        # Ledger rows logging 'promotions' are credited properly
        rows = [{"promotions": 3, "wrong_acc": 0, "wall_ms": 1000}]
        res = _extract_loop_metrics(
            "axon_recipe_evolve",
            rows,
            default_cadence_min=60,
            gpu_loop=False,
        )
        self.assertEqual(res["total_verified_gain"], 18.0)

    def test_nested_paper_queue_and_catalog_titles(self) -> None:
        now = dt.datetime(2026, 12, 5, 6, 0, tzinfo=UTC_TZ)
        with tempfile.TemporaryDirectory(prefix="roi_nested_pq_") as td:
            tmp = Path(td)
            # Saturated cere_math_rsi (4 zero-new runs)
            (tmp / "cere_math_rsi_ledger.jsonl").write_text(
                "\n".join(
                    json.dumps({"ts_utc": now.strftime("%Y-%m-%dT%H:%M:%SZ"), "wall_ms": 500, "rlvr_export": {"appended_new": 0}})
                    for _ in range(4)
                )
                + "\n",
                encoding="utf-8",
            )
            mem = tmp / "meminfo"
            mem.write_text("MemAvailable: 60000000 kB\nSwapTotal: 8000000 kB\nSwapFree: 4000000 kB\n", encoding="utf-8")
            # Production nested intake-queue schema
            (tmp / "rsi_paper_intake_queue.json").write_text(
                json.dumps({
                    "schema": "axon.rsi_paper_intake_queue/1",
                    "by_rsi_loop": {
                        "cere_math_rsi": ["arxiv:2612.00001", "arxiv:2612.00002"],
                    },
                    "top_code_backed": ["arxiv:2612.99999"],
                })
                + "\n",
                encoding="utf-8",
            )
            catalog = tmp / "catalog.jsonl"
            catalog.write_text(
                json.dumps({"paper_id": "arxiv:2612.00001", "title": "Modular Arithmetic for Zero-Gain Loops"}) + "\n"
                + json.dumps({"paper_id": "arxiv:2612.00002", "title": "Candidate Synthesis via Curvature Bounds"}) + "\n",
                encoding="utf-8",
            )
            report = tmp / "RSI_ROI_META_SCHEDULER.md"
            sched = compute_roi_schedule(
                telemetry_dir=tmp,
                now_utc=now,
                meminfo_path=mem,
                paper_catalog_path=catalog,
                report_out=report,
            )
            trig = next(
                t for t in sched["attention_schema"]["outer_loop_triggers"] if t["loop"] == "cere_math_rsi"
            )
            # Nested schema resolves cleanly (no "none") for a saturated loop
            self.assertEqual(
                trig["recommended_papers"], ["arxiv:2612.00001", "arxiv:2612.00002"]
            )
            details = {d["paper_id"]: d["title"] for d in trig["recommended_paper_details"]}
            self.assertEqual(details["arxiv:2612.00001"], "Modular Arithmetic for Zero-Gain Loops")
            self.assertEqual(details["arxiv:2612.00002"], "Candidate Synthesis via Curvature Bounds")
            # Unknown paper still gets an entry with empty title
            self.assertEqual(trig["recommended_paper_details"][0]["title"], "Modular Arithmetic for Zero-Gain Loops")
            md = report.read_text(encoding="utf-8")
            self.assertIn("`arxiv:2612.00001` (Modular Arithmetic for Zero-Gain Loops)", md)
            self.assertNotIn("none", md.split("Recommended Papers")[1] if "Recommended Papers" in md else "")

            # Fallback: loop key absent -> top_code_backed used instead of empty
            (tmp / "rsi_paper_intake_queue.json").write_text(
                json.dumps({
                    "schema": "axon.rsi_paper_intake_queue/1",
                    "by_rsi_loop": {},
                    "top_code_backed": ["arxiv:2612.99999"],
                })
                + "\n",
                encoding="utf-8",
            )
            sched2 = compute_roi_schedule(
                telemetry_dir=tmp, now_utc=now, meminfo_path=mem, dry_run=True
            )
            trig2 = next(
                t for t in sched2["attention_schema"]["outer_loop_triggers"] if t["loop"] == "cere_math_rsi"
            )
            self.assertEqual(trig2["recommended_papers"], ["arxiv:2612.99999"])


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="ROI-Driven UCB Meta-Scheduler for Axon RSI Loops")
    ap.add_argument("--telemetry-dir", type=Path, default=DEFAULT_TELEMETRY_DIR)
    ap.add_argument("--window-days", type=int, default=7)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args(argv)
    if args.self_test:
        suite = unittest.defaultTestLoader.loadTestsFromTestCase(_SelfTest)
        r = unittest.TextTestRunner(verbosity=1).run(suite)
        return 0 if r.wasSuccessful() else 1
    sched = compute_roi_schedule(
        telemetry_dir=args.telemetry_dir,
        window_days=args.window_days,
        dry_run=args.dry_run,
    )
    print(json.dumps(sched, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
