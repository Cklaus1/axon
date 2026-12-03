#!/usr/bin/env python3
"""
Hourly Rate Metrics Sweep (`axon.hourly_sweep/1`).

Aggregates the last 24h, bucketed by UTC hour, from:
  - `rsi_cycle_ledger.jsonl`                       (Brier / ECE / loss velocity)
  - `autoresearch_{axon,micode}_ledger.jsonl`      (Axon compile latency)
  - Loopgate `turnrefs-*.jsonl` / `tool-joins-*.jsonl` / `preference-pairs-*.jsonl` (if readable)

Per hour: turns/hr, local-route %, cache-read %, tool-error %, max_tokens/hr, DPO pairs/hr,
Brier/ECE/loss velocity, and roofline utilisation % against theoretical hardware limits.

Writes `HOURLY_METRICS_SWEEP.md` and appends one `axon.hourly_sweep/1` row to
`hourly_metrics_ledger.jsonl`. Every input is optional (fail-soft).
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import re
import statistics
import sys
from pathlib import Path
from typing import Any, Iterable

SCHEMA = "axon.hourly_sweep/1"
DEFAULT_TELEMETRY_DIR = Path("/var/lib/axon-forge/telemetry")
DEFAULT_TRAINING_DIR = Path(
    os.environ.get("TRAINLOOP_DATA_DIR", str(Path.home() / ".claude-code-router" / "training-data"))
)
DEFAULT_LOOPGATE_DIR = DEFAULT_TRAINING_DIR
# The old /var/lib/axon-forge/turnrefs never existed; use it only as a fallback.
LEGACY_TURNREFS_DIR = Path("/var/lib/axon-forge/turnrefs")
ET_TZ = dt.timezone(dt.timedelta(hours=-5))  # EST fallback; zoneinfo when available
try:
    from zoneinfo import ZoneInfo
    ET_TZ = ZoneInfo("America/New_York")
except Exception:  # noqa: BLE001 — slim images without tzdata
    pass

# Theoretical hardware limits for roofline utilisation.
ROOFLINE = {
    "gpu0_inkling": {"label": "GPU0 Inkling (NVFP4+MTP)", "observed_floor_tok_s": 240.0, "limit_tok_s": 420.0},
    "gpu1_qwen": {"label": "GPU1 Qwen", "observed_floor_tok_s": 277.0, "limit_tok_s": 460.0},
    "axon_compile_ms": {"label": "Axon check/compile (incremental)", "limit_ms": 100.0},
    "loopgate_proxy_ms": {"label": "Loopgate proxy overhead", "limit_ms": 5.0},
}

_LOCAL_HOST_RE = re.compile(r"^https?://(127\.|localhost|0\.0\.0\.0|10\.|192\.168\.|172\.(1[6-9]|2\d|3[01])\.|\[::1\])")


def parse_ts(val: Any) -> dt.datetime | None:
    if not isinstance(val, str) or not val:
        return None
    try:
        t = dt.datetime.fromisoformat(val.replace("Z", "+00:00"))
    except ValueError:
        return None
    if t.tzinfo is None:
        t = t.replace(tzinfo=dt.timezone.utc)
    return t.astimezone(dt.timezone.utc)


def hour_key(t: dt.datetime) -> str:
    return t.strftime("%Y-%m-%dT%H:00Z")


def _num(v: Any) -> float:
    try:
        f = float(v)
    except (TypeError, ValueError):
        return 0.0
    return f if f == f else 0.0


def _opt(v: Any) -> float | None:
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return f if f == f else None


def read_jsonl(path: Path) -> Iterable[dict[str, Any]]:
    try:
        with path.open("r", encoding="utf-8", errors="replace") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                if line.startswith('{"turns_format"'):
                    # v2 turnrefs prefix `{"turns_format":2,"messages_at":N,<BODY>` -> `{<BODY>`
                    idx = line.find(',"schema_version"')
                    if idx > 0:
                        line = "{" + line[idx + 1 :]
                try:
                    row = json.loads(line)
                except ValueError:
                    continue
                if isinstance(row, dict):
                    yield row
    except OSError:
        return


def _day_files(directory: Path, stem: str, start: dt.datetime, end: dt.datetime) -> list[Path]:
    days = {start.strftime("%Y-%m-%d"), end.strftime("%Y-%m-%d")}
    out: list[Path] = []
    for day in sorted(days):
        for pat in (f"{stem}-{day}.jsonl", f"{stem}-{day}.clean.jsonl"):
            p = directory / pat
            if p.is_file():
                out.append(p)
    return out


def _blank_bucket() -> dict[str, Any]:
    return {
        "turns": 0, "local_turns": 0,
        "cache_read": 0.0, "prompt_total": 0.0,
        "tool_total": 0, "tool_errors": 0,
        "max_tokens": 0, "dpo_pairs": 0,
        "out_tokens": {"gpu0_inkling": 0.0, "gpu1_qwen": 0.0},
        "gen_s": {"gpu0_inkling": 0.0, "gpu1_qwen": 0.0},
        "compress_ms_sum": 0.0, "compress_n": 0,
        "brier": None, "ece": None, "loss": None,
        "compile_ms_sum": 0.0, "compile_n": 0,
        "rsi_cycles": 0,
        "ttft_local_ms": [], "turns_to_first_edit": [], "zero_edit_pct": [],
        "joules": 0.0, "verified_passes": 0, "delta_pass_at_1": 0.0, "delta_pass_n": 0,
        "out_tokens_all": 0.0, "merged_prs": 0,
    }


def _p50(vals: list[float]) -> float | None:
    return round(statistics.median(vals), 2) if vals else None


def _kpi_scalar(v: Any, *keys: str) -> float | None:
    """A KPI that is either a bare number or a dict carrying p50/median (or a local-route entry)."""
    if isinstance(v, dict):
        for k in keys + ("p50", "p50_ms", "median"):
            n = _opt(v.get(k))
            if n is not None:
                return n
        return None
    return _opt(v)


def count_merged_pr_times(repo: Path, since: dt.datetime, now: dt.datetime) -> list[str]:
    """ISO commit times of merge commits in `repo` within the window (fail-soft: [])."""
    import subprocess
    try:
        res = subprocess.run(
            ["git", "-C", str(repo), "log", "--merges", f"--since={since.strftime('%Y-%m-%dT%H:%M:%SZ')}",
             f"--until={now.strftime('%Y-%m-%dT%H:%M:%SZ')}", "--format=%cI"],
            capture_output=True, text=True, timeout=30, check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return []
    return [ln.strip() for ln in res.stdout.splitlines() if ln.strip()] if res.returncode == 0 else []


def aggregate(
    now: dt.datetime,
    *,
    rsi_rows: Iterable[dict[str, Any]] = (),
    autoresearch_rows: Iterable[dict[str, Any]] = (),
    turns: Iterable[dict[str, Any]] = (),
    tool_joins: Iterable[dict[str, Any]] = (),
    pref_pairs: Iterable[dict[str, Any]] = (),
    merged_pr_times: Iterable[Any] = (),
    window_h: int = 24,
) -> dict[str, dict[str, Any]]:
    """Pure aggregation into per-UTC-hour raw buckets for the window ending at `now`."""
    start = now - dt.timedelta(hours=window_h)
    buckets: dict[str, dict[str, Any]] = {}

    def bucket(row: dict[str, Any], key: str = "ts") -> dict[str, Any] | None:
        t = parse_ts(row.get(key))
        if t is None or t < start or t > now:
            return None
        return buckets.setdefault(hour_key(t), _blank_bucket())

    for r in turns:
        b = bucket(r)
        if b is None:
            continue
        b["turns"] += 1
        target = str(r.get("upstream_target") or "")
        is_local = r.get("route") == "local" or bool(_LOCAL_HOST_RE.match(target))
        if is_local:
            b["local_turns"] += 1
            ttft = _opt(r.get("ttft_ms"))
            if ttft is not None and ttft >= 0:
                b["ttft_local_ms"].append(ttft)
        out = r.get("output") if isinstance(r.get("output"), dict) else {}
        if out.get("stop_reason") == "max_tokens":
            b["max_tokens"] += 1
        u = out.get("usage") or r.get("usage") or {}
        if isinstance(u, dict):
            b["out_tokens_all"] += _num(u.get("output_tokens"))
            cr = _num(u.get("cache_read_input_tokens"))
            b["cache_read"] += cr
            b["prompt_total"] += _num(u.get("input_tokens")) + cr + _num(u.get("cache_creation_input_tokens"))
            model = str(r.get("upstream_model") or "").lower()
            lat = _num(r.get("latency_ms"))
            gpu = "gpu0_inkling" if "inkling" in model else ("gpu1_qwen" if "qwen" in model else None)
            if gpu and lat > 0 and _num(u.get("output_tokens")) > 0:
                b["out_tokens"][gpu] += _num(u.get("output_tokens"))
                b["gen_s"][gpu] += lat / 1000.0
        cm = _opt(r.get("compress_ms"))
        if cm is not None:
            b["compress_ms_sum"] += cm
            b["compress_n"] += 1

    for j in tool_joins:
        b = bucket(j)
        if b is None:
            continue
        b["tool_total"] += 1
        res = j.get("tool_result")
        if isinstance(res, dict) and res.get("is_error") is True:
            b["tool_errors"] += 1

    for p in pref_pairs:
        b = bucket(p)
        if b is not None:
            b["dpo_pairs"] += 1

    for ts in merged_pr_times:
        b = bucket({"ts": ts})
        if b is not None:
            b["merged_prs"] += 1

    for r in sorted(rsi_rows, key=lambda x: str(x.get("ts"))):
        b = bucket(r)
        if b is None:
            continue
        b["rsi_cycles"] += 1
        ln = r.get("learning") if isinstance(r.get("learning"), dict) else {}
        res = r.get("resources") if isinstance(r.get("resources"), dict) else {}
        b["joules"] += _num(res.get("est_gpu_joules"))
        fun = r.get("data_funnel") if isinstance(r.get("data_funnel"), dict) else {}
        b["verified_passes"] += int(_num(fun.get("hard_outcome_verified_passes")))
        cq = r.get("coding_quality_delta") if isinstance(r.get("coding_quality_delta"), dict) else {}
        dp = _opt(cq.get("delta_pass_at_1"))
        if dp is not None:
            b["delta_pass_at_1"] += dp
            b["delta_pass_n"] += 1
        hk = r.get("health_kpis") if isinstance(r.get("health_kpis"), dict) else {}
        tf = _kpi_scalar(hk.get("turns_to_first_edit"))
        if tf is not None:
            b["turns_to_first_edit"].append(tf)
        ze = _opt(hk.get("pct_sessions_zero_edits_gt_15_turns"))
        if ze is not None:
            b["zero_edit_pct"].append(ze)
        tr = hk.get("ttft_by_route")
        if isinstance(tr, dict):
            tl = _kpi_scalar(tr.get("local"), "p50_ms")
            if tl is not None:
                b["ttft_local_ms"].append(tl)
        for dst, srcs in (("brier", ("brier_after",)), ("ece", ("ece_after",)), ("loss", ("loss_after",))):
            for s in srcs:
                v = _opt(ln.get(s))
                if v is None and s == "loss_after":
                    v = _opt(r.get("loss_after"))  # editswap_woud rows carry it top-level
                if v is not None:
                    b[dst] = v

    for r in autoresearch_rows:
        b = bucket(r)
        if b is None:
            continue
        chk = ((r.get("performance") or {}).get("check")) or {}
        total, mods = _opt(chk.get("total_ms")), _opt(chk.get("modules"))
        if total is not None and mods:
            b["compile_ms_sum"] += total / mods
            b["compile_n"] += 1
    return buckets


def _pct(n: float, d: float) -> float | None:
    return round(100.0 * n / d, 2) if d else None


def finalize(buckets: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    """Raw buckets -> ordered hourly rows with rates, velocities and roofline utilisation."""
    rows: list[dict[str, Any]] = []
    prev: dict[str, float | None] = {"brier": None, "ece": None, "loss": None}
    for hk in sorted(buckets):
        b = buckets[hk]
        row: dict[str, Any] = {
            "hour": hk,
            "turns_per_hr": b["turns"],
            "local_route_pct": _pct(b["local_turns"], b["turns"]),
            "cache_read_pct": _pct(b["cache_read"], b["prompt_total"]),
            "tool_error_pct": _pct(b["tool_errors"], b["tool_total"]),
            "max_tokens_per_hr": b["max_tokens"],
            "dpo_pairs_per_hr": b["dpo_pairs"],
            "rsi_cycles": b["rsi_cycles"],
            "ttft_local_p50_ms": _p50(b["ttft_local_ms"]),
            "turns_to_first_edit_p50": _p50(b["turns_to_first_edit"]),
            "zero_edit_spin_pct": round(statistics.fmean(b["zero_edit_pct"]), 2) if b["zero_edit_pct"] else None,
            "kj_per_verified_pass": (
                round(b["joules"] / 1000.0 / max(1, b["verified_passes"]), 4) if b["rsi_cycles"] and b["joules"] > 0 else None
            ),
        }
        # ktok per merged PR; fall back to verified sessions when no merge commits were seen.
        denom = b["merged_prs"] or b["verified_passes"]
        row["ktok_per_merged_pr"] = round(b["out_tokens_all"] / 1000.0 / denom, 3) if denom and b["out_tokens_all"] else None
        kwh = b["joules"] / 3_600_000.0
        row["delta_pass_at_1_per_gpu_kwh"] = (
            round(b["delta_pass_at_1"] / kwh, 4) if b["delta_pass_n"] and kwh > 0 else None
        )
        for k in ("brier", "ece", "loss"):
            cur = b[k]
            row[k] = cur
            row[f"{k}_velocity"] = round(cur - prev[k], 6) if cur is not None and prev[k] is not None else None
            if cur is not None:
                prev[k] = cur
        roof: dict[str, float | None] = {}
        for gpu in ("gpu0_inkling", "gpu1_qwen"):
            tok_s = b["out_tokens"][gpu] / b["gen_s"][gpu] if b["gen_s"][gpu] else None
            row[f"{gpu}_tok_s"] = round(tok_s, 1) if tok_s is not None else None
            roof[f"{gpu}_util_pct"] = _pct(tok_s, ROOFLINE[gpu]["limit_tok_s"]) if tok_s else None
        comp = b["compile_ms_sum"] / b["compile_n"] if b["compile_n"] else None
        row["axon_compile_ms"] = round(comp, 2) if comp is not None else None
        # latency roofline: limit/observed, capped at 100 (at or below the limit == fully utilised ideal).
        roof["axon_compile_util_pct"] = round(min(100.0, 100.0 * ROOFLINE["axon_compile_ms"]["limit_ms"] / comp), 2) if comp else None
        proxy = b["compress_ms_sum"] / b["compress_n"] if b["compress_n"] else None
        row["loopgate_proxy_ms"] = round(proxy, 2) if proxy is not None else None
        roof["loopgate_proxy_util_pct"] = round(min(100.0, 100.0 * ROOFLINE["loopgate_proxy_ms"]["limit_ms"] / proxy), 2) if proxy else None
        row["roofline"] = roof
        rows.append(row)
    return rows


def _f(v: Any, digits: int = 2) -> str:
    return "—" if v is None else f"{float(v):.{digits}f}"


def _hour_label(hk: str) -> str:
    """UTC hour key ('2026-12-03T06:00Z', see `hour_key`) -> Eastern label ('2026-12-03 01:00 EST')."""
    try:
        d = dt.datetime.strptime(hk, "%Y-%m-%dT%H:%MZ").replace(tzinfo=dt.timezone.utc)
    except ValueError:
        return hk
    return d.astimezone(ET_TZ).strftime("%Y-%m-%d %H:%M %Z")


def default_turnrefs_dir() -> Path:
    """Training-data dir first; legacy turnrefs dir only if it exists and training-data doesn't."""
    if DEFAULT_TRAINING_DIR.is_dir():
        return DEFAULT_TRAINING_DIR
    if LEGACY_TURNREFS_DIR.is_dir():
        return LEGACY_TURNREFS_DIR
    return DEFAULT_TRAINING_DIR


def fleet_rsi_summary(turnrefs_dir: Path | str | None = None,
                      out_dir: Path | str = "/var/lib/axon-forge",
                      now: dt.datetime | None = None,
                      probe: bool = True) -> dict[str, Any] | None:
    """Compact unified 4-node fleet RSI block; None when unavailable (never raises)."""
    try:
        import unified_fleet_rsi_ledger as ufl

        led = ufl.build_fleet_rsi_ledger(
            turnrefs_dir=Path(turnrefs_dir) if turnrefs_dir else default_turnrefs_dir(),
            out_dir=out_dir, now_utc=now, probe=probe, since="24h")
        econ = led["economics"]
        ded = led["deduped_local_vs_frontier"]
        return {
            "active_nodes": econ["active_nodes"],
            "fleet_node_count": econ["total_nodes"],
            "total_fleet_vram_gib": econ["total_fleet_vram_gib"],
            "owned_power_usd_per_day": econ["owned_electricity_usd_per_day"],
            "cloud_metered_usd_per_day": econ["cloud_metered_usd_per_day"],
            "zero_dollar_local_share_pct": ded["zero_dollar_local_share_pct"],
            "sonnet_wait_min": ded["sonnet_wait_min"],
            "local_wait_min": ded["local_wait_min"],
            "speedup_ratio": ded["speedup_ratio"],
            "kj_per_verified_session": led["kj_per_verified_session"],
        }
    except Exception:  # noqa: BLE001 — the fleet block must never break the sweep
        return None


def render_markdown(rows: list[dict[str, Any]], summary: dict[str, Any], now: dt.datetime,
                    fleet: dict[str, Any] | None = None) -> str:
    lines = [
        "# Hourly Metrics Sweep",
        "",
        f"_Generated {now.astimezone(ET_TZ).strftime('%Y-%m-%d %H:%M %Z')} — schema `{SCHEMA}` — window {summary['window_h']}h (ET hours; ledger `ts` stays UTC ISO)_",
        "",
        "## Summary",
        "",
        f"- Turns: `{summary['turns']}` | local-route: `{_f(summary['local_route_pct'])}%` | cache_read: `{_f(summary['cache_read_pct'])}%`",
        f"- Tool-error: `{_f(summary['tool_error_pct'])}%` | max_tokens: `{summary['max_tokens']}` | DPO pairs: `{summary['dpo_pairs']}`",
        "",
        "## Hourly Rates",
        "",
        "| Hour (ET) | turns/hr | local % | cache_read % | tool_err % | max_tokens/hr | DPO/hr | Brier Δ | ECE Δ | Loss Δ |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for r in rows:
        lines.append(
            f"| {_hour_label(r['hour'])} | {r['turns_per_hr']} | {_f(r['local_route_pct'], 1)} | {_f(r['cache_read_pct'], 1)} | "
            f"{_f(r['tool_error_pct'], 1)} | {r['max_tokens_per_hr']} | {r['dpo_pairs_per_hr']} | "
            f"{_f(r['brier_velocity'], 4)} | {_f(r['ece_velocity'], 4)} | {_f(r['loss_velocity'], 4)} |"
        )
    if not rows:
        lines.append("| — | 0 | — | — | — | 0 | 0 | — | — | — |")
    lines += [
        "",
        "## Economics, Latency & Spin",
        "",
        "| Hour (ET) | TTFT local p50 ms | turns→first edit p50 | zero-edit spin % | kJ / verified pass | ktok / merged PR | Δpass@1 / GPU-kWh |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for r in rows:
        lines.append(
            f"| {_hour_label(r['hour'])} | {_f(r.get('ttft_local_p50_ms'), 1)} | {_f(r.get('turns_to_first_edit_p50'), 1)} | "
            f"{_f(r.get('zero_edit_spin_pct'), 1)} | {_f(r.get('kj_per_verified_pass'), 3)} | "
            f"{_f(r.get('ktok_per_merged_pr'), 2)} | {_f(r.get('delta_pass_at_1_per_gpu_kwh'), 3)} |"
        )
    if not rows:
        lines.append("| — | — | — | — | — | — | — |")
    lines += ["", "## Unified Fleet RSI (4-node: gpumaster x2 / evo / megapc 5090 / GCP)", ""]
    if fleet is None:
        lines.append("_Fleet RSI unavailable (ledger module degraded)._")
    else:
        lines += [
            f"- Nodes: `{fleet['active_nodes']}/{fleet['fleet_node_count']}` active | "
            f"fleet VRAM `{fleet['total_fleet_vram_gib']:.0f}` GiB",
            f"- Cost/day: owned power `${fleet['owned_power_usd_per_day']}` | "
            f"cloud metered `${fleet['cloud_metered_usd_per_day']}` (separate)",
            f"- True $0 local share (deduped): `{fleet['zero_dollar_local_share_pct']}%` | "
            f"kJ/verified session: `{fleet['kj_per_verified_session']}`",
            f"- Sonnet wall-clock drag: `{fleet['sonnet_wait_min']}` min vs local "
            f"`{fleet['local_wait_min']}` min (speedup `{fleet['speedup_ratio']}`)",
        ]
    lines += [
        "",
        "## Roofline Utilization (vs hardware theoretical limits)",
        "",
        "| Hour (ET) | GPU0 Inkling tok/s (util of ~420) | GPU1 Qwen tok/s (util of ~460) | Axon compile ms (vs ~100ms) | Loopgate proxy ms (vs <5ms) |",
        "| --- | --- | --- | --- | --- |",
    ]
    for r in rows:
        ro = r["roofline"]
        lines.append(
            f"| {_hour_label(r['hour'])} | {_f(r['gpu0_inkling_tok_s'], 1)} ({_f(ro['gpu0_inkling_util_pct'], 1)}%) | "
            f"{_f(r['gpu1_qwen_tok_s'], 1)} ({_f(ro['gpu1_qwen_util_pct'], 1)}%) | "
            f"{_f(r['axon_compile_ms'], 1)} ({_f(ro['axon_compile_util_pct'], 1)}%) | "
            f"{_f(r['loopgate_proxy_ms'], 2)} ({_f(ro['loopgate_proxy_util_pct'], 1)}%) |"
        )
    lines += [
        "",
        "_Baselines: GPU0 Inkling 240 → ~420 tok/s (NVFP4+MTP); GPU1 Qwen 277 → ~460 tok/s; "
        "Axon compile → ~100ms incremental; Loopgate proxy <5ms._",
        "",
    ]
    return "\n".join(lines)


def summarize(rows: list[dict[str, Any]], buckets: dict[str, dict[str, Any]], window_h: int) -> dict[str, Any]:
    tot = lambda k: sum(b[k] for b in buckets.values())  # noqa: E731
    return {
        "window_h": window_h,
        "hours_with_data": len(rows),
        "turns": int(tot("turns")),
        "local_route_pct": _pct(tot("local_turns"), tot("turns")),
        "cache_read_pct": _pct(tot("cache_read"), tot("prompt_total")),
        "tool_error_pct": _pct(tot("tool_errors"), tot("tool_total")),
        "max_tokens": int(tot("max_tokens")),
        "dpo_pairs": int(tot("dpo_pairs")),
    }


def run_sweep(
    telemetry_dir: Path = DEFAULT_TELEMETRY_DIR,
    loopgate_dir: Path | None = DEFAULT_LOOPGATE_DIR,
    now: dt.datetime | None = None,
    window_h: int = 24,
    out_dir: Path | None = None,
    merged_pr_repo: Path | str | None = None,
) -> dict[str, Any]:
    now = (now or dt.datetime.now(dt.timezone.utc)).astimezone(dt.timezone.utc)
    start = now - dt.timedelta(hours=window_h)
    out_dir = out_dir or telemetry_dir

    def rows_of(name: str) -> list[dict[str, Any]]:
        return list(read_jsonl(telemetry_dir / name))

    autoresearch = rows_of("autoresearch_axon_ledger.jsonl") + rows_of("autoresearch_micode_ledger.jsonl")

    def loopgate(stem: str) -> list[dict[str, Any]]:
        if loopgate_dir is None:
            return []
        out: list[dict[str, Any]] = []
        try:
            for p in _day_files(Path(loopgate_dir), stem, start, now):
                out.extend(read_jsonl(p))
        except OSError:
            return []
        return out

    buckets = aggregate(
        now,
        rsi_rows=rows_of("rsi_cycle_ledger.jsonl"),
        autoresearch_rows=autoresearch,
        turns=loopgate("turnrefs") + loopgate("turns"),
        tool_joins=loopgate("tool-joins"),
        pref_pairs=loopgate("preference-pairs"),
        merged_pr_times=count_merged_pr_times(Path(merged_pr_repo), start, now) if merged_pr_repo else (),
        window_h=window_h,
    )
    rows = finalize(buckets)
    summary = summarize(rows, buckets, window_h)
    fleet = fleet_rsi_summary(
        turnrefs_dir=(Path(loopgate_dir) if loopgate_dir is not None
                      else default_turnrefs_dir()),
        out_dir=out_dir or telemetry_dir,
        now=now,
        probe=os.environ.get("AXON_FORGE_FLEET_PROBE", "1") != "0",
    )
    record = {
        "schema": SCHEMA,
        "ts": now.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "summary": summary,
        "hours": rows,
        "roofline_limits": ROOFLINE,
        "fleet_rsi": fleet,
    }
    try:
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "HOURLY_METRICS_SWEEP.md").write_text(
            render_markdown(rows, summary, now, fleet=fleet), encoding="utf-8")
        with (out_dir / "hourly_metrics_ledger.jsonl").open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, sort_keys=True) + "\n")
    except OSError as exc:
        print(f"[hourly-sweep] write failed: {exc}", file=sys.stderr)
    return record


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Hourly rate metrics sweep (axon.hourly_sweep/1)")
    ap.add_argument("--telemetry-dir", type=Path, default=DEFAULT_TELEMETRY_DIR)
    ap.add_argument("--loopgate-dir", type=Path, default=DEFAULT_LOOPGATE_DIR)
    ap.add_argument("--window-h", type=int, default=24)
    ap.add_argument("--out-dir", type=Path, default=None)
    ap.add_argument("--merged-pr-repo", type=Path, default=None,
                    help="git repo whose merge commits count as merged PRs (default: verified-session fallback)")
    args = ap.parse_args(argv)
    rec = run_sweep(args.telemetry_dir, args.loopgate_dir, window_h=args.window_h, out_dir=args.out_dir,
                    merged_pr_repo=args.merged_pr_repo)
    print(json.dumps(rec["summary"], sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
