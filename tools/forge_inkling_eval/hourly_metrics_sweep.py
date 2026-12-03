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
import sys
from pathlib import Path
from typing import Any, Iterable

SCHEMA = "axon.hourly_sweep/1"
DEFAULT_TELEMETRY_DIR = Path("/var/lib/axon-forge/telemetry")
DEFAULT_LOOPGATE_DIR = Path(
    os.environ.get("TRAINLOOP_DATA_DIR", str(Path.home() / ".claude-code-router" / "training-data"))
)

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
    }


def aggregate(
    now: dt.datetime,
    *,
    rsi_rows: Iterable[dict[str, Any]] = (),
    autoresearch_rows: Iterable[dict[str, Any]] = (),
    turns: Iterable[dict[str, Any]] = (),
    tool_joins: Iterable[dict[str, Any]] = (),
    pref_pairs: Iterable[dict[str, Any]] = (),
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
        if r.get("route") == "local" or _LOCAL_HOST_RE.match(target):
            b["local_turns"] += 1
        out = r.get("output") if isinstance(r.get("output"), dict) else {}
        if out.get("stop_reason") == "max_tokens":
            b["max_tokens"] += 1
        u = out.get("usage") or r.get("usage") or {}
        if isinstance(u, dict):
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

    for r in sorted(rsi_rows, key=lambda x: str(x.get("ts"))):
        b = bucket(r)
        if b is None:
            continue
        b["rsi_cycles"] += 1
        ln = r.get("learning") if isinstance(r.get("learning"), dict) else {}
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
        }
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


def render_markdown(rows: list[dict[str, Any]], summary: dict[str, Any], now: dt.datetime) -> str:
    lines = [
        "# Hourly Metrics Sweep",
        "",
        f"_Generated {now.strftime('%Y-%m-%dT%H:%M:%SZ')} — schema `{SCHEMA}` — window {summary['window_h']}h (UTC hours)_",
        "",
        "## Summary",
        "",
        f"- Turns: `{summary['turns']}` | local-route: `{_f(summary['local_route_pct'])}%` | cache_read: `{_f(summary['cache_read_pct'])}%`",
        f"- Tool-error: `{_f(summary['tool_error_pct'])}%` | max_tokens: `{summary['max_tokens']}` | DPO pairs: `{summary['dpo_pairs']}`",
        "",
        "## Hourly Rates",
        "",
        "| Hour (UTC) | turns/hr | local % | cache_read % | tool_err % | max_tokens/hr | DPO/hr | Brier Δ | ECE Δ | Loss Δ |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for r in rows:
        lines.append(
            f"| {r['hour']} | {r['turns_per_hr']} | {_f(r['local_route_pct'], 1)} | {_f(r['cache_read_pct'], 1)} | "
            f"{_f(r['tool_error_pct'], 1)} | {r['max_tokens_per_hr']} | {r['dpo_pairs_per_hr']} | "
            f"{_f(r['brier_velocity'], 4)} | {_f(r['ece_velocity'], 4)} | {_f(r['loss_velocity'], 4)} |"
        )
    if not rows:
        lines.append("| — | 0 | — | — | — | 0 | 0 | — | — | — |")
    lines += [
        "",
        "## Roofline Utilization (vs hardware theoretical limits)",
        "",
        "| Hour (UTC) | GPU0 Inkling tok/s (util of ~420) | GPU1 Qwen tok/s (util of ~460) | Axon compile ms (vs ~100ms) | Loopgate proxy ms (vs <5ms) |",
        "| --- | --- | --- | --- | --- |",
    ]
    for r in rows:
        ro = r["roofline"]
        lines.append(
            f"| {r['hour']} | {_f(r['gpu0_inkling_tok_s'], 1)} ({_f(ro['gpu0_inkling_util_pct'], 1)}%) | "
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
        window_h=window_h,
    )
    rows = finalize(buckets)
    summary = summarize(rows, buckets, window_h)
    record = {
        "schema": SCHEMA,
        "ts": now.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "summary": summary,
        "hours": rows,
        "roofline_limits": ROOFLINE,
    }
    try:
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "HOURLY_METRICS_SWEEP.md").write_text(render_markdown(rows, summary, now), encoding="utf-8")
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
    args = ap.parse_args(argv)
    rec = run_sweep(args.telemetry_dir, args.loopgate_dir, window_h=args.window_h, out_dir=args.out_dir)
    print(json.dumps(rec["summary"], sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
