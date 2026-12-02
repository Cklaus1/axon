#!/usr/bin/env python3
"""#299 — Continuous Pass@1 / Latency / Cost Leaderboard across all harnesses & models.

Aggregates three real telemetry pillars into one payload and serves it either as a
dark-mode HTML dashboard + JSON API, or as CI snapshots (no port bound).

Sources (all optional; missing/partial files degrade gracefully):
  a) HarnessBench   /home/cklaus/projects/aicoding/harnessbench/results/*.jsonl
  b) CompileBench   /home/cklaus/projects/aicoding/compilebench/results/latest/
  c) Fusen fleet    /var/lib/axon-forge/telemetry/fusen_routing.jsonl
                    + optional live http://127.0.0.1:18496/v1/fusen/stats

Stdlib only.
"""

from __future__ import annotations

import argparse
import glob
import html
import json
import statistics
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

HARNESSBENCH_GLOB = "/home/cklaus/projects/aicoding/harnessbench/results/*.jsonl"
COMPILEBENCH_LATEST = "/home/cklaus/projects/aicoding/compilebench/results/latest"
FUSEN_ROUTING_JSONL = "/var/lib/axon-forge/telemetry/fusen_routing.jsonl"
FUSEN_STATS_URL = "http://127.0.0.1:18496/v1/fusen/stats"

COMPILEBENCH_ROWS = (
    "c-gcc", "c-clang", "rust", "go", "axon-native", "axon-interp", "ts-bun", "python",
)
MICODE_MODES = ("build", "shell", "codemode")

MAX_JSONL_BYTES = 64 * 1024 * 1024  # per-file byte cap, keeps aggregation fast
MAX_ROWS_PER_FILE = 20000


# --------------------------------------------------------------------------- helpers

def _median(values):
    vals = [v for v in values if isinstance(v, (int, float)) and not isinstance(v, bool)]
    if not vals:
        return None
    return round(statistics.median(vals), 4)


def _mean(values):
    vals = [v for v in values if isinstance(v, (int, float)) and not isinstance(v, bool)]
    if not vals:
        return None
    return round(statistics.fmean(vals), 6)


def _num(rec, *keys):
    """First numeric value found under any of the (possibly nested) key paths."""
    for key in keys:
        cur = rec
        for part in key.split("."):
            if not isinstance(cur, dict) or part not in cur:
                cur = None
                break
            cur = cur[part]
        if isinstance(cur, (int, float)) and not isinstance(cur, bool):
            return float(cur)
    return None


def _text(rec, *keys, default=""):
    for key in keys:
        cur = rec
        for part in key.split("."):
            if not isinstance(cur, dict) or part not in cur:
                cur = None
                break
            cur = cur[part]
        if isinstance(cur, str) and cur.strip():
            return cur.strip()
    return default


def _iter_jsonl(path, byte_cap=MAX_JSONL_BYTES):
    """Yield parsed JSON objects from a .jsonl file, tolerating junk lines."""
    try:
        p = Path(path)
        if not p.is_file():
            return
        size = p.stat().st_size
    except OSError:
        return
    if size == 0:
        return
    budget = min(size, byte_cap)
    count = 0
    try:
        with p.open("r", encoding="utf-8", errors="replace") as fh:
            consumed = 0
            for line in fh:
                consumed += len(line.encode("utf-8", "replace"))
                if consumed > budget or count >= MAX_ROWS_PER_FILE:
                    return
                line = line.strip()
                if not line.startswith("{"):
                    continue
                try:
                    rec = json.loads(line)
                except (ValueError, TypeError):
                    continue
                if isinstance(rec, dict):
                    count += 1
                    yield rec
    except OSError:
        return


def _load_json(path):
    try:
        with Path(path).open("r", encoding="utf-8", errors="replace") as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return None


# --------------------------------------------------------------- a) HarnessBench

def _micode_mode(rec):
    """MiCode mode (build/shell/codemode) of a run, from variant/model hints."""
    raw = _text(rec, "harnessVariant", "variant", "mode", "micodeMode", "micode_mode",
                "model", "modelName", "upstream_model").lower()
    if not raw:
        return "unknown"
    for mode in MICODE_MODES:
        if mode in raw:
            return mode
    if "shell" in raw:
        return "shell"
    if "build" in raw:
        return "build"
    return "other"


def _model_of(rec):
    return _text(rec, "model", "modelName", "modelId", "upstream_model", "upstreamModel",
                 "efficiency.model", "default") or "default"


def _new_bucket():
    return {"runs": 0, "passes": 0, "wall": [], "ttft": [], "cost": [], "tokens": [],
            "retries": [], "turns": []}


def _finish_bucket(b):
    total = b["runs"]
    return {
        "runs": total,
        "pass_at_1_pct": round(100.0 * b["passes"] / total, 2) if total else None,
        "median_wall_ms": _median(b["wall"]),
        "p50_wall_ms": _median(b["wall"]),
        "median_ttft_ms": _median(b["ttft"]),
        "tokens_per_pass": _mean(b["tokens"]) if b["passes"] else None,
        "usd_per_pass": round(_mean(b["cost"]), 6) if b["passes"] and _mean(b["cost"]) is not None else None,
        "mean_retries": _mean(b["retries"]),
        "mean_turns": _mean(b["turns"]),
    }


def aggregate_harnessbench(paths=None, byte_cap=MAX_JSONL_BYTES):
    """Per harness x model Pass@1 / latency / cost, plus MiCode mode breakdown."""
    files = sorted(paths) if paths is not None else sorted(glob.glob(HARNESSBENCH_GLOB))
    cells = {}
    modes = {}
    files_read, rows_read = 0, 0
    for path in files:
        saw_row = False
        for rec in _iter_jsonl(path, byte_cap=byte_cap):
            harness = _text(rec, "harness", "harnessName", default="unknown")
            if not harness or harness == "unknown":
                continue
            saw_row = True
            model = _model_of(rec)
            cell = cells.setdefault((harness, model), _new_bucket())
            cell["runs"] += 1
            rows_read += 1
            status = _text(rec, "status").lower()
            score = _num(rec, "overallScore", "score")
            passed = status in ("success", "pass", "passed")
            if score is not None and not passed:
                passed = score >= 1.0 or (score > 0 and status not in ("failure", "error", "timeout"))
            if passed:
                cell["passes"] += 1
            wall = _num(rec, "durationMs", "wallMs", "latencyMs")
            if wall is not None:
                cell["wall"].append(wall)
            ttft = _num(rec, "ttftMs", "ttft_ms", "efficiency.ttftMs")
            if ttft is not None:
                cell["ttft"].append(ttft)
            cost = _num(rec, "costUsd", "cost_usd", "usdActual", "fusenTelemetry.usdActual")
            if cost is not None:
                cell["cost"].append(cost)
            tok = _num(rec, "tokenUsage.totalTokens")
            if tok is None:
                tok = (_num(rec, "tokenUsage.inputTokens") or 0) + (_num(rec, "tokenUsage.outputTokens") or 0)
            if tok:
                cell["tokens"].append(float(tok))
            retries = _num(rec, "retryCount", "retries")
            if retries is not None:
                cell["retries"].append(retries)
            turns = _num(rec, "numTurns", "turns")
            if turns is not None:
                cell["turns"].append(turns)

            if harness == "micode":
                mode = _micode_mode(rec)
                mb = modes.setdefault(mode, _new_bucket())
                mb["runs"] += 1
                if passed:
                    mb["passes"] += 1
                for key, val in (("wall", wall), ("ttft", ttft), ("cost", cost),
                                 ("tokens", float(tok) if tok else None)):
                    if val is not None:
                        mb[key].append(val)
                if retries is not None:
                    mb["retries"].append(retries)
                if turns is not None:
                    mb["turns"].append(turns)
        if saw_row:
            files_read += 1

    rows = []
    for (harness, model), bucket in cells.items():
        row = _finish_bucket(bucket)
        row.update({"harness": harness, "model": model})
        rows.append(row)
    rows.sort(key=lambda r: (-(r["pass_at_1_pct"] or 0.0),
                             r["median_wall_ms"] if r["median_wall_ms"] is not None else 1e18))
    mode_rows = []
    for mode, bucket in modes.items():
        row = _finish_bucket(bucket)
        row["mode"] = mode
        mode_rows.append(row)
    mode_rows.sort(key=lambda r: -(r["pass_at_1_pct"] or 0.0))
    return {
        "available": bool(rows),
        "source_glob": HARNESSBENCH_GLOB,
        "files_scanned": len(files),
        "files_read": files_read,
        "rows_read": rows_read,
        "rows": rows,
        "micode_modes": mode_rows,
    }


# --------------------------------------------------------------- b) CompileBench

def _median_of(node, *keys):
    """Accept {'wall_s': {'median': x}} or {'wall_s': x} or a bare number."""
    for key in keys:
        cur = node
        for part in key.split("."):
            if not isinstance(cur, dict) or part not in cur:
                cur = None
                break
            cur = cur[part]
        if isinstance(cur, dict):
            cur = cur.get("median")
        if isinstance(cur, (int, float)) and not isinstance(cur, bool):
            return float(cur)
    return None


def _row_of_record(rec, path):
    bench = _text(rec, "bench", "benchmark", "name")
    row = _text(rec, "row", "compiler", "toolchain.name", "lang")
    if not bench or not row:
        stem = Path(path).stem
        parts = stem.split("__")
        if len(parts) >= 2:
            bench = bench or parts[0]
            row = row or parts[1]
    return bench, row


def _record_metrics(rec):
    runtime = rec.get("runtime") if isinstance(rec.get("runtime"), dict) else {}
    profile = rec.get("profile") if isinstance(rec.get("profile"), dict) else {}
    perf = runtime.get("perf_stat") if isinstance(runtime.get("perf_stat"), dict) else {}
    derived = perf.get("derived") if isinstance(perf.get("derived"), dict) else {}
    median = perf.get("median") if isinstance(perf.get("median"), dict) else {}
    ipc = _num(derived, "ipc")
    if ipc is None and median:
        cyc = median.get("cycles")
        ins = median.get("instructions")
        if isinstance(cyc, (int, float)) and isinstance(ins, (int, float)) and cyc:
            ipc = round(ins / cyc, 4)
    tma = _num(derived, "tma_backend_bound", "tma_retiring", "tma.retiring",
               "tma_backend_bound_retiring")
    if tma is None:
        tma = _num(rec, "tma_retiring_pct", "tma.retiring_pct")
    energy = _num(rec, "energy_j", "energy.J", "power.energy_j")
    if energy is None:
        energy = _num(runtime, "energy_j", "energy_j")
    compile_s = _median_of(rec, "compile.warm.wall_s", "compile.cold.wall_s")
    hot = []
    self_top = profile.get("per_function", {}).get("self_top") if isinstance(profile.get("per_function"), dict) else None
    if isinstance(self_top, list):
        for entry in self_top[:3]:
            if isinstance(entry, dict):
                hot.append({"symbol": _text(entry, "symbol", "name"), "pct": _num(entry, "pct", "percent")})
    return {
        "wall_ms": None if (v := _median_of(runtime, "wall_s")) is None else round(v * 1000.0, 3),
        "ipc": ipc,
        "tma_retiring_pct": tma,
        "energy_j": energy,
        "compile_time_s": compile_s,
        "branch_miss_rate": _num(derived, "branch_miss_rate"),
        "cache_miss_rate": _num(derived, "cache_miss_rate"),
        "hot_functions": hot,
        "status": _text(rec, "status", "runtime.status", default="OK"),
    }


def aggregate_compilebench(latest_dir=None, rows=None):
    """Per language/compiler geometric-mean speedup vs C, IPC, TMA %, energy, compile time."""
    latest_dir = Path(latest_dir or COMPILEBENCH_LATEST)
    wanted = tuple(rows or COMPILEBENCH_ROWS)
    candidates = []
    records_dir = latest_dir / "records"
    if records_dir.is_dir():
        candidates = sorted(records_dir.glob("*.json"))
    if not candidates:
        candidates = sorted(latest_dir.glob("records.jsonl")) or sorted(latest_dir.glob("*.json"))
    per_row = {r: {"speedups": [], "ipc": [], "tma": [], "energy": [], "compile": [],
                   "benchmarks": set()} for r in wanted}
    baseline = {r: {} for r in wanted}  # bench -> wall_ms
    run_id = ""
    rows_read = 0
    for path in candidates:
        if path.suffix == ".jsonl":
            recs = list(_iter_jsonl(path))
        else:
            rec = _load_json(path)
            recs = [rec] if isinstance(rec, dict) else []
            if isinstance(rec, list):
                recs = [r for r in rec if isinstance(r, dict)]
        for rec in recs:
            bench, row = _row_of_record(rec, path)
            if not bench or row not in per_row:
                continue
            rows_read += 1
            run_id = run_id or _text(rec, "run_id")
            metrics = _record_metrics(rec)
            bucket = per_row[row]
            bucket["benchmarks"].add(bench)
            if metrics["wall_ms"] is not None and bench != "warmup":
                prev = baseline.setdefault(row, {}).get(bench)
                if prev is None or metrics["wall_ms"] < prev:  # best opt level per bench
                    baseline[row][bench] = metrics["wall_ms"]
            for key, val in (("ipc", metrics["ipc"]), ("tma", metrics["tma_retiring_pct"]),
                             ("energy", metrics["energy_j"]), ("compile", metrics["compile_time_s"])):
                if val is not None:
                    bucket[key].append(val)

    def geomean(values):
        vals = [v for v in values if v and v > 0]
        if not vals:
            return None
        return round(statistics.geometric_mean(vals), 4)

    c_walls = {}
    for ref in ("c-gcc", "c-clang"):
        if baseline.get(ref):
            c_walls = baseline[ref]
            break
    out_rows = []
    for row in wanted:
        bucket = per_row[row]
        speedups = []
        for bench, wall in sorted(baseline.get(row, {}).items()):
            ref = c_walls.get(bench)
            if ref and wall:
                speedups.append(ref / wall)
        out_rows.append({
            "row": row,
            "benchmarks": len(bucket["benchmarks"]),
            "geomean_speedup_vs_c": geomean(speedups) if speedups else None,
            "speedup_samples": len(speedups),
            "median_ipc": _median(bucket["ipc"]),
            "median_tma_retiring_pct": _median(bucket["tma"]),
            "median_energy_j": _median(bucket["energy"]),
            "median_compile_time_s": _median(bucket["compile"]),
        })
    out_rows.sort(key=lambda r: -(r["geomean_speedup_vs_c"] or 0.0))
    return {
        "available": bool(rows_read),
        "source_dir": str(latest_dir),
        "run_id": run_id,
        "records_scanned": len(candidates),
        "rows_read": rows_read,
        "baseline": next((r for r in ("c-gcc", "c-clang") if baseline.get(r)), None),
        "rows": out_rows,
    }


# ------------------------------------------------------------------ c) Fusen fleet

def _usd_estimate(tier, calls):
    """Rough frontier-vs-actual USD model, used only when no explicit cost is logged."""
    price = {"tier_3": 0.075, "tier_2_5": 0.010, "tier_2": 0.0015,
             "tier_1": 0.0008, "tier_0": 0.00002}
    family = str(tier).split(":")[0]
    return calls * price.get(family, 0.0015)


def fetch_fusen_stats(url=FUSEN_STATS_URL, timeout=2.0):
    """Live router stats; None when the endpoint is absent/unreachable."""
    if not url:
        return None
    try:
        with urllib.request.urlopen(url, timeout=timeout) as resp:  # noqa: S310 - fixed localhost URL
            if getattr(resp, "status", 200) != 200:
                return None
            data = json.loads(resp.read().decode("utf-8", "replace"))
        return data if isinstance(data, dict) else None
    except Exception:  # noqa: BLE001 - any transport failure means "not live"
        return None


def aggregate_fusen(jsonl_path=None, live_stats=None, byte_cap=MAX_JSONL_BYTES):
    """Tier distribution, local offload %, prompt-cache hit %, USD burn vs saved."""
    jsonl_path = Path(jsonl_path or FUSEN_ROUTING_JSONL)
    tiers = {}
    durations, cache_hits, total = [], 0, 0
    usd_actual = usd_saved = 0.0
    explicit_cost = False
    for rec in _iter_jsonl(jsonl_path, byte_cap=byte_cap):
        total += 1
        tier = _text(rec, "tier", "tier_name", "route", default="unknown")
        family = tier.split(":")[0]
        slot = tiers.setdefault(family, {"tier": family, "calls": 0, "duration_ms": []})
        slot["calls"] += 1
        dur = _num(rec, "duration_ms", "durationMs", "latency_ms")
        if dur is not None:
            slot["duration_ms"].append(dur)
            durations.append(dur)
        hit = rec.get("cache_hit")
        if hit is None:
            hit = rec.get("cacheHit") or ("cache_hit" in tier)
        if hit:
            cache_hits += 1
        cost = _num(rec, "usd_actual", "usdActual", "cost_usd", "costUsd")
        saved = _num(rec, "usd_saved_vs_frontier", "usdSavedVsFrontier", "usd_saved")
        if cost is not None or saved is not None:
            explicit_cost = True
            usd_actual += cost or 0.0
            usd_saved += saved or 0.0
        else:
            usd_actual += _usd_estimate(family, 1)
            usd_saved += max(0.0, _usd_estimate("tier_3", 1) - _usd_estimate(family, 1))

    tier_rows = []
    for slot in tiers.values():
        tier_rows.append({
            "tier": slot["tier"],
            "calls": slot["calls"],
            "share_pct": round(100.0 * slot["calls"] / total, 2) if total else 0.0,
            "median_duration_ms": _median(slot["duration_ms"]),
        })
    tier_rows.sort(key=lambda r: -r["calls"])

    live = live_stats if isinstance(live_stats, dict) else None
    live_stats_block = None
    if live is not None:
        stats = live.get("stats") if isinstance(live.get("stats"), dict) else live
        live_stats_block = {
            "url": FUSEN_STATS_URL,
            "schema": _text(live, "schema"),
            "ts_utc": _text(live, "ts_utc"),
            "total_requests": _num(stats, "total_requests"),
            "total_saved_usd": _num(live, "total_saved_usd"),
            "total_tokens_saved": _num(stats, "total_tokens_saved"),
            "tier_counters": {k: v for k, v in stats.items()
                              if isinstance(v, (int, float)) and not isinstance(v, bool)
                              and k.startswith("tier")},
        }

    local_calls = sum(r["calls"] for r in tier_rows
                      if r["tier"].startswith(("tier_0", "tier_1", "tier_2")))
    payload = {
        "available": bool(total) or live_stats_block is not None,
        "source_jsonl": str(jsonl_path),
        "requests": total,
        "tiers": tier_rows,
        "local_offload_pct": round(100.0 * local_calls / total, 2) if total else None,
        "prompt_cache_hit_pct": round(100.0 * cache_hits / total, 2) if total else None,
        "median_duration_ms": _median(durations),
        "usd_actual": round(usd_actual, 4),
        "usd_saved_vs_frontier": round(usd_saved, 4),
        "usd_model": "explicit" if explicit_cost else "estimated",
        "live": live_stats_block,
    }
    return payload


# --------------------------------------------------------------------- aggregation

def build_payload(harnessbench_glob=None, compilebench_dir=None, fusen_jsonl=None,
                  fusen_stats_url=FUSEN_STATS_URL, live=True, byte_cap=MAX_JSONL_BYTES):
    files = sorted(glob.glob(harnessbench_glob)) if harnessbench_glob else None
    return {
        "generated_at": _utc_now(),
        "harnessbench": aggregate_harnessbench(files, byte_cap=byte_cap),
        "compilebench": aggregate_compilebench(compilebench_dir),
        "fleet": aggregate_fusen(fusen_jsonl, live_stats=fetch_fusen_stats(
            fusen_stats_url if live else None), byte_cap=byte_cap),
    }


def _utc_now():
    import datetime
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


# ------------------------------------------------------------------------ rendering

_CSS = """
:root{--bg:#0b0f14;--panel:#121821;--ink:#e6edf3;--dim:#8b98a5;--acc:#4fd1c5;--warn:#f6ad55;--line:#1f2733}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);
font:13px/1.5 ui-monospace,SFMono-Regular,Menlo,monospace;padding:20px}
h1{font-size:18px;margin:0 0 4px}h2{font-size:14px;color:var(--acc);margin:22px 0 8px}
.sub{color:var(--dim);font-size:12px;margin-bottom:16px}
section{background:var(--panel);border:1px solid var(--line);border-radius:10px;padding:14px 16px;margin-bottom:16px}
table{border-collapse:collapse;width:100%;font-size:12px}
th,td{padding:5px 8px;text-align:right;border-bottom:1px solid var(--line);white-space:nowrap}
th:first-child,td:first-child{text-align:left}
th{color:var(--dim);cursor:pointer;user-select:none;position:sticky;top:0;background:var(--panel)}
th:hover{color:var(--acc)}tr:hover td{background:#161e29}
.badge{display:inline-block;padding:1px 7px;border-radius:99px;font-size:11px;background:#1b2a3a;color:var(--acc)}
.badge.off{background:#2a1b1b;color:var(--warn)}
.controls{position:fixed;top:16px;right:20px;display:flex;gap:8px;align-items:center}
button{background:#1b2a3a;color:var(--ink);border:1px solid var(--line);border-radius:6px;
padding:4px 10px;font:inherit;cursor:pointer}button:hover{border-color:var(--acc)}
.muted{color:var(--dim)}
"""

_JS = """
function sortTable(th){
  const table=th.closest('table'),idx=[...th.parentNode.children].indexOf(th);
  const rows=[...table.tBodies[0].rows];
  const dir=th.dataset.dir==='asc'?-1:1;
  [...table.tHead.rows[0].cells].forEach(c=>delete c.dataset.dir);
  th.dataset.dir=dir===1?'asc':'desc';
  rows.sort((a,b)=>{
    const x=a.cells[idx].dataset.v??a.cells[idx].textContent;
    const y=b.cells[idx].dataset.v??b.cells[idx].textContent;
    const nx=parseFloat(x),ny=parseFloat(y);
    if(!isNaN(nx)&&!isNaN(ny))return (nx-ny)*dir;
    return String(x).localeCompare(String(y))*dir;
  });
  rows.forEach(r=>table.tBodies[0].appendChild(r));
}
document.addEventListener('click',e=>{if(e.target.tagName==='TH')sortTable(e.target);});
let timer=null;
function toggleRefresh(btn){
  if(timer){clearInterval(timer);timer=null;btn.textContent='Auto-refresh: OFF';}
  else{timer=setInterval(()=>location.reload(),10000);btn.textContent='Auto-refresh: ON';}
}
"""


def _fmt(value, digits=2):
    if value is None:
        return "<span class='muted'>—</span>"
    if isinstance(value, float):
        return f"{value:,.{digits}f}"
    return html.escape(str(value))


def _table(headers, rows):
    if not rows:
        return "<p class='muted'>no data</p>"
    th = "".join(f"<th>{html.escape(h)}</th>" for h in headers)
    body = []
    for row in rows:
        tds = []
        for cell in row:
            if isinstance(cell, tuple):
                text, sort_val = cell
                tds.append(f"<td data-v='{html.escape(str(sort_val))}'>{text}</td>")
            else:
                tds.append(f"<td>{cell}</td>")
        body.append("<tr>" + "".join(tds) + "</tr>")
    return (f"<table><thead><tr>{th}</tr></thead><tbody>{''.join(body)}</tbody></table>")


def _avail_badge(block):
    if block.get("available"):
        return "<span class='badge'>live</span>"
    return "<span class='badge off'>no data</span>"


def render_html(payload):
    hb = payload.get("harnessbench", {})
    cb = payload.get("compilebench", {})
    fl = payload.get("fleet", {})

    hb_rows = [[html.escape(r["harness"]), html.escape(r["model"]),
                (_fmt(r["pass_at_1_pct"]) + "%", r["pass_at_1_pct"] if r["pass_at_1_pct"] is not None else -1),
                (_fmt(r["median_wall_ms"], 1), r["median_wall_ms"] if r["median_wall_ms"] is not None else -1),
                (_fmt(r["median_ttft_ms"], 1), r["median_ttft_ms"] if r["median_ttft_ms"] is not None else -1),
                (_fmt(r["tokens_per_pass"], 0), r["tokens_per_pass"] or -1),
                (_fmt(r["usd_per_pass"], 5), r["usd_per_pass"] or -1),
                (_fmt(r["mean_retries"]), r["mean_retries"] or -1),
                (_fmt(r["runs"], 0), r["runs"])] for r in hb.get("rows", [])]
    mode_rows = [[html.escape(r["mode"]),
                  (_fmt(r["pass_at_1_pct"]) + "%", r["pass_at_1_pct"] if r["pass_at_1_pct"] is not None else -1),
                  (_fmt(r["median_wall_ms"], 1), r["median_wall_ms"] if r["median_wall_ms"] is not None else -1),
                  (_fmt(r["median_ttft_ms"], 1), r["median_ttft_ms"] if r["median_ttft_ms"] is not None else -1),
                  (_fmt(r["tokens_per_pass"], 0), r["tokens_per_pass"] or -1),
                  (_fmt(r["usd_per_pass"], 5), r["usd_per_pass"] or -1),
                  (_fmt(r["runs"], 0), r["runs"])] for r in hb.get("micode_modes", [])]

    cb_rows = [[html.escape(r["row"]),
                (_fmt(r["geomean_speedup_vs_c"], 3), r["geomean_speedup_vs_c"] or -1),
                (_fmt(r["median_ipc"], 3), r["median_ipc"] or -1),
                (_fmt(r["median_tma_retiring_pct"], 1), r["median_tma_retiring_pct"] if r["median_tma_retiring_pct"] is not None else -1),
                (_fmt(r["median_energy_j"], 2), r["median_energy_j"] if r["median_energy_j"] is not None else -1),
                (_fmt(r["median_compile_time_s"], 3), r["median_compile_time_s"] if r["median_compile_time_s"] is not None else -1),
                (_fmt(r["benchmarks"], 0), r["benchmarks"])] for r in cb.get("rows", [])]

    tier_rows = [[html.escape(t["tier"]), (_fmt(t["calls"], 0), t["calls"]),
                  (_fmt(t["share_pct"], 1) + "%", t["share_pct"]),
                  (_fmt(t["median_duration_ms"], 1), t["median_duration_ms"] if t["median_duration_ms"] is not None else -1)]
                 for t in fl.get("tiers", [])]
    fleet_summary = _table(
        ["requests", "local offload %", "prompt cache hit %", "median ms", "USD actual", "USD saved vs frontier", "cost model"],
        [[(_fmt(fl.get("requests"), 0), fl.get("requests") or 0),
          (_fmt(fl.get("local_offload_pct"), 1) + "%", fl.get("local_offload_pct") or 0),
          (_fmt(fl.get("prompt_cache_hit_pct"), 1) + "%", fl.get("prompt_cache_hit_pct") or 0),
          (_fmt(fl.get("median_duration_ms"), 1), fl.get("median_duration_ms") or 0),
          (_fmt(fl.get("usd_actual"), 4), fl.get("usd_actual") or 0),
          (_fmt(fl.get("usd_saved_vs_frontier"), 4), fl.get("usd_saved_vs_frontier") or 0),
          html.escape(str(fl.get("usd_model", "n/a")))]]) if fl.get("available") else "<p class='muted'>no data</p>"

    live = fl.get("live")
    live_block = ""
    if live:
        counters = "".join(
            f"<tr><td>{html.escape(k)}</td><td>{_fmt(v, 0)}</td></tr>"
            for k, v in sorted(live.get("tier_counters", {}).items()) if v
        )
        live_block = (
            "<h2>Live router (18496)</h2><section><table><thead><tr><th>metric</th><th>value</th>"
            "</tr></thead><tbody>"
            f"<tr><td>total_requests</td><td>{_fmt(live.get('total_requests'), 0)}</td></tr>"
            f"<tr><td>total_saved_usd</td><td>{_fmt(live.get('total_saved_usd'), 4)}</td></tr>"
            f"<tr><td>total_tokens_saved</td><td>{_fmt(live.get('total_tokens_saved'), 0)}</td></tr>"
            f"{counters}</tbody></table></section>"
        )

    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Forge Unified Leaderboard — #299</title><style>{_CSS}</style></head>
<body>
<div class="controls"><button onclick="toggleRefresh(this)">Auto-refresh: OFF</button>
<button onclick="location.reload()">Reload</button></div>
<h1>Forge Unified Leaderboard</h1>
<div class="sub">Pass@1 · latency · cost across HarnessBench, CompileBench and the Fusen fleet
· generated {html.escape(str(payload.get('generated_at', '')))}</div>

<h2>HarnessBench — harness × model {_avail_badge(hb)}
<span class="muted">({hb.get('files_read', 0)}/{hb.get('files_scanned', 0)} files, {hb.get('rows_read', 0)} runs)</span></h2>
<section>{_table(["harness", "model", "Pass@1 %", "median wall ms", "median TTFT ms",
                  "tokens/pass", "USD/pass", "mean retries", "runs"], hb_rows)}</section>

<h2>MiCode mode breakdown {_avail_badge({"available": bool(hb.get('micode_modes'))})}</h2>
<section>{_table(["mode", "Pass@1 %", "median wall ms", "median TTFT ms", "tokens/pass",
                  "USD/pass", "runs"], mode_rows)}</section>

<h2>CompileBench — geomean speedup vs C {_avail_badge(cb)}
<span class="muted">(baseline {html.escape(str(cb.get('baseline') or '—'))}, run {html.escape(str(cb.get('run_id') or '—'))})</span></h2>
<section>{_table(["row", "geomean speedup vs C", "median IPC", "TMA retiring %",
                  "median energy J", "median compile s", "benchmarks"], cb_rows)}</section>

<h2>Live Fleet &amp; USD Burn {_avail_badge(fl)}</h2>
<section>{fleet_summary}{_table(["tier", "calls", "share %", "median ms"], tier_rows)}</section>
{live_block}
<script>{_JS}</script>
</body></html>
"""


def render_markdown(payload):
    hb, cb, fl = payload.get("harnessbench", {}), payload.get("compilebench", {}), payload.get("fleet", {})
    lines = ["# Forge Unified Leaderboard (#299)",
             f"_generated {payload.get('generated_at', '')}_", ""]
    lines += ["## HarnessBench — harness × model", "",
              "| harness | model | Pass@1 % | median wall ms | median TTFT ms | tokens/pass | USD/pass | runs |",
              "|---|---|---:|---:|---:|---:|---:|---:|"]
    for r in hb.get("rows", [])[:60]:
        lines.append(f"| {r['harness']} | {r['model']} | {r['pass_at_1_pct']} | {r['median_wall_ms']} "
                     f"| {r['median_ttft_ms']} | {r['tokens_per_pass']} | {r['usd_per_pass']} | {r['runs']} |")
    if not hb.get("rows"):
        lines.append("| _no data_ | | | | | | | |")
    lines += ["", "## MiCode modes", "", "| mode | Pass@1 % | median wall ms | USD/pass | runs |",
              "|---|---:|---:|---:|---:|"]
    for r in hb.get("micode_modes", []):
        lines.append(f"| {r['mode']} | {r['pass_at_1_pct']} | {r['median_wall_ms']} | {r['usd_per_pass']} | {r['runs']} |")
    lines += ["", "## CompileBench — geomean speedup vs C", "",
              "| row | geomean speedup vs C | median IPC | TMA retiring % | median energy J | median compile s |",
              "|---|---:|---:|---:|---:|---:|"]
    for r in cb.get("rows", []):
        lines.append(f"| {r['row']} | {r['geomean_speedup_vs_c']} | {r['median_ipc']} "
                     f"| {r['median_tma_retiring_pct']} | {r['median_energy_j']} | {r['median_compile_time_s']} |")
    if not cb.get("rows"):
        lines.append("| _no data_ | | | | | |")
    lines += ["", "## Live Fleet & USD Burn", "",
              f"- requests: **{fl.get('requests', 0)}**",
              f"- local offload: **{fl.get('local_offload_pct')}%**",
              f"- prompt cache hit: **{fl.get('prompt_cache_hit_pct')}%**",
              f"- USD actual: **{fl.get('usd_actual')}** ({fl.get('usd_model')})",
              f"- USD saved vs frontier: **{fl.get('usd_saved_vs_frontier')}**", "",
              "| tier | calls | share % | median ms |", "|---|---:|---:|---:|"]
    for t in fl.get("tiers", []):
        lines.append(f"| {t['tier']} | {t['calls']} | {t['share_pct']} | {t['median_duration_ms']} |")
    live = fl.get("live")
    if live:
        lines += ["", f"Live router at {live.get('url')} ({live.get('ts_utc')}): "
                      f"total_requests {live.get('total_requests')}, "
                      f"total_saved_usd {live.get('total_saved_usd')}, "
                      f"total_tokens_saved {live.get('total_tokens_saved')}"]
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------- HTTP server

class LeaderboardHandler(BaseHTTPRequestHandler):
    server_version = "ForgeLeaderboard/1.0"
    protocol_version = "HTTP/1.1"

    def _send(self, code, body, ctype):
        data = body.encode("utf-8") if isinstance(body, str) else body
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(data)

    def do_GET(self):  # noqa: N802 - BaseHTTPRequestHandler API
        path = self.path.split("?", 1)[0]
        try:
            if path in ("/", "/index.html", "/dashboard"):
                payload = self.server.payload()
                self._send(200, render_html(payload), "text/html; charset=utf-8")
            elif path == "/api/leaderboard":
                payload = self.server.payload()
                self._send(200, json.dumps(payload, indent=2, default=str),
                           "application/json; charset=utf-8")
            elif path == "/health":
                self._send(200, json.dumps({"ok": True}), "application/json; charset=utf-8")
            else:
                self._send(404, json.dumps({"ok": False, "error": "not_found", "path": path}),
                           "application/json; charset=utf-8")
        except (BrokenPipeError, ConnectionResetError):
            pass
        except Exception as exc:  # noqa: BLE001 - never kill the server on one bad request
            self._send(500, json.dumps({"ok": False, "error": str(exc)[:200]}),
                       "application/json; charset=utf-8")

    def do_HEAD(self):  # noqa: N802
        self.do_GET()

    def log_message(self, fmt, *args):  # quiet
        if getattr(self.server, "verbose", False):
            super().log_message(fmt, *args)


class LeaderboardServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, addr, cfg):
        super().__init__(addr, LeaderboardHandler)
        self.cfg = cfg
        self.verbose = bool(cfg.get("verbose"))
        self._cache = None
        self._cache_ts = 0.0

    def payload(self):
        import time
        now = time.monotonic()
        ttl = float(self.cfg.get("ttl", 5.0))
        if self._cache is None or (now - self._cache_ts) >= ttl:
            self._cache = build_payload(
                harnessbench_glob=self.cfg.get("harnessbench_glob"),
                compilebench_dir=self.cfg.get("compilebench_dir"),
                fusen_jsonl=self.cfg.get("fusen_jsonl"),
                fusen_stats_url=self.cfg.get("fusen_stats_url"),
                live=not self.cfg.get("no_live", False),
            )
            self._cache_ts = now
        return self._cache


def serve(host, port, cfg, verbose=False):
    cfg = dict(cfg or {})
    cfg["verbose"] = verbose
    httpd = LeaderboardServer((host, port), cfg)
    print(f"[p299] leaderboard on http://{host}:{httpd.server_address[1]}/ "
          f"(api: /api/leaderboard, health: /health)", flush=True)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()
    return httpd


# ---------------------------------------------------------------------------- CLI

def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=18499)
    ap.add_argument("--harnessbench-glob", default=None)
    ap.add_argument("--compilebench-dir", default=None)
    ap.add_argument("--fusen-jsonl", default=None)
    ap.add_argument("--fusen-stats-url", default=FUSEN_STATS_URL)
    ap.add_argument("--no-live", action="store_true", help="skip the live 18496 probe")
    ap.add_argument("--snapshot-json", default=None, help="write payload JSON and exit")
    ap.add_argument("--snapshot-md", default=None, help="write payload Markdown and exit")
    ap.add_argument("--ttl", type=float, default=5.0, help="payload cache seconds")
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args(argv)

    cfg = {"harnessbench_glob": args.harnessbench_glob, "compilebench_dir": args.compilebench_dir,
           "fusen_jsonl": args.fusen_jsonl, "fusen_stats_url": args.fusen_stats_url,
           "no_live": args.no_live, "ttl": args.ttl}

    if args.snapshot_json or args.snapshot_md:
        payload = build_payload(cfg["harnessbench_glob"], cfg["compilebench_dir"],
                                cfg["fusen_jsonl"], cfg["fusen_stats_url"], live=not args.no_live)
        if args.snapshot_json:
            out = Path(args.snapshot_json)
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
            print(f"[p299] wrote {out}")
        if args.snapshot_md:
            out = Path(args.snapshot_md)
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(render_markdown(payload), encoding="utf-8")
            print(f"[p299] wrote {out}")
        return 0

    serve(args.host, args.port, cfg, verbose=args.verbose)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
