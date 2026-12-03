#!/usr/bin/env python3
"""
Unified 4-Node Fleet RSI Ledger (`axon.fleet_rsi_ledger/1`).

Measures the whole RSI fleet as one economic + latency object instead of four
blind spots:

  - `gpumaster_gpu0` / `gpumaster_gpu1` (RTX PRO 6000 Blackwell 96GB, owned power)
  - `evo`                  (Vulkan / off-peak federated LoRA synth, 07:00Z-10:00Z blackout)
  - `megapc_5090`          (RTX 5090 32GB canary verifier — STRICTLY read-only, never mutates Op's services)
  - `gcp_rtx_pro_6000`     (cloud RTX PRO 6000 96GB, metered $/hr, separate from owned electricity)

KPIs: active nodes, total fleet VRAM GiB, owned electricity $/day vs cloud metered
$/day (never merged), true deduplicated `$0` local share %, Sonnet wall-clock drag
(Sonnet vs local p50/p95/total wait minutes + speedup ratio) and kJ per verified
session. Writes atomic `fleet_rsi_ledger.json` + `FLEET_RSI_LEDGER.md`.

The deduplication fixes the outer+inner Loopgate double-count: a `claude-fusen`
request is captured twice in `turnrefs-*.jsonl` (the outer Loopgate hop and the
inner router hop), so a naive count inflates frontier turns and deflates the true
`$0` local share.

Stdlib only. All remote probing is strictly read-only (GET health endpoints).
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Callable, Iterable

SCHEMA = "axon.fleet_rsi_ledger/1"
DEFAULT_OUT_DIR = Path("/var/lib/axon-forge")
DEFAULT_SINCE = os.environ.get("FLEET_RSI_SINCE", "24h")
DEFAULT_TURNREFS_DIR = Path(
    os.environ.get("TRAINLOOP_DATA_DIR", str(Path.home() / ".claude-code-router" / "training-data"))
)

HTTP_TIMEOUT_S = 1.5
KWH_USD = 0.14  # owned electricity price ($/kWh)
SECONDS_PER_DAY = 86400.0
GCP_USD_HR_ENV = "GCP_RTX_PRO_6000_USD_HR"
GCP_USD_HR_DEFAULT = 2.50

# `claude-fusen` outer Loopgate hop + inner router hop are the SAME logical turn.
FUSEN_MODEL = "claude-fusen"
_LOCAL_MODEL_KEYS = ("inkling", "qwen", "cere", "ollama", "llama", "gemma", "local", "-fast", "mini")
_LOCAL_ROUTE_KEYS = ("local", "model-substitute", "tier0", "tier-0", "substitute")
_FRONTIER_MODEL_KEYS = ("sonnet", "opus", "haiku", "claude-3", "claude-4", "claude-5", "gpt", "gemini")
_SONNET_KEYS = ("sonnet",)

# ── Canonical 4-node fleet inventory ─────────────────────────────────────────

FLEET_NODES: dict[str, dict[str, Any]] = {
    "gpumaster_gpu0": {
        "node_id": "gpumaster_gpu0",
        "host": "gpumaster",
        "device": "cuda:0",
        "gpu": "RTX PRO 6000 Blackwell",
        "vram_gib": 96.0,
        "urls": ["http://127.0.0.1:18485"],
        "health_paths": ["/healthz", "/v1/models"],
        "cost_mode": "owned_power",
        "tdp_w": 325.0,
        "role": "live_tier0_editswap",
        "read_only": False,
        "local_nvidia_index": 0,
    },
    "gpumaster_gpu1": {
        "node_id": "gpumaster_gpu1",
        "host": "gpumaster",
        "device": "cuda:1",
        "gpu": "RTX PRO 6000 Blackwell",
        "vram_gib": 96.0,
        "urls": ["http://127.0.0.1:18307"],
        "health_paths": ["/healthz", "/v1/models"],
        "cost_mode": "owned_power",
        "tdp_w": 325.0,
        "role": "live_tier0_teacher_synthesis",
        "read_only": False,
        "local_nvidia_index": 1,
    },
    "evo": {
        "node_id": "evo",
        "host": "evo",
        "host_ip": "100.108.15.122",
        "device": "vulkan",
        "gpu": "AMD integrated (Vulkan, off-peak)",
        "vram_gib": 96.0,
        "urls": ["http://127.0.0.1:18351"],
        "health_paths": ["/healthz", "/v1/models"],
        "cost_mode": "owned_power",
        "tdp_w": 120.0,
        "blackout_utc": (7, 10),
        "role": "federated_lora_synth_offpeak",
        "read_only": False,
    },
    "megapc_5090": {
        "node_id": "megapc_5090",
        "host": "megapc-wsl",
        "host_ip": "100.119.214.115",
        "device": "cuda",
        "gpu": "RTX 5090",
        "vram_gib": 32.0,
        "urls": ["http://100.119.214.115:11435", "http://127.0.0.1:18355"],
        "health_paths": ["/v1/models", "/api/tags"],
        "cost_mode": "owned_power",
        "tdp_w": 450.0,
        "role": "canary_verifier_hedge",
        # NEVER mutates/restarts Op's services: GET-only probes, no restart, no dispatch.
        "read_only": True,
    },
    "gcp_rtx_pro_6000": {
        "node_id": "gcp_rtx_pro_6000",
        "host": "gcp",
        "device": "cuda",
        "gpu": "RTX PRO 6000",
        "vram_gib": 96.0,
        "urls": ["http://127.0.0.1:18360"],
        "health_paths": ["/healthz", "/v1/models"],
        "cost_mode": "cloud_metered",
        "hourly_usd": GCP_USD_HR_DEFAULT,
        "hourly_usd_env": GCP_USD_HR_ENV,
        "tdp_w": 325.0,
        "role": "burst_lora_sweep_full_eval",
        "read_only": False,
    },
}


def utc_now() -> dt.datetime:
    return dt.datetime.now(dt.timezone.utc)


def _num(v: Any, default: float = 0.0) -> float:
    try:
        f = float(v)
    except (TypeError, ValueError):
        return default
    return f if f == f else default


def _pct(n: float, d: float) -> float | None:
    return round(100.0 * n / d, 2) if d else None


def _p50(vals: Iterable[float]) -> float | None:
    vals = [v for v in vals if isinstance(v, (int, float))]
    return round(statistics.median(vals), 2) if vals else None


def _p95(vals: Iterable[float]) -> float | None:
    vals = sorted(v for v in vals if isinstance(v, (int, float)))
    if not vals:
        return None
    idx = max(0, min(len(vals) - 1, int(round(0.95 * (len(vals) - 1)))))
    return round(vals[idx], 2)


def _ratio(num: float | None, den: float | None, digits: int = 3) -> float | None:
    if num is None or den is None or den <= 0:
        return None
    return round(num / den, digits)


def gcp_hourly_usd(env: dict[str, str] | None = None) -> float:
    """Cloud metered rate, env-overridable via `GCP_RTX_PRO_6000_USD_HR` (falls back to $2.50/hr)."""
    env = os.environ if env is None else env
    raw = (env.get(GCP_USD_HR_ENV) or "").strip()
    if not raw:
        return GCP_USD_HR_DEFAULT
    try:
        val = float(raw)
    except ValueError:
        return GCP_USD_HR_DEFAULT
    return val if val >= 0.0 and val == val else GCP_USD_HR_DEFAULT


def in_blackout(now_utc: dt.datetime, blackout_utc: tuple[int, int] | list[int] | None) -> bool:
    """True when `now_utc` (UTC) is inside the half-open blackout window `[start, end)`."""
    if not blackout_utc:
        return False
    start, end = int(blackout_utc[0]), int(blackout_utc[1])
    hour = now_utc.hour
    if start == end:
        return False
    if start < end:
        return start <= hour < end
    return hour >= start or hour < end  # wraps midnight


# ── Probing (strictly read-only) ─────────────────────────────────────────────

def _default_http_probe(url: str, timeout_s: float = HTTP_TIMEOUT_S) -> tuple[int, dict[str, Any]]:
    req = urllib.request.Request(url, method="GET", headers={"User-Agent": "axon-fleet-rsi-ledger/1"})
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            status = int(getattr(resp, "status", None) or resp.getcode())
            raw = resp.read(65536)
    except (urllib.error.URLError, OSError, ValueError) as exc:
        return 0, {"error": str(exc)}
    try:
        body = json.loads(raw.decode("utf-8", errors="replace"))
    except ValueError:
        body = {}
    if not isinstance(body, dict):
        body = {"body_type": type(body).__name__}
    return status, body


def _default_nvidia_probe(index: int) -> dict[str, Any]:
    smi = shutil.which("nvidia-smi")
    if not smi:
        return {"ok": False, "error": "nvidia-smi unavailable"}
    cmd = [
        smi, "-i", str(index),
        "--query-gpu=name,memory.used,memory.total,utilization.gpu,power.draw",
        "--format=csv,noheader,nounits",
    ]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=10, check=False)
    except (OSError, subprocess.SubprocessError) as exc:
        return {"ok": False, "error": str(exc)}
    if proc.returncode != 0 or not proc.stdout.strip():
        return {"ok": False, "error": (proc.stderr or "nvidia-smi failed").strip()[:200]}
    parts = [p.strip() for p in proc.stdout.strip().splitlines()[0].split(",")]
    if len(parts) < 5:
        return {"ok": False, "error": "nvidia-smi short output"}
    used_mib, total_mib = _num(parts[1]), _num(parts[2])
    util = _num(parts[3])
    power = _num(parts[4])
    return {
        "ok": True,
        "name": parts[0],
        "util_pct": util,
        "power_w": power,
        "vram_used_gib": round(used_mib / 1024.0, 2),
        "vram_total_gib": round(total_mib / 1024.0, 2),
    }


def probe_node(
    node: dict[str, Any],
    *,
    now_utc: dt.datetime,
    http_probe: Callable[[str, float], tuple[int, dict[str, Any]]] | None = None,
    nvidia_probe: Callable[[int], dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Read-only health probe of one node. Never mutates or restarts anything."""
    http_probe = http_probe or _default_http_probe
    entry: dict[str, Any] = {
        "node_id": node["node_id"],
        "host": node.get("host"),
        "gpu": node["gpu"],
        "role": node["role"],
        "cost_mode": node["cost_mode"],
        "read_only": bool(node.get("read_only")),
        "status": "unknown",
        "probed": False,
        "latency_ms": None,
        "checked_urls": [],
        "power_w": None,
        "vram_used_gib": None,
        "vram_total_gib": None,
        "util_pct": None,
        "error": None,
    }
    blackout = node.get("blackout_utc")
    if blackout and in_blackout(now_utc, blackout):
        entry["status"] = "blackout_protected"
        entry["note"] = f"skipped during {blackout[0]:02d}:00Z-{blackout[1]:02d}:00Z blackout"
        return entry

    idx = node.get("local_nvidia_index")
    nv: dict[str, Any] = {}
    if idx is not None:
        nv = (nvidia_probe or _default_nvidia_probe)(int(idx))
        if nv.get("ok"):
            entry["power_w"] = _num(nv.get("power_w")) or None
            entry["vram_used_gib"] = _num(nv.get("vram_used_gib")) or None
            entry["vram_total_gib"] = _num(nv.get("vram_total_gib")) or None
            entry["util_pct"] = _num(nv.get("util_pct")) or None
        else:
            entry["error"] = nv.get("error")

    best_ms: float | None = None
    for url in node["urls"]:
        for path in node["health_paths"]:
            full = f"{url.rstrip('/')}{path}"
            entry["checked_urls"].append(full)
            entry["probed"] = True
            try:
                status, body = http_probe(full, HTTP_TIMEOUT_S)
            except Exception as exc:  # probe must never raise
                entry["error"] = str(exc)[:200]
                continue
            ms = _num(body.get("latency_ms"), -1.0)
            ms = None if ms is None or ms < 0 else ms
            reported_down = (
                str(body.get("status", "")).lower() == "down"
                or body.get("ok") is False
                or body.get("healthy") is False
                or bool(body.get("down"))
            )
            if status == 200 and not reported_down:
                best_ms = ms if best_ms is None else min(best_ms, ms)  # type: ignore[arg-type]
                entry["status"] = "up"
                entry["error"] = None
    if (entry["status"] != "up" and entry["power_w"] is not None
            and node.get("local_nvidia_index") is not None):
        # Local GPU answers nvidia-smi even when the HTTP endpoint is down.
        entry["status"] = "up"
        entry["note"] = "http health failed; local nvidia-smi telemetry present"
    if entry["status"] != "up":
        entry["status"] = "down"
        entry["latency_ms"] = None
    else:
        entry["latency_ms"] = best_ms
    return entry


def probe_fleet_nodes(
    now_utc: dt.datetime | None = None,
    http_probe: Callable[[str, float], tuple[int, dict[str, Any]]] | None = None,
    nvidia_probe: Callable[[int], dict[str, Any]] | None = None,
) -> dict[str, dict[str, Any]]:
    """Probe every canonical fleet node read-only; `evo` is skipped inside its blackout."""
    now_utc = (now_utc or utc_now()).astimezone(dt.timezone.utc)
    return {
        nid: probe_node(node, now_utc=now_utc, http_probe=http_probe, nvidia_probe=nvidia_probe)
        for nid, node in FLEET_NODES.items()
    }


# ── Turn classification + deduplicated local-vs-frontier math ───────────────

def _model_of(rec: dict[str, Any]) -> str:
    out = rec.get("output") if isinstance(rec.get("output"), dict) else {}
    inp = rec.get("input") if isinstance(rec.get("input"), dict) else {}
    for cand in (
        rec.get("upstream_model"),
        out.get("model"),
        inp.get("model"),
        rec.get("model"),
        rec.get("requested_model"),
    ):
        if isinstance(cand, str) and cand.strip():
            return cand.strip().lower()
    return ""


def _route_of(rec: dict[str, Any]) -> str:
    for cand in (rec.get("route"), rec.get("upstream_route"), rec.get("tier")):
        if isinstance(cand, str) and cand.strip():
            return cand.strip().lower()
    return ""


def _target_of(rec: dict[str, Any]) -> str:
    for cand in (rec.get("upstream_target"), rec.get("target"), rec.get("base_url")):
        if isinstance(cand, str) and cand.strip():
            return cand.strip().lower()
    return ""


def _hop_of(rec: dict[str, Any]) -> str:
    for cand in (rec.get("hop"), rec.get("loopgate_hop"), rec.get("loop_hop"), rec.get("loop")):
        if isinstance(cand, str) and cand.strip():
            return cand.strip().lower()
    return ""


def _is_fusen(model: str, requested: str) -> bool:
    return FUSEN_MODEL in model or FUSEN_MODEL in requested


_LOCAL_TARGET_KEYS = ("127.0.0.1", "localhost", "::1", "0.0.0.0")


def _is_local(model: str, route: str, target: str) -> bool:
    if any(k in route for k in _LOCAL_ROUTE_KEYS):
        return True
    if any(k in model for k in _LOCAL_MODEL_KEYS):
        return True
    return any(k in target for k in _LOCAL_TARGET_KEYS)


def _is_sonnet(model: str) -> bool:
    return any(k in model for k in _SONNET_KEYS)


def _is_frontier(model: str, route: str) -> bool:
    if any(k in route for k in _LOCAL_ROUTE_KEYS):
        return False
    if _is_sonnet(model):
        return True
    return any(k in model for k in _FRONTIER_MODEL_KEYS)


def _wait_ms(rec: dict[str, Any]) -> float | None:
    for key in ("latency_ms", "wait_ms", "duration_ms", "wall_ms"):
        v = _num(rec.get(key), -1.0)
        if v is not None and v >= 0:
            return v
    return None


def _turn_identity(rec: dict[str, Any], idx: int) -> str:
    turn_id = rec.get("turn_id")
    if isinstance(turn_id, str) and turn_id.strip():
        return f"turn:{turn_id.strip()}"
    session = str(rec.get("session_id") or "unknown")
    req = str(rec.get("request_id") or "")
    if req:
        return f"req:{session}:{req}"
    return f"row:{session}:{idx}"


def _latency_stats(waits_ms: list[float]) -> dict[str, Any]:
    total_min = round(sum(waits_ms) / 60000.0, 3)
    return {
        "turns": len(waits_ms),
        "total_wait_min": total_min,
        "p50_ms": _p50(waits_ms),
        "p95_ms": _p95(waits_ms),
    }


def _since_cutoff(since: str | None, now_utc: dt.datetime | None = None) -> dt.datetime | None:
    """Parse `--since` (`YYYY-MM-DD`, `24h`/`7d`, or `all`) into a UTC cutoff (None = all)."""
    if not since or str(since).strip().lower() in ("all", "", "none", "*"):
        return None
    text = str(since).strip().lower()
    if now_utc is None:
        now_utc = utc_now()
    now_utc = now_utc.astimezone(dt.timezone.utc)
    m = re.fullmatch(r"(\d+(?:\.\d+)?)([hdwm])", text)
    if m:
        amount, unit = float(m.group(1)), m.group(2)
        # `m` is months (30d), not minutes.
        factor = {"h": 1.0, "d": 24.0, "w": 168.0, "m": 43200.0}[unit]
        return now_utc - dt.timedelta(hours=amount * factor)
    try:
        # A `YYYY-MM-DD` window starts at UTC midnight of that day.
        return dt.datetime.strptime(text, "%Y-%m-%d").replace(tzinfo=dt.timezone.utc)
    except ValueError:
        return None


def _row_ts(rec: dict[str, Any]) -> dt.datetime | None:
    for key in ("ts", "timestamp", "created_at", "time"):
        val = rec.get(key)
        if isinstance(val, str) and val.strip():
            try:
                parsed = dt.datetime.fromisoformat(val.strip().replace("Z", "+00:00"))
            except ValueError:
                continue
            if parsed.tzinfo is None:
                parsed = parsed.replace(tzinfo=dt.timezone.utc)
            return parsed.astimezone(dt.timezone.utc)
        if isinstance(val, (int, float)):
            try:
                return dt.datetime.fromtimestamp(float(val), dt.timezone.utc)
            except (OverflowError, OSError, ValueError):
                continue
    return None


def _file_day(fp: Path) -> dt.datetime | None:
    """Day parsed from a `turnrefs-YYYY-MM-DD.jsonl` name (None when unparseable)."""
    m = re.search(r"(\d{4}-\d{2}-\d{2})", fp.name)
    if not m:
        return None
    try:
        return dt.datetime.strptime(m.group(1), "%Y-%m-%d").replace(tzinfo=dt.timezone.utc)
    except ValueError:
        return None


def select_turnref_files(turnrefs_dir: Path | str, since: str | None = "24h",
                         now_utc: dt.datetime | None = None) -> list[Path]:
    """Pick the turnref files a `--since` window needs, so `--probe` skips 562K historical rows."""
    path = Path(turnrefs_dir)
    try:
        if path.is_file():
            files = [path]
        elif path.is_dir():
            files = sorted(path.glob("turnrefs-*.jsonl")) or sorted(path.glob("*.jsonl"))
        else:
            return []
    except OSError:
        return []
    cutoff = _since_cutoff(since, now_utc)
    if cutoff is None:
        return files
    kept: list[Path] = []
    for fp in files:
        day = _file_day(fp)
        if day is None:
            kept.append(fp)  # unparseable name: keep, filtered per row below
            continue
        if day.date() >= cutoff.date():
            kept.append(fp)
    return kept


def compute_deduped_local_vs_frontier(turnrefs_path: Path | str,
                                     since: str | None = "all",
                                     now_utc: dt.datetime | None = None) -> dict[str, Any]:
    """
    True `$0` local share and Sonnet/local wall-clock drag from `turnrefs-*.jsonl`.

    Fixes the outer+inner Loopgate double-count: `claude-fusen` turns are counted
    once per unique `upstream_model` (outer hop + inner router hop collapse), while
    direct non-fusen turns are counted individually.
    """
    path = Path(turnrefs_path)
    rows: list[dict[str, Any]] = []
    cutoff = _since_cutoff(since, now_utc)
    try:
        for fp in select_turnref_files(path, since, now_utc):
            for rec in _read_jsonl(fp):
                if cutoff is not None:
                    ts = _row_ts(rec)
                    if ts is not None and ts < cutoff:
                        continue
                rows.append(rec)
    except OSError:
        rows = []

    fusen_by_model: dict[str, dict[str, Any]] = {}
    direct: list[dict[str, Any]] = []
    raw_rows = 0
    fusen_raw_rows = 0
    dropped_hops = 0

    for idx, rec in enumerate(rows):
        raw_rows += 1
        model = _model_of(rec)
        requested = str(rec.get("requested_model") or "").lower()
        route = _route_of(rec)
        target = _target_of(rec)
        if _is_fusen(model, requested):
            fusen_raw_rows += 1
            key = model or requested or FUSEN_MODEL
            hop = _hop_of(rec)
            prev = fusen_by_model.get(key)
            if prev is None:
                fusen_by_model[key] = {
                    "model": key,
                    "hop": hop,
                    "identity": _turn_identity(rec, idx),
                    "wait_ms": _wait_ms(rec),
                    "hops": {hop} if hop else set(),
                }
            else:
                dropped_hops += 1
                if hop:
                    prev["hops"].add(hop)
                if not prev["identity"].startswith("row:") or _turn_identity(rec, idx).startswith(("turn:", "req:")):
                    prev["identity"] = _turn_identity(rec, idx)
                if prev["wait_ms"] is None:
                    prev["wait_ms"] = _wait_ms(rec)
            continue
        direct.append({"model": model, "route": route, "target": target, "wait_ms": _wait_ms(rec)})

    # Collapse fusen entries that share the same logical turn identity (outer+inner).
    by_identity: dict[str, dict[str, Any]] = {}
    for entry in fusen_by_model.values():
        prev = by_identity.get(entry["identity"])
        if prev is None:
            by_identity[entry["identity"]] = entry
        else:
            dropped_hops += 1
            prev["hops"] |= entry["hops"]
            if prev["wait_ms"] is None:
                prev["wait_ms"] = entry["wait_ms"]
    fusen_turns = list(by_identity.values())

    local_waits: list[float] = []
    sonnet_waits: list[float] = []
    frontier_waits: list[float] = []
    local_turns = 0
    sonnet_turns = 0
    frontier_turns = 0

    for t in fusen_turns:
        model = t["model"]
        if _is_sonnet(model):
            sonnet_turns += 1
            if t["wait_ms"] is not None:
                sonnet_waits.append(t["wait_ms"])
        elif _is_frontier(model, ""):
            frontier_turns += 1
            if t["wait_ms"] is not None:
                frontier_waits.append(t["wait_ms"])
        else:
            # A claude-fusen hop whose upstream is neither a frontier nor a Sonnet
            # model is the $0 local GPU hop.
            local_turns += 1
            if t["wait_ms"] is not None:
                local_waits.append(t["wait_ms"])

    for t in direct:
        if _is_local(t["model"], t["route"], t["target"]):
            local_turns += 1
            if t["wait_ms"] is not None:
                local_waits.append(t["wait_ms"])
        elif _is_sonnet(t["model"]):
            sonnet_turns += 1
            if t["wait_ms"] is not None:
                sonnet_waits.append(t["wait_ms"])
        elif _is_frontier(t["model"], t["route"]):
            frontier_turns += 1
            if t["wait_ms"] is not None:
                frontier_waits.append(t["wait_ms"])

    deduped_total = len(fusen_turns) + len(direct)
    sonnet = _latency_stats(sonnet_waits)
    local = _latency_stats(local_waits)
    speedup = _ratio(sonnet["p50_ms"], local["p50_ms"]) if sonnet and local else None
    return {
        "raw_rows": raw_rows,
        "fusen_raw_rows": fusen_raw_rows,
        "fusen_unique_turns": len(fusen_turns),
        "fusen_unique_models": sorted(fusen_by_model.keys()),
        "dropped_duplicate_hops": dropped_hops,
        "deduped_total_turns": deduped_total,
        "local_turns": local_turns,
        "frontier_turns": frontier_turns,
        "sonnet_turns": sonnet_turns,
        "zero_dollar_local_share_pct": _pct(local_turns, deduped_total),
        "sonnet": sonnet,
        "local": local,
        "frontier": _latency_stats(frontier_waits),
        "sonnet_wait_min": sonnet["total_wait_min"],
        "local_wait_min": local["total_wait_min"],
        "sonnet_p50_ms": sonnet["p50_ms"],
        "sonnet_p95_ms": sonnet["p95_ms"],
        "local_p50_ms": local["p50_ms"],
        "local_p95_ms": local["p95_ms"],
        "speedup_ratio": speedup,
    }


def _read_jsonl(path: Path) -> Iterable[dict[str, Any]]:
    try:
        with path.open("r", encoding="utf-8", errors="replace") as fh:
            for line in fh:
                line = line.strip()
                if not line.startswith("{"):
                    continue
                try:
                    row = json.loads(line)
                except ValueError:
                    continue
                if isinstance(row, dict):
                    yield row
    except OSError:
        return


# ── Fleet economics ──────────────────────────────────────────────────────────

def _cloud_gpu_idle(probe: dict[str, Any]) -> bool:
    """A metered cloud box is *active* only when something says it is serving:
    its health endpoint answered, or its GPU shows load/power. A box that
    merely appears in the inventory (health endpoint down, no telemetry) is
    provisioned, not active, and must not be billed as running."""
    if probe.get("probed"):
        return False
    util = _num(probe.get("util_pct")) or 0.0
    power = _num(probe.get("power_w")) or 0.0
    return util <= 0.0 and power <= 0.1


def compute_fleet_economics(
    probes: dict[str, dict[str, Any]],
    *,
    kwh_usd: float = KWH_USD,
    hourly_usd: float | None = None,
) -> dict[str, Any]:
    """Owned electricity $/day and cloud metered $/day — kept strictly separate."""
    hourly_usd = gcp_hourly_usd() if hourly_usd is None else float(hourly_usd)
    owned_nodes: list[str] = []
    cloud_nodes: list[str] = []
    owned_w = 0.0
    cloud_usd_day = 0.0
    total_vram = 0.0
    active = 0
    blackout_protected: list[str] = []
    down: list[str] = []

    for nid, node in FLEET_NODES.items():
        probe = probes.get(nid, {})
        total_vram += _num(node.get("vram_gib"))
        status = probe.get("status", "unknown")
        if status == "up":
            active += 1
        elif status == "blackout_protected":
            blackout_protected.append(nid)
        elif status == "down":
            down.append(nid)
        if node["cost_mode"] == "cloud_metered":
            cloud_nodes.append(nid)
            cloud_usd_day += hourly_usd * 24.0
        else:
            owned_nodes.append(nid)
            pw = probe.get("power_w")
            watts = _num(pw) if pw else _num(node.get("tdp_w"))
            owned_w += watts

    owned_kwh_day = owned_w * SECONDS_PER_DAY / 3_600_000.0
    active_cloud_usd_day = sum(hourly_usd * 24.0 for nid in cloud_nodes if (probes.get(nid) or {}).get("status") == "up")
    return {
        "active_nodes": active,
        "total_nodes": len(FLEET_NODES),
        "total_fleet_vram_gib": round(total_vram, 2),
        "owned_power_nodes": owned_nodes,
        "cloud_metered_nodes": cloud_nodes,
        "owned_watts": round(owned_w, 2),
        "owned_kwh_per_day": round(owned_kwh_day, 4),
        "owned_electricity_usd_per_day": round(owned_kwh_day * kwh_usd, 4),
        "kwh_usd": kwh_usd,
        "cloud_metered_usd_per_day": round(cloud_usd_day, 4),
        "cloud_if_running_usd_per_day": round(cloud_usd_day, 4),
        "active_cloud_usd_per_day": round(active_cloud_usd_day, 4),
        "cloud_hourly_usd": hourly_usd,
        "blackout_protected_nodes": blackout_protected,
        "down_nodes": down,
        "read_only_nodes": sorted(n for n, v in FLEET_NODES.items() if v.get("read_only")),
    }


def _kj_per_verified_session(turnrefs_dir: Path) -> tuple[float | None, str | None]:
    """kJ per verified session from `rsi_cycle_ledger.jsonl` (telemetry dir) or turnref joules."""
    for cand in (turnrefs_dir / "rsi_cycle_ledger.jsonl", DEFAULT_OUT_DIR / "telemetry" / "rsi_cycle_ledger.jsonl"):
        rows = list(_read_jsonl(cand)) if cand.is_file() else []
        joules = 0.0
        passes = 0
        for r in rows:
            res = r.get("resources") if isinstance(r.get("resources"), dict) else {}
            joules += _num(res.get("est_gpu_joules"))
            funnel = r.get("data_funnel") if isinstance(r.get("data_funnel"), dict) else {}
            passes += int(_num(funnel.get("hard_outcome_verified_passes")))
        if passes > 0 and joules > 0:
            return round(joules / 1000.0 / passes, 4), str(cand)
    return None, None


def _atomic_write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=str(path.parent), prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
        os.replace(tmp, path)
    except OSError:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def _f(v: Any, digits: int = 2) -> str:
    return "—" if v is None else f"{float(v):.{digits}f}"


def render_markdown(ledger: dict[str, Any]) -> str:
    econ = ledger["economics"]
    ded = ledger["deduped_local_vs_frontier"]
    lines = [
        "# Unified Fleet RSI Ledger",
        "",
        f"_Generated {ledger['ts']} — schema `{SCHEMA}` — nodes `{econ['active_nodes']}/{econ['total_nodes']}` active_",
        "",
        "## Fleet Inventory",
        "",
        "| Node | GPU | VRAM GiB | Role | Cost mode | TDP W | Status |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for nid, node in FLEET_NODES.items():
        probe = ledger["probes"].get(nid, {})
        lines.append(
            f"| `{nid}` | {node['gpu']} | {_f(node['vram_gib'], 0)} | {node['role']} | {node['cost_mode']} | "
            f"{_f(node['tdp_w'], 0)} | {probe.get('status', 'unknown')} |"
        )
    lines += [
        "",
        "## Economics (owned electricity vs cloud metered — never merged)",
        "",
        f"- Owned power: `{econ['owned_watts']}` W → `{econ['owned_kwh_per_day']}` kWh/day → "
        f"**`${econ['owned_electricity_usd_per_day']}`/day** @ `${econ['kwh_usd']}`/kWh",
        f"- Cloud metered: **`${econ['cloud_metered_usd_per_day']}`/day** @ `${econ['cloud_hourly_usd']}`/hr "
        f"({', '.join(econ['cloud_metered_nodes']) or 'none'})",
        f"- Total fleet VRAM: `{econ['total_fleet_vram_gib']}` GiB | read-only nodes: "
        f"{', '.join(econ['read_only_nodes']) or 'none'} | blackout-protected: "
        f"{', '.join(econ['blackout_protected_nodes']) or 'none'}",
        "",
        "## Deduplicated Local vs Frontier (outer+inner Loopgate double-count fixed)",
        "",
        f"- Raw rows `{ded['raw_rows']}` → deduped turns `{ded['deduped_total_turns']}` "
        f"(dropped `{ded['dropped_duplicate_hops']}` duplicate `claude-fusen` hops)",
        f"- True `$0` local share: **`{_f(ded['zero_dollar_local_share_pct'])}%`** "
        f"(local `{ded['local_turns']}` / frontier `{ded['frontier_turns']}` / sonnet `{ded['sonnet_turns']}`)",
        "",
        "| Route | turns | p50 ms | p95 ms | total wait min |",
        "| --- | --- | --- | --- | --- |",
        f"| Sonnet | {ded['sonnet']['turns']} | {_f(ded['sonnet_p50_ms'], 1)} | {_f(ded['sonnet_p95_ms'], 1)} | "
        f"{_f(ded['sonnet_wait_min'], 2)} |",
        f"| Local | {ded['local']['turns']} | {_f(ded['local_p50_ms'], 1)} | {_f(ded['local_p95_ms'], 1)} | "
        f"{_f(ded['local_wait_min'], 2)} |",
        "",
        f"- Sonnet wall-clock drag: `{_f(ded['sonnet_wait_min'], 2)}` min vs local "
        f"`{_f(ded['local_wait_min'], 2)}` min → speedup ratio `{_f(ded['speedup_ratio'])}`",
        f"- kJ per verified session: `{_f(ledger['kj_per_verified_session'], 3)}`",
        "",
    ]
    return "\n".join(lines)


def build_fleet_rsi_ledger(
    turnrefs_dir: Path | str = DEFAULT_TURNREFS_DIR,
    out_dir: Path | str = DEFAULT_OUT_DIR,
    now_utc: dt.datetime | None = None,
    *,
    http_probe: Callable[[str, float], tuple[int, dict[str, Any]]] | None = None,
    nvidia_probe: Callable[[int], dict[str, Any]] | None = None,
    probe: bool = True,
    kwh_usd: float = KWH_USD,
    hourly_usd: float | None = None,
    write_outputs: bool = True,
    since: str = DEFAULT_SINCE,
) -> dict[str, Any]:
    """Build the unified fleet RSI ledger and (atomically) write JSON + Markdown."""
    now_utc = (now_utc or utc_now()).astimezone(dt.timezone.utc)
    turnrefs_dir = Path(turnrefs_dir)
    out_dir = Path(out_dir)

    probes = (
        probe_fleet_nodes(now_utc, http_probe=http_probe, nvidia_probe=nvidia_probe)
        if probe
        else {nid: {"node_id": nid, "status": "not_probed", "probed": False} for nid in FLEET_NODES}
    )
    economics = compute_fleet_economics(probes, kwh_usd=kwh_usd, hourly_usd=hourly_usd)
    deduped = compute_deduped_local_vs_frontier(turnrefs_dir, since=since, now_utc=now_utc)
    kj, kj_source = _kj_per_verified_session(turnrefs_dir)

    ledger: dict[str, Any] = {
        "schema": SCHEMA,
        "ts": now_utc.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "fleet": {nid: {k: v for k, v in node.items()} for nid, node in FLEET_NODES.items()},
        "probes": probes,
        "economics": economics,
        "deduped_local_vs_frontier": deduped,
        "kj_per_verified_session": kj,
        "kj_source": kj_source,
        "turnrefs_dir": str(turnrefs_dir),
        "since": since,
    }
    if write_outputs:
        try:
            _atomic_write(out_dir / "fleet_rsi_ledger.json", json.dumps(ledger, indent=2, sort_keys=True) + "\n")
            _atomic_write(out_dir / "FLEET_RSI_LEDGER.md", render_markdown(ledger))
            ledger["outputs"] = {
                "json": str(out_dir / "fleet_rsi_ledger.json"),
                "markdown": str(out_dir / "FLEET_RSI_LEDGER.md"),
            }
        except OSError as exc:
            ledger["outputs"] = {"error": str(exc)}
    return ledger


def fleet_summary_block(
    turnrefs_dir: Path | str = DEFAULT_TURNREFS_DIR,
    *,
    now_utc: dt.datetime | None = None,
    http_probe=None,
    nvidia_probe=None,
    probe: bool = False,
    since: str = DEFAULT_SINCE,
) -> dict[str, Any]:
    """Compact summary for embedding in other reports (fail-soft: never raises)."""
    try:
        ledger = build_fleet_rsi_ledger(
            turnrefs_dir, now_utc=now_utc, http_probe=http_probe, nvidia_probe=nvidia_probe,
            probe=probe, write_outputs=False, since=since,
        )
        econ, ded = ledger["economics"], ledger["deduped_local_vs_frontier"]
        return {
            "schema": SCHEMA,
            "ts": ledger["ts"],
            "active_nodes": econ["active_nodes"],
            "total_nodes": econ["total_nodes"],
            "total_fleet_vram_gib": econ["total_fleet_vram_gib"],
            "owned_electricity_usd_per_day": econ["owned_electricity_usd_per_day"],
            "cloud_metered_usd_per_day": econ["cloud_metered_usd_per_day"],
            "cloud_if_running_usd_per_day": econ["cloud_if_running_usd_per_day"],
            "active_cloud_usd_per_day": econ["active_cloud_usd_per_day"],
            "zero_dollar_local_share_pct": ded["zero_dollar_local_share_pct"],
            "sonnet_wait_min": ded["sonnet_wait_min"],
            "local_wait_min": ded["local_wait_min"],
            "speedup_ratio": ded["speedup_ratio"],
            "kj_per_verified_session": ledger["kj_per_verified_session"],
            "dropped_duplicate_hops": ded["dropped_duplicate_hops"],
        }
    except Exception as exc:  # a fleet summary must never break its host report
        return {"schema": SCHEMA, "error": str(exc)[:200]}


# ── Self-test ────────────────────────────────────────────────────────────────

def _self_test() -> int:
    import tempfile as _tf

    failures: list[str] = []

    def check(cond: bool, label: str) -> None:
        if not cond:
            failures.append(label)

    check(len(FLEET_NODES) == 5, "fleet_has_5_nodes")
    check(FLEET_NODES["megapc_5090"]["read_only"] is True, "megapc_read_only")
    check(FLEET_NODES["gcp_rtx_pro_6000"]["cost_mode"] == "cloud_metered", "gcp_cloud_metered")
    check(FLEET_NODES["evo"]["blackout_utc"] == (7, 10), "evo_blackout_window")
    check(in_blackout(dt.datetime(2026, 12, 2, 7, 30, tzinfo=dt.timezone.utc), (7, 10)), "blackout_inside")
    check(not in_blackout(dt.datetime(2026, 12, 2, 10, 0, tzinfo=dt.timezone.utc), (7, 10)), "blackout_end_exclusive")

    def fake_http(url: str, timeout_s: float) -> tuple[int, dict[str, Any]]:
        if "18307" in url:
            return 200, {"ok": True, "latency_ms": 12.0}
        if "18485" in url:
            return 200, {"ok": True, "latency_ms": 9.0}
        if "18360" in url:
            return 200, {"ok": True, "latency_ms": 40.0}
        return 0, {"error": "refused"}

    def fake_nvidia(index: int) -> dict[str, Any]:
        return {"ok": True, "name": "RTX PRO 6000", "util_pct": 55.0, "power_w": 210.0,
                "vram_used_gib": 40.0, "vram_total_gib": 96.0}

    probes = probe_fleet_nodes(
        dt.datetime(2026, 12, 2, 8, 0, tzinfo=dt.timezone.utc), http_probe=fake_http, nvidia_probe=fake_nvidia
    )
    check(probes["evo"]["status"] == "blackout_protected", "evo_blackout_status")
    check(not probes["evo"]["probed"], "evo_not_probed")
    check(probes["gpumaster_gpu0"]["status"] == "up", "gpu0_up")
    check(probes["gpumaster_gpu0"]["power_w"] == 210.0, "gpu0_power_from_smi")
    check(probes["megapc_5090"]["status"] == "down", "megapc_down")
    check(probes["megapc_5090"]["read_only"] is True, "megapc_flagged_read_only")

    econ = compute_fleet_economics(probes, kwh_usd=0.14, hourly_usd=2.50)
    check(econ["active_nodes"] == 3, "active_nodes_3")
    check(econ["total_fleet_vram_gib"] == 96 + 96 + 96 + 32 + 96, "fleet_vram_total")
    check(econ["owned_electricity_usd_per_day"] > 0, "owned_cost_positive")
    check(econ["cloud_metered_usd_per_day"] == 60.0, "cloud_cost_60_per_day")
    check(econ["cloud_if_running_usd_per_day"] == 60.0, "cloud_if_running_60_per_day")
    check(econ["active_cloud_usd_per_day"] == 60.0, "cloud_active_matches_when_gcp_up")

    with _tf.TemporaryDirectory() as td:
        tdir = Path(td)
        rows = [
            {"turn_id": "t1", "session_id": "s1", "upstream_model": "claude-fusen", "route": "auto",
             "upstream_target": "http://127.0.0.1:18485", "latency_ms": 300},
            {"turn_id": "t1", "session_id": "s1", "upstream_model": "claude-fusen", "route": "auto",
             "upstream_target": "http://127.0.0.1:18485", "latency_ms": 300},  # inner hop dup
            {"turn_id": "t2", "session_id": "s1", "upstream_model": "claude-sonnet-4-5", "route": "frontier",
             "upstream_target": "https://api.anthropic.com", "latency_ms": 9000},
            {"turn_id": "t3", "session_id": "s2", "upstream_model": "claude-qwen", "route": "model-substitute",
             "upstream_target": "http://127.0.0.1:18307", "latency_ms": 400},
        ]
        (tdir / "turnrefs-2026-12-01.jsonl").write_text(
            "\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
        ded = compute_deduped_local_vs_frontier(tdir, since="all")
        check(ded["raw_rows"] == 4 and ded["deduped_total_turns"] == 3, "fusen_hops_deduped")
        check(ded["dropped_duplicate_hops"] == 1, "one_hop_dropped")
        check(ded["zero_dollar_local_share_pct"] == round(100.0 * 2 / 3, 2), "local_share_exact")
        check(ded["sonnet_p50_ms"] == 9000.0 and ded["sonnet_wait_min"] == 0.15, "sonnet_latency_math")
        check(ded["local_p50_ms"] == 350.0, "local_p50_math")
        check(ded["local_wait_min"] == 0.012, "local_wait_min_math")

        ledger = build_fleet_rsi_ledger(
            tdir, out_dir=tdir / "out",
            now_utc=dt.datetime(2026, 12, 2, 12, 0, tzinfo=dt.timezone.utc),
            http_probe=fake_http, nvidia_probe=fake_nvidia,
        )
        j = Path(ledger["outputs"]["json"])
        m = Path(ledger["outputs"]["markdown"])
        check(j.is_file() and m.is_file(), "outputs_written")
        check(json.loads(j.read_text())["schema"] == SCHEMA, "json_schema")
        check("Unified Fleet RSI Ledger" in m.read_text(), "md_rendered")
        check(not list(tdir.glob(".fleet_rsi_ledger.json.*.tmp")), "no_tmp_leak")
        summary = fleet_summary_block(tdir, probe=False, since="all")
        check(summary.get("zero_dollar_local_share_pct") == ded["zero_dollar_local_share_pct"], "summary_block")

    if os.environ.get(GCP_USD_HR_ENV) is None:
        check(gcp_hourly_usd({}) == 2.50, "gcp_default_rate")
        check(gcp_hourly_usd({GCP_USD_HR_ENV: "1.75"}) == 1.75, "gcp_env_override")
        check(gcp_hourly_usd({GCP_USD_HR_ENV: "junk"}) == 2.50, "gcp_env_fallback")

    if failures:
        print(f"SELF-TEST FAILED: {failures}", file=sys.stderr)
        return 1
    print("self-test OK (axon.fleet_rsi_ledger/1)")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Unified 4-node fleet RSI ledger (axon.fleet_rsi_ledger/1)")
    ap.add_argument("--probe", action="store_true", help="run read-only HTTP/nvidia-smi probes")
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--turnrefs-dir", type=Path, default=DEFAULT_TURNREFS_DIR)
    ap.add_argument("--since", default=DEFAULT_SINCE,
                    help="scan window for turnrefs: YYYY-MM-DD, '24h'/'7d', or 'all' (default 24h)")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--json", action="store_true", help="print the ledger as JSON")
    args = ap.parse_args(argv)
    if args.self_test:
        return _self_test()
    ledger = build_fleet_rsi_ledger(
        args.turnrefs_dir, out_dir=args.out_dir, probe=args.probe, since=args.since,
    )
    if args.json:
        print(json.dumps(ledger, indent=2, sort_keys=True))
    else:
        econ, ded = ledger["economics"], ledger["deduped_local_vs_frontier"]
        print(f"nodes {econ['active_nodes']}/{econ['total_nodes']} active | VRAM {econ['total_fleet_vram_gib']} GiB | "
              f"owned ${econ['owned_electricity_usd_per_day']}/day | cloud ${econ['cloud_metered_usd_per_day']}/day "
              f"(active ${econ['active_cloud_usd_per_day']}) | "
              f"$0 local {ded['zero_dollar_local_share_pct']}% | speedup {ded['speedup_ratio']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
