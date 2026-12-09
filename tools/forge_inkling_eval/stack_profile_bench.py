#!/usr/bin/env python3
"""Stack Profile Bench: cross-stack profiler + ROI-gated axon-metal RSI ticket emitter.

Schema: ``axon.stack_profile_bench.report/1``

Profiles five subsystems from existing (read-only) telemetry and decides which
workloads are worth an axon-metal RSI ticket under an ROI gate:

  1. ``cere_gpu0_evo``      -- GPU0 decode path (metalbench gfx1151/sm120,
                               spec-decode tok/s, metal_rsi step_ms + saxpy BW)
  2. ``axon_polyglot``      -- meta-compiler build pipeline (clang/LTO share)
  3. ``axon_smallmodel``    -- local shadow reviewer (CPU matmul/layernorm)
  4. ``fusen_router``       -- local router overhead vs upstream network wait
  5. ``micode``             -- harnessbench micode rows (tool exec vs wall)

Hard safety guards
------------------
- GPU-1 guard: ``validate_gpu0_only_target`` rejects every known GPU-1 endpoint
  token (``:18307``, ``:18308``, ``cere-t4``, ``gpu1``, ``gpu_1``) and is called
  before any GPU/HTTP probe. This tool never opens a socket by itself; the only
  probe surface is the optional local ``profile_metacompiler.py --run``.
- Frozen baselines (``axon_tools_perf_baseline.json``, ``trainbench_baseline.json``,
  ``trainbench_track_b_baseline.json``) are NEVER touched or overwritten; every
  telemetry read is read-only and tolerates missing/empty files
  (``present: False``, never crash).

ROI gate
--------
A profile is metal-eligible iff ``compute_share_pct >= roi_gate_pct`` (default
5.0) AND ``compute_ms >= min_compute_ms`` (default 1.0) AND its metal target is
not ``none``. Eligible subsystems emit deterministic tickets
(``metal-roi-<subsystem>``) that are deduplicated against the ticket ledger.

Usage:
    stack_profile_bench.py                          # default run + report
    stack_profile_bench.py --probe-live             # + live meta-compiler profile
    stack_profile_bench.py --self-test              # hermetic unit tests
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

SCHEMA = "axon.stack_profile_bench.report/1"
TICKET_SCHEMA = "axon.stack_profile_ticket/1"
TICKETS_FILENAME = "stack_profile_rsi_tickets.jsonl"
VERIFICATION_GATE = "WrongAcc == 0 + interleaved A/B speedup >= 1.05x"

DEFAULT_FORGE_DIR = Path("/var/lib/axon-forge")
DEFAULT_TELEMETRY_DIR = DEFAULT_FORGE_DIR / "telemetry"
DEFAULT_HARNESSBENCH_RUNS = Path(
    "/home/cklaus/projects/aicoding/harnessbench/results/runs.jsonl"
)
PROFILE_METACOMPILER = (
    Path(__file__).resolve().parent.parent / "axon_selfbench" / "profile_metacompiler.py"
)
LIVE_PROBE_TIMEOUT_S = 30

GPU1_TOKENS = ("18307", "18308", "cere-t4", "gpu1", "gpu_1")
FROZEN_BASELINES = (
    "axon_tools_perf_baseline.json",
    "trainbench_baseline.json",
    "trainbench_track_b_baseline.json",
)

# Estimated GPU compute share of a decode step when tok/s or step_ms is present
# (attention/GEMV/SSM kernels dominate; KV-cache + sampling overhead is small).
DECODE_GPU_COMPUTE_SHARE_PCT = 88.0


# ---------------------------------------------------------------------------
# Safety guards
# ---------------------------------------------------------------------------

def validate_gpu0_only_target(target: str) -> None:
    """Raise ValueError if ``target`` names a GPU-1 / non-GPU0 endpoint.

    Must be called before any GPU/HTTP probe. GPU0 (evo, RTX PRO 6000 #0) is
    the only admissible probe target; GPU1 serves production and is untouchable.
    """
    lowered = str(target).lower()
    for token in GPU1_TOKENS:
        if token in lowered:
            raise ValueError(
                f"GPU-1 guard: target {target!r} contains forbidden token {token!r} "
                f"(GPU1 serves production; only GPU0/evo targets are allowed)"
            )


def _frozen_baseline_paths(telemetry_dir: Path) -> list[Path]:
    return [telemetry_dir / name for name in FROZEN_BASELINES]


# ---------------------------------------------------------------------------
# Read-only telemetry helpers (tolerate missing/empty/malformed files)
# ---------------------------------------------------------------------------

def _read_json(path: Path) -> Any | None:
    try:
        if not path.is_file():
            return None
        return json.loads(path.read_text(encoding="utf-8", errors="replace"))
    except Exception:
        return None


def _read_jsonl_tail(path: Path, limit: int = 300) -> list[dict[str, Any]]:
    """Read the last ``limit`` well-formed JSON objects of a JSONL file."""
    try:
        if not path.is_file():
            return []
        out: list[dict[str, Any]] = []
        for ln in path.read_text(encoding="utf-8", errors="replace").splitlines():
            ln = ln.strip()
            if not ln:
                continue
            try:
                obj = json.loads(ln)
            except Exception:
                continue
            if isinstance(obj, dict):
                out.append(obj)
        return out[-limit:] if limit > 0 else out
    except Exception:
        return []


def _median(values: list[float]) -> float | None:
    vals = sorted(v for v in values if isinstance(v, (int, float)))
    if not vals:
        return None
    n = len(vals)
    mid = n // 2
    if n % 2:
        return float(vals[mid])
    return float((vals[mid - 1] + vals[mid]) / 2.0)


def _num(x: Any) -> float | None:
    if isinstance(x, bool) or not isinstance(x, (int, float)):
        return None
    return float(x)


def _parse_trailing_json(stdout: str) -> Any | None:
    """Parse the trailing JSON object from stdout that may contain progress lines."""
    txt = stdout.strip()
    if not txt:
        return None
    try:
        return json.loads(txt)
    except Exception:
        pass
    # Fall back: find the first line that starts a JSON object and parse from there.
    for idx, ln in enumerate(txt.splitlines()):
        if ln.strip().startswith("{"):
            try:
                return json.loads("\n".join(txt.splitlines()[idx:]))
            except Exception:
                continue
    return None


def _blank_profile(subsystem: str) -> dict[str, Any]:
    return {
        "subsystem": subsystem,
        "present": False,
        "wall_ms": None,
        "compute_ms": None,
        "io_wait_ms": None,
        "compute_share_pct": None,
        "metal_target": "none",
        "top_hotspot": "",
        "samples": 0,
        "detail": {},
    }


# ---------------------------------------------------------------------------
# 1. Subsystem analyzer: cere_gpu0_evo
# ---------------------------------------------------------------------------

def profile_cere_gpu0_evo(telemetry_dir: Path) -> dict[str, Any]:
    """GPU0 decode path from metalbench + spec-decode + metal_rsi telemetry."""
    prof = _blank_profile("cere_gpu0_evo")
    prof["metal_target"] = "sm_120_gfx1151"
    prof["top_hotspot"] = (
        "GPU decode fused kernels (RMSNorm+QKV, INT4/NVFP4 GEMV, GDN-SSM)"
    )

    metal = _read_json(telemetry_dir / "metalbench_latest.json") or {}
    spec = _read_json(telemetry_dir / "spec_decode_bench_latest.json") or {}
    cycle = _read_json(telemetry_dir.parent / "metal_rsi" / "latest_cycle.json") or {}

    tracks = metal.get("tracks") if isinstance(metal.get("tracks"), dict) else {}
    live = tracks.get("gpu_gfx1151_live") if isinstance(tracks.get("gpu_gfx1151_live"), dict) else {}
    sm120 = tracks.get("gpu_sm120") if isinstance(tracks.get("gpu_sm120"), dict) else {}
    step = (
        cycle.get("smallmodel_gpu0_step")
        if isinstance(cycle.get("smallmodel_gpu0_step"), dict)
        else {}
    )
    saxpy = {}
    if isinstance(cycle.get("gpu0_evolve"), dict):
        saxpy = (
            cycle["gpu0_evolve"].get("saxpy_winner")
            if isinstance(cycle["gpu0_evolve"].get("saxpy_winner"), dict)
            else {}
        )

    peak_gbps = _num(live.get("gbps"))
    warm_median_us = _num(live.get("warm_median_us"))
    if isinstance(live.get("sweep"), list):
        if peak_gbps is None:
            sweep_vals = [_num(r.get("gbps")) for r in live["sweep"] if isinstance(r, dict)]
            sweep_vals = [v for v in sweep_vals if v is not None]
            if sweep_vals:
                peak_gbps = max(sweep_vals)
        if warm_median_us is None:
            sweep_vals = [
                _num(r.get("warm_median_us")) for r in live["sweep"] if isinstance(r, dict)
            ]
            sweep_vals = [v for v in sweep_vals if v is not None]
            if sweep_vals:
                warm_median_us = max(sweep_vals)

    tok_s = _num(spec.get("tokens_per_s")) or _num(spec.get("spec_tok_s"))
    wall_speedup = _num(spec.get("wall_speedup_x")) or _num(spec.get("wall_speedup"))
    step_ms = _num(step.get("step_ms"))
    saxpy_bw = _num(saxpy.get("effective_bw_gb_s"))

    # Decode wall: ms/tok from tok/s, else the metal_rsi step_ms.
    decode_ms = None
    if tok_s is not None and tok_s > 0:
        decode_ms = 1000.0 / tok_s
    elif step_ms is not None and step_ms > 0:
        decode_ms = step_ms
    if decode_ms is None:
        # Still "present" if we have any GPU0 sweep evidence.
        prof["present"] = bool(peak_gbps is not None or sm120)
        prof["samples"] = int(peak_gbps is not None) + int(bool(sm120))
        prof["detail"] = {
            "gpu_gfx1151_peak_gbps": peak_gbps,
            "gpu_gfx1151_warm_median_us": warm_median_us,
            "gpu_sm120_wrong_acc": _num(sm120.get("wrong_acc")),
        }
        return prof

    compute_ms = decode_ms * DECODE_GPU_COMPUTE_SHARE_PCT / 100.0
    io_wait_ms = max(0.0, decode_ms - compute_ms)

    prof["present"] = True
    prof["wall_ms"] = round(decode_ms, 3)
    prof["compute_ms"] = round(compute_ms, 3)
    prof["io_wait_ms"] = round(io_wait_ms, 3)
    prof["compute_share_pct"] = DECODE_GPU_COMPUTE_SHARE_PCT
    prof["samples"] = 1 + (1 if peak_gbps is not None else 0) + (1 if sm120 else 0)
    prof["detail"] = {
        "decode_ms_per_tok": round(decode_ms, 3),
        "tok_s": tok_s,
        "step_ms": step_ms,
        "wall_speedup": wall_speedup,
        "gpu_gfx1151_peak_gbps": peak_gbps,
        "gpu_gfx1151_warm_median_us": warm_median_us,
        "gpu_sm120_wrong_acc": _num(sm120.get("wrong_acc")),
        "saxpy_effective_bw_gb_s": saxpy_bw,
        "compute_share_basis": f"GPU compute ~= {DECODE_GPU_COMPUTE_SHARE_PCT:.0f}% of decode step",
    }
    return prof


# ---------------------------------------------------------------------------
# 2. Subsystem analyzer: axon_polyglot
# ---------------------------------------------------------------------------

def profile_axon_polyglot(
    telemetry_dir: Path,
    *,
    probe_live: bool = False,
    profile_script: Path | None = None,
) -> dict[str, Any]:
    """Meta-compiler build pipeline; queue telemetry + optional live probe."""
    prof = _blank_profile("axon_polyglot")
    prof["metal_target"] = "x86_64_avx512"
    prof["top_hotspot"] = "external clang/LTO link+codegen vs zero_llvm path"

    queue = _read_json(telemetry_dir / "POLYGLOT_HOTLOOP_QUEUE.json")
    if not isinstance(queue, dict):
        queue = {}
    by_lang = queue.get("by_language") if isinstance(queue.get("by_language"), dict) else {}
    axon_ms_values: list[float] = []
    for lang_blob in by_lang.values():
        if not isinstance(lang_blob, dict):
            continue
        for row in lang_blob.get("benchmarks", []) or []:
            if not isinstance(row, dict):
                continue
            a = _num(row.get("axon_ms"))
            if a is not None:
                axon_ms_values.append(a)
    queue_median_ms = _median(axon_ms_values)

    wall_ms = None
    phases_ms: dict[str, float] = {}
    external_share_pct = None
    probe_ok = False

    if probe_live:
        # Guard runs first, always: the live probe is GPU0/evo-local only.
        validate_gpu0_only_target("local-metal-probe")
        script = profile_script or PROFILE_METACOMPILER
        if script.is_file():
            try:
                result = subprocess.run(
                    [sys.executable, str(script), "--run", "--json"],
                    capture_output=True,
                    text=True,
                    timeout=LIVE_PROBE_TIMEOUT_S,
                )
                if result.returncode == 0 and result.stdout.strip():
                    payload = _parse_trailing_json(result.stdout)
                    if isinstance(payload, dict):
                        probe_ok = True
                        external_share_pct = _num(payload.get("external_clang_lto_share_pct"))
                        ph = payload.get("phases_ms")
                        if isinstance(ph, dict):
                            phases_ms = {
                                str(k): float(v)
                                for k, v in ph.items()
                                if _num(v) is not None
                            }
                        wall_ms = sum(phases_ms.values()) or None
            except Exception:
                probe_ok = False

    samples = len(axon_ms_values) + len(phases_ms)
    present = bool(queue_median_ms is not None) or probe_ok or bool(phases_ms)

    compute_ms = None
    io_wait_ms = None
    share_pct = None
    if wall_ms is not None and wall_ms > 0:
        if external_share_pct is not None:
            compute_ms = wall_ms * external_share_pct / 100.0
        else:
            # Fall back: split phases into external-tool (clang/LTO/link) vs
            # axon-side (zero_llvm codegen/elf). Anything matching a token is
            # compute; zero_llvm_* is explicitly NOT compute.
            def _phase_compute(k: str, v: float) -> bool:
                kl = k.lower()
                if "zero_llvm" in kl:
                    return False
                return any(tok in kl for tok in ("clang", "lto", "link", "external", "emit", "codegen"))

            compute_ms = sum(v for k, v in phases_ms.items() if _phase_compute(k, v))
            if not phases_ms:
                compute_ms = 0.0
        io_wait_ms = max(0.0, wall_ms - compute_ms)
        share_pct = round(100.0 * compute_ms / wall_ms, 2)
    elif queue_median_ms is not None:
        # No phase split available: treat queued build as predominantly
        # external-tool wall (conservatively 50% compute until probed).
        wall_ms = queue_median_ms
        compute_ms = wall_ms * 0.5
        io_wait_ms = max(0.0, wall_ms - compute_ms)
        share_pct = 50.0

    prof["present"] = present
    prof["wall_ms"] = round(wall_ms, 3) if wall_ms is not None else None
    prof["compute_ms"] = round(compute_ms, 3) if compute_ms is not None else None
    prof["io_wait_ms"] = round(io_wait_ms, 3) if io_wait_ms is not None else None
    prof["compute_share_pct"] = share_pct
    prof["samples"] = samples
    prof["detail"] = {
        "queue_present": bool(queue),
        "queue_benchmarks_scanned": queue.get("benchmarks_scanned"),
        "queue_median_axon_ms": queue_median_ms,
        "probe_live": probe_live,
        "probe_ok": probe_ok,
        "phases_ms": phases_ms,
        "external_clang_lto_share_pct": external_share_pct,
        "note": "clang/LTO vs zero_llvm phase breakdown; live probe requires --probe-live",
    }
    return prof


# ---------------------------------------------------------------------------
# 3. Subsystem analyzer: axon_smallmodel
# ---------------------------------------------------------------------------

def profile_axon_smallmodel(
    telemetry_dir: Path,
    smallmodel_runs_dir: Path | None = None,
) -> dict[str, Any]:
    """Local shadow-reviewer latency from dual-review history (+ promoted metrics)."""
    prof = _blank_profile("axon_smallmodel")
    prof["metal_target"] = "x86_64_avx512"
    prof["top_hotspot"] = (
        "axon-small-reviewer/router CPU matmul+layernorm & cold-load overhead"
    )

    rows = _read_jsonl_tail(telemetry_dir / "dual_review_history.jsonl", limit=100)
    latencies: list[float] = []
    for row in rows:
        shadow = row.get("smallmodel_shadow")
        if not isinstance(shadow, dict):
            continue
        lat = _num(shadow.get("latency_ms"))
        if lat is not None and lat > 0:
            latencies.append(lat)

    wall_ms = _median(latencies)

    promoted_warm_ms = None
    if smallmodel_runs_dir is not None:
        try:
            runs_root = Path(smallmodel_runs_dir)
            if runs_root.is_dir():
                candidates = sorted(
                    runs_root.glob("*/metrics.json"), key=lambda p: p.stat().st_mtime
                )
                if candidates:
                    metrics = _read_json(candidates[-1]) or {}
                    promoted_warm_ms = _num(metrics.get("warm_decision_ms"))
        except Exception:
            promoted_warm_ms = None

    # Small-model inference is 100% local CPU work (matmul/layernorm/tokenization).
    compute_ms = wall_ms
    io_wait_ms = 0.0 if wall_ms is not None else None
    share_pct = 100.0 if wall_ms is not None else None

    prof["present"] = wall_ms is not None
    prof["wall_ms"] = round(wall_ms, 3) if wall_ms is not None else None
    prof["compute_ms"] = round(compute_ms, 3) if compute_ms is not None else None
    prof["io_wait_ms"] = round(io_wait_ms, 3) if io_wait_ms is not None else None
    prof["compute_share_pct"] = share_pct
    prof["samples"] = len(latencies)
    prof["detail"] = {
        "shadow_rows_considered": len(rows),
        "shadow_rows_with_latency": len(latencies),
        "promoted_warm_decision_ms": promoted_warm_ms,
        "basis": "median smallmodel_shadow latency_ms; 100% local CPU compute",
    }
    return prof


# ---------------------------------------------------------------------------
# 4. Subsystem analyzer: fusen_router
# ---------------------------------------------------------------------------

def profile_fusen_router(telemetry_dir: Path) -> dict[str, Any]:
    """Local router CPU overhead vs upstream network/LLM wait."""
    prof = _blank_profile("fusen_router")
    prof["metal_target"] = "x86_64_avx512"
    prof["top_hotspot"] = "prefix canonicalization / JSON key-sort / SHA-256 hashing"

    routing_rows = _read_jsonl_tail(telemetry_dir / "fusen_routing.jsonl", limit=300)
    span_rows = _read_jsonl_tail(telemetry_dir / "pipeline_spans.jsonl", limit=300)
    router_spans = [r for r in span_rows if r.get("component") == "fusen_router"]

    durations: list[float] = []
    preprocess_vals: list[float] = []
    canonicalize_vals: list[float] = []
    for row in routing_rows:
        d = _num(row.get("duration_ms"))
        if d is not None:
            durations.append(d)
        p = _num(row.get("preprocess_ms"))
        if p is not None:
            preprocess_vals.append(p)
        c = _num(row.get("canonicalize_ms"))
        if c is not None:
            canonicalize_vals.append(c)
    for row in router_spans:
        d = _num(row.get("duration_ms"))
        if d is not None:
            durations.append(d)
        p = _num(row.get("preprocess_ms"))
        if p is not None:
            preprocess_vals.append(p)
        c = _num(row.get("canonicalize_ms"))
        if c is not None:
            canonicalize_vals.append(c)

    wall_ms = _median(durations)
    if wall_ms is None:
        return prof

    local_ms = _median(preprocess_vals) if preprocess_vals else (
        _median(canonicalize_vals) if canonicalize_vals else None
    )
    if local_ms is None:
        local_ms = min(wall_ms * 0.015, 4.0)
    compute_ms = min(local_ms, wall_ms)
    io_wait_ms = max(0.0, wall_ms - compute_ms)
    share_pct = round(100.0 * compute_ms / wall_ms, 2) if wall_ms > 0 else None

    prof["present"] = True
    prof["wall_ms"] = round(wall_ms, 3)
    prof["compute_ms"] = round(compute_ms, 3)
    prof["io_wait_ms"] = round(io_wait_ms, 3)
    prof["compute_share_pct"] = share_pct
    prof["samples"] = len(durations)
    prof["detail"] = {
        "routing_rows": len(routing_rows),
        "router_spans": len(router_spans),
        "local_compute_basis": (
            "logged preprocess_ms" if preprocess_vals
            else ("logged canonicalize_ms" if canonicalize_vals
                  else "fallback min(wall_ms*0.015, 4.0)ms")
        ),
        "upstream_wait_note": "wall_ms - compute_ms is upstream network/LLM wait, not local CPU",
    }
    return prof


# ---------------------------------------------------------------------------
# 5. Subsystem analyzer: micode
# ---------------------------------------------------------------------------

def profile_micode(harnessbench_runs_path: Path) -> dict[str, Any]:
    """micode harness rows: tool execution (compute) vs wall (mostly LLM wait)."""
    prof = _blank_profile("micode")
    prof["metal_target"] = "x86_64_avx512"
    prof["top_hotspot"] = "tool execution / local grep+diff"

    rows = _read_jsonl_tail(harnessbench_runs_path, limit=100000)
    micode_rows = [r for r in rows if r.get("harness") == "micode"][-100:]

    durations: list[float] = []
    tools: list[float] = []
    for row in micode_rows:
        d = _num(row.get("durationMs"))
        t = _num(row.get("toolMs"))
        if d is not None and d > 0:
            durations.append(d)
        if t is not None and t >= 0:
            tools.append(t)

    wall_ms = _median(durations)
    if wall_ms is None:
        return prof
    compute_ms = _median(tools) if tools else 0.0
    io_wait_ms = max(0.0, wall_ms - compute_ms)
    share_pct = round(100.0 * compute_ms / wall_ms, 2) if wall_ms > 0 else 0.0

    prof["present"] = True
    prof["wall_ms"] = round(wall_ms, 3)
    prof["compute_ms"] = round(compute_ms, 3)
    prof["io_wait_ms"] = round(io_wait_ms, 3)
    prof["compute_share_pct"] = share_pct
    prof["samples"] = len(micode_rows)
    prof["detail"] = {
        "micode_rows": len(micode_rows),
        "rows_with_toolMs": len(tools),
        "basis": "median durationMs = wall; median toolMs = compute",
    }
    return prof


# ---------------------------------------------------------------------------
# ROI gate & ticket emitter
# ---------------------------------------------------------------------------

def evaluate_metal_roi(
    profiles: list[dict[str, Any]],
    *,
    roi_gate_pct: float = 5.0,
    min_compute_ms: float = 1.0,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Apply the ROI gate; return (ranked_profiles, eligible_tickets).

    Both lists are sorted by ``roi_score`` descending. Absent profiles keep
    ``metal_eligible=False`` with ``gate_reason="skipped_missing_telemetry"``.
    """
    ranked: list[dict[str, Any]] = []
    tickets: list[dict[str, Any]] = []

    for prof in profiles:
        out = dict(prof)
        subsystem = prof.get("subsystem", "?")
        ticket_id = f"metal-roi-{subsystem}"
        eligible = False
        roi_score = None
        gate_reason = "skipped_missing_telemetry"

        if prof.get("present") is True:
            share = _num(prof.get("compute_share_pct"))
            compute = _num(prof.get("compute_ms"))
            target = prof.get("metal_target", "none")
            if share is None or compute is None:
                gate_reason = "skipped_missing_telemetry"
            elif (
                share >= roi_gate_pct
                and compute >= min_compute_ms
                and target != "none"
            ):
                eligible = True
                roi_score = round(compute * (share / 100.0), 3)
                gate_reason = "eligible_ge_5pct_compute"
            else:
                gate_reason = "skipped_below_5pct_or_io_bound"
        else:
            gate_reason = "skipped_missing_telemetry"

        out["metal_eligible"] = eligible
        out["roi_score"] = roi_score
        out["gate_reason"] = gate_reason
        ranked.append(out)

        if eligible:
            tickets.append({
                "schema": TICKET_SCHEMA,
                "ticket_id": ticket_id,
                "subsystem": subsystem,
                "metal_target": prof.get("metal_target"),
                "compute_share_pct": prof.get("compute_share_pct"),
                "compute_ms": prof.get("compute_ms"),
                "wall_ms": prof.get("wall_ms"),
                "roi_score": roi_score,
                "top_hotspot": prof.get("top_hotspot", ""),
                "verification_gate": VERIFICATION_GATE,
            })

    ranked.sort(key=lambda p: (p.get("roi_score") is None, -(p.get("roi_score") or 0.0)))
    tickets.sort(key=lambda t: -(t.get("roi_score") or 0.0))
    return ranked, tickets


def _read_ticket_ids(tickets_path: Path) -> set[str]:
    ids: set[str] = set()
    try:
        if not tickets_path.is_file():
            return ids
        for ln in tickets_path.read_text(encoding="utf-8", errors="replace").splitlines():
            ln = ln.strip()
            if not ln:
                continue
            try:
                obj = json.loads(ln)
            except Exception:
                continue
            if isinstance(obj, dict) and obj.get("ticket_id"):
                ids.add(str(obj["ticket_id"]))
    except Exception:
        pass
    return ids


def emit_dedup_tickets(tickets: list[dict[str, Any]], tickets_path: Path) -> dict[str, int]:
    """Append tickets whose ticket_id is not yet in ``tickets_path``.

    Returns ``{"emitted": n_new, "skipped_dup": n_seen, "total": n_candidates}``.
    """
    existing = _read_ticket_ids(tickets_path)
    emitted = 0
    lines: list[str] = []
    for ticket in tickets:
        tid = str(ticket.get("ticket_id", ""))
        if tid in existing:
            continue
        existing.add(tid)
        lines.append(json.dumps(ticket, sort_keys=True))
        emitted += 1
    if lines:
        tickets_path.parent.mkdir(parents=True, exist_ok=True)
        with tickets_path.open("a", encoding="utf-8") as fh:
            for line in lines:
                fh.write(line + "\n")
    return {"emitted": emitted, "skipped_dup": len(tickets) - emitted, "total": len(tickets)}


# ---------------------------------------------------------------------------
# Report rendering
# ---------------------------------------------------------------------------

def _render_markdown(report: dict[str, Any]) -> str:
    lines: list[str] = []
    lines.append("# Stack Profile Bench Report")
    lines.append("")
    lines.append(f"- Schema: `{report['schema']}`")
    lines.append(f"- Generated: {report['ts_et']}")
    lines.append(f"- ROI gate: compute share >= {report['roi_gate_pct']}%")
    lines.append(
        f"- Subsystems profiled: {report['subsystems_profiled']} "
        f"(eligible: {report['eligible_count']}, skipped: {report['skipped_count']})"
    )
    lines.append(f"- GPU-1 guard: {'OK' if report['gpu1_guard_ok'] else 'FAILED'}")
    lines.append(f"- Gate pass: {'yes' if report['gate_pass'] else 'NO'}")
    top = report.get("top_opportunity")
    lines.append("")
    if top:
        lines.append(
            f"**Top opportunity:** `{top['subsystem']}` "
            f"(roi_score={top['roi_score']}, compute share={top['compute_share_pct']}%, "
            f"target={top['metal_target']})"
        )
    else:
        lines.append("**Top opportunity:** none — no subsystem passed the ROI gate.")
    lines.append("")
    lines.append("| subsystem | present | wall_ms | compute_ms | compute% | target | ROI | eligible | reason |")
    lines.append("|---|---|---|---|---|---|---|---|---|")
    for p in report.get("profiles", []):
        lines.append(
            f"| {p['subsystem']} | {p['present']} | {p['wall_ms']} | {p['compute_ms']} "
            f"| {p['compute_share_pct']} | {p['metal_target']} | {p.get('roi_score')} "
            f"| {p.get('metal_eligible')} | {p.get('gate_reason')} |"
        )
    lines.append("")
    lines.append(f"Tickets emitted this run: {report.get('tickets_emitted')}")
    lines.append("")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------

def run_stack_profile_bench(
    *,
    forge_dir: Path = DEFAULT_FORGE_DIR,
    harnessbench_runs: Path = DEFAULT_HARNESSBENCH_RUNS,
    out_dir: Path | None = None,
    probe_live: bool = False,
    roi_gate_pct: float = 5.0,
    emit_tickets: bool = True,
) -> dict[str, Any]:
    """Run all 5 analyzers, apply the ROI gate, emit deduped tickets + report."""
    # Guard: the only probe surface this runner may touch is GPU0/evo-local.
    validate_gpu0_only_target("gpu0")  # must pass before any probe; tripwire

    telemetry_dir = Path(forge_dir) / "telemetry"
    # Frozen-baseline tripwire: record (never modify) their presence.
    frozen_seen = {
        name: (telemetry_dir / name).is_file() for name in FROZEN_BASELINES
    }

    profiles: list[dict[str, Any]] = [
        profile_cere_gpu0_evo(telemetry_dir),
        profile_axon_polyglot(telemetry_dir, probe_live=probe_live),
        profile_axon_smallmodel(
            telemetry_dir,
            smallmodel_runs_dir=Path(forge_dir) / "smallmodel_runs",
        ),
        profile_fusen_router(telemetry_dir),
        profile_micode(Path(harnessbench_runs)),
    ]

    gate_error: str | None = None
    try:
        ranked, tickets = evaluate_metal_roi(profiles, roi_gate_pct=roi_gate_pct)
    except Exception as exc:  # pragma: no cover - defensive
        ranked, tickets = [], []
        gate_error = str(exc)

    tickets_emitted: dict[str, int] | None = None
    if out_dir is not None and emit_tickets:
        tickets_path = Path(out_dir) / TICKETS_FILENAME
        tickets_emitted = emit_dedup_tickets(tickets, tickets_path)

    eligible = [p for p in ranked if p.get("metal_eligible")]
    skipped = [p for p in ranked if not p.get("metal_eligible")]
    top_opportunity = eligible[0] if eligible else None

    report: dict[str, Any] = {
        "schema": SCHEMA,
        "ts_et": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "roi_gate_pct": roi_gate_pct,
        "subsystems_profiled": sum(1 for p in ranked if p.get("present")),
        "eligible_count": len(eligible),
        "skipped_count": len(skipped),
        "top_opportunity": top_opportunity,
        "profiles": ranked,
        "tickets_emitted": tickets_emitted,
        "gpu1_guard_ok": True,
        "gate_pass": gate_error is None,
        "frozen_baselines_seen": frozen_seen,
    }
    if gate_error is not None:
        report["gate_error"] = gate_error

    if out_dir is not None:
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        (out / "STACK_PROFILE_BENCH_REPORT.json").write_text(
            json.dumps(report, indent=2, sort_keys=True, default=str), encoding="utf-8"
        )
        (out / "STACK_PROFILE_BENCH_REPORT.md").write_text(
            _render_markdown(report), encoding="utf-8"
        )

    return report


# ---------------------------------------------------------------------------
# Hermetic self-test
# ---------------------------------------------------------------------------

class _SelfTest(unittest.TestCase):
    """100% hermetic tests: every file lives in a TemporaryDirectory."""

    def _write_synthetic_telemetry(self, root: Path) -> None:
        tel = root / "telemetry"
        tel.mkdir(parents=True, exist_ok=True)

        # cere_gpu0_evo: tok/s ~ 800 => wall 1.25 ms/tok, compute 1.1 ms (>= 1.0)
        (tel / "metalbench_latest.json").write_text(json.dumps({
            "tracks": {
                "gpu_gfx1151_live": {
                    "sweep": [{"n": 262144, "warm_median_us": 25, "gbps": 912.4, "wrong_acc": 0}],
                    "gbps": 912.4,
                    "warm_median_us": 25,
                },
                "gpu_sm120": {"wrong_acc": 0, "kernels": ["fused_rmsnorm_qkv"]},
            }
        }))
        (tel / "spec_decode_bench_latest.json").write_text(json.dumps({
            "tokens_per_s": 800.0,
            "wall_speedup_x": 1.42,
        }))
        metal_rsi = root / "metal_rsi"
        metal_rsi.mkdir(parents=True, exist_ok=True)
        (metal_rsi / "latest_cycle.json").write_text(json.dumps({
            "smallmodel_gpu0_step": {"available": True, "step_ms": 1.25, "finite": True},
            "gpu0_evolve": {"saxpy_winner": {"effective_bw_gb_s": 890.2}},
        }))

        # axon_polyglot: queue telemetry, present but only used for wall estimate
        (tel / "POLYGLOT_HOTLOOP_QUEUE.json").write_text(json.dumps({
            "benchmarks_scanned": 4,
            "by_language": {
                "c": {"benchmarks": [{"axon_ms": 21.4, "ref_ms": 25.2}]},
            },
        }))

        # axon_smallmodel: shadow latencies well above 1 ms, 100% compute
        rows = []
        for i in range(12):
            rows.append({"smallmodel_shadow": {"available": True, "latency_ms": 40.0 + i}})
        rows.append({"smallmodel_shadow": {"available": False, "reason": "torch_unavailable"}})
        (tel / "dual_review_history.jsonl").write_text(
            "\n".join(json.dumps(r) for r in rows) + "\n"
        )

        # fusen_router: ~50 ms wall (upstream LLM), ~0.75 ms local compute => <2%
        routing = []
        for i in range(20):
            routing.append({"duration_ms": 48.0 + i, "cache_hit": False, "tier": "tier_2"})
        (tel / "fusen_routing.jsonl").write_text(
            "\n".join(json.dumps(r) for r in routing) + "\n"
        )
        spans = [{"component": "fusen_router", "duration_ms": 50.0, "stage": "tier_2_qwen_local"}]
        (tel / "pipeline_spans.jsonl").write_text(
            "\n".join(json.dumps(s) for s in spans) + "\n"
        )

        # micode: ~9000 ms wall (LLM wait), ~120 ms tools => ~1.3% compute
        hb = root / "harnessbench"
        hb.mkdir(parents=True, exist_ok=True)
        runs = []
        for i in range(8):
            runs.append({
                "harness": "micode", "durationMs": 8700.0 + i * 50, "toolMs": 110.0 + i * 4,
            })
            runs.append({"harness": "pi", "durationMs": 7000.0, "toolMs": 900.0})
        (hb / "runs.jsonl").write_text("\n".join(json.dumps(r) for r in runs) + "\n")

    def test_a_gpu0_guard(self) -> None:
        for bad in (":18307", ":18308", "cere-t4", "gpu1", "GPU_1"):
            with self.assertRaises(ValueError):
                validate_gpu0_only_target(f"http://10.0.0.5{bad}/v1")
        # Accepted GPU0-side targets.
        validate_gpu0_only_target("http://127.0.0.1:18309")
        validate_gpu0_only_target("http://127.0.0.1:18496")

    def test_b_end_to_end_synthetic(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            self._write_synthetic_telemetry(root)
            out = root / "out"

            report = run_stack_profile_bench(
                forge_dir=root,
                harnessbench_runs=root / "harnessbench" / "runs.jsonl",
                out_dir=out,
                probe_live=False,
            )

            self.assertTrue(report["gate_pass"])
            self.assertTrue(report["gpu1_guard_ok"])
            self.assertEqual(report["schema"], SCHEMA)
            self.assertEqual(report["subsystems_profiled"], 5)

            by_name = {p["subsystem"]: p for p in report["profiles"]}

            # cere_gpu0_evo: ~1.25 ms wall, 88% compute => eligible
            gpu = by_name["cere_gpu0_evo"]
            self.assertTrue(gpu["present"])
            self.assertTrue(gpu["metal_eligible"])
            self.assertEqual(gpu["gate_reason"], "eligible_ge_5pct_compute")
            self.assertAlmostEqual(gpu["wall_ms"], 1.25, places=2)
            self.assertGreaterEqual(gpu["compute_ms"], 1.0)
            self.assertEqual(gpu["metal_target"], "sm_120_gfx1151")

            # axon_smallmodel: 100% compute, ~45 ms => eligible
            sm = by_name["axon_smallmodel"]
            self.assertTrue(sm["present"])
            self.assertTrue(sm["metal_eligible"])
            self.assertAlmostEqual(sm["compute_share_pct"], 100.0)
            self.assertGreaterEqual(sm["compute_ms"], 1.0)

            # micode: tool compute ~1.3% of wall => NOT eligible
            mi = by_name["micode"]
            self.assertTrue(mi["present"])
            self.assertFalse(mi["metal_eligible"])
            self.assertLess(mi["compute_share_pct"], 2.0)
            self.assertEqual(mi["gate_reason"], "skipped_below_5pct_or_io_bound")

            # fusen_router: local compute <2% of wall => NOT eligible
            fr = by_name["fusen_router"]
            self.assertTrue(fr["present"])
            self.assertFalse(fr["metal_eligible"])
            self.assertLess(fr["compute_share_pct"], 2.0)
            self.assertEqual(fr["gate_reason"], "skipped_below_5pct_or_io_bound")

            # Tickets emitted: exactly the eligible subsystems. The synthetic
            # polyglot queue (21.4 ms wall, 50% conservative compute share)
            # also passes the gate => 3 tickets total.
            emitted = report["tickets_emitted"]
            self.assertIsNotNone(emitted)
            self.assertEqual(emitted["emitted"], 3)
            self.assertEqual(emitted["skipped_dup"], 0)

            ticket_path = out / TICKETS_FILENAME
            ticket_ids = set()
            for ln in ticket_path.read_text().splitlines():
                if ln.strip():
                    obj = json.loads(ln)
                    ticket_ids.add(obj["ticket_id"])
                    self.assertEqual(obj["schema"], TICKET_SCHEMA)
            self.assertEqual(ticket_ids, {
                "metal-roi-cere_gpu0_evo",
                "metal-roi-axon_smallmodel",
                "metal-roi-axon_polyglot",
            })

            # Report artifacts written.
            self.assertTrue((out / "STACK_PROFILE_BENCH_REPORT.json").is_file())
            self.assertTrue((out / "STACK_PROFILE_BENCH_REPORT.md").is_file())

            # top_opportunity is the highest-ROI eligible subsystem.
            self.assertEqual(report["top_opportunity"]["subsystem"], "axon_smallmodel")

            # (c) Re-run deduplicates: 0 emitted, all three skipped as dup.
            report2 = run_stack_profile_bench(
                forge_dir=root,
                harnessbench_runs=root / "harnessbench" / "runs.jsonl",
                out_dir=out,
                probe_live=False,
            )
            emitted2 = report2["tickets_emitted"]
            self.assertEqual(emitted2["emitted"], 0)
            self.assertEqual(emitted2["skipped_dup"], 3)
            self.assertEqual(report2["eligible_count"], 3)

    def test_d_empty_dir_runs_cleanly(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            report = run_stack_profile_bench(
                forge_dir=root / "nonexistent-forge",
                harnessbench_runs=root / "nonexistent-runs.jsonl",
                out_dir=root / "out",
                probe_live=False,
            )
            self.assertTrue(report["gate_pass"])
            self.assertTrue(report["gpu1_guard_ok"])
            self.assertEqual(report["subsystems_profiled"], 0)
            self.assertEqual(report["eligible_count"], 0)
            self.assertIsNone(report["top_opportunity"])
            # All five subsystems present=False with metal-eligible False.
            for p in report["profiles"]:
                self.assertFalse(p["present"])
                self.assertFalse(p["metal_eligible"])
                self.assertEqual(p["gate_reason"], "skipped_missing_telemetry")
            # No tickets emitted; report files still written.
            self.assertEqual(report["tickets_emitted"]["emitted"], 0)
            self.assertTrue((root / "out" / "STACK_PROFILE_BENCH_REPORT.json").is_file())

    def test_frozen_baselines_never_written(self) -> None:
        """Run against a dir containing frozen baselines; assert byte-identical."""
        import hashlib
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            tel = root / "telemetry"
            tel.mkdir(parents=True)
            digests_before = {}
            for name in FROZEN_BASELINES:
                p = tel / name
                p.write_text(json.dumps({"frozen": True, "marker": name}))
                digests_before[name] = hashlib.sha256(p.read_bytes()).hexdigest()
            run_stack_profile_bench(
                forge_dir=root,
                harnessbench_runs=root / "missing.jsonl",
                out_dir=root / "out",
                probe_live=False,
            )
            for name, digest in digests_before.items():
                after = hashlib.sha256((tel / name).read_bytes()).hexdigest()
                self.assertEqual(after, digest, f"frozen baseline {name} was modified")

    def test_roi_gate_math(self) -> None:
        profiles = [
            {"subsystem": "a", "present": True, "compute_share_pct": 88.0,
             "compute_ms": 10.0, "wall_ms": 11.36, "metal_target": "sm_120_gfx1151",
             "top_hotspot": "x"},
            {"subsystem": "b", "present": True, "compute_share_pct": 1.5,
             "compute_ms": 50.0, "wall_ms": 3333.0, "metal_target": "x86_64_avx512",
             "top_hotspot": "y"},
            {"subsystem": "c", "present": True, "compute_share_pct": 50.0,
             "compute_ms": 0.5, "wall_ms": 1.0, "metal_target": "x86_64_avx512",
             "top_hotspot": "z"},
            {"subsystem": "d", "present": False},
        ]
        ranked, tickets = evaluate_metal_roi(profiles)
        self.assertEqual(len(tickets), 1)
        self.assertEqual(tickets[0]["ticket_id"], "metal-roi-a")
        self.assertEqual(tickets[0]["roi_score"], 8.8)
        by_id = {p["subsystem"]: p for p in ranked}
        self.assertEqual(by_id["b"]["gate_reason"], "skipped_below_5pct_or_io_bound")
        self.assertEqual(by_id["c"]["gate_reason"], "skipped_below_5pct_or_io_bound")
        self.assertEqual(by_id["d"]["gate_reason"], "skipped_missing_telemetry")
        # Ranked descending by roi_score, ineligible last.
        self.assertEqual(ranked[0]["subsystem"], "a")
        self.assertTrue(ranked[-1]["roi_score"] is None or ranked[-1]["roi_score"] <= ranked[0]["roi_score"])


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Stack Profile Bench: cross-stack profiler + ROI-gated axon-metal RSI tickets"
    )
    ap.add_argument("--forge-dir", type=Path, default=DEFAULT_FORGE_DIR,
                    help="axon-forge root containing telemetry/ (read-only)")
    ap.add_argument("--harnessbench-runs", type=Path, default=DEFAULT_HARNESSBENCH_RUNS,
                    help="harnessbench runs.jsonl path")
    ap.add_argument("--out-dir", type=Path, default=None,
                    help="output directory for report + ticket ledger")
    ap.add_argument("--probe-live", action="store_true",
                    help="run profile_metacompiler.py --run --json (30s timeout, GPU0-local)")
    ap.add_argument("--roi-gate-pct", type=float, default=5.0,
                    help="minimum compute-share %% to be metal-eligible (default 5.0)")
    ap.add_argument("--no-emit-tickets", action="store_true",
                    help="compute ROI but do not append to the ticket ledger")
    ap.add_argument("--json", action="store_true", help="print the report as JSON")
    ap.add_argument("--self-test", action="store_true", help="run hermetic unit tests")
    args = ap.parse_args(argv)

    if args.self_test:
        suite = unittest.defaultTestLoader.loadTestsFromTestCase(_SelfTest)
        result = unittest.TextTestRunner(verbosity=2).run(suite)
        return 0 if result.wasSuccessful() else 1

    report = run_stack_profile_bench(
        forge_dir=args.forge_dir,
        harnessbench_runs=args.harnessbench_runs,
        out_dir=args.out_dir,
        probe_live=args.probe_live,
        roi_gate_pct=args.roi_gate_pct,
        emit_tickets=not args.no_emit_tickets,
    )

    if args.json:
        print(json.dumps(report, indent=2, sort_keys=True, default=str))
    else:
        print(_render_markdown(report))
        if report.get("tickets_emitted"):
            te = report["tickets_emitted"]
            print(f"tickets: emitted={te['emitted']} skipped_dup={te['skipped_dup']} total={te['total']}")
    return 0 if report.get("gate_pass") else 1


if __name__ == "__main__":
    sys.exit(main())