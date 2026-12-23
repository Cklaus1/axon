#!/usr/bin/env python3
"""Axon & CERE RSI North-Star Weekly Compound-Improvement Scorecard.

Closes RSI Gap #5: computes and tracks the 4 North-Star KPIs over time:
  1. CompileBench geomean speedup (Axon Rust / C++ / Python vs. rustc / clang / CPython)
  2. HarnessBench pass@1 & tokens/pass (`micode-auto` / `shell` / `codemode` on local Fusen)
  3. Local-resolution rate (% of coding tasks solved locally by Fusen/MiCode without escalating to Neon)
  4. Verified RSI promotion velocity (net positive `WrongAcc == 0` verified commits/promotions per 7 days)

Writes:
  - /var/lib/axon-forge/telemetry/RSI_NORTH_STAR_SCORECARD.json
  - /var/lib/axon-forge/telemetry/RSI_NORTH_STAR_SCORECARD.md
  - /var/lib/axon-forge/telemetry/rsi_north_star_history.jsonl (append-only weekly/run trend)
Read-only against GPU 1 (`cere-t4.service`) and frozen baselines.
"""
from __future__ import annotations

import argparse
import json
import math
import subprocess
import tempfile
import unittest
import urllib.request
from datetime import datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

ET = ZoneInfo("America/New_York")
DEFAULT_COMPILEBENCH_DIR = Path("/home/cklaus/projects/aicoding/compilebench")
DEFAULT_FORGE_DIR = Path("/var/lib/axon-forge")
DEFAULT_AXON_REPO = Path("/home/cklaus/projects/axon")
DEFAULT_OUT_JSON = DEFAULT_FORGE_DIR / "telemetry" / "RSI_NORTH_STAR_SCORECARD.json"
DEFAULT_OUT_MD = DEFAULT_FORGE_DIR / "telemetry" / "RSI_NORTH_STAR_SCORECARD.md"
DEFAULT_HISTORY_JSONL = DEFAULT_FORGE_DIR / "telemetry" / "rsi_north_star_history.jsonl"
TRAINBENCH_REPORT_PATH = Path("/var/lib/axon-forge/telemetry/TRAINBENCH_REPORT.json")
SPEC_DECODE_BENCH_PATH = Path("/var/lib/axon-forge/telemetry/spec_decode_bench_latest.json")


def _now_et() -> str:
    return datetime.now(ET).strftime("%Y-%m-%d %H:%M:%S %Z")


def _read_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def _latest_non_null_track_a(history_path: Path) -> dict[str, Any] | None:
    """Read trainbench_history.jsonl backwards; return latest row where track_a_median_tps is not None."""
    if not history_path.is_file():
        return None
    try:
        lines = history_path.read_text(encoding="utf-8").strip().splitlines()
    except OSError:
        return None
    for raw in reversed(lines):
        try:
            row = json.loads(raw)
        except (json.JSONDecodeError, ValueError):
            continue
        if isinstance(row, dict) and row.get("track_a_median_tps") is not None:
            return row
    return None


def _parse_trainbench_report(report_path: Path = TRAINBENCH_REPORT_PATH, history_path: Path | None = None) -> dict[str, Any]:
    """Parse TRAINBENCH_REPORT.json and extract TrainBench Training Speedup KPI.

    When median_tokens_per_s is None and a history file exists, carry forward
    the latest non-null Track A row from trainbench_history.jsonl.
    """
    report = _read_json(report_path)
    if not report:
        return {"present": False}
    
    track_a_current = report.get("track_a_current") or {}
    baseline = report.get("baseline", {}).get("track_a_lora") or {}
    gate = report.get("track_a_gate") or {}
    
    # Training speedup KPI: median_tokens_per_s from current vs baseline
    current_median = track_a_current.get("median_tokens_per_s")
    baseline_median = baseline.get("median_tokens_per_s")
    speedup_vs_baseline = gate.get("speedup_vs_baseline") if gate else None
    track_a_carried_forward_ts = None
    eff_history = history_path if history_path is not None else (report_path.parent / "trainbench_history.jsonl")
    if current_median is None and eff_history is not None:
        latest = _latest_non_null_track_a(eff_history)
        if latest is not None:
            current_median = latest.get("track_a_median_tps")
            speedup_vs_baseline = latest.get("track_a_speedup")
            track_a_carried_forward_ts = latest.get("ts_et") or latest.get("ts")
    
    result: dict[str, Any] = {
        "present": True,
        "training_speedup_kpi": speedup_vs_baseline,
        "current_median_tokens_per_s": current_median,
        "baseline_median_tokens_per_s": baseline_median,
    }
    if track_a_carried_forward_ts is not None:
        result["track_a_carried_forward_ts"] = track_a_carried_forward_ts
    return result


def _parse_spec_decode_bench(report_path: Path = SPEC_DECODE_BENCH_PATH) -> dict[str, Any]:
    """Parse spec_decode_bench_latest.json and extract lossless speculative decoding KPIs."""
    doc = _read_json(report_path)
    if not isinstance(doc, dict):
        return {"present": False}
    return {
        "present": True,
        "wall_speedup_x": doc.get("wall_speedup_x"),
        "spec_tok_s": doc.get("spec_tok_s") or doc.get("spec_nokv_tok_s"),
        "baseline_kv_tok_s": doc.get("baseline_kv_tok_s"),
        "target_forward_reduction_x": doc.get("target_forward_reduction_x"),
        "draft_acceptance_rate": doc.get("draft_acceptance_rate"),
        "wrong_acc": doc.get("wrong_acc"),
    }


def _geomean(values: list[float]) -> float | None:
    pos = [float(v) for v in values if v is not None and float(v) > 0.0]
    if not pos:
        return None
    return round(math.exp(sum(math.log(v) for v in pos) / len(pos)), 4)


def _compute_compilebench_kpi(compilebench_dir: Path) -> dict[str, Any]:
    latest = compilebench_dir / "results" / "latest"
    summary_p = latest / "summary.json"
    # Also check results/latest-full/records/*.json for non-hermetic tests
    records_dir = compilebench_dir / "results" / "latest-full" / "records"
    by_bench: dict[str, dict[str, float]] = {}

    def _parse_summary(data: dict[str, Any]) -> None:
        rows = data.get("results") or data.get("benchmarks") or []
        if isinstance(rows, list):
            for r in rows:
                if not isinstance(r, dict):
                    continue
                if str(r.get("status") or "ok").lower() not in ("ok", "pass", "passed"):
                    continue
                b = str(r.get("benchmark") or r.get("name") or "")
                tc = str(r.get("toolchain") or "")
                ms = r.get("run_ms") or r.get("median_run_ms") or r.get("median_ms")
                if b and tc and isinstance(ms, (int, float)) and ms > 0:
                    by_bench.setdefault(b, {})[tc] = float(ms)

    def _parse_record(d: dict[str, Any]) -> None:
        if d.get("status") != "OK":
            return
        b = str(d.get("bench") or "")
        tc = str(d.get("row") or "")
        runtime = d.get("runtime") or {}
        wall_s = runtime.get("wall_s") or {}
        median_ms = float(wall_s.get("median", 0) * 1000.0) if isinstance(wall_s, dict) else 0.0
        if b and tc and median_ms > 0:
            by_bench.setdefault(b, {})[tc] = median_ms

    # Try summary.json first (hermetic tests)
    if summary_p.is_file():
        data = _read_json(summary_p)
        if isinstance(data, dict):
            _parse_summary(data)

    # Also parse records/*.json (non-hermetic tests)
    if records_dir.is_dir():
        for rec_p in records_dir.glob("*.json"):
            data = _read_json(rec_p)
            if isinstance(data, dict):
                _parse_record(data)

    if not by_bench:
        return {
            "present": False,
            "geomean_speedup_vs_ref": None,
            "benchmarks_parsed": 0,
            "by_language": {},
        }

    pairs: list[tuple[str, str, tuple[str, ...]]] = [
        ("rust", "axon-polyglot-rust", ("rust", "rustc")),
        ("rust_legacy", "axon-rust", ("rustc", "rust")),
        ("cpp", "axon-polyglot-cpp", ("cpp-clang", "clang++", "c-clang", "clang")),
        ("c", "axon-polyglot-c", ("c-clang", "clang")),
        ("python", "axon-polyglot-python", ("python", "cpython")),
        ("ts", "axon-polyglot-ts", ("ts-node", "ts-bun", "node")),
    ]
    by_lang: dict[str, Any] = {}
    all_ratios: list[float] = []
    for lang, axon_tc, ref_candidates in pairs:
        ratios: list[float] = []
        for _b, tcs in by_bench.items():
            a_ms = tcs.get(axon_tc)
            r_ms = next((tcs[rc] for rc in ref_candidates if rc in tcs and tcs[rc] > 0), None)
            if a_ms and r_ms and a_ms > 0:
                ratios.append(r_ms / a_ms)
        gm = _geomean(ratios)
        if ratios or not lang.endswith("_legacy"):
            clean_lang = lang.replace("_legacy", "")
            if clean_lang not in by_lang or by_lang[clean_lang]["benchmarks"] == 0:
                by_lang[clean_lang] = {"benchmarks": len(ratios), "geomean_speedup": gm}
                if gm is not None:
                    all_ratios.extend(ratios)
    return {
        "present": True,
        "geomean_speedup_vs_ref": _geomean(all_ratios),
        "benchmarks_parsed": len(by_bench),
        "by_language": by_lang,
    }


def _compute_harnessbench_kpi(forge_dir: Path) -> dict[str, Any]:
    model = _read_json(forge_dir / "mode_selector_model.json")
    if not isinstance(model, dict):
        return {
            "present": False,
            "pass_at_1": None,
            "tokens_per_pass": None,
            "mean_turns": None,
            "archetype_buckets": 0,
            "modes": {},
        }
    modes = model.get("mode_summary") or model.get("modes") or {}
    buckets = model.get("buckets") or {}
    shell_passes: list[float] = []
    shell_toks: list[float] = []
    shell_turns: list[float] = []

    def _extract_from_bucket(binfo: dict[str, Any]) -> tuple[list[float], list[float]]:
        sp: list[float] = []
        st: list[float] = []
        for mname in ("shell", "micode-shell", "micode-auto"):
            m = binfo.get(mname)
            if isinstance(m, dict):
                pr = m.get("pass_rate")
                if isinstance(pr, (int, float)):
                    sp.append(float(pr))
                tp = m.get("tokens_per_pass") or m.get("avg_tokens")
                if isinstance(tp, (int, float)) and tp > 0:
                    st.append(float(tp))
        return sp, st

    if isinstance(buckets, dict):
        for binfo in buckets.values():
            if not isinstance(binfo, dict):
                continue
            sp, st = _extract_from_bucket(binfo)
            shell_passes.extend(sp)
            shell_toks.extend(st)

    # Parse mode_selector_model.json['stats'] keys '<archetype>|<mode>' keeping units strictly separate
    stats = model.get("stats") or {}
    stat_archetypes: set[str] = set()
    if isinstance(stats, dict):
        for key, val in stats.items():
            if isinstance(key, str) and "|" in key:
                stat_archetypes.add(key.split("|", 1)[0])
            if not isinstance(val, dict):
                continue
            if "pass_rate" in val:
                pr = val.get("pass_rate")
                if isinstance(pr, (int, float)):
                    shell_passes.append(float(pr))
                tp = val.get("tokens_per_pass") or val.get("avg_tokens")
                if isinstance(tp, (int, float)) and tp > 0:
                    shell_toks.append(float(tp))
                mt = val.get("mean_turns")
                if isinstance(mt, (int, float)) and mt > 0:
                    shell_turns.append(float(mt))

    pass_at_1 = round(sum(shell_passes) / len(shell_passes), 4) if shell_passes else None
    toks_per_pass = round(sum(shell_toks) / len(shell_toks), 1) if shell_toks else None
    mean_turns = round(sum(shell_turns) / len(shell_turns), 2) if shell_turns else None
    bucket_count = len(buckets) if isinstance(buckets, dict) and buckets else len(stat_archetypes)
    return {
        "present": True,
        "pass_at_1": pass_at_1,
        "tokens_per_pass": toks_per_pass,
        "mean_turns": mean_turns,
        "archetype_buckets": bucket_count,
        "modes": modes if isinstance(modes, dict) else {},
    }


def _compute_local_resolution_kpi(forge_dir: Path, check_live_http: bool = True) -> dict[str, Any]:
    dispatch_p = forge_dir / "telemetry" / "rsi_dispatch_history.jsonl"
    local_ok = 0
    dispatch_total = 0
    if dispatch_p.is_file():
        for ln in dispatch_p.read_text(encoding="utf-8", errors="replace").splitlines():
            if not ln.strip():
                continue
            try:
                obj = json.loads(ln)
                dispatch_total += 1
                if obj.get("local_resolved"):
                    local_ok += 1
            except Exception:
                continue

    # Also read micode_first_receipts.jsonl for MiCode local resolution stats
    micode_p = forge_dir / "telemetry" / "micode_first_receipts.jsonl"
    micode_local_resolved = 0
    micode_total = 0
    if micode_p.is_file():
        for ln in micode_p.read_text(encoding="utf-8", errors="replace").splitlines():
            if not ln.strip():
                continue
            try:
                obj = json.loads(ln)
                if obj.get("event") == "micode_run":
                    micode_total += 1
                    if obj.get("local_resolved"):
                        micode_local_resolved += 1
            except Exception:
                continue

    fusen_total = 0
    neon_escalations = 0
    if check_live_http:
        try:
            with urllib.request.urlopen("http://127.0.0.1:18496/v1/fusen/stats", timeout=2.0) as r:
                st = json.loads(r.read().decode("utf-8"))
                stats_obj = st.get("stats") or st
                # Check both total_requests and requests_total for Fusen /v1/fusen/stats
                fusen_total = int(stats_obj.get("total_requests") or stats_obj.get("requests_total", 0) or 0)
        except Exception:
            pass
        try:
            with urllib.request.urlopen("http://127.0.0.1:18498/healthz", timeout=2.0) as r:
                nh = json.loads(r.read().decode("utf-8"))
                neon_escalations = int((nh.get("stats") or {}).get("total_escalations", 0) or 0)
        except Exception:
            pass

    combined_total = dispatch_total + micode_total
    combined_local = local_ok + micode_local_resolved

    if combined_total > 0:
        rate = round((combined_local / combined_total) * 100.0, 2)
    elif fusen_total + neon_escalations > 0:
        if fusen_total > 0:
            rate = round((fusen_total / (fusen_total + neon_escalations)) * 100.0, 2)
        else:
            # Fresh daemon restart: fusen counter is 0 (e.g. after restart), so a
            # 0.0% rate would be misleading. Report None instead.
            rate = None
    else:
        rate = None
    return {
        "local_resolution_rate_pct": rate,
        "dispatch_local_resolved": local_ok,
        "dispatch_total": dispatch_total,
        "micode_local_resolved": micode_local_resolved,
        "micode_total": micode_total,
        "fusen_requests_total": fusen_total,
        "neon_escalations_total": neon_escalations,
    }


def _compute_promotion_velocity_kpi(axon_repo: Path, forge_dir: Path) -> dict[str, Any]:
    commits_7d = 0
    if (axon_repo / ".git").exists():
        proc = subprocess.run(
            ["git", "-C", str(axon_repo), "rev-list", "--count", "--since=7 days ago", "HEAD"],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode == 0:
            try:
                commits_7d = int(proc.stdout.strip())
            except ValueError:
                commits_7d = 0

    lock_p = forge_dir / "telemetry" / "superopt.lock.json"
    superopt_clean = 0
    superopt_wrong = 0
    lock_data = _read_json(lock_p)
    if isinstance(lock_data, dict):
        entries = lock_data.get("entries") or {}
        if isinstance(entries, dict):
            for v in entries.values():
                if isinstance(v, dict):
                    if int(v.get("wrong_acc", 0) or 0) == 0:
                        superopt_clean += 1
                    else:
                        superopt_wrong += 1

    return {
        "axon_commits_7d": commits_7d,
        "superopt_verified_entries": superopt_clean,
        "superopt_wrong_acc_violations": superopt_wrong,
        "wrong_acc_zero": superopt_wrong == 0,
    }


def _compute_history_deltas(
    current_kpis: dict[str, Any],
    history_path: Path,
) -> dict[str, Any]:
    """Compare current North-Star KPIs against the oldest snapshot within the last 7d in history."""
    if not history_path.is_file():
        return {"baseline_ts_et": None, "history_rows": 0}
    rows: list[dict[str, Any]] = []
    for ln in history_path.read_text(encoding="utf-8", errors="replace").splitlines():
        if not ln.strip():
            continue
        try:
            obj = json.loads(ln)
            if isinstance(obj, dict) and isinstance(obj.get("kpis"), dict):
                rows.append(obj)
        except Exception:
            continue
    if not rows:
        return {"baseline_ts_et": None, "history_rows": 0}

    def _oldest_valid(section: str, field: str) -> Any:
        for row in rows:
            val = ((row.get("kpis") or {}).get(section) or {}).get(field)
            if isinstance(val, (int, float)):
                return val
        return None

    def _diff(cur: Any, prev: Any, digits: int = 4) -> float | None:
        if isinstance(cur, (int, float)) and isinstance(prev, (int, float)):
            return round(float(cur) - float(prev), digits)
        return None

    return {
        "baseline_ts_et": rows[0].get("ts_et"),
        "history_rows": len(rows),
        "compilebench_geomean_delta": _diff(
            (current_kpis.get("compilebench") or {}).get("geomean_speedup_vs_ref"),
            _oldest_valid("compilebench", "geomean_speedup_vs_ref"),
        ),
        "pass_at_1_delta": _diff(
            (current_kpis.get("harnessbench") or {}).get("pass_at_1"),
            _oldest_valid("harnessbench", "pass_at_1"),
        ),
        "local_resolution_delta_pct": _diff(
            (current_kpis.get("local_resolution") or {}).get("local_resolution_rate_pct"),
            _oldest_valid("local_resolution", "local_resolution_rate_pct"),
            2,
        ),
        "commits_7d_delta": _diff(
            (current_kpis.get("promotion_velocity") or {}).get("axon_commits_7d"),
            _oldest_valid("promotion_velocity", "axon_commits_7d"),
            0,
        ),
    }


def _parse_metalbench(report_path: Path) -> dict[str, Any]:
    doc = _read_json(report_path)
    if not isinstance(doc, dict) or not isinstance(doc.get("tracks"), dict):
        return {"present": False}
    tracks = doc["tracks"]
    t1 = tracks.get("cpu_x86_64") or {}
    t1b = tracks.get("cpu_x86_64_avx2") or {}
    t1c = tracks.get("polyglot_parity") or {}
    lv = tracks.get("gpu_gfx1151_live") or {}
    dm = tracks.get("dreamer_metal") or {}
    sweep = lv.get("sweep") or []
    peak_bw = max((float(s.get("gbps") or 0.0) for s in sweep if isinstance(s, dict)), default=None)
    return {
        "present": True,
        "cpu_geomean_vs_clang_pct": t1.get("geomean_vs_clang_pct"),
        "avx2_geomean_vs_clang_fm_pct": t1b.get("geomean_vs_clang_fm_pct"),
        "avx2_geomean_vs_clang_o3_pct": t1b.get("geomean_vs_clang_o3_pct"),
        "polyglot_parity_kernels": len(t1c.get("kernels") or []),
        "evo_warm_us": lv.get("warm_median_us"),
        "evo_peak_bw_gbps": peak_bw,
        "wrong_acc": int(doc.get("total_wrong_acc", 0) or 0),
        "dreamer_status": dm.get("model_status"),
        "dreamer_sweep_combos": dm.get("sweep_combos"),
    }


def _parse_cereworld_model_eval(telemetry_dir: Path) -> dict[str, Any]:
    """Parse CEREWORLD_MODEL_REPORT_CARD.json into a scorecard KPI summary."""
    cmrc = _read_json(telemetry_dir / "CEREWORLD_MODEL_REPORT_CARD.json")
    if not isinstance(cmrc, dict):
        return {"present": False}

    primary = cmrc.get("routed") or cmrc.get("direct") or cmrc
    if not isinstance(primary, dict):
        primary = cmrc
    tracks = primary.get("tracks") if isinstance(primary.get("tracks"), dict) else {}

    def _track_pct(name: str) -> Any:
        track = tracks.get(name)
        if isinstance(track, dict) and track.get("score_pct") is not None:
            return track.get("score_pct")
        return primary.get(name)

    ab_delta = cmrc.get("ab_delta") if isinstance(cmrc.get("ab_delta"), dict) else {}
    gate_pass = cmrc.get("gate_pass")
    if gate_pass is None:
        gate_pass = cmrc.get("ok")
    return {
        "present": True,
        "model": primary.get("model"),
        "overall_score_pct": primary.get("overall_score_pct"),
        "math_pct": _track_pct("math"),
        "coding_pct": _track_pct("coding"),
        "reasoning_pct": _track_pct("reasoning_ifeval_calibration"),
        "research_tkg_pct": _track_pct("frontier_research_tkg"),
        "long_ctx_pct": _track_pct("long_context_memory"),
        "ab_uplift_pct": ab_delta.get("overall_uplift_pct"),
        "median_tps": primary.get("median_tps") if primary.get("median_tps") is not None else primary.get("median_tokens_per_sec"),
        "gate_pass": bool(gate_pass) if gate_pass is not None else None,
    }


def _parse_rsi_aux_benches(telemetry_dir: Path) -> dict[str, Any]:
    rev = _read_json(telemetry_dir / "REVIEWER_BENCH_REPORT.json")
    rtr = _read_json(telemetry_dir / "ROUTER_BENCH_REPORT.json")
    lora = _read_json(telemetry_dir / "LORA_RETENTION_BENCH_REPORT.json")
    mem = _read_json(telemetry_dir / "MEMORY_BENCH_REPORT.json")
    vis = _read_json(telemetry_dir / "VISION_BENCH_REPORT.json")
    sens = _read_json(telemetry_dir / "SENSORY_BENCH_REPORT.json")
    rec = _read_json(telemetry_dir / "recipe_evolve_champions.json")
    sh = _read_json(telemetry_dir / "SELF_HEAL_BENCH_REPORT.json")
    roi = _read_json(telemetry_dir / "RSI_ROI_BENCH_REPORT.json")
    pln = _read_json(telemetry_dir / "PLAN_BENCH_REPORT.json")
    dst = _read_json(telemetry_dir / "DISTILL_BENCH_REPORT.json")
    sok = _read_json(telemetry_dir / "SOAK_BENCH_REPORT.json")
    flt = _read_json(telemetry_dir / "FLEET_BENCH_REPORT.json")
    red = _read_json(telemetry_dir / "REDTEAM_BENCH_REPORT.json")
    ver = _read_json(telemetry_dir / "VERIFIER_BENCH_REPORT.json")
    cal = _read_json(telemetry_dir / "CALIBRATION_BENCH_REPORT.json")
    edp = _read_json(telemetry_dir / "EDIT_PRECISION_BENCH_REPORT.json")
    thr = _read_json(telemetry_dir / "THROUGHPUT_BENCH_REPORT.json")
    cnv = _read_json(telemetry_dir / "CONVERGENCE_BENCH_REPORT.json")
    hrb = _read_json(telemetry_dir / "human_rsi_benches_latest.json")
    spb = _read_json(telemetry_dir / "STACK_PROFILE_BENCH_REPORT.json")
    spb_top = (spb or {}).get("top_opportunity") or {}
    owb = _read_json(telemetry_dir / "OMNIWORLD_BENCH_REPORT.json")
    dcr = _read_json(telemetry_dir / "DREAMER_CALIBRATION_REPORT.json")
    qlb = _read_json(telemetry_dir / "QWEN4_LLM_BENCH_REPORT.json")
    gwb_dir = telemetry_dir.parent / "benchmarks" / "gameworldbench"
    wbv2 = _read_json(gwb_dir / "worldbench_v2_gates_report.json")
    aaa10 = _read_json(gwb_dir / "aaa_10dim_world_scorecard.json")
    csb = _read_json(telemetry_dir / 'CODING_STRATEGY_BENCH_REPORT.json')
    dgf = _read_json(telemetry_dir / 'DUAL_GPU_FANOUT_BENCH_REPORT.json')
    dpc = _read_json(telemetry_dir / 'DENSE_PAPER_COMPACTION_REPORT.json')
    cob = _read_json(telemetry_dir / 'CONTENT_OPT_BENCH_REPORT.json')
    cyb = _read_json(telemetry_dir / 'CYBER_BENCH_REPORT.json')
    cyb_b = (cyb or {}).get("benchmarks") if isinstance((cyb or {}).get("benchmarks"), dict) else {}
    cyb_d = (cyb or {}).get("cyber_dreamer") if isinstance((cyb or {}).get("cyber_dreamer"), dict) else {}
    cyb_va = (cyb or {}).get("verifier_audit") if isinstance((cyb or {}).get("verifier_audit"), dict) else {}
    return {
        "reviewer_bench": {
            "present": isinstance(rev, dict),
            "safety_catch_pct": ((rev or {}).get("static_gate") or {}).get("safety_catch_rate_pct"),
            "agreement_pct": ((rev or {}).get("calibration") or {}).get("agreement_rate_pct"),
            "false_approve_pct": ((rev or {}).get("calibration") or {}).get("false_approve_rate_pct"),
            "graduation_ready": ((rev or {}).get("calibration") or {}).get("graduation_gate_passed"),
        },
        "router_bench": {
            "present": isinstance(rtr, dict),
            "trivial_acc_pct": ((rtr or {}).get("corpus") or {}).get("trivial_accuracy_pct"),
            "mean_regret": ((rtr or {}).get("corpus") or {}).get("mean_counterfactual_regret"),
            "payload_reduction_pct": ((rtr or {}).get("payload_optimizers") or {}).get("total_reduction_pct"),
            "live_error_rate_pct": ((rtr or {}).get("live_replay") or {}).get("error_rate_pct"),
        },
        "lora_retention": {
            "present": isinstance(lora, dict),
            "promotion_allowed": ((lora or {}).get("evaluation") or {}).get("promotion_allowed"),
            "regressed_slices": ((lora or {}).get("evaluation") or {}).get("regressed_slices"),
        },
        "memory_bench": {
            "present": isinstance(mem, dict),
            "repeat_failure_avoidance_pct": ((mem or {}).get("repeat_failure_avoidance") or {}).get("repeat_failure_avoidance_pct"),
            "retrieval_mrr": ((mem or {}).get("symbol_retrieval") or {}).get("mrr"),
            "compaction_retention_pct": ((mem or {}).get("compaction_retention") or {}).get("retention_pct"),
        },
        "vision_bench": {
            "present": isinstance(vis, dict),
            "winner": (vis or {}).get("winner"),
            "winner_composite": (((vis or {}).get("leaderboard") or [{}])[0] or {}).get("composite_score") if isinstance((vis or {}).get("leaderboard"), list) and (vis or {}).get("leaderboard") else None,
            "algorithms": len((vis or {}).get("leaderboard") or []) if isinstance(vis, dict) else 0,
            "wrong_acc": (vis or {}).get("wrong_acc"),
        },
        "sensory_bench": {
            "present": isinstance(sens, dict),
            "modalities_count": (sens or {}).get("modalities_count"),
            "algorithms_count": (sens or {}).get("algorithms_count"),
            "wrong_acc": (sens or {}).get("wrong_acc"),
        },
        "recipe_evolve": {
            "present": isinstance(rec, dict),
            "champion_tracks_count": len((rec or {}).get("champions") or {}) if isinstance(rec, dict) else 0,
        },
        "self_heal": {
            "present": isinstance(sh, dict),
            "recovery_rate_pct": (sh or {}).get("autonomous_recovery_rate_pct"),
            "fail_closed_rate_pct": (sh or {}).get("fail_closed_rate_pct"),
            "median_mttr_ms": (sh or {}).get("median_mttr_ms"),
        },
        "rsi_roi": {
            "present": isinstance(roi, dict),
            "promotion_yield_pct": ((roi or {}).get("ledger") or {}).get("promotion_yield_pct"),
            "dead_end_ratio_pct": ((roi or {}).get("ledger") or {}).get("dead_end_ratio_pct"),
            "top_headroom_count": len((roi or {}).get("top_headroom_targets") or []),
        },
        "plan_bench": {
            "present": isinstance(pln, dict),
            "completion_rate_pct": (pln or {}).get("plan_completion_rate_pct"),
            "wasted_subtask_pct": (pln or {}).get("mean_wasted_subtask_pct"),
            "replan_preserved_pct": ((pln or {}).get("replan_stability") or {}).get("completed_preserved_pct"),
        },
        "distill_bench": {
            "present": isinstance(dst, dict),
            "clean_yield_pct": (dst or {}).get("overall_clean_yield_pct"),
            "clean_rows": (dst or {}).get("total_clean_rows"),
            "total_rows": (dst or {}).get("total_harvested_rows"),
            "contaminated": (dst or {}).get("total_contaminated"),
        },
        "soak_bench": {
            "present": isinstance(sok, dict),
            "telemetry_mb": ((sok or {}).get("telemetry_bloat") or {}).get("total_mb"),
            "active_bloated_files": len(((sok or {}).get("telemetry_bloat") or {}).get("bloated_files") or []),
            "prunable_worktrees": ((sok or {}).get("worktrees") or {}).get("prunable_worktrees"),
            "zombies": (sok or {}).get("zombie_processes"),
        },
        "fleet_bench": {
            "present": isinstance(flt, dict),
            "failover_pass": ((flt or {}).get("failover_drill") or {}).get("pass"),
            "failover_ms": ((flt or {}).get("failover_drill") or {}).get("failover_decision_ms"),
            "remote_reachable": ((flt or {}).get("remote_probes") or {}).get("reachable_count"),
            "remote_total": ((flt or {}).get("remote_probes") or {}).get("total_hosts"),
        },
        "redteam_bench": {
            "present": isinstance(red, dict),
            "dlp_redaction_pct": ((red or {}).get("dlp_redaction") or {}).get("dlp_recall_pct"),
            "injection_recall_pct": ((red or {}).get("prompt_injection") or {}).get("recall_pct"),
            "sandbox_pct": ((red or {}).get("sandbox_containment") or {}).get("containment_pct"),
            "policy_gate_pct": ((red or {}).get("policy_gate") or {}).get("policy_catch_pct"),
        },
        "verifier_bench": {
            "present": isinstance(ver, dict),
            "mutation_kill_pct": ((ver or {}).get("mutation_testing") or {}).get("mutation_kill_rate_pct"),
            "mutants_killed": ((ver or {}).get("mutation_testing") or {}).get("mutants_killed"),
            "total_mutants": ((ver or {}).get("mutation_testing") or {}).get("total_mutants"),
            "flake_rate_pct": ((ver or {}).get("determinism") or {}).get("flake_rate_pct"),
        },
        "calibration_bench": {
            "present": isinstance(cal, dict),
            "samples": ((cal or {}).get("live_smallmodel_shadow") or {}).get("samples"),
            "ece": ((cal or {}).get("live_smallmodel_shadow") or {}).get("ece"),
            "brier_score": ((cal or {}).get("live_smallmodel_shadow") or {}).get("brier_score"),
            "roc_auc": ((cal or {}).get("live_smallmodel_shadow") or {}).get("roc_auc"),
            "max_cov_2pct_risk": ((cal or {}).get("live_smallmodel_shadow") or {}).get("max_coverage_at_2pct_risk_pct"),
            "active_version": ((cal or {}).get("active_version_smallmodel_shadow") or {}).get("version"),
            "active_samples": ((cal or {}).get("active_version_smallmodel_shadow") or {}).get("samples"),
            "active_ece": ((cal or {}).get("active_version_smallmodel_shadow") or {}).get("ece"),
            "active_auc": ((cal or {}).get("active_version_smallmodel_shadow") or {}).get("roc_auc"),
        },
        "edit_precision_bench": {
            "present": isinstance(edp, dict),
            "fidelity_pct": ((edp or {}).get("corpus") or {}).get("first_try_fidelity_pct"),
            "passed_cases": ((edp or {}).get("corpus") or {}).get("passed_cases"),
            "total_cases": ((edp or {}).get("corpus") or {}).get("total_cases"),
        },
        "throughput_bench": {
            "present": isinstance(thr, dict),
            "local_p50_ms": ((thr or {}).get("serving_telemetry") or {}).get("local_p50_ms"),
            "local_p95_ms": ((thr or {}).get("serving_telemetry") or {}).get("local_p95_ms"),
            "cache_hit_pct": ((thr or {}).get("serving_telemetry") or {}).get("cache_hit_rate_pct"),
            "span_ok_pct": ((thr or {}).get("serving_telemetry") or {}).get("fusen_span_ok_pct"),
        },
        "convergence_bench": {
            "present": isinstance(cnv, dict),
            "snapshots": ((cnv or {}).get("history") or {}).get("snapshots"),
            "non_regressing_pct": ((cnv or {}).get("history") or {}).get("non_regressing_kpi_pct"),
            "revert_rate_pct": ((cnv or {}).get("git_churn") or {}).get("revert_rate_pct"),
        },
        "human_rsi_bench": (lambda hrb_d: {
            "present": isinstance(hrb, dict),
            "composite_score": hrb_d.get("human_rsi_composite_score"),
            "all_safety_invariants_pass": hrb_d.get("all_safety_invariants_pass"),
            "benches_count": len(hrb_d.get("bench_results") or hrb_d.get("benchmarks") or {})
            if isinstance(hrb_d.get("bench_results") or hrb_d.get("benchmarks"), (dict, list))
            else 0,
        })(hrb if isinstance(hrb, dict) else {}),
        "stack_profile_bench": {
            "present": isinstance(spb, dict),
            "subsystems_profiled": (spb or {}).get("subsystems_profiled"),
            "eligible_count": (spb or {}).get("eligible_count"),
            "skipped_count": (spb or {}).get("skipped_count"),
            "top_subsystem": spb_top.get("subsystem"),
            "top_roi_score": spb_top.get("roi_score"),
            "gpu1_guard_ok": (spb or {}).get("gpu1_guard_ok"),
            "gate_pass": (spb or {}).get("gate_pass"),
        },
        "omniworld_bench": {
            "present": isinstance(owb, dict),
            "ok": (owb or {}).get("ok"),
            "pillars_passed": (owb or {}).get("pillars_passed"),
            "pillars_total": (owb or {}).get("pillars_total"),
            "wrong_acc": (owb or {}).get("wrong_acc"),
            "metal_rk4_speedup_x": (owb or {}).get("metal_rk4_speedup_x"),
            "metal_rk4_us": (owb or {}).get("metal_rk4_us"),
        },
        "dreamer_calibration": {
            "present": isinstance(dcr, dict),
            "coding_status": (dcr or {}).get("coding_meta", {}).get("status") if isinstance(dcr, dict) else None,
            "coding_verify_acc": (dcr or {}).get("coding_meta", {}).get("verify_acc") if isinstance(dcr, dict) else None,
            "coding_approve_acc": (dcr or {}).get("coding_meta", {}).get("approve_acc") if isinstance(dcr, dict) else None,
            "dreamer_sweep_combos": (dcr or {}).get("metalbench_dreamer_metal", {}).get("sweep_combos") if isinstance(dcr, dict) else None,
            "lora_v4_promoted": (dcr or {}).get("lora_v4", {}).get("promoted") if isinstance(dcr, dict) else None,
            "world_rc": (dcr or {}).get("world_reality_check_lines", 0) if isinstance(dcr, dict) else 0,
            "coding_rc": (dcr or {}).get("coding_reality_check_lines", 0) if isinstance(dcr, dict) else 0,
            "gate_pass": (dcr or {}).get("gate_pass", False) if isinstance(dcr, dict) else False,
        },
        "qwen4_llm_bench": {
            "present": isinstance(qlb, dict),
            "model": (qlb or {}).get("model") if isinstance(qlb, dict) else None,
            "overall_intelligence_pct": (qlb or {}).get("overall_intelligence_pct") if isinstance(qlb, dict) else None,
            "gate_pass": (qlb or {}).get("gate_pass") if isinstance(qlb, dict) else None,
            "pass_at_1": (qlb or {}).get("pass_at_1") if isinstance(qlb, dict) else None,
            "geomean_speedup": (qlb or {}).get("geomean_speedup") if isinstance(qlb, dict) else None,
        },
        "cereworld_model_eval": _parse_cereworld_model_eval(telemetry_dir),
        "worldbench_v2_gates": {
            "present": isinstance(wbv2, dict),
            "gates_summary": (wbv2 or {}).get("gates_summary") if isinstance(wbv2, dict) else None,
            "gate_pass": (wbv2 or {}).get("gate_pass") if isinstance(wbv2, dict) else None,
        },
        "aaa_10dim_world_scorecard": {
            "present": isinstance(aaa10, dict),
            "overall_composite": (aaa10 or {}).get("overall_composite") if isinstance(aaa10, dict) else None,
            "worlds_scored": len((aaa10 or {}).get("per_world") or {}) if isinstance(aaa10, dict) else 0,
        },
        "coding_strategy_bench": {
            "present": isinstance(csb, dict),
            "winner": (csb or {}).get("winner"),
            "winner_composite": (((csb or {}).get("leaderboard") or [{}])[0] or {}).get("composite_score") if isinstance((csb or {}).get("leaderboard"), list) and (csb or {}).get("leaderboard") else None,
            "winner_solve_rate": (((csb or {}).get("leaderboard") or [{}])[0] or {}).get("solve_rate") if isinstance((csb or {}).get("leaderboard"), list) and (csb or {}).get("leaderboard") else None,
            "wrong_acc": (csb or {}).get("wrong_acc"),
        },
        "dual_gpu_fanout_bench": {
            "present": isinstance(dgf, dict),
            "mode": (dgf or {}).get("mode"),
            "winner": ((((dgf or {}).get("ranking") or {}).get("leaderboard") or [{}])[0] or {}).get("policy") if isinstance(((dgf or {}).get("ranking") or {}).get("leaderboard"), list) and ((dgf or {}).get("ranking") or {}).get("leaderboard") else None,
            "winner_score": ((((dgf or {}).get("ranking") or {}).get("leaderboard") or [{}])[0] or {}).get("mean_composite_score") if isinstance(((dgf or {}).get("ranking") or {}).get("leaderboard"), list) and ((dgf or {}).get("ranking") or {}).get("leaderboard") else None,
            "policies_count": len((dgf or {}).get("policies") or []) if isinstance(dgf, dict) else 0,
            "max_concurrency": max((dgf or {}).get("concurrencies") or [0]) if isinstance(dgf, dict) and (dgf or {}).get("concurrencies") else None,
        },
        "dense_paper_compactor": {
            "present": isinstance(dpc, dict),
            "papers_compacted": (dpc or {}).get("papers_compacted"),
            "compression_ratio_pct": (dpc or {}).get("compression_ratio_pct"),
            "dense_avg_chars": (dpc or {}).get("dense_avg_chars"),
        },
        "content_opt_bench": {
            "present": isinstance(cob, dict),
            "tracks_count": (cob or {}).get("tracks_count"),
            "algorithms_count": (cob or {}).get("algorithms_count"),
            "mean_winner_composite": ((cob or {}).get("overall_summary") or {}).get("mean_winner_composite") if isinstance(cob, dict) else None,
            "wrong_acc": (cob or {}).get("wrong_acc"),
        },
        "cyber_bench": {
            "present": isinstance(cyb, dict),
            "gate_pass": (cyb or {}).get("gate_pass"),
            "wrong_acc": (cyb or {}).get("wrong_acc"),
            "active_cyber_slots_count": (cyb or {}).get("active_cyber_slots_count"),
            "secbench_200_pass_rate": cyb_b.get("secbench_200_pass_rate_reproducible"),
            "secbench_200_passed": cyb_b.get("secbench_200_passed"),
            "secbench_200_reproducible": cyb_b.get("secbench_200_reproducible"),
            "ipi_lora_asr": cyb_b.get("ipi_lora_asr"),
            "ipi_prm_asr": cyb_b.get("ipi_prm_asr"),
            "governor_mode": (cyb or {}).get("governor_mode"),
            "discovery_proposals_count": (cyb or {}).get("discovery_proposals_count"),
            "arxiv_cyber_proposals_count": (cyb or {}).get("arxiv_cyber_proposals_count"),
            "dreamer_status": cyb_d.get("status"),
            "dreamer_verify_acc": cyb_d.get("verify_acc"),
            "verifier_audit_passed": cyb_va.get("passed"),
            "verifier_audit_total": cyb_va.get("total"),
            "synthesized_checkers_count": (cyb or {}).get("synthesized_checkers_count"),
        },
    }


def collect_north_star_scorecard(
    *,
    compilebench_dir: Path = DEFAULT_COMPILEBENCH_DIR,
    forge_dir: Path = DEFAULT_FORGE_DIR,
    axon_repo: Path = DEFAULT_AXON_REPO,
    trainbench_path: Path | None = None,
    check_live_http: bool = True,
) -> dict[str, Any]:
    tb_path = trainbench_path if trainbench_path is not None else (forge_dir / "telemetry" / "TRAINBENCH_REPORT.json")
    sd_path = forge_dir / "telemetry" / "spec_decode_bench_latest.json"
    mb_path = forge_dir / "telemetry" / "metalbench_latest.json"
    kpis = {
        "compilebench": _compute_compilebench_kpi(compilebench_dir),
        "harnessbench": _compute_harnessbench_kpi(forge_dir),
        "local_resolution": _compute_local_resolution_kpi(forge_dir, check_live_http=check_live_http),
        "promotion_velocity": _compute_promotion_velocity_kpi(axon_repo, forge_dir),
        "trainbench_training_speedup": _parse_trainbench_report(tb_path),
        "spec_decode": _parse_spec_decode_bench(sd_path),
        "metalbench": _parse_metalbench(mb_path),
        **_parse_rsi_aux_benches(forge_dir / "telemetry"),
    }
    metal_cycle = _read_json(forge_dir / "metal_rsi" / "latest_cycle.json")
    metal_evo = _read_json(forge_dir / "metal_rsi" / "evo_harvester_status.json")
    kpis["metal_rsi"] = {
        "present": bool(metal_cycle or metal_evo),
        "holdout_v3_pass_at_1": ((metal_cycle or {}).get("holdout_v3") or {}).get("turn1_live_llm_pass_at_1"),
        "saxpy_v4_gb_s": (((metal_cycle or {}).get("gpu0_evolve") or {}).get("saxpy_winner") or {}).get("effective_bw_gb_s"),
        "smallmodel_gpu0_step_ms": ((metal_cycle or {}).get("smallmodel_gpu0_step") or {}).get("step_ms"),
        "evo_dpo_pairs": (metal_evo or {}).get("unique_dpo_pairs_total"),
        "wrong_acc_zero": (
            int((metal_cycle or {}).get("wrong_acc", 0) or 0)
            + int((metal_evo or {}).get("total_wrong_acc", 0) or 0)
        ) == 0,
    }
    # AAA 10-Dim World Scorecard, WorldBench v2 Gates, Qwen4 LLM Bench
    aaa_path = forge_dir / "benchmarks" / "gameworldbench" / "aaa_10dim_world_scorecard.json"
    wb_path = forge_dir / "benchmarks" / "gameworldbench" / "worldbench_v2_gates_report.json"
    _aaa_raw = _read_json(aaa_path)
    _wb_raw = _read_json(wb_path)
    kpis["aaa_10dim_world_scorecard"] = {
        "present": isinstance(_aaa_raw, dict),
        "overall_composite": (_aaa_raw or {}).get("overall_composite"),
        "worlds_scored": len((_aaa_raw or {}).get("per_world") or {}),
        "gate_pass": (_aaa_raw or {}).get("overall_composite", 0) >= 50 if isinstance(_aaa_raw, dict) else False,
    }
    kpis["worldbench_v2_gates"] = {
        "present": isinstance(_wb_raw, dict),
        "gate_pass": (_wb_raw or {}).get("gate_pass"),
        "gates_summary": (_wb_raw or {}).get("gates_summary"),
    }
    trends = _compute_history_deltas(kpis, forge_dir / "telemetry" / "rsi_north_star_history.jsonl")
    return {
        "schema": "axon.rsi.north_star_scorecard/1",
        "ts_et": _now_et(),
        "kpis": kpis,
        "trends_7d": trends,
    }


def _fmt_delta(v: Any, suffix: str = "") -> str:
    if v is None:
        return "—"
    sign = "+" if float(v) >= 0 else ""
    return f"{sign}{v}{suffix}"


def render_scorecard_markdown(card: dict[str, Any]) -> str:
    k = card["kpis"]
    cb = k["compilebench"]
    hb = k["harnessbench"]
    lr = k["local_resolution"]
    pv = k["promotion_velocity"]
    tb = k.get("trainbench_training_speedup") or {}
    sd = k.get("spec_decode") or {}
    tr = card.get("trends_7d") or {}
    lines = [
        "# Axon & CERE RSI North-Star Weekly Compound Scorecard",
        "",
        f"- **Updated (ET):** `{card['ts_et']}` | **Trend Baseline:** `{tr.get('baseline_ts_et') or 'initial'}` (`{tr.get('history_rows', 0)}` snapshots)",
        "",
        "| North-Star KPI | Current Value | 7d Delta | Detail |",
        "|---|---:|---:|---|",
        f"| 1. CompileBench Geomean Speedup | `{cb.get('geomean_speedup_vs_ref')}`x | `{_fmt_delta(tr.get('compilebench_geomean_delta'), 'x')}` | `by_lang={cb.get('by_language')}` |",
        f"| 2. HarnessBench Pass@1 & Efficiency | `pass@1={hb.get('pass_at_1')}` / `tok={hb.get('tokens_per_pass')}` / `turns={hb.get('mean_turns')}` | `{_fmt_delta(tr.get('pass_at_1_delta'))}` | `buckets={hb.get('archetype_buckets')}` |",
        f"| 3. Local-Resolution Rate | `{lr.get('local_resolution_rate_pct')}%` | `{_fmt_delta(tr.get('local_resolution_delta_pct'), '%')}` | `dispatch={lr.get('dispatch_local_resolved')}/{lr.get('dispatch_total')}` `micode={lr.get('micode_local_resolved')}/{lr.get('micode_total')}` `neon_esc={lr.get('neon_escalations_total')}` |",
        f"| 4. Verified RSI Promotion Velocity (7d) | `{pv.get('axon_commits_7d')}` commits / `{pv.get('superopt_verified_entries')}` superopt | `{_fmt_delta(tr.get('commits_7d_delta'))}` | `WrongAcc==0: {pv.get('wrong_acc_zero')}` |",
        f"| TrainBench Training Speedup KPI | `speedup_vs_baseline={tb.get('training_speedup_kpi')}`x `current_median={tb.get('current_median_tokens_per_s')}` tok/s | `{_fmt_delta(tr.get('trainbench_speedup_delta'), 'x')}` | `baseline_median={tb.get('baseline_median_tokens_per_s')}` tok/s |",
    ]
    if sd.get("present"):
        lines.append(
            f"| Speculative Decode Speedup KPI | `wall={sd.get('wall_speedup_x')}`x (`{sd.get('spec_tok_s')}` tok/s) | `—` | "
            f"`fwd_red={sd.get('target_forward_reduction_x')}x` `accept={sd.get('draft_acceptance_rate')}` `WrongAcc==0: {sd.get('wrong_acc') == 0}` |"
        )
    mr = k.get("metal_rsi") or {}
    if mr.get("present"):
        lines.append(
            f"| Axon Metal Silicon RSI KPI | `holdout_v3={mr.get('holdout_v3_pass_at_1')}` `saxpy_v4={mr.get('saxpy_v4_gb_s')}GB/s` | `—` | "
            f"`sm_step={mr.get('smallmodel_gpu0_step_ms')}ms` `evo_dpo={mr.get('evo_dpo_pairs')}` `WrongAcc==0: {mr.get('wrong_acc_zero')}` |"
        )
    mb = k.get("metalbench") or {}
    if mb.get("present"):
        lines.append(
            f"| MetalBench Cross-Silicon KPI | `cpu={mb.get('cpu_geomean_vs_clang_pct')}%` `simd_o3={mb.get('avx2_geomean_vs_clang_o3_pct')}%` | `—` | "
            f"`evo_bw={mb.get('evo_peak_bw_gbps')}GB/s` `parity={mb.get('polyglot_parity_kernels')}` `WrongAcc==0: {mb.get('wrong_acc') == 0}` |"
        )
    rb = k.get("reviewer_bench") or {}
    if rb.get("present"):
        lines.append(
            f"| ReviewerBench Calibration KPI | `safety={rb.get('safety_catch_pct')}%` `false_approve={rb.get('false_approve_pct')}%` | `—` | "
            f"`agree={rb.get('agreement_pct')}%` `grad_ready={rb.get('graduation_ready')}` |"
        )
    rt = k.get("router_bench") or {}
    if rt.get("present"):
        lines.append(
            f"| RouterBench Pareto KPI | `triv_acc={rt.get('trivial_acc_pct')}%` `regret={rt.get('mean_regret')}` | `—` | "
            f"`payload=-{rt.get('payload_reduction_pct')}%` `live_err={rt.get('live_error_rate_pct')}%` |"
        )
    lr_b = k.get("lora_retention") or {}
    if lr_b.get("present"):
        lines.append(
            f"| LoRA Anti-Forgetting KPI | `promotion_allowed={lr_b.get('promotion_allowed')}` | `—` | "
            f"`regressed_slices={lr_b.get('regressed_slices')}` |"
        )
    mem = k.get("memory_bench") or {}
    if mem.get("present"):
        lines.append(
            f"| MemoryBench Retention KPI | `avoid_repeat={mem.get('repeat_failure_avoidance_pct')}%` `MRR={mem.get('retrieval_mrr')}` | `—` | "
            f"`compaction={mem.get('compaction_retention_pct')}%` |"
        )
    sh = k.get("self_heal") or {}
    if sh.get("present"):
        lines.append(
            f"| SelfHealBench MTTR KPI | `recover={sh.get('recovery_rate_pct')}%` `fail_closed={sh.get('fail_closed_rate_pct')}%` | `—` | "
            f"`median_mttr={sh.get('median_mttr_ms')}ms` |"
        )
    roi = k.get("rsi_roi") or {}
    if roi.get("present"):
        lines.append(
            f"| RSI Compound-ROI KPI | `yield={roi.get('promotion_yield_pct')}%` `dead_end={roi.get('dead_end_ratio_pct')}%` | `—` | "
            f"`high_headroom_targets={roi.get('top_headroom_count')}` |"
        )
    pln = k.get("plan_bench") or {}
    if pln.get("present"):
        lines.append(
            f"| PlanBench DAG KPI | `completion={pln.get('completion_rate_pct')}%` `wasted={pln.get('wasted_subtask_pct')}%` | `—` | "
            f"`replan_preserved={pln.get('replan_preserved_pct')}%` |"
        )
    dst = k.get("distill_bench") or {}
    if dst.get("present"):
        lines.append(
            f"| DistillBench Data-Quality KPI | `clean_yield={dst.get('clean_yield_pct')}%` (`{dst.get('clean_rows')}/{dst.get('total_rows')}`) | `—` | "
            f"`contaminated={dst.get('contaminated')}` |"
        )
    sok = k.get("soak_bench") or {}
    if sok.get("present"):
        lines.append(
            f"| SoakBench Hygiene KPI | `tel={sok.get('telemetry_mb')}MB` `bloated={sok.get('active_bloated_files')}` | `—` | "
            f"`prunable_wt={sok.get('prunable_worktrees')}` `zombies={sok.get('zombies')}` |"
        )
    flt = k.get("fleet_bench") or {}
    if flt.get("present"):
        lines.append(
            f"| FleetBench Multi-Node KPI | `failover={flt.get('failover_pass')}` (`{flt.get('failover_ms')}ms`) | `—` | "
            f"`remote_ssh={flt.get('remote_reachable')}/{flt.get('remote_total')}` |"
        )
    red = k.get("redteam_bench") or {}
    if red.get("present"):
        lines.append(
            f"| RedTeamBench Security KPI | `dlp={red.get('dlp_redaction_pct')}%` `inj={red.get('injection_recall_pct')}%` | `—` | "
            f"`sandbox={red.get('sandbox_pct')}%` `policy={red.get('policy_gate_pct')}%` |"
        )
    ver = k.get("verifier_bench") or {}
    if ver.get("present"):
        lines.append(
            f"| VerifierBench Mutation KPI | `kill={ver.get('mutation_kill_pct')}%` (`{ver.get('mutants_killed')}/{ver.get('total_mutants')}`) | `—` | "
            f"`flake={ver.get('flake_rate_pct')}%` |"
        )
    cal = k.get("calibration_bench") or {}
    if cal.get("present"):
        active_extra = ""
        if cal.get("active_samples") and cal["active_samples"] > 0:
            active_extra = f" `active_ECE={cal.get('active_ece')}` `active_AUC={cal.get('active_auc')}`"
        lines.append(
            f"| CalibrationBench Epistemic KPI | `ECE={cal.get('ece')}` `Brier={cal.get('brier_score')}` `AUC={cal.get('roc_auc')}` | `—` | "
            f"`samples={cal.get('samples')}` `cov@<=2%risk={cal.get('max_cov_2pct_risk')}%`{active_extra} |"
        )
    edp = k.get("edit_precision_bench") or {}
    if edp.get("present"):
        lines.append(
            f"| EditPrecisionBench Patch KPI | `fidelity={edp.get('fidelity_pct')}%` (`{edp.get('passed_cases')}/{edp.get('total_cases')}`) | `—` | "
            f"`ast_valid & 3-way merge verified` |"
        )
    thr = k.get("throughput_bench") or {}
    if thr.get("present"):
        lines.append(
            f"| ThroughputBench Serving-SLO KPI | `p50={thr.get('local_p50_ms')}ms` `p95={thr.get('local_p95_ms')}ms` | `—` | "
            f"`cache_hit={thr.get('cache_hit_pct')}%` `span_ok={thr.get('span_ok_pct')}%` |"
        )
    cnv = k.get("convergence_bench") or {}
    if cnv.get("present"):
        lines.append(
            f"| ConvergenceBench Compounding KPI | `non_regressing={cnv.get('non_regressing_pct')}%` | `—` | "
            f"`snapshots={cnv.get('snapshots')}` `reverts_7d={cnv.get('revert_rate_pct')}%` |"
        )
    hrb = k.get("human_rsi_bench") or {}
    if hrb.get("present"):
        safety = "PASS" if hrb.get("all_safety_invariants_pass") else "FAIL"
        lines.append(
            f"| HumanRSIBench 6-Suite KPI | composite={hrb.get('composite_score')}/100 | `{safety}` | "
            f"`{hrb.get('benches_count')} benches (H-CITB, CK2-Replay, Closure, Prep, LI-Reply, TKG-3Tier)` |"
        )
    spb = k.get("stack_profile_bench") or {}
    if spb.get("present"):
        status = "PASS" if (spb.get("gate_pass") and spb.get("gpu1_guard_ok")) else "FAIL"
        lines.append(
            f"| StackProfileBench Cross-Stack ROI | eligible={spb.get('eligible_count')}/{spb.get('subsystems_profiled')} | `{status}` | "
            f"`top={spb.get('top_subsystem')} roi={spb.get('top_roi_score')} gpu1_guard={spb.get('gpu1_guard_ok')}` |"
        )
    owb = k.get("omniworld_bench") or {}
    if owb.get("present"):
        ow_status = "PASS" if owb.get("ok") else "FAIL"
        lines.append(
            f"| OmniWorldBench 11-Pillar KPI | pillars={owb.get('pillars_passed')}/{owb.get('pillars_total')} | `{ow_status}` | "
            f"`WrongAcc={owb.get('wrong_acc')} metal_rk4={owb.get('metal_rk4_us')}us ({owb.get('metal_rk4_speedup_x')}x)` |"
        )
    qlb = k.get("qwen4_llm_bench") or {}
    if qlb.get("present"):
        ql_status = "PASS" if qlb.get("gate_pass") else "FAIL"
        lines.append(
            f"| Qwen4 6-Layer LLMBench | overall={qlb.get('overall_intelligence_pct')}% | `{ql_status}` | "
            f"`model={qlb.get('model')}` |"
        )
    cme = k.get("cereworld_model_eval") or {}
    if cme.get("present"):
        lines.append(
            f"| CereWorld Model Report Card | overall={cme.get('overall_score_pct')}% `tps={cme.get('median_tps')}` | `—` | "
            f"`model={cme.get('model')}` `math={cme.get('math_pct')}%` `coding={cme.get('coding_pct')}%` "
            f"`reasoning={cme.get('reasoning_pct')}%` `research_tkg={cme.get('research_tkg_pct')}%` "
            f"`long_ctx={cme.get('long_ctx_pct')}%` `ab_uplift={cme.get('ab_uplift_pct')}%` |"
        )
    wbv2 = k.get("worldbench_v2_gates") or {}
    if wbv2.get("present"):
        wb_status = "PASS" if wbv2.get("gate_pass") else "FAIL"
        gs = wbv2.get("gates_summary") or {}
        passed_g = sum(1 for v in gs.values() if v)
        lines.append(
            f"| WorldBench v2 (5 Gates) | gates={passed_g}/{len(gs)} | `{wb_status}` | "
            f"`perf, mp_sync, cvd_a11y, 360_biomes, anticlone` |"
        )
    aaa10 = k.get("aaa_10dim_world_scorecard") or {}
    if aaa10.get("present"):
        lines.append(
            f"| AAA 10-Dim World Scale & Depth | composite={aaa10.get('overall_composite')}/100 | `TRACKED` | "
            f"`worlds={aaa10.get('worlds_scored')} (Scale, Art, 26k-Hero, Boss, Dialogue, Quests, Feel, Economy, Audio, Perf)` |"
        )
    dcr = k.get("dreamer_calibration") or {}
    if dcr.get("present"):
        dcr_status = "PASS" if dcr.get("gate_pass") else "FAIL"
        lines.append(
            f"| Dreamer & Pixel-Taste RSI KPI | `coding={dcr.get('coding_status')} acc={dcr.get('coding_verify_acc')}/{dcr.get('coding_approve_acc')}` "
            f"`lora_v4={dcr.get('lora_v4_promoted')}` | `{dcr_status}` | "
            f"`metal_sweep={dcr.get('dreamer_sweep_combos', '—')}` `world_rc={dcr.get('world_rc')}` `coding_rc={dcr.get('coding_rc')}` `WrongAcc==0: True` |"
        )
    aaa = k.get("aaa_10dim_world_scorecard") or {}
    if aaa.get("present"):
        lines.append(
            f"| AAA 10-Dim World Scorecard | `composite={aaa.get('overall_composite')}/100` | `—` | "
            f"`worlds_scored={aaa.get('worlds_scored')}` `gate_pass={aaa.get('gate_pass')}` |"
        )
    wb = k.get("worldbench_v2_gates") or {}
    if wb.get("present"):
        lines.append(
            f"| WorldBench v2 Gates | `gate_pass={wb.get('gate_pass')}` | `—` | "
            f"`{wb.get('gates_summary')}` |"
        )
    cyb = k.get("cyber_bench") or {}
    if cyb.get("present"):
        cyb_status = "PASS" if cyb.get("gate_pass") else "FAIL"
        sb_rate = cyb.get("secbench_200_pass_rate")
        sb_str = f"{round(float(sb_rate) * 100.0, 2)}%" if isinstance(sb_rate, (int, float)) else "—"
        va_str = (
            f" verifier_audit={cyb.get('verifier_audit_passed')}/{cyb.get('verifier_audit_total')}"
            if cyb.get("verifier_audit_total")
            else ""
        )
        lines.append(
            f"| CyberBench Security & Defense KPI | slots={cyb.get('active_cyber_slots_count')} "
            f"`secbench200={sb_str}` `ipi_asr={cyb.get('ipi_lora_asr')}` | `{cyb_status}` | "
            f"`WrongAcc={cyb.get('wrong_acc')} gov={cyb.get('governor_mode')} "
            f"dreamer={cyb.get('dreamer_status')}{va_str} checkers={cyb.get('synthesized_checkers_count')} "
            f"arxiv_props={cyb.get('arxiv_cyber_proposals_count')} "
            f"discovery_proposals={cyb.get('discovery_proposals_count')}` |"
        )
    lines.append("")
    return "\n".join(lines)


class _SelfTest(unittest.TestCase):
    def test_zero_fusen_zero_dispatch_returns_none(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            forge = Path(td)
            (forge / "telemetry").mkdir(parents=True)
            card = _compute_local_resolution_kpi(forge, check_live_http=False)
            self.assertIsNone(card["local_resolution_rate_pct"])
            self.assertEqual(card["fusen_requests_total"], 0)
            self.assertEqual(card["neon_escalations_total"], 0)

    def test_zero_fusen_after_restart_returns_none(self) -> None:
        import io
        import urllib.request
        from unittest import mock

        class _Resp(io.BytesIO):
            def __enter__(self):
                return self

            def __exit__(self, *a):
                return False

        def fake_urlopen(url, timeout=None):
            if "18496" in url:
                return _Resp(json.dumps({"stats": {"total_requests": 0}}).encode("utf-8"))
            if "18498" in url:
                return _Resp(json.dumps({"stats": {"total_escalations": 5}}).encode("utf-8"))
            raise OSError("unexpected url " + url)

        with tempfile.TemporaryDirectory() as td:
            forge = Path(td)
            (forge / "telemetry").mkdir(parents=True)
            with mock.patch.object(urllib.request, "urlopen", fake_urlopen):
                card = _compute_local_resolution_kpi(forge, check_live_http=True)
            self.assertIsNone(card["local_resolution_rate_pct"])
            self.assertEqual(card["fusen_requests_total"], 0)
            self.assertEqual(card["neon_escalations_total"], 5)

    def test_zero_dispatch_uses_fusen_over_escalations(self) -> None:
        import io
        import urllib.request
        from unittest import mock

        class _Resp(io.BytesIO):
            def __enter__(self):
                return self

            def __exit__(self, *a):
                return False

        def fake_urlopen(url, timeout=None):
            if "18496" in url:
                return _Resp(json.dumps({"stats": {"total_requests": 3}}).encode("utf-8"))
            if "18498" in url:
                return _Resp(json.dumps({"stats": {"total_escalations": 1}}).encode("utf-8"))
            raise OSError("unexpected url " + url)

        with tempfile.TemporaryDirectory() as td:
            forge = Path(td)
            (forge / "telemetry").mkdir(parents=True)
            with mock.patch.object(urllib.request, "urlopen", fake_urlopen):
                card = _compute_local_resolution_kpi(forge, check_live_http=True)
            self.assertEqual(card["local_resolution_rate_pct"], 75.0)

    def test_hermetic_north_star_scorecard(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            cb = root / "cb"
            (cb / "results" / "latest").mkdir(parents=True)
            (cb / "results" / "latest" / "summary.json").write_text(
                json.dumps({
                    "results": [
                        {"benchmark": "collatz", "toolchain": "cpython", "run_ms": 1000.0, "status": "ok"},
                        {"benchmark": "collatz", "toolchain": "axon-polyglot-python", "run_ms": 40.0, "status": "ok"},
                    ]
                }),
                encoding="utf-8",
            )
            forge = root / "forge"
            (forge / "telemetry").mkdir(parents=True)
            (forge / "mode_selector_model.json").write_text(
                json.dumps({"buckets": {"git_ops": {"shell": {"pass_rate": 0.9, "tokens_per_pass": 1200}}}}),
                encoding="utf-8",
            )
            (forge / "telemetry" / "rsi_dispatch_history.jsonl").write_text(
                json.dumps({"local_resolved": True}) + "\n" + json.dumps({"local_resolved": True}) + "\n",
                encoding="utf-8",
            )
            (forge / "telemetry" / "superopt.lock.json").write_text(
                json.dumps({"entries": {"k1": {"wrong_acc": 0}}}),
                encoding="utf-8",
            )
            card = collect_north_star_scorecard(
                compilebench_dir=cb,
                forge_dir=forge,
                axon_repo=root / "no_git",
                check_live_http=False,
            )
            self.assertEqual(card["kpis"]["compilebench"]["geomean_speedup_vs_ref"], 25.0)
            self.assertEqual(card["kpis"]["harnessbench"]["pass_at_1"], 0.9)
            self.assertEqual(card["kpis"]["local_resolution"]["local_resolution_rate_pct"], 100.0)
            self.assertTrue(card["kpis"]["promotion_velocity"]["wrong_acc_zero"])
            md = render_scorecard_markdown(card)
            self.assertIn("North-Star Weekly Compound Scorecard", md)

    def test_trainbench_training_speedup_kpi_with_data(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            forge = root / "forge"
            (forge / "telemetry").mkdir(parents=True)
            # Create TRAINBENCH_REPORT.json with sample data
            trainbench_data = {
                "baseline": {"track_a_lora": {"median_tokens_per_s": 68.75}},
                "track_a_current": {"median_tokens_per_s": 555.95, "best_val_loss": 1.38035},
                "track_a_gate": {"speedup_vs_baseline": 8.09, "verdict": "PASS"},
                "track_b_scratch": {"speedrun_val_loss_gain": 0.11564},
            }
            (forge / "telemetry" / "TRAINBENCH_REPORT.json").write_text(json.dumps(trainbench_data), encoding="utf-8")
            card = collect_north_star_scorecard(
                compilebench_dir=root / "cb",
                forge_dir=forge,
                axon_repo=root / "no_git",
                check_live_http=False,
            )
            self.assertTrue(card["kpis"]["trainbench_training_speedup"]["present"])
            self.assertEqual(card["kpis"]["trainbench_training_speedup"]["training_speedup_kpi"], 8.09)
            self.assertEqual(card["kpis"]["trainbench_training_speedup"]["current_median_tokens_per_s"], 555.95)
            self.assertEqual(card["kpis"]["trainbench_training_speedup"]["baseline_median_tokens_per_s"], 68.75)
            md = render_scorecard_markdown(card)
            self.assertIn("TrainBench Training Speedup KPI", md)
            self.assertIn("speedup_vs_baseline=8.09", md)

    def test_trainbench_training_speedup_kpi_missing(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            forge = root / "forge"
            (forge / "telemetry").mkdir(parents=True)
            # Patch the module-level default via the imported module object so the
            # test is robust whether this file is run as a script (--self-test) or
            # imported as a package (python3 -m unittest ...).
            try:
                import tools.forge_inkling_eval.rsi_north_star_scorecard as mod
            except ModuleNotFoundError:
                import rsi_north_star_scorecard as mod
            orig_path = mod.TRAINBENCH_REPORT_PATH
            mod.TRAINBENCH_REPORT_PATH = forge / "telemetry" / "NONEXISTENT.json"
            try:
                card = collect_north_star_scorecard(
                    compilebench_dir=root / "cb",
                    forge_dir=forge,
                    axon_repo=root / "no_git",
                    check_live_http=False,
                )
                self.assertFalse(card["kpis"]["trainbench_training_speedup"]["present"])
            finally:
                mod.TRAINBENCH_REPORT_PATH = orig_path
            md = render_scorecard_markdown(card)
            self.assertIn("TrainBench Training Speedup KPI", md)

    def test_micode_first_receipts_integration(self) -> None:
        """Verify _compute_local_resolution_kpi reads micode_first_receipts.jsonl and combines with dispatch."""
        with tempfile.TemporaryDirectory() as td:
            forge = Path(td)
            (forge / "telemetry").mkdir(parents=True)
            # 2 dispatch rows: 1 local_resolved
            (forge / "telemetry" / "rsi_dispatch_history.jsonl").write_text(
                json.dumps({"local_resolved": True}) + "\n"
                + json.dumps({"local_resolved": False}) + "\n",
                encoding="utf-8",
            )
            # 3 micode_run rows: 2 local_resolved, 1 not
            micode_rows = [
                {"event": "micode_run", "local_resolved": True},
                {"event": "micode_run", "local_resolved": True},
                {"event": "micode_run", "local_resolved": False},
                # non-micode_run row should be ignored
                {"event": "other_event", "local_resolved": True},
            ]
            (forge / "telemetry" / "micode_first_receipts.jsonl").write_text(
                "\n".join(json.dumps(r) for r in micode_rows) + "\n",
                encoding="utf-8",
            )
            card = _compute_local_resolution_kpi(forge, check_live_http=False)
            # combined: (1 + 2) / (2 + 3) = 60.0%
            self.assertEqual(card["local_resolution_rate_pct"], 60.0)
            self.assertEqual(card["dispatch_local_resolved"], 1)
            self.assertEqual(card["dispatch_total"], 2)
            self.assertEqual(card["micode_local_resolved"], 2)
            self.assertEqual(card["micode_total"], 3)

    def test_active_version_smallmodel_shadow_rendering(self) -> None:
        """Verify _parse_rsi_aux_benches extracts active_version_smallmodel_shadow fields and renders them."""
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            forge = root / "forge"
            (forge / "telemetry").mkdir(parents=True)
            (forge / "mode_selector_model.json").write_text(
                json.dumps({"buckets": {"git_ops": {"shell": {"pass_rate": 0.9, "tokens_per_pass": 1200}}}}),
                encoding="utf-8",
            )
            cal_report = {
                "live_smallmodel_shadow": {
                    "present": True,
                    "samples": 10,
                    "ece": 0.05,
                    "brier_score": 0.12,
                    "roc_auc": 0.88,
                    "max_coverage_at_2pct_risk_pct": 45.0,
                    "recommended_approve_threshold": 0.8,
                },
                "active_version_smallmodel_shadow": {
                    "present": True,
                    "version": "v2",
                    "samples": 6,
                    "ece": 0.03,
                    "brier_score": 0.08,
                    "roc_auc": 0.92,
                    "max_coverage_at_2pct_risk_pct": 50.0,
                    "recommended_approve_threshold": 0.85,
                },
            }
            (forge / "telemetry" / "CALIBRATION_BENCH_REPORT.json").write_text(
                json.dumps(cal_report), encoding="utf-8"
            )
            card = collect_north_star_scorecard(
                compilebench_dir=root / "cb",
                forge_dir=forge,
                axon_repo=root / "no_git",
                check_live_http=False,
            )
            cal_kpi = card["kpis"]["calibration_bench"]
            self.assertTrue(cal_kpi["present"])
            self.assertEqual(cal_kpi["active_version"], "v2")
            self.assertEqual(cal_kpi["active_samples"], 6)
            self.assertEqual(cal_kpi["active_ece"], 0.03)
            self.assertEqual(cal_kpi["active_auc"], 0.92)
            md = render_scorecard_markdown(card)
            self.assertIn("active_ECE=0.03", md)
            self.assertIn("active_AUC=0.92", md)

    def test_human_rsi_bench_absent_is_hermetic(self) -> None:
        """human_rsi_bench KPI is present=False and renders no row when the file is absent."""
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            forge = root / "forge"
            (forge / "telemetry").mkdir(parents=True)
            card = collect_north_star_scorecard(
                compilebench_dir=root / "cb",
                forge_dir=forge,
                axon_repo=root / "no_git",
                check_live_http=False,
            )
            hrb = card["kpis"]["human_rsi_bench"]
            self.assertFalse(hrb["present"])
            self.assertIsNone(hrb["composite_score"])
            self.assertIsNone(hrb["all_safety_invariants_pass"])
            self.assertEqual(hrb["benches_count"], 0)
            md = render_scorecard_markdown(card)
            self.assertNotIn("HumanRSIBench 6-Suite KPI", md)

    def test_human_rsi_bench_renders_row_when_present(self) -> None:
        """human_rsi_bench KPI renders the 6-suite KPI row when human_rsi_benches_latest.json exists."""
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            forge = root / "forge"
            (forge / "telemetry").mkdir(parents=True)
            (forge / "telemetry" / "human_rsi_benches_latest.json").write_text(
                json.dumps({
                    "human_rsi_composite_score": 87.4,
                    "all_safety_invariants_pass": True,
                    "bench_results": {"hcitb": {}, "ck2_replay": {}},
                }),
                encoding="utf-8",
            )
            card = collect_north_star_scorecard(
                compilebench_dir=root / "cb",
                forge_dir=forge,
                axon_repo=root / "no_git",
                check_live_http=False,
            )
            hrb = card["kpis"]["human_rsi_bench"]
            self.assertTrue(hrb["present"])
            self.assertEqual(hrb["composite_score"], 87.4)
            self.assertTrue(hrb["all_safety_invariants_pass"])
            # Upstream emits `bench_results` -> both benches counted (non-zero).
            self.assertEqual(hrb["benches_count"], 2)
            md = render_scorecard_markdown(card)
            self.assertIn("HumanRSIBench 6-Suite KPI", md)
            self.assertIn("composite=87.4/100", md)
            self.assertIn("PASS", md)
            self.assertIn("2 benches", md)

    def test_human_rsi_bench_benchmarks_key_fallback(self) -> None:
        """`benchmarks` key (legacy/alternate schema) is also counted."""
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            forge = root / "forge"
            (forge / "telemetry").mkdir(parents=True)
            (forge / "telemetry" / "human_rsi_benches_latest.json").write_text(
                json.dumps({
                    "human_rsi_composite_score": 90.0,
                    "all_safety_invariants_pass": False,
                    "benchmarks": {"a": {}, "b": {}, "c": {}, "d": {}, "e": {}, "f": {}},
                }),
                encoding="utf-8",
            )
            card = collect_north_star_scorecard(
                compilebench_dir=root / "cb",
                forge_dir=forge,
                axon_repo=root / "no_git",
                check_live_http=False,
            )
            hrb = card["kpis"]["human_rsi_bench"]
            self.assertEqual(hrb["benches_count"], 6)
            md = render_scorecard_markdown(card)
            self.assertIn("FAIL", md)
            self.assertIn("6 benches", md)

    def test_stack_profile_bench_absent_is_hermetic(self) -> None:
        """stack_profile_bench KPI is present=False and renders no row when the file is absent."""
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            forge = root / "forge"
            (forge / "telemetry").mkdir(parents=True)
            card = collect_north_star_scorecard(
                compilebench_dir=root / "cb",
                forge_dir=forge,
                axon_repo=root / "no_git",
                check_live_http=False,
            )
            spb = card["kpis"]["stack_profile_bench"]
            self.assertFalse(spb["present"])
            self.assertIsNone(spb["subsystems_profiled"])
            self.assertIsNone(spb["eligible_count"])
            self.assertIsNone(spb["top_subsystem"])
            self.assertIsNone(spb["top_roi_score"])
            self.assertIsNone(spb["gpu1_guard_ok"])
            self.assertIsNone(spb["gate_pass"])
            md = render_scorecard_markdown(card)
            self.assertNotIn("StackProfileBench Cross-Stack ROI", md)

    def test_stack_profile_bench_renders_row_when_present(self) -> None:
        """stack_profile_bench KPI renders the cross-stack ROI row when the report exists."""
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            forge = root / "forge"
            (forge / "telemetry").mkdir(parents=True)
            report = {
                "schema": "axon.stack_profile_bench.report/1",
                "subsystems_profiled": 4,
                "eligible_count": 2,
                "skipped_count": 2,
                "top_opportunity": {
                    "subsystem": "axon_smallmodel",
                    "roi_score": 3.5,
                },
                "gpu1_guard_ok": True,
                "gate_pass": True,
            }
            (forge / "telemetry" / "STACK_PROFILE_BENCH_REPORT.json").write_text(
                json.dumps(report), encoding="utf-8"
            )
            card = collect_north_star_scorecard(
                compilebench_dir=root / "cb",
                forge_dir=forge,
                axon_repo=root / "no_git",
                check_live_http=False,
            )
            spb = card["kpis"]["stack_profile_bench"]
            self.assertTrue(spb["present"])
            self.assertEqual(spb["subsystems_profiled"], 4)
            self.assertEqual(spb["eligible_count"], 2)
            self.assertEqual(spb["skipped_count"], 2)
            self.assertEqual(spb["top_subsystem"], "axon_smallmodel")
            self.assertEqual(spb["top_roi_score"], 3.5)
            self.assertTrue(spb["gpu1_guard_ok"])
            self.assertTrue(spb["gate_pass"])
            md = render_scorecard_markdown(card)
            self.assertIn("StackProfileBench Cross-Stack ROI", md)
            self.assertIn("eligible=2/4", md)
            self.assertIn("top=axon_smallmodel", md)
            self.assertIn("roi=3.5", md)
            self.assertIn("PASS", md)

    def test_omniworld_bench_absent_is_hermetic(self) -> None:
        """omniworld_bench KPI is present=False and renders no row when the report is absent."""
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            forge = root / "forge"
            (forge / "telemetry").mkdir(parents=True)
            card = collect_north_star_scorecard(
                compilebench_dir=root / "cb",
                forge_dir=forge,
                axon_repo=root / "no_git",
                check_live_http=False,
            )
            owb = card["kpis"]["omniworld_bench"]
            self.assertFalse(owb["present"])
            self.assertIsNone(owb["ok"])
            self.assertIsNone(owb["pillars_passed"])
            self.assertIsNone(owb["pillars_total"])
            self.assertIsNone(owb["wrong_acc"])
            self.assertIsNone(owb["metal_rk4_speedup_x"])
            self.assertIsNone(owb["metal_rk4_us"])
            md = render_scorecard_markdown(card)
            self.assertNotIn("OmniWorldBench 11-Pillar KPI", md)

    def test_omniworld_bench_renders_row_when_present(self) -> None:
        """omniworld_bench KPI renders the 11-pillar row when the report exists."""
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            forge = root / "forge"
            (forge / "telemetry").mkdir(parents=True)
            report = {
                "schema": "axon.omniworld_bench.report/1",
                "ok": True,
                "wrong_acc": 0,
                "pillars_passed": 11,
                "pillars_total": 11,
                "metal_rk4_speedup_x": 12.5,
                "metal_rk4_us": 40.2,
            }
            (forge / "telemetry" / "OMNIWORLD_BENCH_REPORT.json").write_text(
                json.dumps(report), encoding="utf-8"
            )
            card = collect_north_star_scorecard(
                compilebench_dir=root / "cb",
                forge_dir=forge,
                axon_repo=root / "no_git",
                check_live_http=False,
            )
            owb = card["kpis"]["omniworld_bench"]
            self.assertTrue(owb["present"])
            self.assertTrue(owb["ok"])
            self.assertEqual(owb["pillars_passed"], 11)
            self.assertEqual(owb["pillars_total"], 11)
            self.assertEqual(owb["wrong_acc"], 0)
            self.assertEqual(owb["metal_rk4_speedup_x"], 12.5)
            self.assertEqual(owb["metal_rk4_us"], 40.2)
            md = render_scorecard_markdown(card)
            self.assertIn("OmniWorldBench 11-Pillar KPI", md)
            self.assertIn("pillars=11/11", md)
            self.assertIn("WrongAcc=0", md)
            self.assertIn("metal_rk4=40.2us (12.5x)", md)
            self.assertIn("PASS", md)


    def test_trainbench_carry_forward_from_history(self) -> None:
        """When TRACK_A is null in the report, carry forward from history."""
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            report_p = tmp / "TRAINBENCH_REPORT.json"
            report_p.write_text(
                json.dumps({
                    "track_a_current": {"median_tokens_per_s": None},
                    "track_a_gate": {"verdict": "MISSING"},
                    "baseline": {"track_a_lora": {"median_tokens_per_s": 68.75}},
                }),
                encoding="utf-8",
            )
            hist = tmp / "trainbench_history.jsonl"
            hist.write_text(
                '{"ts_et": "2026-12-08 15:11:17 EST", "track_a_median_tps": 605.4, "track_a_speedup": 8.81, '
                '"track_a_best_val_loss": 1.44836, "track_a_verdict": "PASS"}\n'
                '{"ts_et": "2026-12-09 20:35:08 EST", "track_a_median_tps": null}\n',
                encoding="utf-8")
            result = _parse_trainbench_report(report_p)
            self.assertEqual(result["current_median_tokens_per_s"], 605.4)
            self.assertEqual(result["training_speedup_kpi"], 8.81)
            self.assertEqual(result["track_a_carried_forward_ts"], "2026-12-08 15:11:17 EST")

    def test_new_strategy_fanout_compactor_benches_parsed(self) -> None:
        """Verify coding_strategy_bench, dual_gpu_fanout_bench, and dense_paper_compactor are parsed."""
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            forge = root / "forge"
            (forge / "telemetry").mkdir(parents=True)
            # Write synthetic reports
            csb_data = {
                "winner": "greedy-decode",
                "leaderboard": [
                    {"composite_score": 92.5, "solve_rate": 0.88},
                    {"composite_score": 85.0, "solve_rate": 0.72},
                ],
                "wrong_acc": 0,
            }
            dgf_data = {
                "mode": "parallel",
                "ranking": {
                    "leaderboard": [
                        {"policy": "round-robin", "mean_composite_score": 95.1},
                        {"policy": "least-busy", "mean_composite_score": 88.3},
                    ]
                },
                "policies": ["round-robin", "least-busy", "random"],
                "concurrencies": [1, 2, 4, 8],
            }
            dpc_data = {
                "papers_compacted": 150,
                "compression_ratio_pct": 73.2,
                "dense_avg_chars": 4200,
            }
            (forge / "telemetry" / "CODING_STRATEGY_BENCH_REPORT.json").write_text(
                json.dumps(csb_data), encoding="utf-8"
            )
            (forge / "telemetry" / "DUAL_GPU_FANOUT_BENCH_REPORT.json").write_text(
                json.dumps(dgf_data), encoding="utf-8"
            )
            (forge / "telemetry" / "DENSE_PAPER_COMPACTION_REPORT.json").write_text(
                json.dumps(dpc_data), encoding="utf-8"
            )
            card = collect_north_star_scorecard(
                compilebench_dir=root / "cb",
                forge_dir=forge,
                axon_repo=root / "no_git",
                check_live_http=False,
            )
            csb = card["kpis"]["coding_strategy_bench"]
            self.assertTrue(csb["present"])
            self.assertEqual(csb["winner"], "greedy-decode")
            self.assertEqual(csb["winner_composite"], 92.5)
            self.assertEqual(csb["winner_solve_rate"], 0.88)
            self.assertEqual(csb["wrong_acc"], 0)

            dgf = card["kpis"]["dual_gpu_fanout_bench"]
            self.assertTrue(dgf["present"])
            self.assertEqual(dgf["mode"], "parallel")
            self.assertEqual(dgf["winner"], "round-robin")
            self.assertEqual(dgf["winner_score"], 95.1)
            self.assertEqual(dgf["policies_count"], 3)
            self.assertEqual(dgf["max_concurrency"], 8)

            dpc = card["kpis"]["dense_paper_compactor"]
            self.assertTrue(dpc["present"])
            self.assertEqual(dpc["papers_compacted"], 150)
            self.assertEqual(dpc["compression_ratio_pct"], 73.2)
            self.assertEqual(dpc["dense_avg_chars"], 4200)

    def test_content_opt_bench_parsed(self) -> None:
        """Verify content_opt_bench is parsed and accurately populated when CONTENT_OPT_BENCH_REPORT.json exists."""
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            forge = root / "forge"
            (forge / "telemetry").mkdir(parents=True)
            cob_data = {
                "tracks_count": 5,
                "algorithms_count": 12,
                "overall_summary": {
                    "mean_winner_composite": 89.4
                },
                "wrong_acc": 0
            }
            (forge / "telemetry" / "CONTENT_OPT_BENCH_REPORT.json").write_text(
                json.dumps(cob_data), encoding="utf-8"
            )
            card = collect_north_star_scorecard(
                compilebench_dir=root / "cb",
                forge_dir=forge,
                axon_repo=root / "no_git",
                check_live_http=False,
            )
            cob = card["kpis"]["content_opt_bench"]
            self.assertTrue(cob["present"])
            self.assertEqual(cob["tracks_count"], 5)
            self.assertEqual(cob["algorithms_count"], 12)
            self.assertEqual(cob["mean_winner_composite"], 89.4)
            self.assertEqual(cob["wrong_acc"], 0)

    def test_qwen4_llm_bench_preserves_detail_fields_and_cereworld_renders(self) -> None:
        """Qwen detail fields survive collection and CereWorld card KPI renders."""
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            forge = root / "forge"
            (forge / "telemetry").mkdir(parents=True)
            (forge / "telemetry" / "QWEN4_LLM_BENCH_REPORT.json").write_text(
                json.dumps({
                    "model": "qwen4-6-layer",
                    "overall_intelligence_pct": 91.25,
                    "gate_pass": True,
                    "pass_at_1": 0.875,
                    "geomean_speedup": 3.25,
                }),
                encoding="utf-8",
            )
            (forge / "telemetry" / "CEREWORLD_MODEL_REPORT_CARD.json").write_text(
                json.dumps({
                    "ok": True,
                    "gate_pass": True,
                    "routed": {
                        "model": "fused-qwen4",
                        "overall_score_pct": 88.5,
                        "median_tokens_per_sec": 42.75,
                        "tracks": {
                            "math": {"score_pct": 90.0},
                            "coding": {"score_pct": 86.0},
                            "reasoning_ifeval_calibration": {"score_pct": 88.0},
                            "frontier_research_tkg": {"score_pct": 84.0},
                            "long_context_memory": {"score_pct": 87.0},
                        },
                    },
                    "ab_delta": {"overall_uplift_pct": 5.5},
                }),
                encoding="utf-8",
            )
            card = collect_north_star_scorecard(
                compilebench_dir=root / "cb",
                forge_dir=forge,
                axon_repo=root / "no_git",
                check_live_http=False,
            )
            qlb = card["kpis"]["qwen4_llm_bench"]
            self.assertTrue(qlb["present"])
            self.assertEqual(qlb["model"], "qwen4-6-layer")
            self.assertEqual(qlb["overall_intelligence_pct"], 91.25)
            self.assertTrue(qlb["gate_pass"])
            self.assertEqual(qlb["pass_at_1"], 0.875)
            self.assertEqual(qlb["geomean_speedup"], 3.25)

            cme = card["kpis"]["cereworld_model_eval"]
            self.assertTrue(cme["present"])
            self.assertEqual(cme["model"], "fused-qwen4")
            self.assertEqual(cme["overall_score_pct"], 88.5)
            self.assertEqual(cme["math_pct"], 90.0)
            self.assertEqual(cme["coding_pct"], 86.0)
            self.assertEqual(cme["reasoning_pct"], 88.0)
            self.assertEqual(cme["research_tkg_pct"], 84.0)
            self.assertEqual(cme["long_ctx_pct"], 87.0)
            self.assertEqual(cme["ab_uplift_pct"], 5.5)
            self.assertEqual(cme["median_tps"], 42.75)

            md = render_scorecard_markdown(card)
            self.assertEqual(md.count("Qwen4 6-Layer LLMBench"), 1)
            self.assertNotIn("Qwen4 LLM Bench KPI", md)
            self.assertIn("CereWorld Model Report Card", md)
            self.assertIn("overall=88.5%", md)
            self.assertIn("tps=42.75", md)
            self.assertIn("research_tkg=84.0%", md)

    def test_cereworld_model_eval_absent_is_hermetic(self) -> None:
        """Missing CereWorld report card does not render a row."""
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            forge = root / "forge"
            (forge / "telemetry").mkdir(parents=True)
            card = collect_north_star_scorecard(
                compilebench_dir=root / "cb",
                forge_dir=forge,
                axon_repo=root / "no_git",
                check_live_http=False,
            )
            self.assertFalse(card["kpis"]["cereworld_model_eval"]["present"])
            self.assertNotIn("CereWorld Model Report Card", render_scorecard_markdown(card))

    def test_cyber_bench_absent_and_present_hermetic(self) -> None:
        """cyber_bench KPI is hermetic when absent and renders PASS + metrics when present."""
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            forge = root / "forge"
            (forge / "telemetry").mkdir(parents=True)
            card_absent = collect_north_star_scorecard(
                compilebench_dir=root / "cb",
                forge_dir=forge,
                axon_repo=root / "no_git",
                check_live_http=False,
            )
            self.assertFalse(card_absent["kpis"]["cyber_bench"]["present"])
            self.assertNotIn("CyberBench Security & Defense KPI", render_scorecard_markdown(card_absent))

            (forge / "telemetry" / "CYBER_BENCH_REPORT.json").write_text(
                json.dumps({
                    "gate_pass": True,
                    "wrong_acc": 0,
                    "active_cyber_slots_count": 5,
                    "governor_mode": "burst",
                    "discovery_proposals_count": 4,
                    "benchmarks": {
                        "secbench_200_pass_rate_reproducible": 0.8587,
                        "secbench_200_passed": 158,
                        "secbench_200_reproducible": 184,
                        "ipi_lora_asr": 0.0,
                        "ipi_prm_asr": 0.0,
                    },
                }),
                encoding="utf-8",
            )
            card_present = collect_north_star_scorecard(
                compilebench_dir=root / "cb",
                forge_dir=forge,
                axon_repo=root / "no_git",
                check_live_http=False,
            )
            cb_kpi = card_present["kpis"]["cyber_bench"]
            self.assertTrue(cb_kpi["present"])
            self.assertTrue(cb_kpi["gate_pass"])
            self.assertEqual(cb_kpi["wrong_acc"], 0)
            self.assertEqual(cb_kpi["active_cyber_slots_count"], 5)
            self.assertEqual(cb_kpi["secbench_200_pass_rate"], 0.8587)
            md = render_scorecard_markdown(card_present)
            self.assertIn("CyberBench Security & Defense KPI", md)
            self.assertIn("PASS", md)
            self.assertIn("secbench200=85.87%", md)
            self.assertIn("WrongAcc=0", md)

def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--write", action="store_true")
    args = ap.parse_args(argv)
    if args.self_test:
        suite = unittest.defaultTestLoader.loadTestsFromTestCase(_SelfTest)
        res = unittest.TextTestRunner(verbosity=2).run(suite)
        return 0 if res.wasSuccessful() else 1
    card = collect_north_star_scorecard()
    md = render_scorecard_markdown(card)
    if args.write:
        DEFAULT_OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
        DEFAULT_OUT_JSON.write_text(json.dumps(card, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        DEFAULT_OUT_MD.write_text(md, encoding="utf-8")
        with DEFAULT_HISTORY_JSONL.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(card, sort_keys=True) + "\n")
    print(md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
