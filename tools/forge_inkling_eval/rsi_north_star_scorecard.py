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


def _parse_trainbench_report(report_path: Path = TRAINBENCH_REPORT_PATH) -> dict[str, Any]:
    """Parse TRAINBENCH_REPORT.json and extract TrainBench Training Speedup KPI."""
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
    
    return {
        "present": True,
        "training_speedup_kpi": speedup_vs_baseline,
        "current_median_tokens_per_s": current_median,
        "baseline_median_tokens_per_s": baseline_median,
    }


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

    if dispatch_total > 0:
        rate = round((local_ok / dispatch_total) * 100.0, 2)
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
    kpis = {
        "compilebench": _compute_compilebench_kpi(compilebench_dir),
        "harnessbench": _compute_harnessbench_kpi(forge_dir),
        "local_resolution": _compute_local_resolution_kpi(forge_dir, check_live_http=check_live_http),
        "promotion_velocity": _compute_promotion_velocity_kpi(axon_repo, forge_dir),
        "trainbench_training_speedup": _parse_trainbench_report(tb_path),
        "spec_decode": _parse_spec_decode_bench(sd_path),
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
        f"| 3. Local-Resolution Rate | `{lr.get('local_resolution_rate_pct')}%` | `{_fmt_delta(tr.get('local_resolution_delta_pct'), '%')}` | `dispatch={lr.get('dispatch_local_resolved')}/{lr.get('dispatch_total')}` `neon_esc={lr.get('neon_escalations_total')}` |",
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
            # Override TRAINBENCH_REPORT_PATH to a non-existent file for hermetic testing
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
