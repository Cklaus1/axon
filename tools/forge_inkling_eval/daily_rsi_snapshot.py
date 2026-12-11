#!/usr/bin/env python3
"""Daily Immutable RSI Leaderboard, Weights, Corpus, Autonomy & Fleet Snapshotter.

Pure Python stdlib, CPU-only, read-only probes (zero GPU load, zero service restarts).
Writes atomic daily JSON (`YYYY-MM-DD.json`), date-deduped `history.jsonl`, and a
human-readable `DAILY_RSI_DIGEST.md` with exact Day-over-Day deltas.
"""
from __future__ import annotations

import argparse
from datetime import datetime
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest
import urllib.request
from typing import Any
from zoneinfo import ZoneInfo

SCHEMA = "axon.daily_rsi_snapshot/1"
ET = ZoneInfo("America/New_York")

DEFAULT_OUT_DIR = Path("/var/lib/axon-forge/telemetry/daily_snapshots")
DEFAULT_TELEMETRY_DIR = Path("/var/lib/axon-forge/telemetry")
DEFAULT_BUNDLE_MANIFEST = Path("/var/lib/axon-forge/adapters/coding-reviewer-bundle/coding_reviewer_lora_manifest.json")
DEFAULT_SMALLMODEL_REVIEWER = Path("/var/lib/axon-forge/smallmodel_served/axon-small-reviewer")
DEFAULT_COMPILEBENCH_FULL = Path("/home/cklaus/projects/aicoding/compilebench/results/latest-full")
DEFAULT_REPO_DIR = Path("/home/cklaus/projects/axon")
DEFAULT_SIDECAR_HEALTH = "http://127.0.0.1:18499/health"
DEFAULT_TKG_HEALTH = "http://127.0.0.1:18520/health"

FROZEN_BASELINES = (
    "axon_tools_perf_baseline.json",
    "trainbench_baseline.json",
    "trainbench_track_b_baseline.json",
)


def ensure_safe_write_path(path: Path) -> Path:
    low = str(path).lower()
    for name in FROZEN_BASELINES:
        if name in low:
            raise ValueError(f"Frozen baseline {name!r} forbidden for write: {path}")
    return path


def _atomic_write_text(path: Path, text: str) -> None:
    ensure_safe_write_path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=f".{path.name}.", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
        os.replace(tmp, path)
    except Exception:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise


def _read_json(path: Path) -> dict[str, Any] | None:
    try:
        if path.is_file():
            data = json.loads(path.read_text(encoding="utf-8", errors="replace"))
            return data if isinstance(data, dict) else None
    except Exception:
        pass
    return None


def _http_get_json(url: str, timeout_s: float = 1.0) -> dict[str, Any] | None:
    try:
        with urllib.request.urlopen(url, timeout=timeout_s) as resp:
            data = json.loads(resp.read().decode("utf-8", errors="replace"))
            return data if isinstance(data, dict) else None
    except Exception:
        return None


def _run_readonly_cmd(cmd: list[str], cwd: Path | None = None, timeout_s: float = 3.0) -> tuple[int, str]:
    try:
        res = subprocess.run(
            cmd,
            cwd=str(cwd) if cwd else None,
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
        return res.returncode, (res.stdout or "").strip()
    except Exception:
        return 1, ""


def _parse_micode_receipts(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {"total_receipts": 0, "local_resolved_pct": None, "last20_local_pct": None}
    rows: list[dict[str, Any]] = []
    for ln in path.read_text(encoding="utf-8", errors="replace").splitlines():
        if not ln.strip():
            continue
        try:
            d = json.loads(ln)
            if isinstance(d, dict) and d.get("event") in (None, "micode_run"):
                rows.append(d)
        except Exception:
            continue
    if not rows:
        return {"total_receipts": 0, "local_resolved_pct": None, "last20_local_pct": None}
    loc = sum(1 for r in rows if r.get("local_resolved") is True)
    last20 = rows[-20:]
    loc20 = sum(1 for r in last20 if r.get("local_resolved") is True)
    return {
        "total_receipts": len(rows),
        "local_resolved_pct": round(100.0 * loc / len(rows), 2),
        "last20_local_pct": round(100.0 * loc20 / len(last20), 2),
    }


def _parse_dual_review_history(path: Path, window: int = 30) -> dict[str, Any]:
    if not path.is_file():
        return {
            "total_reviews": 0,
            "window30_agree_pct": None,
            "window30_fa_pct": None,
            "window30_sidecar_pct": None,
        }
    rows: list[dict[str, Any]] = []
    for ln in path.read_text(encoding="utf-8", errors="replace").splitlines():
        if not ln.strip():
            continue
        try:
            d = json.loads(ln)
            if isinstance(d, dict):
                rows.append(d)
        except Exception:
            continue
    if not rows:
        return {
            "total_reviews": 0,
            "window30_agree_pct": None,
            "window30_fa_pct": None,
            "window30_sidecar_pct": None,
        }
    tail = rows[-window:]
    n = len(tail)
    agree = sum(1 for r in tail if r.get("agreed") is True)
    fa = sum(1 for r in tail if r.get("false_approve") is True)
    sc = sum(1 for r in tail if r.get("local_backend") == "gpu0_lora_sidecar")
    return {
        "total_reviews": len(rows),
        "window30_agree_pct": round(100.0 * agree / n, 2),
        "window30_fa_pct": round(100.0 * fa / n, 2),
        "window30_sidecar_pct": round(100.0 * sc / n, 2),
    }


_CB_PAIRS = (
    ("axon-polyglot-c", "c-clang"),
    ("axon-polyglot-cpp", "cpp-clang"),
    ("axon-polyglot-python", "python"),
    ("axon-polyglot-rust", "rust"),
    ("axon-polyglot-ts", "ts-node"),
)


def _runtime_ms(rec: dict[str, Any]) -> float | None:
    """Extract runtime ms from a compilebench record, preferring median wall_ms."""
    rt = rec.get("runtime") or {}
    if not isinstance(rt, dict):
        return None
    wall_s = rt.get("wall_s")
    if isinstance(wall_s, dict) and isinstance(wall_s.get("median"), (int, float)):
        return float(wall_s["median"]) * 1000.0  # wall_s -> ms
    wall_ms = rt.get("wall_ms")
    if isinstance(wall_ms, dict) and isinstance(wall_ms.get("median"), (int, float)):
        return float(wall_ms["median"])
    for key in ("median_ms", "wall_ms", "mean_ms"):
        v = rec.get(key)
        if isinstance(v, (int, float)):
            return float(v)
    return None


def _load_cb_records_from_dir(dir_path: Path) -> dict[tuple[str, str], dict[str, Any]]:
    """Load OK records from a CompileBench results directory keyed by (bench, row)."""
    out: dict[tuple[str, str], dict[str, Any]] = {}
    rec_dir = dir_path / "records"
    if not rec_dir.is_dir():
        return out
    for fp in sorted(rec_dir.glob("*.json")):
        try:
            d = json.loads(fp.read_text(encoding="utf-8", errors="replace"))
        except Exception:
            continue
        if not isinstance(d, dict) or d.get("status") != "OK":
            continue
        bench = d.get("bench")
        row = d.get("row")
        if bench and row:
            prev = out.get((str(bench), str(row)))
            if prev is None or str(fp.name) >= str(prev.get("_file", "")):
                rec = dict(d)
                rec["_file"] = fp.name
                out[(str(bench), str(row))] = rec
    return out


def _extract_compilebench_geomean(src: "Path | dict[str, Any] | None") -> float | None:
    if isinstance(src, Path):
        if src.is_dir():
            records = _load_cb_records_from_dir(src)
            ratios: list[float] = []
            for bench in sorted({k[0] for k in records}):
                for poly_row, base_row in _CB_PAIRS:
                    p = records.get((bench, poly_row))
                    b = records.get((bench, base_row))
                    if not p or not b:
                        continue
                    pms = _runtime_ms(p)
                    bms = _runtime_ms(b)
                    if pms and bms and pms > 0 and bms > 0:
                        ratios.append(bms / pms)
            if ratios:
                return round(math.exp(sum(math.log(r) for r in ratios) / len(ratios)), 4)
            return None
        src = _read_json(src)  # fallback: single JSON file -> falls through to dict path
    # dict / JSON-file path (legacy)
    if not src or not isinstance(src, dict):
        return None
    for key in ("overall_geomean", "geomean_speedup", "geomean"):
        v = src.get(key)
        if isinstance(v, (int, float)):
            return round(float(v), 4)
    summ = src.get("summary")
    if isinstance(summ, dict):
        for key in ("overall_geomean", "geomean_speedup", "geomean"):
            v = summ.get(key)
            if isinstance(v, (int, float)):
                return round(float(v), 4)
    return None


def _extract_kpis(snap: dict[str, Any]) -> dict[str, float | None]:
    lb = snap.get("leaderboard") or {}
    cal = lb.get("calibration") or {}
    thr = lb.get("throughput") or {}
    corp = snap.get("training_corpus") or {}
    auto = snap.get("autonomy_roi") or {}
    mc = auto.get("micode") or {}
    dr = auto.get("dual_review") or {}
    return {
        "bundle_total": corp.get("total"),
        "zero_english_core": corp.get("zero_english_core"),
        "micode_local_pct": mc.get("local_resolved_pct"),
        "micode_last20_pct": mc.get("last20_local_pct"),
        "dual_review_fa_pct": dr.get("window30_fa_pct"),
        "dual_review_agree_pct": dr.get("window30_agree_pct"),
        "cache_hit_pct": thr.get("cache_hit_rate_pct"),
        "active_auc": cal.get("active_auc"),
        "active_ece": cal.get("active_ece"),
        "compilebench_geomean": lb.get("compilebench_geomean"),
    }


def compute_day_over_day_delta(
    prev_snap: dict[str, Any] | None,
    curr_snap: dict[str, Any],
) -> dict[str, Any]:
    if not prev_snap:
        return {"prev_date": None, "deltas": {}}
    prev_k = _extract_kpis(prev_snap)
    curr_k = _extract_kpis(curr_snap)
    deltas: dict[str, float | None] = {}
    for k, cv in curr_k.items():
        pv = prev_k.get(k)
        if isinstance(cv, (int, float)) and isinstance(pv, (int, float)):
            deltas[k] = round(float(cv) - float(pv), 4)
        else:
            deltas[k] = None
    return {"prev_date": prev_snap.get("date"), "deltas": deltas}


def render_markdown_digest(snap: dict[str, Any], delta: dict[str, Any]) -> str:
    lb = snap.get("leaderboard") or {}
    cal = lb.get("calibration") or {}
    thr = lb.get("throughput") or {}
    wl = snap.get("weights_lineage") or {}
    corp = snap.get("training_corpus") or {}
    auto = snap.get("autonomy_roi") or {}
    mc = auto.get("micode") or {}
    dr = auto.get("dual_review") or {}
    fl = snap.get("fleet_reliability") or {}
    rb = lb.get("reasoning_bench") or {}
    pr = lb.get("prm_search") or {}
    ds = delta.get("deltas") or {}

    def _fmt_d(key: str) -> str:
        v = ds.get(key)
        if v is None:
            return "-"
        return f"{v:+g}"

    rb_axes = (rb.get("axes") if isinstance(rb, dict) else None) or (rb if isinstance(rb, dict) else {})
    pr_b4 = (((pr or {}).get("scaling") or {}).get("B=4") or {})
    lines = [
        f"# Daily RSI Snapshot — {snap.get('date')}",
        "",
        f"- **Captured (ET):** `{snap.get('ts_et')}` | **Git HEAD:** `{lb.get('git_head_sha')}`",
        f"- **Compared vs:** `{delta.get('prev_date') or 'baseline (first day)'}`",
        "",
        "| KPI | Value | Day-over-Day Δ |",
        "|---|---|---|",
        f"| Unified Bundle Rows | `{corp.get('total')}` (`{corp.get('zero_english_core')}` Pure IR = `{corp.get('zero_english_pct')}%`) | `{_fmt_d('bundle_total')}` |",
        f"| MiCode Local Resolution | `{mc.get('local_resolved_pct')}%` (last 20: `{mc.get('last20_local_pct')}%`) | `{_fmt_d('micode_local_pct')}` |",
        f"| Dual Review (30-window) | Agree `{dr.get('window30_agree_pct')}%` / FA `{dr.get('window30_fa_pct')}%` / Sidecar `{dr.get('window30_sidecar_pct')}%` | FA `{_fmt_d('dual_review_fa_pct')}` |",
        f"| GPU-0 KV-Cache Hit Rate | `{thr.get('cache_hit_rate_pct')}%` (p50 `{thr.get('p50_ms')} ms`) | `{_fmt_d('cache_hit_pct')}` |",
        f"| Small-Reviewer Shadow | AUC `{cal.get('active_auc')}` / ECE `{cal.get('active_ece')}` | AUC `{_fmt_d('active_auc')}` |",
        f"| CompileBench Geomean | `{lb.get('compilebench_geomean')}` | `{_fmt_d('compilebench_geomean')}` |",
        f"| Served Weights (`:18499`) | `tau_enforced={((wl.get('sidecar_health') or {}).get('calibrated_tau_enforced'))}` / smallmodel=`{wl.get('smallmodel_reviewer_version')}` | - |",
        f"| Fleet Reliability | `cere_t4_active={fl.get('cere_t4_active')}` / `failed_rsi={fl.get('failed_rsi_units_count')}` / disk free `{fl.get('disk_free_gib')} GiB` | - |",
        f"| Reasoning Bench | pass@1 `{rb_axes.get('pass_at_1')}` / boN-union `{rb_axes.get('best_of_n_union_acc')}` | - |",
        f"| PRM Search (B=4) | solve `{pr_b4.get('solve_rate_pct')}%` / violations `{pr_b4.get('invariant_violations_committed')}` | - |",
        "",
    ]
    return "\n".join(lines)


def build_snapshot(
    *,
    date_str: str,
    telemetry_dir: Path = DEFAULT_TELEMETRY_DIR,
    bundle_manifest_path: Path = DEFAULT_BUNDLE_MANIFEST,
    smallmodel_reviewer_path: Path = DEFAULT_SMALLMODEL_REVIEWER,
    compilebench_path: Path = DEFAULT_COMPILEBENCH_FULL,
    repo_dir: Path = DEFAULT_REPO_DIR,
    sidecar_health_url: str | None = DEFAULT_SIDECAR_HEALTH,
    tkg_health_url: str | None = DEFAULT_TKG_HEALTH,
    probe_host: bool = True,
) -> dict[str, Any]:
    cal_doc = _read_json(telemetry_dir / "CALIBRATION_BENCH_REPORT.json") or {}
    active_cal = cal_doc.get("active_version_smallmodel_shadow") or {}
    thr_doc = _read_json(telemetry_dir / "THROUGHPUT_BENCH_REPORT.json") or {}
    thr_serv = thr_doc.get("serving_telemetry") or {}
    thr_probe = thr_doc.get("gpu0_probe") or {}
    _p50_candidates = (thr_serv.get("local_p50_ms"), thr_serv.get("p50_ms"), thr_probe.get("p50_ms"))
    _p50 = next((v for v in _p50_candidates if isinstance(v, (int, float))), None)

    git_sha = ""
    if probe_host:
        rc, out = _run_readonly_cmd(["git", "rev-parse", "--short", "HEAD"], cwd=repo_dir)
        git_sha = out if rc == 0 else ""

    sidecar_raw = _http_get_json(sidecar_health_url) if (probe_host and sidecar_health_url) else None
    sidecar_summary: dict[str, Any] = {"ok": False, "calibrated_tau_enforced": False, "adapters": {}}
    if sidecar_raw:
        adapters_out: dict[str, Any] = {}
        for k, v in (sidecar_raw.get("adapters") or {}).items():
            if isinstance(v, dict):
                adapters_out[k] = {
                    "path": v.get("path"),
                    "adapter_sha256": v.get("adapter_sha256"),
                    "verdict_threshold_tau": v.get("verdict_threshold_tau"),
                }
        sidecar_summary = {
            "ok": bool(sidecar_raw.get("ok")),
            "calibrated_tau_enforced": bool(sidecar_raw.get("calibrated_tau_enforced")),
            "adapters": adapters_out,
        }

    sm_ver = ""
    try:
        if smallmodel_reviewer_path.is_symlink() or smallmodel_reviewer_path.exists():
            sm_ver = smallmodel_reviewer_path.resolve().name
    except Exception:
        sm_ver = ""

    dpo_doc = _read_json(telemetry_dir / "axon_omni_ir_dpo_v12_report.json") or {}
    post_dpo = dpo_doc.get("post_dpo") or {}
    latest_dpo = {
        "post_pref_acc": round(float(post_dpo["pref_acc"]) * 100.0, 2) if isinstance(post_dpo.get("pref_acc"), (int, float)) else None,
        "post_margin": round(float(post_dpo["mean_margin"]), 4) if isinstance(post_dpo.get("mean_margin"), (int, float)) else None,
    }

    manifest_doc = _read_json(bundle_manifest_path) or {}
    counts = manifest_doc.get("counts") or {}
    zb = counts.get("zone_breakdown") or {}
    drops = manifest_doc.get("drops") or {}
    total_rows = int(zb.get("total") or 0)
    zero_en = int(zb.get("zero_english_core") or 0)
    manifest_sha = ""
    if bundle_manifest_path.is_file():
        manifest_sha = hashlib.sha256(bundle_manifest_path.read_bytes()).hexdigest()[:16]

    cere_t4_active = False
    failed_rsi_count = 0
    tkg_packs = None
    disk_free_gib = round(shutil.disk_usage("/").free / (1024**3), 2)
    if probe_host:
        rc_t4, out_t4 = _run_readonly_cmd(["systemctl", "is-active", "cere-t4.service"])
        cere_t4_active = (rc_t4 == 0 and out_t4 == "active")
        rc_f, out_f = _run_readonly_cmd(["systemctl", "--failed", "--no-legend", "--plain"])
        if rc_f == 0:
            failed_rsi_count = sum(
                1 for ln in out_f.splitlines()
                if any(tok in ln.lower() for tok in ("axon", "cere", "loopgate", "trainloop", "metal", "rsi"))
            )
        if tkg_health_url:
            tkg_doc = _http_get_json(tkg_health_url)
            if tkg_doc:
                tkg_packs = tkg_doc.get("mounted_packs") or tkg_doc.get("packs") or len(tkg_doc.get("pack_names") or [])

    return {
        "schema": SCHEMA,
        "date": date_str,
        "ts_et": datetime.now(ET).strftime("%Y-%m-%d %H:%M:%S %Z"),
        "leaderboard": {
            "git_head_sha": git_sha,
            "compilebench_geomean": _extract_compilebench_geomean(compilebench_path),
            "reasoning_bench": _read_json(telemetry_dir / "REASONING_BENCH_REPORT.json"),
            "prm_search": _read_json(telemetry_dir / "PRM_WORLDBRANCHER_SEARCH_BENCH.json"),
            "calibration": {
                "active_auc": active_cal.get("roc_auc"),
                "active_ece": active_cal.get("ece"),
                "active_samples": active_cal.get("samples"),
            },
            "throughput": {
                "cache_hit_rate_pct": thr_serv.get("cache_hit_rate_pct", thr_probe.get("cache_hit_rate_pct")),
                "p50_ms": _p50,
            },
        },
        "weights_lineage": {
            "sidecar_health": sidecar_summary,
            "smallmodel_reviewer_version": sm_ver,
            "latest_dpo_report": latest_dpo,
        },
        "training_corpus": {
            "sft_total": counts.get("sft_total"),
            "dpo_total": counts.get("dpo_total"),
            "total": total_rows,
            "zero_english_core": zero_en,
            "zero_english_pct": round(100.0 * zero_en / total_rows, 2) if total_rows > 0 else 0.0,
            "sft_domains": len(counts.get("sft_by_domain") or {}),
            "dpo_domains": len(counts.get("dpo_by_domain") or {}),
            "empty_dropped": drops.get("empty_dropped"),
            "wrong_acc_dropped": drops.get("wrong_acc_dropped"),
            "manifest_sha256": manifest_sha,
        },
        "autonomy_roi": {
            "micode": _parse_micode_receipts(telemetry_dir / "micode_first_receipts.jsonl"),
            "dual_review": _parse_dual_review_history(telemetry_dir / "dual_review_history.jsonl"),
        },
        "fleet_reliability": {
            "disk_free_gib": disk_free_gib,
            "cere_t4_active": cere_t4_active,
            "failed_rsi_units_count": failed_rsi_count,
            "tkg_packs_count": tkg_packs,
        },
    }


def _find_prev_snapshot(out_dir: Path, curr_date: str) -> dict[str, Any] | None:
    if not out_dir.is_dir():
        return None
    cands = sorted(
        p for p in out_dir.glob("????-??-??.json")
        if p.stem < curr_date
    )
    return _read_json(cands[-1]) if cands else None


def capture_and_write(
    *,
    out_dir: Path = DEFAULT_OUT_DIR,
    date_str: str | None = None,
    telemetry_dir: Path = DEFAULT_TELEMETRY_DIR,
    bundle_manifest_path: Path = DEFAULT_BUNDLE_MANIFEST,
    smallmodel_reviewer_path: Path = DEFAULT_SMALLMODEL_REVIEWER,
    compilebench_path: Path = DEFAULT_COMPILEBENCH_FULL,
    repo_dir: Path = DEFAULT_REPO_DIR,
    probe_host: bool = True,
) -> dict[str, Any]:
    day = date_str or datetime.now(ET).strftime("%Y-%m-%d")
    prev = _find_prev_snapshot(out_dir, day)
    snap = build_snapshot(
        date_str=day,
        telemetry_dir=telemetry_dir,
        bundle_manifest_path=bundle_manifest_path,
        smallmodel_reviewer_path=smallmodel_reviewer_path,
        compilebench_path=compilebench_path,
        repo_dir=repo_dir,
        probe_host=probe_host,
    )
    delta = compute_day_over_day_delta(prev, snap)
    snap["day_over_day_delta"] = delta

    day_path = out_dir / f"{day}.json"
    _atomic_write_text(day_path, json.dumps(snap, indent=2, sort_keys=True) + "\n")

    hist_path = out_dir / "history.jsonl"
    by_date: dict[str, dict[str, Any]] = {}
    if hist_path.is_file():
        for ln in hist_path.read_text(encoding="utf-8", errors="replace").splitlines():
            if not ln.strip():
                continue
            try:
                rec = json.loads(ln)
                if isinstance(rec, dict) and rec.get("date"):
                    by_date[str(rec["date"])] = rec
            except Exception:
                continue
    by_date[day] = snap
    hist_payload = "\n".join(json.dumps(by_date[d], sort_keys=True) for d in sorted(by_date)) + "\n"
    _atomic_write_text(hist_path, hist_payload)

    digest_path = out_dir / "DAILY_RSI_DIGEST.md"
    _atomic_write_text(digest_path, render_markdown_digest(snap, delta))
    return snap


class DailyRsiSnapshotTests(unittest.TestCase):
    def test_frozen_baseline_guard(self) -> None:
        with self.assertRaises(ValueError):
            ensure_safe_write_path(Path("/tmp/axon_tools_perf_baseline.json"))
        with self.assertRaises(ValueError):
            ensure_safe_write_path(Path("/tmp/trainbench_baseline.json"))

    def test_day_over_day_delta_math(self) -> None:
        prev = {
            "date": "2026-12-09",
            "leaderboard": {"compilebench_geomean": 3.5, "calibration": {"active_auc": 0.63, "active_ece": 0.21}, "throughput": {"cache_hit_rate_pct": 50.0}},
            "training_corpus": {"total": 122854, "zero_english_core": 63000},
            "autonomy_roi": {"micode": {"local_resolved_pct": 50.0, "last20_local_pct": 60.0}, "dual_review": {"window30_fa_pct": 13.3, "window30_agree_pct": 76.7}},
        }
        curr = {
            "date": "2026-12-10",
            "leaderboard": {"compilebench_geomean": 3.82, "calibration": {"active_auc": 0.88, "active_ece": 0.06}, "throughput": {"cache_hit_rate_pct": 86.6}},
            "training_corpus": {"total": 302579, "zero_english_core": 212365},
            "autonomy_roi": {"micode": {"local_resolved_pct": 55.5, "last20_local_pct": 70.0}, "dual_review": {"window30_fa_pct": 1.83, "window30_agree_pct": 85.0}},
        }
        d = compute_day_over_day_delta(prev, curr)
        self.assertEqual(d["prev_date"], "2026-12-09")
        self.assertEqual(d["deltas"]["bundle_total"], 179725.0)
        self.assertAlmostEqual(d["deltas"]["dual_review_fa_pct"], -11.47, places=2)
        self.assertAlmostEqual(d["deltas"]["active_auc"], 0.25, places=4)

    def test_markdown_digest_rendering(self) -> None:
        snap = {"date": "2026-12-10", "ts_et": "2026-12-10 23:00:00 EST", "leaderboard": {"git_head_sha": "abc1234", "calibration": {}, "throughput": {}}, "weights_lineage": {}, "training_corpus": {"total": 302579, "zero_english_core": 212365, "zero_english_pct": 70.2}, "autonomy_roi": {"micode": {}, "dual_review": {}}, "fleet_reliability": {"cere_t4_active": True, "failed_rsi_units_count": 0, "disk_free_gib": 500.0}}
        md = render_markdown_digest(snap, {"prev_date": None, "deltas": {}})
        self.assertIn("Daily RSI Snapshot — 2026-12-10", md)
        self.assertIn("302579", md)
        self.assertIn("cere_t4_active=True", md)

    def test_atomic_capture_and_history_dedup(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            tel = root / "tel"
            tel.mkdir()
            (tel / "CALIBRATION_BENCH_REPORT.json").write_text(json.dumps({"active_version_smallmodel_shadow": {"roc_auc": 0.88, "ece": 0.06, "samples": 88}}), encoding="utf-8")
            (tel / "THROUGHPUT_BENCH_REPORT.json").write_text(json.dumps({"serving_telemetry": {"cache_hit_rate_pct": 86.6, "p50_ms": 900.0}}), encoding="utf-8")
            (tel / "micode_first_receipts.jsonl").write_text(json.dumps({"event": "micode_run", "local_resolved": True}) + "\n", encoding="utf-8")
            (tel / "dual_review_history.jsonl").write_text(json.dumps({"agreed": True, "false_approve": False, "local_backend": "gpu0_lora_sidecar"}) + "\n", encoding="utf-8")
            man = root / "manifest.json"
            man.write_text(json.dumps({"counts": {"sft_total": 100, "dpo_total": 50, "sft_by_domain": {"a": 100}, "dpo_by_domain": {"b": 50}, "zone_breakdown": {"total": 150, "zero_english_core": 120}}, "drops": {"empty_dropped": 0, "wrong_acc_dropped": 0}}), encoding="utf-8")
            out = root / "snaps"
            s1 = capture_and_write(out_dir=out, date_str="2026-12-09", telemetry_dir=tel, bundle_manifest_path=man, smallmodel_reviewer_path=root / "none", compilebench_path=root / "none.json", probe_host=False)
            self.assertEqual(s1["training_corpus"]["total"], 150)
            s2 = capture_and_write(out_dir=out, date_str="2026-12-10", telemetry_dir=tel, bundle_manifest_path=man, smallmodel_reviewer_path=root / "none", compilebench_path=root / "none.json", probe_host=False)
            self.assertEqual(s2["day_over_day_delta"]["prev_date"], "2026-12-09")
            # Re-capturing same date dedups history.jsonl cleanly
            capture_and_write(out_dir=out, date_str="2026-12-10", telemetry_dir=tel, bundle_manifest_path=man, smallmodel_reviewer_path=root / "none", compilebench_path=root / "none.json", probe_host=False)
            hist_lines = [l for l in (out / "history.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
            self.assertEqual(len(hist_lines), 2)
            self.assertTrue((out / "DAILY_RSI_DIGEST.md").is_file())

    def test_empty_inputs_fail_gracefully(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            snap = build_snapshot(date_str="2026-12-10", telemetry_dir=root, bundle_manifest_path=root / "missing.json", smallmodel_reviewer_path=root / "missing", compilebench_path=root / "missing.json", probe_host=False)
            self.assertEqual(snap["training_corpus"]["total"], 0)
            self.assertEqual(snap["autonomy_roi"]["micode"]["total_receipts"], 0)



    def test_runtime_ms_wall_units(self) -> None:
        """wall_s median is seconds -> ms; wall_ms median is already ms (no x1000)."""
        s = _runtime_ms({"runtime": {"wall_s": {"median": 0.0467}}})
        self.assertAlmostEqual(s, 46.7, places=6)
        m = _runtime_ms({"runtime": {"wall_ms": {"median": 46.7}}})
        self.assertAlmostEqual(m, 46.7, places=6)

    def test_compilebench_geomean_from_dir(self) -> None:
        """Hermetic: directory-based CompileBench geomean pairing."""
        with tempfile.TemporaryDirectory() as td:
            rec_dir = Path(td) / "records"
            rec_dir.mkdir()
            # Two OK records per bench: polyglot + baseline
            for bench, poly_row, base_row, poly_ms, base_ms in [
                ("fib", "axon-polyglot-rust", "rust", 5.0, 10.0),
                ("sort", "axon-polyglot-c", "c-clang", 2.0, 4.0),
            ]:
                for row, ms in [(poly_row, poly_ms), (base_row, base_ms)]:
                    if "polyglot" in row:
                        opt = "full"
                    elif "clang" in row:
                        opt = "O2"
                    elif row in ("python", "rust"):
                        opt = "3"
                    else:
                        opt = "node"
                    rec = {"format": "compilebench-record/1", "bench": bench, "row": row,
                           "lang": "x", "opt": opt, "status": "OK",
                           "runtime": {"wall_s": {"median": ms / 1000.0}}}
                    fname = f"{bench}__{row}__{opt}.json"
                    (rec_dir / fname).write_text(json.dumps(rec), encoding="utf-8")
            g = _extract_compilebench_geomean(Path(td))
            # geomean of ratios: 10/5=2.0, 4/2=2.0 -> exp(mean(ln(2))) = 2.0
            self.assertIsNotNone(g)
            self.assertAlmostEqual(g, 2.0, places=3)
            # Single-file JSON fallback must also work when passed as a Path
            jf = Path(td) / "legacy.json"
            jf.write_text(json.dumps({"overall_geomean": 3.82}), encoding="utf-8")
            self.assertAlmostEqual(_extract_compilebench_geomean(jf), 3.82, places=3)

    def test_compilebench_geomean_wall_ms_and_opt_tiebreak(self) -> None:
        """wall_ms median stays ms (no x1000); lexicographically last opt file wins."""
        with tempfile.TemporaryDirectory() as td:
            rec_dir = Path(td) / "records"
            rec_dir.mkdir()
            rec = {"format": "compilebench-record/1", "bench": "fib", "status": "OK"}
            for fname, row, ms in [
                ("fib__axon-polyglot-rust__dev.json", "axon-polyglot-rust", 10.0),
                ("fib__axon-polyglot-rust__release.json", "axon-polyglot-rust", 5.0),  # lex-last wins
                ("fib__rust__O2.json", "rust", 20.0),
            ]:
                r = dict(rec, row=row, runtime={"wall_ms": {"median": ms}})
                (rec_dir / fname).write_text(json.dumps(r), encoding="utf-8")
            g = _extract_compilebench_geomean(Path(td))
            # ratio = 20/5 = 4 -> geomean = 4.0 (not 0.004 if x1000 misapplied)
            self.assertAlmostEqual(g, 4.0, places=3)

    def test_local_p50_ms_fallback(self) -> None:
        """local_p50_ms takes priority over p50_ms in serving_telemetry."""
        with tempfile.TemporaryDirectory() as td:
            tel = Path(td)
            (tel / "THROUGHPUT_BENCH_REPORT.json").write_text(json.dumps({
                "serving_telemetry": {"cache_hit_rate_pct": 90.0, "local_p50_ms": 42.5, "p50_ms": 999.0},
                "gpu0_probe": {"p50_ms": 888.0},
            }), encoding="utf-8")
            snap = build_snapshot(date_str="2026-12-10", telemetry_dir=tel,
                                  bundle_manifest_path=Path(td) / "miss.json",
                                  smallmodel_reviewer_path=Path(td) / "miss",
                                  compilebench_path=Path(td) / "miss.json",
                                  probe_host=False)
            self.assertEqual(snap["leaderboard"]["throughput"]["p50_ms"], 42.5)
            # Explicit local_p50_ms=None must fall through to p50_ms / gpu0_probe
            (tel / "THROUGHPUT_BENCH_REPORT.json").write_text(json.dumps({
                "serving_telemetry": {"local_p50_ms": None, "p50_ms": 111.0},
                "gpu0_probe": {"p50_ms": 888.0},
            }), encoding="utf-8")
            snap2 = build_snapshot(date_str="2026-12-10", telemetry_dir=tel,
                                   bundle_manifest_path=Path(td) / "miss.json",
                                   smallmodel_reviewer_path=Path(td) / "miss",
                                   compilebench_path=Path(td) / "miss.json",
                                   probe_host=False)
            self.assertEqual(snap2["leaderboard"]["throughput"]["p50_ms"], 111.0)

    def test_reasoning_bench_parsing(self) -> None:
        """REASONING_BENCH_REPORT and PRM_WORLDBRANCHER_SEARCH_BENCH parse into leaderboard."""
        with tempfile.TemporaryDirectory() as td:
            tel = Path(td)
            (tel / "REASONING_BENCH_REPORT.json").write_text(json.dumps({
                "pass_at_1": 0.75, "best_of_n_union_acc": 0.92,
                "per_teacher": {"t1": {"acc": 0.8}},
            }), encoding="utf-8")
            (tel / "PRM_WORLDBRANCHER_SEARCH_BENCH.json").write_text(json.dumps({
                "scaling": {"B=4": {"solve_rate_pct": 80.0, "invariant_violations_committed": 2}},
            }), encoding="utf-8")
            snap = build_snapshot(date_str="2026-12-10", telemetry_dir=tel,
                                  bundle_manifest_path=Path(td) / "miss.json",
                                  smallmodel_reviewer_path=Path(td) / "miss",
                                  compilebench_path=Path(td) / "miss.json",
                                  probe_host=False)
            lb = snap["leaderboard"]
            self.assertEqual(lb["reasoning_bench"]["pass_at_1"], 0.75)
            self.assertEqual(lb["reasoning_bench"]["best_of_n_union_acc"], 0.92)
            self.assertEqual(lb["reasoning_bench"]["per_teacher"]["t1"]["acc"], 0.8)
            b4 = lb["prm_search"]["scaling"]["B=4"]
            self.assertEqual(b4["solve_rate_pct"], 80.0)
            self.assertEqual(b4["invariant_violations_committed"], 2)


def main() -> int:
    ap = argparse.ArgumentParser(description="Daily Immutable RSI Snapshotter")
    ap.add_argument("--capture", action="store_true")
    ap.add_argument("--date", type=str, default=None)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        suite = unittest.defaultTestLoader.loadTestsFromTestCase(DailyRsiSnapshotTests)
        return 0 if unittest.TextTestRunner(verbosity=2).run(suite).wasSuccessful() else 1
    if args.capture:
        snap = capture_and_write(out_dir=args.out_dir, date_str=args.date)
        print(json.dumps(snap, indent=2, sort_keys=True))
        return 0
    ap.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
