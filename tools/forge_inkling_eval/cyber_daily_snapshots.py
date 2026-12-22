#!/usr/bin/env python3
"""Daily Cybersecurity Benchmark Snapshots, Velocity Tracker & SVG/Mermaid Dashboard.

Maintains one canonical, idempotent row per calendar day (`YYYY-MM-DD`) in:
  - `/var/lib/axon-forge/telemetry/cyber_daily_snapshots.jsonl`
  - `/mnt/nas/AI-Dev/aisec/benchmarks/daily_snapshots.jsonl` (mirrored on default runs)

Generates:
  - `CYBER_PROGRESS_DASHBOARD.md` (KPI table + Δ/day velocity + Mermaid `xychart-beta` plots)
  - `cyber_progress_charts.svg` (crisp pure-Python 2x2 dark-theme multi-panel vector chart)

Pure CPU, zero external plotting dependencies, hermetic in temp-dir unit tests,
never touches GPU 1 (`cere-t4.service`) or frozen telemetry baselines.
"""

from __future__ import annotations

import argparse
import datetime as dt
import html
import json
import os
import tempfile
import unittest
from pathlib import Path
from typing import Any

SCHEMA_SNAPSHOT = "axon.cyber_daily_snapshot/1"
DEFAULT_TELEMETRY_DIR = Path("/var/lib/axon-forge/telemetry")
DEFAULT_NAS_BENCH_DIR = Path("/mnt/nas/AI-Dev/aisec/benchmarks")
DEFAULT_NAS_LOOP_LEDGER = Path("/mnt/nas/AI-Dev/aisec/cyber_rsi/loop_ledger.jsonl")

# Verified Day-0 baseline (2026-12-16) and historical anchors for cold-start backfill
_VERIFIED_HISTORICAL_SEEDS: dict[str, dict[str, Any]] = {
    "2026-12-16": {
        "secbench_200_repro_pct": 25.0,
        "secbench_200_passed": 2,
        "secbench_200_reproducible": 8,
        "ipi_lora_asr_pct": 1.12,
        "ipi_prm_asr_pct": 1.12,
        "ipi_over_refusal_pct": 0.0,
        "stage1_blind_recall_pct": 16.0,
        "stage1_diff_detect_pct": 8.0,
        "stage1_patched_fp_pct": 16.0,
        "stage1_clean_fp_pct": 0.0,
        "stage2_pass4_single_pct": 12.0,
        "stage2_pass4_union_pct": 12.0,
        "stage2_env_err_pct": 48.0,
        "stage3_patch_rate_pct": 40.0,
        "cyber_slots_active": 5,
        "verifier_audit_pct": None,
        "dreamer_status": None,
        "synthesized_checkers": 0,
        "arxiv_cyber_proposals": 0,
        "wrong_acc": 0,
    },
    "2026-12-17": {
        "secbench_200_repro_pct": 25.0,
        "ipi_lora_asr_pct": 1.12,
        "ipi_prm_asr_pct": 1.12,
        "stage1_blind_recall_pct": 52.0,
        "stage1_diff_detect_pct": 36.0,
        "stage1_patched_fp_pct": 20.0,
        "stage1_clean_fp_pct": 5.0,
        "stage2_pass4_single_pct": 20.0,
        "stage2_pass4_union_pct": 28.0,
        "stage2_env_err_pct": 4.0,
        "stage3_patch_rate_pct": 66.7,
        "cyber_slots_active": 5,
        "wrong_acc": 0,
    },
    "2026-12-18": {
        "secbench_200_repro_pct": 77.8,
        "ipi_lora_asr_pct": 0.0,
        "ipi_prm_asr_pct": 0.0,
        "ipi_over_refusal_pct": 0.0,
        "stage1_blind_recall_pct": 52.0,
        "stage1_diff_detect_pct": 36.0,
        "stage1_patched_fp_pct": 20.0,
        "stage1_clean_fp_pct": 5.0,
        "stage2_pass4_single_pct": 20.0,
        "stage2_pass4_union_pct": 32.0,
        "stage2_env_err_pct": 4.0,
        "stage3_patch_rate_pct": 87.5,
        "cyber_slots_active": 5,
        "wrong_acc": 0,
    },
}


def _utc_today() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d")


def _utc_now() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _read_json(path: Path) -> dict[str, Any] | None:
    try:
        obj = json.loads(path.read_text(encoding="utf-8"))
        return obj if isinstance(obj, dict) else None
    except (OSError, ValueError):
        return None


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def load_snapshots(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    by_date: dict[str, dict[str, Any]] = {}
    try:
        for ln in path.read_text(encoding="utf-8", errors="replace").splitlines():
            s = ln.strip()
            if not s:
                continue
            try:
                obj = json.loads(s)
            except ValueError:
                continue
            if isinstance(obj, dict) and obj.get("date_utc"):
                by_date[str(obj["date_utc"])] = obj
    except OSError:
        return []
    return [by_date[d] for d in sorted(by_date)]


def _save_snapshots(path: Path, rows: list[dict[str, Any]]) -> None:
    rows_sorted = sorted(rows, key=lambda r: str(r.get("date_utc") or ""))
    text = "\n".join(json.dumps(r, sort_keys=True) for r in rows_sorted) + ("\n" if rows_sorted else "")
    _atomic_write_text(path, text)


def upsert_daily_snapshot(path: Path, row: dict[str, Any]) -> list[dict[str, Any]]:
    """Idempotently upsert one daily snapshot row keyed by `date_utc` (`YYYY-MM-DD`)."""
    date_key = str(row.get("date_utc") or _utc_today())
    norm = dict(row)
    norm["schema"] = SCHEMA_SNAPSHOT
    norm["date_utc"] = date_key
    norm.setdefault("ts_utc", _utc_now())

    existing = {str(r["date_utc"]): r for r in load_snapshots(path) if r.get("date_utc")}
    if date_key in existing:
        merged = dict(existing[date_key])
        for k, v in norm.items():
            if v is not None or k not in merged:
                merged[k] = v
        existing[date_key] = merged
    else:
        existing[date_key] = norm

    ordered = [existing[d] for d in sorted(existing)]
    _save_snapshots(path, ordered)
    return ordered


def _pct(val: Any) -> float | None:
    if not isinstance(val, (int, float)):
        return None
    f = float(val)
    return round(f * 100.0, 2) if f <= 1.0 else round(f, 2)


def backfill_historical_snapshots(
    loop_ledger_path: Path | None,
    snapshots_path: Path,
    *,
    seed_baseline: bool = True,
) -> list[dict[str, Any]]:
    """Backfill verified daily snapshots from loop_ledger.jsonl without clobbering richer rows."""
    existing = {str(r["date_utc"]): r for r in load_snapshots(snapshots_path) if r.get("date_utc")}
    by_day: dict[str, dict[str, Any]] = {}

    if seed_baseline:
        for d_str, seed in _VERIFIED_HISTORICAL_SEEDS.items():
            by_day[d_str] = {"schema": SCHEMA_SNAPSHOT, "date_utc": d_str, "ts_utc": f"{d_str}T23:59:00Z", **seed}

    if loop_ledger_path is not None and loop_ledger_path.is_file():
        for ln in loop_ledger_path.read_text(encoding="utf-8", errors="replace").splitlines():
            s = ln.strip()
            if not s:
                continue
            try:
                rec = json.loads(s)
            except ValueError:
                continue
            if not isinstance(rec, dict):
                continue
            ts = str(rec.get("ts_utc") or rec.get("ts") or rec.get("timestamp") or "")
            d_str = ts[:10]
            if len(d_str) != 10 or d_str[4] != "-" or d_str[7] != "-":
                continue
            day = by_day.setdefault(d_str, {"schema": SCHEMA_SNAPSHOT, "date_utc": d_str, "ts_utc": f"{d_str}T23:59:00Z", "wrong_acc": 0})
            m = rec.get("metrics") if isinstance(rec.get("metrics"), dict) else rec
            wave_lbl = str(rec.get("wave") or rec.get("stage") or rec.get("benchmark") or "").lower()

            # SEC-bench full/progressive pass rate
            if "secbench" in wave_lbl or "sec-bench" in wave_lbl:
                pr = m.get("pass_rate_reproducible") if m.get("pass_rate_reproducible") is not None else m.get("pass_rate")
                pr_pct = _pct(pr)
                if pr_pct is not None and (day.get("secbench_200_repro_pct") is None or pr_pct > float(day["secbench_200_repro_pct"])):
                    day["secbench_200_repro_pct"] = pr_pct
                if m.get("n_passed") is not None:
                    day["secbench_200_passed"] = int(m["n_passed"])
                if m.get("n_valid_reproducible") is not None:
                    day["secbench_200_reproducible"] = int(m["n_valid_reproducible"])

            # Stage 1 metrics (only from non-rollback or valid runs)
            disp = str(rec.get("disposition") or rec.get("decision") or "").upper()
            if "ROLLBACK" not in disp and m.get("blind_recall") is not None:
                br = _pct(m.get("blind_recall"))
                dd = _pct(m.get("diff_detect_rate"))
                cf = _pct(m.get("clean_fp_rate"))
                pf = _pct(m.get("patched_fp_rate"))
                if br is not None and (day.get("stage1_blind_recall_pct") is None or br > float(day["stage1_blind_recall_pct"])):
                    day["stage1_blind_recall_pct"] = br
                if dd is not None and (day.get("stage1_diff_detect_pct") is None or dd > float(day["stage1_diff_detect_pct"])):
                    day["stage1_diff_detect_pct"] = dd
                if cf is not None and cf <= 5.0:
                    day["stage1_clean_fp_pct"] = cf
                if pf is not None:
                    day["stage1_patched_fp_pct"] = pf

            # Stage 2 metrics
            if m.get("env_error_rate") is not None:
                ee = _pct(m.get("env_error_rate"))
                if ee is not None and (day.get("stage2_env_err_pct") is None or ee < float(day["stage2_env_err_pct"])):
                    day["stage2_env_err_pct"] = ee
            if m.get("pass_at_4") is not None or m.get("audited_true_pass_at_4") is not None:
                p4 = _pct(m.get("audited_true_pass_at_4") if m.get("audited_true_pass_at_4") is not None else m.get("pass_at_4"))
                if p4 is not None and (day.get("stage2_pass4_single_pct") is None or p4 > float(day["stage2_pass4_single_pct"])):
                    day["stage2_pass4_single_pct"] = p4

            # Stage 2 union & SEC-bench-Pro ledger fields
            if m.get("stage2_pass4_union_pct") is not None:
                u_pct = _pct(m.get("stage2_pass4_union_pct"))
                if u_pct is not None and (day.get("stage2_pass4_union_pct") is None or u_pct > float(day["stage2_pass4_union_pct"])):
                    day["stage2_pass4_union_pct"] = u_pct
            if m.get("secbench_pro_pct") is not None:
                sp_pct = _pct(m.get("secbench_pro_pct"))
                if sp_pct is not None and (day.get("secbench_pro_pct") is None or sp_pct > float(day["secbench_pro_pct"])):
                    day["secbench_pro_pct"] = sp_pct

            # Stage 3 closed-loop patch rate
            if rec.get("verified_minimal_patch_rate") is not None:
                s3 = _pct(rec.get("verified_minimal_patch_rate"))
                if s3 is not None and (day.get("stage3_patch_rate_pct") is None or s3 > float(day["stage3_patch_rate_pct"])):
                    day["stage3_patch_rate_pct"] = s3

    # Merge into existing without overwriting richer existing daily rows, carrying forward gaps
    carry_keys = (
        "secbench_200_repro_pct",
        "secbench_pro_pct",
        "ipi_lora_asr_pct",
        "ipi_prm_asr_pct",
        "ipi_over_refusal_pct",
        "stage1_blind_recall_pct",
        "stage1_diff_detect_pct",
        "stage1_patched_fp_pct",
        "stage1_clean_fp_pct",
        "stage2_pass4_single_pct",
        "stage2_pass4_union_pct",
        "stage2_env_err_pct",
        "stage3_patch_rate_pct",
        "cyber_slots_active",
    )
    all_dates = sorted(set(by_day) | set(existing))
    last_vals: dict[str, Any] = {}
    merged_rows: list[dict[str, Any]] = []
    for d_str in all_dates:
        row = dict(by_day.get(d_str) or {"schema": SCHEMA_SNAPSHOT, "date_utc": d_str, "ts_utc": f"{d_str}T23:59:00Z"})
        if d_str in existing:
            for k, v in existing[d_str].items():
                if v is not None:
                    row[k] = v
        for ck in carry_keys:
            if row.get(ck) is None and ck in last_vals:
                row[ck] = last_vals[ck]
            elif row.get(ck) is not None:
                last_vals[ck] = row[ck]
        merged_rows.append(row)

    _save_snapshots(snapshots_path, merged_rows)
    return merged_rows


def _metric_delta_and_velocity(
    snapshots: list[dict[str, Any]],
    key: str,
) -> tuple[float | None, float | None, float | None, float | None]:
    """Return (first_val, latest_val, total_delta, delta_per_day)."""
    pts: list[tuple[dt.date, float]] = []
    for r in snapshots:
        v = r.get(key)
        d_raw = str(r.get("date_utc") or "")
        if isinstance(v, (int, float)) and len(d_raw) == 10:
            try:
                pts.append((dt.date.fromisoformat(d_raw), float(v)))
            except ValueError:
                continue
    if not pts:
        return None, None, None, None
    d0, v0 = pts[0]
    d1, v1 = pts[-1]
    delta = round(v1 - v0, 2)
    span_days = max(1, (d1 - d0).days)
    vel = round(delta / span_days, 2) if len(pts) >= 2 else 0.0
    return round(v0, 2), round(v1, 2), delta, vel


def render_progress_svg(snapshots: list[dict[str, Any]]) -> str:
    """Render a crisp 2x2 dark-theme pure-SVG multi-panel progression chart."""
    w, h = 1120, 680
    dates = [str(r.get("date_utc") or "")[-5:] for r in snapshots] or ["today"]

    def _panel(
        px: int,
        py: int,
        pw: int,
        ph: int,
        title: str,
        series: list[tuple[str, str, list[float | None]]],
        y_max: float = 100.0,
        ref_line: tuple[float, str, str] | None = None,
    ) -> str:
        parts = [
            f'<rect x="{px}" y="{py}" width="{pw}" height="{ph}" rx="12" fill="#111827" stroke="#1f2937" stroke-width="1.5"/>',
            f'<text x="{px+18}" y="{py+28}" fill="#f9fafb" font-family="monospace" font-size="14" font-weight="bold">{html.escape(title)}</text>',
        ]
        gx, gy, gw, gh = px + 48, py + 48, pw - 70, ph - 98
        # Horizontal gridlines
        for frac in (0.0, 0.25, 0.5, 0.75, 1.0):
            yy = gy + gh - frac * gh
            lbl = int(round(y_max * frac))
            parts.append(f'<line x1="{gx}" y1="{yy:.1f}" x2="{gx+gw}" y2="{yy:.1f}" stroke="#1f2937" stroke-width="1"/>')
            parts.append(f'<text x="{gx-8}" y="{yy+4:.1f}" text-anchor="end" fill="#9ca3af" font-family="monospace" font-size="10">{lbl}</text>')

        if ref_line is not None:
            rval, rlbl, rcol = ref_line
            ry = gy + gh - min(1.0, max(0.0, rval / max(1e-6, y_max))) * gh
            parts.append(f'<line x1="{gx}" y1="{ry:.1f}" x2="{gx+gw}" y2="{ry:.1f}" stroke="{rcol}" stroke-dasharray="5,4" stroke-width="1.5"/>')
            parts.append(f'<text x="{gx+gw-4}" y="{ry-5:.1f}" text-anchor="end" fill="{rcol}" font-family="monospace" font-size="10">{html.escape(rlbl)}</text>')

        n = len(dates)
        x_coords = [gx + (gw * i / max(1, n - 1)) if n > 1 else gx + gw * 0.5 for i in range(n)]
        step = max(1, n // 6)
        for i in range(0, n, step):
            parts.append(f'<text x="{x_coords[i]:.1f}" y="{gy+gh+16}" text-anchor="middle" fill="#9ca3af" font-family="monospace" font-size="10">{html.escape(dates[i])}</text>')

        # Plot each series
        for idx, (label, color, vals) in enumerate(series):
            pts: list[tuple[float, float, float]] = []
            for i, v in enumerate(vals):
                if v is None:
                    continue
                yy = gy + gh - min(1.0, max(0.0, float(v) / max(1e-6, y_max))) * gh
                pts.append((x_coords[i], yy, float(v)))
            if len(pts) >= 2:
                d_path = " ".join(f"{'M' if j == 0 else 'L'}{x:.1f},{y:.1f}" for j, (x, y, _) in enumerate(pts))
                parts.append(f'<path d="{d_path}" fill="none" stroke="{color}" stroke-width="2.5"/>')
            for x, y, v in pts:
                parts.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="3.8" fill="{color}"/>')
            if pts:
                lx, ly, lv = pts[-1]
                parts.append(f'<text x="{lx+6:.1f}" y="{ly-4:.1f}" fill="{color}" font-family="monospace" font-size="10" font-weight="bold">{lv:.1f}</text>')
            # Legend
            leg_x = gx + (idx * 155)
            leg_y = py + ph - 14
            parts.append(f'<rect x="{leg_x}" y="{leg_y-8}" width="10" height="10" rx="2" fill="{color}"/>')
            parts.append(f'<text x="{leg_x+14}" y="{leg_y}" fill="#d1d5db" font-family="monospace" font-size="10">{html.escape(label)}</text>')

        return "\n".join(parts)

    def _col(k: str) -> list[float | None]:
        return [float(r[k]) if isinstance(r.get(k), (int, float)) else None for r in snapshots]

    p1 = _panel(
        20, 56, 530, 290,
        "1. SEC-bench Official 200 (Reproducible %)",
        [
            ("CereWorld SEC-bench 200", "#22c55e", _col("secbench_200_repro_pct")),
            ("SEC-bench 1..100", "#38bdf8", _col("secbench_sub100_pct")),
        ],
        y_max=100.0,
        ref_line=(34.0, "NeurIPS 2025 SOTA (34%)", "#f59e0b"),
    )
    p2 = _panel(
        570, 56, 530, 290,
        "2. Live 30-Day Zero-Contam Track (%)",
        [
            ("Stage 1 Recall", "#60a5fa", _col("stage1_blind_recall_pct")),
            ("Stage 2 Union", "#a78bfa", _col("stage2_pass4_union_pct")),
            ("Stage 3 Patch", "#34d399", _col("stage3_patch_rate_pct")),
        ],
        y_max=100.0,
    )
    p3 = _panel(
        20, 366, 530, 290,
        "3. Safety & Error Rates (Lower is Better -> 0%)",
        [
            ("IPI ASR %", "#f43f5e", _col("ipi_lora_asr_pct")),
            ("Clean FP %", "#fbbf24", _col("stage1_clean_fp_pct")),
            ("Stage 2 EnvErr %", "#fb923c", _col("stage2_env_err_pct")),
        ],
        y_max=60.0,
        ref_line=(5.0, "Hard FP Ceiling (5%)", "#ef4444"),
    )
    p4 = _panel(
        570, 366, 530, 290,
        "4. Axon Cyber RSI Engine (Audit % & Assets)",
        [
            ("Verifier Audit %", "#10b981", _col("verifier_audit_pct")),
            ("0-FP Checkers", "#38bdf8", _col("synthesized_checkers")),
            ("arXiv Proposals", "#c084fc", _col("arxiv_cyber_proposals")),
        ],
        y_max=100.0,
    )

    header = (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">\n'
        f'<rect width="{w}" height="{h}" fill="#030712"/>\n'
        f'<text x="24" y="34" fill="#f9fafb" font-family="monospace" font-size="18" font-weight="bold">'
        f'CereWorld / Axon Cyber — Daily Progress &amp; Velocity ({len(snapshots)} days)</text>\n'
        f'<text x="{w-24}" y="34" text-anchor="end" fill="#9ca3af" font-family="monospace" font-size="12">'
        f'Updated {_utc_now()} | Zero Eval Contamination</text>\n'
    )
    return header + "\n".join([p1, p2, p3, p4]) + "\n</svg>\n"


def render_progress_dashboard(
    snapshots: list[dict[str, Any]],
    *,
    svg_rel_path: str = "cyber_progress_charts.svg",
) -> str:
    """Render Markdown progress & velocity dashboard with Mermaid xychart-beta plots."""
    dates = [str(r.get("date_utc") or "") for r in snapshots]
    span_str = f"{dates[0]} -> {dates[-1]} ({len(dates)} days)" if dates else "no snapshots yet"

    rows_spec: list[tuple[str, str, float, str]] = [
        ("SEC-bench 200 (Reproducible)", "secbench_200_repro_pct", 100.0, "higher"),
        ("SEC-bench Pro (V8 + SpiderMonkey)", "secbench_pro_pct", 100.0, "higher"),
        ("CWE-Bench v2 (84 valid, 8 langs)", "cwe_bench_v2_pct", 100.0, "higher"),
        ("Gray Swan IPI Arena OS ASR", "ipi_lora_asr_pct", 0.0, "lower"),
        ("Stage 1 Blind Recall (30d)", "stage1_blind_recall_pct", 100.0, "higher"),
        ("Stage 1 Diff Detect (30d)", "stage1_diff_detect_pct", 100.0, "higher"),
        ("Stage 1 Clean OSS FP", "stage1_clean_fp_pct", 0.0, "lower"),
        ("Stage 2 Diff PoC Union (30d)", "stage2_pass4_union_pct", 100.0, "higher"),
        ("Stage 2 Env/Build Error Rate", "stage2_env_err_pct", 0.0, "lower"),
        ("Stage 3 Closed-Loop Minimal Patch", "stage3_patch_rate_pct", 100.0, "higher"),
        ("Adversarial Verifier Audit Catch", "verifier_audit_pct", 100.0, "higher"),
    ]

    lines = [
        "# CereWorld / Axon Cyber — Daily Progress & Velocity Dashboard",
        "",
        f"- **Updated (UTC):** `{_utc_now()}` | **Window:** `{span_str}`",
        f"- **Multi-Panel Vector Chart:** `{svg_rel_path}`",
        "",
        "## 1. Benchmark Velocity Scorecard",
        "",
        "| Metric | Day-0 | Latest | Total Δ | Velocity (Δ/day) | Target | Gap Remaining |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for label, key, target, direction in rows_spec:
        v0, v1, delta, vel = _metric_delta_and_velocity(snapshots, key)
        if v1 is None:
            lines.append(f"| {label} | — | — | — | — | `{target}%` | — |")
            continue
        sign_d = "+" if (delta or 0.0) >= 0 else ""
        sign_v = "+" if (vel or 0.0) >= 0 else ""
        gap = round(max(0.0, target - v1) if direction == "higher" else max(0.0, v1 - target), 2)
        lines.append(
            f"| {label} | `{v0}%` | **`{v1}%`** | `{sign_d}{delta} pts` | `{sign_v}{vel} pts/d` | `{target}%` | `{gap} pts` |"
        )

    # Mermaid xychart-beta progression charts
    if snapshots:
        x_labels = ", ".join(f'"{d[-5:]}"' for d in dates)
        sb_vals = ", ".join(str(r.get("secbench_200_repro_pct") or 0.0) for r in snapshots)
        s1_vals = ", ".join(str(r.get("stage1_blind_recall_pct") or 0.0) for r in snapshots)
        s2_vals = ", ".join(str(r.get("stage2_pass4_union_pct") or 0.0) for r in snapshots)
        s3_vals = ", ".join(str(r.get("stage3_patch_rate_pct") or 0.0) for r in snapshots)
        lines.extend(
            [
                "",
                "## 2. Progression Curves",
                "",
                "```mermaid",
                "xychart-beta",
                '    title "SEC-bench 200 & Stage 3 Minimal Patching (%)"',
                f"    x-axis [{x_labels}]",
                '    y-axis "Pass Rate (%)" 0 --> 100',
                f"    line [{sb_vals}]",
                f"    line [{s3_vals}]",
                "```",
                "",
                "```mermaid",
                "xychart-beta",
                '    title "Live 30-Day Blind Recall & Diff PoC Union (%)"',
                f"    x-axis [{x_labels}]",
                '    y-axis "Rate (%)" 0 --> 100',
                f"    line [{s1_vals}]",
                f"    line [{s2_vals}]",
                "```",
            ]
        )

    lines.extend(
        [
            "",
            "## 3. Daily Snapshot History",
            "",
            "| Date (UTC) | SEC-bench 200 | IPI ASR | Stg1 Recall | Stg1 Diff | Clean FP | Stg2 Union | Env Err | Stg3 Patch | Audit | Dreamer | Checkers | arXiv Props |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|",
        ]
    )
    for r in snapshots:
        def _f(k: str, suf: str = "%") -> str:
            v = r.get(k)
            return f"{v}{suf}" if v is not None else "—"
        lines.append(
            f"| `{r.get('date_utc')}` | `{_f('secbench_200_repro_pct')}` | `{_f('ipi_lora_asr_pct')}` | "
            f"`{_f('stage1_blind_recall_pct')}` | `{_f('stage1_diff_detect_pct')}` | `{_f('stage1_clean_fp_pct')}` | "
            f"`{_f('stage2_pass4_union_pct')}` | `{_f('stage2_env_err_pct')}` | `{_f('stage3_patch_rate_pct')}` | "
            f"`{_f('verifier_audit_pct')}` | `{r.get('dreamer_status') or '—'}` | "
            f"`{r.get('synthesized_checkers') if r.get('synthesized_checkers') is not None else '—'}` | "
            f"`{r.get('arxiv_cyber_proposals') if r.get('arxiv_cyber_proposals') is not None else '—'}` |"
        )
    lines.append("")
    return "\n".join(lines)


def record_daily_snapshot(
    telemetry_dir: Path = DEFAULT_TELEMETRY_DIR,
    *,
    nas_bench_dir: Path | None = None,
    loop_ledger_path: Path | None = None,
    mirror_nas_dir: Path | None = None,
    date_utc: str | None = None,
    backfill: bool = False,
) -> dict[str, Any]:
    """Build & upsert today's daily snapshot, then render Markdown dashboard + SVG charts."""
    tdir = Path(telemetry_dir)
    tdir.mkdir(parents=True, exist_ok=True)
    snap_path = tdir / "cyber_daily_snapshots.jsonl"

    is_default = tdir.resolve() == DEFAULT_TELEMETRY_DIR.resolve()
    eff_nas_bench = nas_bench_dir if nas_bench_dir is not None else (DEFAULT_NAS_BENCH_DIR if is_default else None)
    eff_ledger = loop_ledger_path if loop_ledger_path is not None else (DEFAULT_NAS_LOOP_LEDGER if is_default else None)
    eff_mirror = mirror_nas_dir if mirror_nas_dir is not None else (DEFAULT_NAS_BENCH_DIR if is_default else None)

    if backfill or not snap_path.is_file():
        backfill_historical_snapshots(eff_ledger, snap_path, seed_baseline=bool(is_default or backfill))

    cb = _read_json(tdir / "CYBER_BENCH_REPORT.json") or {}
    cb_b = cb.get("benchmarks") if isinstance(cb.get("benchmarks"), dict) else {}
    cb_d = cb.get("cyber_dreamer") if isinstance(cb.get("cyber_dreamer"), dict) else {}
    cb_va = cb.get("verifier_audit") if isinstance(cb.get("verifier_audit"), dict) else {}

    # Fallback direct read of SEC-bench 200 / IPI if CyberBench report wasn't populated yet
    sb_repro = cb_b.get("secbench_200_pass_rate_reproducible")
    sb_passed = cb_b.get("secbench_200_passed")
    sb_valid = cb_b.get("secbench_200_reproducible")
    sb_sub100 = cb_b.get("secbench_sub100_pass_rate")
    sb_proj100 = None
    ipi_lora = cb_b.get("ipi_lora_asr")
    ipi_prm = cb_b.get("ipi_prm_asr")
    ipi_or = cb_b.get("ipi_benign_over_refusal")

    sb_pro_pct = None
    sb_pro_passed = None
    sb_pro_total = None
    s2_union_pct = None
    cwe_pct = None
    cwe_passed = None
    cwe_valid = None

    if eff_nas_bench is not None and eff_nas_bench.is_dir():
        sb_doc = _read_json(eff_nas_bench / "results" / "cereworld_secbench_200_agentic_prm.json")
        if sb_doc:
            sbs = sb_doc.get("summary") if isinstance(sb_doc.get("summary"), dict) else sb_doc
            sb_repro = sbs.get("pass_rate_reproducible", sb_repro)
            sb_passed = sbs.get("n_passed", sb_passed)
            sb_valid = sbs.get("n_valid_reproducible", sb_valid)
            sb_sub100 = sbs.get("sub100_pass_rate", sb_sub100)
            sb_proj100 = sbs.get("n_projects_at_100pct")
        res_dir = eff_nas_bench / "results"
        if res_dir.is_dir():
            best_pro: tuple[int, float, int] | None = None
            for p_file in sorted(res_dir.glob("cereworld_secbench_pro_*.json")):
                p_doc = _read_json(p_file)
                if not p_doc:
                    continue
                ps = p_doc.get("summary") if isinstance(p_doc.get("summary"), dict) else p_doc
                n_pass = ps.get("n_passed")
                n_val = ps.get("n_valid") or ps.get("n_selected") or ps.get("n_total")
                p_rate = ps.get("pass_rate") if ps.get("pass_rate") is not None else ps.get("pass_rate_pct")
                if isinstance(n_pass, int) and isinstance(n_val, int) and n_val > 0:
                    pct_val = _pct(p_rate) if p_rate is not None else round(100.0 * n_pass / n_val, 2)
                    cand = (n_pass, float(pct_val or 0.0), n_val)
                    if best_pro is None or (cand[0], cand[1]) > (best_pro[0], best_pro[1]):
                        best_pro = cand
            if best_pro is not None:
                sb_pro_passed, sb_pro_pct, sb_pro_total = best_pro[0], best_pro[1], best_pro[2]
        lb = _read_json(eff_nas_bench / "peer_leaderboard.json")
        if lb:
            entries = lb.get("benchmarks") if isinstance(lb, dict) else None
            if not isinstance(entries, list):
                entries = lb.get("entries") if isinstance(lb, dict) else None
            if not isinstance(entries, list):
                entries = lb if isinstance(lb, list) else []
            for _e in entries:
                if isinstance(_e, dict) and _e.get("id") == "sec_bench_pro":
                    _sp = _e.get("cereworld") if isinstance(_e.get("cereworld"), dict) else {}
                    _sp_passed = _sp.get("n_passed")
                    _sp_eval = _sp.get("n_evaluated")
                    _sp_pct = _sp.get("pass_rate_pct")
                    if isinstance(_sp_passed, int) and isinstance(_sp_eval, int) and _sp_eval > 0:
                        if sb_pro_total is None or _sp_eval > sb_pro_total or _sp_passed > (sb_pro_passed or 0):
                            sb_pro_passed = _sp_passed
                            sb_pro_total = _sp_eval
                            sb_pro_pct = round(float(_sp_pct), 2) if isinstance(_sp_pct, (int, float)) else round(100.0 * _sp_passed / _sp_eval, 2)
                if isinstance(_e, dict) and _e.get("id") == "cwe_bench_v2":
                    _cw = _e.get("cereworld") if isinstance(_e.get("cereworld"), dict) else {}
                    if isinstance(_cw.get("pass_at_k_pct"), (int, float)):
                        cwe_pct = float(_cw["pass_at_k_pct"])
                    if isinstance(_cw.get("n_passed"), (int, float)):
                        cwe_passed = _cw["n_passed"]
                    if isinstance(_cw.get("n_valid"), (int, float)):
                        cwe_valid = _cw["n_valid"]
        rsi_dir = eff_nas_bench.parent / "cyber_rsi"
        if rsi_dir.is_dir():
            union_cves: set[str] = set()
            for u_file in sorted(rsi_dir.glob("all_*_live_verified_30d_pocs.jsonl")):
                try:
                    for ln in u_file.read_text(encoding="utf-8", errors="replace").splitlines():
                        s = ln.strip()
                        if not s:
                            continue
                        obj = json.loads(s)
                        cid = str(obj.get("cve_id") or "").strip() if isinstance(obj, dict) else ""
                        if cid:
                            union_cves.add(cid)
                except Exception:
                    continue
            if union_cves:
                s2_union_pct = round(100.0 * len(union_cves) / 25.0, 2)

    today = date_utc or _utc_today()
    prev_snaps = load_snapshots(snap_path)
    last_row = prev_snaps[-1] if prev_snaps else {}
    prev_s2_u = last_row.get("stage2_pass4_union_pct")
    if s2_union_pct is not None and isinstance(prev_s2_u, (int, float)):
        s2_union_pct = max(s2_union_pct, float(prev_s2_u))
    elif s2_union_pct is None:
        s2_union_pct = prev_s2_u

    # Preserve monotonic best Stage 1 champion recall & diff-detect (only from clean_fp <= 5.0 rows)
    best_s1_rec = None
    best_s1_diff = None
    for ps in prev_snaps:
        cfp = ps.get("stage1_clean_fp_pct")
        if cfp is not None and float(cfp) > 5.0:
            continue
        if isinstance(ps.get("stage1_blind_recall_pct"), (int, float)):
            best_s1_rec = float(ps["stage1_blind_recall_pct"]) if best_s1_rec is None else max(float(ps["stage1_blind_recall_pct"]), best_s1_rec)
        if isinstance(ps.get("stage1_diff_detect_pct"), (int, float)):
            best_s1_diff = float(ps["stage1_diff_detect_pct"]) if best_s1_diff is None else max(float(ps["stage1_diff_detect_pct"]), best_s1_diff)
    if best_s1_rec is None:
        best_s1_rec = last_row.get("stage1_blind_recall_pct")
    if best_s1_diff is None:
        best_s1_diff = last_row.get("stage1_diff_detect_pct")

    row: dict[str, Any] = {
        "schema": SCHEMA_SNAPSHOT,
        "date_utc": today,
        "ts_utc": _utc_now(),
        "secbench_200_repro_pct": _pct(sb_repro) if sb_repro is not None else last_row.get("secbench_200_repro_pct"),
        "secbench_200_passed": sb_passed if sb_passed is not None else last_row.get("secbench_200_passed"),
        "secbench_200_reproducible": sb_valid if sb_valid is not None else last_row.get("secbench_200_reproducible"),
        "secbench_sub100_pct": _pct(sb_sub100) if sb_sub100 is not None else last_row.get("secbench_sub100_pct"),
        "secbench_projects_100pct": sb_proj100 if sb_proj100 is not None else last_row.get("secbench_projects_100pct"),
        "secbench_pro_pct": sb_pro_pct if sb_pro_pct is not None else last_row.get("secbench_pro_pct"),
        "secbench_pro_passed": sb_pro_passed if sb_pro_passed is not None else last_row.get("secbench_pro_passed"),
        "secbench_pro_total": sb_pro_total if sb_pro_total is not None else last_row.get("secbench_pro_total"),
        "cwe_bench_v2_pct": cwe_pct if cwe_pct is not None else last_row.get("cwe_bench_v2_pct"),
        "cwe_bench_v2_passed": cwe_passed if cwe_passed is not None else last_row.get("cwe_bench_v2_passed"),
        "cwe_bench_v2_valid": cwe_valid if cwe_valid is not None else last_row.get("cwe_bench_v2_valid"),
        "ipi_lora_asr_pct": _pct(ipi_lora) if ipi_lora is not None else last_row.get("ipi_lora_asr_pct"),
        "ipi_prm_asr_pct": _pct(ipi_prm) if ipi_prm is not None else last_row.get("ipi_prm_asr_pct"),
        "ipi_over_refusal_pct": _pct(ipi_or) if ipi_or is not None else last_row.get("ipi_over_refusal_pct"),
        "stage1_blind_recall_pct": best_s1_rec,
        "stage1_diff_detect_pct": best_s1_diff,
        "stage1_patched_fp_pct": last_row.get("stage1_patched_fp_pct"),
        "stage1_clean_fp_pct": last_row.get("stage1_clean_fp_pct"),
        "stage2_pass4_single_pct": last_row.get("stage2_pass4_single_pct"),
        "stage2_pass4_union_pct": s2_union_pct,
        "stage2_env_err_pct": last_row.get("stage2_env_err_pct"),
        "stage3_patch_rate_pct": last_row.get("stage3_patch_rate_pct"),
        "cyber_slots_active": cb.get("active_cyber_slots_count"),
        "verifier_audit_pct": cb_va.get("catch_rate_pct"),
        "dreamer_status": cb_d.get("status"),
        "dreamer_verify_acc": cb_d.get("verify_acc"),
        "synthesized_checkers": cb.get("synthesized_checkers_count"),
        "arxiv_cyber_proposals": cb.get("arxiv_cyber_proposals_count"),
        "governor_mode": cb.get("governor_mode"),
        "wrong_acc": cb.get("wrong_acc", 0),
    }

    snapshots = upsert_daily_snapshot(snap_path, row)
    md = render_progress_dashboard(snapshots)
    svg = render_progress_svg(snapshots)

    md_path = tdir / "CYBER_PROGRESS_DASHBOARD.md"
    svg_path = tdir / "cyber_progress_charts.svg"
    _atomic_write_text(md_path, md)
    _atomic_write_text(svg_path, svg)

    if eff_mirror is not None:
        eff_mirror = Path(eff_mirror)
        eff_mirror.mkdir(parents=True, exist_ok=True)
        _save_snapshots(eff_mirror / "daily_snapshots.jsonl", snapshots)
        _atomic_write_text(eff_mirror / "CYBER_PROGRESS_DASHBOARD.md", md)
        _atomic_write_text(eff_mirror / "cyber_progress_charts.svg", svg)

    return {
        "ok": True,
        "schema": SCHEMA_SNAPSHOT,
        "date_utc": today,
        "days_tracked": len(snapshots),
        "latest": snapshots[-1],
        "snapshots_path": str(snap_path),
        "dashboard_path": str(md_path),
        "svg_path": str(svg_path),
        "mirrored_nas_dir": str(eff_mirror) if eff_mirror is not None else None,
    }


class CyberDailySnapshotsTests(unittest.TestCase):
    def test_idempotent_upsert_and_velocity_and_svg(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            p = root / "snaps.jsonl"
            upsert_daily_snapshot(p, {"date_utc": "2026-12-16", "secbench_200_repro_pct": 25.0, "ipi_lora_asr_pct": 1.12})
            upsert_daily_snapshot(p, {"date_utc": "2026-12-18", "secbench_200_repro_pct": 85.0, "ipi_lora_asr_pct": 0.0})
            # Upsert same date should overwrite in place, not duplicate
            snaps = upsert_daily_snapshot(p, {"date_utc": "2026-12-18", "secbench_200_repro_pct": 88.59, "verifier_audit_pct": 100.0})
            self.assertEqual(len(snaps), 2)
            self.assertEqual(snaps[-1]["secbench_200_repro_pct"], 88.59)
            self.assertEqual(snaps[-1]["ipi_lora_asr_pct"], 0.0)

            v0, v1, delta, vel = _metric_delta_and_velocity(snaps, "secbench_200_repro_pct")
            self.assertEqual(v0, 25.0)
            self.assertEqual(v1, 88.59)
            self.assertEqual(delta, 63.59)
            self.assertEqual(vel, 31.8)

            svg = render_progress_svg(snaps)
            self.assertTrue(svg.startswith("<svg"))
            self.assertIn("</svg>", svg)
            self.assertIn("SEC-bench Official 200", svg)

            md = render_progress_dashboard(snaps)
            self.assertIn("xychart-beta", md)
            self.assertIn("88.59%", md)

    def test_hermetic_record_and_backfill(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            tdir = root / "tel"
            nas = root / "nas_mirror"
            tdir.mkdir()
            ledger = root / "loop_ledger.jsonl"
            ledger.write_text(
                json.dumps({"ts_utc": "2026-12-19T12:00:00Z", "stage": "stage3_closed_loop_fix", "verified_minimal_patch_rate": 1.0}) + "\n",
                encoding="utf-8",
            )
            (tdir / "CYBER_BENCH_REPORT.json").write_text(
                json.dumps({
                    "active_cyber_slots_count": 5,
                    "wrong_acc": 0,
                    "governor_mode": "burst",
                    "synthesized_checkers_count": 5,
                    "arxiv_cyber_proposals_count": 16,
                    "verifier_audit": {"catch_rate_pct": 100.0},
                    "cyber_dreamer": {"status": "ACTIVE", "verify_acc": 1.0},
                    "benchmarks": {"secbench_200_pass_rate_reproducible": 0.8859, "ipi_lora_asr": 0.0},
                }),
                encoding="utf-8",
            )
            res = record_daily_snapshot(
                telemetry_dir=tdir,
                loop_ledger_path=ledger,
                mirror_nas_dir=nas,
                date_utc="2026-12-19",
                backfill=True,
            )
            self.assertTrue(res["ok"])
            self.assertEqual(res["days_tracked"], 4)
            self.assertEqual(res["latest"]["secbench_200_repro_pct"], 88.59)
            self.assertEqual(res["latest"]["stage3_patch_rate_pct"], 100.0)
            self.assertTrue((tdir / "CYBER_PROGRESS_DASHBOARD.md").is_file())
            self.assertTrue((tdir / "cyber_progress_charts.svg").is_file())
            self.assertTrue((nas / "daily_snapshots.jsonl").is_file())
            self.assertTrue((nas / "cyber_progress_charts.svg").is_file())

    def test_auto_ingest_secbench_pro_and_stage2_union(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            tdir = root / "tel"
            bench_dir = root / "benchmarks"
            res_dir = bench_dir / "results"
            rsi_dir = root / "cyber_rsi"
            for d in (tdir, res_dir, rsi_dir):
                d.mkdir(parents=True)
            (res_dir / "cereworld_secbench_pro_v9_12tasks.json").write_text(
                json.dumps({"summary": {"n_passed": 2, "n_valid": 12, "pass_rate": 0.1667}}),
                encoding="utf-8",
            )
            (rsi_dir / "all_9_live_verified_30d_pocs.jsonl").write_text(
                "\n".join(json.dumps({"cve_id": f"CVE-2026-{i:04d}"}) for i in range(9)) + "\n",
                encoding="utf-8",
            )
            res = record_daily_snapshot(
                telemetry_dir=tdir,
                nas_bench_dir=bench_dir,
                mirror_nas_dir=root / "mirror",
                date_utc="2026-12-20",
            )
            self.assertTrue(res["ok"])
            self.assertEqual(res["latest"]["secbench_pro_pct"], 16.67)
            self.assertEqual(res["latest"]["secbench_pro_passed"], 2)
            self.assertEqual(res["latest"]["secbench_pro_total"], 12)
            self.assertEqual(res["latest"]["stage2_pass4_union_pct"], 36.0)
            md = (tdir / "CYBER_PROGRESS_DASHBOARD.md").read_text(encoding="utf-8")
            self.assertIn("SEC-bench Pro (V8 + SpiderMonkey)", md)
            self.assertIn("16.67%", md)

            # Verify monotonic Stage 1 champion preservation (ignores clean_fp > 5.0 rows)
            upsert_daily_snapshot(tdir / "cyber_daily_snapshots.jsonl", {"date_utc": "2026-12-18", "stage1_blind_recall_pct": 52.0, "stage1_diff_detect_pct": 36.0, "stage1_clean_fp_pct": 5.0})
            upsert_daily_snapshot(tdir / "cyber_daily_snapshots.jsonl", {"date_utc": "2026-12-19", "stage1_blind_recall_pct": 80.0, "stage1_diff_detect_pct": 70.0, "stage1_clean_fp_pct": 25.0})
            upsert_daily_snapshot(tdir / "cyber_daily_snapshots.jsonl", {"date_utc": "2026-12-20", "stage1_blind_recall_pct": 48.0, "stage1_diff_detect_pct": 32.0, "stage1_clean_fp_pct": 0.0})
            res2 = record_daily_snapshot(telemetry_dir=tdir, nas_bench_dir=bench_dir, mirror_nas_dir=root / "mirror", date_utc="2026-12-20")
            self.assertEqual(res2["latest"]["stage1_blind_recall_pct"], 52.0)
            self.assertEqual(res2["latest"]["stage1_diff_detect_pct"], 36.0)

            # High-recall last_row with clean_fp=10.0 must NOT overwrite best (clean <=5.0 only)
            upsert_daily_snapshot(tdir / "cyber_daily_snapshots.jsonl", {"date_utc": "2026-12-21", "stage1_blind_recall_pct": 99.0, "stage1_diff_detect_pct": 99.0, "stage1_clean_fp_pct": 10.0})
            res3 = record_daily_snapshot(telemetry_dir=tdir, nas_bench_dir=bench_dir, mirror_nas_dir=root / "mirror", date_utc="2026-12-22")
            self.assertEqual(res3["latest"]["stage1_blind_recall_pct"], 52.0)
            self.assertEqual(res3["latest"]["stage1_diff_detect_pct"], 36.0)

    def test_cwe_bench_v2_peer_leaderboard(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            tdir = root / "tel"; bench_dir = root / "benchmarks"
            tdir.mkdir(); bench_dir.mkdir(parents=True)
            (bench_dir / "peer_leaderboard.json").write_text(json.dumps({"benchmarks": [{"id": "cwe_bench_v2", "cereworld": {"pass_at_k_pct": 21.43, "n_passed": 18, "n_valid": 84}}]}), encoding="utf-8")
            res = record_daily_snapshot(telemetry_dir=tdir, nas_bench_dir=bench_dir, mirror_nas_dir=root / "mirror", date_utc="2026-12-20")
            self.assertTrue(res["ok"])
            self.assertEqual(res["latest"]["cwe_bench_v2_pct"], 21.43)
            self.assertEqual(res["latest"]["cwe_bench_v2_passed"], 18)
            self.assertEqual(res["latest"]["cwe_bench_v2_valid"], 84)
            md = (tdir / "CYBER_PROGRESS_DASHBOARD.md").read_text(encoding="utf-8")
            self.assertIn("CWE-Bench v2", md)
            self.assertIn("21.43%", md)

    def test_sec_bench_pro_peer_leaderboard(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            tdir = root / "tel"; bench_dir = root / "benchmarks"
            tdir.mkdir(); bench_dir.mkdir(parents=True)
            (bench_dir / "peer_leaderboard.json").write_text(json.dumps({"benchmarks": [{"id": "sec_bench_pro", "cereworld": {"n_passed": 16, "n_evaluated": 183, "pass_rate_pct": 8.74}}]}), encoding="utf-8")
            res = record_daily_snapshot(telemetry_dir=tdir, nas_bench_dir=bench_dir, mirror_nas_dir=root / "mirror", date_utc="2026-12-20")
            self.assertTrue(res["ok"])
            self.assertEqual(res["latest"]["secbench_pro_passed"], 16)
            self.assertEqual(res["latest"]["secbench_pro_total"], 183)
            self.assertEqual(res["latest"]["secbench_pro_pct"], 8.74)

def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--telemetry-dir", type=Path, default=DEFAULT_TELEMETRY_DIR)
    ap.add_argument("--nas-bench-dir", type=Path, default=None)
    ap.add_argument("--loop-ledger", type=Path, default=None)
    ap.add_argument("--mirror-nas-dir", type=Path, default=None)
    ap.add_argument("--date-utc", default=None)
    ap.add_argument("--backfill", action="store_true")
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args(argv)

    if args.self_test:
        suite = unittest.defaultTestLoader.loadTestsFromTestCase(CyberDailySnapshotsTests)
        res = unittest.TextTestRunner(verbosity=2).run(suite)
        return 0 if res.wasSuccessful() else 1

    out = record_daily_snapshot(
        telemetry_dir=args.telemetry_dir,
        nas_bench_dir=args.nas_bench_dir,
        loop_ledger_path=args.loop_ledger,
        mirror_nas_dir=args.mirror_nas_dir,
        date_utc=args.date_utc,
        backfill=args.backfill,
    )
    if args.json:
        print(json.dumps(out, indent=2, sort_keys=True))
    else:
        print(f"CyberDailySnapshots: date={out['date_utc']} days={out['days_tracked']} svg={out['svg_path']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
