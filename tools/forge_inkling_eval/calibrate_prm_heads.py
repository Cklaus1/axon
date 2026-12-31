#!/usr/bin/env python3
"""Calibrated Logistic/Platt Process-Reward-Model (PRM) Heads for Dual Review & MiCode Runner.

Pure Python 3 stdlib (zero external dependencies). Fits L2-regularized logistic
regression heads on temporal 80/20 splits of live ground-truth telemetry receipts:

  - Head A (`dual_review_prm`):
      Predicts `neon_verdict == "APPROVE"` from hard verification + static + local
      reviewer + smallmodel latent features, fixing the uncalibrated smallmodel veto
      (`AUC ~0.56, ECE ~0.33`).
  - Head B (`micode_process_prm`):
      Predicts `local_resolved == True` from task class, domain difficulty, raw
      prescreen prob, strategy arm, and execution dynamics, plus per-domain empirical
      escalation priors.

Writes `/var/lib/axon-forge/telemetry/prm_calibrated_heads.json` atomically (refusing
any frozen baseline path).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import tempfile
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional, Sequence

SCHEMA = "axon.prm_calibrated_heads/1"
DEFAULT_DUAL_REVIEW_HISTORY = Path("/var/lib/axon-forge/telemetry/dual_review_history.jsonl")
DEFAULT_MICODE_RECEIPTS = Path("/var/lib/axon-forge/telemetry/micode_first_receipts.jsonl")
DEFAULT_OUT_JSON = Path("/var/lib/axon-forge/telemetry/prm_calibrated_heads.json")

FROZEN_BASELINES: frozenset[str] = frozenset({
    "axon_tools_perf_baseline.json",
    "trainbench_baseline.json",
    "trainbench_track_b_baseline.json",
})

HARD_DOMAINS: frozenset[str] = frozenset({
    "security",
    "axon_proof_engine",
    "graphics",
    "omniworld",
    "compiler",
    "compiler_x86_64",
    "systems",
    "rust_simd",
    "rust_tui",
})

DUAL_REVIEW_FEATURES: tuple[str, ...] = (
    "bias",
    "static_ok",
    "verify_ok",
    "local_raw_approve",
    "smallmodel_p_approve",
    "log1p_diff_bytes_scaled",
    "large_diff_abstained",
)

MICODE_PROCESS_FEATURES: tuple[str, ...] = (
    "bias",
    "is_greenfield",
    "is_hard_domain",
    "raw_prescreen_prob",
    "is_orch_hybrid",
    "log1p_latency_s_scaled",
)


def _assert_not_frozen(path: Path) -> None:
    if path.name in FROZEN_BASELINES:
        raise ValueError(f"Refusing to write frozen baseline artifact: {path}")


def _sigmoid(z: float) -> float:
    if z >= 35.0:
        return 1.0 - 1e-15
    if z <= -35.0:
        return 1e-15
    return 1.0 / (1.0 + math.exp(-z))


def fit_logistic_l2(
    xs: Sequence[Sequence[float]],
    ys: Sequence[int],
    *,
    lr: float = 0.5,
    l2: float = 1e-3,
    steps: int = 800,
) -> list[float]:
    """Deterministic L2-regularized logistic regression (does not penalize bias w[0])."""
    if not xs:
        return []
    d = len(xs[0])
    n = len(xs)
    w = [0.0] * d
    for step in range(steps):
        grad = [0.0] * d
        for x, y in zip(xs, ys):
            z = sum(wj * xj for wj, xj in zip(w, x))
            err = _sigmoid(z) - float(y)
            for j in range(d):
                grad[j] += err * x[j]
        step_lr = lr / (1.0 + 0.002 * step)
        inv_n = 1.0 / float(n)
        for j in range(d):
            reg = (l2 * w[j]) if j > 0 else 0.0
            w[j] -= step_lr * (grad[j] * inv_n + reg)
    return [round(val, 6) for val in w]


def predict_proba(weights: Sequence[float], features: Sequence[float]) -> float:
    if not weights or len(weights) != len(features):
        return 0.5
    z = sum(float(wj) * float(xj) for wj, xj in zip(weights, features))
    return _sigmoid(z)


def compute_roc_auc(probs: Sequence[float], labels: Sequence[int]) -> float:
    """Exact Mann-Whitney U ROC-AUC with average tie handling."""
    pairs = sorted(zip(probs, labels), key=lambda t: t[0])
    n_pos = sum(1 for y in labels if y == 1)
    n_neg = len(labels) - n_pos
    if n_pos == 0 or n_neg == 0:
        return 0.5
    rank_sum_pos = 0.0
    i = 0
    n = len(pairs)
    while i < n:
        j = i + 1
        while j < n and pairs[j][0] == pairs[i][0]:
            j += 1
        avg_rank = 0.5 * ((i + 1) + j)
        pos_in_tie = sum(1 for k in range(i, j) if pairs[k][1] == 1)
        rank_sum_pos += pos_in_tie * avg_rank
        i = j
    u = rank_sum_pos - (n_pos * (n_pos + 1)) / 2.0
    return round(u / float(n_pos * n_neg), 4)


def compute_ece(probs: Sequence[float], labels: Sequence[int], n_bins: int = 10) -> float:
    n = len(probs)
    if n == 0:
        return 0.0
    bins: list[list[tuple[float, int]]] = [[] for _ in range(n_bins)]
    for p, y in zip(probs, labels):
        idx = min(n_bins - 1, max(0, int(p * n_bins)))
        bins[idx].append((p, y))
    ece = 0.0
    for b in bins:
        if not b:
            continue
        avg_p = sum(x[0] for x in b) / len(b)
        avg_y = sum(x[1] for x in b) / len(b)
        ece += (len(b) / float(n)) * abs(avg_p - avg_y)
    return round(ece, 4)


def evaluate_predictions(probs: Sequence[float], labels: Sequence[int], threshold: float = 0.5) -> dict[str, Any]:
    n = len(labels)
    if n == 0:
        return {
            "samples": 0,
            "roc_auc": 0.5,
            "ece": 0.0,
            "false_approve_rate": 0.0,
            "false_reject_rate": 0.0,
            "recommended_approve_threshold": 0.95,
            "max_coverage_at_2pct_risk_pct": 0.0,
        }
    n_pos = sum(1 for y in labels if y == 1)
    n_neg = n - n_pos
    fp = sum(1 for p, y in zip(probs, labels) if p >= threshold and y == 0)
    fn = sum(1 for p, y in zip(probs, labels) if p < threshold and y == 1)
    far = (fp / float(n_neg)) if n_neg else 0.0
    frr = (fn / float(n_pos)) if n_pos else 0.0

    # Find lowest threshold in [0.50, 0.99] whose precision error (FP / predicted_pos) <= 0.02
    rec_thr = 0.99
    best_cov = 0.0
    for step in range(50, 100):
        thr = step / 100.0
        pred_pos = [y for p, y in zip(probs, labels) if p >= thr]
        if not pred_pos:
            continue
        risk = sum(1 for y in pred_pos if y == 0) / float(len(pred_pos))
        cov = 100.0 * len(pred_pos) / float(n)
        if risk <= 0.02 and cov > best_cov:
            best_cov = cov
            rec_thr = thr
    return {
        "samples": n,
        "positives": n_pos,
        "negatives": n_neg,
        "roc_auc": compute_roc_auc(probs, labels),
        "ece": compute_ece(probs, labels),
        "false_approve_rate": round(far, 4),
        "false_reject_rate": round(frr, 4),
        "recommended_approve_threshold": round(rec_thr, 2),
        "max_coverage_at_2pct_risk_pct": round(best_cov, 2),
    }


def extract_dual_review_features(row: dict[str, Any]) -> tuple[list[float], float]:
    static_ok = 1.0 if row.get("static_ok") else 0.0
    verify_ok = 1.0 if row.get("verify_ok") else 0.0
    local_raw = str(row.get("local_raw_verdict") or row.get("local_verdict") or "").upper()
    local_approve = 1.0 if local_raw == "APPROVE" else 0.0
    sm = row.get("smallmodel_shadow") if isinstance(row.get("smallmodel_shadow"), dict) else {}
    probs = sm.get("probs") if isinstance(sm.get("probs"), dict) else {}
    if probs.get("APPROVE") is not None:
        sm_p = float(probs["APPROVE"])
    elif sm.get("decision") == "APPROVE" and sm.get("confidence") is not None:
        sm_p = float(sm["confidence"])
    elif sm.get("decision") == "CHANGES_REQUESTED" and sm.get("confidence") is not None:
        sm_p = 1.0 - float(sm["confidence"])
    else:
        sm_p = 0.5
    sm_p = min(1.0, max(0.0, sm_p))
    diff_bytes = max(0.0, float(row.get("diff_bytes") or 0.0))
    log_diff = math.log1p(diff_bytes) / 10.0
    large_abstain = 1.0 if row.get("large_diff_abstained") else 0.0
    return [1.0, static_ok, verify_ok, local_approve, sm_p, log_diff, large_abstain], sm_p


def extract_micode_process_features(row: dict[str, Any]) -> tuple[list[float], float]:
    tc = str(row.get("task_class") or "").lower()
    dom = str(row.get("domain") or "").lower()
    is_greenfield = 1.0 if "greenfield" in tc else 0.0
    is_hard = 1.0 if dom in HARD_DOMAINS else 0.0
    ps = row.get("cereworld_prescreen") if isinstance(row.get("cereworld_prescreen"), dict) else {}
    raw_ps = float(ps.get("pass_prob")) if ps.get("pass_prob") is not None else 0.5
    raw_ps = min(1.0, max(0.0, raw_ps))
    arm = str((row.get("strategy_ab") or {}).get("arm") or "").lower()
    is_orch = 1.0 if "orch_persistent_hybrid" in arm else 0.0
    lat_s = max(0.0, float(row.get("latency_ms") or 0.0) / 1000.0)
    log_lat = math.log1p(lat_s) / 5.0
    return [1.0, is_greenfield, is_hard, raw_ps, is_orch, log_lat], raw_ps


def predict_dual_review_prm(weights: Sequence[float], row_or_features: dict[str, Any] | Sequence[float]) -> float:
    if isinstance(row_or_features, dict):
        feats, _ = extract_dual_review_features(row_or_features)
    else:
        feats = list(row_or_features)
    return predict_proba(weights, feats)


def predict_micode_process_prm(weights: Sequence[float], row_or_features: dict[str, Any] | Sequence[float]) -> float:
    if isinstance(row_or_features, dict):
        feats, _ = extract_micode_process_features(row_or_features)
    else:
        feats = list(row_or_features)
    return predict_proba(weights, feats)


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8", errors="ignore") as fh:
        for ln in fh:
            ln = ln.strip()
            if not ln:
                continue
            try:
                obj = json.loads(ln)
                if isinstance(obj, dict):
                    rows.append(obj)
            except Exception:
                continue
    return rows


def fit_all_heads(
    dual_review_rows: Sequence[dict[str, Any]],
    micode_rows: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    # Head A: Dual Review PRM
    dr_xs: list[list[float]] = []
    dr_raw: list[float] = []
    dr_ys: list[int] = []
    for r in dual_review_rows:
        nv = str(r.get("neon_verdict") or "").upper()
        if nv not in ("APPROVE", "CHANGES_REQUESTED"):
            continue
        feats, raw_p = extract_dual_review_features(r)
        dr_xs.append(feats)
        dr_raw.append(raw_p)
        dr_ys.append(1 if nv == "APPROVE" else 0)

    dr_split = max(1, int(len(dr_xs) * 0.8))
    dr_w = fit_logistic_l2(dr_xs[:dr_split], dr_ys[:dr_split]) if dr_xs else [0.0] * len(DUAL_REVIEW_FEATURES)
    dr_val_x, dr_val_y, dr_val_raw = dr_xs[dr_split:], dr_ys[dr_split:], dr_raw[dr_split:]
    if not dr_val_x:
        dr_val_x, dr_val_y, dr_val_raw = dr_xs, dr_ys, dr_raw
    dr_val_cal = [predict_proba(dr_w, x) for x in dr_val_x]

    # Head B: MiCode Process PRM
    mc_xs: list[list[float]] = []
    mc_raw: list[float] = []
    mc_ys: list[int] = []
    dom_counts: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    for r in micode_rows:
        if "local_resolved" not in r or "attempts" not in r:
            continue
        if r.get("event") not in (None, "micode_run"):
            continue
        feats, raw_p = extract_micode_process_features(r)
        y = 1 if r.get("local_resolved") else 0
        mc_xs.append(feats)
        mc_raw.append(raw_p)
        mc_ys.append(y)
        dom = str(r.get("domain") or "unknown")
        dom_counts[dom][0 if y == 1 else 1] += 1

    mc_split = max(1, int(len(mc_xs) * 0.8))
    mc_w = fit_logistic_l2(mc_xs[:mc_split], mc_ys[:mc_split]) if mc_xs else [0.0] * len(MICODE_PROCESS_FEATURES)
    mc_val_x, mc_val_y, mc_val_raw = mc_xs[mc_split:], mc_ys[mc_split:], mc_raw[mc_split:]
    if not mc_val_x:
        mc_val_x, mc_val_y, mc_val_raw = mc_xs, mc_ys, mc_raw
    mc_val_cal = [predict_proba(mc_w, x) for x in mc_val_x]

    domain_priors = {
        dom: {
            "local_ok": c[0],
            "escalated": c[1],
            "escalation_rate": round(c[1] / float(c[0] + c[1]), 4),
        }
        for dom, c in sorted(dom_counts.items(), key=lambda kv: -(kv[1][0] + kv[1][1]))
        if (c[0] + c[1]) >= 3
    }

    return {
        "schema": SCHEMA,
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "dual_review_prm": {
            "feature_names": list(DUAL_REVIEW_FEATURES),
            "weights": dr_w,
            "train_samples": dr_split if dr_xs else 0,
            "before_raw_smallmodel": evaluate_predictions(dr_val_raw, dr_val_y),
            "after_calibrated_prm": evaluate_predictions(dr_val_cal, dr_val_y),
        },
        "micode_process_prm": {
            "feature_names": list(MICODE_PROCESS_FEATURES),
            "weights": mc_w,
            "train_samples": mc_split if mc_xs else 0,
            "before_raw_prescreen": evaluate_predictions(mc_val_raw, mc_val_y),
            "after_calibrated_prm": evaluate_predictions(mc_val_cal, mc_val_y),
            "domain_escalation_priors": domain_priors,
        },
    }


def write_report(out_path: Path, report: dict[str, Any]) -> None:
    _assert_not_frozen(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, out_path)


def run_self_test() -> dict[str, Any]:
    rng = random.Random(42)
    dr_rows: list[dict[str, Any]] = []
    for _ in range(300):
        static_ok = rng.random() > 0.15
        verify_ok = static_ok and (rng.random() > 0.25)
        local_app = verify_ok and (rng.random() > 0.12)
        # Noisy miscalibrated smallmodel shadow
        raw_sm = min(0.99, max(0.01, rng.random() * 0.5 + (0.2 if verify_ok else 0.0)))
        approve = 1 if (static_ok and verify_ok and local_app and rng.random() > 0.05) else 0
        dr_rows.append({
            "static_ok": static_ok,
            "verify_ok": verify_ok,
            "local_raw_verdict": "APPROVE" if local_app else "CHANGES_REQUESTED",
            "neon_verdict": "APPROVE" if approve else "CHANGES_REQUESTED",
            "diff_bytes": rng.randint(200, 8000),
            "large_diff_abstained": False,
            "smallmodel_shadow": {"probs": {"APPROVE": raw_sm}},
        })

    mc_rows: list[dict[str, Any]] = []
    for _ in range(300):
        is_gf = rng.random() < 0.3
        is_hard = rng.random() < 0.4
        is_orch = rng.random() < 0.3
        lat_ms = rng.uniform(180000, 300000) if (is_gf or is_orch) else rng.uniform(20000, 140000)
        resolved = (not is_gf) and (not is_orch) and (lat_ms < 140000) and (rng.random() > 0.1)
        mc_rows.append({
            "event": "micode_run",
            "local_resolved": resolved,
            "attempts": 1 if resolved else 2,
            "task_class": "greenfield_large" if is_gf else "surgical_edit",
            "domain": "security" if is_hard else "python_arch",
            "strategy_ab": {"arm": "orch_persistent_hybrid" if is_orch else "seq_k1_fast_control"},
            "cereworld_prescreen": {"pass_prob": rng.uniform(0.35, 0.55)},
            "latency_ms": lat_ms,
        })

    rep = fit_all_heads(dr_rows, mc_rows)
    dr_cal = rep["dual_review_prm"]["after_calibrated_prm"]
    mc_cal = rep["micode_process_prm"]["after_calibrated_prm"]
    assert dr_cal["roc_auc"] > 0.85, f"Dual review calibrated AUC too low: {dr_cal}"
    assert dr_cal["ece"] < 0.10, f"Dual review calibrated ECE too high: {dr_cal}"
    assert mc_cal["roc_auc"] > 0.85, f"MiCode process calibrated AUC too low: {mc_cal}"
    assert mc_cal["ece"] < 0.10, f"MiCode process calibrated ECE too high: {mc_cal}"

    # Verify frozen baseline write guard
    frozen_refused = False
    try:
        write_report(Path("/var/lib/axon-forge/telemetry/axon_tools_perf_baseline.json"), rep)
    except ValueError:
        frozen_refused = True
    assert frozen_refused, "Must refuse frozen baseline path"

    # Verify atomic write to tempdir
    with tempfile.TemporaryDirectory(prefix="prm_cal_test_") as td:
        out_p = Path(td) / "prm_calibrated_heads.json"
        write_report(out_p, rep)
        loaded = json.loads(out_p.read_text(encoding="utf-8"))
        assert loaded["schema"] == SCHEMA
        p_test = predict_dual_review_prm(loaded["dual_review_prm"]["weights"], dr_rows[0])
        assert 0.0 <= p_test <= 1.0

    return {
        "self_test": "PASS",
        "dual_review_cal_auc": dr_cal["roc_auc"],
        "dual_review_cal_ece": dr_cal["ece"],
        "micode_process_cal_auc": mc_cal["roc_auc"],
        "micode_process_cal_ece": mc_cal["ece"],
        "frozen_baseline_refused": frozen_refused,
        "wrong_acc": 0,
    }


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Fit calibrated PRM heads on ground-truth telemetry receipts")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--fit", action="store_true")
    ap.add_argument("--write", action="store_true")
    ap.add_argument("--dual-review-history", type=Path, default=DEFAULT_DUAL_REVIEW_HISTORY)
    ap.add_argument("--micode-receipts", type=Path, default=DEFAULT_MICODE_RECEIPTS)
    ap.add_argument("--out-json", type=Path, default=DEFAULT_OUT_JSON)
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)

    if args.self_test:
        out = run_self_test()
        print(json.dumps(out, indent=2))
        return 0

    dr_rows = _load_jsonl(args.dual_review_history)
    mc_rows = _load_jsonl(args.micode_receipts)
    rep = fit_all_heads(dr_rows, mc_rows)
    if args.write:
        write_report(args.out_json, rep)
    if args.json or not args.fit:
        print(json.dumps(rep, indent=2))
    else:
        dr_b = rep["dual_review_prm"]["before_raw_smallmodel"]
        dr_a = rep["dual_review_prm"]["after_calibrated_prm"]
        mc_b = rep["micode_process_prm"]["before_raw_prescreen"]
        mc_a = rep["micode_process_prm"]["after_calibrated_prm"]
        print(
            f"DualReview PRM: AUC {dr_b['roc_auc']} -> {dr_a['roc_auc']} | "
            f"ECE {dr_b['ece']} -> {dr_a['ece']} | FRR {dr_b['false_reject_rate']} -> {dr_a['false_reject_rate']}"
        )
        print(
            f"MiCode Process PRM: AUC {mc_b['roc_auc']} -> {mc_a['roc_auc']} | "
            f"ECE {mc_b['ece']} -> {mc_a['ece']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
