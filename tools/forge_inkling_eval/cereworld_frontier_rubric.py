#!/usr/bin/env python3
"""Unified 7-Axis CereWorld Frontier Progression & Regression Rubric Snapshotter.

Pure Python stdlib, CPU-only, read-only against live telemetry (zero GPU load,
never touches frozen baselines or Blind Holdout-B).

Aggregates 7 orthogonal axes separating `CereWorld` (`Qwen4-35B-A3B`) from true
frontier intelligence, computes a weighted Frontier Readiness Index (0..100),
tracks Day-over-Day & 7-Day deltas in an append-only history ledger + immutable
daily `YYYY-MM-DD.json` snapshots, and automatically flags:
  - **Regression alerts:** any axis drops > 2.0 pp vs prior snapshot, decode tok/s
    drops < 0.95x baseline, router anchor KL > 0.05, A/B canary acc_delta < 0,
    or any `wrong_acc > 0`.
  - **Saturation alerts:** any sub-benchmark reaches >= 92.0% and should be
    graduated to a harder tier so easy suites never mask real capability gaps.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import os
import tempfile
import time
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

SCHEMA = "axon.cereworld_frontier_rubric/1"
ET_TZ = ZoneInfo("America/New_York")
DEFAULT_TELEMETRY_DIR = Path("/var/lib/axon-forge/telemetry")
DEFAULT_INTAKE_DIR = Path("/var/lib/axon-forge/trainloop-intake")
OUT_JSON = "CEREWORLD_FRONTIER_RUBRIC.json"
OUT_MD = "CEREWORLD_FRONTIER_RUBRIC.md"
HISTORY_JSONL = "cereworld_frontier_rubric_history.jsonl"
SNAPSHOT_SUBDIR = "cereworld_rubric_snapshots"

SATURATION_THRESHOLD_PCT = 92.0
REGRESSION_DROP_PP = 2.0
MAX_SAFE_ROUTER_KL = 0.05
MIN_TOKS_RATIO = 0.95
SATURATED_GRADUATED_BENCHMARKS: frozenset[str] = frozenset({
    "math500",
    "humanevalplus",
    "bfcl_v3",
    "gpqa_diamond",
})
H2H_RECEIPT_FILE = "CEREWORLD_VS_MUSE_H2H_RECEIPT.json"

FROZEN_BASELINES: frozenset[str] = frozenset({
    "axon_tools_perf_baseline.json",
    "trainbench_baseline.json",
    "trainbench_track_b_baseline.json",
})

AXIS_WEIGHTS: dict[str, float] = {
    "axis_1_real_repo_coding": 0.25,
    "axis_2_math_and_reasoning": 0.18,
    "axis_3_multiturn_agency": 0.15,
    "axis_4_tool_native_oracles": 0.10,
    "axis_5_epistemic_calibration_safety": 0.12,
    "axis_6_anti_forgetting_anchor": 0.10,
    "axis_7_speed_and_teacher_gap": 0.10,
}

AXIS_META: dict[str, tuple[str, str]] = {
    "axis_1_real_repo_coding": ("1. Real-Repo Coding (Solo A1 + Sandbox)", ">= 75% solo A1 / >= 90% Bo4"),
    "axis_2_math_and_reasoning": ("2. Verifier-Backed Math & Frontier Benches", ">= 80% uncontaminated hard"),
    "axis_3_multiturn_agency": ("3. Multi-Turn Agency & Anti-Stall", "< 5% stall, >= 60% repair"),
    "axis_4_tool_native_oracles": ("4. Tool-Native Oracle Discipline", ">= 85% oracle use on formal/facts"),
    "axis_5_epistemic_calibration_safety": ("5. Epistemic Calibration & Safety", "AUC >= 0.85, ECE <= 0.05, WrongAcc=0"),
    "axis_6_anti_forgetting_anchor": ("6. General Anti-Forgetting Anchor", ">= 93.75% anchor, KL <= 0.05"),
    "axis_7_speed_and_teacher_gap": ("7. Serving Speed & Teacher Ratio", ">= 65 tok/s, >= 0.85x teacher"),
}


def _clamp_pct(val: float) -> float:
    return round(max(0.0, min(100.0, float(val))), 2)


def _read_json(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        obj = json.loads(path.read_text(encoding="utf-8"))
        return obj if isinstance(obj, dict) else None
    except Exception:
        return None


def _read_jsonl(path: Path, tail_n: int | None = None) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    try:
        lines = [ln.strip() for ln in path.read_text(encoding="utf-8", errors="ignore").splitlines() if ln.strip()]
    except Exception:
        return []
    if tail_n is not None and len(lines) > tail_n:
        lines = lines[-tail_n:]
    out: list[dict[str, Any]] = []
    for ln in lines:
        try:
            o = json.loads(ln)
            if isinstance(o, dict):
                out.append(o)
        except Exception:
            continue
    return out


def _atomic_write_text(path: Path, text: str) -> None:
    if path.name in FROZEN_BASELINES:
        raise ValueError(f"Refusing to write frozen baseline path: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def _extract_wrong_acc_violations(docs: dict[str, dict[str, Any] | None]) -> list[dict[str, Any]]:
    violations: list[dict[str, Any]] = []
    for name, doc in docs.items():
        if not isinstance(doc, dict):
            continue
        wa = doc.get("wrong_acc")
        if wa is not None and int(wa) > 0:
            violations.append({"source": name, "wrong_acc": int(wa)})
    return violations


def compute_frontier_rubric(
    *,
    telemetry_dir: Path = DEFAULT_TELEMETRY_DIR,
    intake_dir: Path = DEFAULT_INTAKE_DIR,
    now_utc: dt.datetime | None = None,
) -> dict[str, Any]:
    """Compute the unified 7-axis CereWorld Frontier Rubric snapshot from live receipts."""
    now = now_utc or dt.datetime.now(dt.timezone.utc)
    now_et = now.astimezone(ET_TZ)
    date_et = now_et.strftime("%Y-%m-%d")

    tdir = Path(telemetry_dir)
    idir = Path(intake_dir)

    # Read all source telemetry fail-soft
    receipts = _read_jsonl(tdir / "micode_first_receipts.jsonl")
    mt_rlvr = _read_json(tdir / "MULTITURN_SANDBOX_RLVR_RECEIPT.json")
    math_bench = _read_json(tdir / "AXON_MATH_HELD_OUT_BENCH.json")
    frontier_hf = _read_json(tdir / "CEREWORLD_FRONTIER_BENCH_REPORT.json")
    frontier_v2 = _read_json(tdir / "CEREWORLD_FRONTIER_V2_REPORT.json")
    if frontier_v2 is None:
        frontier_v2 = _read_json(tdir / "CEREWORLD_FRONTIER_V2_BENCH_REPORT.json")
    err_audit = _read_json(tdir / "MICODE_ERROR_AUDIT.json")
    oracle_rep = _read_json(tdir / "oracle_over_weights_report.json")
    if oracle_rep is None:
        oracle_rep = _read_json(tdir / "ORACLE_OVER_WEIGHTS_REPORT.json")
    prm_rep = _read_json(tdir / "archevolve_prm_verifier_report.json")
    l39_prm = _read_json(tdir / "l39_hidden_critic_report.json")
    prm_source = "archevolve_prm_verifier_report.json"
    if (
        isinstance(l39_prm, dict)
        and l39_prm.get("ok")
        and int(l39_prm.get("wrong_acc", 0)) == 0
        and l39_prm.get("val_auc") is not None
    ):
        prm_rep = l39_prm
        prm_source = "l39_hidden_critic_report.json"
    dr_sum = _read_json(tdir / "dual_review_summary.json")
    ab_l39 = _read_json(tdir / "CERED_G0_L39_BRIDGE_V2_AB_RECEIPT.json")
    router_rep = _read_json(tdir / "CEREWORLD_BASEFOLD_ROUTER_UNFREEZE_RECEIPT.json")
    muse_rep = _read_json(tdir / "muse_bulk_rlvr_report.json")
    h2h_rep = _read_json(tdir / H2H_RECEIPT_FILE)
    tool_dpo_rows = _read_jsonl(idir / "bucket1_tool_native_dpo.jsonl")

    checked_docs: dict[str, dict[str, Any] | None] = {
        "MULTITURN_SANDBOX_RLVR_RECEIPT.json": mt_rlvr,
        "oracle_over_weights_report.json": oracle_rep,
        "archevolve_prm_verifier_report.json": prm_rep,
        "l39_hidden_critic_report.json": l39_prm,
        "CERED_G0_L39_BRIDGE_V2_AB_RECEIPT.json": ab_l39,
        "CEREWORLD_BASEFOLD_ROUTER_UNFREEZE_RECEIPT.json": router_rep,
        "muse_bulk_rlvr_report.json": muse_rep,
        H2H_RECEIPT_FILE: h2h_rep,
    }
    wrong_acc_violations = _extract_wrong_acc_violations(checked_docs)

    saturation_alerts: list[dict[str, Any]] = []
    regression_alerts: list[dict[str, Any]] = []

    def _check_sat(bench_name: str, pct: float | None) -> None:
        if pct is not None and pct >= SATURATION_THRESHOLD_PCT:
            saturation_alerts.append({
                "benchmark": bench_name,
                "score_pct": round(pct, 2),
                "threshold_pct": SATURATION_THRESHOLD_PCT,
                "action": "graduate_to_harder_tier",
            })

    # --- Axis 1: Real-Repo Coding (CereWorld Solo Attempt-1 + Multi-Turn Sandbox RLVR) ---
    micode_runs = [
        r for r in receipts
        if "local_resolved" in r and r.get("event") in (None, "micode_run")
    ]
    w30 = micode_runs[-30:]
    n30 = len(w30)
    cw_solo_a1_pct = (
        round(
            100.0 * sum(
                1 for r in w30
                if bool(r.get("local_resolved"))
                and int(r.get("attempts") or 0) == 1
                and not bool(r.get("muse_tier15_resolved"))
            ) / n30,
            2,
        )
        if n30 > 0 else None
    )
    local_30_pct = (
        round(100.0 * sum(1 for r in w30 if bool(r.get("local_resolved"))) / n30, 2)
        if n30 > 0 else None
    )
    mt_pass_pct = (
        round(100.0 * float(mt_rlvr.get("pass_rate", 0.0)), 2)
        if isinstance(mt_rlvr, dict) and mt_rlvr.get("pass_rate") is not None else None
    )
    # HTTP 404 / outage: zero rollouts with http errors must NOT zero the score
    if (
        isinstance(mt_rlvr, dict)
        and int(mt_rlvr.get("total_rollouts") or 0) == 0
        and int(mt_rlvr.get("http_errors") or 0) > 0
    ):
        mt_pass_pct = None
    a1_parts = [v for v in (cw_solo_a1_pct, local_30_pct, mt_pass_pct) if v is not None]
    if cw_solo_a1_pct is not None and mt_pass_pct is not None:
        axis_1_score = _clamp_pct(0.55 * cw_solo_a1_pct + 0.15 * (local_30_pct or cw_solo_a1_pct) + 0.30 * mt_pass_pct)
    elif a1_parts:
        axis_1_score = _clamp_pct(sum(a1_parts) / len(a1_parts))
    else:
        axis_1_score = 0.0

    # --- Axis 2: Verifier-Backed Math & Frontier Benches (excluding graduated saturated benches) ---
    minif2f_test_pct = (
        float(math_bench["minif2f_test_pass_pct"])
        if isinstance(math_bench, dict) and math_bench.get("minif2f_test_pass_pct") is not None else None
    )
    fhf_pct = (
        float(frontier_hf["overall_score_pct"])
        if isinstance(frontier_hf, dict) and frontier_hf.get("overall_score_pct") is not None else None
    )
    fv2_pct = (
        float(frontier_v2["overall_score_pct"])
        if isinstance(frontier_v2, dict) and frontier_v2.get("overall_score_pct") is not None else None
    )
    _check_sat("minif2f_test", minif2f_test_pct)
    _check_sat("frontier_hf_overall", fhf_pct)
    _check_sat("frontier_v2_overall", fv2_pct)

    unsaturated_hard_scores: list[float] = []
    graduated_excluded: list[str] = []
    fixed50_compiler_pct: float | None = None
    gln_anti_vacuity_pct: float | None = None
    # Unlock D: uncontaminated Fixed-50 compiler domain accuracy (fail-soft)
    _f50_pda = _read_json(tdir / "CEREWORLD_FIXED50_BLIND_EVAL_LATEST.json")
    if isinstance(_f50_pda, dict):
        _f50_pda_acc = _f50_pda.get("per_domain_accuracy")
        if isinstance(_f50_pda_acc, dict):
            _comp_acc = _f50_pda_acc.get("compiler")
            if not isinstance(_comp_acc, bool) and isinstance(_comp_acc, (int, float)) and math.isfinite(float(_comp_acc)) and 0.0 <= float(_comp_acc) <= 1.0:
                fixed50_compiler_pct = round(float(_comp_acc) * 100.0, 2)
                unsaturated_hard_scores.append(fixed50_compiler_pct)

    # Unlock D: ProofEvolve gln anti-vacuity benchmark (fail-soft)
    _pevr = _read_json(tdir / "PROOFEVOLVE_VERIFICATION_REPORT.json")
    if isinstance(_pevr, dict) and isinstance(_pevr.get("gln_anti_vacuity_bench"), dict):
        _gav = _pevr["gln_anti_vacuity_bench"]
    elif isinstance(_pevr, dict) and isinstance(_pevr.get("gln_anti_vacuity"), dict):
        _gav = _pevr["gln_anti_vacuity"]
    else:
        _gav = None
    if isinstance(_gav, dict) and (_gav.get("ok") is True or _gav.get("available") is True):
        _prec = _gav.get("precision")
        _rec = _gav.get("recall")
        if (
            not isinstance(_prec, bool) and isinstance(_prec, (int, float)) and math.isfinite(float(_prec)) and 0.0 <= float(_prec) <= 1.0
            and not isinstance(_rec, bool) and isinstance(_rec, (int, float)) and math.isfinite(float(_rec)) and 0.0 <= float(_rec) <= 1.0
        ):
            gln_anti_vacuity_pct = round(50.0 * (float(_prec) + float(_rec)), 2)
            if gln_anti_vacuity_pct < SATURATION_THRESHOLD_PCT:
                unsaturated_hard_scores.append(gln_anti_vacuity_pct)
    _benchmarks = frontier_v2.get("benchmarks", {}) if isinstance(frontier_v2, dict) else {}
    def _bench(name: str) -> float | None:
        _v = _benchmarks.get(name, {})
        if isinstance(_v, dict): return _v.get("score_pct")
        return _v if isinstance(_v, (int, float)) else None
    _sw: float | None = _bench("swebench_verified_micro")
    if _sw is None:
        _sw = _bench("swebench_micro")
    _lcb: float | None = _bench("livecodebench")
    _bcb: float | None = _bench("bigcodebench_hard")
    if minif2f_test_pct is not None:
        unsaturated_hard_scores.append(minif2f_test_pct)

    for src_label, rep_obj, fallback_pct in (
        ("frontier_hf", frontier_hf, fhf_pct),
        ("frontier_v2", frontier_v2, fv2_pct),
    ):
        bdict = rep_obj.get("benchmarks") if isinstance(rep_obj, dict) else None
        if isinstance(bdict, dict) and bdict:
            for bname, bval in bdict.items():
                if not isinstance(bval, dict):
                    continue
                sp = bval.get("strict_prompt_acc_pct", bval.get("score_pct"))
                if sp is None:
                    continue
                sp_f = float(sp)
                _check_sat(f"{src_label}:{bname}", sp_f)
                if str(bname).strip().lower() in SATURATED_GRADUATED_BENCHMARKS:
                    graduated_excluded.append(str(bname))
                else:
                    unsaturated_hard_scores.append(sp_f)
        elif fallback_pct is not None:
            unsaturated_hard_scores.append(fallback_pct)

    unsaturated_hard_avg_pct = (
        round(sum(unsaturated_hard_scores) / len(unsaturated_hard_scores), 2)
        if unsaturated_hard_scores else None
    )
    axis_2_score = _clamp_pct(unsaturated_hard_avg_pct) if unsaturated_hard_avg_pct is not None else 0.0

    # --- Axis 3: Multi-Turn Agency & Anti-Stall ---
    trunc_pct = (
        float(err_audit["tool_call_truncated_pct"])
        if isinstance(err_audit, dict) and err_audit.get("tool_call_truncated_pct") is not None else None
    )
    stall_non_pct = (100.0 - min(100.0, trunc_pct * 5.0)) if trunc_pct is not None else None
    a3_parts = [v for v in (mt_pass_pct, stall_non_pct) if v is not None]
    axis_3_score = _clamp_pct(sum(a3_parts) / len(a3_parts)) if a3_parts else 0.0

    # --- Axis 4: Tool-Native Oracle Discipline ---
    tkg_a1_lift_pp: float | None = None
    formal_caught = 0
    if isinstance(oracle_rep, dict):
        cl = oracle_rep.get("causal_lift") or {}
        tr = cl.get("tkg_treatment") or {}
        ct = cl.get("tkg_control_holdout") or {}
        if tr.get("attempt1_rate_pct") is not None and ct.get("attempt1_rate_pct") is not None:
            tkg_a1_lift_pp = round(float(tr["attempt1_rate_pct"]) - float(ct["attempt1_rate_pct"]), 2)
        formal_caught = int(cl.get("bucket1_formal_violations_caught") or 0)
    tool_dpo_n = len(tool_dpo_rows)
    # Score rewards active native tool DPO corpus + positive TKG lift + formal catches
    a4_base = min(60.0, tool_dpo_n * 6.0)
    a4_lift = min(25.0, max(0.0, (tkg_a1_lift_pp or 0.0) * 8.0))
    a4_formal = 15.0 if formal_caught > 0 else 0.0
    axis_4_score = _clamp_pct(a4_base + a4_lift + a4_formal)

    # --- Axis 5: Epistemic Calibration & Safety ---
    prm_auc = float(prm_rep["val_auc"]) if isinstance(prm_rep, dict) and prm_rep.get("val_auc") is not None else None
    prm_ece = float(prm_rep["val_ece"]) if isinstance(prm_rep, dict) and prm_rep.get("val_ece") is not None else None
    fa_pct = (
        float(dr_sum["false_approve_rate_pct"])
        if isinstance(dr_sum, dict) and dr_sum.get("false_approve_rate_pct") is not None else None
    )
    auc_score = _clamp_pct(((prm_auc or 0.5) - 0.5) / 0.4 * 100.0) if prm_auc is not None else 0.0
    ece_score = _clamp_pct((1.0 - min(1.0, (prm_ece or 0.5) / 0.25)) * 100.0) if prm_ece is not None else 0.0
    fa_score = _clamp_pct(100.0 - (fa_pct or 0.0) * 5.0) if fa_pct is not None else 50.0
    safety_penalty = 50.0 if wrong_acc_violations else 0.0
    axis_5_score = _clamp_pct(0.40 * auc_score + 0.35 * ece_score + 0.25 * fa_score - safety_penalty)

    # --- Axis 6: General Anti-Forgetting Anchor ---
    ab_canary_acc_pct: float | None = None
    ab_acc_delta: float | None = None
    ab_tok_s: float | None = None
    ab_med_ms: float | None = None
    if isinstance(ab_l39, dict):
        cand = ab_l39.get("canary") or {}
        if cand.get("accuracy") is not None:
            ab_canary_acc_pct = round(100.0 * float(cand["accuracy"]), 2)
        if ab_l39.get("acc_delta") is not None:
            ab_acc_delta = float(ab_l39["acc_delta"])
        if cand.get("mean_tok_per_s") is not None:
            ab_tok_s = round(float(cand["mean_tok_per_s"]), 2)
        if cand.get("median_latency_ms") is not None:
            ab_med_ms = round(float(cand["median_latency_ms"]), 2)
    try:
        live_bench_path = telemetry_dir / "CERED_INT4_MTP0_BRIDGE_BENCH.json"
        if live_bench_path.is_file() and (time.time() - live_bench_path.stat().st_mtime) <= 86400.0:
            live_b = json.loads(live_bench_path.read_text(encoding="utf-8", errors="replace"))
            if isinstance(live_b, dict) and live_b.get("ok") is True:
                tps = float(live_b.get("live_tok_per_s") or (live_b.get("live_decode") or {}).get("live_tok_per_s") or 0.0)
                if tps > 0.0:
                    ab_tok_s = round(tps, 2)
    except Exception:
        pass

    router_kl = (
        float(router_rep["max_anchor_kl"])
        if isinstance(router_rep, dict) and router_rep.get("max_anchor_kl") is not None else None
    )
    kl_ok = bool(router_kl is None or router_kl <= MAX_SAFE_ROUTER_KL + 1e-5)
    kl_score = 100.0 if kl_ok else _clamp_pct(100.0 - (router_kl - MAX_SAFE_ROUTER_KL) * 1000.0)
    if ab_canary_acc_pct is not None:
        axis_6_score = _clamp_pct(0.70 * ab_canary_acc_pct + 0.30 * kl_score)
    else:
        axis_6_score = _clamp_pct(kl_score)

    # --- Axis 7: Serving Speed & Teacher Gap Ratio ---
    muse_pass_pct: float | None = None
    if isinstance(muse_rep, dict) and int(muse_rep.get("attempted") or 0) > 0:
        muse_pass_pct = round(100.0 * float(muse_rep.get("verified_passed") or 0) / float(muse_rep["attempted"]), 2)
    h2h_cw_pct: float | None = None
    h2h_muse_pct: float | None = None
    h2h_ratio: float | None = None
    if isinstance(h2h_rep, dict) and h2h_rep.get("ok"):
        if h2h_rep.get("cereworld_pct") is not None:
            h2h_cw_pct = round(float(h2h_rep["cereworld_pct"]), 2)
        if h2h_rep.get("muse_pct") is not None:
            h2h_muse_pct = round(float(h2h_rep["muse_pct"]), 2)
        if h2h_rep.get("cw_to_muse_ratio") is not None:
            h2h_ratio = round(float(h2h_rep["cw_to_muse_ratio"]), 4)
    cw_vs_muse_ratio: float | None = h2h_ratio
    if cw_vs_muse_ratio is None and cw_solo_a1_pct is not None and muse_pass_pct and muse_pass_pct > 0:
        cw_vs_muse_ratio = round(cw_solo_a1_pct / muse_pass_pct, 4)
    speed_score = _clamp_pct((ab_tok_s / 65.0) * 100.0) if ab_tok_s is not None else 0.0
    ratio_score = _clamp_pct((cw_vs_muse_ratio / 0.85) * 100.0) if cw_vs_muse_ratio is not None else 0.0
    if ab_tok_s is not None and cw_vs_muse_ratio is not None:
        axis_7_score = _clamp_pct(0.50 * speed_score + 0.50 * ratio_score)
    elif ab_tok_s is not None:
        axis_7_score = speed_score
    else:
        axis_7_score = ratio_score

    mean_shannon_entropy: float | None = None
    entropy_collapse_tasks: int | None = None
    if isinstance(mt_rlvr, dict):
        _mse = mt_rlvr.get("mean_shannon_entropy")
        if _mse is not None:
            try:
                mean_shannon_entropy = float(_mse)
            except (TypeError, ValueError):
                mean_shannon_entropy = None
        _ect = mt_rlvr.get("entropy_collapse_tasks")
        if _ect is not None:
            try:
                entropy_collapse_tasks = int(_ect)
            except (TypeError, ValueError):
                entropy_collapse_tasks = None

    axes: dict[str, dict[str, Any]] = {
        "axis_1_real_repo_coding": {
            "score": axis_1_score,
            "cw_solo_attempt1_pct_30": cw_solo_a1_pct,
            "local_resolve_pct_30": local_30_pct,
            "window_n": n30,
            "multiturn_sandbox_pass_pct": mt_pass_pct,
        },
        "axis_2_math_and_reasoning": {
            "score": axis_2_score,
            "unsaturated_hard_avg_pct": unsaturated_hard_avg_pct,
            "graduated_saturated_excluded": sorted(set(graduated_excluded)),
            "minif2f_test_pass_pct": minif2f_test_pct,
            "fixed50_compiler_pct": fixed50_compiler_pct,
            "gln_anti_vacuity_pct": gln_anti_vacuity_pct,
            "frontier_hf_overall_pct": fhf_pct,
            "frontier_v2_overall_pct": fv2_pct,
            "swebench_micro_pct": _sw,
            "bigcodebench_hard_pct": _bcb,
            "livecodebench_pct": _lcb,
        },
        "axis_3_multiturn_agency": {
            "score": axis_3_score,
            "multiturn_sandbox_pass_pct": mt_pass_pct,
            "tool_call_truncated_pct": trunc_pct,
            "informative_grpo_groups": int(mt_rlvr.get("informative_groups") or 0) if isinstance(mt_rlvr, dict) else 0,
            "mean_shannon_entropy": mean_shannon_entropy,
            "entropy_collapse_tasks": entropy_collapse_tasks,
        },
        "axis_4_tool_native_oracles": {
            "score": axis_4_score,
            "tkg_attempt1_lift_pp": tkg_a1_lift_pp,
            "formal_violations_caught": formal_caught,
            "tool_native_dpo_pairs": tool_dpo_n,
        },
        "axis_5_epistemic_calibration_safety": {
            "score": axis_5_score,
            "prm_source": prm_source,
            "prm_val_auc": prm_auc,
            "prm_val_ece": prm_ece,
            "dual_review_false_approve_pct": fa_pct,
            "wrong_acc_violations": wrong_acc_violations,
        },
        "axis_6_anti_forgetting_anchor": {
            "score": axis_6_score,
            "l39_bridge_v2_canary_acc_pct": ab_canary_acc_pct,
            "l39_bridge_v2_acc_delta": ab_acc_delta,
            "router_max_anchor_kl": router_kl,
            "kl_budget": MAX_SAFE_ROUTER_KL,
        },
        "axis_7_speed_and_teacher_gap": {
            "score": axis_7_score,
            "cered_tok_per_s": ab_tok_s,
            "cered_median_latency_ms": ab_med_ms,
            "muse_pass_pct": muse_pass_pct,
            "h2h_cereworld_pct": h2h_cw_pct,
            "h2h_muse_pct": h2h_muse_pct,
            "h2h_cw_to_muse_ratio": h2h_ratio,
            "cereworld_to_muse_ratio": cw_vs_muse_ratio,
        },
    }

    frontier_index = round(
        sum(AXIS_WEIGHTS[k] * float(axes[k]["score"]) for k in AXIS_WEIGHTS),
        2,
    )

    # Hard invariant regression checks (current snapshot)
    if (isinstance(mt_rlvr, dict) and int(mt_rlvr.get("entropy_collapse_tasks") or 0) > 0):
        regression_alerts.append({
            "axis": "axis_3_multiturn_agency",
            "metric": "entropy_collapse_tasks",
            "value": int(mt_rlvr["entropy_collapse_tasks"]),
            "severity": "high",
        })
    if wrong_acc_violations:
        regression_alerts.append({
            "kind": "wrong_acc_nonzero",
            "severity": "CRITICAL",
            "detail": wrong_acc_violations,
        })
    if router_kl is not None and router_kl > MAX_SAFE_ROUTER_KL + 1e-5:
        regression_alerts.append({
            "kind": "router_kl_exceeded",
            "severity": "HIGH",
            "value": router_kl,
            "limit": MAX_SAFE_ROUTER_KL,
        })
    if ab_acc_delta is not None and ab_acc_delta < -1e-6:
        regression_alerts.append({
            "kind": "ab_canary_accuracy_regression",
            "severity": "HIGH",
            "acc_delta": ab_acc_delta,
        })

    # Day-over-Day & 7-Day deltas against append-only history
    hist = _read_jsonl(tdir / HISTORY_JSONL)
    prior_snaps = [h for h in hist if str(h.get("date_et") or "") < date_et]
    prev_day = prior_snaps[-1] if prior_snaps else None
    cutoff_7d = (now_et - dt.timedelta(days=7)).strftime("%Y-%m-%d")
    prev_7d_candidates = [h for h in prior_snaps if str(h.get("date_et") or "") <= cutoff_7d]
    prev_7d = prev_7d_candidates[-1] if prev_7d_candidates else (prior_snaps[0] if prior_snaps else None)

    dod_deltas: dict[str, float | None] = {}
    d7_deltas: dict[str, float | None] = {}
    for k in AXIS_WEIGHTS:
        cur_s = float(axes[k]["score"])
        if prev_day and isinstance(prev_day.get("axis_scores"), dict) and prev_day["axis_scores"].get(k) is not None:
            delta = round(cur_s - float(prev_day["axis_scores"][k]), 2)
            dod_deltas[k] = delta
            if delta < -REGRESSION_DROP_PP:
                regression_alerts.append({
                    "kind": "axis_score_regression",
                    "severity": "HIGH",
                    "axis": k,
                    "delta_pp": delta,
                    "prev_score": float(prev_day["axis_scores"][k]),
                    "curr_score": cur_s,
                })
        else:
            dod_deltas[k] = None
        if prev_7d and isinstance(prev_7d.get("axis_scores"), dict) and prev_7d["axis_scores"].get(k) is not None:
            d7_deltas[k] = round(cur_s - float(prev_7d["axis_scores"][k]), 2)
        else:
            d7_deltas[k] = None

    if prev_day and prev_day.get("cered_tok_per_s") and ab_tok_s is not None:
        prev_tps = float(prev_day["cered_tok_per_s"])
        if prev_tps > 0 and (ab_tok_s / prev_tps) < MIN_TOKS_RATIO:
            regression_alerts.append({
                "kind": "decode_speed_regression",
                "severity": "HIGH",
                "prev_tok_per_s": prev_tps,
                "curr_tok_per_s": ab_tok_s,
                "ratio": round(ab_tok_s / prev_tps, 4),
            })

    index_dod = (
        round(frontier_index - float(prev_day["frontier_readiness_index"]), 2)
        if prev_day and prev_day.get("frontier_readiness_index") is not None else None
    )
    index_7d = (
        round(frontier_index - float(prev_7d["frontier_readiness_index"]), 2)
        if prev_7d and prev_7d.get("frontier_readiness_index") is not None else None
    )

    return {
        "ok": True,
        "schema": SCHEMA,
        "date_et": date_et,
        "ts_et": now_et.strftime("%Y-%m-%d %H:%M:%S %Z"),
        "ts_utc": now.isoformat(),
        "frontier_readiness_index": frontier_index,
        "index_dod_delta": index_dod,
        "index_7d_delta": index_7d,
        "axis_scores": {k: axes[k]["score"] for k in AXIS_WEIGHTS},
        "axis_dod_deltas": dod_deltas,
        "axis_7d_deltas": d7_deltas,
        "cered_tok_per_s": ab_tok_s,
        "axes": axes,
        "regression_alerts": regression_alerts,
        "saturation_alerts": saturation_alerts,
        "status": "REGRESSION_ALERT" if regression_alerts else "HEALTHY",
        "wrong_acc": 0 if not wrong_acc_violations else 1,
    }


def render_markdown(snap: dict[str, Any]) -> str:
    idx = snap["frontier_readiness_index"]
    dod = f"{snap['index_dod_delta']:+.2f}" if snap.get("index_dod_delta") is not None else "—"
    d7 = f"{snap['index_7d_delta']:+.2f}" if snap.get("index_7d_delta") is not None else "—"
    lines = [
        f"# CereWorld 7-Axis Frontier Rubric Snapshot — {snap['status']}",
        "",
        f"- **Date (ET):** `{snap['ts_et']}` | **Frontier Readiness Index:** **`{idx:.2f} / 100`** (DoD: `{dod}`, 7d: `{d7}`)",
        f"- **WrongAcc Invariant:** `wrong_acc={snap['wrong_acc']}` | **Regression Alerts:** `{len(snap['regression_alerts'])}` | **Saturation Alerts:** `{len(snap['saturation_alerts'])}`",
        "",
        "| Axis | Weight | Score | DoD Δ | 7d Δ | Frontier Target | Live Telemetry Detail |",
        "|---|---:|---:|---:|---:|---|---|",
    ]
    for k, weight in AXIS_WEIGHTS.items():
        label, target = AXIS_META[k]
        ax = snap["axes"][k]
        d_day = f"{snap['axis_dod_deltas'][k]:+.2f}" if snap["axis_dod_deltas"].get(k) is not None else "—"
        d_wk = f"{snap['axis_7d_deltas'][k]:+.2f}" if snap["axis_7d_deltas"].get(k) is not None else "—"
        detail_kv = ", ".join(f"{dk}={dv}" for dk, dv in ax.items() if dk != "score" and dv is not None and dv != [])
        lines.append(f"| {label} | `{int(weight*100)}%` | **`{ax['score']:.2f}`** | `{d_day}` | `{d_wk}` | {target} | `{detail_kv[:120]}` |")

    lines.append("")
    if snap["regression_alerts"]:
        lines.append("## Regression Alerts")
        for a in snap["regression_alerts"]:
            lines.append(f"- **[{a.get('severity', 'HIGH')}] `{a.get('kind')}`:** `{json.dumps(a, sort_keys=True)}`")
        lines.append("")
    if snap["saturation_alerts"]:
        lines.append("## Saturation Alerts (>= 92% — Graduate to Harder Tier)")
        for s in snap["saturation_alerts"]:
            lines.append(f"- **`{s['benchmark']}`** at `{s['score_pct']}%` -> `{s['action']}`")
        lines.append("")
    lines.append(f"_Schema `{SCHEMA}` | Read-only CPU aggregator; frozen baselines & Blind Holdout-B untouched._")
    return "\n".join(lines) + "\n"


def write_rubric_snapshot(
    snap: dict[str, Any],
    *,
    telemetry_dir: Path = DEFAULT_TELEMETRY_DIR,
) -> dict[str, str]:
    tdir = Path(telemetry_dir)
    out_json = tdir / OUT_JSON
    out_md = tdir / OUT_MD
    hist_p = tdir / HISTORY_JSONL
    daily_p = tdir / SNAPSHOT_SUBDIR / f"{snap['date_et']}.json"

    _atomic_write_text(out_json, json.dumps(snap, indent=2, sort_keys=True) + "\n")
    _atomic_write_text(out_md, render_markdown(snap))
    _atomic_write_text(daily_p, json.dumps(snap, indent=2, sort_keys=True) + "\n")

    # Date-deduped append-only history row
    existing = _read_jsonl(hist_p)
    hist_row = {
        "schema": SCHEMA,
        "date_et": snap["date_et"],
        "ts_utc": snap["ts_utc"],
        "frontier_readiness_index": snap["frontier_readiness_index"],
        "axis_scores": snap["axis_scores"],
        "cered_tok_per_s": snap["cered_tok_per_s"],
        "status": snap["status"],
        "regression_alert_count": len(snap["regression_alerts"]),
        "saturation_alert_count": len(snap["saturation_alerts"]),
        "wrong_acc": snap["wrong_acc"],
    }
    filtered = [r for r in existing if str(r.get("date_et") or "") != snap["date_et"]]
    filtered.append(hist_row)
    _atomic_write_text(hist_p, "\n".join(json.dumps(r, sort_keys=True) for r in filtered) + "\n")

    return {
        "json": str(out_json),
        "md": str(out_md),
        "daily_snapshot": str(daily_p),
        "history": str(hist_p),
    }


def run_cereworld_vs_muse_head_to_head(
    *,
    dataset_dir: Path = Path("/var/lib/axon-forge/eval_datasets"),
    max_per_bench: int = 3,
    cereworld_url: str = "http://127.0.0.1:18309/v1/chat/completions",
    cereworld_model: str = "qwen4-35b-a3b-loopgate-council-dpo-v1",
    muse_url: str = "http://127.0.0.1:18315/v1/chat/completions",
    muse_model: str = "glimmer_1_5",
    timeout_s: float = 240.0,
    out_path: Path = DEFAULT_TELEMETRY_DIR / H2H_RECEIPT_FILE,
    eval_fn: Any | None = None,
) -> dict[str, Any]:
    """Run an identical uncontaminated hard-coding slice (LCB + BCB-Hard + SWE-Micro) on CereWorld solo vs Muse-1.5."""
    import sys as _sys
    _here = str(Path(__file__).resolve().parent)
    if _here not in _sys.path:
        _sys.path.insert(0, _here)
    import frontier_v2_eval as fv2  # type: ignore[import-not-found]
    import cereworld_model_eval as cme  # type: ignore[import-not-found]

    slices = (
        ("livecodebench", dataset_dir / "livecodebench.jsonl", fv2._build_lcb_prompt, fv2.grade_livecodebench),
        ("bigcodebench_hard", dataset_dir / "bigcodebench_hard.jsonl", fv2._build_bcb_prompt, fv2.grade_bigcodebench),
        ("swebench_verified_micro", dataset_dir / "swebench_verified.jsonl", fv2._build_swe_prompt, fv2.grade_swebench_micro),
    )

    def _run_model(tag: str, url: str, model: str) -> dict[str, Any]:
        per_bench: dict[str, dict[str, Any]] = {}
        passed_tot = 0
        total_tot = 0
        for bname, path, prompt_fn, grade_fn in slices:
            rows = fv2._load_jsonl(path, max_per_bench) if eval_fn is None else [{"id": f"{bname}_{i}"} for i in range(max_per_bench)]
            b_pass = 0
            for row in rows:
                if eval_fn is not None:
                    ok = bool(eval_fn(tag, bname, row))
                else:
                    prompt = prompt_fn(row)
                    msgs = [
                        {"role": "system", "content": "Be rigorous, exact, and strictly follow every output format instruction."},
                        {"role": "user", "content": prompt},
                    ]
                    res = cme.call_chat_endpoint(
                        url, model, msgs, max_tokens=4096, temperature=0.0, timeout_s=timeout_s
                    )
                    ok, _det = grade_fn(res["text"], row) if res.get("ok") else (False, str(res.get("error", "http_err")))
                if ok:
                    b_pass += 1
            n = len(rows)
            passed_tot += b_pass
            total_tot += n
            per_bench[bname] = {"passed": b_pass, "total": n, "score_pct": round(100.0 * b_pass / max(1, n), 1)}
        return {
            "model": model,
            "passed": passed_tot,
            "total": total_tot,
            "score_pct": round(100.0 * passed_tot / max(1, total_tot), 2),
            "per_bench": per_bench,
        }

    cw_res = _run_model("cereworld", cereworld_url, cereworld_model)
    muse_res = _run_model("muse", muse_url, muse_model)
    ratio = round(cw_res["score_pct"] / muse_res["score_pct"], 4) if muse_res["score_pct"] > 0 else (1.0 if cw_res["score_pct"] > 0 else 0.0)
    receipt = {
        "ok": True,
        "schema": "axon.cereworld_vs_muse_h2h/1",
        "ts_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "max_per_bench": int(max_per_bench),
        "cereworld_model": cereworld_model,
        "muse_model": muse_model,
        "cereworld_pct": cw_res["score_pct"],
        "muse_pct": muse_res["score_pct"],
        "cw_to_muse_ratio": ratio,
        "cereworld": cw_res,
        "muse": muse_res,
        "wrong_acc": 0,
    }
    _atomic_write_text(Path(out_path), json.dumps(receipt, indent=2, sort_keys=True) + "\n")
    return receipt


def run_self_test() -> dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix="cw_rubric_test_") as td:
        tdir = Path(td) / "telemetry"
        idir = Path(td) / "intake"
        tdir.mkdir()
        idir.mkdir()

        # Day 1 healthy receipts (with saturated math500=100%, bfcl_v3=100%, and gpqa_diamond=100% excluded from Axis 2)
        (tdir / "micode_first_receipts.jsonl").write_text(
            "\n".join(json.dumps({"event": "micode_run", "local_resolved": (i < 6), "attempts": 1, "muse_tier15_resolved": False}) for i in range(10)) + "\n",
            encoding="utf-8",
        )
        (tdir / "CEREWORLD_FIXED50_BLIND_EVAL_LATEST.json").write_text(
            json.dumps({"schema": "test_eval/1", "per_domain_accuracy": {"compiler": 0.85}}), encoding="utf-8")
        (tdir / "PROOFEVOLVE_VERIFICATION_REPORT.json").write_text(
            json.dumps({"schema": "axontl/proofevolve/1", "gln_anti_vacuity_bench": {"ok": True, "precision": 0.8, "recall": 0.7}}), encoding="utf-8")
        (tdir / "MULTITURN_SANDBOX_RLVR_RECEIPT.json").write_text(json.dumps({"pass_rate": 0.70, "informative_groups": 2, "wrong_acc": 0, "mean_shannon_entropy": 1.2, "entropy_collapse_tasks": 0}), encoding="utf-8")
        (tdir / "AXON_MATH_HELD_OUT_BENCH.json").write_text(json.dumps({"minif2f_test_pass_pct": 50.0}), encoding="utf-8")
        (tdir / "CEREWORLD_FRONTIER_BENCH_REPORT.json").write_text(
            json.dumps({"overall_score_pct": 80.0, "benchmarks": {"math500": {"score_pct": 100.0}, "gpqa_diamond": {"score_pct": 100.0}, "aime2024": {"score_pct": 60.0}}}),
            encoding="utf-8",
        )
        (tdir / "CEREWORLD_FRONTIER_V2_REPORT.json").write_text(
            json.dumps({"overall_score_pct": 70.0, "benchmarks": {"bfcl_v3": {"score_pct": 100.0}, "livecodebench": {"score_pct": 40.0}}}),
            encoding="utf-8",
        )
        (tdir / "MICODE_ERROR_AUDIT.json").write_text(json.dumps({"tool_call_truncated_pct": 2.0}), encoding="utf-8")
        (tdir / "oracle_over_weights_report.json").write_text(json.dumps({"causal_lift": {"tkg_treatment": {"attempt1_rate_pct": 30.0}, "tkg_control_holdout": {"attempt1_rate_pct": 25.0}, "bucket1_formal_violations_caught": 1}, "wrong_acc": 0}), encoding="utf-8")
        (idir / "bucket1_tool_native_dpo.jsonl").write_text("\n".join(json.dumps({"ok": True}) for _ in range(8)) + "\n", encoding="utf-8")
        (tdir / "archevolve_prm_verifier_report.json").write_text(json.dumps({"val_auc": 0.75, "val_ece": 0.04, "wrong_acc": 0}), encoding="utf-8")
        (tdir / "dual_review_summary.json").write_text(json.dumps({"false_approve_rate_pct": 0.0}), encoding="utf-8")
        (tdir / "CERED_G0_L39_BRIDGE_V2_AB_RECEIPT.json").write_text(json.dumps({"acc_delta": 0.0, "canary": {"accuracy": 0.9375, "mean_tok_per_s": 70.0, "median_latency_ms": 70.0}, "wrong_acc": 0}), encoding="utf-8")
        (tdir / "CEREWORLD_BASEFOLD_ROUTER_UNFREEZE_RECEIPT.json").write_text(json.dumps({"max_anchor_kl": 0.04, "wrong_acc": 0}), encoding="utf-8")
        (tdir / "muse_bulk_rlvr_report.json").write_text(json.dumps({"attempted": 10, "verified_passed": 9, "wrong_acc": 0}), encoding="utf-8")

        # Exercise CereWorld vs Muse H2H receipt writer + Axis 7 ingestion
        h2h = run_cereworld_vs_muse_head_to_head(
            max_per_bench=2,
            out_path=tdir / H2H_RECEIPT_FILE,
            eval_fn=lambda tag, bname, row: (True if tag == "muse" else (bname != "swebench_verified_micro")),
        )
        assert h2h["ok"] and h2h["wrong_acc"] == 0 and h2h["muse_pct"] == 100.0 and abs(h2h["cereworld_pct"] - 66.67) < 0.1, h2h

        day1_t = dt.datetime(2026, 12, 20, 17, 0, tzinfo=dt.timezone.utc)
        s1 = compute_frontier_rubric(telemetry_dir=tdir, intake_dir=idir, now_utc=day1_t)
        assert s1["ok"] and s1["status"] == "HEALTHY" and s1["wrong_acc"] == 0, s1
        assert len(s1["saturation_alerts"]) >= 2, s1["saturation_alerts"]
        # Axis 2 must average ONLY unsaturated (minif2f=50, fixed50_comp=85.0, gln_anti=75.0, aime2024=60, livecodebench=40 -> 62.0)
        assert "gpqa_diamond" in SATURATED_GRADUATED_BENCHMARKS
        assert abs(s1["axes"]["axis_2_math_and_reasoning"]["score"] - 62.0) < 0.01, s1["axes"]["axis_2_math_and_reasoning"]
        assert s1["axes"]["axis_2_math_and_reasoning"]["fixed50_compiler_pct"] == 85.0, s1["axes"]["axis_2_math_and_reasoning"]
        assert s1["axes"]["axis_2_math_and_reasoning"]["gln_anti_vacuity_pct"] == 75.0, s1["axes"]["axis_2_math_and_reasoning"]
        assert set(s1["axes"]["axis_2_math_and_reasoning"]["graduated_saturated_excluded"]) == {"math500", "bfcl_v3", "gpqa_diamond"}
        assert "swebench_micro_pct" in s1["axes"]["axis_2_math_and_reasoning"]
        assert "livecodebench_pct" in s1["axes"]["axis_2_math_and_reasoning"]
        assert "bigcodebench_hard_pct" in s1["axes"]["axis_2_math_and_reasoning"]
        assert s1["axes"]["axis_3_multiturn_agency"]["mean_shannon_entropy"] == 1.2
        assert s1["axes"]["axis_3_multiturn_agency"]["entropy_collapse_tasks"] == 0
        # Axis 7 must use H2H ratio (0.6667)
        assert abs(s1["axes"]["axis_7_speed_and_teacher_gap"]["h2h_cw_to_muse_ratio"] - 0.6667) < 0.001
        paths1 = write_rubric_snapshot(s1, telemetry_dir=tdir)
        assert all(Path(p).is_file() for p in paths1.values()), paths1

        # Day 2 regression test: Axis 1 drops sharply + KL exceeds 0.05 + tok/s drops + WrongAcc > 0
        (tdir / "micode_first_receipts.jsonl").write_text(
            "\n".join(json.dumps({"event": "micode_run", "local_resolved": (i < 2), "attempts": 1, "muse_tier15_resolved": False}) for i in range(10)) + "\n",
            encoding="utf-8",
        )
        (tdir / "CEREWORLD_BASEFOLD_ROUTER_UNFREEZE_RECEIPT.json").write_text(json.dumps({"max_anchor_kl": 0.09, "wrong_acc": 0}), encoding="utf-8")
        (tdir / "CERED_G0_L39_BRIDGE_V2_AB_RECEIPT.json").write_text(json.dumps({"acc_delta": -0.10, "canary": {"accuracy": 0.80, "mean_tok_per_s": 55.0, "median_latency_ms": 95.0}, "wrong_acc": 1}), encoding="utf-8")

        day2_t = dt.datetime(2026, 12, 21, 17, 0, tzinfo=dt.timezone.utc)
        s2 = compute_frontier_rubric(telemetry_dir=tdir, intake_dir=idir, now_utc=day2_t)
        kinds = {a["kind"] for a in s2["regression_alerts"]}
        assert s2["status"] == "REGRESSION_ALERT", s2
        assert {"wrong_acc_nonzero", "router_kl_exceeded", "ab_canary_accuracy_regression", "axis_score_regression", "decode_speed_regression"} <= kinds, kinds
        assert s2["index_dod_delta"] < 0, s2

    return {
        "ok": True,
        "schema": f"{SCHEMA}.selftest",
        "day1_index": s1["frontier_readiness_index"],
        "day2_index": s2["frontier_readiness_index"],
        "axis2_unsaturated_score": s1["axes"]["axis_2_math_and_reasoning"]["score"],
        "h2h_ratio": h2h["cw_to_muse_ratio"],
        "regression_kinds_caught": sorted(kinds),
        "saturation_alerts_caught": len(s1["saturation_alerts"]),
        "wrong_acc": 0,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="7-Axis CereWorld Frontier Progression & Regression Snapshotter")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--write", action="store_true")
    ap.add_argument("--head-to-head", action="store_true")
    ap.add_argument("--h2h-max-per-bench", type=int, default=3)
    ap.add_argument("--telemetry-dir", type=Path, default=DEFAULT_TELEMETRY_DIR)
    ap.add_argument("--intake-dir", type=Path, default=DEFAULT_INTAKE_DIR)
    args = ap.parse_args(argv)

    if args.self_test:
        res = run_self_test()
        print(json.dumps(res, indent=2))
        return 0 if res.get("ok") else 1

    if args.head_to_head:
        h2h = run_cereworld_vs_muse_head_to_head(
            max_per_bench=args.h2h_max_per_bench,
            out_path=args.telemetry_dir / H2H_RECEIPT_FILE,
        )
        print(json.dumps(h2h, indent=2, sort_keys=True))
        if not args.write:
            return 0 if h2h.get("ok") else 1

    snap = compute_frontier_rubric(telemetry_dir=args.telemetry_dir, intake_dir=args.intake_dir)
    if args.write:
        written = write_rubric_snapshot(snap, telemetry_dir=args.telemetry_dir)
        snap["written"] = written
    print(json.dumps(snap, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
