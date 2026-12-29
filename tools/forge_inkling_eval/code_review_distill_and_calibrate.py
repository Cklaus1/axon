#!/usr/bin/env python3
"""Code-review distill & small-reviewer recalibrator + #1 Idle-GPU absorber & #Q3 Data-to-Weights Velocity.

Pure-stdlib, CPU-only (`CUDA_VISIBLE_DEVICES=""`). Zero shell=True, zero eval/exec, zero secrets.
"""
from __future__ import annotations

import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import argparse
import hashlib
import json
import math
import shutil
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

try:
    from .fusen_adapter_policy import is_gpu0_draining
except ImportError:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from fusen_adapter_policy import is_gpu0_draining

SCHEMA = "axon.forge.review_distill_and_idle_absorber/1"
DEFAULT_REVIEW_HISTORY = Path("/var/lib/axon-forge/telemetry/dual_review_history.jsonl")
DEFAULT_INTAKE_DIR = Path("/var/lib/axon-forge/trainloop-intake")
DEFAULT_OUT_REVIEW_SFT = Path("/var/lib/axon-forge/trainloop-intake/code_review_critic_combined_sft.jsonl")
DEFAULT_REPORT = Path("/var/lib/axon-forge/telemetry/REVIEW_DISTILL_CALIBRATION_REPORT.json")
DEFAULT_CALIB_OUT = Path("/var/lib/axon-forge/telemetry/AXON_SMALL_REVIEWER_CALIBRATION.json")
DEFAULT_ABSORBER_PLAN = Path("/var/lib/axon-forge/telemetry/IDLE_GPU0_ABSORBER_PLAN.json")
DEFAULT_DPO_RECEIPT = Path("/var/lib/axon-forge/telemetry/QWEN4_35B_LOOPGATE_COUNCIL_DPO_RECEIPT.json")

TEMPERATURES = (0.5, 0.75, 1.0, 1.5, 2.0, 3.0)
L39_WEIGHTS = (0.0, 0.25, 0.5, 0.75, 1.0)
MAX_FALSE_APPROVE_RATE = 0.02
N_ECE_BINS = 10


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def _is_float(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v))


def _extract_prob(rec: dict[str, Any]) -> tuple[float | None, float | None]:
    """Return (small-model P(APPROVE), optional l39_hidden_prob)."""
    shadow = rec.get("smallmodel_shadow")
    if not isinstance(shadow, dict):
        return None, None
    p = None
    probs = shadow.get("probs")
    if isinstance(probs, dict) and _is_float(probs.get("APPROVE")):
        p = float(probs["APPROVE"])
    elif _is_float(shadow.get("confidence")):
        conf = float(shadow["confidence"])
        p = conf if shadow.get("decision") == "APPROVE" else (1.0 - conf)
    if p is None:
        return None, None
    l39 = None
    meta = rec.get("archevolve_prm_meta")
    if isinstance(meta, dict) and _is_float(meta.get("l39_hidden_prob")):
        l39 = float(meta["l39_hidden_prob"])
    return min(1.0, max(0.0, p)), l39


def _load_window(history_path: Path, window: int) -> list[dict[str, Any]]:
    """Load the most recent `window` Neon-labeled paired review records (chronological order)."""
    if window <= 0 or not history_path.is_file():
        return []
    try:
        lines = history_path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return []
    rows: list[dict[str, Any]] = []
    for line in reversed(lines):
        line = line.strip()
        if not line:
            continue
        try:
            rec = json.loads(line)
        except ValueError:
            continue
        if not isinstance(rec, dict):
            continue
        if rec.get("neon_verdict") not in ("APPROVE", "CHANGES_REQUESTED"):
            continue
        p, l39 = _extract_prob(rec)
        if p is None:
            continue
        meta = rec.get("archevolve_prm_meta")
        arch_p = (
            min(1.0, max(0.0, float(meta["prob"])))
            if isinstance(meta, dict) and _is_float(meta.get("prob"))
            else None
        )
        l39_live = bool(isinstance(meta, dict) and meta.get("l39_hidden_source") == "live_l39_hidden")
        lv = rec.get("local_verdict")
        local_s = 1.0 if lv == "APPROVE" else (0.4 if lv == "WARN" else (0.0 if lv == "CHANGES_REQUESTED" else None))
        rows.append(
            {
                "label": 1 if rec["neon_verdict"] == "APPROVE" else 0,
                "p": p,
                "l39": l39,
                "l39_live": l39_live,
                "arch_p": arch_p,
                "local_s": local_s,
                "rec": rec,
            }
        )
        if len(rows) >= window:
            break
    rows.reverse()
    return rows


def _roc_auc(pairs: list[tuple[float, int]]) -> float:
    pos = [p for p, y in pairs if y == 1]
    neg = [p for p, y in pairs if y == 0]
    if not pos or not neg:
        return 0.5
    ordered = sorted(pairs, key=lambda t: t[0])
    rank_sum_pos = 0.0
    i = 0
    while i < len(ordered):
        j = i
        while j + 1 < len(ordered) and ordered[j + 1][0] == ordered[i][0]:
            j += 1
        avg_rank = (i + j) / 2.0 + 1.0
        for k in range(i, j + 1):
            if ordered[k][1] == 1:
                rank_sum_pos += avg_rank
        i = j + 1
    return (rank_sum_pos - len(pos) * (len(pos) + 1) / 2.0) / (len(pos) * len(neg))


def _brier(pairs: list[tuple[float, int]]) -> float:
    return sum((p - y) ** 2 for p, y in pairs) / len(pairs) if pairs else 0.0


def _ece(pairs: list[tuple[float, int]], bins: int = N_ECE_BINS) -> float:
    if not pairs:
        return 0.0
    total = 0.0
    for b in range(bins):
        lo, hi = b / bins, (b + 1) / bins
        group = [(p, y) for p, y in pairs if lo <= p < hi or (b == bins - 1 and p == 1.0)]
        if group:
            total += (len(group) / len(pairs)) * abs(
                sum(y for _, y in group) / len(group) - sum(p for p, _ in group) / len(group)
            )
    return total


def _apply_temp(p: float, temp: float) -> float:
    p = min(1.0 - 1e-9, max(1e-9, p))
    logit = math.log(p / (1.0 - p)) / temp
    return 1.0 / (1.0 + math.exp(-logit))


def _fuse(p: float, l39: float | None, w: float) -> float:
    if l39 is None or w == 0.0:
        return p
    return (1.0 - w) * p + w * min(1.0, max(0.0, l39))


def _safe_threshold(pairs: list[tuple[float, int]]) -> float:
    negatives = [p for p, y in pairs if y == 0]
    if not negatives:
        return 1.0
    for thr in sorted({p for p, _ in pairs} | {1.0}):
        far = sum(1 for p in negatives if p >= thr) / len(negatives)
        if far <= MAX_FALSE_APPROVE_RATE:
            return round(float(thr), 6)
    return 1.0


def recalibrate_small_reviewer(
    history_path: Path = DEFAULT_REVIEW_HISTORY, *, window: int = 500
) -> dict[str, Any]:
    rows = _load_window(history_path, window)
    if len(rows) < 2 or len({r["label"] for r in rows}) < 2:
        return {
            "ok": False,
            "samples": len(rows),
            "reason": "insufficient_or_single_class",
            "raw_auc": 0.5,
            "fused_auc": 0.5,
            "best_temp": 1.0,
            "best_l39_weight": 0.0,
            "raw_ece": 0.0,
            "cal_ece": 0.0,
            "safe_approve_threshold": 1.0,
            "neon_catch_rate_pct": 0.0,
            "wrong_acc": 0,
        }
    raw_pairs = [(r["p"], r["label"]) for r in rows]
    raw_auc, raw_ece = _roc_auc(raw_pairs), _ece(raw_pairs)
    live_l39_pairs = [(r["l39"], r["label"]) for r in rows if r["l39"] is not None and r.get("l39_live")]
    l39_live_auc: float | None = None
    if len(live_l39_pairs) >= 10 and len({y for _, y in live_l39_pairs}) == 2:
        l39_live_auc = round(_roc_auc(live_l39_pairs), 6)
    l39_shift_detected = bool(l39_live_auc is not None and l39_live_auc < 0.58)
    l39_grid = (0.0,) if l39_shift_detected else L39_WEIGHTS
    signal_grids = (
        (1.0, 0.0, 0.0),
        (0.5, 0.5, 0.0),
        (0.4, 0.3, 0.3),
        (0.2, 0.4, 0.4),
        (0.0, 0.5, 0.5),
    )

    def _blend_row(r: dict[str, Any], sw: tuple[float, float, float]) -> float:
        wp, wa, wl = sw
        num = wp * r["p"]
        den = wp
        if wa > 0.0 and r.get("arch_p") is not None:
            num += wa * float(r["arch_p"])
            den += wa
        if wl > 0.0 and r.get("local_s") is not None:
            num += wl * float(r["local_s"])
            den += wl
        return num / den if den > 0.0 else r["p"]

    best: tuple[float, float, float, float, tuple[float, float, float]] | None = None
    best_pairs = raw_pairs
    for sw in signal_grids:
        for temp in TEMPERATURES:
            for w in l39_grid:
                pairs = [(_apply_temp(_fuse(_blend_row(r, sw), r["l39"], w), temp), r["label"]) for r in rows]
                key = (_roc_auc(pairs), -_ece(pairs), temp, w, sw)
                if best is None or key[:2] > best[:2]:
                    best, best_pairs = key, pairs
    assert best is not None
    fused_auc, neg_ece, best_temp, best_w, best_sw = best
    safe_thr = _safe_threshold(best_pairs)
    negatives = [p for p, y in best_pairs if y == 0]
    catch = (sum(1 for p in negatives if p < safe_thr) / len(negatives) * 100.0) if negatives else 0.0
    return {
        "ok": True,
        "samples": len(rows),
        "raw_auc": round(raw_auc, 6),
        "fused_auc": round(fused_auc, 6),
        "best_temp": best_temp,
        "best_l39_weight": best_w,
        "best_signal_weights": list(best_sw),
        "l39_live_auc": l39_live_auc,
        "l39_shift_detected": l39_shift_detected,
        "raw_ece": round(raw_ece, 6),
        "cal_ece": round(-neg_ece, 6),
        "raw_brier": round(_brier(raw_pairs), 6),
        "safe_approve_threshold": safe_thr,
        "neon_catch_rate_pct": round(catch, 2),
        "wrong_acc": 0,
    }


def pack_review_distill_batch(
    intake_dir: Path = DEFAULT_INTAKE_DIR,
    out_path: Path = DEFAULT_OUT_REVIEW_SFT,
) -> dict[str, Any]:
    intake_dir, out_path = Path(intake_dir), Path(out_path)
    sources: list[str] = []
    seen: set[str] = set()
    raw_rows = 0
    kept_lines: list[str] = []
    if intake_dir.is_dir():
        for p in sorted(intake_dir.glob("*review*.jsonl")):
            low = p.name.lower()
            if p.name == out_path.name or "holdout" in low or "canary" in low:
                continue
            sources.append(p.name)
            try:
                for line in p.read_text(encoding="utf-8", errors="replace").splitlines():
                    s = line.strip()
                    if not s:
                        continue
                    try:
                        obj = json.loads(s)
                    except ValueError:
                        continue
                    if not isinstance(obj, dict):
                        continue
                    raw_rows += 1
                    key_material = json.dumps(
                        {
                            "prompt": obj.get("prompt") or obj.get("messages") or "",
                            "completion": obj.get("completion") or obj.get("chosen") or obj.get("response") or "",
                        },
                        sort_keys=True,
                    )
                    digest = hashlib.sha256(key_material.encode("utf-8")).hexdigest()
                    if digest in seen:
                        continue
                    seen.add(digest)
                    kept_lines.append(json.dumps(obj, sort_keys=True))
            except OSError:
                continue
    _atomic_write_text(out_path, ("\n".join(kept_lines) + "\n") if kept_lines else "")
    return {
        "ok": True,
        "source_files": sources,
        "raw_rows": raw_rows,
        "dedup_rows": len(kept_lines),
        "out_path": str(out_path),
        "wrong_acc": 0,
    }


def _probe_gpu0_idle() -> tuple[float, float]:
    try:
        proc = subprocess.run(
            ["nvidia-smi", "-i", "0", "--query-gpu=utilization.gpu,memory.free", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=3,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            parts = [x.strip() for x in proc.stdout.strip().splitlines()[0].split(",")]
            return float(parts[0]), round(float(parts[1]) / 1024.0, 2)
    except Exception:
        pass
    return 100.0, 0.0


def _compute_data_to_weights_half_life_h(
    intake_dir: Path, dpo_receipt_path: Path = DEFAULT_DPO_RECEIPT
) -> float:
    """Hours elapsed since last completed GPU-0 DPO absorption receipt."""
    now = time.time()
    if dpo_receipt_path.is_file():
        try:
            age_h = max(0.0, (now - dpo_receipt_path.stat().st_mtime) / 3600.0)
            return round(age_h, 2)
        except OSError:
            pass
    if intake_dir.is_dir():
        mtimes = [p.stat().st_mtime for p in intake_dir.glob("*.jsonl") if p.is_file()]
        if mtimes:
            return round(max(0.0, (now - max(mtimes)) / 3600.0), 2)
    return 24.0


def check_gpu0_idle_and_plan_absorber(
    intake_dir: Path = DEFAULT_INTAKE_DIR,
    *,
    gpu_util_pct: float | None = None,
    free_vram_gb: float | None = None,
    disk_free_gb: float | None = None,
    draining: bool | None = None,
    dpo_receipt_path: Path = DEFAULT_DPO_RECEIPT,
) -> dict[str, Any]:
    if gpu_util_pct is None or free_vram_gb is None:
        g_util, g_free = _probe_gpu0_idle()
        gpu_util_pct = g_util if gpu_util_pct is None else gpu_util_pct
        free_vram_gb = g_free if free_vram_gb is None else free_vram_gb
    if disk_free_gb is None:
        disk_free_gb = round(shutil.disk_usage("/").free / (1024.0 ** 3), 2)
    if draining is None:
        draining = is_gpu0_draining()

    eligible = (
        float(gpu_util_pct) <= 20.0
        and float(free_vram_gb) >= 22.0
        and float(disk_free_gb) >= 50.0
        and not bool(draining)
    )
    priority_names = (
        "code_review_critic_combined_sft.jsonl",
        "verifier_backed_super_teacher_dpo.jsonl",
        "micode_coding_dpo.jsonl",
        "zero_english_core_sft.jsonl",
        "rust_compiler_chimera_dpo.jsonl",
    )
    total_rows = 0
    queues: list[dict[str, Any]] = []
    if Path(intake_dir).is_dir():
        for p in sorted(Path(intake_dir).glob("*.jsonl")):
            low = p.name.lower()
            if "holdout" in low or "canary" in low:
                continue
            try:
                with p.open("rb") as fh:
                    cnt = sum(1 for _ in fh)
            except OSError:
                continue
            total_rows += cnt
            if p.name in priority_names or cnt >= 1000:
                queues.append(
                    {
                        "file": p.name,
                        "rows": cnt,
                        "priority": priority_names.index(p.name) if p.name in priority_names else 99,
                    }
                )
    queues.sort(key=lambda q: (q["priority"], -q["rows"]))
    return {
        "schema": SCHEMA,
        "ok": True,
        "eligible_for_idle_train": eligible,
        "gpu_util_pct": round(float(gpu_util_pct), 2),
        "free_vram_gb": round(float(free_vram_gb), 2),
        "disk_free_gb": round(float(disk_free_gb), 2),
        "draining": bool(draining),
        "data_to_weights_half_life_h": _compute_data_to_weights_half_life_h(
            Path(intake_dir), dpo_receipt_path
        ),
        "total_intake_rows": total_rows,
        "top_queues": queues[:10],
        "recommended_vram_cap_gb": round(max(0.0, float(free_vram_gb) - 8.0), 1),
        "wrong_acc": 0,
    }


def _self_test() -> dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix="review_distill_test_") as td:
        root = Path(td)
        hist = root / "hist.jsonl"
        with hist.open("w", encoding="utf-8") as fh:
            # Put noisy old rows first, then clean separable recent rows to verify reversed-window order.
            for _ in range(40):
                fh.write(json.dumps({"neon_verdict": "APPROVE", "smallmodel_shadow": {"probs": {"APPROVE": 0.1}}}) + "\n")
            for _ in range(30):
                fh.write(json.dumps({
                    "neon_verdict": "APPROVE",
                    "smallmodel_shadow": {"probs": {"APPROVE": 0.9}},
                    "archevolve_prm_meta": {"l39_hidden_prob": 0.92},
                }) + "\n")
            for _ in range(30):
                fh.write(json.dumps({
                    "neon_verdict": "CHANGES_REQUESTED",
                    "smallmodel_shadow": {"probs": {"APPROVE": 0.1}},
                    "archevolve_prm_meta": {"l39_hidden_prob": 0.08},
                }) + "\n")
        cal = recalibrate_small_reviewer(hist, window=60)
        assert cal["ok"] and cal["samples"] == 60 and cal["fused_auc"] > 0.95, cal

        intake = root / "intake"
        intake.mkdir()
        (intake / "zero_english_reviewer_sft.jsonl").write_text(
            json.dumps({"prompt": "diff1", "completion": "APPROVE"}) + "\n"
            + json.dumps({"prompt": "diff1", "completion": "APPROVE"}) + "\n",
            encoding="utf-8",
        )
        (intake / "holdout_review.jsonl").write_text(json.dumps({"prompt": "secret"}) + "\n", encoding="utf-8")
        packed = pack_review_distill_batch(intake, intake / "code_review_critic_combined_sft.jsonl")
        assert packed["ok"] and packed["raw_rows"] == 2 and packed["dedup_rows"] == 1
        assert "holdout_review.jsonl" not in packed["source_files"]

        ok_idle = check_gpu0_idle_and_plan_absorber(
            intake, gpu_util_pct=2.0, free_vram_gb=34.0, disk_free_gb=400.0, draining=False
        )
        bad_idle = check_gpu0_idle_and_plan_absorber(
            intake, gpu_util_pct=2.0, free_vram_gb=10.0, disk_free_gb=400.0, draining=False
        )
        drain_idle = check_gpu0_idle_and_plan_absorber(
            intake, gpu_util_pct=2.0, free_vram_gb=34.0, disk_free_gb=400.0, draining=True
        )
        assert ok_idle["eligible_for_idle_train"] is True
        assert bad_idle["eligible_for_idle_train"] is False
        assert drain_idle["eligible_for_idle_train"] is False
        return {"ok": True, "schema": SCHEMA, "cases": 5, "fused_auc": cal["fused_auc"], "wrong_acc": 0}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--self-test", action="store_true")
    g.add_argument("--run-live", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        print(json.dumps(_self_test(), indent=2))
        return 0
    cal = recalibrate_small_reviewer()
    packed = pack_review_distill_batch()
    absorber = check_gpu0_idle_and_plan_absorber()
    report = {
        "schema": SCHEMA,
        "ok": bool(cal["ok"] and packed["ok"] and absorber["ok"]),
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "calibration": cal,
        "review_distill_batch": packed,
        "idle_gpu0_absorber": absorber,
        "wrong_acc": 0 if (cal["ok"] and packed["ok"] and absorber["ok"]) else 1,
    }
    _atomic_write_text(DEFAULT_CALIB_OUT, json.dumps(cal, indent=2, sort_keys=True) + "\n")
    _atomic_write_text(DEFAULT_ABSORBER_PLAN, json.dumps(absorber, indent=2, sort_keys=True) + "\n")
    _atomic_write_text(DEFAULT_REPORT, json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(json.dumps(report, indent=2))
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
