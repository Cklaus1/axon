#!/usr/bin/env python3
"""Zero-cognition compounding velocity auditor over train-loop intake & telemetry (CPU-only, pure stdlib)."""
import argparse
import os
import hashlib
import json
import subprocess
import tempfile
import time
from collections import Counter
from pathlib import Path

SCHEMA = "axon.forge.compounding_velocity_auditor/1"
DEFAULT_INTAKE_DIR = Path("/var/lib/axon-forge/trainloop-intake")
DEFAULT_TELEMETRY_DIR = Path("/var/lib/axon-forge/telemetry")
DEFAULT_MICODE_RECEIPTS = Path("/var/lib/axon-forge/telemetry/micode_first_receipts.jsonl")
DEFAULT_DPO_RECEIPT = Path("/var/lib/axon-forge/telemetry/QWEN4_35B_LOOPGATE_COUNCIL_DPO_RECEIPT.json")
DEFAULT_CANARY_DIR = Path("/var/lib/axon-forge/canary_vault")
DEFAULT_REPORT_OUT = Path("/var/lib/axon-forge/telemetry/COMPOUNDING_VELOCITY_AUDIT_REPORT.json")


def audit_data_consumption_and_snr(
    intake_dir: Path = DEFAULT_INTAKE_DIR, dpo_receipt_path: Path = DEFAULT_DPO_RECEIPT
) -> dict:
    total_rows = 0
    if intake_dir and intake_dir.is_dir():
        for f in sorted(intake_dir.glob("*.jsonl")):
            if "holdout" in f.name or "canary" in f.name:
                continue
            try:
                total_rows += sum(1 for ln in f.open() if ln.strip())
            except OSError:
                pass
    consumed_rows = 0
    if dpo_receipt_path and dpo_receipt_path.is_file():
        try:
            d = json.loads(dpo_receipt_path.read_text(encoding="utf-8"))
            consumed_rows += int(d.get("train_pairs", 0))
            consumed_rows += int(d.get("val_pairs", 0))
        except (OSError, json.JSONDecodeError):
            pass
    ratio_pct = round(100.0 * consumed_rows / max(1, total_rows), 3)
    return {
        "ok": True,
        "total_rows": total_rows,
        "consumed_rows": consumed_rows,
        "absorption_ratio_pct": ratio_pct,
        "low_absorption": (total_rows > 0 and ratio_pct < 5.0),
        "wrong_acc": 0,
    }


def _load_rows(receipts_path: Path, *, window: int) -> list[dict]:
    rows: list[dict] = []
    if not receipts_path or not receipts_path.is_file():
        return rows
    with receipts_path.open() as fh:
        for ln in fh:
            ln = ln.strip()
            if not ln:
                continue
            try:
                r = json.loads(ln)
            except json.JSONDecodeError:
                continue
            if isinstance(r, dict) and r.get("event") == "micode_run":
                rows.append(r)
    return rows[-window:]


def audit_escalation_root_causes(receipts_path: Path = DEFAULT_MICODE_RECEIPTS, *, window: int = 100) -> dict:
    rows = _load_rows(receipts_path, window=window)
    counts: Counter[str] = Counter()
    for r in rows:
        if r.get("attempt_1_clean") is True:
            continue
        rc = (
            "muse_rescued" if r.get("muse_rescued")
            else "process_prm_stall_cut" if r.get("process_prm_stall_cut")
            else "dual_review_changes" if r.get("dual_review_changes")
            else "timeout_exhausted" if r.get("timeout_exhausted")
            else "secret_scanner" if r.get("secret_scanner_rejection")
            else "verify_traceback" if str(r.get("verify_traceback", "")).strip()
            else "other"
        )
        counts[rc] += 1
    top = counts.most_common(1)[0][0] if counts else "none"
    return {
        "ok": True, "window_runs": len(rows), "non_a1_count": sum(counts.values()),
        "counts": dict(counts), "top_failure_class": top, "wrong_acc": 0,
    }


def audit_zero_hit_context_subsystems(receipts_path: Path = DEFAULT_MICODE_RECEIPTS, *, window: int = 100) -> dict:
    rows = _load_rows(receipts_path, window=window)
    fields = ["bucket1_tkg_200k_hits", "tkg_pack20_hits", "coding_super_tkg_hits", "episodic_fix_hits", "dpo_sidecar_consulted"]
    rates = {}
    zero_bloat = []
    for fld in fields:
        hits = sum(1 for r in rows if (r.get(fld) is True) or (isinstance(r.get(fld), (int, float)) and not isinstance(r.get(fld), bool) and r.get(fld, 0) > 0))
        pct = round(100.0 * hits / len(rows), 3) if rows else 0.0
        rates[fld] = pct
        if pct < 5.0:
            zero_bloat.append(fld)
    return {"ok": True, "window_runs": len(rows), "hit_rates_pct": rates, "zero_hit_bloat": zero_bloat, "wrong_acc": 0}


def _probe_gpu0_util() -> float:
    try:
        out = subprocess.run(
            ["nvidia-smi", "-i", "0", "--query-gpu=utilization.gpu", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=3, check=False)
        if out.returncode == 0 and out.stdout.strip().isdigit():
            return float(out.stdout.strip())
    except Exception:
        pass
    return -1.0


def audit_compute_and_flamegraph(receipts_path: Path = DEFAULT_MICODE_RECEIPTS, *, window: int = 100, gpu0_util=None) -> dict:
    rows = _load_rows(receipts_path, window=window)
    lat = sorted(float(r.get("latency_s", 0.0)) for r in rows if isinstance(r.get("latency_s"), (int, float)))
    p50 = round(lat[(len(lat) - 1) // 2], 4) if lat else 0.0
    p95 = round(lat[min(len(lat) - 1, int(len(lat) * 0.95))], 4) if lat else 0.0
    pre = [float(r.get("preflight_ms", 0.0)) for r in rows if isinstance(r.get("preflight_ms"), (int, float)) and r.get("preflight_ms", 0.0) > 0]
    mean_pf = round(sum(pre) / len(pre), 3) if pre else 0.0
    util = float(gpu0_util) if gpu0_util is not None else _probe_gpu0_util()
    return {"ok": True, "window_runs": len(rows), "p50_latency_s": p50, "p95_latency_s": p95, "mean_preflight_ms": mean_pf, "gpu0_util_pct": util, "wrong_acc": 0}


def audit_canary_vault_contamination(intake_dir: Path = DEFAULT_INTAKE_DIR, canary_dir: Path = DEFAULT_CANARY_DIR, *, sample_limit: int = 2000) -> dict:
    canary_hashes: set[str] = set()

    def _norm(s: str) -> str:
        return " ".join(s.strip().lower().split())

    def _add_text(txt: str) -> None:
        if txt and len(txt) >= 16:
            canary_hashes.add(hashlib.sha256(_norm(txt).encode()).hexdigest())

    if canary_dir and canary_dir.is_dir():
        for f in canary_dir.rglob("*"):
            if not f.is_file() or f.suffix not in (".json", ".jsonl"):
                continue
            try:
                if f.suffix == ".jsonl":
                    for ln in f.open():
                        if not ln.strip():
                            continue
                        try:
                            o = json.loads(ln)
                            _add_text(str(o.get("prompt") or o.get("text") or ""))
                        except json.JSONDecodeError:
                            pass
                else:
                    d = json.loads(f.read_text(encoding="utf-8"))
                    if isinstance(d, list):
                        for it in d:
                            if isinstance(it, dict):
                                _add_text(str(it.get("prompt") or it.get("text") or ""))
                    elif isinstance(d, dict):
                        _add_text(str(d.get("prompt") or d.get("text") or ""))
            except (OSError, json.JSONDecodeError):
                pass
    leaked = 0
    scanned = 0
    if intake_dir and intake_dir.is_dir():
        for f in sorted(intake_dir.glob("*.jsonl")):
            if scanned >= sample_limit:
                break
            if "holdout" in f.name or "canary" in f.name:
                continue
            try:
                for ln in f.open():
                    if scanned >= sample_limit:
                        break
                    if not ln.strip():
                        continue
                    scanned += 1
                    try:
                        row = json.loads(ln)
                        txt = _norm(str(row.get("prompt") or row.get("text") or row.get("response") or ""))
                        if txt and len(txt) >= 16 and hashlib.sha256(txt.encode()).hexdigest() in canary_hashes:
                            leaked += 1
                    except json.JSONDecodeError:
                        pass
            except OSError:
                pass
    return {
        "ok": leaked == 0, "canary_hashes": len(canary_hashes), "scanned_intake_rows": scanned,
        "leak_count": leaked, "contamination_pct": round(100.0 * leaked / max(1, scanned), 4),
        "wrong_acc": 0 if leaked == 0 else 1,
    }


def run_all_compounding_audits(*, intake_dir: Path = DEFAULT_INTAKE_DIR, telemetry_dir: Path = DEFAULT_TELEMETRY_DIR) -> dict:
    dpo_r = telemetry_dir / "QWEN4_35B_LOOPGATE_COUNCIL_DPO_RECEIPT.json" if telemetry_dir else DEFAULT_DPO_RECEIPT
    rec_r = telemetry_dir / "micode_first_receipts.jsonl" if telemetry_dir else DEFAULT_MICODE_RECEIPTS
    a1 = audit_data_consumption_and_snr(intake_dir=intake_dir, dpo_receipt_path=dpo_r)
    a2 = audit_escalation_root_causes(rec_r)
    a3 = audit_zero_hit_context_subsystems(rec_r)
    a4 = audit_compute_and_flamegraph(rec_r)
    a5 = audit_canary_vault_contamination(intake_dir=intake_dir, canary_dir=DEFAULT_CANARY_DIR)
    recs = []
    if a1["low_absorption"]:
        recs.append("CRITICAL: Low absorption ratio < 5.0%; data intake not being compounded into DPO pairs.")
    if a5["leak_count"] > 0:
        recs.append(f"CRITICAL: Train-loop intake leaks canary/holdout set ({a5['leak_count']} rows).")
    if a2["top_failure_class"] != "none":
        recs.append(f"ESCALATION: Top failure class '{a2['top_failure_class']}' ({a2['non_a1_count']} runs).")
    if a3["zero_hit_bloat"]:
        recs.append(f"DEAD CODE: Zero-hit context subsystems: {a3['zero_hit_bloat']}.")
    return {"schema": SCHEMA, "ok": all(a["ok"] for a in (a1, a2, a3, a4, a5)),
            "audits": {"consumption_snr": a1, "root_causes": a2, "zero_hit_bloat": a3,
                       "compute_flamegraph": a4, "canary_contamination": a5},
            "recommendations": recs,
            "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}


def _atomic_write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    tmp.replace(path)


def main(argv: list[str] | None = None) -> int:
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    ap = argparse.ArgumentParser(description=__doc__)
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--self-test", action="store_true", dest="self_test")
    g.add_argument("--run-live", action="store_true", dest="run_live")
    args = ap.parse_args(argv)
    if args.self_test:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            intake = root / "intake"
            intake.mkdir()
            (intake / "row_000.jsonl").write_text("" if False else '{"prompt":"safe public benchmark row 1"}\n{"prompt":"safe public benchmark row 2"}\n{"prompt":"safe public benchmark row 3"}\n')
            dpo = root / "dpo.json"
            dpo.write_text(json.dumps({"train_pairs": 1, "val_pairs": 0}))
            r1 = audit_data_consumption_and_snr(intake, dpo)
            assert r1["ok"] and r1["total_rows"] == 3 and r1["consumed_rows"] == 1
            assert r1["absorption_ratio_pct"] == 33.333 and r1["low_absorption"] is False
            for i in range(100):
                (intake / f"row_{i:03d}.jsonl").write_text(json.dumps({"prompt": f"safe p{i}", "text": f"filler data row {i}"}) + "\n")
            r1b = audit_data_consumption_and_snr(intake, dpo)
            assert r1b["total_rows"] == 100 and r1b["low_absorption"] is True
            rec = root / "r.jsonl"
            rec.write_text(json.dumps({"event": "micode_run", "attempt_1_clean": False, "muse_rescued": True}) + "\n"
                           + json.dumps({"event": "micode_run", "attempt_1_clean": True}) + "\n")
            r2 = audit_escalation_root_causes(rec)
            assert r2["ok"] and r2["top_failure_class"] == "muse_rescued"
            rec.write_text(json.dumps({"event": "micode_run", "coding_super_tkg_hits": 0, "dpo_sidecar_consulted": False}) + "\n"
                           + json.dumps({"event": "micode_run", "coding_super_tkg_hits": 0, "dpo_sidecar_consulted": True}) + "\n")
            r3 = audit_zero_hit_context_subsystems(rec)
            assert r3["ok"] and "coding_super_tkg_hits" in r3["zero_hit_bloat"] and "dpo_sidecar_consulted" not in r3["zero_hit_bloat"]
            rec.write_text(json.dumps({"event": "micode_run", "latency_s": 1.0, "preflight_ms": 200.0}) + "\n"
                           + json.dumps({"event": "micode_run", "latency_s": 2.0, "preflight_ms": 300.0}) + "\n")
            r4 = audit_compute_and_flamegraph(rec, gpu0_util=45.0)
            assert r4["ok"] and r4["p50_latency_s"] == 1.0 and r4["gpu0_util_pct"] == 45.0
            can = root / "can"
            can.mkdir()
            (can / "c.jsonl").write_text('{"prompt":"leaked secret benchmark row"}\n')
            (intake / "train.jsonl").write_text('{"prompt":"safe row 1"}\n{"prompt":"leaked secret benchmark row"}\n')
            rc = audit_canary_vault_contamination(intake, can)
            assert rc["ok"] is False and rc["leak_count"] == 1
            (intake / "train.jsonl").write_text('{"prompt":"safe row 1"}\n{"prompt":"another clean row"}\n')
            rc_clean = audit_canary_vault_contamination(intake, can)
            assert rc_clean["ok"] is True and rc_clean["leak_count"] == 0
        print(json.dumps({"ok": True, "self_test": "pass"}))
        return 0
    report = run_all_compounding_audits()
    _atomic_write_json(DEFAULT_REPORT_OUT, report)
    print(json.dumps(report, indent=2))
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())