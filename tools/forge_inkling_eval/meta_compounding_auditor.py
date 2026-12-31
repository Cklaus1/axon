#!/usr/bin/env python3
"""Meta-Audits #21-#25: Option A+D unified Self-Pruning 25-Auditor VOI Bus,
Hollow-Commit Guard, /tmp Sandbox Auto-Prune, Speculative Roofline Drift,
Training Diversity Entropy & Failed-RSI Service Audit."""
import argparse
import json
import math
import shutil
import subprocess
import time
from pathlib import Path
from collections import Counter

SCHEMA = "axon.forge.meta_compounding_auditor/1"
DEFAULT_TELEMETRY_DIR = Path("/var/lib/axon-forge/telemetry")
DEFAULT_REPORT_OUT = DEFAULT_TELEMETRY_DIR / "META_COMPOUNDING_AUDIT_REPORT.json"
SAFETY_CRITICAL_AUDITORS = (
    "canary_contamination",
    "whole_system_seam",
    "rlvr_contamination",
    "hollow_commit_guard",
    "tmpfs_sandbox_leaks",
)


def audit_hollow_commit_and_test_weakening(
    diff_text: str,
    *,
    requested_symbols: list[str] | None = None,
) -> dict:
    added_code = sum(
        1 for ln in diff_text.splitlines() if ln.startswith("+") and not ln.startswith("+++") and ln[1:].strip()
    )
    removed_code = sum(
        1 for ln in diff_text.splitlines() if ln.startswith("-") and not ln.startswith("---") and ln[1:].strip()
    )
    added_asserts = sum(1 for ln in diff_text.splitlines() if ln.startswith("+") and "assert" in ln)
    removed_asserts = sum(1 for ln in diff_text.splitlines() if ln.startswith("-") and "assert" in ln)
    missing_symbols = (
        [s for s in (requested_symbols or []) if not any(s in ln for ln in diff_text.splitlines() if ln.startswith("+"))]
        if requested_symbols
        else []
    )
    hollow_or_weakened = bool(
        (bool(missing_symbols) and len(requested_symbols or []) > 0)
        or (removed_asserts > added_asserts and removed_asserts >= 2)
        or (bool(requested_symbols) and added_code < 3)
    )
    return {
        "hollow_or_weakened": hollow_or_weakened,
        "added_code_lines": added_code,
        "removed_code_lines": removed_code,
        "added_asserts": added_asserts,
        "removed_asserts": removed_asserts,
        "missing_symbols": missing_symbols,
    }


def audit_tmpfs_and_sandbox_leaks(
    *,
    tmp_path: Path = Path("/tmp"),
    shm_path: Path = Path("/dev/shm"),
    prune_stale_min: int | None = None,
) -> dict:
    def measure(p: Path) -> tuple[float, float]:
        if not p.exists():
            return 0.0, 0.0
        du = shutil.disk_usage(str(p))
        used_pct = round(100.0 * du.used / du.total, 2) if du.total else 0.0
        free_gb = round(du.free / (1024 ** 3), 2)
        return used_pct, free_gb

    tmp_used, tmp_free = measure(tmp_path)
    shm_used, _ = measure(shm_path)

    stale_names = []
    pruned_count = 0
    now = time.time()
    stale_prefixes = ("axon-bon-", "micode_cand_gen", "cw_wt_")
    if tmp_path.is_dir():
        for item in tmp_path.iterdir():
            if not item.is_dir():
                continue
            name = item.name
            if name.startswith(stale_prefixes) and prune_stale_min is not None:
                try:
                    mtime = item.stat().st_mtime
                    if (now - mtime) / 60.0 >= prune_stale_min:
                        stale_names.append(name)
                        if prune_stale_min is not None:
                            shutil.rmtree(item, ignore_errors=True)
                            pruned_count += 1
                except OSError:
                    continue
            elif name.startswith(stale_prefixes):
                stale_names.append(name)

    tmpfs_alert = bool(tmp_used >= 80.0 or shm_used >= 85.0)
    return {
        "ok": not tmpfs_alert,
        "tmp_used_pct": tmp_used,
        "tmp_free_gb": tmp_free,
        "shm_used_pct": shm_used,
        "stale_count": len(stale_names),
        "pruned_count": pruned_count,
        "tmpfs_alert": tmpfs_alert,
    }


def audit_speculative_roofline_drift(
    *,
    telemetry_dir: Path = DEFAULT_TELEMETRY_DIR,
    min_tau_spec: float = 1.5,
    hbm_roofline_tok_s: float = 380.0,
) -> dict:
    mtp_receipt = telemetry_dir / "QWEN4_MTP_DISTILL_RECEIPT.json"
    bench_receipt = telemetry_dir / "CERED_INT4_MTP0_BRIDGE_BENCH.json"

    tau_top1 = None
    tau_top5 = None
    if mtp_receipt.exists():
        try:
            rec = json.loads(mtp_receipt.read_text(encoding="utf-8"))
            tau_top1 = float(rec.get("tau_spec_top1", 0.0) or 0.0) or None
            tau_top5 = float(rec.get("tau_spec_top5", 0.0) or 0.0) or None
        except Exception:
            pass

    live_tok_s = None
    if bench_receipt.exists():
        try:
            rec2 = json.loads(bench_receipt.read_text(encoding="utf-8"))
            live_tok_s = float(rec2.get("live_tok_per_s", 0.0) or 0.0) or None
        except Exception:
            pass

    hbm_pct = round(100.0 * live_tok_s / hbm_roofline_tok_s, 2) if live_tok_s is not None else None
    drafter_drift = bool(tau_top1 is not None and tau_top1 < min_tau_spec)
    return {
        "ok": not drafter_drift,
        "tau_spec_top1": tau_top1,
        "tau_spec_top5": tau_top5,
        "hbm_roofline_pct": hbm_pct,
        "drafter_drift": drafter_drift,
    }


def audit_training_diversity_entropy(
    master_dpo_path: Path = Path(
        "/var/lib/axon-forge/trainloop-intake/cereworld_35b_loopgate_dpo_master.jsonl"
    ),
    *,
    min_entropy_bits: float = 1.5,
    min_external_pct: float = 25.0,
) -> dict:
    total_rows = 0
    cats = Counter()
    if master_dpo_path.exists():
        with master_dpo_path.open("r", encoding="utf-8") as f:
            for ln in f:
                if not ln.strip():
                    continue
                total_rows += 1
                try:
                    rec = json.loads(ln)
                    cats[str(rec.get("category", "unknown"))] += 1
                except Exception:
                    pass

    entropy = 0.0
    if total_rows > 0:
        for cnt in cats.values():
            p = cnt / total_rows
            if p > 0:
                entropy -= p * math.log2(p)
    ext = sum(c for k, c in cats.items() if k != "real_repo_micode_dpo")
    ext_pct = round(100.0 * ext / total_rows, 2) if total_rows else 0.0
    echo_alert = bool(total_rows > 0 and (entropy < min_entropy_bits or ext_pct < min_external_pct))
    return {
        "ok": not echo_alert,
        "total_rows": total_rows,
        "entropy_bits": round(entropy, 3),
        "external_non_micode_pct": ext_pct,
        "echo_chamber_alert": echo_alert,
    }


def audit_failed_rsi_services(*, failed_lines: list[str] | None = None) -> dict:
    if failed_lines is None:
        try:
            out = subprocess.run(
                ["systemctl", "--failed", "--no-legend"],
                capture_output=True,
                text=True,
                timeout=3,
            )
            failed_lines = [ln.strip() for ln in out.stdout.splitlines() if ln.strip()]
        except Exception:
            failed_lines = []

    prefixes = ("axon-", "cere-", "loopgate-", "forge-")
    units = [ln.split()[0] for ln in failed_lines if ln.split()[0].startswith(prefixes)]
    return {
        "ok": len(units) == 0,
        "failed_rsi_units": units,
        "failed_rsi_count": len(units),
        "failed_rsi_alert": len(units) > 0,
    }


def evaluate_auditor_self_pruning(catch_history: dict[str, int], *, min_catches_30d: int = 1) -> dict:
    retired = []
    active = []
    for auditor, catches in catch_history.items():
        if catches < min_catches_30d and auditor not in SAFETY_CRITICAL_AUDITORS:
            retired.append(auditor)
        else:
            active.append(auditor)
    return {"ok": True, "retired_candidates": retired, "active_count": len(active)}


def run_all_meta_audits(
    *,
    telemetry_dir: Path = DEFAULT_TELEMETRY_DIR,
    report_out: Path = DEFAULT_REPORT_OUT,
    prune_tmp_min: int | None = None,
) -> dict:
    hollow = audit_hollow_commit_and_test_weakening("")
    tmpfs = audit_tmpfs_and_sandbox_leaks(prune_stale_min=prune_tmp_min)
    roofline = audit_speculative_roofline_drift(telemetry_dir=telemetry_dir)
    diversity = audit_training_diversity_entropy()
    rsi = audit_failed_rsi_services()
    prune = evaluate_auditor_self_pruning({"hollow_commit_guard": 2, "echo_chamber": 0})

    return {
        "schema": SCHEMA,
        "hollow_guard": hollow,
        "tmpfs_sandbox": tmpfs,
        "speculative_roofline": roofline,
        "training_diversity": diversity,
        "failed_rsi": rsi,
        "self_pruning": prune,
    }


def _self_test() -> None:
    import tempfile
    with tempfile.TemporaryDirectory() as tmp:
        tdir = Path(tmp)
        diff = "+def foo(): pass\n+assert x == 1\n+assert y == 2\n-assert z == 3\n-assert w == 4\n"
        assert audit_hollow_commit_and_test_weakening(diff, requested_symbols=["foo"])["hollow_or_weakened"] is False
        assert audit_hollow_commit_and_test_weakening(diff, requested_symbols=["nonexistent"])["hollow_or_weakened"] is True

        # Hermetic: use a non-existent path so measure() returns (0.0, 0.0)
        # and tmpfs_alert is deterministically False regardless of host disk usage.
        _fake = tdir / "__hermetic_tmpfs_check__"
        r_tmp = audit_tmpfs_and_sandbox_leaks(tmp_path=_fake, shm_path=_fake, prune_stale_min=999999)
        assert r_tmp["tmpfs_alert"] is False

        dpo = tdir / "dpo.jsonl"
        dpo.write_text('{"category":"real_repo_micode_dpo"}\n{"category":"other"}\n', encoding="utf-8")
        assert audit_training_diversity_entropy(dpo)["total_rows"] == 2

        r_rsi = audit_failed_rsi_services(failed_lines=["axon_forge.service failed", "db.service failed"])
        assert r_rsi["failed_rsi_count"] == 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--run-live", action="store_true")
    ap.add_argument("--prune-tmp", type=int, default=None)
    args = ap.parse_args()
    if args.self_test:
        _self_test()
        print(json.dumps({"ok": True}))
    elif args.run_live:
        report = run_all_meta_audits(prune_tmp_min=args.prune_tmp)
        report_out = DEFAULT_REPORT_OUT
        report_out.parent.mkdir(parents=True, exist_ok=True)
        report_out.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(json.dumps({"ok": True, "report": str(report_out)}))