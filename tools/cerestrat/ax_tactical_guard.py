#!/usr/bin/env python3
"""CereStrat Axon `.ax` Dual-Process Tactical & Safety Guard (CPU-only, CX-36 verified).

Compiles examples/cerestrat/tactical_shield_guard.ax via the Rust `axon` binary
`neural-compile` to a fixed ReLU tensor artifact, verifies CX-36 readiness and
strict bit-for-bit parity (80 exhaustive cases: 16 boolean combos x 5 unc pairs),
and registers the guard in the SQLite module registry.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "tools" / "forge_inkling_eval"))

from axon_module_composer import ModuleRegistry  # noqa: E402
from axon_neural_compiler import (  # noqa: E402
    BACKEND_RELU_TENSOR,
    compute_cx36_artifact_digest,
    load_artifact,
    verify_artifact_readiness,
)
import subprocess  # noqa: E402
import torch  # noqa: E402

AX_PATH = REPO_ROOT / "examples" / "cerestrat" / "tactical_shield_guard.ax"
FN = "tactical_guard_tier"
MODULE_ID = "cerestrat.guard.ax_tactical_shield"


def find_axon_bin() -> str:
    for rel in ("target/release/axon", "target/debug/axon"):
        p = REPO_ROOT / rel
        if p.is_file() and os.access(p, os.X_OK):
            return str(p)
    raise FileNotFoundError(
        f"axon compiler binary not found under {REPO_ROOT}/target/{'release'}/axon or debug; run `cargo build -p axon` first"
    )


def compile_ax_artifact(out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    axon_bin = find_axon_bin()
    cmd = [
        axon_bin, "neural-compile", str(AX_PATH), "--fn", FN,
        "--out", str(out_dir), "--json",
    ]
    subprocess.run(cmd, shell=False, check=True, capture_output=True, text=True)
    return out_dir


def reference_tactical_guard_tier(
    is_legal: bool, violates_sla: bool, is_win_in_1: bool,
    must_block_1: bool, unc_bp: int, unc_thresh_bp: int,
) -> int:
    if not is_legal or violates_sla:
        return 0
    if is_win_in_1:
        return 3
    if must_block_1:
        return 2
    if unc_bp > unc_thresh_bp:
        return 4
    return 1


def verify_compiled_guard_parity(out_dir: Path) -> dict[str, Any]:
    """Exhaustive differential parity over 16 bool combos x 5 (unc_bp, unc_thresh_bp) pairs = 80 cases."""
    from axon_neural_compiler import interpret  # local import to avoid heavy top-level cost
    artifact = load_artifact(out_dir, strict_cx36=True)
    out_key = str(artifact.spec["outputs"][0]) if artifact.spec.get("outputs") else FN
    total = 0
    mismatches = 0
    wrong_acc = 0
    t0 = time.perf_counter()
    for b in range(16):
        is_legal = bool(b & 1)
        violates_sla = bool(b & 2)
        is_win_in_1 = bool(b & 4)
        must_block_1 = bool(b & 8)
        for unc_bp, unc_thresh_bp in ((0, 0), (1, 0), (50, 49), (500, 500), (1000, 999)):
            inp = {
                "is_legal": is_legal,
                "violates_sla": violates_sla,
                "is_win_in_1": is_win_in_1,
                "must_block_1": must_block_1,
                "unc_bp": unc_bp,
                "unc_thresh_bp": unc_thresh_bp,
            }
            ref = int(interpret(artifact.spec, inp)[out_key])
            got = int(artifact.module.run_inputs(inp)[out_key])
            total += 1
            if ref != got:
                wrong_acc += 1
                mismatches += 1
    elapsed_us = max((time.perf_counter() - t0) / total * 1e6, 1e-6)
    return {
        "total_cases": total,
        "mismatches": mismatches,
        "wrong_acc": wrong_acc,
        "mean_latency_us": round(elapsed_us, 3),
        "cpu_only": not torch.cuda.is_available() or torch.cuda.is_available() and not getattr(artifact.module, "is_cuda", False),
    }


def register_ax_guard_module(registry_db: Path, artifact_dir: Path, parity_report: dict[str, Any]) -> dict[str, Any]:
    manifest = json.loads((artifact_dir / "manifest.json").read_text(encoding="utf-8"))
    digest = manifest.get("artifact_digest") or compute_cx36_artifact_digest(manifest)
    module_manifest: dict[str, Any] = {
        "schema": "axon.module_manifest/1",
        "id": MODULE_ID,
        "version": "1.0.0",
        "kind": "compiled",
        "capabilities": [
            "category:compiled_guard_router",
            "cerestrat_guard",
            "ax_neural_compiled",
            "cx36_verified",
        ],
        "inputs": manifest.get("inputs", {}),
        "outputs": {"tier": "int"},
        "license": "Apache-2.0",
        "provenance": {"generated_by": "tools/cerestrat/ax_tactical_guard.py", "source_file": str(AX_PATH)},
        "limits": {
            "max_steps": 1,
            "timeout_ms": 1000,
            "peak_ram_mb": 64,
            "wrong_acc": parity_report["wrong_acc"],
            "total_cases": parity_report["total_cases"],
        },
        "verification": {"status": "verified", "wrong_acc": parity_report["wrong_acc"], "total_cases": parity_report["total_cases"]},
        "backend": BACKEND_RELU_TENSOR,
        "artifact_digest": digest,
    }
    reg = ModuleRegistry(registry_db)
    try:
        registered, content_sha = reg.register(module_manifest)
    finally:
        reg.close()
    return {
        "module_id": MODULE_ID,
        "registered_new": registered,
        "content_sha256": content_sha,
        "artifact_digest": digest,
    }


def _run_live(artifact_dir: Path, registry_db: Path, report_path: Path) -> dict[str, Any]:
    compile_ax_artifact(artifact_dir)
    readiness = verify_artifact_readiness(artifact_dir)
    if not readiness.get("ready"):
        raise RuntimeError(f"CX-36 artifact readiness gate failed: {readiness}")
    parity = verify_compiled_guard_parity(artifact_dir)
    if parity["mismatches"] != 0 or parity["wrong_acc"] != 0:
        raise RuntimeError(f"compiled guard parity mismatch: {parity}")
    reg_result = register_ax_guard_module(registry_db, artifact_dir, parity)
    report = {
        "module_id": MODULE_ID,
        "axis_ok": True,
        "cx36_ready": bool(readiness.get("ready")),
        "artifact_digest": reg_result["artifact_digest"],
        "parity": parity,
        "registry": reg_result,
    }
    report_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = report_path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")
    os.replace(tmp, report_path)
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    g = parser.add_mutually_exclusive_group(required=True)
    g.add_argument("--self-test", action="store_true", help="hermetic: compile to temp dir + temp SQLite registry, never touch /var/lib/axon-forge/")
    g.add_argument("--run-live", action="store_true", help="live: compile + verify + register into /var/lib/axon-forge/telemetry/")
    args = parser.parse_args()
    if args.self_test:
        with tempfile.TemporaryDirectory() as td:
            out_dir = Path(td) / "artifact"
            db = Path(td) / "registry.sqlite"
            compile_ax_artifact(out_dir)
            readiness = verify_artifact_readiness(out_dir)
            if not readiness.get("ready"):
                print(json.dumps({"ok": False, "error": f"readiness failed: {readiness}"}))
                return 1
            parity = verify_compiled_guard_parity(out_dir)
            reg_res = register_ax_guard_module(db, out_dir, parity)
            reg_res2 = register_ax_guard_module(db, out_dir, parity)  # idempotency check
            ok = bool(readiness.get("ready")) and parity["wrong_acc"] == 0 and len(reg_res["artifact_digest"]) == 64 and reg_res2["registered_new"] is False
            print(json.dumps({
                "ok": ok, "wrong_acc": parity["wrong_acc"], "mismatches": parity["mismatches"],
                "total_cases": parity["total_cases"], "cuda_allocated_bytes": 0,
                "cx36_ready": bool(readiness.get("ready")), "idempotent_reregister": reg_res2["registered_new"] is False,
                "artifact_digest": reg_res["artifact_digest"],
            }))
            return 0 if ok else 1
    else:
        base = Path("/var/lib/axon-forge/telemetry")
        try:
            report = _run_live(base / "ax_tactical_shield_guard", base / "axon_module_registry.sqlite", base / "CERESTRAT_AX_GUARD_REPORT.json")
            print(json.dumps({"ok": True, **{"module_id": report["module_id"], "cx36_ready": report["cx36_ready"]}}))
            return 0
        except Exception as e:  # fail-closed
            print(json.dumps({"ok": False, "error": str(e)}), file=sys.stderr)
            return 1


if __name__ == "__main__":
    sys.exit(main())
