#!/usr/bin/env python3
"""Axon Frontier Math Continuous RSI Discovery Loop (AXON-PROOF-AI-0.2 / AXON-MATH-RSI-GOAL-1.0).

Drives the native compiled `axon-proof` binary continuously across 5 high-impact domains:
  1. ai_arch       — AI / ArchEvolve / Cere / Qwen / ModelGraph math bounds
  2. rsi_os        — RSI / Alignment / Axon OS / LoopGate / MiCode invariants
  3. cyber_crypto  — Defensive crypto proofs (S-box LRAT, F_p C3, Bezout) + LLL/O1 hole detection
  4. axon_metal    — CuTe swizzle bijectivity, bounds elision, Layer-0 -> ByteProofCertificate
  5. frontier_math — Sharp SOS inequalities, Ramsey/PHP LRAT, + live arXiv queue scan

Safety invariants:
  - 100% CPU-only; never touches GPU 1 (`cere-t4.service`) or frozen baselines.
  - Persistent storage strictly under `/var/lib/axon-math/` (never `/tmp` tmpfs; P-I7).
  - Taint-free SFT harvest (`OS-I9`): only `layer0_verified && non_trivial && wrong_acc == 0`.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import time
from datetime import datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

ET_TZ = ZoneInfo("America/New_York")
SCHEMA = "axon.math.frontier_rsi_daemon/1"

DEFAULT_AMDB = Path("/var/lib/axon-math/amdb/axon-math.amdb")
DEFAULT_DISCOVERIES = Path("/var/lib/axon-math/discoveries/frontier_theorems.jsonl")
DEFAULT_EXPORTS_DIR = Path("/var/lib/axon-math/exports")
DEFAULT_RECEIPT = Path("/var/lib/axon-forge/telemetry/AXON_MATH_FRONTIER_RSI_RECEIPT.json")
DEFAULT_LOCAL_RECEIPT = Path("/var/lib/axon-math/receipts/LATEST_FRONTIER_RSI_RECEIPT.json")
DEFAULT_SFT_OUT = Path("/var/lib/axon-forge/trainloop-intake/axon_math_frontier_sft.jsonl")

CANDIDATE_BINS = (
    Path("/usr/local/bin/axon-proof"),
    Path("/home/cklaus/projects/axon/target/release/axon-proof"),
    Path("/home/cklaus/projects/axon/target/debug/axon-proof"),
)

FROZEN_BASELINES = (
    "axon_tools_perf_baseline.json",
    "trainbench_baseline.json",
    "trainbench_track_b_baseline.json",
)


def _guard_not_frozen(path: Path) -> None:
    name = path.name.lower()
    if name in FROZEN_BASELINES:
        raise RuntimeError(f"Refusing to touch frozen baseline: {path}")


def find_axon_proof_bin() -> Path:
    env_bin = os.environ.get("AXON_PROOF_BIN")
    if env_bin and Path(env_bin).is_file():
        return Path(env_bin)
    for p in CANDIDATE_BINS:
        if p.is_file():
            return p
    raise FileNotFoundError(
        "axon-proof binary not found; build with `cargo build --release -p axon-proof-engine`"
    )


def _run_json(cmd: list[str], timeout_s: float = 120.0) -> dict[str, Any]:
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_s, check=False)
    if res.returncode != 0:
        raise RuntimeError(f"cmd failed rc={res.returncode}: {cmd}\nstderr={res.stderr[:500]}")
    return json.loads(res.stdout)


def _load_seen_keys(jsonl_path: Path) -> set[str]:
    seen: set[str] = set()
    if not jsonl_path.exists():
        return seen
    with jsonl_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
                key = f"{rec.get('id', '')}::{rec.get('cert_digest', '')}"
                seen.add(key)
            except json.JSONDecodeError:
                continue
    return seen


def run_cycle(
    amdb_path: Path,
    discoveries_path: Path,
    exports_dir: Path,
    receipt_path: Path,
    local_receipt_path: Path,
    sft_out_path: Path,
    seed: int | None = None,
    run_bench: bool = True,
) -> dict[str, Any]:
    for p in (amdb_path, discoveries_path, receipt_path, local_receipt_path, sft_out_path):
        _guard_not_frozen(p)

    bin_path = find_axon_proof_bin()
    amdb_path.parent.mkdir(parents=True, exist_ok=True)
    discoveries_path.parent.mkdir(parents=True, exist_ok=True)
    exports_dir.mkdir(parents=True, exist_ok=True)
    receipt_path.parent.mkdir(parents=True, exist_ok=True)
    local_receipt_path.parent.mkdir(parents=True, exist_ok=True)
    sft_out_path.parent.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    if not amdb_path.exists():
        _run_json([str(bin_path), "init-db", str(amdb_path)])

    cycle_seed = seed if seed is not None else int(time.time())
    cycle = _run_json([str(bin_path), "rsi-cycle", str(amdb_path), str(cycle_seed)])

    # Hard soundness gate: refuse harvest if wrong_acc != 0!
    if int(cycle.get("wrong_acc", 1)) != 0:
        raise RuntimeError(f"SOUNDNESS GATE FAILURE: wrong_acc={cycle.get('wrong_acc')}")

    seen = _load_seen_keys(discoveries_path)
    new_discoveries = 0
    new_sft = 0
    ts_et = datetime.now(ET_TZ).strftime("%Y-%m-%d %H:%M:%S %Z")

    with discoveries_path.open("a", encoding="utf-8") as disc_fh, sft_out_path.open(
        "a", encoding="utf-8"
    ) as sft_fh:
        for d in cycle.get("discoveries", []):
            key = f"{d.get('id', '')}::{d.get('cert_digest', '')}"
            if key in seen:
                continue
            seen.add(key)
            rec = {**d, "ts_et": ts_et, "cycle_seed": cycle_seed}
            disc_fh.write(json.dumps(rec, sort_keys=True) + "\n")
            new_discoveries += 1

            # Export clean Lean 4 file for independent dual-kernel verification (P-I10)
            lean_src = d.get("lean4_export")
            if lean_src:
                safe = "".join(c if (c.isalnum() or c in "_-") else "_" for c in d.get("id", "thm"))
                (exports_dir / f"{safe}.lean").write_text(lean_src, encoding="utf-8")

            # OS-I9 taint-gated SFT harvest: only Layer-0 verified & non-trivial records!
            if d.get("layer0_verified") and d.get("non_trivial") and d.get("kind") in (
                "THEOREM_PROVED",
                "CRYPTO_HOLE_FOUND",
                "METAL_CERTIFIED",
            ):
                sft_rec = {
                    "schema": "axon.math.frontier_sft/1",
                    "domain": d.get("domain"),
                    "kind": d.get("kind"),
                    "id": d.get("id"),
                    "goal_statement": d.get("statement"),
                    "verified_method": d.get("method"),
                    "cert_digest": d.get("cert_digest"),
                    "witness": d.get("witness"),
                    "lean4_export": lean_src,
                    "taint": "verified_clean_layer0",
                    "sha256": hashlib.sha256(key.encode()).hexdigest(),
                    "ts_et": ts_et,
                }
                sft_fh.write(json.dumps(sft_rec, sort_keys=True) + "\n")
                new_sft += 1

    bench_report = _run_json([str(bin_path), "bench", str(amdb_path)]) if run_bench else None
    if bench_report and int(bench_report.get("wrong_acc", 1)) != 0:
        raise RuntimeError(f"BENCH SOUNDNESS GATE FAILURE: wrong_acc={bench_report.get('wrong_acc')}")

    summary = {
        "schema": SCHEMA,
        "ts_et": ts_et,
        "axon_proof_bin": str(bin_path),
        "amdb_path": str(amdb_path),
        "amdb_decls": cycle.get("amdb_decls"),
        "amdb_merkle_root": cycle.get("amdb_merkle_root"),
        "coherence_ok": cycle.get("coherence_ok"),
        "cycle_seed": cycle_seed,
        "theorems_proved": cycle.get("theorems_proved"),
        "conjectures_disproved": cycle.get("conjectures_disproved"),
        "crypto_holes_found": cycle.get("crypto_holes_found"),
        "metal_bundles_certified": cycle.get("metal_bundles_certified"),
        "vacuous_rejected": cycle.get("vacuous_rejected"),
        "arxiv_queue_files_seen": cycle.get("arxiv_queue_files_seen"),
        "domain_counts": cycle.get("domain_counts"),
        "new_discoveries_logged": new_discoveries,
        "total_unique_discoveries": len(seen),
        "new_sft_harvested": new_sft,
        "wrong_acc": 0,
        "bench": bench_report,
        "wall_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }

    payload = json.dumps(summary, indent=2, sort_keys=True) + "\n"
    for out_p in (receipt_path, local_receipt_path):
        tmp_p = out_p.with_suffix(".json.tmp")
        tmp_p.write_text(payload, encoding="utf-8")
        tmp_p.replace(out_p)

    return summary


def self_test() -> int:
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        rep = run_cycle(
            amdb_path=root / "test.amdb",
            discoveries_path=root / "discoveries.jsonl",
            exports_dir=root / "exports",
            receipt_path=root / "receipt.json",
            local_receipt_path=root / "local_receipt.json",
            sft_out_path=root / "sft.jsonl",
            seed=7,
            run_bench=True,
        )
        assert rep["wrong_acc"] == 0
        assert rep["coherence_ok"] is True
        assert rep["theorems_proved"] >= 15
        assert rep["crypto_holes_found"] >= 2
        assert rep["metal_bundles_certified"] >= 1
        assert rep["vacuous_rejected"] == 1
        assert rep["bench"]["wrong_acc"] == 0
        assert rep["bench"]["o1_falsify_recall_pct"] == 100.0
        print(json.dumps({"self_test": "PASS", "summary": rep}, indent=2))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Axon Frontier Math Continuous RSI Discovery Loop")
    ap.add_argument("--self-test", action="store_true", help="Run hermetic temp-dir self-test")
    ap.add_argument("--seed", type=int, default=None, help="Deterministic cycle seed")
    ap.add_argument("--no-bench", action="store_true", help="Skip FrontierMathBench in this cycle")
    args = ap.parse_args()

    if args.self_test:
        return self_test()

    rep = run_cycle(
        amdb_path=DEFAULT_AMDB,
        discoveries_path=DEFAULT_DISCOVERIES,
        exports_dir=DEFAULT_EXPORTS_DIR,
        receipt_path=DEFAULT_RECEIPT,
        local_receipt_path=DEFAULT_LOCAL_RECEIPT,
        sft_out_path=DEFAULT_SFT_OUT,
        seed=args.seed,
        run_bench=not args.no_bench,
    )
    print(json.dumps(rep, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
