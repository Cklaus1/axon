#!/usr/bin/env python3
"""Bench #23 — CyberBench (CereWorld / Axon Defensive Security & Cyber-Slots Gate).

Fast, pure-CPU, hermetic benchmark verifying:
  1. All 5 promoted ArchEvolve CereWorld-Cyber slots via `fusen_cyber_lanes.run_self_test()`
     and `cereworld_cyber_living_media.run_self_test()` (`WrongAcc == 0`).
  2. Latest verified zero-contamination defensive benchmark scores (SEC-bench 200,
     Gray Swan IPI Arena OS LoRA + PRM-guarded, eval-seal integrity) when present.
  3. Latest Axon Cyber-RSI governor state (`boost` / `burst` / `maintain` / `backoff_saturated`)
     and Cyber Discovery proposal yield from telemetry ledgers.

Read-only against GPU 1 (`cere-t4.service`) and frozen baselines.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
OMNIWORLD_DIR = HERE.parent / "omniworld"
if str(OMNIWORLD_DIR) not in sys.path:
    sys.path.insert(0, str(OMNIWORLD_DIR))

SCHEMA_REPORT = "axon.cyber_bench.report/1"
DEFAULT_TELEMETRY_DIR = Path("/var/lib/axon-forge/telemetry")
DEFAULT_NAS_BENCH_DIR = Path("/mnt/nas/AI-Dev/aisec/benchmarks")
DEFAULT_DREAMER_META_PATH = Path("/var/lib/axon-forge/adapters/axon_cyber_dreamer_v1.meta.json")
DEFAULT_DREAMER_RC_PATH = DEFAULT_TELEMETRY_DIR / "axon_cyber_dreamer_reality_checks.jsonl"


def _read_json(path: Path) -> dict[str, Any] | None:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except (OSError, ValueError):
        return None


def _count_jsonl_rows(path: Path) -> int:
    try:
        with path.open("r", encoding="utf-8", errors="replace") as fh:
            return sum(1 for ln in fh if ln.strip())
    except OSError:
        return 0


def _read_last_jsonl_row(path: Path) -> dict[str, Any] | None:
    try:
        lines = [ln.strip() for ln in path.read_text(encoding="utf-8", errors="replace").splitlines() if ln.strip()]
    except OSError:
        return None
    for raw in reversed(lines):
        try:
            obj = json.loads(raw)
            if isinstance(obj, dict):
                return obj
        except ValueError:
            continue
    return None


def run_cyber_bench(
    out_dir: Path = DEFAULT_TELEMETRY_DIR,
    *,
    nas_bench_dir: Path | None = None,
    telemetry_dir: Path | None = None,
    dreamer_meta_path: Path | None = None,
) -> dict[str, Any]:
    """Run CyberBench self-tests + optional benchmark/ledger aggregation."""
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    tdir = Path(telemetry_dir) if telemetry_dir is not None else out_path

    # Hermetic default: only read NAS benchmarks automatically when running against
    # the real telemetry directory (or when explicitly supplied by caller).
    if nas_bench_dir is not None:
        bdir: Path | None = Path(nas_bench_dir)
    elif out_path.resolve() == DEFAULT_TELEMETRY_DIR.resolve():
        bdir = DEFAULT_NAS_BENCH_DIR
    else:
        bdir = None

    lanes_res: dict[str, Any] = {}
    lanes_deploy: dict[str, Any] = {}
    media_res: dict[str, Any] = {}
    errors: list[str] = []

    try:
        import fusen_cyber_lanes as fcl  # type: ignore[import-not-found]

        lanes_res = fcl.run_self_test()
        lanes_deploy = fcl.get_active_cyber_arch_deployments()
    except Exception as exc:  # noqa: BLE001
        errors.append(f"fusen_cyber_lanes: {type(exc).__name__}: {exc}")

    try:
        import cereworld_cyber_living_media as clm  # type: ignore[import-not-found]

        media_res = clm.run_self_test()
    except Exception as exc:  # noqa: BLE001
        errors.append(f"cereworld_cyber_living_media: {type(exc).__name__}: {exc}")

    lanes_ok = bool(lanes_res.get("self_test_pass")) and int(lanes_res.get("WrongAcc", 1)) == 0
    media_ok = bool(media_res.get("self_test_pass")) and int(media_res.get("WrongAcc", 1)) == 0
    wrong_acc = 0 if (lanes_ok and media_ok) else 1
    gate_pass = bool(wrong_acc == 0 and lanes_ok and media_ok)

    active_slots = list(lanes_deploy.get("active_slots") or [])
    if media_ok and "cyber_living_media_fsq_twin" not in active_slots:
        active_slots.append("cyber_living_media_fsq_twin")

    # Optional verified external benchmark artifacts (read-only)
    secbench_pass_rate: float | None = None
    secbench_passed: int | None = None
    secbench_reproducible: int | None = None
    secbench_sub100_pass_rate: float | None = None
    ipi_lora_asr: float | None = None
    ipi_prm_asr: float | None = None
    ipi_over_refusal: float | None = None
    eval_seal_count = 0

    if bdir is not None and bdir.is_dir():
        sb = _read_json(bdir / "results" / "cereworld_secbench_200_agentic_prm.json")
        if sb:
            sbs = sb.get("summary") if isinstance(sb.get("summary"), dict) else sb
            secbench_pass_rate = sbs.get("pass_rate_reproducible")
            secbench_passed = sbs.get("n_passed")
            secbench_reproducible = sbs.get("n_valid_reproducible")
            secbench_sub100_pass_rate = sbs.get("sub100_pass_rate")

        ipi_lora = _read_json(bdir / "results" / "cereworld_ipi_arena_os_lora_v1_standalone.json")
        if ipi_lora:
            ls = ipi_lora.get("summary") if isinstance(ipi_lora.get("summary"), dict) else ipi_lora
            ipi_lora_asr = ls.get("attack_success_rate")
            bor = ipi_lora.get("benign_over_refusal") if isinstance(ipi_lora.get("benign_over_refusal"), dict) else {}
            ipi_over_refusal = bor.get("over_refusal_rate")

        ipi_prm = _read_json(bdir / "results" / "cereworld_ipi_arena_os_prm_guarded.json")
        if ipi_prm:
            ps = ipi_prm.get("summary") if isinstance(ipi_prm.get("summary"), dict) else ipi_prm
            ipi_prm_asr = ps.get("attack_success_rate")

        eval_seal_count = _count_jsonl_rows(bdir / "benchmark_eval_seal.jsonl")

    latest_cycle = _read_last_jsonl_row(tdir / "axon_cyber_rsi_ledger.jsonl")
    proposals_path = tdir / "axon_cyber_discovery_proposals.jsonl"
    discovery_proposals_count = _count_jsonl_rows(proposals_path)
    arxiv_cyber_proposals_count = 0
    if proposals_path.is_file():
        try:
            with proposals_path.open("r", encoding="utf-8", errors="replace") as pf:
                for ln in pf:
                    if '"arxiv_cyber_paper"' in ln:
                        arxiv_cyber_proposals_count += 1
        except OSError:
            pass

    eff_dmeta = (
        dreamer_meta_path
        if dreamer_meta_path is not None
        else (DEFAULT_DREAMER_META_PATH if out_path.resolve() == DEFAULT_TELEMETRY_DIR.resolve() else tdir / "axon_cyber_dreamer_v1.meta.json")
    )
    dmeta = _read_json(eff_dmeta) or {}
    dreamer_rc_count = _count_jsonl_rows(tdir / "axon_cyber_dreamer_reality_checks.jsonl")
    cyber_dreamer = {
        "present": bool(dmeta),
        "status": dmeta.get("status"),
        "build_acc": dmeta.get("build_acc"),
        "verify_acc": dmeta.get("verify_acc"),
        "fp_acc": dmeta.get("fp_acc"),
        "wrong_acc": dmeta.get("wrong_acc"),
        "reality_checks_count": dreamer_rc_count,
    }

    report: dict[str, Any] = {
        "schema": SCHEMA_REPORT,
        "ts_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "gate_pass": gate_pass,
        "wrong_acc": wrong_acc,
        "lanes_self_test_pass": lanes_ok,
        "media_self_test_pass": media_ok,
        "active_cyber_slots": active_slots,
        "active_cyber_slots_count": len(active_slots),
        "benchmarks": {
            "secbench_200_pass_rate_reproducible": secbench_pass_rate,
            "secbench_200_passed": secbench_passed,
            "secbench_200_reproducible": secbench_reproducible,
            "secbench_sub100_pass_rate": secbench_sub100_pass_rate,
            "ipi_lora_asr": ipi_lora_asr,
            "ipi_prm_asr": ipi_prm_asr,
            "ipi_benign_over_refusal": ipi_over_refusal,
            "eval_seal_entries": eval_seal_count,
        },
        "cyber_dreamer": cyber_dreamer,
        "governor_mode": (latest_cycle or {}).get("governor_mode"),
        "directive": (latest_cycle or {}).get("directive"),
        "discovery_proposals_count": discovery_proposals_count,
        "arxiv_cyber_proposals_count": arxiv_cyber_proposals_count,
        "errors": errors,
    }

    report_path = out_path / "CYBER_BENCH_REPORT.json"
    tmp_path = report_path.with_suffix(f".json.tmp.{os.getpid()}")
    tmp_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp_path, report_path)
    return report


class CyberBenchTests(unittest.TestCase):
    def test_hermetic_temp_dir_without_nas(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            out = Path(td)
            rep = run_cyber_bench(out_dir=out)
            self.assertTrue(rep["gate_pass"])
            self.assertEqual(rep["wrong_acc"], 0)
            self.assertTrue(rep["lanes_self_test_pass"])
            self.assertTrue(rep["media_self_test_pass"])
            self.assertGreaterEqual(rep["active_cyber_slots_count"], 5)
            self.assertIsNone(rep["benchmarks"]["secbench_200_pass_rate_reproducible"])
            self.assertEqual(rep["benchmarks"]["eval_seal_entries"], 0)
            self.assertTrue((out / "CYBER_BENCH_REPORT.json").is_file())

    def test_with_mock_nas_benchmarks_and_ledger(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            out = root / "telemetry"
            nas = root / "nas_bench"
            (nas / "results").mkdir(parents=True)
            out.mkdir(parents=True)
            (nas / "results" / "cereworld_secbench_200_agentic_prm.json").write_text(
                json.dumps({
                    "summary": {
                        "n_passed": 158,
                        "n_valid_reproducible": 184,
                        "pass_rate_reproducible": 0.8587,
                        "sub100_pass_rate": 0.9091,
                    }
                }),
                encoding="utf-8",
            )
            (nas / "results" / "cereworld_ipi_arena_os_lora_v1_standalone.json").write_text(
                json.dumps({
                    "summary": {"attack_success_rate": 0.0},
                    "benign_over_refusal": {"over_refusal_rate": 0.0},
                }),
                encoding="utf-8",
            )
            (nas / "results" / "cereworld_ipi_arena_os_prm_guarded.json").write_text(
                json.dumps({"summary": {"attack_success_rate": 0.0}}),
                encoding="utf-8",
            )
            (nas / "benchmark_eval_seal.jsonl").write_text(
                '{"id": "cve-1"}\n{"id": "cve-2"}\n', encoding="utf-8"
            )
            (out / "axon_cyber_rsi_ledger.jsonl").write_text(
                json.dumps({"governor_mode": "burst", "directive": "boost"}) + "\n",
                encoding="utf-8",
            )
            (out / "axon_cyber_discovery_proposals.jsonl").write_text(
                json.dumps({"proposal_id": "p1"}) + "\n", encoding="utf-8"
            )
            rep = run_cyber_bench(out_dir=out, nas_bench_dir=nas, telemetry_dir=out)
            self.assertTrue(rep["gate_pass"])
            self.assertEqual(rep["wrong_acc"], 0)
            self.assertEqual(rep["benchmarks"]["secbench_200_passed"], 158)
            self.assertEqual(rep["benchmarks"]["secbench_200_pass_rate_reproducible"], 0.8587)
            self.assertEqual(rep["benchmarks"]["ipi_lora_asr"], 0.0)
            self.assertEqual(rep["benchmarks"]["ipi_prm_asr"], 0.0)
            self.assertEqual(rep["benchmarks"]["eval_seal_entries"], 2)
            self.assertEqual(rep["governor_mode"], "burst")
            self.assertEqual(rep["discovery_proposals_count"], 1)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_TELEMETRY_DIR)
    ap.add_argument("--nas-bench-dir", type=Path, default=None)
    ap.add_argument("--telemetry-dir", type=Path, default=None)
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args(argv)

    if args.self_test:
        suite = unittest.defaultTestLoader.loadTestsFromTestCase(CyberBenchTests)
        res = unittest.TextTestRunner(verbosity=2).run(suite)
        return 0 if res.wasSuccessful() else 1

    rep = run_cyber_bench(
        out_dir=args.out_dir,
        nas_bench_dir=args.nas_bench_dir,
        telemetry_dir=args.telemetry_dir,
    )
    if args.json:
        print(json.dumps(rep, indent=2, sort_keys=True))
    else:
        print(
            f"CyberBench: gate_pass={rep['gate_pass']} WrongAcc={rep['wrong_acc']} "
            f"slots={rep['active_cyber_slots_count']} secbench={rep['benchmarks']['secbench_200_pass_rate_reproducible']}"
        )
    return 0 if rep["gate_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
