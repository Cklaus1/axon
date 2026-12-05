#!/usr/bin/env python3
"""Unit tests for `cere_math_rsi_runner.py` (100% pure CPU, zero mutations to /var/lib/axon-forge)."""

from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import cere_math_rsi_runner as cmr  # noqa: E402


class TestCereMathRSIRunner(unittest.TestCase):
    def test_self_test_passes(self) -> None:
        res = cmr.run_self_tests()
        self.assertEqual(res["self_test"], "PASS")
        self.assertGreaterEqual(res["tests_run"], 3)
        self.assertEqual(res["failures"], 0)
        self.assertEqual(res["errors"], 0)

    def test_regression_thresholds_exact_boundaries(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            base_path = Path(td) / "cere_math_perf_baseline.json"
            base_path.write_text(
                json.dumps(
                    {
                        "schema": cmr.SCHEMA_BASELINE,
                        "benchmarks": {
                            "fast_op": {"median_ms": 1.0},
                            "medium_op": {"median_ms": 10.0},
                            "slow_op": {"median_ms": 20.0},
                        },
                    }
                ),
                encoding="utf-8",
            )
            # fast_op: +40% (+0.4ms <= 0.5ms) -> NOT regressed
            # medium_op: +15.0% (+1.5ms, not > 15%) -> NOT regressed
            # slow_op: +16.0% (+3.2ms > 0.5ms AND > 15%) -> REGRESSED
            cmp_res = cmr.compare_benchmarks_against_baseline(
                [
                    {"name": "fast_op", "median_ms": 1.4, "p95_ms": 1.5, "ops_per_sec": 714.0},
                    {"name": "medium_op", "median_ms": 11.5, "p95_ms": 12.0, "ops_per_sec": 86.9},
                    {"name": "slow_op", "median_ms": 23.2, "p95_ms": 24.0, "ops_per_sec": 43.1},
                ],
                baseline_path=base_path,
                now_utc_iso="2026-12-05T01:00:00Z",
                now_et_str="2026-12-04 20:00:00 EST",
            )
            by_name = {r["name"]: r for r in cmp_res["rows"]}
            self.assertEqual(by_name["fast_op"]["verdict"], "PASS")
            self.assertEqual(by_name["medium_op"]["verdict"], "PASS")
            self.assertEqual(by_name["slow_op"]["verdict"], "REGRESSED")
            self.assertTrue(cmp_res["cere_math_perf_regression"])
            self.assertEqual(cmp_res["overall_verdict"], "REGRESSED")

    def test_verify_failure_suppresses_rlvr_export_and_sets_failed_status(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            models_dir = root / "models"
            models_dir.mkdir()

            def fail_runner(argv: list[str], timeout_s: int) -> dict:
                _ = timeout_s
                if argv[1] == "verify-all":
                    return {
                        "ok": False,
                        "returncode": 5,
                        "stdout": json.dumps({"all_pass": False, "s2a_all_pass": False, "models": []}),
                        "stderr": "gate_failed",
                        "wall_ms": 2.0,
                    }
                return {
                    "ok": True,
                    "returncode": 0,
                    "stdout": json.dumps(
                        {"schema": cmr.SCHEMA_BENCH, "benchmarks": [{"name": "doctor", "median_ms": 1.0}]}
                    ),
                    "stderr": "",
                    "wall_ms": 2.0,
                }

            c = cmr.run_cycle(
                bin_path=Path("/fake/cere-math"),
                models_dir=models_dir,
                telemetry_out=root / "t.jsonl",
                baseline_path=root / "cere_math_perf_baseline.json",
                ledger_path=root / "l.jsonl",
                report_path=root / "R.md",
                rlvr_out=root / "rlvr.jsonl",
                dry_run=False,
                runner=fail_runner,
            )
            self.assertEqual(c["status"], "failed_verify")
            self.assertFalse(c["verify_all_pass"])
            self.assertEqual(c["rlvr_pairs_appended"], 0)

    def test_live_binary_dry_run_if_present(self) -> None:
        if not (cmr.DEFAULT_CERE_MATH_BIN.is_file() and os.access(cmr.DEFAULT_CERE_MATH_BIN, os.X_OK)):
            self.skipTest("live cere-math binary not present")
        if not cmr.DEFAULT_MODELS_DIR.is_dir():
            self.skipTest("live models dir not present")
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            c = cmr.run_cycle(
                bin_path=cmr.DEFAULT_CERE_MATH_BIN,
                models_dir=cmr.DEFAULT_MODELS_DIR,
                telemetry_out=root / "t.jsonl",
                baseline_path=root / "cere_math_perf_baseline.json",
                ledger_path=root / "l.jsonl",
                report_path=root / "R.md",
                rlvr_out=root / "rlvr.jsonl",
                iters=2,
                dry_run=True,
            )
            self.assertEqual(c["status"], "dry_run_ok")
            self.assertTrue(c["verify_all_pass"])
            self.assertTrue(c["s2a_all_pass"])
            self.assertGreaterEqual(c["models_verified"], 3)
            self.assertGreaterEqual(c["rlvr_export"]["would_append_new"], 5)
            # Zero files written in dry_run
            self.assertEqual(list(root.iterdir()), [])


if __name__ == "__main__":
    unittest.main()
