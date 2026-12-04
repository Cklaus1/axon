#!/usr/bin/env python3
"""Unit and integration tests for axon_selfbench."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import axon_selfbench as sb  # noqa: E402


def _make_record(
    bench_id: str = "demo_bench",
    tier: str = "axon-vm",
    tool: str = "axon",
    status: str = "ok",
    wall_ms: float | None = 100.0,
    correctness_ok: bool = True,
    wrong_acc: int = 0,
) -> dict:
    return sb.BenchRecord(
        bench_id=bench_id,
        tier=tier,
        tool=tool,
        status=status,
        git_sha="deadbeef1234",
        binary_path="/usr/local/bin/demo",
        trials=3,
        wall_ms_median=wall_ms,
        wall_ms_p95=(wall_ms * 1.05) if wall_ms is not None else None,
        wall_ms_min=(wall_ms * 0.95) if wall_ms is not None else None,
        throughput=(1000.0 / wall_ms) if wall_ms else None,
        throughput_unit="ops/s" if wall_ms else None,
        instructions_u=123456,
        cycles_u=65432,
        peak_rss_kb=4096,
        correctness_ok=correctness_ok,
        wrong_acc=wrong_acc,
        notes="synthetic test record",
    ).to_dict()


class TestSchemaAndMath(unittest.TestCase):
    def test_schema_validation_valid_and_invalid(self) -> None:
        good = _make_record()
        self.assertEqual(sb.validate_record_schema(good), [])

        missing = dict(good)
        del missing["peak_rss_kb"]
        errs = sb.validate_record_schema(missing)
        self.assertTrue(any("peak_rss_kb" in e for e in errs))

        bad_status = dict(good, status="unknown")
        self.assertTrue(any("invalid status" in e for e in sb.validate_record_schema(bad_status)))

        inconsistent_wa = dict(good, correctness_ok=True, wrong_acc=2)
        self.assertTrue(
            any("wrong_acc==0" in e for e in sb.validate_record_schema(inconsistent_wa))
        )

    def test_median_p95_geomean(self) -> None:
        self.assertAlmostEqual(sb.calc_median([10.0, 2.0, 6.0]), 6.0)
        self.assertAlmostEqual(sb.calc_median([10.0, 2.0, 6.0, 8.0]), 7.0)
        self.assertAlmostEqual(sb.calc_percentile([1.0, 2.0, 3.0, 4.0, 5.0], 95.0), 4.8)
        self.assertAlmostEqual(sb.calc_geomean([2.0, 8.0]), 4.0)
        self.assertEqual(sb.calc_geomean([]), 0.0)

    def test_abba_schedule_and_interleaved_math(self) -> None:
        self.assertEqual(sb.abba_schedule(1), ["A", "B", "B", "A"])
        self.assertEqual(sb.abba_schedule(2), ["A", "B", "B", "A", "A", "B", "B", "A"])
        with self.assertRaises(ValueError):
            sb.abba_schedule(0)

        # Simulate linear upward thermal drift (+1ms per slot) where B is strictly 2x faster than A.
        step = {"i": 0}

        def fn_a():
            step["i"] += 1
            return 20.0 + step["i"] * 0.5, "ok"

        def fn_b():
            step["i"] += 1
            return 10.0 + step["i"] * 0.25, "ok"

        res = sb.run_abba_interleaved(fn_a, fn_b, rounds=3)
        self.assertEqual(len(res["a_samples_ms"]), 6)
        self.assertEqual(len(res["b_samples_ms"]), 6)
        self.assertAlmostEqual(res["speedup_ratio"], 2.0, places=3)
        self.assertAlmostEqual(res["paired_median_speedup"], 2.0, places=3)

    def test_perf_csv_parser(self) -> None:
        sample = (
            "# started on Fri Dec  4 14:13:14 2026\n\n"
            "1009361717,,instructions:u,42080757,100.00,,\n"
            "206677399,,cycles:u,42080757,100.00,,\n"
        )
        ins, cyc = sb.parse_perf_csv(sample)
        self.assertEqual(ins, 1009361717)
        self.assertEqual(cyc, 206677399)

        restricted = "<not supported>,,instructions:u,0,100.00,,\n"
        self.assertEqual(sb.parse_perf_csv(restricted), (None, None))

    def test_superopt_ticket_compatibility_filter(self) -> None:
        c_ok = {
            "fn_name": "foo",
            "source_lang": "c",
            "source_code": "int64_t foo(int64_t x) { return x; }",
            "c_signature": "int64_t foo(int64_t x)",
        }
        self.assertTrue(sb.is_superopt_compatible_ticket(c_ok))
        rust_ticket = dict(c_ok, source_lang="rust")
        self.assertFalse(sb.is_superopt_compatible_ticket(rust_ticket))
        zero_arg = dict(c_ok, c_signature="void foo()")
        self.assertFalse(sb.is_superopt_compatible_ticket(zero_arg))


class TestVerdictsAndBaselineGates(unittest.TestCase):
    def test_regression_and_improvement_thresholds(self) -> None:
        # Exactly +5.0% slower => PASS (threshold is strictly > 5%)
        v_edge = sb.evaluate_verdict(100.0, 105.0, correctness_ok=True, wrong_acc=0)
        self.assertEqual(v_edge["verdict"], "PASS")
        self.assertAlmostEqual(v_edge["delta_pct"], 5.0)

        # +5.1% slower => REGRESSED
        v_reg = sb.evaluate_verdict(100.0, 105.1, correctness_ok=True, wrong_acc=0)
        self.assertEqual(v_reg["verdict"], "REGRESSED")
        self.assertGreater(v_reg["delta_pct"], 5.0)

        # 1.09x faster => PASS (< 1.10x)
        v_small_win = sb.evaluate_verdict(100.0, 100.0 / 1.09, correctness_ok=True, wrong_acc=0)
        self.assertEqual(v_small_win["verdict"], "PASS")

        # 1.10x faster => IMPROVED
        v_imp = sb.evaluate_verdict(100.0, 100.0 / 1.10, correctness_ok=True, wrong_acc=0)
        self.assertEqual(v_imp["verdict"], "IMPROVED")
        self.assertAlmostEqual(v_imp["speedup_ratio"], 1.10, places=3)

    def test_wrong_acc_hard_rejection(self) -> None:
        # Even if 10x faster, WrongAcc != 0 MUST be rejected as FAILED_CORRECTNESS!
        v_bad = sb.evaluate_verdict(100.0, 10.0, correctness_ok=True, wrong_acc=1)
        self.assertEqual(v_bad["verdict"], "FAILED_CORRECTNESS")

        v_bad2 = sb.evaluate_verdict(100.0, 10.0, correctness_ok=False, wrong_acc=0)
        self.assertEqual(v_bad2["verdict"], "FAILED_CORRECTNESS")

    def test_baseline_overwrite_protection_and_correctness_gate(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            bpath = Path(td) / sb.BASELINE_FILENAME
            snap = {
                "schema_version": 1,
                "mode": "record-baseline",
                "suite": "all",
                "timestamp_et": sb.now_et_iso(),
                "timestamp_utc": sb.now_utc_iso(),
                "smoke": True,
                "dry_run": False,
                "trials": 2,
                "host": {"hostname": "test", "pinned_cpu": 6, "perf_available": False, "repos": {}},
                "benchmarks": [_make_record("b1", wall_ms=50.0)],
            }
            sb.record_baseline(snap, bpath, force=False)
            self.assertTrue(bpath.is_file())

            # Second write without force MUST fail
            with self.assertRaises(sb.BaselineExistsError):
                sb.record_baseline(snap, bpath, force=False)

            # With force=True succeeds
            snap2 = dict(snap, trials=5)
            sb.record_baseline(snap2, bpath, force=True)
            loaded = json.loads(bpath.read_text(encoding="utf-8"))
            self.assertEqual(loaded["trials"], 5)

            # WrongAcc != 0 MUST fail hard even with force=True
            bad_snap = dict(snap, benchmarks=[_make_record("b_bad", wall_ms=10.0, correctness_ok=False, wrong_acc=3)])
            with self.assertRaises(sb.CorrectnessGateError):
                sb.record_baseline(bad_snap, bpath, force=True)

    def test_compare_snapshots_and_scorecard_et_timestamp(self) -> None:
        base = {
            "timestamp_et": "2026-12-04 14:00:00 EST",
            "mode": "record-baseline",
            "suite": "all",
            "trials": 5,
            "smoke": False,
            "host": {"hostname": "box", "pinned_cpu": 6, "perf_available": True, "repos": {"axon": "abc123"}},
            "benchmarks": [
                _make_record("fast_win", wall_ms=100.0),
                _make_record("steady", wall_ms=100.0),
                _make_record("slow_reg", wall_ms=100.0),
            ],
        }
        cur = {
            "timestamp_et": sb.now_et_iso(),
            "mode": "compare",
            "suite": "all",
            "trials": 5,
            "smoke": False,
            "host": {"hostname": "box", "pinned_cpu": 6, "perf_available": True, "repos": {"axon": "def456"}},
            "benchmarks": [
                _make_record("fast_win", wall_ms=50.0),   # 2.0x -> IMPROVED
                _make_record("steady", wall_ms=102.0),    # +2% -> PASS
                _make_record("slow_reg", wall_ms=112.0),  # +12% -> REGRESSED
            ],
        }
        comp = sb.compare_snapshots(base, cur)
        self.assertEqual(comp["overall_verdict"], "REGRESSED")
        self.assertEqual(comp["counts"]["IMPROVED"], 1)
        self.assertEqual(comp["counts"]["PASS"], 1)
        self.assertEqual(comp["counts"]["REGRESSED"], 1)

        md = sb.render_scorecard_markdown(cur, comp)
        self.assertIn("Updated (ET):", md)
        self.assertTrue("EST" in md or "EDT" in md)
        self.assertIn("**IMPROVED**", md)
        self.assertIn("**REGRESSED**", md)
        self.assertIn("2.00x", md)


class TestCliDryRunAndEndToEnd(unittest.TestCase):
    def test_cli_dry_run_all_tiers_plus_stage2(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            rc = sb.main(["--dry-run", "--suite", "all", "--stage2-bootstrap-check", "--out-dir", td, "--json"])
            self.assertEqual(rc, 0)

    def test_cli_record_baseline_refuses_overwrite(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            bpath = Path(td) / sb.BASELINE_FILENAME
            bpath.write_text('{"schema_version":1,"benchmarks":[]}\n', encoding="utf-8")
            rc = sb.main(["--record-baseline", "--suite", "cere-host", "--smoke", "--out-dir", td])
            self.assertEqual(rc, 2)
            # Ensure file was untouched
            self.assertEqual(json.loads(bpath.read_text(encoding="utf-8"))["benchmarks"], [])

    def test_cli_smoke_cere_host_record_and_compare(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            out_dir = Path(td)
            rc1 = sb.main(["--record-baseline", "--suite", "cere-host", "--smoke", "--out-dir", str(out_dir)])
            self.assertEqual(rc1, 0)
            self.assertTrue((out_dir / sb.BASELINE_FILENAME).is_file())
            self.assertTrue((out_dir / sb.HISTORY_FILENAME).is_file())
            self.assertTrue((out_dir / sb.SCORECARD_FILENAME).is_file())

            baseline = json.loads((out_dir / sb.BASELINE_FILENAME).read_text(encoding="utf-8"))
            self.assertEqual(len(baseline["benchmarks"]), 1)
            rec = baseline["benchmarks"][0]
            self.assertEqual(sb.validate_record_schema(rec), [])
            self.assertEqual(rec["status"], "ok")
            self.assertTrue(rec["correctness_ok"])
            self.assertEqual(rec["wrong_acc"], 0)

            rc2 = sb.main(["--compare", "--suite", "cere-host", "--smoke", "--out-dir", str(out_dir)])
            self.assertIn(rc2, (0, 1))  # rc=1 only if transient jitter >5%
            hist_lines = (out_dir / sb.HISTORY_FILENAME).read_text(encoding="utf-8").strip().splitlines()
            self.assertEqual(len(hist_lines), 2)
            self.assertIn("comparison", json.loads(hist_lines[1]))


if __name__ == "__main__":
    unittest.main()
