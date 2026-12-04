#!/usr/bin/env python3
"""Pure-CPU unit test suite for `gpu0_sm120_abba_bench.py` (ZERO GPU execution)."""

from __future__ import annotations

import json
import math
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gpu0_sm120_abba_bench as bench  # noqa: E402


class TestGpu0SafetyPolicy(unittest.TestCase):
    def test_gpu1_prod_hard_blocked(self) -> None:
        with self.assertRaises(bench.GpuSafetyViolation):
            bench.enforce_gpu0_safety_policy("0", device_count=1, device_id=1)

    def test_cuda_visible_devices_must_be_exactly_zero(self) -> None:
        for bad_cvd in (None, "", "1", "0,1", "1,0", "2"):
            with self.assertRaises(bench.GpuSafetyViolation):
                bench.enforce_gpu0_safety_policy(bad_cvd, device_count=1, device_id=0)

    def test_device_count_must_be_one(self) -> None:
        for bad_count in (0, 2, 4):
            with self.assertRaises(bench.GpuSafetyViolation):
                bench.enforce_gpu0_safety_policy("0", device_count=bad_count, device_id=0)

    def test_thermal_and_power_guards(self) -> None:
        bench.enforce_gpu0_safety_policy("0", device_count=1, device_id=0, gpu_temp_c=60.0, gpu_power_w=250.0)
        with self.assertRaises(bench.GpuSafetyViolation):
            bench.enforce_gpu0_safety_policy("0", device_count=1, device_id=0, gpu_temp_c=88.0, gpu_power_w=200.0)
        with self.assertRaises(bench.GpuSafetyViolation):
            bench.enforce_gpu0_safety_policy("0", device_count=1, device_id=0, gpu_temp_c=55.0, gpu_power_w=600.0)


class TestWrongAccZeroGate(unittest.TestCase):
    def test_exact_and_within_tol_pass(self) -> None:
        tol = bench.NumericalTolerance.for_dtype("fp32")
        rep = bench.verify_numerical_equivalence([1.0, -2.5, 0.0, 100.0], [1.0, -2.50001, 1e-6, 100.0005], tol)
        self.assertTrue(rep.passed)
        self.assertEqual(rep.wrong_acc, 0)
        self.assertEqual(rep.nan_count, 0)
        self.assertEqual(rep.inf_count, 0)
        self.assertIsNone(rep.counterexample)

    def test_nan_hard_rejected(self) -> None:
        tol = bench.NumericalTolerance.for_dtype("bf16")
        rep = bench.verify_numerical_equivalence([1.0, 2.0, 3.0], [1.0, float("nan"), 3.0], tol, case_name="nan_case")
        self.assertFalse(rep.passed)
        self.assertEqual(rep.wrong_acc, 1)
        self.assertEqual(rep.nan_count, 1)
        self.assertIsNotNone(rep.counterexample)
        assert rep.counterexample is not None
        self.assertEqual(rep.counterexample.index, 1)
        self.assertIn("NaN", rep.counterexample.reason)

    def test_inf_hard_rejected(self) -> None:
        tol = bench.NumericalTolerance.for_dtype("bf16")
        rep = bench.verify_numerical_equivalence([1.0, 2.0], [1.0, float("-inf")], tol, case_name="inf_case")
        self.assertFalse(rep.passed)
        self.assertEqual(rep.wrong_acc, 1)
        self.assertEqual(rep.inf_count, 1)
        self.assertIsNotNone(rep.counterexample)
        assert rep.counterexample is not None
        self.assertIn("Inf", rep.counterexample.reason)

    def test_tolerance_violation_hard_rejected(self) -> None:
        tol = bench.NumericalTolerance.for_dtype("fp32")
        rep = bench.verify_numerical_equivalence([1.0, 2.0, 3.0], [1.0, 2.05, 3.0], tol, case_name="tol_case")
        self.assertFalse(rep.passed)
        self.assertEqual(rep.wrong_acc, 1)
        self.assertGreater(rep.max_abs_err, 0.04)
        self.assertIsNotNone(rep.counterexample)
        assert rep.counterexample is not None
        self.assertEqual(rep.counterexample.case_name, "tol_case")

    def test_length_mismatch_hard_rejected(self) -> None:
        tol = bench.NumericalTolerance.for_dtype("fp32")
        rep = bench.verify_numerical_equivalence([1.0, 2.0], [1.0], tol)
        self.assertFalse(rep.passed)
        self.assertGreaterEqual(rep.wrong_acc, 1)

    def test_merge_verify_reports_propagates_failure(self) -> None:
        tol = bench.NumericalTolerance.for_dtype("fp32")
        r1 = bench.verify_numerical_equivalence([1.0, 2.0], [1.0, 2.0], tol, case_name="ok")
        r2 = bench.verify_numerical_equivalence([1.0, 2.0], [1.0, 5.0], tol, case_name="bad")
        merged = bench.merge_verify_reports([r1, r2])
        self.assertFalse(merged.passed)
        self.assertEqual(merged.wrong_acc, 1)
        self.assertEqual(merged.cases_checked, 2)
        self.assertEqual(merged.elements_checked, 4)


class TestAbbaMathAndBandwidth(unittest.TestCase):
    def test_abba_schedule(self) -> None:
        self.assertEqual(bench.abba_schedule(1), ["A", "B", "B", "A"])
        self.assertEqual(bench.abba_schedule(2), ["A", "B", "B", "A", "A", "B", "B", "A"])
        with self.assertRaises(ValueError):
            bench.abba_schedule(0)

    def test_abba_cancels_linear_thermal_drift(self) -> None:
        # Candidate B is strictly 2.5x faster than Baseline A under strong linear thermal drift.
        # Within round r (slots 0, 1, 2, 3 -> A1, B1, B2, A2):
        # Average slot index for A is (0 + 3)/2 = 1.5; for B is (1 + 2)/2 = 1.5 -> exact drift cancellation!
        a_samples: list[float] = []
        b_samples: list[float] = []
        base_true = 25.0
        cand_true = 10.0
        drift_slope = 0.08  # +8% per slot
        for r in range(10):
            slot0 = 4 * r
            a1 = base_true * (1.0 + drift_slope * (slot0 + 0))
            b1 = cand_true * (1.0 + drift_slope * (slot0 + 1))
            b2 = cand_true * (1.0 + drift_slope * (slot0 + 2))
            a2 = base_true * (1.0 + drift_slope * (slot0 + 3))
            a_samples.extend([a1, a2])
            b_samples.extend([b1, b2])

        stats = bench.compute_abba_stats(a_samples, b_samples, bytes_transferred=10_000_000, iters_per_round=50)
        self.assertEqual(stats.rounds, 10)
        self.assertAlmostEqual(stats.paired_abba_speedup_x, 2.5, places=6)
        self.assertAlmostEqual(stats.speedup_x, 2.5, places=4)

    def test_effective_gbps_calculation(self) -> None:
        # 1e9 bytes in 1000 us (= 1 ms) => 1000.0 GB/s
        gbps = bench.compute_effective_gbps(1_000_000_000, 1000.0)
        self.assertAlmostEqual(gbps, 1000.0, places=6)
        self.assertEqual(bench.compute_effective_gbps(0, 100.0), 0.0)
        self.assertEqual(bench.compute_effective_gbps(1000, 0.0), 0.0)

        stats = bench.compute_abba_stats([20.0, 20.0], [10.0, 10.0], bytes_transferred=8_960_000)
        # 8.96e6 bytes / 10e-6 s / 1e9 = 896.0 GB/s = 50.0% of 1792.0 GB/s Blackwell peak
        self.assertAlmostEqual(stats.effective_gbps, 896.0, places=4)
        self.assertAlmostEqual(stats.bw_utilization_pct, 50.0, places=4)


class TestDapoSchemaAndDryRun(unittest.TestCase):
    def test_dapo_export_rejects_wrong_acc_and_low_speedup(self) -> None:
        res_list = bench._run_dry_run_shootouts({"rmsnorm"}, rounds=4, iters_per_round=10)
        self.assertEqual(len(res_list), 1)
        good = res_list[0]
        pair = bench.build_dapo_pair(good, min_speedup=1.15)
        self.assertIsNotNone(pair)
        assert pair is not None
        self.assertEqual(bench.validate_dapo_pair_schema(pair), [])
        self.assertEqual(pair["schema"], "axon.superopt.dapo_pair/1")
        self.assertEqual(pair["wrong_acc"], 0)
        self.assertFalse(pair["wrong_accepted"])
        self.assertTrue(pair["verified"])

        # Corrupt wrong_acc -> must refuse to emit DAPO pair
        bad_wa = bench.KernelShootoutResult(**{**good.__dict__, "verify": bench.VerifyReport(
            passed=False, wrong_acc=1, elements_checked=100, cases_checked=1,
            nan_count=0, inf_count=0, max_abs_err=0.5, max_rel_err=0.5,
        )})
        self.assertIsNone(bench.build_dapo_pair(bad_wa, min_speedup=1.15))

        # Low speedup (< 1.15x) -> must refuse to emit DAPO pair
        slow_abba = bench.compute_abba_stats([10.5, 10.5], [10.0, 10.0], bytes_transferred=1024)
        bad_slow = bench.KernelShootoutResult(**{**good.__dict__, "abba": slow_abba})
        self.assertIsNone(bench.build_dapo_pair(bad_slow, min_speedup=1.15))

    def test_dry_run_end_to_end_and_et_markdown(self) -> None:
        with tempfile.TemporaryDirectory(prefix="test_gpu0_sm120_") as td:
            out_dir = Path(td) / "telemetry"
            mirror_path = Path(td) / "mirror" / "superopt_gpu_wins_dapo.jsonl"
            payload = bench.run_benchmark(
                live_gpu0=False,
                dry_run=True,
                kernels_arg="all",
                rounds=4,
                iters_per_round=10,
                out_dir=out_dir,
                mirror_dapo_path=mirror_path,
                write_outputs=True,
            )
            self.assertEqual(payload["mode"], "dry-run")
            self.assertEqual(payload["summary"]["kernels_benchmarked"], 4)
            self.assertEqual(payload["summary"]["wrong_acc_total"], 0)
            self.assertTrue(payload["summary"]["all_wrong_acc_zero"])
            self.assertEqual(payload["dapo_pairs_exported"], 4)
            self.assertTrue(
                "EST" in payload["timestamp_et"] or "EDT" in payload["timestamp_et"],
                f"Expected ET timezone in timestamp_et, got {payload['timestamp_et']!r}",
            )

            sc_path = out_dir / bench.DEFAULT_SCORECARD_NAME
            json_path = out_dir / bench.DEFAULT_RESULTS_JSON_NAME
            dapo_path = out_dir / bench.DEFAULT_DAPO_JSONL_NAME
            self.assertTrue(sc_path.is_file())
            self.assertTrue(json_path.is_file())
            self.assertTrue(dapo_path.is_file())

            md = sc_path.read_text(encoding="utf-8")
            self.assertIn("Blackwell SM120 GPU-0 Superopt ABBA Scorecard", md)
            self.assertIn("Run Time (ET):", md)
            self.assertIn("k0_triton_rmsnorm_bf16", md)
            self.assertIn("k12_triton_moe_router_topk_softmax_bf16", md)

            lines = [ln for ln in dapo_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
            self.assertEqual(len(lines), 4)
            for ln in lines:
                rec = json.loads(ln)
                self.assertEqual(bench.validate_dapo_pair_schema(rec), [])

    def test_kernel_group_parser(self) -> None:
        self.assertEqual(bench.parse_kernel_groups("all"), {"rmsnorm", "dot", "swiglu", "moe"})
        self.assertEqual(bench.parse_kernel_groups("rmsnorm,swiglu"), {"rmsnorm", "swiglu"})
        with self.assertRaises(ValueError):
            bench.parse_kernel_groups("invalid_kernel")

    def test_pure_cpu_clang_nvptx_sm120_compile(self) -> None:
        if not (shutil.which("clang++") or Path("/usr/bin/clang++").is_file()):
            self.skipTest("clang++ not installed")
        for src in (
            bench.CUDA_K0_RMSNORM_BASE,
            bench.CUDA_K0_RMSNORM_OPT,
            bench.CUDA_K4_WARP_DOT_BASE,
            bench.CUDA_K4_WARP_DOT_OPT,
            bench.CUDA_K7_SWIGLU_BASE,
            bench.CUDA_K7_SWIGLU_OPT,
        ):
            ptx, meta = bench.compile_cuda_to_sm120_ptx(src, arch="sm_120")
            self.assertIn(".target sm_120", ptx)
            self.assertEqual(meta["ptx_target"], "sm_120")
            self.assertGreater(meta["ptx_instruction_count"], 5)
            self.assertFalse(math.isnan(float(meta["ptx_bytes"])))


if __name__ == "__main__":
    unittest.main()
