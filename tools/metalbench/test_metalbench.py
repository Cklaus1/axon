#!/usr/bin/env python3
"""Unit tests for MetalBench harness helpers, comparison logic, and track wiring."""

from __future__ import annotations

import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import metalbench as mb  # noqa: E402


class TestMetalBenchHelpers(unittest.TestCase):
    def test_summarize_times_metrics(self) -> None:
        stats = mb._summarize_times([10.0, 12.0, 11.0, 14.0, 20.0])
        self.assertAlmostEqual(stats["median_ms"], 12.0)
        self.assertAlmostEqual(stats["min_ms"], 10.0)
        self.assertGreaterEqual(stats["p95_ms"], stats["median_ms"])
        self.assertGreaterEqual(stats["iqr_ms"], 0.0)

    def test_geomean_ignores_nonpositive(self) -> None:
        gm = mb._geomean([50.0, 200.0])
        self.assertIsNotNone(gm)
        self.assertAlmostEqual(gm, 100.0, places=5)
        self.assertIsNone(mb._geomean([0.0, -1.0]))

    def test_interleaved_bench_rotates_and_resets(self) -> None:
        calls: list[str] = []
        resets = [0]

        def reset() -> None:
            resets[0] += 1

        res = mb._interleaved_bench(
            {
                "a": lambda: (calls.append("a"), 42)[1],
                "b": lambda: (calls.append("b"), 42)[1],
            },
            runs=3,
            reset_fn=reset,
        )
        # 1 warmup (2 calls) + 3 runs * 2 backends = 8 calls & 8 resets
        self.assertEqual(len(calls), 8)
        self.assertEqual(resets[0], 8)
        self.assertEqual(res["a"][1], 42)
        self.assertEqual(res["b"][1], 42)

    def test_compare_receipts_computes_delta(self) -> None:
        base = {
            "tracks": {
                "cpu_x86_64": {
                    "kernels": [
                        {"kernel": "fib-32", "backends": {"axon": {"run_median_ms": 4.0}}},
                    ]
                }
            }
        }
        cur = {
            "tracks": {
                "cpu_x86_64": {
                    "kernels": [
                        {"kernel": "fib-32", "backends": {"axon": {"run_median_ms": 2.0}}},
                    ]
                }
            }
        }
        lines = mb.compare_receipts(cur, base)
        self.assertEqual(len(lines), 1)
        self.assertIn("+50.0%", lines[0])

    def test_make_tiled_array_exact_length(self) -> None:
        arr = mb._make_tiled_array("d", [1.0, 2.0, 3.0], 10)
        self.assertEqual(len(arr), 10)
        self.assertEqual(list(arr), [1.0, 2.0, 3.0, 1.0, 2.0, 3.0, 1.0, 2.0, 3.0, 1.0])

    def test_all_expected_kernels_registered(self) -> None:
        for k in ("collatz-300k", "fib-32", "magic-mod-20m", "mandelbrot-f64", "newton-sqrt-5m", "multi-fn-abi-10m"):
            self.assertIn(k, mb.CPU_KERNELS)
        for lang in ("c", "py", "ts"):
            self.assertIn(lang, mb.PARITY_SIMD_DOT)


if __name__ == "__main__":
    unittest.main()
