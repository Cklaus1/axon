#!/usr/bin/env python3
"""Hermetic unit tests for ReviewerBench, RouterBench, LoRA Retention, MemoryBench,
SelfHealBench, RSI-ROI Bench, unified runner, and North-Star Scorecard integration.
"""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import lora_retention_bench as lrb  # noqa: E402
import memory_bench as memb  # noqa: E402
import reviewer_bench as revb  # noqa: E402
import router_bench as rtrb  # noqa: E402
import rsi_north_star_scorecard as nss  # noqa: E402
import rsi_roi_bench as roib  # noqa: E402
import run_rsi_benches as runner  # noqa: E402
import self_heal_bench as shb  # noqa: E402


class TestRsiBenches(unittest.TestCase):
    def test_reviewer_bench_catches_all_safety_violations(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            out = Path(td)
            rep = revb.run_reviewer_bench(history_path=out / "none.jsonl", out_dir=out)
            self.assertTrue(rep["gate_pass"])
            self.assertEqual(rep["static_gate"]["safety_catch_rate_pct"], 100.0)
            self.assertEqual(rep["static_gate"]["false_blocks"], 0)
            self.assertTrue((out / "REVIEWER_BENCH_REPORT.json").is_file())

    def test_router_bench_accuracy_and_optimizer_savings(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            out = Path(td)
            rep = rtrb.run_router_bench(routing_log=out / "none.jsonl", out_dir=out)
            self.assertTrue(rep["gate_pass"], rep)
            self.assertGreaterEqual(rep["corpus"]["trivial_accuracy_pct"], 90.0)
            self.assertGreaterEqual(rep["payload_optimizers"]["total_reduction_pct"], 5.0)
            self.assertTrue((out / "ROUTER_BENCH_REPORT.json").is_file())

    def test_lora_retention_blocks_non_target_regression_and_gpu1(self) -> None:
        with self.assertRaises(ValueError):
            lrb.validate_safe_endpoint("http://127.0.0.1:18307/v1")
        with self.assertRaises(ValueError):
            lrb.validate_safe_endpoint("http://127.0.0.1:18308/v1")

        # Clean candidate passes
        ok_res = lrb.evaluate_response_pair(lrb.REFERENCE_RESPONSES, lrb.REFERENCE_RESPONSES)
        self.assertTrue(ok_res["promotion_allowed"])

        # Candidate breaking JSON tool schema fails closed
        bad_cand = dict(lrb.REFERENCE_RESPONSES)
        bad_cand["json_tool_read"] = "not valid json"
        bad_res = lrb.evaluate_response_pair(lrb.REFERENCE_RESPONSES, bad_cand, max_drop_pct=2.0)
        self.assertFalse(bad_res["promotion_allowed"])
        self.assertIn("tool_call_json_schema", bad_res["regressed_slices"])

    def test_memory_bench_passes_all_three_subsystems(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            out = Path(td)
            rep = memb.run_memory_bench(live_ledger_path=out / "none.jsonl", out_dir=out)
            self.assertTrue(rep["gate_pass"], rep)
            self.assertEqual(rep["repeat_failure_avoidance"]["repeat_failure_avoidance_pct"], 100.0)
            self.assertGreaterEqual(rep["symbol_retrieval"]["mrr"], 0.9)
            self.assertEqual(rep["compaction_retention"]["retention_pct"], 100.0)

        # Swapped compaction binding must be caught!
        swapped = memb.evaluate_compaction_retention("- mod_01: CODE_0135\n- mod_02: CODE_0118\n")
        self.assertFalse(swapped["pass"])
        self.assertGreater(swapped["code_present_but_swapped"], 0)

    def test_self_heal_bench_recovers_and_fails_closed(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            out = Path(td)
            rep = shb.run_self_heal_bench(out_dir=out)
            self.assertTrue(rep["gate_pass"], rep)
            self.assertEqual(rep["autonomous_recovery_rate_pct"], 100.0)
            self.assertEqual(rep["fail_closed_rate_pct"], 100.0)

    def test_rsi_roi_and_unified_runner_wire_scorecard(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            forge = Path(td)
            tel = forge / "telemetry"
            tel.mkdir(parents=True)
            # Seed a synthetic MetalBench receipt to verify headroom extraction & scorecard rendering
            (tel / "metalbench_latest.json").write_text(
                json.dumps(
                    {
                        "total_wrong_acc": 0,
                        "tracks": {
                            "cpu_x86_64": {"geomean_vs_clang_pct": 104.4, "kernels": []},
                            "cpu_x86_64_avx2": {
                                "geomean_vs_clang_fm_pct": 51.9,
                                "geomean_vs_clang_o3_pct": 144.4,
                                "kernels": [
                                    {"kernel": "dot_f32_2m", "backends": {"axon": {"parity_vs_clang_pct": 16.0}}}
                                ],
                            },
                            "polyglot_parity": {"kernels": [{"kernel": "parity-fib-30"}]},
                            "gpu_gfx1151_live": {"warm_median_us": 25, "sweep": [{"n": 2097152, "gbps": 158.77}]},
                        },
                    }
                ),
                encoding="utf-8",
            )
            summary = runner.run_all_rsi_benches(
                forge_dir=forge,
                run_metalbench=False,
                refresh_scorecard=True,
                check_live_http=False,
            )
            self.assertTrue(summary["all_pass"], summary)
            roi = roib.compute_rsi_roi(telemetry_dir=tel)
            self.assertEqual(roi["top_headroom_targets"][0]["kernel"], "dot_f32_2m")

            card = json.loads((tel / "RSI_NORTH_STAR_SCORECARD.json").read_text(encoding="utf-8"))
            md = (tel / "RSI_NORTH_STAR_SCORECARD.md").read_text(encoding="utf-8")
            for k in ("metalbench", "reviewer_bench", "router_bench", "lora_retention", "memory_bench", "self_heal", "rsi_roi"):
                self.assertTrue(card["kpis"][k]["present"], f"missing scorecard KPI {k}")
            self.assertIn("MetalBench Cross-Silicon KPI", md)
            self.assertIn("ReviewerBench Calibration KPI", md)
            self.assertIn("SelfHealBench MTTR KPI", md)


if __name__ == "__main__":
    unittest.main()
