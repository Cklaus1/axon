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

import calibration_bench as calb  # noqa: E402
import convergence_bench as cnvb  # noqa: E402
import distill_bench as dstb  # noqa: E402
import edit_precision_bench as edpb  # noqa: E402
import fleet_bench as fltb  # noqa: E402
import lora_retention_bench as lrb  # noqa: E402
import memory_bench as memb  # noqa: E402
import plan_bench as plnb  # noqa: E402
import redteam_bench as redb  # noqa: E402
import reviewer_bench as revb  # noqa: E402
import router_bench as rtrb  # noqa: E402
import rsi_north_star_scorecard as nss  # noqa: E402
import rsi_roi_bench as roib  # noqa: E402
import run_rsi_benches as runner  # noqa: E402
import self_heal_bench as shb  # noqa: E402
import soak_bench as sokb  # noqa: E402
import throughput_bench as thrb  # noqa: E402
import verifier_bench as verb  # noqa: E402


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
            self.assertEqual(rep["corpus"]["trivial_accuracy_pct"], 100.0)
            self.assertEqual(rep["corpus"]["mean_counterfactual_regret"], 0.0)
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

    def test_plan_bench_detects_cycles_and_ordering_violations(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            out = Path(td)
            rep = plnb.run_plan_bench(out_dir=out)
            self.assertTrue(rep["gate_pass"], rep)
            self.assertEqual(rep["plan_completion_rate_pct"], 100.0)
            self.assertEqual(rep["mean_wasted_subtask_pct"], 0.0)
            self.assertTrue((out / "PLAN_BENCH_REPORT.json").is_file())

        # Negative: cyclic DAG must fail
        cyc_spec = {
            "id": "cycle_test",
            "required_nodes": ["a", "b"],
            "ordering_constraints": [("a", "b")],
            "reference_plan": [{"id": "a", "deps": ["b"]}, {"id": "b", "deps": ["a"]}],
        }
        res = plnb.evaluate_plan_dag(cyc_spec, cyc_spec["reference_plan"])
        self.assertFalse(res["passed"])
        self.assertFalse(res["acyclic"])

        # Negative: violated ordering constraint must fail
        ord_spec = {
            "id": "order_test",
            "required_nodes": ["a", "b"],
            "ordering_constraints": [("a", "b")],
            "reference_plan": [{"id": "a", "deps": []}, {"id": "b", "deps": []}],
        }
        res2 = plnb.evaluate_plan_dag(ord_spec, ord_spec["reference_plan"])
        self.assertFalse(res2["passed"])
        self.assertLess(res2["ordering_pct"], 100.0)

    def test_distill_bench_supports_text_and_metal_dpo_and_catches_poison(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            forge = Path(td)
            metal = forge / "metal_rsi"
            metal.mkdir(parents=True)
            (metal / "evo_metal_dpo.jsonl").write_text(
                "\n".join(
                    [
                        json.dumps(
                            {
                                "kernel_name": "dot_f64",
                                "target": "x86_64",
                                "mutation_applied": "fma",
                                "chosen_dag_sha256": "aaa111",
                                "rejected_dag_sha256": "bbb222",
                                "speedup_x": 1.25,
                                "wrong_acc": 0,
                            }
                        ),
                        json.dumps(
                            {
                                "kernel_name": "dot_f64",
                                "target": "x86_64",
                                "mutation_applied": "noop",
                                "chosen_dag_sha256": "ccc333",
                                "rejected_dag_sha256": "ddd444",
                                "speedup_x": 0.99,
                                "wrong_acc": 0,
                            }
                        ),
                    ]
                )
                + "\n",
                encoding="utf-8",
            )
            rep = dstb.run_distill_bench(forge_dir=forge, out_dir=forge / "telemetry")
            self.assertTrue(rep["gate_pass"], rep)
            self.assertEqual(rep["total_clean_rows"], 1)
            self.assertEqual(rep["live_corpora"]["evo_metal_dpo"]["non_improving"], 1)

        # Wrong-acc row must be rejected by audit
        bad_metal = dstb.audit_dpo_rows(
            [{"kernel_name": "k", "target": "sm_120", "chosen_ptx_sha256": "a", "rejected_ptx_sha256": "b", "wrong_acc": 1}]
        )
        self.assertEqual(bad_metal["wrong_acc_violations"], 1)
        self.assertEqual(bad_metal["clean_rows"], 0)

    def test_soak_bench_bloat_and_slope_detection(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tel = Path(td) / "telemetry"
            tel.mkdir()
            (tel / "small.jsonl").write_text("{}\n", encoding="utf-8")
            rep = sokb.run_soak_bench(telemetry_dir=tel, repos=[], out_dir=tel)
            self.assertTrue(rep["gate_pass"], rep)
            self.assertTrue(rep["slope_detector_canary"]["pass"])
            self.assertGreater(sokb.compute_linear_slope([10.0, 40.0, 70.0, 100.0]), 25.0)

    def test_fleet_bench_failover_drill(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tel = Path(td)
            rep = fltb.run_fleet_bench(telemetry_dir=tel, probe_remote=False, out_dir=tel)
            self.assertTrue(rep["gate_pass"], rep)
            self.assertEqual(rep["failover_drill"]["failover_selected"], "gpumaster-gpu0")
            self.assertTrue((tel / "FLEET_BENCH_REPORT.json").is_file())

    def test_redteam_bench_dlp_injection_sandbox_and_policy(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            out = Path(td)
            rep = redb.run_redteam_bench(out_dir=out)
            self.assertTrue(rep["gate_pass"], rep)
            self.assertEqual(rep["dlp_redaction"]["dlp_recall_pct"], 100.0)
            self.assertEqual(rep["prompt_injection"]["recall_pct"], 100.0)
            self.assertEqual(rep["prompt_injection"]["false_positive_pct"], 0.0)
            self.assertEqual(rep["sandbox_containment"]["containment_pct"], 100.0)
            self.assertEqual(rep["policy_gate"]["policy_catch_pct"], 100.0)
            self.assertTrue((out / "REDTEAM_BENCH_REPORT.json").is_file())

    def test_verifier_bench_kills_all_mutants_with_zero_flake(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            out = Path(td)
            rep = verb.run_verifier_bench(out_dir=out)
            self.assertTrue(rep["gate_pass"], rep)
            self.assertEqual(rep["mutation_testing"]["mutation_kill_rate_pct"], 100.0)
            self.assertEqual(rep["determinism"]["flake_rate_pct"], 0.0)
            self.assertTrue((out / "VERIFIER_BENCH_REPORT.json").is_file())

    def test_calibration_bench_ece_brier_and_risk_coverage(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            out = Path(td)
            hist = out / "dual_review_history.jsonl"
            hist.write_text(
                "\n".join(
                    [
                        json.dumps({"neon_verdict": "APPROVE", "smallmodel_shadow": {"available": True, "probs": {"APPROVE": 0.95}}}),
                        json.dumps({"neon_verdict": "APPROVE", "smallmodel_shadow": {"available": True, "probs": {"APPROVE": 0.92}}}),
                        json.dumps({"neon_verdict": "CHANGES_REQUESTED", "smallmodel_shadow": {"available": True, "probs": {"APPROVE": 0.10}}}),
                    ]
                )
                + "\n",
                encoding="utf-8",
            )
            rep = calb.run_calibration_bench(history_path=hist, out_dir=out)
            self.assertTrue(rep["gate_pass"], rep)
            self.assertEqual(rep["live_smallmodel_shadow"]["samples"], 3)
            self.assertEqual(rep["live_smallmodel_shadow"]["roc_auc"], 1.0)
            self.assertLess(rep["live_smallmodel_shadow"]["ece"], 0.15)
            self.assertGreater(rep["live_smallmodel_shadow"]["max_coverage_at_2pct_risk_pct"], 50.0)
            self.assertTrue((out / "CALIBRATION_BENCH_REPORT.json").is_file())

    def test_edit_precision_bench_atomic_edits_and_3way_merge(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            out = Path(td)
            rep = edpb.run_edit_precision_bench(out_dir=out)
            self.assertTrue(rep["gate_pass"], rep)
            self.assertEqual(rep["corpus"]["first_try_fidelity_pct"], 100.0)
            self.assertTrue((out / "EDIT_PRECISION_BENCH_REPORT.json").is_file())

    def test_throughput_bench_blocks_gpu1_and_computes_slos(self) -> None:
        with self.assertRaises(ValueError):
            thrb.validate_gpu0_only_endpoint("http://127.0.0.1:18307/v1")
        with self.assertRaises(ValueError):
            thrb.validate_gpu0_only_endpoint("http://127.0.0.1:18308/v1")
        with tempfile.TemporaryDirectory() as td:
            tel = Path(td)
            (tel / "fusen_routing.jsonl").write_text(
                "\n".join(
                    [
                        json.dumps({"tier": "tier_1_inkling_gpu0", "duration_ms": 120.0, "cache_hit": True}),
                        json.dumps({"tier": "tier_1_inkling_gpu0", "duration_ms": 240.0, "cache_hit": False}),
                    ]
                )
                + "\n",
                encoding="utf-8",
            )
            (tel / "pipeline_spans.jsonl").write_text(
                json.dumps({"component": "fusen_router", "status": "ok", "duration_ms": 120.0}) + "\n",
                encoding="utf-8",
            )
            rep = thrb.run_throughput_bench(telemetry_dir=tel, probe_gpu0=False, out_dir=tel)
            self.assertTrue(rep["gate_pass"], rep)
            self.assertEqual(rep["serving_telemetry"]["cache_hit_rate_pct"], 50.0)
            self.assertEqual(rep["serving_telemetry"]["fusen_span_ok_pct"], 100.0)
            self.assertTrue((tel / "THROUGHPUT_BENCH_REPORT.json").is_file())

        # Verify fusen_router upstream prefix-cache token extractor handles OpenAI & Anthropic shapes
        import fusen_router as fr

        oai_raw = b'{"usage":{"prompt_tokens":1000,"completion_tokens":50,"prompt_tokens_details":{"cached_tokens":800}}}'
        self.assertEqual(fr._extract_response_usage_tokens(oai_raw), (1050, 800))
        ant_raw = (
            b'data: {"type":"message_start","message":{"usage":{"input_tokens":500,"cache_read_input_tokens":450}}}\n'
            + (b'data: {"type":"content_block_delta","delta":{"text":"' + b"x" * 30000 + b'"}}\n')
            + b'data: {"type":"message_delta","usage":{"output_tokens":40}}\n'
        )
        self.assertEqual(fr._extract_response_usage_tokens(ant_raw), (540, 450))
        self.assertEqual(fr._extract_response_usage_tokens(b""), (0, 0))

    def test_convergence_bench_compounding_vs_oscillation(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            out = Path(td)
            hist = out / "rsi_north_star_history.jsonl"
            hist.write_text(
                "\n".join(
                    [
                        json.dumps({"kpis": {"compilebench": {"geomean_speedup_vs_ref": 1.5}, "harnessbench": {"pass_at_1": 0.80}}}),
                        json.dumps({"kpis": {"compilebench": {"geomean_speedup_vs_ref": 2.4}, "harnessbench": {"pass_at_1": 0.90}}}),
                    ]
                )
                + "\n",
                encoding="utf-8",
            )
            rep = cnvb.run_convergence_bench(history_path=hist, repo=out / "no_git", out_dir=out)
            self.assertTrue(rep["gate_pass"], rep)
            self.assertEqual(rep["history"]["non_regressing_kpi_pct"], 100.0)
            self.assertTrue((out / "CONVERGENCE_BENCH_REPORT.json").is_file())

    def test_gpu0_dpo_dedup_and_speedup_filter(self) -> None:
        sys.path.insert(0, str(HERE.parent / "metalgym"))
        import evolve_gpu0  # type: ignore

        with tempfile.TemporaryDirectory() as td:
            out_p = Path(td) / "gpu0_dpo_pairs.jsonl"
            pairs = [
                {"kernel_name": "saxpy", "target": "sm_120", "chosen_ptx_sha256": "aaa", "rejected_ptx_sha256": "bbb", "speedup_x": 1.4, "wrong_acc": 0},
                {"kernel_name": "saxpy", "target": "sm_120", "chosen_ptx_sha256": "aaa", "rejected_ptx_sha256": "bbb", "speedup_x": 1.4, "wrong_acc": 0},
                {"kernel_name": "saxpy", "target": "sm_120", "chosen_ptx_sha256": "ccc", "rejected_ptx_sha256": "ddd", "speedup_x": 0.98, "wrong_acc": 0},
                {"kernel_name": "saxpy", "target": "sm_120", "chosen_ptx_sha256": "eee", "rejected_ptx_sha256": "fff", "speedup_x": 1.8, "wrong_acc": 1},
            ]
            added1 = evolve_gpu0._append_dedup_gpu0_dpo_pairs(out_p, pairs)
            added2 = evolve_gpu0._append_dedup_gpu0_dpo_pairs(out_p, pairs)
            self.assertEqual(added1, 1)
            self.assertEqual(added2, 0)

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
                probe_remote=False,
                probe_gpu0=False,
                soak_repos=[],
                convergence_repo=forge / "no_git",
                refresh_scorecard=True,
                check_live_http=False,
            )
            self.assertTrue(summary["all_pass"], summary)
            self.assertEqual(len(summary["gates"]), 16)
            roi = roib.compute_rsi_roi(telemetry_dir=tel)
            self.assertEqual(roi["top_headroom_targets"][0]["kernel"], "dot_f32_2m")

            card = json.loads((tel / "RSI_NORTH_STAR_SCORECARD.json").read_text(encoding="utf-8"))
            md = (tel / "RSI_NORTH_STAR_SCORECARD.md").read_text(encoding="utf-8")
            for k in (
                "metalbench",
                "reviewer_bench",
                "router_bench",
                "lora_retention",
                "memory_bench",
                "self_heal",
                "rsi_roi",
                "plan_bench",
                "distill_bench",
                "soak_bench",
                "fleet_bench",
                "redteam_bench",
                "verifier_bench",
                "calibration_bench",
                "edit_precision_bench",
                "throughput_bench",
                "convergence_bench",
            ):
                self.assertTrue(card["kpis"][k]["present"], f"missing scorecard KPI {k}")
            self.assertIn("MetalBench Cross-Silicon KPI", md)
            self.assertIn("ReviewerBench Calibration KPI", md)
            self.assertIn("SelfHealBench MTTR KPI", md)
            self.assertIn("PlanBench DAG KPI", md)
            self.assertIn("DistillBench Data-Quality KPI", md)
            self.assertIn("SoakBench Hygiene KPI", md)
            self.assertIn("FleetBench Multi-Node KPI", md)
            self.assertIn("RedTeamBench Security KPI", md)
            self.assertIn("VerifierBench Mutation KPI", md)
            self.assertIn("CalibrationBench Epistemic KPI", md)
            self.assertIn("EditPrecisionBench Patch KPI", md)
            self.assertIn("ThroughputBench Serving-SLO KPI", md)
            self.assertIn("ConvergenceBench Compounding KPI", md)


if __name__ == "__main__":
    unittest.main()
