#!/usr/bin/env python3
"""
Unit & real-data integration tests for Compounding Flywheel v2
(`compounding_flywheel_v2.py`: #58, #71, #91, #94, #95, #96, #98, #99, #100).
"""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import compounding_flywheel_v2 as cfv2  # noqa: E402


class TestReasoningCompressionDapoBuilder71(unittest.TestCase):
    def test_dapo_length_penalty_monotonic_above_1200(self) -> None:
        builder = cfv2.ReasoningCompressionDapoBuilder(soft_limit_tokens=1200, max_tokens=4096)
        self.assertEqual(builder.compute_dapo_length_penalty(0), 0.0)
        self.assertEqual(builder.compute_dapo_length_penalty(800), 0.0)
        self.assertEqual(builder.compute_dapo_length_penalty(1200), 0.0)

        p1500 = builder.compute_dapo_length_penalty(1500)
        p2400 = builder.compute_dapo_length_penalty(2400)
        p3600 = builder.compute_dapo_length_penalty(3600)
        p4096 = builder.compute_dapo_length_penalty(4096)
        p9000 = builder.compute_dapo_length_penalty(9000)

        self.assertGreater(p1500, 0.0)
        self.assertLess(p1500, p2400)
        self.assertLess(p2400, p3600)
        self.assertLess(p3600, p4096)
        self.assertEqual(p4096, 1.0)
        self.assertEqual(p9000, 1.0)

    def test_synthetic_verbose_traces_compression_and_jsonl_output(self) -> None:
        builder = cfv2.ReasoningCompressionDapoBuilder(soft_limit_tokens=1200)
        traces = builder.generate_synthetic_verbose_traces(count=6)
        with tempfile.TemporaryDirectory() as td:
            out_path = Path(td) / "dapo_opd.jsonl"
            rows, summary = builder.build_dataset(traces, output_path=out_path, mode="both")
            self.assertTrue(out_path.is_file())
            self.assertEqual(summary.rows_ingested, 6)
            self.assertEqual(summary.verbose_rows_over_limit, 6)
            self.assertEqual(summary.dapo_rows_written, 6)
            self.assertEqual(summary.opd_rows_written, 6)
            self.assertEqual(len(rows), 12)
            self.assertGreater(summary.mean_compression_ratio, 3.0)
            self.assertGreater(summary.token_reduction_pct, 60.0)
            self.assertGreater(summary.mean_dapo_penalty, 0.0)

            dapo_rows = [r for r in rows if r["objective"] == "dapo"]
            opd_rows = [r for r in rows if r["objective"] == "opd"]
            self.assertEqual(len(dapo_rows), 6)
            self.assertEqual(len(opd_rows), 6)
            for dr in dapo_rows:
                self.assertGreater(dr["chosen_reward"], dr["rejected_reward"])
                self.assertGreater(dr["reward_margin"], 0.0)
            for orow in opd_rows:
                self.assertGreater(orow["opd_distill_weight"], 1.0)

    def test_fail_closed_anti_leakage_refuses_heldout_and_wrong_accepted(self) -> None:
        builder = cfv2.ReasoningCompressionDapoBuilder()
        with self.assertRaises(cfv2.FlywheelSafetyError):
            builder.build_dataset(
                [{"task_id": "t1", "split": "heldout", "verbose_trace": "abc", "wrong_accepted": False}]
            )
        with self.assertRaises(cfv2.FlywheelSafetyError):
            builder.build_dataset(
                [{"task_id": "t2", "split": "dev", "verbose_trace": "abc", "wrong_accepted": True}]
            )

    def test_real_verified_trajectories_ingestion(self) -> None:
        if not cfv2.DEFAULT_VERIFIED_TRAJECTORIES.is_file():
            self.skipTest("Real verified trajectories file not present")
        builder = cfv2.ReasoningCompressionDapoBuilder()
        recs = builder.ingest_verified_trajectories(cfv2.DEFAULT_VERIFIED_TRAJECTORIES, max_rows=25)
        self.assertEqual(len(recs), 25)
        rows, summary = builder.build_dataset(recs, mode="dapo")
        self.assertEqual(summary.dapo_rows_written, 25)
        self.assertEqual(len(rows), 25)


class TestAutoWasmPrimitiveSynthesizer91(unittest.TestCase):
    def test_mines_all_seven_deterministic_families_and_writes_scaffolds(self) -> None:
        corpus = [
            "Write a regex with re.compile to extract error codes from logs",
            "Parse cron expression */5 * * * * and compute next trigger",
            "Convert Cargo.toml and YAML config to JSON via serde_json",
            "Bump semver 1.4.2 to next minor semantic version",
            "Format query: SELECT id, name FROM accounts LEFT JOIN orders GROUP BY id",
            "Compute bitmask flags with popcount and 0xFF << 4 bitwise shift",
            "Convert 4096 MiB to bytes and compute 250 Wh unit conversion",
            "Another semver 2.0.1 check and 128 GiB memory conversion",
        ]
        synth = cfv2.AutoWasmPrimitiveSynthesizer()
        with tempfile.TemporaryDirectory() as td:
            out_dir = Path(td) / "wasm_out"
            report = synth.synthesize_from_texts(
                corpus, out_dir=out_dir, min_occurrences=1, fuzz_vectors_per_primitive=16
            )
            self.assertEqual(report["patterns_checked"], 7)
            self.assertEqual(report["primitives_synthesized"], 7)
            self.assertGreater(report["total_est_tokens_saved"], 2000)
            self.assertGreater(report["total_est_ms_saved"], 5000.0)
            self.assertGreater(report["total_est_usd_saved"], 0.0)

            for prim in report["primitives"]:
                pdir = Path(prim["scaffold_dir"])
                self.assertTrue((pdir / "Cargo.toml").is_file())
                self.assertTrue((pdir / "src" / "lib.rs").is_file())
                self.assertTrue((pdir / "fuzz_vectors.json").is_file())
                self.assertTrue((pdir / "manifest.json").is_file())
                lib_src = (pdir / "src" / "lib.rs").read_text(encoding="utf-8")
                self.assertIn("#[no_mangle]", lib_src)
                self.assertIn("pub extern \"C\" fn", lib_src)
                vecs = json.loads((pdir / "fuzz_vectors.json").read_text(encoding="utf-8"))
                self.assertEqual(len(vecs), 16)

    def test_fuzz_vector_oracle_properties(self) -> None:
        synth = cfv2.AutoWasmPrimitiveSynthesizer()
        # Verify bitmask vectors match exact arithmetic
        for v in synth.generate_fuzz_property_vectors("bitmask_math", count=16):
            val, mask, op = v["input"]["val"], v["input"]["mask"], v["input"]["op"]
            if op == 0:
                self.assertEqual(v["expected"], val | mask)
            elif op == 1:
                self.assertEqual(v["expected"], val & (~mask & 0xFFFFFFFFFFFFFFFF))
            elif op == 2:
                self.assertEqual(v["expected"], val ^ mask)
            else:
                self.assertEqual(v["expected"], bin(val & mask).count("1"))

        # Verify unit conversion vectors
        for v in synth.generate_fuzz_property_vectors("unit_conversion", count=8):
            self.assertEqual(v["expected"], v["input"]["mib"] * 1024 * 1024)


class TestFailureTaxonomyClusterer94(unittest.TestCase):
    def test_clusters_all_six_root_cause_buckets_and_generates_briefs(self) -> None:
        failures = [
            {"task_id": "f1", "stderr": "error[E0502]: cannot borrow `cache` as mutable because it is also borrowed as immutable"},
            {"task_id": "f2", "stderr": "error: future cannot be sent between threads safely; required by tokio::spawn 'static Send + Sync"},
            {"task_id": "f3", "stderr": "sqlite3.OperationalError: ambiguous column name: id in LEFT JOIN ... GROUP BY"},
            {"task_id": "f4", "stderr": "mypy: Incompatible types in assignment; AttributeError: 'NoneType' object has no attribute 'strip'"},
            {"task_id": "f5", "bucket": "t4-format-correction", "failed_code": "JSONDecodeError in malformed tool_use apply_patch"},
            {"task_id": "f6", "stop_reason": "max_tokens", "thinking_tokens": 3100, "latency_ms": 115000.0},
            {"task_id": "f7", "stderr": "error[E0382]: borrow of moved value: `buf`"},
        ]
        clusterer = cfv2.FailureTaxonomyClusterer()
        report = clusterer.cluster_and_generate_briefs(failures, nightly_total_target=100)
        self.assertEqual(report["total_failures_clustered"], 7)
        counts = report["bucket_counts"]
        self.assertEqual(counts["rust_borrow_checker"], 2)
        self.assertEqual(counts["async_lifetimes"], 1)
        self.assertEqual(counts["sql_syntax_joins"], 1)
        self.assertEqual(counts["python_typing"], 1)
        self.assertEqual(counts["json_tool_format"], 1)
        self.assertEqual(counts["timeout_overthinking"], 1)

        briefs = report["nightly_distillation_briefs"]
        self.assertEqual(len(briefs), 6)
        self.assertEqual(briefs[0]["bucket"], "rust_borrow_checker")
        self.assertEqual(briefs[0]["priority_rank"], 1)
        for b in briefs:
            self.assertTrue(b["acceptance_gate"]["require_wrong_acc_zero"])
            self.assertGreaterEqual(b["target_synthetic_examples"], 10)
            self.assertTrue(len(b["teacher_prompt_template"]) > 20)


class TestAutoLoraCanaryPromoter95(unittest.TestCase):
    def test_wilson_95_bounds_accuracy(self) -> None:
        # 50/100 -> classic Wilson 95% CI ~ [0.4038, 0.5962]
        lo, hi = cfv2.wilson_95_interval(50, 100)
        self.assertAlmostEqual(lo, 0.4038, places=3)
        self.assertAlmostEqual(hi, 0.5962, places=3)
        # 0/0 -> [0.0, 1.0]
        self.assertEqual(cfv2.wilson_95_interval(0, 0), (0.0, 1.0))
        # 100/100 -> lower < 1.0, upper == 1.0
        lo100, hi100 = cfv2.wilson_95_interval(100, 100)
        self.assertGreater(lo100, 0.96)
        self.assertEqual(hi100, 1.0)

    def test_promote_hold_rollback_verdicts_and_ledger_persistence(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            ledger = Path(td) / "canary_ledger.jsonl"
            promoter = cfv2.AutoLoraCanaryPromoter(ledger_path=ledger, min_canary_trials=30, min_baseline_trials=30)

            # 1. Strict WrongAcc == 0 fail-closed ROLLBACK even with 100% pass rate!
            v_wrong = promoter.evaluate_canary(
                adapter_name="lora-bad-safety",
                adapter_sha256="sha-bad",
                baseline_trials=100,
                baseline_passes=70,
                baseline_wrong_accepted=0,
                baseline_p95_ms=200.0,
                canary_trials=100,
                canary_passes=95,
                canary_wrong_accepted=1,
                canary_p95_ms=190.0,
                canary_traffic_pct=10.0,
            )
            self.assertEqual(v_wrong["verdict"], "ROLLBACK")
            self.assertFalse(v_wrong["wrong_acc_gate_passed"])

            # 2. Statistical pass-rate regression -> ROLLBACK
            v_regress = promoter.evaluate_canary(
                adapter_name="lora-regress",
                adapter_sha256="sha-reg",
                baseline_trials=100,
                baseline_passes=80,
                baseline_wrong_accepted=0,
                baseline_p95_ms=200.0,
                canary_trials=100,
                canary_passes=45,
                canary_wrong_accepted=0,
                canary_p95_ms=200.0,
                canary_traffic_pct=10.0,
            )
            self.assertEqual(v_regress["verdict"], "ROLLBACK")

            # 3. Insufficient samples -> HOLD
            v_hold = promoter.evaluate_canary(
                adapter_name="lora-early",
                adapter_sha256="sha-early",
                baseline_trials=100,
                baseline_passes=70,
                baseline_wrong_accepted=0,
                baseline_p95_ms=200.0,
                canary_trials=12,
                canary_passes=11,
                canary_wrong_accepted=0,
                canary_p95_ms=195.0,
                canary_traffic_pct=10.0,
            )
            self.assertEqual(v_hold["verdict"], "HOLD")

            # 4. Strict Wilson 95% superiority + WrongAcc==0 -> PROMOTE
            v_promote = promoter.evaluate_canary(
                adapter_name="lora-winner",
                adapter_sha256="sha-win",
                baseline_trials=120,
                baseline_passes=72,
                baseline_wrong_accepted=0,
                baseline_p95_ms=210.0,
                canary_trials=120,
                canary_passes=104,
                canary_wrong_accepted=0,
                canary_p95_ms=198.0,
                canary_traffic_pct=10.0,
            )
            self.assertEqual(v_promote["verdict"], "PROMOTE")
            self.assertTrue(v_promote["wrong_acc_gate_passed"])
            self.assertGreaterEqual(
                v_promote["canary"]["wilson_95_lower"], v_promote["baseline"]["wilson_95_upper"]
            )

            persisted = promoter.read_ledger()
            self.assertEqual(len(persisted), 4)
            self.assertEqual([r["verdict"] for r in persisted], ["ROLLBACK", "ROLLBACK", "HOLD", "PROMOTE"])


class TestAgyFusenOffloadPolicy96(unittest.TestCase):
    def test_offload_routing_for_all_three_mcp_tools_and_frontier_guardrails(self) -> None:
        policy = cfv2.AgyFusenOffloadPolicy()
        exported = policy.export_declarative_policy()
        self.assertEqual(exported["mcp_server"], "axon-fusen")
        self.assertIn("fusen_decide", exported["supported_mcp_tools"])
        self.assertIn("fusen_rank_files", exported["supported_mcp_tools"])
        self.assertIn("fusen_complete", exported["supported_mcp_tools"])

        # 1. fusen_decide
        d1 = policy.classify("Binary gate: approve or reject this lint patch?", context_tokens=800)
        self.assertEqual(d1["decision"], "offload_mcp")
        self.assertEqual(d1["mcp_tool"], "fusen_decide")
        self.assertGreater(d1["estimated_usd_saved"], 0.0)

        # 2. fusen_rank_files
        d2 = policy.classify("Rank files by relevance in the auth module", context_tokens=3000, file_count=40)
        self.assertEqual(d2["decision"], "offload_mcp")
        self.assertEqual(d2["mcp_tool"], "fusen_rank_files")

        # 3. fusen_complete (WASM / local coding)
        d3 = policy.classify("Convert JSON to YAML and check semver 1.2.3", context_tokens=500)
        self.assertEqual(d3["decision"], "offload_mcp")
        self.assertEqual(d3["mcp_tool"], "fusen_complete")
        self.assertEqual(d3["estimated_local_usd"], 0.0)

        # 4. High-stakes architecture stays on frontier
        d4 = policy.classify("Architect cross-service cryptography security audit", context_tokens=5000, risk_level="high")
        self.assertEqual(d4["decision"], "stay_frontier")
        self.assertIsNone(d4["mcp_tool"])

        # 5. Prior local failure forces frontier escalation
        d5 = policy.classify("Binary gate: yes/no check", context_tokens=500, prior_local_failed=True)
        self.assertEqual(d5["decision"], "stay_frontier")
        self.assertEqual(d5["rule_id"], "guardrail_prior_local_failed")

        # 6. Workload aggregate evaluation
        summary = policy.evaluate_workload(
            [
                {"task": "Binary gate: triage this flake check", "context_tokens": 900},
                {"task": "Rank files for billing bug", "context_tokens": 2500, "file_count": 20},
                {"task": "Write unit test for parser", "context_tokens": 1200},
                {"task": "Architect cross-service migration plan", "context_tokens": 10000, "risk_level": "high"},
            ]
        )
        self.assertEqual(summary["offloaded_count"], 3)
        self.assertEqual(summary["frontier_count"], 1)
        self.assertEqual(summary["offload_rate_pct"], 75.0)
        self.assertGreater(summary["total_est_usd_saved"], 0.15)


class TestCompressedDiffTrajectoryPacker98(unittest.TestCase):
    def test_packs_multiturn_transcript_with_measurable_compression(self) -> None:
        packer = cfv2.CompressedDiffTrajectoryPacker()
        verbose_row = {
            "task_id": "mt-001",
            "split": "dev",
            "verified": True,
            "wrong_accepted": False,
            "target_file": "cache.py",
            "prompt": (
                "<environment_context>\n  <cwd>/tmp/harnessbench-abc12345</cwd>\n  <shell>bash</shell>\n"
                "  <env>PATH=/usr/bin:/bin LONG_BOILERPLATE_ENV=1</env>\n</environment_context>\n"
                "Fix off-by-one eviction bug in `evict_oldest` inside cache.py so capacity is respected."
            ),
            "failed_code": "def evict_oldest(items, cap):\n    while len(items) > cap + 1:\n        items.pop(0)\n    return items\n",
            "verified_fix": "def evict_oldest(items, cap):\n    while len(items) > cap:\n        items.pop(0)\n    return items\n",
            "compiler_feedback": (
                "Compiling test suite...\nRunning 14 tests...\n"
                "AssertionError: expected len(items) == 3, got 4\n"
                "FAIL: test_evict_capacity\nDone in 0.42s\n"
            ),
            "turns": [
                {"role": "user", "content": "Please inspect cache.py and fix the eviction bug. " + ("noise " * 60)},
                {"role": "assistant", "content": "Reading file and thinking through lots of details. " + ("thinking " * 60)},
                {"role": "tool", "content": "Running pytest...\nAssertionError: expected len(items) == 3, got 4\n"},
            ],
        }
        with tempfile.TemporaryDirectory() as td:
            out_path = Path(td) / "packed.jsonl"
            packed_rows, summary = packer.pack_dataset([verbose_row], output_path=out_path)
            self.assertTrue(out_path.is_file())
            self.assertEqual(summary["rows_packed"], 1)
            self.assertGreater(summary["byte_compression_ratio"], 2.0)
            self.assertGreater(summary["token_compression_ratio"], 2.0)

            pr = packed_rows[0]
            self.assertNotIn("<environment_context>", pr["spec"])
            self.assertIn("-    while len(items) > cap + 1:", pr["minimal_unified_diff"])
            self.assertIn("+    while len(items) > cap:", pr["minimal_unified_diff"])
            self.assertIn("AssertionError", pr["compiler_feedback"])
            self.assertNotIn("Compiling test suite", pr["compiler_feedback"])

    def test_real_trajectories_pack_compression(self) -> None:
        if not cfv2.DEFAULT_VERIFIED_TRAJECTORIES.is_file():
            self.skipTest("Real verified trajectories file not present")
        rows = cfv2._read_jsonl(cfv2.DEFAULT_VERIFIED_TRAJECTORIES, max_rows=50)
        packer = cfv2.CompressedDiffTrajectoryPacker()
        packed, summary = packer.pack_dataset(rows)
        self.assertEqual(len(packed), 50)
        self.assertGreater(summary["byte_compression_ratio"], 1.5)
        self.assertGreater(summary["token_compression_ratio"], 1.4)


class TestEnergyEfficiencyDashboard99(unittest.TestCase):
    def test_nvidia_smi_parser_and_dashboard_generation(self) -> None:
        mock_csv = (
            "0, NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition, 42.50, 33164, 97887, 12\n"
            "1, NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition, 19.75, 86570, 97887, 0\n"
        )
        gpus = cfv2.parse_nvidia_smi_csv(mock_csv)
        self.assertEqual(len(gpus), 2)
        self.assertAlmostEqual(gpus[0].power_draw_watts, 42.50, places=2)
        self.assertAlmostEqual(gpus[1].power_draw_watts, 19.75, places=2)

        with tempfile.TemporaryDirectory() as td:
            tdir = Path(td)
            ph = tdir / "pipeline_health.json"
            ph.write_text(
                json.dumps(
                    {
                        "north_star_economics": {
                            "verified_solves": 20,
                            "total_eval_calls": 50,
                            "local_gpu_hours": 1.0,
                            "local_kwh": 0.20,
                            "frontier_usd_per_turn": 0.30,
                            "est_daily_frontier_usd": 420.0,
                        }
                    }
                ),
                encoding="utf-8",
            )
            out_json = tdir / "ENERGY_EFFICIENCY.json"
            out_md = tdir / "ENERGY_EFFICIENCY.md"
            dash = cfv2.EnergyEfficiencyDashboard(
                electricity_usd_per_kwh=0.14,
                nvidia_smi_runner=lambda: mock_csv,
            )
            rep = dash.generate_dashboard(
                pipeline_health_path=ph,
                fusen_routing_path=tdir / "missing.jsonl",
                capture_dir=tdir / "missing_dir",
                out_json=out_json,
                out_md=out_md,
                write_files=True,
            )
            self.assertTrue(out_json.is_file())
            self.assertTrue(out_md.is_file())
            # 20 solves / 200 Wh = 0.1 solves/Wh; cost = 0.20 * $0.14 = $0.028 -> 714.29 solves/$
            hm = rep["headline_metrics"]
            self.assertAlmostEqual(hm["verified_solves_per_wh_local"], 0.1, places=4)
            self.assertAlmostEqual(hm["verified_solves_per_dollar_local"], 714.29, places=1)
            self.assertAlmostEqual(rep["live_gpu_telemetry"]["total_power_draw_watts"], 62.25, places=2)
            md_text = out_md.read_text(encoding="utf-8")
            self.assertIn("Verified Solves per Dollar", md_text)
            self.assertIn("Verified Solves per Watt-Hour", md_text)


class TestZeroTouchFlywheelAutoTuner100And58(unittest.TestCase):
    def test_triggers_58_rlcd_recalibration_when_ece_exceeds_005(self) -> None:
        tuner = cfv2.ZeroTouchFlywheelAutoTuner(target_parity_pct=98.0, max_daily_usd=100.0)
        with tempfile.TemporaryDirectory() as td:
            out_plan = Path(td) / "FLYWHEEL_AUTOTUNE_PLAN.json"
            plan = tuner.compute_plan(
                rlcd_state={"calibrated": True, "ece_after": 0.082, "brier_after": 0.29},
                canary_verdicts=[],
                daily_usd_spend=85.0,
                observed_parity_pct=98.5,
                out_path=out_plan,
            )
            self.assertTrue(out_plan.is_file())
            self.assertTrue(plan["proposed_params"]["recalibrate_rlcd"])
            self.assertIn("TRIGGER_58_RLCD_RECALIBRATION", plan["actions"])
            self.assertGreater(
                plan["proposed_params"]["fusen_decision_threshold"],
                plan["incumbent_params"]["fusen_decision_threshold"],
            )
            self.assertTrue(plan["safety_gate"]["bounded_updates_verified"])

    def test_shifts_local_when_daily_usd_exceeds_100_and_healthy(self) -> None:
        tuner = cfv2.ZeroTouchFlywheelAutoTuner(target_parity_pct=98.0, max_daily_usd=100.0)
        plan = tuner.compute_plan(
            rlcd_state={"calibrated": True, "ece_after": 0.018, "brier_after": 0.21},
            canary_verdicts=[{"verdict": "PROMOTE", "canary": {"wrong_accepted": 0, "pass_rate": 0.99}}],
            daily_usd_spend=450.0,
            observed_parity_pct=99.0,
            current_params={"fusen_decision_threshold": 0.72, "speculative_draft_length": 4, "fusen_mode_default": "fusen"},
            out_path=None,
        )
        self.assertFalse(plan["proposed_params"]["recalibrate_rlcd"])
        self.assertEqual(plan["proposed_params"]["fusen_mode_default"], "fusen-fast")
        self.assertLess(plan["proposed_params"]["fusen_decision_threshold"], 0.72)
        self.assertEqual(plan["proposed_params"]["speculative_draft_length"], 5)
        self.assertIn("SHIFT_LOCAL_FOR_USD_SLA", plan["actions"])

    def test_canary_wrong_accepted_freezes_and_stays_strictly_bounded(self) -> None:
        tuner = cfv2.ZeroTouchFlywheelAutoTuner(target_parity_pct=98.0, max_daily_usd=100.0)
        plan = tuner.compute_plan(
            rlcd_state={"calibrated": True, "ece_after": 0.09, "brier_after": 0.35},
            canary_verdicts=[{"verdict": "ROLLBACK", "canary": {"wrong_accepted": 2, "pass_rate": 0.75}}],
            daily_usd_spend=50.0,
            observed_parity_pct=94.0,
            current_params={"fusen_decision_threshold": 0.89, "speculative_draft_length": 2, "fusen_mode_default": "fusen-max"},
            out_path=None,
        )
        self.assertTrue(plan["safety_gate"]["canary_freeze"])
        self.assertTrue(plan["safety_gate"]["bounded_updates_verified"])
        # Strictly clamped to upper/lower bounds!
        self.assertLessEqual(plan["proposed_params"]["fusen_decision_threshold"], 0.90)
        self.assertGreaterEqual(plan["proposed_params"]["speculative_draft_length"], 2)
        self.assertEqual(plan["proposed_params"]["fusen_mode_default"], "fusen-max")
        self.assertTrue(plan["proposed_params"]["recalibrate_rlcd"])


if __name__ == "__main__":
    unittest.main()
