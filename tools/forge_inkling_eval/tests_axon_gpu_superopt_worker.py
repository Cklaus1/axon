#!/usr/bin/env python3
"""Unit tests for `axon_gpu_superopt_worker.py` (100% pure CPU, zero GPU claims)."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import axon_gpu_superopt_worker as gsw  # noqa: E402


class TestAxonGpuSuperoptWorker(unittest.TestCase):
    def test_self_test_passes(self) -> None:
        res = gsw.self_test()
        self.assertEqual(res["self_test"], "PASS")
        self.assertIn("gpu_queue_cmd_gpu0_short_600", res["checks"])

    def test_blackout_boundaries_et(self) -> None:
        self.assertFalse(gsw.check_blackout_et(gsw.parse_now_et("2026-12-04T03:49:00-05:00"))["in_blackout"])
        self.assertTrue(gsw.check_blackout_et(gsw.parse_now_et("2026-12-04T03:50:00-05:00"))["in_blackout"])
        self.assertTrue(gsw.check_blackout_et(gsw.parse_now_et("2026-12-04T06:59:00-05:00"))["in_blackout"])
        self.assertTrue(gsw.check_blackout_et(gsw.parse_now_et("2026-12-04T07:04:59-05:00"))["in_blackout"])
        self.assertFalse(gsw.check_blackout_et(gsw.parse_now_et("2026-12-04T07:05:00-05:00"))["in_blackout"])
        self.assertFalse(gsw.check_blackout_et(gsw.parse_now_et("2026-12-04T22:30:00-05:00"))["in_blackout"])

    def test_gpu_queue_command_and_gpu1_rejection(self) -> None:
        cmd = gsw.build_gpu_queue_command(
            gpu_queue_script=gsw.DEFAULT_GPU_QUEUE_SCRIPT,
            gpu0_lock=gsw.DEFAULT_GPU0_LOCK,
            short_bound_s=600,
            kernels_csv="rmsnorm,swiglu",
        )
        self.assertEqual(cmd[1], str(gsw.DEFAULT_GPU_QUEUE_SCRIPT))
        self.assertEqual(cmd[cmd.index("--lock") + 1], str(gsw.DEFAULT_GPU0_LOCK))
        self.assertEqual(cmd[cmd.index("--class") + 1], "short")
        self.assertEqual(cmd[cmd.index("--short-bound") + 1], "600")
        self.assertIn("CUDA_VISIBLE_DEVICES=0", cmd)
        self.assertIn("--inside-gpu-queue", cmd)

        with self.assertRaises(gsw.GpuSuperoptSafetyError):
            gsw.build_gpu_queue_command(gpu0_lock=Path("/home/cklaus/projects/aicoding/cere/wt/gpu1-dev.lock"))
        with self.assertRaises(gsw.GpuSuperoptSafetyError):
            gsw.build_gpu_queue_command(gpu0_lock=Path("/tmp/cere-bench-g1.lock"))
        with self.assertRaises(gsw.GpuSuperoptSafetyError):
            gsw.build_gpu_queue_command(short_bound_s=601)

    def test_live_outer_exec_invokes_gpu_queue_only_outside_blackout(self) -> None:
        calls: list[list[str]] = []

        def fake_exec(cmd: list[str], timeout_s: int) -> dict[str, Any]:
            calls.append(cmd)
            return {"ok": True, "returncode": 0, "stdout": "ok", "stderr": "", "elapsed_s": 0.1}

        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            res = gsw.run_worker(
                dry_run=False,
                now_et="2026-12-04T22:30:00-05:00",
                queue_path=tmp / "missing_q.jsonl",
                hot_loop_tickets_path=tmp / "missing_t.jsonl",
                dapo_out_path=tmp / "dapo.jsonl",
                mirror_dapo_path=None,
                ledger_path=tmp / "ledger.jsonl",
                report_path=tmp / "report.md",
                executor=fake_exec,
            )
            self.assertEqual(res["status"], "completed_queued_gpu0")
            self.assertEqual(len(calls), 1)
            self.assertIn(str(gsw.DEFAULT_GPU0_LOCK), calls[0])
            self.assertIn("--short-bound", calls[0])

    def test_gate_and_dedup_append(self) -> None:
        good = {
            "kernel_id": "k_good",
            "cere_kernel_id": "k7",
            "target": "cuda_sm120",
            "fn_name": "cere_branchless_swiglu_sm120",
            "kernel_family": "custom",
            "source_lang": "cuda",
            "dtype": "fp32",
            "shape_desc": "B=64, N=14336, fp32",
            "shape": {"b": 64, "n": 14336},
            "strategy": "BranchlessFmaSelect",
            "baseline_code": "void base() {}",
            "optimized_code": "void opt() { /* faster */ }",
            "verify": {"passed": True, "wrong_acc": 0, "elements_checked": 1024, "nan_count": 0, "inf_count": 0},
            "abba": {
                "speedup_x": 1.006,
                "paired_abba_speedup_x": 1.0055,
                "baseline_median_us": 10.0,
                "candidate_median_us": 9.94,
                "effective_gbps": 900.0,
            },
        }
        v = gsw.evaluate_candidate_gate(good, min_speedup_pct=0.5)
        self.assertTrue(v["accepted"])

        slow = json.loads(json.dumps(good))
        slow["abba"]["paired_abba_speedup_x"] = 1.004
        self.assertFalse(gsw.evaluate_candidate_gate(slow, min_speedup_pct=0.5)["accepted"])

        wrong = json.loads(json.dumps(good))
        wrong["verify"]["wrong_acc"] = 1
        wrong["abba"]["speedup_x"] = 9.0
        wrong["abba"]["paired_abba_speedup_x"] = 9.0
        self.assertEqual(gsw.evaluate_candidate_gate(wrong, min_speedup_pct=0.5)["status"], "rejected_wrong_acc")

        with tempfile.TemporaryDirectory() as td:
            dapo_p = Path(td) / "superopt_gpu_wins_dapo.jsonl"
            mirror_p = Path(td) / "mirror_gpu_wins.jsonl"
            pair = gsw.build_verified_gpu_dapo_record(good, min_speedup_pct=0.5)
            assert pair is not None
            s1 = gsw.append_deduped_gpu_wins([pair], dapo_out_path=dapo_p, mirror_path=mirror_p)
            self.assertEqual(s1["appended_new"], 1)
            self.assertEqual(len(gsw.read_jsonl(mirror_p)), 1)
            s2 = gsw.append_deduped_gpu_wins([pair], dapo_out_path=dapo_p, mirror_path=mirror_p)
            self.assertEqual(s2["appended_new"], 0)
            self.assertEqual(s2["deduped_existing"], 1)

    def test_cere_math_pregate_fail_soft_and_fail_closed_exit5(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            soft = gsw.run_cere_math_pregate(cere_math_bin=tmp / "missing-cere-math")
            self.assertTrue(soft["ok"])
            self.assertTrue(soft["cere_math_gate_ok"])
            self.assertEqual(soft["status"], "skipped_binary_missing")
            self.assertIsInstance(soft["cere_math_gate_ms"], float)

            gpu_calls: list[list[str]] = []

            def gpu_exec(cmd: list[str], timeout_s: int) -> dict[str, Any]:
                gpu_calls.append(cmd)
                return {"ok": True, "returncode": 0, "stdout": "ok", "stderr": "", "elapsed_s": 0.1}

            def cmath_fail5(cmd: list[str], timeout_s: int) -> dict[str, Any]:
                return {"ok": False, "returncode": 5, "stdout": json.dumps({"all_pass": False}), "stderr": "gate_failed"}

            res = gsw.run_worker(
                dry_run=False,
                now_et="2026-12-04T22:30:00-05:00",
                ledger_path=tmp / "ledger.jsonl",
                report_path=tmp / "report.md",
                executor=gpu_exec,
                cere_math_executor=cmath_fail5,
            )
            self.assertEqual(res["status"], "failed_cere_math_pregate")
            self.assertFalse(res["cere_math_gate_ok"])
            self.assertFalse(res["gpu_claimed"])
            self.assertEqual(gpu_calls, [])
            rows = gsw.read_jsonl(tmp / "ledger.jsonl")
            self.assertEqual(len(rows), 1)
            self.assertFalse(rows[0]["cere_math_gate_ok"])
            self.assertIn("cere_math_gate_ms", rows[0])

    def test_pillar1_superopt_gate_accepts_with_cross_model_replay_and_ledger(self) -> None:
        if not gsw.DEFAULT_CERE_MATH_BIN.is_file():
            self.skipTest("live cere-math binary not present")

        gpu_calls: list[list[str]] = []

        def fake_gpu_exec(cmd: list[str], timeout_s: int) -> dict[str, Any]:
            gpu_calls.append(cmd)
            return {"ok": True, "returncode": 0, "stdout": "ok", "stderr": "", "elapsed_s": 0.05}

        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            cap_ledger = tmp / "cere_math_capability_ledger.jsonl"
            tele_out = tmp / "cere_math_telemetry.jsonl"
            res = gsw.run_worker(
                dry_run=False,
                now_et="2026-12-04T22:30:00-05:00",
                queue_path=tmp / "missing_q.jsonl",
                hot_loop_tickets_path=tmp / "missing_t.jsonl",
                dapo_out_path=tmp / "dapo.jsonl",
                mirror_dapo_path=None,
                ledger_path=tmp / "ledger.jsonl",
                report_path=tmp / "report.md",
                max_candidates=2,
                kernels_override="rmsnorm,swiglu",
                executor=fake_gpu_exec,
                capability_ledger_path=cap_ledger,
                replay_models_dir=gsw.DEFAULT_REPLAY_MODELS_DIR,
                cere_math_telemetry_path=tele_out,
            )
            self.assertEqual(res["status"], "completed_queued_gpu0")
            self.assertTrue(res["superopt_gate_ok"])
            self.assertIsInstance(res["superopt_gate_ms"], float)
            self.assertIn("qwen38-flash-next", res["replay_targets"])
            self.assertIn("dice-8b", res["replay_targets"])
            self.assertIsInstance(res["capability_ledger_entry"], dict)
            self.assertTrue(str(res["capability_ledger_entry"]["asset_id"]).startswith("sha256:"))
            self.assertEqual(len(gpu_calls), 1)
            # Durable capability ledger & telemetry written inside tmp only
            cap_rows = gsw.read_jsonl(cap_ledger)
            self.assertEqual(len(cap_rows), 2)
            self.assertTrue(tele_out.is_file() and len(gsw.read_jsonl(tele_out)) >= 2)

    def test_pillar1_superopt_gate_rejects_bad_candidate_skips_gpu0(self) -> None:
        if not gsw.DEFAULT_CERE_MATH_BIN.is_file():
            self.skipTest("live cere-math binary not present")

        gpu_calls: list[list[str]] = []

        def forbid_gpu_exec(cmd: list[str], timeout_s: int) -> dict[str, Any]:
            gpu_calls.append(cmd)
            raise AssertionError("GPU 0 queue must NOT be acquired when superopt-gate rejects!")

        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            bad_q = tmp / "gpu_superopt_queue.jsonl"
            bad_q.write_text(
                json.dumps(
                    {
                        "candidate_id": "bad-abi-tap-sorry-k0",
                        "kernel_group": "rmsnorm",
                        "fn_name": "bad_rmsnorm_sm120",
                        "priority_score": 999.0,
                        "preserves_taps": False,
                        "preserves_abi_v5": False,
                        "axiom_class": "unsound",
                        "status": "ready",
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            cap_ledger = tmp / "cere_math_capability_ledger.jsonl"
            tele_out = tmp / "cere_math_telemetry.jsonl"
            res = gsw.run_worker(
                dry_run=False,
                now_et="2026-12-04T22:30:00-05:00",
                queue_path=bad_q,
                hot_loop_tickets_path=tmp / "missing_t.jsonl",
                dapo_out_path=tmp / "dapo.jsonl",
                mirror_dapo_path=None,
                ledger_path=tmp / "ledger.jsonl",
                report_path=tmp / "report.md",
                max_candidates=1,
                kernels_override="rmsnorm",
                executor=forbid_gpu_exec,
                capability_ledger_path=cap_ledger,
                replay_models_dir=gsw.DEFAULT_REPLAY_MODELS_DIR,
                cere_math_telemetry_path=tele_out,
            )
            self.assertEqual(res["status"], "failed_cere_math_superopt_gate")
            self.assertFalse(res["superopt_gate_ok"])
            self.assertFalse(res["gpu_claimed"])
            self.assertIsNone(res["capability_ledger_entry"])
            self.assertEqual(gpu_calls, [])
            self.assertGreaterEqual(len(res["cere_math_superopt_gate"]["rejection_reasons"]), 2)
            rows = gsw.read_jsonl(tmp / "ledger.jsonl")
            self.assertEqual(len(rows), 1)
            self.assertFalse(rows[0]["superopt_gate_ok"])
            self.assertIn("superopt_gate_ms", rows[0])
            self.assertFalse(cap_ledger.exists())

    def test_pillar1_superopt_gate_fail_soft_missing_binary(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            res = gsw.run_cere_math_superopt_gate(
                [dict(gsw.BUILTIN_GPU_CANDIDATES[0])],
                cere_math_bin=tmp / "nonexistent-cere-math",
                capability_ledger_path=tmp / "cap.jsonl",
                telemetry_out_path=tmp / "tele.jsonl",
            )
            self.assertTrue(res["ok"])
            self.assertTrue(res["superopt_gate_ok"])
            self.assertEqual(res["status"], "skipped_binary_missing")


if __name__ == "__main__":
    unittest.main()
