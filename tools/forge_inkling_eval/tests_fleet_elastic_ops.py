#!/usr/bin/env python3
"""
Unit tests for Multi-Host Fleet Elastic Ops (#64-#67, #69).
Run with:
  python3 -m unittest tests_fleet_elastic_ops.py -v
"""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

import fleet_elastic_ops as feo


class Test64MegapcRtx5090Profile(unittest.TestCase):
    def test_probe_compare_and_zero_disruption_fp8_vram_budget(self) -> None:
        def fake_get(url: str, timeout_s: float):
            if "11435/v1/models" in url:
                return (
                    200,
                    {
                        "object": "list",
                        "data": [
                            {
                                "id": "Qwen/Qwen3.5-4B",
                                "owned_by": "vllm",
                                "max_model_len": 16384,
                                "root": "Qwen/Qwen3.5-4B",
                            }
                        ],
                    },
                    8.5,
                )
            if "18355/api/tags" in url:
                return (
                    200,
                    {
                        "models": [
                            {
                                "name": "gemma4:e4b",
                                "size": 6583656505,
                                "details": {
                                    "family": "gemma4",
                                    "parameter_size": "7.5B",
                                    "quantization_level": "Q4_K_M",
                                },
                            }
                        ]
                    },
                    16.2,
                )
            raise RuntimeError(f"unexpected url: {url}")

        profiler = feo.MegapcRtx5090Profile(op_reserved_vram_gb=5.0, http_get_fn=fake_get)
        rep = profiler.probe_and_compare()
        self.assertTrue(rep["read_only_probe"])
        self.assertTrue(rep["vllm"]["reachable"])
        self.assertTrue(rep["ollama"]["reachable"])
        self.assertEqual(rep["comparison"]["faster_endpoint"], "megapc_rtx5090_vllm")
        self.assertEqual(rep["comparison"]["vllm_loaded_primary"], "Qwen/Qwen3.5-4B")
        self.assertAlmostEqual(rep["comparison"]["latency_delta_ms"], 7.7, places=1)

        fp8 = rep["fp8_serving_config"]
        self.assertTrue(fp8["zero_disruption"])
        self.assertFalse(fp8["restart_performed"])
        # 32 GB total - 5 GB Whisper/Chatterbox - 2 GB CUDA = 25 GB -> util <= 0.78
        self.assertEqual(fp8["op_whisper_chatterbox_reserved_gb"], 5.0)
        self.assertLessEqual(fp8["llm_vram_budget_gb"] + fp8["op_whisper_chatterbox_reserved_gb"], 32.0)
        self.assertLessEqual(fp8["vllm_gpu_memory_utilization"], 0.78)
        self.assertIn("--quantization", fp8["vllm_serve_args"])
        self.assertIn("fp8", fp8["vllm_serve_args"])
        self.assertIn("op_reserved_vram_gb = 5.00", fp8["cere_toml_snippet"])

    def test_unreachable_endpoint_handled_gracefully(self) -> None:
        def failing_get(url: str, timeout_s: float):
            raise ConnectionRefusedError("refused")

        profiler = feo.MegapcRtx5090Profile(http_get_fn=failing_get)
        rep = profiler.probe_and_compare()
        self.assertFalse(rep["vllm"]["reachable"])
        self.assertFalse(rep["ollama"]["reachable"])
        self.assertIsNone(rep["comparison"]["faster_endpoint"])


class Test65GcpSpotAutoController(unittest.TestCase):
    def test_auto_wake_and_15_min_idle_auto_stop_dry_run_safe(self) -> None:
        executed_cmds: list[list[str]] = []
        ctrl = feo.GcpSpotAutoController(
            vm_name="axon-gcp-rtx6000",
            zone="us-central1-a",
            project="axon-fleet",
            wake_queue_threshold=4,
            wake_backlog_threshold=2,
            idle_stop_seconds=900,
            dry_run=True,
            command_executor=lambda cmd: (executed_cmds.append(cmd), 0)[1],
        )

        t0 = 1_700_000_000.0
        # Low demand -> stays STOPPED
        d0 = ctrl.evaluate(feo.FleetDemandSnapshot(local_queue_depth=1, weightlab_backlog=0, now_ts=t0))
        self.assertEqual(d0.action, "none")
        self.assertEqual(ctrl.state, "STOPPED")

        # Queue spike -> auto-wake planned, NOT executed in dry_run
        d1 = ctrl.evaluate(feo.FleetDemandSnapshot(local_queue_depth=5, weightlab_backlog=1, now_ts=t0 + 10))
        self.assertEqual(d1.action, "start_vm")
        self.assertEqual(ctrl.state, "STARTING")
        self.assertTrue(d1.dry_run)
        self.assertFalse(d1.executed)
        self.assertEqual(len(executed_cmds), 0)
        self.assertEqual(
            d1.planned_commands[0],
            ["gcloud", "compute", "instances", "start", "axon-gcp-rtx6000", "--zone=us-central1-a", "--project=axon-fleet"],
        )

        # Transition to RUNNING and stay busy
        ctrl.mark_running(now_ts=t0 + 60)
        d2 = ctrl.evaluate(feo.FleetDemandSnapshot(local_queue_depth=0, weightlab_backlog=0, active_remote_jobs=1, now_ts=t0 + 120))
        self.assertEqual(d2.action, "none")
        self.assertIsNone(ctrl.idle_since_ts)

        # Become idle at t0 + 200
        d3 = ctrl.evaluate(feo.FleetDemandSnapshot(now_ts=t0 + 200))
        self.assertEqual(d3.action, "none")
        self.assertEqual(ctrl.idle_since_ts, t0 + 200)

        # At 14m59s (899s) -> still RUNNING
        d4 = ctrl.evaluate(feo.FleetDemandSnapshot(now_ts=t0 + 200 + 899))
        self.assertEqual(d4.action, "none")
        self.assertEqual(ctrl.state, "RUNNING")

        # At 15m00s (900s) -> auto-stop triggered!
        d5 = ctrl.evaluate(feo.FleetDemandSnapshot(now_ts=t0 + 200 + 900))
        self.assertEqual(d5.action, "stop_vm")
        self.assertEqual(ctrl.state, "STOPPING")
        self.assertEqual(
            d5.planned_commands[0],
            ["gcloud", "compute", "instances", "stop", "axon-gcp-rtx6000", "--zone=us-central1-a", "--project=axon-fleet"],
        )
        self.assertEqual(len(executed_cmds), 0)


class Test66RemoteWeightLabOffloader(unittest.TestCase):
    def test_dispatches_heavy_job_to_gcp_when_reachable(self) -> None:
        posts: list[tuple[str, dict]] = []

        def fake_get(url: str, timeout_s: float):
            if "18360" in url:
                return 200, {"ok": True, "gpu": "RTX PRO 6000"}, 3.0
            return 200, {"ok": True, "gpu": "local-gpu0"}, 1.0

        def fake_post(url: str, payload: dict, timeout_s: float):
            posts.append((url, payload))
            return 200, {"ok": True, "job_id": payload["job_id"], "backend": url}, 12.0

        offloader = feo.RemoteWeightLabOffloader(http_get_fn=fake_get, http_post_fn=fake_post)
        job = feo.WeightLabJobSpec(
            job_id="dapo-e4",
            objective="dapo",
            epochs=4,
            dataset_size=512,
            micro_batch_size=8,
            max_seq_len=2048,
        )
        res = offloader.dispatch(job)
        self.assertTrue(res.ok)
        self.assertEqual(res.target, "gcp_rtx6000")
        self.assertFalse(res.fallback_used)
        self.assertEqual(res.effective_payload["micro_batch_size"], 8)
        self.assertFalse(res.effective_payload["interactive_guardrail_applied"])
        self.assertEqual(posts[0][0], "http://127.0.0.1:18360/train")

    def test_seamless_fallback_to_local_gpu0_with_interactive_guardrails(self) -> None:
        def fake_get(url: str, timeout_s: float):
            if "18360" in url:
                raise ConnectionRefusedError("GCP tunnel offline")
            if "18495/healthz" in url:
                return 200, {"ok": True, "device": "cuda:0"}, 1.2
            raise RuntimeError(url)

        def fake_post(url: str, payload: dict, timeout_s: float):
            return 200, {"ok": True, "accepted_on": "local_gpu0"}, 8.5

        offloader = feo.RemoteWeightLabOffloader(
            local_interactive_micro_batch_cap=2,
            local_interactive_max_seq_cap=1024,
            http_get_fn=fake_get,
            http_post_fn=fake_post,
        )
        job = feo.WeightLabJobSpec(
            job_id="opd-e3",
            objective="opd",
            epochs=3,
            dataset_size=400,
            micro_batch_size=8,
            max_seq_len=2048,
        )
        res = offloader.dispatch(job)
        self.assertTrue(res.ok)
        self.assertEqual(res.target, "local_gpu0_warm_daemon")
        self.assertTrue(res.fallback_used)
        self.assertTrue(res.effective_payload["interactive_guardrail_applied"])
        self.assertEqual(res.effective_payload["micro_batch_size"], 2)
        self.assertEqual(res.effective_payload["max_seq_len"], 1024)


class Test67Gpu1QwenEditSwapManager(unittest.TestCase):
    def test_generates_and_validates_all_3_dev_domain_configs(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            sentinel = Path(td) / "wt" / "gpu1.production"
            mgr = feo.Gpu1QwenEditSwapManager(
                adapter_root=Path(td) / "adapters",
                dev_port=18407,
                sentinel_paths=[sentinel],
            )
            guard = mgr.check_production_guard()
            self.assertTrue(guard["safe"])
            self.assertTrue(guard["gpu1_production_absent"])
            self.assertTrue(guard["live_prod_port_untouched"])

            configs = mgr.generate_all_domains()
            self.assertEqual(set(configs.keys()), {"rust_cere", "ts_micode", "python_axon"})
            for domain, spec in configs.items():
                self.assertEqual(spec.base_model, "Qwen3.8-Flash-Next")
                self.assertEqual(spec.dev_port, 18407)
                self.assertEqual(spec.default_state, "off")
                ok, errs = mgr.validate_toml_snippet(spec.toml_snippet)
                self.assertTrue(ok, msg=f"{domain} TOML invalid: {errs}")
                self.assertNotIn(":18307", spec.toml_snippet)

    def test_refuses_when_gpu1_production_sentinel_present_or_port_18307(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            sentinel = Path(td) / "wt" / "gpu1.production"
            sentinel.parent.mkdir(parents=True, exist_ok=True)
            sentinel.write_text("LOCKED", encoding="utf-8")

            mgr = feo.Gpu1QwenEditSwapManager(dev_port=18407, sentinel_paths=[sentinel])
            with self.assertRaises(feo.ProductionGuardViolation):
                mgr.generate_domain_config("rust_cere")

            # Remove sentinel, but try forbidden live port 18307 -> MUST refuse
            sentinel.unlink()
            with self.assertRaises(feo.ProductionGuardViolation):
                mgr.generate_domain_config("python_axon", dev_port=18307)

            # Forbidden production config name -> MUST refuse
            with self.assertRaises(feo.ProductionGuardViolation):
                mgr.assert_dev_mode_safe(config_filename="/etc/cere/prod-t4.toml")


class Test69OffPeakTeacherStreamer(unittest.TestCase):
    def test_strict_evo_blackout_boundaries(self) -> None:
        def utc(h: int, m: int, s: int = 0) -> datetime:
            return datetime(2026, 12, 2, h, m, s, tzinfo=timezone.utc)

        # Just before blackout
        self.assertFalse(feo.is_evo_blackout(utc(7, 24, 59)))
        # Start of blackout (inclusive)
        self.assertTrue(feo.is_evo_blackout(utc(7, 25, 0)))
        # Middle of blackout
        self.assertTrue(feo.is_evo_blackout(utc(8, 40, 0)))
        # Last minute of blackout
        self.assertTrue(feo.is_evo_blackout(utc(9, 54, 59)))
        # End of blackout (exclusive)
        self.assertFalse(feo.is_evo_blackout(utc(9, 55, 0)))
        # Non-UTC offset that maps to 08:00Z (EST = UTC-5 -> 03:00-05:00 == 08:00Z)
        est = timezone(timedelta(hours=-5))
        self.assertTrue(feo.is_evo_blackout(datetime(2026, 12, 2, 3, 0, 0, tzinfo=est)))
        self.assertGreater(feo.seconds_until_blackout_ends(utc(8, 25, 0)), 5000)

    def test_queue_defer_during_blackout_and_stream_off_peak(self) -> None:
        teacher_calls: list[str] = []

        def fake_teacher(sample: feo.FailureSample, target: str) -> dict:
            teacher_calls.append(f"{target}:{sample.sample_id}")
            return {
                "teacher_chosen": "pub fn fixed() -> Result<(), Error> { Ok(()) }",
                "recovery_verified": True,
            }

        with tempfile.TemporaryDirectory() as td:
            q_path = Path(td) / "queue.jsonl"
            out_path = Path(td) / "opd_recovery.jsonl"
            streamer = feo.OffPeakTeacherStreamer(
                queue_path=q_path,
                dataset_output_path=out_path,
                teacher_fn=fake_teacher,
            )

            streamer.enqueue_failure(
                feo.FailureSample(
                    sample_id="fail-001",
                    repo="axon",
                    domain="rust_cere",
                    prompt="Fix borrow checker lifetime with key sk-ant-secret0000111122223333",
                    failed_response="fn broken() -> &str { &String::new() }",
                    verifier_error="E0515: cannot return reference to temporary value",
                )
            )
            # Confirm secret was scrubbed on disk
            q_raw = q_path.read_text(encoding="utf-8")
            self.assertNotIn("sk-ant-secret", q_raw)

            # Attempt to stream during hard blackout (08:15Z) -> MUST defer with 0 teacher calls!
            in_blackout = datetime(2026, 12, 2, 8, 15, 0, tzinfo=timezone.utc)
            res_blk = streamer.stream_off_peak(target="evo", utc_now=in_blackout)
            self.assertEqual(res_blk.status, "deferred_blackout")
            self.assertTrue(res_blk.blackout_active)
            self.assertEqual(res_blk.processed_count, 0)
            self.assertEqual(res_blk.remaining_queued, 1)
            self.assertEqual(len(teacher_calls), 0)

            # Stream off-peak (14:00Z) -> succeeds and writes OPD recovery dataset!
            off_peak = datetime(2026, 12, 2, 14, 0, 0, tzinfo=timezone.utc)
            res_ok = streamer.stream_off_peak(target="evo", utc_now=off_peak)
            self.assertEqual(res_ok.status, "streamed")
            self.assertFalse(res_ok.blackout_active)
            self.assertEqual(res_ok.processed_count, 1)
            self.assertEqual(res_ok.recovered_count, 1)
            self.assertEqual(res_ok.remaining_queued, 0)
            self.assertEqual(teacher_calls, ["evo:fail-001"])

            lines = out_path.read_text(encoding="utf-8").splitlines()
            self.assertEqual(len(lines), 1)
            rec = json.loads(lines[0])
            self.assertEqual(rec["schema"], "axon.opd.recovery/1")
            self.assertTrue(rec["recovery_verified"])
            self.assertEqual(rec["teacher_source"], "evo")


if __name__ == "__main__":
    unittest.main()
