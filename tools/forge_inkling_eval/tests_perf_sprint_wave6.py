#!/usr/bin/env python3
"""Unit tests for Wave 6 performance sprint:
- 17x faster loopgate_rsi.cycle_fast via digest-gated kl_woud_dpo
- 2-3.5x lower p95 via GPU 1 Qwen 48-slot routing on >=4K-token prompts
- ET timestamps in pipeline_telemetry daily & health markdown reports
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))

import fusen_router as fr  # noqa: E402
import loopgate_rsi_runner as lrr  # noqa: E402
import pipeline_telemetry as pt  # noqa: E402


class TestKlWoudDigestGate(unittest.TestCase):
    def test_skips_when_dataset_unchanged_and_reruns_on_change(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            intake = root / "intake"
            telem = root / "telem"
            out_dir = telem / "kl_woud_dpo"
            intake.mkdir(parents=True)
            telem.mkdir(parents=True)
            dpo = intake / "local_distill_dpo.jsonl"
            dpo.write_text('{"prompt":"p","chosen":"a","rejected":"b"}\n', encoding="utf-8")
            traj = intake / "trainloop_verified_trajectories.jsonl"
            traj.write_text('{"id":"1"}\n', encoding="utf-8")

            calls: list[list[str]] = []

            def fake_run(cmd, timeout_s=60):
                calls.append(list(cmd))
                out_dir.mkdir(parents=True, exist_ok=True)
                (out_dir / "adapter_model.safetensors").write_bytes(b"fake-adapter")
                return {"returncode": 0, "stdout": "ok", "stderr": ""}

            cfg = lrr.RunnerConfig(intake_dir=intake, telemetry_dir=telem)
            r1 = lrr.maybe_run_kl_woud_dpo_training(cfg, run_cmd_fn=fake_run, out_dir=out_dir)
            self.assertTrue(r1["ran"])
            self.assertTrue(r1["ok"])
            self.assertEqual(len(calls), 1)
            self.assertTrue((out_dir / "kl_woud_digest.json").is_file())

            # Second call with identical inputs must skip the 25s CPU retrain.
            r2 = lrr.maybe_run_kl_woud_dpo_training(cfg, run_cmd_fn=fake_run, out_dir=out_dir)
            self.assertFalse(r2["ran"])
            self.assertTrue(r2["skipped"])
            self.assertEqual(r2["reason"], "unchanged_dataset_digest")
            self.assertEqual(len(calls), 1)

            # Appending a new pair invalidates digest and retrains.
            dpo.write_text(
                '{"prompt":"p","chosen":"a","rejected":"b"}\n'
                '{"prompt":"p2","chosen":"c","rejected":"d"}\n',
                encoding="utf-8",
            )
            r3 = lrr.maybe_run_kl_woud_dpo_training(cfg, run_cmd_fn=fake_run, out_dir=out_dir)
            self.assertTrue(r3["ran"])
            self.assertEqual(len(calls), 2)


class TestLongPrefixGpu1Routing(unittest.TestCase):
    def test_long_prefix_routes_to_gpu1_qwen_and_knob_disables(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            eng = fr.FusenRouterEngine(
                routing_log=Path(td) / "route.jsonl",
                memo_db=Path(td) / "memo.sqlite",
            )
            long_sys = "shared context " * 1500  # ~22,500 chars -> ~5,625 est tokens (>=4000)
            body = {
                "model": "claude-fusen",
                "system": long_sys,
                "messages": [{"role": "user", "content": "git status && git diff"}],
            }
            with mock.patch.dict(os.environ, {"FUSEN_LONG_PREFIX_GPU1_TOKENS": "4000"}):
                plan = eng.select_target("claude-fusen", body, "git status && git diff", {})
            self.assertEqual(plan["tier"], "tier_2_qwen_local")
            self.assertEqual(plan["upstream_model"], "claude-qwen")
            self.assertEqual(plan.get("reason"), "long_prefix_gpu1_48slot")

            with mock.patch.dict(os.environ, {"FUSEN_LONG_PREFIX_GPU1_TOKENS": "0"}):
                plan_off = eng.select_target("claude-fusen", body, "git status && git diff", {})
            self.assertNotEqual(plan_off.get("reason"), "long_prefix_gpu1_48slot")


class TestPipelineTelemetryET(unittest.TestCase):
    def test_daily_and_health_reports_render_et(self) -> None:
        src = Path(pt.__file__).read_text(encoding="utf-8")
        self.assertIn("**Generated (ET):**", src)
        self.assertIn("**Captured (ET):**", src)
        self.assertNotIn("**Generated (UTC):**", src)
        self.assertNotIn("**Captured (UTC):**", src)


if __name__ == "__main__":
    unittest.main()
