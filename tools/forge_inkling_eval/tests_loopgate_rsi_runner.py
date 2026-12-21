#!/usr/bin/env python3
"""
Unit tests for:
  1. `loopgate_rsi_runner.py` — Two-Speed Loopgate RSI Orchestrator, Metrics Ledger,
     Blackout Guards, Watermark Gate, Forgetting/Calibration Promotion Gate, Flock Lock,
     and `RSI_LOOP_REPORT.md` Scorecard.
  2. `trainloop_bridge.py` — Loopgate v4 string outcomes (`harnessbench`, `compilebench`,
     `auto_inferred`), `hard_outcome_verified` propagation on `tool_error_to_success`,
     and `_wait`/`wait` low-signal polling chain filtering.
"""

from __future__ import annotations

import dataclasses
import datetime as dt
import fcntl
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import loopgate_rsi_runner as rsi  # noqa: E402
import trainloop_bridge as tlb  # noqa: E402


def _utc(year: int, month: int, day: int, hour: int, minute: int) -> dt.datetime:
    return dt.datetime(year, month, day, hour, minute, 0, tzinfo=dt.timezone.utc)


def _make_config(tmp: Path) -> rsi.RunnerConfig:
    return rsi.RunnerConfig(
        telemetry_dir=tmp / "telemetry",
        intake_dir=tmp / "intake",
        adapters_dir=tmp / "adapters",
        capture_dir=tmp / "capture",
        trainloop_tools_dir=tmp / "trainloop_tools",
        axon_root=tmp / "axon",
        compilebench_dir=tmp / "compilebench",
        weightlab_url="http://127.0.0.1:18495",
    )


def _mock_cmd_factory(
    *,
    outcomes_loaded: int = 120,
    curated_written: int = 80,
    outcome_backed: int = 60,
    bridge_exported: int = 50,
    bridge_recoveries: int = 40,
    bridge_prefs: int = 10,
    compilebench_ok: bool = True,
    compilebench_oracle_fail: bool = False,
):
    calls: list[list[str]] = []

    def _cmd(cmd: list[str], *, timeout_s: float = 300.0, cwd: Path | None = None) -> dict[str, Any]:
        calls.append(list(cmd))
        joined = " ".join(cmd)
        if "auto-outcomes.js" in joined:
            payload = {
                "scanned": 25,
                "skipped_already": 15,
                "posted_success": 6,
                "posted_failure": 2,
                "posted_abandoned": 2,
                "errors": 0,
            }
            return {"returncode": 0, "stdout": json.dumps(payload), "stderr": "", "elapsed_ms": 12.5}
        if "curate.js" in joined:
            meta = {
                "scanned": 100,
                "written": curated_written,
                "reward_sources": {
                    "outcome": outcome_backed,
                    "judge": 10,
                    "heuristic": max(0, curated_written - outcome_backed - 10),
                },
                "by_preference": {"positive": 50, "negative": 20, "neutral": 10},
                "outcomes_loaded": outcomes_loaded,
            }
            return {
                "returncode": 0,
                "stdout": "",
                "stderr": f"TrainLoop curate: 100 turns scanned\n{json.dumps(meta)}\n",
                "elapsed_ms": 22.0,
            }
        if "trainloop_bridge.py" in joined:
            summary = {
                "schema": "axon.forge.trainloop-intake/1",
                "hard_outcome_sessions_indexed": outcomes_loaded,
                "hard_outcome_verified_passes": max(1, outcomes_loaded - 5),
                "resolved_preference_pairs_harvested": bridge_prefs,
                "tool_recovery_chains_harvested": bridge_recoveries,
                "exported_trajectories_count": bridge_exported,
                "secrets_redacted": 3,
                "mined_primitives_count": 1,
            }
            return {"returncode": 0, "stdout": json.dumps(summary), "stderr": "", "elapsed_ms": 31.0}
        if "compilebench" in joined:
            if compilebench_oracle_fail:
                return {"returncode": 1, "stdout": "arr-sum oracle FAIL mismatch", "stderr": "", "elapsed_ms": 140.0}
            return {
                "returncode": 0 if compilebench_ok else 1,
                "stdout": "arr-sum axon-native OK",
                "stderr": "",
                "elapsed_ms": 140.0,
            }
        if "--version" in joined:
            return {"returncode": 0, "stdout": "axon 0.5.0", "stderr": "", "elapsed_ms": 5.0}
        return {"returncode": 0, "stdout": "{}", "stderr": "", "elapsed_ms": 1.0}

    return _cmd, calls


def _mock_http_factory(
    *,
    brier_before: float = 0.35,
    brier_after: float = 0.21,
    ece_before: float = 0.30,
    ece_after: float = 0.08,
    adapter_sha: str = "a1b2c3d4e5f60718293a4b5c6d7e8f90a1b2c3d4e5f60718293a4b5c6d7e8f90",
    health_ok: bool = True,
    decide_ok: bool = True,
):
    calls: list[tuple[str, str, dict[str, Any] | None]] = []

    def _http(
        method: str,
        url: str,
        payload: dict[str, Any] | None = None,
        *,
        timeout_s: float = 180.0,
    ) -> tuple[int, dict[str, Any]]:
        calls.append((method, url, payload))
        if url.endswith("/healthz"):
            return (200, {"ok": health_ok, "device": "cuda:0"}) if health_ok else (503, {"ok": False})
        if url.endswith("/decide"):
            if not decide_ok:
                return 500, {"error": "decide_failed"}
            return 200, {"schema": "fusen.decision/1", "decision": True, "p_true": 0.91, "latency_ms": 18.2}
        if url.endswith("/calibrate_rlcd"):
            return 200, {
                "schema": "fusen.decision.rlcd/1",
                "calibrated": True,
                "samples": (payload or {}).get("max_samples", 64),
                "temperature": 4.2,
                "bias": 0.15,
                "brier_before": 0.41,
                "brier_after": 0.26,
                "ece_before": 0.38,
                "ece_after": 0.04,
            }
        if url.endswith("/train_rlcd_lora"):
            out_dir = Path((payload or {}).get("out_dir") or "/tmp/mock-lora")
            out_dir.mkdir(parents=True, exist_ok=True)
            (out_dir / "adapter_model.safetensors").write_bytes(b"mock-safetensors-bytes")
            (out_dir / "adapter_config.json").write_text('{"r": 4}\n', encoding="utf-8")
            return 200, {
                "schema": "fusen.decision.rlcd_lora/1",
                "status": "ok",
                "samples": (payload or {}).get("max_samples", 64),
                "rank": (payload or {}).get("rank", 4),
                "epoch_losses": [0.6812, 0.3941],
                "brier_before": brier_before,
                "brier_after": brier_after,
                "ece_before": ece_before,
                "ece_after": ece_after,
                "out_dir": str(out_dir),
                "adapter_sha256": adapter_sha,
                "unloaded": True,
                "train_ms": 1842.0,
            }
        return 404, {"error": "not found"}

    return _http, calls


class TestBlackoutWindowGuard(unittest.TestCase):
    def test_blackout_times_blocked_and_allowed(self) -> None:
        blocked = [
            _utc(2026, 12, 2, 7, 25),
            _utc(2026, 12, 2, 8, 30),
            _utc(2026, 12, 2, 9, 54),
        ]
        allowed = [
            _utc(2026, 12, 2, 6, 0),
            _utc(2026, 12, 2, 10, 5),
            _utc(2026, 12, 2, 18, 0),
        ]
        for ts in blocked:
            self.assertTrue(rsi.is_in_fast_gpu_blackout(ts), f"fast should block GPU at {ts}")
            self.assertTrue(rsi.is_in_nightly_blackout(ts), f"nightly should block at {ts}")
        for ts in allowed:
            self.assertFalse(rsi.is_in_fast_gpu_blackout(ts), f"fast should allow GPU at {ts}")
            self.assertFalse(rsi.is_in_nightly_blackout(ts), f"nightly should allow at {ts}")

        # Margin check: 07:05Z and 09:56Z are inside nightly [07:00, 10:00) but outside fast [07:25, 09:55)
        self.assertTrue(rsi.is_in_nightly_blackout(_utc(2026, 12, 2, 7, 5)))
        self.assertFalse(rsi.is_in_fast_gpu_blackout(_utc(2026, 12, 2, 7, 5)))
        self.assertTrue(rsi.is_in_nightly_blackout(_utc(2026, 12, 2, 9, 56)))
        self.assertFalse(rsi.is_in_fast_gpu_blackout(_utc(2026, 12, 2, 9, 56)))

    def test_nightly_refuses_in_blackout(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            cfg = _make_config(Path(td))
            cmd_fn, cmd_calls = _mock_cmd_factory()
            http_fn, http_calls = _mock_http_factory()
            runner = rsi.LoopgateRSIRunner(
                cfg,
                cmd_fn=cmd_fn,
                http_fn=http_fn,
                gpu_fn=lambda: {"power_w": 40.0, "gpu_mem_mb": 32000.0, "gpu_util_pct": 0.0},
                now_fn=lambda: _utc(2026, 12, 2, 8, 30),
            )
            res = runner.run(mode="nightly")
            self.assertEqual(res["status"], "skipped_blackout")
            self.assertTrue(res["skip_gpu"])
            self.assertEqual(cmd_calls, [])
            self.assertEqual(http_calls, [])
            ledger = rsi.load_ledger(cfg.ledger_path)
            self.assertEqual(len(ledger), 1)
            self.assertEqual(ledger[0]["status"], "skipped_blackout")
            self.assertTrue(cfg.report_path.is_file())

    def test_fast_skips_gpu_in_blackout_runs_cpu_only(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            cfg = _make_config(Path(td))
            cmd_fn, cmd_calls = _mock_cmd_factory(outcomes_loaded=200)
            http_fn, http_calls = _mock_http_factory()
            runner = rsi.LoopgateRSIRunner(
                cfg,
                cmd_fn=cmd_fn,
                http_fn=http_fn,
                gpu_fn=lambda: {"power_w": 38.0, "gpu_mem_mb": 32000.0, "gpu_util_pct": 5.0},
                now_fn=lambda: _utc(2026, 12, 2, 8, 30),
            )
            res = runner.run(mode="fast", force_lora=True)
            self.assertEqual(res["status"], "ok")
            self.assertTrue(res["skip_gpu"])
            self.assertFalse(res["lora_triggered"])
            self.assertEqual(len(cmd_calls), 4)  # auto-outcomes, curate, bridge, wave5-data-ops mine
            self.assertEqual(http_calls, [])  # zero GPU calls during blackout!


class TestWatermarkAndPromotionGate(unittest.TestCase):
    def test_watermark_below_50_skips_lora_and_force_lora_overrides(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            cfg = _make_config(Path(td))
            # Seed state watermark at 100 outcomes; current outcomes_loaded = 130 => delta=30 (<50)
            st = rsi.default_state()
            st["last_lora_outcome_count"] = 100
            rsi.save_state(cfg.state_path, st)

            cmd_fn, _ = _mock_cmd_factory(outcomes_loaded=130)
            http_fn, http_calls = _mock_http_factory()
            runner = rsi.LoopgateRSIRunner(
                cfg,
                cmd_fn=cmd_fn,
                http_fn=http_fn,
                gpu_fn=lambda: {"power_w": 36.0, "gpu_mem_mb": 32000.0, "gpu_util_pct": 10.0},
                now_fn=lambda: _utc(2026, 12, 2, 18, 0),
            )
            res1 = runner.run(mode="fast")
            self.assertEqual(res1["status"], "ok")
            self.assertFalse(res1["lora_triggered"])
            self.assertEqual(res1["data_funnel"]["new_outcomes_since_last_lora"], 30)
            self.assertIn("watermark_below_threshold", res1["lora_skip_reason"])
            self.assertEqual([u for _, u, _ in http_calls], ["http://127.0.0.1:18495/calibrate_rlcd"])

            # Now with --force-lora: micro-LoRA runs & promotes!
            res2 = runner.run(mode="fast", force_lora=True)
            self.assertEqual(res2["status"], "ok")
            self.assertTrue(res2["lora_triggered"])
            self.assertTrue(res2["learning"]["promoted"])
            self.assertTrue((cfg.adapters_dir / "rlcd-lora-active").is_symlink())
            self.assertTrue((cfg.adapters_dir / "active_manifest.json").is_file())
            updated = rsi.load_state(cfg.state_path)
            self.assertEqual(updated["last_lora_outcome_count"], 130)
            self.assertEqual(updated["last_promoted_adapter_sha256"], res2["learning"]["adapter_sha256"])

    def test_watermark_at_or_above_50_triggers_lora(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            cfg = _make_config(Path(td))
            st = rsi.default_state()
            st["last_lora_outcome_count"] = 100
            rsi.save_state(cfg.state_path, st)

            cmd_fn, _ = _mock_cmd_factory(outcomes_loaded=150)  # delta = 50
            http_fn, _ = _mock_http_factory()
            runner = rsi.LoopgateRSIRunner(
                cfg,
                cmd_fn=cmd_fn,
                http_fn=http_fn,
                gpu_fn=lambda: {"power_w": 42.0, "gpu_mem_mb": 32500.0, "gpu_util_pct": 12.0},
                now_fn=lambda: _utc(2026, 12, 2, 18, 0),
            )
            res = runner.run(mode="fast")
            self.assertTrue(res["lora_triggered"])
            self.assertTrue(res["learning"]["promoted"])
            self.assertEqual(res["learning"]["canary_probes"], 200)
            self.assertEqual(res["learning"]["wrong_acc"], 0)

    def test_promotion_gate_rejects_brier_regression_and_wrong_acc(self) -> None:
        # Unit check on evaluate_promotion_gate directly
        ok, reasons = rsi.evaluate_promotion_gate(
            brier_before=0.25,
            brier_after=0.25,  # no improvement
            ece_before=0.10,
            ece_after=0.09,
            canary_passed=True,
            wrong_acc=0,
        )
        self.assertFalse(ok)
        self.assertTrue(any("brier_not_improved" in r for r in reasons))

        ok2, reasons2 = rsi.evaluate_promotion_gate(
            brier_before=0.35,
            brier_after=0.20,
            ece_before=0.20,
            ece_after=0.10,
            canary_passed=True,
            wrong_acc=1,  # wrong_acc > 0 MUST reject
        )
        self.assertFalse(ok2)
        self.assertTrue(any("wrong_acc_nonzero" in r for r in reasons2))

        # End-to-end fast cycle rejects candidate when brier regresses
        with tempfile.TemporaryDirectory() as td:
            cfg = _make_config(Path(td))
            cmd_fn, _ = _mock_cmd_factory(outcomes_loaded=80)
            http_fn, _ = _mock_http_factory(brier_before=0.22, brier_after=0.28, ece_before=0.10, ece_after=0.15)
            runner = rsi.LoopgateRSIRunner(
                cfg,
                cmd_fn=cmd_fn,
                http_fn=http_fn,
                gpu_fn=lambda: {"power_w": 40.0, "gpu_mem_mb": 32000.0, "gpu_util_pct": 5.0},
                now_fn=lambda: _utc(2026, 12, 2, 18, 0),
            )
            res = runner.run(mode="fast")
            self.assertTrue(res["lora_triggered"])
            self.assertFalse(res["learning"]["promoted"])
            self.assertFalse(res["learning"]["canary_passed"])
            self.assertFalse((cfg.adapters_dir / "rlcd-lora-active").exists())

        # End-to-end fast cycle rejects candidate when trajectories contain wrong_accepted=True
        with tempfile.TemporaryDirectory() as td:
            cfg = _make_config(Path(td))
            cfg.intake_dir.mkdir(parents=True, exist_ok=True)
            (cfg.intake_dir / "trainloop_verified_trajectories.jsonl").write_text(
                json.dumps({"task_id": "t1", "wrong_accepted": True}) + "\n",
                encoding="utf-8",
            )
            cmd_fn, _ = _mock_cmd_factory(outcomes_loaded=80)
            http_fn, _ = _mock_http_factory(brier_before=0.40, brier_after=0.15, ece_before=0.30, ece_after=0.05)
            runner = rsi.LoopgateRSIRunner(
                cfg,
                cmd_fn=cmd_fn,
                http_fn=http_fn,
                gpu_fn=lambda: {"power_w": 40.0, "gpu_mem_mb": 32000.0, "gpu_util_pct": 5.0},
                now_fn=lambda: _utc(2026, 12, 2, 18, 0),
            )
            res = runner.run(mode="fast")
            self.assertEqual(res["learning"]["wrong_acc"], 1)
            self.assertFalse(res["learning"]["promoted"])
            self.assertFalse((cfg.adapters_dir / "rlcd-lora-active").exists())


class TestFullMockedCyclesAndFlock(unittest.TestCase):
    def test_mocked_fast_and_nightly_cycles_emit_full_ledger_state_report(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            cfg = _make_config(tmp)
            # Create dummy compilebench harness so nightly regression gate runs it
            cb_run = cfg.compilebench_dir / "harness" / "run.py"
            cb_run.parent.mkdir(parents=True, exist_ok=True)
            cb_run.write_text("# stub\n", encoding="utf-8")

            cmd_fn, cmd_calls = _mock_cmd_factory(outcomes_loaded=90)
            http_fn, http_calls = _mock_http_factory()
            gpu_readings = iter(
                [
                    {"power_w": 36.0, "gpu_mem_mb": 32000.0, "gpu_util_pct": 5.0},
                    {"power_w": 110.0, "gpu_mem_mb": 33500.0, "gpu_util_pct": 45.0},
                    {"power_w": 40.0, "gpu_mem_mb": 32100.0, "gpu_util_pct": 2.0},
                    {"power_w": 140.0, "gpu_mem_mb": 34200.0, "gpu_util_pct": 60.0},
                ]
            )
            runner = rsi.LoopgateRSIRunner(
                cfg,
                cmd_fn=cmd_fn,
                http_fn=http_fn,
                gpu_fn=lambda: next(gpu_readings),
                now_fn=lambda: _utc(2026, 12, 2, 6, 0),
            )

            fast_rec = runner.run(mode="fast")
            self.assertEqual(fast_rec["schema"], "loopgate.rsi.cycle/1")
            self.assertEqual(fast_rec["status"], "ok")
            for k in (
                "auto_outcomes_ms",
                "curate_ms",
                "bridge_ms",
                "calibrate_rlcd_ms",
                "lora_train_ms",
                "canary_gate_ms",
                "bench_gate_ms",
                "total_ms",
            ):
                self.assertIn(k, fast_rec["stage_timings_ms"])
            for k in (
                "sessions_scanned",
                "outcomes_posted",
                "curated_examples",
                "outcome_backed_examples",
                "outcome_backed_pct",
                "positive_examples",
                "negative_examples",
                "recovery_chains",
                "resolved_pref_pairs",
                "trajectories_exported",
                "secrets_redacted",
                "new_outcomes_since_last_lora",
            ):
                self.assertIn(k, fast_rec["data_funnel"])
            for k in (
                "brier_before",
                "brier_after",
                "brier_delta",
                "ece_before",
                "ece_after",
                "ece_delta",
                "loss_before",
                "loss_after",
                "canary_passed",
                "canary_probes",
                "wrong_acc",
                "promoted",
                "adapter_sha256",
            ):
                self.assertIn(k, fast_rec["learning"])
            for k in (
                "power_w_before",
                "power_w_after",
                "gpu_mem_mb_before",
                "gpu_mem_mb_after",
                "gpu_util_pct_before",
                "gpu_util_pct_after",
                "est_gpu_joules",
                "intake_disk_bytes",
                "adapter_disk_bytes",
            ):
                self.assertIn(k, fast_rec["resources"])
            self.assertLess(fast_rec["learning"]["brier_delta"], 0.0)
            self.assertIsNotNone(fast_rec["resources"]["est_gpu_joules"])

            # Nightly cycle at 06:00Z (outside blackout)
            nightly_rec = runner.run(mode="nightly")
            self.assertEqual(nightly_rec["status"], "ok")
            self.assertEqual(nightly_rec["since"], "2026-12-01")
            self.assertTrue(nightly_rec["lora_triggered"])
            self.assertTrue(nightly_rec["learning"]["promoted"])
            self.assertTrue(nightly_rec["gates"]["bench"]["passed"])
            # Verify nightly called /healthz, /decide, and compilebench
            http_urls = [u for _, u, _ in http_calls]
            self.assertTrue(any(u.endswith("/healthz") for u in http_urls))
            self.assertTrue(any(u.endswith("/decide") for u in http_urls))
            self.assertTrue(any("compilebench" in " ".join(c) for c in cmd_calls))

            # Verify ledger, state, report
            ledger = rsi.load_ledger(cfg.ledger_path)
            self.assertEqual(len(ledger), 2)
            state = rsi.load_state(cfg.state_path)
            self.assertIsNotNone(state["last_fast_ts"])
            self.assertIsNotNone(state["last_nightly_ts"])
            self.assertEqual(state["consecutive_failures"], 0)
            self.assertEqual(state["total_promotions"], 2)

            report_text = cfg.report_path.read_text(encoding="utf-8")
            self.assertIn("# Loopgate Two-Speed RSI Scorecard", report_text)
            self.assertIn("## 24h & 7d Trends", report_text)
            self.assertIn("## Per-Stage Latencies (ms)", report_text)
            self.assertIn("## Data Yield & Quality Funnel", report_text)
            self.assertIn("## Learning & Calibration Curves", report_text)
            self.assertIn("## GPU 0 Resource & Energy Telemetry", report_text)
            self.assertIn("## Promotion History", report_text)

            # Test --mode report
            rep_res = runner.run(mode="report")
            self.assertEqual(rep_res["status"], "ok")
            self.assertEqual(rep_res["cycles_recorded"], 2)

    def test_flock_contention_protection(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            cfg = _make_config(Path(td))
            cfg.lock_path.parent.mkdir(parents=True, exist_ok=True)
            fd = os.open(str(cfg.lock_path), os.O_CREAT | os.O_RDWR, 0o644)
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                cmd_fn, cmd_calls = _mock_cmd_factory()
                http_fn, http_calls = _mock_http_factory()
                runner = rsi.LoopgateRSIRunner(cfg, cmd_fn=cmd_fn, http_fn=http_fn)
                res = runner.run(mode="fast")
                self.assertEqual(res["status"], "skipped_lock_held")
                self.assertEqual(cmd_calls, [])
                self.assertEqual(http_calls, [])
            finally:
                fcntl.flock(fd, fcntl.LOCK_UN)
                os.close(fd)


class TestTrainloopBridgeV4OutcomesAndWaitFilter(unittest.TestCase):
    def test_loopgate_v4_string_outcomes_and_recovery_propagation(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            cap = Path(td)
            outcomes_file = cap / "outcomes-2026-12-02.jsonl"
            rows = [
                # 1. Loopgate v4 harnessbench string outcome (score=1, wrong_acc=0) -> verified_pass=True
                {
                    "schema_version": "v4",
                    "session_id": "sess-hb-pass",
                    "outcome": "success",
                    "source": "harnessbench",
                    "metadata": {"task": "slugify", "score": 1, "wrong_acc": 0},
                },
                # 2. Loopgate v4 compilebench string outcome -> verified_pass=True
                {
                    "schema_version": "v4",
                    "session_id": "sess-cb-pass",
                    "outcome": "success",
                    "source": "compilebench",
                    "metadata": {"task": "arr-sum", "wrong_acc": 0},
                },
                # 3. Loopgate v4 auto_inferred test_passed=2 -> verified_pass=True
                {
                    "schema_version": "v4",
                    "session_id": "sess-auto-pass",
                    "outcome": "success",
                    "source": "auto_inferred",
                    "metadata": {"inferred_from": "tests_passed", "test_passed": 2, "test_failed": 0, "commit_count": 0},
                },
                # 4. Loopgate v4 auto_inferred commit_count=1 -> verified_pass=True
                {
                    "schema_version": "v4",
                    "session_id": "sess-commit-pass",
                    "outcome": "success",
                    "source": "auto_inferred",
                    "metadata": {"inferred_from": "git_log", "commit_count": 1},
                },
                # 5. Loopgate v4 failure string outcome -> verified_pass=False
                {
                    "schema_version": "v4",
                    "session_id": "sess-fail",
                    "outcome": "failure",
                    "source": "auto_inferred",
                    "metadata": {"test_passed": 0, "test_failed": 3},
                },
                # 6. Loopgate v4 wrong_acc > 0 -> verified_pass=False
                {
                    "schema_version": "v4",
                    "session_id": "sess-wrong-acc",
                    "outcome": "success",
                    "source": "harnessbench",
                    "metadata": {"score": 1, "wrong_acc": 1},
                },
                # 7. Legacy dict outcome -> still supported!
                {
                    "session_id": "sess-legacy-dict",
                    "outcome": {"compiled": True, "tests_passed": 4, "tests_failed": 0},
                    "outcome_source": "legacy_runner",
                },
            ]
            outcomes_file.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

            indexed = tlb.collect_hard_outcomes(cap)
            self.assertEqual(len(indexed), 7)
            verified_passes = sum(1 for v in indexed.values() if v["verified_pass"])
            self.assertEqual(verified_passes, 5)
            self.assertTrue(indexed["sess-hb-pass"]["verified_pass"])
            self.assertTrue(indexed["sess-cb-pass"]["verified_pass"])
            self.assertTrue(indexed["sess-auto-pass"]["verified_pass"])
            self.assertTrue(indexed["sess-commit-pass"]["verified_pass"])
            self.assertTrue(indexed["sess-legacy-dict"]["verified_pass"])
            self.assertFalse(indexed["sess-fail"]["verified_pass"])
            self.assertFalse(indexed["sess-wrong-acc"]["verified_pass"])

            # Tool joins with both real `_bash` recovery and noisy `_wait` / `wait` polling chains
            joins_file = cap / "tool-joins-2026-12-02.jsonl"
            joins = [
                # Real `_bash` error -> recovery in verified session `sess-auto-pass`
                {
                    "session_id": "sess-auto-pass",
                    "tool_name": "_bash",
                    "ts": "2026-12-02T23:10:01Z",
                    "tool_input": {"cmd": "pytest bad_test.py"},
                    "tool_result": {"is_error": True, "content": "AssertionError"},
                },
                {
                    "session_id": "sess-auto-pass",
                    "tool_name": "_bash",
                    "ts": "2026-12-02T23:10:05Z",
                    "tool_input": {"cmd": "pytest fixed_test.py"},
                    "tool_result": {"is_error": False, "content": "2 passed"},
                },
                # Real `edit` error -> recovery in failing session `sess-fail` -> hard_outcome_verified=False
                {
                    "session_id": "sess-fail",
                    "tool_name": "edit",
                    "ts": "2026-12-02T23:11:01Z",
                    "tool_input": {"path": "a.py", "old": "foo", "new": "bar"},
                    "tool_result": {"is_error": True, "content": "target not found"},
                },
                {
                    "session_id": "sess-fail",
                    "tool_name": "edit",
                    "ts": "2026-12-02T23:11:05Z",
                    "tool_input": {"path": "a.py", "old": "foo()", "new": "bar()"},
                    "tool_result": {"is_error": False, "content": "ok"},
                },
                # Low-signal `_wait` polling error -> success MUST be filtered out!
                {
                    "session_id": "sess-auto-pass",
                    "tool_name": "_wait",
                    "ts": "2026-12-02T23:12:01Z",
                    "tool_input": {"ms": 1000},
                    "tool_result": {"is_error": True, "content": "still running"},
                },
                {
                    "session_id": "sess-auto-pass",
                    "tool_name": "_wait",
                    "ts": "2026-12-02T23:12:02Z",
                    "tool_input": {"ms": 2000},
                    "tool_result": {"is_error": False, "content": "done"},
                },
                # Low-signal `wait` polling error -> success MUST be filtered out!
                {
                    "session_id": "sess-hb-pass",
                    "tool_name": "wait",
                    "ts": "2026-12-02T23:13:01Z",
                    "tool_input": {"seconds": 1},
                    "tool_result": {"is_error": True, "content": "timeout"},
                },
                {
                    "session_id": "sess-hb-pass",
                    "tool_name": "wait",
                    "ts": "2026-12-02T23:13:02Z",
                    "tool_input": {"seconds": 2},
                    "tool_result": {"is_error": False, "content": "ok"},
                },
            ]
            joins_file.write_text("\n".join(json.dumps(r) for r in joins) + "\n", encoding="utf-8")

            recs, _ = tlb.extract_tool_recovery_chains(cap, outcomes_by_session=indexed)
            self.assertEqual(len(recs), 2)
            buckets = {r["bucket"] for r in recs}
            self.assertEqual(buckets, {"tool_recovery:_bash", "tool_recovery:edit"})
            by_sess = {r["source_session_id"]: r for r in recs}
            self.assertTrue(by_sess["sess-auto-pass"]["hard_outcome_verified"])
            self.assertFalse(by_sess["sess-fail"]["hard_outcome_verified"])

            # Gap #3: verify failure_recovery_dpo.jsonl export from harvested recovery chains
            out_fr = Path(td) / "failure_recovery_dpo.jsonl"
            exported = tlb.export_failure_recovery_dpo_pairs(recs, out_fr)
            self.assertEqual(exported, 2)
            self.assertTrue(out_fr.is_file() and out_fr.stat().st_size > 0)
            # Re-exporting is idempotent (deduplicated)
            self.assertEqual(tlb.export_failure_recovery_dpo_pairs(recs, out_fr), 2)

    def test_gap1_gpu_queue_preempt_and_non_clobber_dpo(self) -> None:
        # 1. GPU1 lock must always be rejected
        with self.assertRaises(ValueError):
            rsi.validate_gpu0_queue_lock("/home/cklaus/projects/aicoding/cere/wt/gpu1-dev.lock")

        # 2. check_gpu0_busy allows idle cere-inkling-dev when allow_preempt_inkling_dev=True
        def fake_cmd(cmd: list[str], **_: Any) -> dict[str, Any]:
            if "cere-nightly-gpu.service" in cmd:
                return {"returncode": 3, "stdout": "inactive\n", "stderr": ""}
            if "cere-inkling-dev.service" in cmd:
                return {"returncode": 0, "stdout": "active\n", "stderr": ""}
            if "nvidia-smi" in cmd:
                return {"returncode": 0, "stdout": "258433, /opt/cere/bin/cered, 84552\n", "stderr": ""}
            return {"returncode": 0, "stdout": "", "stderr": ""}

        missing = Path("/nonexistent/cere-inkling-dev/status.json")
        busy, reason = rsi.check_gpu0_busy(
            fake_cmd, {"gpu_mem_mb": 85417.0, "gpu_util_pct": 1.0},
            allow_preempt_inkling_dev=True, inkling_status_path=missing,
        )
        self.assertFalse(busy)
        self.assertEqual(reason, "preemptible_cere_inkling_dev")

        # 3. Nightly consolidation with --gpu-queue-preempt invokes gpu_queue.py on GPU 0 lock
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            cfg = rsi.RunnerConfig(
                telemetry_dir=root / "tele",
                intake_dir=root / "intake",
                adapters_dir=root / "adapters",
                capture_dir=root / "cap",
                dynamic_gpu0_guard=True,
                gpu_queue_preempt=True,
                gpu_queue_short_bound_s=600,
                consolidation_watermark=25,
                inkling_status_path=missing,
                council_dir=root / "council",
            )
            cfg.intake_dir.mkdir(parents=True)
            cfg.capture_dir.mkdir(parents=True)
            (cfg.intake_dir / "trainloop_verified_trajectories.jsonl").write_text(
                json.dumps({
                    "task_id": "tl-tool-1",
                    "prompt": "fix",
                    "chosen": "ok",
                    "rejected": "err",
                    "outcome_kind": "tool_error_to_success",
                    "verified": True,
                }) + "\n",
                encoding="utf-8",
            )
            seen_cmds: list[list[str]] = []

            def runner_cmd(cmd: list[str], **kw: Any) -> dict[str, Any]:
                seen_cmds.append(cmd)
                joined = " ".join(cmd)
                if "cere-nightly-gpu.service" in joined:
                    return {"returncode": 3, "stdout": "inactive\n", "stderr": ""}
                if "cere-inkling-dev.service" in joined:
                    return {"returncode": 0, "stdout": "active\n", "stderr": ""}
                if "nvidia-smi" in joined:
                    return {"returncode": 0, "stdout": "258433, /opt/cere/bin/cered, 84552\n", "stderr": ""}
                if "auto-outcomes.js" in joined:
                    return {"returncode": 0, "stdout": json.dumps({"sessions_scanned": 5, "posted_success": 3, "posted_failure": 1, "posted_abandoned": 0}), "stderr": ""}
                if "curate.js" in joined:
                    return {"returncode": 0, "stdout": json.dumps({"curated_examples": 40, "outcome_backed_examples": 40, "outcome_backed_pct": 100.0, "positive_examples": 30, "negative_examples": 10, "outcomes_loaded": 40}), "stderr": ""}
                if "trainloop_bridge.py" in joined:
                    return {"returncode": 0, "stdout": json.dumps({"tool_recovery_chains_harvested": 1, "resolved_preference_pairs_harvested": 0, "exported_trajectories_count": 1}), "stderr": ""}
                if "gpu_queue.py" in joined:
                    return {"returncode": 0, "stdout": json.dumps({
                        "status_code": 200,
                        "body": {"status": "ok", "brier_before": 0.20, "brier_after": 0.14, "ece_before": 0.10, "ece_after": 0.06, "adapter_sha256": "a" * 64, "samples": 40},
                    }), "stderr": ""}
                if "wave5-data-ops.js" in joined:
                    # Simulate UTC rollover: wave5-data-ops writes 0 bytes!
                    out_f = Path(cmd[cmd.index("--out") + 1])
                    out_f.write_text("", encoding="utf-8")
                    return {"returncode": 0, "stdout": '[mine] {"pairs": 0}', "stderr": ""}
                return {"returncode": 0, "stdout": "{}", "stderr": ""}

            def fake_http(method: str, url: str, payload: Any = None, **kw: Any):
                if "calibrate_rlcd" in url:
                    return 200, {"brier_before": 0.21, "brier_after": 0.18, "ece_before": 0.11, "ece_after": 0.09}
                return 200, {"status": "ok"}

            runner = rsi.LoopgateRSIRunner(
                cfg,
                cmd_fn=runner_cmd,
                http_fn=fake_http,
                gpu_fn=lambda: {"power_w": 90.0, "gpu_mem_mb": 85417.0, "gpu_util_pct": 1.0},
                now_fn=lambda: dt.datetime(2026, 12, 5, 1, 0, tzinfo=dt.timezone.utc),
            )
            res = runner.run(mode="nightly")
            self.assertNotEqual(res["status"], "deferred_gpu0_busy")
            self.assertTrue(res["lora_triggered"])
            self.assertTrue(res["gpu_queue_preempt"]["used"])
            q_cmds = [c for c in seen_cmds if any("gpu_queue.py" in w for w in c)]
            self.assertEqual(len(q_cmds), 1)
            self.assertIn(str(rsi.DEFAULT_GPU0_DEV_LOCK), q_cmds[0])
            self.assertIn("--class", q_cmds[0])
            # Gap #3: failure_recovery_dpo.jsonl must NOT be 0 bytes after wave5-data-ops wrote 0 pairs!
            fr_path = cfg.intake_dir / "failure_recovery_dpo.jsonl"
            self.assertTrue(fr_path.is_file() and fr_path.stat().st_size > 0)

    def test_pillar2_editswap_gate_promotes_and_blocks_preserving_previous_adapter(self) -> None:
        if not rsi.DEFAULT_CERE_MATH_BIN.is_file():
            self.skipTest("live cere-math binary not present")

        # 1. CLI flag --skip-editswap-gate parsing
        ap = rsi.build_arg_parser()
        ns_default = ap.parse_args(["--mode", "fast"])
        self.assertFalse(ns_default.skip_editswap_gate)
        ns_skip = ap.parse_args(["--mode", "fast", "--skip-editswap-gate"])
        self.assertTrue(ns_skip.skip_editswap_gate)

        # 2. Fail-soft when binary missing
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            man = rsi.build_editswap_promotion_manifest(
                adapter_name="test_missing_bin",
                adapter_sha256="1" * 64,
                refusal_safety_gate_passed=True,
            )
            soft = rsi.run_cere_math_editswap_gate(
                man,
                cere_math_bin=root / "nonexistent-cere-math",
                ledger_path=root / "es.jsonl",
                hwm_file_path=root / "es.hwm",
                telemetry_out_path=root / "tele.jsonl",
            )
            self.assertTrue(soft["ok"])
            self.assertTrue(soft["editswap_gate_ok"])
            self.assertEqual(soft["status"], "skipped_binary_missing")

            # 3. Full end-to-end promotion through LoopgateRSIRunner with live cere-math binary
            cfg = rsi.RunnerConfig(
                telemetry_dir=root / "tele",
                intake_dir=root / "intake",
                adapters_dir=root / "adapters",
                capture_dir=root / "cap",
                council_dir=root / "council",
                lora_outcome_watermark=5,
            )
            cfg.intake_dir.mkdir(parents=True)
            cfg.capture_dir.mkdir(parents=True)
            (cfg.intake_dir / "trainloop_verified_trajectories.jsonl").write_text(
                json.dumps({"task_id": "t1", "prompt": "p", "chosen": "c", "rejected": "r", "verified": True}) + "\n",
                encoding="utf-8",
            )
            # Pre-seed candidate adapter dir so resident_bytes > 0
            cand_dir = cfg.adapters_dir / "rlcd-lora-candidate"
            cand_dir.mkdir(parents=True)
            (cand_dir / "adapter.bin").write_bytes(b"v1-weights" * 512)

            sha_box = {"sha": "a" * 64}

            def mock_cmd(cmd: list[str], **_: Any) -> dict[str, Any]:
                joined = " ".join(cmd)
                if "auto-outcomes.js" in joined:
                    return {"returncode": 0, "stdout": json.dumps({"sessions_scanned": 2, "posted_success": 2, "posted_failure": 0, "posted_abandoned": 0}), "stderr": ""}
                if "curate.js" in joined:
                    return {"returncode": 0, "stdout": json.dumps({"curated_examples": 20, "outcome_backed_examples": 20, "outcome_backed_pct": 100.0, "positive_examples": 15, "negative_examples": 5, "outcomes_loaded": 20}), "stderr": ""}
                if "trainloop_bridge.py" in joined:
                    return {"returncode": 0, "stdout": json.dumps({"tool_recovery_chains_harvested": 1, "resolved_preference_pairs_harvested": 1, "exported_trajectories_count": 2}), "stderr": ""}
                return {"returncode": 0, "stdout": "{}", "stderr": ""}

            def mock_http(method: str, url: str, payload: Any = None, **_: Any):
                if "calibrate_rlcd" in url:
                    return 200, {"brier_before": 0.24, "brier_after": 0.20, "ece_before": 0.12, "ece_after": 0.09}
                if "train_rlcd_lora" in url:
                    return 200, {
                        "status": "ok",
                        "brier_before": 0.22,
                        "brier_after": 0.15,
                        "ece_before": 0.10,
                        "ece_after": 0.06,
                        "adapter_sha256": sha_box["sha"],
                        "samples": 20,
                    }
                return 200, {"status": "ok"}

            # Cycle 1: valid manifest -> promoted, active_manifest updated, HWM written
            runner_ok = rsi.LoopgateRSIRunner(
                cfg,
                cmd_fn=mock_cmd,
                http_fn=mock_http,
                gpu_fn=lambda: {"power_w": 80.0, "gpu_mem_mb": 4000.0, "gpu_util_pct": 5.0},
                now_fn=lambda: dt.datetime(2026, 12, 5, 14, 0, tzinfo=dt.timezone.utc),
            )
            res1 = runner_ok.run(mode="fast", force_lora=True)
            self.assertTrue(res1["learning"]["promoted"])
            self.assertTrue(res1["editswap_gate_ok"])
            self.assertIsInstance(res1["editswap_gate_ms"], float)
            self.assertTrue(str(res1["effective_model_signature"]).startswith("sha256:"))
            self.assertGreaterEqual(int(res1["hwm_epoch"]), 2)
            self.assertTrue(cfg.editswap_ledger_path.is_file())
            self.assertTrue(cfg.editswap_hwm_path.is_file())
            self.assertTrue(cfg.cere_math_telemetry_path.is_file())
            active_manifest_path = cfg.adapters_dir / "active_manifest.json"
            prev_active = json.loads(active_manifest_path.read_text(encoding="utf-8"))
            self.assertEqual(prev_active["adapter_sha256"], "a" * 64)
            prev_hwm = int(res1["hwm_epoch"])

            # Cycle 2: refusal_safety_gate_passed=False -> fail-closed! Blocks promotion & preserves previous active adapter!
            sha_box["sha"] = "b" * 64
            runner_bad_safety = rsi.LoopgateRSIRunner(
                cfg,
                cmd_fn=mock_cmd,
                http_fn=mock_http,
                gpu_fn=lambda: {"power_w": 80.0, "gpu_mem_mb": 4000.0, "gpu_util_pct": 5.0},
                now_fn=lambda: dt.datetime(2026, 12, 5, 15, 0, tzinfo=dt.timezone.utc),
                editswap_manifest_overrides={"refusal_safety_gate_passed": False},
            )
            res2 = runner_bad_safety.run(mode="fast", force_lora=True)
            self.assertFalse(res2["learning"]["promoted"])
            self.assertFalse(res2["editswap_gate_ok"])
            self.assertFalse(res2["gates"]["editswap"]["promoted"])
            self.assertEqual(int(res2["hwm_epoch"]), prev_hwm)
            # Active adapter MUST remain v1 ("a" * 64)!
            still_active = json.loads(active_manifest_path.read_text(encoding="utf-8"))
            self.assertEqual(still_active["adapter_sha256"], "a" * 64)

            # Cycle 3: custody violation (reviewer_key_id == agent_key_id) -> fail-closed!
            sha_box["sha"] = "c" * 64
            runner_bad_custody = rsi.LoopgateRSIRunner(
                cfg,
                cmd_fn=mock_cmd,
                http_fn=mock_http,
                gpu_fn=lambda: {"power_w": 80.0, "gpu_mem_mb": 4000.0, "gpu_util_pct": 5.0},
                now_fn=lambda: dt.datetime(2026, 12, 5, 16, 0, tzinfo=dt.timezone.utc),
                editswap_manifest_overrides={
                    "reviewer_key_id": "loopgate-rsi-runner",
                    "agent_key_id": "loopgate-rsi-runner",
                },
            )
            res3 = runner_bad_custody.run(mode="fast", force_lora=True)
            self.assertFalse(res3["learning"]["promoted"])
            self.assertFalse(res3["editswap_gate_ok"])
            still_active_2 = json.loads(active_manifest_path.read_text(encoding="utf-8"))
            self.assertEqual(still_active_2["adapter_sha256"], "a" * 64)

            # Cycle 4: valid v2 adapter -> promoted & HWM advances strictly > prev_hwm!
            sha_box["sha"] = "d" * 64
            runner_ok2 = rsi.LoopgateRSIRunner(
                cfg,
                cmd_fn=mock_cmd,
                http_fn=mock_http,
                gpu_fn=lambda: {"power_w": 80.0, "gpu_mem_mb": 4000.0, "gpu_util_pct": 5.0},
                now_fn=lambda: dt.datetime(2026, 12, 5, 17, 0, tzinfo=dt.timezone.utc),
            )
            res4 = runner_ok2.run(mode="fast", force_lora=True)
            self.assertTrue(res4["learning"]["promoted"])
            self.assertTrue(res4["editswap_gate_ok"])
            self.assertGreater(int(res4["hwm_epoch"]), prev_hwm)
            new_active = json.loads(active_manifest_path.read_text(encoding="utf-8"))
            self.assertEqual(new_active["adapter_sha256"], "d" * 64)

            # Cycle 5: skip_editswap_gate=True bypasses gate cleanly
            cfg_skip = dataclasses.replace(cfg, skip_editswap_gate=True)
            sha_box["sha"] = "e" * 64
            runner_skip = rsi.LoopgateRSIRunner(
                cfg_skip,
                cmd_fn=mock_cmd,
                http_fn=mock_http,
                gpu_fn=lambda: {"power_w": 80.0, "gpu_mem_mb": 4000.0, "gpu_util_pct": 5.0},
                now_fn=lambda: dt.datetime(2026, 12, 5, 18, 0, tzinfo=dt.timezone.utc),
            )
            res5 = runner_skip.run(mode="fast", force_lora=True)
            self.assertTrue(res5["learning"]["promoted"])
            self.assertEqual(res5["gates"]["editswap"]["status"], "skipped_flag")


class TestCalibrateRlcdFastDeltaSkip(unittest.TestCase):
    """mode=fast skips /calibrate_rlcd when cached_cal exists and delta < 25 even on a new digest;
    mode=nightly still invokes it."""

    def test_fast_skips_calibrate_when_delta_below_threshold(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            cfg = _make_config(Path(td))
            cmd_fn, _ = _mock_cmd_factory(outcomes_loaded=110)
            http_fn, http_calls = _mock_http_factory()
            traj = cfg.intake_dir / "trainloop_verified_trajectories.jsonl"
            traj.parent.mkdir(parents=True, exist_ok=True)
            traj.write_text('{"id": 1}\n', encoding="utf-8")
            st = rsi.default_state()
            st["last_lora_outcome_count"] = 100
            # Deliberately DIFFERENT digest so skip MUST come from fast_delta_below_threshold!
            st["last_cal_traj_sha256"] = "0000_stale_digest"
            st["last_cal_metrics"] = {
                "cal_brier_before": 0.5,
                "cal_brier_after": 0.3,
                "cal_ece_before": 0.4,
                "cal_ece_after": 0.05,
                "cal_temperature": 4.2,
                "cal_bias": 0.1,
            }
            rsi.save_state(cfg.state_path, st)
            runner = rsi.LoopgateRSIRunner(
                cfg,
                cmd_fn=cmd_fn,
                http_fn=http_fn,
                gpu_fn=lambda: {"power_w": 36.0, "gpu_mem_mb": 32000.0, "gpu_util_pct": 10.0},
                now_fn=lambda: dt.datetime(2026, 12, 2, 18, 0, tzinfo=dt.timezone.utc),
            )
            res = runner.run(mode="fast")
            self.assertEqual(res["status"], "ok")
            self.assertIn("fast_delta_below_threshold", res.get("calibrate_rlcd_skipped", ""))
            self.assertEqual(res["learning"]["brier_after"], 0.3)
            cal_urls = [u for _, u, _ in http_calls if "/calibrate_rlcd" in u]
            self.assertEqual(len(cal_urls), 0, "fast mode must NOT call /calibrate_rlcd")

    def test_nightly_always_calls_calibrate(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            cfg = _make_config(Path(td))
            st = rsi.default_state()
            st["last_lora_outcome_count"] = 100
            st["last_cal_traj_sha256"] = "0000_stale_digest"
            st["last_cal_metrics"] = {"cal_brier_before": 0.5, "cal_brier_after": 0.3}
            rsi.save_state(cfg.state_path, st)
            cmd_fn, _ = _mock_cmd_factory(outcomes_loaded=105)
            http_fn, http_calls = _mock_http_factory()
            runner = rsi.LoopgateRSIRunner(
                cfg,
                cmd_fn=cmd_fn,
                http_fn=http_fn,
                gpu_fn=lambda: {"power_w": 36.0, "gpu_mem_mb": 32000.0, "gpu_util_pct": 10.0},
                now_fn=lambda: dt.datetime(2026, 12, 2, 18, 0, tzinfo=dt.timezone.utc),
            )
            res = runner.run(mode="nightly")
            self.assertEqual(res["status"], "ok")
            cal_urls = [u for _, u, _ in http_calls if "/calibrate_rlcd" in u]
            self.assertTrue(len(cal_urls) >= 1, "nightly mode MUST call /calibrate_rlcd")

    def test_check_gpu0_busy_allows_preemptible_cered_and_sidecars_with_vram_headroom(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            status_path = Path(td) / "inkling.json"
            status_path.write_text(json.dumps({"state": "serving", "backend_pid": 3282198}), encoding="utf-8")

            def _cmd_sidecars_only(cmd, timeout_s=5.0):
                if cmd[:2] == ["systemctl", "is-active"]:
                    return {"returncode": 3, "stdout": "inactive\n", "stderr": ""}
                return {
                    "returncode": 0,
                    "stdout": (
                        "3282198, /opt/cere/bin/cered, 42792\n"
                        "162370, /opt/cere-layerb-venv/bin/python, 9654\n"
                        "2583539, /home/cklaus/projects/aicoding/cere/wt/tmp/agent-lora/venv/bin/python, 8908\n"
                    ),
                    "stderr": "",
                }

            busy, reason = rsi.check_gpu0_busy(
                _cmd_sidecars_only,
                {"gpu_util_pct": 99.0, "gpu_mem_mb": 64519.0, "gpu_mem_free_mb": 32728.0},
                allow_preempt_inkling_dev=True,
                inkling_status_path=status_path,
            )
            self.assertFalse(busy, reason)
            self.assertIn("preemptible_vram_headroom", reason)

            def _cmd_with_trainer(cmd, timeout_s=5.0):
                if cmd[:2] == ["systemctl", "is-active"]:
                    return {"returncode": 3, "stdout": "inactive\n", "stderr": ""}
                return {
                    "returncode": 0,
                    "stdout": (
                        "3282198, /opt/cere/bin/cered, 42792\n"
                        "1300938, python3, 26156\n"
                    ),
                    "stderr": "",
                }

            busy_t, reason_t = rsi.check_gpu0_busy(
                _cmd_with_trainer,
                {"gpu_util_pct": 99.0, "gpu_mem_mb": 70000.0, "gpu_mem_free_mb": 27000.0},
                allow_preempt_inkling_dev=True,
                inkling_status_path=status_path,
            )
            self.assertTrue(busy_t)
            self.assertIn("gpu0_util_busy", reason_t)


class TestGpu0InklingDevPreemption(unittest.TestCase):
    def test_cered_alone_on_gpu0_is_preemptible_when_service_inactive(self) -> None:
        """GPU 0 running Docker cered + resident sidecars with >=24 GiB free is preemptible even when cere-inkling-dev.service is inactive."""
        def fake_cmd(cmd: list[str], **_kw: Any) -> dict[str, Any]:
            joined = " ".join(cmd)
            if "cere-nightly-gpu.service" in joined or "cere-inkling-dev.service" in joined:
                return {"returncode": 3, "stdout": "inactive\n", "stderr": ""}
            if "--query-compute-apps=" in joined:
                return {
                    "returncode": 0,
                    "stdout": (
                        "1604729, /opt/cere/bin/cered, 42792\n"
                        "162370, /opt/cere-layerb-venv/bin/python, 9654\n"
                        "2583539, /home/cklaus/agent-lora/venv/bin/python, 8908\n"
                    ),
                    "stderr": "",
                }
            return {"returncode": 0, "stdout": "", "stderr": ""}

        busy, reason = rsi.check_gpu0_busy(
            fake_cmd,
            {"gpu_util_pct": 85.0, "gpu_mem_mb": 64500.0, "gpu_mem_free_mb": 32700.0},
            allow_preempt_inkling_dev=True,
            inkling_status_path=Path("/tmp/nonexistent_inkling_status.json"),
        )
        self.assertFalse(busy, reason)
        self.assertIn("preemptible_vram_headroom", reason)

    def test_unknown_heavy_job_blocks_preemption(self) -> None:
        """Unknown 26000 MiB training python job on GPU 0 blocks preemption."""
        def fake_cmd(cmd: list[str], **_kw: Any) -> dict[str, Any]:
            joined = " ".join(cmd)
            if "cere-nightly-gpu.service" in joined or "cere-inkling-dev.service" in joined:
                return {"returncode": 3, "stdout": "inactive\n", "stderr": ""}
            if "--query-compute-apps=" in joined:
                return {
                    "returncode": 0,
                    "stdout": (
                        "1604729, /opt/cere/bin/cered, 42792\n"
                        "1606449, /usr/bin/python3, 26456\n"
                    ),
                    "stderr": "",
                }
            return {"returncode": 0, "stdout": "", "stderr": ""}

        busy, reason = rsi.check_gpu0_busy(
            fake_cmd,
            {"gpu_util_pct": 100.0, "gpu_mem_mb": 91000.0, "gpu_mem_free_mb": 6200.0},
            allow_preempt_inkling_dev=True,
            inkling_status_path=Path("/tmp/nonexistent_inkling_status.json"),
        )
        self.assertTrue(busy)
        self.assertIn("gpu0_util_busy", reason)


if __name__ == "__main__":
    unittest.main()
