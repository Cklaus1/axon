#!/usr/bin/env python3
"""Tests for the closed-loop RSI gaps: Fusen outcome feedback push, verified arm
outcome collection, failure-recovery DPO mining, KL-anchored conciseness training
wiring, and the fleet ledger `--since` window + active-cloud cost split.

Run: python3 -m unittest -v tools/forge_inkling_eval/tests_rsi_thompson_dpo_wire.py
"""

from __future__ import annotations

import datetime as dt
import json
import sys
import tempfile
import time
import unittest
from pathlib import Path

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

import loopgate_rsi_runner as lrr  # noqa: E402
import unified_fleet_rsi_ledger as ufl  # noqa: E402


def turnref(turn_id, model, *, success=True, verified=True, ts=None, **extra):
    rec = {
        "turn_id": turn_id, "session_id": extra.pop("session_id", f"s-{turn_id}"),
        "route": extra.pop("route", "model-substitute"), "target": "local",
        "upstream_model": model, "latency_ms": 100.0,
    }
    if ts is not None:
        rec["ts"] = ts
    if success is not None:
        rec["success"] = success
    if verified is not None:
        rec["verified"] = verified
    rec.update(extra)
    return rec


def write_turnrefs(dirpath: Path, rows, name="turnrefs-2026-12-02.jsonl"):
    dirpath.mkdir(parents=True, exist_ok=True)
    (dirpath / name).write_text(
        "\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")


# ── 1. push_fusen_outcome_feedback ──────────────────────────────────────────
class PushFusenOutcomeFeedbackTests(unittest.TestCase):
    def test_default_url_is_fusen_outcome_endpoint(self) -> None:
        self.assertEqual(lrr.DEFAULT_FUSEN_OUTCOME_URL,
                         "http://127.0.0.1:18496/v1/fusen/outcome")

    def test_posts_verified_arm_outcomes(self) -> None:
        calls = []

        def http_post(method, url, payload, **kw):
            calls.append((method, url, payload))
            return 200, {"ok": True}

        res = lrr.push_fusen_outcome_feedback(
            [{"arm": "gpu0_inkling", "success": True, "verified": True},
             {"arm": "gpu1_qwen", "success": False, "verified": True}],
            fusen_url="http://127.0.0.1:18496/v1/fusen/outcome",
            http_post=http_post,
        )
        self.assertEqual(res["pushed"], 2)
        self.assertFalse(res["shadow_pushed"])
        self.assertEqual(res["errors"], [])
        self.assertEqual([c[0] for c in calls], ["POST", "POST"])
        self.assertEqual(calls[0][1], "http://127.0.0.1:18496/v1/fusen/outcome")
        self.assertEqual(calls[0][2], {"arm": "gpu0_inkling", "success": True, "verified": True})
        self.assertEqual(calls[1][2]["arm"], "gpu1_qwen")

    def test_shadow_payload_posted_when_samples_positive(self) -> None:
        calls = []

        def http_post(method, url, payload, **kw):
            calls.append(payload)
            return 200, {"ok": True}

        res = lrr.push_fusen_outcome_feedback(
            [{"arm": "gpu0_inkling", "success": True, "verified": True}],
            shadow_agreement=0.87, shadow_samples=12, http_post=http_post)
        self.assertEqual(res["pushed"], 1)
        self.assertTrue(res["shadow_pushed"])
        self.assertEqual(calls[-1], {"shadow_agreement": 0.87, "samples": 12})

    def test_shadow_not_posted_when_zero_samples(self) -> None:
        calls = []
        res = lrr.push_fusen_outcome_feedback(
            [], shadow_agreement=0.5, shadow_samples=0,
            http_post=lambda m, u, p, **kw: (calls.append(p) or (200, {})))
        self.assertEqual(calls, [])
        self.assertEqual(res["pushed"], 0)
        self.assertFalse(res["shadow_pushed"])

    def test_fail_soft_never_raises_and_records_errors(self) -> None:
        def boom(method, url, payload, **kw):
            raise OSError("fusen restarting")

        res = lrr.push_fusen_outcome_feedback(
            [{"arm": "gpu0_inkling", "success": True, "verified": True},
             {"arm": "gpu1_qwen", "success": True, "verified": True}],
            shadow_agreement=0.4, shadow_samples=3, http_post=boom)
        self.assertEqual(res["pushed"], 0)
        self.assertFalse(res["shadow_pushed"])
        self.assertEqual(len(res["errors"]), 3)
        self.assertIn("fusen restarting", res["errors"][0])

    def test_non_2xx_counts_as_error(self) -> None:
        res = lrr.push_fusen_outcome_feedback(
            [{"arm": "gpu0_inkling", "success": True, "verified": True}],
            http_post=lambda m, u, p, **kw: (503, {"error": "unavailable"}))
        self.assertEqual(res["pushed"], 0)
        self.assertEqual(len(res["errors"]), 1)
        self.assertIn("503", res["errors"][0])

    def test_unverified_and_unknown_arm_entries_are_skipped(self) -> None:
        calls = []
        res = lrr.push_fusen_outcome_feedback(
            [{"arm": "gpu0_inkling", "success": True, "verified": False},
             {"arm": "gpu9_other", "success": True, "verified": True},
             {"arm": "gpu1_qwen", "success": True, "verified": True}],
            http_post=lambda m, u, p, **kw: (calls.append(p) or (200, {})))
        self.assertEqual(res["pushed"], 1)
        self.assertEqual(calls, [{"arm": "gpu1_qwen", "success": True, "verified": True}])


# ── 2. collect_arm_outcomes_from_window ─────────────────────────────────────
class CollectArmOutcomesTests(unittest.TestCase):
    def test_maps_models_to_arms_and_counts_success(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            write_turnrefs(d, [
                turnref("t1", "Inkling-2-Mini", success=True),
                turnref("t2", "Inkling-2-Mini", success=False),
                turnref("t3", "Qwen3.8-Flash-Next", success=True),
                turnref("t4", "claude-qwen", success=True),
                turnref("t5", "claude-sonnet-4-5", success=True),
            ])
            res = lrr.collect_arm_outcomes_from_window(d, "2026-12-02")
            self.assertEqual(res["counts"]["gpu0_inkling"], {"total": 2, "success": 1})
            self.assertEqual(res["counts"]["gpu1_qwen"], {"total": 2, "success": 2})
            self.assertEqual(len(res["arm_outcomes"]), 4)
            self.assertTrue(all(o["verified"] is True for o in res["arm_outcomes"]))

    def test_skips_unverified_rows(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            write_turnrefs(d, [
                turnref("t1", "Inkling-2-Mini", success=True, verified=False),
                turnref("t2", "Inkling-2-Mini", success=True, verified=True),
            ])
            res = lrr.collect_arm_outcomes_from_window(d, "2026-12-02")
            self.assertEqual(res["counts"]["gpu0_inkling"], {"total": 1, "success": 1})

    def test_bounded_to_40_updates_per_cycle(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            write_turnrefs(d, [turnref(f"t{i}", "Inkling-2-Mini") for i in range(120)])
            res = lrr.collect_arm_outcomes_from_window(d, "2026-12-02")
            self.assertLessEqual(len(res["arm_outcomes"]), 40)
            self.assertEqual(len(res["arm_outcomes"]), 40)
            self.assertTrue(res.get("truncated"))

    def test_since_day_filters_files_and_stays_fast(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            old = [turnref(f"o{i}", "Inkling-2-Mini", ts="2020-01-01T00:00:00Z")
                   for i in range(2000)]
            write_turnrefs(d, old, name="turnrefs-2020-01-01.jsonl")
            write_turnrefs(d, [turnref("n1", "Inkling-2-Mini")],
                           name="turnrefs-2026-12-02.jsonl")
            t0 = time.perf_counter()
            res = lrr.collect_arm_outcomes_from_window(d, "2026-12-02")
            self.assertLess(time.perf_counter() - t0, 1.0)
            self.assertEqual(res["counts"]["gpu0_inkling"], {"total": 1, "success": 1})

    def test_missing_dir_is_fail_soft(self) -> None:
        res = lrr.collect_arm_outcomes_from_window(Path("/nonexistent/turnrefs"), "2026-12-02")
        self.assertEqual(res["arm_outcomes"], [])
        self.assertEqual(res["counts"], {"gpu0_inkling": {"total": 0, "success": 0},
                                         "gpu1_qwen": {"total": 0, "success": 0}})


# ── 3. mine_failure_recovery_dpo ────────────────────────────────────────────
class MineFailureRecoveryDpoTests(unittest.TestCase):
    def test_invokes_wave5_data_ops_mine(self) -> None:
        seen = {}

        def fake_cmd(cmd, *, timeout_s=300.0, cwd=None):
            seen["cmd"] = cmd
            return {"returncode": 0, "stdout": '{"mined": 7}', "stderr": ""}

        res = lrr.mine_failure_recovery_dpo(
            "/home/cklaus/projects/trainloop", "/var/lib/trainloop/data",
            "/tmp/failure_recovery_dpo.jsonl", "2026-12-02", limit=50, run_cmd_fn=fake_cmd)
        cmd = seen["cmd"]
        self.assertEqual(cmd[0], "node")
        self.assertEqual(cmd[1], "/home/cklaus/projects/trainloop/tools/wave5-data-ops.js")
        self.assertEqual(cmd[2], "mine")
        self.assertEqual(cmd[cmd.index("--in") + 1], "/var/lib/trainloop/data")
        self.assertEqual(cmd[cmd.index("--since") + 1], "2026-12-02")
        self.assertEqual(cmd[cmd.index("--out") + 1], "/tmp/failure_recovery_dpo.jsonl")
        self.assertEqual(cmd[cmd.index("--limit") + 1], "50")
        self.assertTrue(res["ok"])
        self.assertEqual(res["mined"], 7)

    def test_counts_output_lines_when_stdout_silent(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "failure_recovery_dpo.jsonl"
            out.write_text('{"chosen":"a"}\n{"chosen":"b"}\n', encoding="utf-8")

            def fake_cmd(cmd, *, timeout_s=300.0, cwd=None):
                return {"returncode": 0, "stdout": "", "stderr": ""}

            res = lrr.mine_failure_recovery_dpo("/root/trainloop", "/data", out, "2026-12-02",
                                                run_cmd_fn=fake_cmd)
            self.assertTrue(res["ok"])
            self.assertEqual(res["mined"], 2)

    def test_nonzero_exit_is_fail_soft(self) -> None:
        def fake_cmd(cmd, *, timeout_s=300.0, cwd=None):
            return {"returncode": 1, "stdout": "", "stderr": "node: missing script"}

        res = lrr.mine_failure_recovery_dpo("/root/trainloop", "/data", "/tmp/x.jsonl",
                                            "2026-12-02", run_cmd_fn=fake_cmd)
        self.assertFalse(res["ok"])
        self.assertEqual(res["mined"], 0)
        self.assertIn("node: missing script", res["error"])

    def test_raising_cmd_fn_is_fail_soft(self) -> None:
        def boom(cmd, *, timeout_s=300.0, cwd=None):
            raise OSError("node missing")

        res = lrr.mine_failure_recovery_dpo("/root/trainloop", "/data", "/tmp/x.jsonl",
                                            "2026-12-02", run_cmd_fn=boom)
        self.assertFalse(res["ok"])
        self.assertIn("node missing", res["error"])


# ── 4. build_kl_woud_train_cmd / all 5 DPO sources ──────────────────────────
class BuildKlWoudTrainCmdTests(unittest.TestCase):
    def test_all_dpo_sources_defined(self) -> None:
        self.assertEqual(lrr.ALL_DPO_SOURCES, (
            lrr.VERIFIER_SUPER_TEACHER_DPO,
            lrr.MICODE_CODING_DPO,
            "harvested_dpo_pairs.jsonl",
            "shadow_dpo_pairs.jsonl",
            "local_distill_dpo.jsonl",
            "failure_recovery_dpo.jsonl",
            "trainloop_verified_trajectories.jsonl",
            "council_dpo_pairs.jsonl",
        ))

    def test_cmd_carries_all_sources_and_kl_flags(self) -> None:
        cmd = lrr.build_kl_woud_train_cmd(
            "/opt/inkling_woud_trainer.py", "/var/lib/axon-forge/trainloop-intake/x.jsonl",
            "/tmp/woud-out", list(lrr.ALL_DPO_SOURCES))
        merged = cmd[cmd.index("--merge-dpo-sources") + 1]
        self.assertEqual(merged.split(","), list(lrr.ALL_DPO_SOURCES))
        self.assertEqual(cmd[cmd.index("--kl-lambda") + 1], "0.05")
        self.assertEqual(cmd[cmd.index("--max-delta-norm") + 1], "0.04")
        self.assertEqual(cmd[cmd.index("--max-chosen-chars") + 1], "1800")
        self.assertEqual(cmd[cmd.index("--trajectories") + 1],
                         "/var/lib/axon-forge/trainloop-intake/x.jsonl")
        self.assertEqual(cmd[cmd.index("--out-dir") + 1], "/tmp/woud-out")

    def test_existing_sources_are_comma_joined(self) -> None:
        cmd = lrr.build_kl_woud_train_cmd(
            "t.py", "traj.jsonl", "/out",
            ["/d/harvested_dpo_pairs.jsonl", "/d/shadow_dpo_pairs.jsonl"])
        merged = cmd[cmd.index("--merge-dpo-sources") + 1]
        self.assertEqual(merged, "/d/harvested_dpo_pairs.jsonl,/d/shadow_dpo_pairs.jsonl")

    def test_defaults_when_sources_omitted(self) -> None:
        cmd = lrr.build_kl_woud_train_cmd("t.py", "traj.jsonl", "/out")
        self.assertEqual(cmd[cmd.index("--merge-dpo-sources") + 1].split(","),
                         list(lrr.ALL_DPO_SOURCES))

    def test_maybe_run_reports_sources_present(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            intake = Path(td) / "trainloop-intake"
            intake.mkdir()
            for name in ("harvested_dpo_pairs.jsonl", "failure_recovery_dpo.jsonl"):
                (intake / name).write_text('{"chosen":"a","rejected":"b"}\n', encoding="utf-8")
            cfg = lrr.RunnerConfig(intake_dir=intake)
            seen = {}

            def fake_cmd(cmd, *, timeout_s=300.0, cwd=None):
                seen["cmd"] = cmd
                return {"returncode": 0, "stdout": '{"ok": true}', "stderr": ""}

            res = lrr.maybe_run_kl_woud_dpo_training(
                cfg, run_cmd_fn=fake_cmd, trainer_path="/opt/inkling_woud_trainer.py",
                out_dir=Path(td) / "kl_woud_out")
            self.assertTrue(res["ran"])
            self.assertEqual(sorted(Path(p).name for p in res["dpo_sources_used"]),
                             ["failure_recovery_dpo.jsonl", "harvested_dpo_pairs.jsonl"])
            self.assertIn("--kl-lambda", seen["cmd"])

    def test_maybe_run_skips_when_no_new_pairs(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            cfg = lrr.RunnerConfig(intake_dir=Path(td) / "empty-intake")
            res = lrr.maybe_run_kl_woud_dpo_training(
                cfg, run_cmd_fn=lambda cmd, **kw: {"returncode": 0, "stdout": "", "stderr": ""},
                trainer_path="/opt/inkling_woud_trainer.py")
            self.assertFalse(res["ran"])
            self.assertEqual(res["dpo_sources_used"], [])
            self.assertEqual(res["reason"], "no_new_dpo_pairs")


# ── 5. unified fleet ledger: --since window + active cloud cost ─────────────
class FleetLedgerSinceAndCloudTests(unittest.TestCase):
    def test_since_24h_skips_old_rows(self) -> None:
        now = dt.datetime(2026, 12, 2, 12, 0, tzinfo=dt.timezone.utc)
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            write_turnrefs(d, [
                turnref("old", "Inkling-2-Mini", ts="2020-01-01T00:00:00Z"),
                turnref("new", "Inkling-2-Mini", ts="2026-12-02T11:59:00Z"),
            ], name="turnrefs-2026-12-02.jsonl")
            ded = ufl.compute_deduped_local_vs_frontier(d, since="24h", now_utc=now)
            self.assertEqual(ded["deduped_total_turns"], 1)
            self.assertEqual(ded["local"]["turns"], 1)

    def test_since_all_keeps_everything(self) -> None:
        now = dt.datetime(2026, 12, 2, 12, 0, tzinfo=dt.timezone.utc)
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            write_turnrefs(d, [
                turnref("old", "Inkling-2-Mini", ts="2020-01-01T00:00:00Z"),
                turnref("new", "Inkling-2-Mini", ts="2026-12-02T11:59:00Z"),
            ], name="turnrefs-2026-12-02.jsonl")
            ded = ufl.compute_deduped_local_vs_frontier(d, since="all", now_utc=now)
            self.assertEqual(ded["deduped_total_turns"], 2)

    def test_since_date_and_duration_parsing(self) -> None:
        now = dt.datetime(2026, 12, 2, 12, 0, tzinfo=dt.timezone.utc)
        self.assertEqual(ufl._since_cutoff("2026-12-01", now),
                         dt.datetime(2026, 12, 1, tzinfo=dt.timezone.utc))
        self.assertEqual(ufl._since_cutoff("24h", now), now - dt.timedelta(hours=24))
        self.assertIsNone(ufl._since_cutoff("all", now))
        self.assertIsNone(ufl._since_cutoff("nonsense", now))
        self.assertIsNone(ufl._since_cutoff(None, now))

    def test_probe_scans_only_recent_files_under_1s(self) -> None:
        now = dt.datetime(2026, 12, 2, 12, 0, tzinfo=dt.timezone.utc)
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            for day in range(1, 31):
                write_turnrefs(d, [turnref(f"x{i}", "Inkling-2-Mini") for i in range(200)],
                               name=f"turnrefs-2026-10-{day:02d}.jsonl")
            write_turnrefs(d, [turnref("n1", "Inkling-2-Mini",
                                       ts="2026-12-02T11:00:00Z")],
                           name="turnrefs-2026-12-02.jsonl")
            t0 = time.perf_counter()
            files = ufl.select_turnref_files(d, "24h", now)
            self.assertLess(time.perf_counter() - t0, 1.0)
            self.assertEqual([f.name for f in files], ["turnrefs-2026-12-02.jsonl"])

    def test_default_since_is_24h(self) -> None:
        self.assertEqual(ufl.DEFAULT_SINCE, "24h")

    def test_active_cloud_zero_when_gcp_down(self) -> None:
        probes = {
            "gpumaster_gpu0": {"node_id": "gpumaster_gpu0", "status": "up", "role": "live_tile",
                               "device": "RTX PRO 6000", "vram_total_gib": 96.0},
            "gcp_rtx_pro_6000": {"node_id": "gcp_rtx_pro_6000", "status": "down",
                                 "role": "cloud_burst", "device": "RTX PRO 6000",
                                 "vram_total_gib": 96.0},
        }
        econ = ufl.compute_fleet_economics(probes, kwh_usd=0.14, hourly_usd=2.50)
        self.assertEqual(econ["active_cloud_usd_per_day"], 0.0)
        self.assertEqual(econ["cloud_if_running_usd_per_day"], 60.0)
        self.assertEqual(econ["cloud_metered_usd_per_day"], 60.0)

    def test_active_cloud_matches_when_gcp_up(self) -> None:
        probes = {
            "gcp_rtx_pro_6000": {"node_id": "gcp_rtx_pro_6000", "status": "up",
                                 "role": "cloud_burst", "device": "RTX PRO 6000",
                                 "vram_total_gib": 96.0},
        }
        econ = ufl.compute_fleet_economics(probes, kwh_usd=0.14, hourly_usd=2.50)
        self.assertEqual(econ["active_cloud_usd_per_day"], 60.0)
        self.assertEqual(econ["cloud_if_running_usd_per_day"], 60.0)

    def test_build_ledger_exposes_active_cloud_and_since(self) -> None:
        now = dt.datetime(2026, 12, 2, 8, 0, tzinfo=dt.timezone.utc)

        def fake_http(url, timeout):
            if "18360" in url:
                return 200, {"ok": True, "status": "down"}
            return 200, {"ok": True, "latency_ms": 10.0}
        # GCP (18360) is the only cloud node; it answers `down` -> active cost 0.

        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            write_turnrefs(d, [turnref("n1", "Inkling-2-Mini", ts="2026-12-02T07:00:00Z")],
                           name="turnrefs-2026-12-02.jsonl")
            led = ufl.build_fleet_rsi_ledger(
                d, out_dir=Path(td) / "out", now_utc=now, probe=True,
                http_probe=fake_http, nvidia_probe=lambda i: {"status": "up", "util_pct": 10.0,
                                                              "power_w": 100.0,
                                                              "vram_used_gib": 10.0,
                                                              "vram_total_gib": 96.0},
                write_outputs=False, since="24h")
            self.assertEqual(led["since"], "24h")
            self.assertEqual(led["economics"]["active_cloud_usd_per_day"], 0.0)
            self.assertEqual(led["economics"]["cloud_if_running_usd_per_day"], 60.0)
            self.assertEqual(led["economics"]["cloud_metered_usd_per_day"], 60.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
