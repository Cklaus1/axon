#!/usr/bin/env python3
"""
Unit tests for the 30-minute RSI cadence + ecosystem autoresearch additions:

  1. systemd timers: loopgate-rsi-fast (:00/:30), axon-autoresearch (:20), micode-autoresearch (:40)
  2. `loopgate_rsi_runner.py` Stage 2 fast mode passes `--cursor <telemetry>/curate_cursor.json`
  3. `build_cycle_diagnostics` (deltas, editswap manifest, flags, issues, ranked next experiments)
  4. `RSI_LOOP_REPORT.md` renders `## Post-Cycle Diagnostics & Next Experiments`
  5. `ecosystem_autoresearch.py` blackout guard, axon/micode cycles, ledgers and report
"""

from __future__ import annotations

import datetime as dt
import json
import re
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import ecosystem_autoresearch as ear  # noqa: E402
import loopgate_rsi_runner as rsi  # noqa: E402
from tests_loopgate_rsi_runner import _make_config, _mock_cmd_factory, _mock_http_factory  # noqa: E402

SYSTEMD = HERE / "systemd"


def _utc(hour: int, minute: int, day: int = 2) -> dt.datetime:
    return dt.datetime(2026, 12, day, hour, minute, 0, tzinfo=dt.timezone.utc)


def _unit(name: str) -> str:
    return (SYSTEMD / name).read_text(encoding="utf-8")


# ── 1. systemd timers ───────────────────────────────────────────────────────


class TestSystemdTimers(unittest.TestCase):
    def test_loopgate_fast_timer_every_30_minutes(self) -> None:
        txt = _unit("loopgate-rsi-fast.timer")
        self.assertIn("OnCalendar=*-*-* *:00,30:00 UTC", txt)
        self.assertIn("RandomizedDelaySec=15", txt)
        self.assertIn("Persistent=false", txt)
        self.assertIn("WantedBy=timers.target", txt)

    def test_loopgate_fast_service_runs_fast_mode(self) -> None:
        txt = _unit("loopgate-rsi-fast.service")
        self.assertIn("loopgate_rsi_runner.py --mode fast", txt)
        self.assertIn("Type=oneshot", txt)

    def test_axon_autoresearch_timer(self) -> None:
        path = SYSTEMD / "axon-autoresearch.timer"
        self.assertTrue(path.is_file())
        txt = _unit("axon-autoresearch.timer")
        self.assertIn("OnCalendar=*-*-* *:20:00 UTC", txt)
        self.assertIn("Persistent=false", txt)
        self.assertIn("RandomizedDelaySec=15", txt)

    def test_micode_autoresearch_timer(self) -> None:
        path = SYSTEMD / "micode-autoresearch.timer"
        self.assertTrue(path.is_file())
        txt = _unit("micode-autoresearch.timer")
        self.assertIn("OnCalendar=*-*-* *:40:00 UTC", txt)
        self.assertIn("Persistent=false", txt)
        self.assertIn("RandomizedDelaySec=15", txt)

    def test_autoresearch_services_target_matching_cli(self) -> None:
        self.assertIn("ecosystem_autoresearch.py --target axon", _unit("axon-autoresearch.service"))
        self.assertIn("ecosystem_autoresearch.py --target micode", _unit("micode-autoresearch.service"))

    def test_timer_minutes_do_not_collide(self) -> None:
        minutes: dict[str, set[int]] = {}
        for name in ("loopgate-rsi-fast", "axon-autoresearch", "micode-autoresearch"):
            m = re.search(r"OnCalendar=\*-\*-\* \*:([0-9,]+):00 UTC", _unit(f"{name}.timer"))
            self.assertIsNotNone(m, name)
            minutes[name] = {int(x) for x in m.group(1).split(",")}  # type: ignore[union-attr]
        self.assertEqual(minutes["loopgate-rsi-fast"], {0, 30})
        self.assertEqual(minutes["axon-autoresearch"], {20})
        self.assertEqual(minutes["micode-autoresearch"], {40})
        all_min = [m for s in minutes.values() for m in s]
        self.assertEqual(len(all_min), len(set(all_min)))


# ── 2. Runner Stage 2 --cursor ──────────────────────────────────────────────


class TestFastCurateCursor(unittest.TestCase):
    def _run(self, *, mode: str, dry_run: bool) -> tuple[list[list[str]], rsi.RunnerConfig]:
        td = tempfile.TemporaryDirectory()
        self.addCleanup(td.cleanup)
        cfg = _make_config(Path(td.name))
        cmd_fn, calls = _mock_cmd_factory()
        http_fn, _ = _mock_http_factory()
        runner = rsi.LoopgateRSIRunner(
            cfg,
            cmd_fn=cmd_fn,
            http_fn=http_fn,
            gpu_fn=lambda: {"power_w": 40.0, "gpu_mem_mb": 32000.0, "gpu_util_pct": 0.0},
            now_fn=lambda: _utc(12, 0),
        )
        runner.run(mode=mode, dry_run=dry_run)
        return [c for c in calls if any("curate.js" in a for a in c)], cfg

    def test_fast_non_dry_run_passes_cursor(self) -> None:
        curate, cfg = self._run(mode="fast", dry_run=False)
        self.assertEqual(len(curate), 1)
        cmd = curate[0]
        self.assertIn("--cursor", cmd)
        self.assertEqual(cmd[cmd.index("--cursor") + 1], str(cfg.telemetry_dir / "curate_cursor.json"))
        self.assertNotIn("--dry-run", cmd)

    def test_fast_dry_run_has_no_cursor(self) -> None:
        curate, _ = self._run(mode="fast", dry_run=True)
        self.assertEqual(len(curate), 1)
        self.assertNotIn("--cursor", curate[0])
        self.assertIn("--dry-run", curate[0])

    def test_nightly_has_no_cursor(self) -> None:
        curate, _ = self._run(mode="nightly", dry_run=False)
        self.assertEqual(len(curate), 1)
        self.assertNotIn("--cursor", curate[0])


# ── 3. build_cycle_diagnostics ──────────────────────────────────────────────


class TestBuildCycleDiagnostics(unittest.TestCase):
    def test_deltas_from_before_after(self) -> None:
        rec = {"learning": {"brier_after": 0.20, "ece_after": 0.05, "loss_before": 0.60, "loss_after": 0.40}}
        prev = {"learning": {"brier_after": 0.25, "ece_after": 0.09}}
        imp = rsi.build_cycle_diagnostics(rec, prev)["improvements"]
        self.assertAlmostEqual(imp["brier_delta"], -0.05, places=6)
        self.assertAlmostEqual(imp["ece_delta"], -0.04, places=6)
        self.assertAlmostEqual(imp["loss_delta"], -0.20, places=6)

    def test_explicit_deltas_win_over_prev_record(self) -> None:
        rec = {"learning": {"brier_delta": -0.11, "ece_delta": -0.02, "brier_after": 0.9}}
        prev = {"learning": {"brier_after": 0.1}}
        imp = rsi.build_cycle_diagnostics(rec, prev)["improvements"]
        self.assertAlmostEqual(imp["brier_delta"], -0.11)
        self.assertAlmostEqual(imp["ece_delta"], -0.02)

    def test_missing_deltas_are_none(self) -> None:
        imp = rsi.build_cycle_diagnostics({}, None)["improvements"]
        self.assertIsNone(imp["brier_delta"])
        self.assertIsNone(imp["ece_delta"])
        self.assertIsNone(imp["loss_delta"])
        self.assertIsNone(imp["editswap_loss"])

    def test_editswap_manifest_loss_read(self) -> None:
        for key in ("eval_loss", "loss", "editswap_loss"):
            imp = rsi.build_cycle_diagnostics({}, None, editswap_manifest={key: 0.123})["improvements"]
            self.assertAlmostEqual(imp["editswap_loss"], 0.123, msg=key)

    def test_shadow_agreement_sources(self) -> None:
        a = rsi.build_cycle_diagnostics({}, None, shadow_grade={"agreement": 0.9})["improvements"]
        b = rsi.build_cycle_diagnostics({}, None, kpis={"shadow_agreement": 0.7})["improvements"]
        self.assertAlmostEqual(a["shadow_agreement"], 0.9)
        self.assertAlmostEqual(b["shadow_agreement"], 0.7)

    def test_slow_stage_flags(self) -> None:
        rec = {"stage_timings_ms": {"curate_ms": 3001.0, "total_ms": 30001.0}}
        perf = rsi.build_cycle_diagnostics(rec, None)["performance"]
        self.assertIn("curate_ms>3000", perf["flags"])
        self.assertIn("total_ms>30000", perf["flags"])
        self.assertEqual(perf["stage_ms"]["curate_ms"], 3001.0)

    def test_fast_stage_no_flags_at_threshold(self) -> None:
        rec = {"stage_timings_ms": {"curate_ms": 3000.0, "total_ms": 30000.0}}
        self.assertEqual(rsi.build_cycle_diagnostics(rec, None)["performance"]["flags"], [])

    def test_all_issue_flags(self) -> None:
        rec = {
            "data_funnel": {"hard_outcome_verified_passes": 0},
            "learning": {"wrong_acc": 2},
        }
        diag = rsi.build_cycle_diagnostics(
            rec,
            None,
            shadow_grade={"agreement": 0.79},
            kpis={"max_tokens_truncations": 11, "upstream_model_null_pct": 20.5},
        )
        for issue in (
            "hard_outcome_verified_passes==0",
            "shadow_agreement<0.80",
            "wrong_acc>0",
            "max_tokens_truncations>10",
            "upstream_model_null_pct>20",
        ):
            self.assertIn(issue, diag["issues"])

    def test_issue_thresholds_are_strict(self) -> None:
        rec = {"data_funnel": {"hard_outcome_verified_passes": 3}, "learning": {"wrong_acc": 0}}
        diag = rsi.build_cycle_diagnostics(
            rec,
            None,
            shadow_grade={"agreement": 0.80},
            kpis={"max_tokens_truncations": 10, "upstream_model_null_pct": 20.0},
        )
        self.assertEqual(diag["issues"], [])

    def test_next_experiments_ranked_by_priority(self) -> None:
        rec = {
            "data_funnel": {"hard_outcome_verified_passes": 0},
            "learning": {"wrong_acc": 1, "brier_delta": 0.01, "ece_delta": 0.02},
            "stage_timings_ms": {"curate_ms": 9000.0, "total_ms": 40000.0},
        }
        diag = rsi.build_cycle_diagnostics(
            rec,
            None,
            shadow_grade={"agreement": 0.5},
            kpis={"max_tokens_truncations": 50, "upstream_model_null_pct": 50.0},
        )
        exps = diag["next_experiments"]
        self.assertEqual(len(exps), 9)
        self.assertIn("wrong_acc", exps[0])
        self.assertIn("compilebench/harnessbench", exps[1])
        self.assertIn("shadow", exps[2].lower())
        self.assertIn("upstream model attribution", exps[3])
        self.assertIn("max_tokens", exps[4])
        self.assertIn("--cursor", exps[5])
        self.assertIn("slowest stage", exps[6])
        self.assertIn("Brier", exps[7])
        self.assertIn("ECE", exps[8])

    def test_healthy_cycle_has_single_keep_cadence_experiment(self) -> None:
        rec = {
            "data_funnel": {"hard_outcome_verified_passes": 9},
            "learning": {"brier_delta": -0.1, "ece_delta": -0.1},
            "stage_timings_ms": {"curate_ms": 10.0, "total_ms": 100.0},
        }
        diag = rsi.build_cycle_diagnostics(rec, None)
        self.assertEqual(diag["issues"], [])
        self.assertEqual(len(diag["next_experiments"]), 1)
        self.assertIn("keep cadence", diag["next_experiments"][0])


# ── 4. RSI_LOOP_REPORT.md diagnostics section ───────────────────────────────


class TestReportDiagnosticsSection(unittest.TestCase):
    def test_report_renders_post_cycle_diagnostics(self) -> None:
        diag = rsi.build_cycle_diagnostics(
            {"learning": {"brier_delta": -0.05, "wrong_acc": 1}, "data_funnel": {"hard_outcome_verified_passes": 0}},
            None,
            editswap_manifest={"eval_loss": 0.42},
        )
        ledger = [
            {
                "ts": "2026-12-02T12:00:00Z",
                "cycle_id": "rsi-fast-x",
                "mode": "fast",
                "status": "ok",
                "diagnostics": diag,
            }
        ]
        md = rsi.generate_markdown_report(ledger, rsi.default_state(), now_utc=_utc(12, 5))
        self.assertIn("## Post-Cycle Diagnostics & Next Experiments", md)
        self.assertIn("Δbrier", md)
        self.assertIn("Δece", md)
        self.assertIn("Δloss", md)
        self.assertIn("`wrong_acc>0`", md)
        self.assertIn("  1. Block promotion", md)

    def test_report_omits_section_without_diagnostics(self) -> None:
        ledger = [{"ts": "2026-12-02T12:00:00Z", "cycle_id": "c", "mode": "fast", "status": "ok"}]
        md = rsi.generate_markdown_report(ledger, rsi.default_state(), now_utc=_utc(12, 5))
        self.assertNotIn("## Post-Cycle Diagnostics & Next Experiments", md)

    def test_fast_cycle_persists_diagnostics_and_report(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            cfg = _make_config(Path(td))
            cmd_fn, _ = _mock_cmd_factory()
            http_fn, _ = _mock_http_factory()
            runner = rsi.LoopgateRSIRunner(
                cfg,
                cmd_fn=cmd_fn,
                http_fn=http_fn,
                gpu_fn=lambda: {"power_w": 40.0, "gpu_mem_mb": 32000.0, "gpu_util_pct": 0.0},
                now_fn=lambda: _utc(12, 0),
            )
            rec = runner.run(mode="fast")
            self.assertIn("improvements", rec["diagnostics"])
            self.assertIn("next_experiments", rec["diagnostics"])
            ledger = rsi.load_ledger(cfg.ledger_path)
            self.assertIn("diagnostics", ledger[-1])
            self.assertIn("## Post-Cycle Diagnostics & Next Experiments", cfg.report_path.read_text(encoding="utf-8"))


# ── 5. ecosystem_autoresearch ───────────────────────────────────────────────


def _make_compilebench(root: Path, *, statuses: tuple[str, ...] = ("OK", "OK"), wall: float = 1.0) -> Path:
    rec_dir = root / "results" / "run-001" / "records"
    rec_dir.mkdir(parents=True)
    for i, st in enumerate(statuses):
        rec = {"status": st, "runtime": {"samples": [{"wall_s": wall}, {"wall_s": wall}]}}
        (rec_dir / f"r{i}.json").write_text(json.dumps(rec), encoding="utf-8")
    return root


def _make_harnessbench(root: Path, *, ok: int = 4, fail: int = 1) -> Path:
    res = root / "results"
    res.mkdir(parents=True)
    rows = [{"status": "success", "overallScore": 0.9, "durationMs": 1000, "costUsd": 0.01,
             "toolCallCount": 10, "toolErrorCount": 0} for _ in range(ok)]
    rows += [{"status": "failure", "overallScore": 0.1, "durationMs": 2000, "costUsd": 0.02,
              "toolCallCount": 10, "toolErrorCount": 1} for _ in range(fail)]
    (res / "runs-1.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    return root


class TestEvoBlackout(unittest.TestCase):
    # Blackout is 03:50-07:05 America/New_York; December dates are EST (UTC-5).
    def test_blackout_window_boundaries(self) -> None:
        for h, m in ((8, 50), (10, 0), (12, 4)):  # 03:50 / 05:00 / 07:04 EST
            self.assertTrue(ear.is_in_evo_blackout(_utc(h, m)), f"{h:02d}:{m:02d}")
        for h, m in ((1, 0), (8, 49), (12, 5), (23, 59)):  # 03:49 / 07:05 EST
            self.assertFalse(ear.is_in_evo_blackout(_utc(h, m)), f"{h:02d}:{m:02d}")

    def test_blackout_converts_timezone(self) -> None:
        tz = dt.timezone(dt.timedelta(hours=2))
        self.assertTrue(ear.is_in_evo_blackout(dt.datetime(2026, 12, 2, 13, 30, tzinfo=tz)))  # 11:30Z = 06:30 EST
        self.assertFalse(ear.is_in_evo_blackout(dt.datetime(2026, 12, 2, 8, 30, tzinfo=tz)))  # 06:30Z = 01:30 EST

    def test_blackout_follows_dst(self) -> None:
        # July dates are EDT (UTC-4): the window shifts to 07:50-11:05Z.
        self.assertFalse(ear.is_in_evo_blackout(dt.datetime(2026, 7, 2, 7, 49, tzinfo=dt.timezone.utc)))
        self.assertTrue(ear.is_in_evo_blackout(dt.datetime(2026, 7, 2, 7, 50, tzinfo=dt.timezone.utc)))
        self.assertTrue(ear.is_in_evo_blackout(dt.datetime(2026, 7, 2, 11, 4, tzinfo=dt.timezone.utc)))
        self.assertFalse(ear.is_in_evo_blackout(dt.datetime(2026, 7, 2, 11, 5, tzinfo=dt.timezone.utc)))

    def test_run_skips_in_blackout_without_touching_disk(self) -> None:
        for target in ("axon", "micode", "all"):
            with tempfile.TemporaryDirectory() as td:
                out = Path(td) / "tele"
                res = ear.run(target, out_dir=out, now=_utc(10, 0))
                self.assertEqual(res["status"], "skipped_blackout", target)
                self.assertEqual(res["target"], target)
                self.assertFalse(out.exists(), target)

    def test_run_allowed_at_1300z(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            res = ear.run(
                "axon",
                out_dir=Path(td) / "tele",
                dry_run=True,
                now=_utc(13, 0),
                compilebench_dir=Path(td) / "none",
            )
            self.assertEqual(res["status"], "ok")

    def test_report_target_not_blocked_in_blackout(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            res = ear.run("report", out_dir=Path(td), now=_utc(8, 0))
            self.assertEqual(res["status"], "ok")
            self.assertTrue((Path(td) / "AUTORESEARCH_REPORT.md").is_file())


class TestAxonCycle(unittest.TestCase):
    def test_dry_run_writes_nothing(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            cb = _make_compilebench(tmp / "cb")
            calls: list[Any] = []
            res = ear.run(
                "axon",
                out_dir=tmp / "tele",
                dry_run=True,
                now=_utc(1, 0),
                compilebench_dir=cb,
                axon_root=tmp / "axon",
                cmd_fn=lambda *a, **k: calls.append(a) or {},
            )
            row = res["axon"]
            self.assertEqual(row["schema"], ear.SCHEMA_AXON)
            self.assertTrue(row["dry_run"])
            self.assertEqual(row["performance"]["records"], 2)
            self.assertAlmostEqual(row["performance"]["mean_wall_s"], 1.0)
            self.assertEqual(row["keep_or_revert"], "keep")
            self.assertIsNone(row["performance"]["check"])
            self.assertEqual(calls, [])
            self.assertNotIn("report_path", res)
            self.assertFalse((tmp / "tele").exists())

    def test_non_dry_run_appends_ledger_and_report(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            cb = _make_compilebench(tmp / "cb")
            axon_root = tmp / "axon"
            (axon_root / "target" / "debug").mkdir(parents=True)
            (axon_root / "target" / "debug" / "axon").write_text("#!/bin/sh\n", encoding="utf-8")
            (axon_root / "examples" / "asi").mkdir(parents=True)
            for i in range(3):
                (axon_root / "examples" / "asi" / f"m{i}.ax").write_text("fn main() {}\n", encoding="utf-8")
            calls: list[list[str]] = []

            def cmd(c: list[str], **_: Any) -> dict[str, Any]:
                calls.append(c)
                return {"returncode": 0, "stdout": "", "stderr": "", "elapsed_ms": 10.0}

            out = tmp / "tele"
            for _ in range(2):
                res = ear.run("axon", out_dir=out, now=_utc(1, 20), compilebench_dir=cb, axon_root=axon_root, cmd_fn=cmd)
            self.assertEqual(res["status"], "ok")
            self.assertEqual(len(calls), 6)
            self.assertTrue(all(c[1] == "check" for c in calls))
            ledger = ear.read_jsonl(out / "autoresearch_axon_ledger.jsonl")
            self.assertEqual(len(ledger), 2)
            self.assertEqual(ledger[-1]["performance"]["check"], {"modules": 3, "passed": 3, "total_ms": 30.0})
            self.assertEqual(ledger[-1]["improvements"]["mean_wall_s_delta"], 0.0)
            report = Path(res["report_path"])
            self.assertEqual(report, out / "AUTORESEARCH_REPORT.md")
            self.assertIn("## Axon (compilebench)", report.read_text(encoding="utf-8"))

    def test_check_failure_is_regression_revert(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            axon_root = tmp / "axon"
            (axon_root / "target" / "debug").mkdir(parents=True)
            (axon_root / "target" / "debug" / "axon").write_text("", encoding="utf-8")
            (axon_root / "examples" / "asi").mkdir(parents=True)
            (axon_root / "examples" / "asi" / "a.ax").write_text("", encoding="utf-8")
            res = ear.run(
                "axon",
                out_dir=tmp / "tele",
                now=_utc(1, 20),
                compilebench_dir=tmp / "none",
                axon_root=axon_root,
                cmd_fn=lambda *a, **k: {"returncode": 1, "elapsed_ms": 1.0},
            )
            row = res["axon"]
            self.assertEqual(row["keep_or_revert"], "revert")
            self.assertIn("axon_check_failures=1", row["issues"])
            self.assertIn("no_compilebench_records", row["issues"])

    def test_wall_time_regression_detected(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            out = tmp / "tele"
            ear.append_jsonl(out / "autoresearch_axon_ledger.jsonl", {"performance": {"mean_wall_s": 1.0}})
            cb = _make_compilebench(tmp / "cb", wall=1.5)
            res = ear.run("axon", out_dir=out, dry_run=True, now=_utc(1, 20), compilebench_dir=cb)
            self.assertIn("mean_wall_s_regressed>10%", res["axon"]["issues"])
            self.assertEqual(res["axon"]["keep_or_revert"], "revert")


class TestMicodeCycle(unittest.TestCase):
    def test_dry_run_writes_nothing(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            hb = _make_harnessbench(tmp / "hb")
            res = ear.run("micode", out_dir=tmp / "tele", dry_run=True, now=_utc(1, 40), harnessbench_dir=hb)
            row = res["micode"]
            self.assertEqual(row["schema"], ear.SCHEMA_MICODE)
            self.assertEqual(row["performance"]["runs"], 5)
            self.assertAlmostEqual(row["performance"]["success_rate"], 0.8)
            self.assertEqual(row["keep_or_revert"], "keep")
            self.assertNotIn("report_path", res)
            self.assertFalse((tmp / "tele").exists())

    def test_non_dry_run_appends_ledger_and_report(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            hb = _make_harnessbench(tmp / "hb")
            out = tmp / "tele"
            ear.run("micode", out_dir=out, now=_utc(1, 40), harnessbench_dir=hb)
            res = ear.run("micode", out_dir=out, now=_utc(2, 40), harnessbench_dir=hb)
            ledger = ear.read_jsonl(out / "autoresearch_micode_ledger.jsonl")
            self.assertEqual(len(ledger), 2)
            self.assertEqual(ledger[-1]["improvements"]["success_rate_delta"], 0.0)
            self.assertFalse((out / "autoresearch_axon_ledger.jsonl").exists())
            text = ear.render_report(tmp / "tele", _utc(2, 0))
            self.assertIn("## MiCode (harnessbench)", text)
            self.assertIn("autoresearch.micode/1", text)

    def test_low_success_rate_holds(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            hb = _make_harnessbench(tmp / "hb", ok=1, fail=4)
            row = ear.run("micode", out_dir=tmp / "t", dry_run=True, now=_utc(1, 40), harnessbench_dir=hb)["micode"]
            self.assertIn("success_rate<0.80", row["issues"])
            self.assertEqual(row["keep_or_revert"], "hold")

    def test_ceiling_saturation_recommends_hard_tiers(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            hb = _make_harnessbench(tmp / "hb", ok=5, fail=0)
            for r in sorted((hb / "results").iterdir()):
                r.write_text("\n".join(json.dumps({
                    "status": "success", "overallScore": 0.995, "durationMs": 1000,
                    "costUsd": 0.01, "toolCallCount": 10, "toolErrorCount": 0})
                    for _ in range(5)) + "\n", encoding="utf-8")
            tele = tmp / "tele"
            for row in ({"schema": ear.SCHEMA_MICODE, "performance": {"mean_score": 0.995}},
                        {"schema": ear.SCHEMA_MICODE, "performance": {"mean_score": 0.99}}):
                ear.append_jsonl(tele / "autoresearch_micode_ledger.jsonl", row)
            res = ear.run("micode", out_dir=tele, now=_utc(1, 40), harnessbench_dir=hb)
            row = res["micode"]
            self.assertTrue(row["ceiling_saturated"])
            self.assertEqual(row["recommended_hard_tier"], list(ear.MICODE_CEILING_HARD_TIERS))
            self.assertIn("ceiling_saturated", row["issues"])
            self.assertEqual(row["next_experiments"][0],
                             ear.MICODE_CEILING_NEXT_EXPERIMENT)
            text = ear.render_report(tele, _utc(2, 0))
            self.assertIn("Recommended hard tier", text)

    def test_no_ceiling_without_three_saturated_runs(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            hb = _make_harnessbench(tmp / "hb", ok=5, fail=0)
            for r in sorted((hb / "results").iterdir()):
                r.write_text("\n".join(json.dumps({
                    "status": "success", "overallScore": 0.995, "durationMs": 1000,
                    "costUsd": 0.01, "toolCallCount": 10, "toolErrorCount": 0})
                    for _ in range(5)) + "\n")
            ear.append_jsonl(tmp / "tele" / "autoresearch_micode_ledger.jsonl",
                             {"schema": ear.SCHEMA_MICODE, "performance": {"mean_score": 0.99}})
            row = ear.run("micode", out_dir=tmp / "tele", dry_run=True,
                          now=_utc(1, 40), harnessbench_dir=hb)["micode"]
            self.assertNotIn("ceiling_saturated", row)
            self.assertNotIn("ceiling_saturated", row["issues"])

    def test_live_probe_failure_reverts(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            hb = _make_harnessbench(tmp / "hb")
            res = ear.run(
                "micode",
                out_dir=tmp / "t",
                live_probe=True,
                now=_utc(1, 40),
                harnessbench_dir=hb,
                probe_cmd=["probe"],
                cmd_fn=lambda *a, **k: {"returncode": 3, "elapsed_ms": 5.0},
            )
            self.assertIn("live_probe_failed", res["micode"]["issues"])
            self.assertEqual(res["micode"]["keep_or_revert"], "revert")


class TestAutoresearchReport(unittest.TestCase):
    def test_all_target_report_has_every_section(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            out = tmp / "tele"
            ear.append_jsonl(
                out / "rsi_cycle_ledger.jsonl",
                {
                    "cycle_id": "rsi-fast-1",
                    "mode": "fast",
                    "status": "ok",
                    "ts": "2026-12-02T01:00:00Z",
                    "learning": {"brier_delta": -0.02, "wrong_acc": 0, "promoted": False},
                    "diagnostics": {"next_experiments": ["do the thing"]},
                },
            )
            res = ear.run(
                "all",
                out_dir=out,
                now=_utc(1, 0),
                compilebench_dir=_make_compilebench(tmp / "cb"),
                harnessbench_dir=_make_harnessbench(tmp / "hb"),
                axon_root=tmp / "axon",
            )
            self.assertEqual(res["status"], "ok")
            text = (out / "AUTORESEARCH_REPORT.md").read_text(encoding="utf-8")
            for needle in (
                "# Ecosystem Autoresearch Report",
                "## Loopgate RSI",
                "rsi-fast-1",
                "Next: do the thing",
                "## Axon (compilebench)",
                "## MiCode (harnessbench)",
                "Next experiments:",
            ):
                self.assertIn(needle, text)
            self.assertTrue((out / "autoresearch_axon_ledger.jsonl").is_file())
            self.assertTrue((out / "autoresearch_micode_ledger.jsonl").is_file())

    def test_empty_report_placeholders(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            text = ear.render_report(Path(td), _utc(1, 0))
            self.assertIn("_No Loopgate RSI cycles recorded._", text)
            self.assertEqual(text.count("_No autoresearch cycles recorded._"), 2)

    def test_keep_or_revert_decision(self) -> None:
        self.assertEqual(ear.decide_keep_or_revert([], []), "keep")
        self.assertEqual(ear.decide_keep_or_revert(["x"], []), "hold")
        self.assertEqual(ear.decide_keep_or_revert(["x"], ["y"]), "revert")

    def test_axon_cycle_surfaces_compilebench_rsi_tickets(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            out = tmp / "tele"
            ear.append_jsonl(
                out / "compilebench_rsi_tickets.jsonl",
                {
                    "bench": "collatz",
                    "row": "axon-polyglot-python",
                    "baseline_row": "python",
                    "worst_ratio": 1.24,
                    "tma_bottleneck": "retiring",
                },
            )
            res = ear.run(
                "axon",
                out_dir=out,
                now=_utc(1, 0),
                dry_run=True,
                compilebench_dir=_make_compilebench(tmp / "cb"),
                axon_root=tmp / "axon",
            )
            row = res["axon"]
            self.assertEqual(row["performance"]["compilebench_rsi_tickets"], 1)
            self.assertTrue(
                any("collatz" in exp and "axon-polyglot-python" in exp for exp in row["next_experiments"]),
                row["next_experiments"],
            )


if __name__ == "__main__":
    unittest.main()

class TestCompileBenchNADisable(unittest.TestCase):
    """CompileBench records with NOT_APPLICABLE status must not cause false holds."""

    def test_compilebench_mixed_ok_and_na_keeps(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            cb = _make_compilebench(tmp / "cb", statuses=("OK", "NOT_APPLICABLE"))
            s = ear.summarize_compilebench_run(tmp / "cb" / "results" / "run-001")
            self.assertEqual(s["na_records"], 1)
            self.assertEqual(s["applicable_records"], 1)
            self.assertEqual(s["ok_records"], 1)
            # The run_axon_cycle check uses applicable_records
            app_n = s["applicable_records"]
            self.assertFalse(s["ok_records"] < app_n, "OK + NOT_APPLICABLE must not trigger non_ok")

    def test_compilebench_summary_has_na_fields(self) -> None:
        s = ear.summarize_compilebench_run(Path("/tmp/fake_compilebench"))
        assert isinstance(s, dict)
        assert "na_records" in s
        assert "applicable_records" in s


class TestMicodeActiveTier(unittest.TestCase):
    """run_micode_cycle sets active_tier to graduated_hard_tier on ceiling saturation."""

    def test_active_tier_graduated_on_ceiling(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            hb = _make_harnessbench(tmp / "hb", ok=5, fail=0)
            for r in sorted((hb / "results").iterdir()):
                r.write_text("\n".join(json.dumps({
                    "status": "success", "overallScore": 0.995, "durationMs": 1000,
                    "costUsd": 0.01, "toolCallCount": 10, "toolErrorCount": 0})
                    for _ in range(5)) + "\n", encoding="utf-8")
            tele = tmp / "tele"
            for row in ({"schema": ear.SCHEMA_MICODE, "performance": {"mean_score": 0.995}},
                        {"schema": ear.SCHEMA_MICODE, "performance": {"mean_score": 0.99}}):
                ear.append_jsonl(tele / "autoresearch_micode_ledger.jsonl", row)
            res = ear.run("micode", out_dir=tele, now=_utc(1, 40), harnessbench_dir=hb)
            row = res["micode"]
            self.assertTrue(row["ceiling_saturated"])
            self.assertEqual(row["active_tier"], "graduated_hard_tier")

    def test_active_tier_base_when_not_saturated(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            hb = _make_harnessbench(tmp / "hb", ok=5, fail=0)
            res = ear.run("micode", out_dir=tmp / "tele", dry_run=True,
                          now=_utc(1, 40), harnessbench_dir=hb)
            row = res["micode"]
            self.assertNotIn("ceiling_saturated", row)
            self.assertEqual(row["active_tier"], "base")


# ── 6. live receipts mode (micode_first_receipts.jsonl) ─────────────────────


def _make_receipts(out_dir: Path, n: int = 8) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    p = out_dir / "micode_first_receipts.jsonl"
    lines = []
    for i in range(n):
        cls = "surgical" if i % 2 == 0 else "greenfield_large"
        lines.append(json.dumps({
            "event": "micode_run",
            "local_resolved": i % 4 != 3,  # 6/8 resolved when n=8
            "verify_ok": i % 4 != 1,
            "latency_ms": 1000.0 * (i + 1),
            "task_class": cls,
            "error_tail": "" if i % 4 != 1 else "verify boom",
            "strategy_ab": {"arm": "orch_persistent_hybrid" if i % 3 == 0 else "seq_k1_fast_control"},
        }))
    lines.append(json.dumps({"event": "escalation_resolved"}))  # non-run row, must be ignored
    p.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return p


class TestLiveMicodeReceipts(unittest.TestCase):
    def test_summarize_live_micode_receipts(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            p = _make_receipts(tmp)
            s = ear.summarize_live_micode_receipts(p)
            self.assertIsNotNone(s)
            assert s is not None
            self.assertEqual(s["runs"], 8)
            self.assertEqual(s["success_rate"], 0.75)
            self.assertEqual(s["mean_score"], 0.75)
            self.assertEqual(s["cost_usd"], 0.0)
            self.assertIn("surgical", s["by_task_class"])
            self.assertIn("greenfield_large", s["by_task_class"])
            self.assertEqual(s["by_task_class"]["surgical"]["runs"], 4)
            self.assertEqual(s["strategy_ab_uplift"]["treatment_runs"] + s["strategy_ab_uplift"]["control_runs"], 8)

    def test_summarize_below_window_returns_none(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = _make_receipts(Path(td), n=4)
            self.assertIsNone(ear.summarize_live_micode_receipts(p))

    def test_strategy_ab_uplift_ate_pp(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "micode_first_receipts.jsonl"
            rows = []
            for i in range(6):
                rows.append({
                    "event": "micode_run", "local_resolved": True, "verify_ok": True,
                    "latency_ms": 500.0, "task_class": "surgical",
                    "strategy_ab": {"arm": "orch_persistent_hybrid"},
                })
                rows.append({
                    "event": "micode_run", "local_resolved": i < 2, "verify_ok": True,
                    "latency_ms": 500.0, "task_class": "surgical",
                    "strategy_ab": {"arm": "seq_k1_fast_control"},
                })
            p.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
            s = ear.summarize_live_micode_receipts(p)
            assert s is not None
            up = s["strategy_ab_uplift"]
            self.assertEqual(up["treatment_runs"], 6)
            self.assertEqual(up["treatment_solve_rate"], 1.0)
            self.assertEqual(up["control_runs"], 6)
            self.assertEqual(up["control_solve_rate"], round(2 / 6, 4))
            self.assertAlmostEqual(up["ate_pp"], 66.67, places=2)

    def test_load_coding_strategy_bench(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            self.assertIsNone(ear.load_coding_strategy_bench(tmp))
            rep = {
                "winner": "orch_persistent_hybrid",
                "wrong_acc": 0,
                "ts_utc": "2026-12-02T00:00:00Z",
                "leaderboard": [
                    {"strategy": "orch_persistent_hybrid", "solve_rate": 0.8, "composite_score": 77.0},
                    {"strategy": "seq_k1_fast", "solve_rate": 0.6, "composite_score": 60.0},
                ],
            }
            (tmp / "CODING_STRATEGY_BENCH_REPORT.json").write_text(json.dumps(rep), encoding="utf-8")
            s = ear.load_coding_strategy_bench(tmp)
            assert s is not None
            self.assertEqual(s["winner"], "orch_persistent_hybrid")
            self.assertEqual(s["winner_composite"], 77.0)
            self.assertEqual(s["winner_solve_rate"], 0.8)
            self.assertEqual(len(s["strategies"]), 2)

    def test_sample_graduated_hard_tier_batch_rotation(self) -> None:
        tasks = [{"task_id": f"t{i}", "signal9_failure_diag": "borrow_check" if i < 3 else "timeout"}
                 for i in range(7)]
        b0 = ear.sample_graduated_hard_tier_batch(tasks, cycle_idx=0)
        b1 = ear.sample_graduated_hard_tier_batch(tasks, cycle_idx=1)
        self.assertEqual(b0["offset"], 0)
        self.assertEqual(b1["offset"], 5)  # (1 * 5) % 7
        self.assertEqual(b0["task_ids"], ["t0", "t1", "t2", "t3", "t4"])
        self.assertEqual(b1["task_ids"], ["t5", "t6", "t0", "t1", "t2"])  # wrap-around
        self.assertEqual(b0["failure_diag_counts"], {"borrow_check": 3, "timeout": 2})
        # cycle far beyond wraps back deterministically
        self.assertEqual(ear.sample_graduated_hard_tier_batch(tasks, cycle_idx=7), b0)
        empty = ear.sample_graduated_hard_tier_batch([], cycle_idx=3)
        self.assertEqual(empty, {"total": 0, "batch_size": 0, "offset": 0, "task_ids": [], "failure_diag_counts": {}})

    def test_run_micode_cycle_uses_live_receipts(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            hb = _make_harnessbench(tmp / "hb")
            tele = tmp / "tele"
            tele.mkdir(parents=True)
            _make_receipts(tele)
            res = ear.run("micode", out_dir=tele, dry_run=True, now=_utc(1, 40), harnessbench_dir=hb)
            row = res["micode"]
            self.assertEqual(row["eval_source_mode"], "live_receipts")
            self.assertEqual(row["source"], str(tele / "micode_first_receipts.jsonl"))
            self.assertEqual(row["performance"]["runs"], 8)
            self.assertEqual(row["performance"]["success_rate"], 0.75)
            self.assertIsNotNone(row["performance"]["strategy_ab_uplift"])
            self.assertIn("coding_strategy_bench", row["performance"])
            self.assertIn("hard_tier_rolling_batch", row["performance"])
            self.assertIsNone(row["performance"]["hard_tier_probe"])  # dry_run + non-default out_dir
            # non-default out_dir with no receipts file -> static mode preserved
            res2 = ear.run("micode", out_dir=tmp / "noTele", dry_run=True, now=_utc(1, 40), harnessbench_dir=hb)
            row2 = res2["micode"]
            self.assertEqual(row2["eval_source_mode"], "static_harnessbench")
            self.assertEqual(row2["source"], str(hb / "results" / "runs-1.jsonl"))
            self.assertIsNone(row2["performance"]["strategy_ab_uplift"])

    def test_live_receipts_ceiling_ignores_static_ledger_rows(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            hb = _make_harnessbench(tmp / "hb", ok=5, fail=0)
            tele = tmp / "tele"
            tele.mkdir(parents=True)
            _make_receipts(tele)
            # Seed prior ledger rows with saturated scores but STATIC mode:
            # must NOT count toward live_receipts ceiling saturation.
            for _ in range(4):
                ear.append_jsonl(tele / "autoresearch_micode_ledger.jsonl",
                                 {"schema": ear.SCHEMA_MICODE, "eval_source_mode": "static_harnessbench",
                                  "performance": {"mean_score": 0.995}})
            row = ear.run("micode", out_dir=tele, dry_run=True, now=_utc(1, 40), harnessbench_dir=hb)["micode"]
            self.assertNotIn("ceiling_saturated", row["issues"])
            self.assertNotIn("ceiling_saturated", row)
