#!/usr/bin/env python3
"""Offline tests for ecosystem_auto_upgrade.py (fakes only: no git, network, systemd)."""
from __future__ import annotations

import contextlib
import dataclasses
import io
import json
import subprocess
import sys
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ecosystem_auto_upgrade as eau  # noqa: E402

HERE = Path(__file__).resolve().parent
OLD, NEW = "a" * 40, "b" * 40


def at(h: int, m: int = 0) -> datetime:
    return datetime(2025, 3, 4, h, m, tzinfo=timezone.utc)


def get(name: str, **kw) -> eau.Component:
    return dataclasses.replace(next(c for c in eau.COMPONENTS if c.name == name), **kw)


class FakeRunner:
    """Scripted runner: git answers per repo, everything else ok unless overridden."""

    def __init__(self, head=NEW, files=(), branches=None, overrides=None):
        self.head, self.files = head, list(files)
        self.branches = branches or {}
        self.overrides = overrides or []        # [(predicate(argv), response | callable)]
        self.calls: list[list[str]] = []

    def __call__(self, argv, cwd=None, env=None, timeout=0):
        self.calls.append(list(argv))
        for pred, resp in self.overrides:
            if pred(argv):
                return resp(argv) if callable(resp) else resp
        if argv[0] == "git":
            repo, sub = argv[2], argv[3:]
            if sub[:1] == ["rev-parse"] and "--abbrev-ref" in sub:
                default = next((c.branch for c in eau.COMPONENTS if c.repo == repo), "main")
                return ok(self.branches.get(repo, default) + "\n")
            if sub[:1] == ["rev-parse"]:
                return ok(self.head + "\n")
            if sub[:1] == ["diff"]:
                return ok("\n".join(self.files) + "\n")
        return ok("")

    def ran(self, *prefix) -> list[list[str]]:
        return [c for c in self.calls if c[:len(prefix)] == list(prefix)]


def ok(out="", err=""):
    return {"ok": True, "rc": 0, "stdout": out, "stderr": err}


def bad(err="boom"):
    return {"ok": False, "rc": 1, "stdout": "", "stderr": err}


class Base(unittest.TestCase):
    def setUp(self):
        self._td = tempfile.TemporaryDirectory()
        self.addCleanup(self._td.cleanup)
        self.tmp = Path(self._td.name)
        self.state = self.tmp / "state"
        self.state.mkdir()

    def paths(self, **kw) -> eau.Paths:
        # Every writable location is sandboxed so no test can touch the real host.
        kw.setdefault("editswap_manifest", self.tmp / "no_manifest.json")
        kw.setdefault("micode_bin", self.tmp / "sandbox" / "micode")
        kw.setdefault("axon_target", self.tmp / "sandbox" / "axon-target")
        kw.setdefault("toolchains_toml", self.tmp / "sandbox" / "toolchains.toml")
        kw.setdefault("compilebench", self.tmp / "sandbox" / "compilebench")
        kw.setdefault("front_bin", self.tmp / "sandbox" / "inkling-dev-front")
        return eau.Paths(state_dir=self.state, **kw)

    def seed(self, **shas):
        eau.save_last_shas(shas, self.paths().last_shas)

    def upgrader(self, runner, comps, hour=13, apply=True, busy=False, probe=None,
                 paths=None, **kw):
        return eau.AutoUpgrader(
            apply=apply, runner=runner, clock=lambda: at(hour), components=comps,
            busy_checker=lambda: busy, http_probe=probe or (lambda u: (200, {})),
            ssh_runner=kw.pop("ssh_runner", lambda h, c: bad("no ssh in tests")),
            sleep=lambda s: None, paths=paths or self.paths(), probe_retries=2,
            operator_token=kw.pop("operator_token", ""), **kw)


class TestBlackout(Base):
    def test_blocked_times(self):
        # at() is 2025-03-04 (EST): 3:50-7:05 ET == 08:50Z..12:04Z.
        for h, m in [(8, 50), (9, 0), (9, 50), (11, 0), (11, 59), (12, 4)]:
            self.assertTrue(eau.in_blackout(at(h, m)), f"{h}:{m}")

    def test_allowed_times(self):
        for h, m in [(1, 0), (8, 49), (12, 5), (15, 0)]:
            self.assertFalse(eau.in_blackout(at(h, m)), f"{h}:{m}")

    def test_dst_boundaries(self):
        # 2026-03-08: EDT starts at 07:00Z. 07:30Z is 3:30 AM EDT (allowed);
        # 2026-11-01: EST resumes at 06:00Z. 07:30Z is 2:30 AM EST (allowed).
        self.assertFalse(eau.in_blackout(datetime(2026, 3, 8, 7, 30, tzinfo=timezone.utc)))
        self.assertTrue(eau.in_blackout(datetime(2026, 3, 8, 8, 0, tzinfo=timezone.utc)))
        self.assertFalse(eau.in_blackout(datetime(2026, 11, 1, 7, 30, tzinfo=timezone.utc)))
        self.assertTrue(eau.in_blackout(datetime(2026, 11, 1, 9, 0, tzinfo=timezone.utc)))

    def test_parse_clock(self):
        self.assertEqual(eau.parse_clock("07:25").minute, 25)
        self.assertTrue(eau.in_blackout(eau.parse_clock("09:30")))
        self.assertEqual(eau.parse_clock("2025-01-01T09:50:00Z").hour, 9)

    def test_gpu_components_blocked_in_blackout(self):
        for name in ("gpu0_inkling_front", "gpu0_inkling_serve", "gpu1_prod_t4"):
            watch = get(name).watch_paths[0]
            r = FakeRunner(files=[watch + "/x"])
            comp = get(name)
            self.seed(**{name: OLD})
            up = self.upgrader(r, [comp], hour=9)
            up.run()
            self.assertEqual(up.results[0]["status"], "skipped_blackout", name)
            self.assertEqual(r.ran("systemctl"), [])
            self.assertEqual(up.last_shas[name], OLD)

    def test_dry_run_reports_blackout_block(self):
        comp = get("gpu1_prod_t4")
        self.seed(gpu1_prod_t4=OLD)
        up = self.upgrader(FakeRunner(files=["cered/a.cc"]), [comp], hour=9, apply=False)
        up.run()
        self.assertEqual(up.results[0]["status"], "dry_run_blocked_blackout")

    def test_evo_never_opens_ssh_in_blackout(self):
        calls = []
        up = self.upgrader(FakeRunner(), [get("evo_serve")], hour=9,
                           ssh_runner=lambda h, c: calls.append(c) or ok(""))
        up.run()
        self.assertEqual(up.results[0]["status"], "skipped_blackout")
        self.assertEqual(calls, [])

    def test_non_gpu_component_not_blackout_gated(self):
        comp = get("loopgate")
        self.seed(loopgate=OLD)
        r = FakeRunner(files=["gateway/x.py"])
        up = self.upgrader(r, [comp], hour=13,
                           probe=lambda u: (200, {"settings_rejections": 0}))
        up.run()
        self.assertEqual(up.results[0]["status"], "deployed")

    def test_blackout_flag_in_run_record(self):
        rec = self.upgrader(FakeRunner(), [], hour=9).run()
        self.assertTrue(rec["blackout_active"])
        rec = self.upgrader(FakeRunner(), [], hour=13).run()
        self.assertFalse(rec["blackout_active"])


class TestBusyGuard(Base):
    def test_micode_deferred_when_workers_active(self):
        comp = get("micode")
        self.seed(micode=OLD)
        r = FakeRunner(files=["crates/a.rs"])
        up = self.upgrader(r, [comp], busy=True)
        up.run()
        self.assertEqual(up.results[0]["status"], "deferred_busy")
        self.assertEqual(r.ran("cargo"), [])
        self.assertEqual(up.last_shas["micode"], OLD)

    def test_gpu0_front_deferred_when_busy(self):
        comp = get("gpu0_inkling_front")
        self.seed(gpu0_inkling_front=OLD)
        r = FakeRunner(files=["deploy/inkling-dev-front/main.go"])
        up = self.upgrader(r, [comp], busy=True)
        up.run()
        self.assertEqual(up.results[0]["status"], "deferred_busy")
        self.assertEqual(r.ran("systemctl"), [])

    def test_loopgate_not_busy_gated(self):
        self.seed(loopgate=OLD)
        up = self.upgrader(FakeRunner(files=["lib/a.sh"]), [get("loopgate")], busy=True,
                           probe=lambda u: (200, {"settings_rejections": 0}))
        up.run()
        self.assertEqual(up.results[0]["status"], "deployed")

    def test_fusen_router_restart_is_busy_gated(self):
        comp = get("axon_daemons")
        self.seed(axon_daemons=OLD)
        r = FakeRunner(files=["tools/forge_inkling_eval/fusen_router.py"])
        up = self.upgrader(r, [comp], busy=True)
        up.run()
        self.assertEqual(up.results[0]["status"], "deferred_busy")
        self.assertEqual(r.ran("systemctl"), [])

    def test_default_busy_checker_fails_closed(self):
        with mock.patch.object(eau.subprocess, "run", side_effect=OSError("no pgrep")):
            self.assertTrue(eau.default_busy_checker())
        fake = mock.Mock(stdout="")
        with mock.patch.object(eau.subprocess, "run", return_value=fake):
            self.assertFalse(eau.default_busy_checker())
        fake = mock.Mock(stdout="4242 micode exec --task x\n")
        with mock.patch.object(eau.subprocess, "run", return_value=fake):
            self.assertTrue(eau.default_busy_checker())


class TestWatchPaths(Base):
    def test_watch_hit_semantics(self):
        self.assertTrue(eau.watch_hit(["crates/a/b.rs"], ["crates"]))
        self.assertTrue(eau.watch_hit(["cered"], ["cered"]))
        self.assertFalse(eau.watch_hit(["docs/a.md"], ["crates"]))
        self.assertFalse(eau.watch_hit(["cered2/x"], ["cered"]))
        self.assertFalse(eau.watch_hit([], ["crates"]))

    def test_unrelated_change_is_noop_and_advances_sha(self):
        comp = get("micode")
        self.seed(micode=OLD)
        r = FakeRunner(files=["docs/README.md", "CHANGELOG.md"])
        up = self.upgrader(r, [comp])
        up.run()
        self.assertEqual(up.results[0]["status"], "up_to_date")
        self.assertEqual(r.ran("cargo"), [])
        self.assertEqual(up.last_shas["micode"], NEW)
        self.assertEqual(eau.load_last_shas(self.paths().last_shas)["micode"], NEW)

    def test_same_sha_is_noop(self):
        self.seed(micode=NEW)
        r = FakeRunner()
        up = self.upgrader(r, [get("micode")])
        up.run()
        self.assertEqual(up.results[0]["status"], "up_to_date")
        self.assertEqual(r.ran("git", "-C", get("micode").repo, "diff"), [])

    def test_first_sight_records_baseline_only(self):
        r = FakeRunner(files=["crates/a.rs"])
        up = self.upgrader(r, [get("micode")])
        up.run()
        self.assertEqual(up.results[0]["status"], "baseline_recorded")
        self.assertEqual(r.ran("cargo"), [])

    def test_wrong_branch_skipped(self):
        comp = get("micode")
        self.seed(micode=OLD)
        up = self.upgrader(FakeRunner(branches={comp.repo: "wip"}), [comp])
        up.run()
        self.assertEqual(up.results[0]["status"], "skipped_wrong_branch")

    def test_source_change_triggers_only_matching_component(self):
        daemons, compiler = get("axon_daemons"), get("axon_compiler")
        self.seed(axon_daemons=OLD, axon_compiler=OLD)
        r = FakeRunner(files=["tools/forge_inkling_eval/agy_neon_bridge.py"])
        up = self.upgrader(r, [daemons, compiler])
        up.run()
        st = {x["component"]: x["status"] for x in up.results}
        self.assertEqual(st["axon_compiler"], "up_to_date")
        self.assertEqual(st["axon_daemons"], "deployed")
        self.assertEqual(r.ran("cargo"), [])
        self.assertEqual(r.ran("systemctl"), [["systemctl", "restart", "axon-agy-neon-bridge"]])

    def test_daemon_without_source_change_restarts_nothing(self):
        self.seed(axon_daemons=OLD)
        r = FakeRunner(files=["tools/forge_inkling_eval/tasks.json"])
        up = self.upgrader(r, [get("axon_daemons")])
        up.run()
        self.assertEqual(up.results[0]["status"], "deployed")
        self.assertEqual(r.ran("systemctl"), [])

    def test_only_filter(self):
        self.seed(micode=OLD, loopgate=OLD)
        r = FakeRunner(files=["docs/x"])
        up = self.upgrader(r, [get("micode"), get("loopgate")], only="loopgate")
        up.run()
        self.assertEqual([x["component"] for x in up.results], ["loopgate"])


class TestRollback(Base):
    def test_micode_health_failure_restores_prev(self):
        comp = get("micode", repo=str(self.tmp / "micode"))
        rel = Path(comp.repo) / "target" / "release"
        rel.mkdir(parents=True)
        (rel / "micode").write_text("NEW-BIN")
        live = self.tmp / "bin" / "micode"
        live.parent.mkdir()
        live.write_text("OLD-BIN")
        self.seed(micode=OLD)
        r = FakeRunner(files=["crates/a.rs"],
                       overrides=[(lambda a: a[:2] == [str(live), "--version"], bad("segv"))])
        up = self.upgrader(r, [comp], paths=self.paths(micode_bin=live))
        up.run()
        res = up.results[0]
        self.assertEqual(res["status"], "failed_health")
        self.assertEqual(res["rolled"], "rolled back to .prev")
        self.assertEqual(live.read_text(), "OLD-BIN")
        self.assertEqual((live.parent / "micode.prev").read_text(), "OLD-BIN")
        self.assertEqual(up.last_shas["micode"], OLD)

    def test_micode_success_installs_new(self):
        comp = get("micode", repo=str(self.tmp / "micode"))
        rel = Path(comp.repo) / "target" / "release"
        rel.mkdir(parents=True)
        (rel / "micode").write_text("NEW-BIN")
        live = self.tmp / "micode_live"
        live.write_text("OLD-BIN")
        self.seed(micode=OLD)
        up = self.upgrader(FakeRunner(files=["crates/a.rs"]), [comp],
                           paths=self.paths(micode_bin=live))
        up.run()
        self.assertEqual(up.results[0]["status"], "deployed")
        self.assertEqual(live.read_text(), "NEW-BIN")
        self.assertEqual(up.last_shas["micode"], NEW)

    def _t4_setup(self, probe_status):
        comp = get("gpu1_prod_t4", repo=str(self.tmp / "cere"))
        lib = Path(comp.repo) / "build" / "native" / "libcere_executor.so"
        lib.parent.mkdir(parents=True)
        lib.write_text("lib")
        links = iter(["/opt/cere/prod-t4-OLDSHA", "/opt/cere/prod-t4-NEWSHA"])
        cfg = 'library_sha256 = "' + "c" * 64 + '"\n'
        overrides = [
            (lambda a: a[:2] == ["readlink", "-f"],
             lambda a: ok(next(links, "/opt/cere/prod-t4-NEWSHA") + "\n")),
            (lambda a: a[0] == "git" and "show" in a, ok(cfg)),
            (lambda a: a[0] == "sha256sum", ok("c" * 64 + "  lib\n")),
        ]
        r = FakeRunner(files=["configs/runtime/prod-t4.toml"], overrides=overrides)
        self.seed(gpu1_prod_t4=OLD)
        up = self.upgrader(r, [comp], probe=lambda u: (probe_status, ""))
        return up, r

    def test_gpu1_prod_t4_health_failure_relinks_prev_sha(self):
        up, r = self._t4_setup(500)
        up.run()
        res = up.results[0]
        self.assertEqual(res["status"], "failed_health")
        self.assertIn("relinked previous", res["rolled"])
        self.assertIn(["ln", "-sfn", "/opt/cere/prod-t4-OLDSHA", "/opt/cere/prod-t4.rollback"],
                      r.calls)
        self.assertIn(["mv", "-T", "/opt/cere/prod-t4.rollback", "/opt/cere/prod-t4"], r.calls)
        self.assertEqual(len(r.ran("systemctl", "restart", "cere-t4")), 2)
        self.assertEqual(up.last_shas["gpu1_prod_t4"], OLD)

    def test_gpu1_prod_t4_healthy_no_relink(self):
        up, r = self._t4_setup(200)
        up.run()
        self.assertEqual(up.results[0]["status"], "deployed")
        self.assertEqual(r.ran("ln"), [])
        self.assertEqual(up.last_shas["gpu1_prod_t4"], NEW)

    def test_gpu1_library_pin_mismatch_skips_install(self):
        up, r = self._t4_setup(200)
        r.overrides.insert(0, (lambda a: a[0] == "sha256sum", ok("d" * 64 + "  lib\n")))
        up.run()
        self.assertEqual(up.results[0]["status"], "skipped_not_built")
        self.assertEqual(r.ran("systemctl"), [])

    def test_daemon_unhealthy_reports_failed_health(self):
        self.seed(axon_daemons=OLD)
        r = FakeRunner(files=["tools/forge_inkling_eval/agy_neon_bridge.py"])
        up = self.upgrader(r, [get("axon_daemons")], probe=lambda u: (503, ""))
        up.run()
        self.assertEqual(up.results[0]["status"], "failed_health")

    def test_oracle_clean_rules(self):
        self.assertTrue(eau.AutoUpgrader.oracle_clean(ok("hello: OK\n")))
        self.assertFalse(eau.AutoUpgrader.oracle_clean(ok("hello: ORACLE_MISMATCH\n")))
        self.assertFalse(eau.AutoUpgrader.oracle_clean(bad("x")))
        self.assertFalse(eau.AutoUpgrader.oracle_clean(ok("nothing")))


class TestLock(Base):
    def test_lock_contention_raises_lockbusy(self):
        p = self.state / "l.lock"
        with eau.exclusive_lock(p):
            with self.assertRaises(eau.LockBusy):
                with eau.exclusive_lock(p):
                    self.fail("must not acquire")
        with eau.exclusive_lock(p):   # released afterwards
            pass

    def test_main_reports_skipped_locked(self):
        out = io.StringIO()
        with eau.exclusive_lock(self.paths().lock):
            with contextlib.redirect_stdout(out):
                rc = eau.main(["--apply", "--state-dir", str(self.state)])
        self.assertEqual(rc, 0)
        self.assertEqual(json.loads(out.getvalue())["status"], "skipped_locked")
        self.assertEqual(eau.read_ledger(self.paths().ledger), [])


class TestModesAndReporting(Base):
    def _main(self, argv, micode_repo=None):
        real = eau.AutoUpgrader
        runner = FakeRunner(files=["crates/a.rs"])
        comps = [get("micode", repo=micode_repo)] if micode_repo else None

        def factory(**kw):
            if comps:
                kw["components"] = comps
            kw.update(runner=runner, clock=lambda: at(12), busy_checker=lambda: False,
                      ssh_runner=lambda h, c: bad("offline"), sleep=lambda s: None,
                      paths=self.paths(), probe_retries=1)
            return real(**kw)
        out = io.StringIO()
        with mock.patch.object(eau, "AutoUpgrader", side_effect=factory), \
                contextlib.redirect_stdout(out):
            rc = eau.main(argv + ["--state-dir", str(self.state)])
        return rc, out.getvalue(), runner

    def test_default_is_dry_run_no_state_written(self):
        rc, out, runner = self._main(["--component", "micode"])
        rec = json.loads(out)
        self.assertEqual(rc, 0)
        self.assertEqual(rec["mode"], "dry_run")
        self.assertEqual(rec["components"][0]["status"], "dry_run_baseline")
        self.assertFalse(self.paths().last_shas.exists())
        self.assertEqual(runner.ran("cargo"), [])

    def test_apply_records_baseline_ledger_and_status(self):
        rc, out, _ = self._main(["--apply", "--component", "micode"])
        self.assertEqual(rc, 0)
        self.assertEqual(json.loads(out)["mode"], "apply")
        self.assertEqual(eau.load_last_shas(self.paths().last_shas)["micode"], NEW)
        runs = eau.read_ledger(self.paths().ledger)
        self.assertEqual(len(runs), 1)
        self.assertEqual(runs[0]["schema"], eau.SCHEMA)
        md = self.paths().status_md.read_text()
        self.assertIn("# Axon Ecosystem Auto-Upgrade Status", md)
        self.assertIn("| micode | baseline_recorded |", md)

    def test_dry_run_flag_overrides_apply(self):
        _, out, _ = self._main(["--apply", "--dry-run", "--component", "micode"])
        self.assertEqual(json.loads(out)["mode"], "dry_run")

    def test_failed_component_gives_nonzero_exit(self):
        self.seed(micode=OLD)     # watch hit -> deploy -> built binary missing => failure
        rc, out, _ = self._main(["--apply", "--component", "micode"], micode_repo=str(self.tmp / "nope"))
        self.assertEqual(rc, 1)
        self.assertTrue(json.loads(out)["components"][0]["status"].startswith("failed"))

    def test_ledger_append_only_and_tolerates_garbage(self):
        p = self.state / "ledger.jsonl"
        eau.append_ledger({"a": 1}, p)
        with open(p, "a") as fh:
            fh.write("not json\n")
        eau.append_ledger({"a": 2}, p)
        self.assertEqual([x["a"] for x in eau.read_ledger(p)], [1, 2])
        self.assertEqual(eau.read_ledger(self.state / "missing"), [])

    def test_render_status_md(self):
        self.assertIn("_no runs recorded_", eau.render_status_md([]))
        run = {"started_utc": "2025-03-04T12:00:00Z", "mode": "apply",
               "blackout_active": False,
               "components": [{"component": "micode", "status": "deployed",
                               "head": NEW, "wall_ms": 5, "detail": "a|b\nc"}]}
        md = eau.render_status_md([run])
        self.assertIn("| micode | deployed | " + NEW[:12], md)
        self.assertIn("a/b c", md)
        self.assertIn("03:50-07:05 America/New_York", md)

    def test_status_report(self):
        self.assertEqual(eau.status_report(self.state / "none")["runs"], 0)
        eau.append_ledger({"started_utc": "t", "components": [
            {"component": "micode", "status": "deployed", "head": NEW}]},
            self.paths().ledger)
        rep = eau.status_report(self.paths().ledger)
        self.assertEqual(rep["components"]["micode"]["status"], "deployed")

    def test_editswap_not_eligible_without_gate(self):
        man = self.tmp / "m.json"
        man.write_text(json.dumps({"adapter_weights_sha256": "f" * 64}))
        up = self.upgrader(FakeRunner(), [], paths=self.paths(editswap_manifest=man))
        up.run()
        self.assertEqual(up.results[0]["status"], "skipped_not_eligible")

    def test_editswap_pin_ready_when_gate_passes(self):
        man = self.tmp / "m.json"
        man.write_text(json.dumps({"adapter_weights_sha256": "f" * 64,
                                   "parse_lora_compat": {"ok": True},
                                   "heldout": {"wrong_accepted": 0}}))
        up = self.upgrader(FakeRunner(), [], paths=self.paths(editswap_manifest=man))
        up.run()
        self.assertEqual(up.results[0]["status"], "pin_ready")


class TestSelfTestAndUnits(unittest.TestCase):
    def test_self_test_function(self):
        res = eau.run_self_test()
        self.assertTrue(res["ok"])
        self.assertEqual(len(res["checks"]), 12)

    def test_self_test_cli_in_process(self):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            rc = eau.main(["--self-test"])
        self.assertEqual(rc, 0)
        self.assertTrue(json.loads(out.getvalue())["ok"])

    def test_self_test_cli_subprocess(self):
        p = subprocess.run([sys.executable, str(HERE / "ecosystem_auto_upgrade.py"),
                            "--self-test"], capture_output=True, text=True, timeout=60)
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertTrue(json.loads(p.stdout)["ok"])

    def test_component_inventory(self):
        self.assertEqual(len(eau.COMPONENT_NAMES), 9)
        self.assertIn("editswap_active", eau.COMPONENT_NAMES)

    def test_service_unit(self):
        txt = (HERE / "systemd" / "axon-auto-upgrade.service").read_text()
        self.assertIn("Type=oneshot", txt)
        self.assertIn("Nice=15", txt)
        self.assertIn("WorkingDirectory=/home/cklaus/projects/axon", txt)
        self.assertIn("ExecStart=/usr/bin/python3 /home/cklaus/projects/axon/"
                      "tools/forge_inkling_eval/ecosystem_auto_upgrade.py --apply", txt)

    def test_timer_unit(self):
        txt = (HERE / "systemd" / "axon-auto-upgrade.timer").read_text()
        self.assertIn("OnCalendar=*-*-* *:10,40:00 UTC", txt)
        self.assertIn("RandomizedDelaySec=15", txt)
        self.assertIn("Persistent=false", txt)
        self.assertIn("Unit=axon-auto-upgrade.service", txt)


if __name__ == "__main__":
    unittest.main()
