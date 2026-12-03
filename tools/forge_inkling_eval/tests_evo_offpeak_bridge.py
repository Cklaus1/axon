#!/usr/bin/env python3
"""Unit tests for Wave 6 #610 — Evo off-peak bridge + hard 08:50Z (3:50 AM ET) auto-stop guard."""

from __future__ import annotations

import json
import sys
import tempfile
import time
import unittest
from datetime import datetime, timezone
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import evo_offpeak_bridge as B  # noqa: E402


def utc(h: int, m: int = 0) -> datetime:
    return datetime(2026, 5, 1, h, m, tzinfo=timezone.utc)


def counting_probe(log):
    def probe(url):
        log.append(url)
        return True
    return probe


class TestBlackoutRefusesAndNeverProbes(unittest.TestCase):
    def test_0850_refused(self):
        probes = []
        bridge = B.EvoOffPeakBridge()
        v = bridge.should_offload(3, now_utc=utc(8, 50), health_probe_fn=counting_probe(probes))
        self.assertFalse(v["offload"])
        self.assertEqual(v["reason"], "blackout_refused_no_probe")
        self.assertEqual(v["seconds_until_shutdown"], 0)
        self.assertTrue(v["auto_stop_required"])
        self.assertEqual(probes, [])

    def test_0850_to_1204_all_refused_no_probe(self):
        probes = []
        bridge = B.EvoOffPeakBridge()
        for h in range(8, 13):
            for m in (0, 15, 30, 45):
                if (h, m) < (8, 50) or (h, m) >= (12, 5):
                    continue
                v = bridge.should_offload(5, now_utc=utc(h, m), health_probe_fn=counting_probe(probes))
                self.assertFalse(v["offload"], (h, m))
                self.assertEqual(v["reason"], "blackout_refused_no_probe")
        self.assertEqual(probes, [])

    def test_1204_refused(self):
        probes = []
        bridge = B.EvoOffPeakBridge()
        v = bridge.should_offload(2, now_utc=utc(12, 4), health_probe_fn=counting_probe(probes))
        self.assertFalse(v["offload"])
        self.assertEqual(probes, [])

    def test_default_probe_not_called_in_blackout(self):
        # No health_probe_fn passed: default probe must not be invoked.
        bridge = B.EvoOffPeakBridge()
        with mock.patch.object(B, "default_health_probe") as m:
            v = bridge.should_offload(3, now_utc=utc(8, 50))
            m.assert_not_called()
        self.assertFalse(v["offload"])


class TestOffloadAtWindowEdges(unittest.TestCase):
    def test_1205_offloads_when_healthy_and_inflight(self):
        probes = []
        bridge = B.EvoOffPeakBridge()
        v = bridge.should_offload(2, now_utc=utc(12, 5), health_probe_fn=counting_probe(probes))
        self.assertTrue(v["offload"])
        self.assertEqual(v["reason"], "off_peak_ok")
        self.assertEqual(probes, [bridge.evo_url])
        self.assertEqual(v["evo_url"], bridge.evo_url)

    def test_0849_offloads_when_healthy_and_inflight(self):
        probes = []
        bridge = B.EvoOffPeakBridge()
        v = bridge.should_offload(2, now_utc=utc(8, 49), health_probe_fn=counting_probe(probes))
        self.assertTrue(v["offload"])
        self.assertEqual(v["reason"], "off_peak_ok")
        self.assertEqual(v["seconds_until_shutdown"], 60)
        self.assertFalse(v["auto_stop_required"])

    def test_offload_requires_threshold_of_2_default(self):
        probes = []
        bridge = B.EvoOffPeakBridge()
        v = bridge.should_offload(2, now_utc=utc(12, 5), health_probe_fn=counting_probe(probes))
        self.assertTrue(v["offload"])


class TestRefusalConditions(unittest.TestCase):
    def test_inflight_below_threshold_refused(self):
        probes = []
        bridge = B.EvoOffPeakBridge()
        v = bridge.should_offload(1, now_utc=utc(12, 5), health_probe_fn=counting_probe(probes))
        self.assertFalse(v["offload"])
        self.assertEqual(v["reason"], "gpu0_inflight_below_threshold")
        self.assertEqual(probes, [])  # no probe when below threshold

    def test_unhealthy_evo_refused(self):
        probes = []
        bridge = B.EvoOffPeakBridge()
        v = bridge.should_offload(3, now_utc=utc(12, 5),
                                  health_probe_fn=lambda url: probes.append(url) or False)
        self.assertFalse(v["offload"])
        self.assertEqual(v["reason"], "evo_unhealthy")
        self.assertEqual(probes, [bridge.evo_url])

    def test_invalid_threshold_raises(self):
        with self.assertRaises(ValueError):
            B.EvoOffPeakBridge(gpu0_inflight_threshold=0)

    def test_invalid_inflight_raises(self):
        bridge = B.EvoOffPeakBridge()
        with self.assertRaises(ValueError):
            bridge.should_offload("3", now_utc=utc(12, 5), health_probe_fn=lambda u: True)


class TestEnforceBlackoutStop(unittest.TestCase):
    def test_stop_invoked_at_0850(self):
        calls = []
        bridge = B.EvoOffPeakBridge()
        r = bridge.enforce_blackout_stop(now_utc=utc(8, 50),
                                         stop_cmd_fn=lambda: calls.append(1) or {"pause_flag_written": True})
        self.assertEqual(calls, [1])
        self.assertTrue(r["auto_stop_required"])
        self.assertEqual(r["action"], "stop_invoked")
        self.assertEqual(r["stop_receipt"], {"pause_flag_written": True})

    def test_stop_invoked_at_1204(self):
        calls = []
        bridge = B.EvoOffPeakBridge()
        r = bridge.enforce_blackout_stop(now_utc=utc(12, 4),
                                         stop_cmd_fn=lambda: calls.append(1) or {"pause_flag_written": True})
        self.assertEqual(len(calls), 1)
        self.assertEqual(r["action"], "stop_invoked")

    def test_noop_at_0849(self):
        calls = []
        bridge = B.EvoOffPeakBridge()
        r = bridge.enforce_blackout_stop(now_utc=utc(8, 49),
                                         stop_cmd_fn=lambda: calls.append(1) or {})
        self.assertEqual(calls, [])
        self.assertFalse(r["auto_stop_required"])
        self.assertEqual(r["action"], "noop")

    def test_noop_at_1205(self):
        calls = []
        bridge = B.EvoOffPeakBridge()
        r = bridge.enforce_blackout_stop(now_utc=utc(12, 5),
                                         stop_cmd_fn=lambda: calls.append(1) or {})
        self.assertEqual(calls, [])
        self.assertFalse(r["auto_stop_required"])
        self.assertEqual(r["action"], "noop")


class TestDefaultStopWritesPauseReceipt(unittest.TestCase):
    def test_pause_flag_written(self):
        with tempfile.TemporaryDirectory() as tmp:
            pause = Path(tmp) / "evo_offpeak_paused.json"
            receipt = B.default_stop_cmd(pause)
            self.assertTrue(receipt["pause_flag_written"])
            payload = json.loads(pause.read_text())
            self.assertTrue(payload["paused"])
            self.assertIn("written_at", payload)
            self.assertEqual(receipt["remote_stop"], "skipped")

    def test_remote_stop_skipped_without_env_flag(self):
        with tempfile.TemporaryDirectory() as tmp:
            pause = Path(tmp) / "evo_offpeak_paused.json"
            with mock.patch.dict("os.environ", {}, clear=True):
                receipt = B.default_stop_cmd(pause)
            self.assertNotIn("remote_stop_rc", receipt)

    def test_remote_stop_invoked_with_env_flag(self):
        with tempfile.TemporaryDirectory() as tmp:
            pause = Path(tmp) / "evo_offpeak_paused.json"
            fake_proc = mock.Mock(returncode=0)
            with mock.patch.dict("os.environ", {"EVO_ALLOW_REMOTE_STOP": "1"}), \
                 mock.patch.object(B.subprocess, "run", return_value=fake_proc) as run_mock:
                receipt = B.default_stop_cmd(pause)
            self.assertEqual(receipt["remote_stop"], "ok")
            run_mock.assert_called_once()

    def test_enforce_writes_real_receipt_to_temp_flag(self):
        with tempfile.TemporaryDirectory() as tmp:
            pause = Path(tmp) / "evo_offpeak_paused.json"
            bridge = B.EvoOffPeakBridge()
            r = bridge.enforce_blackout_stop(now_utc=utc(8, 50),
                                              stop_cmd_fn=lambda: B.default_stop_cmd(pause))
            self.assertTrue(pause.exists())
            self.assertEqual(r["action"], "stop_invoked")


class TestDefaultHealthProbe(unittest.TestCase):
    def test_probe_true_on_200(self):
        class FakeResp:
            status = 200
            def __enter__(self): return self
            def __exit__(self, *a): return False
        with mock.patch.object(B.urllib.request, "urlopen", return_value=FakeResp()):
            self.assertTrue(B.default_health_probe("http://127.0.0.1:18351"))

    def test_probe_false_on_error(self):
        with mock.patch.object(B.urllib.request, "urlopen",
                                side_effect=OSError("boom")):
            self.assertFalse(B.default_health_probe("http://127.0.0.1:18351"))


class TestSystemdUnits(unittest.TestCase):
    def _unit(self, name):
        p = HERE.parent.parent / "deploy" / "systemd" / name
        self.assertTrue(p.is_file(), f"missing {p}")
        return p.read_text()

    def test_service_calls_enforce_stop(self):
        s = self._unit("axon-evo-offpeak-stop.service")
        self.assertIn("Type=oneshot", s)
        self.assertIn("evo_offpeak_bridge.py --enforce-stop", s)
        self.assertIn("/home/cklaus/projects/axon/tools/forge_inkling_eval/evo_offpeak_bridge.py", s)

    def test_timer_contains_0350_et_and_persistent(self):
        s = self._unit("axon-evo-offpeak-stop.timer")
        self.assertIn("OnCalendar=*-*-* 03:50:00 America/New_York", s)
        self.assertIn("Persistent=true", s)


class TestSelfTest(unittest.TestCase):
    def test_self_test_passes_fast(self):
        t0 = time.perf_counter()
        result = B.self_test()
        elapsed = (time.perf_counter() - t0) * 1000.0
        self.assertEqual(result["self_test"], "PASS")
        self.assertEqual(result["probes_during_blackout"], 0)
        self.assertLess(elapsed, 50.0)

    def test_self_test_never_touches_unittest_discover(self):
        import unittest.loader as _loader
        with mock.patch.object(_loader.TestLoader, "discover",
                               side_effect=AssertionError("must not call discover")):
            result = B.self_test()
        self.assertEqual(result["self_test"], "PASS")

    def test_cli_self_test_via_main(self):
        with mock.patch.object(B.sys, "argv", ["evo_offpeak_bridge.py", "--self-test"]), \
             mock.patch("builtins.print"):
            self.assertEqual(B.main(), 0)


if __name__ == "__main__":
    unittest.main()
