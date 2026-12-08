#!/usr/bin/env python3
"""Hermetic unit tests for evo_federated_worker.py Vulkan fallback & SSH hardening."""

from __future__ import annotations

import contextlib
import subprocess
import sys
import unittest
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import evo_federated_worker as efw  # noqa: E402


class _DummyLedger:
    def __init__(self) -> None:
        self.spans: list[str] = []

    @contextlib.contextmanager
    def span(self, trace_id: str, subsystem: str, name: str, meta=None):
        self.spans.append(name)
        yield


class EvoFederatedWorkerTests(unittest.TestCase):
    def test_already_active_returns_ready_without_starting(self) -> None:
        ledger = _DummyLedger()
        fake_active = subprocess.CompletedProcess(["ssh"], 0, stdout="active\n", stderr="")
        with mock.patch.object(efw.subprocess, "run", return_value=fake_active) as m_run:
            ready, started, err = efw.ensure_evo_vulkan_service("evo", ledger=ledger, trace_id="t1")
        self.assertTrue(ready)
        self.assertFalse(started)
        self.assertIsNone(err)
        self.assertEqual(m_run.call_count, 1)
        self.assertEqual(ledger.spans, [])

    def test_timeout_stops_stuck_service_and_degrades_gracefully(self) -> None:
        ledger = _DummyLedger()
        calls: list[list[str]] = []

        def fake_subproc_run(cmd, **kwargs):
            calls.append(list(cmd))
            if "is-active" in cmd[-1]:
                return subprocess.CompletedProcess(cmd, 3, stdout="inactive\n", stderr="")
            if "systemctl start" in cmd[-1]:
                raise subprocess.TimeoutExpired(cmd, kwargs.get("timeout", 150))
            if "systemctl stop" in cmd[-1]:
                return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
            raise AssertionError(f"unexpected cmd: {cmd}")

        with mock.patch.object(efw.subprocess, "run", side_effect=fake_subproc_run):
            ready, started, err = efw.ensure_evo_vulkan_service(
                "evo", ledger=ledger, trace_id="t2", start_timeout_s=150
            )
        self.assertFalse(ready)
        self.assertFalse(started)
        self.assertIsNotNone(err)
        self.assertIn("timed out", err)
        self.assertTrue(any("systemctl stop qwen4-evo.service" in c[-1] for c in calls))
        self.assertTrue(all("-o" in c and "ConnectTimeout=15" in c for c in calls))
        self.assertEqual(ledger.spans, ["start_vulkan_service", "cleanup_failed_vulkan_service"])

    def test_preflight_failure_stops_and_degrades_gracefully(self) -> None:
        ledger = _DummyLedger()
        calls: list[list[str]] = []

        def fake_subproc_run(cmd, **kwargs):
            calls.append(list(cmd))
            if "is-active" in cmd[-1]:
                return subprocess.CompletedProcess(cmd, 3, stdout="failed\n", stderr="")
            if "systemctl start" in cmd[-1]:
                return subprocess.CompletedProcess(cmd, 1, stdout="", stderr="preflight failed")
            if "systemctl stop" in cmd[-1]:
                return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
            raise AssertionError(f"unexpected cmd: {cmd}")

        with mock.patch.object(efw.subprocess, "run", side_effect=fake_subproc_run):
            ready, started, err = efw.ensure_evo_vulkan_service("evo", ledger=ledger, trace_id="t3")
        self.assertFalse(ready)
        self.assertFalse(started)
        self.assertIn("preflight failed", err or "")
        self.assertTrue(any("systemctl stop qwen4-evo.service" in c[-1] for c in calls))

    def test_defaults_to_qwen4_evo_service(self) -> None:
        self.assertEqual(efw.DEFAULT_EVO_SERVICE, "qwen4-evo.service")
        self.assertIn("Qwen4-35B-A3B", efw.REMOTE_WORKER_PY)


if __name__ == "__main__":
    unittest.main()
