#!/usr/bin/env python3
"""Unit tests for `cere_nightly_triage.py` (100% pure CPU, read-only)."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import cere_nightly_triage as cnt  # noqa: E402


class TestCereNightlyTriage(unittest.TestCase):
    def test_self_test_passes(self) -> None:
        res = cnt.self_test()
        self.assertEqual(res["self_test"], "PASS")
        self.assertIn("high_priority_ticket_noise_suppression", res["checks"])

    def test_find_latest_nightly_json(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            (p / "2026-12-02.json").write_text("{}", encoding="utf-8")
            (p / "2026-12-04.json").write_text("{}", encoding="utf-8")
            (p / "2026-12-03.json").write_text("{}", encoding="utf-8")
            (p / "notes.json").write_text("{}", encoding="utf-8")
            latest = cnt.find_latest_nightly_json(p)
            self.assertIsNotNone(latest)
            assert latest is not None
            self.assertEqual(latest.name, "2026-12-04.json")

    def test_classify_mixed_status_m3_and_m6_promotes_to_regression(self) -> None:
        log = (
            "ERROR: setUpClass (test_g.G1)\n"
            "----------------------------------------------------------------------\n"
            "oracle.OracleError: ALLOCATE (cere_ktest_model_create*) returned status -3\n"
            "FAIL: test_launch (test_g.G2.test_launch)\n"
            "----------------------------------------------------------------------\n"
            "oracle.OracleError: cere_ktest_graph_launches returned status -6\n"
        )
        res = cnt.classify_nightly_item(
            item_kind="suite",
            item={"suite": "graph", "verdict": "fail", "rc": 1, "failures": 1, "errors": 1},
            log_text=log,
        )
        self.assertEqual(res["bucket"], cnt.BUCKET_REAL_CODE_REGRESSION)
        self.assertEqual(res["alert_priority"], "P1_HIGH")
        self.assertEqual(res["regression_block_count"], 1)
        self.assertEqual(res["env_block_count"], 1)
        self.assertTrue(any("status -6" in line for line in res["offending_lines"]))

    def test_classify_cereshare_oom_137_as_env(self) -> None:
        log = (
            "share_charge: /dev/shm/cere-host/x (47.7 GiB): no_room\n"
            "native_dev test: failed: suite model_p8: the dev-loop share's pre-publish load in cereshare.slice exited 137\n"
        )
        res = cnt.classify_nightly_item(
            item_kind="suite",
            item={"suite": "model_p8", "verdict": "fail", "rc": 1},
            log_text=log,
        )
        self.assertEqual(res["bucket"], cnt.BUCKET_ENV_OR_LOCK_REFUSED)
        self.assertEqual(res["sub_cause"], "cereshare_oom_kill_137")
        self.assertEqual(res["alert_priority"], "SUPPRESSED_ENV_NOISE")

    def test_classify_unittest_block_with_docstring_before_divider(self) -> None:
        log = (
            "======================================================================\n"
            "FAIL: test_cold_l2_time (test_kernels_k13w_nvfp4.MoeW4a16.test_cold_l2_time) (m=1)\n"
            "Report-only (no verdict): cold-L2 us and GB/s of one block call.\n"
            "----------------------------------------------------------------------\n"
            "Traceback (most recent call last):\n"
            "  File \"oracle.py\", line 152, in call\n"
            "    raise OracleError(f\"{name} returned status {rc}\")\n"
            "oracle.OracleError: cere_ktest_moe_w4a16 returned status -3\n"
        )
        res = cnt.classify_nightly_item(
            item_kind="suite",
            item={"suite": "kernels_k13w", "verdict": "fail", "rc": 1, "failures": 1, "errors": 0},
            log_text=log,
        )
        self.assertEqual(res["bucket"], cnt.BUCKET_ENV_OR_LOCK_REFUSED)
        self.assertEqual(res["sub_cause"], "cere_err_capacity_status_m3")
        self.assertTrue(any("returned status -3" in l for l in res["offending_lines"]))

    def test_cere_math_proofs_hook_ready_pending_m1_and_exec(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            r1 = cnt.check_cere_math_proofs(root)
            self.assertEqual(r1["status"], "ready_pending_m1")
            self.assertFalse(r1["exists"])

            (root / "crates" / "cere-math").mkdir(parents=True)
            cmds = []

            def fake_exec(cmd, timeout_s):
                cmds.append(cmd)
                return {"ok": True, "returncode": 0, "stdout": "verified 12 proofs", "stderr": ""}

            r2 = cnt.check_cere_math_proofs(root, executor=fake_exec)
            self.assertEqual(r2["status"], "verified")
            self.assertTrue(r2["exists"])
            self.assertEqual(cmds[0][-2:], ["proof", "verify"])


if __name__ == "__main__":
    unittest.main()
