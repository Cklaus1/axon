#!/usr/bin/env python3
"""Live wiring tests for DualGpuThompsonRouter + LocalShareAutoPromoter (#417/#418/#427)."""
from __future__ import annotations

import json
import sys
import tempfile
import threading
import unittest
import urllib.request
from http.server import HTTPServer
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import fusen_router as fr  # noqa: E402
from fusen_wave5_routing import DualGpuThompsonRouter, LocalShareAutoPromoter  # noqa: E402


def _engine(td: str) -> fr.FusenRouterEngine:
    return fr.FusenRouterEngine(
        loopgate_url="http://127.0.0.1:1",
        routing_log=Path(td) / "route.jsonl",
        memo_db=Path(td) / "memo.sqlite",
    )


def _body(prompt: str, pad: int = 0) -> dict:
    return {"messages": [{"role": "user", "content": prompt + ("x" * pad)}]}


class TestDualGpuThompsonRouter(unittest.TestCase):
    def test_cold_start_explores_both_arms(self) -> None:
        r = DualGpuThompsonRouter()
        # Untried arms are explored regardless of the complexity preference.
        gpus = {r.choose({"complexity": c})["gpu"] for c in ("fast_edit_verify", "heavy_reasoning") for _ in range(20)}
        self.assertEqual(gpus, {"gpu0_inkling", "gpu1_qwen"})

    def test_cold_start_complexity_split(self) -> None:
        r = DualGpuThompsonRouter(epsilon=0.0)
        d = r.choose({"complexity": "fast_edit_verify"})
        self.assertEqual(d["gpu"], "gpu0_inkling")
        self.assertEqual(d["reason"], "thompson")
        d = r.choose({"complexity": "multi_file_synthesis"})
        self.assertEqual(d["gpu"], "gpu1_qwen")

    def test_record_outcome_updates_posterior_only_when_verified(self) -> None:
        r = DualGpuThompsonRouter()
        before = r.arms["gpu0_inkling"].alpha
        res = r.record_outcome("gpu0_inkling", verified=True, success=True)
        self.assertTrue(res["updated"])
        self.assertEqual(r.arms["gpu0_inkling"].alpha, before + 1.0)
        res = r.record_outcome("gpu0_inkling", verified=False, success=True)
        self.assertFalse(res["updated"])
        self.assertEqual(r.arms["gpu0_inkling"].alpha, before + 1.0)

    def test_record_outcome_loss_increments_beta(self) -> None:
        r = DualGpuThompsonRouter()
        r.record_outcome("gpu1_qwen", verified=True, success=False)
        self.assertEqual(r.arms["gpu1_qwen"].losses, 1)
        self.assertLess(r.arms["gpu1_qwen"].mean, 0.5)

    def test_record_outcome_unknown_gpu_raises(self) -> None:
        r = DualGpuThompsonRouter()
        with self.assertRaises(KeyError):
            r.record_outcome("gpu9", verified=True, success=True)

    def test_posterior_bias_drives_exploits(self) -> None:
        r = DualGpuThompsonRouter(epsilon=0.0)
        for _ in range(30):
            r.record_outcome("gpu0_inkling", verified=True, success=True)
        for _ in range(30):
            r.record_outcome("gpu1_qwen", verified=True, success=False)
        picks = [r.choose({"complexity": "fast_edit_verify"})["gpu"] for _ in range(20)]
        self.assertGreater(picks.count("gpu0_inkling"), 18)

    def test_complexity_split_cold_start_overrides_posterior(self) -> None:
        r = DualGpuThompsonRouter(epsilon=0.0)
        for _ in range(30):
            r.record_outcome("gpu0_inkling", verified=True, success=True)
        for _ in range(30):
            r.record_outcome("gpu1_qwen", verified=True, success=False)
        d = r.choose({"complexity": "heavy_reasoning"})
        self.assertEqual(d["gpu"], "gpu1_qwen")
        self.assertEqual(d["reason"], "complexity_split_cold_start")


class TestLocalShareAutoPromoter(unittest.TestCase):
    def test_no_move_without_min_samples(self) -> None:
        p = LocalShareAutoPromoter()
        for _ in range(10):
            p.record(True, verified=True)
        d = p.evaluate()
        self.assertFalse(d["promoted"])
        self.assertEqual(p.step, 0)

    def test_promotion_on_high_agreement(self) -> None:
        p = LocalShareAutoPromoter()
        for _ in range(25):
            p.record(True, verified=True)
        d = p.evaluate()
        self.assertTrue(d["promoted"])
        self.assertEqual(p.step, 3)
        self.assertEqual(p.local_share(), 0.90)

    def test_demotion_on_low_agreement(self) -> None:
        p = LocalShareAutoPromoter()
        for _ in range(25):
            p.record(True, verified=True)
        p.evaluate()
        for _ in range(25):
            p.record(False, verified=True)
        d = p.evaluate()
        self.assertTrue(d["demoted"])
        self.assertEqual(p.step, 0)
        self.assertEqual(p.local_share(), 0.50)

    def test_unverified_records_ignored(self) -> None:
        p = LocalShareAutoPromoter()
        res = p.record(True, verified=False)
        self.assertFalse(res["recorded"])
        self.assertEqual(p.total, 0)


class TestRouterLiveWiring(unittest.TestCase):
    def test_engine_has_router_and_promoter_and_flag(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            eng = _engine(td)
            self.assertTrue(eng.thompson_enabled)
            self.assertIsInstance(eng.thompson_router, DualGpuThompsonRouter)
            self.assertIsInstance(eng.local_promoter, LocalShareAutoPromoter)
            self.assertIn("thompson_gpu0_picks", eng.stats)
            self.assertIn("thompson_gpu1_picks", eng.stats)

    def test_flag_disabled_via_env(self) -> None:
        with tempfile.TemporaryDirectory() as td, mock.patch.dict("os.environ", {"FUSEN_THOMPSON_ENABLED": "0"}):
            eng = _engine(td)
            self.assertFalse(eng.thompson_enabled)
            self.assertIsNone(eng.thompson_router)

    def test_select_target_uses_thompson_and_counts_picks(self) -> None:
        refactor = "Refactor this function to use iterators"
        with tempfile.TemporaryDirectory() as td, mock.patch.object(fr, "_load_gemini_api_key", return_value=""):
            eng = _engine(td)
            seen = set()
            for _ in range(30):
                p = eng.select_target("claude-fusen", _body(refactor, 1000), refactor)
                seen.add(p["upstream"])
                self.assertIn(p["tier"], ("tier_1_inkling_gpu0", "tier_2_qwen_local"))
            # Cold start explores both arms; the small-turn preference is GPU 0.
            self.assertIn("gpu0_inkling", seen)
            self.assertEqual(
                eng.stats["thompson_gpu0_picks"] + eng.stats["thompson_gpu1_picks"], 30
            )

    def test_cold_start_guarantees_preserved(self) -> None:
        ops = "Write a short git commit message for these test logs"
        with tempfile.TemporaryDirectory() as td, mock.patch.object(fr, "_load_gemini_api_key", return_value=""):
            eng = _engine(td)
            p = eng.select_target("claude-fusen", _body(ops, 80_000), ops)
            self.assertEqual(p["upstream"], "gpu0_inkling")
            self.assertEqual(p["fallback_model"], "claude-qwen")
            p = eng.select_target("claude-fusen", _body(ops, 300_000), ops)
            self.assertEqual(p["upstream"], "loopgate_qwen")
            self.assertEqual(p["tier"], "tier_2_qwen_local")

    def test_outcome_endpoint_updates_thompson_and_promoter(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            eng = _engine(td)
            base_qwen = eng.qwen_max_chars
            code, res = eng.handle_fusen_outcome(
                {"arm": "gpu0_inkling", "success": True, "verified": True}
            )
            self.assertEqual(code, 200)
            self.assertTrue(res["thompson_update"]["updated"])
            self.assertEqual(eng.stats["thompson_gpu0_picks"], 1)
            code, res = eng.handle_fusen_outcome(
                {"arm": "gpu1_qwen", "success": True, "verified": True,
                 "shadow_agreement": 1.0, "samples": 25}
            )
            self.assertEqual(code, 200)
            self.assertTrue(res["promoter"]["decision"]["promoted"])
            self.assertEqual(eng.local_promoter.step, 3)
            self.assertGreater(eng.qwen_max_chars, base_qwen)

    def test_outcome_endpoint_rejects_bad_arm(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            eng = _engine(td)
            code, res = eng.handle_fusen_outcome({"arm": "gpu7", "success": True, "verified": True})
            self.assertEqual(code, 400)
            self.assertFalse(res["ok"])

    def test_outcome_endpoint_503_when_disabled(self) -> None:
        with tempfile.TemporaryDirectory() as td, mock.patch.dict("os.environ", {"FUSEN_THOMPSON_ENABLED": "0"}):
            eng = _engine(td)
            code, res = eng.handle_fusen_outcome({"arm": "gpu0_inkling", "success": True, "verified": True})
            self.assertEqual(code, 503)
            self.assertFalse(res["ok"])

    def test_stats_endpoint_exposes_both_snapshots(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            eng = _engine(td)
            eng.handle_fusen_outcome({"arm": "gpu0_inkling", "success": True, "verified": True})
            eng.handle_fusen_outcome(
                {"arm": "gpu1_qwen", "success": True, "verified": True,
                 "shadow_agreement": 1.0, "samples": 25}
            )
            srv = HTTPServer(("127.0.0.1", 0), fr.make_handler(eng))
            port = srv.server_address[1]
            threading.Thread(target=srv.serve_forever, daemon=True).start()
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/fusen/stats") as r:
                    d = json.loads(r.read())
                self.assertIn("thompson", d)
                self.assertTrue(d["thompson"]["enabled"])
                self.assertIn("arms", d["thompson"]["snapshot"])
                self.assertEqual(d["local_promoter"]["current_target_local_share"], 0.90)
                self.assertEqual(d["local_promoter"]["tier_index"], 3)
                self.assertIsNotNone(d["local_promoter"]["last_decision"])
                req = urllib.request.Request(
                    f"http://127.0.0.1:{port}/v1/fusen/outcome",
                    data=json.dumps({"arm": "gpu1_qwen", "success": False, "verified": True}).encode(),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(req) as r:
                    od = json.loads(r.read())
                self.assertTrue(od["ok"])
                self.assertFalse(od["thompson_update"]["win"])
            finally:
                srv.shutdown()
                srv.server_close()


if __name__ == "__main__":
    unittest.main(verbosity=2)
