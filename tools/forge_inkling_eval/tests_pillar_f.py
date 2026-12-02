"""Unit tests for Pillar F (#46 VRAM coordinator, #47 evo preemption, #48 North-Star economics, #50 trace waterfall)."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import fleet_governor as fg  # noqa: E402


class PillarFTests(unittest.TestCase):
    def test_46_gpu0_vram_coordinator_pressure_tiers(self) -> None:
        # 96 GB total, 32 GB used -> 64 GB free -> 52 GB usable -> low pressure
        low = fg.plan_gpu0_vram_allocation(32768, 97887)
        self.assertEqual(low["pressure_level"], "low")
        self.assertTrue(low["allow_weightlab_train"])
        self.assertEqual(low["recommended_micro_batch"], 8)

        # Near full -> defer WeightLab so cered never OOMs!
        tight = fg.plan_gpu0_vram_allocation(88000, 97887)
        self.assertEqual(tight["pressure_level"], "defer")
        self.assertFalse(tight["allow_weightlab_train"])

    def test_47_evo_preemptible_daytime_guard(self) -> None:
        # Inside 07:25Z..09:55Z blackout -> MUST refuse
        blackout = fg.evaluate_evo_preemptible_window(datetime(2026, 12, 2, 8, 15, tzinfo=timezone.utc))
        self.assertFalse(blackout["allowed"])
        self.assertEqual(blackout["action"], "defer_judge_blackout")

        # Outside blackout but lock contended -> graceful <2s preempt
        preempt = fg.evaluate_evo_preemptible_window(datetime(2026, 12, 2, 16, 0, tzinfo=timezone.utc), lock_contended=True)
        self.assertFalse(preempt["allowed"])
        self.assertEqual(preempt["action"], "preempt_graceful_stop")
        self.assertLessEqual(preempt["graceful_stop_budget_s"], 2)

        # Outside blackout & uncontended -> allowed
        ok = fg.evaluate_evo_preemptible_window(datetime(2026, 12, 2, 16, 0, tzinfo=timezone.utc))
        self.assertTrue(ok["allowed"])

    def test_48_north_star_economics_live(self) -> None:
        econ = fg.compute_north_star_economics()
        self.assertEqual(econ["schema"], "axon.fleet.north-star-economics/1")
        self.assertGreaterEqual(econ["total_eval_calls"], 1)
        self.assertGreater(econ["local_kwh"], 0.0)

    def test_50_trace_headers_and_waterfall(self) -> None:
        hdrs = fg.make_trace_headers(trace_id="axon-test123", parent_span="micode-turn-1")
        self.assertEqual(hdrs["X-Axon-Trace-Id"], "axon-test123")
        with tempfile.TemporaryDirectory() as td:
            log = Path(td) / "spans.jsonl"
            log.write_text(
                "\n".join(
                    [
                        json.dumps({"trace_id": "axon-test123", "component": "loopgate", "stage": "route", "duration_ms": 1.2, "tokens": 0, "status": "ok"}),
                        json.dumps({"trace_id": "axon-test123", "component": "cere", "stage": "wave_infer_gpu0", "duration_ms": 840.5, "tokens": 620, "status": "ok"}),
                        json.dumps({"trace_id": "axon-test123", "component": "axon_vm", "stage": "warm_restore", "duration_ms": 14.3, "tokens": 0, "status": "ok"}),
                    ]
                )
                + "\n",
                encoding="utf-8",
            )
            wf = fg.render_trace_waterfall("axon-test123", span_log=log)
            self.assertEqual(wf["span_count"], 3)
            self.assertAlmostEqual(wf["total_ms"], 856.0, places=1)
            self.assertEqual(wf["total_tokens"], 620)
            self.assertIn("axon-test123", wf["ascii"])


if __name__ == "__main__":
    unittest.main()
