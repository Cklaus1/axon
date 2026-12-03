#!/usr/bin/env python3
"""Tests for Wave 5 Pillars B (#417-#430), E (#465-#474), G (#493-#500)."""

from __future__ import annotations

import json
import os
import random
import subprocess
import sys
import tempfile
import time
import unittest
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import fleet_wave5_ops as G  # noqa: E402
import fusen_wave5_routing as B  # noqa: E402
import weightlab_wave5_rsi as E  # noqa: E402


def utc(h: int, m: int = 0, day: int = 1) -> datetime:
    return datetime(2026, 5, day, h, m, tzinfo=timezone.utc)


# ── Pillar B ────────────────────────────────────────────────────────────────


class TestThompsonRouter(unittest.TestCase):
    def test_classify_fast_vs_synth(self):
        r = B.DualGpuThompsonRouter()
        self.assertEqual(r.classify_task({"files_touched": 1, "title": "verify lint"}), B.COMPLEXITY_FAST)
        self.assertEqual(r.classify_task({"files_touched": 4}), B.COMPLEXITY_SYNTH)
        self.assertEqual(r.classify_task({"title": "scaffold new module"}), B.COMPLEXITY_SYNTH)
        self.assertEqual(r.classify_task({"files_touched": 1, "title": "think hard"}), B.COMPLEXITY_HEAVY)
        self.assertEqual(r.classify_task({"complexity": B.COMPLEXITY_HEAVY, "files_touched": 9}),
                         B.COMPLEXITY_HEAVY)

    def test_cold_start_follows_complexity_split(self):
        r = B.DualGpuThompsonRouter(rng=random.Random(3), epsilon=0.0)
        self.assertEqual(r.choose({"files_touched": 1, "title": "verify"})["gpu"], B.GPU0)
        self.assertEqual(r.choose({"files_touched": 5})["gpu"], B.GPU1)

    def test_only_verified_outcomes_update(self):
        r = B.DualGpuThompsonRouter()
        res = r.record_outcome(B.GPU0, verified=False, success=True)
        self.assertFalse(res["updated"])
        self.assertFalse(r.record_outcome(B.GPU0, verified=None, success=True)["updated"])
        self.assertEqual(r.arms[B.GPU0].alpha, 1.0)
        self.assertEqual(r.arms[B.GPU0].ignored, 2)
        self.assertTrue(r.record_outcome(B.GPU0, verified=True, success=True)["updated"])
        self.assertEqual(r.arms[B.GPU0].alpha, 2.0)
        r.record_outcome(B.GPU0, verified=True, success=False)
        self.assertEqual(r.arms[B.GPU0].beta, 2.0)

    def test_unknown_gpu_and_bad_args(self):
        r = B.DualGpuThompsonRouter()
        with self.assertRaises(KeyError):
            r.record_outcome("gpu9", verified=True, success=True)
        with self.assertRaises(ValueError):
            B.DualGpuThompsonRouter(epsilon=2.0)
        with self.assertRaises(ValueError):
            B.DualGpuThompsonRouter(prior_alpha=0)

    def test_thompson_converges_to_better_arm(self):
        rng = random.Random(42)
        r = B.DualGpuThompsonRouter(rng=rng, epsilon=0.0, min_pulls=0)
        p = {B.GPU0: 0.9, B.GPU1: 0.2}
        for i in range(300):
            pick = r.choose({"id": i, "complexity": B.COMPLEXITY_HEAVY})
            r.record_outcome(pick["gpu"], True, rng.random() < p[pick["gpu"]])
        self.assertGreater(r.arms[B.GPU0].pulls, 2 * r.arms[B.GPU1].pulls)
        self.assertGreater(r.arms[B.GPU0].mean, r.arms[B.GPU1].mean)
        snap = r.regret_snapshot()
        self.assertEqual(snap["best_mean"], round(r.arms[B.GPU0].mean, 6))


class TestEscalatorAndGuard(unittest.TestCase):
    def test_escalator(self):
        e = B.SpeculativeLocalEscalator(local_confidence_floor=0.7, max_local_speculations=2)
        self.assertEqual(e.attempt(0.9)["action"], "accept_local")
        low = e.attempt(0.5)
        self.assertEqual((low["action"], low["reason"]), ("escalate_cloud", "confidence_below_floor"))
        ex = e.attempt(0.95, attempts=2)
        self.assertEqual(ex["reason"], "attempts_exhausted")
        s = e.summary()
        self.assertEqual((s["local_accepted"], s["cloud_calls"]), (1, 2))
        self.assertAlmostEqual(s["cost_usd"], 0.008)
        with self.assertRaises(ValueError):
            B.SpeculativeLocalEscalator(local_confidence_floor=1.5)

    def test_compaction_threshold_48k(self):
        self.assertEqual(B.CONTEXT_COMPACT_TOKEN_THRESHOLD, 48_000)
        g = B.ContextCompactionGuard()
        small = g.plan([{"tokens": 1000}] * 10)
        self.assertFalse(small["needed"])
        self.assertEqual(small["saved"], 0)
        edge = g.plan([{"tokens": g.budget()["usable"]}])
        self.assertFalse(edge["needed"])

    def test_compaction_plan_fits_and_keeps_recent(self):
        g = B.ContextCompactionGuard()
        turns = [{"tokens": 9000} for _ in range(8)]  # 72k
        plan = g.plan(turns)
        self.assertTrue(plan["needed"])
        self.assertLessEqual(plan["projected_tokens"], plan["usable"] + plan["summary_tokens"] * 0)
        self.assertIn(7, plan["keep"])
        self.assertEqual(sorted(plan["keep"] + plan["compact"]), list(range(8)))
        self.assertEqual(g.compactions, 1)

    def test_compaction_oversized_recent_tail_still_fits(self):
        g = B.ContextCompactionGuard(threshold=10_000, reserve_tokens=1_000, keep_recent_turns=3)
        plan = g.plan([{"tokens": 8000}, {"tokens": 8000}, {"tokens": 8000}])
        self.assertEqual(plan["keep"], [2])  # newest turn always retained
        with self.assertRaises(ValueError):
            B.ContextCompactionGuard(threshold=100, reserve_tokens=100)


class TestCache(unittest.TestCase):
    def test_exact_and_normalized_hit(self):
        c = B.SemanticResponseCache()
        c.put("Fix the  Bug!", "A")
        self.assertEqual(c.get("Fix the  Bug!"), "A")
        self.assertEqual(c.get("  fix THE bug "), "A")
        self.assertIsNone(c.get("fix the other bug"))
        st = c.stats()
        self.assertEqual((st["hits"], st["misses"]), (2, 1))
        self.assertAlmostEqual(st["hit_rate"], 0.6667, places=3)

    def test_ttl_expiry(self):
        now = [100.0]
        c = B.SemanticResponseCache(ttl_seconds=10, clock=lambda: now[0])
        c.put("q", 1)
        now[0] = 110.0
        self.assertEqual(c.get("q"), 1)
        now[0] = 110.5 + 10
        self.assertIsNone(c.get("q"))
        self.assertEqual(c.stats()["expirations"], 1)
        self.assertEqual(c.stats()["size"], 0)

    def test_lru_eviction(self):
        c = B.SemanticResponseCache(max_entries=2)
        c.put("a", 1)
        c.put("b", 2)
        c.get("a")  # a becomes most recent
        c.put("c", 3)
        self.assertIsNone(c.get("b"))
        self.assertEqual(c.get("a"), 1)
        self.assertEqual(c.get("c"), 3)
        self.assertEqual(c.stats()["evictions"], 1)
        c.clear()
        self.assertEqual(c.stats()["size"], 0)

    def test_cache_bad_args(self):
        with self.assertRaises(ValueError):
            B.SemanticResponseCache(max_entries=0)
        with self.assertRaises(ValueError):
            B.SemanticResponseCache(ttl_seconds=0)


class TestLedger(unittest.TestCase):
    def test_per_solved_metrics(self):
        led = B.ParetoCostEnergyLedger()
        led.record("local", 0.0, 400.0, True, tokens=2000)
        led.record("local", 0.0, 600.0, False, tokens=1000)
        led.record("cloud", 0.50, 100.0, True, tokens=500)
        loc = led.aggregate("local")
        self.assertEqual(loc["solved"], 1)
        self.assertEqual(loc["joules_per_solved_task"], 1000.0)
        self.assertEqual(loc["usd_per_solved_task"], 0.0)
        self.assertEqual(loc["solve_rate"], 0.5)
        self.assertEqual(loc["tokens_per_joule"], 3.0)
        self.assertEqual(led.aggregate()["tasks"], 3)

    def test_no_solved_gives_none_and_validation(self):
        led = B.ParetoCostEnergyLedger()
        led.record("x", 1.0, 1.0, False)
        self.assertIsNone(led.aggregate("x")["usd_per_solved_task"])
        with self.assertRaises(ValueError):
            led.record("x", -1, 0, True)

    def test_frontier_marks_dominated(self):
        led = B.ParetoCostEnergyLedger()
        led.record("cheap_efficient", 0.1, 100.0, True)
        led.record("pricey_hungry", 0.9, 900.0, True)
        led.record("pricey_efficient", 0.9, 50.0, True)
        f = led.pareto_frontier()
        self.assertEqual([p["track"] for p in f["frontier"]], ["cheap_efficient", "pricey_efficient"])
        self.assertEqual([p["track"] for p in f["dominated"]], ["pricey_hungry"])


class TestSpinBreaker(unittest.TestCase):
    def test_trips_only_after_more_than_15(self):
        cb = B.SessionSpinCircuitBreaker()
        for _ in range(15):
            r = cb.observe("read")
        self.assertFalse(r["alert"])
        self.assertEqual(cb.state, "closed")
        r = cb.observe("grep")
        self.assertTrue(r["tripped_now"])
        self.assertEqual(cb.state, "tripped")
        self.assertEqual(cb.trips, 1)
        r = cb.observe("glob")
        self.assertFalse(r["tripped_now"])
        self.assertTrue(r["alert"])
        self.assertEqual(cb.trips, 1)

    def test_mutation_resets_streak(self):
        cb = B.SessionSpinCircuitBreaker()
        for _ in range(10):
            cb.observe("read")
        cb.observe("edit")
        self.assertEqual(cb.readonly_streak, 0)
        for _ in range(15):
            cb.observe("read")
        self.assertEqual(cb.state, "closed")

    def test_recovers_after_write(self):
        cb = B.SessionSpinCircuitBreaker(limit=2)
        for _ in range(3):
            cb.observe("read", session_id="s1")
        self.assertEqual(cb.state, "tripped")
        self.assertEqual(cb.snapshot()["events"][0]["session_id"], "s1")
        cb.observe("write")
        self.assertEqual(cb.state, "closed")
        cb.reset()
        self.assertEqual(cb.readonly_streak, 0)
        with self.assertRaises(ValueError):
            B.SessionSpinCircuitBreaker(limit=0)


class TestQos(unittest.TestCase):
    def test_interactive_before_background(self):
        s = B.QosLaneScheduler()
        s.submit("bg1", "background")
        s.submit("d1", "default")
        s.submit("i1", "interactive")
        s.submit("i2", "interactive")
        self.assertEqual(s.depth(), {"interactive": 2, "default": 1, "background": 1})
        self.assertEqual(s.drain(), ["i1", "i2", "d1", "bg1"])
        self.assertIsNone(s.next())

    def test_background_not_starved_forever(self):
        s = B.QosLaneScheduler(background_starvation_turns=3)
        s.submit("bg", "background")
        for i in range(4):
            s.submit(f"i{i}", "interactive")
        first = s.next()
        self.assertEqual((first["job_id"], first["promoted"]), ("bg", True))

    def test_unknown_lane(self):
        with self.assertRaises(KeyError):
            B.QosLaneScheduler().submit("x", "turbo")
        with self.assertRaises(ValueError):
            B.QosLaneScheduler(background_starvation_turns=0)


class TestUncertaintySampler(unittest.TestCase):
    def test_band_is_exclusive(self):
        u = B.UncertaintyShadowSampler()
        self.assertFalse(u.in_band(0.35))
        self.assertFalse(u.in_band(0.75))
        self.assertTrue(u.in_band(0.36))
        self.assertTrue(u.in_band(0.74))
        self.assertFalse(u.observe(0.1)["sampled"])
        self.assertFalse(u.observe(0.99)["sampled"])
        self.assertTrue(u.observe(0.5, task_id="t")["sampled"])

    def test_label_and_summary(self):
        u = B.UncertaintyShadowSampler()
        u.observe(0.5, "a")
        u.observe(0.6, "b")
        self.assertEqual(u.label("a", True), 1)
        self.assertEqual(u.label("a", False), 0)  # already labeled
        u.label("b", False)
        s = u.summary()
        self.assertEqual((s["sampled"], s["labeled"], s["agreement_rate"]), (2, 2, 0.5))
        self.assertIsNone(B.UncertaintyShadowSampler().summary()["agreement_rate"])

    def test_buffer_bounded(self):
        u = B.UncertaintyShadowSampler(max_samples=3)
        for i in range(5):
            u.observe(0.5, f"t{i}")
        self.assertEqual(len(u.samples), 3)
        self.assertEqual(u.dropped, 2)
        self.assertEqual(u.samples[0]["task_id"], "t2")
        with self.assertRaises(ValueError):
            B.UncertaintyShadowSampler(low=0.8, high=0.2)


class TestLocalShareAutoPromoter(unittest.TestCase):
    def _feed(self, p, agree, total):
        for i in range(total):
            p.record(i < agree)

    def test_no_move_below_min_samples(self):
        p = B.LocalShareAutoPromoter(min_shadow_samples=20)
        self._feed(p, 10, 10)
        self.assertFalse(p.evaluate()["promoted"])
        self.assertEqual(p.step, 0)

    def test_steps_at_70_80_90(self):
        p = B.LocalShareAutoPromoter(min_shadow_samples=10)
        self._feed(p, 7, 10)
        self.assertEqual(p.evaluate()["to"], 1)
        self.assertEqual(p.local_share(), B.LOCAL_SHARE_LADDER[1])
        p2 = B.LocalShareAutoPromoter(min_shadow_samples=10)
        self._feed(p2, 8, 10)
        self.assertEqual(p2.evaluate()["to"], 2)
        p3 = B.LocalShareAutoPromoter(min_shadow_samples=10)
        self._feed(p3, 9, 10)
        self.assertEqual(p3.evaluate()["to"], 3)
        p4 = B.LocalShareAutoPromoter(min_shadow_samples=10)
        self._feed(p4, 69, 100)
        self.assertEqual(p4.evaluate()["step"], 0)

    def test_demotes_when_agreement_falls(self):
        p = B.LocalShareAutoPromoter(min_shadow_samples=10)
        self._feed(p, 10, 10)
        p.evaluate()
        self.assertEqual(p.step, 3)
        self._feed(p, 0, 30)  # agreement 10/40 = 25%
        res = p.evaluate()
        self.assertTrue(res["demoted"])
        self.assertEqual(p.step, 0)
        self.assertEqual(len(p.history), 2)

    def test_unverified_ignored_and_bad_config(self):
        p = B.LocalShareAutoPromoter()
        self.assertFalse(p.record(True, verified=False)["recorded"])
        self.assertEqual(p.total, 0)
        with self.assertRaises(ValueError):
            B.LocalShareAutoPromoter(steps=[])
        with self.assertRaises(ValueError):
            B.LocalShareAutoPromoter(ladder=(0.5, 0.6))


class TestUdsSpec(unittest.TestCase):
    def test_zero_copy_threshold(self):
        u = B.UdsZeroCopyTransportSpec()
        small = u.send("route", b"x" * 100)
        big = u.send("token_stream", b"y" * 4096)
        self.assertFalse(small["frame"]["zero_copy"])
        self.assertTrue(big["frame"]["zero_copy"])
        self.assertEqual(big["wire_bytes"], 4096 + 24)
        st = u.stats()
        self.assertEqual((st["tx_frames"], st["zero_copy_frames"], st["zero_copy_ratio"]), (2, 1, 0.5))

    def test_header_roundtrip(self):
        u = B.UdsZeroCopyTransportSpec()
        frame = u.build_frame("telemetry", b"hello world", seq=7)
        raw = u.encode_header(frame)
        self.assertEqual(len(raw), 24)
        self.assertEqual(raw[:4], b"AXUD")
        hdr = u.decode_header(raw)
        self.assertEqual((hdr["kind"], hdr["seq"], hdr["length"]), ("telemetry", 7, 11))
        self.assertFalse(hdr["fd_passing"])
        big = u.decode_header(u.encode_header(u.build_frame("route", bytes(5000))))
        self.assertTrue(big["fd_passing"])
        with self.assertRaises(ValueError):
            u.decode_header(b"BAD!" + raw[4:])
        with self.assertRaises(ValueError):
            u.decode_header(raw[:10])

    def test_backpressure_and_complete(self):
        u = B.UdsZeroCopyTransportSpec(max_inflight=2)
        self.assertTrue(u.send("route", b"a")["ok"])
        self.assertTrue(u.send("route", b"b")["ok"])
        res = u.send("route", b"c")
        self.assertEqual((res["ok"], res["reason"]), (False, "backpressure"))
        u.complete()
        self.assertTrue(u.send("route", b"c")["ok"])
        self.assertEqual(u.stats()["rejections"], {"backpressure": 1})

    def test_rejects_bad_frames(self):
        u = B.UdsZeroCopyTransportSpec()
        with self.assertRaises(KeyError):
            u.build_frame("bogus", b"")
        with self.assertRaises(ValueError):
            u.build_frame("route", bytes(B.UdsZeroCopyTransportSpec.MAX_FRAME_BYTES + 1))
        with self.assertRaises(ValueError):
            u.build_frame("route", b"", seq=-1)
        self.assertEqual(u.stats()["rejections"], {"frame_too_large": 1})
        with self.assertRaises(ValueError):
            B.UdsZeroCopyTransportSpec(max_inflight=0)


class TestEvoOffPeak(unittest.TestCase):
    def setUp(self):
        self.s = B.EvoOffPeakScheduler()

    def test_blackout_boundaries(self):
        self.assertFalse(self.s.in_blackout(utc(6, 59)))
        self.assertTrue(self.s.in_blackout(utc(7, 0)))
        self.assertTrue(self.s.in_blackout(utc(9, 59)))
        self.assertFalse(self.s.in_blackout(utc(10, 0)))

    def test_timezone_normalized_to_utc(self):
        from datetime import timedelta
        tz = timezone(timedelta(hours=2))
        self.assertTrue(self.s.in_blackout(datetime(2026, 5, 1, 10, 0, tzinfo=tz)))  # 08:00Z
        self.assertTrue(self.s.in_blackout(datetime(2026, 5, 1, 8, 0)))  # naive == UTC

    def test_defers_during_blackout(self):
        res = self.s.schedule({"id": "j"}, utc(8, 30))
        self.assertFalse(res["allowed"])
        self.assertEqual(res["action"], "defer_judge_blackout")
        self.assertEqual(res["minutes_until_window_end"], 90)

    def test_refuses_job_that_would_cross_blackout(self):
        res = self.s.schedule({"est_minutes": 120}, utc(5, 30))
        self.assertEqual(res["action"], "defer_would_cross_blackout")
        self.assertTrue(self.s.schedule({"est_minutes": 60}, utc(5, 30))["allowed"])
        self.assertEqual(self.s.minutes_until_next_blackout(utc(12, 0)), 19 * 60)

    def test_load_gpu_and_cap_gates(self):
        self.assertEqual(self.s.schedule({}, utc(12), host_load=0.95)["action"], "defer_host_loaded")
        self.assertEqual(self.s.schedule({}, utc(12), gpu_busy=True)["action"], "defer_gpu_busy")
        self.assertEqual(self.s.schedule({"est_minutes": 999}, utc(10, 30))["action"],
                         "refuse_over_runtime_cap")
        ok = self.s.schedule({"id": "j", "est_minutes": 30}, utc(12))
        self.assertTrue(ok["allowed"])
        self.assertEqual(ok["job_id"], "j")

    def test_wrapping_window_and_degenerate(self):
        from datetime import time as dtime
        w = B.EvoOffPeakScheduler(dtime(23, 0), dtime(1, 0))
        self.assertTrue(w.in_blackout(utc(23, 30)))
        self.assertTrue(w.in_blackout(utc(0, 30)))
        self.assertFalse(w.in_blackout(utc(12)))
        self.assertEqual(w.minutes_until_window_end(utc(23, 30)), 90)
        with self.assertRaises(ValueError):
            B.EvoOffPeakScheduler(dtime(7), dtime(7))


class TestPillarBSelfTest(unittest.TestCase):
    def test_self_test_function(self):
        self.assertEqual(B.self_test()["self_test"], "PASS")


# ── Pillar E ────────────────────────────────────────────────────────────────


class TestLoraSweep(unittest.TestCase):
    def test_grid_is_ranks_by_targets(self):
        plan = E.LoraSweepPlanner().plan()
        self.assertEqual(len(plan), 6)
        self.assertEqual({c.rank for c in plan}, {4, 8, 16})
        self.assertEqual({c.target_set for c in plan}, {"wo_ud", "qkv+wo_ud+mlp"})
        self.assertEqual(len({c.key for c in plan}), 6)
        self.assertTrue(all(c.alpha == 2 * c.rank for c in plan))

    def test_params_scale_with_rank_and_targets(self):
        by = {c.key: c for c in E.LoraSweepPlanner().plan()}
        self.assertEqual(by["r8-wo_ud"].est_trainable_params, 2 * by["r4-wo_ud"].est_trainable_params)
        self.assertGreater(by["r4-qkv+wo_ud+mlp"].est_trainable_params, by["r4-wo_ud"].est_trainable_params)

    def test_record_best_prefers_small_within_tolerance(self):
        p = E.LoraSweepPlanner()
        self.assertIsNone(p.best())
        p.record("r16-qkv+wo_ud+mlp", 0.700)
        p.record("r4-wo_ud", 0.698)
        p.record("r8-wo_ud", 0.50)
        self.assertEqual(p.best()["key"], "r4-wo_ud")
        self.assertEqual(p.best(tolerance=0.0)["key"], "r16-qkv+wo_ud+mlp")
        self.assertEqual(p.progress(), {"total": 6, "done": 3, "remaining": 3})
        self.assertNotIn(p.next_untried().key, p.results)

    def test_record_validation(self):
        p = E.LoraSweepPlanner()
        with self.assertRaises(KeyError):
            p.record("r2-nope", 0.5)
        with self.assertRaises(ValueError):
            p.record("r4-wo_ud", 1.5)
        with self.assertRaises(ValueError):
            E.LoraSweepPlanner(ranks=[])


class TestEwcKl(unittest.TestCase):
    def test_penalty_formula(self):
        g = E.EwcKlAnchorGuard([0.0, 0.0], [2.0, 4.0], ewc_lambda=10.0)
        # 0.5 * 10 * (2*1 + 4*0.25) = 15
        self.assertAlmostEqual(g.ewc_penalty([1.0, 0.5]), 15.0)
        self.assertEqual(g.ewc_penalty([0.0, 0.0]), 0.0)

    def test_check_accepts_and_rejects(self):
        g = E.EwcKlAnchorGuard([0.0], ewc_lambda=2.0, max_ewc_penalty=0.5, max_kl=0.05)
        self.assertTrue(g.check([0.1])["ok"])
        bad = g.check([2.0])
        self.assertFalse(bad["ok"])
        self.assertIn("ewc_penalty_exceeded", bad["reasons"])
        self.assertLess(bad["shrink_scale"], 1.0)

    def test_kl_bound(self):
        g = E.EwcKlAnchorGuard([0.0], max_kl=0.05)
        same = g.check([0.0], [0.5, 0.5], [0.5, 0.5])
        self.assertTrue(same["ok"])
        self.assertAlmostEqual(same["kl"], 0.0)
        drift = g.check([0.0], [0.9, 0.1], [0.1, 0.9])
        self.assertIn("kl_bound_exceeded", drift["reasons"])
        self.assertGreater(E.EwcKlAnchorGuard.kl_divergence([0.9, 0.1], [0.1, 0.9]), 1.0)

    def test_project_satisfies_bound(self):
        g = E.EwcKlAnchorGuard([1.0, 1.0], ewc_lambda=4.0, max_ewc_penalty=0.1)
        proj = g.project([5.0, -3.0])
        self.assertLessEqual(g.ewc_penalty(proj), 0.1 + 1e-9)
        self.assertEqual(g.project([1.0, 1.0]), [1.0, 1.0])

    def test_fisher_estimate_and_validation(self):
        self.assertEqual(E.EwcKlAnchorGuard.estimate_fisher([[1, 2], [3, 4]]), [5.0, 10.0])
        with self.assertRaises(ValueError):
            E.EwcKlAnchorGuard.estimate_fisher([])
        with self.assertRaises(ValueError):
            E.EwcKlAnchorGuard([0.0], [1.0, 1.0])
        with self.assertRaises(ValueError):
            E.EwcKlAnchorGuard([0.0], [-1.0])
        with self.assertRaises(ValueError):
            E.EwcKlAnchorGuard([0.0]).ewc_penalty([0.0, 1.0])


class TestCurriculum(unittest.TestCase):
    def _buf(self, n=10):
        b = E.HardExampleCurriculumBuffer()
        for i in range(n):
            b.add(f"s{i}", failed=True, difficulty=float(i))
        b.add("easy_pass", failed=False, difficulty=99.0)
        return b

    def test_top_20_percent_of_failures(self):
        hard = self._buf(10).hard_set()
        self.assertEqual([r["session_id"] for r in hard], ["s9", "s8"])
        self.assertNotIn("easy_pass", [r["session_id"] for r in self._buf(10).failing()])

    def test_at_least_one_and_empty(self):
        b = E.HardExampleCurriculumBuffer()
        self.assertEqual(b.hard_set(), [])
        b.add("only", True, 1.0)
        self.assertEqual(len(b.hard_set()), 1)

    def test_batch_prioritizes_hard(self):
        b = self._buf(20)
        batch = b.sample_batch(6, hard_share=0.5, rng=random.Random(1))
        ids = [r["session_id"] for r in batch]
        self.assertEqual(len(ids), len(set(ids)))
        self.assertEqual(len(ids), 6)
        hard_ids = {r["session_id"] for r in b.hard_set()}
        self.assertEqual(len(hard_ids & set(ids)), 3)
        self.assertEqual(len(b.sample_batch(100)), len(b.items))

    def test_capacity_evicts_easiest_non_failure_first(self):
        b = E.HardExampleCurriculumBuffer(capacity=3)
        b.add("p", False, 5.0)
        b.add("f1", True, 1.0)
        b.add("f2", True, 2.0)
        res = b.add("f3", True, 3.0)
        self.assertEqual(res["evicted"], "p")
        self.assertEqual(b.stats()["size"], 3)

    def test_validation(self):
        with self.assertRaises(ValueError):
            E.HardExampleCurriculumBuffer(hard_fraction=0)
        with self.assertRaises(ValueError):
            E.HardExampleCurriculumBuffer().add("x", True, -1)
        with self.assertRaises(ValueError):
            self._buf().sample_batch(3, hard_share=2)


class TestWarmClient(unittest.TestCase):
    def _worker(self, log, fail_first=0):
        state = {"calls": 0}

        def transport(req):
            state["calls"] += 1
            log.append(req)
            if state["calls"] <= fail_first:
                raise TimeoutError("slow")
            if req["op"] == "step":
                return {"ok": True, "seq": req["seq"], "loss": 1.0 / len(log)}
            return {"ok": True, "seq": req["seq"]}
        return transport

    def test_lifecycle(self):
        log = []
        c = E.WarmWeightlabStepClient(self._worker(log), micro_batch=2)
        self.assertEqual(c.state, "cold")
        with self.assertRaises(E.WarmWeightlabError):
            c.step([1])
        c.warmup("inkling", "r8-wo_ud")
        self.assertEqual(c.state, "warm")
        out = c.run_epoch([1, 2, 3, 4, 5])
        self.assertEqual(out["micro_steps"], 3)
        self.assertEqual(c.steps, 3)
        self.assertIsNotNone(out["mean_loss"])
        c.checkpoint("t1")
        c.shutdown()
        self.assertEqual(c.state, "closed")
        self.assertTrue(c.shutdown()["already_closed"])
        self.assertEqual([r["op"] for r in log][:2], ["warmup", "step"])
        self.assertTrue(all(r["protocol"] == "weightlab-warm/1" for r in log))
        self.assertEqual([r["seq"] for r in log], list(range(1, len(log) + 1)))

    def test_retry_on_transport_error(self):
        log = []
        c = E.WarmWeightlabStepClient(self._worker(log, fail_first=1), max_retries=1)
        c.warmup("m", "k")
        self.assertEqual(c.state, "warm")
        c2 = E.WarmWeightlabStepClient(self._worker([], fail_first=5), max_retries=1)
        with self.assertRaises(E.WarmWeightlabError):
            c2.warmup("m", "k")

    def test_seq_mismatch_and_worker_error(self):
        c = E.WarmWeightlabStepClient(lambda r: {"ok": True, "seq": r["seq"] + 1})
        with self.assertRaises(E.WarmWeightlabError):
            c.warmup("m", "k")
        c = E.WarmWeightlabStepClient(lambda r: {"ok": False, "seq": r["seq"], "error": "oom"})
        with self.assertRaisesRegex(E.WarmWeightlabError, "oom"):
            c.warmup("m", "k")

    def test_step_validation(self):
        c = E.WarmWeightlabStepClient(lambda r: {"ok": True, "seq": r["seq"]}, micro_batch=2)
        c.warmup("m", "k")
        with self.assertRaises(ValueError):
            c.step([])
        with self.assertRaises(ValueError):
            c.step([1, 2, 3])
        with self.assertRaises(KeyError):
            c.request("explode")
        self.assertIsNone(c.mean_loss())
        with self.assertRaises(ValueError):
            E.WarmWeightlabStepClient(lambda r: r, micro_batch=0)


class TestTiesDare(unittest.TestCase):
    def test_trim_keeps_top_density(self):
        m = E.FederatedTiesDareMerger(density=0.5)
        self.assertEqual(m.trim([0.1, -5.0, 0.2, 3.0]), [0.0, -5.0, 0.0, 3.0])
        self.assertEqual(E.FederatedTiesDareMerger(density=0.01).trim([1.0, 2.0]), [0.0, 2.0])

    def test_ties_sign_consensus(self):
        m = E.FederatedTiesDareMerger(density=1.0)
        merged = m.ties_merge([[1.0, 1.0, 2.0], [3.0, -0.5, -2.0], [2.0, -0.2, 0.0]])
        # col0: all agree -> mean 2.0; col1: +1.0 vs -0.5,-0.2 -> positive mass, mean of agreeing = 1.0
        self.assertAlmostEqual(merged[0], 2.0)
        self.assertAlmostEqual(merged[1], 1.0)
        # col2: 2.0 vs -2.0 -> exact tie => 0
        self.assertEqual(merged[2], 0.0)

    def test_ties_disjoint_mean_ignores_zero(self):
        m = E.FederatedTiesDareMerger(density=0.5)
        merged = m.ties_merge([[4.0, 0.1], [0.1, 6.0]])
        self.assertEqual(merged, [4.0, 6.0])  # not diluted by trimmed zeros

    def test_weights_can_flip_sign(self):
        m = E.FederatedTiesDareMerger(density=1.0)
        self.assertGreater(m.ties_merge([[1.0], [-1.0]], weights=[3.0, 1.0])[0], 0)
        self.assertLess(m.ties_merge([[1.0], [-1.0]], weights=[1.0, 3.0])[0], 0)

    def test_dare_deterministic_and_rescaled(self):
        m = E.FederatedTiesDareMerger(density=0.5, seed=9)
        d = [[1.0] * 200, [1.0] * 200]
        a, b = m.dare_merge(d), m.dare_merge(d)
        self.assertEqual(a, b)
        dropped = m.dare([1.0] * 2000, random.Random(1))
        self.assertTrue(set(dropped) <= {0.0, 2.0})
        self.assertAlmostEqual(sum(dropped) / 2000, 1.0, delta=0.1)  # unbiased in expectation

    def test_soup_and_merge_dispatch(self):
        m = E.FederatedTiesDareMerger()
        self.assertEqual(m.soup([[1.0, 2.0], [3.0, 4.0]]), [2.0, 3.0])
        res = m.merge([[1.0, 0.0, 0.0, 0.0, 0.0]], "ties")
        self.assertEqual(res["method"], "ties")
        self.assertEqual(res["clients"], 1)
        self.assertEqual(res["nonzero"], 1)
        self.assertEqual(res["sparsity"], 0.8)
        self.assertEqual(m.merge([[1.0, 2.0]], "soup")["delta"], [1.0, 2.0])
        with self.assertRaises(KeyError):
            m.merge([[1.0]], "avg")

    def test_validation(self):
        m = E.FederatedTiesDareMerger()
        with self.assertRaises(ValueError):
            m.ties_merge([])
        with self.assertRaises(ValueError):
            m.ties_merge([[1.0], [1.0, 2.0]])
        with self.assertRaises(ValueError):
            m.ties_merge([[1.0]], weights=[0.0])
        with self.assertRaises(ValueError):
            E.FederatedTiesDareMerger(density=0)


class TestCalibration(unittest.TestCase):
    @staticmethod
    def _data(n=6000, seed=5):
        rng = random.Random(seed)
        probs = [min(0.999, max(0.001, rng.random())) for _ in range(n)]
        labels = [1 if rng.random() < E._sigmoid(0.5 * E._logit(p) - 0.3) else 0 for p in probs]
        return probs, labels

    def test_fit_reaches_ece_target(self):
        probs, labels = self._data()
        pol = E.CalibratedAbstentionPolicy()
        fit = pol.fit(probs, labels)
        self.assertGreater(fit["ece_before"], 0.05)
        self.assertLess(fit["ece_after"], E.ECE_TARGET)
        self.assertTrue(fit["meets_target"])
        self.assertTrue(pol.fitted)
        self.assertGreater(pol.temperature, 1.0)  # data was over-confident
        self.assertLess(pol.bias, 0.0)

    def test_calibrate_identity_by_default_and_monotone(self):
        pol = E.CalibratedAbstentionPolicy()
        self.assertAlmostEqual(pol.calibrate(0.7), 0.7, places=6)
        pol.temperature, pol.bias = 2.0, -0.3
        vals = [pol.calibrate(p) for p in (0.1, 0.3, 0.5, 0.7, 0.9)]
        self.assertEqual(vals, sorted(vals))

    def test_decide_and_tune_threshold(self):
        probs, labels = self._data()
        pol = E.CalibratedAbstentionPolicy()
        pol.fit(probs, labels)
        res = pol.tune_threshold(probs, labels, target_precision=0.8)
        self.assertGreaterEqual(res["precision"], 0.8)
        self.assertGreater(res["coverage"], 0.0)
        self.assertEqual(pol.decide(0.999)["action"], "answer")
        self.assertEqual(pol.decide(0.001)["action"], "abstain")

    def test_unreachable_precision_abstains_everything(self):
        pol = E.CalibratedAbstentionPolicy()
        res = pol.tune_threshold([0.9, 0.8], [0, 0], target_precision=0.9)
        self.assertEqual(res["coverage"], 0.0)
        self.assertEqual(pol.decide(0.99)["action"], "abstain")

    def test_uninformative_scores_do_not_crash(self):
        pol = E.CalibratedAbstentionPolicy()
        fit = pol.fit([0.2, 0.8, 0.2, 0.8] * 10, [1, 0, 0, 1] * 10)
        self.assertLess(fit["ece_after"], 0.05)

    def test_ece_perfect_and_validation(self):
        pol = E.CalibratedAbstentionPolicy()
        self.assertAlmostEqual(pol.ece([1.0 - 1e-9] * 4, [1, 1, 1, 1], calibrated=False), 0.0, places=6)
        with self.assertRaises(ValueError):
            pol.ece([], [])
        with self.assertRaises(ValueError):
            pol.fit([0.5], [2])
        with self.assertRaises(ValueError):
            E.CalibratedAbstentionPolicy(bins=0)


class TestMannWhitneyAutoresearch(unittest.TestCase):
    def test_u_and_p_known_separation(self):
        res = E.mann_whitney_u([1, 2, 3, 4, 5], [6, 7, 8, 9, 10])
        self.assertEqual(res["u"], 25.0)
        self.assertLess(res["p_value"], 0.02)
        same = E.mann_whitney_u([1, 2, 3, 4], [1, 2, 3, 4])
        self.assertEqual(same["u"], 8.0)
        self.assertGreater(same["p_value"], 0.9)

    def test_all_ties_and_empty(self):
        self.assertEqual(E.mann_whitney_u([1, 1, 1], [1, 1, 1])["p_value"], 1.0)
        with self.assertRaises(ValueError):
            E.mann_whitney_u([], [1])

    def test_keep_on_significant_win(self):
        ar = E.PromptPolicyAutoresearch()
        base = [0.50 + 0.01 * i for i in range(10)]
        v = ar.evaluate(base, [x + 0.2 for x in base], "p2")
        self.assertEqual((v["decision"], v["reason"]), ("keep", "significant_improvement"))
        self.assertEqual(ar.champion(), "p2")

    def test_revert_on_regression_noise_and_small_n(self):
        ar = E.PromptPolicyAutoresearch()
        base = [0.5 + 0.01 * i for i in range(10)]
        self.assertEqual(ar.evaluate(base, [x - 0.2 for x in base])["reason"], "significant_regression")
        self.assertEqual(ar.evaluate(base, list(reversed(base)))["reason"], "not_significant")
        small = ar.evaluate([0.1, 0.2], [0.9, 0.95])
        self.assertEqual((small["decision"], small["reason"]), ("revert", "insufficient_samples"))
        self.assertIsNone(ar.champion())

    def test_champion_is_largest_kept_effect(self):
        ar = E.PromptPolicyAutoresearch()
        base = [0.5 + 0.01 * i for i in range(10)]
        ar.evaluate(base, [x + 0.1 for x in base], "small")
        ar.evaluate(base, [x + 0.3 for x in base], "big")
        self.assertEqual(ar.champion(), "big")
        with self.assertRaises(ValueError):
            E.PromptPolicyAutoresearch(alpha=1.5)
        with self.assertRaises(ValueError):
            E.PromptPolicyAutoresearch(min_samples=1)


class TestPillarESelfTest(unittest.TestCase):
    def test_self_test_function(self):
        self.assertEqual(E.self_test()["self_test"], "PASS")


# ── Pillar G ────────────────────────────────────────────────────────────────


def _results(passed, tokens=1000, cost=0.0, n=5):
    return [{"passed": i < passed, "tokens": tokens, "cost_usd": cost} for i in range(n)]


class TestCanary(unittest.TestCase):
    def test_passes_clean_run(self):
        res = G.HarnessbenchUpgradeCanary().gate(_results(4))
        self.assertTrue(res["pass"])
        self.assertEqual(res["summary"]["pass_at_1"], 0.8)
        self.assertEqual(res["summary"]["tok_per_pass"], 1000.0)
        self.assertEqual(res["verdict"], "upgrade_ok")

    def test_fails_wrong_count_cost_and_floor(self):
        c = G.HarnessbenchUpgradeCanary()
        self.assertIn("expected_5_tasks_got_3", c.gate(_results(3, n=3))["reasons"])
        self.assertIn("nonzero_cost", c.gate(_results(5, cost=0.01))["reasons"])
        low = c.gate(_results(2))
        self.assertIn("pass_at_1_below_floor", low["reasons"])
        self.assertEqual(low["verdict"], "hold_upgrade")

    def test_baseline_regressions(self):
        c = G.HarnessbenchUpgradeCanary()
        base = {"pass_at_1": 1.0, "tok_per_pass": 1000}
        self.assertIn("pass_at_1_regressed_vs_baseline", c.gate(_results(4), base)["reasons"])
        fat = c.gate(_results(5, tokens=1200), base)
        self.assertEqual(fat["reasons"], ["tok_per_pass_regressed"])
        self.assertTrue(c.gate(_results(5, tokens=1100), base)["pass"])  # within 15%
        none = c.gate(_results(0), {"tok_per_pass": 1000})
        self.assertIn("tok_per_pass_regressed", none["reasons"])
        with self.assertRaises(ValueError):
            G.HarnessbenchUpgradeCanary(n_tasks=0)


class TestSccache(unittest.TestCase):
    def test_env(self):
        env = G.SccacheMoldConfig(cache_dir="/c", cache_size="20G", target_dir="/t").env({"A": "1"})
        self.assertEqual(env["A"], "1")
        self.assertEqual(env["RUSTC_WRAPPER"], "sccache")
        self.assertEqual(env["SCCACHE_DIR"], "/c")
        self.assertEqual(env["SCCACHE_CACHE_SIZE"], "20G")
        self.assertEqual(env["CARGO_INCREMENTAL"], "0")
        self.assertEqual(env["CARGO_TARGET_DIR"], "/t")
        self.assertIn("-fuse-ld=mold", env["RUSTFLAGS"])

    def test_rustflags_preserved_and_not_duplicated(self):
        cfg = G.SccacheMoldConfig()
        env = cfg.env({"RUSTFLAGS": "-C opt-level=1"})
        self.assertTrue(env["RUSTFLAGS"].startswith("-C opt-level=1"))
        env2 = cfg.env(env)
        self.assertEqual(env2["RUSTFLAGS"].count("-fuse-ld="), 1)
        keep = cfg.env({"RUSTFLAGS": "-C link-arg=-fuse-ld=lld"})
        self.assertNotIn("mold", keep["RUSTFLAGS"])
        self.assertEqual(G.SccacheMoldConfig(incremental=True).env()["CARGO_INCREMENTAL"], "1")

    def test_toml_doctor_validation(self):
        cfg = G.SccacheMoldConfig()
        self.assertIn('rustc-wrapper = "sccache"', cfg.cargo_config_toml())
        self.assertIn("fuse-ld=mold", cfg.cargo_config_toml())
        self.assertTrue(cfg.doctor(which=lambda t: "/bin/" + t)["ok"])
        d = cfg.doctor(which=lambda t: None if t == "mold" else "/x")
        self.assertEqual((d["ok"], d["missing"]), (False, ["mold"]))
        with self.assertRaises(ValueError):
            G.SccacheMoldConfig(cache_size="lots")
        with self.assertRaises(ValueError):
            G.SccacheMoldConfig(cache_dir="")


class TestPerfPerWatt(unittest.TestCase):
    def test_trapezoid_integration(self):
        t = G.GpuPerfPerWattTelemetry()
        t.sample_power("g0", 0, 100)
        t.sample_power("g0", 10, 300)  # avg 200 W * 10 s = 2000 J
        t.sample_power("g0", 20, 300)  # 300 * 10 = 3000 J
        self.assertEqual(t.joules("g0"), 5000.0)
        t.add_tokens("g0", 10000)
        self.assertEqual(t.tok_per_joule("g0"), 2.0)

    def test_report_and_ranking(self):
        t = G.GpuPerfPerWattTelemetry()
        for g, w in (("g0", 300), ("g1", 600)):
            t.sample_power(g, 0, w)
            t.sample_power(g, 10, w)
            t.add_tokens(g, 3000)
        t.add_tokens("g2", 5)  # no power samples
        rep = t.report()
        self.assertEqual(rep["most_efficient"], "g0")
        self.assertEqual(rep["gpus"]["g0"]["avg_watts"], 300.0)
        self.assertIsNone(rep["gpus"]["g2"]["tok_per_joule"])
        self.assertIsNone(G.GpuPerfPerWattTelemetry().tok_per_joule("x"))

    def test_validation(self):
        t = G.GpuPerfPerWattTelemetry()
        t.sample_power("g", 5, 100)
        with self.assertRaises(ValueError):
            t.sample_power("g", 1, 100)
        with self.assertRaises(ValueError):
            t.sample_power("g", 6, -1)
        with self.assertRaises(ValueError):
            t.add_tokens("g", -1)


class TestGarbageCollector(unittest.TestCase):
    def setUp(self):
        self._td = tempfile.TemporaryDirectory()
        self.addCleanup(self._td.cleanup)
        self.root = Path(self._td.name)
        self.now = time.time()

    def _mk(self, rel, age_days, is_dir=True):
        p = self.root / rel
        if is_dir:
            p.mkdir(parents=True)
            (p / "f.txt").write_text("x")
            target = [p / "f.txt", p]
        else:
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text("x")
            target = [p]
        t = self.now - age_days * 86400
        for x in target:
            os.utime(x, (t, t))
        return p

    def test_dry_run_default_deletes_nothing(self):
        old = self._mk("wt-old", 30)
        fresh = self._mk("wt-fresh", 1)
        other = self._mk("keepme", 99)
        gc = G.WorktreeSessionGarbageCollector(self.root, now=lambda: self.now)
        res = gc.run()
        self.assertTrue(res["dry_run"])
        self.assertEqual(res["candidates"], 1)
        self.assertEqual(res["deleted"], [])
        for p in (old, fresh, other):
            self.assertTrue(p.exists())
        acts = {Path(e["path"]).name: e["action"] for e in res["entries"]}
        self.assertEqual(acts, {"wt-old": "delete", "wt-fresh": "keep"})

    def test_apply_deletes_only_stale_prefixed(self):
        old = self._mk("wt-old", 30)
        fresh = self._mk("wt-fresh", 1)
        other = self._mk("keepme", 99)
        res = G.WorktreeSessionGarbageCollector(self.root, now=lambda: self.now).run(apply=True)
        self.assertEqual(res["deleted"], [str(old)])
        self.assertFalse(old.exists())
        self.assertTrue(fresh.exists() and other.exists())

    def test_recent_file_inside_old_dir_keeps_it(self):
        p = self._mk("wt-busy", 30)
        os.utime(p / "f.txt", (self.now - 3600, self.now - 3600))
        res = G.WorktreeSessionGarbageCollector(self.root, now=lambda: self.now).run(apply=True)
        self.assertTrue(p.exists())
        self.assertEqual(res["candidates"], 0)

    def test_keep_marker_and_symlink_and_file_skipped(self):
        marked = self._mk("wt-marked", 30)
        (marked / ".gc-keep").write_text("")
        os.utime(marked / ".gc-keep", (self.now - 30 * 86400,) * 2)
        os.utime(marked, (self.now - 30 * 86400,) * 2)
        target = self._mk("elsewhere", 30)
        (self.root / "wt-link").symlink_to(target)
        self._mk("wt-file", 30, is_dir=False)
        res = G.WorktreeSessionGarbageCollector(self.root, now=lambda: self.now).run(apply=True)
        reasons = {Path(e["path"]).name: e["reason"] for e in res["entries"]}
        self.assertEqual(reasons["wt-marked"], "keep_marker")
        self.assertEqual(reasons["wt-link"], "symlink")
        self.assertEqual(reasons["wt-file"], "not_a_directory")
        self.assertTrue(marked.exists() and target.exists())
        self.assertTrue((self.root / "wt-link").is_symlink())

    def test_session_checkpoints_older_than_7_days(self):
        sess = self.root / "sessions"
        sess.mkdir()
        for name, age in (("old.ckpt", 8), ("new.ckpt", 6)):
            d = sess / name
            d.mkdir()
            os.utime(d, (self.now - age * 86400,) * 2)
        gc = G.WorktreeSessionGarbageCollector(self.root / "nonexistent", session_dir=sess,
                                               now=lambda: self.now)
        res = gc.run(apply=True)
        self.assertEqual(res["deleted"], [str(sess / "old.ckpt")])
        self.assertTrue((sess / "new.ckpt").exists())
        with self.assertRaises(ValueError):
            G.WorktreeSessionGarbageCollector(self.root, max_age_days=0)


class TestDeadManSwitch(unittest.TestCase):
    def test_healthy(self):
        d = G.DeadManSwitchMonitor()
        r = d.evaluate({"settings_rejections": 0, "WrongAcc": 0, "local_share": 0.5})
        self.assertTrue(r["healthy"])
        self.assertFalse(r["tripped"])  # exactly 50% is not below the floor

    def test_each_trigger(self):
        d = G.DeadManSwitchMonitor()
        base = {"settings_rejections": 0, "WrongAcc": 0, "local_share": 0.9}
        r = d.evaluate({**base, "settings_rejections": 2})
        self.assertEqual([a["alert"] for a in r["alerts"]], ["settings_rejections"])
        r = d.evaluate({**base, "WrongAcc": 1})
        self.assertEqual([a["alert"] for a in r["alerts"]], ["wrong_acc"])
        r = d.evaluate({**base, "local_share": 0.49})
        self.assertEqual([a["alert"] for a in r["alerts"]], ["local_share_low"])
        self.assertTrue(r["tripped"])
        self.assertEqual(len(d.alerts), 3)

    def test_multiple_and_missing_metrics(self):
        d = G.DeadManSwitchMonitor()
        r = d.evaluate({"settings_rejections": 1, "WrongAcc": 1, "local_share": 0.1})
        self.assertEqual(len(r["alerts"]), 3)
        miss = d.evaluate({"local_share": 0.9})
        self.assertFalse(miss["healthy"])
        self.assertFalse(miss["tripped"])  # missing is a warning, not critical
        self.assertTrue(all(a["alert"] == "missing_metric" for a in miss["alerts"]))
        alt = d.evaluate({"settings_rejections": 0, "wrong_acc": 3, "local_share": 0.9})
        self.assertEqual(alt["alerts"][0]["alert"], "wrong_acc")

    def test_heartbeat(self):
        t = [1000.0]
        d = G.DeadManSwitchMonitor(heartbeat_timeout_s=60, now=lambda: t[0])
        self.assertEqual(d.check_heartbeat(), {"alive": False, "reason": "never_seen"})
        d.evaluate({"settings_rejections": 0, "WrongAcc": 0, "local_share": 1.0})
        t[0] += 30
        self.assertTrue(d.check_heartbeat()["alive"])
        t[0] += 31
        hb = d.check_heartbeat()
        self.assertEqual((hb["alive"], hb["reason"]), (False, "heartbeat_timeout"))
        with self.assertRaises(ValueError):
            G.DeadManSwitchMonitor(local_share_floor=2)


class TestPinSyncer(unittest.TestCase):
    A, B_, C = "a" * 40, "b" * 40, "c" * 40

    def setUp(self):
        self._td = tempfile.TemporaryDirectory()
        self.addCleanup(self._td.cleanup)
        self.root = Path(self._td.name)
        self.pins = self.root / "harness-pins.json"
        self.toml = self.root / "toolchains.toml"
        self.pins.write_text(json.dumps({"harness": self.A, "other": {"sha": self.A, "note": "n"}}))
        self.toml.write_text(f'# header\n[pins]\nharness = "{self.A}"  # keep me\nother = "{self.A}"\n')

    def test_sync_both_files(self):
        res = G.PinShaSyncer(self.pins, self.toml).sync({"harness": self.B_, "other": self.C})
        self.assertTrue(res["json"]["written"] and res["toml"]["written"])
        data = json.loads(self.pins.read_text())
        self.assertEqual(data["harness"], self.B_)
        self.assertEqual(data["other"], {"sha": self.C, "note": "n"})  # nested form preserved
        text = self.toml.read_text()
        self.assertIn(f'harness = "{self.B_}"  # keep me', text)
        self.assertTrue(text.startswith("# header\n"))

    def test_idempotent_no_rewrite(self):
        s = G.PinShaSyncer(self.pins, self.toml)
        before = self.pins.stat().st_mtime_ns
        res = s.sync({"harness": self.A})
        self.assertFalse(res["json"]["written"])
        self.assertFalse(res["toml"]["written"])
        self.assertEqual(res["json"]["changed"], {})
        self.assertEqual(self.pins.stat().st_mtime_ns, before)

    def test_dry_run_writes_nothing(self):
        orig = self.pins.read_text()
        res = G.PinShaSyncer(self.pins, self.toml).sync({"harness": self.B_}, dry_run=True)
        self.assertEqual(res["json"]["changed"]["harness"], {"from": self.A, "to": self.B_})
        self.assertFalse(res["json"]["written"])
        self.assertEqual(self.pins.read_text(), orig)

    def test_invalid_sha_rejected_before_any_write(self):
        s = G.PinShaSyncer(self.pins, self.toml)
        orig_j, orig_t = self.pins.read_text(), self.toml.read_text()
        for bad in ("XYZ", "", "g" * 40, "abc", "A" * 40):
            with self.assertRaises(ValueError):
                s.sync({"harness": self.B_, "other": bad})
        self.assertEqual((self.pins.read_text(), self.toml.read_text()), (orig_j, orig_t))

    def test_adds_new_pin_and_reports_missing_toml_key(self):
        s = G.PinShaSyncer(self.pins, self.toml)
        res = s.sync({"brand_new": self.C})
        self.assertEqual(res["json"]["added"], ["brand_new"])
        self.assertEqual(res["toml"]["missing"], ["brand_new"])
        self.assertEqual(json.loads(self.pins.read_text())["brand_new"], self.C)

    def test_atomic_write_leaves_no_temp_and_preserves_mode(self):
        os.chmod(self.pins, 0o640)
        G.PinShaSyncer(self.pins).sync({"harness": self.B_})
        self.assertEqual([p.name for p in self.root.iterdir() if p.name.startswith(".")], [])
        self.assertEqual(self.pins.stat().st_mode & 0o777, 0o640)

    def test_failed_write_keeps_original_and_cleans_temp(self):
        orig = self.pins.read_text()
        real = os.replace
        os.replace = lambda *a, **k: (_ for _ in ()).throw(OSError("boom"))
        try:
            with self.assertRaises(OSError):
                G.PinShaSyncer(self.pins).sync({"harness": self.B_})
        finally:
            os.replace = real
        self.assertEqual(self.pins.read_text(), orig)
        self.assertEqual([p.name for p in self.root.iterdir() if p.name.startswith(".")], [])

    def test_missing_json_created_and_toml_required(self):
        fresh = self.root / "new" / "pins.json"
        G.PinShaSyncer(fresh).sync({"x": self.A})
        self.assertEqual(json.loads(fresh.read_text()), {"x": self.A})
        with self.assertRaises(ValueError):
            G.PinShaSyncer(self.pins).sync_toml({"x": self.A})
        self.pins.write_text("[1, 2]")
        with self.assertRaises(ValueError):
            G.PinShaSyncer(self.pins).sync_json({"x": self.A})


class TestWeeklyReport(unittest.TestCase):
    def _rb(self):
        rb = G.WeeklyParetoReportBuilder("2026-05-04")
        rb.add_run("local", 0.70, 0.01, 200.0, 0.9)
        rb.add_run("cloud", 0.85, 0.20, 900.0, 0.1)
        rb.add_run("dominated", 0.60, 0.30, 950.0, 0.2)
        rb.add_run("no_cost", 0.99, None)
        return rb

    def test_frontier_and_recommendation(self):
        rep = self._rb().build()
        self.assertEqual([r["config"] for r in rep["frontier"]], ["local", "cloud"])
        self.assertIn("dominated", rep["dominated"])
        self.assertEqual(rep["recommended"], "local")
        self.assertEqual(rep["runs"], 4)

    def test_markdown(self):
        md = self._rb().to_markdown()
        self.assertTrue(md.startswith("# Weekly Pareto Report — week of 2026-05-04"))
        self.assertIn("| local | 0.70 | 0.0100 | 200.0 | 90% | yes |", md)
        self.assertIn("| dominated | 0.60 | 0.3000 | 950.0 | 20% | no |", md)
        self.assertIn("| no_cost | 0.99 | n/a | n/a | 0% | no |", md)

    def test_empty_and_validation(self):
        rep = G.WeeklyParetoReportBuilder().build()
        self.assertIsNone(rep["recommended"])
        self.assertEqual(rep["frontier"], [])
        with self.assertRaises(ValueError):
            G.WeeklyParetoReportBuilder().add_run("x", 1.5, 0.1)
        with self.assertRaises(ValueError):
            G.WeeklyParetoReportBuilder().add_run("x", 0.5, 0.1, local_share=2)


class TestHypothesisLoop(unittest.TestCase):
    SPEC = {"files": [{"path": "tools/forge_inkling_eval/x.py", "changed_lines": 20}]}

    @staticmethod
    def _bench(score=0.8, verified=True, regressions=0):
        return lambda spec: {"score": score, "verified": verified, "regressions": regressions}

    def test_happy_path_upgrades_in_order(self):
        upgraded = []
        loop = G.AutonomousHypothesisLoop(self._bench(0.8), upgrade=upgraded.append)
        run = loop.run_once("shorter system prompt", self.SPEC, baseline_score=0.7)
        self.assertEqual((run.outcome, run.state), ("upgraded", "done"))
        self.assertEqual([t["to"] for t in run.trail],
                         ["patch_spec", "bench_verify", "keep", "auto_upgrade", "done"])
        self.assertEqual(upgraded, [run])

    def test_keep_only_when_auto_upgrade_disabled(self):
        loop = G.AutonomousHypothesisLoop(self._bench(0.9), auto_upgrade=False)
        run = loop.run_once("h", self.SPEC, 0.7)
        self.assertEqual((run.outcome, run.state), ("kept", "keep"))

    def test_reverts_on_insufficient_gain_unverified_and_regressions(self):
        run = G.AutonomousHypothesisLoop(self._bench(0.705)).run_once("h", self.SPEC, 0.7)
        self.assertTrue(run.outcome.startswith("reverted:insufficient_gain"))
        self.assertEqual(run.state, "done")
        run = G.AutonomousHypothesisLoop(self._bench(0.99, verified=False)).run_once("h", self.SPEC, 0.7)
        self.assertEqual(run.outcome, "reverted:bench_unverified")
        run = G.AutonomousHypothesisLoop(self._bench(0.99, regressions=2)).run_once("h", self.SPEC, 0.7)
        self.assertEqual(run.outcome, "reverted:bench_regressions")
        run = G.AutonomousHypothesisLoop(lambda s: {"verified": True}).run_once("h", self.SPEC, 0.7)
        self.assertEqual(run.outcome, "reverted:bench_unverified")

    def test_bench_crash_reverts(self):
        def boom(spec):
            raise RuntimeError("gpu fell over")
        run = G.AutonomousHypothesisLoop(boom).run_once("h", self.SPEC, 0.7)
        self.assertEqual(run.outcome, "reverted:bench_error:RuntimeError")

    def test_upgrade_failure_reverts(self):
        def bad_upgrade(run):
            raise OSError("pin write failed")
        run = G.AutonomousHypothesisLoop(self._bench(0.9), upgrade=bad_upgrade).run_once("h", self.SPEC, 0.7)
        self.assertEqual(run.outcome, "reverted:upgrade_error:OSError")
        self.assertEqual(run.state, "done")

    def test_empty_hypothesis_reverts_without_bench(self):
        called = []
        loop = G.AutonomousHypothesisLoop(lambda s: called.append(1) or {})
        run = loop.run_once("   ", self.SPEC, 0.7)
        self.assertEqual(run.outcome, "reverted:empty_hypothesis")
        self.assertEqual(called, [])

    def test_sandbox_rejections_never_reach_bench(self):
        called = []
        loop = G.AutonomousHypothesisLoop(lambda s: called.append(1) or {"score": 1, "verified": True})
        cases = {
            "protected": ({"files": [{"path": "harness-pins.json"}]}, "protected_path"),
            "protected_dir": ({"files": [{"path": ".github/workflows/ci.yml"}]}, "protected_path"),
            "escape": ({"files": [{"path": "tools/../../etc/passwd"}]}, "path_escape"),
            "absolute": ({"files": [{"path": "/etc/passwd"}]}, "path_escape"),
            "outside": ({"files": [{"path": "secrets/key.txt"}]}, "outside_sandbox"),
            "too_many": ({"files": [{"path": f"tools/{i}.py"} for i in range(6)]}, "too_many_files"),
            "too_big": ({"files": [{"path": "tools/a.py", "changed_lines": 500}]}, "patch_too_large"),
            "empty": ({"files": []}, "no_files"),
            "malformed": ({}, "no_files"),
        }
        for name, (spec, needle) in cases.items():
            run = loop.run_once(name, spec, 0.0)
            self.assertIn(needle, run.outcome, name)
            self.assertTrue(run.outcome.startswith("reverted:patch_spec_rejected"), name)
        self.assertEqual(called, [])

    def test_state_machine_rejects_illegal_transitions(self):
        loop = G.AutonomousHypothesisLoop(self._bench())
        run = G.HypothesisRun("h")
        with self.assertRaises(G.IllegalTransition):
            loop._go(run, "keep")
        with self.assertRaises(G.IllegalTransition):
            loop._go(run, "auto_upgrade")
        loop._go(run, "revert")
        loop._go(run, "done")
        with self.assertRaises(G.IllegalTransition):
            loop._go(run, "patch_spec")

    def test_summary_counts(self):
        loop = G.AutonomousHypothesisLoop(self._bench(0.8))
        loop.run_once("good", self.SPEC, 0.7)
        loop.run_once("bad", self.SPEC, 0.795)
        loop.run_once("worse", {"files": [{"path": "Cargo.lock"}]}, 0.0)
        self.assertEqual(loop.summary(), {"runs": 3, "outcomes": {"upgraded": 1, "reverted": 2}})
        with self.assertRaises(ValueError):
            G.AutonomousHypothesisLoop(self._bench(), max_files=0)


class TestPillarGSelfTestAndCli(unittest.TestCase):
    def test_self_test_function(self):
        self.assertEqual(G.self_test()["self_test"], "PASS")

    def test_cli_self_test_all_three_modules(self):
        for mod, pillar in (("fusen_wave5_routing.py", "B"), ("weightlab_wave5_rsi.py", "E"),
                            ("fleet_wave5_ops.py", "G")):
            proc = subprocess.run([sys.executable, str(HERE / mod), "--self-test"],
                                  capture_output=True, text=True, timeout=120)
            self.assertEqual(proc.returncode, 0, proc.stderr)
            out = json.loads(proc.stdout)
            self.assertEqual((out["self_test"], out["pillar"]), ("PASS", pillar))

    def test_cli_gc_defaults_to_dry_run(self):
        with tempfile.TemporaryDirectory() as td:
            old = Path(td) / "wt-ancient"
            old.mkdir()
            past = time.time() - 30 * 86400
            os.utime(old, (past, past))
            proc = subprocess.run([sys.executable, str(HERE / "fleet_wave5_ops.py"), "--gc", td],
                                  capture_output=True, text=True, timeout=60)
            self.assertEqual(proc.returncode, 0, proc.stderr)
            out = json.loads(proc.stdout)
            self.assertTrue(out["dry_run"])
            self.assertEqual(out["candidates"], 1)
            self.assertTrue(old.exists())
            subprocess.run([sys.executable, str(HERE / "fleet_wave5_ops.py"), "--gc", td, "--apply"],
                           capture_output=True, text=True, timeout=60, check=True)
            self.assertFalse(old.exists())


if __name__ == "__main__":
    unittest.main()
