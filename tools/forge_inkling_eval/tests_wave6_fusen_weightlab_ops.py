#!/usr/bin/env python3
"""Unit tests for Wave 6 Pillars E + F (#561-#566, #576-#580, #606, #610)."""

from __future__ import annotations

import random
import sys
import time
import unittest
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import wave6_fusen_weightlab_ops as W  # noqa: E402


def utc(h: int, m: int = 0) -> datetime:
    return datetime(2026, 5, 1, h, m, tzinfo=timezone.utc)


# ── TailLatencyThompsonRouter (#561-#565) ────────────────────────────────────


class TestTailLatencyThompsonRouter(unittest.TestCase):
    def test_arms_and_validation(self):
        self.assertEqual(W.ARMS, ("gpu0_inkling", "gpu1_qwen",
                                  "evo_strix_halo", "frontier_neon"))
        r = W.TailLatencyThompsonRouter()
        self.assertEqual(set(r.arms), set(W.ARMS))
        with self.assertRaises(ValueError):
            W.TailLatencyThompsonRouter(arms=())
        with self.assertRaises(ValueError):
            W.TailLatencyThompsonRouter(arms=("a", "a"))
        with self.assertRaises(ValueError):
            W.TailLatencyThompsonRouter(seed=1, rng=random.Random(0))
        with self.assertRaises(ValueError):
            r.record_outcome("nope", success=True)
        with self.assertRaises(ValueError):
            r.record_outcome("gpu0_inkling", success=True, latency_s=-1.0)

    def test_posterior_updates(self):
        r = W.TailLatencyThompsonRouter(seed=1)
        r.record_outcome("gpu0_inkling", success=True)
        r.record_outcome("gpu0_inkling", success=False)
        arm = r.arms["gpu0_inkling"]
        self.assertEqual((arm.alpha, arm.beta, arm.pulls, arm.wins, arm.losses),
                         (2.0, 2.0, 2, 1, 1))
        self.assertAlmostEqual(arm.mean, 0.5)
        self.assertEqual(r.total_pulls, 2)

    def test_deterministic_seeded_mode(self):
        seq_a = [W.TailLatencyThompsonRouter(seed=99).choose(now=0.0)["arm"]
                 for _ in range(1)]
        seq_b = [W.TailLatencyThompsonRouter(seed=99).choose(now=0.0)["arm"]
                 for _ in range(1)]
        self.assertEqual(seq_a, seq_b)
        r1 = W.TailLatencyThompsonRouter(seed=7)
        r2 = W.TailLatencyThompsonRouter(seed=7)
        for _ in range(20):
            self.assertEqual(r1.choose(now=5.0)["arm"], r2.choose(now=5.0)["arm"])
        self.assertTrue(r1.deterministic)

    def test_p95_latency_penalty(self):
        r = W.TailLatencyThompsonRouter(rng=random.Random(0),
                                        latency_penalty_weight=1.0)
        for _ in range(20):
            r.record_outcome("gpu0_inkling", success=True, latency_s=0.2)
            r.record_outcome("gpu1_qwen", success=True, latency_s=8.0)
        self.assertAlmostEqual(r.arms["gpu0_inkling"].p95(), 0.2)
        self.assertAlmostEqual(r.arms["gpu1_qwen"].p95(), 8.0)
        picks = {r.choose()["arm"] for _ in range(30)}
        self.assertNotIn("gpu1_qwen", picks)  # slow arm penalized away
        self.assertIn("gpu0_inkling", picks)

    def test_error_burst_cooldown(self):
        r = W.TailLatencyThompsonRouter(error_burst_threshold=3,
                                        error_burst_window_s=60.0,
                                        cooldown_s=300.0)
        r.record_outcome("gpu1_qwen", success=False, now=1000.0)
        r.record_outcome("gpu1_qwen", success=False, now=1010.0)
        self.assertFalse(r.is_cooling_down("gpu1_qwen", now=1010.0))
        res = r.record_outcome("gpu1_qwen", success=False, now=1020.0)
        self.assertTrue(res["cooldown_tripped"])
        self.assertEqual(res["cooldown_until"], 1320.0)
        self.assertTrue(r.is_cooling_down("gpu1_qwen", now=1319.0))
        self.assertFalse(r.is_cooling_down("gpu1_qwen", now=1321.0))
        pick = r.choose(now=1300.0)
        self.assertIn("gpu1_qwen", pick["cooled_down"])
        self.assertNotEqual(pick["arm"], "gpu1_qwen")

    def test_error_burst_window_prunes_old_errors(self):
        r = W.TailLatencyThompsonRouter(error_burst_threshold=3,
                                        error_burst_window_s=60.0)
        r.record_outcome("evo_strix_halo", success=False, now=0.0)
        r.record_outcome("evo_strix_halo", success=False, now=10.0)
        res = r.record_outcome("evo_strix_halo", success=False, now=200.0)
        self.assertFalse(res["cooldown_tripped"])  # first two aged out

    def test_all_cooling_never_dead_ends(self):
        r = W.TailLatencyThompsonRouter(error_burst_threshold=1, cooldown_s=100.0)
        for arm in W.ARMS:
            r.record_outcome(arm, success=False, now=0.0)
        pick = r.choose(now=10.0)
        self.assertIn(pick["arm"], W.ARMS)
        self.assertTrue(pick["cooldown_override"])


# ── EvoOffPeakScheduler (#610) ───────────────────────────────────────────────


class TestEvoOffPeakScheduler(unittest.TestCase):
    def setUp(self):
        self.evo = W.EvoOffPeakScheduler()

    def test_blackout_boundaries(self):
        self.assertTrue(self.evo.check(utc(8, 49))["allowed"])    # 1 min before start
        self.assertFalse(self.evo.check(utc(8, 50))["allowed"])   # hard start
        self.assertFalse(self.evo.check(utc(9, 0))["allowed"])    # judge blackout
        self.assertFalse(self.evo.check(utc(12, 4))["allowed"])   # 5-min margin
        self.assertTrue(self.evo.check(utc(12, 5))["allowed"])    # window end open
        self.assertTrue(self.evo.check(utc(3, 0))["allowed"])
        self.assertFalse(self.evo.check(utc(10, 0))["allowed"])

    def test_auto_stop_required(self):
        self.assertFalse(self.evo.check(utc(8, 49))["auto_stop_required"])
        self.assertTrue(self.evo.check(utc(8, 50))["auto_stop_required"])
        self.assertTrue(self.evo.check(utc(9, 0))["auto_stop_required"])
        self.assertTrue(self.evo.check(utc(12, 4))["auto_stop_required"])
        self.assertFalse(self.evo.check(utc(12, 5))["auto_stop_required"])

    def test_seconds_until_shutdown(self):
        self.assertEqual(self.evo.seconds_until_shutdown(utc(8, 45)), 300)
        self.assertEqual(self.evo.seconds_until_shutdown(utc(0, 0)), 8 * 3600 + 50 * 60)
        self.assertEqual(self.evo.seconds_until_shutdown(utc(8, 50)), 0)
        self.assertEqual(self.evo.seconds_until_shutdown(utc(13, 0)), 0)  # past

    def test_schedule_verdicts(self):
        blocked = self.evo.schedule({"id": "j1"}, utc(10, 0))
        self.assertFalse(blocked["allowed"])
        self.assertEqual(blocked["action"], "defer_judge_blackout")
        self.assertEqual(blocked["job_id"], "j1")
        self.assertGreater(blocked["seconds_until_window_end"], 0)
        ok = self.evo.schedule({"id": "j2"}, utc(13, 0))
        self.assertTrue(ok["allowed"])
        self.assertEqual(ok["action"], "run")

    def test_naive_datetime_treated_as_utc(self):
        self.assertFalse(self.evo.check(datetime(2026, 5, 1, 10, 30))["allowed"])

    def test_gpu_size_and_validation(self):
        self.assertEqual(self.evo.gpu_gib, 121)
        from datetime import time as dtime
        with self.assertRaises(ValueError):
            W.EvoOffPeakScheduler(blackout_start=dtime(8, 50), blackout_end=dtime(8, 50))
        with self.assertRaises(ValueError):
            W.EvoOffPeakScheduler(gpu_gib=0)


# ── EpsilonGreedyModeDispatcher (#566) ───────────────────────────────────────


class TestEpsilonGreedyModeDispatcher(unittest.TestCase):
    def test_defaults_per_archetype(self):
        d = W.EpsilonGreedyModeDispatcher(seed=3, epsilon=0.0)
        for arch in ("multi_file_bugfix", "git_ops_cli", "single_file_surgical"):
            out = d.dispatch({"archetype": arch})
            self.assertEqual(out["mode"], "shell", arch)
            self.assertEqual(out["cli_flags"], ["--no-mcp"], arch)
        out = d.dispatch({"archetype": "large_repo_test_debug"})
        self.assertEqual(out["mode"], "codemode")

    def test_shadow_exploration_rate(self):
        d = W.EpsilonGreedyModeDispatcher(seed=11, epsilon=0.05)
        shadow = sum(1 for _ in range(2000)
                     if d.dispatch({"archetype": "git_ops_cli"})["shadow"])
        self.assertTrue(40 <= shadow <= 160, "shadow count %d" % shadow)

    def test_exploration_never_picks_greedy_mode(self):
        d = W.EpsilonGreedyModeDispatcher(seed=5, epsilon=0.5)
        for _ in range(100):
            out = d.dispatch({"archetype": "single_file_surgical"})
            if out["shadow"]:
                self.assertNotEqual(out["mode"], out["greedy_mode"])
            else:
                self.assertEqual(out["mode"], out["greedy_mode"])

    def test_calibration_tracking(self):
        d = W.EpsilonGreedyModeDispatcher(seed=2, epsilon=0.5)
        for _ in range(50):
            d.dispatch({"archetype": "large_repo_test_debug"})
        d.record_shadow_outcome("large_repo_test_debug", "build", True)
        d.record_shadow_outcome("large_repo_test_debug", "build", False)
        snap = d.calibration_snapshot()["large_repo_test_debug"]["build"]
        self.assertEqual(snap["wins"], 1)
        self.assertEqual(snap["pulls"], d.shadow_pulls["large_repo_test_debug"]["build"])
        self.assertGreaterEqual(snap["pulls"], 2)
        self.assertAlmostEqual(snap["win_rate"], snap["wins"] / snap["pulls"])

    def test_unknown_archetype_and_bad_args(self):
        d = W.EpsilonGreedyModeDispatcher(seed=1)
        with self.assertRaises(ValueError):
            d.dispatch({"archetype": "nonsense"})
        with self.assertRaises(ValueError):
            d.record_shadow_outcome("git_ops_cli", "turbo", True)
        with self.assertRaises(ValueError):
            W.EpsilonGreedyModeDispatcher(epsilon=1.5)
        with self.assertRaises(ValueError):
            W.EpsilonGreedyModeDispatcher(seed=1, rng=random.Random(1))

    def test_fallback_selector_fit_overrides_defaults(self):
        recs = ([{"archetype": "git_ops_cli", "mode": "build", "passed": True}] * 10
                + [{"archetype": "git_ops_cli", "mode": "shell", "passed": False}] * 10)
        model = W._FallbackModeSelectorModel.fit(recs)
        d = W.EpsilonGreedyModeDispatcher(model=model, seed=0, epsilon=0.0)
        self.assertEqual(d.dispatch({"archetype": "git_ops_cli"})["mode"], "build")

    def test_upstream_wrapper_contract(self):
        # The dispatcher must work with the real ModeSelectorModel when present.
        if not W.HAVE_UPSTREAM_SELECTOR:
            self.skipTest("upstream selector not importable")
        model = W._UpstreamModeSelectorModel()
        d = W.EpsilonGreedyModeDispatcher(model=model, seed=4, epsilon=0.0)
        out = d.dispatch({"archetype": "git_ops_cli", "needs_git_cli": True})
        self.assertEqual(out["mode"], "shell")
        self.assertEqual(out["cli_flags"], ["--no-mcp"])


# ── DomainMicroLoraBank (#576-#580) ──────────────────────────────────────────


class TestDomainMicroLoraBank(unittest.TestCase):
    def setUp(self):
        self.bank = W.DomainMicroLoraBank()

    def test_domains_and_registration(self):
        self.assertEqual(W.DOMAINS, ("compiler", "harness", "security", "web_app"))
        res = self.bank.register("compiler", b"adapter-v1")
        self.assertEqual(res["status"], "registered")
        self.assertEqual(res["version"], 1)
        self.assertEqual(len(res["adapter_digest"]), 64)
        again = self.bank.register("compiler", b"adapter-v1")
        self.assertEqual(again["status"], "unchanged")
        with self.assertRaises(ValueError):
            self.bank.register("quantum", b"x")
        with self.assertRaises(ValueError):
            self.bank.register("compiler", b"")

    def test_digest_pinning(self):
        self.bank.register("security", b"secret-scan-lora-v1")
        self.assertTrue(self.bank.verify_pin("security", b"secret-scan-lora-v1"))
        self.assertFalse(self.bank.verify_pin("security", b"tampered"))
        self.assertFalse(self.bank.verify_pin("harness", b"anything"))  # none active

    def test_adaptive_kl_lambda_raises(self):
        base = self.bank.kl_lambda
        ok = self.bank.adaptive_kl_update(delta_norm=0.01, token_bloat_ratio=1.0)
        self.assertFalse(ok["raised"])
        self.assertEqual(ok["kl_lambda"], base)
        by_norm = self.bank.adaptive_kl_update(delta_norm=0.2, token_bloat_ratio=1.0)
        self.assertTrue(by_norm["raised"])
        self.assertEqual(by_norm["kl_lambda"], base * 2.0)
        by_bloat = self.bank.adaptive_kl_update(delta_norm=0.0, token_bloat_ratio=1.06)
        self.assertTrue(by_bloat["raised"])
        self.assertEqual(by_bloat["kl_lambda"], base * 4.0)
        for _ in range(10):
            self.bank.adaptive_kl_update(delta_norm=1.0, token_bloat_ratio=2.0)
        self.assertEqual(self.bank.kl_lambda, W.KL_LAMBDA_MAX)  # capped
        with self.assertRaises(ValueError):
            self.bank.adaptive_kl_update(delta_norm=-0.1, token_bloat_ratio=1.0)

    def test_rollback_on_regression(self):
        v1 = self.bank.register("harness", b"h-lora-v1")
        self.bank.adaptive_kl_update(delta_norm=0.01, token_bloat_ratio=1.0)
        v2 = self.bank.register("harness", b"h-lora-v2")
        self.assertEqual(v2["version"], 2)
        rb = self.bank.report_eval("harness", passed=False, metrics={"pass_rate": 0.3})
        self.assertEqual(rb["action"], "rollback")
        self.assertEqual(rb["rolled_back_from"], v2["adapter_digest"])
        self.assertEqual(rb["rolled_back_to"], v1["adapter_digest"])
        self.assertTrue(self.bank.verify_pin("harness", b"h-lora-v1"))  # back to v1
        self.assertEqual(len(self.bank.rollback_ledger), 1)
        keep = self.bank.report_eval("harness", passed=True)
        self.assertEqual(keep["action"], "keep")
        self.assertEqual(len(self.bank.rollback_ledger), 1)

    def test_rollback_without_prior_goes_to_base(self):
        self.bank.register("web_app", b"web-lora-v1")
        rb = self.bank.report_eval("web_app", passed=False)
        self.assertEqual(rb["action"], "rollback_to_base")
        self.assertIsNone(rb["rolled_back_to"])
        self.assertFalse(self.bank.verify_pin("web_app", b"web-lora-v1"))
        with self.assertRaises(ValueError):
            self.bank.report_eval("web_app", passed=True)  # no active adapter

    def test_snapshot(self):
        self.bank.register("compiler", b"c1")
        snap = self.bank.snapshot()
        self.assertEqual(snap["active"]["compiler"]["version"], 1)
        self.assertEqual(snap["rollbacks"], 0)
        self.assertEqual(snap["kl_lambda"], W.DEFAULT_KL_LAMBDA)


# ── NonVacuousPrefixCacheVerifier (#606) ─────────────────────────────────────


class TestNonVacuousPrefixCacheVerifier(unittest.TestCase):
    def setUp(self):
        self.v = W.NonVacuousPrefixCacheVerifier()
        self.v.on_lora_swap("digest-a")

    def test_vacuous_zero_hits_fails_closed(self):
        res = self.v.verify(cached_tokens=0)
        self.assertFalse(res["passed"])
        self.assertIn("vacuous_cache_zero_hits", res["failures"])
        neg = self.v.verify(cached_tokens=-5)
        self.assertFalse(neg["passed"])
        self.assertIn("vacuous_cache_zero_hits", neg["failures"])
        with self.assertRaises(ValueError):
            self.v.verify(cached_tokens="128")  # type: ignore[arg-type]

    def test_fp32_recurrent_state_check(self):
        res = self.v.verify(cached_tokens=64,
                            recurrent_state_fp32=[0.0, 1.0, -2.0],
                            recurrent_state_expected_fp32=[0.0, 1.0, -2.0])
        self.assertTrue(res["passed"])
        self.assertEqual(res["fp32_recurrent_max_abs_diff"], 0.0)
        drift = self.v.verify(cached_tokens=64,
                              recurrent_state_fp32=[0.0, 1.0],
                              recurrent_state_expected_fp32=[0.0, 1.0 + 5e-6])
        self.assertFalse(drift["passed"])
        self.assertIn("fp32_recurrent_state_drift", drift["failures"])
        self.assertAlmostEqual(drift["fp32_recurrent_max_abs_diff"], 5e-6)
        # tolerance boundary: exactly 1e-6 passes
        edge = self.v.verify(cached_tokens=64,
                             recurrent_state_fp32=[0.0],
                             recurrent_state_expected_fp32=[1e-6])
        self.assertTrue(edge["passed"])

    def test_fp8_kv_logit_check_split_from_fp32(self):
        # 5e-4 drift: fails the FP32 tol (1e-6) but passes the FP8 tol (1e-3).
        res = self.v.verify(cached_tokens=64,
                            kv_logits_fp8=[0.0, 0.5],
                            kv_logits_expected_fp8=[5e-4, 0.5])
        self.assertTrue(res["passed"])
        self.assertAlmostEqual(res["fp8_kv_logit_max_abs_diff"], 5e-4)
        self.assertIsNone(res["fp32_recurrent_max_abs_diff"])
        bad = self.v.verify(cached_tokens=64,
                            kv_logits_fp8=[0.0], kv_logits_expected_fp8=[5e-3])
        self.assertFalse(bad["passed"])
        self.assertIn("fp8_kv_logit_drift", bad["failures"])
        with self.assertRaises(ValueError):
            self.v.verify(cached_tokens=64, kv_logits_fp8=[0.0],
                          kv_logits_expected_fp8=[0.0, 1.0])  # length mismatch

    def test_lora_swap_epoch_invalidation(self):
        first = self.v.on_lora_swap("digest-a")
        self.assertFalse(first["invalidated"])  # same digest, no churn
        self.assertEqual(first["epoch"], 1)  # setUp already swapped to digest-a
        second = self.v.on_lora_swap("digest-b")
        self.assertTrue(second["invalidated"])
        self.assertEqual(second["epoch"], 2)
        self.assertEqual(len(self.v.invalidations), 2)  # one per real digest change
        stale = self.v.verify(cached_tokens=128, lora_stack_digest="digest-a")
        self.assertFalse(stale["passed"])
        self.assertIn("lora_stack_digest_mismatch_epoch_stale", stale["failures"])
        fresh = self.v.verify(cached_tokens=128, lora_stack_digest="digest-b")
        self.assertTrue(fresh["passed"])  # zero stale reuse after re-pin
        with self.assertRaises(ValueError):
            self.v.on_lora_swap("")

    def test_stale_reuse_flag_and_missing_side(self):
        res = self.v.verify(cached_tokens=10, stale_reuse_detected=True)
        self.assertFalse(res["passed"])
        self.assertIn("stale_prefix_reuse", res["failures"])
        half = self.v.verify(cached_tokens=10, recurrent_state_fp32=[0.1])
        self.assertFalse(half["passed"])
        self.assertIn("recurrent_state_missing_side", half["failures"])

    def test_happy_path_all_green(self):
        res = self.v.verify(cached_tokens=2048,
                            recurrent_state_fp32=[0.5, -0.25],
                            recurrent_state_expected_fp32=[0.5, -0.25],
                            kv_logits_fp8=[1.0, 2.0],
                            kv_logits_expected_fp8=[1.0, 2.0 + 5e-4],
                            lora_stack_digest="digest-a")
        self.assertTrue(res["passed"])
        self.assertEqual(res["failures"], [])
        self.assertEqual(res["epoch"], 1)


# ── Module self-test ─────────────────────────────────────────────────────────


class TestSelfTest(unittest.TestCase):
    def test_self_test_fast_and_passes(self):
        t0 = time.perf_counter()
        out = W.self_test()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        self.assertEqual(out["self_test"], "PASS")
        self.assertLess(elapsed_ms, 100.0)
        self.assertNotIn("discover", dir(W))  # never touches unittest.discover


if __name__ == "__main__":
    unittest.main(verbosity=2)
