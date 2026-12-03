"""Unit tests for Wave 4 Pillar 6 items #351-#360 (`weightlab_v4_rsi.py`)."""

from __future__ import annotations

import contextlib
import io
import json
import random
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import weightlab_v4_rsi as wl  # noqa: E402


class FakeClock:
    """Each call advances by `step` seconds (deterministic swap timing)."""

    def __init__(self, step: float = 0.0001) -> None:
        self.t = 0.0
        self.step = step

    def __call__(self) -> float:
        self.t += self.step
        return self.t


# ---------------------------------------------------------------------------
class MultiLoraHotSwapRegistryTests(unittest.TestCase):  # #351
    def _reg(self, **kw) -> wl.MultiLoraHotSwapRegistry:
        reg = wl.MultiLoraHotSwapRegistry(**kw)
        for i in range(5):
            reg.register(adapter_id=f"a{i}", repo="r1", rank=4)
        reg.register(adapter_id="b0", repo="r2", rank=4)
        return reg

    def test_only_rank4_registers(self) -> None:
        reg = wl.MultiLoraHotSwapRegistry()
        with self.assertRaises(ValueError):
            reg.register(adapter_id="x", repo="r", rank=8)

    def test_swap_routes_and_is_under_2ms(self) -> None:
        reg = self._reg()
        res = reg.swap("r1", "a0")
        self.assertEqual(reg.active("r1"), "a0")
        self.assertIsNone(res["previous"])
        self.assertTrue(res["within_budget"])
        for _ in range(100):
            self.assertLess(reg.route("r1")["swap_ms"], wl.SWAP_BUDGET_MS)
        self.assertTrue(reg.stats()["within_budget"])

    def test_slow_swap_flagged_over_budget(self) -> None:
        reg = self._reg(clock=FakeClock(step=0.005))  # 5 ms per tick
        res = reg.swap("r1", "a0")
        self.assertFalse(res["within_budget"])
        self.assertGreater(reg.swap_p99_ms(), wl.SWAP_BUDGET_MS)

    def test_cross_repo_and_unknown_adapters_rejected(self) -> None:
        reg = self._reg()
        with self.assertRaises(ValueError):
            reg.swap("r1", "b0")
        with self.assertRaises(KeyError):
            reg.swap("r1", "nope")

    def test_lru_residency_evicts_oldest_non_active(self) -> None:
        reg = self._reg(max_resident=2)
        reg.swap("r1", "a0")
        reg.swap("r1", "a1")
        res = reg.swap("r1", "a2")
        self.assertLessEqual(len(reg.resident()), 2)
        self.assertEqual(res["evicted"], ["a0"])
        self.assertIn("a2", reg.resident())

    def test_active_adapter_never_evicted(self) -> None:
        reg = self._reg(max_resident=1)
        reg.swap("r1", "a0")
        reg.swap("r2", "b0")
        self.assertIn("a0", reg.resident())
        self.assertIn("b0", reg.resident())

    def test_atomic_rollback_restores_previous(self) -> None:
        reg = self._reg()
        reg.swap("r1", "a0")
        reg.swap("r1", "a1")
        rb = reg.rollback("r1")
        self.assertTrue(rb["rolled_back"])
        self.assertEqual(rb["rolled_back_from"], "a1")
        self.assertEqual(reg.active("r1"), "a0")
        rb2 = reg.rollback("r1")
        self.assertIsNone(reg.active("r1"))  # back to base model
        self.assertEqual(rb2["rolled_back_from"], "a0")
        self.assertFalse(reg.rollback("r1")["rolled_back"])


# ---------------------------------------------------------------------------
class ExecutionVerifiedRLVRRewarderTests(unittest.TestCase):  # #352
    GOOD = {"compile_rc": 0, "test_rc": 0, "tests_passed": 5, "tests_total": 5,
            "latency_ms": 500.0}

    def setUp(self) -> None:
        self.rw = wl.ExecutionVerifiedRLVRRewarder(latency_target_ms=2000.0)

    def test_compile_failure_zero_reward(self) -> None:
        r = self.rw.score_sample({"compile_rc": 1, "test_rc": 0, "tests_passed": 5,
                                  "tests_total": 5})
        self.assertEqual(r["reward"], 0.0)
        self.assertFalse(r["compile_ok"])

    def test_full_pass_beats_partial_beats_compile_only(self) -> None:
        full = self.rw.score_sample(self.GOOD)["reward"]
        partial = self.rw.score_sample(dict(self.GOOD, test_rc=1, tests_passed=3))
        self.assertFalse(partial["test_ok"])
        self.assertAlmostEqual(partial["pass_ratio"], 0.6)
        self.assertGreater(full, partial["reward"])
        self.assertGreater(partial["reward"], 0.0)

    def test_latency_bonus_only_on_full_pass_and_capped(self) -> None:
        fast = self.rw.score_sample(dict(self.GOOD, latency_ms=0.001))
        slow = self.rw.score_sample(dict(self.GOOD, latency_ms=5000.0))
        self.assertLessEqual(fast["latency_bonus"], 0.1)
        self.assertEqual(slow["latency_bonus"], 0.0)
        self.assertGreater(fast["reward"], slow["reward"])
        failing = self.rw.score_sample(dict(self.GOOD, test_rc=1, tests_passed=2,
                                            latency_ms=1.0))
        self.assertEqual(failing["latency_bonus"], 0.0)

    def test_wrong_acc_hard_veto_zeroes_group(self) -> None:
        g = self.rw.score_group([self.GOOD, self.GOOD, dict(self.GOOD, wrong_accepted=True)])
        self.assertTrue(g["vetoed"])
        self.assertEqual(g["wrong_acc"], 1)
        self.assertEqual(g["rewards"], [0.0, 0.0, 0.0])
        self.assertEqual(g["advantages"], [0.0, 0.0, 0.0])

    def test_grpo_advantages_zero_mean_without_veto(self) -> None:
        bad = {"compile_rc": 1}
        g = self.rw.score_group([self.GOOD, bad, self.GOOD, bad])
        self.assertFalse(g["vetoed"])
        self.assertAlmostEqual(sum(g["advantages"]), 0.0, places=5)
        self.assertGreater(g["advantages"][0], 0.0)
        self.assertLess(g["advantages"][1], 0.0)

    def test_empty_group(self) -> None:
        self.assertEqual(self.rw.score_group([])["group_size"], 0)


# ---------------------------------------------------------------------------
def _probes(n_correct: int, n_wrong: int, c_ok: float, c_bad: float) -> list[dict]:
    return ([{"conf": c_ok, "correct": True}] * n_correct
            + [{"conf": c_bad, "correct": False}] * n_wrong)


class ForgettingCanaryPromotionGateTests(unittest.TestCase):  # #353
    def setUp(self) -> None:
        self.gate = wl.ForgettingCanaryPromotionGate()
        self.before = _probes(160, 40, 0.8, 0.4)
        self.after = _probes(170, 30, 0.9, 0.3)

    def _eval(self, **over):
        kw = dict(adapter_id="new", symlink="/ad/active", previous_adapter="old",
                  probes_before=self.before, probes_after=self.after, wrong_acc=0)
        kw.update(over)
        return self.gate.evaluate(**kw)

    def test_clean_improvement_promotes(self) -> None:
        r = self._eval()
        self.assertTrue(r["passed"], r["reasons"])
        self.assertLess(r["brier_after"], r["brier_before"])
        self.assertEqual(len(r["plan"]["promote"]), 2)
        self.assertIn("mv -Tf /ad/active.new /ad/active", r["plan"]["promote"])

    def test_wrong_acc_hard_veto(self) -> None:
        r = self._eval(wrong_acc=1)
        self.assertFalse(r["passed"])
        self.assertTrue(any("wrong_acc=1" in x for x in r["reasons"]))
        self.assertEqual(r["plan"]["promote"], ())

    def test_rollback_plan_is_atomic_symlink_swap(self) -> None:
        rb = self._eval(wrong_acc=2)["plan"]["rollback"]
        self.assertTrue(rb["atomic"])
        self.assertEqual(rb["target"], "old")
        self.assertEqual(rb["steps"], ["ln -sfn old /ad/active.new",
                                       "mv -Tf /ad/active.new /ad/active"])

    def test_no_previous_adapter_means_no_rollback_steps(self) -> None:
        rb = self._eval(wrong_acc=1, previous_adapter=None)["plan"]["rollback"]
        self.assertFalse(rb["atomic"])
        self.assertEqual(rb["steps"], [])

    def test_fewer_than_200_probes_blocked(self) -> None:
        r = self._eval(probes_after=self.after[:199], probes_before=self.before)
        self.assertFalse(r["passed"])
        self.assertTrue(any("insufficient_probes" in x for x in r["reasons"]))

    def test_canary_forgetting_blocked(self) -> None:
        worse = _probes(140, 60, 0.9, 0.1)  # accuracy 0.80 -> 0.70 but better calibrated
        r = self._eval(probes_after=worse)
        self.assertFalse(r["passed"])
        self.assertTrue(any("canary_regression" in x for x in r["reasons"]))

    def test_brier_not_improved_blocked(self) -> None:
        r = self._eval(probes_after=self.before)
        self.assertFalse(r["passed"])
        self.assertTrue(any("brier_not_improved" in x for x in r["reasons"]))

    def test_ece_regression_blocked(self) -> None:
        # same accuracy (0.8); Brier improves but calibration regresses (ECE 0 -> 0.1)
        before = [{"conf": 0.8, "correct": i < 160} for i in range(200)]  # calibrated
        after = _probes(160, 40, 1.0, 0.5)
        r = self._eval(probes_before=before, probes_after=after)
        self.assertLess(r["brier_after"], r["brier_before"])
        self.assertFalse(r["passed"])
        self.assertGreater(r["ece_after"], r["ece_before"])
        self.assertTrue(any("ece_regressed" in x for x in r["reasons"]))
        self.assertFalse(any("brier_not_improved" in x for x in r["reasons"]))

    def test_brier_and_ece_math(self) -> None:
        p = [{"conf": 1.0, "correct": True}, {"conf": 0.0, "correct": False}]
        self.assertEqual(wl.ForgettingCanaryPromotionGate.brier(p), 0.0)
        self.assertEqual(wl.ForgettingCanaryPromotionGate.ece(p), 0.0)
        q = [{"conf": 0.5, "correct": True}, {"conf": 0.5, "correct": False}]
        self.assertAlmostEqual(wl.ForgettingCanaryPromotionGate.brier(q), 0.25)
        self.assertAlmostEqual(wl.ForgettingCanaryPromotionGate.ece(q), 0.0)


# ---------------------------------------------------------------------------
class HardNegativeCurriculumSamplerTests(unittest.TestCase):  # #354
    def setUp(self) -> None:
        self.s = wl.HardNegativeCurriculumSampler()
        self.hard = {"id": "h", "error_to_recovery": True, "files_touched": 4}
        self.rescued = {"id": "r", "shadow_rescued_by_sonnet": True, "files_touched": 1}
        self.trivial = {"id": "t", "files_touched": 1}
        self.single_chain = {"id": "m", "error_to_recovery": True, "files_touched": 1}

    def test_weights_are_3x_over_trivial(self) -> None:
        self.assertEqual(self.s.weight(self.hard), 3.0)
        self.assertEqual(self.s.weight(self.rescued), 3.0)
        self.assertEqual(self.s.weight(self.trivial), 1.0)
        self.assertEqual(self.s.weight(self.hard) / self.s.weight(self.trivial), 3.0)

    def test_classification(self) -> None:
        self.assertEqual(self.s.classify(self.hard), "hard_negative")
        self.assertEqual(self.s.classify(self.rescued), "hard_negative")
        self.assertEqual(self.s.classify(self.trivial), "trivial")
        self.assertEqual(self.s.classify(self.single_chain), "medium")
        self.assertEqual(self.s.weight(self.single_chain), 2.0)

    def test_sampling_is_biased_toward_hard(self) -> None:
        pool = [dict(self.hard, id=f"h{i}") for i in range(50)] + \
               [dict(self.trivial, id=f"t{i}") for i in range(50)]
        rng = random.Random(42)
        hard_in_first = 0
        for _ in range(200):
            pick = self.s.sample(pool, 10, rng)
            hard_in_first += sum(1 for e in pick if e["id"].startswith("h"))
        share = hard_in_first / 2000.0
        self.assertGreater(share, 0.6)  # expected ~0.72 vs 0.5 unweighted

    def test_sample_without_replacement_and_bounds(self) -> None:
        pool = [self.hard, self.trivial, self.rescued]
        pick = self.s.sample(pool, 10, random.Random(1))
        self.assertEqual(len(pick), 3)
        self.assertEqual(len({e["id"] for e in pick}), 3)
        self.assertEqual(self.s.sample(pool, 0), [])
        self.assertEqual(self.s.sample([], 5), [])

    def test_stats(self) -> None:
        st = self.s.stats([self.hard, self.rescued, self.trivial, self.trivial])
        self.assertEqual(st["hard_negative"], 2)
        self.assertEqual(st["trivial"], 2)
        self.assertEqual(st["hard_share"], 0.5)


# ---------------------------------------------------------------------------
class RecoveryToContrastiveConverterTests(unittest.TestCase):  # #355
    def setUp(self) -> None:
        self.c = wl.RecoveryToContrastiveConverter()
        self.traj = {"trajectory_id": "t1", "prompt": "fix build", "steps": [
            {"role": "tool", "content": "error[E0308]: mismatched types", "is_error": True},
            {"role": "assistant", "content": "change i32 to u64"},
            {"role": "tool", "content": "build ok", "exit_code": 0},
        ]}

    def test_error_to_success_yields_sft_and_dpo_pair(self) -> None:
        out = self.c.convert([self.traj])
        self.assertEqual(out["converted"], 1)
        sft, dpo = out["sft_batch"][0], out["dpo_batch"][0]
        self.assertEqual(sft["kind"], "clean_recovery")
        self.assertEqual(len(sft["messages"]), 2)  # recovery only, error step excluded
        self.assertEqual(dpo["prompt"], "fix build")
        self.assertEqual(len(dpo["chosen"]), 2)
        self.assertEqual(len(dpo["rejected"]), 1)
        self.assertIn("mismatched types", dpo["rejected"][0]["content"])
        self.assertNotIn("mismatched types", json.dumps(dpo["chosen"]))

    def test_non_error_and_never_recovered_are_skipped(self) -> None:
        clean = {"trajectory_id": "c", "steps": [{"role": "assistant", "content": "ok"}]}
        never = {"trajectory_id": "n", "steps": [
            {"content": "x", "is_error": True}, {"content": "y", "exit_code": 2}]}
        out = self.c.convert([clean, never, {"steps": []}])
        self.assertEqual(out["converted"], 0)
        self.assertEqual(out["dpo_batch"], [])

    def test_secrets_redacted_in_all_batches(self) -> None:
        t = json.loads(json.dumps(self.traj))
        t["steps"][0]["content"] = "auth failed key AKIAABCDEFGHIJKLMNOP"
        t["steps"][1]["content"] = "use token ghp_" + "a" * 30
        out = self.c.convert([t])
        blob = json.dumps(out)
        self.assertNotIn("AKIAABCDEFGHIJKLMNOP", blob)
        self.assertNotIn("ghp_" + "a" * 30, blob)
        self.assertIn("[REDACTED:aws_key]", blob)
        self.assertGreaterEqual(out["redactions"], 2)
        self.assertEqual(wl._find_secrets(blob), [])

    def test_secret_pattern_helpers(self) -> None:
        text, n = wl._redact_secrets("password=hunter2hunter2 and sk-ant-abcdefghijklmn")
        self.assertEqual(n, 2)
        self.assertEqual(wl._find_secrets(text), [])
        self.assertEqual(wl._find_secrets("benign text"), [])


# ---------------------------------------------------------------------------
class QatLoraToNvfp4MergePlannerTests(unittest.TestCase):  # #356
    def setUp(self) -> None:
        self.p = wl.QatLoraToNvfp4MergePlanner()
        self.merge = {"rank": 4, "qat": True, "lora_a_sha256": "a" * 64,
                      "lora_b_sha256": "b" * 64, "quant_scale": 0.25,
                      "base_model": "inkling-2-mini", "acc_fp16": 0.900,
                      "acc_nvfp4": 0.899, "version": 3, "name": "repo-x"}

    def test_within_budget_emits_versioned_manifest(self) -> None:
        r = self.p.plan(self.merge)
        self.assertTrue(r["ok"], r["problems"])
        self.assertLess(r["degradation_pct"], 0.2)
        m = r["manifest"]
        self.assertEqual(m["schema"], "weightlab.nvfp4.checkpoint/1")
        self.assertEqual(m["version"], "v3")
        self.assertEqual(m["format"], "nvfp4")
        self.assertEqual(len(m["content_sha256"]), 32)

    def test_manifest_hash_deterministic_and_content_bound(self) -> None:
        a = self.p.plan(self.merge)["manifest"]["content_sha256"]
        b = self.p.plan(dict(self.merge))["manifest"]["content_sha256"]
        c = self.p.plan(dict(self.merge, version=4))["manifest"]["content_sha256"]
        self.assertEqual(a, b)
        self.assertNotEqual(a, c)

    def test_degradation_over_budget_refused(self) -> None:
        r = self.p.plan(dict(self.merge, acc_nvfp4=0.890))  # 1.11%
        self.assertFalse(r["ok"])
        self.assertFalse(r["within_budget"])
        self.assertIsNone(r["manifest"])

    def test_exactly_at_budget_refused(self) -> None:
        r = self.p.plan(dict(self.merge, acc_fp16=1.0, acc_nvfp4=0.998))
        self.assertFalse(r["within_budget"])  # strictly < 0.2%

    def test_invalid_merge_weights_flagged(self) -> None:
        r = self.p.plan(dict(self.merge, rank=8, qat=False, lora_a_sha256="",
                             quant_scale=0))
        self.assertFalse(r["ok"])
        self.assertEqual(len(r["problems"]), 4)
        self.assertIsNone(r["manifest"])

    def test_zero_baseline_accuracy_refused(self) -> None:
        self.assertFalse(self.p.plan(dict(self.merge, acc_fp16=0.0))["ok"])


# ---------------------------------------------------------------------------
class VramBudgetedTrainConfigTests(unittest.TestCase):  # #357
    def setUp(self) -> None:
        self.v = wl.VramBudgetedTrainConfig()

    def test_small_model_fits_strictly_under_18gb(self) -> None:
        b = self.v.build(params=1_000_000_000)
        self.assertTrue(b["ok"], b["problems"])
        self.assertLess(b["estimate"]["total_gb"], 18.0)
        self.assertEqual(b["config"]["optimizer"], "adamw_8bit")
        self.assertTrue(b["config"]["grad_checkpointing"])
        self.assertIn("never GPU 1", b["config"]["gpu"])

    def test_large_full_finetune_refused(self) -> None:
        b = self.v.build(params=8_000_000_000)
        self.assertFalse(b["ok"])
        self.assertTrue(any(">= budget" in p for p in b["problems"]))

    def test_lora_trainable_subset_makes_8b_unfit_only_by_weights(self) -> None:
        small = self.v.estimate(params=4_000_000_000, trainable_params=40_000_000)
        full = self.v.estimate(params=4_000_000_000)
        self.assertLess(small["total_gb"], full["total_gb"])
        self.assertLess(small["total_gb"], 18.0)

    def test_8bit_adamw_and_checkpointing_save_memory(self) -> None:
        base = self.v.estimate(params=2_000_000_000)
        no8 = self.v.estimate(params=2_000_000_000, use_8bit_adamw=False)
        nock = self.v.estimate(params=2_000_000_000, grad_checkpointing=False)
        self.assertGreater(no8["optimizer_gb"], base["optimizer_gb"])
        self.assertGreater(nock["activation_gb"], base["activation_gb"])

    def test_galore_rank_shrinks_optimizer_state(self) -> None:
        r0 = self.v.estimate(params=2_000_000_000, galore_rank=0)
        r64 = self.v.estimate(params=2_000_000_000, galore_rank=64)
        self.assertLess(r64["optimizer_gb"], r0["optimizer_gb"])
        self.assertGreater(r64["galore_gb"], 0.0)

    def test_selected_rank_always_fits_budget(self) -> None:
        for params in (5e8, 1e9, 2e9, 4e9):
            rank = self.v.select_galore_rank(params=int(params))
            est = self.v.estimate(params=int(params), galore_rank=rank)
            if rank:
                self.assertLess(est["total_gb"], 18.0)

    def test_tight_budget_selects_lower_rank(self) -> None:
        tight = wl.VramBudgetedTrainConfig(vram_budget_gb=5.0)
        loose = wl.VramBudgetedTrainConfig(vram_budget_gb=18.0)
        self.assertLess(tight.select_galore_rank(params=1_000_000_000),
                        loose.select_galore_rank(params=1_000_000_000))

    def test_refuses_without_8bit_or_checkpointing(self) -> None:
        self.assertFalse(self.v.build(params=1_000_000_000, use_8bit_adamw=False)["ok"])
        self.assertFalse(self.v.build(params=1_000_000_000, grad_checkpointing=False)["ok"])

    def test_no_headroom_beside_cere_kv(self) -> None:
        v = wl.VramBudgetedTrainConfig(vram_budget_gb=100.0, cere_kv_reserve_gb=90.0,
                                       gpu_total_gb=96.0)
        b = v.build(params=2_000_000_000)
        self.assertFalse(b["ok"])
        self.assertTrue(any("headroom" in p for p in b["problems"]))


# ---------------------------------------------------------------------------
class FlywheelHyperparamBanditTests(unittest.TestCase):  # #358
    def test_ucb_explores_every_arm_first(self) -> None:
        b = wl.FlywheelHyperparamBandit(mode="ucb")
        seen = set()
        for _ in range(3):
            s = b.suggest()
            seen.add(s["rank"])
            b.update(s, 0.5)
        self.assertEqual(seen, set(wl.BANDIT_ARMS_RANK))

    def test_ucb_converges_to_rewarded_arm(self) -> None:
        b = wl.FlywheelHyperparamBandit(mode="ucb")
        for _ in range(120):
            s = b.suggest()
            b.update(s, 0.9 if s["rank"] == 8 else 0.1)
        picks = [b.suggest()["rank"] for _ in range(1)]
        self.assertEqual(picks, [8])
        self.assertGreater(b._pulls["rank"][8], b._pulls["rank"][4])
        self.assertGreater(b._pulls["rank"][8], b._pulls["rank"][16])

    def test_thompson_mode_suggests_valid_arms_and_learns(self) -> None:
        b = wl.FlywheelHyperparamBandit(mode="thompson", seed=3)
        for _ in range(100):
            s = b.suggest()
            self.assertIn(s["lr"], wl.BANDIT_ARMS_LR)
            self.assertIn(s["dpo_beta"], wl.BANDIT_ARMS_DPO_BETA)
            b.update(s, 0.95 if s["dpo_beta"] == 0.1 else 0.05)
        st = b.stats()["arms"]["dpo_beta"]
        self.assertGreater(st["0.1"]["pulls"], st["0.05"]["pulls"])

    def test_update_credits_all_dimensions_and_clamps(self) -> None:
        b = wl.FlywheelHyperparamBandit()
        b.update({"rank": 16, "lr": 5e-5, "dpo_beta": 0.3}, 7.0)
        self.assertEqual(b._pulls["rank"][16], 1)
        self.assertEqual(b._sums["lr"][5e-5], 1.0)  # clamped to 1
        with self.assertRaises(ValueError):
            b.update({"rank": 32, "lr": 5e-5, "dpo_beta": 0.3}, 0.5)

    def test_invalid_mode(self) -> None:
        with self.assertRaises(ValueError):
            wl.FlywheelHyperparamBandit(mode="greedy")

    def test_reward_from_ledger_rows(self) -> None:
        f = wl.FlywheelHyperparamBandit.reward_from_ledger_rows
        self.assertEqual(f([]), 0.0)
        self.assertEqual(f([{"learning": {}}]), 0.0)
        strong = f([{"learning": {"brier_delta": -0.05, "loss_before": 2.0,
                                  "loss_after": 1.8}}])
        weak = f([{"learning": {"brier_delta": -0.005, "loss_before": 2.0,
                                "loss_after": 1.98}}])
        regress = f([{"learning": {"brier_delta": 0.02, "loss_before": 1.0,
                                   "loss_after": 1.2}}])
        self.assertEqual(strong, 1.0)
        self.assertLess(weak, strong)
        self.assertEqual(regress, 0.0)

    def test_update_from_ledger_uses_rolling_window(self) -> None:
        b = wl.FlywheelHyperparamBandit()
        with tempfile.TemporaryDirectory() as td:
            lp = Path(td) / wl.LEDGER_NAME
            rows = [{"learning": {"brier_delta": -0.05, "loss_before": 2.0, "loss_after": 1.8},
                     "hyperparams": {"rank": 8, "lr": 1e-4, "dpo_beta": 0.1}}]
            lp.write_text("\n".join(json.dumps(r) for r in rows) + "\nnot-json\n")
            res = b.update_from_ledger(lp)
        self.assertEqual(res["rows"], 1)
        self.assertEqual(res["reward"], 1.0)
        self.assertEqual(b._pulls["rank"][8], 1)
        self.assertEqual(b.update_from_ledger(Path("/nonexistent/x.jsonl"))["rows"], 0)


# ---------------------------------------------------------------------------
class FrontierTeacherDistillSelectorTests(unittest.TestCase):  # #359
    def setUp(self) -> None:
        self.sel = wl.FrontierTeacherDistillSelector(weekly_budget=2)
        self.hard = {"trajectory_id": "hard", "teacher_model": "claude-opus-4-6",
                     "teacher_verified": True, "student_failed": True,
                     "difficulty": 0.9, "tool_chain_depth": 8, "teacher_score": 1.0,
                     "student_score": 0.1, "multi_file": True}
        self.mid = {"trajectory_id": "mid", "teacher_model": "claude-sonnet-4-6",
                    "teacher_verified": True, "student_failed": True,
                    "difficulty": 0.3, "tool_chain_depth": 2, "teacher_score": 0.9,
                    "student_score": 0.4}
        self.easy = {"trajectory_id": "easy", "teacher_model": "claude-sonnet-4-6",
                     "teacher_verified": True, "difficulty": 0.05,
                     "teacher_score": 0.7, "student_score": 0.7}

    def test_value_ordering(self) -> None:
        self.assertGreater(self.sel.score(self.hard), self.sel.score(self.mid))
        self.assertGreater(self.sel.score(self.mid), self.sel.score(self.easy))

    def test_unverified_or_non_frontier_teacher_scores_zero(self) -> None:
        self.assertEqual(self.sel.score(dict(self.hard, teacher_verified=False)), 0.0)
        self.assertEqual(self.sel.score(dict(self.hard, teacher_model="gpt-5")), 0.0)

    def test_select_respects_budget_and_min_value(self) -> None:
        out = self.sel.select([self.easy, self.mid, self.hard])
        self.assertEqual([s["trajectory_id"] for s in out["selected"]], ["hard", "mid"])
        self.assertEqual(out["eligible"], 2)  # easy below min_value
        self.assertEqual(out["candidates"], 3)
        self.assertEqual(out["teacher_mix"], {"claude-opus-4-6": 1, "claude-sonnet-4-6": 1})

    def test_budget_truncates_and_targets_listed(self) -> None:
        many = [dict(self.mid, trajectory_id=f"m{i}") for i in range(10)]
        out = self.sel.select(many)
        self.assertEqual(out["selected_count"], 2)
        self.assertEqual(out["targets"], ["inkling-2-mini", "qwen3.5-4b"])

    def test_selection_deterministic_on_ties(self) -> None:
        many = [dict(self.mid, trajectory_id=f"m{i}") for i in (3, 1, 2)]
        out = self.sel.select(many)
        self.assertEqual([s["trajectory_id"] for s in out["selected"]], ["m1", "m2"])

    def test_empty_input(self) -> None:
        out = self.sel.select([])
        self.assertEqual(out["selected_count"], 0)
        self.assertEqual(out["mean_value"], 0.0)


# ---------------------------------------------------------------------------
def _ledger_row(ts: str, pass1=None, tier0=None, brier=None, usd=None) -> dict:
    row: dict = {"schema": "loopgate.rsi.cycle/1", "ts": ts, "learning": {}}
    if pass1 is not None:
        row["pass_at_1"] = pass1
    if tier0 is not None:
        row["local_tier0_pct"] = tier0
    if brier is not None:
        row["learning"]["brier_after"] = brier
    if usd is not None:
        row["usd_per_task"] = usd
    return row


class CompoundingVelocityTrackerTests(unittest.TestCase):  # #360
    def _write(self, td: str, rows: list[dict], junk: bool = True) -> Path:
        lp = Path(td) / wl.LEDGER_NAME
        lines = [json.dumps(r) for r in rows]
        if junk:
            lines.insert(1, "{broken json")
            lines.insert(2, "")
        lp.write_text("\n".join(lines) + "\n")
        return lp

    def test_two_week_deltas(self) -> None:
        rows = [
            _ledger_row("2026-01-05T06:00:00Z", 0.40, 60.0, 0.20, 0.10),
            _ledger_row("2026-01-07T06:00:00Z", 0.44, 62.0, 0.18, 0.09),
            _ledger_row("2026-01-12T06:00:00Z", 0.50, 70.0, 0.14, 0.06),
            _ledger_row("2026-01-14T06:00:00Z", 0.54, 72.0, 0.12, 0.05),
        ]
        with tempfile.TemporaryDirectory() as td:
            rep = wl.CompoundingVelocityTracker(self._write(td, rows)).report()
        v = rep["velocity"]
        self.assertEqual(rep["weeks"], 2)
        self.assertEqual(rep["cycles"], 4)
        # medians: wk1 pass=.42 tier0=61 brier=.19 usd=.095 ; wk2 .52 71 .13 .055
        self.assertAlmostEqual(v["delta_pass_at_1_per_week"], 0.10, places=5)
        self.assertAlmostEqual(v["delta_local_tier0_pct_per_week"], 10.0, places=5)
        self.assertAlmostEqual(v["delta_brier_per_week"], -0.06, places=5)
        self.assertAlmostEqual(v["delta_usd_per_task_per_week"], -0.04, places=5)
        self.assertTrue(rep["compounding_ok"])

    def test_least_squares_over_three_weeks(self) -> None:
        rows = [_ledger_row("2026-01-05T00:00:00Z", pass1=0.30),
                _ledger_row("2026-01-12T00:00:00Z", pass1=0.40),
                _ledger_row("2026-01-19T00:00:00Z", pass1=0.60)]
        with tempfile.TemporaryDirectory() as td:
            rep = wl.CompoundingVelocityTracker(self._write(td, rows, junk=False)).report()
        self.assertEqual(rep["weeks"], 3)
        self.assertAlmostEqual(rep["velocity"]["delta_pass_at_1_per_week"], 0.15, places=5)

    def test_regression_reported_negative_and_not_compounding(self) -> None:
        rows = [_ledger_row("2026-01-05T00:00:00Z", 0.60, brier=0.10),
                _ledger_row("2026-01-12T00:00:00Z", 0.50, brier=0.15)]
        with tempfile.TemporaryDirectory() as td:
            rep = wl.CompoundingVelocityTracker(self._write(td, rows, junk=False)).report()
        self.assertLess(rep["velocity"]["delta_pass_at_1_per_week"], 0)
        self.assertGreater(rep["velocity"]["delta_brier_per_week"], 0)
        self.assertFalse(rep["compounding_ok"])

    def test_single_week_and_missing_metrics_are_none(self) -> None:
        rows = [_ledger_row("2026-01-05T00:00:00Z", 0.4),
                _ledger_row("2026-01-06T00:00:00Z", 0.5)]
        with tempfile.TemporaryDirectory() as td:
            rep = wl.CompoundingVelocityTracker(self._write(td, rows, junk=False)).report()
        self.assertEqual(rep["weeks"], 1)
        self.assertIsNone(rep["velocity"]["delta_pass_at_1_per_week"])
        self.assertIsNone(rep["velocity"]["delta_usd_per_task_per_week"])
        self.assertFalse(rep["compounding_ok"])

    def test_missing_ledger_and_bad_timestamps(self) -> None:
        rep = wl.CompoundingVelocityTracker(Path("/nonexistent/ledger.jsonl")).report()
        self.assertEqual(rep["cycles"], 0)
        self.assertEqual(rep["weeks"], 0)
        with tempfile.TemporaryDirectory() as td:
            lp = self._write(td, [_ledger_row("not-a-date", 0.5), {"pass_at_1": 0.6}],
                             junk=False)
            self.assertEqual(wl.CompoundingVelocityTracker(lp).report()["weeks"], 0)

    def test_brier_falls_back_to_before(self) -> None:
        row = {"ts": "2026-01-05T00:00:00Z", "learning": {"brier_before": 0.3}}
        self.assertEqual(wl.CompoundingVelocityTracker._metric(row, "brier"), 0.3)

    def test_iso_week_bucketing(self) -> None:
        self.assertEqual(wl.CompoundingVelocityTracker._week("2026-01-05T00:00:00Z"), "2026-W02")
        self.assertEqual(wl.CompoundingVelocityTracker._week("2026-01-11T23:59:59+00:00"),
                         "2026-W02")


# ---------------------------------------------------------------------------
class CliTests(unittest.TestCase):
    def _run(self, *argv: str) -> tuple[int, str]:
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = wl.main(list(argv))
        return rc, buf.getvalue()

    def test_self_test_all_items_pass(self) -> None:
        rc, out = self._run("--self-test")
        data = json.loads(out)
        self.assertEqual(rc, 0)
        self.assertTrue(data["ok"])
        self.assertEqual(sorted(data["checks"]), [str(i) for i in range(351, 361)])
        self.assertTrue(all(data["checks"].values()), data["checks"])

    def test_summary_json(self) -> None:
        rc, out = self._run("--summary")
        data = json.loads(out)
        self.assertEqual(rc, 0)
        self.assertEqual(data["pillar"], 6)
        self.assertEqual(data["items"], "351-360")
        self.assertTrue(data["self_test_ok"])
        self.assertEqual(data["targets"]["train_vram_budget_gb"], 18.0)
        self.assertEqual(len(data["components"]), 10)
        self.assertIn("GPU 0 only", data["gpu_policy"])

    def test_no_args_prints_help(self) -> None:
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = wl.main([])
        self.assertEqual(rc, 0)
        self.assertIn("--self-test", buf.getvalue())

    def test_items_map_complete(self) -> None:
        self.assertEqual(sorted(wl.ITEMS), [str(i) for i in range(351, 361)])
        for name in wl.ITEMS.values():
            self.assertTrue(hasattr(wl, name), name)


if __name__ == "__main__":
    unittest.main()
