#!/usr/bin/env python3
"""Tests for Pillar 6 #251-#260 (distillation_v2_p251_260)."""

from __future__ import annotations

import ast
import json
import math
import os
import subprocess
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import distillation_v2_p251_260 as d  # noqa: E402


CLAMP = (
    "def clamp(x, lo, hi):\n"
    "    if x is None:\n"
    "        return lo\n"
    "    if x < lo:\n"
    "        return lo\n"
    "    if x > hi:\n"
    "        return hi\n"
    "    return x + 0\n"
)


# ==========================================================================
# #251
# ==========================================================================
class TestMutatorCurriculum(unittest.TestCase):
    def setUp(self):
        self.cur = d.AxonMutatorCurriculum()

    def test_off_by_one(self):
        muts = self.cur.mutate(CLAMP, "off_by_one")
        self.assertTrue(muts)
        self.assertTrue(any("x <= lo" in m for m in muts))
        for m in muts:
            ast.parse(m)

    def test_inverted_condition(self):
        muts = self.cur.mutate(CLAMP, "inverted_condition")
        self.assertTrue(any("x >= lo" in m for m in muts))

    def test_missing_null_guard(self):
        muts = self.cur.mutate(CLAMP, "missing_null_guard")
        self.assertTrue(muts)
        self.assertNotIn("return lo\n    if x < lo", muts[0].replace("pass", ""))
        self.assertIn("pass", muts[0])

    def test_swapped_operator(self):
        muts = self.cur.mutate(CLAMP, "swapped_operator")
        self.assertTrue(any("x - 0" in m for m in muts))

    def test_sql_tautology(self):
        sql = "q = 'SELECT * FROM t WHERE id = 5;'\n"
        muts = self.cur.mutate(sql, "sql_tautology")
        self.assertEqual(len(muts), 1)
        self.assertIn("OR 1=1", muts[0])

    def test_sql_not_injected_into_non_sql(self):
        self.assertEqual(self.cur.mutate("x = 1\n", "sql_tautology"), [])

    def test_unknown_class_raises(self):
        with self.assertRaises(ValueError):
            self.cur.mutate(CLAMP, "nope")

    def test_pairs_shape_and_zero_cost(self):
        pairs = self.cur.generate_pairs(CLAMP, "FIX", "ORACLE")
        self.assertTrue(pairs)
        for p in pairs:
            self.assertEqual(set(["mutated_code", "original_fix", "test_oracle",
                                  "bug_class"]) - set(p), set())
            self.assertEqual(p["original_fix"], "FIX")
            self.assertEqual(p["test_oracle"], "ORACLE")
            self.assertEqual(p["teacher_cost_usd"], 0.0)
            self.assertTrue(p["verified"])
            self.assertNotEqual(p["mutated_code"], CLAMP)

    def test_all_bug_classes_covered(self):
        pairs = self.cur.generate_pairs(CLAMP, "F", "O")
        pairs += self.cur.generate_pairs(
            "q = 'SELECT 1 FROM t WHERE a = 1'\n", "F", "O", ["sql_tautology"])
        self.assertEqual({p["bug_class"] for p in pairs}, set(d.AxonMutatorCurriculum.BUG_CLASSES))

    def test_oracle_rejects_unparseable_and_identical(self):
        self.assertFalse(d.AxonMutatorCurriculum.default_oracle("def (:", CLAMP))
        self.assertFalse(d.AxonMutatorCurriculum.default_oracle(CLAMP, CLAMP))
        self.assertTrue(d.AxonMutatorCurriculum.default_oracle("x = 2", "x = 1"))

    def test_custom_oracle_filters(self):
        cur = d.AxonMutatorCurriculum(oracle=lambda m, o: False)
        self.assertEqual(cur.generate_pairs(CLAMP, "F", "O"), [])
        self.assertGreater(cur.stats["rejected_by_oracle"], 0)
        self.assertEqual(cur.stats["kept"], 0)

    def test_deterministic(self):
        a = d.AxonMutatorCurriculum().generate_pairs(CLAMP, "F", "O")
        b = d.AxonMutatorCurriculum().generate_pairs(CLAMP, "F", "O")
        self.assertEqual(a, b)

    def test_regex_fallback_for_unparseable_source(self):
        src = "if (a < b) {\n  return 1;\n}\n"
        muts = self.cur.mutate(src, "off_by_one")
        self.assertTrue(any("<=" in m for m in muts))
        self.assertGreaterEqual(self.cur.stats["unparseable"], 1)


# ==========================================================================
# #252
# ==========================================================================
class TestPrmLabeler(unittest.TestCase):
    def setUp(self):
        self.lab = d.ExecutionTracePrmLabeler()

    def test_progress_5_2_0_with_terminal_bonus(self):
        out = self.lab.label_trace([
            {"errors": 5}, {"errors": 2}, {"errors": 0, "wrong_acc": 0}])
        rewards = [l["reward"] for l in out["labels"]]
        self.assertEqual(rewards[1], 1.0)
        self.assertEqual(rewards[2], 1.0 + 2.0)
        self.assertTrue(out["verified"])
        self.assertEqual(out["trajectory_reward"], sum(rewards))

    def test_regression_negative(self):
        out = self.lab.label_trace([{"errors": 2}, {"errors": 4}])
        self.assertEqual(out["labels"][1]["reward"], -1.0)
        self.assertFalse(out["verified"])

    def test_plateau_neutral(self):
        self.assertEqual(self.lab.label_step(3, 3), 0.0)

    def test_no_bonus_without_wrong_acc_zero(self):
        out = self.lab.label_trace([{"errors": 1}, {"errors": 0, "wrong_acc": 1}])
        self.assertFalse(out["verified"])
        self.assertEqual(out["labels"][1]["reward"], 1.0)

    def test_bonus_only_on_terminal_step(self):
        out = self.lab.label_trace([{"errors": 3, "wrong_acc": 0}, {"errors": 1}])
        self.assertFalse(out["labels"][0]["verified"])

    def test_empty_trace(self):
        out = self.lab.label_trace([])
        self.assertEqual(out["labels"], [])
        self.assertFalse(out["verified"])

    def test_training_rows(self):
        rows = self.lab.to_training_rows(
            [{"errors": 5, "action": "a"}, {"errors": 0, "action": "b", "wrong_acc": 0}],
            prompt="fix")
        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[1]["action"], "b")
        self.assertTrue(rows[1]["verified"])
        self.assertEqual(rows[0]["prompt"], "fix")

    def test_custom_rewards(self):
        lab = d.ExecutionTracePrmLabeler(progress_reward=0.5, regression_penalty=-2.0)
        self.assertEqual(lab.label_step(2, 1), 0.5)
        self.assertEqual(lab.label_step(1, 2), -2.0)


# ==========================================================================
# #253
# ==========================================================================
class TestDivergentSpans(unittest.TestCase):
    def test_identical_has_no_spans(self):
        dd = d.OnPolicyDivergentSpanDistiller()
        res = dd.distill("a b c d", "a b c d")
        self.assertEqual(res["spans"], [])
        self.assertEqual(res["divergence_ratio"], 0.0)

    def test_extracts_only_divergent_with_context(self):
        student = " ".join("tok%d" % i for i in range(40))
        teacher_tokens = student.split()
        teacher_tokens[20] = "FIXED"
        dd = d.OnPolicyDivergentSpanDistiller(context_window=2)
        res = dd.distill(student, " ".join(teacher_tokens))
        self.assertEqual(len(res["spans"]), 1)
        sp = res["spans"][0]
        self.assertEqual((sp["start"], sp["end"]), (18, 23))
        self.assertIn("tok20", sp["tokens"])
        self.assertLessEqual(res["supervised_ratio"], 0.15)
        self.assertGreaterEqual(dd.efficiency(res), 5.0)

    def test_multiple_spans_not_merged_when_far(self):
        s = [("t%d" % i) for i in range(60)]
        t = list(s)
        t[5] = "X"
        t[50] = "Y"
        dd = d.OnPolicyDivergentSpanDistiller(context_window=1)
        res = dd.distill(" ".join(s), " ".join(t))
        self.assertEqual(len(res["spans"]), 2)

    def test_adjacent_spans_merge(self):
        s = [("t%d" % i) for i in range(20)]
        t = list(s)
        t[5] = "X"
        t[8] = "Y"
        dd = d.OnPolicyDivergentSpanDistiller(context_window=2)
        res = dd.distill(" ".join(s), " ".join(t))
        self.assertEqual(len(res["spans"]), 1)

    def test_examples_carry_teacher_reference(self):
        dd = d.OnPolicyDivergentSpanDistiller()
        res = dd.distill("return a + b", "return a - b")
        self.assertTrue(res["examples"])
        self.assertIn("-", res["examples"][0]["teacher_reference"])

    def test_zero_context(self):
        dd = d.OnPolicyDivergentSpanDistiller(context_window=0)
        res = dd.distill("a b c d e", "a b X d e")
        self.assertEqual(res["kept_tokens"], 1)

    def test_tokenize(self):
        self.assertEqual(d.OnPolicyDivergentSpanDistiller.tokenize("f(x)+1"),
                         ["f", "(", "x", ")", "+", "1"])


# ==========================================================================
# #254
# ==========================================================================
class TestTrajectoryCompressor(unittest.TestCase):
    def _traj(self):
        return [
            {"tool": "grep", "args": {"p": "foo"}, "turn": 1, "observation": "0 matches"},
            {"tool": "grep", "args": {"p": "bar"}, "turn": 2, "observation": "No match found"},
            {"tool": "read", "args": {"f": "a.py"}, "turn": 3, "observation": "body"},
            {"tool": "read", "args": {"f": "a.py"}, "turn": 4, "observation": "body"},
            {"tool": "edit", "args": {"f": "a.py"}, "turn": 5,
             "observation": {"error": "old_string not unique"}},
            {"tool": "edit", "args": {"f": "a.py"}, "turn": 6,
             "observation": {"ok": True}, "verified": True},
            {"tool": "bash", "args": {"c": "pytest"}, "turn": 7, "observation": "1 passed"},
        ]

    def test_strips_dead_ends_dups_and_failed_edits(self):
        out = d.TrajectoryCompressor().compress(self._traj())
        self.assertEqual(out["dropped"]["dead_end_grep"], 2)
        self.assertEqual(out["dropped"]["duplicate_read"], 1)
        self.assertEqual(out["dropped"]["failed_edit"], 1)

    def test_compressed_to_at_most_three_turns(self):
        out = d.TrajectoryCompressor().compress(self._traj())
        self.assertLessEqual(out["n_turns"], 3)
        self.assertGreaterEqual(out["n_turns"], 2)
        self.assertGreater(out["compression_ratio"], 2.0)

    def test_final_verified_edit_preserved(self):
        out = d.TrajectoryCompressor().compress(self._traj())
        edits = [t for t in out["turns"] if t["tool"] == "edit"]
        self.assertEqual(len(edits), 1)
        self.assertTrue(edits[0]["verified"])
        self.assertEqual(edits[0]["turn"], 6)

    def test_failed_edit_never_survives(self):
        out = d.TrajectoryCompressor().compress(self._traj())
        for t in out["turns"]:
            self.assertNotIn("error", t.get("observation") if isinstance(
                t.get("observation"), dict) else {})

    def test_successful_grep_kept(self):
        traj = [{"tool": "grep", "args": {"p": "x"}, "observation": "a.py:1:x"},
                {"tool": "edit", "args": {"f": "a.py"}, "observation": {"ok": True},
                 "verified": True}]
        out = d.TrajectoryCompressor().compress(traj)
        self.assertEqual(out["n_turns"], 2)

    def test_empty(self):
        out = d.TrajectoryCompressor().compress([])
        self.assertEqual(out["n_turns"], 0)

    def test_order_preserved(self):
        out = d.TrajectoryCompressor().compress(self._traj())
        turns = [t["turn"] for t in out["turns"]]
        self.assertEqual(turns, sorted(turns))


# ==========================================================================
# #255
# ==========================================================================
class TestQatSimulator(unittest.TestCase):
    def test_roundtrip_error_bounded(self):
        q = d.QatLoraQuantSimulator("nvfp4", group_size=8)
        w = [math.sin(i) for i in range(64)]
        err = q.round_trip_error(w)
        self.assertEqual(err["n"], 64)
        self.assertGreater(err["mse"], 0.0)
        self.assertLess(err["max_abs"], 0.2)
        self.assertGreater(err["sqnr_db"], 10.0)

    def test_fp8_more_precise_than_nvfp4(self):
        w = [math.sin(i * 0.37) for i in range(128)]
        e4 = d.QatLoraQuantSimulator("nvfp4", 16).round_trip_error(w)["mse"]
        e8 = d.QatLoraQuantSimulator("fp8", 16).round_trip_error(w)["mse"]
        self.assertLess(e8, e4)

    def test_absmax_scale_per_group(self):
        q = d.QatLoraQuantSimulator("nvfp4", group_size=2)
        self.assertEqual(q.group_scales([1.0, -4.0, 0.5, 0.25]), [4.0, 0.5])

    def test_zero_group_scale_safe(self):
        q = d.QatLoraQuantSimulator("nvfp4", group_size=4)
        self.assertEqual(q.fake_quantize([0.0] * 4), [0.0] * 4)

    def test_extremes_exact(self):
        q = d.QatLoraQuantSimulator("nvfp4", group_size=4)
        out = q.fake_quantize([1.0, -1.0, 0.0, 0.5])
        self.assertAlmostEqual(out[0], 1.0)
        self.assertAlmostEqual(out[1], -1.0)

    def test_fake_quantize_idempotent(self):
        q = d.QatLoraQuantSimulator("nvfp4", group_size=8)
        w = [math.cos(i) for i in range(32)]
        once = q.fake_quantize(w)
        twice = q.fake_quantize(once)
        for a, b in zip(once, twice):
            self.assertAlmostEqual(a, b, places=9)

    def test_quantize_codes_in_range(self):
        q = d.QatLoraQuantSimulator("nvfp4", group_size=8)
        codes = q.quantize([math.sin(i) for i in range(32)])
        self.assertTrue(all(-7 <= c <= 7 for c in codes))

    def test_empty(self):
        self.assertEqual(d.QatLoraQuantSimulator().round_trip_error([])["n"], 0)

    def test_bad_format(self):
        with self.assertRaises(ValueError):
            d.QatLoraQuantSimulator("fp3")

    def test_lora_fold_in_zero_drop(self):
        q = d.QatLoraQuantSimulator("nvfp4", group_size=4)
        base = [[0.5, -0.25, 0.1, 0.9], [0.3, 0.2, -0.8, 0.05]]
        a = [[0.1, 0.0, 0.2, 0.0], [0.0, 0.1, 0.0, 0.2], [0.1, 0.1, 0.0, 0.0], [0.0, 0.0, 0.1, 0.1]]
        b = [[0.05, 0.0, 0.0, 0.0], [0.0, 0.05, 0.0, 0.0]]
        # b is 2x4 -> rank 4 columns needed: build explicitly
        b = [[0.05, 0.0, 0.02, 0.0], [0.0, 0.05, 0.0, 0.02]]
        res = q.fold_lora(base, a, b, alpha=8.0, rank=4)
        self.assertEqual(res["shape"], [2, 4])
        self.assertEqual(res["rank"], 4)
        self.assertEqual(len(res["quantized"]), 8)
        self.assertTrue(res["zero_drop"])
        # merged weight reflects the delta
        self.assertNotEqual(res["merged"], base)


# ==========================================================================
# #256
# ==========================================================================
class TestHardNegativeMiner(unittest.TestCase):
    def rec(self, **kw):
        base = {"prompt": "fix it", "local_rejected": "bad patch",
                "frontier_chosen": "good patch", "margin": 0.5, "repo": "axon"}
        base.update(kw)
        return base

    def test_dpo_triple(self):
        rows = d.PostCriticHardNegativeMiner().mine([self.rec()])
        self.assertEqual(len(rows), 1)
        r = rows[0]
        self.assertEqual((r["prompt"], r["chosen"], r["rejected"]),
                         ("fix it", "good patch", "bad patch"))

    def test_kto_unpaired(self):
        rows = d.PostCriticHardNegativeMiner().mine([self.rec()], mode="kto")
        self.assertEqual(len(rows), 2)
        self.assertEqual({r["label"] for r in rows}, {True, False})
        self.assertEqual(rows[0]["pair_id"], rows[1]["pair_id"])

    def test_filters(self):
        m = d.PostCriticHardNegativeMiner()
        recs = [
            self.rec(),
            self.rec(local_rejected="same", frontier_chosen="same"),
            self.rec(margin=0.01),
            self.rec(local_rejected=""),
            self.rec(frontier_chosen=None),
            self.rec(critic_agreed=True),
            self.rec(local_rejected="x" * 5000, frontier_chosen="y"),
        ]
        rows = m.mine(recs)
        self.assertEqual(len(rows), 1)
        for key in ("identical", "low_margin", "critic_agreed", "len_ratio"):
            self.assertIn(key, m.rejected)
        self.assertEqual(m.rejected["missing:local_rejected"], 1)
        self.assertEqual(m.rejected["missing:frontier_chosen"], 1)

    def test_jsonl_roundtrip(self):
        text = d.PostCriticHardNegativeMiner().to_jsonl([self.rec()])
        parsed = [json.loads(l) for l in text.splitlines()]
        self.assertEqual(parsed[0]["chosen"], "good patch")

    def test_read_from_file(self):
        with tempfile.TemporaryDirectory() as td:
            p = os.path.join(td, "esc.jsonl")
            with open(p, "w") as fh:
                fh.write(json.dumps(self.rec()) + "\n\nnot json\n")
                fh.write(json.dumps(self.rec(prompt="two")) + "\n")
            m = d.PostCriticHardNegativeMiner()
            out = m.mine_file(p)
            self.assertEqual(out["n_pairs"], 2)
            self.assertEqual(out["rejected"].get("malformed_json"), 1)

    def test_read_from_fusen_post_critic_env_file(self):
        with tempfile.TemporaryDirectory() as td:
            p = os.path.join(td, "pc.jsonl")
            with open(p, "w") as fh:
                fh.write(json.dumps(self.rec()) + "\n")
            out = d.PostCriticHardNegativeMiner().mine_file(
                env={"FUSEN_POST_CRITIC": p})
            self.assertEqual(out["n_pairs"], 1)

    def test_read_from_inline_json_env(self):
        env = {"FUSEN_POST_CRITIC": json.dumps([self.rec(), self.rec(prompt="b")])}
        out = d.PostCriticHardNegativeMiner().mine_file(env=env)
        self.assertEqual(out["n_pairs"], 2)

    def test_no_source(self):
        out = d.PostCriticHardNegativeMiner().mine_file(env={})
        self.assertEqual(out["n_pairs"], 0)

    def test_non_dict_records_skipped(self):
        self.assertEqual(d.PostCriticHardNegativeMiner().mine(["x", 1, None]), [])


# ==========================================================================
# #257
# ==========================================================================
class TestTinyPrmRouter(unittest.TestCase):
    def setUp(self):
        self.kd = d.TinyPrmRouterDistiller(temperature=2.0)

    def test_softmax_sums_to_one(self):
        p = self.kd.softmax([1.0, 2.0, 3.0], 2.0)
        self.assertAlmostEqual(sum(p), 1.0)

    def test_temperature_softens(self):
        hot = d.TinyPrmRouterDistiller.softmax([3.0, 0.0], 1.0)
        soft = d.TinyPrmRouterDistiller.softmax([3.0, 0.0], 4.0)
        self.assertLess(max(soft), max(hot))

    def test_kl_zero_for_identical(self):
        loss = self.kd.distill_loss([2.0, -1.0], [2.0, -1.0])
        self.assertAlmostEqual(loss["kl"], 0.0, places=9)

    def test_kl_positive_and_grows_with_mismatch(self):
        near = self.kd.distill_loss([2.0, -1.0], [1.8, -0.9])["kl"]
        far = self.kd.distill_loss([2.0, -1.0], [-2.0, 1.0])["kl"]
        self.assertGreater(near, 0.0)
        self.assertGreater(far, near)

    def test_kl_matches_manual(self):
        t, s = [2.0, 0.0], [0.0, 0.0]
        p = d.TinyPrmRouterDistiller.softmax(t, 2.0)
        manual = sum(pi * math.log(pi / 0.5) for pi in p) * 4.0
        self.assertAlmostEqual(self.kd.distill_loss(t, s)["kl"], manual, places=9)

    def test_teacher_label(self):
        self.assertEqual(self.kd.distill_loss([3.0, 0.0], [0.0, 0.0])["teacher_label"],
                         "escalate")
        self.assertEqual(self.kd.distill_loss([0.0, 3.0], [0.0, 0.0])["teacher_label"],
                         "local")

    def test_length_mismatch(self):
        with self.assertRaises(ValueError):
            self.kd.distill_loss([1.0], [1.0, 2.0])

    def test_bad_temperature(self):
        with self.assertRaises(ValueError):
            d.TinyPrmRouterDistiller(temperature=0)

    def test_budget_latency_and_vram(self):
        b = self.kd.budget("0.6B")
        self.assertGreaterEqual(b["expected_latency_ms"], 2.0)
        self.assertLessEqual(b["expected_latency_ms"], 4.0)
        self.assertGreaterEqual(b["vram_saved_gb"], 5.0)
        b15 = self.kd.budget("1.5B")
        self.assertLessEqual(b15["expected_latency_ms"], 4.0)
        self.assertGreaterEqual(b15["vram_saved_gb"], 5.0)
        with self.assertRaises(ValueError):
            self.kd.budget("70B")

    def test_training_spec(self):
        spec = self.kd.training_spec("1.5B")
        self.assertEqual(spec["teacher"], "Qwen3.5-4B")
        self.assertEqual(spec["max_new_tokens"], 1)
        self.assertEqual(spec["objective"], "kl_distill")
        self.assertEqual(spec["student"], "1.5B")
        json.dumps(spec)

    def test_calibration_drift(self):
        self.assertGreater(self.kd.calibration_drift([4.0, 0.0]), 0.0)


# ==========================================================================
# #258
# ==========================================================================
class TestPerRepoAdapters(unittest.TestCase):
    def setUp(self):
        self.mgr = d.PerRepoMicroAdapterManager()

    def test_default_repos_registered(self):
        self.assertEqual(set(self.mgr.adapters), {"axon", "ai-cere", "micode", "harnessbench"})

    def test_rank4_manifest_and_size(self):
        for repo, man in self.mgr.adapters.items():
            self.assertEqual(man["rank"], 4)
            self.assertEqual(man["swap_class"], "EditSwap")
            self.assertTrue(man["within_budget"])
            self.assertLessEqual(man["size_bytes"], 8 * 1024 * 1024)
            self.assertIn(repo, man["adapter"])

    def test_manifest_deterministic(self):
        self.assertEqual(self.mgr.manifest("axon"), self.mgr.manifest("axon"))

    def test_oversized_rank_flagged(self):
        self.assertFalse(self.mgr.manifest("axon", rank=512)["within_budget"])

    def test_incremental_extraction(self):
        commits = [{"sha": "a", "ts": "2026-01-01", "diff": "+1"},
                   {"sha": "b", "ts": "2026-02-01", "diff": "+2"},
                   {"sha": "c", "ts": "2026-03-01", "diff": "  "}]
        first = self.mgr.extract_commit_dataset("axon", commits)
        self.assertEqual(first["n_new"], 2)
        self.assertEqual(first["watermark"], "2026-03-01")
        commits.append({"sha": "e", "ts": "2026-04-01", "diff": "+3"})
        second = self.mgr.extract_commit_dataset("axon", commits, since=first["watermark"])
        self.assertEqual([r["commit"] for r in second["rows"]], ["e"])
        self.assertEqual(self.mgr.adapters["axon"]["dataset_rows"], 3)

    def test_extraction_registers_unknown_repo(self):
        out = self.mgr.extract_commit_dataset("newrepo", [{"ts": "1", "diff": "+x"}])
        self.assertEqual(out["n_new"], 1)
        self.assertIn("newrepo", self.mgr.adapters)

    def test_route_and_hot_swap(self):
        self.assertEqual(self.mgr.route("micode"), "editswap-micode-r4")
        res = self.mgr.hot_swap("micode", "editswap-micode-r4-v2")
        self.assertTrue(res["swapped"])
        self.assertEqual(self.mgr.route("micode"), "editswap-micode-r4-v2")
        self.assertFalse(self.mgr.hot_swap("micode", "editswap-micode-r4-v2")["swapped"])
        self.assertIsNone(self.mgr.route("unknown"))

    def test_hot_swap_unknown_repo(self):
        with self.assertRaises(KeyError):
            self.mgr.hot_swap("nope", "x")

    def test_route_table(self):
        table = self.mgr.route_table()
        self.assertEqual(len(table["routes"]), 4)
        self.assertTrue(table["all_within_budget"])
        self.assertEqual(table["base_model"], "inkling-7b-nvfp4")
        json.dumps(table)


# ==========================================================================
# #259
# ==========================================================================
class TestWasmOracleGenerator(unittest.TestCase):
    def test_deterministic_for_seed(self):
        a = d.WasmOracleSyntheticGenerator(seed=1).batch(30)
        b = d.WasmOracleSyntheticGenerator(seed=1).batch(30)
        self.assertEqual(a, b)

    def test_different_seeds_differ(self):
        a = d.WasmOracleSyntheticGenerator(seed=1).batch(30)
        b = d.WasmOracleSyntheticGenerator(seed=2).batch(30)
        self.assertNotEqual(a, b)

    def test_all_families_present_and_zero_cost(self):
        items = d.WasmOracleSyntheticGenerator().batch(30)
        self.assertEqual({i["family"] for i in items}, {"math", "bit_logic", "sql"})
        self.assertTrue(all(i["teacher_cost_usd"] == 0.0 for i in items))

    def test_family_filter(self):
        items = d.WasmOracleSyntheticGenerator().batch(10, families=["sql"])
        self.assertTrue(all(i["family"] == "sql" for i in items))

    def test_unknown_family(self):
        with self.assertRaises(ValueError):
            d.WasmOracleSyntheticGenerator().batch(3, families=["zzz"])

    def test_math_oracle_exact(self):
        for it in d.WasmOracleSyntheticGenerator(seed=3).batch(60, families=["math"]):
            if it["kind"] == "gcd":
                a, b = [int(x) for x in it["prompt"][len("Compute gcd("):-1].split(",")]
                self.assertEqual(it["answer"], math.gcd(a, b))
            elif it["kind"] == "modpow":
                head = it["prompt"].replace("Compute ", "")
                base, rest = head.split("^")
                e, m = rest.split(" mod ")
                self.assertEqual(it["answer"], pow(int(base), int(e), int(m)))
            elif it["kind"] == "linear":
                a, rest = it["prompt"].replace("Solve for x: ", "").split("*x + ")
                b, rhs = rest.split(" = ")
                self.assertEqual(int(a) * it["answer"] + int(b), int(rhs))
            else:
                expr = it["prompt"].replace("Evaluate exactly: ", "")
                self.assertEqual(it["answer"], eval(expr, {"__builtins__": {}}))

    def test_bit_oracle_exact(self):
        for it in d.WasmOracleSyntheticGenerator(seed=4).batch(60, families=["bit_logic"]):
            p = it["prompt"]
            if it["kind"] == "popcount":
                n = int(p.split()[-1])
                self.assertEqual(it["answer"], bin(n).count("1"))
            elif it["kind"] == "shift":
                a, s = p.replace("Compute (", "").split(") &")[0].split(" << ")
                self.assertEqual(it["answer"], (int(a) << int(s)) & 0xFFFF)
            else:
                _, a, op, b = p.split()
                a, b = int(a), int(b)
                want = {"AND": a & b, "OR": a | b, "XOR": a ^ b}[op]
                self.assertEqual(it["answer"], want)

    def test_sql_oracle_matches_sqlite(self):
        import sqlite3
        for it in d.WasmOracleSyntheticGenerator(seed=5).batch(40, families=["sql"]):
            con = sqlite3.connect(":memory:")
            con.execute("CREATE TABLE %s (%s INTEGER)" % (it["table"], it["column"]))
            con.executemany("INSERT INTO %s VALUES (?)" % it["table"],
                            [(r,) for r in it["rows"]])
            query = it["prompt"].split("SQL: ")[1].split(" —")[0]
            got = con.execute(query).fetchone()[0]
            self.assertEqual(it["answer"], 0 if got is None else got, query)
            con.close()

    def test_verify(self):
        gen = d.WasmOracleSyntheticGenerator()
        it = gen.batch(1)[0]
        self.assertTrue(gen.verify(it, it["answer"]))
        self.assertFalse(gen.verify(it, it["answer"] + 1))

    def test_unique_ids_mostly_and_jsonl(self):
        gen = d.WasmOracleSyntheticGenerator()
        items = gen.batch(20)
        parsed = [json.loads(l) for l in gen.to_jsonl(items).splitlines()]
        self.assertEqual(len(parsed), 20)
        self.assertTrue(all("id" in p for p in parsed))


# ==========================================================================
# #260
# ==========================================================================
class TestForgettingCanary(unittest.TestCase):
    def setUp(self):
        self.gate = d.CatastrophicForgettingCanaryGate()
        self.probes = self.gate.probe_set()["probes"]

    def _run(self, ok=lambda p: True, tokens=lambda p: 100):
        return self.gate.score([{"id": p["id"], "domain": p["domain"], "ok": ok(p),
                                 "tokens": tokens(p)} for p in self.probes])

    def test_probe_set_is_100_plus_100(self):
        ps = self.gate.probe_set()
        self.assertEqual(ps["n_core"], 100)
        self.assertEqual(ps["n_repo"], 100)
        self.assertEqual(ps["n_probes"], 200)
        self.assertEqual(sum(1 for p in ps["probes"] if p["scope"] == "repo"), 100)

    def test_identical_passes(self):
        res = self.gate.gate("c", self._run(), self._run())
        self.assertTrue(res["pass"])
        self.assertEqual(res["decision"], "ALLOW")
        self.assertTrue(res["fold_in_allowed"])

    def test_single_probe_drop_blocks(self):
        # one miss in a 25-probe domain = 4% > 0.5%
        after = self._run(ok=lambda p: p["id"] != "core-000")
        res = self.gate.gate("c", self._run(), after)
        self.assertTrue(res["blocked"])
        self.assertEqual(res["decision"], "BLOCK")
        self.assertEqual(res["violations"][0]["kind"], "domain_drop")

    def test_tiny_drop_within_tolerance_allowed(self):
        before = {"domains": {"a": 1.0}, "median_tokens": {"a": 100.0}, "n": 1000}
        after = {"domains": {"a": 0.996}, "median_tokens": {"a": 100.0}, "n": 1000}
        self.assertTrue(self.gate.evaluate(before, after)["pass"])

    def test_drop_just_over_tolerance_blocks(self):
        before = {"domains": {"a": 1.0}, "median_tokens": {}, "n": 1}
        after = {"domains": {"a": 0.994}, "median_tokens": {}, "n": 1}
        self.assertTrue(self.gate.evaluate(before, after)["blocked"])

    def test_improvement_allowed(self):
        before = {"domains": {"a": 0.8}, "median_tokens": {"a": 100.0}, "n": 1}
        after = {"domains": {"a": 0.95}, "median_tokens": {"a": 90.0}, "n": 1}
        self.assertTrue(self.gate.evaluate(before, after)["pass"])

    def test_token_growth_over_10pct_blocks(self):
        after = self._run(tokens=lambda p: 111)
        res = self.gate.gate("c", self._run(), after)
        self.assertTrue(res["blocked"])
        self.assertTrue(all(v["kind"] == "token_growth" for v in res["violations"]))

    def test_token_growth_at_10pct_allowed(self):
        after = self._run(tokens=lambda p: 110)
        self.assertTrue(self.gate.gate("c", self._run(), after)["pass"])

    def test_token_growth_uses_median_not_mean(self):
        # one outlier must not flip the median
        n = {"i": 0}

        def toks(p):
            n["i"] += 1
            return 100000 if n["i"] == 1 else 100
        res = self.gate.gate("c", self._run(), self._run(tokens=toks))
        self.assertTrue(res["pass"])

    def test_missing_domain_blocks(self):
        before = {"domains": {"a": 1.0, "b": 1.0}, "median_tokens": {}, "n": 2}
        after = {"domains": {"a": 1.0}, "median_tokens": {}, "n": 1}
        res = self.gate.evaluate(before, after)
        self.assertTrue(res["blocked"])
        self.assertEqual(res["violations"][0]["kind"], "missing_probe_set")

    def test_repo_specific_domain_regression_caught(self):
        after = self._run(ok=lambda p: not (p["domain"] == "repo:axon" and p["id"] == "repo-000"))
        res = self.gate.gate("c", self._run(), after)
        self.assertTrue(res["blocked"])
        self.assertEqual(res["violations"][0]["domain"], "repo:axon")

    def test_median(self):
        self.assertEqual(d.CatastrophicForgettingCanaryGate.median([3, 1, 2]), 2.0)
        self.assertEqual(d.CatastrophicForgettingCanaryGate.median([1, 2, 3, 4]), 2.5)
        self.assertEqual(d.CatastrophicForgettingCanaryGate.median([]), 0.0)

    def test_thresholds_exposed(self):
        res = self.gate.gate("c", self._run(), self._run())
        self.assertEqual(res["thresholds"], {"domain_drop": 0.005, "token_growth": 0.10})


# ==========================================================================
# smoke / CLI
# ==========================================================================
class TestSmokeAndCli(unittest.TestCase):
    def test_smoke_report_covers_all(self):
        rep = d.smoke_report()
        for key in ("251", "252", "253", "254", "255", "256", "257", "258", "259", "260"):
            self.assertIn(key, rep)
        self.assertTrue(rep["ok"])
        json.dumps(rep)

    def test_cli_smoke_prints_json(self):
        proc = subprocess.run(
            [sys.executable, os.path.join(HERE, "distillation_v2_p251_260.py"),
             "--smoke", "--json"],
            capture_output=True, text=True, timeout=60)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertTrue(json.loads(proc.stdout)["ok"])

    def test_main_smoke_inprocess(self):
        import contextlib
        import io
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = d.main(["--smoke"])
        self.assertEqual(rc, 0)
        self.assertIn("260", json.loads(buf.getvalue()))


if __name__ == "__main__":
    unittest.main()
