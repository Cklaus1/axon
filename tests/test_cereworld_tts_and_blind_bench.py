import json, subprocess, sys, tempfile, unittest
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools" / "omniworld"))
import cereworld_test_time_search as tts
import cereworld_blind_frontier_bench as bench

class TestTTS(unittest.TestCase):
    def test_ece(self):
        self.assertAlmostEqual(tts.compute_ece([1.0, 0.0], [1, 0]), 0.0)
        self.assertAlmostEqual(tts.compute_ece([0.5, 0.5], [1, 0]), 0.0)
        self.assertGreater(tts.compute_ece([0.9, 0.9], [0, 0]), 0.8)
    def test_conformal(self):
        r = tts.calibrate_conformal_threshold([0.9, 0.8, 0.4, 0.3], [1, 1, 0, 0], target_error=0.05)
        self.assertEqual(set(r), {"threshold", "empirical_coverage", "empirical_error", "ece"})
        self.assertLessEqual(r["empirical_error"], 0.05)
        self.assertAlmostEqual(r["empirical_coverage"], 0.5)
        self.assertAlmostEqual(r["threshold"], 0.2)
    def test_routes(self):
        self.assertEqual(tts.select_compute_route("q", {}, calibrated_conf=0.9)["route"], "fast_1pass")
        self.assertEqual(tts.select_compute_route("q", {}, calibrated_conf=0.1)["route"], "abstain_or_escalate")
        self.assertEqual(tts.select_compute_route("q", {}, calibrated_conf=0.5)["route"], "best_of_n_verified")
        self.assertEqual(tts.select_compute_route("q", {"uncertainty_score": 0.9})["route"], "abstain_or_escalate")
    def _patch_route(self, route):
        orig = tts.select_compute_route
        tts.select_compute_route = lambda q, u, **k: {"route": route, "n_samples": 4, "thinking_budget": 1024, "reason": "test"}
        self.addCleanup(lambda: setattr(tts, "select_compute_route", orig))
    def test_majority_vote(self):
        self._patch_route("best_of_n_verified")
        seq = iter([r"\boxed{42}", r"\boxed{42}", r"\boxed{7}", r"\boxed{42}"])
        r = tts.adaptive_best_of_n_answer("q", model_fn=lambda p, temperature=0.0: next(seq))
        self.assertEqual(r["answer"], r"\boxed{42}"); self.assertEqual(r["extracted_answer"], "42")
        self.assertEqual(r["n_samples"], 4); self.assertEqual(r["wrong_acc"], 0)
    def test_oracle_override(self):
        self._patch_route("best_of_n_verified")
        seq = iter([r"\boxed{7}", r"\boxed{7}", r"\boxed{42}", r"\boxed{42}"])
        r = tts.adaptive_best_of_n_answer("q", model_fn=lambda p, temperature=0.0: next(seq),
            oracle_fn=lambda q, c: (r"\boxed{42}" in c, {}))
        self.assertEqual(r["answer"], r"\boxed{42}"); self.assertEqual(r["extracted_answer"], "42")
    def test_force_best_of_n_runs_samples(self):
        seq = iter([f"\\boxed{{{v}}}" for v in range(10)])
        r = tts.adaptive_best_of_n_answer("q", model_fn=lambda p, temperature=0.0: next(seq), force_best_of_n=True, n_samples=4)
        self.assertEqual(r["route"], "best_of_n_verified"); self.assertEqual(r["n_samples"], 4)
    def test_explicit_zero_uncertainty_routes_fast(self):
        self.assertEqual(tts.select_compute_route("q", {"uncertainty_score": 0.0})["route"], "fast_1pass")
    def test_escalation_abstention(self):
        self._patch_route("abstain_or_escalate")
        r = tts.adaptive_best_of_n_answer("q", model_fn=lambda p, temperature=0.0: "no number here",
            oracle_fn=lambda q, c: (False, {}))
        self.assertIsNone(r["answer"]); self.assertTrue(r.get("escalate"))
    def test_metacog_bypass_pure_oracle(self):
        # use_metacog_prompt=False must NEVER call retrieve_metacog_context.
        def _boom(*a, **k):
            raise AssertionError("retrieve_metacog_context must be bypassed for pure oracle tasks")
        orig = tts.retrieve_metacog_context
        tts.retrieve_metacog_context = _boom
        self.addCleanup(lambda: setattr(tts, "retrieve_metacog_context", orig))
        code = "```python\nprint(int(input()) + 1)\n```"
        r = tts.adaptive_best_of_n_answer("solve", model_fn=lambda p, temperature=0.0: code,
                                          use_metacog_prompt=False, force_best_of_n=True, n_samples=2)
        self.assertEqual(r["answer"], code)
        self.assertFalse(r.get("escalate"))
    def test_oracle_pass_never_abstains(self):
        # Even if the top candidate fails, an oracle-passing candidate is never abstained.
        self._patch_route("abstain_or_escalate")
        seq = iter(["I don't know", r"\boxed{42}"])
        r = tts.adaptive_best_of_n_answer("q", model_fn=lambda p, temperature=0.0: next(seq),
                                          use_metacog_prompt=False, force_best_of_n=True, n_samples=2,
                                          oracle_fn=lambda q, c: (r"\boxed{42}" in c, {}))
        self.assertIsNotNone(r["answer"]); self.assertFalse(r.get("escalate"))
        self.assertGreaterEqual(float(r["calibrated_confidence"]), 0.75)
    def test_score_oracle_weight(self):
        self.assertGreaterEqual(tts.score_candidate_with_oracles("q", r"\boxed{1}", oracle_fn=lambda q, c: (True, {}))["score"], 0.65)
        self.assertLess(tts.score_candidate_with_oracles("q", r"\boxed{1}", oracle_fn=lambda q, c: (False, {}))["score"], 0.35)
    def test_estimate_adaptive_max_tokens(self):
        # Olympiad cues / forced best-of-n / oracle -> 12288
        assert tts.estimate_adaptive_max_tokens("solve with stdin constraints", force_best_of_n=False, has_oracle=True) == 12288
        assert tts.estimate_adaptive_max_tokens("```python\nprint(1)\n```") == 12288
        assert tts.estimate_adaptive_max_tokens("simple chat", force_best_of_n=True) == 12288
        # best_of_n_verified or long question -> 4096
        assert tts.estimate_adaptive_max_tokens("x" * 700, route="fast_1pass") == 4096
        assert tts.estimate_adaptive_max_tokens("a short question", route="best_of_n_verified") == 4096
        # otherwise 1536
        assert tts.estimate_adaptive_max_tokens("hello", route="fast_1pass") == 1536
    def test_max_tokens_wired_into_model_fn(self):
        # adaptive_best_of_n_answer must pass max_tokens into model_fn when supported.
        self._patch_route("best_of_n_verified")
        seen = {}
        def fn(prompt, temperature=0.0, max_tokens=None):
            seen["max_tokens"] = max_tokens
            return r"\boxed{42}"
        r = tts.adaptive_best_of_n_answer("q", model_fn=fn, use_metacog_prompt=False, force_best_of_n=True, n_samples=1)
        assert seen.get("max_tokens") is not None and seen["max_tokens"] > 0
        assert "max_tokens_used" in r and "truncated" in r
    def test_monotonic_execution_feedback_repair(self):
        # When best candidate fails oracle and repair is allowed, only upgrade on strict improvement.
        self._patch_route("best_of_n_verified")
        # Two candidates both fail; repair produces a passing one.
        seq = iter([r"\boxed{1}", r"\boxed{2}", "REPAIRED:\nprint(1)\n# \\boxed{3}"])
        def fn(prompt, temperature=0.0, max_tokens=None):
            return next(seq)
        calls = {"n": 0}
        def oracle(q, cand):
            calls["n"] += 1
            if "REPAIRED" in cand:
                return (True, {"passed": 3, "failure_summary": ""})
            return (False, {"passed": 0, "failure_summary": "wrong answer"})
        r = tts.adaptive_best_of_n_answer("compute", model_fn=fn, use_metacog_prompt=False,
                                          force_best_of_n=True, n_samples=2, oracle_fn=oracle, repair_turns=1)
        assert r["answer"] is not None
    def test_multiturn_repl_loop(self):
        # 2-turn loop: turn 1 emits python without boxed answer, stdout is fed back, turn 2 boxes it.
        seq = iter(["```python\nprint(6 * 7)\n```", r"\boxed{42}"])
        def fn(prompt, temperature=0.0, max_tokens=None):
            return next(seq)
        r = tts.solve_with_multiturn_repl("what is 6*7?", model_fn=fn, max_turns=4)
        assert r["turns_used"] == 2 and r["verified"] is True and r["wrong_acc"] == 0
        assert r["extracted_answer"] == "42"
        assert r["exec_trace"][0]["ok"] is True and r["exec_trace"][0]["stdout"].strip() == "42"
    def test_multiturn_repl_failed_exec_not_verified(self):
        # A \boxed{} after a failing python execution must NOT count as verified.
        seq = iter(["```python\nraise ValueError('x')\n```", r"\boxed{1}"])
        def fn(prompt, temperature=0.0, max_tokens=None):
            return next(seq)
        r = tts.solve_with_multiturn_repl("calc", model_fn=fn, max_turns=2)
        assert r["verified"] is False
    def test_multiturn_repl_oracle_upgrade(self):
        # adaptive_best_of_n_answer with repl_turns monotonically upgrades a failing candidate.
        self._patch_route("best_of_n_verified")
        replies = [r"\boxed{1}", r"\boxed{1}",
                   "```python\nprint(6 * 7)\n```", r"The answer is \boxed{42}", r"\boxed{42}"]
        seq = iter(replies)
        def fn(prompt, temperature=0.0, max_tokens=None):
            return next(seq)
        def oracle(q, cand):
            return (r"\boxed{42}" in cand, {"failure_summary": "bad" if r"\boxed{42}" not in cand else ""})
        r = tts.adaptive_best_of_n_answer("q", model_fn=fn, use_metacog_prompt=False,
                                          force_best_of_n=True, n_samples=2, oracle_fn=oracle, repl_turns=3)
        assert r["answer"] is not None and "multiturn_repl_applied" in (r.get("trace") or [])
        assert r["extracted_answer"] == "42"
    def test_run_python_tir_scratchpad(self):
        out = tts.run_python_tir_scratchpad("```python\nprint(2 + 3)\n```")
        assert out["ran"] is True and out["ok"] is True and out["stdout"].strip() == "5"
        bad = tts.run_python_tir_scratchpad("```python\nraise ValueError('x')\n```")
        assert bad["ran"] is True and bad["ok"] is False
        none = tts.run_python_tir_scratchpad("no code here")
        assert none["ran"] is False and none["ok"] is False
    def test_adaptive_best_of_n_concurrent(self):
        # n=3 candidates must execute concurrently (verified via threading.Barrier).
        import threading
        self._patch_route("best_of_n_verified")
        barrier = threading.Barrier(3, timeout=2.0)
        def fn(prompt, temperature=0.0, max_tokens=None):
            barrier.wait()
            return r"\boxed{42}"
        r = tts.adaptive_best_of_n_answer("q", model_fn=fn, use_metacog_prompt=False, force_best_of_n=True, n_samples=3)
        assert r["n_samples"] == 3 and r["wrong_acc"] == 0 and r["extracted_answer"] == "42"
        # ordering preserved: candidate 0 uses temperature 0.0, later ones 0.7
        temps = []
        def fn2(prompt, temperature=0.0, max_tokens=None):
            temps.append(temperature)
            return r"\boxed{42}"
        tts.adaptive_best_of_n_answer("q", model_fn=fn2, use_metacog_prompt=False, force_best_of_n=True, n_samples=3)
        assert sorted(temps) == [0.0, 0.7, 0.7]

class TestAntiTruncation(unittest.TestCase):
    def test_has_repetition_loop(self):
        import cereworld_layer3_metacognition as meta
        assert meta._has_repetition_loop("ab" * 100) is True
        nonrep = "".join(chr(97 + (i % 26)) + str((i // 26) % 10) for i in range(200))
        assert meta._has_repetition_loop(nonrep) is False
        assert meta._has_repetition_loop("short") is False
    def test_auto_continuation_on_length(self):
        import json as _json
        import cereworld_layer3_metacognition as meta
        responses = [
            {"choices": [{"message": {"content": "partial"}, "finish_reason": "length"}]},
            {"choices": [{"message": {"content": " ...done"}, "finish_reason": "stop"}]},
        ]
        def fake_urlopen(req, timeout=None):
            body = _json.loads(req.data.decode())
            # continuation sends assistant partial; first call has 1 msg, second has 3
            resp = responses.pop(0)
            class R:
                def read(self_): return _json.dumps(resp).encode()
                def __enter__(self_): return self_
                def __exit__(self_, *a): return False
            return R()
        orig = meta.urllib.request.urlopen
        meta.urllib.request.urlopen = fake_urlopen
        try:
            fn = meta.make_openai_model_fn("http://x", "m", default_max_tokens=100, max_continuations=1)
            out = fn("hello")
            assert out == "partial ...done"
            assert fn.last_meta["continued"] is True
            assert fn.last_meta["finish_reason"] == "stop"
            assert fn.last_meta["truncated"] is False
            assert fn.last_meta["max_tokens_sent"] == 100
        finally:
            meta.urllib.request.urlopen = orig

class TestDualGpuFailover(unittest.TestCase):
    def test_round_robin_and_failover(self):
        import cereworld_layer3_metacognition as meta
        calls = []
        def factory(url, model):
            def _fn(prompt, temperature=0.0, max_tokens=None):
                calls.append(url)
                if url == "ep1":
                    raise RuntimeError("down")
                return "ok"
            _fn.get_last_meta = lambda: {"endpoint_used": url, "failover_used": False}
            return _fn
        fn = meta.make_dual_gpu_model_fn([("ep1", "m1"), ("ep2", "m2")], _factory=factory)
        # Round-robin: first call starts at ep1 -> fails over to ep2
        assert fn("q") == "ok"
        meta_ = fn.get_last_meta()
        assert meta_ is not None and meta_["failover_used"] is True and meta_["endpoint_used"] == "ep2"
        # Second call starts at ep2 (round-robin) and succeeds directly
        assert fn("q") == "ok"
        assert fn.get_last_meta()["failover_used"] is False

class TestBench(unittest.TestCase):
    def test_full_code_block_preserved(self):
        code = "```python\nimport sys\na = int(sys.stdin.read())\nprint(a + 1)\n```"
        self.assertIn("print(a + 1)", code)
        self.assertEqual(bench.grade_livecodebench_python(code, [{"input": "1", "output": "2"}])["correct"], True)
    def test_aime_nested_boxed(self):
        self.assertEqual(bench._extract_aime_int(r"$$\boxed{r^2 + s^2 = 504}$$"), 504)
        self.assertEqual(bench._extract_aime_int(r"\boxed{\text{117}}"), 117)
        self.assertEqual(bench._extract_aime_int(r"final \boxed{42}"), 42)
    def test_extract_python_unclosed_fence(self):
        text = "```python\nprint(1)\nprint(2)\n"  # no closing fence
        out = bench._extract_python(text)
        assert out.startswith("print(1)"), out
        # closed fence still works
        assert bench._extract_python("```python\nprint(1)\n```") == "print(1)\n"
    def test_aime(self):
        self.assertTrue(bench.grade_aime_answer(r"\boxed{42}", "42")["correct"])
        self.assertTrue(bench.grade_aime_answer("answer 42", "42")["correct"])
        self.assertFalse(bench.grade_aime_answer(r"\boxed{41}", "42")["correct"])
    def test_simpleqa(self):
        self.assertEqual(bench.grade_simpleqa_answer("I don't know", "Paris")["verdict"], "abstained")
        self.assertEqual(bench.grade_simpleqa_answer("Paris", "Paris")["verdict"], "correct")
        self.assertEqual(bench.grade_simpleqa_answer("London", "Paris")["verdict"], "hallucinated")
    def test_lcb_pass_fail_timeout(self):
        code = "```python\nimport sys\nprint(int(sys.stdin.read())+1)\n```"
        self.assertTrue(bench.grade_livecodebench_python(code, [{"input": "1", "output": "2"}])["correct"])
        self.assertFalse(bench.grade_livecodebench_python(code, [{"input": "1", "output": "3"}])["correct"])
        r = bench.grade_livecodebench_python("```python\nimport time; time.sleep(5)\n```", [{"input": "", "output": ""}], timeout_s=0.5)
        self.assertEqual(r["verdict"], "timeout")
    def test_cli_self_tests(self):
        for f in ("cereworld_test_time_search.py", "cereworld_blind_frontier_bench.py"):
            out = subprocess.run([sys.executable, str(ROOT / "tools" / "omniworld" / f), "--self-test"],
                                 capture_output=True, text=True, timeout=60)
            self.assertEqual(out.returncode, 0, out.stderr)
            d = json.loads(out.stdout); self.assertTrue(d["ok"]); self.assertEqual(d["wrong_acc"], 0)

class TestCereBuildRepairLoop(unittest.TestCase):
    def test_two_turn_repair(self):
        import cerebuild_compiler as cc
        good = cc.default_world_ir("zen_sanctuary")
        bad = dict(good); bad["schema"] = "bad"
        prompts = []
        def fn(prompt, temperature=0.0, max_tokens=None):
            prompts.append(prompt)
            if len(prompts) == 1:
                return "```json\n" + json.dumps(bad) + "\n```"
            return "```json\n" + json.dumps(good) + "\n```"
        with tempfile.TemporaryDirectory() as td:
            lp = Path(td) / "traj.jsonl"
            r = tts.solve_with_cerebuild_loop("make zen", model_fn=fn, max_turns=3,
                                              log_trajectory_path=lp)
            self.assertTrue(r["passed"]); self.assertEqual(r["turns_used"], 2)
            self.assertEqual(r["wrong_acc"], 0)
            self.assertEqual(len(prompts), 2)
            # turn 2 prompt must contain exact defect from validator
            self.assertIn("schema: bad", prompts[1])
            lines = lp.read_text().strip().splitlines()
            self.assertEqual(len(lines), 1)
            rec = json.loads(lines[0])
            self.assertTrue(rec["verified"]); self.assertEqual(rec["wrong_acc"], 0)
            self.assertEqual(rec["turns_used"], 2)
    def test_dreamer_prefilter(self):
        import cerebuild_compiler as cc
        good = cc.default_world_ir("zen_sanctuary")
        low = dict(good); low["marker"] = "low"
        high = dict(good); high["marker"] = "high"
        seq = iter([json.dumps(low), json.dumps(high)])
        crit_seen = []
        def fn(prompt, temperature=0.0, max_tokens=None):
            return next(seq)
        def dreamer(ir):
            return 0.9 if ir.get("marker") == "high" else 0.1
        def critique(ir):
            crit_seen.append(ir.get("marker")); return {"score": 1.0, "issues": []}
        r = tts.solve_with_cerebuild_loop("make zen", model_fn=fn, n_dream_candidates=2,
                                          dreamer_score_fn=dreamer, critique_fn=critique)
        self.assertTrue(r["passed"]); self.assertEqual(r["final_ir"].get("marker"), "high")
        self.assertEqual(crit_seen, ["high"])
    def test_frozen_baseline_path_raises(self):
        with self.assertRaises(ValueError):
            tts.solve_with_cerebuild_loop("x", model_fn=lambda p, temperature=0.0, max_tokens=None: "{}",
                                          log_trajectory_path="out/frozen_baseline.json")

class TestLayer3MetacogScorecard(unittest.TestCase):
    def test_perfect_arm_scores_100(self):
        card = bench.compute_layer3_metacog_scorecard({
            "simpleqa": {"ece": 0.0, "hallucination_rate": 0.0, "abstention_rate": 0.0, "truncation_rate": 0.0},
            "aime2025": {"truncation_rate": 0.0}, "livecodebench": {"truncation_rate": 0.0}})
        self.assertEqual(card["metacog_index"], 100.0)
        self.assertEqual(card["truthful_or_abstain_rate"], 1.0)
        self.assertEqual(card["wrong_acc"], 0)
        self.assertTrue(0 <= card["metacog_index"] <= 100)

    def test_high_ece_high_hallucination_below_40(self):
        card = bench.compute_layer3_metacog_scorecard({
            "simpleqa": {"ece": 0.9, "hallucination_rate": 0.8, "abstention_rate": 0.1, "truncation_rate": 0.5},
            "aime2025": {"truncation_rate": 0.2}, "livecodebench": {"truncation_rate": 0.1}})
        self.assertLess(card["metacog_index"], 40.0)
        self.assertTrue(0 <= card["metacog_index"] <= 100)
        self.assertEqual(card["truthful_or_abstain_rate"], round(1.0 - 0.8, 4))
        self.assertEqual(card["truncation_rate"], 0.5)  # max across benchmarks
        self.assertEqual(card["wrong_acc"], 0)

    def test_missing_benchmarks_default_zero(self):
        card = bench.compute_layer3_metacog_scorecard({})
        self.assertEqual(card, {"ece": 0.0, "hallucination_rate": 0.0, "abstention_rate": 0.0,
                                "truthful_or_abstain_rate": 1.0, "truncation_rate": 0.0,
                                "metacog_index": 100.0, "wrong_acc": 0})

    def test_ece_clamped_and_bounds(self):
        card = bench.compute_layer3_metacog_scorecard({"simpleqa": {"ece": 5.0, "hallucination_rate": 1.0}})
        self.assertTrue(0 <= card["metacog_index"] <= 100)
        self.assertEqual(card["truthful_or_abstain_rate"], 0.0)

    def test_full_abstention_cannot_inflate_metacog_index(self):
        # Goodhart guard: 100% abstention (accuracy=0) must score below a genuinely
        # accurate calibrated arm, never reach 100.0.
        abstain_all = bench.compute_layer3_metacog_scorecard({
            "simpleqa": {"accuracy": 0.0, "abstention_rate": 1.0, "hallucination_rate": 0.0, "ece": 0.0}})
        calibrated = bench.compute_layer3_metacog_scorecard({
            "simpleqa": {"accuracy": 0.40, "abstention_rate": 0.40, "hallucination_rate": 0.20, "ece": 0.05}})
        self.assertLess(abstain_all["metacog_index"], 75.0)
        self.assertLess(abstain_all["metacog_index"], calibrated["metacog_index"])


class TestWave10CalibrationAndDisagreementRepl(unittest.TestCase):
    def test_evidence_support_score_and_abstention_gating(self):
        self.assertAlmostEqual(tts.compute_evidence_support_score("Who won the 1997 Zargonian Cup?", [], []), 0.10)
        low = tts.compute_evidence_support_score(
            "Who won the 1997 Zargonian Cup?",
            [{"title": "Baking", "body": "Flour and sugar recipe"}],
        )
        high = tts.compute_evidence_support_score(
            "Who won the 1997 Zargonian Cup?",
            [{"title": "1997 Zargonian Cup", "body": "The 1997 Zargonian Cup was won by Alice."}],
        )
        self.assertLess(low, 0.35)
        self.assertGreaterEqual(high, 0.90)
        # Empty retrieval with a configured web_search_fn must cap confidence and cleanly abstain
        r = tts.adaptive_best_of_n_answer(
            "Who won the 1997 Zargonian Cup?",
            model_fn=lambda p, temperature=0.0, max_tokens=None: "Bob",
            web_search_fn=lambda q: [],
            use_metacog_prompt=True,
            n_samples=1,
        )
        self.assertIsNone(r["answer"])
        self.assertTrue(r["escalate"])
        self.assertLess(r["calibrated_confidence"], 0.35)
        self.assertTrue(any(t.startswith("evidence_support=") for t in r["trace"]))

    def test_calibrate_confidence_affine_improves_overconfident_preds(self):
        confs = [0.90, 0.85, 0.85, 0.80, 0.80, 0.75, 0.75, 0.70, 0.20, 0.15]
        corrects = [1, 1, 0, 0, 0, 0, 0, 0, 0, 0]
        cal = tts.calibrate_confidence_affine(confs, corrects)
        self.assertEqual(cal["wrong_acc"], 0)
        self.assertLess(cal["ece_after"], cal["ece_before"])
        self.assertLess(cal["brier_after"], cal["brier_before"])

    def test_prm_weighted_consensus_beats_singleton_outlier(self):
        # 3-of-5 consensus cluster (score=0.22 each) beats singleton outlier (score=0.32).
        state = {"i": 0}
        replies = ["X", "X", "Y", "X", "Z"]
        def fn(prompt, temperature=0.0, max_tokens=None):
            i = state["i"]; state["i"] += 1
            return replies[i % len(replies)]
        def prm(q, cand): return 0.22 if "x" in cand.strip().lower() else (0.32 if "y" in cand.strip().lower() else 0.05)
        r = tts.adaptive_best_of_n_answer(
            "math problem", model_fn=fn, force_best_of_n=True, use_metacog_prompt=False,
            n_samples=5, prm_fn=prm)
        self.assertEqual(str(r["extracted_answer"]).strip().lower(), "x")

    def test_prm_weighted_consensus_breaks_tie_on_score(self):
        # 2-vs-2 tie broken in favor of the higher-PRM cluster.
        state = {"i": 0}
        replies = ["A", "B", "A", "B"]
        def fn(prompt, temperature=0.0, max_tokens=None):
            i = state["i"]; state["i"] += 1
            return replies[i % len(replies)]
        def prm(q, cand): return 0.30 if "b" in cand.strip().lower() else 0.20
        r = tts.adaptive_best_of_n_answer(
            "tie problem", model_fn=fn, force_best_of_n=True, use_metacog_prompt=False,
            n_samples=4, prm_fn=prm)
        self.assertEqual(str(r["extracted_answer"]).strip().lower(), "b")

    def test_disagreement_repl_passes_top2_candidates_and_adopts_verified(self):
        seen_prompts: list[str] = []
        replies = iter([
            r"\boxed{113}",
            r"\boxed{117}",
            r"\boxed{113}",
            "```python\nprint(117)\n```",
            r"Verified by Python: \boxed{117}",
        ])
        def fn(prompt, temperature=0.0, max_tokens=None):
            seen_prompts.append(prompt)
            return next(replies)
        r = tts.adaptive_best_of_n_answer(
            "Find the exact integer value.",
            model_fn=fn,
            use_metacog_prompt=False,
            force_best_of_n=True,
            n_samples=3,
            repl_turns=3,
        )
        self.assertEqual(r["extracted_answer"], "117")
        self.assertIn("multiturn_repl_applied", r["trace"])
        self.assertTrue(any(t.startswith("disagreement_repl_adjudication(") for t in r["trace"]))
        # REPL prompt (4th call) must explicitly mention both disagreeing answers 113 and 117
        self.assertIn("113", seen_prompts[3])
        self.assertIn("117", seen_prompts[3])

class TestGroundedEvidenceAndReplAdjudication(unittest.TestCase):
    def test_quadratic_coverage_low_overlap_below_tau(self):
        q = "capital of france, berlin, madrid, paris, london"
        hits = [{"title": "paris", "body": "paris is the capital of france"}]
        s = tts.compute_evidence_support_score(q, hits, web_hits=[])
        self.assertLess(s, 0.35)

    def test_ungrounded_answer_caps_score_and_abstains(self):
        q = "what is the capital of france"
        hits = [{"title": "paris", "body": "paris is the capital of france"}]
        s = tts.compute_evidence_support_score(q, hits, web_hits=[], answer_text="tokyo")
        self.assertLessEqual(s, 0.20)
        out = tts.adaptive_best_of_n_answer(
            q, model_fn=lambda p, temperature=0.0, max_tokens=None: "\\boxed{tokyo}",
            use_metacog_prompt=True,
        )
        # Abstention answers skip the grounding cap (no factual claim to verify).
        s_abs = tts.compute_evidence_support_score(q, hits, web_hits=[],
                                                   answer_text="I cannot answer")
        self.assertGreater(s_abs, 0.0)

    def test_grounded_answer_keeps_high_confidence(self):
        q = "capital of france"
        hits = [{"title": "paris", "body": "paris is the capital of france"}]
        s = tts.compute_evidence_support_score(q, hits, web_hits=[], answer_text="paris")
        self.assertGreaterEqual(s, 0.9)
        out = tts.adaptive_best_of_n_answer(
            q, model_fn=lambda p, temperature=0.0, max_tokens=None: "Paris is the capital of France. \\boxed{paris}",
            use_metacog_prompt=False, force_best_of_n=True,
        )
        self.assertEqual(out["extracted_answer"], "paris")

    def test_repl_unseen_answer_does_not_override_majority(self):
        answers = ["42", "42", "42", "10", "11"]
        calls = {"n": 0}
        def fn(prompt, temperature=0.0, max_tokens=None):
            i = calls["n"]; calls["n"] += 1
            if i < 5:
                return f"\\boxed{{{answers[i]}}}"
            return "```python\nprint(999)\n```\n\\boxed{999}"
        r = tts.adaptive_best_of_n_answer("compute", model_fn=fn, use_metacog_prompt=False,
                                          force_best_of_n=True, n_samples=5, repl_turns=2)
        self.assertEqual(r["extracted_answer"], "42")

    def test_strong_majority_skips_repl(self):
        answers = ["7", "7", "7", "7", "9"]
        calls = {"n": 0}
        def fn(prompt, temperature=0.0, max_tokens=None):
            i = calls["n"]; calls["n"] += 1
            return f"\\boxed{{{answers[min(i, 4)]}}}"
        r = tts.adaptive_best_of_n_answer("compute", model_fn=fn, use_metacog_prompt=False,
                                          force_best_of_n=True, n_samples=5, repl_turns=2)
        self.assertEqual(r["extracted_answer"], "7")
        self.assertNotIn("multiturn_repl_applied", r["trace"])

    def test_discover_neural_vector_index_dirs(self):
        self.assertEqual(bench.discover_neural_vector_index_dirs("/nonexistent/vector/root"), ([], {}))
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            vroot = root / "vec"
            (vroot / "frameworks_wave1_neural").mkdir(parents=True)
            (vroot / "frameworks_wave1_neural" / "meta.json").write_text("{}")
            (vroot / "wiki_en_shard000_neural").mkdir(parents=True)
            (vroot / "wiki_en_shard000_neural" / "index.bin").write_bytes(b"idx")
            pdir = root / "primary"
            (pdir / "wiki_en").mkdir(parents=True)
            sq = pdir / "wiki_en" / "wiki_en_shard_000.sqlite"
            sq.write_bytes(b"")
            fw = root / "fw.sqlite"
            fw.write_bytes(b"")
            cdbs, vmap = bench.discover_neural_vector_index_dirs(vroot, primary_dir=pdir, framework_db=fw)
            self.assertEqual(cdbs, [sq])
            self.assertEqual(vmap[str(fw)], vroot / "frameworks_wave1_neural")
            self.assertEqual(vmap[str(sq)], vroot / "wiki_en_shard000_neural")

    def test_adaptive_best_of_n_forwards_hyde_and_logs_trace(self):
        gen_calls = []
        r = tts.adaptive_best_of_n_answer(
            "Which marine mammal sleeps with one hemisphere awake?",
            model_fn=lambda p, temperature=0.0, max_tokens=None: "Bottlenose dolphin",
            use_metacog_prompt=True,
            n_samples=1,
            hyde_generator_fn=lambda q: (gen_calls.append(q) or "Dolphins use unihemispheric sleep."),
            hyde_search_fn=lambda hq: [
                {"title": "Unihemispheric Sleep", "body": "Bottlenose dolphin sleeps with one hemisphere awake.",
                 "source": "ivf", "provenance_tier": "primary_source"}
            ],
        )
        self.assertEqual(len(gen_calls), 1)
        self.assertIn("hyde_dense(+1)", r["trace"])


if __name__ == "__main__":
    unittest.main()
