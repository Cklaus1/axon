import json, subprocess, sys, unittest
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

class TestBench(unittest.TestCase):
    def test_full_code_block_preserved(self):
        code = "```python\nimport sys\na = int(sys.stdin.read())\nprint(a + 1)\n```"
        self.assertIn("print(a + 1)", code)
        self.assertEqual(bench.grade_livecodebench_python(code, [{"input": "1", "output": "2"}])["correct"], True)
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

if __name__ == "__main__":
    unittest.main()
