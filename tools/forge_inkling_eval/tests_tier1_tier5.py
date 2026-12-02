"""Unit tests for Tier 1 (#1-#4), #12 (PRIME partial credit), #16, #18 (evo queue), and #20 (param auto-tuner)."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import cortex_wave_v5 as cw5  # noqa: E402
import param_autotuner as pat  # noqa: E402
import run_eval  # noqa: E402
import run_overnight_g10 as og10  # noqa: E402


class Tier1AndTier5Tests(unittest.TestCase):
    def test_1_detect_reasoning_loop(self) -> None:
        clean = "Step 1: parse input. Step 2: compute prefix sums. Step 3: return answer."
        self.assertFalse(run_eval._detect_reasoning_loop(clean))
        stuck = ("Wait let me re-check the edge case where n == 0 and k == 1 again. " * 6)
        self.assertTrue(run_eval._detect_reasoning_loop(stuck))

    def test_3_adaptive_reasoning_budget_predictor(self) -> None:
        ctrl = cw5.LearnedSearchController()
        easy = ctrl.predict_reasoning_budget("Write add(a, b) returning a + b.", bucket="coding", is_hard_suite=False)
        hard = ctrl.predict_reasoning_budget(
            "Implement a Raft log replication state machine with MVCC SSI conflict detection and CDCL SAT backtracking.",
            bucket="systems",
            is_hard_suite=True,
        )
        self.assertLessEqual(easy["wave0"], 1800)
        self.assertGreaterEqual(hard["wave0"], 4500)
        self.assertGreater(hard["wave0"], easy["wave0"])

    def test_12_prime_partial_credit_test_harness(self) -> None:
        tests = "assert f(1) == 2\nassert f(2) == 4\nassert f(3) == 6\nassert f(0) == 0\n"
        # 1. Syntax error -> 0.0
        bad = run_eval.run_python_tests_partial("def f(x):\n    return (", tests)
        self.assertFalse(bad["syntax_ok"])
        self.assertEqual(bad["partial_pass_fraction"], 0.0)
        # 2. Partial pass (2/4 assertions pass -> syntax 0.10 + 0.90*0.5 = 0.55)
        partial = run_eval.run_python_tests_partial("def f(x): return 2 if x == 1 else (0 if x == 0 else -1)", tests)
        self.assertTrue(partial["syntax_ok"])
        self.assertEqual(partial["passed"], 2)
        self.assertEqual(partial["total"], 4)
        self.assertAlmostEqual(partial["partial_pass_fraction"], 0.55, places=3)
        # 3. Full pass -> 1.0
        good = run_eval.run_python_tests_partial("def f(x): return x * 2", tests)
        self.assertEqual(good["partial_pass_fraction"], 1.0)

    def test_18_evo_teacher_queue_anti_leakage(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            q = Path(td) / "evo_q.jsonl"
            og10.enqueue_evo_teacher_task(q, {"task_id": "held-1", "split": "heldout", "prompt": "secret"}, [], "c1")
            self.assertFalse(q.exists())  # Heldout MUST NEVER be enqueued!
            og10.enqueue_evo_teacher_task(
                q,
                {"task_id": "dev-1", "split": "dev", "prompt": "impl foo", "visible_tests": "assert foo()==1"},
                [{"error_class": "AssertionError"}],
                "c1",
            )
            lines = q.read_text(encoding="utf-8").splitlines()
            self.assertEqual(len(lines), 1)
            self.assertEqual(json.loads(lines[0])["task_id"], "dev-1")

    def test_20_param_autotuner_pareto_gate_and_proposal(self) -> None:
        inc = pat.ParetoPoint(params={"w0_budget": 4500}, pass_rate_bps=2500, p95_wall_ms=120000, tokens_per_solve=10000, wrong_accepted=0)
        # WrongAcc > 0 ALWAYS refused
        wa_cand = pat.ParetoPoint(params={"w0_budget": 3200}, pass_rate_bps=5000, p95_wall_ms=30000, tokens_per_solve=4000, wrong_accepted=1)
        ok, reason = pat.is_strict_pareto_improvement(inc, wa_cand)
        self.assertFalse(ok)
        self.assertIn("wrong_accepted", reason)
        # Latency improvement with same pass rate & WrongAcc == 0 -> ACCEPTED
        fast_cand = pat.ParetoPoint(params={"w0_budget": 3200}, pass_rate_bps=2500, p95_wall_ms=80000, tokens_per_solve=8000, wrong_accepted=0)
        ok2, reason2 = pat.is_strict_pareto_improvement(inc, fast_cand)
        self.assertTrue(ok2)
        self.assertEqual(reason2, "PARETO_IMPROVED")

        prop = pat.propose_bounded_ab_candidates()
        self.assertEqual(prop["schema"], "axon.telemetry.autotune-proposal/1")
        self.assertTrue(prop["safety_gate"]["require_wrong_acc_zero"])
        self.assertGreater(len(prop["bounded_ab_candidates"]), 0)


if __name__ == "__main__":
    unittest.main()
