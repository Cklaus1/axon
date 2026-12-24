import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools" / "omniworld"))

import cereworld_wave9_grpo_and_prm as W9
from cerebuild_compiler import default_world_ir
from cereworld_test_time_search import adaptive_best_of_n_answer


class TestWave9GrpoAndPrm(unittest.TestCase):
    def test_grpo_length_normalized_advantages(self) -> None:
        advs = W9.compute_length_normalized_grpo_advantages([1.0, 1.0, 0.0, 0.0], [800, 12000, 800, 800])
        self.assertEqual(len(advs), 4)
        self.assertGreater(advs[0], advs[1])
        self.assertGreater(advs[1], 0.0)
        self.assertLess(advs[2], 0.0)
        # Constant rewards yield zero advantage
        self.assertEqual(W9.compute_length_normalized_grpo_advantages([1.0, 1.0], [100, 100]), [0.0, 0.0])

    def test_harvest_frontier_20_80_and_holdout_guard(self) -> None:
        valid_ir = default_world_ir("zen_sanctuary")
        bad_ir = dict(valid_ir)
        bad_ir.pop("world_bounds_m", None)
        state = {"math": 0, "cb": 0}

        def _model(prompt: str, temperature: float = 0.0, max_tokens=None) -> str:
            if "World IR" in prompt or "JSON" in prompt:
                state["cb"] += 1
                return json.dumps(valid_ir if state["cb"] <= 2 else bad_ir)
            state["math"] += 1
            return r"Clean derivation gives \boxed{42}" if state["math"] <= 2 else r"Guess \boxed{17}"

        with tempfile.TemporaryDirectory() as td:
            out_j = Path(td) / "wave9_pairs.jsonl"
            res = W9.harvest_multiturn_rollouts(
                [
                    {"task_id": "m_frontier", "domain": "math", "prompt": "What is 6*7?", "expected_answer": "42"},
                    {"task_id": "cb_frontier", "domain": "cerebuild", "prompt": "Fix World IR JSON", "base_ir": bad_ir},
                    {"task_id": "holdout_b_leak", "domain": "math", "prompt": "holdout-b secret task", "expected_answer": "1"},
                ],
                _model,
                n_rollouts=4,
                max_turns=1,
                out_jsonl=out_j,
            )
            self.assertEqual(res["wrong_acc"], 0)
            self.assertEqual(res["tasks_processed"], 2)  # holdout-b skipped
            self.assertEqual(res["frontier_tasks_kept"], 2)
            self.assertEqual(res["verified_pairs"], 2)
            lines = [json.loads(l) for l in out_j.read_text(encoding="utf-8").splitlines() if l.strip()]
            self.assertEqual(len(lines), 2)
            self.assertTrue(all(r["verified"] is True for r in lines))

            # Frozen baseline path must be refused
            with self.assertRaises(ValueError):
                W9.harvest_multiturn_rollouts([], _model, out_jsonl=Path(td) / "axon_tools_perf_baseline.json")

    def test_step_level_prm_train_save_load_and_tts_integration(self) -> None:
        records = [
            {"question": "Compute 6*7", "step_text": r"```python\nprint(6*7)\n```\nResult: \boxed{42}", "label": 1.0, "exec_ok": True},
            {"question": "Compute 8*9", "step_text": r"```python\nprint(8*9)\n```\nResult: \boxed{72}", "label": 1.0, "exec_ok": True},
            {"question": "Compute 5*5", "step_text": r"```python\nprint(5*5)\n```\nResult: \boxed{25}", "label": 1.0, "exec_ok": True},
            {"question": "Compute 6*7", "step_text": "Maybe around fifty I guess", "label": 0.0, "exec_ok": False},
            {"question": "Compute 8*9", "step_text": "Probably seventy one maybe", "label": 0.0, "exec_ok": False},
            {"question": "Compute 5*5", "step_text": "Unsure about twenty four", "label": 0.0, "exec_ok": False},
        ]
        prm = W9.StepLevelPRM()
        fit = prm.fit(records, epochs=40, lr=0.4)
        self.assertEqual(fit["wrong_acc"], 0)
        self.assertGreaterEqual(fit["auc"], 0.95)
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "step_prm.json"
            prm.save(p)
            loaded = W9.StepLevelPRM.load(p)
            s_good = loaded.score("Compute 6*7", r"```python\nprint(6*7)\n```\nResult: \boxed{42}")
            s_bad = loaded.score("Compute 6*7", "Maybe around fifty I guess")
            self.assertGreater(s_good, s_bad)

            # Directly usable as prm_fn in adaptive_best_of_n_answer
            cands = ["Maybe around fifty I guess", r"```python\nprint(6*7)\n```\nResult: \boxed{42}"]
            idx = {"i": 0}
            def _m(prompt, temperature=0.0, max_tokens=None):
                out = cands[idx["i"] % len(cands)]
                idx["i"] += 1
                return out
            ans = adaptive_best_of_n_answer(
                "Compute 6*7", model_fn=_m, prm_fn=loaded.score,
                use_metacog_prompt=False, force_best_of_n=True, n_samples=2,
            )
            self.assertEqual(ans["extracted_answer"], "42")
            self.assertEqual(ans["wrong_acc"], 0)

    def test_cli_self_test(self) -> None:
        r = subprocess.run(
            [sys.executable, str(ROOT / "tools" / "omniworld" / "cereworld_wave9_grpo_and_prm.py"), "--self-test"],
            capture_output=True, text=True, timeout=60,
        )
        self.assertEqual(r.returncode, 0, r.stderr)
        d = json.loads(r.stdout)
        self.assertTrue(d["ok"])
        self.assertEqual(d["wrong_acc"], 0)


if __name__ == "__main__":
    unittest.main()
