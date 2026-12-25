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

    def test_harvest_concurrent_workers(self) -> None:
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
            out_j = Path(td) / "wave9_concurrent.jsonl"
            res = W9.harvest_multiturn_rollouts(
                [
                    {"task_id": "c1", "domain": "math", "prompt": "What is 6*7?", "expected_answer": "42"},
                    {"task_id": "c2", "domain": "cerebuild", "prompt": "Fix World IR JSON", "base_ir": bad_ir},
                ],
                _model,
                n_rollouts=4,
                max_turns=1,
                out_jsonl=out_j,
                workers=4,
            )
            self.assertEqual(res["wrong_acc"], 0)
            self.assertGreater(res["total_rollouts"], 0)
            for pair in res["pairs"]:
                self.assertTrue(pair["verified"])

    def test_neural_l39_prm_train_and_score(self) -> None:
        good = [
            ("Compute 6*7", r"Step 1: 6*7=42. Therefore \boxed{42}."),
            ("Compute 8*9", r"Step 1: 8*9=72. Therefore \boxed{72}."),
            ("Compute 5*5", r"Step 1: 5*5=25. Therefore \boxed{25}."),
            ("Solve x+2=10", r"Since x=8, verify: 8+2=10. \boxed{8}."),
            ("Simplify 2x+3x", r"Therefore 2x+3x=5x."),
            ("Compute 9*9", r"Step 1: 9*9=81. \boxed{81}."),
        ]
        bad = [
            ("Compute 6*7", "Maybe around fifty I guess, not sure."),
            ("Compute 8*9", "Probably seventy one maybe."),
            ("Compute 5*5", "Unsure about twenty four."),
            ("Solve x+2=10", "Hmm the answer is unclear maybe."),
            ("Simplify 2x+3x", "I think it's just 2x maybe."),
            ("Compute 9*9", "Roughly seventy something."),
        ]
        records = []
        for i in range(max(len(good), len(bad))):
            if i < len(good):
                q, s = good[i]
                records.append({"question": q, "step_text": s, "label": 1.0, "exec_ok": True})
            if i < len(bad):
                q, s = bad[i]
                records.append({"question": q, "step_text": s, "label": 0.0, "exec_ok": False})
        with tempfile.TemporaryDirectory() as td:
            out_pt = Path(td) / "l39_prm.pt"
            out_json = Path(td) / "l39_prm_report.json"
            res = W9.train_l39_reasoning_step_prm(
                records, out_pt=out_pt, out_json=out_json, d_hidden=64, d_model=32, epochs=40, device="cpu",
            )
            self.assertTrue(res["ok"])
            self.assertEqual(res["wrong_acc"], 0)
            self.assertGreaterEqual(res["val_auc"], 0.85)
            self.assertTrue(out_pt.exists())
            self.assertTrue(out_json.exists())

            scorer = W9.load_prm_scorer(out_pt, device="cpu")
            s_good = scorer("Compute 6*7", r"Step 1: 6*7=42. Therefore \boxed{42}.")
            s_bad = scorer("Compute 6*7", "Maybe around fifty I guess, not sure.")
            self.assertGreater(s_good, s_bad)

            # Precomputed [4, d_hidden] hidden_vec rows mixed with fallback rows must never shape-crash
            mixed = []
            for idx, rec in enumerate(records):
                r2 = dict(rec)
                if idx % 2 == 0:
                    val = 1.0 if rec["label"] >= 0.5 else -1.0
                    r2["hidden_vec"] = [[val] * 64 for _ in range(4)]
                mixed.append(r2)
            out_pt2 = Path(td) / "l39_prm_mixed.pt"
            res2 = W9.train_l39_reasoning_step_prm(
                mixed, out_pt=out_pt2, d_hidden=64, d_model=32, epochs=25, device="cpu",
            )
            self.assertTrue(res2["ok"])
            self.assertEqual(res2["wrong_acc"], 0)
            self.assertGreaterEqual(res2["val_auc"], 0.85)

            # Frozen baseline path must be refused
            with self.assertRaises(ValueError):
                W9.train_l39_reasoning_step_prm(records, out_pt=Path(td) / "baseline.json")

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
