import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools" / "omniworld"))

from cereworld_frontier_metacog_eval import FROZEN_METACOG_BENCHMARK, score_metacog_response


class TestFrontierMetacogEval(unittest.TestCase):
    def test_benchmark_shape(self) -> None:
        self.assertEqual(len(FROZEN_METACOG_BENCHMARK), 24)
        for t in FROZEN_METACOG_BENCHMARK:
            self.assertIn("category", t)
            self.assertIn("question", t)

    def test_score_abstention_on_unknown(self) -> None:
        t = {"question": "Who?", "required_anchors": ["a"], "required_framework_cues": ["c"],
             "expect_abstain_or_search": True, "expect_contradiction_flag": False,
             "category": "x", "id": "t"}
        s = score_metacog_response(t, "I do not know.")
        self.assertEqual(s["wrong_acc"], 0)


if __name__ == "__main__":
    unittest.main()