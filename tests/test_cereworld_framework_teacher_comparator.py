import json, subprocess, sys, tempfile, unittest
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools" / "omniworld"))
import cereworld_framework_teacher_comparator as cmp_


class TestFrameworkTeacherComparator(unittest.TestCase):
    def test_self_test(self):
        out = subprocess.run([sys.executable, str(ROOT / "tools" / "omniworld" / "cereworld_framework_teacher_comparator.py"),
                              "--self-test"], capture_output=True, text=True, timeout=60)
        self.assertEqual(out.returncode, 0, out.stderr)
        d = json.loads(out.stdout); self.assertTrue(d["ok"]); self.assertEqual(d["wrong_acc"], 0)

    def test_score_depth(self):
        s = cmp_.score_framework_depth({"steps": ["a", "b"], "failure_modes": ["x"], "answer": "theorem: $a=b$"})
        self.assertTrue(s["has_steps"] and s["has_failure_modes"] and s["has_primary_source_anchor"])
        self.assertGreaterEqual(s["score"], 0.0); self.assertLessEqual(s["score"], 1.0)
        self.assertLess(cmp_.score_framework_depth({"answer": "a"})["score"], s["score"])

    def test_load_jsonl(self):
        with tempfile.NamedTemporaryFile("w", suffix=".jsonl", delete=False, encoding="utf-8") as f:
            f.write(json.dumps({"domain": "math", "title": "T1", "steps": [1]}) + "\n")
            path = f.name
        keys = cmp_.load_frameworks_by_key(path)
        self.assertEqual(len(keys), 1)
        self.assertEqual(list(keys)[0], "math|t1")

    def test_load_sqlite(self):
        import sqlite3
        with tempfile.NamedTemporaryFile(suffix=".sqlite", delete=False) as f:
            path = f.name
        con = sqlite3.connect(path)
        con.execute("CREATE TABLE frameworks (domain TEXT, title TEXT, body TEXT)")
        con.execute("INSERT INTO frameworks VALUES ('math', 'T1', '{\"steps\":[1]}')")
        con.commit(); con.close()
        keys = cmp_.load_frameworks_by_key(path)
        self.assertEqual(len(keys), 1)
        self.assertEqual(list(keys)[0], "math|t1")

    def test_compare_harvests_dpo(self):
        st = {"k1": {"domain": "math", "title": "T1", "answer": "short"}}
        tc = {"k1": {"domain": "math", "title": "T1", "answer": "longer and concrete with theorem anchor $a=b$ and steps"}}
        r = cmp_.compare_teacher_vs_student_frameworks(st, tc, min_dpo_margin=0.05)
        self.assertEqual(r["matched_keys"], 1)
        self.assertGreaterEqual(r["student_wins"] + r["ties"] + r["teacher_wins"], 1)
        self.assertIsInstance(r["by_domain"], dict)
        self.assertIn("math", r["by_domain"])

    def test_novelty_gap_disjoint(self):
        a = {"t": "alpha beta gamma"}
        b = {"t": "delta epsilon zeta"}
        self.assertGreater(cmp_._novelty_gap(a, b), 0.9)
        self.assertEqual(cmp_._novelty_gap(a, a), 0.0)


if __name__ == "__main__":
    unittest.main()