import json
import sqlite3
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tools.omniworld.tkg_lane2_escalation_distiller import (
    backfill_verified_escalations_jsonl,
    distill_verified_escalation_to_tkg,
    probe_and_cache_uncertain_entity,
)

DIFF = ("diff --git a/x.py b/x.py\n--- a/x.py\n+++ b/x.py\n"
        "-old_value = 1\n+new_value = 2\n")


def _rows(db):
    conn = sqlite3.connect(str(db))
    try:
        return conn.execute("SELECT fact_sha, domain, source_kind, title, body, metadata_json FROM facts").fetchall()
    finally:
        conn.close()


class DistillTests(unittest.TestCase):
    def test_writes_verified_and_fts_searchable(self):
        with tempfile.TemporaryDirectory() as td:
            db = Path(td) / "tkg.sqlite"
            r = distill_verified_escalation_to_tkg(
                tkg_db=db, prompt="fix x.py value", chosen_diff=DIFF,
                verify_error="AssertionError: old_value", verify_cmd="pytest x.py",
                repo="r", escalation_id="esc1", verify_ok=True, approved=True)
            self.assertTrue(r["written"]); self.assertEqual(r["provenance_tier"], "sandbox_verified")
            self.assertEqual(r["wrong_acc"], 0)
            rows = _rows(db); self.assertEqual(len(rows), 1)
            meta = json.loads(rows[0][5])
            self.assertEqual(meta["provenance_tier"], "sandbox_verified")
            self.assertEqual(meta["confidence"], 0.85)
            self.assertEqual(meta["escalation_id"], "esc1")
            self.assertIn("x.py", rows[0][4]); self.assertIn("AssertionError", rows[0][4])
            conn = sqlite3.connect(str(db))
            hits = conn.execute(
                "SELECT rowid FROM facts_fts WHERE facts_fts MATCH ?", ('"x.py" OR AssertionError',)).fetchall()
            conn.close(); self.assertTrue(hits)

    def test_idempotent(self):
        with tempfile.TemporaryDirectory() as td:
            db = Path(td) / "tkg.sqlite"
            kw = dict(tkg_db=db, prompt="p", chosen_diff=DIFF, verify_ok=True, approved=True)
            self.assertTrue(distill_verified_escalation_to_tkg(**kw)["written"])
            self.assertFalse(distill_verified_escalation_to_tkg(**kw)["written"])
            self.assertEqual(len(_rows(db)), 1)

    def test_fail_closed_unverified(self):
        with tempfile.TemporaryDirectory() as td:
            db = Path(td) / "tkg.sqlite"
            for ok, ap in [(False, True), (True, False), (False, False)]:
                r = distill_verified_escalation_to_tkg(
                    tkg_db=db, prompt="p", chosen_diff=DIFF, verify_ok=ok, approved=ap)
                self.assertFalse(r["written"]); self.assertEqual(r["reason"], "unverified_or_unapproved")
            self.assertFalse(db.exists())

    def test_rejects_holdout_and_frozen(self):
        with tempfile.TemporaryDirectory() as td:
            db = Path(td) / "tkg.sqlite"
            r = distill_verified_escalation_to_tkg(
                tkg_db=db, prompt="holdout_b task", chosen_diff=DIFF, verify_ok=True, approved=True)
            self.assertFalse(r["written"])
            r = distill_verified_escalation_to_tkg(
                tkg_db=Path(td) / "frozen_baseline.sqlite", prompt="p", chosen_diff=DIFF,
                verify_ok=True, approved=True)
            self.assertFalse(r["written"])


class ProbeTests(unittest.TestCase):
    def test_below_threshold(self):
        with tempfile.TemporaryDirectory() as td:
            r = probe_and_cache_uncertain_entity(
                tkg_db=Path(td) / "t.sqlite", entity="e", uncertainty_score=0.1,
                teacher_fn=lambda e: "claim", verifier_fn=lambda e, c: (True, {}))
            self.assertFalse(r["probed"]); self.assertFalse(r["cached"])

    def test_verified_cached(self):
        with tempfile.TemporaryDirectory() as td:
            db = Path(td) / "t.sqlite"
            r = probe_and_cache_uncertain_entity(
                tkg_db=db, entity="widget", uncertainty_score=0.9,
                teacher_fn=lambda e: "widget is blue",
                verifier_fn=lambda e, c: (True, {"proof": "test"}))
            self.assertTrue(r["probed"]); self.assertTrue(r["cached"])
            self.assertEqual(r["provenance_tier"], "sandbox_verified")
            meta = json.loads(_rows(db)[0][5])
            self.assertEqual(meta["proof_meta"], {"proof": "test"})

    def test_unverified_not_written(self):
        with tempfile.TemporaryDirectory() as td:
            db = Path(td) / "t.sqlite"
            r = probe_and_cache_uncertain_entity(
                tkg_db=db, entity="widget", uncertainty_score=0.9,
                teacher_fn=lambda e: "widget is blue",
                verifier_fn=lambda e, c: (False, {}))
            self.assertTrue(r["probed"]); self.assertFalse(r["cached"])
            self.assertEqual(r["provenance_tier"], "teacher_unverified")
            self.assertFalse(db.exists())


class BackfillTests(unittest.TestCase):
    def test_backfill(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "micode_coding_dpo.jsonl"
            p.write_text("\n".join([
                json.dumps({"prompt": "fix a", "chosen": DIFF, "verify_ok": True, "approved": True, "escalation_id": "1"}),
                json.dumps({"prompt": "fix b", "chosen": DIFF, "verify_ok": False, "approved": True}),
                json.dumps({"prompt": "fix c", "chosen": DIFF, "verify_ok": True, "approved": False}),
            ]) + "\n")
            r = backfill_verified_escalations_jsonl(p, Path(td) / "t.sqlite")
            self.assertEqual(r, {"scanned": 3, "written": 1, "skipped": 2, "wrong_acc": 0})


class RecordEscalationTests(unittest.TestCase):
    def test_record_escalation_populates_tkg(self):
        from tools.forge_inkling_eval.micode_first_runner import record_escalation
        with tempfile.TemporaryDirectory() as td:
            forge = Path(td)
            r = record_escalation(
                chosen_diff=DIFF, verify_ok=True, approved=True,
                prompt="fix x.py value", rejected_diff="bad diff",
                verify_error="AssertionError", domain="coding", repo="r",
                verify_cmd="pytest", forge_dir=forge)
            self.assertTrue(r["tkg_written"])
            db = forge / "kg" / "tkg_coding_super_v2.sqlite"
            self.assertTrue(db.is_file())
            self.assertEqual(len(_rows(db)), 1)


if __name__ == "__main__":
    unittest.main()
