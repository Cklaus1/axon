from collections import Counter
import json
import sqlite3
import subprocess
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools" / "omniworld"))
import frontier_frameworks_tkg_factory as F
from cere_tkg_optimizer_rsi import compact_tkg_lossless, query_compact_tkg


def _fw(anchor: str, title: str = "Framework Title") -> str:
    return json.dumps({
        "title": title,
        "trigger_signals": ["signal one", "signal two"],
        "decision_procedure": ["step one", "step two", "step three"],
        "red_flags_and_failure_modes": ["flag one", "flag two"],
        "counterexamples_and_limits": ["limit one"],
        "primary_anchors": [anchor],
    })


def _mini_primary(tmp: Path) -> Path:
    staging = tmp / "staging.sqlite"
    conn = sqlite3.connect(str(staging))
    conn.execute(
        "CREATE TABLE facts (id INTEGER PRIMARY KEY, fact_sha TEXT, domain TEXT,"
        " source_kind TEXT, source_name TEXT, title TEXT, body TEXT, metadata_json TEXT,"
        " authority REAL, citation_count INTEGER, provenance_tier TEXT, verified_utc TEXT, confidence REAL)"
    )
    conn.execute(
        "INSERT INTO facts VALUES (1,'x','general','primary_source','primary',"
        "'ZebraAnchor','ZebraAnchor is a primary source fact about anchoring.',"
        "'{}',1.0,1,'primary_source','2024-01-01T00:00:00Z',0.9)"
    )
    conn.commit()
    conn.close()
    out = tmp / "primary.compact.sqlite"
    assert compact_tkg_lossless(staging, out)["wrong_acc"] == 0
    return out


class TestFrontierFrameworksTkgFactory(unittest.TestCase):
    def test_taxonomy(self) -> None:
        specs = F.generate_framework_taxonomy(len(F.DOMAINS) * 20 * len(F.LENSES))
        self.assertEqual(len(specs), len(F.DOMAINS) * 20 * len(F.LENSES))
        self.assertEqual(len({s["framework_id"] for s in specs}), len(F.DOMAINS) * 20 * len(F.LENSES))
        self.assertEqual(set(s["domain"] for s in specs), set(F.DOMAINS))
        self.assertEqual(len(F.DOMAINS), 33)
        self.assertEqual(len(F.DOMAINS) * 20 * len(F.LENSES), 33000)
        self.assertEqual(len(specs), 33000)
        self.assertEqual(len({s["framework_id"] for s in specs}), 33000)
        self.assertEqual(len(F.LENSES), 50)
        self.assertEqual(len(set(F.LENSES)), 50)
        s66 = F.generate_framework_taxonomy(66, balanced_domains=True)
        self.assertEqual(Counter(s["domain"] for s in s66), Counter({d: 2 for d in F.DOMAINS}))
        s66_unbal = F.generate_framework_taxonomy(66, balanced_domains=False)
        self.assertEqual(len({s["domain"] for s in s66_unbal}), 1)

    def test_parse_and_holdout_guard(self) -> None:
        spec = F.generate_framework_taxonomy(1)[0]
        parsed = F.parse_and_validate_framework(f"```json\n{_fw('Some Anchor')}\n```", spec)
        self.assertIsNotNone(parsed)
        self.assertIn("Title: Framework Title", parsed["body"])
        self.assertIsNone(F.parse_and_validate_framework("not json", spec))
        self.assertIsNone(F.parse_and_validate_framework(_fw("holdout-b leak"), spec))
        bad = json.loads(_fw("A"))
        bad["trigger_signals"] = ["only_one"]
        self.assertIsNone(F.parse_and_validate_framework(json.dumps(bad), spec))

    def test_end_to_end_and_resume_preserves_rows(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp_path = Path(td)
            primary = _mini_primary(tmp_path)
            calls = {"n": 0}

            def teacher(_prompt: str) -> str:
                n = calls["n"]
                calls["n"] += 1
                return [
                    _fw("ZebraAnchor primary doctrine", "Anchored Framework"),
                    _fw("UnseenXYZ nowhere", "Ungrounded Framework"),
                    _fw("ZebraAnchor primary doctrine", "Anchored Framework"),
                    "garbage",
                ][n % 4]

            out = tmp_path / "out"
            summary = F.run_framework_factory(limit=4, out_dir=out, teacher_fn=teacher, compact_dbs=[primary])
            self.assertEqual(summary["generated"], 2)
            self.assertEqual(summary["total_frameworks"], 2)
            self.assertEqual(summary["verified_sandbox"], 1)
            self.assertEqual(summary["quarantined_unverified"], 1)
            self.assertEqual(summary["duplicates_skipped"], 1)
            self.assertEqual(summary["invalid_skipped"], 1)
            self.assertEqual(summary["wrong_acc"], 0)
            db = out / "frontier_frameworks_tkg.compact_lossless.sqlite"
            self.assertTrue(db.exists())
            hits = query_compact_tkg(db, '"ZebraAnchor"')
            self.assertTrue(hits)
            self.assertTrue(all(h["provenance_tier"] == "sandbox_verified" for h in hits))
            self.assertEqual(query_compact_tkg(db, '"UnseenXYZ"'), [])

            # Resume run must preserve previously compacted rows (not overwrite with empty!)
            before = calls["n"]
            again = F.run_framework_factory(limit=4, out_dir=out, teacher_fn=teacher, compact_dbs=[primary])
            self.assertEqual(calls["n"], before + 2)
            self.assertEqual(again["generated"], 0)
            self.assertEqual(again["total_frameworks"], 2)
            self.assertTrue(query_compact_tkg(db, '"ZebraAnchor"'))

    def test_concurrent_workers(self) -> None:
        # Barrier(4) proves genuine concurrent execution across worker threads.
        barrier = threading.Barrier(4)
        calls = {"n": 0}
        lock = threading.Lock()

        def concurrent_teacher(_prompt: str) -> str:
            with lock:
                calls["n"] += 1
            barrier.wait(timeout=10)
            return _fw("ZebraAnchor primary doctrine", "Anchored Framework")

        with tempfile.TemporaryDirectory() as td:
            tmp_path = Path(td)
            primary = _mini_primary(tmp_path)
            out = tmp_path / "out"
            summary = F.run_framework_factory(limit=8, out_dir=out, teacher_fn=concurrent_teacher, compact_dbs=[primary], workers=4)
            self.assertEqual(calls["n"], 8)
            self.assertEqual(summary["generated"], 1)
            self.assertEqual(summary["duplicates_skipped"], 7)
            self.assertEqual(summary["wrong_acc"], 0)
            db = out / "frontier_frameworks_tkg.compact_lossless.sqlite"
            self.assertTrue(db.exists())
            self.assertTrue(query_compact_tkg(db, '"ZebraAnchor"'))

    def test_cli_endpoint_model_and_workers(self) -> None:
        argv = ["--endpoint-model", "http://ep-a/v1=mA", "--endpoint-model", "http://ep-b/v1=mB", "--workers", "2", "--out-dir", str(Path(tempfile.gettempdir()) / "ff_test_cli_out")]
        with mock.patch.object(F, "run_framework_factory") as m_run, \
             mock.patch("frontier_frameworks_tkg_factory._load") as m_load:
            m_run.return_value = {"generated": 0}
            m_load.return_value.make_dual_gpu_model_fn.return_value = lambda prompt: ""
            rc = F.main(argv)
            self.assertEqual(rc, 0)
            kwargs = m_run.call_args.kwargs
            self.assertEqual(kwargs["workers"], 2)
            pairs = m_load.return_value.make_dual_gpu_model_fn.call_args.args[0]
            self.assertEqual(pairs, [("http://ep-a/v1", "mA"), ("http://ep-b/v1", "mB")])

    def test_cli_self_test(self) -> None:
        r = subprocess.run(
            [sys.executable, str(Path(__file__).resolve().parents[1] / "tools" / "omniworld" / "frontier_frameworks_tkg_factory.py"), "--self-test"],
            capture_output=True,
            text=True,
        )
        self.assertEqual(r.returncode, 0, r.stderr)


if __name__ == "__main__":
    unittest.main()
