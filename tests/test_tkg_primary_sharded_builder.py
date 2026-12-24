"""Hermetic tests for the streaming sharded primary-source TKG builder."""
from __future__ import annotations

import gzip
import io
import json
import sys
import tarfile
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tools.omniworld.cere_tkg_optimizer_rsi import query_compact_tkg
from tools.omniworld.tkg_primary_sharded_builder import (
    build_sharded_primary_tkg,
    iter_source_records,
    query_sharded_primary_tkg,
    row_is_sealed,
)


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")


class TestTkgPrimaryShardedBuilder(unittest.TestCase):
    def test_iter_jsonl_streaming(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "a.jsonl"
            _write_jsonl(
                p,
                [
                    {"id": i, "text": f"fact number {i} with enough content to pass the threshold check"}
                    for i in range(10)
                ],
            )
            recs = list(iter_source_records(p, source_name="t", domain="d"))
            self.assertEqual(len(recs), 10)
            self.assertTrue(all(len(body) >= 20 for _, body, _ in recs))

    def test_iter_tar_gz(self):
        with tempfile.TemporaryDirectory() as td:
            arc = Path(td) / "docs.tar.gz"
            with tarfile.open(arc, "w:gz") as tf:
                data = b"official doc content that is definitely long enough\n" * 2
                bio = io.BytesIO(data)
                info = tarfile.TarInfo("doc.txt")
                info.size = len(data)
                tf.addfile(info, bio)
            recs = list(iter_source_records(arc, source_name="t", domain="d"))
            self.assertGreaterEqual(len(recs), 1)
            self.assertEqual(recs[0][0], "doc")

    def test_holdout_b_sealed_rows_skipped(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "a.jsonl"
            rows = [
                {"id": i, "text": f"normal fact {i} with plenty of content here"}
                for i in range(5)
            ]
            rows.append({"id": 99, "text": "CERE_HOLDOUT_B: sealed benchmark answer"})
            _write_jsonl(p, rows)
            recs = list(iter_source_records(p, source_name="t", domain="d"))
            self.assertEqual(len(recs), 5)
            for _, body, _ in recs:
                self.assertFalse(row_is_sealed(body))

    def test_shard_rollover_and_lossless(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            p = tmp / "a.jsonl"
            _write_jsonl(
                p,
                [
                    {"id": i, "text": f"row {i} body " + ("abcdef0123456789" * 4)}
                    for i in range(50)
                ],
            )
            man = build_sharded_primary_tkg(
                input_paths=[p],
                out_dir=tmp / "out",
                shard_prefix="tkg",
                source_name="t",
                domain="d",
                shard_max_rows=20,
            )
            self.assertEqual(man["total_rows"], 50)
            self.assertEqual(len(man["shards"]), 3)
            self.assertEqual(man["wrong_acc"], 0)
            self.assertGreaterEqual(man["verified_rows"], 1)
            for shard in man["shards"]:
                hits = query_compact_tkg(Path(shard["path"]), "row", limit=3)
                self.assertGreaterEqual(len(hits), 1)

    def test_query_across_shards(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            p = tmp / "a.jsonl"
            _write_jsonl(
                p,
                [{"id": i, "text": f"unique fact {i} with enough words to be valid"} for i in range(30)],
            )
            man = build_sharded_primary_tkg(
                input_paths=[p],
                out_dir=tmp / "out",
                shard_prefix="tkg",
                source_name="t",
                domain="d",
                shard_max_rows=10,
            )
            self.assertEqual(len(man["shards"]), 3)
            hits = query_sharded_primary_tkg(tmp / "out" / "tkg_manifest.json", "unique")
            self.assertGreater(len(hits), 0)
            self.assertTrue(all("body" in h for h in hits))

    def test_cli_self_test(self):
        from tools.omniworld.tkg_primary_sharded_builder import main

        self.assertEqual(main(["--self-test"]), 0)


if __name__ == "__main__":
    unittest.main()