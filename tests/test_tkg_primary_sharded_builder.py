"""Hermetic tests for the streaming sharded primary-source TKG builder."""
from __future__ import annotations

import gzip
import lzma
import io
import json
import datetime
import sys
import tarfile
import tempfile
import unittest
from pathlib import Path
import sqlite3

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

    def test_route_primary_manifests_domains(self):
        from tkg_primary_sharded_builder import route_primary_manifests
        mk = lambda d: Path("/d") / d / "manifest.json"
        manifests = [mk(n) for n in ("med_textbooks", "legal_caselaw", "quant_crypto_hft", "cyber_primary_feeds", "wiki_en")]
        med = route_primary_manifests("diagnosis of a disease", manifests, top_k=3)
        self.assertTrue(any("med" in str(m) for m in med))
        legal = route_primary_manifests("court ruling on a statute", manifests, top_k=3)
        self.assertTrue(any("legal" in str(m) for m in legal))
        quant = route_primary_manifests("backtest options alpha", manifests, top_k=3)
        self.assertTrue(any("quant" in str(m) for m in quant))
        cyber = route_primary_manifests("cve exploit malware", manifests, top_k=3)
        self.assertTrue(any("cyber" in str(m) for m in cyber))
        # Unrelated question must NOT score manifests via their own filename; must fall back to wiki_en
        fallback = route_primary_manifests("obscure xyzzy nonmatching question", manifests, top_k=3)
        self.assertEqual(len(fallback), 1)
        self.assertIn("wiki_en", str(fallback[0]))
        # <= top_k keeps all
        self.assertEqual(len(route_primary_manifests("q", manifests[:2], top_k=3)), 2)

    def test_pooled_ro_conn_and_zstd_cache_invalidation(self):
        from cere_tkg_optimizer_rsi import _get_pooled_ro_conn, clear_ro_pool
        with tempfile.TemporaryDirectory() as td:
            db = Path(td) / "t.db"
            c = sqlite3.connect(str(db))
            c.execute("CREATE TABLE k(x)"); c.execute("INSERT INTO k VALUES (1)"); c.commit(); c.close()
            conn1 = _get_pooled_ro_conn(db)
            self.assertEqual(conn1.execute("SELECT x FROM k").fetchone()[0], 1)
            conn2 = _get_pooled_ro_conn(db)
            self.assertIs(conn1, conn2)  # cached on unchanged file
            c = sqlite3.connect(str(db))
            c.execute("INSERT INTO k VALUES (2)"); c.commit(); c.close()
            conn3 = _get_pooled_ro_conn(db)  # invalidated & reopened
            self.assertEqual(conn3.execute("SELECT COUNT(*) FROM k").fetchone()[0], 2)
            clear_ro_pool()


    def test_xz_zst_and_squad_cuad_streaming(self):
        import zstandard
        rows=[{"title":"Alpha","text":"Alpha body text sufficiently long for streaming test."},
              {"title":"Beta","text":"Beta body text sufficiently long for streaming test."}]
        with tempfile.TemporaryDirectory() as td:
            xz=Path(td)/"a.jsonl.xz"; lzma.open(xz,"wt",encoding="utf-8").write("\n".join(json.dumps(r) for r in rows))
            zst=Path(td)/"b.jsonl.zst"
            with open(zst,"wb") as fh:
                with zstandard.ZstdCompressor().stream_writer(fh) as w: w.write("\n".join(json.dumps(r) for r in rows).encode())
            squad=Path(td)/"cuad.json"
            squad.write_text(json.dumps({"data":[{"title":"Contract A","paragraphs":[{"context":"Contract A clause text sufficiently long for streaming."},{"context":"Contract A clause text sufficiently long for streaming."},{"context":"Second unique clause text sufficiently long for streaming."}]}]}),encoding="utf-8")
            for f,exp in [(xz,2),(zst,2),(squad,2)]:
                recs=list(iter_source_records(f, source_name="t", domain="d"))
                self.assertEqual(len(recs),exp, f)
            man=build_sharded_primary_tkg(input_paths=[xz,zst,squad], out_dir=Path(td)/"out", shard_prefix="tkg", source_name="t", domain="d")
            self.assertEqual(man["wrong_acc"],0); self.assertEqual(man["total_rows"],6)

    def test_cli_self_test(self):
        from tools.omniworld.tkg_primary_sharded_builder import main

        self.assertEqual(main(["--self-test"]), 0)

    def test_parquet_date32_and_opinions_lossless(self):
        pyarrow = __import__("pyarrow")
        import pyarrow.parquet as pq

        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "cases.parquet"
            tbl = pyarrow.table(
                {
                    "case_name": ["State v. Doe", "State v. Roe"],
                    "court_full_name": ["Supreme Court", "Appeals Court"],
                    "date_filed": [
                        datetime.date(2020, 1, 5),
                        datetime.date(2021, 6, 12),
                    ],
                    "citations": [["123 F.3d 456"], ["789 U.S. 101"]],
                    "opinions": [
                        [{"opinion_text": "Full opinion text for the first case, long enough to pass."}],
                        [{"text": "Second opinion text, also sufficiently long for the threshold."}],
                    ],
                }
            )
            pq.write_table(tbl, str(p))
            recs = list(iter_source_records(p, source_name="t", domain="d"))
            self.assertEqual(len(recs), 2)
            self.assertTrue(all(len(body) >= 20 for _, body, _ in recs))
            self.assertIn("State v. Doe", recs[0][0])
            man = build_sharded_primary_tkg(
                input_paths=[p],
                out_dir=Path(td) / "out",
                shard_prefix="tkg",
                source_name="t",
                domain="d",
            )
            self.assertEqual(man["wrong_acc"], 0)
            self.assertEqual(man["total_rows"], 2)


if __name__ == "__main__":
    unittest.main()