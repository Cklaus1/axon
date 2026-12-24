import hashlib, json, sqlite3, subprocess, sys, tempfile, unittest, zlib
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools" / "omniworld"))
import cere_tkg_optimizer_rsi as m

def make_db(path, rows):
    conn=sqlite3.connect(path)
    conn.execute("CREATE TABLE facts (id INTEGER PRIMARY KEY, fact_sha TEXT, domain TEXT, source_kind TEXT, source_name TEXT, title TEXT, body TEXT, metadata_json TEXT)")
    for i,(kind,name,title,body) in enumerate(rows,1):
        conn.execute("INSERT INTO facts VALUES (?,?,?,?,?,?,?,?)",(i,hashlib.sha256(f"{title}{body}".encode()).hexdigest(),"general",kind,name,title,body,"{}"))
    conn.commit(); conn.close()

class TestConflictsCompaction(unittest.TestCase):
    def test_conflict_detection_and_no_paraphrase(self):
        with tempfile.TemporaryDirectory() as td:
            inp=Path(td)/"in.sqlite"; out=Path(td)/"out.sqlite"
            make_db(inp,[
                ("arxiv","arxiv","Quantum Computing Basics","Quantum computers use qubits and superposition. The first practical quantum computer was demonstrated in 2019 with 53 qubits and error correction."),
                ("teacher","teacher1","Quantum Computing Basics","Bananas grow on tropical trees in orchards. Farmers harvest yellow fruit in 1998 seasons and sell produce at markets worldwide for cooking."),
                ("arxiv","arxiv","Photosynthesis Overview","Photosynthesis converts sunlight water and carbon dioxide into glucose and oxygen in green plants through chlorophyll."),
                ("wiki","wikipedia","Photosynthesis Overview","Photosynthesis converts sunlight, water and carbon dioxide into glucose and oxygen in green plants through chlorophyll."),
            ])
            res=m.dedup_and_merge_tkg(inp,out)
            self.assertGreaterEqual(res["conflicts_detected"],1)
            conn=sqlite3.connect(out)
            conf=conn.execute("SELECT * FROM conflicts").fetchall()
            self.assertTrue(conf)
            facts=conn.execute("SELECT title, provenance_tier FROM facts").fetchall()
            self.assertTrue(any("Quantum" in t and tier=="primary_source" for t,tier in facts))
            # paraphrase pair should not produce a conflict for Photosynthesis
            self.assertFalse(any("Photosynthesis" in str(c) for c in conf))
            conn.close()
    def test_compaction_lossless(self):
        with tempfile.TemporaryDirectory() as td:
            inp=Path(td)/"in.sqlite"; dedup=Path(td)/"dedup.sqlite"; comp=Path(td)/"comp.sqlite"
            rows=[]
            topics=[
                "algebraic topology", "compiler register allocation", "cuda warp divergence",
                "rust borrow checker", "sqlite btree page", "symplectic leapfrog", "raft consensus",
                "distributed lock", "kernel page table", "nvme queue depth",
            ]
            for i in range(40):
                kind,name=("arxiv","arxiv") if i%3==0 else (("factory:lab","factory:lab") if i%3==1 else ("teacher","teacher"))
                t1=topics[i % len(topics)]
                t2=topics[(i * 3 + 1) % len(topics)]
                body=(
                    f"Article {i} about quantum systems intersecting {t1} and {t2}. "
                    f"Benchmark id_{i}_alpha reports latency {10 + i}.25 ms across {64 + i * 4} threads "
                    f"while verifying deterministic invariant check_{i}_omega with schema version v{i}.1. "
                ) * 8
                rows.append((kind,name,f"Topic {i} quantum {t1}",body))
            make_db(inp,rows)
            m.dedup_and_merge_tkg(inp,dedup)
            res=m.compact_tkg_lossless(dedup,comp)
            self.assertEqual(res["wrong_acc"],0); self.assertGreater(res["rows_verified"],0)
            self.assertLess(res["output_bytes"], res["input_bytes"])
            self.assertGreater(res["saved_pct"],0)
            conn=sqlite3.connect(comp)
            self.assertEqual(conn.execute("PRAGMA page_size").fetchone()[0],8192)
            self.assertTrue(conn.execute("SELECT name FROM sqlite_master WHERE type='table' AND name='facts_fts'").fetchone())
            # FTS search via query helper
            hits=m.query_compact_tkg(comp,"quantum",limit=5)
            self.assertTrue(hits)
            self.assertTrue(all(h["provenance_tier"] in ("primary_source","sandbox_verified") for h in hits))
            self.assertTrue(all("quantum" in h["body"].lower() for h in hits))
            # teacher blocked: query all tiers should include teacher, default should not
            allhits=m.query_compact_tkg(comp,"quantum",limit=50,allowed_tiers=("primary_source","sandbox_verified","teacher_unverified"))
            self.assertTrue(any(h["provenance_tier"]=="teacher_unverified" for h in allhits))
            # empty allowed_tiers must fail-closed cleanly without SQL ProgrammingError
            self.assertEqual(m.query_compact_tkg(comp,"quantum",limit=5,allowed_tiers=()), [])
            # verify real zstd dictionary trained and real zstd frames (0x00 tag) written
            self.assertGreater(res["dict_bytes"], 0)
            sample_blob=conn.execute("SELECT body_zstd FROM facts LIMIT 1").fetchone()[0]
            self.assertEqual(bytes(sample_blob)[:1], b"\x00")
            # verify hf_dataset: prefix classifies as primary_source
            self.assertEqual(m.classify_provenance_tier("hf_dataset:wikipedia"), "primary_source")
            conn.close()
    def test_pooled_ro_conn_cached_zstd_idempotent(self):
        with tempfile.TemporaryDirectory() as td:
            db = Path(td) / "q.db"
            conn = sqlite3.connect(str(db))
            conn.execute("CREATE TABLE facts(id INTEGER PRIMARY KEY, title TEXT, body_zstd BLOB, body_sha256 TEXT, provenance_tier TEXT)")
            for i in range(50):
                conn.execute("INSERT INTO facts(title,body_zstd,body_sha256,provenance_tier) VALUES(?,?,?,?)", (f"row {i}", b"\x01" + zlib.compress(f"body {i}".encode()), str(i), "primary_source"))
            conn.execute("CREATE VIRTUAL TABLE facts_fts USING fts5(title,content='')")
            conn.executescript("INSERT INTO facts_fts(rowid,title) SELECT id,title FROM facts;")
            conn.commit()
            conn.close()
            r1 = m.query_compact_tkg(db, "row", limit=3)
            r2 = m.query_compact_tkg(db, "row", limit=3)
            self.assertEqual(len(r1), 3)
            self.assertEqual([x["id"] for x in r1], [x["id"] for x in r2])
            self.assertTrue(all(x["body"].startswith("body ") for x in r1))
            m._remove_sqlite_files(db)

    def test_query_compact_tkg_fts5_topk_cte_and_tier_fallback(self):
        with tempfile.TemporaryDirectory() as td:
            db = Path(td) / "c.db"
            conn = sqlite3.connect(str(db))
            conn.execute("CREATE TABLE facts(id INTEGER PRIMARY KEY, title TEXT, body_zstd BLOB, body_sha256 TEXT, provenance_tier TEXT)")
            for i in range(30):
                conn.execute("INSERT INTO facts(title,body_zstd,body_sha256,provenance_tier) VALUES(?,?,?,?)", (f"alpha alpha alpha {i}", b"\x01" + zlib.compress(f"unv {i}".encode()), str(i), "teacher_unverified"))
            for i in range(2):
                conn.execute("INSERT INTO facts(title,body_zstd,body_sha256,provenance_tier) VALUES(?,?,?,?)", (f"alpha verified {i}", b"\x01" + zlib.compress(f"ver {i}".encode()), f"v{i}", "primary_source"))
            conn.execute("CREATE VIRTUAL TABLE facts_fts USING fts5(title,content='')")
            conn.executescript("INSERT INTO facts_fts(rowid,title) SELECT id,title FROM facts;")
            conn.commit()
            conn.close()
            res = m.query_compact_tkg(db, "alpha", limit=2)
            self.assertEqual(len(res), 2)
            self.assertTrue(all(x["provenance_tier"] == "primary_source" for x in res))
            self.assertTrue(all(x["body"].startswith("ver ") for x in res))
            m._remove_sqlite_files(db)

    def test_self_test(self):
        r=subprocess.run([sys.executable,str(Path(__file__).resolve().parents[1]/"tools/omniworld/cere_tkg_optimizer_rsi.py"),"--self-test"],capture_output=True,text=True)
        self.assertEqual(r.returncode,0,r.stdout+r.stderr)
        self.assertEqual(json.loads(r.stdout)["wrong_acc"],0)

if __name__=="__main__": unittest.main()
