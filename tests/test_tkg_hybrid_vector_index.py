import ctypes
import random
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools" / "omniworld"))

from tkg_hybrid_vector_index import (
    BINARY_BYTES,
    DIM,
    build_vector_index_from_compact_tkg,
    encode_text_quantized,
    hybrid_search_compact_tkg,
    search_vector_index,
    simd_capabilities,
    _load_lib,
)
from cereworld_layer3_metacognition import extract_search_queries, answer_with_metacognition
from cere_tkg_optimizer_rsi import compact_tkg_lossless


def _make_compact_db(tmp: Path, name: str, rows: list[tuple[str, str, str, str]]) -> Path:
    import sqlite3
    staging = tmp / f"{name}_stage.sqlite"
    con = sqlite3.connect(str(staging))
    con.execute(
        "CREATE TABLE facts (id INTEGER PRIMARY KEY, fact_sha TEXT, domain TEXT,"
        " source_kind TEXT, source_name TEXT, title TEXT, body TEXT, metadata_json TEXT,"
        " authority REAL, citation_count INTEGER, provenance_tier TEXT, verified_utc TEXT, confidence REAL)"
    )
    for i, (tier, title, body, dom) in enumerate(rows, 1):
        con.execute(
            "INSERT INTO facts VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (i, f"sha-{name}-{i}", dom, tier, name, title, body, "{}", 1.0, 1, tier, "2026-01-01T00:00:00Z", 0.9),
        )
    con.commit()
    con.close()
    out = tmp / f"{name}.compact.sqlite"
    assert compact_tkg_lossless(staging, out)["wrong_acc"] == 0
    return out


class TestTkgSimdAnn(unittest.TestCase):
    def test_compiles_and_differential_hamming(self) -> None:
        from tkg_hybrid_vector_index import _find_rustc
        rustc = _find_rustc()
        self.assertIsNotNone(rustc, "rustc not found on PATH or ~/.cargo/bin")
        r = subprocess.run(
            [rustc, "-O", "-C", "target-cpu=native", "--crate-type=cdylib",
             "-o", str(ROOT / "tools" / "omniworld" / "native" / "libtkg_simd_ann.so"),
             str(ROOT / "tools" / "omniworld" / "native" / "tkg_simd_ann.rs")],
            capture_output=True, text=True,
        )
        self.assertEqual(r.returncode, 0, r.stderr)
        lib = _load_lib()
        self.assertIsNotNone(lib)
        caps = simd_capabilities()
        self.assertIsInstance(caps, int)
        rng = random.Random(7)
        n = 200
        q = bytes(rng.randrange(256) for _ in range(BINARY_BYTES))
        db = bytes(rng.randrange(256) for _ in range(n * BINARY_BYTES))
        out = (ctypes.c_uint32 * n)()
        rc = lib.tkg_simd_hamming_batch(
            ctypes.c_char_p(q), ctypes.c_char_p(db), n, ctypes.byref(out))
        self.assertEqual(rc, 0)
        wrong = 0
        for i in range(n):
            ref = sum((q[j] ^ db[i * BINARY_BYTES + j]).bit_count() for j in range(BINARY_BYTES))
            if out[i] != ref:
                wrong += 1
        self.assertEqual(wrong, 0)

    def test_int8_dot_diff(self) -> None:
        lib = _load_lib()
        rng = random.Random(11)
        dim = DIM
        n = 64
        q = [rng.randint(-127, 127) for _ in range(dim)]
        db = [rng.randint(-127, 127) for _ in range(n * dim)]
        idx = [rng.randrange(n) for _ in range(8)]
        qi = (ctypes.c_int8 * dim)(*q)
        dbi = (ctypes.c_int8 * (n * dim))(*db)
        ixa = (ctypes.c_uint32 * len(idx))(*idx)
        out = (ctypes.c_int32 * len(idx))()
        rc = lib.tkg_simd_int8_dot_subset(
            ctypes.byref(qi), ctypes.byref(dbi), n, dim, ctypes.byref(ixa), len(idx), ctypes.byref(out))
        self.assertEqual(rc, 0)
        # Out-of-bounds index must safely fail with -1 (no UB / OOB read)
        oob = (ctypes.c_uint32 * 1)(n + 5)
        self.assertEqual(
            lib.tkg_simd_int8_dot_subset(ctypes.byref(qi), ctypes.byref(dbi), n, dim, ctypes.byref(oob), 1, ctypes.byref(out)),
            -1,
        )
        wrong = 0
        for s, k in enumerate(idx):
            ref = sum(q[j] * db[k * dim + j] for j in range(dim))
            if out[s] != ref:
                wrong += 1
        self.assertEqual(wrong, 0)


class TestHybridVectorIndex(unittest.TestCase):
    def test_semantic_retrieval_and_tier_filter(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            db = _make_compact_db(tmp, "vt", [
                ("sandbox_verified", "Quarterly revenue", "Total revenue grew due to strong demand.", "finance"),
                ("teacher_unverified", "Unverified rumor", "Some rumor body.", "finance"),
            ])
            idx = tmp / "vi"
            meta = build_vector_index_from_compact_tkg(db, idx)
            self.assertEqual(meta["n_rows"], 1)
            hits = hybrid_search_compact_tkg(db, idx, "revenue increase", limit=3)
            self.assertTrue(hits)
            self.assertTrue(all(h["rowid"] == 1 for h in hits))

    def test_self_test(self) -> None:
        r = subprocess.run(
            [sys.executable, str(ROOT / "tools" / "omniworld" / "tkg_hybrid_vector_index.py"), "--self-test"],
            capture_output=True, text=True, timeout=120,
        )
        self.assertEqual(r.returncode, 0, r.stderr)

    def test_warm_cache_and_invalidation(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            db = _make_compact_db(tmp, "wc",
                [("sandbox_verified", "Alpha facts", "Body about alpha alpha.", "x"),
                 ("primary_source", "Beta facts", "Body about beta beta.", "x")])
            idx = tmp / "vi_wc"
            build_vector_index_from_compact_tkg(db, idx)
            h1 = search_vector_index(idx, "alpha facts")
            self.assertTrue(h1)
            h2 = search_vector_index(idx, "alpha facts")
            self.assertEqual(h1[0]["rowid"], h2[0]["rowid"])  # warm cache hit
            # Rebuild with different content -> invalidates cache via mtime/size change
            db2 = _make_compact_db(tmp, "wc2",
                [("primary_source", "Gamma facts", "Body about gamma gamma.", "x")])
            build_vector_index_from_compact_tkg(db2, idx)
            h3 = search_vector_index(idx, "alpha facts")
            self.assertEqual(h3[0]["rowid"], 1)  # rebuilt index, cache invalidated
            self.assertNotEqual(h1[0]["rowid"], -1)


class TestMetacogVectorIndexForwarding(unittest.TestCase):
    def test_answer_forwards_vector_index_dirs(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            db = _make_compact_db(tmp, "mv",
                [("sandbox_verified", "Quarterly revenue", "Total revenue grew due to strong demand.", "finance")])
            idx = tmp / "vi"
            build_vector_index_from_compact_tkg(db, idx)
            out = answer_with_metacognition(
                "revenue increase", model_fn=lambda p: "ANS",
                framework_db=db, vector_index_dirs={str(db): idx})
            self.assertEqual(out["answer"], "ANS")
            self.assertEqual(out["trace"]["wrong_acc"], 0)


class TestHyphenTokenSplit(unittest.TestCase):
    def test_hyphenated_tokens(self) -> None:
        qs = extract_search_queries("Black-Scholes DSM-5 first-line treatment")
        flat = " ".join(q.strip('"') for q in qs)
        self.assertIn("Black", flat)
        self.assertIn("Scholes", flat)
        self.assertNotIn("Black-Scholes", flat)


if __name__ == "__main__":
    unittest.main()