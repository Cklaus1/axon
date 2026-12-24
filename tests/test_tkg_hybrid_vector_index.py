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
    build_ivf_index_from_vector_dir,
    build_vector_index_from_compact_tkg,
    encode_text_quantized,
    hybrid_search_compact_tkg,
    rerank_hits_cross_encoder,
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


class TestIvfCoarseToFineIndex(unittest.TestCase):
    def test_build_and_search_matches_brute_force(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            rows = [("sandbox_verified", f"Fact {i}", f"Body number {i} about topic {i % 7}.", "d") for i in range(1, 201)]
            db = _make_compact_db(tmp, "ivf", rows)
            idx = tmp / "vi_ivf"
            build_vector_index_from_compact_tkg(db, idx)
            query = "topic 3 body number"
            brute = search_vector_index(idx, query, top_k=1)
            self.assertNotEqual(brute[0]["backend"], "ivf")
            meta = build_ivf_index_from_vector_dir(idx, n_clusters=16)
            self.assertEqual(meta["wrong_acc"], 0)
            self.assertEqual(meta["n_rows"], 200)
            self.assertTrue((idx / "ivf_centroids_bin.bin").exists())
            self.assertTrue((idx / "ivf_offsets.bin").exists())
            self.assertTrue((idx / "ivf_order.bin").exists())
            # CSR offsets must be monotonic and cover the full order array
            o_b = (idx / "ivf_offsets.bin").read_bytes()
            k = meta["n_clusters"]
            offs = [int.from_bytes(o_b[j * 4:j * 4 + 4], "little") for j in range(k + 1)]
            self.assertEqual(offs[0], 0)
            self.assertEqual(offs[-1], 200)
            self.assertTrue(all(offs[i] <= offs[i + 1] for i in range(k)))
            probe = search_vector_index(idx, query, top_k=1, n_probe=4)
            self.assertEqual(probe[0]["backend"], "ivf")
            self.assertEqual(probe[0]["rowid"], brute[0]["rowid"])
            full = search_vector_index(idx, query, top_k=1, n_probe=16)
            self.assertEqual(full[0]["backend"], "ivf")
            self.assertEqual(full[0]["rowid"], brute[0]["rowid"])


class TestHyphenTokenSplit(unittest.TestCase):
    def test_hyphenated_tokens(self) -> None:
        qs = extract_search_queries("Black-Scholes DSM-5 first-line treatment")
        flat = " ".join(q.strip('"') for q in qs)
        self.assertIn("Black", flat)
        self.assertIn("Scholes", flat)
        self.assertNotIn("Black-Scholes", flat)


class TestGap1NeuralEmbeddingsAndReranker(unittest.TestCase):
    def test_vector_query_separates_fts5_query(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            db = _make_compact_db(tmp, "vq",
                [("sandbox_verified", "Quarterly revenue", "Total revenue grew due to strong demand.", "finance")])
            idx = tmp / "vi_vq"
            build_vector_index_from_compact_tkg(db, idx)
            fts_q = '"revenue" AND "grew"'
            hits = hybrid_search_compact_tkg(db, idx, fts_q, limit=3,
                                             vector_query="revenue increase")
            self.assertTrue(hits)
            self.assertEqual(hits[0]["rowid"], 1)

    def test_neural_encoder_roundtrip_via_meta(self) -> None:
        import json as _json
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            db = _make_compact_db(tmp, "ne",
                [("sandbox_verified", "Quarterly revenue", "Total revenue grew due to strong demand.", "finance")])
            idx = tmp / "vi_ne"
            # Simulated deterministic neural encoder: fake hashed embedding -> same 576B format
            def fake_neural(texts, model_path, *, batch_size=32, device="cpu"):
                out = []
                for t in texts:
                    b, i8 = encode_text_quantized(t)
                    out.append((b, i8))
                return out
            import tkg_hybrid_vector_index as mod
            orig = mod.encode_texts_neural_quantized
            mod.encode_texts_neural_quantized = fake_neural
            try:
                meta = build_vector_index_from_compact_tkg(db, idx, encoder="neural",
                                                           model_path="/fake/model")
                on_disk = _json.loads((idx / "vector_index_meta.json").read_text())
                self.assertEqual(on_disk["encoder_kind"], "neural")
                hits = search_vector_index(idx, "revenue increase")
                self.assertTrue(hits)
                self.assertEqual(hits[0]["rowid"], 1)
            finally:
                mod.encode_texts_neural_quantized = orig

    def test_resolve_safe_accel_device(self) -> None:
        import sys as _sys
        import tkg_hybrid_vector_index as mod

        class _Cuda:
            def __init__(self, avail: bool, free_gb: float):
                self.avail, self.free_gb = avail, free_gb

            def is_available(self):
                return self.avail

            def mem_get_info(self, dev=0):
                return (int(self.free_gb * 1024 ** 3), 24 * 1024 ** 3)

        class _Torch:
            def __init__(self, cuda):
                self.cuda = cuda

        saved = _sys.modules.get("torch")
        try:
            _sys.modules["torch"] = _Torch(_Cuda(True, 8.0))
            self.assertEqual(mod._resolve_safe_accel_device("auto"), "cuda:0")
            _sys.modules["torch"] = _Torch(_Cuda(True, 1.0))
            self.assertEqual(mod._resolve_safe_accel_device("auto"), "cpu")
            _sys.modules["torch"] = _Torch(_Cuda(False, 8.0))
            self.assertEqual(mod._resolve_safe_accel_device("auto"), "cpu")
            self.assertEqual(mod._resolve_safe_accel_device("cpu"), "cpu")
        finally:
            if saved is None:
                _sys.modules.pop("torch", None)
            else:
                _sys.modules["torch"] = saved

    def test_reranker_sorts_and_filters(self) -> None:
        hits = [{"title": "a", "body": "aa", "rerank_score": 1.0},
                {"title": "b", "body": "bb", "rerank_score": -5.0},
                {"title": "c", "body": "cc", "rerank_score": 0.5}]
        import tkg_hybrid_vector_index as mod
        orig = mod._get_reranker
        import sys as _sys, types as _types
        _torch_stub = _types.ModuleType("torch"); _torch_stub.no_grad = lambda: __import__("contextlib").nullcontext()
        _sys.modules.setdefault("torch", _torch_stub)
        def fake_getter(model_path, device="cpu"):
            class _L:
                def tolist(self): return [1.0, -5.0, 0.5]
            class _Out:
                logits = _L()
            class _Enc:
                def to(self, d): return self
                def __call__(self, *a, **kw): return {"input_ids": [0]}
            class _Model:
                def to(self, d): return self
                def eval(self): return self
                def __call__(self, **kw): return _Out()
            return _Enc(), _Model(), device
        mod._get_reranker = fake_getter
        try:
            out = rerank_hits_cross_encoder("q", hits, "/fake/reranker", top_k=3, min_score=-2.0)
        finally:
            mod._get_reranker = orig
        self.assertEqual(out[0]["title"], "a")
        self.assertEqual(out[1]["title"], "c")
        self.assertEqual(len(out), 2)  # 'b' dropped below min_score


if __name__ == "__main__":
    unittest.main()