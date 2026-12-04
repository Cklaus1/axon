#!/usr/bin/env python3
"""Unit, fuzz, and bit-exact parity (`WrongAcc == 0`) tests for `polyglot_host_accel.py`."""

from __future__ import annotations

import json
import os
import random
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import polyglot_host_accel as pha  # noqa: E402


class TestPolyglotHostAccelCompilationAndCache(unittest.TestCase):
    def test_native_compile_and_sha256_cache_hit(self) -> None:
        with tempfile.TemporaryDirectory(prefix="test_polyglot_host_cache_") as td:
            a1 = pha.PolyglotHostAccel(cache_dir=td, disable=False)
            self.assertTrue(a1.is_accelerated(), a1.status_dict())
            self.assertIsNotNone(a1.polyglot_so_path)
            self.assertIsNotNone(a1.pyext_so_path)
            self.assertTrue(a1.polyglot_so_path.is_file())
            self.assertTrue(a1.pyext_so_path.is_file())
            self.assertFalse(a1.polyglot_cache_hit)
            self.assertFalse(a1.pyext_cache_hit)

            # Second instantiation against same cache dir MUST hit SHA-256 cache
            a2 = pha.PolyglotHostAccel(cache_dir=td, disable=False)
            self.assertTrue(a2.is_accelerated())
            self.assertTrue(a2.polyglot_cache_hit)
            self.assertTrue(a2.pyext_cache_hit)
            self.assertEqual(a1.polyglot_so_path, a2.polyglot_so_path)
            self.assertEqual(a1.pyext_so_path, a2.pyext_so_path)

    def test_opt_out_flag_and_env_fallback(self) -> None:
        acc_disabled = pha.PolyglotHostAccel(disable=True)
        self.assertFalse(acc_disabled.is_accelerated())
        self.assertEqual(acc_disabled.backend, "python_fallback")

        old = os.environ.get("AXON_DISABLE_POLYGLOT_ACCEL")
        try:
            os.environ["AXON_DISABLE_POLYGLOT_ACCEL"] = "1"
            acc_env = pha.PolyglotHostAccel()
            self.assertFalse(acc_env.is_accelerated())
            self.assertEqual(acc_env.backend, "python_fallback")
        finally:
            if old is None:
                os.environ.pop("AXON_DISABLE_POLYGLOT_ACCEL", None)
            else:
                os.environ["AXON_DISABLE_POLYGLOT_ACCEL"] = old


class TestTokenizerAndRadixBitExactParity(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.acc = pha.get_default_accel()
        assert cls.acc.is_accelerated(), f"Expected native accel: {cls.acc.status_dict()}"

    def test_all_128_ascii_chars_and_edge_cases(self) -> None:
        vocabs = [
            {},
            {"a": 0, "b": 1, "ab": 2},
            {
                "fn": 300, "def": 301, "return": 302, "int64_t": 303,
                "123": 304, "  ": 305, "\n": 306, "a": 500, "_": 501,
            },
        ]
        all_ascii = "".join(chr(c) for c in range(128))
        samples = [
            "",
            " ",
            "a",
            "ab",
            "aba",
            "123abc_456 def return int64_t",
            "  \t\n\v\f\r\x1c\x1d\x1e\x1f  ",
            all_ascii,
            all_ascii * 25,  # > 2048 chars (heap buffer path)
            'quote " and backslash \\ and ctrl \x01\x07\x08\x0c\x1b',
        ]
        wrong_acc = 0
        for vocab in vocabs:
            for s in samples:
                py_ids, py_lp = pha.tokenize_prompt_py(s, vocab)
                c_ids, c_lp = self.acc.tokenize_prompt(s, vocab)
                if py_ids != c_ids or py_lp != c_lp:
                    wrong_acc += 1
                if self.acc.count_tokens(s, vocab) != len(py_ids):
                    wrong_acc += 1
        self.assertEqual(wrong_acc, 0)

    def test_randomized_ascii_fuzz_250_prompts(self) -> None:
        rng = random.Random(20261204)
        vocab = {
            "a": 0, "b": 1, "ab": 2, "fn": 1000, "let": 1001, "return": 1002,
            "00": 1003, "  ": 1004, "foo_bar": 1005,
        }
        alphabet = [chr(c) for c in range(1, 128)]
        wrong_acc = 0
        for _ in range(250):
            n = rng.randint(0, 400)
            s = "".join(rng.choice(alphabet) for _ in range(n))
            py_res = pha.tokenize_prompt_py(s, vocab)
            c_res = self.acc.tokenize_prompt(s, vocab)
            if py_res != c_res:
                wrong_acc += 1
        self.assertEqual(wrong_acc, 0)

    def test_non_ascii_automatic_python_fallback(self) -> None:
        vocab = {"a": 0, "b": 1, "ab": 2}
        unicode_prompts = [
            "Hello 世界 🚀 ab",
            "café résumé naïve 123",
            "αβγδε + fn(x) -> λ",
        ]
        for s in unicode_prompts:
            self.assertEqual(self.acc.tokenize_prompt(s, vocab), pha.tokenize_prompt_py(s, vocab))
            self.assertEqual(self.acc.count_tokens(s, vocab), pha.count_tokens_py(s, vocab))

        # Batch containing a non-ASCII prompt must still match Python oracle bit-for-bit
        self.assertEqual(
            self.acc.run_cere_host_batch(unicode_prompts, vocab),
            pha.run_cere_host_batch_py(unicode_prompts, vocab),
        )

    def test_cere_host_500_prompts_exact_baseline_values(self) -> None:
        vocab = {"a": 0, "b": 1, "ab": 2}
        shared_sys = "You are CERE, a deterministic high-throughput coding engine. Return minimal diffs."
        templates = [
            "Implement SIMD AVX2 mel filterbank reduction for frame size {k} with zero heap allocations.",
            "Refactor async SSE proxy framing loop in crates/axon-loopgate-tee/src/sse.rs chunk={k}.",
            "Verify branchless bitwise mask equivalence for array transform length={k} WrongAcc==0.",
            "Compute radix prefix common token boundary for multi-turn agent trace id={k}.",
            "Optimize JSONL trajectory compaction pipeline throughput target={k} rows/sec.",
        ]
        prompts = [
            f"{shared_sys}\nUser: {templates[i % len(templates)].format(k=i * 17 + 3)}\nAssistant: "
            for i in range(500)
        ]

        py_dig, py_toks, py_hits = pha.run_cere_host_batch_py(prompts, vocab)
        c_dig, c_toks, c_hits = self.acc.run_cere_host_batch(prompts, vocab)

        self.assertEqual((c_dig, c_toks, c_hits), (py_dig, py_toks, py_hits))
        self.assertEqual(c_toks, 92734)
        self.assertEqual(c_hits, 79639)
        self.assertEqual(c_dig, "7d6b3479238a4b8e")

    def test_cere_host_batch_tricky_json_escaping_in_last_piece(self) -> None:
        vocab = {"a": 0, "b": 1, "ab": 2, "return": 999}
        prompts = [
            'ends with quote "',
            'ends with slash \\',
            'ends with tabs\t\t\n\r',
            'ends with ctrl \x00\x01\x08\x0c\x1f',
            '',
            'a' * 3000,
        ]
        self.assertEqual(
            self.acc.run_cere_host_batch(prompts, vocab),
            pha.run_cere_host_batch_py(prompts, vocab),
        )

    def test_radix_tree_and_fnv1a_prefix_score_parity(self) -> None:
        rng = random.Random(42)
        py_tree = pha.RadixPrefixTreePy()
        c_tree = self.acc.make_radix_tree()
        base = [rng.randint(0, 50000) for _ in range(80)]
        seqs = [
            [],
            base,
            base[:40] + [999999, -7, 0],
            base[:40] + [999999, -7, 1],
            base,
        ]
        for i in range(200):
            prefix_len = rng.randint(0, 60)
            tail = [rng.randint(-100, 100000) for _ in range(rng.randint(1, 30))]
            seqs.append(base[:prefix_len] + tail)

        for seq in seqs:
            self.assertEqual(c_tree.insert_and_match(seq), py_tree.insert_and_match(seq))

        for i in range(len(seqs) - 1):
            self.assertEqual(
                self.acc.fnv1a_prefix_score(seqs[i], seqs[i + 1]),
                pha.fnv1a_prefix_score_py(seqs[i], seqs[i + 1]),
            )


class TestSseAndJsonlScannerParity(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.acc = pha.get_default_accel()

    def test_extract_sse_chunks_parity(self) -> None:
        sse = (
            ": heartbeat\n\n"
            'data: {"id": 1, "delta": "fn"}\r\n\r\n'
            'data: {"id": 2, "delta": " add"}\n\n'
            "event: ping\n"
            "data:   \n"
            "data: [DONE]\n\n"
        )
        self.assertEqual(self.acc.extract_sse_chunks(sse), pha.extract_sse_data_chunks_py(sse))
        self.assertEqual(
            self.acc.extract_sse_chunks(sse.encode("utf-8")),
            pha.extract_sse_data_chunks_py(sse.encode("utf-8")),
        )

    def test_jsonl_prefilter_and_dedup_keys_parity(self) -> None:
        lines = [
            json.dumps({"dedup_key": "k1", "meta": {"nested": True}}),
            "   ",
            json.dumps({"ticket_id": "t2", "source": "span"}),
            json.dumps({"task_id": "task-3", "payload": "draft_rejected"}),
            json.dumps({"dedup_key": "escaped\\key\"4", "x": 1}),
            json.dumps({"dedup_key": 12345, "x": 2}),
            json.dumps({"dedup_key": None, "ticket_id": "fallback-after-null"}),
            json.dumps({"other": "no_key"}),
            "{torn json line",
            '["not", "a", "dict"]',
            json.dumps({"dedup_key": "unicode-αβγ"}),
        ]
        raw = ("\n".join(lines) + "\n").encode("utf-8")

        for needles in ([], ["draft_rejected"], ["ticket_id", "task_id"]):
            self.assertEqual(
                self.acc.scan_jsonl_prefilter(raw, needles),
                pha.scan_jsonl_prefilter_py(raw, needles),
            )

        with tempfile.TemporaryDirectory(prefix="test_jsonl_dedup_") as td:
            p = Path(td) / "telemetry.jsonl"
            p.write_bytes(raw)
            self.assertEqual(
                self.acc.scan_jsonl_dedup_keys(p),
                pha.scan_jsonl_dedup_keys_py(p),
            )
            # Missing file
            self.assertEqual(
                self.acc.scan_jsonl_dedup_keys(Path(td) / "missing.jsonl"),
                (set(), 0),
            )


if __name__ == "__main__":
    unittest.main()
