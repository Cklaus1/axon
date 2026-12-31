#!/usr/bin/env python3
"""Unit tests for tools/omniworld/colab_axon_math_prover_foundry.py (100% hermetic CPU)."""
from __future__ import annotations

import argparse
import ast
import importlib.util
import json
import sys
import tarfile
import tempfile
import types
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.omniworld import colab_axon_math_prover_foundry as prover  # noqa: E402


def _ns(**kw):
    return argparse.Namespace(**kw)


class BundleTests(unittest.TestCase):
    def setUp(self):
        self.td = tempfile.TemporaryDirectory()
        self.root = Path(self.td.name)
        self.src = self.root / "data"
        self.src.mkdir()
        prover.write_jsonl(
            self.src / "test.jsonl",
            [
                {"id": "t1", "formal_statement": "theorem foo : 1 = 1 := by rfl"},
                {"id": "t2", "formal_statement": "theorem bar : 2 = 2 := by rfl"},
                {"id": "t3", "formal_statement": "no proof here"},
            ],
        )
        prover.write_jsonl(
            self.src / "validation.jsonl",
            [
                {"id": "v1", "formal_statement": "theorem val1 : 1 = 1 := by rfl"},
                {"id": "v2", "formal_statement": "theorem val2 : 2 = 2 := by rfl"},
            ],
        )
        self.bench = self.root / "bench.json"
        self.bench.write_text(json.dumps({"test_proved_ids": ["t1"], "val_proved_ids": ["v1"]}), encoding="utf-8")

    def tearDown(self):
        self.td.cleanup()

    def bundle(self, **kw):
        out = self.root / "out"
        rc = prover.cmd_bundle(
            _ns(
                out_dir=str(out),
                minif2f_dir=str(self.src),
                bench_json=str(self.bench),
                splits="test,validation",
                include_solved=kw.get("include_solved", False),
            )
        )
        self.assertEqual(rc, 0)
        return out

    def test_filtering_and_manifest(self):
        out = self.bundle()
        rows = prover.read_jsonl(out / "unsolved_problems.jsonl")
        self.assertEqual([r["theorem_name"] for r in rows], ["bar", "minif2f_test_t3", "val2"])
        man = json.loads((out / "bundle_manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(man["schema"], prover.SCHEMA)
        self.assertEqual(man["total_unsolved"], 3)
        self.assertEqual(man["counts_per_split"], {"test": 2, "validation": 1})
        self.assertEqual(man["unsolved_problems_sha256"], prover.sha256_file(out / "unsolved_problems.jsonl"))

    def test_include_solved(self):
        rows = prover.read_jsonl(self.bundle(include_solved=True) / "unsolved_problems.jsonl")
        self.assertEqual(len(rows), 5)

    def test_tarball_integrity(self):
        out = self.bundle()
        with tarfile.open(out / "axon_math_minif2f_colab_bundle.tar.gz") as tf:
            self.assertEqual(set(tf.getnames()), {"unsolved_problems.jsonl", "bundle_manifest.json"})
            self.assertEqual(
                tf.extractfile("unsolved_problems.jsonl").read(),
                (out / "unsolved_problems.jsonl").read_bytes(),
            )


class ScriptTests(unittest.TestCase):
    def _load_generated_module(self, td: Path, **kw):
        out = td / "prover_gen.py"
        defaults = dict(
            out_script=str(out),
            prover_model="deepseek-ai/DeepSeek-Prover-V2-7B",
            pass_k=4,
            batch_size=2,
            max_new_tokens=256,
            temperature=0.8,
            checkpoint_every=5,
        )
        defaults.update(kw)
        self.assertEqual(prover.cmd_write_prover_script(_ns(**defaults)), 0)
        txt = out.read_text(encoding="utf-8")
        ast.parse(txt)
        spec = importlib.util.spec_from_file_location("generated_prover_mod", out)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod, txt

    def test_ast_and_config(self):
        with tempfile.TemporaryDirectory() as td:
            _, txt = self._load_generated_module(
                Path(td),
                prover_model="Qwen/Qwen2.5-Math-7B-Instruct",
                pass_k=256,
                batch_size=8,
                max_new_tokens=512,
                temperature=0.9,
            )
            self.assertIn("PASS_K = 256", txt)
            self.assertIn("Qwen/Qwen2.5-Math-7B-Instruct", txt)
            self.assertIn("PROVER_EXPORT_READY", txt)
            self.assertIn("/content/minif2f_candidates.jsonl", txt)
            self.assertIn("bfloat16", txt)
            self.assertIn("SamplingParams", txt)

    def test_generated_vllm_backend_real_sampling_and_cheat_filter(self):
        with tempfile.TemporaryDirectory() as td:
            mod, _ = self._load_generated_module(Path(td), pass_k=4, batch_size=2)

            fake_vllm = types.ModuleType("vllm")

            class FakeSamplingParams:
                def __init__(self, **kwargs):
                    self.kwargs = kwargs

            fake_vllm.SamplingParams = FakeSamplingParams
            orig_vllm = sys.modules.get("vllm")
            sys.modules["vllm"] = fake_vllm
            try:
                seen_calls = []

                class FakeLLM:
                    def generate(self, prompts, params):
                        seen_calls.append((list(prompts), params.kwargs))
                        res = []
                        for _ in prompts:
                            outs = [
                                types.SimpleNamespace(text="```lean4\ntheorem t : 1 = 1 := by\n  norm_num\n```"),
                                types.SimpleNamespace(text="  sorry\n```"),
                                types.SimpleNamespace(text="  rfl"),
                                types.SimpleNamespace(text="  norm_num"),  # duplicate of #1
                            ]
                            res.append(types.SimpleNamespace(outputs=outs))
                        return res

                probs = [
                    {"theorem_name": "p1", "formal_statement": "theorem p1 : 1 = 1 := by", "split": "test", "id": "1"},
                    {"theorem_name": "p2", "formal_statement": "theorem p2 : 2 = 2 := by", "split": "test", "id": "2"},
                ]
                cands, cheats = mod.generate_candidates(FakeLLM(), "vllm", probs)
                self.assertEqual(len(seen_calls), 1)
                self.assertEqual(seen_calls[0][1]["n"], 4)
                self.assertEqual(cheats, 2)  # 1 sorry per problem
                # 2 unique clean proofs per problem ("norm_num", "rfl")
                self.assertEqual(len(cands), 4)
                self.assertEqual({c["proof"] for c in cands}, {"norm_num", "rfl"})
            finally:
                if orig_vllm is None:
                    sys.modules.pop("vllm", None)
                else:
                    sys.modules["vllm"] = orig_vllm

    def test_generated_transformers_backend_real_sampling(self):
        with tempfile.TemporaryDirectory() as td:
            mod, _ = self._load_generated_module(Path(td), pass_k=3, batch_size=2)

            class FakeArray:
                def __init__(self, rows):
                    self.rows = rows
                    self.shape = (len(rows), len(rows[0]))

                def __getitem__(self, key):
                    _, col_slice = key
                    return [r[col_slice] for r in self.rows]

            class FakeTok:
                pad_token_id = 0
                eos_token_id = 0

                def __call__(self, prompt, return_tensors="pt"):
                    return {"input_ids": FakeArray([[1, 2, 3]])}

                def batch_decode(self, seqs, skip_special_tokens=True):
                    mapping = {10: "rfl", 11: "sorry", 12: "linarith"}
                    return [mapping[s[0]] for s in seqs]

            class FakeModel:
                device = "cpu"
                calls = 0

                def generate(self, **kwargs):
                    self.calls += 1
                    n = kwargs["num_return_sequences"]
                    if self.calls == 1:
                        return FakeArray([[1, 2, 3, 10], [1, 2, 3, 11]][:n])
                    return FakeArray([[1, 2, 3, 12]][:n])

            fake_torch = types.ModuleType("torch")

            class _NoGrad:
                def __enter__(self):
                    return None

                def __exit__(self, *a):
                    return False

            fake_torch.no_grad = _NoGrad
            orig_torch = sys.modules.get("torch")
            sys.modules["torch"] = fake_torch
            try:
                mdl = FakeModel()
                probs = [{"theorem_name": "p1", "formal_statement": "theorem p1 : 1 = 1 := by", "split": "val", "id": "1"}]
                cands, cheats = mod.generate_candidates((FakeTok(), mdl), "transformers", probs)
                self.assertEqual(mdl.calls, 2)  # chunk 2 + chunk 1 == pass_k=3
                self.assertEqual(cheats, 1)
                self.assertEqual([c["proof"] for c in cands], ["rfl", "linarith"])
            finally:
                if orig_torch is None:
                    sys.modules.pop("torch", None)
                else:
                    sys.modules["torch"] = orig_torch


class VerifyTests(unittest.TestCase):
    def run_verify(self, rows, receipt=None, verifier_cmd=None):
        with tempfile.TemporaryDirectory() as td_str:
            td = Path(td_str)
            art = td / "c.jsonl"
            prover.write_jsonl(art, rows)
            rec = td / "r.json"
            rc = prover.cmd_verify_import(
                _ns(
                    artifact=str(art),
                    receipt=str(receipt) if receipt else None,
                    out_receipt=str(rec),
                    out_sft_jsonl=str(td / "sft.jsonl"),
                    out_neg_jsonl=str(td / "neg.jsonl"),
                    verifier_cmd=verifier_cmd,
                )
            )
            return rc, (json.loads(rec.read_text(encoding="utf-8")) if rec.exists() else None), td

    def test_valid_multi_candidate_and_exact_dedup(self):
        rc, r, _ = self.run_verify(
            [
                {"theorem_name": "a", "proof": "rfl"},
                {"theorem_name": "a", "proof": "norm_num"},
                {"theorem_name": "a", "proof": "rfl"},  # exact duplicate
                {"theorem_name": "b", "proof": "simp [Nat.add_comm]"},
            ]
        )
        self.assertEqual(rc, 0)
        self.assertEqual(r["wrong_acc"], 0)
        self.assertEqual(r["verified_candidates"], 3)
        self.assertEqual(r["duplicate_candidates"], 1)
        self.assertEqual(r["unique_theorems_covered"], 2)

    def test_cheats_rejected(self):
        for cheat in ("sorry", "admit", "axiom foo", "native_decide", "unsafe x", "cheat", "simp ("):
            rc, r, _ = self.run_verify([{"theorem_name": "a", "proof": cheat}])
            self.assertEqual(rc, 0)
            self.assertEqual(r["wrong_acc"], 0)
            self.assertEqual(r["verified_candidates"], 0)
            self.assertEqual(r["rejected_cheats"], 1, cheat)

    def test_sha_mismatch(self):
        with tempfile.TemporaryDirectory() as td_str:
            td = Path(td_str)
            art = td / "c.jsonl"
            prover.write_jsonl(art, [{"theorem_name": "a", "proof": "rfl"}])
            bad = td / "bad.json"
            bad.write_text(json.dumps({"sha256": "0" * 64}), encoding="utf-8")
            rc = prover.cmd_verify_import(
                _ns(
                    artifact=str(art),
                    receipt=str(bad),
                    out_receipt=None,
                    out_sft_jsonl=None,
                    out_neg_jsonl=None,
                    verifier_cmd=None,
                )
            )
            self.assertEqual(rc, 2)

    def test_tarball_artifact(self):
        with tempfile.TemporaryDirectory() as td_str:
            td = Path(td_str)
            inner = td / "c.jsonl"
            prover.write_jsonl(inner, [{"theorem_name": "a", "proof": "rfl"}])
            tar = td / "c.tar.gz"
            with tarfile.open(tar, "w:gz") as tf:
                tf.add(inner, arcname="minif2f_candidates.jsonl")
            rec = td / "r.json"
            rc = prover.cmd_verify_import(
                _ns(
                    artifact=str(tar),
                    receipt=None,
                    out_receipt=str(rec),
                    out_sft_jsonl=None,
                    out_neg_jsonl=None,
                    verifier_cmd=None,
                )
            )
            self.assertEqual(rc, 0)
            self.assertEqual(json.loads(rec.read_text(encoding="utf-8"))["verified_candidates"], 1)


if __name__ == "__main__":
    unittest.main()
