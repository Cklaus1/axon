#!/usr/bin/env python3
"""Hermetic CPU tests for the CereWorld 35B L39 frozen-backbone graft canary."""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools" / "omniworld"))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools" / "forge_inkling_eval"))


class TestL39GraftCanary(unittest.TestCase):
    def _make_fake_archive(self, tmp: Path) -> Path:
        from archevolve_code import SEED_SOURCES
        src = SEED_SOURCES["muon_fastweight_mixer"]
        archive = tmp / "ARCHEVOLVE_MAP_ELITES.json"
        archive.write_text(json.dumps({
            "map_elites": {"elites": [
                {"name": "ext_llm_synth_frozen_backbone_graft_efb7ffd5__g5_struct_muse_gated_swa_wrap__x_1",
                 "domain": "frozen_backbone_graft", "iso_score": 0.9, "source": src},
            ]}}), encoding="utf-8")
        return archive

    def test_load_graft_operator_class(self):
        import cereworld_35b_l39_graft_canary as m
        with tempfile.TemporaryDirectory() as tmp:
            archive = self._make_fake_archive(Path(tmp))
            op_cls, name, sha = m.load_graft_operator_class(archive)
            self.assertTrue(callable(op_cls))
            self.assertIn("efb7ffd5", name)
            self.assertEqual(len(sha), 64)

    def test_step0_identity_and_causality(self):
        import torch
        import cereworld_35b_l39_graft_canary as m
        class _ZeroResidual(torch.nn.Module):
            def __init__(self, d):
                super().__init__(); self.lin = torch.nn.Linear(d, d, bias=False)
                with torch.no_grad(): self.lin.weight.zero_()
            def forward(self, x):
                assert self.lin.weight.abs().max() == 0.0
                return x + self.lin(x)
        v = m.verify_step0_identity_and_causality(_ZeroResidual(32), 32)
        self.assertTrue(v["ok"])
        self.assertEqual(v["step0_identity_err"], 0.0)
        self.assertEqual(v["max_causal_leak"], 0.0)

    def test_train_and_eval_l39_graft(self):
        import torch
        import cereworld_35b_l39_graft_canary as m
        from archevolve_code import compile_candidate_source, SEED_SOURCES
        op_cls, _ = compile_candidate_source(SEED_SOURCES["muon_fastweight_mixer"])
        torch.manual_seed(0)
        lm_head = torch.randn(32, 32)
        items = [{"h": torch.randn(1, 6, 32),
                  "labels": torch.randint(0, 32, (1, 6)),
                  "loss_mask": torch.ones(1, 6)} for _ in range(3)]
        res = m.train_and_eval_l39_graft(op_cls(d_model=32), items, items, lm_head, steps=2)
        self.assertTrue(res["mean_val_kl"] == res["mean_val_kl"])  # finite/NaN-safe
        self.assertLess(res["val_loss_delta"], 1.0)

    def test_benchmark_latency(self):
        import cereworld_35b_l39_graft_canary as m
        from archevolve_code import compile_candidate_source, SEED_SOURCES
        op_cls, _ = compile_candidate_source(SEED_SOURCES["muon_fastweight_mixer"])
        r = m.benchmark_graft_latency(op_cls(d_model=32), 32, iters=2)
        self.assertGreater(r["speed_ratio"], 0.0)
        self.assertEqual(r["passes_speed_gate"], r["speed_ratio"] >= 0.95)

    def test_non_gpu0_refusal(self):
        from cereworld_35b_v33_wave2_local_trainer import Wave2SafetyError, validate_gpu0_device_str
        self.assertEqual(validate_gpu0_device_str("cuda"), "cuda:0")
        self.assertEqual(validate_gpu0_device_str("cpu"), "cpu")
        with self.assertRaises(Wave2SafetyError):
            validate_gpu0_device_str("cuda:1")
        with self.assertRaises(Wave2SafetyError):
            validate_gpu0_device_str("cere-t4")

    def test_cli_flags_parse_cleanly(self):
        import cereworld_35b_l39_graft_canary as m
        rc = m.main([
            "--self-test",
            "--init-lora", "/tmp/init-lora",
            "--max-samples", "7",
            "--steps", "3",
            "--lr", "0.001",
            "--kl-beta", "0.05",
        ])
        self.assertEqual(rc, 0)

    def test_load_l39_hiddens_uses_lm_head_w(self):
        import cereworld_35b_l39_graft_canary as m
        import inspect
        src = inspect.getsource(m._load_l39_hiddens)
        self.assertIn("lm_head_w", src)
        self.assertIn('hasattr(model, "lm_head_w")', src)
        self.assertIn("lm_head_t.detach().float().cpu()", src)

    def test_load_l39_hiddens_no_transformers(self):
        import cereworld_35b_l39_graft_canary as m
        import inspect
        src = inspect.getsource(m._load_l39_hiddens)
        self.assertNotIn("AutoModelForCausalLM", src)
        self.assertIn("load_qwen4_35b_full40", src)
        self.assertIn("load_wave2_bundle_rows", src)
        self.assertIn("_encode_chat_rows", src)


if __name__ == "__main__":
    unittest.main()