import inspect
import json
import sys
import tempfile
import unittest
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools" / "forge_inkling_eval"))

import archevolve_code as ae
import archevolve_rsi_domains as rsi


class TestArchEvolvePerfAndRsi(unittest.TestCase):
    def test_canonicalize_bandit_op_collapses_hgt_and_const(self) -> None:
        self.assertEqual(ae.canonicalize_bandit_op("const_0.15_up"), "const_jitter")
        self.assertEqual(ae.canonicalize_bandit_op("hgt_householder_genomic_seq"), "hgt_householder")
        self.assertEqual(ae.canonicalize_bandit_op("hgt_dsv41_olora_world"), "hgt_dsv41_olora")
        self.assertEqual(ae.canonicalize_bandit_op("hgt_dsv41_kv_compress_control"), "hgt_dsv41_kv_compress")
        self.assertEqual(ae.canonicalize_bandit_op("hgt_dsv41_sqrtsoftplus_pde_field"), "hgt_dsv41_sqrtsoftplus")
        self.assertEqual(ae.canonicalize_bandit_op("hgt_resid_damp_frozen_backbone_graft"), "hgt_resid_damp")
        self.assertEqual(ae.canonicalize_bandit_op("hgt_skip_gate_vla_action_gen"), "hgt_skip_gate")
        self.assertEqual(ae.canonicalize_bandit_op("hgt_mish_codec"), "hgt_mish")

        b = ae.MutationOperatorBandit.from_json({
            "trials": {"hgt_householder_codec": 10, "hgt_householder_world": 5},
            "wins": {"hgt_householder_codec": 2.0, "hgt_householder_world": 1.0},
            "exploration_c": 1.2,
        })
        self.assertEqual(b.trials["hgt_householder"], 15)
        self.assertEqual(b.wins["hgt_householder"], 3.0)
        b.record("hgt_householder_pde_field", won=True)
        self.assertEqual(b.trials["hgt_householder"], 16)
        self.assertEqual(b.wins["hgt_householder"], 4.0)

    def test_eval_operator_rsi_domain_accepts_use_bf16(self) -> None:
        sig = inspect.signature(rsi.eval_operator_rsi_domain)
        self.assertIn("use_bf16", sig.parameters)
        seed_src = next(v for k, v in rsi.RSI_SEED_SOURCES.items() if "verifier" in k)
        cls, _ = ae.compile_candidate_source(seed_src)
        res = rsi.eval_operator_rsi_domain(
            "verifier", cls, device=torch.device("cpu"), d_model=32, n_layers=1, steps=4, lr=3e-3, use_bf16=True
        )
        self.assertIn("iso_score", res)

    def test_evaluated_shas_persisted_and_skips_reeval_plus_stage23_cache_and_roundrobin(self) -> None:
        ext_src = (
            "class CandidateOperator(TokenMixerContract):\n"
            "    domain_mode = 'codec'\n"
            "    operator_kind = 'custom_ext'\n"
            "    is_causal = True\n"
            "    def __init__(self, d_model: int, n_heads: int = 4):\n"
            "        super().__init__(d_model, n_heads)\n"
            "        self.proj = nn.Linear(d_model, d_model)\n"
            "    def kv_bytes_per_token(self) -> int:\n"
            "        return int(self.d_model * 2)\n"
            "    def forward(self, x: torch.Tensor) -> torch.Tensor:\n"
            "        return x + 0.1 * torch.tanh(self.proj(x))\n"
        )
        with tempfile.TemporaryDirectory() as td:
            cdir = Path(td) / "cands"
            cdir.mkdir()
            (cdir / "ext_codec_test.py").write_text(ext_src, encoding="utf-8")
            rep_path = Path(td) / "report.json"

            # Cycle 1: evaluates external file + seeds + Stage-2 + Stage-3 on non-priority domain 'codec'
            rep1 = ae.run_evolution(
                device=torch.device("cpu"),
                mode="codec",
                generations=1,
                budget=0,
                steps_s1=4,
                steps_s2=4,
                include_stage3=True,
                candidate_dir=str(cdir),
                seed=42,
            )
            self.assertEqual(rep1["wrong_acc"], 0)
            self.assertGreaterEqual(len(rep1["evaluated_shas"]), 1)
            # Round-robin Stage-3 covered 'codec' (not in legacy 5 priority domains!)
            codec_elites1 = [e for e in rep1["map_elites"]["elites"] if e["domain"] == "codec"]
            self.assertTrue(any("stage3_codec_scale" in e["metrics"] for e in codec_elites1))
            rep_path.write_text(json.dumps(rep1), encoding="utf-8")

            # Cycle 2 (resumed): skips ALL already-evaluated SHAs + caches Stage-2 & Stage-3!
            rep2 = ae.run_evolution(
                device=torch.device("cpu"),
                mode="codec",
                generations=1,
                budget=0,
                steps_s1=4,
                steps_s2=4,
                include_stage3=True,
                candidate_dir=str(cdir),
                seed=42,
                resume_path=rep_path,
                resume_report_path=rep_path,
            )
            self.assertEqual(rep2["evaluated"], 0)
            self.assertGreaterEqual(rep2["stage2_skipped_cached"], 1)
            self.assertGreaterEqual(rep2["stage3_skipped_cached"], 1)


if __name__ == "__main__":
    unittest.main()
