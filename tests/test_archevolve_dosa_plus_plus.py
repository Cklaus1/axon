import sys, unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools" / "forge_inkling_eval"))
import torch
from archevolve_code import SEED_SOURCES, compile_candidate_source, eval_operator_llm
from archevolve_rsi_domains import RSI_SEED_SOURCES, eval_operator_rsi_domain
from archevolve_llm_topology_synth import verify_synthesized_candidate, sample_tkg_papers_for_domain

SEEDS = {
    "dosa_neighbor_pooled_topk_mixer": SEED_SOURCES,
    "graft_zero_init_dosa_pooled_topk": RSI_SEED_SOURCES,
    "dosa_query_fold_single_load_attn": RSI_SEED_SOURCES,
    "dosa_block_pooled_rerank_attn": RSI_SEED_SOURCES,
    "a11e_dosa_preqkv_pooled_topk_mixer": SEED_SOURCES,
}

class TestDoSAPlusPlus(unittest.TestCase):
    def test_all_compile_and_causal(self):
        for name, srcs in SEEDS.items():
            with self.subTest(name=name):
                self.assertIn(name, srcs)
                cls, _ = compile_candidate_source(srcs[name])
                res = verify_synthesized_candidate(srcs[name], d_model=64, seq_len=32)
                self.assertTrue(res["ok"], res)
                self.assertLessEqual(res["max_causal_leak"], 1e-6)

    def test_graft_step0_identity(self):
        cls, _ = compile_candidate_source(RSI_SEED_SOURCES["graft_zero_init_dosa_pooled_topk"])
        m = cls(d_model=64, n_heads=4)
        x = torch.randn(2, 16, 64)
        with torch.no_grad():
            self.assertEqual(float((m(x) - x).abs().max()), 0.0)

    def test_eval_operator_llm(self):
        cls, _ = compile_candidate_source(SEED_SOURCES["dosa_neighbor_pooled_topk_mixer"])
        r = eval_operator_llm(cls, torch.device("cpu"), d_model=64, n_layers=2, steps=2, lr=3e-3, seq_len=32, batch_size=4, seed=42)
        self.assertGreater(r["iso_score"], 0); self.assertGreater(r["tok_per_s"], 0)

    def test_eval_rsi_graft_and_long_ctx(self):
        for name, domain, seq in [
            ("graft_zero_init_dosa_pooled_topk", "frozen_backbone_graft", 128),
            ("dosa_query_fold_single_load_attn", "long_ctx_sparse_attn", 128),
            ("dosa_query_fold_single_load_attn", "long_ctx_sparse_attn", 256),
            ("dosa_block_pooled_rerank_attn", "long_ctx_sparse_attn", 128),
        ]:
            with self.subTest(name=name, seq=seq):
                cls, _ = compile_candidate_source(RSI_SEED_SOURCES[name])
                r = eval_operator_rsi_domain(domain, cls, torch.device("cpu"), d_model=64, n_layers=2, steps=2, lr=3e-3, seq_len=seq, batch_size=4, seed=42)
                self.assertEqual(r["domain"], domain); self.assertGreater(r["iso_score"], 0)
                self.assertGreater(r["speed"], 0); self.assertEqual(r["speed_unit"], "tok/s")
                if domain == "long_ctx_sparse_attn":
                    self.assertTrue(0.0 < r["sigreg_iso"] <= 1.0)
                    self.assertTrue(0.0 <= r["needle_acc"] <= 1.0)
                    self.assertEqual(r["seq_len"], seq)


    def test_a11e_mixer_and_dirac_graft_and_long_ctx_512(self):
        self.assertIn("a11e_dosa_preqkv_pooled_topk_mixer", SEED_SOURCES)
        src=SEED_SOURCES["a11e_dosa_preqkv_pooled_topk_mixer"]
        self.assertNotIn("import ", src); self.assertNotIn("@", src)
        cls,_=compile_candidate_source(src)
        res=verify_synthesized_candidate(src, d_model=64, seq_len=32)
        self.assertTrue(res["ok"], res); self.assertLessEqual(res["max_causal_leak"], 1e-6)
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools" / "omniworld"))
        from cereworld_35b_l39_graft_canary import DiracPreQKVConv4Graft, verify_step0_identity_and_causality
        v=verify_step0_identity_and_causality(DiracPreQKVConv4Graft(d_model=32), 32)
        self.assertEqual(v["step0_identity_err"], 0.0); self.assertEqual(v["max_causal_leak"], 0.0)
        cls2,_=compile_candidate_source(RSI_SEED_SOURCES["dosa_query_fold_single_load_attn"])
        r=eval_operator_rsi_domain("long_ctx_sparse_attn", cls2, torch.device("cpu"), d_model=64, n_layers=2, steps=2, lr=3e-3, seq_len=512, batch_size=4, seed=42)
        self.assertEqual(r["seq_len"],512); self.assertGreater(r["iso_score"],0); self.assertTrue(0.0<=r["needle_acc"]<=1.0)

    def test_sample_papers_long_ctx(self):
        papers = sample_tkg_papers_for_domain("long_ctx_sparse_attn", limit=5, seed=42)
        self.assertTrue(papers)
        kws = ("dosa", "sparse", "attention", "query", "context", "rerank")
        self.assertTrue(any(any(k in (p.get("title", "") + " " + p.get("summary", "")).lower() for k in kws) for p in papers))

    def test_long_ctx_un_saturates_short_seq_len(self):
        # seq_len >= 128 is honored verbatim; shorter default calls un-saturate to T=512 (16 needles)
        cls, _ = compile_candidate_source(RSI_SEED_SOURCES["dosa_query_fold_single_load_attn"])
        for short_seq in (32, 64, 16):
            r = eval_operator_rsi_domain("long_ctx_sparse_attn", cls, torch.device("cpu"), d_model=64, n_layers=2, steps=2, lr=3e-3, seq_len=short_seq, batch_size=4, seed=42)
            self.assertEqual(r["seq_len"], 512, f"short seq_len={short_seq} should un-saturate to 512")
        r128 = eval_operator_rsi_domain("long_ctx_sparse_attn", cls, torch.device("cpu"), d_model=64, n_layers=2, steps=2, lr=3e-3, seq_len=128, batch_size=4, seed=42)
        self.assertEqual(r128["seq_len"], 128)

if __name__ == "__main__":
    unittest.main()
