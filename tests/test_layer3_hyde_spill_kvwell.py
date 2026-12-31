import math
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools" / "omniworld"))
sys.path.insert(0, str(ROOT / "tools" / "forge_inkling_eval"))

import torch
from archevolve_code import compile_candidate_source
from archevolve_llm_topology_synth import verify_synthesized_candidate
from archevolve_rsi_domains import RSI_SEED_SOURCES, eval_operator_rsi_domain
from cereworld_layer3_metacognition import (
    WholeSymbolSpillGuard,
    assess_epistemic_uncertainty,
    build_metacog_prompt,
    extract_exact_symbols,
    retrieve_metacog_context,
)


class TestHydeSpillAndKvWell(unittest.TestCase):
    def test_confidence_gated_hyde_skips_when_lexical_confident(self):
        gen_calls = []
        search_calls = []
        extra = [
            {"title": "Planck Constant", "body": "The Planck constant was defined as 6.62607015e-34 J s in 2019.", "source": "primary", "provenance_tier": "primary_source"},
            {"title": "SI Redefinition", "body": "The 2019 SI redefinition fixed the Planck constant exact numerical value.", "source": "primary", "provenance_tier": "primary_source"},
        ]
        ctx = retrieve_metacog_context(
            "What is the exact Planck constant value fixed in 2019?",
            extra_evidence=extra,
            hyde_generator_fn=lambda q: (gen_calls.append(q) or f"Hypothetical: {q}"),
            hyde_search_fn=lambda hq: (search_calls.append(hq) or []),
            hyde_uncertainty_threshold=0.55,
        )
        self.assertFalse(ctx["hyde_fired"])
        self.assertEqual(ctx["hyde_hits_added"], 0)
        self.assertEqual(len(gen_calls), 0)
        self.assertEqual(len(search_calls), 0)

    def test_confidence_gated_hyde_fires_when_uncertain(self):
        gen_calls = []
        ctx = retrieve_metacog_context(
            "Which subtle aquatic creature sleeps with one hemisphere awake?",
            hyde_generator_fn=lambda q: (gen_calls.append(q) or "Dolphins exhibit unihemispheric slow-wave sleep."),
            hyde_search_fn=lambda hq: [
                {"title": "Unihemispheric Sleep", "body": "Bottlenose dolphins sleep with one brain hemisphere awake.", "source": "ivf", "provenance_tier": "primary_source"}
            ],
            hyde_uncertainty_threshold=0.55,
        )
        self.assertTrue(ctx["hyde_fired"])
        self.assertEqual(ctx["hyde_hits_added"], 1)
        self.assertEqual(len(gen_calls), 1)
        self.assertTrue(any("hyde_dense" in (h.get("retrieval_channels") or []) for h in ctx["l1_hits"]))

    def test_whole_symbol_spill_guard_bloom_and_rehydration_and_prompt(self):
        g = WholeSymbolSpillGuard(n_bytes=128)
        self.assertEqual(g.bytes_used(), 128)
        self.assertIn("ROOK-2214-DELTA", extract_exact_symbols("Contract code ROOK-2214-DELTA signed in 2024."))
        g.record_evicted("Audit code ROOK-2214-DELTA and token FR-9184-42K were archived.")
        g.record_retained("Active summary mentions token FR-9184-42K.")
        self.assertEqual(g.check_query("Verify ROOK-2214-DELTA and FR-9184-42K"), ["ROOK-2214-DELTA"])

        # Auto-rehydration when an overflow hit beyond max_l1 holds the queried exact symbol:
        # two higher-title-overlap docs fill max_l1=2, evicting the archived exact-symbol doc,
        # which the 128B SPILL Bloom guard detects and rehydrates into l1_hits.
        extras = [
            {"title": "Archived Key", "body": "Secret anchor ROOK-2214-DELTA belongs to Sector 7.", "source": "p", "provenance_tier": "primary_source"},
            {"title": "Sector owns registry", "body": "Which sector owns general assets.", "source": "p", "provenance_tier": "primary_source"},
            {"title": "Sector owns log", "body": "Which sector owns backup storage.", "source": "p", "provenance_tier": "primary_source"},
        ]
        ctx = retrieve_metacog_context(
            "Which sector owns ROOK-2214-DELTA?",
            extra_evidence=extras,
            max_l1=2,
            enable_spill_guard=True,
        )
        self.assertEqual(ctx["spill_guard_bytes"], 128)
        self.assertGreaterEqual(ctx["spill_rehydrated"], 1)
        self.assertTrue(any("ROOK-2214-DELTA" in str(h.get("body", "")) for h in ctx["l1_hits"]))
        self.assertEqual(ctx["spilled_symbols"], [])

        # When a symbol is truly missing from the cropped window, [SPILL_GUARD] is injected fail-closed
        prompt = build_metacog_prompt("Check HERON-0455-KILO", [], [], [], [], {}, spilled_symbols=["HERON-0455-KILO"])
        self.assertIn("[SPILL_GUARD]", prompt)
        self.assertIn("HERON-0455-KILO", prompt)

    def test_relevance_reranking_outranks_alphabetical_offtopic_compact_hits(self):
        # Simulate dense IVF hits from alphabetically-ordered compact_dbs: the off-topic
        # "aa_..." shard is queried first (idx 0) and the relevant Wikipedia shard last,
        # exactly matching the live SimpleQA-50 A/B failure where off-topic hits could
        # fill dedup[:max_l1] and evict relevant hits before truncation.
        off_topic = {
            "title": "Alpha domain note", "body": "General accounting ledger journal entry policy for quarterly close.",
            "source": "compact_db:aa", "provenance_tier": "primary_source",
        }
        relevant = {
            "title": "+Wikipedia:Alan Turing", "body": "Alan Turing was an English mathematician and logician.",
            "source": "compact_db:wiki", "provenance_tier": "primary_source",
        }
        ctx = retrieve_metacog_context(
            "Who was Alan Turing?",
            extra_evidence=[off_topic, relevant],
            max_l1=1,
            enable_spill_guard=False,
        )
        self.assertEqual(len(ctx["l1_hits"]), 1)
        self.assertIn("Alan Turing", ctx["l1_hits"][0]["title"])

    def test_offtopic_l1_evidence_bumps_uncertainty_for_hyde_trigger(self):
        off_topic_hits = [{"title": "Random unrelated note", "body": "Completely unrelated topic entirely."}]
        res = assess_epistemic_uncertainty("Who was Ada Lovelace, an 19th century mathematician?", off_topic_hits, [])
        self.assertTrue(res["needs_web_search"])
        self.assertGreaterEqual(res["uncertainty_score"], 0.60)

    def test_narmer_cls_kv_well_surprisal_attn_seed(self):
        name = "narmer_cls_kv_well_surprisal_attn"
        self.assertIn(name, RSI_SEED_SOURCES)
        src = RSI_SEED_SOURCES[name]
        self.assertNotIn("import ", src)
        self.assertNotIn("@", src)
        cls, _ = compile_candidate_source(src)
        self.assertEqual(getattr(cls, "domain_mode", None), "long_ctx_sparse_attn")
        self.assertTrue(getattr(cls, "is_causal", False))
        res = verify_synthesized_candidate(src, d_model=64, seq_len=32)
        self.assertTrue(res["ok"], res)
        self.assertLessEqual(res["max_causal_leak"], 1e-6)
        ev = eval_operator_rsi_domain(
            "long_ctx_sparse_attn", cls, torch.device("cpu"), d_model=64, n_layers=2, steps=3, lr=3e-3, seq_len=128, batch_size=4, seed=42
        )
        self.assertEqual(ev["domain"], "long_ctx_sparse_attn")
        self.assertTrue(math.isfinite(ev["iso_score"]))
        self.assertGreater(ev["iso_score"], 0.0)


    def test_kv_fwht4_window_expand_well_attn_seed(self):
        name = "kv_fwht4_window_expand_well_attn"
        self.assertIn(name, RSI_SEED_SOURCES)
        src = RSI_SEED_SOURCES[name]
        self.assertNotIn("import ", src)
        self.assertNotIn("@", src)
        cls, _ = compile_candidate_source(src)
        self.assertEqual(getattr(cls, "domain_mode", None), "long_ctx_sparse_attn")
        self.assertTrue(getattr(cls, "is_causal", False))
        op = cls(d_model=64, n_heads=4)
        self.assertEqual(op.kv_bytes_per_token(), 16)
        u = torch.randn(2, 4, 8, 16)
        self.assertLess(float((op._fwht4(op._fwht4(u)) - u).abs().max().item()), 1e-5)
        res = verify_synthesized_candidate(src, d_model=64, seq_len=32)
        self.assertTrue(res["ok"], res)
        self.assertLessEqual(res["max_causal_leak"], 1e-6)
        ev = eval_operator_rsi_domain(
            "long_ctx_sparse_attn", cls, torch.device("cpu"), d_model=64, n_layers=2, steps=3, lr=3e-3, seq_len=128, batch_size=4, seed=42
        )
        self.assertEqual(ev["domain"], "long_ctx_sparse_attn")
        self.assertTrue(math.isfinite(ev["iso_score"]))
        self.assertGreater(ev["iso_score"], 0.0)


if __name__ == "__main__":
    unittest.main()
