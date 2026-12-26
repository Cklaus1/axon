import json
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools" / "forge_inkling_eval"))

import archevolve_llm_topology_synth as synth


_GOOD_DENOVO_SRC = """class CandidateOperator(TokenMixerContract):
    domain_mode = 'verifier'
    operator_kind = 'denovo_llm_topology'
    is_causal = True
    def __init__(self, d_model: int, n_heads: int = 4):
        super().__init__(d_model, n_heads)
        self.norm = nn.LayerNorm(d_model)
        self.conv = nn.Conv1d(d_model, d_model, kernel_size=3, groups=d_model)
        self.gate = nn.Linear(d_model, d_model)
        self.alpha = nn.Parameter(torch.zeros(d_model))
    def kv_bytes_per_token(self) -> int:
        return int(self.d_model * 2)
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm(x)
        c = F.silu(self.conv(F.pad(h.transpose(1, 2), (2, 0))).transpose(1, 2))
        return x + self.alpha.view(1, 1, -1) * (c * torch.sigmoid(self.gate(h)))
"""

_LEAKY_SRC = """class CandidateOperator(TokenMixerContract):
    domain_mode = 'verifier'
    operator_kind = 'denovo_llm_topology'
    is_causal = True
    def __init__(self, d_model: int, n_heads: int = 4):
        super().__init__(d_model, n_heads)
        self.proj = nn.Linear(d_model, d_model)
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.proj(x.mean(dim=1, keepdim=True).expand_as(x))
"""


class TestArchEvolveDeNovoSynth(unittest.TestCase):
    def test_load_targeted_synth_domains_orders_high_priority_first(self) -> None:
        self.assertEqual(synth.load_targeted_synth_domains("/nonexistent/queue.json"), [])
        with tempfile.TemporaryDirectory() as td:
            qp = Path(td) / "queue.json"
            qp.write_text(json.dumps({
                "targets": [
                    {"slot": "eco_dream_surrogate", "priority": "normal", "reason": "gate_held_baseline"},
                    {"slot": "eco_verifier_prm", "priority": "high", "reason": "gate_held_baseline"},
                    {"slot": "acestep_music_temporal", "priority": "high", "reason": "gate_held_baseline"},
                ]
            }), encoding="utf-8")
            got = synth.load_targeted_synth_domains(qp)
            doms = [d for d, _ in got]
            self.assertEqual(doms[:2], ["verifier", "music_sfx"])
            self.assertEqual(doms[2], "surrogate")

    def test_clean_synthesized_source_ignores_think_and_preserves_unsafe_imports(self) -> None:
        broken_in_think = (
            "<think>First I will write a partial class that leaks future time steps.\n"
            "class CandidateOperator(TokenMixerContract):\n"
            "    def forward(self, x: torch.Tensor) -> torch.Tensor:\n"
            "        return x.mean(dim=1, keepdim=True).expand_as(x)\n</think>\n"
            "Here is the final strict-causal operator:\n```python\n{_GOOD_DENOVO_SRC}```\n"
        ).replace("{_GOOD_DENOVO_SRC}", _GOOD_DENOVO_SRC)
        cleaned = synth._clean_synthesized_source(broken_in_think)
        self.assertNotIn("<think>", cleaned)
        self.assertIn("class CandidateOperator(TokenMixerContract):", cleaned)
        # The clean operator (without the unsafe import) passes verification
        self.assertTrue(synth.verify_synthesized_candidate(cleaned)["ok"])

        # An unsafe `import os` before the class is preserved and rejected by the AST sandbox
        unsafe = (
            "<think>reasoning...\n```python\nimport os\nclass CandidateOperator(TokenMixerContract):\n"
            "    def forward(self, x: torch.Tensor) -> torch.Tensor:\n        return x\n```\n"
        )
        cleaned_unsafe = synth._clean_synthesized_source(unsafe)
        self.assertIn("import os", cleaned_unsafe)
        self.assertFalse(synth.verify_synthesized_candidate(cleaned_unsafe)["ok"])

    def test_synthesize_denovo_with_traceback_repair_and_hardware_laws(self) -> None:
        prompts_seen: list[str] = []

        def _mock_chat(p: str) -> str:
            prompts_seen.append(p)
            if "FAILED strict verification" in p:
                return f"```python\n{_GOOD_DENOVO_SRC}```"
            return f"```python\n{_LEAKY_SRC}```"

        res = synth.synthesize_denovo_topology_for_domain(
            "verifier",
            top_elites=[{"name": "champ_v1", "iso_score": 15.2, "kv_bytes_per_token": 128, "source": _GOOD_DENOVO_SRC}],
            cross_domain_elites=[{"domain": "pde_field", "iso_score": 33.1, "source": _GOOD_DENOVO_SRC}],
            blocked_slot_info={"slot": "eco_verifier_prm", "priority": "high", "reason": "gate_held_baseline"},
            chat_fn=_mock_chat,
            model="cereworld-35b",
            max_repairs=2,
        )
        self.assertTrue(res["ok"], res)
        self.assertEqual(res["paper_id"], "denovo_bottleneck")
        self.assertEqual(res["attempts"], 2)
        self.assertEqual(res["wrong_acc"], 0)
        self.assertIn("E2M1 NVFP4", prompts_seen[0])
        self.assertIn("eco_verifier_prm", prompts_seen[0])
        self.assertIn("CROSS-DOMAIN DONOR MOTIF", prompts_seen[0])

    def test_run_synthesis_batch_denovo_and_hybrid_with_queue(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            qp = root / "queue.json"
            qp.write_text(json.dumps({"targets": [{"slot": "eco_verifier_prm", "priority": "high", "reason": "gate_held_baseline"}]}), encoding="utf-8")
            rep = synth.run_synthesis_batch(
                ["llm"],
                n_per_domain=1,
                model="cereworld-35b",
                out_dir=root / "out",
                archive_path=root / "none.json",
                tkg_path=root / "none.sqlite",
                ledger_path=root / "ledger.jsonl",
                chat_fn=lambda p: f"```python\n{_GOOD_DENOVO_SRC}```",
                synth_mode="denovo",
                prioritize_targeted_queue=True,
                queue_path=qp,
            )
            self.assertTrue(rep["ok"])
            self.assertEqual(rep["results"][0]["domain"], "verifier")
            self.assertEqual(rep["results"][0]["synth_mode"], "denovo")
            self.assertEqual(rep["verified_written"], 1)  # deduped same sha across 2 domains

    def test_harvest_archevolve_rlvr_pairs(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            arch = root / "archive.json"
            arch.write_text(json.dumps({
                "map_elites": {
                    "elites": [
                        {"domain": "verifier", "name": "win_op", "sha256": "aaaa1111", "iso_score": 16.0, "kv_bytes_per_token": 128, "source": _GOOD_DENOVO_SRC},
                        {"domain": "verifier", "name": "lose_op", "sha256": "bbbb2222", "iso_score": 12.0, "kv_bytes_per_token": 256, "source": _GOOD_DENOVO_SRC + "\n# slower\n"},
                        {"domain": "verifier", "name": "too_close", "sha256": "cccc3333", "iso_score": 15.8, "kv_bytes_per_token": 128, "source": _GOOD_DENOVO_SRC + "\n# close\n"},
                    ]
                }
            }), encoding="utf-8")
            out_j = root / "rlvr.jsonl"
            res = synth.harvest_archevolve_rlvr_pairs(arch, out_j, min_score_gap=0.5)
            self.assertTrue(res["ok"])
            self.assertEqual(res["pairs_written"], 1)
            self.assertEqual(res["domains_covered"], 1)
            self.assertEqual(res["wrong_acc"], 0)
            rows = [json.loads(l) for l in out_j.read_text(encoding="utf-8").splitlines() if l.strip()]
            self.assertEqual(len(rows), 1)
            self.assertTrue(rows[0]["verified"])
            self.assertEqual(rows[0]["score_delta"], 4.0)


    def test_looped_arch_guidance_and_idempotent_seed(self) -> None:
        self.assertIn("Gated DeltaProduct", synth.HARDWARE_LAWS_GUIDANCE)
        self.assertIn("Elastic Latent Recurrence", synth.HARDWARE_LAWS_GUIDANCE)
        self.assertEqual(synth.SLOT_TO_ARCHEVOLVE_DOMAIN["looped_gdp_llm"], "llm")
        self.assertEqual(synth.SLOT_TO_ARCHEVOLVE_DOMAIN["looped_fermion_kv_sparse"], "long_ctx_sparse_attn")
        with tempfile.TemporaryDirectory() as td:
            qp = Path(td) / "queue.json"
            qp.write_text(json.dumps({"targets": [{"slot": "eco_verifier_prm", "priority": "high"}]}), encoding="utf-8")
            first = synth.seed_looped_arch_targets(qp)
            second = synth.seed_looped_arch_targets(qp)
            self.assertEqual(first, second)
            slots = [t["slot"] for t in second["targets"]]
            self.assertEqual(slots, ["eco_verifier_prm", "looped_gdp_llm", "looped_fermion_kv_sparse"])
            self.assertEqual({d for d, _ in synth.load_targeted_synth_domains(qp)}, {"verifier", "llm", "long_ctx_sparse_attn"})


if __name__ == "__main__":
    unittest.main()
