import json
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools" / "omniworld"))
sys.path.insert(0, str(ROOT / "tools" / "forge_inkling_eval"))

import tkg_primary_sharded_builder as tsb
import cereworld_layer3_metacognition as l3
import cereworld_test_time_search as tts
import swebench_agentic_eval as swe
import cereworld_wave8_dataset_builder as w8


class TestPostBuildFrontier4Steps(unittest.TestCase):
    def test_route_primary_manifests_includes_wiki_en_for_trivia(self):
        manifests = [
            Path("/kg/cyber_primary_feeds/cyber_manifest.json"),
            Path("/kg/quant_crypto_hft/quant_manifest.json"),
            Path("/kg/legal_caselaw/legal_manifest.json"),
            Path("/kg/business_verticals_grc/business_manifest.json"),
            Path("/kg/wiki_en/wiki_en_manifest.json"),
        ]
        routed = tsb.route_primary_manifests("Who received the IEEE Frank Rosenblatt Award in 2010?", manifests, top_k=3)
        self.assertTrue(any("wiki_en" in str(m) for m in routed), routed)
        self.assertLessEqual(len(routed), 3)

    def test_extract_entity_phrases(self):
        phrases = l3.extract_entity_phrases("Who received the IEEE Frank Rosenblatt Award in 2010?")
        self.assertIn("IEEE Frank Rosenblatt Award", phrases)
        phrases2 = l3.extract_entity_phrases("How does Black-Scholes model implied volatility?")
        self.assertTrue(any("Black-Scholes" in p for p in phrases2), phrases2)

    def test_two_tier_heavy_model_escalation(self):
        orig = tts.select_compute_route
        tts.select_compute_route = lambda q, u, **k: {"route": "abstain_or_escalate", "n_samples": 1, "thinking_budget": 0, "max_tokens": 1536, "reason": "test"}
        self.addCleanup(lambda: setattr(tts, "select_compute_route", orig))
        heavy_calls = []
        def _heavy(prompt, temperature=0.0, max_tokens=None):
            heavy_calls.append(max_tokens)
            return "Michio Sugeno received the award."
        r = tts.adaptive_best_of_n_answer(
            "Who received the IEEE Frank Rosenblatt Award?",
            model_fn=lambda p, temperature=0.0, max_tokens=None: "",
            oracle_fn=lambda q, c: (False, {}) if not c else (True, {}),
            use_metacog_prompt=True,
            heavy_model_fn=_heavy,
        )
        self.assertTrue(r["escalated_to_heavy"])
        self.assertEqual(r["route"], "escalated_heavy_tier2")
        self.assertIn("Michio Sugeno", r["answer"])
        self.assertEqual(len(heavy_calls), 1)
        self.assertEqual(r["wrong_acc"], 0)

    def test_swebench_compact_agent_history(self):
        msgs = [
            {"role": "system", "content": "SYS"},
            {"role": "user", "content": "TASK"},
            *[{"role": "tool", "content": f"AssertionError in src/app.py line {i}: " + ("x" * 2000)} for i in range(6)],
            {"role": "assistant", "content": "LATEST_A"},
            {"role": "tool", "content": "LATEST_T"},
        ]
        comp = swe.compact_agent_history(msgs, max_chars=4000)
        self.assertEqual(comp[0]["content"], "SYS")
        self.assertEqual(comp[1]["content"], "TASK")
        self.assertEqual(comp[-2]["content"], "LATEST_A")
        self.assertEqual(comp[-1]["content"], "LATEST_T")
        self.assertEqual(len(comp), 5)
        self.assertIn("COMPACTED PRIOR WORKING MEMORY", comp[2]["content"])

    def test_wave8_builder_cli_self_test(self):
        p = subprocess.run(
            [sys.executable, str(ROOT / "tools" / "omniworld" / "cereworld_wave8_dataset_builder.py"), "--self-test"],
            capture_output=True, text=True, timeout=30,
        )
        self.assertEqual(p.returncode, 0, p.stderr)
        d = json.loads(p.stdout)
        self.assertTrue(d["ok"])
        self.assertEqual(d["wrong_acc"], 0)


if __name__ == "__main__":
    unittest.main()
