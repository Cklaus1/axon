import json
import math
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools" / "forge_inkling_eval"))
sys.path.insert(0, str(ROOT / "tools" / "omniworld"))

import torch
from PIL import Image
from archevolve_code import compile_candidate_source
from archevolve_llm_topology_synth import verify_synthesized_candidate
from archevolve_rsi_domains import RSI_SEED_SOURCES, eval_operator_rsi_domain
from cereworld_frontier_extended_eval import (
    CEREBUILD_SEMANTIC_ID_PALETTE,
    render_cerebuild_semantic_conditioning_pass,
    render_cerebuild_topdown_preview,
)


class TestStreamRenderH3(unittest.TestCase):
    def test_fast_causal_vae_codec_seed(self):
        name = "streamrender_fast_causal_vae_codec"
        self.assertIn(name, RSI_SEED_SOURCES)
        src = RSI_SEED_SOURCES[name]
        self.assertNotIn("import ", src)
        self.assertNotIn("@", src)
        cls, _ = compile_candidate_source(src)
        self.assertEqual(getattr(cls, "domain_mode", None), "codec")
        self.assertTrue(getattr(cls, "is_causal", False))
        res = verify_synthesized_candidate(src, d_model=64, seq_len=32)
        self.assertTrue(res["ok"], res)
        self.assertLessEqual(res["max_causal_leak"], 1e-6)
        ev = eval_operator_rsi_domain(
            "codec", cls, torch.device("cpu"), d_model=64, n_layers=2, steps=4, lr=3e-3, seq_len=32, batch_size=4, seed=42
        )
        self.assertEqual(ev["domain"], "codec")
        self.assertTrue(math.isfinite(ev["iso_score"]))
        self.assertGreater(ev["iso_score"], 0.0)

    def test_2step_consistency_diffusion_seed(self):
        name = "streamrender_h3_2step_consistency_diff"
        self.assertIn(name, RSI_SEED_SOURCES)
        src = RSI_SEED_SOURCES[name]
        self.assertNotIn("import ", src)
        self.assertNotIn("@", src)
        cls, _ = compile_candidate_source(src)
        self.assertEqual(getattr(cls, "domain_mode", None), "diffusion")
        self.assertFalse(getattr(cls, "is_causal", True))
        res = verify_synthesized_candidate(src, d_model=64, seq_len=32)
        self.assertTrue(res["ok"], res)
        ev = eval_operator_rsi_domain(
            "diffusion", cls, torch.device("cpu"), d_model=64, n_layers=2, steps=4, lr=3e-3, seq_len=32, batch_size=4, seed=42
        )
        self.assertEqual(ev["domain"], "diffusion")
        self.assertTrue(math.isfinite(ev["iso_score"]))
        self.assertGreater(ev["iso_score"], 0.0)

    def test_cerebuild_semantic_conditioning_pass_and_backward_compat(self):
        ir = {
            "world_id": "neon_harbor",
            "world_bounds_m": {"x": [-100.0, 100.0], "z": [-100.0, 100.0]},
            "constraints": {"clear_corridors": [{"from": [-80.0, 0.0], "to": [80.0, 0.0]}]},
            "structures": [
                {"pos": [-40.0, -40.0], "semantic_id": 1, "height": 12.0},
                {"pos": [40.0, -40.0], "semantic_id": 7, "height": 6.0},
                {"pos": [40.0, 40.0], "semantic_id": 8, "height": 1.0},
            ],
            "props": [{"pos": [-40.0, 40.0]}],
        }
        self.assertEqual(CEREBUILD_SEMANTIC_ID_PALETTE[7], "signage_text")
        self.assertEqual(CEREBUILD_SEMANTIC_ID_PALETTE[8], "mirror_water")
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            out = render_cerebuild_semantic_conditioning_pass(ir, td_path / "h3")
            self.assertTrue(out["ok"])
            self.assertTrue(out["streamrender_h3_ready"])
            self.assertEqual(out["wrong_acc"], 0)
            self.assertGreater(out["corridor_pixels"], 0)
            self.assertGreater(out["structure_pixels"], 0)
            self.assertGreater(out["prop_pixels"], 0)

            sem_img = Image.open(out["semantic_id_png"])
            dep_img = Image.open(out["depth_elevation_png"])
            self.assertEqual(sem_img.size, (256, 256))
            self.assertEqual(dep_img.size, (256, 256))
            self.assertEqual(sem_img.mode, "L")
            vals = set(sem_img.getdata())
            for expected_id in (0, 1, 7, 8, 9, 10):
                self.assertIn(expected_id, vals)

            manifest = json.loads(Path(out["manifest_path"]).read_text(encoding="utf-8"))
            self.assertTrue(manifest["streamrender_h3_ready"])

            # Existing topdown preview remains 100% backward compatible
            prev = render_cerebuild_topdown_preview(ir, td_path / "preview.png")
            self.assertTrue(prev["ok"])
            self.assertEqual(prev["wrong_acc"], 0)
            self.assertTrue(Path(prev["png_path"]).is_file())


if __name__ == "__main__":
    unittest.main()
