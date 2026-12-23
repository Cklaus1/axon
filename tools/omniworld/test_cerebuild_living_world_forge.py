import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import cerebuild_living_world_forge as lwf
import cerebuild_world_recipe_bench as wrb


class TestCereBuildLivingWorldForge(unittest.TestCase):
    def test_forge_two_worlds_binary_headers_and_manifest(self) -> None:
        with tempfile.TemporaryDirectory(prefix="lw_test_") as td:
            media = Path(td)
            res = lwf.forge_all(media, "aethergate_frontier,chat_sandbox")
            self.assertTrue(res["ok"])
            self.assertEqual(res["worlds_forged"], 2)
            self.assertEqual(res["dimensions_added"], 30)
            man_p = media / "living_world_manifest.json"
            self.assertTrue(man_p.is_file())
            man = json.loads(man_p.read_text(encoding="utf-8"))
            self.assertEqual(man["worlds_forged"], 2)

            glbs = list(media.rglob("*.glb"))
            ktxs = list(media.rglob("*.ktx2"))
            pngs = list(media.rglob("*.png"))
            bvhs = list(media.rglob("*.bvh"))
            cubes = list(media.rglob("*.cube"))
            self.assertGreaterEqual(len(glbs), 100)
            self.assertGreaterEqual(len(ktxs), 8)
            self.assertGreaterEqual(len(pngs), 8)
            self.assertGreaterEqual(len(bvhs), 4)
            self.assertEqual(len(cubes), 6)

            for p in glbs:
                self.assertEqual(p.read_bytes()[:4], b"glTF", p.name)
            for p in ktxs:
                self.assertEqual(p.read_bytes()[:12], lwf.KTX2_MAGIC, p.name)
            for p in pngs:
                self.assertEqual(p.read_bytes()[:8], b"\x89PNG\r\n\x1a\n", p.name)
            for p in bvhs:
                txt = p.read_text(encoding="utf-8")
                self.assertIn("HIERARCHY", txt)
                self.assertIn("MOTION", txt)
            for p in cubes:
                self.assertIn("LUT_3D_SIZE", p.read_text(encoding="utf-8"))

    def test_world_recipe_bench_56_dimensions_pass(self) -> None:
        with tempfile.TemporaryDirectory(prefix="wrb56_test_") as td:
            media = Path(td)
            wrb._build_passing_world(media / "zen_sanctuary", "zen_sanctuary")
            # Overwrite living_world dims with actual forged artifacts to verify real compatibility
            lwf.forge_world_living_assets("zen_sanctuary", media)
            rep = wrb.check_world("zen_sanctuary", media)
            self.assertEqual(rep["dimension_count"], 60)
            self.assertEqual(rep["score"], 100.0, rep["missing"])
            self.assertEqual(rep["group_scores"]["living_world"], 100.0)
            self.assertTrue(rep["passed"])

    def test_custom_world_fallback_and_scaffold_56(self) -> None:
        with tempfile.TemporaryDirectory(prefix="lw_custom_") as td:
            media = Path(td)
            r = lwf.forge_world_living_assets("solar_citadel_custom", media)
            self.assertEqual(r["dimensions_forged"], 30)
            rep = wrb.check_world("solar_citadel_custom", media)
            self.assertEqual(rep["group_scores"]["living_world"], 100.0, rep["missing"])
        scaf = wrb.scaffold_world_recipe("solar_citadel_custom", genre="open_world_rpg")
        self.assertEqual(scaf["dimension_count"], 60)
        self.assertTrue(any("cerebuild_living_world_forge.py" in c for c in scaf["forge_commands"]))


if __name__ == "__main__":
    unittest.main()
