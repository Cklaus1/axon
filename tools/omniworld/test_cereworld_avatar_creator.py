import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import cerebuild_player_avatar_art_forge as avart
import cereworld_avatar_creator as avc
import cereworld_live_engine_api as api


class TestCereWorldAvatarCreator(unittest.TestCase):
    def test_catalog_completeness_and_clamping(self) -> None:
        cat = avc.get_avatar_creator_catalog()
        self.assertGreaterEqual(len(cat["hairstyles"]), 16)
        self.assertGreaterEqual(len(cat["facial_hair"]), 8)
        self.assertGreaterEqual(len(cat["wardrobes"]), 16)
        self.assertGreaterEqual(len(cat["voices"]), 12)
        self.assertGreaterEqual(len(cat["origins"]), 8)
        self.assertGreaterEqual(len(cat["emotes"]), 8)
        self.assertGreaterEqual(len(cat["scar_patterns"]), 6)

        norm = avc.validate_and_normalize_avatar({
            "height_cm": 999, "age_years": 3, "muscle_mass": -50,
            "primary_dye": "not-a-hex", "hairstyle": "invalid_style",
        })
        self.assertEqual(norm["height_cm"], 205)
        self.assertEqual(norm["age_years"], 18)
        self.assertEqual(norm["muscle_mass"], 0)
        self.assertEqual(norm["primary_dye"], "#3b82f6")
        self.assertEqual(norm["hairstyle"], "long_flow")

    def test_prompt_to_avatar_and_dna_roundtrip_and_tamper(self) -> None:
        spec = avc.generate_from_prompt(
            "tall scarred silver hair emerald eyes samurai 42 years old winter",
            world_id="zen_sanctuary",
        )
        self.assertEqual(spec["hair_color"], "silver")
        self.assertEqual(spec["eye_color"], "emerald")
        self.assertEqual(spec["wardrobe"], "samurai")
        self.assertEqual(spec["age_years"], 42)
        self.assertEqual(spec["scar_pattern"], "cheek_scar")
        self.assertIn("winter_cloak", spec["weather_layers"])

        code = avc.encode_dna_code(spec)
        self.assertTrue(code.startswith("CERE-DNA-"))
        decoded = avc.decode_dna_code(code)
        self.assertEqual(decoded["wardrobe"], "samurai")
        self.assertEqual(decoded["eye_color"], "emerald")

        # Tamper rejection
        tampered = code[:-1] + ("0" if code[-1] != "0" else "1")
        with self.assertRaises(ValueError):
            avc.decode_dna_code(tampered)

    def test_sqlite_8slot_persistence_and_runtime_art_resolution(self) -> None:
        with tempfile.TemporaryDirectory(prefix="av_db_") as td:
            db = Path(td) / "avatars.sqlite3"
            store = avc.PlayerAvatarStore(db)
            try:
                for i in range(8):
                    store.save("hero_42", avc.randomize_avatar(seed=i), slot=i)
                self.assertEqual(len(store.list_slots("hero_42")), 8)
                with self.assertRaises(ValueError):
                    store.save("hero_42", avc.randomize_avatar(seed=99))
                self.assertTrue(store.set_active("hero_42", 3))
                active = store.active("hero_42")
                self.assertIsNotNone(active)
                rt = avc.compile_runtime_avatar(active)
                self.assertIn("identity_lock_anchor", rt["sensory_v6"])
                self.assertEqual(len(rt["sensory_v6"]["arkit52_baseline"]), 52)
                self.assertTrue(rt["art_assets"]["hair_glb"].endswith(".glb"))
                self.assertTrue(rt["art_assets"]["wardrobe_dye_mask_ktx2"].endswith(".ktx2"))
                self.assertTrue(rt["art_assets"]["emote_bvh"].endswith(".bvh"))
            finally:
                store.close()

    def test_player_avatar_art_vault_forge_and_live_api_handlers(self) -> None:
        with tempfile.TemporaryDirectory(prefix="av_art_") as td:
            media = Path(td)
            res = avart.forge_player_avatar_art(media)
            self.assertTrue(res["ok"])
            self.assertEqual(res["packs"], 7)
            self.assertEqual(len(res["assets"]["hair"]), len(avc.HAIRSTYLES))
            self.assertEqual(len(res["assets"]["wardrobe"]), len(avc.WARDROBES))
            self.assertEqual(len(res["assets"]["iris"]), len(avc.EYE_COLORS))
            self.assertEqual(len(res["assets"]["emotes"]), len(avc.EMOTES))

            db = media / "avatars.sqlite3"
            c1, cat = api.handle_avatar_catalog()
            self.assertEqual(c1, 200); self.assertTrue(cat["ok"])
            c2, gen = api.handle_avatar_from_prompt({"prompt_text": "red hair blue eyes cyber_suit", "world_id": "neon_harbor"})
            self.assertEqual(c2, 200); self.assertTrue(gen["ok"])
            c3, sv = api.handle_avatar_save({"player_id": "p_api", "slot": 0, "avatar": gen["runtime"]["avatar"]}, db_path=db)
            self.assertEqual(c3, 200); self.assertTrue(sv["ok"]); self.assertTrue(sv["dna_code"].startswith("CERE-DNA-"))
            c4, prof = api.handle_avatar_profile({"player_id": "p_api"}, db_path=db)
            self.assertEqual(c4, 200); self.assertTrue(prof["ok"]); self.assertEqual(len(prof["slots"]), 1)


if __name__ == "__main__":
    unittest.main()
