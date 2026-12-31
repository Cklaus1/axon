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
        self.assertGreaterEqual(len(cat["wardrobes"]), 24)
        self.assertGreaterEqual(len(cat["footwear"]), 10)
        self.assertGreaterEqual(len(cat["hand_props"]), 10)
        self.assertGreaterEqual(len(cat["voices"]), 12)
        self.assertGreaterEqual(len(cat["origins"]), 8)
        self.assertGreaterEqual(len(cat["emotes"]), 8)
        self.assertGreaterEqual(len(cat["scar_patterns"]), 6)

        norm = avc.validate_and_normalize_avatar({
            "height_cm": 999,
            "age_years": 3,
            "muscle_mass": -50,
            "primary_dye": "not-a-hex",
            "hairstyle": "invalid_style",
        })
        self.assertEqual(norm["height_cm"], 205)
        self.assertEqual(norm["age_years"], 18)
        self.assertEqual(norm["muscle_mass"], 0)
        self.assertEqual(norm["primary_dye"], "#3b82f6")
        self.assertEqual(norm["hairstyle"], "long_flow")

    def test_strict_world_appropriate_asset_gating_and_creator_override(self) -> None:
        with tempfile.TemporaryDirectory(prefix="av_world_") as td:
            db = Path(td) / "avatars.sqlite3"
            # Medieval world strictly blocks cyber outfits, cyber scars, holo scanners, racing boots
            ag_cat = avc.get_avatar_creator_catalog(world_id="aethergate_frontier", db_path=db)
            self.assertEqual(ag_cat["filtered_for_world"], "aethergate_frontier")
            self.assertIn("aqueduct_warden_cloak", ag_cat["wardrobes"])
            self.assertNotIn("cyber_suit", ag_cat["wardrobes"])
            self.assertNotIn("racing_firesuit", ag_cat["wardrobes"])
            self.assertNotIn("holo_scanner", ag_cat["hand_props"])
            self.assertNotIn("cyber_circuit", ag_cat["scar_patterns"])

            # Attempting to equip cyber_suit + holo_scanner in aethergate coerces to lore-appropriate defaults
            coerced = avc.validate_and_normalize_avatar({
                "world_id": "aethergate_frontier",
                "wardrobe": "cyber_suit",
                "footwear": "cyber_sneakers",
                "hand_prop": "holo_scanner",
                "scar_pattern": "cyber_circuit",
            })
            self.assertEqual(coerced["wardrobe"], "aqueduct_warden_cloak")
            self.assertEqual(coerced["footwear"], "leather_boots")
            self.assertEqual(coerced["hand_prop"], "forge_hammer")
            self.assertEqual(coerced["scar_pattern"], "none")

            # Neon Harbor allows cyber_suit & holo_scanner, blocks knight_plate
            nh_norm = avc.validate_and_normalize_avatar({
                "world_id": "neon_harbor",
                "wardrobe": "cyber_suit",
                "hand_prop": "holo_scanner",
            })
            self.assertEqual(nh_norm["wardrobe"], "cyber_suit")
            self.assertEqual(nh_norm["hand_prop"], "holo_scanner")
            nh_blocked = avc.validate_and_normalize_avatar({"world_id": "neon_harbor", "wardrobe": "knight_plate"})
            self.assertEqual(nh_blocked["wardrobe"], "rain_detective_trench")

            # World Creator can opt-in to allow_cross_world_cosmetics=True
            store = avc.PlayerAvatarStore(db)
            try:
                pol = store.set_world_policy("aethergate_frontier", {"allow_cross_world_cosmetics": True})
                self.assertTrue(pol["allow_cross_world_cosmetics"])
                ag_open = avc.get_avatar_creator_catalog(world_id="aethergate_frontier", db_path=db)
                self.assertIn("cyber_suit", ag_open["wardrobes"])
                saved = store.save("p1", {"world_id": "aethergate_frontier", "wardrobe": "cyber_suit"}, slot=0)
                self.assertEqual(saved["avatar"]["wardrobe"], "cyber_suit")
            finally:
                store.close()

    def test_world_creator_pet_policies_and_unlock_flow(self) -> None:
        with tempfile.TemporaryDirectory(prefix="av_pet_") as td:
            db = Path(td) / "avatars.sqlite3"
            store = avc.PlayerAvatarStore(db)
            try:
                # 1. earn_in_world default (aethergate_frontier): cannot equip ironhaven_hound before earning
                s1 = store.save("hero_1", {"world_id": "aethergate_frontier", "companion_pet": "ironhaven_hound"}, slot=0)
                self.assertEqual(s1["avatar"]["companion_pet"], "none")

                # Unlock pet via gameplay event -> now equippable!
                u = store.unlock_pet("hero_1", "aethergate_frontier", "ironhaven_hound", source="act1_watch")
                self.assertIn("ironhaven_hound", u["unlocked_pets"])
                s2 = store.save("hero_1", {"world_id": "aethergate_frontier", "companion_pet": "ironhaven_hound"}, slot=0)
                self.assertEqual(s2["avatar"]["companion_pet"], "ironhaven_hound")

                # Reject out-of-world pet unlock when world is lore-locked
                with self.assertRaises(ValueError):
                    store.unlock_pet("hero_1", "aethergate_frontier", "mecha_pup")

                # 2. starter_in_creator default (zen_sanctuary): starter pet immediately equippable
                s3 = store.save("hero_1", {"world_id": "zen_sanctuary", "companion_pet": "shrine_koi_spirit"}, slot=1)
                self.assertEqual(s3["avatar"]["companion_pet"], "shrine_koi_spirit")

                # 3. hybrid default (neon_harbor): starter cyber_stray_cat works, earnable mecha_pup locked until earned
                s4 = store.save("hero_1", {"world_id": "neon_harbor", "companion_pet": "cyber_stray_cat"}, slot=2)
                self.assertEqual(s4["avatar"]["companion_pet"], "cyber_stray_cat")
                s5 = store.save("hero_1", {"world_id": "neon_harbor", "companion_pet": "mecha_pup"}, slot=3)
                self.assertEqual(s5["avatar"]["companion_pet"], "none")

                # 4. World Creator flips zen_sanctuary to disabled -> forces companion_pet='none'
                store.set_world_policy("zen_sanctuary", {"pet_policy": "disabled"})
                s6 = store.save("hero_1", {"world_id": "zen_sanctuary", "companion_pet": "shrine_koi_spirit"}, slot=4)
                self.assertEqual(s6["avatar"]["companion_pet"], "none")
            finally:
                store.close()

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
                self.assertTrue(rt["art_assets"]["footwear_glb"].endswith(".glb"))
                self.assertTrue(rt["art_assets"]["wardrobe_dye_mask_ktx2"].endswith(".ktx2"))
                self.assertTrue(rt["art_assets"]["emote_bvh"].endswith(".bvh"))
            finally:
                store.close()

    def test_player_avatar_art_vault_forge_and_live_api_handlers(self) -> None:
        with tempfile.TemporaryDirectory(prefix="av_art_") as td:
            media = Path(td)
            res = avart.forge_player_avatar_art(media)
            self.assertTrue(res["ok"])
            self.assertEqual(res["packs"], 10)
            self.assertEqual(len(res["assets"]["hair"]), len(avc.HAIRSTYLES))
            self.assertEqual(len(res["assets"]["wardrobe"]), len(avc.WARDROBES))
            self.assertEqual(len(res["assets"]["footwear"]), len(avc.FOOTWEAR))
            self.assertEqual(len(res["assets"]["hand_props"]), len(avc.HAND_PROPS) - 1)
            self.assertEqual(len(res["assets"]["companion_pets"]), len(avc.PETS) - 1)
            self.assertEqual(len(res["assets"]["iris"]), len(avc.EYE_COLORS))
            self.assertEqual(len(res["assets"]["emotes"]), len(avc.EMOTES))

            db = media / "avatars.sqlite3"
            c1, cat = api.handle_avatar_catalog({"world_id": "sunset_speedway", "player_id": "racer_1"}, db_path=db)
            self.assertEqual(c1, 200)
            self.assertTrue(cat["ok"])
            self.assertEqual(cat["filtered_for_world"], "sunset_speedway")
            self.assertEqual(cat["world_policy"]["pet_policy"], "earn_in_world")
            self.assertNotIn("knight_plate", cat["wardrobes"])

            cp, pol_res = api.handle_avatar_world_policy(
                "POST", {}, {"world_id": "sunset_speedway", "pet_policy": "hybrid", "starter_pets": ["paddock_pit_pup"]}, db_path=db
            )
            self.assertEqual(cp, 200)
            self.assertEqual(pol_res["world_policy"]["pet_policy"], "hybrid")

            cu, unl = api.handle_avatar_unlock_pet(
                {"player_id": "racer_1", "world_id": "sunset_speedway", "pet_id": "sky_hawk"}, db_path=db
            )
            self.assertEqual(cu, 200)
            self.assertIn("sky_hawk", unl["unlocked_pets"])

            c2, gen = api.handle_avatar_from_prompt(
                {"prompt_text": "red hair blue eyes cyber_suit", "world_id": "neon_harbor"}, db_path=db
            )
            self.assertEqual(c2, 200)
            self.assertTrue(gen["ok"])
            c3, sv = api.handle_avatar_save(
                {"player_id": "p_api", "slot": 0, "avatar": gen["runtime"]["avatar"]}, db_path=db
            )
            self.assertEqual(c3, 200)
            self.assertTrue(sv["ok"])
            self.assertTrue(sv["dna_code"].startswith("CERE-DNA-"))
            c4, prof = api.handle_avatar_profile({"player_id": "p_api", "world_id": "neon_harbor"}, db_path=db)
            self.assertEqual(c4, 200)
            self.assertTrue(prof["ok"])
            self.assertEqual(len(prof["slots"]), 1)

    def test_profile_photo_to_avatar_pipeline_and_creator_policy_gate(self) -> None:
        import base64
        import io
        import numpy as np
        from PIL import Image

        # Synthesize a realistic 128x128 portrait PNG: blonde hair crown, warm tan face skin, emerald eye band
        arr = np.full((128, 128, 3), (186, 142, 114), dtype=np.uint8)
        arr[0:32, :, :] = (214, 186, 118)       # blonde hair crown
        arr[42:54, 38:56, :] = (40, 176, 104)   # emerald left iris
        arr[42:54, 72:90, :] = (40, 176, 104)   # emerald right iris
        buf = io.BytesIO()
        Image.fromarray(arr, mode="RGB").save(buf, format="PNG")
        png_b64 = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")

        with tempfile.TemporaryDirectory(prefix="av_photo_") as td:
            db = Path(td) / "avatars.sqlite3"
            # 1. Enabled by default -> 200 OK with extracted features, world-scoped wardrobe & privacy invariant
            code, res = api.handle_avatar_from_photo(
                {"world_id": "aethergate_frontier", "player_id": "selfie_1", "image_base64": png_b64},
                db_path=db,
            )
            self.assertEqual(code, 200)
            self.assertTrue(res["ok"])
            self.assertEqual(res["mode"], "photo_to_avatar")
            self.assertFalse(res["photo_analysis"]["raw_photo_retained"])
            self.assertEqual(res["photo_analysis"]["detected_format"], "png")
            self.assertEqual(res["runtime"]["avatar"]["hair_color"], "blonde")
            self.assertEqual(res["runtime"]["avatar"]["eye_color"], "emerald")
            self.assertIn(res["runtime"]["avatar"]["wardrobe"], avc.WORLD_ASSET_ALLOWLISTS["aethergate_frontier"]["wardrobes"])
            self.assertIn("photo_likeness_anchor", res["runtime"]["sensory_v6"]["identity_lock_anchor"])

            # 2. World Creator disables allow_photo_to_avatar -> strictly 403 Forbidden
            cp, _ = api.handle_avatar_world_policy(
                "POST", {}, {"world_id": "aethergate_frontier", "allow_photo_to_avatar": False}, db_path=db
            )
            self.assertEqual(cp, 200)
            code_denied, res_denied = api.handle_avatar_from_photo(
                {"world_id": "aethergate_frontier", "player_id": "selfie_1", "image_base64": png_b64},
                db_path=db,
            )
            self.assertEqual(code_denied, 403)
            self.assertFalse(res_denied["ok"])
            self.assertIn("disabled", res_denied["error"])

            # 3. Invalid non-image payload -> 400 Bad Request
            bad_b64 = base64.b64encode(b"not-a-real-image-file-bytes").decode("ascii")
            code_bad, _ = api.handle_avatar_from_photo(
                {"world_id": "neon_harbor", "image_base64": bad_b64}, db_path=db
            )
            self.assertEqual(code_bad, 400)

            # 4. Oversized payload (>4 MiB) -> 400 Bad Request
            huge = b"\x89PNG\r\n\x1a\n" + (b"\x00" * (avc.MAX_PHOTO_BYTES + 16))
            with self.assertRaises(ValueError):
                avc.generate_avatar_from_photo(huge, world_id="neon_harbor")


if __name__ == "__main__":
    unittest.main()
