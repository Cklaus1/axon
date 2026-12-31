import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools" / "omniworld"))

import cerebuild_mobile_2d_baker as baker
import cereworld_mobile_2d_engine as eng
import cereworld_mobile_bench as bench


class TestCereWorldMobile2D(unittest.TestCase):
    def test_baker_ktx2_and_normal_foil(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            res = baker.bake_mobile2d_atlas_pack("royal_tycoon", Path(td), size=256, use_flux2=False, compress_ktx2=True)
            self.assertTrue(res["ok"])
            self.assertEqual(res["wrong_acc"], 0)
            for pack in ("cartoon_board_sprites", "glossy_ui_chrome"):
                pdir = Path(td) / "royal_tycoon" / pack
                for m in ("albedo", "normal", "specular_foil"):
                    self.assertTrue((pdir / f"{m}.png").is_file())
                    ktx = pdir / f"{m}.ktx2"
                    self.assertTrue(ktx.is_file())
                    self.assertEqual(ktx.read_bytes()[:12], baker.KTX2_MAGIC)

    def test_engine_actions_anticheat_and_asset_safety(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            baker.bake_mobile2d_atlas_pack("royal_tycoon", Path(td) / "atlases", size=256, use_flux2=False, compress_ktx2=True)
            store = eng.Mobile2DStateStore(Path(td) / "state.json")
            c0, s0 = eng.handle_mobile2d_state("p1", store=store)
            self.assertEqual(c0, 200)
            self.assertEqual(s0["coins"], 50000)

            for payload in (
                {"player_id": "p1", "action": "set_multiplier", "multiplier": 5},
                {"player_id": "p1", "action": "roll"},
                {"player_id": "p1", "action": "spin"},
                {"player_id": "p1", "action": "match_clear", "cleared": 4, "cascade": 2},
                {"player_id": "p1", "action": "raid_dig", "spot_index": 2},
                {"player_id": "p1", "action": "upgrade_landmark", "landmark_index": 0},
                {"player_id": "p1", "action": "claim_daily"},
                {"player_id": "p1", "action": "open_sticker_pack"},
            ):
                code, resp = eng.handle_mobile2d_action(payload, store=store)
                self.assertEqual(code, 200, resp)
                self.assertTrue(resp["ok"])

            # Anti-cheat checks
            bad_grant, _ = eng.handle_mobile2d_action({"player_id": "p1", "action": "roll", "grant_coins": 100000}, store=store)
            bad_neg, _ = eng.handle_mobile2d_action({"player_id": "p1", "action": "match_clear", "cleared": -3}, store=store)
            bad_mult, _ = eng.handle_mobile2d_action({"player_id": "p1", "action": "set_multiplier", "multiplier": 99}, store=store)
            self.assertEqual((bad_grant, bad_neg, bad_mult), (400, 400, 400))

            # Asset serving + traversal guard
            sc, ct, blob = eng.handle_mobile2d_asset("royal_tycoon__cartoon_board_sprites__albedo.ktx2", atlas_root=Path(td) / "atlases")
            self.assertEqual(sc, 200)
            self.assertEqual(ct, "image/ktx2")
            self.assertEqual(blob[:12], baker.KTX2_MAGIC)
            sc_bad, _, _ = eng.handle_mobile2d_asset("..__etc__passwd.png", atlas_root=Path(td) / "atlases")
            self.assertEqual(sc_bad, 400)

    def test_mobile_bench_full_100(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            baker.bake_mobile2d_atlas_pack("royal_tycoon", Path(td), size=256, use_flux2=False, compress_ktx2=True)
            rep = bench.run_mobile_bench(theme="royal_tycoon", atlas_root=Path(td), out_json=Path(td) / "mb.json", log_lesson=False)
            self.assertTrue(rep["ok"], rep)
            self.assertEqual(rep["score_100"], 100.0)
            self.assertEqual(rep["gates_passed"], 12)
            self.assertEqual(rep["wrong_acc"], 0)


if __name__ == "__main__":
    unittest.main()
