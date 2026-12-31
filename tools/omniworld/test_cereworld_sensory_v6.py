import sys, tempfile, unittest
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent))
from cereworld_sensory_v6_suite import *

class TestSensoryV6(unittest.TestCase):
    def test_pillar1_identity_leak_zero(self):
        rng = np.random.default_rng(0); a = rng.random((6, 6, 3))
        out, ch, meta = IntrinsicLightTransportFactorizer(0.0).factorize(a)
        self.assertEqual(meta["albedo_leak_error"], 0.0); self.assertTrue(np.array_equal(out, a)); self.assertEqual(set(ch), set(CHANNELS))

    def test_pillar1_locked_pixels_preserved(self):
        a = np.full((4, 4, 3), 0.5)
        out, _, meta = IntrinsicLightTransportFactorizer(1.0).factorize(a, hero_mask=np.ones((4, 4), bool))
        self.assertTrue(np.array_equal(out, a)); self.assertEqual(meta["locked_pixels"], 16)

    def test_pillar2_ring_and_disocclusion(self):
        r = ZeroCopyInteropAndHistoryRing(); self.assertTrue(r.handoff_descriptor({"depth_motion": 1}, 4, 4)["zero_copy"])
        f = {"depth": np.ones((4, 4)), "normal": np.tile([0., 0., 1.], (4, 4, 1)), "material_id": np.zeros((4, 4), int)}
        r.push(f); self.assertTrue(r.disocclusion_mask(f).all())
        self.assertFalse(r.disocclusion_mask({**f, "depth": np.full((4, 4), 3.0)}).any())
        for _ in range(6): r.push(f)
        self.assertEqual(r.push(f)["ring_size"], 4)

    def test_pillar3_contact_rain_duallobe(self):
        h = ContactShadowMicroSurfaceHead(rain_intensity=0.8)
        self.assertLess(h.contact_shadow(np.ones((8, 8)), [{"x": 4, "y": 4, "radius": 2}], 8, 8).min(), 1.0)
        pert, rough = h.puddle_perturbation(np.tile([0., 0., 1.], (8, 8, 1)), 0.2)
        self.assertEqual(pert.shape, (8, 8, 3)); self.assertLess(rough.min(), 0.9)
        for m in ("hair", "eye", "clearcoat"):
            self.assertEqual(h.dual_lobe_specular(np.tile([0., 0., 1.], (4, 4, 1)), np.tile([0., 0., 1.], (4, 4, 1)), np.tile([0., 0., 1.], (4, 4, 1)), m).shape, (4, 4))

    def test_pillar4_sh_roundtrip(self):
        g = Bidirectional3DGSMeshLighting()
        c = g.project_lights_to_sh([{"position": [0, 2, 3], "intensity": 2.0, "csm_attenuation": 0.5}], np.array([[0., 0., 1.], [1., 0., 0.]]))
        self.assertEqual(c.shape, (2, 9, 3)); self.assertEqual(g.evaluate_sh(c, np.array([[0., 0., 1.]])).shape, (1, 3))
        self.assertEqual(g.extract_ibl_probe(c, np.array([[0., 0., 1.]])).shape, (1, 3))

    def test_pillar5_nvfp4_budget(self):
        p = BlackwellNVFP4WebRTCPipeline(); plan = p.build_plan([{"op": "linear"}], codec="h264")
        self.assertTrue(p.validate_plan(plan)["valid"]); self.assertLess(plan["estimated_glass_to_glass_ms"], 20.0)
        self.assertEqual(p.quantize_nvfp4(np.array([1.0, -2.0]))["format"], "NVFP4")
        with self.assertRaises(ValueError): p.build_plan([], codec="vp9")

    def test_pillar6_distiller(self):
        with tempfile.TemporaryDirectory() as td:
            tmp_path = Path(td)
            d = EightFrameTemporalDistiller(queue_path=tmp_path / "q.jsonl")
            frames = [np.random.default_rng(i).random((3, 3, 3)) for i in range(8)]
            self.assertEqual(d.build_batch(frames)["frames"], 8)
            self.assertTrue({"warping_error", "temporal_lpips", "contact_shadow_loss", "combined"} <= set(d.combined_loss(frames)))
            d.queue_job(d.build_batch(frames), d.combined_loss(frames))
            self.assertEqual(len((tmp_path / "q.jsonl").read_text().strip().splitlines()), 1)
            with self.assertRaises(ValueError): d.build_batch(frames[:7])

    def test_pillar1_full_transport_and_lock(self):
        rng = np.random.default_rng(7); a = rng.random((4, 4, 3))
        mask = np.zeros((4, 4), bool); mask[0, 0] = True
        out, ch, meta = IntrinsicLightTransportFactorizer(1.0).factorize(a, signage_mask=mask)
        self.assertGreater(float(ch["specular_env"].mean()), 0.0)
        self.assertEqual(meta["albedo_leak_error"], 0.0)
        self.assertTrue(np.array_equal(out[0, 0], a[0, 0]))

    def test_pillar2_blend_history_disocclusion(self):
        r = ZeroCopyInteropAndHistoryRing()
        a0 = np.zeros((4, 4, 3)); a1 = np.ones((4, 4, 3))
        f0 = {"depth": np.ones((4, 4)), "normal": np.tile([0., 0., 1.], (4, 4, 1)), "material_id": np.zeros((4, 4), int), "rgb": a0}
        r.push(f0)
        # Disoccluded depth -> must reject history and keep current RGB (1.0)
        f1 = {**f0, "depth": np.full((4, 4), 2.5)}
        blended, mask = r.blend_history(a1, weight=0.5, current_gbuffer=f1)
        self.assertFalse(mask.any())
        self.assertTrue(np.allclose(blended, a1))

    def test_live_api_and_archevolve_fitness(self):
        import cereworld_live_engine_api as api
        import cereworld_archevolve_sensory_slots as slots
        code, st = api.handle_sensory_v6_status()
        self.assertEqual(code, 200); self.assertTrue(st["ok"]); self.assertEqual(st["pillars"], 6)
        c2, comp = api.handle_sensory_v6_compose({"height": 9999, "width": 9999, "identity_gate": 0.0, "rain": 0.4})
        self.assertEqual(c2, 200); self.assertTrue(comp["ok"]); self.assertEqual(comp["albedo_leak_error"], 0.0)
        fit = slots.eight_frame_temporal_fitness(
            [np.full((4, 4, 3), 0.8) for _ in range(8)],
            identity_ssim=0.95, contact_shadow_lock=0.98, ms=6.0,
        )
        self.assertGreater(fit["fitness"], 0.12)

    def test_compose_and_self_test(self):
        self.assertEqual(compose_v6(np.random.default_rng(2).random((8, 8, 3)))["albedo_leak_error"], 0.0)
        with tempfile.TemporaryDirectory() as td:
            res = run_self_test(queue_path=Path(td) / "q.jsonl")
        self.assertTrue(res["self_test_pass"]); self.assertEqual(res["WrongAcc"], 0); self.assertEqual(res["pillars"], 6)

if __name__ == "__main__":
    unittest.main()
