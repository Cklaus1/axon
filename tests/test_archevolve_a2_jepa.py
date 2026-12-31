import math
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools" / "forge_inkling_eval"))
sys.path.insert(0, str(ROOT / "tools" / "omniworld"))

import torch
from archevolve_code import SEED_SOURCES, compile_candidate_source, eval_operator_llm, eval_operator_world
from archevolve_llm_topology_synth import verify_synthesized_candidate
from cereworld_archevolve_sensory_slots import HyperNetWorldLoRAGen, Layer1SensoryBundle, train_layer1_sensory_slots


class TestA2JepaIntegration(unittest.TestCase):
    def test_seed_compiles_clean_and_strictly_causal(self):
        name = "a2_jepa_excited_idm_world_block"
        self.assertIn(name, SEED_SOURCES)
        src = SEED_SOURCES[name]
        self.assertNotIn("import ", src)
        self.assertNotIn("@", src)
        cls, _ = compile_candidate_source(src)
        self.assertEqual(getattr(cls, "domain_mode", None), "world")
        self.assertTrue(getattr(cls, "is_causal", False))
        self.assertGreater(float(getattr(cls, "idm_weight", 0.0)), 0.0)
        self.assertGreater(float(getattr(cls, "action_excite_prob", 0.0)), 0.0)
        res = verify_synthesized_candidate(src, d_model=64, seq_len=32)
        self.assertTrue(res["ok"], res)
        self.assertLessEqual(res["max_causal_leak"], 1e-6)

    def test_eval_operator_world_a2_jepa_and_zero_deploy_bloat(self):
        cls, _ = compile_candidate_source(SEED_SOURCES["a2_jepa_excited_idm_world_block"])
        r = eval_operator_world(
            cls, torch.device("cpu"), d_model=64, n_layers=2, steps=10, lr=3e-3, seq_len=16, batch_size=8, seed=42
        )
        self.assertTrue(math.isfinite(r["iso_score"]))
        self.assertGreater(r["iso_score"], 0.0)
        self.assertGreater(r["fps"], 0.0)
        self.assertIn("shifted_goal_acc", r)
        self.assertTrue(0.0 <= r["shifted_goal_acc"] <= 1.0)
        # Verify deployment params exclude training-only IDM head (matches plain MiniWorldWithOperator)
        from archevolve_code import MiniWorldWithOperator
        deploy_params = sum(p.numel() for p in MiniWorldWithOperator(cls, state_dim=16, n_actions=8, d_model=64, n_layers=2, n_heads=4).parameters())
        self.assertEqual(r["params"], deploy_params)

    def test_eval_operator_llm_unaffected(self):
        cls, _ = compile_candidate_source(SEED_SOURCES["dosa_neighbor_pooled_topk_mixer"])
        r = eval_operator_llm(
            cls, torch.device("cpu"), d_model=64, n_layers=2, steps=2, lr=3e-3, seq_len=32, batch_size=4, seed=42
        )
        self.assertGreater(r["iso_score"], 0.0)
        self.assertNotIn("shifted_goal_acc", r)

    def test_layer1_sensory_slots_a2_jepa_training_and_abi(self):
        expected_keys = set(Layer1SensoryBundle().state_dict().keys())
        with tempfile.TemporaryDirectory() as td:
            ckpt = Path(td) / "layer1.pt"
            manifest = Path(td) / "layer1.json"
            out = train_layer1_sensory_slots(
                device="cpu", steps=100, batch_size=64, lr=3e-3, ckpt_out=ckpt, manifest_out=manifest
            )
            m = out["metrics"]
            self.assertIn("counterfactual_shifted_goal_acc", m)
            self.assertGreaterEqual(m["counterfactual_shifted_goal_acc"], 0.85)
            self.assertGreaterEqual(m["counterfactual_anomaly_auc"], 0.90)
            obj = torch.load(ckpt, map_location="cpu", weights_only=False)
            # Training-only IDM head must NOT be saved in checkpoint state_dict
            self.assertEqual(set(obj["state_dict"].keys()), expected_keys)

    def test_hypernet_d4429070_step0_residual_and_orthogonality(self):
        # d4429070: predictive-coding residual + persistent centroid memory + zero-init tanh hyper-gate
        torch.manual_seed(0)
        gen = HyperNetWorldLoRAGen(n_worlds=6, d_model=32, rank=4)
        for name in ("pred_proj", "err_proj", "mem_proj", "hyper_gate", "out_proj"):
            self.assertTrue(hasattr(gen, name), f"missing predictive-coding submodule {name}")
        self.assertTrue(bool((gen.out_proj.weight == 0).all()), "out_proj.weight must be zero-initialized")
        # Zero-init out_proj ⇒ step-0 forward is exactly the identity residual (ctx == raw)
        widx = torch.arange(6, dtype=torch.long)
        out = gen.forward(widx)
        self.assertEqual(out["lora_a"].shape, (6, 32, 4))
        self.assertEqual(out["lora_b"].shape, (6, 4, 32))
        self.assertEqual(out["delta_w"].shape, (6, 32, 32))
        self.assertEqual(out["cls_logits"].shape, (6, 6))
        for k, v in out.items():
            self.assertTrue(bool(torch.isfinite(v).all()), f"non-finite {k}")
        # Train to convergence: accuracy 1.0 and cross-world interference separation >= 0.94
        with tempfile.TemporaryDirectory() as td:
            ckpt = Path(td) / "layer1.pt"
            manifest = Path(td) / "layer1.json"
            torch.manual_seed(0)
            out_m = train_layer1_sensory_slots(
                device="cpu", steps=150, batch_size=64, lr=3e-3, ckpt_out=ckpt, manifest_out=manifest
            )
            m = out_m["metrics"]
            self.assertIn("hypernet_world_acc", m)
            self.assertEqual(m["hypernet_world_acc"], 1.0)
            self.assertGreaterEqual(m["hypernet_orthogonality_sep"], 0.94)


if __name__ == "__main__":
    unittest.main()
