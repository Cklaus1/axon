#!/usr/bin/env python3
"""Comprehensive pure-CPU unit & integration tests for Axon Looped-Qwen3.8-Coder-v4 (Pillars 1–5).

Zero CUDA / GPU operations: enforces `CUDA_VISIBLE_DEVICES=""` and runs strictly on CPU.
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any

# Guarantee CPU-only execution before importing torch
os.environ["CUDA_VISIBLE_DEVICES"] = ""

AXON_ROOT = Path(__file__).resolve().parents[2]
LOOPED_DIR = AXON_ROOT / "tools" / "looped_coder"
FORGE_DIR = AXON_ROOT / "tools" / "forge_inkling_eval"
for p in (str(LOOPED_DIR), str(FORGE_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import torch
from safetensors.torch import load_file, save_file

import train_looped_coder_v4 as v4_tr
import v4_repo_rlvr as v4_rlvr
import loopgate_rsi_runner as rsi_runner


def _sha256(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def _make_synthetic_v4_activations(
    head: v4_tr.FrozenFinalHead,
    *,
    n_pairs: int = 10,
    n_direct: int = 6,
    seq_len: int = 12,
    n_states: int = 7,
    seed: int = 17,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Generate synthetic 7-state hierarchical T=2/T=3 + T=1 activations on CPU."""
    gen = torch.Generator().manual_seed(seed)
    hc_dim = head.hc_dim
    vocab = head.lm_head.shape[0]
    t2_recs: list[dict[str, Any]] = []
    t1_recs: list[dict[str, Any]] = []

    for i in range(n_pairs):
        pid = f"v4_pair_{i}"
        base_h = torch.randn(seq_len, hc_dim, generator=gen) * 0.4
        # Create structured directional signal distinguishing chosen vs rejected across passes
        signal = torch.randn(seq_len, hc_dim, generator=gen) * 0.35

        chosen_states = torch.stack(
            [base_h + 0.12 * s * signal + torch.randn(seq_len, hc_dim, generator=gen) * 0.05 for s in range(n_states)],
            dim=1,
        )
        rejected_states = torch.stack(
            [base_h - 0.10 * s * signal + torch.randn(seq_len, hc_dim, generator=gen) * 0.05 for s in range(n_states)],
            dim=1,
        )
        with torch.no_grad():
            chosen_logits = head.logits_chunk(head.final_mix(chosen_states[:, 2, :]))
            chosen_targets = chosen_logits.argmax(dim=-1)
            rej_targets = torch.randint(0, vocab, (seq_len,), generator=gen)

        t2_recs.append(
            {
                "kind": "dapo_pair",
                "pair_id": pid,
                "reward_weight": 1.25 if i % 2 == 0 else 0.9,
                "chosen": {"resp_acts": chosen_states, "targets": chosen_targets},
                "rejected": {"resp_acts": rejected_states, "targets": rej_targets},
            }
        )
        # T=1 activations: weaker on last 3 tokens (hard tokens -> positive Δ_loop(t))
        t1_states = chosen_states[:, :4, :].clone()
        t1_states[-3:, -1, :] = torch.randn(3, hc_dim, generator=gen) * 0.5
        t1_recs.append(
            {
                "pair_id": pid,
                "chosen": {"resp_acts": t1_states, "targets": chosen_targets},
            }
        )

    for j in range(n_direct):
        pid = f"v4_direct_{j}"
        h = torch.randn(seq_len, hc_dim, generator=gen) * 0.35
        states = torch.stack(
            [h + torch.randn(seq_len, hc_dim, generator=gen) * 0.02 for _ in range(n_states)],
            dim=1,
        )
        with torch.no_grad():
            tgt = head.logits_chunk(head.final_mix(states[:, -1, :])).argmax(dim=-1)
        t2_recs.append(
            {
                "kind": "direct_sft",
                "pair_id": pid,
                "chosen": {"resp_acts": states, "targets": tgt},
            }
        )
        t1_recs.append(
            {
                "pair_id": pid,
                "chosen": {"resp_acts": states[:, :4, :].clone(), "targets": tgt},
            }
        )

    return t2_recs, t1_recs


# ===========================================================================
# Pillar 1 — Token-Level 4-Gear HaltingGate Calibration Tests
# ===========================================================================


class TestPillar1TokenHalting4Gear(unittest.TestCase):
    def test_token_level_4gear_halting_calibration_and_shapes(self) -> None:
        """Verify >=65% boilerplate exit at T=1 and hard branching/invariant tokens routed to T=3/4."""
        torch.manual_seed(7)
        hc, hidden = 4, 32
        hc_dim = hc * hidden
        n_tokens = 400

        # Construct realistic token distribution:
        # 72% boilerplate (low Δ_loop), 14% medium (T=2), 9% hard branching (T=3), 5% frontier invariant (T=4)
        n_t1 = 288
        n_t2 = 56
        n_t3 = 36
        n_t4 = 20
        assert n_t1 + n_t2 + n_t3 + n_t4 == n_tokens

        direction = torch.randn(1, hidden)
        direction = direction / direction.norm()

        def _make_cluster(count: int, shift: float, noise: float = 0.25) -> torch.Tensor:
            base = shift * direction + torch.randn(count, hidden) * noise
            # Broadcast across hc=4 lanes with slight lane jitter
            return (base.unsqueeze(1) + torch.randn(count, hc, hidden) * 0.05).reshape(count, hc_dim)

        X = torch.cat(
            [
                _make_cluster(n_t1, -1.5),
                _make_cluster(n_t2, 0.3),
                _make_cluster(n_t3, 1.6),
                _make_cluster(n_t4, 2.8),
            ],
            dim=0,
        )
        # Exact per-token oracle Δ_loop(t) = NLL_T1(t) - NLL_T2(t)
        deltas = torch.cat(
            [
                torch.randn(n_t1) * 0.01 - 0.005,
                torch.randn(n_t2) * 0.01 + 0.06,
                torch.randn(n_t3) * 0.015 + 0.18,
                torch.randn(n_t4) * 0.02 + 0.38,
            ],
            dim=0,
        )
        true_tiers = torch.cat(
            [
                torch.full((n_t1,), 1, dtype=torch.long),
                torch.full((n_t2,), 2, dtype=torch.long),
                torch.full((n_t3,), 3, dtype=torch.long),
                torch.full((n_t4,), 4, dtype=torch.long),
            ]
        )

        hgate = v4_tr.HaltingGate4Gear(hc=hc, hidden=hidden, mlp_hidden=128)
        metrics = v4_tr.train_token_halting_gate_4gear(
            hgate=hgate,
            token_acts=X,
            token_deltas=deltas,
            device=torch.device("cpu"),
            epochs=50,
            lr=3e-3,
            target_t1_rate=0.72,
            seed=7,
        )

        # Verify exact CERE tensor shapes
        exported = hgate.export_flat_dict()
        self.assertEqual(tuple(exported["halting_gate.w1"].shape), (128, hidden))
        self.assertEqual(tuple(exported["halting_gate.b1"].shape), (128,))
        self.assertEqual(tuple(exported["halting_gate.w2"].shape), (128,))
        self.assertEqual(tuple(exported["halting_gate.b2"].shape), (1,))

        # Monotonic 4-gear cutpoints
        t12, t23, t34 = hgate.thresholds()
        self.assertLess(float(t12.item()), float(t23.item()))
        self.assertLess(float(t23.item()), float(t34.item()))

        # Evaluate across full set: >=65% boilerplate at T=1 AND hard tokens routed to T=3/4
        preds = hgate.predict_passes(X)
        boilerplate_t1_rate = float((preds[true_tiers == 1] == 1).float().mean().item())
        overall_t1_rate = float((preds == 1).float().mean().item())
        hard_t34_recall = float((preds[true_tiers >= 3] >= 3).float().mean().item())

        self.assertGreaterEqual(boilerplate_t1_rate, 0.85)
        self.assertGreaterEqual(overall_t1_rate, 0.65)
        self.assertLessEqual(overall_t1_rate, 0.82)
        self.assertGreaterEqual(hard_t34_recall, 0.85)
        self.assertGreater(metrics["val_acc_4gear"], 0.70)


# ===========================================================================
# Pillar 2 — Cross-Pass Diverse MoE Router Tests
# ===========================================================================


class TestPillar2DiverseMoERouter(unittest.TestCase):
    def test_cross_pass_moe_router_reduces_top6_overlap_with_bounded_kl(self) -> None:
        """Verify router_bias.pass_{1,2,3} reduces top-6 overlap, expands unique experts, and bounds KL."""
        torch.manual_seed(11)
        core_len = 4
        num_experts = 64
        hidden = 32
        n_tokens = 24

        # Concentrated pass-0 router logits so top-6 experts initially dominate all passes
        logits_p0 = torch.randn(n_tokens, core_len, num_experts) * 0.35
        logits_p0[:, :, :6] += 1.6  # strong baseline routing preference

        router = v4_tr.DiverseMoERouter(
            core_len=core_len,
            num_experts=num_experts,
            hidden=hidden,
            enable_gate_lora=True,
            lora_rank=4,
        )
        # Zero-init identity check
        self.assertTrue(torch.allclose(router.route_logits(logits_p0, 1), logits_p0))

        h_states = torch.randn(n_tokens, core_len, hidden) * 0.2
        kl_budget = 1.5
        res = v4_tr.train_diverse_moe_router(
            router=router,
            logits_p0=logits_p0,
            hidden_states=h_states,
            device=torch.device("cpu"),
            top_k=6,
            epochs=60,
            lr=0.12,
            lambda_div=1.2,
            lambda_jaccard=2.5,
            lambda_kl=0.6,
            kl_budget=kl_budget,
            max_bias=2.5,
            seed=11,
        )

        before = res["before"]
        after = res["after"]

        # Measurable top-6 Jaccard overlap reduction (before == 1.0 since p1_base == p0)
        self.assertAlmostEqual(before["top6_overlap_p0_p1"], 1.0, places=4)
        self.assertLess(after["top6_overlap_p0_p1"], before["top6_overlap_p0_p1"] - 0.35)
        self.assertLess(after["top6_overlap_p0_p2"], before["top6_overlap_p0_p2"] - 0.35)
        self.assertLess(after["cos_sim_p0_p1"], before["cos_sim_p0_p1"] - 0.20)

        # Unique experts expand cleanly from 6 -> 12+ across passes!
        self.assertAlmostEqual(before["eff_unique_experts_p0_p1_p2"], 6.0, places=3)
        self.assertGreaterEqual(after["eff_unique_experts_p0_p1_p2"], 12.0)

        # Bounded KL anchor respected
        self.assertLess(after["kl_p0_p1"], kl_budget + 0.6)
        self.assertLess(after["kl_p0_p2"], kl_budget + 0.6)

        # Exact exported tensor names & shapes
        exported = router.export_flat_dict()
        for k in ("router_bias.pass_1", "router_bias.pass_2", "router_bias.pass_3"):
            self.assertIn(k, exported)
            self.assertEqual(tuple(exported[k].shape), (core_len, num_experts))
            self.assertEqual(exported[k].dtype, torch.float32)
        self.assertIn("core_steps.0.layer.mlp.gate.lora_a", exported)
        self.assertIn("core_steps.0.layer.mlp.gate.lora_b", exported)

    def test_roi5_top2_locked_residual_moe_diversity(self) -> None:
        """ROI #5: verify top-2-locked MoE router preserves Pass-0 top-2 experts and keeps overlap >= 0.33."""
        torch.manual_seed(17)
        core_len = 4
        num_experts = 64
        hidden = 32
        n_tokens = 24

        # Strong top-2 core coding experts + closer residual experts 2..15 (realistic Qwen3.8 router logit spectrum)
        logits_p0 = torch.randn(n_tokens, core_len, num_experts) * 0.25
        logits_p0[:, :, :2] += 1.2
        logits_p0[:, :, 2:6] += 0.35

        router = v4_tr.DiverseMoERouter(core_len=core_len, num_experts=num_experts, hidden=hidden)
        res = v4_tr.train_diverse_moe_router(
            router=router,
            logits_p0=logits_p0,
            device=torch.device("cpu"),
            top_k=6,
            lock_top_k=2,
            epochs=40,
            lr=0.05,
            lambda_div=0.30,
            lambda_jaccard=0.30,
            lambda_kl=3.0,
            kl_budget=0.04,
            max_bias=0.06,
            seed=17,
        )
        self.assertEqual(res["lock_top_k"], 2)
        after = res["after"]
        self.assertAlmostEqual(after["locked_topk_preserved_p0_p1"], 1.0, places=4)
        self.assertGreaterEqual(after["top6_overlap_p0_p1"], 0.33)
        self.assertLess(after["top6_overlap_p0_p1"], 1.0)
        self.assertLess(after["kl_p0_p1"], 0.08)


# ===========================================================================
# Pillar 3 — Dual-Scale Hierarchical AttnRes & Safetensors Schema Tests
# ===========================================================================


class TestPillar3HierarchicalAttnRes(unittest.TestCase):
    def test_hierarchical_attnres_identity_autograd_warmstart_and_export(self) -> None:
        """Verify lossless zero-gate identity, autograd across all 5 stages, warm-start, and export."""
        torch.manual_seed(19)
        hc, hidden = 4, 32
        hc_dim = hc * hidden

        # Lossless identity at init across 4-, 5-, 6-, and 7-state inputs
        adapter = v4_tr.HierarchicalLoopAdapter(hc=hc, hidden=hidden, topology="hierarchical")
        for n_hist in (4, 5, 6, 7):
            states = torch.randn(5, n_hist, hc_dim)
            out = adapter(states)
            self.assertTrue(torch.allclose(out, states[:, -1, :], atol=1e-6))

        # Verify autograd flows to every hierarchical stage (inner_1..3, outer_1, final)
        with torch.no_grad():
            for _, st in adapter._named_stages():
                st.gate.fill_(0.05)
        states7 = torch.randn(6, 7, hc_dim, requires_grad=True)
        out7 = adapter(states7)
        loss = out7.pow(2).mean()
        loss.backward()
        self.assertIsNotNone(states7.grad)
        for name, st in adapter._named_stages():
            self.assertIsNotNone(st.gate.grad, f"missing gate grad for {name}")
            self.assertGreater(float(st.gate.grad.abs().sum().item()), 0.0, f"zero grad for {name}")

        # Warm-start from v3 checkpoint keys (`pass_1`, `pass_2`, `final`) into hierarchical v4
        v3_dict = {
            "attnres_depth.pass_1.norm.weight": torch.full((hc_dim,), 1.25),
            "attnres_depth.pass_1.query": torch.full((hc_dim,), 0.11),
            "attnres_depth.pass_1.gate": torch.full((hc_dim,), 0.07),
            "attnres_depth.pass_2.norm.weight": torch.full((hc_dim,), 1.50),
            "attnres_depth.pass_2.query": torch.full((hc_dim,), -0.09),
            "attnres_depth.pass_2.gate": torch.full((hc_dim,), 0.08),
            "attnres_depth.final.norm.weight": torch.full((hc_dim,), 1.75),
            "attnres_depth.final.query": torch.full((hc_dim,), 0.05),
            "attnres_depth.final.gate": torch.full((hc_dim,), 0.12),
        }
        fresh = v4_tr.HierarchicalLoopAdapter(hc=hc, hidden=hidden, topology="hierarchical")
        flags = fresh.warm_start_from_dict(v3_dict)
        self.assertTrue(flags["inner_1"])
        self.assertTrue(flags["inner_2"])
        self.assertFalse(flags["inner_3"])
        self.assertFalse(flags["outer_1"])
        self.assertTrue(flags["final"])
        self.assertTrue(torch.allclose(fresh.inner_1.gate, v3_dict["attnres_depth.pass_1.gate"]))
        self.assertTrue(torch.allclose(fresh.inner_3.gate, torch.zeros(hc_dim)))

    def test_end_to_end_v4_trainer_export_hierarchical_and_single(self) -> None:
        """Run full 4-pillar CPU training and verify safetensors & ckpt_coder_v4.json schema."""
        head = v4_tr.FrozenFinalHead.from_synthetic(vocab_size=64, hc=4, hidden=32, bottleneck=8, seed=23)
        t2_recs, t1_recs = _make_synthetic_v4_activations(head, n_pairs=8, n_direct=4, seq_len=10, n_states=7)
        router_p0 = torch.randn(16, 4, 32) * 0.4
        router_p0[:, :, :6] += 1.4

        with tempfile.TemporaryDirectory() as td:
            for topo in ("hierarchical", "single"):
                out_dir = Path(td) / topo
                res = v4_tr.train_v4_from_activations(
                    head=head,
                    t2_recs=t2_recs,
                    t1_recs=t1_recs,
                    base_tensors={},
                    base_meta={"arch": "qwen4_exp"},
                    out_dir=out_dir,
                    device=torch.device("cpu"),
                    topology=topo,
                    router_logits_p0=router_p0,
                    core_len=4,
                    num_experts=32,
                    top_k=6,
                    critic_hidden=64,
                    epochs=3,
                    halt_epochs=15,
                    router_epochs=20,
                    critic_epochs=15,
                    seed=23,
                )
                st_path = Path(res["out_safetensors"])
                js_path = Path(res["out_json"])
                self.assertTrue(st_path.is_file())
                self.assertTrue(js_path.is_file())

                tensors = load_file(str(st_path))
                meta = json.loads(js_path.read_text(encoding="utf-8"))

                self.assertEqual(meta["version"], 4)
                self.assertEqual(meta["loop_config"]["loop_topology"], topo)
                self.assertTrue(meta["loop_config"]["loop_cd_critic_search"])
                self.assertTrue(meta["loop_config"]["diverse_moe_router"])
                self.assertTrue(meta["loop_config"]["token_halting_4gear"])

                if topo == "hierarchical":
                    self.assertEqual(meta["loop_config"]["hierarchical"]["inner"], [20, 28])
                    self.assertEqual(meta["loop_config"]["hierarchical"]["outer"], [12, 36])
                    for stg in ("inner_1", "inner_2", "inner_3", "outer_1", "final"):
                        self.assertIn(f"attnres_depth.{stg}.gate", tensors)
                        self.assertIn(f"attnres_depth.{stg}.query", tensors)
                        self.assertIn(f"attnres_depth.{stg}.norm.weight", tensors)
                else:
                    self.assertEqual(meta["loop_config"]["core_start"], 16)
                    self.assertEqual(meta["loop_config"]["core_end"], 32)
                    for stg in ("pass_1", "pass_2", "final"):
                        self.assertIn(f"attnres_depth.{stg}.gate", tensors)

                for k in (
                    "halting_gate.w1",
                    "halting_gate.b1",
                    "halting_gate.w2",
                    "halting_gate.b2",
                    "router_bias.pass_1",
                    "router_bias.pass_2",
                    "router_bias.pass_3",
                    "value_head.w1",
                    "value_head.b1",
                    "value_head.w2",
                    "value_head.b2",
                ):
                    self.assertIn(k, tensors)


# ===========================================================================
# Pillar 4 — Latent Value/Critic Head, RLCD Calibration & LoopCD Search Tests
# ===========================================================================


class TestPillar4CriticRLCDAndLoopCD(unittest.TestCase):
    def test_value_head_rlcd_calibration_folds_cleanly_and_reduces_ece(self) -> None:
        """Verify RLCD calibration folds into (w2, b2) bit-faithfully and cuts ECE below 0.05."""
        torch.manual_seed(31)
        hc, hidden = 4, 32
        vh = v4_tr.LatentValueCriticHead(hc=hc, hidden=hidden, critic_hidden=256)

        # Build synthetic trajectories (pass/fail + CompileBench + superopt counterexamples)
        n = 400
        signal_dir = torch.randn(1, hidden)
        signal_dir = signal_dir / signal_dir.norm()
        raw_z = torch.randn(n) * 1.3
        true_p = torch.sigmoid(raw_z)
        labels = torch.bernoulli(true_p)
        states = raw_z.unsqueeze(1) * signal_dir + torch.randn(n, hidden) * 0.4

        # Train value head, then deliberately miscalibrate (simulate overconfident pre-RLCD critic!)
        v4_tr.train_latent_value_critic(
            value_head=vh,
            h_states=states,
            labels=labels,
            device=torch.device("cpu"),
            epochs=25,
            seed=31,
        )
        with torch.no_grad():
            vh.w2.mul_(6.0)
            vh.b2.add_(1.4)
            raw_logits_before = vh.logits(states).clone()

        cal = v4_tr.calibrate_value_head_rlcd(
            vh,
            states,
            labels,
            n_bins=10,
            steps=300,
            lr=0.06,
            fold_into_weights=True,
        )

        self.assertTrue(cal["folded"])
        self.assertGreater(cal["ece_before"], 0.12)
        self.assertLess(cal["ece_after"], cal["ece_before"])
        self.assertLess(cal["ece_after"], 0.05)
        self.assertLess(cal["brier_after"], cal["brier_before"])

        # Verify folded weights produce exact calibrated logits `(raw_logits_before / T + bias)`
        with torch.no_grad():
            expected_cal_logits = raw_logits_before / cal["temperature"] + cal["bias"]
            actual_folded_logits = vh.logits(states)
            max_diff = float((expected_cal_logits - actual_folded_logits).abs().max().item())
            self.assertLess(max_diff, 1e-3)

        # Exact CERE tensor shapes
        exp = vh.export_flat_dict()
        self.assertEqual(tuple(exp["value_head.w1"].shape), (256, hidden))
        self.assertEqual(tuple(exp["value_head.b1"].shape), (256,))
        self.assertEqual(tuple(exp["value_head.w2"].shape), (256,))
        self.assertEqual(tuple(exp["value_head.b2"].shape), (1,))

    def test_select_best_loopcd_candidate_matches_critic_search_select(self) -> None:
        """Verify hidden-space LoopCD candidate search over ω ∈ {0.0, 0.10, 0.20} with RMS match."""
        torch.manual_seed(41)
        hc, hidden = 4, 32
        vh = v4_tr.LatentValueCriticHead(hc=hc, hidden=hidden, critic_hidden=64)

        # Construct a clean monotonic linear direction in the critic so moving along +e0 raises V(h)
        with torch.no_grad():
            vh.w1.zero_()
            vh.b1.zero_()
            vh.w2.zero_()
            vh.b2.zero_()
            vh.w1[0, 0] = 2.0
            vh.w2[0] = 3.0

        # Sample 1: (h_final - h_prev) points toward +e0 -> ω=0.20 should win!
        h_prev_pos = torch.zeros(hidden)
        h_prev_pos[1] = 1.0
        h_final_pos = torch.zeros(hidden)
        h_final_pos[0] = 0.6
        h_final_pos[1] = 0.8

        res_pos = v4_tr.select_best_loopcd_candidate(
            h_final_pos, h_prev_pos, vh, omegas=(0.0, 0.10, 0.20), rms_match=True
        )
        self.assertAlmostEqual(res_pos["best_omega"], 0.20, places=5)
        self.assertGreater(res_pos["candidate_scores"][0.20], res_pos["candidate_scores"][0.10])
        self.assertGreater(res_pos["candidate_scores"][0.10], res_pos["candidate_scores"][0.0])

        # Verify RMS match preserves norm of h_final!
        ref_rms = float(h_final_pos.pow(2).mean().sqrt().item())
        best_rms = float(res_pos["best_h"].pow(2).mean().sqrt().item())
        self.assertAlmostEqual(ref_rms, best_rms, places=4)

        # Sample 2: (h_final - h_prev) points toward -e0 -> ω=0.0 should win (avoid regression)!
        h_prev_neg = torch.zeros(hidden)
        h_prev_neg[0] = 1.5
        h_prev_neg[1] = 0.5
        h_final_neg = torch.zeros(hidden)
        h_final_neg[0] = 0.5
        h_final_neg[1] = 0.9

        res_batch = v4_tr.select_best_loopcd_candidate(
            torch.stack([h_final_pos, h_final_neg], dim=0),
            torch.stack([h_prev_pos, h_prev_neg], dim=0),
            vh,
            omegas=(0.0, 0.10, 0.20),
            rms_match=True,
        )
        self.assertEqual(res_batch["best_omegas"], [0.20, 0.0])
        self.assertEqual(tuple(res_batch["best_h"].shape), (2, hidden))


# ===========================================================================
# Pillar 5 — Repo-Level RLVR, Promotion Gate, Rollback & Runner Wiring Tests
# ===========================================================================


class TestPillar5RepoRLVRAndRunner(unittest.TestCase):
    def test_v4_multi_signal_rlvr_reward_exact(self) -> None:
        """Verify +1.0 pass, +0.2 concise-think, +0.2 superopt speedup win, -0.5 WrongAcc/trunc."""
        r_super = v4_rlvr.compute_v4_repo_rlvr_reward(
            all_ok=True, wrong_acc=0, truncated=False, think_chars=1800, superopt_win=True, speedup_ratio=1.85
        )
        self.assertAlmostEqual(r_super["reward"], 1.4, places=4)

        r_pass_concise = v4_rlvr.compute_v4_repo_rlvr_reward(
            all_ok=True, wrong_acc=0, truncated=False, think_chars=1800, superopt_win=False
        )
        self.assertAlmostEqual(r_pass_concise["reward"], 1.2, places=4)

        r_wrong_acc = v4_rlvr.compute_v4_repo_rlvr_reward(
            all_ok=True, wrong_acc=1, truncated=False, think_chars=1800, superopt_win=True, speedup_ratio=2.5
        )
        # WrongAcc > 0 overrides pass/concise/superopt and applies -0.5 hard penalty!
        self.assertAlmostEqual(r_wrong_acc["reward"], -0.5, places=4)

        r_trunc = v4_rlvr.compute_v4_repo_rlvr_reward(
            all_ok=False, wrong_acc=0, truncated=True, think_chars=12000
        )
        self.assertAlmostEqual(r_trunc["reward"], -0.5, places=4)

    def test_ingest_meta_exec_superopt_polyglot_and_micode(self) -> None:
        """Ingest real axon-meta-exec tickets/receipts + axon-superopt lockfile & counterexamples."""
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            meta_dir = root / ".axon" / "meta"
            rec_dir = meta_dir / "receipts"
            poly_dir = root / ".axon" / "polyglot"
            intake_dir = root / "intake"
            cb_dir = root / "compilebench"
            hb_dir = root / "harnessbench"
            for d in (meta_dir, rec_dir, poly_dir, intake_dir, cb_dir, hb_dir):
                d.mkdir(parents=True, exist_ok=True)

            baseline_c = "int64_t sum_pos(const int64_t *a, int64_t n) { int64_t s=0; for(int64_t i=0;i<n;i++) if(a[i]>0) s+=a[i]; return s; }"
            fast_c = "int64_t sum_pos(const int64_t *a, int64_t n) { int64_t s=0; for(int64_t i=0;i<n;i++) { int64_t v=a[i]; s += v & ~(v >> 63); } return s; }"
            buggy_c = "int64_t sum_pos(const int64_t *a, int64_t n) { int64_t s=0; for(int64_t i=0;i<n;i++) s += a[i]; return s; }"
            in_sha = _sha256(baseline_c)
            fast_sha = _sha256(fast_c)

            # 1. axon-meta-exec experiments.jsonl (real OptimizationTicket + compile-time fix)
            exp_rows = [
                {
                    "kind": "request_optimization_experiment",
                    "ticket_id": "tkt_001",
                    "fn_name": "sum_pos",
                    "source_lang": "c",
                    "ir_sha256": in_sha,
                    "source_code": baseline_c,
                    "c_signature": "int64_t sum_pos(const int64_t *a, int64_t n)",
                    "goal": "branchless",
                },
                {
                    "ticket_id": "tkt_002",
                    "fn_name": "parse_hdr",
                    "goal": "compile_fix",
                    "compile_error": "error[E0308]: mismatched types expected u64 found i64",
                    "failed_code": "fn parse_hdr(x: i64) -> u64 { x }",
                    "verified_fix": "fn parse_hdr(x: i64) -> u64 { x.max(0) as u64 }",
                    "wrong_acc": 0,
                },
            ]
            (meta_dir / "experiments.jsonl").write_text(
                "\n".join(json.dumps(r) for r in exp_rows) + "\n", encoding="utf-8"
            )

            # axon-meta-exec deterministic ExecutionReceipt with compile-time fix
            (rec_dir / "rcpt_1.json").write_text(
                json.dumps(
                    {
                        "receipt_version": 1,
                        "phase": "MacroExpand",
                        "deterministic": True,
                        "fuel_used": 4200,
                        "ir_delta_hash": "abc123def456",
                        "receipt_sha256": "deadbeef",
                        "failed_code": "macro_rules! m { () => { bad() }; }",
                        "verified_fix": "macro_rules! m { () => { good() }; }",
                        "wrong_acc": 0,
                    }
                ),
                encoding="utf-8",
            )

            # 2. axon-superopt superopt.lock.json (1 verified win + 1 poisoned WrongAcc>0 entry!)
            lockfile = {
                "schema_version": 1,
                "entries": {
                    in_sha: {
                        "input_sha256": in_sha,
                        "fn_name": "sum_pos",
                        "c_signature": "int64_t sum_pos(const int64_t *a, int64_t n)",
                        "source_lang": "c",
                        "candidate_sha256": fast_sha,
                        "candidate_source": fast_c,
                        "speedup_ratio": 1.92,
                        "baseline_median_ns": 820.0,
                        "candidate_median_ns": 427.0,
                        "fuzz_cases_passed": 1024,
                        "wrong_acc": 0,
                        "timestamp": "2026-12-04T00:00:00Z",
                        "strategy": "branchless_cmov",
                    },
                    "poisoned_key": {
                        "input_sha256": "poisoned_key",
                        "fn_name": "sum_pos_bad",
                        "c_signature": "int64_t sum_pos_bad(const int64_t *a, int64_t n)",
                        "source_lang": "c",
                        "candidate_sha256": _sha256(buggy_c),
                        "candidate_source": buggy_c,
                        "speedup_ratio": 3.0,
                        "wrong_acc": 2,  # MUST BE QUARANTINED!
                    },
                },
            }
            (root / "superopt.lock.json").write_text(json.dumps(lockfile), encoding="utf-8")

            # axon-superopt rejected differential-fuzz counterexample (WrongAcc > 0 -> hard negative pair!)
            outcome_row = {
                "fn_name": "sum_pos",
                "input_sha256": in_sha,
                "promoted": True,
                "wrong_acc": 0,
                "winner": lockfile["entries"][in_sha],
                "candidates_evaluated": [
                    {
                        "strategy": "unchecked_simd",
                        "candidate_source": buggy_c,
                        "compiled": True,
                        "promoted": False,
                        "rejection_reason": "equivalence failed on negative element",
                        "verification": {
                            "passed": False,
                            "wrong_acc": 1,
                            "counterexample": {
                                "case_name": "boundary_negatives",
                                "case_index": 3,
                                "input_summary": "[-5, 2, -1]",
                                "expected_output": "2",
                                "actual_output": "-4",
                            },
                        },
                    }
                ],
            }
            (meta_dir / "superopt_outcomes.jsonl").write_text(json.dumps(outcome_row) + "\n", encoding="utf-8")

            # 3. axon-polyglot LTO fix
            (poly_dir / "lto.jsonl").write_text(
                json.dumps(
                    {
                        "symbol": "dot_f64",
                        "languages": ["python", "c"],
                        "failing_attempt": "def dot_f64(a, b): return a + b",
                        "verified_fix": "def dot_f64(a, b): return sum(x * y for x, y in zip(a, b))",
                        "wrong_acc": 0,
                    }
                )
                + "\n",
                encoding="utf-8",
            )

            # 4. CompileBench attempt-1-fail -> retry-pass
            (cb_dir / "cb.jsonl").write_text(
                json.dumps(
                    {
                        "prompt": "Implement safe saturating add in Rust without overflow panic.",
                        "attempts": [
                            {"passed": False, "code": "pub fn sadd(a: u64, b: u64) -> u64 { a + b }", "truncated": False},
                            {"passed": True, "code": "pub fn sadd(a: u64, b: u64) -> u64 { a.saturating_add(b) }", "truncated": False},
                        ],
                    }
                )
                + "\n",
                encoding="utf-8",
            )

            pairs, critic_recs, summary = v4_rlvr.mine_v4_repo_rlvr_dataset(
                repo_root=root,
                intake_dir=intake_dir,
                tee_traj_path=root / "missing_tee.jsonl",
                compilebench_dir=cb_dir,
                harnessbench_dir=hb_dir,
                benchmarks_dir=root / "missing_bm",
            )

            self.assertEqual(summary["sources"]["axon_meta_exec"]["meta_exec_pairs"], 2)
            self.assertEqual(summary["sources"]["axon_superopt"]["lock_verified_wins"], 1)
            self.assertEqual(summary["sources"]["axon_superopt"]["lock_rejected_nonzero_wa"], 1)
            self.assertEqual(summary["sources"]["axon_superopt"]["counterexample_hard_negatives"], 1)
            self.assertEqual(summary["sources"]["axon_polyglot"]["polyglot_pairs"], 1)
            self.assertEqual(summary["sources"]["compilebench"], 1)
            self.assertGreaterEqual(summary["superopt_win_pairs"], 1)
            self.assertEqual(summary["hard_negative_wrong_acc_pairs"], 1)

            # Confirm the WrongAcc > 0 hard-negative pair gets high reward margin (1.4 - (-0.5) = 1.9!)
            hn = next(p for p in pairs if p["bucket"] == "superopt_wrong_acc_hard_negative")
            self.assertEqual(hn["rejected_wrong_acc"], 1)
            self.assertAlmostEqual(hn["rejected_reward"], -0.5, places=4)
            self.assertGreaterEqual(hn["reward_margin"], 1.5)
            # Confirm poisoned WrongAcc > 0 lock entry was recorded as critic negative (label=0.0), never positive
            self.assertTrue(any(c.get("wrong_acc", 0) == 2 and c.get("label") == 0.0 for c in critic_recs))

    def test_v4_strict_promotion_gate_atomic_swap_and_rollback(self) -> None:
        """Verify WrongAcc==0 + 100% Direct parity + ECE/Brier guard + atomic promote + rollback."""
        # Clean win passes
        ok, reasons = v4_rlvr.evaluate_v4_promotion_gate(
            wrong_acc=0,
            direct_parity=1.0,
            incumbent_coding_nll=1.50,
            candidate_coding_nll=1.44,
            incumbent_ece=0.045,
            candidate_ece=0.032,
            incumbent_brier=0.17,
            candidate_brier=0.14,
            candidate_adapter_bytes=320 * 1024 * 1024,
        )
        self.assertTrue(ok, f"Unexpected gate failure: {reasons}")

        # WrongAcc > 0 -> HARD REJECT
        ok_wa, r_wa = v4_rlvr.evaluate_v4_promotion_gate(
            wrong_acc=1,
            direct_parity=1.0,
            incumbent_coding_nll=1.50,
            candidate_coding_nll=1.20,
            candidate_ece=0.02,
            candidate_brier=0.10,
        )
        self.assertFalse(ok_wa)
        self.assertTrue(any("wrong_acc_nonzero" in r for r in r_wa))

        # Direct parity < 100% -> REJECT
        ok_dp, r_dp = v4_rlvr.evaluate_v4_promotion_gate(
            wrong_acc=0,
            direct_parity=0.98,
            incumbent_coding_nll=1.50,
            candidate_coding_nll=1.40,
            candidate_ece=0.02,
            candidate_brier=0.12,
        )
        self.assertFalse(ok_dp)
        self.assertTrue(any("direct_parity_below_100pct" in r for r in r_dp))

        # ECE > 0.05 -> REJECT
        ok_ece, r_ece = v4_rlvr.evaluate_v4_promotion_gate(
            wrong_acc=0,
            direct_parity=1.0,
            incumbent_coding_nll=1.50,
            candidate_coding_nll=1.40,
            candidate_ece=0.075,
            candidate_brier=0.15,
        )
        self.assertFalse(ok_ece)
        self.assertTrue(any("ece_above_guard" in r for r in r_ece))

        # Oversized adapter (> 500 MB) -> REJECT
        ok_sz, r_sz = v4_rlvr.evaluate_v4_promotion_gate(
            wrong_acc=0,
            direct_parity=1.0,
            incumbent_coding_nll=1.50,
            candidate_coding_nll=1.40,
            candidate_ece=0.02,
            candidate_brier=0.12,
            candidate_adapter_bytes=550 * 1024 * 1024,
        )
        self.assertFalse(ok_sz)
        self.assertTrue(any("adapter_exceeds_500mb" in r for r in r_sz))

        # Atomic promote twice + atomic rollback restores v1 target!
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            active_dir = tdp / "active"
            rel_dir = tdp / "releases"
            ledger = tdp / "looped_v4_rlvr_ledger.jsonl"

            c1 = tdp / "cand1.safetensors"
            c2 = tdp / "cand2.safetensors"
            save_file({"value_head.b2": torch.tensor([0.1])}, str(c1))
            save_file({"value_head.b2": torch.tensor([0.2])}, str(c2))
            c1.with_suffix(".json").write_text(json.dumps({"version": 4, "tag": "c1"}), encoding="utf-8")
            c2.with_suffix(".json").write_text(json.dumps({"version": 4, "tag": "c2"}), encoding="utf-8")

            m1 = v4_rlvr.promote_v4_adapter_atomically(
                candidate_ckpt=c1, active_dir=active_dir, releases_dir=rel_dir,
                cycle_id="cyc1", metrics={"ece": 0.03}, ledger_path=ledger,
            )
            m2 = v4_rlvr.promote_v4_adapter_atomically(
                candidate_ckpt=c2, active_dir=active_dir, releases_dir=rel_dir,
                cycle_id="cyc2", metrics={"ece": 0.02}, ledger_path=ledger,
            )
            self.assertEqual(os.readlink(active_dir / "ckpt.safetensors"), m2["active_target"])
            self.assertEqual(os.readlink(active_dir / "prev_ckpt.safetensors"), m1["active_target"])

            rb = v4_rlvr.rollback_v4_adapter(active_dir=active_dir, ledger_path=ledger, reason="unit_test_rollback")
            self.assertEqual(os.readlink(active_dir / "ckpt.safetensors"), m1["active_target"])
            self.assertEqual(rb["restored_target"], m1["active_target"])

            rows = [json.loads(line) for line in ledger.read_text(encoding="utf-8").splitlines() if line.strip()]
            self.assertEqual([r["event"] for r in rows], ["promote", "promote", "rollback"])

    def test_loopgate_rsi_runner_enable_looped_v4_rsi_flag(self) -> None:
        """Verify `--enable-looped-v4-rsi` is default OFF, opt-in ON in nightly mode, and fail-soft."""
        self.assertFalse(rsi_runner.RunnerConfig().enable_looped_v4_rsi)
        parser = rsi_runner.build_arg_parser()
        args_default = parser.parse_args(["--mode", "nightly"])
        self.assertFalse(args_default.enable_looped_v4_rsi)

        args_on = parser.parse_args(["--mode", "nightly", "--enable-looped-v4-rsi", "--dry-run"])
        self.assertTrue(args_on.enable_looped_v4_rsi)

        # Verify CLI subprocess of v4_repo_rlvr.py --dry-run runs cleanly on CPU without touching prod paths
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            proc = subprocess.run(
                [
                    sys.executable,
                    str(LOOPED_DIR / "v4_repo_rlvr.py"),
                    "--dry-run",
                    "--repo-root",
                    str(tdp),
                    "--intake-dir",
                    str(tdp / "intake"),
                    "--telemetry-dir",
                    str(tdp / "telemetry"),
                    "--compilebench-dir",
                    str(tdp / "cb"),
                    "--harnessbench-dir",
                    str(tdp / "hb"),
                ],
                capture_output=True,
                text=True,
                env={**os.environ, "CUDA_VISIBLE_DEVICES": ""},
                timeout=30,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, f"stderr={proc.stderr}")
            parsed = json.loads(proc.stdout)
            self.assertTrue(parsed["dry_run"])
            self.assertTrue(parsed["base_weights_frozen"])
            self.assertFalse(parsed["promoted"])
            self.assertEqual(parsed["schema"], v4_rlvr.SCHEMA_V4_RLVR)


if __name__ == "__main__":
    unittest.main()
