#!/usr/bin/env python3
"""
Unit tests for WeightLab v3 Training Accelerator Suite (#161-#170).
Run with:
  python3 -m unittest tests_weightlab_v3_accelerator.py -v
"""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

import weightlab_v3_accelerator as wv3


class Test161ChunkedCrossEntropyBenchmark(unittest.TestCase):
    def test_loss_equivalence_and_peak_memory_reduction(self) -> None:
        bench = wv3.ChunkedCrossEntropyBenchmark(prefer_torch=True)
        rep = bench.benchmark(
            batch_size=4,
            seq_len=256,
            hidden_dim=64,
            vocab_size=16000,
            chunk_size=64,
            seed=123,
        )
        self.assertLess(rep.loss_max_abs_diff, 1e-4)
        self.assertGreater(rep.measured_memory_reduction_x, 4.0)
        self.assertGreater(rep.analytical_memory_reduction_x, 10.0)
        self.assertGreater(rep.memory_saved_pct, 75.0)
        self.assertGreater(rep.qwen35_4b_projection["reduction_x"], 50.0)

    def test_exact_forward_and_backward_gradients(self) -> None:
        diffs = wv3.ChunkedCrossEntropyBenchmark.verify_exact_gradients(
            n_tokens=64, hidden_dim=32, vocab_size=256, chunk_size=16
        )
        self.assertLess(diffs["loss_max_abs_diff"], 1e-5)
        self.assertLess(diffs["dh_max_abs_diff"], 1e-5)
        self.assertLess(diffs["dw_max_abs_diff"], 1e-5)


class Test162SequencePackerVarlen(unittest.TestCase):
    def test_ffd_packing_utilization_and_block_diagonal_mask(self) -> None:
        rng = np.random.default_rng(11)
        # Heterogeneous sequence lengths: avg ~280 tokens vs max_seq_len=1024
        seqs = [list(range(10, 10 + int(L))) for L in rng.integers(80, 520, size=60)]
        packer = wv3.SequencePackerVarlen(max_seq_len=1024)
        rep = packer.pack(seqs, max_seq_len=1024, pad_batch_size=8)

        self.assertEqual(rep.num_sequences, 60)
        self.assertEqual(rep.total_tokens, sum(len(s) for s in seqs))
        self.assertGreater(rep.packed_utilization_pct, 92.0)
        self.assertLess(rep.fixed_padded_utilization_pct, 40.0)
        self.assertGreater(rep.speedup_vs_fixed_pad_x, 2.5)

        # Verify zero cross-sequence attention leakage and position_id resets
        first_bin = rep.bins[0]
        self.assertGreaterEqual(len(first_bin.lengths), 2)
        mask = packer.build_block_diagonal_mask(first_bin.cu_seqlens)
        self.assertEqual(mask.shape, (first_bin.used_tokens, first_bin.used_tokens))
        s0_end = first_bin.cu_seqlens[1]
        s1_end = first_bin.cu_seqlens[2]
        # Sequence 1 tokens must NEVER attend to Sequence 0 tokens
        self.assertFalse(bool(np.any(mask[s0_end:s1_end, 0:s0_end])))
        # Sequence 0 tokens must NEVER attend to Sequence 1 tokens
        self.assertFalse(bool(np.any(mask[0:s0_end, s0_end:s1_end])))
        # Causal inside Sequence 0: upper triangle strictly False, diagonal True
        sub0 = mask[0:s0_end, 0:s0_end]
        self.assertTrue(bool(np.all(np.diag(sub0))))
        self.assertFalse(bool(np.any(np.triu(sub0, k=1))))
        # Position IDs reset to 0 at each segment boundary
        for boundary in first_bin.cu_seqlens[:-1]:
            self.assertEqual(first_bin.position_ids[boundary], 0)

    def test_real_trajectories_packing_if_present(self) -> None:
        if not wv3.DEFAULT_TRAJECTORIES_PATH.exists():
            self.skipTest("real trajectories file not present")
        packer = wv3.SequencePackerVarlen(max_seq_len=1024)
        rep = packer.benchmark_jsonl(wv3.DEFAULT_TRAJECTORIES_PATH, max_seq_len=1024)
        self.assertGreaterEqual(rep.num_sequences, 100)
        self.assertGreater(rep.packed_utilization_pct, 94.0)
        self.assertGreater(rep.speedup_vs_fixed_pad_x, 2.0)


class Test163MmapPreTokenizedCache(unittest.TestCase):
    def test_build_mmap_read_checksum_and_tamper_detection(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            jsonl = tmp / "sample.jsonl"
            records = [
                {"prompt": f"Write rust fn f_{i}(x: i32) -> i32", "chosen": f"fn f_{i}(x: i32) -> i32 {{ x + {i} }}"}
                for i in range(40)
            ]
            jsonl.write_text("\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8")

            stats = wv3.MmapPreTokenizedCache.build_from_jsonl(jsonl, tmp / "cache")
            self.assertEqual(stats.num_sequences, 40)
            self.assertGreater(stats.total_tokens, 400)

            with wv3.MmapPreTokenizedCache.open(tmp / "cache", verify_checksum=True) as cache:
                self.assertEqual(len(cache), 40)
                seq0 = cache.get_sequence(0)
                expected0 = wv3.fast_deterministic_tokenize(
                    wv3.SequencePackerVarlen.extract_text_from_record(records[0])
                )
                self.assertEqual(seq0.tolist(), expected0)
                bench = cache.benchmark_step_load(batch_size=16, num_steps=50)
                self.assertLess(bench["p50_step_load_ms"], 5.0)

            # Tamper with .bin -> must fail SHA-256 checksum verification
            bin_file = Path(stats.bin_path)
            raw = bytearray(bin_file.read_bytes())
            raw[0] ^= 0xFF
            bin_file.write_bytes(bytes(raw))
            with self.assertRaises(ValueError):
                wv3.MmapPreTokenizedCache.open(tmp / "cache", verify_checksum=True)


class Test164Paged8BitOptimizerEstimator(unittest.TestCase):
    def test_vram_savings_quantize_rmse_and_optimizer_convergence(self) -> None:
        est = wv3.Paged8BitOptimizerEstimator(block_size=256)
        adamw = est.estimate_vram(4_000_000_000, optimizer="adamw", model_name="Qwen3.5-4B")
        muon = est.estimate_vram(4_000_000_000, optimizer="muon", model_name="Qwen3.5-4B")
        # 8-bit state saves ~74.6% over FP32 state
        self.assertGreater(adamw.optimizer_state_savings_pct, 74.0)
        self.assertGreater(muon.optimizer_state_savings_pct, 74.0)
        self.assertAlmostEqual(adamw.fp32_optimizer_state_gb, muon.fp32_optimizer_state_gb * 2.0, places=2)

        # Quantizer accuracy and compression
        rng = np.random.default_rng(9)
        x = rng.standard_normal((512, 128)).astype(np.float32)
        q = est.quantizer.quantize(x)
        x_hat = est.quantizer.dequantize(q)
        rel_rmse = float(np.sqrt(np.mean((x - x_hat) ** 2)) / np.std(x))
        self.assertLess(rel_rmse, 0.015)
        self.assertGreater(x.nbytes / q.nbytes, 3.8)

        # 8-bit AdamW converges on f(w) = 0.5 * ||w - target||^2
        target = np.ones((64,), dtype=np.float32) * 2.0
        w = np.zeros((64,), dtype=np.float32)
        m_q, v_q = None, None
        init_err = float(np.linalg.norm(w - target))
        for step in range(1, 80):
            grad = w - target
            w, m_q, v_q = est.step_adamw_8bit(w, grad, m_q, v_q, step=step, lr=0.1, weight_decay=0.0)
        self.assertLess(float(np.linalg.norm(w - target)), init_err * 0.1)

        # 8-bit Muon step reduces loss on 2D matrix
        w2 = np.ones((16, 16), dtype=np.float32)
        m2 = None
        for _ in range(25):
            w2, m2 = est.step_muon_8bit(w2, w2, m2, lr=0.05)
        self.assertLess(float(np.linalg.norm(w2)), float(np.linalg.norm(np.ones((16, 16)))))


class Test165RolloutRefLogprobCache(unittest.TestCase):
    def test_ref_forward_skip_and_33pct_compute_savings(self) -> None:
        cache = wv3.RolloutRefLogprobCache(max_entries=16)
        toks = [101, 202, 303, 404, 505]
        ref_lp = np.array([-0.5, -0.3, -0.8, -0.2, -0.4], dtype=np.float32)
        cache.record_rollout("task-1", "prompt-sha-abc", toks, ref_lp, "Qwen3.5-4B")

        fallback_calls = {"n": 0}

        def fallback_ref() -> np.ndarray:
            fallback_calls["n"] += 1
            return ref_lp

        res = cache.compute_dapo_step_terms(
            prompt_hash="prompt-sha-abc",
            completion_tokens=toks,
            base_model_id="Qwen3.5-4B",
            policy_logprobs=ref_lp - 0.05,
            reward=1.0,
            group_rewards=[0.0, 0.0, 1.0, 1.0],
            fallback_ref_fn=fallback_ref,
        )
        self.assertTrue(res["ref_forward_skipped"])
        self.assertEqual(fallback_calls["n"], 0)
        self.assertGreater(res["advantage"], 0.0)
        self.assertGreaterEqual(res["mean_kl"], 0.0)
        st = cache.stats()
        self.assertAlmostEqual(st["compute_saved_pct"], 33.33, places=1)

        # Different base model must miss cache and invoke fallback
        res_miss = cache.compute_dapo_step_terms(
            prompt_hash="prompt-sha-abc",
            completion_tokens=toks,
            base_model_id="Qwen3.8-Flash",
            policy_logprobs=ref_lp,
            reward=1.0,
            group_rewards=[0.0, 1.0],
            fallback_ref_fn=fallback_ref,
        )
        self.assertFalse(res_miss["ref_forward_skipped"])
        self.assertEqual(fallback_calls["n"], 1)


class Test166SelectiveLayerLoraSelector(unittest.TestCase):
    def test_top8_gradient_norm_layer_filtering(self) -> None:
        sel = wv3.SelectiveLayerLoraSelector(num_layers=36, top_k=8)
        hot_layers = {3, 8, 12, 17, 21, 26, 30, 35}
        param_grads = {}
        for i in range(36):
            scale = 5.0 if i in hot_layers else 0.1
            param_grads[f"model.layers.{i}.mlp.down_proj.weight"] = np.full((8, 8), scale, dtype=np.float32)
        sel.update_from_param_grads(param_grads)
        out = sel.select()
        self.assertEqual(set(out.selected_layers), hot_layers)
        self.assertEqual(len(out.target_modules), 8)
        for idx in hot_layers:
            self.assertIn(f"model.layers.{idx}.mlp.down_proj", out.target_modules)
        self.assertGreater(out.captured_gradient_energy_pct, 99.0)
        self.assertAlmostEqual(out.param_reduction_x, 4.5, places=2)


class Test167MicroConsolidationTrigger(unittest.TestCase):
    def test_triggers_at_25_verified_fixes_and_fails_closed_on_wrong_acc(self) -> None:
        dispatched: list[dict] = []
        trig = wv3.MicroConsolidationTrigger(
            threshold_fixes=25,
            budget_s=1.5,
            min_cooldown_s=10.0,
            dry_run=True,
            dispatch_fn=lambda p: (dispatched.append(p), {"ok": True})[1],
        )
        for i in range(24):
            trig.ingest_fix(f"fix-{i}", verified=True, wrong_accepted=False)
        d24 = trig.evaluate_and_maybe_trigger(now_ts=1000.0)
        self.assertFalse(d24.should_trigger)
        self.assertEqual(len(dispatched), 0)

        # 25th verified fix triggers 1.5s GPU 0 micro-consolidation
        trig.ingest_fix("fix-24", verified=True, wrong_accepted=False)
        d25 = trig.evaluate_and_maybe_trigger(now_ts=1000.0)
        self.assertTrue(d25.should_trigger)
        self.assertEqual(d25.budget_s, 1.5)
        self.assertEqual(len(dispatched), 1)
        self.assertEqual(dispatched[0]["wrong_accepted_count"], 0)
        self.assertEqual(dispatched[0]["num_verified_fixes"], 25)

        # Now inject 25 fixes + 1 WrongAcc -> MUST fail closed and stay quarantined
        for i in range(25):
            trig.ingest_fix(f"fix2-{i}", verified=True, wrong_accepted=False)
        trig.ingest_fix("bad-fix", verified=False, wrong_accepted=True)
        d_blocked = trig.evaluate_and_maybe_trigger(now_ts=2000.0)
        self.assertFalse(d_blocked.should_trigger)
        self.assertTrue(d_blocked.quarantined)
        self.assertEqual(d_blocked.reason, "BLOCKED_FAIL_CLOSED_WRONG_ACCEPTED_NONZERO")
        self.assertEqual(len(dispatched), 1)


class Test168OrthogonalSubspaceLoraMerger(unittest.TestCase):
    def test_svd_orthogonal_ties_merge_interference_below_1e6(self) -> None:
        rng = np.random.default_rng(77)
        # 3 domain LoRAs (Rust, TypeScript, Python) rank-4 on (64, 64)
        loras = {
            "rust": (rng.standard_normal((4, 64)) * 0.2, rng.standard_normal((64, 4)) * 0.2),
            "typescript": (rng.standard_normal((4, 64)) * 0.2, rng.standard_normal((64, 4)) * 0.2),
            "python": (rng.standard_normal((4, 64)) * 0.2, rng.standard_normal((64, 4)) * 0.2),
        }
        merger = wv3.OrthogonalSubspaceLoraMerger(ties_density=0.6, orthogonality_tol=1e-6)
        rep = merger.merge(loras, priority_order=["rust", "typescript", "python"])

        self.assertTrue(rep.orthogonality_verified)
        self.assertLess(rep.max_cross_interference, 1e-6)
        self.assertEqual(rep.merged_shape, (64, 64))
        self.assertEqual(rep.B_merged.shape[0], 64)
        self.assertEqual(rep.A_merged.shape[1], 64)
        # Reconstructed B_merged @ A_merged matches delta_merged closely
        recon = rep.B_merged @ rep.A_merged
        self.assertLess(float(np.linalg.norm(recon - rep.delta_merged)), 1e-4)
        # Every domain retains substantial energy in its orthogonal subspace
        for dom in ("rust", "typescript", "python"):
            self.assertGreater(rep.retained_energy_by_domain[dom], 0.5)


class Test169CudaIpcEditSwapProtocol(unittest.TestCase):
    def test_zero_copy_descriptor_sha256_verify_tamper_and_gpu1_prod_guard(self) -> None:
        tensors = {
            "model.layers.12.mlp.down_proj.lora_A": np.ones((8, 64), dtype=np.float16),
            "model.layers.12.mlp.down_proj.lora_B": np.arange(64 * 8, dtype=np.float16).reshape(64, 8),
        }
        env = wv3.CudaIpcEditSwapProtocol.create_envelope(
            tensors,
            base_model_id="Qwen3.5-4B@851bf6e8",
            adapter_version="v3.0.1",
            device_index=0,
            target_port=18400,
            ttl_s=30.0,
            now_ts=1000.0,
        )
        # Round-trip JSON serialization
        env2 = wv3.CudaIpcEditSwapEnvelope.from_dict(json.loads(env.to_json()))
        ver = wv3.CudaIpcEditSwapProtocol.verify_envelope(
            env2, received_tensors=tensors, now_ts=1005.0
        )
        self.assertTrue(ver.ok)
        self.assertEqual(ver.state, "VERIFIED_READY_TO_COMMIT")
        self.assertEqual(ver.verified_tensors, 2)

        # Tampered tensor bytes -> REJECTED with tensor_sha256_mismatch
        bad_tensors = {k: v.copy() for k, v in tensors.items()}
        bad_tensors["model.layers.12.mlp.down_proj.lora_A"][0, 0] = 99.0
        ver_bad = wv3.CudaIpcEditSwapProtocol.verify_envelope(
            env2, received_tensors=bad_tensors, now_ts=1005.0
        )
        self.assertFalse(ver_bad.ok)
        self.assertTrue(any("tensor_sha256_mismatch" in r for r in ver_bad.reasons))

        # Expired TTL -> REJECTED
        ver_exp = wv3.CudaIpcEditSwapProtocol.verify_envelope(
            env2, received_tensors=tensors, now_ts=1050.0
        )
        self.assertFalse(ver_exp.ok)
        self.assertIn("envelope_ttl_expired", ver_exp.reasons)

        # Must NEVER allow targeting live GPU 1 prod :18307
        with self.assertRaises(ValueError):
            wv3.CudaIpcEditSwapProtocol.create_envelope(
                tensors,
                base_model_id="Qwen3.8-Flash",
                adapter_version="v3",
                device_index=1,
                target_port=wv3.LIVE_GPU1_PROD_PORT,
            )


class Test170CurriculumFrontierSampler(unittest.TestCase):
    def test_variance_weighting_skips_saturated_easy_tasks(self) -> None:
        sampler = wv3.CurriculumFrontierSampler(
            saturation_threshold=0.95, min_attempts_for_skip=3
        )
        sampler.register_task("easy_100pct", passes=10, attempts=10)
        sampler.register_task("easy_95pct", passes=19, attempts=20)
        sampler.register_task("frontier_50pct", passes=5, attempts=10)
        sampler.register_task("hard_10pct", passes=1, attempts=10)
        sampler.register_task("hard_0pct", passes=0, attempts=10)

        self.assertEqual(sampler.task_weight("easy_100pct"), 0.0)
        self.assertEqual(sampler.task_weight("easy_95pct"), 0.0)
        self.assertAlmostEqual(sampler.task_weight("frontier_50pct"), 0.25, places=6)
        self.assertAlmostEqual(sampler.task_weight("hard_10pct"), 0.09, places=6)
        self.assertGreater(
            sampler.task_weight("frontier_50pct"), sampler.task_weight("hard_10pct")
        )

        # Saturated tasks must NEVER appear in sampled batches
        batch = sampler.sample_batch(batch_size=500, seed=42)
        self.assertNotIn("easy_100pct", batch)
        self.assertNotIn("easy_95pct", batch)
        # Frontier 50% task should be sampled more frequently than hard 10% task
        self.assertGreater(batch.count("frontier_50pct"), batch.count("hard_10pct"))


if __name__ == "__main__":
    unittest.main()
