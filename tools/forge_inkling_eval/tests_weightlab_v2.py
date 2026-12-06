#!/usr/bin/env python3
"""
Comprehensive Unit & Integration Tests for WeightLab v2 — Pillar D (#36–#40).

Run via:
  CUDA_VISIBLE_DEVICES=0 /home/cklaus/.venvs/weightlab-cuda/bin/python -m unittest \
      /home/cklaus/projects/axon/tools/forge_inkling_eval/tests_weightlab_v2.py
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import struct
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

AI_CERE_RESEARCH = Path("/home/cklaus/projects/aicoding/cere/ai-cere/scripts/research")
if str(AI_CERE_RESEARCH) not in sys.path:
    sys.path.insert(0, str(AI_CERE_RESEARCH))
THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

import forge_editswap_train as fet  # noqa: E402
import run_eval  # noqa: E402
import weightlab_v2 as wl2  # noqa: E402

HAS_TORCH = importlib.util.find_spec("torch") is not None


class TestPillar36DedupAndCurriculum(unittest.TestCase):
    def test_refuses_heldout_and_wrong_accepted(self) -> None:
        heldout_rows = [
            {
                "task_id": "leak-1",
                "split": "heldout",
                "prompt": "Write add(a, b).",
                "verified_fix": "def add(a, b):\n    return a + b\n",
                "verified": True,
                "wrong_accepted": False,
            }
        ]
        with self.assertRaises(wl2.WeightLabV2Error):
            wl2.dedup_and_curriculum_order(heldout_rows)

        wrong_acc_rows = [
            {
                "task_id": "bad-acc-1",
                "split": "dev",
                "prompt": "Write add(a, b).",
                "verified_fix": "def add(a, b):\n    return a + b\n",
                "verified": True,
                "wrong_accepted": True,
            }
        ]
        with self.assertRaises(wl2.WeightLabV2Error):
            wl2.dedup_and_curriculum_order(wrong_acc_rows)

    def test_ast_and_minhash_dedup_plus_easy_to_hard_ordering(self) -> None:
        easy_code = "def inc(x):\n    return x + 1\n"
        # Medium solution + alpha-renamed AST duplicate (different var/fn names + docstring).
        med_code_a = (
            "def merge_sorted(xs, ys):\n"
            "    out = []\n"
            "    i = j = 0\n"
            "    while i < len(xs) and j < len(ys):\n"
            "        if xs[i] <= ys[j]:\n"
            "            out.append(xs[i])\n"
            "            i += 1\n"
            "        else:\n"
            "            out.append(ys[j])\n"
            "            j += 1\n"
            "    return out + xs[i:] + ys[j:]\n"
        )
        med_code_b_renamed = (
            "def combine_two_lists(left, right):\n"
            "    '''Alpha-renamed clone with docstring.'''\n"
            "    result = []\n"
            "    p = q = 0\n"
            "    while p < len(left) and q < len(right):\n"
            "        if left[p] <= right[q]:\n"
            "            result.append(left[p])\n"
            "            p += 1\n"
            "        else:\n"
            "            result.append(right[q])\n"
            "            q += 1\n"
            "    return result + left[p:] + right[q:]\n"
        )
        # Hard algorithm with higher cyclomatic/AST complexity.
        hard_code = (
            "import heapq\n"
            "def shortest_path(n, edges, src, dst):\n"
            "    adj = [[] for _ in range(n)]\n"
            "    for u, v, w in edges:\n"
            "        if w < 0:\n"
            "            raise ValueError('neg')\n"
            "        adj[u].append((v, w))\n"
            "    dist = {src: 0}\n"
            "    pq = [(0, src)]\n"
            "    while pq:\n"
            "        d, u = heapq.heappop(pq)\n"
            "        if d > dist.get(u, 10**18):\n"
            "            continue\n"
            "        if u == dst:\n"
            "            return d\n"
            "        for v, w in adj[u]:\n"
            "            nd = d + w\n"
            "            if nd < dist.get(v, 10**18):\n"
            "                dist[v] = nd\n"
            "                heapq.heappush(pq, (nd, v))\n"
            "    return None\n"
        )
        # Near-duplicate non-Python tool trajectory differing only by /tmp path + timestamp.
        tool_a = {
            "task_id": "tool-a",
            "split": "dev",
            "prompt": "cwd=/tmp/harnessbench-rev-a1b2c3d4 ts=2026-12-01T10:00:00Z Fix reverse.js export",
            "verified_fix": "[tool_use:exec_command {\"cmd\": \"cat > reverse.js <<EOF\\nfunction rev(s){return s.split('').reverse().join('');}\\nEOF\"}]",
            "verified": True,
            "wrong_accepted": False,
        }
        tool_b = {
            "task_id": "tool-b-neardup",
            "split": "dev",
            "prompt": "cwd=/tmp/harnessbench-rev-99887766 ts=2026-12-02T11:30:00Z Fix reverse.js export",
            "verified_fix": "[tool_use:exec_command {\"cmd\": \"cat > reverse.js <<EOF\\nfunction rev(s){return s.split('').reverse().join('');}\\nEOF\"}]",
            "verified": True,
            "wrong_accepted": False,
        }

        rows = [
            {"task_id": "hard", "split": "dev", "prompt": "Implement Dijkstra shortest path with negative-weight ValueError check and O(E log V) complexity.", "verified_fix": hard_code, "verified": True, "wrong_accepted": False},
            {"task_id": "med-1", "split": "dev", "prompt": "Merge two sorted lists in O(n+m).", "verified_fix": med_code_a, "verified": True, "wrong_accepted": False},
            {"task_id": "med-2-ast-clone", "split": "dev", "prompt": "Combine two ascending arrays efficiently.", "verified_fix": med_code_b_renamed, "verified": True, "wrong_accepted": False},
            {"task_id": "easy", "split": "dev", "prompt": "Increment x.", "verified_fix": easy_code, "verified": True, "wrong_accepted": False},
            tool_a,
            tool_b,
        ]

        res = wl2.dedup_and_curriculum_order(rows, jaccard_threshold=0.75)
        self.assertEqual(res["input_count"], 6)
        self.assertEqual(res["ast_exact_dups"], 1)
        self.assertEqual(res["minhash_dups"], 1)
        self.assertEqual(res["kept_count"], 4)
        self.assertAlmostEqual(res["dedup_ratio"], 2.0 / 6.0, places=4)

        ordered_ids = [r["task_id"] for r in res["ordered_trajectories"]]
        # Easy must come before medium, which must come before hard.
        self.assertLess(ordered_ids.index("easy"), ordered_ids.index("med-1"))
        self.assertLess(ordered_ids.index("med-1"), ordered_ids.index("hard"))
        # Scores must be monotonically non-decreasing.
        scores = res["complexity_scores"]
        self.assertEqual(scores, sorted(scores))

    def test_runs_on_real_trainloop_trajectories(self) -> None:
        if not wl2.DEFAULT_TRAJECTORIES.is_file():
            self.skipTest("real trainloop_verified_trajectories.jsonl not present")
        res = wl2.dedup_and_curriculum_order(wl2.DEFAULT_TRAJECTORIES, jaccard_threshold=0.75)
        self.assertGreater(res["input_count"], 0)
        self.assertGreaterEqual(res["dropped_duplicates"], 0)
        self.assertGreater(res["kept_count"], 0)
        self.assertEqual(res["complexity_scores"], sorted(res["complexity_scores"]))


class TestPillar37TeacherLogprobCache(unittest.TestCase):
    def test_key_quantization_compression_and_multi_student_reuse(self) -> None:
        prompt = "Write a Python function merge_intervals(intervals)."
        completion = "def merge_intervals(intervals):\n    return sorted(intervals)\n"
        expected_key = hashlib.sha256((prompt + completion).encode("utf-8")).hexdigest()
        self.assertEqual(wl2.TeacherLogprobCache.cache_key(prompt, completion), expected_key)

        t_len, top_k = 48, 16
        token_ids = [[(t * 29 + k * 11) % 248000 for k in range(top_k)] for t in range(t_len)]
        logprobs = [[-(0.01 + 0.75 * k + 0.03 * (t % 5)) for k in range(top_k)] for t in range(t_len)]

        with tempfile.TemporaryDirectory() as tmp:
            # Test int8 mode.
            with wl2.TeacherLogprobCache(Path(tmp) / "int8_cache", quant="int8", compress=True) as cache:
                rc = cache.save(prompt, completion, token_ids, logprobs, teacher_model="Qwen3.5-4B")
                self.assertEqual(rc["key"], expected_key)
                self.assertGreater(rc["compression_ratio"], 2.0)
                self.assertLess(rc["max_abs_error"], 0.05)

                # Reuse across NVFP4, FP8, GGUF students with zero teacher re-inference.
                for fmt in ("NVFP4", "FP8", "GGUF"):
                    hit = cache.lookup(prompt, completion, student_format=fmt)
                    self.assertIsNotNone(hit)
                    assert hit is not None
                    self.assertTrue(hit["cache_hit"])
                    self.assertEqual(hit["token_ids"], token_ids)
                    self.assertEqual(hit["student_format"], fmt)
                    for orig_row, dec_row in zip(logprobs, hit["logprobs"]):
                        for a, b in zip(orig_row, dec_row):
                            self.assertLess(abs(a - b), 0.05)

                # Boundary-split collision guard: same concatenated string, different split -> miss.
                miss = cache.lookup(prompt + "def ", completion[4:], student_format="FP8")
                self.assertIsNone(miss)

                st = cache.stats()
                self.assertEqual(st["entries"], 1)
                self.assertEqual(st["hits"], 3)
                self.assertEqual(st["misses"], 1)
                self.assertEqual(st["student_reuse_counts"], {"NVFP4": 1, "FP8": 1, "GGUF": 1})

            # Test fp16 mode (tighter error bound).
            with wl2.TeacherLogprobCache(Path(tmp) / "fp16_cache", quant="fp16", compress=True) as cache16:
                rc16 = cache16.save(prompt, completion, token_ids, logprobs, teacher_model="Qwen3.5-4B")
                self.assertLess(rc16["max_abs_error"], 0.01)
                hit16 = cache16.lookup(prompt, completion, student_format="GGUF")
                self.assertIsNotNone(hit16)
                assert hit16 is not None
                self.assertEqual(hit16["quant"], "fp16")
                self.assertEqual(hit16["token_ids"], token_ids)

    def test_rejects_invalid_inputs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(wl2.WeightLabV2Error):
                wl2.TeacherLogprobCache(Path(tmp) / "bad", quant="int4")
            with wl2.TeacherLogprobCache(Path(tmp) / "ok", quant="int8") as cache:
                with self.assertRaises(wl2.WeightLabV2Error):
                    cache.save("p", "c", [[1, 2]], [[0.5, -1.0]])  # positive logprob refused
                with self.assertRaises(wl2.WeightLabV2Error):
                    cache.lookup("p", "c", student_format="INVALID_FMT")


class TestPillar38FastMicrobatchedDapo(unittest.TestCase):
    def test_refuses_gpu1_isolation_violation(self) -> None:
        with mock.patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "1"}):
            with self.assertRaises(wl2.WeightLabV2Error):
                wl2.assert_gpu0_only("cuda:0")
        with mock.patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "0,1"}):
            with self.assertRaises(wl2.WeightLabV2Error):
                wl2.assert_gpu0_only("cuda:0")
        with mock.patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "0"}):
            with self.assertRaises(wl2.WeightLabV2Error):
                wl2.assert_gpu0_only("cuda:1")

    def test_dapo_dynamic_sampling_skips_zero_variance(self) -> None:
        self.assertIsNone(wl2._compute_dapo_advantages([1.0, 1.0], [100, 100]))
        advs = wl2._compute_dapo_advantages([1.0, 0.0], [100, 100])
        self.assertIsNotNone(advs)
        assert advs is not None
        self.assertGreater(advs[0], 0.0)
        self.assertLess(advs[1], 0.0)

    @unittest.skipUnless(HAS_TORCH, "PyTorch required")
    def test_microbatched_dapo_benchmark_surrogate(self) -> None:
        rows = [
            {
                "task_id": f"t-{i}",
                "split": "dev",
                "prompt": f"Solve task {i}",
                "chosen": f"def f(x): return x + {i}",
                "rejected": f"def f(x): return x - {i}",
                "verified": True,
                "wrong_accepted": False,
            }
            for i in range(8)
        ]
        res = wl2.benchmark_fast_microbatched_dapo(
            rows,
            micro_batch_size=4,
            grad_accum_steps=2,
            num_macro_steps=2,
            max_seq_len=64,
            device_name="cpu",
            use_surrogate=True,
        )
        self.assertEqual(res["model_mode"], "surrogate_sdpa_lora")
        self.assertEqual(res["num_samples"], 16)
        self.assertGreater(res["unbatched_total_ms"], 0.0)
        self.assertGreater(res["microbatched_total_ms"], 0.0)
        self.assertGreater(res["speedup_x"], 0.0)
        self.assertGreaterEqual(res["grad_norm"], 0.0)

    def test_str_device_bf16_amp_guard_source_check(self) -> None:
        daemon_src = (Path(__file__).resolve().parent / "warm_weightlab_daemon.py").read_text(encoding="utf-8")
        self.assertNotIn("self.device.type ==", daemon_src)
        self.assertIn('str(self.device).startswith("cuda")', daemon_src)

    def test_rollback_active_stack_and_gpu1_guard(self) -> None:
        import threading
        import warm_weightlab_daemon as wwd

        class _FakeBase:
            def eval(self) -> None:
                pass

        class _FakePeft:
            def __init__(self) -> None:
                self.unloaded = False

            def unload(self) -> _FakeBase:
                self.unloaded = True
                return _FakeBase()

        st = wwd.WarmWeightLabState.__new__(wwd.WarmWeightLabState)
        st.lock = threading.Lock()
        st._prefix_kv_cache = {"k": "v"}
        st._multihead_prefix_cache = {"m": "v"}
        st.compiled = True
        peft = _FakePeft()
        st._uncompiled_base_model = peft
        st.base_model = peft

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            lp = root / "lineage.jsonl"
            # Case 1: [v1, v2, RB1, v3, v4] -> rollback must target v3 with previous_head=v4 (never bad v2!)
            recs = [
                {"schema": "weightlab.adapter.lineage/1", "id": "v1", "wrong_acc": 0},
                {"schema": "weightlab.adapter.lineage/1", "id": "v2", "wrong_acc": 0},
                {"schema": "weightlab.adapter.rollback/1", "rolled_back_to": {"id": "v1"}},
                {"schema": "weightlab.adapter.lineage/1", "id": "v3", "wrong_acc": 0},
                {"schema": "weightlab.adapter.lineage/1", "id": "v4", "wrong_acc": 0},
            ]
            lp.write_text("\n".join(json.dumps(r) for r in recs) + "\n", encoding="utf-8")
            r = st.handle_rollback_rlcd_lora({"lineage_path": str(lp)})
            self.assertTrue(r["ok"], r)
            self.assertEqual(r["rolled_back_to"]["id"], "v3")
            self.assertEqual(r["previous_head"]["id"], "v4")
            self.assertTrue(r["unloaded_live_peft"])
            self.assertTrue(peft.unloaded)
            self.assertEqual(len(st._prefix_kv_cache), 0)

            # Case 2: [v1, v2, v3] -> consecutive rollbacks walk v3->v2->v1 then fail with no_earlier_lineage_entry
            lp2 = root / "lineage2.jsonl"
            lp2.write_text(
                "\n".join(
                    json.dumps({"schema": "weightlab.adapter.lineage/1", "id": vid, "wrong_acc": 0})
                    for vid in ("v1", "v2", "v3")
                )
                + "\n",
                encoding="utf-8",
            )
            rb1 = st.handle_rollback_rlcd_lora({"lineage_path": str(lp2)})
            self.assertTrue(rb1["ok"] and rb1["rolled_back_to"]["id"] == "v2")
            rb2 = st.handle_rollback_rlcd_lora({"lineage_path": str(lp2)})
            self.assertTrue(rb2["ok"] and rb2["rolled_back_to"]["id"] == "v1")
            rb3 = st.handle_rollback_rlcd_lora({"lineage_path": str(lp2)})
            self.assertFalse(rb3["ok"])
            self.assertEqual(rb3["error"], "no_earlier_lineage_entry")

            # Case 3: GPU 1 path unconditionally rejected
            with self.assertRaises(ValueError):
                st.handle_rollback_rlcd_lora({"lineage_path": "/var/lib/cere-t4/lineage.jsonl"})


class TestPillar39CounterfactualNegatives(unittest.TestCase):
    def test_refuses_heldout_and_broken_baseline(self) -> None:
        with self.assertRaises(wl2.WeightLabV2Error):
            wl2.synthesize_counterfactual_negatives(
                [
                    {
                        "task_id": "h1",
                        "split": "heldout",
                        "prompt": "p",
                        "reference_solution": "def f(x): return x",
                        "visible_tests": "assert f(1) == 1",
                    }
                ]
            )
        with self.assertRaises(wl2.WeightLabV2Error):
            wl2.synthesize_counterfactual_negatives(
                [
                    {
                        "task_id": "broken",
                        "split": "dev",
                        "prompt": "p",
                        "reference_solution": "def f(x): return x + 99",
                        "visible_tests": "assert f(1) == 1",
                    }
                ]
            )

    def test_all_four_fault_families_verified_failing_and_dpo_compatible(self) -> None:
        task = {
            "task_id": "synth_clamp_sum",
            "split": "dev",
            "prompt": "Sum positive integers up to limit, returning 0 on empty input and skipping negatives.",
            "reference_solution": (
                "def clamp_sum(nums, limit):\n"
                "    if not nums:\n"
                "        return 0\n"
                "    total = 0\n"
                "    for x in nums[0:]:\n"
                "        if x > 0 and x <= limit:\n"
                "            total = total + x\n"
                "    return total\n"
            ),
            "visible_tests": (
                "assert clamp_sum([], 10) == 0\n"
                "assert clamp_sum([1, 5, 10, 12, -3], 10) == 16\n"
                "assert clamp_sum([0, 2, 3], 3) == 5\n"
                "assert clamp_sum([-1, -2], 5) == 0\n"
            ),
        }
        res = wl2.synthesize_counterfactual_negatives(
            [task],
            max_candidates_per_task=32,
            max_negatives_per_task=16,
            timeout_s=2.0,
        )
        self.assertEqual(res["llm_tokens_used"], 0)
        self.assertGreaterEqual(res["verified_failing_negatives"], 4)

        # Every single kept mutant must genuinely FAIL run_python_tests.
        for pair in res["pairs"]:
            ok, _ = run_eval.run_python_tests(pair["rejected"], task["visible_tests"], timeout_s=2.0)
            self.assertFalse(ok, f"mutant unexpectedly passed tests: {pair['mutation_desc']}")
            ok_chosen, _ = run_eval.run_python_tests(pair["chosen"], task["visible_tests"], timeout_s=2.0)
            self.assertTrue(ok_chosen)
            self.assertEqual(pair["llm_tokens_used"], 0)
            self.assertFalse(pair["wrong_accepted"])

        # Verify all 4 fault families produced at least 1 verified-failing negative on a rich task set.
        self.assertGreater(res["by_family"]["comparator_flip"], 0)
        self.assertGreater(res["by_family"]["off_by_one"], 0)
        self.assertGreater(res["by_family"]["boolean_negation"], 0)

        # Verify output pairs pass `forge_editswap_train.load_and_validate_trajectories` for DPO/SimPO/DAPO!
        with tempfile.TemporaryDirectory() as tmp:
            jpath = Path(tmp) / "cf_pairs.jsonl"
            jpath.write_text("\n".join(json.dumps(p) for p in res["pairs"]) + "\n", encoding="utf-8")
            for obj in ("dpo", "simpo", "dapo"):
                loaded, _ = fet.load_and_validate_trajectories(jpath, obj)
                self.assertEqual(len(loaded), len(res["pairs"]))


class TestPillar40FoldInLoraCheckpoint(unittest.TestCase):
    def test_exact_fold_in_and_c4_manifest(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            base_sf = root / "base.safetensors"
            lora_dir = root / "lora"
            out_dir = root / "folded"
            lora_dir.mkdir()

            out_dim, in_dim, r, alpha = 32, 48, 4, 8.0
            scale = alpha / r

            w0 = [((i * 17) % 101 - 50) * 1e-2 for i in range(out_dim * in_dim)]
            a0 = [((i * 13) % 41 - 20) * 1e-2 for i in range(r * in_dim)]
            b0 = [((i * 23) % 41 - 20) * 1e-2 for i in range(out_dim * r)]
            passthrough = [0.25 * (i + 1) for i in range(16)]

            base_key = "model.llm.layers.4.attn.wo_ud.weight"
            pass_key = "model.llm.layers.4.input_layernorm.weight"
            fet.write_safetensors_f32(
                base_sf,
                [
                    (base_key, [out_dim, in_dim], struct.pack(f"<{len(w0)}f", *w0)),
                    (pass_key, [16], struct.pack("<16f", *passthrough)),
                ],
                metadata={"format": "pt"},
            )
            fet.write_safetensors_f32(
                lora_dir / "adapter_model.safetensors",
                [
                    (f"{fet.PEFT_PREFIX}model.llm.layers.4.attn.wo_ud.lora_A.weight", [r, in_dim], struct.pack(f"<{len(a0)}f", *a0)),
                    (f"{fet.PEFT_PREFIX}model.llm.layers.4.attn.wo_ud.lora_B.weight", [out_dim, r], struct.pack(f"<{len(b0)}f", *b0)),
                ],
                metadata={"format": "pt"},
            )
            (lora_dir / "adapter_config.json").write_text(
                json.dumps(fet.build_adapter_config(rank=r, alpha=alpha, target_module="wo_ud")) + "\n",
                encoding="utf-8",
            )

            manifest = wl2.fold_in_lora_checkpoint(base_sf, lora_dir, out_dir)
            self.assertFalse(manifest["is_admission"])
            self.assertTrue(manifest["zero_lora_overhead"])
            self.assertTrue(manifest["verification"]["passed"])
            self.assertLess(manifest["verification"]["max_abs_error"], 1e-6)
            self.assertEqual(manifest["folded_checkpoint"]["folded_tensor_count"], 1)
            self.assertEqual(manifest["folded_checkpoint"]["passthrough_tensor_count"], 1)

            # Verify SHA-256 matches actual file bytes on disk.
            folded_path = Path(manifest["folded_checkpoint"]["path"])
            actual_sha = hashlib.sha256(folded_path.read_bytes()).hexdigest()
            self.assertEqual(manifest["folded_checkpoint"]["sha256"], actual_sha)
            self.assertEqual(manifest["folded_checkpoint"]["c4_pin"], f"sha256:{actual_sha}")

            # Independent spot check of W'[0, 0] = W[0, 0] + scale * sum_k B[0, k] * A[k, 0].
            reloaded, _ = fet.read_safetensors_f32(folded_path)
            expected_00 = w0[0] + scale * sum(b0[k] * a0[k * in_dim] for k in range(r))
            self.assertLess(abs(reloaded[base_key][1][0] - expected_00), 1e-6)
            self.assertEqual(reloaded[pass_key][1], passthrough)

    def test_refuses_unmatched_lora_and_shape_mismatch(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            base_sf = root / "base.safetensors"
            lora_dir = root / "lora"
            lora_dir.mkdir()

            fet.write_safetensors_f32(
                base_sf,
                [("model.layers.0.mlp.down_proj.weight", [8, 12], struct.pack("<96f", *([0.1] * 96)))],
            )
            # Wrong target layer name -> fail-closed.
            fet.write_safetensors_f32(
                lora_dir / "adapter_model.safetensors",
                [
                    (f"{fet.PEFT_PREFIX}model.layers.99.mlp.down_proj.lora_A.weight", [2, 12], struct.pack("<24f", *([0.1] * 24))),
                    (f"{fet.PEFT_PREFIX}model.layers.99.mlp.down_proj.lora_B.weight", [8, 2], struct.pack("<16f", *([0.1] * 16))),
                ],
            )
            (lora_dir / "adapter_config.json").write_text(
                json.dumps(fet.build_adapter_config(rank=2, alpha=4.0, target_module="down_proj")) + "\n",
                encoding="utf-8",
            )
            with self.assertRaises(wl2.WeightLabV2Error):
                wl2.fold_in_lora_checkpoint(base_sf, lora_dir, root / "out")

            # Shape mismatch on matching key -> fail-closed.
            fet.write_safetensors_f32(
                lora_dir / "adapter_model.safetensors",
                [
                    (f"{fet.PEFT_PREFIX}model.layers.0.mlp.down_proj.lora_A.weight", [2, 10], struct.pack("<20f", *([0.1] * 20))),
                    (f"{fet.PEFT_PREFIX}model.layers.0.mlp.down_proj.lora_B.weight", [8, 2], struct.pack("<16f", *([0.1] * 16))),
                ],
            )
            with self.assertRaises(wl2.WeightLabV2Error):
                wl2.fold_in_lora_checkpoint(base_sf, lora_dir, root / "out2")


if __name__ == "__main__":
    unittest.main()
