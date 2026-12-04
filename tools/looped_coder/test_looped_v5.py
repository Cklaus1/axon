#!/usr/bin/env python3
"""Pure-CPU unit tests for Axon Looped-Qwen3.8-Coder-v5 suite:

  1. `v5_compiler_oracle.py` — 64-class diagnostic classification (< 5 ms/call) +
     deterministic `[M, 256]` FP32 Repo Symbol Memory builder (`M <= 512`).
  2. `train_looped_coder_v5.py` — exact PyTorch mirrors of CERE v5 kernels,
     end-to-end pure-CPU dual training & export of BOTH `ckpt_coder_v4.safetensors`
     and `ckpt_coder_v5.safetensors`, and exact full-scale CERE tensor contract verification.
  3. `ablation_bench_v2_v5.py` — Suite A (10 tasks) + Suite B (10 direct) mocked live runner
     with real isolated subprocess execution, Pillar 2 `X-Cere-Diag-Code` repair, Suite C
     offline bug evaluation, and structured Markdown + JSON scorecard generator.

Run strictly on CPU:
  CUDA_VISIBLE_DEVICES="" /home/cklaus/.venvs/weightlab-cuda/bin/python -m unittest -v \
      /home/cklaus/projects/axon/tools/looped_coder/test_looped_v5.py
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
import time
import unittest
from pathlib import Path
from typing import Any

# Enforce pure CPU execution before importing torch
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import torch
from safetensors.torch import load_file

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

import ablation_bench_v2_v5 as ab  # noqa: E402
import train_looped_coder_v5 as tv5  # noqa: E402
import v5_compiler_oracle as oracle  # noqa: E402
from train_looped_coder_v3 import FrozenFinalHead  # noqa: E402


def _make_synthetic_activations(
    *,
    n_pairs: int = 10,
    n_direct: int = 4,
    seq_len: int = 8,
    hc: int = 4,
    hidden: int = 32,
    vocab_size: int = 64,
    seed: int = 7,
) -> tuple[FrozenFinalHead, list[dict[str, Any]], list[dict[str, Any]]]:
    """Create tiny deterministic CPU activation records mimicking `extract_activations.py`."""
    gen = torch.Generator().manual_seed(seed)
    hc_dim = hc * hidden
    head = FrozenFinalHead.from_synthetic(
        vocab_size=vocab_size, hc=hc, hidden=hidden, bottleneck=8, seed=seed, device=torch.device("cpu")
    )

    t2_recs: list[dict[str, Any]] = []
    t1_recs: list[dict[str, Any]] = []

    # Shared directional signal so AttnRes, LatentFeedback, DiagSteer, RepoMem, and ValueHead can all learn
    good_dir = torch.randn(hc_dim, generator=gen) * 0.4
    bad_dir = -good_dir

    for i in range(n_pairs):
        pid = f"syn_pair_{i:03d}"
        c_states = torch.randn(seq_len, 4, hc_dim, generator=gen) * 0.5
        r_states = torch.randn(seq_len, 4, hc_dim, generator=gen) * 0.5
        # Inject clean positive signal into earlier passes & coda for chosen vs rejected
        c_states[:, 1, :] += good_dir
        c_states[:, 2, :] += good_dir * 1.2
        c_states[:, 3, :] += good_dir * 0.8
        r_states[:, 1, :] += bad_dir
        r_states[:, 2, :] += bad_dir * 1.2
        r_states[:, 3, :] += bad_dir * 0.8

        with torch.no_grad():
            c_logits = head.logits_chunk(head.final_mix(c_states[:, 2, :]))
            c_tgt = c_logits.argmax(dim=-1).to(torch.int32)
            r_tgt = torch.randint(0, vocab_size, (seq_len,), generator=gen, dtype=torch.int32)

        t2_recs.append(
            {
                "pair_id": pid,
                "kind": "dapo_pair",
                "diag_code": 1 + (i % 7),
                "chosen": {
                    "resp_acts": c_states.to(torch.bfloat16),
                    "prompt_end_act": c_states[0].to(torch.bfloat16),
                    "targets": c_tgt,
                },
                "rejected": {
                    "resp_acts": r_states.to(torch.bfloat16),
                    "prompt_end_act": r_states[0].to(torch.bfloat16),
                    "targets": r_tgt,
                },
            }
        )
        # T=1 oracle has noisier coda state on half of tokens -> clear Δ_loop(t) signal
        t1_states = c_states.clone()
        t1_states[::2, -1, :] += torch.randn(seq_len // 2, hc_dim, generator=gen) * 1.2
        t1_recs.append(
            {
                "pair_id": pid,
                "kind": "t1_dapo",
                "chosen": {
                    "resp_acts": t1_states.to(torch.bfloat16),
                    "prompt_end_act": t1_states[0].to(torch.bfloat16),
                    "targets": c_tgt,
                },
            }
        )

    for j in range(n_direct):
        pid = f"syn_direct_{j:03d}"
        d_states = torch.randn(seq_len, 4, hc_dim, generator=gen) * 0.5
        d_tgt = torch.randint(0, vocab_size, (seq_len,), generator=gen, dtype=torch.int32)
        t2_recs.append(
            {
                "pair_id": pid,
                "kind": "direct_sft",
                "chosen": {
                    "resp_acts": d_states.to(torch.bfloat16),
                    "prompt_end_act": d_states[0].to(torch.bfloat16),
                    "targets": d_tgt,
                },
            }
        )
        t1_recs.append(
            {
                "pair_id": pid,
                "kind": "t1_direct",
                "chosen": {
                    "resp_acts": d_states.to(torch.bfloat16),
                    "prompt_end_act": d_states[0].to(torch.bfloat16),
                    "targets": d_tgt,
                },
            }
        )

    return head, t2_recs, t1_recs


class TestV5CompilerOracleAndRepoMem(unittest.TestCase):
    def test_64_class_taxonomy_and_core_classifications(self) -> None:
        self.assertEqual(len(oracle.DIAG_CLASSES), 64)
        self.assertEqual(oracle.DIAG_CLASSES[0], "ok")
        self.assertEqual(oracle.DIAG_CLASSES[1], "syntax_err")
        self.assertEqual(oracle.DIAG_CLASSES[2], "type_mismatch")
        self.assertEqual(oracle.DIAG_CLASSES[3], "undefined_sym")
        self.assertEqual(oracle.DIAG_CLASSES[4], "borrow_err")
        self.assertEqual(oracle.DIAG_CLASSES[5], "arity_err")
        self.assertEqual(oracle.DIAG_CLASSES[6], "index_oob")
        self.assertEqual(oracle.DIAG_CLASSES[7], "assertion_fail")

        cases = [
            ("def add(a: int, b: int) -> int:\n    return a + b\n", "", 0),
            ("def broken(a:\n    return a", "", 1),
            ("x = 'hello' + 42\n", "", 2),
            ("def f(x):\n    return x + undefined_var_xyz\n", "", 3),
            ("fn main() { let x = String::new(); }", "error[E0382]: use of moved value: `x`", 4),
            ("def g(a, b):\n    return a + b\ng(1)\n", "", 5),
            ("val = [1, 2, 3][9]\n", "", 6),
            ("assert False\n", "", 7),
            ("def f(x):\n    return x\n", "AssertionError: expected 3 got 2", 7),
            ("def f(x):\n    return x / 0\n", "", 10),
            ("def f(xs=[]):\n    return xs\n", "", 18),
            ("<<<<<<< HEAD\nx = 1\n=======\nx = 2\n>>>>>>> main\n", "", 38),
        ]
        for code, stderr, expected_code in cases:
            res = oracle.classify_diagnostic(code, stderr=stderr)
            self.assertEqual(
                res.diag_code,
                expected_code,
                f"Expected {expected_code} ({oracle.DIAG_CLASSES[expected_code]}) for {code!r}/{stderr!r}, got {res}",
            )

    def test_oracle_latency_under_5ms_per_call(self) -> None:
        snippets = [
            "def fib(n: int) -> int:\n    a, b = 0, 1\n    for _ in range(n):\n        a, b = b, a + b\n    return a\n",
            "def bad_syntax(x:\n    pass\n",
            "def bad_name(x):\n    return x + missing_sym\n",
            "def bad_arity(a, b):\n    return a + b\nbad_arity(1, 2, 3)\n",
            "def bad_idx():\n    return [10, 20][5]\n",
            "pub fn run(x: i32) -> i32 { x + 1 }",
        ]
        # Warmup
        for s in snippets:
            oracle.classify_diagnostic(s)
        n_iters = 50
        t0 = time.perf_counter()
        for _ in range(n_iters):
            for s in snippets:
                oracle.classify_diagnostic(s)
        avg_ms = ((time.perf_counter() - t0) * 1000.0) / (n_iters * len(snippets))
        self.assertLess(avg_ms, 5.0, f"Oracle too slow: {avg_ms:.3f} ms/call (must be < 5 ms)")

    def test_repo_symbol_memory_determinism_and_retrieval(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "sample_repo"
            root.mkdir()
            (root / "engine.py").write_text(
                'class KVPoolManager:\n'
                '    """Manages FP8 KV cache pages for shared-KV passes."""\n'
                '    def allocate_slots(self, n_tokens: int) -> list[int]:\n'
                '        """Allocate contiguous KV slots."""\n'
                '        return list(range(n_tokens))\n\n'
                'def compute_tarjan_scc(graph: dict) -> list[list[str]]:\n'
                '    """Compute strongly connected components via Tarjan algorithm."""\n'
                '    return []\n',
                encoding="utf-8",
            )
            (root / "router.rs").write_text(
                "/// Applies cross-pass MoE diversity penalty to router logits.\n"
                "pub fn apply_router_diversity_bias(logits: &mut [f32], lambda: f32) {}\n\n"
                "/// Structured compiler diagnostic steering table.\n"
                "pub struct DiagSteerTable { pub num_codes: usize }\n",
                encoding="utf-8",
            )
            (root / "verify.ax").write_text(
                "/// Postcondition contract for loop adapter norm stability.\n"
                "contract rms_norm_bounded(x: Tensor) -> bool { true }\n",
                encoding="utf-8",
            )

            mem1 = oracle.build_repo_symbol_memory([root], max_symbols=64, dim=256)
            mem2 = oracle.build_repo_symbol_memory([root], max_symbols=64, dim=256)

            self.assertEqual(mem1["dim"], 256)
            self.assertGreaterEqual(mem1["num_symbols"], 5)
            self.assertLessEqual(mem1["num_symbols"], 64)
            self.assertEqual(tuple(mem1["keys"].shape), (mem1["num_symbols"], 256))
            self.assertEqual(tuple(mem1["vals"].shape), (mem1["num_symbols"], 256))
            self.assertEqual(mem1["keys"].dtype, torch.float32)
            self.assertEqual(mem1["vals"].dtype, torch.float32)

            # Exact bit-for-bit determinism
            self.assertEqual(mem1["fingerprint"], mem2["fingerprint"])
            self.assertTrue(torch.equal(mem1["keys"], mem2["keys"]))
            self.assertTrue(torch.equal(mem1["vals"], mem2["vals"]))

            # Unit-norm check
            k_norms = mem1["keys"].norm(dim=-1)
            v_norms = mem1["vals"].norm(dim=-1)
            self.assertTrue(torch.allclose(k_norms, torch.ones_like(k_norms), atol=1e-4))
            self.assertTrue(torch.allclose(v_norms, torch.ones_like(v_norms), atol=1e-4))

            # Query retrieval check
            hits = oracle.query_repo_symbol_memory("apply_router_diversity_bias", mem1["keys"], mem1["symbols"], top_k=3)
            self.assertEqual(hits[0]["name"], "apply_router_diversity_bias")

        # Also test scanning real `/home/cklaus/projects/axon/tools/looped_coder` respects M <= 512
        real_mem = oracle.build_repo_symbol_memory([_THIS_DIR], max_symbols=512, dim=256)
        self.assertGreater(real_mem["num_symbols"], 10)
        self.assertLessEqual(real_mem["num_symbols"], 512)
        self.assertEqual(tuple(real_mem["keys"].shape), (real_mem["num_symbols"], 256))


class TestTrainLoopedCoderV5(unittest.TestCase):
    def test_v5_modules_zero_init_identity_and_rms_clamp(self) -> None:
        torch.manual_seed(0)
        hc, hidden = 4, 32
        hc_dim = hc * hidden
        x = torch.randn(6, hc_dim)

        lf = tv5.LatentFeedbackModule(hc=hc, hidden=hidden, rank=16)
        self.assertTrue(torch.allclose(lf(x, steps=2), x, atol=1e-6))

        # With large gate, ratio-preserving RMS clamp must ensure output per-stream RMS <= input RMS
        with torch.no_grad():
            lf.gate.fill_(5.0)
        y = lf.step(x, x)
        rms_in = x.view(6, hc, hidden).pow(2).mean(dim=-1).sqrt()
        rms_out = y.view(6, hc, hidden).pow(2).mean(dim=-1).sqrt()
        self.assertTrue(bool((rms_out <= rms_in + 1e-4).all().item()))

        ds = tv5.DiagSteerModule(hc=hc, hidden=hidden, num_codes=64, embed_dim=32)
        self.assertTrue(torch.allclose(ds(x, 3), x, atol=1e-6))
        with torch.no_grad():
            ds.gate.fill_(0.2)
        # diag_code == 0 MUST remain bit-exact identity even when gate != 0!
        self.assertTrue(torch.equal(ds(x, 0), x))
        self.assertFalse(torch.allclose(ds(x, 3), x, atol=1e-5))

        keys = torch.randn(12, 32)
        vals = torch.randn(12, 32)
        rm = tv5.RepoSymbolMemoryModule(keys=keys, vals=vals, hc=hc, hidden=hidden)
        self.assertTrue(torch.allclose(rm(x), x, atol=1e-6))

    def test_end_to_end_cpu_dual_export_v4_and_v5(self) -> None:
        head, t2_recs, t1_recs = _make_synthetic_activations(
            n_pairs=10, n_direct=4, seq_len=8, hc=4, hidden=32, vocab_size=64, seed=11
        )
        with tempfile.TemporaryDirectory() as tmp:
            out_v4 = Path(tmp) / "v4"
            out_v5 = Path(tmp) / "v5"
            res = tv5.train_v4_and_v5_from_activations(
                head=head,
                t2_recs=t2_recs,
                t1_recs=t1_recs,
                base_tensors={},
                base_meta={"version": 3, "arch": "qwen4_exp"},
                out_v4_dir=out_v4,
                out_v5_dir=out_v5,
                device=torch.device("cpu"),
                repo_roots=[_THIS_DIR],
                dapo_jsonl=None,
                base_model_dir=None,
                core_len=4,
                num_experts=32,
                top_k=4,
                halt_hidden=16,
                critic_hidden=24,
                latent_rank=16,
                diag_embed_dim=32,
                repo_mem_max_symbols=32,
                repo_mem_dim=32,
                v4_epochs=3,
                halt_epochs=8,
                router_epochs=15,
                critic_epochs=10,
                v5_epochs=3,
                verbose=False,
            )

            v4_st = Path(res["v4_safetensors"])
            v4_js = Path(res["v4_json"])
            v5_st = Path(res["v5_safetensors"])
            v5_js = Path(res["v5_json"])
            self.assertTrue(v4_st.is_file() and v4_js.is_file())
            self.assertTrue(v5_st.is_file() and v5_js.is_file())

            t_v4 = load_file(str(v4_st))
            t_v5 = load_file(str(v5_st))
            m_v4 = json.loads(v4_js.read_text(encoding="utf-8"))
            m_v5 = json.loads(v5_js.read_text(encoding="utf-8"))

            self.assertEqual(m_v4["version"], 4)
            self.assertEqual(m_v5["version"], 5)

            # Contract verification on exported files
            self.assertEqual(
                tv5.verify_cere_v4_v5_tensors(
                    t_v4,
                    expect_v5=False,
                    hc_dim=128,
                    hidden=32,
                    core_len=4,
                    num_experts=32,
                    halt_hidden=16,
                    critic_hidden=24,
                ),
                [],
            )
            self.assertEqual(
                tv5.verify_cere_v4_v5_tensors(
                    t_v5,
                    expect_v5=True,
                    hc_dim=128,
                    hidden=32,
                    core_len=4,
                    num_experts=32,
                    halt_hidden=16,
                    critic_hidden=24,
                    latent_rank=16,
                    diag_codes=64,
                    diag_dim=32,
                    repo_dim=32,
                ),
                [],
            )

            # Diverse MoE router must reduce top-k overlap
            rm = res["v4_metrics"]["diverse_moe_router"]
            self.assertLess(rm["after"]["top6_overlap_p0_p1"], rm["before"]["top6_overlap_p0_p1"])

            # Forward mirror runs cleanly on v4 and v5 checkpoints
            sample_states = t2_recs[0]["chosen"]["resp_acts"]
            out4 = tv5.apply_checkpoint_forward_exact(sample_states, t_v4, diag_code=0, enable_v5=False)
            out5 = tv5.apply_checkpoint_forward_exact(sample_states, t_v5, diag_code=3, latent_steps=2, enable_v5=True)
            self.assertEqual(tuple(out4.shape), (8, 128))
            self.assertEqual(tuple(out5.shape), (8, 128))
            self.assertTrue(bool(torch.isfinite(out5).all().item()))

    def test_full_cere_qwen38_tensor_shapes_contract(self) -> None:
        """Verify full production Qwen3.8 shapes (`10240`, `2560`, `[16,512]`, `[64,256]`, `[M,256]`)."""
        attnres = tv5.V4AttnResAdapter(hc=4, hidden=2560)
        hgate = tv5.HaltingGate4Gear(hc=4, hidden=2560, mlp_hidden=128)
        router = tv5.DiverseMoERouter(core_len=16, num_experts=512, hidden=2560)
        vhead = tv5.LatentValueCriticHead(hc=4, hidden=2560, critic_hidden=256)
        lfb = tv5.LatentFeedbackModule(hc=4, hidden=2560, rank=128)
        dsteer = tv5.DiagSteerModule(hc=4, hidden=2560, num_codes=64, embed_dim=256)
        mem = oracle.build_repo_symbol_memory([_THIS_DIR], max_symbols=512, dim=256)
        rmem = tv5.RepoSymbolMemoryModule(keys=mem["keys"], vals=mem["vals"], hc=4, hidden=2560)

        tensors: dict[str, torch.Tensor] = {}
        tensors.update(attnres.export_flat_dict())
        tensors.update(hgate.export_flat_dict())
        tensors.update(router.export_flat_dict())
        tensors.update(vhead.export_flat_dict())
        self.assertEqual(tv5.verify_cere_v4_v5_tensors(tensors, expect_v5=False), [])

        tensors.update(lfb.export_flat_dict())
        tensors.update(dsteer.export_flat_dict())
        tensors.update(rmem.export_flat_dict())
        self.assertEqual(tv5.verify_cere_v4_v5_tensors(tensors, expect_v5=True), [])


class TestAblationBenchV2V5(unittest.TestCase):
    def test_suite_a_loader_counts_and_presets(self) -> None:
        suite_a = ab.load_suite_a_tasks()
        self.assertEqual(len(suite_a), 10)
        self.assertEqual(sum(1 for t in suite_a if t["source"] == "hard_frontier"), 4)
        self.assertEqual(sum(1 for t in suite_a if t["source"] == "v3_synthetic"), 6)
        self.assertIn("stock_t1", ab.ABLATION_ARM_PRESETS)
        self.assertIn("v5_full", ab.ABLATION_ARM_PRESETS)

    def test_live_harness_mock_execution_and_diag_repair(self) -> None:
        # Use 2 real synthetic tasks with reference solutions to verify real isolated subprocess tests!
        tasks = [
            {
                "task_id": st["task_id"],
                "source": "v3_synthetic",
                "entry_fn": st["entry_fn"],
                "prompt": st["prompt"],
                "visible_tests": st["visible_tests"],
                "hidden_tests": st["hidden_tests"],
                "reference_solution": st["reference_solution"],
            }
            for st in ab.SYNTHETIC_TASKS[:2]
        ]
        direct = [
            {"id": "dir_1", "prompt": "Return 2+2"},
            {"id": "dir_2", "prompt": "Return 'ok'"},
        ]

        seen_diag_headers: list[str] = []

        def mock_complete(
            *,
            port: int,
            messages: list[dict[str, str]],
            enable_thinking: bool,
            max_tokens: int,
            temperature: float = 0.0,
            extra_headers: dict[str, str] | None = None,
        ) -> dict[str, Any]:
            if not enable_thinking:
                return {
                    "content": f"ans:{messages[-1]['content']}",
                    "reasoning": "",
                    "finish_reason": "stop",
                    "prompt_tokens": 10,
                    "completion_tokens": 8,
                    "wall_s": 0.05,
                }
            # Task 0 passes on first try; Task 1 fails pass-1 with syntax error, then passes on repair turn!
            if extra_headers and "X-Cere-Diag-Code" in extra_headers:
                seen_diag_headers.append(extra_headers["X-Cere-Diag-Code"])
                return {
                    "content": f"```python\n{tasks[1]['reference_solution']}\n```",
                    "reasoning": "Fixed syntax error.",
                    "finish_reason": "stop",
                    "prompt_tokens": 80,
                    "completion_tokens": 120,
                    "wall_s": 0.5,
                }
            user_txt = messages[-1]["content"]
            if tasks[0]["entry_fn"] in user_txt:
                return {
                    "content": f"```python\n{tasks[0]['reference_solution']}\n```",
                    "reasoning": "Clean solution.",
                    "finish_reason": "stop",
                    "prompt_tokens": 50,
                    "completion_tokens": 180,
                    "wall_s": 0.8,
                }
            return {
                "content": "```python\ndef topo_or_cycle(nodes, edges:\n    return ('dag', [])\n```",
                "reasoning": "Oops syntax bug.",
                "finish_reason": "stop",
                "prompt_tokens": 50,
                "completion_tokens": 90,
                "wall_s": 0.6,
            }

        res_base = ab.evaluate_live_arm(
            arm="stock_t1",
            port=18319,
            suite_a_tasks=tasks,
            suite_b_tasks=direct,
            enable_diag_repair=False,
            complete_fn=mock_complete,
            verbose=False,
        )
        self.assertEqual(res_base["suite_a"]["all_pass"], 1)
        self.assertEqual(res_base["suite_a"]["results"][1]["diag_code"], 1)  # syntax_err

        res_v5 = ab.evaluate_live_arm(
            arm="v5_full",
            port=18319,
            suite_a_tasks=tasks,
            suite_b_tasks=direct,
            enable_diag_repair=True,
            complete_fn=mock_complete,
            verbose=False,
        )
        self.assertEqual(res_v5["suite_a"]["all_pass"], 2)
        self.assertEqual(res_v5["suite_a"]["repaired"], 1)
        self.assertEqual(seen_diag_headers, ["1"])

    def test_scorecard_deltas_verdicts_and_markdown_table(self) -> None:
        base = {
            "arm": "stock_t1",
            "suite_a": {
                "n": 10,
                "all_pass": 6,
                "pass_at_1": 0.60,
                "truncations": 1,
                "mean_tokens": 1200.0,
                "total_wall_s": 100.0,
                "tok_per_s": 120.0,
                "results": [
                    {"task_id": "t1", "all_ok": True, "vis_ok": True, "truncated": False, "diag_code": 0},
                    {"task_id": "t2", "all_ok": False, "vis_ok": False, "truncated": False, "diag_code": 7},
                ],
            },
            "suite_b": {
                "n": 2,
                "tok_per_s": 140.0,
                "results": [
                    {"id": "d1", "content": "def foo(): return 1"},
                    {"id": "d2", "content": "def bar(): return 2"},
                ],
            },
        }
        arm_win = {
            "arm": "v5_full",
            "suite_a": {
                "n": 10,
                "all_pass": 8,
                "pass_at_1": 0.80,
                "truncations": 0,
                "mean_tokens": 1050.0,
                "total_wall_s": 88.0,
                "tok_per_s": 119.3,
                "results": [
                    {"task_id": "t1", "all_ok": True, "vis_ok": True, "truncated": False, "diag_code": 0},
                    {"task_id": "t2", "all_ok": True, "vis_ok": True, "truncated": False, "diag_code": 0, "repaired": True},
                ],
            },
            "suite_b": {
                "n": 2,
                "tok_per_s": 141.0,
                "results": [
                    {"id": "d1", "content": "def foo(): return 1"},
                    {"id": "d2", "content": "def bar(): return 2"},
                ],
            },
        }
        arm_fail_direct = {
            "arm": "bad_direct_arm",
            "suite_a": {
                "n": 10,
                "all_pass": 7,
                "pass_at_1": 0.70,
                "truncations": 1,
                "mean_tokens": 1250.0,
                "total_wall_s": 110.0,
                "tok_per_s": 113.6,
                "results": [
                    {"task_id": "t1", "all_ok": True, "vis_ok": True, "truncated": False, "diag_code": 0},
                    {"task_id": "t2", "all_ok": False, "vis_ok": False, "truncated": True, "diag_code": 40},
                ],
            },
            "suite_b": {
                "n": 2,
                "tok_per_s": 135.0,
                "results": [
                    {"id": "d1", "content": "DRIFTED"},
                    {"id": "d2", "content": "ALSO_DRIFTED"},
                ],
            },
        }
        suite_c = {
            "suite": "loopgate_real_bugs",
            "n_pairs": 49,
            "arms": {
                "stock_t1": {"n_bugs": 49, "pref_wins": 10, "pref_acc": 0.2041, "mean_margin": -0.9, "chosen_nll": 1.62, "rejected_nll": 0.72},
                "v5_full": {"n_bugs": 49, "pref_wins": 22, "pref_acc": 0.4490, "mean_margin": -0.2, "chosen_nll": 1.25, "rejected_nll": 1.05},
            },
        }

        sc = ab.build_ablation_scorecard(baseline=base, candidates=[arm_win, arm_fail_direct], suite_c=suite_c)
        by_arm = {r["arm"]: r for r in sc["arms"]}
        self.assertEqual(by_arm["stock_t1"]["verdict"], "BASELINE")
        self.assertEqual(by_arm["v5_full"]["verdict"], "WIN")
        self.assertAlmostEqual(by_arm["v5_full"]["delta_pass_at_1"], 0.20, places=4)
        self.assertEqual(by_arm["v5_full"]["direct_parity"], 1.0)
        self.assertEqual(by_arm["bad_direct_arm"]["verdict"], "FAIL")
        self.assertEqual(by_arm["bad_direct_arm"]["direct_parity"], 0.0)

        md = ab.render_scorecard_markdown(sc)
        self.assertIn("| `v5_full` |", md)
        self.assertIn("**WIN**", md)
        self.assertIn("**FAIL**", md)
        self.assertIn("Suite C — Held-Out Real Loopgate Coding Bugs", md)

    def test_suite_c_offline_eval_cpu(self) -> None:
        head, t2_recs, t1_recs = _make_synthetic_activations(
            n_pairs=6, n_direct=2, seq_len=6, hc=4, hidden=32, vocab_size=64, seed=21
        )
        t2_pairs = [r for r in t2_recs if r["kind"] == "dapo_pair"]
        # Build matching t1_pairs shape
        t1_by_id = {r["pair_id"]: r["chosen"] for r in t1_recs}
        t1_pairs = [
            {"pair_id": p["pair_id"], "chosen": t1_by_id[p["pair_id"]], "rejected": p["rejected"]}
            for p in t2_pairs
        ]
        with tempfile.TemporaryDirectory() as tmp:
            res = tv5.train_v4_and_v5_from_activations(
                head=head,
                t2_recs=t2_recs,
                t1_recs=t1_recs,
                base_tensors={},
                base_meta={},
                out_v4_dir=Path(tmp) / "v4",
                out_v5_dir=Path(tmp) / "v5",
                device=torch.device("cpu"),
                repo_roots=[_THIS_DIR],
                dapo_jsonl=None,
                core_len=4,
                num_experts=32,
                top_k=4,
                halt_hidden=16,
                critic_hidden=24,
                latent_rank=16,
                diag_embed_dim=32,
                repo_mem_max_symbols=16,
                repo_mem_dim=32,
                v4_epochs=2,
                halt_epochs=5,
                router_epochs=5,
                critic_epochs=5,
                v5_epochs=2,
                verbose=False,
            )
            sc_c = ab.evaluate_suite_c_offline(
                head=head,
                t1_pairs=t1_pairs,
                t2_pairs=t2_pairs,
                checkpoints={"v4": Path(res["v4_safetensors"]), "v5": Path(res["v5_safetensors"])},
                device=torch.device("cpu"),
            )
            self.assertEqual(sc_c["n_pairs"], 6)
            for arm in ("stock_t1", "v1", "v4", "v5"):
                self.assertIn(arm, sc_c["arms"])
                self.assertEqual(sc_c["arms"][arm]["n_bugs"], 6)


if __name__ == "__main__":
    unittest.main()
