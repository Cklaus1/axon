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
        self.assertIn("repo_mem.sink_logit", tensors)
        self.assertEqual(tuple(tensors["repo_mem.sink_logit"].shape), (1,))
        self.assertEqual(tv5.verify_cere_v4_v5_tensors(tensors, expect_v5=True), [])

    def test_roi2_null_sink_repo_mem_exact_zero_out_of_repo_and_match_nonzero(self) -> None:
        """ROI #2: out-of-repo orthogonal query produces exact zero delta; matching query is non-zero & matches mirror."""
        torch.manual_seed(13)
        hc, hidden, dim = 4, 32, 16
        hc_dim = hc * hidden

        # Keys lie strictly in basis dims [0, 1]
        keys = torch.zeros(2, dim, dtype=torch.float32)
        keys[0, 0] = 1.0
        keys[1, 1] = 1.0
        vals = torch.zeros(2, dim, dtype=torch.float32)
        vals[0, 0] = 2.0
        vals[1, 1] = -2.0

        rm = tv5.RepoSymbolMemoryModule(keys=keys, vals=vals, hc=hc, hidden=hidden, cos_tau=0.25, sink_logit_init=1.5)
        with torch.no_grad():
            rm.norm.fill_(1.0)
            rm.q_proj.zero_()
            # Map hidden[0..dim-1] directly into q[0..dim-1]
            for i in range(dim):
                rm.q_proj[i, i] = 1.0
            rm.out_proj.zero_()
            rm.out_proj[:dim, :dim] = torch.eye(dim)
            rm.gate.fill_(0.25)

        # Query 0: out-of-repo (orthogonal to keys -> max_cos == 0.0 <= 0.25 -> rel_scale == 0.0 -> EXACT zero delta)
        x_orth = torch.zeros(1, hc_dim, dtype=torch.float32)
        for s in range(hc):
            x_orth[0, s * hidden + 4] = 3.0  # dim 4 orthogonal to keys (dims 0, 1)

        y_orth = rm(x_orth)
        self.assertTrue(torch.equal(y_orth, x_orth), "Out-of-repo query must produce bit-exact zero delta")

        # Query 1: in-repo match aligned with key[0] (max_cos == 1.0 > 0.25 -> rel_scale == 1.0 -> non-zero delta)
        x_match = torch.zeros(1, hc_dim, dtype=torch.float32)
        for s in range(hc):
            x_match[0, s * hidden + 0] = 3.0

        y_match = rm(x_match)
        delta_match = (y_match - x_match).abs().max().item()
        self.assertGreater(delta_match, 1e-3, "Matching in-repo query must produce non-zero delta")

        # Exact parity with `apply_checkpoint_forward_exact`
        exported = rm.export_flat_dict()
        self.assertIn("repo_mem.sink_logit", exported)
        self.assertAlmostEqual(float(exported["repo_mem.sink_logit"].item()), 1.5, places=5)
        states_pair = torch.stack([torch.cat([x_orth, x_match], dim=0)], dim=1)  # [2, 1, hc_dim]
        y_mirror = tv5.apply_checkpoint_forward_exact(
            states_pair, exported, diag_code=0, latent_steps=0, enable_v5=True, repo_mem_cos_tau=0.25, hc=hc
        )
        self.assertTrue(torch.allclose(y_mirror[0], x_orth[0], atol=1e-6))
        self.assertTrue(torch.allclose(y_mirror[1], y_match[0], atol=1e-5))

        # Sidecar bank export for CERE_LOOP_REPO_MEM_BANK
        with tempfile.TemporaryDirectory() as tmp:
            bank_path = Path(tmp) / "axon_repo_bank.safetensors"
            info = oracle.export_repo_mem_bank([_THIS_DIR], bank_path, max_symbols=32, dim=256)
            self.assertTrue(Path(info["bank_safetensors"]).is_file())
            self.assertTrue(Path(info["bank_json"]).is_file())
            bank_t = load_file(info["bank_safetensors"])
            self.assertEqual(set(bank_t.keys()), {"repo_mem.keys", "repo_mem.vals"})
            self.assertEqual(bank_t["repo_mem.keys"].dtype, torch.float32)
            self.assertEqual(bank_t["repo_mem.vals"].dtype, torch.float32)
            self.assertEqual(tuple(bank_t["repo_mem.keys"].shape), (info["num_symbols"], 256))
            bank_meta = json.loads(Path(info["bank_json"]).read_text(encoding="utf-8"))
            self.assertEqual(bank_meta["num_symbols"], info["num_symbols"])
            self.assertEqual(bank_meta["fingerprint"], info["fingerprint"])

    def test_roi3_shared_kv_and_roi4_multiturn_repair_training_paths(self) -> None:
        """ROI #3 & ROI #4: verify shared-KV calibration path and multi-turn repair DiagSteer training."""
        head, t2_recs, t1_recs = _make_synthetic_activations(
            n_pairs=8, n_direct=4, seq_len=8, hc=4, hidden=32, vocab_size=64, seed=31
        )
        # Build distinct shared-KV T=2 activations (including a novel pair_id absent from t1_recs)
        _, skv_recs, _ = _make_synthetic_activations(
            n_pairs=8, n_direct=2, seq_len=8, hc=4, hidden=32, vocab_size=64, seed=41
        )
        for r in skv_recs:
            r["pair_id"] = "skv_" + r["pair_id"]

        # Build multi-turn repair-turn activation pairs with explicit diag_codes
        repair_recs = []
        for idx, p in enumerate(p for p in t2_recs if p["kind"] == "dapo_pair"):
            dc = 1 + (idx % 6)
            repair_recs.append(
                {
                    "pair_id": f"rep_{idx}",
                    "kind": "repair_pair",
                    "diag_code": dc,
                    "diag_name": oracle.DIAG_CLASSES[dc],
                    "chosen": p["chosen"],
                    "rejected": p["rejected"],
                }
            )

        with tempfile.TemporaryDirectory() as tmp:
            out_v4 = Path(tmp) / "custom_v4"
            out_v5 = Path(tmp) / "custom_v5"
            res = tv5.train_v4_and_v5_from_activations(
                head=head,
                t2_recs=t2_recs,
                t1_recs=t1_recs,
                shared_kv_t2_recs=skv_recs,
                repair_recs=repair_recs,
                base_tensors={},
                base_meta={"version": 3, "arch": "qwen4_exp"},
                out_v4_dir=out_v4,
                out_v5_dir=out_v5,
                device=torch.device("cpu"),
                repo_roots=[_THIS_DIR],
                dapo_jsonl=None,
                core_len=4,
                num_experts=32,
                top_k=6,
                lock_top_k=2,
                halt_hidden=16,
                critic_hidden=24,
                latent_rank=16,
                diag_embed_dim=32,
                repo_mem_max_symbols=16,
                repo_mem_dim=32,
                v4_epochs=2,
                halt_epochs=8,
                router_epochs=15,
                critic_epochs=8,
                v5_epochs=2,
                repair_epochs=4,
                verbose=False,
            )

            self.assertTrue(res["v4_metrics"]["shared_kv_calibrated"])
            self.assertTrue(res["v5_metrics"]["shared_kv_calibrated"])
            self.assertGreater(res["v4_metrics"]["halting_4gear"]["n_tokens"], 0)
            self.assertTrue(res["v5_metrics"]["diag_oracle"]["trained_on_multiturn_repair"])
            self.assertEqual(res["v5_metrics"]["diag_oracle"]["n_repair_recs"], len(repair_recs))

            # Verify code_embed[0] remains bit-exact zero and full tensor contract passes
            t_v5 = load_file(res["v5_safetensors"])
            self.assertTrue(torch.equal(t_v5["diag_steer.code_embed"][0], torch.zeros(32)))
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

    def test_roi4_build_multiturn_repair_rows(self) -> None:
        """ROI #4: verify build_multiturn_repair_rows builds valid 2-turn conversations with diag codes."""
        sample_rows = [
            {
                "id": "dapo_syn_1",
                "prompt": "Write add(a, b) returning a + b.",
                "rejected": "```python\ndef add(a, b:\n    return a + b\n```",
                "chosen": "```python\ndef add(a, b):\n    return a + b\n```",
            },
            {
                "id": "dapo_syn_2",
                "prompt": "Return x / y safely.",
                "rejected": "```python\ndef div(x):\n    return x / 0\n```",
                "chosen": "```python\ndef div(x, y=1):\n    return x / y if y else 0\n```",
            },
        ]
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "dapo.jsonl"
            p.write_text("\n".join(json.dumps(r) for r in sample_rows) + "\n", encoding="utf-8")
            rep = oracle.build_multiturn_repair_rows(p, max_rows=10)
            self.assertEqual(len(rep), 2)
            self.assertEqual(rep[0]["diag_code"], 1)
            self.assertEqual(rep[0]["diag_name"], "syntax_err")
            self.assertEqual(rep[1]["diag_code"], 10)
            self.assertEqual(rep[1]["diag_name"], "zero_division")
            msgs = rep[0]["messages_chosen"]
            self.assertEqual([m["role"] for m in msgs], ["user", "assistant", "user", "assistant"])
            self.assertIn("[1:syntax_err]", msgs[2]["content"])
            self.assertEqual(msgs[3]["content"], sample_rows[0]["chosen"])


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
        self.assertEqual(res_v5["suite_a"]["initial_pass"], 1)
        self.assertEqual(res_v5["suite_a"]["all_pass"], 2)
        self.assertEqual(res_v5["suite_a"]["repaired"], 1)
        self.assertEqual(seen_diag_headers, ["1"])

    def test_roi4_truncation_continuation_prompt_and_suite_d_and_roi_presets(self) -> None:
        """ROI #1-#5: verify ROI presets, Suite D repo tasks execution, and diag=40 truncation retry prompt."""
        for preset in (
            "roi1_adaptive_silent",
            "roi2_repo_mem_nullsink",
            "roi3_shared_kv_distilled",
            "roi4_multiturn_diag",
            "roi5_top2_locked_moe",
            "roi_combo_winner",
        ):
            self.assertIn(preset, ab.ABLATION_ARM_PRESETS)

        # Verify all 3 Suite D repo symbol tasks execute cleanly with their reference solutions
        suite_d = ab.load_suite_d_tasks()
        self.assertEqual(len(suite_d), 3)
        for task in suite_d:
            ok, err = ab.run_python_tests_isolated(
                task["reference_solution"],
                task["visible_tests"] + "\n" + task["hidden_tests"],
            )
            self.assertTrue(ok, f"Suite D task {task['task_id']} failed: {err}")

        # Verify diag=40 truncation continuation prompt includes last 1000 chars of reasoning & skips re-explaining
        long_prefix = "OLD_PREFIX_MARKER " * 20
        tail_marker = "TAIL_CONTEXT_MARKER_999"
        long_reasoning = long_prefix + ("x" * 1050) + tail_marker
        trunc_msgs = ab.build_diag_repair_messages(
            system_prompt=ab.SUITE_A_SYSTEM_PROMPT,
            user_msg="Implement foo().",
            out={"content": "", "reasoning": long_reasoning, "finish_reason": "length"},
            diag_code=40,
            diag_name="truncation_incomplete",
            err_text="EMPTY_CONTENT",
        )
        self.assertEqual(len(trunc_msgs), 4)
        self.assertIn(tail_marker, trunc_msgs[2]["content"])
        self.assertNotIn("OLD_PREFIX_MARKER", trunc_msgs[2]["content"])
        self.assertIn("skip re-explaining", trunc_msgs[3]["content"])
        self.assertIn("```python", trunc_msgs[3]["content"])

        # Also verify extract_activations.prepare_multiturn_repair_pair exact final-turn slicing
        import extract_activations as ea

        class _MockTok:
            def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
                return [ord(c) for c in text]

            def decode(self, ids: list[int], skip_special_tokens: bool = False) -> str:
                return "".join(chr(i) for i in ids)

            def apply_chat_template(
                self,
                msgs: list[dict[str, str]],
                tokenize: bool = False,
                add_generation_prompt: bool = True,
                enable_thinking: bool = True,
            ) -> str:
                parts = []
                for m in msgs:
                    parts.append(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n")
                if add_generation_prompt:
                    parts.append("<|im_start|>assistant\n")
                return "".join(parts)

        mt_tok = _MockTok()
        msgs_mt, full_ids, st, en = ea.prepare_multiturn_repair_pair(
            mt_tok,
            user_turn_1="Write add(a,b).",
            assistant_turn_1="def add(a,b:\n  return a+b",
            user_turn_2="Compiler/test oracle diagnostic [1:syntax_err]: fix it.",
            final_response="def add(a,b):\n  return a+b",
            enable_thinking=True,
        )
        self.assertEqual(len(msgs_mt), 4)
        self.assertEqual(mt_tok.decode(full_ids[st:en]), "def add(a,b):\n  return a+b")

        # End-to-end mocked live run verifying diag=40 retry uses default max_tokens=3072 + Suite D reporting
        seen_repair_max_tokens: list[int] = []
        seen_diag_codes: list[str] = []
        t0 = suite_d[0]

        def mock_trunc_complete(
            *,
            port: int,
            messages: list[dict[str, str]],
            enable_thinking: bool,
            max_tokens: int,
            temperature: float = 0.0,
            extra_headers: dict[str, str] | None = None,
        ) -> dict[str, Any]:
            if not enable_thinking:
                return {"content": "ok", "reasoning": "", "finish_reason": "stop", "prompt_tokens": 5, "completion_tokens": 2, "wall_s": 0.01}
            if extra_headers and "X-Cere-Diag-Code" in extra_headers:
                seen_diag_codes.append(extra_headers["X-Cere-Diag-Code"])
                seen_repair_max_tokens.append(max_tokens)
                return {
                    "content": f"```python\n{t0['reference_solution']}\n```",
                    "reasoning": "Done.",
                    "finish_reason": "stop",
                    "prompt_tokens": 50,
                    "completion_tokens": 90,
                    "wall_s": 0.2,
                }
            return {
                "content": "",
                "reasoning": long_reasoning,
                "finish_reason": "length",
                "prompt_tokens": 50,
                "completion_tokens": 4096,
                "wall_s": 1.0,
            }

        res = ab.evaluate_live_arm(
            arm="roi4_multiturn_diag",
            port=18319,
            suite_a_tasks=[t0],
            suite_b_tasks=[{"id": "d1", "prompt": "hi"}],
            suite_d_tasks=[t0],
            enable_diag_repair=True,
            complete_fn=mock_trunc_complete,
            verbose=False,
        )
        self.assertEqual(res["suite_a"]["initial_pass"], 0)
        self.assertEqual(res["suite_a"]["all_pass"], 1)
        self.assertEqual(res["suite_a"]["repaired"], 1)
        self.assertIn("suite_d", res)
        self.assertEqual(res["suite_d"]["all_pass"], 1)
        self.assertEqual(seen_diag_codes, ["40", "40"])
        self.assertEqual(seen_repair_max_tokens, [3072, 3072])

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


class TestTwist1AndTwist3(unittest.TestCase):
    def test_twist1_cos_tau_045_defaults_and_presets(self) -> None:
        # 1. Default cos_tau = 0.45 in train_looped_coder_v5 & ablation_bench_v2_v5
        self.assertAlmostEqual(tv5.DEFAULT_REPO_MEM_COS_TAU, 0.45, places=6)
        self.assertAlmostEqual(ab.DEFAULT_REPO_MEM_COS_TAU, 0.45, places=6)
        keys = torch.eye(4, dtype=torch.float32)
        vals = torch.eye(4, dtype=torch.float32)
        rm = tv5.RepoSymbolMemoryModule(keys=keys, vals=vals, hc=4, hidden=16)
        self.assertAlmostEqual(rm.cos_tau, 0.45, places=6)
        args = tv5.build_arg_parser().parse_args(["--t2-acts", "/tmp/t2.pt", "--t1-acts", "/tmp/t1.pt"])
        self.assertAlmostEqual(args.repo_mem_cos_tau, 0.45, places=6)

        # 2. Verify all 3 Twist #1/#2 presets have exact env specs
        p_code_only = ab.ABLATION_ARM_PRESETS["twist2_code_only_silent"]["env"]
        self.assertEqual(p_code_only["CERE_LOOP_PASSES"], "2")
        self.assertEqual(p_code_only["CERE_LOOP_POLICY"], "think_mode")
        self.assertEqual(p_code_only["CERE_LOOP_LATENT_STEPS"], "1")
        self.assertEqual(p_code_only["CERE_LOOP_LATENT_CODE_ONLY"], "1")

        p_combo = ab.ABLATION_ARM_PRESETS["twist1_combo_tau45"]["env"]
        self.assertEqual(p_combo["CERE_LOOP_PASSES"], "2")
        self.assertEqual(p_combo["CERE_LOOP_POLICY"], "think_mode")
        self.assertEqual(p_combo["CERE_LOOP_LATENT_STEPS"], "1")
        self.assertEqual(p_combo["CERE_LOOP_DIAG_STEER"], "1")
        self.assertEqual(p_combo["CERE_LOOP_REPO_MEM"], "1")
        self.assertEqual(p_combo["CERE_LOOP_REPO_MEM_TAU"], "0.45")

        p_diag = ab.ABLATION_ARM_PRESETS["twist2_plus_diag_repair"]["env"]
        self.assertEqual(p_diag["CERE_LOOP_PASSES"], "2")
        self.assertEqual(p_diag["CERE_LOOP_POLICY"], "think_mode")
        self.assertEqual(p_diag["CERE_LOOP_LATENT_STEPS"], "1")
        self.assertEqual(p_diag["CERE_LOOP_LATENT_CODE_ONLY"], "1")
        self.assertEqual(p_diag["CERE_LOOP_DIAG_STEER"], "1")

    def test_twist1_fusen_router_task_mode_headers(self) -> None:
        forge_dir = _THIS_DIR.parent / "forge_inkling_eval"
        if str(forge_dir) not in sys.path:
            sys.path.insert(0, str(forge_dir))
        import fusen_router as fr

        # Direct -> gear 1, never sends diag code even if supplied
        self.assertEqual(
            fr.select_looped_v5_headers("direct", diag_code=7, in_repo=True),
            {"X-Cere-Loop-Gear": "1"},
        )
        # Standard -> gear 2 (+ optional diag code)
        self.assertEqual(
            fr.select_looped_v5_headers("standard", diag_code=None, in_repo=False),
            {"X-Cere-Loop-Gear": "2"},
        )
        self.assertEqual(
            fr.select_looped_v5_headers("standard", diag_code=3, in_repo=False),
            {"X-Cere-Loop-Gear": "2", "X-Cere-Diag-Code": "3"},
        )
        # Repair -> gear 2 + X-Cere-Diag-Code
        self.assertEqual(
            fr.select_looped_v5_headers("repair", diag_code=40, in_repo=False),
            {"X-Cere-Loop-Gear": "2", "X-Cere-Diag-Code": "40"},
        )
        # Hard single-shot -> gear 3 (default) or gear 2 (when hard_gear=2)
        self.assertEqual(
            fr.select_looped_v5_headers("hard_single_shot", diag_code=None, in_repo=False),
            {"X-Cere-Loop-Gear": "3"},
        )
        self.assertEqual(
            fr.select_looped_v5_headers("hard_single_shot", diag_code=None, in_repo=False, hard_gear=2),
            {"X-Cere-Loop-Gear": "2"},
        )
        # In-Repo -> gear 2
        self.assertEqual(
            fr.select_looped_v5_headers("in_repo", diag_code=None, in_repo=True),
            {"X-Cere-Loop-Gear": "2"},
        )
        # Out-of-range diag_code (0, 64) omitted cleanly
        self.assertEqual(
            fr.select_looped_v5_headers("repair", diag_code=0, in_repo=False),
            {"X-Cere-Loop-Gear": "2"},
        )
        self.assertEqual(
            fr.select_looped_v5_headers("repair", diag_code=64, in_repo=False),
            {"X-Cere-Loop-Gear": "2"},
        )

        # End-to-end FusenRouterEngine._execute_inference task-mode propagation
        with tempfile.TemporaryDirectory(prefix="fusen_v5_hdr_") as td:
            root = Path(td)
            router = fr.FusenRouterEngine(
                routing_log=root / "routing.jsonl",
                memo_db=root / "memo.sqlite",
            )
            router.qwen_tee_url = "http://127.0.0.1:18308"
            captured: list[dict[str, str]] = []

            def fake_fwd(url, payload, incoming_headers, extra_headers, timeout_s=180.0):
                captured.append(router._build_forward_headers(incoming_headers, extra_headers))
                resp = {
                    "id": "chatcmpl-v5",
                    "object": "chat.completion",
                    "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 10, "completion_tokens": 4},
                }
                return 200, "application/json", json.dumps(resp).encode("utf-8")

            router._forward_http = fake_fwd  # type: ignore[method-assign]
            router.select_target = lambda *a, **kw: {  # type: ignore[method-assign]
                "mode": "auto",
                "tier": "tier_2_qwen_local",
                "phase": "edit_refactor",
                "domain": "coding",
                "allow_cloud": True,
                "upstream": "loopgate_qwen",
                "upstream_model": "claude-qwen",
            }
            code, _, _, resp_hdrs = router._execute_inference(
                "openai",
                {"model": "fusen", "messages": [{"role": "user", "content": "Fix syntax error in parser.py"}]},
                {"X-Fusen-Task-Mode": "repair", "X-Cere-Diag-Code": "1"},
            )
            self.assertEqual(code, 200)
            self.assertEqual(captured[-1].get("X-Cere-Loop-Gear"), "2")
            self.assertEqual(captured[-1].get("X-Cere-Diag-Code"), "1")
            self.assertEqual(resp_hdrs.get("X-Fusen-Loop-Gear"), "2")
            self.assertEqual(resp_hdrs.get("X-Fusen-Diag-Code"), "1")

    def test_twist3_e2e_7stage_rsi_dry_run_gate_and_mock_promotion(self) -> None:
        import rsi_looped_nightly as rsi

        # 1. Gate unit tests
        ok, reasons = rsi.evaluate_v5_e2e_promotion_gate(
            wrong_acc=0, direct_parity=1.0, suite_c_acc=0.6939, suite_a_pass=0.70
        )
        self.assertTrue(ok, f"Expected gate pass at exact boundary, got {reasons}")
        self.assertEqual(reasons, [])

        for bad_kw, tag in (
            ({"wrong_acc": 1, "direct_parity": 1.0, "suite_c_acc": 0.75, "suite_a_pass": 0.80}, "wrong_acc_nonzero"),
            ({"wrong_acc": 0, "direct_parity": 0.90, "suite_c_acc": 0.75, "suite_a_pass": 0.80}, "direct_parity_below_floor"),
            ({"wrong_acc": 0, "direct_parity": 1.0, "suite_c_acc": 0.65, "suite_a_pass": 0.80}, "suite_c_acc_below_floor"),
            ({"wrong_acc": 0, "direct_parity": 1.0, "suite_c_acc": 0.75, "suite_a_pass": 0.60}, "suite_a_pass_below_floor"),
        ):
            ok_bad, r_bad = rsi.evaluate_v5_e2e_promotion_gate(**bad_kw)
            self.assertFalse(ok_bad)
            self.assertTrue(any(tag in r for r in r_bad), f"Expected {tag} in {r_bad}")

        # 2. Dry-run DAG & gate thresholds check (no GPU, no mutations)
        with tempfile.TemporaryDirectory(prefix="rsi_e2e_") as td:
            root = Path(td)
            plan = rsi.run_e2e_v5_rsi_pipeline(
                intake_dir=root / "intake",
                tee_traj_path=root / "tee.jsonl",
                compilebench_dir=root / "cb",
                harnessbench_dir=root / "hb",
                benchmarks_dir=root / "bm",
                mined_out=root / "mined.jsonl",
                t2_acts=root / "acts_t2.pt",
                t1_acts=root / "acts_t1.pt",
                repair_jsonl=root / "repair.jsonl",
                repair_acts=root / "acts_repair.pt",
                repo_roots=(_THIS_DIR,),
                repo_bank_out=root / "axon_repo_mem_bank.safetensors",
                out_v4_dir=root / "v4_cand",
                out_v5_dir=root / "v5_cand",
                eval_dir=root / "eval",
                active_dir=root / "active",
                releases_dir=root / "releases",
                ledger_path=root / "ledger.jsonl",
                state_path=root / "state.json",
                dry_run=True,
            )
            self.assertEqual(plan["status"], "dry_run_plan")
            self.assertFalse(plan["gpu_touched"])
            self.assertFalse(plan["promoted"])
            self.assertEqual(len(plan["dag"]), 7)
            self.assertEqual([s["stage"] for s in plan["dag"]], [1, 2, 3, 4, 5, 6, 7])
            self.assertEqual(plan["gate_thresholds"]["wrong_acc"], 0)
            self.assertAlmostEqual(plan["gate_thresholds"]["direct_parity"], 1.0)
            self.assertAlmostEqual(plan["gate_thresholds"]["suite_c_acc_min"], 0.6939)
            self.assertAlmostEqual(plan["gate_thresholds"]["suite_a_pass_min"], 0.70)

            s2_cmds = plan["dag"][1]["commands"]
            self.assertTrue(any("build-repair" in c for c in s2_cmds))
            self.assertTrue(any("index" in c and "--out-bank" in c for c in s2_cmds))
            s3_cmd = plan["dag"][2]["commands"][0]
            self.assertIn("--mode", s3_cmd)
            self.assertIn("repair_turns", s3_cmd)
            s4_cmd = plan["dag"][3]["commands"][0]
            self.assertIn("--repair-acts", s4_cmd)
            self.assertIn("--repo-mem-cos-tau", s4_cmd)
            self.assertIn("0.45", s4_cmd)
            self.assertFalse((root / "ledger.jsonl").exists())

            # 3. Mocked end-to-end live run verifying atomic promotion + rollback pointer
            active_dir = root / "active"
            releases_dir = root / "releases"
            incumbent_dir = releases_dir / "incumbent-v4"
            incumbent_dir.mkdir(parents=True, exist_ok=True)
            inc_ckpt = incumbent_dir / "ckpt.safetensors"
            inc_ckpt.write_bytes(b"INCUMBENT_CKPT")
            active_dir.mkdir(parents=True, exist_ok=True)
            os.symlink(str(inc_ckpt), str(active_dir / "ckpt.safetensors"))

            v5_cand_dir = root / "v5_cand"
            executed_cmds: list[list[str]] = []

            def fake_cmd(cmd: list[str]) -> dict[str, Any]:
                executed_cmds.append(list(cmd))
                if any("train_looped_coder_v5.py" in tok for tok in cmd):
                    v5_cand_dir.mkdir(parents=True, exist_ok=True)
                    (v5_cand_dir / "ckpt_coder_v5.safetensors").write_bytes(b"NEW_V5_CKPT")
                    (v5_cand_dir / "ckpt_coder_v5.json").write_text('{"version": 5}\n', encoding="utf-8")
                return {"cmd": cmd, "returncode": 0, "stdout": "{}", "stderr": "", "wall_ms": 1.0}

            res = rsi.run_e2e_v5_rsi_pipeline(
                intake_dir=root / "intake",
                tee_traj_path=root / "tee.jsonl",
                compilebench_dir=root / "cb",
                harnessbench_dir=root / "hb",
                benchmarks_dir=root / "bm",
                mined_out=root / "mined.jsonl",
                t2_acts=root / "acts_t2.pt",
                t1_acts=root / "acts_t1.pt",
                repair_jsonl=root / "repair.jsonl",
                repair_acts=root / "acts_repair.pt",
                repo_roots=(_THIS_DIR,),
                repo_bank_out=root / "axon_repo_mem_bank.safetensors",
                out_v4_dir=root / "v4_cand",
                out_v5_dir=v5_cand_dir,
                eval_dir=root / "eval",
                active_dir=active_dir,
                releases_dir=releases_dir,
                ledger_path=root / "ledger.jsonl",
                state_path=root / "state.json",
                eval_metrics={
                    "wrong_acc": 0,
                    "direct_parity": 1.0,
                    "suite_c_acc": 0.7347,
                    "suite_a_pass": 0.80,
                    "suite_d_pass": 1.0,
                },
                dry_run=False,
                cmd_fn=fake_cmd,
            )
            self.assertEqual(res["status"], "promoted")
            self.assertTrue(res["gate_passed"])
            self.assertTrue(res["promoted"])
            self.assertEqual(len(executed_cmds), 6)  # 2 (S2) + 1 (S3) + 1 (S4) + 2 (S5)
            self.assertTrue((active_dir / "ckpt.safetensors").is_symlink())
            self.assertTrue((active_dir / "prev_ckpt.safetensors").is_symlink())
            self.assertEqual((active_dir / "ckpt.safetensors").read_bytes(), b"NEW_V5_CKPT")
            self.assertEqual(os.readlink(active_dir / "prev_ckpt.safetensors"), str(inc_ckpt))
            self.assertTrue((root / "ledger.jsonl").is_file())

    def test_lever5_compiler_curriculum_opt_and_repair_ingestion_guards(self) -> None:
        """Lever #5: verify opt DAPO + multiturn repair curriculum ingestion, WrongAcc==0 guard, and dedup."""
        import rsi_looped_nightly as rsi

        with tempfile.TemporaryDirectory(prefix="rsi_lever5_") as td:
            root = Path(td)
            intake_dir = root / "intake"
            intake_dir.mkdir(parents=True, exist_ok=True)
            cc_dir = root / "compiler_curriculum"
            cc_dir.mkdir(parents=True, exist_ok=True)

            # 1. compiler_curriculum_opt_dapo.jsonl: 2 unique valid rows, 1 dup by task_fingerprint,
            #    1 dup by prompt, 1 poisoned wrong_acc=2, 1 poisoned wrong_accepted=True
            opt_path = cc_dir / "compiler_curriculum_opt_dapo.jsonl"
            opt_rows = [
                {
                    "pair_id": "cc_opt_1",
                    "task_fingerprint": "fp_opt_001",
                    "source": "compiler_curriculum:opt:sliding_window",
                    "bucket": "compiler_curriculum_opt:sliding_window",
                    "prompt": "Optimize range_sum_v1(arr, queries) from O(Q*N) to O(N+Q) with WrongAcc == 0.",
                    "chosen": "def range_sum_v1(arr, qs):\n    p=[0]\n    for x in arr: p.append(p[-1]+x)\n    return [p[r]-p[l] for l,r in qs]",
                    "rejected": "def range_sum_v1(arr, qs):\n    return [sum(arr[l:r]) for l,r in qs]",
                    "wrong_acc": 0,
                    "wrong_accepted": False,
                    "verified": True,
                    "speedup_ratio": 4.2,
                },
                # Duplicate task_fingerprint -> must be stripped
                {
                    "pair_id": "cc_opt_1_dup_fp",
                    "task_fingerprint": "fp_opt_001",
                    "source": "compiler_curriculum:opt:sliding_window",
                    "prompt": "Different wording but same task_fingerprint for range_sum_v1(arr, queries).",
                    "chosen": "def range_sum_v1_alt(arr, qs):\n    p=[0]\n    for x in arr: p.append(p[-1]+x)\n    return [p[r]-p[l] for l,r in qs]",
                    "rejected": "def range_sum_v1_alt(arr, qs):\n    return [sum(arr[l:r]) for l,r in qs]",
                    "wrong_acc": 0,
                    "wrong_accepted": False,
                    "verified": True,
                },
                # Duplicate prompt+chosen with different fingerprint -> must be stripped
                {
                    "pair_id": "cc_opt_1_dup_prompt",
                    "task_fingerprint": "fp_opt_001_other",
                    "source": "compiler_curriculum:opt:sliding_window",
                    "prompt": "Optimize range_sum_v1(arr, queries) from O(Q*N) to O(N+Q) with WrongAcc == 0.",
                    "chosen": "def range_sum_v1(arr, qs):\n    p=[0]\n    for x in arr: p.append(p[-1]+x)\n    return [p[r]-p[l] for l,r in qs]",
                    "rejected": "def range_sum_v1(arr, qs):\n    return [sum(arr[l:r]) for l,r in qs]",
                    "wrong_acc": 0,
                    "wrong_accepted": False,
                    "verified": True,
                },
                # Poisoned wrong_acc != 0 -> MUST BE REJECTED
                {
                    "pair_id": "cc_opt_poison_wa",
                    "task_fingerprint": "fp_opt_poison_1",
                    "prompt": "Optimize poisoned_kernel_wa(arr) for maximum speed.",
                    "chosen": "def poisoned_kernel_wa(arr):\n    return 42  # WRONG",
                    "rejected": "def poisoned_kernel_wa(arr):\n    return sum(arr)",
                    "wrong_acc": 2,
                    "wrong_accepted": False,
                    "verified": True,
                },
                # Poisoned wrong_accepted=True -> MUST BE REJECTED
                {
                    "pair_id": "cc_opt_poison_flag",
                    "task_fingerprint": "fp_opt_poison_2",
                    "prompt": "Optimize poisoned_kernel_flag(arr) for maximum speed.",
                    "chosen": "def poisoned_kernel_flag(arr):\n    return 0  # WRONG",
                    "rejected": "def poisoned_kernel_flag(arr):\n    return sum(arr)",
                    "wrong_acc": 0,
                    "wrong_accepted": True,
                    "verified": True,
                },
                # Second distinct valid curriculum row
                {
                    "pair_id": "cc_opt_2",
                    "task_fingerprint": "fp_opt_002",
                    "source": "compiler_curriculum:opt:branchless",
                    "prompt": "Optimize clamp_sum_v2(xs) with branchless clamping and WrongAcc == 0.",
                    "chosen": "def clamp_sum_v2(xs):\n    return sum(-10 if x < -10 else (10 if x > 10 else x) for x in xs)",
                    "rejected": "def clamp_sum_v2(xs):\n    t=0\n    for x in xs:\n        t+=max(-10,min(10,x))\n    return t",
                    "wrong_acc": 0,
                    "wrong_accepted": False,
                    "verified": True,
                },
            ]
            opt_path.write_text("\n".join(json.dumps(r) for r in opt_rows) + "\n", encoding="utf-8")

            pairs, summary = rsi.mine_coding_failure_recoveries(
                intake_dir=intake_dir,
                tee_traj_path=root / "tee.jsonl",
                compilebench_dir=root / "cb",
                harnessbench_dir=root / "hb",
                benchmarks_dir=root / "bm",
            )
            self.assertEqual(summary["sources"]["compiler_curriculum_opt"], 2)
            self.assertEqual(len(pairs), 2)
            fps = {p["task_fingerprint"] for p in pairs}
            self.assertEqual(fps, {"fp_opt_001", "fp_opt_002"})
            self.assertTrue(all(p["wrong_acc"] == 0 and not p["wrong_accepted"] for p in pairs))

            # 2. compiler_curriculum_repair_multiturn.jsonl merger into multiturn_repair_rsi.jsonl
            existing_repair = root / "multiturn_repair_rsi.jsonl"
            base_msg_c = [
                {"role": "user", "content": "Fix existing_fn(x) off-by-one bug."},
                {"role": "assistant", "content": "def existing_fn(x): return x[len(x)]"},
                {"role": "user", "content": "Compiler/test oracle diagnostic [6:index_oob]: IndexError"},
                {"role": "assistant", "content": "def existing_fn(x): return x[-1] if x else 0"},
            ]
            base_msg_r = list(base_msg_c[:-1]) + [{"role": "assistant", "content": "def existing_fn(x): return x[len(x)]"}]
            existing_repair.write_text(
                json.dumps({
                    "id": "existing_1",
                    "diag_code": 6,
                    "diag_name": "index_oob",
                    "task_fingerprint": "fp_rep_existing",
                    "prompt": "Fix existing_fn(x) off-by-one bug.",
                    "rejected": "def existing_fn(x): return x[len(x)]",
                    "chosen": "def existing_fn(x): return x[-1] if x else 0",
                    "messages_chosen": base_msg_c,
                    "messages_rejected": base_msg_r,
                    "wrong_acc": 0,
                }) + "\n",
                encoding="utf-8",
            )

            curr_repair_path = cc_dir / "compiler_curriculum_repair_multiturn.jsonl"
            c_msg_ok = [
                {"role": "user", "content": "Write ax_clamp_sum(xs) in Axon."},
                {"role": "assistant", "content": "fn ax_clamp_sum(xs: &[i64]) -> i64 { bad_sym }"},
                {"role": "user", "content": "Compiler/test oracle diagnostic [3:undefined_sym]: E0001"},
                {"role": "assistant", "content": "fn ax_clamp_sum(xs: &[i64]) -> i64 { 0 }"},
            ]
            c_msg_rej = list(c_msg_ok[:-1]) + [{"role": "assistant", "content": "fn ax_clamp_sum(xs: &[i64]) -> i64 { bad_sym }"}]
            curr_repair_rows = [
                # Valid curriculum repair row
                {
                    "id": "cc_rep_ok",
                    "task_fingerprint": "fp_rep_cc_001",
                    "diag_code": 3,
                    "diag_name": "undefined_sym",
                    "prompt": "Write ax_clamp_sum(xs) in Axon.",
                    "rejected": "fn ax_clamp_sum(xs: &[i64]) -> i64 { bad_sym }",
                    "chosen": "fn ax_clamp_sum(xs: &[i64]) -> i64 { 0 }",
                    "messages_chosen": c_msg_ok,
                    "messages_rejected": c_msg_rej,
                    "wrong_acc": 0,
                    "wrong_accepted": False,
                    "verified": True,
                },
                # Duplicate of existing row by task_fingerprint -> stripped
                {
                    "id": "cc_rep_dup_existing",
                    "task_fingerprint": "fp_rep_existing",
                    "diag_code": 6,
                    "diag_name": "index_oob",
                    "prompt": "Fix existing_fn(x) off-by-one bug.",
                    "rejected": "def existing_fn(x): return x[len(x)]",
                    "chosen": "def existing_fn(x): return x[-1] if x else 0",
                    "messages_chosen": base_msg_c,
                    "messages_rejected": base_msg_r,
                    "wrong_acc": 0,
                    "verified": True,
                },
                # Duplicate of curriculum row -> stripped
                {
                    "id": "cc_rep_dup_self",
                    "task_fingerprint": "fp_rep_cc_001",
                    "diag_code": 3,
                    "diag_name": "undefined_sym",
                    "prompt": "Write ax_clamp_sum(xs) in Axon.",
                    "rejected": "fn ax_clamp_sum(xs: &[i64]) -> i64 { bad_sym }",
                    "chosen": "fn ax_clamp_sum(xs: &[i64]) -> i64 { 0 }",
                    "messages_chosen": c_msg_ok,
                    "messages_rejected": c_msg_rej,
                    "wrong_acc": 0,
                    "verified": True,
                },
                # Poisoned wrong_acc != 0 -> REJECTED
                {
                    "id": "cc_rep_poison",
                    "task_fingerprint": "fp_rep_poison",
                    "diag_code": 2,
                    "diag_name": "type_mismatch",
                    "prompt": "Write poisoned_repair(x).",
                    "rejected": "def poisoned_repair(x): return 'a' + 1",
                    "chosen": "def poisoned_repair(x): return -999",
                    "messages_chosen": [
                        {"role": "user", "content": "Write poisoned_repair(x)."},
                        {"role": "assistant", "content": "def poisoned_repair(x): return 'a' + 1"},
                        {"role": "user", "content": "diag [2:type_mismatch]"},
                        {"role": "assistant", "content": "def poisoned_repair(x): return -999"},
                    ],
                    "messages_rejected": [
                        {"role": "user", "content": "Write poisoned_repair(x)."},
                        {"role": "assistant", "content": "def poisoned_repair(x): return 'a' + 1"},
                        {"role": "user", "content": "diag [2:type_mismatch]"},
                        {"role": "assistant", "content": "def poisoned_repair(x): return 'a' + 1"},
                    ],
                    "wrong_acc": 1,
                    "wrong_accepted": False,
                    "verified": True,
                },
            ]
            curr_repair_path.write_text("\n".join(json.dumps(r) for r in curr_repair_rows) + "\n", encoding="utf-8")

            m_stats = rsi.merge_multiturn_repair_curriculum(existing_repair, curr_repair_path)
            self.assertEqual(m_stats["existing_kept"], 1)
            self.assertEqual(m_stats["curriculum_ingested"], 1)
            self.assertEqual(m_stats["rejected_poisoned"], 1)
            self.assertEqual(m_stats["duplicates_stripped"], 2)
            self.assertEqual(m_stats["total_merged"], 2)

            merged_rows = [json.loads(ln) for ln in existing_repair.read_text(encoding="utf-8").splitlines() if ln.strip()]
            self.assertEqual(len(merged_rows), 2)
            by_fp = {r["task_fingerprint"]: r for r in merged_rows}
            self.assertIn("fp_rep_existing", by_fp)
            self.assertIn("fp_rep_cc_001", by_fp)
            self.assertNotIn("fp_rep_poison", by_fp)
            cc_row = by_fp["fp_rep_cc_001"]
            self.assertEqual(cc_row["diag_code"], 3)
            self.assertEqual(cc_row["wrong_acc"], 0)
            self.assertEqual(len(cc_row["messages_chosen"]), 4)
            self.assertEqual(len(cc_row["messages_rejected"]), 4)

            # 3. End-to-end pipeline Stage 2 automatically merges curriculum_repair into repair_jsonl
            e2e_repair_out = root / "e2e_multiturn_repair_rsi.jsonl"
            v5_cand_dir = root / "v5_cand"

            def fake_cmd(cmd: list[str]) -> dict[str, Any]:
                if any("train_looped_coder_v5.py" in tok for tok in cmd):
                    v5_cand_dir.mkdir(parents=True, exist_ok=True)
                    (v5_cand_dir / "ckpt_coder_v5.safetensors").write_bytes(b"V5_WITH_CURRICULUM")
                    (v5_cand_dir / "ckpt_coder_v5.json").write_text('{"version": 5}\n', encoding="utf-8")
                return {"cmd": cmd, "returncode": 0, "stdout": "{}", "stderr": "", "wall_ms": 1.0}

            e2e_res = rsi.run_e2e_v5_rsi_pipeline(
                intake_dir=intake_dir,
                tee_traj_path=root / "tee.jsonl",
                compilebench_dir=root / "cb",
                harnessbench_dir=root / "hb",
                benchmarks_dir=root / "bm",
                mined_out=root / "mined.jsonl",
                t2_acts=root / "acts_t2.pt",
                t1_acts=root / "acts_t1.pt",
                repair_jsonl=e2e_repair_out,
                repair_acts=root / "acts_repair.pt",
                repo_roots=(_THIS_DIR,),
                repo_bank_out=root / "bank.safetensors",
                out_v4_dir=root / "v4_cand",
                out_v5_dir=v5_cand_dir,
                eval_dir=root / "eval",
                active_dir=root / "active",
                releases_dir=root / "releases",
                ledger_path=root / "ledger.jsonl",
                state_path=root / "state.json",
                eval_metrics={"wrong_acc": 0, "direct_parity": 1.0, "suite_c_acc": 0.72, "suite_a_pass": 0.80},
                dry_run=False,
                cmd_fn=fake_cmd,
            )
            self.assertEqual(e2e_res["mining"]["sources"]["compiler_curriculum_opt"], 2)
            self.assertIsNotNone(e2e_res["curriculum_repair_merge"])
            self.assertEqual(e2e_res["curriculum_repair_merge"]["curriculum_ingested"], 2)
            self.assertEqual(e2e_res["curriculum_repair_merge"]["rejected_poisoned"], 1)
            self.assertTrue(e2e_repair_out.is_file())

    def test_agy_frontier_dapo_and_repair_ingestion_and_guards(self) -> None:
        """Verify BOTH AGY frontier feeds are ingested cleanly while wrong_acc != 0 & heldout rows are rejected."""
        import rsi_looped_nightly as rsi

        with tempfile.TemporaryDirectory(prefix="rsi_agy_frontier_") as td:
            root = Path(td)
            intake_dir = root / "intake"
            intake_dir.mkdir(parents=True, exist_ok=True)
            agy_dir = root / "agy_frontier"
            agy_dir.mkdir(parents=True, exist_ok=True)

            # 1. agy_frontier_dapo_pairs.jsonl:
            #    2 unique valid rows, 1 dup by task_fingerprint, 1 wrong_acc=1, 1 wrong_accepted=True,
            #    1 split=="heldout", 1 frozen benchmark ID ("hard_pratt_precedence_ast")
            dapo_path = agy_dir / "agy_frontier_dapo_pairs.jsonl"
            dapo_rows = [
                {
                    "schema": "axon.agy_frontier.dapo_pair/1",
                    "pair_id": "agy_dapo_ok_1",
                    "task_fingerprint": "fp_agy_dapo_001",
                    "record_fingerprint": "rfp_agy_dapo_001",
                    "prompt": "Fix Rust E0308 mismatched types in fn_value_type and pass cargo test.",
                    "chosen": "Edit `src/typeck.rs`:\n--- before\nlet x: i32 = val;\n+++ after\nlet x: i64 = val as i64;",
                    "rejected": "let x: i32 = val;",
                    "diag_code": 2,
                    "diag_name": "type_mismatch",
                    "reward_margin": 1.25,
                    "source": "agy_frontier_transcript",
                    "wrong_acc": 0,
                    "wrong_accepted": False,
                    "verified": True,
                    "split": "train",
                },
                # Duplicate record_fingerprint -> stripped
                {
                    "schema": "axon.agy_frontier.dapo_pair/1",
                    "pair_id": "agy_dapo_ok_1_dup",
                    "task_fingerprint": "fp_agy_dapo_001",
                    "record_fingerprint": "rfp_agy_dapo_001",
                    "prompt": "Duplicate wording of Rust E0308 mismatched types repair.",
                    "chosen": "Edit `src/typeck.rs`:\n--- before\nlet x: i32 = val;\n+++ after\nlet x: i64 = val as i64;",
                    "rejected": "let x: i32 = val;",
                    "diag_code": 2,
                    "source": "agy_frontier_transcript",
                    "wrong_acc": 0,
                    "verified": True,
                    "split": "train",
                },
                # Poisoned wrong_acc != 0 -> REJECTED
                {
                    "schema": "axon.agy_frontier.dapo_pair/1",
                    "pair_id": "agy_dapo_poison_wa",
                    "task_fingerprint": "fp_agy_poison_1",
                    "record_fingerprint": "rfp_agy_poison_1",
                    "prompt": "Fix parser bug in alpha_parser.py and pass pytest.",
                    "chosen": "def parse(s): return 0  # bogus",
                    "rejected": "def parse(s): return broken()",
                    "diag_code": 3,
                    "source": "agy_frontier_transcript",
                    "wrong_acc": 1,
                    "wrong_accepted": False,
                    "verified": True,
                    "split": "train",
                },
                # Poisoned wrong_accepted=True -> REJECTED
                {
                    "schema": "axon.agy_frontier.dapo_pair/1",
                    "pair_id": "agy_dapo_poison_flag",
                    "task_fingerprint": "fp_agy_poison_2",
                    "record_fingerprint": "rfp_agy_poison_2",
                    "prompt": "Fix scheduler bug in beta_sched.py and pass unittest.",
                    "chosen": "def sched(): return True",
                    "rejected": "def sched(): return None",
                    "diag_code": 7,
                    "source": "agy_frontier_transcript",
                    "wrong_acc": 0,
                    "wrong_accepted": True,
                    "verified": True,
                    "split": "train",
                },
                # Heldout split=="heldout" -> REJECTED
                {
                    "schema": "axon.agy_frontier.dapo_pair/1",
                    "pair_id": "agy_dapo_heldout_split",
                    "task_fingerprint": "fp_agy_heldout_1",
                    "record_fingerprint": "rfp_agy_heldout_1",
                    "prompt": "Fix heldout evaluation benchmark task cleanly.",
                    "chosen": "def solve(): return 1",
                    "rejected": "def solve(): return 0",
                    "diag_code": 7,
                    "source": "agy_frontier_transcript",
                    "wrong_acc": 0,
                    "verified": True,
                    "split": "heldout",
                },
                # Heldout frozen task ID -> REJECTED
                {
                    "schema": "axon.agy_frontier.dapo_pair/1",
                    "pair_id": "agy_dapo_heldout_id",
                    "task_fingerprint": "fp_agy_heldout_2",
                    "record_fingerprint": "rfp_agy_heldout_2",
                    "prompt": "Solve hard_pratt_precedence_ast with full unary/binary precedence.",
                    "chosen": "def pratt(s): return ('lit', 1)",
                    "rejected": "def pratt(s): return None",
                    "diag_code": 7,
                    "source": "agy_frontier_transcript",
                    "wrong_acc": 0,
                    "verified": True,
                    "split": "train",
                },
                # Second distinct valid row
                {
                    "schema": "axon.agy_frontier.dapo_pair/1",
                    "pair_id": "agy_dapo_ok_2",
                    "task_fingerprint": "fp_agy_dapo_002",
                    "record_fingerprint": "rfp_agy_dapo_002",
                    "prompt": "Fix Python KeyError in router_cache.py lookup and pass unittest.",
                    "chosen": "Edit `router_cache.py`:\n--- before\nreturn cache[k]\n+++ after\nreturn cache.get(k, default_val)",
                    "rejected": "return cache[k]",
                    "diag_code": 8,
                    "diag_name": "key_error",
                    "reward_margin": 1.25,
                    "source": "agy_frontier_transcript",
                    "wrong_acc": 0,
                    "wrong_accepted": False,
                    "verified": True,
                    "split": "train",
                },
            ]
            dapo_path.write_text("\n".join(json.dumps(r) for r in dapo_rows) + "\n", encoding="utf-8")

            pairs, summary = rsi.mine_coding_failure_recoveries(
                intake_dir=intake_dir,
                tee_traj_path=root / "tee.jsonl",
                compilebench_dir=root / "cb",
                harnessbench_dir=root / "hb",
                benchmarks_dir=root / "bm",
            )
            self.assertEqual(summary["sources"]["agy_frontier"], 2)
            self.assertEqual(len(pairs), 2)
            fps = {p["task_fingerprint"] for p in pairs}
            self.assertEqual(fps, {"rfp_agy_dapo_001", "rfp_agy_dapo_002"})
            self.assertTrue(all(p["wrong_acc"] == 0 and not p["wrong_accepted"] for p in pairs))

            # 2. agy_frontier_repair_pairs.jsonl merged into multiturn_repair_rsi.jsonl
            repair_out = root / "multiturn_repair_rsi.jsonl"
            agy_repair_path = agy_dir / "agy_frontier_repair_pairs.jsonl"

            def _mk_repair(pid: str, rfp: str, prompt: str, dc: int, dn: str, *, wa: int = 0, split: str = "train") -> dict[str, Any]:
                rej = f"bad_code_for_{pid}()"
                cho = f"fixed_code_for_{pid}()  # verified exit 0"
                m_c = [
                    {"role": "user", "content": prompt},
                    {"role": "assistant", "content": rej},
                    {"role": "user", "content": f"Compiler/test oracle diagnostic [{dc}:{dn}]"},
                    {"role": "assistant", "content": cho},
                ]
                m_r = list(m_c[:-1]) + [{"role": "assistant", "content": rej}]
                return {
                    "schema": "axon.agy_frontier.repair_multiturn/1",
                    "id": pid,
                    "pair_id": pid,
                    "task_fingerprint": f"t_{rfp}",
                    "record_fingerprint": rfp,
                    "diag_code": dc,
                    "diag_name": dn,
                    "prompt": prompt,
                    "failed_attempt": rej,
                    "winning_fix": cho,
                    "stderr_excerpt": f"error [{dn}]",
                    "verify_cmd": "cargo test",
                    "messages_chosen": m_c,
                    "messages_rejected": m_r,
                    "wrong_acc": wa,
                    "wrong_accepted": False,
                    "verified": True,
                    "split": split,
                }

            repair_rows = [
                _mk_repair("agy_rep_1", "rfp_rep_1", "Fix borrow checker E0382 in ring_buf.rs.", 4, "borrow_err"),
                _mk_repair("agy_rep_1_dup", "rfp_rep_1", "Fix borrow checker E0382 in ring_buf.rs.", 4, "borrow_err"),
                _mk_repair("agy_rep_poison", "rfp_rep_poison", "Fix poisoned task in bad.rs.", 2, "type_mismatch", wa=2),
                _mk_repair("agy_rep_heldout_split", "rfp_rep_ho1", "Fix heldout split task.", 7, "assertion_fail", split="heldout"),
                _mk_repair("agy_rep_heldout_id", "rfp_rep_ho2", "Fix synth_lru_ttl_cache edge case.", 7, "assertion_fail"),
                _mk_repair("agy_rep_2", "rfp_rep_2", "Fix NameError in tokenizer_util.py.", 3, "undefined_sym"),
            ]
            agy_repair_path.write_text("\n".join(json.dumps(r) for r in repair_rows) + "\n", encoding="utf-8")

            m_stats = rsi.merge_multiturn_repair_curriculum(
                repair_out,
                root / "compiler_curriculum" / "compiler_curriculum_repair_multiturn.jsonl",
                agy_repair_path=agy_repair_path,
            )
            self.assertEqual(m_stats["agy_frontier_ingested"], 2)
            self.assertEqual(m_stats["rejected_poisoned"], 1)
            self.assertEqual(m_stats["rejected_heldout"], 2)
            self.assertEqual(m_stats["duplicates_stripped"], 1)
            self.assertEqual(m_stats["total_merged"], 2)

            merged = [json.loads(ln) for ln in repair_out.read_text(encoding="utf-8").splitlines() if ln.strip()]
            self.assertEqual({r["task_fingerprint"] for r in merged}, {"rfp_rep_1", "rfp_rep_2"})
            self.assertTrue(all(r["wrong_acc"] == 0 and r["split"] == "train" for r in merged))

            # 3. Verify run_nightly_cycle automatically ingests both AGY frontier feeds
            cycle_res = rsi.run_nightly_cycle(
                intake_dir=intake_dir,
                tee_traj_path=root / "tee.jsonl",
                compilebench_dir=root / "cb",
                harnessbench_dir=root / "hb",
                benchmarks_dir=root / "bm",
                repair_jsonl=root / "nightly_repair.jsonl",
                active_dir=root / "active",
                releases_dir=root / "releases",
                ledger_path=root / "ledger.jsonl",
                state_path=root / "state.json",
                mined_out=root / "mined.jsonl",
                dry_run=False,
            )
            self.assertEqual(cycle_res["mining"]["sources"]["agy_frontier"], 2)
            self.assertIsNotNone(cycle_res["curriculum_repair_merge"])
            self.assertEqual(cycle_res["curriculum_repair_merge"]["agy_frontier_ingested"], 2)


if __name__ == "__main__":
    unittest.main()
