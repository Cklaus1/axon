#!/usr/bin/env python3
"""Comprehensive pure-CPU unit tests for Pillars 1, 3, and 4 (Coder-v3, Nightly Looped RSI, 3-Gear Router).

Zero CUDA / GPU operations: enforces CPU tensors only and runs isolated subprocesses
with `CUDA_VISIBLE_DEVICES=""`.
"""

from __future__ import annotations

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

import v3_rollout_and_compress as p1_rc
import train_looped_coder_v3 as p1_tr
import rsi_looped_nightly as p3_rsi
import loopgate_rsi_runner as rsi_runner
import fusen_router as p4_router


# ===========================================================================
# Pillar 1 Tests — Rollout Verification, Latent-Thought Compression & GRPO/DAPO
# ===========================================================================


class TestPillar1RolloutAndCompress(unittest.TestCase):
    def test_synthetic_tasks_reference_solutions_pass_isolated(self) -> None:
        """Every built-in synthetic systems/algorithms task must pass visible + hidden tests."""
        self.assertGreaterEqual(len(p1_rc.SYNTHETIC_TASKS), 6)
        for task in p1_rc.SYNTHETIC_TASKS:
            tests = task["visible_tests"] + "\n" + task["hidden_tests"]
            ok, err = p1_rc.run_python_tests_isolated(task["reference_solution"], tests, timeout_s=10.0)
            self.assertTrue(ok, f"Synthetic task {task['task_id']} failed: {err}")

    def test_isolated_runner_catches_failures_and_timeouts(self) -> None:
        ok_bad, err_bad = p1_rc.run_python_tests_isolated(
            "def f(x): return x + 1", "assert f(2) == 99", timeout_s=5.0
        )
        self.assertFalse(ok_bad)
        self.assertIn("AssertionError", err_bad)

        ok_to, err_to = p1_rc.run_python_tests_isolated(
            "import time\ndef f(): time.sleep(5)", "f()", timeout_s=0.3
        )
        self.assertFalse(ok_to)
        self.assertIn("TIMEOUT", err_to)

    def test_grpo_dapo_reward_scoring_exact(self) -> None:
        """Exact reward terms: +1.0 pass, -0.3 truncation, +0.2 concise-think bonus."""
        r_pass_concise = p1_rc.compute_grpo_dapo_reward(all_ok=True, truncated=False, think_chars=2200)
        self.assertAlmostEqual(r_pass_concise["reward"], 1.2, places=4)
        self.assertTrue(r_pass_concise["concise_eligible"])

        r_pass_verbose = p1_rc.compute_grpo_dapo_reward(all_ok=True, truncated=False, think_chars=9000)
        self.assertAlmostEqual(r_pass_verbose["reward"], 1.0, places=4)
        self.assertFalse(r_pass_verbose["concise_eligible"])

        r_fail = p1_rc.compute_grpo_dapo_reward(all_ok=False, truncated=False, think_chars=1800)
        self.assertAlmostEqual(r_fail["reward"], 0.0, places=4)

        r_trunc_fail = p1_rc.compute_grpo_dapo_reward(all_ok=False, truncated=True, think_chars=12000)
        self.assertAlmostEqual(r_trunc_fail["reward"], -0.3, places=4)

        # Group-relative advantages preserve ordering
        advs = p1_rc.compute_group_advantages(
            [r_pass_concise["reward"], r_pass_verbose["reward"], r_fail["reward"], r_trunc_fail["reward"]]
        )
        self.assertGreater(advs[0], advs[1])
        self.assertGreater(advs[1], advs[2])
        self.assertGreater(advs[2], advs[3])

    def test_latent_thought_compression_preserves_invariants_and_bounds_length(self) -> None:
        verbose_parts = [
            "Plan: implement O(1) LRU cache with TTL expiration using OrderedDict.",
            "Invariant 1: expired entries (now >= expire_at) must be purged before evicting live LRU entries.",
            "Edge case: ttl <= 0 or capacity <= 0 must not store and must remove any existing key.",
        ]
        # Inject repetitive backtracking & bulky code drafts
        for i in range(60):
            verbose_parts.append(f"Wait, let me re-read the prompt for iteration {i} just to be sure.")
            verbose_parts.append("```python\ndef draft_wrong():\n    pass\n```")
            verbose_parts.append(
                f"Invariant detail {i}: complexity O(1) amortized for get/put with boundary check on capacity={i}."
            )
        verbose_trace = "\n\n".join(verbose_parts)
        self.assertGreater(len(verbose_trace), 6000)

        comp = p1_rc.compress_reasoning_trace(
            verbose_trace,
            verified_code="def run_lru_ttl(capacity, ops): return []",
            entry_fn="run_lru_ttl",
            min_chars=1500,
            max_chars=3500,
        )
        c_think = comp["compressed_think"]
        self.assertGreaterEqual(comp["compressed_chars"], 1500)
        self.assertLessEqual(comp["compressed_chars"], 3500)
        self.assertLess(comp["compression_ratio"], 0.6)
        self.assertNotIn("Wait, let me re-read", c_think)
        self.assertNotIn("def draft_wrong", c_think)
        self.assertIn("Invariant 1", c_think)
        self.assertIn("Edge case", c_think)

    def test_stage_b_builds_pairs_from_pass_trunc_and_fail_rollouts(self) -> None:
        verbose_think = "Invariant: preserve Pratt precedence.\n" + ("Edge case check for ternary short-circuit.\n" * 160)
        rollouts = [
            {
                "task_id": "t_pratt",
                "source": "hard_frontier",
                "bucket": "compiler",
                "entry_fn": "eval_expr",
                "gear": 2,
                "prompt": "Implement Pratt parser eval_expr.",
                "content": "```python\ndef eval_expr(expr, env=None): return 1\n```",
                "extracted_code": "def eval_expr(expr, env=None): return 1",
                "reasoning": verbose_think,
                "all_ok": True,
                "truncated": False,
            },
            {
                "task_id": "t_pratt",
                "source": "hard_frontier",
                "bucket": "compiler",
                "entry_fn": "eval_expr",
                "gear": 2,
                "prompt": "Implement Pratt parser eval_expr.",
                "content": "```python\ndef eval_expr(expr, env=None): raise ValueError()\n```",
                "extracted_code": "def eval_expr(expr, env=None): raise ValueError()",
                "reasoning": "Wait let me think..." * 400,
                "all_ok": False,
                "truncated": True,
            },
        ]
        pairs, summary = p1_rc.build_compressed_pairs(rollouts, min_think_chars=1500, max_think_chars=3500)
        self.assertEqual(summary["tasks_seen"], 1)
        self.assertGreaterEqual(len(pairs), 2)  # 1 vs truncated fail + 1 vs overlong verbose
        trunc_pair = next(p for p in pairs if p["rejected_kind"] == "truncated")
        self.assertAlmostEqual(trunc_pair["chosen_reward"], 1.2, places=4)
        self.assertAlmostEqual(trunc_pair["rejected_reward"], -0.3, places=4)
        self.assertAlmostEqual(trunc_pair["reward_margin"], 1.5, places=4)
        self.assertLessEqual(trunc_pair["compressed_think_chars"], 3500)
        self.assertIn("<think>", trunc_pair["chosen"])


# ===========================================================================
# Pillar 1 Tests — Coder-v3 Multi-Point Trainer on Synthetic CPU Tensors
# ===========================================================================


class TestPillar1TrainLoopCoderV3(unittest.TestCase):
    def _make_synthetic_dataset(
        self,
        *,
        hc: int = 4,
        hidden: int = 32,
        vocab: int = 64,
        n_dapo: int = 10,
        n_direct: int = 6,
        n_states: int = 5,
    ) -> tuple[p1_tr.FrozenFinalHead, list[dict[str, Any]], list[dict[str, Any]], dict[str, torch.Tensor]]:
        gen = torch.Generator().manual_seed(123)
        hc_dim = hc * hidden
        head = p1_tr.FrozenFinalHead.from_synthetic(
            vocab_size=vocab, hc=hc, hidden=hidden, bottleneck=16, seed=7, device=torch.device("cpu")
        )
        t2_recs: list[dict[str, Any]] = []
        t1_recs: list[dict[str, Any]] = []

        for i in range(n_dapo):
            seq_len = 8
            c_acts = torch.randn(seq_len, n_states, hc_dim, generator=gen)
            r_acts = torch.randn(seq_len, n_states, hc_dim, generator=gen)
            c_tgt = torch.randint(0, vocab, (seq_len,), generator=gen, dtype=torch.int32)
            r_tgt = torch.randint(0, vocab, (seq_len,), generator=gen, dtype=torch.int32)
            # Make pass0/pass1 carry informative signal toward chosen targets
            prompt_end = torch.randn(n_states, hc_dim, generator=gen) + (1.2 if i % 2 == 0 else 0.4)
            gear_lbl = 3 if i % 2 == 0 else 2
            pid = f"dapo_{i}"
            t2_recs.append(
                {
                    "pair_id": pid,
                    "kind": "dapo_pair",
                    "reward_weight": 1.5 if i % 2 == 0 else 1.0,
                    "gear_label": gear_lbl,
                    "chosen": {"resp_acts": c_acts, "prompt_end_act": prompt_end, "targets": c_tgt},
                    "rejected": {"resp_acts": r_acts, "prompt_end_act": prompt_end, "targets": r_tgt},
                }
            )
            t1_recs.append(
                {
                    "pair_id": pid,
                    "kind": "t1_dapo",
                    "chosen": {
                        "resp_acts": c_acts + 0.5 * torch.randn_like(c_acts),
                        "prompt_end_act": prompt_end,
                        "targets": c_tgt,
                    },
                }
            )

        for i in range(n_direct):
            seq_len = 6
            d_acts = torch.randn(seq_len, n_states, hc_dim, generator=gen)
            d_tgt = torch.randint(0, vocab, (seq_len,), generator=gen, dtype=torch.int32)
            prompt_end = torch.randn(n_states, hc_dim, generator=gen) - 1.2
            pid = f"direct_{i}"
            t2_recs.append(
                {
                    "pair_id": pid,
                    "kind": "direct_sft",
                    "gear_label": 1,
                    "chosen": {"resp_acts": d_acts, "prompt_end_act": prompt_end, "targets": d_tgt},
                }
            )
            t1_recs.append(
                {
                    "pair_id": pid,
                    "kind": "t1_direct",
                    "chosen": {"resp_acts": d_acts.clone(), "prompt_end_act": prompt_end, "targets": d_tgt},
                }
            )

        # Mock base v2 checkpoint tensors
        base_tensors = {
            "attnres_depth.final.norm.weight": torch.ones(hc_dim, dtype=torch.float32),
            "attnres_depth.final.query": torch.zeros(hc_dim, dtype=torch.float32),
            "attnres_depth.final.gate": torch.zeros(hc_dim, dtype=torch.float32),
            "halting_gate.w1": torch.randn(128, hidden, generator=gen, dtype=torch.float32) * 0.05,
            "halting_gate.b1": torch.zeros(128, dtype=torch.float32),
            "halting_gate.w2": torch.zeros(128, dtype=torch.float32),
            "halting_gate.b2": torch.zeros(1, dtype=torch.float32),
            "workspace_entry.g_state_pass": torch.zeros(p1_tr.PASS_SLOTS, hc_dim, dtype=torch.float32),
            "workspace_entry.g_mix_pass": torch.zeros(p1_tr.PASS_SLOTS, hc_dim, dtype=torch.float32),
            "coda.0.mlp.gate.lora_a": torch.zeros(16, hidden, dtype=torch.float32),
        }
        return head, t2_recs, t1_recs, base_tensors

    def test_identity_start_and_forward_backward_cpu(self) -> None:
        hc, hidden = 4, 32
        hc_dim = hc * hidden
        adapter = p1_tr.MultiPointLoopAdapter(hc=hc, hidden=hidden, enable_gate_deltas=True)
        states = torch.randn(6, 5, hc_dim)
        # Zero gates at init -> exact identity equal to coda state (states[:, -1, :])
        out0 = adapter(states)
        self.assertTrue(torch.allclose(out0, states[:, -1, :], atol=1e-6))

        # Non-zero loss backward populates gradients across pass_1, pass_2, final, and gate deltas
        loss = (out0 - torch.ones_like(out0)).pow(2).mean()
        loss.backward()
        self.assertIsNotNone(adapter.pass_1.gate.grad)
        self.assertIsNotNone(adapter.pass_2.gate.grad)
        self.assertIsNotNone(adapter.final.gate.grad)
        assert adapter.gate_deltas is not None
        self.assertIsNotNone(adapter.gate_deltas.g_state_pass_delta.grad)
        self.assertIsNotNone(adapter.gate_deltas.g_mix_pass_delta.grad)

    def test_train_and_export_v3_checkpoint_cpu(self) -> None:
        head, t2_recs, t1_recs, base_tensors = self._make_synthetic_dataset()
        with tempfile.TemporaryDirectory(prefix="coder_v3_test_") as td:
            out_dir = Path(td) / "out_v3"
            res = p1_tr.train_v3_from_activations(
                head=head,
                t2_recs=t2_recs,
                t1_recs=t1_recs,
                base_tensors=base_tensors,
                base_meta={"version": 3, "arch": "qwen4_exp"},
                out_dir=out_dir,
                device=torch.device("cpu"),
                epochs=3,
                halt_epochs=15,
                lr=5e-3,
                direct_kl_weight=0.5,
                enable_gate_deltas=True,
                seed=42,
            )
            st_path = Path(res["out_safetensors"])
            js_path = Path(res["out_json"])
            self.assertTrue(st_path.is_file())
            self.assertTrue(js_path.is_file())

            exported = load_file(str(st_path))
            expected_keys = [
                "attnres_depth.pass_1.norm.weight",
                "attnres_depth.pass_1.query",
                "attnres_depth.pass_1.gate",
                "attnres_depth.pass_2.norm.weight",
                "attnres_depth.pass_2.query",
                "attnres_depth.pass_2.gate",
                "attnres_depth.final.norm.weight",
                "attnres_depth.final.query",
                "attnres_depth.final.gate",
                "halting_gate.w1",
                "halting_gate.b1",
                "halting_gate.w2",
                "halting_gate.b2",
                "workspace_entry.g_state_pass",
                "workspace_entry.g_mix_pass",
                "coda.0.mlp.gate.lora_a",
            ]
            for k in expected_keys:
                self.assertIn(k, exported, f"Missing exported tensor {k}")
                self.assertEqual(exported[k].dtype, torch.float32)

            self.assertEqual(tuple(exported["attnres_depth.pass_1.gate"].shape), (128,))
            self.assertEqual(tuple(exported["halting_gate.w1"].shape), (128, 32))
            self.assertEqual(tuple(exported["halting_gate.b2"].shape), (1,))

            meta = json.loads(js_path.read_text(encoding="utf-8"))
            self.assertIn("coder_v3", meta)
            self.assertTrue(meta["coder_v3"]["gate_delta_folded"])
            g3 = meta["coder_v3"]["halting_gate_3gear"]
            self.assertLess(g3["tau_gear1_to_2"], g3["tau_gear2_to_3"])


# ===========================================================================
# Pillar 3 Tests — Closed-Loop Nightly RSI Mining, Promotion Gate & Rollback
# ===========================================================================


class TestPillar3NightlyLoopedRSI(unittest.TestCase):
    def _populate_mock_sources(self, root: Path) -> tuple[Path, Path, Path, Path]:
        intake = root / "intake"
        telem = root / "telemetry"
        cb = root / "compilebench"
        hb = root / "harnessbench"
        for d in (intake, telem, cb, hb):
            d.mkdir(parents=True, exist_ok=True)

        # 1. Intake: 1 valid failure_recovery_dpo + 1 poisoned wrong_accepted=True (must be filtered!)
        (intake / "failure_recovery_dpo.jsonl").write_text(
            json.dumps(
                {
                    "pair_id": "fr1",
                    "harvest_kind": "failure_recovery:max_tokens",
                    "failure_kind": "max_tokens",
                    "input": {"messages": [{"role": "user", "content": "Implement B-Tree split and delete in Python."}]},
                    "preferred_output": {"stop_reason": "end_turn", "content": [{"type": "text", "text": "def run_btree_ops(t, ops):\n    return []"}]},
                    "rejected_output": {"stop_reason": "max_tokens", "content": [{"type": "text", "text": "def run_btree_ops(t, ops):\n    # truncated..."}]},
                }
            )
            + "\n"
            + json.dumps(
                {
                    "pair_id": "poison",
                    "prompt": "Poisoned wrong accepted coding task prompt.",
                    "chosen": "def bad(): return None",
                    "rejected": "def worse(): return None",
                    "wrong_accepted": True,
                }
            )
            + "\n",
            encoding="utf-8",
        )

        # 2. Loopgate tee trajectories: attempt 1 truncated -> attempt 2 clean pass
        tee_path = telem / "loopgate_tee_trajectories.jsonl"
        tee_path.write_text(
            json.dumps(
                {
                    "ts_ms": 1000,
                    "status": 200,
                    "resp_truncated": True,
                    "request": {"messages": [{"role": "user", "content": "Write Raft AppendEntries RPC follower handler in Python."}]},
                    "response": {"choices": [{"finish_reason": "length", "message": {"content": "def raft_append_entries(s, r): pass"}}]},
                }
            )
            + "\n"
            + json.dumps(
                {
                    "ts_ms": 2000,
                    "status": 200,
                    "resp_truncated": False,
                    "request": {"messages": [{"role": "user", "content": "Write Raft AppendEntries RPC follower handler in Python."}]},
                    "response": {
                        "choices": [
                            {
                                "finish_reason": "stop",
                                "message": {
                                    "reasoning_content": "Invariant: never truncate matching log suffix on stale RPC.",
                                    "content": "```python\ndef raft_append_entries(state, rpc):\n    return state, {'success': True}\n```",
                                },
                            }
                        ]
                    },
                }
            )
            + "\n",
            encoding="utf-8",
        )

        # 3. CompileBench multi-attempt log: attempt 1 failed, attempt 2 passed
        (cb / "rust_runs.jsonl").write_text(
            json.dumps(
                {
                    "prompt": "Fix borrow checker error[E0502] in lock-free ring buffer.",
                    "domain": "rust_systems",
                    "attempts": [
                        {"passed": False, "output": "fn push(&mut self) { let x = &self.buf; self.buf.push(1); }"},
                        {"passed": True, "output": "fn push(&mut self, v: u8) { self.buf.push(v); }"},
                    ],
                }
            )
            + "\n",
            encoding="utf-8",
        )
        return intake, tee_path, cb, hb

    def test_mining_excludes_wrong_accepted_and_collects_all_sources(self) -> None:
        with tempfile.TemporaryDirectory(prefix="rsi_mine_") as td:
            intake, tee_path, cb, hb = self._populate_mock_sources(Path(td))
            pairs, summary = p3_rsi.mine_coding_failure_recoveries(
                intake_dir=intake,
                tee_traj_path=tee_path,
                compilebench_dir=cb,
                harnessbench_dir=hb,
                benchmarks_dir=Path(td) / "none",
            )
            self.assertEqual(summary["sources"]["intake"], 1)  # poisoned item excluded
            self.assertEqual(summary["sources"]["loopgate_tee"], 1)
            self.assertEqual(summary["sources"]["compilebench"], 1)
            self.assertEqual(len(pairs), 3)
            self.assertTrue(all(not p["wrong_accepted"] for p in pairs))
            self.assertTrue(all(p["reward_margin"] > 0 for p in pairs))

    def test_strict_promotion_gate_invariants(self) -> None:
        # Clean win: WrongAcc == 0, direct_parity == 1.0, NLL improves -> PASS
        ok, reasons = p3_rsi.evaluate_looped_promotion_gate(
            wrong_acc=0,
            direct_parity=1.0,
            incumbent_coding_nll=1.55,
            candidate_coding_nll=1.48,
            incumbent_pass_at_1=0.58,
            candidate_pass_at_1=0.67,
        )
        self.assertTrue(ok, f"Unexpected gate failure: {reasons}")

        # WrongAcc > 0 -> HARD BLOCK
        ok_wa, reasons_wa = p3_rsi.evaluate_looped_promotion_gate(
            wrong_acc=1,
            direct_parity=1.0,
            incumbent_coding_nll=1.55,
            candidate_coding_nll=1.20,
        )
        self.assertFalse(ok_wa)
        self.assertTrue(any("wrong_acc_nonzero" in r for r in reasons_wa))

        # Direct parity < 100% -> HARD BLOCK
        ok_dp, reasons_dp = p3_rsi.evaluate_looped_promotion_gate(
            wrong_acc=0,
            direct_parity=0.95,
            incumbent_coding_nll=1.55,
            candidate_coding_nll=1.20,
        )
        self.assertFalse(ok_dp)
        self.assertTrue(any("direct_parity_below_100pct" in r for r in reasons_dp))

        # No coding win -> BLOCK
        ok_nw, _ = p3_rsi.evaluate_looped_promotion_gate(
            wrong_acc=0,
            direct_parity=1.0,
            incumbent_coding_nll=1.55,
            candidate_coding_nll=1.56,
            incumbent_pass_at_1=0.58,
            candidate_pass_at_1=0.58,
        )
        self.assertFalse(ok_nw)

    def test_atomic_symlink_promotion_and_rollback(self) -> None:
        with tempfile.TemporaryDirectory(prefix="rsi_prom_") as td:
            root = Path(td)
            active_dir = root / "active"
            releases_dir = root / "releases"
            ledger = root / "looped_rsi_ledger.jsonl"

            c1 = root / "cand_v1.safetensors"
            c2 = root / "cand_v2.safetensors"
            save_file({"attnres_depth.final.gate": torch.zeros(8)}, str(c1))
            save_file({"attnres_depth.final.gate": torch.ones(8)}, str(c2))

            m1 = p3_rsi.promote_looped_adapter_atomically(
                candidate_ckpt=c1,
                active_dir=active_dir,
                releases_dir=releases_dir,
                cycle_id="cyc-001",
                metrics={"wrong_acc": 0, "direct_parity": 1.0, "nll": 1.50},
                ledger_path=ledger,
            )
            active_link = active_dir / "ckpt.safetensors"
            self.assertTrue(active_link.is_symlink())
            self.assertEqual(os.readlink(active_link), m1["active_target"])

            m2 = p3_rsi.promote_looped_adapter_atomically(
                candidate_ckpt=c2,
                active_dir=active_dir,
                releases_dir=releases_dir,
                cycle_id="cyc-002",
                metrics={"wrong_acc": 0, "direct_parity": 1.0, "nll": 1.42},
                ledger_path=ledger,
            )
            self.assertEqual(os.readlink(active_link), m2["active_target"])
            self.assertEqual(m2["previous_target"], m1["active_target"])
            self.assertEqual(os.readlink(active_dir / "prev_ckpt.safetensors"), m1["active_target"])

            # Rollback must atomically restore c1 release
            rb = p3_rsi.rollback_looped_adapter(active_dir=active_dir, ledger_path=ledger, reason="unit_test_rollback")
            self.assertEqual(os.readlink(active_link), m1["active_target"])
            self.assertEqual(rb["restored_target"], m1["active_target"])

            # Ledger must contain 2 promote + 1 rollback entries
            rows = [json.loads(line) for line in ledger.read_text(encoding="utf-8").splitlines() if line.strip()]
            self.assertEqual([r["event"] for r in rows], ["promote", "promote", "rollback"])

    def test_cli_dry_run_and_runner_opt_in_flag(self) -> None:
        with tempfile.TemporaryDirectory(prefix="rsi_dry_") as td:
            root = Path(td)
            intake, tee_path, cb, hb = self._populate_mock_sources(root)
            active_dir = root / "active"
            out_json = root / "dry_out.json"

            proc = subprocess.run(
                [
                    sys.executable,
                    str(LOOPED_DIR / "rsi_looped_nightly.py"),
                    "--dry-run",
                    "--intake-dir",
                    str(intake),
                    "--telemetry-dir",
                    str(root / "telemetry"),
                    "--compilebench-dir",
                    str(cb),
                    "--harnessbench-dir",
                    str(hb),
                    "--benchmarks-dir",
                    str(root / "none"),
                    "--active-dir",
                    str(active_dir),
                    "--out-json",
                    str(out_json),
                ],
                capture_output=True,
                text=True,
                env={**os.environ, "CUDA_VISIBLE_DEVICES": ""},
                timeout=30,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            res = json.loads(out_json.read_text(encoding="utf-8"))
            self.assertTrue(res["dry_run"])
            self.assertTrue(res["base_weights_frozen"])
            self.assertTrue(res["gate_passed"])
            self.assertFalse(res["promoted"])
            self.assertFalse((active_dir / "ckpt.safetensors").exists())

            # Verify loopgate_rsi_runner opt-in flag defaults OFF and parses ON cleanly
            ap = rsi_runner.build_arg_parser()
            a_off = ap.parse_args(["--mode", "nightly"])
            self.assertFalse(a_off.enable_looped_v3_rsi)
            a_on = ap.parse_args(["--mode", "nightly", "--enable-looped-v3-rsi"])
            self.assertTrue(a_on.enable_looped_v3_rsi)


# ===========================================================================
# Pillar 4 Tests — Adaptive 3-Gear Escalation in `fusen_router.py`
# ===========================================================================


class TestPillar4Adaptive3GearRouter(unittest.TestCase):
    def test_gear_1_direct_and_trivial_turns(self) -> None:
        # Direct mode via chat_template_kwargs.enable_thinking=False
        g, reason = p4_router.select_cere_loop_gear(
            {
                "messages": [{"role": "user", "content": "Write a Pratt parser in Python with full precedence."}],
                "chat_template_kwargs": {"enable_thinking": False},
            },
            {},
        )
        self.assertEqual(g, 1)
        self.assertEqual(reason, "direct_no_thinking")

        # Direct mode via Anthropic thinking.type=disabled
        g2, _ = p4_router.select_cere_loop_gear(
            {"messages": [{"role": "user", "content": "Explain Raft."}], "thinking": {"type": "disabled"}},
            {},
        )
        self.assertEqual(g2, 1)

        # Trivial non-coding ack turn
        g3, reason3 = p4_router.select_cere_loop_gear(
            {"messages": [{"role": "user", "content": "Reply with OK."}]},
            {},
        )
        self.assertEqual(g3, 1)
        self.assertEqual(reason3, "trivial_turn")

        # Explicit X-Cere-Loop-Gear: 1 override
        g4, reason4 = p4_router.select_cere_loop_gear(
            {"messages": [{"role": "user", "content": "Traceback (most recent call last): AssertionError"}]},
            {"X-Cere-Loop-Gear": "1"},
        )
        self.assertEqual(g4, 1)
        self.assertEqual(reason4, "explicit_header")

    def test_gear_2_standard_thinking_coding_turn(self) -> None:
        g, reason = p4_router.select_cere_loop_gear(
            {
                "messages": [
                    {
                        "role": "user",
                        "content": "Implement a deterministic 3-way line merge algorithm in Python handling overlapping conflicts.",
                    }
                ],
                "chat_template_kwargs": {"enable_thinking": True},
            },
            {},
        )
        self.assertEqual(g, 2)
        self.assertEqual(reason, "standard_thinking")

    def test_gear_3_retry_and_failure_feedback_escalation(self) -> None:
        # 1. X-Fusen-Retry: 1 header
        g1, r1 = p4_router.select_cere_loop_gear(
            {"messages": [{"role": "user", "content": "Implement Hindley-Milner type inference."}]},
            {"X-Fusen-Retry": "1"},
        )
        self.assertEqual(g1, 3)
        self.assertEqual(r1, "fusen_retry_header")

        # 2. Explicit X-Cere-Loop-Gear: 3 header
        g2, r2 = p4_router.select_cere_loop_gear(
            {"messages": [{"role": "user", "content": "Hello"}]},
            {"X-Cere-Loop-Gear": "3"},
        )
        self.assertEqual(g2, 3)
        self.assertEqual(r2, "explicit_header")

        # 3. Python Traceback / AssertionError in OpenAI tool turn
        g3, r3 = p4_router.select_cere_loop_gear(
            {
                "messages": [
                    {"role": "user", "content": "Implement solve_cnf."},
                    {"role": "assistant", "content": "def solve_cnf(...): ..."},
                    {"role": "tool", "content": "Traceback (most recent call last):\n  File 't.py'\nAssertionError"},
                ]
            },
            {},
        )
        self.assertEqual(g3, 3)
        self.assertEqual(r3, "failure_feedback_escalation")

        # 4. Rust compiler error[E0308] inside Anthropic tool_result block
        g4, r4 = p4_router.select_cere_loop_gear(
            {
                "messages": [
                    {"role": "user", "content": "Fix proxy.rs"},
                    {"role": "assistant", "content": "Edited proxy.rs"},
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "tool_result",
                                "tool_use_id": "t1",
                                "content": "error[E0308]: mismatched types\n  --> src/proxy.rs:42:5",
                            }
                        ],
                    },
                ]
            },
            {},
        )
        self.assertEqual(g4, 3)
        self.assertEqual(r4, "failure_feedback_escalation")

        # 5. Pytest FAILED in latest user turn
        g5, _ = p4_router.select_cere_loop_gear(
            {"messages": [{"role": "user", "content": "pytest output: 2 FAILED, 5 passed. Fix the bug."}]},
            {},
        )
        self.assertEqual(g5, 3)

    def test_fusen_router_propagates_headers_on_qwen_tee_dispatch(self) -> None:
        """End-to-end mock HTTP dispatch verifies `X-Cere-Loop-Gear` upstream and `X-Fusen-Loop-Gear` response."""
        with tempfile.TemporaryDirectory(prefix="fusen_gear_") as td:
            root = Path(td)
            router = p4_router.FusenRouterEngine(
                routing_log=root / "routing.jsonl",
                memo_db=root / "memo.sqlite",
            )
            router.qwen_tee_url = "http://127.0.0.1:18308"

            captured: list[dict[str, Any]] = []

            def fake_forward_http(url, payload, incoming_headers, extra_headers, timeout_s=180.0):
                fwd_hdrs = router._build_forward_headers(incoming_headers, extra_headers)
                captured.append({"url": url, "headers": fwd_hdrs, "payload": payload})
                resp = {
                    "id": "chatcmpl-test",
                    "object": "chat.completion",
                    "choices": [{"index": 0, "message": {"role": "assistant", "content": "fixed"}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 20, "completion_tokens": 5},
                }
                return 200, "application/json", json.dumps(resp).encode("utf-8")

            router._forward_http = fake_forward_http  # type: ignore[method-assign]
            # Force plan straight to loopgate_qwen for deterministic dispatch check
            router.select_target = lambda *a, **kw: {  # type: ignore[method-assign]
                "mode": "auto",
                "tier": "tier_2_qwen_local",
                "phase": "edit_refactor",
                "domain": "coding",
                "allow_cloud": True,
                "upstream": "loopgate_qwen",
                "upstream_model": "claude-qwen",
            }

            # Case A: Direct mode -> Gear 1
            code1, _, _, rh1 = router._execute_inference(
                "openai",
                {
                    "model": "fusen",
                    "messages": [{"role": "user", "content": "Write a sorting helper."}],
                    "chat_template_kwargs": {"enable_thinking": False},
                },
                {},
            )
            self.assertEqual(code1, 200)
            self.assertEqual(captured[-1]["url"], "http://127.0.0.1:18308/v1/chat/completions")
            self.assertEqual(captured[-1]["headers"].get("X-Cere-Loop-Gear"), "1")
            self.assertEqual(rh1.get("X-Fusen-Loop-Gear"), "1")

            # Case B: Standard coding turn -> Gear 2
            code2, _, _, rh2 = router._execute_inference(
                "openai",
                {
                    "model": "fusen",
                    "messages": [{"role": "user", "content": "Refactor the Pratt parser precedence table in parser.py."}],
                },
                {},
            )
            self.assertEqual(code2, 200)
            self.assertEqual(captured[-1]["headers"].get("X-Cere-Loop-Gear"), "2")
            self.assertEqual(rh2.get("X-Fusen-Loop-Gear"), "2")

            # Case C: Compiler failure feedback -> Gear 3
            code3, _, _, rh3 = router._execute_inference(
                "openai",
                {
                    "model": "fusen",
                    "messages": [
                        {"role": "user", "content": "Fix parser.py"},
                        {"role": "assistant", "content": "Updated parser.py"},
                        {"role": "tool", "content": "Traceback (most recent call last):\nAssertionError: expected -4"},
                    ],
                },
                {},
            )
            self.assertEqual(code3, 200)
            self.assertEqual(captured[-1]["headers"].get("X-Cere-Loop-Gear"), "3")
            self.assertEqual(rh3.get("X-Fusen-Loop-Gear"), "3")
            self.assertEqual(router.stats["loop_gear_1"], 1)
            self.assertEqual(router.stats["loop_gear_2"], 1)
            self.assertEqual(router.stats["loop_gear_3"], 1)

            # Case D: Streaming path propagates X-Cere-Loop-Gear & returns X-Fusen-Loop-Gear
            stream_captured: list[dict[str, Any]] = []

            def fake_forward_stream(
                url,
                payload,
                incoming_headers,
                extra_headers,
                stream_writer,
                response_headers,
                timeout_s=180.0,
                stall_timeout_s=None,
            ):
                fwd_hdrs = router._build_forward_headers(incoming_headers, extra_headers)
                stream_captured.append({"url": url, "headers": fwd_hdrs, "resp_headers": dict(response_headers)})
                return 200, "text/event-stream", b"", True

            router._forward_http_stream = fake_forward_stream  # type: ignore[method-assign]
            code4, _, _, rh4 = router._execute_inference(
                "openai",
                {
                    "model": "fusen",
                    "stream": True,
                    "messages": [{"role": "user", "content": "Fix compiler error[E0502] in buffer.rs."}],
                },
                {"X-Fusen-Retry": "1"},
                stream_writer=object(),
            )
            self.assertEqual(code4, 200)
            self.assertEqual(stream_captured[-1]["headers"].get("X-Cere-Loop-Gear"), "3")
            self.assertEqual(stream_captured[-1]["resp_headers"].get("X-Fusen-Loop-Gear"), "3")
            self.assertEqual(rh4.get("X-Fusen-Loop-Gear"), "3")
            self.assertEqual(router.stats["loop_gear_3"], 2)


if __name__ == "__main__":
    unittest.main(verbosity=2)
