#!/usr/bin/env python3
"""Unit tests for tools/omniworld/cereworld_35b_v33_wave2_local_trainer.py (100% hermetic CPU)."""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "tools" / "omniworld"))

import cereworld_35b_v33_wave2_local_trainer as trainer  # noqa: E402


class TestCereworldV33Wave2LocalTrainer(unittest.TestCase):
    def test_refuses_non_gpu0_devices(self) -> None:
        for bad in ("cuda:1", "gpu1", "gpu-1", "cere-t4", "prod-t4", "cuda:2"):
            with self.assertRaises(trainer.Wave2SafetyError):
                trainer.validate_gpu0_device_str(bad)
        self.assertEqual(trainer.validate_gpu0_device_str("cpu"), "cpu")
        self.assertEqual(trainer.validate_gpu0_device_str("cuda"), "cuda:0")
        self.assertEqual(trainer.validate_gpu0_device_str("cuda:0"), "cuda:0")

    def test_refuses_frozen_baselines_and_holdout_outputs(self) -> None:
        for fb in trainer.FROZEN_BASELINES:
            with self.assertRaises(trainer.Wave2SafetyError):
                trainer.assert_safe_output(Path("/var/lib/axon-forge/telemetry") / fb)
        with self.assertRaises(trainer.Wave2SafetyError):
            trainer.assert_safe_output(Path("/tmp/holdout-b-out.json"))

    def test_load_wave2_bundle_filters_holdout_and_weights_multiturn(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            bdir = Path(td)
            sft_rows = [
                {"prompt": f"mt prompt {i}", "response": f"mt resp {i}", "source": "multiturn_git_sandbox_grpo"}
                for i in range(4)
            ] + [
                {"prompt": f"sft prompt {i}", "response": f"sft resp {i}", "source": "micode_local_win"}
                for i in range(4)
            ] + [
                {"prompt": "secret 08-delegation-forced", "response": "leak", "source": "micode_local_win"},
                {"prompt": "canary py_interval_map", "response": "leak", "source": "micode_local_win"},
            ]
            (bdir / "sft.jsonl").write_text("\n".join(json.dumps(r) for r in sft_rows) + "\n", encoding="utf-8")
            (bdir / "anchor.jsonl").write_text(
                "\n".join(json.dumps({"prompt": f"a{i}", "response": f"ar{i}"}) for i in range(3)) + "\n",
                encoding="utf-8",
            )
            (bdir / "dpo.jsonl").write_text(
                "\n".join(
                    json.dumps(r)
                    for r in [
                        {"prompt": "dp1", "chosen": "good", "rejected": "bad1", "source": "multiturn_git_sandbox_grpo"},
                        {"prompt": "dp2", "chosen": "good", "rejected": "bad2", "source": "micode_first_escalation"},
                        {"prompt": "split-c leak", "chosen": "x", "rejected": "y", "source": "dpo"},
                    ]
                )
                + "\n",
                encoding="utf-8",
            )

            out = trainer.load_wave2_bundle_rows(bdir, max_train_rows=8, val_rows=2, max_neg_rows=5, seed=7)
            self.assertEqual(out["stats"]["blocked_holdout_canary"], 3)
            self.assertEqual(out["stats"]["val_count"], 1)  # capped to len(pool)//5 = 8//5 = 1
            self.assertEqual(out["stats"]["neg_count"], 2)
            self.assertEqual(out["stats"]["anchor_train_count"], 2)  # 25% of 8
            for row in out["train_rows"]:
                expected_w = 2.5 if (row["source"] in trainer.MULTITURN_SOURCES or row["source"] == "anchor_replay_buffer") else 1.0
                self.assertEqual(row["weight"], expected_w)

    def test_cosine_warmup_schedule(self) -> None:
        self.assertGreater(trainer.cosine_warmup_factor(0, 100), 0.0)
        self.assertAlmostEqual(trainer.cosine_warmup_factor(5, 100), 1.0, places=5)
        self.assertAlmostEqual(trainer.cosine_warmup_factor(100, 100), 0.1, places=5)

    def test_compute_token_denom_sums_active_tokens(self) -> None:
        blocks = [{"loss_mask": [False, True, True]}, {"loss_mask": [True, False, True, True]}]
        self.assertEqual(trainer.compute_token_denom(blocks), 5.0)
        self.assertEqual(trainer.compute_token_denom([{"loss_mask": [False, False]}]), 1.0)

    def test_wave3_conciseness_leak_guard_and_on_policy_rlvr(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            bdir = Path(td)
            (bdir / "sft.jsonl").write_text(
                "\n".join(
                    json.dumps(r)
                    for r in [
                        {"prompt": "short fix", "response": "def f(): return 1", "source": "micode_local_win"},
                        {"prompt": "verbose fix", "response": "x" * 300, "source": "micode_local_win"},
                        {"prompt": "solve git-sandbox-t2-dag-topo-k6 now", "response": "ok", "source": "micode_local_win"},
                    ]
                )
                + "\n",
                encoding="utf-8",
            )
            (bdir / "anchor.jsonl").write_text(
                json.dumps({"prompt": "anchor long", "response": "a" * 300}) + "\n",
                encoding="utf-8",
            )
            (bdir / "dpo.jsonl").write_text(
                "\n".join(
                    json.dumps(r)
                    for r in [
                        {"prompt": "d1", "chosen": "ok", "rejected": "dpo_rej_1", "source": "dpo"},
                        {"prompt": "d2", "chosen": "ok", "rejected": "dpo_rej_2", "source": "dpo", "task_id": "git-sandbox-t2-dag-topo-k6"},
                    ]
                )
                + "\n",
                encoding="utf-8",
            )
            rlvr_p = bdir / "extra_rlvr.jsonl"
            rlvr_p.write_text(
                "\n".join(
                    json.dumps(r)
                    for r in [
                        {"prompt": "mt win 1", "chosen": "concise_win", "rejected": "on_policy_fail_1", "task_id": "git-sandbox-t2-other", "verified": True},
                        {"prompt": "mt leak", "chosen": "bad_leak", "rejected": "bad_leak_rej", "task_id": "git-sandbox-t2-dag-topo-k6", "verified": True},
                        {"prompt": "mt unverified", "chosen": "skip", "rejected": "skip_rej", "task_id": "git-sandbox-t2-u", "verified": False},
                    ]
                )
                + "\n",
                encoding="utf-8",
            )

            out = trainer.load_wave2_bundle_rows(
                bdir,
                max_train_rows=10,
                val_rows=1,
                max_neg_rows=2,
                seed=7,
                max_response_chars=100,
                exclude_task_ids=["git-sandbox-t2-dag-topo-k6"],
                extra_rlvr_jsonl=rlvr_p,
            )
            self.assertEqual(out["stats"]["skipped_verbose_positive"], 1)
            self.assertEqual(out["stats"]["excluded_eval_leakage"], 3)
            self.assertEqual(out["stats"]["on_policy_rlvr_count"], 1)
            # Anchor is never dropped by max_response_chars
            self.assertEqual(out["stats"]["anchor_train_count"], 1)
            # On-policy winner receives 3.5x weight
            on_pol = [r for r in out["train_rows"] if r["source"] == "on_policy_multiturn_rlvr"]
            self.assertEqual(len(on_pol), 1)
            self.assertEqual(on_pol[0]["weight"], 3.5)
            # On-policy failure is prioritized ahead of DPO/verbose negatives
            self.assertEqual(out["neg_rows"][0]["response"], "on_policy_fail_1")

    def test_self_test_passes(self) -> None:
        self.assertEqual(trainer.run_self_test(), 0)

    def test_load_init_lora_into_model(self) -> None:
        import tempfile

        class FakeTensor:
            def __init__(self, shape: tuple[int, ...], data: list[float] | None = None) -> None:
                self.shape = shape
                self.data = data or [0.0] * _prod(shape)

            def copy_(self, other: "FakeTensor") -> "FakeTensor":
                self.data = list(other.data)
                return self

        def _prod(shape: tuple[int, ...]) -> int:
            n = 1
            for s in shape:
                n *= s
            return n

        class FakeLora:
            def __init__(self, shape: tuple[int, ...]) -> None:
                self.lora_A = FakeTensor(shape)
                self.lora_B = FakeTensor(shape)

        class FakeModel:
            pass

        class FakeAlm:
            def lora_modules(self, model: object) -> list[tuple[int, str, FakeLora]]:
                return [(0, "self_attn.q_proj", FakeLora((2, 2))), (1, "mlp.gate_proj", FakeLora((2, 2)))]

        with tempfile.TemporaryDirectory() as td:
            good_path = Path(td) / "adapter.safetensors"
            good: dict[str, FakeTensor] = {}
            for layer_idx, mod_path, _ in [(0, "self_attn.q_proj", None), (1, "mlp.gate_proj", None)]:
                prefix = f"base_model.model.model.language_model.layers.{layer_idx}.{mod_path}"
                good[f"{prefix}.lora_A.weight"] = FakeTensor((2, 2))
                good[f"{prefix}.lora_B.weight"] = FakeTensor((2, 2))
            good_path.write_bytes(b"x")
            model = FakeModel()
            alm = FakeAlm()
            loaded = trainer.load_init_lora_into_model(model, alm, good_path, loader_fn=lambda _p: good)
            self.assertEqual(loaded, 4)
            for layer_idx, mod_path, lora in alm.lora_modules(model):
                prefix = f"base_model.model.model.language_model.layers.{layer_idx}.{mod_path}"
                self.assertEqual(lora.lora_A.data, good[f"{prefix}.lora_A.weight"].data)
                self.assertEqual(lora.lora_B.data, good[f"{prefix}.lora_B.weight"].data)

            missing_path = Path(td) / "missing.safetensors"
            missing_path.write_bytes(b"x")
            bad_missing = {k: v for k, v in good.items() if k != "base_model.model.model.language_model.layers.0.self_attn.q_proj.lora_A.weight"}
            with self.assertRaises(KeyError):
                trainer.load_init_lora_into_model(model, alm, missing_path, loader_fn=lambda _p: bad_missing)

            mismatch = dict(good)
            mismatch["base_model.model.model.language_model.layers.1.mlp.gate_proj.lora_B.weight"] = FakeTensor((3, 3))
            with self.assertRaises(ValueError):
                trainer.load_init_lora_into_model(model, alm, missing_path, loader_fn=lambda _p: mismatch)

            absent = Path(td) / "does_not_exist.safetensors"
            with self.assertRaises(FileNotFoundError):
                trainer.load_init_lora_into_model(model, alm, absent, loader_fn=lambda _p: good)


if __name__ == "__main__":
    unittest.main()
