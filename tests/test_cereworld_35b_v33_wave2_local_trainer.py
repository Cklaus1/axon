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

    def test_self_test_passes(self) -> None:
        self.assertEqual(trainer.run_self_test(), 0)


if __name__ == "__main__":
    unittest.main()
