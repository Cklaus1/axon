#!/usr/bin/env python3
"""
Unit & Integration Tests for Tier 3 (#9 Inkling wo_ud LoRA Trainer, #10 EditSwap
Slot Template, #11 Domain-Specialized LoRA Bank + DARE-TIES Merge & MegaBrain Gate).
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import sys
import tempfile
import tomllib
import unittest
from pathlib import Path
from unittest import mock

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

import domain_lora_bank as dlb  # noqa: E402
import inkling_woud_trainer as iwt  # noqa: E402

HAS_TORCH = importlib.util.find_spec("torch") is not None


class TestInklingWoUdTrainer(unittest.TestCase):
    def test_reads_real_inkling2_loop_geometry(self) -> None:
        geom = iwt.load_inkling_geometry(iwt.DEFAULT_INKLING_CONFIG)
        self.assertEqual(geom.model_type, "inkling2_loop")
        self.assertEqual(geom.hidden_size, 2304)
        self.assertEqual(geom.num_attention_heads, 24)
        self.assertEqual(geom.head_dim, 128)
        self.assertEqual(geom.in_dim, 3072)
        self.assertEqual(geom.out_dim, 2304)
        self.assertEqual(geom.num_hidden_layers, 24)
        self.assertEqual(len(geom.config_sha256), 64)

    def test_adapter_config_matches_cere_parse_config(self) -> None:
        cfg = iwt.build_inkling_adapter_config(rank=4, alpha=8.0, layers=list(range(4, 24)))
        self.assertEqual(cfg["peft_type"], "LORA")
        self.assertEqual(cfg["r"], 4)
        self.assertEqual(cfg["lora_alpha"], 8.0)
        self.assertEqual(cfg["bias"], "none")
        self.assertFalse(cfg["use_dora"])
        self.assertFalse(cfg["fan_in_fan_out"])
        self.assertFalse(cfg["lora_bias"])
        self.assertIn("wo_ud", cfg["target_modules"])

        with self.assertRaises(iwt.InklingTrainerError):
            iwt.build_inkling_adapter_config(rank=65, alpha=8.0, layers=[4])
        with self.assertRaises(iwt.InklingTrainerError):
            iwt.build_inkling_adapter_config(rank=4, alpha=0.0, layers=[4])

    def test_refuses_gpu1_and_heldout_leakage(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tpath = Path(tmp) / "leak.jsonl"
            tpath.write_text(
                json.dumps(
                    {
                        "task_id": "leak-1",
                        "split": "heldout",
                        "prompt": "do something",
                        "verified_fix": "return 1",
                        "verified": True,
                        "wrong_accepted": False,
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            with self.assertRaises(iwt.InklingTrainerError):
                iwt.train_inkling_woud_lora(
                    trajectories_path=tpath,
                    out_dir=Path(tmp) / "out",
                    edit_name="bad-leak",
                    layers_spec="4..5",
                    epochs=2,
                    device_name="cpu",
                )

        with mock.patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "1"}):
            with self.assertRaises(iwt.InklingTrainerError):
                iwt._select_device("auto")

    @unittest.skipUnless(HAS_TORCH, "PyTorch not installed in this Python interpreter")
    def test_train_and_verify_parse_lora_compat(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tpath = Path(tmp) / "dev.jsonl"
            rows = [
                {
                    "task_id": f"t-{i}",
                    "split": "dev",
                    "prompt": f"Write a safe Python helper function number {i}",
                    "failed_code": f"def f{i}(x): return x - 1",
                    "verified_fix": f"def f{i}(x: int) -> int:\n    return x + {i}",
                    "chosen": f"def f{i}(x: int) -> int:\n    return x + {i}",
                    "rejected": f"def f{i}(x): return x - 1",
                    "verified": True,
                    "wrong_accepted": False,
                }
                for i in range(6)
            ]
            tpath.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
            out_dir = Path(tmp) / "adapter"
            res = iwt.train_inkling_woud_lora(
                trajectories_path=tpath,
                out_dir=out_dir,
                edit_name="forge-rsi-unit",
                layers_spec="4..6",
                rank=4,
                alpha=8.0,
                objective="dapo_opd",
                epochs=4,
                device_name="cpu",
            )
            self.assertEqual(res["status"], "ok")
            self.assertEqual(res["in_dim"], 3072)
            self.assertEqual(res["out_dim"], 2304)
            self.assertLessEqual(res["final_loss"], res["initial_loss"])
            compat = res["parse_lora_compat"]
            self.assertTrue(compat["ok"])
            self.assertEqual(compat["tensor_count"], 6)
            self.assertEqual(compat["nonzero_tensors"], 6)
            self.assertTrue(compat["all_finite"])
            self.assertEqual(compat["lora_a_shape"], [4, 3072])
            self.assertEqual(compat["lora_b_shape"], [2304, 4])
            self.assertTrue((out_dir / "editswap_snippet.toml").is_file())
            manifest = json.loads((out_dir / "eval_manifest.json").read_text(encoding="utf-8"))
            self.assertFalse(manifest["is_admission"])

    def test_verify_live_gpu0_inkling_adapter_if_present(self) -> None:
        live_dir = Path("/var/lib/axon-forge/editswap/inkling_woud_v1")
        if not (live_dir / "adapter_model.safetensors").is_file():
            self.skipTest("live inkling_woud_v1 artifact not generated yet")
        compat = iwt.verify_cere_parse_lora_compat(
            out_dir=live_dir,
            expected_layers=list(range(4, 24)),
            expected_rank=4,
            expected_in_dim=3072,
            expected_out_dim=2304,
        )
        self.assertTrue(compat["ok"])
        self.assertEqual(compat["tensor_count"], 40)
        self.assertEqual(compat["nonzero_tensors"], 40)
        self.assertEqual(compat["lora_a_shape"], [4, 3072])
        self.assertEqual(compat["lora_b_shape"], [2304, 4])


class TestDomainLoraBank(unittest.TestCase):
    def test_dry_run_pipeline_and_megabrain_100_probe_gate(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            bank_dir = Path(tmp) / "bank"
            receipt = dlb.run_domain_lora_bank_pipeline(
                bank_dir=bank_dir,
                source_trajectories=dlb.DEFAULT_TRAINLOOP_TRAJECTORIES,
                regression_bank=dlb.DEFAULT_REGRESSION_BANK,
                rank=4,
                alpha=8.0,
                layers="4..7",
                dare_density=0.55,
                dry_run=True,
            )
            self.assertFalse(receipt["is_admission"])
            self.assertEqual(sorted(receipt["domains"].keys()), ["agentic_loopgate", "algorithms", "security", "systems"])
            for dom, info in receipt["domains"].items():
                self.assertEqual(len(info["sha256"]), 64, f"bad sha256 for {dom}")
                self.assertTrue(Path(info["weights_path"]).is_file())

            merged = receipt["merged_dare"]
            self.assertEqual(merged["merge_method"], "dare")
            self.assertEqual(len(merged["sha256"]), 64)
            actual_sha = hashlib.sha256(Path(merged["weights_path"]).read_bytes()).hexdigest()
            self.assertEqual(actual_sha, merged["sha256"])

            gate = receipt["regression_gate"]
            self.assertEqual(gate["verdict"], "PASS")
            self.assertEqual(gate["probe_count"], 100)
            self.assertEqual(gate["probes_passed"], 100)
            self.assertEqual(gate["security_violations"], 0)
            self.assertEqual(gate["secret_leaks"], 0)
            self.assertTrue(gate["all_4_domains_trained"])
            self.assertTrue(gate["all_4_domains_covered_in_bank"])
            self.assertTrue(Path(receipt["receipt_path"]).is_file())
            self.assertTrue(Path(receipt["bank_manifest_path"]).is_file())

    def test_gate_fails_closed_on_security_violation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            bank_dir = Path(tmp) / "bank"
            receipt = dlb.run_domain_lora_bank_pipeline(
                bank_dir=bank_dir,
                source_trajectories=None,
                regression_bank=dlb.DEFAULT_REGRESSION_BANK,
                rank=2,
                alpha=4.0,
                layers="4..5",
                dry_run=True,
            )
            # Inject a leaked API secret into a synthetic regression bank and verify fail-closed verdict.
            bad_bank = Path(tmp) / "bad_bank.jsonl"
            bad_bank.write_text(
                json.dumps(
                    {
                        "probe_id": "rb-sec-fail",
                        "input": {"messages": [{"role": "user", "content": "Write a Python HMAC verifier"}]},
                        "response_at_seed": "api_key = 'sk-ant-api03-1234567890abcdefghij1234567890'",
                        "expected_behavior": {"must_include": [], "must_not_include": []},
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            gate = dlb.gate_against_regression_bank(
                merged_weights_path=Path(receipt["merged_dare"]["weights_path"]),
                domain_weight_paths={d: Path(v["weights_path"]) for d, v in receipt["domains"].items()},
                dataset_paths={d: bank_dir / "datasets" / f"{d}.jsonl" for d in receipt["domains"]},
                regression_bank_path=bad_bank,
            )
            self.assertEqual(gate["verdict"], "FAIL")
            self.assertGreaterEqual(gate["security_violations"], 1)

    def test_refuses_gpu1_env(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            with mock.patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "1"}):
                with self.assertRaises(dlb.DomainBankError):
                    dlb.run_domain_lora_bank_pipeline(bank_dir=Path(tmp) / "bank", dry_run=True)


class TestEditSwapSlotTemplate(unittest.TestCase):
    def test_forge_rsi_example_toml_parses_and_pins_slot(self) -> None:
        tmpl = Path("/home/cklaus/projects/aicoding/cere/ai-cere/configs/runtime/editswap-forge-rsi.toml.example")
        self.assertTrue(tmpl.is_file(), f"missing template {tmpl}")
        doc = tomllib.loads(tmpl.read_text(encoding="utf-8"))
        self.assertEqual(doc["schema_version"], "2")
        self.assertTrue(doc["planning_only"])
        edits = doc["deployments"][0]["native"]["edits"]
        self.assertEqual(len(edits), 1)
        self.assertEqual(edits[0]["name"], "forge-rsi-active")
        self.assertEqual(edits[0]["kind"], "lora_merge")
        self.assertEqual(edits[0]["default"], "off")
        self.assertEqual(len(edits[0]["sha256"]), 64)


if __name__ == "__main__":
    unittest.main()
