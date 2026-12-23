#!/usr/bin/env python3
"""Unit tests for tools/omniworld/colab_cereworld_grpo_foundry.py (100% hermetic CPU)."""
from __future__ import annotations

import argparse
import ast
import io
import json
import shutil
import struct
import sys
import tarfile
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "tools" / "omniworld"))

import colab_cereworld_grpo_foundry as foundry  # noqa: E402


class TestColabCereworldGrpoFoundry(unittest.TestCase):
    def test_expected_keys_exact_320(self) -> None:
        self.assertEqual(len(foundry.EXPECTED_KEYS), 320)
        self.assertEqual(len(foundry.EXPECTED_KEY_SET), 320)
        attn_keys = [k for k in foundry.EXPECTED_KEYS if ".self_attn." in k]
        shared_keys = [k for k in foundry.EXPECTED_KEYS if ".mlp.shared_expert." in k]
        self.assertEqual(len(attn_keys), 10 * 4 * 2)
        self.assertEqual(len(shared_keys), 40 * 3 * 2)

    def test_bundle_holdout_blocking_dedup_anchor_ratio_and_tarball(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            sft_p = root / "sft.jsonl"
            dpo_p = root / "dpo.jsonl"
            mt_p = root / "mt.jsonl"
            anchor_p = root / "anchor.jsonl"

            foundry.write_jsonl(
                sft_p,
                [
                    {"prompt": "p1", "response": "r1"},
                    {"prompt": "p1", "response": "r1"},  # exact dup
                    {"prompt": "leak 08-delegation-forced", "response": "bad"},
                    {"prompt": "leak split-c test", "response": "bad2"},
                    {"prompt": "p2", "response": "r2"},
                    {"prompt": "p3", "response": "r3"},
                    {"prompt": "p4", "response": "r4"},
                    {"prompt": "p5", "response": "r5"},
                    {"prompt": "p6", "response": "r6"},
                    {"prompt": "p7", "response": "r7"},
                ],
            )
            foundry.write_jsonl(
                mt_p,
                [
                    {"prompt": "mt1", "chosen": "c1", "rejected": "rej1"},
                    {"prompt": "HOLDOUT_B hidden", "chosen": "c2", "rejected": "rej2"},
                ],
            )
            foundry.write_jsonl(
                dpo_p,
                [
                    {"prompt": "d1", "chosen": "good1", "rejected": "bad1"},
                    {"prompt": "d1", "chosen": "good1", "rejected": "bad1"},  # dup
                    {"prompt": "holdout-b secret", "chosen": "x", "rejected": "y"},
                ],
            )
            foundry.write_jsonl(anchor_p, [{"prompt": "a1", "response": "ar1"}])

            out_dir = root / "out"
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = foundry.cmd_bundle(
                    argparse.Namespace(
                        out_dir=str(out_dir),
                        sft_jsonl=str(sft_p),
                        dpo_jsonl=str(dpo_p),
                        multiturn_jsonl=str(mt_p),
                        toolcall_jsonl="",
                        anchor_jsonl=str(anchor_p),
                        max_sft=100,
                        max_dpo=100,
                        min_anchor_ratio=0.15,
                    )
                )
            self.assertEqual(rc, 0)
            summary = json.loads(buf.getvalue())
            self.assertTrue(summary["ok"])
            self.assertEqual(summary["sft_count"], 8)  # 7 unique sft + 1 unique mt
            self.assertEqual(summary["dpo_count"], 2)  # 1 unique dpo + 1 unique mt
            self.assertEqual(summary["blocked_holdout_count"], 4)
            self.assertGreaterEqual(summary["anchor_ratio"], 0.15)

            manifest = json.loads((out_dir / "bundle_manifest.json").read_text(encoding="utf-8"))
            for fname, meta in manifest["files"].items():
                self.assertEqual(foundry.sha256_file(out_dir / fname), meta["sha256"])

            tar_path = out_dir / "cereworld_colab_grpo_bundle.tar.gz"
            self.assertTrue(tar_path.is_file())
            with tarfile.open(tar_path, "r:gz") as tf:
                names = set(tf.getnames())
            self.assertEqual(names, {"sft.jsonl", "dpo.jsonl", "anchor.jsonl", "bundle_manifest.json"})

    def test_generate_notebook_valid_nbformat_and_ast_clean(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            out_nb = Path(td) / "colab" / "test_foundry.ipynb"
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = foundry.cmd_generate_notebook(
                    argparse.Namespace(
                        out_ipynb=str(out_nb),
                        base_model="Qwen/Qwen3-35B-A3B",
                        lora_rank=16,
                        max_seq_len=8192,
                        kl_beta=0.04,
                        checkpoint_minutes=10,
                        drive_dir="/content/drive/MyDrive/test_cw",
                    )
                )
            self.assertEqual(rc, 0)
            info = json.loads(buf.getvalue())
            self.assertTrue(info["ok"])
            self.assertEqual(info["code_cells"], 6)

            nb = json.loads(out_nb.read_text(encoding="utf-8"))
            self.assertEqual(nb["nbformat"], 4)
            code_cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
            self.assertEqual(len(code_cells), 6)
            joined_code = "\n".join("".join(c["source"]) for c in code_cells)
            for idx, cell in enumerate(code_cells):
                ast.parse("".join(cell["source"]), filename=f"cell_{idx}")
            self.assertIn("8192", joined_code)
            self.assertIn("0.04", joined_code)
            self.assertIn("/content/drive/MyDrive/test_cw", joined_code)
            self.assertIn("checkpoint_state.json", joined_code)

    def test_write_train_script_ast_clean_for_colab_cli(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            out_py = Path(td) / "train_g4.py"
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = foundry.cmd_write_train_script(
                    argparse.Namespace(
                        out_script=str(out_py),
                        base_model="Qwen/Qwen3.5-35B-A3B",
                        lora_rank=32,
                        max_seq_len=4096,
                        kl_beta=0.05,
                        sft_steps=600,
                        grpo_dpo_steps=400,
                        grad_accum=8,
                        checkpoint_minutes=15,
                        run_name="cereworld-35b-v3_3-colab-grpo",
                        init_adapter=None,
                        lr_sft=1.5e-5,
                        lr_grpo_dpo=8.0e-6,
                        anchor_mix_ratio=0.25,
                        bundle_remote_path=None,
                        export_remote_tar=None,
                    )
                )
            self.assertEqual(rc, 0)
            src = out_py.read_text(encoding="utf-8")
            ast.parse(src)
            self.assertIn("Qwen/Qwen3.5-35B-A3B", src)
            self.assertIn("AutoModelForImageTextToText", src)
            self.assertIn("EXPORT_READY", src)
            self.assertNotIn("BitsAndBytesConfig", src)

    def test_write_train_script_wave2_flags_bf16_masking_cosine_warmstart(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            out_py = Path(td) / "train_g4.py"
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = foundry.cmd_write_train_script(
                    argparse.Namespace(
                        out_script=str(out_py),
                        base_model="Qwen/Qwen3.5-35B-A3B",
                        lora_rank=32,
                        max_seq_len=4096,
                        kl_beta=0.05,
                        sft_steps=600,
                        grpo_dpo_steps=400,
                        grad_accum=8,
                        checkpoint_minutes=15,
                        run_name="wave2",
                        init_adapter="/content/ad",
                        lr_sft=2e-5,
                        lr_grpo_dpo=1e-5,
                        anchor_mix_ratio=0.3,
                        bundle_remote_path=None,
                        export_remote_tar=None,
                    )
                )
            self.assertEqual(rc, 0)
            src = out_py.read_text(encoding="utf-8")
            ast.parse(src)
            self.assertNotIn("BitsAndBytesConfig", src)
            self.assertIn("torch.bfloat16", src)
            self.assertIn("attn_implementation=\"sdpa\"", src)
            self.assertIn("HF_HUB_ENABLE_HF_TRANSFER", src)
            self.assertIn("labels = [-100] * n_p + ids[n_p:]", src)
            self.assertIn("<think></think>", src)
            self.assertIn("make_cosine_sched", src)
            self.assertIn("normalize_lora_key", src)
            self.assertIn("load_lora_weights", src)
            self.assertIn("resumed", src)
            self.assertIn("INIT_ADAPTER", src)

    def test_bundle_fix3_length_filter_raw_diff_filter_and_multiturn_upsample(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            sft_p = root / "sft.jsonl"
            mt_p = root / "mt.jsonl"
            dpo_p = root / "dpo.jsonl"
            anchor_p = root / "anchor.jsonl"

            foundry.write_jsonl(
                sft_p,
                [
                    {"prompt": "p1", "response": "def f(): return 1", "source": "micode_local_win"},
                    {"prompt": "p2", "response": "def g(): return 2", "source": "micode_local_win"},
                    {"prompt": "p3", "response": "def h(): return 3", "source": "micode_local_win"},
                    {"prompt": "p4", "response": "def k(): return 4", "source": "micode_local_win"},
                    {"prompt": "p_big", "response": "x" * 9000, "source": "neon_escalation"},
                    {"prompt": "p_diff", "response": "diff --git a/x.py b/x.py\n+1", "source": "neon_escalation"},
                ],
            )
            foundry.write_jsonl(
                mt_p,
                [{"prompt": "mt1", "chosen": "ok_mt", "rejected": "bad_mt", "source": "multiturn_git_sandbox_grpo"}],
            )
            foundry.write_jsonl(
                dpo_p,
                [
                    {"prompt": "d1", "chosen": "c1", "rejected": "r1", "source": "micode_first_escalation"},
                    {"prompt": "d2", "chosen": "c2", "rejected": "r2", "source": "micode_first_escalation"},
                    {"prompt": "d3", "chosen": "c3", "rejected": "r3", "source": "micode_first_escalation"},
                    {"prompt": "d_diff", "chosen": "diff --git a/y b/y\n+2", "rejected": "bad", "source": "micode_first_escalation"},
                ],
            )
            foundry.write_jsonl(anchor_p, [{"prompt": "a1", "response": "ar1"}])

            out_dir = root / "out"
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = foundry.cmd_bundle(
                    argparse.Namespace(
                        out_dir=str(out_dir),
                        sft_jsonl=str(sft_p),
                        dpo_jsonl=str(dpo_p),
                        multiturn_jsonl=str(mt_p),
                        toolcall_jsonl="",
                        anchor_jsonl=str(anchor_p),
                        max_sft=100,
                        max_dpo=100,
                        min_anchor_ratio=0.25,
                        max_prompt_chars=6000,
                        max_response_chars=8000,
                        skip_raw_diffs=True,
                        min_multiturn_ratio=0.40,
                    )
                )
            self.assertEqual(rc, 0)
            summary = json.loads(buf.getvalue())
            self.assertEqual(summary["skipped_oversized_count"], 1)
            self.assertEqual(summary["skipped_raw_diff_count"], 2)
            self.assertGreaterEqual(summary["multiturn_ratio_sft"], 0.40)
            self.assertGreaterEqual(summary["multiturn_ratio_dpo"], 0.40)
            self.assertGreaterEqual(summary["anchor_ratio"], 0.25)

    def test_import_verify_pass_tarball_and_install(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            ad_dir = foundry.make_synthetic_valid_adapter(root / "ad", rank=32, value=0.02)
            sha = foundry.sha256_file(ad_dir / "adapter_model.safetensors")
            (ad_dir / "colab_export_receipt.json").write_text(
                json.dumps({"adapter_model_sha256": sha}) + "\n", encoding="utf-8"
            )
            tar_p = root / "export.tar.gz"
            with tarfile.open(tar_p, "w:gz") as tf:
                for fn in ("adapter_config.json", "adapter_model.safetensors", "colab_export_receipt.json"):
                    tf.add(ad_dir / fn, arcname=fn)

            install_dir = root / "installed" / "cw-v3_3"
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = foundry.cmd_import_verify(
                    argparse.Namespace(
                        artifact=str(tar_p),
                        receipt=None,
                        install_dir=str(install_dir),
                        json=True,
                    )
                )
            self.assertEqual(rc, 0)
            out = json.loads(buf.getvalue())
            self.assertTrue(out["ok"])
            self.assertEqual(out["wrong_acc"], 0)
            self.assertEqual(out["key_count"], 320)
            self.assertTrue((install_dir / "adapter_model.safetensors").is_file())
            self.assertIn("load_lora_adapter", out["next_commands"]["cered_hot_load"])

    def test_import_verify_rejects_nan_missing_key_wrong_dtype_and_sha_mismatch(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            # 1. NaN rejection
            nan_dir = foundry.make_synthetic_valid_adapter(root / "nan_ad", rank=16, value=float("nan"))
            errs, _ = foundry.verify_adapter(nan_dir)
            self.assertTrue(any("non-finite" in e for e in errs))

            # 2. Missing key rejection
            good_dir = foundry.make_synthetic_valid_adapter(root / "good_ad", rank=16, value=0.01)
            miss_dir = root / "miss_ad"
            shutil.copytree(good_dir, miss_dir)
            parsed = foundry.parse_safetensors(miss_dir / "adapter_model.safetensors")
            parsed.pop(sorted(parsed.keys())[0])
            rebuilt = {
                k: (tuple(v["shape"]), foundry.bf16_to_float32(v["raw"]).reshape(v["shape"]))
                for k, v in parsed.items()
            }
            foundry.write_bf16_safetensors(miss_dir / "adapter_model.safetensors", rebuilt)
            errs_miss, _ = foundry.verify_adapter(miss_dir)
            self.assertTrue(any("key mismatch" in e for e in errs_miss))

            # 3. Wrong dtype (F32 instead of BF16) rejection
            f32_dir = root / "f32_ad"
            shutil.copytree(good_dir, f32_dir)
            header, blobs, offset = {}, [], 0
            for k in foundry.EXPECTED_KEYS:
                shape = [16, 16]
                raw = np.zeros(shape, dtype=np.float32).tobytes()
                header[k] = {"dtype": "F32", "shape": shape, "data_offsets": [offset, offset + len(raw)]}
                blobs.append(raw)
                offset += len(raw)
            hb = json.dumps(header, separators=(",", ":")).encode("utf-8")
            (f32_dir / "adapter_model.safetensors").write_bytes(struct.pack("<Q", len(hb)) + hb + b"".join(blobs))
            errs_dt, _ = foundry.verify_adapter(f32_dir)
            self.assertTrue(any("!= BF16" in e for e in errs_dt))

            # 4. SHA-256 mismatch rejection
            bad_rcpt = root / "bad_receipt.json"
            bad_rcpt.write_text(json.dumps({"adapter_model_sha256": "f" * 64}), encoding="utf-8")
            errs_sha, _ = foundry.verify_adapter(good_dir, bad_rcpt)
            self.assertTrue(any("SHA-256 mismatch" in e for e in errs_sha))

            # 5. Rank mismatch rejection
            cfg = json.loads((good_dir / "adapter_config.json").read_text(encoding="utf-8"))
            cfg["r"] = 32  # actual tensors are rank 16
            (good_dir / "adapter_config.json").write_text(json.dumps(cfg), encoding="utf-8")
            errs_rk, _ = foundry.verify_adapter(good_dir)
            self.assertTrue(any("rank dim" in e for e in errs_rk))


if __name__ == "__main__":
    unittest.main()
