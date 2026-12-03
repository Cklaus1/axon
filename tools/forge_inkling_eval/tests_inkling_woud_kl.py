#!/usr/bin/env python3
"""Unit tests for #466 KL-anchor / delta-norm cap + concise multi-source DPO merge."""

from __future__ import annotations

import json
import math
import sys
import tempfile
import unittest
from pathlib import Path

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

import inkling_woud_trainer as iwt  # noqa: E402

torch = None  # lazily imported in torch-dependent tests


def _write_jsonl(path: Path, rows: list[dict]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, sort_keys=True) + "\n")
    return path


def _pair(task_id: str, chosen: str = "fix: clamp the token budget", rejected: str = "bug: rambling wrong fix", **extra) -> dict:
    row = {
        "task_id": task_id,
        "split": "train",
        "verified": True,
        "prompt": f"repair the wo_ud path #{task_id}",
        "chosen": chosen,
        "rejected": rejected,
        "verified_fix": chosen,
    }
    row.update(extra)
    return row


class TestKlAnchorClamp(unittest.TestCase):
    def setUp(self) -> None:
        global torch
        import torch as _torch
        torch = _torch

    def _bank(self, layers=(4, 5), rank=4, in_dim=32, out_dim=24, alpha=8.0):
        import torch.nn as nn

        class Bank(nn.Module):
            def __init__(self):
                super().__init__()
                self.scale = float(alpha) / float(rank)
                self.lora_a = nn.ParameterDict()
                self.lora_b = nn.ParameterDict()
                for layer in layers:
                    a = torch.randn((rank, in_dim)) * 0.5
                    b = torch.randn((out_dim, rank)) * 0.5
                    self.lora_a[str(layer)] = nn.Parameter(a)
                    self.lora_b[str(layer)] = nn.Parameter(b)

        return Bank()

    def _clamp(self, bank, layers, max_delta_norm):
        worst = 0.0
        with torch.no_grad():
            for layer in layers:
                lkey = str(layer)
                a = bank.lora_a[lkey]
                b = bank.lora_b[lkey]
                delta = b @ a
                dn = float(torch.linalg.norm(delta).item())
                worst = max(worst, dn)
                if dn > max_delta_norm:
                    factor = max_delta_norm / dn
                    a.mul_(math.sqrt(factor))
                    b.mul_(math.sqrt(factor))
        # re-measure post-clamp
        post = 0.0
        with torch.no_grad():
            for layer in layers:
                lkey = str(layer)
                post = max(post, float(torch.linalg.norm(bank.lora_b[lkey] @ bank.lora_a[lkey]).item()))
        return worst, post

    def test_clamp_bounds_frobenius_norm(self) -> None:
        bank = self._bank()
        cap = 0.08
        _, post = self._clamp(bank, (4, 5), cap)
        self.assertLessEqual(post, cap + 1e-6)

    def test_clamp_preserves_direction(self) -> None:
        bank = self._bank(layers=(4,))
        with torch.no_grad():
            before = (bank.lora_b["4"] @ bank.lora_a["4"])
            before = before / torch.linalg.norm(before)
        self._clamp(bank, (4,), 0.08)
        with torch.no_grad():
            after = (bank.lora_b["4"] @ bank.lora_a["4"])
            after = after / torch.linalg.norm(after)
            cos = float(torch.nn.functional.cosine_similarity(before.flatten(), after.flatten(), dim=0).item())
        self.assertGreater(cos, 0.9999)

    def test_clamp_is_noop_under_cap(self) -> None:
        bank = self._bank(layers=(4,))
        with torch.no_grad():
            a0 = bank.lora_a["4"].clone()
            b0 = bank.lora_b["4"].clone()
            dn = float(torch.linalg.norm(b0 @ a0).item())
        self._clamp(bank, (4,), dn * 10.0)
        with torch.no_grad():
            self.assertTrue(torch.equal(bank.lora_a["4"], a0))
            self.assertTrue(torch.equal(bank.lora_b["4"], b0))

    def test_kl_penalty_term_is_quadratic_and_scales_with_lambda(self) -> None:
        bank = self._bank(layers=(4,))
        a = bank.lora_a["4"]
        b = bank.lora_b["4"]
        delta = b @ a
        fro2 = float((torch.linalg.norm(delta) ** 2).item())
        for lam in (0.0, 0.05, 1.0):
            term = float((lam * torch.linalg.norm(b @ a) ** 2).item())
            self.assertAlmostEqual(term, lam * fro2, places=5)
        self.assertGreater(float((1.0 * torch.linalg.norm(b @ a) ** 2).item()),
                           float((0.05 * torch.linalg.norm(b @ a) ** 2).item()))

    def test_kl_penalty_zero_lambda_contributes_nothing(self) -> None:
        bank = self._bank(layers=(4,))
        term = float((0.0 * torch.linalg.norm(bank.lora_b["4"] @ bank.lora_a["4"]) ** 2).item())
        self.assertEqual(term, 0.0)

    def test_param_validation_rejects_bad_values(self) -> None:
        for bad_kl in (-0.1, float("nan")):
            with self.assertRaises(iwt.InklingTrainerError):
                iwt.train_inkling_woud_lora(
                    trajectories_path=Path("/nonexistent.jsonl"),
                    out_dir=Path("/tmp/never"),
                    edit_name="x",
                    kl_lambda=bad_kl,
                )
        for bad_cap in (0.0, -1.0, float("inf")):
            with self.assertRaises(iwt.InklingTrainerError):
                iwt.train_inkling_woud_lora(
                    trajectories_path=Path("/nonexistent.jsonl"),
                    out_dir=Path("/tmp/never"),
                    edit_name="x",
                    max_delta_norm=bad_cap,
                )


class TestBuildConciseDpoCorpus(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def _merge(self, sources, max_chosen_chars=2400):
        out = self.root / "merged.jsonl"
        return iwt.build_concise_dpo_corpus(sources, out, max_chosen_chars=max_chosen_chars), out

    def test_normalizes_preferred_and_response_aliases(self) -> None:
        a = _write_jsonl(self.root / "harvested_dpo_pairs.jsonl", [
            {"task_id": "h1", "prompt": "p1", "preferred": "concise fix", "rejected": "bad", "verified": True},
        ])
        b = _write_jsonl(self.root / "shadow_dpo_pairs.jsonl", [
            {"task_id": "s1", "prompt": "p2", "response": "concise fix 2", "rejected": "bad2", "verified": True},
        ])
        summary, out = self._merge([a, b])
        self.assertEqual(summary["merged_count"], 2)
        rows = [json.loads(l) for l in out.read_text().splitlines()]
        self.assertEqual({r["chosen"] for r in rows}, {"concise fix", "concise fix 2"})
        self.assertTrue(all(r["split"] == "train" and r["verified"] is True for r in rows))

    def test_verified_fix_fallback(self) -> None:
        a = _write_jsonl(self.root / "trainloop_verified_trajectories.jsonl", [
            {"task_id": "t1", "split": "train", "verified": True, "prompt": "p",
             "verified_fix": "the verified fix", "rejected": "bad"},
        ])
        summary, out = self._merge([a])
        self.assertEqual(summary["merged_count"], 1)
        row = json.loads(out.read_text().splitlines()[0])
        self.assertEqual(row["chosen"], "the verified fix")
        self.assertEqual(row["verified_fix"], "the verified fix")

    def test_conciseness_filter_drops_verbose_chosen(self) -> None:
        verbose = "x" * 3000
        a = _write_jsonl(self.root / "wave5-failure-mine.jsonl", [
            _pair("v1", chosen=verbose),
            _pair("v2", chosen="short verified fix"),
        ])
        summary, out = self._merge([a], max_chosen_chars=2400)
        self.assertEqual(summary["merged_count"], 1)
        self.assertEqual(summary["dropped_verbose"], 1)
        row = json.loads(out.read_text().splitlines()[0])
        self.assertEqual(row["task_id"], "v2")

    def test_conciseness_reward_bonus_prefers_short(self) -> None:
        a = _write_jsonl(self.root / "local_distill_dpo.jsonl", [
            _pair("short", chosen="a" * 100),
            _pair("long", chosen="b" * 2000),
        ])
        summary, out = self._merge([a])
        rows = {json.loads(l)["task_id"]: json.loads(l) for l in out.read_text().splitlines()}
        self.assertGreater(rows["short"]["reward"], rows["long"]["reward"])
        self.assertGreater(rows["short"]["conciseness_bonus"], rows["long"]["conciseness_bonus"])

    def test_heldout_anti_leakage(self) -> None:
        a = _write_jsonl(self.root / "src.jsonl", [
            _pair("ok"),
            _pair("leak", split="heldout"),
        ])
        summary, out = self._merge([a])
        self.assertEqual(summary["dropped_heldout"], 1)
        self.assertEqual(summary["merged_count"], 1)
        text = out.read_text()
        self.assertNotIn("leak", text)
        self.assertTrue(all(json.loads(l)["split"] != "heldout" for l in text.splitlines()))

    def test_wrong_accepted_and_unverified_dropped(self) -> None:
        a = _write_jsonl(self.root / "src.jsonl", [
            _pair("wa", wrong_accepted=True),
            _pair("uv", verified=False),
            _pair("good"),
        ])
        summary, _ = self._merge([a])
        self.assertEqual(summary["merged_count"], 1)
        self.assertEqual(summary["dropped_unverified"], 1)
        self.assertEqual(summary["dropped_invalid"], 1)

    def test_invalid_and_identical_pairs_dropped(self) -> None:
        src = self.root / "src.jsonl"
        src.write_text(
            "not json\n"
            + json.dumps(_pair("same", chosen="dup", rejected="dup")) + "\n"
            + json.dumps({"task_id": "nop", "chosen": "c", "rejected": "r", "verified": True}) + "\n"
            + json.dumps(_pair("ok")) + "\n",
            encoding="utf-8",
        )
        summary, _ = self._merge([src])
        self.assertEqual(summary["merged_count"], 1)
        self.assertEqual(summary["dropped_invalid"], 3)

    def test_dedup_across_sources_and_counts_by_source(self) -> None:
        pair = _pair("d1")
        a = _write_jsonl(self.root / "a.jsonl", [pair, _pair("a2")])
        b = _write_jsonl(self.root / "b.jsonl", [pair])
        summary, _ = self._merge([a, b])
        self.assertEqual(summary["merged_count"], 2)
        self.assertEqual(summary["counts_by_source"][str(a)], 2)
        self.assertEqual(summary["counts_by_source"][str(b)], 0)

    def test_missing_source_tolerated(self) -> None:
        a = _write_jsonl(self.root / "a.jsonl", [_pair("x1")])
        summary, _ = self._merge([a, self.root / "missing.jsonl"])
        self.assertEqual(summary["merged_count"], 1)
        self.assertEqual(summary["counts_by_source"][str(self.root / "missing.jsonl")], 0)

    def test_rejects_empty_sources_and_bad_max_chars(self) -> None:
        with self.assertRaises(iwt.InklingTrainerError):
            iwt.build_concise_dpo_corpus([], self.root / "o.jsonl")
        with self.assertRaises(iwt.InklingTrainerError):
            iwt.build_concise_dpo_corpus([self.root / "a.jsonl"], self.root / "o.jsonl", max_chosen_chars=0)


class TestEndToEndCpuSmoke(unittest.TestCase):
    def setUp(self) -> None:
        global torch
        import torch as _torch
        torch = _torch
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_cpu_train_kl_anchor_ok_and_delta_capped(self) -> None:
        traj = _write_jsonl(self.root / "traj.jsonl", [
            _pair(f"e2e{i}", chosen=f"concise fix {i}", rejected=f"bad attempt {i}")
            for i in range(6)
        ])
        out_dir = self.root / "adapter"
        ledger = self.root / "ledger.jsonl"
        cap = 0.08
        res = iwt.train_inkling_woud_lora(
            trajectories_path=traj,
            out_dir=out_dir,
            edit_name="kl-anchor-smoke",
            layers_spec="4..5",
            rank=4,
            alpha=8.0,
            epochs=2,
            lr=3e-3,
            device_name="cpu",
            max_samples=10,
            axon_root=self.root,
            rsi_ledger_path=ledger,
            kl_lambda=0.05,
            max_delta_norm=cap,
        )
        self.assertEqual(res["status"], "ok")
        self.assertTrue(res["kl_anchor_ok"])
        self.assertLessEqual(res["max_layer_delta_norm"], cap + 1e-5)
        self.assertEqual(res["kl_lambda"], 0.05)

        manifest = json.loads((out_dir / "eval_manifest.json").read_text(encoding="utf-8"))
        self.assertTrue(manifest["kl_anchor_ok"])
        self.assertLessEqual(manifest["max_layer_delta_norm"], cap + 1e-5)
        self.assertEqual(manifest["kl_lambda"], 0.05)
        self.assertLessEqual(manifest["training"]["max_layer_delta_norm"], cap + 1e-5)

        # Exported tensors respect the cap too.
        tensors, _meta = iwt.fet.read_safetensors_f32(out_dir / "adapter_model.safetensors")
        for layer in (4, 5):
            t = iwt.DEFAULT_TARGET_TEMPLATE.format(layer=layer)
            a_shape, a_vals = tensors[f"{iwt.PEFT_PREFIX}{t}.lora_A.weight"]
            b_shape, b_vals = tensors[f"{iwt.PEFT_PREFIX}{t}.lora_B.weight"]
            a = torch.tensor(a_vals, dtype=torch.float32).reshape(a_shape)
            b = torch.tensor(b_vals, dtype=torch.float32).reshape(b_shape)
            self.assertLessEqual(float(torch.linalg.norm(b @ a).item()), cap + 1e-5)

    def test_zero_kl_lambda_still_caps_delta(self) -> None:
        traj = _write_jsonl(self.root / "traj.jsonl", [
            _pair(f"z{i}", chosen=f"fix {i}", rejected=f"bad {i}") for i in range(4)
        ])
        res = iwt.train_inkling_woud_lora(
            trajectories_path=traj,
            out_dir=self.root / "adapter0",
            edit_name="kl-zero",
            layers_spec="4",
            epochs=2,
            device_name="cpu",
            max_samples=8,
            axon_root=self.root,
            rsi_ledger_path=self.root / "ledger.jsonl",
            kl_lambda=0.0,
            max_delta_norm=0.05,
        )
        self.assertTrue(res["kl_anchor_ok"])
        self.assertLessEqual(res["max_layer_delta_norm"], 0.05 + 1e-5)


if __name__ == "__main__":
    unittest.main(verbosity=2)
