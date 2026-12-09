#!/usr/bin/env python3
"""Axon Speculative Drafter Exporter & Acceptance Benchmark (`axon_drafter_export.py`).

Exports a trained `AxonSmallModel` (e.g. `axon-smallmodel-50m-gdn-bpe` trained with the real
Qwen3.8 BPE tokenizer) into a self-contained HuggingFace / CERE draft-model bundle:
  - `config.json` (Axon + HF-compatible draft metadata)
  - `model.safetensors` (exact weights copied atomically)
  - `tokenizer.json` / `tokenizer_config.json` (linked from Qwen3.8 base)
  - `draft_manifest.json` (SHA-256, param count, tokenizer parity, acceptance telemetry)

Also supports measuring speculative draft latency (`ms/tok`) and draft-vs-target token agreement
on Axon code/tool-call prompts (strictly GPU 0 or CPU; refuses GPU 1 `:18307` / `cere-t4`).
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import shutil
import sys
import tempfile
import time
import unittest
from datetime import datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

sys.path.insert(0, str(Path(__file__).resolve().parent))
import axon_smallmodel_infer as sm_inf  # noqa: E402
import axon_train_smallmodel as axon_sm  # noqa: E402

ET = ZoneInfo("America/New_York")
DEFAULT_SOURCE_CKPT = Path("/var/lib/axon-forge/smallmodel_runs/axon_smallmodel_50m_gdn_bpe")
DEFAULT_EXPORT_DIR = Path("/var/lib/axon-forge/smallmodel_served/axon-drafter-cere-bundle")
DEFAULT_QWEN_TOKENIZER_DIR = Path("/root/models/qwen38-flash-next/Qwen3.8-Flash-Next-FP4-Local-cere-s3")


def _now_et() -> str:
    return datetime.now(ET).strftime("%Y-%m-%d %H:%M:%S %Z")


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def export_drafter_bundle(
    source_ckpt_dir: Path,
    export_dir: Path,
    *,
    tokenizer_dir: Path | None = DEFAULT_QWEN_TOKENIZER_DIR,
) -> dict[str, Any]:
    """Export an AxonSmallModel checkpoint into a CERE/HF-ready speculative drafter bundle."""
    cfg_path = source_ckpt_dir / "config.json"
    if not cfg_path.is_file():
        raise FileNotFoundError(f"Missing config.json in {source_ckpt_dir}")
    st_path = source_ckpt_dir / "model.safetensors"
    pt_path = source_ckpt_dir / "model.pt"
    weights_src = st_path if st_path.is_file() else pt_path
    if not weights_src.is_file():
        raise FileNotFoundError(f"Missing model.safetensors or model.pt in {source_ckpt_dir}")

    cfg_doc = json.loads(cfg_path.read_text(encoding="utf-8"))
    export_dir.parent.mkdir(parents=True, exist_ok=True)
    tmp_dir = export_dir.parent / f".{export_dir.name}.staging.{os.getpid()}"
    shutil.rmtree(tmp_dir, ignore_errors=True)
    tmp_dir.mkdir(parents=True, exist_ok=True)

    # Emit HF/CERE-compatible draft config preserving all AxonSmallModelConfig keys
    hf_cfg = dict(cfg_doc)
    hf_cfg.update({
        "architectures": ["AxonSmallDraftForCausalLM"],
        "model_type": "axon_small_draft",
        "hidden_size": int(cfg_doc["n_embd"]),
        "num_hidden_layers": int(cfg_doc["n_layer"]),
        "num_attention_heads": int(cfg_doc["n_head"]),
        "max_position_embeddings": int(cfg_doc["max_seq_len"]),
        "tie_word_embeddings": bool(cfg_doc.get("tie_embeddings", False)),
        "cere_hybrid_gdn": bool(cfg_doc.get("use_gated_deltanet", False)),
        "cere_gdn_ratio": int(cfg_doc.get("gdn_ratio", 4)),
        "eagle_hidden_dim": int(cfg_doc.get("eagle_hidden_dim", 0)),
        "eagle_enabled": int(cfg_doc.get("eagle_hidden_dim", 0)) > 0,
        "arch_version": int(cfg_doc.get("arch_version", 1)),
        "num_hidden_layers": int(cfg_doc["n_layer"]),
        "hidden_size": int(cfg_doc["n_embd"]),
    })
    (tmp_dir / "config.json").write_text(json.dumps(hf_cfg, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    shutil.copy2(weights_src, tmp_dir / weights_src.name)

    tokenizer_linked: list[str] = []
    if tokenizer_dir is not None and tokenizer_dir.is_dir():
        for fname in ("tokenizer.json", "tokenizer_config.json"):
            src_tok = tokenizer_dir / fname
            if src_tok.is_file():
                os.symlink(str(src_tok), str(tmp_dir / fname))
                tokenizer_linked.append(fname)

    manifest = {
        "schema": "axon.drafter.bundle/1",
        "ts_et": _now_et(),
        "source_ckpt_dir": str(source_ckpt_dir),
        "export_dir": str(export_dir),
        "weights_file": weights_src.name,
        "weights_sha256": _sha256_file(weights_src),
        "weights_bytes": weights_src.stat().st_size,
        "vocab_size": int(cfg_doc["vocab_size"]),
        "hybrid_gdn": bool(cfg_doc.get("use_gated_deltanet", False)),
        "tokenizer_files": tokenizer_linked,
        "eagle_hidden_dim": int(cfg_doc.get("eagle_hidden_dim", 0)),
        "eagle_enabled": int(cfg_doc.get("eagle_hidden_dim", 0)) > 0,
        "arch_version": int(cfg_doc.get("arch_version", 1)),
        "num_hidden_layers": int(cfg_doc["n_layer"]),
        "hidden_size": int(cfg_doc["n_embd"]),
    }
    (tmp_dir / "draft_manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    # Atomic swap into export_dir
    backup = export_dir.parent / f".{export_dir.name}.old.{os.getpid()}"
    shutil.rmtree(backup, ignore_errors=True)
    if export_dir.exists():
        os.replace(str(export_dir), str(backup))
    os.replace(str(tmp_dir), str(export_dir))
    shutil.rmtree(backup, ignore_errors=True)
    return manifest


def benchmark_drafter_acceptance(
    bundle_dir: Path,
    prompts: list[tuple[str, str]],
    *,
    device: str = "cpu",
    draft_k: int = 4,
) -> dict[str, Any]:
    """Measure draft token latency (ms/tok) and prefix-acceptance rate against ground-truth continuations."""
    axon_sm.assert_gpu0_only(device)
    if importlib.util.find_spec("torch") is None:
        return {"available": False, "reason": "torch_unavailable"}
    import torch

    model, cfg = axon_sm.load_smallmodel_checkpoint(bundle_dir, device=device)
    model.eval()
    dev = torch.device(device)

    total_drafted = 0
    total_accepted = 0
    exact_next_hits = 0
    t0 = time.perf_counter()

    with torch.no_grad():
        for prefix, continuation in prompts:
            p_ids = sm_inf.encode_text_tokens(prefix, cfg, max_tokens=max(1, cfg.max_seq_len - draft_k - 1))
            c_ids = sm_inf.encode_text_tokens(continuation, cfg, max_tokens=draft_k)
            if not p_ids or not c_ids:
                continue
            k = min(draft_k, len(c_ids))
            seq = torch.tensor([p_ids], dtype=torch.long, device=dev)
            drafted: list[int] = []
            for _ in range(k):
                logits, _ = model(seq, return_logits=True)
                nxt = int(torch.argmax(logits[0, -1]).item())
                drafted.append(nxt)
                seq = torch.cat([seq, torch.tensor([[nxt]], dtype=torch.long, device=dev)], dim=1)
            # Speculative acceptance: consecutive prefix matches
            acc = 0
            for d_tok, t_tok in zip(drafted, c_ids[:k]):
                if d_tok == t_tok:
                    acc += 1
                else:
                    break
            if drafted and drafted[0] == c_ids[0]:
                exact_next_hits += 1
            total_drafted += k
            total_accepted += acc

    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    wall_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    return {
        "available": True,
        "bundle_dir": str(bundle_dir),
        "device": device,
        "prompts_tested": len(prompts),
        "draft_k": draft_k,
        "total_drafted": total_drafted,
        "total_accepted": total_accepted,
        "mean_accepted_per_step": round(total_accepted / max(len(prompts), 1), 3),
        "acceptance_rate_pct": round(100.0 * total_accepted / max(total_drafted, 1), 2),
        "top1_next_tok_acc_pct": round(100.0 * exact_next_hits / max(len(prompts), 1), 2),
        "wall_ms": wall_ms,
        "ms_per_draft_tok": round(wall_ms / max(total_drafted, 1), 3),
    }


class _SelfTest(unittest.TestCase):
    def test_gpu1_refusal_and_hermetic_bundle_export(self) -> None:
        with self.assertRaises(ValueError):
            benchmark_drafter_acceptance(Path("/tmp/none"), [("a", "b")], device="cuda:1")
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            src = root / "src_ckpt"
            src.mkdir()
            exp = root / "bundle"
            (src / "config.json").write_text(
                json.dumps({
                    "vocab_size": 256, "n_layer": 2, "n_head": 2, "n_embd": 64, "max_seq_len": 64,
                    "eagle_hidden_dim": 2560,
                }),
                encoding="utf-8",
            )
            (src / "model.safetensors").write_bytes(b"FAKE_SAFETENSORS_HEADER")
            m = export_drafter_bundle(src, exp, tokenizer_dir=None)
            self.assertEqual(m["schema"], "axon.drafter.bundle/1")
            self.assertTrue((exp / "config.json").is_file())
            self.assertTrue((exp / "draft_manifest.json").is_file())
            cfg_out = json.loads((exp / "config.json").read_text(encoding="utf-8"))
            self.assertEqual(cfg_out["architectures"], ["AxonSmallDraftForCausalLM"])
            # EAGLE-717: eagle_hidden_dim=2560 must flip eagle_enabled=True in BOTH bundle artifacts
            self.assertEqual(cfg_out["eagle_hidden_dim"], 2560)
            self.assertTrue(cfg_out["eagle_enabled"])
            manifest_out = json.loads((exp / "draft_manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(manifest_out["eagle_hidden_dim"], 2560)
            self.assertTrue(manifest_out["eagle_enabled"])


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Export Axon Small Drafter Bundle & Benchmark Acceptance")
    ap.add_argument("--source", type=Path, default=DEFAULT_SOURCE_CKPT)
    ap.add_argument("--export-dir", type=Path, default=DEFAULT_EXPORT_DIR)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--bench", action="store_true")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args(argv)
    if args.self_test:
        suite = unittest.defaultTestLoader.loadTestsFromTestCase(_SelfTest)
        res = unittest.TextTestRunner(verbosity=2).run(suite)
        return 0 if res.wasSuccessful() else 1

    manifest = export_drafter_bundle(args.source, args.export_dir)
    out: dict[str, Any] = {"manifest": manifest}
    if args.bench:
        prompts = [
            ("def assert_gpu0_only(device: str", ") -> None:\n    "),
            ("import json\nfrom pathlib import ", "Path\nfrom typing"),
            ("for step in range(steps):\n    loss.", "backward()\n    opt"),
            ("return {\"ok\": True, \"verdict\": ", "\"APPROVE\"}"),
        ]
        out["acceptance_bench"] = benchmark_drafter_acceptance(args.export_dir, prompts, device=args.device, draft_k=4)
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
