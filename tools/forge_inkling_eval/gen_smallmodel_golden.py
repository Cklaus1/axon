#!/usr/bin/env python3
"""Generate a tiny synthetic AxonSmallModel checkpoint + reference decision probabilities.

Used by the Rust golden test in `crates/axon-metal/src/smallmodel_infer.rs` (test module).
Deterministic: fixed seed, fixed config, fixed byte input.
"""
import json
import struct
import sys
from pathlib import Path

import numpy as np
import torch

# --- tiny config (must be supported by the native engine) ---
CFG = {
    "vocab_size": 256,
    "n_layer": 4,
    "n_head": 2,
    "n_embd": 64,
    "max_seq_len": 64,
    "ve_rank": 32,
    "rope_base": 10000.0,
    "use_qk_norm": True,
    "use_unet_skips": True,
    "use_value_embeds": True,
    "use_relu_squared": True,
    "use_gated_deltanet": False,
    "use_swiglu": False,
    "eagle_hidden_dim": 0,
    "tie_embeddings": True,
    "num_decision_classes": 3,
    "decision_labels": ["A", "B", "C"],
    "tokenizer_path": None,
}

SEED = 1234
INPUT_BYTES = bytes(range(0, 40))  # 40-byte deterministic input


def build_model():
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from axon_train_smallmodel import AxonSmallModelConfig, build_axon_smallmodel

    cfg = AxonSmallModelConfig(**CFG)
    torch.manual_seed(SEED)
    model = build_axon_smallmodel(cfg)
    return model, cfg


def make_safetensors(tensors: dict, path: Path):
    """Write a minimal safetensors file (F32 only) from a {name: np.float32 array} dict."""
    header = {}
    data_parts = []
    offset = 0
    for name in sorted(tensors):
        arr = np.ascontiguousarray(tensors[name], dtype=np.float32)
        raw = arr.tobytes()
        header[name] = {"dtype": "F32", "shape": list(arr.shape), "data_offsets": [offset, offset + len(raw)]}
        data_parts.append(raw)
        offset += len(raw)
    header_bytes = json.dumps(header).encode("utf-8")
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(header_bytes)))
        f.write(header_bytes)
        for part in data_parts:
            f.write(part)


def main(out_dir: Path):
    out_dir.mkdir(parents=True, exist_ok=True)
    model, cfg = build_model()

    # Export weights as float32 tensors matching the checkpoint layout.
    tensors = {}

    def add(name, t):
        tensors[name] = t.detach().cpu().numpy()

    add("wte.weight", model.wte.weight)
    if model.ve_emb is not None:
        add("ve_emb.weight", model.ve_emb.weight)
    if model.skip_weights is not None:
        add("skip_weights", model.skip_weights)
    for i, blk in enumerate(model.blocks):
        add(f"blocks.{i}.attn.qkv.weight", blk.attn.qkv.weight)
        add(f"blocks.{i}.attn.o_proj.weight", blk.attn.o_proj.weight)
        if blk.attn.ve_up is not None:
            add(f"blocks.{i}.attn.ve_up.weight", blk.attn.ve_up.weight)
        if blk.attn.ve_lambda is not None:
            add(f"blocks.{i}.attn.ve_lambda", blk.attn.ve_lambda)
        add(f"blocks.{i}.mlp.fc.weight", blk.mlp.fc.weight)
        add(f"blocks.{i}.mlp.proj.weight", blk.mlp.proj.weight)
    add("decision_head.weight", model.decision_head.weight)
    add("decision_head.bias", model.decision_head.bias)

    make_safetensors(tensors, out_dir / "model.safetensors")

    # Reference decision probabilities for the fixed input.
    ids = torch.tensor([b % cfg.vocab_size for b in INPUT_BYTES], dtype=torch.long).unsqueeze(0)
    with torch.no_grad():
        logits = model.forward_decision(ids)
        probs = torch.softmax(logits, dim=-1).squeeze(0)

    # Reference calibration defaults (temperature 1.0, zero bias) -> identity.
    ref = {
        "config": CFG,
        "input_bytes_hex": INPUT_BYTES.hex(),
        "probs": [float(p) for p in probs],
    }
    (out_dir / "golden.json").write_text(json.dumps(ref, indent=2))
    print(f"wrote {out_dir}/model.safetensors and golden.json")
    print("reference probs:", ref["probs"])


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else Path("/tmp/axon_smallmodel_golden"))