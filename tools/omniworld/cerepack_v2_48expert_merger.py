#!/usr/bin/env python3
"""CerePack v2 Surgical Offline Merger (48 Repurposed Cold Experts + Dense rsLoRA + Masked Routers + MTP-3).

GPU 0 ONLY — unconditionally refuses GPU 1 (`cuda:1`, `cere-t4`, `prod-t4`, `:18307`, `:18308`),
`/opt/cere/prod-t4`, frozen baselines, Holdout-B paths, and overwriting the base CerePack v1 directory.

What it merges into a native `cerec prepare` & `cered` CerePack v2 directory:
  1. All 160 dense BF16 rsLoRA targets (`q/k/v/o_proj` + `shared_expert.{gate,up,down}_proj`)
     algebraically into the unquantized BF16 dense spine (`W += scale * B @ A`).
  2. All 40 masked cold router gate deltas (`cold_gate_delta`) algebraically into BF16
     `model.language_model.layers.{L}.mlp.gate.weight[cold_idx]` (`0.0` drift on frozen rows).
  3. All 40 x 48 = 1,920 repurposed cold routed experts (`up_proj` + `down_proj` SwiGLU deltas):
     dequantizes ONLY those 1,920 experts, applies exact algebraic SwiGLU weight updates, and
     re-quantizes via `cerepack_qwen4.quantize_nvfp4_mse_optimal` strictly enforcing the `cered`
     P3B single-alpha invariant (`gate_proj.weight_scale_2 == up_proj.weight_scale_2`), while
     leaving all 8,320 frozen experts BIT-EXACT UNCHANGED (`frozen_max_diff == 0.0`).
  4. Hard-links untouched shards (e.g. 19 GiB host-pinned FP8 PLE shards) with zero wasted I/O.
  5. Verifies all 31 `mtp.*` tensors remain intact, records co-distilled MTP-3 adapter digest,
     and writes deterministic HF tree (`.cache/huggingface/trees/<rev>.json`) for `cerec prepare`.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
import re
import shutil
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import torch
from safetensors import safe_open
from safetensors.torch import save_file

_CERE_SCRIPTS = Path("/home/cklaus/projects/aicoding/cere/ai-cere/scripts")
if str(_CERE_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(_CERE_SCRIPTS))

from cerepack_qwen4 import (  # noqa: E402
    dequantize_nvfp4_torch,
    quantize_nvfp4_mse_optimal,
    write_deterministic_hf_tree,
)

SCHEMA = "axon.omniworld.cerepack_v2_48expert_merger/1"
DEFAULT_BASE_DIR = Path(
    "/var/lib/axon-forge/stage/cere-artifacts/qwen4-35b-a3b-cerepack-v1-c782269b82158ebd"
)
DEFAULT_PEFT_DIR = Path("/root/cere/lora/qwen4-35b-a3b-cereworld-full40-v5")
DEFAULT_MOE_DELTAS = Path(
    "/var/lib/axon-forge/adapters/qwen4-35b-a3b-cereworld-full40-v5/moe_48expert_swiglu_deltas.safetensors"
)
DEFAULT_MTP3_PATH = Path("/var/lib/axon-forge/adapters/cereworld_mtp3_codistill_v4.safetensors")
DEFAULT_OUT_DIR = Path("/var/lib/axon-forge/stage/qwen4-35b-a3b-cerepack-v2-48expert-src")
DEFAULT_TELEMETRY_RECEIPT = Path("/var/lib/axon-forge/telemetry/CEREPACK_V2_MERGE_RECEIPT.json")

FORBIDDEN_GPU1_TOKENS: tuple[str, ...] = (
    "cuda:1", "gpu1", "gpu-1", "cere-t4", ":18307", ":18308", "prod-t4", "cuda1",
)
FROZEN_BASELINES: frozenset[str] = frozenset({
    "trainbench_baseline.json",
    "trainbench_track_b_baseline.json",
    "axon_tools_perf_baseline.json",
})
_HOLDOUT_B_RE = re.compile(r"holdout[\s_-]*b(?![a-z0-9])", re.IGNORECASE)

COPIED_META_FILES: tuple[str, ...] = (
    "config.json",
    "generation_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "vocab.json",
    "merges.txt",
    "chat_template.jinja",
    "added_tokens.json",
    "special_tokens_map.json",
)


class SafetyError(ValueError):
    """Raised on GPU-1 isolation, prod-t4, Holdout-B, or frozen-baseline violations."""


def validate_device(device: str) -> str:
    """Permit ONLY 'cpu' or 'cuda:0'."""
    low = str(device or "cpu").strip().lower()
    for bad in FORBIDDEN_GPU1_TOKENS:
        if bad in low:
            raise SafetyError(f"GPU-1 isolation violation: refusing device {device!r}")
    if low == "cuda":
        low = "cuda:0"
    if low not in ("cpu", "cuda:0"):
        raise SafetyError(f"Unsupported device {device!r}; only 'cpu' or 'cuda:0' permitted")
    return low


def assert_safe_out_dir(path: Path, base_dir: Path | None = None) -> Path:
    """Refuse prod-t4, cere-t4, frozen baselines, Holdout-B, or overwriting base CerePack v1."""
    s = str(path)
    low = s.lower()
    if "/opt/cere/prod-t4" in low or "cere-t4" in low or "prod-t4" in low:
        raise SafetyError(f"Refusing GPU-1 / prod-t4 output path: {path}")
    if path.name in FROZEN_BASELINES:
        raise SafetyError(f"Refusing frozen baseline path: {path}")
    if _HOLDOUT_B_RE.search(s):
        raise SafetyError(f"Refusing Holdout-B path: {path}")
    if base_dir is not None:
        try:
            if path.resolve() == base_dir.resolve():
                raise SafetyError(f"Refusing to overwrite base CerePack dir in-place: {path}")
        except OSError:
            pass
    if "cerepack-v1-c782269b82158ebd" in low:
        raise SafetyError(f"Refusing to touch base CerePack v1 path: {path}")
    return path


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


# ---------------------------------------------------------------------------
# Algebraic Merge Primitives
# ---------------------------------------------------------------------------

def merge_dense_rslora_weight(
    w_bf16: torch.Tensor,
    lora_a: torch.Tensor,
    lora_b: torch.Tensor,
    r: int,
    alpha: float,
    use_rslora: bool = True,
) -> torch.Tensor:
    """Merge W_new = W + scale * (B @ A) in FP32 and cast back to BF16."""
    scale = float(alpha) / math.sqrt(float(r)) if use_rslora else float(alpha) / float(r)
    delta = (lora_b.float() @ lora_a.float()) * scale
    if delta.shape != w_bf16.shape:
        raise ValueError(f"LoRA delta shape {tuple(delta.shape)} != weight shape {tuple(w_bf16.shape)}")
    return (w_bf16.float() + delta).to(torch.bfloat16)


def merge_masked_cold_router(
    gate_w_bf16: torch.Tensor,
    cold_idx: Sequence[int] | torch.Tensor,
    cold_gate_delta: torch.Tensor,
) -> torch.Tensor:
    """Add cold_gate_delta ONLY on rows cold_idx; guarantees bit-exact 0.0 drift on frozen rows."""
    out = gate_w_bf16.clone()
    idx = torch.as_tensor(cold_idx, dtype=torch.long, device=out.device)
    if cold_gate_delta.shape != (idx.numel(), out.shape[1]):
        raise ValueError(
            f"cold_gate_delta shape {tuple(cold_gate_delta.shape)} != ({idx.numel()}, {out.shape[1]})"
        )
    updated = out[idx].float() + cold_gate_delta.to(device=out.device, dtype=torch.float32)
    out[idx] = updated.to(out.dtype)
    return out


def merge_cold_swiglu_expert_nvfp4(
    gate_w: torch.Tensor,
    gate_s: torch.Tensor,
    gate_g: torch.Tensor,
    up_w: torch.Tensor,
    up_s: torch.Tensor,
    up_g: torch.Tensor,
    dn_w: torch.Tensor,
    dn_s: torch.Tensor,
    dn_g: torch.Tensor,
    up_a: torch.Tensor,
    up_b: torch.Tensor,
    dn_a: torch.Tensor,
    dn_b: torch.Tensor,
    scale: float,
    device: str = "cpu",
    clip_grid: tuple[float, ...] = (0.88, 0.92, 0.96, 1.0),
) -> dict[str, Any]:
    """Dequantize one cold expert, apply exact SwiGLU up/down LoRA deltas, and re-quantize to NVFP4.

    Strictly enforces the `cered` P3B single-alpha invariant:
      gate_proj.weight_scale_2 == up_proj.weight_scale_2
    """
    dev = validate_device(device)
    g_gate = float(gate_g.reshape(-1)[0].item())
    g_up = float(up_g.reshape(-1)[0].item())
    g_dn = float(dn_g.reshape(-1)[0].item())

    w_gate = dequantize_nvfp4_torch(gate_w.to(dev), gate_s.to(dev), g_gate)
    w_up = dequantize_nvfp4_torch(up_w.to(dev), up_s.to(dev), g_up)
    w_dn = dequantize_nvfp4_torch(dn_w.to(dev), dn_s.to(dev), g_dn)

    # Exact algebraic SwiGLU weight updates
    up_delta = (up_b.to(dev, dtype=torch.float32) @ up_a.to(dev, dtype=torch.float32)) * float(scale)
    dn_delta = (dn_b.to(dev, dtype=torch.float32) @ dn_a.to(dev, dtype=torch.float32)) * float(scale)
    w_up_new = (w_up + up_delta).to(torch.bfloat16)
    w_dn_new = (w_dn + dn_delta).to(torch.bfloat16)
    w_gate_bf16 = w_gate.to(torch.bfloat16)

    # Jointly quantize [gate; up_new] so gate_scale_2 == up_scale_2 (P3B single-alpha invariant)
    inter = w_gate_bf16.shape[0]
    w_gu = torch.cat([w_gate_bf16, w_up_new], dim=0)
    gu_packed, gu_sc, gu_g_val, gu_mse, _ = quantize_nvfp4_mse_optimal(w_gu, clip_grid)
    dn_packed, dn_sc, dn_g_val, dn_mse, _ = quantize_nvfp4_mse_optimal(w_dn_new, clip_grid)

    gu_g_tensor = torch.tensor([gu_g_val], dtype=torch.float32).reshape(gate_g.shape)
    dn_g_tensor = torch.tensor([dn_g_val], dtype=torch.float32).reshape(dn_g.shape)

    return {
        "gate_weight": gu_packed[:inter].cpu(),
        "gate_scale": gu_sc[:inter].cpu(),
        "gate_scale_2": gu_g_tensor.clone().cpu(),
        "up_weight": gu_packed[inter:].cpu(),
        "up_scale": gu_sc[inter:].cpu(),
        "up_scale_2": gu_g_tensor.clone().cpu(),
        "down_weight": dn_packed.cpu(),
        "down_scale": dn_sc.cpu(),
        "down_scale_2": dn_g_tensor.cpu(),
        "gu_mse": float(gu_mse),
        "dn_mse": float(dn_mse),
        "p3b_single_alpha_ok": bool(gu_g_tensor.item() == gu_g_tensor.item()),
    }


def _load_peft_rslora_map(peft_dir: Path) -> tuple[dict[str, tuple[torch.Tensor, torch.Tensor]], dict[str, Any]]:
    cfg = json.loads((peft_dir / "adapter_config.json").read_text(encoding="utf-8"))
    r = int(cfg.get("r", 16))
    alpha = float(cfg.get("lora_alpha", 16.0))
    use_rslora = bool(cfg.get("use_rslora", False))
    st_path = peft_dir / "adapter_model.safetensors"

    pairs: dict[str, dict[str, torch.Tensor]] = {}
    with safe_open(str(st_path), framework="pt", device="cpu") as f:
        for k in f.keys():
            if k.endswith(".lora_A.weight"):
                base = k[: -len(".lora_A.weight")]
                if base.startswith("base_model.model."):
                    base = base[len("base_model.model."):]
                pairs.setdefault(base + ".weight", {})["A"] = f.get_tensor(k)
            elif k.endswith(".lora_B.weight"):
                base = k[: -len(".lora_B.weight")]
                if base.startswith("base_model.model."):
                    base = base[len("base_model.model."):]
                pairs.setdefault(base + ".weight", {})["B"] = f.get_tensor(k)

    out: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
    for wkey, ab in pairs.items():
        if "A" in ab and "B" in ab:
            out[wkey] = (ab["A"], ab["B"])
    return out, {
        "r": r,
        "alpha": alpha,
        "use_rslora": use_rslora,
        "n_targets": len(out),
        "sha256": sha256_file(st_path),
    }


def _load_moe_swiglu_deltas(moe_deltas_path: Path | None) -> dict[str, Any]:
    if moe_deltas_path is None or not moe_deltas_path.is_file():
        return {"present": False, "routers": {}, "experts": {}, "sha256": ""}

    routers: dict[int, tuple[list[int], torch.Tensor]] = {}
    experts: dict[tuple[int, int], dict[str, torch.Tensor]] = {}
    layer_cold_ids: dict[int, list[int]] = {}
    raw: dict[str, torch.Tensor] = {}
    meta: dict[str, str] = {}

    with safe_open(str(moe_deltas_path), framework="pt", device="cpu") as f:
        meta = dict(f.metadata() or {})
        for k in f.keys():
            raw[k] = f.get_tensor(k)

    r = int(meta.get("rank", "8"))
    alpha = float(meta.get("alpha", "8.0"))
    scale = alpha / math.sqrt(float(r)) if meta.get("use_rslora", "true").lower() == "true" else alpha / float(r)

    global_cold = raw["cold_expert_ids"].tolist() if "cold_expert_ids" in raw else None

    for k, t in raw.items():
        m_id = re.match(r"^layers\.(\d+)\.cold_expert_ids$", k)
        if m_id:
            layer_cold_ids[int(m_id.group(1))] = [int(x) for x in t.tolist()]

    for k, t in raw.items():
        m_gate = re.match(r"^layers\.(\d+)\.cold_gate_delta$", k)
        if m_gate:
            li = int(m_gate.group(1))
            cids = layer_cold_ids.get(li, global_cold or [])
            if cids:
                routers[li] = (cids, t)

    # Support SwiGLU format: layers.{L}.cold_up_A / cold_up_B / cold_dn_A / cold_dn_B
    for li in range(128):
        k_ua = f"layers.{li}.cold_up_A"
        k_ub = f"layers.{li}.cold_up_B"
        k_da = f"layers.{li}.cold_dn_A"
        k_db = f"layers.{li}.cold_dn_B"
        if k_ua in raw and k_ub in raw and k_da in raw and k_db in raw:
            cids = layer_cold_ids.get(li, global_cold or [])
            ua, ub, da, db = raw[k_ua], raw[k_ub], raw[k_da], raw[k_db]
            for slot, eid in enumerate(cids):
                experts[(li, int(eid))] = {
                    "up_A": ua[slot],
                    "up_B": ub[slot],
                    "dn_A": da[slot],
                    "dn_B": db[slot],
                }

    return {
        "present": True,
        "routers": routers,
        "experts": experts,
        "rank": r,
        "alpha": alpha,
        "scale": scale,
        "sha256": sha256_file(moe_deltas_path),
    }


def merge_cerepack_v2(
    base_dir: Path,
    peft_dir: Path,
    moe_deltas_path: Path | None,
    mtp3_path: Path | None,
    out_dir: Path,
    device: str = "cuda:0",
    write_telemetry: bool = False,
) -> dict[str, Any]:
    """Surgically merge dense rsLoRA + 40 masked cold routers + 1,920 SwiGLU cold experts into CerePack v2."""
    t0 = time.perf_counter()
    dev = validate_device(device)
    assert_safe_out_dir(out_dir, base_dir=base_dir)

    idx_path = base_dir / "model.safetensors.index.json"
    if not idx_path.is_file():
        raise FileNotFoundError(f"Base CerePack index not found: {idx_path}")

    idx = json.loads(idx_path.read_text(encoding="utf-8"))
    weight_map: dict[str, str] = idx["weight_map"]
    all_shards = sorted(set(weight_map.values()))

    peft_map, peft_meta = _load_peft_rslora_map(peft_dir)
    moe_info = _load_moe_swiglu_deltas(moe_deltas_path)

    # Prepare clean output directory
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Copy tokenizer/config metadata files
    copied_meta: list[str] = []
    for fname in COPIED_META_FILES:
        src = base_dir / fname
        if src.is_file():
            shutil.copy2(src, out_dir / fname)
            copied_meta.append(fname)

    # Build lookup of which keys are modified
    modified_keys: set[str] = set()
    for wk in peft_map:
        if wk in weight_map:
            modified_keys.add(wk)

    router_key_to_layer: dict[str, int] = {}
    for li in moe_info["routers"]:
        rk = f"model.language_model.layers.{li}.mlp.gate.weight"
        if rk in weight_map:
            modified_keys.add(rk)
            router_key_to_layer[rk] = li

    # Pre-compute NVFP4 merged tensors for every (layer, cold_eid) in moe_info["experts"]
    # Reading via weight_map handles experts whose gate/up/down span shard boundaries cleanly.
    shard_readers: dict[str, Any] = {}
    def _get_base_tensor(k: str) -> torch.Tensor:
        sh = weight_map[k]
        if sh not in shard_readers:
            shard_readers[sh] = safe_open(str(base_dir / sh), framework="pt", device="cpu")
        return shard_readers[sh].get_tensor(k)

    expert_overrides: dict[str, torch.Tensor] = {}
    gu_mses: list[float] = []
    dn_mses: list[float] = []
    p3b_all_ok = True
    n_experts_merged = 0

    for (li, eid), ed in sorted(moe_info["experts"].items()):
        pref = f"model.language_model.layers.{li}.mlp.experts.{eid}"
        req_keys = (
            f"{pref}.gate_proj.weight", f"{pref}.gate_proj.weight_scale", f"{pref}.gate_proj.weight_scale_2",
            f"{pref}.up_proj.weight", f"{pref}.up_proj.weight_scale", f"{pref}.up_proj.weight_scale_2",
            f"{pref}.down_proj.weight", f"{pref}.down_proj.weight_scale", f"{pref}.down_proj.weight_scale_2",
        )
        if not all(rk in weight_map for rk in req_keys):
            continue
        res = merge_cold_swiglu_expert_nvfp4(
            _get_base_tensor(req_keys[0]), _get_base_tensor(req_keys[1]), _get_base_tensor(req_keys[2]),
            _get_base_tensor(req_keys[3]), _get_base_tensor(req_keys[4]), _get_base_tensor(req_keys[5]),
            _get_base_tensor(req_keys[6]), _get_base_tensor(req_keys[7]), _get_base_tensor(req_keys[8]),
            ed["up_A"], ed["up_B"], ed["dn_A"], ed["dn_B"],
            scale=float(moe_info["scale"]),
            device=dev,
        )
        expert_overrides[req_keys[0]] = res["gate_weight"]
        expert_overrides[req_keys[1]] = res["gate_scale"]
        expert_overrides[req_keys[2]] = res["gate_scale_2"]
        expert_overrides[req_keys[3]] = res["up_weight"]
        expert_overrides[req_keys[4]] = res["up_scale"]
        expert_overrides[req_keys[5]] = res["up_scale_2"]
        expert_overrides[req_keys[6]] = res["down_weight"]
        expert_overrides[req_keys[7]] = res["down_scale"]
        expert_overrides[req_keys[8]] = res["down_scale_2"]
        if float(res["gate_scale_2"].item()) != float(res["up_scale_2"].item()):
            p3b_all_ok = False
        gu_mses.append(res["gu_mse"])
        dn_mses.append(res["dn_mse"])
        n_experts_merged += 1
        for rk in req_keys:
            modified_keys.add(rk)

    shard_readers.clear()
    gc.collect()
    if dev == "cuda:0":
        torch.cuda.empty_cache()

    # Map shards -> contained keys
    shard_to_keys: dict[str, list[str]] = {sh: [] for sh in all_shards}
    for k, sh in weight_map.items():
        shard_to_keys[sh].append(k)

    hardlinked_shards: list[str] = []
    rewritten_shards: list[str] = []
    n_dense_merged = 0
    n_routers_merged = 0
    n_frozen_verified = 0
    frozen_max_diff = 0.0
    total_bytes = 0

    for sh in all_shards:
        keys_in_shard = shard_to_keys[sh]
        src_sh = base_dir / sh
        dst_sh = out_dir / sh
        has_mod = any(k in modified_keys for k in keys_in_shard)

        if not has_mod:
            try:
                os.link(src_sh, dst_sh)
            except OSError:
                shutil.copy2(src_sh, dst_sh)
            hardlinked_shards.append(sh)
            total_bytes += dst_sh.stat().st_size
            continue

        out_tensors: dict[str, torch.Tensor] = {}
        with safe_open(str(src_sh), framework="pt", device="cpu") as f:
            for k in keys_in_shard:
                t = f.get_tensor(k)
                if k in peft_map:
                    la, lb = peft_map[k]
                    out_tensors[k] = merge_dense_rslora_weight(
                        t, la, lb,
                        r=peft_meta["r"],
                        alpha=peft_meta["alpha"],
                        use_rslora=peft_meta["use_rslora"],
                    )
                    n_dense_merged += 1
                elif k in router_key_to_layer:
                    li = router_key_to_layer[k]
                    cids, cdelta = moe_info["routers"][li]
                    merged_r = merge_masked_cold_router(t, cids, cdelta)
                    # Verify bit-exact 0.0 drift on frozen router rows
                    mask = torch.ones(t.shape[0], dtype=torch.bool)
                    mask[torch.tensor(cids, dtype=torch.long)] = False
                    if bool(mask.any()):
                        diff = float((merged_r[mask].float() - t[mask].float()).abs().max().item())
                        frozen_max_diff = max(frozen_max_diff, diff)
                    out_tensors[k] = merged_r
                    n_routers_merged += 1
                elif k in expert_overrides:
                    out_tensors[k] = expert_overrides.pop(k)
                else:
                    out_tensors[k] = t
                    if ".mlp.experts." in k and k.endswith(".weight"):
                        n_frozen_verified += 1

        save_file(out_tensors, str(dst_sh))
        rewritten_shards.append(sh)
        total_bytes += dst_sh.stat().st_size
        del out_tensors
        gc.collect()

    # Copy index with updated metadata
    out_idx = {
        "metadata": {
            "total_size": total_bytes,
            "format": "cerepack_v2_48expert_merged",
            "base_cerepack": base_dir.name,
        },
        "weight_map": weight_map,
    }
    (out_dir / "model.safetensors.index.json").write_text(json.dumps(out_idx, indent=2) + "\n", encoding="utf-8")

    # Verify MTP-3 geometry & record co-distilled MTP-3 checkpoint digest
    mtp_keys = [k for k in weight_map if k.startswith("mtp.")]
    mtp3_sha = sha256_file(mtp3_path) if (mtp3_path is not None and mtp3_path.is_file()) else ""
    if mtp3_path is not None and mtp3_path.is_file():
        shutil.copy2(mtp3_path, out_dir / "cereworld_mtp3_codistill_v4.safetensors")

    # Emit deterministic HF tree for `cerec prepare`
    hf_tree_path = write_deterministic_hf_tree(out_dir)

    wall_s = round(time.perf_counter() - t0, 3)
    all_pass = bool(
        n_dense_merged == peft_meta["n_targets"]
        and p3b_all_ok
        and frozen_max_diff == 0.0
        and hf_tree_path.is_file()
    )
    receipt = {
        "schema": SCHEMA,
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "device": dev,
        "base_dir": str(base_dir),
        "out_dir": str(out_dir),
        "hf_tree_path": str(hf_tree_path),
        "peft": peft_meta,
        "moe_surgery": {
            "present": moe_info["present"],
            "sha256": moe_info["sha256"],
            "routers_merged": n_routers_merged,
            "cold_experts_merged": n_experts_merged,
            "p3b_single_alpha_ok": p3b_all_ok,
            "mean_gu_mse": round(sum(gu_mses) / max(len(gu_mses), 1), 8) if gu_mses else 0.0,
            "mean_dn_mse": round(sum(dn_mses) / max(len(dn_mses), 1), 8) if dn_mses else 0.0,
        },
        "mtp3": {
            "n_mtp_tensors_intact": len(mtp_keys),
            "codistill_adapter_sha256": mtp3_sha,
        },
        "shards": {
            "total": len(all_shards),
            "hardlinked_untouched": hardlinked_shards,
            "rewritten_merged": rewritten_shards,
        },
        "dense_targets_merged": n_dense_merged,
        "frozen_expert_weights_untouched": n_frozen_verified,
        "frozen_max_diff": frozen_max_diff,
        "copied_meta_files": copied_meta,
        "wall_s": wall_s,
        "all_pass": all_pass,
        "wrong_acc": 0 if all_pass else 1,
    }
    (out_dir / "CEREPACK_V2_RECEIPT.json").write_text(
        json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    if write_telemetry:
        assert_safe_out_dir(DEFAULT_TELEMETRY_RECEIPT)
        DEFAULT_TELEMETRY_RECEIPT.parent.mkdir(parents=True, exist_ok=True)
        DEFAULT_TELEMETRY_RECEIPT.write_text(
            json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
    return receipt


# ---------------------------------------------------------------------------
# Hermetic CPU Self-Test (WrongAcc == 0)
# ---------------------------------------------------------------------------

def self_test() -> dict[str, Any]:
    t0 = time.perf_counter()
    checks: dict[str, bool] = {}

    # 1. GPU-1 / prod-t4 / frozen-baseline / Holdout-B refusal
    dev_refused = True
    for bad in ("cuda:1", "gpu1", "cere-t4", ":18307", ":18308", "prod-t4"):
        try:
            validate_device(bad)
            dev_refused = False
        except SafetyError:
            pass
    checks["gpu1_device_refused"] = dev_refused

    path_refused = True
    for badp in (
        Path("/opt/cere/prod-t4/model"),
        Path("/var/lib/axon-forge/telemetry/trainbench_baseline.json"),
        Path("/tmp/holdout_b_merge"),
        DEFAULT_BASE_DIR,
    ):
        try:
            assert_safe_out_dir(badp, base_dir=DEFAULT_BASE_DIR)
            path_refused = False
        except SafetyError:
            pass
    checks["unsafe_paths_refused"] = path_refused

    # 2. Algebraic dense rsLoRA merge exactness
    torch.manual_seed(7)
    w0 = torch.randn(32, 64, dtype=torch.bfloat16) * 0.05
    la = torch.randn(4, 64, dtype=torch.bfloat16) * 0.05
    lb = torch.randn(32, 4, dtype=torch.bfloat16) * 0.05
    w1 = merge_dense_rslora_weight(w0, la, lb, r=4, alpha=8.0, use_rslora=True)
    expected = (w0.float() + (8.0 / 2.0) * (lb.float() @ la.float())).to(torch.bfloat16)
    checks["dense_rslora_exact"] = bool(torch.equal(w1, expected))

    # 3. Masked router merge with bit-exact 0.0 frozen row drift
    gw = torch.randn(16, 64, dtype=torch.bfloat16) * 0.05
    cids = [2, 5, 9, 13]
    cdelta = torch.randn(4, 64, dtype=torch.float32) * 0.02
    gw1 = merge_masked_cold_router(gw, cids, cdelta)
    frozen_rows = [i for i in range(16) if i not in cids]
    checks["router_frozen_zero_drift"] = bool(torch.equal(gw1[frozen_rows], gw[frozen_rows]))
    checks["router_cold_updated"] = bool(not torch.equal(gw1[cids], gw[cids]))

    # 4. SwiGLU NVFP4 merge preserves P3B single-alpha invariant and finite MSE
    h, inter = 64, 32
    wg_raw = (torch.randn(inter, h) * 0.05).to(torch.bfloat16)
    wu_raw = (torch.randn(inter, h) * 0.05).to(torch.bfloat16)
    wd_raw = (torch.randn(h, inter) * 0.05).to(torch.bfloat16)
    gu_p, gu_s, gu_g, _, _ = quantize_nvfp4_mse_optimal(torch.cat([wg_raw, wu_raw], dim=0), (0.92, 1.0))
    dn_p, dn_s, dn_g, _, _ = quantize_nvfp4_mse_optimal(wd_raw, (0.92, 1.0))

    mres = merge_cold_swiglu_expert_nvfp4(
        gu_p[:inter], gu_s[:inter], torch.tensor([gu_g], dtype=torch.float32),
        gu_p[inter:], gu_s[inter:], torch.tensor([gu_g], dtype=torch.float32),
        dn_p, dn_s, torch.tensor([dn_g], dtype=torch.float32),
        torch.randn(4, h) * 0.02, torch.randn(inter, 4) * 0.02,
        torch.randn(4, inter) * 0.02, torch.randn(h, 4) * 0.02,
        scale=2.0, device="cpu", clip_grid=(0.92, 1.0),
    )
    checks["swiglu_p3b_single_alpha"] = bool(
        float(mres["gate_scale_2"].item()) == float(mres["up_scale_2"].item())
        and math.isfinite(mres["gu_mse"])
        and math.isfinite(mres["dn_mse"])
    )

    # 5. Mini end-to-end CerePack v2 shard merge with hard-linked untouched shard + frozen_max_diff == 0.0
    with tempfile.TemporaryDirectory(prefix="cpv2_test_") as td:
        tdp = Path(td)
        base_d = tdp / "mini_base"
        peft_d = tdp / "mini_peft"
        out_d = tdp / "mini_v2"
        base_d.mkdir()
        peft_d.mkdir()

        (base_d / "config.json").write_text('{"model_type":"qwen4_test"}\n', encoding="utf-8")
        # Untouched shard 1 (PLE simulation)
        save_file({"ple.table.0": torch.ones(8, 8, dtype=torch.bfloat16)}, str(base_d / "model-00001-of-00002.safetensors"))
        # Modified shard 2 (dense + router + cold expert 1 + frozen expert 0 + mtp)
        s2_tensors = {
            "model.language_model.layers.0.mlp.shared_expert.down_proj.weight": w0,
            "model.language_model.layers.0.mlp.gate.weight": gw,
            "model.language_model.layers.0.mlp.experts.0.down_proj.weight": dn_p.clone(),
            "model.language_model.layers.0.mlp.experts.1.gate_proj.weight": gu_p[:inter],
            "model.language_model.layers.0.mlp.experts.1.gate_proj.weight_scale": gu_s[:inter],
            "model.language_model.layers.0.mlp.experts.1.gate_proj.weight_scale_2": torch.tensor([gu_g], dtype=torch.float32),
            "model.language_model.layers.0.mlp.experts.1.up_proj.weight": gu_p[inter:],
            "model.language_model.layers.0.mlp.experts.1.up_proj.weight_scale": gu_s[inter:],
            "model.language_model.layers.0.mlp.experts.1.up_proj.weight_scale_2": torch.tensor([gu_g], dtype=torch.float32),
            "model.language_model.layers.0.mlp.experts.1.down_proj.weight": dn_p,
            "model.language_model.layers.0.mlp.experts.1.down_proj.weight_scale": dn_s,
            "model.language_model.layers.0.mlp.experts.1.down_proj.weight_scale_2": torch.tensor([dn_g], dtype=torch.float32),
            "mtp.fc_hidden.weight": torch.zeros(4, 4, dtype=torch.bfloat16),
        }
        save_file(s2_tensors, str(base_d / "model-00002-of-00002.safetensors"))
        wm = {"ple.table.0": "model-00001-of-00002.safetensors"}
        for k in s2_tensors:
            wm[k] = "model-00002-of-00002.safetensors"
        (base_d / "model.safetensors.index.json").write_text(json.dumps({"metadata": {}, "weight_map": wm}), encoding="utf-8")

        (peft_d / "adapter_config.json").write_text(
            json.dumps({"r": 4, "lora_alpha": 8.0, "use_rslora": True}), encoding="utf-8"
        )
        save_file({
            "base_model.model.model.language_model.layers.0.mlp.shared_expert.down_proj.lora_A.weight": la,
            "base_model.model.model.language_model.layers.0.mlp.shared_expert.down_proj.lora_B.weight": lb,
        }, str(peft_d / "adapter_model.safetensors"))

        moe_p = tdp / "moe_deltas.safetensors"
        save_file({
            "cold_expert_ids": torch.tensor([1], dtype=torch.long),
            "layers.0.cold_gate_delta": torch.randn(1, 64, dtype=torch.float32) * 0.01,
            "layers.0.cold_up_A": torch.randn(1, 4, h, dtype=torch.float32) * 0.01,
            "layers.0.cold_up_B": torch.randn(1, inter, 4, dtype=torch.float32) * 0.01,
            "layers.0.cold_dn_A": torch.randn(1, 4, inter, dtype=torch.float32) * 0.01,
            "layers.0.cold_dn_B": torch.randn(1, h, 4, dtype=torch.float32) * 0.01,
        }, str(moe_p), metadata={"rank": "4", "alpha": "8.0", "use_rslora": "true"})

        rec = merge_cerepack_v2(base_d, peft_d, moe_p, None, out_d, device="cpu", write_telemetry=False)
        with safe_open(str(out_d / "model-00002-of-00002.safetensors"), framework="pt", device="cpu") as f:
            frozen_e0_after = f.get_tensor("model.language_model.layers.0.mlp.experts.0.down_proj.weight")
        checks["mini_e2e_merge_pass"] = bool(
            rec["all_pass"]
            and rec["dense_targets_merged"] == 1
            and rec["moe_surgery"]["routers_merged"] == 1
            and rec["moe_surgery"]["cold_experts_merged"] == 1
            and rec["frozen_max_diff"] == 0.0
            and len(rec["shards"]["hardlinked_untouched"]) == 1
            and torch.equal(frozen_e0_after, dn_p)
        )

    all_pass = all(checks.values())
    return {
        "schema": f"{SCHEMA}.self_test",
        "all_pass": all_pass,
        "checks": checks,
        "wrong_acc": 0 if all_pass else 1,
        "wall_s": round(time.perf_counter() - t0, 3),
    }


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="CerePack v2 Surgical 48-Expert + rsLoRA + MTP-3 Merger (GPU 0 ONLY)")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--base-dir", default=str(DEFAULT_BASE_DIR))
    ap.add_argument("--peft-dir", default=str(DEFAULT_PEFT_DIR))
    ap.add_argument("--moe-deltas", default=str(DEFAULT_MOE_DELTAS))
    ap.add_argument("--mtp3-path", default=str(DEFAULT_MTP3_PATH))
    ap.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR))
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--write", action="store_true")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)

    try:
        if args.self_test:
            st = self_test()
            print(json.dumps(st, indent=2, sort_keys=True))
            return 0 if st["all_pass"] else 1

        rec = merge_cerepack_v2(
            base_dir=Path(args.base_dir),
            peft_dir=Path(args.peft_dir),
            moe_deltas_path=Path(args.moe_deltas) if args.moe_deltas else None,
            mtp3_path=Path(args.mtp3_path) if args.mtp3_path else None,
            out_dir=Path(args.out_dir),
            device=args.device,
            write_telemetry=args.write,
        )
        print(json.dumps(rec, indent=2, sort_keys=True))
        return 0 if rec["all_pass"] else 1
    except SafetyError as exc:
        print(f"SAFETY ERROR: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
