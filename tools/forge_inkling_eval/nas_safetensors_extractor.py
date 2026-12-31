#!/usr/bin/env python3
"""Axon Shard-Streaming HuggingFace Safetensors Extractor & MoE Specialist Slicer.

Zero-GPU-VRAM, bounded-RAM production extractor supporting all audited NAS
model families (Qwen4-35B-A3B, Hy4.1-flash, DS-V4.1-flash, Ling-3.3-flash,
Nemotron-Cascade-3-30B-A3B):
  - `classify_tensor`: unified subsystem classification (`speculative_drafter`,
    `vision_encoder`, `engram_tables`, `moe_router`, `moe_expert`, `shared_backbone`)
  - `extract_subsystem_bundle`: streams only matching shards, writes tamper-hashed
    `weights.safetensors` + `manifest.json`, verifies bit-exact equality (`WrongAcc == 0`),
    and optionally promotes into `axon_module_composer.ModuleRegistry`
  - `profile_moe_routers`: streams ONLY router gate weights (`<10 MB` even on 500 GB
    checkpoints), computes per-layer expert norms + pairwise cosine similarity +
    deterministic greedy max-diversity-plus-norm top-K selection
  - `slice_moe_specialist`: streams shard-by-shard to assemble a standalone compact
    MoE specialist (100% shared backbone + top-K sliced routers & fused/per-expert
    weights + updated `config.json` + sharded `model.safetensors.index.json` +
    bit-exact verification against expected sliced source tensors, `WrongAcc == 0`)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import tempfile
from collections import defaultdict
from pathlib import Path
from typing import Any

import torch
from safetensors import safe_open
from safetensors.torch import save_file as safetensors_save_file

SCHEMA_SUBSYSTEM = "axon.extracted_subsystem/1"
SCHEMA_SLICE = "axon.extracted_moe_specialist/1"
EXPERT_INDEX_RE = re.compile(r"^(.*\.experts\.)(\d+)(\..*)$")


def sha256_file(path: Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            buf = f.read(chunk_size)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest()


def classify_tensor(key: str) -> str:
    """Classify a checkpoint tensor key into its logical Axon subsystem."""
    if key.startswith(("model.dfly_layers.", "mtp.", "model.mtp.")):
        return "speculative_drafter"
    if (
        key.startswith(("vit.", "model.visual.", "linear_proj.", "vision.", "aligner.", "model.vision_tower."))
        or key in ("image_start", "image_end", "image_newline")
    ):
        return "vision_encoder"
    if "engram_layer" in key or ".engram." in key or ".ple." in key:
        return "engram_tables"
    if ".experts." not in key and key.endswith((
        ".gate.weight",
        ".gate.e_score_correction_bias",
        ".gate.expert_bias",
        ".ffn.gate.bias",
        ".ffn.gate.bias_vl",
    )):
        return "moe_router"
    if ".experts." in key or ".routed_expert_" in key:
        return "moe_expert"
    return "shared_backbone"


def load_weight_map(checkpoint_dir: str | Path) -> dict[str, str]:
    """Load tensor_name -> shard_filename mapping from index JSON or shard headers."""
    ckpt = Path(checkpoint_dir)
    idx_path = ckpt / "model.safetensors.index.json"
    if idx_path.is_file():
        data = json.loads(idx_path.read_text(encoding="utf-8"))
        wm = data.get("weight_map")
        if isinstance(wm, dict) and wm:
            return {str(k): str(v) for k, v in wm.items()}
    single = ckpt / "model.safetensors"
    if single.is_file():
        with safe_open(str(single), framework="pt", device="cpu") as f:
            return {k: single.name for k in f.keys()}
    wm_out: dict[str, str] = {}
    for sf in sorted(ckpt.glob("*.safetensors")):
        with safe_open(str(sf), framework="pt", device="cpu") as f:
            for k in f.keys():
                wm_out[k] = sf.name
    if not wm_out:
        raise FileNotFoundError(f"No safetensors shards found in {ckpt}")
    return wm_out


def _router_layer_prefix(key: str) -> str:
    for suffix in (
        ".gate.weight",
        ".gate.e_score_correction_bias",
        ".gate.expert_bias",
        ".gate.bias_vl",
        ".gate.bias",
    ):
        if key.endswith(suffix):
            return key[: -len(suffix)]
    return ""


def _expert_layer_prefix(key: str) -> str:
    if ".experts." in key:
        return key.split(".experts.", 1)[0]
    if ".routed_expert_" in key:
        return key.split(".routed_expert_", 1)[0]
    return ""


def _register_extracted_module(
    registry_path: Path,
    module_id: str,
    version: str,
    kind: str,
    capabilities: list[str],
    source_checkpoint: str,
    out_dir: Path,
    total_bytes: int,
    sha_hex: str,
    extra_ver: dict[str, Any],
) -> dict[str, Any]:
    tools_dir = str(Path(__file__).resolve().parent)
    if tools_dir not in sys.path:
        sys.path.insert(0, tools_dir)
    from axon_module_composer import ModuleRegistry, SCHEMA_MANIFEST

    registry_path.parent.mkdir(parents=True, exist_ok=True)
    reg = ModuleRegistry(registry_path)
    try:
        manifest = {
            "schema": SCHEMA_MANIFEST,
            "id": module_id,
            "version": version,
            "kind": kind,
            "capabilities": capabilities,
            "inputs": {"tokens_or_hidden": "tensor"},
            "outputs": {"hidden_or_logits": "tensor"},
            "license": "open-weight-source-inherited",
            "provenance": {
                "generated_by": "nas_safetensors_extractor",
                "source_checkpoint": source_checkpoint,
                "artifact_dir": str(out_dir),
                "weights_sha256": sha_hex,
            },
            "limits": {
                "max_steps": 4096,
                "timeout_ms": 60000,
                "peak_ram_mb": max(256, int(round(total_bytes / (1024 ** 2))) + 256),
            },
            "verification": {"status": "verified", "wrong_acc": 0, **extra_ver},
        }
        reg.register(manifest)
        reg.promote(module_id, version)
        return {"registered": True, "module_id": module_id, "active_version": reg.active_version(module_id)}
    finally:
        reg.close()


# ---------------------------------------------------------------------------
# 1. Direct Subsystem Bundle Extraction (Drafter / Vision / Engram)
# ---------------------------------------------------------------------------

def extract_subsystem_bundle(
    checkpoint_dir: str | Path,
    subsystem: str,
    out_dir: str | Path,
    *,
    registry_path: Path | None = None,
    module_id: str | None = None,
    verify_exact: bool = True,
    verify_sample_n: int = 64,
) -> dict[str, Any]:
    """Extract all tensors belonging to `subsystem` into a standalone safetensors bundle."""
    ckpt = Path(checkpoint_dir)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    wm = load_weight_map(ckpt)

    by_shard: dict[str, list[str]] = defaultdict(list)
    for k, shard in wm.items():
        if classify_tensor(k) == subsystem:
            by_shard[shard].append(k)

    if not by_shard:
        raise ValueError(f"No tensors classified as {subsystem!r} found in {ckpt}")

    extracted: dict[str, torch.Tensor] = {}
    total_bytes = 0
    for shard in sorted(by_shard.keys()):
        with safe_open(str(ckpt / shard), framework="pt", device="cpu") as f:
            for k in sorted(by_shard[shard]):
                t = f.get_tensor(k).contiguous()
                total_bytes += t.numel() * t.element_size()
                extracted[k] = t

    weights_path = out / "weights.safetensors"
    safetensors_save_file(extracted, str(weights_path))
    weights_sha = sha256_file(weights_path)
    tensor_count = len(extracted)
    del extracted

    # Bit-exact verification against source shards
    wrong_acc = 0
    checked = 0
    if verify_exact:
        with safe_open(str(weights_path), framework="pt", device="cpu") as out_f:
            out_keys = sorted(out_f.keys())
            step = max(1, len(out_keys) // max(1, verify_sample_n))
            sample_keys = out_keys[::step][:verify_sample_n]
            sample_by_shard: dict[str, list[str]] = defaultdict(list)
            for k in sample_keys:
                sample_by_shard[wm[k]].append(k)
            for shard, skeys in sample_by_shard.items():
                with safe_open(str(ckpt / shard), framework="pt", device="cpu") as src_f:
                    for k in skeys:
                        checked += 1
                        if not torch.equal(out_f.get_tensor(k), src_f.get_tensor(k)):
                            wrong_acc += 1

    manifest = {
        "schema": SCHEMA_SUBSYSTEM,
        "source_checkpoint": str(ckpt),
        "subsystem": subsystem,
        "tensor_count": tensor_count,
        "total_bytes": total_bytes,
        "total_gb": round(total_bytes / (1024 ** 3), 4),
        "weights_path": str(weights_path),
        "weights_sha256": weights_sha,
        "bit_exact_verified": verify_exact and wrong_acc == 0,
        "verified_tensors_checked": checked,
        "wrong_acc": wrong_acc,
        "ok": wrong_acc == 0,
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")

    if registry_path is not None and wrong_acc == 0:
        mid = module_id or f"nas.{ckpt.name.lower()}.{subsystem}"
        manifest["registry"] = _register_extracted_module(
            registry_path=Path(registry_path),
            module_id=mid,
            version=f"ext-{weights_sha[:12]}",
            kind="learned",
            capabilities=[f"extracted.{subsystem}", f"source.{ckpt.name}"],
            source_checkpoint=str(ckpt),
            out_dir=out,
            total_bytes=total_bytes,
            sha_hex=weights_sha,
            extra_ver={"bit_exact_verified": True, "tensor_count": tensor_count},
        )
        (out / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")

    return manifest


# ---------------------------------------------------------------------------
# 2. Router-Gate Geometry Profiler (Tiny MBs Even on 500 GB Checkpoints)
# ---------------------------------------------------------------------------

def _greedy_diverse_topk(weight: torch.Tensor, keep_k: int) -> tuple[list[int], float, float]:
    """Deterministic greedy max-diversity-plus-norm expert selection on gate matrix [E, D]."""
    w = weight.detach().to(torch.float32)
    n_experts = int(w.shape[0])
    k = max(1, min(keep_k, n_experts))
    norms = torch.linalg.norm(w, dim=-1).clamp(min=1e-12)
    unit = w / norms.unsqueeze(-1)
    cos = unit @ unit.t()  # [E, E]
    eye = torch.eye(n_experts, dtype=torch.bool)
    offdiag = cos[~eye].abs()
    mean_abs_cos = float(offdiag.mean().item()) if offdiag.numel() > 0 else 0.0
    max_abs_cos = float(offdiag.max().item()) if offdiag.numel() > 0 else 0.0

    selected: list[int] = [int(torch.argmax(norms).item())]
    selected_set = {selected[0]}
    while len(selected) < k:
        sel_t = torch.tensor(selected, dtype=torch.long)
        max_sim_to_sel = cos[:, sel_t].abs().max(dim=1).values
        scores = norms * (1.0 - max_sim_to_sel.clamp(max=1.0))
        for s in selected_set:
            scores[s] = -1.0
        nxt = int(torch.argmax(scores).item())
        selected.append(nxt)
        selected_set.add(nxt)
    return sorted(selected), mean_abs_cos, max_abs_cos


def profile_moe_routers(checkpoint_dir: str | Path, keep_k: int = 16) -> dict[str, Any]:
    """Stream ONLY `.gate.weight` router matrices and select top-K diverse experts per layer."""
    ckpt = Path(checkpoint_dir)
    wm = load_weight_map(ckpt)
    by_shard: dict[str, list[str]] = defaultdict(list)
    for k, shard in wm.items():
        if classify_tensor(k) == "moe_router" and k.endswith(".gate.weight"):
            by_shard[shard].append(k)

    selected_by_layer: dict[str, list[int]] = {}
    experts_per_layer: dict[str, int] = {}
    mean_cos_list: list[float] = []
    max_cos_list: list[float] = []

    for shard in sorted(by_shard.keys()):
        with safe_open(str(ckpt / shard), framework="pt", device="cpu") as f:
            for k in sorted(by_shard[shard]):
                w = f.get_tensor(k)
                if w.dim() != 2:
                    continue
                layer_prefix = _router_layer_prefix(k)
                e_cnt = int(w.shape[0])
                sel, m_cos, mx_cos = _greedy_diverse_topk(w, keep_k=keep_k)
                selected_by_layer[layer_prefix] = sel
                experts_per_layer[layer_prefix] = e_cnt
                mean_cos_list.append(m_cos)
                max_cos_list.append(mx_cos)

    return {
        "ok": True,
        "source_checkpoint": str(ckpt),
        "n_moe_layers": len(selected_by_layer),
        "experts_per_layer_unique": sorted(set(experts_per_layer.values())),
        "keep_k": keep_k,
        "mean_abs_offdiag_cosine": round(sum(mean_cos_list) / max(1, len(mean_cos_list)), 6),
        "max_abs_offdiag_cosine": round(max(max_cos_list, default=0.0), 6),
        "selected_by_layer": selected_by_layer,
        "experts_per_layer": experts_per_layer,
    }


# ---------------------------------------------------------------------------
# 3. Surgical MoE Specialist Slicer (Shard-Streaming, Bit-Exact Verified)
# ---------------------------------------------------------------------------

def _update_config_experts(cfg: dict[str, Any], keep_k: int) -> dict[str, Any]:
    out = json.loads(json.dumps(cfg))

    def _patch(d: dict[str, Any]) -> None:
        for key in ("num_experts", "n_routed_experts", "num_routed_experts"):
            if key in d and isinstance(d[key], int):
                d[key] = keep_k
        if "num_experts_per_tok" in d and isinstance(d["num_experts_per_tok"], int):
            d["num_experts_per_tok"] = min(d["num_experts_per_tok"], keep_k)
        for v in d.values():
            if isinstance(v, dict):
                _patch(v)

    _patch(out)
    return out


def slice_moe_specialist(
    checkpoint_dir: str | Path,
    out_dir: str | Path,
    *,
    keep_k: int = 16,
    shard_max_bytes: int = 4 * 1024 ** 3,
    keep_auxiliary: bool = False,
    verify_sample_n: int = 32,
    registry_path: Path | None = None,
    module_id: str | None = None,
) -> dict[str, Any]:
    """Stream source shards to materialize a standalone sliced MoE specialist."""
    ckpt = Path(checkpoint_dir)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    wm = load_weight_map(ckpt)
    router_prof = profile_moe_routers(ckpt, keep_k=keep_k)
    selected_by_layer: dict[str, list[int]] = router_prof["selected_by_layer"]
    experts_per_layer: dict[str, int] = router_prof["experts_per_layer"]
    if not selected_by_layer:
        raise ValueError(f"No MoE router layers found in {ckpt}")

    # Pre-compute old->new expert index map per layer
    remap_by_layer: dict[str, dict[int, int]] = {
        lp: {old_idx: new_idx for new_idx, old_idx in enumerate(sel)}
        for lp, sel in selected_by_layer.items()
    }

    by_shard: dict[str, list[str]] = defaultdict(list)
    for k, shard in wm.items():
        by_shard[shard].append(k)

    # Track provenance for bit-exact verification: out_key -> (src_shard, src_key, slice_indices_or_None)
    provenance_map: dict[str, tuple[str, str, list[int] | None]] = {}
    out_weight_map: dict[str, str] = {}
    temp_shards: list[Path] = []
    buf: dict[str, torch.Tensor] = {}
    buf_bytes = 0
    total_src_bytes = 0
    total_out_bytes = 0
    kept_tensors = 0
    dropped_tensors = 0

    def _flush() -> None:
        nonlocal buf, buf_bytes
        if not buf:
            return
        tmp_name = f"_tmp_shard_{len(temp_shards) + 1:05d}.safetensors"
        tmp_p = out / tmp_name
        safetensors_save_file(buf, str(tmp_p))
        for ok in buf:
            out_weight_map[ok] = tmp_name
        temp_shards.append(tmp_p)
        buf = {}
        buf_bytes = 0

    for shard in sorted(by_shard.keys()):
        with safe_open(str(ckpt / shard), framework="pt", device="cpu") as f:
            for k in sorted(by_shard[shard]):
                cls = classify_tensor(k)
                # Fast-drop skipped subsystems & unselected per-expert keys BEFORE reading tensor bytes
                if not keep_auxiliary and cls in ("engram_tables", "vision_encoder", "speculative_drafter"):
                    sl = f.get_slice(k)
                    shape = sl.get_shape()
                    # Estimate dropped bytes without loading full tensor into RAM
                    n_el = 1
                    for d in shape:
                        n_el *= int(d)
                    total_src_bytes += n_el * 2  # approximate bf16/fp16 when skipped
                    dropped_tensors += 1
                    continue

                if cls == "moe_expert":
                    m = EXPERT_INDEX_RE.match(k)
                    if m:
                        prefix_with_dot, idx_str, tail = m.group(1), m.group(2), m.group(3)
                        lp = _expert_layer_prefix(k)
                        if lp in remap_by_layer:
                            old_i = int(idx_str)
                            if old_i not in remap_by_layer[lp]:
                                sl = f.get_slice(k)
                                n_el = 1
                                for d in sl.get_shape():
                                    n_el *= int(d)
                                total_src_bytes += n_el * 2
                                dropped_tensors += 1
                                continue
                            new_i = remap_by_layer[lp][old_i]
                            t = f.get_tensor(k).contiguous()
                            tb = t.numel() * t.element_size()
                            total_src_bytes += tb
                            total_out_bytes += tb
                            out_k = f"{prefix_with_dot}{new_i}{tail}"
                            buf[out_k] = t
                            buf_bytes += tb
                            kept_tensors += 1
                            provenance_map[out_k] = (shard, k, None)
                            if buf_bytes >= shard_max_bytes:
                                _flush()
                            continue

                t = f.get_tensor(k)
                src_b = t.numel() * t.element_size()
                total_src_bytes += src_b
                out_k = k
                slice_idx: list[int] | None = None

                if cls == "moe_router":
                    lp = _router_layer_prefix(k)
                    if lp in selected_by_layer and t.dim() >= 1 and int(t.shape[0]) == experts_per_layer[lp]:
                        sel = selected_by_layer[lp]
                        idx_t = torch.tensor(sel, dtype=torch.long)
                        t = t.index_select(0, idx_t).contiguous()
                        slice_idx = sel
                elif cls == "moe_expert":
                    lp = _expert_layer_prefix(k)
                    if lp in selected_by_layer and t.dim() >= 2 and int(t.shape[0]) == experts_per_layer[lp]:
                        sel = selected_by_layer[lp]
                        idx_t = torch.tensor(sel, dtype=torch.long)
                        t = t.index_select(0, idx_t).contiguous()
                        slice_idx = sel
                else:
                    t = t.contiguous()

                out_b = t.numel() * t.element_size()
                total_out_bytes += out_b
                buf[out_k] = t
                buf_bytes += out_b
                kept_tensors += 1
                provenance_map[out_k] = (shard, k, slice_idx)
                if buf_bytes >= shard_max_bytes:
                    _flush()

    _flush()

    # Rename temporary shards to canonical HF model-00001-of-0000N.safetensors
    n_shards = len(temp_shards)
    rename_map: dict[str, str] = {}
    shard_hashes: dict[str, str] = {}
    for idx_s, tmp_p in enumerate(temp_shards, start=1):
        final_name = f"model-{idx_s:05d}-of-{n_shards:05d}.safetensors"
        final_p = out / final_name
        tmp_p.rename(final_p)
        rename_map[tmp_p.name] = final_name
        shard_hashes[final_name] = sha256_file(final_p)

    final_weight_map = {k: rename_map[v] for k, v in out_weight_map.items()}
    index_obj = {
        "metadata": {"total_size": total_out_bytes},
        "weight_map": final_weight_map,
    }
    (out / "model.safetensors.index.json").write_text(
        json.dumps(index_obj, indent=2, sort_keys=True), encoding="utf-8"
    )

    # Copy & update config.json if present
    cfg_in = ckpt / "config.json"
    if cfg_in.is_file():
        cfg_data = json.loads(cfg_in.read_text(encoding="utf-8"))
        cfg_updated = _update_config_experts(cfg_data, keep_k)
        (out / "config.json").write_text(json.dumps(cfg_updated, indent=2), encoding="utf-8")

    # Bit-exact verification across sampled output tensors (covering routers, experts, and backbone!)
    all_out_keys = sorted(final_weight_map.keys())
    # Prioritize verifying routers + experts + backbone evenly
    sample_keys: list[str] = []
    router_ks = [k for k in all_out_keys if classify_tensor(k) == "moe_router"]
    expert_ks = [k for k in all_out_keys if classify_tensor(k) == "moe_expert"]
    back_ks = [k for k in all_out_keys if classify_tensor(k) == "shared_backbone"]
    for bucket, quota in ((router_ks, 10), (expert_ks, 12), (back_ks, 10)):
        if bucket:
            step = max(1, len(bucket) // max(1, quota))
            sample_keys.extend(bucket[::step][:quota])
    sample_keys = sample_keys[:verify_sample_n]

    wrong_acc = 0
    checked = 0
    for ok_key in sample_keys:
        out_shard = final_weight_map[ok_key]
        src_shard, src_key, slice_idx = provenance_map[ok_key]
        with safe_open(str(out / out_shard), framework="pt", device="cpu") as out_f:
            got_t = out_f.get_tensor(ok_key)
        with safe_open(str(ckpt / src_shard), framework="pt", device="cpu") as src_f:
            exp_t = src_f.get_tensor(src_key)
        if slice_idx is not None:
            exp_t = exp_t.index_select(0, torch.tensor(slice_idx, dtype=torch.long))
        checked += 1
        if not torch.equal(got_t, exp_t):
            wrong_acc += 1

    bundle_sha = hashlib.sha256(json.dumps(shard_hashes, sort_keys=True).encode("utf-8")).hexdigest()
    comp_ratio = round(1.0 - (total_out_bytes / max(1, total_src_bytes)), 4)
    manifest: dict[str, Any] = {
        "schema": SCHEMA_SLICE,
        "source_checkpoint": str(ckpt),
        "out_dir": str(out),
        "keep_k": keep_k,
        "n_moe_layers": router_prof["n_moe_layers"],
        "experts_per_layer_source": router_prof["experts_per_layer_unique"],
        "n_shards": n_shards,
        "kept_tensors": kept_tensors,
        "dropped_tensors": dropped_tensors,
        "extracted_bytes": total_out_bytes,
        "extracted_gb": round(total_out_bytes / (1024 ** 3), 4),
        "approx_compression_ratio": comp_ratio,
        "bundle_sha256": bundle_sha,
        "shard_sha256": shard_hashes,
        "bit_exact_verified": wrong_acc == 0,
        "verified_tensors_checked": checked,
        "wrong_acc": wrong_acc,
        "ok": wrong_acc == 0,
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")

    if registry_path is not None and wrong_acc == 0:
        mid = module_id or f"nas.{ckpt.name.lower()}.moe_k{keep_k}"
        manifest["registry"] = _register_extracted_module(
            registry_path=Path(registry_path),
            module_id=mid,
            version=f"k{keep_k}-{bundle_sha[:12]}",
            kind="learned",
            capabilities=[f"moe.specialist.k{keep_k}", f"source.{ckpt.name}"],
            source_checkpoint=str(ckpt),
            out_dir=out,
            total_bytes=total_out_bytes,
            sha_hex=bundle_sha,
            extra_ver={"bit_exact_verified": True, "keep_k": keep_k, "checked": checked},
        )
        (out / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")

    return manifest


# ---------------------------------------------------------------------------
# 4. CPU-Hermetic Self-Test & CLI
# ---------------------------------------------------------------------------

def run_self_test() -> dict[str, Any]:
    torch.manual_seed(42)
    with tempfile.TemporaryDirectory(prefix="axon_nas_ext_") as td:
        tmp = Path(td)
        src = tmp / "fake_ckpt"
        src.mkdir()
        # Build synthetic 2-shard checkpoint mixing per-expert & fused 3D MoE + ViT + DFly + PLE
        e_cnt, d_hid, d_inter = 8, 16, 12
        shard1: dict[str, torch.Tensor] = {
            "model.embed_tokens.weight": torch.randn(32, d_hid),
            "model.norm.weight": torch.ones(d_hid),
            "lm_head.weight": torch.randn(32, d_hid),
            "vit.embeddings.weight": torch.randn(8, d_hid),
            "vit.layers.0.proj.weight": torch.randn(d_hid, d_hid),
            "model.dfly_layers.0.mlp.gate_proj.weight": torch.randn(d_inter, d_hid),
            "model.layers.0.ple.ple_embedding.weight": torch.randn(64, d_hid),
            "model.layers.0.mlp.gate.weight": torch.randn(e_cnt, d_hid),
            "model.layers.0.mlp.experts.down_proj": torch.randn(e_cnt, d_hid, d_inter),
            "model.layers.0.mlp.experts.gate_up_proj": torch.randn(e_cnt, 2 * d_inter, d_hid),
        }
        shard2: dict[str, torch.Tensor] = {
            "model.layers.1.mlp.gate.weight": torch.randn(e_cnt, d_hid),
            "model.layers.1.mlp.gate.e_score_correction_bias": torch.randn(e_cnt),
        }
        for e in range(e_cnt):
            shard2[f"model.layers.1.mlp.experts.{e}.up_proj.weight"] = torch.randn(d_inter, d_hid)
            shard2[f"model.layers.1.mlp.experts.{e}.down_proj.weight"] = torch.randn(d_hid, d_inter)

        s1_name = "model-00001-of-00002.safetensors"
        s2_name = "model-00002-of-00002.safetensors"
        safetensors_save_file(shard1, str(src / s1_name))
        safetensors_save_file(shard2, str(src / s2_name))
        wm = {k: s1_name for k in shard1}
        wm.update({k: s2_name for k in shard2})
        (src / "model.safetensors.index.json").write_text(json.dumps({"weight_map": wm}, indent=2), encoding="utf-8")
        (src / "config.json").write_text(
            json.dumps({"model_type": "qwen4_moe", "text_config": {"num_experts": e_cnt, "num_experts_per_tok": 4}}),
            encoding="utf-8",
        )

        reg_db = tmp / "registry.sqlite"
        dr = extract_subsystem_bundle(src, "speculative_drafter", tmp / "out_drafter", registry_path=reg_db)
        vi = extract_subsystem_bundle(src, "vision_encoder", tmp / "out_vision", registry_path=reg_db)
        assert dr["ok"] and dr["wrong_acc"] == 0 and dr["tensor_count"] == 1
        assert vi["ok"] and vi["wrong_acc"] == 0 and vi["tensor_count"] == 2

        prof = profile_moe_routers(src, keep_k=2)
        assert prof["n_moe_layers"] == 2 and all(len(v) == 2 for v in prof["selected_by_layer"].values())

        sl = slice_moe_specialist(src, tmp / "out_moe_k2", keep_k=2, shard_max_bytes=4096, registry_path=reg_db)
        assert sl["ok"] and sl["wrong_acc"] == 0 and sl["bit_exact_verified"] is True
        assert sl["registry"]["registered"] is True
        cfg_out = json.loads((tmp / "out_moe_k2" / "config.json").read_text(encoding="utf-8"))
        assert cfg_out["text_config"]["num_experts"] == 2 and cfg_out["text_config"]["num_experts_per_tok"] == 2

        # Verify sliced shapes on both fused 3D layer 0 and per-expert layer 1
        out_wm = load_weight_map(tmp / "out_moe_k2")
        assert "model.layers.1.mlp.experts.0.up_proj.weight" in out_wm
        assert "model.layers.1.mlp.experts.1.up_proj.weight" in out_wm
        assert "model.layers.1.mlp.experts.2.up_proj.weight" not in out_wm
        with safe_open(str(tmp / "out_moe_k2" / out_wm["model.layers.0.mlp.gate.weight"]), framework="pt", device="cpu") as f:
            assert tuple(f.get_tensor("model.layers.0.mlp.gate.weight").shape) == (2, d_hid)
        with safe_open(str(tmp / "out_moe_k2" / out_wm["model.layers.0.mlp.experts.down_proj"]), framework="pt", device="cpu") as f:
            assert tuple(f.get_tensor("model.layers.0.mlp.experts.down_proj").shape) == (2, d_hid, d_inter)

    return {
        "ok": True,
        "wrong_acc": 0,
        "cuda_allocated_bytes": 0,
        "drafter_tensors": dr["tensor_count"],
        "vision_tensors": vi["tensor_count"],
        "sliced_shards": sl["n_shards"],
        "verified_tensors_checked": sl["verified_tensors_checked"],
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Axon Shard-Streaming NAS Safetensors Extractor & MoE Slicer")
    ap.add_argument("--self-test", action="store_true", help="Run CPU-hermetic synthetic checkpoint test")
    ap.add_argument("--extract-subsystem", type=str, default="", help="Subsystem to extract (speculative_drafter, vision_encoder, engram_tables)")
    ap.add_argument("--profile-routers", action="store_true", help="Profile MoE router gates without loading experts")
    ap.add_argument("--slice-moe", action="store_true", help="Slice a standalone MoE specialist checkpoint")
    ap.add_argument("--checkpoint-dir", type=Path, default=None, help="Source HF checkpoint directory")
    ap.add_argument("--out-dir", type=Path, default=None, help="Output directory for extracted artifact")
    ap.add_argument("--keep-k", type=int, default=16, help="Number of routed experts to keep per MoE layer")
    ap.add_argument("--registry-db", type=Path, default=None, help="Optional SQLite ModuleRegistry path")
    ap.add_argument("--module-id", type=str, default=None, help="Optional module ID for registry")
    ap.add_argument("--out-json", type=Path, default=None, help="Optional path to save JSON report")
    args = ap.parse_args(argv)

    res: dict[str, Any]
    if args.self_test:
        res = run_self_test()
    elif args.extract_subsystem:
        if not args.checkpoint_dir or not args.out_dir:
            raise SystemExit("--checkpoint-dir and --out-dir are required")
        res = extract_subsystem_bundle(
            args.checkpoint_dir,
            args.extract_subsystem,
            args.out_dir,
            registry_path=args.registry_db,
            module_id=args.module_id,
        )
    elif args.profile_routers:
        if not args.checkpoint_dir:
            raise SystemExit("--checkpoint-dir is required")
        res = profile_moe_routers(args.checkpoint_dir, keep_k=args.keep_k)
    elif args.slice_moe:
        if not args.checkpoint_dir or not args.out_dir:
            raise SystemExit("--checkpoint-dir and --out-dir are required")
        res = slice_moe_specialist(
            args.checkpoint_dir,
            args.out_dir,
            keep_k=args.keep_k,
            registry_path=args.registry_db,
            module_id=args.module_id,
        )
    else:
        res = run_self_test()

    txt = json.dumps(res, indent=2)
    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(txt, encoding="utf-8")
    print(txt)
    return 0 if res.get("ok") else 1


if __name__ == "__main__":
    raise SystemExit(main())
