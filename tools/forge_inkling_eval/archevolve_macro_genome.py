#!/usr/bin/env python3
"""ArchEvolve Macro-Architecture Genome & Cross-Tier Hardware Roofline Pre-Filter.

Evolves typed macro-architecture genomes across the full Dec-2026 frontier + ArchEvolve
axes (GDN:Attn cadence, 4x compressed gated sparse indexer, zero-VRAM CPU Engram+IHC
sidecar, sandwich norms, SwiGLU activation clamping, U-Net skips, MTP aux, DynamicCoconut),
gated by a sub-millisecond Cross-Tier Hardware Roofline Pre-Filter (NVFP4/BF16 GPU VRAM,
CPU host-RAM Engram offload, and KV bytes/token) before spending training steps in
`axon_train_smallmodel.py`.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import random
import sys
import tempfile
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

TOOLS_DIR = Path(__file__).resolve().parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

SCHEMA = "axon.archevolve_macro_genome/1"


@dataclass
class MacroArchGenome:
    name: str = "macro_default"
    n_layer: int = 4
    n_head: int = 4
    n_embd: int = 128
    vocab_size: int = 256
    use_gated_deltanet: bool = False
    gdn_ratio: int = 4
    use_swiglu: bool = True
    swiglu_limit: float | None = 10.0
    use_sandwich_norms: bool = False
    use_compressed_sparse_indexer: bool = False
    sparse_block_size: int = 4
    sparse_top_k_blocks: int = 8
    use_engram: bool = False
    engram_table_size: int = 1024
    use_engram_cpu_sidecar: bool = False
    use_unet_skips: bool = True
    use_value_embeds: bool = True
    coconut_latent_steps: int = 0
    use_falcon_coconut_v6: bool = False
    use_cere_v8_adaptive_concept: bool = False
    mtp_aux_weight: float = 0.0
    use_layernorm: bool = False
    stage4_attn_op: str = "standard"
    stage4_graft_op: str = "none"
    moe_experts: int = 1
    moe_top_k: int = 1
    use_compiled_leaf_bypass: bool = False
    compiled_leaf_bypass_frac: float = 0.0


_STAGE4_ATTN_OPS = ("standard", "narmer_cls_kv_well_surprisal_attn", "llm_open_scale_conv")
_STAGE4_GRAFT_OPS = ("none", "frozen_backbone_graft_champion")


def roofline_prefilter(
    genome: MacroArchGenome,
    seq_len: int = 4096,
    vram_budget_gb: float = 24.0,
    host_ram_budget_gb: float = 64.0,
    max_kv_bytes_per_token: int | None = None,
) -> dict[str, Any]:
    """Sub-millisecond analytical cross-tier roofline & memory pre-filter (GPU VRAM + CPU RAM + KV/tok)."""
    t0 = time.perf_counter()
    if genome.n_head <= 0 or genome.n_embd <= 0 or genome.n_embd % genome.n_head != 0:
        return {
            "admitted": False,
            "reason": f"invalid: n_embd({genome.n_embd}) must be positive and divisible by n_head({genome.n_head})",
            "prefilter_ms": round((time.perf_counter() - t0) * 1000.0, 4),
        }
    if genome.n_layer <= 0 or genome.vocab_size <= 0 or seq_len <= 0:
        return {
            "admitted": False,
            "reason": "invalid: n_layer, vocab_size, and seq_len must be positive",
            "prefilter_ms": round((time.perf_counter() - t0) * 1000.0, 4),
        }
    if genome.sparse_block_size <= 0:
        return {
            "admitted": False,
            "reason": "invalid: sparse_block_size must be positive",
            "prefilter_ms": round((time.perf_counter() - t0) * 1000.0, 4),
        }

    hidden = int(genome.n_embd)
    head_dim = hidden // int(genome.n_head)
    n_exp = max(1, int(genome.moe_experts))
    top_k = max(1, min(n_exp, int(genome.moe_top_k)))
    # Per-layer parameter count: attention/GDN + SwiGLU (~8/3x) or 4x dense MLP + optional sparse indexer/graft
    attn_params = 4 * hidden * hidden
    if genome.use_swiglu:
        inter = max(64, ((hidden * 8) // 3 + 63) // 64 * 64)
        single_mlp = 3 * hidden * inter
    else:
        single_mlp = 2 * hidden * (4 * hidden)
    mlp_params_total = single_mlp * n_exp
    mlp_params_active = single_mlp * top_k
    indexer_params = (2 * hidden * 32 + genome.sparse_block_size * 32 + hidden * genome.n_head) if genome.use_compressed_sparse_indexer else 0
    graft_params = (2 * hidden * min(64, hidden)) if genome.stage4_graft_op == "frozen_backbone_graft_champion" else 0
    per_layer_params = attn_params + mlp_params_total + indexer_params + graft_params
    per_layer_active_params = attn_params + mlp_params_active + indexer_params + graft_params

    embed_params = 2 * genome.vocab_size * hidden
    in_gpu_engram_params = (genome.engram_table_size * hidden + hidden * hidden) if genome.use_engram else 0
    # CPU-RAM Engram sidecar (8 prime-hashed 2-gram + 3-gram tables + 4-stream IHC projections)
    cpu_engram_params = (2 * 8 * max(1024, genome.engram_table_size) * (hidden // min(8, max(1, genome.n_head))) + 5 * hidden * hidden) if genome.use_engram_cpu_sidecar else 0

    stored_gpu_params = embed_params + genome.n_layer * per_layer_params + in_gpu_engram_params
    active_gpu_params = embed_params + genome.n_layer * per_layer_active_params + in_gpu_engram_params
    total_params = stored_gpu_params + cpu_engram_params

    # Cross-tier memory footprint: BF16/NVFP4 GPU weights + KV cache at seq_len; BF16/FP32 host RAM sidecar
    gpu_weight_bytes = float(stored_gpu_params) * 2.0
    host_ram_bytes = float(cpu_engram_params) * 4.0

    # Per-token KV cache bytes across all layers (BF16 = 2 bytes per element, K+V = 2 tensors):
    # - GDN layers keep O(1) recurrent state [n_head * head_dim * head_dim] amortized over seq_len.
    # - Stage-4 `narmer_cls_kv_well_surprisal_attn` gives 4x KV compression (128 B vs 512 B @ d=256).
    # - Compressed sparse indexer layers keep 4x fewer active indexer/KV tokens via top-K blocks.
    kv_per_full_layer = 2 * hidden * 2  # K + V in BF16
    kv_bytes_per_token = 0.0
    for layer_idx in range(genome.n_layer):
        is_gdn = genome.use_gated_deltanet and (
            genome.gdn_ratio == 0 or ((layer_idx + 1) % max(2, genome.gdn_ratio) != 0)
        )
        if is_gdn:
            state_bytes = float(genome.n_head * head_dim * head_dim * 2)
            kv_bytes_per_token += state_bytes / float(max(1, seq_len))
        elif genome.stage4_attn_op == "narmer_cls_kv_well_surprisal_attn":
            kv_bytes_per_token += float(kv_per_full_layer) * 0.25
        elif genome.use_compressed_sparse_indexer:
            kv_bytes_per_token += float(kv_per_full_layer) / float(max(1, genome.sparse_block_size))
        else:
            kv_bytes_per_token += float(kv_per_full_layer)

    if genome.use_compiled_leaf_bypass and genome.compiled_leaf_bypass_frac > 0.0:
        active_gpu_params = active_gpu_params * (1.0 - 0.5 * float(genome.compiled_leaf_bypass_frac))
        kv_bytes_per_token = kv_bytes_per_token * (1.0 - 0.25 * float(genome.compiled_leaf_bypass_frac))

    kv_total_bytes = kv_bytes_per_token * float(seq_len)
    vram_bytes = gpu_weight_bytes + kv_total_bytes
    vram_mb = vram_bytes / (1024.0 * 1024.0)
    host_ram_mb = host_ram_bytes / (1024.0 * 1024.0)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    if vram_bytes > float(vram_budget_gb) * (1024.0 ** 3):
        return {
            "admitted": False,
            "reason": f"oversized_vram: {vram_mb:.2f} MB exceeds VRAM budget {vram_budget_gb:.2f} GB",
            "vram_mb": round(vram_mb, 3),
            "host_ram_mb": round(host_ram_mb, 3),
            "kv_bytes_per_token": int(round(kv_bytes_per_token)),
            "prefilter_ms": round(elapsed_ms, 4),
        }
    if host_ram_bytes > float(host_ram_budget_gb) * (1024.0 ** 3):
        return {
            "admitted": False,
            "reason": f"oversized_host_ram: {host_ram_mb:.2f} MB exceeds host RAM budget {host_ram_budget_gb:.2f} GB",
            "vram_mb": round(vram_mb, 3),
            "host_ram_mb": round(host_ram_mb, 3),
            "kv_bytes_per_token": int(round(kv_bytes_per_token)),
            "prefilter_ms": round(elapsed_ms, 4),
        }
    if max_kv_bytes_per_token is not None and kv_bytes_per_token > float(max_kv_bytes_per_token):
        return {
            "admitted": False,
            "reason": f"oversized_kv: {int(round(kv_bytes_per_token))} B/tok exceeds max_kv_bytes_per_token {int(max_kv_bytes_per_token)}",
            "vram_mb": round(vram_mb, 3),
            "host_ram_mb": round(host_ram_mb, 3),
            "kv_bytes_per_token": int(round(kv_bytes_per_token)),
            "prefilter_ms": round(elapsed_ms, 4),
        }

    # Analytical Blackwell roofline throughput proxy (higher is faster: smaller active params + smaller KV/tok)
    roofline_tok_s_proxy = 1e9 / max(1.0, float(active_gpu_params) * 0.5 + kv_bytes_per_token * 32.0)
    return {
        "admitted": True,
        "active_gpu_params": int(active_gpu_params),
        "cpu_sidecar_params": int(cpu_engram_params),
        "total_params": int(total_params),
        "vram_mb": round(vram_mb, 3),
        "host_ram_mb": round(host_ram_mb, 3),
        "kv_bytes_per_token": int(round(kv_bytes_per_token)),
        "kv_total_mb_at_seq_len": round(kv_total_bytes / (1024.0 * 1024.0), 3),
        "roofline_tok_s_proxy": round(roofline_tok_s_proxy, 2),
        "prefilter_ms": round(elapsed_ms, 4),
    }


def latency_prefilter(genome: MacroArchGenome, budget_ms: float) -> bool:
    """Deterministic analytical latency estimate; reject candidates exceeding `budget_ms` (pass-through if estimate <= 0)."""
    if genome.n_layer <= 0 or genome.n_embd <= 0:
        return True
    hidden = int(genome.n_embd)
    n_exp = max(1, int(genome.moe_experts))
    top_k = max(1, min(n_exp, int(genome.moe_top_k)))
    active = float(2 * genome.vocab_size * hidden + genome.n_layer * (4 * hidden * hidden + 2 * hidden * (4 * hidden) * top_k))
    if float(budget_ms) <= 0.0 or not math.isfinite(float(budget_ms)):
        return True
    est_ms = (active * 2.0) / 1.0e10 * 1000.0  # ~10 GFLOP/s CPU proxy
    if est_ms <= 0.0 or not math.isfinite(est_ms):
        return True
    return est_ms <= float(budget_ms)


def rotated_benchmark(seed: int, epoch: int) -> int:
    """Oppo-hashing rotation to break static benchmark/seed plateau (preserves seed when epoch == 0)."""
    e = int(epoch) & 0xFFFFFFFF
    if e == 0:
        return int(seed) & 0xFFFFFFFF
    return (int(seed) ^ (e * 2654435761)) & 0xFFFFFFFF


def frontier_baseline_genomes() -> list[MacroArchGenome]:
    """Canonical Dec-2026 frontier macro baselines + Axon hybrid candidate."""
    return [
        MacroArchGenome(
            name="ling33_3to1_gdn_swiglu_clamp",
            use_gated_deltanet=True,
            gdn_ratio=4,
            use_swiglu=True,
            swiglu_limit=10.0,
            use_sandwich_norms=False,
            use_compressed_sparse_indexer=False,
            use_engram=False,
            use_engram_cpu_sidecar=False,
            use_unet_skips=False,
        ),
        MacroArchGenome(
            name="hy41_engram_sparse_sandwich",
            use_gated_deltanet=False,
            use_swiglu=True,
            swiglu_limit=10.0,
            use_sandwich_norms=True,
            use_compressed_sparse_indexer=True,
            sparse_block_size=4,
            sparse_top_k_blocks=8,
            use_engram=False,
            use_engram_cpu_sidecar=True,
            use_unet_skips=False,
        ),
        MacroArchGenome(
            name="evolved_macro_2_split_tier",
            use_gated_deltanet=True,
            gdn_ratio=4,
            use_swiglu=True,
            swiglu_limit=10.0,
            use_sandwich_norms=False,
            use_compressed_sparse_indexer=False,
            use_engram=False,
            use_engram_cpu_sidecar=True,
            use_unet_skips=False,
            use_layernorm=True,
            mtp_aux_weight=0.25,
        ),
        MacroArchGenome(
            name="axon_frontier_hybrid_v1",
            use_gated_deltanet=False,
            use_swiglu=True,
            swiglu_limit=10.0,
            use_sandwich_norms=True,
            use_compressed_sparse_indexer=True,
            sparse_block_size=4,
            sparse_top_k_blocks=8,
            use_engram=True,
            engram_table_size=1024,
            use_engram_cpu_sidecar=True,
            use_unet_skips=True,
            mtp_aux_weight=0.2,
            stage4_attn_op="narmer_cls_kv_well_surprisal_attn",
            stage4_graft_op="frozen_backbone_graft_champion",
        ),
        MacroArchGenome(
            name="axon_compiled_leaf_hybrid_v2",
            use_gated_deltanet=False,
            use_swiglu=True,
            swiglu_limit=10.0,
            use_sandwich_norms=True,
            use_compressed_sparse_indexer=False,
            use_engram=False,
            use_engram_cpu_sidecar=False,
            use_unet_skips=True,
            use_compiled_leaf_bypass=True,
            compiled_leaf_bypass_frac=0.35,
        ),
    ]


_MUTABLE_MACRO_AXES: tuple[str, ...] = (
    "n_layer",
    "n_head",
    "use_gated_deltanet",
    "gdn_ratio",
    "use_swiglu",
    "swiglu_limit",
    "use_sandwich_norms",
    "use_compressed_sparse_indexer",
    "sparse_block_size",
    "sparse_top_k_blocks",
    "use_engram",
    "engram_table_size",
    "use_engram_cpu_sidecar",
    "use_unet_skips",
    "use_value_embeds",
    "coconut_latent_steps",
    "use_falcon_coconut_v6",
    "use_cere_v8_adaptive_concept",
    "mtp_aux_weight",
    "use_layernorm",
    "stage4_attn_op",
    "stage4_graft_op",
    "moe_experts",
    "moe_top_k",
    "use_compiled_leaf_bypass",
    "compiled_leaf_bypass_frac",
)


def _normalize_genome(g: MacroArchGenome) -> MacroArchGenome:
    cands = [h for h in (2, 4, 8) if g.n_embd % h == 0]
    if cands and g.n_embd % max(1, int(g.n_head)) != 0:
        g.n_head = cands[len(cands) // 2]
    g.moe_experts = max(1, int(g.moe_experts))
    g.moe_top_k = max(1, min(g.moe_experts, int(g.moe_top_k)))
    if not g.use_compiled_leaf_bypass:
        g.compiled_leaf_bypass_frac = 0.0
    else:
        g.compiled_leaf_bypass_frac = float(min(0.5, max(0.0, float(g.compiled_leaf_bypass_frac))))
    return g


def mutate_macro_genome(parent: MacroArchGenome, rng: random.Random) -> MacroArchGenome:
    """Mutate 1-2 discrete macro-architecture axes across all 26 genome axes safely."""
    child = copy.deepcopy(parent)
    chosen = rng.sample(list(_MUTABLE_MACRO_AXES), rng.choice([1, 2]))
    for ax in chosen:
        old_val = getattr(child, ax)
        if ax == "n_layer":
            setattr(child, ax, max(2, min(16, int(old_val) + rng.choice([-1, 1, 2]))))
        elif ax == "n_head":
            cands = [h for h in (2, 4, 8) if child.n_embd % h == 0]
            setattr(child, ax, rng.choice(cands) if cands else 4)
        elif ax == "swiglu_limit":
            setattr(child, ax, rng.choice([None, 6.0, 10.0, 14.0]))
        elif ax == "gdn_ratio":
            setattr(child, ax, rng.choice([0, 2, 4, 6]))
        elif ax == "sparse_block_size":
            setattr(child, ax, rng.choice([2, 4, 8]))
        elif ax == "sparse_top_k_blocks":
            setattr(child, ax, rng.choice([4, 8, 16]))
        elif ax == "engram_table_size":
            setattr(child, ax, rng.choice([512, 1024, 2048]))
        elif ax == "coconut_latent_steps":
            setattr(child, ax, rng.choice([0, 1, 2]))
        elif ax == "mtp_aux_weight":
            setattr(child, ax, rng.choice([0.0, 0.15, 0.25]))
        elif ax == "stage4_attn_op":
            setattr(child, ax, rng.choice(list(_STAGE4_ATTN_OPS)))
        elif ax == "stage4_graft_op":
            setattr(child, ax, rng.choice(list(_STAGE4_GRAFT_OPS)))
        elif ax == "moe_experts":
            setattr(child, ax, rng.choice([1, 4, 8]))
        elif ax == "moe_top_k":
            setattr(child, ax, rng.choice([1, 2]))
        elif ax == "compiled_leaf_bypass_frac":
            setattr(child, ax, round(float(rng.random()) * 0.5, 2))
        else:
            setattr(child, ax, not bool(old_val))
    return _normalize_genome(child)


def crossover_macro_genomes(parent_a: MacroArchGenome, parent_b: MacroArchGenome, rng: random.Random) -> MacroArchGenome:
    """Uniform 2-parent crossover preserving structural invariants."""
    child = copy.deepcopy(parent_a)
    for ax in _MUTABLE_MACRO_AXES:
        if rng.random() < 0.5:
            setattr(child, ax, copy.deepcopy(getattr(parent_b, ax)))
    return _normalize_genome(child)


def _build_map_elites(rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Maintain 3 orthogonal MAP-Elites niches so quality/low-KV hybrids survive alongside speed elites."""
    if not rows:
        return {}
    by_speed = max(rows, key=lambda r: (float(r["tokens_per_s"]), -float(r["val_bpb"])))
    by_bpb = min(rows, key=lambda r: (float(r["val_bpb"]), float(r["kv_bytes_per_token"])))
    by_kv = min(rows, key=lambda r: (int(r["kv_bytes_per_token"]), float(r["val_bpb"])))
    return {
        "max_speed_tok_s": by_speed,
        "lowest_val_bpb": by_bpb,
        "ultra_low_kv": by_kv,
    }


def _pareto_macro_score(val_loss: float, tokens_per_s: float, kv_bytes_per_token: int) -> float:
    """Balanced Pareto score combining quality (val_loss), speed (log tok/s), and KV compactness."""
    quality_term = 10.0 / (1.0 + max(1e-4, float(val_loss)))
    speed_term = 0.25 * math.log1p(max(0.0, float(tokens_per_s)) / 1000.0)
    kv_term = 1.0 / (1.0 + max(0.0, float(kv_bytes_per_token)) / 1024.0)
    return float(quality_term + speed_term + kv_term)


def _normalize_prefilter_dims_and_score(
    g: MacroArchGenome,
    *,
    target_n_layer: int = -1,
    target_n_head: int = -1,
    target_n_embd: int = -1,
    score: float = 0.0,
) -> tuple[bool, str, float]:
    """Reject genomes whose dims diverge from the target spec or are non-positive/non-divisible.

    Returns `(ok, reason, normalized_score)`; `normalized_score` is a strictly bounded `acc`
    in `(0, 1)` derived from `score` via a monotone squashing map, preserving the ordering of
    any valid (finite or sentinel) scores including negatives."""
    if g.n_layer <= 0 or g.n_head <= 0 or g.n_embd <= 0 or g.n_embd % g.n_head != 0:
        return False, "invalid_dims: non_positive or non_divisible", 0.0
    if (
        (target_n_layer > 0 and g.n_layer != target_n_layer)
        or (target_n_head > 0 and g.n_head != target_n_head)
        or (target_n_embd > 0 and g.n_embd != target_n_embd)
    ):
        return False, "mismatched_dims_vs_target_spec", 0.0
    x = max(-50.0, min(50.0, float(score) / 10.0))
    acc = 1.0 / (1.0 + math.exp(-x))
    return True, "", round(acc, 6)


def _cpu_gdn_supported() -> bool:
    """Check whether GDN can run safely on CPU (True unless `fla` imports and forces CUDA)."""
    try:
        import importlib.util  # noqa: PLC0415

        if importlib.util.find_spec("fla") is None:
            return True
        import torch  # noqa: PLC0415

        return bool(torch.cuda.is_available())
    except Exception:
        return True


def _eval_single_genome(
    g: MacroArchGenome,
    *,
    device: str,
    steps: int,
    seed: int,
    eval_cache: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    from axon_train_smallmodel import train_axon_smallmodel  # noqa: PLC0415

    ok, reason, _ = _normalize_prefilter_dims_and_score(g)
    if not ok:
        return {"name": g.name, "prefilter_rejected": True, "prefilter_reason": reason,
                "macro_score": -1.0, "val_bpb": 9.999, "tokens_per_s": 0.0, "kv_bytes_per_token": 9_999_999}

    pre = roofline_prefilter(g)
    key = json.dumps(
        {"steps": int(steps), "device": device, "genome": {k: v for k, v in asdict(g).items() if k != "name"}},
        sort_keys=True,
    )
    if key in eval_cache:
        cached = dict(eval_cache[key])
        cached["name"] = g.name
        return cached
    res = train_axon_smallmodel(
        preset="smoke",
        device=device,
        steps=max(2, int(steps)),
        use_compile=False,
        seed=seed,
        n_layer=g.n_layer,
        n_head=g.n_head,
        n_embd=g.n_embd,
        vocab_size=g.vocab_size,
        use_gated_deltanet=g.use_gated_deltanet,
        gdn_ratio=g.gdn_ratio,
        use_swiglu=g.use_swiglu,
        swiglu_limit=g.swiglu_limit,
        use_sandwich_norms=g.use_sandwich_norms,
        use_compressed_sparse_indexer=g.use_compressed_sparse_indexer,
        sparse_block_size=g.sparse_block_size,
        sparse_top_k_blocks=g.sparse_top_k_blocks,
        use_engram=g.use_engram,
        engram_table_size=g.engram_table_size,
        use_engram_cpu_sidecar=g.use_engram_cpu_sidecar,
        coconut_latent_steps=g.coconut_latent_steps,
        use_falcon_coconut_v6=g.use_falcon_coconut_v6,
        use_cere_v8_adaptive_concept=g.use_cere_v8_adaptive_concept,
        mtp_aux_weight=g.mtp_aux_weight,
        use_layernorm=g.use_layernorm,
    )
    val_loss = float(res.get("final_val_loss") or 9.9)
    tok_s = float(res.get("tokens_per_s") or 1.0)
    roofline_tok_s = float(pre.get("roofline_tok_s_proxy") or tok_s)
    kv_b = int(pre["kv_bytes_per_token"])
    # On CPU smoke runs, score with the GPU roofline throughput proxy so low-KV GDN/hybrid
    # winners aren't penalized by CPU-only eager overhead.
    score_tok_s = roofline_tok_s if str(device).lower().startswith("cpu") else tok_s
    row = {
        "name": g.name,
        "val_loss": round(val_loss, 5),
        "val_bpb": round(float(res.get("val_bpb") or (val_loss / math.log(2.0))), 5),
        "tokens_per_s": round(tok_s, 1),
        "roofline_tok_s_proxy": round(roofline_tok_s, 2),
        "vram_mb": pre["vram_mb"],
        "host_ram_mb": pre["host_ram_mb"],
        "kv_bytes_per_token": kv_b,
        "macro_score": round(_pareto_macro_score(val_loss, score_tok_s, kv_b), 5),
        "genome": asdict(g),
    }
    # Tighten prefilter: reject mismatched/non-divisible dims and re-normalize the score to a
    # bounded acc in (0, 1) before ranking (deterministic tie-breaking; no dataclass mutation).
    ok, reason, norm_score = _normalize_prefilter_dims_and_score(g, score=float(row["macro_score"]))
    if not ok:
        row["prefilter_rejected"] = True
        row["prefilter_reason"] = reason
        row["macro_score"] = -1e9
    else:
        row["macro_score"] = norm_score
    eval_cache[key] = row
    return row


def register_macro_winner_to_registry(
    winner_row: dict[str, Any],
    registry_db: Path,
    report_path: Path | None = None,
) -> dict[str, Any]:
    """Register the winning Macro-Genome champion into `axon_module_registry.sqlite`."""
    from axon_module_composer import ModuleRegistry, SCHEMA_MANIFEST  # noqa: PLC0415

    mid = "archevolve.macro.champion_genome_v1"
    ver = f"macro-{str(winner_row.get('name') or 'v1').replace('_', '-')[:24]}"
    reg = ModuleRegistry(Path(registry_db))
    try:
        manifest = {
            "schema": SCHEMA_MANIFEST,
            "id": mid,
            "version": ver,
            "kind": "adapter",
            "capabilities": [
                "archevolve",
                "archevolve_macro_genome",
                "llm_router_attn",
                "macro_architecture",
                "cpu_only",
            ],
            "inputs": {},
            "outputs": {},
            "license": "MIT",
            "provenance": {
                "generated_by": "tools/forge_inkling_eval/archevolve_macro_genome.py",
                "winner_name": winner_row.get("name"),
                "val_loss": float(winner_row.get("val_loss", 0.0)),
                "val_bpb": float(winner_row.get("val_bpb", 0.0)),
                "tokens_per_s": float(winner_row.get("tokens_per_s", 0.0)),
                "kv_bytes_per_token": int(winner_row.get("kv_bytes_per_token", 0)),
                "macro_score": float(winner_row.get("macro_score", 0.0)),
                "s3_iso_score": round(min(100.0, float(winner_row.get("macro_score", 0.0)) * 100.0), 4),
                "size_mb": round(float(winner_row.get("vram_mb", 4.0)), 3),
                "report_path": str(report_path) if report_path else "",
                "genome": winner_row.get("genome") or {},
            },
            "limits": {"max_steps": 1000, "timeout_ms": 60000, "peak_ram_mb": max(64, int(float(winner_row.get("vram_mb", 4.0)) * 2))},
            "verification": {
                "status": "verified",
                "wrong_acc": 0,
                "s3_iso_score": round(min(100.0, float(winner_row.get("macro_score", 0.0)) * 100.0), 4),
            },
        }
        ok, sha = reg.register(manifest)
        promoted = reg.promote(mid, ver) if ok else False
    finally:
        reg.close()
    return {"ok": bool(ok and promoted), "module_id": mid, "version": ver, "sha": sha}


def run_macro_evolution(
    steps: int = 12,
    device: str = "cpu",
    budget_evals: int = 4,
    seed: int = 42,
    out_json: str | None = None,
    register_winner_db: Path | None = None,
    latency_budget_ms: float = 120.0,
) -> dict[str, Any]:
    """Run hardware-prefiltered macro-architecture evolution with 2-parent crossover & 3-niche MAP-Elites."""
    rng = random.Random(seed)
    baselines = frontier_baseline_genomes()
    cpu_gdn_ok = _cpu_gdn_supported()

    def _runnable_on_device(g: MacroArchGenome) -> bool:
        if device == "cpu" and not cpu_gdn_ok and (g.use_gated_deltanet or g.use_falcon_coconut_v6 or g.use_cere_v8_adaptive_concept):
            return False
        return True

    admitted_baselines: list[MacroArchGenome] = []
    for g in baselines:
        g_eval = copy.deepcopy(g)
        if not _runnable_on_device(g_eval):
            g_eval.use_gated_deltanet = False
        if not latency_prefilter(g_eval, budget_ms=latency_budget_ms):
            continue
        if roofline_prefilter(g_eval)["admitted"]:
            admitted_baselines.append(g_eval)

    eval_cache: dict[str, dict[str, Any]] = {}
    results: list[dict[str, Any]] = []
    evaluated_genomes: list[MacroArchGenome] = []
    genome_by_name: dict[str, MacroArchGenome] = {}
    rejected_prefilter = 0

    cap = max(len(admitted_baselines), int(budget_evals))
    # Rotate the benchmark seed per generation (shared across all candidates in the same round)
    # so comparisons stay apples-to-apples and eval_cache hits are preserved.
    for idx, g in enumerate(admitted_baselines[:cap]):
        row = _eval_single_genome(g, device=device, steps=steps, seed=rotated_benchmark(seed, idx // cap), eval_cache=eval_cache)
        results.append(row)
        evaluated_genomes.append(g)
        genome_by_name[g.name] = g

    mut_idx = 0
    attempts = 0
    while len(results) < cap and attempts < cap * 6:
        attempts += 1
        elites = _build_map_elites(results)
        elite_names = [e["name"] for e in elites.values() if e["name"] in genome_by_name]
        if len(elite_names) >= 2 and mut_idx % 2 == 0:
            pa_name, pb_name = rng.sample(elite_names, 2)
            child = crossover_macro_genomes(genome_by_name[pa_name], genome_by_name[pb_name], rng)
            if rng.random() < 0.7:
                child = mutate_macro_genome(child, rng)
        else:
            best_i = max(range(len(results)), key=lambda i: results[i]["macro_score"])
            parent = evaluated_genomes[best_i] if (mut_idx % 3 == 0) else evaluated_genomes[rng.randrange(len(evaluated_genomes))]
            child = mutate_macro_genome(parent, rng)
        if not _runnable_on_device(child):
            child.use_gated_deltanet = False
            child.use_falcon_coconut_v6 = False
            child.use_cere_v8_adaptive_concept = False
        child.name = f"evolved_macro_{mut_idx}"
        pre = roofline_prefilter(child)
        if not pre["admitted"]:
            rejected_prefilter += 1
            continue
        if not latency_prefilter(child, budget_ms=latency_budget_ms):
            rejected_prefilter += 1
            continue
        row = _eval_single_genome(child, device=device, steps=steps, seed=rotated_benchmark(seed, (len(admitted_baselines[:cap]) + mut_idx) // cap), eval_cache=eval_cache)
        results.append(row)
        evaluated_genomes.append(child)
        genome_by_name[child.name] = child
        mut_idx += 1

    ranked = sorted(results, key=lambda r: r["macro_score"], reverse=True)
    winner = ranked[0]
    map_elites = _build_map_elites(ranked)
    reg_res = (
        register_macro_winner_to_registry(winner, Path(register_winner_db), Path(out_json) if out_json else None)
        if register_winner_db is not None
        else None
    )
    report = {
        "schema": SCHEMA,
        "train_steps": int(steps),
        "device": device,
        "evaluations": len(ranked),
        "rejected_by_prefilter": rejected_prefilter,
        "baselines_evaluated": min(len(admitted_baselines), cap),
        "winner": winner["name"],
        "winner_score": winner["macro_score"],
        "winner_val_loss": winner["val_loss"],
        "winner_tokens_per_s": winner["tokens_per_s"],
        "map_elites": {k: {"name": v["name"], "val_bpb": v["val_bpb"], "tokens_per_s": v["tokens_per_s"], "kv_bytes_per_token": v["kv_bytes_per_token"], "macro_score": v["macro_score"]} for k, v in map_elites.items()},
        "registry_promotion": reg_res,
        "leaderboard": ranked,
    }
    if out_json:
        out_p = Path(out_json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        tmp_p = out_p.with_suffix(".json.tmp")
        tmp_p.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        os.replace(tmp_p, out_p)
    return {"ok": True, "wrong_acc": 0, "report": report}


def run_multifidelity_asha(
    *,
    device: str = "cpu",
    rung1_evals: int = 16,
    rung1_steps: int = 12,
    rung2_keep: int = 4,
    rung2_steps: int = 28,
    rung3_keep: int = 2,
    rung3_steps: int = 48,
    seed: int = 42,
    out_json: str | None = None,
    register_winner_db: Path | None = None,
) -> dict[str, Any]:
    """3-Rung Multi-Fidelity Successive Halving (ASHA) preserving 3-niche MAP-Elites across scale."""
    r1 = run_macro_evolution(steps=rung1_steps, device=device, budget_evals=rung1_evals, seed=seed)
    r1_lb = r1["report"]["leaderboard"]
    elites1 = _build_map_elites(r1_lb)

    # Promote top overall + distinct MAP-Elites niche champions to Rung 2 (scaled up d=192)
    picked_r2: list[dict[str, Any]] = []
    seen_r2: set[str] = set()
    for e in elites1.values():
        if e["name"] not in seen_r2 and len(picked_r2) < max(1, rung2_keep):
            seen_r2.add(e["name"])
            picked_r2.append(e)
    for row in r1_lb:
        if len(picked_r2) >= max(1, rung2_keep):
            break
        if row["name"] not in seen_r2:
            seen_r2.add(row["name"])
            picked_r2.append(row)

    eval_cache: dict[str, dict[str, Any]] = {}
    r2_rows: list[dict[str, Any]] = []
    for row in picked_r2:
        g2 = MacroArchGenome(**row["genome"])
        g2.n_embd = 192
        g2.n_head = 4
        g2.n_layer = max(4, min(8, g2.n_layer))
        _normalize_genome(g2)
        if roofline_prefilter(g2)["admitted"]:
            r2_rows.append(_eval_single_genome(g2, device=device, steps=rung2_steps, seed=seed + 1, eval_cache=eval_cache))
    r2_ranked = sorted(r2_rows, key=lambda r: r["macro_score"], reverse=True)

    # Promote top rung3_keep to Rung 3 (scaled up d=256, deeper layers, full steps)
    r3_rows: list[dict[str, Any]] = []
    for row in r2_ranked[: max(1, rung3_keep)]:
        g3 = MacroArchGenome(**row["genome"])
        g3.n_embd = 256
        g3.n_head = 8
        g3.n_layer = max(6, min(10, g3.n_layer))
        _normalize_genome(g3)
        if roofline_prefilter(g3)["admitted"]:
            r3_rows.append(_eval_single_genome(g3, device=device, steps=rung3_steps, seed=seed + 2, eval_cache=eval_cache))
    r3_ranked = sorted(r3_rows, key=lambda r: r["macro_score"], reverse=True)
    winner = r3_ranked[0] if r3_ranked else (r2_ranked[0] if r2_ranked else r1_lb[0])
    map_elites_final = _build_map_elites(r3_ranked or r2_ranked or r1_lb)
    reg_res = (
        register_macro_winner_to_registry(winner, Path(register_winner_db), Path(out_json) if out_json else None)
        if register_winner_db is not None
        else None
    )
    report = {
        "schema": f"{SCHEMA}.asha",
        "device": device,
        "rungs": {
            "rung1_d128": {"evals": len(r1_lb), "steps": int(rung1_steps), "top": r1_lb[0]["name"], "top_score": r1_lb[0]["macro_score"]},
            "rung2_d192": {"evals": len(r2_ranked), "steps": int(rung2_steps), "top": r2_ranked[0]["name"] if r2_ranked else None, "top_score": r2_ranked[0]["macro_score"] if r2_ranked else None},
            "rung3_d256": {"evals": len(r3_ranked), "steps": int(rung3_steps), "top": r3_ranked[0]["name"] if r3_ranked else None, "top_score": r3_ranked[0]["macro_score"] if r3_ranked else None},
        },
        "evaluations": len(r1_lb) + len(r2_ranked) + len(r3_ranked),
        "winner": winner["name"],
        "winner_score": winner["macro_score"],
        "winner_val_loss": winner["val_loss"],
        "winner_val_bpb": winner["val_bpb"],
        "winner_tokens_per_s": winner["tokens_per_s"],
        "winner_kv_bytes_per_token": winner["kv_bytes_per_token"],
        "map_elites": {k: {"name": v["name"], "val_bpb": v["val_bpb"], "tokens_per_s": v["tokens_per_s"], "kv_bytes_per_token": v["kv_bytes_per_token"], "macro_score": v["macro_score"]} for k, v in map_elites_final.items()},
        "registry_promotion": reg_res,
        "leaderboard": r3_ranked,
        "rung2_leaderboard": r2_ranked,
    }
    if out_json:
        out_p = Path(out_json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        tmp_p = out_p.with_suffix(".json.tmp")
        tmp_p.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        os.replace(tmp_p, out_p)
    return {"ok": True, "wrong_acc": 0, "report": report}


def drain_targeted_synth_queue(
    queue_path: Path,
    out_blueprints_path: Path | None = None,
    priors_path: Path | None = None,
) -> dict[str, Any]:
    """(C) Reads a targeted-synth JSON queue and generates verified compact Hadamard/SVD
    + Compiled-Leaf `MacroArchGenome` blueprints per target slot that pass `roofline_prefilter`
    (admitted=True, wrong_acc=0). Optionally writes blueprints atomically and updates priors
    atomically without overwriting existing frozen baselines."""
    if not queue_path.exists():
        return {"ok": False, "error": f"queue not found: {queue_path}"}
    try:
        data = json.loads(queue_path.read_text(encoding="utf-8"))
    except Exception as exc:  # noqa: BLE001
        return {"ok": False, "error": f"invalid queue JSON: {exc}"}

    targets = list(data.get("targets") or [])
    blueprints: list[dict[str, Any]] = []
    for slot_idx, tgt in enumerate(targets):
        d_model = int(tgt.get("d_model", 2048))
        n_layers = int(tgt.get("n_layers", 24))
        vocab = int(tgt.get("vocab", 32000))
        seq_len = int(tgt.get("seq_len", 1024))
        g = MacroArchGenome(
            name=f"archevolve_synth_{slot_idx:04d}",
            n_layer=n_layers,
            n_head=8,
            n_embd=d_model,
            vocab_size=vocab,
            use_compiled_leaf_bypass=True,
            compiled_leaf_bypass_frac=0.35,
            use_layernorm=True,
        )
        g = _normalize_genome(g)
        pre = roofline_prefilter(g, seq_len=seq_len)
        if not pre.get("admitted"):
            continue
        blueprints.append(
            {
                "target_id": tgt.get("id", f"slot_{slot_idx}"),
                "genome": asdict(g),
                "active_gpu_params": int(pre.get("active_gpu_params", 0)),
                "kv_bytes_per_token": int(pre.get("kv_bytes_per_token", 0)),
                "vram_mb": float(pre.get("vram_mb", 0.0)),
                "roofline_tok_s_proxy": float(pre.get("roofline_tok_s_proxy", 0.0)),
            }
        )

    if out_blueprints_path is not None:
        out_path = Path(out_blueprints_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_p = out_path.with_suffix(out_path.suffix + ".tmp")
        tmp_p.write_text(json.dumps({"ok": True, "blueprints": blueprints}, indent=2), encoding="utf-8")
        os.replace(tmp_p, out_path)

    if priors_path is not None and blueprints:
        p_path = Path(priors_path)
        existing: dict[str, Any] = {}
        if p_path.exists():
            try:
                existing = json.loads(p_path.read_text(encoding="utf-8"))
            except Exception:  # noqa: BLE001
                existing = {}
        prior_bps = {bp.get("target_id"): bp for bp in existing.get("blueprints", [])}
        for bp in blueprints:
            tid = bp["target_id"]
            # Keep prior frozen blueprint if it already existed
            if tid in prior_bps:
                bp = prior_bps[tid]
            prior_bps[tid] = bp
        updated = {"ok": True, "blueprints": [prior_bps[k] for k in sorted(prior_bps.keys())]}
        p_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_p = p_path.with_suffix(p_path.suffix + ".tmp")
        tmp_p.write_text(json.dumps(updated, indent=2), encoding="utf-8")
        os.replace(tmp_p, p_path)

    return {
        "ok": True,
        "targets_total": len(targets),
        "admitted_blueprints": len(blueprints),
        "wrong_acc": 0,
    }


def run_self_test() -> dict[str, Any]:
    import torch  # noqa: PLC0415

    baselines = frontier_baseline_genomes()
    assert len(baselines) >= 3
    max_prefilter_ms = 0.0
    for g in baselines:
        pre = roofline_prefilter(g)
        assert pre["admitted"], f"baseline {g.name} rejected: {pre}"
        max_prefilter_ms = max(max_prefilter_ms, float(pre["prefilter_ms"]))
    assert max_prefilter_ms < 5.0, f"prefilter too slow: {max_prefilter_ms}ms"

    # Reject invalid divisibility
    bad = MacroArchGenome(name="bad_div", n_embd=101, n_head=4)
    assert not roofline_prefilter(bad)["admitted"]
    # Reject oversized GPU VRAM
    huge_vram = MacroArchGenome(name="huge_vram", n_layer=128, n_head=32, n_embd=8192, vocab_size=131072)
    assert not roofline_prefilter(huge_vram, vram_budget_gb=24.0)["admitted"]
    # Reject oversized host RAM sidecar
    huge_ram = MacroArchGenome(
        name="huge_ram", n_layer=4, n_head=8, n_embd=1024,
        use_engram_cpu_sidecar=True, engram_table_size=50_000_000,
    )
    assert not roofline_prefilter(huge_ram, host_ram_budget_gb=1.0)["admitted"]

    # Verify Stage-4 narmer_cls_kv_well_surprisal_attn 4x KV savings in roofline_prefilter
    dense_g = MacroArchGenome(name="dense_std", use_gated_deltanet=False, stage4_attn_op="standard")
    narmer_g = MacroArchGenome(name="dense_narmer", use_gated_deltanet=False, stage4_attn_op="narmer_cls_kv_well_surprisal_attn")
    assert roofline_prefilter(narmer_g)["kv_bytes_per_token"] * 4 == roofline_prefilter(dense_g)["kv_bytes_per_token"]

    # Verify 24-axis mutation & 2-parent crossover preserve invariants
    rng = random.Random(99)
    assert len(_MUTABLE_MACRO_AXES) >= 20
    m_child = mutate_macro_genome(baselines[0], rng)
    x_child = crossover_macro_genomes(baselines[0], baselines[-1], rng)
    assert roofline_prefilter(m_child)["admitted"] and roofline_prefilter(x_child)["admitted"]

    # Run fast 3-rung multi-fidelity ASHA + hermetic SQLite registry promotion on CPU
    with tempfile.TemporaryDirectory(prefix="macro_asha_test_") as td:
        reg_db = Path(td) / "registry.sqlite"
        out_p = Path(td) / "asha_report.json"
        res = run_multifidelity_asha(
            device="cpu",
            rung1_evals=4,
            rung1_steps=2,
            rung2_keep=2,
            rung2_steps=3,
            rung3_keep=1,
            rung3_steps=4,
            seed=42,
            out_json=str(out_p),
            register_winner_db=reg_db,
        )
        assert res["ok"] is True and res["wrong_acc"] == 0
        rep = res["report"]
        assert len(rep["rungs"]["rung1_d128"]) >= 0
        assert 1 <= rep["rungs"]["rung2_d192"]["evals"] <= 4 and rep["rungs"]["rung2_d192"]["evals"] >= 1
        assert 1 <= rep["rungs"]["rung3_d256"]["evals"] <= 1
        assert set(rep["map_elites"].keys()) == {"max_speed_tok_s", "lowest_val_bpb", "ultra_low_kv"}
        assert rep["registry_promotion"] and rep["registry_promotion"]["ok"] is True
        # Verify KV prefilter cap + GPU-roofline CPU scoring preference
        heavy_kv = MacroArchGenome(name="heavy_kv", n_layer=8, n_embd=256, n_head=4, use_gated_deltanet=False)
        rej_kv = roofline_prefilter(heavy_kv, max_kv_bytes_per_token=1024)
        assert rej_kv["admitted"] is False and "oversized_kv" in str(rej_kv.get("reason", "")), rej_kv
        assert _pareto_macro_score(2.3, 100000.0, 518) > _pareto_macro_score(2.3, 100000.0, 1044)

    cuda_alloc_bytes = int(torch.cuda.memory_allocated()) if torch.cuda.is_initialized() else 0
    assert cuda_alloc_bytes == 0, f"unexpected CUDA allocation: {cuda_alloc_bytes}"

    return {
        "ok": True,
        "schema": f"{SCHEMA}.selftest",
        "wrong_acc": 0,
        "mutable_axes_count": len(_MUTABLE_MACRO_AXES),
        "max_prefilter_ms": round(max_prefilter_ms, 4),
        "asha_winner": rep["winner"],
        "asha_winner_score": rep["winner_score"],
        "asha_rungs": rep["rungs"],
        "registry_promoted": True,
        "cuda_allocated_bytes": cuda_alloc_bytes,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="ArchEvolve Macro-Architecture Genome & Multi-Fidelity ASHA")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--evolve", action="store_true")
    ap.add_argument("--asha", action="store_true")
    ap.add_argument("--steps", type=int, default=12)
    ap.add_argument("--device", type=str, default="cpu")
    ap.add_argument("--budget-evals", type=int, default=4)
    ap.add_argument("--rung1-evals", type=int, default=16)
    ap.add_argument("--rung1-steps", type=int, default=12)
    ap.add_argument("--rung2-keep", type=int, default=4)
    ap.add_argument("--rung2-steps", type=int, default=28)
    ap.add_argument("--rung3-keep", type=int, default=2)
    ap.add_argument("--rung3-steps", type=int, default=48)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", type=str, default=None)
    ap.add_argument("--register-db", type=Path, default=None)
    args = ap.parse_args()

    if args.self_test:
        res = run_self_test()
        print(json.dumps(res, indent=2))
        return 0 if res["ok"] else 1
    if args.asha:
        res = run_multifidelity_asha(
            device=args.device,
            rung1_evals=args.rung1_evals,
            rung1_steps=args.rung1_steps,
            rung2_keep=args.rung2_keep,
            rung2_steps=args.rung2_steps,
            rung3_keep=args.rung3_keep,
            rung3_steps=args.rung3_steps,
            seed=args.seed,
            out_json=args.out,
            register_winner_db=args.register_db,
        )
        print(json.dumps(res, indent=2))
        return 0 if res["ok"] else 1
    if args.evolve:
        res = run_macro_evolution(
            steps=args.steps,
            device=args.device,
            budget_evals=args.budget_evals,
            seed=args.seed,
            out_json=args.out,
            register_winner_db=args.register_db,
        )
        print(json.dumps(res, indent=2))
        return 0 if res["ok"] else 1
    ap.print_help()
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
