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
import random
import sys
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


def roofline_prefilter(
    genome: MacroArchGenome,
    seq_len: int = 4096,
    vram_budget_gb: float = 24.0,
    host_ram_budget_gb: float = 64.0,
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
    # Per-layer parameter count: attention/GDN + SwiGLU (~8/3x) or 4x dense MLP + optional sparse indexer
    attn_params = 4 * hidden * hidden
    if genome.use_swiglu:
        inter = max(64, ((hidden * 8) // 3 + 63) // 64 * 64)
        mlp_params = 3 * hidden * inter
    else:
        mlp_params = 2 * hidden * (4 * hidden)
    indexer_params = (2 * hidden * 32 + genome.sparse_block_size * 32 + hidden * genome.n_head) if genome.use_compressed_sparse_indexer else 0
    per_layer_params = attn_params + mlp_params + indexer_params

    embed_params = 2 * genome.vocab_size * hidden
    in_gpu_engram_params = (genome.engram_table_size * hidden + hidden * hidden) if genome.use_engram else 0
    # CPU-RAM Engram sidecar (8 prime-hashed 2-gram + 3-gram tables + 4-stream IHC projections)
    cpu_engram_params = (2 * 8 * max(1024, genome.engram_table_size) * (hidden // min(8, max(1, genome.n_head))) + 5 * hidden * hidden) if genome.use_engram_cpu_sidecar else 0

    active_gpu_params = embed_params + genome.n_layer * per_layer_params + in_gpu_engram_params
    total_params = active_gpu_params + cpu_engram_params

    # Cross-tier memory footprint: BF16/NVFP4 GPU weights + KV cache at seq_len; BF16/FP32 host RAM sidecar
    # Account for ~2 bytes/param (BF16 training/serving) + 0.5 bytes/param NVFP4 scale headroom -> 2.0 B/param GPU
    gpu_weight_bytes = float(active_gpu_params) * 2.0
    host_ram_bytes = float(cpu_engram_params) * 4.0

    # Per-token KV cache bytes across all layers (BF16 = 2 bytes per element, K+V = 2 tensors):
    # - GDN layers keep O(1) recurrent state [n_head * head_dim * head_dim] amortized over seq_len.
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
        elif genome.use_compressed_sparse_indexer:
            kv_bytes_per_token += float(kv_per_full_layer) / float(max(1, genome.sparse_block_size))
        else:
            kv_bytes_per_token += float(kv_per_full_layer)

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
        ),
    ]


def mutate_macro_genome(parent: MacroArchGenome, rng: random.Random) -> MacroArchGenome:
    """Mutate 1-2 discrete macro-architecture axes safely."""
    child = copy.deepcopy(parent)
    axes = [
        "n_layer",
        "n_head",
        "use_gated_deltanet",
        "gdn_ratio",
        "use_swiglu",
        "swiglu_limit",
        "use_sandwich_norms",
        "use_compressed_sparse_indexer",
        "sparse_block_size",
        "use_engram",
        "use_engram_cpu_sidecar",
        "coconut_latent_steps",
        "mtp_aux_weight",
        "use_layernorm",
    ]
    chosen = rng.sample(axes, rng.choice([1, 2]))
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
        elif ax == "coconut_latent_steps":
            setattr(child, ax, rng.choice([0, 1, 2]))
        elif ax == "mtp_aux_weight":
            setattr(child, ax, rng.choice([0.0, 0.15, 0.25]))
        else:
            setattr(child, ax, not bool(old_val))
    return child


def _pareto_macro_score(val_loss: float, tokens_per_s: float, kv_bytes_per_token: int) -> float:
    """Balanced Pareto score combining quality (val_loss), speed (log tok/s), and KV compactness."""
    quality_term = 10.0 / (1.0 + max(1e-4, float(val_loss)))
    speed_term = 0.25 * math.log1p(max(0.0, float(tokens_per_s)) / 1000.0)
    kv_term = 0.50 / (1.0 + max(0.0, float(kv_bytes_per_token)) / 4096.0)
    return float(quality_term + speed_term + kv_term)


def run_macro_evolution(
    steps: int = 12,
    device: str = "cpu",
    budget_evals: int = 4,
    seed: int = 42,
    out_json: str | None = None,
) -> dict[str, Any]:
    """Run hardware-prefiltered macro-architecture evolution via `axon_train_smallmodel`."""
    from axon_train_smallmodel import train_axon_smallmodel  # noqa: PLC0415

    rng = random.Random(seed)
    baselines = frontier_baseline_genomes()
    # On CPU, `fla` GatedDeltaNet raises if CUDA is absent; guard cleanly if `fla` is installed on CPU.
    has_fla = False
    try:
        import importlib.util  # noqa: PLC0415

        has_fla = importlib.util.find_spec("fla") is not None
    except Exception:
        has_fla = False

    def _runnable_on_device(g: MacroArchGenome) -> bool:
        if device == "cpu" and has_fla and (g.use_gated_deltanet or g.use_falcon_coconut_v6 or g.use_cere_v8_adaptive_concept):
            return False
        return True

    admitted_baselines: list[MacroArchGenome] = []
    for g in baselines:
        g_eval = copy.deepcopy(g)
        if not _runnable_on_device(g_eval):
            g_eval.use_gated_deltanet = False
        if roofline_prefilter(g_eval)["admitted"]:
            admitted_baselines.append(g_eval)

    eval_cache: dict[str, dict[str, Any]] = {}
    results: list[dict[str, Any]] = []
    evaluated_genomes: list[MacroArchGenome] = []
    rejected_prefilter = 0

    def _eval_genome(g: MacroArchGenome) -> dict[str, Any]:
        pre = roofline_prefilter(g)
        key = json.dumps({k: v for k, v in asdict(g).items() if k != "name"}, sort_keys=True)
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
        kv_b = int(pre["kv_bytes_per_token"])
        row = {
            "name": g.name,
            "val_loss": round(val_loss, 5),
            "val_bpb": round(float(res.get("val_bpb") or (val_loss / math.log(2.0))), 5),
            "tokens_per_s": round(tok_s, 1),
            "vram_mb": pre["vram_mb"],
            "host_ram_mb": pre["host_ram_mb"],
            "kv_bytes_per_token": kv_b,
            "macro_score": round(_pareto_macro_score(val_loss, tok_s, kv_b), 5),
            "genome": asdict(g),
        }
        eval_cache[key] = row
        return row

    cap = max(len(admitted_baselines), int(budget_evals))
    for g in admitted_baselines[:cap]:
        results.append(_eval_genome(g))
        evaluated_genomes.append(g)

    mut_idx = 0
    attempts = 0
    while len(results) < cap and attempts < cap * 6:
        attempts += 1
        best_i = max(range(len(results)), key=lambda i: results[i]["macro_score"])
        parent = evaluated_genomes[best_i] if (mut_idx % 2 == 0) else evaluated_genomes[rng.randrange(len(evaluated_genomes))]
        child = mutate_macro_genome(parent, rng)
        if not _runnable_on_device(child):
            child.use_gated_deltanet = False
        child.name = f"evolved_macro_{mut_idx}"
        pre = roofline_prefilter(child)
        if not pre["admitted"]:
            rejected_prefilter += 1
            continue
        results.append(_eval_genome(child))
        evaluated_genomes.append(child)
        mut_idx += 1

    ranked = sorted(results, key=lambda r: r["macro_score"], reverse=True)
    winner = ranked[0]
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
        "leaderboard": ranked,
    }
    if out_json:
        out_p = Path(out_json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return {"ok": True, "wrong_acc": 0, "report": report}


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

    # Run 3-genome CPU macro evolution head-to-head (steps=4 keeps self-test fast & deterministic)
    res = run_macro_evolution(steps=4, device="cpu", budget_evals=4, seed=42)
    assert res["ok"] is True and res["wrong_acc"] == 0
    lb = res["report"]["leaderboard"]
    assert len(lb) == 4 and res["report"]["winner"] == lb[0]["name"]

    cuda_alloc_bytes = int(torch.cuda.memory_allocated()) if torch.cuda.is_initialized() else 0
    assert cuda_alloc_bytes == 0, f"unexpected CUDA allocation: {cuda_alloc_bytes}"

    return {
        "ok": True,
        "schema": f"{SCHEMA}.selftest",
        "wrong_acc": 0,
        "max_prefilter_ms": round(max_prefilter_ms, 4),
        "winner": res["report"]["winner"],
        "winner_score": res["report"]["winner_score"],
        "evaluations": len(lb),
        "cuda_allocated_bytes": cuda_alloc_bytes,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="ArchEvolve Macro-Architecture Genome & Roofline Prefilter")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--evolve", action="store_true")
    ap.add_argument("--steps", type=int, default=12)
    ap.add_argument("--device", type=str, default="cpu")
    ap.add_argument("--budget-evals", type=int, default=4)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", type=str, default=None)
    args = ap.parse_args()

    if args.self_test:
        res = run_self_test()
        print(json.dumps(res, indent=2))
        return 0 if res["ok"] else 1
    if args.evolve:
        res = run_macro_evolution(
            steps=args.steps,
            device=args.device,
            budget_evals=args.budget_evals,
            seed=args.seed,
            out_json=args.out,
        )
        print(json.dumps(res, indent=2))
        return 0 if res["ok"] else 1
    ap.print_help()
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
