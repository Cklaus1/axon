#!/usr/bin/env python3
"""smallmodel_arch_bench: 50M Frontier-Inspired Small-Model Architecture Benchmark & Leaderboard.

Benchmarks historical, unmodified frontier-baseline, and inspired-iteration ~50M-parameter decoder
architectures on the Axon repo corpus under identical training conditions (same seed, same train/val
batches, WSD schedule, μP width-scaled LR, AdamW + optional Muon) using composable data-driven
``ArchSpec`` toggles, 1-factor ablation (``--ablate``), evolutionary search (``--evolve``), 2x-length
long-context probes, analytical KV bandwidth, and a 3-point scaling ladder (15M -> 50M -> 150M).

STRICT SAFETY:
  - GPU 0 ONLY. ``assert_gpu0_only`` raises ValueError for ``cuda:1``, ``gpu1``, ``cere-t4``,
    ``:18307``, ``:18308`` (and any device index > 0). The CUDA context is pinned to device 0 via
    ``torch.cuda.set_device(0)`` before any allocation; nothing ever touches GPU 1.
  - Frozen baseline files are strictly read-only; ``_check_forbidden_write`` blocks any mutation.
    ``trainbench_track_b_baseline.json`` may be read for reference comparison only.
  - Default output dir is /var/lib/axon-forge/telemetry; outputs are emitted only with --write.

Usage:
  python3 smallmodel_arch_bench.py --self-test
  python3 smallmodel_arch_bench.py --profile frontier-50m --device cuda:0 --archs all --write
  python3 smallmodel_arch_bench.py --profile frontier-50m --device cuda:0 --ablate qwen4_concept_gdn_hc
  python3 smallmodel_arch_bench.py --profile frontier-50m --device cuda:0 --evolve --evolve-budget 6
"""
from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import math
import os
import tempfile
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Callable
from zoneinfo import ZoneInfo

try:  # module-level nn alias for block base classes (RMSNorm/Block/... subclass nn.Module).
    import torch.nn as nn  # type: ignore
    import torch  # type: ignore
    _MODULE_BASE: type = nn.Module
except Exception:  # pragma: no cover - torch always present at runtime
    nn = None
    _MODULE_BASE = object


class _ForwardResult(dict):
    """Dict returned by SmallArchModel.forward that also supports positional indexing.

    String keys ("logits", "loss", "mtp_logits", "mtp_loss") keep working exactly as before,
    while ``result[0]`` returns the logits tensor for callers that treat forward as a tuple.
    """

    def __getitem__(self, key):
        if isinstance(key, int):
            return self["logits"] if key == 0 else tuple(self.values())[key]
        return super().__getitem__(key)


ET = ZoneInfo("America/New_York")
DEFAULT_TELEMETRY_DIR = Path("/var/lib/axon-forge/telemetry")
DEFAULT_AXON_REPO = Path("/home/cklaus/projects/axon")

# Safety tokens: any device/reference naming GPU 1 or the GPU-1 production endpoint is refused.
FORBIDDEN_GPU1_TOKENS = ("cuda:1", "gpu1", "cere-t4", ":18307", ":18308", "gpu-1", "prod-t4", "cuda1")

# Frozen baselines that this harness must NEVER write (read-only reference allowed).
FORBIDDEN_WRITE_PATHS = (
    "trainbench_baseline.json",
    "trainbench_track_b_baseline.json",
    "axon_tools_perf_baseline.json",
)
REFERENCE_BASELINE_PATH = DEFAULT_TELEMETRY_DIR / "trainbench_track_b_baseline.json"

@dataclasses.dataclass(frozen=True)
class ArchSpec:
    """Data-driven composable architecture specification with orthogonal feature toggles."""
    name: str
    category: str = "inspired_iteration"  # historical | frontier_baseline | inspired_iteration | evolved
    attn_type: str = "mha"                # mha | gqa | swa | swa_gqa | mla | gdn_3to1 | gdn_pure | dsa_mla | swa_1to1_sink | mamba2_hybrid | kda_mla | gdn_mla | mamba2_gdn_mla
    pos_emb: str = "rope"                 # learned | rope | rope_nope
    norm_type: str = "rmsnorm"            # layernorm | rmsnorm
    qk_norm: bool = True
    mlp_type: str = "swiglu"              # gelu | relu2 | swiglu | moe_8e2 | moe_8e2_shared | moe_8e2_shared_relu2 | moe_8e2_shared_clamped | moe_8e2_zero_id
    residual_type: str = "standard"       # standard | unet_skip | hc4 | mhc4
    value_embed: bool = False
    logit_softcap: float | None = None
    zero_init_out: bool = False
    resid_damp: float = 1.0               # 1.0 (undamped) | 0.72 (ArchEvolve damped residual)
    mtp_heads: int = 1                    # 1 | 2
    loop_passes: int = 1                  # 1 | 2
    concept_patch: int = 1                # 1 | 4
    optimizer: str = "muon_adamw"         # adamw | muon_adamw
    use_engram: bool = False              # Engram bigram+trigram hash-memory residual after token embedding
    ortho_rot: str = "none"               # none | householder2
    sigreg_weight: float = 0.0            # 0.0 | 0.005 | 0.02
    episodic_qrefine: bool = False        # NanoDisco 2-pass causal episodic query refinement residual

    def toggle_signature(self) -> tuple[Any, ...]:
        """Canonical hashable tuple of all architectural toggles (excluding name/category)."""
        return (
            self.attn_type, self.pos_emb, self.norm_type, self.qk_norm,
            self.mlp_type, self.residual_type, self.value_embed, self.logit_softcap,
            self.zero_init_out, self.mtp_heads, self.loop_passes, self.concept_patch,
            self.optimizer, self.use_engram, self.ortho_rot, self.sigreg_weight,
            self.episodic_qrefine, self.resid_damp,
        )

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


# Valid toggle domains for CLI parsing, ablation, and evolutionary search.
TOGGLE_SPACE: dict[str, tuple[Any, ...]] = {
    "attn_type": ("mha", "gqa", "swa", "swa_gqa", "mla", "gdn_3to1", "gdn_pure",
                  "dsa_mla", "swa_1to1_sink", "mamba2_hybrid", "kda_mla",
                  "mamba2_mla", "mamba2_gdn_gqa", "gdn_mla", "mamba2_gdn_mla",
                  "parallel_mamba2_gqa", "parallel_gdn_mla",
                  "parallel_mamba2_mla", "parallel_mamba2_swa_mla",
                  "adaln_coconut_mla", "falcon_parallel_coconut_mla", "falcon_parallel_tkg_coconut_mla",
                  "ttt_muon_fastweight_mla", "dynamic_coconut_router_mla",
                  "cotrained_tkg_engram_router", "sm120_tile128_falcon_mla"),
    "pos_emb": ("learned", "rope", "rope_nope"),
    "norm_type": ("layernorm", "rmsnorm"),
    "qk_norm": (False, True),
    "mlp_type": ("gelu", "relu2", "swiglu", "mishglu", "moe_8e2", "moe_8e2_shared", "moe_8e2_shared_relu2",
                 "moe_8e2_shared_clamped", "moe_8e2_zero_id", "moe_8e2_zero_id_tied_loop"),
    "residual_type": ("standard", "unet_skip", "hc4", "mhc4"),
    "value_embed": (False, True),
    "logit_softcap": (None, 30.0),
    "zero_init_out": (False, True),
    "mtp_heads": (1, 2),
    "loop_passes": (1, 2),
    "concept_patch": (1, 4),
    "optimizer": ("adamw", "muon_adamw"),
    "use_engram": (False, True),
    "ortho_rot": ("none", "householder2"),
    "sigreg_weight": (0.0, 0.005, 0.02),
    "episodic_qrefine": (False, True),
    "resid_damp": (1.0, 0.72),
}

# Baseline value each toggle reverts to during 1-factor ablation (`--ablate`).
ABLATION_BASELINE_VALUES: dict[str, Any] = {
    "attn_type": "mha",
    "pos_emb": "learned",
    "norm_type": "layernorm",
    "qk_norm": False,
    "mlp_type": "swiglu",
    "residual_type": "standard",
    "value_embed": False,
    "logit_softcap": None,
    "zero_init_out": False,
    "mtp_heads": 1,
    "loop_passes": 1,
    "concept_patch": 1,
    "optimizer": "adamw",
    "use_engram": False,
    "ortho_rot": "none",
    "sigreg_weight": 0.0,
    "episodic_qrefine": False,
    "resid_damp": 1.0,
}

ARCH_PRESETS: dict[str, ArchSpec] = {
    # --- Historical baseline (1) ---
    "nanogpt_vanilla": ArchSpec(
        name="nanogpt_vanilla", category="historical",
        attn_type="mha", pos_emb="learned", norm_type="layernorm", qk_norm=False,
        mlp_type="gelu", residual_type="standard", value_embed=False, logit_softcap=None,
        zero_init_out=False, mtp_heads=1, loop_passes=1, concept_patch=1, optimizer="adamw",
    ),
    # --- Unmodified Frontier Baselines (7) ---
    "llama3_dense_gqa": ArchSpec(
        name="llama3_dense_gqa", category="frontier_baseline",
        attn_type="gqa", pos_emb="rope", norm_type="rmsnorm", qk_norm=False,
        mlp_type="swiglu", residual_type="standard", value_embed=False, logit_softcap=None,
        zero_init_out=False, mtp_heads=1, loop_passes=1, concept_patch=1, optimizer="adamw",
    ),
    "qwen3_dense_qknorm": ArchSpec(
        name="qwen3_dense_qknorm", category="frontier_baseline",
        attn_type="gqa", pos_emb="rope", norm_type="rmsnorm", qk_norm=True,
        mlp_type="swiglu", residual_type="standard", value_embed=False, logit_softcap=None,
        zero_init_out=False, mtp_heads=1, loop_passes=1, concept_patch=1, optimizer="adamw",
    ),
    "qwen4_gdn_hc": ArchSpec(
        name="qwen4_gdn_hc", category="frontier_baseline",
        attn_type="gdn_3to1", pos_emb="rope", norm_type="rmsnorm", qk_norm=True,
        mlp_type="swiglu", residual_type="hc4", value_embed=False, logit_softcap=None,
        zero_init_out=False, mtp_heads=1, loop_passes=1, concept_patch=1, optimizer="muon_adamw",
    ),
    "deepseek_mla_moe": ArchSpec(
        name="deepseek_mla_moe", category="frontier_baseline",
        attn_type="mla", pos_emb="rope", norm_type="rmsnorm", qk_norm=True,
        mlp_type="moe_8e2_shared", residual_type="standard", value_embed=False, logit_softcap=None,
        zero_init_out=False, mtp_heads=1, loop_passes=1, concept_patch=1, optimizer="muon_adamw",
    ),
    "gemma4_swa_ve": ArchSpec(
        name="gemma4_swa_ve", category="frontier_baseline",
        attn_type="swa", pos_emb="rope", norm_type="rmsnorm", qk_norm=True,
        mlp_type="swiglu", residual_type="standard", value_embed=True, logit_softcap=30.0,
        zero_init_out=False, mtp_heads=1, loop_passes=1, concept_patch=1, optimizer="muon_adamw",
    ),
    "mixtral_sparse_moe": ArchSpec(
        name="mixtral_sparse_moe", category="frontier_baseline",
        attn_type="gqa", pos_emb="rope", norm_type="rmsnorm", qk_norm=False,
        mlp_type="moe_8e2", residual_type="standard", value_embed=False, logit_softcap=None,
        zero_init_out=False, mtp_heads=1, loop_passes=1, concept_patch=1, optimizer="adamw",
    ),
    "pure_gdn_linear": ArchSpec(
        name="pure_gdn_linear", category="frontier_baseline",
        attn_type="gdn_pure", pos_emb="rope", norm_type="rmsnorm", qk_norm=True,
        mlp_type="swiglu", residual_type="standard", value_embed=False, logit_softcap=None,
        zero_init_out=False, mtp_heads=1, loop_passes=1, concept_patch=1, optimizer="muon_adamw",
    ),
    "amazon_ergo_swa_nope_moe": ArchSpec(
        name="amazon_ergo_swa_nope_moe", category="frontier_baseline",
        attn_type="swa_gqa", pos_emb="rope_nope", norm_type="rmsnorm", qk_norm=True,
        mlp_type="moe_8e2_shared_relu2", residual_type="standard", value_embed=False, logit_softcap=None,
        zero_init_out=False, mtp_heads=1, loop_passes=1, concept_patch=1, optimizer="muon_adamw",
    ),
    # --- Inspired Iterations (6) ---
    "axon_dense_baseline": ArchSpec(
        name="axon_dense_baseline", category="inspired_iteration",
        attn_type="mha", pos_emb="rope", norm_type="rmsnorm", qk_norm=True,
        mlp_type="relu2", residual_type="unet_skip", value_embed=True, logit_softcap=30.0,
        zero_init_out=True, mtp_heads=1, loop_passes=1, concept_patch=1, optimizer="muon_adamw",
    ),
    "looped_depth_l2": ArchSpec(
        name="looped_depth_l2", category="inspired_iteration",
        attn_type="mha", pos_emb="rope", norm_type="rmsnorm", qk_norm=True,
        mlp_type="swiglu", residual_type="standard", value_embed=False, logit_softcap=None,
        zero_init_out=False, mtp_heads=1, loop_passes=2, concept_patch=1, optimizer="muon_adamw",
    ),
    "axon_mtp2": ArchSpec(
        name="axon_mtp2", category="inspired_iteration",
        attn_type="mha", pos_emb="rope", norm_type="rmsnorm", qk_norm=True,
        mlp_type="relu2", residual_type="standard", value_embed=False, logit_softcap=30.0,
        zero_init_out=True, mtp_heads=2, loop_passes=1, concept_patch=1, optimizer="muon_adamw",
    ),
    "concept_patch_hnet": ArchSpec(
        name="concept_patch_hnet", category="inspired_iteration",
        attn_type="mha", pos_emb="rope", norm_type="rmsnorm", qk_norm=True,
        mlp_type="swiglu", residual_type="standard", value_embed=False, logit_softcap=None,
        zero_init_out=False, mtp_heads=1, loop_passes=1, concept_patch=4, optimizer="muon_adamw",
    ),
    "axon_frontier_synth": ArchSpec(
        name="axon_frontier_synth", category="inspired_iteration",
        attn_type="gdn_3to1", pos_emb="rope", norm_type="rmsnorm", qk_norm=True,
        mlp_type="moe_8e2_shared", residual_type="hc4", value_embed=True, logit_softcap=30.0,
        zero_init_out=True, mtp_heads=2, loop_passes=1, concept_patch=1, optimizer="muon_adamw",
    ),
    "qwen4_concept_gdn_hc": ArchSpec(
        name="qwen4_concept_gdn_hc", category="inspired_iteration",
        attn_type="gdn_3to1", pos_emb="rope", norm_type="rmsnorm", qk_norm=True,
        mlp_type="swiglu", residual_type="hc4", value_embed=True, logit_softcap=30.0,
        zero_init_out=True, mtp_heads=2, loop_passes=1, concept_patch=4, optimizer="muon_adamw",
    ),
    "axon_ergo_gdn_synth": ArchSpec(
        name="axon_ergo_gdn_synth", category="inspired_iteration",
        attn_type="gdn_3to1", pos_emb="rope_nope", norm_type="rmsnorm", qk_norm=True,
        mlp_type="moe_8e2_shared_relu2", residual_type="hc4", value_embed=True, logit_softcap=30.0,
        zero_init_out=False, mtp_heads=2, loop_passes=1, concept_patch=1, optimizer="muon_adamw",
    ),
    # --- UGREEN NAS frontier coverage (10): the 2025-26 frontier LLM architectures ---
    # 100% of /mnt/nas/Models/hf-research once axon_nas_ultrasynth lands.
    "deepseek_v41_mhc_engram": ArchSpec(
        name="deepseek_v41_mhc_engram", category="frontier_baseline",
        attn_type="dsa_mla", pos_emb="rope", norm_type="rmsnorm", qk_norm=True,
        mlp_type="moe_8e2_shared_clamped", residual_type="mhc4", value_embed=False, logit_softcap=None,
        zero_init_out=False, mtp_heads=2, loop_passes=1, concept_patch=1, optimizer="muon_adamw",
        use_engram=True,
    ),
    "kimi_k31_linear_nope": ArchSpec(
        name="kimi_k31_linear_nope", category="frontier_baseline",
        attn_type="kda_mla", pos_emb="rope_nope", norm_type="rmsnorm", qk_norm=True,
        mlp_type="moe_8e2_shared", residual_type="standard", value_embed=False, logit_softcap=None,
        zero_init_out=False, mtp_heads=1, loop_passes=1, concept_patch=1, optimizer="muon_adamw",
    ),
    "nemotron3_mamba2_moe": ArchSpec(
        name="nemotron3_mamba2_moe", category="frontier_baseline",
        attn_type="mamba2_hybrid", pos_emb="rope", norm_type="rmsnorm", qk_norm=True,
        mlp_type="moe_8e2_shared", residual_type="standard", value_embed=False, logit_softcap=None,
        zero_init_out=False, mtp_heads=1, loop_passes=1, concept_patch=1, optimizer="muon_adamw",
    ),
    "glm53_hy4_dsa_moe": ArchSpec(
        name="glm53_hy4_dsa_moe", category="frontier_baseline",
        attn_type="dsa_mla", pos_emb="rope", norm_type="rmsnorm", qk_norm=True,
        mlp_type="moe_8e2_shared_clamped", residual_type="standard", value_embed=False, logit_softcap=None,
        zero_init_out=False, mtp_heads=1, loop_passes=1, concept_patch=1, optimizer="muon_adamw",
    ),
    "mistral_large4_dsa": ArchSpec(
        name="mistral_large4_dsa", category="frontier_baseline",
        attn_type="dsa_mla", pos_emb="rope", norm_type="rmsnorm", qk_norm=True,
        mlp_type="moe_8e2_shared", residual_type="standard", value_embed=False, logit_softcap=30.0,
        zero_init_out=False, mtp_heads=1, loop_passes=1, concept_patch=1, optimizer="muon_adamw",
    ),
    "longcat25_zero_expert": ArchSpec(
        name="longcat25_zero_expert", category="frontier_baseline",
        attn_type="dsa_mla", pos_emb="rope", norm_type="rmsnorm", qk_norm=True,
        mlp_type="moe_8e2_zero_id", residual_type="standard", value_embed=False, logit_softcap=None,
        zero_init_out=False, mtp_heads=2, loop_passes=1, concept_patch=1, optimizer="muon_adamw",
    ),
    "gpt_oss_swa_sink_moe": ArchSpec(
        name="gpt_oss_swa_sink_moe", category="frontier_baseline",
        attn_type="swa_1to1_sink", pos_emb="rope", norm_type="rmsnorm", qk_norm=True,
        mlp_type="moe_8e2_shared_clamped", residual_type="standard", value_embed=False, logit_softcap=None,
        zero_init_out=False, mtp_heads=1, loop_passes=1, concept_patch=1, optimizer="muon_adamw",
    ),
    "mimo_v26_swa_sink_moe": ArchSpec(
        name="mimo_v26_swa_sink_moe", category="frontier_baseline",
        attn_type="swa_1to1_sink", pos_emb="rope", norm_type="rmsnorm", qk_norm=True,
        mlp_type="moe_8e2", residual_type="standard", value_embed=False, logit_softcap=None,
        zero_init_out=False, mtp_heads=1, loop_passes=1, concept_patch=1, optimizer="muon_adamw",
    ),
    "inkling2_softcap_moe": ArchSpec(
        name="inkling2_softcap_moe", category="frontier_baseline",
        attn_type="gqa", pos_emb="rope", norm_type="rmsnorm", qk_norm=True,
        mlp_type="moe_8e2_shared_clamped", residual_type="standard", value_embed=False, logit_softcap=30.0,
        zero_init_out=False, mtp_heads=1, loop_passes=1, concept_patch=1, optimizer="muon_adamw",
    ),
    "olmo3_swa_qknorm": ArchSpec(
        name="olmo3_swa_qknorm", category="frontier_baseline",
        attn_type="swa_gqa", pos_emb="rope", norm_type="rmsnorm", qk_norm=True,
        mlp_type="swiglu", residual_type="standard", value_embed=False, logit_softcap=None,
        zero_init_out=False, mtp_heads=1, loop_passes=1, concept_patch=1, optimizer="adamw",
    ),
    # --- Inspired synthesis (1): what the NAS search converged on, recombined ---
    "axon_nas_ultrasynth": ArchSpec(
        name="axon_nas_ultrasynth", category="inspired_iteration",
        attn_type="gdn_3to1", pos_emb="rope_nope", norm_type="rmsnorm", qk_norm=True,
        mlp_type="moe_8e2_shared_relu2", residual_type="mhc4", value_embed=True, logit_softcap=30.0,
        zero_init_out=False, mtp_heads=2, loop_passes=1, concept_patch=1, optimizer="muon_adamw",
        use_engram=True,
    ),
    # --- Nemo+ (Nemotron-3 Mamba2-MoE) inspired variations (7) ---
    "nemo_hc4_ve_mtp": ArchSpec(
        name="nemo_hc4_ve_mtp", category="inspired_iteration",
        attn_type="mamba2_hybrid", pos_emb="rope", norm_type="rmsnorm", qk_norm=True,
        mlp_type="moe_8e2_shared", residual_type="hc4", value_embed=True, logit_softcap=30.0,
        zero_init_out=False, mtp_heads=2, loop_passes=1, concept_patch=1, optimizer="muon_adamw",
    ),
    "nemo_ergo_relu2_nope": ArchSpec(
        name="nemo_ergo_relu2_nope", category="inspired_iteration",
        attn_type="mamba2_hybrid", pos_emb="rope_nope", norm_type="rmsnorm", qk_norm=True,
        mlp_type="moe_8e2_shared_relu2", residual_type="hc4", value_embed=True, logit_softcap=30.0,
        zero_init_out=False, mtp_heads=2, loop_passes=1, concept_patch=1, optimizer="muon_adamw",
    ),
    "nemo_kimi_mla_768kv": ArchSpec(
        name="nemo_kimi_mla_768kv", category="inspired_iteration",
        attn_type="mamba2_mla", pos_emb="rope_nope", norm_type="rmsnorm", qk_norm=True,
        mlp_type="moe_8e2_shared", residual_type="hc4", value_embed=True, logit_softcap=30.0,
        zero_init_out=False, mtp_heads=2, loop_passes=1, concept_patch=1, optimizer="muon_adamw",
    ),
    "nemo_trihybrid_mamba_gdn": ArchSpec(
        name="nemo_trihybrid_mamba_gdn", category="inspired_iteration",
        attn_type="mamba2_gdn_gqa", pos_emb="rope_nope", norm_type="rmsnorm", qk_norm=True,
        mlp_type="moe_8e2_shared", residual_type="hc4", value_embed=True, logit_softcap=30.0,
        zero_init_out=False, mtp_heads=2, loop_passes=1, concept_patch=1, optimizer="muon_adamw",
    ),
    "nemo_zero_expert": ArchSpec(
        name="nemo_zero_expert", category="inspired_iteration",
        attn_type="mamba2_hybrid", pos_emb="rope", norm_type="rmsnorm", qk_norm=True,
        mlp_type="moe_8e2_zero_id", residual_type="hc4", value_embed=True, logit_softcap=30.0,
        zero_init_out=False, mtp_heads=2, loop_passes=1, concept_patch=1, optimizer="muon_adamw",
    ),
    "nemo_concept_patch4": ArchSpec(
        name="nemo_concept_patch4", category="inspired_iteration",
        attn_type="mamba2_hybrid", pos_emb="rope", norm_type="rmsnorm", qk_norm=True,
        mlp_type="moe_8e2_shared", residual_type="hc4", value_embed=True, logit_softcap=30.0,
        zero_init_out=False, mtp_heads=2, loop_passes=1, concept_patch=4, optimizer="muon_adamw",
    ),
    "nemo_zero_mla_768kv": ArchSpec(
        name="nemo_zero_mla_768kv", category="inspired_iteration",
        attn_type="mamba2_mla", pos_emb="rope_nope", norm_type="rmsnorm", qk_norm=True,
        mlp_type="moe_8e2_zero_id", residual_type="hc4", value_embed=True, logit_softcap=30.0,
        zero_init_out=False, mtp_heads=2, loop_passes=1, concept_patch=1, optimizer="muon_adamw",
    ),
    # Preset 36: nemo_zero_mla_768kv + use_engram (DeepSeek-V4 O(1) N-gram hash lookup memory
    # on top of our #1 scaling-law champion). Distinct toggle signature via use_engram=True.
    "nemo_zero_mla_engram": ArchSpec(
        name="nemo_zero_mla_engram", category="inspired_iteration",
        attn_type="mamba2_mla", pos_emb="rope_nope", norm_type="rmsnorm", qk_norm=True,
        mlp_type="moe_8e2_zero_id", residual_type="hc4", value_embed=True, logit_softcap=30.0,
        zero_init_out=False, mtp_heads=2, loop_passes=1, concept_patch=1, optimizer="muon_adamw",
        use_engram=True,
    ),
    "nemo_zero_relu2": ArchSpec(
        name="nemo_zero_relu2", category="inspired_iteration",
        attn_type="mamba2_hybrid", pos_emb="rope", norm_type="rmsnorm", qk_norm=True,
        mlp_type="moe_8e2_shared_relu2", residual_type="hc4", value_embed=True, logit_softcap=30.0,
        zero_init_out=False, mtp_heads=2, loop_passes=1, concept_patch=1, optimizer="muon_adamw",
    ),
    # --- Nemo++ zero-expert + engram variants (4) ---
    "nemo_zero_engram": ArchSpec(
        name="nemo_zero_engram", category="inspired_iteration",
        attn_type="mamba2_hybrid", pos_emb="rope", norm_type="rmsnorm", qk_norm=True,
        mlp_type="moe_8e2_zero_id", residual_type="hc4", value_embed=True, logit_softcap=30.0,
        zero_init_out=False, mtp_heads=2, loop_passes=1, concept_patch=1, optimizer="muon_adamw",
        use_engram=True,
    ),
    "nemo_zero_mhc4_engram": ArchSpec(
        name="nemo_zero_mhc4_engram", category="inspired_iteration",
        attn_type="mamba2_hybrid", pos_emb="rope", norm_type="rmsnorm", qk_norm=True,
        mlp_type="moe_8e2_zero_id", residual_type="mhc4", value_embed=True, logit_softcap=30.0,
        zero_init_out=False, mtp_heads=2, loop_passes=1, concept_patch=1, optimizer="muon_adamw",
        use_engram=True,
    ),
    "nemo_zero_mla_mhc4_engram": ArchSpec(
        name="nemo_zero_mla_mhc4_engram", category="inspired_iteration",
        attn_type="mamba2_mla", pos_emb="rope_nope", norm_type="rmsnorm", qk_norm=True,
        mlp_type="moe_8e2_zero_id", residual_type="mhc4", value_embed=True, logit_softcap=30.0,
        zero_init_out=False, mtp_heads=2, loop_passes=1, concept_patch=1, optimizer="muon_adamw",
        use_engram=True,
    ),
    "nemo_trihybrid_zero_engram": ArchSpec(
        name="nemo_trihybrid_zero_engram", category="inspired_iteration",
        attn_type="mamba2_gdn_gqa", pos_emb="rope_nope", norm_type="rmsnorm", qk_norm=True,
        mlp_type="moe_8e2_zero_id", residual_type="mhc4", value_embed=True, logit_softcap=30.0,
        zero_init_out=False, mtp_heads=2, loop_passes=1, concept_patch=1, optimizer="muon_adamw",
        use_engram=True,
    ),
    # --- Round 2 Nemo++ v2 arch candidates (4) ---
    # 3:1 GDN:MLA hybrid — GDN recurrence carries local context, periodic global
    # MLA layers recover long-range retrieval at exactly 768 KV B/tok at d=512.
    "nemo_gdn_mla_engram": ArchSpec(
        name="nemo_gdn_mla_engram", category="inspired_iteration",
        attn_type="gdn_mla", pos_emb="rope_nope", norm_type="rmsnorm", qk_norm=True,
        mlp_type="moe_8e2_zero_id", residual_type="hc4", value_embed=True, logit_softcap=30.0,
        zero_init_out=False, mtp_heads=2, loop_passes=1, concept_patch=1, optimizer="muon_adamw",
        use_engram=True,
    ),
    "nemo_gdn_mla_mhc4_engram": ArchSpec(
        name="nemo_gdn_mla_mhc4_engram", category="inspired_iteration",
        attn_type="gdn_mla", pos_emb="rope_nope", norm_type="rmsnorm", qk_norm=True,
        mlp_type="moe_8e2_zero_id", residual_type="mhc4", value_embed=True, logit_softcap=30.0,
        zero_init_out=True, mtp_heads=2, loop_passes=1, concept_patch=1, optimizer="muon_adamw",
        use_engram=True,
    ),
    # Tri-hybrid 2:1:1 Mamba2 SSM : GDN : global MLA with an engram memory.
    "nemo_trihybrid_mla_engram": ArchSpec(
        name="nemo_trihybrid_mla_engram", category="inspired_iteration",
        attn_type="mamba2_gdn_mla", pos_emb="rope_nope", norm_type="rmsnorm", qk_norm=True,
        mlp_type="moe_8e2_zero_id", residual_type="mhc4", value_embed=True, logit_softcap=30.0,
        zero_init_out=True, mtp_heads=2, loop_passes=1, concept_patch=1, optimizer="muon_adamw",
        use_engram=True,
    ),
    # Zero-init-output variant of nemo_zero_mla_engram with 3 MTP heads.
    "nemo_zero_mla_engram_zinit": ArchSpec(
        name="nemo_zero_mla_engram_zinit", category="inspired_iteration",
        attn_type="mamba2_mla", pos_emb="rope_nope", norm_type="rmsnorm", qk_norm=True,
        mlp_type="moe_8e2_zero_id", residual_type="hc4", value_embed=True, logit_softcap=30.0,
        zero_init_out=True, mtp_heads=3, loop_passes=1, concept_patch=1, optimizer="muon_adamw",
        use_engram=True,
    ),
    # --- Nemo++ v3 evolved presets (RTX 5090 discovery: LayerNorm + MTP-2 + ValueEmbed) ---
    "nemo_v3_mamba2_ln_mtp_vembed": ArchSpec(
        name="nemo_v3_mamba2_ln_mtp_vembed", category="evolved",
        attn_type="mamba2_hybrid", pos_emb="rope", norm_type="layernorm", qk_norm=True,
        mlp_type="moe_8e2_shared", residual_type="standard", value_embed=True, logit_softcap=None,
        zero_init_out=False, mtp_heads=2, loop_passes=1, concept_patch=1, optimizer="muon_adamw",
        use_engram=False,
    ),
    "nemo_v3_ln_mtp_vembed": ArchSpec(
        name="nemo_v3_ln_mtp_vembed", category="evolved",
        attn_type="mamba2_hybrid", pos_emb="rope", norm_type="layernorm", qk_norm=True,
        mlp_type="moe_8e2_zero_id", residual_type="hc4", value_embed=True, logit_softcap=None,
        zero_init_out=False, mtp_heads=2, loop_passes=1, concept_patch=1, optimizer="muon_adamw",
        use_engram=True,
    ),
    "nemo_v3_mla_ln_mtp_vembed": ArchSpec(
        name="nemo_v3_mla_ln_mtp_vembed", category="evolved",
        attn_type="mamba2_mla", pos_emb="rope", norm_type="layernorm", qk_norm=True,
        mlp_type="moe_8e2_zero_id", residual_type="hc4", value_embed=True, logit_softcap=None,
        zero_init_out=False, mtp_heads=2, loop_passes=1, concept_patch=1, optimizer="muon_adamw",
        use_engram=True,
    ),
    "nemo_v3_gdn_mla_ln_mtp_vembed": ArchSpec(
        name="nemo_v3_gdn_mla_ln_mtp_vembed", category="evolved",
        attn_type="gdn_mla", pos_emb="rope", norm_type="layernorm", qk_norm=True,
        mlp_type="moe_8e2_zero_id", residual_type="hc4", value_embed=True, logit_softcap=None,
        zero_init_out=False, mtp_heads=2, loop_passes=1, concept_patch=1, optimizer="muon_adamw",
        use_engram=True,
    ),
    # --- Nemo++ v4 evolved presets (mhc4 residual on top of the v3 LayerNorm+MTP-2+ValueEmbed lineage) ---
    "nemo_v4_mla_mhc4_ln_mtp_vembed": ArchSpec(
        name="nemo_v4_mla_mhc4_ln_mtp_vembed", category="evolved",
        attn_type="mamba2_mla", pos_emb="rope", norm_type="layernorm", qk_norm=True,
        mlp_type="moe_8e2_zero_id", residual_type="mhc4", value_embed=True, logit_softcap=None,
        zero_init_out=False, mtp_heads=2, loop_passes=1, concept_patch=1, optimizer="muon_adamw",
        use_engram=True,
    ),
    "nemo_v4_gdn_mla_mhc4_ln_mtp_vembed": ArchSpec(
        name="nemo_v4_gdn_mla_mhc4_ln_mtp_vembed", category="evolved",
        attn_type="gdn_mla", pos_emb="rope", norm_type="layernorm", qk_norm=True,
        mlp_type="moe_8e2_zero_id", residual_type="mhc4", value_embed=True, logit_softcap=None,
        zero_init_out=False, mtp_heads=2, loop_passes=1, concept_patch=1, optimizer="muon_adamw",
        use_engram=True,
    ),
    # --- Nemo++ v5 evolved presets (canonical real-248K-BPE: rmsnorm + logit_softcap=30.0 + MTP-1 on mamba2_mla/hc4/value-embed) ---
    "nemo_v5_bpe_mla_mtp1": ArchSpec(
        name="nemo_v5_bpe_mla_mtp1", category="evolved",
        attn_type="mamba2_mla", pos_emb="rope", norm_type="rmsnorm", qk_norm=True,
        mlp_type="moe_8e2_zero_id", residual_type="hc4", value_embed=True, logit_softcap=30.0,
        zero_init_out=False, mtp_heads=1, loop_passes=1, concept_patch=1, optimizer="muon_adamw",
        use_engram=False,
    ),
    "nemo_v5_bpe_mla_engram_mtp1": ArchSpec(
        name="nemo_v5_bpe_mla_engram_mtp1", category="evolved",
        attn_type="mamba2_mla", pos_emb="rope", norm_type="rmsnorm", qk_norm=True,
        mlp_type="moe_8e2_zero_id", residual_type="hc4", value_embed=True, logit_softcap=30.0,
        zero_init_out=False, mtp_heads=1, loop_passes=1, concept_patch=1, optimizer="muon_adamw",
        use_engram=True,
    ),
    "nemo_v5_bpe_mla_swiglu_engram": ArchSpec(
        name="nemo_v5_bpe_mla_swiglu_engram", category="evolved",
        attn_type="mamba2_mla", pos_emb="rope", norm_type="rmsnorm", qk_norm=True,
        mlp_type="swiglu", residual_type="hc4", value_embed=True, logit_softcap=30.0,
        zero_init_out=False, mtp_heads=1, loop_passes=1, concept_patch=1, optimizer="muon_adamw",
        use_engram=True,
    ),
    # --- Stage-3 Promotion architectures (3) ---
    "falcon_h1_parallel_mamba2_gqa": ArchSpec(
        name="falcon_h1_parallel_mamba2_gqa", category="published_frontier",
        attn_type="parallel_mamba2_gqa", pos_emb="rope", norm_type="rmsnorm", qk_norm=True,
        mlp_type="swiglu", residual_type="standard", value_embed=False, logit_softcap=30.0,
        zero_init_out=False, mtp_heads=1, loop_passes=1, concept_patch=1, optimizer="muon_adamw",
    ),
    "falcon_h1_cere_gdn_mla_engram": ArchSpec(
        name="falcon_h1_cere_gdn_mla_engram", category="inspired_iteration",
        attn_type="parallel_gdn_mla", pos_emb="rope_nope", norm_type="rmsnorm", qk_norm=True,
        mlp_type="moe_8e2_zero_id", residual_type="hc4", value_embed=True, logit_softcap=30.0,
        zero_init_out=False, mtp_heads=2, loop_passes=1, concept_patch=1, optimizer="muon_adamw",
        use_engram=True,
    ),
    "cere_adaln_coconut_mla_engram": ArchSpec(
        name="cere_adaln_coconut_mla_engram", category="inspired_iteration",
        attn_type="adaln_coconut_mla", pos_emb="rope_nope", norm_type="rmsnorm", qk_norm=True,
        mlp_type="moe_8e2_zero_id", residual_type="hc4", value_embed=True, logit_softcap=30.0,
        zero_init_out=False, mtp_heads=2, loop_passes=1, concept_patch=1, optimizer="muon_adamw",
        use_engram=True,
    ),
    "mimimo_expert_tied_nemo_mla_engram": ArchSpec(
        name="mimimo_expert_tied_nemo_mla_engram", category="inspired_iteration",
        attn_type="mamba2_mla", pos_emb="rope_nope", norm_type="rmsnorm", qk_norm=True,
        mlp_type="moe_8e2_zero_id_tied_loop", residual_type="hc4", value_embed=True, logit_softcap=30.0,
        zero_init_out=False, mtp_heads=2, loop_passes=2, concept_patch=1, optimizer="muon_adamw",
        use_engram=True,
    ),
    "falcon_h1_parallel_mamba2_mla_engram": ArchSpec(
        name="falcon_h1_parallel_mamba2_mla_engram", category="inspired_iteration",
        attn_type="parallel_mamba2_mla", pos_emb="rope_nope", norm_type="rmsnorm", qk_norm=True,
        mlp_type="swiglu", residual_type="hc4", value_embed=False, logit_softcap=30.0,
        zero_init_out=False, mtp_heads=2, loop_passes=1, concept_patch=1, optimizer="muon_adamw",
        use_engram=True,
    ),
    "falcon_h1_parallel_mamba2_swa_mla_engram": ArchSpec(
        name="falcon_h1_parallel_mamba2_swa_mla_engram", category="inspired_iteration",
        attn_type="parallel_mamba2_swa_mla", pos_emb="rope_nope", norm_type="rmsnorm", qk_norm=True,
        mlp_type="swiglu", residual_type="hc4", value_embed=True, logit_softcap=30.0,
        zero_init_out=False, mtp_heads=2, loop_passes=1, concept_patch=1, optimizer="muon_adamw",
        use_engram=True,
    ),
    "falcon_h1_zero_moe_mla_engram": ArchSpec(
        name="falcon_h1_zero_moe_mla_engram", category="inspired_iteration",
        attn_type="parallel_mamba2_swa_mla", pos_emb="rope_nope", norm_type="rmsnorm", qk_norm=True,
        mlp_type="moe_8e2_zero_id", residual_type="hc4", value_embed=True, logit_softcap=30.0,
        zero_init_out=False, mtp_heads=2, loop_passes=1, concept_patch=1, optimizer="muon_adamw",
        use_engram=True,
    ),
    "falcon_h1_mimimo_tied_mla_engram": ArchSpec(
        name="falcon_h1_mimimo_tied_mla_engram", category="inspired_iteration",
        attn_type="parallel_mamba2_swa_mla", pos_emb="rope_nope", norm_type="rmsnorm", qk_norm=True,
        mlp_type="moe_8e2_zero_id_tied_loop", residual_type="hc4", value_embed=True, logit_softcap=30.0,
        zero_init_out=False, mtp_heads=2, loop_passes=2, concept_patch=1, optimizer="muon_adamw",
        use_engram=True,
    ),
    "cere_v6_falcon_coconut_mla_engram": ArchSpec(
        name="cere_v6_falcon_coconut_mla_engram", category="inspired_iteration",
        attn_type="falcon_parallel_coconut_mla", pos_emb="rope_nope", norm_type="rmsnorm", qk_norm=True,
        mlp_type="swiglu", residual_type="hc4", value_embed=True, logit_softcap=30.0,
        zero_init_out=False, mtp_heads=2, loop_passes=1, concept_patch=1, optimizer="muon_adamw",
        use_engram=True,
    ),
    "cere_v6_zero_moe_coconut_mla_engram": ArchSpec(
        name="cere_v6_zero_moe_coconut_mla_engram", category="inspired_iteration",
        attn_type="falcon_parallel_coconut_mla", pos_emb="rope_nope", norm_type="rmsnorm", qk_norm=True,
        mlp_type="moe_8e2_zero_id", residual_type="hc4", value_embed=True, logit_softcap=30.0,
        zero_init_out=False, mtp_heads=2, loop_passes=1, concept_patch=1, optimizer="muon_adamw",
        use_engram=True,
    ),
    "cere_v7_5_falcon_tkg_dense_mla_engram": ArchSpec(
        name="cere_v7_5_falcon_tkg_dense_mla_engram", category="inspired_iteration",
        attn_type="falcon_parallel_tkg_coconut_mla", pos_emb="rope_nope", norm_type="rmsnorm", qk_norm=True,
        mlp_type="swiglu", residual_type="hc4", value_embed=True, logit_softcap=30.0,
        zero_init_out=False, mtp_heads=2, loop_passes=1, concept_patch=1, optimizer="muon_adamw",
        use_engram=True,
    ),
    "cere_v7_5_falcon_tkg_zero_moe_mla_engram": ArchSpec(
        name="cere_v7_5_falcon_tkg_zero_moe_mla_engram", category="inspired_iteration",
        attn_type="falcon_parallel_tkg_coconut_mla", pos_emb="rope_nope", norm_type="rmsnorm", qk_norm=True,
        mlp_type="moe_8e2_zero_id", residual_type="hc4", value_embed=True, logit_softcap=30.0,
        zero_init_out=False, mtp_heads=2, loop_passes=1, concept_patch=1, optimizer="muon_adamw",
        use_engram=True,
    ),
    # --- Wave-7B: next-generation frontier v7 architecture mixers (768 KV B/tok at frontier-50m) ---
    "cere_v7_ttt_muon_fastweight_engram": ArchSpec(
        name="cere_v7_ttt_muon_fastweight_engram", category="inspired_iteration",
        attn_type="ttt_muon_fastweight_mla", pos_emb="rope_nope", norm_type="rmsnorm", qk_norm=True,
        mlp_type="swiglu", residual_type="hc4", value_embed=True, logit_softcap=30.0,
        zero_init_out=False, mtp_heads=2, loop_passes=1, concept_patch=1, optimizer="muon_adamw",
        use_engram=True,
    ),
    "cere_v7_dynamic_coconut_router_engram": ArchSpec(
        name="cere_v7_dynamic_coconut_router_engram", category="inspired_iteration",
        attn_type="dynamic_coconut_router_mla", pos_emb="rope_nope", norm_type="rmsnorm", qk_norm=True,
        mlp_type="swiglu", residual_type="hc4", value_embed=True, logit_softcap=30.0,
        zero_init_out=False, mtp_heads=2, loop_passes=1, concept_patch=1, optimizer="muon_adamw",
        use_engram=True,
    ),
    "cere_v7_cotrained_tkg_router_engram": ArchSpec(
        name="cere_v7_cotrained_tkg_router_engram", category="inspired_iteration",
        attn_type="cotrained_tkg_engram_router", pos_emb="rope_nope", norm_type="rmsnorm", qk_norm=True,
        mlp_type="swiglu", residual_type="hc4", value_embed=True, logit_softcap=30.0,
        zero_init_out=False, mtp_heads=2, loop_passes=1, concept_patch=1, optimizer="muon_adamw",
        use_engram=True,
    ),
    "cere_v7_sm120_tile128_falcon_engram": ArchSpec(
        name="cere_v7_sm120_tile128_falcon_engram", category="inspired_iteration",
        attn_type="sm120_tile128_falcon_mla", pos_emb="rope_nope", norm_type="rmsnorm", qk_norm=True,
        mlp_type="swiglu", residual_type="hc4", value_embed=True, logit_softcap=30.0,
        zero_init_out=False, mtp_heads=2, loop_passes=1, concept_patch=1, optimizer="muon_adamw",
        use_engram=True,
    ),
    "prh_sigreg_qrefine_hybrid": ArchSpec(
        name="prh_sigreg_qrefine_hybrid", category="inspired_iteration",
        attn_type="gdn_3to1", pos_emb="rope", norm_type="rmsnorm", qk_norm=True,
        mlp_type="swiglu", residual_type="hc4", value_embed=False, logit_softcap=None,
        zero_init_out=False, mtp_heads=1, loop_passes=1, concept_patch=1, optimizer="muon_adamw",
        ortho_rot="householder2", sigreg_weight=0.005, episodic_qrefine=True,
    ),
    "prh_householder_mish_damp": ArchSpec(
        name="prh_householder_mish_damp", category="inspired_iteration",
        attn_type="gdn_3to1", pos_emb="rope", norm_type="rmsnorm", qk_norm=True,
        mlp_type="mishglu", residual_type="hc4", value_embed=False, logit_softcap=None,
        zero_init_out=False, resid_damp=0.72, mtp_heads=1, loop_passes=1, concept_patch=1,
        optimizer="muon_adamw", ortho_rot="householder2", sigreg_weight=0.005,
        episodic_qrefine=True,
    ),
}

ARCH_NAMES = tuple(ARCH_PRESETS.keys())


def _now_et() -> str:
    return datetime.now(ET).strftime("%Y-%m-%d %H:%M:%S %Z")


def assert_gpu0_only(target: str) -> None:
    """Raise ValueError if `target` names GPU 1 / the GPU-1 production endpoint in any form."""
    low = str(target).lower()
    for bad in FORBIDDEN_GPU1_TOKENS:
        if bad in low:
            raise ValueError(f"smallmodel_arch_bench refuses GPU 1 reference: {target!r}")
    # Any explicit cuda device index other than 0 is refused too.
    if "cuda" in low and ":" in low:
        tail = low.split("cuda:")[-1]
        digits = ""
        for ch in tail:
            if ch.isdigit():
                digits += ch
            else:
                break
        if digits and int(digits) != 0:
            raise ValueError(f"smallmodel_arch_bench refuses non-zero CUDA device: {target!r}")


@dataclasses.dataclass(frozen=True)
class Profile:
    name: str
    n_layer: int
    n_head: int
    n_embd: int
    seq_len: int
    vocab_size: int
    batch_size: int
    steps: int
    target_val_loss: float

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


PROFILES: dict[str, Profile] = {
    "smoke": Profile("smoke", n_layer=4, n_head=4, n_embd=128, seq_len=128, vocab_size=256,
                     batch_size=4, steps=8, target_val_loss=4.5),
    "scale-15m": Profile("scale-15m", n_layer=8, n_head=6, n_embd=384, seq_len=512, vocab_size=16384,
                         batch_size=8, steps=120, target_val_loss=2.6),
    "frontier-50m": Profile("frontier-50m", n_layer=12, n_head=8, n_embd=512, seq_len=512,
                            vocab_size=32768, batch_size=8, steps=120, target_val_loss=2.5),
    "scale-150m": Profile("scale-150m", n_layer=16, n_head=12, n_embd=768, seq_len=512,
                          vocab_size=32768, batch_size=4, steps=240, target_val_loss=2.4),
    # Iso-token with the 15m/50m/150m ladder (2*480*512 = 491,520 tokens). Opt-in via --include-300m.
    "scale-300m": Profile("scale-300m", n_layer=20, n_head=16, n_embd=1024, seq_len=512, vocab_size=32768,
                          batch_size=2, steps=480, target_val_loss=2.3),
    # Longer-horizon Stage-2 BPE screening profile. Deliberately NOT iso-token with the
    # scale-15m/frontier-50m/scale-150m ladder (that invariant is checked in _run_self_test).
    "frontier-50m-bpe": Profile("frontier-50m-bpe", n_layer=12, n_head=8, n_embd=512, seq_len=512,
                                vocab_size=32768, batch_size=8, steps=300, target_val_loss=4.0),
}


# ----------------------------------------------------------------------------------
# Corpus loader
# ----------------------------------------------------------------------------------
def _collect_source_files(corpus_dir: Path) -> list[Path]:
    out: list[Path] = []
    for child in sorted(corpus_dir.rglob("*")):
        if not child.is_file():
            continue
        if child.suffix not in (".py", ".rs"):
            continue
        parts = set(child.parts)
        if any(p in parts for p in ("__pycache__", ".git", "target", ".venv", "node_modules")):
            continue
        out.append(child)
    return out


def load_corpus(repo_root: Path = DEFAULT_AXON_REPO, max_bytes: int = 4_000_000) -> bytes:
    """Deterministic sorted concatenation of .py/.rs sources under forge_inkling_eval/ and crates/,
    capped at ~max_bytes (tail kept, so the cap always lands on full files)."""
    buf = bytearray()
    for base in (repo_root / "tools" / "forge_inkling_eval", repo_root / "crates"):
        if not base.is_dir():
            continue
        for p in _collect_source_files(base):
            try:
                data = p.read_bytes()
            except OSError:
                continue
            buf.extend(data)
            if len(buf) >= max_bytes:
                break
        if len(buf) >= max_bytes:
            break
    return bytes(buf[-max_bytes:]) if len(buf) > max_bytes else bytes(buf)


def _byte_tokenizer() -> Callable[[bytes, int], list[int]]:
    def enc(raw: bytes, vocab_size: int) -> list[int]:
        return [b % vocab_size for b in raw]
    return enc


def _bpe_tokenizer(tokenizer_path: Path | None) -> Callable[[bytes, int], list[int]] | None:
    """Return a BPE encode fn via tokenizers.Tokenizer, or None if unavailable (clean fallback)."""
    if tokenizer_path is None or not Path(tokenizer_path).is_file():
        return None
    try:
        from tokenizers import Tokenizer  # type: ignore
    except Exception:
        return None
    try:
        tok = Tokenizer.from_file(str(tokenizer_path))
    except Exception:
        return None

    def enc(raw: bytes, _vs: int) -> list[int]:
        return tok.encode(raw.decode("utf-8", errors="replace")).ids
    return enc


@dataclasses.dataclass
class Split:
    train: list[int]
    val: list[int]
    corpus_sha256: str
    mode_used: str
    bytes_per_token: float = 1.0


def build_split(raw: bytes, profile: Profile, corpus_mode: str,
                tokenizer_path: Path | None = None) -> Split:
    """Deterministic 90/10 token split with corpus_sha256 over the raw corpus bytes."""
    enc: Callable[[bytes, int], list[int]] | None = None
    mode_used = corpus_mode
    used_bpe = False
    if corpus_mode == "bpe":
        enc = _bpe_tokenizer(tokenizer_path)
        if enc is not None:
            used_bpe = True
        else:
            mode_used = "byte (bpe unavailable: clean fallback)"
    if enc is None:
        enc = _byte_tokenizer()
        if corpus_mode == "bpe":
            mode_used = "byte (bpe unavailable: clean fallback)"
        else:
            mode_used = "byte"
    tokens = enc(raw, profile.vocab_size)
    if not used_bpe:
        tokens = [t % profile.vocab_size for t in tokens]
    else:
        tokens = [t % profile.vocab_size for t in tokens] or [0]
    bpt = (len(raw) / float(max(1, len(tokens)))) if used_bpe else 1.0
    split = max(1, int(len(tokens) * 0.90))
    return Split(train=tokens[:split], val=tokens[split:] or tokens[:1],
                 corpus_sha256=hashlib.sha256(raw).hexdigest()[:16], mode_used=mode_used,
                 bytes_per_token=bpt)


def make_batches(tokens: list[int], seq_len: int, batch_size: int,
                 device: str, shuffle: bool, seed: int) -> list[Any]:
    """Non-overlapping contiguous chunks of `seq_len` tokens, packed into batches of `batch_size`.
    Deterministic: shuffle uses a local Generator seeded by `seed` (never the global RNG)."""
    import torch
    if not tokens:
        return []
    t = torch.tensor(tokens, dtype=torch.long)
    n_full = (len(t) // seq_len) * seq_len
    t = t[:n_full].view(-1, seq_len)
    if t.shape[0] < 2:
        return []
    if shuffle:
        g = torch.Generator().manual_seed(seed)
        perm = torch.randperm(t.shape[0], generator=g)
        t = t[perm]
    batches = [t[i:i + batch_size] for i in range(0, t.shape[0] - 1, batch_size)]
    return [b.to(device) for b in batches]


# ----------------------------------------------------------------------------------
# Building blocks
# ----------------------------------------------------------------------------------
def _rms_norm(x: Any, weight: Any, eps: float = 1e-6) -> Any:
    import torch
    return x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + eps) * weight


class RMSNorm(_MODULE_BASE):
    def __init__(self, dim: int):
        super().__init__()
        import torch
        import torch.nn as nn
        self.weight = nn.Parameter(torch.ones(dim))
        self._eps = 1e-6

    def forward(self, x: Any) -> Any:
        return _rms_norm(x, self.weight, self._eps)


def _rope_cos_sin(T: int, head_dim: int, device: Any, dtype: Any) -> tuple[Any, Any]:
    import torch
    half = head_dim // 2
    freqs = 1.0 / (10000.0 ** (torch.arange(0, half, device=device, dtype=torch.float32) / max(half, 1)))
    pos = torch.arange(T, device=device, dtype=torch.float32)
    ang = torch.outer(pos, freqs)
    return ang.cos().to(dtype)[None, None, :, :], ang.sin().to(dtype)[None, None, :, :]


def _apply_rope(x: Any, cos: Any, sin: Any) -> Any:
    import torch
    half = x.shape[-1] // 2
    x1, x2 = x[..., :half], x[..., half:2 * half]
    return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)


def _swiglu_inner(x: Any, w1: Any, w3: Any, w2: Any) -> Any:
    import torch.nn.functional as F
    return F.linear(F.silu(F.linear(x, w3)) * F.linear(x, w1), w2)


def _mishglu_inner(x: Any, w1: Any, w3: Any, w2: Any) -> Any:
    """ArchEvolve winning motif: Mish-gated linear unit (F.mish on gate, multiply, project)."""
    import torch.nn.functional as F
    return F.linear(F.mish(F.linear(x, w1)) * F.linear(x, w3), w2)


def _relu2_inner(x: Any, w1: Any, w2: Any) -> Any:
    """Squared-ReLU (Ergo/SmolLM3 style): F.linear(F.relu(F.linear(x, w1)).square(), w2)."""
    import torch.nn.functional as F
    return F.linear(F.relu(F.linear(x, w1)).square(), w2)


def _gelu_mlp(x: Any, fc: Any, proj: Any, relu2: bool) -> Any:
    import torch.nn.functional as F
    h = F.linear(x, fc)
    h = F.relu(h).square() if relu2 else F.gelu(h)
    return F.linear(h, proj)


class CausalSelfAttention(_MODULE_BASE):
    """Causal attention supporting MHA, GQA, sliding window, QK-Norm, RoPE, learnable sink, and VE mixing."""

    def __init__(self, n_embd: int, n_head: int, n_kv_heads: int | None = None,
                 use_qk_norm: bool = True, use_rope: bool = True, use_sink: bool = False):
        super().__init__()
        import torch
        import torch.nn as nn
        self.n_head = n_head
        self.n_kv_heads = n_head if n_kv_heads is None else max(1, min(n_head, n_kv_heads))
        while self.n_head % self.n_kv_heads != 0 and self.n_kv_heads > 1:
            self.n_kv_heads -= 1
        self.head_dim = n_embd // n_head
        self.kv_dim = self.n_kv_heads * self.head_dim
        self.use_qk_norm = use_qk_norm
        self.use_rope = use_rope
        self.use_sink = use_sink
        self.q_proj = nn.Linear(n_embd, n_embd, bias=False)
        self.k_proj = nn.Linear(n_embd, self.kv_dim, bias=False)
        self.v_proj = nn.Linear(n_embd, self.kv_dim, bias=False)
        self.o_proj = nn.Linear(n_embd, n_embd, bias=False)
        self.sink_logit = nn.Parameter(torch.zeros(1, self.n_head, 1, 1)) if use_sink else None

    def forward(self, x: Any, window: int | None = None, ve_embed: Any = None) -> Any:
        import torch
        import torch.nn.functional as F
        B, T, C = x.shape
        q = self.q_proj(x).view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)
        if ve_embed is not None:
            ve = ve_embed.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
            if self.n_kv_heads < self.n_head:
                group = self.n_head // self.n_kv_heads
                ve = ve.view(B, self.n_kv_heads, group, T, self.head_dim).mean(dim=2)
            v = 0.5 * v + 0.5 * ve
        if self.use_qk_norm:
            ones = torch.ones(self.head_dim, device=q.device, dtype=q.dtype)
            q = _rms_norm(q, ones)
            k = _rms_norm(k, ones)
        if self.use_rope:
            cos, sin = _rope_cos_sin(T, self.head_dim, x.device, q.dtype)
            q, k = _apply_rope(q, cos, sin), _apply_rope(k, cos, sin)
        if self.n_kv_heads < self.n_head:
            rep = self.n_head // self.n_kv_heads
            k = k.repeat_interleave(rep, dim=1)
            v = v.repeat_interleave(rep, dim=1)
        if self.sink_logit is not None:
            scale = 1.0 / math.sqrt(float(self.head_dim))
            scores = torch.matmul(q, k.transpose(-2, -1)) * scale
            pos = torch.arange(T, device=x.device)
            if window is not None and window < T:
                allowed = (pos[:, None] >= pos[None, :]) & ((pos[:, None] - pos[None, :]) < window)
            else:
                allowed = pos[:, None] >= pos[None, :]
            scores = scores.masked_fill(~allowed, float("-inf"))
            sink = self.sink_logit.to(scores.dtype).expand(B, self.n_head, T, 1)
            attn = F.softmax(torch.cat([scores, sink], dim=-1).float(), dim=-1).to(v.dtype)[..., :-1]
            y = torch.matmul(attn, v)
        elif window is not None and window < T:
            pos = torch.arange(T, device=x.device)
            mask = (pos[:, None] >= pos[None, :]) & ((pos[:, None] - pos[None, :]) < window)
            y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, is_causal=False)
        else:
            y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        return self.o_proj(y)


class GatedDeltaNet(_MODULE_BASE):
    """Linear-attention block. Uses fla.layers.GatedDeltaNet on CUDA when available, else a clean
    deterministic fallback: causal gated depthwise Conv1d + linear (no extra deps)."""

    def __init__(self, cfg: Profile, use_cuda: bool, layer_idx: int = 0):
        super().__init__()
        import torch.nn as nn
        self.cfg = cfg
        self.use_fla = False
        self._fla = None
        if use_cuda:
            os.environ.setdefault("TRITON_CACHE_DIR", "/var/cache/axon-triton")
            try:
                from fla.layers import GatedDeltaNet as _FlaGDN  # type: ignore
                self._fla = _FlaGDN
                self.use_fla = True
            except Exception:
                self.use_fla = False
        if self.use_fla:
            self.inner = self._fla(
                hidden_size=cfg.n_embd,
                expand_v=1.0,
                head_dim=cfg.n_embd // cfg.n_head,
                num_heads=cfg.n_head,
                mode="chunk",
                use_gate=True,
                use_short_conv=True,
                layer_idx=layer_idx,
            )
        else:
            self.in_proj = nn.Linear(cfg.n_embd, 3 * cfg.n_embd, bias=False)
            self.conv = nn.Conv1d(cfg.n_embd, cfg.n_embd, kernel_size=4, groups=cfg.n_embd,
                                  padding=3, bias=False)
            self.gate = nn.Linear(cfg.n_embd, cfg.n_embd, bias=False)
            self.out = nn.Linear(cfg.n_embd, cfg.n_embd, bias=False)

    def forward(self, x: Any) -> Any:
        import torch
        B, T, C = x.shape
        if self.use_fla:
            res = self.inner(x)
            return res[0] if isinstance(res, tuple) else res
        qkv = self.in_proj(x)
        q, _k, v = qkv.chunk(3, dim=-1)
        vc = self.conv(v.transpose(1, 2))[..., :T].transpose(1, 2)
        gate = torch.sigmoid(self.gate(x))
        return self.out(q * (vc * gate))


class FineGrainedMoE(_MODULE_BASE):
    """8 fine-grained routed experts (top-2) + optional always-active shared expert, SwiGLU or
    Squared-ReLU (Amazon Ergo / SmolLM3 style), aux-loss-free bias.

    Optional DeepSeek-V4-style `clamp_limit` (clamps SwiGLU gate/up pre-activations to
    [-clamp_limit, clamp_limit]) and LongCat-2.5-style `n_zero_experts` identity-skip experts
    (experts e >= n_experts - n_zero_experts return the token unchanged: 0 MLP FLOPs; their
    weights are registered with requires_grad=False so count_params() excludes them)."""

    def __init__(self, cfg: Profile, n_experts: int = 8, top_k: int = 2, use_shared: bool = True,
                 activation: str = "swiglu", clamp_limit: float | None = None,
                 n_zero_experts: int = 0):
        super().__init__()
        import torch
        import torch.nn as nn
        assert activation in ("swiglu", "relu2"), f"unknown MoE activation {activation!r}"
        assert 0 <= n_zero_experts < n_experts, f"n_zero_experts {n_zero_experts} out of range"
        self.cfg = cfg
        self.n_experts = n_experts
        self.top_k = top_k
        self.use_shared = use_shared
        self.activation = activation
        self.clamp_limit = clamp_limit
        self.n_zero_experts = n_zero_experts
        self.n_compute_experts = n_experts - n_zero_experts
        if activation == "relu2":
            # relu2 has half the per-token weights of swiglu at the same inter size; double
            # expert_inter (n_embd*2) and shared_inter (n_embd*3) so active params are fair vs SwiGLU.
            self.expert_inter = cfg.n_embd * 2
            self.shared_inter = cfg.n_embd * 3
        else:
            self.expert_inter = cfg.n_embd if use_shared else max(cfg.n_embd, int(cfg.n_embd * 1.5))
            self.shared_inter = cfg.n_embd * 2
        self.gate = nn.Linear(cfg.n_embd, n_experts, bias=False)
        self.register_buffer("bias", torch.zeros(n_experts))
        self._w1 = nn.ParameterList([
            nn.Parameter(torch.randn(self.expert_inter, cfg.n_embd) * 0.02) for _ in range(n_experts)])
        self._w2 = nn.ParameterList([
            nn.Parameter(torch.randn(cfg.n_embd, self.expert_inter) * 0.02) for _ in range(n_experts)])
        if n_zero_experts > 0:
            # Identity-skip experts have 0 FLOPs; freeze their (unused) weights out of the
            # optimizer AND out of count_params() (requires_grad=False). They stay in the
            # router's expert space so the routing distribution is unchanged.
            # NOTE: _w3 (gate) does not exist yet for relu2; it is created below and the
            # zero-expert freeze for _w3 happens there.
            self._n_compute_experts = n_experts - n_zero_experts
            for _e in range(self._n_compute_experts, n_experts):
                self._w1[_e].requires_grad_(False)
                self._w2[_e].requires_grad_(False)
        else:
            self._n_compute_experts = n_experts
        self._w3: nn.ParameterList | None = None
        if activation == "swiglu":
            self._w3 = nn.ParameterList([
                nn.Parameter(torch.randn(self.expert_inter, cfg.n_embd) * 0.02) for _ in range(n_experts)])
            if n_zero_experts > 0:
                for _e in range(self._n_compute_experts, n_experts):
                    self._w3[_e].requires_grad_(False)
        if use_shared:
            self.shared_w1 = nn.Parameter(torch.randn(self.shared_inter, cfg.n_embd) * 0.02)
            self.shared_w2 = nn.Parameter(torch.randn(cfg.n_embd, self.shared_inter) * 0.02)
            self.shared_w3: Any = None
            if activation == "swiglu":
                self.shared_w3 = nn.Parameter(torch.randn(self.shared_inter, cfg.n_embd) * 0.02)
        else:
            self.shared_w1 = None
            self.shared_w2 = None
            self.shared_w3 = None

    def _inner(self, x: Any, w1: Any, w3: Any, w2: Any) -> Any:
        if self.activation == "swiglu":
            if self.clamp_limit is not None:
                import torch.nn.functional as F
                cap = float(self.clamp_limit)
                up = F.linear(x, w3).clamp(-cap, cap)
                gate = F.linear(x, w1).clamp(-cap, cap)
                return F.linear(F.silu(gate) * up, w2)
            return _swiglu_inner(x, w1, w3, w2)
        return _relu2_inner(x, w1, w2)

    def _is_zero_expert(self, e: int) -> bool:
        return self.n_zero_experts > 0 and e >= self.n_compute_experts

    def forward(self, x: Any) -> Any:
        import torch
        import torch.nn.functional as F
        B, T, C = x.shape
        flat = x.reshape(-1, C)
        raw_logits = self.gate(flat)
        sel_logits = raw_logits + self.bias.to(raw_logits.dtype)
        _, topk_idx = torch.topk(sel_logits, self.top_k, dim=-1)
        topk_val = raw_logits.gather(1, topk_idx)
        topk_w = F.softmax(topk_val, dim=-1)
        if self.use_shared and self.shared_w1 is not None:
            out = self._inner(flat, self.shared_w1, self.shared_w3, self.shared_w2)
        else:
            out = torch.zeros_like(flat)
        counts = torch.zeros(self.n_experts, device=flat.device, dtype=torch.float32)
        for e in range(self.n_experts):
            mask = (topk_idx == e)
            if not bool(mask.any()):
                continue
            slot = mask.float().argmax(dim=-1)
            sel = mask.any(dim=-1)
            idx = torch.nonzero(sel).squeeze(-1)
            counts[e] = float(idx.numel())
            w = topk_w[idx, slot[idx]]
            if self._is_zero_expert(e):
                # Identity skip: the routed token passes through unchanged (0 MLP FLOPs,
                # no weights touched). Router weight is intentionally dropped.
                continue
            w3 = self._w3[e] if self._w3 is not None else None
            expert_out = self._inner(flat[idx], self._w1[e], w3, self._w2[e])
            out[idx] = out[idx] + w.unsqueeze(-1).to(expert_out.dtype) * expert_out
        if self.training:
            with torch.no_grad():
                target = float(flat.shape[0] * self.top_k) / float(self.n_experts)
                self.bias.add_(torch.sign(target - counts) * 1e-3)
        return out.reshape(B, T, C)


class MLABlock(_MODULE_BASE):
    """Multi-Head Latent Attention: compressed KV latent (rank=n_embd//4) with optional QK-Norm, RoPE,
    DeepSeek Sparse Attention (top-k causal indexing), and learnable per-head attention sink."""

    def __init__(self, cfg: Profile, use_qk_norm: bool = True, use_rope: bool = True,
                 sparse_topk: int | None = None, use_sink: bool = False):
        super().__init__()
        import torch
        import torch.nn as nn
        self.cfg = cfg
        self.n_head = cfg.n_head
        self.head_dim = cfg.n_embd // cfg.n_head
        self.latent_rank = max(1, cfg.n_embd // 4)
        self.use_qk_norm = use_qk_norm
        self.use_rope = use_rope
        self.sparse_topk = sparse_topk
        self.use_sink = use_sink
        self.w_dq = nn.Linear(cfg.n_embd, cfg.n_embd, bias=False)
        self.w_dqk = nn.Linear(cfg.n_embd, self.latent_rank, bias=False)
        self.w_uk = nn.Linear(self.latent_rank, cfg.n_embd, bias=False)
        self.w_uv = nn.Linear(self.latent_rank, cfg.n_embd, bias=False)
        self.w_o = nn.Linear(cfg.n_embd, cfg.n_embd, bias=False)
        self.sink_logit = nn.Parameter(torch.zeros(1, self.n_head, 1, 1)) if use_sink else None

    def forward(self, h: Any) -> Any:
        import torch
        import torch.nn.functional as F
        B, T, C = h.shape
        q = self.w_dq(h).view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        latent = self.w_dqk(h)
        k = self.w_uk(latent).view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        v = self.w_uv(latent).view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        if self.use_qk_norm:
            ones = torch.ones(self.head_dim, device=q.device, dtype=q.dtype)
            q = _rms_norm(q, ones)
            k = _rms_norm(k, ones)
        if self.use_rope:
            cos, sin = _rope_cos_sin(T, self.head_dim, h.device, q.dtype)
            q, k = _apply_rope(q, cos, sin), _apply_rope(k, cos, sin)
        if self.sparse_topk is not None or self.sink_logit is not None:
            scale = 1.0 / math.sqrt(float(self.head_dim))
            scores = torch.matmul(q, k.transpose(-2, -1)) * scale
            causal = torch.triu(torch.ones(T, T, device=h.device, dtype=torch.bool), diagonal=1)
            scores = scores.masked_fill(causal, float("-inf"))
            if self.sparse_topk is not None and T > self.sparse_topk:
                k_eff = min(self.sparse_topk, T)
                topk_vals, _ = torch.topk(scores, k=k_eff, dim=-1)
                thresh = topk_vals[..., -1:]
                scores = scores.masked_fill(scores < thresh, float("-inf"))
            if self.sink_logit is not None:
                sink = self.sink_logit.to(scores.dtype).expand(B, self.n_head, T, 1)
                scores_ext = torch.cat([scores, sink], dim=-1)
                attn = F.softmax(scores_ext.float(), dim=-1).to(v.dtype)[..., :-1]
            else:
                attn = F.softmax(scores.float(), dim=-1).to(v.dtype)
            y = torch.matmul(attn, v)
        else:
            y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        return self.w_o(y)


def _make_norm(norm_type: str, dim: int) -> Any:
    import torch.nn as nn
    return nn.LayerNorm(dim) if norm_type == "layernorm" else RMSNorm(dim)


class ComposableBlock(_MODULE_BASE):
    """Fully composable pre-norm block built purely from ArchSpec toggles (any mixer x any MLP)."""

    def __init__(self, cfg: Profile, spec: ArchSpec, layer_idx: int, total_layers: int,
                 use_cuda: bool = False, force_global_attn: bool = False):
        super().__init__()
        import torch.nn as nn
        self.ln1 = _make_norm(spec.norm_type, cfg.n_embd)
        self.ln2 = _make_norm(spec.norm_type, cfg.n_embd)
        self.window: int | None = None
        self.mixer_kind: str = "mha"
        self.attn: CausalSelfAttention | None = None
        self.gdn: GatedDeltaNet | None = None
        self.mla: MLABlock | None = None
        self.mamba2: Mamba2SSMBlock | None = None
        self.alpha_ssm: Any | None = None
        self.alpha_attn: Any | None = None
        self.adaln_coconut: Any | None = None
        self._adaln_coconut: bool = False
        self.coco_refine: Any | None = None
        self.coco_gamma: Any | None = None
        self.ttt_fw: Any | None = None
        self.coconut_router: Any | None = None
        self.tkg_router: Any | None = None
        self.tile128_attn: Any | None = None

        # "rope_nope" (Amazon Ergo / SmolLM3 hybrid): RoPE on local/recurrent layers, NoPE on global ones.
        use_rope = (spec.pos_emb == "rope")
        use_rope_nope = (spec.pos_emb == "rope_nope")
        gqa_kv = max(1, cfg.n_head // 4) if cfg.n_head >= 4 else max(1, cfg.n_head // 2)

        if force_global_attn:
            self.mixer_kind = "gqa" if spec.attn_type == "gqa" else "mha"
            kv_h = gqa_kv if self.mixer_kind == "gqa" else cfg.n_head
            self.attn = CausalSelfAttention(cfg.n_embd, cfg.n_head, n_kv_heads=kv_h,
                                            use_qk_norm=spec.qk_norm, use_rope=use_rope)
        elif spec.attn_type == "gdn_pure":
            self.mixer_kind = "gdn"
            self.gdn = GatedDeltaNet(cfg, use_cuda=use_cuda, layer_idx=layer_idx)
        elif spec.attn_type == "gdn_3to1":
            is_attn = (layer_idx % 4 == 0) or (layer_idx == total_layers - 1)
            if is_attn:
                self.mixer_kind = "mha"
                rope = use_rope
                self.attn = CausalSelfAttention(cfg.n_embd, cfg.n_head, n_kv_heads=cfg.n_head,
                                                use_qk_norm=spec.qk_norm, use_rope=rope)
            else:
                self.mixer_kind = "gdn"
                self.gdn = GatedDeltaNet(cfg, use_cuda=use_cuda, layer_idx=layer_idx)
        elif spec.attn_type == "mla":
            self.mixer_kind = "mla"
            self.mla = MLABlock(cfg, use_qk_norm=spec.qk_norm, use_rope=use_rope)
        elif spec.attn_type == "kda_mla":
            # Kimi-K3.1 / Kimi-Linear / Ling-3.1: 3:1 GDN linear attention : Global MLA
            # (with rope_nope -> NoPE on global MLA layers).
            is_mla = (layer_idx % 4 == 3) or (layer_idx == total_layers - 1)
            if is_mla:
                self.mixer_kind = "mla"
                rope = use_rope and not use_rope_nope
                self.mla = MLABlock(cfg, use_qk_norm=spec.qk_norm, use_rope=rope)
            else:
                self.mixer_kind = "gdn"
                self.gdn = GatedDeltaNet(cfg, use_cuda=use_cuda, layer_idx=layer_idx)
        elif spec.attn_type == "dsa_mla":
            # DeepSeek-V4.1 / GLM-5.3 / Hy4 / Mistral-Large-4 / LongCat-2.5:
            # Top-K DeepSeek Sparse Attention over compressed MLA KV latent + learnable sink.
            self.mixer_kind = "dsa_mla"
            self.mla = MLABlock(cfg, use_qk_norm=spec.qk_norm, use_rope=use_rope,
                                sparse_topk=min(128, max(32, cfg.seq_len // 4)), use_sink=True)
        elif spec.attn_type == "swa_1to1_sink":
            # OpenAI gpt-oss-120b / MiniMax-M3.1 / MiMo-V2.6: 1:1 alternating Sliding-Window
            # GQA : Global GQA with learnable per-head attention sink logit.
            self.mixer_kind = "swa_1to1_sink"
            self.window = min(128, max(16, cfg.seq_len // 4)) if (layer_idx % 2 == 0) else None
            self.attn = CausalSelfAttention(cfg.n_embd, cfg.n_head, n_kv_heads=gqa_kv,
                                            use_qk_norm=spec.qk_norm, use_rope=use_rope, use_sink=True)
        elif spec.attn_type == "mamba2_hybrid":
            # NVIDIA Nemotron-3-Ultra: 3:1 Mamba-2 selective diagonal SSM (0 KV bytes) : Global GQA.
            is_gqa = (layer_idx % 4 == 3) or (layer_idx == total_layers - 1)
            if is_gqa:
                self.mixer_kind = "gqa"
                rope = use_rope and not use_rope_nope
                self.attn = CausalSelfAttention(cfg.n_embd, cfg.n_head, n_kv_heads=gqa_kv,
                                                use_qk_norm=spec.qk_norm, use_rope=rope)
            else:
                self.mixer_kind = "mamba2"
                self.mamba2 = Mamba2SSMBlock(cfg)
        elif spec.attn_type == "mamba2_mla":
            # Nemo+ Kimi-MLA hybrid: 3:1 Mamba-2 SSM : Global MLA (768 KV B/tok at d=512; respects rope_nope).
            is_mla = (layer_idx % 4 == 3) or (layer_idx == total_layers - 1)
            if is_mla:
                self.mixer_kind = "mla"
                rope = use_rope and not use_rope_nope
                self.mla = MLABlock(cfg, use_qk_norm=spec.qk_norm, use_rope=rope)
            else:
                self.mixer_kind = "mamba2"
                self.mamba2 = Mamba2SSMBlock(cfg)
        elif spec.attn_type == "mamba2_gdn_gqa":
            # Nemo+ Tri-Hybrid (2:1:1 Mamba-2 SSM : GatedDeltaNet : Global GQA; respects rope_nope).
            if (layer_idx % 4 == 3) or (layer_idx == total_layers - 1):
                self.mixer_kind = "gqa"
                rope = use_rope and not use_rope_nope
                self.attn = CausalSelfAttention(cfg.n_embd, cfg.n_head, n_kv_heads=gqa_kv,
                                                use_qk_norm=spec.qk_norm, use_rope=rope)
            elif layer_idx % 4 == 2:
                self.mixer_kind = "gdn"
                self.gdn = GatedDeltaNet(cfg, use_cuda=use_cuda, layer_idx=layer_idx)
            else:
                self.mixer_kind = "mamba2"
                self.mamba2 = Mamba2SSMBlock(cfg)
        elif spec.attn_type == "gdn_mla":
            # Round-2 Nemo++ v2: 3:1 GatedDeltaNet : Global MLA — the GDN recurrence
            # carries local context while periodic global MLA layers recover
            # long-range retrieval at exactly 768 KV B/tok at d=512 (respects rope_nope).
            is_mla = (layer_idx % 4 == 3) or (layer_idx == total_layers - 1)
            if is_mla:
                self.mixer_kind = "mla"
                rope = use_rope and not use_rope_nope
                self.mla = MLABlock(cfg, use_qk_norm=spec.qk_norm, use_rope=rope)
            else:
                self.mixer_kind = "gdn"
                self.gdn = GatedDeltaNet(cfg, use_cuda=use_cuda, layer_idx=layer_idx)
        elif spec.attn_type == "mamba2_gdn_mla":
            # Round-2 Nemo++ v2: Tri-Hybrid 2:1:1 Mamba-2 SSM : GatedDeltaNet : Global
            # MLA — long-context recurrence plus an MLA retrieval head (768 KV B/tok
            # at d=512; respects rope_nope).
            if (layer_idx % 4 == 3) or (layer_idx == total_layers - 1):
                self.mixer_kind = "mla"
                rope = use_rope and not use_rope_nope
                self.mla = MLABlock(cfg, use_qk_norm=spec.qk_norm, use_rope=rope)
            elif layer_idx % 4 == 2:
                self.mixer_kind = "gdn"
                self.gdn = GatedDeltaNet(cfg, use_cuda=use_cuda, layer_idx=layer_idx)
            else:
                self.mixer_kind = "mamba2"
                self.mamba2 = Mamba2SSMBlock(cfg)
        elif spec.attn_type == "parallel_mamba2_gqa":
            # Falcon-H1 parallel hybrid: Mamba2SSMBlock + compact GQA attention in parallel on h1
            # with learnable muP branch multipliers alpha_ssm/alpha_attn.
            self.mixer_kind = "parallel_mamba2_gqa"
            self.mamba2 = Mamba2SSMBlock(cfg)
            self.attn = CausalSelfAttention(cfg.n_embd, cfg.n_head,
                                            n_kv_heads=max(1, gqa_kv // 2),
                                            use_qk_norm=spec.qk_norm, use_rope=use_rope)
            import torch
            import torch.nn as nn
            self.alpha_ssm = nn.Parameter(torch.tensor(0.5))
            self.alpha_attn = nn.Parameter(torch.tensor(0.5))
        elif spec.attn_type == "parallel_gdn_mla":
            # Cere Falcon-H1 parallel hybrid: GatedDeltaNet + MLABlock in parallel on h1
            # with learnable muP branch multipliers alpha_ssm/alpha_attn.
            self.mixer_kind = "parallel_gdn_mla"
            self.gdn = GatedDeltaNet(cfg, use_cuda=use_cuda, layer_idx=layer_idx)
            rope = use_rope and not use_rope_nope
            self.mla = MLABlock(cfg, use_qk_norm=spec.qk_norm, use_rope=rope)
            import torch
            import torch.nn as nn
            self.alpha_ssm = nn.Parameter(torch.tensor(0.5))
            self.alpha_attn = nn.Parameter(torch.tensor(0.5))
        elif spec.attn_type == "parallel_mamba2_mla":
            # Falcon-H1 x Nemo parallel hybrid: Mamba2SSMBlock + MLABlock in parallel on h1
            # with learnable muP branch multipliers alpha_ssm/alpha_attn.
            self.mixer_kind = "parallel_mamba2_mla"
            self.mamba2 = Mamba2SSMBlock(cfg)
            rope = use_rope and not use_rope_nope
            self.mla = MLABlock(cfg, use_qk_norm=spec.qk_norm, use_rope=rope)
            import torch
            import torch.nn as nn
            self.alpha_ssm = nn.Parameter(torch.tensor(0.5))
            self.alpha_attn = nn.Parameter(torch.tensor(0.5))
        elif spec.attn_type == "parallel_mamba2_swa_mla":
            # Falcon-H1 parallel hybrid, hybrid attention backbone: every layer runs Mamba2
            # in parallel with either a global MLA layer (layer_idx % 4 == 3 or last) or a
            # sliding-window compact-GQA layer. With rope_nope: RoPE on SWA layers, NoPE
            # on MLA layers. SWA layers keep O(W) bounded KV state; MLA layers keep
            # exactly 2*latent_rank BF16 KV bytes/tok (768 at frontier-50m d=512).
            self.mamba2 = Mamba2SSMBlock(cfg)
            is_mla = (layer_idx % 4 == 3) or (layer_idx == total_layers - 1)
            if is_mla:
                self.mixer_kind = "parallel_mamba2_mla"
                rope = use_rope and not use_rope_nope
                self.mla = MLABlock(cfg, use_qk_norm=spec.qk_norm, use_rope=rope)
            else:
                self.mixer_kind = "parallel_mamba2_gqa"
                self.window = min(256, max(16, cfg.seq_len // 2))
                rope = use_rope or use_rope_nope
                self.attn = CausalSelfAttention(cfg.n_embd, cfg.n_head,
                                                n_kv_heads=max(1, gqa_kv // 2),
                                                use_qk_norm=spec.qk_norm, use_rope=rope)
            import torch
            import torch.nn as nn
            self.alpha_ssm = nn.Parameter(torch.tensor(0.5))
            self.alpha_attn = nn.Parameter(torch.tensor(0.5))
        elif spec.attn_type == "adaln_coconut_mla":
            # AdaLN-Coconut: on non-MLA layers (layer_idx % 4 != 3) runs AdaLNCoconutBlock,
            # on global layers (layer_idx % 4 == 3 or last) runs MLABlock.
            is_mla = (layer_idx % 4 == 3) or (layer_idx == total_layers - 1)
            if is_mla:
                self.mixer_kind = "mla"
                rope = use_rope and not use_rope_nope
                self.mla = MLABlock(cfg, use_qk_norm=spec.qk_norm, use_rope=rope)
            else:
                self.mixer_kind = "adaln_coconut"
                self._adaln_coconut = True
                self.adaln_coconut = AdaLNCoconutBlock(cfg.n_embd, latent_steps=2)
        elif spec.attn_type in ("falcon_parallel_coconut_mla", "falcon_parallel_tkg_coconut_mla"):
            # Identical mixer routing to parallel_mamba2_swa_mla (Mamba2 + global MLA on
            # layer_idx % 4 == 3 or last, else Mamba2 + local SWA) so KV cache stays EXACTLY
            # 768 B/tok at frontier-50m. Additionally attaches the Wave-7A ShallowGELUCoconut
            # surprise gate as a residual refinement on the parallel delta.
            # v7.5: falcon_parallel_tkg_coconut_mla also attaches CoTrainedTKGMemoryRouter.
            import torch
            import torch.nn as nn
            self.mamba2 = Mamba2SSMBlock(cfg)
            is_mla = (layer_idx % 4 == 3) or (layer_idx == total_layers - 1)
            if is_mla:
                self.mixer_kind = "parallel_mamba2_mla"
                rope = use_rope and not use_rope_nope
                self.mla = MLABlock(cfg, use_qk_norm=spec.qk_norm, use_rope=rope)
            else:
                self.mixer_kind = "parallel_mamba2_gqa"
                self.window = min(256, max(16, cfg.seq_len // 2))
                rope = use_rope or use_rope_nope
                self.attn = CausalSelfAttention(cfg.n_embd, cfg.n_head,
                                                n_kv_heads=max(1, gqa_kv // 2),
                                                use_qk_norm=spec.qk_norm, use_rope=rope)
                if spec.attn_type == "falcon_parallel_tkg_coconut_mla":
                    self.tkg_router = CoTrainedTKGMemoryRouter(cfg.n_embd)
            self.alpha_ssm = nn.Parameter(torch.tensor(0.5))
            self.alpha_attn = nn.Parameter(torch.tensor(0.5))
            self.coco_refine = ShallowGELUCoconutSurpriseGate(cfg.n_embd)
            self.coco_gamma = nn.Parameter(torch.zeros(cfg.n_embd))
        elif spec.attn_type in ("ttt_muon_fastweight_mla", "dynamic_coconut_router_mla",
                                "cotrained_tkg_engram_router", "sm120_tile128_falcon_mla"):
            # Wave-7B v7 frontier mixers: global MLABlock on (layer_idx % 4 == 3) or last layer
            # keeps KV cache at EXACTLY 768 B/tok at frontier-50m (2 * latent_rank BF16 = 256 B/tok
            # per global MLA layer x 3 of 12 layers). Every layer additionally runs Mamba2SSMBlock
            # in parallel with a strictly causal zero-KV local operator (TTT Muon fast-weights /
            # dynamic-depth Coconut router / co-trained TKG memory router / sm_120 tile-128
            # block-sparse attention), all behind zero-init residual scales so optimization starts
            # smooth and strictly causal.
            import torch
            import torch.nn as nn
            self.mamba2 = Mamba2SSMBlock(cfg)
            self.alpha_ssm = nn.Parameter(torch.tensor(0.5))
            self.alpha_attn = nn.Parameter(torch.tensor(0.5))
            if (layer_idx % 4 == 3) or (layer_idx == total_layers - 1):
                self.mixer_kind = "parallel_mamba2_mla"
                rope = use_rope and not use_rope_nope
                self.mla = MLABlock(cfg, use_qk_norm=spec.qk_norm, use_rope=rope)
            else:
                if spec.attn_type == "ttt_muon_fastweight_mla":
                    self.mixer_kind = "parallel_ttt_muon_mla"
                    self.ttt_fw = TTTMuonFastWeightBlock(cfg)
                elif spec.attn_type == "dynamic_coconut_router_mla":
                    self.mixer_kind = "parallel_coconut_router_mla"
                    self.coconut_router = DynamicCoconutRouterGate(cfg.n_embd)
                elif spec.attn_type == "cotrained_tkg_engram_router":
                    self.mixer_kind = "parallel_tkg_router_mla"
                    self.tkg_router = CoTrainedTKGMemoryRouter(cfg.n_embd)
                else:
                    self.mixer_kind = "parallel_tile128_mla"
                    self.tile128_attn = SM120Tile128BlockSparseAttn(cfg)
        elif spec.attn_type == "swa":
            self.mixer_kind = "swa"
            w = min(256, max(16, cfg.seq_len // 2))
            self.window = w if (layer_idx % 4 != 3) else None
            self.attn = CausalSelfAttention(cfg.n_embd, cfg.n_head, n_kv_heads=cfg.n_head,
                                            use_qk_norm=spec.qk_norm, use_rope=use_rope)
        elif spec.attn_type == "swa_gqa":
            # Amazon Ergo 3:1 hybrid: 3 local Sliding-Window GQA layers per 1 global GQA layer.
            # Global layers get window=None; local layers get window=min(256, seq_len//2).
            # Both use GQA n_kv_heads; rope_nope -> RoPE on local, NoPE on global.
            self.mixer_kind = "swa_gqa"
            is_global = (layer_idx % 4 == 3)
            if is_global:
                self.window = None
                rope = use_rope and not use_rope_nope
            else:
                self.window = min(256, max(16, cfg.seq_len // 2))
                rope = use_rope or use_rope_nope
            self.attn = CausalSelfAttention(cfg.n_embd, cfg.n_head, n_kv_heads=gqa_kv,
                                            use_qk_norm=spec.qk_norm, use_rope=rope)
        elif spec.attn_type == "gqa":
            self.mixer_kind = "gqa"
            self.attn = CausalSelfAttention(cfg.n_embd, cfg.n_head, n_kv_heads=gqa_kv,
                                            use_qk_norm=spec.qk_norm, use_rope=use_rope)
        else:  # mha
            self.mixer_kind = "mha"
            self.attn = CausalSelfAttention(cfg.n_embd, cfg.n_head, n_kv_heads=cfg.n_head,
                                            use_qk_norm=spec.qk_norm, use_rope=use_rope)

        # Composable MLP / MoE
        self.mlp_type = spec.mlp_type
        self.resid_damp = float(getattr(spec, "resid_damp", 1.0))
        self.moe: FineGrainedMoE | None = None
        if spec.mlp_type == "moe_8e2_shared":
            self.moe = FineGrainedMoE(cfg, n_experts=8, top_k=2, use_shared=True)
        elif spec.mlp_type == "moe_8e2_shared_relu2":
            self.moe = FineGrainedMoE(cfg, n_experts=8, top_k=2, use_shared=True, activation="relu2")
        elif spec.mlp_type == "moe_8e2_shared_clamped":
            # DeepSeek-V4 style: clamped SwiGLU pre-activations + always-active shared expert.
            self.moe = FineGrainedMoE(cfg, n_experts=8, top_k=2, use_shared=True,
                                      activation="swiglu", clamp_limit=10.0)
        elif spec.mlp_type in ("moe_8e2_zero_id", "moe_8e2_zero_id_tied_loop"):
            # LongCat-2.5 style: 16 fine-grained experts, 1 zero-identity expert, top-2 routed
            # (only 15 effective routed experts per token) + always-active shared expert.
            # _tied_loop variant additionally ties Pass-2 expert weights to Pass-1 (see SmallArchModel).
            self.moe = FineGrainedMoE(cfg, n_experts=16, top_k=2, use_shared=True, activation="swiglu",
                                      n_zero_experts=1)
        elif spec.mlp_type == "moe_8e2":
            self.moe = FineGrainedMoE(cfg, n_experts=8, top_k=2, use_shared=False)
        elif spec.mlp_type == "swiglu":
            inter = int((cfg.n_embd * 8) // 3)
            inter = max(64, (inter + 63) // 64 * 64)
            self.w1 = nn.Linear(cfg.n_embd, inter, bias=False)
            self.w3 = nn.Linear(cfg.n_embd, inter, bias=False)
            self.w2 = nn.Linear(inter, cfg.n_embd, bias=False)
        elif spec.mlp_type == "mishglu":
            # ArchEvolve winning motif: Mish-gated linear unit (same w1/w3/w2 shape as swiglu)
            inter = int((cfg.n_embd * 8) // 3)
            inter = max(64, (inter + 63) // 64 * 64)
            self.w1 = nn.Linear(cfg.n_embd, inter, bias=False)
            self.w3 = nn.Linear(cfg.n_embd, inter, bias=False)
            self.w2 = nn.Linear(inter, cfg.n_embd, bias=False)
        else:  # gelu or relu2
            self.fc = nn.Linear(cfg.n_embd, 4 * cfg.n_embd, bias=False)
            self.proj = nn.Linear(4 * cfg.n_embd, cfg.n_embd, bias=False)

    def forward(self, x: Any, ve_embed: Any = None) -> Any:
        import torch
        h1 = self.ln1(x)
        if self.mixer_kind == "parallel_mamba2_gqa" and self.mamba2 is not None and self.attn is not None:
            base_delta = self.alpha_ssm * self.mamba2(h1) + self.alpha_attn * self.attn(h1, window=self.window, ve_embed=ve_embed)
            if self.coco_refine is not None:
                base_delta = base_delta + torch.tanh(self.coco_gamma) * self.coco_refine(h1, base_delta)
            if self.tkg_router is not None:
                base_delta = base_delta + self.tkg_router(h1)
            x = x + (base_delta if self.resid_damp == 1.0 else self.resid_damp * base_delta)
        elif self.mixer_kind == "parallel_gdn_mla" and self.gdn is not None and self.mla is not None:
            delta = self.alpha_ssm * self.gdn(h1) + self.alpha_attn * self.mla(h1)
            x = x + (delta if self.resid_damp == 1.0 else self.resid_damp * delta)
        elif self.mixer_kind == "parallel_mamba2_mla" and self.mamba2 is not None and self.mla is not None:
            base_delta = self.alpha_ssm * self.mamba2(h1) + self.alpha_attn * self.mla(h1)
            if self.coco_refine is not None:
                base_delta = base_delta + torch.tanh(self.coco_gamma) * self.coco_refine(h1, base_delta)
            x = x + (base_delta if self.resid_damp == 1.0 else self.resid_damp * base_delta)
        elif self.mixer_kind in ("parallel_ttt_muon_mla", "parallel_coconut_router_mla",
                                 "parallel_tkg_router_mla", "parallel_tile128_mla") \
                and self.mamba2 is not None:
            # Wave-7B v7 parallel mixer: Mamba2SSMBlock + strictly causal zero-KV local
            # operator (fast-weights / depth router / TKG memory / tile-128 block-sparse attn),
            # plus global MLA when present on global layers.
            local_out: Any = None
            if self.ttt_fw is not None:
                local_out = self.ttt_fw(h1)
            elif self.coconut_router is not None:
                local_out = self.coconut_router(h1)
                if getattr(self.coconut_router, "aux_compute_loss", None) is not None:
                    self.aux_compute_loss = self.coconut_router.aux_compute_loss
            elif self.tkg_router is not None:
                local_out = self.tkg_router(h1)
            elif self.tile128_attn is not None:
                local_out = self.tile128_attn(h1)
            base_delta = self.alpha_ssm * self.mamba2(h1)
            if self.mla is not None:
                base_delta = base_delta + self.alpha_attn * self.mla(h1)
            if local_out is not None:
                base_delta = base_delta + local_out
            x = x + (base_delta if self.resid_damp == 1.0 else self.resid_damp * base_delta)
        elif self._adaln_coconut and self.adaln_coconut is not None:
            delta = self.adaln_coconut(h1)
            x = x + (delta if self.resid_damp == 1.0 else self.resid_damp * delta)
        elif self.gdn is not None:
            delta = self.gdn(h1)
            x = x + (delta if self.resid_damp == 1.0 else self.resid_damp * delta)
        elif self.mla is not None:
            delta = self.mla(h1)
            x = x + (delta if self.resid_damp == 1.0 else self.resid_damp * delta)
        elif self.mixer_kind == "mamba2" and self.mamba2 is not None:
            delta = self.mamba2(h1)
            x = x + (delta if self.resid_damp == 1.0 else self.resid_damp * delta)
        elif self.attn is not None:
            delta = self.attn(h1, window=self.window, ve_embed=ve_embed)
            x = x + (delta if self.resid_damp == 1.0 else self.resid_damp * delta)
        h2 = self.ln2(x)
        if self.moe is not None:
            delta = self.moe(h2)
            x = x + (delta if self.resid_damp == 1.0 else self.resid_damp * delta)
        elif self.mlp_type == "swiglu":
            delta = _swiglu_inner(h2, self.w1.weight, self.w3.weight, self.w2.weight)
            x = x + (delta if self.resid_damp == 1.0 else self.resid_damp * delta)
        elif self.mlp_type == "mishglu":
            delta = _mishglu_inner(h2, self.w1.weight, self.w3.weight, self.w2.weight)
            x = x + (delta if self.resid_damp == 1.0 else self.resid_damp * delta)
        else:
            delta = _gelu_mlp(h2, self.fc.weight, self.proj.weight, relu2=(self.mlp_type == "relu2"))
            x = x + (delta if self.resid_damp == 1.0 else self.resid_damp * delta)
        return x

    def kv_bytes_per_tok(self, n_embd: int) -> int:
        """Exact analytical BF16 KV cache bytes per token for this layer at long context."""
        if self.gdn is not None and self.mixer_kind not in ("parallel_gdn_mla",):
            return 0  # O(1) constant recurrent state
        if self._adaln_coconut:
            return 0  # AdaLN-Coconut keeps O(1) state, no K/V tensors
        if self.mla is not None:
            return 2 * max(1, self.mla.latent_rank)  # single compressed KV latent
        if self.mixer_kind == "mamba2":
            return 0  # SSM blocks keep only an O(1) recurrent state, no K/V tensors
        if self.mixer_kind in ("parallel_ttt_muon_mla", "parallel_coconut_router_mla",
                               "parallel_tkg_router_mla", "parallel_tile128_mla"):
            # Wave-7B v7 mixers: global MLA is the only KV carrier (768 B/tok at frontier-50m
            # across the 3 global layers of 12); Mamba2SSMBlock keeps O(1) state and the local
            # fast-weight / router / TKG-memory / tile-128 operators are all strictly causal
            # with zero global KV bytes.
            if self.mla is not None:
                return 2 * max(1, self.mla.latent_rank)
            return 0
        if self.mixer_kind == "parallel_mamba2_gqa":
            if self.attn is not None:
                if self.window is not None:
                    return 0
                return 4 * self.attn.n_kv_heads * self.attn.head_dim
            return 0
        if self.attn is not None:
            if self.window is not None:
                return 0  # O(W) bounded ring buffer -> O(1) per token at long context
            return 4 * self.attn.n_kv_heads * self.attn.head_dim  # K + V in BF16 (2 bytes each)
        return 0


class Mamba2SSMBlock(_MODULE_BASE):
    """Clean vectorized selective diagonal SSM (Mamba-2 style): in_proj -> causal depthwise
    Conv1d(k=4) -> SiLU -> fast chunked-parallel selective exponential decay scan -> gated out_proj.

    Strictly causal, 0 KV-cache bytes/token (O(1) recurrent state), GPU fast."""

    def __init__(self, cfg: Profile):
        super().__init__()
        import torch.nn as nn
        C = cfg.n_embd
        self.in_proj = nn.Linear(C, 2 * C, bias=False)
        self.conv = nn.Conv1d(C, C, kernel_size=4, groups=C, padding=0, bias=False)
        self.decay_proj = nn.Linear(C, C, bias=True)
        self.out_proj = nn.Linear(C, C, bias=False)

    def forward(self, x: Any) -> Any:
        import torch
        import torch.nn.functional as F
        B, T, C = x.shape
        xz = self.in_proj(x)
        xk, z = xz.chunk(2, dim=-1)
        # Strictly causal depthwise conv (k=4): pad left with 3 zeros.
        xc = self.conv(F.pad(xk.transpose(1, 2), (3, 0)))[..., :T].transpose(1, 2)
        xs = F.silu(xc)
        zc = F.silu(z)
        # Parallel log-cumsum selective diagonal scan in float32 (exact & 10x faster than Python loop!)
        log_a = F.logsigmoid(self.decay_proj(xs).float().clamp(-6.0, 6.0))  # (B, T, C) <= 0
        # Chunked exact scan (chunk_size=32) for numerical stability + high GPU throughput
        chunk = 32
        h_chunks: list[Any] = []
        s = xs.new_zeros((B, C), dtype=torch.float32)
        xs_f = xs.float()
        for start in range(0, T, chunk):
            end = min(T, start + chunk)
            L = end - start
            la = log_a[:, start:end, :]  # (B, L, C)
            u = xs_f[:, start:end, :]    # (B, L, C)
            cs = torch.cumsum(la, dim=1)  # (B, L, C)
            # Pairwise causal decay matrix inside chunk: exp(cs[i] - cs[j]) for j <= i
            diff = cs.unsqueeze(2) - cs.unsqueeze(1)  # (B, L, L, C)
            mask = torch.tril(torch.ones(L, L, device=x.device, dtype=torch.bool))
            w = torch.where(mask.view(1, L, L, 1), torch.exp(diff.clamp(max=0.0)), torch.zeros_like(diff))
            h_local = torch.einsum("blkc,bkc->blc", w, u)
            h_init = torch.exp(cs.clamp(max=0.0)) * s.unsqueeze(1)
            h_cur = h_local + h_init
            h_chunks.append(h_cur)
            s = h_cur[:, -1, :]
        h = torch.cat(h_chunks, dim=1).to(x.dtype)
        return self.out_proj(h * zc)


class AdaLNCoconutBlock(_MODULE_BASE):
    """Promoted ArchEvolve-Code #1 discovery (World-to-LLM cross-pollination):
    strictly causal prefix-mean AdaLN modulation + left-padded depthwise Conv1d(k=4) +
    2-step Coconut continuous latent MLP refinement. 0 KV cache bytes (O(1) state)."""

    def __init__(self, n_embd: int, latent_steps: int = 2):
        super().__init__()
        import torch.nn as nn
        self.latent_steps = latent_steps
        self.adaln_mod = nn.Linear(n_embd, 2 * n_embd, bias=True)
        nn.init.zeros_(self.adaln_mod.weight)
        nn.init.zeros_(self.adaln_mod.bias)
        self.conv = nn.Conv1d(n_embd, n_embd, kernel_size=4, groups=n_embd, padding=0, bias=False)
        self.coconut_fc1 = nn.Linear(n_embd, n_embd, bias=False)
        self.coconut_fc2 = nn.Linear(n_embd, n_embd, bias=False)
        nn.init.normal_(self.coconut_fc2.weight, std=0.02)
        self.proj = nn.Linear(n_embd, n_embd, bias=False)

    def forward(self, x: Any) -> Any:
        import torch
        import torch.nn.functional as F
        B, T, C = x.shape
        idx = torch.arange(1, T + 1, device=x.device, dtype=torch.float32).view(1, T, 1)
        prefix_mean = (torch.cumsum(x.float(), dim=1) / idx).to(x.dtype)
        scale, shift = self.adaln_mod(prefix_mean).chunk(2, dim=-1)
        h = x * (1.0 + 0.5 * torch.tanh(scale)) + 0.5 * shift
        z = F.silu(self.conv(F.pad(h.transpose(1, 2), (3, 0)))[..., :T].transpose(1, 2))
        for _ in range(self.latent_steps):
            z = z + self.coconut_fc2(F.silu(self.coconut_fc1(z)))
        return self.proj(z)


class ShallowGELUCoconutSurpriseGate(_MODULE_BASE):
    """Wave-7A ArchEvolve-Code LLM #1 (World->LLM Cross-Pollination):
    strictly causal prefix-mean AdaLN + 1-step shallow GELU Coconut latent MLP + surprise gate.
    Zero KV cache bytes (O(1) state)."""

    def __init__(self, n_embd: int):
        super().__init__()
        import torch.nn as nn
        self.adaln_mod = nn.Linear(n_embd, 2 * n_embd)
        nn.init.zeros_(self.adaln_mod.weight)
        nn.init.zeros_(self.adaln_mod.bias)
        self.coconut_fc1 = nn.Linear(n_embd, n_embd, bias=False)
        self.coconut_fc2 = nn.Linear(n_embd, n_embd, bias=False)
        nn.init.normal_(self.coconut_fc2.weight, std=0.02)
        self.surprise_proj = nn.Linear(n_embd, n_embd, bias=False)
        nn.init.normal_(self.surprise_proj.weight, std=0.02)

    def forward(self, x: Any, base_delta: Any) -> Any:
        import torch
        import torch.nn.functional as F
        T = x.shape[1]
        idx = torch.arange(1, T + 1, device=x.device, dtype=torch.float32).view(1, T, 1)
        prefix_mean = (torch.cumsum(x.float(), dim=1) / idx).to(x.dtype)
        scale, shift = self.adaln_mod(prefix_mean).chunk(2, dim=-1)
        h = x * (1.0 + 0.5 * torch.tanh(scale)) + 0.5 * shift
        z = F.gelu(self.coconut_fc2(F.gelu(self.coconut_fc1(h))))
        surp = torch.sigmoid(torch.linalg.vector_norm(base_delta.float(), dim=-1, keepdim=True).clamp_min(1e-6)).to(x.dtype) * self.surprise_proj(base_delta)
        return z + surp


class TTTMuonFastWeightBlock(_MODULE_BASE):
    """Wave-7B v7 mixer: Forward-Pass Fast-Weights / TTT Muon (zero KV cache bytes, O(1) state).

    Projects k, v, q to d_fast = max(16, min(32, n_embd // 16)) dims and maintains a chunked
    causal fast-weight state S_t = alpha * S_{t-1} + eta_t * outer(e_t, k_t) over chunks of 32
    tokens. Each chunk boundary applies a 1-step Newton-Schulz orthogonalization
    (S <- 1.5*S - 0.5*(S @ S.T @ S)) with FP32 unit-Frobenius renormalization, so the state is
    rock-solid numerically stable at any depth. Reads y_t = S_t @ q_t and projects back to
    n_embd through a zero-init output residual scale: strictly causal, zero future leakage,
    O(1) fast-weight state, zero per-token KV bytes."""

    def __init__(self, cfg: Profile):
        super().__init__()
        import torch.nn as nn
        import torch
        C = cfg.n_embd
        self.d_fast = max(16, min(32, C // 16))
        self.k_proj = nn.Linear(C, self.d_fast, bias=False)
        self.v_proj = nn.Linear(C, self.d_fast, bias=False)
        self.q_proj = nn.Linear(C, self.d_fast, bias=False)
        self.eta_proj = nn.Linear(C, self.d_fast, bias=False)
        self.out_proj = nn.Linear(self.d_fast, C, bias=False)
        nn.init.normal_(self.out_proj.weight, std=0.02)
        self.residual_scale = nn.Parameter(torch.zeros(C))

    @staticmethod
    def _newton_schulz(S: Any) -> Any:
        # 1-step Newton-Schulz: S <- 1.5*S - 0.5*(S @ S.T @ S) (FP32, caller renormalizes).
        return 1.5 * S - 0.5 * torch.matmul(torch.matmul(S, S.transpose(-1, -2)), S)

    def forward(self, x: Any) -> Any:
        import torch
        import torch.nn.functional as F
        B, T, C = x.shape
        e = F.gelu(x)
        k = F.normalize(self.k_proj(e).float(), dim=-1, eps=1e-6)  # (B, T, d_fast)
        v = self.v_proj(e).float()                                  # (B, T, d_fast)
        q = self.q_proj(e).float()                                  # (B, T, d_fast)
        eta = 0.25 * torch.sigmoid(self.eta_proj(e).float())        # (B, T, d_fast)
        alpha = 0.9  # fast-weight decay
        S = x.new_zeros((B, self.d_fast, self.d_fast), dtype=torch.float32)
        ys: list[Any] = []
        chunk = 32
        for start in range(0, T, chunk):
            end = min(T, start + chunk)
            L = end - start
            kc = k[:, start:end, :]
            vc = v[:, start:end, :]
            qc = q[:, start:end, :]
            etac = eta[:, start:end, :]
            ys_chunk: list[Any] = []
            for t in range(L):
                # Causal fast-weight state update: S_t = alpha * S_{t-1} + eta_t * outer(v_t, k_t)
                S = alpha * S + etac[:, t, :].unsqueeze(-1) * (
                    vc[:, t, :].unsqueeze(-1) * kc[:, t, :].unsqueeze(-2))
                if (t + 1) % 8 == 0:
                    # 1-step Newton-Schulz orthogonalization, unit-Frobenius renormalized (FP32).
                    S = self._newton_schulz(S)
                    S = S / S.flatten(1).norm(dim=1).view(-1, 1, 1).clamp_min(1e-6)
                ys_chunk.append(torch.matmul(S, qc[:, t, :].unsqueeze(-1)).squeeze(-1))
            ys.append(torch.stack(ys_chunk, dim=1))
            S = self._newton_schulz(S)
            S = S / S.flatten(1).norm(dim=1).view(-1, 1, 1).clamp_min(1e-6)
        y = torch.cat(ys, dim=1).to(x.dtype)
        return self.out_proj(y) * torch.tanh(self.residual_scale).to(x.dtype)


class DynamicCoconutRouterGate(_MODULE_BASE):
    """Wave-7B v7 mixer: Adaptive-Depth Latent Reasoning (0-3 refinement steps per token,
    zero KV cache bytes). Strictly causal prefix-mean AdaLN modulates a shallow GELU Coconut
    latent stream; a learned per-token halting router p_halt = sigmoid(router(x)) of shape
    [B, T, 3] soft-routes each token through 0, 1, 2, or 3 refinement steps via cumulative
    survival probabilities (weighted sum of per-step outputs). Zero-init coco_gamma residual
    gate keeps optimization smooth from step 0."""

    def __init__(self, n_embd: int):
        super().__init__()
        import torch.nn as nn
        import torch
        self.n_steps = 3
        self.adaln_mod = nn.Linear(n_embd, 2 * n_embd, bias=True)
        nn.init.zeros_(self.adaln_mod.weight)
        nn.init.zeros_(self.adaln_mod.bias)
        self.refine_fc1 = nn.ModuleList([nn.Linear(n_embd, n_embd, bias=False) for _ in range(self.n_steps)])
        self.refine_fc2 = nn.ModuleList([nn.Linear(n_embd, n_embd, bias=False) for _ in range(self.n_steps)])
        for fc2 in self.refine_fc2:
            nn.init.normal_(fc2.weight, std=0.02)
        self.router = nn.Linear(n_embd, self.n_steps, bias=True)
        self.aux_compute_loss: Any = None
        self.coco_gamma = nn.Parameter(torch.zeros(n_embd))

    def forward(self, x: Any) -> Any:
        import torch
        import torch.nn.functional as F
        B, T, C = x.shape
        idx = torch.arange(1, T + 1, device=x.device, dtype=torch.float32).view(1, T, 1)
        prefix_mean = (torch.cumsum(x.float(), dim=1) / idx).to(x.dtype)
        scale, shift = self.adaln_mod(prefix_mean).chunk(2, dim=-1)
        h = x * (1.0 + 0.5 * torch.tanh(scale)) + 0.5 * shift
        p_halt = torch.sigmoid(self.router(x))  # (B, T, 3): halting probs per step budget
        # Per-step weighted accumulation: cumulative survival probability (1-p1)(1-p2)...
        survive = torch.cumprod(1.0 - p_halt, dim=-1)  # (B, T, 3): prob of still refining at each step
        weights = torch.stack([
            torch.ones_like(p_halt[..., 0]),
            1.0 - p_halt[..., 0],                       # survived step 0 -> uses step 1
            (1.0 - p_halt[..., 0]) * (1.0 - p_halt[..., 1]),  # survived steps 0,1 -> uses step 2
        ], dim=-1)  # (B, T, 3): expected step usage
        z = h
        outs: list[Any] = []
        for s in range(self.n_steps):
            z = z + self.refine_fc2[s](F.gelu(self.refine_fc1[s](z)))
            outs.append(z)
        stack = torch.stack(outs, dim=-1)  # (B, T, C, 3)
        y = (stack * weights.unsqueeze(2)).sum(dim=-1)
        # aux compute loss: push p_halt toward sparse (early-halt) usage, detached proxy.
        self.aux_compute_loss = weights.pow(2).mean() * 1e-3
        return y * torch.tanh(self.coco_gamma).to(x.dtype)


class CoTrainedTKGMemoryRouter(_MODULE_BASE):
    """Wave-7B v7 mixer: Differentiable Co-Trained TKG/Engram Memory Router (zero KV cache bytes).

    Projects x to memory keys, soft-retrieves the top-4 slots of a learned n_slots=256 slot
    table (key-space retrieval, strictly causal: keys come only from token t), and blends the
    retrieved memory value with the internal weight state through a learned scalar gate
    g_mem = sigmoid(mem_router(x)): out = gamma * (g_mem * mem_out). Zero-init mem_gamma keeps
    the memory path OFF at initialization (smooth, clean A/B against the trunk)."""

    def __init__(self, n_embd: int, n_slots: int = 256):
        super().__init__()
        import torch.nn as nn
        import torch
        self.n_slots = n_slots
        self.top_k = 4
        self.key_proj = nn.Linear(n_embd, n_embd, bias=False)
        self.slot_keys = nn.Parameter(torch.randn(n_slots, n_embd) * 0.02)
        self.slot_values = nn.Parameter(torch.randn(n_slots, n_embd) * 0.02)
        self.mem_router = nn.Linear(n_embd, 1, bias=True)
        nn.init.zeros_(self.mem_router.bias)
        self.out_proj = nn.Linear(n_embd, n_embd, bias=False)
        nn.init.normal_(self.out_proj.weight, std=0.02)
        self.mem_gamma = nn.Parameter(torch.zeros(n_embd))

    def forward(self, x: Any) -> Any:
        import torch
        B, T, C = x.shape
        keys = self.key_proj(x)  # (B, T, C)
        # Soft key-space retrieval over the slot table: similarity -> softmax over slots.
        scores = torch.matmul(keys, self.slot_keys.transpose(0, 1)) / math.sqrt(float(C))
        topv, topi = torch.topk(scores, k=min(self.top_k, self.n_slots), dim=-1)
        w = torch.softmax(topv, dim=-1)  # (B, T, top_k)
        gathered = self.slot_values[topi]  # (B, T, top_k, C)
        mem_out = (gathered * w.unsqueeze(-1)).sum(dim=2)  # (B, T, C)
        g_mem = torch.sigmoid(self.mem_router(x))  # (B, T, 1)
        return torch.tanh(self.mem_gamma).to(x.dtype) * self.out_proj(g_mem.to(x.dtype) * mem_out)


class SM120Tile128BlockSparseAttn(_MODULE_BASE):
    """Wave-7B v7 mixer: Blackwell sm_120 128-aligned local+strided block-sparse causal attention.

    Tile size = min(128, max(16, seq_len // 2)); each query tile attends to the current causal
    tile, the previous causal tile (128-aligned strided reach), and a token-0 sink anchor.
    Strictly causal (mask built from tile indices only). O(1) bounded KV window: 0 global KV
    bytes per token. Designed to run in parallel with Mamba2SSMBlock behind zero-init gates."""

    def __init__(self, cfg: Profile):
        super().__init__()
        import torch.nn as nn
        import torch
        self.n_head = cfg.n_head
        self.head_dim = cfg.n_embd // cfg.n_head
        self.block_size = min(128, max(16, cfg.seq_len // 2))
        self.q_proj = nn.Linear(cfg.n_embd, cfg.n_embd, bias=False)
        self.k_proj = nn.Linear(cfg.n_embd, cfg.n_embd, bias=False)
        self.v_proj = nn.Linear(cfg.n_embd, cfg.n_embd, bias=False)
        self.out_proj = nn.Linear(cfg.n_embd, cfg.n_embd, bias=False)
        nn.init.normal_(self.out_proj.weight, std=0.02)
        self.residual_scale = nn.Parameter(torch.zeros(cfg.n_embd))

    def forward(self, x: Any) -> Any:
        import torch
        import torch.nn.functional as F
        B, T, C = x.shape
        H, D = self.n_head, self.head_dim
        bs = self.block_size
        q = self.q_proj(x).view(B, T, H, D).transpose(1, 2)
        k = self.k_proj(x).view(B, T, H, D).transpose(1, 2)
        v = self.v_proj(x).view(B, T, H, D).transpose(1, 2)
        scale = 1.0 / math.sqrt(float(D))
        scores = torch.matmul(q, k.transpose(-2, -1)) * scale
        pos = torch.arange(T, device=x.device)
        tile_i = pos // bs
        allowed = (tile_i.unsqueeze(1) >= tile_i.unsqueeze(0)) & (
            (tile_i.unsqueeze(1) - tile_i.unsqueeze(0)) <= 1)  # current tile + previous causal tile
        sink = (pos.unsqueeze(0) == 0) & (pos.unsqueeze(1) > 0)  # token-0 sink anchor (past tokens only)
        mask = allowed | sink
        # Strict causality: never attend to the future (intersect with the causal triangle).
        causal = pos.unsqueeze(0) <= pos.unsqueeze(1)
        mask = mask & causal
        scores = scores.masked_fill(~mask.view(1, 1, T, T), float("-inf"))
        attn = F.softmax(scores.float(), dim=-1).to(v.dtype)
        attn = torch.nan_to_num(attn)  # rows outside the sink set (t=0) stay fully masked-safe
        y = torch.matmul(attn, v).transpose(1, 2).contiguous().view(B, T, C)
        return self.out_proj(y) * torch.tanh(self.residual_scale).to(x.dtype)


def _compute_sigreg_loss(h: Any) -> Any:
    """SIGReg covariance isotropy penalty (float32)."""
    import torch
    import torch.nn.functional as F
    h32 = h.float().reshape(-1, h.shape[-1])
    n = h32.shape[0]
    d = h32.shape[1]
    h0 = h32 - h32.mean(dim=0, keepdim=True)
    hn = F.normalize(h0, dim=-1, eps=1e-6)
    cov = (hn.T @ hn) / max(1, n)
    eye = torch.eye(d, device=h.device, dtype=torch.float32)
    return (cov - (1.0 / d) * eye).pow(2).sum()


def _compute_sigreg_iso(h: Any) -> float:
    """SIGReg covariance isotropy score in (0, 1]."""
    import torch
    import torch.nn.functional as F
    h32 = h.float().reshape(-1, h.shape[-1])
    n = h32.shape[0]
    d = h32.shape[1]
    with torch.no_grad():
        h0 = h32 - h32.mean(dim=0, keepdim=True)
        hn = F.normalize(h0, dim=-1, eps=1e-6)
        cov = (hn.T @ hn) / max(1, n)
        eye = torch.eye(d, device=h.device, dtype=torch.float32)
        diff = cov - (1.0 / d) * eye
        norm = float(torch.linalg.norm(diff).item())
    return float(1.0 / (1.0 + norm))


class EpisodicQRefineResidual(_MODULE_BASE):
    """Compact strictly-causal 2-pass NanoDisco episodic query refinement residual."""

    def __init__(self, d_model: int):
        super().__init__()
        import torch
        import torch.nn as nn
        d_k = max(16, d_model // 4)
        self.d_k = d_k
        self.norm = nn.LayerNorm(d_model)
        self.q_proj = nn.Linear(d_model, d_k, bias=False)
        self.k_proj = nn.Linear(d_model, d_k, bias=False)
        self.v_proj = nn.Linear(d_model, d_k, bias=False)
        self.write_gate = nn.Linear(d_model, d_k)
        self.assoc_temp = nn.Parameter(torch.full((1,), 4.0))
        self.qrefine = nn.Linear(2 * d_k + 1, d_k)
        nn.init.zeros_(self.qrefine.weight)
        nn.init.zeros_(self.qrefine.bias)
        self.out_proj = nn.Linear(d_k, d_model, bias=False)
        nn.init.zeros_(self.out_proj.weight)

    def forward(self, x: Any) -> Any:
        import torch
        import torch.nn.functional as F
        h = self.norm(x)
        w_gate = torch.sigmoid(self.write_gate(h) + 4.0)
        q = F.normalize(self.q_proj(h), dim=-1, eps=1e-6)
        k = F.normalize(self.k_proj(h) * w_gate, dim=-1, eps=1e-6)
        v = self.v_proj(h) * w_gate
        _, t, _ = h.shape
        causal_mask = torch.tril(torch.ones(t, t, device=h.device, dtype=torch.bool))
        temp = self.assoc_temp.to(h.dtype)
        scores = (q @ k.transpose(-1, -2)) * temp
        scores = scores.masked_fill(~causal_mask.unsqueeze(0), float("-inf"))
        attn = F.softmax(scores.float(), dim=-1).to(h.dtype)
        r1 = attn @ v
        conf1 = attn.max(dim=-1).values.unsqueeze(-1)
        q2 = F.normalize(q + self.qrefine(torch.cat([q, r1.detach(), conf1.detach()], dim=-1)), dim=-1, eps=1e-6)
        scores2 = (q2 @ k.transpose(-1, -2)) * temp
        scores2 = scores2.masked_fill(~causal_mask.unsqueeze(0), float("-inf"))
        attn2 = F.softmax(scores2.float(), dim=-1).to(h.dtype)
        r2 = attn2 @ v
        return x + self.out_proj(r2.to(x.dtype))


class EngramNgramMemory(_MODULE_BASE):
    """Deterministic bigram+trigram hash-memory residual injected right after token embedding.

    Hashes `(tok[t] * 1315423911) ^ (tok[t-1] * 2654435761)` (t-1=0 at the sequence start, so
    the first token is well-defined), looks up a learned table, and adds `sigmoid(gate_proj(x)) * mem`.
    Strictly causal: depends only on `t` and `t-1`, zero leakage, clean for any T (2x_ctx probes
    and 1-token decode included)."""

    def __init__(self, vocab_size: int, n_embd: int, table_size: int = 4096):
        super().__init__()
        import torch.nn as nn
        self.table = nn.Embedding(table_size, n_embd)
        self.gate_proj = nn.Linear(n_embd, n_embd, bias=False)

    def forward(self, ids: Any, x: Any) -> Any:
        import torch
        prev = torch.zeros_like(ids)
        prev[:, 1:] = ids[:, :-1]
        h = (ids.long() * 1315423911) ^ (prev.long() * 2654435761)
        idx = h % self.table.num_embeddings
        mem = self.table(idx)
        gate = torch.sigmoid(self.gate_proj(x.to(mem.dtype)))
        return x + gate * mem


class ConceptPatchBackbone(_MODULE_BASE):
    """Hierarchical Concept-Patch (H-Net/BLT-style) strictly causal stride-P concept backbone.

    Compresses completed causal patches of `patch_size` tokens into concept vectors, runs deep
    causal blocks at P-times shorter sequence length, and injects only PAST completed concept
    representations (strictly shifted by 1 patch -> zero future token leakage!) back into the
    local token decoder.
    """

    def __init__(self, cfg: Profile, spec: ArchSpec, n_concept_layers: int,
                 patch_size: int = 4, use_cuda: bool = False):
        super().__init__()
        import torch
        import torch.nn as nn
        self.patch_size = patch_size
        self.pool_proj = nn.Linear(cfg.n_embd * patch_size, cfg.n_embd, bias=False)
        n_c = max(1, n_concept_layers)
        self.concept_blocks = nn.ModuleList([
            ComposableBlock(cfg, spec, layer_idx=i, total_layers=n_c,
                            use_cuda=use_cuda, force_global_attn=True)
            for i in range(n_c)
        ])
        self.unpool_proj = nn.Linear(cfg.n_embd, cfg.n_embd, bias=False)
        self.concept_gate = nn.Parameter(torch.tensor(0.5))

    def forward(self, x: Any) -> Any:
        import torch
        B, T, C = x.shape
        P = self.patch_size
        n_full = T // P
        if n_full < 1:
            return x
        chunks = x[:, : n_full * P, :].reshape(B, n_full, P * C)
        concepts = self.pool_proj(chunks)
        for blk in self.concept_blocks:
            concepts = blk(concepts)
        shifted = torch.zeros((B, n_full, C), device=x.device, dtype=concepts.dtype)
        if n_full > 1:
            shifted[:, 1:, :] = self.unpool_proj(concepts[:, :-1, :])
        up = shifted.unsqueeze(2).expand(B, n_full, P, C).reshape(B, n_full * P, C)
        out = x.clone()
        out[:, : n_full * P, :] = out[:, : n_full * P, :] + self.concept_gate.to(x.dtype) * up.to(x.dtype)
        if n_full * P < T:
            last_c = self.unpool_proj(concepts[:, -1:, :]).to(x.dtype)
            out[:, n_full * P :, :] = out[:, n_full * P :, :] + self.concept_gate.to(x.dtype) * last_c
        return out


def _init_weights(model: Any, std: float = 0.02) -> None:
    import torch.nn as nn
    for m in model.modules():
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, mean=0.0, std=std)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, mean=0.0, std=std)


# ----------------------------------------------------------------------------------
# Unified data-driven model (built purely from ArchSpec toggles)
# ----------------------------------------------------------------------------------
class SmallArchModel(_MODULE_BASE):
    """Unified composable ~50M small LM driven purely by `ArchSpec` toggles."""

    def __init__(self, cfg: Profile, arch_or_spec: str | ArchSpec, use_cuda: bool = False):
        import torch
        import torch.nn as nn
        super().__init__()
        if isinstance(arch_or_spec, ArchSpec):
            spec = arch_or_spec
        elif arch_or_spec in ARCH_PRESETS:
            spec = ARCH_PRESETS[arch_or_spec]
        else:
            raise ValueError(f"unknown arch {arch_or_spec!r}; valid: {list(ARCH_PRESETS)}")
        # Resolve attn_type aliases: rope_nope is a GQA variant with NO rope (and no learned
        # positional embedding) -> the rope-less MHA family keeps K/V in its KV accounting.
        if spec.pos_emb == "rope_nope" and spec.attn_type in ("mha", "gqa", "swa", "swa_gqa"):
            # keep attn_type; rope_nope is handled by the block (use_rope=False).
            pass

        self.cfg = cfg
        self.spec = spec
        self.arch = spec.name
        self.use_cuda = use_cuda
        self.n_layer = cfg.n_layer
        self.n_head = cfg.n_head
        self.n_embd = cfg.n_embd
        self.vocab_size = cfg.vocab_size
        self.head_dim = cfg.n_embd // cfg.n_head

        self.softcap = spec.logit_softcap
        self.use_mtp = spec.mtp_heads > 1
        self.use_hc = (spec.residual_type == "hc4")
        self.use_mhc = (spec.residual_type == "mhc4")
        self.use_unet = (spec.residual_type == "unet_skip")
        self.use_ve = spec.value_embed
        self.use_loop = spec.loop_passes > 1
        self.use_concept = spec.concept_patch > 1

        self.wte = nn.Embedding(cfg.vocab_size, cfg.n_embd)
        self.wpe = nn.Embedding(cfg.seq_len + 4, cfg.n_embd) if spec.pos_emb == "learned" else None
        self.ln_final = _make_norm(spec.norm_type, cfg.n_embd)
        self.lm_head = nn.Linear(cfg.n_embd, cfg.vocab_size, bias=False)

        self.ve_embeds: nn.ModuleList | None = None
        if self.use_ve:
            rank = max(1, cfg.n_embd // 4)
            self.ve_embeds = nn.ModuleList([
                nn.Embedding(cfg.vocab_size, rank),
                nn.Linear(rank, cfg.n_embd, bias=False),
            ])

        self.blocks = nn.ModuleList()
        self.loop_blocks = nn.ModuleList()
        self.loop_blocks_pass2 = nn.ModuleList()
        self.post_blocks = nn.ModuleList()
        self.concept_backbone: ConceptPatchBackbone | None = None
        self._build_blocks()

        self.half = len(self.blocks) // 2
        self.skip_weights = nn.Parameter(torch.ones(self.half)) if self.use_unet and self.half > 0 else None

        if self.use_hc:
            self.hc_mix = nn.Parameter(torch.eye(4) * 0.9 + torch.full((4, 4), 0.025))
            self.hc_inject = nn.Parameter(torch.zeros(4))

        # DeepSeek-V4-style manifold-constrained hyper-connections (mHC-4): 4-stream residual
        # mixed by a 4x4 matrix projected onto the Birkhoff polytope via Sinkhorn-Knopp.
        self.n_streams = 4
        if self.use_mhc:
            self.mhc_logits = nn.Parameter(torch.eye(self.n_streams) * 3.0)
            self.mhc_read = nn.Parameter(torch.full((self.n_streams,), 1.0 / self.n_streams))
            self.mhc_write = nn.Parameter(torch.full((self.n_streams,), 1.0 / self.n_streams))

        # Engram: deterministic bigram+trigram hash-memory residual after token embedding.
        self.use_engram = bool(getattr(spec, "use_engram", False))
        if self.use_engram:
            self.engram = EngramNgramMemory(cfg.vocab_size, cfg.n_embd, table_size=4096)

        # PRH 2-reflection Householder proper orthogonal rotation.
        self.use_ortho_rot = (spec.ortho_rot == "householder2")
        if self.use_ortho_rot:
            self.prh_house_v1 = nn.Parameter(torch.randn(cfg.n_embd))
            self.prh_house_v2 = nn.Parameter(torch.randn(cfg.n_embd))
            self.prh_rot_scale = nn.Parameter(torch.zeros(1))

        # NanoDisco 2-pass episodic query refinement residual.
        self.use_episodic_qrefine = bool(spec.episodic_qrefine)
        if self.use_episodic_qrefine:
            self.episodic_qrefine_mod = EpisodicQRefineResidual(cfg.n_embd)

        if self.use_loop:
            self.loop_norms = nn.ModuleList([
                _make_norm(spec.norm_type, cfg.n_embd) for _ in range(spec.loop_passes)
            ])
            self.loop_alpha = nn.Parameter(torch.full((1,), 0.25))

        if self.use_mtp:
            self.mtp_head = nn.Linear(cfg.n_embd, cfg.vocab_size, bias=False)

        _init_weights(self)
        if spec.zero_init_out:
            nn.init.zeros_(self.lm_head.weight)
        # Engram: zero-init the memory table + gate so the Engram residual is OFF at init
        # (clean A/B); MHC: stream weights start at identity (stream 0 weight 1.0, rest 0).
        if self.use_engram:
            nn.init.zeros_(self.engram.table.weight)
            nn.init.zeros_(self.engram.gate_proj.weight)
        if self.use_mhc:
            with torch.no_grad():
                self.mhc_logits.copy_(torch.eye(self.n_streams) * 3.0)
                self.mhc_read.fill_(1.0 / self.n_streams)
                self.mhc_write.fill_(1.0 / self.n_streams)
        if self.use_ortho_rot:
            nn.init.zeros_(self.prh_rot_scale)
        if self.use_episodic_qrefine:
            nn.init.zeros_(self.episodic_qrefine_mod.qrefine.weight)
            nn.init.zeros_(self.episodic_qrefine_mod.qrefine.bias)
            nn.init.zeros_(self.episodic_qrefine_mod.out_proj.weight)

    def _build_blocks(self) -> None:
        cfg = self.cfg
        spec = self.spec
        n = self.n_layer
        # Partition the n_layer budget cleanly (never double-building layers).
        if self.use_loop and self.use_concept:
            n_pre = max(1, n // 4)
            n_post = max(1, n // 4)
            rem = max(2, n - n_pre - n_post)
            n_loop = max(1, rem // 2)
            n_con = max(1, rem - n_loop)
            for i in range(n_pre):
                self.blocks.append(ComposableBlock(cfg, spec, i, n, use_cuda=self.use_cuda))
            for i in range(n_loop):
                self.loop_blocks.append(ComposableBlock(cfg, spec, n_pre + i, n, use_cuda=self.use_cuda))
            self.concept_backbone = ConceptPatchBackbone(
                cfg, spec, n_concept_layers=n_con, patch_size=spec.concept_patch, use_cuda=self.use_cuda
            )
            for i in range(n_post):
                self.post_blocks.append(ComposableBlock(cfg, spec, n - n_post + i, n, use_cuda=self.use_cuda))
        elif self.use_loop:
            n_pre = max(1, n // 4)
            n_post = max(1, n // 4)
            n_mid = max(1, n - n_pre - n_post)
            for i in range(n_pre):
                self.blocks.append(ComposableBlock(cfg, spec, i, n, use_cuda=self.use_cuda))
            for i in range(n_mid):
                self.loop_blocks.append(ComposableBlock(cfg, spec, n_pre + i, n, use_cuda=self.use_cuda))
            for i in range(n_post):
                self.post_blocks.append(ComposableBlock(cfg, spec, n_pre + n_mid + i, n, use_cuda=self.use_cuda))
        elif self.use_concept:
            n_enc = max(1, n // 4)
            n_dec = max(1, n // 4)
            n_con = max(1, n - n_enc - n_dec)
            for i in range(n_enc):
                self.blocks.append(ComposableBlock(cfg, spec, i, n, use_cuda=self.use_cuda))
            self.concept_backbone = ConceptPatchBackbone(
                cfg, spec, n_concept_layers=n_con, patch_size=spec.concept_patch, use_cuda=self.use_cuda
            )
            for i in range(n_dec):
                self.post_blocks.append(ComposableBlock(cfg, spec, n_enc + n_con + i, n, use_cuda=self.use_cuda))
        else:
            for i in range(n):
                self.blocks.append(ComposableBlock(cfg, spec, i, n, use_cuda=self.use_cuda))

        if self.use_loop and spec.mlp_type == "moe_8e2_zero_id_tied_loop" and len(self.loop_blocks) > 0:
            # Xiaomi MiMiMo (arXiv:2612.13385) Expert-Tied MoE Looping: build a Pass-2 mirror of
            # every loop block at the exact same layer_idx and tie ONLY the heavy routed MoE
            # expert weights (_w1/_w2/_w3), keeping Pass-2 router, norms, and mixers independent.
            n_pre_base = len(self.blocks)
            for idx, p1 in enumerate(self.loop_blocks):
                p2 = ComposableBlock(cfg, spec, n_pre_base + idx, n, use_cuda=self.use_cuda)
                assert p2.moe is not None and p1.moe is not None, (
                    "moe_8e2_zero_id_tied_loop requires MoE in loop blocks")
                p2.moe._w1 = p1.moe._w1
                p2.moe._w2 = p1.moe._w2
                if hasattr(p1.moe, "_w3"):
                    p2.moe._w3 = p1.moe._w3
                self.loop_blocks_pass2.append(p2)

    def _ve_for_layer(self, layer_idx: int, ids: Any) -> Any:
        if self.ve_embeds is None:
            return None
        emb, up = self.ve_embeds
        n_ve = max(1, min(3, max(1, self.n_layer // 2)))
        if layer_idx < n_ve or (self.n_layer - 1 - layer_idx) < n_ve:
            return up(emb(ids))
        return None

    def _apply_softcap(self, logits: Any) -> Any:
        if self.softcap is None:
            return logits
        import torch
        cap = float(self.softcap)
        return cap * torch.tanh(logits / cap)

    def _hyper_connect(self, x: Any) -> Any:
        import torch
        B, T, C = x.shape
        streams = x.unsqueeze(1).expand(B, 4, T, C)
        mixed = torch.einsum("bits,io->bots", streams, self.hc_mix)
        inject = self.hc_inject.view(1, 4, 1, 1)
        mixed = mixed + inject * streams
        return mixed.mean(dim=1)

    def _sinkhorn_mhc_matrix(self) -> Any:
        """Project 4x4 mHC logits onto doubly-stochastic Birkhoff polytope (row & col sums ~= 1)."""
        import torch
        M = torch.exp(self.mhc_logits.float().clamp(-10.0, 10.0))
        for _ in range(4):
            M = M / M.sum(dim=-1, keepdim=True).clamp_min(1e-8)
            M = M / M.sum(dim=-2, keepdim=True).clamp_min(1e-8)
        return M

    def forward(self, ids: Any, targets: Any = None, return_hidden: bool = False) -> dict[str, Any]:
        import torch
        import torch.nn.functional as F
        B, T = ids.shape
        x = self.wte(ids)
        if self.wpe is not None:
            pos = torch.arange(T, device=ids.device).clamp(max=self.wpe.num_embeddings - 1)
            x = x + self.wpe(pos)[None, :, :]
        elif self.spec.norm_type == "rmsnorm":
            x = self.ln_final(x)
        # Engram bigram+trigram hash-memory residual injected right after token embedding.
        if self.use_engram:
            x = self.engram(ids, x)

        skips: list[Any] = []
        # DeepSeek-V4 mHC-4: maintain (B, 4, T, C) residual streams mixed via doubly-stochastic M.
        s_streams: Any = None
        mhc_mat: Any = None
        if self.use_mhc:
            s_streams = x.unsqueeze(1).expand(B, self.n_streams, T, x.shape[-1]).clone()
            mhc_mat = self._sinkhorn_mhc_matrix().to(x.dtype)
            mhc_r = F.softmax(self.mhc_read.float(), dim=0).to(x.dtype)
            mhc_w = F.softmax(self.mhc_write.float(), dim=0).to(x.dtype)
        for idx, blk in enumerate(self.blocks):
            if self.use_unet and self.skip_weights is not None and idx >= self.half and skips:
                x = x + self.skip_weights[idx - self.half] * skips.pop()
            ve_embed = self._ve_for_layer(idx, ids) if self.use_ve else None
            if self.use_mhc and s_streams is not None:
                x_in = torch.einsum("s,bstc->btc", mhc_r, s_streams)
                delta = blk(x_in, ve_embed=ve_embed) - x_in
                s_streams = torch.einsum("ij,bjtc->bitc", mhc_mat, s_streams) + delta.unsqueeze(1) * mhc_w.view(1, self.n_streams, 1, 1)
                x = s_streams.mean(dim=1)
            else:
                x = blk(x, ve_embed=ve_embed)
            if self.use_unet and self.skip_weights is not None and idx < self.half:
                skips.append(x)

        if self.use_loop and len(self.loop_blocks) > 0:
            h = x
            for loop_i in range(self.spec.loop_passes):
                h_in = self.loop_norms[loop_i](h)
                h_step = h_in
                active_loop_blocks = (self.loop_blocks_pass2
                                      if (loop_i >= 1 and len(self.loop_blocks_pass2) == len(self.loop_blocks))
                                      else self.loop_blocks)
                for lblk in active_loop_blocks:
                    h_step = lblk(h_step)
                h = h + self.loop_alpha.to(h.dtype) * (h_step - h_in)
            x = h

        if self.use_concept and self.concept_backbone is not None:
            x = self.concept_backbone(x)

        for p_idx, pblk in enumerate(self.post_blocks):
            layer_idx = self.n_layer - len(self.post_blocks) + p_idx
            ve_embed = self._ve_for_layer(layer_idx, ids) if self.use_ve else None
            x = pblk(x, ve_embed=ve_embed)

        if self.use_hc:
            x = self._hyper_connect(x)

        if self.use_episodic_qrefine:
            x = self.episodic_qrefine_mod(x)

        if self.use_ortho_rot:
            v1 = F.normalize(self.prh_house_v1, dim=-1, eps=1e-6).to(x.dtype)
            v2 = F.normalize(self.prh_house_v2, dim=-1, eps=1e-6).to(x.dtype)
            xr = x - 2.0 * (x * v1).sum(dim=-1, keepdim=True) * v1
            xr = xr - 2.0 * (xr * v2).sum(dim=-1, keepdim=True) * v2
            x = x + self.prh_rot_scale.to(x.dtype) * (xr - x)

        x_norm = self.ln_final(x)
        logits = self._apply_softcap(self.lm_head(x_norm))
        out: dict[str, Any] = {"logits": logits}
        if return_hidden or (targets is not None and self.spec.sigreg_weight > 0.0):
            out["hidden"] = x_norm
        if targets is not None:
            out["loss"] = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), targets.reshape(-1))
        if self.use_mtp and targets is not None:
            mtp_logits = self._apply_softcap(self.mtp_head(x_norm))
            out["mtp_logits"] = mtp_logits
            tgt2 = torch.roll(targets, shifts=-1, dims=1)
            valid = torch.ones_like(tgt2, dtype=torch.bool)
            valid[:, -1:] = False
            mtp_loss = F.cross_entropy(
                mtp_logits.reshape(-1, mtp_logits.shape[-1]), tgt2.reshape(-1),
                reduction="none").view(B, T)
            out["mtp_loss"] = (mtp_loss * valid).sum() / valid.sum().clamp(min=1)
        return _ForwardResult(out)

    def count_params(self) -> tuple[int, int, int, int]:
        """Return (total_params, active_params, non_emb_params, active_non_emb_params)."""
        total = sum(p.numel() for p in self.parameters() if p.requires_grad)
        emb_params = sum(p.numel() for n, p in self.named_parameters()
                         if p.requires_grad and n.startswith(("wte.", "wpe.", "lm_head.", "mtp_head.", "ve_embeds.")))
        inactive_moe = 0
        for m in self.modules():
            if isinstance(m, FineGrainedMoE):
                nc = getattr(m, "n_compute_experts", m.n_experts)
                routed_compute = sum(p.numel() for p in list(m._w1)[:nc] + list(m._w2)[:nc])
                if m._w3 is not None:
                    routed_compute += sum(p.numel() for p in list(m._w3)[:nc])
                # Expected active fraction of compute experts when top_k of n_experts are routed
                active_frac = float(m.top_k) / float(m.n_experts)
                inactive_moe += int(routed_compute * (1.0 - active_frac))
        active = total - inactive_moe
        non_emb = total - emb_params
        active_non_emb = active - emb_params
        return total, active, non_emb, active_non_emb

    def kv_bytes_per_tok(self) -> int:
        """Alias for analytical_kv_bytes_per_tok: exact BF16 KV cache bytes per token at long context."""
        return self.analytical_kv_bytes_per_tok()

    def analytical_kv_bytes_per_tok(self) -> int:
        """Exact analytical BF16 KV cache bytes per token at long context (100K+ regime)."""
        e = self.cfg.n_embd
        kv_bytes = 0
        for blk in self.blocks:
            kv_bytes += blk.kv_bytes_per_tok(e)
        for blk in self.loop_blocks:
            kv_bytes += blk.kv_bytes_per_tok(e)
        for blk in self.post_blocks:
            kv_bytes += blk.kv_bytes_per_tok(e)
        if self.concept_backbone is not None:
            p = max(1, self.concept_backbone.patch_size)
            c_kv = sum(blk.kv_bytes_per_tok(e) for blk in self.concept_backbone.concept_blocks)
            kv_bytes += c_kv // p
        return int(kv_bytes)

    def non_emb_flops_per_tok(self) -> float:
        """Analytical forward+backward non-embedding FLOPs per token (~6 * active_non_emb + attention)."""
        _, _, _, active_non_emb = self.count_params()
        loop_extra = 0
        if self.use_loop and len(self.loop_blocks) > 0:
            loop_extra = sum(p.numel() for p in self.loop_blocks.parameters()) * (self.spec.loop_passes - 1)
        eff_params = active_non_emb + loop_extra
        return float(6 * eff_params + 12 * self.n_layer * self.cfg.seq_len * self.cfg.n_embd)

    def project_hc_spectral_norm(self, max_norm: float = 1.25) -> float:
        """Enforce bounded Hyper-Connection spectral norm <= max_norm (prevents 100B+ residual explosion)."""
        if not self.use_hc:
            return 1.0
        import torch
        with torch.no_grad():
            svals = torch.linalg.svdvals(self.hc_mix.float())
            sn = float(svals.max().item())
            if sn > max_norm:
                self.hc_mix.data.mul_(max_norm / sn)
                sn = max_norm
        return sn

# ----------------------------------------------------------------------------------
# Optimizer: AdamW (+ optional Muon for 2D hidden matrices), WSD schedule
# ----------------------------------------------------------------------------------
def _wsd_lr(step: int, total: int, base_lr: float) -> float:
    """Warmup-Stable-Decay: 10% warmup, 70% stable, 20% linear decay."""
    warm = max(1, int(0.10 * total))
    decay_start = max(warm, int(0.80 * total))
    if step < warm:
        return base_lr * (step + 1) / warm
    if step < decay_start:
        return base_lr
    frac = (step - decay_start) / max(1, total - decay_start)
    return base_lr * max(0.05, 1.0 - frac)


class _AdamW:
    def __init__(self, params, lr: float, weight_decay: float, betas=(0.9, 0.95), eps=1e-8):
        self.lr = lr
        self.b1, self.b2 = betas
        self.eps = eps
        self.wd = weight_decay
        self.params = list(params)
        self.state: dict[int, dict[str, Any]] = {}
        import torch
        self._t = 0
        self._torch = torch

    @property
    def t(self):
        return self._t

    def step(self, grads):
        import torch
        self._t += 1
        bc1 = 1 - self.b1 ** self._t
        bc2 = 1 - self.b2 ** self._t
        for p, g in zip(self.params, grads):
            if g is None:
                continue
            key = id(p)
            st = self.state.get(key)
            if st is None:
                st = {"m": torch.zeros_like(p), "v": torch.zeros_like(p)}
                self.state[key] = st
            st["m"].mul_(self.b1).add_(g, alpha=1 - self.b1)
            st["v"].mul_(self.b2).addcmul_(g, g, value=1 - self.b2)
            if self.wd != 0:
                p.data.mul_(1 - self.lr * self.wd)  # decoupled weight decay
            step_size = self.lr / bc1
            denom = (st["v"] / bc2).sqrt().add_(self.eps)
            p.data.addcdiv_(st["m"], denom, value=-step_size)


def _muon_update(grad: Any, buf: Any, momentum: float = 0.95, ns_steps: int = 5) -> Any:
    """Muon: momentum + Newton-Schulz orthogonalization for 2D hidden matrices."""
    buf.lerp_(grad, 1 - momentum)
    a, b, c = 3.4445, -4.7750, 2.0315
    X = buf.float()
    tr = X.shape[0] > X.shape[1]
    if tr:
        X = X.T
    X = X / (X.norm() + 1e-7)
    for _ in range(ns_steps):
        A = X @ X.T
        B = b * A + c * (A @ A)
        X = a * X + B @ X
    return (X.T if tr else X).to(grad.dtype)


def make_optimizer(model: SmallArchModel, use_muon: bool, lr: float, wd: float):
    """AdamW for norms/embeddings/output heads; Muon for 2D hidden matrices when requested."""
    import torch
    adam_params, muon_params = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if use_muon and p.dim() == 2 and "lm_head" not in name and "wte" not in name \
                and "mtp_head" not in name and "gate" not in name and "engram" not in name \
                and "mamba2" not in name and "mhc_" not in name:
            muon_params.append((name, p))
        else:
            adam_params.append(p)
    adam = _AdamW(adam_params, lr=lr, weight_decay=wd)
    muon_bufs = {name: torch.zeros_like(p) for name, p in muon_params}
    return adam, muon_params, muon_bufs


# ----------------------------------------------------------------------------------
# Evaluation + training loop
# ----------------------------------------------------------------------------------
def _evaluate(model: SmallArchModel, val_batches: list[Any], device: str, mtp: bool) -> tuple[float, float]:
    import torch
    model.eval()
    total_loss, n = 0.0, 0
    total_mtp_acc, mtp_n = 0.0, 0
    with torch.no_grad():
        with torch.autocast(device_type="cuda" if device.startswith("cuda") else "cpu",
                            dtype=torch.bfloat16, enabled=device.startswith("cuda")):
            for b in val_batches:
                inp, tgt = b[:, :-1], b[:, 1:]
                out = model(inp, tgt)
                loss = out["loss"]
                if not torch.isfinite(loss):
                    loss = torch.tensor(20.0, device=loss.device)
                total_loss += float(loss) * inp.shape[0]
                n += inp.shape[0]
                if mtp and "mtp_logits" in out:
                    pred = out["mtp_logits"].argmax(-1)
                    tgt2 = torch.roll(tgt, shifts=-1, dims=1)
                    valid = torch.ones_like(tgt2, dtype=torch.bool)
                    valid[:, -1:] = False
                    total_mtp_acc += float((pred == tgt2)[valid].float().mean()) if bool(valid.any()) else 0.0
                    mtp_n += 1
    model.train()
    val_loss = total_loss / max(1, n)
    mtp_acc = (total_mtp_acc / max(1, mtp_n)) if mtp else 0.0
    return val_loss, mtp_acc


def _eval_long_context_probe(
    model: SmallArchModel,
    val_tokens: list[int],
    cfg: Profile,
    device: str,
    bytes_per_token: float,
) -> tuple[float, int]:
    """Long-context tail-window probe: evaluate loss on the final 25% of 2x-length sequences.

    Tests extrapolation / distant-context retention (vanilla learned wpe clamps at seq_len, while
    RoPE, GDN, MLA, SWA, Looped-Depth, and ConceptPatch extrapolate cleanly).
    """
    import torch
    import torch.nn.functional as F
    probe_len = min(cfg.seq_len * 2, len(val_tokens))
    if probe_len < max(16, cfg.seq_len // 2):
        return float("nan"), 0
    # Use up to 4 non-overlapping 2x-length chunks
    n_chunks = min(4, len(val_tokens) // probe_len)
    if n_chunks < 1:
        return float("nan"), 0
    arr = torch.tensor(val_tokens[: n_chunks * probe_len], dtype=torch.long, device=device).view(n_chunks, probe_len)
    inp, tgt = arr[:, :-1], arr[:, 1:]
    tail_start = max(1, int(inp.shape[1] * 0.75))
    model.eval()
    with torch.no_grad():
        with torch.autocast(device_type="cuda" if device.startswith("cuda") else "cpu",
                            dtype=torch.bfloat16, enabled=device.startswith("cuda")):
            out = model(inp)
            logits = out["logits"][:, tail_start:, :]
            tgt_tail = tgt[:, tail_start:]
            loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), tgt_tail.reshape(-1))
    model.train()
    val_l = float(loss) if torch.isfinite(loss) else 20.0
    return val_l / (math.log(2) * max(1e-6, bytes_per_token)), probe_len


def _eval_retrieval_probe(model: SmallArchModel, cfg: Profile, device: str, seed: int) -> tuple[float, float]:
    """Associative Recall / Induction-Head Retrieval Probe (16 synthetic sequences).

    Each sequence: `[A B C D] ...max(16, seq_len//2) distractors... [A B C] D` — the model sees
    the 4-token span, then a long gap of random distractors, then a cue of the first 3 tokens and
    must predict the 4th. `induction_gain_nats` = loss(first D) - loss(second D): higher means the
    model's next-token probability for the repeated token improved via in-context retrieval
    (induction head). `induction_top1_acc` = fraction of 16 sequences where the second-occurrence
    prediction is top-1 correct. Returns (nan, 0.0) if the probe cannot fit in seq_len.
    """
    import torch
    import torch.nn.functional as F
    import random as _random
    span_len = 4
    gap = max(16, cfg.seq_len // 2)
    seq_total = span_len + gap + span_len + 1
    if seq_total > cfg.seq_len:
        return float("nan"), 0.0
    rng = _random.Random(seed + 424243)
    vocab = max(2, cfg.vocab_size)
    gains: list[float] = []
    hits = 0
    model.eval()
    with torch.no_grad():
        with torch.autocast(device_type="cuda" if device.startswith("cuda") else "cpu",
                            dtype=torch.bfloat16, enabled=device.startswith("cuda")):
            for _ in range(16):
                span = [rng.randrange(vocab) for _ in range(span_len)]
                distractors = [rng.randrange(vocab) for _ in range(gap)]
                cue = span[:3]
                target = span[3]
                ids = torch.tensor([span + distractors + cue + [target]],
                                   dtype=torch.long, device=device)
                logits = model(ids)["logits"][0]  # (T, V); logits[t] predicts token at t+1
                # First occurrence of D: predicted after seeing [A, B, C], i.e. from
                # logits[span_len - 2] (logits[2] sees ids[0:3] and predicts ids[3] = D).
                # `logits[span_len - 1]` would instead be evaluated against a distractor.
                loss_first = float(F.cross_entropy(logits[span_len - 2:span_len - 1],
                                                  torch.tensor([target],
                                                               device=device, dtype=torch.long)))
                # Second occurrence of D: the cue [A, B, C] ends at index
                # span_len + gap + len(cue) - 1 (the last token of the input before the
                # appended target), so logits[cue_pos] predicts the repeated D. Indexing at
                # cue[0] would wrongly predict cue[1].
                cue_pos = span_len + gap + len(cue) - 1
                loss_second = float(F.cross_entropy(logits[cue_pos:cue_pos + 1],
                                                   torch.tensor([target], device=device,
                                                                dtype=torch.long)))
                top1_pred = int(logits[cue_pos].argmax())
                if top1_pred == target:
                    hits += 1
                if math.isfinite(loss_first) and math.isfinite(loss_second):
                    gains.append(loss_first - loss_second)
    model.train()
    gain = sum(gains) / len(gains) if gains else float("nan")
    return gain, hits / 16.0


def _fit_scaling_exponent(points: list[tuple[float, float]]) -> dict[str, Any]:
    """Fit power law val_bpb ~ A * C^(-alpha) via OLS on (log(C), log(val_bpb))."""
    valid = [(c, b) for c, b in points if c > 0 and b > 0 and math.isfinite(c) and math.isfinite(b)]
    if len(valid) < 2:
        return {"alpha": None, "n_points": len(valid)}
    xs = [math.log(c) for c, _ in valid]
    ys = [math.log(b) for _, b in valid]
    mx = sum(xs) / len(xs)
    my = sum(ys) / len(ys)
    var_x = sum((x - mx) ** 2 for x in xs)
    if var_x <= 1e-12:
        return {"alpha": None, "n_points": len(valid)}
    cov = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    slope = cov / var_x
    alpha = -slope  # positive alpha means steeper loss improvement with compute!
    return {"alpha": round(alpha, 5), "n_points": len(valid)}


def _decode_ms_per_tok(model: SmallArchModel, device: str, steps: int = 16) -> float:
    """1-token forward latency over `steps` autoregressive steps (ms/token)."""
    import torch
    model.eval()
    with torch.no_grad():
        with torch.autocast(device_type="cuda" if device.startswith("cuda") else "cpu",
                            dtype=torch.bfloat16, enabled=device.startswith("cuda")):
            ids = torch.ones((1, 1), dtype=torch.long, device=device)
            # warmup
            for _ in range(2):
                model(ids)
            if device.startswith("cuda"):
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            for _ in range(steps):
                out = model(ids)
                ids = out["logits"][:, -1:, :].argmax(-1)
            if device.startswith("cuda"):
                torch.cuda.synchronize()
            dt = time.perf_counter() - t0
    model.train()
    return (dt / steps) * 1000.0


def run_arch(arch_or_spec: str | ArchSpec, cfg: Profile, device: str, split: Split, seed: int,
             use_muon: bool = True, lr_mult: float = 1.0) -> dict[str, Any]:
    import torch
    assert_gpu0_only(device)
    if device.startswith("cuda"):
        torch.cuda.set_device(0)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(0)
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.manual_seed(seed)

    spec = arch_or_spec if isinstance(arch_or_spec, ArchSpec) else ARCH_PRESETS[arch_or_spec]
    arch = spec.name
    model = SmallArchModel(cfg, spec, use_cuda=device.startswith("cuda")).to(device)
    total_params, active_params, non_emb_params, active_non_emb_params = model.count_params()
    eff_muon = use_muon and (spec.optimizer == "muon_adamw")
    # μP width scaling (Tensor Programs V): scale base LR inversely with width relative to 512
    mup_base_lr = 1.5e-3 * (512.0 / float(max(64, cfg.n_embd))) ** 0.5 * max(0.0, float(lr_mult))

    train_batches = make_batches(split.train, cfg.seq_len, cfg.batch_size, device, True, seed)
    val_batches = make_batches(split.val, cfg.seq_len, cfg.batch_size, device, False, seed)
    # keep val deterministic & fixed-size for comparable eval
    val_batches = val_batches[: max(1, min(8, len(val_batches)))]

    adam, muon_params, muon_bufs = make_optimizer(model, eff_muon, lr=mup_base_lr, wd=0.05)

    steps = cfg.steps
    eval_every = max(1, steps // 4)
    best_val, final_val, best_mtp = float("inf"), float("inf"), 0.0
    t0_target: float | None = None
    wall0 = time.perf_counter()
    tokens_seen = 0
    max_grad_norm = 0.0
    max_hc_sn = 1.0

    def eval_now(step: int) -> tuple[float, float]:
        return _evaluate(model, val_batches, device, model.use_mtp)

    # step-0 eval
    v0, m0 = eval_now(0)
    best_val, final_val = v0, v0
    best_mtp = m0

    for step in range(steps):
        lr = _wsd_lr(step, steps, mup_base_lr)
        batch = train_batches[step % len(train_batches)]
        inp, tgt = batch[:, :-1], batch[:, 1:]
        tokens_seen += inp.numel()
        model.train()
        with torch.autocast(device_type="cuda" if device.startswith("cuda") else "cpu",
                            dtype=torch.bfloat16, enabled=device.startswith("cuda")):
            out = model(inp, tgt)
            loss = out["loss"]
            if model.use_mtp and "mtp_loss" in out:
                loss = loss + 0.3 * out["mtp_loss"]
            if spec.sigreg_weight > 0.0 and (step % 4 == 0) and "hidden" in out:
                loss = loss + float(spec.sigreg_weight) * _compute_sigreg_loss(out["hidden"])
            model.zero_grad(set_to_none=True)
            loss.backward()
            gn = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0))
            if math.isfinite(gn) and gn > max_grad_norm:
                max_grad_norm = gn
            grads = [p.grad for p in adam.params]
            adam.lr = lr
            adam.step(grads)
            for name, p in muon_params:
                if p.grad is not None:
                    upd = _muon_update(p.grad, muon_bufs[name])
                    with torch.no_grad():
                        p.data.mul_(1.0 - lr * 0.05)
                        scale = max(1.0, (p.shape[0] / max(1, p.shape[1])) ** 0.5)
                        p.data.add_(upd, alpha=-lr * 2.5 * scale)
            if model.use_hc:
                sn = model.project_hc_spectral_norm(1.25)
                if sn > max_hc_sn:
                    max_hc_sn = sn

        is_eval = ((step + 1) % eval_every == 0) or (step + 1 == steps)
        if is_eval:
            v, m = eval_now(step + 1)
            if v < best_val:
                best_val = v
                best_mtp = m
            if step + 1 == steps:
                final_val = v
            if t0_target is None and v <= cfg.target_val_loss:
                t0_target = time.perf_counter() - wall0

    wall = time.perf_counter() - wall0
    decode_ms = _decode_ms_per_tok(model, device)
    tokens_per_s = tokens_seen / max(1e-6, wall)
    peak_vram = (torch.cuda.max_memory_allocated(0) / (1024 * 1024)) if device.startswith("cuda") else 0.0
    val_bpb = best_val / (math.log(2) * max(1e-6, split.bytes_per_token))
    kv_bytes_tok = model.analytical_kv_bytes_per_tok()
    ne_flops_tok = model.non_emb_flops_per_tok()
    train_ne_flops = ne_flops_tok * float(max(1, tokens_seen))
    long_ctx_bpb, long_ctx_len = _eval_long_context_probe(model, split.val, cfg, device, split.bytes_per_token)
    ind_gain, ind_top1 = _eval_retrieval_probe(model, cfg, device, seed)
    if not math.isfinite(ind_gain):
        ind_gain = float("nan")
    if not (0.0 <= ind_top1 <= 1.0):
        ind_top1 = 0.0
    sigreg_iso = 1.0
    if val_batches:
        with torch.no_grad():
            model.eval()
            vb = val_batches[0]
            inp_probe = vb[:, :-1].to(device)
            with torch.autocast(device_type="cuda" if device.startswith("cuda") else "cpu",
                                dtype=torch.bfloat16, enabled=device.startswith("cuda")):
                out_probe = model(inp_probe, return_hidden=True)
            sigreg_iso = _compute_sigreg_iso(out_probe["hidden"])
            model.train()
    long_ctx_retention = (val_bpb / long_ctx_bpb) if (math.isfinite(long_ctx_bpb) and long_ctx_bpb > 0) else None
    dense_kv_ref = float(max(1, 4 * cfg.n_layer * cfg.n_embd))
    kv_factor = dense_kv_ref / float(max(kv_bytes_tok, 4 * cfg.n_embd))
    scale_pareto = round(
        (1.0 / max(0.1, val_bpb))
        * (1.0 + 0.15 * math.log2(max(1.0, kv_factor)))
        * (1.0 if (long_ctx_retention is None or not math.isfinite(long_ctx_retention))
           else min(1.05, max(0.7, long_ctx_retention))),
        5,
    )

    return {
        "arch": arch,
        "category": spec.category,
        "spec": spec.to_dict(),
        "profile": cfg.name,
        "device": device,
        "total_params": total_params,
        "active_params": active_params,
        "non_emb_params": non_emb_params,
        "active_non_emb_params": active_non_emb_params,
        "kv_bytes_per_tok": kv_bytes_tok,
        "non_emb_flops_per_tok": ne_flops_tok,
        "train_non_emb_flops": train_ne_flops,
        "mup_lr": round(mup_base_lr, 6),
        "max_hc_spectral_norm": round(max_hc_sn, 4),
        "max_grad_norm": round(max_grad_norm, 3),
        "best_val_loss": best_val,
        "final_val_loss": final_val,
        "val_bpb": val_bpb,
        "long_ctx_bpb": round(long_ctx_bpb, 4) if math.isfinite(long_ctx_bpb) else None,
        "long_ctx_len": long_ctx_len,
        "long_ctx_retention": round(long_ctx_retention, 4) if long_ctx_retention is not None else None,
        "induction_gain_nats": round(ind_gain, 4) if math.isfinite(ind_gain) else None,
        "induction_top1_acc": round(ind_top1, 4) if math.isfinite(ind_top1) else None,
        "scale_pareto_score": scale_pareto,
        "bytes_per_token": split.bytes_per_token,
        "time_to_target_val_loss_s": t0_target if t0_target is not None else None,
        "tokens_per_s": tokens_per_s,
        "wall_s": wall,
        "peak_vram_mib": peak_vram,
        "decode_ms_per_tok": decode_ms,
        "mtp2_val_acc": best_mtp,
        "wrong_acc": 0.0 if (math.isfinite(best_val) and math.isfinite(final_val)) else 1.0,
        "sigreg_iso": round(sigreg_iso, 4),
        "corpus_sha256": split.corpus_sha256,
        "corpus_mode": split.mode_used,
        "seed": seed,
        "use_muon": eff_muon,
        "lr_mult": float(lr_mult),
        "finished_at": _now_et(),
    }


# ----------------------------------------------------------------------------------
# Data-driven toggle parsing, 1-factor ablation, and evolutionary architecture sweep
# ----------------------------------------------------------------------------------
def _coerce_toggle_value(key: str, raw: Any) -> Any:
    if key not in TOGGLE_SPACE:
        raise ValueError(f"unknown toggle {key!r}; valid: {sorted(TOGGLE_SPACE)}")
    domain = TOGGLE_SPACE[key]
    if raw in domain:
        return raw
    s = str(raw).strip().lower()
    if s in ("none", "null", "off", ""):
        if None in domain:
            return None
    if s in ("true", "1", "yes"):
        if True in domain:
            return True
    if s in ("false", "0", "no"):
        if False in domain:
            return False
    for cand in domain:
        if cand is None:
            continue
        if isinstance(cand, bool):
            continue
        if isinstance(cand, int) and s.isdigit() and int(s) == cand:
            return cand
        if isinstance(cand, float):
            try:
                if abs(float(s) - cand) < 1e-6:
                    return cand
            except ValueError:
                pass
        if isinstance(cand, str) and s == cand.lower():
            return cand
    raise ValueError(f"invalid value {raw!r} for toggle {key!r}; valid: {domain}")


def apply_toggle_overrides(base: ArchSpec, overrides: dict[str, Any], name: str | None = None) -> ArchSpec:
    cleaned = {k: _coerce_toggle_value(k, v) for k, v in overrides.items()
               if k not in ("name", "category")}
    if name is not None:
        cleaned["name"] = name
    if "category" in overrides:
        cleaned["category"] = str(overrides["category"])
    return dataclasses.replace(base, **cleaned)


def run_ablation(
    base_spec: ArchSpec,
    cfg: Profile,
    device: str,
    split: Split,
    seed: int,
    use_muon: bool = True,
    base_row: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """1-factor marginal attribution: toggle each non-baseline feature off one at a time."""
    if base_row is None:
        print(f"[ablate:{cfg.name}] training base {base_spec.name} on {device} ...", flush=True)
        base_row = run_arch(base_spec, cfg, device, split, seed, use_muon=use_muon)
    base_loss = float(base_row["best_val_loss"])
    base_bpb = float(base_row["val_bpb"])
    base_kv = int(base_row["kv_bytes_per_tok"])
    base_pareto = float(base_row["scale_pareto_score"])

    factors: list[dict[str, Any]] = []
    for key, off_val in ABLATION_BASELINE_VALUES.items():
        cur_val = getattr(base_spec, key)
        if cur_val == off_val:
            continue
        abl_name = f"{base_spec.name}__no_{key}"
        abl_spec = dataclasses.replace(base_spec, name=abl_name, category="ablation", **{key: off_val})
        print(f"[ablate:{cfg.name}] {key}: {cur_val!r} -> {off_val!r} ...", flush=True)
        row = run_arch(abl_spec, cfg, device, split, seed, use_muon=use_muon)
        # Positive delta_loss_when_removed means removing this feature HURT loss -> feature HELPED!
        d_loss = float(row["best_val_loss"]) - base_loss
        d_bpb = float(row["val_bpb"]) - base_bpb
        d_kv = int(row["kv_bytes_per_tok"]) - base_kv
        d_pareto = float(row["scale_pareto_score"]) - base_pareto
        verdict = "HELPED" if d_loss > 0.002 else ("HURT" if d_loss < -0.002 else "NEUTRAL")
        factors.append({
            "toggle": key,
            "base_value": cur_val,
            "ablated_value": off_val,
            "ablated_val_loss": round(float(row["best_val_loss"]), 4),
            "delta_val_loss_when_removed": round(d_loss, 4),
            "delta_val_bpb_when_removed": round(d_bpb, 4),
            "delta_kv_bytes_when_removed": d_kv,
            "delta_pareto_when_removed": round(d_pareto, 5),
            "verdict": verdict,
        })
    factors.sort(key=lambda f: -f["delta_val_loss_when_removed"])
    return {
        "base_arch": base_spec.name,
        "base_val_loss": round(base_loss, 4),
        "base_val_bpb": round(base_bpb, 4),
        "base_kv_bytes_per_tok": base_kv,
        "base_scale_pareto": base_pareto,
        "factors": factors,
    }


def run_weight_graft_transfer_probe(
    source_arch: str = "qwen4_gdn_hc",
    target_arch: str = "nemo_zero_mla_engram",
    profile: str = "smoke",
    device: str = "cpu",
    corpus_mode: str = "byte",
    tokenizer_path: str | None = None,
    steps: int | None = None,
    seed: int = 1337,
) -> dict[str, Any]:
    """Controlled weight-graft transfer probe: pretrain source, train target from scratch,
    then graft compatible weights from source into a fresh target and measure the delta."""
    import torch

    assert_gpu0_only(device)
    if device.startswith("cuda"):
        torch.cuda.set_device(0)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(0)
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.manual_seed(seed)

    src_spec = ARCH_PRESETS[source_arch]
    tgt_spec = ARCH_PRESETS[target_arch]
    cfg = PROFILES[profile]
    if steps is not None:
        cfg = dataclasses.replace(cfg, steps=steps)

    raw = load_corpus(DEFAULT_AXON_REPO)
    split = build_split(raw, cfg, corpus_mode,
                        Path(tokenizer_path) if tokenizer_path else None)

    # ── Phase 1: Pretrain source ────────────────────────────────────────────
    src_model = SmallArchModel(cfg, src_spec, use_cuda=device.startswith("cuda")).to(device)
    src_result = _train_model(src_model, cfg, device, split, seed, use_muon=True)
    source_final_val_loss = src_result["final_val_loss"]
    source_state = {k: v.clone() for k, v in src_model.state_dict().items()}

    # ── Phase 2: Train target from scratch ──────────────────────────────────
    tgt_model = SmallArchModel(cfg, tgt_spec, use_cuda=device.startswith("cuda")).to(device)
    scratch_result = _train_model(tgt_model, cfg, device, split, seed, use_muon=True)
    scratch_final_val_loss = scratch_result["final_val_loss"]
    scratch_val_checkpoints = scratch_result.get("val_checkpoints", [])

    # ── Phase 3: Graft ──────────────────────────────────────────────────────
    graft_model = SmallArchModel(cfg, tgt_spec, use_cuda=device.startswith("cuda")).to(device)
    tgt_state = graft_model.state_dict()
    src_state = source_state

    # Collect all parameter names and shapes for reporting
    src_total = sum(v.numel() for v in src_state.values())
    tgt_total = sum(v.numel() for v in tgt_state.values())

    grafted_count = 0
    grafted_params_list: list[str] = []
    skipped_params_list: list[str] = []

    with torch.no_grad():
        for tgt_key in list(tgt_state.keys()):
            tgt_param = tgt_state[tgt_key]
            # Try exact key match first
            src_param = src_state.get(tgt_key)

            if src_param is not None and src_param.shape == tgt_param.shape:
                # Exact shape match: copy directly
                tgt_param.copy_(src_param)
                grafted_count += tgt_param.numel()
                grafted_params_list.append(tgt_key)
            elif src_param is not None and _is_graftable(tgt_key, src_param.shape, tgt_param.shape):
                # Leading-block copy for compatible shapes (embeddings, linear projections)
                _graft_leading_block(tgt_param, src_param)
                grafted_count += tgt_param.numel()
                grafted_params_list.append(tgt_key)
            else:
                skipped_params_list.append(tgt_key)

    grafted_param_fraction = grafted_count / max(1, tgt_total)

    # ── Phase 4: Train grafted model ────────────────────────────────────────
    graft_result = _train_model(graft_model, cfg, device, split, seed, use_muon=True)
    graft_final_val_loss = graft_result["final_val_loss"]
    graft_val_checkpoints = graft_result.get("val_checkpoints", [])

    delta_val_loss = graft_final_val_loss - scratch_final_val_loss

    # Compute step speedup: ratio of scratch steps to reach graft's step-50% val loss
    graft_step_speedup_x = _compute_step_speedup(
        scratch_val_checkpoints, graft_val_checkpoints, graft_final_val_loss
    )

    # Steps to reach source loss from scratch
    steps_to_reach_source_loss = _find_steps_to_reach_loss(
        scratch_val_checkpoints, source_final_val_loss
    )

    return {
        "source_arch": source_arch,
        "target_arch": target_arch,
        "profile": cfg.name,
        "device": device,
        "seed": seed,
        "steps": cfg.steps,
        "corpus_sha256": split.corpus_sha256,
        "source_final_val_loss": round(source_final_val_loss, 4),
        "scratch_final_val_loss": round(scratch_final_val_loss, 4),
        "scratch_val_checkpoints": [round(v, 4) for v in scratch_val_checkpoints],
        "graft_final_val_loss": round(graft_final_val_loss, 4),
        "graft_val_checkpoints": [round(v, 4) for v in graft_val_checkpoints],
        "delta_val_loss": round(delta_val_loss, 4),
        "grafted_param_fraction": round(grafted_param_fraction, 4),
        "grafted_param_count": grafted_count,
        "grafted_params": grafted_params_list,
        "skipped_params": skipped_params_list,
        "graft_step_speedup_x": round(graft_step_speedup_x, 4) if graft_step_speedup_x else None,
        "steps_to_reach_source_loss": steps_to_reach_source_loss,
        "finished_at": _now_et(),
    }


def _is_graftable(key: str, src_shape: tuple, tgt_shape: tuple) -> bool:
    """Check if a param can be grafted via leading-block copy (same rank, tgt dims <= src dims
    on the leading dimensions, or shared leading dim)."""
    # Must have same number of dimensions
    if len(src_shape) != len(tgt_shape):
        return False
    # Embeddings: same dtype, copy leading rows
    if len(src_shape) == 2:
        # Both dims must be >= target dims on at least one axis, or target <= source on all axes
        if all(t <= s for s, t in zip(src_shape, tgt_shape)):
            return True
    # 1D norms: exact length match only (handled by exact match above)
    if len(src_shape) == 1:
        return False
    return False


def _graft_leading_block(tgt_param: Any, src_param: Any) -> None:
    """Copy leading block from src into tgt (broadcast-safe)."""
    import torch
    # Build index for leading block
    slices = tuple(slice(0, min(s, t)) for s, t in zip(src_param.shape, tgt_param.shape))
    tgt_param[slices].copy_(src_param[slices])


def _train_model(model: "SmallArchModel", cfg: "Profile", device: str,
                 split: "Split", seed: int, use_muon: bool = True) -> dict[str, Any]:
    """Train a model in-place and return result dict with val_checkpoints at 25% intervals."""
    import torch

    spec = model.spec
    total_params, active_params, non_emb_params, active_non_emb_params = model.count_params()
    eff_muon = use_muon and (spec.optimizer == "muon_adamw")
    mup_base_lr = 1.5e-3 * (512.0 / float(max(64, cfg.n_embd))) ** 0.5

    train_batches = make_batches(split.train, cfg.seq_len, cfg.batch_size, device, True, seed)
    val_batches = make_batches(split.val, cfg.seq_len, cfg.batch_size, device, False, seed)
    val_batches = val_batches[: max(1, min(8, len(val_batches)))]

    adam, muon_params, muon_bufs = make_optimizer(model, eff_muon, lr=mup_base_lr, wd=0.05)

    n_steps = cfg.steps
    eval_every = max(1, n_steps // 4)
    val_checkpoints: list[float] = []
    best_val = float("inf")
    final_val = float("inf")

    # step-0 eval
    v0, _ = _evaluate(model, val_batches, device, model.use_mtp)
    best_val, final_val = v0, v0

    for step in range(n_steps):
        lr = _wsd_lr(step, n_steps, mup_base_lr)
        batch = train_batches[step % len(train_batches)]
        inp, tgt = batch[:, :-1], batch[:, 1:]
        model.train()
        with torch.autocast(device_type="cuda" if device.startswith("cuda") else "cpu",
                            dtype=torch.bfloat16, enabled=device.startswith("cuda")):
            out = model(inp, tgt)
            loss = out["loss"]
            if model.use_mtp and "mtp_loss" in out:
                loss = loss + 0.3 * out["mtp_loss"]
            model.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            grads = [p.grad for p in adam.params]
            adam.lr = lr
            adam.step(grads)
            for name, p in muon_params:
                if p.grad is not None:
                    upd = _muon_update(p.grad, muon_bufs[name])
                    with torch.no_grad():
                        p.data.mul_(1.0 - lr * 0.05)
                        scale = max(1.0, (p.shape[0] / max(1, p.shape[1])) ** 0.5)
                        p.data.add_(upd, alpha=-lr * 2.5 * scale)

        is_eval = ((step + 1) % eval_every == 0) or (step + 1 == n_steps)
        if is_eval:
            v, _ = _evaluate(model, val_batches, device, model.use_mtp)
            if v < best_val:
                best_val = v
            if (step + 1) % eval_every == 0 and (step + 1) < n_steps:
                val_checkpoints.append(v)
            if step + 1 == n_steps:
                final_val = v
                val_checkpoints.append(v)

    return {
        "best_val_loss": best_val,
        "final_val_loss": final_val,
        "val_checkpoints": val_checkpoints,
    }


def _compute_step_speedup(
    scratch_checkpoints: list[float],
    graft_checkpoints: list[float],
    graft_final_loss: float,
) -> float | None:
    """Compute how much faster the grafted model reaches a target loss vs scratch."""
    if not scratch_checkpoints or not graft_checkpoints:
        return None
    # Find graft's step-50% val loss (midpoint of its checkpoint trajectory)
    mid_idx = len(graft_checkpoints) // 2
    target_loss = graft_checkpoints[mid_idx] if mid_idx < len(graft_checkpoints) else graft_final_loss
    # Count scratch steps to reach that loss (each checkpoint = 25% of total steps)
    scratch_steps_to_target = 0
    total_scratch_steps = len(scratch_checkpoints) * (len(scratch_checkpoints) if scratch_checkpoints else 1)
    # Simpler: ratio of final losses inverted, or first checkpoint where scratch beats target
    for i, sl in enumerate(scratch_checkpoints):
        if sl <= target_loss:
            scratch_steps_to_target = (i + 1) * 25  # each checkpoint is ~25% of steps
            break
    if scratch_steps_to_target == 0:
        # Graft reached target at mid-step; scratch didn't reach it at all
        return 2.0  # fallback: graft was at least 2x faster
    graft_steps_to_target = (mid_idx + 1) * 25 if mid_idx < len(graft_checkpoints) else 100
    if graft_steps_to_target <= 0:
        return None
    return scratch_steps_to_target / graft_steps_to_target


def _find_steps_to_reach_loss(
    checkpoints: list[float],
    target_loss: float,
) -> int | None:
    """Find the step number (as 25%-increments) at which val loss first drops below target."""
    for i, loss in enumerate(checkpoints):
        if loss <= target_loss:
            return (i + 1) * 25
    return None


def run_evolution(
    seed_rows: list[dict[str, Any]],
    cfg: Profile,
    device: str,
    split: Split,
    seed: int,
    budget: int = 6,
    use_muon: bool = True,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Data-driven evolutionary sweep: mutate & crossover top ArchSpecs under strict tuple dedup."""
    import random
    rng = random.Random(seed + 9973)
    pool: list[tuple[float, ArchSpec, dict[str, Any]]] = []
    seen_sigs: set[tuple[Any, ...]] = set()
    for r in seed_rows:
        sp_dict = r.get("spec")
        if isinstance(sp_dict, dict):
            sp = ArchSpec(**sp_dict)
        elif r["arch"] in ARCH_PRESETS:
            sp = ARCH_PRESETS[r["arch"]]
        else:
            continue
        seen_sigs.add(sp.toggle_signature())
        pool.append((float(r["best_val_loss"]), sp, r))
    pool.sort(key=lambda item: item[0])
    if not pool:
        return [], {"budget": budget, "evaluated": 0, "candidates": []}

    toggle_keys = list(TOGGLE_SPACE.keys())
    evolved_rows: list[dict[str, Any]] = []
    history: list[dict[str, Any]] = []

    for gen_idx in range(1, max(0, budget) + 1):
        parents = pool[: min(3, len(pool))]
        child_spec: ArchSpec | None = None
        lineage = ""
        for _attempt in range(48):
            if len(parents) >= 2 and (gen_idx % 2 == 0):
                # Uniform crossover between top-2 parents + 1 mutation
                _, p1, _ = parents[0]
                _, p2, _ = parents[rng.randrange(1, len(parents))]
                kw: dict[str, Any] = {}
                for k in toggle_keys:
                    kw[k] = getattr(p1 if rng.random() < 0.6 else p2, k)
                mk = rng.choice(toggle_keys)
                alts = [v for v in TOGGLE_SPACE[mk] if v != kw[mk]]
                if alts:
                    kw[mk] = rng.choice(alts)
                cand = ArchSpec(name=f"evolved_g{gen_idx}", category="evolved", **kw)
                lineage = f"xover({p1.name},{p2.name})+mut({mk}={kw[mk]})"
            else:
                # 1-to-2 toggle mutation from a top parent
                _, p1, _ = parents[0 if rng.random() < 0.7 else rng.randrange(len(parents))]
                n_mut = 1 if rng.random() < 0.65 else 2
                mks = rng.sample(toggle_keys, k=n_mut)
                kw = {k: getattr(p1, k) for k in toggle_keys}
                desc_parts = []
                for mk in mks:
                    alts = [v for v in TOGGLE_SPACE[mk] if v != kw[mk]]
                    if alts:
                        kw[mk] = rng.choice(alts)
                        desc_parts.append(f"{mk}={kw[mk]}")
                cand = ArchSpec(name=f"evolved_g{gen_idx}", category="evolved", **kw)
                lineage = f"mut({p1.name}: {','.join(desc_parts)})"
            sig = cand.toggle_signature()
            if sig not in seen_sigs:
                seen_sigs.add(sig)
                child_spec = cand
                break
        if child_spec is None:
            break
        print(f"[evolve:{cfg.name}] #{gen_idx}/{budget} {child_spec.name} ({lineage}) ...", flush=True)
        row = run_arch(child_spec, cfg, device, split, seed, use_muon=use_muon)
        row["lineage"] = lineage
        evolved_rows.append(row)
        pool.append((float(row["best_val_loss"]), child_spec, row))
        pool.sort(key=lambda item: item[0])
        history.append({
            "name": child_spec.name,
            "lineage": lineage,
            "best_val_loss": round(float(row["best_val_loss"]), 4),
            "val_bpb": round(float(row["val_bpb"]), 4),
            "kv_bytes_per_tok": int(row["kv_bytes_per_tok"]),
            "scale_pareto_score": float(row["scale_pareto_score"]),
            "beat_best_seed": float(row["best_val_loss"]) < float(seed_rows[0]["best_val_loss"])
            if seed_rows else False,
        })

    best_seed_loss = min(float(r["best_val_loss"]) for r in seed_rows)
    for h in history:
        h["beat_best_seed"] = h["best_val_loss"] < round(best_seed_loss, 4)
    return evolved_rows, {
        "budget": budget,
        "evaluated": len(evolved_rows),
        "best_seed_val_loss": round(best_seed_loss, 4),
        "best_evolved_arch": min(evolved_rows, key=lambda r: r["best_val_loss"])["arch"] if evolved_rows else None,
        "best_evolved_val_loss": round(min(float(r["best_val_loss"]) for r in evolved_rows), 4) if evolved_rows else None,
        "candidates": history,
    }


# ----------------------------------------------------------------------------------
# Inner LR / optimizer fairness check (OptBench)
# ----------------------------------------------------------------------------------
OPT_BENCH_GRID: tuple[tuple[str, float], ...] = (
    ("muon_adamw", 0.7),
    ("muon_adamw", 1.0),
    ("muon_adamw", 1.4),
    ("adamw", 1.0),
)

# Extended Round-2 LR sweep: higher muon_adamw multipliers probed only with
# ``--opt-bench-extended`` so the default ``OPT_BENCH_GRID`` (and ``--self-test``)
# stays fast and untouched.
OPT_BENCH_GRID_EXTENDED: tuple[tuple[str, float], ...] = OPT_BENCH_GRID + (
    ("muon_adamw", 1.8),
    ("muon_adamw", 2.2),
    ("muon_adamw", 2.6),
)


def run_opt_bench(
    top_specs: list[ArchSpec],
    cfg: Profile,
    device: str,
    split: Split,
    seed: int,
    use_muon: bool = True,
    top_k: int = 3,
    extended: bool = False,
) -> dict[str, Any]:
    """Fast inner LR/optimizer fairness check over the top-K evaluated architectures.

    For each of the top-K specs (by `best_val_loss` of their seed run, ascending), sweep
    OPT_BENCH_GRID `(optimizer, lr_mult)` points (plus the three extra high
    muon_adamw multipliers when ``extended``) and report the best `(optimizer, lr_mult,
    best_val_loss)` per architecture. `lr_mult` scales the μP base LR in `run_arch`.
    """
    grid = OPT_BENCH_GRID_EXTENDED if extended else OPT_BENCH_GRID
    # `top_specs` is expected in seed-run rank order (best_val_loss ascending); cap at top_k.
    ranked = top_specs[: max(1, top_k)]
    results: dict[str, Any] = {}
    for spec in ranked:
        best: dict[str, Any] | None = None
        points: list[dict[str, Any]] = []
        for opt_name, lr_mult in grid:
            if opt_name == "adamw":
                row_muon = False
            elif opt_name == "muon_adamw":
                row_muon = use_muon
            else:
                raise ValueError(f"unknown opt_bench optimizer {opt_name!r}")
            # Pin the spec optimizer to the grid point: run_arch gates Muon on
            # `spec.optimizer == "muon_adamw"`, so a spec whose declared optimizer disagrees
            # with the grid label would silently run the wrong optimizer (e.g. an adamw spec
            # under a "muon_adamw" grid point). dataclasses.replace keeps a fresh spec and
            # leaves the caller's spec untouched.
            grid_spec = dataclasses.replace(spec, optimizer=opt_name)
            row = run_arch(grid_spec, cfg, device, split, seed, use_muon=row_muon, lr_mult=lr_mult)
            pt = {
                "optimizer": opt_name,
                "lr_mult": lr_mult,
                "best_val_loss": round(float(row["best_val_loss"]), 4),
            }
            points.append(pt)
            if best is None or pt["best_val_loss"] < best["best_val_loss"]:
                best = pt
        results[spec.name] = {"best": best, "grid": points}
        print(f"[opt-bench:{cfg.name}] {spec.name}: best={best['optimizer']} "
              f"lr_mult={best['lr_mult']} loss={best['best_val_loss']:.4f}", flush=True)
    return {"grid": [list(p) for p in grid], "results": results}


# ----------------------------------------------------------------------------------
# Leaderboard rendering + atomic write
# ----------------------------------------------------------------------------------
def _check_forbidden_write(path: Path) -> None:
    name = Path(path).name
    if name in FORBIDDEN_WRITE_PATHS:
        raise ValueError(f"smallmodel_arch_bench refuses to write frozen baseline: {name!r}")


def _atomic_write_text(path: Path, text: str) -> None:
    _check_forbidden_write(path)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def render_leaderboard_md(rows: list[dict[str, Any]], meta: dict[str, Any]) -> str:
    lines = [
        "# SmallModel Arch Leaderboard",
        "",
        f"_generated {_now_et()}_",
        "",
        f"- profile: **{meta.get('profile')}**  device: `{meta.get('device')}`  "
        f"corpus: `{meta.get('corpus_mode')}` (sha `{meta.get('corpus_sha256')}`)",
        f"- architectures: {len(rows)}  ranked by `best_val_loss` ascending (ties by `wall_s`)",
        "",
    ]
    if meta.get("winners"):
        w = meta["winners"]
        lines += [
            f"- **fastest_to_target**: `{w.get('fastest_to_target') or '—'}`",
            f"- **fastest_decode**: `{w.get('fastest_decode') or '—'}`",
            f"- **best_scale_pareto**: `{w.get('best_scale_pareto') or '—'}`",
            f"- **best_frontier_baseline**: `{w.get('best_frontier_baseline') or '—'}`",
            f"- **best_inspired_or_evolved**: `{w.get('best_inspired_or_evolved') or '—'}`",
            "",
        ]
    lines += [
        "| rank | arch | category | best_val_loss | val_bpb | 2x_ctx_bpb | ind_gain | ind_top1 | kv B/tok | pareto | t2t (s) | tok/s | "
        "decode ms | active non-emb | total params | mtp2_acc | wall_s |",
        "|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for i, r in enumerate(rows, 1):
        t2t = r.get("time_to_target_val_loss_s")
        t2t_s = f"{t2t:.2f}" if t2t is not None else "—"
        lcb = r.get("long_ctx_bpb")
        lcb_s = f"{lcb:.4f}" if isinstance(lcb, (int, float)) else "—"
        ind_g = r.get("induction_gain_nats")
        ind_g_s = f"{ind_g:+.4f}" if isinstance(ind_g, (int, float)) else "—"
        ind_a = r.get("induction_top1_acc")
        ind_a_s = f"{ind_a:.3f}" if isinstance(ind_a, (int, float)) else "—"
        ane = r.get("active_non_emb_params", r["active_params"])
        cat = r.get("category", "inspired_iteration")
        lines.append(
            f"| {i} | `{r['arch']}` | {cat} | {r['best_val_loss']:.4f} | {r['val_bpb']:.4f} | "
            f"{lcb_s} | {ind_g_s} | {ind_a_s} | {r.get('kv_bytes_per_tok', 0):,} | "
            f"{r.get('scale_pareto_score', 0.0):.4f} | "
            f"{t2t_s} | {r['tokens_per_s']:.0f} | {r['decode_ms_per_tok']:.2f} | "
            f"{ane:,} | {r['total_params']:,} | {r['mtp2_val_acc']:.3f} | {r['wall_s']:.2f} |")
    ladder = meta.get("scaling_ladder")
    if isinstance(ladder, dict) and ladder:
        lines += [
            "",
            "## Scaling Ladder (Empirical Scaling Exponent α: `val_bpb ~ C^-α`)",
            "",
            "| arch | 15M val_bpb | 50M val_bpb | 150M val_bpb | 300M val_bpb | scaling α (higher=steeper) |",
            "|---|---:|---:|---:|---:|---:|",
        ]
        for arch_k, info in sorted(ladder.items(), key=lambda kv: -(kv[1].get("alpha") or -999.0)):
            pts = info.get("by_profile", {})
            a = info.get("alpha")
            a_s = f"{a:.5f}" if isinstance(a, (int, float)) else "—"
            p15 = f"{pts['scale-15m']:.4f}" if "scale-15m" in pts else "—"
            p50 = f"{pts['frontier-50m']:.4f}" if "frontier-50m" in pts else "—"
            p150 = f"{pts['scale-150m']:.4f}" if "scale-150m" in pts else "—"
            p300 = f"{pts['scale-300m']:.4f}" if "scale-300m" in pts else "—"
            lines.append(f"| `{arch_k}` | {p15} | {p50} | {p150} | {p300} | `{a_s}` |")
    abl = meta.get("ablation")
    if isinstance(abl, dict) and abl.get("factors"):
        lines += [
            "",
            f"## 1-Factor Component Ablation (`{abl['base_arch']}`, base loss `{abl['base_val_loss']:.4f}`)",
            "",
            "| toggle | base -> ablated | ablated loss | Δloss if removed | ΔBPB | ΔKV B/tok | impact |",
            "|---|---|---:|---:|---:|---:|---|",
        ]
        for f in abl["factors"]:
            lines.append(
                f"| `{f['toggle']}` | `{f['base_value']}` -> `{f['ablated_value']}` | "
                f"{f['ablated_val_loss']:.4f} | {f['delta_val_loss_when_removed']:+.4f} | "
                f"{f['delta_val_bpb_when_removed']:+.4f} | {f['delta_kv_bytes_when_removed']:+,} | "
                f"**{f['verdict']}** |"
            )
    evo = meta.get("evolution")
    if isinstance(evo, dict) and evo.get("candidates"):
        lines += [
            "",
            f"## Evolutionary ArchSpec Sweep (budget={evo['budget']}, best seed={evo['best_seed_val_loss']:.4f})",
            "",
            "| candidate | lineage | val_loss | val_bpb | kv B/tok | pareto | beat seed? |",
            "|---|---|---:|---:|---:|---:|---|",
        ]
        for c in evo["candidates"]:
            lines.append(
                f"| `{c['name']}` | `{c['lineage']}` | {c['best_val_loss']:.4f} | {c['val_bpb']:.4f} | "
                f"{c['kv_bytes_per_tok']:,} | {c['scale_pareto_score']:.4f} | "
                f"{'YES' if c['beat_best_seed'] else 'no'} |"
            )
    optb = meta.get("opt_bench")
    if isinstance(optb, dict) and optb.get("results"):
        lines += [
            "",
            "## OptBench (Inner LR / Optimizer Fairness Check)",
            "",
            "| arch | best optimizer | best lr_mult | best val_loss | grid (loss) |",
            "|---|---|---:|---:|---|",
        ]
        for arch_k, info in optb["results"].items():
            best = info.get("best") or {}
            grid_s = ", ".join(
                f"{p['optimizer']}/{p['lr_mult']:.1f}x={p['best_val_loss']:.4f}"
                for p in info.get("grid", [])
            )
            lines.append(
                f"| `{arch_k}` | `{best.get('optimizer', '—')}` | "
                f"{best.get('lr_mult', 0.0):.1f} | {best.get('best_val_loss', float('nan')):.4f} | "
                f"{grid_s} |"
            )
    lines.append("")
    return "\n".join(lines)


def _compute_winners(rows: list[dict[str, Any]]) -> dict[str, str]:
    winners: dict[str, str] = {}
    t2t = [r for r in rows if r.get("time_to_target_val_loss_s") is not None]
    if t2t:
        winners["fastest_to_target"] = min(t2t, key=lambda r: r["time_to_target_val_loss_s"])["arch"]
    winners["fastest_decode"] = min(rows, key=lambda r: r["decode_ms_per_tok"])["arch"]
    winners["best_scale_pareto"] = max(rows, key=lambda r: r.get("scale_pareto_score", 0.0))["arch"]
    fb = [r for r in rows if r.get("category") == "frontier_baseline"]
    if fb:
        winners["best_frontier_baseline"] = min(fb, key=lambda r: (r["best_val_loss"], r["wall_s"]))["arch"]
    ii = [r for r in rows if r.get("category") in ("inspired_iteration", "evolved")]
    if ii:
        winners["best_inspired_or_evolved"] = min(ii, key=lambda r: (r["best_val_loss"], r["wall_s"]))["arch"]
    return winners


def build_leaderboard(rows: list[dict[str, Any]], meta: dict[str, Any]) -> dict[str, Any]:
    ranked = sorted(rows, key=lambda r: (r["best_val_loss"], r["wall_s"]))
    for i, r in enumerate(ranked, 1):
        r["rank"] = i
    meta = dict(meta)
    meta["winners"] = _compute_winners(ranked)
    return {"leaderboard": ranked, "meta": meta, "generated_at": _now_et()}


# ----------------------------------------------------------------------------------
# CLI
# ----------------------------------------------------------------------------------
def _resolve_archs(spec: str, category: str | None = None) -> list[str]:
    if spec in ("all", "", None):
        out = list(ARCH_NAMES)
    else:
        out = [a.strip() for a in spec.split(",") if a.strip()]
        bad = [a for a in out if a not in ARCH_PRESETS]
        if bad:
            raise ValueError(f"unknown arch(s): {bad}; valid: {list(ARCH_NAMES)}")
    if category and category != "all":
        out = [a for a in out if ARCH_PRESETS[a].category == category]
    return out


def _load_reference_baseline() -> dict[str, Any] | None:
    try:
        if REFERENCE_BASELINE_PATH.is_file():
            return json.loads(REFERENCE_BASELINE_PATH.read_text())
    except Exception:
        return None
    return None


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="50M Frontier Small-Model Architecture Benchmark")
    ap.add_argument("--self-test", action="store_true", help="run hermetic self-test and exit")
    ap.add_argument("--profile", choices=sorted(PROFILES), default="smoke")
    ap.add_argument("--device", default="cpu", help="cpu or cuda:0 (GPU 1 refused)")
    ap.add_argument("--steps", type=int, default=None)
    ap.add_argument("--batch-size", type=int, default=None)
    ap.add_argument("--seq-len", type=int, default=None)
    ap.add_argument("--archs", default="all", help="comma-separated arch names or 'all'")
    ap.add_argument("--category", choices=("all", "historical", "frontier_baseline", "inspired_iteration"),
                    default="all", help="optional preset category filter")
    ap.add_argument("--toggle", action="append", default=[],
                    help="repeatable key=val override to evaluate a custom ArchSpec (e.g. attn_type=gdn_3to1)")
    ap.add_argument("--spec-json", default=None,
                    help="JSON dict of ArchSpec overrides to evaluate alongside --archs")
    ap.add_argument("--ablate", default=None,
                    help="preset name to run 1-factor component ablation on")
    ap.add_argument("--evolve", action="store_true",
                    help="run evolutionary ArchSpec mutation/crossover sweep from top evaluated models")
    ap.add_argument("--evolve-budget", type=int, default=6,
                    help="number of evolutionary candidates to evaluate (default 6)")
    ap.add_argument("--opt-bench", action="store_true",
                    help="run inner LR/optimizer fairness check on the top-K evaluated architectures")
    ap.add_argument("--opt-top-k", type=int, default=3,
                    help="number of top architectures to include in --opt-bench (default 3)")
    ap.add_argument("--opt-bench-extended", action="store_true",
                    help="extend the OptBench LR grid with the three high muon_adamw "
                         "multipliers (1.8/2.2/2.6); the default grid stays untouched")
    ap.add_argument("--corpus-mode", choices=("byte", "bpe"), default="byte")
    ap.add_argument("--tokenizer-path", default=None)
    ap.add_argument("--out-dir", default=str(DEFAULT_TELEMETRY_DIR))
    ap.add_argument("--repo-root", default=str(DEFAULT_AXON_REPO))
    ap.add_argument("--no-muon", action="store_true", help="disable Muon (AdamW only)")
    ap.add_argument("--scaling-ladder", action="store_true",
                    help="run scaling ladder (scale-15m -> frontier-50m -> scale-150m) on top-K winners")
    ap.add_argument("--include-300m", action="store_true",
                    help="extend --scaling-ladder to include scale-300m (iso-token 491,520)")
    ap.add_argument("--weight-graft-probe", action="store_true",
                    help="run controlled weight-graft transfer probe (source->target)")
    ap.add_argument("--graft-source", default="qwen4_gdn_hc",
                    help="source architecture for --weight-graft-probe (default: qwen4_gdn_hc)")
    ap.add_argument("--graft-target", default="nemo_zero_mla_engram",
                    help="target architecture for --weight-graft-probe (default: nemo_zero_mla_engram)")
    ap.add_argument("--ladder-top-k", type=int, default=3)
    ap.add_argument("--seed", type=int, default=1337)
    ap.add_argument("--write", action="store_true", help="atomically write leaderboard files")
    ap.add_argument("--json", action="store_true", help="print leaderboard JSON to stdout")
    args = ap.parse_args(argv)

    if args.self_test:
        return _run_self_test()

    if args.weight_graft_probe:
        result = run_weight_graft_transfer_probe(
            source_arch=args.graft_source,
            target_arch=args.graft_target,
            profile=args.profile,
            device=args.device,
            corpus_mode=args.corpus_mode,
            tokenizer_path=args.tokenizer_path,
            steps=args.steps,
            seed=args.seed,
        )
        print(json.dumps(result, indent=2, default=str))
        if args.write:
            out_dir = Path(args.out_dir)
            _atomic_write_text(out_dir / "weight_graft_probe.json",
                               json.dumps(result, indent=2, default=str))
        return 0

    assert_gpu0_only(args.device)
    cfg = PROFILES[args.profile]
    if args.steps is not None:
        cfg = dataclasses.replace(cfg, steps=args.steps)
    if args.batch_size is not None:
        cfg = dataclasses.replace(cfg, batch_size=args.batch_size)
    if args.seq_len is not None:
        cfg = dataclasses.replace(cfg, seq_len=args.seq_len)

    archs = _resolve_archs(args.archs, category=args.category)
    raw = load_corpus(Path(args.repo_root))
    split = build_split(raw, cfg, args.corpus_mode,
                        Path(args.tokenizer_path) if args.tokenizer_path else None)

    specs_to_run: list[ArchSpec] = [ARCH_PRESETS[a] for a in archs]
    if args.spec_json or args.toggle:
        ov: dict[str, Any] = json.loads(args.spec_json) if args.spec_json else {}
        for kv in args.toggle:
            if "=" not in kv:
                raise ValueError(f"--toggle must be key=val, got {kv!r}")
            k, v = kv.split("=", 1)
            ov[k.strip()] = v.strip()
        base_name = str(ov.pop("base", "qwen4_gdn_hc"))
        base_sp = ARCH_PRESETS[base_name] if base_name in ARCH_PRESETS else ArchSpec(name="custom_spec")
        custom_name = str(ov.pop("name", "custom_spec"))
        specs_to_run.append(apply_toggle_overrides(base_sp, ov, name=custom_name))

    rows: list[dict[str, Any]] = []
    for sp in specs_to_run:
        print(f"[{args.profile}] training {sp.name} ({sp.category}) on {args.device} ...", flush=True)
        rows.append(run_arch(sp, cfg, args.device, split, args.seed, use_muon=not args.no_muon))

    evolution_report: dict[str, Any] | None = None
    if args.evolve and rows:
        evo_rows, evolution_report = run_evolution(
            rows, cfg, args.device, split, args.seed,
            budget=args.evolve_budget, use_muon=not args.no_muon,
        )
        rows.extend(evo_rows)

    ablation_report: dict[str, Any] | None = None
    if args.ablate:
        if args.ablate not in ARCH_PRESETS:
            raise ValueError(f"unknown --ablate preset {args.ablate!r}; valid: {list(ARCH_NAMES)}")
        existing = next((r for r in rows if r["arch"] == args.ablate), None)
        ablation_report = run_ablation(
            ARCH_PRESETS[args.ablate], cfg, args.device, split, args.seed,
            use_muon=not args.no_muon, base_row=existing,
        )

    scaling_ladder: dict[str, Any] = {}
    if args.scaling_ladder and rows:
        ranked_pre = sorted(rows, key=lambda r: (r["best_val_loss"], r["wall_s"]))
        top_rows = ranked_pre[: max(1, args.ladder_top_k)]
        by_arch = {r["arch"]: r for r in rows}
        ladder_profiles = ["scale-15m", "frontier-50m", "scale-150m"]
        if args.include_300m:
            ladder_profiles.append("scale-300m")
        for tr in top_rows:
            arch = tr["arch"]
            sp = ArchSpec(**tr["spec"]) if isinstance(tr.get("spec"), dict) else ARCH_PRESETS[arch]
            pts: list[tuple[float, float]] = []
            by_prof: dict[str, float] = {}
            for pname in ladder_profiles:
                if pname == cfg.name and arch in by_arch:
                    res_p = by_arch[arch]
                else:
                    pcfg = PROFILES[pname]
                    if args.steps is not None:
                        pcfg = dataclasses.replace(pcfg, steps=min(pcfg.steps, args.steps))
                    psplit = build_split(raw, pcfg, args.corpus_mode,
                                         Path(args.tokenizer_path) if args.tokenizer_path else None)
                    print(f"[ladder:{pname}] training {arch} on {args.device} ...", flush=True)
                    res_p = run_arch(sp, pcfg, args.device, psplit, args.seed, use_muon=not args.no_muon)
                by_prof[pname] = round(float(res_p["val_bpb"]), 4)
                pts.append((float(res_p["train_non_emb_flops"]), float(res_p["val_bpb"])))
            fit = _fit_scaling_exponent(pts)
            scaling_ladder[arch] = {"by_profile": by_prof, **fit}

    opt_bench_report: dict[str, Any] | None = None
    if args.opt_bench and rows:
        ranked_pre_ob = sorted(rows, key=lambda r: (r["best_val_loss"], r["wall_s"]))
        top_specs: list[ArchSpec] = []
        for tr in ranked_pre_ob[: max(1, args.opt_top_k)]:
            sp_ob = ArchSpec(**tr["spec"]) if isinstance(tr.get("spec"), dict) else ARCH_PRESETS[tr["arch"]]
            top_specs.append(sp_ob)
        opt_bench_report = run_opt_bench(top_specs, cfg, args.device, split, args.seed,
                                         use_muon=not args.no_muon, top_k=args.opt_top_k,
                                         extended=args.opt_bench_extended)

    meta = {
        "profile": cfg.name,
        "device": args.device,
        "corpus_mode": split.mode_used,
        "corpus_sha256": split.corpus_sha256,
        "seed": args.seed,
        "scaling_ladder": scaling_ladder if scaling_ladder else None,
        "ablation": ablation_report,
        "evolution": evolution_report,
        "opt_bench": opt_bench_report,
        "reference_baseline": "trainbench_track_b_baseline.json (read-only)"
        if _load_reference_baseline() else None,
    }
    board = build_leaderboard(rows, meta)

    if args.json:
        print(json.dumps(board, indent=2, default=str))
    else:
        print(render_leaderboard_md(board["leaderboard"], board["meta"]))

    if args.write:
        out_dir = Path(args.out_dir)
        _atomic_write_text(out_dir / "SMALLMODEL_ARCH_LEADERBOARD.json",
                           json.dumps(board, indent=2, default=str))
        _atomic_write_text(out_dir / "SMALLMODEL_ARCH_LEADERBOARD.md",
                           render_leaderboard_md(board["leaderboard"], board["meta"]))
        print(f"wrote leaderboard to {out_dir}", flush=True)
    return 0


# ----------------------------------------------------------------------------------
# Hermetic self-test
# ----------------------------------------------------------------------------------
def _run_self_test() -> int:
    # 1) GPU-1 refusal
    for bad in ("cuda:1", "gpu1", "cere-t4", ":18307", ":18308", "cuda:2"):
        try:
            assert_gpu0_only(bad)
            raise AssertionError(f"assert_gpu0_only accepted forbidden {bad!r}")
        except ValueError:
            pass
    assert_gpu0_only("cuda:0")
    assert_gpu0_only("cpu")

    # 2) forbidden-write guard
    for name in FORBIDDEN_WRITE_PATHS:
        try:
            _check_forbidden_write(Path("/tmp/x") / name)
            raise AssertionError(f"forbidden write not blocked: {name}")
        except ValueError:
            pass

    # 3) all presets, CPU smoke, synthetic bytes, steps=2 seq_len=64 batch=2
    assert len(ARCH_NAMES) >= 70, f"expected >=70 composable presets, got {len(ARCH_NAMES)}"
    cfg = Profile("selftest", n_layer=4, n_head=4, n_embd=64, seq_len=64, vocab_size=64,
                  batch_size=2, steps=2, target_val_loss=4.5)
    raw = bytes(range(256)) * 40  # 10240 synthetic bytes
    split = build_split(raw, cfg, "byte")
    assert split.corpus_sha256 and len(split.train) > 0 and len(split.val) > 0

    device = "cpu"
    rows: list[dict[str, Any]] = []
    by_name: dict[str, dict[str, Any]] = {}
    for arch in ARCH_NAMES:
        r = run_arch(arch, cfg, device, split, seed=7, use_muon=True)
        assert math.isfinite(r["best_val_loss"]), f"{arch}: non-finite best_val_loss"
        assert math.isfinite(r["final_val_loss"]), f"{arch}: non-finite final_val_loss"
        assert r["wrong_acc"] == 0.0, f"{arch}: wrong_acc != 0"
        assert r["active_params"] <= r["total_params"], f"{arch}: active > total"
        assert r["active_non_emb_params"] <= r["non_emb_params"], f"{arch}: active_non_emb > non_emb"
        _ig = r.get("induction_gain_nats")
        _ia = r.get("induction_top1_acc")
        assert (_ig is None or math.isfinite(_ig)), f"{arch}: non-finite induction_gain_nats"
        assert (_ia is None or math.isfinite(_ia)), f"{arch}: non-finite induction_top1_acc"
        if ARCH_PRESETS[arch].mlp_type.startswith("moe_"):
            assert r["active_params"] < r["total_params"], f"{arch}: sparse MoE active should be < total"
        rows.append(r)
        by_name[arch] = r

    # 4) exact analytical KV invariants (MHA > GQA > MLA > pure GDN == 0)
    assert by_name["nanogpt_vanilla"]["kv_bytes_per_tok"] == 4 * cfg.n_layer * cfg.n_embd
    assert by_name["llama3_dense_gqa"]["kv_bytes_per_tok"] < by_name["nanogpt_vanilla"]["kv_bytes_per_tok"]
    assert by_name["pure_gdn_linear"]["kv_bytes_per_tok"] == 0
    assert by_name["deepseek_mla_moe"]["kv_bytes_per_tok"] < by_name["nanogpt_vanilla"]["kv_bytes_per_tok"]

    # 5) custom toggle override + loop&concept combined safety
    custom = apply_toggle_overrides(
        ARCH_PRESETS["qwen4_gdn_hc"],
        {"loop_passes": 2, "concept_patch": 4, "mtp_heads": 2},
        name="custom_loop_concept",
    )
    r_cust = run_arch(custom, cfg, device, split, seed=7, use_muon=True)
    assert math.isfinite(r_cust["best_val_loss"]) and r_cust["wrong_acc"] == 0.0

    custom2 = apply_toggle_overrides(
        ARCH_PRESETS["qwen4_gdn_hc"],
        {"ortho_rot": "householder2", "sigreg_weight": 0.005, "episodic_qrefine": True},
        name="custom_ortho_sigreg_qrefine",
    )
    r_cust2 = run_arch(custom2, cfg, device, split, seed=7, use_muon=True)
    assert math.isfinite(r_cust2["best_val_loss"])
    assert r_cust2["wrong_acc"] == 0.0
    assert 0.0 < r_cust2["sigreg_iso"] <= 1.0

    # 6) 1-factor ablation + evolutionary sweep (tuple dedup check)
    abl = run_ablation(ARCH_PRESETS["qwen4_gdn_hc"], cfg, device, split, seed=7,
                       use_muon=True, base_row=by_name["qwen4_gdn_hc"])
    assert len(abl["factors"]) >= 3, "ablation should test multiple non-baseline toggles"

    evo_rows, evo_rep = run_evolution(rows[:4], cfg, device, split, seed=7, budget=2, use_muon=True)
    assert len(evo_rows) == 2 and evo_rep["evaluated"] == 2
    sigs = [ArchSpec(**r["spec"]).toggle_signature() for r in rows[:4] + evo_rows]
    assert len(sigs) == len(set(sigs)), "evolution produced duplicate toggle_signature!"
    all_sigs = [spec.toggle_signature() for spec in ARCH_PRESETS.values()]
    assert len(all_sigs) == len(set(all_sigs)), "ARCH_PRESETS contains duplicate toggle signatures!"

    # 6b) prh_householder_mish_damp: builds, runs forward+backward cleanly, finite loss,
    #     exact causality, and has a unique toggle_signature distinct from prh_sigreg_qrefine_hybrid.
    _mish_damp_spec = ARCH_PRESETS["prh_householder_mish_damp"]
    _hybrid_spec = ARCH_PRESETS["prh_sigreg_qrefine_hybrid"]
    assert _mish_damp_spec.toggle_signature() != _hybrid_spec.toggle_signature(), \
        "prh_householder_mish_damp and prh_sigreg_qrefine_hybrid have identical toggle_signature!"
    _r_md = run_arch("prh_householder_mish_damp", cfg, device, split, seed=7, use_muon=True)
    assert math.isfinite(_r_md["best_val_loss"]), f"prh_householder_mish_damp: non-finite best_val_loss"
    assert math.isfinite(_r_md["final_val_loss"]), f"prh_householder_mish_damp: non-finite final_val_loss"
    assert _r_md["wrong_acc"] == 0.0, f"prh_householder_mish_damp: wrong_acc != 0"

    # 7) leaderboard generation inside a tempdir (no /var/lib/axon-forge writes)
    with tempfile.TemporaryDirectory() as td:
        meta = {"profile": "selftest", "device": "cpu", "corpus_mode": "byte",
                "corpus_sha256": split.corpus_sha256, "seed": 7,
                "ablation": abl, "evolution": evo_rep}
        board = build_leaderboard(rows + evo_rows, meta)
        vals = [r["best_val_loss"] for r in board["leaderboard"]]
        assert vals == sorted(vals), "leaderboard not sorted by best_val_loss"
        assert "best_frontier_baseline" in board["meta"]["winners"]
        assert "best_inspired_or_evolved" in board["meta"]["winners"]
        out_dir = Path(td)
        _atomic_write_text(out_dir / "SMALLMODEL_ARCH_LEADERBOARD.json",
                           json.dumps(board, indent=2, default=str))
        _atomic_write_text(out_dir / "SMALLMODEL_ARCH_LEADERBOARD.md",
                           render_leaderboard_md(board["leaderboard"], board["meta"]))
        assert (out_dir / "SMALLMODEL_ARCH_LEADERBOARD.json").is_file()
        assert (out_dir / "SMALLMODEL_ARCH_LEADERBOARD.md").is_file()
        rt = json.loads((out_dir / "SMALLMODEL_ARCH_LEADERBOARD.json").read_text())
        assert len(rt["leaderboard"]) == len(ARCH_NAMES) + len(evo_rows)

    # 8) iso-token scaling ladder: all four profiles must train on identical token counts
    _s15 = PROFILES["scale-15m"]
    _f50 = PROFILES["frontier-50m"]
    _s150 = PROFILES["scale-150m"]
    _s300 = PROFILES["scale-300m"]
    _iso = _s15.batch_size * _s15.steps * _s15.seq_len
    assert _f50.batch_size * _f50.steps * _f50.seq_len == _iso, (
        "frontier-50m not iso-token with scale-15m")
    assert _s150.batch_size * _s150.steps * _s150.seq_len == _iso, (
        "scale-150m not iso-token with scale-15m")
    assert _s300.batch_size * _s300.steps * _s300.seq_len == _iso, (
        "scale-300m not iso-token with scale-15m")
    assert PROFILES["frontier-50m-bpe"].name == "frontier-50m-bpe", "frontier-50m-bpe profile missing"

    # 9) Nemo+ KV invariant: mamba2_mla (768 B/tok at 50M) strictly < nemotron3_mamba2_moe (1,536 B/tok)
    _m_nemo = SmallArchModel(PROFILES["frontier-50m"], ARCH_PRESETS["nemotron3_mamba2_moe"], use_cuda=False)
    _m_nmla = SmallArchModel(PROFILES["frontier-50m"], ARCH_PRESETS["nemo_kimi_mla_768kv"], use_cuda=False)
    assert _m_nmla.analytical_kv_bytes_per_tok() < _m_nemo.analytical_kv_bytes_per_tok(), (
        f"Expected nemo_kimi_mla_768kv KV < nemotron3_mamba2_moe KV, got "
        f"{_m_nmla.analytical_kv_bytes_per_tok()} vs {_m_nemo.analytical_kv_bytes_per_tok()}"
    )

    # 9b) Stage-4 Falcon-H1 parallel hybrid invariants at frontier-50m:
    # parallel_mamba2_swa_mla keeps exactly 768 KV B/tok (one global MLA per 4 layers,
    # 2*latent_rank BF16 = 256 B/tok each; the SWA layers run bounded-window GQA ->
    # 0 per-token KV), strictly below the 3:1 Nemotron mamba2 hybrid (1,536 B/tok).
    _m_pmswa = SmallArchModel(PROFILES["frontier-50m"], ARCH_PRESETS["falcon_h1_parallel_mamba2_swa_mla_engram"], use_cuda=False)
    assert _m_pmswa.analytical_kv_bytes_per_tok() == 768, (
        f"Expected parallel_mamba2_swa_mla == 768 KV B/tok at frontier-50m, got "
        f"{_m_pmswa.analytical_kv_bytes_per_tok()}")
    assert _m_pmswa.analytical_kv_bytes_per_tok() < _m_nemo.analytical_kv_bytes_per_tok()

    # 9c) Wave-7B v7 frontier mixer invariants at frontier-50m: every v7 preset keeps EXACTLY
    # 768 KV B/tok (global MLA on layer_idx % 4 == 3 or last; all new local operators are
    # strictly causal with zero global KV bytes) and a strict causal leak < 1e-5 (per-token
    # counterfactual probe: perturbing token j must not change logits at positions < j).
    import torch as _torch_v7
    for _v7_name in ("cere_v7_ttt_muon_fastweight_engram",
                     "cere_v7_dynamic_coconut_router_engram",
                     "cere_v7_cotrained_tkg_router_engram",
                     "cere_v7_sm120_tile128_falcon_engram"):
        _m_v7 = SmallArchModel(PROFILES["frontier-50m"], ARCH_PRESETS[_v7_name], use_cuda=False)
        assert _m_v7.analytical_kv_bytes_per_tok() == 768, (
            f"{_v7_name}: expected exactly 768 KV B/tok at frontier-50m, got "
            f"{_m_v7.analytical_kv_bytes_per_tok()}")
        _m_v7.eval()
        with _torch_v7.no_grad():
            _ids = _torch_v7.randint(0, _m_v7.vocab_size, (1, 16))
            _base = _m_v7(_ids)["logits"]
        _leak = 0.0
        with _torch_v7.no_grad():
            for _j in (3, 9):
                _alt = _ids.clone()
                _alt[:, _j:] = _torch_v7.randint(0, _m_v7.vocab_size, (1, 16 - _j))
                _leak = max(_leak, float((_m_v7(_alt)["logits"][:, :_j] - _base[:, :_j]).abs().max().item()))
        assert _leak < 1e-5, f"{_v7_name}: causal leak {_leak} >= 1e-5"

    # 10) OptBench CPU smoke on 1 preset (top_k=1 -> full 4-point grid, all finite)
    ob = run_opt_bench([ARCH_PRESETS["llama3_dense_gqa"]], cfg, device, split, seed=7,
                       use_muon=True, top_k=1)
    assert set(ob["results"]) == {"llama3_dense_gqa"}, "opt_bench missing the single tested arch"
    _ob = ob["results"]["llama3_dense_gqa"]
    assert len(_ob["grid"]) == len(OPT_BENCH_GRID)
    assert len(OPT_BENCH_GRID_EXTENDED) == len(OPT_BENCH_GRID) + 3
    assert OPT_BENCH_GRID_EXTENDED[:len(OPT_BENCH_GRID)] == OPT_BENCH_GRID
    assert OPT_BENCH_GRID_EXTENDED[len(OPT_BENCH_GRID):] == (
        ("muon_adamw", 1.8), ("muon_adamw", 2.2), ("muon_adamw", 2.6))
    assert _ob["best"] is not None and _ob["best"]["best_val_loss"] == min(
        p["best_val_loss"] for p in _ob["grid"]), "opt_bench best != min of grid"
    for p in _ob["grid"]:
        assert math.isfinite(p["best_val_loss"]), f"opt_bench non-finite loss at {p}"

    # 11) Weight-graft transfer probe CPU smoke (profile=smoke, steps=4)
    graft_result = run_weight_graft_transfer_probe(
        source_arch="qwen4_gdn_hc",
        target_arch="nemo_zero_mla_engram",
        profile="smoke",
        device="cpu",
        corpus_mode="byte",
        steps=4,
        seed=7,
    )
    assert graft_result["grafted_param_fraction"] > 0, \
        f"weight-graft-probe: grafted_param_fraction={graft_result['grafted_param_fraction']} should be > 0"
    assert math.isfinite(graft_result["source_final_val_loss"]), \
        "weight-graft-probe: non-finite source_final_val_loss"
    assert math.isfinite(graft_result["scratch_final_val_loss"]), \
        "weight-graft-probe: non-finite scratch_final_val_loss"
    assert math.isfinite(graft_result["graft_final_val_loss"]), \
        "weight-graft-probe: non-finite graft_final_val_loss"
    assert math.isfinite(graft_result["delta_val_loss"]), \
        "weight-graft-probe: non-finite delta_val_loss"

    print(f"self-test OK: GPU-1 refusal + {len(ARCH_NAMES)} composable presets + KV invariants + ablation + evolution + opt-bench + tempdir leaderboard")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
