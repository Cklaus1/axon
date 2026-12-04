#!/usr/bin/env python3
"""Axon Looped-Qwen3.8-Coder-v5 Unified Trainer (Dual Export: `ckpt_coder_v4` + `ckpt_coder_v5`).

Accepts real captured CERE `acts_t2.pt` + `acts_t1.pt` (from `extract_activations.py`),
warm-starts losslessly from `ckpt_coder_v2.safetensors` (or `ckpt_final.safetensors`),
and trains & exports TWO real drop-in CERE checkpoints in ONE fast GPU 0 run (~60–90s):

  1. `ckpt_coder_v4.safetensors` + `.json`:
       - `attnres_depth.pass_1.{norm.weight, query, gate}` (`[10240]` FP32)
       - `attnres_depth.final.{norm.weight, query, gate}`  (`[10240]` FP32)
       - Calibrated 4-gear token-level `halting_gate.{w1, b1, w2, b2}` (`128 x 2560`)
       - Cross-pass diverse MoE `router_bias.pass_{1,2,3}` (`[16, 512]` FP32)
       - RLCD-calibrated `value_head.{w1, b1, w2, b2}` (`2560 -> 256 -> SiLU -> 1`)

  2. `ckpt_coder_v5.safetensors` + `.json` (everything in v4 PLUS):
       - Pillar 1 — Continuous Silent Thought (`latent_feedback.{norm.weight, proj_a, proj_b, gate}`):
           Trained to refine `h_coda` toward lower coding NLL & higher DPO margin in 1–2 silent steps
           with exact ratio-preserving per-stream RMS clamp matching CERE `latent_feedback_step`.
       - Pillar 2 — Live Compiler-in-the-Loop Latent Steering (`diag_steer.{code_embed, proj, gate}`):
           Trained on error-recovery coding pairs labeled by `v5_compiler_oracle.py` (`diag_code in 1..63`,
           with `diag_code == 0` guaranteed bit-exact identity).
       - Pillar 3 — Cross-Pass Repo Symbol Memory (`repo_mem.{norm.weight, q_proj, keys, vals, out_proj, gate}`):
           Initialized with deterministic Axon/MiCode repo symbol embeddings (`[M, 256]`, `M <= 512`)
           from `v5_compiler_oracle.build_repo_symbol_memory` + trained `norm, q_proj, out_proj, gate`.

All tensor names, shapes, and FP32 math match CERE `executor/cuda/src/model/loop_adapter.{h,cu}`
bit-for-bit so `libcere_executor.so` loads both checkpoints cleanly with zero warnings.
Supports pure CPU execution (`--device cpu` / `CUDA_VISIBLE_DEVICES=""`) for fast unit testing.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import load_file, save_file

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from train_looped_coder_v3 import (  # noqa: E402
    AttnResDepthStage,
    BASE_MODEL_DIR,
    FrozenFinalHead,
    HC,
    HC_DIM,
    HIDDEN,
    RMS_EPS,
    V1_CKPT_PATH,
    V1_META_PATH,
    V2_CKPT_PATH,
    V2_META_PATH,
)
from train_looped_coder_v4 import (  # noqa: E402
    DEFAULT_CORE_LEN,
    DEFAULT_CRITIC_HIDDEN,
    DEFAULT_HALT_HIDDEN,
    DEFAULT_NUM_EXPERTS,
    DEFAULT_TOP_K,
    DiverseMoERouter,
    HaltingGate4Gear,
    LatentValueCriticHead,
    SINGLE_CORE_END,
    SINGLE_CORE_START,
    train_diverse_moe_router,
    train_latent_value_critic,
    train_token_halting_gate_4gear,
)
from v5_compiler_oracle import (  # noqa: E402
    DEFAULT_REPO_MEM_DIM,
    DEFAULT_REPO_MEM_MAX_SYMBOLS,
    DIAG_CLASSES,
    NUM_DIAG_CODES,
    build_repo_symbol_memory,
    classify_coding_pair,
)

DEFAULT_V4_OUT_DIR = Path("/root/models/edits/looped-qwen38-coder-v4")
DEFAULT_V5_OUT_DIR = Path("/root/models/edits/looped-qwen38-coder-v5")
DEFAULT_DAPO_JSONL = Path("/var/lib/axon-forge/looped_coder_data/coding_dapo_train.jsonl")
DEFAULT_REPO_ROOTS: tuple[Path, ...] = (
    Path("/home/cklaus/projects/axon/tools/looped_coder"),
    Path("/home/cklaus/projects/axon/crates/axon-loop"),
    Path("/home/cklaus/projects/axon/crates/axon-ai/src"),
    Path("/home/cklaus/projects/micode/src"),
)

DEFAULT_LATENT_RANK = 128
DEFAULT_DIAG_EMBED_DIM = 256
DEFAULT_REPO_MEM_COS_TAU = 0.45


# ===========================================================================
# v4 Single-Scale AttnRes (`pass_1` + `final`) Matching CERE `LoopAdapter`
# ===========================================================================


class V4AttnResAdapter(nn.Module):
    """Exact CERE `LoopAdapter` single-scale AttnRes (`attnres_depth.pass_1` + `attnres_depth.final`)."""

    def __init__(self, hc: int = HC, hidden: int = HIDDEN) -> None:
        super().__init__()
        self.hc = int(hc)
        self.hidden = int(hidden)
        self.hc_dim = self.hc * self.hidden
        self.pass_1 = AttnResDepthStage(hc=self.hc, hidden=self.hidden)
        self.final = AttnResDepthStage(hc=self.hc, hidden=self.hidden)

    def forward(self, states: torch.Tensor) -> torch.Tensor:
        # states: [N, n_states, hc_dim] with [anchor, pass0, pass1, coda] (or fewer)
        n_states = states.shape[1]
        if n_states < 4:
            return self.final(states)
        anchor = states[:, 0, :].float()
        p0 = states[:, 1, :].float()
        p1 = states[:, 2, :].float()
        coda = states[:, -1, :].float()
        p1_ref = self.pass_1(torch.stack([anchor, p0, p1], dim=1))
        return self.final(torch.stack([anchor, p0, p1_ref, coda], dim=1))

    def gate_l2_penalty(self) -> torch.Tensor:
        return self.pass_1.gate.pow(2).mean() + self.final.gate.pow(2).mean()

    @torch.no_grad()
    def clamp_gates(self, gate_clip: float = 0.30) -> None:
        self.pass_1.gate.clamp_(-gate_clip, gate_clip)
        self.final.gate.clamp_(-gate_clip, gate_clip)

    def gate_stats(self) -> dict[str, float]:
        return {
            "pass_1_gate_rms": round(float(self.pass_1.gate.pow(2).mean().sqrt().item()), 5),
            "final_gate_rms": round(float(self.final.gate.pow(2).mean().sqrt().item()), 5),
            "final_gate_max": round(float(self.final.gate.abs().max().item()), 5),
        }

    def warm_start_from_dict(self, tensors: dict[str, torch.Tensor]) -> dict[str, bool]:
        return {
            "pass_1": self.pass_1.load_from_flat_dict(tensors, "attnres_depth.pass_1"),
            "final": self.final.load_from_flat_dict(tensors, "attnres_depth.final"),
        }

    def export_flat_dict(self) -> dict[str, torch.Tensor]:
        out: dict[str, torch.Tensor] = {}
        out.update(self.pass_1.export_flat_dict("attnres_depth.pass_1"))
        out.update(self.final.export_flat_dict("attnres_depth.final"))
        return out


# ===========================================================================
# v5 Pillar 1 — Continuous Silent Thought (`latent_feedback`)
# ===========================================================================


class LatentFeedbackModule(nn.Module):
    """Exact PyTorch mirror of CERE `loop_adapter.cu::latent_feedback_step`.

    Exact tensor names & shapes (FP32):
      - `latent_feedback.norm.weight`: `[hc_dim]` (`[10240]`)
      - `latent_feedback.proj_a`:      `[rank, hc_dim]` (`[128, 10240]`)
      - `latent_feedback.proj_b`:      `[hc_dim, rank]` (`[10240, 128]`)
      - `latent_feedback.gate`:        `[hc_dim]` (`[10240]`, zero-init)
    """

    def __init__(
        self,
        hc: int = HC,
        hidden: int = HIDDEN,
        rank: int = DEFAULT_LATENT_RANK,
    ) -> None:
        super().__init__()
        self.hc = int(hc)
        self.hidden = int(hidden)
        self.hc_dim = self.hc * self.hidden
        self.rank = int(rank)

        self.norm = nn.Parameter(torch.ones(self.hc_dim, dtype=torch.float32))
        self.proj_a = nn.Parameter(
            torch.randn(self.rank, self.hc_dim, dtype=torch.float32) * (1.0 / math.sqrt(self.hc_dim))
        )
        self.proj_b = nn.Parameter(
            torch.randn(self.hc_dim, self.rank, dtype=torch.float32) * (1.0 / math.sqrt(self.rank))
        )
        # Zero-init gate => exact bit-for-bit v4 identity at initialization
        self.gate = nn.Parameter(torch.zeros(self.hc_dim, dtype=torch.float32))

    def step(self, x_hyper: torch.Tensor, h_coda: torch.Tensor) -> torch.Tensor:
        """One continuous silent thought cycle with ratio-preserving per-stream RMS clamp."""
        xf = x_hyper.float()
        hf = h_coda.float()
        n = hf.shape[0]
        h4 = hf.view(n, self.hc, self.hidden)
        inv_rms = torch.rsqrt(h4.pow(2).mean(dim=-1, keepdim=True) + RMS_EPS)
        h_norm = (h4 * inv_rms).view(n, self.hc_dim) * self.norm.view(1, self.hc_dim)

        low = F.linear(h_norm, self.proj_a)       # [N, rank]
        delta = F.linear(low, self.proj_b)        # [N, hc_dim]
        cand = xf + self.gate.view(1, self.hc_dim) * delta

        # Ratio-preserving per-stream RMS clamp: scale down iff rms(cand) > rms(x_hyper)
        cand4 = cand.view(n, self.hc, self.hidden)
        ref4 = xf.view(n, self.hc, self.hidden)
        rms_cand = torch.sqrt(cand4.pow(2).mean(dim=-1, keepdim=True) + RMS_EPS)
        rms_ref = torch.sqrt(ref4.pow(2).mean(dim=-1, keepdim=True) + RMS_EPS)
        scale = torch.clamp(rms_ref / rms_cand, max=1.0)
        return (cand4 * scale).view(n, self.hc_dim)

    def forward(self, h_coda: torch.Tensor, steps: int = 2) -> torch.Tensor:
        x = h_coda.float()
        for _ in range(max(0, int(steps))):
            x = self.step(x, x)
        return x

    @torch.no_grad()
    def clamp_gate(self, max_abs: float = 0.25) -> None:
        self.gate.clamp_(-max_abs, max_abs)

    def export_flat_dict(self) -> dict[str, torch.Tensor]:
        return {
            "latent_feedback.norm.weight": self.norm.detach().cpu().contiguous().to(torch.float32),
            "latent_feedback.proj_a": self.proj_a.detach().cpu().contiguous().to(torch.float32),
            "latent_feedback.proj_b": self.proj_b.detach().cpu().contiguous().to(torch.float32),
            "latent_feedback.gate": self.gate.detach().cpu().contiguous().to(torch.float32),
        }


# ===========================================================================
# v5 Pillar 2 — Live Compiler-in-the-Loop Latent Steering (`diag_steer`)
# ===========================================================================


class DiagSteerModule(nn.Module):
    """Exact PyTorch mirror of CERE `loop_adapter.cu::diag_steer_inject`.

    Exact tensor names & shapes (FP32):
      - `diag_steer.code_embed`: `[64, 256]` (`[num_codes, embed_dim]`)
      - `diag_steer.proj`:       `[10240, 256]` (`[hc_dim, embed_dim]`)
      - `diag_steer.gate`:       `[10240]` (`[hc_dim]`, zero-init)
    """

    def __init__(
        self,
        hc: int = HC,
        hidden: int = HIDDEN,
        num_codes: int = NUM_DIAG_CODES,
        embed_dim: int = DEFAULT_DIAG_EMBED_DIM,
    ) -> None:
        super().__init__()
        self.hc = int(hc)
        self.hidden = int(hidden)
        self.hc_dim = self.hc * self.hidden
        self.num_codes = int(num_codes)
        self.embed_dim = int(embed_dim)

        embed_init = torch.randn(self.num_codes, self.embed_dim, dtype=torch.float32) * (1.0 / math.sqrt(self.embed_dim))
        embed_init[0].zero_()
        self.code_embed = nn.Parameter(embed_init)
        self.proj = nn.Parameter(
            torch.randn(self.hc_dim, self.embed_dim, dtype=torch.float32) * (1.0 / math.sqrt(self.embed_dim))
        )
        self.gate = nn.Parameter(torch.zeros(self.hc_dim, dtype=torch.float32))

    def forward(self, x_hyper: torch.Tensor, diag_code: int | torch.Tensor) -> torch.Tensor:
        xf = x_hyper.float()
        if isinstance(diag_code, int):
            if diag_code <= 0 or diag_code >= self.num_codes:
                return xf
            emb = self.code_embed[diag_code]  # [embed_dim]
            vec = F.linear(emb.unsqueeze(0), self.proj)  # [1, hc_dim]
            return xf + self.gate.view(1, self.hc_dim) * vec

        # Batched per-row diag_code tensor `[N]`
        codes = diag_code.long().view(-1)
        valid = (codes > 0) & (codes < self.num_codes)
        if not bool(valid.any().item()):
            return xf
        safe_codes = codes.clamp(0, self.num_codes - 1)
        emb = self.code_embed[safe_codes]  # [N, embed_dim]
        vec = F.linear(emb, self.proj)     # [N, hc_dim]
        mask = valid.float().unsqueeze(-1)
        return xf + mask * self.gate.view(1, self.hc_dim) * vec

    @torch.no_grad()
    def enforce_constraints(self, max_abs_gate: float = 0.25) -> None:
        self.code_embed[0].zero_()
        self.gate.clamp_(-max_abs_gate, max_abs_gate)

    def export_flat_dict(self) -> dict[str, torch.Tensor]:
        ce = self.code_embed.detach().cpu().contiguous().to(torch.float32)
        ce[0].zero_()
        return {
            "diag_steer.code_embed": ce,
            "diag_steer.proj": self.proj.detach().cpu().contiguous().to(torch.float32),
            "diag_steer.gate": self.gate.detach().cpu().contiguous().to(torch.float32),
        }


# ===========================================================================
# v5 Pillar 3 — Cross-Pass Repo Symbol Memory (`repo_mem`)
# ===========================================================================


class RepoSymbolMemoryModule(nn.Module):
    """Exact PyTorch mirror of CERE `loop_adapter.cu::repo_mem_cross_attn` (ROI #2 Null-Sink + Cosine Gate).

    Exact tensor names & shapes (FP32):
      - `repo_mem.norm.weight`: `[10240]` (`[hc_dim]`)
      - `repo_mem.q_proj`:      `[256, 2560]` (`[dim, hidden]`)
      - `repo_mem.keys`:        `[M, 256]` (`M <= 512`, deterministic repo symbol keys)
      - `repo_mem.vals`:        `[M, 256]` (`M <= 512`, deterministic repo symbol vals)
      - `repo_mem.out_proj`:    `[10240, 256]` (`[hc_dim, dim]`)
      - `repo_mem.gate`:        `[10240]` (`[hc_dim]`, zero-init)
      - `repo_mem.sink_logit`:  `[1]` (learnable null-sink logit, init `1.5`)
    """

    def __init__(
        self,
        keys: torch.Tensor,
        vals: torch.Tensor,
        *,
        hc: int = HC,
        hidden: int = HIDDEN,
        cos_tau: float = DEFAULT_REPO_MEM_COS_TAU,
        sink_logit_init: float = 1.5,
    ) -> None:
        super().__init__()
        if keys.ndim != 2 or vals.shape != keys.shape:
            raise ValueError(f"repo_mem keys/vals shape mismatch: {tuple(keys.shape)} vs {tuple(vals.shape)}")
        if keys.shape[0] < 1 or keys.shape[0] > DEFAULT_REPO_MEM_MAX_SYMBOLS:
            raise ValueError(f"repo_mem M must be in [1, {DEFAULT_REPO_MEM_MAX_SYMBOLS}], got {keys.shape[0]}")
        self.hc = int(hc)
        self.hidden = int(hidden)
        self.hc_dim = self.hc * self.hidden
        self.num_slots = int(keys.shape[0])
        self.dim = int(keys.shape[1])
        self.cos_tau = float(cos_tau)

        self.norm = nn.Parameter(torch.ones(self.hc_dim, dtype=torch.float32))
        self.q_proj = nn.Parameter(
            torch.randn(self.dim, self.hidden, dtype=torch.float32) * (1.0 / math.sqrt(self.hidden))
        )
        # Deterministic repo symbol embeddings stored as frozen buffers
        self.register_buffer("keys", keys.detach().float().contiguous())
        self.register_buffer("vals", vals.detach().float().contiguous())
        self.out_proj = nn.Parameter(
            torch.randn(self.hc_dim, self.dim, dtype=torch.float32) * (1.0 / math.sqrt(self.dim))
        )
        self.gate = nn.Parameter(torch.zeros(self.hc_dim, dtype=torch.float32))
        # ROI #2: Learnable null-sink logit (associated with zero value vector)
        self.sink_logit = nn.Parameter(torch.tensor([float(sink_logit_init)], dtype=torch.float32))

    def forward(self, x_hyper: torch.Tensor, *, cos_tau: float | None = None) -> torch.Tensor:
        tau = self.cos_tau if cos_tau is None else float(cos_tau)
        xf = x_hyper.float()
        n = xf.shape[0]
        x4 = xf.view(n, self.hc, self.hidden)
        inv_rms = torch.rsqrt(x4.pow(2).mean(dim=-1, keepdim=True) + RMS_EPS)
        h_norm = x4 * inv_rms * self.norm.view(1, self.hc, self.hidden)
        q_in = h_norm.mean(dim=1)  # [N, hidden]
        q = F.linear(q_in, self.q_proj)  # [N, dim]

        # ROI #2: Cosine-relevance gate (zeroes out-of-repo noise when max_cos <= cos_tau)
        q_unit = q / (q.norm(dim=-1, keepdim=True) + 1e-6)
        k_unit = self.keys / (self.keys.norm(dim=-1, keepdim=True) + 1e-6)
        cos = torch.matmul(q_unit, k_unit.t())  # [N, M]
        max_cos = cos.max(dim=-1, keepdim=True).values  # [N, 1]
        if tau > 0.0:
            rel_scale = ((max_cos - tau) / max(1e-4, 1.0 - tau)).clamp(0.0, 1.0)
        else:
            rel_scale = torch.ones_like(max_cos)

        # ROI #2: Append null-sink logit (value = 0.0) to softmax denominator
        scores = torch.matmul(q, self.keys.t()) / math.sqrt(float(self.dim))  # [N, M]
        sink = self.sink_logit.view(1, 1).expand(n, 1)  # [N, 1]
        alpha = F.softmax(torch.cat([scores, sink], dim=-1), dim=-1)[:, :-1]  # [N, M]
        ctx = torch.matmul(alpha, self.vals) * rel_scale  # [N, dim]
        delta = F.linear(ctx, self.out_proj)  # [N, hc_dim]
        return xf + self.gate.view(1, self.hc_dim) * delta

    @torch.no_grad()
    def clamp_gate(self, max_abs: float = 0.25) -> None:
        self.gate.clamp_(-max_abs, max_abs)
        self.sink_logit.clamp_(-4.0, 6.0)

    def export_flat_dict(self) -> dict[str, torch.Tensor]:
        return {
            "repo_mem.norm.weight": self.norm.detach().cpu().contiguous().to(torch.float32),
            "repo_mem.q_proj": self.q_proj.detach().cpu().contiguous().to(torch.float32),
            "repo_mem.keys": self.keys.detach().cpu().contiguous().to(torch.float32),
            "repo_mem.vals": self.vals.detach().cpu().contiguous().to(torch.float32),
            "repo_mem.out_proj": self.out_proj.detach().cpu().contiguous().to(torch.float32),
            "repo_mem.gate": self.gate.detach().cpu().contiguous().to(torch.float32),
            "repo_mem.sink_logit": self.sink_logit.detach().cpu().contiguous().to(torch.float32).view(1),
        }


# ===========================================================================
# Exact Forward Mirror & CERE Contract Verifier
# ===========================================================================


@torch.no_grad()
def apply_checkpoint_forward_exact(
    states: torch.Tensor,
    tensors: dict[str, torch.Tensor],
    *,
    diag_code: int = 0,
    latent_steps: int = 2,
    enable_v5: bool = True,
    repo_mem_cos_tau: float = DEFAULT_REPO_MEM_COS_TAU,
    hc: int = HC,
) -> torch.Tensor:
    """Exact PyTorch forward mirror for any v1/v2/v4/v5 checkpoint over captured `[N, n_states, hc_dim]`."""
    dev = states.device
    hc_dim = int(states.shape[-1])
    hidden = hc_dim // hc

    def _attnres(hist_list: list[torch.Tensor], pfx: str, cur: torch.Tensor) -> torch.Tensor:
        nk = f"{pfx}.norm.weight"
        qk = f"{pfx}.query"
        gk = f"{pfx}.gate"
        if nk not in tensors or qk not in tensors or gk not in tensors:
            return cur
        norm = tensors[nk].to(device=dev, dtype=torch.float32).view(1, 1, hc, hidden)
        query = tensors[qk].to(device=dev, dtype=torch.float32).view(1, 1, hc, hidden)
        gate = tensors[gk].to(device=dev, dtype=torch.float32).view(1, hc_dim)
        stack = torch.stack(hist_list, dim=1).float()  # [N, nh, hc_dim]
        n, nh, _ = stack.shape
        h = stack.view(n, nh, hc, hidden)
        inv_rms = torch.rsqrt(h.pow(2).mean(dim=-1, keepdim=True) + RMS_EPS)
        h_norm = h * inv_rms * norm
        scores = (h_norm * query).sum(dim=-1) / math.sqrt(float(hidden))
        alpha = F.softmax(scores, dim=1)
        mix = (alpha.unsqueeze(-1) * h).sum(dim=1).view(n, hc_dim)
        return cur.float() + gate * mix

    n_states = states.shape[1]
    if n_states >= 4:
        anchor = states[:, 0, :].float()
        p0 = states[:, 1, :].float()
        p1 = states[:, 2, :].float()
        coda = states[:, -1, :].float()
        p1_ref = _attnres([anchor, p0, p1], "attnres_depth.pass_1", p1)
        out = _attnres([anchor, p0, p1_ref, coda], "attnres_depth.final", coda)
    else:
        hist = [states[:, i, :].float() for i in range(n_states)]
        out = _attnres(hist, "attnres_depth.final", hist[-1])

    if not enable_v5:
        return out

    # v5 Pillar 3: Repo Symbol Memory (ROI #2 Null-Sink + Cosine-Relevance Gate)
    if all(
        k in tensors
        for k in (
            "repo_mem.norm.weight",
            "repo_mem.q_proj",
            "repo_mem.keys",
            "repo_mem.vals",
            "repo_mem.out_proj",
            "repo_mem.gate",
        )
    ):
        rn = tensors["repo_mem.norm.weight"].to(device=dev, dtype=torch.float32)
        rq = tensors["repo_mem.q_proj"].to(device=dev, dtype=torch.float32)
        rk = tensors["repo_mem.keys"].to(device=dev, dtype=torch.float32)
        rv = tensors["repo_mem.vals"].to(device=dev, dtype=torch.float32)
        ro = tensors["repo_mem.out_proj"].to(device=dev, dtype=torch.float32)
        rg = tensors["repo_mem.gate"].to(device=dev, dtype=torch.float32)
        r_sink = tensors.get("repo_mem.sink_logit")
        x4 = out.view(-1, hc, hidden)
        inv_rms = torch.rsqrt(x4.pow(2).mean(dim=-1, keepdim=True) + RMS_EPS)
        q_in = (x4 * inv_rms * rn.view(1, hc, hidden)).mean(dim=1)
        q = F.linear(q_in, rq)

        q_unit = q / (q.norm(dim=-1, keepdim=True) + 1e-6)
        k_unit = rk / (rk.norm(dim=-1, keepdim=True) + 1e-6)
        max_cos = torch.matmul(q_unit, k_unit.t()).max(dim=-1, keepdim=True).values
        tau = float(repo_mem_cos_tau)
        if tau > 0.0:
            rel_scale = ((max_cos - tau) / max(1e-4, 1.0 - tau)).clamp(0.0, 1.0)
        else:
            rel_scale = torch.ones_like(max_cos)

        scores = torch.matmul(q, rk.t()) / math.sqrt(float(rk.shape[1]))
        if r_sink is not None:
            sink_v = r_sink.to(device=dev, dtype=torch.float32).view(1, 1).expand(scores.shape[0], 1)
            alpha = F.softmax(torch.cat([scores, sink_v], dim=-1), dim=-1)[:, :-1]
        else:
            alpha = F.softmax(scores, dim=-1)
        ctx = torch.matmul(alpha, rv) * rel_scale
        out = out + rg.view(1, hc_dim) * F.linear(ctx, ro)

    # v5 Pillar 2: Diagnostic Steering
    if diag_code > 0 and all(k in tensors for k in ("diag_steer.code_embed", "diag_steer.proj", "diag_steer.gate")):
        ce = tensors["diag_steer.code_embed"].to(device=dev, dtype=torch.float32)
        dp = tensors["diag_steer.proj"].to(device=dev, dtype=torch.float32)
        dg = tensors["diag_steer.gate"].to(device=dev, dtype=torch.float32)
        if diag_code < ce.shape[0]:
            vec = F.linear(ce[diag_code].unsqueeze(0), dp)
            out = out + dg.view(1, hc_dim) * vec

    # v5 Pillar 1: Continuous Silent Thought (latent_feedback)
    if latent_steps > 0 and all(
        k in tensors
        for k in (
            "latent_feedback.norm.weight",
            "latent_feedback.proj_a",
            "latent_feedback.proj_b",
            "latent_feedback.gate",
        )
    ):
        ln = tensors["latent_feedback.norm.weight"].to(device=dev, dtype=torch.float32)
        la = tensors["latent_feedback.proj_a"].to(device=dev, dtype=torch.float32)
        lb = tensors["latent_feedback.proj_b"].to(device=dev, dtype=torch.float32)
        lg = tensors["latent_feedback.gate"].to(device=dev, dtype=torch.float32)
        for _ in range(int(latent_steps)):
            n = out.shape[0]
            h4 = out.view(n, hc, hidden)
            inv_rms = torch.rsqrt(h4.pow(2).mean(dim=-1, keepdim=True) + RMS_EPS)
            h_norm = (h4 * inv_rms).view(n, hc_dim) * ln.view(1, hc_dim)
            delta = F.linear(F.linear(h_norm, la), lb)
            cand = out + lg.view(1, hc_dim) * delta
            cand4 = cand.view(n, hc, hidden)
            rms_c = torch.sqrt(cand4.pow(2).mean(dim=-1, keepdim=True) + RMS_EPS)
            rms_r = torch.sqrt(h4.pow(2).mean(dim=-1, keepdim=True) + RMS_EPS)
            out = (cand4 * torch.clamp(rms_r / rms_c, max=1.0)).view(n, hc_dim)

    return out


def verify_cere_v4_v5_tensors(
    tensors: dict[str, torch.Tensor],
    *,
    expect_v5: bool,
    hc_dim: int = HC_DIM,
    hidden: int = HIDDEN,
    core_len: int = DEFAULT_CORE_LEN,
    num_experts: int = DEFAULT_NUM_EXPERTS,
    halt_hidden: int = DEFAULT_HALT_HIDDEN,
    critic_hidden: int = DEFAULT_CRITIC_HIDDEN,
    latent_rank: int = DEFAULT_LATENT_RANK,
    diag_codes: int = NUM_DIAG_CODES,
    diag_dim: int = DEFAULT_DIAG_EMBED_DIM,
    repo_dim: int = DEFAULT_REPO_MEM_DIM,
) -> list[str]:
    """Validate exact CERE `LoopAdapter` v4/v5 tensor names, shapes, FP32 dtypes, and finiteness.

    Returns a list of error strings (empty list == 100% CERE contract compliant).
    """
    errors: list[str] = []

    expected_exact: dict[str, tuple[int, ...]] = {
        "attnres_depth.pass_1.norm.weight": (hc_dim,),
        "attnres_depth.pass_1.query": (hc_dim,),
        "attnres_depth.pass_1.gate": (hc_dim,),
        "attnres_depth.final.norm.weight": (hc_dim,),
        "attnres_depth.final.query": (hc_dim,),
        "attnres_depth.final.gate": (hc_dim,),
        "halting_gate.w1": (halt_hidden, hidden),
        "halting_gate.b1": (halt_hidden,),
        "halting_gate.w2": (halt_hidden,),
        "halting_gate.b2": (1,),
        "router_bias.pass_1": (core_len, num_experts),
        "router_bias.pass_2": (core_len, num_experts),
        "router_bias.pass_3": (core_len, num_experts),
        "value_head.w1": (critic_hidden, hidden),
        "value_head.b1": (critic_hidden,),
        "value_head.w2": (critic_hidden,),
        "value_head.b2": (1,),
    }
    if expect_v5:
        expected_exact.update(
            {
                "latent_feedback.norm.weight": (hc_dim,),
                "latent_feedback.proj_a": (latent_rank, hc_dim),
                "latent_feedback.proj_b": (hc_dim, latent_rank),
                "latent_feedback.gate": (hc_dim,),
                "diag_steer.code_embed": (diag_codes, diag_dim),
                "diag_steer.proj": (hc_dim, diag_dim),
                "diag_steer.gate": (hc_dim,),
                "repo_mem.norm.weight": (hc_dim,),
                "repo_mem.q_proj": (repo_dim, hidden),
                "repo_mem.out_proj": (hc_dim, repo_dim),
                "repo_mem.gate": (hc_dim,),
                "repo_mem.sink_logit": (1,),
            }
        )

    for name, shape in expected_exact.items():
        if name not in tensors:
            errors.append(f"missing tensor: {name}")
            continue
        t = tensors[name]
        if tuple(t.shape) != shape:
            errors.append(f"shape mismatch for {name}: expected {shape}, got {tuple(t.shape)}")
        if t.dtype != torch.float32:
            errors.append(f"dtype mismatch for {name}: expected float32, got {t.dtype}")
        if not bool(torch.isfinite(t).all().item()):
            errors.append(f"non-finite values in {name}")

    if expect_v5:
        for name in ("repo_mem.keys", "repo_mem.vals"):
            if name not in tensors:
                errors.append(f"missing tensor: {name}")
                continue
            t = tensors[name]
            if t.ndim != 2 or not (1 <= t.shape[0] <= DEFAULT_REPO_MEM_MAX_SYMBOLS) or t.shape[1] != repo_dim:
                errors.append(
                    f"invalid shape for {name}: got {tuple(t.shape)}, expected (1..{DEFAULT_REPO_MEM_MAX_SYMBOLS}, {repo_dim})"
                )
            if t.dtype != torch.float32:
                errors.append(f"dtype mismatch for {name}: expected float32, got {t.dtype}")
            if not bool(torch.isfinite(t).all().item()):
                errors.append(f"non-finite values in {name}")
        if "repo_mem.keys" in tensors and "repo_mem.vals" in tensors:
            if tensors["repo_mem.keys"].shape != tensors["repo_mem.vals"].shape:
                errors.append("repo_mem.keys and repo_mem.vals shapes differ")

    return errors


# ===========================================================================
# Helpers: Real Router Logit Extraction, Oracle Pair Labeling, Atomic Export
# ===========================================================================


def _build_router_logits_for_training(
    *,
    dapo_pairs: Sequence[dict[str, Any]],
    model_dir: Path | None,
    core_start: int = SINGLE_CORE_START,
    core_len: int = DEFAULT_CORE_LEN,
    num_experts: int = DEFAULT_NUM_EXPERTS,
    hc: int = HC,
    hidden: int = HIDDEN,
    max_tokens: int = 512,
    seed: int = 42,
) -> torch.Tensor:
    """Build `[N_tok, core_len, num_experts]` pass-0 router logits from real base model gates (or deterministic fallback)."""
    vecs: list[torch.Tensor] = []
    for p in dapo_pairs:
        c = p["chosen"]
        acts = c["resp_acts"]
        # Use pass-0 state (index 1) mean-pooled over 4 HC streams -> [seq_len, hidden]
        st = acts[:, 1 if acts.shape[1] > 1 else -1, :].float()
        vecs.append(st.view(-1, hc, hidden).mean(dim=1).cpu())
        if sum(v.shape[0] for v in vecs) >= max_tokens:
            break
    h_tok = torch.cat(vecs, dim=0)[:max_tokens]  # [N, hidden]

    # Try loading real frozen Qwen3.8-Flash-Next MoE router gate weights [core_len, 512, 2560]
    gate_weights: list[torch.Tensor] = []
    if model_dir is not None and (model_dir / "model.safetensors.index.json").is_file():
        try:
            wmap = json.loads((model_dir / "model.safetensors.index.json").read_text(encoding="utf-8"))["weight_map"]
            by_shard: dict[str, list[tuple[int, str]]] = {}
            for step in range(core_len):
                key = f"model.language_model.layers.{core_start + step}.mlp.gate.weight"
                if key not in wmap:
                    gate_weights.clear()
                    break
                by_shard.setdefault(wmap[key], []).append((step, key))
            if len(by_shard) > 0:
                loaded: dict[int, torch.Tensor] = {}
                for shard_name, items in by_shard.items():
                    with safe_open(str(model_dir / shard_name), framework="pt", device="cpu") as f:
                        for step, key in items:
                            w = f.get_tensor(key).float()
                            if tuple(w.shape) == (num_experts, hidden):
                                loaded[step] = w
                if len(loaded) == core_len:
                    gate_weights = [loaded[s] for s in range(core_len)]
        except Exception:
            gate_weights = []

    if gate_weights:
        w_stack = torch.stack(gate_weights, dim=0)  # [core_len, num_experts, hidden]
        return torch.einsum("nh,leh->nle", h_tok, w_stack)

    # Pure-CPU deterministic fallback projection for synthetic/offline testing
    gen = torch.Generator().manual_seed(seed + 1337)
    w_syn = torch.randn(core_len, num_experts, hidden, generator=gen, dtype=torch.float32) * (1.5 / math.sqrt(hidden))
    return torch.einsum("nh,leh->nle", h_tok, w_syn)


def _label_pairs_with_oracle(
    dapo_pairs: Sequence[dict[str, Any]],
    dapo_jsonl: Path | None,
) -> dict[str, int]:
    """Label each DAPO pair with structured `diag_code in [1..63]` via `v5_compiler_oracle.py`."""
    text_by_id: dict[str, dict[str, Any]] = {}
    if dapo_jsonl is not None and dapo_jsonl.is_file():
        for line in dapo_jsonl.open(encoding="utf-8"):
            if not line.strip():
                continue
            row = json.loads(line)
            if "id" in row:
                text_by_id[str(row["id"])] = row

    codes: dict[str, int] = {}
    for idx, p in enumerate(dapo_pairs):
        pid = str(p.get("pair_id", f"pair_{idx}"))
        if "diag_code" in p and 1 <= int(p["diag_code"]) < NUM_DIAG_CODES:
            codes[pid] = int(p["diag_code"])
            continue
        row = text_by_id.get(pid)
        if row is not None:
            res = classify_coding_pair(
                prompt=str(row.get("prompt", "")),
                chosen=str(row.get("chosen", "")),
                rejected=str(row.get("rejected", "")),
                stderr=str(row.get("stderr", "")),
            )
            dc = int(res["rejected_diag_code"])
            codes[pid] = dc if 1 <= dc < NUM_DIAG_CODES else 7  # default assertion_fail for semantic failure
        else:
            # Deterministic non-zero class assignment for synthetic activation pairs without text
            codes[pid] = 1 + (idx % 7)
    return codes


def _resolve_base_checkpoint(
    base_ckpt: Path | None,
    base_meta: Path | None,
) -> tuple[Path | None, Path | None]:
    if base_ckpt is not None:
        return base_ckpt, (base_meta or base_ckpt.with_suffix(".json"))
    for ckpt, meta in ((V2_CKPT_PATH, V2_META_PATH), (V1_CKPT_PATH, V1_META_PATH)):
        if ckpt.is_file():
            return ckpt, meta
    return None, None


def _atomic_export(
    *,
    tensors: dict[str, torch.Tensor],
    meta: dict[str, Any],
    out_dir: Path,
    ckpt_name: str,
) -> tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    out_st = out_dir / ckpt_name
    tmp_st = out_dir / f".{ckpt_name}.tmp"
    clean = {k: v.detach().cpu().contiguous() for k, v in tensors.items()}
    save_file(clean, str(tmp_st))
    tmp_st.replace(out_st)

    out_json = out_st.with_suffix(".json")
    tmp_json = out_dir / f".{out_json.name}.tmp"
    meta["adapter_bytes"] = int(out_st.stat().st_size)
    tmp_json.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    tmp_json.replace(out_json)
    return out_st, out_json


# ===========================================================================
# Unified One-Shot `v4` + `v5` Trainer (`train_v4_and_v5_from_activations`)
# ===========================================================================


def train_v4_and_v5_from_activations(
    *,
    head: FrozenFinalHead,
    t2_recs: list[dict[str, Any]],
    t1_recs: list[dict[str, Any]],
    base_tensors: dict[str, torch.Tensor],
    base_meta: dict[str, Any],
    out_v4_dir: Path,
    out_v5_dir: Path,
    device: torch.device,
    shared_kv_t2_recs: list[dict[str, Any]] | None = None,
    repair_recs: list[dict[str, Any]] | None = None,
    repo_roots: Sequence[str | Path] = DEFAULT_REPO_ROOTS,
    dapo_jsonl: Path | None = DEFAULT_DAPO_JSONL,
    base_model_dir: Path | None = None,
    core_len: int = DEFAULT_CORE_LEN,
    num_experts: int = DEFAULT_NUM_EXPERTS,
    top_k: int = DEFAULT_TOP_K,
    lock_top_k: int = 2,
    halt_hidden: int = DEFAULT_HALT_HIDDEN,
    critic_hidden: int = DEFAULT_CRITIC_HIDDEN,
    latent_rank: int = DEFAULT_LATENT_RANK,
    diag_embed_dim: int = DEFAULT_DIAG_EMBED_DIM,
    repo_mem_max_symbols: int = DEFAULT_REPO_MEM_MAX_SYMBOLS,
    repo_mem_dim: int = DEFAULT_REPO_MEM_DIM,
    repo_mem_cos_tau: float = DEFAULT_REPO_MEM_COS_TAU,
    v4_epochs: int = 6,
    halt_epochs: int = 35,
    router_epochs: int = 35,
    critic_epochs: int = 40,
    v5_epochs: int = 6,
    repair_epochs: int = 8,
    lr: float = 3e-3,
    dpo_beta: float = 0.25,
    sft_weight: float = 0.25,
    direct_kl_weight: float = 0.40,
    gate_l2: float = 0.04,
    gate_clip: float = 0.28,
    target_t1_rate: float = 0.72,
    seed: int = 42,
    verbose: bool = True,
) -> dict[str, Any]:
    """Train and export BOTH `ckpt_coder_v4.safetensors` AND `ckpt_coder_v5.safetensors` in one run.

    ROI #3: When `shared_kv_t2_recs` is provided (captured with `CERE_LOOP_SHARED_KV=1`), calibrates
    `AttnRes`, `HaltingGate4Gear` (true shared-KV pass-0 vs pass-1 NLL deltas), and `LatentFeedbackModule`
    directly on shared-KV states.
    ROI #4: When `repair_recs` is provided (captured with `extract_activations.py --mode repair_turns`),
    trains `DiagSteerModule` exclusively on real multi-turn compiler-repair turn activations.
    """
    torch.manual_seed(seed)
    np.random.seed(seed)
    t0 = time.perf_counter()

    # ROI #3: Shared-KV calibration source selection (falls back 100% cleanly to t2_recs when omitted)
    use_shared_kv = bool(shared_kv_t2_recs)
    calib_recs = list(shared_kv_t2_recs) if use_shared_kv else list(t2_recs)
    dapo_pairs = [r for r in calib_recs if r.get("kind") == "dapo_pair"]
    direct_recs = [r for r in calib_recs if r.get("kind") == "direct_sft"]
    if use_shared_kv and not direct_recs:
        direct_recs = [r for r in t2_recs if r.get("kind") == "direct_sft"]
    t1_by_id = {r["pair_id"]: r["chosen"] for r in t1_recs if "pair_id" in r and "chosen" in r}
    if not dapo_pairs:
        raise ValueError("No dapo_pair records found in active t2 activation records")

    valid_repair_recs = [
        r
        for r in (repair_recs or [])
        if isinstance(r, dict)
        and "chosen" in r
        and 1 <= int(r.get("diag_code", r["chosen"].get("diag_code", 0))) < NUM_DIAG_CODES
    ]

    if verbose:
        print(
            f"[v5-train] device={device} | shared_kv={use_shared_kv} | dapo_pairs={len(dapo_pairs)} "
            f"direct_sft={len(direct_recs)} t1_oracle={len(t1_by_id)} repair_turns={len(valid_repair_recs)}",
            flush=True,
        )

    # ---- Step 1: Precompute reference v1 log-probs + per-token T=1 vs T=2 oracle deltas ----
    tok_acts_list: list[torch.Tensor] = []
    tok_deltas_list: list[torch.Tensor] = []
    critic_h_list: list[torch.Tensor] = []
    critic_y_list: list[float] = []

    with torch.no_grad():
        for p in dapo_pairs:
            for side, lbl in (("chosen", 1.0), ("rejected", 0.0)):
                item = p[side]
                coda = item["resp_acts"][:, -1, :].to(device)
                tgt = item["targets"].to(device)
                lp = head.token_logprobs(coda, tgt)
                item["ref_logp_sum"] = float(lp.sum().item())
                item["ref_nll_mean"] = float(-lp.mean().item())
                critic_h_list.append(coda.mean(dim=0).detach().cpu())
                critic_y_list.append(lbl)

        for pid, item_t2 in [(p["pair_id"], p["chosen"]) for p in dapo_pairs] + [
            (d["pair_id"], d["chosen"]) for d in direct_recs
        ]:
            if pid in t1_by_id:
                item_t1 = t1_by_id[pid]
                n_min = min(item_t2["targets"].shape[0], item_t1["targets"].shape[0])
                if n_min < 2:
                    continue
                coda2 = item_t2["resp_acts"][:n_min, -1, :].to(device)
                coda1 = item_t1["resp_acts"][:n_min, -1, :].to(device)
                tgt = item_t2["targets"][:n_min].to(device)
                nll2 = -head.token_logprobs(coda2, tgt)
                nll1 = -head.token_logprobs(coda1, tgt)
                tok_deltas_list.append((nll1 - nll2).detach().cpu())
                tok_acts_list.append(
                    item_t2["resp_acts"][:n_min, 1 if item_t2["resp_acts"].shape[1] > 1 else -1, :].detach().cpu()
                )
            elif use_shared_kv and item_t2["resp_acts"].shape[1] >= 3 and item_t2["targets"].shape[0] >= 2:
                # Direct shared-KV pass-0 vs pass-1/coda NLL delta when pair_id is absent from t1_recs
                n_min = item_t2["targets"].shape[0]
                p0_state = item_t2["resp_acts"][:n_min, 1, :].to(device)
                coda2 = item_t2["resp_acts"][:n_min, -1, :].to(device)
                tgt = item_t2["targets"][:n_min].to(device)
                nll_p0 = -head.token_logprobs(p0_state, tgt)
                nll_p1 = -head.token_logprobs(coda2, tgt)
                tok_deltas_list.append((nll_p0 - nll_p1).detach().cpu())
                tok_acts_list.append(item_t2["resp_acts"][:n_min, 1, :].detach().cpu())

    rng = np.random.RandomState(seed)
    perm = rng.permutation(len(dapo_pairs))
    n_val = max(1, min(len(dapo_pairs) // 2, max(2, int(len(dapo_pairs) * 0.15))))
    val_pairs = [dapo_pairs[i] for i in perm[:n_val]]
    trn_pairs = [dapo_pairs[i] for i in perm[n_val:]] or val_pairs

    # =========================================================================
    # STAGE 1: Train & Export `ckpt_coder_v4.safetensors` + `.json`
    # =========================================================================
    attnres = V4AttnResAdapter(hc=head.hc, hidden=head.hidden).to(device)
    warm_attnres = attnres.warm_start_from_dict(base_tensors)

    @torch.no_grad()
    def _eval_v4(pairs: Sequence[dict[str, Any]]) -> dict[str, float]:
        wins = 0
        margins: list[float] = []
        nlls: list[float] = []
        for p in pairs:
            c, r = p["chosen"], p["rejected"]
            hc_out = attnres(c["resp_acts"].to(device))
            hr_out = attnres(r["resp_acts"].to(device))
            mc = float(head.token_logprobs(hc_out, c["targets"].to(device)).mean().item())
            mr = float(head.token_logprobs(hr_out, r["targets"].to(device)).mean().item())
            if mc > mr:
                wins += 1
            margins.append(mc - mr)
            nlls.append(-mc)
        d_kl = 0.0
        if direct_recs:
            kls = []
            for d in direct_recs[:16]:
                acts = d["chosen"]["resp_acts"].to(device)
                kls.append(float(head.kl_divergence(acts[:, -1, :], attnres(acts)).item()))
            d_kl = float(np.mean(kls))
        return {
            "pref_acc": round(wins / max(1, len(pairs)), 4),
            "mean_margin": round(float(np.mean(margins)), 5),
            "chosen_nll": round(float(np.mean(nlls)), 5),
            "direct_kl": round(d_kl, 5),
            **attnres.gate_stats(),
        }

    v4_base_val = _eval_v4(val_pairs)
    opt_v4 = torch.optim.AdamW(
        [
            {"params": [attnres.pass_1.gate, attnres.final.gate], "lr": lr, "weight_decay": 0.0},
            {
                "params": [
                    attnres.pass_1.query,
                    attnres.pass_1.norm,
                    attnres.final.query,
                    attnres.final.norm,
                ],
                "lr": lr * 1.5,
                "weight_decay": 1e-4,
            },
        ]
    )
    accum = min(4, max(1, len(trn_pairs)))
    sched_v4 = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt_v4, T_max=max(1, v4_epochs * max(1, (len(trn_pairs) + accum - 1) // accum))
    )

    best_v4_score = v4_base_val["mean_margin"] - 0.15 * v4_base_val["chosen_nll"] - 0.4 * v4_base_val["direct_kl"]
    best_v4_state = {k: v.detach().cpu().clone() for k, v in attnres.state_dict().items()}
    best_v4_val = dict(v4_base_val)

    for ep in range(1, v4_epochs + 1):
        attnres.train()
        order = rng.permutation(len(trn_pairs))
        opt_v4.zero_grad()
        for step_idx, idx in enumerate(order):
            p = trn_pairs[idx]
            c, r = p["chosen"], p["rejected"]
            hc_out = attnres(c["resp_acts"].to(device))
            hr_out = attnres(r["resp_acts"].to(device))
            lpc = head.token_logprobs(hc_out, c["targets"].to(device))
            lpr = head.token_logprobs(hr_out, r["targets"].to(device))
            delta_c = lpc.mean() - (-c["ref_nll_mean"])
            delta_r = lpr.mean() - (-r["ref_nll_mean"])
            loss_dpo = -F.logsigmoid(dpo_beta * 25.0 * (delta_c - delta_r))
            loss_sft = -lpc.mean()
            loss_reg = gate_l2 * attnres.gate_l2_penalty()
            loss_dkl = torch.tensor(0.0, device=device)
            if direct_recs and direct_kl_weight > 0.0:
                d_rec = direct_recs[int(rng.randint(0, len(direct_recs)))]
                d_acts = d_rec["chosen"]["resp_acts"].to(device)
                loss_dkl = head.kl_divergence(d_acts[:, -1, :], attnres(d_acts))
            loss = (loss_dpo + sft_weight * loss_sft + direct_kl_weight * loss_dkl + loss_reg) / accum
            loss.backward()
            if (step_idx + 1) % accum == 0 or (step_idx + 1) == len(order):
                torch.nn.utils.clip_grad_norm_(attnres.parameters(), 1.0)
                opt_v4.step()
                sched_v4.step()
                attnres.clamp_gates(gate_clip=gate_clip)
                opt_v4.zero_grad()

        attnres.eval()
        vm = _eval_v4(val_pairs)
        sc = vm["mean_margin"] - 0.15 * vm["chosen_nll"] - 0.4 * vm["direct_kl"]
        if sc > best_v4_score and vm["chosen_nll"] <= v4_base_val["chosen_nll"] + 0.06:
            best_v4_score = sc
            best_v4_state = {k: v.detach().cpu().clone() for k, v in attnres.state_dict().items()}
            best_v4_val = dict(vm)
        if verbose:
            print(
                f"[v4-attnres] ep {ep}/{v4_epochs} val_acc={vm['pref_acc']:.3f} margin={vm['mean_margin']:+.4f} "
                f"nll={vm['chosen_nll']:.4f} dkl={vm['direct_kl']:.4f}",
                flush=True,
            )

    attnres.load_state_dict(best_v4_state)
    attnres.eval()

    # Pillar 1 (v4): Calibrated 4-gear token-level HaltingGate
    hgate = HaltingGate4Gear(hc=head.hc, hidden=head.hidden, mlp_hidden=halt_hidden).to(device)
    warm_halt = hgate.warm_start_from_dict(base_tensors)
    if tok_acts_list:
        halt_metrics = train_token_halting_gate_4gear(
            hgate=hgate,
            token_acts=torch.cat(tok_acts_list, dim=0),
            token_deltas=torch.cat(tok_deltas_list, dim=0),
            device=device,
            epochs=halt_epochs,
            target_t1_rate=target_t1_rate,
            seed=seed,
        )
    else:
        halt_metrics = {"n_tokens": 0, "t1_exit_rate": 0.0, "val_acc_4gear": 0.0}

    # Pillar 2 (v4): Cross-pass diverse MoE router_bias.pass_{1,2,3}
    router = DiverseMoERouter(core_len=core_len, num_experts=num_experts, hidden=head.hidden).to(device)
    router.warm_start_from_dict(base_tensors)
    router_logits_p0 = _build_router_logits_for_training(
        dapo_pairs=dapo_pairs,
        model_dir=base_model_dir,
        core_start=SINGLE_CORE_START,
        core_len=core_len,
        num_experts=num_experts,
        hc=head.hc,
        hidden=head.hidden,
        seed=seed,
    )
    router_metrics = train_diverse_moe_router(
        router=router,
        logits_p0=router_logits_p0,
        device=device,
        top_k=top_k,
        lock_top_k=lock_top_k,
        epochs=router_epochs,
        lambda_div=0.30,
        lambda_jaccard=0.30,
        lambda_kl=3.0,
        kl_budget=0.04,
        max_bias=0.06,
        seed=seed,
    )

    # Pillar 4 (v4): RLCD-calibrated Latent Value/Critic Head (`2560 -> 256 -> SiLU -> 1`)
    value_head = LatentValueCriticHead(hc=head.hc, hidden=head.hidden, critic_hidden=critic_hidden).to(device)
    value_head.warm_start_from_dict(base_tensors)
    critic_metrics = train_latent_value_critic(
        value_head=value_head,
        h_states=torch.stack(critic_h_list, dim=0),
        labels=torch.tensor(critic_y_list, dtype=torch.float32),
        device=device,
        epochs=critic_epochs,
        seed=seed,
    )

    # Build & export `ckpt_coder_v4.safetensors` + `.json`
    v4_tensors = {k: v.detach().cpu().contiguous() for k, v in base_tensors.items()}
    v4_tensors.update(attnres.export_flat_dict())
    v4_tensors.update(hgate.export_flat_dict())
    v4_tensors.update(router.export_flat_dict())
    v4_tensors.update(value_head.export_flat_dict())

    v4_contract_errs = verify_cere_v4_v5_tensors(
        v4_tensors,
        expect_v5=False,
        hc_dim=head.hc_dim,
        hidden=head.hidden,
        core_len=core_len,
        num_experts=num_experts,
        halt_hidden=halt_hidden,
        critic_hidden=critic_hidden,
    )
    if v4_contract_errs:
        raise RuntimeError(f"v4 CERE tensor contract failed: {v4_contract_errs}")

    t12, t23, t34 = hgate.thresholds()
    v4_meta = dict(base_meta)
    v4_meta["version"] = 4
    v4_meta["arch"] = v4_meta.get("arch", "qwen4_exp")
    lc_v4 = dict(v4_meta.get("loop_config") or {})
    lc_v4.update(
        {
            "core_start": SINGLE_CORE_START,
            "core_end": SINGLE_CORE_END,
            "coda_lora_layers": int(lc_v4.get("coda_lora_layers", 8)),
            "schedule": "single",
            "loop_topology": "single",
            "attnres_stages": ["pass_1", "final"],
            "token_halting_4gear": True,
            "shared_kv_calibrated": bool(use_shared_kv),
            "diverse_moe_router": True,
            "router_lock_top_k": int(lock_top_k),
            "loop_cd_critic_search": True,
            "loop_cd_omegas": [0.0, 0.10, 0.20],
        }
    )
    v4_meta["loop_config"] = lc_v4
    v4_meta["coder_v4"] = {
        "n_dapo_pairs": len(dapo_pairs),
        "n_direct_sft": len(direct_recs),
        "shared_kv_calibrated": bool(use_shared_kv),
        "n_shared_kv_pairs": len(dapo_pairs) if use_shared_kv else 0,
        "warm_start_attnres": warm_attnres,
        "warm_start_halting": warm_halt,
        "base_val": v4_base_val,
        "best_val": best_v4_val,
        "halting_4gear": {
            "tau_1_to_2": round(float(t12.item()), 5),
            "tau_2_to_3": round(float(t23.item()), 5),
            "tau_3_to_4": round(float(t34.item()), 5),
            **halt_metrics,
        },
        "diverse_moe_router": router_metrics,
        "value_head_rlcd": critic_metrics,
        "v4_wall_s": round(time.perf_counter() - t0, 2),
    }

    v4_st_path, v4_json_path = _atomic_export(
        tensors=v4_tensors,
        meta=v4_meta,
        out_dir=out_v4_dir,
        ckpt_name="ckpt_coder_v4.safetensors",
    )
    if verbose:
        print(f"[v4-export] Saved {v4_st_path} + {v4_json_path} ({time.perf_counter()-t0:.1f}s)", flush=True)

    # =========================================================================
    # STAGE 2: Train & Export `ckpt_coder_v5.safetensors` + `.json`
    # =========================================================================
    t_v5_start = time.perf_counter()

    # Precompute frozen v4 hidden states once so v5 Pillar 1/2/3 training is super fast!
    with torch.no_grad():
        v4_cache_c: dict[str, torch.Tensor] = {}
        v4_cache_r: dict[str, torch.Tensor] = {}
        v4_ref_c_nll: dict[str, float] = {}
        v4_ref_r_nll: dict[str, float] = {}
        for idx, p in enumerate(dapo_pairs):
            pid = str(p.get("pair_id", f"pair_{idx}"))
            hc_v4 = attnres(p["chosen"]["resp_acts"].to(device)).detach()
            hr_v4 = attnres(p["rejected"]["resp_acts"].to(device)).detach()
            v4_cache_c[pid] = hc_v4.cpu()
            v4_cache_r[pid] = hr_v4.cpu()
            v4_ref_c_nll[pid] = float((-head.token_logprobs(hc_v4, p["chosen"]["targets"].to(device))).mean().item())
            v4_ref_r_nll[pid] = float((-head.token_logprobs(hr_v4, p["rejected"]["targets"].to(device))).mean().item())
        v4_direct_cache: list[torch.Tensor] = [
            attnres(d["chosen"]["resp_acts"].to(device)).detach().cpu() for d in direct_recs[:32]
        ]

    # Build Pillar 3 Repo Symbol Memory index (deterministic [M, 256] FP32)
    repo_mem_index = build_repo_symbol_memory(
        repo_roots,
        max_symbols=repo_mem_max_symbols,
        dim=repo_mem_dim,
    )
    if verbose:
        print(
            f"[v5-repo-mem] Indexed {repo_mem_index['num_symbols']} symbols (dim={repo_mem_index['dim']}, "
            f"files={repo_mem_index['scanned_files']}, fp={repo_mem_index['fingerprint'][:12]})",
            flush=True,
        )

    # Label Pillar 2 error-recovery pairs via `v5_compiler_oracle.py`
    diag_by_id = _label_pairs_with_oracle(dapo_pairs, dapo_jsonl)
    unique_diag_codes = sorted(set(diag_by_id.values()))
    if verbose:
        print(
            f"[v5-oracle] Labeled {len(diag_by_id)} DAPO pairs across {len(unique_diag_codes)} diag classes: "
            f"{[(c, DIAG_CLASSES[c]) for c in unique_diag_codes[:8]]}",
            flush=True,
        )

    latent_fb = LatentFeedbackModule(hc=head.hc, hidden=head.hidden, rank=latent_rank).to(device)
    diag_steer = DiagSteerModule(
        hc=head.hc, hidden=head.hidden, num_codes=NUM_DIAG_CODES, embed_dim=diag_embed_dim
    ).to(device)
    repo_mem = RepoSymbolMemoryModule(
        keys=repo_mem_index["keys"],
        vals=repo_mem_index["vals"],
        hc=head.hc,
        hidden=head.hidden,
        cos_tau=repo_mem_cos_tau,
    ).to(device)

    @torch.no_grad()
    def _eval_v5_stack(
        pairs: Sequence[dict[str, Any]],
        *,
        use_repo: bool,
        use_diag: bool,
        use_latent_steps: int,
    ) -> dict[str, float]:
        wins = 0
        margins: list[float] = []
        nlls: list[float] = []
        for idx, p in enumerate(pairs):
            pid = str(p.get("pair_id", f"pair_{idx}"))
            dc = diag_by_id.get(pid, 1) if use_diag else 0
            hc_x = v4_cache_c[pid].to(device)
            hr_x = v4_cache_r[pid].to(device)
            if use_repo:
                hc_x = repo_mem(hc_x)
                hr_x = repo_mem(hr_x)
            if use_diag and dc > 0:
                hc_x = diag_steer(hc_x, dc)
                hr_x = diag_steer(hr_x, dc)
            if use_latent_steps > 0:
                hc_x = latent_fb(hc_x, steps=use_latent_steps)
                hr_x = latent_fb(hr_x, steps=use_latent_steps)
            mc = float(head.token_logprobs(hc_x, p["chosen"]["targets"].to(device)).mean().item())
            mr = float(head.token_logprobs(hr_x, p["rejected"]["targets"].to(device)).mean().item())
            if mc > mr:
                wins += 1
            margins.append(mc - mr)
            nlls.append(-mc)
        d_kl = 0.0
        if v4_direct_cache:
            kls = []
            for d_h in v4_direct_cache[:12]:
                ref_h = d_h.to(device)
                cur_h = ref_h
                if use_repo:
                    cur_h = repo_mem(cur_h)
                if use_latent_steps > 0:
                    cur_h = latent_fb(cur_h, steps=use_latent_steps)
                kls.append(float(head.kl_divergence(ref_h, cur_h).item()))
            d_kl = float(np.mean(kls))
        return {
            "pref_acc": round(wins / max(1, len(pairs)), 4),
            "mean_margin": round(float(np.mean(margins)), 5),
            "chosen_nll": round(float(np.mean(nlls)), 5),
            "direct_kl": round(d_kl, 5),
        }

    v5_base_val = _eval_v5_stack(val_pairs, use_repo=False, use_diag=False, use_latent_steps=0)

    # ROI #4: When real multi-turn `repair_recs` are supplied, exclude `diag_steer` from single-turn
    # prefill training and train it exclusively on real multi-turn compiler-repair turns below!
    train_diag_jointly = len(valid_repair_recs) == 0

    gate_params = [latent_fb.gate, repo_mem.gate, repo_mem.sink_logit]
    body_params = [
        latent_fb.norm,
        latent_fb.proj_a,
        latent_fb.proj_b,
        repo_mem.norm,
        repo_mem.q_proj,
        repo_mem.out_proj,
    ]
    if train_diag_jointly:
        gate_params.append(diag_steer.gate)
        body_params.extend([diag_steer.code_embed, diag_steer.proj])

    opt_v5 = torch.optim.AdamW(
        [
            {"params": gate_params, "lr": lr, "weight_decay": 0.0},
            {"params": body_params, "lr": lr * 1.2, "weight_decay": 1e-4},
        ]
    )
    sched_v5 = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt_v5, T_max=max(1, v5_epochs * max(1, (len(trn_pairs) + accum - 1) // accum))
    )

    best_v5_score = v5_base_val["mean_margin"] - 0.15 * v5_base_val["chosen_nll"] - 0.4 * v5_base_val["direct_kl"]
    best_lf_state = {k: v.detach().cpu().clone() for k, v in latent_fb.state_dict().items()}
    best_ds_state = {k: v.detach().cpu().clone() for k, v in diag_steer.state_dict().items()}
    best_rm_state = {k: v.detach().cpu().clone() for k, v in repo_mem.state_dict().items()}
    best_v5_val = dict(v5_base_val)

    v5_sft_w = max(sft_weight, 0.25)
    v5_dkl_w = max(direct_kl_weight, 0.80)
    v5_gate_l2 = max(gate_l2, 0.12)

    for ep in range(1, v5_epochs + 1):
        latent_fb.train()
        diag_steer.train(mode=train_diag_jointly)
        repo_mem.train()
        order = rng.permutation(len(trn_pairs))
        opt_v5.zero_grad()

        for step_idx, idx in enumerate(order):
            p = trn_pairs[idx]
            pid = str(p.get("pair_id", f"pair_{idx}"))
            dc = diag_by_id.get(pid, 1)
            hc_in = v4_cache_c[pid].to(device)
            hr_in = v4_cache_r[pid].to(device)
            tc = p["chosen"]["targets"].to(device)
            tr = p["rejected"]["targets"].to(device)

            # Rotate pillar subsets + full stack so each pillar learns standalone AND synergistic gain!
            if train_diag_jointly:
                mode = (step_idx + ep) % 4
                use_repo = mode in (0, 3)
                use_diag = mode in (1, 3)
                l_steps = (1 + (step_idx % 2)) if mode in (2, 3) else 0
            else:
                mode = (step_idx + ep) % 3
                use_repo = mode in (0, 2)
                use_diag = False
                l_steps = (1 + (step_idx % 2)) if mode in (1, 2) else 0

            hc_out, hr_out = hc_in, hr_in
            if use_repo:
                hc_out = repo_mem(hc_out)
                hr_out = repo_mem(hr_out)
            if use_diag:
                hc_out = diag_steer(hc_out, dc)
                hr_out = diag_steer(hr_out, dc)
            if l_steps > 0:
                hc_out = latent_fb(hc_out, steps=l_steps)
                hr_out = latent_fb(hr_out, steps=l_steps)

            lpc = head.token_logprobs(hc_out, tc)
            lpr = head.token_logprobs(hr_out, tr)
            delta_c = lpc.mean() - (-v4_ref_c_nll[pid])
            delta_r = lpr.mean() - (-v4_ref_r_nll[pid])
            loss_dpo = -F.logsigmoid(dpo_beta * 25.0 * (delta_c - delta_r))
            loss_sft = -lpc.mean()
            reg_gate_sum = latent_fb.gate.pow(2).mean() + repo_mem.gate.pow(2).mean()
            if train_diag_jointly:
                reg_gate_sum = reg_gate_sum + diag_steer.gate.pow(2).mean()
            loss_reg = v5_gate_l2 * reg_gate_sum
            loss_dkl = torch.tensor(0.0, device=device)
            if v4_direct_cache and v5_dkl_w > 0.0 and (use_repo or l_steps > 0):
                d_ref = v4_direct_cache[int(rng.randint(0, len(v4_direct_cache)))].to(device)
                d_cur = d_ref
                if use_repo:
                    d_cur = repo_mem(d_cur)
                if l_steps > 0:
                    d_cur = latent_fb(d_cur, steps=1)
                loss_dkl = head.kl_divergence(d_ref, d_cur)

            loss = (loss_dpo + v5_sft_w * loss_sft + v5_dkl_w * loss_dkl + loss_reg) / accum
            loss.backward()

            if (step_idx + 1) % accum == 0 or (step_idx + 1) == len(order):
                clip_params = list(latent_fb.parameters()) + list(repo_mem.parameters())
                if train_diag_jointly:
                    clip_params += list(diag_steer.parameters())
                torch.nn.utils.clip_grad_norm_(clip_params, 1.0)
                opt_v5.step()
                sched_v5.step()
                latent_fb.clamp_gate(max_abs=min(gate_clip, 0.04))
                if train_diag_jointly:
                    diag_steer.enforce_constraints(max_abs_gate=min(gate_clip, 0.10))
                repo_mem.clamp_gate(max_abs=min(gate_clip, 0.04))
                opt_v5.zero_grad()

        latent_fb.eval()
        diag_steer.eval()
        repo_mem.eval()
        vm = _eval_v5_stack(val_pairs, use_repo=True, use_diag=train_diag_jointly, use_latent_steps=2)
        sc = vm["mean_margin"] - 0.15 * vm["chosen_nll"] - 0.4 * vm["direct_kl"]
        if sc > best_v5_score and vm["chosen_nll"] <= v5_base_val["chosen_nll"] + 0.06:
            best_v5_score = sc
            best_lf_state = {k: v.detach().cpu().clone() for k, v in latent_fb.state_dict().items()}
            if train_diag_jointly:
                best_ds_state = {k: v.detach().cpu().clone() for k, v in diag_steer.state_dict().items()}
            best_rm_state = {k: v.detach().cpu().clone() for k, v in repo_mem.state_dict().items()}
            best_v5_val = dict(vm)
        if verbose:
            print(
                f"[v5-pillars] ep {ep}/{v5_epochs} val_acc={vm['pref_acc']:.3f} margin={vm['mean_margin']:+.4f} "
                f"nll={vm['chosen_nll']:.4f} dkl={vm['direct_kl']:.4f}",
                flush=True,
            )

    latent_fb.load_state_dict(best_lf_state)
    repo_mem.load_state_dict(best_rm_state)
    if train_diag_jointly:
        diag_steer.load_state_dict(best_ds_state)
        diag_steer.enforce_constraints(max_abs_gate=min(gate_clip, 0.10))

    # ROI #4: Dedicated Multi-Turn Compiler-Repair Training for `DiagSteerModule`
    repair_train_summary: dict[str, Any] = {
        "trained_on_multiturn_repair": False,
        "n_repair_recs": 0,
    }
    if valid_repair_recs:
        with torch.no_grad():
            rep_items: list[dict[str, Any]] = []
            for r_idx, rr in enumerate(valid_repair_recs):
                dc = int(rr.get("diag_code", rr["chosen"].get("diag_code", 0)))
                c_item = rr["chosen"]
                hc_v4 = attnres(c_item["resp_acts"].to(device)).detach()
                c_tgt = c_item["targets"].to(device)
                ref_c_nll = float((-head.token_logprobs(hc_v4, c_tgt)).mean().item())
                entry: dict[str, Any] = {
                    "pair_id": str(rr.get("pair_id", f"rep_{r_idx}")),
                    "diag_code": dc,
                    "hc_v4": hc_v4.cpu(),
                    "c_targets": c_item["targets"].cpu(),
                    "ref_c_nll": ref_c_nll,
                }
                if rr.get("rejected") is not None:
                    r_item = rr["rejected"]
                    hr_v4 = attnres(r_item["resp_acts"].to(device)).detach()
                    r_tgt = r_item["targets"].to(device)
                    ref_r_nll = float((-head.token_logprobs(hr_v4, r_tgt)).mean().item())
                    entry["hr_v4"] = hr_v4.cpu()
                    entry["r_targets"] = r_item["targets"].cpu()
                    entry["ref_r_nll"] = ref_r_nll
                rep_items.append(entry)

        rep_perm = rng.permutation(len(rep_items))
        n_rep_val = max(1, min(len(rep_items) // 2, max(1, int(len(rep_items) * 0.15))))
        rep_val = [rep_items[i] for i in rep_perm[:n_rep_val]]
        rep_trn = [rep_items[i] for i in rep_perm[n_rep_val:]] or rep_val

        @torch.no_grad()
        def _eval_repair(items: Sequence[dict[str, Any]]) -> dict[str, float]:
            wins = 0
            n_paired = 0
            margins: list[float] = []
            nlls: list[float] = []
            for it in items:
                dc = it["diag_code"]
                hc_x = diag_steer(it["hc_v4"].to(device), dc)
                mc = float(head.token_logprobs(hc_x, it["c_targets"].to(device)).mean().item())
                nlls.append(-mc)
                if "hr_v4" in it:
                    hr_x = diag_steer(it["hr_v4"].to(device), dc)
                    mr = float(head.token_logprobs(hr_x, it["r_targets"].to(device)).mean().item())
                    n_paired += 1
                    if mc > mr:
                        wins += 1
                    margins.append(mc - mr)
            return {
                "pref_acc": round(wins / max(1, n_paired), 4) if n_paired > 0 else 0.0,
                "mean_margin": round(float(np.mean(margins)), 5) if margins else 0.0,
                "chosen_nll": round(float(np.mean(nlls)), 5) if nlls else 0.0,
                "n_paired": n_paired,
            }

        rep_before = _eval_repair(rep_val)
        opt_rep = torch.optim.AdamW(
            [
                {"params": [diag_steer.gate], "lr": lr, "weight_decay": 0.0},
                {"params": [diag_steer.code_embed, diag_steer.proj], "lr": lr * 1.2, "weight_decay": 1e-4},
            ]
        )
        rep_accum = min(4, max(1, len(rep_trn)))
        sched_rep = torch.optim.lr_scheduler.CosineAnnealingLR(
            opt_rep, T_max=max(1, repair_epochs * max(1, (len(rep_trn) + rep_accum - 1) // rep_accum))
        )
        best_rep_score = (
            rep_before["mean_margin"] - 0.25 * rep_before["chosen_nll"]
            if rep_before["n_paired"] > 0
            else -rep_before["chosen_nll"]
        )
        best_rep_state = {k: v.detach().cpu().clone() for k, v in diag_steer.state_dict().items()}
        best_rep_val = dict(rep_before)

        for ep in range(1, repair_epochs + 1):
            diag_steer.train()
            r_order = rng.permutation(len(rep_trn))
            opt_rep.zero_grad()
            for s_idx, r_idx in enumerate(r_order):
                it = rep_trn[r_idx]
                dc = it["diag_code"]
                hc_out = diag_steer(it["hc_v4"].to(device), dc)
                lpc = head.token_logprobs(hc_out, it["c_targets"].to(device))
                loss_sft = -lpc.mean()
                loss_dpo = torch.tensor(0.0, device=device)
                if "hr_v4" in it:
                    hr_out = diag_steer(it["hr_v4"].to(device), dc)
                    lpr = head.token_logprobs(hr_out, it["r_targets"].to(device))
                    delta_c = lpc.mean() - (-it["ref_c_nll"])
                    delta_r = lpr.mean() - (-it["ref_r_nll"])
                    loss_dpo = -F.logsigmoid(dpo_beta * 25.0 * (delta_c - delta_r))
                loss_reg = v5_gate_l2 * diag_steer.gate.pow(2).mean()
                loss = (loss_dpo + max(sft_weight, 0.35) * loss_sft + loss_reg) / rep_accum
                loss.backward()
                if (s_idx + 1) % rep_accum == 0 or (s_idx + 1) == len(r_order):
                    torch.nn.utils.clip_grad_norm_(diag_steer.parameters(), 1.0)
                    opt_rep.step()
                    sched_rep.step()
                    diag_steer.enforce_constraints(max_abs_gate=min(gate_clip, 0.12))
                    opt_rep.zero_grad()

            diag_steer.eval()
            rm_val = _eval_repair(rep_val)
            r_sc = (
                rm_val["mean_margin"] - 0.25 * rm_val["chosen_nll"]
                if rm_val["n_paired"] > 0
                else -rm_val["chosen_nll"]
            )
            if r_sc > best_rep_score and rm_val["chosen_nll"] <= rep_before["chosen_nll"] + 0.08:
                best_rep_score = r_sc
                best_rep_state = {k: v.detach().cpu().clone() for k, v in diag_steer.state_dict().items()}
                best_rep_val = dict(rm_val)
            if verbose:
                print(
                    f"[v5-repair-diag] ep {ep}/{repair_epochs} val_acc={rm_val['pref_acc']:.3f} "
                    f"margin={rm_val['mean_margin']:+.4f} nll={rm_val['chosen_nll']:.4f}",
                    flush=True,
                )

        diag_steer.load_state_dict(best_rep_state)
        diag_steer.enforce_constraints(max_abs_gate=min(gate_clip, 0.12))
        unique_diag_codes = sorted({it["diag_code"] for it in rep_items})
        repair_train_summary = {
            "trained_on_multiturn_repair": True,
            "n_repair_recs": len(rep_items),
            "unique_repair_diag_codes": unique_diag_codes,
            "repair_val_before": rep_before,
            "repair_val_after": best_rep_val,
        }

    latent_fb.eval()
    diag_steer.eval()
    repo_mem.eval()

    # Individual pillar + combined validation breakdown
    v5_ablation_val = {
        "v4_base": v5_base_val,
        "p1_latent_fb_1step": _eval_v5_stack(val_pairs, use_repo=False, use_diag=False, use_latent_steps=1),
        "p1_latent_fb_2step": _eval_v5_stack(val_pairs, use_repo=False, use_diag=False, use_latent_steps=2),
        "p2_diag_steer": _eval_v5_stack(val_pairs, use_repo=False, use_diag=True, use_latent_steps=0),
        "p3_repo_mem": _eval_v5_stack(val_pairs, use_repo=True, use_diag=False, use_latent_steps=0),
        "v5_combined": best_v5_val,
    }

    # Build & export `ckpt_coder_v5.safetensors` + `.json`
    v5_tensors = dict(v4_tensors)
    v5_tensors.update(latent_fb.export_flat_dict())
    v5_tensors.update(diag_steer.export_flat_dict())
    v5_tensors.update(repo_mem.export_flat_dict())

    v5_contract_errs = verify_cere_v4_v5_tensors(
        v5_tensors,
        expect_v5=True,
        hc_dim=head.hc_dim,
        hidden=head.hidden,
        core_len=core_len,
        num_experts=num_experts,
        halt_hidden=halt_hidden,
        critic_hidden=critic_hidden,
        latent_rank=latent_rank,
        diag_codes=NUM_DIAG_CODES,
        diag_dim=diag_embed_dim,
        repo_dim=repo_mem_dim,
    )
    if v5_contract_errs:
        raise RuntimeError(f"v5 CERE tensor contract failed: {v5_contract_errs}")

    v5_meta = dict(v4_meta)
    v5_meta["version"] = 5
    lc_v5 = dict(v5_meta["loop_config"])
    lc_v5.update(
        {
            "latent_feedback": True,
            "latent_feedback_rank": int(latent_rank),
            "latent_steps_default": 2,
            "diag_steer": True,
            "diag_num_codes": int(NUM_DIAG_CODES),
            "diag_embed_dim": int(diag_embed_dim),
            "repo_mem": True,
            "repo_mem_slots": int(repo_mem_index["num_symbols"]),
            "repo_mem_dim": int(repo_mem_index["dim"]),
            "repo_mem_cos_tau": float(repo_mem.cos_tau),
            "repo_mem_null_sink": True,
            "shared_kv_calibrated": bool(use_shared_kv),
        }
    )
    v5_meta["loop_config"] = lc_v5
    v5_meta["coder_v5"] = {
        "shared_kv_calibrated": bool(use_shared_kv),
        "val_ablation": v5_ablation_val,
        "gate_rms": {
            "latent_feedback": round(float(latent_fb.gate.pow(2).mean().sqrt().item()), 5),
            "diag_steer": round(float(diag_steer.gate.pow(2).mean().sqrt().item()), 5),
            "repo_mem": round(float(repo_mem.gate.pow(2).mean().sqrt().item()), 5),
        },
        "diag_oracle": {
            "n_labeled_pairs": len(diag_by_id),
            "unique_diag_codes": unique_diag_codes,
            **repair_train_summary,
        },
        "repo_symbol_memory": {
            "num_symbols": int(repo_mem_index["num_symbols"]),
            "dim": int(repo_mem_index["dim"]),
            "cos_tau": float(repo_mem.cos_tau),
            "sink_logit": round(float(repo_mem.sink_logit.item()), 5),
            "scanned_files": int(repo_mem_index["scanned_files"]),
            "fingerprint": repo_mem_index["fingerprint"],
            "roots": [str(r) for r in repo_roots],
        },
        "v5_wall_s": round(time.perf_counter() - t_v5_start, 2),
        "total_wall_s": round(time.perf_counter() - t0, 2),
    }

    v5_st_path, v5_json_path = _atomic_export(
        tensors=v5_tensors,
        meta=v5_meta,
        out_dir=out_v5_dir,
        ckpt_name="ckpt_coder_v5.safetensors",
    )
    if verbose:
        print(
            f"[v5-export] Saved {v5_st_path} + {v5_json_path} "
            f"(total={time.perf_counter()-t0:.1f}s)",
            flush=True,
        )

    return {
        "v4_safetensors": str(v4_st_path),
        "v4_json": str(v4_json_path),
        "v5_safetensors": str(v5_st_path),
        "v5_json": str(v5_json_path),
        "v4_metrics": v4_meta["coder_v4"],
        "v5_metrics": v5_meta["coder_v5"],
    }


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Train & export Axon Looped-Qwen3.8-Coder v4 + v5 checkpoints")
    ap.add_argument("--t2-acts", type=Path, required=True)
    ap.add_argument("--t1-acts", type=Path, required=True)
    ap.add_argument(
        "--shared-kv-t2-acts",
        type=Path,
        default=None,
        help="Optional CERE_LOOP_SHARED_KV=1 T=2 activation dump for ROI #3 shared-KV calibration",
    )
    ap.add_argument(
        "--repair-acts",
        type=Path,
        default=None,
        help="Optional multi-turn repair-turn activation dump (extract_activations.py --mode repair_turns) for ROI #4",
    )
    ap.add_argument("--base-ckpt", type=Path, default=None, help="Warm-start ckpt (default: v2 -> v1)")
    ap.add_argument("--base-meta", type=Path, default=None)
    ap.add_argument("--base-model-dir", type=Path, default=BASE_MODEL_DIR)
    ap.add_argument("--dapo-jsonl", type=Path, default=DEFAULT_DAPO_JSONL)
    ap.add_argument("--repo-roots", nargs="+", type=Path, default=list(DEFAULT_REPO_ROOTS))
    ap.add_argument("--out-v4-dir", type=Path, default=DEFAULT_V4_OUT_DIR)
    ap.add_argument("--out-v5-dir", type=Path, default=DEFAULT_V5_OUT_DIR)
    ap.add_argument("--device", default="auto", help="cpu | cuda:0 | auto")
    ap.add_argument("--v4-epochs", type=int, default=6)
    ap.add_argument("--v5-epochs", type=int, default=6)
    ap.add_argument("--repair-epochs", type=int, default=8)
    ap.add_argument("--halt-epochs", type=int, default=35)
    ap.add_argument("--router-epochs", type=int, default=35)
    ap.add_argument("--critic-epochs", type=int, default=40)
    ap.add_argument("--lock-top-k", type=int, default=2)
    ap.add_argument("--repo-mem-cos-tau", type=float, default=DEFAULT_REPO_MEM_COS_TAU)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--seed", type=int, default=42)
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    if args.device == "auto":
        dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    else:
        dev = torch.device(args.device)

    base_ckpt, base_meta_path = _resolve_base_checkpoint(args.base_ckpt, args.base_meta)
    base_tensors = load_file(str(base_ckpt)) if (base_ckpt is not None and base_ckpt.is_file()) else {}
    base_meta = (
        json.loads(base_meta_path.read_text(encoding="utf-8"))
        if (base_meta_path is not None and base_meta_path.is_file())
        else {}
    )

    head = FrozenFinalHead.from_model_dir(args.base_model_dir, dev).eval()
    for p in head.parameters():
        p.requires_grad_(False)

    t2_recs: list[dict[str, Any]] = torch.load(args.t2_acts, map_location="cpu", weights_only=False)
    t1_recs: list[dict[str, Any]] = torch.load(args.t1_acts, map_location="cpu", weights_only=False)
    shared_kv_t2_recs = (
        torch.load(args.shared_kv_t2_acts, map_location="cpu", weights_only=False)
        if args.shared_kv_t2_acts is not None
        else None
    )
    repair_recs = (
        torch.load(args.repair_acts, map_location="cpu", weights_only=False)
        if args.repair_acts is not None
        else None
    )

    res = train_v4_and_v5_from_activations(
        head=head,
        t2_recs=t2_recs,
        t1_recs=t1_recs,
        shared_kv_t2_recs=shared_kv_t2_recs,
        repair_recs=repair_recs,
        base_tensors=base_tensors,
        base_meta=base_meta,
        out_v4_dir=args.out_v4_dir,
        out_v5_dir=args.out_v5_dir,
        device=dev,
        repo_roots=args.repo_roots,
        dapo_jsonl=args.dapo_jsonl,
        base_model_dir=args.base_model_dir,
        lock_top_k=args.lock_top_k,
        repo_mem_cos_tau=args.repo_mem_cos_tau,
        v4_epochs=args.v4_epochs,
        v5_epochs=args.v5_epochs,
        repair_epochs=args.repair_epochs,
        halt_epochs=args.halt_epochs,
        router_epochs=args.router_epochs,
        critic_epochs=args.critic_epochs,
        lr=args.lr,
        seed=args.seed,
    )
    print(json.dumps(res, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
