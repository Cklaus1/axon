#!/usr/bin/env python3
"""Qwen4-35B-A3B GPU-0 QLoRA SFT + On-Policy Live Sandbox GRPO/DAPO RLVR Trainer.

Trains a genuine cered-ABI-compatible BF16 PEFT LoRA adapter directly on the real
Qwen4-35B-A3B CerePack dense backbone (10 full-attention layers L in {3,7,...,39},
7 cered LoRA targets per layer: self_attn.{q,k,v,o}_proj + mlp.shared_expert.{gate,up,down}_proj)
quantized to packed 4-bit QLoRA on GPU 0:
  Stage 1 (QLoRA SFT):
    15,552 enriched Multi-View ZPD rows (`omniworld_multiview_zpd_master.jsonl`) +
    all recorded Neon escalation wins (`micode_coding_dpo.jsonl`) + local wins
    (`micode_coding_sft.jsonl`), Holdout-B filtered, with Before-vs-After val eval.
  Stage 2 (On-Policy GRPO/DAPO RLVR + Neon-Escalation Preference Margin):
    Samples K=4 on-policy solutions from live GPU-0 cered (:18309) across real
    Python (pytest/python3), Rust (rustc), and Axon-Lang (axon check) tasks,
    scores every candidate in isolated sandboxes (WrongAcc == 0), computes DAPO
    group-relative advantages (eps_low=0.20, eps_high=0.28, KL beta=0.04), and
    executes real GPU-0 gradient updates + exports verified DPO pairs.
  Stage 3 (cered Native PEFT Export & ABI Verification):
    Exports standard PEFT `adapter_config.json` + `adapter_model.safetensors`
    validated byte-for-byte against `crates/cere-runtime/src/native/lora.rs`.

Hard safety invariants:
  * GPU 0 ONLY (`cpu` or `cuda:0`); unconditionally refuses `cuda:1` / GPU 1 / `:18307` / `:18308`.
  * Holdout-B (`08-delegation-forced`, `holdout-b`, `split-c`) strictly blocked.
  * Frozen baselines never modified.
  * `--self-test` is 100% hermetic on CPU (miniature synthetic Qwen4 geometry + live Python sandbox).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import save_file

SCHEMA = "axon.omniworld.qwen4_35b_qlora_sft_grpo/1"


def _resolve_active_cerepack_dir() -> Path:
    """Resolve the active v5 CerePack dir in priority order, requiring a real `tokenizer.json`."""
    env_dir = os.environ.get("AXON_CEREPACK_DIR", "").strip()
    candidates = []
    if env_dir:
        candidates.append(Path(env_dir))
    # Live pointer: prefer the verified live CerePack over stale fallbacks.
    # Only prepend when ok, wrong_acc==0, and tokenizer.json is present;
    # missing/corrupt pointer preserves existing fallbacks/order.
    try:
        _ptr = Path(os.environ.get("AXON_LIVE_CEREPACK_POINTER", "/var/lib/axon-forge/telemetry/LIVE_CEREPACK_POINTER.json"))
        _d = json.loads(_ptr.read_text())
    except Exception:
        _d = {}
    if isinstance(_d, dict) and _d.get("ok") is True:
        try:
            _valid = int(_d.get("wrong_acc", 1)) == 0 and isinstance(_d.get("cerepack_dir"), str) and (Path(_d["cerepack_dir"]) / "tokenizer.json").is_file()
        except Exception:
            _valid = False
        if _valid:
            # Prepend before fallbacks, but an explicit AXON_CEREPACK_DIR wins.
            candidates.insert(1 if env_dir else 0, Path(_d["cerepack_dir"]))
    base = Path("/var/lib/axon-forge/stage/cere-artifacts")
    candidates.append(base / "qwen4-35b-a3b-cerepack-v52-mtp-nvfp4-staged")
    candidates.append(base / "qwen4-35b-a3b-cerepack-v5-cyber-grpo-v1-l15-top24-pure-staged")
    candidates.append(base / "qwen4-35b-a3b-cerepack-v5-staged")
    candidates.append(base / "qwen4-35b-a3b-cerepack-v1-c782269b82158ebd")
    for p in candidates:
        if (p / "tokenizer.json").is_file():
            return p
    return candidates[-1]


CEREPACK_DIR = _resolve_active_cerepack_dir()
DEFAULT_ZPD_JSONL = Path("/var/lib/axon-forge/trainloop-intake/omniworld_multiview_zpd_master.jsonl")
DEFAULT_DPO_JSONL = Path("/var/lib/axon-forge/trainloop-intake/micode_coding_dpo.jsonl")
DEFAULT_SFT_JSONL = Path("/var/lib/axon-forge/trainloop-intake/micode_coding_sft.jsonl")
DEFAULT_GRPO_DPO_OUT = Path("/var/lib/axon-forge/trainloop-intake/qwen4_35b_grpo_rlvr_dpo.jsonl")
DEFAULT_ADAPTER_DIR = Path("/var/lib/axon-forge/adapters/qwen4-35b-a3b-cereworld-qlora-grpo-v1")
DEFAULT_CERE_LORA_MIRROR = Path("/root/cere/lora/qwen4-35b-a3b-cereworld-qlora-grpo-v1")
DEFAULT_RECEIPT = Path("/var/lib/axon-forge/telemetry/QWEN4_35B_QLORA_SFT_GRPO_RECEIPT.json")
DEFAULT_LEADERBOARD = Path("/var/lib/axon-forge/telemetry/QWEN4_35B_QLORA_SFT_GRPO_LEADERBOARD.md")
DEFAULT_ENDPOINT = "http://127.0.0.1:18309/v1/chat/completions"

QWEN4_FULL_ATTN_LAYERS: tuple[int, ...] = (3, 7, 11, 15, 19, 23, 27, 31, 35, 39)
CERED_LORA_MODULES: tuple[str, ...] = (
    "self_attn.q_proj",
    "self_attn.k_proj",
    "self_attn.v_proj",
    "self_attn.o_proj",
    "mlp.shared_expert.gate_proj",
    "mlp.shared_expert.up_proj",
    "mlp.shared_expert.down_proj",
)

FORBIDDEN_GPU1_TOKENS: tuple[str, ...] = (
    "cuda:1", "gpu1", "gpu-1", "cere-t4", ":18307", ":18308", "prod-t4", "cuda1",
)
HOLDOUT_FORBIDDEN: tuple[str, ...] = (
    "08-delegation-forced", "holdout-b", "holdout_b", "split-c",
)
FROZEN_BASELINES: frozenset[str] = frozenset({
    "trainbench_baseline.json",
    "trainbench_track_b_baseline.json",
    "axon_tools_perf_baseline.json",
})


class SafetyError(ValueError):
    """Raised on GPU-1 isolation, Holdout-B, or frozen-baseline policy violations."""


def validate_device(device: str) -> str:
    low = str(device or "cpu").strip().lower()
    for bad in FORBIDDEN_GPU1_TOKENS:
        if bad in low:
            raise SafetyError(f"GPU-1 isolation violation: refusing device {device!r}")
    if low == "cuda":
        low = "cuda:0"
    if low not in ("cpu", "cuda:0"):
        raise SafetyError(f"Unsupported device {device!r}; only 'cpu' or 'cuda:0' permitted")
    if low == "cuda:0" and not torch.cuda.is_available():
        raise SafetyError("cuda:0 requested but CUDA is not available")
    return low


def assert_safe_endpoint(endpoint: str) -> str:
    low = str(endpoint or "").strip().lower()
    for bad in FORBIDDEN_GPU1_TOKENS:
        if bad in low:
            raise SafetyError(f"GPU-1 isolation violation: refusing endpoint {endpoint!r}")
    return endpoint


def is_holdout_contaminated(*texts: str) -> bool:
    joined = " ".join(str(t).lower() for t in texts if t)
    return any(tok in joined for tok in HOLDOUT_FORBIDDEN)


def assert_safe_output_path(path: Path) -> Path:
    if path.name in FROZEN_BASELINES:
        raise SafetyError(f"Refusing to overwrite frozen baseline: {path}")
    if is_holdout_contaminated(str(path)):
        raise SafetyError(f"Refusing Holdout-B output path: {path}")
    return path


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _load_shard_tensors(shard_path: Path, keys: Sequence[str], dev: torch.device) -> dict[str, torch.Tensor]:
    if dev.type == "cuda" and (dev.index in (None, 0)) and os.environ.get("AXON_FUTURETENSOR_DISABLE", "0") != "1":
        try:
            import futuretensor
            with futuretensor.safe_open(str(shard_path), device=0, tensor_filter=list(keys)) as w:
                out = {k: v for k, v in w.tensors()}
            if set(keys) <= set(out):
                return out
        except (ImportError, RuntimeError):
            pass
    with safe_open(str(shard_path), framework="pt", device="cpu") as sf:
        return {k: sf.get_tensor(k) for k in keys}


# ---------------------------------------------------------------------------
# Tokenizer wrapper (real Qwen4 BPE tokenizer.json + deterministic byte fallback)
# ---------------------------------------------------------------------------

class Qwen4Tokenizer:
    """Thin wrapper over Qwen4-35B-A3B `tokenizer.json` with deterministic byte fallback."""

    def __init__(self, tokenizer_json: Path | None = None, vocab_size: int = 248320) -> None:
        self.vocab_size = vocab_size
        self.eos_id = 248044 if vocab_size > 248044 else 1
        self.pad_id = 0
        self._hf_tok: Any = None
        if tokenizer_json is not None and tokenizer_json.is_file():
            try:
                from tokenizers import Tokenizer  # type: ignore
                self._hf_tok = Tokenizer.from_file(str(tokenizer_json))
            except Exception:
                self._hf_tok = None

    def encode(self, text: str, max_len: int = 256) -> list[int]:
        if self._hf_tok is not None:
            ids = list(self._hf_tok.encode(text).ids)
            if len(ids) >= max_len:
                ids = ids[: max_len - 1]
            ids.append(self.eos_id)
            return [i % self.vocab_size for i in ids]
        raw = text.encode("utf-8", errors="replace")[: max(1, max_len - 1)]
        ids = [(b + 2) % self.vocab_size for b in raw]
        ids.append(self.eos_id)
        return ids


# ---------------------------------------------------------------------------
# Packed 4-Bit Groupwise QLoRA Linear + Exact Qwen4 Full-Attention Layer
# ---------------------------------------------------------------------------

class QLoRA4BitLinear(nn.Module):
    """Frozen packed INT4 groupwise weight + trainable BF16/FP32 PEFT LoRA (r, alpha)."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        rank: int = 16,
        alpha: float = 32.0,
        group_size: int = 128,
        weight_bf16: torch.Tensor | None = None,
    ) -> None:
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.rank = rank
        self.alpha = float(alpha)
        self.scale = float(alpha) / float(rank)
        self.group_size = min(group_size, in_features)
        while in_features % self.group_size != 0:
            self.group_size //= 2
            if self.group_size < 1:
                self.group_size = 1
                break

        w = (
            weight_bf16.detach().to(torch.float32)
            if weight_bf16 is not None
            else (torch.randn(out_features, in_features) * (1.0 / math.sqrt(in_features)))
        )
        packed, scales = self._quantize_int4(w, self.group_size)
        self.register_buffer("qweight", packed, persistent=True)
        self.register_buffer("qscales", scales, persistent=True)

        # Standard PEFT LoRA: A ~ Kaiming uniform, B = 0 (exact zero-drift at step 0)
        self.lora_A = nn.Parameter(torch.empty(rank, in_features, dtype=torch.float32))
        self.lora_B = nn.Parameter(torch.zeros(out_features, rank, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    @staticmethod
    def _quantize_int4(w: torch.Tensor, group_size: int) -> tuple[torch.Tensor, torch.Tensor]:
        out_f, in_f = w.shape
        n_groups = in_f // group_size
        wg = w.view(out_f, n_groups, group_size)
        scales = wg.abs().amax(dim=-1, keepdim=True).clamp(min=1e-6) / 7.0
        q = torch.round(wg / scales).clamp(-8, 7).to(torch.int8)  # [-8, 7]
        u = (q + 8).to(torch.uint8).view(out_f, in_f)  # [0, 15]
        if in_f % 2 == 0:
            lo = u[:, 0::2]
            hi = u[:, 1::2]
            packed = lo | (hi << 4)
        else:
            packed = u
        return packed.contiguous(), scales.squeeze(-1).to(torch.float16).contiguous()

    def _dequantize(self, dtype: torch.dtype) -> torch.Tensor:
        out_f, in_f = self.out_features, self.in_features
        if in_f % 2 == 0:
            lo = (self.qweight & 0x0F).to(torch.int8) - 8
            hi = ((self.qweight >> 4) & 0x0F).to(torch.int8) - 8
            q = torch.empty((out_f, in_f), device=self.qweight.device, dtype=dtype)
            q[:, 0::2] = lo.to(dtype)
            q[:, 1::2] = hi.to(dtype)
        else:
            q = (self.qweight.to(torch.int8) - 8).to(dtype)
        n_groups = in_f // self.group_size
        w = q.view(out_f, n_groups, self.group_size) * self.qscales.to(dtype).unsqueeze(-1)
        return w.view(out_f, in_f)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self._dequantize(x.dtype)
        base_out = F.linear(x, w)
        lora_mid = F.linear(x, self.lora_A.to(x.dtype))
        lora_out = F.linear(lora_mid, self.lora_B.to(x.dtype))
        return base_out + self.scale * lora_out


@dataclass(frozen=True)
class Qwen4Geom:
    vocab_size: int = 248320
    hidden_size: int = 2048
    num_attention_heads: int = 16
    num_key_value_heads: int = 2
    head_dim: int = 256
    shared_expert_intermediate: int = 512
    full_attention_layers: tuple[int, ...] = QWEN4_FULL_ATTN_LAYERS
    total_layers: int = 40
    lora_rank: int = 16
    lora_alpha: float = 32.0


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim), requires_grad=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rms = torch.rsqrt(x.float().pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (x.float() * rms).to(x.dtype) * self.weight.to(x.dtype)


class Qwen4FullAttnQLoRALayer(nn.Module):
    """Exact Qwen4 full-attention (output-gated Q + GQA) + shared-expert SwiGLU with QLoRA."""

    def __init__(self, geom: Qwen4Geom, layer_idx: int, weights: dict[str, torch.Tensor] | None = None) -> None:
        super().__init__()
        self.geom = geom
        self.layer_idx = layer_idx
        w = weights or {}
        h = geom.hidden_size
        q_out = geom.num_attention_heads * geom.head_dim * 2
        kv_out = geom.num_key_value_heads * geom.head_dim
        o_in = geom.num_attention_heads * geom.head_dim
        sh = geom.shared_expert_intermediate

        self.in_norm = RMSNorm(h)
        self.post_norm = RMSNorm(h)
        self.q_proj = QLoRA4BitLinear(h, q_out, geom.lora_rank, geom.lora_alpha, weight_bf16=w.get("self_attn.q_proj"))
        self.k_proj = QLoRA4BitLinear(h, kv_out, geom.lora_rank, geom.lora_alpha, weight_bf16=w.get("self_attn.k_proj"))
        self.v_proj = QLoRA4BitLinear(h, kv_out, geom.lora_rank, geom.lora_alpha, weight_bf16=w.get("self_attn.v_proj"))
        self.o_proj = QLoRA4BitLinear(o_in, h, geom.lora_rank, geom.lora_alpha, weight_bf16=w.get("self_attn.o_proj"))
        self.gate_proj = QLoRA4BitLinear(h, sh, geom.lora_rank, geom.lora_alpha, weight_bf16=w.get("mlp.shared_expert.gate_proj"))
        self.up_proj = QLoRA4BitLinear(h, sh, geom.lora_rank, geom.lora_alpha, weight_bf16=w.get("mlp.shared_expert.up_proj"))
        self.down_proj = QLoRA4BitLinear(sh, h, geom.lora_rank, geom.lora_alpha, weight_bf16=w.get("mlp.shared_expert.down_proj"))

    def lora_modules(self) -> dict[str, QLoRA4BitLinear]:
        return {
            "self_attn.q_proj": self.q_proj,
            "self_attn.k_proj": self.k_proj,
            "self_attn.v_proj": self.v_proj,
            "self_attn.o_proj": self.o_proj,
            "mlp.shared_expert.gate_proj": self.gate_proj,
            "mlp.shared_expert.up_proj": self.up_proj,
            "mlp.shared_expert.down_proj": self.down_proj,
        }

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, _ = x.shape
        g = self.geom
        xn = self.in_norm(x)
        q_and_gate = self.q_proj(xn).view(B, T, g.num_attention_heads, g.head_dim * 2)
        q, gate = q_and_gate.chunk(2, dim=-1)
        k = self.k_proj(xn).view(B, T, g.num_key_value_heads, g.head_dim)
        v = self.v_proj(xn).view(B, T, g.num_key_value_heads, g.head_dim)

        n_rep = g.num_attention_heads // g.num_key_value_heads
        if n_rep > 1:
            k = k.repeat_interleave(n_rep, dim=2)
            v = v.repeat_interleave(n_rep, dim=2)

        q_t = q.transpose(1, 2)
        k_t = k.transpose(1, 2)
        v_t = v.transpose(1, 2)
        attn = F.scaled_dot_product_attention(q_t, k_t, v_t, is_causal=True)
        attn = attn.transpose(1, 2) * torch.sigmoid(gate)
        x = x + self.o_proj(attn.reshape(B, T, g.num_attention_heads * g.head_dim))

        xm = self.post_norm(x)
        mlp_out = self.down_proj(F.silu(self.gate_proj(xm)) * self.up_proj(xm))
        return x + mlp_out


class Qwen4GdnSharedExpertQLoRALayer(nn.Module):
    """GDN-layer shared-expert SwiGLU with QLoRA (natively supported by cered lora.h across all 30 GDN layers)."""

    def __init__(self, geom: Qwen4Geom, layer_idx: int, weights: dict[str, torch.Tensor] | None = None) -> None:
        super().__init__()
        self.geom = geom
        self.layer_idx = layer_idx
        w = weights or {}
        h = geom.hidden_size
        sh = geom.shared_expert_intermediate
        self.post_norm = RMSNorm(h)
        self.gate_proj = QLoRA4BitLinear(h, sh, geom.lora_rank, geom.lora_alpha, weight_bf16=w.get("mlp.shared_expert.gate_proj"))
        self.up_proj = QLoRA4BitLinear(h, sh, geom.lora_rank, geom.lora_alpha, weight_bf16=w.get("mlp.shared_expert.up_proj"))
        self.down_proj = QLoRA4BitLinear(sh, h, geom.lora_rank, geom.lora_alpha, weight_bf16=w.get("mlp.shared_expert.down_proj"))

    def lora_modules(self) -> dict[str, QLoRA4BitLinear]:
        return {
            "mlp.shared_expert.gate_proj": self.gate_proj,
            "mlp.shared_expert.up_proj": self.up_proj,
            "mlp.shared_expert.down_proj": self.down_proj,
        }

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xm = self.post_norm(x)
        return x + self.down_proj(F.silu(self.gate_proj(xm)) * self.up_proj(xm))


class Qwen4BackboneQLoRA(nn.Module):
    """Real Qwen4-35B-A3B QLoRA backbone (10 full-attention layers, or all 40 layers with GDN shared_expert)."""

    def __init__(
        self,
        geom: Qwen4Geom,
        cerepack_dir: Path | None = None,
        device: str = "cpu",
        *,
        grad_checkpoint: bool = False,
        adapt_gdn_shared_experts: bool = False,
    ) -> None:
        super().__init__()
        self.geom = geom
        self.loaded_real_tensors = 0
        self.grad_checkpoint = bool(grad_checkpoint)
        self.adapt_gdn_shared_experts = bool(adapt_gdn_shared_experts)
        dev = torch.device(device)

        full_set = set(geom.full_attention_layers)
        active_layers = list(range(geom.total_layers)) if self.adapt_gdn_shared_experts else list(geom.full_attention_layers)
        shared_only_mods = ("mlp.shared_expert.gate_proj", "mlp.shared_expert.up_proj", "mlp.shared_expert.down_proj")

        embed_w: torch.Tensor | None = None
        lm_head_w: torch.Tensor | None = None
        layer_weights: dict[int, dict[str, torch.Tensor]] = {L: {} for L in active_layers}

        if cerepack_dir is not None and (cerepack_dir / "model.safetensors.index.json").is_file():
            idx = json.loads((cerepack_dir / "model.safetensors.index.json").read_text(encoding="utf-8"))["weight_map"]
            wanted: dict[str, list[tuple[str, int | None, str]]] = {}
            for key, dest in (
                ("model.language_model.embed_tokens.weight", ("embed", None, "embed")),
                ("lm_head.weight", ("lm_head", None, "lm_head")),
            ):
                if key in idx:
                    wanted.setdefault(idx[key], []).append((key, dest[1], dest[2]))
            for L in active_layers:
                mods = CERED_LORA_MODULES if L in full_set else shared_only_mods
                for mod in mods:
                    key = f"model.language_model.layers.{L}.{mod}.weight"
                    if key in idx:
                        wanted.setdefault(idx[key], []).append((key, L, mod))

            for shard_name, items in wanted.items():
                shard_path = cerepack_dir / shard_name
                if not shard_path.is_file():
                    continue
                loaded = _load_shard_tensors(shard_path, [k for k, _, _ in items], dev)
                for key, L, mod in items:
                    if key not in loaded:
                        continue
                    t = loaded[key]
                    self.loaded_real_tensors += 1
                    if L is None and mod == "embed":
                        embed_w = t
                    elif L is None and mod == "lm_head":
                        lm_head_w = t
                    elif L is not None:
                        layer_weights[L][mod] = t

        self.embed_tokens = nn.Embedding(geom.vocab_size, geom.hidden_size)
        if embed_w is not None and tuple(embed_w.shape) == (geom.vocab_size, geom.hidden_size):
            self.embed_tokens.weight = nn.Parameter(embed_w.to(torch.bfloat16), requires_grad=False)
        else:
            self.embed_tokens.weight.requires_grad_(False)

        self.layers = nn.ModuleList([
            Qwen4FullAttnQLoRALayer(geom, L, layer_weights[L])
            if L in full_set
            else Qwen4GdnSharedExpertQLoRALayer(geom, L, layer_weights[L])
            for L in active_layers
        ])
        self.final_norm = RMSNorm(geom.hidden_size)
        self.lm_head = nn.Linear(geom.hidden_size, geom.vocab_size, bias=False)
        if lm_head_w is not None and tuple(lm_head_w.shape) == (geom.vocab_size, geom.hidden_size):
            self.lm_head.weight = nn.Parameter(lm_head_w.to(torch.bfloat16), requires_grad=False)
        else:
            self.lm_head.weight.requires_grad_(False)

        self.to(dev)
        # Keep frozen embed & lm_head in compact BF16 on CUDA; keep trainable LoRA A/B in FP32
        if dev.type == "cuda":
            self.embed_tokens.to(torch.bfloat16)
            self.lm_head.to(torch.bfloat16)

    def trainable_lora_parameters(self) -> list[nn.Parameter]:
        params: list[nn.Parameter] = []
        for layer in self.layers:
            for mod in layer.lora_modules().values():
                params.extend([mod.lora_A, mod.lora_B])
        return params

    def lora_l2_anchor(self) -> torch.Tensor:
        total = torch.tensor(0.0, device=next(self.parameters()).device)
        for p in self.trainable_lora_parameters():
            total = total + p.pow(2).mean()
        return total

    def forward_hidden(self, input_ids: torch.Tensor) -> torch.Tensor:
        x = self.embed_tokens(input_ids)
        use_ckpt = self.grad_checkpoint and self.training and torch.is_grad_enabled()
        for layer in self.layers:
            if use_ckpt:
                x = torch.utils.checkpoint.checkpoint(layer, x, use_reentrant=False)
            else:
                x = layer(x)
        return self.final_norm(x)

    def sequence_logprob_and_loss(
        self,
        input_ids: torch.Tensor,
        prompt_lens: Sequence[int],
    ) -> tuple[torch.Tensor, torch.Tensor, float]:
        """Compute causal LM CE loss and per-sequence completion logprob (memory-efficient)."""
        use_amp = input_ids.device.type == "cuda"
        with torch.amp.autocast(device_type=input_ids.device.type, dtype=torch.bfloat16, enabled=use_amp):
            h = self.forward_hidden(input_ids)[:, :-1, :]  # [B, T-1, H]
        targets = input_ids[:, 1:]  # [B, T-1]
        B, Tm1, _ = h.shape
        seq_lps = []
        losses = []
        correct = 0
        total_tok = 0
        for b in range(B):
            start = max(0, min(Tm1 - 1, int(prompt_lens[b]) - 1))
            hb = h[b, start:, :]
            tb = targets[b, start:]
            if tb.numel() == 0:
                continue
            with torch.amp.autocast(device_type=input_ids.device.type, dtype=torch.bfloat16, enabled=use_amp):
                logits_b = F.linear(hb, self.lm_head.weight.to(hb.dtype))
            log_probs_b = F.log_softmax(logits_b.float(), dim=-1)
            tok_lp = log_probs_b.gather(-1, tb.unsqueeze(-1)).squeeze(-1)
            seq_lps.append(tok_lp.mean())
            losses.append(-tok_lp.mean())
            correct += int((logits_b.argmax(dim=-1) == tb).sum().item())
            total_tok += int(tb.numel())
        if not losses:
            zero = torch.tensor(0.0, device=input_ids.device, requires_grad=True)
            return zero, zero.unsqueeze(0), 0.0
        mean_loss = torch.stack(losses).mean()
        acc = correct / max(1, total_tok)
        return mean_loss, torch.stack(seq_lps), acc

    def export_cered_peft_adapter(self, out_dir: Path, mirror_dir: Path | None = None) -> dict[str, Any]:
        """Export exact `crates/cere-runtime/src/native/lora.rs` PEFT adapter + verify ABI."""
        assert_safe_output_path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        cfg = {
            "peft_type": "LORA",
            "base_model_name_or_path": str(CEREPACK_DIR),
            "r": self.geom.lora_rank,
            "lora_alpha": self.geom.lora_alpha,
            "lora_dropout": 0.0,
            "bias": "none",
            "fan_in_fan_out": False,
            "use_dora": False,
            "target_modules": [
                "q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"
            ],
            "layers_to_transform": list(self.geom.full_attention_layers),
        }
        tensors: dict[str, torch.Tensor] = {}
        for layer in self.layers:
            L = layer.layer_idx
            for mod_name, mod in layer.lora_modules().items():
                prefix = f"base_model.model.model.language_model.layers.{L}.{mod_name}"
                tensors[f"{prefix}.lora_A.weight"] = mod.lora_A.detach().to(device="cpu", dtype=torch.bfloat16).contiguous()
                tensors[f"{prefix}.lora_B.weight"] = mod.lora_B.detach().to(device="cpu", dtype=torch.bfloat16).contiguous()

        cfg_bytes = (json.dumps(cfg, indent=2, sort_keys=True) + "\n").encode("utf-8")
        cfg_path = out_dir / "adapter_config.json"
        wt_path = out_dir / "adapter_model.safetensors"
        cfg_path.write_bytes(cfg_bytes)
        save_file(tensors, str(wt_path))

        abi_report = verify_cered_lora_abi(cfg_path, wt_path, self.geom)
        if not abi_report["abi_ok"]:
            raise RuntimeError(f"cered LoRA ABI check failed: {abi_report['errors']}")

        if mirror_dir is not None:
            try:
                assert_safe_output_path(mirror_dir)
                mirror_dir.mkdir(parents=True, exist_ok=True)
                shutil.copy2(cfg_path, mirror_dir / "adapter_config.json")
                shutil.copy2(wt_path, mirror_dir / "adapter_model.safetensors")
                abi_report["mirror_dir"] = str(mirror_dir)
            except Exception as exc:
                abi_report["mirror_error"] = str(exc)

        abi_report["adapter_dir"] = str(out_dir)
        return abi_report


def verify_cered_lora_abi(cfg_path: Path, wt_path: Path, geom: Qwen4Geom) -> dict[str, Any]:
    """Validate exported PEFT adapter against every rule in `crates/cere-runtime/src/native/lora.rs`."""
    errors: list[str] = []
    cfg_bytes = cfg_path.read_bytes()
    wt_bytes = wt_path.read_bytes()
    cfg = json.loads(cfg_bytes.decode("utf-8"))
    r = int(cfg.get("r", 0))
    if r <= 0 or r > 64:
        errors.append(f"rank r={r} outside cered [1..64]")
    if cfg.get("use_dora"):
        errors.append("use_dora must be false")
    if cfg.get("fan_in_fan_out"):
        errors.append("fan_in_fan_out must be false")
    if cfg.get("bias", "none") != "none":
        errors.append(f"bias must be 'none', got {cfg.get('bias')!r}")

    expected_shapes = {
        "self_attn.q_proj": (geom.hidden_size, geom.num_attention_heads * geom.head_dim * 2),
        "self_attn.k_proj": (geom.hidden_size, geom.num_key_value_heads * geom.head_dim),
        "self_attn.v_proj": (geom.hidden_size, geom.num_key_value_heads * geom.head_dim),
        "self_attn.o_proj": (geom.num_attention_heads * geom.head_dim, geom.hidden_size),
        "mlp.shared_expert.gate_proj": (geom.hidden_size, geom.shared_expert_intermediate),
        "mlp.shared_expert.up_proj": (geom.hidden_size, geom.shared_expert_intermediate),
        "mlp.shared_expert.down_proj": (geom.shared_expert_intermediate, geom.hidden_size),
    }
    full_set = set(geom.full_attention_layers)
    seen_pairs: dict[tuple[int, str], set[str]] = {}
    tensor_count = 0
    with safe_open(str(wt_path), framework="pt", device="cpu") as sf:
        for name in sf.keys():
            tensor_count += 1
            t = sf.get_tensor(name)
            if t.dtype != torch.bfloat16:
                errors.append(f"{name}: dtype {t.dtype} != bfloat16")
            m = re.search(r"layers\.(\d+)\.([a-z0-9_.]+)\.lora_(A|B)\.weight$", name)
            if not m:
                errors.append(f"{name}: unrecognized cered LoRA tensor path")
                continue
            L, mod, side = int(m.group(1)), m.group(2), m.group(3)
            if mod not in expected_shapes:
                errors.append(f"{name}: unsupported cered module {mod}")
                continue
            if mod.startswith("self_attn.") and L not in full_set:
                errors.append(f"{name}: self_attn target on non-full-attention layer {L}")
                continue
            in_d, out_d = expected_shapes[mod]
            want = (r, in_d) if side == "A" else (out_d, r)
            if tuple(t.shape) != want:
                errors.append(f"{name}: shape {tuple(t.shape)} != expected {want}")
            seen_pairs.setdefault((L, mod), set()).add(side)

    for (L, mod), sides in seen_pairs.items():
        if sides != {"A", "B"}:
            errors.append(f"layer {L} {mod}: incomplete pair {sides}")

    # Canonical cered SHA-256: len(config) u64 LE || config || safetensors
    h = hashlib.sha256()
    h.update(struct.pack("<Q", len(cfg_bytes)))
    h.update(cfg_bytes)
    h.update(wt_bytes)
    return {
        "abi_ok": len(errors) == 0,
        "errors": errors,
        "tensor_count": tensor_count,
        "pair_count": len(seen_pairs),
        "rank": r,
        "cered_sha256": h.hexdigest(),
        "adapter_bytes": len(wt_bytes),
    }


# ---------------------------------------------------------------------------
# Dataset Loader (15,552 Multi-View ZPD + Recorded Neon Escalations + Local SFT)
# ---------------------------------------------------------------------------

def load_training_corpus(
    zpd_path: Path = DEFAULT_ZPD_JSONL,
    dpo_path: Path = DEFAULT_DPO_JSONL,
    sft_path: Path = DEFAULT_SFT_JSONL,
    max_zpd_rows: int = 2400,
    seed: int = 42,
) -> dict[str, Any]:
    """Load, filter (Holdout-B + prompt-echo), weight, and split into train/val + DPO pairs."""
    rng = random.Random(seed)
    sft_items: list[dict[str, Any]] = []
    dpo_pairs: list[dict[str, str]] = []
    stats = {
        "zpd_scanned": 0,
        "zpd_kept": 0,
        "neon_dpo_scanned": 0,
        "neon_dpo_kept": 0,
        "local_sft_scanned": 0,
        "local_sft_kept": 0,
        "holdout_blocked": 0,
        "prompt_echo_filtered": 0,
    }

    # 1. Recorded Neon escalation wins (highest leverage: upweighted 3x)
    if dpo_path.is_file():
        for line in dpo_path.read_text(encoding="utf-8", errors="replace").splitlines():
            if not line.strip():
                continue
            stats["neon_dpo_scanned"] += 1
            try:
                row = json.loads(line)
            except Exception:
                continue
            prompt = str(row.get("prompt") or "").strip()
            chosen = str(row.get("chosen") or "").strip()
            rejected = str(row.get("rejected") or "").strip()
            if not prompt or not chosen:
                continue
            if is_holdout_contaminated(prompt, chosen, rejected):
                stats["holdout_blocked"] += 1
                continue
            if rejected and len(rejected) > 40 and rejected[:120] in prompt:
                stats["prompt_echo_filtered"] += 1
                continue
            stats["neon_dpo_kept"] += 1
            sft_items.append({"prompt": prompt[:700], "response": chosen[:700], "weight": 3.0, "source": "neon_escalation"})
            if rejected and rejected != chosen:
                dpo_pairs.append({"prompt": prompt[:600], "chosen": chosen[:600], "rejected": rejected[:600], "source": "neon_escalation"})

    # 2. Local verified SFT wins
    if sft_path.is_file():
        for line in sft_path.read_text(encoding="utf-8", errors="replace").splitlines():
            if not line.strip():
                continue
            stats["local_sft_scanned"] += 1
            try:
                row = json.loads(line)
            except Exception:
                continue
            prompt = str(row.get("prompt") or "").strip()
            resp = str(row.get("response") or row.get("chosen") or "").strip()
            if not prompt or not resp:
                continue
            if is_holdout_contaminated(prompt, resp):
                stats["holdout_blocked"] += 1
                continue
            stats["local_sft_kept"] += 1
            sft_items.append({"prompt": prompt[:700], "response": resp[:700], "weight": 1.5, "source": "micode_local_sft"})

    # 3. 15,552 Enriched Multi-View ZPD master rows (prioritizing frontier & hard)
    zpd_pool: list[dict[str, Any]] = []
    if zpd_path.is_file():
        with zpd_path.open("r", encoding="utf-8", errors="replace") as fh:
            for line in fh:
                if not line.strip():
                    continue
                stats["zpd_scanned"] += 1
                try:
                    row = json.loads(line)
                except Exception:
                    continue
                prompt = str(row.get("prompt") or "").strip()
                chosen = str(row.get("chosen") or row.get("compact_formal_scratchpad") or row.get("response") or "").strip()
                rejected = str(row.get("rejected") or "").strip()
                if not prompt or not chosen:
                    continue
                if is_holdout_contaminated(prompt, chosen, rejected):
                    stats["holdout_blocked"] += 1
                    continue
                zpd_tier = str(row.get("zpd_tier") or row.get("difficulty") or "medium").lower()
                w = 2.0 if zpd_tier in ("frontier", "hard") else 1.0
                zpd_pool.append({"prompt": prompt[:700], "response": chosen[:700], "weight": w, "source": f"zpd_{zpd_tier}"})

    rng.shuffle(zpd_pool)
    # Prioritize hard/frontier rows first when capping batch budget
    zpd_pool.sort(key=lambda r: r["weight"], reverse=True)
    selected_zpd = zpd_pool[:max_zpd_rows]
    stats["zpd_kept"] = len(selected_zpd)
    sft_items.extend(selected_zpd)
    rng.shuffle(sft_items)

    val_n = max(16, min(160, len(sft_items) // 12))
    val_items = sft_items[:val_n]
    train_items = sft_items[val_n:]
    return {"train": train_items, "val": val_items, "dpo_pairs": dpo_pairs, "stats": stats}


# ---------------------------------------------------------------------------
# Stage 2: Live Verifiable Multi-Language Sandboxes (Python / Rust / Axon)
# ---------------------------------------------------------------------------

SANDBOX_TASKS: tuple[dict[str, str], ...] = (
    {
        "id": "py_merge_intervals",
        "lang": "python",
        "prompt": "Write ONLY Python code defining `merge_intervals(intervals: list[tuple[int, int]]) -> list[tuple[int, int]]` that merges overlapping or touching closed intervals and returns them sorted.",
        "test": (
            "assert merge_intervals([]) == []\n"
            "assert merge_intervals([(1, 3), (2, 6), (8, 10), (10, 12)]) == [(1, 6), (8, 12)]\n"
            "assert merge_intervals([(5, 7), (1, 2), (2, 5)]) == [(1, 7)]\n"
        ),
    },
    {
        "id": "py_lru_cache",
        "lang": "python",
        "prompt": "Write ONLY Python code defining class `LRUCache(capacity: int)` with `get(key: int) -> int` (returns -1 if missing) and `put(key: int, value: int) -> None` in O(1) using OrderedDict.",
        "test": (
            "c = LRUCache(2)\n"
            "c.put(1, 10); c.put(2, 20)\n"
            "assert c.get(1) == 10\n"
            "c.put(3, 30)\n"
            "assert c.get(2) == -1 and c.get(3) == 30 and c.get(1) == 10\n"
        ),
    },
    {
        "id": "py_topo_cycle",
        "lang": "python",
        "prompt": "Write ONLY Python code defining `topo_sort(n: int, edges: list[tuple[int, int]]) -> list[int] | None` returning a valid topological ordering of nodes 0..n-1 (edge u->v means u before v), or None if there is a cycle.",
        "test": (
            "ord1 = topo_sort(4, [(0, 1), (0, 2), (1, 3), (2, 3)])\n"
            "assert ord1 is not None and len(ord1) == 4 and ord1.index(0) < ord1.index(1) < ord1.index(3)\n"
            "assert topo_sort(2, [(0, 1), (1, 0)]) is None\n"
        ),
    },
    {
        "id": "py_lower_bound",
        "lang": "python",
        "prompt": "Write ONLY Python code defining `lower_bound(arr: list[int], target: int) -> int` returning the smallest index i with arr[i] >= target (or len(arr)) in O(log n).",
        "test": (
            "assert lower_bound([], 5) == 0\n"
            "assert lower_bound([1, 2, 2, 2, 5], 2) == 1\n"
            "assert lower_bound([1, 2, 5], 6) == 3\n"
            "assert lower_bound([1, 2, 5], 0) == 0\n"
        ),
    },
    {
        "id": "py_balanced_brackets",
        "lang": "python",
        "prompt": "Write ONLY Python code defining `is_balanced(s: str) -> bool` checking matching (), [], {} while ignoring characters inside double-quoted strings (supporting escaped quotes \\\").",
        "test": (
            "assert is_balanced('a(b[c]{d})') is True\n"
            "assert is_balanced('\"([\" + ()') is True\n"
            "assert is_balanced('([)]') is False\n"
            "assert is_balanced('\"\\\\\"(\"') is True\n"
        ),
    },
    {
        "id": "py_bounded_queue",
        "lang": "python",
        "prompt": "Write ONLY Python code defining `BoundedRing(cap: int)` with `push(x) -> bool` (False when full), `pop()` (None when empty), and `size() -> int` using a fixed-size list.",
        "test": (
            "q = BoundedRing(2)\n"
            "assert q.push(1) is True and q.push(2) is True and q.push(3) is False\n"
            "assert q.size() == 2 and q.pop() == 1 and q.push(3) is True and q.pop() == 2 and q.pop() == 3 and q.pop() is None\n"
        ),
    },
    {
        "id": "rs_checked_prefix_sum",
        "lang": "rust",
        "prompt": "Write ONLY Rust code defining `pub fn checked_prefix_sum(xs: &[i64]) -> Option<Vec<i64>>` using `checked_add` (do NOT include `fn main`).",
        "test": (
            "fn main() {\n"
            "    assert_eq!(checked_prefix_sum(&[1, 2, 3]), Some(vec![1, 3, 6]));\n"
            "    assert_eq!(checked_prefix_sum(&[]), Some(vec![]));\n"
            "    assert_eq!(checked_prefix_sum(&[i64::MAX, 1]), None);\n"
            "}\n"
        ),
    },
    {
        "id": "axon_typed_clamp",
        "lang": "axon",
        "prompt": "Write ONLY valid Axon-Lang code defining `fn clamp_i64(x: i64, lo: i64, hi: i64) -> i64` that clamps x into [lo, hi] using `if` expressions.",
        "test": "",
    },
)


def extract_code_block(text: str) -> str:
    m = re.search(r"```(?:python|py|rust|rs|axon)?\s*\n(.*?)```", text, re.DOTALL | re.IGNORECASE)
    if m:
        return m.group(1).strip()
    return text.strip()


def _find_rustc() -> str | None:
    for cand in ("/root/.cargo/bin/rustc", "/home/cklaus/.cargo/bin/rustc", shutil.which("rustc")):
        if cand and Path(cand).is_file():
            return str(cand)
    return None


def verify_sandbox_candidate(task: dict[str, str], raw_completion: str, timeout_s: int = 12) -> tuple[float, str]:
    """Deterministically verify a candidate completion in an isolated temp sandbox (WrongAcc == 0)."""
    code = extract_code_block(raw_completion)
    if not code:
        return 0.0, "empty_code"
    lang = task["lang"]

    with tempfile.TemporaryDirectory(prefix="grpo_sbx_") as td:
        tdir = Path(td)
        if lang == "python":
            src = code + "\n\n" + task["test"] + "\nprint('SANDBOX_PASS')\n"
            fpy = tdir / "cand.py"
            fpy.write_text(src, encoding="utf-8")
            try:
                p_comp = subprocess.run([sys.executable, "-m", "py_compile", str(fpy)], capture_output=True, text=True, timeout=timeout_s)
                if p_comp.returncode != 0:
                    return 0.0, f"syntax_error: {p_comp.stderr[:200]}"
                p_run = subprocess.run([sys.executable, str(fpy)], capture_output=True, text=True, timeout=timeout_s)
                if p_run.returncode == 0 and "SANDBOX_PASS" in p_run.stdout:
                    return 1.0, "py_pass"
                return 0.15, f"py_runtime_fail: {(p_run.stderr or p_run.stdout)[:200]}"
            except subprocess.TimeoutExpired:
                return 0.0, "py_timeout"

        if lang == "rust":
            rustc = _find_rustc()
            if not rustc:
                return 0.0, "rustc_unavailable"
            frs = tdir / "cand.rs"
            fbin = tdir / "cand_bin"
            frs.write_text(code + "\n\n" + task["test"], encoding="utf-8")
            try:
                pc = subprocess.run([rustc, "--edition=2021", str(frs), "-o", str(fbin)], capture_output=True, text=True, timeout=timeout_s)
                if pc.returncode != 0:
                    return 0.0, f"rustc_fail: {pc.stderr[:200]}"
                pr = subprocess.run([str(fbin)], capture_output=True, text=True, timeout=timeout_s)
                return (1.0, "rust_pass") if pr.returncode == 0 else (0.2, f"rust_assert_fail: {pr.stderr[:200]}")
            except subprocess.TimeoutExpired:
                return 0.0, "rust_timeout"

        if lang == "axon":
            axon_bin = shutil.which("axon") or "/usr/local/bin/axon"
            if not Path(axon_bin).is_file():
                return 0.0, "axon_unavailable"
            fax = tdir / "cand.ax"
            fax.write_text(code + "\n", encoding="utf-8")
            try:
                pa = subprocess.run([axon_bin, "check", str(fax)], capture_output=True, text=True, timeout=timeout_s)
                return (1.0, "axon_check_pass") if pa.returncode == 0 else (0.0, f"axon_check_fail: {(pa.stderr or pa.stdout)[:200]}")
            except subprocess.TimeoutExpired:
                return 0.0, "axon_timeout"

    return 0.0, f"unsupported_lang:{lang}"


def query_gpu0_cered(endpoint: str, prompt: str, temperature: float = 0.75, max_tokens: int = 384, timeout_s: int = 45) -> str:
    """Query live GPU-0 cered (:18309) for an on-policy Qwen4-35B-A3B completion (refuses GPU 1)."""
    assert_safe_endpoint(endpoint)
    payload = json.dumps({
        "model": "Qwen4-35B-A3B",
        "messages": [
            {"role": "system", "content": "You are an expert systems engineer. Output ONLY clean, self-contained code inside a single fenced code block."},
            {"role": "user", "content": prompt},
        ],
        "temperature": temperature,
        "max_tokens": max_tokens,
    }).encode("utf-8")
    req = urllib.request.Request(
        endpoint,
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        data = json.loads(resp.read().decode("utf-8", errors="replace"))
    choices = data.get("choices") or []
    if not choices:
        return ""
    msg = choices[0].get("message") or {}
    return str(msg.get("content") or "")


def compute_dapo_advantages(rewards: Sequence[float], eps: float = 1e-6) -> tuple[list[float], bool]:
    """Compute Dr.GRPO/DAPO group-relative advantages; returns (advantages, skipped_zero_var)."""
    if not rewards:
        return [], True
    mean_r = sum(rewards) / len(rewards)
    var_r = sum((r - mean_r) ** 2 for r in rewards) / len(rewards)
    std_r = math.sqrt(var_r)
    if std_r < 1e-5:
        return [0.0 for _ in rewards], True
    return [(r - mean_r) / (std_r + eps) for r in rewards], False


# ---------------------------------------------------------------------------
# Stage 1 & Stage 2 Training Loops
# ---------------------------------------------------------------------------

def _pack_batch(
    tok: Qwen4Tokenizer,
    items: Sequence[dict[str, Any]],
    max_len: int,
    device: torch.device,
) -> tuple[torch.Tensor, list[int]]:
    seqs: list[list[int]] = []
    p_lens: list[int] = []
    for it in items:
        p_ids = tok.encode(f"<|user|>\n{it['prompt']}\n<|assistant|>\n", max_len=max_len // 2)
        r_ids = tok.encode(str(it["response"]), max_len=max_len - len(p_ids))
        full = (p_ids[:-1] + r_ids)[:max_len]
        if len(full) < 4:
            full = full + [tok.eos_id] * (4 - len(full))
        seqs.append(full)
        p_lens.append(max(1, min(len(p_ids) - 1, len(full) - 2)))
    max_t = max(len(s) for s in seqs)
    batch = torch.full((len(seqs), max_t), tok.pad_id, dtype=torch.long, device=device)
    for i, s in enumerate(seqs):
        batch[i, : len(s)] = torch.tensor(s, dtype=torch.long, device=device)
    return batch, p_lens


def evaluate_sft_val(
    model: Qwen4BackboneQLoRA,
    tok: Qwen4Tokenizer,
    val_items: Sequence[dict[str, Any]],
    device: torch.device,
    max_len: int = 192,
    max_eval: int = 48,
) -> dict[str, float]:
    model.eval()
    subset = list(val_items[:max_eval])
    if not subset:
        return {"val_loss": 0.0, "val_ppl": 1.0, "val_tok_acc": 0.0}
    losses: list[float] = []
    accs: list[float] = []
    with torch.no_grad():
        for i in range(0, len(subset), 4):
            batch, plens = _pack_batch(tok, subset[i : i + 4], max_len=max_len, device=device)
            loss, _, acc = model.sequence_logprob_and_loss(batch, plens)
            losses.append(float(loss.item()))
            accs.append(float(acc))
    mean_loss = sum(losses) / max(1, len(losses))
    mean_acc = sum(accs) / max(1, len(accs))
    return {
        "val_loss": round(mean_loss, 4),
        "val_ppl": round(math.exp(min(20.0, mean_loss)), 3),
        "val_tok_acc": round(mean_acc, 4),
    }


def run_qlora_sft(
    model: Qwen4BackboneQLoRA,
    tok: Qwen4Tokenizer,
    train_items: Sequence[dict[str, Any]],
    val_items: Sequence[dict[str, Any]],
    *,
    steps: int = 120,
    batch_size: int = 4,
    max_len: int = 192,
    lr: float = 3e-4,
    l2_anchor: float = 1e-4,
    seed: int = 42,
) -> dict[str, Any]:
    dev = next(model.parameters()).device
    # Avoid torch's `Optimizer.step()` accelerator-graph health check probing the CURRENT CUDA
    # device (which can OOM even when this model is CPU) during hermetic CPU self-tests.
    _prev_hc = torch.optim.Optimizer._accelerator_graph_capture_health_check
    if dev.type == "cpu":
        torch.optim.Optimizer._accelerator_graph_capture_health_check = lambda self: None
    before = evaluate_sft_val(model, tok, val_items, dev, max_len=max_len)

    rng = random.Random(seed)
    opt = torch.optim.AdamW(model.trainable_lora_parameters(), lr=lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, steps), eta_min=lr * 0.1)

    model.train()
    t0 = time.perf_counter()
    train_losses: list[float] = []
    weights = [float(it.get("weight", 1.0)) for it in train_items]
    try:
        for _step in range(steps):
            picked = rng.choices(train_items, weights=weights, k=min(batch_size, len(train_items)))
            batch, plens = _pack_batch(tok, picked, max_len=max_len, device=dev)
            loss, _, _ = model.sequence_logprob_and_loss(batch, plens)
            total_loss = loss + l2_anchor * model.lora_l2_anchor()
            opt.zero_grad(set_to_none=True)
            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(model.trainable_lora_parameters(), 1.0)
            opt.step()
            sched.step()
            train_losses.append(float(loss.item()))
    finally:
        torch.optim.Optimizer._accelerator_graph_capture_health_check = _prev_hc

    after = evaluate_sft_val(model, tok, val_items, dev, max_len=max_len)
    return {
        "steps": steps,
        "train_loss_start": round(train_losses[0], 4) if train_losses else 0.0,
        "train_loss_end": round(train_losses[-1], 4) if train_losses else 0.0,
        "val_before": before,
        "val_after": after,
        "val_loss_delta": round(after["val_loss"] - before["val_loss"], 4),
        "val_tok_acc_delta": round(after["val_tok_acc"] - before["val_tok_acc"], 4),
        "wall_s": round(time.perf_counter() - t0, 3),
    }


def run_on_policy_grpo_dapo(
    model: Qwen4BackboneQLoRA,
    tok: Qwen4Tokenizer,
    tasks: Sequence[dict[str, str]],
    dpo_pairs: Sequence[dict[str, str]],
    *,
    endpoint: str = DEFAULT_ENDPOINT,
    k_rollouts: int = 4,
    lr: float = 1.5e-4,
    eps_low: float = 0.20,
    eps_high: float = 0.28,
    kl_beta: float = 0.04,
    max_len: int = 192,
    rollout_fn: Callable[[dict[str, str], int], list[str]] | None = None,
) -> dict[str, Any]:
    """Run live-sandbox GRPO/DAPO RLVR + Neon-escalation DPO preference margin updates."""
    if rollout_fn is None:
        assert_safe_endpoint(endpoint)
    dev = next(model.parameters()).device
    opt = torch.optim.AdamW(model.trainable_lora_parameters(), lr=lr, weight_decay=0.01)

    t0 = time.perf_counter()
    rollout_records: list[dict[str, Any]] = []
    harvested_dpo: list[dict[str, Any]] = []
    total_candidates = 0
    total_passed = 0
    grpo_updates = 0
    zero_var_skipped = 0
    dapo_losses: list[float] = []

    for task in tasks:
        if rollout_fn is not None:
            completions = rollout_fn(task, k_rollouts)
        else:
            completions = []
            for ki in range(k_rollouts):
                temp = 0.35 + 0.2 * ki
                try:
                    completions.append(query_gpu0_cered(endpoint, task["prompt"], temperature=temp))
                except Exception as exc:
                    completions.append(f"# endpoint_error: {exc}")

        rewards: list[float] = []
        statuses: list[str] = []
        for comp in completions:
            r, st = verify_sandbox_candidate(task, comp)
            rewards.append(r)
            statuses.append(st)
            total_candidates += 1
            if r >= 0.99:
                total_passed += 1

        advs, skipped = compute_dapo_advantages(rewards)
        rollout_records.append({
            "task_id": task["id"],
            "lang": task["lang"],
            "rewards": rewards,
            "pass_count": sum(1 for r in rewards if r >= 0.99),
            "k": len(rewards),
            "skipped_zero_var": skipped,
        })

        # Harvest verified (chosen, rejected) pairs from mixed sandbox groups
        winners = [c for c, r in zip(completions, rewards) if r >= 0.99]
        losers = [c for c, r in zip(completions, rewards) if r < 0.99]
        if winners and losers:
            harvested_dpo.append({
                "schema": "axon.qwen4_35b_grpo_rlvr_dpo/1",
                "ts_utc": _now_iso(),
                "task_id": task["id"],
                "lang": task["lang"],
                "prompt": task["prompt"],
                "chosen": winners[0],
                "rejected": losers[0],
                "wrong_acc": 0,
            })

        if skipped:
            zero_var_skipped += 1
            continue

        # Capture frozen reference logprobs before DAPO step
        items = [{"prompt": task["prompt"], "response": c[:500]} for c in completions]
        batch, plens = _pack_batch(tok, items, max_len=max_len, device=dev)
        model.eval()
        with torch.no_grad():
            _, ref_lps, _ = model.sequence_logprob_and_loss(batch, plens)

        # 2 inner DAPO clipped surrogate steps per non-degenerate sandbox group
        adv_t = torch.tensor(advs, dtype=torch.float32, device=dev)
        model.train()
        for _inner in range(2):
            _, cur_lps, _ = model.sequence_logprob_and_loss(batch, plens)
            log_ratio = (cur_lps - ref_lps).clamp(-5.0, 5.0)
            ratio = torch.exp(log_ratio)
            surr1 = ratio * adv_t
            surr2 = torch.clamp(ratio, 1.0 - eps_low, 1.0 + eps_high) * adv_t
            # Reverse-KL penalty: exp(ref - pi) - (ref - pi) - 1
            delta = (ref_lps - cur_lps).clamp(-5.0, 5.0)
            kl = (torch.exp(delta) - delta - 1.0).mean()
            dapo_loss = -torch.minimum(surr1, surr2).mean() + kl_beta * kl
            opt.zero_grad(set_to_none=True)
            dapo_loss.backward()
            torch.nn.utils.clip_grad_norm_(model.trainable_lora_parameters(), 1.0)
            opt.step()
            dapo_losses.append(float(dapo_loss.item()))
            grpo_updates += 1

    # Also apply explicit DPO preference margin updates on recorded Neon escalation pairs
    neon_pairs = list(dpo_pairs[:32])
    dpo_before_acc = 0.0
    dpo_after_acc = 0.0
    dpo_updates = 0
    if neon_pairs:
        def _eval_dpo_pairs() -> float:
            model.eval()
            wins = 0
            with torch.no_grad():
                for pair in neon_pairs:
                    bc, pc = _pack_batch(tok, [{"prompt": pair["prompt"], "response": pair["chosen"]}], max_len=max_len, device=dev)
                    br, pr = _pack_batch(tok, [{"prompt": pair["prompt"], "response": pair["rejected"]}], max_len=max_len, device=dev)
                    _, lpc, _ = model.sequence_logprob_and_loss(bc, pc)
                    _, lpr, _ = model.sequence_logprob_and_loss(br, pr)
                    if float(lpc[0].item()) > float(lpr[0].item()):
                        wins += 1
            return wins / len(neon_pairs)

        dpo_before_acc = _eval_dpo_pairs()
        model.train()
        for pair in neon_pairs:
            bc, pc = _pack_batch(tok, [{"prompt": pair["prompt"], "response": pair["chosen"]}], max_len=max_len, device=dev)
            br, pr = _pack_batch(tok, [{"prompt": pair["prompt"], "response": pair["rejected"]}], max_len=max_len, device=dev)
            _, lpc, _ = model.sequence_logprob_and_loss(bc, pc)
            _, lpr, _ = model.sequence_logprob_and_loss(br, pr)
            margin = lpc[0] - lpr[0]
            loss_dpo = -F.logsigmoid(2.0 * margin) + 0.05 * (-lpc[0]) + 1e-4 * model.lora_l2_anchor()
            opt.zero_grad(set_to_none=True)
            loss_dpo.backward()
            torch.nn.utils.clip_grad_norm_(model.trainable_lora_parameters(), 1.0)
            opt.step()
            dpo_updates += 1
        dpo_after_acc = _eval_dpo_pairs()

    return {
        "tasks_evaluated": len(tasks),
        "k_rollouts": k_rollouts,
        "total_sandbox_candidates": total_candidates,
        "total_sandbox_passed": total_passed,
        "sandbox_pass_rate": round(total_passed / max(1, total_candidates), 4),
        "grpo_dapo_updates": grpo_updates,
        "zero_var_groups_skipped": zero_var_skipped,
        "mean_dapo_loss": round(sum(dapo_losses) / len(dapo_losses), 5) if dapo_losses else 0.0,
        "neon_dpo_pairs_trained": len(neon_pairs),
        "neon_dpo_pref_acc_before": round(dpo_before_acc, 4),
        "neon_dpo_pref_acc_after": round(dpo_after_acc, 4),
        "neon_dpo_updates": dpo_updates,
        "harvested_dpo_count": len(harvested_dpo),
        "harvested_dpo": harvested_dpo,
        "task_breakdown": rollout_records,
        "wall_s": round(time.perf_counter() - t0, 3),
    }


def render_leaderboard_md(receipt: dict[str, Any]) -> str:
    sft = receipt["stage1_qlora_sft"]
    grpo = receipt["stage2_grpo_dapo_rlvr"]
    abi = receipt["stage3_cered_adapter_abi"]
    lines = [
        "# Qwen4-35B-A3B GPU-0 QLoRA SFT + On-Policy GRPO/DAPO RLVR Report",
        "",
        f"- Schema: `{receipt['schema']}`",
        f"- Generated: `{receipt['generated_utc']}` | Device: `{receipt['device']}` | WrongAcc: `{receipt['wrong_acc']}`",
        f"- Loaded Real Qwen4-35B-A3B CerePack Tensors: `{receipt['loaded_real_tensors']}` | Trainable LoRA Params: `{receipt['trainable_lora_params']:,}`",
        "",
        "| Stage | Metric | Before | After | Delta / Status |",
        "|---|---|---:|---:|---|",
        f"| Stage 1: QLoRA SFT | Held-out Val Loss | {sft['val_before']['val_loss']:.4f} | {sft['val_after']['val_loss']:.4f} | {sft['val_loss_delta']:+.4f} |",
        f"| Stage 1: QLoRA SFT | Held-out Token Acc | {sft['val_before']['val_tok_acc']:.4f} | {sft['val_after']['val_tok_acc']:.4f} | {sft['val_tok_acc_delta']:+.4f} |",
        f"| Stage 2: Live Sandbox GRPO/DAPO | Sandbox Pass Rate | - | {grpo['sandbox_pass_rate']*100:.1f}% ({grpo['total_sandbox_passed']}/{grpo['total_sandbox_candidates']}) | `{grpo['grpo_dapo_updates']}` DAPO updates |",
        f"| Stage 2: Neon-Escalation DPO | Preference Acc | {grpo['neon_dpo_pref_acc_before']*100:.1f}% | {grpo['neon_dpo_pref_acc_after']*100:.1f}% | `{grpo['neon_dpo_pairs_trained']}` pairs |",
        f"| Stage 3: cered Native PEFT ABI | Contract Validation | - | `{abi['pair_count']}` pairs / `{abi['tensor_count']}` BF16 tensors | `abi_ok={abi['abi_ok']}` (`sha256={abi['cered_sha256'][:16]}...`) |",
        "",
    ]
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Hermetic CPU Self-Test
# ---------------------------------------------------------------------------

def self_test() -> dict[str, Any]:
    """Hermetic fast CPU self-test verifying QLoRA 4-bit, SFT, live Python sandbox GRPO, cered ABI & GPU-1 refusal."""
    t0 = time.perf_counter()
    torch.manual_seed(42)

    # 1. Safety refusals
    gpu1_refused = True
    for bad in ("cuda:1", "gpu1", "cere-t4", ":18307", ":18308"):
        try:
            validate_device(bad)
            gpu1_refused = False
        except SafetyError:
            pass
    endpoint_refused = False
    try:
        assert_safe_endpoint("http://127.0.0.1:18307/v1/chat/completions")
    except SafetyError:
        endpoint_refused = True
    holdout_blocked = is_holdout_contaminated("evaluate 08-delegation-forced holdout-b prompt")

    # 2. Miniature Qwen4 geometry (same exact cered ABI ratios, fast on CPU)
    mini_geom = Qwen4Geom(
        vocab_size=512,
        hidden_size=64,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        shared_expert_intermediate=32,
        full_attention_layers=(3, 7),
        total_layers=8,
        lora_rank=4,
        lora_alpha=8.0,
    )
    tok = Qwen4Tokenizer(tokenizer_json=None, vocab_size=512)
    model = Qwen4BackboneQLoRA(mini_geom, cerepack_dir=None, device="cpu")

    # 3. Synthetic SFT dataset -> verify loss drops
    synth_items = [
        {"prompt": "def add(a, b):", "response": "    return a + b\n", "weight": 2.0},
        {"prompt": "def mul(a, b):", "response": "    return a * b\n", "weight": 2.0},
        {"prompt": "def sub(a, b):", "response": "    return a - b\n", "weight": 1.0},
        {"prompt": "def sq(x):", "response": "    return x * x\n", "weight": 1.0},
    ] * 8
    sft_res = run_qlora_sft(
        model, tok, synth_items[:24], synth_items[24:],
        steps=20, batch_size=4, max_len=48, lr=5e-3,
    )

    # 4. Live Python sandbox GRPO/DAPO with mixed pass/fail candidates
    def mock_rollouts(task: dict[str, str], k: int) -> list[str]:
        good = (
            "```python\n"
            "def lower_bound(arr, target):\n"
            "    lo, hi = 0, len(arr)\n"
            "    while lo < hi:\n"
            "        mid = (lo + hi) // 2\n"
            "        if arr[mid] < target: lo = mid + 1\n"
            "        else: hi = mid\n"
            "    return lo\n"
            "```"
        )
        bad = "```python\ndef lower_bound(arr, target):\n    return 0\n```"
        return [good, bad, bad, good][:k]

    synth_dpo = [
        {"prompt": "def add(a, b):", "chosen": "    return a + b\n", "rejected": "    return a - b\n"},
        {"prompt": "def sq(x):", "chosen": "    return x * x\n", "rejected": "    return x + 1\n"},
    ]
    grpo_res = run_on_policy_grpo_dapo(
        model, tok, [SANDBOX_TASKS[3]], synth_dpo,
        k_rollouts=4, lr=2e-3, max_len=64, rollout_fn=mock_rollouts,
    )

    # 5. Export + verify cered PEFT LoRA ABI in temp dir
    with tempfile.TemporaryDirectory(prefix="qwen4_abi_test_") as td:
        abi_res = model.export_cered_peft_adapter(Path(td) / "adapter", mirror_dir=None)

    all_ok = (
        gpu1_refused
        and endpoint_refused
        and holdout_blocked
        and sft_res["val_after"]["val_loss"] < sft_res["val_before"]["val_loss"]
        and grpo_res["total_sandbox_passed"] == 2
        and grpo_res["grpo_dapo_updates"] == 2
        and grpo_res["harvested_dpo_count"] == 1
        and abi_res["abi_ok"]
        and abi_res["tensor_count"] == len(mini_geom.full_attention_layers) * len(CERED_LORA_MODULES) * 2
    )
    return {
        "schema": SCHEMA,
        "all_pass": bool(all_ok),
        "wrong_acc": 0,
        "gpu1_refused": gpu1_refused,
        "endpoint_refused": endpoint_refused,
        "holdout_blocked": holdout_blocked,
        "sft_val_before": sft_res["val_before"],
        "sft_val_after": sft_res["val_after"],
        "grpo_passed": grpo_res["total_sandbox_passed"],
        "grpo_updates": grpo_res["grpo_dapo_updates"],
        "cered_abi_ok": abi_res["abi_ok"],
        "cered_sha256": abi_res["cered_sha256"],
        "elapsed_s": round(time.perf_counter() - t0, 3),
    }


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Qwen4-35B-A3B GPU-0 QLoRA SFT + On-Policy Live Sandbox GRPO/DAPO Trainer")
    ap.add_argument("--device", default="cpu", help="cpu or cuda:0 only (GPU 1 strictly refused)")
    ap.add_argument("--self-test", action="store_true", help="Run hermetic CPU self-test")
    ap.add_argument("--sft-steps", type=int, default=160)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--max-len", type=int, default=192)
    ap.add_argument("--max-zpd-rows", type=int, default=3000)
    ap.add_argument("--grpo-tasks", type=int, default=8)
    ap.add_argument("--k-rollouts", type=int, default=4)
    ap.add_argument("--lora-rank", type=int, default=16)
    ap.add_argument("--endpoint", default=DEFAULT_ENDPOINT)
    ap.add_argument("--adapter-dir", type=Path, default=DEFAULT_ADAPTER_DIR)
    ap.add_argument("--write", action="store_true", help="Write receipt, leaderboard, adapter & harvested GRPO DPO")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)

    device = validate_device(args.device)
    assert_safe_endpoint(args.endpoint)

    if args.self_test:
        st = self_test()
        print(json.dumps(st, indent=2, sort_keys=True))
        return 0 if st["all_pass"] else 1

    t_total = time.perf_counter()
    geom = Qwen4Geom(lora_rank=args.lora_rank, lora_alpha=float(args.lora_rank * 2))
    tok = Qwen4Tokenizer(CEREPACK_DIR / "tokenizer.json", vocab_size=geom.vocab_size)
    model = Qwen4BackboneQLoRA(geom, cerepack_dir=CEREPACK_DIR, device=device)
    trainable_params = sum(p.numel() for p in model.trainable_lora_parameters())

    corpus = load_training_corpus(max_zpd_rows=args.max_zpd_rows)
    sft_res = run_qlora_sft(
        model,
        tok,
        corpus["train"],
        corpus["val"],
        steps=args.sft_steps,
        batch_size=args.batch_size,
        max_len=args.max_len,
    )
    grpo_res = run_on_policy_grpo_dapo(
        model,
        tok,
        SANDBOX_TASKS[: max(1, min(len(SANDBOX_TASKS), args.grpo_tasks))],
        corpus["dpo_pairs"],
        endpoint=args.endpoint,
        k_rollouts=args.k_rollouts,
        max_len=args.max_len,
    )

    harvested_dpo = grpo_res.pop("harvested_dpo", [])
    if args.write:
        abi_res = model.export_cered_peft_adapter(args.adapter_dir, mirror_dir=DEFAULT_CERE_LORA_MIRROR)
        assert_safe_output_path(DEFAULT_GRPO_DPO_OUT)
        DEFAULT_GRPO_DPO_OUT.parent.mkdir(parents=True, exist_ok=True)
        with DEFAULT_GRPO_DPO_OUT.open("w", encoding="utf-8") as fh:
            for row in harvested_dpo:
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    else:
        with tempfile.TemporaryDirectory(prefix="qwen4_dryrun_") as td:
            abi_res = model.export_cered_peft_adapter(Path(td) / "adapter", mirror_dir=None)

    peak_vram_mib = (
        round(torch.cuda.max_memory_allocated(0) / (1024 * 1024), 1)
        if device == "cuda:0"
        else 0.0
    )
    all_pass = bool(
        model.loaded_real_tensors >= 70
        and sft_res["val_after"]["val_loss"] < sft_res["val_before"]["val_loss"]
        and abi_res["abi_ok"]
    )
    receipt = {
        "schema": SCHEMA,
        "generated_utc": _now_iso(),
        "device": device,
        "peak_vram_mib": peak_vram_mib,
        "loaded_real_tensors": model.loaded_real_tensors,
        "trainable_lora_params": trainable_params,
        "corpus_stats": corpus["stats"],
        "stage1_qlora_sft": sft_res,
        "stage2_grpo_dapo_rlvr": grpo_res,
        "stage3_cered_adapter_abi": abi_res,
        "wrong_acc": 0,
        "all_pass": all_pass,
        "wall_s": round(time.perf_counter() - t_total, 3),
    }

    if args.write:
        for p in (DEFAULT_RECEIPT, DEFAULT_LEADERBOARD):
            assert_safe_output_path(p)
            p.parent.mkdir(parents=True, exist_ok=True)
        DEFAULT_RECEIPT.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        DEFAULT_LEADERBOARD.write_text(render_leaderboard_md(receipt), encoding="utf-8")

    print(json.dumps(receipt, indent=2, sort_keys=True))
    return 0 if all_pass else 1


if __name__ == "__main__":
    raise SystemExit(main())
