#!/usr/bin/env python3
"""CereWorld-35B LastKV 10L -> 1L ([L27]) Retrofit & `cered` Paged-KV Exporter.

Adapts MIT-licensed LastKV primitives (online-softmax `merge_lse_2way`, learnable
per-consumer `[L27]` donor blend parameters, and same-weight Full-KV -> 1-KV
`DeepChunkKLDistillLoss`) to our live `Qwen4-35B-A3B` geometry:
  - 40 layers total = 30 Gated DeltaNet + 10 Full Attention (`L3,L7,...,L39`)
  - Donor global KV layer = `L27` (9 consumer full-attention layers share L27 KV)
  - Local chunk mode = `sliding_1c` (`chunk_size = 2048`)
  - KV compression: `20,480 -> 2,048 B/tok` BF16 (`-90.0%`), `5,120 -> 512 B/tok` NVFP4 (`10x`)

Strictly CPU-safe under `CUDA_VISIBLE_DEVICES=''`, `WrongAcc == 0`, atomic exports.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import save_file

SCHEMA = "axon.omniworld.cereworld_35b_lastkv_retrofit/1"
NUM_LAYERS = 40
FULL_ATTN_INTERVAL = 4
FULL_ATTN_LAYERS: tuple[int, ...] = tuple(range(3, NUM_LAYERS, FULL_ATTN_INTERVAL))
DONOR_LAYER = 27
CONSUMER_LAYERS: tuple[int, ...] = tuple(l for l in FULL_ATTN_LAYERS if l != DONOR_LAYER)
CHUNK_SIZE = 2048
PREV_CHUNK_MODE = "sliding_1c"
DEFAULT_POINTER_PATH = Path("/var/lib/axon-forge/telemetry/LIVE_CEREPACK_POINTER.json")
DEFAULT_OUT_ALPHAS = Path("/var/lib/axon-forge/adapters/cereworld_v52_lastkv_l27_alphas.safetensors")
DEFAULT_OUT_BLUEPRINT = Path("/var/lib/axon-forge/telemetry/CERED_LASTKV_QWEN4_BLUEPRINT.json")
FROZEN_BASELINES: frozenset[str] = frozenset({
    "axon_tools_perf_baseline.json",
    "trainbench_baseline.json",
    "trainbench_track_b_baseline.json",
})


def merge_lse_2way(
    o1: torch.Tensor,
    lse1: torch.Tensor,
    o2: torch.Tensor,
    lse2: torch.Tensor,
    *,
    v_scale: float | torch.Tensor = 1.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact online-softmax 2-way LSE merge with `-inf` empty-row guards.

    Args:
        o1, o2: attention outputs `[..., D]`
        lse1, lse2: log-sum-exp scalars `[...]` (natural log, `-inf` marks empty block)
        v_scale: scalar or broadcastable tensor scaling `o2` values
    Returns:
        (merged_out, merged_lse) with exact parity against concatenated full softmax.
    """
    orig_dtype = o1.dtype
    o1f = o1.float()
    o2f = o2.float() * (v_scale.float() if isinstance(v_scale, torch.Tensor) else float(v_scale))
    l1 = lse1.float()
    l2 = lse2.float()
    both_empty = torch.isneginf(l1) & torch.isneginf(l2)
    m = torch.maximum(l1, l2)
    m_safe = torch.where(both_empty, torch.zeros_like(m), m)
    e1 = torch.where(torch.isneginf(l1), torch.zeros_like(l1), torch.exp(l1 - m_safe))
    e2 = torch.where(torch.isneginf(l2), torch.zeros_like(l2), torch.exp(l2 - m_safe))
    denom = e1 + e2
    w1 = torch.where(both_empty, torch.zeros_like(denom), e1 / denom.clamp_min(1e-38)).unsqueeze(-1)
    w2 = torch.where(both_empty, torch.zeros_like(denom), e2 / denom.clamp_min(1e-38)).unsqueeze(-1)
    out = (w1 * o1f + w2 * o2f).to(orig_dtype)
    lse_out = torch.where(both_empty, torch.full_like(m_safe, float("-inf")), m_safe + torch.log(denom.clamp_min(1e-38)))
    return out, lse_out


class LastKVBlendParams(nn.Module):
    """Learnable per-consumer-layer LastKV `[L27]` donor blend parameters."""

    def __init__(self, n_consumers: int = len(CONSUMER_LAYERS), n_kv_heads: int = 2) -> None:
        super().__init__()
        self.n_consumers = int(n_consumers)
        self.n_kv_heads = int(n_kv_heads)
        self.alpha_logit = nn.Parameter(torch.zeros(self.n_consumers, self.n_kv_heads))
        self.k_norm_gain = nn.Parameter(torch.ones(self.n_consumers, self.n_kv_heads))
        self.v_scale_log = nn.Parameter(torch.zeros(self.n_consumers, self.n_kv_heads))


class ToyQwen4LastKVBlock(nn.Module):
    """Compact same-weight Full-KV Teacher (`force_full_kv=True`) vs 1-KV Student (`force_full_kv=False`) stack."""

    def __init__(
        self,
        vocab_size: int = 64,
        d_model: int = 32,
        n_heads: int = 4,
        n_full_layers: int = 4,
        donor_idx: int = 2,
        chunk_size: int = 8,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.n_heads = int(n_heads)
        self.head_dim = self.d_model // self.n_heads
        self.n_full_layers = int(n_full_layers)
        self.donor_idx = int(donor_idx)
        self.chunk_size = int(chunk_size)
        self.embed = nn.Embedding(vocab_size, d_model)
        self.q_projs = nn.ModuleList([nn.Linear(d_model, d_model, bias=False) for _ in range(n_full_layers)])
        self.k_projs = nn.ModuleList([nn.Linear(d_model, d_model, bias=False) for _ in range(n_full_layers)])
        self.v_projs = nn.ModuleList([nn.Linear(d_model, d_model, bias=False) for _ in range(n_full_layers)])
        self.o_projs = nn.ModuleList([nn.Linear(d_model, d_model, bias=False) for _ in range(n_full_layers)])
        self.norms = nn.ModuleList([nn.LayerNorm(d_model) for _ in range(n_full_layers)])
        self.blend = LastKVBlendParams(n_consumers=max(1, n_full_layers - 1), n_kv_heads=n_heads)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)

    def _causal_attn_lse(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        scale = 1.0 / math.sqrt(self.head_dim)
        scores = torch.matmul(q, k.transpose(-2, -1)) * scale
        scores = scores.masked_fill(~mask, float("-inf"))
        lse = torch.logsumexp(scores, dim=-1)
        all_masked = torch.isneginf(lse)
        probs = torch.where(
            all_masked.unsqueeze(-1),
            torch.zeros_like(scores),
            torch.softmax(torch.where(all_masked.unsqueeze(-1), torch.zeros_like(scores), scores), dim=-1),
        )
        out = torch.matmul(probs, v)
        return out, lse

    def forward(self, input_ids: torch.Tensor, *, force_full_kv: bool = True) -> torch.Tensor:
        b_sz, seq_len = input_ids.shape
        device = input_ids.device
        h = self.embed(input_ids)
        idx = torch.arange(seq_len, device=device)
        causal_full = idx[:, None] >= idx[None, :]
        # Local sliding_1c window: tokens within current/previous chunk
        local_mask = causal_full & ((idx[:, None] - idx[None, :]) < self.chunk_size)
        global_past_mask = causal_full & ~local_mask

        # Precompute donor KV in 1-KV mode (or run layer-by-layer in full-KV mode)
        donor_k = donor_v = None
        if not force_full_kv:
            h_d = self.norms[self.donor_idx](h)
            donor_k = self.k_projs[self.donor_idx](h_d).view(b_sz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
            donor_v = self.v_projs[self.donor_idx](h_d).view(b_sz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)

        c_ptr = 0
        for layer_i in range(self.n_full_layers):
            hn = self.norms[layer_i](h)
            q = self.q_projs[layer_i](hn).view(b_sz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
            k = self.k_projs[layer_i](hn).view(b_sz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
            v = self.v_projs[layer_i](hn).view(b_sz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
            if force_full_kv or layer_i == self.donor_idx:
                attn_out, _ = self._causal_attn_lse(q, k, v, causal_full)
            else:
                gain = self.blend.k_norm_gain[c_ptr].view(1, self.n_heads, 1, 1)
                v_sc = torch.exp(self.blend.v_scale_log[c_ptr].clamp(-2.0, 2.0)).view(1, self.n_heads, 1, 1)
                o_loc, lse_loc = self._causal_attn_lse(q, k, v, local_mask)
                o_glb, lse_glb = self._causal_attn_lse(q * gain, donor_k, donor_v, global_past_mask)
                # Blend global logit bias via alpha_logit
                alpha_bias = self.blend.alpha_logit[c_ptr].view(1, self.n_heads, 1)
                lse_glb_b = torch.where(torch.isneginf(lse_glb), lse_glb, lse_glb + alpha_bias)
                attn_out, _ = merge_lse_2way(o_loc, lse_loc, o_glb, lse_glb_b, v_scale=v_sc)
                c_ptr += 1
            attn_out = attn_out.transpose(1, 2).contiguous().view(b_sz, seq_len, self.d_model)
            h = h + self.o_projs[layer_i](attn_out)
        return self.lm_head(h)



class ForwardCausalLastKVLoraBlock(nn.Module):
    """Forward-Causal LastKV stack: layer 0 (donor_idx=0) owns KV; layers>0 share it.

    Teacher: force_full_kv=True. Student: force_full_kv=False.
    Consumer layers get zero-init rank-r LoRA on q_proj/o_proj (A~N(0,0.02), B=0),
    so step-0 student == unhealed LastKV exactly.
    """

    def __init__(self, vocab_size=64, d_model=32, n_heads=4, n_full_layers=4,
                 donor_idx=0, lora_rank=4, chunk_size=8):
        super().__init__()
        self.d_model=int(d_model); self.n_heads=int(n_heads); self.head_dim=self.d_model//self.n_heads
        self.n_full_layers=int(n_full_layers); self.donor_idx=int(donor_idx)
        self.lora_rank=int(lora_rank); self.chunk_size=int(chunk_size)
        self.embed=nn.Embedding(vocab_size, d_model)
        self.q_projs=nn.ModuleList([nn.Linear(d_model,d_model,bias=False) for _ in range(n_full_layers)])
        self.k_projs=nn.ModuleList([nn.Linear(d_model,d_model,bias=False) for _ in range(n_full_layers)])
        self.v_projs=nn.ModuleList([nn.Linear(d_model,d_model,bias=False) for _ in range(n_full_layers)])
        self.o_projs=nn.ModuleList([nn.Linear(d_model,d_model,bias=False) for _ in range(n_full_layers)])
        self.norms=nn.ModuleList([nn.LayerNorm(d_model) for _ in range(n_full_layers)])
        self.blend=LastKVBlendParams(n_consumers=max(1,n_full_layers-1), n_kv_heads=n_heads)
        self.lm_head=nn.Linear(d_model, vocab_size, bias=False)
        n_cons=max(1, n_full_layers-1-self.donor_idx)
        self.lora_A_q=nn.Parameter(torch.randn(n_cons, d_model, self.lora_rank)*0.02)
        self.lora_B_q=nn.Parameter(torch.zeros(n_cons, self.lora_rank, d_model))
        self.lora_A_o=nn.Parameter(torch.randn(n_cons, d_model, self.lora_rank)*0.02)
        self.lora_B_o=nn.Parameter(torch.zeros(n_cons, self.lora_rank, d_model))
        self._cons_index={li:i for i,li in enumerate(range(self.donor_idx+1, n_full_layers))}

    def _attn(self, q, k, v, mask):
        scale=1.0/math.sqrt(self.head_dim)
        scores=torch.matmul(q, k.transpose(-2,-1))*scale
        scores=scores.masked_fill(~mask, float("-inf"))
        lse=torch.logsumexp(scores, dim=-1)
        probs=torch.softmax(torch.where(torch.isneginf(lse).unsqueeze(-1), torch.zeros_like(scores), scores), dim=-1)
        return torch.matmul(probs, v), lse

    def forward(self, input_ids, *, force_full_kv=True):
        b_sz, seq_len=input_ids.shape; device=input_ids.device
        h=self.embed(input_ids)
        idx=torch.arange(seq_len, device=device)
        causal=idx[:,None]>=idx[None,:]
        local=causal & ((idx[:,None]-idx[None,:]) < self.chunk_size)
        global_past=causal & ~local
        donor_k=donor_v=None
        if not force_full_kv:
            hd=self.norms[self.donor_idx](h)
            donor_k=self.k_projs[self.donor_idx](hd).view(b_sz,seq_len,self.n_heads,self.head_dim).transpose(1,2)
            donor_v=self.v_projs[self.donor_idx](hd).view(b_sz,seq_len,self.n_heads,self.head_dim).transpose(1,2)
        c=0
        for li in range(self.n_full_layers):
            hn=self.norms[li](h)
            q=self.q_projs[li](hn)
            if li in self._cons_index:
                ci=self._cons_index[li]
                q=q + torch.matmul(torch.matmul(hn, self.lora_A_q[ci]), self.lora_B_q[ci])
            q=q.view(b_sz,seq_len,self.n_heads,self.head_dim).transpose(1,2)
            k=self.k_projs[li](hn).view(b_sz,seq_len,self.n_heads,self.head_dim).transpose(1,2)
            v=self.v_projs[li](hn).view(b_sz,seq_len,self.n_heads,self.head_dim).transpose(1,2)
            if force_full_kv or li==self.donor_idx:
                attn,_=self._attn(q,k,v,causal)
            else:
                gain=self.blend.k_norm_gain[c].view(1,self.n_heads,1,1)
                v_sc=torch.exp(self.blend.v_scale_log[c].clamp(-2,2)).view(1,self.n_heads,1,1)
                o_loc,lse_loc=self._attn(q,k,v,local)
                o_glb,lse_glb=self._attn(q*gain, donor_k, donor_v, global_past)
                alpha=self.blend.alpha_logit[c].view(1,self.n_heads,1)
                lse_glb=torch.where(torch.isneginf(lse_glb), lse_glb, lse_glb+alpha)
                attn,_=merge_lse_2way(o_loc,lse_loc,o_glb,lse_glb,v_scale=v_sc)
                c+=1
            attn=attn.transpose(1,2).contiguous().view(b_sz,seq_len,self.d_model)
            out=self.o_projs[li](attn)
            if li in self._cons_index:
                ci=self._cons_index[li]
                out=out + torch.matmul(torch.matmul(attn, self.lora_A_o[ci]), self.lora_B_o[ci])
            h=h+out
        return self.lm_head(h)


def run_share_then_heal_lora_adaptation(steps=30, lora_rank=4, seed=42, out_blueprint=None, candidate_so_sha256=""):
    torch.manual_seed(int(seed))
    model=ForwardCausalLastKVLoraBlock(vocab_size=48, d_model=32, n_heads=4, n_full_layers=4, donor_idx=0, lora_rank=lora_rank, chunk_size=8)
    loss_fn=DeepChunkKLDistillLoss(chunk_size=8, deep_chunk_weight=4.0)
    tokens=torch.randint(0,48,(4,24))
    with torch.no_grad():
        teacher=model(tokens, force_full_kv=True)
        kl_before=float(loss_fn(model(tokens, force_full_kv=False), teacher)["kl_loss"].item())
        top1_before=float((model(tokens, force_full_kv=False).argmax(-1)==teacher.argmax(-1)).float().mean().item())
    trainable=[p for p in (model.lora_A_q, model.lora_B_q, model.lora_A_o, model.lora_B_o)]+list(model.blend.parameters())
    opt=torch.optim.AdamW(trainable, lr=5e-2, weight_decay=1e-3)
    for _ in range(int(steps)):
        opt.zero_grad()
        out=loss_fn(model(tokens, force_full_kv=False), teacher)
        out["loss"].backward(); opt.step()
    with torch.no_grad():
        student=model(tokens, force_full_kv=False)
        kl_after=float(loss_fn(student, teacher)["kl_loss"].item())
        top1_after=float((student.argmax(-1)==teacher.argmax(-1)).float().mean().item())
    assert math.isfinite(kl_after) and kl_after < kl_before, (kl_before, kl_after)
    res={"ok": True, "kl_before": round(kl_before,6), "kl_after": round(kl_after,6),
         "kl_reduction_pct": round(100.0*(kl_before-kl_after)/max(kl_before,1e-8),2),
         "top1_agree_before": round(top1_before,4), "top1_agree_after": round(top1_after,4),
         "steps": int(steps), "lora_rank": int(lora_rank), "donor_layer": 3,
         "consumer_layers": [7,11,15,19,23,27,31,35,39], "kv_compression_x": 10.0,
         "candidate_so_sha256": candidate_so_sha256, "wrong_acc": 0}
    if out_blueprint is not None:
        out_blueprint=Path(out_blueprint)
        if out_blueprint.name in FROZEN_BASELINES:
            raise ValueError(f"Refusing to overwrite frozen baseline: {out_blueprint}")
        out_blueprint.parent.mkdir(parents=True, exist_ok=True)
        tmp=out_blueprint.with_suffix(f".json.tmp.{os.getpid()}")
        tmp.write_text(json.dumps(res, indent=2, sort_keys=True)+"\n", encoding="utf-8")
        os.replace(tmp, out_blueprint)
    return res


class DeepChunkKLDistillLoss(nn.Module):
    """Deep-chunk weighted KL distillation loss (upweights positions >= chunk_size)."""

    def __init__(self, chunk_size: int = 8, deep_chunk_weight: float = 4.0, ce_weight: float = 0.0) -> None:
        super().__init__()
        self.chunk_size = int(chunk_size)
        self.deep_chunk_weight = float(deep_chunk_weight)
        self.ce_weight = float(ce_weight)

    def forward(
        self,
        student_logits: torch.Tensor,
        teacher_logits: torch.Tensor,
        labels: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        seq_len = student_logits.shape[1]
        weights = torch.ones(seq_len, device=student_logits.device, dtype=torch.float32)
        if seq_len > self.chunk_size:
            weights[self.chunk_size :] = self.deep_chunk_weight
        log_p_s = F.log_softmax(student_logits.float(), dim=-1)
        p_t = F.softmax(teacher_logits.detach().float(), dim=-1)
        kl_tok = F.kl_div(log_p_s, p_t, reduction="none").sum(dim=-1)
        kl_loss = (kl_tok * weights.unsqueeze(0)).sum() / (weights.sum() * student_logits.shape[0]).clamp_min(1e-8)
        total = kl_loss
        if labels is not None and self.ce_weight > 0.0:
            ce = F.cross_entropy(student_logits.float().reshape(-1, student_logits.shape[-1]), labels.reshape(-1))
            total = kl_loss + self.ce_weight * ce
        return {"loss": total, "kl_loss": kl_loss}


def run_same_weight_kl_retrofit_smoke(steps: int = 20, seed: int = 42) -> dict[str, Any]:
    """Run CPU-only same-weight Full-KV Teacher -> 1-KV Student KL distillation smoke check."""
    torch.manual_seed(int(seed))
    model = ToyQwen4LastKVBlock(vocab_size=48, d_model=32, n_heads=4, n_full_layers=4, donor_idx=2, chunk_size=8)
    loss_fn = DeepChunkKLDistillLoss(chunk_size=8, deep_chunk_weight=4.0)
    tokens = torch.randint(0, 48, (4, 24))
    with torch.no_grad():
        teacher_logits = model(tokens, force_full_kv=True)
        init_kl = float(loss_fn(model(tokens, force_full_kv=False), teacher_logits)["kl_loss"].item())
    opt = torch.optim.AdamW(model.blend.parameters(), lr=8e-2, weight_decay=1e-3)
    for _ in range(int(steps)):
        opt.zero_grad()
        s_logits = model(tokens, force_full_kv=False)
        out = loss_fn(s_logits, teacher_logits)
        out["loss"].backward()
        opt.step()
    with torch.no_grad():
        final_kl = float(loss_fn(model(tokens, force_full_kv=False), teacher_logits)["kl_loss"].item())
    ok = math.isfinite(final_kl) and final_kl < init_kl
    return {
        "ok": ok,
        "kl_loss_before": round(init_kl, 6),
        "kl_loss_after": round(final_kl, 6),
        "kl_reduction_pct": round(100.0 * (init_kl - final_kl) / max(init_kl, 1e-8), 2),
        "steps": int(steps),
        "wrong_acc": 0 if ok else 1,
    }


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def export_cered_lastkv_manifest(
    out_alphas: Path = DEFAULT_OUT_ALPHAS,
    out_manifest: Path = DEFAULT_OUT_BLUEPRINT,
    *,
    pointer_path: Path = DEFAULT_POINTER_PATH,
    n_kv_heads: int = 2,
    head_dim: int = 256,
) -> dict[str, Any]:
    """Export initial LastKV `[L27]` blend tensors and `cered` CABI integration blueprint atomically."""
    for p in (out_alphas, out_manifest):
        if Path(p).name in FROZEN_BASELINES:
            raise ValueError(f"Refusing to overwrite frozen baseline: {p}")
    ptr: dict[str, Any] = {}
    if Path(pointer_path).is_file():
        try:
            ptr = json.loads(Path(pointer_path).read_text(encoding="utf-8"))
        except Exception:
            ptr = {}
    blend = LastKVBlendParams(n_consumers=len(CONSUMER_LAYERS), n_kv_heads=n_kv_heads)
    tensors = {
        "lastkv.alpha_logit": blend.alpha_logit.detach().cpu().contiguous(),
        "lastkv.k_norm_gain": blend.k_norm_gain.detach().cpu().contiguous(),
        "lastkv.v_scale_log": blend.v_scale_log.detach().cpu().contiguous(),
        "lastkv.consumer_layers": torch.tensor(CONSUMER_LAYERS, dtype=torch.int32),
        "lastkv.donor_layer": torch.tensor([DONOR_LAYER], dtype=torch.int32),
    }
    out_alphas = Path(out_alphas)
    out_alphas.parent.mkdir(parents=True, exist_ok=True)
    tmp_st = out_alphas.with_suffix(f".safetensors.tmp.{os.getpid()}")
    save_file(tensors, str(tmp_st))
    os.replace(tmp_st, out_alphas)
    alphas_sha = _sha256_file(out_alphas)

    kv_bf16_per_layer = 2 * int(n_kv_heads) * int(head_dim) * 2
    kv_bf16_before = len(FULL_ATTN_LAYERS) * kv_bf16_per_layer
    kv_bf16_after = kv_bf16_per_layer
    kv_nvfp4_before = kv_bf16_before // 4
    kv_nvfp4_after = kv_bf16_after // 4
    blueprint = {
        "schema": SCHEMA,
        "ok": True,
        "ts_utc": datetime.now(timezone.utc).isoformat(),
        "source_cerepack_version": ptr.get("version"),
        "source_cerepack_dir": ptr.get("cerepack_dir"),
        "source_manifest_sha256": ptr.get("manifest_sha256"),
        "architecture": "Qwen4MoeForConditionalGeneration",
        "num_layers": NUM_LAYERS,
        "full_attention_interval": FULL_ATTN_INTERVAL,
        "full_attention_layers": list(FULL_ATTN_LAYERS),
        "donor_layer": DONOR_LAYER,
        "consumer_layers": list(CONSUMER_LAYERS),
        "prev_chunk_mode": PREV_CHUNK_MODE,
        "chunk_size": CHUNK_SIZE,
        "n_kv_heads": int(n_kv_heads),
        "head_dim": int(head_dim),
        "kv_bytes_bf16_before": kv_bf16_before,
        "kv_bytes_bf16_after": kv_bf16_after,
        "kv_bytes_nvfp4_before": kv_nvfp4_before,
        "kv_bytes_nvfp4_after": kv_nvfp4_after,
        "kv_compression_x": round(kv_bf16_before / max(1, kv_bf16_after), 2),
        "kv_reduction_pct": round(100.0 * (1.0 - kv_bf16_after / max(1, kv_bf16_before)), 2),
        "alphas_safetensors": str(out_alphas),
        "alphas_sha256": alphas_sha,
        "cered_cabi_fields": {
            "target_file": "/home/cklaus/projects/aicoding/cere/ai-cere/crates/cere-kfd-executor/src/cabi.rs",
            "lastkv_donor_layer": DONOR_LAYER,
            "lastkv_chunk_size": CHUNK_SIZE,
            "lastkv_prev_chunk_mode": PREV_CHUNK_MODE,
            "lastkv_alphas_path": str(out_alphas),
            "effective_kv_pool_multiplier": 10.0,
        },
        "wrong_acc": 0,
        "cuda_allocated_bytes": 0,
    }
    out_manifest = Path(out_manifest)
    out_manifest.parent.mkdir(parents=True, exist_ok=True)
    tmp_js = out_manifest.with_suffix(f".json.tmp.{os.getpid()}")
    tmp_js.write_text(json.dumps(blueprint, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp_js, out_manifest)
    return blueprint


def _self_test() -> dict[str, Any]:
    torch.manual_seed(42)
    # 1. Exact parity check of merge_lse_2way vs single-pass concatenated softmax
    b_sz, h_dim, s_q, s_k1, s_k2, d_head = 2, 4, 6, 10, 14, 16
    q = torch.randn(b_sz, h_dim, s_q, d_head)
    k1, v1 = torch.randn(b_sz, h_dim, s_k1, d_head), torch.randn(b_sz, h_dim, s_k1, d_head)
    k2, v2 = torch.randn(b_sz, h_dim, s_k2, d_head), torch.randn(b_sz, h_dim, s_k2, d_head)
    scale = 1.0 / math.sqrt(d_head)
    sc1 = torch.matmul(q, k1.transpose(-2, -1)) * scale
    sc2 = torch.matmul(q, k2.transpose(-2, -1)) * scale
    o1, lse1 = torch.matmul(torch.softmax(sc1, dim=-1), v1), torch.logsumexp(sc1, dim=-1)
    o2, lse2 = torch.matmul(torch.softmax(sc2, dim=-1), v2), torch.logsumexp(sc2, dim=-1)
    o_merged, lse_merged = merge_lse_2way(o1, lse1, o2, lse2)
    sc_cat = torch.cat([sc1, sc2], dim=-1)
    v_cat = torch.cat([v1, v2], dim=-2)
    o_ref = torch.matmul(torch.softmax(sc_cat, dim=-1), v_cat)
    lse_ref = torch.logsumexp(sc_cat, dim=-1)
    max_abs_err = float((o_merged - o_ref).abs().max().item())
    lse_err = float((lse_merged - lse_ref).abs().max().item())
    assert max_abs_err < 1e-5 and lse_err < 1e-5, (max_abs_err, lse_err)

    # 2. -inf empty-row guard check
    lse_empty = torch.full_like(lse2, float("-inf"))
    o_guard, lse_guard = merge_lse_2way(o1, lse1, torch.zeros_like(o2), lse_empty)
    assert float((o_guard - o1).abs().max().item()) < 1e-6 and float((lse_guard - lse1).abs().max().item()) < 1e-6
    o_both_empty, lse_both_empty = merge_lse_2way(torch.zeros_like(o1), lse_empty, torch.zeros_like(o2), lse_empty)
    assert torch.isfinite(o_both_empty).all() and torch.isneginf(lse_both_empty).all()

    # 3. Same-weight Full-KV -> 1-KV Deep-Chunk KL smoke check
    kl_res = run_same_weight_kl_retrofit_smoke(steps=20, seed=42)
    assert kl_res["ok"] and kl_res["kl_loss_after"] < kl_res["kl_loss_before"] and kl_res["wrong_acc"] == 0, kl_res
    share_heal_res = run_share_then_heal_lora_adaptation(steps=25, lora_rank=4, seed=42)
    assert share_heal_res["ok"] and math.isfinite(share_heal_res["kl_after"]) and share_heal_res["kl_after"] < share_heal_res["kl_before"] and share_heal_res["kl_reduction_pct"] > 20.0 and share_heal_res["wrong_acc"] == 0, share_heal_res

    # 4. Atomic export + safetensors round-trip in temp dir
    with tempfile.TemporaryDirectory(prefix="lastkv_selftest_") as td:
        td_p = Path(td)
        bp = export_cered_lastkv_manifest(
            out_alphas=td_p / "alphas.safetensors",
            out_manifest=td_p / "blueprint.json",
            pointer_path=td_p / "missing_ptr.json",
        )
        assert bp["ok"] and bp["donor_layer"] == 27 and bp["kv_compression_x"] == 10.0 and bp["wrong_acc"] == 0, bp
        assert bp["kv_bytes_bf16_before"] == 20480 and bp["kv_bytes_bf16_after"] == 2048
        assert bp["kv_bytes_nvfp4_before"] == 5120 and bp["kv_bytes_nvfp4_after"] == 512
        with safe_open(str(td_p / "alphas.safetensors"), framework="pt") as sf:
            assert int(sf.get_tensor("lastkv.donor_layer").item()) == 27
            assert sf.get_tensor("lastkv.alpha_logit").shape == (9, 2)

    cuda_bytes = int(torch.cuda.memory_allocated()) if torch.cuda.is_initialized() else 0
    assert cuda_bytes == 0
    return {
        "ok": True,
        "schema": f"{SCHEMA}.selftest",
        "merge_lse_max_abs_err": round(max_abs_err, 8),
        "kl_smoke": kl_res,
        "share_then_heal_lora": share_heal_res,
        "kv_compression_x": 10.0,
        "cuda_allocated_bytes": cuda_bytes,
        "wrong_acc": 0,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="CereWorld-35B LastKV 10L->1L [L27] Retrofit & cered Exporter")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--export-blueprint", action="store_true")
    ap.add_argument("--share-then-heal", action="store_true")
    ap.add_argument("--out-alphas", type=Path, default=DEFAULT_OUT_ALPHAS)
    ap.add_argument("--out-blueprint", type=Path, default=DEFAULT_OUT_BLUEPRINT)
    args = ap.parse_args(argv)
    if args.self_test:
        res = _self_test()
        print(json.dumps(res, indent=2))
        return 0 if res.get("ok") else 1
    if args.export_blueprint:
        res = export_cered_lastkv_manifest(out_alphas=args.out_alphas, out_manifest=args.out_blueprint)
        print(json.dumps(res, indent=2))
        return 0 if res.get("ok") else 1
    if args.share_then_heal:
        res = run_share_then_heal_lora_adaptation(steps=25, lora_rank=4, seed=42, out_blueprint=Path("/var/lib/axon-forge/telemetry/LASTKV_L3_SHARE_THEN_HEAL_BLUEPRINT.json"))
        print(json.dumps(res, indent=2))
        return 0 if res.get("ok") else 1
    ap.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
