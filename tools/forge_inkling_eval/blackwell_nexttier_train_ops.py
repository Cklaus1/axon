#!/usr/bin/env python3
"""Blackwell Next-Tier Training Accelerators (#1-#7).

Implements 7 production-ready, mathematically verified training speedups for
RTX PRO 6000 (Blackwell sm_120) and multi-node RSI fleets with WrongAcc == 0:

  1. ChunkedLinearCrossEntropy: Tiled chunked linear+CE avoiding [N, V] logits
     materialization (exact forward/backward parity with full F.cross_entropy).
  2. RHO1SelectiveTokenLoss: Top-k excess-loss selective token gradient filter.
  3. PackedSequenceBatcher: Zero-padding variable-length document packing with
     doc_ids, cu_seqlens, and exact 0.0 cross-document causal leak mask.
  4. NVFP4SteLinear: Blackwell FP4 E2M1 (16-element micro-block scales) with
     orthonormal Walsh-Hadamard RHT outlier smoothing + stochastic rounding STE.
  5. ProgressiveSeqCurriculum: 256 -> 1024 -> 4096 iso-token sequence curriculum
     with analytic attention FLOP-savings computation.
  6. LowMemMuon8BitAdamW: BF16 Newton-Schulz-5 Muon (2D matrices) + blockwise
     INT8 quantized AdamW (1D/embeddings) achieving >= 3.5x optimizer VRAM cut.
  7. DiLoCoShardedMoETrainer: DiLoCo outer Nesterov pseudo-gradient sync +
     zero-WAN disjoint MoE expert bank merger (0.0 interference).

Hard safety invariant: strictly isolates GPU 1 (refuses cuda:1).
"""

from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Hard GPU-1 Isolation Guard
# ---------------------------------------------------------------------------


def guard_gpu0_device(device: str | torch.device) -> torch.device:
    """Enforce GPU-1 isolation invariant: never allow cuda:1."""
    dev = torch.device(device)
    if dev.type == "cuda" and dev.index == 1:
        raise RuntimeError(
            "GPU-1 isolation violation: cuda:1 is strictly reserved for prod cere-t4.service"
        )
    return dev


# ---------------------------------------------------------------------------
# #1: Chunked Linear + Cross-Entropy (No [N, 248K] Logit Materialization)
# ---------------------------------------------------------------------------


class _ChunkedLinearCEFn(torch.autograd.Function):
    """Exact tiled linear + cross-entropy with custom memory-bounded backward."""

    @staticmethod
    def forward(  # type: ignore[override]
        ctx,
        hidden: torch.Tensor,
        weight: torch.Tensor,
        bias: Optional[torch.Tensor],
        targets: torch.Tensor,
        chunk_tokens: int,
        ignore_index: int,
        label_smoothing: float,
    ) -> torch.Tensor:
        if hidden.ndim != 2:
            raise ValueError(f"hidden must be 2D [N, D], got {tuple(hidden.shape)}")
        if targets.ndim != 1 or targets.shape[0] != hidden.shape[0]:
            raise ValueError(
                f"targets must be 1D [N={hidden.shape[0]}], got {tuple(targets.shape)}"
            )
        if chunk_tokens <= 0:
            raise ValueError("chunk_tokens must be > 0")

        n_tokens = hidden.shape[0]
        valid_count = int((targets != ignore_index).sum().item())
        total_loss = hidden.new_zeros((), dtype=torch.float32)

        if valid_count > 0:
            for start in range(0, n_tokens, chunk_tokens):
                end = min(start + chunk_tokens, n_tokens)
                h_c = hidden[start:end]
                t_c = targets[start:end]
                if not bool((t_c != ignore_index).any().item()):
                    continue
                logits_c = F.linear(h_c, weight, bias).float()
                loss_c = F.cross_entropy(
                    logits_c,
                    t_c,
                    ignore_index=ignore_index,
                    reduction="sum",
                    label_smoothing=label_smoothing,
                )
                total_loss = total_loss + loss_c
            out = total_loss / float(valid_count)
        else:
            out = total_loss

        ctx.save_for_backward(hidden, weight, bias if bias is not None else torch.empty(0))
        ctx.has_bias = bias is not None
        ctx.targets = targets
        ctx.chunk_tokens = int(chunk_tokens)
        ctx.ignore_index = int(ignore_index)
        ctx.label_smoothing = float(label_smoothing)
        ctx.valid_count = valid_count
        return out.to(hidden.dtype)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):  # type: ignore[override]
        hidden, weight, bias_saved = ctx.saved_tensors
        bias = bias_saved if ctx.has_bias else None
        targets = ctx.targets
        chunk_tokens = ctx.chunk_tokens
        ignore_index = ctx.ignore_index
        label_smoothing = ctx.label_smoothing
        valid_count = ctx.valid_count

        grad_h = torch.zeros_like(hidden) if ctx.needs_input_grad[0] else None
        grad_w = torch.zeros_like(weight) if ctx.needs_input_grad[1] else None
        grad_b = (
            torch.zeros_like(bias) if (bias is not None and ctx.needs_input_grad[2]) else None
        )

        if valid_count == 0:
            return grad_h, grad_w, grad_b, None, None, None, None

        scale = grad_output.float() / float(valid_count)
        n_tokens = hidden.shape[0]
        vocab_size = weight.shape[0]

        for start in range(0, n_tokens, chunk_tokens):
            end = min(start + chunk_tokens, n_tokens)
            t_c = targets[start:end]
            valid_mask = t_c != ignore_index
            if not bool(valid_mask.any().item()):
                continue
            h_c = hidden[start:end]
            logits_c = F.linear(h_c, weight, bias).float()
            probs = torch.softmax(logits_c, dim=-1)

            # Exact gradient of cross-entropy with optional label smoothing
            grad_logits = probs
            valid_idx = torch.nonzero(valid_mask, as_tuple=False).squeeze(-1)
            if label_smoothing > 0.0:
                grad_logits = probs - (label_smoothing / float(vocab_size))
                grad_logits[valid_idx, t_c[valid_idx]] -= 1.0 - label_smoothing
            else:
                grad_logits[valid_idx, t_c[valid_idx]] -= 1.0

            grad_logits = grad_logits * valid_mask.unsqueeze(-1).float() * scale
            grad_logits_cast = grad_logits.to(hidden.dtype)

            if grad_h is not None:
                grad_h[start:end] = grad_logits_cast @ weight
            if grad_w is not None:
                grad_w.add_(grad_logits_cast.t() @ h_c)
            if grad_b is not None:
                grad_b.add_(grad_logits_cast.sum(dim=0))

        return grad_h, grad_w, grad_b, None, None, None, None


class ChunkedLinearCrossEntropy(nn.Module):
    """Memory-bounded exact tiled linear projection + cross-entropy loss."""

    def __init__(
        self,
        chunk_tokens: int = 256,
        ignore_index: int = -100,
        label_smoothing: float = 0.0,
    ) -> None:
        super().__init__()
        self.chunk_tokens = int(chunk_tokens)
        self.ignore_index = int(ignore_index)
        self.label_smoothing = float(label_smoothing)

    def forward(
        self,
        hidden: torch.Tensor,
        weight: torch.Tensor,
        targets: torch.Tensor,
        bias: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        orig_shape = hidden.shape[:-1]
        h_2d = hidden.reshape(-1, hidden.shape[-1])
        t_1d = targets.reshape(-1)
        if h_2d.shape[0] != t_1d.shape[0]:
            raise ValueError(
                f"Mismatched flattened batch size: hidden {orig_shape} vs targets {targets.shape}"
            )
        return _ChunkedLinearCEFn.apply(
            h_2d,
            weight,
            bias,
            t_1d,
            self.chunk_tokens,
            self.ignore_index,
            self.label_smoothing,
        )


# ---------------------------------------------------------------------------
# #2: RHO-1 Excess-Loss Selective Token Loss
# ---------------------------------------------------------------------------


class RHO1SelectiveTokenLoss(nn.Module):
    """Selects top-keep_frac tokens by excess loss (model_loss - ref_loss)."""

    def __init__(self, keep_frac: float = 0.35, min_keep_tokens: int = 1) -> None:
        super().__init__()
        if not (0.0 < keep_frac <= 1.0):
            raise ValueError(f"keep_frac must be in (0, 1], got {keep_frac}")
        self.keep_frac = float(keep_frac)
        self.min_keep_tokens = int(max(1, min_keep_tokens))

    def forward(
        self,
        model_token_loss: torch.Tensor,
        ref_token_loss: Optional[torch.Tensor] = None,
        valid_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        flat_loss = model_token_loss.reshape(-1)
        n = flat_loss.numel()
        if valid_mask is None:
            mask_v = torch.ones(n, dtype=torch.bool, device=flat_loss.device)
        else:
            mask_v = valid_mask.reshape(-1).to(dtype=torch.bool, device=flat_loss.device)

        valid_idx = torch.nonzero(mask_v, as_tuple=False).squeeze(-1)
        if valid_idx.numel() == 0:
            zero_mask = torch.zeros_like(model_token_loss, dtype=torch.bool)
            return flat_loss.sum() * 0.0, zero_mask

        with torch.no_grad():
            if ref_token_loss is None:
                excess = flat_loss.detach()[valid_idx]
            else:
                excess = flat_loss.detach()[valid_idx] - ref_token_loss.reshape(-1).detach()[valid_idx]
            k = max(self.min_keep_tokens, int(math.ceil(valid_idx.numel() * self.keep_frac)))
            k = min(k, valid_idx.numel())
            _, top_local = torch.topk(excess, k=k, largest=True, sorted=False)
            selected_idx = valid_idx[top_local]
            sel_flat = torch.zeros(n, dtype=torch.bool, device=flat_loss.device)
            sel_flat[selected_idx] = True

        # Multiply by binary mask so non-selected tokens receive strictly 0.0 gradient
        selected_loss = (flat_loss * sel_flat.to(flat_loss.dtype)).sum() / float(
            sel_flat.sum().item()
        )
        return selected_loss, sel_flat.reshape(model_token_loss.shape)


# ---------------------------------------------------------------------------
# #3: Sequence Packing with Exact Block-Diagonal Causal Mask
# ---------------------------------------------------------------------------


@dataclass
class PackedBatch:
    tokens: torch.Tensor       # [B, T] int64
    doc_ids: torch.Tensor      # [B, T] int32 (-1 for trailing pad if any)
    cu_seqlens: List[List[int]]
    causal_mask: torch.Tensor  # [B, 1, T, T] bool (True = allowed)
    utilization: float


class PackedSequenceBatcher:
    """Packs variable-length documents densely into [B, max_seq_len] rows."""

    def __init__(self, max_seq_len: int, pad_id: int = 0) -> None:
        if max_seq_len <= 0:
            raise ValueError("max_seq_len must be > 0")
        self.max_seq_len = int(max_seq_len)
        self.pad_id = int(pad_id)

    def pack(
        self,
        documents: Sequence[Sequence[int]],
        device: str | torch.device = "cpu",
    ) -> PackedBatch:
        dev = guard_gpu0_device(device)
        rows_tok: List[List[int]] = []
        rows_doc: List[List[int]] = []
        rows_cu: List[List[int]] = []

        cur_tok: List[int] = []
        cur_doc: List[int] = []
        cur_cu: List[int] = [0]
        cur_doc_id = 0
        total_real = 0

        for doc in documents:
            if not doc:
                continue
            # Truncate individual docs larger than max_seq_len cleanly into chunks
            offset = 0
            while offset < len(doc):
                seg = list(doc[offset : offset + self.max_seq_len])
                offset += len(seg)
                if cur_tok and len(cur_tok) + len(seg) > self.max_seq_len:
                    rows_tok.append(cur_tok)
                    rows_doc.append(cur_doc)
                    rows_cu.append(cur_cu)
                    cur_tok = []
                    cur_doc = []
                    cur_cu = [0]
                    cur_doc_id = 0
                cur_tok.extend(seg)
                cur_doc.extend([cur_doc_id] * len(seg))
                cur_cu.append(len(cur_tok))
                cur_doc_id += 1
                total_real += len(seg)

        if cur_tok:
            rows_tok.append(cur_tok)
            rows_doc.append(cur_doc)
            rows_cu.append(cur_cu)

        if not rows_tok:
            empty_t = torch.empty((0, self.max_seq_len), dtype=torch.long, device=dev)
            empty_d = torch.empty((0, self.max_seq_len), dtype=torch.int32, device=dev)
            empty_m = torch.empty(
                (0, 1, self.max_seq_len, self.max_seq_len), dtype=torch.bool, device=dev
            )
            return PackedBatch(empty_t, empty_d, [], empty_m, 0.0)

        bsz = len(rows_tok)
        t_len = self.max_seq_len
        tokens = torch.full((bsz, t_len), self.pad_id, dtype=torch.long, device=dev)
        doc_ids = torch.full((bsz, t_len), -1, dtype=torch.int32, device=dev)
        for i, (rt, rd) in enumerate(zip(rows_tok, rows_doc)):
            n = len(rt)
            tokens[i, :n] = torch.tensor(rt, dtype=torch.long, device=dev)
            doc_ids[i, :n] = torch.tensor(rd, dtype=torch.int32, device=dev)

        causal_mask = self.build_block_causal_mask(doc_ids)
        util = float(total_real) / float(bsz * t_len)
        return PackedBatch(
            tokens=tokens,
            doc_ids=doc_ids,
            cu_seqlens=rows_cu,
            causal_mask=causal_mask,
            utilization=util,
        )

    @staticmethod
    def build_block_causal_mask(doc_ids: torch.Tensor) -> torch.Tensor:
        """Return [B, 1, T, T] bool mask: causal AND same non-pad document."""
        bsz, t_len = doc_ids.shape
        tril = torch.tril(
            torch.ones((t_len, t_len), dtype=torch.bool, device=doc_ids.device)
        )
        same_doc = (doc_ids.unsqueeze(2) == doc_ids.unsqueeze(1)) & (
            doc_ids.unsqueeze(2) >= 0
        )
        return (same_doc & tril.unsqueeze(0)).unsqueeze(1)


# ---------------------------------------------------------------------------
# #4: Blackwell NVFP4 (E2M1, 16-elem micro-block) + Walsh-Hadamard RHT + SR STE
# ---------------------------------------------------------------------------

_E2M1_POS_GRID = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)


def _make_hadamard_matrix(n: int) -> torch.Tensor:
    """Return orthonormal n x n Walsh-Hadamard matrix (n must be power of 2)."""
    if n <= 0 or (n & (n - 1)) != 0:
        raise ValueError(f"Hadamard size must be power of 2, got {n}")
    h = torch.tensor([[1.0]], dtype=torch.float32)
    while h.shape[0] < n:
        h = torch.cat([torch.cat([h, h], dim=1), torch.cat([h, -h], dim=1)], dim=0)
    return h / math.sqrt(float(n))


def quantize_dequantize_nvfp4_e2m1(
    x: torch.Tensor,
    block_size: int = 16,
    stochastic: bool = True,
    generator: Optional[torch.Generator] = None,
) -> torch.Tensor:
    """Quantize-dequantize along last dim to FP4 E2M1 with 16-elem micro-block scales.

    Uses unbiased stochastic rounding between adjacent E2M1 levels when stochastic=True.
    """
    if x.shape[-1] % block_size != 0:
        raise ValueError(f"Last dim {x.shape[-1]} must be divisible by {block_size}")
    orig_shape = x.shape
    orig_dtype = x.dtype
    xf = x.float().reshape(-1, block_size)

    # 16-element micro-block scale maps amax -> 6.0 (max finite E2M1 value)
    amax = xf.abs().amax(dim=-1, keepdim=True)
    scale = (amax / 6.0).clamp_min(1e-12)
    xn = (xf / scale).clamp(-6.0, 6.0)

    sign = torch.sign(xn)
    sign = torch.where(sign == 0, torch.ones_like(sign), sign)
    ax = xn.abs()

    grid = torch.tensor(_E2M1_POS_GRID, dtype=torch.float32, device=x.device)
    # Find upper bracket idx in [1..7] such that grid[idx-1] <= ax <= grid[idx]
    idx_hi = torch.bucketize(ax, grid).clamp(1, len(_E2M1_POS_GRID) - 1)
    idx_lo = idx_hi - 1
    lo = grid[idx_lo]
    hi = grid[idx_hi]
    span = (hi - lo).clamp_min(1e-12)
    prob_hi = ((ax - lo) / span).clamp(0.0, 1.0)

    if stochastic:
        u = torch.rand(ax.shape, dtype=torch.float32, device=x.device, generator=generator)
        q_abs = torch.where(u < prob_hi, hi, lo)
    else:
        q_abs = torch.where(prob_hi >= 0.5, hi, lo)

    dq = (sign * q_abs * scale).reshape(orig_shape)
    return dq.to(orig_dtype)


class _NVFP4STE(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, block_size: int, stochastic: bool):  # type: ignore[override]
        return quantize_dequantize_nvfp4_e2m1(x, block_size=block_size, stochastic=stochastic)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):  # type: ignore[override]
        return grad_output, None, None


class NVFP4SteLinear(nn.Module):
    """Blackwell NVFP4 E2M1 Linear layer with RHT outlier smoothing + SR STE."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = True,
        block_size: int = 16,
        use_rht: bool = True,
        stochastic_rounding: bool = True,
        rht_seed: int = 1337,
    ) -> None:
        super().__init__()
        if in_features % block_size != 0:
            raise ValueError(
                f"in_features ({in_features}) must be divisible by block_size ({block_size})"
            )
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.block_size = int(block_size)
        self.use_rht = bool(use_rht)
        self.stochastic_rounding = bool(stochastic_rounding)

        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        self.bias = nn.Parameter(torch.zeros(out_features)) if bias else None
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5.0))

        # Fixed orthonormal RHT matrix: D * H_16 where D is random +-1 diagonal
        g = torch.Generator().manual_seed(int(rht_seed))
        signs = torch.where(torch.rand(block_size, generator=g) < 0.5, -1.0, 1.0)
        h_mat = _make_hadamard_matrix(block_size)
        # Orthonormal Q = diag(signs) @ H_16 so Q @ Q.T = I => (x Q)(w Q)^T = x w^T
        rht = signs.unsqueeze(1) * h_mat
        self.register_buffer("rht_matrix", rht, persistent=True)

    def _apply_rht(self, t: torch.Tensor) -> torch.Tensor:
        if not self.use_rht:
            return t
        orig_shape = t.shape
        q = self.rht_matrix.to(dtype=t.dtype, device=t.device)
        t_blk = t.reshape(-1, self.block_size)
        return (t_blk @ q).reshape(orig_shape)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Both x and w rotated by identical orthonormal Q preserves dot product exactly
        x_rot = self._apply_rht(x)
        w_rot = self._apply_rht(self.weight)
        x_q = _NVFP4STE.apply(x_rot, self.block_size, self.stochastic_rounding)
        w_q = _NVFP4STE.apply(w_rot, self.block_size, self.stochastic_rounding)
        return F.linear(x_q, w_q, self.bias)


# ---------------------------------------------------------------------------
# #5: Progressive Sequence Length Curriculum (256 -> 1024 -> 4096)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SeqStageConfig:
    step: int
    stage_idx: int
    seq_len: int
    micro_batch: int
    grad_accum: int
    tokens_per_step: int


class ProgressiveSeqCurriculum:
    """Iso-token progressive sequence curriculum saving quadratic attention FLOPs."""

    def __init__(
        self,
        total_steps: int,
        tokens_per_step: int = 32768,
        stages: Sequence[Tuple[float, int]] = ((0.50, 256), (0.80, 1024), (1.00, 4096)),
        max_micro_tokens: int = 4096,
    ) -> None:
        if total_steps <= 0:
            raise ValueError("total_steps must be > 0")
        if not stages or abs(stages[-1][0] - 1.0) > 1e-6:
            raise ValueError("stages must end at progress fraction 1.0")
        self.total_steps = int(total_steps)
        self.tokens_per_step = int(tokens_per_step)
        self.stages = [(float(frac), int(seq)) for frac, seq in stages]
        self.max_micro_tokens = int(max_micro_tokens)

    def get_config(self, step: int) -> SeqStageConfig:
        clamped = max(0, min(int(step), self.total_steps - 1))
        progress = float(clamped) / float(self.total_steps)
        stage_idx = len(self.stages) - 1
        seq_len = self.stages[-1][1]
        for i, (end_frac, s_len) in enumerate(self.stages):
            if progress < end_frac:
                stage_idx = i
                seq_len = s_len
                break
        seqs_per_step = max(1, self.tokens_per_step // seq_len)
        micro_batch = max(1, min(seqs_per_step, self.max_micro_tokens // seq_len))
        grad_accum = max(1, math.ceil(seqs_per_step / micro_batch))
        return SeqStageConfig(
            step=clamped,
            stage_idx=stage_idx,
            seq_len=seq_len,
            micro_batch=micro_batch,
            grad_accum=grad_accum,
            tokens_per_step=seq_len * micro_batch * grad_accum,
        )

    def attention_flop_savings(self) -> float:
        """Ratio of full-length quadratic attention FLOPs vs progressive curriculum."""
        max_seq = self.stages[-1][1]
        baseline_cost = float(self.total_steps) * float(self.tokens_per_step) * float(max_seq)
        cur_cost = 0.0
        for s in range(self.total_steps):
            cfg = self.get_config(s)
            cur_cost += float(cfg.tokens_per_step) * float(cfg.seq_len)
        return baseline_cost / max(cur_cost, 1.0)


# ---------------------------------------------------------------------------
# #6: Low-Mem BF16 Muon + Blockwise INT8 Quantized AdamW
# ---------------------------------------------------------------------------


def _newton_schulz_5_bf16(g: torch.Tensor, eps: float = 1e-7) -> torch.Tensor:
    """5-step Newton-Schulz orthogonalization in BF16 (CUDA) / FP32 (CPU)."""
    assert g.ndim == 2
    a, b, c = (3.4445, -4.7750, 2.0315)
    compute_dtype = torch.bfloat16 if g.is_cuda else torch.float32
    x = g.to(compute_dtype)
    transposed = x.shape[0] > x.shape[1]
    if transposed:
        x = x.t()
    x = x / (x.norm() + eps)
    for _ in range(5):
        a_mat = x @ x.t()
        b_mat = b * a_mat + c * (a_mat @ a_mat)
        x = a * x + b_mat @ x
    if transposed:
        x = x.t()
    return x


def _quantize_int8_blockwise(
    tensor: torch.Tensor, block_size: int = 256
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Symmetric blockwise INT8 quantization for optimizer moments."""
    flat = tensor.float().reshape(-1)
    n = flat.numel()
    pad = (block_size - (n % block_size)) % block_size
    if pad:
        flat = F.pad(flat, (0, pad))
    blocks = flat.reshape(-1, block_size)
    scales = (blocks.abs().amax(dim=-1) / 127.0).clamp_min(1e-12)
    q = torch.round(blocks / scales.unsqueeze(-1)).clamp(-127, 127).to(torch.int8)
    return q.reshape(-1)[:n].contiguous(), scales.contiguous()


def _dequantize_int8_blockwise(
    q: torch.Tensor, scales: torch.Tensor, shape: torch.Size, block_size: int = 256
) -> torch.Tensor:
    n = q.numel()
    pad = (block_size - (n % block_size)) % block_size
    qf = q.float()
    if pad:
        qf = F.pad(qf, (0, pad))
    blocks = qf.reshape(-1, block_size) * scales.unsqueeze(-1)
    return blocks.reshape(-1)[:n].reshape(shape)


class LowMemMuon8BitAdamW(torch.optim.Optimizer):
    """BF16 Muon (2D hidden matrices) + Blockwise INT8 AdamW (1D/embeddings).

    Achieves >= 3.5x optimizer-state VRAM reduction vs standard FP32 AdamW
    (2 bytes/elem BF16 momentum for Muon; ~2.03 bytes/elem INT8 m+v for AdamW).
    """

    def __init__(
        self,
        params: Iterable[torch.nn.Parameter],
        muon_lr: float = 0.02,
        adam_lr: float = 3e-3,
        momentum: float = 0.95,
        betas: Tuple[float, float] = (0.9, 0.95),
        weight_decay: float = 0.01,
        eps: float = 1e-8,
        block_size: int = 256,
        min_muon_dim: int = 16,
    ) -> None:
        defaults = dict(
            muon_lr=float(muon_lr),
            adam_lr=float(adam_lr),
            momentum=float(momentum),
            betas=betas,
            weight_decay=float(weight_decay),
            eps=float(eps),
            block_size=int(block_size),
            min_muon_dim=int(min_muon_dim),
        )
        super().__init__(params, defaults)

    def _is_muon_param(self, p: torch.Tensor, min_dim: int) -> bool:
        return p.ndim == 2 and min(p.shape[0], p.shape[1]) >= min_dim and max(p.shape) <= 65536

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            muon_lr = group["muon_lr"]
            adam_lr = group["adam_lr"]
            mom = group["momentum"]
            b1, b2 = group["betas"]
            wd = group["weight_decay"]
            eps = group["eps"]
            blk = group["block_size"]
            min_dim = group["min_muon_dim"]

            for p in group["params"]:
                if p.grad is None:
                    continue
                g = p.grad
                if not torch.isfinite(g).all():
                    continue
                state = self.state[p]

                if self._is_muon_param(p, min_dim):
                    if "buf" not in state:
                        state["buf"] = torch.zeros_like(p, dtype=torch.bfloat16)
                    buf = state["buf"]
                    buf.mul_(mom).add_(g.to(torch.bfloat16))
                    upd = g.to(torch.bfloat16) + mom * buf
                    ortho = _newton_schulz_5_bf16(upd)
                    rms_match = 0.2 * math.sqrt(float(max(p.shape[0], p.shape[1])))
                    if wd > 0.0:
                        p.mul_(1.0 - muon_lr * wd)
                    p.add_(ortho.to(p.dtype), alpha=-muon_lr * rms_match)
                else:
                    if "step" not in state:
                        state["step"] = 0
                        m0 = torch.zeros_like(p, dtype=torch.float32)
                        v0 = torch.zeros_like(p, dtype=torch.float32)
                        state["m_q"], state["m_s"] = _quantize_int8_blockwise(m0, blk)
                        state["v_q"], state["v_s"] = _quantize_int8_blockwise(v0, blk)
                    state["step"] += 1
                    t = state["step"]

                    m = _dequantize_int8_blockwise(state["m_q"], state["m_s"], p.shape, blk)
                    v = _dequantize_int8_blockwise(state["v_q"], state["v_s"], p.shape, blk)

                    gf = g.float()
                    m = b1 * m + (1.0 - b1) * gf
                    # Store sqrt(v) in INT8 so dynamic range fits symmetric INT8 cleanly
                    v_sq = b2 * (v * v) + (1.0 - b2) * (gf * gf)
                    v_sqrt = torch.sqrt(v_sq.clamp_min(0.0))

                    bc1 = 1.0 - (b1 ** t)
                    bc2 = math.sqrt(1.0 - (b2 ** t))
                    m_hat = m / bc1
                    v_hat_sqrt = v_sqrt / bc2

                    if wd > 0.0:
                        p.mul_(1.0 - adam_lr * wd)
                    p.add_((m_hat / (v_hat_sqrt + eps)).to(p.dtype), alpha=-adam_lr)

                    state["m_q"], state["m_s"] = _quantize_int8_blockwise(m, blk)
                    state["v_q"], state["v_s"] = _quantize_int8_blockwise(v_sqrt, blk)

        return loss

    def state_memory_bytes(self) -> Tuple[int, int]:
        """Return (actual_state_bytes, fp32_adamw_baseline_bytes)."""
        actual = 0
        fp32_adamw = 0
        for group in self.param_groups:
            for p in group["params"]:
                fp32_adamw += p.numel() * 8  # FP32 m + FP32 v
                st = self.state.get(p, {})
                for v in st.values():
                    if isinstance(v, torch.Tensor):
                        actual += v.numel() * v.element_size()
        return actual, fp32_adamw


# ---------------------------------------------------------------------------
# #7: DiLoCo Outer Nesterov Sync + Zero-WAN Disjoint MoE Expert Bank Merger
# ---------------------------------------------------------------------------


class DiLoCoShardedMoETrainer:
    """Distributed Low-Communication outer Nesterov sync + disjoint MoE merger."""

    def __init__(
        self,
        outer_lr: float = 0.7,
        outer_momentum: float = 0.9,
        inner_steps: int = 500,
    ) -> None:
        self.outer_lr = float(outer_lr)
        self.outer_momentum = float(outer_momentum)
        self.inner_steps = int(max(1, inner_steps))
        self.outer_velocity: Dict[str, torch.Tensor] = {}

    @torch.no_grad()
    def diloco_outer_step(
        self,
        outer_state: Dict[str, torch.Tensor],
        worker_states: Sequence[Dict[str, torch.Tensor]],
    ) -> Dict[str, torch.Tensor]:
        """Apply DiLoCo outer Nesterov momentum update over averaged pseudo-gradients."""
        if not worker_states:
            raise ValueError("worker_states must be non-empty")
        n_workers = float(len(worker_states))
        new_outer: Dict[str, torch.Tensor] = {}
        for k, theta in outer_state.items():
            # Pseudo-gradient g_outer = theta_outer - (1/W) * sum(theta_worker)
            avg_worker = torch.zeros_like(theta, dtype=torch.float32)
            for ws in worker_states:
                avg_worker.add_(ws[k].float())
            avg_worker.div_(n_workers)
            pseudo_grad = theta.float() - avg_worker

            v = self.outer_velocity.get(k)
            if v is None:
                v = torch.zeros_like(pseudo_grad)
            v = self.outer_momentum * v + pseudo_grad
            self.outer_velocity[k] = v
            nesterov_upd = self.outer_momentum * v + pseudo_grad
            new_outer[k] = (theta.float() - self.outer_lr * nesterov_upd).to(theta.dtype)
        return new_outer

    @staticmethod
    @torch.no_grad()
    def merge_disjoint_moe_experts(
        base_experts: torch.Tensor,
        shard_updates: Sequence[Tuple[Sequence[int], torch.Tensor]],
    ) -> torch.Tensor:
        """Zero-WAN merge of disjointly trained MoE expert slices with 0.0 interference.

        Args:
            base_experts: [E, ...] base expert tensor.
            shard_updates: sequence of (expert_indices, updated_expert_slice) pairs
                where expert_indices across shards must be strictly disjoint.
        """
        merged = base_experts.clone()
        seen: set[int] = set()
        num_e = base_experts.shape[0]
        for indices, slice_tensor in shard_updates:
            idx_list = [int(i) for i in indices]
            if len(idx_list) != slice_tensor.shape[0]:
                raise ValueError(
                    f"Index count {len(idx_list)} != slice batch {slice_tensor.shape[0]}"
                )
            for local_i, global_e in enumerate(idx_list):
                if global_e < 0 or global_e >= num_e:
                    raise IndexError(f"Expert index {global_e} out of range [0, {num_e})")
                if global_e in seen:
                    raise ValueError(f"Overlapping expert shard index {global_e}")
                seen.add(global_e)
                merged[global_e].copy_(slice_tensor[local_i])
        return merged

    def wan_bandwidth_reduction(self) -> float:
        return float(self.inner_steps)


# ---------------------------------------------------------------------------
# Comprehensive Verification Suite (--self-test / --gpu0)
# ---------------------------------------------------------------------------


def run_self_test(device_str: str = "cpu") -> Dict[str, object]:
    t0 = time.perf_counter()
    dev = guard_gpu0_device(device_str)
    torch.manual_seed(42)

    checks: Dict[str, Dict[str, object]] = {}
    wrong_acc = 0

    # Guard test: cuda:1 must always raise
    gpu1_blocked = False
    try:
        guard_gpu0_device("cuda:1")
    except RuntimeError:
        gpu1_blocked = True
    if not gpu1_blocked:
        wrong_acc += 1
    checks["gpu1_isolation_guard"] = {"ok": gpu1_blocked}

    # #1 ChunkedLinearCrossEntropy exact parity (forward + dH + dW + db)
    n_tok, dim, vocab = 96, 64, 1024
    h_ref = torch.randn(n_tok, dim, device=dev, dtype=torch.float32, requires_grad=True)
    w_ref = torch.randn(vocab, dim, device=dev, dtype=torch.float32, requires_grad=True)
    b_ref = torch.randn(vocab, device=dev, dtype=torch.float32, requires_grad=True)
    targets = torch.randint(0, vocab, (n_tok,), device=dev)
    targets[::11] = -100

    loss_ref = F.cross_entropy(F.linear(h_ref, w_ref, b_ref), targets, ignore_index=-100)
    loss_ref.backward()

    h_chk = h_ref.detach().clone().requires_grad_(True)
    w_chk = w_ref.detach().clone().requires_grad_(True)
    b_chk = b_ref.detach().clone().requires_grad_(True)
    chunk_ce = ChunkedLinearCrossEntropy(chunk_tokens=19, ignore_index=-100)
    loss_chk = chunk_ce(h_chk, w_chk, targets, b_chk)
    loss_chk.backward()

    loss_diff = float((loss_ref - loss_chk).abs().item())
    dh_diff = float((h_ref.grad - h_chk.grad).abs().max().item())
    dw_diff = float((w_ref.grad - w_chk.grad).abs().max().item())
    db_diff = float((b_ref.grad - b_chk.grad).abs().max().item())
    ce_ok = max(loss_diff, dh_diff, dw_diff, db_diff) < 1e-4
    if not ce_ok:
        wrong_acc += 1
    checks["1_chunked_linear_ce"] = {
        "ok": ce_ok,
        "loss_diff": round(loss_diff, 8),
        "max_grad_diff": round(max(dh_diff, dw_diff, db_diff), 8),
    }

    # #2 RHO-1 Selective Token Loss
    rho1 = RHO1SelectiveTokenLoss(keep_frac=0.35)
    m_loss = torch.linspace(0.5, 4.5, 100, device=dev, requires_grad=True)
    r_loss = torch.linspace(1.0, 2.0, 100, device=dev)
    sel_loss, sel_mask = rho1(m_loss, r_loss)
    sel_loss.backward()
    kept_frac = float(sel_mask.float().mean().item())
    dropped_grad_max = float(m_loss.grad[~sel_mask].abs().max().item())
    kept_grad_min = float(m_loss.grad[sel_mask].abs().min().item())
    rho_ok = (abs(kept_frac - 0.35) <= 0.02) and (dropped_grad_max == 0.0) and (kept_grad_min > 0.0)
    if not rho_ok:
        wrong_acc += 1
    checks["2_rho1_selective_loss"] = {
        "ok": rho_ok,
        "kept_frac": round(kept_frac, 4),
        "dropped_grad_max": dropped_grad_max,
    }

    # #3 PackedSequenceBatcher exact 0.0 cross-doc causal leak
    docs = [[1, 2, 3, 4], [5, 6, 7], [8, 9, 10, 11, 12], [13, 14]]
    packer = PackedSequenceBatcher(max_seq_len=8, pad_id=0)
    packed = packer.pack(docs, device=dev)
    # Run self-attention using packed.causal_mask and perturb doc 1 -> doc 0 output must be 0.0 diff
    x_emb = torch.randn(packed.tokens.shape[0], 8, 16, device=dev)
    attn_logits = (x_emb @ x_emb.transpose(-1, -2)).unsqueeze(1) / 4.0
    attn_logits = attn_logits.masked_fill(~packed.causal_mask, -1e9)
    out1 = torch.softmax(attn_logits, dim=-1).squeeze(1) @ x_emb

    x_pert = x_emb.clone()
    x_pert[0, 4:7] += 100.0  # perturb second document in row 0
    attn_logits2 = (x_pert @ x_pert.transpose(-1, -2)).unsqueeze(1) / 4.0
    attn_logits2 = attn_logits2.masked_fill(~packed.causal_mask, -1e9)
    out2 = torch.softmax(attn_logits2, dim=-1).squeeze(1) @ x_pert
    cross_doc_leak = float((out1[0, :4] - out2[0, :4]).abs().max().item())
    pack_ok = (cross_doc_leak == 0.0) and (packed.utilization > 0.80)
    if not pack_ok:
        wrong_acc += 1
    checks["3_packed_sequence_batcher"] = {
        "ok": pack_ok,
        "cross_doc_leak": cross_doc_leak,
        "utilization": round(packed.utilization, 4),
    }

    # #4 NVFP4SteLinear (E2M1 + 16-elem micro-block + RHT + SR STE)
    nvfp4 = NVFP4SteLinear(64, 32, bias=True, block_size=16, use_rht=True, stochastic_rounding=True).to(dev)
    x_fp4 = torch.randn(16, 64, device=dev, requires_grad=True)
    y_fp4 = nvfp4(x_fp4)
    y_fp4.sum().backward()
    # Verify stochastic rounding is unbiased in expectation over 256 draws
    probe = torch.randn(128, 16, device=dev)
    g_sr = torch.Generator(device=dev).manual_seed(99)
    acc = torch.zeros_like(probe)
    for _ in range(256):
        acc.add_(quantize_dequantize_nvfp4_e2m1(probe, block_size=16, stochastic=True, generator=g_sr))
    sr_bias = float((acc / 256.0 - probe).abs().mean().item())
    # Verify RHT orthogonality Q @ Q.T == I
    rht_err = float((nvfp4.rht_matrix @ nvfp4.rht_matrix.t() - torch.eye(16, device=dev)).abs().max().item())
    fp4_ok = (
        torch.isfinite(y_fp4).all().item()
        and torch.isfinite(x_fp4.grad).all().item()
        and torch.isfinite(nvfp4.weight.grad).all().item()
        and sr_bias < 0.03
        and rht_err < 1e-5
    )
    if not fp4_ok:
        wrong_acc += 1
    checks["4_nvfp4_rht_ste_linear"] = {
        "ok": bool(fp4_ok),
        "sr_mean_bias_256": round(sr_bias, 5),
        "rht_ortho_err": round(rht_err, 7),
    }

    # #5 ProgressiveSeqCurriculum (256 -> 1024 -> 4096)
    curr = ProgressiveSeqCurriculum(total_steps=1000, tokens_per_step=32768)
    s0 = curr.get_config(0)
    s600 = curr.get_config(600)
    s900 = curr.get_config(900)
    flop_savings = curr.attention_flop_savings()
    curr_ok = (
        s0.seq_len == 256
        and s600.seq_len == 1024
        and s900.seq_len == 4096
        and s0.tokens_per_step == s600.tokens_per_step == s900.tokens_per_step == 32768
        and flop_savings >= 2.5
    )
    if not curr_ok:
        wrong_acc += 1
    checks["5_progressive_seq_curriculum"] = {
        "ok": curr_ok,
        "stages": [s0.seq_len, s600.seq_len, s900.seq_len],
        "attn_flop_savings_x": round(flop_savings, 3),
    }

    # #6 LowMemMuon8BitAdamW convergence + >= 3.5x memory cut
    model = nn.Sequential(
        nn.Linear(64, 64),
        nn.GELU(),
        nn.Linear(64, 16),
    ).to(dev)
    opt = LowMemMuon8BitAdamW(model.parameters(), muon_lr=0.02, adam_lr=5e-3, block_size=64)
    x_tr = torch.randn(32, 64, device=dev)
    y_tr = torch.randn(32, 16, device=dev)
    init_loss = float(F.mse_loss(model(x_tr), y_tr).item())
    for _ in range(25):
        opt.zero_grad(set_to_none=True)
        loss = F.mse_loss(model(x_tr), y_tr)
        loss.backward()
        opt.step()
    final_loss = float(F.mse_loss(model(x_tr), y_tr).item())
    act_bytes, base_bytes = opt.state_memory_bytes()
    mem_ratio = float(base_bytes) / float(max(act_bytes, 1))
    opt_ok = (final_loss < init_loss * 0.35) and (mem_ratio >= 3.5)
    if not opt_ok:
        wrong_acc += 1
    checks["6_lowmem_muon_8bit_adamw"] = {
        "ok": opt_ok,
        "init_loss": round(init_loss, 5),
        "final_loss": round(final_loss, 5),
        "state_mem_reduction_x": round(mem_ratio, 3),
    }

    # #7 DiLoCo outer sync + Zero-WAN Disjoint MoE Expert Merger
    diloco = DiLoCoShardedMoETrainer(outer_lr=0.7, outer_momentum=0.9, inner_steps=500)
    outer = {"w": torch.zeros(8, 8, device=dev)}
    w1 = {"w": torch.ones(8, 8, device=dev) * 1.0}
    w2 = {"w": torch.ones(8, 8, device=dev) * 3.0}
    # avg_worker = 2.0 => pseudo_grad = -2.0 => v = -2.0 => nesterov = -3.8 => new_outer = 0 - 0.7*(-3.8) = 2.66
    updated = diloco.diloco_outer_step(outer, [w1, w2])
    expected_val = 2.66
    diloco_err = float((updated["w"] - expected_val).abs().max().item())

    base_e = torch.arange(8 * 4, dtype=torch.float32, device=dev).reshape(8, 4)
    shard_a = torch.full((2, 4), 100.0, device=dev)
    shard_b = torch.full((2, 4), 200.0, device=dev)
    merged = diloco.merge_disjoint_moe_experts(base_e, [([1, 3], shard_a), ([5, 7], shard_b)])
    untouched_diff = float((merged[[0, 2, 4, 6]] - base_e[[0, 2, 4, 6]]).abs().max().item())
    overlap_blocked = False
    try:
        diloco.merge_disjoint_moe_experts(base_e, [([1, 2], shard_a), ([2, 3], shard_b)])
    except ValueError:
        overlap_blocked = True
    diloco_ok = (
        diloco_err < 1e-5
        and untouched_diff == 0.0
        and float(merged[1, 0].item()) == 100.0
        and float(merged[7, 0].item()) == 200.0
        and overlap_blocked
    )
    if not diloco_ok:
        wrong_acc += 1
    checks["7_diloco_disjoint_moe_merger"] = {
        "ok": diloco_ok,
        "diloco_err": round(diloco_err, 7),
        "untouched_expert_diff": untouched_diff,
        "wan_reduction_x": diloco.wan_bandwidth_reduction(),
    }

    return {
        "ok": wrong_acc == 0,
        "wrong_acc": wrong_acc,
        "device": str(dev),
        "wall_s": round(time.perf_counter() - t0, 4),
        "checks": checks,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Blackwell Next-Tier Training Ops (#1-#7)")
    parser.add_argument("--self-test", action="store_true", help="Run all 7 verification checks")
    parser.add_argument("--gpu0", action="store_true", help="Run self-test on cuda:0 (never cuda:1)")
    parser.add_argument("--json", action="store_true", help="Emit JSON output")
    args = parser.parse_args()

    device = "cuda:0" if args.gpu0 else "cpu"
    res = run_self_test(device_str=device)
    if args.json:
        print(json.dumps(res, indent=2))
    else:
        print(
            f"blackwell_nexttier_train_ops ok={res['ok']} wrong_acc={res['wrong_acc']} "
            f"device={res['device']} wall_s={res['wall_s']}"
        )
    return 0 if res["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
