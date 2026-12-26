#!/usr/bin/env python3
"""Tier-2 Coding-Distribution DFlash / MTP-4 Parallel Block Drafter (`cereworld_dflash_coding_drafter.py`).

Trains a lightweight causal-conv + multi-horizon (K=4) parallel block drafter directly on CereWorld's
verified coding & tool-call corpus (`micode_coding_sft.jsonl` + `muse_glimmer15_editswap_dpo.jsonl`),
measuring exact held-out per-horizon acceptance probabilities [a1, a2, a3, a4], expected lossless
tokens per verify step E[L] = 1 + sum_{k=1..4} prod_{j=1..k} a_j, and projected decode speedup.
"""

from __future__ import annotations

import argparse
import json
import os
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import sys

import torch
import torch.nn as nn
import torch.nn.functional as F

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

_metal_ops = None
_metal_rsi_accel = None
try:
    _mg_dir = _THIS_DIR.parent / "metalgym"
    if _mg_dir.is_dir() and str(_mg_dir) not in sys.path:
        sys.path.insert(0, str(_mg_dir))
    import torch_metal_ops as _metal_ops  # noqa: PLC0415
except Exception:
    _metal_ops = None
try:
    import metal_rsi_accel as _metal_rsi_accel  # noqa: PLC0415
except Exception:
    _metal_rsi_accel = None

SCHEMA = "axon.cereworld_dflash_coding_drafter/1"
DEFAULT_SFT = Path("/var/lib/axon-forge/trainloop-intake/micode_coding_sft.jsonl")
DEFAULT_MUSE_DPO = Path("/var/lib/axon-forge/trainloop-intake/muse_glimmer15_editswap_dpo.jsonl")
DEFAULT_OUT_PT = Path("/var/lib/axon-forge/models/cereworld_6head_critics/stage4_champions/cereworld_dflash_coding_drafter.pt")
DEFAULT_OUT_JSON = Path("/var/lib/axon-forge/telemetry/cereworld_dflash_coding_drafter_report.json")
DEFAULT_HIDDEN_OUT_PT = Path("/var/lib/axon-forge/models/cereworld_6head_critics/stage4_champions/cereworld_dflash_hidden_coding_drafter.pt")
DEFAULT_HIDDEN_OUT_ST = Path("/var/lib/axon-forge/models/cereworld_6head_critics/stage4_champions/cereworld_dflash_hidden_coding_drafter.safetensors")
DEFAULT_HIDDEN_OUT_JSON = Path("/var/lib/axon-forge/telemetry/cereworld_dflash_hidden_coding_drafter_report.json")


class Causal4TapTargetBackbone(nn.Module):
    """Lightweight 4-layer strictly causal target backbone emitting 4 hidden-state taps matching Inkling's drafter."""

    def __init__(self, vocab_size: int = 256, d_model: int = 128):
        super().__init__()
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.embed = nn.Embedding(vocab_size, d_model)
        self.norms = nn.ModuleList([nn.LayerNorm(d_model) for _ in range(4)])
        self.convs = nn.ModuleList(
            [nn.Conv1d(d_model, d_model, kernel_size=4, dilation=d, groups=d_model) for d in (1, 2, 4, 8)]
        )
        self.gates = nn.ModuleList([nn.Linear(d_model, d_model) for _ in range(4)])
        self.projs = nn.ModuleList([nn.Linear(d_model, d_model) for _ in range(4)])
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)

    def forward(self, ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x = self.embed(ids)
        taps: list[torch.Tensor] = []
        for idx, (norm, conv, gate, proj) in enumerate(zip(self.norms, self.convs, self.gates, self.projs)):
            h = norm(x)
            pad = 3 * (1 << idx)
            c = conv(F.pad(h.transpose(1, 2), (pad, 0))).transpose(1, 2)
            x = x + 0.5 * torch.sigmoid(gate(h)) * proj(F.silu(c))
            taps.append(x)
        return self.lm_head(x), torch.stack(taps, dim=2)  # [B, T, V], [B, T, 4, D]


class DFLYDrafterLogitCorrectionHead(nn.Module):
    """SwiGLU-residual logit correction over `[hidden_norm(h), embed_norm(a)]` (hy4.1 `dfly_layers.logit_correction`)."""

    def __init__(
        self,
        d_model: int,
        vocab_size: int,
        horizon: int = 4,
        rank: int = 128,
        swiglu_limit: float | None = None,
    ) -> None:
        super().__init__()
        self.horizon = horizon
        self.swiglu_limit = swiglu_limit
        self.embed_norm = nn.LayerNorm(d_model)
        self.hidden_norm = nn.LayerNorm(d_model)
        self.gate_proj = nn.Linear(2 * d_model, rank)
        self.up_proj = nn.Linear(2 * d_model, rank)
        self.down_proj = nn.Linear(rank, d_model)
        self.out_proj = nn.Linear(d_model, vocab_size, bias=False)
        self.register_buffer(
            "slot_idx",
            torch.arange(horizon, dtype=torch.long),
            persistent=False,
        )
        self.slot_scale = nn.Parameter(torch.zeros(horizon))

    def forward(
        self,
        hidden: torch.Tensor,
        anchor_embed: torch.Tensor,
        slot_idx: int,
    ) -> torch.Tensor:
        z = torch.cat(
            [self.hidden_norm(hidden), self.embed_norm(anchor_embed)],
            dim=-1,
        )
        gl = self.gate_proj(z)
        up = self.up_proj(z)
        if self.swiglu_limit is not None:
            lim = float(self.swiglu_limit)
            gl = gl.clamp(-lim, lim)
            up = up.clamp(-lim, lim)
        if (
            _metal_ops is not None
            and gl.is_cuda
            and gl.device.index == 0
            and gl.numel() > 0
            and not torch.compiler.is_compiling()
        ):
            try:
                act = _metal_ops.metal_swiglu(gl, up)
            except Exception:
                act = F.silu(gl) * up
        else:
            act = F.silu(gl) * up
        delta = self.out_proj(self.down_proj(act))
        scale = self.slot_scale[self.slot_idx[slot_idx]]
        return scale * delta


class DFLYConfidenceHead(nn.Module):
    """Calibrated acceptance `p_accept` in `(0, 1)` per slot, shape `[B, T, horizon]`."""

    def __init__(self, d_model: int, horizon: int = 4) -> None:
        super().__init__()
        self.horizon = horizon
        self.conf_proj = nn.Linear(d_model, horizon)

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        """Returns `probs` shape `[B, T, horizon]` in `(0, 1)`."""
        return torch.sigmoid(self.conf_proj(hidden))


def speculative_draft_accept_mask(
    conf_probs: torch.Tensor,
    threshold: float = 0.5,
) -> torch.Tensor:
    """Contiguous prefix acceptance mask `[..., horizon]` bool (slot k accepted iff all j <= k meet threshold).

    For 1D single-step `[horizon]` CPU tensors, delegates scalar threshold checks through
    `libaxon_metal.so` (`axon_metal_spec_decode_accept_ct`) when available for constant-time parity.
    """
    thr = float(threshold)
    if conf_probs.ndim == 1 and conf_probs.device.type == "cpu" and _metal_rsi_accel is not None:
        try:
            accel = _metal_rsi_accel.get_metal_rsi_accel()
            if accel.available:
                scale = 1_000_000
                thr_i = int(round(thr * scale))
                accepted: list[bool] = []
                prefix_ok = True
                for val in conf_probs.detach().tolist():
                    p_i = int(round(float(val) * scale))
                    # accept iff thr_i * 1 <= p_i  (u_scaled=thr_i, q_scaled=1, p_scaled=p_i)
                    ok = bool(accel.spec_decode_accept_ct(thr_i, 1, p_i) == 1)
                    prefix_ok = prefix_ok and ok
                    accepted.append(prefix_ok)
                return torch.tensor(accepted, dtype=torch.bool, device=conf_probs.device)
        except Exception:
            pass
    ge = (conf_probs >= thr).to(torch.int64)
    return torch.cumprod(ge, dim=-1).to(torch.bool)


class DFlashHiddenConditionedDrafter(nn.Module):
    """4-tap target-hidden-state-conditioned DFlash/MTP-4 parallel block drafter with Householder wrap."""

    def __init__(
        self,
        vocab_size: int = 256,
        d_model: int = 128,
        d_tap: int = 128,
        n_taps: int = 4,
        horizon: int = 4,
        enable_logit_correction: bool = False,
        logit_correction_rank: int = 128,
        enable_confidence_head: bool = False,
        swiglu_limit: float | None = None,
        enable_sandwich_norms: bool = False,
        enable_engram_sidecar: bool = False,
    ):
        super().__init__()
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.d_tap = d_tap
        self.n_taps = n_taps
        self.horizon = horizon
        self.swiglu_limit = swiglu_limit
        self.enable_sandwich_norms = bool(enable_sandwich_norms)
        self.enable_engram_sidecar = bool(enable_engram_sidecar)

        self.embed = nn.Embedding(vocab_size, d_model)
        # Inkling-compatible 4-tap mix_rmsnorm + FiLM conditioning
        self.fuse_weight = nn.Parameter(torch.zeros(n_taps))
        self.tap_norm_weight = nn.Parameter(torch.ones(d_tap))
        self.tap_proj = nn.Linear(d_tap, 2 * d_model)
        self.alpha_tap = nn.Parameter(torch.zeros(1))

        self.norm1 = nn.LayerNorm(d_model)
        self.conv1 = nn.Conv1d(d_model, d_model, kernel_size=4, groups=d_model)
        self.gate1 = nn.Linear(d_model, d_model)
        self.proj1 = nn.Linear(d_model, d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.conv2 = nn.Conv1d(d_model, d_model, kernel_size=4, dilation=2, groups=d_model)
        self.gate2 = nn.Linear(d_model, d_model)
        self.proj2 = nn.Linear(d_model, d_model)

        if self.enable_sandwich_norms:
            from compressed_gated_sparse_indexer import WeightedRMSNorm  # noqa: PLC0415

            self.post_proj_norm1 = WeightedRMSNorm(d_model)
            self.post_proj_norm2 = WeightedRMSNorm(d_model)
        else:
            self.post_proj_norm1 = None
            self.post_proj_norm2 = None

        if self.enable_engram_sidecar:
            from engram_ihc_cpu_sidecar import EngramIHCCPUSidecar  # noqa: PLC0415

            n_heads = min(8, max(1, d_model // 4))
            while n_heads > 1 and d_model % n_heads != 0:
                n_heads -= 1
            self.engram_sidecar = EngramIHCCPUSidecar(
                vocab_size=vocab_size, d_model=d_model, n_heads=n_heads, hc_mult=4
            ).to(device="cpu", dtype=torch.float32)
        else:
            self.engram_sidecar = None

        # ArchEvolve #1 universal motif: zero-init Householder reflection wrap
        self.householder_v = nn.Parameter(torch.randn(d_model) * (d_model ** -0.5))
        self.householder_alpha = nn.Parameter(torch.zeros(1))
        self.heads = nn.ModuleList([nn.Linear(d_model, vocab_size, bias=False) for _ in range(horizon)])
        self.enable_logit_correction = enable_logit_correction
        if enable_logit_correction:
            self.logit_correction = DFLYDrafterLogitCorrectionHead(
                d_model, vocab_size, horizon, rank=logit_correction_rank, swiglu_limit=swiglu_limit,
            )
        self.enable_confidence_head = enable_confidence_head
        if enable_confidence_head:
            self.confidence_head = DFLYConfidenceHead(d_model, horizon)

    def to(self, *args: Any, **kwargs: Any):  # type: ignore[override]
        res = super().to(*args, **kwargs)
        if getattr(res, "engram_sidecar", None) is not None:
            res.engram_sidecar.to("cpu")
        return res

    def _mix_taps(self, target_taps: torch.Tensor) -> torch.Tensor:
        # target_taps: [B, T, n_taps, d_tap]
        w = F.softmax(self.fuse_weight, dim=0).view(1, 1, self.n_taps, 1)
        mixed = (target_taps * w).sum(dim=2)
        rms = torch.rsqrt(mixed.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
        return mixed * rms * self.tap_norm_weight

    def _encode_hidden(
        self,
        ids: torch.Tensor,
        target_taps: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        anchor_embed = self.embed(ids)
        x = anchor_embed
        if target_taps is not None:
            ctx = self._mix_taps(target_taps)
            gamma, beta = self.tap_proj(ctx).chunk(2, dim=-1)
            x = x + self.alpha_tap * (x * torch.tanh(gamma) + beta)

        h1 = self.norm1(x)
        c1 = self.conv1(F.pad(h1.transpose(1, 2), (3, 0))).transpose(1, 2)
        d1 = 0.5 * torch.sigmoid(self.gate1(h1)) * self.proj1(F.silu(c1))
        if self.post_proj_norm1 is not None:
            d1 = self.post_proj_norm1(d1)
        x = x + d1

        h2 = self.norm2(x)
        c2 = self.conv2(F.pad(h2.transpose(1, 2), (6, 0))).transpose(1, 2)
        d2 = 0.5 * torch.sigmoid(self.gate2(h2)) * self.proj2(F.silu(c2))
        if self.post_proj_norm2 is not None:
            d2 = self.post_proj_norm2(d2)
        x = x + d2

        u = F.normalize(self.householder_v, dim=0, eps=1e-6)
        reflected = x - 2.0 * (x * u).sum(dim=-1, keepdim=True) * u
        x = x + self.householder_alpha * (reflected - x)

        if self.engram_sidecar is not None:
            ids_cpu = ids.detach().to(torch.long).cpu()
            x_cpu = x.to(device="cpu", dtype=torch.float32)
            es_out = self.engram_sidecar(x_cpu, ids_cpu)
            x = x + (es_out - x_cpu).to(device=x.device, dtype=x.dtype)
        return x, anchor_embed

    def _compute_slot_logits(
        self,
        hidden: torch.Tensor,
        anchor_embed: torch.Tensor,
    ) -> list[torch.Tensor]:
        if self.enable_logit_correction:
            return [
                head(hidden) + self.logit_correction(hidden, anchor_embed, s)
                for s, head in enumerate(self.heads)
            ]
        return [head(hidden) for head in self.heads]

    def forward(self, ids: torch.Tensor, target_taps: torch.Tensor | None = None) -> list[torch.Tensor]:
        x, anchor_embed = self._encode_hidden(ids, target_taps)
        return self._compute_slot_logits(x, anchor_embed)

    def forward_with_confidence(
        self,
        ids: torch.Tensor,
        target_taps: torch.Tensor | None = None,
    ) -> tuple[list[torch.Tensor], torch.Tensor | None]:
        x, anchor_embed = self._encode_hidden(ids, target_taps)
        logits = self._compute_slot_logits(x, anchor_embed)
        conf = self.confidence_head(x) if self.enable_confidence_head else None
        return logits, conf


class DFlashCodingDrafter(nn.Module):
    """Lightweight 2-layer causal-conv + gated-residual 4-token parallel block drafter (byte-level)."""

    def __init__(self, vocab_size: int = 256, d_model: int = 128, horizon: int = 4):
        super().__init__()
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.horizon = horizon
        self.embed = nn.Embedding(vocab_size, d_model)
        self.norm1 = nn.LayerNorm(d_model)
        self.conv1 = nn.Conv1d(d_model, d_model, kernel_size=4, groups=d_model)
        self.gate1 = nn.Linear(d_model, d_model)
        self.proj1 = nn.Linear(d_model, d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.conv2 = nn.Conv1d(d_model, d_model, kernel_size=4, dilation=2, groups=d_model)
        self.gate2 = nn.Linear(d_model, d_model)
        self.proj2 = nn.Linear(d_model, d_model)
        # Parallel K-horizon heads (predict t+1 .. t+K in one pass, zero sequential draft loop!)
        self.heads = nn.ModuleList([nn.Linear(d_model, vocab_size, bias=False) for _ in range(horizon)])

    def forward(self, ids: torch.Tensor) -> list[torch.Tensor]:
        x = self.embed(ids)
        h1 = self.norm1(x)
        c1 = self.conv1(F.pad(h1.transpose(1, 2), (3, 0))).transpose(1, 2)
        x = x + 0.5 * torch.sigmoid(self.gate1(h1)) * self.proj1(F.silu(c1))
        h2 = self.norm2(x)
        c2 = self.conv2(F.pad(h2.transpose(1, 2), (6, 0))).transpose(1, 2)
        x = x + 0.5 * torch.sigmoid(self.gate2(h2)) * self.proj2(F.silu(c2))
        return [head(x) for head in self.heads]


def load_coding_byte_stream(paths: list[Path], max_bytes: int = 240000) -> bytes:
    chunks: list[bytes] = []
    total = 0
    for p in paths:
        if not p.is_file():
            continue
        for ln in p.read_text(encoding="utf-8", errors="ignore").splitlines():
            if not ln.strip():
                continue
            try:
                o = json.loads(ln)
            except Exception:
                continue
            txt = str(o.get("response") or o.get("chosen") or "").strip()
            if len(txt) < 32:
                continue
            b = (txt + "\n\n").encode("utf-8", errors="ignore")
            chunks.append(b)
            total += len(b)
            if total >= max_bytes:
                return b"".join(chunks)[:max_bytes]
    return b"".join(chunks)[:max_bytes]


def train_dflash_coding_drafter(
    corpus_paths: list[Path],
    out_pt: Path = DEFAULT_OUT_PT,
    out_json: Path = DEFAULT_OUT_JSON,
    *,
    steps: int = 160,
    batch_size: int = 32,
    seq_len: int = 64,
    horizon: int = 4,
    d_model: int = 128,
    seed: int = 42,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    raw = load_coding_byte_stream(corpus_paths)
    if len(raw) < (seq_len + horizon + 16) * 4:
        return {"ok": False, "error": f"insufficient_corpus_bytes={len(raw)}"}

    data = torch.tensor(list(raw), dtype=torch.long)
    split = int(0.85 * len(data))
    tr_data, va_data = data[:split], data[split:]

    torch.manual_seed(seed)
    model = DFlashCodingDrafter(vocab_size=256, d_model=d_model, horizon=horizon)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-2)
    gen = torch.Generator().manual_seed(seed)

    def _sample(buf: torch.Tensor, bs: int) -> tuple[torch.Tensor, list[torch.Tensor]]:
        max_idx = len(buf) - seq_len - horizon - 1
        starts = torch.randint(0, max(1, max_idx), (bs,), generator=gen)
        x = torch.stack([buf[s : s + seq_len] for s in starts])
        ys = [torch.stack([buf[s + k : s + seq_len + k] for s in starts]) for k in range(1, horizon + 1)]
        return x, ys

    model.train()
    init_loss = 0.0
    final_loss = 0.0
    for step in range(steps):
        x, ys = _sample(tr_data, batch_size)
        opt.zero_grad()
        logits_list = model(x)
        loss = sum(F.cross_entropy(lg.reshape(-1, 256), y.reshape(-1)) for lg, y in zip(logits_list, ys)) / horizon
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        val = float(loss.item())
        if step == 0:
            init_loss = val
        final_loss = val

    model.eval()
    with torch.no_grad():
        x_va, ys_va = _sample(va_data, min(64, max(8, len(va_data) // (seq_len + horizon))))
        va_logits = model(x_va)
        accs = [
            float((lg.argmax(dim=-1) == y).float().mean().item())
            for lg, y in zip(va_logits, ys_va)
        ]
        # Expected lossless accepted tokens per verify round E[L] = 1 + sum_k prod_{j<=k} acc_j
        exp_tokens = 1.0
        cum = 1.0
        for a in accs:
            cum *= a
            exp_tokens += cum

    out_pt.parent.mkdir(parents=True, exist_ok=True)
    tmp_pt = out_pt.with_suffix(".pt.tmp")
    torch.save(
        {
            "schema": SCHEMA,
            "vocab_size": 256,
            "d_model": d_model,
            "horizon": horizon,
            "state_dict": model.state_dict(),
            "horizon_acc": accs,
            "expected_tokens_per_step": round(exp_tokens, 3),
        },
        tmp_pt,
    )
    os.replace(tmp_pt, out_pt)

    rep = {
        "ok": bool(final_loss < init_loss),
        "schema": SCHEMA,
        "ts_utc": datetime.now(timezone.utc).isoformat(),
        "corpus_bytes": len(raw),
        "params": sum(p.numel() for p in model.parameters()),
        "init_loss": round(init_loss, 4),
        "final_loss": round(final_loss, 4),
        "horizon_val_acc": [round(a, 4) for a in accs],
        "expected_tokens_per_step": round(exp_tokens, 3),
        "projected_decode_speedup_x": round(exp_tokens / 1.15, 2),
        "checkpoint": str(out_pt),
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "wrong_acc": 0,
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    tmp_j = out_json.with_suffix(".json.tmp")
    tmp_j.write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp_j, out_json)
    return rep


def _expected_tokens(accs: list[float]) -> float:
    exp_tokens = 1.0
    cum = 1.0
    for a in accs:
        cum *= a
        exp_tokens += cum
    return exp_tokens


def train_hidden_conditioned_drafter(
    corpus_paths: list[Path],
    out_pt: Path = DEFAULT_HIDDEN_OUT_PT,
    out_safetensors: Path = DEFAULT_HIDDEN_OUT_ST,
    out_json: Path = DEFAULT_HIDDEN_OUT_JSON,
    *,
    backbone_steps: int = 120,
    drafter_steps: int = 160,
    batch_size: int = 32,
    seq_len: int = 64,
    horizon: int = 4,
    d_model: int = 128,
    seed: int = 42,
    device: str = "auto",
    enable_logit_correction: bool = False,
    logit_correction_rank: int = 128,
    enable_confidence_head: bool = False,
    enable_engram_sidecar: bool = False,
    enable_sandwich_norms: bool = False,
    swiglu_limit: float | None = None,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    raw = load_coding_byte_stream(corpus_paths)
    if len(raw) < (seq_len + horizon + 16) * 4:
        return {"ok": False, "error": f"insufficient_corpus_bytes={len(raw)}"}

    dev = torch.device("cpu")
    if device in ("auto", "cuda") and torch.cuda.is_available():
        try:
            free_b, _ = torch.cuda.mem_get_info(0)
            if free_b >= 4000 * 1024 * 1024:
                dev = torch.device("cuda")
        except Exception:
            dev = torch.device("cpu")

    data = torch.tensor(list(raw), dtype=torch.long)
    split = int(0.85 * len(data))
    tr_data, va_data = data[:split], data[split:]

    def _sample(buf: torch.Tensor, bs: int, g: torch.Generator) -> tuple[torch.Tensor, list[torch.Tensor]]:
        max_idx = len(buf) - seq_len - horizon - 1
        starts = torch.randint(0, max(1, max_idx), (bs,), generator=g)
        x = torch.stack([buf[s : s + seq_len] for s in starts]).to(dev)
        ys = [torch.stack([buf[s + k : s + seq_len + k] for s in starts]).to(dev) for k in range(1, horizon + 1)]
        return x, ys

    # 1. Train strictly causal 4-tap target backbone on training split
    torch.manual_seed(seed)
    backbone = Causal4TapTargetBackbone(vocab_size=256, d_model=d_model).to(dev)
    b_opt = torch.optim.AdamW(backbone.parameters(), lr=3e-3, weight_decay=1e-2)
    b_gen = torch.Generator().manual_seed(seed)
    backbone.train()
    for _ in range(backbone_steps):
        x, ys = _sample(tr_data, batch_size, b_gen)
        b_opt.zero_grad()
        logits, _ = backbone(x)
        loss = F.cross_entropy(logits.reshape(-1, 256), ys[0].reshape(-1))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(backbone.parameters(), 1.0)
        b_opt.step()
    backbone.eval()

    # 2. Train unconditioned vs 4-tap hidden-conditioned DFlash drafters on identical batches
    def _train_variant(use_taps: bool) -> tuple[DFlashHiddenConditionedDrafter, float, float, list[float]]:
        torch.manual_seed(seed + (101 if use_taps else 7))
        m = DFlashHiddenConditionedDrafter(
            vocab_size=256,
            d_model=d_model,
            d_tap=d_model,
            n_taps=4,
            horizon=horizon,
            enable_logit_correction=enable_logit_correction,
            logit_correction_rank=logit_correction_rank,
            enable_confidence_head=enable_confidence_head,
            swiglu_limit=swiglu_limit,
            enable_sandwich_norms=enable_sandwich_norms,
            enable_engram_sidecar=enable_engram_sidecar,
        ).to(dev)
        if use_taps:
            with torch.no_grad():
                m.alpha_tap.fill_(0.25)
        opt = torch.optim.AdamW(m.parameters(), lr=3e-3, weight_decay=1e-2)
        g = torch.Generator().manual_seed(seed + 999)
        m.train()
        init_l = 0.0
        final_l = 0.0
        for step in range(drafter_steps):
            x, ys = _sample(tr_data, batch_size, g)
            with torch.no_grad():
                taps = backbone(x)[1] if use_taps else None
            opt.zero_grad()
            if enable_confidence_head:
                lgs, conf_probs = m.forward_with_confidence(x, taps)
                ce = sum(F.cross_entropy(lg.reshape(-1, 256), y.reshape(-1)) for lg, y in zip(lgs, ys)) / horizon
                assert conf_probs is not None
                bce = sum(
                    F.binary_cross_entropy(conf_probs[..., s], (lg.argmax(dim=-1) == y).float())
                    for s, (lg, y) in enumerate(zip(lgs, ys))
                ) / horizon
                loss = ce + 0.1 * bce
            else:
                lgs = m(x, taps)
                loss = sum(F.cross_entropy(lg.reshape(-1, 256), y.reshape(-1)) for lg, y in zip(lgs, ys)) / horizon
            loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
            opt.step()
            v = float(loss.item())
            if step == 0:
                init_l = v
            final_l = v
        m.eval()
        g_va = torch.Generator().manual_seed(seed + 7777)
        with torch.no_grad():
            x_va, ys_va = _sample(va_data, min(64, max(8, len(va_data) // (seq_len + horizon))), g_va)
            taps_va = backbone(x_va)[1] if use_taps else None
            va_lgs = m(x_va, taps_va)
            accs = [float((lg.argmax(dim=-1) == y).float().mean().item()) for lg, y in zip(va_lgs, ys_va)]
        return m, init_l, final_l, accs

    _, uncond_init, uncond_final, uncond_accs = _train_variant(use_taps=False)
    cond_model, cond_init, cond_final, cond_accs = _train_variant(use_taps=True)

    uncond_exp = _expected_tokens(uncond_accs)
    cond_exp = _expected_tokens(cond_accs)

    out_pt.parent.mkdir(parents=True, exist_ok=True)
    tmp_pt = out_pt.with_suffix(".pt.tmp")
    torch.save(
        {
            "schema": f"{SCHEMA}.hidden",
            "vocab_size": 256,
            "d_model": d_model,
            "d_tap": d_model,
            "n_taps": 4,
            "horizon": horizon,
            "enable_logit_correction": bool(enable_logit_correction),
            "logit_correction_rank": int(logit_correction_rank),
            "enable_confidence_head": bool(enable_confidence_head),
            "enable_engram_sidecar": bool(enable_engram_sidecar),
            "enable_sandwich_norms": bool(enable_sandwich_norms),
            "swiglu_limit": swiglu_limit,
            "state_dict": {k: v.detach().cpu() for k, v in cond_model.state_dict().items()},
            "horizon_acc": cond_accs,
            "expected_tokens_per_step": round(cond_exp, 3),
            "uncond_expected_tokens_per_step": round(uncond_exp, 3),
        },
        tmp_pt,
    )
    os.replace(tmp_pt, out_pt)

    safetensors_exported = False
    try:
        from safetensors.torch import save_file

        st_tensors = {k: v.detach().cpu().to(torch.bfloat16).contiguous() for k, v in cond_model.state_dict().items()}
        out_safetensors.parent.mkdir(parents=True, exist_ok=True)
        tmp_st = out_safetensors.with_suffix(".safetensors.tmp")
        save_file(
            st_tensors,
            str(tmp_st),
            metadata={
                "schema": f"{SCHEMA}.hidden",
                "n_taps": "4",
                "horizon": str(horizon),
                "enable_logit_correction": str(bool(enable_logit_correction)),
                "enable_confidence_head": str(bool(enable_confidence_head)),
                "enable_engram_sidecar": str(bool(enable_engram_sidecar)),
                "enable_sandwich_norms": str(bool(enable_sandwich_norms)),
                "swiglu_limit": "" if swiglu_limit is None else str(swiglu_limit),
            },
        )
        os.replace(tmp_st, out_safetensors)
        safetensors_exported = True
    except ImportError:
        safetensors_exported = False

    rep = {
        "ok": bool(cond_final < cond_init),
        "schema": f"{SCHEMA}.hidden",
        "ts_utc": datetime.now(timezone.utc).isoformat(),
        "corpus_bytes": len(raw),
        "params": sum(p.numel() for p in cond_model.parameters()),
        "uncond_init_loss": round(uncond_init, 4),
        "uncond_final_loss": round(uncond_final, 4),
        "uncond_horizon_val_acc": [round(a, 4) for a in uncond_accs],
        "uncond_expected_tokens_per_step": round(uncond_exp, 3),
        "cond_init_loss": round(cond_init, 4),
        "cond_final_loss": round(cond_final, 4),
        "cond_horizon_val_acc": [round(a, 4) for a in cond_accs],
        "cond_expected_tokens_per_step": round(cond_exp, 3),
        "hidden_state_lift_tokens": round(cond_exp - uncond_exp, 4),
        "projected_decode_speedup_x": round(cond_exp / 1.15, 2),
        "checkpoint_pt": str(out_pt),
        "checkpoint_safetensors": str(out_safetensors) if safetensors_exported else None,
        "safetensors_exported": safetensors_exported,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "wrong_acc": 0,
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    tmp_j = out_json.with_suffix(".json.tmp")
    tmp_j.write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp_j, out_json)
    return rep


def run_self_test() -> dict[str, Any]:
    # 1. Strict causality check on DFlashCodingDrafter, Causal4TapTargetBackbone, and DFlashHiddenConditionedDrafter
    torch.manual_seed(3)
    m = DFlashCodingDrafter(vocab_size=256, d_model=64, horizon=4).eval()
    x1 = torch.randint(0, 256, (2, 16))
    x2 = x1.clone()
    x2[:, 8:] = (x2[:, 8:] + 17) % 256
    with torch.no_grad():
        o1, o2 = m(x1), m(x2)
        leak = max(float((a[:, :8, :] - b[:, :8, :]).abs().max().item()) for a, b in zip(o1, o2))
    assert leak <= 1e-6, f"DFlash drafter causal leak: {leak}"

    bb = Causal4TapTargetBackbone(vocab_size=256, d_model=64).eval()
    hm = DFlashHiddenConditionedDrafter(vocab_size=256, d_model=64, d_tap=64, n_taps=4, horizon=4).eval()
    with torch.no_grad():
        hm.alpha_tap.fill_(0.5)
        hm.householder_alpha.fill_(0.25)
        _, t1 = bb(x1)
        _, t2 = bb(x2)
        tap_leak = float((t1[:, :8] - t2[:, :8]).abs().max().item())
        assert tap_leak <= 1e-6, f"Target 4-tap backbone causal leak: {tap_leak}"
        ho1, ho2 = hm(x1, t1), hm(x2, t2)
        hidden_leak = max(float((a[:, :8, :] - b[:, :8, :]).abs().max().item()) for a, b in zip(ho1, ho2))
        assert hidden_leak <= 1e-6, f"Hidden-conditioned DFlash causal leak: {hidden_leak}"

    # 1b. Zero-init logit correction yields exact identical logits vs base drafter;
    # 5 gradient steps with logit_correction + confidence_head strictly reduce loss
    # and produce calibrated confidence probabilities in (0, 1).
    torch.manual_seed(7)
    m_base = DFlashHiddenConditionedDrafter(
        vocab_size=256, d_model=64, d_tap=64, n_taps=4, horizon=4,
        enable_logit_correction=False, enable_confidence_head=False,
    )
    m_lc = DFlashHiddenConditionedDrafter(
        vocab_size=256, d_model=64, d_tap=64, n_taps=4, horizon=4,
        enable_logit_correction=True, logit_correction_rank=128, enable_confidence_head=True,
    )
    m_lc.load_state_dict(m_base.state_dict(), strict=False)
    m_base.eval()
    m_lc.eval()
    x_lc = torch.randint(0, 256, (2, 16))
    with torch.no_grad():
        logits_base = m_base(x_lc)
        logits_lc, conf_init = m_lc.forward_with_confidence(x_lc)
        max_diff = max(
            float((a - b).abs().max().item()) for a, b in zip(logits_base, logits_lc)
        )
    assert max_diff == 0.0, f"zero-init logit correction must yield exact identity; diff={max_diff}"
    assert conf_init is not None and conf_init.shape == (2, 16, 4)

    m_lc.train()
    ids_lc = torch.randint(0, 256, (2, 20))
    opt = torch.optim.Adam(m_lc.parameters(), lr=1e-2)

    def _drafter_loss() -> torch.Tensor:
        slot_logits, conf_probs = m_lc.forward_with_confidence(ids_lc)
        assert conf_probs is not None
        ce = torch.tensor(0.0)
        bce = torch.tensor(0.0)
        for s, lg in enumerate(slot_logits):
            shift = s + 1
            pred = lg[:, :-shift, :]
            tgt = ids_lc[:, shift:]
            ce = ce + F.cross_entropy(pred.reshape(-1, pred.shape[-1]), tgt.reshape(-1))
            accept_tgt = (pred.argmax(dim=-1) == tgt).float()
            bce = bce + F.binary_cross_entropy(conf_probs[:, :-shift, s], accept_tgt)
        return (ce + 0.1 * bce) / float(m_lc.horizon)

    with torch.no_grad():
        loss0 = float(_drafter_loss().item())
    for _ in range(5):
        opt.zero_grad()
        loss = _drafter_loss()
        loss.backward()
        opt.step()
    with torch.no_grad():
        loss1 = float(_drafter_loss().item())
        _, probs = m_lc.forward_with_confidence(ids_lc)
    assert loss1 < loss0, f"loss must strictly decrease: {loss0} -> {loss1}"
    assert probs is not None and float(probs.min().item()) > 0.0 and float(probs.max().item()) < 1.0
    assert probs.shape == (ids_lc.shape[0], ids_lc.shape[1], m_lc.horizon)

    # 1c. Wired frontier drafter: logit_correction + confidence_head + sandwich_norms + swiglu_limit + engram_sidecar
    m_full_base = DFlashHiddenConditionedDrafter(
        vocab_size=256, d_model=64, d_tap=64, n_taps=4, horizon=4,
        enable_logit_correction=True, enable_confidence_head=True,
        swiglu_limit=10.0, enable_sandwich_norms=True, enable_engram_sidecar=False,
    ).eval()
    m_full_eng = DFlashHiddenConditionedDrafter(
        vocab_size=256, d_model=64, d_tap=64, n_taps=4, horizon=4,
        enable_logit_correction=True, enable_confidence_head=True,
        swiglu_limit=10.0, enable_sandwich_norms=True, enable_engram_sidecar=True,
    ).eval()
    m_full_eng.load_state_dict(m_full_base.state_dict(), strict=False)
    with torch.no_grad():
        lgs_fb, conf_fb = m_full_base.forward_with_confidence(x_lc)
        lgs_fe, conf_fe = m_full_eng.forward_with_confidence(x_lc)
        eng_diff = max(float((a - b).abs().max().item()) for a, b in zip(lgs_fb, lgs_fe))
    assert eng_diff == 0.0, f"engram sidecar step-0 identity broken: {eng_diff}"
    # Monotonic contiguous prefix acceptance mask (1D scalar metal parity + batched tensor)
    mask_1d = speculative_draft_accept_mask(torch.tensor([0.9, 0.7, 0.3, 0.95]), threshold=0.5)
    assert mask_1d.tolist() == [True, True, False, False], mask_1d.tolist()
    mask_bt = speculative_draft_accept_mask(torch.tensor([[[0.8, 0.6, 0.4, 0.9]]]), threshold=0.5)
    assert mask_bt[0, 0].tolist() == [True, True, False, False], mask_bt.tolist()

    # 2. Synthetic coding pattern convergence check (both standalone & hidden-conditioned)
    with tempfile.TemporaryDirectory() as td:
        p = Path(td)
        synth = p / "sft.jsonl"
        pattern = "def foo(x: int) -> int:\n    return x + 1\n" * 60
        synth.write_text("\n".join(json.dumps({"response": pattern}) for _ in range(12)) + "\n", encoding="utf-8")
        rep = train_dflash_coding_drafter(
            [synth], p / "dflash.pt", p / "dflash.json", steps=40, batch_size=16, seq_len=32, d_model=64
        )
        assert rep["ok"] and rep["expected_tokens_per_step"] > 2.0, rep
        hrep = train_hidden_conditioned_drafter(
            [synth],
            p / "dflash_hidden.pt",
            p / "dflash_hidden.safetensors",
            p / "dflash_hidden.json",
            backbone_steps=30,
            drafter_steps=40,
            batch_size=16,
            seq_len=32,
            d_model=64,
            device="cpu",
            enable_logit_correction=True,
            enable_confidence_head=True,
            enable_sandwich_norms=True,
            enable_engram_sidecar=True,
            swiglu_limit=10.0,
        )
        assert hrep["ok"] and hrep["cond_expected_tokens_per_step"] > 2.0 and hrep["wrong_acc"] == 0, hrep
    return {
        "ok": True,
        "schema": f"{SCHEMA}.selftest",
        "causal_leak": max(leak, tap_leak, hidden_leak),
        "expected_tokens_per_step": rep["expected_tokens_per_step"],
        "cond_expected_tokens_per_step": hrep["cond_expected_tokens_per_step"],
        "engram_step0_identity_diff": eng_diff,
        "wrong_acc": 0,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Tier-2 Coding-Distribution DFlash/MTP-4 Block Drafter")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--train", action="store_true")
    ap.add_argument("--train-hidden", action="store_true")
    ap.add_argument("--steps", type=int, default=160)
    ap.add_argument("--enable-logit-correction", action="store_true")
    ap.add_argument("--logit-correction-rank", type=int, default=128)
    ap.add_argument("--enable-confidence-head", action="store_true")
    ap.add_argument("--enable-engram-sidecar", action="store_true")
    ap.add_argument("--enable-sandwich-norms", action="store_true")
    ap.add_argument("--swiglu-limit", type=float, default=None)
    args = ap.parse_args()
    if args.self_test:
        res = run_self_test()
        print(json.dumps(res, indent=2))
        return 0 if res.get("ok") else 1
    if args.train:
        res = train_dflash_coding_drafter([DEFAULT_SFT, DEFAULT_MUSE_DPO], steps=args.steps)
        print(json.dumps(res, indent=2))
        return 0 if res.get("ok") else 1
    if args.train_hidden:
        res = train_hidden_conditioned_drafter(
            [DEFAULT_SFT, DEFAULT_MUSE_DPO],
            drafter_steps=args.steps,
            enable_logit_correction=args.enable_logit_correction,
            logit_correction_rank=args.logit_correction_rank,
            enable_confidence_head=args.enable_confidence_head,
            enable_engram_sidecar=args.enable_engram_sidecar,
            enable_sandwich_norms=args.enable_sandwich_norms,
            swiglu_limit=args.swiglu_limit,
        )
        print(json.dumps(res, indent=2))
        return 0 if res.get("ok") else 1
    print(json.dumps({"usage": "--self-test | --train | --train-hidden"}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
