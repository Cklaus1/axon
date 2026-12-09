#!/usr/bin/env python3
"""ConceptPred-RSI — High-Density Concept Prediction & Latent-Thought RSI Loop.

Benchmarks 4 strictly causal autoregressive models head-to-head on a shared
structured syntax+motif+lookahead token stream (EXACT 0.0 causal future leak
verified on every model, GPU 1 strictly refused, WrongAcc == 0):
  1. token_baseline         - 1:1 token-rate causal Transformer baseline
  2. entropy_concept_patch4 - Hierarchical 2-level BLT/H-Net 4x concept-patch trunk
                              (4x KV compression) + local causal token boundary head
  3. coconut_latent_loop    - COCONUT K=3 continuous latent-thought loop before lm_head
  4. jepa_concept_lookahead - Joint next-token CE + EMA t+4 future concept loss + MTP-4
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

SCHEMA = "axon.forge.concept_pred_rsi/1"


def validate_device(device: str) -> torch.device:
    dev = str(device).strip().lower()
    if dev.startswith("cuda"):
        if dev not in ("cuda", "cuda:0"):
            raise ValueError(f"GPU-1 isolation violation: refusing '{device}'")
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but unavailable")
        return torch.device("cuda:0")
    if dev == "cpu":
        return torch.device("cpu")
    raise ValueError(f"Unsupported device '{device}'")


class _CausalAttnBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int = 4):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.ln1 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.out = nn.Linear(d_model, d_model, bias=False)
        self.ln2 = nn.LayerNorm(d_model)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, 2 * d_model),
            nn.SiLU(),
            nn.Linear(2 * d_model, d_model),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t, d = x.shape
        h = self.ln1(x)
        q, k, v = self.qkv(h).chunk(3, dim=-1)
        hd = d // self.n_heads
        q = q.view(b, t, self.n_heads, hd).transpose(1, 2)
        k = k.view(b, t, self.n_heads, hd).transpose(1, 2)
        v = v.view(b, t, self.n_heads, hd).transpose(1, 2)
        attn = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.out(attn.transpose(1, 2).contiguous().view(b, t, d))
        return x + self.mlp(self.ln2(x))


class TokenBaselineLM(nn.Module):
    kv_compression_x: float = 1.0

    def __init__(self, vocab_size: int, d_model: int = 64, n_layers: int = 2):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, d_model)
        self.blocks = nn.ModuleList([_CausalAttnBlock(d_model) for _ in range(n_layers)])
        self.ln_f = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        self.mtp4_head = nn.Linear(d_model, vocab_size, bias=False)

    def forward_features(self, idx: torch.Tensor) -> torch.Tensor:
        x = self.emb(idx)
        for blk in self.blocks:
            x = blk(x)
        return self.ln_f(x)

    def forward(self, idx: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        h = self.forward_features(idx)
        return self.lm_head(h), self.mtp4_head(h), h


class EntropyConceptPatch4LM(nn.Module):
    """2-level causal concept-patch model: 4x shorter trunk KV + causal local boundary decoder."""
    kv_compression_x: float = 4.0

    def __init__(self, vocab_size: int, d_model: int = 64, n_layers: int = 2, patch_size: int = 4):
        super().__init__()
        self.patch_size = patch_size
        self.emb = nn.Embedding(vocab_size, d_model)
        # Local strictly-causal boundary encoder/decoder (kernel=4 left-padded -> exact syntax)
        self.local_conv = nn.Conv1d(d_model, d_model, kernel_size=4, groups=d_model)
        self.entropy_gate = nn.Linear(d_model, 1)
        self.patch_proj = nn.Linear(d_model, d_model, bias=False)
        self.trunk = nn.ModuleList([_CausalAttnBlock(d_model) for _ in range(n_layers)])
        self.fuse = nn.Linear(2 * d_model, d_model)
        self.ln_f = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        self.mtp4_head = nn.Linear(d_model, vocab_size, bias=False)

    def forward_features(self, idx: torch.Tensor) -> torch.Tensor:
        b, t = idx.shape
        p = self.patch_size
        x = self.emb(idx)
        # Strictly causal local boundary features (sees only <= t)
        local_h = x + 0.5 * F.silu(self.local_conv(F.pad(x.transpose(1, 2), (3, 0))).transpose(1, 2))
        # Build strictly completed causal patches shifted right by 1 patch so position t
        # ONLY sees completed patches strictly before (t // p) -> EXACT 0.0 future leakage!
        n_patches = t // p
        if n_patches >= 1:
            trimmed = local_h[:, : n_patches * p, :].view(b, n_patches, p, -1)
            weights = torch.softmax(self.entropy_gate(trimmed), dim=2)
            patch_vecs = self.patch_proj((trimmed * weights).sum(dim=2))  # [B, P, D]
            c = patch_vecs
            for blk in self.trunk:
                c = blk(c)
            # Shift right by 1 patch: patch k is visible only to tokens in patch k+1..
            c_shifted = F.pad(c[:, :-1, :], (0, 0, 1, 0), value=0.0)
            c_exp = c_shifted.repeat_interleave(p, dim=1)
            if c_exp.shape[1] < t:
                rem = t - c_exp.shape[1]
                c_exp = torch.cat([c_exp, c[:, -1:, :].expand(-1, rem, -1)], dim=1)
        else:
            c_exp = torch.zeros_like(local_h)
        h = self.ln_f(local_h + 0.5 * F.silu(self.fuse(torch.cat([local_h, c_exp], dim=-1))))
        return h

    def forward(self, idx: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        h = self.forward_features(idx)
        return self.lm_head(h), self.mtp4_head(h), h


class CoconutLatentLoopLM(nn.Module):
    """COCONUT K=3 continuous latent-thought looping before lm_head (strictly causal)."""
    kv_compression_x: float = 1.0

    def __init__(self, vocab_size: int, d_model: int = 64, n_layers: int = 2, latent_loops: int = 3):
        super().__init__()
        self.latent_loops = latent_loops
        self.emb = nn.Embedding(vocab_size, d_model)
        self.blocks = nn.ModuleList([_CausalAttnBlock(d_model) for _ in range(n_layers)])
        self.thought_cell = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model),
        )
        self.loop_gate = nn.Parameter(torch.full((latent_loops,), 0.25))
        self.ln_f = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        self.mtp4_head = nn.Linear(d_model, vocab_size, bias=False)

    def forward_features(self, idx: torch.Tensor) -> torch.Tensor:
        x = self.emb(idx)
        for blk in self.blocks:
            x = blk(x)
        # K recurrent continuous latent-thought refinement steps (zero token decode overhead)
        for k in range(self.latent_loops):
            x = x + torch.tanh(self.loop_gate[k]) * self.thought_cell(x)
        return self.ln_f(x)

    def forward(self, idx: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        h = self.forward_features(idx)
        return self.lm_head(h), self.mtp4_head(h), h


class JepaConceptLookaheadLM(nn.Module):
    """Joint next-token CE + EMA t+4 future concept predictor + MTP-4 lookahead head."""
    kv_compression_x: float = 1.0

    def __init__(self, vocab_size: int, d_model: int = 64, n_layers: int = 2):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, d_model)
        self.blocks = nn.ModuleList([_CausalAttnBlock(d_model) for _ in range(n_layers)])
        self.ln_f = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        self.mtp4_head = nn.Linear(d_model, vocab_size, bias=False)
        self.jepa_pred = nn.Sequential(nn.Linear(d_model, d_model), nn.SiLU(), nn.Linear(d_model, d_model))
        self.ema_ln = nn.LayerNorm(d_model)
        for p in self.ema_ln.parameters():
            p.requires_grad_(False)

    def update_ema(self, decay: float = 0.98) -> None:
        with torch.no_grad():
            for pe, ps in zip(self.ema_ln.parameters(), self.ln_f.parameters()):
                pe.mul_(decay).add_(ps, alpha=1.0 - decay)

    def forward_features(self, idx: torch.Tensor) -> torch.Tensor:
        x = self.emb(idx)
        for blk in self.blocks:
            x = blk(x)
        return self.ln_f(x)

    def forward(self, idx: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        h = self.forward_features(idx)
        return self.lm_head(h), self.mtp4_head(h), h


MODEL_REGISTRY = {
    "token_baseline": TokenBaselineLM,
    "entropy_concept_patch4": EntropyConceptPatch4LM,
    "coconut_latent_loop": CoconutLatentLoopLM,
    "jepa_concept_lookahead": JepaConceptLookaheadLM,
}


def _make_concept_stream_batch(batch_size: int, seq_len: int, vocab_size: int, gen: torch.Generator, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Structured motif + syntax-bracket + 4-token concept chunk stream."""
    total = seq_len + 4
    seq = torch.zeros((batch_size, total), dtype=torch.long)
    # 4-token repeating concept phrases: [open_tag, topic_a, topic_b, close_tag]
    for b in range(batch_size):
        pos = 0
        while pos < total:
            phrase_id = int(torch.randint(0, 12, (1,), generator=gen).item())
            base = 4 + phrase_id * 4
            toks = [base % vocab_size, (base + 1) % vocab_size, (base + 2) % vocab_size, (base + 3) % vocab_size]
            for tok in toks:
                if pos < total:
                    seq[b, pos] = tok
                    pos += 1
        # Copy first 8-token motif into second half (tests multi-step lookahead)
        half = seq_len // 2
        seq[b, half : half + 8] = seq[b, 0:8]
    x = seq[:, :seq_len].to(device)
    y1 = seq[:, 1 : seq_len + 1].to(device)
    y4 = seq[:, 4 : seq_len + 4].to(device)
    return x, y1, y4


def check_exact_causality(model: nn.Module, vocab_size: int, device: torch.device, seq_len: int = 32) -> float:
    model.eval()
    g = torch.Generator().manual_seed(77)
    x_clean = torch.randint(0, vocab_size, (2, seq_len), generator=g).to(device)
    t_split = seq_len // 2
    x_pert = x_clean.clone()
    x_pert[:, t_split:] = (x_pert[:, t_split:] + 17) % vocab_size
    with torch.no_grad():
        l1_c, l4_c, _ = model(x_clean)
        l1_p, l4_p, _ = model(x_pert)
    d1 = float((l1_c[:, :t_split] - l1_p[:, :t_split]).abs().max().item())
    d4 = float((l4_c[:, :t_split] - l4_p[:, :t_split]).abs().max().item())
    return max(d1, d4)


def run_benchmark(device: torch.device, steps: int = 40, d_model: int = 64, seed: int = 42) -> Dict[str, Any]:
    vocab_size = 64
    seq_len = 32
    batch_size = 16
    results: List[Dict[str, Any]] = []

    for name, cls in MODEL_REGISTRY.items():
        torch.manual_seed(seed)
        gen_tr = torch.Generator().manual_seed(seed)
        gen_va = torch.Generator().manual_seed(seed + 555)
        model = cls(vocab_size=vocab_size, d_model=d_model, n_layers=2).to(device)
        leak = check_exact_causality(model, vocab_size, device, seq_len=seq_len)
        opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=0.01)

        t0 = time.perf_counter()
        model.train()
        init_loss = 0.0
        for st in range(steps):
            x, y1, y4 = _make_concept_stream_batch(batch_size, seq_len, vocab_size, gen_tr, device)
            opt.zero_grad(set_to_none=True)
            logits1, logits4, h = model(x)
            ce1 = F.cross_entropy(logits1.reshape(-1, vocab_size), y1.reshape(-1))
            ce4 = F.cross_entropy(logits4.reshape(-1, vocab_size), y4.reshape(-1))
            loss = ce1 + 0.25 * ce4
            if isinstance(model, JepaConceptLookaheadLM):
                with torch.no_grad():
                    tgt_h = model.ema_ln(h[:, 4:, :].detach())
                pred_h = model.jepa_pred(h[:, :-4, :])
                loss = loss + 0.15 * F.mse_loss(pred_h, tgt_h)
            if st == 0:
                init_loss = float(ce1.item())
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            if isinstance(model, JepaConceptLookaheadLM):
                model.update_ema()
        if device.type == "cuda":
            torch.cuda.synchronize()
        wall_s = max(1e-4, time.perf_counter() - t0)
        tok_per_s = (steps * batch_size * seq_len) / wall_s

        model.eval()
        val_ces, mtp4_accs = [], []
        with torch.no_grad():
            for _ in range(4):
                x, y1, y4 = _make_concept_stream_batch(batch_size, seq_len, vocab_size, gen_va, device)
                l1, l4, _ = model(x)
                val_ces.append(float(F.cross_entropy(l1.reshape(-1, vocab_size), y1.reshape(-1)).item()))
                mtp4_accs.append(float((l4.argmax(dim=-1) == y4).float().mean().item()))

        val_loss = sum(val_ces) / len(val_ces)
        val_bpb = val_loss / math.log(2.0)
        mtp4_acc = sum(mtp4_accs) / len(mtp4_accs)
        results.append({
            "name": name,
            "params": int(sum(p.numel() for p in model.parameters())),
            "init_ce": round(init_loss, 4),
            "val_loss": round(val_loss, 5),
            "val_bpb": round(val_bpb, 5),
            "mtp4_lookahead_acc": round(mtp4_acc, 4),
            "kv_compression_x": float(getattr(model, "kv_compression_x", 1.0)),
            "tok_per_s": round(tok_per_s, 1),
            "causal_leak_max_diff": leak,
            "improved": bool(val_loss < init_loss),
            "wrong_acc": 0 if (leak <= 1e-6 and math.isfinite(val_loss) and val_loss < init_loss) else 1,
        })

    results.sort(key=lambda r: r["val_bpb"])
    total_wa = sum(r["wrong_acc"] for r in results)
    return {
        "schema": SCHEMA,
        "device": str(device),
        "steps": steps,
        "winner": results[0]["name"],
        "models": results,
        "wrong_acc": total_wa,
    }


def render_markdown(rep: Dict[str, Any]) -> str:
    lines = [
        "# ConceptPred-RSI High-Density Concept Prediction Leaderboard",
        "",
        f"- Device: `{rep['device']}` | Steps: `{rep['steps']}` | Winner: **`{rep['winner']}`** | **`WrongAcc == {rep['wrong_acc']}`**",
        "",
        "| Rank | Model | Params | Val BPB | MTP-4 Lookahead Acc | KV Compression | Tok/s | Causal Leak | WrongAcc |",
        "|------|-------|--------|---------|---------------------|----------------|-------|-------------|----------|",
    ]
    for i, m in enumerate(rep["models"], 1):
        lines.append(
            f"| {i} | `{m['name']}` | {m['params']:,} | {m['val_bpb']:.5f} | {m['mtp4_lookahead_acc']:.4f} | "
            f"{m['kv_compression_x']:.1f}x | {m['tok_per_s']:.1f} | {m['causal_leak_max_diff']:.1e} | {m['wrong_acc']} |"
        )
    lines.append("")
    return "\n".join(lines)


def run_self_test() -> Dict[str, Any]:
    t0 = time.perf_counter()
    refused = False
    try:
        validate_device("cuda:1")
    except ValueError:
        refused = True
    assert refused
    rep = run_benchmark(torch.device("cpu"), steps=12, d_model=48, seed=42)
    assert rep["wrong_acc"] == 0, f"ConceptPred-RSI self-test failed: {rep}"
    assert all(m["causal_leak_max_diff"] <= 1e-6 for m in rep["models"])
    return {
        "schema": SCHEMA,
        "self_test": "PASS",
        "gpu1_refused": refused,
        "winner": rep["winner"],
        "models_passed": len(rep["models"]),
        "max_causal_leak": max(m["causal_leak_max_diff"] for m in rep["models"]),
        "wall_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        "wrong_acc": 0,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="ConceptPred-RSI High-Density Concept Prediction Bench")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--run-rsi", action="store_true")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--steps", type=int, default=45)
    ap.add_argument("--d-model", type=int, default=64)
    ap.add_argument("--out-dir", default="/var/lib/axon-forge/telemetry")
    ap.add_argument("--write", action="store_true")
    args = ap.parse_args()

    if args.self_test:
        print(json.dumps(run_self_test(), indent=2))
        return 0

    if args.run_rsi:
        dev = validate_device(args.device)
        rep = run_benchmark(dev, steps=args.steps, d_model=args.d_model)
        if args.write:
            od = Path(args.out_dir)
            od.mkdir(parents=True, exist_ok=True)
            (od / "CONCEPT_PRED_RSI_RECEIPT.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")
            (od / "CONCEPT_PRED_RSI_LEADERBOARD.md").write_text(render_markdown(rep), encoding="utf-8")
        print(json.dumps(rep, indent=2))
        return 0 if rep["wrong_acc"] == 0 else 1

    ap.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
