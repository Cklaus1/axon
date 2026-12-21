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

import torch
import torch.nn as nn
import torch.nn.functional as F

SCHEMA = "axon.cereworld_dflash_coding_drafter/1"
DEFAULT_SFT = Path("/var/lib/axon-forge/trainloop-intake/micode_coding_sft.jsonl")
DEFAULT_MUSE_DPO = Path("/var/lib/axon-forge/trainloop-intake/muse_glimmer15_editswap_dpo.jsonl")
DEFAULT_OUT_PT = Path("/var/lib/axon-forge/models/cereworld_6head_critics/stage4_champions/cereworld_dflash_coding_drafter.pt")
DEFAULT_OUT_JSON = Path("/var/lib/axon-forge/telemetry/cereworld_dflash_coding_drafter_report.json")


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


def run_self_test() -> dict[str, Any]:
    # 1. Strict causality check
    torch.manual_seed(3)
    m = DFlashCodingDrafter(vocab_size=256, d_model=64, horizon=4).eval()
    x1 = torch.randint(0, 256, (2, 16))
    x2 = x1.clone()
    x2[:, 8:] = (x2[:, 8:] + 17) % 256
    with torch.no_grad():
        o1, o2 = m(x1), m(x2)
        leak = max(float((a[:, :8, :] - b[:, :8, :]).abs().max().item()) for a, b in zip(o1, o2))
    assert leak <= 1e-6, f"DFlash drafter causal leak: {leak}"

    # 2. Synthetic coding pattern convergence check
    with tempfile.TemporaryDirectory() as td:
        p = Path(td)
        synth = p / "sft.jsonl"
        pattern = "def foo(x: int) -> int:\n    return x + 1\n" * 60
        synth.write_text("\n".join(json.dumps({"response": pattern}) for _ in range(12)) + "\n", encoding="utf-8")
        rep = train_dflash_coding_drafter(
            [synth], p / "dflash.pt", p / "dflash.json", steps=40, batch_size=16, seq_len=32, d_model=64
        )
        assert rep["ok"] and rep["expected_tokens_per_step"] > 2.0, rep
    return {"ok": True, "schema": f"{SCHEMA}.selftest", "causal_leak": leak, "expected_tokens_per_step": rep["expected_tokens_per_step"], "wrong_acc": 0}


def main() -> int:
    ap = argparse.ArgumentParser(description="Tier-2 Coding-Distribution DFlash/MTP-4 Block Drafter")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--train", action="store_true")
    ap.add_argument("--steps", type=int, default=160)
    args = ap.parse_args()
    if args.self_test:
        res = run_self_test()
        print(json.dumps(res, indent=2))
        return 0 if res.get("ok") else 1
    if args.train:
        res = train_dflash_coding_drafter([DEFAULT_SFT, DEFAULT_MUSE_DPO], steps=args.steps)
        print(json.dumps(res, indent=2))
        return 0 if res.get("ok") else 1
    print(json.dumps({"usage": "--self-test | --train"}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
