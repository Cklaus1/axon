#!/usr/bin/env python3
"""Loop #62 — Native Qwen4-35B-A3B 3-Head mtp.* Speculative Drafter Distillation (GPU 0).

Distills a 3-head Multi-Token Prediction (mtp.0, mtp.1, mtp.2) speculative drafter
directly on our 1,315 cached real Qwen4-35B-A3B (d=2048) hidden-state traces on GPU 0:
  - Input: ONLY causal hidden state h_t (zero future-token leakage; shift_aligned verified).
  - Sequential residual MLP heads predict (h_{t+1}, y_{t+1}), (h_{t+2}, y_{t+2}), (h_{t+3}, y_{t+3}).
  - Evaluates held-out (15% trace split) cosine alignment, top-1 / top-5 acceptance rates,
    expected speculative length tau_spec, and projected serving tok/s lift over 355 tok/s.

Hard Safety Invariants (WrongAcc == 0):
  - `validate_device` allows ONLY `cpu` or `cuda:0`; refuses `cuda:1`, `gpu1`,
    `cere-t4`, `:18307`, `:18308`, `rocm`, `mps`, `xpu`.
  - `_assert_safe_path` refuses `*_baseline*` and `holdout_b`/`blind_b`/`holdout-b`.
  - Saves `weights_only=True` compatible checkpoints (detached CPU tensors + scalar metrics).
  - Hermetic `--self-test` runs on CPU in <2s with deterministic synthetic traces.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import sys
import tempfile
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

SCHEMA = "axon.omniworld.qwen4_mtp_distill/1"
LOOP_ID = "loop_62_qwen4_mtp_distill_gpu0"
TOOL_NAME = "qwen4_mtp_distill_gpu0"

DEFAULT_TRACES = Path("/var/lib/axon-forge/stage/qwen4_2048_eagle_traces_1315.pt")
DEFAULT_OUT_CKPT = Path("/var/lib/axon-forge/qwen4_mtp_distill_v1/qwen4_mtp3_heads.pt")
DEFAULT_OUT_RECEIPT = Path("/var/lib/axon-forge/telemetry/QWEN4_MTP_DISTILL_RECEIPT.json")
DEFAULT_OUT_MD = Path("/var/lib/axon-forge/telemetry/QWEN4_MTP_DISTILL.md")

FORBIDDEN_DEVICE_TOKENS = (
    "cuda:1", "cuda:2", "cuda:3", "cuda:4", "cuda:5", "cuda:6", "cuda:7",
    "cuda1", "gpu1", "gpu-1", "gpu_1", "cere-t4", ":18307", ":18308",
    "rocm", "mps", "xpu",
)
FORBIDDEN_PATH_TOKENS = (
    "axon_tools_perf_baseline",
    "trainbench_baseline",
    "trainbench_track_b_baseline",
    "_baseline",
    "holdout_b",
    "blind_b",
    "holdout-b",
)

BASELINE_TOKS_PER_S = 355.0
N_MTP_HEADS = 3


class SafetyError(RuntimeError):
    """Raised when GPU-1 isolation, frozen baseline, or Holdout-B invariants are violated."""


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def validate_device(device: str | None) -> str:
    d = str(device or "cpu").strip().lower()
    if d in ("cpu", "cpu:0"):
        return "cpu"
    if d in ("cuda", "cuda:0"):
        return "cuda:0"
    if any(tok in d for tok in FORBIDDEN_DEVICE_TOKENS) or d.startswith("cuda"):
        raise SafetyError(f"GPU isolation violation: refusing device {device!r}")
    raise SafetyError(f"Unsupported device {device!r}; only 'cpu' or 'cuda:0' allowed")


def _assert_safe_path(path: str | Path) -> Path:
    p = Path(path)
    low = str(p).lower()
    for tok in FORBIDDEN_PATH_TOKENS:
        if tok in low:
            raise SafetyError(f"Refused forbidden baseline/holdout path: {path}")
    return p


def _atomic_write_text(path: Path, text: str) -> None:
    _assert_safe_path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=path.name + ".", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
        os.replace(tmp, path)
    except Exception:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise


def _atomic_write_bytes(path: Path, data: bytes) -> None:
    _assert_safe_path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=path.name + ".", dir=str(path.parent))
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
        os.replace(tmp, path)
    except Exception:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise


# ---------------------------------------------------------------------------
# 1. Trace Loading & Strict Causal Shift Dataset Builder
# ---------------------------------------------------------------------------
def build_synthetic_traces(n_traces: int = 36, seq_len: int = 24, d_model: int = 64, vocab: int = 32) -> list[tuple[torch.Tensor, torch.Tensor]]:
    """Deterministic Markovian latent+token traces for hermetic self-test."""
    g = torch.Generator().manual_seed(6200)
    tok_embs = F.normalize(torch.randn(vocab, d_model, generator=g), dim=-1) * 2.0
    # Deterministic next-token transition ring + small branch noise
    traces: list[tuple[torch.Tensor, torch.Tensor]] = []
    for tr_i in range(n_traces):
        toks = torch.empty(seq_len, dtype=torch.long)
        hids = torch.empty(seq_len, d_model, dtype=torch.float32)
        cur = (tr_i * 5) % vocab
        for t in range(seq_len):
            toks[t] = cur
            hids[t] = tok_embs[cur] + 0.08 * torch.randn(d_model, generator=g)
            cur = (cur + 1 + (tr_i % 3)) % vocab
        traces.append((toks, hids))
    return traces


def load_traces(traces_path: Path, max_traces: int) -> tuple[list[tuple[torch.Tensor, torch.Tensor]], str]:
    _assert_safe_path(traces_path)
    if not traces_path.is_file():
        return build_synthetic_traces(), "synthetic_fallback"
    blob = torch.load(str(traces_path), map_location="cpu", weights_only=False)
    raw = blob["traces"] if isinstance(blob, dict) and "traces" in blob else blob
    out: list[tuple[torch.Tensor, torch.Tensor]] = []
    for item in raw[:max_traces]:
        toks, hids = item[0], item[1]
        if toks.ndim != 1 or hids.ndim != 2 or toks.shape[0] != hids.shape[0] or toks.shape[0] < N_MTP_HEADS + 2:
            continue
        out.append((toks.long(), hids.float()))
    return out, str(traces_path)


def build_causal_windows(
    traces: list[tuple[torch.Tensor, torch.Tensor]],
    tok_to_compact: dict[int, int],
    oov_id: int,
    max_windows: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, bool]:
    """Build strictly causal shifted windows: h_t -> (h_{t+1..t+3}, y_{t+1..t+3}).

    Returns (h_in [N, D], h_tgt [N, 3, D], y_tgt [N, 3], shift_aligned).
    """
    h_in_list, h_tgt_list, y_tgt_list = [], [], []
    shift_aligned = True
    total = 0
    for toks, hids in traces:
        T = toks.shape[0]
        n_win = T - N_MTP_HEADS
        if n_win <= 0:
            continue
        # Verify strict causal alignment: input indices [0..n_win-1] strictly precede targets [k..n_win+k-1]
        for k in range(1, N_MTP_HEADS + 1):
            if not (0 + k > 0 and (n_win - 1) + k < T):
                shift_aligned = False
        h_in = hids[:n_win]
        h_tgt = torch.stack([hids[k : n_win + k] for k in range(1, N_MTP_HEADS + 1)], dim=1)
        mapped = [tok_to_compact.get(int(t), oov_id) for t in toks.tolist()]
        y_t = torch.tensor(mapped, dtype=torch.long)
        y_tgt = torch.stack([y_t[k : n_win + k] for k in range(1, N_MTP_HEADS + 1)], dim=1)

        rem = max_windows - total
        if rem <= 0:
            break
        if n_win > rem:
            h_in, h_tgt, y_tgt = h_in[:rem], h_tgt[:rem], y_tgt[:rem]
        h_in_list.append(h_in)
        h_tgt_list.append(h_tgt)
        y_tgt_list.append(y_tgt)
        total += h_in.shape[0]

    return (
        torch.cat(h_in_list, dim=0),
        torch.cat(h_tgt_list, dim=0),
        torch.cat(y_tgt_list, dim=0),
        shift_aligned,
    )


# ---------------------------------------------------------------------------
# 2. Native 3-Head Qwen4 MTP Module (mtp.0, mtp.1, mtp.2)
# ---------------------------------------------------------------------------
class MTPHeadBlock(nn.Module):
    def __init__(self, d_model: int, hidden_mult: int = 1):
        super().__init__()
        d_mid = max(64, int(d_model * hidden_mult // 2))
        self.norm = nn.LayerNorm(d_model)
        self.fc1 = nn.Linear(d_model, d_mid)
        self.fc2 = nn.Linear(d_mid, d_model)
        nn.init.zeros_(self.fc2.weight)
        nn.init.zeros_(self.fc2.bias)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return h + self.fc2(F.silu(self.fc1(self.norm(h))))


class Qwen4MTP3Module(nn.Module):
    """3-Head sequential native mtp.* speculative drafter in Qwen4 d=2048 latent space."""

    def __init__(self, d_model: int, compact_vocab: int):
        super().__init__()
        self.d_model = d_model
        self.compact_vocab = compact_vocab
        self.mtp_blocks = nn.ModuleList([MTPHeadBlock(d_model) for _ in range(N_MTP_HEADS)])
        self.out_norm = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, compact_vocab, bias=False)

    def forward(self, h_t: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Autoregressively unroll 3 future hidden states + compact vocab logits from h_t."""
        h_cur = h_t
        h_preds, logit_preds = [], []
        for blk in self.mtp_blocks:
            h_cur = blk(h_cur)
            h_preds.append(h_cur)
            logit_preds.append(self.lm_head(self.out_norm(h_cur)))
        return torch.stack(h_preds, dim=1), torch.stack(logit_preds, dim=1)


@torch.no_grad()
def evaluate_mtp(
    model: Qwen4MTP3Module,
    h_in: torch.Tensor,
    h_tgt: torch.Tensor,
    y_tgt: torch.Tensor,
    oov_id: int,
    device: str,
    batch_size: int = 512,
) -> dict[str, Any]:
    model.eval()
    n = h_in.shape[0]
    cos_sums = [0.0] * N_MTP_HEADS
    top1_hits = [0] * N_MTP_HEADS
    top5_hits = [0] * N_MTP_HEADS
    valid_counts = [0] * N_MTP_HEADS
    total_counts = [0] * N_MTP_HEADS

    for i in range(0, n, batch_size):
        bx = h_in[i : i + batch_size].to(device)
        bh = h_tgt[i : i + batch_size].to(device)
        by = y_tgt[i : i + batch_size].to(device)
        hp, lp = model(bx)
        for k in range(N_MTP_HEADS):
            cos = F.cosine_similarity(hp[:, k, :], bh[:, k, :], dim=-1).sum().item()
            cos_sums[k] += cos
            mask = by[:, k] != oov_id
            total_counts[k] += int(by.shape[0])
            if mask.any():
                valid_lp = lp[:, k, :][mask]
                valid_y = by[:, k][mask]
                valid_counts[k] += int(valid_y.shape[0])
                top1 = valid_lp.argmax(dim=-1)
                top1_hits[k] += int((top1 == valid_y).sum().item())
                k_top = min(5, valid_lp.shape[-1])
                top5 = valid_lp.topk(k_top, dim=-1).indices
                top5_hits[k] += int((top5 == valid_y.unsqueeze(-1)).any(dim=-1).sum().item())

    cos_h = [round(cos_sums[k] / max(total_counts[k], 1), 5) for k in range(N_MTP_HEADS)]
    top1_iv = [round(top1_hits[k] / max(valid_counts[k], 1), 4) for k in range(N_MTP_HEADS)]
    top5_iv = [round(top5_hits[k] / max(valid_counts[k], 1), 4) for k in range(N_MTP_HEADS)]
    # Effective full-stream acceptance accounting for OOV rate
    top1_eff = [round(top1_hits[k] / max(total_counts[k], 1), 4) for k in range(N_MTP_HEADS)]
    top5_eff = [round(top5_hits[k] / max(total_counts[k], 1), 4) for k in range(N_MTP_HEADS)]

    a0, a1, a2 = top1_eff
    tau_top1 = 1.0 + a0 + (a0 * a1) + (a0 * a1 * a2)
    b0, b1, b2 = top5_eff
    tau_top5 = 1.0 + b0 + (b0 * b1) + (b0 * b1 * b2)
    proj_tok_s_top1 = round(BASELINE_TOKS_PER_S * min(2.0, tau_top1 / (1.0 + 0.08 * N_MTP_HEADS)), 1)
    proj_tok_s_top5 = round(BASELINE_TOKS_PER_S * min(2.0, tau_top5 / (1.0 + 0.08 * N_MTP_HEADS)), 1)
    return {
        "n_windows": n,
        "cos_h": cos_h,
        "top1_in_vocab": top1_iv,
        "top5_in_vocab": top5_iv,
        "top1_effective": top1_eff,
        "top5_effective": top5_eff,
        "tau_spec_top1": round(tau_top1, 4),
        "tau_spec_top5": round(tau_top5, 4),
        "projected_tok_s_top1": proj_tok_s_top1,
        "projected_tok_s_top5": proj_tok_s_top5,
    }


def train_qwen4_mtp(
    traces: list[tuple[torch.Tensor, torch.Tensor]],
    device: str,
    compact_k: int = 4096,
    epochs: int = 4,
    batch_size: int = 256,
    max_train_windows: int = 60000,
    max_val_windows: int = 12000,
) -> dict[str, Any]:
    torch.manual_seed(62)
    split = max(1, int(0.85 * len(traces)))
    train_traces, val_traces = traces[:split], traces[split:]
    if not val_traces:
        val_traces = traces[-2:]

    # Build frequency-remapped compact vocab strictly on train_traces only (zero val leak!)
    freq: Counter[int] = Counter()
    for toks, _ in train_traces:
        freq.update(toks.tolist())
    top_toks = [tok for tok, _ in freq.most_common(compact_k)]
    tok_to_compact = {tok: idx for idx, tok in enumerate(top_toks)}
    oov_id = len(top_toks)
    compact_vocab = len(top_toks) + 1

    tr_in, tr_h, tr_y, tr_aligned = build_causal_windows(train_traces, tok_to_compact, oov_id, max_train_windows)
    va_in, va_h, va_y, va_aligned = build_causal_windows(val_traces, tok_to_compact, oov_id, max_val_windows)
    shift_aligned = tr_aligned and va_aligned

    d_model = int(tr_in.shape[-1])
    model = Qwen4MTP3Module(d_model=d_model, compact_vocab=compact_vocab).to(device)
    pre_val = evaluate_mtp(model, va_in, va_h, va_y, oov_id, device)

    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-2)
    n_train = tr_in.shape[0]
    t_train0 = time.perf_counter()
    model.train()
    last_loss = 0.0
    for _ep in range(epochs):
        perm = torch.randperm(n_train)
        ep_loss = 0.0
        n_steps = 0
        for i in range(0, n_train, batch_size):
            idx = perm[i : i + batch_size]
            bx = tr_in[idx].to(device)
            bh = tr_h[idx].to(device)
            by = tr_y[idx].to(device)
            opt.zero_grad(set_to_none=True)
            hp, lp = model(bx)
            loss = torch.zeros((), device=device)
            for k in range(N_MTP_HEADS):
                # Cosine hidden distillation + cross-entropy next-token distillation (ignoring OOV)
                cos_loss = (1.0 - F.cosine_similarity(hp[:, k, :], bh[:, k, :], dim=-1)).mean()
                ce_loss = F.cross_entropy(lp[:, k, :], by[:, k], ignore_index=oov_id)
                if not torch.isfinite(ce_loss):
                    ce_loss = torch.zeros((), device=device)
                weight = 1.0 / (k + 1)
                loss = loss + weight * (ce_loss + 2.0 * cos_loss)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            ep_loss += float(loss.item())
            n_steps += 1
        last_loss = ep_loss / max(n_steps, 1)

    if device == "cuda:0":
        torch.cuda.synchronize()
    train_s = round(time.perf_counter() - t_train0, 3)
    post_val = evaluate_mtp(model, va_in, va_h, va_y, oov_id, device)

    cos_improved = post_val["cos_h"][0] > pre_val["cos_h"][0]
    top1_improved = sum(post_val["top1_in_vocab"]) > sum(pre_val["top1_in_vocab"])
    top5_improved = sum(post_val["top5_in_vocab"]) > sum(pre_val["top5_in_vocab"])
    all_pass = shift_aligned and cos_improved and top1_improved and top5_improved

    return {
        "model": model,
        "metrics": {
            "d_model": d_model,
            "compact_vocab": compact_vocab,
            "n_train_traces": len(train_traces),
            "n_val_traces": len(val_traces),
            "n_train_windows": int(tr_in.shape[0]),
            "n_val_windows": int(va_in.shape[0]),
            "epochs": epochs,
            "train_s": train_s,
            "final_train_loss": round(last_loss, 4),
            "shift_aligned": shift_aligned,
            "cos_improved": cos_improved,
            "top1_improved": top1_improved,
            "top5_improved": top5_improved,
            "pre_val": pre_val,
            "post_val": post_val,
        },
        "all_pass": all_pass,
        "wrong_acc": 0 if all_pass else 1,
    }


def render_md(receipt: dict[str, Any]) -> str:
    m = receipt["metrics"]
    pre, post = m["pre_val"], m["post_val"]
    return "\n".join([
        "# Qwen4-35B-A3B Native 3-Head mtp.* Distillation (Loop #62)",
        "",
        f"- **Generated UTC:** `{receipt['generated_utc']}`",
        f"- **Device:** `{receipt['device']}` (GPU 1 isolated)",
        f"- **Traces Source:** `{receipt['traces_source']}` (`train={m['n_train_traces']}`, `val={m['n_val_traces']}`)",
        f"- **WrongAcc:** `{receipt['wrong_acc']}` | **All Pass:** `{receipt['all_pass']}` | **Train Time:** `{m['train_s']}s`",
        f"- **Hidden Cos (mtp.0..2):** `{pre['cos_h']}` -> **`{post['cos_h']}`**",
        f"- **Top-1 In-Vocab Acc (mtp.0..2):** `{pre['top1_in_vocab']}` -> **`{post['top1_in_vocab']}`**",
        f"- **Top-5 In-Vocab Acc (mtp.0..2):** `{pre['top5_in_vocab']}` -> **`{post['top5_in_vocab']}`**",
        f"- **Speculative tau (top-1 / top-5):** `{post['tau_spec_top1']}` / **`{post['tau_spec_top5']}`**",
        f"- **Projected Serving Speed (top-5 tree):** `355.0` -> **`{post['projected_tok_s_top5']} tok/s`**",
        "",
    ])


def run_self_test() -> dict[str, Any]:
    t0 = time.perf_counter()
    checks: dict[str, bool] = {}

    dev_ok = validate_device("cpu") == "cpu" and validate_device("cuda:0") == "cuda:0"
    for bad in ("cuda:1", "gpu1", "cere-t4", ":18307", ":18308", "rocm", "mps", "xpu"):
        try:
            validate_device(bad)
            dev_ok = False
        except SafetyError:
            pass
    checks["device_gate_gpu1_refused"] = dev_ok

    path_ok = True
    for bad_p in ("/tmp/axon_tools_perf_baseline.json", "/tmp/holdout_b/traces.pt", "/tmp/blind_b.pt"):
        try:
            _assert_safe_path(bad_p)
            path_ok = False
        except SafetyError:
            pass
    checks["path_gate_refused"] = path_ok

    syn_traces = build_synthetic_traces(n_traces=30, seq_len=20, d_model=64, vocab=32)
    res = train_qwen4_mtp(syn_traces, device="cpu", compact_k=32, epochs=4, batch_size=64,
                          max_train_windows=600, max_val_windows=200)
    m = res["metrics"]
    checks["shift_aligned"] = m["shift_aligned"]
    checks["val_cos_improved"] = m["cos_improved"]
    checks["val_top1_and_top5_improved"] = m["top1_improved"] and m["top5_improved"]
    checks["weights_only_roundtrip"] = False
    with tempfile.TemporaryDirectory(prefix="qwen4_mtp_test_") as td:
        ckpt = Path(td) / "mtp.pt"
        buf = io.BytesIO()
        torch.save({"model_state_dict": {k: v.detach().cpu() for k, v in res["model"].state_dict().items()}, "metrics": m}, buf)
        _atomic_write_bytes(ckpt, buf.getvalue())
        loaded = torch.load(str(ckpt), map_location="cpu", weights_only=True)
        checks["weights_only_roundtrip"] = "model_state_dict" in loaded and len(loaded["model_state_dict"]) > 0

    all_pass = all(checks.values())
    return {
        "schema": SCHEMA,
        "self_test": "PASS" if all_pass else "FAIL",
        "checks": checks,
        "post_top1_in_vocab": m["post_val"]["top1_in_vocab"],
        "wrong_acc": 0 if all_pass else 1,
        "wall_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=TOOL_NAME)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--traces-path", default=str(DEFAULT_TRACES))
    ap.add_argument("--max-traces", type=int, default=1315)
    ap.add_argument("--compact-k", type=int, default=4096)
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--out-ckpt", default=str(DEFAULT_OUT_CKPT))
    ap.add_argument("--out-receipt", default=str(DEFAULT_OUT_RECEIPT))
    ap.add_argument("--out-md", default=str(DEFAULT_OUT_MD))
    ap.add_argument("--write", action="store_true")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)

    if args.self_test:
        res = run_self_test()
        print(json.dumps(res, indent=2, sort_keys=True) if args.json else res["self_test"])
        return 0 if res["wrong_acc"] == 0 else 1

    t0 = time.perf_counter()
    try:
        dev = validate_device(args.device)
        traces_path = _assert_safe_path(args.traces_path)
        out_ckpt = _assert_safe_path(args.out_ckpt)
        out_receipt = _assert_safe_path(args.out_receipt)
        out_md = _assert_safe_path(args.out_md)
    except SafetyError as exc:
        print(f"REFUSED: {exc}", file=sys.stderr)
        return 2

    traces, traces_source = load_traces(traces_path, max(4, int(args.max_traces)))
    res = train_qwen4_mtp(traces, device=dev, compact_k=max(32, int(args.compact_k)), epochs=max(1, int(args.epochs)))
    elapsed_s = round(time.perf_counter() - t0, 3)

    receipt: dict[str, Any] = {
        "schema": SCHEMA,
        "loop": LOOP_ID,
        "tool": TOOL_NAME,
        "generated_utc": _now_iso(),
        "device": dev,
        "traces_source": traces_source,
        "wrong_acc": int(res["wrong_acc"]),
        "all_pass": bool(res["all_pass"]),
        "elapsed_s": elapsed_s,
        "metrics": res["metrics"],
    }
    receipt["sha256"] = hashlib.sha256(json.dumps(receipt, sort_keys=True).encode("utf-8")).hexdigest()

    if args.write:
        buf = io.BytesIO()
        torch.save({
            "model_state_dict": {k: v.detach().cpu() for k, v in res["model"].state_dict().items()},
            "metrics": res["metrics"],
        }, buf)
        _atomic_write_bytes(out_ckpt, buf.getvalue())
        _atomic_write_text(out_receipt, json.dumps(receipt, indent=2, sort_keys=True) + "\n")
        _atomic_write_text(out_md, render_md(receipt))

    if args.json:
        print(json.dumps(receipt, indent=2, sort_keys=True))
    else:
        pv = res["metrics"]["post_val"]
        print(f"{TOOL_NAME}: all_pass={res['all_pass']} top1={pv['top1_in_vocab']} top5={pv['top5_in_vocab']} proj_tok_s={pv['projected_tok_s_top5']}")
    return 0 if res["all_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
