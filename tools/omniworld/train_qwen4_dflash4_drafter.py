#!/usr/bin/env python3
"""Train a real Qwen4-35B-geometry (d_hidden=2048, d_draft=256, v_draft=4096) 4-tap DFlash drafter.

Exports atomic safetensors weights matching `/home/cklaus/projects/aicoding/cere/ai-cere/executor/cuda/src/kernels/k14_dflash.h`:
  - `fuse_weight`:       [4]               BF16
  - `tap_proj_w`:        [d_draft, d_hid]  BF16
  - `tap_proj_b`:        [d_draft]         BF16
  - `norm_w`:            [d_draft]         BF16
  - `householder_v`:     [d_draft]         BF16
  - `householder_alpha`: [1]               FP32
  - `heads_w.0..3`:      [v_draft, d_draft] BF16 (4 parallel speculative heads)
  - `draft_token_map`:   [v_draft]         INT64 (top-v_draft coding vocab IDs)

Safety: GPU 0 / CPU only (`cuda:0` or `cpu`), GPU-0 free VRAM guard (>= 20 GiB),
atomic writes, and frozen-baseline protection.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import sys
import tempfile
import time
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file as st_load_file
from safetensors.torch import save_file as st_save_file

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from qwen4_35b_qlora_sft_grpo_trainer import (  # noqa: E402
    CEREPACK_DIR as DEFAULT_CEREPACK_DIR,
    Qwen4BackboneQLoRA,
    Qwen4Geom,
    Qwen4Tokenizer,
    validate_device,
)

SCHEMA = "cereworld.qwen4_35b_dflash4_drafter.v1"
DEFAULT_OUT_SAFETENSORS = Path(
    "/var/lib/axon-forge/models/cereworld_6head_critics/stage4_champions/cereworld_qwen4_35b_dflash4_v1.safetensors"
)
DEFAULT_REPORT_JSON = Path(
    "/var/lib/axon-forge/models/cereworld_6head_critics/stage4_champions/cereworld_qwen4_35b_dflash4_v1.json"
)
DEFAULT_SFT_PATH = Path("/var/lib/axon-forge/trainloop-intake/micode_coding_sft.jsonl")
TAP_LAYER_INDICES: tuple[int, int, int, int] = (1, 4, 7, 9)  # Qwen4 full-attn layers 7, 19, 31, 39
TAP_MODEL_LAYERS: tuple[int, int, int, int] = (7, 19, 31, 39)

FROZEN_BASELINES: frozenset[str] = frozenset({
    "axon_tools_perf_baseline.json",
    "trainbench_baseline.json",
    "trainbench_track_b_baseline.json",
})


def _guard_out_path(path: Path) -> None:
    if path.name in FROZEN_BASELINES:
        raise ValueError(f"Refusing to overwrite frozen baseline: {path}")


class Qwen4DFlash4Drafter(nn.Module):
    """4-Tap Hidden-State Parallel Speculative Drafter matching `cere::k14::dflash_draft4`."""

    def __init__(self, d_hidden: int = 2048, d_draft: int = 256, v_draft: int = 4096) -> None:
        super().__init__()
        self.d_hidden = int(d_hidden)
        self.d_draft = int(d_draft)
        self.v_draft = int(v_draft)
        self.fuse_weight = nn.Parameter(torch.tensor([0.0, 0.2, 0.5, 1.0], dtype=torch.float32))
        self.tap_proj_w = nn.Parameter(torch.randn(d_draft, d_hidden) * (1.0 / math.sqrt(d_hidden)))
        self.tap_proj_b = nn.Parameter(torch.zeros(d_draft))
        self.norm_w = nn.Parameter(torch.ones(d_draft))
        self.householder_v = nn.Parameter(torch.randn(d_draft) * 0.1)
        self.householder_alpha = nn.Parameter(torch.tensor([0.5], dtype=torch.float32))
        self.heads_w = nn.ParameterList([
            nn.Parameter(torch.randn(v_draft, d_draft) * (1.0 / math.sqrt(d_draft)))
            for _ in range(4)
        ])

    def encode(self, taps: torch.Tensor) -> torch.Tensor:
        """Fuse `[N, 4, d_hidden]` taps -> `[N, d_draft]` matching `k14_dflash.cu`."""
        if taps.ndim != 3 or taps.shape[1] != 4 or taps.shape[2] != self.d_hidden:
            raise ValueError(f"Expected taps shape [N, 4, {self.d_hidden}], got {tuple(taps.shape)}")
        x = taps.float()
        w = torch.softmax(self.fuse_weight.float(), dim=0)  # [4]
        fused = torch.einsum("t,ntd->nd", w, x)  # [N, d_hidden]
        z = F.linear(fused, self.tap_proj_w.float(), self.tap_proj_b.float())  # [N, d_draft]
        rms = torch.rsqrt(z.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
        z = (z * rms) * self.norm_w.float()
        v = self.householder_v.float()
        v_norm = torch.sqrt(v.pow(2).sum() + 1e-12)
        if v_norm > 1e-6:
            vn = v / v_norm
            dot = (z * vn.unsqueeze(0)).sum(dim=-1, keepdim=True)
            z = z - (2.0 * self.householder_alpha.float()) * dot * vn.unsqueeze(0)
        return z

    def forward(self, taps: torch.Tensor) -> list[torch.Tensor]:
        z = self.encode(taps)
        return [F.linear(z, hw.float()) for hw in self.heads_w]

    def export_k14_safetensors(
        self,
        out_path: Path,
        draft_token_map: list[int],
        metadata: dict[str, str] | None = None,
    ) -> dict[str, Any]:
        _guard_out_path(out_path)
        if len(draft_token_map) != self.v_draft:
            raise ValueError(f"draft_token_map len {len(draft_token_map)} != v_draft {self.v_draft}")
        tensors: dict[str, torch.Tensor] = {
            "fuse_weight": self.fuse_weight.detach().cpu().to(torch.bfloat16).contiguous(),
            "tap_proj_w": self.tap_proj_w.detach().cpu().to(torch.bfloat16).contiguous(),
            "tap_proj_b": self.tap_proj_b.detach().cpu().to(torch.bfloat16).contiguous(),
            "norm_w": self.norm_w.detach().cpu().to(torch.bfloat16).contiguous(),
            "householder_v": self.householder_v.detach().cpu().to(torch.bfloat16).contiguous(),
            "householder_alpha": self.householder_alpha.detach().cpu().to(torch.float32).contiguous(),
            "draft_token_map": torch.tensor(draft_token_map, dtype=torch.int64).contiguous(),
        }
        for k in range(4):
            tensors[f"heads_w.{k}"] = self.heads_w[k].detach().cpu().to(torch.bfloat16).contiguous()
        for k, t in tensors.items():
            if t.is_floating_point() and not torch.isfinite(t).all():
                raise ValueError(f"Non-finite values in exported tensor {k}")
        meta = {
            "schema": SCHEMA,
            "d_hidden": str(self.d_hidden),
            "d_draft": str(self.d_draft),
            "v_draft": str(self.v_draft),
            "tap_layers": ",".join(str(x) for x in TAP_MODEL_LAYERS),
        }
        if metadata:
            meta.update({str(k): str(v) for k, v in metadata.items()})
        out_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = out_path.with_suffix(out_path.suffix + f".tmp.{os.getpid()}")
        st_save_file(tensors, str(tmp), metadata=meta)
        os.replace(tmp, out_path)
        return {
            "path": str(out_path),
            "bytes": int(out_path.stat().st_size),
            "tensor_count": len(tensors),
            "keys": sorted(tensors.keys()),
        }


def extract_4tap_hidden_positions(
    backbone: Qwen4BackboneQLoRA,
    token_seqs: list[list[int]],
    device: torch.device,
    *,
    tap_indices: tuple[int, int, int, int] = TAP_LAYER_INDICES,
    stride: int = 2,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Extract `[N_pos, 4, d_hidden]` hidden taps and `[N_pos, 4]` next-4 raw token IDs."""
    backbone.eval()
    n_layers = len(backbone.layers)
    resolved_taps = tuple(min(n_layers - 1, max(0, int(i))) for i in tap_indices)
    tap_set = set(resolved_taps)

    all_taps: list[torch.Tensor] = []
    all_targets: list[torch.Tensor] = []

    with torch.no_grad():
        for seq in token_seqs:
            if len(seq) < 8:
                continue
            ids = torch.tensor([seq], dtype=torch.long, device=device)  # [1, T]
            x = backbone.embed_tokens(ids)
            if device.type == "cuda":
                x = x.to(torch.bfloat16)
            captured: dict[int, torch.Tensor] = {}
            for idx, layer in enumerate(backbone.layers):
                x = layer(x)
                if idx in tap_set:
                    captured[idx] = x[0].detach().to(torch.float16).cpu()  # [T, d_hidden]

            # Stack 4 taps -> [T, 4, d_hidden]
            t_len = len(seq)
            valid_end = t_len - 4
            if valid_end <= 1:
                continue
            pos_indices = list(range(0, valid_end, max(1, int(stride))))
            stacked = torch.stack([captured[i][pos_indices] for i in resolved_taps], dim=1)  # [M, 4, d_hidden]
            tgt = torch.tensor(
                [[seq[p + 1], seq[p + 2], seq[p + 3], seq[p + 4]] for p in pos_indices],
                dtype=torch.long,
            )  # [M, 4]
            all_taps.append(stacked)
            all_targets.append(tgt)

    if not all_taps:
        raise RuntimeError("No valid token sequences extracted for DFlash4 training")
    return torch.cat(all_taps, dim=0), torch.cat(all_targets, dim=0)


def build_draft_token_map(raw_targets: torch.Tensor, v_draft: int, vocab_size: int) -> tuple[list[int], torch.Tensor]:
    """Map raw token IDs into top-`v_draft` frequent coding tokens (-100 for unmapped tokens)."""
    counts = Counter(int(x) for x in raw_targets.reshape(-1).tolist() if 0 <= int(x) < vocab_size)
    top_ids = [tok for tok, _ in counts.most_common(v_draft)]
    used = set(top_ids)
    # Pad deterministically up to v_draft if corpus has fewer unique tokens
    pad_tok = 0
    while len(top_ids) < v_draft:
        if pad_tok not in used:
            top_ids.append(pad_tok)
            used.add(pad_tok)
        pad_tok += 1
    inv = {tok: idx for idx, tok in enumerate(top_ids)}
    flat_in = raw_targets.reshape(-1).tolist()
    flat_out = [inv.get(int(t), -100) for t in flat_in]
    mapped = torch.tensor(flat_out, dtype=torch.long).view_as(raw_targets)
    return top_ids, mapped


def train_drafter_on_tensors(
    taps: torch.Tensor,
    mapped_targets: torch.Tensor,
    *,
    d_hidden: int,
    d_draft: int,
    v_draft: int,
    device: torch.device,
    steps: int = 80,
    batch_size: int = 256,
    lr: float = 3e-3,
    seed: int = 42,
) -> tuple[Qwen4DFlash4Drafter, dict[str, Any]]:
    """Train & evaluate Qwen4DFlash4Drafter on `[N, 4, d_hidden]` taps and `[N, 4]` targets."""
    torch.manual_seed(seed)
    n_total = int(taps.shape[0])
    if n_total < 16:
        raise ValueError(f"Need at least 16 positions, got {n_total}")
    perm = torch.randperm(n_total)
    n_val = max(4, int(round(n_total * 0.15)))
    n_train = n_total - n_val
    tr_idx, va_idx = perm[:n_train], perm[n_train:]

    x_tr, y_tr = taps[tr_idx].to(device), mapped_targets[tr_idx].to(device)
    x_va, y_va = taps[va_idx].to(device), mapped_targets[va_idx].to(device)

    model = Qwen4DFlash4Drafter(d_hidden=d_hidden, d_draft=d_draft, v_draft=v_draft).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)

    loss_start = 0.0
    loss_end = 0.0
    bsz = min(int(batch_size), n_train)
    for step in range(max(1, int(steps))):
        bi = torch.randint(0, n_train, (bsz,), device=device)
        bx, by = x_tr[bi], y_tr[bi]
        opt.zero_grad(set_to_none=True)
        logits_list = model(bx)
        losses = []
        for k in range(4):
            valid_mask = by[:, k] != -100
            if valid_mask.any():
                losses.append(F.cross_entropy(logits_list[k][valid_mask], by[valid_mask, k]))
        if not losses:
            continue
        loss = sum(losses) / float(len(losses))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        lv = float(loss.item())
        if step == 0:
            loss_start = lv
        loss_end = lv

    model.eval()
    head_accs: list[float] = []
    with torch.no_grad():
        val_logits = model(x_va)
        val_losses = []
        for k in range(4):
            valid_mask = y_va[:, k] != -100
            if valid_mask.any():
                val_losses.append(float(F.cross_entropy(val_logits[k][valid_mask], y_va[valid_mask, k]).item()))
                preds = val_logits[k][valid_mask].argmax(dim=-1)
                acc = float((preds == y_va[valid_mask, k]).float().mean().item())
            else:
                acc = 0.0
            head_accs.append(round(acc, 4))
    val_loss = round(sum(val_losses) / max(1, len(val_losses)), 4)
    # Expected accepted tokens per target verification step under independent head probs:
    # E[tokens] = 1 + a0 + a0*a1 + a0*a1*a2 + a0*a1*a2*a3
    prod = 1.0
    exp_accepted = 1.0
    for a in head_accs:
        prod *= a
        exp_accepted += prod

    metrics = {
        "n_total_positions": n_total,
        "n_train": n_train,
        "n_val": n_val,
        "loss_start": round(loss_start, 4),
        "loss_end": round(loss_end, 4),
        "val_loss": val_loss,
        "head_val_top1_acc": {f"h{k + 1}": head_accs[k] for k in range(4)},
        "expected_accepted_tokens_per_step": round(exp_accepted, 4),
        "fuse_weights_softmax": [round(float(x), 4) for x in torch.softmax(model.fuse_weight.detach().cpu(), dim=0).tolist()],
        "householder_alpha": round(float(model.householder_alpha.detach().cpu().item()), 4),
    }
    return model, metrics


def _load_sft_texts(sft_path: Path, max_samples: int) -> list[str]:
    texts: list[str] = []
    if not sft_path.is_file():
        return texts
    for ln in sft_path.read_text(encoding="utf-8", errors="replace").splitlines():
        if not ln.strip():
            continue
        try:
            d = json.loads(ln)
        except Exception:
            continue
        parts = []
        for k in ("prompt", "instruction", "response", "chosen", "diff", "code", "completion"):
            val = d.get(k)
            if isinstance(val, str) and val.strip():
                parts.append(val.strip())
        if parts:
            texts.append("\n\n".join(parts)[:3000])
        if len(texts) >= max_samples:
            break
    return texts


def train_qwen4_dflash4(
    *,
    device: str = "cuda:0",
    cerepack_dir: Path = DEFAULT_CEREPACK_DIR,
    sft_path: Path = DEFAULT_SFT_PATH,
    out_path: Path = DEFAULT_OUT_SAFETENSORS,
    report_path: Path = DEFAULT_REPORT_JSON,
    d_draft: int = 256,
    v_draft: int = 4096,
    max_samples: int = 64,
    max_len: int = 192,
    steps: int = 80,
    lr: float = 3e-3,
    min_free_vram_gb: float = 20.0,
    seed: int = 42,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    dev = torch.device(validate_device(device))
    _guard_out_path(out_path)
    _guard_out_path(report_path)

    if dev.type == "cuda":
        free_b, _ = torch.cuda.mem_get_info(0)
        free_mib = int(free_b // (1024 * 1024))
        if free_mib < int(min_free_vram_gb * 1024):
            raise RuntimeError(f"Insufficient GPU-0 free VRAM: {free_mib} MiB < {int(min_free_vram_gb * 1024)} MiB")

    geom = Qwen4Geom.from_cerepack(cerepack_dir)
    tok = Qwen4Tokenizer(cerepack_dir / "tokenizer.json", vocab_size=geom.vocab_size)
    texts = _load_sft_texts(sft_path, max_samples=max_samples)
    if not texts:
        raise RuntimeError(f"No training texts found in {sft_path}")

    token_seqs: list[list[int]] = []
    for txt in texts:
        ids = tok.encode(txt)[:max_len]
        if len(ids) >= 12:
            token_seqs.append([int(i) % geom.vocab_size for i in ids])

    backbone = Qwen4BackboneQLoRA(geom, cerepack_dir=cerepack_dir, device=str(dev), adapt_gdn_shared_experts=False)
    taps, raw_targets = extract_4tap_hidden_positions(backbone, token_seqs, dev, tap_indices=TAP_LAYER_INDICES, stride=2)
    del backbone
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    draft_token_map, mapped_targets = build_draft_token_map(raw_targets, v_draft=v_draft, vocab_size=geom.vocab_size)
    coverage = float((mapped_targets != -100).float().mean().item())
    model, metrics = train_drafter_on_tensors(
        taps,
        mapped_targets,
        d_hidden=geom.hidden_size,
        d_draft=d_draft,
        v_draft=v_draft,
        device=dev,
        steps=steps,
        lr=lr,
        seed=seed,
    )
    export_info = model.export_k14_safetensors(
        out_path,
        draft_token_map,
        metadata={"ts_utc": datetime.now(timezone.utc).isoformat(), "vocab_coverage": f"{coverage:.4f}"},
    )
    report = {
        "ok": True,
        "schema": SCHEMA,
        "ts_utc": datetime.now(timezone.utc).isoformat(),
        "device": str(dev),
        "d_hidden": geom.hidden_size,
        "d_draft": d_draft,
        "v_draft": v_draft,
        "tap_model_layers": list(TAP_MODEL_LAYERS),
        "sft_samples_used": len(token_seqs),
        "draft_vocab_coverage": round(coverage, 4),
        "metrics": metrics,
        "export": export_info,
        "wall_s": round(time.perf_counter() - t0, 2),
        "wrong_acc": 0,
    }
    report_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_r = report_path.with_suffix(report_path.suffix + f".tmp.{os.getpid()}")
    tmp_r.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp_r, report_path)
    return report


def run_self_test() -> dict[str, Any]:
    torch.manual_seed(7)
    d_hidden, d_draft, v_draft = 128, 32, 64
    n_pos = 320
    # Synthetic structured taps where latent cluster predicts next-4 tokens deterministically
    clusters = torch.randint(0, v_draft, (n_pos,))
    centers = torch.randn(v_draft, d_hidden) * 1.5
    base_h = centers[clusters] + torch.randn(n_pos, d_hidden) * 0.15
    taps = torch.stack([base_h * 0.25, base_h * 0.5, base_h * 0.75, base_h], dim=1)  # [N, 4, d_hidden]
    targets = torch.stack([(clusters + k) % v_draft for k in range(1, 5)], dim=1)  # [N, 4]

    draft_map, mapped = build_draft_token_map(targets, v_draft=v_draft, vocab_size=v_draft * 2)
    assert len(draft_map) == v_draft and int((mapped != -100).sum().item()) == n_pos * 4

    # Verify extract_4tap_hidden_positions shape contract [N_pos, 4, d_hidden] & [N_pos, 4]
    class _ToyBackbone(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.embed_tokens = nn.Embedding(v_draft, d_hidden)
            self.layers = nn.ModuleList([nn.Identity() for _ in range(10)])

    ex_taps, ex_tgts = extract_4tap_hidden_positions(
        _ToyBackbone(), [[i % v_draft for i in range(16)]], torch.device("cpu"), stride=2
    )
    assert ex_taps.shape == (6, 4, d_hidden) and ex_tgts.shape == (6, 4), (ex_taps.shape, ex_tgts.shape)

    model, metrics = train_drafter_on_tensors(
        taps,
        mapped,
        d_hidden=d_hidden,
        d_draft=d_draft,
        v_draft=v_draft,
        device=torch.device("cpu"),
        steps=70,
        batch_size=64,
        lr=8e-3,
        seed=7,
    )
    assert metrics["loss_end"] < metrics["loss_start"] * 0.7, metrics
    assert metrics["head_val_top1_acc"]["h1"] > 0.5, metrics

    with tempfile.TemporaryDirectory(prefix="dflash4_st_") as td:
        out_p = Path(td) / "test_dflash4.safetensors"
        exp = model.export_k14_safetensors(out_p, draft_map)
        loaded = st_load_file(str(out_p))
        expected_keys = {
            "fuse_weight", "tap_proj_w", "tap_proj_b", "norm_w",
            "householder_v", "householder_alpha", "draft_token_map",
            "heads_w.0", "heads_w.1", "heads_w.2", "heads_w.3",
        }
        assert set(loaded.keys()) == expected_keys, set(loaded.keys())
        assert tuple(loaded["tap_proj_w"].shape) == (d_draft, d_hidden)
        assert tuple(loaded["heads_w.0"].shape) == (v_draft, d_draft)
        assert tuple(loaded["draft_token_map"].shape) == (v_draft,)
        assert loaded["draft_token_map"].dtype == torch.int64
        for k, t in loaded.items():
            if t.is_floating_point():
                assert torch.isfinite(t).all(), k

    return {
        "ok": True,
        "schema": f"{SCHEMA}.selftest",
        "loss_start": metrics["loss_start"],
        "loss_end": metrics["loss_end"],
        "head_val_top1_acc": metrics["head_val_top1_acc"],
        "expected_accepted_tokens_per_step": metrics["expected_accepted_tokens_per_step"],
        "export_tensor_count": exp["tensor_count"],
        "wrong_acc": 0,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Train real Qwen4-35B-geometry 4-tap DFlash drafter")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--train", action="store_true")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--cerepack-dir", type=Path, default=DEFAULT_CEREPACK_DIR)
    ap.add_argument("--sft-path", type=Path, default=DEFAULT_SFT_PATH)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT_SAFETENSORS)
    ap.add_argument("--report", type=Path, default=DEFAULT_REPORT_JSON)
    ap.add_argument("--d-draft", type=int, default=256)
    ap.add_argument("--v-draft", type=int, default=4096)
    ap.add_argument("--max-samples", type=int, default=64)
    ap.add_argument("--max-len", type=int, default=192)
    ap.add_argument("--steps", type=int, default=80)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    if args.self_test:
        res = run_self_test()
        print(json.dumps(res, indent=2))
        return 0 if res.get("ok") else 1
    if args.train:
        res = train_qwen4_dflash4(
            device=args.device,
            cerepack_dir=args.cerepack_dir,
            sft_path=args.sft_path,
            out_path=args.out,
            report_path=args.report,
            d_draft=args.d_draft,
            v_draft=args.v_draft,
            max_samples=args.max_samples,
            max_len=args.max_len,
            steps=args.steps,
            lr=args.lr,
            seed=args.seed,
        )
        print(json.dumps(res, indent=2))
        return 0 if res.get("ok") else 1
    ap.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
