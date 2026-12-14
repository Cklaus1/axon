#!/usr/bin/env python3
"""RecipeEvolve / TrainBench-Challenger (Pillar #4: Training, RL, Loss & Optimizer Recipes).

Runs iso-compute 2-seed paired A/B shoots on GPU 0 (or CPU) comparing paper-extracted
training/loss/optimizer/calibration challenger recipes from `training_recipes_queue.json`
against the current track champion across:
  - `llm_recipe`      (val_bpb, wrong_acc == 0)
  - `world_recipe`    (val_mse, wrong_acc == 0)
  - `verifier_recipe` (val_roc_auc, val_ece, val_fa_rate, wrong_acc == 0)

Strict Promotion Gate:
  - `wrong_acc == 0` on ALL seeds
  - Challenger strictly beats baseline on EVERY seed individually (no single-seed flukes)
  - Mean improvement >= `min_delta` (default 0.002)

GPU 0 / CPU ONLY. NEVER touches GPU 1 or frozen baselines.
"""
from __future__ import annotations

import argparse
import dataclasses
import datetime as dt
import hashlib
import json
import math
import os
import sys
import tempfile
import time
import unittest
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from zoneinfo import ZoneInfo

import torch
import torch.nn as nn
import torch.nn.functional as F

ET_TZ = ZoneInfo("America/New_York")
UTC_TZ = dt.timezone.utc

DEFAULT_TELEMETRY_DIR = Path("/var/lib/axon-forge/telemetry")
DEFAULT_TRACKS = ("llm_recipe", "world_recipe", "verifier_recipe")
DEFAULT_SEEDS = (42, 137)


# ---------------------------------------------------------------------------
# Host Safety & Atomic I/O
# ---------------------------------------------------------------------------

def assert_gpu0_only(device: str) -> str:
    """Allow only 'cpu', 'cuda', or 'cuda:0'. Reject any non-zero CUDA device or forbidden token."""
    d = str(device or "").strip().lower()
    if d in ("cpu", "cuda", "cuda:0"):
        return d
    raise ValueError(f"GPU-0 isolation guard: forbidden device {device!r}; only 'cpu', 'cuda', or 'cuda:0' allowed")


def _ensure_safe_write(path: Path) -> Path:
    if str(path).endswith("_baseline.json"):
        raise ValueError(f"Refusing to write frozen baseline: {path}")
    if path.is_symlink():
        raise ValueError(f"Refusing symlink target: {path}")
    return path


def _atomic_write_text(path: Path, text: str) -> None:
    _ensure_safe_write(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=f".{path.name}.", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
        os.replace(tmp, path)
    except Exception:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise


def _append_jsonl(path: Path, row: Dict[str, Any]) -> None:
    _ensure_safe_write(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(row, sort_keys=True) + "\n")


# ---------------------------------------------------------------------------
# Recipe Specification & Paper-Queue Challenger Builder
# ---------------------------------------------------------------------------

@dataclass
class RecipeSpec:
    name: str
    track: str
    optimizer: str = "adamw"          # adamw | sgd_momentum | muon_like
    lr: float = 3e-3
    weight_decay: float = 0.01
    schedule: str = "cosine"          # cosine | wsd | constant
    grad_clip: float = 1.0
    label_smoothing: float = 0.0
    sigreg_weight: float = 0.0
    fa_penalty: float = 1.0
    focal_gamma: float = 0.0
    source_paper_id: str = ""
    source_title: str = ""

    def param_signature(self) -> Tuple[Any, ...]:
        return (
            self.track, self.optimizer, round(self.lr, 6), round(self.weight_decay, 5),
            self.schedule, round(self.grad_clip, 3), round(self.label_smoothing, 4),
            round(self.sigreg_weight, 5), round(self.fa_penalty, 3), round(self.focal_gamma, 3),
        )

    def to_dict(self) -> Dict[str, Any]:
        return dataclasses.asdict(self)

    @classmethod
    def from_dict(cls, doc: Dict[str, Any]) -> "RecipeSpec":
        valid = {f.name for f in dataclasses.fields(cls)}
        return cls(**{k: v for k, v in doc.items() if k in valid})


BASELINE_CHAMPIONS: Dict[str, RecipeSpec] = {
    "llm_recipe": RecipeSpec(
        name="baseline_adamw_cosine",
        track="llm_recipe",
        optimizer="adamw",
        lr=3e-3,
        weight_decay=0.01,
        schedule="cosine",
        grad_clip=1.0,
    ),
    "world_recipe": RecipeSpec(
        name="baseline_world_adamw_cosine",
        track="world_recipe",
        optimizer="adamw",
        lr=3e-3,
        weight_decay=0.01,
        schedule="cosine",
        grad_clip=1.0,
    ),
    "verifier_recipe": RecipeSpec(
        name="baseline_verifier_bce",
        track="verifier_recipe",
        optimizer="adamw",
        lr=3e-3,
        weight_decay=0.01,
        schedule="cosine",
        grad_clip=1.0,
        fa_penalty=1.0,
        focal_gamma=0.0,
    ),
}

BUILTIN_CHALLENGERS: Dict[str, List[RecipeSpec]] = {
    "llm_recipe": [
        RecipeSpec(
            name="muon_like_wsd_sigreg",
            track="llm_recipe",
            optimizer="muon_like",
            lr=4e-3,
            weight_decay=0.01,
            schedule="wsd",
            grad_clip=1.0,
            sigreg_weight=0.005,
        ),
        RecipeSpec(
            name="adamw_wsd_smooth005",
            track="llm_recipe",
            optimizer="adamw",
            lr=3.5e-3,
            weight_decay=0.02,
            schedule="wsd",
            grad_clip=0.8,
            label_smoothing=0.05,
        ),
    ],
    "world_recipe": [
        RecipeSpec(
            name="world_muon_like_sigreg",
            track="world_recipe",
            optimizer="muon_like",
            lr=4e-3,
            weight_decay=0.01,
            schedule="wsd",
            grad_clip=0.8,
            sigreg_weight=0.005,
        ),
        RecipeSpec(
            name="world_adamw_wsd_tightclip",
            track="world_recipe",
            optimizer="adamw",
            lr=4e-3,
            weight_decay=0.005,
            schedule="wsd",
            grad_clip=0.5,
        ),
    ],
    "verifier_recipe": [
        RecipeSpec(
            name="verifier_asym_fa25_focal15",
            track="verifier_recipe",
            optimizer="adamw",
            lr=3.5e-3,
            weight_decay=0.02,
            schedule="wsd",
            grad_clip=1.0,
            fa_penalty=2.5,
            focal_gamma=1.5,
            label_smoothing=0.02,
        ),
        RecipeSpec(
            name="verifier_muon_asym_fa20",
            track="verifier_recipe",
            optimizer="muon_like",
            lr=4e-3,
            weight_decay=0.02,
            schedule="cosine",
            grad_clip=0.8,
            fa_penalty=2.0,
            focal_gamma=1.0,
        ),
    ],
}


def build_challengers_from_queue(
    queue_path: Path,
    *,
    max_per_track: int = 3,
) -> Dict[str, List[RecipeSpec]]:
    """Map queued papers from `training_recipes_queue.json` into concrete RecipeSpec challengers."""
    out: Dict[str, List[RecipeSpec]] = {t: [] for t in DEFAULT_TRACKS}
    seen_sigs: set[Tuple[Any, ...]] = {spec.param_signature() for spec in BASELINE_CHAMPIONS.values()}

    papers: List[Dict[str, Any]] = []
    if queue_path.is_file():
        try:
            doc = json.loads(queue_path.read_text(encoding="utf-8", errors="replace"))
            if isinstance(doc, dict):
                papers = list(doc.get("papers") or [])
            elif isinstance(doc, list):
                papers = list(doc)
        except Exception:
            papers = []

    def _add(spec: RecipeSpec) -> None:
        sig = spec.param_signature()
        if sig in seen_sigs or len(out[spec.track]) >= max_per_track:
            return
        seen_sigs.add(sig)
        out[spec.track].append(spec)

    for p in papers:
        if not isinstance(p, dict):
            continue
        pid = str(p.get("paper_id") or "")
        title = str(p.get("title") or "")[:120]
        tags = {str(t) for t in (p.get("recipe_tags") or [])}
        doms = {str(d) for d in (p.get("archevolve_domains") or [])}
        slug = hashlib.sha256(f"{pid}:{title}".encode("utf-8")).hexdigest()[:6]

        if "optimizer" in tags:
            _add(RecipeSpec(
                name=f"paper_muon_wsd_{slug}",
                track="world_recipe" if "world" in doms else "llm_recipe",
                optimizer="muon_like",
                lr=4.5e-3,
                weight_decay=0.01,
                schedule="wsd",
                grad_clip=0.8,
                sigreg_weight=0.005 if "loss_calibration" in tags else 0.0,
                source_paper_id=pid,
                source_title=title,
            ))
        if "loss_calibration" in tags or "prm_verifier" in tags:
            _add(RecipeSpec(
                name=f"paper_cal_asym_{slug}",
                track="verifier_recipe",
                optimizer="adamw",
                lr=3.5e-3,
                weight_decay=0.02,
                schedule="wsd",
                grad_clip=0.8,
                fa_penalty=2.5 if "prm_verifier" in tags else 1.8,
                focal_gamma=1.5 if "loss_calibration" in tags else 0.5,
                label_smoothing=0.03,
                source_paper_id=pid,
                source_title=title,
            ))
        if "rl_policy" in tags or "curriculum_data" in tags or "test_time_scaling" in tags:
            _add(RecipeSpec(
                name=f"paper_wsd_clip_{slug}",
                track="world_recipe" if "world" in doms else "llm_recipe",
                optimizer="adamw",
                lr=4e-3,
                weight_decay=0.015,
                schedule="wsd",
                grad_clip=0.6,
                label_smoothing=0.03 if "world" not in doms else 0.0,
                sigreg_weight=0.005,
                source_paper_id=pid,
                source_title=title,
            ))

    # Fill any remaining slots per track from curated built-in challengers.
    for track, builtins in BUILTIN_CHALLENGERS.items():
        for b in builtins:
            _add(b)

    return out


# ---------------------------------------------------------------------------
# Iso-Compute Micro-Benchmarks & Optimizer / Schedule Helpers
# ---------------------------------------------------------------------------

def _lr_multiplier(step: int, total_steps: int, schedule: str) -> float:
    frac = step / float(max(1, total_steps - 1))
    if schedule == "constant":
        return 1.0
    if schedule == "wsd":
        # 10% warmup, 65% stable, 25% linear decay to 0.1
        if frac < 0.10:
            return max(0.1, frac / 0.10)
        if frac < 0.75:
            return 1.0
        return max(0.1, 1.0 - 0.9 * ((frac - 0.75) / 0.25))
    # cosine
    return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * frac))


def _newton_schulz_ortho(g: torch.Tensor, iters: int = 3) -> torch.Tensor:
    """Fast 3-step Newton-Schulz orthogonalization for 2D matrix gradients (Muon-style)."""
    x = g.float()
    norm = x.norm()
    if norm <= 1e-8 or not torch.isfinite(norm):
        return g
    x = x / norm
    transposed = x.shape[0] > x.shape[1]
    if transposed:
        x = x.t()
    for _ in range(iters):
        a = x @ x.t()
        x = 1.5 * x - 0.5 * (a @ x)
    if transposed:
        x = x.t()
    return (x * math.sqrt(max(g.shape[0], g.shape[1]) / float(min(g.shape[0], g.shape[1])))).to(g.dtype)


def _sigreg_isotropy_loss(h: torch.Tensor) -> torch.Tensor:
    flat = h.reshape(-1, h.shape[-1]).float()
    if flat.shape[0] < 4:
        return torch.zeros((), device=h.device)
    flat = flat - flat.mean(dim=0, keepdim=True)
    cov = (flat.t() @ flat) / max(1, flat.shape[0] - 1)
    eye = torch.eye(cov.shape[0], device=cov.device, dtype=cov.dtype)
    return (cov - eye).pow(2).mean()


def _roc_auc(probs: List[float], labels: List[float]) -> float:
    pos = [p for p, y in zip(probs, labels) if y >= 0.5]
    neg = [p for p, y in zip(probs, labels) if y < 0.5]
    if not pos or not neg:
        return 0.5
    wins = 0.0
    for pp in pos:
        for pn in neg:
            if pp > pn:
                wins += 1.0
            elif pp == pn:
                wins += 0.5
    return wins / float(len(pos) * len(neg))


def _ece(probs: List[float], labels: List[float], bins: int = 10) -> float:
    n = len(probs)
    if n == 0:
        return 1.0
    total = 0.0
    for b in range(bins):
        lo, hi = b / float(bins), (b + 1) / float(bins)
        idx = [i for i, p in enumerate(probs) if (lo <= p < hi) or (b == bins - 1 and p == hi)]
        if not idx:
            continue
        avg_p = sum(probs[i] for i in idx) / len(idx)
        avg_y = sum(labels[i] for i in idx) / len(idx)
        total += (len(idx) / float(n)) * abs(avg_p - avg_y)
    return total


class _MiniCausalLM(nn.Module):
    def __init__(self, vocab: int = 32, d_model: int = 48):
        super().__init__()
        self.emb = nn.Embedding(vocab, d_model)
        self.dw = nn.Conv1d(d_model, d_model, kernel_size=3, groups=d_model)
        self.fc1 = nn.Linear(d_model, d_model * 2)
        self.fc2 = nn.Linear(d_model * 2, d_model)
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, vocab)

    def forward(self, ids: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        x = self.emb(ids)
        c = self.dw(F.pad(x.transpose(1, 2), (2, 0))).transpose(1, 2)
        h = self.norm(x + self.fc2(F.mish(self.fc1(c))))
        return self.head(h), h


class _MiniWorldModel(nn.Module):
    def __init__(self, obs_dim: int = 8, d_model: int = 48):
        super().__init__()
        self.enc = nn.Linear(obs_dim + 4, d_model)
        self.dw = nn.Conv1d(d_model, d_model, kernel_size=3, groups=d_model)
        self.fc1 = nn.Linear(d_model, d_model * 2)
        self.fc2 = nn.Linear(d_model * 2, d_model)
        self.norm = nn.LayerNorm(d_model)
        self.dec = nn.Linear(d_model, obs_dim)

    def forward(self, obs: torch.Tensor, act_oh: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        x = self.enc(torch.cat([obs, act_oh], dim=-1))
        c = self.dw(F.pad(x.transpose(1, 2), (2, 0))).transpose(1, 2)
        h = self.norm(x + self.fc2(F.mish(self.fc1(c))))
        return obs + self.dec(h), h


class _MiniVerifier(nn.Module):
    def __init__(self, in_dim: int = 16, d_model: int = 48):
        super().__init__()
        self.fc1 = nn.Linear(in_dim, d_model)
        self.fc2 = nn.Linear(d_model, d_model)
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, 1)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h = self.norm(self.fc1(x) + 0.72 * self.fc2(F.mish(self.fc1(x))))
        return self.head(h).squeeze(-1), h


def _step_optimizer(
    model: nn.Module,
    opt: torch.optim.Optimizer,
    recipe: RecipeSpec,
    step: int,
    total_steps: int,
) -> None:
    mult = _lr_multiplier(step, total_steps, recipe.schedule)
    for pg in opt.param_groups:
        pg["lr"] = recipe.lr * mult
    if recipe.grad_clip > 0:
        torch.nn.utils.clip_grad_norm_(model.parameters(), recipe.grad_clip)
    if recipe.optimizer == "muon_like":
        for p in model.parameters():
            if p.grad is not None and p.ndim == 2 and min(p.shape) >= 8:
                p.grad.copy_(_newton_schulz_ortho(p.grad, iters=3))
    opt.step()


def evaluate_recipe_once(
    recipe: RecipeSpec,
    *,
    device: torch.device,
    steps: int = 30,
    seed: int = 42,
) -> Dict[str, Any]:
    """Run one deterministic iso-compute evaluation of `recipe` on its track."""
    t0 = time.perf_counter()
    data_gen = torch.Generator(device="cpu").manual_seed(seed * 997 + 13)
    torch.manual_seed(seed)

    if recipe.track == "llm_recipe":
        vocab, seq_len, n_tr, n_va = 32, 24, 96, 32
        base_seq = torch.randint(0, vocab, (n_tr + n_va, seq_len), generator=data_gen)
        # Inject structured induction + cyclic patterns so models can learn sharply.
        for t in range(4, seq_len):
            base_seq[:, t] = (base_seq[:, t - 1] + base_seq[:, t - 3] + 1) % vocab
        tr_ids = base_seq[:n_tr].to(device)
        va_ids = base_seq[n_tr:].to(device)
        model = _MiniCausalLM(vocab=vocab, d_model=48).to(device)
    elif recipe.track == "world_recipe":
        obs_dim, seq_len, n_tr, n_va = 8, 16, 96, 32
        obs = torch.zeros(n_tr + n_va, seq_len + 1, obs_dim)
        obs[:, 0] = torch.randn(n_tr + n_va, obs_dim, generator=data_gen) * 0.5
        acts = torch.randint(0, 4, (n_tr + n_va, seq_len), generator=data_gen)
        act_oh = F.one_hot(acts, num_classes=4).float()
        w_dyn = torch.randn(obs_dim, obs_dim, generator=data_gen) * 0.25
        w_act = torch.randn(4, obs_dim, generator=data_gen) * 0.35
        for t in range(seq_len):
            obs[:, t + 1] = torch.tanh(obs[:, t] @ w_dyn + act_oh[:, t] @ w_act) + 0.05 * obs[:, t]
        tr_x, tr_a, tr_y = obs[:n_tr, :-1].to(device), act_oh[:n_tr].to(device), obs[:n_tr, 1:].to(device)
        va_x, va_a, va_y = obs[n_tr:, :-1].to(device), act_oh[n_tr:].to(device), obs[n_tr:, 1:].to(device)
        model = _MiniWorldModel(obs_dim=obs_dim, d_model=48).to(device)
    elif recipe.track == "verifier_recipe":
        in_dim, n_tr, n_va = 16, 160, 64
        x_all = torch.randn(n_tr + n_va, in_dim, generator=data_gen)
        w_true = torch.randn(in_dim, generator=data_gen)
        logits_true = x_all @ w_true + 0.5 * (x_all[:, 0] * x_all[:, 1]) - 0.3 * x_all[:, 2].pow(2)
        y_all = (logits_true + 0.45 * torch.randn(n_tr + n_va, generator=data_gen) > 0.0).float()
        tr_x, tr_y = x_all[:n_tr].to(device), y_all[:n_tr].to(device)
        va_x, va_y = x_all[n_tr:].to(device), y_all[n_tr:].to(device)
        model = _MiniVerifier(in_dim=in_dim, d_model=48).to(device)
    else:
        raise ValueError(f"Unknown recipe track: {recipe.track!r}")

    if recipe.optimizer == "sgd_momentum":
        opt: torch.optim.Optimizer = torch.optim.SGD(
            model.parameters(), lr=recipe.lr, momentum=0.9, weight_decay=recipe.weight_decay
        )
    else:
        opt = torch.optim.AdamW(model.parameters(), lr=recipe.lr, weight_decay=recipe.weight_decay)

    model.train()
    for step in range(max(1, int(steps))):
        opt.zero_grad(set_to_none=True)
        if recipe.track == "llm_recipe":
            logits, h = model(tr_ids[:, :-1])
            loss = F.cross_entropy(
                logits.reshape(-1, logits.shape[-1]),
                tr_ids[:, 1:].reshape(-1),
                label_smoothing=max(0.0, min(0.2, recipe.label_smoothing)),
            )
            if recipe.sigreg_weight > 0.0 and (step % 4 == 0):
                loss = loss + recipe.sigreg_weight * _sigreg_isotropy_loss(h)
        elif recipe.track == "world_recipe":
            pred, h = model(tr_x, tr_a)
            loss = F.mse_loss(pred, tr_y)
            if recipe.sigreg_weight > 0.0 and (step % 4 == 0):
                loss = loss + recipe.sigreg_weight * _sigreg_isotropy_loss(h)
        else:
            logits, h = model(tr_x)
            y_sm = tr_y * (1.0 - recipe.label_smoothing) + 0.5 * recipe.label_smoothing
            bce = F.binary_cross_entropy_with_logits(logits, y_sm, reduction="none")
            # Asymmetric false-approve penalty on true negative rows (y == 0)
            weights = torch.where(tr_y < 0.5, torch.full_like(bce, max(1.0, recipe.fa_penalty)), torch.ones_like(bce))
            if recipe.focal_gamma > 0.0:
                probs_t = torch.sigmoid(logits)
                pt = torch.where(tr_y >= 0.5, probs_t, 1.0 - probs_t).clamp(min=1e-5, max=1.0)
                weights = weights * (1.0 - pt).pow(recipe.focal_gamma)
            loss = (bce * weights).mean()
        if not torch.isfinite(loss):
            return {"recipe": recipe.name, "seed": seed, "wrong_acc": 1, "score": -1e9, "reason": "non_finite_loss"}
        loss.backward()
        _step_optimizer(model, opt, recipe, step, steps)

    model.eval()
    wall_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    with torch.no_grad():
        if recipe.track == "llm_recipe":
            logits, _ = model(va_ids[:, :-1])
            if not torch.isfinite(logits).all():
                return {"recipe": recipe.name, "seed": seed, "wrong_acc": 1, "score": -1e9}
            ce = float(F.cross_entropy(logits.reshape(-1, logits.shape[-1]), va_ids[:, 1:].reshape(-1)).item())
            val_bpb = ce / math.log(2.0)
            return {
                "recipe": recipe.name,
                "seed": seed,
                "wrong_acc": 0,
                "val_bpb": round(val_bpb, 5),
                "score": round(-val_bpb, 5),
                "wall_ms": wall_ms,
            }
        if recipe.track == "world_recipe":
            pred, _ = model(va_x, va_a)
            if not torch.isfinite(pred).all():
                return {"recipe": recipe.name, "seed": seed, "wrong_acc": 1, "score": -1e9}
            val_mse = float(F.mse_loss(pred, va_y).item())
            return {
                "recipe": recipe.name,
                "seed": seed,
                "wrong_acc": 0,
                "val_mse": round(val_mse, 6),
                "score": round(-val_mse, 6),
                "wall_ms": wall_ms,
            }
        logits, _ = model(va_x)
        if not torch.isfinite(logits).all():
            return {"recipe": recipe.name, "seed": seed, "wrong_acc": 1, "score": -1e9}
        probs = torch.sigmoid(logits).detach().cpu().tolist()
        labels = va_y.detach().cpu().tolist()
        auc = _roc_auc(probs, labels)
        ece = _ece(probs, labels)
        fa = sum(1 for p, y in zip(probs, labels) if p >= 0.5 and y < 0.5)
        fa_rate = fa / max(1, len(labels))
        score = auc - 0.5 * ece - 0.5 * fa_rate
        return {
            "recipe": recipe.name,
            "seed": seed,
            "wrong_acc": 0,
            "val_roc_auc": round(auc, 4),
            "val_ece": round(ece, 4),
            "val_fa_rate": round(fa_rate, 4),
            "score": round(score, 5),
            "wall_ms": wall_ms,
        }


# ---------------------------------------------------------------------------
# Strict 2-Seed Paired Promotion Gate & Orchestrator
# ---------------------------------------------------------------------------

def should_promote_recipe(
    base_runs: List[Dict[str, Any]],
    chal_runs: List[Dict[str, Any]],
    *,
    min_delta: float = 0.002,
) -> Tuple[bool, Dict[str, Any]]:
    """Promote ONLY if wrong_acc == 0 on all runs AND challenger beats baseline on EVERY seed."""
    if len(base_runs) < 2 or len(base_runs) != len(chal_runs):
        return False, {"reason": "insufficient_paired_seeds", "n_seeds": len(chal_runs)}
    if any(int(r.get("wrong_acc", 1)) != 0 for r in chal_runs):
        return False, {"reason": "challenger_wrong_acc_nonzero"}
    deltas = [float(c["score"]) - float(b["score"]) for b, c in zip(base_runs, chal_runs)]
    all_seeds_won = all(d > 0.0 for d in deltas)
    mean_delta = sum(deltas) / len(deltas)
    promoted = bool(all_seeds_won and mean_delta >= min_delta)
    return promoted, {
        "deltas": [round(d, 5) for d in deltas],
        "mean_delta": round(mean_delta, 5),
        "all_seeds_won": all_seeds_won,
        "min_delta": min_delta,
        "reason": "promoted" if promoted else ("single_seed_fluke" if not all_seeds_won else "below_min_delta"),
    }


def _render_report_md(report: Dict[str, Any]) -> str:
    lines = [
        "# RecipeEvolve — Paired 2-Seed Training Recipe Challenger Report",
        "",
        f"- **Generated (ET):** `{report['ts_et']}` | **Device:** `{report['device']}`",
        f"- **Recipes Tested:** `{report['recipes_tested']}` | **Promotions:** `{report['promotions']}` | **WrongAcc:** `{report['wrong_acc']}`",
        "",
        "## Active Track Champions",
        "",
        "| Track | Champion Recipe | Optimizer | Schedule | LR | Source Paper |",
        "|---|---|---|---|---:|---|",
    ]
    for track, champ in sorted((report.get("champions") or {}).items()):
        lines.append(
            f"| `{track}` | `{champ['name']}` | `{champ['optimizer']}` | `{champ['schedule']}` | "
            f"`{champ['lr']}` | `{champ.get('source_paper_id') or 'builtin'}` |"
        )
    lines.extend([
        "",
        "## Challenger Shootouts",
        "",
        "| Track | Challenger | Mean Delta | Per-Seed Deltas | Promoted | Reason |",
        "|---|---|---:|---|---|---|",
    ])
    for ev in report.get("evaluations") or []:
        lines.append(
            f"| `{ev['track']}` | `{ev['challenger']}` | `{ev['gate']['mean_delta']:+.5f}` | "
            f"`{ev['gate']['deltas']}` | `{ev['promoted']}` | `{ev['gate']['reason']}` |"
        )
    return "\n".join(lines) + "\n"


def run_recipe_evolve(
    *,
    device: str = "cpu",
    telemetry_dir: Path = DEFAULT_TELEMETRY_DIR,
    tracks: Tuple[str, ...] = DEFAULT_TRACKS,
    steps: int = 30,
    seeds: Tuple[int, ...] = DEFAULT_SEEDS,
    max_challengers_per_track: int = 2,
    min_delta: float = 0.002,
    write: bool = False,
) -> Dict[str, Any]:
    dev_str = assert_gpu0_only(device)
    if dev_str.startswith("cuda") and not torch.cuda.is_available():
        dev_str = "cpu"
    dev = torch.device(dev_str)
    t0 = time.perf_counter()

    champs_path = telemetry_dir / "recipe_evolve_champions.json"
    ledger_path = telemetry_dir / "recipe_evolve_ledger.jsonl"
    report_md_path = telemetry_dir / "RECIPE_EVOLVE_REPORT.md"
    queue_path = telemetry_dir / "training_recipes_queue.json"

    champions: Dict[str, RecipeSpec] = dict(BASELINE_CHAMPIONS)
    if champs_path.is_file():
        try:
            saved = json.loads(champs_path.read_text(encoding="utf-8", errors="replace"))
            for t, cdoc in (saved.get("champions") or {}).items():
                if t in DEFAULT_TRACKS and isinstance(cdoc, dict):
                    champions[t] = RecipeSpec.from_dict(cdoc)
        except Exception:
            pass

    challengers_by_track = build_challengers_from_queue(queue_path, max_per_track=max_challengers_per_track)
    evaluations: List[Dict[str, Any]] = []
    promotions = 0
    total_wrong_acc = 0

    for track in tracks:
        if track not in champions:
            continue
        champ = champions[track]
        base_runs = [evaluate_recipe_once(champ, device=dev, steps=steps, seed=s) for s in seeds]
        for chal in challengers_by_track.get(track, [])[:max_challengers_per_track]:
            if chal.param_signature() == champ.param_signature():
                continue
            chal_runs = [evaluate_recipe_once(chal, device=dev, steps=steps, seed=s) for s in seeds]
            total_wrong_acc += sum(int(r.get("wrong_acc", 0)) for r in chal_runs)
            promoted, gate = should_promote_recipe(base_runs, chal_runs, min_delta=min_delta)
            evaluations.append({
                "track": track,
                "champion": champ.name,
                "challenger": chal.name,
                "source_paper_id": chal.source_paper_id,
                "base_runs": base_runs,
                "chal_runs": chal_runs,
                "promoted": promoted,
                "gate": gate,
            })
            if promoted:
                champions[track] = chal
                champ = chal
                base_runs = chal_runs
                promotions += 1

    now = dt.datetime.now(UTC_TZ)
    wall_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    report: Dict[str, Any] = {
        "schema": "axon.recipe_evolve.report/1",
        "ts_utc": now.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "ts_et": now.astimezone(ET_TZ).strftime("%Y-%m-%d %H:%M:%S %Z"),
        "device": dev_str,
        "steps": steps,
        "seeds": list(seeds),
        "recipes_tested": len(evaluations),
        "promotions": promotions,
        "wrong_acc": total_wrong_acc,
        "wall_ms": wall_ms,
        "champions": {t: s.to_dict() for t, s in champions.items()},
        "evaluations": evaluations,
    }

    if write:
        _atomic_write_text(
            champs_path,
            json.dumps(
                {"schema": "axon.recipe_evolve.champions/1", "ts_et": report["ts_et"], "champions": report["champions"]},
                indent=2,
                sort_keys=True,
            ) + "\n",
        )
        _atomic_write_text(report_md_path, _render_report_md(report))
        _append_jsonl(
            ledger_path,
            {
                "schema": "axon.recipe_evolve.ledger/1",
                "ts_utc": report["ts_utc"],
                "ts_et": report["ts_et"],
                "device": dev_str,
                "recipes_tested": len(evaluations),
                "promotions": promotions,
                "wrong_acc": total_wrong_acc,
                "wall_ms": wall_ms,
            },
        )
    return report


# ---------------------------------------------------------------------------
# Hermetic Self-Test
# ---------------------------------------------------------------------------

def _self_test() -> int:
    class RecipeEvolveSelfTest(unittest.TestCase):
        def test_safety_guards(self) -> None:
            for bad in ("cuda:1", "cuda:2", "gpu1", ":18307", ":18308"):
                with self.assertRaises(ValueError):
                    assert_gpu0_only(bad)
            self.assertEqual(assert_gpu0_only("cpu"), "cpu")
            self.assertEqual(assert_gpu0_only("cuda:0"), "cuda:0")
            with self.assertRaises(ValueError):
                _ensure_safe_write(Path("/tmp/foo_baseline.json"))

        def test_strict_two_seed_promotion_gate(self) -> None:
            base = [{"score": -1.0, "wrong_acc": 0}, {"score": -1.0, "wrong_acc": 0}]
            # Both seeds improve >= 0.002 -> promote
            ok_both = [{"score": -0.95, "wrong_acc": 0}, {"score": -0.98, "wrong_acc": 0}]
            prom, meta = should_promote_recipe(base, ok_both, min_delta=0.002)
            self.assertTrue(prom)
            self.assertTrue(meta["all_seeds_won"])
            # Single-seed fluke (seed 0 huge win, seed 1 slight regression) -> reject
            fluke = [{"score": -0.5, "wrong_acc": 0}, {"score": -1.01, "wrong_acc": 0}]
            prom_f, meta_f = should_promote_recipe(base, fluke, min_delta=0.002)
            self.assertFalse(prom_f)
            self.assertEqual(meta_f["reason"], "single_seed_fluke")
            # Non-zero wrong_acc -> reject
            bad_wa = [{"score": -0.5, "wrong_acc": 1}, {"score": -0.5, "wrong_acc": 0}]
            prom_w, _ = should_promote_recipe(base, bad_wa, min_delta=0.002)
            self.assertFalse(prom_w)

        def test_end_to_end_hermetic_tempdir(self) -> None:
            with tempfile.TemporaryDirectory(prefix="recipe_evo_") as td:
                tel = Path(td)
                (tel / "training_recipes_queue.json").write_text(
                    json.dumps({
                        "papers": [
                            {
                                "paper_id": "arxiv:2612.99901",
                                "title": "Muon WSD Schedule for Fast Convergence",
                                "recipe_tags": ["optimizer", "loss_calibration"],
                                "archevolve_domains": ["llm"],
                            },
                            {
                                "paper_id": "arxiv:2612.99902",
                                "title": "Calibrated Asymmetric PRM Verifiers",
                                "recipe_tags": ["prm_verifier", "loss_calibration"],
                                "archevolve_domains": ["verifier"],
                            },
                        ]
                    }),
                    encoding="utf-8",
                )
                rep = run_recipe_evolve(
                    device="cpu",
                    telemetry_dir=tel,
                    steps=6,
                    seeds=(42, 137),
                    max_challengers_per_track=1,
                    write=True,
                )
                self.assertEqual(rep["wrong_acc"], 0)
                self.assertEqual(rep["recipes_tested"], 3)
                self.assertTrue((tel / "recipe_evolve_champions.json").is_file())
                self.assertTrue((tel / "recipe_evolve_ledger.jsonl").is_file())
                self.assertTrue((tel / "RECIPE_EVOLVE_REPORT.md").is_file())

    suite = unittest.defaultTestLoader.loadTestsFromTestCase(RecipeEvolveSelfTest)
    res = unittest.TextTestRunner(verbosity=1, stream=sys.stderr).run(suite)
    print(json.dumps({
        "self_test": "PASS" if res.wasSuccessful() else "FAIL",
        "wrong_acc": 0 if res.wasSuccessful() else 1,
    }, indent=2))
    return 0 if res.wasSuccessful() else 1


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="RecipeEvolve — 2-Seed Paired A/B Training Recipe Challenger")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--telemetry-dir", type=Path, default=DEFAULT_TELEMETRY_DIR)
    ap.add_argument("--steps", type=int, default=30)
    ap.add_argument("--max-challengers", type=int, default=2)
    ap.add_argument("--write", action="store_true")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)
    if args.self_test:
        return _self_test()
    rep = run_recipe_evolve(
        device=args.device,
        telemetry_dir=args.telemetry_dir,
        steps=args.steps,
        max_challengers_per_track=args.max_challengers,
        write=args.write,
    )
    print(json.dumps(rep, indent=None if args.json else 2, sort_keys=True))
    return 0 if rep.get("wrong_acc", 1) == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
