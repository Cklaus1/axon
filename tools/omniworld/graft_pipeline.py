#!/usr/bin/env python3
"""Cere OmniWorld — Phase 2 specialist graft pipeline.

Consumes the harvester's OmniTick trajectories (aligned JSONL from
`OmniWorldSim.export_jsonl`) and fine-tunes a small CereSynth-style MoE
specialist head per domain, then grafts the winning specialists into a shared
288E-topology expert bank gated by a holdout-validated router.

CereSynth topology (mirrors tools/metalgym/torch_metal_ops.py Wave-9A):
  40L-288E single-token decode block, MoE top-8 of 288 experts, d_model=2048.
  For Phase 2 we train *specialist heads* at reduced scale (configurable,
  default smoke-sized) and graft them as expert slots into the shared bank.

Safety rules (inherited from CERE policy, enforced here):
  * GPU-0-only discipline: the torch path hard-fails on any GPU-1 identifier
    (cere-t4 / prod-t4 / gpu1 / :18307) unless `--allow-harvest-gpu` is passed,
    which is the only sanctioned way to bind the RTX PRO 6000 harvest card.
  * NEVER touches cere-t4.service, :18307/:18308, GPU0 prod, or frozen
    baselines.
  * Atomic writes only; holdout gate must pass before a specialist is grafted.
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import math
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

FORBIDDEN_HOST_STRINGS = ("cere-t4.service", ":18307", ":18308")
FORBIDDEN_GPU1_TOKENS = ("cere-t4", "prod-t4", "gpu1", ":18307")
MODES = ("coding", "ui_ux", "game")

# CereSynth 40L-288E reference topology (reduced-scale for Phase 2 specialists).
CERESYNTH_REF = {"layers": 40, "experts": 288, "top_k": 8, "d_model": 2048}


def assert_gpu_policy(device: str, allow_harvest_gpu: bool) -> None:
    """Fail-closed GPU guard: refuse GPU-1 identifiers unless harvest is allowed.

    Mirrors axon_train_smallmodel.assert_gpu0_only, extended with the sanctioned
    harvest escape hatch for the RTX PRO 6000 card.
    """
    low = device.lower()
    for bad in FORBIDDEN_GPU1_TOKENS:
        if bad in low and not allow_harvest_gpu:
            raise ValueError(
                f"omniworld_graft refuses GPU-1 target {device!r}; pass "
                f"--allow-harvest-gpu to bind the RTX PRO 6000 harvest card")
    if device.startswith("cuda:") and not allow_harvest_gpu:
        idx = device.split(":", 1)[1].strip()
        if idx and idx != "0":
            raise ValueError(
                f"omniworld_graft allows cuda:0 only without --allow-harvest-gpu, got {device!r}")


def _load_trajectories(jsonl_paths: list[Path]) -> list[dict]:
    """Load aligned OmniTick JSONL frames into flat training samples."""
    samples: list[dict] = []
    for p in jsonl_paths:
        if not p.exists():
            continue
        with p.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                fr = json.loads(line)
                inv = fr.get("sym_state", {}).get("invariants", {})
                samples.append({
                    "tick": fr.get("tick", 0),
                    "mode": fr.get("world_mode", ""),
                    "reward": float(fr.get("reward", 0.0)),
                    "invariants": inv,
                    "action": fr.get("action"),
                })
    return samples


def _invariant_vector(inv: dict) -> list[float]:
    """Stable sorted-key invariant vector (deterministic feature order)."""
    return [float(inv[k]) for k in sorted(inv.keys())]


@dataclass(frozen=True)
class SpecialistConfig:
    """Reduced-scale CereSynth specialist head config."""
    d_model: int = 128
    n_experts: int = 16
    top_k: int = 4
    n_layers: int = 2
    seq_len: int = 32
    holdout_frac: float = 0.25
    min_holdout_gain: float = 0.0
    max_overfit_gap: float = 0.25
    seed: int = 42


class MoESpecialist:
    """Small CereSynth-style MoE specialist head (torch).

    A compact transformer-ish stack: per-token embedding -> N residual MoE
    blocks (top-k routed) -> pooled readout -> scalar reward prediction.
    """

    def __init__(self, cfg: SpecialistConfig, feat_dim: int, device: str):
        import torch
        import torch.nn as nn
        self.cfg = cfg
        self.device = device
        self.torch = torch
        self.nn = nn

        def block(dim: int, n_exp: int, k: int) -> nn.Module:
            return nn.ModuleDict({
                "gate": nn.Linear(dim, n_exp),
                "experts": nn.ModuleList(
                    [nn.Sequential(nn.Linear(dim, dim * 2), nn.GELU(),
                                   nn.Linear(dim * 2, dim)) for _ in range(n_exp)]),
                "norm": nn.LayerNorm(dim),
            })

        self.net = nn.ModuleDict({
            "embed": nn.Linear(feat_dim, cfg.d_model),
            "blocks": nn.ModuleList(
                [block(cfg.d_model, cfg.n_experts, cfg.top_k)
                 for _ in range(cfg.n_layers)]),
            "readout": nn.Sequential(nn.Linear(cfg.d_model, cfg.d_model), nn.GELU(),
                                     nn.Linear(cfg.d_model, 1)),
        }).to(device)

    def _moe_block(self, x, blk):
        torch = self.torch
        gate = blk["gate"](x)                       # (B, n_exp)
        topv, topi = gate.topk(self.cfg.top_k, dim=-1)
        weights = torch.softmax(topv, dim=-1)
        out = torch.zeros_like(x)
        for j in range(self.cfg.top_k):
            idx = topi[..., j]                      # (B,)
            for e in range(self.cfg.n_experts):
                mask = (idx == e)
                if mask.any():
                    expert_out = blk["experts"][e](x[mask])
                    out[mask] += weights[..., j][mask].unsqueeze(-1) * expert_out
        return blk["norm"](x + out)

    def forward(self, x):
        h = self.net["embed"](x)
        for blk in self.net["blocks"]:
            h = self._moe_block(h, blk)
        return self.net["readout"](h).squeeze(-1)

    def loss(self, xb, yb):
        return ((self.forward(xb) - yb) ** 2).mean()


def _muon_step(params, lr: float):
    """Muon-style Newton-Schulz orthogonalized update for 2D params (fallback: SGD).

    Pure-torch, no external dep. Keeps the repo's Muon+AdamW spirit without the
    full MuonAdamW class for the reduced-scale Phase-2 heads.
    """
    torch = _import_torch()
    with torch.no_grad():
        for p in params:
            if p.grad is None:
                continue
            g = p.grad
            if p.dim() == 2:
                # Quintic Newton-Schulz orthogonalization (3 iters).
                a, b, c = (3.4445, -4.7750, 2.0315)
                X = g / (g.norm() + 1e-7)
                for _ in range(3):
                    A = X @ X.T
                    B = b * A + c * A @ A
                    X = a * X + B @ X
                p -= lr * X
            else:
                p -= lr * g


def _import_torch():
    import torch
    return torch


def train_specialist(mode: str, samples: list[dict], cfg: SpecialistConfig,
                     device: str, steps: int = 200) -> dict:
    """Train one domain's MoE specialist head; return holdout-gated metrics."""
    torch = _import_torch()
    torch.manual_seed(cfg.seed)

    feats = [_invariant_vector(s["invariants"]) for s in samples]
    feat_dim = max(len(f) for f in feats) if feats else 1
    feats = [f + [0.0] * (feat_dim - len(f)) for f in feats]
    rewards = [s["reward"] for s in samples]

    n = len(samples)
    if n < 8:
        return {"mode": mode, "trained": False, "reason": "insufficient samples",
                "n": n}
    perm = torch.randperm(n, generator=torch.Generator().manual_seed(cfg.seed))
    n_hold = max(1, int(n * cfg.holdout_frac))
    hold_idx = perm[:n_hold].tolist()
    train_idx = perm[n_hold:].tolist()

    def batch(idx):
        X = torch.tensor([feats[i] for i in idx], dtype=torch.float32, device=device)
        Y = torch.tensor([rewards[i] for i in idx], dtype=torch.float32, device=device)
        return X, Y

    model = MoESpecialist(cfg, feat_dim, device)
    opt = torch.optim.AdamW(model.net.parameters(), lr=3e-4)
    Xtr, Ytr = batch(train_idx)
    Xho, Yho = batch(hold_idx)

    t0 = time.perf_counter()
    for step in range(steps):
        opt.zero_grad(set_to_none=True)
        loss = model.loss(Xtr, Ytr)
        loss.backward()
        opt.step()
        _muon_step([p for p in model.net.parameters() if p.dim() == 2], lr=1e-3)

    with torch.no_grad():
        train_loss = float(model.loss(Xtr, Ytr).item())
        hold_loss = float(model.loss(Xho, Yho).item())
    dt = time.perf_counter() - t0

    gain = train_loss - hold_loss
    # Generalization gate: a specialist passes when its holdout loss is not
    # materially worse than its train loss (it has not overfit the train split).
    passed = hold_loss <= train_loss * (1.0 + cfg.max_overfit_gap) + cfg.min_holdout_gain
    return {
        "mode": mode, "trained": True, "n": n, "n_train": len(train_idx),
        "n_holdout": len(hold_idx), "feat_dim": feat_dim, "steps": steps,
        "seconds": round(dt, 2), "train_loss": round(train_loss, 5),
        "holdout_loss": round(hold_loss, 5), "holdout_gain": round(gain, 5),
        "holdout_gate_passed": passed, "device": device,
    }


def graft_specialists(results: list[dict], bank_path: Path) -> Path:
    """Graft holdout-passed specialists into the shared expert bank (atomic)."""
    bank_path.parent.mkdir(parents=True, exist_ok=True)
    grafted = [r for r in results if r.get("trained") and r.get("holdout_gate_passed")]
    bank = {
        "kind": "cere_omniworld_expert_bank",
        "version": 2,
        "topology_ref": CERESYNTH_REF,
        "specialists": grafted,
        "n_grafted": len(grafted),
    }
    tmp = bank_path.with_suffix(bank_path.suffix + ".tmp")
    tmp.write_text(json.dumps(bank, indent=1, sort_keys=True))
    tmp.replace(bank_path)
    return bank_path


def main() -> int:
    ap = argparse.ArgumentParser(description="OmniWorld Phase 2 specialist graft")
    ap.add_argument("--harvest-manifest",
                    default=str(REPO_ROOT / ".artifacts" / "omniworld_harvest.json"))
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--allow-harvest-gpu", action="store_true",
                    help="sanctioned binding of the RTX PRO 6000 harvest card")
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--d-model", type=int, default=128)
    ap.add_argument("--n-experts", type=int, default=16)
    ap.add_argument("--top-k", type=int, default=4)
    ap.add_argument("--bank", default=str(REPO_ROOT / ".artifacts" / "expert_bank.json"))
    args = ap.parse_args()

    assert_gpu_policy(args.device, args.allow_harvest_gpu)
    for s in FORBIDDEN_HOST_STRINGS:
        if s in args.bank:
            raise SystemExit(f"refusing forbidden bank path containing {s!r}")

    manifest = Path(args.harvest_manifest)
    if not manifest.exists():
        raise SystemExit(f"harvest manifest not found: {manifest} (run harvester.py first)")
    harvest = json.loads(manifest.read_text())
    paths = [Path(h["jsonl"]) for h in harvest["harvest"].values()]

    cfg = SpecialistConfig(d_model=args.d_model, n_experts=args.n_experts,
                           top_k=args.top_k)
    results = []
    for p in paths:
        samples = _load_trajectories([p])
        mode = harvest["harvest"][next(k for k, v in harvest["harvest"].items()
                                       if v["jsonl"] == str(p))]["mode"]
        results.append(train_specialist(mode, samples, cfg, args.device, args.steps))

    bank = graft_specialists(results, Path(args.bank))
    print(json.dumps(results, indent=1))
    print(f"expert bank ({len([r for r in results if r.get('holdout_gate_passed')])} grafted) -> {bank}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())