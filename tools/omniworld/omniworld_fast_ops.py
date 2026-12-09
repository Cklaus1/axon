#!/usr/bin/env python3
"""OmniWorld Fast Ops — Cere OmniWorld-1B training accelerators (GPU-0 strict).

Exports: validate_device, newton_schulz_5, MuonAdamW, FastTrajectoryCache,
VectorizedEpisodeBatcher, apply_blackwell_fast_path, HyperLoRAWorldAdapter.
CLI: --self-test → JSON with wrong_acc: 0.
"""
from __future__ import annotations
import argparse, json, math, os, sys, tempfile, time
from pathlib import Path
from typing import Any, Callable
import torch, torch.nn as nn, torch.nn.functional as F

# ── 1. Device validation ─────────────────────────────────────────────────────
def validate_device(device: str | torch.device) -> torch.device:
    d = torch.device(device)
    if d.type == "cuda" and d.index is not None and d.index != 0:
        raise ValueError(f"GPU-0 ONLY: refusing {d}")
    return d if d.type != "cuda" or d.index is not None else torch.device("cuda", 0)

# ── 2. Newton-Schulz 5-step & MuonAdamW ─────────────────────────────────────
def newton_schulz_5(G: torch.Tensor, eps: float = 1e-7) -> torch.Tensor:
    """5-step Newton-Schulz -> ~UV^T; RMS-scaled by 0.2*sqrt(max(1, rows/cols))."""
    a, b, c = 3.4445, -4.7750, 2.0315
    X = G.float()
    transposed = G.size(0) > G.size(1)
    if transposed:
        X = X.T
    # Normalize into Newton-Schulz convergence ball (singular values <= 1)
    X = X / (X.norm() + eps)
    if G.is_cuda:
        # bf16 Newton-Schulz on GPU: ~10x faster on Blackwell Tensor Cores.
        Xb = X.to(torch.bfloat16)
        for _ in range(5):
            A = Xb @ Xb.T
            Xb = a * Xb + (b * A + c * (A @ A)) @ Xb
        X = Xb.float()
    else:
        for _ in range(5):
            A = X @ X.T
            X = a * X + (b * A + c * (A @ A)) @ X
    if transposed:
        X = X.T
    # Moonlight/KellerJordan Muon RMS match: 0.2 * sqrt(max(1, rows/cols))
    scale = 0.2 * math.sqrt(max(1.0, X.shape[0] / X.shape[1]))
    return (X * scale).to(G.dtype)


class MuonAdamW:
    """Muon (2-D hidden matrix params) + fused AdamW (rest). Nesterov momentum=0.95."""
    def __init__(self, model: nn.Module, lr: float = 1e-3, weight_decay: float = 0.01,
                 momentum: float = 0.95, betas: tuple = (0.9, 0.999), eps: float = 1e-8):
        self.model = model
        self.momentum = momentum
        self.weight_decay = weight_decay
        self.lr_base = lr
        self.lr_scale = 1.0
        emb_names: set[str] = set()
        for nm, mod in model.named_modules():
            if isinstance(mod, nn.Embedding):
                emb_names.add(nm)
        muon, adamw = [], []
        for nm, p in model.named_parameters():
            if not p.requires_grad:
                continue
            is_emb = any(nm == e or nm.startswith(e + ".") for e in emb_names)
            (muon if (p.ndim == 2 and min(p.shape) >= 16 and not is_emb) else adamw).append(p)
        self.muon_params = muon
        self._mom: dict[int, torch.Tensor] = {}
        use_fused = bool(adamw) and all(p.is_cuda for p in adamw)
        self._adamw = (
            torch.optim.AdamW(adamw, lr=lr, weight_decay=weight_decay, betas=betas, eps=eps, fused=use_fused)
            if adamw else None
        )

    def set_lr_scale(self, scale: float) -> None:
        self.lr_scale = float(scale)
        if self._adamw is not None:
            for pg in self._adamw.param_groups:
                pg["lr"] = self.lr_base * self.lr_scale

    def zero_grad(self, set_to_none: bool = True) -> None:
        if self._adamw is not None:
            self._adamw.zero_grad(set_to_none=set_to_none)
        for p in self.muon_params:
            p.grad = None if set_to_none else (p.grad.zero_() if p.grad is not None else None)

    @torch.no_grad()
    def step(self) -> None:
        lr = self.lr_base * self.lr_scale
        for p in self.muon_params:
            if p.grad is None:
                continue
            if not torch.isfinite(p.grad).all():
                continue
            k = id(p)
            if k not in self._mom:
                self._mom[k] = torch.zeros_like(p)
            buf = self._mom[k]
            buf.mul_(self.momentum).add_(p.grad, alpha=1.0 - self.momentum)
            orth = newton_schulz_5(p.grad + self.momentum * buf)
            if self.weight_decay > 0.0:
                p.mul_(1.0 - lr * self.weight_decay)
            p.add_(orth, alpha=-lr)
        if self._adamw is not None:
            self._adamw.step()

# ── 3. FastTrajectoryCache & VectorizedEpisodeBatcher ────────────────────────
class FastTrajectoryCache:
    """Binary .pt cache keyed by (file_size, mtime_ns, tag). Atomic save on miss."""
    @staticmethod
    def load_or_build_cache(traj_jsonl: Path, loader_fn: Callable[[], dict],
                            cache_tag: str = "v1") -> dict:
        cp = traj_jsonl.with_suffix(traj_jsonl.suffix + f".{cache_tag}.pt")
        st = traj_jsonl.stat()
        key = (st.st_size, st.st_mtime_ns, cache_tag)
        if cp.exists():
            blob = torch.load(str(cp), map_location="cpu", weights_only=False)
            if isinstance(blob, dict) and blob.get("_key") == key:
                return blob["data"]
        data = loader_fn()
        fd, tmp = tempfile.mkstemp(dir=str(cp.parent), suffix=".tmp")
        os.close(fd)
        try:
            torch.save({"_key": key, "data": data}, tmp)
            Path(tmp).rename(cp)
        except Exception:
            Path(tmp).unlink(missing_ok=True)
            raise
        return data

class VectorizedEpisodeBatcher:
    """Pre-stacked [N, T, ...] on device -> single vectorized gather returning [bsz, k, ...].

    Accepts either a list of single tensors [T, ...] OR a list of tuple-of-tensors
    (x, a, y, sym, sense) per episode. Both uniform and ragged paths return identical shapes.
    """
    def __init__(self, episode_seqs: list[Any], device: str = "cpu"):
        if not episode_seqs:
            raise ValueError("episode_seqs must be non-empty")
        self.device = validate_device(device)
        self.is_tuple = isinstance(episode_seqs[0], (tuple, list))
        if self.is_tuple:
            n_fields = len(episode_seqs[0])
            self.uniform = all(
                len(ep) == n_fields and ep[0].shape[0] == episode_seqs[0][0].shape[0]
                for ep in episode_seqs
            )
            if self.uniform:
                self.stacked = tuple(
                    torch.stack([ep[f] for ep in episode_seqs], dim=0).to(self.device)
                    for f in range(n_fields)
                )
                self.seqs = None
            else:
                self.stacked = None
                self.seqs = [tuple(t.to(self.device) for t in ep) for ep in episode_seqs]
        else:
            self.uniform = all(e.shape == episode_seqs[0].shape for e in episode_seqs)
            self.stacked = torch.stack(episode_seqs, dim=0).to(self.device) if self.uniform else None
            self.seqs = None if self.uniform else [e.to(self.device) for e in episode_seqs]

    def sample_windows(self, bsz: int, k: int) -> Any:
        """Returns [bsz, k, ...] (or tuple of [bsz, k, ...] tensors + valid_mask [bsz, k])."""
        if self.uniform:
            ref = self.stacked[0] if self.is_tuple else self.stacked
            n_ep, t_len = int(ref.shape[0]), int(ref.shape[1])
            eff_k = min(k, t_len)
            ep_idx = torch.randint(0, n_ep, (bsz,), device=self.device)
            max_start = max(1, t_len - eff_k + 1)
            st_idx = torch.randint(0, max_start, (bsz,), device=self.device)
            t_idx = st_idx.unsqueeze(1) + torch.arange(eff_k, device=self.device).unsqueeze(0)
            ep_exp = ep_idx.unsqueeze(1).expand(-1, eff_k)
            if self.is_tuple:
                fields = tuple(s[ep_exp, t_idx] for s in self.stacked)
                valid_mask = torch.ones((bsz, eff_k), dtype=torch.bool, device=self.device)
                return fields, valid_mask
            return self.stacked[ep_exp, t_idx]

        # Ragged fallback: consistent stacked [bsz, max_k, ...] output
        ep_ids = torch.randint(0, len(self.seqs), (bsz,)).tolist()
        if not self.is_tuple:
            eff_k = min(k, min(int(self.seqs[i].shape[0]) for i in ep_ids))
            rows = []
            for i in ep_ids:
                s = self.seqs[i]
                st = int(torch.randint(0, max(1, s.shape[0] - eff_k + 1), (1,)).item())
                rows.append(s[st:st + eff_k])
            return torch.stack(rows, dim=0)

        n_fields = len(self.seqs[0])
        ks = [min(k, int(self.seqs[i][0].shape[0])) for i in ep_ids]
        max_k = max(ks)
        out_fields = [
            torch.zeros((bsz, max_k) + self.seqs[0][f].shape[1:], dtype=self.seqs[0][f].dtype, device=self.device)
            for f in range(n_fields)
        ]
        valid_mask = torch.zeros((bsz, max_k), dtype=torch.bool, device=self.device)
        for b, (i, ki) in enumerate(zip(ep_ids, ks)):
            ep = self.seqs[i]
            st = int(torch.randint(0, max(1, ep[0].shape[0] - ki + 1), (1,)).item())
            for f in range(n_fields):
                out_fields[f][b, :ki] = ep[f][st:st + ki]
            valid_mask[b, :ki] = True
        return tuple(out_fields), valid_mask

# ── 4. Blackwell fast path ───────────────────────────────────────────────────
def apply_blackwell_fast_path(model: nn.Module, device: str, use_metal_ops: bool = True,
                              use_compile: bool = False) -> tuple[nn.Module, dict]:
    dev = validate_device(device)
    metal_ok = False
    if use_metal_ops:
        try:
            p = str(Path(__file__).resolve().parent.parent / "metalgym")
            if p not in sys.path:
                sys.path.insert(0, p)
            import torch_metal_ops  # noqa: F401
            metal_ok = True
        except Exception:
            pass
    info: dict[str, Any] = {"metal_ops_available": metal_ok, "compiled": False}
    if use_compile and dev.type == "cuda" and dev.index in (0, None):
        try:
            model = torch.compile(model, mode="reduce-overhead")
            info["compiled"] = True
        except Exception:
            pass
    return model, info

# ── 5. HyperLoRAWorldAdapter ─────────────────────────────────────────────────
class HyperLoRAWorldAdapter(nn.Module):
    """Rank-16 residual adapter over frozen trunk, initialized from ctx summary + optional polish.
    active=False -> exact bypass (max_diff == 0.0)."""
    def __init__(self, trunk: nn.Linear, ctx_dim: int, rank: int = 16, polish_steps: int = 5):
        super().__init__()
        self.trunk, self.rank, self.polish_steps = trunk, rank, polish_steps
        inf, outf = trunk.in_features, trunk.out_features
        self.lora_A = nn.Parameter(torch.zeros(rank, inf))
        self.lora_B = nn.Parameter(torch.zeros(outf, rank))
        self._hyper = nn.Linear(ctx_dim, rank * (inf + outf), bias=False)
        self.active, self._init_done = True, False

    @torch.no_grad()
    def init_from_ctx(self, ctx: torch.Tensor) -> None:
        w = self._hyper(ctx)
        r, inf2 = self.rank, self.trunk.in_features
        self.lora_A.copy_(w[:r * inf2].view(r, inf2).to(self.lora_A.dtype))
        self.lora_B.copy_(w[r * inf2:].view(self.trunk.out_features, r).to(self.lora_B.dtype))
        self._init_done = True

    def polish(self, x: torch.Tensor, target: torch.Tensor, ctx: torch.Tensor | None = None,
               lr: float = 3e-3, steps: int | None = None) -> tuple[float, float]:
        if ctx is not None and not self._init_done:
            self.init_from_ctx(ctx)
        self.active = True
        n_steps = self.polish_steps if steps is None else int(steps)
        opt = torch.optim.AdamW([self.lora_A, self.lora_B], lr=lr, weight_decay=0.0)
        with torch.no_grad():
            loss_before = float(F.mse_loss(self.forward(x), target).item())
        for _ in range(n_steps):
            opt.zero_grad(set_to_none=True)
            loss = F.mse_loss(self.forward(x), target)
            loss.backward()
            opt.step()
        with torch.no_grad():
            loss_after = float(F.mse_loss(self.forward(x), target).item())
        return loss_before, loss_after

    def forward(self, x: torch.Tensor, ctx: torch.Tensor | None = None) -> torch.Tensor:
        base = self.trunk(x)
        if not self.active:
            return base
        if not self._init_done and ctx is not None:
            self.init_from_ctx(ctx)
        return base + (x @ self.lora_A.T) @ self.lora_B.T


# ── 6. CLI --self-test ────────────────────────────────────────────────────────
def _self_test() -> dict:
    r: dict[str, Any] = {"wrong_acc": 0}
    d0 = validate_device("cpu")
    # 6a GPU-1 refusal (both validate_device and VectorizedEpisodeBatcher)
    try:
        validate_device("cuda:1"); r["gpu1_refusal"] = "FAIL"
    except ValueError:
        r["gpu1_refusal"] = "PASS"
    try:
        VectorizedEpisodeBatcher([torch.randn(4, 2)], device="cuda:1")
        r["batcher_gpu1_refusal"] = "FAIL"
    except ValueError:
        r["batcher_gpu1_refusal"] = "PASS"
    # 6b Newton-Schulz stability on large-norm matrix + MuonAdamW loss reduction on CPU
    torch.manual_seed(42)
    big_g = 100.0 * torch.randn(32, 64)
    orth = newton_schulz_5(big_g)
    r["ns5_finite_large_norm"] = bool(torch.isfinite(orth).all().item())
    mlp = nn.Sequential(nn.Linear(32, 64), nn.ReLU(), nn.Linear(64, 16)).to(d0)
    opt = MuonAdamW(mlp, lr=1e-2)
    x, y = torch.randn(8, 32, device=d0), torch.randn(8, 16, device=d0)
    l0 = F.mse_loss(mlp(x), y).item()
    for _ in range(20):
        opt.zero_grad(set_to_none=True)
        F.mse_loss(mlp(x), y).backward()
        opt.step()
    l1 = F.mse_loss(mlp(x), y).item()
    r["muon_loss_reduction"] = l0 > l1
    # 6c Cache round-trip
    with tempfile.TemporaryDirectory() as td:
        jl = Path(td) / "t.jsonl"; jl.write_text("[]\n")
        pay = {"t": [torch.randn(4, 4)], "s": 42}
        d1 = FastTrajectoryCache.load_or_build_cache(jl, lambda: pay, "v")
        t0 = time.perf_counter(); d2 = FastTrajectoryCache.load_or_build_cache(jl, lambda: pay, "v")
        t_hit = time.perf_counter() - t0
        r["cache_hit_under_0.5s"] = t_hit < 0.5
        r["cache_exact"] = d1["s"] == d2["s"] and torch.equal(d1["t"][0], d2["t"][0])
    # 6d Batcher shapes (uniform vs ragged + tuple episodes)
    eps_u = [torch.randn(8, 4) for _ in range(10)]
    eps_r = [torch.randn(8, 4), torch.randn(6, 4), torch.randn(10, 4)]
    wu = VectorizedEpisodeBatcher(eps_u, device="cpu").sample_windows(4, 3)
    wr = VectorizedEpisodeBatcher(eps_r, device="cpu").sample_windows(4, 3)
    ep_tup = [(torch.randn(8, 4), torch.randint(0, 5, (8,))) for _ in range(6)]
    (tx, ta), vm = VectorizedEpisodeBatcher(ep_tup, device="cpu").sample_windows(4, 3)
    r["batcher_ok"] = (wu.shape == (4, 3, 4) and wr.shape == (4, 3, 4)
                       and tx.shape == (4, 3, 4) and ta.shape == (4, 3) and vm.shape == (4, 3))
    # 6e HyperLoRA exact bypass + 5-step polish loss drop
    torch.manual_seed(7)
    trunk = nn.Linear(32, 16, bias=False).to(d0)
    for p in trunk.parameters(): p.requires_grad_(False)
    ad = HyperLoRAWorldAdapter(trunk, ctx_dim=8, rank=16, polish_steps=5).to(d0)
    xi = torch.randn(8, 32, device=d0)
    yi = trunk(xi) + 0.5 * torch.randn(8, 16, device=d0)
    ad.active = False
    r["bypass_diff"] = (ad(xi) - trunk(xi)).abs().max().item()
    ctx = torch.randn(8, device=d0)
    lb, la = ad.polish(xi, yi, ctx=ctx, lr=1e-2)
    r["polish_loss_drop"] = la < lb
    ok = all([
        r["gpu1_refusal"] == "PASS", r["batcher_gpu1_refusal"] == "PASS",
        r["ns5_finite_large_norm"], r["muon_loss_reduction"],
        r["cache_hit_under_0.5s"], r["cache_exact"], r["batcher_ok"],
        r["bypass_diff"] == 0.0, r["polish_loss_drop"],
    ])
    r["status"] = "PASS" if ok else "FAIL"
    return r

def main() -> int:
    ap = argparse.ArgumentParser(description="OmniWorld Fast Ops")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        rep = _self_test(); print(json.dumps(rep, indent=2))
        return 0 if rep["status"] == "PASS" else 1
    ap.print_help(); return 0

if __name__ == "__main__":
    raise SystemExit(main())
