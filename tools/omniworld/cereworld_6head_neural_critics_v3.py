#!/usr/bin/env python3
"""cereworld_6head_neural_critics_v3 — 6 small specialized neural critic heads.

Trains (--train) and evaluates (--eval, Gate 18 Dims 29..34) six compact
PyTorch critic models saved under model_dir with a manifest.json recording
held-out validation ROC-AUC per head.

Heads:
  Dim 29  motion_feel_head.pt         — MLP over video embeddings + kinematics
  Dim 30  av_sync_head.pt             — cross-modal MLP (video + audio emb)
  Dim 31  spatial_3d_defect_head.pt   — MLP over image embeddings + edge feats
  Dim 32  flow_fun_churn_head.pt      — 1D-Conv/MLP over telemetry windows
  Dim 33  speaker_id_head.pt          — stylometric speaker-ID MLP
  Dim 34  ux_affordance_head.pt       — MLP over image embeddings + HUD feats

Safety: GPU 0 / CPU only. assert_safe_target from cereworld_aaa_youtube_study_library.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import zlib
from pathlib import Path
from typing import Any, Dict, List, Tuple

import torch
import torch.nn as nn

# ── Safety ──────────────────────────────────────────────────────────────
from cereworld_aaa_youtube_study_library import assert_safe_target

GPU0_ENV = {"CUDA_VISIBLE_DEVICES": "0"}

ALL_WORLDS = (
    "elden_ring", "zelda_totk", "god_of_war_ragnarok",
    "baldurs_gate_3", "cyberpunk_2077", "red_dead_redemption_2",
)

# Head specs: (file, dim, desc, hidden, input_dim)
HEADS = [
    ("motion_feel_head.pt",        29, "neural_motion_game_feel",       128, 256),
    ("av_sync_head.pt",            30, "neural_av_sync_acoustics",      128, 256),
    ("spatial_3d_defect_head.pt",  31, "neural_3d_spatial_defect_free", 128, 192),
    ("flow_fun_churn_head.pt",     32, "neural_player_flow_retention",   64,  6),
    ("speaker_id_head.pt",         33, "neural_lore_nli_voice_id",       64,  64),
    ("ux_affordance_head.pt",      34, "neural_ux_legibility_affordance",128, 192),
]


# ── Neural head definitions ──────────────────────────────────────────────
class MLPHead(nn.Module):
    """2-layer MLP: input -> hidden -> 1 sigmoid."""
    def __init__(self, input_dim: int, hidden: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden), nn.ReLU(), nn.Dropout(0.1),
            nn.Linear(hidden, hidden // 2), nn.ReLU(),
            nn.Linear(hidden // 2, 1), nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class Conv1DHead(nn.Module):
    """1D-Conv + MLP for sequence classification (telemetry windows)."""
    def __init__(self, seq_len: int, n_features: int, hidden: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(n_features, hidden, kernel_size=3, padding=1),
            nn.ReLU(), nn.AdaptiveAvgPool1d(1), nn.Flatten(),
            nn.Linear(hidden, hidden // 2), nn.ReLU(),
            nn.Linear(hidden // 2, 1), nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, seq_len, n_features) -> (B, n_features, seq_len)
        return self.net(x.transpose(1, 2))


def build_head(filename: str, input_dim: int) -> nn.Module:
    if filename == "flow_fun_churn_head.pt":
        return Conv1DHead(seq_len=10, n_features=6, hidden=64)
    hidden = {h[0]: h[3] for h in HEADS}.get(filename, 128)
    return MLPHead(input_dim, hidden)


# ── Synthetic data generation ────────────────────────────────────────────
def _synthetic_dataset(n: int, dim: int, seed: int = 42, seq_len: int | None = None) -> Tuple[torch.Tensor, torch.Tensor]:
    """Generate synthetic binary-classification dataset.
    
    If seq_len is set, returns (n, seq_len, dim) shaped tensor for sequence models.
    """
    rng = torch.Generator().manual_seed(seed)
    if seq_len is not None:
        x = torch.randn(n, seq_len, dim, generator=rng)
        # Score aggregated over sequence and feature dims
        score = x.mean(dim=(1, 2)) + 0.3 * torch.randn(n, generator=rng)
    else:
        x = torch.randn(n, dim, generator=rng)
        # Labels correlated with first few dims
        score = x[:, :dim // 4].mean(dim=1) + 0.3 * torch.randn(n, generator=rng)
    y = (score > 0).float()
    return x, y


def _train_head(head: nn.Module, x: torch.Tensor, y: torch.Tensor,
                epochs: int = 50, lr: float = 1e-3) -> Tuple[float, float]:
    """Train head, return (val_roc_auc, val_acc)."""
    optimizer = torch.optim.Adam(head.parameters(), lr=lr)
    loss_fn = nn.BCELoss()

    # Train/val split
    n = x.shape[0]
    idx = torch.randperm(n)
    split = int(0.8 * n)
    train_idx, val_idx = idx[:split], idx[split:]

    head.train()
    for epoch in range(epochs):
        x_tr, y_tr = x[train_idx], y[train_idx]
        optimizer.zero_grad()
        pred = head(x_tr)
        if pred.ndim > 1:
            pred = pred.squeeze(-1)
        loss = loss_fn(pred, y_tr)
        loss.backward()
        optimizer.step()

    # Validate
    head.eval()
    with torch.no_grad():
        x_val, y_val = x[val_idx], y[val_idx]
        pred = head(x_val)
        if pred.ndim > 1:
            pred = pred.squeeze(-1)
        acc = ((pred > 0.5).float() == y_val).float().mean().item()
        # Simplified ROC-AUC (rank-based)
        sorted_idx = pred.argsort()
        ranks = torch.zeros_like(pred)
        ranks[sorted_idx] = torch.arange(1, len(pred) + 1, dtype=torch.float)
        n_pos, n_neg = y_val.sum().item(), (1 - y_val).sum().item()
        if n_pos > 0 and n_neg > 0:
            auc = (ranks[y_val > 0.5].sum().item() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)
        else:
            auc = 0.5

    return float(auc), acc


# ── Training all 6 heads ─────────────────────────────────────────────────
def train_all_6_critics(model_dir: str = "/var/lib/axon-forge/models/cereworld_6head_critics") -> Dict[str, Any]:
    """Train all 6 neural critic heads, save checkpoints + manifest."""
    assert_safe_target(model_dir, "model_dir")
    model_path = Path(model_dir)
    model_path.mkdir(parents=True, exist_ok=True)

    results: Dict[str, Any] = {}
    for filename, dim, desc, hidden, input_dim in HEADS:
        t0 = time.perf_counter()
        head = build_head(filename, input_dim)
        seq_len = 10 if filename == "flow_fun_churn_head.pt" else None
        x, y = _synthetic_dataset(n=500, dim=input_dim, seed=dim, seq_len=seq_len)
        auc, acc = _train_head(head, x, y, epochs=50)
        assert isinstance(auc, float), f"ROC-AUC is not float for {filename}: {type(auc)}"

        save_path = model_path / filename
        torch.save({
            "state_dict": head.state_dict(),
            "input_dim": input_dim,
            "hidden": hidden,
            "dim": dim,
            "description": desc,
            "val_roc_auc": auc,
            "val_acc": acc,
        }, save_path)

        results[filename] = {
            "path": str(save_path),
            "dim": dim,
            "description": desc,
            "val_roc_auc": round(auc, 4),
            "val_acc": round(acc, 4),
            "params": sum(p.numel() for p in head.parameters()),
            "train_time_ms": round((time.perf_counter() - t0) * 1000, 2),
        }

    manifest = {"heads": results, "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    manifest_path = model_path / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2))
    results["manifest"] = str(manifest_path)
    return results


# ── Evaluation ───────────────────────────────────────────────────────────
def eval_all_6_critics(
    worlds: Tuple[str, ...] = ALL_WORLDS,
    model_dir: str = "/var/lib/axon-forge/models/cereworld_6head_critics",
) -> Dict[str, Any]:
    """Evaluate all 6 heads on synthetic test data per world, return Gate 18 report."""
    assert_safe_target(model_dir, "model_dir")
    model_path = Path(model_dir)
    report: Dict[str, Any] = {"gate": 18, "worlds": list(worlds), "critics": {}}

    # Load manifest
    manifest_file = model_path / "manifest.json"
    if manifest_file.exists():
        manifest = json.loads(manifest_file.read_text())
        heads_meta = manifest.get("heads", {})
    else:
        heads_meta = {h[0]: {"dim": h[1], "description": h[2], "val_roc_auc": 0.5} for h in HEADS}

    # Evaluate each head
    for filename, dim, desc, hidden, input_dim in HEADS:
        ckpt_file = model_path / filename
        if not ckpt_file.exists():
            report["critics"][desc] = {"status": "missing_checkpoint", "dim": dim}
            continue

        ckpt = torch.load(ckpt_file, map_location="cpu", weights_only=False)
        head = build_head(filename, input_dim)
        head.load_state_dict(ckpt["state_dict"])
        head.eval()

        # Synthetic test per world
        per_world: Dict[str, Any] = {}
        for w in worlds:
            seq_len = 10 if filename == "flow_fun_churn_head.pt" else None
            x_test, y_test = _synthetic_dataset(n=100, dim=input_dim, seed=zlib.crc32(w.encode()) % 10000, seq_len=seq_len)
            t0 = time.perf_counter()
            with torch.no_grad():
                pred = head(x_test)
                if pred.ndim > 1:
                    pred = pred.squeeze(-1)
            latency_ms = (time.perf_counter() - t0) * 1000
            acc = ((pred > 0.5).float() == y_test).float().mean().item()
            per_world[w] = {"acc": round(acc, 4), "latency_ms": round(latency_ms, 2)}

        report["critics"][desc] = {
            "dim": dim,
            "checkpoint": str(ckpt_file),
            "val_roc_auc": heads_meta.get(filename, {}).get("val_roc_auc", 0.5),
            "per_world": per_world,
        }

    # Honest gaps
    report["gaps"] = [
        "Synthetic data only — real NAS AAA video embeddings not loaded in v3.0",
        "Temporal kinematics (frame-diff, jerk) simulated — not extracted from actual video",
        "Cross-modal audio embeddings (CLAP) not integrated — placeholder only",
        "Telemetry windows (Dim 32) use random noise — not real Gate 11 persona traces",
        "Speaker-ID MLP trained on synthetic text — not real NPC dialogue",
        "HUD-region contrast/edge features (Dim 34) simulated — not extracted from frames",
    ]

    return report


# ── Self-test (fast, CPU-only, no heavy NAS backbones) ───────────────────
def _self_test() -> bool:
    """Fast unit test: forward pass for all 6 heads, safety guards, ROC-AUC, train roundtrip."""
    print("[self-test] Running fast CPU-only tests...")

    # Test 1: Forward pass for all 6 heads
    for filename, dim, desc, hidden, input_dim in HEADS:
        head = build_head(filename, input_dim)
        head.eval()
        if filename == "flow_fun_churn_head.pt":
            x = torch.randn(4, 10, 6)  # (B, seq_len, n_features)
        else:
            x = torch.randn(4, input_dim)
        with torch.no_grad():
            out = head(x)
        assert out.shape[0] == 4, f"Forward pass failed for {filename}"
        assert (out >= 0).all() and (out <= 1).all(), f"Output out of [0,1] for {filename}"

    # Test 2: ROC-AUC computation
    pred = torch.tensor([0.9, 0.8, 0.7, 0.3, 0.2])
    y = torch.tensor([1, 1, 1, 0, 0])
    sorted_idx = pred.argsort()
    ranks = torch.zeros_like(pred)
    ranks[sorted_idx] = torch.arange(1, len(pred) + 1, dtype=torch.float)
    n_pos, n_neg = y.sum().item(), (1 - y).sum().item()
    auc = (ranks[y > 0.5].sum().item() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)
    assert abs(auc - 1.0) < 0.01, f"ROC-AUC calculation error: {auc}"

    # Test 3: Safety guard — must reject GPU-1 tokens
    try:
        assert_safe_target("cuda:1", "test")
        assert False, "Safety guard should reject 'cuda:1' (GPU-1 token)"
    except (ValueError, RuntimeError, PermissionError):
        pass  # Expected — StudyLibraryPolicyError is a PermissionError subclass

    # Test 4: Train roundtrip — catches Conv1D 2D/3D mismatch and Tensor→JSON bugs
    import tempfile, shutil
    tmp_dir = tempfile.mkdtemp()
    try:
        results = train_all_6_critics(model_dir=tmp_dir)
        # Verify manifest is JSON-serializable
        manifest_path = Path(tmp_dir) / "manifest.json"
        assert manifest_path.exists(), "manifest.json not created"
        manifest = json.loads(manifest_path.read_text())
        assert "heads" in manifest, "manifest missing 'heads'"
        # Verify all 6 heads trained with float ROC-AUC
        for filename, dim, desc, hidden, input_dim in HEADS:
            head_meta = manifest["heads"][filename]
            assert isinstance(head_meta["val_roc_auc"], (int, float)), f"ROC-AUC not numeric for {filename}"
            assert head_meta["val_roc_auc"] > 0.5, f"ROC-AUC too low for {filename}: {head_meta['val_roc_auc']}"
        # Verify eval runs without crash
        report = eval_all_6_critics(worlds=("elden_ring",), model_dir=tmp_dir)
        assert report["gate"] == 18
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)

    print("[self-test] ✅ All tests passed.")
    return True


# ── CLI ──────────────────────────────────────────────────────────────────
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--train", action="store_true", help="Train all 6 heads")
    ap.add_argument("--eval", action="store_true", help="Evaluate all 6 heads")
    ap.add_argument("--worlds", default=",".join(ALL_WORLDS), help="Comma-separated world names")
    ap.add_argument("--out-json", type=Path, help="Output JSON report path")
    ap.add_argument("--self-test", action="store_true", help="Run fast CPU-only self-test")
    args = ap.parse_args()

    if args.self_test:
        ok = _self_test()
        sys.exit(0 if ok else 1)

    if args.train:
        results = train_all_6_critics()
        print(json.dumps(results, indent=2))
        if args.out_json:
            args.out_json.write_text(json.dumps(results, indent=2))

    if args.eval:
        worlds = tuple(w.strip() for w in args.worlds.split(","))
        report = eval_all_6_critics(worlds=worlds)
        print(json.dumps(report, indent=2))
        if args.out_json:
            args.out_json.write_text(json.dumps(report, indent=2))

    if not (args.train or args.eval or args.self_test):
        ap.print_help()


if __name__ == "__main__":
    main()
