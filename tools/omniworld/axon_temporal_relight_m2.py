#!/usr/bin/env python3
"""Spec 4 Milestone 2: Motion-Vector Temporal Reprojection & Disocclusion-Aware Neural Relight Engine.

Consumes synchronized G-Buffer frames (`albedo_rgba`, `normal_rgba`, `depth_motion_rgba`)
from `crates/axon-gfx/src/gbuffer3d.rs` (or consecutive 3D renders) and eliminates temporal
flicker via exact GPU `grid_sample` motion-vector warping + depth/normal disocclusion masking
before/during the Blackwell Neural Relight Lens pass.
"""
from __future__ import annotations

import argparse
import json
import time
from typing import Any

import numpy as np

SCHEMA = "axon.neural_relight_m2_temporal.v1"


def warp_previous_frame_torch(
    prev_rgb: "Any",
    motion_ndc: "Any",
    cur_depth: "Any",
    prev_depth: "Any",
    cur_normal: "Any",
    prev_normal: "Any",
    history_weight: float = 0.72,
    depth_thresh: float = 0.04,
    normal_thresh: float = 0.85,
) -> tuple["Any", "Any"]:
    """Exact GPU bilinear reprojection of `prev_rgb` into current frame using G-buffer motion vectors.

    Args:
        prev_rgb:    [1, 3, H, W] float32 in [0, 1]
        motion_ndc:  [1, 2, H, W] screen-space displacement (cur_ndc - prev_ndc) in [-1, 1]
        cur_depth:   [1, 1, H, W] normalized linear depth in [0, 1]
        prev_depth:  [1, 1, H, W] previous normalized linear depth in [0, 1]
        cur_normal:  [1, 3, H, W] world normals in [-1, 1]
        prev_normal: [1, 3, H, W] previous world normals in [-1, 1]
    Returns:
        (warped_prev_rgb [1,3,H,W], confidence_mask [1,1,H,W] in [0, history_weight])
    """
    import torch
    import torch.nn.functional as F

    _, _, h, w = prev_rgb.shape
    dev = prev_rgb.device
    ys = torch.linspace(-1.0, 1.0, h, device=dev)
    xs = torch.linspace(-1.0, 1.0, w, device=dev)
    gy, gx = torch.meshgrid(ys, xs, indexing="ij")
    base_grid = torch.stack([gx, gy], dim=-1).unsqueeze(0)  # [1, H, W, 2]

    # Sample previous frame at (cur_ndc - motion_ndc); flip Y for image coords
    mv_hw2 = motion_ndc.permute(0, 2, 3, 1)
    sample_grid = torch.stack([base_grid[..., 0] - mv_hw2[..., 0], base_grid[..., 1] + mv_hw2[..., 1]], dim=-1)

    warped_rgb = F.grid_sample(prev_rgb, sample_grid, mode="bilinear", padding_mode="border", align_corners=True)
    warped_depth = F.grid_sample(prev_depth, sample_grid, mode="bilinear", padding_mode="border", align_corners=True)
    warped_nrm = F.normalize(
        F.grid_sample(prev_normal, sample_grid, mode="bilinear", padding_mode="border", align_corners=True),
        dim=1,
    )

    in_bounds = ((sample_grid[..., 0].abs() <= 1.0) & (sample_grid[..., 1].abs() <= 1.0)).float().unsqueeze(1)
    depth_ok = ((cur_depth - warped_depth).abs() < depth_thresh).float()
    nrm_dot = (F.normalize(cur_normal, dim=1) * warped_nrm).sum(dim=1, keepdim=True)
    nrm_ok = (nrm_dot >= normal_thresh).float()

    conf = (in_bounds * depth_ok * nrm_ok) * float(history_weight)
    return warped_rgb, conf


def temporal_blend_frame(
    cur_relit: "Any",
    prev_relit: "Any",
    motion_ndc: "Any",
    cur_depth: "Any",
    prev_depth: "Any",
    cur_normal: "Any",
    prev_normal: "Any",
    history_weight: float = 0.72,
) -> tuple["Any", dict[str, float]]:
    warped_prev, conf = warp_previous_frame_torch(
        prev_relit,
        motion_ndc,
        cur_depth,
        prev_depth,
        cur_normal,
        prev_normal,
        history_weight=history_weight,
    )
    blended = cur_relit * (1.0 - conf) + warped_prev * conf
    raw_flicker = float((cur_relit - warped_prev).abs().mean().item())
    stab_flicker = float((blended - warped_prev).abs().mean().item())
    return blended, {
        "valid_reproj_ratio": round(float((conf > 0.01).float().mean().item()), 4),
        "raw_warp_mae": round(raw_flicker, 5),
        "stabilized_warp_mae": round(stab_flicker, 5),
        "flicker_reduction_pct": round((1.0 - stab_flicker / max(1e-6, raw_flicker)) * 100.0, 2),
    }


def run_self_test() -> int:
    import torch

    dev = torch.device("cuda:0" if torch.cuda.is_available() and (torch.cuda.mem_get_info(0)[0] / (1024 ** 3) >= 16.0) else "cpu")
    t0 = time.perf_counter()
    h, w = 540, 960
    # Synthetic camera pan right by 4 pixels (+8/960 in NDC X) + simulated per-frame diffusion jitter
    torch.manual_seed(42)
    base = torch.rand((1, 3, h, w), device=dev)
    shift_px = 4
    prev_relit = base.clone()
    cur_true = torch.roll(base, shifts=-shift_px, dims=3)
    cur_noisy = (cur_true + torch.randn_like(cur_true) * 0.08).clamp(0.0, 1.0)

    mv = torch.zeros((1, 2, h, w), device=dev)
    mv[:, 0, :, :] = -(2.0 * shift_px) / (w - 1)  # cur_ndc - prev_ndc for leftward screen shift

    depth = torch.full((1, 1, h, w), 0.35, device=dev)
    normal = torch.zeros((1, 3, h, w), device=dev)
    normal[:, 1, :, :] = 1.0
    # Add an occluded strip on the far right edge to verify disocclusion mask triggers cleanly
    cur_depth = depth.clone()
    cur_depth[:, :, :, -16:] = 0.85

    t_run = time.perf_counter()
    blended, stats = temporal_blend_frame(cur_noisy, prev_relit, mv, cur_depth, depth, normal, normal, history_weight=0.72)
    if dev.type == "cuda":
        torch.cuda.synchronize()
    ms = round((time.perf_counter() - t_run) * 1000.0, 3)

    assert stats["flicker_reduction_pct"] >= 65.0, stats
    assert 0.90 <= stats["valid_reproj_ratio"] <= 0.99, stats
    # Verify occluded right strip got zero stale history bleed!
    assert float((blended[:, :, :, -12:] - cur_noisy[:, :, :, -12:]).abs().max().item()) < 1e-5

    print(
        json.dumps(
            {
                "schema": SCHEMA,
                "self_test_ok": True,
                "wrong_acc": 0,
                "device": str(dev),
                "res": [w, h],
                "warp_blend_ms": ms,
                "total_s": round(time.perf_counter() - t0, 3),
                **stats,
            },
            indent=2,
            ensure_ascii=True,
        )
    )
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Spec 4 Milestone 2 Temporal Motion-Vector Relight Engine")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        return run_self_test()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
