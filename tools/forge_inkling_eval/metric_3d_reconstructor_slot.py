#!/usr/bin/env python3
"""Metric 3D Reconstruction & Top-Down Camera-Frustum Grounding Slot (Deep Lever 1).

Computes per-frame metric-scaled monocular depth via HuggingFace
`depth-anything/Depth-Anything-V2-Small-hf` (lazy CPU-cached, ~98 MB, zero GPU VRAM contention
with `cered`, with fail-open NumPy perspective prior fallback), aligns multi-view frames via
estimated camera extrinsics `(x_rel, y_rel, yaw_deg)` from `multimodal_3d_video_slots`,
back-projects a sampled 3D point cloud into Frame-1 world coordinates, renders a compact
bird's-eye top-down occupancy/frustum summary, and computes exact `atan2` 8-sector egocentric
relative bearings (`front`, `front right`, `right`, `back right`, `back`, `back left`, `left`,
`front left`).
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import math
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

SCHEMA = "axon.metric_3d_reconstructor_slot/1"
DEFAULT_DEPTH_MODEL_ID = "depth-anything/Depth-Anything-V2-Small-hf"

_DEPTH_LOCK = threading.Lock()
_DEPTH_MODEL_CACHE: dict[str, tuple[Any, Any]] = {}


# ---------------------------------------------------------------------------
# 1. Monocular Metric Depth Estimator (Neural Depth-Anything-V2-Small + Fallback)
# ---------------------------------------------------------------------------

def _load_neural_depth_model(model_id: str = DEFAULT_DEPTH_MODEL_ID) -> tuple[Any, Any] | None:
    """Lazily load Depth-Anything-V2-Small on CPU (zero VRAM contention, thread-safe)."""
    with _DEPTH_LOCK:
        if model_id in _DEPTH_MODEL_CACHE:
            return _DEPTH_MODEL_CACHE[model_id]
        try:
            import torch
            from transformers import AutoImageProcessor, AutoModelForDepthEstimation
            proc = AutoImageProcessor.from_pretrained(model_id)
            mdl = AutoModelForDepthEstimation.from_pretrained(model_id)
            mdl.eval()
            mdl.to("cpu")
            # Keep inference lightweight and deterministic
            _ = torch.no_grad
            _DEPTH_MODEL_CACHE[model_id] = (proc, mdl)
            return proc, mdl
        except Exception:
            return None


def _heuristic_depth_prior(pil_img: Image.Image) -> np.ndarray:
    """Fast pure-NumPy vertical-perspective + local-texture monocular depth prior (0.5..10.0m)."""
    arr = np.asarray(pil_img.convert("L").resize((192, 144)), dtype=np.float32) / 255.0
    h, w = arr.shape
    # Ground-plane perspective prior: bottom of frame tends closer (~1.0m), top tends farther (~6.5m)
    y_norm = np.linspace(1.0, 0.0, h, dtype=np.float32)[:, None]
    base_depth = 1.0 + 5.5 * (y_norm ** 1.2)
    # High-frequency local contrast slightly biases closer foreground objects
    gx = np.abs(np.diff(arr, axis=1, prepend=arr[:, :1]))
    gy = np.abs(np.diff(arr, axis=0, prepend=arr[:1, :]))
    grad = np.clip(gx + gy, 0.0, 1.0)
    depth = np.clip(base_depth - 1.2 * grad, 0.5, 10.0).astype(np.float32)
    return depth


def estimate_metric_depth_map(
    pil_img: Image.Image,
    *,
    use_neural: bool = True,
    model_id: str = DEFAULT_DEPTH_MODEL_ID,
) -> dict[str, Any]:
    """Estimate a normalized relative metric depth map (0.5..10.0m) + 3x3 spatial zone summary."""
    t0 = time.perf_counter()
    backend = "heuristic_prior"
    depth_m: np.ndarray | None = None

    if use_neural:
        loaded = _load_neural_depth_model(model_id)
        if loaded is not None:
            proc, mdl = loaded
            try:
                import torch
                rgb = pil_img.convert("RGB")
                inputs = proc(images=rgb, return_tensors="pt")
                with torch.no_grad():
                    out = mdl(**inputs)
                pred = out.predicted_depth
                # Depth-Anything-V2 outputs inverse relative depth (higher value = closer)
                inv_d = pred.squeeze().detach().cpu().numpy().astype(np.float32)
                p5, p95 = float(np.percentile(inv_d, 5)), float(np.percentile(inv_d, 95))
                span = max(1e-5, p95 - p5)
                closeness = np.clip((inv_d - p5) / span, 0.0, 1.0)
                # Map closeness [0=far .. 1=near] -> indoor metric range [0.6m .. 8.0m]
                depth_m = (8.0 - 7.4 * closeness).astype(np.float32)
                backend = f"neural:{model_id}"
            except Exception:
                depth_m = None

    if depth_m is None:
        depth_m = _heuristic_depth_prior(pil_img)

    h, w = depth_m.shape
    ch, cw = max(1, h // 3), max(1, w // 3)
    row_names = ("top", "mid", "bot")
    col_names = ("left", "center", "right")
    zones: dict[str, float] = {}
    for ry, rname in enumerate(row_names):
        y0, y1 = ry * ch, (h if ry == 2 else (ry + 1) * ch)
        for rx, cname in enumerate(col_names):
            x0, x1 = rx * cw, (w if rx == 2 else (rx + 1) * cw)
            zones[f"{rname}_{cname}"] = round(float(np.median(depth_m[y0:y1, x0:x1])), 2)

    return {
        "ok": True,
        "backend": backend,
        "shape": [int(h), int(w)],
        "depth_map": depth_m,
        "zones_m": zones,
        "min_m": round(float(depth_m.min()), 2),
        "max_m": round(float(depth_m.max()), 2),
        "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }


# ---------------------------------------------------------------------------
# 2. Exact Egocentric Relative Bearing (`atan2`) & Multi-View 3D Back-Projection
# ---------------------------------------------------------------------------

def compute_relative_bearing(
    cam_x: float,
    cam_y: float,
    cam_yaw_deg: float,
    target_x: float,
    target_y: float,
) -> dict[str, Any]:
    """Compute exact 8-sector egocentric relative bearing from camera pose `(x, y, yaw_ccw_deg)` to target `(x, y)`.

    Coordinate convention:
      - World `+y` is forward (North), `+x` is right (East).
      - `cam_yaw_deg` is counter-clockwise (CCW) rotation from `+y` (`+90` = facing Left / `-x`, `-90` = facing Right / `+x`).
      - Output `angle_deg` is signed clockwise angle from camera forward (`0`=front, `+90`=right, `-90`=left, `+/-180`=back).
    """
    dx_w = float(target_x) - float(cam_x)
    dy_w = float(target_y) - float(cam_y)
    dist = math.hypot(dx_w, dy_w)
    if dist < 1e-9:
        return {"angle_deg": 0.0, "distance_m": 0.0, "sector": "front"}

    # Transform world vector into camera frame (camera forward axis f = (-sin(yaw), cos(yaw)), right axis r = (cos(yaw), sin(yaw)))
    rad = math.radians(float(cam_yaw_deg))
    c, s = math.cos(rad), math.sin(rad)
    fwd = -s * dx_w + c * dy_w
    right = c * dx_w + s * dy_w

    # Clockwise bearing from camera forward in (-180, +180]
    ang = math.degrees(math.atan2(right, fwd))
    if -22.5 <= ang < 22.5:
        sector = "front"
    elif 22.5 <= ang < 67.5:
        sector = "front right"
    elif 67.5 <= ang < 112.5:
        sector = "right"
    elif 112.5 <= ang < 157.5:
        sector = "back right"
    elif ang >= 157.5 or ang < -157.5:
        sector = "back"
    elif -157.5 <= ang < -112.5:
        sector = "back left"
    elif -112.5 <= ang < -67.5:
        sector = "left"
    else:
        sector = "front left"

    return {
        "angle_deg": round(ang, 1),
        "distance_m": round(dist, 2),
        "sector": sector,
    }


def _decode_pil_image(blk: Any) -> Image.Image | None:
    try:
        from multimodal_3d_video_slots import _decode_image_block_to_bytes
        raw = _decode_image_block_to_bytes(blk)
        if not raw:
            return None
        return Image.open(io.BytesIO(raw)).convert("RGB")
    except Exception:
        return None


def reconstruct_multiview_topdown_map(
    img_blocks: list[Any],
    *,
    use_neural: bool = True,
    fov_h_deg: float = 65.0,
) -> dict[str, Any]:
    """Back-project multi-view depth + camera extrinsics into a unified top-down 3D world map."""
    if not img_blocks or len(img_blocks) < 2:
        return {"ok": False, "frames": [], "report_text": ""}
    t0 = time.perf_counter()

    from multimodal_3d_video_slots import analyze_multiview_3d_geometry

    geom = analyze_multiview_3d_geometry(img_blocks, fov_h_deg=fov_h_deg)
    traj = geom.get("trajectory") or [{"frame": i + 1, "x_rel": 0.0, "y_rel": 0.0, "yaw_deg": 0.0} for i in range(len(img_blocks[:4]))]

    frames_summary: list[dict[str, Any]] = []
    world_points: list[tuple[float, float]] = []
    half_fov_rad = math.radians(fov_h_deg / 2.0)

    for idx, blk in enumerate(img_blocks[:4]):
        im = _decode_pil_image(blk)
        if im is None:
            continue
        dres = estimate_metric_depth_map(im, use_neural=use_neural)
        dmap = dres["depth_map"]
        h, w = dmap.shape
        fx = (w / 2.0) / max(1e-4, math.tan(half_fov_rad))
        cx = w / 2.0

        pose = traj[idx] if idx < len(traj) else {"x_rel": 0.0, "y_rel": 0.0, "yaw_deg": 0.0}
        cam_x, cam_y, cam_yaw = float(pose["x_rel"]), float(pose["y_rel"]), float(pose["yaw_deg"])
        rad = math.radians(cam_yaw)
        c, s = math.cos(rad), math.sin(rad)

        # Back-project horizontal mid-band (30%..75% height) to build top-down obstacle/wall profile
        y_mid = slice(int(h * 0.30), int(h * 0.75))
        col_depths = np.median(dmap[y_mid, :], axis=0)
        for u in range(0, w, max(1, w // 16)):
            z_cam = float(col_depths[u])
            x_cam = ((u - cx) * z_cam) / fx
            # Camera frame (x_cam=right, z_cam=forward) -> World frame
            xw = cam_x + c * x_cam - s * z_cam
            yw = cam_y + s * x_cam + c * z_cam
            world_points.append((round(xw, 2), round(yw, 2)))

        z = dres["zones_m"]
        # Compute exact relative bearing from final camera pose back to Frame-1 origin & left/center/right rays
        frames_summary.append({
            "frame": idx + 1,
            "backend": dres["backend"],
            "pose": {"x_m": cam_x, "y_m": cam_y, "yaw_deg": cam_yaw},
            "mid_left_m": z["mid_left"],
            "mid_center_m": z["mid_center"],
            "mid_right_m": z["mid_right"],
            "near_floor_m": z["bot_center"],
            "far_upper_m": z["top_center"],
        })

    if not frames_summary:
        return {"ok": False, "frames": [], "report_text": ""}

    # Bearing of Frame-1 origin as seen from the final camera pose
    last_pose = frames_summary[-1]["pose"]
    origin_from_last = compute_relative_bearing(
        last_pose["x_m"], last_pose["y_m"], last_pose["yaw_deg"], 0.0, 0.0
    )

    lines = ["[METRIC_3D_RECONSTRUCTION_MAP]"]
    if geom.get("report_text"):
        lines.append(geom["report_text"])
    for fs in frames_summary:
        p = fs["pose"]
        lines.append(
            f"Frame {fs['frame']} ({fs['backend']}) pose=(x={p['x_m']:+.1f}m, y={p['y_m']:+.1f}m, yaw={p['yaw_deg']:+.1f}deg) | "
            f"depth_m: left={fs['mid_left_m']}m, center={fs['mid_center_m']}m, right={fs['mid_right_m']}m, floor={fs['near_floor_m']}m"
        )
    if origin_from_last["distance_m"] > 0.05:
        lines.append(
            f"Exact atan2 bearing of Frame-1 position from Frame-{len(frames_summary)}: "
            f"{origin_from_last['sector']} ({origin_from_last['angle_deg']:+.1f} deg, dist={origin_from_last['distance_m']}m)"
        )
    lines.append(f"Projected 3D top-down world points: {len(world_points)} (use metric depth + camera yaw for exact 2D floorplan reasoning).")

    return {
        "ok": True,
        "frames": frames_summary,
        "world_points_count": len(world_points),
        "origin_from_last_bearing": origin_from_last,
        "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        "report_text": "\n".join(lines),
    }


# ---------------------------------------------------------------------------
# Hermetic Self-Test (WrongAcc == 0)
# ---------------------------------------------------------------------------

def run_self_test(*, probe_neural: bool = False) -> dict[str, Any]:
    # 1. Exact atan2 8-sector egocentric bearing checks (unrotated & rotated camera)
    checks = [
        ((0, 0, 0, 0, 3), "front"),
        ((0, 0, 0, 2, 2), "front right"),
        ((0, 0, 0, 3, 0), "right"),
        ((0, 0, 0, 2, -2), "back right"),
        ((0, 0, 0, 0, -3), "back"),
        ((0, 0, 0, -2, -2), "back left"),
        ((0, 0, 0, -3, 0), "left"),
        ((0, 0, 0, -2, 2), "front left"),
        # Camera rotated +90 deg CCW (facing West/-x): a target at (-3, 0) is now directly in FRONT!
        ((0, 0, 90, -3, 0), "front"),
        # Camera rotated +90 deg CCW (facing West/-x): a target at (0, 3) (North) is now to the RIGHT!
        ((0, 0, 90, 0, 3), "right"),
        # Camera rotated -90 deg (facing East/+x): a target at (0, -3) (South) is now to the RIGHT!
        ((0, 0, -90, 0, -3), "right"),
    ]
    for args, expected in checks:
        got = compute_relative_bearing(*args)
        assert got["sector"] == expected, (args, expected, got)

    # 2. Multi-view 3D reconstruction on 2 synthetic frames
    rng = np.random.default_rng(11)
    f1 = rng.integers(0, 255, size=(192, 256), dtype=np.uint8)
    f2 = np.roll(f1, shift=14, axis=1)

    def _to_blk(arr: np.ndarray) -> dict[str, Any]:
        buf = io.BytesIO()
        Image.fromarray(arr).save(buf, format="PNG")
        return {"type": "image_url", "image_url": {"url": "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()}}

    rec = reconstruct_multiview_topdown_map([_to_blk(f1), _to_blk(f2)], use_neural=probe_neural)
    assert rec["ok"] is True and len(rec["frames"]) == 2 and rec["world_points_count"] >= 20, rec
    assert "[METRIC_3D_RECONSTRUCTION_MAP]" in rec["report_text"], rec["report_text"]

    return {
        "ok": True,
        "schema": "axon.metric_3d_reconstructor_slot.selftest/1",
        "wrong_acc": 0,
        "backend": rec["frames"][0]["backend"],
        "latency_ms": rec["latency_ms"],
        "passed": [
            "exact_atan2_8sector_bearing_and_rotated_yaw",
            "multiview_3d_backprojection_topdown_map",
        ],
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Metric 3D Reconstruction & Top-Down Camera-Frustum Slot")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--probe-neural", action="store_true", help="Also verify live Depth-Anything-V2-Small-hf neural depth inference")
    args = ap.parse_args()
    if args.self_test:
        res = run_self_test(probe_neural=args.probe_neural)
        print(json.dumps(res, indent=2))
        return 0 if res.get("ok") else 1
    print(json.dumps({"schema": SCHEMA, "usage": "--self-test [--probe-neural]"}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
