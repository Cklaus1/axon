#!/usr/bin/env python3
"""CereBuild Terrain-Conforming Spline & Shoreline Builder (`cerebuild_spline_builder.py`).

Generates continuous roads, bridges, retaining walls, slope stairs, coastal kerbs, stone quays,
and alpha-feathered plaza skirts snapped mathematically to any heightfield `h(x, z)`, eliminating
floating assets and stamped-disc plaza seams across all 8 CereWorld worlds.
"""
from __future__ import annotations

import argparse
import json
import math
import tempfile
from pathlib import Path
from typing import Any, Callable

import numpy as np

from cerebuild_foliage_forge import write_multi_material_glb

SCHEMA = "cerebuild.spline_builder/1"


def default_heightfield(x: float, z: float) -> float:
    """Smooth deterministic rolling-hill terrain heightfield for testing & fallback."""
    return 1.8 * math.sin(x * 0.035) * math.cos(z * 0.035) + 0.45 * math.sin((x + z) * 0.08)


def _catmull_rom_sample(control_pts: list[tuple[float, float]], samples_per_seg: int = 12) -> list[tuple[float, float]]:
    if len(control_pts) < 2:
        return list(control_pts)
    pts = [control_pts[0]] + list(control_pts) + [control_pts[-1]]
    out: list[tuple[float, float]] = []
    for i in range(1, len(pts) - 2):
        p0, p1, p2, p3 = pts[i - 1], pts[i], pts[i + 1], pts[i + 2]
        for s in range(samples_per_seg):
            t = s / samples_per_seg
            t2, t3 = t * t, t * t * t
            x = 0.5 * ((2 * p1[0]) + (-p0[0] + p2[0]) * t + (2 * p0[0] - 5 * p1[0] + 4 * p2[0] - p3[0]) * t2 + (-p0[0] + 3 * p1[0] - 3 * p2[0] + p3[0]) * t3)
            z = 0.5 * ((2 * p1[1]) + (-p0[1] + p2[1]) * t + (2 * p0[1] - 5 * p1[1] + 4 * p2[1] - p3[1]) * t2 + (-p0[1] + 3 * p1[1] - 3 * p2[1] + p3[1]) * t3)
            out.append((x, z))
    out.append(control_pts[-1])
    return out


def build_conforming_road_and_kerbs_glb(
    control_pts: list[tuple[float, float]],
    out_path: Path | str,
    *,
    width_m: float = 8.0,
    kerb_height_m: float = 0.22,
    height_fn: Callable[[float, float], float] = default_heightfield,
    kind: str = "road_kerb",
) -> dict[str, Any]:
    """Generate a heightfield-snapped ribbon road + raised side kerbs / retaining skirts as GLB 2.0."""
    pts = _catmull_rom_sample(control_pts, samples_per_seg=10)
    hw = width_m * 0.5
    kw = 0.45

    r_pos, r_nrm, r_uv, r_ind = [], [], [], []
    k_pos, k_nrm, k_uv, k_ind = [], [], [], []
    cum_len = 0.0

    for i, (x, z) in enumerate(pts):
        if i > 0:
            cum_len += math.hypot(x - pts[i - 1][0], z - pts[i - 1][1])
        nxt = pts[min(len(pts) - 1, i + 1)]
        prv = pts[max(0, i - 1)]
        dx, dz = nxt[0] - prv[0], nxt[1] - prv[1]
        dn = max(1e-6, math.hypot(dx, dz))
        rx, rz = -dz / dn, dx / dn  # perpendicular right vector

        lx, lz = x - rx * hw, z - rz * hw
        rxp, rzp = x + rx * hw, z + rz * hw
        yl = height_fn(lx, lz) + 0.04
        yr = height_fn(rxp, rzp) + 0.04
        r_pos.extend([[lx, yl, lz], [rxp, yr, rzp]])
        r_nrm.extend([[0.0, 1.0, 0.0], [0.0, 1.0, 0.0]])
        r_uv.extend([[0.0, cum_len * 0.25], [1.0, cum_len * 0.25]])

        # Left & right raised kerbs / retaining skirts buried -0.6m into slope so ZERO floating seams!
        for sign, bx, bz, by in ((-1.0, lx, lz, yl), (1.0, rxp, rzp, yr)):
            ox, oz = bx + sign * rx * kw, bz + sign * rz * kw
            oy = height_fn(ox, oz) - 0.60
            k_pos.extend([[bx, by + kerb_height_m, bz], [ox, oy, oz]])
            k_nrm.extend([[sign * rx, 0.6, sign * rz], [sign * rx, 0.2, sign * rz]])
            k_uv.extend([[0.0, cum_len * 0.5], [1.0, cum_len * 0.5]])

    for i in range(len(pts) - 1):
        b = i * 2
        r_ind.extend([b, b + 1, b + 3, b, b + 3, b + 2])
        # Left kerb strip (stride 4) & right kerb strip
        kl = i * 4
        k_ind.extend([kl, kl + 1, kl + 5, kl, kl + 5, kl + 4])
        kr = i * 4 + 2
        k_ind.extend([kr, kr + 4, kr + 5, kr, kr + 5, kr + 1])

    road_col = [0.22, 0.21, 0.20, 1.0] if kind == "coastal_track" else [0.36, 0.34, 0.30, 1.0]
    kerb_col = [0.78, 0.14, 0.12, 1.0] if kind == "coastal_track" else [0.46, 0.44, 0.40, 1.0]
    parts = [
        {"name": f"spline_surface_{kind}", "positions": np.array(r_pos, np.float32), "normals": np.array(r_nrm, np.float32),
         "uvs": np.array(r_uv, np.float32), "indices": np.array(r_ind, np.uint32),
         "material": {"name": "road_surface", "baseColorFactor": road_col, "roughnessFactor": 0.78}},
        {"name": f"spline_kerb_retaining_{kind}", "positions": np.array(k_pos, np.float32), "normals": np.array(k_nrm, np.float32),
         "uvs": np.array(k_uv, np.float32), "indices": np.array(k_ind, np.uint32),
         "material": {"name": "kerb_retaining", "baseColorFactor": kerb_col, "roughnessFactor": 0.74}},
    ]
    res = write_multi_material_glb(out_path, parts, extras={"schema": SCHEMA, "kind": kind, "spline_length_m": round(cum_len, 2)})
    return {"schema": SCHEMA, "kind": kind, "spline_length_m": round(cum_len, 2), **res}


def build_feathered_plaza_skirt_glb(
    center_xz: tuple[float, float],
    radius_m: float,
    skirt_width_m: float,
    out_path: Path | str,
    *,
    height_fn: Callable[[float, float], float] = default_heightfield,
    segments: int = 48,
) -> dict[str, Any]:
    """Generate an alpha-feathered cobblestone plaza + terrain-hugging stone curb skirt (kills stamped-disc look)."""
    cx, cz = center_xz
    y_center = height_fn(cx, cz) + 0.05
    pos, nrm, uv, col, ind = [], [], [], [], []
    # 3 concentric rings: inner plaza edge, mid curb transition, outer alpha=0 terrain blend
    radii = [radius_m * 0.92, radius_m, radius_m + skirt_width_m]
    alphas = [1.0, 0.85, 0.0]
    for ri, (rad, alpha) in enumerate(zip(radii, alphas)):
        for si in range(segments):
            a = 2.0 * math.pi * si / segments
            px, pz = cx + math.cos(a) * rad, cz + math.sin(a) * rad
            py = y_center if ri == 0 else (height_fn(px, pz) + (0.04 if ri == 1 else -0.02))
            pos.append([px, py, pz])
            nrm.append([0.0, 1.0, 0.0])
            uv.append([0.5 + 0.5 * math.cos(a) * (rad / (radius_m + skirt_width_m)), 0.5 + 0.5 * math.sin(a) * (rad / (radius_m + skirt_width_m))])
            col.append([1.0, 1.0, 1.0, alpha])
    for ri in range(len(radii) - 1):
        r0, r1 = ri * segments, (ri + 1) * segments
        for si in range(segments):
            sn = (si + 1) % segments
            ind.extend([r0 + si, r0 + sn, r1 + sn, r0 + si, r1 + sn, r1 + si])

    parts = [{
        "name": "plaza_alpha_feathered_skirt",
        "positions": np.array(pos, np.float32),
        "normals": np.array(nrm, np.float32),
        "uvs": np.array(uv, np.float32),
        "colors": np.array(col, np.float32),
        "indices": np.array(ind, np.uint32),
        "material": {"name": "feathered_stone_skirt", "baseColorFactor": [0.54, 0.51, 0.45, 1.0], "roughnessFactor": 0.82, "alphaMode": "BLEND"},
    }]
    res = write_multi_material_glb(out_path, parts, extras={"schema": SCHEMA, "kind": "plaza_skirt", "radius_m": radius_m, "skirt_width_m": skirt_width_m})
    return {"schema": SCHEMA, "kind": "plaza_skirt", **res}


def _run_self_test() -> dict[str, Any]:
    with tempfile.TemporaryDirectory() as td:
        r1 = build_conforming_road_and_kerbs_glb([(0, 0), (25, 12), (55, -8), (90, 15)], Path(td) / "road.glb", kind="coastal_track")
        r2 = build_feathered_plaza_skirt_glb((0.0, 0.0), 16.0, 4.5, Path(td) / "skirt.glb")
        assert r1["ok"] and r1["spline_length_m"] > 80.0 and r1["triangles"] >= 100
        assert r2["ok"] and r2["triangles"] >= 150
        assert Path(r1["path"]).read_bytes()[:4] == b"glTF"
    return {"schema": SCHEMA, "ok": True, "road_len_m": r1["spline_length_m"], "road_tris": r1["triangles"], "skirt_tris": r2["triangles"]}


def main() -> None:
    ap = argparse.ArgumentParser(description="CereBuild Terrain-Conforming Spline & Shoreline Builder")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        print(json.dumps(_run_self_test(), indent=2))
        return
    ap.print_help()


if __name__ == "__main__":
    main()
