#!/usr/bin/env python3
"""CereBuild GPU Particle Flipbook & Deferred PBR Decal Atlas Baker (`cerebuild_vfx_baker.py`).

Bakes seamless 8×8 animated RGBA particle flipbooks (64 frames on a 512×512 atlas:
`wok_flames`, `curling_steam`, `water_splashes`, `rain_ripples`, `titanium_sparks`,
`falling_petals`) and PBR deferred decals (`wet_puddles`, `snow_footprints`, `moss_crust`,
`tire_skid_marks`) into clean PNG atlases with UV tile metadata ready for KTX2 transcoding
and AxonGFX / Three.js GPU particle emitters.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

SCHEMA = "cerebuild.vfx_baker/1"

FLIPBOOK_SPECS: dict[str, dict[str, Any]] = {
    "wok_flames": {
        "kind": "flipbook",
        "grid": 8,
        "fps": 24,
        "blend": "additive",
        "worlds": ["taste_arena"],
    },
    "curling_steam": {
        "kind": "flipbook",
        "grid": 8,
        "fps": 18,
        "blend": "alpha",
        "worlds": ["neon_harbor", "taste_arena", "sunken_catacombs"],
    },
    "water_splashes": {
        "kind": "flipbook",
        "grid": 8,
        "fps": 30,
        "blend": "alpha",
        "worlds": ["neon_harbor", "sunken_catacombs", "zen_sanctuary", "taste_arena"],
    },
    "rain_ripples": {
        "kind": "flipbook",
        "grid": 8,
        "fps": 24,
        "blend": "alpha",
        "worlds": ["neon_harbor", "zen_sanctuary", "chat_sandbox"],
    },
    "titanium_sparks": {
        "kind": "flipbook",
        "grid": 8,
        "fps": 30,
        "blend": "additive",
        "worlds": ["sunset_speedway", "aethergate_frontier"],
    },
    "falling_petals": {
        "kind": "flipbook",
        "grid": 8,
        "fps": 16,
        "blend": "alpha",
        "worlds": ["zen_sanctuary", "chat_sandbox"],
    },
}

DECAL_SPECS: dict[str, dict[str, Any]] = {
    "wet_puddles": {
        "kind": "decal",
        "roughness": 0.06,
        "worlds": ["neon_harbor", "sunken_catacombs", "taste_arena"],
    },
    "snow_footprints": {
        "kind": "decal",
        "roughness": 0.68,
        "worlds": ["aethergate_frontier", "zen_sanctuary", "chat_sandbox"],
    },
    "moss_crust": {
        "kind": "decal",
        "roughness": 0.86,
        "worlds": ["sunken_catacombs", "zen_sanctuary", "aethergate_frontier"],
    },
    "tire_skid_marks": {
        "kind": "decal",
        "roughness": 0.54,
        "worlds": ["sunset_speedway"],
    },
}


def _render_flipbook_cell(effect: str, frame_idx: int, total_frames: int, cell_px: int) -> np.ndarray:
    t = frame_idx / max(1, total_frames)
    ys, xs = np.mgrid[0:cell_px, 0:cell_px].astype(np.float32)
    nx = (xs / max(1, cell_px - 1)) * 2.0 - 1.0
    ny = (ys / max(1, cell_px - 1)) * 2.0 - 1.0
    r = np.sqrt(nx * nx + ny * ny)
    ang = np.arctan2(ny, nx)
    rgba = np.zeros((cell_px, cell_px, 4), dtype=np.float32)

    if effect == "wok_flames":
        lift = 1.0 - 1.35 * t
        swirl = 0.18 * np.sin(ny * 5.0 + t * 2.0 * math.pi * 2.0)
        dx = nx - swirl
        dy = (ny - (0.35 - 0.85 * t)) * 0.85
        d = np.sqrt(dx * dx * 2.2 + dy * dy)
        core = np.clip(1.0 - d * 1.45, 0.0, 1.0) ** 1.6
        fade = math.sin(math.pi * min(1.0, max(0.0, t)))
        intensity = core * (0.35 + 0.65 * fade) * max(0.2, lift + 0.55)
        rgba[..., 0] = np.clip(intensity * 1.6, 0.0, 1.0)
        rgba[..., 1] = np.clip(intensity * 0.88, 0.0, 1.0)
        rgba[..., 2] = np.clip((intensity ** 2.4) * 0.65, 0.0, 1.0)
        rgba[..., 3] = np.clip(intensity * 1.15, 0.0, 1.0)
    elif effect == "curling_steam":
        cx = 0.18 * math.sin(t * 2.0 * math.pi + 0.5)
        cy = 0.45 - 0.90 * t
        wisp = np.exp(-(((nx - cx) ** 2 + (ny - cy) ** 2) / (0.14 + 0.28 * t)))
        curl = 0.65 + 0.35 * np.sin(ang * 3.0 + t * 2.0 * math.pi)
        env = math.sin(math.pi * t)
        a = np.clip(wisp * curl * env * 0.82, 0.0, 1.0)
        rgba[..., 0] = 0.86
        rgba[..., 1] = 0.90
        rgba[..., 2] = 0.96
        rgba[..., 3] = a
    elif effect == "water_splashes":
        ring_r = 0.12 + 0.72 * t
        ring = np.exp(-((r - ring_r) ** 2) / 0.012)
        spokes = 0.5 + 0.5 * np.cos(ang * 7.0 + frame_idx * 0.25)
        a = np.clip(ring * spokes * (1.0 - t) * 1.15, 0.0, 1.0)
        rgba[..., 0] = 0.82
        rgba[..., 1] = 0.92
        rgba[..., 2] = 1.0
        rgba[..., 3] = a
    elif effect == "rain_ripples":
        r1 = 0.08 + 0.80 * t
        r2 = 0.04 + 0.55 * t
        ring = np.exp(-((r - r1) ** 2) / 0.004) + 0.55 * np.exp(-((r - r2) ** 2) / 0.004)
        a = np.clip(ring * (1.0 - t * 0.92), 0.0, 1.0)
        rgba[..., 0] = 0.78
        rgba[..., 1] = 0.88
        rgba[..., 2] = 0.98
        rgba[..., 3] = a
    elif effect == "titanium_sparks":
        rng = np.random.default_rng(1337 + frame_idx)
        canvas = np.zeros((cell_px, cell_px), dtype=np.float32)
        for _ in range(10):
            theta = float(rng.uniform(-math.pi, math.pi))
            dist = float(rng.uniform(0.08, 0.72)) * (0.25 + 0.75 * t)
            sx = math.cos(theta) * dist
            sy = math.sin(theta) * dist + 0.30 * (t * t)
            streak = np.exp(-(((nx - sx) ** 2 + (ny - sy) ** 2) / 0.0045))
            canvas = np.maximum(canvas, streak)
        fade = 1.0 - 0.85 * t
        rgba[..., 0] = np.clip(canvas * 1.5 * fade, 0.0, 1.0)
        rgba[..., 1] = np.clip(canvas * 1.1 * fade, 0.0, 1.0)
        rgba[..., 2] = np.clip((canvas ** 1.8) * 0.95 * fade, 0.0, 1.0)
        rgba[..., 3] = np.clip(canvas * fade, 0.0, 1.0)
    else:  # falling_petals
        cx = 0.30 * math.sin(t * 2.0 * math.pi)
        cy = -0.55 + 1.10 * t
        rot = t * math.pi * 2.0
        dx = (nx - cx) * math.cos(rot) - (ny - cy) * math.sin(rot)
        dy = (nx - cx) * math.sin(rot) + (ny - cy) * math.cos(rot)
        petal = np.exp(-((dx / 0.22) ** 2 + (dy / 0.11) ** 2) * 2.2)
        a = np.clip(petal * math.sin(math.pi * max(0.02, min(0.98, t))) * 1.2, 0.0, 1.0)
        rgba[..., 0] = 0.98
        rgba[..., 1] = 0.74
        rgba[..., 2] = 0.82
        rgba[..., 3] = a

    return np.clip(rgba * 255.0, 0.0, 255.0).astype(np.uint8)


def bake_flipbook_atlas(effect: str, out_dir: Path | str, *, atlas_px: int = 512) -> dict[str, Any]:
    spec = FLIPBOOK_SPECS.get(effect)
    if spec is None:
        raise ValueError(f"unknown flipbook effect: {effect}")
    grid = int(spec["grid"])
    cell_px = atlas_px // grid
    total_frames = grid * grid
    atlas = np.zeros((atlas_px, atlas_px, 4), dtype=np.uint8)
    for idx in range(total_frames):
        row = idx // grid
        col = idx % grid
        cell = _render_flipbook_cell(effect, idx, total_frames, cell_px)
        atlas[row * cell_px : (row + 1) * cell_px, col * cell_px : (col + 1) * cell_px] = cell
    dst = Path(out_dir) / f"vfx_flipbook_{effect}_8x8.png"
    dst.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(atlas, mode="RGBA").save(dst)
    digest = hashlib.sha256(dst.read_bytes()).hexdigest()[:16]
    return {
        "schema": SCHEMA,
        "effect": effect,
        "kind": "flipbook",
        "path": str(dst),
        "bytes": dst.stat().st_size,
        "atlas_px": atlas_px,
        "grid": [grid, grid],
        "frame_count": total_frames,
        "fps": spec["fps"],
        "blend": spec["blend"],
        "worlds": spec["worlds"],
        "sha256_16": digest,
        "nonzero_alpha_ratio": round(float((atlas[..., 3] > 8).mean()), 4),
    }


def bake_decal_texture(decal: str, out_dir: Path | str, *, size_px: int = 512) -> dict[str, Any]:
    spec = DECAL_SPECS.get(decal)
    if spec is None:
        raise ValueError(f"unknown decal: {decal}")
    ys, xs = np.mgrid[0:size_px, 0:size_px].astype(np.float32)
    nx = (xs / max(1, size_px - 1)) * 2.0 - 1.0
    ny = (ys / max(1, size_px - 1)) * 2.0 - 1.0
    r = np.sqrt(nx * nx + ny * ny)
    ang = np.arctan2(ny, nx)
    rgba = np.zeros((size_px, size_px, 4), dtype=np.float32)

    if decal == "wet_puddles":
        wobble = 0.62 + 0.14 * np.sin(ang * 3.0) + 0.08 * np.cos(ang * 5.0 + 0.7)
        mask = np.clip((wobble - r) * 5.5, 0.0, 1.0)
        rgba[..., 0] = 0.14
        rgba[..., 1] = 0.18
        rgba[..., 2] = 0.24
        rgba[..., 3] = mask * 0.78
    elif decal == "snow_footprints":
        boot_l = np.exp(-(((nx + 0.26) / 0.16) ** 2 + ((ny + 0.12) / 0.34) ** 2) * 3.0)
        boot_r = np.exp(-(((nx - 0.26) / 0.16) ** 2 + ((ny - 0.16) / 0.34) ** 2) * 3.0)
        mask = np.clip(boot_l + boot_r, 0.0, 1.0)
        rgba[..., 0] = 0.68
        rgba[..., 1] = 0.76
        rgba[..., 2] = 0.86
        rgba[..., 3] = mask * 0.88
    elif decal == "moss_crust":
        blob = 0.68 + 0.18 * np.sin(ang * 4.0) + 0.10 * np.sin(nx * 9.0) * np.cos(ny * 9.0)
        mask = np.clip((blob - r) * 3.8, 0.0, 1.0)
        rgba[..., 0] = 0.20 + 0.08 * np.sin(nx * 14.0)
        rgba[..., 1] = 0.42 + 0.10 * np.cos(ny * 14.0)
        rgba[..., 2] = 0.16
        rgba[..., 3] = mask * 0.85
    else:  # tire_skid_marks
        tread1 = np.exp(-(((nx + 0.32) / 0.14) ** 2) * 3.2)
        tread2 = np.exp(-(((nx - 0.32) / 0.14) ** 2) * 3.2)
        end_fade = np.clip(1.0 - np.abs(ny) ** 2.2, 0.0, 1.0)
        ribs = 0.72 + 0.28 * np.sin(ny * 48.0)
        mask = np.clip((tread1 + tread2) * end_fade * ribs, 0.0, 1.0)
        rgba[..., 0] = 0.08
        rgba[..., 1] = 0.08
        rgba[..., 2] = 0.09
        rgba[..., 3] = mask * 0.82

    img_u8 = np.clip(rgba * 255.0, 0.0, 255.0).astype(np.uint8)
    dst = Path(out_dir) / f"decal_{decal}_512.png"
    dst.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(img_u8, mode="RGBA").save(dst)
    digest = hashlib.sha256(dst.read_bytes()).hexdigest()[:16]
    return {
        "schema": SCHEMA,
        "decal": decal,
        "kind": "decal",
        "path": str(dst),
        "bytes": dst.stat().st_size,
        "size_px": size_px,
        "roughness": spec["roughness"],
        "worlds": spec["worlds"],
        "sha256_16": digest,
        "nonzero_alpha_ratio": round(float((img_u8[..., 3] > 8).mean()), 4),
    }


def bake_all_vfx_and_decals(out_dir: Path | str) -> dict[str, Any]:
    out_root = Path(out_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    flipbooks = [bake_flipbook_atlas(name, out_root) for name in FLIPBOOK_SPECS]
    decals = [bake_decal_texture(name, out_root) for name in DECAL_SPECS]
    manifest = {
        "schema": SCHEMA,
        "flipbook_count": len(flipbooks),
        "decal_count": len(decals),
        "flipbooks": flipbooks,
        "decals": decals,
    }
    manifest_path = out_root / "vfx_decal_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    manifest["manifest_path"] = str(manifest_path)
    return manifest


def _self_test() -> dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix="cerebuild_vfx_") as td:
        manifest = bake_all_vfx_and_decals(td)
        assert manifest["flipbook_count"] == 6, manifest["flipbook_count"]
        assert manifest["decal_count"] == 4, manifest["decal_count"]
        for fb in manifest["flipbooks"]:
            assert Path(fb["path"]).exists()
            assert fb["nonzero_alpha_ratio"] > 0.01, fb
        for dc in manifest["decals"]:
            assert Path(dc["path"]).exists()
            assert dc["nonzero_alpha_ratio"] > 0.05, dc
        return {
            "ok": True,
            "schema": SCHEMA,
            "flipbook_count": manifest["flipbook_count"],
            "decal_count": manifest["decal_count"],
            "sample_flipbook_alpha": manifest["flipbooks"][0]["nonzero_alpha_ratio"],
        }


def main() -> int:
    ap = argparse.ArgumentParser(description="CereBuild GPU Particle Flipbook & Decal Baker")
    ap.add_argument("--out-dir", type=str, default="/var/lib/axon-forge/media/vfx_atlases")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        print(json.dumps(_self_test(), indent=2))
        return 0
    print(json.dumps(bake_all_vfx_and_decals(args.out_dir), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
