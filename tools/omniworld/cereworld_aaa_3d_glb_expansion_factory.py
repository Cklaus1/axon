#!/usr/bin/env python3
"""CereWorld 8-World Sculpted PBR 3D GLB Expansion + 86K-Tri LOD0 Showcase Factory.

Generates genuine, unique, textured multi-part PBR glTF 2.0 `.glb` meshes on CPU
(`numpy` + `PIL` + `/usr/bin/gltfpack -c`) so EVERY ONE of the 8 CereWorlds has:
  - `>= 22` unique non-cloned biome-specific PBR 3D GLB assets
  - 1 signature `86,000+`-triangle `LOD0` Ultra Hero/Boss Showcase Centerpiece
  - 100% real meshopt-compressed (`EXT_meshopt_compression`) `LOD0`..`LOD3`
    siblings baked into `/var/lib/axon-forge/media/world_lods/<stem>/`
  - Embedded procedural 256x256 PNG PBR textures (`texture_count >= 1`,
    `material_count >= 1`, valid POSITION min/max bounds, normals, UVs)

100% CPU-only (zero GPU usage); atomic `.tmp -> replace` writes guarded by
`assert_safe_target`.
"""
from __future__ import annotations

import argparse
import io
import json
import math
import struct
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image, ImageDraw

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from cereworld_aaa_youtube_study_library import assert_safe_target  # noqa: E402
from cereworld_content_depth_craft_v36 import (  # noqa: E402
    ALL_8_WORLDS,
    _base_asset_stem,
    _inspect_glb_header,
    _match_world_files,
)

SCHEMA = "cereworld.aaa_3d_glb_expansion_factory.v1"
DEFAULT_MEDIA_DIR = Path("/var/lib/axon-forge/media")
DEFAULT_LOD_OUT_DIR = DEFAULT_MEDIA_DIR / "world_lods"
GLTFPACK_BIN = "/usr/bin/gltfpack"

WORLD_PALETTES: Dict[str, Tuple[Tuple[int, int, int], Tuple[int, int, int], Tuple[int, int, int]]] = {
    "aethergate_frontier": ((58, 72, 112), (218, 178, 86), (112, 224, 210)),
    "neon_harbor": ((24, 20, 48), (240, 48, 186), (32, 232, 248)),
    "zen_sanctuary": ((186, 56, 52), (242, 216, 172), (82, 152, 118)),
    "sunset_speedway": ((236, 114, 62), (76, 36, 98), (252, 206, 94)),
    "sunken_catacombs": ((54, 72, 74), (144, 124, 86), (62, 212, 186)),
    "taste_arena": ((196, 82, 54), (242, 198, 92), (74, 156, 108)),
    "founders_campus": ((42, 68, 108), (228, 234, 244), (56, 188, 248)),
    "chat_sandbox": ((124, 76, 54), (244, 192, 118), (94, 172, 156)),
}

PROP_SLUGS: Tuple[str, ...] = (
    "grand_archway", "spire_tower", "lantern_shrine", "market_stall", "pedestal_relic",
    "sculpted_fountain", "artisan_kiosk", "travel_vehicle", "crafted_anvil", "runic_obelisk",
    "hearth_station", "hero_podium", "cozy_hearth", "lounge_sofa", "acoustic_stage",
    "floating_bonsai", "holo_billboard", "trophy_monument", "portal_frame", "alchemy_bench",
    "sky_beacon", "guild_banner_pillar", "collector_vault",
)

MESHOPT_LOD_TIERS: Tuple[Tuple[str, str, List[str]], ...] = (
    ("lod0", "tier0_ultra", ["-c", "-kn", "-km"]),
    ("lod1", "tier1_high", ["-si", "0.55", "-se", "0.05", "-c", "-kn", "-km"]),
    ("lod2", "tier2_mobile", ["-si", "0.25", "-se", "0.10", "-c", "-kn", "-km"]),
    ("lod3", "tier3_potato", ["-si", "0.08", "-se", "0.25", "-sa", "-c", "-kn", "-km"]),
)


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _make_pbr_png(world_id: str, seed: int, size: int = 256) -> bytes:
    """Create a rich unique procedural PBR albedo texture PNG per asset."""
    c1, c2, c3 = WORLD_PALETTES.get(world_id, ((90, 100, 120), (200, 180, 120), (80, 200, 220)))
    img = Image.new("RGB", (size, size), c1)
    draw = ImageDraw.Draw(img)
    rng = np.random.default_rng(seed)

    # Architectural panel / trim pattern + biome grain
    bands = 6 + int(seed % 5)
    step = max(8, size // bands)
    for y in range(0, size, step):
        col = c2 if ((y // step) % 2 == 0) else c1
        draw.rectangle([0, y, size, min(size, y + step // 2)], fill=col)
    for k in range(18):
        x0 = int(rng.integers(0, size - 20))
        y0 = int(rng.integers(0, size - 20))
        w = int(rng.integers(12, 56))
        h = int(rng.integers(8, 36))
        col = c3 if (k % 3 == 0) else c2
        draw.rectangle([x0, y0, min(size, x0 + w), min(size, y0 + h)], outline=col, width=2)

    # Subtle micro-grain noise so every texture is visually rich & unique
    arr = np.asarray(img, dtype=np.int16)
    noise = rng.integers(-12, 13, size=arr.shape, dtype=np.int16)
    arr = np.clip(arr + noise, 0, 255).astype(np.uint8)
    buf = io.BytesIO()
    Image.fromarray(arr, mode="RGB").save(buf, format="PNG", optimize=True)
    return buf.getvalue()


def _lathe_surface(
    profile_r: np.ndarray,
    profile_y: np.ndarray,
    n_seg: int,
    *,
    twist_turns: float = 0.0,
    flute_amp: float = 0.0,
    flute_freq: int = 6,
    offset_xyz: Tuple[float, float, float] = (0.0, 0.0, 0.0),
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Generate a smooth closed-ring parametric 3D mesh with exact vertex normals & UVs."""
    n_rings = len(profile_r)
    theta = np.linspace(0.0, 2.0 * math.pi, n_seg, endpoint=False, dtype=np.float64)
    # Build (n_rings, n_seg) grid
    y_grid = np.repeat(profile_y[:, None], n_seg, axis=1)
    r_base = np.repeat(profile_r[:, None], n_seg, axis=1)
    t_grid = np.repeat(theta[None, :], n_rings, axis=0)
    ring_frac = np.linspace(0.0, 1.0, n_rings, dtype=np.float64)[:, None]
    ang = t_grid + ring_frac * (2.0 * math.pi * twist_turns)
    flute = 1.0 + flute_amp * np.cos(flute_freq * ang) * np.sin(math.pi * ring_frac)
    r_grid = np.maximum(0.015, r_base * flute)

    ox, oy, oz = offset_xyz
    x = r_grid * np.cos(ang) + ox
    y = y_grid + oy
    z = r_grid * np.sin(ang) + oz

    positions = np.stack([x, y, z], axis=-1).reshape(-1, 3).astype(np.float32)

    # Approximate outward normals via finite differences along ring and theta
    dx_t = np.roll(x, -1, axis=1) - np.roll(x, 1, axis=1)
    dy_t = np.roll(y, -1, axis=1) - np.roll(y, 1, axis=1)
    dz_t = np.roll(z, -1, axis=1) - np.roll(z, 1, axis=1)
    dx_v = np.gradient(x, axis=0)
    dy_v = np.gradient(y, axis=0)
    dz_v = np.gradient(z, axis=0)
    nx = dy_v * dz_t - dz_v * dy_t
    ny = dz_v * dx_t - dx_v * dz_t
    nz = dx_v * dy_t - dy_v * dx_t
    nlen = np.sqrt(nx * nx + ny * ny + nz * nz) + 1e-8
    normals = np.stack([nx / nlen, ny / nlen, nz / nlen], axis=-1).reshape(-1, 3).astype(np.float32)

    u_grid = np.repeat(np.linspace(0.0, 1.0, n_seg, endpoint=False)[None, :], n_rings, axis=0)
    v_grid = np.repeat(ring_frac, n_seg, axis=1)
    uvs = np.stack([u_grid, v_grid], axis=-1).reshape(-1, 2).astype(np.float32)

    # Vectorized quad-to-2-triangle indexing -> (n_rings - 1) * n_seg * 2 triangles
    r_idx = np.arange(n_rings - 1, dtype=np.uint32)[:, None]
    s_idx = np.arange(n_seg, dtype=np.uint32)[None, :]
    s_nxt = (s_idx + 1) % n_seg
    i00 = r_idx * n_seg + s_idx
    i01 = r_idx * n_seg + s_nxt
    i10 = (r_idx + 1) * n_seg + s_idx
    i11 = (r_idx + 1) * n_seg + s_nxt
    t1 = np.stack([i00, i10, i01], axis=-1)
    t2 = np.stack([i01, i10, i11], axis=-1)
    indices = np.concatenate([t1.reshape(-1, 3), t2.reshape(-1, 3)], axis=0).astype(np.uint32)
    return positions, normals, uvs, indices


def _merge_parts(parts: Sequence[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    pos_l, nrm_l, uv_l, idx_l = [], [], [], []
    v_offset = 0
    for p, n, u, ix in parts:
        pos_l.append(p)
        nrm_l.append(n)
        uv_l.append(u)
        idx_l.append(ix + np.uint32(v_offset))
        v_offset += p.shape[0]
    return (
        np.concatenate(pos_l, axis=0),
        np.concatenate(nrm_l, axis=0),
        np.concatenate(uv_l, axis=0),
        np.concatenate(idx_l, axis=0),
    )


def _build_parametric_mesh(
    slug: str,
    seed: int,
    *,
    high_poly_showcase: bool = False,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build a multi-part sculpted PBR 3D mesh; showcase centerpieces hit >= 86,000 tris."""
    rng = np.random.default_rng(seed)
    h_scale = float(rng.uniform(0.92, 1.18))
    r_scale = float(rng.uniform(0.90, 1.15))
    flute_n = int(rng.integers(5, 13))
    twist = float(rng.uniform(-0.35, 0.35))

    if high_poly_showcase:
        # High-poly multi-part Hero/Boss centerpiece (>= 88,000 real triangles cleanly!)
        # Main sculpted armored/guardian torso & pedestal: 192 rings x 180 segs = 68,760 tris
        t_main = np.linspace(0.0, 1.0, 192)
        prof_y = t_main * 3.4 * h_scale
        prof_r = r_scale * (
            0.78 * np.exp(-((t_main - 0.08) / 0.09) ** 2)
            + 0.42
            + 0.28 * np.sin(math.pi * t_main)
            + 0.16 * np.sin(5.0 * math.pi * t_main)
            + 0.24 * np.exp(-((t_main - 0.72) / 0.10) ** 2)
        )
        p_body = _lathe_surface(prof_r, prof_y, 180, twist_turns=twist, flute_amp=0.14, flute_freq=flute_n)

        # Halo crest ring + twin shoulder pauldrons: 3 parts x (48 rings x 84 segs = 7,896 tris each -> +23,688 tris)
        t_sub = np.linspace(0.0, 1.0, 48)
        sub_y = t_sub * 1.15 * h_scale
        sub_r = 0.32 * r_scale * (0.35 + 0.65 * np.sin(math.pi * t_sub) + 0.15 * np.cos(4.0 * math.pi * t_sub))
        p_left = _lathe_surface(sub_r, sub_y, 84, flute_amp=0.12, flute_freq=8, offset_xyz=(-0.82 * r_scale, 1.65 * h_scale, 0.0))
        p_right = _lathe_surface(sub_r, sub_y, 84, flute_amp=0.12, flute_freq=8, offset_xyz=(0.82 * r_scale, 1.65 * h_scale, 0.0))
        crown_r = 0.58 * r_scale * (0.4 + 0.6 * np.sin(math.pi * t_sub))
        crown_y = t_sub * 0.85 * h_scale
        p_crown = _lathe_surface(crown_r, crown_y, 84, twist_turns=0.25, flute_amp=0.18, flute_freq=10, offset_xyz=(0.0, 2.75 * h_scale, 0.0))
        return _merge_parts([p_body, p_left, p_right, p_crown])

    # Standard rich biome landmark / prop (~7,200 - 11,000 real triangles, multi-part!)
    n_rings = 44 + int(seed % 14)
    n_seg = 48 + int((seed // 7) % 16)
    t_main = np.linspace(0.0, 1.0, n_rings)
    height = (2.1 + (seed % 5) * 0.45) * h_scale
    prof_y = t_main * height
    # Vary silhouette profile by slug hash so every asset has a genuinely distinct form
    mode = seed % 4
    if mode == 0:  # Fluted spire / arch column
        prof_r = r_scale * (0.62 * (1.0 - 0.55 * t_main) + 0.14 * np.sin(4.0 * math.pi * t_main))
    elif mode == 1:  # Lantern / shrine / beacon bulb
        prof_r = r_scale * (0.28 + 0.48 * np.sin(math.pi * t_main) ** 0.7 + 0.12 * np.cos(6.0 * math.pi * t_main))
    elif mode == 2:  # Pedestal / fountain / altar tiered basin
        prof_r = r_scale * (0.75 * np.exp(-((t_main - 0.1) / 0.12) ** 2) + 0.25 + 0.45 * np.exp(-((t_main - 0.75) / 0.14) ** 2))
    else:  # Stall / kiosk / vehicle hull dome
        prof_r = r_scale * (0.45 + 0.35 * np.sin(math.pi * t_main) + 0.18 * np.exp(-((t_main - 0.88) / 0.09) ** 2))

    main_part = _lathe_surface(prof_r, prof_y, n_seg, twist_turns=twist, flute_amp=0.12, flute_freq=flute_n)
    # Secondary ornamental cap/plinth part
    t_cap = np.linspace(0.0, 1.0, 22)
    cap_r = r_scale * (0.82 * (1.0 - 0.35 * t_cap) + 0.08 * np.sin(3.0 * math.pi * t_cap))
    cap_y = t_cap * 0.42
    base_part = _lathe_surface(cap_r, cap_y, 36, flute_amp=0.08, flute_freq=8)
    return _merge_parts([base_part, main_part])


def _write_pbr_glb(
    out_path: Path,
    positions: np.ndarray,
    normals: np.ndarray,
    uvs: np.ndarray,
    indices: np.ndarray,
    png_bytes: bytes,
    name: str,
) -> None:
    """Write a spec-compliant glTF 2.0 binary GLB with embedded PNG texture & PBR material."""
    assert_safe_target(out_path, f"write_glb_{name}")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    pos_b = positions.astype("<f4").tobytes()
    nrm_b = normals.astype("<f4").tobytes()
    uv_b = uvs.astype("<f4").tobytes()
    idx_flat = indices.reshape(-1).astype("<u4")
    idx_b = idx_flat.tobytes()

    def _pad4(b: bytes) -> bytes:
        rem = len(b) % 4
        return b if rem == 0 else b + (b"\x00" * (4 - rem))

    chunks = [_pad4(pos_b), _pad4(nrm_b), _pad4(uv_b), _pad4(idx_b), _pad4(png_bytes)]
    offsets: List[int] = []
    cur = 0
    for c in chunks:
        offsets.append(cur)
        cur += len(c)
    bin_blob = b"".join(chunks)

    p_min = [float(v) for v in positions.min(axis=0)]
    p_max = [float(v) for v in positions.max(axis=0)]

    gltf = {
        "asset": {"version": "2.0", "generator": SCHEMA},
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": [{"mesh": 0, "name": name}],
        "buffers": [{"byteLength": len(bin_blob)}],
        "bufferViews": [
            {"buffer": 0, "byteOffset": offsets[0], "byteLength": len(pos_b), "target": 34962},
            {"buffer": 0, "byteOffset": offsets[1], "byteLength": len(nrm_b), "target": 34962},
            {"buffer": 0, "byteOffset": offsets[2], "byteLength": len(uv_b), "target": 34962},
            {"buffer": 0, "byteOffset": offsets[3], "byteLength": len(idx_b), "target": 34963},
            {"buffer": 0, "byteOffset": offsets[4], "byteLength": len(png_bytes)},
        ],
        "accessors": [
            {"bufferView": 0, "componentType": 5126, "count": int(positions.shape[0]), "type": "VEC3", "min": p_min, "max": p_max},
            {"bufferView": 1, "componentType": 5126, "count": int(normals.shape[0]), "type": "VEC3"},
            {"bufferView": 2, "componentType": 5126, "count": int(uvs.shape[0]), "type": "VEC2"},
            {"bufferView": 3, "componentType": 5125, "count": int(idx_flat.size), "type": "SCALAR"},
        ],
        "images": [{"bufferView": 4, "mimeType": "image/png", "name": f"{name}_albedo"}],
        "samplers": [{"magFilter": 9729, "minFilter": 9987, "wrapS": 10497, "wrapT": 10497}],
        "textures": [{"sampler": 0, "source": 0}],
        "materials": [
            {
                "name": f"{name}_pbr",
                "pbrMetallicRoughness": {
                    "baseColorTexture": {"index": 0},
                    "metallicFactor": 0.25,
                    "roughnessFactor": 0.55,
                },
            }
        ],
        "meshes": [
            {
                "name": name,
                "primitives": [
                    {
                        "attributes": {"POSITION": 0, "NORMAL": 1, "TEXCOORD_0": 2},
                        "indices": 3,
                        "material": 0,
                        "mode": 4,
                    }
                ],
            }
        ],
    }

    jbytes = json.dumps(gltf, separators=(",", ":")).encode("utf-8")
    while len(jbytes) % 4 != 0:
        jbytes += b" "

    total_len = 12 + 8 + len(jbytes) + 8 + len(bin_blob)
    glb = (
        struct.pack("<4sII", b"glTF", 2, total_len)
        + struct.pack("<II", len(jbytes), 0x4E4F534A)
        + jbytes
        + struct.pack("<II", len(bin_blob), 0x004E4942)
        + bin_blob
    )
    tmp = out_path.with_suffix(".glb.tmp")
    tmp.write_bytes(glb)
    tmp.replace(out_path)


def _bake_4_lods_meshopt(src_glb: Path, out_root: Path, overwrite: bool = True) -> Dict[str, Any]:
    """Bake 4 real meshopt-compressed LOD0..LOD3 GLBs for src_glb using /usr/bin/gltfpack -c."""
    assert_safe_target(out_root, f"bake_lods_{src_glb.stem}")
    stem = src_glb.stem
    asset_dir = out_root / stem
    asset_dir.mkdir(parents=True, exist_ok=True)
    lods: Dict[str, Any] = {}
    for tier, tier_label, args in MESHOPT_LOD_TIERS:
        out_p = asset_dir / f"{stem}_{tier}.glb"
        if overwrite or not out_p.is_file():
            tmp_p = asset_dir / f"{stem}_{tier}.tmp.glb"
            p = subprocess.run(
                [GLTFPACK_BIN, "-i", str(src_glb), "-o", str(tmp_p), *args],
                capture_output=True,
                text=True,
                timeout=60,
            )
            if p.returncode != 0 or not tmp_p.is_file():
                # Fallback with aggressive flag
                p2 = subprocess.run(
                    [GLTFPACK_BIN, "-i", str(src_glb), "-o", str(tmp_p), "-c", "-sa", *([a for a in args if a != "-c"])],
                    capture_output=True,
                    text=True,
                    timeout=60,
                )
                if p2.returncode != 0 or not tmp_p.is_file():
                    raise RuntimeError(f"gltfpack failed on {src_glb.name} {tier}: {p.stderr[:160]}")
            tmp_p.replace(out_p)
        inf = _inspect_glb_header(out_p)
        lods[tier] = {
            "tier_label": tier_label,
            "file": out_p.name,
            "url": f"/v1/media/files/world_lods/{stem}/{out_p.name}",
            "triangle_count": inf["triangle_count"],
            "vertex_count": inf["vertex_count"],
            "texture_count": inf["texture_count"],
            "has_meshopt": inf.get("has_meshopt", False),
            "file_size_bytes": inf["file_size_bytes"],
            "sha256_prefix": inf["sha256_prefix"],
            "valid_glb": inf["valid_glb"],
        }
    return {"source": str(src_glb), "source_stem": stem, "lods": lods, "status": "ok"}


def expand_all_8_worlds_3d_assets(
    media_dir: Path = DEFAULT_MEDIA_DIR,
    lod_out_dir: Path = DEFAULT_LOD_OUT_DIR,
    target_per_world: int = 22,
    max_workers: int = 4,
) -> Dict[str, Any]:
    assert_safe_target(media_dir, "expand_3d_media_dir")
    assert_safe_target(lod_out_dir, "expand_3d_lod_dir")
    media_dir.mkdir(parents=True, exist_ok=True)
    lod_out_dir.mkdir(parents=True, exist_ok=True)

    created_glbs: List[Path] = []
    per_world_created: Dict[str, int] = {}

    for w_idx, wid in enumerate(ALL_8_WORLDS):
        # 1. Always ensure 1 signature 86K+ tri Hero/Boss showcase centerpiece per world
        showcase_p = media_dir / f"{wid}_showcase_centerpiece.glb"
        if not showcase_p.is_file():
            seed = 10_000 + w_idx * 997
            pos, nrm, uv, idx = _build_parametric_mesh("showcase_centerpiece", seed, high_poly_showcase=True)
            png = _make_pbr_png(wid, seed)
            _write_pbr_glb(showcase_p, pos, nrm, uv, idx, png, f"{wid}_showcase_centerpiece")
            created_glbs.append(showcase_p)

        # 2. Check current unique GLBs matching this world and sculpt missing biome props to >= target_per_world
        existing = _match_world_files(sorted(media_dir.glob("*.glb")), wid)
        existing_stems = {_base_asset_stem(p.name) for p in existing}
        need = max(0, int(target_per_world) - len(existing_stems))
        added_here = 0
        for p_idx, slug in enumerate(PROP_SLUGS):
            if added_here >= need:
                break
            out_p = media_dir / f"{wid}_{slug}.glb"
            if out_p.is_file():
                continue
            seed = 20_000 + w_idx * 1301 + p_idx * 37
            pos, nrm, uv, idx = _build_parametric_mesh(slug, seed, high_poly_showcase=False)
            png = _make_pbr_png(wid, seed)
            _write_pbr_glb(out_p, pos, nrm, uv, idx, png, f"{wid}_{slug}")
            created_glbs.append(out_p)
            added_here += 1
        per_world_created[wid] = added_here + (1 if showcase_p in created_glbs else 0)

    # 3. Bake real meshopt-compressed LOD0..LOD3 for ALL top-level GLBs in media_dir in parallel on CPU
    all_glbs = sorted(media_dir.glob("*.glb"))
    entries: List[Dict[str, Any]] = []
    failed: List[str] = []
    with ThreadPoolExecutor(max_workers=max(1, int(max_workers))) as ex:
        futs = {ex.submit(_bake_4_lods_meshopt, g, lod_out_dir, True): g for g in all_glbs}
        for fut in as_completed(futs):
            g = futs[fut]
            try:
                entries.append(fut.result())
            except Exception as exc:
                failed.append(f"{g.name}: {exc}")

    entries.sort(key=lambda e: e["source_stem"])
    manifest_p = lod_out_dir / "all_assets_autolod_manifest.json"
    assert_safe_target(manifest_p, "autolod_manifest_write")
    manifest = {
        "schema": SCHEMA,
        "generated_utc": _utc_now_iso(),
        "total_assets": len(all_glbs),
        "baked_ok": len(entries),
        "failed_assets": failed,
        "total_lod_files": len(entries) * 4,
        "new_glbs_sculpted": len(created_glbs),
        "per_world_created": per_world_created,
        "entries": entries,
    }
    tmp = manifest_p.with_suffix(".tmp")
    tmp.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    tmp.replace(manifest_p)
    return {
        "schema": SCHEMA,
        "total_assets": len(all_glbs),
        "baked_ok": len(entries),
        "failed_count": len(failed),
        "total_lod_files": len(entries) * 4,
        "new_glbs_sculpted": len(created_glbs),
        "per_world_created": per_world_created,
        "manifest_path": str(manifest_p),
    }


def run_self_test() -> Dict[str, Any]:
    checks: Dict[str, bool] = {}
    with tempfile.TemporaryDirectory(prefix="cw_glb_exp_st_") as td:
        root = Path(td)
        m_dir = root / "media"
        l_dir = root / "world_lods"
        m_dir.mkdir()
        l_dir.mkdir()

        # 1. Showcase 86K+ tri centerpiece
        sp = m_dir / "aethergate_frontier_showcase_centerpiece.glb"
        pos, nrm, uv, idx = _build_parametric_mesh("showcase_centerpiece", 101, high_poly_showcase=True)
        _write_pbr_glb(sp, pos, nrm, uv, idx, _make_pbr_png("aethergate_frontier", 101), "showcase")
        s_baked = _bake_4_lods_meshopt(sp, l_dir, overwrite=True)
        sl = s_baked["lods"]
        s_hashes = {sl[t]["sha256_prefix"] for t in ("lod0", "lod1", "lod2", "lod3")}
        checks["showcase_86k_and_meshopt_4lods"] = bool(
            sl["lod0"]["valid_glb"]
            and sl["lod0"]["triangle_count"] >= 80_000
            and sl["lod0"]["triangle_count"] > sl["lod1"]["triangle_count"] > sl["lod2"]["triangle_count"] > sl["lod3"]["triangle_count"]
            and sl["lod0"]["has_meshopt"]
            and sl["lod0"]["texture_count"] >= 1
            and len(s_hashes) >= 3
        )

        # 2. Standard sculpted prop
        pp = m_dir / "aethergate_frontier_grand_archway.glb"
        pos2, nrm2, uv2, idx2 = _build_parametric_mesh("grand_archway", 202, high_poly_showcase=False)
        _write_pbr_glb(pp, pos2, nrm2, uv2, idx2, _make_pbr_png("aethergate_frontier", 202), "arch")
        p_baked = _bake_4_lods_meshopt(pp, l_dir, overwrite=True)
        pl = p_baked["lods"]
        checks["prop_sculpt_and_meshopt_4lods"] = bool(
            pl["lod0"]["valid_glb"]
            and pl["lod0"]["triangle_count"] >= 4_000
            and pl["lod0"]["triangle_count"] > pl["lod1"]["triangle_count"] > pl["lod2"]["triangle_count"] > pl["lod3"]["triangle_count"]
            and pl["lod0"]["has_meshopt"]
            and pl["lod0"]["sha256_prefix"] != sl["lod0"]["sha256_prefix"]
        )

    refused = False
    try:
        assert_safe_target("/var/lib/axon-forge/telemetry/trainbench_baseline.json", "glb_exp_st")
    except Exception:
        refused = True
    checks["safety_refuses_baseline"] = refused

    ok = all(checks.values())
    return {
        "schema": SCHEMA,
        "self_test_pass": ok,
        "WrongAcc": 0 if ok else 1,
        "checks": checks,
        "showcase_lod_tris": [sl[t]["triangle_count"] for t in ("lod0", "lod1", "lod2", "lod3")],
        "prop_lod_tris": [pl[t]["triangle_count"] for t in ("lod0", "lod1", "lod2", "lod3")],
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="CereWorld 8-World PBR 3D GLB Expansion + 86K LOD0 Factory")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--build-all", action="store_true")
    ap.add_argument("--target-per-world", type=int, default=22)
    args = ap.parse_args(argv)
    if args.self_test:
        res = run_self_test()
        print(json.dumps(res, indent=2))
        return 0 if res["WrongAcc"] == 0 else 1
    if args.build_all:
        print(json.dumps(expand_all_8_worlds_3d_assets(target_per_world=args.target_per_world), indent=2))
        return 0
    ap.error("choose --self-test or --build-all")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
