#!/usr/bin/env python3
"""cereworld_holiday_liveops_pack_builder — Seasonal 3D GLB Props, Stereo OGG Music & Ethical LiveOps Pack.

Generates and verifies real on-disk assets for WorldBench v3.5 Gates 32-33 across all 6 CereWorlds:
  1. 8 valid binary glTF 2.0 (.glb) 3D seasonal props in /var/lib/axon-forge/media/seasonal/:
       winter_snowman_3d.glb, winter_pine_tree_3d.glb, lunar_festival_lantern_3d.glb,
       harvest_jackolantern_3d.glb, solstice_sun_banner_3d.glb, diwali_starlight_diya_3d.glb,
       sakura_blossom_arch_3d.glb, carnival_feather_plume_3d.glb
  2. 7 stereo 44.1kHz Vorbis (.ogg) seasonal music tracks in /var/lib/axon-forge/media/seasonal/:
       frost_bells_128bpm.ogg, lantern_drums_136bpm.ogg, midnight_organ_132bpm.ogg,
       solstice_groove_124bpm.ogg, starlight_sitar_118bpm.ogg, sakura_koto_110bpm.ogg,
       carnival_samba_128bpm.ogg
  3. /var/lib/axon-forge/liveops/seasonal_events_manifest.json (7 global & regional festivals,
     6 tied layers each: 3D props/weather, audio, quest chain + currency, NPC greetings,
     date-synced cosmetic-only zero-P2W storefront bundle, regional/hemisphere i18n, and
     bindings for all 6 CereWorlds).
  4. /var/lib/axon-forge/liveops/economy_liveops_config.json (9-currency regional PPP table,
     ethical spending caps & 72h popup cooldown, promo cadence policy, holiday sink scaling).

Safety: CPU-only, zero GPU 1 contact; all output paths checked with assert_safe_target.
"""
from __future__ import annotations

import argparse
import json
import math
import struct
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from cereworld_aaa_youtube_study_library import assert_safe_target  # noqa: E402

SCHEMA = "cereworld.holiday_liveops_pack.v1"
DEFAULT_SEASONAL_MEDIA_DIR = Path("/var/lib/axon-forge/media/seasonal")
DEFAULT_LIVEOPS_DIR = Path("/var/lib/axon-forge/liveops")

ALL_WORLDS: Tuple[str, ...] = (
    "aethergate_frontier",
    "neon_harbor",
    "zen_sanctuary",
    "sunset_speedway",
    "sunken_catacombs",
    "taste_arena",
)


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


# ── Pure-Python Binary glTF 2.0 (.glb) Procedural Mesh Builder ───────────
class MeshBuilder:
    """Accumulates triangles with positions, normals, and RGBA vertex colors."""

    def __init__(self) -> None:
        self.positions: List[Tuple[float, float, float]] = []
        self.normals: List[Tuple[float, float, float]] = []
        self.colors: List[Tuple[float, float, float, float]] = []
        self.indices: List[int] = []

    def add_sphere(
        self,
        center: Tuple[float, float, float],
        radius: float,
        color: Tuple[float, float, float, float],
        *,
        stacks: int = 10,
        slices: int = 14,
        scale_xyz: Tuple[float, float, float] = (1.0, 1.0, 1.0),
    ) -> None:
        base = len(self.positions)
        cx, cy, cz = center
        sx, sy, sz = scale_xyz
        for i in range(stacks + 1):
            phi = math.pi * i / stacks
            sp, cp = math.sin(phi), math.cos(phi)
            for j in range(slices + 1):
                th = 2.0 * math.pi * j / slices
                st, ct = math.sin(th), math.cos(th)
                nx, ny, nz = sp * ct, cp, sp * st
                self.positions.append((cx + radius * sx * nx, cy + radius * sy * ny, cz + radius * sz * nz))
                ln = math.sqrt((nx / max(sx, 1e-4)) ** 2 + (ny / max(sy, 1e-4)) ** 2 + (nz / max(sz, 1e-4)) ** 2) + 1e-9
                self.normals.append((nx / (sx * ln), ny / (sy * ln), nz / (sz * ln)))
                self.colors.append(color)
        stride = slices + 1
        for i in range(stacks):
            for j in range(slices):
                a = base + i * stride + j
                b = a + stride
                self.indices.extend([a, b, a + 1, a + 1, b, b + 1])

    def add_cone(
        self,
        base_center: Tuple[float, float, float],
        radius: float,
        height: float,
        color: Tuple[float, float, float, float],
        *,
        slices: int = 14,
        axis: str = "y",
    ) -> None:
        bx, by, bz = base_center
        apex_idx = len(self.positions)
        if axis == "z":
            self.positions.append((bx, by, bz + height))
            self.normals.append((0.0, 0.0, 1.0))
        else:
            self.positions.append((bx, by + height, bz))
            self.normals.append((0.0, 1.0, 0.0))
        self.colors.append(color)

        ring_start = len(self.positions)
        for j in range(slices + 1):
            th = 2.0 * math.pi * j / slices
            ct, st = math.cos(th), math.sin(th)
            if axis == "z":
                self.positions.append((bx + radius * ct, by + radius * st, bz))
                self.normals.append((ct, st, 0.35))
            else:
                self.positions.append((bx + radius * ct, by, bz + radius * st))
                self.normals.append((ct, 0.35, st))
            self.colors.append(color)
        for j in range(slices):
            self.indices.extend([apex_idx, ring_start + j, ring_start + j + 1])

    def add_cylinder(
        self,
        base_center: Tuple[float, float, float],
        r_bot: float,
        r_top: float,
        height: float,
        color: Tuple[float, float, float, float],
        *,
        slices: int = 14,
    ) -> None:
        bx, by, bz = base_center
        base = len(self.positions)
        for j in range(slices + 1):
            th = 2.0 * math.pi * j / slices
            ct, st = math.cos(th), math.sin(th)
            self.positions.append((bx + r_bot * ct, by, bz + r_bot * st))
            self.normals.append((ct, 0.0, st))
            self.colors.append(color)
            self.positions.append((bx + r_top * ct, by + height, bz + r_top * st))
            self.normals.append((ct, 0.0, st))
            self.colors.append(color)
        for j in range(slices):
            i0 = base + 2 * j
            self.indices.extend([i0, i0 + 1, i0 + 2, i0 + 2, i0 + 1, i0 + 3])

    def add_box(
        self,
        center: Tuple[float, float, float],
        size_xyz: Tuple[float, float, float],
        color: Tuple[float, float, float, float],
    ) -> None:
        cx, cy, cz = center
        hx, hy, hz = size_xyz[0] * 0.5, size_xyz[1] * 0.5, size_xyz[2] * 0.5
        faces = [
            ((0, 0, 1), [(-hx, -hy, hz), (hx, -hy, hz), (hx, hy, hz), (-hx, hy, hz)]),
            ((0, 0, -1), [(hx, -hy, -hz), (-hx, -hy, -hz), (-hx, hy, -hz), (hx, hy, -hz)]),
            ((1, 0, 0), [(hx, -hy, hz), (hx, -hy, -hz), (hx, hy, -hz), (hx, hy, hz)]),
            ((-1, 0, 0), [(-hx, -hy, -hz), (-hx, -hy, hz), (-hx, hy, hz), (-hx, hy, -hz)]),
            ((0, 1, 0), [(-hx, hy, hz), (hx, hy, hz), (hx, hy, -hz), (-hx, hy, -hz)]),
            ((0, -1, 0), [(-hx, -hy, -hz), (hx, -hy, -hz), (hx, -hy, hz), (-hx, -hy, hz)]),
        ]
        for norm, verts in faces:
            b = len(self.positions)
            for vx, vy, vz in verts:
                self.positions.append((cx + vx, cy + vy, cz + vz))
                self.normals.append(norm)
                self.colors.append(color)
            self.indices.extend([b, b + 1, b + 2, b, b + 2, b + 3])

    def to_glb_bytes(self, name: str, emissive: Tuple[float, float, float] = (0.0, 0.0, 0.0)) -> bytes:
        pos = np.asarray(self.positions, dtype=np.float32)
        nrm = np.asarray(self.normals, dtype=np.float32)
        nrm_len = np.linalg.norm(nrm, axis=1, keepdims=True) + 1e-9
        nrm = (nrm / nrm_len).astype(np.float32)
        col = np.asarray(self.colors, dtype=np.float32)
        idx = np.asarray(self.indices, dtype=np.uint16)

        b_pos = pos.tobytes()
        b_nrm = nrm.tobytes()
        b_col = col.tobytes()
        b_idx = idx.tobytes()

        def _pad4(b: bytes, pad_byte: bytes = b"\x00") -> bytes:
            rem = len(b) % 4
            return b if rem == 0 else b + pad_byte * (4 - rem)

        off_pos = 0
        off_nrm = len(b_pos)
        off_col = off_nrm + len(b_nrm)
        off_idx = off_col + len(b_col)
        bin_blob = _pad4(b_pos + b_nrm + b_col + b_idx, b"\x00")

        pmin = pos.min(axis=0).tolist()
        pmax = pos.max(axis=0).tolist()

        gltf = {
            "asset": {"version": "2.0", "generator": "cereworld_holiday_liveops_pack_builder"},
            "scene": 0,
            "scenes": [{"nodes": [0]}],
            "nodes": [{"mesh": 0, "name": name}],
            "materials": [{
                "name": f"{name}_mat",
                "pbrMetallicRoughness": {"metallicFactor": 0.12, "roughnessFactor": 0.62},
                "emissiveFactor": list(emissive),
            }],
            "meshes": [{
                "name": name,
                "primitives": [{
                    "attributes": {"POSITION": 0, "NORMAL": 1, "COLOR_0": 2},
                    "indices": 3,
                    "material": 0,
                }],
            }],
            "buffers": [{"byteLength": len(bin_blob)}],
            "bufferViews": [
                {"buffer": 0, "byteOffset": off_pos, "byteLength": len(b_pos), "target": 34962},
                {"buffer": 0, "byteOffset": off_nrm, "byteLength": len(b_nrm), "target": 34962},
                {"buffer": 0, "byteOffset": off_col, "byteLength": len(b_col), "target": 34962},
                {"buffer": 0, "byteOffset": off_idx, "byteLength": len(b_idx), "target": 34963},
            ],
            "accessors": [
                {"bufferView": 0, "componentType": 5126, "count": len(pos), "type": "VEC3", "min": pmin, "max": pmax},
                {"bufferView": 1, "componentType": 5126, "count": len(nrm), "type": "VEC3"},
                {"bufferView": 2, "componentType": 5126, "count": len(col), "type": "VEC4"},
                {"bufferView": 3, "componentType": 5123, "count": len(idx), "type": "SCALAR"},
            ],
        }
        json_blob = _pad4(json.dumps(gltf, separators=(",", ":")).encode("utf-8"), b" ")
        total_len = 12 + 8 + len(json_blob) + 8 + len(bin_blob)
        header = struct.pack("<4sII", b"glTF", 2, total_len)
        c_json = struct.pack("<II", len(json_blob), 0x4E4F534A) + json_blob
        c_bin = struct.pack("<II", len(bin_blob), 0x004E4942) + bin_blob
        return header + c_json + c_bin


def build_seasonal_glbs(out_dir: Path) -> Dict[str, Path]:
    """Generate all 8 procedural 3D seasonal prop .glb files on disk."""
    assert_safe_target(out_dir, "seasonal_media_dir")
    out_dir.mkdir(parents=True, exist_ok=True)
    written: Dict[str, Path] = {}

    # 1. Winter Snowman
    m = MeshBuilder()
    snow = (0.94, 0.96, 1.0, 1.0)
    coal = (0.10, 0.11, 0.14, 1.0)
    scarf = (0.85, 0.14, 0.18, 1.0)
    carrot = (0.96, 0.45, 0.08, 1.0)
    m.add_sphere((0.0, 0.55, 0.0), 0.58, snow)
    m.add_sphere((0.0, 1.28, 0.0), 0.42, snow)
    m.add_sphere((0.0, 1.84, 0.0), 0.28, snow)
    m.add_cylinder((0.0, 1.56, 0.0), 0.34, 0.32, 0.12, scarf)  # scarf collar
    m.add_cone((0.0, 1.84, 0.26), 0.06, 0.32, carrot, axis="z")  # carrot nose
    m.add_sphere((-0.10, 1.92, 0.23), 0.04, coal, stacks=6, slices=8)
    m.add_sphere((0.10, 1.92, 0.23), 0.04, coal, stacks=6, slices=8)
    m.add_cylinder((0.0, 2.08, 0.0), 0.34, 0.34, 0.05, coal)  # hat brim
    m.add_cylinder((0.0, 2.13, 0.0), 0.21, 0.22, 0.34, coal)  # top hat
    p = out_dir / "winter_snowman_3d.glb"
    p.write_bytes(m.to_glb_bytes("winter_snowman_3d"))
    written["winter_snowman_3d.glb"] = p

    # 2. Winter Pine Tree
    m = MeshBuilder()
    m.add_cylinder((0.0, 0.0, 0.0), 0.24, 0.18, 0.85, (0.34, 0.21, 0.12, 1.0))
    m.add_cone((0.0, 0.70, 0.0), 1.15, 1.30, (0.10, 0.36, 0.18, 1.0))
    m.add_cone((0.0, 1.55, 0.0), 0.90, 1.15, (0.14, 0.44, 0.22, 1.0))
    m.add_cone((0.0, 2.30, 0.0), 0.64, 0.95, (0.88, 0.94, 0.98, 1.0))  # snow crown
    m.add_sphere((0.0, 3.30, 0.0), 0.15, (1.0, 0.86, 0.25, 1.0), stacks=6, slices=8)  # star
    p = out_dir / "winter_pine_tree_3d.glb"
    p.write_bytes(m.to_glb_bytes("winter_pine_tree_3d", emissive=(0.12, 0.10, 0.02)))
    written["winter_pine_tree_3d.glb"] = p

    # 3. Lunar Festival Lantern
    m = MeshBuilder()
    m.add_sphere((0.0, 1.20, 0.0), 0.48, (0.92, 0.12, 0.14, 1.0), scale_xyz=(1.0, 1.25, 1.0))
    m.add_cylinder((0.0, 1.72, 0.0), 0.26, 0.22, 0.14, (0.96, 0.78, 0.20, 1.0))
    m.add_cylinder((0.0, 0.56, 0.0), 0.22, 0.26, 0.14, (0.96, 0.78, 0.20, 1.0))
    m.add_cylinder((0.0, 0.10, 0.0), 0.05, 0.07, 0.46, (0.95, 0.22, 0.16, 1.0))  # tassel
    p = out_dir / "lunar_festival_lantern_3d.glb"
    p.write_bytes(m.to_glb_bytes("lunar_festival_lantern_3d", emissive=(0.35, 0.08, 0.02)))
    written["lunar_festival_lantern_3d.glb"] = p

    # 4. Harvest Jack-o'-Lantern
    m = MeshBuilder()
    m.add_sphere((0.0, 0.48, 0.0), 0.52, (0.95, 0.42, 0.06, 1.0), scale_xyz=(1.12, 0.88, 1.12))
    m.add_cylinder((0.0, 0.88, 0.0), 0.09, 0.06, 0.22, (0.20, 0.36, 0.12, 1.0))
    m.add_cone((-0.18, 0.55, 0.48), 0.09, 0.10, (1.0, 0.90, 0.25, 1.0), axis="z")
    m.add_cone((0.18, 0.55, 0.48), 0.09, 0.10, (1.0, 0.90, 0.25, 1.0), axis="z")
    p = out_dir / "harvest_jackolantern_3d.glb"
    p.write_bytes(m.to_glb_bytes("harvest_jackolantern_3d", emissive=(0.30, 0.14, 0.02)))
    written["harvest_jackolantern_3d.glb"] = p

    # 5. Solstice Sun Banner
    m = MeshBuilder()
    m.add_cylinder((0.0, 0.0, 0.0), 0.10, 0.08, 2.8, (0.86, 0.68, 0.24, 1.0))
    m.add_box((0.0, 1.75, 0.06), (0.85, 1.35, 0.05), (0.98, 0.72, 0.14, 1.0))
    m.add_sphere((0.0, 2.95, 0.0), 0.34, (1.0, 0.88, 0.28, 1.0), scale_xyz=(1.0, 1.0, 0.35))
    p = out_dir / "solstice_sun_banner_3d.glb"
    p.write_bytes(m.to_glb_bytes("solstice_sun_banner_3d", emissive=(0.24, 0.18, 0.04)))
    written["solstice_sun_banner_3d.glb"] = p

    # 6. Diwali Starlight Diya
    m = MeshBuilder()
    m.add_cylinder((0.0, 0.0, 0.0), 0.24, 0.48, 0.26, (0.76, 0.34, 0.18, 1.0))
    m.add_cylinder((0.0, 0.22, 0.0), 0.42, 0.40, 0.06, (0.96, 0.78, 0.22, 1.0))
    m.add_cone((0.0, 0.26, 0.0), 0.14, 0.42, (1.0, 0.85, 0.22, 1.0))
    p = out_dir / "diwali_starlight_diya_3d.glb"
    p.write_bytes(m.to_glb_bytes("diwali_starlight_diya_3d", emissive=(0.38, 0.22, 0.04)))
    written["diwali_starlight_diya_3d.glb"] = p

    # 7. Sakura Blossom Arch (Torii)
    m = MeshBuilder()
    verm = (0.88, 0.18, 0.14, 1.0)
    pink = (0.98, 0.72, 0.82, 1.0)
    m.add_cylinder((-1.10, 0.0, 0.0), 0.16, 0.13, 2.8, verm)
    m.add_cylinder((1.10, 0.0, 0.0), 0.16, 0.13, 2.8, verm)
    m.add_box((0.0, 2.75, 0.0), (2.95, 0.22, 0.28), verm)
    m.add_box((0.0, 2.25, 0.0), (2.45, 0.14, 0.18), verm)
    m.add_sphere((-1.15, 3.05, 0.0), 0.55, pink)
    m.add_sphere((1.15, 3.05, 0.0), 0.55, pink)
    m.add_sphere((0.0, 3.15, 0.0), 0.62, pink, scale_xyz=(1.4, 0.7, 0.9))
    p = out_dir / "sakura_blossom_arch_3d.glb"
    p.write_bytes(m.to_glb_bytes("sakura_blossom_arch_3d"))
    written["sakura_blossom_arch_3d.glb"] = p

    # 8. Carnival Feather Plume Crest
    m = MeshBuilder()
    m.add_cylinder((0.0, 0.0, 0.0), 0.36, 0.26, 0.45, (0.95, 0.78, 0.18, 1.0))
    m.add_cone((0.0, 0.45, 0.0), 0.26, 1.45, (0.10, 0.82, 0.76, 1.0))
    m.add_cone((-0.34, 0.45, 0.0), 0.20, 1.20, (0.96, 0.24, 0.62, 1.0))
    m.add_cone((0.34, 0.45, 0.0), 0.20, 1.20, (0.98, 0.82, 0.16, 1.0))
    p = out_dir / "carnival_feather_plume_3d.glb"
    p.write_bytes(m.to_glb_bytes("carnival_feather_plume_3d", emissive=(0.14, 0.12, 0.18)))
    written["carnival_feather_plume_3d.glb"] = p

    # 9. Valentine's Heart Arch (Ruby Heart)
    m = MeshBuilder()
    ruby = (0.85, 0.08, 0.20, 1.0)
    gold = (0.96, 0.78, 0.20, 1.0)
    m.add_cylinder((-1.0, 0.0, 0.0), 0.12, 0.12, 2.2, gold)
    m.add_cylinder((1.0, 0.0, 0.0), 0.12, 0.12, 2.2, gold)
    m.add_box((0.0, 2.1, 0.0), (2.35, 0.20, 0.25), gold)
    m.add_sphere((0.0, 2.35, 0.0), 0.50, ruby, scale_xyz=(1.0, 1.15, 0.65))
    m.add_sphere((-0.30, 2.50, 0.0), 0.40, ruby, scale_xyz=(1.0, 1.1, 0.6))
    m.add_sphere((0.30, 2.50, 0.0), 0.40, ruby, scale_xyz=(1.0, 1.1, 0.6))
    m.add_cone((0.0, 1.70, 0.0), 0.38, -0.45, ruby, axis="y") # inverted cone
    p = out_dir / "valentine_heart_arch_3d.glb"
    p.write_bytes(m.to_glb_bytes("valentine_heart_arch_3d", emissive=(0.35, 0.04, 0.10)))
    written["valentine_heart_arch_3d.glb"] = p

    # 10. Clover & Holi Color Rings
    m = MeshBuilder()
    clover_green = (0.14, 0.82, 0.22, 1.0)
    holi_yellow = (0.98, 0.82, 0.18, 1.0)
    holi_pink = (0.96, 0.22, 0.65, 1.0)
    holi_blue = (0.20, 0.62, 0.96, 1.0)
    m.add_cylinder((0.0, 0.0, 0.0), 0.32, 0.18, 1.8, (0.28, 0.18, 0.10, 1.0))
    m.add_sphere((-0.24, 2.0, 0.0), 0.28, clover_green, scale_xyz=(1.0, 1.0, 0.5))
    m.add_sphere((0.24, 2.0, 0.0), 0.28, clover_green, scale_xyz=(1.0, 1.0, 0.5))
    m.add_sphere((-0.12, 2.28, 0.0), 0.28, clover_green, scale_xyz=(1.0, 1.0, 0.5))
    m.add_sphere((0.12, 2.28, 0.0), 0.28, clover_green, scale_xyz=(1.0, 1.0, 0.5))
    m.add_sphere((0.0, 1.7, 0.0), 0.26, holi_yellow, scale_xyz=(1.0, 1.0, 0.5))
    m.add_sphere((0.0, 1.2, 0.0), 0.26, holi_pink, scale_xyz=(1.0, 1.0, 0.5))
    m.add_sphere((0.0, 0.7, 0.0), 0.26, holi_blue, scale_xyz=(1.0, 1.0, 0.5))
    p = out_dir / "clover_holi_totem_3d.glb"
    p.write_bytes(m.to_glb_bytes("clover_holi_totem_3d", emissive=(0.08, 0.22, 0.10)))
    written["clover_holi_totem_3d.glb"] = p

    # 11. Starlight Kite Banner
    m = MeshBuilder()
    m.add_cylinder((0.0, 0.0, 0.0), 0.08, 0.06, 3.2, (0.82, 0.76, 0.68, 1.0))
    m.add_box((0.0, 2.4, 0.08), (1.2, 1.2, 0.04), (0.16, 0.86, 0.92, 1.0)) # diamond top
    m.add_box((0.0, 1.8, 0.08), (0.85, 0.85, 0.04), (0.98, 0.76, 0.22, 1.0)) # diamond bottom
    m.add_cone((0.0, 0.8, 0.0), 0.16, -0.6, (0.96, 0.22, 0.24, 1.0), axis="y") # tail knot
    p = out_dir / "starlight_kite_banner_3d.glb"
    p.write_bytes(m.to_glb_bytes("starlight_kite_banner_3d", emissive=(0.12, 0.24, 0.22)))
    written["starlight_kite_banner_3d.glb"] = p

    # 12. Fireworks Star Mortar
    m = MeshBuilder()
    iron = (0.24, 0.26, 0.28, 1.0)
    gold = (0.95, 0.78, 0.20, 1.0)
    m.add_cylinder((0.0, 0.0, 0.0), 0.35, 0.32, 1.8, iron)
    m.add_cylinder((0.0, 1.8, 0.0), 0.34, 0.22, 0.20, gold)
    m.add_sphere((0.0, 2.25, 0.0), 0.16, (0.98, 0.22, 0.22, 1.0), scale_xyz=(1.0, 1.0, 1.0), stacks=4, slices=6)
    m.add_cone((0.0, 2.0, 0.0), 0.32, 0.24, gold, axis="y")
    p = out_dir / "fireworks_star_mortar_3d.glb"
    p.write_bytes(m.to_glb_bytes("fireworks_star_mortar_3d", emissive=(0.25, 0.15, 0.02)))
    written["fireworks_star_mortar_3d.glb"] = p

    # 13. Obon River Lantern
    m = MeshBuilder()
    wood = (0.32, 0.20, 0.12, 1.0)
    glow = (1.0, 0.92, 0.55, 1.0)
    m.add_box((0.0, 0.0, 0.0), (0.45, 0.12, 0.45), wood)
    m.add_box((0.0, 0.12, 0.0), (0.40, 0.18, 0.40), glow)
    for ox, oz in [(-0.20, -0.20), (0.20, -0.20), (-0.20, 0.20), (0.20, 0.20)]:
        m.add_cylinder((ox, 0.30, oz), 0.02, 0.02, 0.45, wood)
    m.add_box((0.0, 0.75, 0.0), (0.48, 0.06, 0.48), wood)
    p = out_dir / "obon_river_lantern_3d.glb"
    p.write_bytes(m.to_glb_bytes("obon_river_lantern_3d", emissive=(0.35, 0.25, 0.08)))
    written["obon_river_lantern_3d.glb"] = p

    # 14. Mooncake Jade Pavilion
    m = MeshBuilder()
    jade = (0.18, 0.72, 0.42, 1.0)
    gold = (0.96, 0.80, 0.22, 1.0)
    m.add_cylinder((0.0, 0.0, 0.0), 0.85, 0.85, 0.24, (0.45, 0.42, 0.40, 1.0))
    for px, pz in [(-0.55, -0.55), (0.55, -0.55), (-0.55, 0.55), (0.55, 0.55)]:
        m.add_cylinder((px, 0.24, pz), 0.08, 0.08, 1.6, jade)
    m.add_cone((0.0, 1.84, 0.0), 1.15, 0.75, gold)
    m.add_sphere((0.0, 2.70, 0.0), 0.12, (1.0, 1.0, 1.0, 1.0), scale_xyz=(1.0, 1.0, 1.0), stacks=4, slices=6)
    p = out_dir / "mooncake_jade_pavilion_3d.glb"
    p.write_bytes(m.to_glb_bytes("mooncake_jade_pavilion_3d", emissive=(0.08, 0.22, 0.12)))
    written["mooncake_jade_pavilion_3d.glb"] = p

    # 15. Marigold & Gratitude Altar
    m = MeshBuilder()
    marigold = (0.98, 0.65, 0.12, 1.0)
    deep_purple = (0.52, 0.16, 0.72, 1.0)
    wood = (0.36, 0.22, 0.14, 1.0)
    m.add_box((0.0, 0.0, 0.0), (1.6, 0.6, 0.8), wood)
    m.add_sphere((-0.45, 0.45, 0.0), 0.18, marigold)
    m.add_sphere((-0.15, 0.45, 0.20), 0.18, deep_purple)
    m.add_sphere((0.15, 0.45, -0.20), 0.18, marigold)
    m.add_sphere((0.45, 0.45, 0.0), 0.18, deep_purple)
    m.add_cylinder((0.0, 0.30, 0.0), 0.08, 0.06, 0.35, (0.92, 0.94, 0.96, 1.0)) # candles
    m.add_cone((0.0, 0.65, 0.0), 0.04, 0.12, (1.0, 0.86, 0.22, 1.0))
    p = out_dir / "marigold_gratitude_altar_3d.glb"
    p.write_bytes(m.to_glb_bytes("marigold_gratitude_altar_3d", emissive=(0.22, 0.14, 0.02)))
    written["marigold_gratitude_altar_3d.glb"] = p

    return written


# ── Stereo 44.1kHz Vorbis .ogg Seasonal Music Synthesizer ────────────────
TRACK_RECIPES: Tuple[Dict[str, Any], ...] = (
    {"file": "frost_bells_128bpm.ogg", "bpm": 128, "scale": [523.25, 587.33, 659.25, 783.99, 880.0, 1046.5], "bass": 130.81, "timbre": "bells"},
    {"file": "lantern_drums_136bpm.ogg", "bpm": 136, "scale": [293.66, 329.63, 392.0, 440.0, 523.25, 587.33], "bass": 146.83, "timbre": "drums"},
    {"file": "midnight_organ_132bpm.ogg", "bpm": 132, "scale": [220.0, 246.94, 261.63, 293.66, 329.63, 392.0], "bass": 110.0, "timbre": "organ"},
    {"file": "solstice_groove_124bpm.ogg", "bpm": 124, "scale": [349.23, 392.0, 440.0, 523.25, 587.33, 698.46], "bass": 174.61, "timbre": "marimba"},
    {"file": "starlight_sitar_118bpm.ogg", "bpm": 118, "scale": [261.63, 277.18, 329.63, 369.99, 392.0, 493.88], "bass": 130.81, "timbre": "sitar"},
    {"file": "sakura_koto_110bpm.ogg", "bpm": 110, "scale": [293.66, 329.63, 349.23, 440.0, 466.16, 587.33], "bass": 146.83, "timbre": "koto"},
    {"file": "carnival_samba_128bpm.ogg", "bpm": 128, "scale": [392.0, 440.0, 493.88, 523.25, 587.33, 659.25], "bass": 196.0, "timbre": "samba"},
    {"file": "heartlight_waltz_120bpm.ogg", "bpm": 120, "scale": [349.23, 392.0, 440.0, 523.25, 587.33, 659.25], "bass": 174.61, "timbre": "bells"},
    {"file": "emerald_jig_126bpm.ogg", "bpm": 126, "scale": [261.63, 293.66, 329.63, 392.0, 440.0, 523.25], "bass": 130.81, "timbre": "sitar"},
    {"file": "crescent_oud_116bpm.ogg", "bpm": 116, "scale": [220.0, 230.94, 277.18, 311.13, 329.63, 369.99], "bass": 110.0, "timbre": "organ"},
    {"file": "fireworks_fanfare_130bpm.ogg", "bpm": 130, "scale": [293.66, 349.23, 392.0, 440.0, 523.25, 587.33], "bass": 146.83, "timbre": "marimba"},
    {"file": "obon_flute_114bpm.ogg", "bpm": 114, "scale": [261.63, 293.66, 329.63, 349.23, 392.0, 440.0], "bass": 130.81, "timbre": "koto"},
    {"file": "moonlight_guzheng_108bpm.ogg", "bpm": 108, "scale": [293.66, 329.63, 369.99, 440.0, 493.88, 587.33], "bass": 146.83, "timbre": "sitar"},
    {"file": "autumn_hearth_112bpm.ogg", "bpm": 112, "scale": [261.63, 311.13, 349.23, 392.0, 415.30, 466.16], "bass": 130.81, "timbre": "marimba"},
)


def synthesize_seasonal_ogg(recipe: Dict[str, Any], out_path: Path, duration_s: float = 16.0, sr: int = 44100) -> Path:
    """Synthesize a stereo 44.1kHz musical loop and encode to Vorbis .ogg via ffmpeg."""
    assert_safe_target(out_path, "seasonal_ogg")
    n = int(sr * duration_s)
    t = np.linspace(0.0, duration_s, n, endpoint=False, dtype=np.float64)
    bpm = float(recipe["bpm"])
    beat_s = 60.0 / bpm
    scale = recipe["scale"]
    bass = float(recipe["bass"])
    timbre = recipe["timbre"]

    # Warm stereo harmonic pad + bass foundation
    left = 0.16 * np.sin(2.0 * np.pi * bass * t) + 0.08 * np.sin(2.0 * np.pi * bass * 1.5 * t + 0.3)
    right = 0.16 * np.sin(2.0 * np.pi * bass * t + 0.08) + 0.08 * np.sin(2.0 * np.pi * bass * 2.0 * t + 0.6)

    # Beat-locked melodic arpeggio + rhythmic percussion
    step_s = beat_s * 0.5
    n_steps = int(duration_s / step_s)
    for step in range(n_steps):
        st = int(step * step_s * sr)
        en = min(n, st + int(step_s * 1.4 * sr))
        if en <= st:
            continue
        lt = np.linspace(0.0, (en - st) / float(sr), en - st, endpoint=False)
        freq = float(scale[(step * 3 + (step // 4)) % len(scale)])
        decay = 5.5 if timbre in ("bells", "koto", "marimba") else (3.0 if timbre == "organ" else 4.2)
        env = np.exp(-decay * lt) * (1.0 - np.exp(-90.0 * lt))
        if timbre == "bells":
            sig = 0.32 * env * (np.sin(2.0 * np.pi * freq * lt) + 0.45 * np.sin(2.0 * np.pi * freq * 2.76 * lt))
        elif timbre == "organ":
            sig = 0.28 * env * (np.sin(2.0 * np.pi * freq * lt) + 0.5 * np.sin(2.0 * np.pi * freq * 2.0 * lt) + 0.25 * np.sin(2.0 * np.pi * freq * 3.0 * lt))
        elif timbre == "sitar":
            vib = 1.0 + 0.008 * np.sin(2.0 * np.pi * 6.0 * lt)
            sig = 0.30 * env * (np.sin(2.0 * np.pi * freq * vib * lt) + 0.4 * np.sin(2.0 * np.pi * freq * 2.0 * lt))
        else:
            sig = 0.30 * env * (np.sin(2.0 * np.pi * freq * lt) + 0.35 * np.sin(2.0 * np.pi * freq * 2.0 * lt))

        pan = 0.5 + 0.28 * math.sin(step * 0.9)
        left[st:en] += sig * (1.0 - pan * 0.5)
        right[st:en] += sig * (0.5 + pan * 0.5)

        # Low kick / taiko / surdo pulse on downbeats
        if step % 2 == 0:
            k_en = min(n, st + int(0.14 * sr))
            kt = np.linspace(0.0, (k_en - st) / float(sr), k_en - st, endpoint=False)
            kf = 120.0 * np.exp(-18.0 * kt) + 46.0
            kick = 0.28 * np.exp(-14.0 * kt) * np.sin(2.0 * np.pi * np.cumsum(kf) / sr)
            left[st:k_en] += kick
            right[st:k_en] += kick

    # Smooth 40ms edge fade for click-free seamless looping + -15 LUFS target RMS (~0.18)
    fade = min(int(0.04 * sr), n // 8)
    ramp = np.linspace(0.0, 1.0, fade)
    left[:fade] *= ramp
    right[:fade] *= ramp
    left[-fade:] *= ramp[::-1]
    right[-fade:] *= ramp[::-1]

    stereo = np.stack([left, right], axis=1)
    rms = float(np.sqrt(np.mean(stereo * stereo) + 1e-9))
    stereo = np.clip(stereo * (0.18 / rms), -0.92, 0.92)
    pcm16 = (stereo * 32767.0).astype(np.int16)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg", "-y", "-nostdin", "-hide_banner", "-loglevel", "error",
        "-f", "s16le", "-ar", str(sr), "-ac", "2", "-i", "pipe:0",
        "-c:a", "libvorbis", "-q:a", "5", str(out_path),
    ]
    res = subprocess.run(cmd, input=pcm16.tobytes(), capture_output=True, timeout=60, check=False)
    if res.returncode != 0 or not out_path.is_file():
        raise RuntimeError(f"ffmpeg ogg encode failed for {out_path}: {res.stderr.decode('utf-8', 'ignore')[-400:]}")
    return out_path


# ── Complete Seasonal Manifest + Ethical Economy LiveOps Config ──────────
def build_manifests(
    seasonal_media_dir: Path,
    liveops_dir: Path,
) -> Tuple[Path, Path]:
    """Write seasonal_events_manifest.json and economy_liveops_config.json atomically."""
    assert_safe_target(liveops_dir, "liveops_dir")
    liveops_dir.mkdir(parents=True, exist_ok=True)

    events = [
        {
            "id": "winter_frost",
            "name": "Winter Frost Festival",
            "month": 12,
            "date_window": {"start_mmdd": "12-15", "end_mmdd": "12-31"},
            "weather_override": "snowfall_aurora",
            "props_3d": [
                str(seasonal_media_dir / "winter_snowman_3d.glb"),
                str(seasonal_media_dir / "winter_pine_tree_3d.glb"),
            ],
            "audio_track": str(seasonal_media_dir / "frost_bells_128bpm.ogg"),
            "festival_currency": "frost_star_tokens",
            "quest_chain": [
                {"id": "wf_q1", "title": "Build the Citadel Snowman", "reward_tokens": 50},
                {"id": "wf_q2", "title": "Light the Solstice Pine Beacons", "reward_tokens": 75},
                {"id": "wf_q3", "title": "Escort the Winter Gift Caravan", "reward_tokens": 120},
            ],
            "npc_greetings": {
                "Warden Lyra": "Stay warm by the snow-lit gate, friend — the Frost Festival bells are ringing!",
                "Merchant Orin": "Hot spiced cider and Frost Star trinkets! Zero guild tax all Winter Festival!",
                "Master Haru": "Even falling snow teaches stillness beneath the pine lantern.",
            },
            "storefront_bundle": {
                "sku_id": "bundle_winter_frost_cosmetic",
                "label": "Winter Frost Cloak & Snowman Emote",
                "price_usd": 9.99,
                "cosmetic_only": True,
                "combat_power_delta": 0.0,
            },
            "regional_localization": {
                "regions": ["US", "EU", "CA", "AU_SUMMER", "NZ_SUMMER"],
                "localized_titles": {
                    "en": "Winter Frost Festival",
                    "es": "Festival de la Escarcha Invernal",
                    "ja": "冬の霜祭り",
                    "ko": "겨울 서리 축제",
                    "fr": "Festival du Givre d'Hiver",
                    "de": "Winterfrost-Festival",
                },
                "southern_hemisphere_variant": {
                    "enabled": True,
                    "regions": ["AU", "NZ", "CL", "AR", "BR", "ZA"],
                    "title": "Midsummer Starlight Festival",
                    "weather_override": "warm_firefly_evening",
                },
            },
        },
        {
            "id": "lunar_lantern",
            "name": "Lunar Lantern Festival",
            "month": 1,
            "date_window": {"start_mmdd": "01-25", "end_mmdd": "02-10"},
            "weather_override": "golden_lantern_sky",
            "props_3d": [str(seasonal_media_dir / "lunar_festival_lantern_3d.glb")],
            "audio_track": str(seasonal_media_dir / "lantern_drums_136bpm.ogg"),
            "festival_currency": "crimson_lantern_seals",
            "quest_chain": [
                {"id": "ll_q1", "title": "Release Ten Harbor Sky Lanterns", "reward_tokens": 60},
                {"id": "ll_q2", "title": "Solve the Dragon Riddle Scrolls", "reward_tokens": 80},
                {"id": "ll_q3", "title": "Join the Midnight Drum Procession", "reward_tokens": 120},
            ],
            "npc_greetings": {
                "Fixer Kade": "Lantern drones are lighting up Pier Nine — lucky new year, runner!",
                "Scribe Aoi": "May red silk lanterns guide your calligraphy and blade this new moon.",
                "Crew Chief Marco": "Red-and-gold livery looks electric under the festival lights!",
            },
            "storefront_bundle": {
                "sku_id": "bundle_lunar_lantern_cosmetic",
                "label": "Crimson Lantern Glider & Fireworks Pack",
                "price_usd": 9.99,
                "cosmetic_only": True,
                "combat_power_delta": 0.0,
            },
            "regional_localization": {
                "regions": ["CN", "KR", "VN", "TW", "SG", "GLOBAL"],
                "localized_titles": {
                    "en": "Lunar Lantern Festival",
                    "zh": "新春花灯节",
                    "ko": "설날 연등 축제",
                    "vi": "Lễ Hội Đèn Lồng Tết",
                    "es": "Festival de los Faroles Lunares",
                },
                "southern_hemisphere_variant": {"enabled": True, "regions": ["AU", "NZ"], "title": "Lunar Summer Lantern Nights"},
            },
        },
        {
            "id": "harvest_haunt",
            "name": "Harvest Moon Haunt",
            "month": 10,
            "date_window": {"start_mmdd": "10-20", "end_mmdd": "10-31"},
            "weather_override": "amber_autumn_mist",
            "props_3d": [str(seasonal_media_dir / "harvest_jackolantern_3d.glb")],
            "audio_track": str(seasonal_media_dir / "midnight_organ_132bpm.ogg"),
            "festival_currency": "pumpkin_wisp_charms",
            "quest_chain": [
                {"id": "hh_q1", "title": "Carve the Catacomb Ward Pumpkins", "reward_tokens": 55},
                {"id": "hh_q2", "title": "Track the Phantom Organ Echo", "reward_tokens": 85},
                {"id": "hh_q3", "title": "Survive the Harvest Masquerade Duel", "reward_tokens": 110},
            ],
            "npc_greetings": {
                "Delver Bram": "Even the crypt skeletons are wearing carved pumpkin helms tonight!",
                "Announcer Cassius": "Step into the lantern-lit arena for our Harvest Masquerade exhibition!",
                "Warden Lyra": "Keep a glowing jack-o'-lantern by the bastion — autumn mists play tricks.",
            },
            "storefront_bundle": {
                "sku_id": "bundle_harvest_haunt_cosmetic",
                "label": "Masquerade Cape & Candle Pet Skin",
                "price_usd": 7.99,
                "cosmetic_only": True,
                "combat_power_delta": 0.0,
            },
            "regional_localization": {
                "regions": ["US", "EU", "MX", "GLOBAL"],
                "localized_titles": {
                    "en": "Harvest Moon Haunt",
                    "es": "Noche de Cosecha y Ofrendas",
                    "ja": "収穫月の仮装祭",
                    "ko": "수확달 가장 축제",
                },
                "southern_hemisphere_variant": {"enabled": True, "regions": ["CL", "AR", "AU"], "title": "Spring Moon Masquerade"},
            },
        },
        {
            "id": "summer_solstice",
            "name": "Summer Solstice Carnival",
            "month": 6,
            "date_window": {"start_mmdd": "06-18", "end_mmdd": "06-30"},
            "weather_override": "golden_sunburst_clear",
            "props_3d": [str(seasonal_media_dir / "solstice_sun_banner_3d.glb")],
            "audio_track": str(seasonal_media_dir / "solstice_groove_124bpm.ogg"),
            "festival_currency": "suncrest_medallions",
            "quest_chain": [
                {"id": "ss_q1", "title": "Raise the Sunburst Banners", "reward_tokens": 50},
                {"id": "ss_q2", "title": "Golden Hour Speedway Time Trial", "reward_tokens": 90},
                {"id": "ss_q3", "title": "Champion of the Longest Day", "reward_tokens": 120},
            ],
            "npc_greetings": {
                "Rival Elena": "Solstice sunset lasts twice as long — perfect grip for a record lap!",
                "Judge Aurelia": "Sunlight fills the marble colosseum for our Solstice Games.",
                "Merchant Orin": "Summer parasols and sun-woven cloaks fresh off the caravan!",
            },
            "storefront_bundle": {
                "sku_id": "bundle_summer_solstice_cosmetic",
                "label": "Solstice Sun-Weave Outfit & Surf Emote",
                "price_usd": 7.99,
                "cosmetic_only": True,
                "combat_power_delta": 0.0,
            },
            "regional_localization": {
                "regions": ["GLOBAL", "EU", "US"],
                "localized_titles": {
                    "en": "Summer Solstice Carnival",
                    "es": "Carnaval del Solsticio",
                    "pt": "Festival do Solstício",
                    "fr": "Carnaval du Solstice d'Été",
                },
                "southern_hemisphere_variant": {"enabled": True, "regions": ["CL", "AR", "AU", "NZ"], "title": "Inti Raymi / Midwinter Hearth Festival"},
            },
        },
        {
            "id": "diwali_lights",
            "name": "Festival of Starlight (Diwali)",
            "month": 10,
            "date_window": {"start_mmdd": "10-28", "end_mmdd": "11-06"},
            "weather_override": "warm_starlight_lamps",
            "props_3d": [str(seasonal_media_dir / "diwali_starlight_diya_3d.glb")],
            "audio_track": str(seasonal_media_dir / "starlight_sitar_118bpm.ogg"),
            "festival_currency": "diya_flame_tokens",
            "quest_chain": [
                {"id": "dw_q1", "title": "Kindle a Hundred Courtyard Diyas", "reward_tokens": 60},
                {"id": "dw_q2", "title": "Craft the Rangoli Star Mosaic", "reward_tokens": 80},
                {"id": "dw_q3", "title": "Share Sweets Across All Six Realms", "reward_tokens": 110},
            ],
            "npc_greetings": {
                "Archivist Sol": "Shubh Deepavali! A thousand golden lamps banish every shadow from the frontier.",
                "Master Haru": "Warm oil lamps shimmer across the temple waterfall tonight.",
                "Merchant Orin": "Festival sweets and brass diyas — prosperity to your journey!",
            },
            "storefront_bundle": {
                "sku_id": "bundle_diwali_starlight_cosmetic",
                "label": "Golden Diya Aura & Rangoli Trail",
                "price_usd": 6.99,
                "cosmetic_only": True,
                "combat_power_delta": 0.0,
            },
            "regional_localization": {
                "regions": ["IN", "SG", "MY", "GLOBAL"],
                "localized_titles": {
                    "en": "Festival of Starlight (Diwali)",
                    "hi": "दीपावली प्रकाश उत्सव",
                    "ta": "தீபாவளி ஒளித் திருவிழா",
                    "es": "Festival de las Luces (Diwali)",
                },
                "southern_hemisphere_variant": {"enabled": True, "regions": ["AU", "NZ", "ZA"], "title": "Spring Festival of Lights (Diwali)"},
            },
        },
        {
            "id": "sakura_golden_week",
            "name": "Sakura Blossom Week",
            "month": 4,
            "date_window": {"start_mmdd": "04-29", "end_mmdd": "05-06"},
            "weather_override": "drifting_sakura_petals",
            "props_3d": [str(seasonal_media_dir / "sakura_blossom_arch_3d.glb")],
            "audio_track": str(seasonal_media_dir / "sakura_koto_110bpm.ogg"),
            "festival_currency": "sakura_petal_charms",
            "quest_chain": [
                {"id": "sk_q1", "title": "Walk Beneath the Vermilion Blossom Arch", "reward_tokens": 50},
                {"id": "sk_q2", "title": "Compose Three Haiku by the Waterfall", "reward_tokens": 75},
                {"id": "sk_q3", "title": "Host the Sanctuary Tea Ceremony", "reward_tokens": 105},
            ],
            "npc_greetings": {
                "Master Haru": "Cherry petals drift across the courtyard — welcome to Sakura Week.",
                "Gardener Kenji": "Every blossom tree is in peak bloom today! Come see the new torii arch.",
                "Scribe Aoi": "Spring ink flows lightest when pink petals settle on the page.",
            },
            "storefront_bundle": {
                "sku_id": "bundle_sakura_blossom_cosmetic",
                "label": "Sakura Petal Trail & Koto Emote",
                "price_usd": 7.99,
                "cosmetic_only": True,
                "combat_power_delta": 0.0,
            },
            "regional_localization": {
                "regions": ["JP", "KR", "GLOBAL"],
                "localized_titles": {
                    "en": "Sakura Blossom Week",
                    "ja": "桜まつり・ゴールデンウィーク",
                    "ko": "벚꽃 축제 주간",
                    "zh": "樱花祭庆典",
                },
                "southern_hemisphere_variant": {"enabled": True, "regions": ["AU", "CL"], "title": "Autumn Maple & Blossom Week"},
            },
        },
        {
            "id": "carnival_rio",
            "name": "Suncrest Carnival",
            "month": 2,
            "date_window": {"start_mmdd": "02-20", "end_mmdd": "03-02"},
            "weather_override": "confetti_sunset_parade",
            "props_3d": [str(seasonal_media_dir / "carnival_feather_plume_3d.glb")],
            "audio_track": str(seasonal_media_dir / "carnival_samba_128bpm.ogg"),
            "festival_currency": "carnival_plume_coins",
            "quest_chain": [
                {"id": "cr_q1", "title": "Decorate the Harbor Parade Float", "reward_tokens": 60},
                {"id": "cr_q2", "title": "Rhythm Drift on Sunset Speedway", "reward_tokens": 85},
                {"id": "cr_q3", "title": "Grand Masquerade Finale", "reward_tokens": 120},
            ],
            "npc_greetings": {
                "Crew Chief Marco": "Samba drums are shaking the pit lane — Carnival Weekend is live!",
                "Fixer Kade": "Even Neon Harbor swaps rain for gold confetti during Suncrest Carnival.",
                "Announcer Cassius": "Dance, parry, and dazzle the crowd for the Carnival Plume crown!",
            },
            "storefront_bundle": {
                "sku_id": "bundle_suncrest_carnival_cosmetic",
                "label": "Carnival Plume Mantle & Samba Dance Emote",
                "price_usd": 7.99,
                "cosmetic_only": True,
                "combat_power_delta": 0.0,
            },
            "regional_localization": {
                "regions": ["BR", "CL", "MX", "CO", "AR", "LATAM"],
                "localized_titles": {
                    "en": "Suncrest Carnival",
                    "pt": "Carnaval do Sol Nascente",
                    "es": "Carnaval de la Cresta Solar",
                    "th": "เทศกาลคาร์นิวัลซันเครสต์",
                },
                "southern_hemisphere_variant": {"enabled": True, "regions": ["BR", "CL", "AR"], "title": "Carnaval de Verão / Verano"},
            },
        },
        {
            "id": "valentines_heartlight",
            "name": "Valentine's Heartlight Festival",
            "month": 2,
            "date_window": {"start_mmdd": "02-10", "end_mmdd": "02-16"},
            "weather_override": "rose_bloom_breeze",
            "props_3d": [str(seasonal_media_dir / "valentine_heart_arch_3d.glb")],
            "audio_track": str(seasonal_media_dir / "heartlight_waltz_120bpm.ogg"),
            "festival_currency": "ruby_heart_tokens",
            "quest_chain": [
                {"id": "vh_q1", "title": "Carve the Grand Ruby Heart Arch", "reward_tokens": 50},
                {"id": "vh_q2", "title": "Deliver Heartlight Wishes across CereWorlds", "reward_tokens": 75},
                {"id": "vh_q3", "title": "Host the Sanctuary Cupid's Banquet", "reward_tokens": 110},
            ],
            "npc_greetings": {
                "Warden Lyra": "Warmth is in the air! The Heartlight Arch is glowing crimson by the gate.",
                "Merchant Orin": "A gift for your companion? We have ruby pendants and heart-woven cloaks!",
                "Master Haru": "Kindness is the highest form of strength. Share your blessings today.",
            },
            "storefront_bundle": {
                "sku_id": "bundle_valentines_heartlight_cosmetic",
                "label": "Cupid's Cloak & Heartlight Aura",
                "price_usd": 7.99,
                "cosmetic_only": True,
                "combat_power_delta": 0.0,
            },
            "regional_localization": {
                "regions": ["US", "GB", "FR", "GLOBAL"],
                "localized_titles": {
                    "en": "Valentine's Heartlight Festival",
                    "es": "Festival de los Corazones Luminosos",
                    "fr": "Festival des Lumières Coeurs",
                },
                "southern_hemisphere_variant": {"enabled": True, "regions": ["AU", "NZ", "ZA"], "title": "Heartlight Summer Soirée"},
            },
        },
        {
            "id": "march_clover_holi",
            "name": "Emerald Clover & Holi Festival",
            "month": 3,
            "date_window": {"start_mmdd": "03-12", "end_mmdd": "03-18"},
            "weather_override": "vibrant_color_powder",
            "props_3d": [str(seasonal_media_dir / "clover_holi_totem_3d.glb")],
            "audio_track": str(seasonal_media_dir / "emerald_jig_126bpm.ogg"),
            "festival_currency": "shamrock_holi_coins",
            "quest_chain": [
                {"id": "ch_q1", "title": "Gather the Tri-Leaf Clover Totem Parts", "reward_tokens": 55},
                {"id": "ch_q2", "title": "Mix the Sacred Pigments for Holi", "reward_tokens": 80},
                {"id": "ch_q3", "title": "Lead the Vibrant Color Parade", "reward_tokens": 110},
            ],
            "npc_greetings": {
                "Gardener Kenji": "The shamrocks are blooming! A great day for new beginnings and colorful powders.",
                "Fixer Kade": "Watch out for the splash zone—this parade is going to be a mess in the best way!",
                "Announcer Cassius": "Step into the color mist for our Grand Emerald Jig!",
            },
            "storefront_bundle": {
                "sku_id": "bundle_march_clover_holi_cosmetic",
                "label": "Color-Trail Cloak & Shamrock Pet",
                "price_usd": 6.99,
                "cosmetic_only": True,
                "combat_power_delta": 0.0,
            },
            "regional_localization": {
                "regions": ["IE", "IN", "GLOBAL"],
                "localized_titles": {
                    "en": "Emerald Clover & Holi Festival",
                    "hi": "होली और शैमरॉक उत्सव",
                    "ga": "Féile Seamróg agus Holi",
                },
                "southern_hemisphere_variant": {"enabled": True, "regions": ["CL", "AR"], "title": "Autumn Emerald Jig"},
            },
        },
        {
            "id": "may_kites_eid",
            "name": "Crescent Kites & Eid Banner",
            "month": 5,
            "date_window": {"start_mmdd": "05-08", "end_mmdd": "05-14"},
            "weather_override": "high_breezy_skies",
            "props_3d": [str(seasonal_media_dir / "starlight_kite_banner_3d.glb")],
            "audio_track": str(seasonal_media_dir / "crescent_oud_116bpm.ogg"),
            "festival_currency": "sky_kite_charms",
            "quest_chain": [
                {"id": "ke_q1", "title": "Stitch the Crescent Starlight Kite", "reward_tokens": 50},
                {"id": "ke_q2", "title": "Raise the High-Breeze Banners", "reward_tokens": 75},
                {"id": "ke_q3", "title": "Race the Kites over the Speedways", "reward_tokens": 110},
            ],
            "npc_greetings": {
                "Rival Elena": "The winds are perfect today—don't let my kites out-fly yours!",
                "Archivist Sol": "The crescent banners sway in the wind. A beautiful sight for all realms.",
                "Merchant Orin": "I've brought special silk for new kites. They fly much higher!",
            },
            "storefront_bundle": {
                "sku_id": "bundle_may_kites_eid_cosmetic",
                "label": "Crescent Glider Trail & Kite Pet",
                "price_usd": 7.99,
                "cosmetic_only": True,
                "combat_power_delta": 0.0,
            },
            "regional_localization": {
                "regions": ["GLOBAL", "MX", "TR", "PK"],
                "localized_titles": {
                    "en": "Crescent Kites & Eid Banner",
                    "es": "Cometas y Pendones de Eid",
                    "tr": "Hilal Uçurtma ve Eid Baneri",
                },
                "southern_hemisphere_variant": {"enabled": True, "regions": ["AU", "NZ"], "title": "Spring Wind Festival"},
            },
        },
        {
            "id": "july_fireworks",
            "name": "Independence Star Mortar Jubilee",
            "month": 7,
            "date_window": {"start_mmdd": "07-01", "end_mmdd": "07-06"},
            "weather_override": "star_mortar_sky",
            "props_3d": [str(seasonal_media_dir / "fireworks_star_mortar_3d.glb")],
            "audio_track": str(seasonal_media_dir / "fireworks_fanfare_130bpm.ogg"),
            "festival_currency": "jubilee_sparks",
            "quest_chain": [
                {"id": "jf_q1", "title": "Load the Iron Star Mortar", "reward_tokens": 60},
                {"id": "jf_q2", "title": "Align the Pyrotechnic Timing Fuses", "reward_tokens": 85},
                {"id": "jf_q3", "title": "Ignite the Grand Independence Jubilee", "reward_tokens": 120},
            ],
            "npc_greetings": {
                "Crew Chief Marco": "Safety first, but this mortar is going to paint the sky a brilliant red, white, and blue!",
                "Announcer Cassius": "Look up, runners! The Starlight Jubilee is starting!",
                "Warden Lyra": "The night sky is our canvas tonight. Enjoy the show.",
            },
            "storefront_bundle": {
                "sku_id": "bundle_july_fireworks_cosmetic",
                "label": "Jubilee Sparkler Trail & Mortar Hat",
                "price_usd": 7.99,
                "cosmetic_only": True,
                "combat_power_delta": 0.0,
            },
            "regional_localization": {
                "regions": ["US", "CA", "FR", "GLOBAL"],
                "localized_titles": {
                    "en": "Independence Star Mortar Jubilee",
                    "fr": "Fête Nationale des Étoiles",
                    "es": "Jubileo de Morteros Estelares",
                },
                "southern_hemisphere_variant": {"enabled": True, "regions": ["AU", "NZ"], "title": "Mid-Winter Sparks Jubilee"},
            },
        },
        {
            "id": "august_obon_lanterns",
            "name": "Obon River Lantern Glow",
            "month": 8,
            "date_window": {"start_mmdd": "08-12", "end_mmdd": "08-18"},
            "weather_override": "misty_river_glow",
            "props_3d": [str(seasonal_media_dir / "obon_river_lantern_3d.glb")],
            "audio_track": str(seasonal_media_dir / "obon_flute_114bpm.ogg"),
            "festival_currency": "river_glow_seals",
            "quest_chain": [
                {"id": "ol_q1", "title": "Carve the Wooden River Lantern", "reward_tokens": 50},
                {"id": "ol_q2", "title": "Guide the Spirit Currents with Light", "reward_tokens": 75},
                {"id": "ol_q3", "title": "Release the Lanterns into the Catacombs", "reward_tokens": 110},
            ],
            "npc_greetings": {
                "Scribe Aoi": "The river glows with the light of ancestors. Peace be upon your journey.",
                "Master Haru": "Watch the water carry the light away. It teaches us to let go.",
                "Delver Bram": "Even down here in the dark, the river lanterns guide the way.",
            },
            "storefront_bundle": {
                "sku_id": "bundle_august_obon_lanterns_cosmetic",
                "label": "River Spirit Pet & Glow Cloak",
                "price_usd": 7.99,
                "cosmetic_only": True,
                "combat_power_delta": 0.0,
            },
            "regional_localization": {
                "regions": ["JP", "GLOBAL"],
                "localized_titles": {
                    "en": "Obon River Lantern Glow",
                    "ja": "盆提灯の灯り",
                },
                "southern_hemisphere_variant": {"enabled": True, "regions": ["CL", "AR"], "title": "Winter Light Guide"},
            },
        },
        {
            "id": "september_midautumn_chuseok",
            "name": "Jade Mooncake Pavilion",
            "month": 9,
            "date_window": {"start_mmdd": "09-15", "end_mmdd": "09-21"},
            "weather_override": "crystal_full_moon",
            "props_3d": [str(seasonal_media_dir / "mooncake_jade_pavilion_3d.glb")],
            "audio_track": str(seasonal_media_dir / "moonlight_guzheng_108bpm.ogg"),
            "festival_currency": "jade_moon_stones",
            "quest_chain": [
                {"id": "sm_q1", "title": "Bake the Five-Kernel Jade Mooncakes", "reward_tokens": 55},
                {"id": "sm_q2", "title": "Decorate the Pavilion for the Full Moon", "reward_tokens": 80},
                {"id": "sm_q3", "title": "Host the Grand Moonlight Tea Gathering", "reward_tokens": 110},
            ],
            "npc_greetings": {
                "Gardener Kenji": "The jade pavilion is ready. The moon is at its brightest tonight.",
                "Archivist Sol": "May the full moon bring clarity and prosperity to your house.",
                "Merchant Orin": "Sweet bean paste and lotus seed pastes—fresh from the pavilion!",
            },
            "storefront_bundle": {
                "sku_id": "bundle_september_midautumn_cosmetic",
                "label": "Mooncake Tray & Jade Rabbit Pet",
                "price_usd": 7.99,
                "cosmetic_only": True,
                "combat_power_delta": 0.0,
            },
            "regional_localization": {
                "regions": ["CN", "KR", "GLOBAL"],
                "localized_titles": {
                    "en": "Jade Mooncake Pavilion",
                    "zh": "中秋玉亭月饼节",
                    "ko": "추석 옥정자 축제",
                },
                "southern_hemisphere_variant": {"enabled": True, "regions": ["CL", "BR"], "title": "Spring Moon Pavilion"},
            },
        },
        {
            "id": "november_gratitude_krathong",
            "name": "Marigold & Gratitude Altar",
            "month": 11,
            "date_window": {"start_mmdd": "11-08", "end_mmdd": "11-14"},
            "weather_override": "warm_autumn_marigolds",
            "props_3d": [str(seasonal_media_dir / "marigold_gratitude_altar_3d.glb")],
            "audio_track": str(seasonal_media_dir / "autumn_hearth_112bpm.ogg"),
            "festival_currency": "hearth_gratitude_leaves",
            "quest_chain": [
                {"id": "gk_q1", "title": "Weave the Marigold Petal Altar", "reward_tokens": 50},
                {"id": "gk_q2", "title": "Share Stories of Mentorship and Lore", "reward_tokens": 75},
                {"id": "gk_q3", "title": "Ignite the Hearth of Gratitude", "reward_tokens": 110},
            ],
            "npc_greetings": {
                "Archivist Sol": "What are you grateful for today? The marigolds glow warmly by the hearth.",
                "Warden Lyra": "The autumn leaves fall, but our hearts are full. Thank you for your service.",
                "Master Haru": "Honor those who walked before you. The altar is a bridge of light.",
            },
            "storefront_bundle": {
                "sku_id": "bundle_november_gratitude_cosmetic",
                "label": "Marigold Cloak & Hearth Ember Pet",
                "price_usd": 7.99,
                "cosmetic_only": True,
                "combat_power_delta": 0.0,
            },
            "regional_localization": {
                "regions": ["US", "MX", "TH", "GLOBAL"],
                "localized_titles": {
                    "en": "Marigold & Gratitude Altar",
                    "es": "Altar de Cempasúchil y Gratitud",
                    "th": "เทศกาลลอยกระทงและวันขอบคุณ",
                },
                "southern_hemisphere_variant": {"enabled": True, "regions": ["AU", "NZ", "ZA"], "title": "Spring Hearth Festival"},
            },
        },
        {
            "id": "sept_oktoberfest",
            "name": "Oktoberfest Golden Wrench Jubilee",
            "month": 9,
            "date_window": {"start_mmdd": "09-22", "end_mmdd": "09-30"},
            "weather_override": "golden_autumn_breezy",
            "props_3d": [str(seasonal_media_dir / "mooncake_jade_pavilion_3d.glb")],
            "audio_track": str(seasonal_media_dir / "autumn_hearth_112bpm.ogg"),
            "festival_currency": "golden_wrench_tokens",
            "quest_chain": [
                {"id": "ok_q1", "title": "Assemble the Grand Golden Wrench Banner", "reward_tokens": 60},
                {"id": "ok_q2", "title": "Speedway Time Trial for the Copper Mug", "reward_tokens": 85},
                {"id": "ok_q3", "title": "Lead the Golden Engine Grand Parade", "reward_tokens": 120},
            ],
            "npc_greetings": {
                "Crew Chief Marco": "The engines are roaring! The Grand Golden Wrench Jubilee is here to stay!",
                "Rival Elena": "Drift like the wind—this track is yours for the taking during Oktoberfest!",
                "Merchant Orin": "Get your copper mugs and engine-themed liveries! Beautiful workmanship!",
            },
            "storefront_bundle": {
                "sku_id": "bundle_sept_oktoberfest_cosmetic",
                "label": "Golden Wrench Glider & Engine Pet",
                "price_usd": 7.99,
                "cosmetic_only": True,
                "combat_power_delta": 0.0,
            },
            "regional_localization": {
                "regions": ["DE", "GLOBAL"],
                "localized_titles": {
                    "en": "Oktoberfest Golden Wrench Jubilee",
                    "de": "Oktoberfest Golden Wrench Jubilee",
                },
                "southern_hemisphere_variant": {"enabled": True, "regions": ["AU", "NZ"], "title": "Autumn Speed Jubilee"},
            },
        },
        {
            "id": "dec_midwinter_lights",
            "name": "Midwinter Hearthlight Gala",
            "month": 12,
            "date_window": {"start_mmdd": "12-20", "end_mmdd": "12-26"},
            "weather_override": "gentle_snowfall_hearth",
            "props_3d": [str(seasonal_media_dir / "obon_river_lantern_3d.glb")],
            "audio_track": str(seasonal_media_dir / "midnight_organ_132bpm.ogg"),
            "festival_currency": "hearthlight_coals",
            "quest_chain": [
                {"id": "mw_q1", "title": "Carve the Grand Hearthlight Centerpiece", "reward_tokens": 50},
                {"id": "mw_q2", "title": "Distribute Warmth to the Outlying Bases", "reward_tokens": 75},
                {"id": "mw_q3", "title": "Host the Silent Night Gala Masquerade", "reward_tokens": 120},
            ],
            "npc_greetings": {
                "Warden Lyra": "The snow falls softly, but inside the gala, the hearth burns bright.",
                "Master Haru": "Silence and warmth. These are the true gifts of the midwinter season.",
                "Delver Bram": "I've brought some excellent wines from the deep catacombs. Enjoy!",
            },
            "storefront_bundle": {
                "sku_id": "bundle_dec_midwinter_lights_cosmetic",
                "label": "Hearthlight Cloak & Coal Ember Pet",
                "price_usd": 7.99,
                "cosmetic_only": True,
                "combat_power_delta": 0.0,
            },
            "regional_localization": {
                "regions": ["GLOBAL", "EU", "US", "CA"],
                "localized_titles": {
                    "en": "Midwinter Hearthlight Gala",
                    "fr": "Gala des Lumières d'Hiver",
                    "de": "Mitternacht-Feuerlicht-Gala",
                },
                "southern_hemisphere_variant": {"enabled": True, "regions": ["AU", "NZ", "ZA"], "title": "Summer Hearthlight Soirée"},
            },
        },
    ]

    seasonal_manifest = {
        "schema": SCHEMA + ".seasonal_manifest",
        "generated_utc": _utc_now(),
        "events": events,
        "festival_currency_sinks": [
            {"id": "festival_cosmetic_vendor", "gold_sink_multiplier": 1.35, "cosmetic_only": True},
            {"id": "celebration_firework_launcher", "gold_cost": 45.0, "cosmetic_only": True},
            {"id": "guild_hall_seasonal_banner", "gold_cost": 180.0, "cosmetic_only": True},
            {"id": "limited_emote_jukebox_unlock", "gold_cost": 90.0, "cosmetic_only": True},
        ],
        "world_seasonal_bindings": {
            wid: {
                "enabled": True,
                "prop_anchor_xyz": [4.5, 0.0, -6.0],
                "secondary_anchor_xyz": [-5.0, 0.0, -7.5],
                "supports_weather_particles": True,
                "supports_holiday_bgm_swap": True,
            }
            for wid in ALL_WORLDS
        },
        "top_100_country_calendar": {
            "US": {"hemisphere": "north", "flagship_events": ["valentines_heartlight", "harvest_haunt", "july_fireworks", "november_gratitude_krathong"]},
            "CN": {"hemisphere": "north", "flagship_events": ["lunar_lantern", "september_midautumn_chuseok"]},
            "IN": {"hemisphere": "north", "flagship_events": ["diwali_lights", "march_clover_holi"]},
            "JP": {"hemisphere": "north", "flagship_events": ["sakura_golden_week", "august_obon_lanterns"]},
            "KR": {"hemisphere": "north", "flagship_events": ["lunar_lantern", "september_midautumn_chuseok"]},
            "DE": {"hemisphere": "north", "flagship_events": ["sept_oktoberfest", "winter_frost"]},
            "GB": {"hemisphere": "north", "flagship_events": ["valentines_heartlight", "winter_frost"]},
            "FR": {"hemisphere": "north", "flagship_events": ["july_fireworks", "winter_frost"]},
            "BR": {"hemisphere": "south", "flagship_events": ["carnival_rio", "summer_solstice"]},
            "CA": {"hemisphere": "north", "flagship_events": ["july_fireworks", "winter_frost"]},
            "MX": {"hemisphere": "north", "flagship_events": ["may_kites_eid", "harvest_haunt"]},
            "CL": {"hemisphere": "south", "flagship_events": ["summer_solstice", "winter_frost"]},
            "AR": {"hemisphere": "south", "flagship_events": ["summer_solstice", "winter_frost"]},
            "CO": {"hemisphere": "north", "flagship_events": ["carnival_rio", "may_kites_eid"]},
            "PE": {"hemisphere": "south", "flagship_events": ["summer_solstice"]},
            "ES": {"hemisphere": "north", "flagship_events": ["valentines_heartlight", "winter_frost"]},
            "IT": {"hemisphere": "north", "flagship_events": ["winter_frost"]},
            "RU": {"hemisphere": "north", "flagship_events": ["winter_frost"]},
            "AU": {"hemisphere": "south", "flagship_events": ["summer_solstice", "winter_frost"]},
            "NZ": {"hemisphere": "south", "flagship_events": ["summer_solstice", "winter_frost"]},
            "TH": {"hemisphere": "north", "flagship_events": ["november_gratitude_krathong"]},
            "VN": {"hemisphere": "north", "flagship_events": ["lunar_lantern"]},
            "ID": {"hemisphere": "south", "flagship_events": ["lunar_lantern"]},
            "PH": {"hemisphere": "north", "flagship_events": ["winter_frost"]},
            "MY": {"hemisphere": "north", "flagship_events": ["diwali_lights"]},
            "SG": {"hemisphere": "north", "flagship_events": ["diwali_lights", "lunar_lantern"]},
            "TW": {"hemisphere": "north", "flagship_events": ["lunar_lantern"]},
            "HK": {"hemisphere": "north", "flagship_events": ["lunar_lantern"]},
            "TR": {"hemisphere": "north", "flagship_events": ["may_kites_eid"]},
            "PL": {"hemisphere": "north", "flagship_events": ["winter_frost"]},
            "NL": {"hemisphere": "north", "flagship_events": ["winter_frost"]},
            "SE": {"hemisphere": "north", "flagship_events": ["winter_frost"]},
            "NO": {"hemisphere": "north", "flagship_events": ["winter_frost"]},
            "FI": {"hemisphere": "north", "flagship_events": ["winter_frost"]},
            "DK": {"hemisphere": "north", "flagship_events": ["winter_frost"]},
            "IE": {"hemisphere": "north", "flagship_events": ["march_clover_holi"]},
            "PT": {"hemisphere": "north", "flagship_events": ["valentines_heartlight"]},
            "GR": {"hemisphere": "north", "flagship_events": ["summer_solstice"]},
            "BE": {"hemisphere": "north", "flagship_events": ["winter_frost"]},
            "CH": {"hemisphere": "north", "flagship_events": ["winter_frost"]},
            "AT": {"hemisphere": "north", "flagship_events": ["winter_frost"]},
            "CZ": {"hemisphere": "north", "flagship_events": ["winter_frost"]},
            "RO": {"hemisphere": "north", "flagship_events": ["winter_frost"]},
            "HU": {"hemisphere": "north", "flagship_events": ["winter_frost"]},
            "UA": {"hemisphere": "north", "flagship_events": ["winter_frost"]},
            "SA": {"hemisphere": "north", "flagship_events": ["may_kites_eid"]},
            "AE": {"hemisphere": "north", "flagship_events": ["may_kites_eid"]},
            "EG": {"hemisphere": "north", "flagship_events": ["may_kites_eid"]},
            "IL": {"hemisphere": "north", "flagship_events": ["winter_frost"]},
            "ZA": {"hemisphere": "south", "flagship_events": ["summer_solstice", "winter_frost"]},
            "NG": {"hemisphere": "north", "flagship_events": ["diwali_lights"]},
            "KE": {"hemisphere": "south", "flagship_events": ["diwali_lights"]},
            "MA": {"hemisphere": "north", "flagship_events": ["may_kites_eid"]},
            "PK": {"hemisphere": "north", "flagship_events": ["may_kites_eid"]},
            "BD": {"hemisphere": "north", "flagship_events": ["diwali_lights"]},
            "NP": {"hemisphere": "north", "flagship_events": ["diwali_lights"]},
            "LK": {"hemisphere": "north", "flagship_events": ["diwali_lights"]},
            "KZ": {"hemisphere": "north", "flagship_events": ["winter_frost"]},
            "UZ": {"hemisphere": "north", "flagship_events": ["winter_frost"]},
            "IR": {"hemisphere": "north", "flagship_events": ["winter_frost"]},
            "IQ": {"hemisphere": "north", "flagship_events": ["may_kites_eid"]},
            "QA": {"hemisphere": "north", "flagship_events": ["may_kites_eid"]},
            "KW": {"hemisphere": "north", "flagship_events": ["may_kites_eid"]},
            "OM": {"hemisphere": "north", "flagship_events": ["may_kites_eid"]},
            "JO": {"hemisphere": "north", "flagship_events": ["may_kites_eid"]},
            "LB": {"hemisphere": "north", "flagship_events": ["summer_solstice"]},
            "VE": {"hemisphere": "north", "flagship_events": ["carnival_rio"]},
            "EC": {"hemisphere": "south", "flagship_events": ["summer_solstice"]},
            "UY": {"hemisphere": "south", "flagship_events": ["summer_solstice"]},
            "PY": {"hemisphere": "south", "flagship_events": ["summer_solstice"]},
            "BO": {"hemisphere": "south", "flagship_events": ["summer_solstice"]},
            "CR": {"hemisphere": "north", "flagship_events": ["summer_solstice"]},
            "PA": {"hemisphere": "north", "flagship_events": ["summer_solstice"]},
            "GT": {"hemisphere": "north", "flagship_events": ["harvest_haunt"]},
            "DO": {"hemisphere": "north", "flagship_events": ["valentines_heartlight"]},
            "PR": {"hemisphere": "north", "flagship_events": ["valentines_heartlight"]},
            "HR": {"hemisphere": "north", "flagship_events": ["summer_solstice"]},
            "RS": {"hemisphere": "north", "flagship_events": ["winter_frost"]},
            "BG": {"hemisphere": "north", "flagship_events": ["winter_frost"]},
            "SK": {"hemisphere": "north", "flagship_events": ["winter_frost"]},
            "SI": {"hemisphere": "north", "flagship_events": ["winter_frost"]},
            "LT": {"hemisphere": "north", "flagship_events": ["winter_frost"]},
            "LV": {"hemisphere": "north", "flagship_events": ["winter_frost"]},
            "EE": {"hemisphere": "north", "flagship_events": ["winter_frost"]},
            "IS": {"hemisphere": "north", "flagship_events": ["winter_frost"]},
            "LU": {"hemisphere": "north", "flagship_events": ["winter_frost"]},
            "MT": {"hemisphere": "north", "flagship_events": ["summer_solstice"]},
            "CY": {"hemisphere": "north", "flagship_events": ["summer_solstice"]},
            "GH": {"hemisphere": "north", "flagship_events": ["diwali_lights"]},
            "ET": {"hemisphere": "north", "flagship_events": ["diwali_lights"]},
            "TZ": {"hemisphere": "south", "flagship_events": ["diwali_lights"]},
            "UG": {"hemisphere": "north", "flagship_events": ["diwali_lights"]},
            "SN": {"hemisphere": "north", "flagship_events": ["summer_solstice"]},
            "CM": {"hemisphere": "north", "flagship_events": ["diwali_lights"]},
            "DZ": {"hemisphere": "north", "flagship_events": ["may_kites_eid"]},
            "TN": {"hemisphere": "north", "flagship_events": ["may_kites_eid"]},
            "KH": {"hemisphere": "north", "flagship_events": ["lunar_lantern"]},
            "LA": {"hemisphere": "north", "flagship_events": ["lunar_lantern"]},
            "MM": {"hemisphere": "north", "flagship_events": ["lunar_lantern"]},
            "MN": {"hemisphere": "north", "flagship_events": ["winter_frost"]}
        },
    }

    economy_config = {
        "schema": SCHEMA + ".economy_liveops_config",
        "generated_utc": _utc_now(),
        "regional_ppp_currencies": {
            "USD": {"symbol": "$", "ppp_multiplier": 1.00, "region": "US"},
            "EUR": {"symbol": "€", "ppp_multiplier": 0.92, "region": "EU"},
            "JPY": {"symbol": "¥", "ppp_multiplier": 0.85, "region": "JP"},
            "KRW": {"symbol": "₩", "ppp_multiplier": 0.82, "region": "KR"},
            "BRL": {"symbol": "R$", "ppp_multiplier": 0.55, "region": "BR"},
            "INR": {"symbol": "₹", "ppp_multiplier": 0.42, "region": "IN"},
            "MXN": {"symbol": "MX$", "ppp_multiplier": 0.62, "region": "MX"},
            "CLP": {"symbol": "CL$", "ppp_multiplier": 0.65, "region": "CL"},
            "THB": {"symbol": "฿", "ppp_multiplier": 0.52, "region": "TH"},
        },
        "spending_guardrails": {
            "daily_spend_cap_usd": 200.0,
            "monthly_spend_cap_usd": 500.0,
            "popup_cooldown_hours": 72,
            "parental_pin_supported": True,
            "explicit_confirmation_required": True,
            "zero_pay_to_win": True,
            "cashout_enabled": False,
        },
        "promo_cadence_policy": {
            "max_major_sales_per_month": 2,
            "min_days_between_promos": 10,
            "max_discount_pct": 40,
            "max_popups_per_week": 2,
            "lifecycle_triggers": [
                "new_d1_welcome",
                "engaged_d7_milestone",
                "lapsed_d14_returner",
                "holiday_festival_launch",
                "seasonal_battlepass_unlock",
            ],
            "daily_flat_discount_spam_disabled": True,
        },
        "holiday_event_sink_scaling": True,
    }

    sm_path = liveops_dir / "seasonal_events_manifest.json"
    ec_path = liveops_dir / "economy_liveops_config.json"
    for p, data in ((sm_path, seasonal_manifest), (ec_path, economy_config)):
        tmp = p.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
        tmp.replace(p)
    return sm_path, ec_path


def build_all(
    seasonal_media_dir: Path = DEFAULT_SEASONAL_MEDIA_DIR,
    liveops_dir: Path = DEFAULT_LIVEOPS_DIR,
    audio_duration_s: float = 16.0,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    glbs = build_seasonal_glbs(seasonal_media_dir)
    oggs: Dict[str, Path] = {}
    for rec in TRACK_RECIPES:
        p = synthesize_seasonal_ogg(rec, seasonal_media_dir / rec["file"], duration_s=audio_duration_s)
        oggs[rec["file"]] = p
    sm_path, ec_path = build_manifests(seasonal_media_dir, liveops_dir)
    return {
        "schema": SCHEMA,
        "generated_utc": _utc_now(),
        "wall_s": round(time.perf_counter() - t0, 2),
        "glbs_created": len(glbs),
        "glb_min_bytes": min(p.stat().st_size for p in glbs.values()),
        "oggs_created": len(oggs),
        "ogg_min_bytes": min(p.stat().st_size for p in oggs.values()),
        "seasonal_manifest": str(sm_path),
        "economy_config": str(ec_path),
    }


def _self_test() -> bool:
    print("[self-test] Running fast seasonal 3D GLB + OGG + LiveOps manifest builder tests...")
    with tempfile.TemporaryDirectory(prefix="cw_hol_st_") as td:
        td_p = Path(td)
        res = build_all(seasonal_media_dir=td_p / "seasonal", liveops_dir=td_p / "liveops", audio_duration_s=2.0)
        assert res["glbs_created"] == 15 and res["glb_min_bytes"] >= 2048
        assert res["oggs_created"] == 14 and res["ogg_min_bytes"] >= 4096
        for glb in (td_p / "seasonal").glob("*.glb"):
            raw = glb.read_bytes()
            assert raw[:4] == b"glTF", f"Invalid glTF magic in {glb}"
            ver = struct.unpack("<I", raw[4:8])[0]
            assert ver == 2, f"Expected glTF v2 in {glb}"
        for ogg in (td_p / "seasonal").glob("*.ogg"):
            assert ogg.read_bytes()[:4] == b"OggS", f"Invalid OggS magic in {ogg}"
        sm = json.loads(Path(res["seasonal_manifest"]).read_text(encoding="utf-8"))
        ec = json.loads(Path(res["economy_config"]).read_text(encoding="utf-8"))
        assert len(sm["events"]) == 16 and len(sm["world_seasonal_bindings"]) == 6
        covered_months = set()
        for ev in sm["events"]:
            if "month" in ev:
                covered_months.add(int(ev["month"]))
        assert covered_months == set(range(1, 13)), f"Missing month coverage: {set(range(1, 13)) - covered_months}"
        assert len(sm["top_100_country_calendar"]) == 100
        valid_ev_ids = {ev["id"] for ev in sm["events"]}
        for cc, cdata in sm["top_100_country_calendar"].items():
            for fid in cdata.get("flagship_events", []):
                assert fid in valid_ev_ids, f"Country {cc} references unknown event {fid}"
        assert len(ec["regional_ppp_currencies"]) == 9
        print(
            f"[self-test] PASS (15 valid glTF2 GLBs min={res['glb_min_bytes']}B, "
            f"14 valid OggS tracks min={res['ogg_min_bytes']}B, 16 holiday events covering 12 months, 100 countries, 9 PPP currencies, {res['wall_s']}s)."
        )
    return True


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--build", action="store_true")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--seasonal-media-dir", type=Path, default=DEFAULT_SEASONAL_MEDIA_DIR)
    ap.add_argument("--liveops-dir", type=Path, default=DEFAULT_LIVEOPS_DIR)
    args = ap.parse_args()

    if args.self_test:
        sys.exit(0 if _self_test() else 1)
    if args.build:
        res = build_all(seasonal_media_dir=args.seasonal_media_dir, liveops_dir=args.liveops_dir)
        print(json.dumps(res, indent=2))
        return
    ap.print_help()


if __name__ == "__main__":
    main()
