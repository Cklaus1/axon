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
        assert res["glbs_created"] == 8 and res["glb_min_bytes"] >= 2048
        assert res["oggs_created"] == 7 and res["ogg_min_bytes"] >= 4096
        for glb in (td_p / "seasonal").glob("*.glb"):
            raw = glb.read_bytes()
            assert raw[:4] == b"glTF", f"Invalid glTF magic in {glb}"
            ver = struct.unpack("<I", raw[4:8])[0]
            assert ver == 2, f"Expected glTF v2 in {glb}"
        for ogg in (td_p / "seasonal").glob("*.ogg"):
            assert ogg.read_bytes()[:4] == b"OggS", f"Invalid OggS magic in {ogg}"
        sm = json.loads(Path(res["seasonal_manifest"]).read_text(encoding="utf-8"))
        ec = json.loads(Path(res["economy_config"]).read_text(encoding="utf-8"))
        assert len(sm["events"]) == 7 and len(sm["world_seasonal_bindings"]) == 6
        assert len(ec["regional_ppp_currencies"]) == 9
        print(
            f"[self-test] PASS (8 valid glTF2 GLBs min={res['glb_min_bytes']}B, "
            f"7 valid OggS tracks min={res['ogg_min_bytes']}B, 7 holidays, 9 PPP currencies, {res['wall_s']}s)."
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
