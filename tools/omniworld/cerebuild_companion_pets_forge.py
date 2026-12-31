#!/usr/bin/env python3
"""CereBuild Companion Pets & Interactive Ground Animals Forge (`cerebuild_companion_pets_forge.py`).

Forges articulated binary glTF 2.0 (.glb) meshes, quadruped/serpentine/pinniped BVH
animation clips, per-world manifests, and an interactive per-player `CompanionPetController`
(follow, sit, pet, play, sleep, vocalize, alert) across all 8 CereWorld worlds.

Stdlib + numpy only.

Usage:
  python3 cerebuild_companion_pets_forge.py --self-test
  python3 cerebuild_companion_pets_forge.py --media-dir /var/lib/axon-forge/media \\
      --worlds all --out-json /var/lib/axon-forge/telemetry/cerebuild_companion_pets_manifest.json
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import re
import sqlite3
import struct
import tempfile
from typing import Any

import numpy as np

SCHEMA = "cereworld.companion_pets_forge/1"
DEFAULT_MEDIA_DIR = Path("/var/lib/axon-forge/media")
DEFAULT_OUT_JSON = Path("/var/lib/axon-forge/telemetry/cerebuild_companion_pets_manifest.json")
DEFAULT_PETS_DB = Path("/var/lib/axon-forge/telemetry/cereworld_companion_pets.sqlite3")

CANONICAL_WORLDS: tuple[str, ...] = (
    "aethergate_frontier",
    "neon_harbor",
    "sunken_catacombs",
    "founders_campus",
    "sunset_speedway",
    "zen_sanctuary",
    "taste_arena",
    "chat_sandbox",
)

WORLD_COMPANION_PETS: dict[str, list[dict[str, Any]]] = {
    "aethergate_frontier": [
        {"pet_id": "shepherd_hound", "name": "Bram's Shepherd Hound", "species": "dog", "archetype": "quadruped", "disposition": "friendly", "aggro_radius_m": 0.0, "telegraph_ms": 0, "pack_role": "companion", "scale": 1.05, "rgba": [0.46, 0.34, 0.22, 1.0], "roughness": 0.78, "foley": "bark_warm", "home_zone": "Market Square"},
        {"pet_id": "alpine_red_fox", "name": "Aqueduct Red Fox", "species": "fox", "archetype": "quadruped", "disposition": "neutral_wild", "aggro_radius_m": 4.0, "telegraph_ms": 350, "pack_role": "solo", "scale": 0.72, "rgba": [0.76, 0.32, 0.14, 1.0], "roughness": 0.74, "foley": "yip_playful", "home_zone": "Sluice Ridge"},
        {"pet_id": "guild_courier_pony", "name": "Guild Courier Pony", "species": "equine", "archetype": "quadruped", "disposition": "friendly", "aggro_radius_m": 0.0, "telegraph_ms": 0, "pack_role": "mount", "scale": 1.48, "rgba": [0.38, 0.25, 0.16, 1.0], "roughness": 0.66, "foley": "whinny_soft", "home_zone": "Aqueduct Gate"},
        {"pet_id": "toll_court_guard_hound", "name": "Toll Court Guard Hound", "species": "guard_dog", "archetype": "quadruped", "disposition": "territorial_guard", "aggro_radius_m": 9.5, "telegraph_ms": 550, "pack_role": "alpha", "scale": 1.16, "rgba": [0.26, 0.22, 0.19, 1.0], "roughness": 0.72, "foley": "growl_guard", "home_zone": "Clause Nine Toll Gate"},
    ],
    "neon_harbor": [
        {"pet_id": "cyber_alley_cat", "name": "Neon-Collared Alley Cat", "species": "cat", "archetype": "quadruped", "disposition": "neutral_wild", "aggro_radius_m": 3.0, "telegraph_ms": 280, "pack_role": "solo", "scale": 0.56, "rgba": [0.16, 0.20, 0.26, 1.0], "roughness": 0.62, "foley": "purr_chirp", "home_zone": "Rain Market"},
        {"pet_id": "street_pit_hound", "name": "Dockland Street Hound", "species": "dog", "archetype": "quadruped", "disposition": "friendly", "aggro_radius_m": 0.0, "telegraph_ms": 0, "pack_role": "companion", "scale": 0.96, "rgba": [0.34, 0.32, 0.35, 1.0], "roughness": 0.72, "foley": "bark_deep", "home_zone": "Harbor Pier"},
        {"pet_id": "syndicate_guard_hound", "name": "Helix-Grid Cyber Guard Hound", "species": "guard_dog", "archetype": "quadruped", "disposition": "territorial_guard", "aggro_radius_m": 11.0, "telegraph_ms": 480, "pack_role": "flanker", "scale": 1.14, "rgba": [0.14, 0.18, 0.24, 1.0], "roughness": 0.42, "foley": "growl_cyber", "home_zone": "Substation-4 Perimeter"},
    ],
    "sunken_catacombs": [
        {"pet_id": "crypt_amber_viper", "name": "Brazier Amber Viper", "species": "snake", "archetype": "serpentine", "disposition": "territorial_guard", "aggro_radius_m": 7.5, "telegraph_ms": 420, "pack_role": "ambusher", "scale": 1.00, "rgba": [0.62, 0.42, 0.16, 1.0], "roughness": 0.38, "foley": "hiss_resonant", "home_zone": "Twin Brazier Gate"},
        {"pet_id": "cavern_relic_hound", "name": "Warden Lantern Hound", "species": "dog", "archetype": "quadruped", "disposition": "friendly", "aggro_radius_m": 0.0, "telegraph_ms": 0, "pack_role": "companion", "scale": 1.02, "rgba": [0.24, 0.22, 0.26, 1.0], "roughness": 0.76, "foley": "bark_echo", "home_zone": "Upper Nave"},
        {"pet_id": "plague_rat_swarm", "name": "Ossuary Plague Rat Swarm", "species": "rat_swarm", "archetype": "swarm", "disposition": "hostile_monster", "aggro_radius_m": 12.0, "telegraph_ms": 380, "pack_role": "swarm", "scale": 0.85, "rgba": [0.28, 0.22, 0.20, 1.0], "roughness": 0.82, "foley": "chitter_swarm", "home_zone": "Flooded Ossuary Canals"},
    ],
    "founders_campus": [
        {"pet_id": "campus_golden_retriever", "name": "Cohort-06 Golden Retriever", "species": "dog", "archetype": "quadruped", "disposition": "friendly", "aggro_radius_m": 0.0, "telegraph_ms": 0, "pack_role": "companion", "scale": 1.04, "rgba": [0.82, 0.64, 0.32, 1.0], "roughness": 0.75, "foley": "bark_friendly", "home_zone": "Founders Quad"},
        {"pet_id": "studio_corgi", "name": "Glass Lab Corgi", "species": "dog", "archetype": "quadruped", "disposition": "friendly", "aggro_radius_m": 0.0, "telegraph_ms": 0, "pack_role": "companion", "scale": 0.68, "rgba": [0.80, 0.52, 0.24, 1.0], "roughness": 0.74, "foley": "yip_happy", "home_zone": "Waterfront Glass Lab"},
    ],
    "sunset_speedway": [
        {"pet_id": "paddock_crew_beagle", "name": "Pit-Wall Crew Beagle", "species": "dog", "archetype": "quadruped", "disposition": "friendly", "aggro_radius_m": 0.0, "telegraph_ms": 0, "pack_role": "companion", "scale": 0.78, "rgba": [0.64, 0.44, 0.26, 1.0], "roughness": 0.72, "foley": "bark_peppy", "home_zone": "Solaris Paddock"},
        {"pet_id": "coastal_sea_lion", "name": "Pacific Cove Sea Lion", "species": "marine", "archetype": "pinniped", "disposition": "neutral_wild", "aggro_radius_m": 5.0, "telegraph_ms": 400, "pack_role": "solo", "scale": 1.18, "rgba": [0.34, 0.30, 0.28, 1.0], "roughness": 0.32, "foley": "bark_marine", "home_zone": "Lighthouse Ridge Cove"},
    ],
    "zen_sanctuary": [
        {"pet_id": "shrine_shiba_inu", "name": "Mistpeak Shrine Shiba Inu", "species": "dog", "archetype": "quadruped", "disposition": "friendly", "aggro_radius_m": 0.0, "telegraph_ms": 0, "pack_role": "companion", "scale": 0.80, "rgba": [0.78, 0.50, 0.24, 1.0], "roughness": 0.74, "foley": "bark_calm", "home_zone": "Grand Pagoda Plaza"},
        {"pet_id": "sacred_nara_deer", "name": "Cedar Trail Sacred Deer", "species": "deer", "archetype": "quadruped", "disposition": "neutral_wild", "aggro_radius_m": 4.5, "telegraph_ms": 350, "pack_role": "herd", "scale": 1.32, "rgba": [0.62, 0.44, 0.28, 1.0], "roughness": 0.72, "foley": "bleat_gentle", "home_zone": "Bamboo Grove Trail"},
        {"pet_id": "temple_calico_cat", "name": "Koto Pavilion Temple Cat", "species": "cat", "archetype": "quadruped", "disposition": "friendly", "aggro_radius_m": 0.0, "telegraph_ms": 0, "pack_role": "companion", "scale": 0.54, "rgba": [0.86, 0.74, 0.56, 1.0], "roughness": 0.70, "foley": "purr_soft", "home_zone": "Tea Pavilion"},
    ],
    "taste_arena": [
        {"pet_id": "courtyard_market_hound", "name": "Spice Quay Courtyard Hound", "species": "dog", "archetype": "quadruped", "disposition": "friendly", "aggro_radius_m": 0.0, "telegraph_ms": 0, "pack_role": "companion", "scale": 0.94, "rgba": [0.68, 0.50, 0.32, 1.0], "roughness": 0.76, "foley": "bark_cheerful", "home_zone": "West Spice Quay"},
        {"pet_id": "mediterranean_tabby_cat", "name": "Sun-Terrace Tabby Cat", "species": "cat", "archetype": "quadruped", "disposition": "neutral_wild", "aggro_radius_m": 3.0, "telegraph_ms": 300, "pack_role": "solo", "scale": 0.55, "rgba": [0.62, 0.46, 0.34, 1.0], "roughness": 0.68, "foley": "purr_warm", "home_zone": "Spice Alley"},
    ],
    "chat_sandbox": [
        {"pet_id": "fireside_calico_cat", "name": "Hearthside Calico Salon Cat", "species": "cat", "archetype": "quadruped", "disposition": "friendly", "aggro_radius_m": 0.0, "telegraph_ms": 0, "pack_role": "companion", "scale": 0.55, "rgba": [0.88, 0.76, 0.58, 1.0], "roughness": 0.72, "foley": "purr_hearth", "home_zone": "Fireside Hearth"},
        {"pet_id": "teahouse_shiba_inu", "name": "Lantern Courtyard Shiba Inu", "species": "dog", "archetype": "quadruped", "disposition": "friendly", "aggro_radius_m": 0.0, "telegraph_ms": 0, "pack_role": "companion", "scale": 0.80, "rgba": [0.80, 0.54, 0.26, 1.0], "roughness": 0.74, "foley": "bark_gentle", "home_zone": "Lantern Courtyard"},
    ],
}

VALID_DISPOSITIONS: tuple[str, ...] = ("friendly", "neutral_wild", "territorial_guard", "hostile_monster")

VALID_ACTIONS: dict[str, dict[str, Any]] = {
    "follow": {"state": "following", "bond_delta": 3, "anim_suffix": "follow", "mood": "eager", "combat": False},
    "sit": {"state": "sitting", "bond_delta": 2, "anim_suffix": "idle", "mood": "attentive", "combat": False},
    "pet": {"state": "happy", "bond_delta": 8, "anim_suffix": "idle", "mood": "affectionate", "combat": False},
    "play": {"state": "playing", "bond_delta": 6, "anim_suffix": "follow", "mood": "playful", "combat": False},
    "sleep": {"state": "sleeping", "bond_delta": 2, "anim_suffix": "idle", "mood": "peaceful", "combat": False},
    "vocalize": {"state": "vocalizing", "bond_delta": 4, "anim_suffix": "idle", "mood": "expressive", "combat": False},
    "alert": {"state": "alert", "bond_delta": 1, "anim_suffix": "idle", "mood": "watchful", "combat": False},
    # Guard & hostile beast behaviors (AI Perception + CereCore EQS flanking + telegraphed combat)
    "warn": {"state": "warning_telegraph", "bond_delta": -2, "anim_suffix": "idle", "mood": "territorial", "combat": True},
    "stalk": {"state": "stalking", "bond_delta": -3, "anim_suffix": "follow", "mood": "predatory", "combat": True},
    "pack_flank": {"state": "flanking_eqs", "bond_delta": -5, "anim_suffix": "follow", "mood": "aggressive", "combat": True},
    "lunge": {"state": "lunging_bite", "bond_delta": -8, "anim_suffix": "follow", "mood": "hostile", "combat": True},
    "venom_spit": {"state": "spitting_venom", "bond_delta": -8, "anim_suffix": "idle", "mood": "hostile", "combat": True},
    "flee": {"state": "fleeing", "bond_delta": 0, "anim_suffix": "follow", "mood": "startled", "combat": False},
    "pacify": {"state": "pacified", "bond_delta": 15, "anim_suffix": "idle", "mood": "calmed", "combat": False},
}


# ─── Procedural Articulated Binary glTF 2.0 (.glb) Builder ──────────────────

def _box_mesh(cx: float, cy: float, cz: float, sx: float, sy: float, sz: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    hx, hy, hz = sx * 0.5, sy * 0.5, sz * 0.5
    faces = [
        ((0, 0, 1), [(-hx, -hy, hz), (hx, -hy, hz), (hx, hy, hz), (-hx, hy, hz)]),
        ((0, 0, -1), [(hx, -hy, -hz), (-hx, -hy, -hz), (-hx, hy, -hz), (hx, hy, -hz)]),
        ((1, 0, 0), [(hx, -hy, hz), (hx, -hy, -hz), (hx, hy, -hz), (hx, hy, hz)]),
        ((-1, 0, 0), [(-hx, -hy, -hz), (-hx, -hy, hz), (-hx, hy, hz), (-hx, hy, -hz)]),
        ((0, 1, 0), [(-hx, hy, hz), (hx, hy, hz), (hx, hy, -hz), (-hx, hy, -hz)]),
        ((0, -1, 0), [(-hx, -hy, -hz), (hx, -hy, -hz), (hx, -hy, hz), (-hx, -hy, hz)]),
    ]
    verts, norms, idx = [], [], []
    base = 0
    for n, quad in faces:
        for vx, vy, vz in quad:
            verts.append((cx + vx, cy + vy, cz + vz))
            norms.append(n)
        idx.extend([base, base + 1, base + 2, base, base + 2, base + 3])
        base += 4
    return (
        np.asarray(verts, dtype=np.float32),
        np.asarray(norms, dtype=np.float32),
        np.asarray(idx, dtype=np.uint16),
    )


def _merge_parts(parts: list[tuple[np.ndarray, np.ndarray, np.ndarray]]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    vs, ns, idxs = [], [], []
    offset = 0
    for v, n, ix in parts:
        vs.append(v)
        ns.append(n)
        idxs.append((ix.astype(np.uint32) + offset).astype(np.uint16))
        offset += len(v)
    return np.concatenate(vs, axis=0), np.concatenate(ns, axis=0), np.concatenate(idxs, axis=0)


def _build_pet_geometry(archetype: str, scale: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    s = float(scale)
    parts: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    if archetype == "serpentine":
        # 10-segment sinusoidal snake body + flared viper head + tail tip
        for i in range(10):
            t = i / 9.0
            z = (t - 0.5) * 1.40 * s
            x = math.sin(t * 2.0 * math.pi) * 0.24 * s
            r = (0.075 - 0.045 * t) * s
            parts.append(_box_mesh(x, r * 0.6, z, r * 2.0, r * 1.2, 0.18 * s))
        parts.append(_box_mesh(0.0, 0.09 * s, -0.78 * s, 0.17 * s, 0.10 * s, 0.20 * s))
    elif archetype == "swarm":
        # 5-rat articulated cluster with pointed snouts & trailing tails
        offsets = [(-0.34, 0.18), (0.0, 0.0), (0.36, 0.14), (-0.22, -0.32), (0.28, -0.28)]
        for ox, oz in offsets:
            parts.append(_box_mesh(ox * s, 0.09 * s, oz * s, 0.14 * s, 0.11 * s, 0.26 * s))
            parts.append(_box_mesh(ox * s, 0.10 * s, (oz + 0.16) * s, 0.09 * s, 0.08 * s, 0.11 * s))
            parts.append(_box_mesh(ox * s, 0.06 * s, (oz - 0.22) * s, 0.03 * s, 0.03 * s, 0.24 * s))
    elif archetype == "pinniped":
        # Sea lion curved torso + raised neck/head + front/rear flippers
        parts.append(_box_mesh(0.0, 0.24 * s, 0.0, 0.44 * s, 0.36 * s, 0.96 * s))
        parts.append(_box_mesh(0.0, 0.52 * s, 0.42 * s, 0.26 * s, 0.34 * s, 0.26 * s))
        parts.append(_box_mesh(0.0, 0.68 * s, 0.54 * s, 0.22 * s, 0.18 * s, 0.26 * s))
        parts.append(_box_mesh(-0.34 * s, 0.10 * s, 0.22 * s, 0.30 * s, 0.08 * s, 0.24 * s))
        parts.append(_box_mesh(0.34 * s, 0.10 * s, 0.22 * s, 0.30 * s, 0.08 * s, 0.24 * s))
        parts.append(_box_mesh(0.0, 0.10 * s, -0.58 * s, 0.32 * s, 0.10 * s, 0.28 * s))
    else:
        # Quadruped (dog, cat, fox, deer, equine): torso + neck + head + snout + 2 ears + 4 legs + tail
        parts.append(_box_mesh(0.0, 0.48 * s, 0.0, 0.32 * s, 0.28 * s, 0.72 * s))
        parts.append(_box_mesh(0.0, 0.64 * s, 0.34 * s, 0.18 * s, 0.20 * s, 0.18 * s))
        parts.append(_box_mesh(0.0, 0.76 * s, 0.46 * s, 0.22 * s, 0.20 * s, 0.24 * s))
        parts.append(_box_mesh(0.0, 0.72 * s, 0.62 * s, 0.13 * s, 0.10 * s, 0.14 * s))
        parts.append(_box_mesh(-0.08 * s, 0.90 * s, 0.44 * s, 0.06 * s, 0.12 * s, 0.06 * s))
        parts.append(_box_mesh(0.08 * s, 0.90 * s, 0.44 * s, 0.06 * s, 0.12 * s, 0.06 * s))
        for lx in (-0.11 * s, 0.11 * s):
            for lz in (-0.24 * s, 0.24 * s):
                parts.append(_box_mesh(lx, 0.18 * s, lz, 0.08 * s, 0.36 * s, 0.09 * s))
        parts.append(_box_mesh(0.0, 0.58 * s, -0.46 * s, 0.07 * s, 0.08 * s, 0.30 * s))
    return _merge_parts(parts)


def write_glb(
    path: Path,
    verts: np.ndarray,
    norms: np.ndarray,
    indices: np.ndarray,
    rgba: list[float],
    roughness: float,
    meta: dict[str, Any],
) -> int:
    pos_b = verts.astype(np.float32).tobytes()
    nrm_b = norms.astype(np.float32).tobytes()
    idx_b = indices.astype(np.uint16).tobytes()
    raw = bytearray()
    off_pos = 0
    raw.extend(pos_b)
    while len(raw) % 4:
        raw.append(0)
    off_nrm = len(raw)
    raw.extend(nrm_b)
    while len(raw) % 4:
        raw.append(0)
    off_idx = len(raw)
    raw.extend(idx_b)
    while len(raw) % 4:
        raw.append(0)

    vmin = [float(x) for x in verts.min(axis=0)]
    vmax = [float(x) for x in verts.max(axis=0)]
    gltf = {
        "asset": {"version": "2.0", "generator": "CereBuild CompanionPetsForge v1", "extras": meta},
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": [{"mesh": 0, "name": meta.get("pet_id", "companion_pet")}],
        "materials": [{
            "name": f"mat_{meta.get('pet_id', 'pet')}",
            "pbrMetallicRoughness": {
                "baseColorFactor": [float(c) for c in rgba],
                "metallicFactor": 0.04,
                "roughnessFactor": float(roughness),
            },
        }],
        "meshes": [{
            "name": meta.get("pet_id", "companion_pet"),
            "primitives": [{
                "attributes": {"POSITION": 0, "NORMAL": 1},
                "indices": 2,
                "material": 0,
            }],
        }],
        "buffers": [{"byteLength": len(raw)}],
        "bufferViews": [
            {"buffer": 0, "byteOffset": off_pos, "byteLength": len(pos_b), "target": 34962},
            {"buffer": 0, "byteOffset": off_nrm, "byteLength": len(nrm_b), "target": 34962},
            {"buffer": 0, "byteOffset": off_idx, "byteLength": len(idx_b), "target": 34963},
        ],
        "accessors": [
            {"bufferView": 0, "componentType": 5126, "count": len(verts), "type": "VEC3", "min": vmin, "max": vmax},
            {"bufferView": 1, "componentType": 5126, "count": len(norms), "type": "VEC3"},
            {"bufferView": 2, "componentType": 5123, "count": len(indices), "type": "SCALAR"},
        ],
    }
    json_b = json.dumps(gltf, separators=(",", ":")).encode("utf-8")
    while len(json_b) % 4:
        json_b += b" "

    total_len = 12 + 8 + len(json_b) + 8 + len(raw)
    header = struct.pack("<4sII", b"glTF", 2, total_len)
    c_json = struct.pack("<II", len(json_b), 0x4E4F534A) + json_b
    c_bin = struct.pack("<II", len(raw), 0x004E4942) + bytes(raw)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".glb.tmp")
    tmp.write_bytes(header + c_json + c_bin)
    os.replace(tmp, path)
    return total_len


def write_pet_bvh(path: Path, archetype: str, anim_kind: str, frames: int = 30) -> int:
    """Write a valid ASCII BVH skeleton + motion clip for quadruped, serpentine, or pinniped pets."""
    if archetype == "serpentine":
        hier = (
            "HIERARCHY\n"
            "ROOT Spine0\n{\n  OFFSET 0.0 0.06 0.0\n  CHANNELS 6 Xposition Yposition Zposition Zrotation Xrotation Yrotation\n"
            "  JOINT Spine1\n  {\n    OFFSET 0.0 0.0 -0.25\n    CHANNELS 3 Zrotation Xrotation Yrotation\n"
            "    JOINT Spine2\n    {\n      OFFSET 0.0 0.0 -0.25\n      CHANNELS 3 Zrotation Xrotation Yrotation\n"
            "      JOINT Tail\n      {\n        OFFSET 0.0 0.0 -0.25\n        CHANNELS 3 Zrotation Xrotation Yrotation\n"
            "        End Site\n        {\n          OFFSET 0.0 0.0 -0.20\n        }\n      }\n    }\n  }\n}\n"
        )
        rows = []
        for f in range(frames):
            ph = 2.0 * math.pi * f / frames
            amp = 26.0 if anim_kind == "follow" else 8.0
            fwd = 0.03 * f if anim_kind == "follow" else 0.0
            rows.append(
                f"{math.sin(ph)*0.05:.3f} 0.060 {fwd:.3f} 0.000 0.000 {math.sin(ph)*amp:.3f} "
                f"0.000 0.000 {math.sin(ph-1.0)*amp:.3f} 0.000 0.000 {math.sin(ph-2.0)*amp:.3f} "
                f"0.000 0.000 {math.sin(ph-3.0)*amp:.3f}"
            )
    else:
        hier = (
            "HIERARCHY\n"
            "ROOT Pelvis\n{\n  OFFSET 0.0 0.45 0.0\n  CHANNELS 6 Xposition Yposition Zposition Zrotation Xrotation Yrotation\n"
            "  JOINT Head\n  {\n    OFFSET 0.0 0.26 0.38\n    CHANNELS 3 Zrotation Xrotation Yrotation\n"
            "    End Site\n    {\n      OFFSET 0.0 0.08 0.18\n    }\n  }\n"
            "  JOINT Tail\n  {\n    OFFSET 0.0 0.08 -0.38\n    CHANNELS 3 Zrotation Xrotation Yrotation\n"
            "    End Site\n    {\n      OFFSET 0.0 0.04 -0.26\n    }\n  }\n}\n"
        )
        rows = []
        for f in range(frames):
            ph = 2.0 * math.pi * f / frames
            fwd = 0.045 * f if anim_kind == "follow" else 0.0
            bob = 0.45 + (0.04 * abs(math.sin(ph)) if anim_kind == "follow" else 0.01 * math.sin(ph))
            wag = 28.0 * math.sin(ph * 2.0)
            nod = 6.0 * math.sin(ph)
            rows.append(f"0.000 {bob:.3f} {fwd:.3f} 0.000 {nod*0.4:.3f} 0.000 0.000 {nod:.3f} {nod*0.5:.3f} 0.000 4.000 {wag:.3f}")
    body = f"{hier}MOTION\nFrames: {frames}\nFrame Time: 0.033333\n" + "\n".join(rows) + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".bvh.tmp")
    tmp.write_text(body, encoding="utf-8")
    os.replace(tmp, path)
    return len(body.encode("utf-8"))


def forge_world_pets(world_id: str, media_dir: Path) -> dict[str, Any]:
    pets = WORLD_COMPANION_PETS.get(world_id)
    if not pets:
        pets = [
            {"pet_id": "companion_hound", "name": "Explorer Hound", "species": "dog", "archetype": "quadruped", "scale": 0.95, "rgba": [0.65, 0.48, 0.28, 1.0], "roughness": 0.74, "foley": "bark_warm", "home_zone": "Hub Plaza"},
            {"pet_id": "courtyard_cat", "name": "Courtyard Cat", "species": "cat", "archetype": "quadruped", "scale": 0.55, "rgba": [0.75, 0.65, 0.55, 1.0], "roughness": 0.70, "foley": "purr_soft", "home_zone": "Hub Plaza"},
        ]
    out_dir = media_dir / "companion_pets"
    out_dir.mkdir(parents=True, exist_ok=True)
    entries: list[dict[str, Any]] = []
    files_forged = 0
    for spec in pets:
        pid = spec["pet_id"]
        verts, norms, idx = _build_pet_geometry(spec["archetype"], spec["scale"])
        glb_name = f"{world_id}_pet_{pid}.glb"
        glb_p = out_dir / glb_name
        glb_bytes = write_glb(
            glb_p, verts, norms, idx, spec["rgba"], spec["roughness"],
            {"world_id": world_id, "pet_id": pid, "species": spec["species"], "archetype": spec["archetype"]},
        )
        files_forged += 1

        idle_lbl = "idle_coil" if spec["archetype"] == "serpentine" else "idle_sit"
        follow_lbl = "follow_slither" if spec["archetype"] == "serpentine" else "follow_trot"
        bvh_idle = f"{world_id}_pet_{pid}_{idle_lbl}.bvh"
        bvh_follow = f"{world_id}_pet_{pid}_{follow_lbl}.bvh"
        write_pet_bvh(out_dir / bvh_idle, spec["archetype"], "idle")
        write_pet_bvh(out_dir / bvh_follow, spec["archetype"], "follow")
        files_forged += 2

        entries.append({
            **spec,
            "glb_file": glb_name,
            "glb_bytes": glb_bytes,
            "bvh_clips": {"idle": bvh_idle, "follow": bvh_follow},
            "supported_actions": sorted(VALID_ACTIONS.keys()),
        })

    manifest = {
        "schema": SCHEMA,
        "world_id": world_id,
        "pet_count": len(entries),
        "pets": entries,
    }
    man_p = out_dir / f"{world_id}_pets_manifest.json"
    tmp_m = man_p.with_suffix(".json.tmp")
    tmp_m.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp_m, man_p)
    files_forged += 1
    return {"world_id": world_id, "pet_count": len(entries), "files_forged": files_forged, "manifest": str(man_p), "pets": entries}


# ─── Interactive Per-Player CompanionPetController ───────────────────────────

def _safe_tok(raw: Any, default: str) -> str:
    cleaned = re.sub(r"[^a-z0-9_]+", "", str(raw or "").strip().lower())
    return cleaned[:48] or default


class CompanionPetController:
    """SQLite-backed interactive pet AI & affection state machine with strict per-player isolation."""

    def __init__(self, db_path: Path = DEFAULT_PETS_DB) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with sqlite3.connect(str(self.db_path)) as con:
            con.execute(
                """
                CREATE TABLE IF NOT EXISTS pet_interactions (
                    world_id TEXT NOT NULL,
                    player_id TEXT NOT NULL,
                    pet_id TEXT NOT NULL,
                    state TEXT NOT NULL,
                    bond_affection INTEGER NOT NULL,
                    mood TEXT NOT NULL,
                    last_action TEXT NOT NULL,
                    updated_utc TEXT NOT NULL,
                    PRIMARY KEY (world_id, player_id, pet_id)
                )
                """
            )
            con.commit()

    def get_world_pets(self, world_id: str, player_id: str = "guest") -> dict[str, Any]:
        wid = _safe_tok(world_id, "aethergate_frontier")
        pl = _safe_tok(player_id, "guest")
        specs = WORLD_COMPANION_PETS.get(wid, [])
        states: dict[str, dict[str, Any]] = {}
        with sqlite3.connect(str(self.db_path)) as con:
            for r in con.execute(
                "SELECT pet_id, state, bond_affection, mood, last_action, updated_utc FROM pet_interactions WHERE world_id=? AND player_id=?",
                (wid, pl),
            ):
                states[r[0]] = {"state": r[1], "bond_affection": r[2], "mood": r[3], "last_action": r[4], "updated_utc": r[5]}
        pets_out = []
        for sp in specs:
            st = states.get(sp["pet_id"], {"state": "sitting", "bond_affection": 25, "mood": "curious", "last_action": "spawn", "updated_utc": None})
            pets_out.append({**sp, **st})
        return {"schema": SCHEMA, "ok": True, "world_id": wid, "player_id": pl, "pet_count": len(pets_out), "pets": pets_out}

    def interact(self, world_id: str, player_id: str, pet_id: str, action: str) -> dict[str, Any]:
        wid = _safe_tok(world_id, "aethergate_frontier")
        pl = _safe_tok(player_id, "guest")
        pid = _safe_tok(pet_id, "")
        act = _safe_tok(action, "pet")
        if act not in VALID_ACTIONS:
            return {"ok": False, "error": f"unsupported_action:{act}", "valid_actions": sorted(VALID_ACTIONS.keys())}
        specs = {p["pet_id"]: p for p in WORLD_COMPANION_PETS.get(wid, [])}
        if not pid and specs:
            pid = next(iter(specs.keys()))
        spec = specs.get(pid)
        if spec is None:
            return {"ok": False, "error": f"unknown_pet:{pid}", "available_pets": sorted(specs.keys())}

        rule = VALID_ACTIONS[act]
        now = datetime.now(timezone.utc).isoformat()
        with sqlite3.connect(str(self.db_path)) as con:
            row = con.execute(
                "SELECT bond_affection FROM pet_interactions WHERE world_id=? AND player_id=? AND pet_id=?",
                (wid, pl, pid),
            ).fetchone()
            cur_bond = int(row[0]) if row else 25
            new_bond = max(0, min(100, cur_bond + int(rule["bond_delta"])))
            con.execute(
                """
                INSERT INTO pet_interactions (world_id, player_id, pet_id, state, bond_affection, mood, last_action, updated_utc)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(world_id, player_id, pet_id) DO UPDATE SET
                    state=excluded.state,
                    bond_affection=excluded.bond_affection,
                    mood=excluded.mood,
                    last_action=excluded.last_action,
                    updated_utc=excluded.updated_utc
                """,
                (wid, pl, pid, rule["state"], new_bond, rule["mood"], act, now),
            )
            con.commit()

        anim_lbl = ("idle_coil" if spec["archetype"] == "serpentine" else "idle_sit") if rule["anim_suffix"] == "idle" else ("follow_slither" if spec["archetype"] == "serpentine" else "follow_trot")
        base_disp = spec.get("disposition", "friendly")
        eff_disp = "friendly" if (base_disp in ("neutral_wild", "territorial_guard") and (act == "pacify" or new_bond >= 50)) else base_disp
        return {
            "schema": SCHEMA,
            "ok": True,
            "world_id": wid,
            "player_id": pl,
            "pet_id": pid,
            "name": spec["name"],
            "species": spec["species"],
            "disposition": eff_disp,
            "base_disposition": base_disp,
            "aggro_radius_m": spec.get("aggro_radius_m", 0.0),
            "telegraph_ms": spec.get("telegraph_ms", 0),
            "pack_role": spec.get("pack_role", "companion"),
            "combat_action": bool(rule.get("combat", False)),
            "action": act,
            "state": rule["state"],
            "mood": rule["mood"],
            "bond_affection": new_bond,
            "foley_cue": spec["foley"],
            "bvh_clip": f"{wid}_pet_{pid}_{anim_lbl}.bvh",
            "updated_utc": now,
        }


def _verify_glb(path: Path) -> bool:
    b = path.read_bytes()
    if len(b) < 28 or b[:4] != b"glTF":
        return False
    ver, total = struct.unpack_from("<II", b, 4)
    if ver != 2 or total != len(b):
        return False
    jlen, jtype = struct.unpack_from("<II", b, 12)
    if jtype != 0x4E4F534A or jlen % 4 != 0:
        return False
    doc = json.loads(b[20 : 20 + jlen].decode("utf-8"))
    return doc.get("asset", {}).get("version") == "2.0" and bool(doc.get("meshes"))


def run_self_test() -> dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix="cere_pets_") as td:
        tdir = Path(td)
        glb_ok = 0
        bvh_ok = 0
        for wid in ("aethergate_frontier", "sunken_catacombs"):
            res = forge_world_pets(wid, tdir)
            assert res["pet_count"] >= 2
            for p in res["pets"]:
                gp = tdir / "companion_pets" / p["glb_file"]
                assert _verify_glb(gp), f"invalid glb {gp}"
                glb_ok += 1
                for clip in p["bvh_clips"].values():
                    txt = (tdir / "companion_pets" / clip).read_text(encoding="utf-8")
                    assert "HIERARCHY" in txt and "MOTION" in txt and "Frames: 30" in txt
                    bvh_ok += 1

        ctrl = CompanionPetController(db_path=tdir / "pets.sqlite3")
        r1 = ctrl.interact("sunken_catacombs", "alice", "crypt_amber_viper", "warn")
        r2 = ctrl.interact("sunken_catacombs", "alice", "crypt_amber_viper", "pacify")
        r3 = ctrl.interact("sunken_catacombs", "alice", "plague_rat_swarm", "pack_flank")
        r_bob = ctrl.get_world_pets("sunken_catacombs", "bob")
        bob_viper = next(p for p in r_bob["pets"] if p["pet_id"] == "crypt_amber_viper")
        assert r1["ok"] is True and r1["combat_action"] is True and r1["disposition"] == "territorial_guard" and r1["foley_cue"] == "hiss_resonant"
        assert r2["ok"] is True and r2["disposition"] == "friendly" and r2["bond_affection"] == 38
        assert r3["ok"] is True and r3["disposition"] == "hostile_monster" and r3["pack_role"] == "swarm" and r3["state"] == "flanking_eqs"
        assert bob_viper["bond_affection"] == 25, "per-player pet bond isolation violated!"
    return {
        "ok": True,
        "schema": SCHEMA,
        "wrong_acc": 0,
        "worlds_tested": 2,
        "glb_verified": glb_ok,
        "bvh_verified": bvh_ok,
        "per_player_isolation": True,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="CereBuild Companion Pets & Interactive Animals Forge")
    ap.add_argument("--media-dir", default=str(DEFAULT_MEDIA_DIR))
    ap.add_argument("--worlds", default="all")
    ap.add_argument("--out-json", default=None)
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args(argv)
    if args.self_test:
        print(json.dumps(run_self_test(), indent=2))
        return 0
    wids = list(CANONICAL_WORLDS) if args.worlds.strip().lower() == "all" else [w.strip() for w in args.worlds.split(",") if w.strip()]
    mdir = Path(args.media_dir)
    worlds_res = [forge_world_pets(w, mdir) for w in wids]
    report = {
        "schema": SCHEMA,
        "ok": True,
        "ts_utc": datetime.now(timezone.utc).isoformat(),
        "media_dir": str(mdir),
        "worlds_forged": len(worlds_res),
        "total_pets": sum(w["pet_count"] for w in worlds_res),
        "total_files_forged": sum(w["files_forged"] for w in worlds_res),
        "worlds": worlds_res,
    }
    if args.out_json:
        out_p = Path(args.out_json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        tmp = out_p.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        os.replace(tmp, out_p)
    print(json.dumps({
        "ok": True,
        "worlds_forged": report["worlds_forged"],
        "total_pets": report["total_pets"],
        "total_files_forged": report["total_files_forged"],
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
