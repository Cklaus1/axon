#!/usr/bin/env python3
"""CereBuild Botanical SpeedTree-Class Procedural Foliage Forge (`cerebuild_foliage_forge.py`).

Generates multi-LOD (`LOD0 3,200–5,500 tris`, `LOD1 ~800 tris`, `LOD2 ~250 tris`) procedural
trees, shrubs, reeds, ferns, and wind-swaying grass cards with:
  - Recursive tapered trunk + multi-order branches + crossed canopy leaf cards
  - Baked `COLOR_0` vertex wind weights (`R=trunk sway`, `G=branch flex`, `B=leaf flutter`, `A=1.0`)
  - 4 seasonal material states (`spring_blossom`, `summer_lush`, `autumn_amber`, `winter_bare_snow`
    with ZERO pink sakura blossoms in winter!)
  - Spec-compliant binary glTF 2.0 (`.glb`) export with shared `write_multi_material_glb()` utility.
"""
from __future__ import annotations

import argparse
import json
import math
import struct
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

SCHEMA = "cerebuild.foliage_forge/1"

SEASON_PALETTES: dict[str, dict[str, Any]] = {
    "spring_blossom": {
        "bark": [0.30, 0.22, 0.16, 1.0],
        "leaf": [0.95, 0.72, 0.78, 1.0],
        "snow_cap": False,
        "blossom_ratio": 0.85,
        "roughness": 0.78,
    },
    "summer_lush": {
        "bark": [0.28, 0.21, 0.15, 1.0],
        "leaf": [0.22, 0.44, 0.20, 1.0],
        "snow_cap": False,
        "blossom_ratio": 0.0,
        "roughness": 0.72,
    },
    "autumn_amber": {
        "bark": [0.27, 0.19, 0.13, 1.0],
        "leaf": [0.82, 0.44, 0.14, 1.0],
        "snow_cap": False,
        "blossom_ratio": 0.0,
        "roughness": 0.76,
    },
    "winter_bare_snow": {
        "bark": [0.24, 0.22, 0.21, 1.0],
        "leaf": [0.90, 0.93, 0.97, 1.0],  # pure frost/snow branch crust, ZERO pink blossoms!
        "snow_cap": True,
        "blossom_ratio": 0.0,
        "roughness": 0.62,
    },
}

BIOME_SPECIES: dict[str, list[dict[str, Any]]] = {
    "aethergate_frontier": [
        {"species": "ancient_oak", "height_m": 11.5, "radius_m": 0.58, "crown_spread": 5.2, "branch_levels": 3},
        {"species": "silver_birch", "height_m": 9.8, "radius_m": 0.30, "crown_spread": 3.4, "branch_levels": 3},
        {"species": "valley_pine", "height_m": 13.0, "radius_m": 0.42, "crown_spread": 3.8, "branch_levels": 3},
        {"species": "alpine_fern_clump", "height_m": 1.1, "radius_m": 0.10, "crown_spread": 1.4, "branch_levels": 1},
    ],
    "zen_sanctuary": [
        {"species": "weeping_sakura", "height_m": 8.6, "radius_m": 0.44, "crown_spread": 5.6, "branch_levels": 3},
        {"species": "kyoto_cedar", "height_m": 14.2, "radius_m": 0.48, "crown_spread": 3.5, "branch_levels": 3},
        {"species": "moss_maple", "height_m": 6.4, "radius_m": 0.32, "crown_spread": 4.2, "branch_levels": 3},
        {"species": "koi_pond_reeds", "height_m": 1.4, "radius_m": 0.06, "crown_spread": 1.1, "branch_levels": 1},
    ],
    "chat_sandbox": [
        {"species": "courtyard_sakura", "height_m": 7.5, "radius_m": 0.38, "crown_spread": 4.8, "branch_levels": 3},
        {"species": "lantern_bamboo", "height_m": 6.8, "radius_m": 0.14, "crown_spread": 2.2, "branch_levels": 2},
    ],
    "founders_campus": [
        {"species": "coastal_palm", "height_m": 10.5, "radius_m": 0.34, "crown_spread": 3.8, "branch_levels": 2},
        {"species": "monterey_cypress", "height_m": 9.5, "radius_m": 0.46, "crown_spread": 5.0, "branch_levels": 3},
    ],
    "sunset_speedway": [
        {"species": "pacific_palm", "height_m": 11.2, "radius_m": 0.32, "crown_spread": 3.6, "branch_levels": 2},
        {"species": "bluff_chaparral", "height_m": 2.6, "radius_m": 0.18, "crown_spread": 2.4, "branch_levels": 2},
    ],
    "taste_arena": [
        {"species": "mediterranean_olive", "height_m": 6.5, "radius_m": 0.42, "crown_spread": 4.4, "branch_levels": 3},
        {"species": "tuscan_cypress", "height_m": 10.2, "radius_m": 0.28, "crown_spread": 2.0, "branch_levels": 2},
    ],
    "neon_harbor": [
        {"species": "rain_planter_ginkgo", "height_m": 6.2, "radius_m": 0.26, "crown_spread": 3.2, "branch_levels": 2},
        {"species": "dockside_reed_bed", "height_m": 1.2, "radius_m": 0.05, "crown_spread": 1.3, "branch_levels": 1},
    ],
    "sunken_catacombs": [
        {"species": "crypt_root_arch", "height_m": 5.8, "radius_m": 0.36, "crown_spread": 4.0, "branch_levels": 2},
        {"species": "cave_moss_fern", "height_m": 0.9, "radius_m": 0.06, "crown_spread": 1.2, "branch_levels": 1},
    ],
}


def write_multi_material_glb(
    out_path: Path | str,
    parts: list[dict[str, Any]],
    *,
    extras: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Write a spec-compliant binary glTF 2.0 (.glb) file supporting multiple named nodes & materials.

    Each part dict:
      - name: str
      - positions: np.ndarray (N, 3) float32
      - normals: np.ndarray (N, 3) float32
      - uvs: np.ndarray (N, 2) float32
      - indices: np.ndarray (M,) uint32
      - colors: optional np.ndarray (N, 4) float32 (COLOR_0, e.g. vertex wind weights)
      - material: dict (name, baseColorFactor, metallicFactor, roughnessFactor, emissiveFactor, alphaMode, doubleSided)
      - translation: optional [x, y, z]
    """
    dst = Path(out_path)
    dst.parent.mkdir(parents=True, exist_ok=True)

    bin_chunks: list[bytes] = []
    byte_offset = 0
    buffer_views: list[dict[str, Any]] = []
    accessors: list[dict[str, Any]] = []
    materials: list[dict[str, Any]] = []
    meshes: list[dict[str, Any]] = []
    nodes: list[dict[str, Any]] = []
    total_tris = 0
    total_verts = 0

    def _push_chunk(raw: bytes, target: int) -> int:
        nonlocal byte_offset
        pad = (-len(raw)) % 4
        if pad:
            raw = raw + b"\x00" * pad
        bv_idx = len(buffer_views)
        buffer_views.append({
            "buffer": 0,
            "byteOffset": byte_offset,
            "byteLength": len(raw),
            "target": target,
        })
        bin_chunks.append(raw)
        byte_offset += len(raw)
        return bv_idx

    for idx_p, part in enumerate(parts):
        pos = np.ascontiguousarray(part["positions"], dtype=np.float32)
        nrm = np.ascontiguousarray(part["normals"], dtype=np.float32)
        uv = np.ascontiguousarray(part["uvs"], dtype=np.float32)
        ind = np.ascontiguousarray(part["indices"], dtype=np.uint32).ravel()
        if pos.shape[0] == 0 or ind.size == 0:
            continue

        total_verts += int(pos.shape[0])
        total_tris += int(ind.size // 3)

        bv_pos = _push_chunk(pos.tobytes(), 34962)
        acc_pos = len(accessors)
        accessors.append({
            "bufferView": bv_pos,
            "componentType": 5126,
            "count": int(pos.shape[0]),
            "type": "VEC3",
            "min": [float(v) for v in pos.min(axis=0)],
            "max": [float(v) for v in pos.max(axis=0)],
        })

        bv_nrm = _push_chunk(nrm.tobytes(), 34962)
        acc_nrm = len(accessors)
        accessors.append({
            "bufferView": bv_nrm,
            "componentType": 5126,
            "count": int(nrm.shape[0]),
            "type": "VEC3",
        })

        bv_uv = _push_chunk(uv.tobytes(), 34962)
        acc_uv = len(accessors)
        accessors.append({
            "bufferView": bv_uv,
            "componentType": 5126,
            "count": int(uv.shape[0]),
            "type": "VEC2",
        })

        attrs: dict[str, int] = {"POSITION": acc_pos, "NORMAL": acc_nrm, "TEXCOORD_0": acc_uv}
        if part.get("colors") is not None:
            col = np.ascontiguousarray(part["colors"], dtype=np.float32)
            bv_col = _push_chunk(col.tobytes(), 34962)
            acc_col = len(accessors)
            accessors.append({
                "bufferView": bv_col,
                "componentType": 5126,
                "count": int(col.shape[0]),
                "type": "VEC4",
            })
            attrs["COLOR_0"] = acc_col

        bv_ind = _push_chunk(ind.tobytes(), 34963)
        acc_ind = len(accessors)
        accessors.append({
            "bufferView": bv_ind,
            "componentType": 5125,
            "count": int(ind.size),
            "type": "SCALAR",
            "min": [int(ind.min())],
            "max": [int(ind.max())],
        })

        m_in = part.get("material") or {}
        mat_idx = len(materials)
        mat_obj: dict[str, Any] = {
            "name": str(m_in.get("name") or f"mat_{idx_p}"),
            "pbrMetallicRoughness": {
                "baseColorFactor": list(m_in.get("baseColorFactor") or [0.7, 0.7, 0.7, 1.0]),
                "metallicFactor": float(m_in.get("metallicFactor", 0.05)),
                "roughnessFactor": float(m_in.get("roughnessFactor", 0.72)),
            },
            "doubleSided": bool(m_in.get("doubleSided", False)),
        }
        if m_in.get("emissiveFactor"):
            mat_obj["emissiveFactor"] = list(m_in["emissiveFactor"])
        if m_in.get("alphaMode"):
            mat_obj["alphaMode"] = str(m_in["alphaMode"])
        materials.append(mat_obj)

        mesh_idx = len(meshes)
        meshes.append({
            "name": str(part.get("name") or f"mesh_{idx_p}"),
            "primitives": [{"attributes": attrs, "indices": acc_ind, "material": mat_idx}],
        })
        node_obj: dict[str, Any] = {"name": str(part.get("name") or f"node_{idx_p}"), "mesh": mesh_idx}
        if part.get("translation") is not None:
            node_obj["translation"] = [float(v) for v in part["translation"]]
        nodes.append(node_obj)

    bin_blob = b"".join(bin_chunks)
    gltf: dict[str, Any] = {
        "asset": {"version": "2.0", "generator": "CereBuild-v2"},
        "scene": 0,
        "scenes": [{"nodes": list(range(len(nodes)))}],
        "nodes": nodes,
        "meshes": meshes,
        "materials": materials,
        "accessors": accessors,
        "bufferViews": buffer_views,
        "buffers": [{"byteLength": len(bin_blob)}],
    }
    if extras:
        gltf["asset"]["extras"] = extras

    json_bytes = json.dumps(gltf, separators=(",", ":")).encode("utf-8")
    jpad = (-len(json_bytes)) % 4
    if jpad:
        json_bytes += b" " * jpad

    total_len = 12 + 8 + len(json_bytes) + 8 + len(bin_blob)
    header = struct.pack("<4sII", b"glTF", 2, total_len)
    jchunk = struct.pack("<II", len(json_bytes), 0x4E4F534A) + json_bytes
    bchunk = struct.pack("<II", len(bin_blob), 0x004E4942) + bin_blob
    dst.write_bytes(header + jchunk + bchunk)

    return {
        "ok": True,
        "path": str(dst),
        "bytes": total_len,
        "triangles": total_tris,
        "vertices": total_verts,
        "materials": len(materials),
        "nodes": len(nodes),
    }


def _append_tapered_tube(
    p0: np.ndarray,
    p1: np.ndarray,
    r0: float,
    r1: float,
    sides: int,
    rings: int,
    wind_r: float,
    wind_g: float,
    verts: list[np.ndarray],
    norms: list[np.ndarray],
    uvs: list[np.ndarray],
    cols: list[np.ndarray],
    inds: list[np.ndarray],
    v_off: int,
) -> int:
    axis = p1 - p0
    length = float(np.linalg.norm(axis))
    if length < 1e-4:
        return v_off
    up = axis / length
    ref = np.array([1.0, 0.0, 0.0], dtype=np.float32) if abs(float(up[1])) > 0.9 else np.array([0.0, 1.0, 0.0], dtype=np.float32)
    t1 = np.cross(up, ref)
    t1 /= max(1e-6, float(np.linalg.norm(t1)))
    t2 = np.cross(up, t1)

    p_list, n_list, uv_list, c_list = [], [], [], []
    for ri in range(rings + 1):
        v = ri / max(1, rings)
        c_pos = p0 + axis * v
        rad = r0 * (1.0 - v) + r1 * v
        wr = min(1.0, wind_r + 0.25 * v)
        wg = min(1.0, wind_g + 0.35 * v)
        for si in range(sides):
            ang = 2.0 * math.pi * si / sides
            ca, sa = math.cos(ang), math.sin(ang)
            radial = t1 * ca + t2 * sa
            p_list.append(c_pos + radial * rad)
            n_list.append(radial)
            uv_list.append([si / sides, v])
            c_list.append([wr, wg, 0.0, 1.0])

    idx_list = []
    for ri in range(rings):
        row0 = v_off + ri * sides
        row1 = v_off + (ri + 1) * sides
        for si in range(sides):
            sn = (si + 1) % sides
            idx_list.extend([row0 + si, row0 + sn, row1 + sn, row0 + si, row1 + sn, row1 + si])

    verts.append(np.array(p_list, dtype=np.float32))
    norms.append(np.array(n_list, dtype=np.float32))
    uvs.append(np.array(uv_list, dtype=np.float32))
    cols.append(np.array(c_list, dtype=np.float32))
    inds.append(np.array(idx_list, dtype=np.uint32))
    return v_off + len(p_list)


def _append_leaf_cluster(
    center: np.ndarray,
    card_size: float,
    n_cards: int,
    rng: np.random.Generator,
    verts: list[np.ndarray],
    norms: list[np.ndarray],
    uvs: list[np.ndarray],
    cols: list[np.ndarray],
    inds: list[np.ndarray],
    v_off: int,
) -> int:
    p_list, n_list, uv_list, c_list, idx_list = [], [], [], [], []
    for _ in range(n_cards):
        yaw = float(rng.uniform(0.0, 2.0 * math.pi))
        pitch = float(rng.uniform(-0.55, 0.55))
        sz = card_size * float(rng.uniform(0.72, 1.25))
        jitter = rng.uniform(-sz * 0.45, sz * 0.45, size=3).astype(np.float32)
        c = center + jitter
        right = np.array([math.cos(yaw), 0.0, math.sin(yaw)], dtype=np.float32) * (sz * 0.5)
        up = np.array([-math.sin(yaw) * math.sin(pitch), math.cos(pitch), math.cos(yaw) * math.sin(pitch)], dtype=np.float32) * (sz * 0.5)
        nrm = np.cross(right, up)
        n_len = float(np.linalg.norm(nrm))
        nrm = nrm / max(1e-6, n_len)
        base = v_off + len(p_list)
        p_list.extend([c - right - up, c + right - up, c + right + up, c - right + up])
        n_list.extend([nrm, nrm, nrm, nrm])
        uv_list.extend([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])
        # High B-channel leaf flutter wind weight!
        c_list.extend([[0.55, 0.72, 0.95, 1.0]] * 4)
        idx_list.extend([base, base + 1, base + 2, base, base + 2, base + 3])

    verts.append(np.array(p_list, dtype=np.float32))
    norms.append(np.array(n_list, dtype=np.float32))
    uvs.append(np.array(uv_list, dtype=np.float32))
    cols.append(np.array(c_list, dtype=np.float32))
    inds.append(np.array(idx_list, dtype=np.uint32))
    return v_off + len(p_list)


def forge_botanical_lod_pack(
    world_id: str,
    species: str,
    out_dir: Path | str,
    *,
    height_m: float = 9.5,
    radius_m: float = 0.40,
    crown_spread: float = 4.4,
    season: str = "summer_lush",
    seed: int = 42,
) -> dict[str, Any]:
    """Generate LOD0 (3.2k–5.5k tris), LOD1 (~800 tris), and LOD2 (~250 tris) GLBs with vertex wind weights."""
    odir = Path(out_dir)
    odir.mkdir(parents=True, exist_ok=True)
    pal = SEASON_PALETTES.get(season) or SEASON_PALETTES["summer_lush"]

    lod_configs = {
        "lod0": {"sides": 10, "rings": 6, "n_b1": 8, "n_b2": 4, "n_twigs": 3, "cards_per_tip": 14, "card_size": crown_spread * 0.24},
        "lod1": {"sides": 6, "rings": 3, "n_b1": 6, "n_b2": 2, "n_twigs": 1, "cards_per_tip": 7, "card_size": crown_spread * 0.34},
        "lod2": {"sides": 5, "rings": 2, "n_b1": 4, "n_b2": 1, "n_twigs": 0, "cards_per_tip": 5, "card_size": crown_spread * 0.48},
    }

    lod_results: dict[str, Any] = {}
    for lod_name, cfg in lod_configs.items():
        rng = np.random.default_rng(seed + hash(f"{world_id}:{species}:{lod_name}") % 10000)
        b_v, b_n, b_u, b_c, b_i = [], [], [], [], []
        l_v, l_n, l_u, l_c, l_i = [], [], [], [], []
        bv_off, lv_off = 0, 0

        # Main trunk with gentle organic lean
        p0 = np.array([0.0, 0.0, 0.0], dtype=np.float32)
        p_mid = np.array([float(rng.uniform(-0.25, 0.25)), height_m * 0.55, float(rng.uniform(-0.25, 0.25))], dtype=np.float32)
        p_top = np.array([float(rng.uniform(-0.35, 0.35)), height_m * 0.88, float(rng.uniform(-0.35, 0.35))], dtype=np.float32)
        bv_off = _append_tapered_tube(p0, p_mid, radius_m, radius_m * 0.62, cfg["sides"], cfg["rings"], 0.0, 0.0, b_v, b_n, b_u, b_c, b_i, bv_off)
        bv_off = _append_tapered_tube(p_mid, p_top, radius_m * 0.62, radius_m * 0.24, max(5, cfg["sides"] - 2), max(2, cfg["rings"] - 1), 0.25, 0.15, b_v, b_n, b_u, b_c, b_i, bv_off)

        # Primary, secondary, and twig branches + canopy leaf cards (reduced to bare snow crust in winter)
        cards_mult = 0.35 if pal["snow_cap"] else 1.0
        n_cards = max(2, int(round(cfg["cards_per_tip"] * cards_mult)))
        for bi in range(cfg["n_b1"]):
            frac = 0.42 + 0.46 * (bi / max(1, cfg["n_b1"] - 1))
            orig = p0 + (p_top - p0) * frac
            az = (bi * 2.39996) + float(rng.uniform(-0.25, 0.25))  # golden-angle phyllotaxis
            elev = float(rng.uniform(0.32, 0.68))
            blen = crown_spread * (0.55 + 0.40 * (1.0 - abs(frac - 0.65)))
            end1 = orig + np.array([math.cos(az) * math.cos(elev) * blen, math.sin(elev) * blen, math.sin(az) * math.cos(elev) * blen], dtype=np.float32)
            bv_off = _append_tapered_tube(orig, end1, radius_m * 0.32, radius_m * 0.12, max(4, cfg["sides"] - 3), max(2, cfg["rings"] - 2), 0.35, 0.45, b_v, b_n, b_u, b_c, b_i, bv_off)

            if cfg["n_b2"] == 0:
                lv_off = _append_leaf_cluster(end1, cfg["card_size"], n_cards, rng, l_v, l_n, l_u, l_c, l_i, lv_off)
            for sbi in range(cfg["n_b2"]):
                s_orig = orig + (end1 - orig) * (0.45 + 0.50 * (sbi / max(1, cfg["n_b2"])))
                s_az = az + (0.65 if sbi % 2 == 0 else -0.65) + float(rng.uniform(-0.2, 0.2))
                s_len = blen * 0.48
                end2 = s_orig + np.array([math.cos(s_az) * s_len, s_len * 0.38, math.sin(s_az) * s_len], dtype=np.float32)
                bv_off = _append_tapered_tube(s_orig, end2, radius_m * 0.14, radius_m * 0.05, 4, 2, 0.50, 0.70, b_v, b_n, b_u, b_c, b_i, bv_off)
                if cfg["n_twigs"] > 0:
                    for ti in range(cfg["n_twigs"]):
                        t_orig = s_orig + (end2 - s_orig) * (0.4 + 0.55 * (ti / max(1, cfg["n_twigs"])))
                        t_az = s_az + float(rng.uniform(-0.9, 0.9))
                        t_end = t_orig + np.array([math.cos(t_az) * s_len * 0.42, s_len * 0.22, math.sin(t_az) * s_len * 0.42], dtype=np.float32)
                        bv_off = _append_tapered_tube(t_orig, t_end, radius_m * 0.06, radius_m * 0.025, 4, 1, 0.60, 0.85, b_v, b_n, b_u, b_c, b_i, bv_off)
                        lv_off = _append_leaf_cluster(t_end, cfg["card_size"], n_cards, rng, l_v, l_n, l_u, l_c, l_i, lv_off)
                else:
                    lv_off = _append_leaf_cluster(end2, cfg["card_size"], n_cards, rng, l_v, l_n, l_u, l_c, l_i, lv_off)

        parts: list[dict[str, Any]] = [
            {
                "name": f"{species}_bark_{lod_name}",
                "positions": np.concatenate(b_v, axis=0),
                "normals": np.concatenate(b_n, axis=0),
                "uvs": np.concatenate(b_u, axis=0),
                "colors": np.concatenate(b_c, axis=0),
                "indices": np.concatenate(b_i, axis=0),
                "material": {"name": "bark_pbr", "baseColorFactor": pal["bark"], "metallicFactor": 0.02, "roughnessFactor": 0.88},
            }
        ]
        if l_v:
            parts.append({
                "name": f"{species}_canopy_{lod_name}",
                "positions": np.concatenate(l_v, axis=0),
                "normals": np.concatenate(l_n, axis=0),
                "uvs": np.concatenate(l_u, axis=0),
                "colors": np.concatenate(l_c, axis=0),
                "indices": np.concatenate(l_i, axis=0),
                "material": {
                    "name": f"canopy_{season}",
                    "baseColorFactor": pal["leaf"],
                    "metallicFactor": 0.0,
                    "roughnessFactor": pal["roughness"],
                    "doubleSided": True,
                },
            })

        out_glb = odir / f"tree_{world_id}_{species}_{season}_{lod_name}.glb"
        res = write_multi_material_glb(
            out_glb,
            parts,
            extras={
                "world_id": world_id,
                "species": species,
                "lod": lod_name,
                "season": season,
                "vertex_wind_weights": "COLOR_0(R=trunk,G=branch,B=leaf)",
                "seasonal_states": list(SEASON_PALETTES.keys()),
                "zero_winter_blossoms": True,
            },
        )
        lod_results[lod_name] = res

    return {
        "schema": SCHEMA,
        "ok": True,
        "world_id": world_id,
        "species": species,
        "season": season,
        "lods": lod_results,
    }


def _run_self_test() -> dict[str, Any]:
    with tempfile.TemporaryDirectory() as td:
        summer = forge_botanical_lod_pack("aethergate_frontier", "ancient_oak", td, season="summer_lush")
        winter = forge_botanical_lod_pack("chat_sandbox", "courtyard_sakura", td, season="winter_bare_snow")
        t0 = summer["lods"]["lod0"]["triangles"]
        t1 = summer["lods"]["lod1"]["triangles"]
        t2 = summer["lods"]["lod2"]["triangles"]
        assert t0 >= 3000, f"LOD0 tris too low: {t0}"
        assert t0 > t1 > t2 >= 180, f"Invalid LOD progression: {t0} > {t1} > {t2}"
        assert SEASON_PALETTES["winter_bare_snow"]["blossom_ratio"] == 0.0
        for p in (summer["lods"]["lod0"]["path"], winter["lods"]["lod0"]["path"]):
            raw = Path(p).read_bytes()
            assert raw[:4] == b"glTF"
    return {
        "schema": SCHEMA,
        "ok": True,
        "lod0_tris": t0,
        "lod1_tris": t1,
        "lod2_tris": t2,
        "winter_blossom_ratio": SEASON_PALETTES["winter_bare_snow"]["blossom_ratio"],
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="CereBuild Multi-LOD Botanical Foliage Forge")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        print(json.dumps(_run_self_test(), indent=2))
        return
    ap.print_help()


if __name__ == "__main__":
    main()
