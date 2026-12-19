#!/usr/bin/env python3
"""1-Second Pre-Export Asset & World Compile Gate for CereBuild / CereWorld.

Enforces 5 hard mathematical invariants before any compiled world GLB, lightmap,
or rigged NPC GLB enters live Three.js / Axon-GFX-Metal:
  1. UV2 / TEXCOORD_1 presence on 100% of static baked world primitives.
  2. Outward-normal integrity on terrain & architectural meshes (catches flipped quads).
  3. Cycles GI & AO lightmap luminance & dynamic-range guard (no dead-black/white bakes).
  4. Skeletal rig & bone-bbox parity on every NPC/hero GLB (skins >= 1, animations >= 4).
  5. WebGL/WebGPU draw-call & payload budget enforcement.
"""
from __future__ import annotations

import argparse
import json
import struct
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

MEDIA_DIR = Path("/var/lib/axon-forge/media")


def _parse_glb(path: Path) -> tuple[dict[str, Any], bytes]:
    raw = path.read_bytes()
    if len(raw) < 20 or raw[:4] != b"glTF":
        raise ValueError(f"Invalid GLB header: {path}")
    magic, ver, total_len = struct.unpack_from("<4sII", raw, 0)
    json_len, json_type = struct.unpack_from("<II", raw, 12)
    gltf = json.loads(raw[20 : 20 + json_len].decode("utf-8"))
    bin_off = 20 + json_len
    bin_chunk = b""
    if bin_off + 8 <= len(raw):
        bin_len, bin_type = struct.unpack_from("<II", raw, bin_off)
        bin_chunk = raw[bin_off + 8 : bin_off + 8 + bin_len]
    return gltf, bin_chunk


def _read_vec3_accessor(gltf: dict[str, Any], bin_chunk: bytes, acc_idx: int) -> np.ndarray:
    acc = gltf["accessors"][acc_idx]
    bv = gltf["bufferViews"][acc["bufferView"]]
    offset = int(bv.get("byteOffset", 0)) + int(acc.get("byteOffset", 0))
    count = int(acc["count"])
    stride = int(bv.get("byteStride", 12))
    if stride == 12:
        arr = np.frombuffer(bin_chunk, dtype=np.float32, count=count * 3, offset=offset)
        return arr.reshape((count, 3))
    out = np.zeros((count, 3), dtype=np.float32)
    for i in range(count):
        out[i] = struct.unpack_from("<3f", bin_chunk, offset + i * stride)
    return out


def verify_world_glb(
    glb_path: Path,
    gi_lm_path: Path | None = None,
    ao_lm_path: Path | None = None,
    max_size_mb: float = 16.0,
    max_prims: int = 32,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    issues: list[str] = []
    size_mb = glb_path.stat().st_size / (1024 * 1024)
    if size_mb > max_size_mb:
        issues.append(f"glb_too_large:{size_mb:.2f}MB>{max_size_mb}MB")

    gltf, bin_chunk = _parse_glb(glb_path)
    prim_count = 0
    missing_uv1 = 0
    terrain_up_ratio: float | None = None
    materials: list[str] = []

    for mesh in gltf.get("meshes", []):
        for prim in mesh.get("primitives", []):
            prim_count += 1
            attrs = prim.get("attributes", {})
            if "TEXCOORD_0" not in attrs or "TEXCOORD_1" not in attrs:
                missing_uv1 += 1
            mat_idx = prim.get("material")
            mat_name = (
                str(gltf["materials"][mat_idx].get("name", ""))
                if mat_idx is not None and mat_idx < len(gltf.get("materials", []))
                else ""
            )
            materials.append(mat_name)
            if "MossGarden" in mat_name or "Terrain" in mat_name:
                if "NORMAL" in attrs and bin_chunk:
                    nrms = _read_vec3_accessor(gltf, bin_chunk, attrs["NORMAL"])
                    # glTF is Y-up; flat terrain/walkways must point upward (+Y > 0.25)
                    up_frac = float(np.mean(nrms[:, 1] > 0.25))
                    terrain_up_ratio = up_frac if terrain_up_ratio is None else min(terrain_up_ratio, up_frac)

    if prim_count == 0:
        issues.append("zero_primitives")
    if prim_count > max_prims:
        issues.append(f"too_many_prims:{prim_count}>{max_prims}")
    if missing_uv1 > 0:
        issues.append(f"missing_texcoord1_uv2:{missing_uv1}_of_{prim_count}")
    if terrain_up_ratio is not None and terrain_up_ratio < 0.85:
        issues.append(f"inverted_terrain_normals:up_ratio={terrain_up_ratio:.3f}<0.85")

    lm_stats: dict[str, Any] = {}
    for label, lp in [("gi", gi_lm_path), ("ao", ao_lm_path)]:
        if lp is None:
            continue
        if not lp.exists():
            issues.append(f"missing_{label}_lightmap:{lp}")
            continue
        arr = np.asarray(Image.open(lp).convert("RGB"), dtype=np.float32) / 255.0
        lum = 0.2126 * arr[:, :, 0] + 0.7152 * arr[:, :, 1] + 0.0722 * arr[:, :, 2]
        # Measure lit texels (exclude gutter black < 0.02)
        lit = lum[lum > 0.02]
        mean_v = float(np.mean(lit)) if lit.size else 0.0
        std_v = float(np.std(lit)) if lit.size else 0.0
        p95_v = float(np.percentile(lit, 95)) if lit.size else 0.0
        lm_stats[label] = {
            "res": [int(arr.shape[1]), int(arr.shape[0])],
            "mean": round(mean_v, 4),
            "std": round(std_v, 4),
            "p95": round(p95_v, 4),
        }
        if mean_v < 0.15 or mean_v > 0.96:
            issues.append(f"{label}_lightmap_bad_exposure:mean={mean_v:.3f}")
        if std_v < 0.03:
            issues.append(f"{label}_lightmap_flat_no_contrast:std={std_v:.4f}")

    return {
        "kind": "world_glb",
        "path": str(glb_path),
        "ok": len(issues) == 0,
        "issues": issues,
        "size_mb": round(size_mb, 2),
        "primitives": prim_count,
        "materials": materials,
        "terrain_up_normal_ratio": round(terrain_up_ratio, 4) if terrain_up_ratio is not None else None,
        "lightmaps": lm_stats,
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 1),
    }


def verify_npc_rig_glb(glb_path: Path, min_joints: int = 8, min_anims: int = 4) -> dict[str, Any]:
    t0 = time.perf_counter()
    issues: list[str] = []
    if not glb_path.exists():
        return {"kind": "npc_rig", "path": str(glb_path), "ok": False, "issues": ["missing_file"]}
    gltf, bin_chunk = _parse_glb(glb_path)
    skins = gltf.get("skins", [])
    anims = gltf.get("animations", [])
    joints = len(skins[0].get("joints", [])) if skins else 0
    if len(skins) < 1:
        issues.append("skins_zero_static_mannequin")
    if joints < min_joints:
        issues.append(f"too_few_joints:{joints}<{min_joints}")
    if len(anims) < min_anims:
        issues.append(f"too_few_animations:{len(anims)}<{min_anims}")

    # Check mesh height vs max bone translation height parity
    mesh_h: float | None = None
    max_bone_y: float | None = None
    if gltf.get("meshes") and bin_chunk:
        prim = gltf["meshes"][0]["primitives"][0]
        if "POSITION" in prim.get("attributes", {}):
            pts = _read_vec3_accessor(gltf, bin_chunk, prim["attributes"]["POSITION"])
            mesh_h = float(np.max(pts[:, 1]) - np.min(pts[:, 1]))
    if skins:
        nodes = gltf.get("nodes", [])
        # Walk parent chains of joint nodes for approximate rest-pose height
        parent_of: dict[int, int] = {}
        for ni, nd in enumerate(nodes):
            for ch in nd.get("children", []):
                parent_of[int(ch)] = ni
        ys = []
        for j in skins[0].get("joints", []):
            cur = int(j)
            y_sum = 0.0
            seen = set()
            while cur in range(len(nodes)) and cur not in seen:
                seen.add(cur)
                tr = nodes[cur].get("translation")
                if tr and len(tr) >= 2:
                    y_sum += float(tr[1])
                if cur not in parent_of:
                    break
                cur = parent_of[cur]
            ys.append(y_sum)
        if ys:
            max_bone_y = max(ys)
    if mesh_h is not None and max_bone_y is not None and mesh_h > 0.2:
        if max_bone_y > mesh_h * 1.18:
            issues.append(f"floating_skeleton:max_bone_y={max_bone_y:.2f}m>1.18*mesh_h({mesh_h:.2f}m)")

    return {
        "kind": "npc_rig",
        "path": str(glb_path),
        "ok": len(issues) == 0,
        "issues": issues,
        "skins": len(skins),
        "joints": joints,
        "animations": [a.get("name", "") for a in anims],
        "mesh_height_m": round(mesh_h, 3) if mesh_h is not None else None,
        "max_bone_y_m": round(max_bone_y, 3) if max_bone_y is not None else None,
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 1),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="1-Second Pre-Export CereBuild World & Rig Compile Gate")
    ap.add_argument("--world-glb", type=Path, default=MEDIA_DIR / "zen_sanctuary_cycles_world.glb")
    ap.add_argument("--gi-lm", type=Path, default=MEDIA_DIR / "zen_sanctuary_cycles_gi_lm.jpg")
    ap.add_argument("--ao-lm", type=Path, default=MEDIA_DIR / "zen_sanctuary_cycles_ao_lm.jpg")
    ap.add_argument(
        "--npc-glbs",
        nargs="*",
        type=Path,
        default=[
            MEDIA_DIR / "hana_keeper_npc.glb",
            MEDIA_DIR / "kenji_artisan_npc.glb",
            MEDIA_DIR / "sora_zen_hero.glb",
        ],
    )
    args = ap.parse_args()

    t0 = time.perf_counter()
    results = [verify_world_glb(args.world_glb, args.gi_lm, args.ao_lm)]
    for npc in args.npc_glbs:
        results.append(verify_npc_rig_glb(npc))

    all_ok = all(r["ok"] for r in results)
    report = {
        "schema": "cerebuild.verify_world_bundle.v1",
        "ok": all_ok,
        "wrong_acc": 0 if all_ok else sum(len(r["issues"]) for r in results),
        "total_elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 1),
        "checks": results,
    }
    print(json.dumps(report, indent=2, ensure_ascii=True))
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
