#!/usr/bin/env python3
"""CereWorld Wave 2 Sculpted PBR v2 Asset Factory (GPU 0 Only).

Upgrades each of the 8 CereWorld worlds' low-poly placeholder trees, rival `#11` GT coupe,
and iconic architectural landmarks into sculpted, UV-textured WebP PBR `.glb` assets
saved under `/var/lib/axon-forge/media/sculpted_v2/` and auto-mounted by `axon_gfx_bridge`.

Reuses the verified GPU-0-guarded `Z-Image-Turbo` + `Hunyuan3D-2mini-turbo` worker and
PBR WebP glTF 2.0 packer from `cereworld_hunyuan3d_sculpt_factory.py`.
"""
from __future__ import annotations

import argparse
import json
import os
import struct
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

_OMNI_DIR = str(Path(__file__).resolve().parent)
if _OMNI_DIR not in sys.path:
    sys.path.insert(0, _OMNI_DIR)

from cereworld_hunyuan3d_sculpt_factory import (  # type: ignore[import-not-found]
    DEFAULT_MEDIA_DIR,
    _pack_glb,
    _run_gpu0_sculpt_worker,
    _tight_crop_studio_rgb,
    assert_safe_target,
    build_front_back_atlas,
    project_uvs_and_autoskin,
)

SCHEMA = "cereworld.sculpted_v2_factory/1"
DEFAULT_OUT_DIR = DEFAULT_MEDIA_DIR / "sculpted_v2"

SCULPTED_V2_SPECS: list[dict[str, Any]] = [
    {
        "id": "sunset_speedway_gt11_rival",
        "world_id": "sunset_speedway",
        "kind": "vehicle",
        "target_length": 4.15,
        "target_tris": 5200,
        "seed": 5101,
        "back_rgb": (24, 68, 178),
        "hair_rgb": (22, 28, 38),
        "roughness": 0.16,
        "metallic": 0.68,
        "prompt": (
            "Clean pure side profile view of a sleek stylized AAA cobalt blue and silver GT sports car coupe "
            "with white racing number 11 decal on door, carbon fiber rear GT wing, sculpted aerodynamic fenders, "
            "tinted dark sapphire cockpit canopy, two detailed silver alloy racing wheels with black rubber tires, "
            "centered horizontally, isolated on a pure solid flat white #FFFFFF studio background, even studio lighting, no floor shadow, no text"
        ),
    },
    {
        "id": "sunset_speedway_tree",
        "world_id": "sunset_speedway",
        "kind": "landmark",
        "target_height": 7.2,
        "target_tris": 4800,
        "seed": 5102,
        "back_rgb": (36, 78, 42),
        "hair_rgb": (78, 56, 40),
        "roughness": 0.68,
        "metallic": 0.04,
        "prompt": (
            "Front view of a sculpted AAA Mediterranean coastal cypress tree with textured warm brown bark trunk "
            "and dense layered emerald cypress needle foliage crown, stylized realistic game environment asset, "
            "standing straight upright centered head to root, isolated on a pure solid flat white #FFFFFF studio background, even studio lighting, no floor shadow, no text"
        ),
    },
    {
        "id": "sunset_speedway_landmark",
        "world_id": "sunset_speedway",
        "kind": "landmark",
        "target_height": 6.5,
        "target_tris": 5400,
        "seed": 5103,
        "back_rgb": (212, 54, 42),
        "hair_rgb": (225, 228, 232),
        "roughness": 0.34,
        "metallic": 0.45,
        "prompt": (
            "Front architectural view of a sleek AAA Pacific coastal motorsport pit timing tower and observation deck, "
            "clean white concrete and brushed steel frame with red and checkered racing stripes and glass race control windows, "
            "centered full building upright, isolated on a pure solid flat white #FFFFFF studio background, even studio lighting, no floor shadow, no text"
        ),
    },
    {
        "id": "aethergate_frontier_tree",
        "world_id": "aethergate_frontier",
        "kind": "landmark",
        "target_height": 7.4,
        "target_tris": 4800,
        "seed": 5201,
        "back_rgb": (42, 88, 38),
        "hair_rgb": (84, 58, 36),
        "roughness": 0.72,
        "metallic": 0.02,
        "prompt": (
            "Front view of a grand sculpted AAA medieval fantasy ancient gnarled oak tree with mossy dark brown trunk "
            "and lush sunlit emerald and golden-green layered leaf canopy, rich RPG environment foliage asset, "
            "centered upright full tree, isolated on a pure solid flat white #FFFFFF studio background, even studio lighting, no floor shadow, no text"
        ),
    },
    {
        "id": "aethergate_frontier_landmark",
        "world_id": "aethergate_frontier",
        "kind": "landmark",
        "target_height": 8.6,
        "target_tris": 5600,
        "seed": 5202,
        "back_rgb": (132, 124, 112),
        "hair_rgb": (96, 62, 40),
        "roughness": 0.64,
        "metallic": 0.14,
        "prompt": (
            "Front architectural view of a sculpted AAA alpine medieval stone aqueduct gatehouse archway with carved limestone blocks, "
            "timber roof eaves, and warm bronze lanterns flanking the central stone arch, "
            "centered full monument upright, isolated on a pure solid flat white #FFFFFF studio background, even studio lighting, no floor shadow, no text"
        ),
    },
    {
        "id": "neon_harbor_tree",
        "world_id": "neon_harbor",
        "kind": "landmark",
        "target_height": 3.0,
        "target_tris": 4400,
        "seed": 5301,
        "back_rgb": (24, 120, 112),
        "hair_rgb": (36, 42, 54),
        "roughness": 0.38,
        "metallic": 0.42,
        "prompt": (
            "Front view of a sculpted AAA cyberpunk illuminated bonsai tree inside a sleek dark brushed-metal planter "
            "with glowing cyan LED rim strips and sculpted teal-emerald foliage pads, "
            "centered upright full asset, isolated on a pure solid flat white #FFFFFF studio background, even studio lighting, no floor shadow, no text"
        ),
    },
    {
        "id": "neon_harbor_landmark",
        "world_id": "neon_harbor",
        "kind": "landmark",
        "target_height": 13.5,
        "target_tris": 5600,
        "seed": 5302,
        "back_rgb": (24, 34, 52),
        "hair_rgb": (32, 198, 224),
        "roughness": 0.28,
        "metallic": 0.62,
        "prompt": (
            "Front architectural view of a sculpted AAA cyberpunk futuristic megatower building with dark charcoal steel facade, "
            "stacked skybridge terraces, glowing cyan and magenta neon trim lines and glass observation deck, "
            "centered upright full tower, isolated on a pure solid flat white #FFFFFF studio background, even studio lighting, no floor shadow, no text"
        ),
    },
    {
        "id": "sunken_catacombs_tree",
        "world_id": "sunken_catacombs",
        "kind": "landmark",
        "target_height": 4.2,
        "target_tris": 4600,
        "seed": 5401,
        "back_rgb": (34, 146, 138),
        "hair_rgb": (54, 48, 44),
        "roughness": 0.56,
        "metallic": 0.10,
        "prompt": (
            "Front view of a sculpted AAA dark-fantasy bioluminescent fungal crypt tree with twisted ancient stone-grey roots "
            "and tiered glowing cyan-teal mushroom canopies, stylized realistic RPG dungeon prop, "
            "centered upright full asset, isolated on a pure solid flat white #FFFFFF studio background, even studio lighting, no floor shadow, no text"
        ),
    },
    {
        "id": "sunken_catacombs_landmark",
        "world_id": "sunken_catacombs",
        "kind": "landmark",
        "target_height": 9.8,
        "target_tris": 5400,
        "seed": 5402,
        "back_rgb": (86, 82, 76),
        "hair_rgb": (176, 118, 48),
        "roughness": 0.68,
        "metallic": 0.18,
        "prompt": (
            "Front architectural view of a sculpted AAA gothic carved stone vaulted catacomb shrine archway "
            "with ribbed medieval limestone columns, weathered relief carvings, and glowing warm bronze braziers, "
            "centered upright full monument, isolated on a pure solid flat white #FFFFFF studio background, even studio lighting, no floor shadow, no text"
        ),
    },
    {
        "id": "founders_campus_tree",
        "world_id": "founders_campus",
        "kind": "landmark",
        "target_height": 5.2,
        "target_tris": 4600,
        "seed": 5501,
        "back_rgb": (82, 108, 66),
        "hair_rgb": (96, 82, 66),
        "roughness": 0.66,
        "metallic": 0.04,
        "prompt": (
            "Front view of a sculpted AAA sunlit California coastal olive tree with gracefully twisted pale wood trunk "
            "and airy silvery-sage green foliage crown, modern architectural landscape game asset, "
            "centered upright full tree, isolated on a pure solid flat white #FFFFFF studio background, even studio lighting, no floor shadow, no text"
        ),
    },
    {
        "id": "zen_sanctuary_tree",
        "world_id": "zen_sanctuary",
        "kind": "landmark",
        "target_height": 6.4,
        "target_tris": 4800,
        "seed": 5601,
        "back_rgb": (168, 38, 34),
        "hair_rgb": (68, 48, 36),
        "roughness": 0.64,
        "metallic": 0.03,
        "prompt": (
            "Front view of a sculpted AAA Kyoto autumn Japanese red maple tree with dark graceful curving branches "
            "and vibrant crimson scarlet and amber layered leaf canopy, Ghost of Tsushima art style, "
            "centered upright full tree, isolated on a pure solid flat white #FFFFFF studio background, even studio lighting, no floor shadow, no text"
        ),
    },
    {
        "id": "zen_sanctuary_landmark",
        "world_id": "zen_sanctuary",
        "kind": "landmark",
        "target_height": 7.6,
        "target_tris": 5600,
        "seed": 5602,
        "back_rgb": (112, 54, 38),
        "hair_rgb": (54, 58, 64),
        "roughness": 0.56,
        "metallic": 0.12,
        "prompt": (
            "Front architectural view of a sculpted AAA traditional Kyoto multi-tiered wooden cedar pagoda shrine "
            "with curved slate tiled eaves, warm vermilion timber beams, and hanging paper temple lanterns, "
            "centered upright full monument, isolated on a pure solid flat white #FFFFFF studio background, even studio lighting, no floor shadow, no text"
        ),
    },
    {
        "id": "taste_arena_tree",
        "world_id": "taste_arena",
        "kind": "landmark",
        "target_height": 6.4,
        "target_tris": 4600,
        "seed": 5701,
        "back_rgb": (58, 102, 44),
        "hair_rgb": (148, 86, 52),
        "roughness": 0.64,
        "metallic": 0.05,
        "prompt": (
            "Front view of a sculpted AAA Mediterranean courtyard fig and citrus tree planted in an ornate terracotta planter "
            "with glossy dark green foliage and small bright golden oranges, warm sunlit game environment asset, "
            "centered upright full asset, isolated on a pure solid flat white #FFFFFF studio background, even studio lighting, no floor shadow, no text"
        ),
    },
    {
        "id": "taste_arena_landmark",
        "world_id": "taste_arena",
        "kind": "landmark",
        "target_height": 4.0,
        "target_tris": 5200,
        "seed": 5702,
        "back_rgb": (182, 104, 48),
        "hair_rgb": (198, 168, 128),
        "roughness": 0.34,
        "metallic": 0.52,
        "prompt": (
            "Front architectural view of a sculpted AAA Mediterranean limestone and hammered copper culinary hearth monument "
            "with ornate brass fire urn, spice garland archway, and warm glowing hearth coals, "
            "centered upright full monument, isolated on a pure solid flat white #FFFFFF studio background, even studio lighting, no floor shadow, no text"
        ),
    },
    {
        "id": "chat_sandbox_tree",
        "world_id": "chat_sandbox",
        "kind": "landmark",
        "target_height": 6.0,
        "target_tris": 4600,
        "seed": 5801,
        "back_rgb": (218, 134, 152),
        "hair_rgb": (74, 52, 40),
        "roughness": 0.62,
        "metallic": 0.03,
        "prompt": (
            "Front view of a sculpted AAA Kyoto courtyard weeping sakura cherry blossom tree with graceful dark wood trunk "
            "and lush soft pink flowering canopy cascades, tranquil Japanese garden game asset, "
            "centered upright full tree, isolated on a pure solid flat white #FFFFFF studio background, even studio lighting, no floor shadow, no text"
        ),
    },
]


def _atomic_write_bytes(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".sculpt2_", suffix=path.suffix, dir=str(path.parent))
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
        os.replace(tmp_name, path)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def build_sculpted_v2_glbs(
    out_dir: Path = DEFAULT_OUT_DIR,
    *,
    only_ids: list[str] | None = None,
    force: bool = False,
) -> dict[str, Any]:
    """Run GPU 0 Z-Image-Turbo + Hunyuan3D-2mini-turbo and pack WebP PBR GLBs into `out_dir`."""
    assert_safe_target(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    refs_dir = out_dir / "_refs"
    refs_dir.mkdir(parents=True, exist_ok=True)

    specs = [s for s in SCULPTED_V2_SPECS if not only_ids or s["id"] in only_ids]
    if not specs:
        raise ValueError(f"No matching SCULPTED_V2_SPECS for only_ids={only_ids!r}")

    t0 = time.perf_counter()
    worker_out = _run_gpu0_sculpt_worker(specs, refs_dir, force=force)

    built: list[dict[str, Any]] = []
    for sp in specs:
        aid = sp["id"]
        with np.load(refs_dir / f"{aid}_mesh.npz") as npz:
            verts, faces = npz["verts"], npz["faces"]
        studio_img = Image.open(refs_dir / f"{aid}_studio.png").convert("RGB")
        crop = _tight_crop_studio_rgb(studio_img)

        is_vehicle = sp["kind"] == "vehicle"
        is_landmark = sp["kind"] in ("landmark", "prop")
        target_sz = float(sp.get("target_length", 4.15) if is_vehicle else sp.get("target_height", 6.0))
        arrays, joints, anims = project_uvs_and_autoskin(
            verts, faces, is_humanoid=False, is_landmark=is_landmark, target_size=target_sz
        )
        alb_bytes, nrm_bytes, mr_bytes = build_front_back_atlas(
            crop,
            back_rgb=sp["back_rgb"],
            hair_rgb=sp["hair_rgb"],
            is_vehicle=is_vehicle,
            back_crop=None,
            is_humanoid=False,
            fmt="WEBP",
            return_mr=True,
        )
        glb_bytes = _pack_glb(
            arrays,
            alb_bytes,
            normal_png=nrm_bytes,
            albedo_mime="image/webp",
            normal_mime="image/webp",
            roughness=float(sp["roughness"]),
            metallic=float(sp["metallic"]),
            skeleton_joints=joints,
            animations=anims,
            mr_bytes=mr_bytes,
            morph_targets=None,
        )
        out_glb = out_dir / f"{aid}.glb"
        _atomic_write_bytes(out_glb, glb_bytes)
        built.append({
            "id": aid,
            "world_id": sp["world_id"],
            "kind": sp["kind"],
            "glb_kb": round(len(glb_bytes) / 1024.0, 1),
            "tris": int(faces.shape[0]),
            "path": str(out_glb),
        })

    manifest = {
        "schema": SCHEMA,
        "ok": True,
        "total_wall_s": round(time.perf_counter() - t0, 2),
        "zimage_wall_s": worker_out.get("zimage_wall_s", 0.0),
        "hy3d_wall_s": worker_out.get("hy3d_wall_s", 0.0),
        "asset_count": len(built),
        "total_glb_kb": round(sum(b["glb_kb"] for b in built), 1),
        "assets": built,
    }
    _atomic_write_bytes(
        out_dir / "manifest.json",
        (json.dumps(manifest, indent=2) + "\n").encode("utf-8"),
    )
    return manifest


def run_self_test() -> dict[str, Any]:
    """Pure-CPU verification of specs, GPU-1 refusal, and synthetic WebP PBR GLB round-trip."""
    assert len(SCULPTED_V2_SPECS) == 15, f"expected 15 specs, got {len(SCULPTED_V2_SPECS)}"
    ids = [s["id"] for s in SCULPTED_V2_SPECS]
    assert len(set(ids)) == 15, "duplicate spec ids"
    worlds_covered = {s["world_id"] for s in SCULPTED_V2_SPECS}
    assert len(worlds_covered) == 8, f"expected all 8 worlds covered, got {worlds_covered}"

    # Verify GPU-1 guard refuses forbidden targets
    gpu1_refused = False
    try:
        assert_safe_target("cuda:1/bad")
    except Exception:
        gpu1_refused = True
    assert gpu1_refused, "assert_safe_target failed to refuse cuda:1"

    # Synthetic mini-mesh UV + WebP PBR GLB round-trip
    verts = np.array([
        [0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 2.0, 0.0], [0.0, 2.0, 0.0],
        [0.0, 0.0, 1.0], [1.0, 0.0, 1.0], [1.0, 2.0, 1.0], [0.0, 2.0, 1.0],
    ], dtype=np.float32)
    faces = np.array([
        [0, 1, 2], [0, 2, 3], [4, 6, 5], [4, 7, 6],
        [0, 4, 5], [0, 5, 1], [2, 6, 7], [2, 7, 3],
    ], dtype=np.int32)
    img = Image.new("RGB", (128, 128), (255, 255, 255))
    arr = np.asarray(img).copy()
    arr[24:104, 24:104] = (46, 128, 62)
    crop = _tight_crop_studio_rgb(Image.fromarray(arr))
    arrays, joints, anims = project_uvs_and_autoskin(
        verts, faces, is_humanoid=False, is_landmark=True, target_size=6.0
    )
    alb_b, nrm_b, mr_b = build_front_back_atlas(
        crop, back_rgb=(46, 128, 62), hair_rgb=(80, 58, 40),
        is_vehicle=False, back_crop=None, is_humanoid=False, fmt="WEBP", return_mr=True,
    )
    glb = _pack_glb(
        arrays, alb_b, normal_png=nrm_b, albedo_mime="image/webp", normal_mime="image/webp",
        roughness=0.62, metallic=0.05, skeleton_joints=joints, animations=anims, mr_bytes=mr_b,
    )
    assert glb[:4] == b"glTF", "bad glTF magic"
    jlen = struct.unpack("<I", glb[12:16])[0]
    jdoc = json.loads(glb[20:20 + jlen].decode("utf-8"))
    mimes = [im.get("mimeType") for im in jdoc.get("images", [])]
    assert "image/webp" in mimes, f"expected embedded image/webp, got {mimes}"

    return {
        "schema": SCHEMA,
        "self_test_pass": True,
        "WrongAcc": 0,
        "spec_count": len(SCULPTED_V2_SPECS),
        "worlds_covered": len(worlds_covered),
        "gpu1_refused": gpu1_refused,
        "synthetic_glb_bytes": len(glb),
        "embedded_mimes": mimes,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="CereWorld Wave 2 Sculpted PBR v2 Factory (GPU 0)")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--build", action="store_true")
    ap.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR))
    ap.add_argument("--only", nargs="*", default=None)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    if args.self_test:
        res = run_self_test()
        print(json.dumps(res, indent=2))
        return 0 if res["self_test_pass"] else 1
    if args.build:
        res = build_sculpted_v2_glbs(Path(args.out_dir), only_ids=args.only, force=args.force)
        print(json.dumps(res, indent=2))
        return 0 if res["ok"] else 1
    ap.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
