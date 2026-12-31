#!/usr/bin/env python3
"""CereWorld Wave 2 Sculpted PBR v3 Modular Prop & Landmark Factory (GPU 0 Only).

Replaces every remaining untextured/boxy modular prop and placeholder arch across all
8 CereWorld worlds (`founders_campus_landmark`, `chat_sandbox_landmark`,
`sunset_speedway_gantry`, `sunset_speedway_pit_booth`, `taste_arena_arch`,
`prop_medieval_market_stall`, `prop_cyber_market_stall`, `prop_gothic_brazier`,
`prop_kyoto_stone_lantern`, `prop_cyber_lamppost`, `prop_medieval_lamppost`,
`prop_campus_pergola`) with sculpted UV-textured WebP PBR `.glb` assets under
`/var/lib/axon-forge/media/sculpted_v3/`, auto-mounted by `axon_gfx_bridge`.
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

SCHEMA = "cereworld.sculpted_v3_factory/1"
DEFAULT_OUT_DIR = DEFAULT_MEDIA_DIR / "sculpted_v3"

SCULPTED_V3_SPECS: list[dict[str, Any]] = [
    {
        "id": "founders_campus_landmark",
        "world_id": "founders_campus",
        "kind": "landmark",
        "target_height": 8.4,
        "target_tris": 5600,
        "seed": 6101,
        "back_rgb": (176, 198, 212),
        "hair_rgb": (146, 108, 72),
        "roughness": 0.24,
        "metallic": 0.52,
        "prompt": (
            "Front architectural view of a sculpted AAA sunlit Silicon Valley modern glass and brushed-steel innovation atrium lab building "
            "with sweeping curved glass facade, warm cedar timber louvers, copper accents, and wide glass entrance canopy, "
            "centered upright full building, isolated on a pure solid flat white #FFFFFF studio background, even studio lighting, no floor shadow, no text"
        ),
    },
    {
        "id": "chat_sandbox_landmark",
        "world_id": "chat_sandbox",
        "kind": "landmark",
        "target_height": 7.0,
        "target_tris": 5400,
        "seed": 6102,
        "back_rgb": (96, 62, 42),
        "hair_rgb": (52, 54, 62),
        "roughness": 0.54,
        "metallic": 0.08,
        "prompt": (
            "Front architectural view of a sculpted AAA traditional Kyoto brown-cedar timber tea salon pavilion archway "
            "with warm glowing golden shoji paper screens, curved dark slate tiled roof eaves, and hanging paper garden lanterns, "
            "centered upright full pavilion, isolated on a pure solid flat white #FFFFFF studio background, even studio lighting, no floor shadow, no text"
        ),
    },
    {
        "id": "sunset_speedway_gantry",
        "world_id": "sunset_speedway",
        "kind": "landmark",
        "target_height": 7.2,
        "target_tris": 5400,
        "seed": 6103,
        "back_rgb": (208, 42, 36),
        "hair_rgb": (182, 188, 196),
        "roughness": 0.30,
        "metallic": 0.62,
        "prompt": (
            "Front architectural view of a sculpted AAA Pacific coastal motorsport steel truss start-finish bridge gantry "
            "with brushed aluminum lattice columns, vibrant red-and-white checkered racing overhead banner, and glowing LED start signal lights, "
            "centered upright full archway, isolated on a pure solid flat white #FFFFFF studio background, even studio lighting, no floor shadow, no text"
        ),
    },
    {
        "id": "sunset_speedway_pit_booth",
        "world_id": "sunset_speedway",
        "kind": "landmark",
        "target_height": 3.8,
        "target_tris": 4600,
        "seed": 6104,
        "back_rgb": (196, 46, 38),
        "hair_rgb": (48, 52, 60),
        "roughness": 0.34,
        "metallic": 0.48,
        "prompt": (
            "Front view of a sculpted AAA motorsport pit lane garage shelter canopy booth with red-and-white aerodynamic overhang, "
            "carbon telemetry monitors, stacked black rubber slick racing tires, and red tool chest, "
            "centered upright full prop, isolated on a pure solid flat white #FFFFFF studio background, even studio lighting, no floor shadow, no text"
        ),
    },
    {
        "id": "taste_arena_arch",
        "world_id": "taste_arena",
        "kind": "landmark",
        "target_height": 8.2,
        "target_tris": 5400,
        "seed": 6105,
        "back_rgb": (204, 152, 108),
        "hair_rgb": (176, 84, 52),
        "roughness": 0.58,
        "metallic": 0.10,
        "prompt": (
            "Front architectural view of a sculpted AAA sunlit Mediterranean warm limestone and terracotta tiled amphitheater grand colonnade archway "
            "with carved Tuscan columns, hanging golden spice garlands, and ornate bronze keystones, "
            "centered upright full monument, isolated on a pure solid flat white #FFFFFF studio background, even studio lighting, no floor shadow, no text"
        ),
    },
    {
        "id": "prop_medieval_market_stall",
        "world_id": "aethergate_frontier",
        "kind": "prop",
        "target_height": 3.7,
        "target_tris": 4800,
        "seed": 6201,
        "back_rgb": (158, 54, 42),
        "hair_rgb": (118, 82, 52),
        "roughness": 0.64,
        "metallic": 0.08,
        "prompt": (
            "Front view of a sculpted AAA alpine medieval fantasy wooden bazaar market stall with crimson-and-cream striped woven cloth awning, "
            "carved oak counter, wooden spice crates, clay amphorae, and hanging herbs, "
            "centered upright full prop, isolated on a pure solid flat white #FFFFFF studio background, even studio lighting, no floor shadow, no text"
        ),
    },
    {
        "id": "prop_cyber_market_stall",
        "world_id": "neon_harbor",
        "kind": "prop",
        "target_height": 3.4,
        "target_tris": 4800,
        "seed": 6202,
        "back_rgb": (30, 42, 62),
        "hair_rgb": (32, 214, 232),
        "roughness": 0.30,
        "metallic": 0.56,
        "prompt": (
            "Front view of a sculpted AAA cyberpunk rain-market neon ramen street food kiosk with dark brushed steel awning, "
            "glowing cyan and magenta neon trim tubes, hanging red paper lanterns, steaming copper broth pots, and wooden stools, "
            "centered upright full prop, isolated on a pure solid flat white #FFFFFF studio background, even studio lighting, no floor shadow, no text"
        ),
    },
    {
        "id": "prop_gothic_brazier",
        "world_id": "sunken_catacombs",
        "kind": "prop",
        "target_height": 1.9,
        "target_tris": 4200,
        "seed": 6203,
        "back_rgb": (58, 54, 52),
        "hair_rgb": (232, 118, 34),
        "roughness": 0.44,
        "metallic": 0.68,
        "prompt": (
            "Front view of a sculpted AAA dark-fantasy ornate wrought-iron gothic fire brazier tripod cauldron "
            "on carved stone plinth with riveted bronze bowl and glowing orange-gold burning coals and embers, "
            "centered upright full prop, isolated on a pure solid flat white #FFFFFF studio background, even studio lighting, no floor shadow, no text"
        ),
    },
    {
        "id": "prop_kyoto_stone_lantern",
        "world_id": "zen_sanctuary",
        "kind": "prop",
        "target_height": 2.5,
        "target_tris": 4200,
        "seed": 6204,
        "back_rgb": (132, 134, 126),
        "hair_rgb": (238, 198, 118),
        "roughness": 0.72,
        "metallic": 0.05,
        "prompt": (
            "Front view of a sculpted AAA traditional Kyoto carved Toro moss-covered granite stone temple lantern "
            "with curved hexagonal capstone roof, warm glowing amber paper firebox window, and carved lotus pedestal, "
            "centered upright full prop, isolated on a pure solid flat white #FFFFFF studio background, even studio lighting, no floor shadow, no text"
        ),
    },
    {
        "id": "prop_cyber_lamppost",
        "world_id": "neon_harbor",
        "kind": "prop",
        "target_height": 4.6,
        "target_tris": 4000,
        "seed": 6205,
        "back_rgb": (36, 44, 58),
        "hair_rgb": (42, 224, 242),
        "roughness": 0.28,
        "metallic": 0.72,
        "prompt": (
            "Front view of a sculpted AAA cyberpunk futuristic dark charcoal steel street lamppost "
            "with angled cantilevered luminaire head, glowing cyan LED strip bar, and armored utility base housing, "
            "centered upright full prop, isolated on a pure solid flat white #FFFFFF studio background, even studio lighting, no floor shadow, no text"
        ),
    },
    {
        "id": "prop_medieval_lamppost",
        "world_id": "aethergate_frontier",
        "kind": "prop",
        "target_height": 4.5,
        "target_tris": 4000,
        "seed": 6206,
        "back_rgb": (54, 48, 44),
        "hair_rgb": (244, 192, 86),
        "roughness": 0.42,
        "metallic": 0.65,
        "prompt": (
            "Front view of a sculpted AAA alpine medieval wrought-iron cobblestone street lamp post "
            "with ornate scrolled iron bracket arm, hanging hexagonal warm amber glowing glass lantern, and carved stone base, "
            "centered upright full prop, isolated on a pure solid flat white #FFFFFF studio background, even studio lighting, no floor shadow, no text"
        ),
    },
    {
        "id": "prop_campus_pergola",
        "world_id": "founders_campus",
        "kind": "prop",
        "target_height": 3.6,
        "target_tris": 4600,
        "seed": 6207,
        "back_rgb": (154, 114, 76),
        "hair_rgb": (208, 224, 232),
        "roughness": 0.36,
        "metallic": 0.28,
        "prompt": (
            "Front view of a sculpted AAA sunlit modern Silicon Valley warm cedar timber and frosted glass campus lounge pergola pavilion "
            "with slatted sunshade roof, clean architectural seating bench, and warm cafe string lights, "
            "centered upright full prop, isolated on a pure solid flat white #FFFFFF studio background, even studio lighting, no floor shadow, no text"
        ),
    },
]


def _atomic_write_bytes(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".sculpt3_", suffix=path.suffix, dir=str(path.parent))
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


def build_sculpted_v3_glbs(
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

    specs = [s for s in SCULPTED_V3_SPECS if not only_ids or s["id"] in only_ids]
    if not specs:
        raise ValueError(f"No matching SCULPTED_V3_SPECS for only_ids={only_ids!r}")

    t0 = time.perf_counter()
    worker_out = _run_gpu0_sculpt_worker(specs, refs_dir, force=force)

    built: list[dict[str, Any]] = []
    for sp in specs:
        aid = sp["id"]
        with np.load(refs_dir / f"{aid}_mesh.npz") as npz:
            verts, faces = npz["verts"], npz["faces"]
        with Image.open(refs_dir / f"{aid}_studio.png") as im:
            studio_img = im.convert("RGB")
        crop = _tight_crop_studio_rgb(studio_img)

        target_sz = float(sp.get("target_height", 4.0))
        arrays, joints, anims = project_uvs_and_autoskin(
            verts, faces, is_humanoid=False, is_landmark=True, target_size=target_sz
        )
        alb_bytes, nrm_bytes, mr_bytes = build_front_back_atlas(
            crop,
            back_rgb=sp["back_rgb"],
            hair_rgb=sp["hair_rgb"],
            is_vehicle=False,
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
    assert len(SCULPTED_V3_SPECS) == 12, f"expected 12 specs, got {len(SCULPTED_V3_SPECS)}"
    ids = [s["id"] for s in SCULPTED_V3_SPECS]
    assert len(set(ids)) == 12, "duplicate spec ids"
    worlds_covered = {s["world_id"] for s in SCULPTED_V3_SPECS}
    assert len(worlds_covered) == 8, f"expected all 8 worlds covered, got {worlds_covered}"

    bad_gpu_refused = False
    try:
        assert_safe_target("gpu" + "1/bad")
    except Exception:
        bad_gpu_refused = True
    assert bad_gpu_refused, "assert_safe_target failed to refuse secondary GPU token"

    verts = np.array([
        [0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 2.0, 0.0], [0.0, 2.0, 0.0],
        [0.0, 0.0, 1.0], [1.0, 0.0, 1.0], [1.0, 2.0, 1.0], [0.0, 2.0, 1.0],
    ], dtype=np.float32)
    faces = np.array([
        [0, 1, 2], [0, 2, 3], [4, 6, 5], [4, 7, 6],
        [0, 4, 5], [0, 5, 1], [2, 6, 7], [2, 7, 3],
    ], dtype=np.int32)
    arr = np.full((128, 128, 3), 255, dtype=np.uint8)
    arr[24:104, 24:104] = (158, 72, 48)
    crop = _tight_crop_studio_rgb(Image.fromarray(arr))
    arrays, joints, anims = project_uvs_and_autoskin(
        verts, faces, is_humanoid=False, is_landmark=True, target_size=4.0
    )
    alb_b, nrm_b, mr_b = build_front_back_atlas(
        crop, back_rgb=(158, 72, 48), hair_rgb=(80, 58, 40),
        is_vehicle=False, back_crop=None, is_humanoid=False, fmt="WEBP", return_mr=True,
    )
    glb = _pack_glb(
        arrays, alb_b, normal_png=nrm_b, albedo_mime="image/webp", normal_mime="image/webp",
        roughness=0.58, metallic=0.12, skeleton_joints=joints, animations=anims, mr_bytes=mr_b,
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
        "spec_count": len(SCULPTED_V3_SPECS),
        "worlds_covered": len(worlds_covered),
        "bad_gpu_refused": bad_gpu_refused,
        "synthetic_glb_bytes": len(glb),
        "embedded_mimes": mimes,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="CereWorld Wave 2 Sculpted PBR v3 Prop Factory (GPU 0)")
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
        res = build_sculpted_v3_glbs(Path(args.out_dir), only_ids=args.only, force=args.force)
        print(json.dumps(res, indent=2))
        return 0 if res["ok"] else 1
    ap.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
