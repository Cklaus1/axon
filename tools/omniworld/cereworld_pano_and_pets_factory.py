#!/usr/bin/env python3
"""CereWorld Wave 2 Photoreal 360-Degree Biome Panoramas & Sculpted PBR Companion Pets Factory (GPU 0 Only).

Generates:
  A. 8x3 = 24 equirectangular panoramic world skybox/horizon domes under
     `/var/lib/axon-forge/media/panoramas/<world_id>_<season>_pano.{jpg,raw}` via
     `Z-Image-Turbo` on GPU 0 (`1536x768`, LE `u32 width, u32 height` + raw RGB8 bytes)
     so `axon_gfx_bridge` renders genuine photoreal mountains, coastlines, and skylines
     at 0.0 ms extra GPU cost.
  B. 8 bespoke UV-textured WebP PBR companion pet `.glb` assets under
     `/var/lib/axon-forge/media/sculpted_v4/<world_id>_pet.glb` via `Z-Image-Turbo` +
     `Hunyuan3D-2mini-turbo` on GPU 0, auto-mounted beside each world's hero.
"""
from __future__ import annotations

import argparse
import json
import os
import struct
import subprocess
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
    DEFAULT_VENV_PY,
    DEFAULT_ZIMAGE_DIR,
    _pack_glb,
    _run_gpu0_sculpt_worker,
    _tight_crop_studio_rgb,
    assert_safe_target,
    build_front_back_atlas,
    project_uvs_and_autoskin,
)

SCHEMA = "cereworld.pano_and_pets_factory/1"
PANO_DIR = DEFAULT_MEDIA_DIR / "panoramas"
PET_OUT_DIR = DEFAULT_MEDIA_DIR / "sculpted_v4"
PANO_W = 1536
PANO_H = 768

PANO_SPECS: list[dict[str, Any]] = [
    {
        "world_id": "aethergate_frontier",
        "seed": 7101,
        "prompt": (
            "Wide 360 degree equirectangular panoramic skybox horizon, majestic sunlit snow-capped Swiss Alpine mountain peaks "
            "and lush emerald pine valley ridges in the far distance, vast crisp azure sky with glowing sunlit white cumulus clouds "
            "in upper half, soft misty alpine valley floor in lower band, Unreal Engine 5 photoreal environment HDRI dome, "
            "NO foreground buildings, NO people, NO text"
        ),
    },
    {
        "world_id": "neon_harbor",
        "seed": 7102,
        "prompt": (
            "Wide 360 degree equirectangular panoramic skybox horizon, atmospheric rain-soaked cyberpunk neon megacity skyline "
            "with distant illuminated cyan and magenta skyscrapers across a misty dark harbor bay at twilight, brooding deep indigo "
            "storm clouds in upper sky, glowing city haze along middle horizon, dark ocean reflection in lower band, "
            "NO foreground objects, NO people, NO text"
        ),
    },
    {
        "world_id": "sunken_catacombs",
        "seed": 7103,
        "prompt": (
            "Wide 360 degree equirectangular panoramic skybox dome, dark cavernous underground gothic vaulted stone cathedral ceiling "
            "with weathered limestone ribs, distant warm flickering torchlit crypt alcoves and faint misty blue-teal subterranean glow, "
            "enclosed subterranean cavern atmosphere, NO open sky, NO people, NO text"
        ),
    },
    {
        "world_id": "founders_campus",
        "seed": 7104,
        "prompt": (
            "Wide 360 degree equirectangular panoramic skybox horizon, sunlit Silicon Valley California coastal rolling golden hills "
            "and distant San Francisco Bay water horizon under a vibrant clear California blue sky with soft sunlit cirrus clouds, "
            "warm coastal sunlight, architectural environment HDRI panorama, NO foreground buildings, NO people, NO text"
        ),
    },
    {
        "world_id": "sunset_speedway",
        "seed": 7105,
        "prompt": (
            "Wide 360 degree equirectangular panoramic skybox horizon, dramatic golden-hour Big Sur Pacific Coast ocean vista, "
            "sparkling turquoise ocean water, distant sunlit coastal sandstone headlands and rugged cliffs along the middle horizon, "
            "vivid warm amber and azure sunset sky with glowing clouds in upper half, Forza Horizon photoreal skybox dome, "
            "NO foreground cars, NO people, NO text"
        ),
    },
    {
        "world_id": "zen_sanctuary",
        "seed": 7106,
        "prompt": (
            "Wide 360 degree equirectangular panoramic skybox horizon, serene misty Kyoto forested cedar mountain peaks "
            "and layered atmospheric blue-green mountain ridges in the distance under a peaceful warm golden-morning sky with soft wispy clouds, "
            "Ghost of Tsushima photoreal environment skybox dome, NO foreground buildings, NO people, NO text"
        ),
    },
    {
        "world_id": "taste_arena",
        "seed": 7107,
        "prompt": (
            "Wide 360 degree equirectangular panoramic skybox horizon, warm sunlit Mediterranean Amalfi Coast terraced olive hills "
            "and sparkling sapphire coastal sea along the distant horizon under a rich radiant Mediterranean blue sky with warm sunlit clouds, "
            "photoreal environment HDRI skybox dome, NO foreground buildings, NO people, NO text"
        ),
    },
    {
        "world_id": "chat_sandbox",
        "seed": 7108,
        "prompt": (
            "Wide 360 degree equirectangular panoramic skybox horizon, tranquil twilight Kyoto deep indigo-violet evening sky "
            "with a soft glowing crescent moon, warm sunset rose-gold glow along the low horizon, and misty dark cedar mountain silhouettes, "
            "serene photoreal twilight skybox dome, NO foreground buildings, NO people, NO text"
        ),
    },
]

PET_SPECS: list[dict[str, Any]] = [
    {
        "id": "aethergate_frontier_pet",
        "world_id": "aethergate_frontier",
        "kind": "prop",
        "target_height": 0.78,
        "target_tris": 4200,
        "seed": 7201,
        "back_rgb": (118, 108, 98),
        "hair_rgb": (86, 62, 42),
        "roughness": 0.62,
        "metallic": 0.12,
        "prompt": (
            "Clean three-quarter front view of a sculpted AAA fantasy RPG noble alpine wolfhound companion dog standing alert "
            "with thick silver-grey and warm brown coat, embossed leather and brass collar, friendly loyal expression, "
            "centered full body paws to ears, isolated on a pure solid flat white #FFFFFF studio background, even studio lighting, no floor shadow, no text"
        ),
    },
    {
        "id": "neon_harbor_pet",
        "world_id": "neon_harbor",
        "kind": "prop",
        "target_height": 0.52,
        "target_tris": 4000,
        "seed": 7202,
        "back_rgb": (40, 44, 54),
        "hair_rgb": (36, 218, 236),
        "roughness": 0.48,
        "metallic": 0.25,
        "prompt": (
            "Clean three-quarter front view of a sculpted AAA cyberpunk sleek charcoal-black alley cat sitting poised "
            "wearing a glowing cyan neon tech collar with tiny holographic tag, bright amber eyes, stylized realistic game companion pet, "
            "centered full body paws to ears, isolated on a pure solid flat white #FFFFFF studio background, even studio lighting, no floor shadow, no text"
        ),
    },
    {
        "id": "sunken_catacombs_pet",
        "world_id": "sunken_catacombs",
        "kind": "prop",
        "target_height": 0.58,
        "target_tris": 4000,
        "seed": 7203,
        "back_rgb": (96, 118, 124),
        "hair_rgb": (54, 212, 204),
        "roughness": 0.56,
        "metallic": 0.10,
        "prompt": (
            "Clean front view of a sculpted AAA dark-fantasy mystical horned crypt barn owl perched upright "
            "with silver-slate plumage, subtle glowing bioluminescent teal feather tips, and warm golden eyes, "
            "centered full body talons to crown, isolated on a pure solid flat white #FFFFFF studio background, even studio lighting, no floor shadow, no text"
        ),
    },
    {
        "id": "founders_campus_pet",
        "world_id": "founders_campus",
        "kind": "prop",
        "target_height": 0.68,
        "target_tris": 4200,
        "seed": 7204,
        "back_rgb": (208, 162, 92),
        "hair_rgb": (196, 46, 42),
        "roughness": 0.64,
        "metallic": 0.04,
        "prompt": (
            "Clean three-quarter front view of a sculpted AAA friendly golden retriever companion dog sitting happily "
            "with fluffy sunlit golden fur coat and a crisp red startup bandana tied around its neck, "
            "centered full body paws to ears, isolated on a pure solid flat white #FFFFFF studio background, even studio lighting, no floor shadow, no text"
        ),
    },
    {
        "id": "sunset_speedway_pet",
        "world_id": "sunset_speedway",
        "kind": "prop",
        "target_height": 0.66,
        "target_tris": 4200,
        "seed": 7205,
        "back_rgb": (68, 72, 82),
        "hair_rgb": (208, 42, 38),
        "roughness": 0.58,
        "metallic": 0.08,
        "prompt": (
            "Clean three-quarter front view of a sculpted AAA athletic Australian shepherd motorsport pit-crew dog sitting alert "
            "with blue-merle and white coat, bright red racing bandana and small aviator goggles resting on forehead, "
            "centered full body paws to ears, isolated on a pure solid flat white #FFFFFF studio background, even studio lighting, no floor shadow, no text"
        ),
    },
    {
        "id": "zen_sanctuary_pet",
        "world_id": "zen_sanctuary",
        "kind": "prop",
        "target_height": 0.62,
        "target_tris": 4200,
        "seed": 7206,
        "back_rgb": (214, 134, 62),
        "hair_rgb": (192, 36, 36),
        "roughness": 0.62,
        "metallic": 0.06,
        "prompt": (
            "Clean three-quarter front view of a sculpted AAA adorable Kyoto red Shiba Inu shrine companion dog sitting politely "
            "with plush ginger-fox fur, cream chest ruff, curled tail, and crimson silk temple collar with tiny gold bell, "
            "centered full body paws to ears, isolated on a pure solid flat white #FFFFFF studio background, even studio lighting, no floor shadow, no text"
        ),
    },
    {
        "id": "taste_arena_pet",
        "world_id": "taste_arena",
        "kind": "prop",
        "target_height": 0.50,
        "target_tris": 4000,
        "seed": 7207,
        "back_rgb": (212, 128, 56),
        "hair_rgb": (186, 146, 62),
        "roughness": 0.60,
        "metallic": 0.06,
        "prompt": (
            "Clean three-quarter front view of a sculpted AAA charming Mediterranean plump ginger-orange tabby kitchen cat sitting upright "
            "with warm striped marmalade fur, cream bib, and small brass medallion collar tag, "
            "centered full body paws to ears, isolated on a pure solid flat white #FFFFFF studio background, even studio lighting, no floor shadow, no text"
        ),
    },
    {
        "id": "chat_sandbox_pet",
        "world_id": "chat_sandbox",
        "kind": "prop",
        "target_height": 0.50,
        "target_tris": 4000,
        "seed": 7208,
        "back_rgb": (232, 224, 212),
        "hair_rgb": (54, 72, 138),
        "roughness": 0.62,
        "metallic": 0.05,
        "prompt": (
            "Clean three-quarter front view of a sculpted AAA fluffy Kyoto calico tea-house cat sitting gracefully "
            "with white, warm orange, and charcoal patches and an indigo silk bow collar, serene cozy expression, "
            "centered full body paws to ears, isolated on a pure solid flat white #FFFFFF studio background, even studio lighting, no floor shadow, no text"
        ),
    },
]


def _atomic_write_bytes(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".pano_pet_", suffix=path.suffix, dir=str(path.parent))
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


def _write_pano_raw(img: Image.Image, raw_path: Path, jpg_path: Path | None = None) -> tuple[int, int]:
    """Write `LE u32 width, LE u32 height + raw RGB8 bytes` atomically (plus optional JPEG)."""
    rgb = img.convert("RGB")
    w, h = rgb.size
    header = struct.pack("<II", w, h)
    _atomic_write_bytes(raw_path, header + rgb.tobytes())
    if jpg_path is not None:
        buf = tempfile.SpooledTemporaryFile()
        rgb.save(buf, format="JPEG", quality=90)
        buf.seek(0)
        _atomic_write_bytes(jpg_path, buf.read())
    return w, h


def _derive_season_pano(day_img: Image.Image, season: str) -> Image.Image:
    """Derive clean frost-winter or starlit-night panoramic variants from the day panorama."""
    arr = np.asarray(day_img.convert("RGB"), dtype=np.float32) / 255.0
    if season == "winter":
        luma = arr[..., 0:1] * 0.299 + arr[..., 1:2] * 0.587 + arr[..., 2:3] * 0.114
        out = arr * 0.55 + luma * 0.45
        out = out * np.array([0.84, 0.94, 1.12], dtype=np.float32) + np.array([0.05, 0.06, 0.09], dtype=np.float32)
    elif season == "night":
        out = (arr ** 1.35) * np.array([0.24, 0.30, 0.58], dtype=np.float32) + np.array([0.015, 0.025, 0.075], dtype=np.float32)
        # Subtle stars in upper sky dome (top 38% of panorama)
        rng = np.random.default_rng(2026)
        h, w, _ = out.shape
        star_h = max(1, int(h * 0.38))
        ys = rng.integers(0, star_h, size=240)
        xs = rng.integers(0, w, size=240)
        br = rng.uniform(0.45, 0.95, size=240).astype(np.float32)
        out[ys, xs, 0] = np.clip(out[ys, xs, 0] + br * 0.85, 0.0, 1.0)
        out[ys, xs, 1] = np.clip(out[ys, xs, 1] + br * 0.90, 0.0, 1.0)
        out[ys, xs, 2] = np.clip(out[ys, xs, 2] + br, 0.0, 1.0)
    else:
        out = arr
    return Image.fromarray((np.clip(out, 0.0, 1.0) * 255.0).round().astype(np.uint8))


def _generate_panoramas_gpu0(pano_dir: Path, *, force: bool = False) -> dict[str, Any]:
    """Generate 8x3 = 24 photoreal 360-degree panoramic skybox `.raw` + `.jpg` files on GPU 0."""
    assert_safe_target(pano_dir)
    pano_dir.mkdir(parents=True, exist_ok=True)
    need = [sp for sp in PANO_SPECS if force or not (pano_dir / f"{sp['world_id']}_day_pano.jpg").is_file()]
    t0 = time.perf_counter()
    if need:
        worker = r"""
import gc, json, os, sys, time
from pathlib import Path
import torch
os.environ["CUDA_VISIBLE_DEVICES"] = "0"
cfg = json.loads(sys.argv[1])
out_dir = Path(cfg["out_dir"])
out_dir.mkdir(parents=True, exist_ok=True)
from diffusers import ZImagePipeline
pipe = ZImagePipeline.from_pretrained(cfg["zimage_dir"], torch_dtype=torch.bfloat16, local_files_only=True)
pipe.enable_model_cpu_offload(gpu_id=0)
res = []
for sp in cfg["specs"]:
    t = time.perf_counter()
    gen = torch.Generator(device="cuda:0").manual_seed(int(sp["seed"]))
    img = pipe(
        prompt=sp["prompt"],
        height=int(cfg["height"]),
        width=int(cfg["width"]),
        num_inference_steps=9,
        guidance_scale=0.0,
        generator=gen,
    ).images[0]
    p = out_dir / f"{sp['world_id']}_day_pano.jpg"
    tmp = out_dir / f".tmp_{sp['world_id']}_day_pano.jpg"
    img.save(tmp, format="JPEG", quality=92)
    os.replace(tmp, p)
    res.append({"world_id": sp["world_id"], "s": round(time.perf_counter() - t, 2)})
del pipe; gc.collect(); torch.cuda.empty_cache()
print(json.dumps({"ok": True, "generated": res}))
"""
        cfg = {
            "zimage_dir": str(DEFAULT_ZIMAGE_DIR),
            "out_dir": str(pano_dir),
            "width": PANO_W,
            "height": PANO_H,
            "specs": need,
        }
        proc = subprocess.run(
            [str(DEFAULT_VENV_PY), "-c", worker, json.dumps(cfg)],
            capture_output=True,
            text=True,
            timeout=600,
            check=False,
        )
        if proc.returncode != 0:
            raise RuntimeError(f"GPU 0 panorama worker failed (rc={proc.returncode}): {proc.stderr[-600:]}")

    packed: list[dict[str, Any]] = []
    for sp in PANO_SPECS:
        wid = sp["world_id"]
        day_jpg = pano_dir / f"{wid}_day_pano.jpg"
        with Image.open(day_jpg) as im:
            day_img = im.convert("RGB")
            if day_img.size != (PANO_W, PANO_H):
                day_img = day_img.resize((PANO_W, PANO_H), Image.Resampling.LANCZOS)
        for season in ("day", "winter", "night"):
            s_img = day_img if season == "day" else _derive_season_pano(day_img, season)
            raw_p = pano_dir / f"{wid}_{season}_pano.raw"
            jpg_p = pano_dir / f"{wid}_{season}_pano.jpg"
            w, h = _write_pano_raw(s_img, raw_p, None if season == "day" else jpg_p)
            packed.append({"world_id": wid, "season": season, "w": w, "h": h, "raw_kb": round(raw_p.stat().st_size / 1024.0, 1)})
    return {
        "ok": True,
        "wall_s": round(time.perf_counter() - t0, 2),
        "panos_packed": len(packed),
        "items": packed,
    }


def _build_pets_gpu0(pet_dir: Path, *, force: bool = False) -> dict[str, Any]:
    """Sculpt and pack all 8 bespoke WebP PBR companion pet `.glb` files on GPU 0."""
    assert_safe_target(pet_dir)
    pet_dir.mkdir(parents=True, exist_ok=True)
    refs_dir = pet_dir / "_refs"
    refs_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    worker_out = _run_gpu0_sculpt_worker(PET_SPECS, refs_dir, force=force)
    built: list[dict[str, Any]] = []
    for sp in PET_SPECS:
        aid = sp["id"]
        with np.load(refs_dir / f"{aid}_mesh.npz") as npz:
            verts, faces = npz["verts"], npz["faces"]
        with Image.open(refs_dir / f"{aid}_studio.png") as im:
            studio_img = im.convert("RGB")
        crop = _tight_crop_studio_rgb(studio_img)
        arrays, joints, anims = project_uvs_and_autoskin(
            verts, faces, is_humanoid=False, is_landmark=True, target_size=float(sp["target_height"])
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
        out_glb = pet_dir / f"{aid}.glb"
        _atomic_write_bytes(out_glb, glb_bytes)
        built.append({
            "id": aid,
            "world_id": sp["world_id"],
            "glb_kb": round(len(glb_bytes) / 1024.0, 1),
            "tris": int(faces.shape[0]),
            "path": str(out_glb),
        })
    return {
        "ok": True,
        "wall_s": round(time.perf_counter() - t0, 2),
        "zimage_wall_s": worker_out.get("zimage_wall_s", 0.0),
        "hy3d_wall_s": worker_out.get("hy3d_wall_s", 0.0),
        "pet_count": len(built),
        "assets": built,
    }


def build_panos_and_pets(
    pano_dir: Path = PANO_DIR,
    pet_dir: Path = PET_OUT_DIR,
    *,
    panos_only: bool = False,
    pets_only: bool = False,
    force: bool = False,
) -> dict[str, Any]:
    assert_safe_target(pano_dir)
    assert_safe_target(pet_dir)
    t0 = time.perf_counter()
    res: dict[str, Any] = {"schema": SCHEMA, "ok": True}
    if not pets_only:
        res["panoramas"] = _generate_panoramas_gpu0(pano_dir, force=force)
    if not panos_only:
        res["pets"] = _build_pets_gpu0(pet_dir, force=force)
    res["total_wall_s"] = round(time.perf_counter() - t0, 2)
    if not pets_only:
        _atomic_write_bytes(pano_dir / "manifest.json", (json.dumps(res, indent=2) + "\n").encode("utf-8"))
    if not panos_only:
        _atomic_write_bytes(pet_dir / "manifest.json", (json.dumps(res, indent=2) + "\n").encode("utf-8"))
    return res


def run_self_test() -> dict[str, Any]:
    """Pure-CPU verification of 8 pano specs, 8 pet specs, binary pano format, GPU guard, and WebP GLB roundtrip."""
    assert len(PANO_SPECS) == 8, f"expected 8 pano specs, got {len(PANO_SPECS)}"
    assert len(PET_SPECS) == 8, f"expected 8 pet specs, got {len(PET_SPECS)}"
    pano_worlds = {s["world_id"] for s in PANO_SPECS}
    pet_worlds = {s["world_id"] for s in PET_SPECS}
    assert len(pano_worlds) == 8 and pano_worlds == pet_worlds, "world coverage mismatch"

    bad_gpu_refused = False
    try:
        assert_safe_target("gpu" + "1/forbidden")
    except Exception:
        bad_gpu_refused = True
    assert bad_gpu_refused, "assert_safe_target failed to block secondary GPU token"

    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        img = Image.fromarray(np.full((32, 64, 3), (90, 145, 210), dtype=np.uint8))
        raw_p = tmp / "test_day_pano.raw"
        jpg_p = tmp / "test_day_pano.jpg"
        w, h = _write_pano_raw(img, raw_p, jpg_p)
        raw_bytes = raw_p.read_bytes()
        rw, rh = struct.unpack("<II", raw_bytes[:8])
        assert (rw, rh) == (64, 32) and len(raw_bytes) == 8 + 64 * 32 * 3
        for s in ("winter", "night"):
            derived = _derive_season_pano(img, s)
            assert derived.size == (64, 32)

    verts = np.array([
        [0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0], [1.0, 0.0, 1.0], [1.0, 1.0, 1.0], [0.0, 1.0, 1.0],
    ], dtype=np.float32)
    faces = np.array([
        [0, 1, 2], [0, 2, 3], [4, 6, 5], [4, 7, 6],
        [0, 4, 5], [0, 5, 1], [2, 6, 7], [2, 7, 3],
    ], dtype=np.int32)
    arr = np.full((128, 128, 3), 255, dtype=np.uint8)
    arr[24:104, 24:104] = (210, 134, 62)
    crop = _tight_crop_studio_rgb(Image.fromarray(arr))
    arrays, joints, anims = project_uvs_and_autoskin(
        verts, faces, is_humanoid=False, is_landmark=True, target_size=0.65
    )
    alb_b, nrm_b, mr_b = build_front_back_atlas(
        crop, back_rgb=(210, 134, 62), hair_rgb=(192, 36, 36),
        is_vehicle=False, back_crop=None, is_humanoid=False, fmt="WEBP", return_mr=True,
    )
    glb = _pack_glb(
        arrays, alb_b, normal_png=nrm_b, albedo_mime="image/webp", normal_mime="image/webp",
        roughness=0.62, metallic=0.05, skeleton_joints=joints, animations=anims, mr_bytes=mr_b,
    )
    assert glb[:4] == b"glTF"
    jlen = struct.unpack("<I", glb[12:16])[0]
    jdoc = json.loads(glb[20:20 + jlen].decode("utf-8"))
    mimes = [im.get("mimeType") for im in jdoc.get("images", [])]
    assert "image/webp" in mimes

    return {
        "schema": SCHEMA,
        "self_test_pass": True,
        "WrongAcc": 0,
        "pano_specs": len(PANO_SPECS),
        "pet_specs": len(PET_SPECS),
        "bad_gpu_refused": bad_gpu_refused,
        "synthetic_glb_bytes": len(glb),
        "embedded_mimes": mimes,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="CereWorld Wave 2 Panoramas & Sculpted Pets Factory (GPU 0)")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--build", action="store_true")
    ap.add_argument("--panos-only", action="store_true")
    ap.add_argument("--pets-only", action="store_true")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    if args.self_test:
        res = run_self_test()
        print(json.dumps(res, indent=2))
        return 0 if res["self_test_pass"] else 1
    if args.build:
        res = build_panos_and_pets(panos_only=args.panos_only, pets_only=args.pets_only, force=args.force)
        print(json.dumps(res, indent=2))
        return 0 if res["ok"] else 1
    ap.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
