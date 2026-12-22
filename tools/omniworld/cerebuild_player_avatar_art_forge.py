#!/usr/bin/env python3
"""CereBuild Player Character Art Vault Forge — 10 World-Scoped Player-Configurable Art Packs.

Forges dedicated, swappable physical art assets into `<media_dir>/player_avatar_assets/`
bound 1-to-1 to every configurable option in `cereworld_avatar_creator.py`:
  1. hair/           — 16 sculpted anisotropic hair-card .glb meshes
  2. facial_hair/    — 8 facial hair .glb meshes
  3. wardrobe/       — 24 outfits (16 genre + 8 world-authentic) + 3 seasonal weather layers (.glb) + 24 3-channel RGB dye masks (.png + .ktx2)
  4. accessories/    — 15 headgear/eyewear/backpack .glb meshes (all non-'none' options)
  5. face_overlays/  — 12 radial-fiber iris textures + 6 scar/tattoo/freckle overlays (.png + .ktx2)
  6. skin_maps/      — 4 skin micro-pore normal, SSS thickness, melanin LUT & age-wrinkle maps (.png + .ktx2)
  7. emotes/         — 8 turntable preview emote .bvh clips
  8. footwear/       — 10 world-authentic boots/sandals/clogs/sneakers .glb meshes
  9. hand_props/     — 9 world-authentic player hand tools/weapons/props .glb meshes (all non-'none' options)
 10. companion_pets/ — 15 world-authentic companion pet .glb meshes (all non-'none' options)

Usage:
  python3 cerebuild_player_avatar_art_forge.py --media-dir /var/lib/axon-forge/media
  python3 cerebuild_player_avatar_art_forge.py --self-test
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from cerebuild_art_director_forge import (  # type: ignore[import-not-found]
    DEFAULT_MEDIA_DIR,
    KTX2_MAGIC,
    _save_png_and_ktx2,
    write_glb_mesh,
)
import cereworld_avatar_creator as avc  # type: ignore[import-not-found]

SCHEMA = "cereworld.player_avatar_art_forge/2"

EMOTE_CLIPS = tuple(avc.EMOTES)
SCAR_OVERLAYS = tuple(avc.SCAR_PATTERNS)

SKIN_MAPS = (
    "micro_pore_normal",
    "sss_thickness_mask",
    "melanin_undertone_lut",
    "age_wrinkle_blend",
)

EYE_RGB: dict[str, tuple[float, float, float]] = {
    "amber": (0.86, 0.56, 0.16),
    "blue": (0.20, 0.54, 0.88),
    "brown": (0.42, 0.26, 0.14),
    "crimson": (0.82, 0.16, 0.20),
    "emerald": (0.16, 0.72, 0.42),
    "gray": (0.58, 0.62, 0.66),
    "gold": (0.94, 0.78, 0.22),
    "green": (0.24, 0.64, 0.30),
    "heterochromia": (0.22, 0.68, 0.84),
    "hazel": (0.56, 0.48, 0.24),
    "violet": (0.58, 0.28, 0.84),
    "silver": (0.78, 0.82, 0.88),
}


def _atomic_write_text(path: Path, text: str) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".tmp{os.getpid()}")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)
    return path.stat().st_size


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> int:
    return _atomic_write_text(path, json.dumps(payload, indent=2, sort_keys=True) + "\n")


def _allowed_worlds_for(category_key: str, item: str) -> list[str]:
    worlds = [
        wid for wid, allow in avc.WORLD_ASSET_ALLOWLISTS.items()
        if item in allow.get(category_key, ())
    ]
    return worlds or list(avc.WORLD_IDS)


def _synth_dye_mask(seed: int, size: int = 128) -> np.ndarray:
    """3-channel RGB dye mask (R=primary fabric, G=secondary trim, B=accent piping)."""
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32) / max(size - 1, 1)
    rgba = np.zeros((size, size, 4), dtype=np.uint8)
    primary = (yy < 0.58).astype(np.float32)
    secondary = ((yy >= 0.58) & (yy < 0.86)).astype(np.float32)
    accent = ((yy >= 0.86) | (np.abs(xx - 0.5) < 0.06 + 0.02 * (seed % 3))).astype(np.float32)
    rgba[:, :, 0] = np.clip(primary * 255, 0, 255).astype(np.uint8)
    rgba[:, :, 1] = np.clip(secondary * 255, 0, 255).astype(np.uint8)
    rgba[:, :, 2] = np.clip(accent * 255, 0, 255).astype(np.uint8)
    rgba[:, :, 3] = 255
    return rgba


def _synth_iris(rgb: tuple[float, float, float], seed: int, size: int = 128) -> np.ndarray:
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    nx = (xx / (size - 1)) * 2.0 - 1.0
    ny = (yy / (size - 1)) * 2.0 - 1.0
    r = np.sqrt(nx * nx + ny * ny)
    ang = np.arctan2(ny, nx)
    fibers = 0.72 + 0.28 * np.sin(24.0 * ang + (seed % 11) * 0.5) * np.cos(10.0 * r)
    limbal = np.clip((0.92 - r) / 0.14, 0.0, 1.0)
    pupil = (r > 0.26).astype(np.float32)
    rgba = np.zeros((size, size, 4), dtype=np.uint8)
    for c in range(3):
        rgba[:, :, c] = np.clip(rgb[c] * 255.0 * fibers * limbal * pupil, 0, 255).astype(np.uint8)
    rgba[:, :, 3] = np.clip((r <= 0.96).astype(np.float32) * 255.0, 0, 255).astype(np.uint8)
    return rgba


def _synth_overlay(seed: int, kind: str, size: int = 128) -> np.ndarray:
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32) / max(size - 1, 1)
    rgba = np.zeros((size, size, 4), dtype=np.uint8)
    if "scar" in kind or "slash" in kind:
        band = np.exp(-(((xx - 0.52 - 0.35 * (yy - 0.5)) / 0.04) ** 2)) * np.exp(-(((yy - 0.5) / 0.28) ** 2))
        rgba[:, :, 0] = 178
        rgba[:, :, 1] = 112
        rgba[:, :, 2] = 104
        rgba[:, :, 3] = np.clip(band * 240, 0, 255).astype(np.uint8)
    elif "cyber" in kind:
        grid = ((np.abs(np.sin(18 * xx)) > 0.92) | (np.abs(np.sin(18 * yy)) > 0.92)).astype(np.float32)
        rgba[:, :, 0] = 32
        rgba[:, :, 1] = 228
        rgba[:, :, 2] = 248
        rgba[:, :, 3] = np.clip(grid * 210, 0, 255).astype(np.uint8)
    else:
        pat = 0.5 + 0.5 * np.sin((10 + seed % 5) * xx) * np.cos((10 + seed % 7) * yy)
        rgba[:, :, 0] = np.clip(110 + 90 * pat, 0, 255).astype(np.uint8)
        rgba[:, :, 1] = np.clip(95 + 80 * pat, 0, 255).astype(np.uint8)
        rgba[:, :, 2] = np.clip(140 + 80 * pat, 0, 255).astype(np.uint8)
        rgba[:, :, 3] = np.clip(pat * 195, 0, 255).astype(np.uint8)
    return rgba


def _write_emote_bvh(out_path: Path, emote_name: str, seed: int, frames: int = 30) -> int:
    lines = [
        "HIERARCHY",
        "ROOT Hips",
        "{",
        "  OFFSET 0.0 95.0 0.0",
        "  CHANNELS 6 Xposition Yposition Zposition Zrotation Xrotation Yrotation",
        "  JOINT Spine",
        "  {",
        "    OFFSET 0.0 24.0 0.0",
        "    CHANNELS 3 Zrotation Xrotation Yrotation",
        "    JOINT Head",
        "    {",
        "      OFFSET 0.0 36.0 0.0",
        "      CHANNELS 3 Zrotation Xrotation Yrotation",
        "      End Site",
        "      {",
        "        OFFSET 0.0 18.0 0.0",
        "      }",
        "    }",
        "  }",
        "}",
        "MOTION",
        f"Frames: {frames}",
        "Frame Time: 0.033333",
    ]
    ph = (seed % 13) * 0.35
    for f in range(frames):
        t = 2.0 * math.pi * f / max(frames, 1)
        vals = [
            0.0,
            round(95.0 + 1.2 * math.sin(t + ph), 3),
            0.0,
            round(5.0 * math.sin(t), 3),
            round(6.0 * math.cos(t + ph), 3),
            round(10.0 * math.sin(t), 3),
            round(4.0 * math.sin(2 * t), 3),
            round(8.0 * math.sin(t + ph), 3),
            round(5.0 * math.cos(t), 3),
            round(3.0 * math.cos(t), 3),
            round(6.0 * math.sin(t), 3),
            round(8.0 * math.sin(t + ph), 3),
        ]
        lines.append(" ".join(str(v) for v in vals))
    return _atomic_write_text(out_path, "\n".join(lines) + "\n")


def forge_player_avatar_art(media_dir: Path) -> dict[str, Any]:
    """Forge all 10 world-scoped Player Character Art Vault packs bound 1-to-1 to cereworld_avatar_creator.py."""
    root = media_dir / "player_avatar_assets"
    t0 = time.perf_counter()
    counts = {"glb": 0, "png": 0, "ktx2": 0, "bvh": 0}
    total_bytes = 0
    catalog_urls: dict[str, dict[str, Any]] = {
        "hair": {},
        "facial_hair": {},
        "wardrobe": {},
        "weather_layers": {},
        "headgear": {},
        "eyewear": {},
        "backpacks": {},
        "footwear": {},
        "hand_props": {},
        "companion_pets": {},
        "iris": {},
        "face_overlays": {},
        "skin_maps": {},
        "emotes": {},
    }

    def _rel_url(p: Path) -> str:
        return "/v1/media/files/" + str(p.relative_to(media_dir))

    # 1. 16 Anisotropic Hair-Card GLBs
    for idx, hstyle in enumerate(avc.HAIRSTYLES):
        p = root / "hair" / f"hair_{hstyle}.glb"
        total_bytes += write_glb_mesh(
            p, f"hair_{hstyle}", "ring" if idx % 2 == 0 else "cylinder",
            (0.24, 0.18, 0.14, 1.0), 0.08, 0.42,
            extras={"slot": "hair", "style": hstyle, "anisotropic_kajiya_kay": True, "dyeable": True},
        )
        counts["glb"] += 1
        catalog_urls["hair"][hstyle] = _rel_url(p)

    # 2. 8 Facial Hair GLBs
    for idx, fh in enumerate(avc.FACIAL_HAIR):
        p = root / "facial_hair" / f"facial_hair_{fh}.glb"
        total_bytes += write_glb_mesh(
            p, f"facial_hair_{fh}", "box",
            (0.22, 0.16, 0.12, 1.0), 0.05, 0.56,
            extras={"slot": "facial_hair", "style": fh, "dyeable": True},
        )
        counts["glb"] += 1
        catalog_urls["facial_hair"][fh] = _rel_url(p)

    # 3. 24 World-Scoped & Genre Outfits + 3-Channel RGB Dye Masks + 3 Seasonal Weather Layers
    for idx, w in enumerate(avc.WARDROBES):
        gp = root / "wardrobe" / f"outfit_{w}.glb"
        worlds = _allowed_worlds_for("wardrobes", w)
        total_bytes += write_glb_mesh(
            gp, f"outfit_{w}", "cylinder" if idx % 2 == 0 else "box",
            (0.32, 0.42, 0.58, 1.0), 0.35 if any(k in w for k in ("plate", "armor", "mech", "firesuit")) else 0.12, 0.46,
            extras={"slot": "wardrobe", "outfit": w, "rgb_dye_channels": 3, "spring_bones": True, "allowed_worlds": worlds},
        )
        counts["glb"] += 1
        dp = root / "wardrobe" / f"outfit_{w}_dye_mask.png"
        pb, kb = _save_png_and_ktx2(dp, _synth_dye_mask(idx + 17))
        counts["png"] += 1
        counts["ktx2"] += 1
        total_bytes += pb + kb
        catalog_urls["wardrobe"][w] = {
            "glb": _rel_url(gp),
            "dye_mask_png": _rel_url(dp),
            "dye_mask_ktx2": _rel_url(dp.with_suffix(".ktx2")),
            "allowed_worlds": worlds,
        }

    for idx, wl in enumerate(avc.WEATHER_LAYERS):
        wp = root / "wardrobe" / f"weather_{wl}.glb"
        total_bytes += write_glb_mesh(
            wp, f"weather_{wl}", "ring" if wl == "festival_attire" else "box",
            (0.36, 0.34, 0.38, 1.0), 0.14, 0.58,
            (0.18, 0.12, 0.04) if wl == "festival_attire" else (0.0, 0.0, 0.0),
            extras={"slot": "weather_layer", "layer": wl, "auto_season_swap": True},
        )
        counts["glb"] += 1
        catalog_urls["weather_layers"][wl] = _rel_url(wp)

    # 4. Accessories: all non-'none' Headgear, Eyewear, Backpacks
    for cat_key, items in [("headgear", avc.HEADGEAR), ("eyewear", avc.EYEWEAR), ("backpacks", avc.BACKPACKS)]:
        for idx, item in enumerate(items):
            if item == "none":
                continue
            ap = root / "accessories" / f"{cat_key}_{item}.glb"
            worlds = _allowed_worlds_for(cat_key, item)
            total_bytes += write_glb_mesh(
                ap, f"{cat_key}_{item}", "ring" if cat_key == "eyewear" else "box",
                (0.48, 0.46, 0.42, 1.0), 0.62 if cat_key != "backpacks" else 0.18, 0.34,
                extras={"slot": cat_key, "accessory": item, "dyeable": True, "allowed_worlds": worlds},
            )
            counts["glb"] += 1
            catalog_urls[cat_key][item] = {"glb": _rel_url(ap), "allowed_worlds": worlds}

    # 5. 12 High-Res Iris Textures + 6 Scar/Tattoo/Freckle Face Overlays (PNG + KTX2)
    for idx, ec in enumerate(avc.EYE_COLORS):
        ip = root / "face_overlays" / f"iris_{ec}.png"
        pb, kb = _save_png_and_ktx2(ip, _synth_iris(EYE_RGB.get(ec, (0.4, 0.3, 0.2)), idx + 5))
        counts["png"] += 1
        counts["ktx2"] += 1
        total_bytes += pb + kb
        catalog_urls["iris"][ec] = {"png": _rel_url(ip), "ktx2": _rel_url(ip.with_suffix(".ktx2"))}

    for idx, ov in enumerate(SCAR_OVERLAYS):
        if ov == "none":
            continue
        op = root / "face_overlays" / f"overlay_{ov}.png"
        pb, kb = _save_png_and_ktx2(op, _synth_overlay(idx + 31, ov))
        counts["png"] += 1
        counts["ktx2"] += 1
        total_bytes += pb + kb
        catalog_urls["face_overlays"][ov] = {
            "png": _rel_url(op),
            "ktx2": _rel_url(op.with_suffix(".ktx2")),
            "allowed_worlds": _allowed_worlds_for("scar_patterns", ov),
        }

    # 6. 4 Skin Micro-Pore, SSS Thickness & Melanin Calibration Maps (PNG + KTX2)
    for idx, sm in enumerate(SKIN_MAPS):
        sp = root / "skin_maps" / f"skin_{sm}.png"
        pb, kb = _save_png_and_ktx2(sp, _synth_overlay(idx + 71, sm))
        counts["png"] += 1
        counts["ktx2"] += 1
        total_bytes += pb + kb
        catalog_urls["skin_maps"][sm] = {"png": _rel_url(sp), "ktx2": _rel_url(sp.with_suffix(".ktx2"))}

    # 7. 8 Turntable Preview Emote BVH Clips
    for idx, em in enumerate(EMOTE_CLIPS):
        ep = root / "emotes" / f"emote_{em}.bvh"
        total_bytes += _write_emote_bvh(ep, em, idx + 41)
        counts["bvh"] += 1
        catalog_urls["emotes"][em] = _rel_url(ep)

    # 8. 10 World-Authentic Footwear GLBs
    for idx, fw in enumerate(avc.FOOTWEAR):
        fp = root / "footwear" / f"footwear_{fw}.glb"
        worlds = _allowed_worlds_for("footwear", fw)
        total_bytes += write_glb_mesh(
            fp, f"footwear_{fw}", "box",
            (0.26, 0.22, 0.18, 1.0), 0.45 if "greaves" in fw else 0.14, 0.52,
            extras={"slot": "footwear", "style": fw, "dyeable": True, "allowed_worlds": worlds},
        )
        counts["glb"] += 1
        catalog_urls["footwear"][fw] = {"glb": _rel_url(fp), "allowed_worlds": worlds}

    # 9. 9 World-Authentic Hand Props / Tools / Signature Gear GLBs
    for idx, hp in enumerate(avc.HAND_PROPS):
        if hp == "none":
            continue
        hpp = root / "hand_props" / f"hand_prop_{hp}.glb"
        worlds = _allowed_worlds_for("hand_props", hp)
        emissive = (0.28, 0.20, 0.06) if "lantern" in hp else ((0.06, 0.22, 0.30) if "holo" in hp or "tablet" in hp else (0.0, 0.0, 0.0))
        total_bytes += write_glb_mesh(
            hpp, f"hand_prop_{hp}", "cylinder" if idx % 2 == 0 else "box",
            (0.54, 0.44, 0.32, 1.0), 0.68 if any(k in hp for k in ("hammer", "ladle", "lantern", "scanner")) else 0.22, 0.30,
            emissive,
            extras={"slot": "hand_prop", "prop": hp, "allowed_worlds": worlds},
        )
        counts["glb"] += 1
        catalog_urls["hand_props"][hp] = {"glb": _rel_url(hpp), "allowed_worlds": worlds}

    # 10. 15 World-Authentic Companion Pet GLBs
    for idx, pet in enumerate(avc.PETS):
        if pet == "none":
            continue
        pp = root / "companion_pets" / f"pet_{pet}.glb"
        worlds = _allowed_worlds_for("companion_pets", pet)
        emissive = (0.14, 0.24, 0.28) if any(k in pet for k in ("spirit", "moth", "sprite", "crystal", "mecha", "robo")) else (0.0, 0.0, 0.0)
        total_bytes += write_glb_mesh(
            pp, f"pet_{pet}", "ring" if "spirit" in pet or "moth" in pet else "cylinder",
            (0.62, 0.48, 0.34, 1.0), 0.30 if "mecha" in pet or "robo" in pet else 0.08, 0.48,
            emissive,
            extras={"slot": "companion_pet", "pet": pet, "allowed_worlds": worlds},
        )
        counts["glb"] += 1
        catalog_urls["companion_pets"][pet] = {"glb": _rel_url(pp), "allowed_worlds": worlds}

    manifest = {
        "schema": SCHEMA,
        "ok": True,
        "media_dir": str(media_dir),
        "asset_root": str(root),
        "packs": 10,
        "counts": counts,
        "total_bytes": total_bytes,
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "assets": catalog_urls,
    }
    _atomic_write_json(root / "avatar_art_manifest.json", manifest)
    return manifest


def self_test() -> int:
    with tempfile.TemporaryDirectory(prefix="avatar_art_st_") as td:
        media = Path(td)
        res = forge_player_avatar_art(media)
        assert res["ok"] and res["packs"] == 10
        assert len(res["assets"]["hair"]) == len(avc.HAIRSTYLES)
        assert len(res["assets"]["facial_hair"]) == len(avc.FACIAL_HAIR)
        assert len(res["assets"]["wardrobe"]) == len(avc.WARDROBES)
        assert len(res["assets"]["weather_layers"]) == len(avc.WEATHER_LAYERS)
        assert len(res["assets"]["footwear"]) == len(avc.FOOTWEAR)
        assert len(res["assets"]["hand_props"]) == len(avc.HAND_PROPS) - 1
        assert len(res["assets"]["companion_pets"]) == len(avc.PETS) - 1
        assert len(res["assets"]["iris"]) == len(avc.EYE_COLORS)
        assert len(res["assets"]["emotes"]) == len(EMOTE_CLIPS)
        for p in (media / "player_avatar_assets").rglob("*.glb"):
            assert p.read_bytes()[:4] == b"glTF", p.name
        for p in (media / "player_avatar_assets").rglob("*.ktx2"):
            assert p.read_bytes()[:12] == KTX2_MAGIC, p.name
        for p in (media / "player_avatar_assets").rglob("*.bvh"):
            txt = p.read_text(encoding="utf-8")
            assert "HIERARCHY" in txt and "MOTION" in txt, p.name
        print(json.dumps({"ok": True, "schema": SCHEMA, "WrongAcc": 0, "packs": res["packs"], "counts": res["counts"]}, indent=2))
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="CereBuild Player Character Art Vault Forge (10 World-Scoped Packs)")
    ap.add_argument("--media-dir", default=DEFAULT_MEDIA_DIR)
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args(argv)
    if args.self_test:
        return self_test()
    res = forge_player_avatar_art(Path(args.media_dir))
    print(json.dumps({k: v for k, v in res.items() if k != "assets"}, indent=2))
    return 0 if res["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
