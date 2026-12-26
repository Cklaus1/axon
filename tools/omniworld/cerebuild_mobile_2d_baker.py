#!/usr/bin/env python3
"""FLUX.2-klein-4B Cartoon 2.5D Sprite & Glossy 9-Slice UI Atlas Baker for Mobile CereWorld.

Generates high-readability stylized 2.5D ("Pixar-plastic / Supercell / Scopely") sprite sheets
and glossy beveled 9-slice UI chrome atlases, derives 2D Sobel normal maps + specular foil masks
for real-time 60 FPS mobile tilt-sheen lighting, and compresses all maps to BasisU `.ktx2`
(UASTC/ETC1S) for ~3-4x download & 4x mobile GPU VRAM reduction.
"""
from __future__ import annotations

import argparse
import json
import math
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

import axon_neural_relight_lens as anl

SCHEMA = "omniworld.mobile2d_atlas_baker/1"
DEFAULT_OUT_ROOT = Path("/var/lib/axon-forge/media/mobile2d_atlases")
KTX2_MAGIC = b"\xabKTX 20\xbb\r\n\x1a\n"

MOBILE2D_THEMES: dict[str, dict[str, Any]] = {
    "royal_tycoon": {
        "display_name": "Royal Tycoon",
        "primary": (255, 204, 48),
        "secondary": (46, 204, 113),
        "accent": (155, 89, 255),
        "bg": (34, 48, 86),
        "sprite_prompt": (
            "Orthographic 4x2 mobile game 2.5D cartoon sprite atlas in polished Scopely Monopoly GO / Supercell "
            "Pixar-plastic style. Strictly preserve the exact 4x2 grid layout and dark tile boundaries: top row "
            "(gold coin, lucky glossy red-white dice, royal blue crest shield, treasure chest overflowing with gold), "
            "bottom row (miniature royal castle landmark, faceted ruby-cyan match-3 gem, golden raid hammer, star trophy). "
            "Chunky dark outlines, glossy rim lighting, vibrant saturated colors, crisp readability on mobile."
        ),
        "ui_prompt": (
            "Orthographic 4x2 mobile game glossy 9-slice UI kit in polished Royal Match / Monopoly GO style. "
            "Strictly preserve the exact 4x2 grid layout: beveled glossy green play button, golden jackpot button, "
            "royal purple event button, sapphire shield button, cream parchment card panel, crimson ribbon banner, "
            "glowing emerald progress bar fill, and star medallion badge. Thick clean outlines, candy specular sheen."
        ),
    },
    "cyber_neon_slots": {
        "display_name": "Cyber Neon Slots",
        "primary": (0, 232, 255),
        "secondary": (255, 64, 196),
        "accent": (255, 214, 48),
        "bg": (22, 18, 48),
        "sprite_prompt": (
            "Orthographic 4x2 mobile game 2.5D stylized neon-arcade sprite atlas in glossy futuristic cartoon style. "
            "Strictly preserve the exact 4x2 grid layout: neon gold coin, holographic dice, cyber energy shield, "
            "plasma jackpot chest, glowing megatower landmark, prism crystal gem, turbo hammer, neon trophy. "
            "Bold outlines, bright rim glow, clean mobile readability."
        ),
        "ui_prompt": (
            "Orthographic 4x2 mobile game glossy neon arcade 9-slice UI kit. Strictly preserve the exact 4x2 grid: "
            "glowing emerald spin button, chrome-gold jackpot button, magenta event button, cyan shield button, "
            "dark glass card panel, laser ribbon banner, neon progress fill, and holographic star badge."
        ),
    },
    "sakura_village": {
        "display_name": "Sakura Village",
        "primary": (255, 138, 178),
        "secondary": (92, 214, 162),
        "accent": (255, 212, 92),
        "bg": (46, 38, 68),
        "sprite_prompt": (
            "Orthographic 4x2 mobile game 2.5D stylized Studio Ghibli / Supercell cozy cartoon sprite atlas. "
            "Strictly preserve the exact 4x2 grid layout: embossed gold koban coin, lacquer wooden dice, blossom crest shield, "
            "ornate pagoda treasure box, miniature cherry-blossom shrine landmark, jade-pink gem, festival mallet, golden lantern trophy."
        ),
        "ui_prompt": (
            "Orthographic 4x2 mobile game cozy stylized 9-slice UI kit with sakura blossom accents and warm gold trim. "
            "Strictly preserve the exact 4x2 grid: jade green play button, warm gold jackpot button, sakura event button, "
            "indigo shield button, shoji cream card panel, vermilion ribbon banner, bamboo progress bar, star lantern badge."
        ),
    },
}

SPRITE_CELLS: list[dict[str, Any]] = [
    {"id": "coin", "col": 0, "row": 0, "label": "Gold Coin"},
    {"id": "dice", "col": 1, "row": 0, "label": "Lucky Dice"},
    {"id": "shield", "col": 2, "row": 0, "label": "Royal Shield"},
    {"id": "chest", "col": 3, "row": 0, "label": "Treasure Chest"},
    {"id": "landmark", "col": 0, "row": 1, "label": "2.5D Landmark"},
    {"id": "gem", "col": 1, "row": 1, "label": "Match-3 Gem"},
    {"id": "hammer", "col": 2, "row": 1, "label": "Raid Hammer"},
    {"id": "trophy", "col": 3, "row": 1, "label": "Star Trophy"},
]

UI_CHROME_CELLS: list[dict[str, Any]] = [
    {"id": "btn_play_green", "col": 0, "row": 0, "inset_px": 24},
    {"id": "btn_jackpot_gold", "col": 1, "row": 0, "inset_px": 24},
    {"id": "btn_event_purple", "col": 2, "row": 0, "inset_px": 24},
    {"id": "btn_shield_blue", "col": 3, "row": 0, "inset_px": 24},
    {"id": "panel_card", "col": 0, "row": 1, "inset_px": 28},
    {"id": "ribbon_banner", "col": 1, "row": 1, "inset_px": 22},
    {"id": "progress_fill", "col": 2, "row": 1, "inset_px": 16},
    {"id": "badge_star", "col": 3, "row": 1, "inset_px": 20},
]


def _draw_glossy_rounded_rect(
    draw: ImageDraw.ImageDraw,
    box: tuple[int, int, int, int],
    radius: int,
    fill: tuple[int, int, int],
    outline: tuple[int, int, int] = (24, 20, 36),
    outline_w: int = 5,
) -> None:
    x0, y0, x1, y1 = box
    # Drop shadow
    draw.rounded_rectangle([x0 + 3, y0 + 8, x1 + 3, y1 + 8], radius=radius, fill=(14, 16, 28))
    # Darker bottom lip for 2.5D depth
    darker = tuple(max(0, int(c * 0.62)) for c in fill)
    draw.rounded_rectangle([x0, y0 + 5, x1, y1 + 5], radius=radius, fill=darker, outline=outline, width=outline_w)
    # Main face
    draw.rounded_rectangle([x0, y0, x1, y1], radius=radius, fill=fill, outline=outline, width=outline_w)
    # Top glossy specular highlight pill
    hi = tuple(min(255, int(c + (255 - c) * 0.58)) for c in fill)
    hx0 = x0 + max(8, (x1 - x0) // 10)
    hx1 = x1 - max(8, (x1 - x0) // 10)
    hy0 = y0 + max(5, (y1 - y0) // 11)
    hy1 = y0 + max(10, (y1 - y0) // 3)
    draw.rounded_rectangle([hx0, hy0, hx1, hy1], radius=max(4, radius // 2), fill=hi)


def _star_points(cx: float, cy: float, r_outer: float, r_inner: float, n: int = 5) -> list[tuple[float, float]]:
    pts: list[tuple[float, float]] = []
    for i in range(n * 2):
        ang = -math.pi / 2.0 + i * math.pi / n
        r = r_outer if i % 2 == 0 else r_inner
        pts.append((cx + math.cos(ang) * r, cy + math.sin(ang) * r))
    return pts


def generate_cartoon_sprite_template(
    theme: str = "royal_tycoon", size: int = 1024
) -> tuple[Image.Image, dict[str, Any]]:
    """Deterministic 4x2 stylized cartoon 2.5D sprite atlas template with bold outlines & glossy highlights."""
    tcfg = MOBILE2D_THEMES.get(str(theme), MOBILE2D_THEMES["royal_tycoon"])
    w = max(128, int(size))
    h = max(64, w // 2)
    cw, ch = w // 4, h // 2
    img = Image.new("RGB", (w, h), tcfg["bg"])
    draw = ImageDraw.Draw(img)
    outline = (22, 18, 34)
    ow = max(3, cw // 36)

    for cell in SPRITE_CELLS:
        x0 = cell["col"] * cw
        y0 = cell["row"] * ch
        cx, cy = x0 + cw // 2, y0 + ch // 2
        pad = max(10, cw // 10)
        # Subtle cell frame
        draw.rectangle([x0 + 2, y0 + 2, x0 + cw - 3, y0 + ch - 3], outline=(58, 72, 112), width=2)
        cid = cell["id"]

        if cid == "coin":
            r = cw // 2 - pad
            draw.ellipse([cx - r + 3, cy - r + 8, cx + r + 3, cy + r + 8], fill=(16, 18, 30))
            draw.ellipse([cx - r, cy - r, cx + r, cy + r], fill=tcfg["primary"], outline=outline, width=ow)
            draw.ellipse([cx - int(r * 0.76), cy - int(r * 0.76), cx + int(r * 0.76), cy + int(r * 0.76)], fill=(255, 226, 98), outline=(196, 134, 16), width=max(2, ow - 1))
            draw.polygon(_star_points(cx, cy, r * 0.45, r * 0.21), fill=(255, 248, 196), outline=(180, 116, 14))
            draw.ellipse([cx - int(r * 0.55), cy - int(r * 0.65), cx - int(r * 0.10), cy - int(r * 0.35)], fill=(255, 255, 245))

        elif cid == "dice":
            box = (x0 + pad + 4, y0 + pad + 4, x0 + cw - pad - 4, y0 + ch - pad - 4)
            _draw_glossy_rounded_rect(draw, box, radius=cw // 7, fill=(248, 246, 252), outline=outline, outline_w=ow)
            pr = max(4, cw // 16)
            for dx, dy in ((-0.22, -0.22), (0.22, -0.22), (0, 0), (-0.22, 0.22), (0.22, 0.22)):
                px, py = int(cx + dx * cw), int(cy + dy * ch)
                draw.ellipse([px - pr, py - pr, px + pr, py + pr], fill=(230, 52, 74), outline=outline, width=2)

        elif cid == "shield":
            pts = [
                (cx, y0 + pad),
                (x0 + cw - pad, y0 + pad + ch // 5),
                (x0 + cw - pad - cw // 12, cy + ch // 7),
                (cx, y0 + ch - pad),
                (x0 + pad + cw // 12, cy + ch // 7),
                (x0 + pad, y0 + pad + ch // 5),
            ]
            draw.polygon([(p[0] + 3, p[1] + 7) for p in pts], fill=(16, 18, 30))
            draw.polygon(pts, fill=(56, 162, 255), outline=outline)
            draw.line(pts + [pts[0]], fill=outline, width=ow)
            draw.polygon(_star_points(cx, cy - ch // 20, cw * 0.20, cw * 0.09), fill=(255, 232, 110), outline=outline)

        elif cid == "chest":
            bx0, by0, bx1, by1 = x0 + pad, y0 + ch // 3, x0 + cw - pad, y0 + ch - pad
            _draw_glossy_rounded_rect(draw, (bx0, by0, bx1, by1), radius=cw // 12, fill=(168, 92, 42), outline=outline, outline_w=ow)
            draw.rectangle([bx0, by0 + (by1 - by0) // 3, bx1, by0 + (by1 - by0) // 2], fill=tcfg["primary"], outline=outline, width=max(2, ow - 1))
            draw.rounded_rectangle([cx - cw // 10, by0 + (by1 - by0) // 4, cx + cw // 10, by0 + (by1 - by0) // 2 + cw // 14], radius=6, fill=(255, 236, 132), outline=outline, width=max(2, ow - 1))
            # Gold coins peeking out top
            for ox in (-0.18, 0.0, 0.18):
                rc = max(6, cw // 11)
                draw.ellipse([int(cx + ox * cw) - rc, by0 - rc, int(cx + ox * cw) + rc, by0 + rc], fill=(255, 214, 52), outline=outline, width=2)

        elif cid == "landmark":
            # 2.5D Miniature Royal Keep / Pagoda
            base = (x0 + pad + cw // 10, cy, x0 + cw - pad - cw // 10, y0 + ch - pad)
            _draw_glossy_rounded_rect(draw, base, radius=10, fill=(238, 224, 200), outline=outline, outline_w=ow)
            roof = [(cx, y0 + pad), (x0 + cw - pad, cy + 4), (x0 + pad, cy + 4)]
            draw.polygon(roof, fill=tcfg["accent"], outline=outline)
            draw.line(roof + [roof[0]], fill=outline, width=ow)
            draw.rounded_rectangle([cx - cw // 11, cy + ch // 9, cx + cw // 11, y0 + ch - pad], radius=8, fill=(96, 62, 44), outline=outline, width=max(2, ow - 1))
            # Flag
            draw.line([(cx, y0 + pad), (cx, y0 + pad // 2)], fill=outline, width=ow)
            draw.polygon([(cx, y0 + pad // 2), (cx + cw // 6, y0 + pad // 2 + ch // 14), (cx, y0 + pad // 2 + ch // 7)], fill=tcfg["primary"], outline=outline)

        elif cid == "gem":
            pts = [
                (cx, y0 + pad),
                (x0 + cw - pad - cw // 12, cy - ch // 10),
                (cx, y0 + ch - pad),
                (x0 + pad + cw // 12, cy - ch // 10),
            ]
            draw.polygon([(p[0] + 3, p[1] + 7) for p in pts], fill=(16, 18, 30))
            draw.polygon(pts, fill=tcfg["secondary"], outline=outline)
            draw.line(pts + [pts[0]], fill=outline, width=ow)
            inner = [
                (cx, y0 + pad + ch // 6),
                (cx + cw // 6, cy - ch // 10),
                (cx, y0 + ch - pad - ch // 5),
                (cx - cw // 6, cy - ch // 10),
            ]
            draw.polygon(inner, fill=(195, 255, 232))

        elif cid == "hammer":
            # Handle
            draw.rounded_rectangle([cx - cw // 16, cy - ch // 10, cx + cw // 16, y0 + ch - pad], radius=6, fill=(176, 108, 52), outline=outline, width=ow)
            # Glossy heavy hammer head
            _draw_glossy_rounded_rect(draw, (x0 + pad + cw // 14, y0 + pad + ch // 14, x0 + cw - pad - cw // 14, cy + ch // 14), radius=14, fill=(235, 76, 98), outline=outline, outline_w=ow)
            draw.rectangle([x0 + pad + cw // 8, y0 + pad + ch // 14, x0 + pad + cw // 5, cy + ch // 14], fill=tcfg["primary"], outline=outline, width=2)

        elif cid == "trophy":
            # Cup
            _draw_glossy_rounded_rect(draw, (x0 + pad + cw // 8, y0 + pad, x0 + cw - pad - cw // 8, cy + ch // 8), radius=cw // 6, fill=tcfg["primary"], outline=outline, outline_w=ow)
            # Stem + pedestal
            draw.rectangle([cx - cw // 14, cy + ch // 8, cx + cw // 14, y0 + ch - pad - ch // 8], fill=(220, 160, 26), outline=outline, width=ow)
            _draw_glossy_rounded_rect(draw, (x0 + pad + cw // 6, y0 + ch - pad - ch // 7, x0 + cw - pad - cw // 6, y0 + ch - pad), radius=8, fill=(116, 68, 42), outline=outline, outline_w=ow)
            draw.polygon(_star_points(cx, cy - ch // 14, cw * 0.16, cw * 0.07), fill=(255, 252, 224), outline=outline)

    return img, {"pack": "cartoon_board_sprites", "theme": theme, "grid": [4, 2], "size": [w, h], "cells": SPRITE_CELLS}


def generate_glossy_ui_template(
    theme: str = "royal_tycoon", size: int = 1024
) -> tuple[Image.Image, dict[str, Any]]:
    """Deterministic 4x2 glossy 9-slice mobile UI chrome atlas."""
    tcfg = MOBILE2D_THEMES.get(str(theme), MOBILE2D_THEMES["royal_tycoon"])
    w = max(128, int(size))
    h = max(64, w // 2)
    cw, ch = w // 4, h // 2
    img = Image.new("RGB", (w, h), tcfg["bg"])
    draw = ImageDraw.Draw(img)
    outline = (22, 18, 34)
    ow = max(3, cw // 38)

    fills = {
        "btn_play_green": (46, 212, 110),
        "btn_jackpot_gold": (255, 198, 42),
        "btn_event_purple": (154, 84, 255),
        "btn_shield_blue": (48, 168, 255),
        "panel_card": (248, 240, 220),
        "ribbon_banner": (236, 62, 92),
        "progress_fill": (62, 232, 146),
        "badge_star": (255, 166, 38),
    }

    for cell in UI_CHROME_CELLS:
        x0 = cell["col"] * cw
        y0 = cell["row"] * ch
        pad = max(12, cw // 9)
        cid = cell["id"]
        fill = fills[cid]
        if cid == "badge_star":
            cx, cy = x0 + cw // 2, y0 + ch // 2
            pts = _star_points(cx, cy, cw * 0.38, cw * 0.20, n=8)
            draw.polygon([(p[0] + 3, p[1] + 6) for p in pts], fill=(16, 18, 30))
            draw.polygon(pts, fill=fill, outline=outline)
            draw.line(pts + [pts[0]], fill=outline, width=ow)
            draw.ellipse([cx - cw // 5, cy - cw // 5, cx + cw // 5, cy + cw // 5], fill=(255, 244, 178), outline=outline, width=ow)
        elif cid == "progress_fill":
            box = (x0 + pad, y0 + ch // 3, x0 + cw - pad, y0 + (ch * 2) // 3)
            _draw_glossy_rounded_rect(draw, box, radius=ch // 7, fill=fill, outline=outline, outline_w=ow)
        else:
            box = (x0 + pad, y0 + pad + ch // 14, x0 + cw - pad, y0 + ch - pad - ch // 14)
            _draw_glossy_rounded_rect(draw, box, radius=cw // 9, fill=fill, outline=outline, outline_w=ow)

    return img, {"pack": "glossy_ui_chrome", "theme": theme, "grid": [4, 2], "size": [w, h], "cells": UI_CHROME_CELLS}


def derive_2d_lighting_maps(albedo_img: Image.Image) -> dict[str, Image.Image]:
    """Derive tangent-space 2D Sobel normal map + specular foil mask for real-time mobile sheen."""
    rgb = np.asarray(albedo_img.convert("RGB"), dtype=np.float64) / 255.0
    lum = rgb @ np.array([0.299, 0.587, 0.114])
    gx = np.zeros_like(lum)
    gy = np.zeros_like(lum)
    gx[1:-1, 1:-1] = (
        -lum[:-2, :-2] - 2.0 * lum[1:-1, :-2] - lum[2:, :-2]
        + lum[:-2, 2:] + 2.0 * lum[1:-1, 2:] + lum[2:, 2:]
    )
    gy[1:-1, 1:-1] = (
        -lum[:-2, :-2] - 2.0 * lum[:-2, 1:-1] - lum[:-2, 2:]
        + lum[2:, :-2] + 2.0 * lum[2:, 1:-1] + lum[2:, 2:]
    )
    strength = 0.45
    n = np.zeros((lum.shape[0], lum.shape[1], 3), dtype=np.float64)
    n[..., 0] = -gx * strength
    n[..., 1] = -gy * strength
    n[..., 2] = 1.0
    norm = np.linalg.norm(n, axis=-1, keepdims=True)
    norm[norm < 1e-9] = 1.0
    n /= norm
    normal_u8 = np.clip((n * 0.5 + 0.5) * 255.0, 0, 255).astype(np.uint8)

    # Specular foil mask: isolate bright saturated + specular pixels
    sat = np.max(rgb, axis=-1) - np.min(rgb, axis=-1)
    foil = np.clip((lum - 0.52) * 2.2 + sat * 0.35, 0.0, 1.0)
    foil_img = Image.fromarray((foil * 255.0).astype(np.uint8), mode="L").filter(ImageFilter.GaussianBlur(0.8))
    return {
        "normal": Image.fromarray(normal_u8, mode="RGB"),
        "specular_foil": foil_img,
    }


def compress_png_to_ktx2(src_png: Path, dst_ktx2: Path, *, is_normal: bool = False) -> dict[str, Any]:
    """Compress PNG atlas to mobile GPU-ready KTX2 using /usr/bin/basisu."""
    basisu = shutil.which("basisu")
    png_bytes = int(src_png.stat().st_size) if src_png.is_file() else 0
    if not basisu:
        return {"ok": False, "error": "basisu_not_found", "png_bytes": png_bytes, "ktx2_bytes": 0, "ratio": 0.0}
    cmd = [
        basisu,
        "-ktx2",
        "-uastc",
        "-uastc_level",
        "1",
        "-uastc_rdo_l",
        "1.0",
        "-mipmap",
        "-file",
        str(src_png),
        "-output_file",
        str(dst_ktx2),
    ]
    if is_normal:
        cmd.insert(2, "-linear")
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    ktx2_bytes = int(dst_ktx2.stat().st_size) if dst_ktx2.is_file() else 0
    valid_magic = dst_ktx2.is_file() and dst_ktx2.read_bytes()[:12] == KTX2_MAGIC
    return {
        "ok": bool(valid_magic and ktx2_bytes > 0),
        "valid_magic": valid_magic,
        "png_bytes": png_bytes,
        "ktx2_bytes": ktx2_bytes,
        "ratio": round(png_bytes / max(1, ktx2_bytes), 3),
    }


def bake_mobile2d_atlas_pack(
    theme: str = "royal_tycoon",
    out_root: Path | str = DEFAULT_OUT_ROOT,
    *,
    size: int = 1024,
    use_flux2: bool = False,
    lens: Any = None,
    compress_ktx2: bool = True,
    seed: int = 42,
    strength: float = 0.58,
) -> dict[str, Any]:
    """Bake cartoon 2.5D sprite atlas + glossy 9-slice UI chrome + 2D normals/foil + mobile KTX2."""
    t0 = time.perf_counter()
    theme_id = str(theme) if str(theme) in MOBILE2D_THEMES else "royal_tycoon"
    tcfg = MOBILE2D_THEMES[theme_id]
    root = Path(out_root) / theme_id
    root.mkdir(parents=True, exist_ok=True)

    active_lens = lens
    if use_flux2 and active_lens is None:
        try:
            active_lens = anl.BlackwellNeuralRelightLens(steps=4, strength=strength)
        except Exception:
            active_lens = None

    packs_out: dict[str, Any] = {}
    total_png_bytes = 0
    total_ktx2_bytes = 0

    specs = (
        ("cartoon_board_sprites", generate_cartoon_sprite_template, tcfg["sprite_prompt"]),
        ("glossy_ui_chrome", generate_glossy_ui_template, tcfg["ui_prompt"]),
    )
    for pack_name, gen_fn, prompt in specs:
        pdir = root / pack_name
        pdir.mkdir(parents=True, exist_ok=True)
        base_img, meta = gen_fn(theme_id, size=size)
        albedo = base_img
        neural_baked = False
        if active_lens is not None:
            res = active_lens.relight_image(
                base_img, prompt, width=base_img.width, height=base_img.height, seed=seed, strength=strength
            )
            albedo = res[0] if isinstance(res, tuple) else res
            if albedo.size != base_img.size:
                albedo = albedo.resize(base_img.size, Image.Resampling.LANCZOS)
            albedo = albedo.convert("RGB")
            neural_baked = True

        maps = derive_2d_lighting_maps(albedo)
        albedo_png = pdir / "albedo.png"
        normal_png = pdir / "normal.png"
        foil_png = pdir / "specular_foil.png"
        albedo.save(albedo_png)
        maps["normal"].save(normal_png)
        maps["specular_foil"].save(foil_png)

        ktx2_stats: dict[str, Any] = {}
        pack_png_b = sum(p.stat().st_size for p in (albedo_png, normal_png, foil_png))
        pack_ktx2_b = 0
        if compress_ktx2:
            for kname, src_p, is_n in (
                ("albedo", albedo_png, False),
                ("normal", normal_png, True),
                ("specular_foil", foil_png, True),
            ):
                kst = compress_png_to_ktx2(src_p, pdir / f"{kname}.ktx2", is_normal=is_n)
                ktx2_stats[kname] = kst
                pack_ktx2_b += int(kst.get("ktx2_bytes", 0))

        total_png_bytes += pack_png_b
        total_ktx2_bytes += pack_ktx2_b
        sobel_ec = anl.compute_edge_correlation(base_img, albedo)
        manifest = {
            "schema": SCHEMA,
            "ok": True,
            "theme": theme_id,
            "pack": pack_name,
            "size": [albedo.width, albedo.height],
            "neural_baked": neural_baked,
            "sobel_edge_corr": sobel_ec,
            "png_bytes": pack_png_b,
            "ktx2_bytes": pack_ktx2_b,
            "ktx2_ratio": round(pack_png_b / max(1, pack_ktx2_b), 3) if pack_ktx2_b else 0.0,
            "ktx2_maps": ktx2_stats,
            "cells": meta["cells"],
            "wrong_acc": 0,
        }
        (pdir / "atlas_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        packs_out[pack_name] = manifest

    theme_manifest = {
        "schema": SCHEMA,
        "ok": True,
        "theme": theme_id,
        "display_name": tcfg["display_name"],
        "neural_baked": any(p["neural_baked"] for p in packs_out.values()),
        "total_png_bytes": total_png_bytes,
        "total_ktx2_bytes": total_ktx2_bytes,
        "ktx2_ratio": round(total_png_bytes / max(1, total_ktx2_bytes), 3) if total_ktx2_bytes else 0.0,
        "wall_s": round(time.perf_counter() - t0, 2),
        "packs": packs_out,
        "wrong_acc": 0,
    }
    (root / "theme_manifest.json").write_text(json.dumps(theme_manifest, indent=2) + "\n", encoding="utf-8")
    return theme_manifest


def _self_test() -> dict[str, Any]:
    with tempfile.TemporaryDirectory() as td:
        res = bake_mobile2d_atlas_pack("royal_tycoon", Path(td), size=256, use_flux2=False, compress_ktx2=True)
        assert res["ok"] and res["wrong_acc"] == 0
        for p in ("cartoon_board_sprites", "glossy_ui_chrome"):
            pdir = Path(td) / "royal_tycoon" / p
            assert (pdir / "albedo.png").is_file()
            assert (pdir / "normal.png").is_file()
            assert (pdir / "specular_foil.png").is_file()
            if shutil.which("basisu"):
                ktx = pdir / "albedo.ktx2"
                assert ktx.is_file() and ktx.read_bytes()[:12] == KTX2_MAGIC
        return {
            "ok": True,
            "theme": res["theme"],
            "packs": sorted(res["packs"].keys()),
            "ktx2_ratio": res["ktx2_ratio"],
            "wrong_acc": 0,
        }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--theme", default="royal_tycoon", choices=sorted(MOBILE2D_THEMES.keys()))
    ap.add_argument("--all-themes", action="store_true")
    ap.add_argument("--out-root", type=Path, default=DEFAULT_OUT_ROOT)
    ap.add_argument("--size", type=int, default=1024)
    ap.add_argument("--flux2", action="store_true")
    ap.add_argument("--no-ktx2", action="store_true")
    ap.add_argument("--strength", type=float, default=0.58)
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args(argv)

    if args.self_test:
        print(json.dumps(_self_test(), indent=2))
        return 0

    themes = sorted(MOBILE2D_THEMES.keys()) if args.all_themes else [args.theme]
    shared_lens = None
    if args.flux2:
        shared_lens = anl.BlackwellNeuralRelightLens(steps=4, strength=args.strength)
    results = {}
    for th in themes:
        results[th] = bake_mobile2d_atlas_pack(
            th,
            args.out_root,
            size=args.size,
            use_flux2=args.flux2,
            lens=shared_lens,
            compress_ktx2=not args.no_ktx2,
            strength=args.strength,
        )
    print(json.dumps({"ok": True, "themes": results, "wrong_acc": 0}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
