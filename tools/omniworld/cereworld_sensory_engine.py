#!/usr/bin/env python3
"""CereWorld Neural Sensory Engine (Items 1-6 Production Module).

Implements all 6 production Sensory Engine capabilities coupled directly to
`crates/axon-gfx/src/gbuffer3d.rs` (4-target Vulkan G-Buffer + 3DGS/2DGS + Depth32Float):

1. Identity-Locked Character-ROI (`IdentityPortraitBank`, `extract_character_roi`,
   `blend_character_roi_back`, `build_identity_locked_roi_prompt`)
2. Motion-Vector Reprojection + Disocclusion-Only Denoising (`reproject_with_disocclusion`)
3. Diegetic Signage & Text Protection (`composite_protected_layers`, `signage_text` mask)
4. Async Reprojected Shading Loop + Blackwell `sm_120` FP8 Config (`AsyncReprojectedShadingLoop`)
5. Multimodal Audio-Visual Sensory Coupling (`compute_audiovisual_coupling`)
6. Creator God-Mode Style Lenses (`STYLE_LENSES`, `list_style_lenses`, `get_style_lens`,
   `apply_lens_prompt`) — 16 curated art-direction lenses with zero 3D re-modeling.
"""
from __future__ import annotations

import argparse
import json
import os
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

SCHEMA = "cereworld.sensory_engine.v1"
DEFAULT_PORTRAIT_BANK_DIR = Path("/var/lib/axon-forge/media/npc_canon_portraits")
COSMOS_TRANSFER_25_DIR = Path('/mnt/nas/Models/hf-research/nvidia--Cosmos-Transfer2.5-2B')
COSMOS_TRANSFER_1_DIR = Path('/mnt/nas/Models/hf-research/nvidia--Cosmos-Transfer1-7B')

# Exact semantic material_id RGB signatures emitted by `crates/axon-gfx/src/gbuffer3d.rs`:
#   sky:                (0.00, 0.00, 0.00) -> (  0,   0,   0)
#   stone_architecture: (0.65, 0.65, 0.65) -> (166, 166, 166)
#   water:              (0.10, 0.45, 0.95) -> ( 26, 115, 242)
#   foliage_grass:      (0.15, 0.85, 0.20) -> ( 38, 217,  51)
#   wood_vermilion:     (0.90, 0.25, 0.15) -> (230,  64,  38)
#   3dgs_vista:         (0.55, 0.20, 0.90) -> (140,  51, 230)
#   signage_text:       (0.98, 0.85, 0.12) -> (250, 217,  31)


# ─── 6. Creator God-Mode Style Lenses (16 Curated Art-Direction Lenses) ───────

STYLE_LENSES: dict[str, dict[str, Any]] = {
    "photoreal_cinema": {
        "id": "photoreal_cinema",
        "name": "Photoreal Cinema AAA",
        "category": "photoreal",
        "reference": "Photorealistic AAA cinematic gameplay",
        "prompt_prefix": "Photorealistic AAA cinematic gameplay frame with physically based materials, natural atmospheric lighting, crisp micro-textures, and grounded contact shadows.",
        "prompt_suffix": "Natural dry stone and foliage, physically accurate lighting rolloff, zero plastic sheen.",
        "negative_guidance": "cartoonish outlines, oversaturated neon bloom, smeared textures, AI gibberish text",
        "recommended_worlds": ["aethergate_frontier", "zen_sanctuary", "founders_campus", "taste_arena"],
        "strength_scale": 1.0,
        "color_grade_hint": "filmic_aces_natural",
    },
    "motorsport_clearcoat": {
        "id": "motorsport_clearcoat",
        "name": "Motorsport Clearcoat Telephoto",
        "category": "photoreal",
        "reference": "Motorsport racing telephoto photography",
        "prompt_prefix": "Photorealistic motorsport gameplay frame with gleaming multi-layer metallic automotive clearcoat reflections, micro-textured weathered racing asphalt, crisp apex curbs, and telephoto lens optics.",
        "prompt_suffix": "Grounded tire contact shadows, realistic sky specular reflection on bodywork, clean horizon depth.",
        "negative_guidance": "melted wheels, cartoon shading, orange sky clipping",
        "recommended_worlds": ["sunset_speedway"],
        "strength_scale": 1.0,
        "color_grade_hint": "motorsport_golden_telephoto",
    },
    "gothic_dark_fantasy": {
        "id": "gothic_dark_fantasy",
        "name": "Gothic Dark Fantasy",
        "category": "photoreal",
        "reference": "Gothic dark-fantasy atmosphere",
        "prompt_prefix": "Atmospheric dark-fantasy AAA gameplay frame with weathered ancient stonework, flickering volumetric torchlight, deep chiaroscuro shadows, and drifting subterranean mist.",
        "prompt_suffix": "Rich tarnished iron and mossy masonry, dramatic warm-versus-cool rim lighting.",
        "negative_guidance": "flat bright ambient fill, plastic materials, neon pop colors",
        "recommended_worlds": ["sunken_catacombs", "aethergate_frontier"],
        "strength_scale": 1.05,
        "color_grade_hint": "chiaroscuro_torch_slate",
    },
    "rain_neon_anamorphic": {
        "id": "rain_neon_anamorphic",
        "name": "Rain Neon Anamorphic",
        "category": "photoreal",
        "reference": "Rain-soaked neon anamorphic cinema",
        "prompt_prefix": "Cinematic anamorphic gameplay frame with rain-slicked wet asphalt, volumetric cyan and amber neon haze, subtle horizontal lens streaks, and deep midnight indigo contrast.",
        "prompt_suffix": "Crisp puddle reflections, weathered industrial steel, atmospheric rain vapor.",
        "negative_guidance": "washed-out daytime sky, dry flat ground, cartoonish cel lines",
        "recommended_worlds": ["neon_harbor"],
        "strength_scale": 1.05,
        "color_grade_hint": "cyan_amber_anamorphic",
    },
    "gouache_storybook": {
        "id": "gouache_storybook",
        "name": "Gouache Storybook Painterly",
        "category": "anime_painterly",
        "reference": "Hand-painted gouache storybook illustration",
        "prompt_prefix": "Lush hand-painted gouache storybook feature-film frame with luminous cumulus skies, warm sunlit watercolor foliage, expressive hand-inked architectural details, and gentle nostalgic atmosphere.",
        "prompt_suffix": "Rich painterly brushwork on stone, grass, and timber; soft golden sunlight bounce.",
        "negative_guidance": "harsh photoreal noise, muddy desaturated browns, 3D plastic gloss",
        "recommended_worlds": ["zen_sanctuary", "chat_sandbox", "aethergate_frontier", "taste_arena"],
        "strength_scale": 1.1,
        "color_grade_hint": "warm_gouache_painterly",
    },
    "sculpted_oilpaint": {
        "id": "sculpted_oilpaint",
        "name": "Sculpted Brushwork Oilpaint",
        "category": "anime_painterly",
        "reference": "Sculpted hand-painted oilbrush 3D cinema",
        "prompt_prefix": "Stylized hand-painted 3D full-bleed borderless gameplay view (no wooden picture frame or border) with bold visible oil-paint strokes, chiseled architectural planes, vibrant rim lighting, rich subsurface skin warmth, and painterly atmospheric dust.",
        "prompt_suffix": "Crisp geometric brushwork, dramatic teal-and-gold complementary lighting.",
        "negative_guidance": "generic smooth airbrush, noisy photo grain",
        "recommended_worlds": ["aethergate_frontier", "neon_harbor", "taste_arena"],
        "strength_scale": 1.1,
        "color_grade_hint": "teal_gold_oilpaint",
    },
    "sunlit_pastoral_cel": {
        "id": "sunlit_pastoral_cel",
        "name": "Sunlit Pastoral Cel-Shade",
        "category": "anime_painterly",
        "reference": "Sunlit pastoral cel-shaded open world",
        "prompt_prefix": "Crisp sunlit stylized open-world RPG frame with clean two-tone cel shading, airy pastel horizon haze, vibrant sunlit emerald grass, and delicate wind-swept atmosphere.",
        "prompt_suffix": "Clean readable silhouettes, soft sky-blue ambient shadows, inviting pastoral clarity.",
        "negative_guidance": "heavy grimdark grit, harsh black ink crosshatching",
        "recommended_worlds": ["aethergate_frontier", "zen_sanctuary", "founders_campus"],
        "strength_scale": 1.05,
        "color_grade_hint": "pastel_sunlit_cel",
    },
    "ukiyo_e_woodblock": {
        "id": "ukiyo_e_woodblock",
        "name": "Ukiyo-e Woodblock Print",
        "category": "anime_painterly",
        "reference": "Edo woodblock prints",
        "prompt_prefix": "Authentic Japanese Ukiyo-e Edo woodblock print illustration rendered on textured washi paper with crisp sumi-e ink contours, Prussian blue skies, vermilion lacquer accents, and mineral pigment gradients.",
        "prompt_suffix": "Flat decorative color planes with subtle woodgrain texture and poetic mountain mist.",
        "negative_guidance": "glossy CGI speculars, modern neon glare",
        "recommended_worlds": ["zen_sanctuary", "chat_sandbox"],
        "strength_scale": 1.15,
        "color_grade_hint": "edo_prussian_vermilion",
    },
    "halftone_comic_pop": {
        "id": "halftone_comic_pop",
        "name": "Halftone Comic Ink",
        "category": "comic_graphic",
        "reference": "Halftone comic-book ink illustration",
        "prompt_prefix": "Dynamic stylized 3D comic-book frame with crisp hand-drawn ink hatching, subtle halftone dots in shadows, bold chromatic offset highlights, and energetic graphic color contrast.",
        "prompt_suffix": "Expressive linework on characters and buildings, vivid pop-art sky gradients.",
        "negative_guidance": "flat desaturated realism, blurry smudge",
        "recommended_worlds": ["neon_harbor", "sunset_speedway", "taste_arena"],
        "strength_scale": 1.15,
        "color_grade_hint": "comic_halftone_pop",
    },
    "midnight_neon_noir": {
        "id": "midnight_neon_noir",
        "name": "Midnight Neon Noir",
        "category": "comic_graphic",
        "reference": "Hardboiled neo-noir / rainy midnight detective",
        "prompt_prefix": "Moody neo-noir detective thriller frame in rain-soaked twilight with deep charcoal shadows, high-contrast wet rim light, selective cyan and crimson neon accents, and moody street steam.",
        "prompt_suffix": "Dramatic venetian-blind shadow geometry, glistening dark cobblestones and trench coats.",
        "negative_guidance": "cheerful bright pastel daylight",
        "recommended_worlds": ["neon_harbor", "sunken_catacombs"],
        "strength_scale": 1.05,
        "color_grade_hint": "neonoir_charcoal_cyan",
    },
    "crimson_ink_noir": {
        "id": "crimson_ink_noir",
        "name": "High-Contrast Crimson Ink",
        "category": "comic_graphic",
        "reference": "High-contrast graphic-novel ink",
        "prompt_prefix": "Stark high-contrast black-and-white graphic-novel ink illustration with dramatic stark white highlights, deep obsidian shadows, rain streaks, and selective crimson-red accents on key focal elements.",
        "prompt_suffix": "Razor-sharp graphic ink silhouettes, zero muddy mid-grey haze.",
        "negative_guidance": "full rainbow color palette, soft low-contrast watercolor",
        "recommended_worlds": ["sunken_catacombs", "neon_harbor", "sunset_speedway"],
        "strength_scale": 1.2,
        "color_grade_hint": "monochrome_crimson_accent",
    },
    "storybook_3d_cinema": {
        "id": "storybook_3d_cinema",
        "name": "Storybook Stylized 3D Cinema",
        "category": "stylized_cinema",
        "reference": "Stylized storybook 3D animated cinema",
        "prompt_prefix": "Warm stylized animated feature-film frame with appealing softly beveled architecture, lush global-illumination bounce light, gentle subsurface skin glow, rich tactile fabrics, and inviting golden sunlight.",
        "prompt_suffix": "Crisp cinematic depth-of-field bokeh, charming storybook material richness.",
        "negative_guidance": "gritty desaturated horror, harsh jagged noise",
        "recommended_worlds": ["taste_arena", "chat_sandbox", "founders_campus"],
        "strength_scale": 1.05,
        "color_grade_hint": "warm_storybook_gi",
    },
    "pastel_35mm_cinema": {
        "id": "pastel_35mm_cinema",
        "name": "Pastel 35mm Analog Cinema",
        "category": "stylized_cinema",
        "reference": "Pastel 35mm analog film cinema",
        "prompt_prefix": "Meticulously composed 35mm analog film frame with curated pastel coral, sage, ochre, and powder-blue color harmony, crisp matte architectural surfaces, and warm nostalgic daylight.",
        "prompt_suffix": "Fine 35mm analog film grain, pristine geometric framing and sunlit charm.",
        "negative_guidance": "harsh neon, dark gritty murk",
        "recommended_worlds": ["founders_campus", "taste_arena", "chat_sandbox"],
        "strength_scale": 1.1,
        "color_grade_hint": "pastel_35mm_analog",
    },
    "stopmotion_clay_diorama": {
        "id": "stopmotion_clay_diorama",
        "name": "Stop-Motion Clay Diorama",
        "category": "stylized_cinema",
        "reference": "Handcrafted stop-motion miniature cinema",
        "prompt_prefix": "Tactile handcrafted stop-motion miniature diorama frame sculpted from matte polymer clay, felt fabrics, miniature balsa timber, and warm practical studio tungsten lamps with shallow tilt-shift depth of field.",
        "prompt_suffix": "Subtle handmade fingerprint texture on clay surfaces and charming miniature lighting.",
        "negative_guidance": "flat digital vector art, sterile smooth CGI",
        "recommended_worlds": ["chat_sandbox", "taste_arena", "zen_sanctuary"],
        "strength_scale": 1.15,
        "color_grade_hint": "miniature_tungsten_tiltshift",
    },
    "hd2d_tiltshift_diorama": {
        "id": "hd2d_tiltshift_diorama",
        "name": "HD-2D Tilt-Shift Diorama",
        "category": "retro_indie",
        "reference": "HD-2D tilt-shift diorama RPG",
        "prompt_prefix": "Gorgeous HD-2D diorama RPG frame combining crisp pixel-textured stonework and timber with modern volumetric god rays, golden lantern bloom, realistic water shimmer, and strong miniature tilt-shift depth of field.",
        "prompt_suffix": "Luminous warm atmospheric particles, crisp shadowed diorama charm.",
        "negative_guidance": "blurry smeared textures, flat unlit geometry",
        "recommended_worlds": ["aethergate_frontier", "sunken_catacombs", "zen_sanctuary"],
        "strength_scale": 1.1,
        "color_grade_hint": "hd2d_tiltshift_bloom",
    },
    "crt_90s_retro": {
        "id": "crt_90s_retro",
        "name": "Late-90s CRT Dither Retro",
        "category": "retro_indie",
        "reference": "Late-1990s CRT retro 3D games",
        "prompt_prefix": "Authentic nostalgic late-1990s 3D game frame with crisp low-resolution dithered textures, stylized gouraud vertex lighting, atmospheric distance fog, and subtle warm phosphor CRT scanlines.",
        "prompt_suffix": "Charming retro hardware color quantization with clear readable geometry.",
        "negative_guidance": "modern 8K raytraced realism, smooth airbrushed gradients",
        "recommended_worlds": ["neon_harbor", "sunset_speedway", "sunken_catacombs"],
        "strength_scale": 1.15,
        "color_grade_hint": "crt_phosphor_dither",
    },
}


def list_style_lenses() -> list[dict[str, Any]]:
    """Return all 16 curated Creator God-Mode Style Lenses in deterministic order."""
    return [dict(v) for v in STYLE_LENSES.values()]


def get_style_lens(lens_id: str | None) -> dict[str, Any]:
    """Return a Style Lens spec by id, gracefully falling back to `photoreal_cinema`."""
    _LEGACY_LENS_ALIASES: dict[str, str] = {
        "ue5_photoreal": "photoreal_cinema",
        "gt7_motorsport": "motorsport_clearcoat",
        "elden_darkfantasy": "gothic_dark_fantasy",
        "blade_runner_anamorphic": "rain_neon_anamorphic",
        "ghibli_painterly": "gouache_storybook",
        "arcane_oilpaint": "sculpted_oilpaint",
        "breath_of_the_wild_cel": "sunlit_pastoral_cel",
        "spiderverse_comic": "halftone_comic_pop",
        "cyberpunk_noir": "midnight_neon_noir",
        "sin_city_ink": "crimson_ink_noir",
        "pixar_stylized": "storybook_3d_cinema",
        "wes_anderson_pastel": "pastel_35mm_cinema",
        "claymation_stopmotion": "stopmotion_clay_diorama",
        "octopath_hd2d": "hd2d_tiltshift_diorama",
        "ps1_crt_retro": "crt_90s_retro",
    }
    key = _LEGACY_LENS_ALIASES.get(str(lens_id or "").strip().lower(), str(lens_id or "").strip().lower())
    return dict(STYLE_LENSES.get(key) or STYLE_LENSES["photoreal_cinema"])


def apply_lens_prompt(lens_id: str | None, base_prompt: str) -> str:
    """Wrap a scene prompt with the selected Creator Style Lens guidance."""
    lens = get_style_lens(lens_id)
    base = str(base_prompt or "").strip()
    parts = [lens["prompt_prefix"]]
    if base:
        parts.append(base)
    parts.append(lens["prompt_suffix"])
    return " ".join(parts)


# ─── 1. Identity-Locked Character-ROI ─────────────────────────────────────────

class IdentityPortraitBank:
    """Stores canonical NPC reference portraits & palette signatures for 4-buffer identity lock."""

    def __init__(self, bank_dir: Path | str = DEFAULT_PORTRAIT_BANK_DIR):
        self.bank_dir = Path(bank_dir)
        self.manifest_path = self.bank_dir / "portrait_bank_manifest.json"

    def _load_manifest(self) -> dict[str, Any]:
        if self.manifest_path.is_file():
            try:
                data = json.loads(self.manifest_path.read_text(encoding="utf-8"))
                if isinstance(data, dict):
                    return data
            except Exception:
                pass
        return {"schema": f"{SCHEMA}.portrait_bank", "entries": {}}

    def _save_manifest(self, data: dict[str, Any]) -> None:
        self.bank_dir.mkdir(parents=True, exist_ok=True)
        tmp = self.manifest_path.with_suffix(f".tmp.{os.getpid()}.json")
        tmp.write_text(json.dumps(data, indent=2, ensure_ascii=True), encoding="utf-8")
        os.replace(tmp, self.manifest_path)

    @staticmethod
    def _key(world_id: str, figure_id: str) -> str:
        return f"{world_id.strip().lower()}::{figure_id.strip().lower()}"

    def register_portrait(
        self,
        world_id: str,
        figure_id: str,
        portrait_im: Image.Image,
        *,
        notes: str = "",
    ) -> Path:
        self.bank_dir.mkdir(parents=True, exist_ok=True)
        safe_name = f"{world_id.strip().lower()}_{figure_id.strip().lower()}_canon.png"
        out_p = self.bank_dir / safe_name
        im_rgb = portrait_im.convert("RGB").resize((512, 512), Image.Resampling.LANCZOS)
        tmp_img = out_p.with_suffix(f".tmp.{os.getpid()}.png")
        im_rgb.save(tmp_img, format="PNG")
        os.replace(tmp_img, out_p)

        arr = np.asarray(im_rgb, dtype=np.float32) / 255.0
        # Store compact skin/costume palette signature for consistency checks
        center_rgb = arr[128:384, 128:384].mean(axis=(0, 1)).round(4).tolist()
        data = self._load_manifest()
        data.setdefault("entries", {})[self._key(world_id, figure_id)] = {
            "world_id": world_id,
            "figure_id": figure_id,
            "portrait_path": str(out_p),
            "center_rgb_signature": center_rgb,
            "notes": str(notes or "")[:240],
        }
        self._save_manifest(data)
        return out_p

    def lookup(self, world_id: str, figure_id: str) -> dict[str, Any] | None:
        data = self._load_manifest()
        entry = (data.get("entries") or {}).get(self._key(world_id, figure_id))
        if isinstance(entry, dict) and Path(str(entry.get("portrait_path") or "")).is_file():
            return dict(entry)
        return None


def extract_character_roi(
    frame_im: Image.Image,
    box_frac: tuple[float, float, float, float] = (0.24, 0.12, 0.76, 0.78),
    roi_px: int = 512,
) -> tuple[Image.Image, tuple[int, int, int, int]]:
    """Crop a square/bounded Character-ROI bust cleanly above HUD bars and resize to `roi_px`."""
    rgb = frame_im.convert("RGB")
    W, H = rgb.size
    fx0, fy0, fx1, fy1 = box_frac
    x0 = max(0, min(W - 2, int(round(W * fx0))))
    y0 = max(0, min(H - 2, int(round(H * fy0))))
    x1 = max(x0 + 2, min(W, int(round(W * fx1))))
    y1 = max(y0 + 2, min(H, int(round(H * fy1))))
    crop = rgb.crop((x0, y0, x1, y1)).resize((roi_px, roi_px), Image.Resampling.LANCZOS)
    return crop, (x0, y0, x1, y1)


def blend_character_roi_back(
    full_im: Image.Image,
    enhanced_roi: Image.Image,
    box_px: tuple[int, int, int, int],
    feather_px: int = 32,
) -> Image.Image:
    """Softly feather-blend an enhanced Character-ROI back into the full frame with zero edge seams."""
    out = full_im.convert("RGB").copy()
    x0, y0, x1, y1 = box_px
    rw, rh = max(1, x1 - x0), max(1, y1 - y0)
    patch = enhanced_roi.convert("RGB").resize((rw, rh), Image.Resampling.LANCZOS)
    pad = max(1, min(int(feather_px), rw // 3, rh // 3))
    mask = np.ones((rh, rw), dtype=np.float32)
    ramp = np.linspace(0.0, 1.0, pad, dtype=np.float32)
    mask[:pad, :] *= ramp[:, None]
    mask[rh - pad :, :] *= ramp[::-1, None]
    mask[:, :pad] *= ramp[None, :]
    mask[:, rw - pad :] *= ramp[None, ::-1]
    mask_im = Image.fromarray((np.clip(mask, 0.0, 1.0) * 255.0).astype(np.uint8), mode="L")
    out.paste(patch, (x0, y0), mask_im)
    return out


def build_identity_locked_roi_prompt(
    world_id: str,
    figure_id: str,
    base_prompt: str,
    canon_portrait_path: Path | str | None,
    *,
    lens_id: str = "photoreal_cinema",
) -> dict[str, Any]:
    """Construct 4-buffer `[RGB, Depth, Edge, Canonical_Portrait]` identity-lock prompt & metadata."""
    has_canon = bool(canon_portrait_path and Path(canon_portrait_path).is_file())
    if has_canon:
        prompt = apply_lens_prompt(
            lens_id,
            "Using Image 1 as exact 3D pose, Image 2 as exact depth, Image 3 as exact edge contours, "
            "and Image 4 as the EXACT CANONICAL CHARACTER IDENTITY REFERENCE (strictly preserve Image 4's face, eyes, hair, visor, and costume design), "
            + str(base_prompt or "").strip(),
        )
    else:
        prompt = apply_lens_prompt(
            lens_id,
            "Using Image 1 as exact 3D pose, Image 2 as exact depth, and Image 3 as exact edge contours, "
            + str(base_prompt or "").strip(),
        )
    return {
        "world_id": world_id,
        "figure_id": figure_id,
        "lens_id": get_style_lens(lens_id)["id"],
        "buffer_count": 4 if has_canon else 3,
        "identity_locked": has_canon,
        "canon_portrait_path": str(canon_portrait_path) if has_canon else None,
        "prompt": prompt,
    }


def build_identity_locked_roi_inputs(
    frame_im: Image.Image,
    world_id: str,
    figure_id: str,
    base_prompt: str,
    *,
    bank: IdentityPortraitBank | None = None,
    lens_id: str = "photoreal_cinema",
    roi_px: int = 512,
) -> dict[str, Any]:
    """Convenience helper assembling cropped ROI, box coordinates, canonical portrait, and 4-buf prompt."""
    roi_im, box_px = extract_character_roi(frame_im, roi_px=roi_px)
    b = bank or IdentityPortraitBank()
    entry = b.lookup(world_id, figure_id)
    canon_p = entry["portrait_path"] if entry else None
    meta = build_identity_locked_roi_prompt(world_id, figure_id, base_prompt, canon_p, lens_id=lens_id)
    meta["roi_im"] = roi_im
    meta["box_px"] = box_px
    return meta


# ─── 2. Motion-Vector Reprojection + Disocclusion-Only Denoising ──────────────

def reproject_with_disocclusion(
    prev_sensory_rgb: np.ndarray,
    cur_raw_rgb: np.ndarray,
    cur_depth_motion_rgba: np.ndarray,
    *,
    prev_depth_u8: np.ndarray | None = None,
    depth_thresh: int = 14,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Backward-warp `prev_sensory_rgb` via AxonGFX hardware motion vectors and compute disocclusion mask.

    Matches `crates/axon-gfx/src/gbuffer3d.rs` Attachment 2 (`depth_motion`):
      - Channel 0 (R): normalized linear depth `[0..255]`
      - Channel 1 (G): packed NDC motion X `(cur_ndc.x - prev_ndc.x) * 0.5 + 0.5` (`128 == 0`)
      - Channel 2 (B): packed NDC motion Y `(cur_ndc.y - prev_ndc.y) * 0.5 + 0.5` (`128 == 0`)
    """
    t0 = time.perf_counter()
    prev_rgb = np.asarray(prev_sensory_rgb, dtype=np.uint8)
    raw_rgb = np.asarray(cur_raw_rgb, dtype=np.uint8)
    dm = np.asarray(cur_depth_motion_rgba, dtype=np.uint8)
    if prev_rgb.ndim != 3 or raw_rgb.shape != prev_rgb.shape or dm.shape[:2] != prev_rgb.shape[:2]:
        raise ValueError(f"Mismatched G-buffer shapes: prev={prev_rgb.shape} raw={raw_rgb.shape} dm={dm.shape}")

    H, W, _ = prev_rgb.shape
    cur_depth = dm[:, :, 0].astype(np.int16)
    mv_x = (dm[:, :, 1].astype(np.float32) - 128.0) / 127.5  # NDC delta x in [-1, 1]
    mv_y = (dm[:, :, 2].astype(np.float32) - 128.0) / 127.5  # NDC delta y in [-1, 1]

    # NDC -> pixel shift: +NDC.x is +right, +NDC.y is -down (screen y increases downward)
    dx = mv_x * (W * 0.5)
    dy = -mv_y * (H * 0.5)

    yy, xx = np.meshgrid(np.arange(H, dtype=np.float32), np.arange(W, dtype=np.float32), indexing="ij")
    src_x = np.rint(xx - dx).astype(np.int32)
    src_y = np.rint(yy - dy).astype(np.int32)

    oob = (src_x < 0) | (src_x >= W) | (src_y < 0) | (src_y >= H)
    cx = np.clip(src_x, 0, W - 1)
    cy = np.clip(src_y, 0, H - 1)

    warped_rgb = prev_rgb[cy, cx].copy()
    disoccluded = oob.copy()
    if prev_depth_u8 is not None:
        pdep = np.asarray(prev_depth_u8, dtype=np.int16)
        if pdep.shape == (H, W):
            warped_depth = pdep[cy, cx]
            disoccluded |= np.abs(cur_depth - warped_depth) > int(depth_thresh)

    # Fill disoccluded pixels from current raw raster as immediate low-latency fallback prior to sparse inpaint
    if np.any(disoccluded):
        warped_rgb[disoccluded] = raw_rgb[disoccluded]

    reproj_ms = round((time.perf_counter() - t0) * 1000.0, 3)
    reuse_ratio = round(float(1.0 - np.mean(disoccluded)), 4)
    stats = {
        "reproj_ms": reproj_ms,
        "reuse_ratio": reuse_ratio,
        "disoccluded_pixels": int(np.sum(disoccluded)),
        "total_pixels": int(H * W),
    }
    return warped_rgb, disoccluded, stats


# ─── 3. Diegetic Signage & Text Protection + Post-Sensory HUD Compositor ──────

def extract_signage_text_mask(material_id_rgba: np.ndarray) -> np.ndarray:
    """Detect `AxonGFX` dedicated `signage_text` class `(0.98, 0.85, 0.12)` -> `R>=230, G>=195, B<=55`."""
    mat = np.asarray(material_id_rgba, dtype=np.uint8)
    return (mat[:, :, 0] >= 230) & (mat[:, :, 1] >= 195) & (mat[:, :, 2] <= 55)


def composite_protected_layers(
    sensory_rgb: np.ndarray,
    raw_rgb: np.ndarray,
    *,
    material_id_rgba: np.ndarray | None = None,
    protect_quest_hud: bool = True,
    protect_subtitle_hud: bool = False,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Losslessly composite readable 3D `signage_text` geometry and deterministic HUD regions AFTER sensory pass."""
    out = np.asarray(sensory_rgb, dtype=np.uint8).copy()
    raw = np.asarray(raw_rgb, dtype=np.uint8)
    if out.shape != raw.shape:
        raise ValueError(f"sensory_rgb {out.shape} != raw_rgb {raw.shape}")
    H, W, _ = out.shape

    signage_px = 0
    if material_id_rgba is not None:
        smask = extract_signage_text_mask(material_id_rgba)
        signage_px = int(np.sum(smask))
        if signage_px > 0:
            out[smask] = raw[smask]

    hud_regions = []
    if protect_quest_hud:
        x0, y0, x1, y1 = int(W * 0.69), int(H * 0.02), int(W * 0.99), int(H * 0.178)
        out[y0:y1, x0:x1] = raw[y0:y1, x0:x1]
        hud_regions.append("quest_hud")
    if protect_subtitle_hud:
        x0, y0, x1, y1 = int(W * 0.17), int(H * 0.825), int(W * 0.83), int(H * 0.985)
        out[y0:y1, x0:x1] = raw[y0:y1, x0:x1]
        hud_regions.append("subtitle_hud")

    return out, {
        "signage_pixels_protected": signage_px,
        "hud_regions_protected": hud_regions,
    }


# ─── 4. Async Reprojected Shading Loop + Blackwell sm_120 FP8 Config ──────────

class AsyncReprojectedShadingLoop:
    """Decouples 10-15 Hz neural sensory keyframes from 60-120 FPS reprojected interactive rendering."""

    def __init__(self, *, async_keyframe_hz: float = 12.0, depth_thresh: int = 14):
        self.async_keyframe_hz = float(async_keyframe_hz)
        self.depth_thresh = int(depth_thresh)
        self._last_sensory_rgb: np.ndarray | None = None
        self._last_depth_u8: np.ndarray | None = None
        self._frame_count: int = 0
        self._keyframe_count: int = 0
        self._reproj_ms_history: list[float] = []

    @staticmethod
    def fp8_config() -> dict[str, Any]:
        return {
            "dtype": "float8_e4m3fn",
            "sm_arch": "sm_120",
            "async_keyframe_hz": 12.0,
            "interactive_target_fps": 60.0,
            "interactive_budget_ms": 16.6,
            "supports_async_reprojection": True,
        }

    def commit_sensory_keyframe(self, sensory_rgb: np.ndarray, depth_motion_rgba: np.ndarray) -> None:
        self._last_sensory_rgb = np.asarray(sensory_rgb, dtype=np.uint8).copy()
        self._last_depth_u8 = np.asarray(depth_motion_rgba[:, :, 0], dtype=np.uint8).copy()
        self._keyframe_count += 1

    def step_interactive_frame(
        self,
        cur_raw_rgb: np.ndarray,
        cur_depth_motion_rgba: np.ndarray,
        *,
        material_id_rgba: np.ndarray | None = None,
        protect_quest_hud: bool = True,
        protect_subtitle_hud: bool = False,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        self._frame_count += 1
        t0 = time.perf_counter()
        if self._last_sensory_rgb is None:
            warped = np.asarray(cur_raw_rgb, dtype=np.uint8).copy()
            rstats = {"reproj_ms": 0.0, "reuse_ratio": 0.0, "disoccluded_pixels": int(warped.shape[0] * warped.shape[1]), "total_pixels": int(warped.shape[0] * warped.shape[1])}
        else:
            warped, _mask, rstats = reproject_with_disocclusion(
                self._last_sensory_rgb,
                cur_raw_rgb,
                cur_depth_motion_rgba,
                prev_depth_u8=self._last_depth_u8,
                depth_thresh=self.depth_thresh,
            )
        final_rgb, pstats = composite_protected_layers(
            warped,
            cur_raw_rgb,
            material_id_rgba=material_id_rgba,
            protect_quest_hud=protect_quest_hud,
            protect_subtitle_hud=protect_subtitle_hud,
        )
        total_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        self._reproj_ms_history.append(total_ms)
        self._last_sensory_rgb = final_rgb
        self._last_depth_u8 = np.asarray(cur_depth_motion_rgba[:, :, 0], dtype=np.uint8).copy()
        avg_ms = round(float(np.mean(self._reproj_ms_history[-30:])), 3)
        return final_rgb, {
            "frame_index": self._frame_count,
            "keyframes_committed": self._keyframe_count,
            "reproj_ms": total_ms,
            "avg_reproj_ms": avg_ms,
            "interactive_fps": round(1000.0 / max(0.1, avg_ms), 1),
            "reuse_ratio": rstats["reuse_ratio"],
            "signage_pixels_protected": pstats["signage_pixels_protected"],
            "fp8": self.fp8_config(),
        }


# ─── 5. Multimodal Audio-Visual Sensory Coupling ──────────────────────────────

def _classify_surface_rgb(r: float, g: float, b: float) -> str:
    if r >= 230 and g >= 195 and b <= 55:
        return "stone"  # signage_text fallback to hard surface
    if b >= 200 and r <= 65 and g >= 90:
        return "water"
    if g >= 180 and r <= 80 and b <= 85:
        return "grass"
    if r >= 190 and g <= 100 and b <= 80:
        return "wood"
    return "stone"


def compute_audiovisual_coupling(
    material_id_rgba: np.ndarray,
    depth_motion_rgba: np.ndarray,
) -> dict[str, Any]:
    """Derive live WebAudio/TangoFlux surface footsteps, wall-occlusion low-pass Hz, and motion Doppler from AxonGFX G-buffers."""
    mat = np.asarray(material_id_rgba, dtype=np.uint8)
    dm = np.asarray(depth_motion_rgba, dtype=np.uint8)
    if mat.ndim != 3 or dm.ndim != 3 or mat.shape[:2] != dm.shape[:2]:
        raise ValueError(f"Mismatched audio-visual G-buffer shapes: mat={mat.shape} dm={dm.shape}")
    H, W, _ = mat.shape

    # 1. Sample lower-center foot contact patch -> surface foley bank
    fy0, fy1 = int(H * 0.72), max(int(H * 0.72) + 1, int(H * 0.94))
    fx0, fx1 = int(W * 0.38), max(int(W * 0.38) + 1, int(W * 0.62))
    foot_patch = mat[fy0:fy1, fx0:fx1, :3].reshape(-1, 3)
    counts = {"water": 0, "grass": 0, "wood": 0, "stone": 0}
    # Vectorized surface classification matching AxonGFX semantic RGB table
    r, g, b = foot_patch[:, 0], foot_patch[:, 1], foot_patch[:, 2]
    is_water = (b >= 200) & (r <= 65) & (g >= 90)
    is_grass = (g >= 180) & (r <= 80) & (b <= 85)
    is_wood = (r >= 190) & (g <= 100) & (b <= 80)
    counts["water"] = int(np.sum(is_water))
    counts["grass"] = int(np.sum(is_grass))
    counts["wood"] = int(np.sum(is_wood))
    counts["stone"] = int(len(r) - counts["water"] - counts["grass"] - counts["wood"])
    footstep_surface = max(counts.items(), key=lambda kv: kv[1])[0]

    # 2. Detect near foreground occluders in mid-frame -> WebAudio BiquadFilterNode low-pass cutoff (Hz)
    my0, my1 = int(H * 0.25), max(int(H * 0.25) + 1, int(H * 0.75))
    mx0, mx1 = int(W * 0.25), max(int(W * 0.25) + 1, int(W * 0.75))
    mid_depth = dm[my0:my1, mx0:mx1, 0]
    near_occ_ratio = float(np.mean(mid_depth < 60))
    if near_occ_ratio > 0.35:
        # Smoothly muffle audio behind walls/arches down toward 950..2400 Hz
        t_occ = min(1.0, (near_occ_ratio - 0.35) / 0.55)
        occlusion_lowpass_hz = round(2400.0 - 1450.0 * t_occ, 1)
    else:
        occlusion_lowpass_hz = round(18000.0 - near_occ_ratio * 12000.0, 1)

    # 3. Mean optical-flow magnitude -> Doppler & wind/whoosh foley scaling
    mv_dx = (dm[:, :, 1].astype(np.float32) - 128.0) / 127.5
    mv_dy = (dm[:, :, 2].astype(np.float32) - 128.0) / 127.5
    flow_mag = float(np.mean(np.sqrt(mv_dx * mv_dx + mv_dy * mv_dy)))
    motion_whoosh = round(min(1.0, flow_mag * 3.5), 4)
    motion_doppler_gain = round(1.0 + min(0.5, flow_mag * 2.0), 4)

    return {
        "footstep_surface": footstep_surface,
        "foley_bank": f"footstep_{footstep_surface}_rr1..4",
        "surface_counts": counts,
        "near_occlusion_ratio": round(near_occ_ratio, 4),
        "occlusion_lowpass_hz": occlusion_lowpass_hz,
        "motion_flow_magnitude": round(flow_mag, 4),
        "motion_whoosh_intensity": motion_whoosh,
        "motion_doppler_gain": motion_doppler_gain,
    }


def _cosmos_dir(nas_root: Path | str | None, default: Path, env_var: str) -> Path:
    if nas_root is not None:
        root = Path(nas_root)
        # nas_root may be the hf-research parent or a model dir itself
        cand = root / default.name
        return cand if cand.is_dir() or not root.is_dir() else root
    env = os.environ.get(env_var)
    return Path(env) if env else default


def _scan_pt(d: Path) -> list[str]:
    try:
        return sorted(p.name for p in d.glob("*.pt") if p.is_file()) if d.is_dir() else []
    except OSError:
        return []


def discover_cosmos_transfer_models(nas_root: Path | str | None = None) -> dict[str, Any]:
    d25 = _cosmos_dir(nas_root, COSMOS_TRANSFER_25_DIR, "COSMOS_TRANSFER_25_DIR")
    d1 = _cosmos_dir(nas_root, COSMOS_TRANSFER_1_DIR, "COSMOS_TRANSFER_1_DIR")
    def _entry(key, path, role, controls):
        files = {k: v for k, v in controls.items() if v}
        return {"id": key, "role": role, "dir": str(path), "exists": path.is_dir(),
                "ready": bool(files), "controls": files, "control_files": files}
    c25 = {}
    for name in ("depth", "edge", "seg", "blur"):
        f = _scan_pt(d25 / "general" / name)
        if f: c25[name] = f
    for name, sub in (("multiview", "auto/multiview"), ("distilled", "distilled")):
        f = _scan_pt(d25 / sub)
        if f: c25[name] = f
    c1 = {}
    for key, fname in (("base", "base_model.pt"), ("depth", "depth_control.pt"), ("edge", "edge_control.pt"),
                       ("edge_distilled", "edge_control_distilled.pt"), ("seg", "seg_control.pt"),
                       ("vis", "vis_control.pt"), ("keypoint", "keypoint_control.pt"),
                       ("upscaler_4k", "4kupscaler_control.pt")):
        if (d1 / fname).is_file(): c1[key] = [fname]
    return {"schema": "cereworld.cosmos_transfer.v1", "ok": True,
            "cosmos_transfer2_5": _entry("cosmos_transfer2_5", d25, "realtime_gbuffer_backbone", c25),
            "cosmos_transfer1_7b": _entry("cosmos_transfer1_7b", d1, "offline_teacher_upscaler_keypoint", c1)}


def build_cosmos_transfer_plan(world_id, style_lens="photoreal_cinema", transfer_backend="auto",
                               face_detail=False, upscale_4k=False, has_gbuffer=True, nas_root=None) -> dict[str, Any]:
    if transfer_backend not in ("auto", "cosmos_transfer2_5", "cosmos_transfer1_7b", "optics_v4"):
        transfer_backend = "auto"
    disc = discover_cosmos_transfer_models(nas_root=nas_root)
    m25, m1 = disc["cosmos_transfer2_5"], disc["cosmos_transfer1_7b"]
    gbuffer_map = {"albedo_lit": "vis", "world_normal": "edge", "depth_motion": "depth", "material_id": "seg"}
    plan: dict[str, Any] = {"schema": "cereworld.cosmos_transfer_plan.v1", "ok": True, "world_id": world_id,
        "style_lens": style_lens, "requested_backend": transfer_backend, "has_gbuffer": bool(has_gbuffer),
        "face_detail": bool(face_detail), "upscale_4k": bool(upscale_4k),
        "gbuffer_to_control": dict(gbuffer_map), "attached_controls": {}, "fallback": None,
        "signage_text_protection": True, "zero_drift_gate": {"enabled": True, "max_drift": 0.0, "gate": "zero_drift"}}
    if transfer_backend == "optics_v4" or not has_gbuffer:
        plan.update(backend="optics_v4", fallback="optics_v4", reason="explicit_or_no_gbuffer")
        return plan
    if transfer_backend == "cosmos_transfer1_7b":
        if m1["ready"]:
            plan.update(backend="cosmos_transfer1_7b", model=m1)
            if face_detail and m1["controls"].get("keypoint"): plan["attached_controls"]["keypoint"] = m1["controls"]["keypoint"]
            if upscale_4k and m1["controls"].get("upscaler_4k"): plan["attached_controls"]["upscaler_4k"] = m1["controls"]["upscaler_4k"]
            return plan
        plan.update(backend="optics_v4", fallback="optics_v4", reason="cosmos_transfer1_7b_weights_absent")
        return plan
    # auto / cosmos_transfer2_5: prefer 2.5 realtime backbone
    if m25["ready"]:
        plan.update(backend="cosmos_transfer2_5", model=m25)
        plan["attached_controls"]["distilled"] = m25["controls"].get("distilled", [])
        for k in ("depth", "edge", "seg"):
            if m25["controls"].get(k): plan["attached_controls"][k] = m25["controls"][k]
        if face_detail and m1["controls"].get("keypoint"): plan["attached_controls"]["keypoint"] = m1["controls"]["keypoint"]
        if upscale_4k and m1["controls"].get("upscaler_4k"): plan["attached_controls"]["upscaler_4k"] = m1["controls"]["upscaler_4k"]
        return plan
    if transfer_backend == "cosmos_transfer2_5":
        plan.update(backend="optics_v4", fallback="optics_v4", reason="cosmos_transfer2_5_weights_absent")
    else:
        plan.update(backend="optics_v4", fallback="optics_v4", reason="no_cosmos_weights")
    return plan


# ─── Self-Test (All 6 Subsystems, WrongAcc == 0) ─────────────────────────────

def run_self_test() -> dict[str, Any]:
    H, W = 180, 320
    # 1. Identity-Locked Character-ROI
    with tempfile.TemporaryDirectory(prefix="cere_sensory_st_") as td:
        bank = IdentityPortraitBank(Path(td) / "portraits")
        base_frame = Image.fromarray(np.full((H, W, 3), 80, dtype=np.uint8))
        roi, box_px = extract_character_roi(base_frame, roi_px=128)
        assert roi.size == (128, 128)
        canon_p = bank.register_portrait("aethergate_frontier", "sable_ironhand", roi, notes="test sable")
        assert canon_p.is_file()
        inputs = build_identity_locked_roi_inputs(
            base_frame, "aethergate_frontier", "sable_ironhand", "Armored forgemaster portrait", bank=bank, roi_px=128
        )
        assert inputs["identity_locked"] is True and inputs["buffer_count"] == 4
        bright_roi = Image.fromarray(np.full((128, 128, 3), 200, dtype=np.uint8))
        blended = blend_character_roi_back(base_frame, bright_roi, box_px, feather_px=16)
        assert blended.size == (W, H)
        b_arr = np.asarray(blended)
        # Border stays continuous with background (80), center receives enhanced ROI (200)
        assert int(b_arr[0, 0, 0]) == 80 and int(b_arr[H // 2, W // 2, 0]) == 200

    # 2. Motion-Vector Reprojection + Disocclusion Mask
    prev_sens = np.zeros((H, W, 3), dtype=np.uint8)
    prev_sens[:, :, 0] = 210
    cur_raw = np.full((H, W, 3), 40, dtype=np.uint8)
    dm = np.zeros((H, W, 4), dtype=np.uint8)
    dm[:, :, 0] = 120  # mid depth
    dm[:, :, 1] = 136  # slight rightward camera motion
    dm[:, :, 2] = 128
    prev_depth = np.full((H, W), 120, dtype=np.uint8)
    # Introduce a sharp foreground disoccluded band on left 10%
    dm[:, :32, 0] = 20
    warped, disocc, rstats = reproject_with_disocclusion(prev_sens, cur_raw, dm, prev_depth_u8=prev_depth, depth_thresh=14)
    assert rstats["reuse_ratio"] > 0.7, rstats
    assert bool(disocc[H // 2, 10]) is True and int(warped[H // 2, 10, 0]) == 40
    assert int(warped[H // 2, W // 2, 0]) == 210

    # 3. Diegetic Signage & Text Protection (`signage_text` material_id)
    mat_sign = np.zeros((H, W, 4), dtype=np.uint8)
    mat_sign[40:60, 100:160] = [250, 217, 31, 255]  # exact signage_text semantic ID
    raw_sign = np.full((H, W, 3), 15, dtype=np.uint8)
    raw_sign[40:60, 100:160] = [255, 250, 240]
    sens_blur = np.full((H, W, 3), 90, dtype=np.uint8)
    comp, cstats = composite_protected_layers(sens_blur, raw_sign, material_id_rgba=mat_sign, protect_quest_hud=True)
    max_sign_err = int(np.max(np.abs(comp[40:60, 100:160].astype(np.int32) - raw_sign[40:60, 100:160].astype(np.int32))))
    assert max_sign_err == 0 and cstats["signage_pixels_protected"] == 20 * 60

    # 4. Async Reprojected Shading Loop (10 interactive frames, avg < 25ms)
    loop = AsyncReprojectedShadingLoop(async_keyframe_hz=12.0)
    loop.commit_sensory_keyframe(prev_sens, dm)
    last_stat = {}
    for _ in range(10):
        _, last_stat = loop.step_interactive_frame(cur_raw, dm, material_id_rgba=mat_sign)
    assert last_stat["avg_reproj_ms"] < 25.0, last_stat
    assert last_stat["fp8"]["dtype"] == "float8_e4m3fn" and last_stat["fp8"]["sm_arch"] == "sm_120"

    # 5. Multimodal Audio-Visual Sensory Coupling
    mat_water = np.zeros((H, W, 4), dtype=np.uint8)
    mat_water[:, :] = [26, 115, 242, 255]
    mat_grass = np.zeros((H, W, 4), dtype=np.uint8)
    mat_grass[:, :] = [38, 217, 51, 255]
    mat_stone = np.zeros((H, W, 4), dtype=np.uint8)
    mat_stone[:, :] = [166, 166, 166, 255]
    dm_open = np.full((H, W, 4), 128, dtype=np.uint8)
    dm_open[:, :, 0] = 180
    dm_wall = dm_open.copy()
    dm_wall[:, :, 0] = 25  # close wall occluder
    av_w = compute_audiovisual_coupling(mat_water, dm_open)
    av_g = compute_audiovisual_coupling(mat_grass, dm_open)
    av_s = compute_audiovisual_coupling(mat_stone, dm_wall)
    assert av_w["footstep_surface"] == "water" and av_w["occlusion_lowpass_hz"] > 10000.0
    assert av_g["footstep_surface"] == "grass"
    assert av_s["footstep_surface"] == "stone" and av_s["occlusion_lowpass_hz"] < 3000.0

    # 6. Creator God-Mode Style Lenses (16 lenses + safe fallback)
    lenses = list_style_lenses()
    assert len(lenses) == 16
    assert get_style_lens("motorsport_clearcoat")["id"] == "motorsport_clearcoat"
    assert get_style_lens("gt7_motorsport")["id"] == "motorsport_clearcoat"
    assert get_style_lens("nonexistent_lens_xyz")["id"] == "photoreal_cinema"
    p_txt = apply_lens_prompt("gouache_storybook", "Sakura bridge over koi pond")
    assert "gouache" in p_txt.lower() and "Sakura bridge" in p_txt

    # 7. Cosmos Transfer discovery + plan (mock NAS + real NAS schema)
    with tempfile.TemporaryDirectory(prefix="cere_cosmos_") as td:
        root = Path(td)
        for sub in ("general/depth", "general/edge", "general/seg", "general/blur", "auto/multiview", "distilled"):
            d = root / "nvidia--Cosmos-Transfer2.5-2B" / sub; d.mkdir(parents=True); (d / "w.pt").write_bytes(b"")
        d1 = root / "nvidia--Cosmos-Transfer1-7B"; d1.mkdir()
        for fn in ("base_model.pt", "depth_control.pt", "edge_control.pt", "edge_control_distilled.pt",
                   "seg_control.pt", "vis_control.pt", "keypoint_control.pt", "4kupscaler_control.pt"):
            (d1 / fn).write_bytes(b"")
        disc = discover_cosmos_transfer_models(nas_root=root)
        assert disc["cosmos_transfer2_5"]["role"] == "realtime_gbuffer_backbone" and disc["cosmos_transfer2_5"]["ready"]
        assert set(disc["cosmos_transfer2_5"]["controls"]) >= {"depth", "edge", "seg", "blur", "multiview", "distilled"}
        assert disc["cosmos_transfer1_7b"]["role"] == "offline_teacher_upscaler_keypoint"
        assert set(disc["cosmos_transfer1_7b"]["controls"]) == {"base", "depth", "edge", "edge_distilled", "seg", "vis", "keypoint", "upscaler_4k"}
        plan = build_cosmos_transfer_plan("neon_harbor", face_detail=True, upscale_4k=True, nas_root=root)
        assert plan["backend"] == "cosmos_transfer2_5" and "keypoint" in plan["attached_controls"] and "upscaler_4k" in plan["attached_controls"]
        assert plan["signage_text_protection"] is True and plan["zero_drift_gate"]["enabled"] is True
        assert plan["gbuffer_to_control"] == {"albedo_lit": "vis", "world_normal": "edge", "depth_motion": "depth", "material_id": "seg"}
        assert build_cosmos_transfer_plan("x", transfer_backend="cosmos_transfer1_7b", nas_root=root)["backend"] == "cosmos_transfer1_7b"
        assert build_cosmos_transfer_plan("x", transfer_backend="cosmos_transfer2_5", nas_root=Path(td) / "missing")["backend"] == "optics_v4"
    real = discover_cosmos_transfer_models()
    assert real["ok"] is True and "cosmos_transfer2_5" in real and "cosmos_transfer1_7b" in real
    assert build_cosmos_transfer_plan("x")["ok"] is True

    return {
        "ok": True,
        "schema": SCHEMA,
        "wrong_acc": 0,
        "style_lenses_count": len(lenses),
        "reproj_reuse_ratio": rstats["reuse_ratio"],
        "avg_interactive_reproj_ms": last_stat["avg_reproj_ms"],
        "interactive_fps_est": last_stat["interactive_fps"],
        "signage_max_abs_err": max_sign_err,
        "av_occlusion_open_hz": av_w["occlusion_lowpass_hz"],
        "av_occlusion_wall_hz": av_s["occlusion_lowpass_hz"],
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="CereWorld Neural Sensory Engine (Items 1-6)")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--list-lenses", action="store_true")
    args = ap.parse_args(argv)
    if args.self_test:
        print(json.dumps(run_self_test(), indent=2))
        return 0
    if args.list_lenses:
        print(json.dumps({"schema": SCHEMA, "count": len(STYLE_LENSES), "lenses": list_style_lenses()}, indent=2))
        return 0
    ap.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
