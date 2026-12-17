#!/usr/bin/env python3
"""CereWorld Hunyuan3D-2mini-Turbo + Z-Image-Turbo Sculpted PBR 3D Asset Factory (GPU 0 Only).

Upgrades CereWorld's hero, companion, NPC, boss, and GT coupe `.glb` assets from procedural
lathe geometry to true sculpted watertight 3D meshes generated strictly on GPU 0:
  - Stage A (`Tongyi-MAI/Z-Image-Turbo`, bfloat16, GPU 0): Renders crisp 1024x1024 full-body
    A-pose / profile studio concept sheets on a pure white background.
  - Stage B (`tencent/Hunyuan3D-2mini` `hunyuan3d-dit-v2-mini-turbo`, fp16, GPU 0): Sculpts
    watertight 3D meshes in ~5s each, cleans floaters, decimates cleanly to ~4,200 triangles
    via `fast_simplification` (~160-240 KB/GLB), aligns feet/tires flush at `y = 0.0` facing
    `+Z`, projects orthographic front/back (or side-symmetric for vehicles) JPEG PBR textures
    + derived normal maps, and auto-skins all 6 humanoid meshes onto our 9-bone skeleton
    with 5 embedded `AnimationClip`s (`Walk`, `Idle`, `AttackSlash`, `SpellCast`, `DodgeJump`).

Strictly GPU 0 / CPU only. Hard-refuses GPU-1 tokens and frozen baseline files.
"""

from __future__ import annotations

import argparse
import io
import json
import math
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

# Reuse verified glTF 2.0 binary packer & quaternion helpers from our existing GLB factory
_OMNI_DIR = str(Path(__file__).resolve().parent)
if _OMNI_DIR not in sys.path:
    sys.path.insert(0, _OMNI_DIR)
from cereworld_skinned_glb_factory import _derive_normal_png, _pack_glb, _quat_x, _quat_y, derive_pbr_metallic_roughness_webp  # type: ignore[import-not-found]

FORBIDDEN_GPU1_TOKENS: tuple[str, ...] = ("cuda:1", "gpu1", "gpu-1", "cere-t4", "prod-t4", ":18307", ":18308")
FROZEN_BASELINES: frozenset[str] = frozenset(
    {"axon_tools_perf_baseline.json", "trainbench_baseline.json", "trainbench_track_b_baseline.json"}
)

DEFAULT_MEDIA_DIR = Path("/var/lib/axon-forge/media")
DEFAULT_ZIMAGE_DIR = Path("/mnt/nas/Models/hf-research/Tongyi-MAI--Z-Image-Turbo")
DEFAULT_HY3D_DIR = Path("/mnt/nas/Models/hf-research/tencent--Hunyuan3D-2mini")
DEFAULT_VENV_PY = Path("/opt/cere-layerb-venv/bin/python")
DEFAULT_HY3D_REPO = Path("/opt/cere-hunyuan3d")

ASSET_SPECS: list[dict[str, Any]] = [
    {
        "id": "kael_hero_3d",
        "kind": "humanoid",
        "target_height": 1.82,
        "target_tris": 22000,
        "seed": 4108,
        "back_rgb": (20, 68, 56),
        "hair_rgb": (34, 28, 26),
        "roughness": 0.44,
        "metallic": 0.28,
        "prompt": (
            "Full body character turnaround front view in clean A-pose, stylized AAA fantasy RPG adventurer hero "
            "in Genshin Impact and World of Warcraft Dragonflight art style, crisp sharp detailed handsome face with clear eyes and jawline, dark windswept hair, "
            "sculpted midnight-navy and gold filigree leather cuirass, short emerald green traveler tunic, armored gauntlets, "
            "legs standing shoulder-width apart with clear wide open gap between two cleanly separated dark leather boots, flat boot soles, "
            "standing straight facing directly forward, centered full body head to toe, "
            "isolated on a pure solid flat white #FFFFFF studio background, soft even studio lighting, no base pedestal, no floor shadow, no text"
        ),
    },
    {
        "id": "melete_guardian_hero",
        "kind": "humanoid",
        "target_height": 1.88,
        "target_tris": 22000,
        "seed": 4208,
        "back_rgb": (24, 96, 88),
        "hair_rgb": (175, 212, 218),
        "roughness": 0.38,
        "metallic": 0.32,
        "prompt": (
            "Full body character front view in clean A-pose, ethereal stylized AAA fantasy guardian heroine "
            "in Genshin Impact and Zelda art style, crisp sharp expressive female face with clear detailed eyes, eyebrows, nose and lips, flowing silver-teal hair neatly framing shoulders, "
            "luminous emerald crystal chest crest, sculpted teal silver and gold layered ceremonial robes, "
            "legs standing slightly apart with two cleanly separated silver-teal boots visible below hem, flat boot soles, "
            "standing straight facing directly forward, centered full body head to toe, "
            "isolated on a pure solid flat white #FFFFFF studio background, soft even studio lighting, no base pedestal, no floor shadow, no text"
        ),
    },
    {
        "id": "crimson_coupe_hero",
        "kind": "vehicle",
        "target_length": 4.15,
        "target_tris": 5200,
        "seed": 4303,
        "back_rgb": (178, 22, 28),
        "hair_rgb": (24, 34, 48),
        "roughness": 0.16,
        "metallic": 0.65,
        "prompt": (
            "Clean pure side profile view of a sleek stylized AAA crimson red GT sports car coupe "
            "in Rocket League and Forza Horizon stylized art direction, glossy cherry red metallic paint, "
            "sculpted aerodynamic fenders, dark tinted sapphire glass cockpit canopy, carbon fiber rear GT wing spoiler, "
            "two detailed 5-spoke silver alloy wheels with black rubber tires visible in side profile, "
            "centered horizontally, isolated on a pure solid flat white #FFFFFF studio background, even studio lighting, no floor shadow, no text"
        ),
    },
    {
        "id": "lyra_npc_3d",
        "kind": "humanoid",
        "target_height": 1.76,
        "target_tris": 22000,
        "seed": 4408,
        "back_rgb": (36, 56, 114),
        "hair_rgb": (64, 42, 34),
        "roughness": 0.48,
        "metallic": 0.22,
        "prompt": (
            "Full body character front view in clean A-pose, stylized AAA fantasy astronomer sage woman "
            "in Genshin Impact art style, crisp warm friendly face with detailed eyes, sapphire blue and starlight gold embroidered scholar coat, "
            "legs shoulder-width apart with two cleanly separated brown leather boots, standing straight facing directly forward, centered full body head to toe, "
            "isolated on a pure solid flat white #FFFFFF studio background, soft even studio lighting, no base pedestal, no floor shadow, no text"
        ),
    },
    {
        "id": "sable_npc_3d",
        "kind": "humanoid",
        "target_height": 1.80,
        "target_tris": 22000,
        "seed": 4508,
        "back_rgb": (118, 42, 36),
        "hair_rgb": (40, 32, 28),
        "roughness": 0.50,
        "metallic": 0.25,
        "prompt": (
            "Full body character front view in clean A-pose, stylized AAA medieval fantasy bazaar merchant artisan "
            "in World of Warcraft Dragonflight art style, crisp expressive face with clear eyes, rich crimson-burgundy and warm brass trimmed coat, "
            "leather satchel belt, legs shoulder-width apart with two cleanly separated adventurer boots, standing straight facing directly forward, centered full body head to toe, "
            "isolated on a pure solid flat white #FFFFFF studio background, soft even studio lighting, no base pedestal, no floor shadow, no text"
        ),
    },
    {
        "id": "orion_npc_3d",
        "kind": "humanoid",
        "target_height": 1.85,
        "target_tris": 22000,
        "seed": 4608,
        "back_rgb": (38, 72, 48),
        "hair_rgb": (54, 44, 34),
        "roughness": 0.42,
        "metallic": 0.45,
        "prompt": (
            "Full body character front view in clean A-pose, stylized AAA fantasy town sentinel ranger knight "
            "in World of Warcraft Dragonflight art style, crisp detailed heroic face, bronze and forest-green sculpted steel pauldrons and breastplate, "
            "legs standing shoulder-width apart with clear gap between two cleanly separated armored greaves and flat-soled boots, "
            "standing straight facing directly forward, centered full body head to toe, "
            "isolated on a pure solid flat white #FFFFFF studio background, soft even studio lighting, no base pedestal, no floor shadow, no text"
        ),
    },
    {
        "id": "boss_sentinel_3d",
        "kind": "humanoid",
        "target_height": 2.32,
        "target_tris": 22000,
        "seed": 4707,
        "back_rgb": (36, 22, 30),
        "hair_rgb": (24, 24, 30),
        "roughness": 0.34,
        "metallic": 0.62,
        "prompt": (
            "Full body character front view in clean A-pose, towering stylized AAA dark fantasy raid boss knight "
            "in World of Warcraft art style, obsidian black plate armor with glowing crimson-amber runes, "
            "crowned horned steel helm, massive jagged shoulder pauldrons, heavy armored gauntlets and greaves, "
            "standing straight facing directly forward, centered full body head to toe, "
            "isolated on a pure solid flat white #FFFFFF studio background, soft even studio lighting, no floor shadow, no text"
        ),
    },
    {
        "id": "observatory_tower_3d",
        "kind": "landmark",
        "target_height": 11.5,
        "target_tris": 5200,
        "seed": 5101,
        "back_rgb": (68, 72, 92),
        "hair_rgb": (180, 125, 42),
        "roughness": 0.55,
        "metallic": 0.35,
        "prompt": (
            "Stylized AAA fantasy medieval stone celestial observatory tower in Genshin Impact and Elden Ring art style, "
            "carved mossy grey stone masonry cylinder with arched gothic windows, "
            "ornate gleaming hammered brass astronomical dome roof, protruding brass telescope tube, gold celestial trim, "
            "front architectural elevation, centered, "
            "isolated on a pure solid flat white #FFFFFF studio background, "
            "soft even studio lighting, no floor shadow, no text"
        ),
    },
    {
        "id": "bazaar_stall_3d",
        "kind": "landmark",
        "target_height": 4.2,
        "target_tris": 4600,
        "seed": 5202,
        "back_rgb": (132, 42, 34),
        "hair_rgb": (168, 124, 54),
        "roughness": 0.50,
        "metallic": 0.25,
        "prompt": (
            "Stylized AAA medieval fantasy bazaar merchant market stall in World of Warcraft Dragonflight art style, "
            "carved dark oak timber frame with draped rich crimson and gold striped cloth awning canopy, "
            "warm glowing brass hanging lanterns, colorful woven rugs, spice baskets and wooden supply crates on counter, "
            "front 3/4 view, centered, "
            "isolated on a pure solid flat white #FFFFFF studio background, "
            "soft even studio lighting, no floor shadow, no text"
        ),
    },
    {
        "id": "zen_pagoda_shrine_3d",
        "kind": "landmark",
        "target_height": 15.5,
        "target_tris": 5600,
        "seed": 5303,
        "back_rgb": (138, 38, 30),
        "hair_rgb": (36, 44, 58),
        "roughness": 0.45,
        "metallic": 0.45,
        "prompt": (
            "Stylized AAA traditional Japanese three-tier cedar and vermilion pagoda temple shrine "
            "in Ghost of Tsushima and Genshin Impact Inazuma art style, "
            "curved dark slate tiled upturned eaves on all three tiers, "
            "carved dark cedar wood pillars, warm glowing shoji paper lantern windows, "
            "ornate bronze roof spire, stone foundation base, front elevation, centered, "
            "isolated on a pure solid flat white #FFFFFF studio background, "
            "soft even studio lighting, no floor shadow, no text"
        ),
    },
    {
        "id": "zen_torii_gate_3d",
        "kind": "landmark",
        "target_height": 7.2,
        "target_tris": 3800,
        "seed": 5404,
        "back_rgb": (168, 34, 28),
        "hair_rgb": (32, 38, 48),
        "roughness": 0.50,
        "metallic": 0.15,
        "prompt": (
            "Stylized AAA traditional Japanese grand vermilion Torii shrine gate in Ghost of Tsushima art style, "
            "gracefully curved dark charcoal tiled kasagi top lintel beam, "
            "weathered vermilion lacquered twin wooden pillars with central black-and-gold inscribed plaque, "
            "carved mossy grey granite base plinths, straight front elevation, centered, "
            "isolated on a pure solid flat white #FFFFFF studio background, "
            "soft even studio lighting, no floor shadow, no text"
        ),
    },
    {
        "id": "nyx_cyber_hero",
        "kind": "humanoid",
        "target_height": 1.80,
        "target_tris": 26000,
        "seed": 5108,
        "back_rgb": (18, 22, 42),
        "hair_rgb": (20, 30, 48),
        "roughness": 0.34,
        "metallic": 0.52,
        "prompt": (
            "Cyberpunk 2077 / Ghost in the Shell netrunner hero in clean A-pose facing forward, "
            "sharp detailed face with glowing cyan optical half-visor, "
            "dark carbon-fiber techwear trenchcoat with cyan and neon magenta trim, "
            "brushed chrome prosthetic forearm, sleek tactical boots separated cleanly "
            "on solid #FFFFFF studio background, no pedestal, no floor shadow, no text"
        ),
    },
    {
        "id": "sora_zen_hero",
        "kind": "humanoid",
        "target_height": 1.78,
        "target_tris": 26000,
        "seed": 5208,
        "back_rgb": (32, 48, 74),
        "hair_rgb": (28, 24, 26),
        "roughness": 0.68,
        "metallic": 0.08,
        "prompt": (
            "Studio Ghibli / Ghost of Tsushima serene traveler in clean A-pose facing forward, "
            "warm expressive detailed face with clear eyes, "
            "flowing indigo and warm cream layered haori kimono with vermilion obi sash, "
            "traditional wooden sandals/tabi boots cleanly separated "
            "on solid #FFFFFF studio background, no pedestal, no floor shadow, no text"
        ),
    },
    {
        "id": "apex_racer_hero",
        "kind": "humanoid",
        "target_height": 1.82,
        "target_tris": 26000,
        "seed": 5308,
        "back_rgb": (185, 28, 36),
        "hair_rgb": (20, 24, 32),
        "roughness": 0.28,
        "metallic": 0.45,
        "prompt": (
            "Gran Turismo / Forza Horizon championship racing driver in clean A-pose facing forward, "
            "sleek sculpted crimson white and matte-carbon motorsport racing suit with chest sponsor stripes, "
            "glossy aerodynamic black racing helmet with dark reflective sapphire visor, "
            "racing gloves and separated racing boots "
            "on solid #FFFFFF studio background, no pedestal, no floor shadow, no text"
        ),
    },
    {
        "id": "vesper_warden_hero",
        "kind": "humanoid",
        "target_height": 1.86,
        "target_tris": 26000,
        "seed": 5408,
        "back_rgb": (36, 30, 28),
        "hair_rgb": (42, 36, 32),
        "roughness": 0.56,
        "metallic": 0.48,
        "prompt": (
            "Elden Ring / Dark Souls gothic catacomb warden in clean A-pose facing forward, "
            "weathered dark charcoal hooded mantle revealing a sharp resolute shadowed face, "
            "tarnished antique bronze shoulder pauldrons and leather straps, "
            "warm glowing amber relic clasp, cleanly separated iron-shod boots "
            "on solid #FFFFFF studio background, no pedestal, no floor shadow, no text"
        ),
    },
{
    "id": "kuro_chef_npc",
    "kind": "humanoid",
    "target_height": 1.76,
    "target_tris": 18000,
    "seed": 6101,
    "back_rgb": (26, 32, 54),
    "hair_rgb": (24, 22, 26),
    "roughness": 0.52,
    "metallic": 0.14,
    "prompt": (
        "Cyberpunk neo-noir midnight ramen chef NPC in clean A-pose facing forward, "
        "calm weathered detailed face with clear eyes, dark indigo apron over a black kimono shirt, cloth headband, "
        "wooden ladle in hand, arms held out in clean A-pose, "
        "legs shoulder-width apart with two cleanly separated tabi boots, flat boot soles, "
        "standing straight facing directly forward, centered full body head to toe, "
        "isolated on a pure solid flat white #FFFFFF studio background, soft even studio lighting, no pedestal, no floor shadow, no text"
    ),
},
{
    "id": "dr_sera_clinic_npc",
    "kind": "humanoid",
    "target_height": 1.74,
    "target_tris": 18000,
    "seed": 6102,
    "back_rgb": (214, 226, 236),
    "hair_rgb": (30, 40, 54),
    "roughness": 0.30,
    "metallic": 0.42,
    "prompt": (
        "Cyberpunk chrome-clinic ripperdoc NPC woman in clean A-pose facing forward, "
        "crisp sharp detailed face with clear eyes, glowing blue optical monocle over one eye, "
        "sleek white-and-cyan armored lab coat over a dark matte techsuit, brushed chrome clinic trim, "
        "arms held out in clean A-pose, legs shoulder-width apart with two cleanly separated white-and-cyan boots, flat boot soles, "
        "standing straight facing directly forward, centered full body head to toe, "
        "isolated on a pure solid flat white #FFFFFF studio background, soft even studio lighting, no pedestal, no floor shadow, no text"
    ),
},
{
    "id": "detective_vance_npc",
    "kind": "humanoid",
    "target_height": 1.84,
    "target_tris": 18000,
    "seed": 6103,
    "back_rgb": (52, 52, 58),
    "hair_rgb": (32, 28, 26),
    "roughness": 0.60,
    "metallic": 0.18,
    "prompt": (
        "Neo-noir futuristic precinct detective NPC in clean A-pose facing forward, "
        "sharp brooding detailed face with clear eyes and strong jawline, "
        "weathered charcoal rain trenchcoat with upturned collar and brass precinct badge pin, "
        "arms held out in clean A-pose, legs shoulder-width apart with two cleanly separated black leather boots, flat boot soles, "
        "standing straight facing directly forward, centered full body head to toe, "
        "isolated on a pure solid flat white #FFFFFF studio background, soft even studio lighting, no pedestal, no floor shadow, no text"
    ),
},
{
    "id": "echo_synth_npc",
    "kind": "humanoid",
    "target_height": 1.75,
    "target_tris": 18000,
    "seed": 6199,
    "back_rgb": (28, 72, 82),
    "hair_rgb": (46, 34, 82),
    "roughness": 0.24,
    "metallic": 0.58,
    "prompt": (
        "Full voluminous layered midnight-violet cyberpunk shoulder-length bob hair with electric-cyan streaks framing her face and neck, "
        "expressive detailed face with clear eyes, "
        "sleek translucent dark-teal trench jacket over matte silver-and-navy cyber bodysuit, glowing cyan panel seams, "
        "arms held out in clean A-pose, legs shoulder-width apart with two cleanly separated dark silver boots, flat boot soles, "
        "standing straight facing directly forward, centered full body head to toe, "
        "isolated on a pure solid flat white #FFFFFF studio background, soft even studio lighting, no pedestal, no floor shadow, no text"
    ),
},
{
    "id": "cyber_mech_boss",
    "kind": "humanoid",
    "target_height": 2.85,
    "target_tris": 24000,
    "seed": 6105,
    "back_rgb": (22, 24, 30),
    "hair_rgb": (38, 34, 40),
    "roughness": 0.28,
    "metallic": 0.72,
    "prompt": (
        "Towering cyberpunk corporate security mech enforcer boss in clean A-pose facing forward, "
        "obsidian carbon armor plates with brushed gunmetal panel gaps, "
        "glowing crimson visor core head, heavy hydraulic shoulder actuators, armored gauntlets and digitigrade armored legs, "
        "arms held out in clean A-pose, legs standing wide apart with two cleanly separated heavy armored feet, flat foot soles, "
        "standing straight facing directly forward, centered full body head to toe, "
        "isolated on a pure solid flat white #FFFFFF studio background, soft even studio lighting, no pedestal, no floor shadow, no text"
    ),
},
{
    "id": "hana_keeper_npc",
    "kind": "humanoid",
    "target_height": 1.70,
    "target_tris": 18000,
    "seed": 6201,
    "back_rgb": (132, 148, 118),
    "hair_rgb": (34, 30, 28),
    "roughness": 0.70,
    "metallic": 0.06,
    "prompt": (
        "Serene Japanese tea pavilion keeper NPC woman in clean A-pose facing forward, "
        "Studio Ghibli and Ghost of Tsushima art style, warm gentle detailed face with clear eyes, "
        "cream and sage silk kimono with vermilion maple-leaf obi sash, folded sleeves, "
        "arms held out in clean A-pose, legs shoulder-width apart with two cleanly separated wooden sandals over white tabi socks, "
        "standing straight facing directly forward, centered full body head to toe, "
        "isolated on a pure solid flat white #FFFFFF studio background, soft even studio lighting, no pedestal, no floor shadow, no text"
    ),
},
{
    "id": "kenji_artisan_npc",
    "kind": "humanoid",
    "target_height": 1.78,
    "target_tris": 18000,
    "seed": 6202,
    "back_rgb": (58, 66, 88),
    "hair_rgb": (180, 176, 168),
    "roughness": 0.66,
    "metallic": 0.10,
    "prompt": (
        "Traditional Japanese master stone lantern artisan NPC in clean A-pose facing forward, "
        "calm bearded detailed face with clear eyes and weathered skin, "
        "indigo work robe under a scuffed leather craft apron with tool loops, cloth head tie, "
        "arms held out in clean A-pose, legs shoulder-width apart with two cleanly separated straw-insulated work boots, flat boot soles, "
        "standing straight facing directly forward, centered full body head to toe, "
        "isolated on a pure solid flat white #FFFFFF studio background, soft even studio lighting, no pedestal, no floor shadow, no text"
    ),
},
{
    "id": "vega_marshal_npc",
    "kind": "humanoid",
    "target_height": 1.80,
    "target_tris": 18000,
    "seed": 6301,
    "back_rgb": (26, 26, 30),
    "hair_rgb": (54, 40, 32),
    "roughness": 0.34,
    "metallic": 0.40,
    "prompt": (
        "Championship motorsport track director pit marshal NPC in clean A-pose facing forward, "
        "confident detailed face with clear eyes and dark aviator sunglasses, "
        "sleek matte-black and gold track marshal jacket with race director badge, broadcast radio headset, "
        "arms held out in clean A-pose, legs shoulder-width apart with two cleanly separated black marshal boots, flat boot soles, "
        "standing straight facing directly forward, centered full body head to toe, "
        "isolated on a pure solid flat white #FFFFFF studio background, soft even studio lighting, no pedestal, no floor shadow, no text"
    ),
},
{
    "id": "torque_tuner_npc",
    "kind": "humanoid",
    "target_height": 1.78,
    "target_tris": 18000,
    "seed": 6302,
    "back_rgb": (146, 32, 40),
    "hair_rgb": (30, 28, 32),
    "roughness": 0.56,
    "metallic": 0.22,
    "prompt": (
        "Street racing master garage tuner NPC in clean A-pose facing forward, "
        "friendly grinning detailed face with clear eyes, tuning goggles resting on forehead, "
        "oil-stained crimson-and-carbon patchwork pit coveralls with utility tool belt, "
        "arms held out in clean A-pose, legs shoulder-width apart with two cleanly separated steel-toe work boots, flat boot soles, "
        "standing straight facing directly forward, centered full body head to toe, "
        "isolated on a pure solid flat white #FFFFFF studio background, soft even studio lighting, no pedestal, no floor shadow, no text"
    ),
},
{
    "id": "ash_peddler_npc",
    "kind": "humanoid",
    "target_height": 1.72,
    "target_tris": 18000,
    "seed": 6401,
    "back_rgb": (48, 44, 42),
    "hair_rgb": (46, 42, 40),
    "roughness": 0.72,
    "metallic": 0.20,
    "prompt": (
        "Dark fantasy gothic relic trader NPC in clean A-pose facing forward, "
        "weathered detailed face with clear eyes beneath a veiled hood, "
        "tattered charcoal traveling cloak with bronze lantern satchels and iron relic clasps, "
        "arms held out in clean A-pose, legs shoulder-width apart with two cleanly separated iron-shod leather boots, flat boot soles, "
        "standing straight facing directly forward, centered full body head to toe, "
        "isolated on a pure solid flat white #FFFFFF studio background, soft even studio lighting, no pedestal, no floor shadow, no text"
    ),
},
{
    "id": "catacomb_bell_boss",
    "kind": "humanoid",
    "target_height": 2.90,
    "target_tris": 24000,
    "seed": 6402,
    "back_rgb": (56, 42, 34),
    "hair_rgb": (52, 44, 38),
    "roughness": 0.46,
    "metallic": 0.68,
    "prompt": (
        "Towering dark fantasy drowned cathedral bell guardian boss in clean A-pose facing forward, "
        "corroded bronze-and-obsidian gothic plate armor with cracked crown helm, "
        "glowing amethyst crystal core in the chest, massive rusted pauldrons and heavy armored greaves, "
        "arms held out in clean A-pose, legs standing wide apart with two cleanly separated armored sabaton feet, flat foot soles, "
        "standing straight facing directly forward, centered full body head to toe, "
        "isolated on a pure solid flat white #FFFFFF studio background, soft even studio lighting, no pedestal, no floor shadow, no text"
    ),
},
{
    "id": "obsidian_drake_boss",
    "kind": "humanoid",
    "target_height": 2.75,
    "target_tris": 24000,
    "seed": 6501,
    "back_rgb": (30, 26, 30),
    "hair_rgb": (36, 30, 32),
    "roughness": 0.40,
    "metallic": 0.55,
    "prompt": (
        "Towering armored dragonkin wyvern raid boss in clean A-pose facing forward, upright draconic humanoid stance, "
        "obsidian volcanic scales with glowing molten-amber chest fissures, horned draconic head with swept crest, "
        "swept folded wings framing the torso, heavy clawed arms and digitigrade armored legs, "
        "arms held out in clean A-pose, legs standing wide apart with two cleanly separated clawed feet, flat foot soles, "
        "standing straight facing directly forward, centered full body head to toe, "
        "isolated on a pure solid flat white #FFFFFF studio background, soft even studio lighting, no pedestal, no floor shadow, no text"
    ),
},
{
    "id": "spinner9_flying_car",
    "kind": "vehicle",
    "target_length": 4.8,
    "target_tris": 14000,
    "seed": 6699,
    "back_rgb": (18, 22, 30),
    "hair_rgb": (36, 214, 236),
    "roughness": 0.22,
    "metallic": 0.70,
    "prompt": (
        "Hovering cleanly mid-air with open pure white space underneath the dark chassis belly, "
        "matte-obsidian carbon hull with sharp faceted paneling, glowing cyan intake turbines under the flanks, "
        "amber forward headlights, lifted ducted fan rotors with no landing gear contact, "
        "zero cast shadow, zero floor reflection, zero ground puddle, no base, no pedestal, "
        "centered horizontally, "
        "isolated on a pure solid flat white #FFFFFF studio background, even studio lighting, no text"
    ),
},
{
    "id": "cedar_river_skiff",
    "kind": "vehicle",
    "target_length": 4.4,
    "target_tris": 8000,
    "seed": 6602,
    "back_rgb": (124, 92, 58),
    "hair_rgb": (240, 214, 168),
    "roughness": 0.64,
    "metallic": 0.08,
    "prompt": (
        "Traditional handcrafted Japanese curved cedar wooden river boat skiff, three-quarter side view, "
        "warm honey cedar plank hull with visible hand-forged iron rib bands, "
        "gently curved upturned bow and stern, warm glowing paper bow lantern on a slender pole, "
        "two wooden stowage crates amidships, centered horizontally, "
        "isolated on a pure solid flat white #FFFFFF studio background, even studio lighting, no pedestal, no floor shadow, no text"
    ),
},
{
    "id": "neon_katana_weapon",
    "kind": "landmark",
    "target_height": 1.35,
    "target_tris": 4800,
    "seed": 6701,
    "back_rgb": (24, 28, 34),
    "hair_rgb": (52, 222, 248),
    "roughness": 0.26,
    "metallic": 0.62,
    "prompt": (
        "High-tech cyberpunk thermal katana sword prop, straight vertical front elevation, "
        "blade pointing up, matte carbon fiber wrapped hilt with brushed titanium guard and cyan filament coil, "
        "glowing cyan-edged plasma blade with dark thermal core, "
        "centered vertically, "
        "isolated on a pure solid flat white #FFFFFF studio background, even studio lighting, no pedestal, no floor shadow, no text"
    ),
},
{
    "id": "cinder_halberd_weapon",
    "kind": "landmark",
    "target_height": 2.15,
    "target_tris": 5200,
    "seed": 6702,
    "back_rgb": (32, 30, 32),
    "hair_rgb": (246, 138, 42),
    "roughness": 0.44,
    "metallic": 0.58,
    "prompt": (
        "Dark fantasy gothic forged obsidian iron halberd polearm prop, straight vertical front elevation, "
        "axe head pointing up, glowing molten ember runes running along the curved axe blade, "
        "blackened iron socket, riveted leather-wrapped shaft with bronze counterweight spike, "
        "centered vertically, "
        "isolated on a pure solid flat white #FFFFFF studio background, even studio lighting, no pedestal, no floor shadow, no text"
    ),
},
{
    "id": "koto_instrument_prop",
    "kind": "landmark",
    "target_height": 1.65,
    "target_tris": 4200,
    "seed": 6703,
    "back_rgb": (58, 36, 30),
    "hair_rgb": (214, 62, 48),
    "roughness": 0.48,
    "metallic": 0.12,
    "prompt": (
        "Ornate lacquered dark cedar Japanese thirteen-string koto musical instrument prop, front elevation, "
        "polished deep cedar body with subtle gold makie inlay borders, "
        "thirteen ivory movable bridges in a precise row, thin silk strings, vermilion silk tassels hanging from the ends, "
        "centered, "
        "isolated on a pure solid flat white #FFFFFF studio background, even studio lighting, no pedestal, no floor shadow, no text"
    ),
},
{
    "id": "cyber_vending_prop",
    "kind": "landmark",
    "target_height": 2.35,
    "target_tris": 5200,
    "seed": 6704,
    "back_rgb": (44, 48, 56),
    "hair_rgb": (236, 62, 198),
    "roughness": 0.38,
    "metallic": 0.48,
    "prompt": (
        "Detailed cyberpunk neon street beverage vending machine kiosk prop, straight front elevation, "
        "weathered brushed steel chassis with riveted panels and scuffed kickplate, "
        "glowing backlit cyan-and-magenta drink display window with rows of cans, "
        "coin slot, chrome delivery tray and side cable conduit, "
        "centered vertically, "
        "isolated on a pure solid flat white #FFFFFF studio background, even studio lighting, no pedestal, no floor shadow, no text"
    ),
},
{
    "id": "neon_ramen_kiosk_3d",
    "kind": "landmark",
    "target_height": 4.8,
    "target_tris": 9500,
    "seed": 6801,
    "back_rgb": (158, 34, 34),
    "hair_rgb": (248, 196, 72),
    "roughness": 0.54,
    "metallic": 0.28,
    "prompt": (
        "Detailed cyberpunk Japanese midnight street noodle ramen kiosk stall structure, front elevation, "
        "curved dark tiled awning canopy over a weathered wooden counter with stool rail, "
        "glowing red paper lanterns hung in a row, stacked ceramic bowls and steam vents, "
        "neon signboard panels and rooftop exhaust ducts, "
        "centered, "
        "isolated on a pure solid flat white #FFFFFF studio background, even studio lighting, no pedestal, no floor shadow, no text"
    ),
},
{
    "id": "speedway_pit_garage_3d",
    "kind": "landmark",
    "target_height": 5.6,
    "target_tris": 8500,
    "seed": 6802,
    "back_rgb": (28, 30, 36),
    "hair_rgb": (188, 34, 44),
    "roughness": 0.42,
    "metallic": 0.52,
    "prompt": (
        "Modern AAA motorsport paddock pit garage bay structure, front elevation, "
        "wide carbon-and-crimson racing canopy roof with structural trusses, "
        "rolled brushed steel shutter door frame, stacked tire racks and red tool cabinets inside the bay, "
        "overhead telemetry light bars and telemetry screen masts, "
        "centered, "
        "isolated on a pure solid flat white #FFFFFF studio background, even studio lighting, no pedestal, no floor shadow, no text"
    ),
},
{
    "id": "catacomb_altar_3d",
    "kind": "landmark",
    "target_height": 6.2,
    "target_tris": 8500,
    "seed": 6803,
    "back_rgb": (74, 70, 78),
    "hair_rgb": (164, 96, 214),
    "roughness": 0.62,
    "metallic": 0.30,
    "prompt": (
        "Dark Souls gothic carved stone cathedral shrine altar structure, front elevation, "
        "massive weathered grey stone masonry plinth with carved ribbed relief, "
        "giant glowing faceted amethyst crystal suspended between cracked stone rib arches, "
        "paired iron braziers with amber flame bowls flanking the altar, "
        "centered, "
        "isolated on a pure solid flat white #FFFFFF studio background, even studio lighting, no pedestal, no floor shadow, no text"
    ),
},
{
    "id": "fantasy_village_cottage_3d",
    "kind": "landmark",
    "target_height": 6.4,
    "target_tris": 8500,
    "seed": 6804,
    "back_rgb": (104, 100, 94),
    "hair_rgb": (66, 78, 104),
    "roughness": 0.66,
    "metallic": 0.10,
    "prompt": (
        "Stylized AAA medieval fantasy timber-framed stone cottage house, front elevation, "
        "Genshin Impact and Witcher 3 art direction, "
        "steep slate shingle gabled roof with carved bargeboards, tall stone chimney with mortar detail, "
        "warm glowing leaded glass windows, exposed dark oak timber framing over pale stone walls, "
        "small wooden porch with plank steps, "
        "centered, "
        "isolated on a pure solid flat white #FFFFFF studio background, even studio lighting, no pedestal, no floor shadow, no text"
    ),
},
{
    "id": "neon_megatower_3d",
    "kind": "landmark",
    "target_height": 26.0,
    "target_tris": 12000,
    "seed": 7101,
    "back_rgb": (28, 30, 44),
    "hair_rgb": (255, 64, 196),
    "roughness": 0.34,
    "metallic": 0.72,
    "prompt": (
        "Cyberpunk AAA neon megatower skyscraper structure, front elevation, "
        "Blade Runner 2049 and Cyberpunk 2077 art direction, "
        "towering dark chrome-alloy arcology spire with stacked setback tiers, "
        "giant glowing magenta holographic advertisement panels and cyan neon strip lighting, "
        "cantilevered sky-lobby rings with glass observation decks, "
        "centered, "
        "isolated on a pure solid flat white #FFFFFF studio background, even studio lighting, no pedestal, no floor shadow, no text"
    ),
},
{
    "id": "neon_cyber_clinic_3d",
    "kind": "landmark",
    "target_height": 7.2,
    "target_tris": 12000,
    "seed": 7102,
    "back_rgb": (232, 236, 240),
    "hair_rgb": (0, 229, 255),
    "roughness": 0.42,
    "metallic": 0.55,
    "prompt": (
        "Futuristic AAA cyberpunk street clinic storefront building, front elevation, "
        "massive white panelled modular facade with brushed titanium trim, "
        "huge glowing cyan cross medical hologram sign, "
        "sliding glass entrance with internal scan-room light spill, "
        "rooftop HVAC cluster with neon piping, "
        "centered, "
        "isolated on a pure solid flat white #FFFFFF studio background, even studio lighting, no pedestal, no floor shadow, no text"
    ),
},
{
    "id": "neon_street_arch_3d",
    "kind": "landmark",
    "target_height": 8.5,
    "target_tris": 10000,
    "seed": 7103,
    "back_rgb": (36, 38, 52),
    "hair_rgb": (157, 78, 255),
    "roughness": 0.38,
    "metallic": 0.80,
    "prompt": (
        "Cyberpunk AAA neon street arch gateway structure, front elevation, "
        "wide roadway-spanning gantry arch of dark gunmetal plating, "
        "dual vertical violet neon light columns with animated glyph strips, "
        "overhead cable trusses and hanging holographic marker beacons, "
        "graffiti-etched maintenance panels at the base, "
        "centered, "
        "isolated on a pure solid flat white #FFFFFF studio background, even studio lighting, no pedestal, no floor shadow, no text"
    ),
},
{
    "id": "zen_machiya_teahouse_3d",
    "kind": "landmark",
    "target_height": 5.8,
    "target_tris": 12000,
    "seed": 7201,
    "back_rgb": (112, 78, 56),
    "hair_rgb": (255, 179, 203),
    "roughness": 0.74,
    "metallic": 0.04,
    "prompt": (
        "Traditional AAA Japanese wooden machiya teahouse building, front elevation, "
        "Ghost of Tsushima and Sekiro art direction, "
        "weathered dark cedar timber frame with plaster infill walls, "
        "sweeping kawara tile hip roof with carved bargeboards, "
        "sliding shoji paper screens and lattice wooden engawa porch, "
        "hanging paper lanterns at the entry, "
        "centered, "
        "isolated on a pure solid flat white #FFFFFF studio background, even studio lighting, no pedestal, no floor shadow, no text"
    ),
},
{
    "id": "zen_stone_lantern_3d",
    "kind": "landmark",
    "target_height": 2.4,
    "target_tris": 8000,
    "seed": 7202,
    "back_rgb": (148, 146, 140),
    "hair_rgb": (255, 196, 110),
    "roughness": 0.86,
    "metallic": 0.02,
    "prompt": (
        "Traditional AAA Japanese stone garden lantern toro structure, front elevation, "
        "carved weathered granite with moss-lichen weathering in the crevices, "
        "hexagonal chunuro fire chamber with warm glowing amber candle light inside, "
        "curved lotus-roof cap with carved dragon finial, "
        "octagonal stepped base plinth, "
        "centered, "
        "isolated on a pure solid flat white #FFFFFF studio background, even studio lighting, no pedestal, no floor shadow, no text"
    ),
},
{
    "id": "zen_sakura_tree_3d",
    "kind": "landmark",
    "target_height": 8.2,
    "target_tris": 10000,
    "seed": 7203,
    "back_rgb": (94, 70, 58),
    "hair_rgb": (255, 183, 213),
    "roughness": 0.80,
    "metallic": 0.00,
    "prompt": (
        "Stylized AAA sacred sakura cherry blossom tree, front elevation, "
        "Genshin Impact and Zelda BotW art direction, "
        "gnarled twisting dark branches with carved bark detail, "
        "full voluminous canopy of layered pink blossom clusters with drifting petal accents, "
        "flared root buttresses at the base, "
        "centered, "
        "isolated on a pure solid flat white #FFFFFF studio background, even studio lighting, no pedestal, no floor shadow, no text"
    ),
},
{
    "id": "speedway_start_gantry_3d",
    "kind": "landmark",
    "target_height": 9.0,
    "target_tris": 10000,
    "seed": 7301,
    "back_rgb": (48, 50, 58),
    "hair_rgb": (255, 210, 60),
    "roughness": 0.40,
    "metallic": 0.68,
    "prompt": (
        "Racing AAA motorsport start-line gantry structure, front elevation, "
        "Forza Horizon and Need for Speed art direction, "
        "wide steel truss span painted matte charcoal with hazard-yellow chevrons, "
        "illuminated starting-lights pod with red amber green matrix lamps, "
        "side-mounted timing tower cabinets and sponsor sign plates, "
        "bolted track-rail footing plates, "
        "centered, "
        "isolated on a pure solid flat white #FFFFFF studio background, even studio lighting, no pedestal, no floor shadow, no text"
    ),
},
{
    "id": "speedway_grandstand_3d",
    "kind": "landmark",
    "target_height": 9.5,
    "target_tris": 12000,
    "seed": 7302,
    "back_rgb": (222, 224, 228),
    "hair_rgb": (255, 94, 58),
    "roughness": 0.52,
    "metallic": 0.35,
    "prompt": (
        "Racing AAA motorsport grandstand spectator structure, three-quarter elevation, "
        "white precast concrete tiered seating ramps with steel railings, "
        "cantilevered roof canopy on tubular steel columns, "
        "orange-and-white barrier skirting and stair towers, "
        "broadcast camera platforms and dugout bays at ground level, "
        "centered, "
        "isolated on a pure solid flat white #FFFFFF studio background, even studio lighting, no pedestal, no floor shadow, no text"
    ),
},
{
    "id": "speedway_palm_tree_3d",
    "kind": "landmark",
    "target_height": 10.5,
    "target_tris": 8000,
    "seed": 7303,
    "back_rgb": (128, 102, 76),
    "hair_rgb": (96, 176, 82),
    "roughness": 0.76,
    "metallic": 0.00,
    "prompt": (
        "Stylized AAA coastal palm tree, front elevation, "
        "Forza Horizon sunset-coast art direction, "
        "tall segmented ringed trunk with carved fibrous bark, "
        "crown of eight arching fronds with layered leaflet blades, "
        "cluster of coconut husks at the crown, flared basal swell, "
        "centered, "
        "isolated on a pure solid flat white #FFFFFF studio background, even studio lighting, no pedestal, no floor shadow, no text"
    ),
},
{
    "id": "catacomb_gothic_pillar_3d",
    "kind": "landmark",
    "target_height": 10.0,
    "target_tris": 8000,
    "seed": 7401,
    "back_rgb": (88, 84, 92),
    "hair_rgb": (120, 90, 160),
    "roughness": 0.84,
    "metallic": 0.08,
    "prompt": (
        "Dark fantasy AAA gothic catacomb stone pillar column, front elevation, "
        "Dark Souls and Elden Ring art direction, "
        "soaring clustered shaft of weathered grey limestone with carved rib mouldings, "
        "crypt-keeper rune bands glowing faint violet in the chisel grooves, "
        "cracked capital with skeletal gargoyle corbels, mossy plinth base, "
        "centered, "
        "isolated on a pure solid flat white #FFFFFF studio background, even studio lighting, no pedestal, no floor shadow, no text"
    ),
},
{
    "id": "catacomb_ruined_arch_3d",
    "kind": "landmark",
    "target_height": 8.0,
    "target_tris": 10000,
    "seed": 7402,
    "back_rgb": (96, 90, 86),
    "hair_rgb": (180, 140, 90),
    "roughness": 0.88,
    "metallic": 0.05,
    "prompt": (
        "Dark fantasy AAA ruined gothic catacomb archway, front elevation, "
        "lancemen-pointed stone arch of broken crypt masonry, "
        "one collapsed jamb with rubble spill and exposed rebar-like root tendrils, "
        "iron grave-gate hinge stubs and carved mourner relief frieze, "
        "damp stone staining and lichen patches, "
        "centered, "
        "isolated on a pure solid flat white #FFFFFF studio background, even studio lighting, no pedestal, no floor shadow, no text"
    ),
},
{
    "id": "catacomb_iron_brazier_3d",
    "kind": "landmark",
    "target_height": 2.3,
    "target_tris": 8000,
    "seed": 7403,
    "back_rgb": (52, 48, 50),
    "hair_rgb": (255, 148, 52),
    "roughness": 0.56,
    "metallic": 0.85,
    "prompt": (
        "Dark fantasy AAA wrought-iron catacomb brazier stand, front elevation, "
        "triple-clawed tripod legs of blackened iron with riveted band joints, "
        "soot-stained bowl cage holding glowing orange coals and rising ember shards, "
        "skull-relief medallion on the central column knot, "
        "weighted stone foot pads, "
        "centered, "
        "isolated on a pure solid flat white #FFFFFF studio background, even studio lighting, no pedestal, no floor shadow, no text"
    ),
},
{
    "id": "fantasy_watchtower_3d",
    "kind": "landmark",
    "target_height": 14.0,
    "target_tris": 12000,
    "seed": 7501,
    "back_rgb": (120, 116, 110),
    "hair_rgb": (70, 110, 160),
    "roughness": 0.70,
    "metallic": 0.12,
    "prompt": (
        "Stylized AAA medieval fantasy frontier watchtower, front elevation, "
        "Zelda Breath of the Wild and Dragon Age art direction, "
        "tapered stone-and-timber tower with corbelled observation balcony, "
        "steep blue-slate conical roof with weathervane spike, "
        "external plank stair and rope railings, "
        "hanging iron banner brackets and arrow-slit shutters, "
        "centered, "
        "isolated on a pure solid flat white #FFFFFF studio background, even studio lighting, no pedestal, no floor shadow, no text"
    ),
},
{
    "id": "fantasy_oak_tree_3d",
    "kind": "landmark",
    "target_height": 9.0,
    "target_tris": 10000,
    "seed": 7502,
    "back_rgb": (98, 76, 54),
    "hair_rgb": (82, 140, 70),
    "roughness": 0.82,
    "metallic": 0.00,
    "prompt": (
        "Stylized AAA ancient fantasy oak tree, front elevation, "
        "Genshin Impact and World of Warcraft art direction, "
        "massive gnarled trunk with deep carved bark furrows and hollow knothole, "
        "broad rounded canopy of layered lush green leaf clusters with golden light dappling, "
        "exposed buttress roots and a mossy climbing vine, "
        "centered, "
        "isolated on a pure solid flat white #FFFFFF studio background, even studio lighting, no pedestal, no floor shadow, no text"
    ),
},
{
    "id": "fantasy_stone_arch_3d",
    "kind": "landmark",
    "target_height": 7.5,
    "target_tris": 10000,
    "seed": 7503,
    "back_rgb": (134, 128, 118),
    "hair_rgb": (96, 150, 96),
    "roughness": 0.78,
    "metallic": 0.04,
    "prompt": (
        "Stylized AAA fantasy frontier stone arch monument, front elevation, "
        "two weathered sandstone pillars with chiselled band courses, "
        "semicircular keystone arch with carved hero-relief frieze, "
        "vines trailing over the crown and lichen in the joints, "
        "stepped rubble footings, "
        "centered, "
        "isolated on a pure solid flat white #FFFFFF studio background, even studio lighting, no pedestal, no floor shadow, no text"
    ),
},
{
    "id": "sw_coffee_cart_01",
    "kind": "prop",
    "target_height": 2.3,
    "target_tris": 14000,
    "seed": 7601,
    "back_rgb": (118, 84, 58),
    "hair_rgb": (196, 134, 72),
    "roughness": 0.48,
    "metallic": 0.34,
    "prompt": (
        "Stylized AAA artisan espresso and matcha coffee cart, centered front elevation, "
        "warm oak counter on spoked brass wheels, gleaming copper dual-group espresso machine, "
        "stacked ceramic cups and cream-and-forest-green striped canvas canopy awning, "
        "isolated on a pure solid flat white #FFFFFF studio background, even studio lighting, no pedestal, no floor shadow, no text"
    ),
},
{
    "id": "sw_task_board_01",
    "kind": "prop",
    "target_height": 2.1,
    "target_tris": 12000,
    "seed": 7602,
    "back_rgb": (108, 86, 66),
    "hair_rgb": (228, 196, 98),
    "roughness": 0.42,
    "metallic": 0.28,
    "prompt": (
        "Stylized AAA modern design studio rolling whiteboard and walnut sprint pinboard, centered front elevation, "
        "solid walnut wood frame on matte brushed aluminum caster stand, magnetic marker tray, "
        "neatly arranged pastel geometric sticky-note blocks (no legible letters), "
        "isolated on a pure solid flat white #FFFFFF studio background, even studio lighting, no pedestal, no floor shadow, no text"
    ),
},
{
    "id": "sw_vintage_car_01",
    "kind": "vehicle",
    "target_height": 1.75,
    "target_tris": 18000,
    "seed": 7603,
    "back_rgb": (206, 162, 58),
    "hair_rgb": (24, 42, 78),
    "roughness": 0.24,
    "metallic": 0.72,
    "prompt": (
        "Stylized AAA classic 1930s gold-and-midnight-navy vintage roadster coupe, centered side-three-quarter elevation, "
        "Forza Horizon craft quality, vertical chrome radiator grille, spoked wire wheels with whitewall tires, "
        "tufted saddle-leather bench seat, polished brass headlamps and running boards, "
        "isolated on a pure solid flat white #FFFFFF studio background, even studio lighting, no pedestal, no floor shadow, no text"
    ),
},
{
    "id": "sw_statue_founder_01",
    "kind": "landmark",
    "target_height": 2.8,
    "target_tris": 16000,
    "seed": 7604,
    "back_rgb": (96, 86, 68),
    "hair_rgb": (212, 174, 92),
    "roughness": 0.36,
    "metallic": 0.76,
    "prompt": (
        "Stylized AAA bronze-and-marble visionary founder monument statue, centered front elevation, "
        "patinated cast bronze robed inventor standing on a carved travertine stepped plinth, "
        "holding a gleaming golden brass astrolabe sphere aloft, crisp drapery folds, "
        "isolated on a pure solid flat white #FFFFFF studio background, even studio lighting, no pedestal, no floor shadow, no text"
    ),
},
{
    "id": "sw_step_seating_01",
    "kind": "landmark",
    "target_height": 2.2,
    "target_tris": 14000,
    "seed": 7605,
    "back_rgb": (146, 114, 82),
    "hair_rgb": (64, 96, 134),
    "roughness": 0.62,
    "metallic": 0.14,
    "prompt": (
        "Stylized AAA tiered cedar-and-architectural-concrete amphitheater presentation steps, centered front elevation, "
        "four wide warm cedar bench tiers with recessed amber LED strip accents and navy woven seat cushions, "
        "sleek cantilevered side planters, "
        "isolated on a pure solid flat white #FFFFFF studio background, even studio lighting, no pedestal, no floor shadow, no text"
    ),
},
{
    "id": "sw_standing_table_01",
    "kind": "prop",
    "target_height": 1.15,
    "target_tris": 12000,
    "seed": 7606,
    "back_rgb": (104, 74, 52),
    "hair_rgb": (78, 178, 214),
    "roughness": 0.44,
    "metallic": 0.36,
    "prompt": (
        "Stylized AAA walnut-and-brushed-steel startup collaboration standing desk, centered front elevation, "
        "thick chamfered dark walnut tabletop on sculpted twin brushed-steel trestle legs, "
        "minimalist glass holographic tablet dock and stitched leather notebook resting neatly on top, "
        "isolated on a pure solid flat white #FFFFFF studio background, even studio lighting, no pedestal, no floor shadow, no text"
    ),
},
{
    "id": "sw_round_table_01",
    "kind": "prop",
    "target_height": 1.05,
    "target_tris": 12000,
    "seed": 7607,
    "back_rgb": (132, 98, 68),
    "hair_rgb": (184, 152, 92),
    "roughness": 0.48,
    "metallic": 0.22,
    "prompt": (
        "Stylized AAA mid-century modern round white-oak mentor table with four curved bentwood chairs, centered front elevation, "
        "tapered brass-ferrule legs, stoneware espresso carafe and two cups centered on the tabletop, "
        "isolated on a pure solid flat white #FFFFFF studio background, even studio lighting, no pedestal, no floor shadow, no text"
    ),
},
{
    "id": "sw_armchair_01",
    "kind": "prop",
    "target_height": 1.1,
    "target_tris": 12000,
    "seed": 7608,
    "back_rgb": (136, 78, 46),
    "hair_rgb": (186, 152, 88),
    "roughness": 0.50,
    "metallic": 0.24,
    "prompt": (
        "Stylized AAA sculpted cognac-leather lounge armchair, centered front elevation, "
        "curved molded walnut plywood outer shell, plush channel-tufted warm caramel leather cushions, "
        "slender brushed-brass four-star swivel base, "
        "isolated on a pure solid flat white #FFFFFF studio background, even studio lighting, no pedestal, no floor shadow, no text"
    ),
},
{
    "id": "sw_string_lights_4m",
    "kind": "prop",
    "target_height": 1.8,
    "target_tris": 10000,
    "seed": 7609,
    "back_rgb": (54, 58, 66),
    "hair_rgb": (250, 206, 110),
    "roughness": 0.38,
    "metallic": 0.65,
    "prompt": (
        "Stylized AAA wrought-iron courtyard festoon lantern archway, centered front elevation, "
        "two slender scrolled dark iron posts connected by a graceful catenary cable hung with warm amber glass Edison globe bulbs, "
        "isolated on a pure solid flat white #FFFFFF studio background, even studio lighting, no pedestal, no floor shadow, no text"
    ),
},
{
    "id": "sw_planter_box_01",
    "kind": "prop",
    "target_height": 1.25,
    "target_tris": 12000,
    "seed": 7610,
    "back_rgb": (118, 86, 58),
    "hair_rgb": (74, 148, 88),
    "roughness": 0.56,
    "metallic": 0.28,
    "prompt": (
        "Stylized AAA architectural cedar-and-brass startup mailbox and planter pedestal, centered front elevation, "
        "fluted vertical cedar slats with brushed-brass mail slot bezel and glowing cyan status gem on one side, "
        "lush green maidenhair ferns cascading from an integrated stone planter basin beside it, "
        "isolated on a pure solid flat white #FFFFFF studio background, even studio lighting, no pedestal, no floor shadow, no text"
    ),
},
{
    "id": "sw_plant_tall_01",
    "kind": "prop",
    "target_height": 1.8,
    "target_tris": 14000,
    "seed": 7611,
    "back_rgb": (64, 128, 72),
    "hair_rgb": (214, 198, 174),
    "roughness": 0.54,
    "metallic": 0.04,
    "prompt": (
        "Stylized AAA sculpted glazed terracotta floor planter with a lush tall tropical monstera plant, centered front elevation, "
        "ribbed cream-and-sandstone ceramic pot on a short walnut wood plant stand, "
        "rich glossy fenestrated emerald green leaves with crisp natural veining, "
        "isolated on a pure solid flat white #FFFFFF studio background, even studio lighting, no pedestal, no floor shadow, no text"
    ),
},
{
    "id": "sw_gazebo_01",
    "kind": "landmark",
    "target_height": 4.2,
    "target_tris": 16000,
    "seed": 7612,
    "back_rgb": (132, 98, 70),
    "hair_rgb": (146, 206, 232),
    "roughness": 0.42,
    "metallic": 0.26,
    "prompt": (
        "Stylized AAA sunlit glass-and-cedar soundproof mentor pod pavilion, centered front elevation, "
        "curved acoustic glass walls framed in warm slatted cedar timber, cantilevered louvered pergola roof, "
        "glowing pendant lantern and two lounge chairs visible inside, "
        "isolated on a pure solid flat white #FFFFFF studio background, even studio lighting, no pedestal, no floor shadow, no text"
    ),
},
{
    "id": "sw_library_atrium_01",
    "kind": "landmark",
    "target_height": 4.8,
    "target_tris": 18000,
    "seed": 7613,
    "back_rgb": (148, 86, 68),
    "hair_rgb": (176, 146, 94),
    "roughness": 0.58,
    "metallic": 0.22,
    "prompt": (
        "Stylized AAA modern brick-and-glass founder playbook library pavilion, centered front elevation, "
        "warm terracotta brick pilasters framing tall arched mullion windows with warm-lit bookshelves inside, "
        "patinated copper standing-seam cornice roof and granite entry steps, "
        "isolated on a pure solid flat white #FFFFFF studio background, even studio lighting, no pedestal, no floor shadow, no text"
    ),
},
{
    "id": "sw_computing_wings_01",
    "kind": "landmark",
    "target_height": 6.5,
    "target_tris": 18000,
    "seed": 7614,
    "back_rgb": (146, 134, 122),
    "hair_rgb": (118, 178, 214),
    "roughness": 0.44,
    "metallic": 0.34,
    "prompt": (
        "Stylized AAA contemporary cantilevered glass-and-terracotta innovation campus hall, centered front elevation, "
        "stepped glass atrium facade with vertical bronze sun-louvers, planted terrace balconies, "
        "and sleek rooftop timber pergola, "
        "isolated on a pure solid flat white #FFFFFF studio background, even studio lighting, no pedestal, no floor shadow, no text"
    ),
},
{
    "id": "sw_clock_tower_01",
    "kind": "landmark",
    "target_height": 5.5,
    "target_tris": 16000,
    "seed": 7615,
    "back_rgb": (132, 114, 88),
    "hair_rgb": (228, 186, 86),
    "roughness": 0.38,
    "metallic": 0.52,
    "prompt": (
        "Stylized AAA gilded glass-and-limestone startup trophy tower monument, centered front elevation, "
        "slender fluted stone tower with illuminated gold-rimmed clock dial near the crown and a recessed glass trophy alcove at the base "
        "displaying gleaming golden cups, "
        "isolated on a pure solid flat white #FFFFFF studio background, even studio lighting, no pedestal, no floor shadow, no text"
    ),
},
{
    "id": "sw_picnic_table_01",
    "kind": "prop",
    "target_height": 1.0,
    "target_tris": 12000,
    "seed": 7616,
    "back_rgb": (138, 98, 66),
    "hair_rgb": (56, 66, 78),
    "roughness": 0.58,
    "metallic": 0.24,
    "prompt": (
        "Stylized AAA handcrafted slatted cedar campus courtyard picnic table, centered front elevation, "
        "warm oiled cedar plank tabletop and attached benches supported by clean charcoal powder-coated steel A-frame legs, "
        "isolated on a pure solid flat white #FFFFFF studio background, even studio lighting, no pedestal, no floor shadow, no text"
    ),
},
{
    "id": "sw_stool_01",
    "kind": "prop",
    "target_height": 1.1,
    "target_tris": 12000,
    "seed": 7617,
    "back_rgb": (106, 74, 52),
    "hair_rgb": (244, 178, 72),
    "roughness": 0.38,
    "metallic": 0.46,
    "prompt": (
        "Stylized AAA retro-modern walnut-and-brass hi-fi studio jukebox turntable console, centered front elevation, "
        "fluted walnut cabinet on tapered brass-tipped legs, vinyl platter on top, woven acoustic speaker grille, "
        "and warm glowing amber vacuum equalizer tubes, "
        "isolated on a pure solid flat white #FFFFFF studio background, even studio lighting, no pedestal, no floor shadow, no text"
    ),
},]


class HunyuanFactorySafetyError(ValueError):
    """Raised when a forbidden GPU-1 device/path or frozen baseline file is passed."""


def assert_safe_target(value: str | Path) -> str:
    s = str(value)
    low = s.lower()
    for tok in FORBIDDEN_GPU1_TOKENS:
        if tok in low:
            raise HunyuanFactorySafetyError(f"Refusing forbidden GPU-1 target {s!r}")
    if Path(s).name in FROZEN_BASELINES:
        raise HunyuanFactorySafetyError(f"Refusing frozen baseline file {s!r}")
    return s


def remove_white_studio_background(rgb_img: Image.Image, thresh: int = 236) -> tuple[Image.Image, tuple[int, int, int, int]]:
    """Flood-fill remove pure white studio background from image borders and return RGBA + tight bbox."""
    arr = np.asarray(rgb_img.convert("RGB"), dtype=np.uint8)
    h, w, _ = arr.shape
    is_white = (arr[:, :, 0] >= thresh) & (arr[:, :, 1] >= thresh) & (arr[:, :, 2] >= thresh)
    # Include soft neutral-gray studio floor shadows in the bottom 12% of the image
    min_c = arr.min(axis=2)
    max_c = arr.max(axis=2)
    is_shadow = np.zeros((h, w), dtype=bool)
    bottom = int(h * 0.88)
    is_shadow[bottom:] = (min_c[bottom:] >= 132) & ((max_c[bottom:] - min_c[bottom:]) <= 14)
    is_bg = is_white | is_shadow
    bg = np.zeros((h, w), dtype=bool)
    # Seed BFS from all 4 image edges
    stack: list[tuple[int, int]] = []
    for x in range(w):
        if is_bg[0, x]:
            bg[0, x] = True
            stack.append((0, x))
        if is_bg[h - 1, x]:
            bg[h - 1, x] = True
            stack.append((h - 1, x))
    for y in range(h):
        if is_bg[y, 0] and not bg[y, 0]:
            bg[y, 0] = True
            stack.append((y, 0))
        if is_bg[y, w - 1] and not bg[y, w - 1]:
            bg[y, w - 1] = True
            stack.append((y, w - 1))
    while stack:
        cy, cx = stack.pop()
        for ny, nx in ((cy - 1, cx), (cy + 1, cx), (cy, cx - 1), (cy, cx + 1)):
            if 0 <= ny < h and 0 <= nx < w and not bg[ny, nx] and is_bg[ny, nx]:
                bg[ny, nx] = True
                stack.append((ny, nx))

    alpha = np.where(bg, 0, 255).astype(np.uint8)
    # Soft 1px edge feathering
    alpha_img = Image.fromarray(alpha, mode="L").filter(ImageFilter.GaussianBlur(radius=0.8))
    rgba = Image.merge("RGBA", (*rgb_img.convert("RGB").split(), alpha_img))
    ys, xs = np.where(~bg)
    if xs.size == 0 or ys.size == 0:
        bbox = (0, 0, w, h)
    else:
        bbox = (int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1)
    return rgba, bbox


def _tight_crop_studio_rgb(im: Image.Image, thresh: int = 235) -> Image.Image:
    """Edge-connected flood-fill crop away the solid studio margin.

    Uses chroma/luma criteria: marks ANY pixel as background if
    (chroma <= 24 AND luma > 170) OR (in bottom 16% AND chroma <= 20 AND luma > 105)
    where chroma = max(r,g,b) - min(r,g,b) and luma = mean(r,g,b).

    Flood-fills from all 4 borders, then crops to the tight foreground bbox.
    Finally fills ALL remaining background pixels inside the crop using exact
    nearest-neighbor foreground pixels (scipy.ndimage.distance_transform_edt with
    pure-numpy BFS fallback) so 0 background pixels remain.

    Returns ``im.crop((x0, y0, x1, y1))`` around the foreground bbox (no pad).
    If the flood-fill finds no foreground (all-background image), the input is
    returned unchanged.
    """
    rgb = im.convert("RGB")
    arr = np.asarray(rgb, dtype=np.uint8)
    h, w, _ = arr.shape
    if h == 0 or w == 0:
        return im

    # Compute chroma and luma per spec
    arr_i16 = arr.astype(np.int16)
    chroma = arr_i16.max(axis=2) - arr_i16.min(axis=2)  # max(R,G,B) - min(R,G,B)
    luma = arr.astype(np.float32).mean(axis=2)           # mean(R,G,B)

    # Spec background criteria
    is_bg = (chroma <= 24) & (luma > 170)
    # Relaxed criteria for bottom 16% (floor shadow/gradient)
    bottom_start = int(h * 0.84)
    if bottom_start < h:
        is_bg[bottom_start:, :] |= (chroma[bottom_start:, :] <= 20) & (luma[bottom_start:, :] > 105)

    # Edge-connected flood-fill BFS from all 4 borders
    bg = np.zeros((h, w), dtype=bool)
    stack: list[tuple[int, int]] = []
    for x in range(w):
        if is_bg[0, x] and not bg[0, x]:
            bg[0, x] = True; stack.append((0, x))
        if is_bg[h - 1, x] and not bg[h - 1, x]:
            bg[h - 1, x] = True; stack.append((h - 1, x))
    for y in range(h):
        if is_bg[y, 0] and not bg[y, 0]:
            bg[y, 0] = True; stack.append((y, 0))
        if is_bg[y, w - 1] and not bg[y, w - 1]:
            bg[y, w - 1] = True; stack.append((y, w - 1))
    while stack:
        cy, cx = stack.pop()
        for ny, nx in ((cy - 1, cx), (cy + 1, cx), (cy, cx - 1), (cy, cx + 1)):
            if 0 <= ny < h and 0 <= nx < w and not bg[ny, nx] and is_bg[ny, nx]:
                bg[ny, nx] = True; stack.append((ny, nx))

    ys, xs = np.where(~bg)
    if xs.size == 0 or ys.size == 0:
        return im

    x0 = max(0, int(xs.min()))
    y0 = max(0, int(ys.min()))
    x1 = min(w, int(xs.max()) + 1)
    y1 = min(h, int(ys.max()) + 1)
    if x1 <= x0 or y1 <= y0:
        return im

    tight = rgb.crop((x0, y0, x1, y1))
    fg_mask = ~bg[y0:y1, x0:x1]
    if not fg_mask.any():
        return tight

    # Fill ALL remaining True (background) pixels inside the crop using
    # nearest-neighbor foreground pixels via distance transform.
    out = np.asarray(tight, dtype=np.uint8).copy()
    bg_crop = ~fg_mask  # True = background needs filling
    if not bg_crop.any():
        return Image.fromarray(out)

    try:
        from scipy.ndimage import distance_transform_edt
        # distance_transform_edt with return_indices gives exact nearest FG pixel
        _, (row_idx, col_idx) = distance_transform_edt(bg_crop, return_indices=True)
        out[bg_crop] = out[row_idx[bg_crop], col_idx[bg_crop]]
    except ImportError:
        # Pure-numpy BFS fallback: iteratively dilate FG into BG
        _bfs_fill_nearest(out, fg_mask)

    return Image.fromarray(out)


def _bfs_fill_nearest(out: np.ndarray, fg: np.ndarray) -> None:
    """Fill BG pixels in-place using iterative multi-directional dilation (pure numpy)."""
    h, w = fg.shape
    filled = fg.copy()
    for _ in range(max(h, w)):
        if filled.all():
            break
        newly = np.zeros_like(fg)
        for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            nbr_fg = np.roll(filled, shift=(dy, dx), axis=(0, 1))
            nbr_out = np.roll(out, shift=(dy, dx), axis=(0, 1))
            # Zero out wrap edges
            if dy == 1:
                nbr_fg[0, :] = False
            elif dy == -1:
                nbr_fg[-1, :] = False
            if dx == 1:
                nbr_fg[:, 0] = False
            elif dx == -1:
                nbr_fg[:, -1] = False
            take = nbr_fg & ~filled & ~newly
            if take.any():
                out[take] = nbr_out[take]
                newly |= take
        if not newly.any():
            break
        filled |= newly


def _erode_bool(mask: np.ndarray) -> np.ndarray:
    """Erode a boolean mask inward by 1 pixel (4-neighbor AND); border pixels become False."""
    eroded = mask.copy()
    h, w = mask.shape
    for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
        sh = np.roll(mask, shift=(dy, dx), axis=(0, 1))
        if dy == 1:
            sh[0, :] = False
        elif dy == -1:
            sh[-1, :] = False
        if dx == 1:
            sh[:, 0] = False
        elif dx == -1:
            sh[:, -1] = False
        eroded &= sh
    return eroded


def bleed_foreground_over_white(rgb_img: Image.Image, thresh: int = 232, passes: int = 320) -> Image.Image:
    """Iteratively dilate foreground colors outward into white studio background so UV edges have zero white fringe.

    Before dilating, large masks are eroded inward by 2 pixels (4-neighbor AND erosion) to strip
    the bright white anti-aliased halo around hair/shoulders; falls back to the original mask if
    erosion empties it. The dilation loop runs until fg.all() so ZERO pure-white studio
    background pixels remain anywhere in the atlas.
    """
    arr = np.asarray(rgb_img.convert("RGB"), dtype=np.uint8).copy()
    rgba, _ = remove_white_studio_background(rgb_img, thresh=thresh)
    fg = np.asarray(rgba.split()[-1], dtype=np.uint8) > 128
    # Strip the bright white anti-aliased halo: erode inward 2 px before dilating outward
    if int(fg.sum()) > 500:
        eroded = fg
        for _ in range(2):
            next_eroded = _erode_bool(eroded)
            if not next_eroded.any():
                break
            eroded = next_eroded
        if eroded.any():
            fg = eroded
    # Also fill any interior bright specular cutout hole surrounded by foreground
    for _ in range(passes):
        if fg.all():
            break
        cur = arr.copy()
        cur_fg = fg.copy()
        for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            sh_fg = np.roll(cur_fg, shift=(dy, dx), axis=(0, 1))
            if dy == 1:
                sh_fg[0, :] = False
            elif dy == -1:
                sh_fg[-1, :] = False
            if dx == 1:
                sh_fg[:, 0] = False
            elif dx == -1:
                sh_fg[:, -1] = False
            fill = (~fg) & sh_fg
            if fill.any():
                sh_rgb = np.roll(cur, shift=(dy, dx), axis=(0, 1))
                arr[fill] = sh_rgb[fill]
                fg[fill] = True
    return Image.fromarray(arr, mode="RGB")


def build_facial_morph_targets(pos: np.ndarray) -> list[tuple[str, np.ndarray]]:
    """Generate smooth glTF POSITION delta morph targets for blink and jaw_open.

    Targets front-facing head vertices (y_norm in head height bands, z > 0):
      - blink: y_norm in 0.87..0.93 -> gentle vertical eyelid squeeze.
      - jaw_open: y_norm in 0.81..0.865 -> smooth vertical jaw drop.
    """
    p = np.asarray(pos, dtype=np.float32)
    y = p[:, 1]
    ymin, ymax = float(y.min()), float(y.max())
    span = max(1e-6, ymax - ymin)
    y_norm = (y - ymin) / span
    z = p[:, 2]

    targets: list[tuple[str, np.ndarray]] = []

    # Blink: upper/lower eyelid squeeze, max vertical contraction ~0.006 units
    blink = np.zeros_like(p, dtype=np.float32)
    blink_mask = (y_norm >= 0.87) & (y_norm <= 0.93) & (z > 0)
    if np.any(blink_mask):
        # Smooth falloff: strongest at band center
        band_mid = 0.90
        falloff = np.clip(1.0 - np.abs(y_norm[blink_mask] - band_mid) / 0.03, 0.0, 1.0)
        # Vertical squeeze toward band center, slight inward z pull
        blink[blink_mask, 1] = -0.004 * falloff
        blink[blink_mask, 2] = -0.002 * falloff
    targets.append(("blink", blink))

    # Jaw open: smooth vertical drop below mouth, max ~0.018 units
    jaw = np.zeros_like(p, dtype=np.float32)
    jaw_mask = (y_norm >= 0.81) & (y_norm <= 0.865) & (z > 0)
    if np.any(jaw_mask):
        band_mid = 0.8375
        falloff = np.clip(1.0 - np.abs(y_norm[jaw_mask] - band_mid) / 0.0275, 0.0, 1.0)
        jaw[jaw_mask, 1] = -0.018 * falloff
        jaw[jaw_mask, 2] = -0.004 * falloff
    targets.append(("jaw_open", jaw))

    return targets


def _build_humanoid_atlas(
    front_bled: Image.Image,
    *,
    back_rgb: tuple[int, int, int],
    hair_rgb: tuple[int, int, int],
    back_crop: Image.Image | None = None,
) -> tuple[bytes, bytes]:
    """Create a 2048x2048 4-quadrant PBR UV atlas:
    - TL (0..1024, 0..1024): Crisp 1024x1024 front body/armor
    - TR (1024..2048, 0..1024): Real Z-Image-Turbo back-view cloak/armor/hair
    - BL (0..1024, 1024..2048): 4x super-resolved 1024x1024 front face & head island
    - BR (1024..2048, 1024..2048): Dedicated 1024x1024 back-of-head hair detail
    """
    atlas = Image.new("RGB", (2048, 2048), back_rgb)
    f_rgb = front_bled.convert("RGB")
    fw, fh = f_rgb.size
    # TL: full front body
    f_body = f_rgb.resize((1024, 1024), Image.Resampling.LANCZOS)
    f_body = f_body.filter(ImageFilter.UnsharpMask(radius=1.2, percent=65, threshold=2))
    atlas.paste(f_body, (0, 0))

    # BL: dedicated 4x super-resolved front head & face (x in [0.18, 0.82], y in [0.00, 0.30])
    hx0, hx1 = int(fw * 0.18), max(int(fw * 0.18) + 4, int(fw * 0.82))
    hy1 = max(4, int(fh * 0.30))
    f_head = f_rgb.crop((hx0, 0, hx1, hy1)).resize((1024, 1024), Image.Resampling.LANCZOS)
    f_head = f_head.filter(ImageFilter.UnsharpMask(radius=1.4, percent=85, threshold=2))
    atlas.paste(f_head, (0, 1024))

    if back_crop is not None:
        b_bled = bleed_foreground_over_white(back_crop, thresh=232, passes=320).convert("RGB")
        bw, bh = b_bled.size
        b_body = b_bled.resize((1024, 1024), Image.Resampling.LANCZOS)
        b_body = b_body.filter(ImageFilter.UnsharpMask(radius=1.1, percent=55, threshold=2))
        atlas.paste(b_body, (1024, 0))
        bhx0, bhx1 = int(bw * 0.18), max(int(bw * 0.18) + 4, int(bw * 0.82))
        bhy1 = max(4, int(bh * 0.30))
        b_head = b_bled.crop((bhx0, 0, bhx1, bhy1)).resize((1024, 1024), Image.Resampling.LANCZOS)
        b_head = b_head.filter(ImageFilter.UnsharpMask(radius=1.1, percent=55, threshold=2))
        atlas.paste(b_head, (1024, 1024))
    else:
        dr = ImageDraw.Draw(atlas)
        dr.rectangle([1024, 0, 2048, 240], fill=hair_rgb)
        dr.rectangle([1024, 240, 2048, 820], fill=back_rgb)
        boot = tuple(max(12, int(c * 0.42)) for c in back_rgb)
        dr.rectangle([1024, 820, 2048, 1024], fill=boot)
        dr.rectangle([1024, 1024, 2048, 2048], fill=hair_rgb)

    alb_buf = io.BytesIO()
    atlas.save(alb_buf, format="JPEG", quality=92, optimize=True)
    nrm_bytes = _derive_normal_png(atlas, strength=1.35, fmt="JPEG", quality=85)
    return alb_buf.getvalue(), nrm_bytes


def build_front_back_atlas(
    front_crop: Image.Image,
    *,
    back_rgb: tuple[int, int, int],
    hair_rgb: tuple[int, int, int],
    is_vehicle: bool = False,
    back_crop: Image.Image | None = None,
    is_humanoid: bool = False,
    fmt: str = "WEBP",
    return_mr: bool = False,
) -> tuple[bytes, bytes] | tuple[bytes, bytes, bytes]:
    """Create a crisp 2048x1024 (vehicle/landmark) or 2048x2048 4-quadrant (humanoid) PBR atlas.

    Args:
      fmt: "WEBP" (default, quality 82 albedo / 80 normal) or "JPEG" (legacy, q92 / q85).
      return_mr: when True, also return a 1024x1024 metallic-roughness WebP map as third element.
    """
    bled = bleed_foreground_over_white(front_crop, thresh=232, passes=320)

    if is_humanoid:
        atlas, alb_bytes, nrm_bytes = _build_humanoid_atlas_v2(
            bled, back_rgb=back_rgb, hair_rgb=hair_rgb, back_crop=back_crop, fmt=fmt
        )
    else:
        atlas, alb_bytes, nrm_bytes = _build_vehicle_atlas_v2(
            bled, back_rgb=back_rgb, hair_rgb=hair_rgb, is_vehicle=is_vehicle, fmt=fmt
        )

    if return_mr:
        mr_bytes = derive_pbr_metallic_roughness_webp(atlas, base_roughness=0.46, base_metallic=0.32, is_humanoid=is_humanoid)
        return alb_bytes, nrm_bytes, mr_bytes
    return alb_bytes, nrm_bytes


def _save_webp(img: Image.Image, quality: int = 82) -> bytes:
    buf = io.BytesIO()
    img.save(buf, format="WEBP", quality=quality, method=4)
    return buf.getvalue()


def _build_humanoid_atlas_v2(
    front_bled: Image.Image,
    *,
    back_rgb: tuple[int, int, int],
    hair_rgb: tuple[int, int, int],
    back_crop: Image.Image | None = None,
    fmt: str = "WEBP",
) -> tuple[Image.Image, bytes, bytes]:
    """2048x2048 humanoid PBR atlas; returns (atlas_image, albedo_bytes, normal_bytes)."""
    atlas = Image.new("RGB", (2048, 2048), back_rgb)
    f_rgb = front_bled.convert("RGB")
    fw, fh = f_rgb.size
    f_body = f_rgb.resize((1024, 1024), Image.Resampling.LANCZOS)
    f_body = f_body.filter(ImageFilter.UnsharpMask(radius=1.2, percent=65, threshold=2))
    atlas.paste(f_body, (0, 0))

    hx0, hx1 = int(fw * 0.18), max(int(fw * 0.18) + 4, int(fw * 0.82))
    hy1 = max(4, int(fh * 0.30))
    f_head = f_rgb.crop((hx0, 0, hx1, hy1)).resize((1024, 1024), Image.Resampling.LANCZOS)
    f_head = f_head.filter(ImageFilter.UnsharpMask(radius=1.4, percent=85, threshold=2))
    atlas.paste(f_head, (0, 1024))

    if back_crop is not None:
        b_bled = bleed_foreground_over_white(back_crop, thresh=232, passes=320).convert("RGB")
        bw, bh = b_bled.size
        b_body = b_bled.resize((1024, 1024), Image.Resampling.LANCZOS)
        b_body = b_body.filter(ImageFilter.UnsharpMask(radius=1.1, percent=55, threshold=2))
        atlas.paste(b_body, (1024, 0))
        bhx0, bhx1 = int(bw * 0.18), max(int(bw * 0.18) + 4, int(bw * 0.82))
        bhy1 = max(4, int(bh * 0.30))
        b_head = b_bled.crop((bhx0, 0, bhx1, bhy1)).resize((1024, 1024), Image.Resampling.LANCZOS)
        b_head = b_head.filter(ImageFilter.UnsharpMask(radius=1.1, percent=55, threshold=2))
        atlas.paste(b_head, (1024, 1024))
    else:
        dr = ImageDraw.Draw(atlas)
        dr.rectangle([1024, 0, 2048, 240], fill=hair_rgb)
        dr.rectangle([1024, 240, 2048, 820], fill=back_rgb)
        boot = tuple(max(12, int(c * 0.42)) for c in back_rgb)
        dr.rectangle([1024, 820, 2048, 1024], fill=boot)
        dr.rectangle([1024, 1024, 2048, 2048], fill=hair_rgb)

    alb_q = 82 if fmt.upper() == "WEBP" else 92
    nrm_q = 80 if fmt.upper() == "WEBP" else 85
    nrm_fmt = "WEBP" if fmt.upper() == "WEBP" else "JPEG"
    alb_bytes = _save_webp(atlas, alb_q) if fmt.upper() == "WEBP" else _save_jpeg(atlas, alb_q)
    nrm_bytes = _derive_normal_png(atlas, strength=1.35, fmt=nrm_fmt, quality=nrm_q)
    return atlas, alb_bytes, nrm_bytes


def _build_vehicle_atlas_v2(
    bled: Image.Image,
    *,
    back_rgb: tuple[int, int, int],
    hair_rgb: tuple[int, int, int],
    is_vehicle: bool,
    fmt: str = "WEBP",
) -> tuple[Image.Image, bytes, bytes]:
    """2048x1024 vehicle/landmark atlas; returns (atlas_image, albedo_bytes, normal_bytes)."""
    atlas = Image.new("RGB", (2048, 1024), back_rgb)
    f_res = bled.convert("RGB").resize((1024, 1024), Image.Resampling.LANCZOS)
    f_res = f_res.filter(ImageFilter.UnsharpMask(radius=1.2, percent=65, threshold=2))
    atlas.paste(f_res, (0, 0))
    if is_vehicle:
        atlas.paste(f_res.transpose(Image.Transpose.FLIP_LEFT_RIGHT), (1024, 0))
    else:
        dr = ImageDraw.Draw(atlas)
        dr.rectangle([1024, 0, 2048, 236], fill=hair_rgb)
        dr.rectangle([1024, 236, 2048, 820], fill=back_rgb)
        boot = tuple(max(12, int(c * 0.42)) for c in back_rgb)
        dr.rectangle([1024, 820, 2048, 1024], fill=boot)
        for x in range(1024, 2048, 32):
            delta = 9 if ((x - 1024) // 32) % 2 == 0 else -8
            col = tuple(max(0, min(255, c + delta)) for c in back_rgb)
            dr.line([(x, 236), (x, 820)], fill=col, width=10)
        atlas = atlas.filter(ImageFilter.SMOOTH_MORE)
        atlas.paste(f_res, (0, 0))

    alb_q = 82 if fmt.upper() == "WEBP" else 91
    nrm_q = 80 if fmt.upper() == "WEBP" else 84
    nrm_fmt = "WEBP" if fmt.upper() == "WEBP" else "JPEG"
    alb_bytes = _save_webp(atlas, alb_q) if fmt.upper() == "WEBP" else _save_jpeg(atlas, alb_q)
    nrm_bytes = _derive_normal_png(atlas, strength=1.5, fmt=nrm_fmt, quality=nrm_q)
    return atlas, alb_bytes, nrm_bytes


def _save_jpeg(img: Image.Image, quality: int = 92) -> bytes:
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=quality, optimize=True)
    return buf.getvalue()


def _keep_largest_mesh_component(verts: np.ndarray, faces: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Remove stray floater components: keep only the largest connected component if it has >=75% of vertices."""
    v = np.asarray(verts, dtype=np.float32)
    f = np.asarray(faces, dtype=np.uint32)
    n_verts = len(v)
    if n_verts == 0:
        return v, f

    # Build adjacency list
    adj: list[set[int]] = [set() for _ in range(n_verts)]
    for face in f:
        a, b, c = int(face[0]), int(face[1]), int(face[2])
        adj[a].update([b, c])
        adj[b].update([a, c])
        adj[c].update([a, b])

    # Find connected components via BFS
    visited = np.zeros(n_verts, dtype=bool)
    components: list[list[int]] = []
    for start in range(n_verts):
        if visited[start]:
            continue
        comp = []
        queue = [start]
        visited[start] = True
        while queue:
            node = queue.pop(0)
            comp.append(node)
            for neighbor in adj[node]:
                if not visited[neighbor]:
                    visited[neighbor] = True
                    queue.append(neighbor)
        components.append(comp)

    if len(components) <= 1:
        return v, f

    # Find largest component
    largest = max(components, key=len)
    largest_ratio = len(largest) / n_verts
    if largest_ratio < 0.75:
        # Multiple significant components: keep all (no cleanup)
        return v, f

    # Keep only vertices in largest component
    keep_mask = np.zeros(n_verts, dtype=bool)
    keep_mask[largest] = True

    # Remap vertex indices
    old_to_new = np.full(n_verts, -1, dtype=np.int32)
    new_idx = 0
    for old_idx in range(n_verts):
        if keep_mask[old_idx]:
            old_to_new[old_idx] = new_idx
            new_idx += 1

    # Keep only faces where all 3 vertices are in largest component
    keep_faces = []
    for face in f:
        a, b, c = int(face[0]), int(face[1]), int(face[2])
        if keep_mask[a] and keep_mask[b] and keep_mask[c]:
            keep_faces.append([old_to_new[a], old_to_new[b], old_to_new[c]])

    new_verts = v[keep_mask]
    new_faces = np.array(keep_faces, dtype=np.uint32) if keep_faces else np.zeros((0, 3), dtype=np.uint32)
    return new_verts, new_faces


def _strip_detached_floor_shadow_plate(verts: np.ndarray, faces: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Strip a flat studio floor-shadow disc sitting below an empty/hairline vertical gap under a hovering vehicle."""
    v = np.asarray(verts, dtype=np.float32)
    f = np.asarray(faces, dtype=np.uint32)
    if len(v) < 64 or len(f) == 0:
        return v, f
    y = v[:, 1]
    ymin, ymax = float(y.min()), float(y.max())
    yr = ymax - ymin
    if yr < 1e-5:
        return v, f
    yn = (y - ymin) / yr
    # 20 horizontal slices; detect a wide empty/hairline air gap (<= 0.3% verts per slice for >= 3 slices)
    bins = [int(np.sum((yn >= b * 0.05) & (yn < (b + 1) * 0.05))) for b in range(20)]
    thresh = max(1, int(len(v) * 0.003))
    best_start, best_len = -1, 0
    cur_start, cur_len = -1, 0
    for b in range(1, 14):  # search strictly between floor plate and upper hull
        if bins[b] <= thresh:
            if cur_len == 0:
                cur_start = b
            cur_len += 1
            if cur_len > best_len:
                best_start, best_len = cur_start, cur_len
        else:
            cur_len = 0
    if best_len < 3:
        return v, f
    below_cnt = sum(bins[:best_start])
    above_cnt = sum(bins[best_start + best_len:])
    # Only strip if a substantial hull sits above the gap and a smaller shadow disc sits below
    if below_cnt <= 0 or above_cnt <= below_cnt:
        return v, f
    cut_y = ymin + (best_start + best_len * 0.5) * 0.05 * yr
    keep_mask = y >= cut_y
    if int(keep_mask.sum()) < 64:
        return v, f
    old_to_new = np.full(len(v), -1, dtype=np.int64)
    old_to_new[keep_mask] = np.arange(int(keep_mask.sum()), dtype=np.int64)
    f_ok = keep_mask[f[:, 0]] & keep_mask[f[:, 1]] & keep_mask[f[:, 2]]
    if not np.any(f_ok):
        return v, f
    new_v = v[keep_mask]
    new_f = old_to_new[f[f_ok]].astype(np.uint32)
    return _keep_largest_mesh_component(new_v, new_f)


def project_uvs_and_autoskin(
    verts: np.ndarray,
    faces: np.ndarray,
    *,
    is_humanoid: bool,
    target_size: float,
    is_landmark: bool = False,
) -> tuple[dict[str, np.ndarray], list[dict[str, Any]] | None, list[dict[str, Any]] | None]:
    """Normalize sculpted mesh, compute smooth normals, front/back UVs, and 9-bone humanoid skinning."""
    v = np.asarray(verts, dtype=np.float32).copy()
    f = np.asarray(faces, dtype=np.uint32).copy()

    # Remove stray floater components & detached studio shadow discs for humanoids and vehicles
    if is_humanoid:
        v, f = _keep_largest_mesh_component(v, f)
    elif not is_landmark:
        v, f = _strip_detached_floor_shadow_plate(v, f)
        v, f = _keep_largest_mesh_component(v, f)

    # Center X/Z and place bottom flush at y=0.0
    vmin = v.min(axis=0)
    vmax = v.max(axis=0)
    ext = np.maximum(vmax - vmin, 1e-5)

    if is_humanoid or is_landmark:
        # Ensure tallest axis is Y; if Hunyuan output is slightly Z-up, rotate cleanly
        if is_humanoid and ext[2] > ext[1] * 1.15:
            v = v[:, [0, 2, 1]]
            v[:, 2] *= -1.0
            vmin, vmax = v.min(axis=0), v.max(axis=0)
            ext = np.maximum(vmax - vmin, 1e-5)
        sc = float(target_size) / float(ext[1])
    else:
        # Vehicle: longest horizontal axis becomes Z (forward/back), shortest vertical is Y
        if ext[0] > ext[2] * 1.05:
            # Rotate +90 deg around Y so car length aligns along +Z
            v = np.stack([-v[:, 2], v[:, 1], v[:, 0]], axis=-1)
            vmin, vmax = v.min(axis=0), v.max(axis=0)
            ext = np.maximum(vmax - vmin, 1e-5)
        sc = float(target_size) / float(max(ext[2], 1e-5))

    v = v * sc
    vmin = v.min(axis=0)
    vmax = v.max(axis=0)
    if is_humanoid or is_landmark:
        # Humanoid/landmark: center by MEAN so head is horizontally centered (assertion: abs(head_x_mean)<0.08)
        cx = float(v[:, 0].mean())
    else:
        cx = 0.5 * (vmin[0] + vmax[0])
    cz = 0.5 * (vmin[2] + vmax[2])
    v[:, 0] -= cx
    v[:, 1] -= vmin[1]  # Feet / tires flush at y = 0.0!
    v[:, 2] -= cz

    # Compute exact tight pre-sole_cut bounds so UV projection aligns 1:1 to eyes/nose/lips!
    vmin2, vmax2 = v.min(axis=0), v.max(axis=0)
    span_x = max(float(vmax2[0] - vmin2[0]), 1e-4)
    span_y = max(float(vmax2[1] - vmin2[1]), 1e-4)
    span_z = max(float(vmax2[2] - vmin2[2]), 1e-4)
    u_local_pre = np.clip((v[:, 0] - vmin2[0]) / span_x, 0.002, 0.998)
    v_local_pre = np.clip(1.0 - (v[:, 1] - vmin2[1]) / span_y, 0.002, 0.998)

    if is_humanoid:
        # Cleanly flatten any stray <1.2% baked Hunyuan floor-shadow nub under boot soles
        sole_cut = float(target_size) * 0.012
        v[:, 1] = np.where(v[:, 1] < sole_cut, 0.0, v[:, 1] - sole_cut)

    # Smooth vertex normals (computed on welded mesh so shading stays seamless across UV cut!)
    nrm = np.zeros_like(v, dtype=np.float32)
    v0p, v1p, v2p = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
    fn = np.cross(v1p - v0p, v2p - v0p)
    fn_len = np.linalg.norm(fn, axis=1, keepdims=True) + 1e-6
    fn_unit = fn / fn_len
    for col in range(3):
        np.add.at(nrm, f[:, col], fn)
    nlen = np.linalg.norm(nrm, axis=1, keepdims=True) + 1e-6
    nrm = (nrm / nlen).astype(np.float32)

    pos_parts: list[np.ndarray] = []
    nrm_parts: list[np.ndarray] = []
    uv_parts: list[np.ndarray] = []
    face_parts: list[np.ndarray] = []
    v_offset = 0

    if is_humanoid:
        # 4-Quadrant 2048x2048 Multi-View UV Atlas:
        #   BL = 4x super-resolved front face & head (covers chin/jaw/cheeks cleanly with ZERO back-face holes!)
        #   BR = real back-of-head hairstyle
        #   TL = crisp front body/armor
        #   TR = real back-view cloak/armor
        face_cz = (v0p[:, 2] + v1p[:, 2] + v2p[:, 2]) / 3.0
        face_cy = (v0p[:, 1] + v1p[:, 1] + v2p[:, 1]) / 3.0
        cur_max_y = max(float(v[:, 1].max()), 1e-4)
        z_mid = 0.5 * (float(v[:, 2].min()) + float(v[:, 2].max()))
        head_region = (face_cy / cur_max_y) >= 0.73
        head_verts = v[v[:, 1] >= 0.73 * cur_max_y]
        if head_verts.shape[0] > 4:
            z_head_mid = 0.5 * (float(head_verts[:, 2].min()) + float(head_verts[:, 2].max()))
            head_span_z = max(float(head_verts[:, 2].max() - head_verts[:, 2].min()), 1e-4)
        else:
            z_head_mid, head_span_z = z_mid, span_z

        head_back_mask = head_region & (fn_unit[:, 2] < -0.35) & (face_cz < z_head_mid - 0.08 * head_span_z)
        head_front_mask = head_region & (~head_back_mask)
        # Vert-level hard safety: any head vertex that still lives behind the head mid-plane is
        # forced out of the front quadrant (its face is pulled into the back-of-head island too),
        # so no front-facing head vertex can ever bleed into the u >= 0.50 back quadrant.
        if is_humanoid:
            vert_head = v[:, 1] >= 0.73 * cur_max_y
            vert_behind = vert_head & (v[:, 2] < z_head_mid)
            if vert_behind.any():
                vb_faces = np.zeros(f.shape[0], dtype=bool)
                for c in range(3):
                    vb_faces |= vert_behind[f[:, c]]
                head_front_mask &= ~vb_faces
                head_back_mask |= vb_faces

        body_region = ~head_region
        body_back_mask = body_region & (fn_unit[:, 2] < -0.08) & (face_cz < z_mid)
        body_front_mask = body_region & (~body_back_mask)

        # Quadrant UV coordinates per vertex
        uh_f = np.clip((u_local_pre - 0.18) / 0.64, 0.004, 0.996)
        uh_b = np.clip(((1.0 - u_local_pre) - 0.18) / 0.64, 0.004, 0.996)
        vh = np.clip(v_local_pre / 0.30, 0.004, 0.996)

        quads = (
            (f[body_front_mask], 0.002 + u_local_pre * 0.496, 0.002 + v_local_pre * 0.496),
            (f[body_back_mask],  0.502 + (1.0 - u_local_pre) * 0.496, 0.002 + v_local_pre * 0.496),
            (f[head_front_mask], 0.01 + uh_f * 0.48, 0.502 + vh * 0.496),
            (f[head_back_mask],  0.502 + uh_b * 0.496, 0.502 + vh * 0.496),
        )
        for sub_faces, u_src, v_src in quads:
            if sub_faces.shape[0] == 0:
                continue
            uniq, inv = np.unique(sub_faces.reshape(-1), return_inverse=True)
            pos_parts.append(v[uniq])
            nrm_parts.append(nrm[uniq])
            uv_parts.append(np.stack([u_src[uniq], v_src[uniq]], axis=-1).astype(np.float32))
            face_parts.append((inv.reshape(-1, 3) + v_offset).astype(np.uint32))
            v_offset += int(uniq.shape[0])
    else:
        if is_landmark:
            u_local = np.clip((v[:, 0] - vmin2[0]) / span_x, 0.02, 0.98)
            v_local = np.clip(1.0 - (v[:, 1] - vmin2[1]) / span_y, 0.02, 0.98)
            face_is_back = fn_unit[:, 2] < 0.0
            u_front = 0.02 + u_local * 0.46
            u_back = 0.02 + (1.0 - u_local) * 0.46
        else:
            u_local = np.clip((v[:, 2] - vmin2[2]) / span_z, 0.02, 0.98)
            v_local = np.clip(1.0 - (v[:, 1] - vmin2[1]) / span_y, 0.02, 0.98)
            face_is_back = fn_unit[:, 0] < 0.0
            u_front = 0.02 + u_local * 0.46
            u_back = 0.52 + (1.0 - u_local) * 0.46

        front_faces = f[~face_is_back]
        back_faces = f[face_is_back]
        for sub_faces, u_src in ((front_faces, u_front), (back_faces, u_back)):
            if sub_faces.shape[0] == 0:
                continue
            uniq, inv = np.unique(sub_faces.reshape(-1), return_inverse=True)
            pos_parts.append(v[uniq])
            nrm_parts.append(nrm[uniq])
            uv_parts.append(np.stack([u_src[uniq], v_local[uniq]], axis=-1).astype(np.float32))
            face_parts.append((inv.reshape(-1, 3) + v_offset).astype(np.uint32))
            v_offset += int(uniq.shape[0])

    v = np.concatenate(pos_parts, axis=0).astype(np.float32)
    nrm = np.concatenate(nrm_parts, axis=0).astype(np.float32)
    uv = np.concatenate(uv_parts, axis=0).astype(np.float32)
    f = np.concatenate(face_parts, axis=0).astype(np.uint32)

    # Hard guarantee: front-facing humanoid head verts must NEVER bleed into the back quadrant.
    # Seam verts duplicated across front/back islands can have front-facing normals (side of head)
    # but the back-island copy has u>0.5. Clamp u to 0.49 for all front-facing head verts.
    if is_humanoid:
        yn_check = (v[:, 1] - v[:, 1].min()) / max(float(v[:, 1].max() - v[:, 1].min()), 1e-6)
        hf_check = (yn_check >= 0.85) & (nrm[:, 2] >= -0.05)
        uv[hf_check & (uv[:, 0] > 0.49), 0] = 0.49

    arrays: dict[str, np.ndarray] = {
        "pos": v,
        "nrm": nrm,
        "uv": uv,
        "idx": f.reshape(-1),
    }

    if not is_humanoid:
        return arrays, None, None

    # Automatic smooth 9-bone skeletal skinning for humanoid meshes!
    H = float(vmax2[1])
    joints = [
        {"name": "Pelvis", "world": (0.0, 0.49 * H, 0.0), "rel": (0.0, 0.49 * H, 0.0), "children": [1, 5, 6, 7]},
        {"name": "Torso", "world": (0.0, 0.66 * H, 0.0), "rel": (0.0, 0.17 * H, 0.0), "children": [2, 3, 4, 8]},
        {"name": "Head", "world": (0.0, 0.85 * H, 0.0), "rel": (0.0, 0.19 * H, 0.0), "children": []},
        {"name": "ArmL", "world": (-0.18 * H, 0.76 * H, 0.0), "rel": (-0.18 * H, 0.10 * H, 0.0), "children": []},
        {"name": "ArmR", "world": (0.18 * H, 0.76 * H, 0.0), "rel": (0.18 * H, 0.10 * H, 0.0), "children": []},
        {"name": "LegL", "world": (-0.07 * H, 0.47 * H, 0.0), "rel": (-0.07 * H, -0.02 * H, 0.0), "children": []},
        {"name": "LegR", "world": (0.07 * H, 0.47 * H, 0.0), "rel": (0.07 * H, -0.02 * H, 0.0), "children": []},
        {"name": "Cape", "world": (0.0, 0.72 * H, -0.10 * H), "rel": (0.0, 0.23 * H, -0.10 * H), "children": []},
        {"name": "Weapon", "world": (0.08 * H, 0.68 * H, -0.12 * H), "rel": (0.08 * H, 0.02 * H, -0.12 * H), "children": []},
    ]

    yn = v[:, 1] / max(H, 1e-4)
    xn = v[:, 0] / max(0.5 * span_x, 1e-4)
    j_arr = np.zeros((v.shape[0], 4), dtype=np.uint8)
    w_arr = np.zeros((v.shape[0], 4), dtype=np.float32)

    for i in range(v.shape[0]):
        yi = float(yn[i])
        xi = float(xn[i])
        if yi >= 0.82:
            # Head blended smoothly with Torso at neck
            t = min(1.0, max(0.0, (yi - 0.82) / 0.07))
            j_arr[i, 0], j_arr[i, 1] = 2, 1
            w_arr[i, 0], w_arr[i, 1] = t, 1.0 - t
        elif yi < 0.47:
            # Left / Right leg with smooth hip + centerline blend (prevents tearing close boots/skirts!)
            leg = 5 if xi < 0.0 else 6
            t_hip = min(1.0, max(0.0, (0.47 - yi) / 0.10))
            t_sep = min(1.0, max(0.0, (abs(xi) - 0.04) / 0.14))
            t = t_hip * t_sep
            j_arr[i, 0], j_arr[i, 1] = leg, 0
            w_arr[i, 0], w_arr[i, 1] = t, 1.0 - t
        elif abs(xi) > 0.42 and yi >= 0.47:
            # Left / Right arms blended cleanly into shoulders
            arm = 3 if xi < 0.0 else 4
            t = min(1.0, max(0.0, (abs(xi) - 0.42) / 0.18))
            j_arr[i, 0], j_arr[i, 1] = arm, 1
            w_arr[i, 0], w_arr[i, 1] = t, 1.0 - t
        else:
            # Torso / Pelvis core
            t = min(1.0, max(0.0, (yi - 0.47) / 0.14))
            j_arr[i, 0], j_arr[i, 1] = 1, 0
            w_arr[i, 0], w_arr[i, 1] = t, 1.0 - t

    arrays["joints"] = j_arr
    arrays["weights"] = w_arr

    # Smooth 16-keyframe sinusoidal Walk & Idle tracks (zero metronome jitter or foot-clipping!)
    walk_times = [round(i / 16.0, 4) for i in range(17)]
    walk_phases = [2.0 * math.pi * (i / 16.0) for i in range(17)]
    idle_times = [round(2.8 * (i / 16.0), 4) for i in range(17)]
    idle_phases = [2.0 * math.pi * (i / 16.0) for i in range(17)]

    animations = [
        {
            "name": "Walk",
            "times": walk_times,
            "tracks": [
                {"joint": 5, "quats": [_quat_x(0.24 * math.sin(ph)) for ph in walk_phases]},
                {"joint": 6, "quats": [_quat_x(-0.24 * math.sin(ph)) for ph in walk_phases]},
                {"joint": 3, "quats": [_quat_x(-0.20 * math.sin(ph)) for ph in walk_phases]},
                {"joint": 4, "quats": [_quat_x(0.20 * math.sin(ph)) for ph in walk_phases]},
                {"joint": 1, "quats": [_quat_y(0.05 * math.sin(ph)) for ph in walk_phases]},
            ],
        },
        {
            "name": "Idle",
            "times": idle_times,
            "tracks": [
                {"joint": 1, "quats": [_quat_x(0.022 * math.sin(ph)) for ph in idle_phases]},
                {"joint": 2, "quats": [_quat_y(0.075 * math.sin(ph)) for ph in idle_phases]},
                {"joint": 3, "quats": [_quat_x(0.03 * math.sin(ph)) for ph in idle_phases]},
                {"joint": 4, "quats": [_quat_x(-0.03 * math.sin(ph)) for ph in idle_phases]},
            ],
        },
        {
            "name": "AttackSlash",
            "times": [0.0, 0.14, 0.28, 0.50],
            "tracks": [
                {"joint": 1, "quats": [_quat_y(0.0), _quat_y(-0.38), _quat_y(0.48), _quat_y(0.0)]},
                {"joint": 4, "quats": [_quat_x(0.0), _quat_x(-1.65), _quat_x(0.85), _quat_x(0.0)]},
                {"joint": 3, "quats": [_quat_x(0.0), _quat_x(0.35), _quat_x(-0.28), _quat_x(0.0)]},
            ],
        },
        {
            "name": "SpellCast",
            "times": [0.0, 0.22, 0.45, 0.72],
            "tracks": [
                {"joint": 1, "quats": [_quat_x(0.0), _quat_x(-0.15), _quat_x(0.12), _quat_x(0.0)]},
                {"joint": 3, "quats": [_quat_x(0.0), _quat_x(-1.35), _quat_x(-0.95), _quat_x(0.0)]},
                {"joint": 4, "quats": [_quat_x(0.0), _quat_x(-1.35), _quat_x(-0.95), _quat_x(0.0)]},
            ],
        },
        {
            "name": "DodgeJump",
            "times": [0.0, 0.18, 0.38, 0.58],
            "tracks": [
                {"joint": 1, "quats": [_quat_x(0.0), _quat_x(0.28), _quat_x(-0.12), _quat_x(0.0)]},
                {"joint": 5, "quats": [_quat_x(0.0), _quat_x(-0.62), _quat_x(0.28), _quat_x(0.0)]},
                {"joint": 6, "quats": [_quat_x(0.0), _quat_x(-0.45), _quat_x(-0.18), _quat_x(0.0)]},
            ],
        },
    ]
    return arrays, joints, animations


def _run_gpu0_sculpt_worker(
    specs: list[dict[str, Any]],
    work_dir: Path,
    *,
    zimage_dir: Path = DEFAULT_ZIMAGE_DIR,
    hy3d_dir: Path = DEFAULT_HY3D_DIR,
    venv_py: Path = DEFAULT_VENV_PY,
    hy3d_repo: Path = DEFAULT_HY3D_REPO,
    force: bool = False,
) -> dict[str, Any]:
    """Run Stage A (Z-Image-Turbo 1024x1024 front+back) then Stage B (Hunyuan3D-2mini-Turbo 22k-tri) strictly on GPU 0."""
    for p in (zimage_dir, hy3d_dir, work_dir):
        assert_safe_target(p)

    worker_code = r"""
import gc, json, os, sys, time
from pathlib import Path
import numpy as np
from PIL import Image
import torch
import fast_simplification

os.environ["CUDA_VISIBLE_DEVICES"] = "0"
cfg = json.loads(sys.argv[1])
work_dir = Path(cfg["work_dir"])
force = bool(cfg.get("force", False))
device = "cuda:0"

# Stage A: Z-Image-Turbo 1024x1024 Front + Matched Back Studio Renders (bfloat16 + CPU offload on GPU 0)
t0 = time.perf_counter()
need_z_front = [sp for sp in cfg["specs"] if force or not (work_dir / f"{sp['id']}_studio.png").exists()]
need_z_back = [sp for sp in cfg["specs"] if sp.get("kind") == "humanoid" and (force or not (work_dir / f"{sp['id']}_studio_back.png").exists())]
z_times = {}
if need_z_front or need_z_back:
    from diffusers import ZImagePipeline
    zpipe = ZImagePipeline.from_pretrained(cfg["zimage_dir"], torch_dtype=torch.bfloat16, local_files_only=True)
    zpipe.enable_model_cpu_offload(gpu_id=0)
    for sp in need_z_front:
        out_png = work_dir / f"{sp['id']}_studio.png"
        st = time.perf_counter()
        gen = torch.Generator(device=device).manual_seed(int(sp["seed"]))
        res = 1024 if sp.get("kind") == "humanoid" else 768
        img = zpipe(
            prompt=sp["prompt"],
            height=res,
            width=res,
            num_inference_steps=9,
            guidance_scale=0.0,
            generator=gen,
        ).images[0]
        img.save(out_png)
        z_times[sp["id"]] = round(time.perf_counter() - st, 2)
    for sp in need_z_back:
        out_back = work_dir / f"{sp['id']}_studio_back.png"
        st = time.perf_counter()
        back_prompt = (
            "FULL REAR BACK VIEW SEEN DIRECTLY FROM BEHIND, FACING DIRECTLY AWAY FROM CAMERA, "
            "NO FACE, NO EYES, NO VISOR, showing only back of hair/hood and back of outfit: "
            + sp["prompt"]
        )
        gen = torch.Generator(device=device).manual_seed(int(sp["seed"]) + 101)
        img = zpipe(
            prompt=back_prompt,
            height=1024,
            width=1024,
            num_inference_steps=9,
            guidance_scale=0.0,
            generator=gen,
        ).images[0]
        img.save(out_back)
        z_times[sp["id"] + "_back"] = round(time.perf_counter() - st, 2)
    del zpipe
    gc.collect()
    torch.cuda.empty_cache()

# Stage B: Hunyuan3D-2mini-Turbo Watertight Sculpted Mesh Generation (fp16 on GPU 0)
t1 = time.perf_counter()
need_h = [sp for sp in cfg["specs"] if force or not (work_dir / f"{sp['id']}_mesh.npz").exists()]
hpipe = None
floater_rm = None
degen_rm = None
if need_h:
    from hy3dgen.shapegen import Hunyuan3DDiTFlowMatchingPipeline, FloaterRemover, DegenerateFaceRemover
    hpipe = Hunyuan3DDiTFlowMatchingPipeline.from_pretrained(
        cfg["hy3d_dir"],
        subfolder="hunyuan3d-dit-v2-mini-turbo",
        device=device,
        dtype=torch.float16,
        use_safetensors=True,
        variant="fp16",
    )
    floater_rm = FloaterRemover()
    degen_rm = DegenerateFaceRemover()

def make_rgba_cutout(path):
    im = Image.open(path).convert("RGB")
    arr = np.asarray(im, dtype=np.uint8)
    h, w, _ = arr.shape
    is_w = (arr[:, :, 0] >= 232) & (arr[:, :, 1] >= 232) & (arr[:, :, 2] >= 232)
    min_c = arr.min(axis=2)
    max_c = arr.max(axis=2)
    is_shadow = np.zeros((h, w), dtype=bool)
    bottom = int(h * 0.88)
    is_shadow[bottom:] = (min_c[bottom:] >= 132) & ((max_c[bottom:] - min_c[bottom:]) <= 14)
    is_bg = is_w | is_shadow
    bg = np.zeros((h, w), dtype=bool)
    st = []
    for x in range(w):
        if is_bg[0, x]: bg[0, x] = True; st.append((0, x))
        if is_bg[h-1, x]: bg[h-1, x] = True; st.append((h-1, x))
    for y in range(h):
        if is_bg[y, 0] and not bg[y, 0]: bg[y, 0] = True; st.append((y, 0))
        if is_bg[y, w-1] and not bg[y, w-1]: bg[y, w-1] = True; st.append((y, w-1))
    while st:
        cy, cx = st.pop()
        for ny, nx in ((cy-1,cx),(cy+1,cx),(cy,cx-1),(cy,cx+1)):
            if 0 <= ny < h and 0 <= nx < w and not bg[ny, nx] and is_bg[ny, nx]:
                bg[ny, nx] = True; st.append((ny, nx))
    alpha = np.where(bg, 0, 255).astype(np.uint8)
    ys, xs = np.where(~bg)
    if xs.size > 100 and ys.size > 100:
        tx0, ty0 = int(xs.min()), int(ys.min())
        tx1, ty1 = int(xs.max()) + 1, int(ys.max()) + 1
        pad = 24
        x0, y0 = max(0, tx0 - pad), max(0, ty0 - pad)
        x1, y1 = min(w, tx1 + pad), min(h, ty1 + pad)
    else:
        tx0, ty0, tx1, ty1 = 0, 0, w, h
        x0, y0, x1, y1 = 0, 0, w, h
    rgba = Image.merge("RGBA", (*im.split(), Image.fromarray(alpha, mode="L"))).crop((x0, y0, x1, y1))
    side = max(rgba.width, rgba.height)
    sq = Image.new("RGBA", (side, side), (255, 255, 255, 0))
    sq.paste(rgba, ((side - rgba.width)//2, (side - rgba.height)//2))
    return sq.resize((518, 518), Image.Resampling.LANCZOS), (x0, y0, x1, y1), (tx0, ty0, tx1, ty1)

mesh_info = []
for sp in cfg["specs"]:
    st = time.perf_counter()
    studio_png = work_dir / f"{sp['id']}_studio.png"
    rgba_sq, bbox, tight_bbox = make_rgba_cutout(studio_png)
    back_tight_bbox = None
    back_png = work_dir / f"{sp['id']}_studio_back.png"
    if back_png.exists():
        _, _, back_tight_bbox = make_rgba_cutout(back_png)
    mesh_npz = work_dir / f"{sp['id']}_mesh.npz"
    if not force and mesh_npz.exists():
        with np.load(mesh_npz) as cached:
            verts, faces = cached["verts"], cached["faces"]
        mesh_info.append({
            "id": sp["id"],
            "bbox": list(bbox),
            "tight_bbox": list(tight_bbox),
            "back_tight_bbox": list(back_tight_bbox) if back_tight_bbox else None,
            "raw_tris": int(faces.shape[0]),
            "decimated_tris": int(faces.shape[0]),
            "verts": int(verts.shape[0]),
            "wall_s": 0.0,
        })
        continue
    rgba_sq.save(work_dir / f"{sp['id']}_cutout.png")
    gen = torch.Generator(device=device).manual_seed(int(sp["seed"]))
    oct_res = 304 if sp.get("kind") == "humanoid" else 256
    mesh = hpipe(
        image=rgba_sq,
        num_inference_steps=10,
        guidance_scale=5.0,
        octree_resolution=oct_res,
        num_chunks=8000,
        generator=gen,
        output_type="trimesh",
        enable_pbar=False,
    )[0]
    mesh = floater_rm(mesh)
    mesh = degen_rm(mesh)
    verts = np.asarray(mesh.vertices, dtype=np.float32)
    faces = np.asarray(mesh.faces, dtype=np.int32)
    raw_tris = int(faces.shape[0])
    target_tris = int(sp["target_tris"])
    if raw_tris > target_tris:
        ratio = max(0.05, min(0.98, 1.0 - (target_tris / float(raw_tris))))
        verts, faces = fast_simplification.simplify(verts, faces, target_reduction=ratio)
    np.savez_compressed(mesh_npz, verts=verts.astype(np.float32), faces=faces.astype(np.uint32))
    mesh_info.append({
        "id": sp["id"],
        "bbox": list(bbox),
        "tight_bbox": list(tight_bbox),
        "back_tight_bbox": list(back_tight_bbox) if back_tight_bbox else None,
        "raw_tris": raw_tris,
        "decimated_tris": int(faces.shape[0]),
        "verts": int(verts.shape[0]),
        "wall_s": round(time.perf_counter() - st, 2),
    })

print(json.dumps({
    "ok": True,
    "zimage_wall_s": round(t1 - t0, 2),
    "hy3d_wall_s": round(time.perf_counter() - t1, 2),
    "meshes": mesh_info,
}))
"""
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = "0"
    env["PYTHONPATH"] = f"{hy3d_repo}:{env.get('PYTHONPATH', '')}".rstrip(":")
    cp = subprocess.run(
        [
            str(venv_py),
            "-c",
            worker_code,
            json.dumps({"zimage_dir": str(zimage_dir), "hy3d_dir": str(hy3d_dir), "work_dir": str(work_dir), "specs": specs, "force": force}),
        ],
        env=env,
        capture_output=True,
        text=True,
        timeout=900,
    )
    if cp.returncode != 0:
        raise RuntimeError(f"GPU-0 Hunyuan3D worker failed rc={cp.returncode}: {cp.stderr[-1500:]}")
    lines = [ln.strip() for ln in cp.stdout.splitlines() if ln.strip().startswith("{")]
    if not lines:
        raise RuntimeError(f"GPU-0 Hunyuan3D worker produced no JSON: {cp.stderr[-800:]}")
    return json.loads(lines[-1])


def build_sculpted_glbs(
    media_dir: Path = DEFAULT_MEDIA_DIR,
    *,
    only_ids: list[str] | None = None,
    force: bool = False,
) -> dict[str, Any]:
    assert_safe_target(media_dir)
    media_dir.mkdir(parents=True, exist_ok=True)
    backup_dir = media_dir / "glb_backup_lathe"
    backup_dir.mkdir(parents=True, exist_ok=True)
    refs_dir = media_dir / "sculpt_refs"
    refs_dir.mkdir(parents=True, exist_ok=True)

    specs = [s for s in ASSET_SPECS if not only_ids or s["id"] in only_ids]
    t0 = time.perf_counter()
    worker_out = _run_gpu0_sculpt_worker(specs, refs_dir, force=force)

    built: list[dict[str, Any]] = []
    for sp in specs:
        aid = sp["id"]
        with np.load(refs_dir / f"{aid}_mesh.npz") as npz:
            verts, faces = npz["verts"], npz["faces"]
        studio_img = Image.open(refs_dir / f"{aid}_studio.png").convert("RGB")
        # Tight-crop the white studio margin exactly like repack_pbr_webp() so the
        # sculpt fills the atlas quadrant. The raw Hunyuan tight bbox keeps the soft
        # white-grey gradient halo, which bleed_foreground_over_white() then smears
        # across the costume as a white-grey wash on freshly sculpted GLBs.
        crop = _tight_crop_studio_rgb(studio_img)

        # Humanoids always pass back_crop=None (matching repack_pbr_webp()): cached
        # _studio_back.png renders are frequently front-facing, so reusing them stamps
        # a second face/visor/chestplate onto the back UV quadrant. Clean hair_rgb +
        # back_rgb panels are used for every humanoid instead.
        back_crop = None

        is_hum = sp["kind"] == "humanoid"
        is_landmark = sp["kind"] in ("landmark", "prop")
        target_sz = float(
            sp.get("target_height", sp.get("target_length", 1.8))
            if (is_hum or is_landmark)
            else sp.get("target_length", sp.get("target_height", 1.8))
        )
        arrays, joints, anims = project_uvs_and_autoskin(
            verts, faces, is_humanoid=is_hum, is_landmark=is_landmark, target_size=target_sz
        )
        # WebP atlas + optional metallic-roughness map
        alb_bytes, nrm_bytes, mr_bytes = build_front_back_atlas(
            crop,
            back_rgb=sp["back_rgb"],
            hair_rgb=sp["hair_rgb"],
            is_vehicle=(sp["kind"] == "vehicle"),
            back_crop=back_crop,
            is_humanoid=is_hum,
            fmt="WEBP",
            return_mr=True,
        )
        # Facial morph targets for humanoids
        morphs = build_facial_morph_targets(arrays["pos"]) if is_hum else None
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
            morph_targets=morphs,
        )
        out_glb = media_dir / f"{aid}.glb"
        if out_glb.exists() and not (backup_dir / out_glb.name).exists():
            shutil.copy2(out_glb, backup_dir / out_glb.name)
        out_glb.write_bytes(glb_bytes)

        # Also update melete_guardian_rigged.glb alongside melete_guardian_hero.glb
        if aid == "melete_guardian_hero":
            rig_glb = media_dir / "melete_guardian_rigged.glb"
            if rig_glb.exists() and not (backup_dir / rig_glb.name).exists():
                shutil.copy2(rig_glb, backup_dir / rig_glb.name)
            rig_glb.write_bytes(glb_bytes)

        built.append({
            "id": aid,
            "kind": sp["kind"],
            "glb_kb": round(len(glb_bytes) / 1024.0, 1),
            "tris": int(faces.shape[0]),
            "skinned": is_hum,
            "path": str(out_glb),
        })

    # Stitch studio reference contact sheet
    sheet_path = refs_dir / "studio_refs_contact_sheet.png"
    cols = 4
    rows = (len(specs) + cols - 1) // cols
    tw, th = 320, 350
    sheet = Image.new("RGB", (cols * tw, rows * th), (12, 18, 30))
    dr = ImageDraw.Draw(sheet)
    for i, sp in enumerate(specs):
        r, c = divmod(i, cols)
        p = refs_dir / f"{sp['id']}_studio.png"
        if p.exists():
            with Image.open(p) as im:
                rgb = im.convert("RGB").resize((tw - 16, tw - 16), Image.Resampling.LANCZOS)
                sheet.paste(rgb, (c * tw + 8, r * th + 28))
        dr.rectangle([c * tw, r * th, (c + 1) * tw, r * th + 24], fill=(15, 29, 48))
        dr.text((c * tw + 8, r * th + 6), sp["id"], fill=(94, 234, 212))
    sheet.save(sheet_path)

    return {
        "schema": "cereworld.hunyuan3d_sculpt_factory.v1",
        "ok": True,
        "total_wall_s": round(time.perf_counter() - t0, 2),
        "zimage_wall_s": worker_out["zimage_wall_s"],
        "hy3d_wall_s": worker_out["hy3d_wall_s"],
        "total_glb_kb": round(sum(b["glb_kb"] for b in built), 1),
        "studio_contact_sheet_png": str(sheet_path),
        "assets": built,
    }


def run_self_test() -> dict[str, Any]:
    wrong_acc = 0
    checks: dict[str, bool] = {}

    # 1. GPU-1 and frozen baseline refusal
    refused = True
    for bad in ("cuda:1", "/opt/cere/prod-t4/x.glb", "trainbench_track_b_baseline.json"):
        try:
            assert_safe_target(bad)
            refused = False
        except HunyuanFactorySafetyError:
            pass
    checks["gpu1_and_baseline_refused"] = refused
    if not refused:
        wrong_acc += 1

    # 2. Pure white border flood-fill segmentation
    img = Image.new("RGB", (128, 128), (255, 255, 255))
    ImageDraw.Draw(img).rectangle([32, 16, 96, 112], fill=(40, 120, 100))
    rgba, bbox = remove_white_studio_background(img)
    checks["white_bg_cutout_ok"] = rgba.mode == "RGBA" and bbox == (32, 16, 97, 113)
    if not checks["white_bg_cutout_ok"]:
        wrong_acc += 1

    # 3. Synthetic mesh UV projection, 9-bone auto-skinning weights sum to 1.0, and valid GLB pack
    verts = np.array(
        [
            [-0.4, 0.0, 0.1], [0.4, 0.0, 0.1], [0.0, 1.8, 0.1],
            [-0.4, 0.0, -0.1], [0.4, 0.0, -0.1], [0.0, 1.8, -0.1],
        ],
        dtype=np.float32,
    )
    faces = np.array([[0, 1, 2], [4, 3, 5], [0, 3, 2], [1, 2, 4]], dtype=np.uint32)
    arrays, joints, anims = project_uvs_and_autoskin(verts, faces, is_humanoid=True, target_size=1.82)
    w_sums = arrays["weights"].sum(axis=1)
    alb, nrm = build_front_back_atlas(img, back_rgb=(20, 70, 60), hair_rgb=(30, 25, 25), is_vehicle=False, is_humanoid=True)
    glb = _pack_glb(arrays, alb, normal_png=nrm, albedo_mime="image/jpeg", normal_mime="image/jpeg", skeleton_joints=joints, animations=anims)
    checks["autoskin_and_glb_valid"] = (
        abs(float(arrays["pos"][:, 1].min())) < 1e-4
        and np.allclose(w_sums, 1.0, atol=1e-4)
        and joints is not None and len(joints) == 9
        and anims is not None and len(anims) == 5
        and glb[:4] == b"glTF"
    )
    if not checks["autoskin_and_glb_valid"]:
        wrong_acc += 1

    # 4. Floater removal: _keep_largest_mesh_component removes stray components
    test_verts = np.array([
        [0,0,0],[1,0,0],[1,1,0],[0,1,0],[0,0,1],[1,0,1],[1,1,1],[0,1,1],  # cube (8 verts)
        [5,5,5],[5,5,6],  # stray floater (2 verts)
    ], dtype=np.float32)
    test_faces = np.array([
        [0,1,2],[0,2,3],[4,5,6],[4,6,7],[0,1,5],[0,5,4],[2,3,7],[2,7,6],[0,3,7],[0,7,4],[1,2,6],[1,6,5],  # cube faces
        [8,9,8],  # floater face
    ], dtype=np.uint32)
    cleaned_verts, cleaned_faces = _keep_largest_mesh_component(test_verts, test_faces)
    # Largest component (cube) has 8/10 = 80% >= 75%, so floater should be removed
    checks["floater_removal_ok"] = len(cleaned_verts) == 8 and len(cleaned_faces) == 12
    if not checks["floater_removal_ok"]:
        wrong_acc += 1

    return {
        "schema": "cereworld.hunyuan3d_sculpt_factory.selftest.v1",
        "self_test_pass": wrong_acc == 0,
        "WrongAcc": wrong_acc,
        "checks": checks,
    }


def repack_pbr_webp(media_dir: Path = DEFAULT_MEDIA_DIR, *, only_ids: list[str] | None = None, use_cached_back: bool = False) -> dict[str, Any]:
    """Repack all ASSET_SPECS with WebP PBR + facial morphs from cached mesh.npz + studio.png.

    Pure CPU: no Hunyuan3D re-run. Reports before_kb vs after_kb for every repacked GLB.
    """
    assert_safe_target(media_dir)
    refs_dir = media_dir / "sculpt_refs"
    backup_dir = media_dir / "glb_backup_lathe"
    backup_dir.mkdir(parents=True, exist_ok=True)

    specs = [s for s in ASSET_SPECS if not only_ids or s["id"] in only_ids]
    results: list[dict[str, Any]] = []
    total_before_kb = 0.0
    total_after_kb = 0.0

    for sp in specs:
        aid = sp["id"]
        mesh_npz = refs_dir / f"{aid}_mesh.npz"
        studio_png = refs_dir / f"{aid}_studio.png"
        if not mesh_npz.exists() or not studio_png.exists():
            results.append({"id": aid, "skipped": "missing_cache"})
            continue

        out_glb = media_dir / f"{aid}.glb"
        before_kb = round(out_glb.stat().st_size / 1024.0, 1) if out_glb.exists() else 0.0

        with np.load(mesh_npz) as npz:
            verts, faces = npz["verts"], npz["faces"]
        studio_img = Image.open(studio_png).convert("RGB")

        # Tight-crop the white studio margin so the character fills the atlas
        # quadrants; downstream UV alignment is preserved because the crop is a
        # pure bbox operation (pixel content untouched).
        crop = _tight_crop_studio_rgb(studio_img)

        is_hum = sp["kind"] == "humanoid"
        is_landmark = sp["kind"] in ("landmark", "prop")
        target_sz = float(
            sp.get("target_height", sp.get("target_length", 1.8))
            if (is_hum or is_landmark)
            else sp.get("target_length", sp.get("target_height", 1.8))
        )
        arrays, joints, anims = project_uvs_and_autoskin(
            verts, faces, is_humanoid=is_hum, is_landmark=is_landmark, target_size=target_sz
        )

        # For humanoids, load and crop the matched back studio render so UV
        # alignment matches the original crisp sculpt 100%.
        # When use_cached_back=False (default), skip potentially corrupted
        # front-facing _studio_back.png renders and use clean hair_rgb + back_rgb
        # panels instead (eliminates double faces on Sora, double visors on Apex,
        # double chestplates on Vesper).
        back_png = refs_dir / f"{aid}_studio_back.png"
        back_crop_img: Image.Image | None = None
        if is_hum and use_cached_back and back_png.exists():
            back_crop_img = _tight_crop_studio_rgb(Image.open(back_png).convert("RGB"))

        alb_bytes, nrm_bytes, mr_bytes = build_front_back_atlas(
            crop,
            back_rgb=sp["back_rgb"],
            hair_rgb=sp["hair_rgb"],
            is_vehicle=(sp["kind"] == "vehicle"),
            back_crop=back_crop_img,
            is_humanoid=is_hum,
            fmt="WEBP",
            return_mr=True,
        )
        morphs = build_facial_morph_targets(arrays["pos"]) if is_hum else None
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
            morph_targets=morphs,
        )

        if out_glb.exists():
            backup = backup_dir / out_glb.name
            if not backup.exists():
                shutil.copy2(out_glb, backup)
        out_glb.write_bytes(glb_bytes)

        if aid == "melete_guardian_hero":
            rig_glb = media_dir / "melete_guardian_rigged.glb"
            if rig_glb.exists():
                rig_backup = backup_dir / rig_glb.name
                if not rig_backup.exists():
                    shutil.copy2(rig_glb, rig_backup)
                rig_glb.write_bytes(glb_bytes)

        after_kb = round(len(glb_bytes) / 1024.0, 1)
        total_before_kb += before_kb
        total_after_kb += after_kb
        results.append({
            "id": aid,
            "before_kb": before_kb,
            "after_kb": after_kb,
            "delta_kb": round(after_kb - before_kb, 1),
            "path": str(out_glb),
        })

    return {
        "schema": "cereworld.hunyuan3d_sculpt_factory.repack.v1",
        "ok": True,
        "assets": results,
        "total_before_kb": round(total_before_kb, 1),
        "total_after_kb": round(total_after_kb, 1),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="CereWorld Hunyuan3D-2mini-Turbo Sculpted PBR 3D Factory (GPU 0)")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--build", action="store_true")
    ap.add_argument("--media-dir", default=str(DEFAULT_MEDIA_DIR))
    ap.add_argument("--only", nargs="*", default=None)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--repack-pbr-webp", action="store_true",
                    help="Repack all cached ASSET_SPECS with WebP PBR + facial morphs (pure CPU, no GPU)")
    args = ap.parse_args()

    if args.self_test:
        res = run_self_test()
        print(json.dumps(res, indent=2))
        return 0 if res["self_test_pass"] else 1
    if args.repack_pbr_webp:
        res = repack_pbr_webp(Path(args.media_dir), only_ids=args.only)
        print(json.dumps(res, indent=2))
        return 0 if res["ok"] else 1
    if args.build:
        res = build_sculpted_glbs(Path(args.media_dir), only_ids=args.only, force=args.force)
        print(json.dumps(res, indent=2))
        return 0 if res["ok"] else 1
    ap.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
