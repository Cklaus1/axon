#!/usr/bin/env python3
"""CereWorld 3D-World & Audio Taste TKG (Temporal/Task Knowledge Graph).

Persistent taste memory distilled from the live CereWorld waves:

  * craft_rule / anti_pattern / musicality_rule nodes seeded with the verified
    causal deltas of our 26 live waves (+193 Zen GLB harmonization, -150 CSS
    stretch bug, ...).
  * ``sync_taste_tkg`` idempotently ingests Frontier Council receipts (Neon +
    Fable 5.2 + Astra 6.3 defects & fixes per domain), dedup by normalized
    signature, tracking teacher consensus counts + timestamps.
  * ``record_wave_delta`` appends/updates causal wave nodes, auto-classifying
    elo_delta < -15 as anti_pattern guardrails and >= 15 as craft_rule.
  * ``query_taste_tkg`` is a fast (<10ms) retrieval over pillar/biome match,
    9-slot trigger readings and keyword overlap, emitting a <=950-char
    prompt_block for WorldBench judges and micode builders.

Strictly CPU only. Hard-refuses GPU-1 tokens and frozen baseline filenames.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import tempfile
import time
from pathlib import Path
from typing import Any, Iterable, Optional

SCHEMA = "cereworld.taste_tkg.v1"
DEFAULT_TKG_PATH = Path("/var/lib/axon-forge/telemetry/cereworld_taste_tkg.json")
DEFAULT_RECEIPTS_PATH = Path("/var/lib/axon-forge/telemetry/dual_world_judge_receipts.jsonl")

FORBIDDEN_GPU1_TOKENS: tuple[str, ...] = (
    "cuda:1", "gpu1", "gpu-1", "cere-t4", "prod-t4", ":18307", ":18308",
)
FROZEN_BASELINES: frozenset[str] = frozenset({
    "axon_tools_perf_baseline.json",
    "trainbench_baseline.json",
    "trainbench_track_b_baseline.json",
})

COUNCIL_TEACHERS: tuple[str, ...] = (
    "neon_frontier", "fable_5_2", "astra_6_3",
)

PROMPT_BLOCK_MAX = 950

# 9-slot trigger readings; values above/below thresholds fire guardrail notes.
SLOT_TRIGGERS: dict[str, dict[str, float]] = {
    "vjepa_motion_100": {"below": 75.0, "note": "motion bland: add characterful motion"},
    "loop_seam_db": {"above": 3.0, "note": "audible music loop seam (>3.0 dB)"},
    "overlap_count": {"above": 0.0, "note": "prop/geometry overlap detected"},
    "clipping_events": {"above": 0.0, "note": "audio clipping detected"},
    "crest_db": {"below": 8.0, "note": "crest <8 dB: mix too squashed"},
    "clap_margin": {"below": 0.05, "note": "CLAP semantic margin low"},
    "hud_legibility": {"below": 0.6, "note": "HUD text fails legibility"},
    "face_uv_error_px": {"above": 8.0, "note": "face UV projection off >8px"},
    "hud_overdraw": {"above": 0.35, "note": "HUD overdraw heavy: thin panels"},
}


# ---------------------------------------------------------------------------
# Safety
# ---------------------------------------------------------------------------


class TasteTKGPolicyError(PermissionError):
    """Raised on any GPU-1 or frozen-baseline policy violation."""


def assert_safe_target(target: Any, ctx: str = "target") -> str:
    """Refuse GPU-1 tokens and frozen baseline filenames. Returns clean str."""
    text = str(target or "")
    low = text.lower()
    for tok in FORBIDDEN_GPU1_TOKENS:
        if tok in low:
            raise TasteTKGPolicyError(f"Denied GPU-1 token {tok!r} in {ctx}: {text!r}")
    name = Path(text).name if text else ""
    if name in FROZEN_BASELINES:
        raise TasteTKGPolicyError(f"Denied frozen baseline {text!r}")
    return text


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    assert_safe_target(path, "path")
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=str(path.parent), prefix=".tkg_", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2, sort_keys=True)
            fh.write("\n")
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            try:
                os.unlink(tmp)
            except OSError:
                pass


def _now_iso() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def _norm_sig(text: str) -> str:
    low = re.sub(r"\s+", " ", str(text or "").strip().lower())
    return hashlib.sha1(low.encode("utf-8")).hexdigest()[:16]


def _load_tkg(tkg_path: Path) -> dict[str, Any]:
    p = assert_safe_target(tkg_path, "path")
    path = Path(p)
    if not path.exists():
        return {"schema": SCHEMA, "nodes": {}, "updated_utc": _now_iso()}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        data = {}
    if data.get("schema") != SCHEMA or not isinstance(data.get("nodes"), dict):
        data = {"schema": SCHEMA, "nodes": {}, "updated_utc": _now_iso()}
    return data


def _save_tkg(tkg_path: Path, data: dict[str, Any]) -> None:
    data["schema"] = SCHEMA
    data["updated_utc"] = _now_iso()
    _atomic_write_json(Path(assert_safe_target(tkg_path, "path")), data)



# ---------------------------------------------------------------------------
# Seeded Causal Craft Rules, Anti-Pattern Guardrails & Musicality Rules
# ---------------------------------------------------------------------------

PILLAR_ENGINE_HOOKS: dict[str, str] = {
    "hud": "cereworld_unified_engine.py::#gameHudPill,.topbar,.action-dock",
    "driving": "cereworld_three_pbr_renderer.py::starterCar,animate(drivingEnt)",
    "attacks_combat_vfx": "cereworld_three_pbr_renderer.py::spawnSlashArcVfx,rpgFight",
    "animations": "cereworld_three_pbr_renderer.py::drawRiggedHuman,melGroup,townNpcs",
    "avatar_faces": "cereworld_hunyuan3d_sculpt_factory.py::project_uvs_and_autoskin,_build_humanoid_atlas",
    "visuals_aethergate": "cereworld_three_pbr_renderer.py::arenaFloor,ROOMS.sanctum",
    "visuals_sunset_speedway": "cereworld_biome_maps.py::_buildModernRacingBiome",
    "visuals_zen_sanctuary": "cereworld_biome_maps.py::_buildZenSanctuaryBiome",
    "zone_map_art_direction": "cereworld_three_pbr_renderer.py::ROOMS,goRoom,ATMOS_PRESETS",
    "music": "fusen_specialist_lanes.py::evaluate_audio_taste,_OMNI_AUDIO_CRITIC_WORKER",
    "sfx": "fusen_specialist_lanes.py::evaluate_audio_taste",
}


SEED_NODES: list[dict[str, Any]] = [
    {
        "id": "craft_zen_glb_harmonization",
        "kind": "craft_rule",
        "pillar": "visuals_zen_sanctuary",
        "biome": "zen_sanctuary",
        "wave_id": "wave23",
        "elo_delta": 193.4,
        "symptom": "Detailed GPU-0 sculpted Pagoda/Torii GLBs clash against untextured white lanterns and plain green bamboo cylinders",
        "rubric_check": "Verify surrounding procedural stone lanterns, bamboo stalks, koi pond rim, and sunlight warmth match sculpted GLB landmarks",
        "fix_recipe": "Apply procedural mossy granite texture + dark slate roofs on lanterns, segmented dark-jade bamboo node texture, mossy pond rim torus, and warm golden-hour sunlight (0xffd28a, int 2.35)",
        "slot_triggers": ["geo3d"],
        "keywords": ["zen", "pagoda", "torii", "lantern", "bamboo", "pond", "golden", "harmony", "glb"],
    },
    {
        "id": "craft_speedway_centerline_supercar",
        "kind": "craft_rule",
        "pillar": "driving",
        "biome": "sunset_speedway",
        "wave_id": "wave23_26",
        "elo_delta": 96.1,
        "symptom": "Car drifts onto outer red/white FIA curb slabs or looks flat with solid-white taillights and unfeathered exhaust",
        "rubric_check": "Confirm car stays centered on dark weathered asphalt racing line (r=30.5), exposes metallic alloy rims + red LED taillights, and emits compact feathered exhaust plumes clear of the HUD",
        "fix_recipe": "Use inward steering sign (tanRot - laneBias), clamp asphalt bounds [25.2, 35.8], add chrome 5-spoke rim cylinders + crimson brake calipers + red LED tailbar + 0.78m alpha-faded -Z plasma cones",
        "slot_triggers": ["vjepa_motion_100"],
        "keywords": ["driving", "speedway", "car", "curb", "exhaust", "tire", "rim", "taillight", "drift"],
    },
    {
        "id": "craft_combat_crescent_slash_boss_rim",
        "kind": "craft_rule",
        "pillar": "attacks_combat_vfx",
        "biome": "aethergate_frontier",
        "wave_id": "wave25_26",
        "elo_delta": 177.1,
        "symptom": "Blunt polygonal RingGeometry slash trails, stiff dark boss blending into dark hills, or flat dark arena floor",
        "rubric_check": "Verify weapon slash arcs taper smoothly to sharp points with hot white-gold core, boss has clear rim backlight + recoil tilt/flash, and arena floor has cracked basalt texture",
        "fix_recipe": "Render 256x256 angularly-tapered crescent canvas texture tilted across boss chest, add molten-orange rim PointLight behind boss, trigger boss recoil tilt + armor emissive flash, and use thin (1.18..1.34) shockwave ring",
        "slot_triggers": ["vjepa_motion_100", "pose"],
        "keywords": ["combat", "slash", "vfx", "boss", "korrath", "arena", "spark", "recoil", "basalt"],
    },
    {
        "id": "craft_avatar_22k_multiview_tight_uv",
        "kind": "craft_rule",
        "pillar": "avatar_faces",
        "biome": "aethergate_frontier",
        "wave_id": "wave27",
        "elo_delta": 120.0,
        "symptom": "Smeared chin/mouth seam or hair bleeding down over eyes on close-up character faces, or flat striped back of head",
        "rubric_check": "Inspect close-up face alignment of eyes/nose/lips/chin, absence of floating sprite badges over face, and real back-of-hair texture",
        "fix_recipe": "Sculpt at 22,000 tris + 304 octree, render 1024x1024 front + real back Z-Image-Turbo sheets, crop with 0px tight_bbox, pack 2048x2048 4-quadrant UV atlas with 4x super-resolved head quadrant (y>=0.73) + derived normal map",
        "slot_triggers": ["face_uv_error_px", "pose"],
        "keywords": ["avatar", "face", "closeup", "uv", "head", "hair", "kael", "aurelia", "sculpt"],
    },
    {
        "id": "craft_obsidian_gold_rpg_hud",
        "kind": "craft_rule",
        "pillar": "hud",
        "biome": "aethergate_frontier",
        "wave_id": "wave25_26",
        "elo_delta": 110.0,
        "symptom": "Cramped small HP/Gold bar, low-contrast web dropdown pills over bright sky, or illegible unoutlined NPC nameplate over bright crystal",
        "rubric_check": "Verify >=14px Vitality & Gold typography, wide beveled HP bar, high-contrast obsidian-gold topbar contrast over sky, crisp gold-rimmed skill keybind badges, and dark-outlined NPC nameplates",
        "fix_recipe": "Style #gameHudPill at 14px with 128x10px beveled emerald-gold HP bar and divided Gold readout; keep rgba(7,12,22,0.82) pill backing behind topbar controls; draw 6px obsidian strokeText outline on NPC nameplates",
        "slot_triggers": ["overlap_count", "hud_legibility", "hud_overdraw"],
        "keywords": ["hud", "ui", "topbar", "dropdown", "vitality", "gold", "nameplate", "keybind", "contrast"],
    },
    {
        "id": "craft_living_aurelia_choreography",
        "kind": "craft_rule",
        "pillar": "animations",
        "biome": "aethergate_frontier",
        "wave_id": "wave25",
        "elo_delta": 85.0,
        "symptom": "Central Guardian NPC or courtyard townsfolk appear frozen in identical poses across t1-t4",
        "rubric_check": "Confirm continuous gaze sweep, torso sway, breathing/levitation bob, orbiting arcane motes, and brisk background NPC traversal across t1-t4",
        "fix_recipe": "Blend continuous sweeping yaw + gentle levitation bob + body sway + 4 orbiting golden-emerald arcane orbs around Aurelia, and raise townNpcs patrol speeds to 0.22..0.28",
        "slot_triggers": ["vjepa_motion_100", "pose"],
        "keywords": ["animation", "idle", "frozen", "aurelia", "npc", "motion", "breathing", "sway"],
    },
    # Permanent Anti-Pattern Guardrails (from verified negative Elo regressions!)
    {
        "id": "anti_feedback_btn_viewport_stretch",
        "kind": "anti_pattern",
        "pillar": "hud",
        "biome": "all",
        "wave_id": "wave23",
        "elo_delta": -150.0,
        "symptom": "Setting top+left CSS with !important on a fixed button that already has inline bottom+right stretches it into a giant dark oval covering 80% of the viewport",
        "rubric_check": "Check fixed HUD buttons never simultaneously set top+bottom or left+right without resetting opposite edges to auto",
        "fix_recipe": "Always pair top/right overrides with bottom:auto !important; left:auto !important; width:auto !important; height:auto !important;",
        "slot_triggers": ["hud_overdraw", "overlap_count"],
        "keywords": ["feedback", "oval", "overlay", "fixed", "css", "stretch", "hud", "button"],
    },
    {
        "id": "anti_transparent_text_over_pale_sky",
        "kind": "anti_pattern",
        "pillar": "hud",
        "biome": "all",
        "wave_id": "wave25",
        "elo_delta": -57.7,
        "symptom": "Removing dark translucent backing behind top-left gold labels/selects makes text wash out and fail legibility against pale sky",
        "rubric_check": "Check WCAG contrast of top-left world/zone/language controls against brightest skybox zenith",
        "fix_recipe": "Keep subtle rgba(7,12,22,0.82) backdrop-blur obsidian backing + gold hairline border behind all sky-adjacent HUD text",
        "slot_triggers": ["hud_legibility"],
        "keywords": ["sky", "contrast", "transparent", "topbar", "select", "legibility", "hud"],
    },
    {
        "id": "anti_padded_bbox_uv_face_shift",
        "kind": "anti_pattern",
        "pillar": "avatar_faces",
        "biome": "all",
        "wave_id": "wave26",
        "elo_delta": -80.0,
        "symptom": "Using +24px padded cutout bbox for UV texture cropping shifts face features down by half a head so hair covers eyes",
        "rubric_check": "Verify UV texture crop uses exact 0px tight foreground bbox computed pre-sole_cut",
        "fix_recipe": "Separate padded 518x518 Hunyuan3D conditioning cutout from tight_bbox 0px UV atlas crop",
        "slot_triggers": ["face_uv_error_px"],
        "keywords": ["uv", "face", "bbox", "padding", "hair", "eyes", "avatar", "sculpt"],
    },
    {
        "id": "anti_opaque_boss_shock_pancake",
        "kind": "anti_pattern",
        "pillar": "attacks_combat_vfx",
        "biome": "aethergate_frontier",
        "wave_id": "wave25",
        "elo_delta": -40.0,
        "symptom": "Thick RingGeometry(0.6, 1.35) at high opacity renders as a flat opaque orange pancake under boss feet",
        "rubric_check": "Ensure ground shockwaves are thin feathered rings (thickness <= 0.18m, opacity <= 0.45) rather than filled discs",
        "fix_recipe": "Use RingGeometry(1.18, 1.34, 36) at opacity 0.45 with AdditiveBlending",
        "slot_triggers": [],
        "keywords": ["shockwave", "ring", "orange", "disc", "boss", "combat", "vfx", "arena"],
    },
    {
        "id": "anti_oversized_exhaust_hud_collision",
        "kind": "anti_pattern",
        "pillar": "driving",
        "biome": "sunset_speedway",
        "wave_id": "wave25",
        "elo_delta": -35.0,
        "symptom": "Unfeathered 1.95m exhaust cones scaled 2x along -Z shoot straight through the bottom driving HUD bar",
        "rubric_check": "Verify exhaust plumes stay compact (<1.2m total) with longitudinal alpha fade clear of bottom HUD",
        "fix_recipe": "Clamp outer flame cone to 0.78m with longitudinal white-to-transparent CanvasTexture fade and max Z scale 1.2",
        "slot_triggers": ["vjepa_motion_100"],
        "keywords": ["exhaust", "flame", "cone", "hud", "driving", "collision", "speedway"],
    },
    # Musicality & Mix Rules (4 explicit subscores!)
    {
        "id": "music_melody_progression",
        "kind": "musicality_rule",
        "pillar": "music",
        "biome": "all",
        "wave_id": "wave28",
        "elo_delta": 40.0,
        "symptom": "Static 4-bar repetitive loop with no thematic development, cadence, or harmonic movement",
        "rubric_check": "Score melody_progression (0..10): verify distinct A/B phrasing, counter-melody or harmonic shift across 8-16 bars, loudness_arc_db >= 2.0",
        "fix_recipe": "Re-compose BGM with clear A-B-A' motif progression, evolving bass harmony, and dynamic instrument entry/exit",
        "slot_triggers": ["clap_margin"],
        "keywords": ["music", "melody", "progression", "loop", "bgm", "harmonic", "ost"],
    },
    {
        "id": "music_seamless_looping",
        "kind": "musicality_rule",
        "pillar": "music",
        "biome": "all",
        "wave_id": "wave28",
        "elo_delta": 35.0,
        "symptom": "Audible click, pop, reverb cutoff, or volume jump at track loop wraparound",
        "rubric_check": "Score seamless_looping (0..10): enforce loop_seam_db <= 3.0 dB between last 120ms and first 120ms with zero DC click",
        "fix_recipe": "Crossfade reverb tail back into bar 1 (equal-power 250ms wrap crossfade) and trim exact beat boundary",
        "slot_triggers": ["loop_seam_db"],
        "keywords": ["music", "loop", "seam", "click", "pop", "crossfade", "bgm"],
    },
    {
        "id": "music_dynamic_range_headroom",
        "kind": "musicality_rule",
        "pillar": "music",
        "biome": "all",
        "wave_id": "wave28",
        "elo_delta": 30.0,
        "symptom": "Brickwalled over-compressed mix (<6 dB crest) or digital clipping (>0 clipped samples)",
        "rubric_check": "Score dynamic_range (0..10): require 0 clipped samples, balanced loudness (-24..-11 dBFS), and 8..16 dB crest factor",
        "fix_recipe": "Master with gentle -1.5 dBFS true-peak limiter, remove mud at 250-400 Hz, and preserve transient dynamics",
        "slot_triggers": ["clipping_events", "crest_db"],
        "keywords": ["music", "dynamic", "range", "clipping", "loudness", "mix", "headroom"],
    },
    {
        "id": "music_instrument_realism",
        "kind": "musicality_rule",
        "pillar": "music",
        "biome": "all",
        "wave_id": "wave28",
        "elo_delta": 45.0,
        "symptom": "Harsh synthetic MIDI timbres, metallic phase artifacts, or thin lifeless instrumentation",
        "rubric_check": "Score instrument_realism (0..10): pair Qwen2.5-Omni-7B timbre critique with CLAP aesthetic margin >= 0.08 and clean AudioSet tags",
        "fix_recipe": "Layer realistic acoustic/orchestral expressions, subtle room convolution reverb, and velocity humanization to remove synthetic artifacts",
        "slot_triggers": ["clap_margin"],
        "keywords": ["music", "instrument", "realism", "synthetic", "midi", "timbre", "artifacts", "omni"],
    },
    # Fable-5.2 Technical Engineering Playbook Nodes (exact shader/PBR/CSS/DSP parameters + engine hooks)
    {
        "id": "tech_pbr_car_clearcoat_ibl",
        "kind": "craft_rule",
        "pillar": "driving",
        "biome": "sunset_speedway",
        "wave_id": "fable52_playbook",
        "elo_delta": 80.0,
        "symptom": "Supercar fascia reads blocky/flat with low specular breakup or indistinct wheels/taillights",
        "rubric_check": "Verify PBR clearcoat=1.0, clearcoatRoughness=0.08, metallic=0.65, roughness=0.22, recessed crimson emissive LEDs, 5-spoke chrome rims, and underbody contact shadow",
        "fix_recipe": "Apply MeshPhysicalMaterial(clearcoat=1.0, clearcoatRoughness=0.08, metalness=0.65, roughness=0.22, envMapIntensity=1.25), emissive=0xff1122 (intensity=2.2) rear LEDs, metallic rim=0xd8dee6 (roughness=0.16), and 0.78m alpha-faded additive -Z flame cones",
        "slot_triggers": ["vjepa_motion_100"],
        "teachers": ["fable_5_2", "neon_frontier"],
        "keywords": ["pbr", "clearcoat", "roughness", "metalness", "ibl", "car", "rim", "taillight", "driving"],
    },
    {
        "id": "tech_hdr_blade_socket_ribbon",
        "kind": "craft_rule",
        "pillar": "attacks_combat_vfx",
        "biome": "aethergate_frontier",
        "wave_id": "fable52_playbook",
        "elo_delta": 90.0,
        "symptom": "Weapon slash trail reads as flat opaque card without HDR bloom, directional sparks, or boss hit-react",
        "rubric_check": "Verify tapered additive crescent/ribbon with blazing white core, impact PointLight intensity>=7.5, directional sparks, 0.06s hitstop, and visible boss recoil tilt",
        "fix_recipe": "Build 256x256 angularly-tapered additive crescent ribbon tilted diagonally across boss chest, pair with impact PointLight(0xff6b24, intensity=8.2), 48 directional sparks, 0.06s hitstop, and boss recoil rotation.x=-0.26 + emissive=0xff4500 flash",
        "slot_triggers": ["vjepa_motion_100", "pose"],
        "teachers": ["fable_5_2", "neon_frontier"],
        "keywords": ["hdr", "ribbon", "additive", "bloom", "emissive", "recoil", "slash", "vfx", "boss"],
    },
    {
        "id": "tech_height_fog_sky_harmony",
        "kind": "craft_rule",
        "pillar": "zone_map_art_direction",
        "biome": "all",
        "wave_id": "fable52_playbook",
        "elo_delta": 75.0,
        "symptom": "Distant dark hills read as flat pasted silhouettes or hero towers clip the top viewport edge",
        "rubric_check": "Verify FogExp2 horizon color matches skybox horizon (delta_rgb<45), PCF shadow map 2048x2048 active, and landmark top ndc_y<=0.92 with sky headroom",
        "fix_recipe": "Tune FogExp2 color to horizon sky tone (density=0.0068), enable 2048x2048 PCF directional shadows with bias=-0.0005 + ACESFilmicToneMapping exposure=1.20, and pull establishing ROOMS camera back 15-20% so landmark top ndc_y<=0.92",
        "slot_triggers": ["geo3d"],
        "teachers": ["fable_5_2", "neon_frontier"],
        "keywords": ["fog", "pcf", "shadow", "aces", "ndc", "sky", "horizon", "framing", "camera", "zone"],
    },
    {
        "id": "tech_wcag_hud_hierarchy",
        "kind": "craft_rule",
        "pillar": "hud",
        "biome": "all",
        "wave_id": "fable52_playbook",
        "elo_delta": 85.0,
        "symptom": "HUD labels wash out over bright sky or mix cramped 10px stats and keybinds",
        "rubric_check": "Enforce WCAG pixel contrast>=4.5 on all sky-adjacent HUD text, 14px bold Vitality/Gold hierarchy, 11px gold-rimmed keybind badges, and 0 DOM overlaps",
        "fix_recipe": "Back sky-adjacent .topbar controls with rgba(7,12,22,0.82) + backdrop-filter:blur(8px) + 1px rgba(251,191,36,0.52) border, set #gameHudPill font-size:14px with 128pxx10px beveled HP bar, and style .ds-key as 19px #070c16 circles with 1.5px #fbbf24 border",
        "slot_triggers": ["hud_legibility", "overlap_count", "hud_overdraw"],
        "teachers": ["fable_5_2", "neon_frontier", "astra_6_3"],
        "keywords": ["wcag", "contrast", "hud", "rgba", "14px", "11px", "keybind", "topbar", "legibility"],
    },
    {
        "id": "tech_layered_idle_phase_offsets",
        "kind": "craft_rule",
        "pillar": "animations",
        "biome": "aethergate_frontier",
        "wave_id": "fable52_playbook",
        "elo_delta": 70.0,
        "symptom": "Hero or foreground NPCs hold static frozen silhouettes across t1-t4",
        "rubric_check": "Verify layered Torso/Head/Arm breathing + weight shift with per-NPC phase offsets, V-JEPA 2>=78, and foot_slide_m<=0.12",
        "fix_recipe": "Drive layered skeletal idle in drawRiggedHuman (Torso.rotation.x=0.03+0.045*sin, Head.rotation.y=0.24*sin, ArmL/R=+-0.24*sin) with per-NPC phase offsets, continuous Aurelia gaze sweep + 4 orbiting arcane orbs, and patrol speed 0.22..0.28",
        "slot_triggers": ["vjepa_motion_100", "pose"],
        "teachers": ["fable_5_2", "neon_frontier"],
        "keywords": ["bone", "rig", "idle", "phase", "breathing", "sway", "vjepa", "animations"],
    },
    {
        "id": "tech_bgm_loop_mastering",
        "kind": "musicality_rule",
        "pillar": "music",
        "biome": "all",
        "wave_id": "fable52_playbook",
        "elo_delta": 60.0,
        "symptom": "BGM loop exhibits audible wrap seam, flat loudness, clipping, or synthetic MIDI artifacts",
        "rubric_check": "Verify loop_seam_db<=3.0 dB, 0 clipped samples, dynamic crest 8..16 dB, loudness_arc_db>=2.0 dB, and Qwen2.5-Omni-7B musicality>=8.0/10",
        "fix_recipe": "Master BGM to -1.5 dBFS peak with 10-14 dB crest, apply 250ms equal-power wrap crossfade on reverb tail (loop_seam_db<=2.5 dB), add A-B-A' harmonic modulation across 8-16 bars, and layer acoustic room reverb",
        "slot_triggers": ["loop_seam_db", "clipping_events", "crest_db", "clap_margin"],
        "teachers": ["fable_5_2", "neon_frontier"],
        "keywords": ["loop_seam", "dbfs", "crest", "crossfade", "reverb", "music", "melody", "mastering"],
    },
]


def _ensure_seeded(data: dict[str, Any]) -> int:
    nodes = data.setdefault("nodes", {})
    added = 0
    now = _now_iso()
    for sn in SEED_NODES:
        nid = sn["id"]
        if nid not in nodes:
            entry = dict(sn)
            entry.setdefault("hits", 1)
            entry.setdefault("teachers", ["cereworld_wave_telemetry"])
            entry.setdefault("updated_utc", now)
            entry["engine_hook"] = entry.get("engine_hook") or PILLAR_ENGINE_HOOKS.get(str(entry.get("pillar") or ""), "")
            entry["tech_density"] = round(_tech_density(str(entry.get("fix_recipe") or "")), 2)
            nodes[nid] = entry
            added += 1
        else:
            nd = nodes[nid]
            if not nd.get("engine_hook"):
                nd["engine_hook"] = PILLAR_ENGINE_HOOKS.get(str(nd.get("pillar") or ""), "")
            if "tech_density" not in nd:
                nd["tech_density"] = round(_tech_density(str(nd.get("fix_recipe") or "")), 2)
    return added


def _infer_biome(domain: str) -> str:
    d = str(domain or "").lower()
    if "speedway" in d or "driving" in d:
        return "sunset_speedway"
    if "zen" in d:
        return "zen_sanctuary"
    if "aethergate" in d or "combat" in d or "hud" in d or "anim" in d or "avatar" in d:
        return "aethergate_frontier"
    return "all"


def _tokenize(text: str) -> set[str]:
    return {t for t in re.findall(r"[a-z0-9_]+", str(text or "").lower()) if len(t) >= 3}


# ---------------------------------------------------------------------------
# Fable-5.2 technical engineering density
# ---------------------------------------------------------------------------

TECH_TERM_RE = re.compile(
    r"""(?xi)
      \b(pbr | clearcoat | roughness | metalness | emissive | ssao | pcf | pcss | ibl
        | aces | hdr | bloom | uv | normal | bone | rig | socket | ribbon | additive
        | wcag | contrast | loop_seam | dbfs | crest | crossfade | reverb | recoil
        | ndc | fov | lod | instanced)\b
    """,
)
# Unit-suffixed terms (px values, dB values) counted alongside bare tokens.
TECH_UNIT_RE = re.compile(r"(?i)\b(\d+(?:\.\d+)?\s*(?:px|db|dbfs))\b")
TECH_NUM_RE = re.compile(r"(?i)(?:0x[0-9a-f]{3,8}|\d+\.\d+|\d+(?:px|db|dbfs))")


def _tech_density(text: str) -> float:
    """Count unique engineering terms + numeric parameters in a recipe string.

    Higher density means the recipe carries exact shader/PBR/CSS/DSP engineering
    values rather than generic advice.
    """
    t = str(text or "")
    terms = {m.group(0).lower() for m in TECH_TERM_RE.finditer(t)}
    terms |= {m.group(0).lower().replace(" ", "") for m in TECH_UNIT_RE.finditer(t)}
    nums = len(TECH_NUM_RE.findall(t))
    return float(len(terms) + nums)


def sync_taste_tkg(
    tkg_path: Path = DEFAULT_TKG_PATH,
    receipts_path: Path = DEFAULT_RECEIPTS_PATH,
) -> dict[str, Any]:
    """Idempotently seed causal wave nodes and ingest all Frontier Council receipts."""
    assert_safe_target(tkg_path, "tkg_path")
    assert_safe_target(receipts_path, "receipts_path")
    data = _load_tkg(tkg_path)
    seeded = _ensure_seeded(data)
    nodes = data["nodes"]

    receipts_read = 0
    receipts_skipped_dup = 0
    ingested_new = 0
    updated_existing = 0
    seen_sigs: set[str] = set(data.get("seen_receipt_sigs") or [])
    rpath = Path(receipts_path)
    if rpath.is_file():
        for raw in rpath.read_text(encoding="utf-8", errors="ignore").splitlines():
            line = raw.strip()
            if not line:
                continue
            rec_sig = hashlib.sha1(line.encode("utf-8")).hexdigest()[:16]
            if rec_sig in seen_sigs:
                receipts_skipped_dup += 1
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            seen_sigs.add(rec_sig)
            receipts_read += 1
            domain = str(rec.get("domain") or "general").strip().lower()
            biome = _infer_biome(domain)
            ts = str(rec.get("ts_utc") or _now_iso())

            # Collect teacher-attributed fixes from council_fixes or frontier_fixes
            c_fixes = rec.get("council_fixes")
            fix_pairs: list[tuple[str, str]] = []
            if isinstance(c_fixes, dict):
                for teacher, flist in c_fixes.items():
                    if teacher not in COUNCIL_TEACHERS:
                        continue
                    if isinstance(flist, list):
                        for fx in flist[:2]:
                            s = str(fx or "").strip()
                            if len(s) >= 24:
                                fix_pairs.append((teacher, s))
            if not fix_pairs:
                for fx in (rec.get("frontier_fixes") or [])[:2]:
                    s = str(fx or "").strip()
                    if len(s) >= 24:
                        fix_pairs.append(("neon_frontier", s))

            defects = [str(x).strip() for x in (rec.get("neon_defects") or []) if str(x).strip()]
            symptom = defects[0][:220] if defects else f"Frontier visual gap on {domain}"

            for teacher, fix_text in fix_pairs:
                sig = _norm_sig(f"{domain}|{fix_text[:110]}")
                nid = f"council_{sig}"
                tdens = round(_tech_density(fix_text), 2)
                hook = PILLAR_ENGINE_HOOKS.get(domain, "")
                if nid in nodes:
                    nd = nodes[nid]
                    tset = set(nd.get("teachers") or [])
                    tset.add(teacher)
                    nd["teachers"] = sorted(tset)
                    nd["hits"] = int(nd.get("hits", 1)) + 1
                    nd["tech_density"] = max(float(nd.get("tech_density", 0.0)), tdens)
                    if hook and not nd.get("engine_hook"):
                        nd["engine_hook"] = hook
                    nd["updated_utc"] = ts
                    updated_existing += 1
                else:
                    nodes[nid] = {
                        "id": nid,
                        "kind": "council_insight",
                        "pillar": domain,
                        "biome": biome,
                        "wave_id": "council_live",
                        "elo_delta": 0.0,
                        "symptom": symptom,
                        "rubric_check": f"Inspect {domain}: {symptom[:140]}",
                        "fix_recipe": fix_text[:280],
                        "engine_hook": hook,
                        "tech_density": tdens,
                        "slot_triggers": [],
                        "keywords": sorted(_tokenize(f"{domain} {symptom} {fix_text}"))[:16],
                        "teachers": [teacher],
                        "hits": 1,
                        "updated_utc": ts,
                    }
                    ingested_new += 1

    # Backfill tech_density & engine_hook on any legacy nodes
    for nd in nodes.values():
        if "tech_density" not in nd:
            nd["tech_density"] = round(_tech_density(str(nd.get("fix_recipe") or "")), 2)
        if not nd.get("engine_hook"):
            nd["engine_hook"] = PILLAR_ENGINE_HOOKS.get(str(nd.get("pillar") or ""), "")
    data["seen_receipt_sigs"] = sorted(seen_sigs)
    _save_tkg(tkg_path, data)
    kind_counts: dict[str, int] = {}
    for nd in nodes.values():
        k = str(nd.get("kind") or "unknown")
        kind_counts[k] = kind_counts.get(k, 0) + 1
    return {
        "ok": True,
        "schema": SCHEMA,
        "tkg_path": str(tkg_path),
        "seeded_added": seeded,
        "receipts_read": receipts_read,
        "receipts_skipped_dup": receipts_skipped_dup,
        "council_nodes_added": ingested_new,
        "council_nodes_updated": updated_existing,
        "total_nodes": len(nodes),
        "kind_counts": kind_counts,
    }


def record_wave_delta(
    wave_id: str,
    pillar: str,
    biome: str,
    summary: str,
    fix_recipe: str,
    elo_delta: float,
    *,
    slot_readings: Optional[dict[str, float]] = None,
    tkg_path: Path = DEFAULT_TKG_PATH,
) -> dict[str, Any]:
    """Record a verified causal wave Elo delta; negative deltas auto-register as anti-pattern guardrails."""
    assert_safe_target(tkg_path, "tkg_path")
    data = _load_tkg(tkg_path)
    _ensure_seeded(data)
    delta = float(elo_delta)
    kind = "anti_pattern" if delta <= -15.0 else ("craft_rule" if delta >= 15.0 else "wave_observation")
    nid = f"wave_{_norm_sig(f'{wave_id}|{pillar}|{summary}')}"
    triggers: list[str] = []
    if isinstance(slot_readings, dict):
        for sk, val in slot_readings.items():
            cfg = SLOT_TRIGGERS.get(sk)
            if not cfg:
                continue
            fval = float(val)
            if ("below" in cfg and fval < cfg["below"]) or ("above" in cfg and fval > cfg["above"]):
                triggers.append(sk)
    data["nodes"][nid] = {
        "id": nid,
        "kind": kind,
        "pillar": str(pillar or "general").strip().lower(),
        "biome": str(biome or "all").strip().lower(),
        "wave_id": str(wave_id),
        "elo_delta": round(delta, 2),
        "symptom": str(summary)[:220],
        "rubric_check": f"[{kind}] Check {pillar}: {str(summary)[:140]}",
        "fix_recipe": str(fix_recipe)[:280],
        "slot_triggers": triggers,
        "keywords": sorted(_tokenize(f"{pillar} {biome} {summary} {fix_recipe}"))[:16],
        "teachers": ["cereworld_wave_telemetry"],
        "hits": 1,
        "updated_utc": _now_iso(),
    }
    _save_tkg(tkg_path, data)
    return {"ok": True, "node_id": nid, "kind": kind, "elo_delta": round(delta, 2), "total_nodes": len(data["nodes"])}


ART_DIRECTION_PROFILES: dict[str, dict[str, str]] = {
    "high_fantasy_rpg": {
        "name": "High-Fantasy RPG (Genshin / Zelda / Elden Horizon)",
        "reference_bar": "Genshin Impact / Breath of the Wild / Elden Ring vistas",
        "lighting_lens": "Warm directional key sun + cool zenith fill, hero rim lighting, crisp architectural silhouettes, luminous plasma/arcane VFX.",
        "material_lens": "Weathered stone + gilded filigree + high-detail 2048px multi-view anime/fantasy faces with grounded boots.",
        "audio_lens": "Heroic orchestral melody progression, seamless 250ms loop crossfade, crisp sword/spell transients.",
    },
    "arcade_motorsport": {
        "name": "Arcade Motorsport (Gran Turismo / Forza / Rocket League)",
        "reference_bar": "Forza Horizon / Gran Turismo / Rocket League Stadium",
        "lighting_lens": "Golden-hour low sun, strong specular asphalt reflections, tire/exhaust motion clarity without HUD occlusion.",
        "material_lens": "Automotive clearcoat=1.0, metallic paint, recessed LEDs, chrome alloy rims, dark weathered tarmac infield.",
        "audio_lens": "Driving synthwave/rock pulse with tight transient punch and dynamic intensity build.",
    },
    "cozy_ghibli_zen": {
        "name": "Cozy Miyazaki / Ghibli Zen Sanctuary",
        "reference_bar": "Studio Ghibli / Ghost of Tsushima Golden Temple / Okami",
        "lighting_lens": "Soft golden-hour mist, atmospheric perspective, warm vermilion-vs-moss color harmony, tranquil koi reflections.",
        "material_lens": "Natural mossy granite lanterns, aged cedar/dark slate caps, organic bamboo segments, zero neon sci-fi clutter.",
        "audio_lens": "Breathing shakuhachi/koto phrasing, gentle dynamics (10-14 dB crest), seamless meditative loop wrap.",
    },
    "grimdark_souls": {
        "name": "Grimdark Boss Arena (Dark Souls / Bloodborne)",
        "reference_bar": "Elden Ring / Dark Souls III Boss Arenas",
        "lighting_lens": "High-contrast obsidian shadows with readable molten/rim silhouette separation (never crushed-black void).",
        "material_lens": "Cracked volcanic basalt, charred iron, glowing ember cracks, weighty impact recoil & hitstop.",
        "audio_lens": "Tension-building choir/brass ostinato with heavy sub-bass boss impacts.",
    },
    "taste_gallery_curator": {
        "name": "3D Taste Gallery & Studio Curator",
        "reference_bar": "AAA Character & Sound Showcase Studio",
        "lighting_lens": "Clean three-point studio key/fill/rim lighting for accurate 360-degree silhouette, face, and PBR finish inspection.",
        "material_lens": "Neutral architectural pedestal stage so candidate characters, props, and VFX stand out clearly for fair A/B voting.",
        "audio_lens": "Clean unmasked A/B soundtrack playback with rapid crossfade and zero background noise floor.",
    },
}

BIOME_DEFAULT_PROFILE: dict[str, str] = {
    "aethergate_frontier": "high_fantasy_rpg",
    "sunset_speedway": "arcade_motorsport",
    "zen_sanctuary": "cozy_ghibli_zen",
    "obsidian_arena": "grimdark_souls",
    "taste_arena": "taste_gallery_curator",
}


def resolve_art_profile(biome: str = "", profile: str = "") -> tuple[str, dict[str, str]]:
    pk = str(profile or "").strip().lower()
    if pk in ART_DIRECTION_PROFILES:
        return pk, ART_DIRECTION_PROFILES[pk]
    bk = str(biome or "").strip().lower()
    mapped = BIOME_DEFAULT_PROFILE.get(bk, "high_fantasy_rpg")
    return mapped, ART_DIRECTION_PROFILES[mapped]


def add_world_fit_edge(
    asset_a: str,
    asset_b: str,
    *,
    category: str,
    target_biome: str,
    winner: str,
    reason: str = "",
    voter: str = "human_player",
    weight: float = 2.0,
    tkg_path: Path = DEFAULT_TKG_PATH,
) -> dict[str, Any]:
    """Record a Contextual World-Fit A/B preference edge + Bradley-Terry Elo update in Taste TKG."""
    assert_safe_target(tkg_path, "tkg_path")
    cat = str(category or "general").strip().lower()
    bio = str(target_biome or "aethergate_frontier").strip().lower()
    a_id = str(asset_a or "").strip()
    b_id = str(asset_b or "").strip()
    w_id = str(winner or "").strip()
    if w_id not in (a_id, b_id):
        raise ValueError(f"winner {w_id!r} must match asset_a {a_id!r} or asset_b {b_id!r}")
    l_id = b_id if w_id == a_id else a_id

    data = _load_tkg(tkg_path)
    _ensure_seeded(data)
    elos: dict[str, dict[str, Any]] = data.setdefault("asset_elos", {})
    edges: dict[str, dict[str, Any]] = data.setdefault("world_fit_edges", {})

    k_w = f"{cat}::{bio}::{w_id}"
    k_l = f"{cat}::{bio}::{l_id}"
    rw = float((elos.get(k_w) or {}).get("elo", 1500.0))
    rl = float((elos.get(k_l) or {}).get("elo", 1500.0))
    exp_w = 1.0 / (1.0 + 10.0 ** ((rl - rw) / 400.0))
    k_fac = 32.0 * max(0.5, min(2.0, float(weight) / 1.5))
    new_rw = round(rw + k_fac * (1.0 - exp_w), 1)
    new_rl = round(rl + k_fac * (0.0 - (1.0 - exp_w)), 1)
    now = _now_iso()

    elos[k_w] = {
        "asset": w_id, "category": cat, "target_biome": bio, "elo": new_rw,
        "wins": int((elos.get(k_w) or {}).get("wins", 0)) + 1,
        "losses": int((elos.get(k_w) or {}).get("losses", 0)),
        "updated_utc": now,
    }
    elos[k_l] = {
        "asset": l_id, "category": cat, "target_biome": bio, "elo": new_rl,
        "wins": int((elos.get(k_l) or {}).get("wins", 0)),
        "losses": int((elos.get(k_l) or {}).get("losses", 0)) + 1,
        "updated_utc": now,
    }

    eid = f"fit_{_norm_sig(f'{cat}|{bio}|{w_id}>{l_id}')}"
    prev = edges.get(eid)
    if prev:
        prev["hits"] = int(prev.get("hits", 1)) + 1
        prev["elo_winner"] = new_rw
        prev["elo_loser"] = new_rl
        if reason:
            prev["reason"] = str(reason)[:220]
        prev["updated_utc"] = now
    else:
        edges[eid] = {
            "id": eid,
            "winner_asset": w_id,
            "loser_asset": l_id,
            "category": cat,
            "target_biome": bio,
            "reason": str(reason or f"{w_id} fits {bio} ({cat}) better than {l_id}")[:220],
            "voter": str(voter or "human_player"),
            "weight": float(weight),
            "hits": 1,
            "elo_winner": new_rw,
            "elo_loser": new_rl,
            "updated_utc": now,
        }
    _save_tkg(tkg_path, data)
    return {
        "ok": True,
        "edge_id": eid,
        "category": cat,
        "target_biome": bio,
        "winner": w_id,
        "loser": l_id,
        "elo_winner": new_rw,
        "elo_loser": new_rl,
        "total_edges": len(edges),
    }


def query_world_fit(
    *,
    target_biome: str = "",
    category: str = "",
    limit: int = 8,
    tkg_path: Path = DEFAULT_TKG_PATH,
) -> dict[str, Any]:
    """Query contextual World-Fit leaderboard and relational edges for a biome/category."""
    assert_safe_target(tkg_path, "tkg_path")
    data = _load_tkg(tkg_path)
    bio = str(target_biome or "").strip().lower()
    cat = str(category or "").strip().lower()

    elos = list((data.get("asset_elos") or {}).values())
    if bio:
        elos = [e for e in elos if str(e.get("target_biome") or "").lower() == bio]
    if cat:
        elos = [e for e in elos if str(e.get("category") or "").lower() == cat]
    elos.sort(key=lambda e: (-float(e.get("elo", 1500.0)), -int(e.get("wins", 0)), str(e.get("asset"))))

    edges = list((data.get("world_fit_edges") or {}).values())
    if bio:
        edges = [e for e in edges if str(e.get("target_biome") or "").lower() == bio]
    if cat:
        edges = [e for e in edges if str(e.get("category") or "").lower() == cat]
    edges.sort(key=lambda e: (-float(e.get("weight", 1.0)) * int(e.get("hits", 1)), -float(e.get("elo_winner", 1500.0))))

    return {
        "ok": True,
        "target_biome": bio or "all",
        "category": cat or "all",
        "leaderboard": elos[: max(1, int(limit))],
        "edges": edges[: max(1, int(limit))],
        "total_edges": len(edges),
    }


def record_empirical_fix_outcome(
    node_id_or_keyword: str,
    measured_elo_delta: float,
    *,
    wave_id: str = "",
    tkg_path: Path = DEFAULT_TKG_PATH,
) -> dict[str, Any]:
    """Record actual measured post-ship Elo gain for a Taste TKG rule so high-ROI fixes rank first."""
    assert_safe_target(tkg_path, "tkg_path")
    data = _load_tkg(tkg_path)
    _ensure_seeded(data)
    nodes = data.get("nodes") or {}
    key = str(node_id_or_keyword or "").strip()
    target_nd = nodes.get(key)
    if target_nd is None:
        klow = key.lower()
        for nd in nodes.values():
            blob = f"{nd.get('id','')} {nd.get('symptom','')} {nd.get('fix_recipe','')}".lower()
            if klow and klow in blob:
                target_nd = nd
                break
    if target_nd is None:
        return {"ok": False, "error": f"no Taste TKG node matched {key!r}"}

    gains = list(target_nd.get("empirical_elo_gains") or [])
    gains.append({"wave_id": str(wave_id), "elo_delta": round(float(measured_elo_delta), 2), "ts_utc": _now_iso()})
    vals = [float(g["elo_delta"]) for g in gains]
    target_nd["empirical_elo_gains"] = gains[-24:]
    target_nd["empirical_trials"] = int(target_nd.get("empirical_trials", 0)) + 1
    target_nd["mean_empirical_elo_gain"] = round(sum(vals) / max(1, len(vals)), 2)
    target_nd["updated_utc"] = _now_iso()
    _save_tkg(tkg_path, data)
    return {
        "ok": True,
        "node_id": target_nd["id"],
        "empirical_trials": target_nd["empirical_trials"],
        "mean_empirical_elo_gain": target_nd["mean_empirical_elo_gain"],
    }


def add_human_director_rule(
    transcript: str,
    *,
    pillar: str = "general",
    biome: str = "all",
    url: str = "",
    tkg_path: Path = DEFAULT_TKG_PATH,
) -> dict[str, Any]:
    """Upsert a kind='human_director' node (weight=2.0, teachers=['human_director']) deduplicated by normalized signature."""
    assert_safe_target(tkg_path, "tkg_path")
    sig = _norm_sig(transcript)
    nid = f"director_{sig}"
    data = _load_tkg(tkg_path)
    _ensure_seeded(data)
    now = _now_iso()
    if nid in data["nodes"]:
        nd = data["nodes"][nid]
        nd["hits"] = int(nd.get("hits", 1)) + 1
        nd["updated_utc"] = now
        _save_tkg(tkg_path, data)
        return {"ok": True, "node_id": nid, "created": False, "total_nodes": len(data["nodes"])}
    data["nodes"][nid] = {
        "id": nid,
        "kind": "human_director",
        "pillar": str(pillar or "general").strip().lower(),
        "biome": str(biome or "all").strip().lower(),
        "wave_id": "human_feedback",
        "elo_delta": 0.0,
        "symptom": str(transcript)[:220],
        "rubric_check": f"[DIRECTOR] {str(transcript)[:140]}",
        "fix_recipe": str(transcript)[:280],
        "url": str(url or ""),
        "slot_triggers": [],
        "keywords": sorted(_tokenize(transcript))[:16],
        "teachers": ["human_director"],
        "weight": 2.0,
        "hits": 1,
        "updated_utc": now,
    }
    _save_tkg(tkg_path, data)
    return {"ok": True, "node_id": nid, "created": True, "total_nodes": len(data["nodes"])}


def query_taste_tkg(
    *,
    pillar: str = "",
    biome: str = "",
    profile: str = "",
    slot_readings: Optional[dict[str, float]] = None,
    query_text: str = "",
    top_k: int = 6,
    tkg_path: Path = DEFAULT_TKG_PATH,
) -> dict[str, Any]:
    """Fast (<10ms) retrieval of rubric checks, exact fix recipes, art-direction profile & world-fit edges."""
    t0 = time.perf_counter()
    assert_safe_target(tkg_path, "tkg_path")
    data = _load_tkg(tkg_path)
    if not data.get("nodes"):
        _ensure_seeded(data)
    nodes = data.get("nodes") or {}
    prof_key, prof_cfg = resolve_art_profile(biome=biome, profile=profile)

    p_low = str(pillar or "").strip().lower()
    b_low = str(biome or "").strip().lower()
    q_toks = _tokenize(f"{p_low} {b_low} {query_text}")

    fired_slots: set[str] = set()
    slot_notes: list[str] = []
    if isinstance(slot_readings, dict):
        for sk, val in slot_readings.items():
            cfg = SLOT_TRIGGERS.get(sk)
            if not cfg:
                continue
            try:
                fval = float(val)
            except (TypeError, ValueError):
                continue
            if ("below" in cfg and fval < cfg["below"]) or ("above" in cfg and fval > cfg["above"]):
                fired_slots.add(sk)
                slot_notes.append(f"{sk}={fval:.2f}: {cfg['note']}")

    scored: list[tuple[float, dict[str, Any]]] = []
    for nd in nodes.values():
        sc = 0.0
        npil = str(nd.get("pillar") or "").lower()
        nbio = str(nd.get("biome") or "").lower()
        nkind = str(nd.get("kind") or "")
        if p_low and (npil == p_low or p_low in npil or npil in p_low):
            sc += 5.0
        if b_low and (nbio == b_low or nbio == "all"):
            sc += 2.0 if nbio == b_low else 0.5
        ntrig = set(nd.get("slot_triggers") or [])
        if fired_slots and ntrig:
            sc += 4.5 * len(fired_slots & ntrig)
        ntoks = set(nd.get("keywords") or []) | _tokenize(f"{nd.get('symptom','')} {nd.get('fix_recipe','')}")
        if q_toks and ntoks:
            sc += 0.9 * len(q_toks & ntoks)
        # Human director rules always take top priority
        if nkind == "human_director":
            sc += 4.0
            sc += float(nd.get("weight", 2.0))
        elif nkind == "anti_pattern":
            sc += 2.2
        elif nkind in ("craft_rule", "musicality_rule"):
            sc += 1.8
        t_list = set(nd.get("teachers") or [])
        if "fable_5_2" in t_list:
            sc += 2.2
        if "neon_frontier" in t_list:
            sc += 1.5
        sc += min(2.0, 0.4 * len(t_list))
        tdens = float(nd.get("tech_density") if nd.get("tech_density") is not None else _tech_density(str(nd.get("fix_recipe") or "")))
        sc += min(3.5, 0.45 * tdens)
        sc += min(1.5, 0.15 * float(nd.get("hits", 1)))
        # Empirical post-ship Elo gain loop: promote proven high-ROI fixes, demote zero-impact nitpicks
        emp_trials = int(nd.get("empirical_trials", 0))
        if emp_trials > 0:
            emp_gain = float(nd.get("mean_empirical_elo_gain", 0.0))
            if emp_gain > 0:
                sc += min(3.5, emp_gain / 20.0)
            else:
                sc -= 1.0
        if sc > 0.5:
            scored.append((round(sc, 3), nd))

    scored.sort(key=lambda x: (-x[0], -abs(float(x[1].get("elo_delta", 0.0))), str(x[1].get("id"))))
    top_hits = [dict(nd, score=sc) for sc, nd in scored[: max(1, int(top_k))]]

    rubric_checks = [str(h.get("rubric_check") or "") for h in top_hits if h.get("rubric_check")]
    fix_recipes = [str(h.get("fix_recipe") or "") for h in top_hits if h.get("kind") != "anti_pattern" and h.get("fix_recipe")]
    guardrails = [f"{h.get('symptom')} -> {h.get('fix_recipe')}" for h in top_hits if h.get("kind") == "anti_pattern"]
    hooks = sorted({str(h.get("engine_hook") or PILLAR_ENGINE_HOOKS.get(str(h.get("pillar") or ""), "")) for h in top_hits if (h.get("engine_hook") or PILLAR_ENGINE_HOOKS.get(str(h.get("pillar") or ""), ""))})
    dens_vals = [float(h.get("tech_density") if h.get("tech_density") is not None else _tech_density(str(h.get("fix_recipe") or ""))) for h in top_hits]
    mean_tech_density = round(sum(dens_vals) / max(1, len(dens_vals)), 2)

    wf_edges = [
        e for e in (data.get("world_fit_edges") or {}).values()
        if not b_low or str(e.get("target_biome") or "").lower() == b_low
    ]
    wf_edges.sort(key=lambda e: (-float(e.get("weight", 1.0)) * int(e.get("hits", 1)), -float(e.get("elo_winner", 1500.0))))

    lines: list[str] = ["[CEREWORLD TASTE TKG]"]
    lines.append(f"PROFILE: {prof_cfg['name']} — {prof_cfg['lighting_lens'][:120]}")
    # Director rules listed first so user's own artistic direction always takes top priority
    director_rules = [str(h.get("symptom") or h.get("rubric_check") or "") for h in top_hits if h.get("kind") == "human_director"]
    if director_rules:
        lines.append("DIRECTOR RULES: " + " | ".join(d[:140] for d in director_rules[:3]))
    if wf_edges:
        lines.append("WORLD-FIT: " + " | ".join(
            f"{e['winner_asset']} > {e['loser_asset']} in {e['target_biome']} ({e['category']}, Elo {e['elo_winner']})"
            for e in wf_edges[:2]
        ))
    if hooks:
        lines.append("HOOK: " + ", ".join(hooks[:2]))
    if slot_notes:
        lines.append("SLOT ALERTS: " + "; ".join(slot_notes[:3]))
    if guardrails:
        lines.append("GUARDRAILS: " + " | ".join(g[:140] for g in guardrails[:2]))
    if rubric_checks:
        lines.append("CHECKS: " + " | ".join(c[:130] for c in rubric_checks[:3]))
    if fix_recipes:
        lines.append("PROVEN FIXES: " + " | ".join(f[:165] for f in fix_recipes[:2]))
    prompt_block = "\n".join(lines)[:PROMPT_BLOCK_MAX]

    return {
        "ok": True,
        "schema": SCHEMA,
        "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        "total_nodes": len(nodes),
        "art_profile": prof_key,
        "art_profile_meta": prof_cfg,
        "mean_tech_density": mean_tech_density,
        "engine_hooks": hooks,
        "world_fit_edges": wf_edges[:4],
        "fired_slots": sorted(fired_slots),
        "hits": top_hits,
        "rubric_checks": rubric_checks,
        "fix_recipes": fix_recipes,
        "guardrails": guardrails,
        "prompt_block": prompt_block,
    }


def run_self_test() -> dict[str, Any]:
    wrong_acc = 0
    checks: dict[str, bool] = {}

    # 1. GPU-1 and frozen baseline refusal
    refused = True
    for bad in ("cuda:1", "/opt/cere/cere-t4/x.json", "trainbench_baseline.json", "axon_tools_perf_baseline.json"):
        try:
            assert_safe_target(bad)
            refused = False
        except TasteTKGPolicyError:
            pass
    checks["gpu1_and_baseline_refused"] = refused
    if not refused:
        wrong_acc += 1

    # 2. Temp-file sync + wave delta + fast query + prompt_block cap
    with tempfile.TemporaryDirectory(prefix="cw_tkg_test_") as td:
        tmp_tkg = Path(td) / "taste_tkg.json"
        sres = sync_taste_tkg(tkg_path=tmp_tkg, receipts_path=DEFAULT_RECEIPTS_PATH)
        sres2 = sync_taste_tkg(tkg_path=tmp_tkg, receipts_path=DEFAULT_RECEIPTS_PATH)
        checks["sync_ok"] = bool(sres.get("ok")) and int(sres.get("total_nodes", 0)) >= len(SEED_NODES)
        checks["sync_idempotent"] = int(sres2.get("receipts_read", -1)) == 0 and int(sres2.get("council_nodes_updated", -1)) == 0
        if not checks["sync_ok"]:
            wrong_acc += 1
        if not checks["sync_idempotent"]:
            wrong_acc += 1

        dres = record_wave_delta(
            "wave_test", "hud", "aethergate_frontier",
            "Regression test: dark box covers viewport",
            "Reset opposite CSS edges to auto", -120.0,
            slot_readings={"hud_overdraw": 0.85},
            tkg_path=tmp_tkg,
        )
        checks["anti_pattern_auto_classified"] = dres.get("kind") == "anti_pattern"
        if not checks["anti_pattern_auto_classified"]:
            wrong_acc += 1

        qres = query_taste_tkg(
            pillar="driving", biome="sunset_speedway",
            slot_readings={"vjepa_motion_100": 68.0},
            query_text="pbr clearcoat car paint exhaust rims",
            tkg_path=tmp_tkg,
        )
        checks["query_fast_and_fable52_technical"] = (
            bool(qres.get("ok"))
            and float(qres.get("latency_ms", 999.0)) < 50.0
            and float(qres.get("mean_tech_density", 0.0)) >= 2.0
            and "HOOK:" in str(qres.get("prompt_block", ""))
            and 40 <= len(str(qres.get("prompt_block", ""))) <= PROMPT_BLOCK_MAX
        )
        if not checks["query_fast_and_fable52_technical"]:
            wrong_acc += 1

        # 3. Art-direction profiles, Contextual World-Fit Graph, and Empirical Elo-Gain loop
        wf1 = add_world_fit_edge(
            "bgm_zen.ogg", "bgm_speedway.ogg",
            category="soundtrack", target_biome="zen_sanctuary",
            winner="bgm_zen.ogg", reason="Koto phrasing matches Miyazaki zen atmosphere",
            tkg_path=tmp_tkg,
        )
        wfq = query_world_fit(target_biome="zen_sanctuary", category="soundtrack", tkg_path=tmp_tkg)
        emp = record_empirical_fix_outcome("tech_pbr_car_clearcoat_ibl", +82.5, wave_id="wave_test", tkg_path=tmp_tkg)
        q_zen = query_taste_tkg(pillar="music", biome="zen_sanctuary", query_text="koto loop zen", tkg_path=tmp_tkg)
        checks["profiles_world_fit_and_empirical_ok"] = (
            bool(wf1.get("ok")) and float(wf1.get("elo_winner", 0)) > 1500.0
            and len(wfq.get("leaderboard") or []) == 2
            and bool(emp.get("ok")) and float(emp.get("mean_empirical_elo_gain", 0)) == 82.5
            and q_zen.get("art_profile") == "cozy_ghibli_zen"
            and "PROFILE:" in str(q_zen.get("prompt_block", ""))
            and "WORLD-FIT:" in str(q_zen.get("prompt_block", ""))
        )
        if not checks["profiles_world_fit_and_empirical_ok"]:
            wrong_acc += 1

    return {
        "schema": "cereworld.taste_tkg.selftest.v1",
        "self_test_pass": wrong_acc == 0,
        "WrongAcc": wrong_acc,
        "checks": checks,
    }


def main(argv: Optional[Iterable[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="CereWorld 3D-World & Audio Taste TKG Capability")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--sync", action="store_true")
    ap.add_argument("--query", action="store_true")
    ap.add_argument("--pillar", default="")
    ap.add_argument("--biome", default="")
    ap.add_argument("--text", default="")
    ap.add_argument("--top-k", type=int, default=6)
    ap.add_argument("--tkg-path", default=str(DEFAULT_TKG_PATH))
    args = ap.parse_args(list(argv) if argv is not None else None)

    if args.self_test:
        res = run_self_test()
        print(json.dumps(res, indent=2))
        return 0 if res["self_test_pass"] else 1
    if args.sync:
        res = sync_taste_tkg(tkg_path=Path(args.tkg_path))
        print(json.dumps(res, indent=2))
        return 0 if res["ok"] else 1
    if args.query:
        res = query_taste_tkg(
            pillar=args.pillar, biome=args.biome, query_text=args.text,
            top_k=args.top_k, tkg_path=Path(args.tkg_path),
        )
        print(json.dumps(res, indent=2))
        return 0 if res["ok"] else 1
    ap.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
