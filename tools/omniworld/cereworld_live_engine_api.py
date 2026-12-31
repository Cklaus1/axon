#!/usr/bin/env python3
"""Wires #3 & #4 — Unified Live Engine HTTP API (`cereworld_live_engine_api.py`).

Mounted directly on `axon-fusen-router.service` (`fusen_router.py`) so every live `/play`
CereWorld world has real-time HTTP access to:
  1. `GET  /v1/cereworld/engine/status`  -> Unified CereBuild, AxonGFX Vulkan, Sensory v4, CereCore, NAS Hub & RSI health
  2. `POST /v1/cereworld/axongfx/render` -> Live Blackwell Vulkan `axon_gfx_bridge` + Sensory Engine v4 frame render
  3. `POST /v1/cereworld/core/tick`      -> Live CereCore runtime tick (EQS cover/flank, AI Perception, Control Rig Foot-IK, Motion Warping)
  4. `POST /v1/cereworld/core/hot_reload`-> `<100ms` atomic Merkle world hot-reload patcher with rollback
  5. `GET/POST /v1/cereworld/core/scars` -> Per-player `canon_scope="personal"` World-Scar SQLite persistence (zero cross-player leaks)
"""
from __future__ import annotations

import argparse
import atexit
import base64
import copy
from datetime import datetime, timezone
import io
import json
import math
import mmap
import os
import queue
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import threading
import time
from typing import Any, Iterator

import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[2]
TOOLS_OMNI = Path(__file__).resolve().parent
for _p in (str(REPO_ROOT), str(TOOLS_OMNI)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import cerebuild_character_forge as char_forge
import cerecore_tier2 as cc_t2
import cereworld_e2e_bridge as e2e_bridge
import cereworld_metasounds_dsp as metasounds_dsp
import cereworld_sensory_engine as sensory
import cereworld_sensory_temporal_lock as sensory_tl
import cereworld_sensory_v4 as sensory_v4

SCHEMA = "cereworld.live_engine_api/1"
MEDIA_DIR = Path("/var/lib/axon-forge/media")
TELEM_DIR = Path("/var/lib/axon-forge/telemetry")
DEFAULT_SCARS_DB = TELEM_DIR / "cereworld_personal_scars.sqlite3"

_HOT_RELOAD_LOCK = threading.Lock()
_LIVE_WORLD_STATES: dict[str, dict[str, Any]] = {}


def _safe_id(raw: Any, default: str = "aethergate_frontier") -> str:
    cleaned = re.sub(r"[^a-z0-9_]+", "", str(raw or "").strip().lower())
    return cleaned[:48] or default


def _read_json_safe(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except Exception:
        return None


def _get_live_state(world_id: str) -> dict[str, Any]:
    wid = _safe_id(world_id)
    if wid not in _LIVE_WORLD_STATES:
        _LIVE_WORLD_STATES[wid] = {
            "world_id": wid,
            "lighting_mode": "golden_hour",
            "weather": "clear",
            "style_lens": "photoreal_cinema",
            "crowd_density": 1.0,
            "districts": {"hub": {"active": True, "npc_count": 20}},
        }
    return _LIVE_WORLD_STATES[wid]


def handle_engine_status() -> tuple[int, dict[str, Any]]:
    """Aggregate live verified readiness across AxonGFX, CereBuild, Sensory v4, CereCore, NAS Hub & RSI."""
    bridge_bin = REPO_ROOT / "target" / "debug" / "axon_gfx_bridge"
    bridge_rel = REPO_ROOT / "target" / "release" / "axon_gfx_bridge"
    rigs_m = _read_json_safe(TELEM_DIR / "cerebuild_live_rig_manifest.json")
    nas_m = _read_json_safe(TELEM_DIR / "cereworld_nas_model_hub.json")
    rsi_m = _read_json_safe(TELEM_DIR / "cereworld_rsi_orchestrator_state.json")
    cal_m = _read_json_safe(TELEM_DIR / "mel_taste_calibrator.json")

    lenses = sensory.list_style_lenses()
    payload = {
        "schema": SCHEMA,
        "ts_utc": datetime.now(timezone.utc).isoformat(),
        "ok": True,
        "axongfx_vulkan": {
            "bridge_binary_ready": bridge_bin.is_file() or bridge_rel.is_file(),
            "cerecore_gpu_rs": (REPO_ROOT / "crates" / "axon-gfx" / "src" / "cerecore_gpu.rs").is_file(),
            "cerecore_tier2_rs": (REPO_ROOT / "crates" / "axon-gfx" / "src" / "cerecore_tier2.rs").is_file(),
            "subsystems": [
                "gbuffer_4target", "hardware_instancing", "meshlets_64", "bindless_material_heap",
                "ray_shadow_ao", "tile_3dgs_compute", "render_graph",
                "niagara_gpu_particles", "hiz_occlusion", "visbuffer_64bit", "rvt_deferred_decals",
                "lumen_megalights_restir", "chaos_voronoi_pbd_cloth", "substrate_brdf_shallow_water",
            ],
        },
        "cerebuild_live_rigs": {
            "manifest_present": rigs_m is not None,
            "baked_count": (rigs_m or {}).get("baked_count", 0),
            "bvh_mocap_source": (rigs_m or {}).get("bvh_mocap_source"),
        },
        "sensory_v4": {
            "lens_count": len(lenses),
            "default_lens": "photoreal_cinema",
            "sample_lenses": [l["id"] for l in lenses[:6]],
            "optics_and_edge_guard_ready": True,
        },
        "cerecore_runtime": {
            "systems_ready": (TOOLS_OMNI / "cerecore_systems.py").is_file(),
            "tier2_ready": (TOOLS_OMNI / "cerecore_tier2.py").is_file(),
            "endpoints": [
                "GET /v1/cereworld/engine/status",
                "POST /v1/cereworld/axongfx/render",
                "POST /v1/cereworld/axongfx/stream_frame",
                "POST /v1/cereworld/axongfx/stream_session",
                "POST /v1/cereworld/axongfx/webrtc_offer",
                "GET /v1/cereworld/axongfx/districts",
                "GET /v1/cereworld/axongfx/ws_frame",
                "GET /v1/cereworld/axongfx/profiler",
                "GET /v1/cereworld/axongfx/spz_vista",
                "GET /v1/cereworld/axongfx/hlod_manifest",
                "POST /v1/cereworld/sensory/render",
                "GET /v1/cereworld/sensory/cosmos_status",
                "GET /v1/cereworld/sensory/v5_status",
                "GET /v1/cereworld/sensory/v6_status",
                "POST /v1/cereworld/sensory/v6_compose",
                "POST /v1/cereworld/sensory/portrait_control",
                "POST /v1/cereworld/sensory/lora_swap",
                "GET /v1/cereworld/pets/manifest",
                "POST /v1/cereworld/pets/interact",
                "GET /v1/cereworld/avatar/catalog",
                "GET /v1/cereworld/avatar/profile",
                "GET /v1/cereworld/avatar/world_policy",
                "POST /v1/cereworld/avatar/world_policy",
                "POST /v1/cereworld/avatar/unlock_pet",
                "POST /v1/cereworld/avatar/save",
                "POST /v1/cereworld/avatar/from_prompt",
                "POST /v1/cereworld/avatar/from_photo",
                "GET /v1/cereworld/recipe_bench",
                "GET /v1/cereworld/recipe_bench/scaffold",
                "GET /v1/cereworld/cerebuild/manifest",
                "GET /v1/cereworld/cerebuild/utilization",
                "GET /v1/cereworld/cerebuild/asset",
                "POST /v1/cereworld/cerebuild/forge",
                "GET /v1/cereworld/mocap/search",
                "GET /v1/cereworld/factory/inventory",
                "GET /v1/cereworld/audio/manifest",
                "GET /v1/cereworld/audio/clip",
                "GET /v1/cereworld/audio/metasounds/status",
                "POST /v1/cereworld/audio/metasounds",
                "GET /v1/cereworld/axongfx/mjpeg_stream",
                "POST /v1/cereworld/core/tick",
                "POST /v1/cereworld/core/hot_reload",
                "GET/POST /v1/cereworld/core/scars",
            ],
        },
        "nas_model_hub": {
            "ready_models": (nas_m or {}).get("ready_models", 0),
            "total_models": (nas_m or {}).get("total_models", 17),
            "total_ready_gb": (nas_m or {}).get("total_ready_gb", 0.0),
        },
        "rsi_orchestrator": {
            "ok": bool((rsi_m or {}).get("ok", False)),
            "curated_dpo_pairs": ((rsi_m or {}).get("dpo_curation") or {}).get("curated_pairs", 0),
            "exact_copy_guard": f"{(cal_m or {}).get('exact_copy_guard_passed', 0)}/{(cal_m or {}).get('exact_copy_guard_total', 12)}",
            "wrong_acc": (cal_m or {}).get("wrong_acc", 0),
        },
    }
    return 200, payload


WORLD_BRIDGE_STYLE: dict[str, str] = {
    "neon_harbor": "cyber",
    "aethergate_frontier": "medieval",
    "sunken_catacombs": "gothic",
    "founders_campus": "modern",
    "sunset_speedway": "coastal",
    "zen_sanctuary": "kyoto",
    "taste_arena": "mediterranean",
    "chat_sandbox": "kyoto",
}


def _district(name: str, subtitle: str, cam: list[float], yaw: float, pitch: float) -> dict[str, Any]:
    return {
        "camera_pos": [round(float(cam[0]), 3), round(float(cam[1]), 3), round(float(cam[2]), 3)],
        "camera_pitch": round(float(pitch), 4),
        "camera_yaw": round(float(yaw), 4),
        "name": name,
        "subtitle": subtitle,
    }


WORLD_DISTRICTS: dict[str, list[dict[str, Any]]] = {
    "aethergate_frontier": [
        _district("Aqueduct Citadel Plaza", "Central cobblestone plaza, guild banner, and drawbridge gate", [0.0, 2.5, 11.2], 0.0, -0.14),
        _district("North Nine-Arch Overlook", "Elevated stone overlook facing the northern alpine citadel", [0.0, 3.4, -8.8], 0.0, -0.12),
        _district("West Blacksmith Forge Wing", "Artisan anvil forge pit and merchant stalls", [-11.5, 2.8, 7.2], 0.62, -0.14),
        _district("East Alpine Garden Terrace", "Sunlit pine terrace overlooking the snow-capped peaks", [11.5, 2.8, 7.2], -0.62, -0.14),
    ],
    "neon_harbor": [
        _district("Rain Market Dock Plaza", "Neon-drenched harbor plaza beneath holographic kanji signs", [0.0, 2.5, 11.2], 0.0, -0.14),
        _district("North Megatower Overlook", "Wet skyway overlook facing the illuminated harbor skyline", [0.0, 3.4, -8.8], 0.0, -0.12),
        _district("West Ramen Alley & Stalls", "Rain-slick street-food market and vendor lanterns", [-11.5, 2.8, 7.2], 0.62, -0.14),
        _district("East Cyan Pier Promenade", "Neon waterfront boardwalk reflecting the bay towers", [11.5, 2.8, 7.2], -0.62, -0.14),
    ],
    "sunken_catacombs": [
        _district("Abyssal Bell Nave", "Torchlit flooded gothic cistern and ancestral altar", [0.0, 2.5, 11.2], 0.0, -0.14),
        _district("North Cistern Vault", "Vaulted flooded chamber above the glowing waterline", [0.0, 3.4, -8.8], 0.0, -0.12),
        _district("West Reliquary Ossuary", "Carved stone sarcophagi and flickering brazier alcoves", [-11.5, 2.8, 7.2], 0.62, -0.14),
        _district("East Sunken Arch Gallery", "Mossy subterranean arcade and bronze censer walkway", [11.5, 2.8, 7.2], -0.62, -0.14),
    ],
    "founders_campus": [
        _district("Glass Quad Central Plaza", "Sunlit coastal campus quad and holographic demo kiosk", [0.0, 2.5, 11.2], 0.0, -0.14),
        _district("North Skybridge Overlook", "Elevated overlook facing the bay hills and research tower", [0.0, 3.4, -8.8], 0.0, -0.12),
        _district("West Silicon Hardware Lab", "Maker fabrication wing and glass prototype showcase", [-11.5, 2.8, 7.2], 0.62, -0.14),
        _district("East Bayview Amphitheater", "Coastal garden lawn and sunlit festival pergola", [11.5, 2.8, 7.2], -0.62, -0.14),
    ],
    "sunset_speedway": [
        _district("Start/Finish Coastal Gantry", "Golden-hour GT circuit straight and hero paddock apron", [0.0, 2.5, 11.2], 0.0, -0.14),
        _district("North Sea-Stack Overlook", "High coastal ridge overlooking the Pacific sea stacks", [0.0, 3.4, -8.8], 0.0, -0.12),
        _district("West Pit Lane & Timing Tower", "Motorsport pit bays, tire stacks, and timing gantry", [-11.5, 2.8, 7.2], 0.62, -0.14),
        _district("East Turn-1 Ocean Promenade", "Sunlit cliffside kerbs and coastal spectator terrace", [11.5, 2.8, 7.2], -0.62, -0.14),
    ],
    "zen_sanctuary": [
        _district("Still-Water Torii Courtyard", "Raked gravel court, cedar shrine gate, and sakura trees", [0.0, 2.5, 11.2], 0.0, -0.14),
        _district("North Cloud Bell Overlook", "Misty Kyoto cedar ridge vista across the koi pond", [0.0, 3.4, -8.8], 0.0, -0.12),
        _district("West Tea Pavilion Wing", "Timber tea sanctuary and moss bonsai garden", [-11.5, 2.8, 7.2], 0.62, -0.14),
        _district("East Stone Lantern Walk", "Bamboo path and paper lantern meditation terrace", [11.5, 2.8, 7.2], -0.62, -0.14),
    ],
    "taste_arena": [
        _district("Grand Canal Hearth Plaza", "Mediterranean culinary amphitheater and copper wok stage", [0.0, 2.5, 11.2], 0.0, -0.14),
        _district("North Olive Terrace Overlook", "Sunlit Amalfi hillside vista over the tasting canal", [0.0, 3.4, -8.8], 0.0, -0.12),
        _district("West Flame-Wok Chef Line", "Sizzling spice arches and open-hearth culinary wing", [-11.5, 2.8, 7.2], 0.62, -0.14),
        _district("East Spice Market Promenade", "Golden stone quay and sunlit herb-garden stalls", [11.5, 2.8, 7.2], -0.62, -0.14),
    ],
    "chat_sandbox": [
        _district("Twilight Go & Tea Courtyard", "Intimate Kyoto timber salon and glowing paper lanterns", [0.0, 2.5, 11.2], 0.0, -0.14),
        _district("North Stargazing Overlook", "Crescent-moon valley balcony above the misty hills", [0.0, 3.4, -8.8], 0.0, -0.12),
        _district("West Slate Go Salon Wing", "Warm lantern-lit 9x9 Go parlor and study alcoves", [-11.5, 2.8, 7.2], 0.62, -0.14),
        _district("East Tetsubin Tea Veranda", "Quiet wooden garden deck and bonsai reflection path", [11.5, 2.8, 7.2], -0.62, -0.14),
    ],
}


def handle_axongfx_districts(query: dict[str, Any]) -> tuple[int, dict[str, Any]]:
    """Return the 4 named camera-tour districts for a world (used by the live `/play` viewport)."""
    wid = _safe_id(query.get("world_id"), "aethergate_frontier")
    items = [
        {"index": idx, "hotkey": str(idx + 1), "id": f"{wid}_d{idx}", **d}
        for idx, d in enumerate(WORLD_DISTRICTS.get(wid, WORLD_DISTRICTS["aethergate_frontier"]))
    ]
    return 200, {"schema": SCHEMA, "ok": True, "world_id": wid, "count": len(items), "districts": items}


def handle_axongfx_render(body: dict[str, Any], media_dir: Path | None = None) -> tuple[int, dict[str, Any]]:
    """Run live Blackwell Vulkan `axon_gfx_bridge` + Sensory Engine v4 optics & edge-lock guard."""
    wid = _safe_id(body.get("world_id"), "aethergate_frontier")
    lens = sensory.get_style_lens(body.get("style_lens") or "photoreal_cinema")
    try:
        width = max(64, min(768, int(body.get("width") if body.get("width") is not None else 320)))
        height = max(64, min(512, int(body.get("height") if body.get("height") is not None else 180)))
    except (TypeError, ValueError) as exc:
        return 400, {"ok": False, "error": f"invalid_dimensions: {exc}"}

    out_dir = media_dir or MEDIA_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    out_img = out_dir / f"preview_live_axongfx_{wid}.jpg"
    bridge_style = WORLD_BRIDGE_STYLE.get(wid, "cyber")

    res = e2e_bridge.run_e2e_cerebuild_axongfx_sensory(
        style=bridge_style,
        lens_id=lens["id"],
        width=width,
        height=height,
        save_preview=out_img,
    )
    if not res.get("ok"):
        return 500, {"ok": False, "error": res.get("error", "axongfx_render_failed")}
    sg = res.get("sensory_guard") or {}
    opt = res.get("optics_meta") or {}
    return 200, {
        "schema": SCHEMA,
        "ok": True,
        "world_id": wid,
        "bridge_style": bridge_style,
        "style_lens": lens["id"],
        "style_name": lens["name"],
        "width": width,
        "height": height,
        "viewer_url": f"/v1/media/viewer?img={out_img.name}",
        "edge_corr": sg.get("edge_corr"),
        "guard_verdict": sg.get("verdict"),
        "optics_ms": opt.get("elapsed_ms"),
        "total_e2e_ms": res.get("total_e2e_ms"),
    }


WORLD_OPEN_IR: dict[str, str] = {
    "aethergate_frontier": "ir_valley_stone_arch.wav",
    "neon_harbor": "ir_wet_cyber_alley.wav",
    "sunken_catacombs": "ir_cathedral_crypt.wav",
    "founders_campus": "ir_open_glass_quad.wav",
    "sunset_speedway": "ir_coastal_canyon.wav",
    "zen_sanctuary": "ir_cedar_temple_grove.wav",
    "taste_arena": "ir_stone_amphitheater.wav",
    "chat_sandbox": "ir_twilight_courtyard.wav",
}

WORLD_FOLEY_BANKS: dict[str, list[str]] = {
    "aethergate_frontier": ["footstep_cobblestone", "footstep_moss_gravel", "prop_forge_anvil", "prop_aqueduct_bell", "impact_sword_parry", "amb_dragon_wing_flap"],
    "neon_harbor": ["footstep_wet_asphalt", "amb_cyber_rain_awning", "impact_cyber_plasma", "prop_wooden_door_creak"],
    "sunken_catacombs": ["footstep_flagstone", "amb_crypt_water_drip", "catacomb_brazier_roar", "impact_sword_parry"],
    "founders_campus": ["footstep_travertine", "footstep_cobblestone", "prop_espresso_steam", "prop_wooden_door_creak"],
    "sunset_speedway": ["footstep_wet_asphalt", "engine_v10_rev", "impact_tire_screech", "amb_pacific_surf_wave"],
    "zen_sanctuary": ["footstep_moss_gravel", "amb_bamboo_wind_chime", "prop_koto_pluck", "amb_hearth_wood_pop"],
    "taste_arena": ["footstep_travertine", "wok_sizzle_hearth", "prop_chop_knife_board", "impact_crate_shatter"],
    "chat_sandbox": ["footstep_cobblestone", "amb_hearth_wood_pop", "prop_koto_pluck", "amb_bamboo_wind_chime"],
}

_SAFE_CLIP_RE = re.compile(r"^[A-Za-z0-9._-]+$")


def _encode_jpeg_data_url(img: Image.Image, quality: int = 86) -> str:
    buf = io.BytesIO()
    img.convert("RGB").save(buf, format="JPEG", quality=quality)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def _as_bool(val: Any) -> bool:
    if isinstance(val, bool):
        return val
    if isinstance(val, str):
        return val.strip().lower() in ("1", "true", "yes", "on")
    return bool(val)


def handle_sensory_cosmos_status(query: dict[str, Any] | None = None) -> tuple[int, dict[str, Any]]:
    q = query or {}
    disc = sensory.discover_cosmos_transfer_models()
    plan = sensory.build_cosmos_transfer_plan(
        _safe_id(q.get("world_id"), "aethergate_frontier"),
        style_lens=str(q.get("style_lens") or "photoreal_cinema"),
        transfer_backend=str(q.get("transfer_backend") or "auto"),
        face_detail=_as_bool(q.get("face_detail", False)),
        upscale_4k=_as_bool(q.get("upscale_4k", False)),
    )
    return 200, {"schema": SCHEMA, "ok": True, "cosmos_transfer": disc, "routing_plan": plan}


def handle_sensory_v6_status(query: dict[str, Any] | None = None) -> tuple[int, dict[str, Any]]:
    try:
        import cereworld_sensory_v6_suite as v6
        telem = _read_json_safe(v6.DEFAULT_TELEMETRY) or {}
        return 200, {"ok": True, "schema": v6.SCHEMA, "pillars": 6, "has_torch": v6.HAS_TORCH,
                     "channels": v6.CHANNELS, "teachers": v6.EightFrameTemporalDistiller.TEACHERS,
                     "target_glass_to_glass_ms": v6.BlackwellNVFP4WebRTCPipeline.TARGET_GLASS_TO_GLASS_MS,
                     "telemetry": telem}
    except Exception as exc:
        return 503, {"ok": False, "error": str(exc)[:200]}

def handle_sensory_v6_compose(body: dict[str, Any], media_dir: Path | None = None) -> tuple[int, dict[str, Any]]:
    try:
        import numpy as _np, cereworld_sensory_v6_suite as v6
        seed = int(body.get("seed", 0))
        h = max(4, min(256, int(body.get("height", 16))))
        w = max(4, min(256, int(body.get("width", 16))))
        gate = max(0.0, min(1.0, float(body.get("identity_gate", 0.0))))
        rain = max(0.0, min(1.0, float(body.get("rain", 0.0))))
        albedo = _np.random.default_rng(seed).random((h, w, 3))
        res = v6.compose_v6(albedo, identity_gate=gate, rain=rain, lights=body.get("lights") or None)
        try:
            v6._atomic_json(v6.DEFAULT_TELEMETRY, {"schema": v6.SCHEMA, "last_compose": res})
        except Exception:
            pass
        return 200, {"ok": True, **res}
    except Exception as exc:
        return 400, {"ok": False, "error": str(exc)[:200]}

def handle_sensory_render(body: dict[str, Any], media_dir: Path | None = None) -> tuple[int, dict[str, Any]]:
    """Run live Sensory Engine v4 optics + edge-lock guard on either a live browser frame or AxonGFX Vulkan render."""
    t0 = time.perf_counter()
    wid = _safe_id(body.get("world_id"), "aethergate_frontier")
    lens = sensory.get_style_lens(body.get("style_lens") or "photoreal_cinema")
    out_dir = media_dir or MEDIA_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    out_img = out_dir / f"preview_live_sensory_{wid}_{lens['id']}.jpg"
    return_data_url = bool(body.get("return_data_url", True))
    face_detail = bool(body.get("face_detail", False))
    transfer_backend = str(body.get("transfer_backend") or "auto")
    upscale_4k = bool(body.get("upscale_4k", False))
    cosmos_plan = sensory.build_cosmos_transfer_plan(wid, style_lens=lens["id"], transfer_backend=transfer_backend,
                                                     face_detail=face_detail, upscale_4k=upscale_4k,
                                                     has_gbuffer=bool(body.get("has_gbuffer", True)))
    try:
        focus_depth = max(0.05, min(0.95, float(body.get("focus_depth") if body.get("focus_depth") is not None else 0.35)))
    except (TypeError, ValueError):
        return 400, {"ok": False, "error": "invalid_focus_depth"}

    face_roi = None
    if face_detail:
        fig = _safe_id(body.get("figure_id"), "hero_lead")
        dlg = str(body.get("dialogue_text") or "Inspect the landmark evidence before the verdict.")[:240]
        emo = _safe_id(body.get("emotion"), "calm")
        face_roi = sensory_v4.build_emotional_lipsync_roi_spec(fig, dlg, emotion=emo)

    raw_b64 = body.get("image_b64")
    if isinstance(raw_b64, str) and raw_b64.strip():
        payload_b64 = raw_b64.split(",", 1)[1] if "," in raw_b64 else raw_b64
        if len(payload_b64) > 768_000:
            return 413, {"ok": False, "error": "image_b64_too_large"}
        try:
            raw_bytes = base64.b64decode(payload_b64, validate=True)
            im = Image.open(io.BytesIO(raw_bytes)).convert("RGB")
        except Exception as exc:
            return 400, {"ok": False, "error": f"invalid_image_b64: {exc}"}
        max_w, max_h = 960, 540
        if im.width > max_w or im.height > max_h:
            im.thumbnail((max_w, max_h), Image.Resampling.LANCZOS)
        raw_np = np.asarray(im, dtype=np.uint8)
        opt_np, opt_meta = e2e_bridge.apply_cinematic_optics_pass(
            raw_np,
            raw_rgb=raw_np,
            lens_id=lens["id"],
            focus_depth=focus_depth,
        )
        guard = sensory_v4.SensoryInferenceGuard().evaluate(raw_np, opt_np, world_id=wid)
        out_pil = Image.fromarray(opt_np)
        out_pil.save(out_img, format="JPEG", quality=92)
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        resp: dict[str, Any] = {
            "schema": SCHEMA,
            "ok": True,
            "mode": "canvas_sensory_v4",
            "world_id": wid,
            "style_lens": lens["id"],
            "style_name": lens["name"],
            "width": out_pil.width,
            "height": out_pil.height,
            "viewer_url": f"/v1/media/viewer?img={out_img.name}",
            "edge_corr": guard.get("edge_corr"),
            "guard_verdict": guard.get("verdict"),
            "face_roi": face_roi,
            "cosmos_transfer": cosmos_plan,
            "optics_ms": opt_meta.get("elapsed_ms"),
            "total_e2e_ms": elapsed_ms,
        }
        if return_data_url:
            resp["data_url"] = _encode_jpeg_data_url(out_pil, quality=86)
        return 200, resp

    # Native Blackwell Vulkan AxonGFX + Sensory Engine v4 fallback
    code, res = handle_axongfx_render(body, media_dir=out_dir)
    if code != 200:
        return code, res
    res["mode"] = "axongfx_vulkan_sensory_v4"
    res["face_roi"] = face_roi
    res["cosmos_transfer"] = cosmos_plan
    if return_data_url:
        prev_file = out_dir / f"preview_live_axongfx_{wid}.jpg"
        if prev_file.is_file():
            res["data_url"] = _encode_jpeg_data_url(Image.open(prev_file), quality=86)
    return 200, res


_SHM_SLOTS = 4
_SHM_SLOT_BYTES = 2560 * 1440 * 12  # 44_236_800: max 12-ch packed GBuffer for 2560x1440


class _AxonGfxDaemon:
    """Thread-safe persistent Blackwell Vulkan `axon_gfx_bridge --daemon` worker (<35ms/frame)."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._proc: subprocess.Popen[str] | None = None
        self._shm_path: Path | None = None
        self._shm_fd: int = -1
        self._shm_mm: Any = None
        if Path("/dev/shm").is_dir() and os.access("/dev/shm", os.W_OK):
            self._scratch = Path("/dev/shm/axongfx_daemon_frame_slot_0")
            self._alt_scratch = Path("/dev/shm/axongfx_daemon_frame_slot_1")
        else:
            self._scratch = Path(tempfile.gettempdir()) / "axongfx_daemon_frame_slot_0"
            self._alt_scratch = Path(tempfile.gettempdir()) / "axongfx_daemon_frame_slot_1"
        self._scratch.mkdir(parents=True, exist_ok=True)
        self._alt_scratch.mkdir(parents=True, exist_ok=True)
        self._slot_idx = 0
        self._init_shm_ring()

    def _init_shm_ring(self) -> None:
        """Zero-copy 4-slot /dev/shm mmap ring shared with the axon_gfx_bridge daemon."""
        if not (Path("/dev/shm").is_dir() and os.access("/dev/shm", os.W_OK)):
            return
        ring_path = Path(f"/dev/shm/axongfx_shm_ring_{os.getpid()}.bin")
        # Clean up stale rings from dead PIDs.
        try:
            for stale in Path("/dev/shm").glob("axongfx_shm_ring_*.bin"):
                if stale == ring_path:
                    continue
                owner = stale.name.split("_")[-1].split(".")[0]
                if owner.isdigit() and not Path(f"/proc/{owner}").exists():
                    try:
                        stale.unlink()
                    except OSError:
                        pass
        except OSError:
            pass
        total = _SHM_SLOTS * _SHM_SLOT_BYTES
        try:
            fd = os.open(str(ring_path), os.O_RDWR | os.O_CREAT | os.O_TRUNC, 0o600)
            os.ftruncate(fd, total)
            mm = mmap.mmap(fd, total, access=mmap.ACCESS_WRITE)
            zero = b"\x00" * 4096
            for off in range(0, total, 4096):
                mm[off : off + 4096] = zero

            _tmp_arr = np.frombuffer(mm, dtype=np.uint8, count=total)
            base_ptr = int(_tmp_arr.ctypes.data)
            del _tmp_arr
            cuda_pinned = bool(sensory_tl.register_cuda_pinned_region(base_ptr, total))

            def _cleanup(p: Path = ring_path, m: Any = mm, f: int = fd, bp: int = base_ptr, cp: bool = cuda_pinned) -> None:
                if cp and bp:
                    try:
                        sensory_tl.unregister_cuda_pinned_region(bp)
                    except Exception:
                        pass
                try:
                    m.close()
                except Exception:
                    pass
                try:
                    os.close(f)
                except Exception:
                    pass
                try:
                    p.unlink()
                except OSError:
                    pass

            atexit.register(_cleanup)
            self._shm_path = ring_path
            self._shm_fd = fd
            self._shm_mm = mm
            self._shm_cuda_pinned = cuda_pinned
            self._shm_base_ptr = base_ptr
        except OSError:
            try:
                ring_path.unlink()
            except OSError:
                pass

    @property
    def _active_scratch(self) -> Path:
        # Alternate double-buffered /dev/shm slots so concurrent producer/consumer
        # render_frame calls never clobber packed_gbuf.raw across in-flight frames.
        self._slot_idx ^= 1
        return self._alt_scratch if self._slot_idx == 1 else self._scratch

    def _bridge_bin(self) -> Path | None:
        for cand in (REPO_ROOT / "target" / "release" / "axon_gfx_bridge", REPO_ROOT / "target" / "debug" / "axon_gfx_bridge"):
            if cand.is_file():
                return cand
        return None

    def _ensure_proc(self) -> subprocess.Popen[str] | None:
        if self._proc is not None and self._proc.poll() is None:
            return self._proc
        bin_p = self._bridge_bin()
        if bin_p is None:
            return None
        env = {**os.environ, "AXON_SKIP_LEGACY_GBUF": "1"}
        if self._shm_path is not None:
            env["AXON_SHM_RING_PATH"] = str(self._shm_path)
            env["AXON_SHM_SLOT_BYTES"] = str(_SHM_SLOT_BYTES)
        self._proc = subprocess.Popen(
            [str(bin_p), "--daemon"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            bufsize=1,
            env=env,
        )
        return self._proc

    def render_frame(
        self,
        world_or_style: str,
        width: int,
        height: int,
        cam_pos: tuple[float, float, float],
        yaw: float,
        pitch: float,
        season: str = "day",
    ) -> dict[str, Any] | None:
        with self._lock:
            proc = self._ensure_proc()
            if proc is None or proc.stdin is None or proc.stdout is None:
                return None
            season_norm = str(season or "day").strip().lower()
            if season_norm not in ("day", "winter", "night"):
                season_norm = "day"
            use_shm = self._shm_mm is not None and height * width * 12 <= _SHM_SLOT_BYTES
            if use_shm:
                slot_idx = self._slot_idx % _SHM_SLOTS
                self._slot_idx += 1
                out_token = f"SHM:{slot_idx}"
            else:
                out_token = str(self._active_scratch)
            cmd = f"{world_or_style} {width} {height} {cam_pos[0]:.3f} {cam_pos[1]:.3f} {cam_pos[2]:.3f} {yaw:.4f} {pitch:.4f} {out_token} {season_norm}\n"
            try:
                proc.stdin.write(cmd)
                proc.stdin.flush()
                line = proc.stdout.readline()
                if not line:
                    self._proc = None
                    return None
                meta = json.loads(line)
                if not meta.get("ok"):
                    return None
                if use_shm and meta.get("shm_ring") and self._shm_mm is not None and height * width * 12 <= _SHM_SLOT_BYTES:
                    packed = np.frombuffer(
                        self._shm_mm, dtype=np.uint8,
                        count=height * width * 12, offset=slot_idx * _SHM_SLOT_BYTES,
                    ).reshape(height, width, 12)
                    albedo = packed[:, :, :3]
                    normal = None
                    depth_m = None
                    mat_id = None
                else:
                    scratch = self._active_scratch
                    packed_p = scratch / "packed_gbuf.raw"
                    packed = None
                    if packed_p.is_file() and packed_p.stat().st_size == height * width * 12:
                        packed = np.fromfile(packed_p, dtype=np.uint8).reshape(height, width, 12)
                        albedo = packed[:, :, :3]
                        normal = None
                        depth_m = None
                        mat_id = None
                    else:
                        albedo = np.frombuffer((scratch / "albedo.raw").read_bytes(), dtype=np.uint8).reshape(height, width, 4)[:, :, :3]
                        normal_p = scratch / "normal.raw"
                        if normal_p.is_file() and normal_p.stat().st_size == height * width * 4:
                            normal = np.frombuffer(normal_p.read_bytes(), dtype=np.uint8).reshape(height, width, 4)
                        else:
                            normal = np.zeros((height, width, 4), dtype=np.uint8)
                        depth_m = np.frombuffer((scratch / "depth_motion.raw").read_bytes(), dtype=np.uint8).reshape(height, width, 4)
                        mat_id = np.frombuffer((scratch / "material_id.raw").read_bytes(), dtype=np.uint8).reshape(height, width, 4)
                return {
                    "albedo_rgb": albedo,
                    "normal_rgba": normal,
                    "depth_motion_rgba": depth_m,
                    "material_id_rgba": mat_id,
                    "elapsed_ms": float(meta.get("elapsed_ms") or 0.0),
                    "vulkan_ms": float(meta.get("vulkan_ms") or meta.get("elapsed_ms") or 0.0),
                    "shm_ring": bool(meta.get("shm_ring", False)),
                    "shadow_cached": bool(meta.get("shadow_cached", False)),
                    "motion_vectors_active": bool(meta.get("motion_vectors_active", False)),
                    "niagara_gpu": meta.get("niagara_gpu"),
                    "shallow_water": meta.get("shallow_water"),
                    "glb_assets_loaded": int(meta.get("glb_assets_loaded") or 0),
                    "hdri_loaded": bool(meta.get("hdri_loaded", False)),
                    "splat_vista_count": int(meta.get("splat_vista_count") or 0),
                    "ray_shadows_ao_active": bool(meta.get("ray_shadows_ao_active", False)),
                    "lumen_megalights_active": bool(meta.get("lumen_megalights_active", False)),
                    "deferred_decals_stamped": int(meta.get("deferred_decals_stamped") or 0),
                    "voronoi_shards_active": int(meta.get("voronoi_shards_active") or 0),
                    "shadow_map_pcf": bool(meta.get("shadow_map_pcf", False)),
                    "pano_skybox_loaded": bool(meta.get("pano_skybox_loaded", False)),
                    "pet_mounted": bool(meta.get("pet_mounted", False)),
                    "districts_populated": int(meta.get("districts_populated") or 1),
                    "packed_gbuf_12ch": packed,
                    "single_encoder_packed": bool(meta.get("single_encoder_packed", False)),
                    "gpu_sky_composite": bool(meta.get("gpu_sky_composite", False)),
                }
            except Exception:
                try:
                    proc.kill()
                except Exception:
                    pass
                self._proc = None
                return None


_AXON_DAEMON = _AxonGfxDaemon()

# ============================================================
# New #3: Live Multiplayer Presence & Genre Gameplay Challenge Loops
# ============================================================

_MP_ROOMS_LOCK = threading.Lock()
_MP_ROOMS: dict[str, dict[str, Any]] = {}


def _safe_float(val: Any, default: float = 0.0) -> float:
    try:
        v = float(val) if val not in (None, "") else default
        return v if math.isfinite(v) else default
    except (TypeError, ValueError):
        return default


def handle_multiplayer_sync(body: dict[str, Any]) -> tuple[int, dict[str, Any]]:
    """Thread-safe multiplayer room presence sync with spatial voice proximity."""
    world_id = _safe_id(body.get("world_id"), "aethergate_frontier")
    player_id = _safe_id(body.get("player_id"), "player_1")
    display_name = str(body.get("display_name") or player_id)[:32]
    raw_pos = body.get("pos") if isinstance(body.get("pos"), (list, tuple)) and len(body["pos"]) == 3 else [0.0, 0.0, 0.0]
    pos = [_safe_float(raw_pos[0], 0.0), _safe_float(raw_pos[1], 0.0), _safe_float(raw_pos[2], 0.0)]
    yaw = _safe_float(body.get("yaw"), 0.0)
    anim_state = _safe_id(body.get("anim_state"), "idle") or "idle"
    voice_active = bool(body.get("voice_active"))
    emote = _safe_id(body.get("emote"), "") or None
    now = time.time()
    with _MP_ROOMS_LOCK:
        room = _MP_ROOMS.setdefault(world_id, {})
        stale = [pid for pid, st in room.items() if now - float(st.get("last_seen", 0)) > 30.0]
        for pid in stale:
            if pid != player_id:
                room.pop(pid, None)
        room[player_id] = {
            "world_id": world_id,
            "player_id": player_id,
            "display_name": display_name,
            "pos": pos,
            "yaw": round(yaw, 4),
            "anim_state": anim_state,
            "voice_active": voice_active,
            "emote": emote,
            "last_seen": now,
        }
        peers: list[dict[str, Any]] = []
        for pid, st in room.items():
            if pid == player_id:
                continue
            dx, dy, dz = [st["pos"][i] - pos[i] for i in range(3)]
            dist = math.sqrt(dx * dx + dy * dy + dz * dz)
            in_range = dist <= 24.0
            gain = round(max(0.0, 1.0 - dist / 24.0), 3)
            peers.append({
                "player_id": pid,
                "display_name": st["display_name"],
                "pos": st["pos"],
                "yaw": st["yaw"],
                "anim_state": st["anim_state"],
                "voice_active": st["voice_active"],
                "emote": st.get("emote"),
                "last_seen": st["last_seen"],
                "dist_m": round(dist, 3),
                "in_voice_range": in_range,
                "voice_gain": gain,
            })
        peers.sort(key=lambda p: p["dist_m"])
    return 200, {"schema": SCHEMA, "ok": True, "world_id": world_id, "player_id": player_id,
                 "peer_count": len(peers), "peers": peers}


_GAMEPLAY_LOOPS_LOCK = threading.Lock()
_GAMEPLAY_LOOPS: dict[str, Any] = {}


def handle_gameplay_loop_tick(body: dict[str, Any]) -> tuple[int, dict[str, Any]]:
    """Thread-safe genre gameplay challenge loop engine (race, boss duel, culinary blitz, discovery)."""
    world_id = _safe_id(body.get("world_id"), "sunset_speedway")
    player_id = _safe_id(body.get("player_id"), "player_1")
    action = str(body.get("action") or "tick").strip().lower()
    key = f"{world_id}:{player_id}"
    dt = max(0.0, min(1.0, _safe_float(body.get("dt"), 0.1)))
    mode = "discovery_reputation_loop"
    if world_id == "sunset_speedway":
        mode = "ai_pace_race"
    elif world_id in ("aethergate_frontier", "sunken_catacombs"):
        mode = "telegraphed_boss_duel"
    elif world_id == "taste_arena":
        mode = "culinary_combo_blitz"
    with _GAMEPLAY_LOOPS_LOCK:
        st = _GAMEPLAY_LOOPS.get(key)
        if not st or action == "start":
            if mode == "ai_pace_race":
                st = {"progress_m": 0.0, "pace_progress_m": 0.0, "speed_mps": 0.0, "lap": 1, "drift_combo": 1.0,
                      "gap_s": 0.0, "best_lap_s": None, "finished": False}
            elif mode == "telegraphed_boss_duel":
                st = {"boss_hp": 1000, "max_boss_hp": 1000, "player_hp": 100, "phase": 1,
                      "combo": 0, "tick_count": 0, "telegraph_active": True, "telegraph_window_ms": 550,
                      "parried": False, "loot_drops": 0, "victory": False, "defeat": False}
            elif mode == "culinary_combo_blitz":
                st = {"heat_optimal": False, "combo_chain": 0, "dishes_served": 0,
                      "judge_score": 0.0, "time_left_s": 60.0}
            else:
                st = {"landmarks_found": 0, "clues": 0, "faction_rep": 0, "streak": 0}
            _GAMEPLAY_LOOPS[key] = st
        if mode == "ai_pace_race":
            inp = _safe_float(body.get("speed_mps"), 0.0)
            if action in ("start", "tick", "drift"):
                st["speed_mps"] = round(min(72.0, max(0.0, inp)), 2)
                delta_c = 0.25 if action == "drift" else (0.05 if action == "tick" and inp >= 20.0 else -0.02)
                st["drift_combo"] = round(min(4.0, max(1.0, float(st.get("drift_combo", 1.0)) + delta_c)), 2)
                st["progress_m"] = round(float(st["progress_m"]) + st["speed_mps"] * dt, 2)
                st["pace_progress_m"] = round(float(st.get("pace_progress_m", 0.0)) + 36.0 * dt, 2)
                st["gap_s"] = round((st["pace_progress_m"] - st["progress_m"]) / max(1.0, st["speed_mps"] + 4.0), 2)
            if st["progress_m"] >= 900.0 * int(st["lap"]):
                if st["lap"] < 3:
                    st["lap"] = int(st["lap"]) + 1
                    if st.get("best_lap_s") is None:
                        st["best_lap_s"] = round(max(12.0, 900.0 / max(10.0, st["speed_mps"])), 2)
            if st["progress_m"] >= 2700.0 and st["lap"] >= 3:
                st["finished"] = True
            juice = {"hit_stop_ms": 0, "camera_shake": 0.0 if st["speed_mps"] < 40 else 0.06, "foley_cue": "engine_turbo" if st["finished"] else "tire_drift"}
            state = dict(st)
        elif mode == "telegraphed_boss_duel":
            st["tick_count"] = int(st.get("tick_count", 0)) + 1
            if action == "parry" and st.get("telegraph_active"):
                dmg = int(180 * max(1, int(st.get("combo", 0)) + 1))
                st["boss_hp"] = max(0, int(st["boss_hp"]) - dmg)
                st["combo"] = int(st.get("combo", 0)) + 1
                st["parried"] = True
                st["telegraph_active"] = False
                if int(st["boss_hp"]) <= 500 and int(st.get("phase", 1)) == 1:
                    st["phase"] = 2
            elif action == "tick":
                # Boss alternates 550ms telegraph wind-up and strike windows every other tick
                if st.get("telegraph_active"):
                    dmg_in = 14 if int(st.get("phase", 1)) == 1 else 22
                    st["player_hp"] = max(0, int(st["player_hp"]) - dmg_in)
                    st["combo"] = 0
                    st["telegraph_active"] = False
                else:
                    st["telegraph_active"] = True
                st["parried"] = False
            elif action == "start":
                st["telegraph_active"] = True
                st["parried"] = False
            else:
                st["parried"] = False
            if st["boss_hp"] <= 0 and not st.get("victory"):
                st["victory"] = True
                st["loot_drops"] = int(st.get("loot_drops", 0)) + 1
            if st["player_hp"] <= 0:
                st["defeat"] = True
            juice = {"hit_stop_ms": 66 if st.get("parried") else 0,
                     "camera_shake": 0.20 if st.get("parried") else (0.10 if action == "tick" else 0.0),
                     "foley_cue": "sword_parry" if st.get("parried") else "boss_roar"}
            state = dict(st)
        elif mode == "culinary_combo_blitz":
            if action == "toss":
                heat = _safe_float(body.get("heat"), 180.0)
                st["heat_optimal"] = 160.0 <= heat <= 220.0
                if st["heat_optimal"]:
                    st["combo_chain"] = int(st.get("combo_chain", 0)) + 1
                    st["dishes_served"] = int(st.get("dishes_served", 0)) + 1
                    st["judge_score"] = round(min(100.0, float(st.get("judge_score", 0.0)) + 4.0 + float(st["combo_chain"]) * 0.5), 2)
                else:
                    st["combo_chain"] = 0
                    st["judge_score"] = round(max(0.0, float(st.get("judge_score", 0.0)) - 6.0), 2)
            elif action == "tick":
                st["time_left_s"] = round(max(0.0, float(st.get("time_left_s", 0.0)) - dt), 2)
            juice = {"hit_stop_ms": 0, "camera_shake": 0.0, "foley_cue": "wok_sizzle" if st.get("heat_optimal") else "plate_clack"}
            state = dict(st)
        else:
            if action in ("start", "tick", "discover"):
                if body.get("landmark") or action == "discover":
                    st["landmarks_found"] = int(st.get("landmarks_found", 0)) + 1
                    st["clues"] = int(st.get("clues", 0)) + 1
                    st["streak"] = int(st.get("streak", 0)) + 1
                else:
                    st["streak"] = 0
                rep_gain = 2 + min(8, int(st["landmarks_found"])) + int(st["clues"])
                st["faction_rep"] = int(st.get("faction_rep", 0)) + rep_gain
            juice = {"hit_stop_ms": 0, "camera_shake": 0.0, "foley_cue": "chime"}
            state = dict(st)
    return 200, {"schema": SCHEMA, "ok": True, "world_id": world_id, "player_id": player_id,
                 "mode": mode, "state": state, "juice_cue": juice}


def handle_studio_run_4lens_critic(body: dict[str, Any]) -> tuple[int, dict[str, Any]]:
    """One-click 4-lens Blockbuster Critic (Game Designer, Art Director, Critic, Tech Lead)."""
    try:
        from cereworld_blockbuster_4lens_bench import run_all_4lens
        wid = _safe_id(body.get("world_id"), "aethergate_frontier")
        live = bool(body.get("live", False))
        log_lesson = bool(body.get("log_lesson", False))
        res = run_all_4lens(worlds=(wid,), live=live, write_json=False, log_lesson=log_lesson)
        gates = res.get("gates") or {}
        g57 = gates.get("gate_57") or {}
        g58 = gates.get("gate_58") or {}
        g59 = gates.get("gate_59") or {}
        g60 = gates.get("gate_60") or {}
        scores = {
            "game_designer": float(g57.get("mean_dim74", 0.0)),
            "art_director": float(g58.get("mean_dim75", 0.0)),
            "critic": float(g59.get("mean_dim76", 0.0)),
            "tech": float(g60.get("mean_dim77", 0.0)),
        }
        gaps: list[str] = []
        for g in (g57, g58, g59, g60):
            gaps.extend(str(x) for x in (g.get("honest_gaps") or []))
        fixes: list[dict[str, str]] = []
        if scores["game_designer"] < 95.0:
            fixes.append({"lens": "game_designer", "action": "wire_kinesthetics_and_crosstalk", "label": "Wire kinesthetics + physics crosstalk"})
        if scores["art_director"] < 95.0:
            fixes.append({"lens": "art_director", "action": "tune_horizon_fog_and_contrast", "label": "Tune horizon fog & value contrast"})
        if scores["critic"] < 95.0:
            fixes.append({"lens": "critic", "action": "expand_distinct_npc_dialogue", "label": "Expand distinct NPC banter lines"})
        if scores["tech"] < 95.0:
            fixes.append({"lens": "tech", "action": "enable_webcodecs_h264_and_shm", "label": "Enable WebCodecs H.264 + SHM ring"})
        return 200, {
            "schema": SCHEMA,
            "ok": True,
            "world_id": wid,
            "overall_score": float(res.get("overall_4lens_score", 0.0)),
            "all_gates_passed": bool(res.get("all_gates_passed", False)),
            "scores": scores,
            "honest_gaps": gaps[:12],
            "suggested_fixes": fixes,
        }
    except Exception as exc:
        return 500, {"ok": False, "error": f"studio_4lens_critic_error: {exc}"}


def handle_axongfx_stream_frame(body: dict[str, Any], media_dir: Path | None = None) -> tuple[int, dict[str, Any]]:
    """Interactive persistent-daemon Blackwell Vulkan AxonGFX + Sensory Engine v4 live viewport frame (bypasses Three.js)."""
    t0 = time.perf_counter()
    wid = _safe_id(body.get("world_id"), "aethergate_frontier")
    lens = sensory.get_style_lens(body.get("style_lens") or "photoreal_cinema")
    try:
        width = max(160, min(2560, int(body.get("width") if body.get("width") is not None else 480)))
        height = max(90, min(1440, int(body.get("height") if body.get("height") is not None else 270)))
        season = str(body.get("season") or "day").strip().lower()
        if season not in ("day", "winter", "night"):
            season = "day"
        return_data_url = bool(body.get("return_data_url", True))
        cam_pos = _to_vec3(body.get("camera_pos"), (1.8, 5.0, 12.8))
        cam_yaw = float(body.get("camera_yaw") if body.get("camera_yaw") is not None else 0.0)
        cam_pitch = float(body.get("camera_pitch") if body.get("camera_pitch") is not None else 0.0)
    except (TypeError, ValueError) as exc:
        return 400, {"ok": False, "error": f"invalid_stream_payload: {exc}"}

    selected_district: dict[str, Any] | None = None
    d_idx_raw = body.get("district_index")
    if d_idx_raw is not None:
        try:
            d_idx = max(0, min(3, int(d_idx_raw)))
        except (TypeError, ValueError):
            return 400, {"ok": False, "error": "invalid_district_index"}
        districts = WORLD_DISTRICTS.get(wid, WORLD_DISTRICTS["aethergate_frontier"])
        selected_district = districts[d_idx]
        if body.get("camera_pos") is None:
            cam_pos = _to_vec3(selected_district["camera_pos"], (1.8, 5.0, 12.8))
            cam_yaw = float(selected_district.get("camera_yaw", 0.0))
            cam_pitch = float(selected_district.get("camera_pitch", 0.0))

    out_dir = media_dir or MEDIA_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    out_img = out_dir / f"stream_axongfx_{wid}.jpg"
    bridge_style = WORLD_BRIDGE_STYLE.get(wid, "cyber")
    splat_file = MEDIA_DIR / f"vista_3dgs_{wid}.splat"
    spz_file = MEDIA_DIR / f"vista_3dgs_{wid}.spz"
    session_id = str(body.get("session_id") or f"axgfx-live-{wid}")
    look_dev = {
        "lens_id": lens["id"],
        "exposure": float(body.get("exposure") if body.get("exposure") is not None else 0.0),
        "bloom_rolloff": float(body.get("bloom_rolloff") if body.get("bloom_rolloff") is not None else 0.35),
        "mist_density": float(body.get("mist_density") if body.get("mist_density") is not None else 0.20),
        "film_grain": float(body.get("film_grain") if body.get("film_grain") is not None else 0.08),
    }

    daemon_res = _AXON_DAEMON.render_frame(wid, width, height, cam_pos, cam_yaw, cam_pitch, season=season)
    if daemon_res is not None:
        raw_rgb = daemon_res["albedo_rgb"]
        jpeg_bytes, stream_meta = sensory_tl._STREAM_MANAGER.push_frame(
            session_id,
            raw_rgb,
            depth_motion_rgba=daemon_res["depth_motion_rgba"],
            material_id_rgba=daemon_res["material_id_rgba"],
            normal_rgba=daemon_res["normal_rgba"],
            world_id=wid,
            season=season,
            vulkan_ms=daemon_res["vulkan_ms"],
            look_dev=look_dev,
            niagara_gpu=daemon_res.get("niagara_gpu"),
            shallow_water=daemon_res.get("shallow_water"),
            jpeg_quality=84,
            packed_gbuf_12ch=daemon_res.get("packed_gbuf_12ch"),
        )
        if not out_img.is_file() or bool(body.get("save_preview", False)) or (int(stream_meta.get("frame_seq") or 0) % 15 == 1):
            out_img.write_bytes(jpeg_bytes)
        data_url = ("data:image/jpeg;base64," + base64.b64encode(jpeg_bytes).decode("ascii")) if return_data_url else ""
        rel_lock = stream_meta.get("relight_lock") or {}
        resp: dict[str, Any] = {
            "schema": SCHEMA,
            "ok": True,
            "renderer": "axongfx_vulkan_daemon_sensory_v7_temporal",
            "persistent_daemon": True,
            "threejs_bypassed": True,
            "session_id": stream_meta.get("session_id", session_id),
            "ws_frame_url": f"/v1/cereworld/axongfx/ws_frame?session_id={stream_meta.get('session_id', session_id)}",
            "world_id": wid,
            "bridge_style": bridge_style,
            "style_lens": lens["id"],
            "style_name": lens["name"],
            "camera_pos": list(cam_pos),
            "camera_yaw": round(cam_yaw, 4),
            "camera_pitch": round(cam_pitch, 4),
            "width": width,
            "height": height,
            "season": season,
            "mjpeg_stream_url": f"/v1/cereworld/axongfx/mjpeg_stream?world_id={wid}&style_lens={lens['id']}&season={season}",
            "glb_assets_loaded": daemon_res.get("glb_assets_loaded", 0),
            "hdri_loaded": daemon_res.get("hdri_loaded", False),
            "splat_vista_count": daemon_res.get("splat_vista_count", 0),
            "ray_shadows_ao_active": daemon_res.get("ray_shadows_ao_active", False),
            "lumen_megalights_active": daemon_res.get("lumen_megalights_active", False),
            "deferred_decals_stamped": daemon_res.get("deferred_decals_stamped", 0),
            "voronoi_shards_active": daemon_res.get("voronoi_shards_active", 0),
            "shadow_map_pcf": daemon_res.get("shadow_map_pcf", False),
            "pano_skybox_loaded": daemon_res.get("pano_skybox_loaded", False),
            "pet_mounted": daemon_res.get("pet_mounted", False),
            "districts_populated": daemon_res.get("districts_populated", 1),
            "niagara_gpu": daemon_res.get("niagara_gpu"),
            "shallow_water": daemon_res.get("shallow_water"),
            "motion_vectors_active": daemon_res["motion_vectors_active"],
            "native_features": {
                "gbuffer_4target": True,
                "tile_3dgs_splat_ready": splat_file.is_file(),
                "spz_vista_ready": spz_file.is_file(),
                "splat_vista_file": splat_file.name if splat_file.is_file() else None,
                "spz_vista_file": spz_file.name if spz_file.is_file() else None,
                "shallow_water_depth": True,
                "substrate_brdf_pom": True,
                "sensory_v4_optics": True,
                "temporal_reprojection_lock": True,
                "material_id_relight_lock": True,
                "fp8_realtime_lookdev": True,
                "niagara_gpu_depth_particles": True,
                "shadow_map_pcf": bool(daemon_res.get("shadow_map_pcf", False)),
                "pano_skybox_loaded": bool(daemon_res.get("pano_skybox_loaded", False)),
                "pet_mounted": bool(daemon_res.get("pet_mounted", False)),
                "districts_populated": int(daemon_res.get("districts_populated") or 1),
                "gpu_bf16_sensory_v5": bool((stream_meta.get("fp8_sensory") or {}).get("gpu_accelerated")),
                "gpu_sky_composite": bool(daemon_res.get("gpu_sky_composite", False)),
                "cuda_graph": bool((stream_meta.get("fp8_sensory") or {}).get("cuda_graph", False)),
                "single_encoder_packed": bool(daemon_res.get("single_encoder_packed", False)),
                "jpeg_encoder": str((stream_meta.get("fp8_sensory") or {}).get("jpeg_encoder") or "pil_cpu"),
                "half_rate_gi_reused": bool((stream_meta.get("fp8_sensory") or {}).get("half_rate_gi_reused", False)) if isinstance(stream_meta.get("fp8_sensory"), dict) else False,
                "high_prio_stream": bool((stream_meta.get("fp8_sensory") or {}).get("high_prio_stream", False)) if isinstance(stream_meta.get("fp8_sensory"), dict) else False,
                "zero_copy_shm_ring": bool(daemon_res.get("shm_ring", False)),
                "shm_cuda_pinned": bool(getattr(_AXON_DAEMON, "_shm_cuda_pinned", False)),
                "triton_fused_post": bool((stream_meta.get("fp8_sensory") or {}).get("triton_fused_post", False)),
                "shadow_cached": bool(daemon_res.get("shadow_cached", False)),
            },
            "h264_stream_url": f"/v1/cereworld/axongfx/h264_stream?world_id={wid}&style_lens={lens['id']}&season={season}&width={width}&height={height}",
            "vulkan_ms": round(daemon_res["vulkan_ms"], 2),
            "fp8_sensory": stream_meta.get("fp8_sensory"),
            "relight_lock": rel_lock,
            "temporal_lock": stream_meta.get("temporal_lock"),
            "profiler": stream_meta.get("profiler"),
            "edge_corr": rel_lock.get("edge_corr"),
            "guard_verdict": "PASS" if rel_lock.get("edge_lock_passed") else "WARN",
            "render_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            "viewer_url": f"/v1/media/viewer?img={out_img.name}",
        }
        if return_data_url:
            resp["data_url"] = data_url
        if selected_district is not None:
            resp["district"] = selected_district
        return 200, resp

    # Subprocess fallback if daemon binary unavailable
    res = e2e_bridge.run_e2e_cerebuild_axongfx_sensory(
        style=bridge_style,
        lens_id=lens["id"],
        width=width,
        height=height,
        save_preview=out_img,
    )
    if not res.get("ok") or not out_img.is_file():
        return 500, {"ok": False, "error": res.get("error", "axongfx_stream_failed")}
    sg = res.get("sensory_guard") or {}
    with Image.open(out_img) as out_pil:
        data_url = _encode_jpeg_data_url(out_pil, quality=84)
    return 200, {
        "schema": SCHEMA,
        "ok": True,
        "renderer": "axongfx_vulkan_sensory_v4",
        "persistent_daemon": False,
        "threejs_bypassed": True,
        "world_id": wid,
        "bridge_style": bridge_style,
        "style_lens": lens["id"],
        "style_name": lens["name"],
        "camera_pos": list(cam_pos),
        "camera_yaw": round(cam_yaw, 4),
        "camera_pitch": round(cam_pitch, 4),
        "width": width,
        "height": height,
        "native_features": {
            "gbuffer_4target": True,
            "tile_3dgs_splat_ready": splat_file.is_file(),
            "splat_vista_file": splat_file.name if splat_file.is_file() else None,
            "shallow_water_depth": True,
            "substrate_brdf_pom": True,
            "sensory_v4_optics": True,
        },
        "edge_corr": sg.get("edge_corr"),
        "guard_verdict": sg.get("verdict"),
        "render_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        "data_url": data_url,
        "viewer_url": f"/v1/media/viewer?img={out_img.name}",
    }


def handle_axongfx_stream_session(body: dict[str, Any]) -> tuple[int, dict[str, Any]]:
    """Create a persistent binary WebSocket / WebRTC AxonGFX + Sensory Engine stream session."""
    wid = _safe_id(body.get("world_id"), "aethergate_frontier")
    transport = str(body.get("transport") or "websocket_binary")
    lens_id = str(body.get("style_lens") or body.get("lens_id") or "photoreal_cinema")
    try:
        width = int(body.get("width") if body.get("width") is not None else 480)
        height = int(body.get("height") if body.get("height") is not None else 270)
        target_fps = int(body.get("target_fps") if body.get("target_fps") is not None else 60)
    except (TypeError, ValueError) as exc:
        return 400, {"ok": False, "error": f"invalid_session_params: {exc}"}
    sess = sensory_tl._STREAM_MANAGER.create_session(
        wid, transport=transport, lens_id=lens_id, width=width, height=height, target_fps=target_fps,
    )
    return 200, {"schema": SCHEMA, "ok": True, "session": sess}


def handle_axongfx_webrtc_offer(body: dict[str, Any]) -> tuple[int, dict[str, Any]]:
    """Negotiate low-latency WebRTC sidecar stream offer for an AxonGFX session."""
    sid = str(body.get("session_id") or "").strip()
    if not sid:
        return 400, {"ok": False, "error": "missing_session_id"}
    res = sensory_tl._STREAM_MANAGER.build_webrtc_offer(sid, client_sdp=body.get("sdp"))
    return (200 if res.get("ok") else 404), res


def handle_axongfx_ws_frame(query: dict[str, Any]) -> tuple[int, str, bytes]:
    """Serve the latest binary JPEG frame from an active AxonGFX stream session ring buffer."""
    if _as_bool(query.get("live", False)):
        wid = _safe_id(query.get("world_id"), "aethergate_frontier")
        sid = str(query.get("session_id") or "").strip() or f"axgfx-live-{wid}"
        try:
            payload = {
                "world_id": query.get("world_id", "aethergate_frontier"),
                "session_id": sid,
                "style_lens": query.get("style_lens", "photoreal_cinema"),
                "season": query.get("season", "day"),
                "width": int(query.get("width", 480)),
                "height": int(query.get("height", 270)),
                "camera_pos": [float(query.get("cx", 1.8)), float(query.get("cy", 5.0)), float(query.get("cz", 12.8))],
                "camera_yaw": float(query.get("yaw", 0.0)),
                "camera_pitch": float(query.get("pitch", -0.15)),
                "return_data_url": False,
                "save_preview": False,
            }
        except (TypeError, ValueError) as exc:
            return 400, "application/json", json.dumps({"ok": False, "error": f"invalid_live_params: {exc}"}).encode("utf-8")
        code, pay = handle_axongfx_stream_frame(payload)
        if code != 200 or not pay.get("ok"):
            return code, "application/json", json.dumps({"ok": False, "error": pay.get("error", "live_render_failed")}).encode("utf-8")
        blob = sensory_tl._STREAM_MANAGER.get_latest_binary_frame(str(pay.get("session_id") or sid))
        if blob is None:
            return 404, "application/json", b'{"ok":false,"error":"no_frame_buffered"}'
        return 200, "image/jpeg", blob
    sid = str(query.get("session_id") or "").strip()
    if not sid:
        return 400, "application/json", b'{"ok":false,"error":"missing_session_id"}'
    blob = sensory_tl._STREAM_MANAGER.get_latest_binary_frame(sid)
    if blob is None:
        return 404, "application/json", b'{"ok":false,"error":"no_frame_buffered"}'
    return 200, "image/jpeg", blob


_NVENC_LOCK = threading.Lock()
_NVENC_AVAILABLE: bool | None = None


def _check_nvenc_available(ffmpeg_bin: str) -> bool:
    global _NVENC_AVAILABLE
    if _NVENC_AVAILABLE is not None:
        return _NVENC_AVAILABLE
    with _NVENC_LOCK:
        if _NVENC_AVAILABLE is not None:
            return _NVENC_AVAILABLE
        try:
            probe = subprocess.run(
                [
                    ffmpeg_bin, "-hide_banner", "-loglevel", "error",
                    "-f", "lavfi", "-i", "color=c=black:s=160x96:d=0.05",
                    "-frames:v", "1", "-c:v", "h264_nvenc", "-preset", "p1",
                    "-gpu", "0", "-f", "null", "-",
                ],
                capture_output=True,
                timeout=5,
            )
            _NVENC_AVAILABLE = probe.returncode == 0
        except Exception:
            _NVENC_AVAILABLE = False
        return _NVENC_AVAILABLE


def _parse_stream_query(query: dict[str, Any], max_frames: int, even_align: bool = False) -> tuple[str, dict[str, Any], str, str, int, int, tuple[float, float, float], float, float, int]:
    wid = _safe_id(query.get("world_id"), "aethergate_frontier")
    lens = sensory.get_style_lens(query.get("style_lens") or "photoreal_cinema")
    season = str(query.get("season") or "day").strip().lower()
    if season not in ("day", "winter", "night"):
        season = "day"
    sid = str(query.get("session_id") or "").strip() or f"axgfx-live-{wid}"
    width, height = 480, 270
    cam_pos = (1.8, 5.0, 12.8)
    yaw, pitch = 0.0, -0.15
    n = 120
    try:
        width = max(160, min(2560, int(query.get("width", 480))))
        height = max(90, min(1440, int(query.get("height", 270))))
        if even_align:
            width -= width % 2
            height -= height % 2
        if query.get("district_index") is not None and query.get("cx") is None:
            d_idx = max(0, min(3, int(query.get("district_index", 0))))
            districts = WORLD_DISTRICTS.get(wid, WORLD_DISTRICTS["aethergate_frontier"])
            d_cfg = districts[d_idx]
            cam_pos = _to_vec3(d_cfg.get("camera_pos"), (1.8, 5.0, 12.8))
            yaw = float(d_cfg.get("camera_yaw", 0.0))
            pitch = float(d_cfg.get("camera_pitch", -0.15))
        else:
            cam_pos = (float(query.get("cx", 1.8)), float(query.get("cy", 5.0)), float(query.get("cz", 12.8)))
            yaw = float(query.get("yaw", 0.0))
            pitch = float(query.get("pitch", -0.15))
        raw_n = int(max_frames)
        n = max(1, min(3600, raw_n if raw_n > 0 else 3600))
    except (TypeError, ValueError):
        n = 1
    return wid, lens, season, sid, width, height, cam_pos, yaw, pitch, n


def iter_axongfx_mjpeg_frames(query: dict[str, Any], max_frames: int = 120) -> Iterator[bytes]:
    """3-stage overlapped async MJPEG pipeline: Vulkan producer (N+2) -> Sensory GPU
    worker (N+1) -> libturbojpeg SIMD encoder & HTTP yield (N)."""
    wid, lens, season, sid, width, height, cam_pos, yaw, pitch, n = _parse_stream_query(query, max_frames, even_align=False)
    try:
        jpeg_quality = max(50, min(95, int(query.get("jpeg_quality", 84))))
    except (TypeError, ValueError):
        jpeg_quality = 84
    look_dev = {
        "lens_id": lens["id"], "exposure": 0.0, "bloom_rolloff": 0.35,
        "mist_density": 0.20, "film_grain": 0.08,
    }

    q_vk: queue.Queue[dict[str, Any] | None] = queue.Queue(maxsize=2)
    q_rgb: queue.Queue[np.ndarray | None] = queue.Queue(maxsize=2)
    stop_ev = threading.Event()

    def _put_with_stop(q_dst: queue.Queue, val: Any) -> bool:
        while not stop_ev.is_set():
            try:
                q_dst.put(val, timeout=0.1)
                return True
            except queue.Full:
                continue
        return False

    def _producer() -> None:
        try:
            for _i in range(n):
                if stop_ev.is_set():
                    break
                res = _AXON_DAEMON.render_frame(wid, width, height, cam_pos, yaw, pitch, season=season)
                if res is None:
                    break
                if not _put_with_stop(q_vk, res):
                    break
        finally:
            _put_with_stop(q_vk, None)

    def _sensory_worker() -> None:
        try:
            while not stop_ev.is_set():
                try:
                    item = q_vk.get(timeout=0.1)
                except queue.Empty:
                    continue
                if item is None:
                    break
                rgb_arr, _meta = sensory_tl._STREAM_MANAGER.push_frame(
                    sid, item["albedo_rgb"],
                    depth_motion_rgba=item["depth_motion_rgba"],
                    material_id_rgba=item["material_id_rgba"],
                    normal_rgba=item["normal_rgba"],
                    world_id=wid, season=season, vulkan_ms=item["vulkan_ms"],
                    look_dev=look_dev, niagara_gpu=item.get("niagara_gpu"),
                    shallow_water=item.get("shallow_water"), jpeg_quality=jpeg_quality,
                    packed_gbuf_12ch=item.get("packed_gbuf_12ch"),
                    encode_jpeg=False,
                )
                if not _put_with_stop(q_rgb, rgb_arr):
                    break
        finally:
            _put_with_stop(q_rgb, None)

    t_prod = threading.Thread(target=_producer, daemon=True)
    t_sens = threading.Thread(target=_sensory_worker, daemon=True)
    t_prod.start()
    t_sens.start()
    yielded = 0
    try:
        while True:
            rgb_out = q_rgb.get()
            if rgb_out is None:
                break
            jpeg_bytes, _enc = sensory_tl._fast_encode_jpeg(rgb_out, quality=jpeg_quality)
            yielded += 1
            yield jpeg_bytes
        if yielded == 0:
            code, ctype, blob = handle_axongfx_ws_frame({**query, "live": 1})
            if code == 200 and ctype == "image/jpeg":
                for _i in range(n):
                    yield blob
    finally:
        stop_ev.set()
        for _q in (q_vk, q_rgb):
            try:
                while not _q.empty():
                    _q.get_nowait()
            except queue.Empty:
                pass
        t_prod.join(timeout=2.0)
        t_sens.join(timeout=2.0)


def iter_axongfx_h264_stream(query: dict[str, Any], max_frames: int = 120) -> Iterator[bytes]:
    """3-stage overlapped NVENC Annex-B H.264: Vulkan -> Sensory NV12 -> ffmpeg pipe -> stdout."""
    wid, lens, season, sid, width, height, cam_pos, yaw, pitch, n = _parse_stream_query(query, max_frames, even_align=True)
    if not str(query.get("session_id") or "").strip():
        sid = f"axgfx-h264-{wid}"
    import shutil as _shutil
    ffmpeg = _shutil.which("ffmpeg")
    if not ffmpeg:
        return
    nvenc = _check_nvenc_available(ffmpeg)
    try:
        nvenc_gpu = str(int(getattr(sensory_tl._get_sensory_device(), 'index', 0) or 0))
    except Exception:
        nvenc_gpu = '0'
    enc_args = (
        ["-c:v", "h264_nvenc", "-preset", "p1", "-tune", "ull", "-zerolatency", "1",
         "-g", "30", "-bf", "0", "-profile:v", "baseline", "-gpu", nvenc_gpu]
        if nvenc else
        ["-c:v", "libx264", "-preset", "ultrafast", "-tune", "zerolatency", "-g", "30", "-profile:v", "baseline"]
    )
    cmd = [
        ffmpeg, "-hide_banner", "-loglevel", "error",
        "-f", "rawvideo", "-pix_fmt", "nv12" if nvenc else "rgb24", "-s", f"{width}x{height}", "-r", "60", "-i", "pipe:0",
        *([] if nvenc else ["-pix_fmt", "yuv420p"]), *enc_args, "-f", "h264", "pipe:1",
    ]
    try:
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    except Exception:
        return
    q_vk: queue.Queue[dict[str, Any] | None] = queue.Queue(maxsize=2)
    q_nv12: queue.Queue[Any] = queue.Queue(maxsize=2)
    stop_ev = threading.Event()
    expected_bytes = (width * height * 3 // 2) if nvenc else (width * height * 3)
    req_fmt = "nv12" if nvenc else "rgb"

    def _put(q, item):
        while not stop_ev.is_set():
            try:
                q.put(item, timeout=0.1)
                return True
            except queue.Full:
                continue
        return False

    def _producer() -> None:
        try:
            for _i in range(n):
                if stop_ev.is_set():
                    break
                res = _AXON_DAEMON.render_frame(wid, width, height, cam_pos, yaw, pitch, season=season)
                if res is None:
                    break
                if not _put(q_vk, res):
                    break
        finally:
            _put(q_vk, None)

    def _cpu_nv12(rgb24) -> np.ndarray | None:
        try:
            a = np.ascontiguousarray(rgb24[:, :, :3], dtype=np.uint8)
            if a.shape[0] != height or a.shape[1] != width or a.shape[0] % 2 or a.shape[1] % 2:
                return None
            r = a[:, :, 0].astype(np.float32)
            g = a[:, :, 1].astype(np.float32)
            b = a[:, :, 2].astype(np.float32)
            y = np.clip(np.rint(0.257 * r + 0.504 * g + 0.098 * b + 16.0), 16, 235).astype(np.uint8)
            r2 = 0.25 * (r[0::2, 0::2] + r[0::2, 1::2] + r[1::2, 0::2] + r[1::2, 1::2])
            g2 = 0.25 * (g[0::2, 0::2] + g[0::2, 1::2] + g[1::2, 0::2] + g[1::2, 1::2])
            b2 = 0.25 * (b[0::2, 0::2] + b[0::2, 1::2] + b[1::2, 0::2] + b[1::2, 1::2])
            u = np.clip(np.rint(-0.148 * r2 - 0.291 * g2 + 0.439 * b2 + 128.0), 16, 240).astype(np.uint8)
            v = np.clip(np.rint(0.439 * r2 - 0.368 * g2 - 0.071 * b2 + 128.0), 16, 240).astype(np.uint8)
            out = np.empty((height * 3 // 2, width), dtype=np.uint8)
            out[:height] = y
            out[height:, 0::2] = u
            out[height:, 1::2] = v
            return out
        except Exception:
            return None

    def _sensory_nv12() -> None:
        model, gpu_meta = sensory_tl._ensure_gpu_student()
        try:
            while not stop_ev.is_set():
                try:
                    item = q_vk.get(timeout=0.2)
                except queue.Empty:
                    continue
                if item is None:
                    break
                rgb24 = item["albedo_rgb"]
                packed = item.get("packed_gbuf_12ch")
                frame_buf: np.ndarray | None = None
                try:
                    if model is not None and packed is not None and packed.ndim == 3 and packed.shape[2] == 12:
                        temp, _fm, _lm, _tm = sensory_tl._gpu_fused_sensory_relight_temporal(
                            model, gpu_meta, sensory_tl._STREAM_MANAGER.fp8_runner.slot_info, packed, sid,
                            lens_id=lens["id"], season=season, exposure=0.0, bloom_rolloff=0.35,
                            mist_density=0.20, film_grain=0.08, world_id=wid, output_format=req_fmt)
                        if temp is not None:
                            if nvenc:
                                if temp.ndim == 2 and temp.shape == (height * 3 // 2, width):
                                    frame_buf = np.ascontiguousarray(temp, dtype=np.uint8)
                                elif temp.ndim == 3 and temp.shape[0] == height and temp.shape[1] == width and temp.shape[2] >= 3:
                                    frame_buf = _cpu_nv12(temp)
                            else:
                                if temp.ndim == 3 and temp.shape[0] == height and temp.shape[1] == width and temp.shape[2] >= 3:
                                    frame_buf = np.ascontiguousarray(temp[:, :, :3], dtype=np.uint8)
                except Exception:
                    frame_buf = None
                if frame_buf is None:
                    frame_buf = _cpu_nv12(rgb24) if nvenc else np.ascontiguousarray(rgb24[:, :, :3], dtype=np.uint8)
                if frame_buf is None or frame_buf.nbytes != expected_bytes:
                    continue
                if not _put(q_nv12, frame_buf):
                    break
        finally:
            _put(q_nv12, None)

    def _pipe_writer() -> None:
        try:
            while not stop_ev.is_set():
                try:
                    data = q_nv12.get(timeout=0.2)
                except queue.Empty:
                    continue
                if data is None or proc.stdin is None:
                    break
                try:
                    proc.stdin.write(memoryview(data).cast("B"))
                    proc.stdin.flush()
                except (BrokenPipeError, OSError):
                    break
        finally:
            try:
                if proc.stdin is not None:
                    proc.stdin.close()
            except Exception:
                pass
    threads = [threading.Thread(target=f, daemon=True) for f in (_producer, _sensory_nv12, _pipe_writer)]
    for th in threads: th.start()
    try:
        if proc.stdout is not None:
            fd = proc.stdout.fileno()
            while True:
                chunk = os.read(fd, 32768)
                if not chunk: break
                yield chunk
    finally:
        stop_ev.set()
        for q in (q_vk, q_nv12):
            try:
                while not q.empty(): q.get_nowait()
            except queue.Empty: pass
        try:
            if proc.poll() is None:
                proc.terminate(); proc.wait(timeout=1.5)
        except Exception:
            try: proc.kill()
            except Exception: pass
        if proc.stdout is not None:
            try: proc.stdout.close()
            except Exception: pass
        for th in threads: th.join(timeout=2.0)


def handle_axongfx_profiler(query: dict[str, Any]) -> tuple[int, dict[str, Any]]:
    """Return real-time AxonGFX + Sensory GPU pass timings, draw calls, VRAM & KTX2 savings."""
    sid = str(query.get("session_id") or "").strip() or None
    return 200, sensory_tl._STREAM_MANAGER.get_profiler(sid)


def handle_axongfx_webrtc_track(query: dict[str, Any]) -> tuple[int, dict[str, Any]]:
    """Probe safe GPU-0/VA-API encoder & return WebRTC video track signaling info (Item #4)."""
    wid = _safe_id(query.get("world_id"), "aethergate_frontier")
    vaapi_probe: dict[str, Any] = {"ok": False, "fallback": "mjpeg_binary_stream"}
    try:
        import omnisurface_webrtc_sidecar as webrtc_sc  # type: ignore[import-not-found]
        vaapi_probe = webrtc_sc.select_safe_vaapi_device()
    except Exception as exc:
        vaapi_probe = {"ok": False, "reason": str(exc)[:120]}
    return 200, {
        "schema": SCHEMA,
        "ok": True,
        "world_id": wid,
        "transport": "webrtc_video_track",
        "codec": "H264_LOW_LATENCY",
        "sidecar": "omnisurface_webrtc_sidecar.py",
        "offer_endpoint": "/v1/cereworld/axongfx/webrtc_offer",
        "fallback_mjpeg_url": f"/v1/cereworld/axongfx/mjpeg_stream?world_id={wid}",
        "fallback_ws_frame_url": f"/v1/cereworld/axongfx/ws_frame?live=1&world_id={wid}",
        "live_h264_keyframe_url": f"/v1/cereworld/axongfx/webrtc_h264_keyframe?world_id={wid}",
        "live_h264_stream_url": f"/v1/cereworld/axongfx/h264_stream?world_id={wid}",
        "h264_profile": "baseline_annex_b",
        "live_video_track_ready": True,
        "vaapi_probe": vaapi_probe,
    }


def _validate_h264_keyframe(h264_bytes: bytes) -> bool:
    try:
        import omnisurface_webrtc_sidecar as webrtc_sc  # type: ignore[import-not-found]
        types = {int(n.get("type") or 0) for n in webrtc_sc.parse_h264_annexb_nals(h264_bytes)}
    except Exception:
        return False
    return 7 in types and 8 in types and 5 in types  # SPS, PPS, IDR


def handle_axongfx_webrtc_h264_keyframe(query: dict[str, Any]) -> tuple[int, str, bytes]:
    """Encode latest live JPEG as Annex-B H.264 IDR keyframe (SPS+PPS+IDR)."""
    wid = _safe_id(query.get("world_id"), "aethergate_frontier")
    jpg = MEDIA_DIR / f"stream_axongfx_{wid}.jpg"
    if not jpg.is_file():
        try:
            handle_axongfx_stream_frame({"world_id": wid})
        except Exception:
            pass
    if jpg.is_file():
        try:
            for _cmd in (
                ["ffmpeg", "-hide_banner", "-loglevel", "error", "-i", str(jpg),
                 "-vf", "scale=640:360:flags=bilinear,format=yuv420p", "-c:v", "h264_nvenc",
                 "-preset", "p1", "-tune", "ull", "-profile:v", "baseline", "-gpu", "0",
                 "-frames:v", "1", "-f", "h264", "pipe:1"],
                ["ffmpeg", "-hide_banner", "-loglevel", "error", "-i", str(jpg),
                 "-vf", "scale=640:360:flags=bilinear,format=yuv420p", "-c:v", "libx264",
                 "-preset", "ultrafast", "-tune", "zerolatency", "-profile:v", "baseline",
                 "-frames:v", "1", "-f", "h264", "pipe:1"],
            ):
                proc = subprocess.run(_cmd, capture_output=True, timeout=15)
                if proc.returncode == 0 and proc.stdout and _validate_h264_keyframe(proc.stdout):
                    return 200, "video/H264", proc.stdout
        except Exception:
            pass
    # Fallback: live sidecar session (safe VA-API probe, libx264 fallback inside).
    try:
        import omnisurface_webrtc_sidecar as webrtc_sc  # type: ignore[import-not-found]
        sess = webrtc_sc.MediaSidecarSession(width=640, height=360, fps=30)
        sess.start()
        try:
            getter = getattr(sess, "get_keyframe", None)
            if callable(getter):
                h264_bytes = getter() or b""
            else:
                h264_bytes = sess.request_idr().get("keyframe") or b""
        finally:
            sess.stop()
        if h264_bytes and _validate_h264_keyframe(h264_bytes):
            return 200, "video/H264", h264_bytes
    except Exception:
        pass
    return 502, "text/plain", b"h264 keyframe unavailable"


def handle_axongfx_spz_vista(query: dict[str, Any], media_dir: Path | None = None) -> tuple[int, str, bytes]:
    """Stream a compressed `.spz` 3DGS distant vista bundle for the requested world."""
    wid = _safe_id(query.get("world_id"), "aethergate_frontier")
    mdir = media_dir or MEDIA_DIR
    spz_p = mdir / f"vista_3dgs_{wid}.spz"
    if not spz_p.is_file():
        splat_p = mdir / f"vista_3dgs_{wid}.splat"
        if splat_p.is_file():
            sensory_tl.compress_splat_to_spz(splat_p, spz_p)
        else:
            return 404, "application/json", json.dumps({"ok": False, "error": f"spz_not_found:{wid}"}).encode("utf-8")
    return 200, "application/octet-stream", spz_p.read_bytes()


def handle_axongfx_hlod_manifest(query: dict[str, Any], media_dir: Path | None = None) -> tuple[int, dict[str, Any]]:
    """Return the 128m x 128m World Partition HLOD cell manifest & `.spz` vista metadata."""
    wid = _safe_id(query.get("world_id"), "aethergate_frontier")
    mdir = media_dir or MEDIA_DIR
    manifest = sensory_tl.build_world_partition_hlod_manifest(wid, media_dir=mdir)
    spz_p = mdir / f"vista_3dgs_{wid}.spz"
    if spz_p.is_file():
        manifest["spz_header"] = sensory_tl.inspect_spz(spz_p)
    return 200, {"schema": SCHEMA, "ok": True, **manifest}


def _walk_suffix_names(root: Path, suffix: str) -> list[str]:
    if not root.is_dir():
        return []
    names: set[str] = set()
    seen_dirs: set[str] = set()
    for cur_dir, dirs, files in os.walk(root, followlinks=True):
        try:
            real = os.path.realpath(cur_dir)
        except OSError:
            continue
        if real in seen_dirs:
            dirs[:] = []
            continue
        seen_dirs.add(real)
        for fn in files:
            if fn.endswith(suffix):
                names.add(fn)
    return sorted(names)


def handle_cerebuild_manifest(world_id: str | None = None) -> tuple[int, dict[str, Any]]:
    """Return live CereBuild baked rig manifest, 35-clip BVH mocap bank, KTX2 textures, modular kits & 3DGS .splat vistas."""
    wid = _safe_id(world_id, "aethergate_frontier")
    rigs_m = _read_json_safe(TELEM_DIR / "cerebuild_live_rig_manifest.json") or {}
    bvh_files = _walk_suffix_names(MEDIA_DIR, ".bvh")
    ktx2_files = _walk_suffix_names(MEDIA_DIR, ".ktx2")
    splat_files = sorted(p.name for p in MEDIA_DIR.glob("vista_3dgs_*.splat")) if MEDIA_DIR.is_dir() else []
    kit_files = sorted(p.name for p in (MEDIA_DIR / "cerebuild_modular_kits").glob("*.glb")) if (MEDIA_DIR / "cerebuild_modular_kits").is_dir() else []
    world_splat = f"vista_3dgs_{wid}.splat"
    world_bvhs = [f for f in bvh_files if f.startswith(f"{wid}_")]
    hdri_files = sorted(p.name for p in (MEDIA_DIR / "hdri").glob(f"{wid}_*.hdr")) if (MEDIA_DIR / "hdri").is_dir() else []
    vfx_files = sorted(p.name for p in (MEDIA_DIR / "vfx_atlases").glob(f"{wid}_*")) if (MEDIA_DIR / "vfx_atlases").is_dir() else []
    decal_files = sorted(p.name for p in (MEDIA_DIR / "decals").glob(f"{wid}_*")) if (MEDIA_DIR / "decals").is_dir() else []
    trim_files = sorted(p.name for p in (MEDIA_DIR / "ktx2_trims").glob(f"{wid}_*.ktx2")) if (MEDIA_DIR / "ktx2_trims").is_dir() else []
    wild_glbs = sorted(p.name for p in (MEDIA_DIR / "wildlife").glob(f"{wid}_*.glb")) if (MEDIA_DIR / "wildlife").is_dir() else []
    wild_vat = f"{wid}_wildlife_vat.png"
    map2d_fn = f"{wid}_world_map_2d.png"
    portrait_files = sorted(p.name for p in (MEDIA_DIR / "npc_portraits").glob(f"{wid}_*.png")) if (MEDIA_DIR / "npc_portraits").is_dir() else []
    scar_dir = MEDIA_DIR / "scars" / wid
    scar_pairs: list[dict[str, Any]] = []
    if scar_dir.is_dir():
        for before_p in sorted(scar_dir.glob("*_before.glb")):
            scar_id = before_p.name[: -len("_before.glb")]
            after_fn = f"{scar_id}_after.glb"
            scar_pairs.append({
                "scar_id": scar_id,
                "before_url": f"/v1/cereworld/cerebuild/asset?kind=scar&name={before_p.name}",
                "after_url": f"/v1/cereworld/cerebuild/asset?kind=scar&name={after_fn}" if (scar_dir / after_fn).is_file() else None,
            })
    interiors = sorted(p.name for p in (MEDIA_DIR / "cerebuild_walkin_interiors").glob(f"interior_{wid}_*.glb")) if (MEDIA_DIR / "cerebuild_walkin_interiors").is_dir() else []
    bestiary = sorted(p.name for p in (MEDIA_DIR / "cerebuild_bestiary").glob(f"bestiary_{wid}_*.glb")) if (MEDIA_DIR / "cerebuild_bestiary").is_dir() else []
    arkit52 = sorted(p.name for p in (MEDIA_DIR / "cerebuild_npcs_arkit52").glob(f"npc_{wid}_*.glb")) if (MEDIA_DIR / "cerebuild_npcs_arkit52").is_dir() else []
    vfx_pngs = [f for f in vfx_files if f.endswith(".png")]
    decal_pngs = [f for f in decal_files if f.endswith(".png")]
    world_assets = {
        "scar_pairs": scar_pairs,
        "wildlife_glbs": [f"/v1/cereworld/cerebuild/asset?kind=wildlife&name={f}" for f in wild_glbs],
        "world_map_2d_url": f"/v1/cereworld/cerebuild/asset?kind=map2d&name={map2d_fn}" if (MEDIA_DIR / "world_maps_2d" / map2d_fn).is_file() else None,
        "npc_portraits": [{"file": f, "url": f"/v1/cereworld/cerebuild/asset?kind=portrait&name={f}"} for f in portrait_files],
        "vfx_flipbooks": [f"/v1/cereworld/cerebuild/asset?kind=vfx&name={f}" for f in vfx_pngs],
        "decals": [f"/v1/cereworld/cerebuild/asset?kind=vfx&name={f}" for f in decal_pngs],
        "walkin_interiors": [f"/v1/cereworld/cerebuild/asset?kind=interior&name={f}" for f in interiors],
        "bestiary_glbs": [f"/v1/cereworld/cerebuild/asset?kind=bestiary&name={f}" for f in bestiary],
        "arkit52_npcs": [f"/v1/cereworld/cerebuild/asset?kind=arkit52&name={f}" for f in arkit52],
    }
    nt_dir = MEDIA_DIR / "cerebuild_neural_trim_sheets" / wid
    neural_sheets: dict[str, Any] | None = None
    if nt_dir.is_dir():
        tsm = _read_json_safe(nt_dir / "trim_sheet_manifest.json")
        if isinstance(tsm, dict):
            def _nt_urls(ext: str) -> dict[str, str]:
                out: dict[str, str] = {}
                for kk in ("albedo", "normal", "roughness", "metallic", "emissive"):
                    if (nt_dir / f"{kk}.{ext}").is_file():
                        out[kk] = f"/v1/cereworld/cerebuild/asset?kind=neural_trim&name={wid}__{kk}.{ext}"
                return out
            maps_png = _nt_urls("png")
            maps_ktx2 = _nt_urls("ktx2")
            neural_sheets = {
                "ready": bool(maps_png or maps_ktx2),
                "world_id": wid,
                "arch_style": tsm.get("arch_style"),
                "neural_baked": bool(tsm.get("neural_baked", False)),
                "sobel_edge_corr": tsm.get("sobel_edge_corr"),
                "maps_png": maps_png,
                "maps_ktx2": maps_ktx2,
            }
    recipe_bench = _read_json_safe(TELEM_DIR / "cereworld_recipe_bench_latest.json") or {}
    if neural_sheets is not None:
        world_assets["neural_trim_sheets"] = neural_sheets
    recipe_score = next((w.get("score") for w in recipe_bench.get("worlds", []) if w.get("world_id") == wid), None)
    art_dir_vaults: dict[str, int] = {}
    for _vd in (
        "hero_weapons_tools",
        "interior_furniture_sets",
        "water_caustics_foam",
        "micro_detail_maps",
        "clue_inspection_3d",
        "diegetic_ui_frames",
        "npc_costume_variants",
        "skyboxes_dynamic_clouds",
        "world_signature_hero_props",
    ):
        _vp = MEDIA_DIR / _vd
        art_dir_vaults[_vd] = len(list(_vp.glob(f"{wid}_*"))) if _vp.is_dir() else 0
    return 200, {
        "schema": SCHEMA,
        "ok": True,
        "world_id": wid,
        "baked_rig_count": rigs_m.get("baked_count", 0),
        "bvh_mocap_source": rigs_m.get("bvh_mocap_source"),
        "rigged_assets": rigs_m.get("assets", []),
        "bvh_bank_count": len(bvh_files),
        "bvh_bank": bvh_files[:64],
        "world_bvh_actions": [{"file": f, "url": f"/v1/cereworld/cerebuild/asset?kind=bvh&name={f}"} for f in world_bvhs],
        "ktx2_count": len(ktx2_files),
        "ktx2_textures": [{"file": f, "url": f"/v1/cereworld/cerebuild/asset?kind=ktx2&name={f}"} for f in ktx2_files[:64]],
        "modular_kits_count": len(kit_files),
        "modular_kits": [{"file": f, "url": f"/v1/cereworld/cerebuild/asset?kind=kit&name={f}"} for f in kit_files],
        "splat_vistas": splat_files,
        "world_splat_url": f"/v1/media/files/{world_splat}" if (MEDIA_DIR / world_splat).is_file() else None,
        "hdri_domes": [{"file": f, "url": f"/v1/cereworld/cerebuild/asset?kind=hdri&name={f}"} for f in hdri_files],
        "vfx_flipbooks": [{"file": f, "url": f"/v1/cereworld/cerebuild/asset?kind=vfx&name={f}"} for f in vfx_files],
        "pbr_decals": [{"file": f, "url": f"/v1/cereworld/cerebuild/asset?kind=vfx&name={f}"} for f in decal_files],
        "ktx2_trim_sheets": [{"file": f, "url": f"/v1/cereworld/cerebuild/asset?kind=ktx2&name={f}"} for f in trim_files],
        "wildlife_assets": [{"file": f, "url": f"/v1/cereworld/cerebuild/asset?kind=wildlife&name={f}"} for f in wild_glbs],
        "wildlife_vat_url": f"/v1/cereworld/cerebuild/asset?kind=wildlife&name={wild_vat}" if (MEDIA_DIR / "wildlife" / wild_vat).is_file() else None,
        "world_map_2d_url": f"/v1/cereworld/cerebuild/asset?kind=map2d&name={map2d_fn}" if (MEDIA_DIR / "world_maps_2d" / map2d_fn).is_file() else None,
        "npc_portraits": [{"file": f, "url": f"/v1/cereworld/cerebuild/asset?kind=portrait&name={f}"} for f in portrait_files],
        "neural_trim_sheets": neural_sheets,
        "world_assets": world_assets,
        "art_director_recipe_score": recipe_score,
        "art_director_vaults": art_dir_vaults,
        "wardrobe_catalog": sorted(char_forge.WARDROBE_CATALOG.keys()),
        "monster_archetypes": sorted(char_forge.MONSTER_SPECS.keys()),
    }


def handle_cerebuild_asset(kind: str, name: str) -> tuple[int, str, bytes]:
    """Safely serve verified KTX2 textures, HDRIs, wildlife VATs, VFX, 2D maps, portraits, BVH, or GLBs with strict traversal checks."""
    k = str(kind or "").strip().lower()
    fn = str(name or "").strip()
    if k == "neural_trim":
        if "__" not in fn:
            return 400, "application/json", b'{"ok":false,"error":"invalid_asset_params"}'
        wid_part, file_part = fn.split("__", 1)
        if (
            not wid_part
            or not _SAFE_CLIP_RE.match(wid_part)
            or ".." in wid_part or ".." in file_part
            or "/" in wid_part or "/" in file_part
            or "\\" in wid_part or "\\" in file_part
            or not re.fullmatch(r"[a-z0-9_]{1,64}\.(png|ktx2|json)", file_part.lower())
        ):
            return 400, "application/json", b'{"ok":false,"error":"invalid_asset_params"}'
        base_nt = (MEDIA_DIR / "cerebuild_neural_trim_sheets").resolve()
        target = (base_nt / wid_part / file_part).resolve()
        try:
            target.relative_to(base_nt)
        except ValueError:
            return 400, "application/json", b'{"ok":false,"error":"unsafe_asset_path"}'
        if not target.is_file():
            return 404, "application/json", b'{"ok":false,"error":"not_found"}'
        ct = "image/png" if file_part.lower().endswith(".png") else ("application/json" if file_part.lower().endswith(".json") else "image/ktx2")
        return 200, ct, target.read_bytes()
    if k not in ("ktx2", "bvh", "kit", "tree", "scar", "vehicle", "signage", "spline", "hdri", "wildlife", "vfx", "map2d", "portrait", "interior", "bestiary", "arkit52") or not fn or not _SAFE_CLIP_RE.match(fn) or ".." in fn or "/" in fn or "\\" in fn:
        return 400, "application/json", b'{"ok":false,"error":"invalid_asset_params"}'
    if k == "ktx2":
        roots = [MEDIA_DIR / "ktx2_trims", MEDIA_DIR / "vfx_atlases", MEDIA_DIR / "decals", MEDIA_DIR / "compressed" / "ktx2"]
        ctype = "image/ktx2"
    elif k == "hdri":
        roots = [MEDIA_DIR / "hdri"]
        ctype = "application/octet-stream"
    elif k == "wildlife":
        roots = [MEDIA_DIR / "wildlife"]
        ctype = "image/png" if fn.lower().endswith(".png") else "model/gltf-binary"
    elif k == "vfx":
        roots = [MEDIA_DIR / "vfx_atlases", MEDIA_DIR / "decals"]
        ctype = "image/ktx2" if fn.lower().endswith(".ktx2") else "image/png"
    elif k == "map2d":
        roots = [MEDIA_DIR / "world_maps_2d"]
        ctype = "image/png"
    elif k == "portrait":
        roots = [MEDIA_DIR / "npc_portraits"]
        ctype = "image/png"
    elif k == "bvh":
        roots = [
            MEDIA_DIR / "mocap_bank" / "hero_actions",
            MEDIA_DIR / "mocap_bank" / "motion_matching",
            MEDIA_DIR / "mocap_bank" / "actions",
            MEDIA_DIR / "mocap_bank" / "beat_bvh",
        ]
        ctype = "text/plain; charset=utf-8"
    elif k == "tree":
        roots = [MEDIA_DIR / "cerebuild_trees"]
        ctype = "model/gltf-binary"
    elif k == "vehicle":
        roots = [MEDIA_DIR / "vehicles"]
        ctype = "model/gltf-binary"
    elif k == "spline":
        roots = [MEDIA_DIR / "splines"]
        ctype = "model/gltf-binary"
    elif k == "scar":
        roots = [p for p in (MEDIA_DIR / "scars").iterdir() if p.is_dir()] if (MEDIA_DIR / "scars").is_dir() else []
        ctype = "model/gltf-binary"
    elif k == "signage":
        roots = [p for p in (MEDIA_DIR / "signage").iterdir() if p.is_dir()] if (MEDIA_DIR / "signage").is_dir() else []
        ctype = "model/gltf-binary"
    elif k == "interior":
        roots = [MEDIA_DIR / "cerebuild_walkin_interiors"]
        ctype = "model/gltf-binary"
    elif k == "bestiary":
        roots = [MEDIA_DIR / "cerebuild_bestiary"]
        ctype = "model/gltf-binary"
    elif k == "arkit52":
        roots = [MEDIA_DIR / "cerebuild_npcs_arkit52"]
        ctype = "model/gltf-binary"
    else:
        roots = [MEDIA_DIR / "cerebuild_modular_kits"]
        ctype = "model/gltf-binary"
    for root in roots:
        base = root.resolve()
        target = (base / fn).resolve()
        try:
            target.relative_to(base)
        except ValueError:
            continue
        if target.is_file():
            return 200, ctype, target.read_bytes()
    return 404, "application/json", b'{"ok":false,"error":"asset_not_found"}'


def handle_cerebuild_utilization(query: dict[str, Any], media_dir: Path | None = None) -> tuple[int, dict[str, Any]]:
    """Run live 60-dim CereBuild scene utilization, Merkle cache, HLOD draw-call & PBR QA audit."""
    import cerebuild_utilization_auditor as util_mod  # type: ignore[import-not-found]
    raw_wid = str(query.get("world_id") or query.get("worlds") or "all").strip().lower()
    worlds_arg = "all" if raw_wid in ("", "all") else ",".join(_safe_id(w) for w in raw_wid.split(",") if w.strip())
    rep = util_mod.run_utilization_audit(media_dir or MEDIA_DIR, worlds_arg or "all")
    return 200, rep


def handle_cerebuild_inspector(query: dict[str, Any], media_dir: Path | None = None) -> tuple[int, dict[str, Any]]:
    """CereBuild Visual Inspector / Turntable Diff endpoint."""
    import cereworld_studio_ux_suite as studio_ux  # type: ignore[import-not-found]
    wid = _safe_id(query.get("world_id"), "sunset_speedway")
    rel_path = str(query.get("path") or "vehicles/vehicle_sunset_speedway_solaris_gt_07.glb").strip()
    role = str(query.get("role") or "prop").strip().lower()
    if role not in ("prop", "hero"):
        role = "prop"
    return studio_ux.inspect_world_asset(wid, rel_path, asset_role=role, media_dir=media_dir or MEDIA_DIR)


def _get_studio_ux_store(db_path: Path | None = None) -> Any:
    import cereworld_studio_ux_suite as studio_ux  # type: ignore[import-not-found]
    return studio_ux.StudioUXStore(db_path or studio_ux.DEFAULT_DB)


def handle_studio_god_mode_patch(body: dict[str, Any], *, db_path: Path | None = None) -> tuple[int, dict[str, Any]]:
    wid = _safe_id(body.get("world_id"), "aethergate_frontier")
    owner_id = _safe_id(body.get("owner_id"), "creator")
    patch = body.get("patch") if isinstance(body.get("patch"), dict) else {}
    label = str(body.get("label") or "god_mode_patch")[:64]
    store = _get_studio_ux_store(db_path)
    res = store.apply_god_mode_patch(
        wid,
        owner_id,
        patch,
        label=label,
        hot_reload_fn=lambda payload: handle_core_hot_reload(payload)[1],
    )
    return (200 if res.get("ok") else 400), res


def handle_studio_playtest_prm(body: dict[str, Any], *, db_path: Path | None = None) -> tuple[int, dict[str, Any]]:
    wid = _safe_id(body.get("world_id"), "aethergate_frontier")
    owner_id = _safe_id(body.get("owner_id"), "creator")
    store = _get_studio_ux_store(db_path)
    recipe_id = str(body.get("apply_recipe_id") or "").strip()
    if recipe_id:
        res = store.apply_auto_fix_recipe(wid, owner_id, recipe_id)
        if not res.get("ok"):
            return 400, res
        crit = store.run_playtest_prm_critique(wid)
        return 200, {"ok": True, "auto_fix": res, "critique": crit}
    return 200, store.run_playtest_prm_critique(wid)


def handle_studio_sequencer(
    method: str,
    query: dict[str, Any],
    body: dict[str, Any] | None = None,
    *,
    db_path: Path | None = None,
) -> tuple[int, dict[str, Any]]:
    store = _get_studio_ux_store(db_path)
    if method.upper() == "GET":
        wid = _safe_id(query.get("world_id"), "aethergate_frontier")
        tid = _safe_id(query.get("timeline_id"), "main_quest")
        return 200, store.get_sequencer_timeline(wid, tid)
    b = body or {}
    wid = _safe_id(b.get("world_id"), "aethergate_frontier")
    tid = _safe_id(b.get("timeline_id"), "main_quest")
    tracks = b.get("tracks") if isinstance(b.get("tracks"), dict) else {}
    res = store.upsert_sequencer_timeline(wid, tid, tracks)
    return (200 if res.get("ok") else 400), res


def handle_studio_version(
    method: str,
    query: dict[str, Any],
    body: dict[str, Any] | None = None,
    *,
    db_path: Path | None = None,
) -> tuple[int, dict[str, Any]]:
    store = _get_studio_ux_store(db_path)
    if method.upper() == "GET":
        wid = _safe_id(query.get("world_id"), "aethergate_frontier")
        return 200, {"schema": SCHEMA, "ok": True, "world_id": wid, "versions": store.list_versions(wid)}
    b = body or {}
    wid = _safe_id(b.get("world_id"), "aethergate_frontier")
    owner_id = _safe_id(b.get("owner_id"), "creator")
    action = str(b.get("action") or "snapshot").strip().lower()
    if action == "rollback":
        vid = str(b.get("version_id") or "").strip()
        res = store.rollback_version(wid, vid, owner_id)
        return (200 if res.get("ok") else 404), res
    _, cur_state = store.get_latest_state(wid)
    state = b.get("state") if isinstance(b.get("state"), dict) else cur_state
    label = str(b.get("label") or "manual_snapshot")[:64]
    return 200, store.create_version_snapshot(wid, owner_id, state, label=label)


def handle_studio_fork(body: dict[str, Any], *, db_path: Path | None = None) -> tuple[int, dict[str, Any]]:
    wid = _safe_id(body.get("world_id"), "aethergate_frontier")
    owner_id = _safe_id(body.get("owner_id"), "community_creator")
    fork_name = str(body.get("fork_name") or "")[:80]
    store = _get_studio_ux_store(db_path)
    return 200, store.fork_world(wid, owner_id, fork_name=fork_name)


def handle_studio_export(body: dict[str, Any], *, db_path: Path | None = None, out_dir: Path | None = None) -> tuple[int, dict[str, Any]]:
    wid = _safe_id(body.get("world_id"), "aethergate_frontier")
    target = str(body.get("target") or "axongfx").strip().lower()
    store = _get_studio_ux_store(db_path)
    res = store.export_playable_bundle(wid, target=target, out_dir=out_dir)
    return (200 if res.get("ok") else 400), res


def handle_mocap_search(query: dict[str, Any]) -> tuple[int, dict[str, Any]]:
    """Nearest-neighbor Motion Matching pose search over the 320+ clip BVH Mocap Bank."""
    wid = _safe_id(query.get("world_id"), "")
    action_q = _safe_id(query.get("action"), "")
    cat_q = _safe_id(query.get("category"), "")
    try:
        speed = float(query.get("speed")) if query.get("speed") not in (None, "") else None
        turn = float(query.get("turn")) if query.get("turn") not in (None, "") else 0.0
        top_k = max(1, min(12, int(query.get("top_k") or 5)))
    except (TypeError, ValueError):
        return 400, {"ok": False, "error": "invalid_mocap_query"}

    idx_doc = _read_json_safe(TELEM_DIR / "mocap_motion_matching_index.json") or {}
    clips = list(idx_doc.get("clips") or [])
    if wid:
        clips = [c for c in clips if c.get("world_id") == wid] or clips
    if cat_q:
        clips = [c for c in clips if c.get("category") == cat_q] or clips

    scored = []
    for c in clips:
        cost = 0.0
        if action_q:
            act = str(c.get("action") or "")
            if act == action_q:
                cost -= 100.0
            elif action_q in act:
                cost -= 40.0
        if speed is not None:
            cost += abs(float(c.get("speed_cm_s") or 0.0) - speed) * 0.1
        cost += abs(float(c.get("turn_deg") or 0.0) - turn) * 0.05
        scored.append((cost, c))
    scored.sort(key=lambda x: x[0])
    matches = [c for _, c in scored[:top_k]]
    return 200, {
        "schema": SCHEMA,
        "ok": True,
        "total_indexed": len(idx_doc.get("clips") or []),
        "matches": matches,
    }


def handle_factory_inventory() -> tuple[int, dict[str, Any]]:
    """Return live verified Stage 1-4 Blockbuster Content Factory inventory & QA gate summary."""
    fm = _read_json_safe(TELEM_DIR / "cereworld_content_factory_manifest.json")
    return 200, {
        "schema": SCHEMA,
        "ok": True,
        "manifest_ready": fm is not None,
        "factory": fm or {"counts": {}, "qa_gate_passed": 0, "qa_gate_failed": 0},
    }


def handle_recipe_bench(query: dict[str, Any], media_dir: Path | None = None) -> tuple[int, dict[str, Any]]:
    """Run live 29-dimension Blockbuster WorldRecipeBench audit for one or all worlds."""
    import cerebuild_world_recipe_bench as recipe_bench  # type: ignore[import-not-found]
    raw_wid = str(query.get("world_id") or query.get("worlds") or "all").strip().lower()
    worlds_arg = "all" if raw_wid in ("", "all") else ",".join(_safe_id(w) for w in raw_wid.split(",") if w.strip())
    report = recipe_bench.run_bench(media_dir or MEDIA_DIR, worlds_arg or "all")
    return 200, {"ok": True, **report}


def handle_recipe_bench_scaffold(query: dict[str, Any]) -> tuple[int, dict[str, Any]]:
    """Generate a Day-1 30-dimension blockbuster starter recipe blueprint for any new world."""
    import cerebuild_world_recipe_bench as recipe_bench  # type: ignore[import-not-found]
    wid = _safe_id(query.get("world_id"), "new_blockbuster_world")
    genre = _safe_id(query.get("genre"), "open_world_rpg")
    scaf = recipe_bench.scaffold_world_recipe(wid, genre=genre)
    return 200, {"ok": True, **scaf}


def handle_sensory_v5_status() -> tuple[int, dict[str, Any]]:
    """Return live Sensory Engine v5 6-pillar readiness, Blackwell GPU 0 student checkpoint & RSI queue status."""
    import cereworld_sensory_v5_suite as sv5  # type: ignore[import-not-found]
    return 200, sv5.get_sensory_v5_status()


def handle_sensory_portrait_control(body: dict[str, Any]) -> tuple[int, dict[str, Any]]:
    """Synthesize live emotional talking portrait control (ARKit-52 visemes + skin physiology + Cosmos keypoint/4K)."""
    import cereworld_sensory_v5_suite as sv5  # type: ignore[import-not-found]
    wid = _safe_id(body.get("world_id"), "neon_harbor")
    npc_id = _safe_id(body.get("npc_id"), "fig_korrath")
    emotion = _safe_id(body.get("emotion"), "neutral")
    viseme = _safe_id(body.get("viseme"), "aa")
    try:
        intensity = float(body.get("emotion_intensity", 0.8))
        rms = float(body.get("audio_rms", 0.55))
        dist_m = float(body.get("closeup_distance_m", 1.4))
    except (TypeError, ValueError):
        return 400, {"ok": False, "error": "invalid_portrait_params"}
    res = sv5.EmotionalTalkingPortraitController().synthesize_portrait_control(
        world_id=wid, npc_id=npc_id, emotion=emotion, emotion_intensity=intensity,
        viseme=viseme, audio_rms=rms, closeup_distance_m=dist_m,
        upscale_4k=bool(body.get("upscale_4k", True)),
    )
    return 200, {"ok": True, **res}


_SENSORY_LORA_BANK: Any = None


def handle_sensory_lora_swap(body: dict[str, Any]) -> tuple[int, dict[str, Any]]:
    """Hot-swap active 32 MB rank-16 Style-Lens & seasonal LoRA adapter in <2ms."""
    global _SENSORY_LORA_BANK
    import cereworld_sensory_v5_suite as sv5  # type: ignore[import-not-found]
    if _SENSORY_LORA_BANK is None:
        _SENSORY_LORA_BANK = sv5.StyleLensLoRABank()
    lens = _safe_id(body.get("lens_id") or body.get("style_lens"), "") or None
    season = _safe_id(body.get("season_mood") or body.get("season"), "") or None
    res = _SENSORY_LORA_BANK.hot_swap(lens_id=lens, season_mood=season)
    res.pop("channel_delta", None)
    return 200, res


def handle_avatar_catalog(query: dict[str, Any] | None = None, *, db_path: Path | None = None) -> tuple[int, dict[str, Any]]:
    """Return Player Avatar Creator catalog; when world_id is passed, strictly gates assets & pets to that world."""
    import cereworld_avatar_creator as avc  # type: ignore[import-not-found]
    q = query if isinstance(query, dict) else {}
    wid = _safe_id(q.get("world_id"), "") or None
    pid = _safe_id(q.get("player_id"), "player_1")
    return 200, {"ok": True, **avc.get_avatar_creator_catalog(world_id=wid, player_id=pid, db_path=db_path)}


def handle_avatar_world_policy(
    method: str,
    query: dict[str, Any] | None = None,
    body: dict[str, Any] | None = None,
    *,
    db_path: Path | None = None,
) -> tuple[int, dict[str, Any]]:
    """Get or update a World Creator's per-world avatar policy (pet_policy, allow_cross_world_cosmetics, starter/earnable pets)."""
    import cereworld_avatar_creator as avc  # type: ignore[import-not-found]
    q = query if isinstance(query, dict) else {}
    b = body if isinstance(body, dict) else {}
    wid = _safe_id(b.get("world_id") or q.get("world_id"), "aethergate_frontier")
    store = avc.PlayerAvatarStore(db_path=db_path or avc.DEFAULT_DB)
    try:
        if method.upper() == "POST":
            pol = store.set_world_policy(wid, b)
            return 200, {"ok": True, "world_id": wid, "world_policy": pol}
        pol = store.get_world_policy(wid)
        return 200, {"ok": True, "world_id": wid, "world_policy": pol}
    except ValueError as exc:
        return 400, {"ok": False, "error": str(exc)[:200]}
    finally:
        store.close()


def handle_avatar_unlock_pet(body: dict[str, Any], *, db_path: Path | None = None) -> tuple[int, dict[str, Any]]:
    """Unlock an earn-in-world companion pet for a player in a specific world."""
    import cereworld_avatar_creator as avc  # type: ignore[import-not-found]
    pid = _safe_id(body.get("player_id"), "player_1")
    wid = _safe_id(body.get("world_id"), "aethergate_frontier")
    pet_id = _safe_id(body.get("pet_id"), "")
    source = _safe_id(body.get("source"), "quest")
    store = avc.PlayerAvatarStore(db_path=db_path or avc.DEFAULT_DB)
    try:
        res = store.unlock_pet(pid, wid, pet_id, source=source)
        return 200, {"ok": True, **res}
    except ValueError as exc:
        return 400, {"ok": False, "error": str(exc)[:200]}
    finally:
        store.close()


def handle_avatar_profile(query: dict[str, Any], *, db_path: Path | None = None) -> tuple[int, dict[str, Any]]:
    """Return saved character slots & compiled active avatar for a player_id."""
    import cereworld_avatar_creator as avc  # type: ignore[import-not-found]
    pid = _safe_id(query.get("player_id"), "player_1")
    wid = _safe_id(query.get("world_id"), "") or None
    store = avc.PlayerAvatarStore(db_path=db_path or avc.DEFAULT_DB)
    try:
        slots = store.list_slots(pid)
        active = store.load(pid, world_id=wid) or store.active(pid)
        eff_wid = wid or (active.get("world_id") if isinstance(active, dict) else None) or "aethergate_frontier"
        pol = store.get_world_policy(eff_wid)
        unlocked = store.list_unlocked_pets(pid, eff_wid)
        base_spec = {**(active or {}), "player_id": pid, "world_id": eff_wid}
        compiled = avc.compile_runtime_avatar(base_spec, policy=pol, unlocked_pets=unlocked)
        dna = avc.encode_dna_code(compiled["avatar"])
        return 200, {"ok": True, "player_id": pid, "world_id": eff_wid, "world_policy": pol, "unlocked_pets": unlocked, "slots": slots, "active": compiled, "dna_code": dna}
    finally:
        store.close()


def handle_avatar_save(body: dict[str, Any], *, db_path: Path | None = None) -> tuple[int, dict[str, Any]]:
    """Validate (world-scoped + pet-policy), persist character slot to SQLite, and return compiled runtime avatar + DNA."""
    import cereworld_avatar_creator as avc  # type: ignore[import-not-found]
    pid = _safe_id(body.get("player_id"), "player_1")
    spec = body.get("avatar") if isinstance(body.get("avatar"), dict) else body
    raw_slot = body.get("slot")
    store = avc.PlayerAvatarStore(db_path=db_path or avc.DEFAULT_DB)
    try:
        if raw_slot is None:
            slot = None
        elif isinstance(raw_slot, bool):
            raise ValueError("slot must be integer 0-7")
        else:
            slot = int(raw_slot)
        saved = store.save(pid, spec, slot=slot, make_active=bool(body.get("make_active", True)))
        eff_wid = saved["avatar"]["world_id"]
        pol = store.get_world_policy(eff_wid)
        unlocked = store.list_unlocked_pets(pid, eff_wid)
        compiled = avc.compile_runtime_avatar(saved["avatar"], policy=pol, unlocked_pets=unlocked)
        dna = avc.encode_dna_code(saved["avatar"])
        return 200, {"ok": True, "slot": saved["slot"], "slots": store.list_slots(pid), "runtime": compiled, "dna_code": dna}
    except ValueError as exc:
        return 400, {"ok": False, "error": str(exc)[:200]}
    finally:
        store.close()


def handle_avatar_from_prompt(body: dict[str, Any], *, db_path: Path | None = None) -> tuple[int, dict[str, Any]]:
    """Generate world-scoped avatar from natural-language prompt, deterministic randomizer, or checksummed CERE-DNA code."""
    import cereworld_avatar_creator as avc  # type: ignore[import-not-found]
    wid = _safe_id(body.get("world_id"), "aethergate_frontier")
    pid = _safe_id(body.get("player_id"), "player_1")
    dna_in = str(body.get("dna_code") or "").strip()
    store = avc.PlayerAvatarStore(db_path=db_path or avc.DEFAULT_DB)
    try:
        pol = store.get_world_policy(wid)
        unlocked = store.list_unlocked_pets(pid, wid)
        if dna_in:
            spec = avc.decode_dna_code(dna_in, target_world_id=wid, policy=pol, unlocked_pets=unlocked)
            mode = "dna_import"
        elif bool(body.get("randomize")):
            seed = int(body["seed"]) if body.get("seed") is not None else None
            spec = avc.randomize_avatar(world_id=wid, seed=seed, policy=pol, unlocked_pets=unlocked)
            mode = "randomize"
        else:
            prompt_text = str(body.get("prompt_text") or body.get("prompt") or "")
            seed = int(body["seed"]) if body.get("seed") is not None else None
            spec = avc.generate_from_prompt(prompt_text, world_id=wid, seed=seed, policy=pol, unlocked_pets=unlocked)
            mode = "prompt"
        compiled = avc.compile_runtime_avatar(spec, policy=pol, unlocked_pets=unlocked)
        return 200, {"ok": True, "mode": mode, "runtime": compiled, "dna_code": avc.encode_dna_code(spec)}
    except ValueError as exc:
        return 400, {"ok": False, "error": str(exc)[:200]}
    finally:
        store.close()


def handle_avatar_from_photo(body: dict[str, Any], *, db_path: Path | None = None) -> tuple[int, dict[str, Any]]:
    """Convert an uploaded human profile photo (base64 PNG/JPEG/WebP) into a world-scoped avatar.

    Enforces World Creator `allow_photo_to_avatar` policy (403 when disabled) and never stores raw photo bytes.
    """
    import base64
    import cereworld_avatar_creator as avc  # type: ignore[import-not-found]

    wid = _safe_id(body.get("world_id"), "aethergate_frontier")
    pid = _safe_id(body.get("player_id"), "player_1")
    raw_b64 = str(body.get("image_base64") or body.get("photo_base64") or "").strip()
    likeness_mode = body.get("likeness_mode")
    if not raw_b64:
        return 400, {"ok": False, "error": "image_base64 is required"}
    if "," in raw_b64 and raw_b64.lower().startswith("data:"):
        raw_b64 = raw_b64.split(",", 1)[1].strip()
    try:
        image_bytes = base64.b64decode(raw_b64, validate=True)
    except Exception:
        return 400, {"ok": False, "error": "invalid base64 image payload"}

    store = avc.PlayerAvatarStore(db_path=db_path or avc.DEFAULT_DB)
    try:
        pol = store.get_world_policy(wid)
        unlocked = store.list_unlocked_pets(pid, wid)
        spec, photo_analysis = avc.generate_avatar_from_photo(
            image_bytes,
            world_id=wid,
            policy=pol,
            unlocked_pets=unlocked,
            likeness_mode=str(likeness_mode) if likeness_mode else None,
        )
        compiled = avc.compile_runtime_avatar(spec, policy=pol, unlocked_pets=unlocked, photo_analysis=photo_analysis)
        return 200, {
            "ok": True,
            "mode": "photo_to_avatar",
            "world_id": wid,
            "runtime": compiled,
            "dna_code": avc.encode_dna_code(spec),
            "photo_analysis": photo_analysis,
        }
    except PermissionError as exc:
        return 403, {"ok": False, "error": str(exc)[:200]}
    except ValueError as exc:
        return 400, {"ok": False, "error": str(exc)[:200]}
    finally:
        store.close()


def handle_pets_manifest(query: dict[str, Any], *, db_path: Path | None = None) -> tuple[int, dict[str, Any]]:
    """Return interactive companion pets & guard/monster beasts for a world and player."""
    import cerebuild_companion_pets_forge as pets_mod  # type: ignore[import-not-found]
    wid = _safe_id(query.get("world_id"), "aethergate_frontier")
    player_id = _safe_id(query.get("player_id"), "guest")
    ctrl = pets_mod.CompanionPetController(db_path=db_path or pets_mod.DEFAULT_PETS_DB)
    return 200, ctrl.get_world_pets(wid, player_id=player_id)


def handle_pets_interact(body: dict[str, Any], *, db_path: Path | None = None) -> tuple[int, dict[str, Any]]:
    """Execute a live pet/guard/beast interaction (follow, sit, pet, play, sleep, vocalize, warn, stalk, pack_flank, lunge, pacify)."""
    import cerebuild_companion_pets_forge as pets_mod  # type: ignore[import-not-found]
    wid = _safe_id(body.get("world_id"), "aethergate_frontier")
    player_id = _safe_id(body.get("player_id"), "guest")
    pet_id = _safe_id(body.get("pet_id"), "")
    action = _safe_id(body.get("action"), "pet")
    ctrl = pets_mod.CompanionPetController(db_path=db_path or pets_mod.DEFAULT_PETS_DB)
    res = ctrl.interact(wid, player_id, pet_id, action)
    return (200 if res.get("ok") else 400), res


def handle_cerebuild_forge(body: dict[str, Any]) -> tuple[int, dict[str, Any]]:
    """Invoke live CereBuild Character Forge on demand from World Studio / God Mode."""
    char_id = _safe_id(body.get("char_id"), "studio_hero")
    archetype = _safe_id(body.get("archetype"), "humanoid_full")
    wardrobe = _safe_id(body.get("wardrobe"), "guild_tunic")
    hair_style = _safe_id(body.get("hair_style"), "braided_anisotropic")
    try:
        skin_sss = max(0.0, min(1.0, float(body.get("skin_sss") if body.get("skin_sss") is not None else 0.72)))
    except (TypeError, ValueError):
        return 400, {"ok": False, "error": "invalid_skin_sss"}
    forged = char_forge.forge_parametric_character(
        char_id=char_id,
        archetype=archetype,
        wardrobe=wardrobe,
        skin_sss=skin_sss,
        hair_style=hair_style,
    )
    return 200, {"schema": SCHEMA, "ok": True, "forged": forged}


def handle_audio_manifest(world_id: str | None = None) -> tuple[int, dict[str, Any]]:
    """Return live 4-layer ACE-Step stems, 3 acoustic IR WAVs, TangoFlux 4x RR foley, and Chatterbox acted leads."""
    wid = _safe_id(world_id, "aethergate_frontier")
    stems: dict[str, str] = {}
    for layer in ("calm", "explore", "tension", "finale"):
        fn = f"bgm_{wid}_{layer}.ogg"
        if (MEDIA_DIR / fn).is_file():
            stems[layer] = f"/v1/media/files/{fn}"

    irs: dict[str, str] = {}
    open_fn = WORLD_OPEN_IR.get(wid, "ir_valley_stone_arch.wav")
    if (MEDIA_DIR / open_fn).is_file():
        irs["open"] = f"/v1/media/files/{open_fn}"
    for zone in ("alley", "interior"):
        fn = f"ir_{wid}_{zone}.wav"
        if (MEDIA_DIR / fn).is_file():
            irs[zone] = f"/v1/media/files/{fn}"

    foley_banks: dict[str, list[str]] = {}
    for bank in WORLD_FOLEY_BANKS.get(wid, ["footstep_cobblestone"]):
        urls = [f"/v1/media/files/{bank}_rr{i}.ogg" for i in (1, 2, 3, 4) if (MEDIA_DIR / f"{bank}_rr{i}.ogg").is_file()]
        if urls:
            foley_banks[bank] = urls

    cb = _read_json_safe(TELEM_DIR / "cereworld_chatterbox_acted_vo.json") or {}
    acted_leads: list[dict[str, Any]] = []
    for rec in (cb.get("worlds") or {}).get(wid) or []:
        wf = Path(str(rec.get("wav_file") or ""))
        if wf.is_file():
            acted_leads.append({
                "figure_id": rec.get("figure_id"),
                "character": rec.get("character"),
                "gender": rec.get("gender"),
                "duration_s": rec.get("duration_s"),
                "url": f"/v1/cereworld/audio/clip?kind=vo&name={wf.name}",
            })

    world_sfx: dict[str, str] = {}
    masters_dir = MEDIA_DIR / "audio_masters"
    if masters_dir.is_dir():
        prefix = f"sfx_{wid}_"
        for p in sorted(masters_dir.glob(f"{prefix}*.wav")):
            evt = p.name[len(prefix) : -4]
            if evt:
                world_sfx[evt] = f"/v1/cereworld/audio/clip?kind=sfx&name={p.name}"

    return 200, {
        "schema": SCHEMA,
        "ok": True,
        "world_id": wid,
        "stems": stems,
        "acoustic_irs": irs,
        "tangoflux_foley": foley_banks,
        "chatterbox_leads": acted_leads,
        "world_sfx": world_sfx,
        "master_duck_db": -11.0,
    }


def handle_audio_clip(kind: str, name: str) -> tuple[int, str, bytes]:
    """Safely serve verified Chatterbox acted VO, TangoFlux foley, or world SFX WAVs with strict traversal checks."""
    k = str(kind or "").strip().lower()
    fn = str(name or "").strip()
    if k not in ("vo", "foley", "sfx") or not fn or not _SAFE_CLIP_RE.match(fn) or ".." in fn or "/" in fn or "\\" in fn:
        return 400, "application/json", b'{"ok":false,"error":"invalid_clip_params"}'
    if k == "sfx" and not (fn.startswith("sfx_") and fn.endswith(".wav")):
        return 400, "application/json", b'{"ok":false,"error":"invalid_sfx_filename"}'
    base = (MEDIA_DIR / "audio_masters").resolve() if k == "sfx" else (MEDIA_DIR / "audio_masters" / ("acted_vo" if k == "vo" else "foley")).resolve()
    target = (base / fn).resolve()
    try:
        target.relative_to(base)
    except ValueError:
        return 403, "application/json", b'{"ok":false,"error":"forbidden_path"}'
    if not target.is_file():
        return 404, "application/json", b'{"ok":false,"error":"clip_not_found"}'
    ctype = "audio/wav" if target.suffix.lower() == ".wav" else "audio/ogg"
    return 200, ctype, target.read_bytes()


_GAS_LOCK = threading.Lock()
_GAS_SESSIONS: dict[str, tuple[Any, float]] = {}


def handle_core_abilities(body: dict[str, Any]) -> tuple[int, dict[str, Any]]:
    """GAS Combat Ability system (Item #9): list or activate cooldown/stamina abilities with synced VFX/foley."""
    import cerecore_systems as ccs  # type: ignore[import-not-found]
    wid = _safe_id(body.get("world_id"), "aethergate_frontier")
    pid = _safe_id(body.get("player_id"), "local_hero")
    action = str(body.get("action") or "list").strip().lower()
    now_s = time.monotonic()
    key = f"{wid}:{pid}"
    with _GAS_LOCK:
        if len(_GAS_SESSIONS) >= 256 and key not in _GAS_SESSIONS:
            _GAS_SESSIONS.pop(next(iter(_GAS_SESSIONS)))
        entry = _GAS_SESSIONS.get(key)
        if entry is None:
            gas = ccs.GameplayAbilitySystem()
            last_t = now_s
        else:
            gas, last_t = entry
            dt = max(0.0, now_s - last_t)
            gas.stamina = min(100.0, gas.stamina + dt * 12.0)
        _GAS_SESSIONS[key] = (gas, now_s)

        if action == "activate":
            ab_id = str(body.get("ability_id") or "Sable_RunicHammer").strip()
            res = gas.activate(ab_id, now_s)
            return (200 if res.get("ok") else 400), {
                "schema": SCHEMA,
                "world_id": wid,
                "player_id": pid,
                **res,
            }

        abilities_view = []
        for ab in gas.abilities.values():
            ready_at = gas.cooldown_ready_at.get(ab.ability_id, 0.0)
            abilities_view.append({
                "ability_id": ab.ability_id,
                "stamina_cost": ab.stamina_cost,
                "cooldown_s": ab.cooldown_s,
                "remaining_cd_s": round(max(0.0, ready_at - now_s), 2),
                "stagger_damage": ab.stagger_damage,
                "vfx_cue": ab.vfx_cue,
                "foley_cue": ab.foley_cue,
            })
        return 200, {
            "schema": SCHEMA,
            "ok": True,
            "world_id": wid,
            "player_id": pid,
            "stamina": round(gas.stamina, 1),
            "abilities": abilities_view,
        }


def handle_core_goap_schedule(query: dict[str, Any]) -> tuple[int, dict[str, Any]]:
    """GOAP NPC Daily Routine Scheduler (Item #9): living time-of-day & rain-shelter NPC schedules."""
    import cerecore_systems as ccs  # type: ignore[import-not-found]
    wid = _safe_id(query.get("world_id"), "aethergate_frontier")
    try:
        hour_24 = float(query.get("hour_24") if query.get("hour_24") not in (None, "") else 14.0)
        energy = float(query.get("energy") if query.get("energy") not in (None, "") else 0.85)
    except (TypeError, ValueError):
        return 400, {"ok": False, "error": "invalid_goap_params"}
    if not (math.isfinite(hour_24) and math.isfinite(energy)):
        return 400, {"ok": False, "error": "non_finite_goap_params"}
    energy = max(0.0, min(1.0, energy))
    is_raining = _as_bool(query.get("is_raining", False))
    active_plan = ccs.GoapNpcScheduler.plan_action(hour_24, is_raining, energy)
    daily_slots = [
        {"slot": "morning", "hour_24": 9.0, **ccs.GoapNpcScheduler.plan_action(9.0, False, 0.9)},
        {"slot": "afternoon_rain", "hour_24": 14.0, **ccs.GoapNpcScheduler.plan_action(14.0, True, 0.8)},
        {"slot": "dusk", "hour_24": 19.5, **ccs.GoapNpcScheduler.plan_action(19.5, False, 0.7)},
        {"slot": "night", "hour_24": 1.0, **ccs.GoapNpcScheduler.plan_action(1.0, False, 0.4)},
    ]
    return 200, {
        "schema": SCHEMA,
        "ok": True,
        "world_id": wid,
        "hour_24": round(hour_24 % 24.0, 2),
        "is_raining": is_raining,
        "active_plan": active_plan,
        "daily_slots": daily_slots,
    }


def _to_vec3(v: Any, default: tuple[float, float, float]) -> tuple[float, float, float]:
    if v is None:
        return default
    if isinstance(v, (list, tuple)) and len(v) == 3:
        return (float(v[0]), float(v[1]), float(v[2]))
    raise ValueError("expected 3-element numeric vector")


def handle_core_tick(body: dict[str, Any]) -> tuple[int, dict[str, Any]]:
    """Run live CereCore tactical EQS + AI Perception + Control Rig Foot-IK + Motion Warping tick."""
    wid = _safe_id(body.get("world_id"), "aethergate_frontier")
    try:
        agent_pos = _to_vec3(body.get("agent_pos"), (0.0, 0.0, 0.0))
        threat_pos = _to_vec3(body.get("threat_pos"), (10.0, 0.0, 0.0))
        vel = _to_vec3(body.get("velocity"), (1.8, 0.0, 2.4))
        target_pos = _to_vec3(body.get("target_pos"), (agent_pos[0] + 2.5, agent_pos[1], agent_pos[2] + 3.0))
        now_s = float(body.get("now_s") if body.get("now_s") is not None else 1.0)
        sound_event = body.get("sound_event")
        sound_pos = None
        sound_radius = 14.0
        sound_src = "player_action"
        if isinstance(sound_event, dict):
            sound_pos = _to_vec3(sound_event.get("pos"), threat_pos)
            sound_radius = float(sound_event.get("loudness_radius_m") if sound_event.get("loudness_radius_m") is not None else 14.0)
            sound_src = str(sound_event.get("source_id") or "player_action")
    except (TypeError, ValueError) as exc:
        return 400, {"ok": False, "error": f"invalid_tick_payload: {exc}"}

    pillar = cc_t2.AabbObstacle("district_cover", (3.5, 0.0, -1.2), (5.5, 4.0, 1.2))
    water = cc_t2.WaterHazardZone("canal_basin", (0.0, 8.0), 2.5)
    eqs = cc_t2.EqsQueryRunner(obstacles=[pillar], water_zones=[water])
    eqs_res = eqs.run_ring_query(agent_pos=agent_pos, threat_pos=threat_pos)

    perc = cc_t2.AiPerceptionSystem(obstacles=[pillar], sight_range_m=28.0, fov_deg=110.0, memory_decay_s=12.0)
    sight = perc.sense_sight(agent_pos, (1.0, 0.0, 0.0), "player", threat_pos, now_s=now_s)
    sound = None
    if sound_pos is not None:
        sound = perc.sense_sound(agent_pos, sound_src, sound_pos, sound_radius, now_s=now_s)

    rig = cc_t2.ControlRigFullBodyIK()
    ik = rig.solve_frame(
        pelvis_pos=(agent_pos[0], agent_pos[1] + 0.86, agent_pos[2]),
        velocity_xyz=vel,
        ground_normal=(0.08, 0.99, 0.10),
        left_foot_target=(agent_pos[0] - 0.12, agent_pos[1], agent_pos[2] + 0.16),
        right_foot_target=(agent_pos[0] + 0.12, agent_pos[1], agent_pos[2] - 0.14),
    )
    base_traj = [(agent_pos[0], agent_pos[1], agent_pos[2] + i * 0.3) for i in range(6)]
    warped = cc_t2.MotionWarper.warp_trajectory(base_traj, agent_pos, target_pos, target_yaw_rad=0.25)

    speed_cm_s = round(math.hypot(float(vel[0]), float(vel[2])) * 100.0, 1)
    turn_deg = float(body.get("turn_deg") or 0.0)
    action_trigger = _safe_id(body.get("action_trigger") or body.get("action"), "")
    motion_matching: dict[str, Any] | None = None
    ms_code, ms_pay = handle_mocap_search({
        "world_id": wid,
        "speed": speed_cm_s,
        "turn": turn_deg,
        "action": action_trigger,
        "category": ("hero_signature" if action_trigger else ""),
        "top_k": 3,
    })
    if ms_code == 200:
        matches = ms_pay.get("matches") or []
        if matches:
            m0 = matches[0] if isinstance(matches[0], dict) else {}
            bvh_fn = str(m0.get("bvh_file") or m0.get("file") or "")
            motion_matching = {
                "clip_id": str(m0.get("clip_id") or m0.get("file") or m0.get("action") or ""),
                "action": m0.get("action"),
                "category": m0.get("category"),
                "bvh_url": m0.get("bvh_url") or (f"/v1/cereworld/cerebuild/asset?kind=bvh&name={bvh_fn}" if bvh_fn else None),
                "speed_cm_s": m0.get("speed_cm_s"),
                "turn_deg": m0.get("turn_deg"),
                "candidate_count": len(matches),
            }
    secondary_motion = {
        "cloth_sway_deg": round(4.0 + min(speed_cm_s, 300.0) * 0.02, 2),
        "anticipation_phase": ("strike" if action_trigger else ("locomotion" if speed_cm_s > 25.0 else "idle")),
        "spring_damping": 0.72,
    }

    return 200, {
        "schema": SCHEMA,
        "ok": True,
        "world_id": wid,
        "eqs_best": eqs_res["best"],
        "perception_sight": sight,
        "perception_sound": sound,
        "control_rig_ik": {
            "left_foot_err_m": round(ik["left_leg"]["error_m"], 6),
            "right_foot_err_m": round(ik["right_leg"]["error_m"], 6),
            "slope_pitch_rad": round(ik["slope_pitch_rad"], 4),
            "turn_lean_rad": round(ik["turn_lean_rad"], 4),
        },
        "motion_warp_final_err_m": round(warped["final_error_m"], 6),
        "motion_matching": motion_matching,
        "speed_cm_s": speed_cm_s,
        "turn_deg": turn_deg,
        "secondary_motion": secondary_motion,
    }


def handle_core_hot_reload(body: dict[str, Any]) -> tuple[int, dict[str, Any]]:
    """Apply `<100ms` atomic Merkle diff patch to live world state with rollback on invalid patch."""
    wid = _safe_id(body.get("world_id"), "aethergate_frontier")
    ops = body.get("ops")
    if not isinstance(ops, list) or not ops:
        return 400, {"ok": False, "error": "ops must be a non-empty list of patch operations"}
    with _HOT_RELOAD_LOCK:
        st = _get_live_state(wid)
        res = cc_t2.LiveHotReloadPatcher.apply_patch(st, ops)
        status = 200 if res["ok"] else 400
        return status, {"schema": SCHEMA, "world_id": wid, **res, "state": copy.deepcopy(st)}


def handle_core_scars(
    method: str,
    query: dict[str, Any],
    body: dict[str, Any] | None = None,
    db_path: Path | None = None,
) -> tuple[int, dict[str, Any]]:
    """GET or POST per-player `canon_scope="personal"` world scars with strict player isolation."""
    db = db_path or DEFAULT_SCARS_DB
    store = cc_t2.PersonalWorldScarStore(db)
    try:
        if method.upper() == "GET":
            wid = _safe_id(query.get("world_id"), "aethergate_frontier")
            pid = _safe_id(query.get("player_id"), "guest")
            scars = store.load_scars(wid, pid)
            return 200, {"schema": SCHEMA, "ok": True, "world_id": wid, "player_id": pid, "canon_scope": "personal", "scars": scars}
        if method.upper() == "POST":
            b = body or {}
            wid = _safe_id(b.get("world_id"), "aethergate_frontier")
            pid = _safe_id(b.get("player_id"), "guest")
            skey = _safe_id(b.get("scar_key"), "")
            skind = _safe_id(b.get("scar_kind"), "world_event")
            payload = b.get("payload") if isinstance(b.get("payload"), dict) else {}
            if not skey:
                return 400, {"ok": False, "error": "scar_key is required"}
            store.record_scar(wid, pid, skey, skind, payload)
            scars = store.load_scars(wid, pid)
            return 200, {"schema": SCHEMA, "ok": True, "world_id": wid, "player_id": pid, "canon_scope": "personal", "recorded": skey, "scar_count": len(scars)}
        return 405, {"ok": False, "error": f"unsupported_method:{method}"}
    finally:
        store.close()


def handle_audio_metasounds_status(query: dict[str, Any] | None = None) -> tuple[int, dict[str, Any]]:
    """Return live deterministic MegaSounds world DSP patch topology & per-world status."""
    wid = _safe_id((query or {}).get("world_id"), "")
    st = metasounds_dsp.get_metasounds_status(world_id=wid or None)
    return 200, {"schema": SCHEMA, **st}


def handle_audio_metasounds(body: dict[str, Any]) -> tuple[int, str, bytes]:
    """Synthesize a deterministic MegaSounds world DSP stem (RIFF WAV bytes or JSON telemetry + wav_b64)."""
    wid = str(body.get("world_id") or "").strip().lower()
    fmt = str(body.get("format") or "wav").strip().lower()
    try:
        duration_s = float(body.get("duration_s") if body.get("duration_s") is not None else 0.5)
        sample_rate = int(body.get("sample_rate") or 48000)
    except (TypeError, ValueError):
        return 400, "application/json", b'{"ok":false,"error":"invalid_metasounds_payload"}'
    params = body.get("params") if isinstance(body.get("params"), dict) else {}
    try:
        wav_bytes, telemetry = metasounds_dsp.synthesize_metasounds_wav(wid, params, duration_s, sample_rate)
    except KeyError:
        return 404, "application/json", json.dumps({"ok": False, "error": f"unknown_world:{wid}"}).encode("utf-8")
    except (ValueError, RuntimeError):
        return 500, "application/json", b'{"ok":false,"error":"metasounds_synthesis_failed"}'
    if fmt == "json":
        payload = {
            "schema": SCHEMA,
            "ok": True,
            "telemetry": telemetry,
            "wav_b64": base64.b64encode(wav_bytes).decode("ascii"),
        }
        return 200, "application/json", json.dumps(payload).encode("utf-8")
    return 200, "audio/wav", wav_bytes


def run_self_test() -> dict[str, Any]:
    s_code, s_pay = handle_engine_status()
    assert s_code == 200 and s_pay["ok"] is True and s_pay["sensory_v4"]["lens_count"] == 16, s_pay

    with tempfile.TemporaryDirectory() as td:
        tdir = Path(td)
        r_code, r_pay = handle_axongfx_render(
            {"world_id": "neon_harbor", "style_lens": "rain_neon_anamorphic", "width": 160, "height": 96},
            media_dir=tdir,
        )
        assert r_code == 200 and r_pay["ok"] is True and float(r_pay.get("edge_corr") or 0.0) >= 0.85, r_pay

        bad_code, _ = handle_axongfx_render({"width": "not_an_int"}, media_dir=tdir)
        assert bad_code == 400

        # Test live Sensory Engine v4 render on an inline canvas JPEG + face ROI
        sample_im = Image.fromarray(np.full((96, 160, 3), 120, dtype=np.uint8))
        sample_b64 = _encode_jpeg_data_url(sample_im)
        sr_code, sr_pay = handle_sensory_render(
            {"world_id": "neon_harbor", "style_lens": "photoreal_cinema", "image_b64": sample_b64, "face_detail": True},
            media_dir=tdir,
        )
        assert sr_code == 200 and sr_pay["ok"] is True and sr_pay["mode"] == "canvas_sensory_v4" and sr_pay.get("data_url", "").startswith("data:image/jpeg;base64,"), sr_pay
        cs_code, cs_pay = handle_sensory_cosmos_status({"world_id": "neon_harbor"})
        assert cs_code == 200 and cs_pay["ok"] is True and "cosmos_transfer2_5" in cs_pay["cosmos_transfer"], cs_pay
        sr2_code, sr2_pay = handle_sensory_render(
            {"world_id": "neon_harbor", "style_lens": "photoreal_cinema", "image_b64": sample_b64, "transfer_backend": "auto", "upscale_4k": True},
            media_dir=tdir)
        assert sr2_code == 200 and sr2_pay["ok"] is True and "cosmos_transfer" in sr2_pay and sr2_pay["cosmos_transfer"]["backend"] in ("cosmos_transfer2_5", "cosmos_transfer1_7b", "optics_v4"), sr2_pay

        # Test live AxonGFX + Sensory Engine interactive stream frame + WebRTC/WS session + profiler + SPZ/HLOD
        ss_code, ss_pay = handle_axongfx_stream_session({"world_id": "sunset_speedway", "transport": "websocket_binary", "style_lens": "motorsport_clearcoat"})
        assert ss_code == 200 and ss_pay["ok"] is True and ss_pay["session"]["session_id"].startswith("axgfx-"), ss_pay
        sid = ss_pay["session"]["session_id"]
        wo_code, wo_pay = handle_axongfx_webrtc_offer({"session_id": sid, "sdp": "v=0"})
        assert wo_code == 200 and wo_pay["ok"] is True and wo_pay["threejs_bypassed"] is True, wo_pay
        sf_code, sf_pay = handle_axongfx_stream_frame(
            {"world_id": "sunset_speedway", "session_id": sid, "style_lens": "coastal_grand_tour", "width": 160, "height": 96, "camera_pos": [0.0, 2.0, 6.0], "exposure": 0.1, "bloom_rolloff": 0.4},
            media_dir=tdir,
        )
        assert sf_code == 200 and sf_pay["ok"] is True and sf_pay["threejs_bypassed"] is True and sf_pay.get("data_url", "").startswith("data:image/jpeg;base64,"), sf_pay
        pr_code, pr_pay = handle_axongfx_profiler({"session_id": sid})
        assert pr_code == 200 and pr_pay["ok"] is True and pr_pay["profiler"]["draw_calls"] < 120, pr_pay
        hl_code, hl_pay = handle_axongfx_hlod_manifest({"world_id": "aethergate_frontier"})
        assert hl_code == 200 and hl_pay["ok"] is True and hl_pay["under_120_draw_calls"] is True, hl_pay
        spz_code, spz_ct, spz_blob = handle_axongfx_spz_vista({"world_id": "aethergate_frontier"})
        assert spz_code == 200 and spz_ct == "application/octet-stream" and len(spz_blob) > 1000, (spz_code, spz_ct, len(spz_blob))

        # Test CereBuild manifest + on-demand Character Forge + KTX2/BVH asset serving & traversal guard
        cm_code, cm_pay = handle_cerebuild_manifest("aethergate_frontier")
        assert cm_code == 200 and cm_pay["ok"] is True and cm_pay["baked_rig_count"] >= 1 and cm_pay["ktx2_count"] >= 1 and cm_pay["bvh_bank_count"] >= 32, cm_pay
        cf_code, cf_pay = handle_cerebuild_forge({"char_id": "test_guard", "archetype": "humanoid_full", "wardrobe": "guild_tunic"})
        assert cf_code == 200 and cf_pay["ok"] is True and "forged" in cf_pay, cf_pay
        bad_asset_code, _, _ = handle_cerebuild_asset("ktx2", "../etc/passwd")
        assert bad_asset_code == 400

        ms_code, ms_pay = handle_mocap_search({"world_id": "zen_sanctuary", "speed": 140})
        assert ms_code == 200 and ms_pay["ok"] is True, ms_pay
        ams_code, ams_pay = handle_audio_metasounds_status({"world_id": "aethergate_frontier"})
        assert ams_code == 200 and ams_pay["ok"] is True and ams_pay["patch_count"] >= 1, ams_pay
        amf_code, amf_ct, amf_blob = handle_audio_metasounds({"world_id": "aethergate_frontier", "format": "wav", "duration_s": 0.2})
        assert amf_code == 200 and amf_ct == "audio/wav" and amf_blob[:4] == b"RIFF", (amf_code, amf_ct, len(amf_blob))
        amj_code, amj_ct, amj_blob = handle_audio_metasounds({"world_id": "aethergate_frontier", "format": "json"})
        assert amj_code == 200 and amj_ct == "application/json" and json.loads(amj_blob)["ok"] is True, (amj_code, amj_ct)
        bad_ms_code, _, _ = handle_audio_metasounds({"world_id": "not_a_world", "format": "json"})
        assert bad_ms_code == 404
        live_code, live_ct, live_blob = handle_axongfx_ws_frame({"live": 1, "world_id": "aethergate_frontier", "width": 160, "height": 96, "return_data_url": False})
        assert live_code == 200 and live_ct == "image/jpeg" and len(live_blob) > 100, (live_code, live_ct, len(live_blob))
        mjpeg_frames = list(iter_axongfx_mjpeg_frames({"live": 1, "world_id": "aethergate_frontier", "width": 160, "height": 96}, max_frames=3))
        assert len(mjpeg_frames) == 3 and all(f[:2] == b"\xff\xd8" for f in mjpeg_frames), len(mjpeg_frames)
        h264_blob = b"".join(iter_axongfx_h264_stream({"live": 1, "world_id": "aethergate_frontier", "width": 160, "height": 96}, max_frames=3))
        assert len(h264_blob) >= 8 and h264_blob[:4] in (b"\x00\x00\x00\x01", b"\x00\x00\x01"), len(h264_blob)
        sff_code, sff_pay = handle_axongfx_stream_frame(
            {"world_id": "sunset_speedway", "season": "winter", "width": 1280, "height": 720, "return_data_url": False},
            media_dir=tdir,
        )
        assert sff_code == 200 and sff_pay["ok"] is True and "data_url" not in sff_pay and sff_pay["season"] == "winter", (sff_code, sff_pay.get("season"))
        fi_code, fi_pay = handle_factory_inventory()
        assert fi_code == 200 and fi_pay["ok"] is True, fi_pay
        rb_code, rb_pay = handle_recipe_bench({"world_id": "aethergate_frontier"})
        assert rb_code == 200 and rb_pay["ok"] is True and rb_pay["dimension_count"] >= 30 and rb_pay["passed"] is True, rb_pay
        sc_code, sc_pay = handle_recipe_bench_scaffold({"world_id": "nova_citadel", "genre": "cyberpunk_noir"})
        assert sc_code == 200 and sc_pay["ok"] is True and sc_pay["dimension_count"] >= 30 and sc_pay["world_id"] == "nova_citadel", sc_pay
        v5_code, v5_pay = handle_sensory_v5_status()
        assert v5_code == 200 and v5_pay["ok"] is True and "joy" in v5_pay["portrait_emotions"], v5_pay
        pc_code, pc_pay = handle_sensory_portrait_control({"world_id": "neon_harbor", "npc_id": "fig_korrath", "emotion": "anger", "viseme": "aa", "audio_rms": 0.8})
        assert pc_code == 200 and pc_pay["ok"] is True and pc_pay["speaking"] is True and pc_pay["cosmos_controls"]["keypoint_enabled"] is True, pc_pay
        ls_code, ls_pay = handle_sensory_lora_swap({"lens_id": "rain_neon_anamorphic", "season_mood": "lantern_night"})
        assert ls_code == 200 and ls_pay["ok"] is True and ls_pay["under_2ms_sla"] is True, ls_pay
        p_db = tdir / "pets.sqlite3"
        pm_code, pm_pay = handle_pets_manifest({"world_id": "sunken_catacombs", "player_id": "alice"}, db_path=p_db)
        assert pm_code == 200 and pm_pay["ok"] is True and pm_pay["pet_count"] >= 3, pm_pay
        pi_code, pi_pay = handle_pets_interact({"world_id": "sunken_catacombs", "player_id": "alice", "pet_id": "plague_rat_swarm", "action": "pack_flank"}, db_path=p_db)
        assert pi_code == 200 and pi_pay["ok"] is True and pi_pay["disposition"] == "hostile_monster", pi_pay

        # Test Audio manifest + strict traversal guard on clip endpoint
        am_code, am_pay = handle_audio_manifest("neon_harbor")
        assert am_code == 200 and am_pay["ok"] is True and len(am_pay["stems"]) == 4 and len(am_pay["acoustic_irs"]) >= 2, am_pay
        bad_clip_code, _, _ = handle_audio_clip("vo", "../etc/passwd")
        assert bad_clip_code == 400

        t_code, t_pay = handle_core_tick({
            "world_id": "sunken_catacombs",
            "agent_pos": [0.0, 0.0, 0.0],
            "threat_pos": [10.0, 0.0, 0.0],
            "sound_event": {"source_id": "brazier_fall", "pos": [6.0, 0.0, 0.0], "loudness_radius_m": 15.0},
        })
        assert t_code == 200 and t_pay["ok"] is True and t_pay["eqs_best"]["covered"] is True, t_pay

        h_code, h_pay = handle_core_hot_reload({
            "world_id": "zen_sanctuary",
            "ops": [{"op": "set", "path": ["lighting_mode"], "value": "sakura_twilight"}],
        })
        assert h_code == 200 and h_pay["ok"] is True and h_pay["elapsed_ms"] < 100.0, h_pay

        db = tdir / "scars.sqlite3"
        p_code, p_pay = handle_core_scars("POST", {}, {"world_id": "neon_harbor", "player_id": "alice", "scar_key": "berth9_seal", "scar_kind": "quest", "payload": {"broken": True}}, db_path=db)
        assert p_code == 200 and p_pay["ok"] is True
        g_a, pa = handle_core_scars("GET", {"world_id": "neon_harbor", "player_id": "alice"}, db_path=db)
        g_b, pb = handle_core_scars("GET", {"world_id": "neon_harbor", "player_id": "bob"}, db_path=db)
        assert g_a == 200 and "berth9_seal" in pa["scars"] and g_b == 200 and "berth9_seal" not in pb["scars"]

        # Test Wave D Studio UX Suite & CereBuild Visual Inspector
        s_db = tdir / "studio_ux.sqlite3"
        gm_c, gm_p = handle_studio_god_mode_patch(
            {"world_id": "sunset_speedway", "owner_id": "test_creator", "patch": {"weather": {"clear": True}}},
            db_path=s_db,
        )
        assert gm_c == 200 and gm_p["ok"] is True and gm_p["within_100ms_sla"] is True, gm_p
        prm_c, prm_p = handle_studio_playtest_prm({"world_id": "sunset_speedway"}, db_path=s_db)
        assert prm_c == 200 and prm_p["ok"] is True and "categories" in prm_p, prm_p
        sq_c, sq_p = handle_studio_sequencer(
            "POST",
            {},
            {"world_id": "sunset_speedway", "timeline_id": "test_tl", "tracks": {"music_cues": [{"layer": "finale", "t_s": 0.0, "duration_s": 4.0}]}},
            db_path=s_db,
        )
        assert sq_c == 200 and sq_p["ok"] is True, sq_p
        fk_c, fk_p = handle_studio_fork({"world_id": "sunset_speedway", "owner_id": "remixer"}, db_path=s_db)
        assert fk_c == 200 and fk_p["ok"] is True, fk_p
        ex_c, ex_p = handle_studio_export({"world_id": "sunset_speedway", "target": "axongfx"}, db_path=s_db, out_dir=tdir / "exp")
        assert ex_c == 200 and ex_p["ok"] is True, ex_p
        ins_c, ins_p = handle_cerebuild_inspector({"world_id": "sunset_speedway", "path": "vehicles/vehicle_sunset_speedway_solaris_gt_07.glb", "role": "hero"})
        assert ins_c == 200 and ins_p["ok"] is True and ins_p["approved"] is True, ins_p

    # New #3 & #4: multiplayer presence, genre gameplay loop, 4-lens critic
    _mp1 = handle_multiplayer_sync({"world_id": "sunset_speedway", "player_id": "p1", "pos": [0.0, 0.0, 0.0], "display_name": "Alice"})
    assert _mp1[0] == 200 and _mp1[1]["peer_count"] == 0
    _mp2 = handle_multiplayer_sync({"world_id": "sunset_speedway", "player_id": "p2", "pos": [5.0, 0.0, 0.0], "display_name": "Bob", "voice_active": True})
    assert _mp2[0] == 200 and _mp2[1]["peer_count"] == 1 and abs(_mp2[1]["peers"][0]["dist_m"] - 5.0) < 0.01
    assert _mp2[1]["peers"][0]["voice_gain"] == round(1.0 - 5.0 / 24.0, 3)
    _race = handle_gameplay_loop_tick({"world_id": "sunset_speedway", "player_id": "p1", "action": "start"})
    assert _race[0] == 200 and _race[1]["mode"] == "ai_pace_race"
    _race2 = handle_gameplay_loop_tick({"world_id": "sunset_speedway", "player_id": "p1", "action": "tick", "speed_mps": 45.0, "dt": 0.5})
    assert _race2[0] == 200 and _race2[1]["state"]["progress_m"] > 0.0
    _duel = handle_gameplay_loop_tick({"world_id": "aethergate_frontier", "player_id": "p1", "action": "start"})
    assert _duel[0] == 200 and _duel[1]["mode"] == "telegraphed_boss_duel" and _duel[1]["state"]["telegraph_active"] is True
    _parry = handle_gameplay_loop_tick({"world_id": "aethergate_frontier", "player_id": "p1", "action": "parry"})
    assert _parry[0] == 200 and _parry[1]["state"]["boss_hp"] < 1000 and _parry[1]["juice_cue"]["hit_stop_ms"] == 66
    _crit = handle_studio_run_4lens_critic({"world_id": "aethergate_frontier", "live": False})
    assert _crit[0] == 200 and _crit[1]["ok"] and _crit[1]["overall_score"] > 50.0 and len(_crit[1]["scores"]) == 4
    return {
        "schema": SCHEMA,
        "ok": True,
        "axongfx_edge_corr": r_pay["edge_corr"],
        "axongfx_guard": r_pay["guard_verdict"],
        "eqs_covered": t_pay["eqs_best"]["covered"],
        "hot_reload_ms": h_pay["elapsed_ms"],
        "personal_scars_isolated": True,
        "multiplayer_peer_sync": True,
        "gameplay_loop_boss_parry_hp": _parry[1]["state"]["boss_hp"],
        "studio_4lens_score": _crit[1]["overall_score"],
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="CereWorld Live Engine HTTP API (AxonGFX + Sensory v4 + CereCore)")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        res = run_self_test()
        print(json.dumps(res, indent=2))
        return 0 if res.get("ok") else 1
    print(json.dumps({"schema": SCHEMA, "usage": "--self-test"}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
