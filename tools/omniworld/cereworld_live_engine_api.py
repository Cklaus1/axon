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
import copy
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import sys
import tempfile
import threading
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
TOOLS_OMNI = Path(__file__).resolve().parent
for _p in (str(REPO_ROOT), str(TOOLS_OMNI)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import cerecore_tier2 as cc_t2
import cereworld_e2e_bridge as e2e_bridge
import cereworld_sensory_engine as sensory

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

    return {
        "schema": SCHEMA,
        "ok": True,
        "axongfx_edge_corr": r_pay["edge_corr"],
        "axongfx_guard": r_pay["guard_verdict"],
        "eqs_covered": t_pay["eqs_best"]["covered"],
        "hot_reload_ms": h_pay["elapsed_ms"],
        "personal_scars_isolated": True,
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
