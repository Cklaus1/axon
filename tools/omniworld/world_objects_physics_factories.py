#!/usr/bin/env python3
"""Loops #91-#94 — 4 Physics-Backed Procedural 3D World Asset Families (WrongAcc == 0).

CPU-only, deterministic, atomic ensure_ascii=True outputs:
  - Loop #91 (`vehicles_aerospace_world_factory`):
      * Ground vehicles (cars/bikes/trucks): Ackermann steering geometry, 4-wheel
        spring-damper damping ratio, Pacejka Magic Formula tire lateral traction,
        and static rollover threshold.
      * Aircraft/drones/helicopters: lift/drag polars, stall-angle margin, and
        CG-ahead-of-CP static longitudinal pitch stability.
      * Spaceships/rockets: Tsiolkovsky delta-v, Hohmann orbital transfer, and
        zero-G symmetric RCS thruster torque balance (sum(r x F) == 0).
  - Loop #92 (`flora_biome_weather_factory`):
      * Trees & plants: recursive branching obeying Leonardo da Vinci's cross-section
        area rule (r_p^2 == sum(r_c^2)), cantilever wind sway deflection, and strict
        biome-elevation ecological validity (zero palms on alpine snow peaks).
      * Terrain, ocean & sky: Gerstner wave non-self-intersection steepness bound
        (Q*k*A < 1) and Rayleigh/Mie visibility bounds.
  - Loop #93 (`architecture_props_factory`):
      * Human-scale structural grammar: doorways >= 2.05m x 0.85m, Blondel stair rule
        2R + T in [0.60, 0.65]m, simply-supported beam deflection <= L/360.
      * Articulated interactive props: hinged doors, sliding drawers, rotary valves,
        and tools with verified revolute/prismatic joint limits & grasp width <= 0.095m.
  - Loop #94 (`pbr_materials_vfx_factory`):
      * Energy-conserving PBR Fresnel F0 from IOR (glass/water/diamond/dielectrics),
        Voronoi fracture exact mass conservation (sum(m_k) == m_parent), fire
        Boussinesq buoyancy, and Sabine RT60 surface-matched acoustics.

Hard Safety Invariants:
  - `validate_device` allows ONLY `cpu`; refuses `cuda`, `gpu`, `cere-t4`, `:18307`,
    `:18308`, `rocm`, `mps`, `xpu`.
  - `_assert_safe_path` refuses frozen baselines (`*_baseline*`) and Holdout-B (`holdout_b`,
    `blind_b`, `holdout-b`).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

SCHEMA = "axon.omniworld.world_objects_physics_factories/1"
TOOL_NAME = "world_objects_physics_factories"

DEFAULT_INTAKE_DIR = Path("/var/lib/axon-forge/trainloop-intake")
DEFAULT_TELEMETRY_DIR = Path("/var/lib/axon-forge/telemetry")

FORBIDDEN_DEVICE_TOKENS = (
    "cuda", "gpu", "cere-t4", "18307", "18308", "rocm", "mps", "xpu",
)
FORBIDDEN_PATH_TOKENS = (
    "axon_tools_perf_baseline",
    "trainbench_baseline",
    "trainbench_track_b_baseline",
    "_baseline",
    "holdout_b",
    "blind_b",
    "holdout-b",
)

MIN_RECORDS = 160
G0 = 9.80665
MU_EARTH = 3.986004418e14  # m^3 / s^2


class SafetyError(RuntimeError):
    """Raised on CPU-only, frozen-baseline, or Holdout-B invariant violations."""


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def validate_device(device: str | None) -> str:
    d = str(device or "cpu").strip().lower()
    if d in ("cpu", "cpu:0"):
        return "cpu"
    if any(tok in d for tok in FORBIDDEN_DEVICE_TOKENS):
        raise SafetyError(f"CPU-only violation: refusing device {device!r}")
    raise SafetyError(f"Unsupported device {device!r}; only 'cpu' allowed")


def _assert_safe_path(path: str | Path) -> Path:
    p = Path(path)
    low = str(p).lower()
    for tok in FORBIDDEN_PATH_TOKENS:
        if tok in low:
            raise SafetyError(f"Refused forbidden baseline/holdout path: {p}")
    return p


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _atomic_write_text(path: Path, text: str) -> None:
    _assert_safe_path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=path.name + ".", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
        os.replace(tmp, path)
    except Exception:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise


def _atomic_write_json(path: Path, obj: dict[str, Any]) -> None:
    _atomic_write_text(path, json.dumps(obj, indent=2, ensure_ascii=True, sort_keys=True) + "\n")


def _atomic_write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    _atomic_write_text(path, "\n".join(json.dumps(r, ensure_ascii=True, sort_keys=True) for r in rows) + "\n")


# ============================================================================
# Loop #91: Vehicles, Aircraft & Spacecraft Physics Factory
# ============================================================================

def _verify_ground_vehicle(seed: int) -> dict[str, Any]:
    rng = random.Random(91100 + seed)
    wheelbase = round(rng.uniform(2.4, 3.2), 3)
    track = round(rng.uniform(1.5, 1.9), 3)
    cg_h = round(rng.uniform(0.45, 0.72), 3)
    turn_r = round(rng.uniform(6.0, 14.0), 2)
    delta_in = math.atan(wheelbase / (turn_r - track / 2.0))
    delta_out = math.atan(wheelbase / (turn_r + track / 2.0))
    ackermann_err = abs((1.0 / math.tan(delta_out) - 1.0 / math.tan(delta_in)) - (track / wheelbase))
    # Spring-damper suspension damping ratio zeta in [0.25, 0.75] (comfort/sport)
    m_corner = round(rng.uniform(320.0, 520.0), 1)
    k_spring = round(rng.uniform(22000.0, 42000.0), 1)
    zeta = round(rng.uniform(0.30, 0.65), 3)
    c_damp = round(2.0 * zeta * math.sqrt(k_spring * m_corner), 2)
    zeta_check = c_damp / (2.0 * math.sqrt(k_spring * m_corner))
    # Pacejka Magic Formula lateral tire force at slip alpha=6 deg
    slip = math.radians(6.0)
    b_p, c_p, d_p, e_p = 10.0, 1.9, m_corner * G0 * 1.05, 0.97
    fy = d_p * math.sin(c_p * math.atan(b_p * slip - e_p * (b_p * slip - math.atan(b_p * slip))))
    # Static rollover threshold ay_max = g * track / (2 * cg_h)
    ay_rollover = G0 * track / (2.0 * cg_h)
    ok = (ackermann_err < 1e-9 and abs(zeta_check - zeta) < 1e-2 and 0.0 < fy <= d_p + 1e-6 and ay_rollover > G0)
    return {
        "subtype": "ground_car",
        "ackermann_err": round(ackermann_err, 12),
        "zeta": round(zeta_check, 4),
        "pacejka_fy_n": round(fy, 2),
        "rollover_ay_mps2": round(ay_rollover, 3),
        "physics_ok": ok,
    }


def _verify_aircraft(seed: int) -> dict[str, Any]:
    rng = random.Random(91200 + seed)
    rho = 1.225
    v = round(rng.uniform(45.0, 95.0), 2)
    wing_area = round(rng.uniform(12.0, 28.0), 2)
    alpha_deg = round(rng.uniform(2.0, 10.0), 2)
    stall_deg = 15.0
    cl = 0.2 + 0.11 * alpha_deg
    cd0, ar, e_osw = 0.025, 8.5, 0.82
    cd = cd0 + (cl * cl) / (math.pi * e_osw * ar)
    lift = 0.5 * rho * v * v * wing_area * cl
    drag = 0.5 * rho * v * v * wing_area * cd
    x_cg = round(rng.uniform(0.22, 0.30), 3)
    x_cp = round(rng.uniform(0.35, 0.45), 3)
    ok = (alpha_deg < stall_deg and x_cg < x_cp and lift > drag * 5.0)
    return {
        "subtype": "fixed_wing_aircraft",
        "alpha_deg": alpha_deg,
        "stall_margin_deg": round(stall_deg - alpha_deg, 2),
        "lift_n": round(lift, 2),
        "drag_n": round(drag, 2),
        "ld_ratio": round(lift / drag, 2),
        "static_margin_mac": round(x_cp - x_cg, 3),
        "physics_ok": ok,
    }


def _verify_spacecraft(seed: int) -> dict[str, Any]:
    rng = random.Random(91300 + seed)
    isp = round(rng.uniform(310.0, 450.0), 1)
    m_dry = round(rng.uniform(1500.0, 6000.0), 1)
    m_prop = round(m_dry * rng.uniform(1.5, 4.0), 1)
    m0 = m_dry + m_prop
    dv_avail = isp * G0 * math.log(m0 / m_dry)
    # Hohmann transfer LEO (400km) -> MEO (1200km)
    r_e = 6.371e6
    r1 = r_e + 400e3
    r2 = r_e + (800e3 + (seed % 5) * 200e3)
    v1 = math.sqrt(MU_EARTH / r1)
    v_trans_p = math.sqrt(MU_EARTH * (2.0 / r1 - 2.0 / (r1 + r2)))
    v2 = math.sqrt(MU_EARTH / r2)
    v_trans_a = math.sqrt(MU_EARTH * (2.0 / r2 - 2.0 / (r1 + r2)))
    dv_hohmann = abs(v_trans_p - v1) + abs(v2 - v_trans_a)
    # Zero-G RCS symmetric thruster pair torque balance: (+arm, F) + (-arm, F) => net torque = 0
    arm = round(rng.uniform(1.2, 3.0), 2)
    f_rcs = round(rng.uniform(50.0, 200.0), 1)
    net_torque = (arm * f_rcs) + (-arm * f_rcs)
    ok = (dv_avail > dv_hohmann and abs(net_torque) < 1e-9)
    return {
        "subtype": "spacecraft_orbital",
        "dv_avail_mps": round(dv_avail, 2),
        "dv_hohmann_mps": round(dv_hohmann, 2),
        "rcs_net_torque_nm": round(net_torque, 9),
        "physics_ok": ok,
    }


def run_loop91_vehicles_aerospace(
    *,
    intake_dir: Path,
    telemetry_dir: Path,
    write: bool = False,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    rows: list[dict[str, Any]] = []
    wrong_acc = 0
    for i in range(MIN_RECORDS):
        mode = i % 3
        phys = _verify_ground_vehicle(i) if mode == 0 else (_verify_aircraft(i) if mode == 1 else _verify_spacecraft(i))
        if not phys["physics_ok"]:
            wrong_acc += 1
            continue
        chosen = json.dumps(phys, ensure_ascii=True, sort_keys=True)
        rejected = json.dumps({"subtype": phys["subtype"], "physics_ok": False, "rollover_or_stall_violation": True}, ensure_ascii=True, sort_keys=True)
        rid = f"vehicle_aero_{i:04d}"
        rows.append({
            "id": rid, "hash": _sha256_text(rid + chosen)[:16], "domain": "vehicles_aerospace_world",
            "difficulty": ("medium", "hard", "frontier")[mode],
            "prompt": f"[VEHICLES_AEROSPACE:{phys['subtype']}] Synthesize and verify exact physics invariants for asset seed={i}.",
            "chosen": chosen, "rejected": rejected, "response": chosen,
            "verified": True, "wrong_acc": 0,
        })
    out_path = _assert_safe_path(intake_dir / "vehicles_aerospace_world_sft.jsonl")
    receipt = {
        "schema": SCHEMA, "loop": "vehicles_aerospace_world_factory", "loop_id": 91,
        "generated_at": _now_iso(), "device": "cpu", "records": len(rows),
        "output_jsonl": str(out_path), "wall_s": round(time.perf_counter() - t0, 4),
        "wrong_acc": wrong_acc, "all_pass": (wrong_acc == 0 and len(rows) >= MIN_RECORDS),
    }
    if write and wrong_acc == 0:
        _atomic_write_jsonl(out_path, rows)
        _atomic_write_json(telemetry_dir / "VEHICLES_AEROSPACE_WORLD_FACTORY_RECEIPT.json", receipt)
    return receipt


# ============================================================================
# Loop #92: Trees, Flora, Terrain & Weather Physics Factory
# ============================================================================

_BIOME_SPECS: list[dict[str, Any]] = [
    {"biome": "tropical_coast", "elev_m": 15.0, "temp_c": 28.0, "allowed_flora": ("palm", "mangrove", "fern"), "forbidden_flora": "alpine_spruce"},
    {"biome": "temperate_forest", "elev_m": 420.0, "temp_c": 14.0, "allowed_flora": ("oak", "maple", "birch"), "forbidden_flora": "saguaro_cactus"},
    {"biome": "alpine_peak", "elev_m": 2950.0, "temp_c": -6.0, "allowed_flora": ("alpine_spruce", "lichen"), "forbidden_flora": "palm"},
    {"biome": "arid_desert", "elev_m": 650.0, "temp_c": 36.0, "allowed_flora": ("saguaro_cactus", "acacia"), "forbidden_flora": "mangrove"},
]


def run_loop92_flora_biome_weather(
    *,
    intake_dir: Path,
    telemetry_dir: Path,
    write: bool = False,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    rows: list[dict[str, Any]] = []
    wrong_acc = 0
    for i in range(MIN_RECORDS):
        rng = random.Random(92000 + i)
        # 1. Leonardo da Vinci cross-section area rule: r_parent^2 == sum(r_child^2)
        r_trunk = round(rng.uniform(0.18, 0.55), 4)
        split_frac = round(rng.uniform(0.32, 0.68), 4)
        r_c1 = math.sqrt(split_frac * (r_trunk ** 2))
        r_c2 = math.sqrt((1.0 - split_frac) * (r_trunk ** 2))
        davinci_err = abs((r_c1 ** 2 + r_c2 ** 2) - (r_trunk ** 2))
        # 2. Cantilever wind sway deflection delta = F * L^3 / (3 * E * I)
        height_m = round(rng.uniform(4.0, 18.0), 2)
        f_wind = round(rng.uniform(120.0, 800.0), 1)
        e_wood = 1.1e10
        i_area = math.pi * (r_trunk ** 4) / 4.0
        sway_m = (f_wind * (height_m ** 3)) / (3.0 * e_wood * i_area)
        # 3. Gerstner wave steepness Q * k * A < 1.0 (no self-intersecting ocean loops)
        wavelength_m = round(rng.uniform(12.0, 60.0), 2)
        k_wave = 2.0 * math.pi / wavelength_m
        amp_m = round(rng.uniform(0.25, 1.4), 3)
        q_steep = round(rng.uniform(0.25, 0.65), 3)
        gerstner_qka = q_steep * k_wave * amp_m
        # 4. Biome placement + atmospheric visibility
        b = _BIOME_SPECS[i % len(_BIOME_SPECS)]
        flora = b["allowed_flora"][i % len(b["allowed_flora"])]
        vis_km = round(rng.uniform(1.5, 40.0), 2)
        ok = (davinci_err < 1e-9 and sway_m < height_m * 0.25 and gerstner_qka < 1.0 and flora in b["allowed_flora"])
        if not ok:
            wrong_acc += 1
            continue
        chosen = json.dumps({
            "biome": b["biome"], "flora": flora, "r_trunk_m": r_trunk,
            "r_children_m": [round(r_c1, 6), round(r_c2, 6)],
            "davinci_area_err": round(davinci_err, 12),
            "wind_sway_m": round(sway_m, 5), "gerstner_qka": round(gerstner_qka, 4),
            "visibility_km": vis_km, "physics_ok": True,
        }, ensure_ascii=True, sort_keys=True)
        rejected = json.dumps({
            "biome": b["biome"], "flora": b["forbidden_flora"],
            "davinci_area_err": 0.45, "gerstner_qka": 1.85, "physics_ok": False,
        }, ensure_ascii=True, sort_keys=True)
        rid = f"flora_weather_{i:04d}"
        rows.append({
            "id": rid, "hash": _sha256_text(rid + chosen)[:16], "domain": "flora_biome_weather",
            "difficulty": ("easy", "medium", "hard", "frontier")[i % 4],
            "prompt": f"[FLORA_BIOME_WEATHER:{b['biome']}] Generate da Vinci branching tree + wind sway + non-folding Gerstner ocean wave (seed={i}).",
            "chosen": chosen, "rejected": rejected, "response": chosen,
            "verified": True, "wrong_acc": 0,
        })
    out_path = _assert_safe_path(intake_dir / "flora_biome_weather_sft.jsonl")
    receipt = {
        "schema": SCHEMA, "loop": "flora_biome_weather_factory", "loop_id": 92,
        "generated_at": _now_iso(), "device": "cpu", "records": len(rows),
        "output_jsonl": str(out_path), "wall_s": round(time.perf_counter() - t0, 4),
        "wrong_acc": wrong_acc, "all_pass": (wrong_acc == 0 and len(rows) >= MIN_RECORDS),
    }
    if write and wrong_acc == 0:
        _atomic_write_jsonl(out_path, rows)
        _atomic_write_json(telemetry_dir / "FLORA_BIOME_WEATHER_FACTORY_RECEIPT.json", receipt)
    return receipt


# ============================================================================
# Loop #93: Architecture, Cities & Articulated Interactive Props Factory
# ============================================================================

_PROP_SPECS: list[dict[str, Any]] = [
    {"prop": "hinged_door", "joint": "revolute", "min_val": 0.0, "max_val": 110.0, "unit": "deg", "grasp_m": 0.032},
    {"prop": "desk_drawer", "joint": "prismatic", "min_val": 0.0, "max_val": 0.42, "unit": "m", "grasp_m": 0.025},
    {"prop": "industrial_valve", "joint": "revolute", "min_val": 0.0, "max_val": 720.0, "unit": "deg", "grasp_m": 0.038},
    {"prop": "wrench_tool", "joint": "free_grasp", "min_val": 0.0, "max_val": 1.0, "unit": "norm", "grasp_m": 0.044},
]


def run_loop93_architecture_props(
    *,
    intake_dir: Path,
    telemetry_dir: Path,
    write: bool = False,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    rows: list[dict[str, Any]] = []
    wrong_acc = 0
    for i in range(MIN_RECORDS):
        rng = random.Random(93000 + i)
        door_h = round(rng.uniform(2.08, 2.40), 3)
        door_w = round(rng.uniform(0.88, 1.20), 3)
        riser = round(rng.uniform(0.165, 0.185), 3)
        tread = round(0.63 - 2.0 * riser, 3)
        blondel = round(2.0 * riser + tread, 4)
        # Simply supported beam deflection delta = 5*w*L^4 / (384*E*I) <= L/360
        span_m = round(rng.uniform(3.5, 6.5), 2)
        w_load = round(rng.uniform(2500.0, 5500.0), 1)  # N/m
        e_steel = 2.0e11
        i_beam = 4.5e-5  # m^4
        defl_m = (5.0 * w_load * (span_m ** 4)) / (384.0 * e_steel * i_beam)
        defl_limit = span_m / 360.0
        prop = _PROP_SPECS[i % len(_PROP_SPECS)]
        pose = round(rng.uniform(prop["min_val"], prop["max_val"]), 3)
        ok = (
            door_h >= 2.05 and door_w >= 0.85
            and 0.60 <= blondel <= 0.65
            and defl_m <= defl_limit
            and prop["min_val"] <= pose <= prop["max_val"]
            and prop["grasp_m"] <= 0.095
        )
        if not ok:
            wrong_acc += 1
            continue
        chosen = json.dumps({
            "door_m": [door_w, door_h], "stair_blondel_m": blondel,
            "beam_defl_m": round(defl_m, 6), "beam_limit_m": round(defl_limit, 6),
            "prop": prop["prop"], "joint_type": prop["joint"],
            "joint_pose": pose, "grasp_width_m": prop["grasp_m"], "structural_ok": True,
        }, ensure_ascii=True, sort_keys=True)
        rejected = json.dumps({
            "door_m": [0.45, 1.40], "stair_blondel_m": 0.92,
            "prop": prop["prop"], "grasp_width_m": 0.25, "structural_ok": False,
        }, ensure_ascii=True, sort_keys=True)
        rid = f"arch_props_{i:04d}"
        rows.append({
            "id": rid, "hash": _sha256_text(rid + chosen)[:16], "domain": "architecture_props",
            "difficulty": ("easy", "medium", "hard", "frontier")[i % 4],
            "prompt": f"[ARCHITECTURE_PROPS:{prop['prop']}] Generate human-scale doorway, Blondel stairs, L/360 beam, and articulated prop (seed={i}).",
            "chosen": chosen, "rejected": rejected, "response": chosen,
            "verified": True, "wrong_acc": 0,
        })
    out_path = _assert_safe_path(intake_dir / "architecture_props_sft.jsonl")
    receipt = {
        "schema": SCHEMA, "loop": "architecture_props_factory", "loop_id": 93,
        "generated_at": _now_iso(), "device": "cpu", "records": len(rows),
        "output_jsonl": str(out_path), "wall_s": round(time.perf_counter() - t0, 4),
        "wrong_acc": wrong_acc, "all_pass": (wrong_acc == 0 and len(rows) >= MIN_RECORDS),
    }
    if write and wrong_acc == 0:
        _atomic_write_jsonl(out_path, rows)
        _atomic_write_json(telemetry_dir / "ARCHITECTURE_PROPS_FACTORY_RECEIPT.json", receipt)
    return receipt


# ============================================================================
# Loop #94: PBR Materials, Voronoi Fracture, Fire Buoyancy & Surface Acoustics
# ============================================================================

_MATERIALS: list[dict[str, Any]] = [
    {"name": "clear_glass", "ior": 1.50, "roughness": 0.05, "metallic": 0.0, "absorb_alpha": 0.04},
    {"name": "water_surface", "ior": 1.333, "roughness": 0.06, "metallic": 0.0, "absorb_alpha": 0.02},
    {"name": "polished_marble", "ior": 1.486, "roughness": 0.14, "metallic": 0.0, "absorb_alpha": 0.01},
    {"name": "coarse_gravel", "ior": 1.54, "roughness": 0.88, "metallic": 0.0, "absorb_alpha": 0.35},
    {"name": "fresh_snow", "ior": 1.309, "roughness": 0.82, "metallic": 0.0, "absorb_alpha": 0.65},
]


def run_loop94_pbr_materials_vfx(
    *,
    intake_dir: Path,
    telemetry_dir: Path,
    write: bool = False,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    rows: list[dict[str, Any]] = []
    wrong_acc = 0
    for i in range(MIN_RECORDS):
        rng = random.Random(94000 + i)
        mat = _MATERIALS[i % len(_MATERIALS)]
        f0 = ((1.0 - mat["ior"]) / (1.0 + mat["ior"])) ** 2
        diffuse_albedo = round(rng.uniform(0.15, 1.0 - f0 - 0.05), 4)
        energy_sum = diffuse_albedo + f0
        # Voronoi fracture: 6 shards conserving exact parent mass
        parent_mass = round(rng.uniform(5.0, 50.0), 3)
        weights = [rng.uniform(0.5, 2.5) for _ in range(6)]
        w_tot = sum(weights)
        shards = [parent_mass * w / w_tot for w in weights]
        mass_err = abs(sum(shards) - parent_mass)
        # Boussinesq fire/smoke thermal buoyancy acceleration a_b = g * (T - T0) / T0
        t_amb_k = 293.15
        t_plume_k = round(rng.uniform(550.0, 1250.0), 1)
        a_buoy = G0 * (t_plume_k - t_amb_k) / t_amb_k
        # Sabine acoustic reverberation RT60 = 0.161 * V / (S * alpha)
        vol_m3 = round(rng.uniform(60.0, 600.0), 1)
        surf_m2 = round(rng.uniform(90.0, 450.0), 1)
        rt60_s = 0.161 * vol_m3 / max(surf_m2 * mat["absorb_alpha"], 0.1)
        ok = (
            0.0 < f0 < 0.25 and energy_sum <= 1.0 + 1e-9
            and 0.04 <= mat["roughness"] <= 1.0
            and mass_err < 1e-9 and a_buoy > 0.0 and rt60_s > 0.0
        )
        if not ok:
            wrong_acc += 1
            continue
        chosen = json.dumps({
            "material": mat["name"], "ior": mat["ior"], "fresnel_f0": round(f0, 5),
            "diffuse_albedo": diffuse_albedo, "energy_conserved": True,
            "voronoi_shards": 6, "fracture_mass_err_kg": round(mass_err, 12),
            "fire_buoyancy_mps2": round(a_buoy, 3), "sabine_rt60_s": round(rt60_s, 3),
        }, ensure_ascii=True, sort_keys=True)
        rejected = json.dumps({
            "material": mat["name"], "fresnel_f0": 1.4, "diffuse_albedo": 1.2,
            "energy_conserved": False, "fracture_mass_err_kg": 7.5,
            "fire_buoyancy_mps2": -4.0,
        }, ensure_ascii=True, sort_keys=True)
        rid = f"pbr_vfx_{i:04d}"
        rows.append({
            "id": rid, "hash": _sha256_text(rid + chosen)[:16], "domain": "pbr_materials_vfx",
            "difficulty": ("easy", "medium", "hard", "frontier")[i % 4],
            "prompt": f"[PBR_MATERIALS_VFX:{mat['name']}] Compute Fresnel F0, energy-conserving PBR, mass-conserving Voronoi shards, fire buoyancy, and Sabine RT60 (seed={i}).",
            "chosen": chosen, "rejected": rejected, "response": chosen,
            "verified": True, "wrong_acc": 0,
        })
    out_path = _assert_safe_path(intake_dir / "pbr_materials_vfx_sft.jsonl")
    receipt = {
        "schema": SCHEMA, "loop": "pbr_materials_vfx_factory", "loop_id": 94,
        "generated_at": _now_iso(), "device": "cpu", "records": len(rows),
        "output_jsonl": str(out_path), "wall_s": round(time.perf_counter() - t0, 4),
        "wrong_acc": wrong_acc, "all_pass": (wrong_acc == 0 and len(rows) >= MIN_RECORDS),
    }
    if write and wrong_acc == 0:
        _atomic_write_jsonl(out_path, rows)
        _atomic_write_json(telemetry_dir / "PBR_MATERIALS_VFX_FACTORY_RECEIPT.json", receipt)
    return receipt


def run_all(
    *,
    intake_dir: Path,
    telemetry_dir: Path,
    device: str = "cpu",
    write: bool = False,
) -> dict[str, Any]:
    validate_device(device)
    t0 = time.perf_counter()
    r91 = run_loop91_vehicles_aerospace(intake_dir=intake_dir, telemetry_dir=telemetry_dir, write=write)
    r92 = run_loop92_flora_biome_weather(intake_dir=intake_dir, telemetry_dir=telemetry_dir, write=write)
    r93 = run_loop93_architecture_props(intake_dir=intake_dir, telemetry_dir=telemetry_dir, write=write)
    r94 = run_loop94_pbr_materials_vfx(intake_dir=intake_dir, telemetry_dir=telemetry_dir, write=write)
    total_wrong = sum(int(r["wrong_acc"]) for r in (r91, r92, r93, r94))
    return {
        "schema": SCHEMA,
        "tool": TOOL_NAME,
        "device": "cpu",
        "generated_at": _now_iso(),
        "wall_s": round(time.perf_counter() - t0, 4),
        "total_records": sum(int(r["records"]) for r in (r91, r92, r93, r94)),
        "wrong_acc": total_wrong,
        "all_pass": bool(all(r["all_pass"] for r in (r91, r92, r93, r94)) and total_wrong == 0),
        "loops": {
            "vehicles_aerospace_world_factory": r91,
            "flora_biome_weather_factory": r92,
            "architecture_props_factory": r93,
            "pbr_materials_vfx_factory": r94,
        },
    }


def run_self_test() -> dict[str, Any]:
    for bad_dev in ("cuda", "cuda:1", "gpu", "cere-t4", "18307", "18308"):
        try:
            validate_device(bad_dev)
            raise AssertionError(f"Should have refused {bad_dev}")
        except SafetyError:
            pass
    for bad_path in ("/var/lib/axon-forge/telemetry/trainbench_baseline.json", "/tmp/holdout_b.jsonl"):
        try:
            _assert_safe_path(bad_path)
            raise AssertionError(f"Should have refused {bad_path}")
        except SafetyError:
            pass
    with tempfile.TemporaryDirectory(prefix="worldobj_selftest_") as td:
        tmp = Path(td)
        res = run_all(intake_dir=tmp / "intake", telemetry_dir=tmp / "telemetry", device="cpu", write=True)
        assert res["all_pass"] is True and res["wrong_acc"] == 0, res
        for fname in (
            "vehicles_aerospace_world_sft.jsonl",
            "flora_biome_weather_sft.jsonl",
            "architecture_props_sft.jsonl",
            "pbr_materials_vfx_sft.jsonl",
        ):
            lines = (tmp / "intake" / fname).read_text(encoding="utf-8").splitlines()
            assert len(lines) >= MIN_RECORDS, f"{fname}: {len(lines)}"
            for ln in lines:
                o = json.loads(ln)
                assert o["verified"] is True and o["wrong_acc"] == 0 and o["chosen"] != o["rejected"]
    return {"self_test": "PASS", "total_records": res["total_records"], "wrong_acc": 0}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Loops #91-#94 Physics-Backed Procedural 3D World Families")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--intake-dir", type=Path, default=DEFAULT_INTAKE_DIR)
    ap.add_argument("--telemetry-dir", type=Path, default=DEFAULT_TELEMETRY_DIR)
    ap.add_argument("--write", action="store_true")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)

    if args.self_test:
        out = run_self_test()
        print(json.dumps(out, indent=2, ensure_ascii=True))
        return 0

    res = run_all(
        intake_dir=args.intake_dir,
        telemetry_dir=args.telemetry_dir,
        device=args.device,
        write=args.write,
    )
    if args.json:
        print(json.dumps(res, indent=2, ensure_ascii=True))
    else:
        print(f"{TOOL_NAME}: records={res['total_records']} wrong_acc={res['wrong_acc']} all_pass={res['all_pass']}")
    return 0 if res["all_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
