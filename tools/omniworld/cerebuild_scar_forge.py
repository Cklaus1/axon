#!/usr/bin/env python3
"""CereBuild Interactive Prop-Pair & Personal-Scar Mutation Forge (`cerebuild_scar_forge.py`).

Compiles all 24 visible before/after 3D `.glb` prop pairs (3 personal scars × 8 worlds)
plus crisp engraved plaque textures (`.png`) and exact collision AABB bounds so narrative
choices in `cereworld_personal_scars.sqlite3` physically transform the live 3D scene
(e.g., Sealed vs. Open Notch-3 Sluice Gate, `01:18.38 #11 Record Pylon`, Copper Faraday
Mullions, `9x9 Slate Go Rank Tally Stand`, Vault Seal Stamp Brass Plaque, Cloud Bell
Belfry Soundboard Seal).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont

try:
    from cerebuild_foliage_forge import write_multi_material_glb
except ImportError:  # pragma: no cover
    from tools.omniworld.cerebuild_foliage_forge import write_multi_material_glb  # type: ignore

SCHEMA = "cerebuild.scar_forge/1"


WORLD_SCAR_SPECS: dict[str, list[dict[str, Any]]] = {
    "aethergate_frontier": [
        {
            "scar_id": "notch3_sluice_gate",
            "title": "Notch-3 Aqueduct Sluice Gate",
            "anchor": [14.0, 0.0, -18.0],
            "before_label": "SLUICE NOTCH-3 SEALED",
            "after_label": "OPEN CHARTER · NOTCH-3",
            "archetype": "sluice_gate",
            "before_color": [0.42, 0.34, 0.28, 1.0],
            "after_color": [0.76, 0.60, 0.28, 1.0],
            "act_gate": "act_3",
        },
        {
            "scar_id": "guild_open_charter_plaque",
            "title": "Guildhouse Open Charter Plaque",
            "anchor": [-6.5, 1.6, -12.0],
            "before_label": "TOLL CHARTER LOCKED",
            "after_label": "OPEN CHARTER · SEALED",
            "archetype": "plaque_monolith",
            "before_color": [0.36, 0.36, 0.38, 1.0],
            "after_color": [0.82, 0.66, 0.26, 1.0],
            "act_gate": "act_3",
        },
        {
            "scar_id": "watchtower_signal_brazier",
            "title": "Alpine Ridge Signal Brazier",
            "anchor": [28.0, 6.2, -42.0],
            "before_label": "COLD WATCH BRAZIER",
            "after_label": "ALLIED BEACON LIT",
            "archetype": "brazier_stand",
            "before_color": [0.28, 0.28, 0.30, 1.0],
            "after_color": [0.96, 0.56, 0.16, 1.0],
            "act_gate": "act_2",
        },
    ],
    "neon_harbor": [
        {
            "scar_id": "berth4_manifest_terminal",
            "title": "Berth 4 Customs Manifest Terminal",
            "anchor": [9.5, 0.0, -14.0],
            "before_label": "BERTH-4 LOCKED · CIPHER",
            "after_label": "BERTH-4 PUBLIC LEDGER",
            "archetype": "kiosk_terminal",
            "before_color": [0.22, 0.26, 0.32, 1.0],
            "after_color": [0.16, 0.86, 0.92, 1.0],
            "act_gate": "act_2",
        },
        {
            "scar_id": "echo9_rooftop_relay",
            "title": "Echo-9 Rooftop Broadcast Dish",
            "anchor": [-18.0, 14.0, -26.0],
            "before_label": "RELAY JAMMED",
            "after_label": "ECHO-9 LIVE STREAM",
            "archetype": "relay_pylon",
            "before_color": [0.30, 0.32, 0.36, 1.0],
            "after_color": [0.94, 0.34, 0.62, 1.0],
            "act_gate": "act_3",
        },
        {
            "scar_id": "rain_market_tribute_lanterns",
            "title": "Rain Market Union Lantern Arch",
            "anchor": [2.0, 3.8, -8.0],
            "before_label": "CURFEW DARK ARCH",
            "after_label": "HARBOR UNION ARCH",
            "archetype": "lantern_arch",
            "before_color": [0.25, 0.27, 0.30, 1.0],
            "after_color": [0.98, 0.68, 0.22, 1.0],
            "act_gate": "act_3",
        },
    ],
    "sunken_catacombs": [
        {
            "scar_id": "vault_seal_brass_plaque",
            "title": "Vault Seal Stamp Brass Plaque",
            "anchor": [0.0, 1.4, -15.0],
            "before_label": "SEAL UNBROKEN · CISTERN",
            "after_label": "VAULT SEAL STAMPED",
            "archetype": "plaque_monolith",
            "before_color": [0.32, 0.34, 0.32, 1.0],
            "after_color": [0.80, 0.62, 0.24, 1.0],
            "act_gate": "act_3",
        },
        {
            "scar_id": "cistern_floodgate_wheel",
            "title": "Sunken Cistern Bronze Floodwheel",
            "anchor": [-11.0, 0.0, -22.0],
            "before_label": "FLOODGATE SEIZED",
            "after_label": "CANAL DRAINED · PASSAGE",
            "archetype": "sluice_gate",
            "before_color": [0.30, 0.35, 0.30, 1.0],
            "after_color": [0.72, 0.56, 0.28, 1.0],
            "act_gate": "act_2",
        },
        {
            "scar_id": "abyssal_bell_brazier_ring",
            "title": "Abyssal Bell Thermal Brazier Ring",
            "anchor": [6.5, 0.0, -30.0],
            "before_label": "UNLIT CRYPT RING",
            "after_label": "SANCTUM BRAZIERS LIT",
            "archetype": "brazier_stand",
            "before_color": [0.24, 0.26, 0.28, 1.0],
            "after_color": [0.96, 0.48, 0.14, 1.0],
            "act_gate": "act_3",
        },
    ],
    "founders_campus": [
        {
            "scar_id": "glass_lab_copper_mullions",
            "title": "Glass Lab Copper Faraday Mullions",
            "anchor": [16.0, 0.0, -20.0],
            "before_label": "STANDARD GLASS MULLIONS",
            "after_label": "COPPER FARADAY MULLIONS",
            "archetype": "faraday_frame",
            "before_color": [0.68, 0.72, 0.76, 1.0],
            "after_color": [0.80, 0.46, 0.26, 1.0],
            "act_gate": "act_2",
        },
        {
            "scar_id": "skybridge_benchmark_plaque",
            "title": "Skybridge Open Benchmark Plaque",
            "anchor": [-10.0, 4.2, -16.0],
            "before_label": "PROPRIETARY BENCHMARK",
            "after_label": "VERIFIED OPEN WEIGHTS",
            "archetype": "plaque_monolith",
            "before_color": [0.46, 0.48, 0.52, 1.0],
            "after_color": [0.22, 0.76, 0.54, 1.0],
            "act_gate": "act_3",
        },
        {
            "scar_id": "quad_demo_stage_totem",
            "title": "Quad Demo Day Telemetry Totem",
            "anchor": [0.0, 0.0, -10.0],
            "before_label": "SLIDE DECK DEMO",
            "after_label": "LIVE HARDWARE KERNEL",
            "archetype": "kiosk_terminal",
            "before_color": [0.42, 0.44, 0.48, 1.0],
            "after_color": [0.18, 0.64, 0.96, 1.0],
            "act_gate": "act_3",
        },
    ],
    "sunset_speedway": [
        {
            "scar_id": "record_pylon_011838_11",
            "title": "01:18.38 #11 Track Record Pylon",
            "anchor": [12.5, 0.0, -24.0],
            "before_label": "RECORD 01:19.80 #04",
            "after_label": "01:18.38 #11 RECORD",
            "archetype": "relay_pylon",
            "before_color": [0.36, 0.38, 0.42, 1.0],
            "after_color": [0.92, 0.20, 0.20, 1.0],
            "act_gate": "act_3",
        },
        {
            "scar_id": "paddock_bay07_telemetry_rig",
            "title": "Paddock Bay #07 Live Telemetry Arch",
            "anchor": [-14.0, 0.0, -18.0],
            "before_label": "BAY #07 PRIVATEERS",
            "after_label": "BAY #07 CHAMPION SPEC",
            "archetype": "kiosk_terminal",
            "before_color": [0.34, 0.36, 0.40, 1.0],
            "after_color": [0.94, 0.72, 0.16, 1.0],
            "act_gate": "act_2",
        },
        {
            "scar_id": "pacific_turn_curb_plaque",
            "title": "Pacific Turn Apex Memorial Curb",
            "anchor": [22.0, 0.0, -56.0],
            "before_label": "APEX TURN 4",
            "after_label": "SOLARIS APEX · 01:18.38",
            "archetype": "plaque_monolith",
            "before_color": [0.56, 0.56, 0.56, 1.0],
            "after_color": [0.88, 0.24, 0.22, 1.0],
            "act_gate": "act_3",
        },
    ],
    "zen_sanctuary": [
        {
            "scar_id": "belfry_soundboard_seal",
            "title": "Cloud Bell Belfry Soundboard Seal",
            "anchor": [0.0, 2.2, -26.0],
            "before_label": "SILENCED BELFRY SEAL",
            "after_label": "CLOUD BELL RESTORED",
            "archetype": "plaque_monolith",
            "before_color": [0.36, 0.34, 0.32, 1.0],
            "after_color": [0.76, 0.62, 0.34, 1.0],
            "act_gate": "act_3",
        },
        {
            "scar_id": "koi_bridge_stone_lantern",
            "title": "Koi Pond Pilgrimage Stone Lantern",
            "anchor": [-8.0, 0.0, -14.0],
            "before_label": "UNLIT TORO LANTERN",
            "after_label": "HARMONY LANTERN LIT",
            "archetype": "brazier_stand",
            "before_color": [0.48, 0.48, 0.46, 1.0],
            "after_color": [0.96, 0.78, 0.38, 1.0],
            "act_gate": "act_2",
        },
        {
            "scar_id": "cedar_gate_vow_tablet",
            "title": "Cedar Sanctuary Vow Tablet",
            "anchor": [10.0, 0.0, -18.0],
            "before_label": "ARCHIVE TABLET CLOSED",
            "after_label": "SEVEN SHRINES RECORDED",
            "archetype": "lantern_arch",
            "before_color": [0.38, 0.30, 0.24, 1.0],
            "after_color": [0.84, 0.32, 0.24, 1.0],
            "act_gate": "act_3",
        },
    ],
    "taste_arena": [
        {
            "scar_id": "brass_recipe_plaque",
            "title": "Canal Amphitheater Brass Recipe Plaque",
            "anchor": [5.5, 0.0, -13.0],
            "before_label": "SYNDICATE CLOSED RECIPE",
            "after_label": "OPEN HEARTH · BRASS RECIPE",
            "archetype": "plaque_monolith",
            "before_color": [0.40, 0.38, 0.36, 1.0],
            "after_color": [0.88, 0.68, 0.24, 1.0],
            "act_gate": "act_3",
        },
        {
            "scar_id": "hearth_brazier_crown",
            "title": "Grand Hearth Brazier Ring",
            "anchor": [0.0, 0.0, -9.0],
            "before_label": "BANKED HEARTH RING",
            "after_label": "CHAMPION FLAME CROWN",
            "archetype": "brazier_stand",
            "before_color": [0.34, 0.30, 0.28, 1.0],
            "after_color": [0.98, 0.52, 0.14, 1.0],
            "act_gate": "act_2",
        },
        {
            "scar_id": "canal_spice_barge_banner",
            "title": "Canal Spice Barge Guild Arch",
            "anchor": [-12.0, 0.0, -21.0],
            "before_label": "TARIFF BARGE SEALED",
            "after_label": "FREE SPICE HARBOR",
            "archetype": "lantern_arch",
            "before_color": [0.46, 0.38, 0.30, 1.0],
            "after_color": [0.92, 0.56, 0.18, 1.0],
            "act_gate": "act_3",
        },
    ],
    "chat_sandbox": [
        {
            "scar_id": "slate_go_rank_tally_stand",
            "title": "9x9 Slate Go Rank Tally Stand",
            "anchor": [3.5, 0.0, -7.5],
            "before_label": "UNRANKED SALON STAND",
            "after_label": "9x9 SLATE GO · MASTER TALLY",
            "archetype": "plaque_monolith",
            "before_color": [0.34, 0.36, 0.40, 1.0],
            "after_color": [0.22, 0.24, 0.28, 1.0],
            "act_gate": "act_2",
        },
        {
            "scar_id": "courtyard_double_lantern_strings",
            "title": "Courtyard Double Lantern Strings",
            "anchor": [0.0, 3.2, -10.0],
            "before_label": "SINGLE DUSK LANTERN",
            "after_label": "DOUBLE FESTIVAL STRINGS",
            "archetype": "lantern_arch",
            "before_color": [0.42, 0.36, 0.30, 1.0],
            "after_color": [0.98, 0.70, 0.26, 1.0],
            "act_gate": "act_3",
        },
        {
            "scar_id": "north_overlook_tea_stele",
            "title": "North Stargazing Overlook Tea Stele",
            "anchor": [-9.0, 2.4, -20.0],
            "before_label": "CLOSED OVERLOOK GATE",
            "after_label": "STARGAZING DECK OPEN",
            "archetype": "faraday_frame",
            "before_color": [0.38, 0.30, 0.24, 1.0],
            "after_color": [0.76, 0.54, 0.28, 1.0],
            "act_gate": "act_3",
        },
    ],
}


def _box_mesh(sx: float, sy: float, sz: float, cx: float = 0.0, cy: float = 0.0, cz: float = 0.0) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    hx, hy, hz = sx * 0.5, sy * 0.5, sz * 0.5
    faces = [
        ([0, 0, 1], [(-hx, -hy, hz), (hx, -hy, hz), (hx, hy, hz), (-hx, hy, hz)]),
        ([0, 0, -1], [(hx, -hy, -hz), (-hx, -hy, -hz), (-hx, hy, -hz), (hx, hy, -hz)]),
        ([1, 0, 0], [(hx, -hy, hz), (hx, -hy, -hz), (hx, hy, -hz), (hx, hy, hz)]),
        ([-1, 0, 0], [(-hx, -hy, -hz), (-hx, -hy, hz), (-hx, hy, hz), (-hx, hy, -hz)]),
        ([0, 1, 0], [(-hx, hy, hz), (hx, hy, hz), (hx, hy, -hz), (-hx, hy, -hz)]),
        ([0, -1, 0], [(-hx, -hy, -hz), (hx, -hy, -hz), (hx, -hy, hz), (-hx, -hy, hz)]),
    ]
    pos: list[list[float]] = []
    nrm: list[list[float]] = []
    uvs: list[list[float]] = []
    idx: list[int] = []
    for normal, corners in faces:
        base = len(pos)
        for (x, y, z), (u, v) in zip(corners, [(0, 0), (1, 0), (1, 1), (0, 1)]):
            pos.append([x + cx, y + cy, z + cz])
            nrm.append(normal)
            uvs.append([float(u), float(v)])
        idx.extend([base, base + 1, base + 2, base, base + 2, base + 3])
    return (
        np.asarray(pos, dtype=np.float32),
        np.asarray(nrm, dtype=np.float32),
        np.asarray(uvs, dtype=np.float32),
        np.asarray(idx, dtype=np.uint32),
    )


def _merge_boxes(boxes: list[tuple[float, float, float, float, float, float]]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    pos_l, nrm_l, uv_l, idx_l = [], [], [], []
    offset = 0
    for sx, sy, sz, cx, cy, cz in boxes:
        p, n, u, i = _box_mesh(sx, sy, sz, cx, cy, cz)
        pos_l.append(p)
        nrm_l.append(n)
        uv_l.append(u)
        idx_l.append(i + offset)
        offset += p.shape[0]
    return np.vstack(pos_l), np.vstack(nrm_l), np.vstack(uv_l), np.concatenate(idx_l)


def _build_scar_parts(spec: dict[str, Any], state: str) -> tuple[list[dict[str, Any]], dict[str, list[float]]]:
    is_after = state == "after"
    arch = spec["archetype"]
    accent = spec["after_color"] if is_after else spec["before_color"]
    stone_mat = {
        "name": f"{spec['scar_id']}_base_{state}",
        "baseColorFactor": [0.34, 0.33, 0.32, 1.0],
        "metallicFactor": 0.15,
        "roughnessFactor": 0.78,
    }
    accent_mat = {
        "name": f"{spec['scar_id']}_accent_{state}",
        "baseColorFactor": accent,
        "metallicFactor": 0.78 if is_after else 0.35,
        "roughnessFactor": 0.28 if is_after else 0.72,
        "emissiveFactor": [c * 0.45 for c in accent[:3]] if is_after else [0.0, 0.0, 0.0],
    }

    if arch == "sluice_gate":
        frame_boxes = [
            (0.42, 3.2, 0.48, -1.35, 1.6, 0.0),
            (0.42, 3.2, 0.48, 1.35, 1.6, 0.0),
            (3.2, 0.46, 0.56, 0.0, 3.1, 0.0),
            (3.4, 0.28, 0.85, 0.0, 0.14, 0.0),
        ]
        gate_y = 2.25 if is_after else 1.15
        accent_boxes = [
            (2.25, 1.65, 0.16, 0.0, gate_y, 0.0),
            (2.35, 0.18, 0.24, 0.0, gate_y + 0.55, 0.0),
            (0.28, 0.90, 0.28, 0.0, 3.65 if is_after else 3.35, 0.0),
        ]
    elif arch == "brazier_stand":
        frame_boxes = [
            (1.15, 0.32, 1.15, 0.0, 0.16, 0.0),
            (0.48, 0.95, 0.48, 0.0, 0.78, 0.0),
            (1.05, 0.26, 1.05, 0.0, 1.32, 0.0),
        ]
        accent_boxes = (
            [(0.78, 0.58, 0.78, 0.0, 1.74, 0.0), (0.42, 0.46, 0.42, 0.0, 2.22, 0.0)]
            if is_after
            else [(0.74, 0.12, 0.74, 0.0, 1.48, 0.0)]
        )
    elif arch == "relay_pylon":
        frame_boxes = [
            (1.30, 0.36, 1.30, 0.0, 0.18, 0.0),
            (0.56, 3.80, 0.46, 0.0, 2.10, 0.0),
        ]
        accent_boxes = [
            (0.92, 0.58, 0.54, 0.0, 3.45, 0.04),
            (0.84, 0.42, 0.52, 0.0, 2.65, 0.04),
            (0.18, 1.15 if is_after else 0.45, 0.18, 0.0, 4.45 if is_after else 4.15, 0.0),
        ]
    elif arch == "kiosk_terminal":
        frame_boxes = [
            (1.25, 0.24, 0.85, 0.0, 0.12, 0.0),
            (0.96, 1.95, 0.46, 0.0, 1.18, 0.0),
        ]
        accent_boxes = [
            (0.82, 0.96, 0.08, 0.0, 1.48, 0.25),
            (1.06, 0.14, 0.56, 0.0, 2.22, 0.0),
        ]
    elif arch == "faraday_frame":
        frame_boxes = [
            (3.6, 0.28, 0.52, 0.0, 0.14, 0.0),
            (3.6, 0.28, 0.52, 0.0, 3.40, 0.0),
        ]
        mullion_count = 5 if is_after else 3
        xs = np.linspace(-1.55, 1.55, mullion_count)
        accent_boxes = [(0.14 if is_after else 0.09, 3.12, 0.18, float(x), 1.77, 0.0) for x in xs]
        if is_after:
            accent_boxes.append((3.4, 0.12, 0.16, 0.0, 1.77, 0.0))
    elif arch == "lantern_arch":
        frame_boxes = [
            (0.28, 3.4, 0.28, -1.8, 1.7, 0.0),
            (0.28, 3.4, 0.28, 1.8, 1.7, 0.0),
            (4.1, 0.24, 0.34, 0.0, 3.35, 0.0),
        ]
        rows = [2.88, 2.38] if is_after else [2.88]
        accent_boxes = []
        for ry in rows:
            for lx in (-1.2, -0.4, 0.4, 1.2):
                accent_boxes.append((0.28, 0.36, 0.28, lx, ry, 0.0))
    else:  # plaque_monolith
        frame_boxes = [
            (1.36, 0.32, 0.72, 0.0, 0.16, 0.0),
            (1.04, 1.85, 0.36, 0.0, 1.22, 0.0),
        ]
        accent_boxes = [
            (0.86, 0.96, 0.10, 0.0, 1.38, 0.21),
            (0.94, 0.14, 0.42, 0.0, 2.20, 0.0),
        ]

    fp, fn, fu, fi = _merge_boxes(frame_boxes)
    ap, an, au, ai = _merge_boxes(accent_boxes)
    all_pts = np.vstack([fp, ap])
    bounds = {
        "min": [round(float(v), 4) for v in all_pts.min(axis=0)],
        "max": [round(float(v), 4) for v in all_pts.max(axis=0)],
    }
    parts = [
        {
            "name": f"{spec['scar_id']}_structure_{state}",
            "positions": fp,
            "normals": fn,
            "uvs": fu,
            "indices": fi,
            "material": stone_mat,
        },
        {
            "name": f"{spec['scar_id']}_mutation_{state}",
            "positions": ap,
            "normals": an,
            "uvs": au,
            "indices": ai,
            "material": accent_mat,
        },
    ]
    return parts, bounds


def _render_plaque_texture(out_png: Path, title: str, label: str, accent_rgba: list[float], is_after: bool) -> dict[str, Any]:
    out_png.parent.mkdir(parents=True, exist_ok=True)
    w, h = 512, 256
    bg = (26, 28, 34) if not is_after else (30, 24, 18)
    accent_rgb = tuple(int(max(0, min(255, round(c * 255)))) for c in accent_rgba[:3])
    img = Image.new("RGBA", (w, h), bg + (255,))
    draw = ImageDraw.Draw(img)
    draw.rectangle([10, 10, w - 11, h - 11], outline=accent_rgb + (255,), width=6)
    draw.rectangle([22, 22, w - 23, h - 23], outline=(200, 204, 212, 180), width=2)
    font = ImageFont.load_default()
    draw.text((38, 56), title[:44].upper(), fill=(224, 226, 232, 255), font=font)
    draw.line([(38, 92), (w - 38, 92)], fill=accent_rgb + (255,), width=3)
    draw.text((38, 126), label[:44].upper(), fill=accent_rgb + (255,), font=font)
    badge = "MUTATED STATE · ACTIVE" if is_after else "INITIAL STATE · PRE-SCAR"
    draw.text((38, 194), badge, fill=(176, 184, 196, 255), font=font)
    img.save(out_png)
    return {"path": str(out_png), "width": w, "height": h, "bytes": out_png.stat().st_size}


def compile_scar_pair(world_id: str, scar_spec: dict[str, Any], out_dir: Path | str) -> dict[str, Any]:
    out_root = Path(out_dir) / world_id
    out_root.mkdir(parents=True, exist_ok=True)
    scar_id = scar_spec["scar_id"]
    states: dict[str, Any] = {}
    for state in ("before", "after"):
        parts, bounds = _build_scar_parts(scar_spec, state)
        glb_path = out_root / f"scar_{world_id}_{scar_id}_{state}.glb"
        glb_meta = write_multi_material_glb(
            glb_path,
            parts,
            extras={
                "schema": SCHEMA,
                "world_id": world_id,
                "scar_id": scar_id,
                "state": state,
                "act_gate": scar_spec["act_gate"],
                "anchor": scar_spec["anchor"],
                "aabb": bounds,
            },
        )
        plaque_path = out_root / f"scar_{world_id}_{scar_id}_{state}_plaque.png"
        plaque_meta = _render_plaque_texture(
            plaque_path,
            scar_spec["title"],
            scar_spec[f"{state}_label"],
            scar_spec[f"{state}_color"],
            state == "after",
        )
        states[state] = {
            "glb": glb_meta,
            "plaque": plaque_meta,
            "aabb": bounds,
            "label": scar_spec[f"{state}_label"],
        }

    pair_hash = hashlib.sha256(
        json.dumps(
            {
                "world_id": world_id,
                "scar_id": scar_id,
                "before_bytes": states["before"]["glb"]["bytes"],
                "after_bytes": states["after"]["glb"]["bytes"],
            },
            sort_keys=True,
        ).encode()
    ).hexdigest()[:16]
    return {
        "schema": SCHEMA,
        "world_id": world_id,
        "scar_id": scar_id,
        "title": scar_spec["title"],
        "act_gate": scar_spec["act_gate"],
        "anchor": scar_spec["anchor"],
        "pair_hash": pair_hash,
        "before": states["before"],
        "after": states["after"],
    }


def compile_all_world_scars(out_dir: Path | str) -> dict[str, Any]:
    out_root = Path(out_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    pairs: list[dict[str, Any]] = []
    by_world: dict[str, list[dict[str, Any]]] = {}
    for world_id, specs in WORLD_SCAR_SPECS.items():
        by_world[world_id] = []
        for spec in specs:
            entry = compile_scar_pair(world_id, spec, out_root)
            pairs.append(entry)
            by_world[world_id].append(entry)
    manifest = {
        "schema": SCHEMA,
        "world_count": len(by_world),
        "scar_pair_count": len(pairs),
        "glb_count": len(pairs) * 2,
        "worlds": by_world,
    }
    manifest_path = out_root / "scar_pairs_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    manifest["manifest_path"] = str(manifest_path)
    return manifest


def _self_test() -> dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix="cerebuild_scar_") as td:
        manifest = compile_all_world_scars(td)
        assert manifest["world_count"] == 8, manifest["world_count"]
        assert manifest["scar_pair_count"] == 24, manifest["scar_pair_count"]
        assert manifest["glb_count"] == 48, manifest["glb_count"]
        sample = manifest["worlds"]["sunset_speedway"][0]
        assert Path(sample["before"]["glb"]["path"]).exists()
        assert Path(sample["after"]["glb"]["path"]).exists()
        assert Path(sample["after"]["plaque"]["path"]).exists()
        assert sample["after"]["glb"]["triangles"] > 0
        return {
            "ok": True,
            "schema": SCHEMA,
            "world_count": manifest["world_count"],
            "scar_pair_count": manifest["scar_pair_count"],
            "glb_count": manifest["glb_count"],
            "sample_scar": sample["scar_id"],
            "sample_after_tris": sample["after"]["glb"]["triangles"],
        }


def main() -> int:
    ap = argparse.ArgumentParser(description="CereBuild Personal-Scar 3D Prop-Pair Forge")
    ap.add_argument("--out-dir", type=str, default="/var/lib/axon-forge/media/scars")
    ap.add_argument("--world", type=str, default="all")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        print(json.dumps(_self_test(), indent=2))
        return 0
    if args.world == "all":
        print(json.dumps(compile_all_world_scars(args.out_dir), indent=2))
        return 0
    specs = WORLD_SCAR_SPECS.get(args.world)
    if not specs:
        raise SystemExit(f"unknown world: {args.world}")
    res = [compile_scar_pair(args.world, s, args.out_dir) for s in specs]
    print(json.dumps({"schema": SCHEMA, "world_id": args.world, "pairs": res}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
