#!/usr/bin/env python3
"""CereWorld 8-World 100% Blockbuster 3D Feature Placement, AAA Map Topology & Gates 50-53.

Every Layer 1-6 AAA system is physically placed across ALL 8 CereWorlds using
AAA Open-World Map Topology (7 AAA Map Laws — BotW / Elden Ring / Witcher 3 / RDR2 / Forza):
  1. Hub-and-Spoke Road Network (4 curved spokes) + 4 Clustered Mid-District Settlements
     + 4 Outer Frontier Strongholds (replacing uniform concentric circles)
  2. Velocity-Calibrated Discovery Pacing (5.5 m/s foot worlds; 20.0 m/s driving in sunset_speedway)
  3. Nintendo "Triangle Rule" & Sightlines (2 Macro 'Weenie' skyline spires 20-26m tall visible
     unobstructed from spawn + 4 Meso pyramidal occlusion ridges 7.5-9.5m tall hiding >=25% of outer secrets)
  4. Strict Radial Difficulty & Risk-Reward Loot Gradient (Spearman rho >= 0.75; 0 spawn Mythics)
  5. Intentional Negative Space Ratio (35%-65% open diagonal valleys on 2D occupancy grid)
  6. Traversal Loop & Shortcut Interconnectivity (4 continuous Outer -> Mid -> Hub return chains)
  7. Ecology & Environmental Storytelling Coupling (>=70% Epic-Mythic loot near dungeons/apex/turf;
     0 apex predators in safe arrival plaza r < 22m)

100% Blockbuster Target attained per world (x8 worlds):
  - 16 Walk-In Furnished 3D Interiors (128 total)
  - 50 Shatterable 3D Breakables & Elemental Clusters (400 total)
  - 5 Community World-State Mutation Landmarks Acts I-V (40 total)
  - 16 Biome-Signature 3D Traversal Anchors (128 total)
  - 5 Cozy Side Minigame Stations (40 total)
  - 4 3D Workshop / Customization Turntables (32 total)
  - 6 Instanced Co-Op Dungeons & Boss Rush Pantheon Portals (48 total)
  - 6 Escrow Auction, Guild, Housing, Mail, Vault & Trade Kiosks (48 total)
  - 10 Living Ecology Wildlife Herds & Faction Turf Squads (80 total)
  - 20 Async Multiplayer Floor Signposts & Ghost Trails (160 total)
  - 4 Companion Camps hosting 8 Recruitable Companions (64 total)
  - 1 Cold Open Beacon + 4 Creator SDK / World Lab Terminals (40 total)
  - 40 Landmark-Tied Bespoke Quests (320 total)
  - 50 Themed Items & Blueprints across Common->Mythic pyramid (400 total)
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import time
from typing import Any

THIS_DIR = Path(__file__).resolve().parent
RENDERER_PATH = THIS_DIR / "cereworld_three_pbr_renderer.py"
MEL_COUNCIL_AUDIT_REPORT_PATH = Path(
    "/var/lib/axon-forge/benchmarks/gameworldbench/mel_8world_audit/audit_report.json"
)

ALL_8_WORLDS: tuple[str, ...] = (
    "aethergate_frontier",
    "neon_harbor",
    "zen_sanctuary",
    "sunset_speedway",
    "sunken_catacombs",
    "taste_arena",
    "founders_campus",
    "chat_sandbox",
)

REQUIRED_12_CATEGORIES: tuple[str, ...] = (
    "walkable_interiors",
    "shatterables",
    "mutation_landmark",
    "traversal_anchors",
    "minigame_station",
    "workshop_turntable",
    "dungeon_boss_portal",
    "commerce_social_kiosks",
    "ecology_herd_spawns",
    "async_signposts",
    "companion_camp",
    "cold_open_beacon",
)

AAA_PLACED_FEATURE_DEPTH_TARGETS: dict[str, dict[str, Any]] = {
    "walkable_interiors": {
        "aaa_floor": 8,
        "blockbuster_target": 16,
        "aaa_reference": "BG3 Act / Witcher 3 town / Cyberpunk district furnished walk-in interiors",
    },
    "shatterables": {
        "aaa_floor": 30,
        "blockbuster_target": 50,
        "aaa_reference": "Forza Horizon 5 XP boards (~18/biome) + Elden Ring/BG3 crate & urn clusters",
    },
    "mutation_landmarks": {
        "aaa_floor": 3,
        "blockbuster_target": 5,
        "aaa_reference": "Fortnite/Helldivers 2/BG3: 1 central mega-landmark + 4 regional Act II-V shifts",
    },
    "traversal_anchors": {
        "aaa_floor": 12,
        "blockbuster_target": 16,
        "aaa_reference": "Ghost of Tsushima shrines (~16) / WoW Skyriding glyphs (~12/zone) / Forza PR stunts",
    },
    "minigame_stations": {
        "aaa_floor": 3,
        "blockbuster_target": 5,
        "aaa_reference": "RDR2 Poker/Dominoes/Fillet/Fishing / Ghost of Tsushima Bamboo+Haiku+Springs / Witcher 3",
    },
    "workshop_turntables": {
        "aaa_floor": 2,
        "blockbuster_target": 4,
        "aaa_reference": "RDR2 Gunsmith+Trapper / Forza Paint+Tune / MH Wilds Smithy+Layered",
    },
    "dungeon_boss_portals": {
        "aaa_floor": 3,
        "blockbuster_target": 6,
        "aaa_reference": "Elden Ring Legacy+Mini-Dungeons / Genshin Domains+Weekly Boss / WoW zone dungeons",
    },
    "commerce_social_kiosks": {
        "aaa_floor": 4,
        "blockbuster_target": 6,
        "aaa_reference": "WoW / GTA Online / Genshin hub: Auction + Guild + Housing + Mail + Vault + Trade",
    },
    "ecology_herd_spawns": {
        "aaa_floor": 6,
        "blockbuster_target": 10,
        "aaa_reference": "MH Wilds / RDR2 multi-species prey, apex predators, endemic rare & turf squads",
    },
    "async_signposts": {
        "aaa_floor": 12,
        "blockbuster_target": 20,
        "aaa_reference": "Elden Ring floor messages/bloodstains + Forza Ghost Laps/Drivatars",
    },
    "companion_roster": {
        "aaa_floor": 4,
        "blockbuster_target": 8,
        "aaa_reference": "BG3 origin camp roster / MH Wilds support hunters with approval & banter arcs",
    },
    "cold_open_and_sdk_terminals": {
        "aaa_floor": 3,
        "blockbuster_target": 5,
        "aaa_reference": "Forza EventLab + Fortnite UEFN: 1 Peak Cold Open + 4 Creator SDK / World Lab terminals",
    },
    "bespoke_quests": {
        "aaa_floor": 20,
        "blockbuster_target": 40,
        "aaa_reference": "Witcher 3 (~40/region) / Cyberpunk (~30/district) / Genshin (~25/nation)",
    },
    "bespoke_items": {
        "aaa_floor": 25,
        "blockbuster_target": 50,
        "aaa_reference": "Elden Ring / MH Wilds / WoW regional loot, weapons, gear & transmog pool",
    },
}


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _polar(origin: list[float], radius: float, angle_deg: float, dy: float = 0.0) -> list[float]:
    rad = math.radians(angle_deg)
    return [
        round(origin[0] + radius * math.cos(rad), 2),
        round(origin[1] + dy, 2),
        round(origin[2] + radius * math.sin(rad), 2),
    ]


def _ring_slots(origin: list[float], radius: float, count: int, start_deg: float = -90.0, dy: float = 0.0) -> list[list[float]]:
    step = 360.0 / max(1, count)
    return [_polar(origin, radius, start_deg + i * step, dy=dy) for i in range(count)]


# Rarity pyramid for 50 themed items/world: 18 common, 12 uncommon, 9 rare, 6 epic, 3 legendary, 2 mythic
_RARITY_PYRAMID_50: tuple[str, ...] = (
    ("common",) * 18
    + ("uncommon",) * 12
    + ("rare",) * 9
    + ("epic",) * 6
    + ("legendary",) * 3
    + ("mythic",) * 2
)


_RARITY_RANK: dict[str, int] = {
    "common": 1,
    "uncommon": 2,
    "rare": 3,
    "epic": 4,
    "legendary": 5,
    "mythic": 6,
}


def _spoke_local(
    origin: list[float],
    spoke_deg: float,
    radial_m: float,
    perp_m: float = 0.0,
    dy: float = 0.0,
) -> list[float]:
    """Place a point along a spoke axis (radial_m forward, perp_m sideways)."""
    rad = math.radians(spoke_deg)
    ux, uz = math.cos(rad), math.sin(rad)
    px, pz = -uz, ux
    return [
        round(origin[0] + ux * radial_m + px * perp_m, 2),
        round(origin[1] + dy, 2),
        round(origin[2] + uz * radial_m + pz * perp_m, 2),
    ]


def _dist2d(a: list[float], b: list[float]) -> float:
    return math.hypot(float(a[0]) - float(b[0]), float(a[2]) - float(b[2]))


def _point_to_segment_dist2d(p: list[float], a: list[float], b: list[float]) -> float:
    ax, az = float(a[0]), float(a[2])
    bx, bz = float(b[0]), float(b[2])
    px, pz = float(p[0]), float(p[2])
    dx, dz = bx - ax, bz - az
    seg_sq = dx * dx + dz * dz
    if seg_sq < 1e-9:
        return math.hypot(px - ax, pz - az)
    t = max(0.0, min(1.0, ((px - ax) * dx + (pz - az) * dz) / seg_sq))
    return math.hypot(px - (ax + t * dx), pz - (az + t * dz))


def _spearman_rho(xs: list[float], ys: list[float]) -> float:
    """Compute exact Spearman rank correlation (handling ties via average ranks)."""
    n = min(len(xs), len(ys))
    if n < 3:
        return 0.0

    def _avg_ranks(vals: list[float]) -> list[float]:
        indexed = sorted(enumerate(vals[:n]), key=lambda kv: kv[1])
        ranks = [0.0] * n
        i = 0
        while i < n:
            j = i
            while j + 1 < n and indexed[j + 1][1] == indexed[i][1]:
                j += 1
            avg_r = 0.5 * (i + j) + 1.0
            for k in range(i, j + 1):
                ranks[indexed[k][0]] = avg_r
            i = j + 1
        return ranks

    rx = _avg_ranks(xs)
    ry = _avg_ranks(ys)
    mx = sum(rx) / n
    my = sum(ry) / n
    num = sum((rx[i] - mx) * (ry[i] - my) for i in range(n))
    dx = math.sqrt(sum((rx[i] - mx) ** 2 for i in range(n)))
    dy = math.sqrt(sum((ry[i] - my) ** 2 for i in range(n)))
    if dx < 1e-9 or dy < 1e-9:
        return 0.0
    return num / (dx * dy)


def _ray_hits_cone(
    origin: list[float],
    eye_y: float,
    target: list[float],
    target_y: float,
    cone_pos: list[float],
    cone_height: float,
    cone_radius: float,
) -> bool:
    """3D line-of-sight check from arrival eye to target against a Meso Triangle ridge cone."""
    ox, oz = float(origin[0]), float(origin[2])
    tx, tz = float(target[0]), float(target[2])
    cx, cz = float(cone_pos[0]), float(cone_pos[2])
    dx, dz = tx - ox, tz - oz
    ray_len_sq = dx * dx + dz * dz
    if ray_len_sq < 1e-6:
        return False
    t = ((cx - ox) * dx + (cz - oz) * dz) / ray_len_sq
    if t <= 0.04 or t >= 0.96:
        return False
    px = ox + t * dx
    pz = oz + t * dz
    py = eye_y + t * (target_y - eye_y)
    if py < 0.0 or py >= cone_height:
        return False
    r_at_y = cone_radius * (1.0 - py / max(0.1, cone_height))
    return math.hypot(px - cx, pz - cz) <= r_at_y


def _build_blockbuster_world(spec: dict[str, Any]) -> dict[str, Any]:
    wid = spec["world_id"]
    title = spec["title"]
    o = spec["arrival_origin"]
    pal = spec["palette"]
    districts: tuple[str, str, str, str] = spec["districts"]

    is_driving = wid == "sunset_speedway"
    traversal_speed_mps = 20.0 if is_driving else 5.5
    s_mid = 1.95 if is_driving else 1.0
    s_out = 2.15 if is_driving else 1.0
    spoke_angles = (-90.0, 0.0, 90.0, 180.0)

    # ------------------------------------------------------------------
    # AAA MAP LAW 1: 4-Spoke Hub-and-Spoke Road Network (curved spokes)
    # ------------------------------------------------------------------
    road_network: list[dict[str, Any]] = []
    for k, base_deg in enumerate(spoke_angles):
        radii = (
            6.5,
            18.0,
            round(35.0 * s_mid, 2),
            round(51.0 * s_mid, 2),
            round(73.0 * s_out, 2),
            round(94.0 * s_out, 2),
        )
        curve_deg = (0.0, 2.5, 4.5, 2.0, -2.5, -1.0)
        waypoints = [
            _polar(o, radii[i], base_deg + curve_deg[i], dy=0.0)
            for i in range(len(radii))
        ]
        road_network.append({
            "id": f"{wid}_road_spoke_{k + 1}",
            "name": f"{districts[k]} Highway" if is_driving else f"{districts[k]} Road",
            "district": districts[k],
            "spoke_index": k,
            "spoke_deg": base_deg,
            "road_kind": "spoke",
            "width": 3.6 if is_driving else 2.4,
            "waypoints": waypoints,
        })
    # Scenic Mid-District Ring Road linking all 4 clustered settlements (Hub-and-Spoke + Ring Loop)
    ring_wps = [
        _polar(o, round(51.0 * s_mid, 2), -90.0 + i * 22.5, dy=0.0)
        for i in range(17)
    ]
    road_network.append({
        "id": f"{wid}_road_mid_ring",
        "name": f"{title} Ring Circuit" if is_driving else f"{title} Crossroads Ring",
        "district": "Crossroads Ring",
        "spoke_index": -1,
        "spoke_deg": 0.0,
        "road_kind": "ring_loop",
        "width": 3.4 if is_driving else 2.2,
        "waypoints": ring_wps,
    })
    if is_driving:
        outer_gp_wps = [
            _polar(o, round(93.0 * s_out, 2), -90.0 + i * 22.5, dy=0.0)
            for i in range(17)
        ]
        road_network.append({
            "id": f"{wid}_road_outer_gp",
            "name": "Sunset Grand Prix Outer Circuit",
            "district": "Canyon Drift Bowl",
            "spoke_index": -1,
            "spoke_deg": 0.0,
            "road_kind": "ring_loop",
            "width": 4.0,
            "waypoints": outer_gp_wps,
        })

    # ------------------------------------------------------------------
    # AAA MAP LAW 3: 2 Towering Macro "Weenie" Skyline Landmarks (20-26m)
    #                + 4 Triangular Meso Occlusion Ridges (7.5-9.5m)
    # ------------------------------------------------------------------
    macro_landmarks: list[dict[str, Any]] = [
        {
            "id": f"{wid}_macro_weenie_1",
            "name": f"{districts[0]} Grand Skyline Spire",
            "district": districts[0],
            "pos": _polar(o, round(112.0 * s_out, 2), spoke_angles[0] - 5.0, dy=0.0),
            "height": 25.0,
            "base_radius": 3.8,
            "color_hex": pal["emissive"],
        },
        {
            "id": f"{wid}_macro_weenie_2",
            "name": f"{districts[2]} Horizon Monolith",
            "district": districts[2],
            "pos": _polar(o, round(110.0 * s_out, 2), spoke_angles[2] - 5.0, dy=0.0),
            "height": 22.0,
            "base_radius": 3.5,
            "color_hex": pal["accent"],
        },
    ]

    meso_ridges: list[dict[str, Any]] = []
    for k, base_deg in enumerate(spoke_angles):
        meso_ridges.append({
            "id": f"{wid}_meso_ridge_{k + 1}",
            "name": f"{districts[k]} Triangle Outcrop",
            "district": districts[k],
            "pos": _polar(o, round(33.5 * s_mid, 2), base_deg + 8.5, dy=0.0),
            "height": round(8.6 + (k % 2) * 0.8, 2),
            "radius": round(7.6 * (1.15 if is_driving else 1.0), 2),
            "rotation": round(math.radians(base_deg + 35.0), 3),
            "color_hex": pal["stone"],
        })

    # ------------------------------------------------------------------
    # 51 Major Structures: Clustered along Hub (12) + 4 Mid Settlements (18) + 4 Outer Strongholds (21)
    # ------------------------------------------------------------------
    hub_slots: list[tuple[list[float], int]] = []
    for k, base_deg in enumerate(spoke_angles):
        hub_slots.append((_polar(o, 17.0, base_deg - 16.0), k))
        hub_slots.append((_polar(o, 17.0, base_deg + 16.0), k))
        hub_slots.append((_polar(o, 21.5, base_deg + 42.0), k))

    mid_offsets_5 = (
        (-7.5, -7.0),
        (-7.5, +7.0),
        (+2.5, -11.0),
        (+2.5, +11.0),
        (+11.0, -6.5),
    )
    mid_slots: list[tuple[list[float], int]] = []
    for k, base_deg in enumerate(spoke_angles):
        cnt = 5 if k in (0, 2) else 4
        center_r = 51.0 * s_mid
        for dr, dp in mid_offsets_5[:cnt]:
            mid_slots.append((_spoke_local(o, base_deg + 2.0, center_r + dr * s_mid, dp * s_mid), k))

    out_offsets_6 = (
        (-10.0, -9.5),
        (-10.0, +10.5),
        (0.0, -13.0),
        (0.0, +13.5),
        (+10.0, -8.5),
        (+10.0, +12.5),
    )
    out_slots: list[tuple[list[float], int]] = []
    for k, base_deg in enumerate(spoke_angles):
        cnt = 6 if k == 0 else 5
        center_r = 93.0 * s_out
        for dr, dp in out_offsets_6[:cnt]:
            out_slots.append((_spoke_local(o, base_deg - 1.0, center_r + dr * s_out, dp * s_out), k))

    interior_entries = [
        hub_slots[0], hub_slots[3],
        mid_slots[0], mid_slots[3], mid_slots[5], mid_slots[9], mid_slots[12], mid_slots[14],
        out_slots[0], out_slots[2], out_slots[6], out_slots[8], out_slots[11], out_slots[13], out_slots[16], out_slots[18],
    ]
    mutation_entries = [hub_slots[1], mid_slots[1], mid_slots[10], out_slots[1], out_slots[12]]
    minigame_entries = [hub_slots[4], mid_slots[2], mid_slots[11], out_slots[4], out_slots[14]]
    workshop_entries = [hub_slots[7], mid_slots[4], mid_slots[13], out_slots[7]]
    portal_entries = [
        out_slots[5],   # portal 1: Legacy Raid (Outer Frontier)
        mid_slots[8],   # portal 2: Mini-Dungeon (Mid District)
        mid_slots[17],  # portal 3: Mini-Dungeon (Mid District)
        out_slots[10],  # portal 4: Co-Op Raid (Outer Frontier)
        out_slots[15],  # portal 5: Frontier Gauntlet (Outer Frontier)
        out_slots[20],  # portal 6: Boss Rush Pantheon (Outer Frontier)
    ]
    kiosk_entries = [hub_slots[2], hub_slots[5], hub_slots[8], hub_slots[11], mid_slots[6], mid_slots[15]]
    camp_entries = [hub_slots[6], mid_slots[7], out_slots[3], out_slots[17]]
    cold_open_entry = hub_slots[9]
    sdk_entries = [hub_slots[10], mid_slots[16], out_slots[9], out_slots[19]]

    def _diff_for_dist(pos: list[float]) -> int:
        r_norm = _dist2d(o, pos) / s_out
        if r_norm < 26.0:
            return 1
        if r_norm < 48.0:
            return 2
        if r_norm < 70.0:
            return 3
        if r_norm < 94.0:
            return 4
        return 5

    # 1. 16 Walk-In Furnished 3D Interiors
    walkable_interiors: list[dict[str, Any]] = []
    for i, (bname, npc_name, greeting) in enumerate(spec["interiors_16"]):
        pos, sp_idx = interior_entries[i]
        ring_tag = "inner_plaza" if i < 2 else ("mid_district" if i < 8 else "outer_frontier")
        dist_name = districts[sp_idx]
        iid = f"{wid}_int_{i + 1:02d}"
        walkable_interiors.append({
            "id": iid,
            "name": bname,
            "district": dist_name,
            "spoke_index": sp_idx,
            "ring": ring_tag,
            "difficulty_tier": _diff_for_dist(pos),
            "pos": pos,
            "size": [7.5, 3.6, 7.5],
            "wall_hex": pal["stone"] if i % 2 == 0 else pal["primary"],
            "accent_hex": pal["accent"] if i % 2 == 0 else pal["emissive"],
            "resident_npc": npc_name,
            "greeting": greeting,
            "interior_quest": f"q_{wid}_int_{i + 1:02d}",
        })

    # 3. 5 Community World-State Mutation Landmarks (Acts I-V)
    mutation_landmarks = [
        {
            "id": f"{wid}_mut_{i + 1}",
            "act": i + 1,
            "name": mname,
            "visual_type": vtype,
            "description": mdesc,
            "district": districts[mutation_entries[i][1]],
            "spoke_index": mutation_entries[i][1],
            "difficulty_tier": _diff_for_dist(mutation_entries[i][0]),
            "pos": mutation_entries[i][0],
            "progress_default": round(0.72 - i * 0.08, 2),
            "color_hex": pal["emissive"],
        }
        for i, (mname, vtype, mdesc) in enumerate(spec["mutations_5"])
    ]

    # 4. 16 Biome-Signature 3D Traversal Anchors -> 4 Continuous Shortcut Return Chains (4 anchors/spoke)
    traversal_anchors: list[dict[str, Any]] = []
    chain_radii = (22.0, round(46.0 * s_mid, 2), round(70.0 * s_out, 2), round(94.0 * s_out, 2))
    idx_t = 0
    for k, base_deg in enumerate(spoke_angles):
        cid = f"{wid}_return_chain_{k + 1}"
        for j, rr in enumerate(chain_radii):
            pos = _polar(o, rr, base_deg - 4.0 + j * 1.5, dy=round(2.4 + j * 0.45, 2))
            traversal_anchors.append({
                "id": f"{wid}_trav_{idx_t + 1:02d}",
                "name": spec["traversal_16"][idx_t],
                "mode": spec["traversal_mode"],
                "district": districts[k],
                "spoke_index": k,
                "chain_id": cid,
                "chain_index": j,
                "connects_to": f"{wid}_trav_{idx_t:02d}" if j > 0 else f"{wid}_arrival_hub",
                "pos": pos,
                "color_hex": pal["emissive"],
            })
            idx_t += 1

    # 5. 5 Cozy Side Minigame Stations
    minigame_stations = [
        {
            "id": f"{wid}_mg_{i + 1}",
            "name": gname,
            "game_type": gtype,
            "reward_title": rtitle,
            "district": districts[minigame_entries[i][1]],
            "spoke_index": minigame_entries[i][1],
            "difficulty_tier": _diff_for_dist(minigame_entries[i][0]),
            "pos": minigame_entries[i][0],
            "accent_hex": pal["accent"],
        }
        for i, (gname, gtype, rtitle) in enumerate(spec["minigames_5"])
    ]

    # 6. 4 3D Workshop / Customization Turntables
    workshop_turntables = [
        {
            "id": f"{wid}_ws_{i + 1}",
            "name": wname,
            "item_kind": ikind,
            "district": districts[workshop_entries[i][1]],
            "spoke_index": workshop_entries[i][1],
            "difficulty_tier": _diff_for_dist(workshop_entries[i][0]),
            "pos": workshop_entries[i][0],
            "accent_hex": pal["emissive"],
        }
        for i, (wname, ikind) in enumerate(spec["workshops_4"])
    ]

    # 7. 6 Instanced Co-Op Dungeons & Boss Rush Pantheon Portals (Mid & Outer Frontier only!)
    dungeon_boss_portals = [
        {
            "id": f"{wid}_portal_{i + 1}",
            "name": pname,
            "tier": ptier,
            "boss_name": bname,
            "cutscene_id": f"{wid}_boss_intro" if i % 2 == 0 else f"{wid}_act_finale",
            "district": districts[portal_entries[i][1]],
            "spoke_index": portal_entries[i][1],
            "difficulty_tier": 3 if ptier == "mini_dungeon" and i in (1, 2) else (5 if ptier in ("legacy_raid", "pantheon") else 4),
            "pos": portal_entries[i][0],
            "color_hex": pal["emissive"],
        }
        for i, (pname, ptier, bname) in enumerate(spec["portals_6"])
    ]

    # 8. 6 Escrow Auction, Guild, Housing, Mail, Vault & Trade Kiosks
    kiosk_kinds = ("escrow_auction", "guild_hall", "player_housing", "ingame_mail", "escrow_vault", "regional_trade")
    commerce_social_kiosks = [
        {
            "id": f"{wid}_kiosk_{kiosk_kinds[i]}",
            "kind": kiosk_kinds[i],
            "name": spec["kiosks_6"][i],
            "district": districts[kiosk_entries[i][1]],
            "spoke_index": kiosk_entries[i][1],
            "difficulty_tier": _diff_for_dist(kiosk_entries[i][0]),
            "pos": kiosk_entries[i][0],
            "accent_hex": pal["accent"],
        }
        for i in range(6)
    ]

    # 9. 10 Living Ecology Wildlife Herds & Faction Turf Squads
    ecology_herd_spawns: list[dict[str, Any]] = []
    mid_eco_idx = 0
    out_eco_idx = 0
    for i, (sp_name, sp_role) in enumerate(spec["ecology_10"]):
        if sp_role in ("apex_patrol", "turf_squad"):
            sp_k = out_eco_idx % 4
            r_eco = round((82.0 + (out_eco_idx * 4.5)) * s_out, 2)
            ang_eco = spoke_angles[sp_k] + (10.0 if out_eco_idx % 2 == 0 else -10.0)
            pos = _polar(o, r_eco, ang_eco, dy=0.5)
            dtier = 5 if sp_role == "apex_patrol" else 4
            out_eco_idx += 1
        else:
            sp_k = mid_eco_idx % 4
            r_eco = round((38.0 + (mid_eco_idx * 4.2)) * s_mid, 2)
            ang_eco = spoke_angles[sp_k] + (-14.0 if mid_eco_idx % 2 == 0 else 15.0)
            pos = _polar(o, r_eco, ang_eco, dy=0.5)
            dtier = 2 if mid_eco_idx < 3 else 3
            mid_eco_idx += 1
        ecology_herd_spawns.append({
            "id": f"{wid}_eco_{i + 1:02d}",
            "species": sp_name,
            "role": sp_role,
            "district": districts[sp_k],
            "spoke_index": sp_k,
            "difficulty_tier": dtier,
            "pos": pos,
            "count": 4 if sp_role == "prey_herd" else 3,
            "color_hex": pal["accent"] if i % 2 == 0 else pal["emissive"],
        })

    # 2. 50 Grounded Shatterables along Radial Difficulty & Risk-Reward Gradient
    threat_anchors: list[tuple[list[float], int]] = [
        (p["pos"], p["spoke_index"]) for p in dungeon_boss_portals if _dist2d(o, p["pos"]) >= 65.0 * s_mid * 0.7
    ] + [
        (e["pos"], e["spoke_index"]) for e in ecology_herd_spawns if e["role"] in ("apex_patrol", "turf_squad")
    ]
    shat_kinds = spec["shatter_kinds"]
    shat_elements = spec["shatter_elements"]
    shat_loots = spec["shatter_loots"]
    shatterables: list[dict[str, Any]] = []
    for i in range(50):
        if i < 12:
            sp_k = i % 4
            r_s = 12.0 + (i // 4) * 3.2
            ang_s = spoke_angles[sp_k] + (-12.0 + (i // 4) * 12.0)
            pos = _polar(o, r_s, ang_s, dy=0.45)
            rarity = "common"
            dtier = 1
        elif i < 30:
            j = i - 12
            sp_k = j % 4
            r_s = round((38.0 + (j // 4) * 5.2) * s_mid, 2)
            ang_s = spoke_angles[sp_k] + (-12.0 + (j % 5) * 6.0)
            pos = _polar(o, r_s, ang_s, dy=0.45)
            rarity = "uncommon" if j < 10 else "rare"
            dtier = 2 if j < 10 else 3
        else:
            j = i - 30
            anchor_pos, sp_k = threat_anchors[j % len(threat_anchors)]
            offset_ang = math.radians(j * 53.0)
            offset_r = 5.5 + (j % 3) * 1.8
            pos = [
                round(anchor_pos[0] + math.cos(offset_ang) * offset_r, 2),
                round(o[1] + 0.45, 2),
                round(anchor_pos[2] + math.sin(offset_ang) * offset_r, 2),
            ]
            rarity = "epic" if j < 12 else ("legendary" if j < 17 else "mythic")
            dtier = 4 if j < 12 else 5
        shatterables.append({
            "id": f"{wid}_break_{i + 1:02d}",
            "kind": shat_kinds[i % len(shat_kinds)],
            "district": districts[sp_k],
            "spoke_index": sp_k,
            "difficulty_tier": dtier,
            "rarity": rarity,
            "rarity_rank": _RARITY_RANK[rarity],
            "pos": pos,
            "element_tag": shat_elements[i % len(shat_elements)],
            "loot_item": shat_loots[i % len(shat_loots)],
            "xp_reward": 25 + dtier * 15,
            "color_hex": pal["wood"] if i % 2 == 0 else pal["accent"],
        })

    # 10. 20 Async Multiplayer Floor Signposts & Ghost Trails -> Breadcrumbs along the 4 curved spoke roads
    async_signposts: list[dict[str, Any]] = []
    sign_radii = (11.5, round(27.0 * s_mid, 2), round(45.0 * s_mid, 2), round(66.0 * s_out, 2), round(86.0 * s_out, 2))
    idx_s = 0
    for k, base_deg in enumerate(spoke_angles):
        for j, rr in enumerate(sign_radii):
            pos = _spoke_local(o, base_deg + 1.5, rr, 2.6 if j % 2 == 0 else -2.6, dy=0.18)
            async_signposts.append({
                "id": f"{wid}_sign_{idx_s + 1:02d}",
                "kind": "ghost_trail" if idx_s % 3 == 2 else "lore_signpost",
                "author": f"Mel_Voyager_{idx_s + 1:02d}",
                "hint": spec["signposts_20"][idx_s],
                "district": districts[k],
                "spoke_index": k,
                "pos": pos,
                "color_hex": pal["emissive"],
            })
            idx_s += 1

    # 11. 4 Companion Camps hosting 8 Unique Named Recruitable Companions
    comps = spec["companions_8"]
    companion_camps = [
        {
            "id": f"{wid}_camp_{i + 1}",
            "name": f"{districts[camp_entries[i][1]]} Companion Camp",
            "district": districts[camp_entries[i][1]],
            "spoke_index": camp_entries[i][1],
            "difficulty_tier": _diff_for_dist(camp_entries[i][0]),
            "pos": camp_entries[i][0],
            "companions": [comps[i * 2], comps[i * 2 + 1]],
            "accent_hex": pal["accent"],
        }
        for i in range(4)
    ]

    # 12. 1 Playable 60s Cold Open Beacon + 4 Creator SDK / World Lab Terminals (total = 5)
    sdk_modes = ("prop_hunt", "capture_the_flag", "tower_defense", "custom_boss")
    sdk_labels = ("World Lab & Prop Hunt Terminal", "Capture-the-Flag EventLab", "Tower Defense SDK Kiosk", "Custom Boss Rule Foundry")
    creator_sdk_terminals = [
        {
            "id": f"{wid}_sdk_{i + 1}",
            "name": f"{title} — {sdk_labels[i]}",
            "template": sdk_modes[i],
            "district": districts[sdk_entries[i][1]],
            "spoke_index": sdk_entries[i][1],
            "pos": sdk_entries[i][0],
        }
        for i in range(4)
    ]
    cold_open_beacon = {
        "id": f"{wid}_cold_open_beacon",
        "name": f"{title} 60s Peak Fantasy Launch",
        "cold_open_mode": spec["cold_open_mode"],
        "pos": cold_open_entry[0],
        "creator_sdk_terminal": creator_sdk_terminals[0],
        "creator_sdk_terminals": creator_sdk_terminals,
        "color_hex": pal["emissive"],
    }

    # 13. 40 Unique Landmark-Tied Bespoke Quests
    bespoke_quests: list[dict[str, Any]] = []
    for i, it in enumerate(walkable_interiors):
        bespoke_quests.append({
            "id": it["interior_quest"],
            "category": "interior_story",
            "title": f"{it['name']}: {it['resident_npc']}'s Request",
            "target_landmark": it["id"],
            "district": it["district"],
            "difficulty_tier": it["difficulty_tier"],
            "xp": 160 + i * 15,
        })
    for i, mut in enumerate(mutation_landmarks):
        bespoke_quests.append({
            "id": f"q_{wid}_mut_{i + 1}",
            "category": "world_mutation",
            "title": f"Act {i + 1}: Restore {mut['name']}",
            "target_landmark": mut["id"],
            "district": mut["district"],
            "difficulty_tier": mut["difficulty_tier"],
            "xp": 300 + i * 60,
        })
    for i, port in enumerate(dungeon_boss_portals):
        bespoke_quests.append({
            "id": f"q_{wid}_boss_{i + 1}",
            "category": "dungeon_boss",
            "title": f"Conquer {port['name']} ({port['boss_name']})",
            "target_landmark": port["id"],
            "district": port["district"],
            "difficulty_tier": port["difficulty_tier"],
            "xp": 420 + i * 75,
        })
    for i, mg in enumerate(minigame_stations):
        bespoke_quests.append({
            "id": f"q_{wid}_mg_{i + 1}",
            "category": "minigame_mastery",
            "title": f"Master {mg['name']}",
            "target_landmark": mg["id"],
            "district": mg["district"],
            "difficulty_tier": mg["difficulty_tier"],
            "xp": 180 + i * 25,
        })
    for i, ws in enumerate(workshop_turntables):
        bespoke_quests.append({
            "id": f"q_{wid}_ws_{i + 1}",
            "category": "workshop_craft",
            "title": f"Customize at {ws['name']}",
            "target_landmark": ws["id"],
            "district": ws["district"],
            "difficulty_tier": ws["difficulty_tier"],
            "xp": 210 + i * 30,
        })
    for i in range(4):
        bespoke_quests.append({
            "id": f"q_{wid}_eco_comp_{i + 1}",
            "category": "ecology_and_companions",
            "title": f"{districts[i]} Frontier Patrol with {companion_camps[i]['companions'][0]['name']}",
            "target_landmark": ecology_herd_spawns[i]["id"],
            "district": districts[i],
            "difficulty_tier": ecology_herd_spawns[i]["difficulty_tier"],
            "xp": 260 + i * 40,
        })

    # 14. 50 Unique Themed Items & Blueprints strictly mapped along Radial Risk-Reward Pyramid
    item_nouns = spec["item_nouns_10"]
    item_prefixes = spec["item_prefixes_5"]
    hub_ints = walkable_interiors[:2]
    mid_ints = walkable_interiors[2:8]
    mid_ports = [dungeon_boss_portals[1], dungeon_boss_portals[2]]
    out_ports = [dungeon_boss_portals[0], dungeon_boss_portals[3], dungeon_boss_portals[4], dungeon_boss_portals[5]]
    pantheon_ports = [dungeon_boss_portals[0], dungeon_boss_portals[5]]

    bespoke_items: list[dict[str, Any]] = []
    for i in range(50):
        pfx = item_prefixes[i // 10]
        noun = item_nouns[i % 10]
        rarity = _RARITY_PYRAMID_50[i]
        rrank = _RARITY_RANK[rarity]
        if rarity == "common":
            src = hub_ints[i % len(hub_ints)] if i < 12 else mid_ints[i % len(mid_ints)]
        elif rarity == "uncommon":
            src = mid_ints[i % len(mid_ints)]
        elif rarity == "rare":
            src = mid_ports[i % len(mid_ports)]
        elif rarity == "epic":
            src = out_ports[i % len(out_ports)]
        elif rarity == "legendary":
            src = out_ports[i % len(out_ports)]
        else:
            src = pantheon_ports[i % len(pantheon_ports)]
        bespoke_items.append({
            "id": f"{wid}_item_{i + 1:02d}",
            "name": f"{pfx} {noun}",
            "rarity": rarity,
            "rarity_rank": rrank,
            "difficulty_tier": src.get("difficulty_tier", rrank),
            "drop_pos": src["pos"],
            "slot": ("weapon", "armor", "cosmetic", "blueprint", "consumable")[i % 5],
            "source_landmark": src["id"],
        })

    return {
        "schema": "cereworld.world_feature_placement.v3_aaa_topology",
        "world_id": wid,
        "title": title,
        "arrival_origin": o,
        "traversal_speed_mps": traversal_speed_mps,
        "world_radius_m": round(115.0 * s_out, 2),
        "districts": list(districts),
        "theme_palette": pal,
        "road_network": road_network,
        "macro_landmarks": macro_landmarks,
        "meso_ridges": meso_ridges,
        "walkable_interiors": walkable_interiors,
        "shatterables": shatterables,
        "mutation_landmarks": mutation_landmarks,
        "mutation_landmark": mutation_landmarks[0],  # backward-compat alias
        "traversal_anchors": traversal_anchors,
        "minigame_stations": minigame_stations,
        "minigame_station": minigame_stations[0],  # backward-compat alias
        "workshop_turntables": workshop_turntables,
        "workshop_turntable": workshop_turntables[0],  # backward-compat alias
        "dungeon_boss_portals": dungeon_boss_portals,
        "dungeon_boss_portal": dungeon_boss_portals[0],  # backward-compat alias
        "commerce_social_kiosks": commerce_social_kiosks,
        "ecology_herd_spawns": ecology_herd_spawns,
        "async_signposts": async_signposts,
        "companion_camps": companion_camps,
        "companion_camp": companion_camps[0],  # backward-compat alias
        "cold_open_beacon": cold_open_beacon,
        "creator_sdk_terminals": creator_sdk_terminals,
        "bespoke_items": bespoke_items,
        "bespoke_quests": bespoke_quests,
    }


def _gen_interiors(names: list[str], npcs: list[str], greeting_tpl: str) -> list[tuple[str, str, str]]:
    return [(names[i], npcs[i], greeting_tpl.format(place=names[i], npc=npcs[i])) for i in range(16)]


def _gen_companions(entries: list[tuple[str, str, str]]) -> list[dict[str, str]]:
    return [{"name": n, "role": r, "banter": b} for n, r, b in entries]


def _gen_signposts(world_title: str, base_hints: list[str], districts: tuple[str, str, str, str]) -> list[str]:
    out = list(base_hints)
    idx = 0
    while len(out) < 20:
        d = districts[idx % 4]
        out.append(f"[{d}] Ghost marker #{idx + 1}: Explore {world_title}'s {d} ring for hidden dungeons, breakables & traversal chains!")
        idx += 1
    return out[:20]


def _build_all_placements() -> dict[str, dict[str, Any]]:
    specs = [
        {
            "world_id": "aethergate_frontier",
            "title": "Aethergate Frontier",
            "arrival_origin": [0.0, 0.0, 0.0],
            "districts": ("Sanctum Plaza", "Aqueduct Basin", "Sable Ridge", "Sky-Citadel Heights"),
            "palette": {"primary": "#1e3a5f", "accent": "#f59e0b", "wood": "#7c4a21", "stone": "#3b4252", "emissive": "#38bdf8"},
            "interiors_16": _gen_interiors(
                ["Sable's Runic Forge", "Aethergate Tavern Hearth", "Aqueduct Apothecary", "Windwright Glider Loft",
                 "Cartographer's Observatory", "Guildmaster's Map Hall", "Sky-Glass Jeweler", "Old Mill Bakery",
                 "Warden Barracks Armory", "Herbalist Conservatory", "Clockwork Bell Foundry", "Rivergate Boathouse",
                 "Smuggler's Stone Cellar", "Archivist Scriptorium", "Pilgrim Lantern Chapel", "Citadel Gate Watchhouse"],
                ["Master Sable", "Innkeeper Lyra", "Alchemist Doren", "Glider-Smith Kael",
                 "Astronomer Selene", "Marshal Garrick", "Jeweler Orla", "Baker Tomas",
                 "Quartermaster Brynn", "Botanist Elowen", "Bellfounder Ivo", "Ferryman Corin",
                 "Broker Vex", "Scribe Alaric", "Keeper Maren", "Captain Roland"],
                "Welcome to {place}! I'm {npc} — the aqueduct winds carry new trials across the frontier.",
            ),
            "shatter_kinds": ("crate", "urn"),
            "shatter_elements": ("wind_aether", "ember_spark", "water_mist"),
            "shatter_loots": ("Aether Shard", "Runic Ore", "Skyfire Dust", "Ancient Coin"),
            "mutations_5": [
                ("Aethergate Aqueduct Canal", "aqueduct_water", "Restoring the aqueduct fills the marble channel with flowing sky-water."),
                ("North Windmill Turbine Array", "wind_turbines", "Repaired sails power the entire Sanctum district."),
                ("Sable Ridge Beacon Brazier", "beacon_brazier", "Lighting the mountain beacon pushes back the rift fog."),
                ("Old Bridge Keystone Arch", "bridge_arch", "Rebuilt stonework reconnects the eastern frontier orchards."),
                ("Sky-Citadel Resonance Spire", "resonance_spire", "Harmonic crystals calm the high-altitude stormfront."),
            ],
            "traversal_mode": "glider_updraft",
            "traversal_16": [f"Aether Glider Updraft #{i + 1}" for i in range(16)],
            "minigames_5": [
                ("Frontier Tavern Dice & Cards", "tavern_cards", "Cardsharp of the Gate"),
                ("Aqueduct Arch Archery Range", "archery_range", "Sky-Bow Marksman"),
                ("Glider Ring Time-Trial", "glider_rings", "Thermal Soarer"),
                ("Runic Anvil Rhythm Forge", "anvil_rhythm", "Master Blacksmith"),
                ("Hearth Cider Barrel Roll", "barrel_roll", "Tavern Champion"),
            ],
            "workshops_4": [
                ("Runic Blade Customization Turntable", "weapon"),
                ("Warden Armor & Cape Dye Studio", "cosmetic"),
                ("Gilded Glider Wing Engineering Bay", "vehicle"),
                ("Sky-Glass Relic Engraving Bench", "weapon"),
            ],
            "portals_6": [
                ("Sky-Citadel Legacy Raid", "legacy_raid", "Archon of the Rift"),
                ("Sunken Sluice Mini-Dungeon", "mini_dungeon", "Tide-Stone Golem"),
                ("Wind-Carved Cavern Trial", "mini_dungeon", "Tempest Harpy Matriarch"),
                ("Corsair Airship Boarding Raid", "coop_raid", "Sky-Captain Draven"),
                ("Shattered Belltower Gauntlet", "mini_dungeon", "Echo Knight Valen"),
                ("Aethergate Boss Rush Pantheon", "pantheon", "Pantheon of Eight Winds"),
            ],
            "kiosks_6": ["Frontier Escrow Bazaar", "Aether Wardens Guild Banner", "Sky-Cottage Housing Portal", "Carrier Hawk In-Game Mail", "Citadel Escrow Vault", "Caravan Regional Trade Post"],
            "ecology_10": [
                ("sky_stags", "prey_herd"), ("rift_wolves", "apex_patrol"), ("meadow_hares", "prey_herd"), ("cloud_hawks", "endemic_rare"),
                ("stone_boars", "prey_herd"), ("storm_drakes", "apex_patrol"), ("glow_moths", "endemic_rare"), ("warden_scouts", "turf_squad"),
                ("sky_corsairs", "turf_squad"), ("aqueduct_otters", "prey_herd"),
            ],
            "signposts_20": _gen_signposts("Aethergate Frontier", [
                "Press [Q] near any Wind Spire to ride the glider updraft!",
                "Shatter supply crates near Sable's Forge for Aether Shards.",
                "Parry the Archon's overhead cleave for a 180-damage riposte!",
                "Check all 4 Frontier Companion Camps to assemble your dream 2-NPC squad.",
            ], ("Sanctum Plaza", "Aqueduct Basin", "Sable Ridge", "Sky-Citadel Heights")),
            "companions_8": _gen_companions([
                ("Vaelen the Scout", "Ranger", "Rift wolves hunt near the aqueduct at dusk — stay sharp."),
                ("Talia the Arcanist", "Spellblade", "Keep your glider waxed and your wards charged."),
                ("Bramwell Ironfoot", "Shieldbearer", "I've guarded these gates twenty winters and never lost a comrade."),
                ("Nadia Swiftwind", "Wind-Dancer", "Why walk the canyon road when the updraft carries you?"),
                ("Corvus Ashblade", "Duelist", "Watch the shoulder drop — that's your parry window."),
                ("Isolde the Mender", "Cleric", "Warm hearth tea restores more than just stamina."),
                ("Fennick Tinker", "Artificer", "Give me three runic gears and I'll double your zip speed."),
                ("Rowan of the Spire", "Chronomancer", "Every choice you make echoes across all five Acts."),
            ]),
            "cold_open_mode": "skybridge_glider_drop",
            "item_prefixes_5": ("Frontier", "Runic", "Skyfire", "Warden", "Archon"),
            "item_nouns_10": ("Greatsword", "Cloak", "Glider", "Lantern", "Cider", "Compass", "Gauntlets", "Signet", "Bow", "Crown"),
        },
        {
            "world_id": "neon_harbor",
            "title": "Neon Harbor",
            "arrival_origin": [0.0, 0.0, 0.0],
            "districts": ("Rainy Pier", "Chrome Alley", "Skybridge Deck", "Syndicate Docks"),
            "palette": {"primary": "#0f172a", "accent": "#f43f5e", "wood": "#334155", "stone": "#1e293b", "emissive": "#06b6d4"},
            "interiors_16": _gen_interiors(
                ["Kuro's Midnight Ramen", "Dr. Sera's Chrome Clinic", "Holo-Vinyl Record Lounge", "Pier 13 Netrunner Cafe",
                 "Saito's Katana Foundry", "Black-Market Cyber Deck", "Neon Laundromat Hideout", "Harbor Dispatch Control",
                 "Skybridge Synth Bar", "Drone Repair Bay 04", "Subway Capsule Hotel", "Bounty Fixer's Booth",
                 "Encrypted Data Pawnshop", "Rain-Glass Tea House", "Dockyard Freight Office", "Penthouse VIP Club"],
                ["Chef Kuro", "Dr. Sera Vance", "DJ Mira", "Operator Zero",
                 "Master Saito", "Fixer Dante", "Mina Park", "Commander Vance",
                 "Bartender Echo", "Tech-Lead Riku", "Concierge Yuna", "Broker Kaz",
                 "Appraiser Sol", "Hostess Aya", "Foreman Briggs", "Lady Kestrel"],
                "Step out of the acid rain into {place}. I'm {npc} — got work if your chrome is calibrated.",
            ),
            "shatter_kinds": ("neon_barrel", "crate"),
            "shatter_elements": ("emp_rain_shock", "plasma_arc", "cryo_vent"),
            "shatter_loots": ("Cyber Conduit Cell", "Optic Chip", "Neon Battery", "Data Shard"),
            "mutations_5": [
                ("Harbor Skyline Neon Relay", "neon_power_grid", "Restoring power relays lifts the Harbor blackout and ignites the skyline."),
                ("Pier 13 Hologram Billboard Array", "holo_billboards", "Reclaimed billboards broadcast community art across the bay."),
                ("Rainwater Filtration Arch", "hydro_purifier", "Clearing the acid rain reveals crisp starlight reflections."),
                ("Skybridge Maglev Rail Hub", "maglev_rail", "Restored rail power unlocks rapid aerial transit."),
                ("Syndicate Comms Spire", "comms_spire", "Freeing the tower brings live synth radio to every alley."),
            ],
            "traversal_mode": "grapple_hook",
            "traversal_16": [f"Skybridge Grapple Pylon #{i + 1}" for i in range(16)],
            "minigames_5": [
                ("Retro Synthwave Arcade Cabinet", "retro_arcade", "Neon High-Score Phantom"),
                ("Drone Slalom Race Gate", "drone_slalom", "Harbor Ace Pilot"),
                ("Cyber-Deck Breach Cipher", "hack_cipher", "Zero-Day Ghost"),
                ("Ramen Rush Speed-Serve", "ramen_rush", "Midnight Noodle Legend"),
                ("Rooftop Neon Parkour Dash", "parkour_dash", "Skybridge Runner"),
            ],
            "workshops_4": [
                ("Cyber-Katana & Rig Turntable", "weapon"),
                ("Holo-Jacket & Visor Style Bay", "cosmetic"),
                ("Hover-Bike & Coupe Neon Paint Bay", "vehicle"),
                ("Optic Implant Calibration Bench", "weapon"),
            ],
            "portals_6": [
                ("Syndicate Data-Vault Legacy Raid", "legacy_raid", "Chrome Oni MK-IV"),
                ("Flooded Subway Line Mini-Dungeon", "mini_dungeon", "Volt-Hound Alpha"),
                ("Container Yard Mech Hangar", "mini_dungeon", "Cargo-Titan X9"),
                ("Skybridge Penthouse Heist", "coop_raid", "Director Kurogane"),
                ("Black-Ice Server Core", "mini_dungeon", "Daemon Overmind"),
                ("Neon Harbor Boss Rush Pantheon", "pantheon", "Chrome Syndicate Eight"),
            ],
            "kiosks_6": ["Undergrid Escrow Exchange", "Netrunner Guild Terminal", "Penthouse Loft Portal", "Encrypted Holo-Mail Drop", "Syndicate Escrow Vault", "Dockside Black-Market Trade"],
            "ecology_10": [
                ("courier_drones", "prey_herd"), ("rogue_stalkers", "apex_patrol"), ("alley_cats", "endemic_rare"), ("neon_gulls", "prey_herd"),
                ("maintenance_bots", "prey_herd"), ("cyber_hounds", "apex_patrol"), ("holo_koi", "endemic_rare"), ("civic_mesh_guard", "turf_squad"),
                ("kuro_syndicate", "turf_squad"), ("harbor_skiffs", "prey_herd"),
            ],
            "signposts_20": _gen_signposts("Neon Harbor", [
                "Hit [Q] toward any Cyan Skybridge Pylon to grapple across rooftops!",
                "Shatter Neon EMP Barrels in rain puddles for chain-shock bonus!",
                "Duck inside Kuro's Midnight Ramen to hear the indoor rain reverb.",
                "Customize your monomolecular blade at Saito's Katana Turntable.",
            ], ("Rainy Pier", "Chrome Alley", "Skybridge Deck", "Syndicate Docks")),
            "companions_8": _gen_companions([
                ("Jinx-09", "Netrunner", "Just hijacked three syndicate billboards to show your combo streak."),
                ("Ren Takahashi", "Street Samurai", "Less graffiti, Jinx — watch the skybridge sniper lanes."),
                ("Nyx Volkov", "Infiltrator", "Rain masks footsteps; use the puddles for EMP chains."),
                ("Taro 'Sparks' Sato", "Drone Tech", "My micro-drones already mapped all six vault security doors."),
                ("Vesper Lin", "Cyber-Medic", "Step into my nanite field if your shields dip below thirty."),
                ("Dexter Cole", "Heavy Gunner", "EMP barrels make my favorite sound in this whole city."),
                ("Kira Vance", "Scout", "Sixteen grapple anchors — you barely need to touch the pavement."),
                ("Oracle-7", "Synth Bard", "Every district shifts the bassline when tension spikes."),
            ]),
            "cold_open_mode": "rooftop_grapple_drop",
            "item_prefixes_5": ("Harbor", "Chrome", "Monofilament", "Syndicate", "Cyber-Oni"),
            "item_nouns_10": ("Katana", "Holo-Jacket", "EMP Cell", "Tonkotsu", "Visor", "Deck Chip", "Grapple", "Mantle", "Blaster", "Core"),
        },
        {
            "world_id": "zen_sanctuary",
            "title": "Zen Sanctuary",
            "arrival_origin": [0.0, 0.0, 0.0],
            "districts": ("Koi Terrace", "Mist Bamboo Grove", "Bell Shrine Ridge", "Cloud Waterfall"),
            "palette": {"primary": "#1f3a2e", "accent": "#f472b6", "wood": "#854d0e", "stone": "#475569", "emissive": "#fb7185"},
            "interiors_16": _gen_interiors(
                ["Koi Terrace Tea Pavilion", "Cloud Bell Meditation Shrine", "Bamboo Calligraphy Studio", "Silk Haori Loom House",
                 "Cedar Bathhouse Sanctuary", "Origami Lantern Workshop", "Mountain Herbal Dispensary", "Koto & Flute Conservatory",
                 "Stone-Garden Tea Cellar", "Kite-Maker's Loft", "Moonbridge Boathouse", "Scroll Keeper's Library",
                 "Pottery Kiln Courtyard", "Misty Pine Hermitage", "Blossom Bakery & Mochi Hall", "Summit Torii Watchtower"],
                ["Master Haruto", "Priestess Mei", "Sensei Kenji", "Weaver Akiko",
                 "Keeper Daichi", "Artisan Hana", "Herbalist Suki", "Maestro Ren",
                 "Hostess Chiyo", "Windsmith Toshi", "Boatman Jin", "Scholar Fumiko",
                 "Potter Naoki", "Hermit Takeshi", "Baker Yumi", "Warden Ayame"],
                "Peace be upon your steps in {place}. I am {npc}; take a breath and listen to the cedar wind.",
            ),
            "shatter_kinds": ("urn", "crate"),
            "shatter_elements": ("blossom_gust", "water_ripple", "incense_spark"),
            "shatter_loots": ("Jade Tea Seal", "Sakura Petal", "Bamboo Flute Reed", "Lacquer Charm"),
            "mutations_5": [
                ("Grand Sakura Blossom Tree", "sakura_bloom", "Community harmony blooms the central sakura canopy in glowing petals."),
                ("Lantern Promenade Bridge", "lantern_bridge", "Floating paper lanterns illuminate the moonlit koi pond."),
                ("Cloud Waterfall Shrine Bell", "shrine_bell", "Resonant bronze chimes clear the summit mist."),
                ("Terrace Bamboo Wind-Chime Arch", "wind_chimes", "Swaying chimes harmonize with the mountain breeze."),
                ("Moon-Mirror Garden Pool", "mirror_pool", "Still crystal water reflects the constellations above."),
            ],
            "traversal_mode": "kite_glide",
            "traversal_16": [f"Bamboo Wind Gate #{i + 1}" for i in range(16)],
            "minigames_5": [
                ("Golden Koi Fishing Pier", "koi_fishing", "Still-Water Angler"),
                ("Bamboo Strike Timing Stand", "bamboo_strike", "Calm Blade Master"),
                ("Haiku Reflection Bench", "haiku_craft", "Mountain Poet"),
                ("Origami Kite Gliding Course", "kite_course", "Sky-Silk Weaver"),
                ("Tea Ceremony Harmony Pour", "tea_ceremony", "Grand Tea Master"),
            ],
            "workshops_4": [
                ("Silk Haori & Flute Craft Turntable", "cosmetic"),
                ("Katana & Naginata Lacquer Forge", "weapon"),
                ("Paper Kite & Glider Paint Loom", "vehicle"),
                ("Ceramic Tea-Set & Charm Kiln", "cosmetic"),
            ],
            "portals_6": [
                ("Mist-Peak Spirit Trial Legacy Raid", "legacy_raid", "Kitsune of the Nine Bells"),
                ("Mossy Bamboo Hollow Dungeon", "mini_dungeon", "Jade Boar Guardian"),
                ("Sunken Koi Grotto Trial", "mini_dungeon", "Lotus Serpent Spirit"),
                ("Thunder-Bell Pagoda Raid", "coop_raid", "Raijin Drum-Keeper"),
                ("Mirror-Fog Shrine Maze", "mini_dungeon", "Shadow Crane Master"),
                ("Zen Sanctuary Boss Rush Pantheon", "pantheon", "Nine Mountain Spirits"),
            ],
            "kiosks_6": ["Sanctuary Artisan Exchange", "Lantern Circle Guild Hall", "Hillside Tea-House Portal", "Origami Crane Mail Post", "Jade Vault Escrow", "Terrace Tea Trade Stall"],
            "ecology_10": [
                ("golden_koi_deer", "prey_herd"), ("mist_foxes", "apex_patrol"), ("paper_cranes", "endemic_rare"), ("terrace_koi", "prey_herd"),
                ("bamboo_macaques", "prey_herd"), ("cloud_leopards", "apex_patrol"), ("sakura_fireflies", "endemic_rare"), ("lantern_monks", "turf_squad"),
                ("bamboo_ronin", "turf_squad"), ("waterfall_herons", "prey_herd"),
            ],
            "signposts_20": _gen_signposts("Zen Sanctuary", [
                "Press [Q] at any Bamboo Wind Gate to catch the kite-gliding breeze.",
                "Fish at the Golden Koi Pier when the dusk lanterns turn on.",
                "Walk inside the Tea Pavilion for warm wooden indoor acoustics.",
                "Test your composure at the Bamboo Strike and Haiku Reflection benches.",
            ], ("Koi Terrace", "Mist Bamboo Grove", "Bell Shrine Ridge", "Cloud Waterfall")),
            "companions_8": _gen_companions([
                ("Sora the Flute-Keeper", "Bard", "The bamboo bends in rhythm with the waterfall."),
                ("Kazuo the Stonecutter", "Guardian", "A steady stance outlasts any storm."),
                ("Aoi the Kite-Runner", "Scout", "Catch the ridge thermal and you can cross the whole valley!"),
                ("Kenzo the Tea-Monk", "Healer", "Matcha poured with patience mends any wound."),
                ("Hina Blossom-Blade", "Duelist", "Parry like water yielding to stone."),
                ("Tetsuo Bell-Bearer", "Paladin", "One strike of the shrine bell scatters every illusion."),
                ("Midori Calligrapher", "Mage", "My ink seals bind spirits without spilling blood."),
                ("Ryo the Angler", "Ranger", "The golden koi only rises when your footsteps are silent."),
            ]),
            "cold_open_mode": "sakura_kite_glide",
            "item_prefixes_5": ("Cedar", "Jade", "Blossom", "Moonlit", "Nine-Bell"),
            "item_nouns_10": ("Haori", "Flute", "Fishing Rod", "Tea Seal", "Lantern", "Kite", "Katana", "Fan", "Incense", "Mask"),
        },
        {
            "world_id": "sunset_speedway",
            "title": "Sunset Speedway",
            "arrival_origin": [4.6, 0.0, 8.2],
            "districts": ("Pit Lane Plaza", "Coastal Hairpins", "Solar Viaduct", "Canyon Drift Bowl"),
            "palette": {"primary": "#451a03", "accent": "#fb923c", "wood": "#9a3412", "stone": "#334155", "emissive": "#facc15"},
            "interiors_16": _gen_interiors(
                ["Apex GT Pit Garage", "Sunset Paddock VIP Lounge", "Carbon Aero Wind-Tunnel", "Coastal Tire & Alignment Bay",
                 "Race Telemetry Control Tower", "Vintage Muscle Showroom", "Sunset Diner & Milkshake Bar", "Driver Briefing Auditorium",
                 "Nitro Fuel Chemistry Lab", "Broadcast Commentary Booth", "Trophy Hall of Speed", "Custom Decal Vinyl Studio",
                 "Canyon Drift Clubhouse", "Beachfront Surf & Moto Shop", "Midnight Street-Spec Garage", "Grand Prix Winners' Podium"],
                ["Chief Mechanic Cruz", "Race Director Elena", "Aero Lead Devon", "Tire Tech Mateo",
                 "Telemetry Ops Priya", "Collector Victor", "Chef Bonnie", "Steward Marcus",
                 "Fuel Engineer Zane", "Commentator Max", "Curator Sofia", "Artist Chloe",
                 "Drift King Ken", "Surfer Kai", "Tuner Axel", "Champion Valentina"],
                "Engines warm in {place}! I'm {npc} — let's shave two seconds off your best lap.",
            ),
            "shatter_kinds": ("crate", "neon_barrel"),
            "shatter_elements": ("rubber_spark", "nitro_burst", "solar_flare"),
            "shatter_loots": ("Nitro Octane Canister", "Apex XP Token", "Carbon Bolt", "Turbo Voucher"),
            "mutations_5": [
                ("Sunset Grandstand Victory Arch", "speedway_arch_lights", "Community lap milestones ignite the golden stadium lights."),
                ("Solar Viaduct Boost Strip", "boost_strip", "Repaired solar panels charge every driver's nitro bar."),
                ("Coastal Lighthouse Beacon", "lighthouse", "Guiding sunset beam lights up the ocean hairpins."),
                ("Canyon Fireworks Launch Deck", "fireworks_deck", "Podium victories launch synchronized golden fireworks."),
                ("Pit Lane Giant LED Leaderboard", "led_board", "Displays live global ghost-lap records in 3D."),
            ],
            "traversal_mode": "nitro_drift_boost",
            "traversal_16": [f"Nitro Apex Boost Ring #{i + 1}" for i in range(16)],
            "minigames_5": [
                ("Apex Cone Gymkhana Arena", "cone_gymkhana", "Drift Sovereign"),
                ("Coastal Speed-Trap Dash", "speed_trap", "Mach Sunset Driver"),
                ("Canyon Danger-Sign Jump", "danger_jump", "Airborne Legend"),
                ("Pit-Stop 3-Second Tire Swap", "pit_rhythm", "Fastest Crew Chief"),
                ("Hairpin Drift-Score Chain", "drift_zone", "Tire-Smoke Artist"),
            ],
            "workshops_4": [
                ("3D Vehicle Livery & Aero Paint Bay", "vehicle"),
                ("Suspension & Gear-Ratio Dyno Bench", "vehicle"),
                ("Racing Suit & Helmet Visor Studio", "cosmetic"),
                ("Carbon Wing & Rim Forge Turntable", "vehicle"),
            ],
            "portals_6": [
                ("Midnight Grand Prix Legacy Cup", "legacy_raid", "Phantom Apex GT-R"),
                ("Volcano Switchback Time-Trial", "mini_dungeon", "Magma Drift Boss"),
                ("Solar Viaduct Night Sprint", "mini_dungeon", "Neon Interceptor V12"),
                ("4-Car Co-Op Endurance Relay", "coop_raid", "Iron-Tire Syndicate"),
                ("Canyon Fog Touge Duel", "mini_dungeon", "Silver Comet RX"),
                ("Speedway Champions Boss Pantheon", "pantheon", "Eight Track Legends"),
            ],
            "kiosks_6": ["Paddock Parts Auction", "Drift Club Guild Garage", "Personal 6-Car Garage Portal", "Sponsor Payout Mail Desk", "Grand Prix Escrow Vault", "Swap-Meet Rim Trade Post"],
            "ecology_10": [
                ("pace_drones", "prey_herd"), ("intercept_racers", "apex_patrol"), ("coastal_pelicans", "endemic_rare"), ("camera_choppers", "prey_herd"),
                ("pit_bots", "prey_herd"), ("canyon_hawks", "apex_patrol"), ("sunset_flamingos", "endemic_rare"), ("apex_drift_club", "turf_squad"),
                ("coastal_gt_works", "turf_squad"), ("beach_buggies", "prey_herd"),
            ],
            "signposts_20": _gen_signposts("Sunset Speedway", [
                "Hit [Q] entering any hairpin for Nitro Drift Boost + haptic curb feedback!",
                "Customize pearlescent paint & GT3 aero wings at the 3D Livery Bay.",
                "Smash trackside Octane Crates to refuel boost and earn XP!",
                "Beat the glowing Ghost Lap marker along the Coastal Viaduct.",
            ], ("Pit Lane Plaza", "Coastal Hairpins", "Solar Viaduct", "Canyon Drift Bowl")),
            "companions_8": _gen_companions([
                ("Mateo Vega", "Drift Spotter", "Late apex on turn three — let the rear tires sing!"),
                ("Hana Sato", "Aero Engineer", "Keep the GT3 wing angled and you'll hold 180mph through the sweep."),
                ("Rico Mendez", "Pit Chief", "Fresh slicks in two point four seconds, guaranteed."),
                ("Sienna Brooks", "Rally Navigator", "Crest into left-four, don't cut the canyon curb!"),
                ("Luca Moretti", "Engine Tuner", "Twin-turbo spool is dialed right to the redline."),
                ("Jada Cole", "Stunt Driver", "Line up the Danger Sign ramp at full nitro!"),
                ("Viktor Novak", "Telemetry Analyst", "Your ghost lap gained 0.4s in sector two."),
                ("Carmen Cruz", "DJ & Host", "Sunset synthwave kicks in the second you hit fifth gear!"),
            ]),
            "cold_open_mode": "cargo_airdrop_drive",
            "item_prefixes_5": ("Paddock", "Apex", "Carbon", "Solar-Flare", "Phantom"),
            "item_nouns_10": ("Paint Coat", "GT3 Wing", "Nitro Cell", "Slick Tires", "Gloves", "Helmet", "Turbo Kit", "Rim Set", "Exhaust", "Chassis"),
        },
        {
            "world_id": "sunken_catacombs",
            "title": "Sunken Catacombs",
            "arrival_origin": [0.0, 0.0, 0.0],
            "districts": ("Flooded Nave", "Obsidian Vault", "Bone Aqueduct", "Abyssal Altar"),
            "palette": {"primary": "#1c1917", "accent": "#f97316", "wood": "#57534e", "stone": "#292524", "emissive": "#a855f7"},
            "interiors_16": _gen_interiors(
                ["Torchbearer Base Camp", "Obsidian Relic Vault", "Alchemist Oil-Flask Alcove", "Drowned Knight's Chapel",
                 "Scribe's Bone Archive", "Crypt Smithy Brazier Room", "Flooded Cistern Lockhouse", "Warden's Iron Gatehouse",
                 "Glowing Mycelium Cavern", "Sarcophagus Gallery", "Runic Seal Chamber", "Smuggler's Dive Grotto",
                 "Echoing Choir Crypt", "Bell-Diver's Gear Room", "Cursed Treasure Antechamber", "Abyssal Sanctum Vestibule"],
                ["Warden Orin", "Archivist Nessa", "Alchemist Vane", "Paladin Cedric",
                 "Lorekeeper Sibyl", "Forgemaster Gorr", "Lockkeeper Thal", "Captain Halvard",
                 "Mycologist Fen", "Curator Morwen", "Runesmith Kaelen", "Diver Rourke",
                 "Cantor Elara", "Mechanic Brigg", "Appraiser Drusilla", "Oracle Nyssa"],
                "Keep your torch steady inside {place}. I am {npc} — listen closely to the cavern reverb.",
            ),
            "shatter_kinds": ("urn", "crate"),
            "shatter_elements": ("oil_fire_ignite", "void_pulse", "water_splash"),
            "shatter_loots": ("Obsidian Relic Shard", "Alchemist Oil", "Crypt Coin", "Rune Fragment"),
            "mutations_5": [
                ("Abyssal Rift Seal Obelisk", "rift_seal_crystal", "Purifying the obelisk calms the flooded catacombs and unveils alcoves."),
                ("Grand Nave Brazier Ring", "nave_braziers", "Twelve lit iron braziers banish shadow ambushers."),
                ("Cistern Floodgate Wheel", "floodgate", "Lowering the water reveals dry shortcut bridges."),
                ("Runic Choir Resonance Pillar", "choir_pillar", "Restored acoustics weaken boss shields across the crypt."),
                ("Obsidian Vault Star-Lens", "star_lens", "Channels surface shafts of light deep into the altar."),
            ],
            "traversal_mode": "swim_dive_dash",
            "traversal_16": [f"Abyssal Dive & Ledge Ring #{i + 1}" for i in range(16)],
            "minigames_5": [
                ("Runic Crypt Seal Pedestal", "crypt_runes", "Keeper of the Sunken Seal"),
                ("Brazier Torch-Light Sprint", "torch_sprint", "Flame-Bearer"),
                ("Cavern Echo Bell Puzzle", "echo_bells", "Abyssal Listener"),
                ("Relic Scale Weight Trial", "relic_scale", "Vault Appraiser"),
                ("Parry Dummy Riposte Arena", "parry_trial", "Iron Reflex Delver"),
            ],
            "workshops_4": [
                ("Obsidian Weapon & Shield Anvil", "weapon"),
                ("Delver Cloak & Lantern Dye Bench", "cosmetic"),
                ("Alchemist Oil & Elixir Cauldron", "weapon"),
                ("Relic Gem-Socket Pedestal", "weapon"),
            ],
            "portals_6": [
                ("Abyssal Throne Legacy Raid", "legacy_raid", "Malakor the Drowned King"),
                ("Flooded Cistern Mini-Dungeon", "mini_dungeon", "Mire-Leviathan Spawn"),
                ("Bone-Choir Catacomb Trial", "mini_dungeon", "Wailing Cantor"),
                ("Obsidian Furnace Co-Op Raid", "coop_raid", "Cinder-Warden Golem"),
                ("Shadow-Vault Gauntlet", "mini_dungeon", "Veiled Assassin"),
                ("Catacombs Boss Rush Pantheon", "pantheon", "Eight Abyssal Lords"),
            ],
            "kiosks_6": ["Crypt Relic Auction", "Delvers Guild Banner", "Sanctum Vault Housing Portal", "Lantern-Runner Mail Post", "Obsidian Escrow Vault", "Relic Broker Trade Stall"],
            "ecology_10": [
                ("glow_beetles", "prey_herd"), ("crypt_wyrms", "apex_patrol"), ("cavern_moths", "endemic_rare"), ("blind_cave_fish", "prey_herd"),
                ("bone_crawlers", "prey_herd"), ("shadow_stalkers", "apex_patrol"), ("crystal_slimes", "endemic_rare"), ("relic_scholars", "turf_squad"),
                ("obsidian_cult", "turf_squad"), ("lantern_bats", "prey_herd"),
            ],
            "signposts_20": _gen_signposts("Sunken Catacombs", [
                "Use Visual Sound Radar [V] to detect wall-occluded ambushes!",
                "Shatter Crypt Urns to uncover Obsidian Relic Shards & lore.",
                "Ignite oil slicks near braziers for massive elemental chain damage!",
                "Parry Malakor's Phase-2 shockwave when the violet ring flashes.",
            ], ("Flooded Nave", "Obsidian Vault", "Bone Aqueduct", "Abyssal Altar")),
            "companions_8": _gen_companions([
                ("Bram the Torchbearer", "Paladin", "Stay inside my lantern radius — shadows shift fast down here."),
                ("Vespera", "Shadow Rogue", "Let me scout ahead while Bram lights up every trap."),
                ("Gideon Stonehelm", "Tank", "My tower shield eats Malakor's cleaves for breakfast."),
                ("Lyris the Exorcist", "Cleric", "Silver bells disrupt every void chant in this vault."),
                ("Theron Ash-Alchemist", "Pyromancer", "One oil flask plus one spark clears the whole hallway."),
                ("Mireille Deep-Diver", "Ranger", "I mapped all sixteen underwater swim currents myself."),
                ("Dorian Rune-Carver", "Arcanist", "Touch the obelisk runes in ascending pitch order."),
                ("Seraphina", "Spellblade", "Deliberate heavy swings break obsidian armor cleanly."),
            ]),
            "cold_open_mode": "crypt_descent_plunge",
            "item_prefixes_5": ("Delver", "Iron-Brazier", "Runic", "Obsidian", "Drowned-King"),
            "item_nouns_10": ("Cleaver", "Aegis", "Relic Shard", "Fire Flask", "Mantle", "Lantern", "Gauntlets", "Chalice", "Halberd", "Signet"),
        },
        {
            "world_id": "taste_arena",
            "title": "Taste Arena",
            "arrival_origin": [0.0, 0.0, 0.0],
            "districts": ("Hearth Colosseum", "Spice Bazaar", "Orchard Deck", "Tasting Gallery"),
            "palette": {"primary": "#3b1725", "accent": "#f59e0b", "wood": "#92400e", "stone": "#44403c", "emissive": "#fb7185"},
            "interiors_16": _gen_interiors(
                ["Grand Master Pantry", "Critics' Tasting Gallery", "Saffron & Chili Emporium", "Artisan Espresso Roastery",
                 "Wood-Fired Sourdough Bakery", "Damascus Cutlery Forge", "Patisserie Frost Kitchen", "Fermentation Barrel Cellar",
                 "Night-Market Wok Pavilion", "Sommelier Vintage Vault", "Orchard Honey & Herb Barn", "Chocolate Tempering Studio",
                 "Sushi & Sashimi Counter", "Truffle Forager's Lodge", "Live Culinary Broadcast Set", "Golden Ladle Champions Hall"],
                ["Chef Amara", "Sommelier Remy", "Merchant Tariq", "Roaster Mateo",
                 "Baker Ingrid", "Bladesmith Kenzo", "Chef Yuki", "Master Henrik",
                 "Chef Lin", "Curator Camille", "Beekeeper Rosa", "Chocolatier Pierre",
                 "Itamae Haru", "Forager Bruno", "Producer Nina", "Judge Auguste"],
                "Step into {place} and smell that aroma! I'm {npc} — ready to craft a 5-star masterpiece?",
            ),
            "shatter_kinds": ("crate", "urn"),
            "shatter_elements": ("spice_burst", "steam_cloud", "frost_glaze"),
            "shatter_loots": ("Golden Saffron Pod", "Black Truffle", "Volcanic Salt", "Heirloom Spice"),
            "mutations_5": [
                ("Golden Culinary Hearth Spire", "hearth_flame_spire", "Community recipes ignite the grand culinary hearth with warm embers."),
                ("Spice Bazaar Canopy Lights", "bazaar_lights", "Illuminated spice stalls open rare exotic ingredients."),
                ("Orchard Greenhouse Glass Dome", "greenhouse_dome", "Blooming citrus trees replenish fresh arena herbs."),
                ("Tasting Gallery Fountain", "chocolate_fountain", "Celebration fountain flows during arena championships."),
                ("Colosseum Scoreboard Arch", "arena_scoreboard", "Broadcasts live Iron Chef tournament brackets."),
            ],
            "traversal_mode": "spice_spring_leap",
            "traversal_16": [f"Hearth Updraft Spring #{i + 1}" for i in range(16)],
            "minigames_5": [
                ("Flame Wok Rhythm Bar", "wok_rhythm", "Iron Wok Virtuoso"),
                ("Knife-Skills Precision Chop", "knife_chop", "Damascus Blade Artist"),
                ("Blind Taste-Test Trivia", "taste_trivia", "Golden Palate"),
                ("Espresso Latte-Art Pour", "latte_art", "Master Barista"),
                ("Dessert Torch Crème-Brûlée", "torch_timing", "Patisserie Star"),
            ],
            "workshops_4": [
                ("3D Signature Dish & Apron Studio", "cosmetic"),
                ("Damascus Cleaver & Wok Forge", "weapon"),
                ("Food-Truck Livery & Canopy Bay", "vehicle"),
                ("Spice-Blend Alchemy Blending Bench", "cosmetic"),
            ],
            "portals_6": [
                ("Iron Chef Grand Showdown", "legacy_raid", "Grand Maître Ignis"),
                ("Volcanic Chili Pantry Trial", "mini_dungeon", "Scoville Salamander"),
                ("Glacier Patisserie Freezer", "mini_dungeon", "Frost-Meringue Golem"),
                ("4-Chef Co-Op Banquet Rush", "coop_raid", "The Hungry Critic Trio"),
                ("Truffle Forest Foraging Run", "mini_dungeon", "Giant Boar Truffler"),
                ("Taste Arena Boss Rush Pantheon", "pantheon", "Eight Culinary Masters"),
            ],
            "kiosks_6": ["Spice Market Escrow", "Culinary Guild Kitchen", "Private Bistro Housing Portal", "Recipe-Card Mail Post", "Golden Pantry Escrow Vault", "Farmers' Market Trade Stall"],
            "ecology_10": [
                ("forager_sprites", "prey_herd"), ("spice_drakes", "apex_patrol"), ("truffle_pigs", "endemic_rare"), ("orchard_bees", "prey_herd"),
                ("citrus_finches", "prey_herd"), ("pepper_foxes", "apex_patrol"), ("sugar_butterflies", "endemic_rare"), ("guild_of_chefs", "turf_squad"),
                ("street_flavor_crew", "turf_squad"), ("herb_rabbits", "prey_herd"),
            ],
            "signposts_20": _gen_signposts("Taste Arena", [
                "Smash Spice Crates for rare Golden Saffron Pods & Truffles!",
                "Test your rhythm timing at the Flame Wok Bar!",
                "Visit Chef Amara inside the Grand Master Pantry for secret blends.",
                "Combine fire and frost companions for balanced dish combos!",
            ], ("Hearth Colosseum", "Spice Bazaar", "Orchard Deck", "Tasting Gallery")),
            "companions_8": _gen_companions([
                ("Marco the Sous-Chef", "Flambé Striker", "High heat, fast wrist, clean finish!"),
                ("Yuki the Patissier", "Frost Alchemist", "Balance Marco's fire with cool precision."),
                ("Amina Spice-Runner", "Scout", "I know every rare saffron crate in the bazaar."),
                ("Gaston the Baker", "Guardian", "Warm sourdough shields both body and morale."),
                ("Mei-Ling Wok-Master", "Duelist", "Catch the beat and your combo multiplier doubles!"),
                ("Diego Roaster", "Support", "Double espresso gives the whole party a speed boost."),
                ("Clara Sommelier", "Tactician", "Pair the right elemental garnish to break boss armor."),
                ("Hector the Forager", "Ranger", "Follow the truffle pigs into the outer orchard."),
            ]),
            "cold_open_mode": "hearth_colosseum_rush",
            "item_prefixes_5": ("Artisan", "Saffron", "Damascus", "Michelin", "Maître-Ignis"),
            "item_nouns_10": ("Cleaver", "Silk Apron", "Saffron Pod", "Truffle Oil", "Sourdough", "Wok", "Chef Hat", "Spice Box", "Torch", "Ladle"),
        },
        {
            "world_id": "founders_campus",
            "title": "Venture City — Founders Campus",
            "arrival_origin": [0.0, 0.0, 0.0],
            "districts": ("Demo Day Lawn", "Mentor Pod Wing", "Hardware Lab", "Waterfront Boulevard"),
            "palette": {"primary": "#0c2240", "accent": "#38bdf8", "wood": "#78350f", "stone": "#334155", "emissive": "#22d3ee"},
            "interiors_16": _gen_interiors(
                ["Demo Day Auditorium Studio", "Soundproof Mentor Pod Alpha", "Quantum Hardware Fab Lab", "Bayfront Espresso Bar",
                 "Seed Syndicate Investor Lounge", "AI Research War-Room", "Robotics Prototyping Garage", "Design System Atelier",
                 "Podcast & Livestream Studio", "Founder Wellness & Cold-Plunge", "Angel Pitch Boardroom", "Open-Source Library Loft",
                 "Rooftop Sunset Mixer Deck", "Legal & Term-Sheet Clinic", "Growth & Virality Lab", "Unicorn Hall of Builders"],
                ["Host Maya Chen", "Partner Marcus Sterling", "Lab Lead Dr. Raj", "Barista Chloe",
                 "GP Victoria Vance", "Chief Scientist Liam", "Robotics Lead Hannah", "Design VP Julian",
                 "Producer Sam", "Coach Elena", "Angel Investor David", "Maintainer Noor",
                 "Event Host Andre", "Counsel Grace", "Growth Lead Omar", "Founder Legend Alex"],
                "Welcome to {place}! I'm {npc} — let's sharpen your demo and ship to the world.",
            ),
            "shatter_kinds": ("crate", "neon_barrel"),
            "shatter_elements": ("prototype_spark", "laser_grid", "coolant_mist"),
            "shatter_loots": ("Hardware DevKit Chip", "GPU Compute Credit", "Pitch Deck Token", "Seed Voucher"),
            "mutations_5": [
                ("Venture Launch Beacon Tower", "venture_launch_tower", "Community shipped demos illuminate the waterfront Launch Beacon Tower."),
                ("Demo Day Giant 3D Screen", "demo_screen", "Upgraded 8K holographic stage for live founder pitches."),
                ("Bayfront Solar Marina", "solar_marina", "Powers autonomous electric shuttles along the waterfront."),
                ("Open-Source Monument Wall", "contributor_wall", "Etches every shipped creator's name in glowing glass."),
                ("Campus Sky-Bridge Promenade", "sky_promenade", "Links the Hardware Lab directly to the Rooftop Deck."),
            ],
            "traversal_mode": "sky_zip_rail",
            "traversal_16": [f"Campus Sky-Zip Pylon #{i + 1}" for i in range(16)],
            "minigames_5": [
                ("Startup Pitch Trivia Podium", "pitch_trivia", "Unicorn Strategist"),
                ("60-Second Elevator Pitch Sprint", "pitch_sprint", "Demo Day Closer"),
                ("GPU Kernel Latency Puzzle", "kernel_puzzle", "Systems Optimizer"),
                ("EV Waterfront Slalom Course", "ev_slalom", "Bayfront Cruiser"),
                ("Bug-Squash Production Fire-Drill", "bug_squash", "Zero-Downtime Hero"),
            ],
            "workshops_4": [
                ("3D Hardware Prototype & EV Studio", "vehicle"),
                ("Founder Merch & Hoodie Atelier", "cosmetic"),
                ("Holographic Pitch Stage Designer", "cosmetic"),
                ("Robotics Drone & Rig Bench", "weapon"),
            ],
            "portals_6": [
                ("Series-A Pitch-Off Legacy Arena", "legacy_raid", "The Skeptical Mega-VC"),
                ("Production Outage War-Room", "mini_dungeon", "Cascading Latency Hydra"),
                ("Patent Troll Labyrinth", "mini_dungeon", "Legacy Monolith Bot"),
                ("4-Founder Hackathon Co-Op Sprint", "coop_raid", "Deadline Clock Titan"),
                ("Scale-to-1M Load-Test Chamber", "mini_dungeon", "Thundering Herd Swarm"),
                ("Venture City Boss Rush Pantheon", "pantheon", "Eight Unicorn Trials"),
            ],
            "kiosks_6": ["Founder Swag & Equity Exchange", "Builders Syndicate Hall", "Founder Penthouse Portal", "Investor Intro Mail Desk", "Term-Sheet Escrow Vault", "Hardware Parts Trade Post"],
            "ecology_10": [
                ("delivery_bots", "prey_herd"), ("pitch_sharks", "apex_patrol"), ("bay_seagulls", "endemic_rare"), ("campus_shuttles", "prey_herd"),
                ("coffee_drones", "prey_herd"), ("stealth_scouts", "apex_patrol"), ("pelican_gliders", "endemic_rare"), ("builders_collective", "turf_squad"),
                ("seed_syndicate", "turf_squad"), ("quadruped_dogs", "prey_herd"),
            ],
            "signposts_20": _gen_signposts("Venture City", [
                "Walk into Soundproof Mentor Pod Alpha for private acoustic coaching!",
                "Hit [Q] to zip along the waterfront Campus Sky-Rail.",
                "Unpack Hardware DevKit Crates to earn Compute Credits.",
                "Test your reflexes at the Startup Pitch Trivia Podium!",
            ], ("Demo Day Lawn", "Mentor Pod Wing", "Hardware Lab", "Waterfront Boulevard")),
            "companions_8": _gen_companions([
                ("Dev Patel", "Systems Architect", "Latency is down to 12ms — ready for the live stage!"),
                ("Claire Laurent", "Product Designer", "Nail the first three seconds before showing a single slide."),
                ("Kenji Sato", "ML Engineer", "Our local LoRA just beat the frontier baseline on evals."),
                ("Sofia Rossi", "Growth Strategist", "Viral 15s clips with invite links drive 3x organic signups."),
                ("Marcus Bell", "Hardware Lead", "Check the thermal budget before we overclock the drone."),
                ("Aisha Khan", "VC Advisor", "Show real users loving the product — metrics speak loudest."),
                ("Tomás Silva", "Full-Stack Builder", "Shipped the fix, passed dual review, zero regressions."),
                ("Zoe Lin", "Community Host", "Every great campus starts with warm conversations."),
            ]),
            "cold_open_mode": "waterfront_ev_arrival",
            "item_prefixes_5": ("Bayfront", "Seed-Stage", "Quantum", "Series-A", "Unicorn"),
            "item_nouns_10": ("Hoodie", "DevKit Chip", "Pitch Clicker", "Espresso", "EV Trim", "Keycard", "Headset", "Drone", "Laser Pen", "Trophy"),
        },
        {
            "world_id": "chat_sandbox",
            "title": "Make New Friends — Aria's Social Lounge",
            "arrival_origin": [0.0, 0.0, 0.0],
            "districts": ("Welcome Plaza", "Language Cafe", "Acoustic Amphitheater", "Starlight Pier"),
            "palette": {"primary": "#2e1065", "accent": "#c084fc", "wood": "#7c2d12", "stone": "#312e81", "emissive": "#f472b6"},
            "interiors_16": _gen_interiors(
                ["Aria's Private Welcome Lounge", "Polyglot Language Cafe", "Spanish & Latin Tapas Corner", "Tokyo Matcha & Kanji Bar",
                 "Parisian Croissant & French Salon", "Seoul Lo-Fi & Hangul Studio", "Acoustic Guitar Open-Mic Hall", "Cozy Rainy Bookshop",
                 "Career Mentor Fireside Room", "Board-Game & Tea Parlor", "Starlight Rooftop Telescope Deck", "Vinyl & Beat-Making Loft",
                 "Mindfulness Breathing Dome", "Global Travel Map Gallery", "Photo-Booth & Emote Studio", "Friendship Pier Boathouse"],
                ["Aria", "Barista Mateo", "Hostess Carmen", "Sensei Haruka",
                 "Host Camille", "DJ Min-Jun", "Musician Leo", "Librarian Clara",
                 "Mentor Dr. Evelyn", "Game-Host Sam", "Stargazer Theo", "Producer Maya",
                 "Guide Ananya", "Traveler Marco", "Stylist Zoe", "Skipper Finn"],
                "So glad you stopped by {place}! I'm {npc} — pull up a chair and make yourself at home.",
            ),
            "shatter_kinds": ("urn", "crate"),
            "shatter_elements": ("confetti_spark", "starlight_chime", "melody_burst"),
            "shatter_loots": ("Friendship Confetti Token", "Polyglot Phrase Card", "Starlight Charm", "Cafe Stamp"),
            "mutations_5": [
                ("Global Friendship Lantern Tree", "friendship_lantern_tree", "Every new friendship and language exchange hangs a glowing lantern."),
                ("Polyglot Translation Fountain", "polyglot_fountain", "Shimmers with greetings in all 30 supported languages."),
                ("Starlight Pier String-Lights", "pier_lights", "Warm golden bulbs light up the entire waterfront walk."),
                ("Amphitheater Acoustic Shell", "acoustic_shell", "Enhances live player music and group jams."),
                ("Aurora Sky-Ribbon Canopy", "aurora_canopy", "Paints soft violet auroras during late-night hangouts."),
            ],
            "traversal_mode": "starlight_hop",
            "traversal_16": [f"Starlight Float Pad #{i + 1}" for i in range(16)],
            "minigames_5": [
                ("Polyglot Icebreaker Wheel", "icebreaker_wheel", "Global Connector"),
                ("30-Language Accent Guess-Off", "accent_quiz", "Babel-Fish Savant"),
                ("Starlight Pier Acoustic Jam", "acoustic_jam", "Lounge Virtuoso"),
                ("Cozy Cafe Latte Trivia", "cafe_trivia", "Regular of the Month"),
                ("Firefly Lantern Catch", "firefly_catch", "Starlight Dreamer"),
            ],
            "workshops_4": [
                ("3D Avatar Style & Emote Turntable", "cosmetic"),
                ("Acoustic Instrument & Jukebox Studio", "cosmetic"),
                ("Personal Hangout Loft Decor Bench", "cosmetic"),
                ("Friendship Badge & Sticker Press", "cosmetic"),
            ],
            "portals_6": [
                ("Find New People Random-Match Portal", "legacy_raid", "Grand Polyglot Jam Host"),
                ("Spanish Speed-Chat Lounge", "mini_dungeon", "Maestro Cervantes"),
                ("Japanese Accent Challenge Room", "mini_dungeon", "Sensei Takahashi"),
                ("4-Friend Co-Op Escape Trivia", "coop_raid", "The Riddle Owl"),
                ("Mentor Speed-Networking Hall", "mini_dungeon", "Dean of Mentors"),
                ("Global Connector Festival Stage", "pantheon", "Eight Cultural Hosts"),
            ],
            "kiosks_6": ["Emote & Gift Exchange", "Social Circles Guild Board", "Personal Hangout Loft Portal", "Postcard In-Game Mail", "Co-Creator Gift Vault", "Language Sticker Trade Stand"],
            "ecology_10": [
                ("lantern_fireflies", "prey_herd"), ("puzzle_owls", "apex_patrol"), ("cafe_kittens", "endemic_rare"), ("pier_swans", "prey_herd"),
                ("songbirds", "prey_herd"), ("stargazer_foxes", "apex_patrol"), ("aurora_moths", "endemic_rare"), ("polyglot_hosts", "turf_squad"),
                ("night_owls_circle", "turf_squad"), ("koi_lanterns", "prey_herd"),
            ],
            "signposts_20": _gen_signposts("Aria's Social Lounge", [
                "Meet Aria inside her Welcome Lounge — her memories stay 100% private to you!",
                "Step into the Polyglot Language Cafe to practice 30 languages live!",
                "Tap Find New People anytime to enter the random matching pool.",
                "Share your Invite Link to teleport real-world friends right to Starlight Pier!",
            ], ("Welcome Plaza", "Language Cafe", "Acoustic Amphitheater", "Starlight Pier")),
            "companions_8": _gen_companions([
                ("Aria", "Personal Companion", "Want to practice a new language or spin the Icebreaker Wheel?"),
                ("Leo the Acoustic DJ", "Lounge Host", "Warm lo-fi stems kick up whenever a group gathers."),
                ("Mateo", "Spanish Coach", "¡Vamos! Ordering coffee in Spanish is the fastest way to start."),
                ("Haruka", "Japanese Coach", "Listen to the pitch accent — you're already sounding natural!"),
                ("Camille", "French Host", "A warm croissant and good conversation make any evening bright."),
                ("Min-Jun", "Korean Coach", "Try mixing casual phrases at the Hangul Studio!"),
                ("Dr. Evelyn", "Career Mentor", "Tell me your 6-month goal and let's map out step one."),
                ("Finn", "Pier Guide", "Watch the fireflies gather over the water at dusk."),
            ]),
            "cold_open_mode": "starlight_plaza_welcome",
            "item_prefixes_5": ("Cozy", "Polyglot", "Starlight", "Acoustic", "Aurora"),
            "item_nouns_10": ("Pin", "Scarf", "Confetti", "Matcha Latte", "Guitar", "Lantern", "Cardigan", "Headphones", "Postcard", "Halo"),
        },
    ]
    return {s["world_id"]: _build_blockbuster_world(s) for s in specs}


WORLD_FEATURE_PLACEMENTS: dict[str, dict[str, Any]] = _build_all_placements()


def get_world_feature_placement(world_id: str) -> dict[str, Any]:
    wid = str(world_id or "").strip()
    if wid not in WORLD_FEATURE_PLACEMENTS:
        raise KeyError(f"unknown_world_id:{wid}")
    return WORLD_FEATURE_PLACEMENTS[wid]


def list_all_world_placements() -> dict[str, Any]:
    return {
        "ok": True,
        "schema": "cereworld.world_feature_placement_list.v2_blockbuster",
        "worlds_count": len(WORLD_FEATURE_PLACEMENTS),
        "worlds": {
            wid: {
                "title": m["title"],
                "categories": len(REQUIRED_12_CATEGORIES),
                "counts": count_world_feature_depth(wid),
            }
            for wid, m in WORLD_FEATURE_PLACEMENTS.items()
        },
    }


def _count_entry(val: Any) -> int:
    if val is None:
        return 0
    if isinstance(val, list):
        return len(val)
    if isinstance(val, dict):
        return 1 if val else 0
    return 0


def count_world_feature_depth(world_id: str) -> dict[str, int]:
    """Count actual placed feature & bespoke content depth across all 14 AAA dimensions."""
    m = get_world_feature_placement(world_id)
    mut_count = _count_entry(m.get("mutation_landmarks")) or _count_entry(m.get("mutation_landmark"))
    mg_count = _count_entry(m.get("minigame_stations")) or _count_entry(m.get("minigame_station"))
    ws_count = _count_entry(m.get("workshop_turntables")) or _count_entry(m.get("workshop_turntable"))
    port_count = _count_entry(m.get("dungeon_boss_portals")) or _count_entry(m.get("dungeon_boss_portal"))

    comp_total = 0
    if isinstance(m.get("companion_camps"), list):
        for c in m["companion_camps"]:
            comp_total += len((c or {}).get("companions") or [])
    elif isinstance(m.get("companion_camp"), dict):
        comp_total = len(m["companion_camp"].get("companions") or [])

    # Count 1 cold_open_beacon + unique creator_sdk_terminals (no double-counting alias)
    cob_total = 0
    cob = m.get("cold_open_beacon")
    if isinstance(cob, dict) and cob:
        cob_total += 1
    if isinstance(m.get("creator_sdk_terminals"), list):
        cob_total += len(m["creator_sdk_terminals"])
    elif isinstance(cob, dict) and isinstance(cob.get("creator_sdk_terminals"), list):
        cob_total += len(cob["creator_sdk_terminals"])
    elif isinstance(cob, dict) and isinstance(cob.get("creator_sdk_terminal"), dict) and cob["creator_sdk_terminal"]:
        cob_total += 1

    return {
        "walkable_interiors": _count_entry(m.get("walkable_interiors")),
        "shatterables": _count_entry(m.get("shatterables")),
        "mutation_landmarks": mut_count,
        "traversal_anchors": _count_entry(m.get("traversal_anchors")),
        "minigame_stations": mg_count,
        "workshop_turntables": ws_count,
        "dungeon_boss_portals": port_count,
        "commerce_social_kiosks": _count_entry(m.get("commerce_social_kiosks")),
        "ecology_herd_spawns": _count_entry(m.get("ecology_herd_spawns")),
        "async_signposts": _count_entry(m.get("async_signposts")),
        "companion_roster": comp_total,
        "cold_open_and_sdk_terminals": cob_total,
        "bespoke_quests": _count_entry(m.get("bespoke_quests")),
        "bespoke_items": _count_entry(m.get("bespoke_items")),
    }


def validate_placement_geometry(world_id: str) -> dict[str, Any]:
    """Verify all 12 categories present, blockbuster depth, and zero major-structure collisions (>=5.0m)."""
    m = get_world_feature_placement(world_id)
    missing_cats = [c for c in REQUIRED_12_CATEGORIES if not m.get(c)]

    major_points: list[tuple[str, list[float]]] = []
    for it in m.get("walkable_interiors") or []:
        major_points.append((it["id"], it["pos"]))
    for mut in m.get("mutation_landmarks") or ([m["mutation_landmark"]] if m.get("mutation_landmark") else []):
        major_points.append((mut["id"], mut["pos"]))
    for mg in m.get("minigame_stations") or ([m["minigame_station"]] if m.get("minigame_station") else []):
        major_points.append((mg["id"], mg["pos"]))
    for ws in m.get("workshop_turntables") or ([m["workshop_turntable"]] if m.get("workshop_turntable") else []):
        major_points.append((ws["id"], ws["pos"]))
    for port in m.get("dungeon_boss_portals") or ([m["dungeon_boss_portal"]] if m.get("dungeon_boss_portal") else []):
        major_points.append((port["id"], port["pos"]))
    for k in m.get("commerce_social_kiosks") or []:
        major_points.append((k["id"], k["pos"]))
    for camp in m.get("companion_camps") or ([m["companion_camp"]] if m.get("companion_camp") else []):
        major_points.append((camp["id"], camp["pos"]))
    if m.get("cold_open_beacon"):
        major_points.append((m["cold_open_beacon"]["id"], m["cold_open_beacon"]["pos"]))
    for sdk in m.get("creator_sdk_terminals") or []:
        major_points.append((sdk["id"], sdk["pos"]))

    min_sep = 999.0
    collisions: list[str] = []
    for i in range(len(major_points)):
        id_a, pa = major_points[i]
        for j in range(i + 1, len(major_points)):
            id_b, pb = major_points[j]
            d = math.sqrt((pa[0] - pb[0]) ** 2 + (pa[2] - pb[2]) ** 2)
            if d < min_sep:
                min_sep = d
            if d < 5.0:
                collisions.append(f"{id_a}<->{id_b}:{d:.2f}m")

    counts = count_world_feature_depth(world_id)
    ok = (
        not missing_cats
        and not collisions
        and counts["bespoke_quests"] >= 5
        and counts["bespoke_items"] >= 6
        and counts["walkable_interiors"] >= 2
        and counts["shatterables"] >= 6
    )
    return {
        "ok": ok,
        "world_id": world_id,
        "missing_categories": missing_cats,
        "major_landmarks": len(major_points),
        "min_pairwise_sep_m": round(min_sep, 2),
        "collisions": collisions,
        "bespoke_quests": counts["bespoke_quests"],
        "bespoke_items": counts["bespoke_items"],
    }


def run_gate50_audit(
    worlds: tuple[str, ...] = ALL_8_WORLDS,
    audit_report_path: Path = MEL_COUNCIL_AUDIT_REPORT_PATH,
) -> dict[str, Any]:
    """Gate 50 (Dim 67): 8-World Full In-Scene Feature Placement + Bespoke Content + Mel & Council Approval."""
    t0 = time.perf_counter()
    renderer_src = RENDERER_PATH.read_text(encoding="utf-8") if RENDERER_PATH.is_file() else ""
    hydrator_wired = (
        "__cereWorldFeatureHydrator" in renderer_src
        and "/feature-placements" in renderer_src
    )

    try:
        from cereworld_worldpack_config import DEFAULT_WORLDPACKS
    except Exception:
        DEFAULT_WORLDPACKS = {}

    mel_report: dict[str, Any] = {}
    if audit_report_path.is_file():
        try:
            mel_report = json.loads(audit_report_path.read_text(encoding="utf-8"))
        except Exception:
            mel_report = {}
    mel_per_world = mel_report.get("per_world") or {}

    per_world: dict[str, Any] = {}
    global_gaps: list[str] = []
    if not hydrator_wired:
        global_gaps.append("renderer_missing___cereWorldFeatureHydrator")

    for wid in worlds:
        wgaps: list[str] = []
        in_worldpack = wid in DEFAULT_WORLDPACKS
        if not in_worldpack:
            wgaps.append(f"world_missing_from_worldpack_config:{wid}")
        gv = validate_placement_geometry(wid) if wid in WORLD_FEATURE_PLACEMENTS else {"ok": False}
        if not gv["ok"]:
            wgaps.append(f"placement_validation_failed:{wid}")

        mr = mel_per_world.get(wid) or {}
        mel_approved = bool(mr.get("mel_approved"))
        council_approved = bool(mr.get("council_approved"))
        js_errors = int(mr.get("js_error_count", 1 if not mr else 0))
        interactive_ok = bool(mr.get("interactive_tests_ok"))

        if not mr:
            wgaps.append(f"mel_council_chrome_audit_missing:{wid}")
        else:
            if not mel_approved:
                wgaps.append(f"mel_not_approved:{wid}")
            if not council_approved:
                wgaps.append(f"council_not_approved:{wid}")
            if js_errors > 0:
                wgaps.append(f"chrome_js_errors:{wid}:{js_errors}")
            if not interactive_ok:
                wgaps.append(f"interactive_3d_tests_failed:{wid}")

        s_manifest = 30.0 if (in_worldpack and gv["ok"]) else 0.0
        s_hydrator = 20.0 if hydrator_wired else 0.0
        s_mel = 25.0 if (mel_approved and interactive_ok and js_errors == 0) else (10.0 if interactive_ok else 0.0)
        s_council = 25.0 if council_approved else 0.0
        score = round(s_manifest + s_hydrator + s_mel + s_council, 1)

        per_world[wid] = {
            "dim67_8world_placement_mel_council": score,
            "worldpack_registered": in_worldpack,
            "placement_geometry_ok": gv["ok"],
            "hydrator_wired": hydrator_wired,
            "mel_approved": mel_approved,
            "council_approved": council_approved,
            "interactive_tests_ok": interactive_ok,
            "js_error_count": js_errors,
            "mel_score_0_10": mr.get("mel_score_0_10"),
            "council_score_0_10": mr.get("council_score_0_10"),
            "gate_pass": score >= 90.0 and mel_approved and council_approved and js_errors == 0 and gv["ok"] and hydrator_wired,
            "honest_gaps": wgaps,
        }
        global_gaps.extend(wgaps)

    mean_score = round(
        sum(v["dim67_8world_placement_mel_council"] for v in per_world.values()) / max(1, len(per_world)), 1
    )
    return {
        "schema": "cereworld.worldbench_gate50.v43",
        "gate": 50,
        "name": "aaa_8world_feature_placement_mel_council_v43",
        "ts_utc": _utc_now(),
        "wall_s": round(time.perf_counter() - t0, 3),
        "worlds_count": len(worlds),
        "overall_dim67_8world_placement_mel_council_100": mean_score,
        "min_dim67_100": min((v["dim67_8world_placement_mel_council"] for v in per_world.values()), default=0.0),
        "gate_pass": bool(per_world) and all(v["gate_pass"] for v in per_world.values()),
        "per_world": per_world,
        "honest_gaps": global_gaps[:25],
    }


def _run_depth_audit(
    worlds: tuple[str, ...],
    *,
    gate_num: int,
    schema: str,
    name: str,
    target_field: str,
    dim_key: str,
    overall_key: str,
    min_key: str,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    per_world: dict[str, Any] = {}
    global_gaps: list[str] = []

    for wid in worlds:
        counts = count_world_feature_depth(wid) if wid in WORLD_FEATURE_PLACEMENTS else {k: 0 for k in AAA_PLACED_FEATURE_DEPTH_TARGETS}
        gv = validate_placement_geometry(wid) if wid in WORLD_FEATURE_PLACEMENTS else {"ok": False, "collisions": []}
        ratios: list[float] = []
        deficits: dict[str, dict[str, int]] = {}
        wgaps: list[str] = []
        all_met = True

        for k, spec in AAA_PLACED_FEATURE_DEPTH_TARGETS.items():
            actual = int(counts.get(k, 0))
            req = int(spec[target_field])
            ratios.append(min(1.0, actual / max(1, req)))
            if actual < req:
                all_met = False
                missing = req - actual
                deficits[k] = {"actual": actual, target_field: req, "missing": missing}
                wgaps.append(f"depth_deficit:{wid}:{k}={actual}/{req} (need +{missing})")

        if not gv["ok"]:
            all_met = False
            wgaps.append(f"placement_collision_or_invalid:{wid}")

        score = round(100.0 * sum(ratios) / max(1, len(ratios)), 1)
        per_world[wid] = {
            dim_key: score,
            "actual_counts": counts,
            "deficits": deficits,
            "categories_met": len(AAA_PLACED_FEATURE_DEPTH_TARGETS) - len(deficits),
            "categories_total": len(AAA_PLACED_FEATURE_DEPTH_TARGETS),
            "placement_geometry_ok": gv["ok"],
            "gate_pass": bool(score >= 90.0 and all_met and gv["ok"]),
            "honest_gaps": wgaps,
        }
        global_gaps.extend(wgaps[:4])

    mean_score = round(sum(v[dim_key] for v in per_world.values()) / max(1, len(per_world)), 1)
    return {
        "schema": schema,
        "gate": gate_num,
        "name": name,
        "ts_utc": _utc_now(),
        "wall_s": round(time.perf_counter() - t0, 3),
        "worlds_count": len(worlds),
        "aaa_targets": AAA_PLACED_FEATURE_DEPTH_TARGETS,
        overall_key: mean_score,
        min_key: min((v[dim_key] for v in per_world.values()), default=0.0),
        "gate_pass": bool(per_world) and all(v["gate_pass"] for v in per_world.values()),
        "per_world": per_world,
        "honest_gaps": global_gaps[:25],
    }


def run_gate51_audit(worlds: tuple[str, ...] = ALL_8_WORLDS) -> dict[str, Any]:
    """Gate 51 (Dim 68): Honest AAA Placed-Feature Content Depth Floor Benchmark across all 14 categories."""
    return _run_depth_audit(
        worlds,
        gate_num=51,
        schema="cereworld.worldbench_gate51.v44",
        name="aaa_placed_feature_content_depth_v44",
        target_field="aaa_floor",
        dim_key="dim68_aaa_placed_feature_content_depth",
        overall_key="overall_dim68_placed_feature_depth_100",
        min_key="min_dim68_100",
    )


def run_gate52_audit(worlds: tuple[str, ...] = ALL_8_WORLDS) -> dict[str, Any]:
    """Gate 52 (Dim 69): 100% Blockbuster Placed-Feature Content Depth Target across all 14 categories."""
    return _run_depth_audit(
        worlds,
        gate_num=52,
        schema="cereworld.worldbench_gate52.v45",
        name="aaa_blockbuster_content_depth_target_v45",
        target_field="blockbuster_target",
        dim_key="dim69_aaa_blockbuster_content_depth_target",
        overall_key="overall_dim69_blockbuster_depth_100",
        min_key="min_dim69_100",
    )


def run_gate53_audit(worlds: tuple[str, ...] = ALL_8_WORLDS) -> dict[str, Any]:
    """Gate 53 (Dim 70): AAA Open-World Map Topology, Discovery Pacing & Sightline Laws across all 8 worlds."""
    t0 = time.perf_counter()
    per_world: dict[str, Any] = {}
    global_gaps: list[str] = []

    for wid in worlds:
        m = get_world_feature_placement(wid)
        o = m["arrival_origin"]
        speed_mps = float(m.get("traversal_speed_mps") or 5.5)
        world_r = float(m.get("world_radius_m") or 115.0)
        scale_r = world_r / 115.0
        roads = m.get("road_network") or []
        macros = m.get("macro_landmarks") or []
        ridges = m.get("meso_ridges") or []
        wgaps: list[str] = []

        # Collect road segments (spokes for Law 2 travel cadence; all roads for Law 1 & Law 5)
        road_segs: list[tuple[list[float], list[float]]] = []
        spoke_lengths: list[float] = []
        for sp in roads:
            wps = sp.get("waypoints") or []
            slen = 0.0
            for i in range(len(wps) - 1):
                road_segs.append((wps[i], wps[i + 1]))
                slen += _dist2d(wps[i], wps[i + 1])
            if sp.get("road_kind", "spoke") == "spoke":
                spoke_lengths.append(slen)

        # Collect major structures
        major_items: list[dict[str, Any]] = []
        for k_list in (
            "walkable_interiors",
            "mutation_landmarks",
            "minigame_stations",
            "workshop_turntables",
            "dungeon_boss_portals",
            "commerce_social_kiosks",
            "companion_camps",
            "creator_sdk_terminals",
        ):
            major_items.extend(m.get(k_list) or [])
        if m.get("cold_open_beacon"):
            major_items.append(m["cold_open_beacon"])

        # LAW 1: Hub-and-Spoke Road Network & Clustered Settlements
        # Every major structure must sit within <= 26m * scale_r of a road segment AND >= 4 spokes exist
        max_road_dist_thresh = 26.0 * scale_r
        near_road_count = 0
        for item in major_items:
            pos = item["pos"]
            if not road_segs:
                continue
            dmin = min(_point_to_segment_dist2d(pos, a, b) for a, b in road_segs)
            if dmin <= max_road_dist_thresh:
                near_road_count += 1
        road_attach_ratio = near_road_count / max(1, len(major_items))
        law1_ok = len(roads) >= 4 and road_attach_ratio >= 0.85
        if not law1_ok:
            wgaps.append(f"law1_road_clustering:{wid}:spokes={len(roads)},attach={road_attach_ratio:.2f}")

        # LAW 2: Velocity-Calibrated Discovery Pacing (Micro curiosities + Major spoke-to-spoke legs)
        # Micro pacing along road: median spacing between consecutive road signposts / speed_mps in [1.5s, 12.0s]
        micro_gaps_m: list[float] = []
        signs = m.get("async_signposts") or []
        by_spoke: dict[int, list[list[float]]] = {}
        for s in signs:
            by_spoke.setdefault(int(s.get("spoke_index", 0)), []).append(s["pos"])
        for sp_pts in by_spoke.values():
            sp_sorted = sorted(sp_pts, key=lambda p: _dist2d(o, p))
            for i in range(len(sp_sorted) - 1):
                micro_gaps_m.append(_dist2d(sp_sorted[i], sp_sorted[i + 1]))
        micro_gaps_m.sort()
        med_micro_m = micro_gaps_m[len(micro_gaps_m) // 2] if micro_gaps_m else 0.0
        micro_sec = med_micro_m / max(0.5, speed_mps)
        # Macro discovery leg: outer stronghold -> hub -> adjacent outer stronghold along roads (2 * mean spoke length)
        mean_spoke_m = sum(spoke_lengths) / max(1, len(spoke_lengths))
        macro_leg_sec = (2.0 * mean_spoke_m) / max(0.5, speed_mps)
        law2_ok = (1.5 <= micro_sec <= 12.0) and (15.0 <= macro_leg_sec <= 45.0)
        if not law2_ok:
            wgaps.append(f"law2_discovery_pacing:{wid}:micro={micro_sec:.1f}s,macro={macro_leg_sec:.1f}s")

        # LAW 3: Nintendo "Triangle Rule" & Macro/Meso/Micro Sightlines
        # All Macro Weenies (>=2, height>=20m) 100% unobstructed from arrival (eye_y=1.7m)
        # AND >= 25% of outer frontier structures/dungeons (r >= 65*scale_r) occluded by Meso ridges
        macro_visible = 0
        for ml in macros:
            if float(ml.get("height", 0)) < 18.0:
                continue
            blocked = any(
                _ray_hits_cone(o, 1.7, ml["pos"], float(ml["height"]), r["pos"], float(r["height"]), float(r["radius"]))
                for r in ridges
            )
            if not blocked:
                macro_visible += 1
        outer_targets = [it for it in major_items if _dist2d(o, it["pos"]) >= 65.0 * scale_r]
        outer_occluded = 0
        for it in outer_targets:
            if any(
                _ray_hits_cone(o, 1.7, it["pos"], 2.2, r["pos"], float(r["height"]), float(r["radius"]))
                for r in ridges
            ):
                outer_occluded += 1
        occlusion_ratio = outer_occluded / max(1, len(outer_targets))
        law3_ok = len(macros) >= 2 and macro_visible == len(macros) and len(ridges) >= 4 and occlusion_ratio >= 0.25
        if not law3_ok:
            wgaps.append(f"law3_triangle_sightlines:{wid}:macro_vis={macro_visible}/{len(macros)},occl={occlusion_ratio:.2f}")

        # LAW 4: Radial Difficulty & Risk-Reward Loot Gradient (Spearman rho >= 0.75 + 0 spawn Mythics)
        diff_dists: list[float] = []
        diff_vals: list[float] = []
        for col in (m.get("walkable_interiors") or []) + (m.get("dungeon_boss_portals") or []) + (m.get("ecology_herd_spawns") or []) + (m.get("shatterables") or []):
            if "difficulty_tier" in col:
                diff_dists.append(_dist2d(o, col["pos"]))
                diff_vals.append(float(col["difficulty_tier"]))
        rho_diff = _spearman_rho(diff_dists, diff_vals)

        loot_dists: list[float] = []
        loot_vals: list[float] = []
        spawn_mythics = 0
        for sh in m.get("shatterables") or []:
            d = _dist2d(o, sh["pos"])
            rk = float(sh.get("rarity_rank", _RARITY_RANK.get(str(sh.get("rarity", "common")), 1)))
            loot_dists.append(d)
            loot_vals.append(rk)
            if rk >= 6 and d < 25.0:
                spawn_mythics += 1
        for bi in m.get("bespoke_items") or []:
            dp = bi.get("drop_pos")
            if dp:
                d = _dist2d(o, dp)
                rk = float(bi.get("rarity_rank", _RARITY_RANK.get(str(bi.get("rarity", "common")), 1)))
                loot_dists.append(d)
                loot_vals.append(rk)
                if rk >= 6 and d < 25.0:
                    spawn_mythics += 1
        rho_loot = _spearman_rho(loot_dists, loot_vals)
        law4_ok = rho_diff >= 0.75 and rho_loot >= 0.75 and spawn_mythics == 0
        if not law4_ok:
            wgaps.append(f"law4_radial_gradient:{wid}:rho_diff={rho_diff:.2f},rho_loot={rho_loot:.2f},spawn_mythic={spawn_mythics}")

        # LAW 5: Intentional Negative Space Ratio on 2D Occupancy Grid ([0.35, 0.65])
        cell = 10.0 * scale_r
        struct_foot = 10.5 * scale_r
        road_foot = 6.5 * scale_r
        land_features = (
            [it["pos"] for it in major_items]
            + [ml["pos"] for ml in macros]
            + [rg["pos"] for rg in ridges]
            + [ec["pos"] for ec in (m.get("ecology_herd_spawns") or [])]
        )
        total_cells = 0
        occ_cells = 0
        n_steps = int(math.ceil(world_r / cell))
        for gx in range(-n_steps, n_steps + 1):
            cx = float(o[0]) + gx * cell
            for gz in range(-n_steps, n_steps + 1):
                cz = float(o[2]) + gz * cell
                if math.hypot(cx - float(o[0]), cz - float(o[2])) > world_r:
                    continue
                total_cells += 1
                pt = [cx, 0.0, cz]
                is_occ = any(_dist2d(pt, fp) <= struct_foot for fp in land_features)
                if not is_occ and road_segs:
                    is_occ = any(_point_to_segment_dist2d(pt, a, b) <= road_foot for a, b in road_segs)
                if is_occ:
                    occ_cells += 1
        neg_space_ratio = (total_cells - occ_cells) / max(1, total_cells)
        law5_ok = 0.35 <= neg_space_ratio <= 0.65
        if not law5_ok:
            wgaps.append(f"law5_negative_space:{wid}:ratio={neg_space_ratio:.3f}")

        # LAW 6: Traversal Loop & Shortcut Interconnectivity (>= 2 continuous Outer->Mid->Hub return chains)
        chains: dict[str, list[dict[str, Any]]] = {}
        for ta in m.get("traversal_anchors") or []:
            cid = str(ta.get("chain_id") or "")
            if cid:
                chains.setdefault(cid, []).append(ta)
        valid_chains = 0
        max_hop = 32.0 * scale_r
        for c_nodes in chains.values():
            c_sorted = sorted(c_nodes, key=lambda x: int(x.get("chain_index", 0)))
            if len(c_sorted) < 3:
                continue
            r_start = _dist2d(o, c_sorted[0]["pos"])
            r_end = _dist2d(o, c_sorted[-1]["pos"])
            hops_ok = all(
                _dist2d(c_sorted[i]["pos"], c_sorted[i + 1]["pos"]) <= max_hop
                for i in range(len(c_sorted) - 1)
            )
            if r_start <= 28.0 * scale_r and r_end >= 75.0 * scale_r and hops_ok:
                valid_chains += 1
        law6_ok = valid_chains >= 2
        if not law6_ok:
            wgaps.append(f"law6_traversal_loops:{wid}:valid_chains={valid_chains}")

        # LAW 7: Ecology & Environmental Storytelling Coupling (>=70% Epic-Mythic within 12m of dungeon/apex/turf; 0 spawn apex r<22m)
        encounters: list[list[float]] = [p["pos"] for p in (m.get("dungeon_boss_portals") or [])] + [
            e["pos"] for e in (m.get("ecology_herd_spawns") or []) if e.get("role") in ("apex_patrol", "turf_squad")
        ]
        spawn_apex = sum(
            1 for e in (m.get("ecology_herd_spawns") or [])
            if e.get("role") == "apex_patrol" and _dist2d(o, e["pos"]) < 22.0
        )
        high_tier_loot: list[list[float]] = []
        for sh in m.get("shatterables") or []:
            if int(sh.get("rarity_rank", 1)) >= 4:
                high_tier_loot.append(sh["pos"])
        for bi in m.get("bespoke_items") or []:
            if int(bi.get("rarity_rank", 1)) >= 4 and bi.get("drop_pos"):
                high_tier_loot.append(bi["drop_pos"])
        coupled = sum(
            1 for lp in high_tier_loot
            if encounters and min(_dist2d(lp, ep) for ep in encounters) <= 12.0
        )
        coupling_ratio = coupled / max(1, len(high_tier_loot))
        law7_ok = coupling_ratio >= 0.70 and spawn_apex == 0
        if not law7_ok:
            wgaps.append(f"law7_ecology_coupling:{wid}:coupled={coupling_ratio:.2f},spawn_apex={spawn_apex}")

        laws = {
            "law1_hub_spoke_clustering": law1_ok,
            "law2_velocity_discovery_pacing": law2_ok,
            "law3_triangle_macro_meso_sightlines": law3_ok,
            "law4_radial_difficulty_loot_gradient": law4_ok,
            "law5_intentional_negative_space": law5_ok,
            "law6_traversal_return_loops": law6_ok,
            "law7_ecology_loot_coupling": law7_ok,
        }
        gv = validate_placement_geometry(wid)
        if not gv["ok"]:
            wgaps.append(f"placement_collision_or_invalid:{wid}")

        laws_passed = sum(1 for v in laws.values() if v)
        score = round(100.0 * (laws_passed / 7.0) * (1.0 if gv["ok"] else 0.7), 1)
        per_world[wid] = {
            "dim70_aaa_map_topology_pacing_sightlines": score,
            "laws": laws,
            "metrics": {
                "road_spokes": len(roads),
                "road_attach_ratio": round(road_attach_ratio, 3),
                "traversal_speed_mps": speed_mps,
                "micro_discovery_s": round(micro_sec, 2),
                "macro_discovery_s": round(macro_leg_sec, 2),
                "macro_visible": f"{macro_visible}/{len(macros)}",
                "meso_occlusion_ratio": round(occlusion_ratio, 3),
                "spearman_rho_difficulty": round(rho_diff, 3),
                "spearman_rho_loot": round(rho_loot, 3),
                "spawn_mythics": spawn_mythics,
                "negative_space_ratio": round(neg_space_ratio, 3),
                "traversal_return_chains": valid_chains,
                "epic_mythic_coupling_ratio": round(coupling_ratio, 3),
                "spawn_apex_predators": spawn_apex,
                "min_pairwise_sep_m": gv["min_pairwise_sep_m"],
            },
            "gate_pass": bool(laws_passed == 7 and gv["ok"] and score >= 90.0),
            "honest_gaps": wgaps,
        }
        global_gaps.extend(wgaps[:4])

    mean_score = round(
        sum(v["dim70_aaa_map_topology_pacing_sightlines"] for v in per_world.values()) / max(1, len(per_world)), 1
    )
    return {
        "schema": "cereworld.worldbench_gate53.v46",
        "gate": 53,
        "name": "aaa_map_topology_pacing_sightlines_v46",
        "ts_utc": _utc_now(),
        "wall_s": round(time.perf_counter() - t0, 3),
        "worlds_count": len(worlds),
        "overall_dim70_aaa_map_topology_100": mean_score,
        "min_dim70_100": min((v["dim70_aaa_map_topology_pacing_sightlines"] for v in per_world.values()), default=0.0),
        "gate_pass": bool(per_world) and all(v["gate_pass"] for v in per_world.values()),
        "per_world": per_world,
        "honest_gaps": global_gaps[:25],
    }


def _run_self_test() -> int:
    results = {wid: validate_placement_geometry(wid) for wid in ALL_8_WORLDS}
    g51 = run_gate51_audit(ALL_8_WORLDS)
    g52 = run_gate52_audit(ALL_8_WORLDS)
    g53 = run_gate53_audit(ALL_8_WORLDS)
    all_ok = (
        all(r["ok"] for r in results.values())
        and len(results) == 8
        and g51["gate_pass"]
        and g52["gate_pass"]
        and g53["gate_pass"]
    )
    print(
        json.dumps(
            {
                "schema": "cereworld.world_feature_placements.selftest.v3_aaa_topology",
                "self_test_pass": all_ok,
                "worlds_verified": len(results),
                "WrongAcc": 0 if all_ok else 1,
                "major_landmarks_per_world": results["neon_harbor"]["major_landmarks"],
                "min_pairwise_sep_m": min(r["min_pairwise_sep_m"] for r in results.values()),
                "total_walkable_interiors": sum(count_world_feature_depth(w)["walkable_interiors"] for w in ALL_8_WORLDS),
                "total_shatterables": sum(count_world_feature_depth(w)["shatterables"] for w in ALL_8_WORLDS),
                "total_bespoke_quests": sum(r["bespoke_quests"] for r in results.values()),
                "total_bespoke_items": sum(r["bespoke_items"] for r in results.values()),
                "gate51_score_100": g51["overall_dim68_placed_feature_depth_100"],
                "gate51_pass": g51["gate_pass"],
                "gate52_score_100": g52["overall_dim69_blockbuster_depth_100"],
                "gate52_pass": g52["gate_pass"],
                "gate53_score_100": g53["overall_dim70_aaa_map_topology_100"],
                "gate53_pass": g53["gate_pass"],
            },
            indent=2,
        )
    )
    return 0 if all_ok else 1


def main() -> int:
    ap = argparse.ArgumentParser(description="CereWorld 8-World 100% Blockbuster Feature Placements, AAA Map Topology & Gates 50-53")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--audit", action="store_true")
    ap.add_argument("--audit-gate51", action="store_true")
    ap.add_argument("--audit-gate52", action="store_true")
    ap.add_argument("--audit-gate53", action="store_true")
    args = ap.parse_args()
    if args.audit_gate53:
        print(json.dumps(run_gate53_audit(), indent=2))
        return 0
    if args.audit_gate52:
        print(json.dumps(run_gate52_audit(), indent=2))
        return 0
    if args.audit_gate51:
        print(json.dumps(run_gate51_audit(), indent=2))
        return 0
    if args.audit:
        print(json.dumps(run_gate50_audit(), indent=2))
        return 0
    return _run_self_test()


if __name__ == "__main__":
    raise SystemExit(main())
