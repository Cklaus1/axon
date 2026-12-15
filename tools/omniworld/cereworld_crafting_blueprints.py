#!/usr/bin/env python3
"""CereWorld Crafting & 3D Blueprint Fabrication — 8 worlds, SQLite-backed.

Item/Gear Crafting + placeable 3D structure blueprints for all 8 CereWorlds.
Store: player_materials, unlocked_recipes, crafted_items, blueprint_placements.
Bench: real in-memory assertions; exits 0 iff WrongAcc == 0.

CLI:
  --self-test   WrongAcc==0 verification
  --bench       score_100: 100.0, passed: True, WrongAcc: 0
"""
from __future__ import annotations

import argparse
import json
import math
import sqlite3
import sys
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

_OMNI_DIR = str(Path(__file__).resolve().parent)
if _OMNI_DIR not in sys.path:
    sys.path.insert(0, _OMNI_DIR)

from cereworld_aaa_youtube_study_library import assert_safe_target  # noqa: E402

SCHEMA = "cereworld.crafting_blueprints.v1"
DEFAULT_DB_PATH = "/var/lib/axon-forge/telemetry/cereworld_crafting_blueprints.sqlite3"

ALL_WORLDS: tuple[str, ...] = (
    "aethergate_frontier",
    "neon_harbor",
    "sunset_speedway",
    "zen_sanctuary",
    "sunken_catacombs",
    "taste_arena",
    "founders_campus",
    "chat_sandbox",
)

# ---------------------------------------------------------------------------
# Biome-authentic recipes & 3D blueprints per world
# ---------------------------------------------------------------------------
WORLD_RECIPES: dict[str, list[dict[str, Any]]] = {
    "aethergate_frontier": [
        {"recipe_id": "aether_forged_blade", "name": "Aether Forged Blade",
         "rarity": "epic", "materials": {"aether_ore": 4, "star_metal": 2}, "gold_sink": 300},
        {"recipe_id": "skyward_cloak", "name": "Skyward Cloak",
         "rarity": "rare", "materials": {"cloud_silk": 3, "aether_ore": 1}, "gold_sink": 150},
    ],
    "neon_harbor": [
        {"recipe_id": "cyber_synth_rig", "name": "Cyber Synth Rig",
         "rarity": "epic", "materials": {"neuro_chip": 3, "holo_filament": 2}, "gold_sink": 350},
        {"recipe_id": "ramen_kiosk_blueprint", "name": "Ramen Kiosk Blueprint",
         "rarity": "rare", "materials": {"scrap_alloy": 4, "neon_tube": 1}, "gold_sink": 120},
    ],
    "sunset_speedway": [
        {"recipe_id": "carbon_aero_spoiler", "name": "Carbon Aero Spoiler",
         "rarity": "rare", "materials": {"carbon_fiber": 3, "titanium_bolt": 2}, "gold_sink": 250},
        {"recipe_id": "pit_arch_blueprint", "name": "Pit Arch Blueprint",
         "rarity": "uncommon", "materials": {"steel_plate": 4, "carbon_fiber": 1}, "gold_sink": 100},
    ],
    "zen_sanctuary": [
        {"recipe_id": "paper_lantern_shrine", "name": "Paper Lantern Shrine",
         "rarity": "rare", "materials": {"spirit_paper": 3, "jade_dust": 2}, "gold_sink": 180},
        {"recipe_id": "tea_pavilion_blueprint", "name": "Tea Pavilion Blueprint",
         "rarity": "uncommon", "materials": {"bamboo_rod": 4, "spirit_paper": 1}, "gold_sink": 90},
    ],
    "sunken_catacombs": [
        {"recipe_id": "runic_torch", "name": "Runic Torch",
         "rarity": "rare", "materials": {"rune_stone": 3, "abyssal_ichor": 1}, "gold_sink": 200},
        {"recipe_id": "crypt_brazier_blueprint", "name": "Crypt Brazier Blueprint",
         "rarity": "uncommon", "materials": {"rune_stone": 2, "iron_chain": 3}, "gold_sink": 110},
    ],
    "taste_arena": [
        {"recipe_id": "hologram_turntable", "name": "Hologram Turntable",
         "rarity": "rare", "materials": {"holo_filament": 3, "flavor_crystal": 2}, "gold_sink": 220},
        {"recipe_id": "gallery_arch_blueprint", "name": "Gallery Arch Blueprint",
         "rarity": "uncommon", "materials": {"marble_dust": 3, "holo_filament": 1}, "gold_sink": 80},
    ],
    "founders_campus": [
        {"recipe_id": "glass_mentor_pod", "name": "Glass Mentor Pod",
         "rarity": "rare", "materials": {"smart_glass": 3, "data_core": 2}, "gold_sink": 260},
        {"recipe_id": "pitch_podium_blueprint", "name": "Pitch Podium Blueprint",
         "rarity": "uncommon", "materials": {"smart_glass": 2, "alloy_frame": 2}, "gold_sink": 95},
    ],
    "chat_sandbox": [
        {"recipe_id": "cozy_fireside_sofa", "name": "Cozy Fireside Sofa",
         "rarity": "rare", "materials": {"plush_fabric": 3, "ember_stone": 2}, "gold_sink": 170},
        {"recipe_id": "conservatory_lantern_blueprint", "name": "Conservatory Lantern Blueprint",
         "rarity": "uncommon", "materials": {"plush_fabric": 2, "glass_shard": 2}, "gold_sink": 85},
    ],
}

WORLD_BLUEPRINTS: dict[str, list[dict[str, Any]]] = {
    "aethergate_frontier": [
        {"blueprint_id": "watchtower_blueprint", "glb_name": "watchtower.glb",
         "recipe_id": "skyward_cloak"},
    ],
    "neon_harbor": [
        {"blueprint_id": "ramen_kiosk_blueprint", "glb_name": "ramen_kiosk.glb",
         "recipe_id": "ramen_kiosk_blueprint"},
    ],
    "sunset_speedway": [
        {"blueprint_id": "pit_arch_blueprint", "glb_name": "pit_arch.glb",
         "recipe_id": "pit_arch_blueprint"},
    ],
    "zen_sanctuary": [
        {"blueprint_id": "tea_pavilion_blueprint", "glb_name": "tea_pavilion.glb",
         "recipe_id": "tea_pavilion_blueprint"},
    ],
    "sunken_catacombs": [
        {"blueprint_id": "crypt_brazier_blueprint", "glb_name": "crypt_brazier.glb",
         "recipe_id": "crypt_brazier_blueprint"},
    ],
    "taste_arena": [
        {"blueprint_id": "gallery_arch_blueprint", "glb_name": "gallery_arch.glb",
         "recipe_id": "gallery_arch_blueprint"},
    ],
    "founders_campus": [
        {"blueprint_id": "pitch_podium_blueprint", "glb_name": "pitch_podium.glb",
         "recipe_id": "pitch_podium_blueprint"},
    ],
    "chat_sandbox": [
        {"blueprint_id": "conservatory_lantern_blueprint", "glb_name": "conservatory_lantern.glb",
         "recipe_id": "conservatory_lantern_blueprint"},
    ],
}


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


class CraftingBlueprintStore:
    """SQLite-backed crafting + blueprint fabrication store."""

    def __init__(self, db_path: str = DEFAULT_DB_PATH) -> None:
        assert_safe_target(db_path, ctx="crafting_db")
        self.db_path = db_path
        if db_path != ":memory:":
            Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(db_path)
        self.conn.execute("PRAGMA journal_mode=WAL")
        self.conn.execute("PRAGMA foreign_keys=ON")
        self._create_tables()

    def _create_tables(self) -> None:
        c = self.conn
        c.executescript("""
            CREATE TABLE IF NOT EXISTS player_materials (
                player_id  TEXT NOT NULL,
                world_id   TEXT NOT NULL,
                material_id TEXT NOT NULL,
                qty        INTEGER NOT NULL DEFAULT 0,
                PRIMARY KEY (player_id, world_id, material_id)
            );
            CREATE TABLE IF NOT EXISTS unlocked_recipes (
                player_id  TEXT NOT NULL,
                world_id   TEXT NOT NULL,
                recipe_id  TEXT NOT NULL,
                unlocked_at TEXT NOT NULL,
                PRIMARY KEY (player_id, world_id, recipe_id)
            );
            CREATE TABLE IF NOT EXISTS crafted_items (
                item_uid   TEXT PRIMARY KEY,
                player_id  TEXT NOT NULL,
                world_id   TEXT NOT NULL,
                recipe_id  TEXT NOT NULL,
                item_name  TEXT NOT NULL,
                rarity     TEXT NOT NULL,
                gold_sink  INTEGER NOT NULL,
                created_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS blueprint_placements (
                placement_id TEXT PRIMARY KEY,
                player_id    TEXT NOT NULL,
                world_id     TEXT NOT NULL,
                blueprint_id TEXT NOT NULL,
                glb_name     TEXT NOT NULL,
                x REAL NOT NULL, y REAL NOT NULL, z REAL NOT NULL,
                scale_m REAL NOT NULL,
                remixed_from TEXT NOT NULL DEFAULT '',
                created_at TEXT NOT NULL
            );
        """)
        c.commit()

    # ------------------------------------------------------------------
    def gather_material(self, player_id: str, world_id: str, material_id: str,
                        qty: int = 1) -> dict[str, Any]:
        if qty <= 0:
            return {"ok": False, "error": "qty must be positive"}
        cur = self.conn.execute(
            "SELECT qty FROM player_materials WHERE player_id=? AND world_id=? AND material_id=?",
            (player_id, world_id, material_id),
        )
        row = cur.fetchone()
        if row:
            new_qty = row[0] + qty
            self.conn.execute(
                "UPDATE player_materials SET qty=? WHERE player_id=? AND world_id=? AND material_id=?",
                (new_qty, player_id, world_id, material_id),
            )
        else:
            self.conn.execute(
                "INSERT INTO player_materials (player_id, world_id, material_id, qty) VALUES (?,?,?,?)",
                (player_id, world_id, material_id, qty),
            )
        self.conn.commit()
        return {"ok": True, "material_id": material_id, "qty": new_qty if row else qty}

    def discover_recipe(self, player_id: str, world_id: str, recipe_id: str) -> dict[str, Any]:
        recipes = WORLD_RECIPES.get(world_id, [])
        if not any(r["recipe_id"] == recipe_id for r in recipes):
            return {"ok": False, "error": f"recipe {recipe_id} not found in world {world_id}"}
        cur = self.conn.execute(
            "SELECT 1 FROM unlocked_recipes WHERE player_id=? AND world_id=? AND recipe_id=?",
            (player_id, world_id, recipe_id),
        )
        if cur.fetchone():
            return {"ok": True, "recipe_id": recipe_id, "already_unlocked": True}
        self.conn.execute(
            "INSERT INTO unlocked_recipes (player_id, world_id, recipe_id, unlocked_at) VALUES (?,?,?,?)",
            (player_id, world_id, recipe_id, _utc_now()),
        )
        self.conn.commit()
        return {"ok": True, "recipe_id": recipe_id, "already_unlocked": False}

    def craft_item(self, player_id: str, world_id: str, recipe_id: str,
                   player_gold: int = 500) -> dict[str, Any]:
        recipes = WORLD_RECIPES.get(world_id, [])
        recipe = next((r for r in recipes if r["recipe_id"] == recipe_id), None)
        if recipe is None:
            return {"ok": False, "error": "recipe_not_found"}
        # Check unlocked
        cur = self.conn.execute(
            "SELECT 1 FROM unlocked_recipes WHERE player_id=? AND world_id=? AND recipe_id=?",
            (player_id, world_id, recipe_id),
        )
        if not cur.fetchone():
            return {"ok": False, "error": "recipe_not_unlocked"}
        # Check gold
        gold_sink = recipe["gold_sink"]
        if player_gold < gold_sink:
            return {"ok": False, "error": "insufficient_gold",
                    "gold_sink": gold_sink, "player_gold": player_gold}
        # Check materials (atomic)
        materials = recipe["materials"]
        remaining: dict[str, int] = {}
        for mid, need in materials.items():
            cur = self.conn.execute(
                "SELECT qty FROM player_materials WHERE player_id=? AND world_id=? AND material_id=?",
                (player_id, world_id, mid),
            )
            row = cur.fetchone()
            have = row[0] if row else 0
            if have < need:
                return {"ok": False, "error": "insufficient_materials",
                        "material_id": mid, "need": need, "have": have}
        # Deduct materials atomically
        for mid, need in materials.items():
            cur = self.conn.execute(
                "SELECT qty FROM player_materials WHERE player_id=? AND world_id=? AND material_id=?",
                (player_id, world_id, mid),
            )
            row = cur.fetchone()
            new_qty = (row[0] if row else 0) - need
            if new_qty == 0:
                self.conn.execute(
                    "DELETE FROM player_materials WHERE player_id=? AND world_id=? AND material_id=?",
                    (player_id, world_id, mid),
                )
            else:
                self.conn.execute(
                    "UPDATE player_materials SET qty=? WHERE player_id=? AND world_id=? AND material_id=?",
                    (new_qty, player_id, world_id, mid),
                )
            remaining[mid] = new_qty
        # Mint crafted item
        item_uid = str(uuid.uuid4())
        self.conn.execute(
            "INSERT INTO crafted_items (item_uid, player_id, world_id, recipe_id, item_name, rarity, gold_sink, created_at)"
            " VALUES (?,?,?,?,?,?,?,?)",
            (item_uid, player_id, world_id, recipe_id, recipe["name"], recipe["rarity"],
             gold_sink, _utc_now()),
        )
        self.conn.commit()
        return {
            "ok": True,
            "item_uid": item_uid,
            "item": {"item_uid": item_uid, "recipe_id": recipe_id, "item_name": recipe["name"],
                     "rarity": recipe["rarity"]},
            "gold_spent": gold_sink,
            "remaining_materials": remaining,
        }

    def place_blueprint(self, player_id: str, world_id: str, blueprint_id: str,
                        x: float, y: float, z: float, scale_m: float = 1.0,
                        remixed_from: str = "") -> dict[str, Any]:
        # Validate coordinates
        for name, val in [("x", x), ("y", y), ("z", z)]:
            if not math.isfinite(val):
                return {"ok": False, "error": f"non_finite_{name}"}
        if not (0.5 <= scale_m <= 4.0):
            return {"ok": False, "error": "scale_out_of_range", "scale_m": scale_m,
                    "valid_range": [0.5, 4.0]}
        # Find blueprint in world
        bps = WORLD_BLUEPRINTS.get(world_id, [])
        bp = next((b for b in bps if b["blueprint_id"] == blueprint_id), None)
        if bp is None:
            return {"ok": False, "error": "blueprint_not_found"}
        # Require recipe unlocked (blueprint crafted)
        cur = self.conn.execute(
            "SELECT 1 FROM unlocked_recipes WHERE player_id=? AND world_id=? AND recipe_id=?",
            (player_id, world_id, bp["recipe_id"]),
        )
        if not cur.fetchone():
            return {"ok": False, "error": "blueprint_not_unlocked"}
        placement_id = str(uuid.uuid4())
        self.conn.execute(
            "INSERT INTO blueprint_placements"
            " (placement_id, player_id, world_id, blueprint_id, glb_name, x, y, z, scale_m, remixed_from, created_at)"
            " VALUES (?,?,?,?,?,?,?,?,?,?,?)",
            (placement_id, player_id, world_id, blueprint_id, bp["glb_name"],
             x, y, z, scale_m, remixed_from, _utc_now()),
        )
        self.conn.commit()
        return {"ok": True, "placement_id": placement_id, "blueprint_id": blueprint_id,
                "glb_name": bp["glb_name"]}

    def get_player_craft_state(self, player_id: str, world_id: str) -> dict[str, Any]:
        mats: dict[str, int] = {}
        for row in self.conn.execute(
            "SELECT material_id, qty FROM player_materials WHERE player_id=? AND world_id=?",
            (player_id, world_id),
        ):
            mats[row[0]] = row[1]
        recipes: list[str] = []
        for row in self.conn.execute(
            "SELECT recipe_id FROM unlocked_recipes WHERE player_id=? AND world_id=?",
            (player_id, world_id),
        ):
            recipes.append(row[0])
        crafted: list[dict[str, Any]] = []
        for row in self.conn.execute(
            "SELECT item_uid, recipe_id, item_name, rarity FROM crafted_items WHERE player_id=? AND world_id=?",
            (player_id, world_id),
        ):
            crafted.append({"item_uid": row[0], "recipe_id": row[1], "item_name": row[2], "rarity": row[3]})
        placements: list[dict[str, Any]] = []
        for row in self.conn.execute(
            "SELECT placement_id, blueprint_id, glb_name, x, y, z, scale_m FROM blueprint_placements WHERE player_id=? AND world_id=?",
            (player_id, world_id),
        ):
            placements.append({"placement_id": row[0], "blueprint_id": row[1], "glb_name": row[2],
                               "x": row[3], "y": row[4], "z": row[5], "scale_m": row[6]})
        return {"player_id": player_id, "world_id": world_id,
                "materials": mats, "unlocked_recipes": recipes,
                "crafted_items": crafted, "placements": placements}

    def close(self) -> None:
        self.conn.close()


# ---------------------------------------------------------------------------
# Bench: real in-memory assertions across all 8 worlds
# ---------------------------------------------------------------------------
def bench_crafting_blueprints() -> dict[str, Any]:
    store = CraftingBlueprintStore(":memory:")
    checks: dict[str, bool] = {}
    WrongAcc = 0

    for wid in ALL_WORLDS:
        pid = f"bench_player_{wid}"
        recipes = WORLD_RECIPES.get(wid, [])
        if len(recipes) < 2:
            WrongAcc += 1
            continue
        r0 = recipes[0]

        # 1) material_gathering_ok
        mat_results = [store.gather_material(pid, wid, mid, qty=need)
                       for mid, need in r0["materials"].items()]
        all_gathered = all(r["ok"] for r in mat_results)
        state = store.get_player_craft_state(pid, wid)
        gather_ok = all_gathered and all(
            state["materials"].get(mid, 0) == need for mid, need in r0["materials"].items()
        )
        # Also test qty<=0 rejection
        bad = store.gather_material(pid, wid, "test_mat", qty=0)
        if bad["ok"]:
            gather_ok = False

        # 2) recipe_discovery_ok
        disc = store.discover_recipe(pid, wid, r0["recipe_id"])
        disc2 = store.discover_recipe(pid, wid, r0["recipe_id"])  # idempotent
        disc_ok = disc["ok"] and not disc["already_unlocked"] and disc2["ok"] and disc2["already_unlocked"]
        # Bad recipe
        bad_disc = store.discover_recipe(pid, wid, "nonexistent_recipe")
        if bad_disc["ok"]:
            disc_ok = False

        # 3) atomic_craft_consumption_ok
        craft_res = store.craft_item(pid, wid, r0["recipe_id"], player_gold=500)
        craft_ok = craft_res["ok"] and "item_uid" in craft_res and craft_res["gold_spent"] == r0["gold_sink"]
        # Verify materials deducted
        state2 = store.get_player_craft_state(pid, wid)
        for mid, need in r0["materials"].items():
            remaining = state2["materials"].get(mid, 0)
            if remaining != 0:
                craft_ok = False

        # 4) anti_dupe_insufficient_refusal_ok
        # Try to craft again without materials — should fail
        refuse_res = store.craft_item(pid, wid, r0["recipe_id"], player_gold=500)
        refuse_ok = not refuse_res["ok"] and refuse_res["error"] == "insufficient_materials"
        # Try with insufficient gold
        gather_res = store.gather_material(pid, wid, "extra_mat", qty=10)
        for mid, need in r0["materials"].items():
            store.gather_material(pid, wid, mid, qty=need)
        gold_refuse = store.craft_item(pid, wid, r0["recipe_id"], player_gold=0)
        if gold_refuse["ok"] or gold_refuse["error"] != "insufficient_gold":
            refuse_ok = False

        # 5) blueprint_3d_placement_ok
        bps = WORLD_BLUEPRINTS.get(wid, [])
        if not bps:
            bp_ok = False
        else:
            bp = bps[0]
            # Ensure blueprint's recipe is unlocked
            store.discover_recipe(pid, wid, bp["recipe_id"])
            place_res = store.place_blueprint(pid, wid, bp["blueprint_id"], 1.0, 2.0, 3.0, scale_m=1.5)
            bp_ok = place_res["ok"] and "placement_id" in place_res
            # Verify persisted
            state3 = store.get_player_craft_state(pid, wid)
            if not any(p["blueprint_id"] == bp["blueprint_id"] for p in state3["placements"]):
                bp_ok = False

        # 6) scale_guard_ok
        if not bps:
            scale_ok = False
        else:
            bp = bps[0]
            too_small = store.place_blueprint(pid, wid, bp["blueprint_id"], 0, 0, 0, scale_m=0.1)
            too_big = store.place_blueprint(pid, wid, bp["blueprint_id"], 0, 0, 0, scale_m=5.0)
            inf_coord = store.place_blueprint(pid, wid, bp["blueprint_id"], float("inf"), 0, 0)
            nan_coord = store.place_blueprint(pid, wid, bp["blueprint_id"], 0, float("nan"), 0)
            scale_ok = (not too_small["ok"] and too_small["error"] == "scale_out_of_range"
                        and not too_big["ok"] and too_big["error"] == "scale_out_of_range"
                        and not inf_coord["ok"] and not nan_coord["ok"])

        checks[f"{wid}_material_gathering_ok"] = gather_ok
        checks[f"{wid}_recipe_discovery_ok"] = disc_ok
        checks[f"{wid}_atomic_craft_consumption_ok"] = craft_ok
        checks[f"{wid}_anti_dupe_insufficient_refusal_ok"] = refuse_ok
        checks[f"{wid}_blueprint_3d_placement_ok"] = bp_ok
        checks[f"{wid}_scale_guard_ok"] = scale_ok

        for k, v in checks.items():
            if k.startswith(wid) and not v:
                WrongAcc += 1

    store.close()

    all_passed = WrongAcc == 0
    return {
        "schema": SCHEMA,
        "score_100": 100.0 if all_passed else round(100.0 * (1 - WrongAcc / (len(ALL_WORLDS) * 6)), 1),
        "passed": all_passed,
        "WrongAcc": WrongAcc,
        "worlds_covered": len(ALL_WORLDS),
        "checks": checks,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="CereWorld Crafting & Blueprint Fabrication")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--bench", action="store_true")
    args = ap.parse_args()

    if args.self_test or args.bench:
        res = bench_crafting_blueprints()
        print(json.dumps(res, indent=2))
        return 0 if res["WrongAcc"] == 0 else 1

    ap.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())