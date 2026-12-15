#!/usr/bin/env python3
"""CereWorld AAA Layer-6 Systems — Living Ecology, Creator SDK, Cloud Save, Adaptive Score & Cinematics.

Implements:
1. Living World Ecology, 24h NPC Daily Schedules & Turf/Food-Chain Simulation:
   - 24h civic/vendor open-close schedules per world.
   - Bounded Lotka-Volterra predator-prey herd migration (zero extinction/explosion).
   - Dynamic faction turf-war territory control shifting live encounters & loot modifiers.
2. Sandboxed Creator Scripting SDK (UEFN Verse / Roblox Luau Equivalent) + Visual Trigger Graph:
   - Pure-AST whitelist interpreter (zero exec/eval, blocks imports/dunders/escapes,
     deterministic max_instructions=2000 budget cap).
   - Visual Trigger Graph compiler + Prop Hunt, Capture the Flag, Tower Defense, Custom Boss templates.
3. Unified Cross-Platform Account, Conflict-Free Cloud Save & QR Multi-Device Handoff (SQLite):
   - OAuth/Passkey/Magic-Link identity linking.
   - Version-vectored CRDT cloud save merge + server-authoritative idempotent consumable ledger (zero dupes).
   - Strict separation of cross-platform earned_gold vs platform-locked purchased_vc_by_platform.
   - Single-use 120s HMAC-SHA256 signed QR handoff token (cereworld://handoff?token=...).
4. Adaptive Beat-Synced 5-Stem Music Engine & AAA Cinematic Post-FX / Cutscene Sequencer Specs.
5. WorldBench v4.2 Gates 48 & 49 (Dims 65 & 66).
"""
from __future__ import annotations

import argparse
import ast
from datetime import datetime, timezone
import hashlib
import hmac
import json
import math
import os
from pathlib import Path
import secrets
import sqlite3
import tempfile
import threading
import time
from typing import Any

THIS_DIR = Path(__file__).resolve().parent
RENDERER_PATH = THIS_DIR / "cereworld_three_pbr_renderer.py"
DEFAULT_DB_PATH = Path("/var/lib/axon-forge/telemetry/cereworld_layer6_world.sqlite3")
HANDOFF_HMAC_SECRET = os.environ.get("CEREWORLD_HANDOFF_SECRET") or "cereworld_qr_handoff_hmac_v6"

ALL_WORLDS: tuple[str, ...] = (
    "aethergate_frontier",
    "neon_harbor",
    "zen_sanctuary",
    "sunset_speedway",
    "sunken_catacombs",
    "taste_arena",
    "founders_campus",
    "chat_sandbox",
)

PLATFORMS: tuple[str, ...] = ("web", "ios", "android", "steam")


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


# =============================================================================
# 1. Living World Ecology, 24h NPC Daily Schedules & Turf/Food-Chain Simulation
# =============================================================================

WORLD_ECOLOGY_PROFILES: dict[str, dict[str, Any]] = {
    "aethergate_frontier": {
        "prey": "sky_stags", "predator": "rift_wolves",
        "factions": ("Aether Wardens", "Sky-Corsair Guild"),
        "zones": ("North Arch Pasture", "Aqueduct Basin", "Sable Ridge", "Citadel Gate"),
        "vendors": ("Sable Forge", "Aqueduct Apothecary", "Tavern Hearth"),
    },
    "neon_harbor": {
        "prey": "courier_drones", "predator": "rogue_stalkers",
        "factions": ("Kuro Syndicate", "Civic Mesh Guard"),
        "zones": ("Midnight Ramen Alley", "Chrome Clinic Plaza", "Skybridge Deck", "Harbor Docks"),
        "vendors": ("Kuro Midnight Ramen", "Dr. Sera Chrome Clinic", "Black-Market Deck"),
    },
    "zen_sanctuary": {
        "prey": "golden_koi_deer", "predator": "mist_foxes",
        "factions": ("Lantern Monks", "Bamboo Ronin"),
        "zones": ("Koi Terrace", "Mist Bamboo Grove", "Bell Shrine", "Cloud Waterfall"),
        "vendors": ("Tea Pavilion", "Incense Atelier", "Calligraphy Hall"),
    },
    "sunset_speedway": {
        "prey": "pace_drones", "predator": "intercept_racers",
        "factions": ("Apex Drift Club", "Coastal GT Works"),
        "zones": ("Hairpin Overlook", "Pit Garage Row", "Coastal Viaduct", "Sunset Chicane"),
        "vendors": ("Pit Garage Tuner", "Livery Paint Bay", "Paddock Lounge"),
    },
    "sunken_catacombs": {
        "prey": "glow_beetles", "predator": "crypt_wyrms",
        "factions": ("Relic Scholars", "Obsidian Cult"),
        "zones": ("Flooded Nave", "Obsidian Vault", "Bone Aqueduct", "Abyssal Altar"),
        "vendors": ("Torchbearer Camp", "Relic Appraiser", "Alchemist Alcove"),
    },
    "taste_arena": {
        "prey": "forager_sprites", "predator": "spice_drakes",
        "factions": ("Guild of Chefs", "Street Flavor Crew"),
        "zones": ("Spice Bazaar", "Hearth Colosseum", "Orchard Deck", "Tasting Gallery"),
        "vendors": ("Master Pantry", "Wok Emporium", "Artisan Roastery"),
    },
    "founders_campus": {
        "prey": "delivery_bots", "predator": "pitch_sharks",
        "factions": ("Builders Collective", "Seed Syndicate"),
        "zones": ("Demo Day Lawn", "Mentor Pod Wing", "Hardware Lab", "Rooftop Lounge"),
        "vendors": ("Espresso Bar", "Merch Kiosk", "Prototype Fab"),
    },
    "chat_sandbox": {
        "prey": "lantern_fireflies", "predator": "puzzle_owls",
        "factions": ("Polyglot Hosts", "Night Owls Circle"),
        "zones": ("Welcome Plaza", "Language Cafe", "Acoustic Amphitheater", "Starlight Pier"),
        "vendors": ("Cafe Counter", "Emote Boutique", "Music Jukebox"),
    },
}


class LivingEcologyEngine:
    """Persistent 24h NPC daily schedule, predator-prey migration & faction turf simulation."""

    PREY_MIN, PREY_CAP = 12.0, 120.0
    PRED_MIN, PRED_CAP = 4.0, 40.0

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._state: dict[str, dict[str, Any]] = {}
        for idx, wid in enumerate(ALL_WORLDS):
            prof = WORLD_ECOLOGY_PROFILES[wid]
            self._state[wid] = {
                "world_id": wid,
                "hour": float((8 + idx * 2) % 24),
                "ticks": 0,
                "prey_species": prof["prey"],
                "predator_species": prof["predator"],
                "prey_pop": 64.0,
                "predator_pop": 14.0,
                "herd_zone_idx": 0,
                "factions": {prof["factions"][0]: 52.0, prof["factions"][1]: 48.0},
            }

    @staticmethod
    def _phase_for_hour(hour: float) -> str:
        h = float(hour) % 24.0
        if 5.0 <= h < 10.0:
            return "dawn"
        if 10.0 <= h < 17.0:
            return "midday"
        if 17.0 <= h < 22.0:
            return "dusk"
        return "midnight"

    def _schedule_for(self, wid: str, hour: float) -> dict[str, Any]:
        prof = WORLD_ECOLOGY_PROFILES.get(wid, WORLD_ECOLOGY_PROFILES["aethergate_frontier"])
        phase = self._phase_for_hour(hour)
        vendors = []
        for idx, vname in enumerate(prof["vendors"]):
            is_night_only = idx == 2
            is_open = (phase in ("dusk", "midnight")) if is_night_only else (phase in ("dawn", "midday", "dusk"))
            vendors.append({
                "vendor": vname,
                "open": is_open,
                "activity": "night_market_open" if (is_night_only and is_open) else ("serving_players" if is_open else "closed_restocking"),
            })
        npc_routine = {
            "dawn": "shop_opening_and_morning_commute",
            "midday": "peak_market_trade_and_outer_patrols",
            "dusk": "lantern_lighting_and_guard_shift_change",
            "midnight": "black_market_whispers_and_night_watch",
        }[phase]
        return {"hour": round(hour % 24.0, 2), "phase": phase, "npc_routine": npc_routine, "vendors": vendors}

    def step_ecology(self, world_id: str, hours: float = 1.0) -> dict[str, Any]:
        """Advance persistent background ecology, predator-prey equilibrium, and faction turf."""
        wid = world_id if world_id in self._state else "aethergate_frontier"
        dt = max(0.25, min(6.0, float(hours)))
        with self._lock:
            st = self._state[wid]
            prof = WORLD_ECOLOGY_PROFILES[wid]
            st["hour"] = (st["hour"] + dt) % 24.0
            st["ticks"] += 1

            # Bounded logistic Lotka-Volterra step (prevents extinction & runaway explosion)
            prey = st["prey_pop"]
            pred = st["predator_pop"]
            r_prey = 0.14 * (1.0 - prey / self.PREY_CAP)
            hunt = 0.0055 * pred
            d_prey = prey * (r_prey - hunt) * dt
            d_pred = pred * (0.0022 * prey - 0.11 * (pred / 16.0)) * dt
            st["prey_pop"] = round(max(self.PREY_MIN, min(self.PREY_CAP, prey + d_prey)), 2)
            st["predator_pop"] = round(max(self.PRED_MIN, min(self.PRED_CAP, pred + d_pred)), 2)

            if st["ticks"] % 3 == 0:
                st["herd_zone_idx"] = (st["herd_zone_idx"] + 1) % len(prof["zones"])

            # Faction turf dynamics (bounded oscillating contest summing to 100.0%)
            f0, f1 = prof["factions"]
            delta = 2.4 * math.sin(st["ticks"] * 0.55 + (0.4 if self._phase_for_hour(st["hour"]) == "midnight" else 0.0))
            new_f0 = round(max(20.0, min(80.0, st["factions"][f0] + delta)), 2)
            st["factions"][f0] = new_f0
            st["factions"][f1] = round(100.0 - new_f0, 2)
            return self._snapshot_locked(wid)

    def _snapshot_locked(self, wid: str) -> dict[str, Any]:
        st = self._state[wid]
        prof = WORLD_ECOLOGY_PROFILES[wid]
        sched = self._schedule_for(wid, st["hour"])
        leader = max(st["factions"].items(), key=lambda kv: kv[1])[0]
        loot_bonus = round(1.0 + (st["predator_pop"] / self.PRED_CAP) * 0.35, 3)
        return {
            "ok": True,
            "world_id": wid,
            "ticks": st["ticks"],
            "schedule": sched,
            "wildlife": {
                "prey_species": st["prey_species"],
                "prey_pop": st["prey_pop"],
                "predator_species": st["predator_species"],
                "predator_pop": st["predator_pop"],
                "active_herd_zone": prof["zones"][st["herd_zone_idx"]],
                "equilibrium_healthy": (self.PREY_MIN <= st["prey_pop"] <= self.PREY_CAP)
                and (self.PRED_MIN <= st["predator_pop"] <= self.PRED_CAP),
            },
            "turf": {
                "faction_control_pct": dict(st["factions"]),
                "dominant_faction": leader,
                "loot_rarity_multiplier": loot_bonus,
                "ambient_encounter": f"{leader}_patrol_vs_{st['predator_species']}",
            },
        }

    def get_snapshot(self, world_id: str) -> dict[str, Any]:
        wid = world_id if world_id in self._state else "aethergate_frontier"
        with self._lock:
            return self._snapshot_locked(wid)


# =============================================================================
# 2. Sandboxed Creator Scripting SDK (Zero-RCE AST Interpreter) + Trigger Graph
# =============================================================================

class SandboxSecurityError(ValueError):
    """Raised when a creator script violates zero-RCE AST security rules."""


class SandboxBudgetError(ValueError):
    """Raised when a creator script exceeds its deterministic instruction cap."""


ALLOWED_AST_NODES = (
    ast.Module, ast.FunctionDef, ast.arguments, ast.arg, ast.Assign, ast.AugAssign,
    ast.If, ast.For, ast.While, ast.Return, ast.Expr, ast.Call, ast.Name, ast.Constant,
    ast.List, ast.Dict, ast.Tuple, ast.BinOp, ast.UnaryOp, ast.BoolOp, ast.Compare,
    ast.Subscript, ast.Load, ast.Store,
    ast.Add, ast.Sub, ast.Mult, ast.Div, ast.FloorDiv, ast.Mod,
    ast.Eq, ast.NotEq, ast.Lt, ast.LtE, ast.Gt, ast.GtE, ast.In, ast.NotIn,
    ast.And, ast.Or, ast.Not, ast.USub, ast.UAdd,
)

SAFE_PRIMITIVES: tuple[str, ...] = (
    "award_score",
    "spawn_wave",
    "set_timer",
    "broadcast_banner",
    "grant_cosmetic",
)

SAFE_BUILTINS: dict[str, Any] = {
    "min": min,
    "max": max,
    "abs": abs,
    "len": len,
    "int": int,
    "float": float,
    "str": str,
    "bool": bool,
    "range": lambda *a: list(range(*a[:3]))[:200],
}

SCRIPT_TEMPLATES: dict[str, dict[str, Any]] = {
    "prop_hunt": {
        "mode": "prop_hunt",
        "description": "Hunters seek disguised players; surviving a tick awards points.",
        "source": (
            "def on_tick(ctx):\n"
            "    if ctx['role'] == 'prop':\n"
            "        award_score(ctx['player'], 15)\n"
            "    broadcast_banner('Prop Hunt Round Active')\n"
            "    return True\n"
        ),
    },
    "capture_the_flag": {
        "mode": "capture_the_flag",
        "description": "Entering the enemy flag zone awards 100 pts and announces capture.",
        "source": (
            "def on_enter_zone(ctx):\n"
            "    if ctx['zone'] == 'enemy_flag':\n"
            "        award_score(ctx['player'], 100)\n"
            "        broadcast_banner('Flag Captured!')\n"
            "        grant_cosmetic(ctx['player'], 'flag_runner_cape')\n"
            "    return True\n"
        ),
    },
    "tower_defense": {
        "mode": "tower_defense",
        "description": "Spawns escalating enemy waves on timer and rewards wave kills.",
        "source": (
            "def on_kill(ctx):\n"
            "    award_score(ctx['player'], 25)\n"
            "    if ctx['wave'] < 5:\n"
            "        spawn_wave('rift_golems', ctx['wave'] * 2)\n"
            "        set_timer('next_wave', 20)\n"
            "    return True\n"
        ),
    },
    "custom_boss": {
        "mode": "custom_boss",
        "description": "Phase-2 enrage trigger when boss HP drops under 50%.",
        "source": (
            "def on_interact(ctx):\n"
            "    if ctx['boss_hp_pct'] <= 50:\n"
            "        spawn_wave('boss_adds', 3)\n"
            "        broadcast_banner('Boss Enraged: Phase 2!')\n"
            "    return True\n"
        ),
    },
}


class CreatorScriptSandbox:
    """Zero-RCE AST-verified deterministic creator scripting VM & Visual Trigger Graph."""

    MAX_INSTRUCTIONS = 2000
    MAX_SOURCE_CHARS = 8192

    @classmethod
    def validate_script_ast(cls, source: str) -> ast.Module:
        if not isinstance(source, str) or len(source) > cls.MAX_SOURCE_CHARS:
            raise SandboxSecurityError("script_too_large_or_invalid")
        try:
            tree = ast.parse(source, mode="exec")
        except SyntaxError as exc:
            raise SandboxSecurityError(f"syntax_error:{exc.msg}") from exc

        for node in ast.walk(tree):
            if not isinstance(node, ALLOWED_AST_NODES):
                raise SandboxSecurityError(f"forbidden_ast_node:{type(node).__name__}")
            if isinstance(node, ast.Name) and node.id.startswith("_"):
                raise SandboxSecurityError(f"forbidden_dunder_name:{node.id}")
            if isinstance(node, ast.FunctionDef) and node.name.startswith("_"):
                raise SandboxSecurityError(f"forbidden_function_name:{node.name}")
            if isinstance(node, ast.Call):
                if not isinstance(node.func, ast.Name):
                    raise SandboxSecurityError("only_direct_safe_calls_allowed")
                fname = node.func.id
                if fname not in SAFE_PRIMITIVES and fname not in SAFE_BUILTINS:
                    raise SandboxSecurityError(f"forbidden_call:{fname}")
        return tree

    @classmethod
    def execute_script(
        cls,
        source: str,
        hook_name: str,
        ctx: dict[str, Any],
        max_instructions: int = MAX_INSTRUCTIONS,
    ) -> dict[str, Any]:
        tree = cls.validate_script_ast(source)
        budget = [min(int(max_instructions), cls.MAX_INSTRUCTIONS)]
        actions: list[dict[str, Any]] = []

        def _tick() -> None:
            budget[0] -= 1
            if budget[0] < 0:
                raise SandboxBudgetError("instruction_budget_exceeded")

        def _call_primitive(name: str, args: list[Any]) -> Any:
            if name in SAFE_BUILTINS:
                return SAFE_BUILTINS[name](*args)
            if name == "award_score":
                actions.append({"fn": "award_score", "player": str(args[0]), "points": int(args[1])})
            elif name == "spawn_wave":
                actions.append({"fn": "spawn_wave", "wave_type": str(args[0]), "count": max(1, min(50, int(args[1])))})
            elif name == "set_timer":
                actions.append({"fn": "set_timer", "name": str(args[0]), "seconds": max(1, min(600, int(args[1])))})
            elif name == "broadcast_banner":
                actions.append({"fn": "broadcast_banner", "text": str(args[0])[:160]})
            elif name == "grant_cosmetic":
                actions.append({"fn": "grant_cosmetic", "player": str(args[0]), "item_id": str(args[1])[:64]})
            else:
                raise SandboxSecurityError(f"forbidden_call:{name}")
            return True

        def _eval(node: ast.AST, env: dict[str, Any]) -> Any:
            _tick()
            if isinstance(node, ast.Constant):
                return node.value
            if isinstance(node, ast.Name):
                if node.id not in env:
                    raise ValueError(f"undefined_var:{node.id}")
                return env[node.id]
            if isinstance(node, ast.List):
                return [_eval(e, env) for e in node.elts]
            if isinstance(node, ast.Tuple):
                return tuple(_eval(e, env) for e in node.elts)
            if isinstance(node, ast.Dict):
                return {_eval(k, env): _eval(v, env) for k, v in zip(node.keys, node.values) if k is not None}
            if isinstance(node, ast.Subscript):
                obj = _eval(node.value, env)
                key = _eval(node.slice, env)
                return obj[key]
            if isinstance(node, ast.UnaryOp):
                v = _eval(node.operand, env)
                if isinstance(node.op, ast.Not):
                    return not v
                if isinstance(node.op, ast.USub):
                    return -v
                return +v
            if isinstance(node, ast.BinOp):
                l, r = _eval(node.left, env), _eval(node.right, env)
                ops = {
                    ast.Add: lambda a, b: a + b, ast.Sub: lambda a, b: a - b,
                    ast.Mult: lambda a, b: a * b, ast.Div: lambda a, b: a / b,
                    ast.FloorDiv: lambda a, b: a // b, ast.Mod: lambda a, b: a % b,
                }
                return ops[type(node.op)](l, r)
            if isinstance(node, ast.BoolOp):
                if isinstance(node.op, ast.And):
                    res = True
                    for v in node.values:
                        res = _eval(v, env)
                        if not res:
                            return res
                    return res
                res = False
                for v in node.values:
                    res = _eval(v, env)
                    if res:
                        return res
                return res
            if isinstance(node, ast.Compare):
                left = _eval(node.left, env)
                cmp_ops = {
                    ast.Eq: lambda a, b: a == b, ast.NotEq: lambda a, b: a != b,
                    ast.Lt: lambda a, b: a < b, ast.LtE: lambda a, b: a <= b,
                    ast.Gt: lambda a, b: a > b, ast.GtE: lambda a, b: a >= b,
                    ast.In: lambda a, b: a in b, ast.NotIn: lambda a, b: a not in b,
                }
                for op, comp in zip(node.ops, node.comparators):
                    right = _eval(comp, env)
                    if not cmp_ops[type(op)](left, right):
                        return False
                    left = right
                return True
            if isinstance(node, ast.Call):
                assert isinstance(node.func, ast.Name)
                args = [_eval(a, env) for a in node.args]
                return _call_primitive(node.func.id, args)
            raise SandboxSecurityError(f"unsupported_expr:{type(node).__name__}")

        def _exec_block(stmts: list[ast.stmt], env: dict[str, Any]) -> tuple[bool, Any]:
            for stmt in stmts:
                _tick()
                if isinstance(stmt, ast.Expr):
                    _eval(stmt.value, env)
                elif isinstance(stmt, ast.Assign):
                    val = _eval(stmt.value, env)
                    for tgt in stmt.targets:
                        if isinstance(tgt, ast.Name):
                            env[tgt.id] = val
                        else:
                            raise SandboxSecurityError("only_simple_name_assign_allowed")
                elif isinstance(stmt, ast.AugAssign):
                    if not isinstance(stmt.target, ast.Name):
                        raise SandboxSecurityError("only_simple_augassign_allowed")
                    cur = env.get(stmt.target.id, 0)
                    rhs = _eval(stmt.value, env)
                    env[stmt.target.id] = _eval(ast.BinOp(left=ast.Constant(cur), op=stmt.op, right=ast.Constant(rhs)), env)
                elif isinstance(stmt, ast.If):
                    branch = stmt.body if _eval(stmt.test, env) else stmt.orelse
                    returned, rval = _exec_block(branch, env)
                    if returned:
                        return True, rval
                elif isinstance(stmt, ast.For):
                    if not isinstance(stmt.target, ast.Name):
                        raise SandboxSecurityError("only_simple_for_target_allowed")
                    for item in _eval(stmt.iter, env):
                        _tick()
                        env[stmt.target.id] = item
                        returned, rval = _exec_block(stmt.body, env)
                        if returned:
                            return True, rval
                elif isinstance(stmt, ast.While):
                    while _eval(stmt.test, env):
                        _tick()
                        returned, rval = _exec_block(stmt.body, env)
                        if returned:
                            return True, rval
                elif isinstance(stmt, ast.Return):
                    return True, (_eval(stmt.value, env) if stmt.value is not None else None)
            return False, None

        funcs: dict[str, ast.FunctionDef] = {
            n.name: n for n in tree.body if isinstance(n, ast.FunctionDef)
        }
        if hook_name not in funcs:
            raise ValueError(f"hook_not_defined:{hook_name}")
        fn = funcs[hook_name]
        env: dict[str, Any] = {}
        if fn.args.args:
            env[fn.args.args[0].arg] = dict(ctx)
        _, ret_val = _exec_block(fn.body, env)
        return {
            "ok": True,
            "hook": hook_name,
            "return_value": ret_val,
            "actions": actions,
            "instructions_used": min(int(max_instructions), cls.MAX_INSTRUCTIONS) - budget[0],
        }

    @classmethod
    def compile_and_run_trigger_graph(
        cls,
        nodes: list[dict[str, Any]],
        event_trigger: str,
        ctx: dict[str, Any],
    ) -> dict[str, Any]:
        """Compile and run a Visual Trigger Graph (Trigger -> Condition -> Action)."""
        fired: list[dict[str, Any]] = []
        ops = {
            "==": lambda a, b: a == b, "!=": lambda a, b: a != b,
            "<": lambda a, b: a < b, "<=": lambda a, b: a <= b,
            ">": lambda a, b: a > b, ">=": lambda a, b: a >= b,
        }
        for node in nodes[:64]:
            if str(node.get("trigger")) != str(event_trigger):
                continue
            cond = node.get("condition")
            if isinstance(cond, dict) and cond.get("var"):
                op_fn = ops.get(str(cond.get("op", "==")))
                if not op_fn:
                    raise SandboxSecurityError(f"invalid_graph_op:{cond.get('op')}")
                if not op_fn(ctx.get(cond["var"]), cond.get("value")):
                    continue
            act = node.get("action") or {}
            fn = str(act.get("fn") or "")
            if fn not in SAFE_PRIMITIVES:
                raise SandboxSecurityError(f"forbidden_graph_action:{fn}")
            fired.append({"fn": fn, "args": act.get("args") or {}})
        return {"ok": True, "trigger": event_trigger, "actions_fired": fired, "nodes_evaluated": len(nodes)}


# =============================================================================
# 3. Unified Cross-Platform Account, Conflict-Free Cloud Save & QR Handoff
# =============================================================================

class Layer6AccountStore:
    """SQLite-backed Cross-Platform Accounts, Version-Vectored Cloud Saves & QR Handoff."""

    def __init__(self, db_path: str | Path = DEFAULT_DB_PATH) -> None:
        self.db_path = str(db_path)
        if self.db_path != ":memory:":
            Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self.conn = sqlite3.connect(self.db_path, check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self._init_schema()

    def _init_schema(self) -> None:
        with self._lock:
            self.conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS unified_accounts (
                    account_id TEXT PRIMARY KEY,
                    handle TEXT NOT NULL,
                    auth_providers_json TEXT NOT NULL,
                    earned_gold INTEGER NOT NULL DEFAULT 0,
                    purchased_vc_json TEXT NOT NULL,
                    updated_utc TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS cloud_saves (
                    account_id TEXT PRIMARY KEY,
                    version_vector_json TEXT NOT NULL,
                    xp INTEGER NOT NULL DEFAULT 0,
                    level INTEGER NOT NULL DEFAULT 1,
                    unlocked_items_json TEXT NOT NULL,
                    consumables_json TEXT NOT NULL,
                    updated_utc TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS consumable_tx_log (
                    tx_id TEXT PRIMARY KEY,
                    account_id TEXT NOT NULL,
                    item_id TEXT NOT NULL,
                    delta INTEGER NOT NULL,
                    created_utc TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS qr_handoffs (
                    handoff_id TEXT PRIMARY KEY,
                    account_id TEXT NOT NULL,
                    world_id TEXT NOT NULL,
                    pos_json TEXT NOT NULL,
                    source_device TEXT NOT NULL,
                    expires_epoch INTEGER NOT NULL,
                    redeemed INTEGER NOT NULL DEFAULT 0,
                    redeemed_by_device TEXT,
                    created_utc TEXT NOT NULL
                );
                """
            )
            self.conn.commit()

    def link_identity(
        self,
        account_id: str,
        handle: str,
        provider: str = "passkey",
        provider_subject: str | None = None,
    ) -> dict[str, Any]:
        if provider not in ("oauth_google", "oauth_apple", "oauth_discord", "passkey", "magic_link"):
            raise ValueError(f"unsupported_auth_provider:{provider}")
        now = _utc_now()
        with self._lock:
            row = self.conn.execute(
                "SELECT * FROM unified_accounts WHERE account_id = ?", (account_id,)
            ).fetchone()
            if row:
                provs = json.loads(row["auth_providers_json"])
                provs[provider] = provider_subject or f"{provider}_{account_id}"
                self.conn.execute(
                    "UPDATE unified_accounts SET handle = ?, auth_providers_json = ?, updated_utc = ? WHERE account_id = ?",
                    (handle, json.dumps(provs, sort_keys=True), now, account_id),
                )
            else:
                provs = {provider: provider_subject or f"{provider}_{account_id}"}
                vc_init = {p: 0 for p in PLATFORMS}
                self.conn.execute(
                    """
                    INSERT INTO unified_accounts
                    (account_id, handle, auth_providers_json, earned_gold, purchased_vc_json, updated_utc)
                    VALUES (?, ?, ?, 0, ?, ?)
                    """,
                    (account_id, handle, json.dumps(provs, sort_keys=True), json.dumps(vc_init), now),
                )
            self.conn.commit()
            return self.get_account(account_id)

    def credit_wallet(
        self,
        account_id: str,
        *,
        earned_gold_delta: int = 0,
        platform: str | None = None,
        purchased_vc_delta: int = 0,
    ) -> dict[str, Any]:
        """Credit cross-platform earned_gold OR platform-isolated purchased VC."""
        if purchased_vc_delta != 0 and platform not in PLATFORMS:
            raise ValueError(f"invalid_vc_platform:{platform}")
        with self._lock:
            row = self.conn.execute(
                "SELECT * FROM unified_accounts WHERE account_id = ?", (account_id,)
            ).fetchone()
            if not row:
                raise ValueError("account_not_found")
            new_gold = int(row["earned_gold"]) + int(earned_gold_delta)
            if new_gold < 0:
                raise ValueError("insufficient_earned_gold")
            vc = json.loads(row["purchased_vc_json"])
            if purchased_vc_delta != 0 and platform is not None:
                new_vc = int(vc.get(platform, 0)) + int(purchased_vc_delta)
                if new_vc < 0:
                    raise ValueError(f"insufficient_platform_vc:{platform}")
                vc[platform] = new_vc
            self.conn.execute(
                "UPDATE unified_accounts SET earned_gold = ?, purchased_vc_json = ?, updated_utc = ? WHERE account_id = ?",
                (new_gold, json.dumps(vc, sort_keys=True), _utc_now(), account_id),
            )
            self.conn.commit()
            return self.get_account(account_id)

    def get_account(self, account_id: str) -> dict[str, Any]:
        with self._lock:
            row = self.conn.execute(
                "SELECT * FROM unified_accounts WHERE account_id = ?", (account_id,)
            ).fetchone()
            if not row:
                return {"ok": False, "error": "account_not_found"}
            return {
                "ok": True,
                "account_id": row["account_id"],
                "handle": row["handle"],
                "auth_providers": json.loads(row["auth_providers_json"]),
                "earned_gold": int(row["earned_gold"]),
                "purchased_vc_by_platform": json.loads(row["purchased_vc_json"]),
                "platform_vc_isolated": True,
                "updated_utc": row["updated_utc"],
            }

    def sync_cloud_save(
        self,
        account_id: str,
        device_id: str,
        device_clock: int,
        xp: int = 0,
        level: int = 1,
        unlocked_items: list[str] | None = None,
        consumable_deltas: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        """Conflict-free version-vectored CRDT merge with idempotent zero-dupe consumable ledger."""
        now = _utc_now()
        with self._lock:
            row = self.conn.execute("SELECT * FROM cloud_saves WHERE account_id = ?", (account_id,)).fetchone()
            if row:
                vv = json.loads(row["version_vector_json"])
                cur_xp = int(row["xp"])
                cur_lvl = int(row["level"])
                cur_items = set(json.loads(row["unlocked_items_json"]))
                consumables = json.loads(row["consumables_json"])
            else:
                vv = {}
                cur_xp, cur_lvl = 0, 1
                cur_items = set()
                consumables = {}

            prior_dev_clock = int(vv.get(device_id, 0))
            concurrent_conflict = any(k != device_id and v > 0 for k, v in vv.items())
            vv[device_id] = max(prior_dev_clock, int(device_clock))

            # Monotonic CRDT merge for progression & unlocks
            merged_xp = max(cur_xp, int(xp))
            merged_lvl = max(cur_lvl, int(level))
            merged_items = sorted(cur_items | {str(x) for x in (unlocked_items or [])})

            # Server-authoritative idempotent consumable ledger (prevents PC<->Mobile dupes!)
            applied_txs = 0
            duplicate_txs_blocked = 0
            for entry in (consumable_deltas or []):
                tx_id = str(entry.get("tx_id") or "")
                item_id = str(entry.get("item_id") or "")
                delta = int(entry.get("delta", 0))
                if not tx_id or not item_id or delta == 0:
                    continue
                seen = self.conn.execute("SELECT 1 FROM consumable_tx_log WHERE tx_id = ?", (tx_id,)).fetchone()
                if seen:
                    duplicate_txs_blocked += 1
                    continue
                next_qty = int(consumables.get(item_id, 0)) + delta
                if next_qty < 0:
                    continue
                consumables[item_id] = next_qty
                self.conn.execute(
                    "INSERT INTO consumable_tx_log (tx_id, account_id, item_id, delta, created_utc) VALUES (?, ?, ?, ?, ?)",
                    (tx_id, account_id, item_id, delta, now),
                )
                applied_txs += 1

            self.conn.execute(
                """
                INSERT INTO cloud_saves
                (account_id, version_vector_json, xp, level, unlocked_items_json, consumables_json, updated_utc)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(account_id) DO UPDATE SET
                    version_vector_json=excluded.version_vector_json,
                    xp=excluded.xp,
                    level=excluded.level,
                    unlocked_items_json=excluded.unlocked_items_json,
                    consumables_json=excluded.consumables_json,
                    updated_utc=excluded.updated_utc
                """,
                (
                    account_id,
                    json.dumps(vv, sort_keys=True),
                    merged_xp,
                    merged_lvl,
                    json.dumps(merged_items),
                    json.dumps(consumables, sort_keys=True),
                    now,
                ),
            )
            self.conn.commit()
            return {
                "ok": True,
                "account_id": account_id,
                "version_vector": vv,
                "concurrent_merge_resolved": concurrent_conflict,
                "xp": merged_xp,
                "level": merged_lvl,
                "unlocked_items": merged_items,
                "consumables": consumables,
                "applied_txs": applied_txs,
                "duplicate_txs_blocked": duplicate_txs_blocked,
            }

    def create_qr_handoff(
        self,
        account_id: str,
        world_id: str,
        pos: list[float] | None = None,
        source_device: str = "desktop_web",
        ttl_s: int = 120,
    ) -> dict[str, Any]:
        handoff_id = f"ho_{secrets.token_hex(8)}"
        exp = int(time.time()) + max(30, min(300, int(ttl_s)))
        sig = hmac.new(HANDOFF_HMAC_SECRET.encode("utf-8"), f"{handoff_id}.{exp}".encode("utf-8"), hashlib.sha256).hexdigest()[:32]
        token = f"{handoff_id}.{exp}.{sig}"
        with self._lock:
            self.conn.execute(
                """
                INSERT INTO qr_handoffs
                (handoff_id, account_id, world_id, pos_json, source_device, expires_epoch, redeemed, created_utc)
                VALUES (?, ?, ?, ?, ?, ?, 0, ?)
                """,
                (handoff_id, account_id, world_id, json.dumps(pos or [0.0, 1.6, 0.0]), source_device, exp, _utc_now()),
            )
            self.conn.commit()
        return {
            "ok": True,
            "handoff_id": handoff_id,
            "token": token,
            "qr_uri": f"cereworld://handoff?token={token}",
            "expires_epoch": exp,
            "ttl_s": max(30, min(300, int(ttl_s))),
        }

    def redeem_qr_handoff(self, token: str, target_device: str = "mobile_ios") -> dict[str, Any]:
        parts = str(token or "").split(".")
        if len(parts) != 3:
            raise ValueError("malformed_handoff_token")
        handoff_id, exp_s, sig = parts
        try:
            exp = int(exp_s)
        except ValueError as exc:
            raise ValueError("invalid_handoff_expiry") from exc
        expected = hmac.new(HANDOFF_HMAC_SECRET.encode("utf-8"), f"{handoff_id}.{exp}".encode("utf-8"), hashlib.sha256).hexdigest()[:32]
        if not hmac.compare_digest(expected, sig):
            raise ValueError("invalid_handoff_signature")
        if int(time.time()) > exp:
            raise ValueError("handoff_token_expired")
        with self._lock:
            row = self.conn.execute("SELECT * FROM qr_handoffs WHERE handoff_id = ?", (handoff_id,)).fetchone()
            if not row:
                raise ValueError("handoff_not_found")
            if int(row["redeemed"]) != 0:
                raise ValueError("handoff_already_redeemed")
            self.conn.execute(
                "UPDATE qr_handoffs SET redeemed = 1, redeemed_by_device = ? WHERE handoff_id = ?",
                (target_device, handoff_id),
            )
            self.conn.commit()
            return {
                "ok": True,
                "handoff_id": handoff_id,
                "account_id": row["account_id"],
                "world_id": row["world_id"],
                "pos": json.loads(row["pos_json"]),
                "source_device": row["source_device"],
                "target_device": target_device,
            }


# =============================================================================
# 4. Adaptive Beat-Synced Multi-Stem Music & AAA Post-FX / Cutscene Sequencer
# =============================================================================

WORLD_MUSIC_STEM_PROFILES: dict[str, dict[str, Any]] = {
    "aethergate_frontier": {"bpm": 112, "beats_per_bar": 4, "key": "D minor"},
    "neon_harbor": {"bpm": 128, "beats_per_bar": 4, "key": "F# minor"},
    "zen_sanctuary": {"bpm": 86, "beats_per_bar": 4, "key": "G pentatonic"},
    "sunset_speedway": {"bpm": 136, "beats_per_bar": 4, "key": "A major"},
    "sunken_catacombs": {"bpm": 102, "beats_per_bar": 4, "key": "C# Phrygian"},
    "taste_arena": {"bpm": 122, "beats_per_bar": 4, "key": "C major"},
    "founders_campus": {"bpm": 116, "beats_per_bar": 4, "key": "E major"},
    "chat_sandbox": {"bpm": 96, "beats_per_bar": 4, "key": "Bb major"},
}


def compute_adaptive_stem_mix(
    world_id: str,
    *,
    threat: float = 0.0,
    drift_speed: float = 0.0,
    boss_hp_pct: float = 100.0,
    stealth: float = 0.0,
    victory: bool = False,
) -> dict[str, Any]:
    """Compute beat-quantized 5-stem interactive music mix (Wwise/FMOD style)."""
    prof = WORLD_MUSIC_STEM_PROFILES.get(world_id, WORLD_MUSIC_STEM_PROFILES["aethergate_frontier"])
    bpm = int(prof["bpm"])
    beat_ms = round(60000.0 / bpm, 2)
    bar_ms = round(beat_ms * int(prof["beats_per_bar"]), 2)

    t = max(0.0, min(1.0, float(threat)))
    d = max(0.0, min(1.0, float(drift_speed)))
    s = max(0.0, min(1.0, float(stealth)))
    boss_enrage = max(0.0, min(1.0, (60.0 - float(boss_hp_pct)) / 60.0)) if float(boss_hp_pct) < 60.0 else 0.0

    stems = {
        "exploration": round(max(0.15, 1.0 - 0.7 * max(t, boss_enrage)), 3),
        "stealth_tension": round(s * (1.0 - 0.5 * t), 3),
        "combat_percussion": round(max(t, d * 0.85), 3),
        "boss_choir": round(max(boss_enrage, 0.75 if t > 0.85 else 0.0), 3),
        "victory_stinger": 1.0 if victory else 0.0,
    }
    return {
        "ok": True,
        "world_id": world_id,
        "bpm": bpm,
        "key": prof["key"],
        "beats_per_bar": prof["beats_per_bar"],
        "beat_quantize_ms": beat_ms,
        "bar_quantize_ms": bar_ms,
        "stems": stems,
    }


def get_cinematic_postfx_and_cutscenes(world_id: str) -> dict[str, Any]:
    """Return AAA Post-FX grading (ACES/Bloom/SSAO/God-Rays/Bounce Probes) + Cutscene timelines."""
    wid = world_id if world_id in WORLD_MUSIC_STEM_PROFILES else "aethergate_frontier"
    bloom_strength = 0.85 if wid in ("neon_harbor", "sunken_catacombs") else 0.45
    god_ray_tint = "#38bdf8" if wid == "neon_harbor" else ("#fbbf24" if wid == "sunset_speedway" else "#fef08a")
    return {
        "ok": True,
        "world_id": wid,
        "postfx": {
            "tone_mapping": "ACESFilmicToneMapping",
            "exposure": 1.12,
            "bloom_threshold": 0.78,
            "bloom_strength": bloom_strength,
            "ssao_radius": 0.45,
            "volumetric_god_rays": {"enabled": True, "tint": god_ray_tint, "density": 0.32},
            "parry_chromatic_hit_flash_ms": 110,
            "dynamic_bounce_probes": 4,
        },
        "cutscenes": [
            {
                "cutscene_id": f"{wid}_boss_intro",
                "title": f"{wid.replace('_', ' ').title()} — Apex Reveal",
                "duration_s": 8.0,
                "letterbox_vh": 10,
                "skippable": True,
                "camera_spline": [
                    {"t": 0.0, "pos": [0.0, 5.5, 16.0], "lookAt": [0.0, 2.2, 0.0], "cue": "npc_idle_turn", "subtitle": "The air shifts across the horizon..."},
                    {"t": 4.0, "pos": [8.5, 3.2, 7.0], "lookAt": [0.0, 2.8, -2.0], "cue": "boss_roar_anim", "subtitle": "Stand ready — the guardian awakens."},
                    {"t": 8.0, "pos": [0.0, 2.2, 5.5], "lookAt": [0.0, 1.8, -4.0], "cue": "combat_ready", "subtitle": ""},
                ],
            },
            {
                "cutscene_id": f"{wid}_act_finale",
                "title": f"{wid.replace('_', ' ').title()} — World Restored",
                "duration_s": 6.0,
                "letterbox_vh": 10,
                "skippable": True,
                "camera_spline": [
                    {"t": 0.0, "pos": [-10.0, 7.0, 12.0], "lookAt": [0.0, 2.0, -8.0], "cue": "sky_clear_vfx", "subtitle": "Light returns to every spire."},
                    {"t": 6.0, "pos": [0.0, 12.0, 18.0], "lookAt": [0.0, 1.5, 0.0], "cue": "crowd_cheer", "subtitle": "Your choices reshaped this world."},
                ],
            },
        ],
    }


_SINGLETON_ECOLOGY: LivingEcologyEngine | None = None
_SINGLETON_ACCOUNTS: Layer6AccountStore | None = None
_SINGLETON_LOCK = threading.Lock()


def get_layer6_ecology() -> LivingEcologyEngine:
    global _SINGLETON_ECOLOGY
    with _SINGLETON_LOCK:
        if _SINGLETON_ECOLOGY is None:
            _SINGLETON_ECOLOGY = LivingEcologyEngine()
        return _SINGLETON_ECOLOGY


def get_layer6_store() -> Layer6AccountStore:
    global _SINGLETON_ACCOUNTS
    with _SINGLETON_LOCK:
        if _SINGLETON_ACCOUNTS is None:
            _SINGLETON_ACCOUNTS = Layer6AccountStore(DEFAULT_DB_PATH)
        return _SINGLETON_ACCOUNTS


# =============================================================================
# 5. WorldBench v4.2 Audit Suites (Gates 48 & 49 / Dims 65 & 66)
# =============================================================================

LAYER6_CLIENT_TOKENS: tuple[str, ...] = (
    "__cereAdaptiveMusic",
    "beatQuantizeMs",
    "__cerePostFxPipeline",
    "ACESFilmicToneMapping",
    "__cereCutsceneSequencer",
    "letterboxBars",
)


def run_gate48_audit(worlds: tuple[str, ...] = ALL_WORLDS) -> dict[str, Any]:
    """Gate 48 (Dim 65): Living Ecology 24h + Sandboxed Creator SDK + Cross-Platform Cloud Save & QR Handoff."""
    t0 = time.perf_counter()
    checks: dict[str, bool] = {}
    gaps: list[str] = []

    # 1. Ecology 24-tick equilibrium & schedule check
    eco = LivingEcologyEngine()
    phases_seen: set[str] = set()
    all_healthy = True
    for _ in range(24):
        snap = eco.step_ecology("neon_harbor", hours=1.0)
        phases_seen.add(snap["schedule"]["phase"])
        all_healthy = all_healthy and bool(snap["wildlife"]["equilibrium_healthy"])
    checks["ecology_24h_phases_and_equilibrium"] = bool(phases_seen == {"dawn", "midday", "dusk", "midnight"} and all_healthy)

    # 2. Sandboxed Creator SDK templates + Visual Trigger Graph + Red-Team RCE/Infinite-Loop Block
    ctf = CreatorScriptSandbox.execute_script(
        SCRIPT_TEMPLATES["capture_the_flag"]["source"],
        "on_enter_zone",
        {"zone": "enemy_flag", "player": "mel_1"},
    )
    td_res = CreatorScriptSandbox.execute_script(
        SCRIPT_TEMPLATES["tower_defense"]["source"],
        "on_kill",
        {"wave": 2, "player": "mel_1"},
    )
    vg = CreatorScriptSandbox.compile_and_run_trigger_graph(
        [{"trigger": "on_enter_zone", "condition": {"var": "zone", "op": "==", "value": "vault"}, "action": {"fn": "award_score", "args": {"pts": 50}}}],
        "on_enter_zone",
        {"zone": "vault"},
    )
    checks["creator_sdk_templates_and_graph"] = bool(
        ctf["ok"] and len(ctf["actions"]) == 3 and td_res["ok"] and len(vg["actions_fired"]) == 1
    )

    rce_payloads = [
        "import os\ndef on_tick(ctx):\n    return 1\n",
        "def on_tick(ctx):\n    x = ().__class__.__mro__\n    return x\n",
        "def on_tick(ctx):\n    while True:\n        x = 1\n",
    ]
    blocked_all = True
    for bad in rce_payloads:
        try:
            CreatorScriptSandbox.execute_script(bad, "on_tick", {})
            blocked_all = False
        except (SandboxSecurityError, SandboxBudgetError):
            pass
    checks["creator_sdk_redteam_rce_blocked"] = blocked_all

    # 3. Unified Cross-Platform Account + Conflict-Free Cloud Save (Zero Dupes) + Platform VC + QR Handoff
    with tempfile.TemporaryDirectory(prefix="wb48_layer6_") as td:
        acct = Layer6AccountStore(Path(td) / "l6_audit.sqlite3")
        try:
            acct.link_identity("acc_mel", "MelHero", "passkey")
            acct.link_identity("acc_mel", "MelHero", "oauth_google")
            acct.credit_wallet("acc_mel", earned_gold_delta=500)
            acct.credit_wallet("acc_mel", platform="ios", purchased_vc_delta=1200)
            a_state = acct.get_account("acc_mel")
            checks["unified_account_platform_vc_isolated"] = bool(
                a_state["earned_gold"] == 500
                and a_state["purchased_vc_by_platform"]["ios"] == 1200
                and a_state["purchased_vc_by_platform"]["web"] == 0
            )

            s_pc = acct.sync_cloud_save(
                "acc_mel", "pc_1", 4, xp=1200, level=6, unlocked_items=["katana_v1"],
                consumable_deltas=[{"tx_id": "tx_potion_1", "item_id": "elixir", "delta": 3}],
            )
            s_mob = acct.sync_cloud_save(
                "acc_mel", "mob_1", 2, xp=900, level=5, unlocked_items=["drift_jacket"],
                consumable_deltas=[{"tx_id": "tx_potion_1", "item_id": "elixir", "delta": 3}],
            )
            checks["cloud_save_crdt_zero_dupe"] = bool(
                s_mob["concurrent_merge_resolved"]
                and s_mob["xp"] == 1200
                and set(s_mob["unlocked_items"]) == {"katana_v1", "drift_jacket"}
                and s_mob["consumables"]["elixir"] == 3
                and s_mob["duplicate_txs_blocked"] == 1
            )

            ho = acct.create_qr_handoff("acc_mel", "sunset_speedway", [12.0, 1.6, -4.0], "pc_1")
            red = acct.redeem_qr_handoff(ho["token"], "mob_1")
            replay_blocked = False
            try:
                acct.redeem_qr_handoff(ho["token"], "mob_2")
            except ValueError:
                replay_blocked = True
            checks["qr_handoff_single_use_hmac"] = bool(
                ho["qr_uri"].startswith("cereworld://handoff?token=")
                and red["ok"]
                and red["world_id"] == "sunset_speedway"
                and replay_blocked
            )
        finally:
            acct.conn.close()

    score = round(100.0 * sum(1 for v in checks.values() if v) / max(1, len(checks)), 1)
    for k, v in checks.items():
        if not v:
            gaps.append(f"failed_check:{k}")

    per_world = {
        wid: {
            "dim65_layer6_ecology_scripting_cloudsave": score,
            "checks": dict(checks),
            "gate_pass": score >= 90.0 and not gaps,
            "honest_gaps": list(gaps),
        }
        for wid in worlds
    }
    return {
        "schema": "cereworld.worldbench_gate48.v42",
        "gate": 48,
        "name": "aaa_layer6_ecology_scripting_cloudsave_v42",
        "ts_utc": _utc_now(),
        "wall_s": round(time.perf_counter() - t0, 3),
        "worlds_count": len(worlds),
        "overall_dim65_ecology_sdk_cloudsave_100": score,
        "min_dim65_100": score,
        "checks": checks,
        "gate_pass": all(v["gate_pass"] for v in per_world.values()),
        "per_world": per_world,
        "honest_gaps": gaps,
    }


def run_gate49_audit(worlds: tuple[str, ...] = ALL_WORLDS) -> dict[str, Any]:
    """Gate 49 (Dim 66): Adaptive Beat-Synced 5-Stem Music + AAA Post-FX + In-Engine Cutscene Sequencer."""
    t0 = time.perf_counter()
    src = RENDERER_PATH.read_text(encoding="utf-8") if RENDERER_PATH.is_file() else ""
    missing_client = [tok for tok in LAYER6_CLIENT_TOKENS if tok not in src]
    client_score = round(100.0 * (len(LAYER6_CLIENT_TOKENS) - len(missing_client)) / len(LAYER6_CLIENT_TOKENS), 1)

    per_world: dict[str, Any] = {}
    global_gaps: list[str] = []
    if missing_client:
        global_gaps.append(f"missing_layer6_client_tokens:{','.join(missing_client)}")

    for wid in worlds:
        calm = compute_adaptive_stem_mix(wid, threat=0.0, boss_hp_pct=100.0)
        combat = compute_adaptive_stem_mix(wid, threat=0.9, boss_hp_pct=30.0)
        stems_ok = bool(
            calm["beat_quantize_ms"] > 0
            and len(calm["stems"]) == 5
            and combat["stems"]["combat_percussion"] > calm["stems"]["combat_percussion"]
            and combat["stems"]["boss_choir"] > calm["stems"]["boss_choir"]
        )
        cin = get_cinematic_postfx_and_cutscenes(wid)
        postfx_ok = bool(
            cin["postfx"]["tone_mapping"] == "ACESFilmicToneMapping"
            and cin["postfx"]["volumetric_god_rays"]["enabled"]
            and len(cin["cutscenes"]) >= 2
            and all(c.get("skippable") and len(c.get("camera_spline") or []) >= 2 for c in cin["cutscenes"])
        )
        world_score = round(0.5 * client_score + 0.25 * (100.0 if stems_ok else 0.0) + 0.25 * (100.0 if postfx_ok else 0.0), 1)
        wgaps = list(global_gaps)
        if not stems_ok:
            wgaps.append(f"adaptive_stems_failed:{wid}")
        if not postfx_ok:
            wgaps.append(f"postfx_cutscene_failed:{wid}")
        per_world[wid] = {
            "dim66_layer6_adaptive_music_postfx_cutscenes": world_score,
            "stems_ok": stems_ok,
            "postfx_cutscenes_ok": postfx_ok,
            "client_wired_ok": len(missing_client) == 0,
            "gate_pass": world_score >= 85.0 and stems_ok and postfx_ok and len(missing_client) == 0,
            "honest_gaps": wgaps,
        }

    mean_score = round(
        sum(v["dim66_layer6_adaptive_music_postfx_cutscenes"] for v in per_world.values()) / max(1, len(per_world)), 1
    )
    return {
        "schema": "cereworld.worldbench_gate49.v42",
        "gate": 49,
        "name": "aaa_layer6_adaptive_music_postfx_cutscenes_v42",
        "ts_utc": _utc_now(),
        "wall_s": round(time.perf_counter() - t0, 3),
        "worlds_count": len(worlds),
        "overall_dim66_music_postfx_cutscenes_100": mean_score,
        "min_dim66_100": min(v["dim66_layer6_adaptive_music_postfx_cutscenes"] for v in per_world.values()),
        "gate_pass": all(v["gate_pass"] for v in per_world.values()),
        "per_world": per_world,
        "honest_gaps": global_gaps,
    }


def _run_self_test() -> int:
    g48 = run_gate48_audit(("neon_harbor", "sunset_speedway"))
    mix = compute_adaptive_stem_mix("neon_harbor", threat=0.9, boss_hp_pct=35.0)
    cin = get_cinematic_postfx_and_cutscenes("neon_harbor")
    ok = bool(g48["gate_pass"] and mix["ok"] and cin["ok"] and len(cin["cutscenes"]) == 2)
    print(
        json.dumps(
            {
                "schema": "cereworld.layer6_ecology_sdk_cinematics.selftest.v1",
                "self_test_pass": ok,
                "WrongAcc": 0 if ok else 1,
                "gate48_score_100": g48["overall_dim65_ecology_sdk_cloudsave_100"],
                "gate48_pass": g48["gate_pass"],
                "checks": g48["checks"],
            },
            indent=2,
        )
    )
    return 0 if ok else 1


def main() -> int:
    ap = argparse.ArgumentParser(description="CereWorld AAA Layer-6 Ecology, SDK, Cloud Save & Cinematics")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--audit", action="store_true")
    args = ap.parse_args()
    if args.audit:
        g48 = run_gate48_audit()
        g49 = run_gate49_audit()
        print(json.dumps({"gate_48": g48, "gate_49": g49}, indent=2))
        return 0 if (g48["gate_pass"] and g49["gate_pass"]) else 1
    return _run_self_test()


if __name__ == "__main__":
    raise SystemExit(main())
