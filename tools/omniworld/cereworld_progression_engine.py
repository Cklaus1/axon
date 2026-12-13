#!/usr/bin/env python3
"""CereWorld Modular Progression Engine (Levels 1->100 + 6 Toggleable Systems).

Provides a data-driven, World-Owner-configurable progression architecture:
  - Standard Level 1 -> 100 XP curve engine with 4 presets:
      * casual        (base=80,  exp=1.75, linear=40)  ~3-6h to Lv 100
      * mmo_standard  (base=100, exp=2.15, linear=75)  ~40-80h to Lv 100 (WoW/Genshin feel)
      * hardcore      (base=150, exp=2.45, linear=120) ~150-300h to Lv 100
      * flat_seasonal (base=1000, exp=1.0, linear=0)   Battle-pass constant 1,000 XP/level
    plus custom curve parameters (`base_xp`, `exponent`, `linear_step`, `max_level`, `xp_multiplier`).
  - World Owner ON/OFF toggle for `levels_and_xp` (so pure racing, creative, or social
    worlds can turn XP/levels off completely while keeping Ranked ELO or Season Tracks on).
  - 6 additional toggleable & overridable progression systems:
      1. skill_trees              (talent branches, points/level, respec cost)
      2. gear_and_professions     (gear tiers 1..5, crafting professions 1..100)
      3. faction_reputation       (Neutral -> Exalted tiers + rep multiplier)
      4. prestige_rebirth         (Lv 100 rebirth -> permanent XP bonus + prestige rank)
      5. ranked_elo_ladders       (Elo skill rating, Bronze -> Mythic leagues)
      6. seasonal_track_and_codex (50-tier season pass + collection codex bonus)
  - RBAC enforcement (`owner` / `admin` required to modify world progression config; 403 otherwise).
  - Atomic JSON persistence for per-world configs and per-player progression states.

Strictly CPU/GPU-0 only. Hard-refuses GPU-1 tokens and frozen baseline files.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import html
import json
import math
import os
import tempfile
import threading
import time
import uuid
from pathlib import Path
from typing import Any

SCHEMA = "cereworld.progression_engine.v1"

FORBIDDEN_GPU1_TOKENS: tuple[str, ...] = (
    "cuda:1",
    "gpu1",
    "gpu-1",
    "cere-t4",
    "prod-t4",
    ":18307",
    ":18308",
)
FROZEN_BASELINES: frozenset[str] = frozenset({
    "axon_tools_perf_baseline.json",
    "trainbench_baseline.json",
    "trainbench_track_b_baseline.json",
})

DEFAULT_STATE_DIR = Path("/var/lib/axon-forge/worlds")
CONFIG_OWNER_ROLES: frozenset[str] = frozenset({"owner", "admin"})

XP_CURVE_PRESETS: dict[str, dict[str, Any]] = {
    "casual": {
        "preset_id": "casual",
        "label": "Casual / Cozy (3-6h to Lv 100)",
        "base_xp": 80.0,
        "exponent": 1.75,
        "linear_step": 40.0,
        "description": "Fast, rewarding pacing ideal for social, sandbox, and cozy worlds.",
    },
    "mmo_standard": {
        "preset_id": "mmo_standard",
        "label": "MMO Standard (40-80h to Lv 100)",
        "base_xp": 100.0,
        "exponent": 2.15,
        "linear_step": 75.0,
        "description": "Classic WoW / Genshin power-law curve: fast early onboarding, meaningful mid/late milestones.",
    },
    "hardcore": {
        "preset_id": "hardcore",
        "label": "Hardcore Classic (150-300h to Lv 100)",
        "base_xp": 150.0,
        "exponent": 2.45,
        "linear_step": 120.0,
        "description": "Steep long-term prestige grind inspired by Old-School MMOs.",
    },
    "flat_seasonal": {
        "preset_id": "flat_seasonal",
        "label": "Flat Seasonal Pass (1,000 XP/level)",
        "base_xp": 1000.0,
        "exponent": 1.0,
        "linear_step": 0.0,
        "description": "Uniform XP per level like Fortnite / Valorant seasonal tracks.",
    },
}

SKILL_BRANCH_CATALOG: dict[str, list[dict[str, Any]]] = {
    "vanguard": [
        {"skill_id": "iron_resolve", "name": "Iron Resolve", "tier": 1, "cost": 1, "bonus": "+10% Max HP"},
        {"skill_id": "aether_cleave", "name": "Aether Cleave", "tier": 2, "cost": 1, "bonus": "+15% Melee Arc"},
        {"skill_id": "titan_guard", "name": "Titan Guard", "tier": 3, "cost": 2, "bonus": "+20% Block Mitigation"},
    ],
    "arcanist": [
        {"skill_id": "starlight_surge", "name": "Starlight Surge", "tier": 1, "cost": 1, "bonus": "+12% Spell Power"},
        {"skill_id": "mana_conduit", "name": "Mana Conduit", "tier": 2, "cost": 1, "bonus": "-15% Cooldowns"},
        {"skill_id": "nova_mastery", "name": "Nova Mastery", "tier": 3, "cost": 2, "bonus": "+25% AoE Crit"},
    ],
    "wayfarer": [
        {"skill_id": "swift_stride", "name": "Swift Stride", "tier": 1, "cost": 1, "bonus": "+10% Move & Mount Speed"},
        {"skill_id": "master_crafter", "name": "Master Crafter", "tier": 2, "cost": 1, "bonus": "+18% Craft & Trade Yield"},
        {"skill_id": "fortune_seeker", "name": "Fortune Seeker", "tier": 3, "cost": 2, "bonus": "+20% Rare Loot & XP"},
    ],
}

ELO_LEAGUES: tuple[tuple[int, str], ...] = (
    (0, "Bronze"),
    (1100, "Silver"),
    (1300, "Gold"),
    (1550, "Platinum"),
    (1800, "Diamond"),
    (2100, "Mythic"),
)

FACTION_TIERS: tuple[tuple[int, str], ...] = (
    (0, "Neutral"),
    (1000, "Friendly"),
    (3000, "Honored"),
    (7000, "Revered"),
    (14000, "Exalted"),
)


class ProgressionSafetyError(ValueError):
    """Raised when forbidden GPU-1 tokens or frozen baseline paths are passed."""


def assert_safe_text(text: str) -> str:
    low = str(text or "").lower()
    for tok in FORBIDDEN_GPU1_TOKENS:
        if tok in low:
            raise ProgressionSafetyError(f"Refusing forbidden GPU-1 token {tok!r}")
    return str(text or "")


def assert_safe_path(p: Path) -> Path:
    s = str(p)
    assert_safe_text(s)
    if p.name in FROZEN_BASELINES:
        raise ProgressionSafetyError(f"Refusing frozen baseline file {s!r}")
    return p


def _merkle_id(obj: Any) -> str:
    raw = json.dumps(obj, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:16]


def _clamp_int(val: Any, lo: int, hi: int, default: int) -> int:
    try:
        return max(lo, min(hi, int(val)))
    except (TypeError, ValueError):
        return default


def _clamp_float(val: Any, lo: float, hi: float, default: float) -> float:
    try:
        f = float(val)
        if not math.isfinite(f):
            return default
        return max(lo, min(hi, f))
    except (TypeError, ValueError):
        return default


# ---------------------------------------------------------------------------
# Pure Level 1->100 XP Curve Math
# ---------------------------------------------------------------------------

def _resolve_curve_params(cfg: dict[str, Any]) -> tuple[float, float, float, int]:
    lvl_cfg = cfg.get("levels_and_xp", cfg) if isinstance(cfg, dict) else {}
    preset_id = str(lvl_cfg.get("preset") or "mmo_standard").strip().lower()
    preset = XP_CURVE_PRESETS.get(preset_id, XP_CURVE_PRESETS["mmo_standard"])
    base_xp = _clamp_float(lvl_cfg.get("base_xp", preset["base_xp"]), 10.0, 50000.0, preset["base_xp"])
    exponent = _clamp_float(lvl_cfg.get("exponent", preset["exponent"]), 1.0, 3.5, preset["exponent"])
    linear_step = _clamp_float(lvl_cfg.get("linear_step", preset["linear_step"]), 0.0, 10000.0, preset["linear_step"])
    max_level = _clamp_int(lvl_cfg.get("max_level", 100), 1, 100, 100)
    return base_xp, exponent, linear_step, max_level


def xp_for_next_level(level: int, cfg: dict[str, Any]) -> int:
    """XP required to advance from `level` to `level + 1` (0 if at/above max_level)."""
    base_xp, exponent, linear_step, max_level = _resolve_curve_params(cfg)
    lvl = max(1, int(level))
    if lvl >= max_level:
        return 0
    if exponent == 1.0 and linear_step == 0.0:
        return max(10, int(round(base_xp)))
    val = base_xp * (float(lvl) ** exponent) + linear_step * float(lvl - 1)
    return max(10, int(round(val)))


def cumulative_xp_for_level(level: int, cfg: dict[str, Any]) -> int:
    """Total cumulative XP required to reach `level` starting from Level 1 (0 XP)."""
    _, _, _, max_level = _resolve_curve_params(cfg)
    target = max(1, min(max_level, int(level)))
    total = 0
    for lv in range(1, target):
        total += xp_for_next_level(lv, cfg)
    return total


def level_from_total_xp(total_xp: int, cfg: dict[str, Any]) -> dict[str, Any]:
    """Compute exact level, progress inside current level, and XP remaining from cumulative XP."""
    _, _, _, max_level = _resolve_curve_params(cfg)
    xp_rem = max(0, int(total_xp))
    level = 1
    while level < max_level:
        need = xp_for_next_level(level, cfg)
        if xp_rem < need:
            pct = round((xp_rem / max(1, need)) * 100.0, 2)
            return {
                "level": level,
                "max_level": max_level,
                "xp_in_level": xp_rem,
                "xp_to_next": need,
                "xp_remaining": need - xp_rem,
                "progress_pct": pct,
                "is_max": False,
            }
        xp_rem -= need
        level += 1
    return {
        "level": max_level,
        "max_level": max_level,
        "xp_in_level": xp_rem,
        "xp_to_next": 0,
        "xp_remaining": 0,
        "progress_pct": 100.0,
        "is_max": True,
    }


def curve_preview_table(cfg: dict[str, Any]) -> list[dict[str, Any]]:
    """Return milestone rows at levels [1, 5, 10, 20, 30, 50, 75, 99, 100] capped by max_level."""
    _, _, _, max_level = _resolve_curve_params(cfg)
    milestones = sorted({lv for lv in (1, 5, 10, 20, 30, 50, 75, 99, 100) if lv <= max_level} | {max_level})
    rows: list[dict[str, Any]] = []
    for lv in milestones:
        rows.append({
            "level": lv,
            "xp_to_next": xp_for_next_level(lv, cfg),
            "cumulative_xp": cumulative_xp_for_level(lv, cfg),
        })
    return rows


def elo_league_for_rating(rating: int) -> str:
    league = ELO_LEAGUES[0][1]
    for floor_val, name in ELO_LEAGUES:
        if rating >= floor_val:
            league = name
    return league


def faction_tier_for_rep(rep: int) -> str:
    tier = FACTION_TIERS[0][1]
    for floor_val, name in FACTION_TIERS:
        if rep >= floor_val:
            tier = name
    return tier


# ---------------------------------------------------------------------------
# Default World Progression Configurations (Multi-Genre Seeded Presets)
# ---------------------------------------------------------------------------

def _make_default_config(
    *,
    levels_enabled: bool = True,
    preset: str = "mmo_standard",
    max_level: int = 100,
    xp_multiplier: float = 1.0,
    skill_trees_enabled: bool = True,
    gear_prof_enabled: bool = True,
    factions_enabled: bool = True,
    prestige_enabled: bool = True,
    elo_enabled: bool = False,
    seasonal_enabled: bool = True,
) -> dict[str, Any]:
    p = XP_CURVE_PRESETS.get(preset, XP_CURVE_PRESETS["mmo_standard"])
    return {
        "schema": SCHEMA,
        "levels_and_xp": {
            "enabled": bool(levels_enabled),
            "preset": p["preset_id"],
            "base_xp": p["base_xp"],
            "exponent": p["exponent"],
            "linear_step": p["linear_step"],
            "max_level": int(max_level),
            "xp_multiplier": float(xp_multiplier),
            "xp_sources": {
                "combat": True,
                "quests": True,
                "exploration": True,
                "crafting": True,
                "racing": True,
                "social": True,
            },
            "stat_scaling_per_level": {
                "hp_per_lvl": 15,
                "atk_per_lvl": 2,
                "def_per_lvl": 2,
                "speed_per_lvl": 0.15,
            },
        },
        "skill_trees": {
            "enabled": bool(skill_trees_enabled),
            "points_per_level": 1,
            "respec_cost_gold": 100,
            "branches": list(SKILL_BRANCH_CATALOG.keys()),
        },
        "gear_and_professions": {
            "enabled": bool(gear_prof_enabled),
            "max_gear_tier": 5,
            "professions": ["smithing", "alchemy", "engineering", "cooking"],
            "max_prof_level": 100,
        },
        "faction_reputation": {
            "enabled": bool(factions_enabled),
            "tiers": [name for _, name in FACTION_TIERS],
            "rep_multiplier": 1.0,
        },
        "prestige_rebirth": {
            "enabled": bool(prestige_enabled),
            "min_level_for_prestige": int(max_level),
            "max_prestige_rank": 10,
            "permanent_xp_bonus_pct": 10,
        },
        "ranked_elo_ladders": {
            "enabled": bool(elo_enabled),
            "starting_elo": 1200,
            "k_factor": 32,
            "leagues": [name for _, name in ELO_LEAGUES],
        },
        "seasonal_track_and_codex": {
            "enabled": bool(seasonal_enabled),
            "season_tiers": 50,
            "xp_per_tier": 1000,
            "codex_completion_bonus_pct": 15,
        },
    }


DEFAULT_WORLD_PROGRESSIONS: dict[str, dict[str, Any]] = {
    "aethergate_frontier": _make_default_config(
        levels_enabled=True,
        preset="mmo_standard",
        max_level=100,
        xp_multiplier=1.0,
        skill_trees_enabled=True,
        gear_prof_enabled=True,
        factions_enabled=True,
        prestige_enabled=True,
        elo_enabled=False,
        seasonal_enabled=True,
    ),
    "sunset_speedway": _make_default_config(
        levels_enabled=False,  # Pure racing world: XP/levels OFF by default (Owner can toggle ON anytime)
        preset="flat_seasonal",
        max_level=100,
        xp_multiplier=1.0,
        skill_trees_enabled=False,
        gear_prof_enabled=True,  # Car tuning & performance upgrades
        factions_enabled=False,
        prestige_enabled=False,
        elo_enabled=True,  # Ranked street-racing Elo ladder
        seasonal_enabled=True,
    ),
    "zen_sanctuary": _make_default_config(
        levels_enabled=True,
        preset="casual",
        max_level=100,
        xp_multiplier=1.25,
        skill_trees_enabled=False,
        gear_prof_enabled=True,
        factions_enabled=True,
        prestige_enabled=False,
        elo_enabled=False,
        seasonal_enabled=True,
    ),
}


# ---------------------------------------------------------------------------
# Persistent Store (World Configs + Player Progression State)
# ---------------------------------------------------------------------------

_PROGRESSION_SAVE_LOCK = threading.RLock()


class ProgressionStore:
    def __init__(self, state_dir: Path | None = None) -> None:
        self.state_dir = assert_safe_path(Path(state_dir or DEFAULT_STATE_DIR))
        self.state_dir.mkdir(parents=True, exist_ok=True)
        self.configs_path = assert_safe_path(self.state_dir / "world_progression_configs.json")
        self.players_path = assert_safe_path(self.state_dir / "player_progression_state.json")
        self.world_configs: dict[str, dict[str, Any]] = self._load_json(self.configs_path, {})
        self.player_states: dict[str, dict[str, Any]] = self._load_json(self.players_path, {})

    @staticmethod
    def _load_json(path: Path, default: Any) -> Any:
        if path.exists():
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
                if isinstance(data, type(default)):
                    return data
            except (OSError, ValueError):
                pass
        return copy.deepcopy(default)

    @staticmethod
    def _atomic_save(path: Path, data: Any) -> None:
        assert_safe_path(path)
        with _PROGRESSION_SAVE_LOCK:
            tmp = path.with_suffix(
                f"{path.suffix}.tmp.{os.getpid()}.{threading.get_ident()}.{uuid.uuid4().hex[:8]}"
            )
            tmp.write_text(json.dumps(data, indent=2, sort_keys=True), encoding="utf-8")
            tmp.replace(path)

    def _world_key(self, world_id: str) -> str:
        wid = str(world_id or "aethergate_frontier").strip() or "aethergate_frontier"
        assert_safe_text(wid)
        return wid

    def _player_key(self, world_id: str, player_id: str) -> str:
        pid = str(player_id or "cklaus").strip() or "cklaus"
        assert_safe_text(pid)
        return f"{self._world_key(world_id)}::{pid}"

    def get_world_config(self, world_id: str) -> dict[str, Any]:
        wid = self._world_key(world_id)
        if wid in self.world_configs:
            cfg = copy.deepcopy(self.world_configs[wid])
        elif wid in DEFAULT_WORLD_PROGRESSIONS:
            cfg = copy.deepcopy(DEFAULT_WORLD_PROGRESSIONS[wid])
        else:
            cfg = _make_default_config()
        cfg["world_id"] = wid
        cfg["curve_preview"] = curve_preview_table(cfg)
        cfg["presets"] = list(XP_CURVE_PRESETS.values())
        cfg["enabled_systems"] = [
            k for k in (
                "levels_and_xp",
                "skill_trees",
                "gear_and_professions",
                "faction_reputation",
                "prestige_rebirth",
                "ranked_elo_ladders",
                "seasonal_track_and_codex",
            )
            if bool(cfg.get(k, {}).get("enabled", False))
        ]
        cfg["merkle_id"] = _merkle_id({k: v for k, v in cfg.items() if k not in ("merkle_id", "presets", "curve_preview")})
        return cfg

    def update_world_config(
        self,
        world_id: str,
        patch: dict[str, Any],
        *,
        actor_role: str = "owner",
        actor_id: str = "@cklaus",
    ) -> dict[str, Any]:
        role = str(actor_role or "member").strip().lower()
        if role not in CONFIG_OWNER_ROLES:
            return {"ok": False, "status": 403, "error": "owner_or_admin_role_required"}
        assert_safe_text(json.dumps(patch, sort_keys=True))
        wid = self._world_key(world_id)
        cur = self.get_world_config(wid)
        # Strip computed keys before mutating stored config
        for k in ("world_id", "curve_preview", "presets", "enabled_systems", "merkle_id"):
            cur.pop(k, None)

        if isinstance(patch.get("levels_and_xp"), dict):
            lp = patch["levels_and_xp"]
            tgt = cur["levels_and_xp"]
            if "enabled" in lp:
                tgt["enabled"] = bool(lp["enabled"])
            if "preset" in lp:
                pid = str(lp["preset"]).strip().lower()
                if pid in XP_CURVE_PRESETS:
                    tgt["preset"] = pid
                    pr = XP_CURVE_PRESETS[pid]
                    # Apply preset defaults unless explicit numeric overrides were also supplied
                    if "base_xp" not in lp:
                        tgt["base_xp"] = pr["base_xp"]
                    if "exponent" not in lp:
                        tgt["exponent"] = pr["exponent"]
                    if "linear_step" not in lp:
                        tgt["linear_step"] = pr["linear_step"]
            if "base_xp" in lp:
                tgt["base_xp"] = _clamp_float(lp["base_xp"], 10.0, 50000.0, tgt["base_xp"])
            if "exponent" in lp:
                tgt["exponent"] = _clamp_float(lp["exponent"], 1.0, 3.5, tgt["exponent"])
            if "linear_step" in lp:
                tgt["linear_step"] = _clamp_float(lp["linear_step"], 0.0, 10000.0, tgt["linear_step"])
            if "max_level" in lp:
                tgt["max_level"] = _clamp_int(lp["max_level"], 1, 100, tgt["max_level"])
            if "xp_multiplier" in lp:
                tgt["xp_multiplier"] = _clamp_float(lp["xp_multiplier"], 0.1, 10.0, tgt["xp_multiplier"])
            if isinstance(lp.get("xp_sources"), dict):
                for sk, sv in lp["xp_sources"].items():
                    if sk in tgt["xp_sources"]:
                        tgt["xp_sources"][sk] = bool(sv)

        # Toggle & override the 6 modular progression systems
        system_numeric_bounds: dict[str, dict[str, tuple[float, float, bool]]] = {
            "skill_trees": {"points_per_level": (1, 5, True), "respec_cost_gold": (0, 50000, True)},
            "gear_and_professions": {"max_gear_tier": (1, 10, True), "max_prof_level": (10, 100, True)},
            "faction_reputation": {"rep_multiplier": (0.1, 10.0, False)},
            "prestige_rebirth": {
                "min_level_for_prestige": (10, 100, True),
                "max_prestige_rank": (1, 50, True),
                "permanent_xp_bonus_pct": (1, 50, True),
            },
            "ranked_elo_ladders": {"starting_elo": (800, 2000, True), "k_factor": (8, 64, True)},
            "seasonal_track_and_codex": {
                "season_tiers": (10, 100, True),
                "xp_per_tier": (100, 10000, True),
                "codex_completion_bonus_pct": (0, 50, True),
            },
        }
        for sys_key, bounds in system_numeric_bounds.items():
            sp = patch.get(sys_key)
            if isinstance(sp, dict):
                tgt = cur[sys_key]
                if "enabled" in sp:
                    tgt["enabled"] = bool(sp["enabled"])
                for field, (lo, hi, is_int) in bounds.items():
                    if field in sp:
                        if is_int:
                            tgt[field] = _clamp_int(sp[field], int(lo), int(hi), int(tgt[field]))
                        else:
                            tgt[field] = _clamp_float(sp[field], float(lo), float(hi), float(tgt[field]))

        cur["updated_by"] = html.escape(str(actor_id or "@owner")[:40], quote=True)
        cur["updated_at"] = round(time.time(), 3)
        self.world_configs[wid] = cur
        self._atomic_save(self.configs_path, self.world_configs)
        return {"ok": True, "status": 200, "world_id": wid, "config": self.get_world_config(wid)}

    def _ensure_player(self, world_id: str, player_id: str) -> dict[str, Any]:
        pk = self._player_key(world_id, player_id)
        cfg = self.get_world_config(world_id)
        if pk not in self.player_states:
            self.player_states[pk] = {
                "world_id": self._world_key(world_id),
                "player_id": str(player_id or "cklaus").strip() or "cklaus",
                "total_xp": 0,
                "prestige_rank": 0,
                "skill_points_available": 0,
                "unlocked_skills": [],
                "professions": {"smithing": 1, "alchemy": 1, "engineering": 1, "cooking": 1},
                "factions": {"sanctum_order": 0, "free_merchants": 0, "horizon_guild": 0},
                "elo_rating": int(cfg["ranked_elo_ladders"]["starting_elo"]),
                "elo_wins": 0,
                "elo_losses": 0,
                "season_xp": 0,
                "codex_discovered": [],
                "updated_at": round(time.time(), 3),
            }
        return self.player_states[pk]

    def get_player_state(self, world_id: str, player_id: str) -> dict[str, Any]:
        cfg = self.get_world_config(world_id)
        st = copy.deepcopy(self._ensure_player(world_id, player_id))
        lvl_info = level_from_total_xp(st["total_xp"], cfg)
        st["level_info"] = lvl_info
        st["levels_enabled"] = bool(cfg["levels_and_xp"]["enabled"])
        st["elo_league"] = elo_league_for_rating(int(st["elo_rating"]))
        st["faction_tiers"] = {k: faction_tier_for_rep(int(v)) for k, v in st["factions"].items()}
        xp_per_tier = max(100, int(cfg["seasonal_track_and_codex"]["xp_per_tier"]))
        max_tiers = int(cfg["seasonal_track_and_codex"]["season_tiers"])
        st["season_tier"] = min(max_tiers, 1 + int(st["season_xp"]) // xp_per_tier)
        st["skill_catalog"] = SKILL_BRANCH_CATALOG
        return st

    def grant_xp(
        self,
        world_id: str,
        player_id: str,
        amount: int,
        source: str = "combat",
    ) -> dict[str, Any]:
        cfg = self.get_world_config(world_id)
        st = self._ensure_player(world_id, player_id)
        base_amt = max(0, min(1_000_000_000, int(amount)))
        src = str(source or "combat").strip().lower()

        # Seasonal track still accrues if enabled even when classic RPG levels are toggled OFF
        if cfg["seasonal_track_and_codex"]["enabled"] and base_amt > 0:
            st["season_xp"] = int(st.get("season_xp", 0)) + base_amt

        if not cfg["levels_and_xp"]["enabled"]:
            st["updated_at"] = round(time.time(), 3)
            self._atomic_save(self.players_path, self.player_states)
            return {
                "ok": True,
                "status": 200,
                "xp_disabled": True,
                "xp_granted": 0,
                "leveled_up": False,
                "levels_gained": 0,
                "state": self.get_player_state(world_id, player_id),
            }

        sources = cfg["levels_and_xp"].get("xp_sources", {})
        if src in sources and not sources[src]:
            return {
                "ok": True,
                "status": 200,
                "xp_disabled": False,
                "source_disabled": True,
                "xp_granted": 0,
                "leveled_up": False,
                "levels_gained": 0,
                "state": self.get_player_state(world_id, player_id),
            }

        before_lvl = level_from_total_xp(st["total_xp"], cfg)["level"]
        mult = float(cfg["levels_and_xp"]["xp_multiplier"])
        prestige_bonus = 1.0
        if cfg["prestige_rebirth"]["enabled"]:
            prestige_bonus += (int(st["prestige_rank"]) * int(cfg["prestige_rebirth"]["permanent_xp_bonus_pct"])) / 100.0
        granted = int(round(base_amt * mult * prestige_bonus))
        st["total_xp"] = int(st["total_xp"]) + granted
        after_lvl = level_from_total_xp(st["total_xp"], cfg)["level"]
        gained = max(0, after_lvl - before_lvl)
        if gained > 0 and cfg["skill_trees"]["enabled"]:
            st["skill_points_available"] = int(st["skill_points_available"]) + gained * int(cfg["skill_trees"]["points_per_level"])
        st["updated_at"] = round(time.time(), 3)
        self._atomic_save(self.players_path, self.player_states)
        return {
            "ok": True,
            "status": 200,
            "xp_disabled": False,
            "xp_granted": granted,
            "leveled_up": gained > 0,
            "levels_gained": gained,
            "state": self.get_player_state(world_id, player_id),
        }

    def unlock_skill(self, world_id: str, player_id: str, branch: str, skill_id: str) -> dict[str, Any]:
        cfg = self.get_world_config(world_id)
        if not cfg["skill_trees"]["enabled"]:
            return {"ok": False, "status": 403, "error": "skill_trees_disabled_for_world"}
        br = str(branch or "").strip().lower()
        sid = str(skill_id or "").strip().lower()
        skills = SKILL_BRANCH_CATALOG.get(br)
        if not skills:
            return {"ok": False, "status": 400, "error": f"unknown_branch:{br}"}
        match = next((s for s in skills if s["skill_id"] == sid), None)
        if not match:
            return {"ok": False, "status": 400, "error": f"unknown_skill:{sid}"}
        st = self._ensure_player(world_id, player_id)
        if sid in st["unlocked_skills"]:
            return {"ok": True, "status": 200, "already_unlocked": True, "state": self.get_player_state(world_id, player_id)}
        cost = int(match["cost"])
        if int(st["skill_points_available"]) < cost:
            return {"ok": False, "status": 400, "error": "insufficient_skill_points"}
        st["skill_points_available"] = int(st["skill_points_available"]) - cost
        st["unlocked_skills"].append(sid)
        st["updated_at"] = round(time.time(), 3)
        self._atomic_save(self.players_path, self.player_states)
        return {"ok": True, "status": 200, "unlocked": sid, "state": self.get_player_state(world_id, player_id)}

    def record_elo_match(self, world_id: str, player_id: str, opponent_elo: int, won: bool) -> dict[str, Any]:
        cfg = self.get_world_config(world_id)
        if not cfg["ranked_elo_ladders"]["enabled"]:
            return {"ok": False, "status": 403, "error": "ranked_elo_disabled_for_world"}
        st = self._ensure_player(world_id, player_id)
        r_a = int(st["elo_rating"])
        r_b = _clamp_int(opponent_elo, 400, 3500, 1200)
        k = int(cfg["ranked_elo_ladders"]["k_factor"])
        expected = 1.0 / (1.0 + 10.0 ** ((r_b - r_a) / 400.0))
        score = 1.0 if won else 0.0
        delta = int(round(k * (score - expected)))
        st["elo_rating"] = max(100, r_a + delta)
        if won:
            st["elo_wins"] = int(st["elo_wins"]) + 1
        else:
            st["elo_losses"] = int(st["elo_losses"]) + 1
        st["updated_at"] = round(time.time(), 3)
        self._atomic_save(self.players_path, self.player_states)
        return {
            "ok": True,
            "status": 200,
            "elo_delta": delta,
            "new_elo": st["elo_rating"],
            "league": elo_league_for_rating(st["elo_rating"]),
            "state": self.get_player_state(world_id, player_id),
        }

    def trigger_prestige(self, world_id: str, player_id: str) -> dict[str, Any]:
        cfg = self.get_world_config(world_id)
        if not cfg["prestige_rebirth"]["enabled"]:
            return {"ok": False, "status": 403, "error": "prestige_disabled_for_world"}
        st = self._ensure_player(world_id, player_id)
        cur_lvl = level_from_total_xp(st["total_xp"], cfg)["level"]
        min_lvl = int(cfg["prestige_rebirth"]["min_level_for_prestige"])
        max_rank = int(cfg["prestige_rebirth"]["max_prestige_rank"])
        if cur_lvl < min_lvl:
            return {"ok": False, "status": 400, "error": f"requires_level_{min_lvl}"}
        if int(st["prestige_rank"]) >= max_rank:
            return {"ok": False, "status": 400, "error": "max_prestige_reached"}
        st["prestige_rank"] = int(st["prestige_rank"]) + 1
        st["total_xp"] = 0
        st["unlocked_skills"] = []
        st["skill_points_available"] = 0
        st["updated_at"] = round(time.time(), 3)
        self._atomic_save(self.players_path, self.player_states)
        return {
            "ok": True,
            "status": 200,
            "prestige_rank": st["prestige_rank"],
            "permanent_xp_bonus_pct": st["prestige_rank"] * int(cfg["prestige_rebirth"]["permanent_xp_bonus_pct"]),
            "state": self.get_player_state(world_id, player_id),
        }


_SINGLETON: ProgressionStore | None = None


def get_progression_store() -> ProgressionStore:
    global _SINGLETON
    if _SINGLETON is None:
        _SINGLETON = ProgressionStore()
    return _SINGLETON


# ---------------------------------------------------------------------------
# Hard Self-Test (WrongAcc == 0)
# ---------------------------------------------------------------------------

def run_self_test() -> dict[str, Any]:
    wrong_acc = 0
    checks: dict[str, bool] = {}

    # 1. GPU-1 and frozen baseline refusal
    gpu1_refused = baseline_refused = False
    try:
        assert_safe_text("run on cuda:1 cere-t4")
    except ProgressionSafetyError:
        gpu1_refused = True
    try:
        assert_safe_path(Path("/var/lib/axon-forge/telemetry/trainbench_baseline.json"))
    except ProgressionSafetyError:
        baseline_refused = True
    checks["gpu1_and_baseline_refused"] = gpu1_refused and baseline_refused
    if not checks["gpu1_and_baseline_refused"]:
        wrong_acc += 1

    # 2. Monotonic 1->100 XP curves across all 4 presets + exact round-trip inverse
    curves_ok = True
    for pid in XP_CURVE_PRESETS:
        cfg = _make_default_config(preset=pid, max_level=100)
        prev_need = 0
        for lv in range(1, 100):
            need = xp_for_next_level(lv, cfg)
            if pid == "flat_seasonal":
                if need != 1000:
                    curves_ok = False
            else:
                if need <= prev_need:
                    curves_ok = False
            prev_need = need
        if xp_for_next_level(100, cfg) != 0:
            curves_ok = False
        c50 = cumulative_xp_for_level(50, cfg)
        c100 = cumulative_xp_for_level(100, cfg)
        if level_from_total_xp(c50, cfg)["level"] != 50 or level_from_total_xp(c100, cfg)["level"] != 100:
            curves_ok = False
    checks["xp_curves_1_to_100_monotonic_all_presets"] = curves_ok
    if not checks["xp_curves_1_to_100_monotonic_all_presets"]:
        wrong_acc += 1

    with tempfile.TemporaryDirectory(prefix="cere_prog_") as td:
        st = ProgressionStore(Path(td))

        # 3. Multi-genre default toggle: sunset_speedway has levels OFF + ELO ON; aethergate has levels ON + ELO OFF
        r_speed_xp = st.grant_xp("sunset_speedway", "racer1", 5000, source="racing")
        r_speed_elo = st.record_elo_match("sunset_speedway", "racer1", 1250, won=True)
        r_fantasy_elo = st.record_elo_match("aethergate_frontier", "hero1", 1200, won=True)
        checks["world_default_toggles_honored"] = (
            r_speed_xp["ok"] and r_speed_xp["xp_disabled"] and r_speed_xp["xp_granted"] == 0
            and r_speed_elo["ok"] and r_speed_elo["elo_delta"] > 0
            and (not r_fantasy_elo["ok"]) and r_fantasy_elo["status"] == 403
        )
        if not checks["world_default_toggles_honored"]:
            wrong_acc += 1

        # 4. World Owner RBAC override + reload persistence (enable levels on sunset_speedway, block member)
        r_deny = st.update_world_config("sunset_speedway", {"levels_and_xp": {"enabled": True}}, actor_role="member")
        r_allow = st.update_world_config(
            "sunset_speedway",
            {"levels_and_xp": {"enabled": True, "preset": "casual", "xp_multiplier": 2.0}},
            actor_role="owner",
            actor_id="@cklaus",
        )
        st2 = ProgressionStore(Path(td))
        r_xp_now = st2.grant_xp("sunset_speedway", "racer1", 500, source="racing")
        checks["owner_rbac_override_and_persistence"] = (
            (not r_deny["ok"]) and r_deny["status"] == 403
            and r_allow["ok"]
            and r_xp_now["ok"] and (not r_xp_now["xp_disabled"]) and r_xp_now["xp_granted"] == 1000
            and r_xp_now["state"]["level_info"]["level"] >= 3
        )
        if not checks["owner_rbac_override_and_persistence"]:
            wrong_acc += 1

        # 5. Skill tree unlock + Lv 100 Prestige Rebirth with permanent XP bonus
        cfg_f = st2.get_world_config("aethergate_frontier")
        c100_f = cumulative_xp_for_level(100, cfg_f)
        r_max = st2.grant_xp("aethergate_frontier", "hero1", c100_f, source="quests")
        r_sk = st2.unlock_skill("aethergate_frontier", "hero1", "vanguard", "iron_resolve")
        r_pr = st2.trigger_prestige("aethergate_frontier", "hero1")
        r_post_xp = st2.grant_xp("aethergate_frontier", "hero1", 1000, source="combat")
        checks["skill_tree_and_prestige_rebirth_ok"] = (
            r_max["state"]["level_info"]["is_max"]
            and r_sk["ok"] and "iron_resolve" in r_sk["state"]["unlocked_skills"]
            and r_pr["ok"] and r_pr["prestige_rank"] == 1 and r_pr["permanent_xp_bonus_pct"] == 10
            and r_post_xp["xp_granted"] == 1100
        )
        if not checks["skill_tree_and_prestige_rebirth_ok"]:
            wrong_acc += 1

    return {
        "schema": SCHEMA,
        "self_test_pass": wrong_acc == 0,
        "WrongAcc": wrong_acc,
        "presets": list(XP_CURVE_PRESETS.keys()),
        "checks": checks,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="CereWorld Modular Progression Engine")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--preview", type=str, default="", help="Print 1->100 curve preview for preset name")
    args = ap.parse_args()
    if args.self_test:
        res = run_self_test()
        print(json.dumps(res, indent=2))
        return 0 if res["self_test_pass"] else 1
    if args.preview:
        cfg = _make_default_config(preset=args.preview)
        print(json.dumps({"preset": args.preview, "milestones": curve_preview_table(cfg)}, indent=2))
        return 0
    ap.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
