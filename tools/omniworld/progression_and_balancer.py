#!/usr/bin/env python3
"""OmniWorld — Progression Systems, Matchmaking (Elo + Glicko-2), Live-Ops Specials,
Smart Rarity Loot Engine, WSOP Table/Storefront Ladder, and Automated 1,000-Bot
Monte Carlo Economy & Combat Auto-Balancer.

Pure-Python stdlib, GPU-free, byte-deterministic (WrongAcc == 0).
Safety invariants:
  * NEVER touches GPU 1 (no GPU code paths exist here).
  * NEVER modifies frozen baselines.
  * Closed-loop virtual entertainment economy only (cashout_enabled == False).
  * --self-test is 100% hermetic (no host writes).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import sys
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple


# ══════════════════════════════════════════════════════════════════════════════
# 1. VERTICAL & HORIZONTAL PROGRESSION
# ══════════════════════════════════════════════════════════════════════════════

@dataclass
class XPLevelCurve:
    """Deterministic XP curve with fast Session-1 early levels + power-law tail."""
    base_xp: float = 100.0
    exponent: float = 1.55
    early_boost_levels: int = 5
    max_level: int = 60

    def step_xp(self, from_lvl: int) -> float:
        """XP needed to advance from `from_lvl` to `from_lvl + 1`."""
        if from_lvl < 1:
            return 0.0
        if from_lvl <= self.early_boost_levels:
            return self.base_xp * (0.6 + 0.4 * from_lvl)
        # Blend smoothly from early boost into power law so there is no artificial cliff
        early_end = self.base_xp * (0.6 + 0.4 * self.early_boost_levels)
        k = from_lvl - self.early_boost_levels
        return early_end * (1.0 + 0.22 * (k ** self.exponent))

    def xp_for_level(self, lvl: int) -> float:
        """Cumulative XP required to reach `lvl` starting from level 1."""
        if lvl <= 1:
            return 0.0
        capped = min(lvl, self.max_level)
        return sum(self.step_xp(i) for i in range(1, capped))

    def level_from_xp(self, xp: float) -> int:
        """Return highest level reachable with cumulative `xp`."""
        if xp <= 0.0:
            return 1
        total = 0.0
        for lvl in range(1, self.max_level):
            step = self.step_xp(lvl)
            if total + step <= xp + 1e-9:
                total += step
            else:
                return lvl
        return self.max_level

    def rested_xp_bonus(self, offline_hours: float, max_cap_pct: float = 1.5) -> float:
        """Offline rested XP multiplier in [1.0, max_cap_pct]."""
        clamped_hours = max(0.0, offline_hours)
        bonus = min(clamped_hours * 0.01, max(0.0, max_cap_pct - 1.0))
        return 1.0 + bonus

    def catch_up_xp_mult(self, player_lvl: int, server_median_lvl: int) -> float:
        """Catch-up multiplier > 1.0 for players below server median."""
        if player_lvl >= server_median_lvl:
            return 1.0
        gap = server_median_lvl - player_lvl
        return min(3.0, 1.0 + 0.12 * gap)


RARITY_TIERS: Tuple[str, ...] = (
    "common",
    "uncommon",
    "rare",
    "epic",
    "legendary",
    "mythic",
)
_RARITY_MULT: Dict[str, float] = {
    "common": 1.0,
    "uncommon": 1.2,
    "rare": 1.5,
    "epic": 1.9,
    "legendary": 2.4,
    "mythic": 3.0,
}


def power_score(
    item_lvl: int,
    rarity: str,
    upgrade_rank: int = 0,
    socketed_gems: int = 0,
) -> float:
    """Deterministic gear power score. Cosmetics NEVER contribute."""
    if rarity not in _RARITY_MULT:
        raise ValueError(f"Unknown rarity: {rarity}")
    base = max(1, item_lvl) * 2.0
    mult = _RARITY_MULT[rarity]
    upgrade_bonus = 1.0 + 0.05 * max(0, upgrade_rank)
    gem_bonus = 1.0 + 0.03 * max(0, socketed_gems)
    return base * mult * upgrade_bonus * gem_bonus


def cosmetic_power_delta(cosmetic_items: List[Dict[str, Any]]) -> float:
    """Hard non-P2W invariant: cosmetics always contribute exactly 0.0 combat power."""
    _ = cosmetic_items
    return 0.0


@dataclass
class MasteryTrack:
    """Horizontal profession/weapon mastery track."""
    name: str
    max_rank: int = 20
    _xp_per_rank: List[float] = field(default_factory=list)

    def __post_init__(self) -> None:
        self._xp_per_rank = [100.0 * ((r + 1) ** 1.3) for r in range(self.max_rank)]

    def xp_for_rank(self, rank: int) -> float:
        if rank <= 0:
            return 0.0
        return sum(self._xp_per_rank[: min(rank, self.max_rank)])

    def rank_from_xp(self, xp: float) -> int:
        r = 0
        rem = max(0.0, xp)
        while r < self.max_rank and rem + 1e-9 >= self._xp_per_rank[r]:
            rem -= self._xp_per_rank[r]
            r += 1
        return r


@dataclass
class MasteryCodex:
    """Horizontal masteries, achievements, titles, and Prestige/Paragon loop."""
    tracks: Dict[str, MasteryTrack] = field(default_factory=dict)
    achievements: Dict[str, bool] = field(default_factory=dict)
    prestige_level: int = 0
    paragon_rank: int = 0

    def add_track(self, name: str, max_rank: int = 20) -> MasteryTrack:
        track = MasteryTrack(name=name, max_rank=max_rank)
        self.tracks[name] = track
        return track

    def prestige_reset(self, max_prestige: int = 10) -> None:
        self.prestige_level = min(self.prestige_level + 1, max_prestige)
        self.paragon_rank = self.prestige_level * 5

    def unlock_achievement(self, key: str) -> None:
        self.achievements[key] = True

    def get_titles(self) -> List[str]:
        titles = sorted(k for k, v in self.achievements.items() if v)
        if self.prestige_level > 0:
            titles.append(f"Prestige {self.prestige_level}")
        return titles


@dataclass
class BattlePass:
    """Season battle pass: free + premium tracks, strictly cosmetic-only (zero P2W)."""
    tiers: int = 50
    xp_per_tier: float = 1000.0
    premium: bool = False

    def xp_for_tier(self, tier: int) -> float:
        return max(0, min(tier, self.tiers)) * self.xp_per_tier

    def tier_from_xp(self, xp: float) -> int:
        if xp <= 0.0:
            return 0
        return min(int(xp // self.xp_per_tier), self.tiers)

    def combat_power_delta_premium(self) -> float:
        """Hard invariant: premium track grants zero PvP/combat stats."""
        return 0.0

    def rewards_for_tier(self, tier: int) -> Dict[str, Any]:
        rewards: Dict[str, Any] = {
            "tier": tier,
            "free": f"free_banner_or_title_t{tier}",
            "premium": f"cosmetic_skin_or_emote_t{tier}" if self.premium else None,
            "combat_power_delta": 0.0,
        }
        return rewards


@dataclass
class DailyStreakTracker:
    """Tracks consecutive login days with a configurable grace window (anti-churn)."""
    grace_days: int = 1
    _current_streak: int = 0
    _last_login_day: Optional[int] = None

    def login(self, current_day: int) -> int:
        if self._last_login_day is None:
            self._current_streak = 1
            self._last_login_day = current_day
            return self._current_streak
        gap = current_day - self._last_login_day
        if gap <= 0:
            return self._current_streak
        if gap <= 1 + self.grace_days:
            self._current_streak += 1
        else:
            self._current_streak = 1
        self._last_login_day = current_day
        return self._current_streak

    @property
    def current_streak(self) -> int:
        return self._current_streak

    def daily_contracts(self) -> List[str]:
        return ["daily_quest_2", "daily_craft_3", "daily_minigame_1"]

    def weekly_contracts(self) -> List[str]:
        return ["weekly_coop_raid_1", "weekly_gather_50", "weekly_race_3"]


def next_goal_recommender(xp_curve: XPLevelCurve, current_xp: float) -> str:
    """Session-1 Zeigarnik next-goal cliffhanger recommender."""
    lvl = xp_curve.level_from_xp(current_xp)
    if lvl >= xp_curve.max_level:
        return f"Max Level {lvl} reached — Prestige Rank unlocked!"
    cur_base = xp_curve.xp_for_level(lvl)
    nxt_base = xp_curve.xp_for_level(lvl + 1)
    rem = max(0.0, nxt_base - current_xp)
    pct = ((current_xp - cur_base) / (nxt_base - cur_base)) if nxt_base > cur_base else 1.0
    return (
        f"Only {rem:.0f} XP to Level {lvl + 1} ({pct * 100.0:.1f}% there) — "
        "complete 1 more quest or daily special!"
    )


# ══════════════════════════════════════════════════════════════════════════════
# 2. LIVE-OPS SPECIALS, SMART RARITY LOOT ENGINE, L1 FAUCETS/SINKS,
#    WSOP TABLE TIERS & CLOSED-LOOP STOREFRONT CATALOG
# ══════════════════════════════════════════════════════════════════════════════

@dataclass
class LiveOpsSpecial:
    date_iso: str
    holiday_event: Optional[str]
    weather_override: Optional[str]
    ui_theme_override: Optional[str]
    jukebox_track: str
    daily_free_chest_gold: float
    hot_zone_bonus: Dict[str, Any]
    daily_shop_deals: List[Dict[str, Any]]
    loot_rate_up_tag: Optional[str]


class LiveOpsCalendar:
    """Deterministic Daily, Weekly, and Holiday Festival Live-Ops calendar."""

    HOLIDAYS: Dict[Tuple[int, int, int, int], Dict[str, str]] = {
        (12, 15, 12, 31): {
            "name": "Winter Frost Festival",
            "weather": "storm",
            "theme": "glass_neon",
            "track": "frost_bells_128bpm",
            "tag": "winter_frost",
        },
        (10, 20, 10, 31): {
            "name": "Harvest Moon Haunt",
            "weather": "fog",
            "theme": "axon_dark",
            "track": "midnight_organ_132bpm",
            "tag": "harvest_haunt",
        },
        (1, 25, 2, 10): {
            "name": "Lunar Lantern Festival",
            "weather": "clear",
            "theme": "saloon_wood",
            "track": "lantern_drums_136bpm",
            "tag": "lunar_lantern",
        },
        (6, 18, 6, 30): {
            "name": "Summer Solstice Carnival",
            "weather": "clear",
            "theme": "paper_light",
            "track": "solstice_groove_124bpm",
            "tag": "summer_solstice",
        },
    }

    HOT_ZONES: Tuple[str, ...] = (
        "Harbor Docks (2x Fishing & Salvage)",
        "Ironworks Forge (2x Crafting Mastery)",
        "Downtown Plaza (2x Bounty Gold)",
        "Emerald Woods (2x Gathering & Rare Chests)",
    )

    SHOP_POOL: Tuple[Tuple[str, float, str], ...] = (
        ("Neon Jacket Cosmetic", 120.0, "epic"),
        ("Saloon Hat Cosmetic", 45.0, "rare"),
        ("Pet Corgi Collar", 60.0, "rare"),
        ("Jukebox Vinyl Pack", 25.0, "uncommon"),
        ("Crafting Spark Bundle", 35.0, "uncommon"),
        ("Campfire Emote", 80.0, "epic"),
        ("Starlight Mount Saddle", 250.0, "legendary"),
    )

    @staticmethod
    def _det_int(key: str, mod: int) -> int:
        h = hashlib.sha256(key.encode("utf-8")).hexdigest()
        return int(h[:8], 16) % mod

    def active_holiday(self, month: int, day: int) -> Optional[Dict[str, str]]:
        md = (month, day)
        for (m1, d1, m2, d2), info in self.HOLIDAYS.items():
            if (m1, d1) <= md <= (m2, d2):
                return info
        return None

    def get_daily_special(self, date_iso: str) -> LiveOpsSpecial:
        """Return deterministic daily + holiday specials for `YYYY-MM-DD`."""
        parts = date_iso.split("-")
        month = int(parts[1]) if len(parts) >= 2 else 1
        day = int(parts[2]) if len(parts) >= 3 else 1
        hol = self.active_holiday(month, day)

        hz_idx = self._det_int(f"hotzone:{date_iso}", len(self.HOT_ZONES))
        deals: List[Dict[str, Any]] = []
        used: set[int] = set()
        for slot in range(3):
            idx = self._det_int(f"deal:{date_iso}:{slot}", len(self.SHOP_POOL))
            while idx in used:
                idx = (idx + 1) % len(self.SHOP_POOL)
            used.add(idx)
            name, base_price, rarity = self.SHOP_POOL[idx]
            disc_pct = 20 + 10 * self._det_int(f"disc:{date_iso}:{slot}", 4)  # 20..50%
            deals.append({
                "item": name,
                "rarity": rarity,
                "base_gold": base_price,
                "discount_pct": disc_pct,
                "sale_gold": round(base_price * (1.0 - disc_pct / 100.0), 2),
                "cosmetic_or_utility_only": True,
            })

        return LiveOpsSpecial(
            date_iso=date_iso,
            holiday_event=hol["name"] if hol else None,
            weather_override=hol["weather"] if hol else None,
            ui_theme_override=hol["theme"] if hol else None,
            jukebox_track=hol["track"] if hol else "plaza_daily_mix_120bpm",
            daily_free_chest_gold=75.0 if hol else 40.0,
            hot_zone_bonus={
                "zone": self.HOT_ZONES[hz_idx],
                "xp_mult": 2.0 if hol else 1.5,
                "gold_mult": 1.5,
            },
            daily_shop_deals=deals,
            loot_rate_up_tag=hol["tag"] if hol else None,
        )


class LootRollEngine:
    """Provably-fair 6-tier rarity loot roller with soft/hard pity, duplicate dust,
    rarity-scaled affixes, and holiday rate-up banners."""

    BASE_PROBS: Dict[str, float] = {
        "common": 0.55,
        "uncommon": 0.25,
        "rare": 0.12,
        "epic": 0.055,
        "legendary": 0.020,
        "mythic": 0.005,
    }
    DUST_VALUE: Dict[str, int] = {
        "common": 5,
        "uncommon": 15,
        "rare": 40,
        "epic": 120,
        "legendary": 400,
        "mythic": 1000,
    }
    AFFIX_POOL: Tuple[str, ...] = (
        "Swiftness", "Flameproof", "Lucky", "Vampiric", "Sturdy", "Radiant", "Echoing"
    )
    ITEM_POOL: Dict[str, Tuple[str, ...]] = {
        "common": ("Traveler Boots", "Iron Dagger", "Camp Lantern"),
        "uncommon": ("Ranger Cloak", "Steel Saber", "Brass Compass"),
        "rare": ("Stormbreaker Bow", "Neon Visor", "Tactician Ring"),
        "epic": ("Dragonscale Mantle", "Cyber Katana", "Valkyrie Crest"),
        "legendary": ("Sunforged Greatsword", "Chronos Coat", "Aegis Crown"),
        "mythic": ("OmniWorld Astral Blade", "Sovereign Starlight Wings"),
    }

    def __init__(
        self,
        server_seed: str = "omniworld_srv_seed",
        client_seed: str = "player_seed",
        soft_pity_start: int = 20,
        hard_pity_limit: int = 30,
    ):
        self.server_seed = server_seed
        self.client_seed = client_seed
        self.soft_pity_start = soft_pity_start
        self.hard_pity_limit = hard_pity_limit
        self.nonce = 0
        self.pity_counter = 0
        self.owned_items: set[str] = set()
        self.crafting_dust: int = 0

    def commit_hash(self) -> str:
        return hashlib.sha256(
            f"{self.server_seed}|{self.client_seed}".encode("utf-8")
        ).hexdigest()

    def _roll_u01(self, tag: str) -> float:
        raw = f"{self.server_seed}:{self.client_seed}:{self.nonce}:{tag}"
        h = hashlib.sha256(raw.encode("utf-8")).hexdigest()
        return int(h[:13], 16) / float(16 ** 13)

    def roll(self, rate_up_tag: Optional[str] = None) -> Dict[str, Any]:
        """Execute one provably-fair roll with soft/hard pity & duplicate dust."""
        self.nonce += 1
        self.pity_counter += 1

        if self.pity_counter >= self.hard_pity_limit:
            rarity = "legendary"
            pity_triggered = True
        else:
            pity_triggered = False
            probs = dict(self.BASE_PROBS)
            if self.pity_counter >= self.soft_pity_start:
                extra = 0.04 * (self.pity_counter - self.soft_pity_start + 1)
                boost = min(extra, probs["common"] - 0.05)
                probs["common"] -= boost
                probs["legendary"] += boost * 0.75
                probs["mythic"] += boost * 0.25
            u = self._roll_u01("rarity")
            acc = 0.0
            rarity = "common"
            for tier in RARITY_TIERS:
                acc += probs[tier]
                if u < acc:
                    rarity = tier
                    break

        if rarity in ("legendary", "mythic"):
            self.pity_counter = 0

        pool = self.ITEM_POOL[rarity]
        idx = int(self._roll_u01("item") * len(pool)) % len(pool)
        item_name = pool[idx]
        if rate_up_tag and rarity in ("epic", "legendary", "mythic"):
            item_name = f"[{rate_up_tag}] {item_name}"

        n_affixes = min(3, RARITY_TIERS.index(rarity) // 2 + (1 if rarity != "common" else 0))
        affixes: List[str] = []
        for a_i in range(n_affixes):
            af_idx = int(self._roll_u01(f"affix_{a_i}") * len(self.AFFIX_POOL)) % len(self.AFFIX_POOL)
            af = self.AFFIX_POOL[af_idx]
            if af not in affixes:
                affixes.append(af)

        is_duplicate = item_name in self.owned_items
        dust_awarded = 0
        if is_duplicate:
            dust_awarded = self.DUST_VALUE[rarity]
            self.crafting_dust += dust_awarded
        else:
            self.owned_items.add(item_name)

        return {
            "nonce": self.nonce,
            "rarity": rarity,
            "item": item_name,
            "affixes": affixes,
            "pity_triggered": pity_triggered,
            "pity_counter_after": self.pity_counter,
            "duplicate": is_duplicate,
            "dust_awarded": dust_awarded,
            "total_dust": self.crafting_dust,
        }


L1_FREE_FAUCETS: Dict[str, Dict[str, Any]] = {
    "smash_crate": {"gold": 3.0, "xp": 5.0, "cost": 0.0, "level_req": 1},
    "forage_herb_or_ore": {"gold": 5.0, "xp": 8.0, "cost": 0.0, "level_req": 1},
    "fishing_catch": {"gold": 8.0, "xp": 12.0, "cost": 0.0, "level_req": 1},
    "world_discovery": {"gold": 10.0, "xp": 25.0, "cost": 0.0, "level_req": 1},
    "daily_free_spin": {"gold": 25.0, "xp": 15.0, "cost": 0.0, "level_req": 1},
    "tavern_micro_bounty": {"gold": 20.0, "xp": 35.0, "cost": 0.0, "level_req": 1},
    "hourly_bust_protection_reload": {"chips": 100.0, "trigger_below": 20.0, "cost": 0.0, "level_req": 1},
}

L1_FUN_MICRO_SINKS: Dict[str, Dict[str, Any]] = {
    "jukebox_coin": {"gold_cost": 2.0, "kind": "social_fun"},
    "arcade_token": {"gold_cost": 5.0, "kind": "minigame"},
    "pet_treat": {"gold_cost": 4.0, "kind": "companion"},
    "street_food_potion": {"gold_cost": 8.0, "kind": "consumable"},
    "fast_travel_taxi": {"gold_cost": 10.0, "kind": "convenience"},
    "hair_dye_transmog": {"gold_cost": 15.0, "kind": "cosmetic"},
    "gear_repair": {"gold_cost": 20.0, "kind": "maintenance"},
    "auction_house_tax": {"rate": 0.05, "kind": "market_sink"},
}


@dataclass(frozen=True)
class TableTier:
    tier_id: str
    name: str
    small_blind: float
    big_blind: float
    min_buy_in: float
    max_buy_in: float
    rake_rate: float
    rake_cap: float
    theme: str
    dealer_voice: str


TABLE_TIER_LADDER: Tuple[TableTier, ...] = (
    TableTier("T1", "Rookie Saloon", 1.0, 2.0, 20.0, 100.0, 0.03, 3.0, "saloon_wood", "dealer_warm"),
    TableTier("T2", "Downtown Lounge", 5.0, 10.0, 100.0, 500.0, 0.04, 15.0, "paper_light", "dealer_smooth"),
    TableTier("T3", "High-Roller Club", 25.0, 50.0, 500.0, 2500.0, 0.04, 60.0, "axon_dark", "dealer_crisp"),
    TableTier("T4", "VIP Penthouse", 100.0, 200.0, 2000.0, 10000.0, 0.05, 200.0, "glass_neon", "dealer_vip"),
    TableTier("T5", "Grand Championship", 500.0, 1000.0, 10000.0, 100000.0, 0.05, 800.0, "vip_gold", "dealer_champ"),
)


@dataclass(frozen=True)
class StorefrontSKU:
    sku_id: str
    label: str
    price_usd: float
    base_chips: int
    bonus_pct: int
    total_chips: int
    one_time_only: bool = False
    cosmetic_bonus: Optional[str] = None


class StorefrontCatalog:
    """Closed-loop virtual chip & cosmetic storefront ($4.99 - $299.99).
    Enforces strict non-cashout / social-entertainment-only invariants."""

    CASHOUT_ENABLED: bool = False
    PEER_RMT_TRANSFER_ENABLED: bool = False

    SKUS: Tuple[StorefrontSKU, ...] = (
        StorefrontSKU("welcome_499", "Welcome Starter", 4.99, 500, 200, 1500, True, "starter_card_back"),
        StorefrontSKU("chips_499", "Starter Pack", 4.99, 500, 0, 500),
        StorefrontSKU("chips_999", "Core Pack", 9.99, 1000, 10, 1100),
        StorefrontSKU("chips_2499", "Mid-Value Pack", 24.99, 2500, 20, 3000),
        StorefrontSKU("chips_7499", "Enthusiast Pack", 74.99, 7500, 35, 10125),
        StorefrontSKU("chips_9999", "Best Value Pack", 99.99, 10000, 45, 14500, False, "neon_felt"),
        StorefrontSKU("chips_19999", "VIP Pack", 199.99, 20000, 60, 32000, False, "vip_avatar_frame"),
        StorefrontSKU("chips_29999", "Elite Championship Pack", 299.99, 30000, 75, 52500, False, "championship_ring"),
    )

    @classmethod
    def purchase(
        cls,
        sku_id: str,
        confirmation_token: Optional[str],
        already_bought: Optional[set[str]] = None,
    ) -> Dict[str, Any]:
        """Requires explicit user confirmation token; never allows cashout."""
        if cls.CASHOUT_ENABLED or cls.PEER_RMT_TRANSFER_ENABLED:
            raise RuntimeError("Closed-loop virtual economy invariant violated")
        if not confirmation_token or not confirmation_token.startswith("CONFIRM_"):
            return {"ok": False, "error": "explicit_confirmation_required", "chips_granted": 0}
        sku = next((s for s in cls.SKUS if s.sku_id == sku_id), None)
        if sku is None:
            return {"ok": False, "error": "unknown_sku", "chips_granted": 0}
        if sku.one_time_only and already_bought and sku_id in already_bought:
            return {"ok": False, "error": "one_time_sku_already_claimed", "chips_granted": 0}
        return {
            "ok": True,
            "sku_id": sku.sku_id,
            "price_usd": sku.price_usd,
            "chips_granted": sku.total_chips,
            "cosmetic_bonus": sku.cosmetic_bonus,
            "combat_power_delta": 0.0,
            "cashout_enabled": cls.CASHOUT_ENABLED,
        }


# ══════════════════════════════════════════════════════════════════════════════
# 3. MATCHMAKING — ELO + EXACT MARK GLICKMAN GLICKO-2
# ══════════════════════════════════════════════════════════════════════════════

class EloRating:
    """Standard Elo rating preserving total rating sum (ra' + rb' == ra + rb)."""

    def __init__(self, k_factor: float = 32.0):
        self.k_factor = k_factor

    def expected_score(self, ra: float, rb: float) -> float:
        return 1.0 / (1.0 + 10.0 ** ((rb - ra) / 400.0))

    def update(self, ra: float, rb: float, score_a: float) -> Tuple[float, float]:
        ea = self.expected_score(ra, rb)
        delta = self.k_factor * (score_a - ea)
        return ra + delta, rb - delta


class Glicko2Rating:
    """Exact Mark Glickman Glicko-2 rating system (with 173.7178 scale factor
    and bounded Illinois volatility root-finder)."""

    SCALE: float = 173.7178
    TAU: float = 0.5
    EPS: float = 1e-6

    def __init__(self, mu: float = 1500.0, rd: float = 350.0, sigma: float = 0.06):
        self.mu = float(mu)
        self.rd = float(rd)
        self.sigma = float(sigma)

    @staticmethod
    def _g(phi: float) -> float:
        return 1.0 / math.sqrt(1.0 + (3.0 * phi * phi) / (math.pi * math.pi))

    @staticmethod
    def _e(mu_g: float, mu_j: float, phi_j: float) -> float:
        exponent = -Glicko2Rating._g(phi_j) * (mu_g - mu_j)
        exponent = max(-60.0, min(60.0, exponent))
        return 1.0 / (1.0 + math.exp(exponent))

    def _illinois_volatility(self, phi: float, v: float, delta: float) -> float:
        a = math.log(self.sigma * self.sigma)
        tau2 = self.TAU * self.TAU
        phi2 = phi * phi
        delta2 = delta * delta

        def f(x: float) -> float:
            ex = math.exp(max(-60.0, min(60.0, x)))
            num = ex * (delta2 - phi2 - v - ex)
            den = 2.0 * (phi2 + v + ex) ** 2
            return (num / den) - (x - a) / tau2

        A = a
        if delta2 > phi2 + v:
            B = math.log(delta2 - phi2 - v)
        else:
            k = 1
            while k < 100 and f(a - k * self.TAU) < 0.0:
                k += 1
            B = a - k * self.TAU

        fA = f(A)
        fB = f(B)
        for _ in range(100):
            if abs(B - A) <= self.EPS:
                break
            denom = fB - fA
            if abs(denom) < 1e-18:
                break
            C = A + (A - B) * fA / denom
            fC = f(C)
            if fC * fB <= 0.0:
                A, fA = B, fB
            else:
                fA /= 2.0
            B, fB = C, fC
        return math.exp(A / 2.0)

    def update(
        self,
        opponents: List[Tuple[float, float]],
        scores: List[float],
    ) -> "Glicko2Rating":
        """Update rating after a rating period of `(opp_mu, opp_rd)` and `scores`."""
        mu_g = (self.mu - 1500.0) / self.SCALE
        phi = self.rd / self.SCALE

        if not opponents:
            phi_new = math.sqrt(phi * phi + self.sigma * self.sigma)
            return Glicko2Rating(mu=self.mu, rd=min(350.0, phi_new * self.SCALE), sigma=self.sigma)

        v_inv = 0.0
        delta_sum = 0.0
        for (opp_mu, opp_rd), s in zip(opponents, scores):
            mu_j = (opp_mu - 1500.0) / self.SCALE
            phi_j = opp_rd / self.SCALE
            g_j = self._g(phi_j)
            e_j = self._e(mu_g, mu_j, phi_j)
            v_inv += (g_j * g_j) * e_j * (1.0 - e_j)
            delta_sum += g_j * (s - e_j)

        v = 1.0 / max(v_inv, 1e-12)
        delta = v * delta_sum
        new_sigma = self._illinois_volatility(phi, v, delta)

        phi_star = math.sqrt(phi * phi + new_sigma * new_sigma)
        phi_new = 1.0 / math.sqrt(1.0 / (phi_star * phi_star) + 1.0 / v)
        mu_new = mu_g + (phi_new * phi_new) * delta_sum

        return Glicko2Rating(
            mu=1500.0 + self.SCALE * mu_new,
            rd=self.SCALE * phi_new,
            sigma=new_sigma,
        )

    def inactivity_rd_increase(self, periods_missed: int = 1) -> "Glicko2Rating":
        phi = self.rd / self.SCALE
        for _ in range(max(0, periods_missed)):
            phi = math.sqrt(phi * phi + self.sigma * self.sigma)
        return Glicko2Rating(mu=self.mu, rd=min(350.0, phi * self.SCALE), sigma=self.sigma)


class Matchmaker:
    """Pairs players minimizing rating spread with expected win prob in [0.40, 0.60]."""

    def __init__(self, elo: Optional[EloRating] = None):
        self.elo = elo or EloRating()

    def find_pair(self, ratings: List[float]) -> Optional[Tuple[int, int, float]]:
        if len(ratings) < 2:
            return None
        best_pair: Optional[Tuple[int, int, float]] = None
        best_spread = float("inf")
        for i in range(len(ratings)):
            for j in range(i + 1, len(ratings)):
                spread = abs(ratings[i] - ratings[j])
                if spread < best_spread:
                    best_spread = spread
                    best_pair = (i, j, spread)
        return best_pair

    def acceptable_pair(self, ratings: List[float]) -> bool:
        pair = self.find_pair(ratings)
        if pair is None:
            return False
        i, j, _ = pair
        e = self.elo.expected_score(ratings[i], ratings[j])
        return 0.40 <= e <= 0.60


# ══════════════════════════════════════════════════════════════════════════════
# 4. 1,000-BOT MONTE CARLO ECONOMY & COMBAT PARITY AUTO-BALANCER
# ══════════════════════════════════════════════════════════════════════════════

@dataclass
class EconomyConfig:
    n_bots: int = 1000
    days: int = 30
    seed: int = 42
    initial_gold_per_bot: float = 400.0
    quest_gold: float = 50.0
    mob_gold: float = 30.0
    salvage_gold: float = 15.0
    repair_fee: float = 20.0
    craft_fee: float = 10.0
    ah_tax_rate: float = 0.05
    consumable_cost: float = 25.0
    housing_upkeep: float = 10.0
    archetype_weights: Dict[str, float] = field(default_factory=lambda: {
        "casual": 0.50,
        "grinder": 0.25,
        "crafter": 0.15,
        "trader": 0.10,
    })


@dataclass
class BalanceReport:
    initial_inflation_pct: float
    final_inflation_pct: float
    tuned_ah_tax_rate: float
    tuned_repair_fee: float
    gini: float
    converged: bool
    iterations: int = 0


class EconomySimulator:
    """Deterministic 1,000-bot Monte Carlo economy simulator."""

    def __init__(self, config: Optional[EconomyConfig] = None):
        self.config = config or EconomyConfig()

    def _daily_gold_for_archetype(self, arch: str, rng: random.Random) -> float:
        c = self.config
        jitter = 0.85 + 0.30 * rng.random()
        if arch == "casual":
            base = c.quest_gold * 0.5 + c.mob_gold * 0.3 + c.salvage_gold * 0.1
        elif arch == "grinder":
            base = c.quest_gold * 0.8 + c.mob_gold * 1.2 + c.salvage_gold * 0.3
        elif arch == "crafter":
            base = c.quest_gold * 0.3 + c.mob_gold * 0.2 + c.salvage_gold * 0.8
        else:  # trader
            base = c.quest_gold * 0.2 + c.mob_gold * 0.1 + c.salvage_gold * 0.5
        return base * jitter

    def _daily_gold_spend_for_archetype(self, arch: str, gold_pool: float) -> float:
        c = self.config
        # Proportional trade/tax sink + fixed L1/maintenance sinks
        if arch == "casual":
            spend = c.repair_fee * 0.5 + c.consumable_cost * 0.3 + c.housing_upkeep * 0.2 + c.ah_tax_rate * gold_pool * 0.15
        elif arch == "grinder":
            spend = c.repair_fee * 1.3 + c.consumable_cost * 0.8 + c.housing_upkeep * 0.3 + c.ah_tax_rate * gold_pool * 0.20
        elif arch == "crafter":
            spend = c.craft_fee * 1.2 + c.repair_fee * 0.3 + c.housing_upkeep * 0.4 + c.ah_tax_rate * gold_pool * 0.30
        else:  # trader
            spend = c.ah_tax_rate * gold_pool * 0.50 + c.craft_fee * 0.3 + c.housing_upkeep * 0.2
        return min(max(0.0, spend), gold_pool)

    def simulate(self) -> Dict[str, Any]:
        c = self.config
        rng = random.Random(c.seed)
        bot_gold = [float(c.initial_gold_per_bot)] * c.n_bots

        names = list(c.archetype_weights.keys())
        weights = list(c.archetype_weights.values())
        w_sum = sum(weights)
        archetypes: List[str] = []
        for _ in range(c.n_bots):
            r = rng.random() * w_sum
            acc = 0.0
            chosen = names[-1]
            for name, w in zip(names, weights):
                acc += w
                if r <= acc:
                    chosen = name
                    break
            archetypes.append(chosen)

        gold_history: List[float] = []
        last_faucet = 0.0
        last_sink = 0.0
        for _day in range(c.days):
            daily_faucet = 0.0
            daily_sink = 0.0
            for i, arch in enumerate(archetypes):
                earned = self._daily_gold_for_archetype(arch, rng)
                bot_gold[i] += earned
                daily_faucet += earned
                spent = self._daily_gold_spend_for_archetype(arch, bot_gold[i])
                bot_gold[i] -= spent
                daily_sink += spent
            last_faucet = daily_faucet
            last_sink = daily_sink
            gold_history.append(sum(bot_gold))

        # Measure steady-state week-over-week inflation on the final full week
        if len(gold_history) >= 14:
            w_prev = gold_history[-8]
            w_now = gold_history[-1]
            weekly_inflation_pct = ((w_now - w_prev) / w_prev * 100.0) if w_prev > 0 else 0.0
        elif len(gold_history) >= 7:
            w_prev = gold_history[0]
            w_now = gold_history[-1]
            weekly_inflation_pct = ((w_now - w_prev) / w_prev * 100.0) if w_prev > 0 else 0.0
        else:
            weekly_inflation_pct = 0.0

        gini = self._gini(bot_gold)
        walls = self._find_progression_walls(XPLevelCurve())
        f_ratio = last_faucet / last_sink if last_sink > 0 else 999.0

        return {
            "total_gold": sum(bot_gold),
            "gold_history": gold_history,
            "weekly_inflation_pct": weekly_inflation_pct,
            "gini_coefficient": gini,
            "progression_wall_levels": walls,
            "faucet_to_sink_ratio": f_ratio,
        }

    @staticmethod
    def _gini(values: List[float]) -> float:
        """Exact Gini coefficient in [0, 1]."""
        if not values:
            return 0.0
        total = sum(values)
        if total <= 0.0:
            return 0.0
        sorted_v = sorted(values)
        n = len(sorted_v)
        num = sum((2 * (i + 1) - n - 1) * v for i, v in enumerate(sorted_v))
        return max(0.0, min(1.0, num / (n * total)))

    @staticmethod
    def _find_progression_walls(curve: XPLevelCurve) -> List[int]:
        walls: List[int] = []
        for lvl in range(2, curve.max_level):
            step_cur = curve.step_xp(lvl)
            step_prev = curve.step_xp(lvl - 1)
            if step_prev > 0 and (step_cur / step_prev) > 2.0:
                walls.append(lvl)
        return walls


def auto_balance_economy(
    config: Optional[EconomyConfig] = None,
    target_weekly_inflation_pct: float = 1.0,
    max_iters: int = 15,
) -> BalanceReport:
    """Automatically tune economy sink scale via bracketed bisection until
    simulated weekly inflation converges within +/-1.5% of target."""
    c = config or EconomyConfig()
    res0 = EconomySimulator(c).simulate()
    initial_inflation = res0["weekly_inflation_pct"]

    def eval_scale(scale: float) -> Tuple[EconomyConfig, Dict[str, Any]]:
        cfg = EconomyConfig(
            n_bots=c.n_bots,
            days=c.days,
            seed=c.seed,
            initial_gold_per_bot=c.initial_gold_per_bot,
            quest_gold=c.quest_gold,
            mob_gold=c.mob_gold,
            salvage_gold=c.salvage_gold,
            repair_fee=c.repair_fee * scale,
            craft_fee=c.craft_fee * scale,
            ah_tax_rate=min(0.45, max(0.005, c.ah_tax_rate * scale)),
            consumable_cost=c.consumable_cost * scale,
            housing_upkeep=c.housing_upkeep * scale,
            archetype_weights=dict(c.archetype_weights),
        )
        return cfg, EconomySimulator(cfg).simulate()

    lo_s, hi_s = 0.1, 6.0
    best_cfg = c
    best_res = res0
    best_err = abs(initial_inflation - target_weekly_inflation_pct)
    converged = best_err <= 1.5
    iters = 0

    if not converged:
        for it in range(1, max_iters + 1):
            iters = it
            mid_s = 0.5 * (lo_s + hi_s)
            cfg, res = eval_scale(mid_s)
            infl = res["weekly_inflation_pct"]
            err = abs(infl - target_weekly_inflation_pct)
            if err < best_err:
                best_err = err
                best_cfg = cfg
                best_res = res
            if err <= 1.5:
                converged = True
                break
            # Higher sink scale -> lower inflation
            if infl > target_weekly_inflation_pct:
                lo_s = mid_s
            else:
                hi_s = mid_s

    return BalanceReport(
        initial_inflation_pct=initial_inflation,
        final_inflation_pct=best_res["weekly_inflation_pct"],
        tuned_ah_tax_rate=best_cfg.ah_tax_rate,
        tuned_repair_fee=best_cfg.repair_fee,
        gini=best_res["gini_coefficient"],
        converged=converged,
        iterations=iters,
    )


@dataclass
class ClassSpec:
    name: str
    base_dps: float = 100.0
    base_hp: float = 1000.0
    crit_rate: float = 0.15
    crit_mult: float = 1.5


class CombatParitySimulator:
    """Deterministic round-robin duel simulator across classes/builds."""

    def __init__(
        self,
        classes_specs: List[ClassSpec],
        duels_per_pair: int = 200,
        seed: int = 42,
    ):
        self.classes = classes_specs
        self.duels_per_pair = duels_per_pair
        self.seed = seed
        self.win_rate_matrix: Dict[Tuple[str, str], float] = {}

    def _pair_seed(self, name_a: str, name_b: str) -> int:
        raw = f"{self.seed}:{name_a}:{name_b}".encode("utf-8")
        return int(hashlib.sha256(raw).hexdigest()[:8], 16)

    def run(self) -> Dict[str, Dict[str, float]]:
        for ai, a in enumerate(self.classes):
            for bi, b in enumerate(self.classes):
                if ai == bi:
                    self.win_rate_matrix[(a.name, b.name)] = 0.5
                    continue
                if ai > bi:
                    # Symmetry: guarantee P(b beats a) == 1 - P(a beats b)
                    self.win_rate_matrix[(a.name, b.name)] = (
                        1.0 - self.win_rate_matrix[(b.name, a.name)]
                    )
                    continue
                pair_rng = random.Random(self._pair_seed(a.name, b.name))
                wins_a = 0.0
                for d_idx in range(self.duels_per_pair):
                    hp_a = a.base_hp
                    hp_b = b.base_hp
                    a_first = (d_idx % 2 == 0)
                    dt_scale = 0.2
                    for _tick in range(2000):
                        if a_first:
                            dmg_a = a.base_dps * dt_scale * (a.crit_mult if pair_rng.random() < a.crit_rate else 1.0) * (0.85 + 0.30 * pair_rng.random())
                            hp_b -= dmg_a
                            if hp_b <= 0.0:
                                wins_a += 1.0
                                break
                            dmg_b = b.base_dps * dt_scale * (b.crit_mult if pair_rng.random() < b.crit_rate else 1.0) * (0.85 + 0.30 * pair_rng.random())
                            hp_a -= dmg_b
                            if hp_a <= 0.0:
                                break
                        else:
                            dmg_b = b.base_dps * dt_scale * (b.crit_mult if pair_rng.random() < b.crit_rate else 1.0) * (0.85 + 0.30 * pair_rng.random())
                            hp_a -= dmg_b
                            if hp_a <= 0.0:
                                break
                            dmg_a = a.base_dps * dt_scale * (a.crit_mult if pair_rng.random() < a.crit_rate else 1.0) * (0.85 + 0.30 * pair_rng.random())
                            hp_b -= dmg_a
                            if hp_b <= 0.0:
                                wins_a += 1.0
                                break
                    else:
                        if hp_a > hp_b:
                            wins_a += 1.0
                        elif abs(hp_a - hp_b) < 1e-9:
                            wins_a += 0.5
                self.win_rate_matrix[(a.name, b.name)] = wins_a / self.duels_per_pair

        return {
            a.name: {b.name: self.win_rate_matrix[(a.name, b.name)] for b in self.classes}
            for a in self.classes
        }

    def find_imbalanced(self, lo: float = 0.45, hi: float = 0.55) -> List[str]:
        imbalanced: List[str] = []
        for a in self.classes:
            rates = [
                self.win_rate_matrix[(a.name, b.name)]
                for b in self.classes
                if b.name != a.name
            ]
            avg = sum(rates) / len(rates) if rates else 0.5
            if avg < lo or avg > hi:
                imbalanced.append(a.name)
        return imbalanced


def auto_balance_classes(
    classes_specs: List[ClassSpec],
    duels_per_pair: int = 200,
    seed: int = 42,
    max_iters: int = 35,
    lo: float = 0.46,
    hi: float = 0.54,
) -> Tuple[List[ClassSpec], Dict[str, Dict[str, float]], bool]:
    """Iteratively tune `base_dps` proportionally to win-rate error until every
    class lands inside [lo, hi]."""
    specs = [
        ClassSpec(
            name=s.name,
            base_dps=s.base_dps,
            base_hp=s.base_hp,
            crit_rate=s.crit_rate,
            crit_mult=s.crit_mult,
        )
        for s in classes_specs
    ]

    matrix: Dict[str, Dict[str, float]] = {}
    for _it in range(max_iters):
        sim = CombatParitySimulator(specs, duels_per_pair=duels_per_pair, seed=seed)
        matrix = sim.run()
        if not sim.find_imbalanced(lo, hi):
            return specs, matrix, True
        avgs = [
            sum(matrix[a.name][b.name] for b in specs if b.name != a.name) / max(1, len(specs) - 1)
            for a in specs
        ]
        # Exponentially decaying log-DPS step: closes 10x gaps fast, damps to <0.5% near equilibrium
        lr = 0.65 * (0.84 ** _it)
        for a, avg in zip(specs, avgs):
            err = avg - 0.50
            a.base_dps = max(5.0, a.base_dps * math.exp(-lr * err))

    sim = CombatParitySimulator(specs, duels_per_pair=duels_per_pair, seed=seed)
    matrix = sim.run()
    return specs, matrix, len(sim.find_imbalanced(lo, hi)) == 0


# ══════════════════════════════════════════════════════════════════════════════
# 5. HERMETIC SELF-TEST & DEMO
# ══════════════════════════════════════════════════════════════════════════════

def _self_test() -> bool:
    all_pass = True

    def check(name: str, condition: bool, detail: str = "") -> None:
        nonlocal all_pass
        if not condition:
            print(f"  FAIL: {name}  {detail}", file=sys.stderr)
            all_pass = False
        else:
            print(f"  PASS: {name}")

    # 1. XP Curve
    curve = XPLevelCurve()
    check("XP strictly monotonic", all(curve.xp_for_level(l + 1) > curve.xp_for_level(l) for l in range(1, 60)))
    check("Early levels fast (<1200 XP for L6)", curve.xp_for_level(6) < 1200.0)
    check("Rested bonus 0h == 1.0", abs(curve.rested_xp_bonus(0.0) - 1.0) < 1e-9)
    check("Rested bonus capped at 1.5", abs(curve.rested_xp_bonus(200.0) - 1.5) < 1e-9)
    check("Catch-up below median > 1.0", curve.catch_up_xp_mult(10, 30) > 1.0)
    check("level_from_xp round-trip", all(curve.level_from_xp(curve.xp_for_level(l)) == l for l in (1, 5, 10, 25, 60)))

    # 2. Battle Pass, Cosmetics, Mastery, Streaks
    bp = BattlePass(tiers=50, xp_per_tier=1000.0, premium=True)
    check("BattlePass zero-P2W invariant", bp.combat_power_delta_premium() == 0.0)
    check("cosmetic_power_delta == 0.0", cosmetic_power_delta([{"name": "Wings"}]) == 0.0)
    tracker = DailyStreakTracker(grace_days=1)
    check("Streak day0 == 1", tracker.login(0) == 1)
    check("Streak day1 == 2", tracker.login(1) == 2)
    check("Streak 1-day grace preserves (day3 == 3)", tracker.login(3) == 3)
    check("Streak resets after 2 missed days (day6 == 1)", tracker.login(6) == 1)

    # 3. Live-Ops Specials, Smart Rarity Loot Engine, WSOP Table/Storefront
    cal = LiveOpsCalendar()
    xmas = cal.get_daily_special("2026-12-25")
    check("Holiday festival detected on Dec 25", xmas.holiday_event == "Winter Frost Festival")
    check("Daily specials deterministic", cal.get_daily_special("2026-12-25") == xmas)
    loot = LootRollEngine(soft_pity_start=10, hard_pity_limit=15)
    rolls = [loot.roll(rate_up_tag=xmas.loot_rate_up_tag) for _ in range(30)]
    check("Hard pity guarantees >=1 legendary/mythic in 15 pulls", any(r["rarity"] in ("legendary", "mythic") for r in rolls[:15]))
    check("Duplicate conversion awards crafting dust", loot.crafting_dust > 0)
    check("Table ladder reaches 1000 big blind", TABLE_TIER_LADDER[-1].big_blind == 1000.0)
    check("Storefront closed-loop no cashout", StorefrontCatalog.CASHOUT_ENABLED is False)
    check("Storefront requires confirmation token", StorefrontCatalog.purchase("chips_9999", None)["ok"] is False)
    buy_ok = StorefrontCatalog.purchase("chips_9999", "CONFIRM_USER_123")
    check("Storefront confirmed purchase grants chips & 0 combat power", buy_ok["ok"] and buy_ok["chips_granted"] == 14500 and buy_ok["combat_power_delta"] == 0.0)

    # 4. Elo & Glicko-2
    elo = EloRating(k_factor=32.0)
    na, nb = elo.update(1500.0, 1600.0, 1.0)
    check("Elo sum conserved", abs((na + nb) - 3100.0) < 1e-9)
    g2 = Glicko2Rating(mu=1500.0, rd=350.0, sigma=0.06)
    g2_after = g2.update([(1500.0, 50.0), (1550.0, 60.0), (1480.0, 55.0)], [1.0, 0.5, 1.0])
    check("Glicko-2 RD shrinks after matches", g2_after.rd < g2.rd and g2_after.mu > g2.mu, f"mu={g2_after.mu:.2f}, rd={g2_after.rd:.2f}")
    g2_idle = g2_after.inactivity_rd_increase(4)
    check("Glicko-2 RD increases during inactivity", g2_idle.rd > g2_after.rd)
    mm = Matchmaker(elo)
    check("Matchmaker finds fair pair", mm.acceptable_pair([1200.0, 1510.0, 1500.0, 2100.0]))

    # 5. Gini & 1,000-Bot Economy Auto-Balancer
    check("Gini equal wealth == 0.0", abs(EconomySimulator._gini([100.0] * 100)) < 1e-9)
    check("Gini single whale > 0.95", EconomySimulator._gini([1.0] * 99 + [10000.0]) > 0.95)
    econ_cfg = EconomyConfig(n_bots=1000, days=30, seed=42)
    report = auto_balance_economy(econ_cfg, target_weekly_inflation_pct=1.0, max_iters=15)
    check("1,000-bot Economy auto-balance converges", report.converged and abs(report.final_inflation_pct - 1.0) <= 1.5, f"init={report.initial_inflation_pct:.2f}% final={report.final_inflation_pct:.2f}%")

    # 6. Combat Parity Auto-Balancer
    specs = [
        ClassSpec(name="tank", base_dps=80.0, base_hp=1500.0),
        ClassSpec(name="dps", base_dps=150.0, base_hp=800.0),
        ClassSpec(name="healer", base_dps=60.0, base_hp=1200.0),
        ClassSpec(name="overpowered", base_dps=450.0, base_hp=1800.0),
    ]
    sim_before = CombatParitySimulator(specs, duels_per_pair=150, seed=42)
    m_before = sim_before.run()
    op_wr_before = sum(m_before["overpowered"][s.name] for s in specs if s.name != "overpowered") / 3.0
    check("OP class starts > 0.70 win rate", op_wr_before > 0.70, f"got {op_wr_before:.3f}")
    tuned, _, conv = auto_balance_classes(specs, duels_per_pair=150, seed=42, max_iters=35, lo=0.46, hi=0.54)
    check("Combat parity auto-balance converges into [0.46, 0.54]", conv)
    sim_after = CombatParitySimulator(tuned, duels_per_pair=150, seed=42)
    sim_after.run()
    check("Zero imbalanced classes after tuning", len(sim_after.find_imbalanced(0.46, 0.54)) == 0)

    print("SELF-TEST PASSED (WrongAcc == 0)" if all_pass else "SELF-TEST FAILED")
    return all_pass


def _demo() -> None:
    econ_cfg = EconomyConfig(n_bots=1000, days=30, seed=42)
    econ_rep = auto_balance_economy(econ_cfg, target_weekly_inflation_pct=1.0, max_iters=15)
    specs = [
        ClassSpec(name="warrior", base_dps=100.0, base_hp=1200.0),
        ClassSpec(name="mage", base_dps=140.0, base_hp=800.0),
        ClassSpec(name="rogue", base_dps=120.0, base_hp=900.0),
        ClassSpec(name="overpowered_boss_kit", base_dps=320.0, base_hp=1400.0),
    ]
    tuned, matrix, conv = auto_balance_classes(specs, duels_per_pair=150, seed=42, max_iters=35)
    g2 = Glicko2Rating(mu=1500.0, rd=350.0, sigma=0.06)
    g2_new = g2.update([(1550.0, 50.0), (1450.0, 50.0), (1600.0, 60.0)], [1.0, 0.0, 1.0])
    cal = LiveOpsCalendar()
    special = cal.get_daily_special("2026-12-25")
    loot = LootRollEngine()
    sample_rolls = [loot.roll(rate_up_tag=special.loot_rate_up_tag) for _ in range(30)]
    out = {
        "schema": "axon.omniworld.progression_and_balancer/1",
        "economy_auto_balance": {
            "n_bots": econ_cfg.n_bots,
            "days": econ_cfg.days,
            "initial_inflation_pct": round(econ_rep.initial_inflation_pct, 3),
            "final_inflation_pct": round(econ_rep.final_inflation_pct, 3),
            "tuned_ah_tax_rate": round(econ_rep.tuned_ah_tax_rate, 5),
            "tuned_repair_fee": round(econ_rep.tuned_repair_fee, 3),
            "gini": round(econ_rep.gini, 5),
            "converged": econ_rep.converged,
            "iterations": econ_rep.iterations,
        },
        "combat_parity": {
            "converged": conv,
            "tuned_dps": {s.name: round(s.base_dps, 2) for s in tuned},
            "mean_win_rates": {
                s.name: round(sum(matrix[s.name][o.name] for o in tuned if o.name != s.name) / (len(tuned) - 1), 3)
                for s in tuned
            },
        },
        "glicko2": {
            "initial_rd": g2.rd,
            "updated_mu": round(g2_new.mu, 2),
            "updated_rd": round(g2_new.rd, 2),
            "updated_sigma": round(g2_new.sigma, 5),
        },
        "live_ops": {
            "holiday": special.holiday_event,
            "hot_zone": special.hot_zone_bonus["zone"],
            "deals": len(special.daily_shop_deals),
            "pity_roll_legendary_count": sum(1 for r in sample_rolls if r["rarity"] in ("legendary", "mythic")),
            "duplicate_dust_earned": loot.crafting_dust,
        },
        "wsop_economy": {
            "table_tiers": len(TABLE_TIER_LADDER),
            "max_big_blind": TABLE_TIER_LADDER[-1].big_blind,
            "storefront_skus": len(StorefrontCatalog.SKUS),
            "cashout_enabled": StorefrontCatalog.CASHOUT_ENABLED,
            "l1_free_faucets": len(L1_FREE_FAUCETS),
            "l1_micro_sinks": len(L1_FUN_MICRO_SINKS),
        },
        "safety": {"gpu1_touched": False, "frozen_baselines_touched": False},
    }
    print(json.dumps(out, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description="OmniWorld Progression, Live-Ops & Auto-Balancer")
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--demo", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        sys.exit(0 if _self_test() else 1)
    if args.demo:
        _demo()
        sys.exit(0)
    parser.print_help()


if __name__ == "__main__":
    main()
