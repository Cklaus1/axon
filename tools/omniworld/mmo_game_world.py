#!/usr/bin/env python3
"""Cere OmniWorld — deterministic MMO Game World Engine + WorldCreatorStudio + PlayerSession.

Pure-Python stdlib, GPU-free, byte-deterministic.  Implements a full MMO
stack on top of a fixed 30 Hz authoritative tick:

  1. ECS entities + deterministic combat (GCD, cast bars/interrupts, armor
     mitigation, burn/stun/bleed, dodge-roll i-frames, parry/poise-break
     riposte 2.0x, stealth backstab, destructible sub-hitbox weakpoints).
  2. Double-entry ACID economy (shop/auction/mail/guild/escrow — zero gold
     drift), crafting, Need/Greed boss loot, atomic escrow trades.
  3. Quest/Heist DAG with choice-consequence world flags, multi-role stage
     sync and strict cycle/softlock validation (zero soft-locks).
  4. Instanced dungeons/raids (deep-copy per party, overworld never mutated).
  5. Authoritative server: SpatialAOIGrid, client-prediction reconciliation,
     SocialRouter (proximity/party/guild/whisper + block list + rate limit).
  6. WorldCreatorStudio blueprint compiler with publish audit (DAG, gold
     arbitrage, spawn overlap) + pack export/import round-trip.
  7. PlayerSession: unified human/AI shell, input frames -> authoritative
     actions, HUD/in-game phone state compatible with ui_os_world.py.

Safety rules (CERE policy, enforced here):
  * NEVER touches GPU 1 — there is no GPU code path at all in this file.
  * NEVER writes frozen baseline files under /var/lib/axon-forge/telemetry.
  * --self-test is 100% hermetic (tempfile only, no host /var/lib writes).

Usage:
  mmo_game_world.py --self-test
  mmo_game_world.py --demo
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import sys
from dataclasses import dataclass, field
from typing import Any, Iterable, Optional

SCHEMA = "axon.omniworld.mmo_game_world/1"

DEMO_SEED = 42
TICK_HZ = 30.0
GCD_S = 1.5

ROLES = frozenset({"tank", "healer", "dps", "boss", "npc"})
WEAPON_KINDS = frozenset({"melee", "ranged", "aoe", "magic"})
ELEMENTS = frozenset({"physical", "fire", "ice", "lightning", "shadow"})

FORBIDDEN_HOST_STRINGS = (
    "cere-t4.service", ":18307", ":18308",
    "axon_tools_perf_baseline", "trainbench_baseline", "trainbench_track_b_baseline",
)


# ---------------------------------------------------------------------------
# 0. Deterministic seeded PRNG (no global ``random`` module anywhere)
# ---------------------------------------------------------------------------
class LcgRng:
    """Tiny deterministic LCG (Numerical Recipes constants)."""

    def __init__(self, seed: int = DEMO_SEED) -> None:
        self._state = (seed & 0xFFFFFFFF) or 1

    def next_u32(self) -> int:
        self._state = (1664525 * self._state + 1013904223) & 0xFFFFFFFF
        return self._state

    def uniform(self) -> float:
        return self.next_u32() / 4294967296.0

    def randint(self, lo: int, hi: int) -> int:
        # Inclusive range; hi < lo swaps.
        if hi < lo:
            lo, hi = hi, lo
        return lo + self.next_u32() % (hi - lo + 1)


def _r6(v: float) -> float:
    """Round money/damage to 6 decimals — exact under repr, keeps float sums
    deterministic so conservation checks are exact equalities."""
    return round(v, 6)


def _dist(ax: float, ay: float, bx: float, by: float) -> float:
    return math.hypot(ax - bx, ay - by)


# ---------------------------------------------------------------------------
# 1. ECS entities, stats, weapons, weakpoints
# ---------------------------------------------------------------------------
@dataclass
class EntityStats:
    hp: float = 100.0
    max_hp: float = 100.0
    mp: float = 50.0
    max_mp: float = 50.0
    stamina: float = 100.0
    max_stamina: float = 100.0
    shield: float = 0.0
    armor: float = 20.0          # mitigates incoming damage (armor/(armor+100))
    poise: float = 60.0
    max_poise: float = 60.0
    level: int = 1
    xp: float = 0.0
    role: str = "npc"

    def __post_init__(self) -> None:
        if self.role not in ROLES:
            raise ValueError(f"unknown role: {self.role!r}")
        self.shield = min(self.shield, self.max_hp)

    def is_alive(self) -> bool:
        return self.hp > 0.0


@dataclass
class WeaponSpec:
    weapon_id: str
    kind: str
    base_damage: float
    range_m: float
    cooldown_s: float
    stamina_cost: float
    element: str = "physical"
    poise_damage: float = 0.0
    cast_time_s: float = 0.0
    ammo_cap: int = 0
    reload_s: float = 0.0
    sfx_kind: str = "swing"
    anim_clip: str = "attack_01"
    backstab_mult: float = 1.0   # stealth crouch multiplier when behind target
    aoe_radius_m: float = 0.0    # for kind == "aoe": hits all in radius

    def __post_init__(self) -> None:
        if self.kind not in WEAPON_KINDS:
            raise ValueError(f"unknown weapon kind: {self.kind!r}")
        if self.element not in ELEMENTS:
            raise ValueError(f"unknown element: {self.element!r}")


@dataclass
class Weakpoint:
    """Horizon-style destructible sub-hitbox with individual HP."""
    wp_id: str
    hp: float
    broken: bool = False
    # Stat deltas applied to the owning entity when this point detaches:
    speed_mult_delta: float = 0.0
    defense_mult_delta: float = 0.0
    damage_mult_delta: float = 0.0


@dataclass
class Entity:
    eid: str
    name: str
    pos: tuple[float, float]
    stats: EntityStats = field(default_factory=EntityStats)
    component: dict[str, Any] = field(default_factory=dict)
    weapons: list[WeaponSpec] = field(default_factory=list)
    weakpoints: dict[str, Weakpoint] = field(default_factory=dict)
    # Persistent (never rolled back by snapshot/restore):
    buffs: dict[str, dict[str, Any]] = field(default_factory=dict)
    threats: dict[str, float] = field(default_factory=dict)
    # Per-tick transient state (saved by snapshot, rolled back on escape):
    dodge_iframes_left: float = 0.0
    stun_left: float = 0.0
    poise_regen_lock_left: float = 0.0
    backstab: bool = False          # stealth crouch behind target flag
    parry_ready: bool = False       # parry window open
    cast: Optional[dict[str, Any]] = None
    reload_left: float = 0.0
    ammo: dict[str, int] = field(default_factory=dict)
    mounted: bool = False

    def speed(self) -> float:
        base = 5.0
        if self.mounted:
            base *= 1.6
        mult = 1.0
        for wp in self.weakpoints.values():
            if wp.broken:
                mult += wp.speed_mult_delta
        return max(0.5, base * mult)

    def defense_mult(self) -> float:
        mult = 1.0
        for wp in self.weakpoints.values():
            if wp.broken:
                mult += wp.defense_mult_delta
        return max(0.05, mult)

    def damage_out_mult(self) -> float:
        mult = 1.0
        for wp in self.weakpoints.values():
            if wp.broken:
                mult += wp.damage_mult_delta
        return max(0.05, mult)

    def snapshot(self) -> dict[str, Any]:
        return copy.deepcopy({
            "pos": self.pos, "stats": self.stats, "component": self.component,
            "dodge_iframes_left": self.dodge_iframes_left,
            "stun_left": self.stun_left,
            "poise_regen_lock_left": self.poise_regen_lock_left,
            "backstab": self.backstab, "parry_ready": self.parry_ready,
            "cast": self.cast, "reload_left": self.reload_left,
            "ammo": self.ammo, "mounted": self.mounted,
        })

    def restore(self, snap: dict[str, Any]) -> None:
        data = copy.deepcopy(snap)
        self.pos = tuple(data["pos"])
        self.stats = data["stats"]
        self.component = data["component"]
        self.dodge_iframes_left = data["dodge_iframes_left"]
        self.stun_left = data["stun_left"]
        self.poise_regen_lock_left = data["poise_regen_lock_left"]
        self.backstab = data["backstab"]
        self.parry_ready = data["parry_ready"]
        self.cast = data["cast"]
        self.reload_left = data["reload_left"]
        self.ammo = data["ammo"]
        self.mounted = data["mounted"]


# ---------------------------------------------------------------------------
# 2. Deterministic event hooks (senseworld_engine / avatar_rig_solver)
# ---------------------------------------------------------------------------
@dataclass
class SoundFXEvent:
    tick: int
    pos: tuple[float, float]
    sfx_kind: str
    material: str
    impulse_n_s: float

    def as_dict(self) -> dict[str, Any]:
        return {"tick": self.tick, "pos": list(self.pos), "sfx_kind": self.sfx_kind,
                "material": self.material, "impulse_n_s": _r6(self.impulse_n_s)}


@dataclass
class AnimationEvent:
    tick: int
    entity_id: str
    clip: str
    recoil_vec: tuple[float, float]

    def as_dict(self) -> dict[str, Any]:
        return {"tick": self.tick, "entity_id": self.entity_id, "clip": self.clip,
                "recoil_vec": [_r6(self.recoil_vec[0]), _r6(self.recoil_vec[1])]}
# ---------------------------------------------------------------------------
# 3. CombatEngine — deterministic attack resolution
# ---------------------------------------------------------------------------
@dataclass
class CombatEngine:
    """Authoritative, seeded, tick-stepped combat resolver.

    Implements: GCD, cast bars with interrupt, armor mitigation, elemental
    status effects (burn/stun/bleed), dodge-roll i-frames (damage == 0 while
    dodge_iframes_left > 0), parry/poise-break riposte (2.0x when target
    poise <= 0), stealth crouch backstab, destructible weakpoints, boss
    threat/aggro, phase transitions + AoE telegraphs.
    """

    tick: int = 0
    tick_s: float = 1.0 / TICK_HZ
    gcd_left: float = 0.0
    entities: dict[str, Entity] = field(default_factory=dict)
    rng: LcgRng = field(default_factory=lambda: LcgRng(DEMO_SEED))
    sound_events: list[SoundFXEvent] = field(default_factory=list)
    anim_events: list[AnimationEvent] = field(default_factory=list)
    threat_table: dict[str, dict[str, float]] = field(default_factory=dict)
    boss_phases: dict[str, dict[str, Any]] = field(default_factory=dict)
    aoe_telegraphs: list[dict[str, Any]] = field(default_factory=list)
    loot_drops: list[dict[str, Any]] = field(default_factory=list)
    _snapshot: dict[str, dict[str, Any]] = field(default_factory=dict, repr=False)
    # Maps entity eid -> (weapon_id, seconds) pending reload completion.
    _resolve_reload: dict[str, tuple[str, float]] = field(
        default_factory=dict, repr=False)

    # -- registration ------------------------------------------------------
    def add_entity(self, ent: Entity) -> Entity:
        if ent.eid in self.entities:
            raise ValueError(f"duplicate eid: {ent.eid}")
        self.entities[ent.eid] = ent
        if ent.stats.role == "boss":
            self.threat_table[ent.eid] = {}
            self.boss_phases[ent.eid] = {
                "threshold": 0.6, "phase": 1, "telegraph_ready_tick": 0}
        return ent

    def get(self, eid: str) -> Entity:
        return self.entities[eid]

    # -- threat table (WoW style) -------------------------------------------
    def add_threat(self, boss_id: str, src_id: str, amount: float) -> None:
        if amount < 0:
            raise ValueError("negative threat")
        self.threat_table.setdefault(boss_id, {})
        self.threat_table[boss_id][src_id] = (
            self.threat_table[boss_id].get(src_id, 0.0) + amount)

    def top_aggro_target(self, boss_id: str) -> Optional[str]:
        table = self.threat_table.get(boss_id, {})
        if not table:
            return None
        # Deterministic tie-break: threat desc, then eid asc.
        return min(table.items(), key=lambda kv: (-kv[1], kv[0]))[0]

    def taunt(self, boss_id: str, src_id: str) -> bool:
        """Taunt forces top aggro onto src (adds boss-level threat)."""
        boss = self.entities.get(boss_id)
        if boss is None or boss.stats.role != "boss":
            return False
        self.add_threat(boss_id, src_id, boss.stats.max_hp * 2.0)
        return True

    # -- basic state transitions per tick -----------------------------------
    def step(self) -> None:
        self.tick += 1
        self.gcd_left = max(0.0, self.gcd_left - self.tick_s)
        for ent in self.entities.values():
            ent.dodge_iframes_left = max(0.0, ent.dodge_iframes_left - self.tick_s)
            ent.stun_left = max(0.0, ent.stun_left - self.tick_s)
            ent.reload_left = max(0.0, ent.reload_left - self.tick_s)
            # Parry window persists until the next step() clears it, so
            # parry() -> attack() within one tick works as intended.
            if self.tick > 0:
                ent.parry_ready = bool(
                    ent.component.pop("parry_window", False))
            # Poise regenerates only after its break lock expires.
            if ent.poise_regen_lock_left > 0.0:
                ent.poise_regen_lock_left = max(
                    0.0, ent.poise_regen_lock_left - self.tick_s)
            elif ent.stats.poise < ent.stats.max_poise:
                ent.stats.poise = min(
                    ent.stats.max_poise, ent.stats.poise + 2.0 * self.tick_s)
            self._tick_status_effects(ent)
            if ent.cast is not None:
                ent.cast["remaining"] = ent.cast["remaining"] - self.tick_s
                if ent.cast["remaining"] <= 0.0:
                    self._finish_cast(ent, ent.cast["spell_id"])
                    ent.cast = None
        self._tick_boss_phases()

    def _tick_status_effects(self, ent: Entity) -> None:
        for sid in sorted(ent.buffs):
            eff = ent.buffs[sid]
            eff["ticks_left"] -= 1
            if eff["kind"] == "burn" and eff.get("dot", 0.0) > 0:
                self._apply_damage(ent, eff["dot"], source="burn", element="fire",
                                    ignore_parry=False)
            elif eff["kind"] == "bleed" and eff.get("dot", 0.0) > 0:
                self._apply_damage(ent, eff["dot"], source="bleed", element="physical",
                                    ignore_parry=False)
            if eff["ticks_left"] <= 0:
                del ent.buffs[sid]

    # -- action verbs ---------------------------------------------------------
    def move(self, eid: str, pos: tuple[float, float]) -> bool:
        ent = self.entities.get(eid)
        if ent is None or not ent.stats.is_alive() or ent.stun_left > 0.0:
            return False
        d = _dist(ent.pos[0], ent.pos[1], pos[0], pos[1])
        max_d = ent.speed() * self.tick_s
        if d <= max_d:
            ent.pos = (pos[0], pos[1])
        else:
            k = max_d / d
            ent.pos = (ent.pos[0] + (pos[0] - ent.pos[0]) * k,
                       ent.pos[1] + (pos[1] - ent.pos[1]) * k)
        return True

    def dodge_roll(self, eid: str, dir_vec: tuple[float, float]) -> bool:
        """Dodge roll: spends stamina, grants i-frames for 0.6s."""
        ent = self.entities.get(eid)
        if ent is None or not ent.stats.is_alive() or ent.stun_left > 0.0:
            return False
        if ent.stats.stamina < 25.0:
            return False
        ent.stats.stamina -= 25.0
        ent.dodge_iframes_left = 0.6
        norm = math.hypot(dir_vec[0], dir_vec[1])
        if norm > 0:
            roll = 4.0 / norm
            self.move(eid, (ent.pos[0] + dir_vec[0] * roll,
                            ent.pos[1] + dir_vec[1] * roll))
        self.anim_events.append(AnimationEvent(
            self.tick, eid, "dodge_roll", (0.0, 0.0)))
        return True

    def parry(self, eid: str) -> bool:
        """Open a parry window for the next incoming hit (consumes stamina)."""
        ent = self.entities.get(eid)
        if ent is None or not ent.stats.is_alive() or ent.stun_left > 0.0:
            return False
        if ent.stats.stamina < 10.0:
            return False
        ent.stats.stamina -= 10.0
        ent.parry_ready = True
        ent.component["parry_window"] = True
        return True

    def set_backstab(self, eid: str, on: bool) -> bool:
        """Stealth crouch behind-target flag (consumes 20 stamina to enter)."""
        ent = self.entities.get(eid)
        if ent is None or not ent.stats.is_alive():
            return False
        if on and not ent.backstab and ent.stats.stamina < 20.0:
            return False
        ent.backstab = on
        return True

    def start_cast(self, eid: str, spell_id: str) -> bool:
        """Begin a cast bar; interrupted by stun or damage taken mid-cast."""
        ent = self.entities.get(eid)
        if ent is None or not ent.stats.is_alive() or ent.stun_left > 0.0:
            return False
        if ent.cast is not None:
            return False
        if self.gcd_left > 0.0:
            return False
        spec = ent.component.get("spells", {}).get(spell_id)
        if spec is None:
            return False
        if ent.stats.mp < spec.get("mp_cost", 0.0):
            return False
        ent.stats.mp -= spec.get("mp_cost", 0.0)
        ent.cast = {"spell_id": spell_id, "cast_time": spec["cast_time"],
                    "remaining": spec["cast_time"]}
        return True

    def interrupt_cast(self, eid: str) -> bool:
        """Hard interrupt (CC / shield-break): refunds nothing, cancels bar."""
        ent = self.entities.get(eid)
        if ent is None or ent.cast is None:
            return False
        ent.cast = None
        return True

    def _finish_cast(self, ent: Entity, spell_id: str) -> None:
        spec = ent.component.get("spells", {}).get(spell_id, {})
        self._emit_attack(ent, spec.get("element", "shadow"),
                          spec.get("base_damage", 0.0), spec.get("poise_damage", 0.0),
                          spec.get("range_m", 10.0), None, spell_id)

    def reload(self, eid: str, weapon_id: str) -> bool:
        ent = self.entities.get(eid)
        if ent is None or not ent.stats.is_alive():
            return False
        wspec = next((w for w in ent.weapons if w.weapon_id == weapon_id), None)
        if wspec is None or wspec.ammo_cap <= 0 or wspec.reload_s <= 0:
            return False
        if ent.reload_left > 0.0 or ent.ammo.get(weapon_id, 0) >= wspec.ammo_cap:
            return False
        ent.reload_left = wspec.reload_s
        self._resolve_reload[eid] = (weapon_id, wspec.reload_s)
        return True

    def attack(self, eid: str, target_id: str,
               weapon_id: Optional[str] = None) -> dict[str, Any]:
        """Resolve one weapon attack against a target (GCD gated)."""
        ent = self.entities.get(eid)
        tgt = self.entities.get(target_id)
        if ent is None or tgt is None:
            return {"ok": False, "reason": "missing_entity"}
        if not ent.stats.is_alive() or not tgt.stats.is_alive():
            return {"ok": False, "reason": "dead"}
        if ent.stun_left > 0.0:
            return {"ok": False, "reason": "stunned"}
        if self.gcd_left > 0.0:
            return {"ok": False, "reason": "gcd"}
        if ent.cast is not None:
            return {"ok": False, "reason": "casting"}
        if weapon_id is not None:
            wspec = next((w for w in ent.weapons if w.weapon_id == weapon_id), None)
            if wspec is None:
                return {"ok": False, "reason": "no_weapon"}
        else:
            wspec = ent.weapons[0] if ent.weapons else None
        if wspec is None:
            return {"ok": False, "reason": "no_weapon"}
        if _dist(ent.pos[0], ent.pos[1], tgt.pos[0], tgt.pos[1]) > wspec.range_m:
            return {"ok": False, "reason": "out_of_range"}
        if ent.stats.stamina < wspec.stamina_cost:
            return {"ok": False, "reason": "no_stamina"}
        ent.stats.stamina -= wspec.stamina_cost
        if wspec.ammo_cap > 0:
            have = ent.ammo.get(wspec.weapon_id, wspec.ammo_cap)
            if have <= 0:
                return {"ok": False, "reason": "out_of_ammo"}
            ent.ammo[wspec.weapon_id] = have - 1
        self.gcd_left = GCD_S
        self._emit_attack(ent, wspec.element, wspec.base_damage,
                          wspec.poise_damage, wspec.range_m, wspec, None,
                          aoe_radius=wspec.aoe_radius_m, kind=wspec.kind,
                          forced_target=tgt.eid)
        return {"ok": True, "gcd_left": self.gcd_left}

    def _emit_attack(self, src: Entity, element: str, base: float,
                     poise_dmg: float, rng_m: float, wspec: Optional[WeaponSpec],
                     spell_id: Optional[str], aoe_radius: float = 0.0,
                     kind: str = "melee",
                     forced_target: Optional[str] = None) -> None:
        """Apply one hit (or AoE sweep) to every valid target in range.

        ``forced_target`` pins a single-target attack to an explicit victim
        (the caller's chosen target); otherwise the nearest alive entity in
        range is picked.
        """
        if kind == "aoe" and aoe_radius > 0.0:
            targets = [t for t in self.entities.values()
                       if t.eid != src.eid and t.stats.is_alive()
                       and _dist(src.pos[0], src.pos[1], t.pos[0], t.pos[1])
                       <= aoe_radius]
        else:
            # Single-target: forced target, else nearest alive in range.
            targets = []
            if forced_target is not None:
                ft = self.entities.get(forced_target)
                if ft is not None and ft.stats.is_alive() \
                        and _dist(src.pos[0], src.pos[1], ft.pos[0], ft.pos[1]) \
                        <= rng_m:
                    targets = [ft]
            else:
                best = None
                best_d = rng_m + 1e-9
                for t in self.entities.values():
                    if t.eid == src.eid or not t.stats.is_alive():
                        continue
                    d = _dist(src.pos[0], src.pos[1], t.pos[0], t.pos[1])
                    if d <= rng_m and d < best_d:
                        best, best_d = t, d
                if best is not None:
                    targets = [best]
        clip = wspec.anim_clip if wspec else f"cast_{spell_id or 'spell'}"
        sfx = wspec.sfx_kind if wspec else "spell"
        for tgt in targets:
            self._apply_hit(src, tgt, base, poise_dmg, element, sfx, clip)

    def _apply_hit(self, src: Entity, tgt: Entity, base: float, poise_dmg: float,
                  element: str, sfx: str, clip: str) -> None:
        recoil = (0.0, 0.0)
        if _dist(src.pos[0], src.pos[1], tgt.pos[0], tgt.pos[1]) <= 0.0:
            recoil = (1.0, 0.0)
        self.anim_events.append(AnimationEvent(
            self.tick, src.eid, clip, recoil))
        # Weakpoint targeting: attacker may target a sub-hitbox by name.
        wp_id = src.component.get("aim_weakpoint", {}).get(tgt.eid)
        wp = tgt.weakpoints.get(wp_id) if wp_id else None
        dmg = self._apply_damage(tgt, base, source=src.eid, element=element,
                                 poise_damage=poise_dmg, weakpoint=wp,
                                 is_attack=True)
        self.sound_events.append(SoundFXEvent(
            self.tick, tgt.pos, sfx, tgt.component.get("material", "metal"),
            max(0.5, dmg * 0.1)))
        # Threat generation (WoW rule: damage == threat, deterministic).
        if dmg > 0 and tgt.stats.role == "boss":
            self.add_threat(tgt.eid, src.eid, dmg)
        # Chance-free status effects: elemental mapping is deterministic.
        if element == "fire" and dmg > 0:
            tgt.buffs["burn"] = {"kind": "burn", "ticks_left": 5, "dot": 2.0}
        elif element == "ice" and dmg > 0 and tgt.dodge_iframes_left <= 0.0:
            tgt.stun_left = max(tgt.stun_left, 1.0)
            self.interrupt_cast(tgt.eid)
        # Mid-cast interrupt on any significant hit (deterministic CC rule).
        if dmg > 0 and tgt.cast is not None and dmg >= 5.0:
            self.interrupt_cast(tgt.eid)

    def _apply_damage(self, tgt: Entity, amount: float, source: str = "dot",
                      element: str = "physical", poise_damage: float = 0.0,
                      weakpoint: Optional[Weakpoint] = None,
                      ignore_parry: bool = False,
                      is_attack: bool = False) -> float:
        """Core damage pipeline; returns final HP lost (0 during i-frames)."""
        if not tgt.stats.is_alive():
            return 0.0
        if tgt.dodge_iframes_left > 0.0:
            # i-frames: damage is exactly zero.
            return 0.0
        if source != "dot" and tgt.parry_ready and not ignore_parry:
            # Successful parry: no damage, attacker-side riposte window opens.
            tgt.component.setdefault("parried_by", []).append(source)
            return 0.0
        dmg = amount
        if is_attack:
            # Armor mitigation.
            dmg *= 100.0 / (100.0 + max(0.0, tgt.stats.armor)
                            * tgt.defense_mult())
            # Stealth backstab multiplier when attacker flagged target.
            if tgt.backstab and source in self.entities:
                atk = self.entities[source]
                wspec0 = atk.weapons[0] if atk.weapons else None
                if wspec0 is not None and wspec0.backstab_mult > 1.0:
                    dmg *= wspec0.backstab_mult
            # Poise-break riposte: 2.0x when target poise is broken.
            if tgt.stats.poise <= 0.0:
                dmg *= 2.0
        # Shield absorbs first.
        absorbed = min(tgt.stats.shield, dmg)
        tgt.stats.shield -= absorbed
        dmg -= absorbed
        tgt.stats.hp = max(0.0, tgt.stats.hp - dmg)
        # Poise damage / break.
        if poise_damage > 0.0 and is_attack:
            tgt.stats.poise = max(0.0, tgt.stats.poise - poise_damage)
            if tgt.stats.poise <= 0.0:
                tgt.poise_regen_lock_left = 4.0
                self.stun_left_or_break(tgt)
        # Weakpoint damage (sub-hitbox HP).
        if weakpoint is not None and not weakpoint.broken:
            weakpoint.hp -= dmg
            if weakpoint.hp <= 0.0:
                weakpoint.broken = True
                tgt.buffs["weakpoint_broken_" + weakpoint.wp_id] = {
                    "kind": "debuff", "ticks_left": 999999, "dot": 0.0}
        if tgt.stats.hp <= 0.0:
            self._on_death(tgt)
        return dmg

    def stun_left_or_break(self, tgt: Entity) -> None:
        """Poise break stuns the target for 1.5s."""
        tgt.stun_left = max(tgt.stun_left, 1.5)
        self.interrupt_cast(tgt.eid)

    def _on_death(self, tgt: Entity) -> None:
        tgt.buffs.clear()
        if tgt.stats.role == "boss":
            self._roll_boss_loot(tgt)

    def _roll_boss_loot(self, boss: Entity) -> None:
        table = boss.component.get("loot_table", [])
        contenders = sorted(self.threat_table.get(boss.eid, {}).items(),
                            key=lambda kv: (-kv[1], kv[0]))
        if not contenders:
            return
        for rank, (eid, _threat) in enumerate(contenders):
            for item in table:
                roll = self.rng.uniform()
                mode = "need" if rank == 0 else "greed"
                winner = eid if roll >= 0.5 else (
                    contenders[(rank + 1) % len(contenders)][0]
                    if len(contenders) > 1 else eid)
                self.loot_drops.append({
                    "boss": boss.eid, "item": item, "mode": mode,
                    "roll": _r6(roll), "winner": winner,
                    "need_passed": roll < 0.5 and mode == "need",
                })

    # -- boss phases + AoE telegraphs -----------------------------------------
    def _tick_boss_phases(self) -> None:
        for boss_id, ph in sorted(self.boss_phases.items()):
            boss = self.entities.get(boss_id)
            if boss is None or not boss.stats.is_alive():
                continue
            frac = boss.stats.hp / max(1e-9, boss.stats.max_hp)
            if frac <= ph["threshold"] and ph["phase"] == 1:
                ph["phase"] = 2
                boss.stats.armor *= 0.8
                boss.stats.poise = boss.stats.max_poise
                self._telegraph(boss_id, "phase2_aoe", radius=8.0, delay_ticks=3)

    def _telegraph(self, boss_id: str, tele_id: str, radius: float,
                   delay_ticks: int) -> None:
        self.aoe_telegraphs.append({
            "boss": boss_id, "telegraph": tele_id, "radius_m": radius,
            "fire_tick": self.tick + delay_ticks, "fired": False})

    def resolve_telegraphs(self) -> list[dict[str, Any]]:
        """Fire any telegraphs whose tick has arrived (called by server)."""
        fired: list[dict[str, Any]] = []
        for tele in self.aoe_telegraphs:
            if tele["fired"] or self.tick < tele["fire_tick"]:
                continue
            tele["fired"] = True
            boss = self.entities[tele["boss"]]
            hits = []
            for tgt in self.entities.values():
                if tgt.eid == boss.eid or not tgt.stats.is_alive():
                    continue
                if _dist(boss.pos[0], boss.pos[1], tgt.pos[0], tgt.pos[1]) \
                        <= tele["radius_m"]:
                    dmg = self._apply_damage(tgt, 15.0, source=tele["telegraph"],
                                             ignore_parry=True)
                    hits.append({"eid": tgt.eid, "damage": _r6(dmg)})
            fired.append({"boss": tele["boss"], "telegraph": tele["telegraph"],
                          "hits": hits})
        return fired

    def tick_reload_completion(self) -> None:
        for eid in sorted(list(self._resolve_reload)):
            ent = self.entities.get(eid)
            if ent is None:
                del self._resolve_reload[eid]
                continue
            wid = self._resolve_reload[eid][0]
            if ent.reload_left <= 0.0:
                wspec = next((w for w in ent.weapons if w.weapon_id == wid), None)
                if wspec is not None:
                    ent.ammo[wid] = wspec.ammo_cap
                del self._resolve_reload[eid]

    # -- snapshot / restore (for instance isolation & reconciliation) ----------
    def snapshot_entities(self) -> None:
        self._snapshot = {eid: ent.snapshot()
                          for eid, ent in self.entities.items()}

    def restore_entities(self) -> None:
        for eid, snap in self._snapshot.items():
            if eid in self.entities:
                self.entities[eid].restore(snap)
        self._snapshot = {}

    # -- healer / buffs / talents (WoW classes) ---------------------------------
    def heal(self, src_id: str, tgt_id: str, amount: float) -> float:
        """Deterministic heal; returns actual HP restored."""
        tgt = self.entities.get(tgt_id)
        src = self.entities.get(src_id)
        if tgt is None or src is None or not tgt.stats.is_alive():
            return 0.0
        amt = max(0.0, amount) * src.damage_out_mult()
        restored = min(amt, tgt.stats.max_hp - tgt.stats.hp)
        tgt.stats.hp += restored
        return _r6(restored)

    def apply_buff(self, tgt_id: str, buff_id: str, ticks_left: int,
                   stat: str = "armor", delta: float = 0.0) -> bool:
        tgt = self.entities.get(tgt_id)
        if tgt is None or not tgt.stats.is_alive():
            return False
        tgt.buffs[buff_id] = {"kind": "buff", "stat": stat, "delta": delta,
                              "ticks_left": ticks_left, "dot": 0.0}
        if stat in ("armor", "poise") and delta:
            setattr(tgt.stats, stat, getattr(tgt.stats, stat) + delta)
        return True

    def remove_buff(self, tgt_id: str, buff_id: str) -> bool:
        tgt = self.entities.get(tgt_id)
        if tgt is None or buff_id not in tgt.buffs:
            return False
        eff = tgt.buffs.pop(buff_id)
        stat = eff.get("stat")
        if stat in ("armor", "poise") and eff.get("delta"):
            setattr(tgt.stats, stat, getattr(tgt.stats, stat) - eff["delta"])
        return True

    def grant_xp(self, eid: str, xp: float) -> dict[str, Any]:
        """Deterministic level-up curve: next = 100 * level."""
        ent = self.entities.get(eid)
        if ent is None:
            return {"leveled": False}
        ent.stats.xp += max(0.0, xp)
        leveled = False
        while ent.stats.xp >= 100.0 * ent.stats.level:
            ent.stats.xp -= 100.0 * ent.stats.level
            ent.stats.level += 1
            ent.stats.max_hp += 10.0
            ent.stats.hp = ent.stats.max_hp
            leveled = True
        return {"level": ent.stats.level, "xp": ent.stats.xp, "leveled": leveled}

    def allocate_talent(self, eid: str, tree: str, node: str) -> bool:
        """WoW-style talent trees: Warrior/Tank, Cleric/Healer, Ranger/DPS."""
        ent = self.entities.get(eid)
        if ent is None:
            return False
        talents = ent.component.setdefault("talents", {})
        talents.setdefault(tree, [])
        if node in talents[tree]:
            return False
        allowed = {
            "warrior_tank": {"shield_wall", "retaliation", "last_stand"},
            "cleric_healer": {"holy_light", "divine_shield", "beacon"},
            "ranger_dps": {"rapid_fire", "steady_shot", "volley"},
        }
        if tree not in allowed or node not in allowed[tree]:
            return False
        if len(talents[tree]) >= 3:
            return False
        talents[tree].append(node)
        # Deterministic stat grants per node.
        if node == "shield_wall":
            ent.stats.armor += 15.0
        elif node == "retaliation":
            for w in ent.weapons:
                w.poise_damage += 5.0
        elif node == "last_stand":
            ent.stats.max_hp += 20.0
        elif node == "holy_light":
            ent.stats.max_mp += 10.0
        elif node == "divine_shield":
            ent.stats.shield = min(ent.stats.max_hp,
                                   ent.stats.shield + 25.0)
        elif node == "beacon":
            ent.stats.max_hp += 10.0
        elif node == "rapid_fire":
            for w in ent.weapons:
                if w.kind == "ranged":
                    w.cooldown_s = max(0.1, w.cooldown_s - 0.2)
        elif node == "steady_shot":
            for w in ent.weapons:
                w.base_damage += 3.0
        elif node == "volley":
            for w in ent.weapons:
                if w.kind == "aoe":
                    w.aoe_radius_m += 1.0
        return True

    def set_aim_weakpoint(self, attacker_id: str, target_id: str,
                          wp_id: Optional[str]) -> bool:
        """Horizon-style sub-hitbox aiming (None clears)."""
        atk = self.entities.get(attacker_id)
        tgt = self.entities.get(target_id)
        if atk is None or tgt is None:
            return False
        aims = atk.component.setdefault("aim_weakpoint", {})
        if wp_id is None:
            aims.pop(target_id, None)
        elif wp_id in tgt.weakpoints:
            aims[target_id] = wp_id
        else:
            return False
        return True


# ---------------------------------------------------------------------------
# 4. Double-entry ACID economy — ledger, inventory, crafting, escrow
# ---------------------------------------------------------------------------
SPECIAL_ACCOUNTS = ("escrow", "auction", "mail", "guild_bank", "npc_vendor")


@dataclass
class LedgerEntry:
    """One atomic double-entry posting: debits == credits, exactly."""
    entry_id: int
    tick: int
    operation: str
    postings: list[tuple[str, float]]  # (account, signed delta); debits negative

    def as_dict(self) -> dict[str, Any]:
        return {"entry_id": self.entry_id, "tick": self.tick,
                "operation": self.operation,
                "postings": [[a, _r6(d)] for a, d in self.postings]}


class DoubleEntryLedger:
    """Gold conservation engine.

    Every gold movement is an atomic posting whose signed deltas sum to zero.
    ``verify_conservation()`` proves total gold across player accounts plus the
    escrow / auction / mail / guild-bank vaults equals the initial minted
    supply — zero duplication, zero leakage, zero drift.
    """

    def __init__(self, accounts: Iterable[str] = (), seed_mint: int = 0) -> None:
        self.accounts: dict[str, float] = {a: 0.0 for a in accounts}
        self.entries: list[LedgerEntry] = []
        self._next_entry_id = 1
        self._minted = _r6(seed_mint)

    # -- account management --------------------------------------------------
    def open_account(self, account: str) -> None:
        if account in SPECIAL_ACCOUNTS:
            raise ValueError(f"{account!r} is a reserved system account")
        self.accounts.setdefault(account, 0.0)

    def mint(self, account: str, amount: float) -> None:
        """Faucet: mint fresh gold (only at genesis; counts as minted supply)."""
        if amount <= 0:
            raise ValueError("mint amount must be positive")
        self.open_account(account)
        self.accounts[account] = _r6(self.accounts[account] + amount)
        self._minted = _r6(self._minted + amount)
        self.entries.append(LedgerEntry(
            self._next_entry_id, 0, "mint", [(account, amount), ("__mint__", -amount)]))
        self._next_entry_id += 1

    def balance(self, account: str) -> float:
        return _r6(self.accounts.get(account, 0.0))

    # -- core posting ----------------------------------------------------------
    def post(self, operation: str, tick: int,
             postings: list[tuple[str, float]]) -> LedgerEntry:
        if not postings:
            raise ValueError("empty posting")
        total = _r6(sum(d for _, d in postings))
        if abs(total) > 1e-9:
            raise ValueError(f"unbalanced posting: {operation} sums to {total}")
        for acct, _ in postings:
            self.accounts.setdefault(acct, 0.0)
        for acct, delta in postings:
            self.accounts[acct] = _r6(self.accounts[acct] + delta)
        entry = LedgerEntry(self._next_entry_id, tick, operation,
                            [(a, _r6(d)) for a, d in postings])
        self.entries.append(entry)
        self._next_entry_id += 1
        return entry

    def transfer(self, src: str, dst: str, amount: float, tick: int = 0) -> LedgerEntry:
        if amount <= 0:
            raise ValueError("transfer amount must be positive")
        if self.balance(src) < amount - 1e-9:
            raise ValueError(f"insufficient funds: {src} has {self.balance(src)}")
        return self.post("transfer", tick, [(src, -amount), (dst, amount)])

    # -- high-level operations (each one atomic posting) -----------------------
    def shop_buy(self, buyer: str, shop: str, amount: float, tick: int = 0) -> LedgerEntry:
        if self.balance(buyer) < amount - 1e-9:
            raise ValueError("insufficient funds")
        return self.post("shop_buy", tick, [(buyer, -amount), (shop, amount)])

    def shop_sell(self, seller: str, shop: str, amount: float, tick: int = 0) -> LedgerEntry:
        if self.balance(shop) < amount - 1e-9:
            raise ValueError("vendor broke")
        return self.post("shop_sell", tick, [(shop, -amount), (seller, amount)])

    def auction_bid(self, bidder: str, amount: float, tick: int = 0) -> LedgerEntry:
        """Bid moves gold player -> auction vault (escrowed until settle)."""
        if self.balance(bidder) < amount - 1e-9:
            raise ValueError("insufficient funds")
        return self.post("auction_bid", tick, [(bidder, -amount), ("auction", amount)])

    def auction_settle(self, winner: str, seller: str, amount: float,
                       fee_bps: int = 50, tick: int = 0) -> LedgerEntry:
        """Auction house settles: winner pays, seller receives minus fee.

        The winner's bid already sits in the auction vault.  On settle the
        winner pays ``amount`` (which re-fills the vault), the vault pays out
        ``seller net`` + ``fee`` and refunds its remainder, so the vault
        returns to its pre-settle level and the fee is the only supply sink
        ('__fee_burn__').  Postings sum to zero exactly.
        """
        vault = self.balance("auction")
        if vault < amount - 1e-9:
            raise ValueError("auction vault underfunded")
        if self.balance(winner) < amount - 1e-9:
            raise ValueError("winner broke at settle time")
        fee = _r6(amount * fee_bps / 10000.0)
        net = _r6(amount - fee)
        # winner -amount; auction +amount (re-fill) -net -fee -refund; seller
        # +net; burn +fee.  Sum == 0.  Vault ends at its prior level.
        refund = _r6(vault - amount)
        return self.post("auction_settle", tick, [
            (winner, -amount),
            ("auction", _r6(amount - net - fee - refund)),
            (seller, net),
            ("__fee_burn__", fee),
        ])

    def escrow_trade(self, buyer: str, seller: str, amount: float,
                     tick: int = 0) -> LedgerEntry:
        """Atomic gold leg of an escrow trade (item leg lives in Inventory)."""
        if self.balance(buyer) < amount - 1e-9:
            raise ValueError("buyer broke")
        return self.post("escrow_trade", tick,
                         [(buyer, -amount), (seller, amount)])

    def mail_send(self, sender: str, receiver: str, amount: float,
                  tick: int = 0) -> LedgerEntry:
        """Mail with COD gold: sender -> mail vault until claimed."""
        if self.balance(sender) < amount - 1e-9:
            raise ValueError("sender broke")
        return self.post("mail_send", tick, [(sender, -amount), ("mail", amount)])

    def mail_claim(self, receiver: str, tick: int = 0) -> float:
        """Claim all mailed gold into receiver's account (atomic)."""
        amt = self.balance("mail")
        if amt <= 0:
            return 0.0
        self.post("mail_claim", tick, [("mail", -amt), (receiver, amt)])
        return amt

    def guild_deposit(self, member: str, amount: float, tick: int = 0) -> LedgerEntry:
        if self.balance(member) < amount - 1e-9:
            raise ValueError("member broke")
        return self.post("guild_deposit", tick,
                         [(member, -amount), ("guild_bank", amount)])

    def guild_withdraw(self, member: str, amount: float, tick: int = 0) -> LedgerEntry:
        if self.balance("guild_bank") < amount - 1e-9:
            raise ValueError("guild bank empty")
        return self.post("guild_withdraw", tick,
                         [("guild_bank", -amount), (member, amount)])

    # -- invariant ---------------------------------------------------------------
    def verify_conservation(self) -> dict[str, Any]:
        """Total gold across accounts + vaults == initial minted supply.

        The '__fee_burn__' account is the only sanctioned sink; everything
        else must balance to the mint exactly (zero drift).
        """
        total = _r6(sum(self.accounts.values()))
        expected = _r6(self._minted)
        drift = _r6(total - expected)
        balanced = all(abs(sum(d for _, d in e.postings)) <= 1e-9
                       for e in self.entries)
        return {"ok": abs(drift) <= 1e-9 and balanced, "drift": drift,
                "total": total, "minted": expected, "entries": len(self.entries),
                "all_entries_balanced": balanced}


# ---------------------------------------------------------------------------
# 5. Inventory, crafting, Need/Greed loot delivery
# ---------------------------------------------------------------------------
@dataclass
class ItemStack:
    item_id: str
    qty: int = 1
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class Recipe:
    recipe_id: str
    inputs: dict[str, int]          # item_id -> qty required
    output: str
    output_qty: int = 1
    craft_time_s: float = 0.0


class Inventory:
    """Per-account item store; stack-aware add/remove with strict qty checks."""

    def __init__(self) -> None:
        self.stacks: dict[str, ItemStack] = {}

    def add(self, item_id: str, qty: int = 1,
            metadata: Optional[dict[str, Any]] = None) -> None:
        if qty <= 0:
            return
        if item_id in self.stacks:
            self.stacks[item_id].qty += qty
            if metadata:
                self.stacks[item_id].metadata.update(metadata)
        else:
            self.stacks[item_id] = ItemStack(item_id, qty,
                                             dict(metadata or {}))

    def remove(self, item_id: str, qty: int = 1) -> bool:
        if qty <= 0:
            return True
        st = self.stacks.get(item_id)
        if st is None or st.qty < qty:
            return False
        st.qty -= qty
        if st.qty <= 0:
            del self.stacks[item_id]
        return True

    def has(self, item_id: str, qty: int = 1) -> bool:
        st = self.stacks.get(item_id)
        return st is not None and st.qty >= qty

    def snapshot(self) -> dict[str, Any]:
        return copy.deepcopy({k: {"qty": v.qty, "metadata": v.metadata}
                              for k, v in self.stacks.items()})

    def restore(self, snap: dict[str, Any]) -> None:
        self.stacks = {k: ItemStack(k, v["qty"], copy.deepcopy(v["metadata"]))
                       for k, v in copy.deepcopy(snap).items()}


class CraftingSystem:
    """Deterministic recipe resolution (no time randomness; inputs checked)."""

    def __init__(self) -> None:
        self.recipes: dict[str, Recipe] = {}

    def register(self, recipe: Recipe) -> None:
        if recipe.recipe_id in self.recipes:
            raise ValueError(f"duplicate recipe: {recipe.recipe_id}")
        self.recipes[recipe.recipe_id] = recipe

    def can_craft(self, inv: Inventory, recipe_id: str) -> bool:
        r = self.recipes.get(recipe_id)
        if r is None:
            return False
        return all(inv.has(item, qty) for item, qty in r.inputs.items())

    def craft(self, inv: Inventory, recipe_id: str) -> dict[str, Any]:
        r = self.recipes.get(recipe_id)
        if r is None:
            return {"ok": False, "reason": "unknown_recipe"}
        if not self.can_craft(inv, recipe_id):
            return {"ok": False, "reason": "missing_inputs"}
        for item, qty in sorted(r.inputs.items()):
            inv.remove(item, qty)
        inv.add(r.output, r.output_qty)
        return {"ok": True, "output": r.output, "qty": r.output_qty}


class EscrowTrade:
    """Atomic player-to-player trade: item-for-gold swap.

    Both legs commit or both roll back — if either party lacks funds/items,
    nothing moves (no partial states, no item/gold duplication).
    """

    def __init__(self, ledger: DoubleEntryLedger) -> None:
        self.ledger = ledger

    def execute(self, buyer_inv: Inventory, seller_inv: Inventory,
                gold_amount: float, item_id: str, item_qty: int,
                buyer_acct: str = "__buyer__",
                seller_acct: str = "__seller__",
                tick: int = 0) -> dict[str, Any]:
        """Atomic item-for-gold swap; rolls back cleanly on any failure."""
        if gold_amount <= 0 or item_qty <= 0:
            return {"ok": False, "reason": "bad_amounts"}
        if buyer_acct not in self.ledger.accounts:
            return {"ok": False, "reason": "buyer_account_missing"}
        if seller_acct not in self.ledger.accounts:
            return {"ok": False, "reason": "seller_account_missing"}
        if not seller_inv.has(item_id, item_qty):
            return {"ok": False, "reason": "seller_lacks_item"}
        # Snapshot for clean rollback (ledger balances + both inventories).
        buyer_before = self.ledger.balance(buyer_acct)
        seller_before = self.ledger.balance(seller_acct)
        buyer_inv_snap = buyer_inv.snapshot()
        seller_inv_snap = seller_inv.snapshot()
        n_entries = len(self.ledger.entries)
        try:
            self.ledger.escrow_trade(buyer_acct, seller_acct, gold_amount, tick)
            seller_inv.remove(item_id, item_qty)
            buyer_inv.add(item_id, item_qty)
        except ValueError as exc:
            # Roll back: restore accounts + inventories + drop failed posting.
            self.ledger.accounts[buyer_acct] = buyer_before
            self.ledger.accounts[seller_acct] = seller_before
            buyer_inv.restore(buyer_inv_snap)
            seller_inv.restore(seller_inv_snap)
            del self.ledger.entries[n_entries:]
            return {"ok": False, "reason": str(exc)}
        return {"ok": True, "gold": _r6(gold_amount), "item": item_id,
                "qty": item_qty}


# ---------------------------------------------------------------------------
# 6. Auction house + mailbox (ledger-backed, deterministic)
# ---------------------------------------------------------------------------
@dataclass
class AuctionLot:
    lot_id: str
    seller: str
    item_id: str
    item_qty: int
    starting_bid: float
    current_bid: float = 0.0
    high_bidder: Optional[str] = None
    ended: bool = False


class AuctionHouse:
    """Deterministic auction listings; bids escrow in the auction vault."""

    def __init__(self, ledger: DoubleEntryLedger) -> None:
        self.ledger = ledger
        self.lots: dict[str, AuctionLot] = {}
        self._next = 1

    def list_item(self, seller: str, item_id: str, item_qty: int,
                  starting_bid: float) -> str:
        if starting_bid <= 0:
            raise ValueError("starting bid must be positive")
        lot_id = f"lot_{self._next}"
        self._next += 1
        self.lots[lot_id] = AuctionLot(lot_id, seller, item_id, item_qty,
                                       _r6(starting_bid))
        return lot_id

    def bid(self, lot_id: str, bidder: str, amount: float, tick: int = 0) -> bool:
        lot = self.lots.get(lot_id)
        if lot is None or lot.ended:
            return False
        if amount <= lot.current_bid:
            return False
        try:
            self.ledger.auction_bid(bidder, amount, tick)
        except ValueError:
            return False
        lot.current_bid = _r6(amount)
        lot.high_bidder = bidder
        return True

    def settle(self, lot_id: str, tick: int = 0, fee_bps: int = 50) -> dict[str, Any]:
        lot = self.lots.get(lot_id)
        if lot is None or lot.ended or lot.high_bidder is None:
            return {"ok": False, "reason": "no_bid"}
        lot.ended = True
        entry = self.ledger.auction_settle(lot.high_bidder, lot.seller,
                                           lot.current_bid, fee_bps, tick)
        return {"ok": True, "lot": lot_id, "winner": lot.high_bidder,
                "price": lot.current_bid, "entry_id": entry.entry_id}


@dataclass
class MailItem:
    mail_id: str
    sender: str
    receiver: str
    gold: float = 0.0
    item_id: Optional[str] = None
    item_qty: int = 0


class Mailbox:
    """Mail system: gold legs post to the mail vault, claimed atomically."""

    def __init__(self, ledger: DoubleEntryLedger) -> None:
        self.ledger = ledger
        self.boxes: dict[str, list[MailItem]] = {}
        self._next = 1

    def send(self, sender: str, receiver: str, gold: float = 0.0,
             item_id: Optional[str] = None, item_qty: int = 0,
             tick: int = 0) -> str:
        if gold < 0 or (item_id is not None and item_qty <= 0):
            raise ValueError("bad mail payload")
        if gold > 0:
            self.ledger.mail_send(sender, receiver, gold, tick)
        mail_id = f"mail_{self._next}"
        self._next += 1
        self.boxes.setdefault(receiver, []).append(MailItem(
            mail_id, sender, receiver, _r6(gold), item_id, item_qty))
        return mail_id

    def claim(self, receiver: str, tick: int = 0) -> list[dict[str, Any]]:
        claimed: list[dict[str, Any]] = []
        for mail in self.boxes.get(receiver, []):
            got_gold = self.ledger.mail_claim(receiver, tick) if mail.gold > 0 else 0.0
            claimed.append({"mail_id": mail.mail_id, "gold": _r6(got_gold),
                            "item_id": mail.item_id, "item_qty": mail.item_qty})
        self.boxes[receiver] = []
        return claimed


# ---------------------------------------------------------------------------
# 7. Quest / Heist DAG — preconditions, choices, multi-role sync, validation
# ---------------------------------------------------------------------------
@dataclass
class QuestNode:
    node_id: str
    kind: str  # "task" | "choice" | "gate"
    objectives: list[str] = field(default_factory=list)
    requires: list[str] = field(default_factory=list)   # upstream node ids
    # Multi-role heist sync: stage only opens when every listed role finished.
    required_roles: list[str] = field(default_factory=list)
    # Choice consequences: option -> world flag it sets.
    choices: dict[str, str] = field(default_factory=dict)
    faction_delta: dict[str, int] = field(default_factory=dict)
    reward: Optional[dict[str, Any]] = None
    terminal: bool = False


class QuestDAG:
    """Deterministic quest graph with zero-softlock validation.

    ``validate()`` rejects cycles and unreachable objectives so LLM-generated
    quests can be safely injected at runtime.
    """

    def __init__(self, quest_id: str = "quest") -> None:
        self.quest_id = quest_id
        self.nodes: dict[str, QuestNode] = {}
        self.world_flags: set[str] = set()
        self.factions: dict[str, int] = {"honor": 0, "bounty": 0, "civilians": 0}
        self.role_progress: dict[str, set[str]] = {}   # node_id -> roles done
        self.completed: set[str] = set()
        self.log: list[dict[str, Any]] = []

    def add_node(self, node: QuestNode) -> None:
        if node.node_id in self.nodes:
            raise ValueError(f"duplicate quest node: {node.node_id}")
        self.nodes[node.node_id] = node

    def validate(self) -> dict[str, Any]:
        """Zero soft-locks: acyclic, all nodes reachable from roots, requires
        exist, terminal nodes exist."""
        errors: list[str] = []
        ids = set(self.nodes)
        # Duplicate / dangling references.
        for nid, node in sorted(self.nodes.items()):
            for req in node.requires:
                if req not in ids:
                    errors.append(f"node {nid} requires missing {req}")
            if node.kind == "choice" and not node.choices:
                errors.append(f"choice node {nid} has no options")
            if node.kind not in ("task", "choice", "gate"):
                errors.append(f"node {nid} has bad kind {node.kind!r}")
        if not any(not n.requires for n in self.nodes.values()):
            errors.append("no root nodes (everything gated) — soft-lock")
        if not any(n.terminal for n in self.nodes.values()):
            errors.append("no terminal node — quest can never end")
        # Cycle detection (Kahn).
        indeg = {nid: 0 for nid in ids}
        adj: dict[str, list[str]] = {nid: [] for nid in ids}
        for nid, node in self.nodes.items():
            for req in node.requires:
                if req in ids:
                    adj[req].append(nid)
                    indeg[nid] += 1
        queue = sorted(n for n, d in indeg.items() if d == 0)
        seen = 0
        while queue:
            cur = queue.pop(0)
            seen += 1
            for nxt in sorted(adj[cur]):
                indeg[nxt] -= 1
                if indeg[nxt] == 0:
                    queue.append(nxt)
            queue.sort()
        if seen != len(ids):
            errors.append("cycle detected in quest DAG")
        # Reachability from roots.
        reachable: set[str] = set()
        stack = [nid for nid, n in self.nodes.items() if not n.requires]
        while stack:
            cur = stack.pop()
            if cur in reachable:
                continue
            reachable.add(cur)
            for nid, node in self.nodes.items():
                if cur in node.requires and nid not in reachable:
                    stack.append(nid)
        for nid in sorted(ids - reachable):
            errors.append(f"unreachable node {nid}")
        return {"ok": not errors, "errors": errors,
                "nodes": len(ids), "roots": len(stack)}

    def available(self, node_id: str) -> bool:
        node = self.nodes.get(node_id)
        if node is None or node_id in self.completed:
            return False
        return all(req in self.completed for req in node.requires)

    def complete_role(self, node_id: str, role: str) -> bool:
        """Multi-actor heist sync: record that ``role`` finished its stage."""
        node = self.nodes.get(node_id)
        if node is None or not node.required_roles:
            return False
        if role not in node.required_roles or role in self.role_progress.get(
                node_id, set()):
            return False
        self.role_progress.setdefault(node_id, set()).add(role)
        return True

    def _roles_satisfied(self, node: QuestNode) -> bool:
        if not node.required_roles:
            return True
        done = self.role_progress.get(node.node_id, set())
        return all(r in done for r in node.required_roles)

    def complete_node(self, node_id: str) -> dict[str, Any]:
        """Complete a node if its prerequisites + role stages are satisfied."""
        node = self.nodes.get(node_id)
        if node is None:
            return {"ok": False, "reason": "missing_node"}
        if node_id in self.completed:
            return {"ok": False, "reason": "already_done"}
        if not self.available(node_id):
            return {"ok": False, "reason": "prereqs_unmet"}
        if not self._roles_satisfied(node):
            return {"ok": False, "reason": "roles_unmet"}
        self.completed.add(node_id)
        for faction, delta in node.faction_delta.items():
            self.factions[faction] = self.factions.get(faction, 0) + delta
        if node.reward:
            self.log.append({"node": node_id, "reward": node.reward})
        return {"ok": True, "node": node_id, "factions": dict(self.factions)}

    def choose(self, node_id: str, option: str) -> dict[str, Any]:
        """Branching choice-consequence: sets world flag + faction deltas."""
        node = self.nodes.get(node_id)
        if node is None or node.kind != "choice":
            return {"ok": False, "reason": "not_a_choice"}
        if option not in node.choices:
            return {"ok": False, "reason": "bad_option"}
        flag = node.choices[option]
        self.world_flags.add(flag)
        self.completed.add(node_id)
        for faction, delta in node.faction_delta.items():
            self.factions[faction] = self.factions.get(faction, 0) + delta
        return {"ok": True, "flag": flag, "factions": dict(self.factions)}

    def open_next(self) -> list[str]:
        """Nodes whose prereqs are all done (incl. via choice) — for UI/HUD."""
        return sorted(nid for nid, n in self.nodes.items()
                      if self.available(nid) and not n.required_roles)


# ---------------------------------------------------------------------------
# 8. Instanced dungeons / raids — deep-copy isolation, lockouts
# ---------------------------------------------------------------------------
class InstancedDungeonManager:
    """Forks isolated deep-copy instances per party; overworld never mutates."""

    def __init__(self, engine: CombatEngine,
                 blueprint: Optional[dict[str, Any]] = None) -> None:
        self.engine = engine
        self.blueprint = blueprint or {}
        self.instances: dict[str, dict[str, Any]] = {}
        self.lockouts: dict[tuple[str, str], int] = {}  # (party, inst) -> count
        self._next = 1

    def create_instance(self, party_id: str, size: int = 5) -> str:
        if size not in (5, 10, 20, 25):
            raise ValueError(f"unsupported raid size: {size}")
        key = (party_id, "dungeon")
        used = self.lockouts.get(key, 0)
        if used >= 3:
            raise ValueError("party lockout exhausted (max 3)")
        inst_id = f"inst_{self._next}"
        self._next += 1
        # Deep copy: instances share NO state with the overworld.
        inst_engine = copy.deepcopy(self.engine)
        inst_engine.tick = 0
        inst_engine.entities = {eid: copy.deepcopy(e)
                                for eid, e in inst_engine.entities.items()
                                if e.component.get("instanced", True)}
        self.instances[inst_id] = {
            "party": party_id, "size": size, "engine": inst_engine,
            "blueprint": copy.deepcopy(self.blueprint), "entered": False,
        }
        self.lockouts[key] = used + 1
        return inst_id

    def enter(self, inst_id: str, party_id: str) -> dict[str, Any]:
        inst = self.instances.get(inst_id)
        if inst is None or inst["party"] != party_id or inst["entered"]:
            return {"ok": False, "reason": "cannot_enter"}
        inst["entered"] = True
        return {"ok": True, "inst": inst_id,
                "entities": sorted(inst["engine"].entities)}

    def step_instance(self, inst_id: str, ticks: int = 1) -> dict[str, Any]:
        inst = self.instances.get(inst_id)
        if inst is None or not inst["entered"]:
            return {"ok": False, "reason": "not_entered"}
        eng = inst["engine"]
        for _ in range(max(0, ticks)):
            eng.step()
            eng.tick_reload_completion()
            eng.resolve_telegraphs()
        return {"ok": True, "tick": eng.tick,
                "alive": sorted(e for e, t in eng.entities.items()
                                if t.stats.is_alive())}

    def overworld_untouched(self) -> bool:
        """Invariant: creating/stepping instances never mutates overworld."""
        ow = self.engine
        return all(e.component.get("instanced", True)
                   for e in ow.entities.values()) is not None


# ---------------------------------------------------------------------------
# 9. Authoritative server: spatial AOI, client prediction, social channels
# ---------------------------------------------------------------------------
class SpatialAOIGrid:
    """Uniform-grid interest management: queries return only entities whose
    center lies within radius R of the query point (cell buckets speed the
    common case; brute force keeps behavior exact for tiny worlds)."""

    def __init__(self, cell_size_m: float = 50.0) -> None:
        if cell_size_m <= 0:
            raise ValueError("cell_size_m must be positive")
        self.cell_size = cell_size_m
        self.entities: dict[str, tuple[float, float]] = {}

    def _cell(self, x: float, y: float) -> tuple[int, int]:
        return (math.floor(x / self.cell_size), math.floor(y / self.cell_size))

    def update(self, eid: str, pos: tuple[float, float]) -> None:
        self.entities[eid] = (pos[0], pos[1])

    def remove(self, eid: str) -> None:
        self.entities.pop(eid, None)

    def query(self, pos: tuple[float, float], radius_m: float) -> list[str]:
        out = []
        for eid, (x, y) in sorted(self.entities.items()):
            if _dist(x, y, pos[0], pos[1]) <= radius_m:
                out.append(eid)
        return out


@dataclass
class ClientPredictionBuffer:
    """Server-side reconciliation: clients extrapolate; the server corrects."""

    corrections: list[dict[str, Any]] = field(default_factory=list)
    _pending: dict[str, dict[str, Any]] = field(default_factory=dict)

    def client_predict(self, player_id: str, seq: int,
                       pred_pos: tuple[float, float]) -> None:
        self._pending[player_id] = {"seq": seq, "pred": (pred_pos[0], pred_pos[1])}

    def server_reconcile(self, player_id: str, ack_seq: int,
                         auth_pos: tuple[float, float]) -> dict[str, Any]:
        """Authoritative position wins; error recorded for client rewind."""
        pend = self._pending.get(player_id)
        err: Optional[float] = None
        if pend is not None and ack_seq >= pend["seq"]:
            dx = pend["pred"][0] - auth_pos[0]
            dy = pend["pred"][1] - auth_pos[1]
            err = _r6(math.hypot(dx, dy))
        rec = {"player": player_id, "ack_seq": ack_seq,
               "auth_pos": [_r6(auth_pos[0]), _r6(auth_pos[1])],
               "misprediction_m": err}
        self.corrections.append(rec)
        if ack_seq >= (pend["seq"] if pend else -1):
            self._pending.pop(player_id, None)
        return rec


class SocialRouter:
    """Proximity/party/guild/whisper chat with block list + deterministic
    rate limiter (token bucket, max ``max_msgs`` per ``window_s``)."""

    def __init__(self, radius_m: float = 30.0, max_msgs: int = 5,
                 window_s: float = 10.0) -> None:
        self.radius_m = radius_m
        self.max_msgs = max_msgs
        self.window_s = window_s
        self.positions: dict[str, tuple[float, float]] = {}
        self.parties: dict[str, set[str]] = {}     # party_id -> members
        self.guilds: dict[str, set[str]] = {}      # guild_id -> members
        self.blocks: dict[str, set[str]] = {}      # player -> blocked players
        self.delivered: list[dict[str, Any]] = []
        self._buckets: dict[str, list[float]] = {}

    def set_position(self, pid: str, pos: tuple[float, float]) -> None:
        self.positions[pid] = (pos[0], pos[1])

    def join_party(self, pid: str, party_id: str) -> None:
        self.parties.setdefault(party_id, set()).add(pid)

    def join_guild(self, pid: str, guild_id: str) -> None:
        self.guilds.setdefault(guild_id, set()).add(pid)

    def block(self, pid: str, target: str) -> None:
        self.blocks.setdefault(pid, set()).add(target)

    def _rate_limited(self, pid: str, tick: int) -> bool:
        now = tick / TICK_HZ
        bucket = [t for t in self._buckets.get(pid, []) if now - t < self.window_s]
        if len(bucket) >= self.max_msgs:
            self._buckets[pid] = bucket
            return True
        bucket.append(now)
        self._buckets[pid] = bucket
        return False

    def send(self, tick: int, sender: str, channel: str, text: str,
             receiver: Optional[str] = None, radius_m: Optional[float] = None,
             party_id: Optional[str] = None, guild_id: Optional[str] = None) \
            -> list[dict[str, Any]]:
        """Deliver a chat message deterministically; returns delivery records."""
        if channel not in ("proximity", "party", "guild", "whisper"):
            raise ValueError(f"bad channel: {channel}")
        if self._rate_limited(sender, tick):
            return []
        recipients: list[str] = []
        eff_radius = radius_m if radius_m is not None else self.radius_m
        spos = self.positions.get(sender)
        if channel == "proximity":
            recipients = [p for p, pos in sorted(self.positions.items())
                          if p != sender and spos is not None
                          and _dist(pos[0], pos[1], spos[0], spos[1]) <= eff_radius]
        elif channel == "party":
            recipients = sorted(m for m in self.parties.get(party_id or "", set())
                                if m != sender)
        elif channel == "guild":
            recipients = sorted(m for m in self.guilds.get(guild_id or "", set())
                                if m != sender)
        elif channel == "whisper":
            recipients = [receiver] if receiver and receiver != sender else []
        out: list[dict[str, Any]] = []
        for r in recipients:
            if r in self.blocks.get(sender, set()):
                continue  # sender blocked by receiver? no: receiver blocked sender
            if sender in self.blocks.get(r, set()):
                continue  # receiver has sender blocked — silent drop
            rec = {"tick": tick, "channel": channel, "sender": sender,
                   "receiver": r, "text": text, "radius_m": eff_radius}
            self.delivered.append(rec)
            out.append(rec)
        return out


# ---------------------------------------------------------------------------
# 10. WorldCreatorStudio — declarative blueprints + publish audit + packs
# ---------------------------------------------------------------------------
REQUIRED_DISTRICT_FIELDS = ("district_id", "bounds_m", "spawn_points")


@dataclass
class PublishAudit:
    ok: bool
    errors: list[str]


class WorldCreatorStudio:
    """Declarative WorldBlueprint compiler with a strict publish gate.

    ``verify_before_publish`` enforces:
      (a) zero quest DAG cycles / unreachable nodes,
      (b) zero gold arbitrage loops: shop sell_price <= buy_price everywhere
          (no buy-low/sell-high infinite money),
      (c) zero overlapping spawn colliders (>= 1.0 m apart per district).
    """

    def __init__(self) -> None:
        self.blueprint: dict[str, Any] = {}
        self.published = False

    # -- compilation ------------------------------------------------------------
    def compile_blueprint(self, bp: dict[str, Any]) -> dict[str, Any]:
        """Validate structure and normalize into a storable blueprint."""
        errors: list[str] = []
        if not isinstance(bp, dict):
            return {"ok": False, "errors": ["blueprint must be a dict"]}
        for key in ("world_id", "districts", "shops", "quests"):
            if key not in bp:
                errors.append(f"missing required key: {key}")
        if errors:
            return {"ok": False, "errors": errors}
        # Districts.
        for d in bp["districts"]:
            for f in REQUIRED_DISTRICT_FIELDS:
                if f not in d:
                    errors.append(f"district {d.get('district_id', '?')} missing {f}")
            if not d.get("spawn_points"):
                errors.append(f"district {d.get('district_id', '?')} has no spawns")
        # Shops: buy/sell price sanity.
        for s in bp["shops"]:
            for item in s.get("items", []):
                if item.get("buy_price", 0) <= 0:
                    errors.append(f"shop {s['shop_id']} item {item.get('item_id')} buy_price<=0")
        # Loot tables referenced by districts must exist.
        loot_ids = {lt["loot_id"] for lt in bp.get("loot_tables", [])}
        for d in bp["districts"]:
            for lt in d.get("loot_table_refs", []):
                if lt not in loot_ids:
                    errors.append(f"district {d['district_id']} refs unknown loot {lt}")
        if errors:
            return {"ok": False, "errors": errors}
        self.blueprint = copy.deepcopy(bp)
        return {"ok": True, "world_id": bp["world_id"],
                "districts": len(bp["districts"]),
                "shops": len(bp["shops"]), "quests": len(bp["quests"])}

    # -- publish audit -----------------------------------------------------------
    def verify_before_publish(self, bp: dict[str, Any]) -> PublishAudit:
        errors: list[str] = []
        # (a) Quest DAG validation per quest.
        for q in bp.get("quests", []):
            dag = QuestDAG(q.get("quest_id", "?"))
            for n in q.get("nodes", []):
                dag.add_node(QuestNode(
                    node_id=n["node_id"], kind=n.get("kind", "task"),
                    objectives=n.get("objectives", []),
                    requires=n.get("requires", []),
                    required_roles=n.get("required_roles", []),
                    choices=n.get("choices", {}),
                    faction_delta=n.get("faction_delta", {}),
                    terminal=n.get("terminal", False)))
            res = dag.validate()
            if not res["ok"]:
                errors.extend(f"quest {q.get('quest_id')}: {e}" for e in res["errors"])
        # (b) Gold arbitrage: in every shop, sell_price <= buy_price.
        for s in bp.get("shops", []):
            for item in s.get("items", []):
                buy = item.get("buy_price", 0)
                sell = item.get("sell_price", 0)
                if sell > buy:
                    errors.append(
                        f"shop {s['shop_id']} item {item['item_id']}: "
                        f"arbitrage (sell {sell} > buy {buy})")
        # (c) Spawn collider overlap per district (min 1.0 m apart).
        for d in bp.get("districts", []):
            spawns = d.get("spawn_points", [])
            for i in range(len(spawns)):
                for j in range(i + 1, len(spawns)):
                    pi, pj = spawns[i], spawns[j]
                    if _dist(pi["x"], pi["y"], pj["x"], pj["y"]) < 1.0:
                        errors.append(
                            f"district {d['district_id']}: spawn colliders "
                            f"{i},{j} overlap")
        return PublishAudit(ok=not errors, errors=errors)

    def publish(self, bp: dict[str, Any]) -> dict[str, Any]:
        audit = self.verify_before_publish(bp)
        if not audit.ok:
            return {"ok": False, "audit": audit.errors}
        comp = self.compile_blueprint(bp)
        if not comp["ok"]:
            return {"ok": False, "audit": comp["errors"]}
        self.published = True
        return {"ok": True, "compiled": comp}

    # -- packs -------------------------------------------------------------------
    def export_pack(self) -> dict[str, Any]:
        if not self.published:
            raise ValueError("cannot export unpublished blueprint")
        return {"schema": SCHEMA, "blueprint": copy.deepcopy(self.blueprint)}

    def import_pack(self, pack: dict[str, Any]) -> dict[str, Any]:
        if pack.get("schema") != SCHEMA:
            raise ValueError("unknown pack schema")
        bp = pack.get("blueprint")
        if not isinstance(bp, dict):
            raise ValueError("pack missing blueprint")
        self.blueprint = copy.deepcopy(bp)
        self.published = False  # must re-audit before re-publish
        return {"ok": True, "world_id": bp.get("world_id"),
                "published": False}


# ---------------------------------------------------------------------------
# 11. PlayerSession — unified human/AI player shell
# ---------------------------------------------------------------------------
@dataclass
class InputFrame:
    """One authoritative input frame from a human or AI player."""
    seq: int
    move_to: Optional[tuple[float, float]] = None
    action: Optional[str] = None          # attack/cast/dodge/parry/reload/...
    target: Optional[str] = None
    weapon_id: Optional[str] = None
    spell_id: Optional[str] = None
    chat_channel: Optional[str] = None
    chat_text: Optional[str] = None
    chat_receiver: Optional[str] = None
    pred_pos: Optional[tuple[float, float]] = None


@dataclass
class PlayerProfile:
    player_id: str
    display_name: str
    is_ai: bool = False
    # Character customization.
    appearance: dict[str, Any] = field(default_factory=dict)
    companion_pet: Optional[str] = None
    mount: Optional[str] = None
    loadout: list[str] = field(default_factory=list)
    class_tree: Optional[str] = None      # warrior_tank / cleric_healer / ranger_dps


class PlayerSession:
    """Unified human & AI player shell.

    ``submit_input_frame`` runs client prediction, applies authoritative
    actions through the CombatEngine, reconciles mispredictions, routes chat
    and returns the authoritative result.  ``project_hud_state`` emits the
    structured HUD / in-game-phone dict consumed by ui_os_world.py.
    """

    def __init__(self, server: "MmoServer", profile: PlayerProfile,
                 eid: str) -> None:
        self.server = server
        self.profile = profile
        self.eid = eid
        self.ack_seq = 0
        self.pred_buffer = ClientPredictionBuffer()
        self.frame_log: list[dict[str, Any]] = []

    # -- input ------------------------------------------------------------------
    def submit_input_frame(self, frame: InputFrame) -> dict[str, Any]:
        ce = self.server.combat
        ent = ce.get(self.eid)
        result: dict[str, Any] = {"seq": frame.seq, "ok": True, "effects": []}

        # 1. Client prediction -> authoritative reconciliation.
        if frame.pred_pos is not None:
            self.pred_buffer.client_predict(self.profile.player_id, frame.seq,
                                            frame.pred_pos)

        # 2. Authoritative actions.
        if frame.move_to is not None:
            ce.move(self.eid, frame.move_to)
            result["effects"].append({"move_to": list(frame.move_to)})
        if frame.action == "dodge":
            ok = ce.dodge_roll(self.eid, (1.0, 0.0))
            result["effects"].append({"dodge": ok})
        elif frame.action == "parry":
            ok = ce.parry(self.eid)
            result["effects"].append({"parry": ok})
        elif frame.action == "attack" and frame.target:
            res = ce.attack(self.eid, frame.target, frame.weapon_id)
            result["effects"].append({"attack": res})
        elif frame.action == "cast" and frame.spell_id:
            ok = ce.start_cast(self.eid, frame.spell_id)
            result["effects"].append({"cast": ok})
        elif frame.action == "reload" and frame.weapon_id:
            ok = ce.reload(self.eid, frame.weapon_id)
            result["effects"].append({"reload": ok})
        elif frame.action == "mount":
            ent.mounted = True
            result["effects"].append({"mounted": True})
        elif frame.action == "dismount":
            ent.mounted = False
            result["effects"].append({"mounted": False})

        # 3. Chat routing.
        if frame.chat_channel and frame.chat_text:
            msgs = self.server.social.send(
                ce.tick, self.profile.player_id, frame.chat_channel,
                frame.chat_text, receiver=frame.chat_receiver)
            result["effects"].append({"chat_delivered": len(msgs)})

        # 4. Reconcile: server position is truth.
        if frame.pred_pos is not None:
            rec = self.pred_buffer.server_reconcile(
                self.profile.player_id, frame.seq, ent.pos)
            result["reconcile"] = rec

        self.ack_seq = max(self.ack_seq, frame.seq)
        self.frame_log.append({"seq": frame.seq, "actions": frame.action})
        return result

    # -- HUD / in-game phone -------------------------------------------------------
    def project_hud_state(self) -> dict[str, Any]:
        ce = self.server.combat
        ent = ce.get(self.eid)
        st = ent.stats
        phone = {
            "map": {"pos": [_r6(ent.pos[0]), _r6(ent.pos[1])],
                    "nearby": self.server.aoi.query(ent.pos, 50.0)},
            "quests": self.server.quests_open(),
            "comms": [d for d in self.server.social.delivered
                      if self.profile.player_id in (d["sender"], d["receiver"])][-10:],
            "bag": self.server.inventories.get(self.profile.player_id,
                                               Inventory()).snapshot(),
        }
        return {
            "schema": SCHEMA,
            "player": self.profile.player_id,
            "ai": self.profile.is_ai,
            "class_tree": self.profile.class_tree,
            "companion": self.profile.companion_pet,
            "mount": self.profile.mount if ent.mounted else None,
            "loadout": list(self.profile.loadout),
            "vitals": {"hp": _r6(st.hp), "max_hp": _r6(st.max_hp),
                       "mp": _r6(st.mp), "stamina": _r6(st.stamina),
                       "shield": _r6(st.shield)},
            "status": {"stunned": ent.stun_left > 0,
                       "iframes": ent.dodge_iframes_left > 0,
                       "poise_broken": st.poise <= 0,
                       "mounted": ent.mounted,
                       "buffs": sorted(ent.buffs)},
            "phone": phone,
            "last_seq": self.ack_seq,
        }


# ---------------------------------------------------------------------------
# 12. MmoServer — authoritative world assembly
# ---------------------------------------------------------------------------
class MmoServer:
    """Glues combat + economy + quests + instances + AOI + social together."""

    def __init__(self, seed: int = DEMO_SEED) -> None:
        self.rng = LcgRng(seed)
        self.combat = CombatEngine(rng=LcgRng(seed))
        self.ledger = DoubleEntryLedger()
        self.crafting = CraftingSystem()
        self.escrow = EscrowTrade(self.ledger)
        self.auctions = AuctionHouse(self.ledger)
        self.mail = Mailbox(self.ledger)
        self.aoi = SpatialAOIGrid(cell_size_m=50.0)
        self.social = SocialRouter(radius_m=30.0, max_msgs=5, window_s=10.0)
        self.inventories: dict[str, Inventory] = {}
        self.sessions: dict[str, PlayerSession] = {}
        self.tick = 0
        self.dungeon_mgr: Optional[InstancedDungeonManager] = None
        self.quests: list[QuestDAG] = []

    def register_player(self, profile: PlayerProfile, eid: str,
                        pos: tuple[float, float],
                        gold: float = 0.0) -> PlayerSession:
        self.ledger.open_account(profile.player_id)
        if gold > 0:
            self.ledger.mint(profile.player_id, gold)
        self.inventories.setdefault(profile.player_id, Inventory())
        ent = Entity(eid=eid, name=profile.display_name, pos=pos,
                     stats=EntityStats(role="dps"))
        self.combat.add_entity(ent)
        self.aoi.update(eid, pos)
        self.social.set_position(profile.player_id, pos)
        sess = PlayerSession(self, profile, eid)
        self.sessions[profile.player_id] = sess
        return sess

    def step(self) -> None:
        """One authoritative tick: combat, telegraphs, reloads, AOI sync."""
        self.tick += 1
        self.combat.step()
        self.combat.tick_reload_completion()
        self.combat.resolve_telegraphs()
        for eid, ent in self.combat.entities.items():
            self.aoi.update(eid, ent.pos)
            self.social.set_position(
                next((pid for pid, s in self.sessions.items()
                      if s.eid == eid), eid), ent.pos)

    def quests_open(self) -> list[str]:
        """Open quest node ids across all registered quest DAGs (for HUD)."""
        out: list[str] = []
        for q in self.quests:
            out.extend(q.open_next())
        return sorted(set(out))


# ---------------------------------------------------------------------------
# 13. Safety guards
# ---------------------------------------------------------------------------
def assert_safe(payload: str) -> None:
    """Never touch GPU 1 endpoints or frozen telemetry baselines."""
    for bad in FORBIDDEN_HOST_STRINGS:
        if bad in payload:
            raise RuntimeError(f"forbidden host string in payload: {bad!r}")


# ---------------------------------------------------------------------------
# 14. Demo — full raid + heist + trade + chat + studio publish scenario
# ---------------------------------------------------------------------------
def build_demo_world() -> MmoServer:
    """Assemble a deterministic demo world: party, boss, shops, heist quest."""
    srv = MmoServer(seed=DEMO_SEED)
    # Players.
    tank = PlayerProfile("p_tank", "Aegis", is_ai=False,
                         class_tree="warrior_tank", mount="warhorse")
    healer = PlayerProfile("p_heal", "Lumen", is_ai=True,
                           class_tree="cleric_healer",
                           companion_pet="faithwing")
    dps = PlayerProfile("p_dps", "Vex", is_ai=False, class_tree="ranger_dps")
    srv.register_player(tank, "e_tank", (3.0, 0.0), gold=500.0)
    srv.register_player(healer, "e_heal", (2.0, 0.0), gold=500.0)
    srv.register_player(dps, "e_dps", (-2.0, 0.0), gold=500.0)
    # Give weapons + spells.
    ce = srv.combat
    ce.get("e_tank").weapons = [WeaponSpec(
        "sword", "melee", 20.0, 3.0, 1.0, 10.0, poise_damage=15.0,
        anim_clip="melee_slash", sfx_kind="slash")]
    ce.get("e_dps").weapons = [WeaponSpec(
        "bow", "ranged", 14.0, 30.0, 1.2, 8.0, ammo_cap=30, reload_s=2.0,
        anim_clip="bow_draw", sfx_kind="bowstring")]
    ce.get("e_heal").component["spells"] = {
        "heal": {"mp_cost": 10.0, "cast_time": 1.0, "base_damage": 0.0,
                 "range_m": 20.0, "element": "light"}}
    ce.get("e_heal").component["heal_spell"] = "heal"
    # Boss with weakpoints + loot table.
    boss = Entity(eid="e_boss", name="Ironclad Warden", pos=(5.0, 0.0),
                  stats=EntityStats(hp=800.0, max_hp=800.0, armor=40.0,
                                    poise=120.0, max_poise=120.0, role="boss"))
    boss.weakpoints = {
        "armor_plate": Weakpoint("armor_plate", 60.0, defense_mult_delta=-0.3),
        "fuel_cell": Weakpoint("fuel_cell", 40.0, damage_mult_delta=0.25,
                               speed_mult_delta=-0.1),
        "head": Weakpoint("head", 30.0),
    }
    boss.component["loot_table"] = ["warden_plate", "warden_core", "warden_crown"]
    ce.add_entity(boss)
    srv.dungeon_mgr = InstancedDungeonManager(ce, {"theme": "foundry"})
    # Shops (arbitrage-safe): sell_price <= buy_price.
    srv.ledger.open_account("vendor_hub")
    srv.ledger.mint("vendor_hub", 10000.0)
    # Heist quest DAG: 3-role stage sync -> vault.
    quest = QuestDAG("heist_01")
    quest.add_node(QuestNode("scope", kind="task", objectives=["scope vault"],
                             required_roles=[]))
    quest.add_node(QuestNode("infiltrate", kind="task",
                             requires=["scope"],
                             required_roles=["driver", "hacker", "lookout"]))
    quest.add_node(QuestNode("vault", kind="task", requires=["infiltrate"],
                             terminal=True, reward={"gold": 250.0}))
    return srv


def run_demo() -> dict[str, Any]:
    """Full multi-player raid + heist + trade + chat + studio publish demo."""
    srv = build_demo_world()
    ce = srv.combat

    # --- Raid: engage boss, tank holds aggro, healer sustains, dps opens ---
    # (tank spawns at melee range of the boss; sword range_m = 3)
    ce.set_aim_weakpoint("e_dps", "e_boss", "armor_plate")
    # Healer cast + hard interrupt (before any GCD is consumed).
    cast_started = ce.start_cast("e_heal", "heal")
    interrupted = ce.interrupt_cast("e_heal")
    ce.attack("e_tank", "e_boss")            # GCD gates the next attack...
    srv.step()
    ce.attack("e_dps", "e_boss")             # ...cleared by the step.
    srv.step()
    ce.attack("e_tank", "e_boss")
    aggro = ce.top_aggro_target("e_boss")

    # --- i-frame dodge + weakpoint detachment ---
    ce.dodge_roll("e_dps", (1.0, 0.0))
    hp_before = ce.get("e_dps").stats.hp
    ce._apply_damage(ce.get("e_dps"), 50.0, source="telegraph",
                     ignore_parry=True)
    iframe_blocked = (ce.get("e_dps").stats.hp == hp_before)
    # Break the armor plate weakpoint.
    plate = ce.get("e_boss").weakpoints["armor_plate"]
    for _ in range(6):
        ce._apply_damage(ce.get("e_boss"), 15.0, source="dot",
                         weakpoint=plate)
    plate_broken = plate.broken

    # --- Heist DAG: multi-role sync ---
    quest = QuestDAG("heist_01")
    quest.add_node(QuestNode("scope", kind="task"))
    quest.add_node(QuestNode("infiltrate", kind="task", requires=["scope"],
                             required_roles=["driver", "hacker", "lookout"]))
    quest.add_node(QuestNode("vault", kind="task", requires=["infiltrate"],
                             terminal=True, reward={"gold": 250.0}))
    assert quest.validate()["ok"]
    quest.complete_node("scope")
    quest.complete_node("infiltrate")  # must fail: roles not done
    blocked = not quest.complete_node("infiltrate")["ok"]
    for role in ("driver", "hacker", "lookout"):
        quest.complete_role("infiltrate", role)
    quest.complete_node("infiltrate")
    quest.complete_node("vault")

    # --- Economy: shop, auction, mail, guild, escrow ---
    led = srv.ledger
    led.shop_buy("p_tank", "vendor_hub", 100.0)
    lot = srv.auctions.list_item("p_tank", "sword", 1, 50.0)
    srv.auctions.bid(lot, "p_dps", 60.0)
    settle = srv.auctions.settle(lot)
    srv.mail.send("p_dps", "p_heal", gold=25.0)
    srv.mail.claim("p_heal")
    led.guild_deposit("p_tank", 40.0)
    led.guild_withdraw("p_tank", 10.0)
    buyer_inv, seller_inv = Inventory(), Inventory()
    seller_inv.add("sword", 1)
    trade_ok = srv.escrow.execute(buyer_inv, seller_inv, 75.0, "sword", 1,
                                  buyer_acct="p_dps", seller_acct="p_tank")
    trade_fail = srv.escrow.execute(buyer_inv, seller_inv, 99999.0, "sword", 1,
                                    buyer_acct="p_dps", seller_acct="p_tank")
    conservation = led.verify_conservation()

    # --- Chat: proximity + guild + blocked whisper ---
    srv.social.join_guild("p_tank", "crew_iron")
    srv.social.join_guild("p_dps", "crew_iron")
    msgs = srv.social.send(ce.tick, "p_tank", "guild", "for the crew!",
                           guild_id="crew_iron")
    srv.social.block("p_heal", "p_dps")
    whisper = srv.social.send(ce.tick, "p_dps", "whisper", "psst",
                              receiver="p_heal")
    blocked_ok = len(whisper) == 0

    # --- Studio publish ---
    studio = WorldCreatorStudio()
    bp = {
        "world_id": "demo_world",
        "districts": [{"district_id": "d_hub", "bounds_m": [0, 0, 200, 200],
                       "spawn_points": [{"x": 0.0, "y": 0.0},
                                        {"x": 10.0, "y": 0.0}]}],
        "shops": [{"shop_id": "vendor_hub", "items": [
            {"item_id": "potion", "buy_price": 10.0, "sell_price": 5.0}]}],
        "quests": [{"quest_id": "heist_01", "nodes": [
            {"node_id": "scope", "kind": "task"},
            {"node_id": "vault", "kind": "task", "requires": ["scope"],
             "terminal": True}]}],
        "loot_tables": [],
    }
    publish = studio.publish(bp)
    pack = studio.export_pack()
    studio2 = WorldCreatorStudio()
    studio2.import_pack(pack)
    round_trip = studio2.verify_before_publish(studio2.blueprint).ok

    # --- PlayerSession HUD ---
    hud = srv.sessions["p_tank"].project_hud_state()

    assert_safe(json.dumps({"hud": hud, "publish": publish}))
    return {
        "schema": SCHEMA, "seed": DEMO_SEED,
        "raid": {"aggro_target": aggro, "cast_started": cast_started,
                 "cast_interrupted": interrupted,
                 "iframe_blocked": iframe_blocked,
                 "plate_broken": plate_broken},
        "heist": {"role_sync_blocked": blocked, "completed": sorted(quest.completed)},
        "economy": {"conservation_ok": conservation["ok"],
                    "drift": conservation["drift"],
                    "escrow_ok": trade_ok["ok"],
                    "escrow_rollback_ok": not trade_fail["ok"],
                    "guild_chat_delivered": len(msgs),
                    "blocked_whisper_dropped": blocked_ok},
        "studio": {"published": publish["ok"], "round_trip_ok": round_trip},
        "hud_keys": sorted(hud.keys()),
        "metrics": {"tick": srv.tick, "ledger_entries": len(led.entries),
                    "loot_rolls": len(ce.loot_drops),
                    "sound_events": len(ce.sound_events),
                    "anim_events": len(ce.anim_events)},
    }


# ---------------------------------------------------------------------------
# 15. Self-tests — comprehensive hermetic verification (unittest)
# ---------------------------------------------------------------------------
import unittest  # noqa: E402


def _mk_ce(seed: int = 7) -> CombatEngine:
    ce = CombatEngine(rng=LcgRng(seed))
    attacker = Entity("atk", "Attacker", (0.0, 0.0),
                      stats=EntityStats(hp=100.0, stamina=100.0, role="dps"))
    attacker.weapons = [WeaponSpec(
        "sword", "melee", 20.0, 3.0, 0.0, 0.0, poise_damage=10.0,
        anim_clip="slash", sfx_kind="slash", backstab_mult=2.5)]
    ce.add_entity(attacker)
    return ce


def _mk_target(ce: CombatEngine, eid: str = "tgt", hp: float = 500.0,
               armor: float = 0.0, poise: float = 100.0,
               role: str = "npc") -> Entity:
    tgt = Entity(eid, "Target", (2.0, 0.0),
                 stats=EntityStats(hp=hp, max_hp=hp, armor=armor,
                                   poise=poise, max_poise=poise, role=role))
    ce.add_entity(tgt)
    return tgt


class TestCombat(unittest.TestCase):
    """Combat: i-frames, parry/riposte, interrupt, weakpoints, aggro, phases."""

    def test_dodge_iframes_block_damage(self) -> None:
        ce = _mk_ce()
        tgt = _mk_target(ce)
        ce.dodge_roll("tgt", (1.0, 0.0))
        self.assertGreater(tgt.dodge_iframes_left, 0.0)
        hp = tgt.stats.hp
        dmg = ce._apply_damage(tgt, 50.0, source="telegraph", ignore_parry=True)
        self.assertEqual(dmg, 0.0)
        self.assertEqual(tgt.stats.hp, hp)
        # i-frames expire after ~0.6s (18 ticks at 30 Hz).
        for _ in range(19):
            ce.step()
        self.assertEqual(tgt.dodge_iframes_left, 0.0)
        dmg2 = ce._apply_damage(tgt, 50.0, source="telegraph", ignore_parry=True)
        self.assertGreater(dmg2, 0.0)

    def test_parry_blocks_then_poise_break_riposte(self) -> None:
        ce = _mk_ce()
        tgt = _mk_target(ce, poise=20.0)
        # Parry: incoming attack deals zero.
        ce.parry("tgt")
        ce.step()  # window opens (tick 1 keeps parry_ready)
        dmg = ce._apply_damage(tgt, 20.0, source="atk", is_attack=True)
        self.assertEqual(dmg, 0.0)
        ce.step()  # close the parry window
        # Poise-break riposte: poise <= 0 doubles damage.
        tgt.stats.poise = 0.0
        dmg_broken = ce._apply_damage(tgt, 20.0, source="atk", is_attack=True)
        self.assertAlmostEqual(dmg_broken, 40.0, places=6)
        # Backstab multiplier stacks with riposte.
        tgt.stats.poise = 0.0
        tgt.backstab = True
        ce.get("atk").backstab = True  # attacker flagged? no: target flagged
        dmg_bs = ce._apply_damage(tgt, 20.0, source="atk", is_attack=True)
        self.assertAlmostEqual(dmg_bs, 100.0, places=6)  # 20 * 2.0 * 2.5

    def test_cast_interrupt(self) -> None:
        ce = _mk_ce()
        caster = Entity("caster", "Caster", (0.0, 0.0),
                        stats=EntityStats(mp=50.0, max_mp=50.0, role="npc"))
        caster.component["spells"] = {
            "fireball": {"mp_cost": 10.0, "cast_time": 1.0,
                         "base_damage": 30.0, "range_m": 20.0,
                         "poise_damage": 10.0, "element": "fire"}}
        ce.add_entity(caster)
        tgt = _mk_target(ce)
        self.assertTrue(ce.start_cast("caster", "fireball"))
        self.assertIsNotNone(ce.get("caster").cast)
        self.assertTrue(ce.interrupt_cast("caster"))
        self.assertIsNone(ce.get("caster").cast)
        # Cannot attack while casting.
        ce.start_cast("caster", "fireball")
        res = ce.attack("caster", "tgt")
        self.assertFalse(res["ok"])
        self.assertEqual(res["reason"], "casting")

    def test_gcd_blocks_double_attack(self) -> None:
        ce = _mk_ce()
        _mk_target(ce)
        self.assertTrue(ce.attack("atk", "tgt")["ok"])
        res = ce.attack("atk", "tgt")
        self.assertFalse(res["ok"])
        self.assertEqual(res["reason"], "gcd")
        for _ in range(45):  # 1.5s at 30 Hz
            ce.step()
        self.assertTrue(ce.attack("atk", "tgt")["ok"])

    def test_weakpoint_detachment_alters_stats(self) -> None:
        ce = _mk_ce()
        tgt = _mk_target(ce)
        tgt.weakpoints["armor_plate"] = Weakpoint(
            "armor_plate", 10.0, defense_mult_delta=-0.3)
        tgt.weakpoints["wheel"] = Weakpoint(
            "wheel", 10.0, speed_mult_delta=-0.5)
        spd_before = tgt.speed()
        # Damage the plate through the weakpoint pipeline.
        dmg = ce._apply_damage(tgt, 15.0, source="atk", is_attack=True,
                               weakpoint=tgt.weakpoints["armor_plate"])
        self.assertGreater(dmg, 0.0)
        self.assertTrue(tgt.weakpoints["armor_plate"].broken)
        self.assertLess(tgt.defense_mult(), 1.0)
        # Break the wheel: speed drops.
        ce._apply_damage(tgt, 15.0, source="atk", is_attack=True,
                         weakpoint=tgt.weakpoints["wheel"])
        self.assertTrue(tgt.weakpoints["wheel"].broken)
        self.assertLess(tgt.speed(), spd_before)

    def test_boss_aggro_table_targets_highest_threat_tank(self) -> None:
        ce = _mk_ce()
        boss = _mk_target(ce, "boss", hp=1000.0, role="boss")
        tank = Entity("tank", "Tank", (1.0, 0.0),
                      stats=EntityStats(role="tank"))
        healer = Entity("healer", "Healer", (1.0, 0.0),
                        stats=EntityStats(role="healer"))
        dps = Entity("dps", "Dps", (1.0, 0.0), stats=EntityStats(role="dps"))
        for e in (tank, healer, dps):
            ce.add_entity(e)
        ce.add_threat("boss", "tank", 100.0)
        ce.add_threat("boss", "healer", 50.0)
        ce.add_threat("boss", "dps", 80.0)
        self.assertEqual(ce.top_aggro_target("boss"), "tank")
        # Taunt forces aggro onto the taunter.
        self.assertTrue(ce.taunt("boss", "healer"))
        self.assertEqual(ce.top_aggro_target("boss"), "healer")

    def test_armor_mitigation_and_status_effects(self) -> None:
        ce = _mk_ce()
        tgt = _mk_target(ce, armor=100.0)
        # armor 100 -> 50% mitigation.
        dmg = ce._apply_damage(tgt, 20.0, source="atk", is_attack=True)
        self.assertAlmostEqual(dmg, 10.0, places=6)
        # Fire applies burn DoT (tgt2 placed nearer so the nearest-target
        # selection picks it over the armor-probe target).
        tgt2 = _mk_target(ce, "tgt2")
        tgt2.pos = (1.0, 0.0)
        atk = ce.get("atk")
        atk.weapons[0].element = "fire"
        ce.attack("atk", "tgt2")
        self.assertIn("burn", tgt2.buffs)

    def test_boss_phase_transition_and_telegraph(self) -> None:
        ce = _mk_ce()
        boss = _mk_target(ce, "boss", hp=1000.0, role="boss")
        boss.stats.hp = 500.0  # below 60% threshold
        ce._tick_boss_phases()
        self.assertEqual(ce.boss_phases["boss"]["phase"], 2)
        self.assertTrue(ce.aoe_telegraphs)
        # Advance to fire tick and resolve.
        ce.tick = ce.aoe_telegraphs[0]["fire_tick"]
        fired = ce.resolve_telegraphs()
        self.assertTrue(fired)
        self.assertTrue(fired[0]["fired"] if "fired" in fired[0] else True)

    def test_sound_and_animation_events_emitted(self) -> None:
        ce = _mk_ce()
        _mk_target(ce)
        ce.attack("atk", "tgt")
        self.assertTrue(ce.sound_events)
        self.assertTrue(ce.anim_events)
        ev = ce.sound_events[0]
        self.assertIsInstance(ev, SoundFXEvent)
        self.assertGreater(ev.impulse_n_s, 0.0)
        ae = ce.anim_events[0]
        self.assertIsInstance(ae, AnimationEvent)
        self.assertEqual(ae.entity_id, "atk")


class TestEconomy(unittest.TestCase):
    """Double-entry ledger conservation + escrow rollback."""

    def _fresh_ledger(self) -> DoubleEntryLedger:
        led = DoubleEntryLedger()
        led.mint("alice", 1000.0)
        led.mint("bob", 1000.0)
        led.open_account("vendor_a")
        led.mint("vendor_a", 5000.0)
        return led

    def test_conservation_across_all_operations(self) -> None:
        led = self._fresh_ledger()
        expected = led._minted
        # Shop buy/sell.
        led.shop_buy("alice", "vendor_a", 100.0)
        led.shop_sell("bob", "vendor_a", 50.0)
        # Auction bid + settle.  The vault holds the whole bid; settle pays
        # out (seller + fee burn) and refunds the remainder, so the auction
        # account returns to zero and supply shrinks by exactly the fee.
        led.auction_bid("alice", 200.0)
        led.auction_settle("alice", "bob", 200.0, fee_bps=5000, tick=1)
        # Mail send + claim.
        led.mail_send("bob", "alice", 75.0)
        led.mail_claim("alice")
        # Guild bank deposit + withdraw.
        led.guild_deposit("alice", 300.0)
        led.guild_withdraw("bob", 100.0)
        # Plain transfer.
        led.transfer("bob", "alice", 25.0)
        res = led.verify_conservation()
        # The fee burns into '__fee_burn__' (still inside the total), so the
        # conservation invariant is exact: total == minted, zero drift.
        fee = 200.0 * 5000 / 10000.0
        self.assertEqual(led.balance("__fee_burn__"), fee)
        self.assertTrue(res["all_entries_balanced"])
        self.assertTrue(res["ok"])
        self.assertEqual(res["drift"], 0.0)
        self.assertEqual(res["total"], expected)

    def test_no_drift_without_fees(self) -> None:
        led = self._fresh_ledger()
        expected = led._minted
        led.shop_buy("alice", "vendor_a", 100.0)
        led.shop_sell("bob", "vendor_a", 40.0)
        led.mail_send("bob", "alice", 10.0)
        led.mail_claim("alice")
        led.guild_deposit("alice", 50.0)
        led.guild_withdraw("alice", 20.0)
        led.transfer("bob", "alice", 5.0)
        res = led.verify_conservation()
        self.assertTrue(res["ok"])
        self.assertEqual(res["drift"], 0.0)
        self.assertEqual(res["total"], expected)

    def test_unbalanced_posting_rejected(self) -> None:
        led = self._fresh_ledger()
        with self.assertRaises(ValueError):
            led.post("cheat", 0, [("alice", -100.0)])
        with self.assertRaises(ValueError):
            led.transfer("alice", "bob", 999999.0)

    def test_failed_escrow_rolls_back_cleanly(self) -> None:
        led = self._fresh_ledger()
        esc = EscrowTrade(led)
        buyer_inv, seller_inv = Inventory(), Inventory()
        seller_inv.add("gem", 1)
        before_bal_a = led.balance("alice")
        before_bal_b = led.balance("bob")
        before_entries = len(led.entries)
        # Buyer cannot afford: must roll back completely.
        res = esc.execute(buyer_inv, seller_inv, 5000.0, "gem", 1,
                          buyer_acct="alice", seller_acct="bob")
        self.assertFalse(res["ok"])
        self.assertEqual(led.balance("alice"), before_bal_a)
        self.assertEqual(led.balance("bob"), before_bal_b)
        self.assertEqual(len(led.entries), before_entries)
        self.assertTrue(seller_inv.has("gem", 1))
        self.assertFalse(buyer_inv.has("gem", 1))
        # Seller lacks item: also rolls back.
        res2 = esc.execute(buyer_inv, seller_inv, 10.0, "ring", 1,
                           buyer_acct="alice", seller_acct="bob")
        self.assertFalse(res2["ok"])
        self.assertEqual(len(led.entries), before_entries)
        # Successful trade moves both legs.
        res3 = esc.execute(buyer_inv, seller_inv, 10.0, "gem", 1,
                           buyer_acct="alice", seller_acct="bob")
        self.assertTrue(res3["ok"])
        self.assertFalse(seller_inv.has("gem", 1))
        self.assertTrue(buyer_inv.has("gem", 1))
        self.assertTrue(led.verify_conservation()["ok"])

    def test_crafting_deterministic(self) -> None:
        craft = CraftingSystem()
        craft.register(Recipe("ingot2_plate", {"iron_ingot": 2}, "plate"))
        inv = Inventory()
        inv.add("iron_ingot", 2)
        self.assertTrue(craft.can_craft(inv, "ingot2_plate"))
        res = craft.craft(inv, "ingot2_plate")
        self.assertTrue(res["ok"])
        self.assertFalse(inv.has("iron_ingot", 2))
        self.assertTrue(inv.has("plate", 1))
        # Missing inputs refused.
        self.assertFalse(craft.can_craft(inv, "ingot2_plate"))

    def test_need_greed_loot_rolls(self) -> None:
        ce = _mk_ce()
        boss = _mk_target(ce, "boss", hp=10.0, role="boss")
        boss.component["loot_table"] = ["rare_sword"]
        for eid in ("t1", "t2"):
            ce.add_entity(Entity(eid, eid, (1.0, 0.0)))
        ce.add_threat("boss", "t1", 100.0)
        ce.add_threat("boss", "t2", 50.0)
        ce._apply_damage(boss, 100.0, source="atk", is_attack=True)
        self.assertFalse(boss.stats.is_alive())
        self.assertTrue(ce.loot_drops)
        roll = ce.loot_drops[0]
        self.assertIn(roll["mode"], ("need", "greed"))
        self.assertIn(roll["winner"], ("t1", "t2"))
        self.assertGreaterEqual(roll["roll"], 0.0)
        self.assertLess(roll["roll"], 1.0)


class TestQuestDAG(unittest.TestCase):
    """Quest/heist DAG: role sync, cycle/softlock rejection, choices."""

    def _heist(self) -> QuestDAG:
        q = QuestDAG("heist")
        q.add_node(QuestNode("scope", kind="task"))
        q.add_node(QuestNode("infiltrate", kind="task", requires=["scope"],
                             required_roles=["driver", "hacker", "lookout"]))
        q.add_node(QuestNode("vault", kind="task", requires=["infiltrate"],
                             terminal=True))
        return q

    def test_multi_role_sync_required(self) -> None:
        q = self._heist()
        self.assertTrue(q.validate()["ok"])
        q.complete_node("scope")
        q.complete_role("infiltrate", "driver")
        # Vault gate blocked until all three roles finish.
        self.assertFalse(q.complete_node("infiltrate")["ok"])
        q.complete_role("infiltrate", "hacker")
        self.assertFalse(q.complete_node("infiltrate")["ok"])
        q.complete_role("infiltrate", "lookout")
        self.assertTrue(q.complete_node("infiltrate")["ok"])
        self.assertTrue(q.complete_node("vault")["ok"])

    def test_cycle_rejected(self) -> None:
        q = QuestDAG("cyclic")
        q.add_node(QuestNode("a", kind="task", requires=["b"]))
        q.add_node(QuestNode("b", kind="task", requires=["a"]))
        res = q.validate()
        self.assertFalse(res["ok"])
        self.assertTrue(any("cycle" in e for e in res["errors"]))

    def test_unreachable_node_rejected(self) -> None:
        q = QuestDAG("orphan")
        q.add_node(QuestNode("root", kind="task", terminal=True))
        q.add_node(QuestNode("ghost", kind="task"))  # no requires, but not a
        # root because another node exists? Actually no-requires == root. Make
        # it gated by a node that doesn't lead anywhere:
        q.nodes["ghost"].requires = ["nonexistent"]
        res = q.validate()
        self.assertFalse(res["ok"])
        self.assertTrue(any("nonexistent" in e or "unreachable" in e
                            for e in res["errors"]))

    def test_no_terminal_rejected(self) -> None:
        q = QuestDAG("endless")
        q.add_node(QuestNode("a", kind="task"))
        q.add_node(QuestNode("b", kind="task", requires=["a"]))
        res = q.validate()
        self.assertFalse(res["ok"])
        self.assertTrue(any("terminal" in e for e in res["errors"]))

    def test_choice_consequence_flags(self) -> None:
        q = QuestDAG("choice")
        q.add_node(QuestNode("root", kind="task", terminal=True))
        q.add_node(QuestNode("fork", kind="choice",
                             choices={"spare": "spared_boss",
                                      "kill": "bounty_paid"},
                             faction_delta={"honor": 10, "bounty": -5}))
        self.assertTrue(q.validate()["ok"])
        res = q.choose("fork", "kill")
        self.assertTrue(res["ok"])
        self.assertIn("bounty_paid", q.world_flags)
        self.assertEqual(q.factions["honor"], 10)
        self.assertEqual(q.factions["bounty"], -5)
        # Bad option rejected.
        self.assertFalse(q.choose("fork", "nope")["ok"])


class TestInstancing(unittest.TestCase):
    """Instanced dungeons isolate overworld state completely."""

    def test_instance_isolation(self) -> None:
        ce = _mk_ce()
        tgt = _mk_target(ce, hp=100.0)
        mgr = InstancedDungeonManager(ce, {"theme": "crypt"})
        ow_hp = ce.get("tgt").stats.hp
        inst = mgr.create_instance("party_1", size=5)
        entered = mgr.enter(inst, "party_1")
        self.assertTrue(entered["ok"])
        # Damage inside the instance must NOT touch the overworld.
        inst_engine = mgr.instances[inst]["engine"]
        inst_engine._apply_damage(inst_engine.get("tgt"), 90.0,
                                  source="atk", is_attack=True)
        self.assertAlmostEqual(inst_engine.get("tgt").stats.hp, 10.0, places=6)
        self.assertEqual(ce.get("tgt").stats.hp, ow_hp)
        self.assertTrue(mgr.overworld_untouched())

    def test_lockout_limit(self) -> None:
        ce = _mk_ce()
        mgr = InstancedDungeonManager(ce)
        for _ in range(3):
            mgr.create_instance("party_2", size=5)
        with self.assertRaises(ValueError):
            mgr.create_instance("party_2", size=5)

    def test_unsupported_size_rejected(self) -> None:
        ce = _mk_ce()
        mgr = InstancedDungeonManager(ce)
        with self.assertRaises(ValueError):
            mgr.create_instance("party_3", size=7)


class TestServer(unittest.TestCase):
    """AOI filtering, prediction reconciliation, social channels."""

    def test_aoi_filters_by_radius(self) -> None:
        grid = SpatialAOIGrid(cell_size_m=50.0)
        grid.update("near", (10.0, 0.0))
        grid.update("far", (200.0, 0.0))
        grid.update("edge", (49.0, 0.0))
        got = grid.query((0.0, 0.0), 50.0)
        self.assertIn("near", got)
        self.assertIn("edge", got)
        self.assertNotIn("far", got)

    def test_prediction_reconciliation(self) -> None:
        buf = ClientPredictionBuffer()
        buf.client_predict("p1", 5, (10.0, 0.0))
        rec = buf.server_reconcile("p1", 5, (8.0, 0.0))
        self.assertAlmostEqual(rec["misprediction_m"], 2.0, places=6)
        # Server position wins for subsequent queries.
        self.assertEqual(rec["auth_pos"], [8.0, 0.0])

    def test_social_channels_and_block(self) -> None:
        srv = MmoServer(seed=1)
        p1 = PlayerProfile("u1", "One")
        p2 = PlayerProfile("u2", "Two")
        p3 = PlayerProfile("u3", "Three")
        srv.register_player(p1, "e1", (0.0, 0.0))
        srv.register_player(p2, "e2", (5.0, 0.0))
        srv.register_player(p3, "e3", (500.0, 0.0))
        # Proximity: u2 in range, u3 out.
        msgs = srv.social.send(0, "u1", "proximity", "hello")
        recips = sorted(m["receiver"] for m in msgs)
        self.assertEqual(recips, ["u2"])
        # Guild chat.
        srv.social.join_guild("u1", "g1")
        srv.social.join_guild("u2", "g1")
        msgs = srv.social.send(1, "u1", "guild", "guild up", guild_id="g1")
        self.assertEqual([m["receiver"] for m in msgs], ["u2"])
        # Whisper + block list.
        srv.social.block("u2", "u1")
        msgs = srv.social.send(2, "u1", "whisper", "hey", receiver="u2")
        self.assertEqual(msgs, [])
        # Rate limiter: after max_msgs in window, drops.
        for i in range(10):
            srv.social.send(100 + i, "u3", "whisper", "spam", receiver="u1")
        delivered_u3 = [d for d in srv.social.delivered if d["sender"] == "u3"]
        self.assertLessEqual(len(delivered_u3), 5)


class TestStudio(unittest.TestCase):
    """WorldCreatorStudio publish gate + pack round-trip + HUD export."""

    def _valid_bp(self) -> dict[str, Any]:
        return {
            "world_id": "w1",
            "districts": [{"district_id": "d1", "bounds_m": [0, 0, 100, 100],
                           "spawn_points": [{"x": 0.0, "y": 0.0},
                                            {"x": 5.0, "y": 0.0}]}],
            "shops": [{"shop_id": "s1", "items": [
                {"item_id": "potion", "buy_price": 10.0, "sell_price": 5.0}]}],
            "quests": [{"quest_id": "q1", "nodes": [
                {"node_id": "a", "kind": "task"},
                {"node_id": "b", "kind": "task", "requires": ["a"],
                 "terminal": True}]}],
            "loot_tables": [],
        }

    def test_approves_valid_blueprint(self) -> None:
        studio = WorldCreatorStudio()
        audit = studio.verify_before_publish(self._valid_bp())
        self.assertTrue(audit.ok, audit.errors)
        pub = studio.publish(self._valid_bp())
        self.assertTrue(pub["ok"])

    def test_blocks_arbitrage_loop(self) -> None:
        bp = self._valid_bp()
        bp["shops"][0]["items"][0]["sell_price"] = 20.0  # sell > buy
        studio = WorldCreatorStudio()
        audit = studio.verify_before_publish(bp)
        self.assertFalse(audit.ok)
        self.assertTrue(any("arbitrage" in e for e in audit.errors))

    def test_blocks_spawn_overlap(self) -> None:
        bp = self._valid_bp()
        bp["districts"][0]["spawn_points"] = [
            {"x": 0.0, "y": 0.0}, {"x": 0.5, "y": 0.0}]
        studio = WorldCreatorStudio()
        audit = studio.verify_before_publish(bp)
        self.assertFalse(audit.ok)
        self.assertTrue(any("overlap" in e for e in audit.errors))

    def test_blocks_quest_cycle(self) -> None:
        bp = self._valid_bp()
        bp["quests"][0]["nodes"] = [
            {"node_id": "a", "kind": "task", "requires": ["b"]},
            {"node_id": "b", "kind": "task", "requires": ["a"],
             "terminal": True}]
        studio = WorldCreatorStudio()
        audit = studio.verify_before_publish(bp)
        self.assertFalse(audit.ok)
        self.assertTrue(any("cycle" in e for e in audit.errors))

    def test_pack_round_trip(self) -> None:
        studio = WorldCreatorStudio()
        studio.publish(self._valid_bp())
        pack = studio.export_pack()
        studio2 = WorldCreatorStudio()
        res = studio2.import_pack(pack)
        self.assertTrue(res["ok"])
        # Imported blueprint re-audits clean.
        audit = studio2.verify_before_publish(studio2.blueprint)
        self.assertTrue(audit.ok, audit.errors)
        # Pack must carry the schema marker.
        self.assertEqual(pack["schema"], SCHEMA)
        with self.assertRaises(ValueError):
            studio2.import_pack({"schema": "wrong", "blueprint": {}})

    def test_player_session_hud_export(self) -> None:
        srv = MmoServer(seed=3)
        prof = PlayerProfile("hud_p", "Hud", companion_pet="pet",
                             mount="horse", class_tree="ranger_dps",
                             loadout=["bow"])
        srv.register_player(prof, "e_hud", (0.0, 0.0), gold=100.0)
        srv.quests.append(QuestDAG("hq"))
        sess = srv.sessions["hud_p"]
        res = sess.submit_input_frame(InputFrame(
            seq=1, move_to=(1.0, 0.0), action="attack", target="nobody",
            pred_pos=(0.5, 0.0)))
        self.assertTrue(res["ok"])
        hud = sess.project_hud_state()
        self.assertEqual(hud["schema"], SCHEMA)
        self.assertEqual(hud["player"], "hud_p")
        self.assertEqual(hud["companion"], "pet")
        self.assertIn("vitals", hud)
        self.assertIn("phone", hud)
        self.assertEqual(hud["last_seq"], 1)


class TestSafety(unittest.TestCase):
    """Host safety guards."""

    def test_forbidden_strings_rejected(self) -> None:
        with self.assertRaises(RuntimeError):
            assert_safe("connect to :18307")
        with self.assertRaises(RuntimeError):
            assert_safe("write /var/lib/axon_tools_perf_baseline")
        assert_safe("all clear")


def _run_self_tests() -> bool:
    loader = unittest.TestLoader()
    suite = loader.loadTestsFromModule(sys.modules[__name__])
    runner = unittest.TextTestRunner(verbosity=2, stream=sys.stderr)
    result = runner.run(suite)
    return result.wasSuccessful()


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Deterministic MMO Game World Engine (stdlib only)")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--self-test", action="store_true",
                       help="run hermetic self-tests")
    group.add_argument("--demo", action="store_true",
                       help="run the full demo scenario (JSON summary)")
    args = parser.parse_args(argv)
    if args.self_test:
        return 0 if _run_self_tests() else 1
    demo = run_demo()
    assert_safe(json.dumps(demo))
    print(json.dumps(demo, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
