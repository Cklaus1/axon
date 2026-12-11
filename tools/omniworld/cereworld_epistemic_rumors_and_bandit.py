#!/usr/bin/env python3
"""CereWorld: Epistemic Rumor-Propagation & Signed Faction-Reputation Engine + Contextual Asset Bandit (GPU 0 / CPU ONLY).

Implements 2 clean, causal multi-agent & optimization systems:
  1. `EpistemicRumorReputationEngine` (Witness-Gated Gossip, Fleeing-Courier Propagation,
     Interception, Hop-Decay/Exaggeration, Signed Faction-Alliance Matrix, & Market Rumor Shocks):
     - Zero telepathy: events with zero witnesses produce zero beliefs anywhere.
     - Physical propagation: fleeing survivors / couriers carry `BeliefPacket`s across connected
       towns; intercepting a courier stops delivery completely so distant towns stay unaware.
     - Signed alliance matrix (`alliance[town_faction][victim_faction] in [-1.0, +1.0]`):
       allied towns turn `hostile_bounty` (`gates_locked=True`), rival enemy towns turn
       `welcome_champion` (discounts + recruitment), neutral towns turn `cautious_neutral`.
     - Cross-domain market shock hook: towns react to war/shortage rumors as they arrive, before
       unnotified distant hubs react.
  2. `ContextualAssetBandit` (Contextual Thompson-Sampling Bandit for Layer-B Asset Generation):
     - Beta(alpha, beta) posteriors per `(asset_context, arm)` across `z_image_turbo`,
       `flux2_klein_4b`, and `sdxl_turbo` with warm-start owner prior + 12% exploration floor.
     - Learns per-context specialization (e.g. `z_image_turbo` for portraits/live-action,
       `flux2_klein_4b` for hard-surface weapon icons) and logs pairwise preferences to DPO JSONL.

HARD SAFETY: GPU 0 / CPU ONLY. Unconditionally refuses GPU-1 (`cuda:1`, `gpu1`, `cere-t4`,
`:18307`, `:18308`, `prod-t4`), frozen baselines, and Holdout-B paths.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import re
import tempfile
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Sequence

import numpy as np

SCHEMA = "axon.omniworld.epistemic_rumors_and_bandit/1"

FORBIDDEN_GPU1_TOKENS: tuple[str, ...] = (
    "cuda:1", "gpu1", "gpu-1", "cere-t4", ":18307", ":18308", "prod-t4", "cuda1",
)
FROZEN_BASELINES: frozenset[str] = frozenset({
    "trainbench_baseline.json",
    "trainbench_track_b_baseline.json",
    "axon_tools_perf_baseline.json",
})
_HOLDOUT_B_RE = re.compile(r"holdout[\s_-]*b(?![a-z0-9])", re.IGNORECASE)


class EpistemicSafetyError(ValueError):
    """Raised when a forbidden GPU-1, frozen baseline, or Holdout-B target is passed."""


def assert_safe_device(device: str) -> str:
    low = str(device).strip().lower()
    for tok in FORBIDDEN_GPU1_TOKENS:
        if tok in low:
            raise EpistemicSafetyError(f"Refusing forbidden GPU-1 device {device!r} (matched {tok!r})")
    if low.startswith("cuda:") and low != "cuda:0":
        raise EpistemicSafetyError(f"Only cuda:0 or cpu is permitted, got {device!r}")
    return device


def assert_safe_path(path: Path) -> Path:
    p = Path(path)
    p_str = str(p)
    low = p_str.lower()
    for tok in FORBIDDEN_GPU1_TOKENS:
        if tok in low:
            raise EpistemicSafetyError(f"Refusing GPU-1 / prod-t4 path {p_str!r}")
    if p.name in FROZEN_BASELINES:
        raise EpistemicSafetyError(f"Refusing frozen baseline {p.name!r}")
    if _HOLDOUT_B_RE.search(p_str):
        raise EpistemicSafetyError(f"Refusing Holdout-B path {p_str!r}")
    return p


def _sha256_json(obj: Any) -> str:
    raw = json.dumps(obj, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


# ---------------------------------------------------------------------------
# 1. Epistemic Rumor-Propagation & Signed Faction-Reputation Engine
# ---------------------------------------------------------------------------

@dataclass
class BeliefPacket:
    claim_id: str
    actor_id: str
    event_kind: str  # massacre | caravan_saved | vault_robbery | war_shortage
    victim_faction: str
    origin_town: str
    severity: float  # [-1.0 = horrific crime/betrayal, +1.0 = heroic aid]
    certainty: float = 1.0
    hops: int = 0
    exaggeration_factor: float = 1.0
    evidence_hash: str = ""

    def finalize(self) -> "BeliefPacket":
        payload = {
            "claim_id": self.claim_id,
            "actor_id": self.actor_id,
            "event_kind": self.event_kind,
            "victim_faction": self.victim_faction,
            "origin_town": self.origin_town,
            "severity": round(float(self.severity), 4),
        }
        self.evidence_hash = _sha256_json(payload)
        return self


@dataclass
class CourierInTransit:
    courier_id: str
    packet: BeliefPacket
    from_town: str
    to_town: str
    eta_s: float
    intercepted: bool = False
    delivered: bool = False


class EpistemicRumorReputationEngine:
    """Witness-gated belief propagation with courier interception, hop decay/exaggeration, and signed alliances."""

    def __init__(
        self,
        *,
        town_factions: dict[str, str],
        town_links: dict[str, list[tuple[str, float]]],
        alliance_matrix: dict[str, dict[str, float]],
        max_hops: int = 3,
    ) -> None:
        self.town_factions = dict(town_factions)
        self.town_links = {k: list(v) for k, v in town_links.items()}
        self.alliance_matrix = {k: dict(v) for k, v in alliance_matrix.items()}
        self.max_hops = max(1, int(max_hops))
        self.town_beliefs: dict[str, dict[str, BeliefPacket]] = {t: {} for t in town_factions}
        self.witness_packets: dict[str, list[BeliefPacket]] = {}
        self.couriers: dict[str, CourierInTransit] = {}
        self._seq: int = 0

    def record_event(
        self,
        *,
        actor_id: str,
        event_kind: str,
        origin_town: str,
        victim_faction: str,
        severity: float,
        witnesses: Sequence[str],
    ) -> list[BeliefPacket]:
        """Witness-gated capture: zero witnesses -> zero packets -> zero telepathic awareness."""
        if not witnesses:
            return []
        self._seq += 1
        claim_id = f"claim_{self._seq}_{origin_town}_{event_kind}"
        sev = float(np.clip(severity, -1.0, 1.0))
        created: list[BeliefPacket] = []
        for w in witnesses:
            pkt = BeliefPacket(
                claim_id=claim_id,
                actor_id=str(actor_id),
                event_kind=str(event_kind),
                victim_faction=str(victim_faction),
                origin_town=str(origin_town),
                severity=sev,
                certainty=1.0,
                hops=0,
                exaggeration_factor=1.0,
            ).finalize()
            self.witness_packets.setdefault(str(w), []).append(pkt)
            created.append(pkt)
        # Origin town witnesses immediately hold the first-hand claim
        self.town_beliefs.setdefault(origin_town, {})[claim_id] = copy.deepcopy(created[0])
        return created

    def dispatch_courier(
        self,
        *,
        courier_id: str,
        packet: BeliefPacket,
        from_town: str,
        to_town: str,
        travel_time_s: float,
    ) -> CourierInTransit:
        c = CourierInTransit(
            courier_id=str(courier_id),
            packet=copy.deepcopy(packet),
            from_town=str(from_town),
            to_town=str(to_town),
            eta_s=max(0.0, float(travel_time_s)),
        )
        self.couriers[c.courier_id] = c
        return c

    def intercept_courier(self, courier_id: str) -> dict[str, Any]:
        c = self.couriers.get(courier_id)
        if c is None:
            return {"ok": False, "reason": "unknown_courier"}
        if c.delivered:
            return {"ok": False, "reason": "already_delivered"}
        c.intercepted = True
        return {"ok": True, "courier_id": courier_id, "stopped_before_town": c.to_town}

    def step_time(self, dt_s: float, *, auto_forward: bool = False) -> dict[str, Any]:
        """Advance in-transit couriers; deliver unintercepted packets with hop decay and exaggeration."""
        dt = max(0.0, float(dt_s))
        delivered_events: list[dict[str, Any]] = []
        new_forwards: list[CourierInTransit] = []

        for cid, c in sorted(self.couriers.items()):
            if c.intercepted or c.delivered:
                continue
            c.eta_s -= dt
            if c.eta_s <= 1e-9:
                c.delivered = True
                arrived = copy.deepcopy(c.packet)
                arrived.hops += 1
                arrived.certainty = round(max(0.1, arrived.certainty * 0.85), 4)
                arrived.exaggeration_factor = round(min(1.6, arrived.exaggeration_factor * 1.15), 4)
                bucket = self.town_beliefs.setdefault(c.to_town, {})
                existing = bucket.get(arrived.claim_id)
                if existing is None or arrived.certainty > existing.certainty:
                    bucket[arrived.claim_id] = arrived
                delivered_events.append({
                    "courier_id": cid,
                    "to_town": c.to_town,
                    "claim_id": arrived.claim_id,
                    "hops": arrived.hops,
                    "certainty": arrived.certainty,
                    "exaggeration_factor": arrived.exaggeration_factor,
                })
                if auto_forward and arrived.hops < self.max_hops:
                    for nxt_town, link_t in self.town_links.get(c.to_town, ()):
                        if nxt_town != c.from_town and arrived.claim_id not in self.town_beliefs.get(nxt_town, {}):
                            self._seq += 1
                            new_forwards.append(CourierInTransit(
                                courier_id=f"fwd_{self._seq}_{c.to_town}_{nxt_town}",
                                packet=copy.deepcopy(arrived),
                                from_town=c.to_town,
                                to_town=nxt_town,
                                eta_s=max(0.1, float(link_t)),
                            ))

        for nf in new_forwards:
            self.couriers[nf.courier_id] = nf
        return {"delivered_count": len(delivered_events), "delivered": delivered_events, "forwarded": len(new_forwards)}

    def evaluate_town_stance(self, town_id: str, actor_id: str) -> dict[str, Any]:
        """Evaluate town stance strictly from beliefs held locally × signed faction alliance matrix."""
        town_fac = self.town_factions[town_id]
        beliefs = [b for b in self.town_beliefs.get(town_id, {}).values() if b.actor_id == actor_id]
        eff_rep = 0.0
        for b in beliefs:
            ally = float(self.alliance_matrix.get(town_fac, {}).get(b.victim_faction, 0.0))
            # Positive severity * positive alliance -> welcomed; negative massacre * negative enemy alliance -> celebrated!
            eff_rep += b.severity * b.certainty * ally * b.exaggeration_factor
        eff_rep = round(eff_rep, 4)

        if not beliefs:
            stance = "unaware_neutral"
            gates_locked = False
            price_mult = 1.0
            recruit_offer = False
        elif eff_rep <= -0.35:
            stance = "hostile_bounty"
            gates_locked = True
            price_mult = 2.0
            recruit_offer = False
        elif eff_rep >= 0.35:
            stance = "welcome_champion"
            gates_locked = False
            price_mult = 0.75
            recruit_offer = True
        else:
            stance = "cautious_neutral"
            gates_locked = False
            price_mult = 1.15
            recruit_offer = False

        return {
            "town_id": town_id,
            "town_faction": town_fac,
            "actor_id": actor_id,
            "beliefs_known": len(beliefs),
            "effective_reputation": eff_rep,
            "stance": stance,
            "gates_locked": gates_locked,
            "price_mult": price_mult,
            "recruit_offer": recruit_offer,
        }

    def town_market_price_multiplier(self, town_id: str, commodity: str = "medicine") -> float:
        """Cross-domain economy shock: war/massacre/shortage rumors spike local commodity prices before distant hubs hear."""
        mult = 1.0
        for b in self.town_beliefs.get(town_id, {}).values():
            if b.event_kind in ("massacre", "war_shortage"):
                mult += 0.35 * b.certainty * abs(b.severity)
            elif b.event_kind == "caravan_saved":
                mult -= 0.10 * b.certainty
        return round(max(0.6, min(3.0, mult)), 4)


# ---------------------------------------------------------------------------
# 2. Contextual Thompson-Sampling Asset Bandit (Z-Image vs FLUX.2-klein vs SDXL)
# ---------------------------------------------------------------------------

class ContextualAssetBandit:
    """Contextual Thompson-Sampling Beta(alpha, beta) bandit with exploration floor & DPO taste logging."""

    ARMS: tuple[str, ...] = ("z_image_turbo", "flux2_klein_4b", "sdxl_turbo")
    DEFAULT_CONTEXTS: tuple[str, ...] = ("character_portrait", "environment_cinema", "weapon_icon", "ui_emblem")

    def __init__(self, *, exploration_floor: float = 0.12) -> None:
        self.exploration_floor = float(np.clip(exploration_floor, 0.0, 0.5))
        # Warm-start Beta(alpha, beta) priors incorporating owner preference on character/cinema
        self.posteriors: dict[str, dict[str, list[float]]] = {}
        for ctx in self.DEFAULT_CONTEXTS:
            self.posteriors[ctx] = {
                "z_image_turbo": [2.2, 1.0] if ctx in ("character_portrait", "environment_cinema") else [1.2, 1.0],
                "flux2_klein_4b": [1.5, 1.0],
                "sdxl_turbo": [1.0, 1.5],
            }

    def _ensure_ctx(self, context: str) -> dict[str, list[float]]:
        if context not in self.posteriors:
            self.posteriors[context] = {arm: [1.0, 1.0] for arm in self.ARMS}
        return self.posteriors[context]

    def select_arm(self, context: str, *, rng: np.random.Generator | None = None) -> dict[str, Any]:
        g = rng if rng is not None else np.random.default_rng()
        arms = self._ensure_ctx(context)
        if float(g.random()) < self.exploration_floor:
            chosen = self.ARMS[int(g.integers(0, len(self.ARMS)))]
            return {"context": context, "arm": chosen, "mode": "explore", "sampled_scores": {}}
        scores = {arm: round(float(g.beta(ab[0], ab[1])), 5) for arm, ab in arms.items()}
        chosen = max(scores.items(), key=lambda kv: kv[1])[0]
        return {"context": context, "arm": chosen, "mode": "exploit", "sampled_scores": scores}

    def record_feedback(
        self,
        *,
        context: str,
        chosen_arm: str,
        rejected_arm: str | None = None,
        reward_01: float = 1.0,
        dpo_path: Path | None = None,
    ) -> dict[str, Any]:
        if dpo_path is not None:
            assert_safe_path(dpo_path)
        arms = self._ensure_ctx(context)
        r = float(np.clip(reward_01, 0.0, 1.0))
        arms[chosen_arm][0] += r
        arms[chosen_arm][1] += (1.0 - r)
        if rejected_arm and rejected_arm in arms and rejected_arm != chosen_arm:
            arms[rejected_arm][1] += r
        if dpo_path is not None and rejected_arm:
            dpo_path.parent.mkdir(parents=True, exist_ok=True)
            row = {
                "schema": "axon.omniworld.taste_dpo/1",
                "ts_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "source": "contextual_asset_bandit",
                "context": context,
                "chosen_model": chosen_arm,
                "rejected_model": rejected_arm,
                "reward_01": r,
            }
            with dpo_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(row) + "\n")
        return {"ok": True, "context": context, "posterior_means": self.posterior_means(context)}

    def posterior_means(self, context: str) -> dict[str, float]:
        arms = self._ensure_ctx(context)
        return {arm: round(ab[0] / (ab[0] + ab[1]), 4) for arm, ab in arms.items()}

    def best_arm(self, context: str) -> str:
        means = self.posterior_means(context)
        return max(means.items(), key=lambda kv: kv[1])[0]


# ---------------------------------------------------------------------------
# Self-Test & CLI
# ---------------------------------------------------------------------------

def run_self_test() -> dict[str, Any]:
    checks: dict[str, bool] = {}

    # (a) GPU-1 / frozen baseline / Holdout-B safety refusal
    r_gpu1 = r_base = r_hold = False
    try:
        assert_safe_device("cuda:1")
    except EpistemicSafetyError:
        r_gpu1 = True
    try:
        assert_safe_path(Path("/var/lib/axon-forge/telemetry/trainbench_baseline.json"))
    except EpistemicSafetyError:
        r_base = True
    try:
        assert_safe_path(Path("/tmp/holdout_b_dpo.jsonl"))
    except EpistemicSafetyError:
        r_hold = True
    checks["gpu1_and_baseline_refused"] = bool(r_gpu1 and r_base and r_hold)

    town_factions = {
        "town_a": "iron_guild",
        "town_b_ally": "sun_order",
        "town_c_rival": "obsidian_syndicate",
        "town_d_distant": "free_port",
    }
    town_links = {
        "town_a": [("town_b_ally", 10.0), ("town_c_rival", 10.0)],
        "town_b_ally": [("town_a", 10.0)],
        "town_c_rival": [("town_a", 10.0)],
        "town_d_distant": [],
    }
    alliance = {
        "iron_guild": {"iron_guild": 1.0, "sun_order": 0.85, "obsidian_syndicate": -0.85, "free_port": 0.0},
        "sun_order": {"iron_guild": 0.85, "sun_order": 1.0, "obsidian_syndicate": -0.8, "free_port": 0.1},
        "obsidian_syndicate": {"iron_guild": -0.85, "sun_order": -0.8, "obsidian_syndicate": 1.0, "free_port": 0.0},
        "free_port": {"iron_guild": 0.0, "sun_order": 0.1, "obsidian_syndicate": 0.0, "free_port": 1.0},
    }

    # (b) Zero witnesses -> zero telepathy!
    eng0 = EpistemicRumorReputationEngine(town_factions=town_factions, town_links=town_links, alliance_matrix=alliance)
    pkts0 = eng0.record_event(actor_id="raider", event_kind="massacre", origin_town="town_a", victim_faction="iron_guild", severity=-1.0, witnesses=[])
    st_b0 = eng0.evaluate_town_stance("town_b_ally", "raider")
    checks["zero_witnesses_means_zero_telepathy"] = bool(len(pkts0) == 0 and st_b0["stance"] == "unaware_neutral" and st_b0["beliefs_known"] == 0)

    # (c) Intercepted fleeing courier prevents rumor from ever reaching Town B!
    eng1 = EpistemicRumorReputationEngine(town_factions=town_factions, town_links=town_links, alliance_matrix=alliance)
    pkts1 = eng1.record_event(actor_id="raider", event_kind="massacre", origin_town="town_a", victim_faction="iron_guild", severity=-1.0, witnesses=["villager_1"])
    eng1.dispatch_courier(courier_id="runner_1", packet=pkts1[0], from_town="town_a", to_town="town_b_ally", travel_time_s=10.0)
    eng1.step_time(4.0)
    inter = eng1.intercept_courier("runner_1")
    eng1.step_time(20.0)
    st_b1 = eng1.evaluate_town_stance("town_b_ally", "raider")
    checks["intercepted_courier_prevents_rumor"] = bool(inter["ok"] and st_b1["stance"] == "unaware_neutral" and st_b1["beliefs_known"] == 0)

    # (d) Unintercepted couriers reach Allied Town B (hostile_bounty + market spike) & Rival Town C (welcome_champion!) while Distant Town D stays unaware!
    eng2 = EpistemicRumorReputationEngine(town_factions=town_factions, town_links=town_links, alliance_matrix=alliance)
    pkts2 = eng2.record_event(actor_id="raider", event_kind="massacre", origin_town="town_a", victim_faction="iron_guild", severity=-1.0, witnesses=["esc_1", "esc_2"])
    eng2.dispatch_courier(courier_id="c_ally", packet=pkts2[0], from_town="town_a", to_town="town_b_ally", travel_time_s=8.0)
    eng2.dispatch_courier(courier_id="c_rival", packet=pkts2[1], from_town="town_a", to_town="town_c_rival", travel_time_s=8.0)
    step_res = eng2.step_time(10.0)
    st_ally = eng2.evaluate_town_stance("town_b_ally", "raider")
    st_rival = eng2.evaluate_town_stance("town_c_rival", "raider")
    st_dist = eng2.evaluate_town_stance("town_d_distant", "raider")
    mkt_ally = eng2.town_market_price_multiplier("town_b_ally")
    mkt_dist = eng2.town_market_price_multiplier("town_d_distant")
    checks["signed_alliance_reactions_and_market_shock"] = bool(
        step_res["delivered_count"] == 2
        and st_ally["stance"] == "hostile_bounty" and st_ally["gates_locked"]
        and st_rival["stance"] == "welcome_champion" and st_rival["recruit_offer"] and st_rival["price_mult"] < 1.0
        and st_dist["stance"] == "unaware_neutral"
        and mkt_ally > mkt_dist
    )

    # (e) Contextual Asset Bandit learns per-context specialization (Z-Image portraits vs FLUX.2 weapons) + DPO JSONL
    rng = np.random.default_rng(42)
    bandit = ContextualAssetBandit(exploration_floor=0.12)
    with tempfile.TemporaryDirectory(prefix="cere_bandit_test_") as tmpd:
        dpo_file = Path(tmpd) / "taste_dpo.jsonl"
        for _ in range(30):
            bandit.record_feedback(context="character_portrait", chosen_arm="z_image_turbo", rejected_arm="flux2_klein_4b", reward_01=1.0, dpo_path=dpo_file)
            bandit.record_feedback(context="weapon_icon", chosen_arm="flux2_klein_4b", rejected_arm="z_image_turbo", reward_01=1.0, dpo_path=dpo_file)
        best_p = bandit.best_arm("character_portrait")
        best_w = bandit.best_arm("weapon_icon")
        sel = bandit.select_arm("character_portrait", rng=rng)
        lines = dpo_file.read_text(encoding="utf-8").strip().splitlines()
        checks["contextual_bandit_learns_per_context_specialization"] = bool(
            best_p == "z_image_turbo"
            and best_w == "flux2_klein_4b"
            and sel["arm"] in bandit.ARMS
            and len(lines) == 60
        )

    wrong_acc = sum(1 for ok in checks.values() if not ok)
    return {
        "schema": SCHEMA,
        "self_test_pass": wrong_acc == 0,
        "WrongAcc": wrong_acc,
        "allied_stance": st_ally["stance"],
        "rival_stance": st_rival["stance"],
        "portrait_best_arm": best_p,
        "weapon_best_arm": best_w,
        "checks": checks,
    }


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="CereWorld Epistemic Rumor-Reputation Engine & Contextual Asset Bandit")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args(argv)
    if args.self_test:
        out = run_self_test()
        print(json.dumps(out, indent=2))
        return 0 if out["self_test_pass"] else 1
    print(json.dumps({"schema": SCHEMA, "ok": True, "hint": "pass --self-test"}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
