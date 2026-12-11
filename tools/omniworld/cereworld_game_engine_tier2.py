#!/usr/bin/env python3
"""CereWorld Game Engine — Tier 2 Gameplay Depth, Multiplayer Netcode & Persistence (GPU 0 / CPU ONLY).

Implements 3 production multiplayer & gameplay subsystems:
  1. Deterministic Gameplay Systems & Hot-Reloadable Sandboxed Rules (`GameplayRulesSandbox`):
     - Combat/hitbox resolution (stamina, armor mitigation, crit, knockback, deterministic HP clamping)
     - Conservation-enforced Inventory & Crafting (exact ingredient deduction, zero item duping)
     - Quest DAG (`locked -> active -> completed` with prerequisites & reward grants)
     - Branching NPC Dialogue state machine with persistent relationship affinity
     - Live declarative JSON rule hot-reload preserving active player state (rejects forbidden tokens/negative costs)
  2. Authoritative Multiplayer Netcode (`AuthoritativeNetcodeServer` + `PredictiveClient`):
     - Tick-stamped input commands, client-side immediate prediction, server authoritative tick resolution
     - Exact client reconciliation & rollback replaying unacknowledged inputs deterministically
     - Spatial interest management (room + radius culling) measuring bandwidth reduction
  3. Instant Merkle Save/Load, Deterministic Input-Log Replays & Async Room Streaming
     (`MerkleSaveReplayManager`, `AsyncRoomStreamer`):
     - Save/load any world state keyed by SHA-256 Merkle hash
     - Compact input-log replay reproducing the exact final Merkle hash bit-for-bit
     - Async portal/room neighbor pre-loading & distant-room eviction under a strict memory budget

HARD SAFETY: GPU 0 / CPU ONLY. Unconditionally refuses GPU-1 (`cuda:1`, `gpu1`,
`cere-t4`, `:18307`, `:18308`, `prod-t4`), frozen baselines, and Holdout-B paths.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Sequence

SCHEMA = "axon.omniworld.game_engine_tier2/1"

FORBIDDEN_GPU1_TOKENS: tuple[str, ...] = (
    "cuda:1", "gpu1", "gpu-1", "cere-t4", ":18307", ":18308", "prod-t4", "cuda1",
)
FROZEN_BASELINES: frozenset[str] = frozenset({
    "trainbench_baseline.json",
    "trainbench_track_b_baseline.json",
    "axon_tools_perf_baseline.json",
})
_HOLDOUT_B_RE = re.compile(r"holdout[\s_-]*b(?![a-z0-9])", re.IGNORECASE)
_FORBIDDEN_RULE_TOKENS: tuple[str, ...] = ("__import__", "eval(", "exec(", "os.system", "subprocess", "cuda:1", "cere-t4")


class Tier2SafetyError(ValueError):
    """Raised when a forbidden GPU-1, frozen baseline, Holdout-B, or unsafe rule target is passed."""


def assert_safe_device(device: str) -> str:
    low = str(device).strip().lower()
    for tok in FORBIDDEN_GPU1_TOKENS:
        if tok in low:
            raise Tier2SafetyError(f"Refusing forbidden GPU-1 device {device!r} (matched {tok!r})")
    if low.startswith("cuda:") and low != "cuda:0":
        raise Tier2SafetyError(f"Only cuda:0 or cpu is permitted, got {device!r}")
    return device


def assert_safe_path(path: Path) -> Path:
    p = Path(path)
    p_str = str(p)
    low = p_str.lower()
    for tok in FORBIDDEN_GPU1_TOKENS:
        if tok in low:
            raise Tier2SafetyError(f"Refusing GPU-1 / prod-t4 path {p_str!r}")
    if p.name in FROZEN_BASELINES:
        raise Tier2SafetyError(f"Refusing frozen baseline {p.name!r}")
    if _HOLDOUT_B_RE.search(p_str):
        raise Tier2SafetyError(f"Refusing Holdout-B path {p_str!r}")
    return p


def _sha256_json(obj: Any) -> str:
    raw = json.dumps(obj, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


# ---------------------------------------------------------------------------
# 1. Deterministic Gameplay Systems & Hot-Reloadable Sandboxed Rules
# ---------------------------------------------------------------------------

@dataclass
class ActorState:
    actor_id: str
    hp: float = 100.0
    max_hp: float = 100.0
    stamina: float = 100.0
    armor: float = 10.0
    gold: float = 50.0
    inventory: dict[str, int] = field(default_factory=dict)
    affinity: dict[str, float] = field(default_factory=dict)


@dataclass
class QuestNode:
    quest_id: str
    title: str
    prerequisites: list[str]
    objective_item: str
    objective_count: int
    reward_gold: float
    reward_item: str | None = None
    status: str = "locked"  # locked | active | completed


class GameplayRulesSandbox:
    """Deterministic sandboxed gameplay rules with zero-dupe crafting, Quest DAG, NPC dialogue, and live hot-reload."""

    def __init__(self) -> None:
        self.rules: dict[str, Any] = {
            "version": 1,
            "base_attack_damage": 24.0,
            "attack_stamina_cost": 15.0,
            "crit_multiplier": 1.5,
            "recipes": {
                "emerald_blade": {"inputs": {"emerald_shard": 2, "obsidian_ingot": 1}, "output_qty": 1},
                "healing_tonic": {"inputs": {"emerald_shard": 1}, "output_qty": 2},
            },
            "dialogue": {
                "melete": {
                    "greet": {
                        "text": "Welcome to the Sanctum. Seeking the Arena portal?",
                        "options": {
                            "ask_portal": {"next": "portal_hint", "affinity_delta": 0.15},
                            "offer_shard": {"next": "blessing", "affinity_delta": 0.35},
                        },
                    },
                    "portal_hint": {"text": "Keep your energy above 60 before stepping through.", "options": {}},
                    "blessing": {"text": "May your blade stay balanced.", "options": {}},
                }
            },
        }
        self.actors: dict[str, ActorState] = {}
        self.quests: dict[str, QuestNode] = {}
        self.dialogue_node: dict[tuple[str, str], str] = {}

    def register_actor(self, actor: ActorState) -> None:
        self.actors[actor.actor_id] = actor

    def register_quest(self, q: QuestNode) -> None:
        self.quests[q.quest_id] = q
        self._refresh_quest_unlocks()

    def _refresh_quest_unlocks(self) -> None:
        for q in self.quests.values():
            if q.status == "locked":
                if all(self.quests.get(pre) and self.quests[pre].status == "completed" for pre in q.prerequisites):
                    q.status = "active"

    def resolve_attack(self, attacker_id: str, defender_id: str, *, crit: bool = False) -> dict[str, Any]:
        atk = self.actors[attacker_id]
        dfn = self.actors[defender_id]
        cost = float(self.rules["attack_stamina_cost"])
        if atk.stamina < cost:
            return {"hit": False, "reason": "insufficient_stamina", "defender_hp": dfn.hp}
        atk.stamina = round(atk.stamina - cost, 4)
        raw = float(self.rules["base_attack_damage"]) * (float(self.rules["crit_multiplier"]) if crit else 1.0)
        mitigated = max(1.0, raw * (100.0 / (100.0 + max(0.0, dfn.armor))))
        dfn.hp = round(max(0.0, dfn.hp - mitigated), 4)
        return {
            "hit": True,
            "damage": round(mitigated, 4),
            "crit": bool(crit),
            "attacker_stamina": atk.stamina,
            "defender_hp": dfn.hp,
            "knockback_m": 1.6 if crit else 0.7,
        }

    def craft(self, actor_id: str, recipe_id: str) -> dict[str, Any]:
        actor = self.actors[actor_id]
        rec = self.rules["recipes"].get(recipe_id)
        if rec is None:
            raise KeyError(f"unknown recipe {recipe_id!r}")
        inputs: dict[str, int] = rec["inputs"]
        # Strict atomic check — zero partial deduction or item duping
        for item, qty in inputs.items():
            if int(qty) <= 0:
                raise Tier2SafetyError(f"non-positive recipe qty for {item!r}")
            if actor.inventory.get(item, 0) < int(qty):
                return {"ok": False, "reason": f"missing_ingredient:{item}", "inventory": dict(actor.inventory)}
        for item, qty in inputs.items():
            actor.inventory[item] -= int(qty)
            if actor.inventory[item] == 0:
                del actor.inventory[item]
        out_qty = int(rec["output_qty"])
        actor.inventory[recipe_id] = actor.inventory.get(recipe_id, 0) + out_qty
        return {"ok": True, "crafted": recipe_id, "qty": out_qty, "inventory": dict(actor.inventory)}

    def complete_quest(self, actor_id: str, quest_id: str) -> dict[str, Any]:
        actor = self.actors[actor_id]
        q = self.quests[quest_id]
        if q.status != "active":
            return {"ok": False, "reason": f"quest_not_active:{q.status}"}
        if actor.inventory.get(q.objective_item, 0) < q.objective_count:
            return {"ok": False, "reason": "objective_incomplete"}
        q.status = "completed"
        actor.gold = round(actor.gold + q.reward_gold, 4)
        if q.reward_item:
            actor.inventory[q.reward_item] = actor.inventory.get(q.reward_item, 0) + 1
        self._refresh_quest_unlocks()
        return {"ok": True, "quest_id": quest_id, "gold": actor.gold, "unlocked": [k for k, v in self.quests.items() if v.status == "active"]}

    def talk_npc(self, actor_id: str, npc_id: str, choice: str | None = None) -> dict[str, Any]:
        actor = self.actors[actor_id]
        tree = self.rules["dialogue"][npc_id]
        cur_node = self.dialogue_node.get((actor_id, npc_id), "greet")
        if choice is not None:
            opts = tree[cur_node].get("options", {})
            if choice not in opts:
                raise KeyError(f"invalid dialogue choice {choice!r} at node {cur_node!r}")
            edge = opts[choice]
            cur_node = edge["next"]
            self.dialogue_node[(actor_id, npc_id)] = cur_node
            actor.affinity[npc_id] = round(actor.affinity.get(npc_id, 0.0) + float(edge.get("affinity_delta", 0.0)), 4)
        return {
            "npc_id": npc_id,
            "node": cur_node,
            "text": tree[cur_node]["text"],
            "affinity": actor.affinity.get(npc_id, 0.0),
        }

    def hot_reload_rules(self, patch_json: str) -> dict[str, Any]:
        """Validate and hot-reload declarative gameplay rules without resetting live actors or quests."""
        low = patch_json.lower()
        for tok in _FORBIDDEN_RULE_TOKENS:
            if tok in low:
                raise Tier2SafetyError(f"Refusing unsafe rule token {tok!r} during hot-reload")
        patch = json.loads(patch_json)
        if not isinstance(patch, dict):
            raise Tier2SafetyError("Rule patch must be a JSON object")
        for key in ("base_attack_damage", "attack_stamina_cost", "crit_multiplier"):
            if key in patch and float(patch[key]) <= 0.0:
                raise Tier2SafetyError(f"Rule {key!r} must be positive")
        if "recipes" in patch:
            for rname, rdef in patch["recipes"].items():
                if int(rdef.get("output_qty", 0)) <= 0 or not rdef.get("inputs"):
                    raise Tier2SafetyError(f"Invalid recipe {rname!r}")
                for iname, iqty in rdef["inputs"].items():
                    if int(iqty) <= 0:
                        raise Tier2SafetyError(f"Invalid ingredient qty for {iname!r}")
        self.rules.update(patch)
        self.rules["version"] = int(self.rules.get("version", 1)) + 1
        return {"ok": True, "version": self.rules["version"], "live_actors_preserved": len(self.actors)}


# ---------------------------------------------------------------------------
# 2. Authoritative Multiplayer Netcode (Prediction + Rollback + Interest Culling)
# ---------------------------------------------------------------------------

@dataclass
class InputCmd:
    seq: int
    tick: int
    move_xz: tuple[float, float]
    action: str = ""


def _integrate_player(pos: list[float], cmd: InputCmd, dt: float = 1.0 / 60.0, speed: float = 6.0) -> list[float]:
    mx, mz = float(cmd.move_xz[0]), float(cmd.move_xz[1])
    mag = math.hypot(mx, mz)
    if mag > 1.0:
        mx /= mag
        mz /= mag
    mult = 1.8 if cmd.action == "dash" else 1.0
    return [
        round(pos[0] + mx * speed * mult * dt, 6),
        round(pos[1], 6),
        round(pos[2] + mz * speed * mult * dt, 6),
    ]


class AuthoritativeNetcodeServer:
    """Server-authoritative tick simulation with spatial interest management (room + radius culling)."""

    def __init__(self, dt: float = 1.0 / 60.0) -> None:
        self.dt = float(dt)
        self.tick: int = 0
        self.entities: dict[str, dict[str, Any]] = {}
        self.last_ack_seq: dict[str, int] = {}

    def spawn_entity(self, eid: str, room_id: str, pos: Sequence[float]) -> None:
        self.entities[eid] = {"eid": eid, "room_id": room_id, "pos": [round(float(v), 6) for v in pos]}

    def apply_client_input(self, client_id: str, cmd: InputCmd, *, knockback_xz: tuple[float, float] = (0.0, 0.0)) -> dict[str, Any]:
        ent = self.entities[client_id]
        pos = _integrate_player(ent["pos"], cmd, dt=self.dt)
        pos[0] = round(pos[0] + float(knockback_xz[0]), 6)
        pos[2] = round(pos[2] + float(knockback_xz[1]), 6)
        ent["pos"] = pos
        self.last_ack_seq[client_id] = cmd.seq
        self.tick += 1
        return {"tick": self.tick, "ack_seq": cmd.seq, "pos": list(pos)}

    def snapshot_for_client(self, client_id: str, *, interest_radius: float = 15.0) -> dict[str, Any]:
        """Filter entity snapshot to same room and within interest_radius for minimal bandwidth."""
        me = self.entities[client_id]
        my_room = me["room_id"]
        mx, _, mz = me["pos"]
        visible: dict[str, Any] = {}
        for eid, ent in sorted(self.entities.items()):
            if ent["room_id"] != my_room:
                continue
            ex, _, ez = ent["pos"]
            if math.hypot(ex - mx, ez - mz) <= interest_radius:
                visible[eid] = {"pos": list(ent["pos"]), "room_id": ent["room_id"]}
        total = max(1, len(self.entities))
        return {
            "tick": self.tick,
            "ack_seq": self.last_ack_seq.get(client_id, 0),
            "entities": visible,
            "visible_count": len(visible),
            "total_entities": len(self.entities),
            "cull_ratio": round(1.0 - (len(visible) / total), 4),
        }


class PredictiveClient:
    """Immediate local input prediction with deterministic server-ack reconciliation & rollback."""

    def __init__(self, client_id: str, start_pos: Sequence[float], dt: float = 1.0 / 60.0) -> None:
        self.client_id = client_id
        self.dt = float(dt)
        self.pos: list[float] = [round(float(v), 6) for v in start_pos]
        self.pending_inputs: list[InputCmd] = []
        self.reconciliations: int = 0

    def predict(self, cmd: InputCmd) -> list[float]:
        self.pos = _integrate_player(self.pos, cmd, dt=self.dt)
        self.pending_inputs.append(cmd)
        return list(self.pos)

    def reconcile(self, server_snapshot: dict[str, Any]) -> dict[str, Any]:
        ack = int(server_snapshot["ack_seq"])
        auth_pos = list(server_snapshot["entities"][self.client_id]["pos"])
        # Drop acknowledged inputs, then replay all unacknowledged commands from authoritative position
        remaining = [c for c in self.pending_inputs if c.seq > ack]
        replayed = list(auth_pos)
        for cmd in remaining:
            replayed = _integrate_player(replayed, cmd, dt=self.dt)
        err = math.hypot(replayed[0] - self.pos[0], replayed[2] - self.pos[2])
        if err > 1e-6:
            self.reconciliations += 1
        self.pos = replayed
        self.pending_inputs = remaining
        return {
            "pos": list(self.pos),
            "correction_m": round(err, 6),
            "replayed_cmds": len(remaining),
            "reconciliations": self.reconciliations,
        }


# ---------------------------------------------------------------------------
# 3. Merkle Save/Load, Deterministic Input-Log Replays & Async Room Streaming
# ---------------------------------------------------------------------------

class MerkleSaveReplayManager:
    """Instant Merkle-hashed snapshots + deterministic bit-exact input-log replay."""

    def __init__(self) -> None:
        self.snapshots: dict[str, dict[str, Any]] = {}
        self.input_log: list[dict[str, Any]] = []

    def merkle_hash(self, state: dict[str, Any]) -> str:
        return _sha256_json(state)

    def save_checkpoint(self, state: dict[str, Any]) -> str:
        snap = copy.deepcopy(state)
        h = self.merkle_hash(snap)
        self.snapshots[h] = snap
        return h

    def load_checkpoint(self, merkle_hash: str) -> dict[str, Any]:
        if merkle_hash not in self.snapshots:
            raise KeyError(f"unknown merkle checkpoint {merkle_hash!r}")
        return copy.deepcopy(self.snapshots[merkle_hash])

    def step_and_record(self, state: dict[str, Any], cmd: InputCmd) -> dict[str, Any]:
        self.input_log.append(asdict(cmd))
        state["pos"] = _integrate_player(state["pos"], cmd)
        state["tick"] = int(state.get("tick", 0)) + 1
        return state

    def replay(self, initial_state: dict[str, Any], log: Sequence[dict[str, Any]]) -> tuple[dict[str, Any], str]:
        st = copy.deepcopy(initial_state)
        for entry in log:
            cmd = InputCmd(
                seq=int(entry["seq"]),
                tick=int(entry["tick"]),
                move_xz=(float(entry["move_xz"][0]), float(entry["move_xz"][1])),
                action=str(entry.get("action", "")),
            )
            st["pos"] = _integrate_player(st["pos"], cmd)
            st["tick"] = int(st.get("tick", 0)) + 1
        return st, self.merkle_hash(st)


class AsyncRoomStreamer:
    """Pre-loads adjacent portal-connected rooms and evicts distant rooms within a strict memory budget."""

    def __init__(
        self,
        adjacency: dict[str, list[str]],
        room_mb: dict[str, float],
        budget_mb: float = 128.0,
    ) -> None:
        self.adjacency = {k: list(v) for k, v in adjacency.items()}
        self.room_mb = {k: float(v) for k, v in room_mb.items()}
        self.budget_mb = float(budget_mb)
        self.loaded: set[str] = set()

    @property
    def used_mb(self) -> float:
        return round(sum(self.room_mb.get(r, 0.0) for r in self.loaded), 2)

    def update_player_room(self, active_room: str) -> dict[str, Any]:
        neighbors = self.adjacency.get(active_room, [])
        desired = [active_room] + [n for n in neighbors if n != active_room]
        # Evict rooms not in desired set first
        evicted: list[str] = []
        for r in sorted(list(self.loaded)):
            if r not in desired:
                self.loaded.remove(r)
                evicted.append(r)
        # Load active room + neighbors within budget
        loaded_now: list[str] = []
        for r in desired:
            if r in self.loaded:
                continue
            cost = self.room_mb.get(r, 0.0)
            if self.used_mb + cost <= self.budget_mb or r == active_room:
                self.loaded.add(r)
                loaded_now.append(r)
        return {
            "active_room": active_room,
            "loaded_rooms": sorted(self.loaded),
            "loaded_now": loaded_now,
            "evicted": evicted,
            "used_mb": self.used_mb,
            "budget_mb": self.budget_mb,
        }


# ---------------------------------------------------------------------------
# Self-Test & CLI
# ---------------------------------------------------------------------------

def run_self_test() -> dict[str, Any]:
    checks: dict[str, bool] = {}

    # (a) GPU-1 / frozen baseline / Holdout-B safety refusal
    r_gpu1 = r_base = r_hold = r_rule = False
    try:
        assert_safe_device("cuda:1")
    except Tier2SafetyError:
        r_gpu1 = True
    try:
        assert_safe_path(Path("/var/lib/axon-forge/telemetry/trainbench_baseline.json"))
    except Tier2SafetyError:
        r_base = True
    try:
        assert_safe_path(Path("/tmp/holdout_b_replay.json"))
    except Tier2SafetyError:
        r_hold = True
    try:
        GameplayRulesSandbox().hot_reload_rules('{"base_attack_damage": -5}')
    except Tier2SafetyError:
        r_rule = True
    checks["gpu1_and_baseline_refused"] = bool(r_gpu1 and r_base and r_hold and r_rule)

    # (b) Gameplay combat, zero-dupe crafting, Quest DAG, NPC dialogue, and live hot-reload
    sb = GameplayRulesSandbox()
    sb.register_actor(ActorState("hero", hp=100.0, stamina=100.0, armor=15.0, gold=50.0, inventory={"emerald_shard": 2, "obsidian_ingot": 1}))
    sb.register_actor(ActorState("golem", hp=100.0, stamina=80.0, armor=25.0))
    sb.register_quest(QuestNode("q1_forge", "Forge Emerald Blade", [], "emerald_blade", 1, 75.0, "arena_key"))
    sb.register_quest(QuestNode("q2_arena", "Enter Arena", ["q1_forge"], "arena_key", 1, 120.0))

    atk = sb.resolve_attack("hero", "golem", crit=True)
    c_ok = sb.craft("hero", "emerald_blade")
    c_dupe = sb.craft("hero", "emerald_blade")  # Must fail: ingredients consumed!
    q1 = sb.complete_quest("hero", "q1_forge")
    dlg = sb.talk_npc("hero", "melete", "offer_shard")
    hr = sb.hot_reload_rules('{"base_attack_damage": 30.0}')
    checks["gameplay_combat_crafting_quests_hotreload_ok"] = bool(
        atk["hit"] and atk["defender_hp"] < 100.0
        and c_ok["ok"] and sb.actors["hero"].inventory.get("emerald_blade") == 1
        and not c_dupe["ok"]
        and q1["ok"] and sb.quests["q2_arena"].status == "active"
        and dlg["affinity"] > 0.3
        and hr["ok"] and hr["live_actors_preserved"] == 2
        and sb.actors["hero"].gold == 125.0
    )

    # (c) Authoritative netcode prediction + rollback reconciliation + spatial interest culling
    srv = AuthoritativeNetcodeServer(dt=1.0 / 60.0)
    srv.spawn_entity("p1", "room_arena", (0.0, 0.0, 0.0))
    srv.spawn_entity("npc_near", "room_arena", (4.0, 0.0, 2.0))
    srv.spawn_entity("npc_far_room", "room_market", (2.0, 0.0, 0.0))
    srv.spawn_entity("npc_far_dist", "room_arena", (45.0, 0.0, 0.0))

    cli = PredictiveClient("p1", (0.0, 0.0, 0.0), dt=1.0 / 60.0)
    cmds = [
        InputCmd(1, 1, (1.0, 0.0)),
        InputCmd(2, 2, (1.0, 0.0), "dash"),
        InputCmd(3, 3, (0.0, 1.0)),
    ]
    for c in cmds:
        cli.predict(c)
    # Server applies cmd 1 with a surprise external knockback (+0.5m X), acking seq=1
    srv.apply_client_input("p1", cmds[0], knockback_xz=(0.5, 0.0))
    snap1 = srv.snapshot_for_client("p1", interest_radius=15.0)
    rec1 = cli.reconcile(snap1)
    # Server finishes cmds 2 and 3; client reconciles -> must match server position EXACTLY!
    srv.apply_client_input("p1", cmds[1])
    srv.apply_client_input("p1", cmds[2])
    snap3 = srv.snapshot_for_client("p1", interest_radius=15.0)
    rec3 = cli.reconcile(snap3)
    checks["netcode_prediction_rollback_and_interest_culling_ok"] = bool(
        rec1["correction_m"] > 0.45
        and rec1["replayed_cmds"] == 2
        and rec3["pos"] == srv.entities["p1"]["pos"]
        and snap1["visible_count"] == 2
        and snap1["cull_ratio"] == 0.5
        and "npc_far_room" not in snap1["entities"]
        and "npc_far_dist" not in snap1["entities"]
    )

    # (d) Merkle save/load + bit-exact input-log replay + async room streaming
    mgr = MerkleSaveReplayManager()
    init_state = {"tick": 0, "pos": [0.0, 0.0, 0.0], "room": "room_sanctum"}
    h0 = mgr.save_checkpoint(init_state)
    live = copy.deepcopy(init_state)
    for c in cmds:
        mgr.step_and_record(live, c)
    h_final = mgr.merkle_hash(live)
    reloaded = mgr.load_checkpoint(h0)
    replayed_state, h_replay = mgr.replay(reloaded, mgr.input_log)

    streamer = AsyncRoomStreamer(
        adjacency={
            "room_sanctum": ["room_arena", "room_market"],
            "room_arena": ["room_sanctum", "room_observatory"],
            "room_observatory": ["room_arena"],
            "room_market": ["room_sanctum"],
        },
        room_mb={"room_sanctum": 36.0, "room_arena": 42.0, "room_observatory": 38.0, "room_market": 34.0},
        budget_mb=128.0,
    )
    st1 = streamer.update_player_room("room_sanctum")
    st2 = streamer.update_player_room("room_observatory")
    checks["merkle_save_load_deterministic_replay_and_streaming_ok"] = bool(
        mgr.merkle_hash(reloaded) == h0
        and h_replay == h_final
        and replayed_state == live
        and "room_arena" in st1["loaded_rooms"]
        and "room_market" in st2["evicted"]
        and st2["used_mb"] <= 128.0
    )

    wrong_acc = sum(1 for ok in checks.values() if not ok)
    return {
        "schema": SCHEMA,
        "self_test_pass": wrong_acc == 0,
        "WrongAcc": wrong_acc,
        "replay_merkle": h_replay[:16],
        "netcode_cull_ratio": snap1["cull_ratio"],
        "checks": checks,
    }


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="CereWorld Game Engine Tier-2 Gameplay, Netcode & Persistence")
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
