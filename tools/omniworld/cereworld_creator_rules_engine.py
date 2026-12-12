#!/usr/bin/env python3
"""CereWorld No-Code Creator Trigger Rules Engine (`When X -> Do Y`).

Allows World Owners, Admins, and Contributors to author data-driven game rules
without writing code (like UEFN / Roblox visual event triggers):
  - Triggers: `on_enter_zone`, `on_defeat_boss`, `on_finish_lap`,
              `on_interact_npc`, `on_loot_pickup`, `on_chat_keyword`
  - Actions:  `grant_xp`, `spawn_loot`, `show_toast`, `play_sfx`,
              `unlock_badge`, `teleport_zone`

Features:
  - Seeded starter rules for `aethergate_frontier`, `sunset_speedway`, `zen_sanctuary`.
  - Server-enforced RBAC (`owner`, `admin`, `contributor` -> 200; `member`/`moderator` -> 403).
  - Full HTML/XSS escaping, Merkle hashing, atomic JSON persistence, and deterministic
    `evaluate_event(world_id, trigger, payload)` returning ordered actions to execute.

Strictly CPU/GPU-0 only. Hard-refuses GPU-1 tokens and frozen baseline files.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import html
import json
import re
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

SCHEMA = "cereworld.creator_rules.v1"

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
CREATOR_RULE_ROLES: frozenset[str] = frozenset({"owner", "admin", "contributor"})

VALID_TRIGGERS: tuple[str, ...] = (
    "on_enter_zone",
    "on_defeat_boss",
    "on_finish_lap",
    "on_interact_npc",
    "on_loot_pickup",
    "on_chat_keyword",
)
VALID_ACTIONS: tuple[str, ...] = (
    "grant_xp",
    "spawn_loot",
    "show_toast",
    "play_sfx",
    "unlock_badge",
    "teleport_zone",
)


class CreatorRulesSafetyError(ValueError):
    """Raised when forbidden GPU-1 tokens or frozen baseline paths are passed."""


def assert_safe_text(text: str) -> str:
    low = str(text or "").lower()
    for tok in FORBIDDEN_GPU1_TOKENS:
        if tok in low:
            raise CreatorRulesSafetyError(f"Refusing forbidden GPU-1 token {tok!r}")
    return str(text or "")


def assert_safe_path(p: Path) -> Path:
    s = str(p)
    assert_safe_text(s)
    if p.name in FROZEN_BASELINES:
        raise CreatorRulesSafetyError(f"Refusing frozen baseline file {s!r}")
    return p


def _merkle_id(obj: Any) -> str:
    raw = json.dumps(obj, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:16]


def _make_rule(
    rule_id: str,
    world_id: str,
    name: str,
    trigger: str,
    condition_value: str,
    action: str,
    action_value: str,
    *,
    creator_id: str = "@cklaus",
    enabled: bool = True,
) -> dict[str, Any]:
    rec = {
        "rule_id": rule_id,
        "world_id": world_id,
        "name": name,
        "trigger": trigger,
        "condition_value": condition_value,
        "action": action,
        "action_value": action_value,
        "enabled": bool(enabled),
        "creator_id": creator_id,
    }
    rec["merkle_id"] = _merkle_id(rec)
    return rec


DEFAULT_WORLD_RULES: dict[str, list[dict[str, Any]]] = {
    "aethergate_frontier": [
        _make_rule(
            "rule_af_boss_loot", "aethergate_frontier",
            "Obsidian Boss Legendary Drop", "on_defeat_boss", "warden",
            "spawn_loot", "legendary:Dawnbreaker Relic",
        ),
        _make_rule(
            "rule_af_obs_xp", "aethergate_frontier",
            "Observatory Discovery Bonus", "on_enter_zone", "observatory",
            "grant_xp", "250",
        ),
    ],
    "sunset_speedway": [
        _make_rule(
            "rule_ss_lap_toast", "sunset_speedway",
            "Lap Complete Fanfare", "on_finish_lap", "",
            "show_toast", "CHECKERED FLAG! Lap recorded on Speedway Leaderboard!",
        ),
        _make_rule(
            "rule_ss_lap_badge", "sunset_speedway",
            "Apex Lap Badge", "on_finish_lap", "",
            "unlock_badge", "speedway_apex_driver",
        ),
    ],
    "zen_sanctuary": [
        _make_rule(
            "rule_zs_shrine_xp", "zen_sanctuary",
            "Shrine Meditation Harmony", "on_enter_zone", "sanctum",
            "grant_xp", "150",
        ),
        _make_rule(
            "rule_zs_npc_chime", "zen_sanctuary",
            "Abbot Greeting Bell", "on_interact_npc", "haruto",
            "play_sfx", "level_up",
        ),
    ],
}


class CreatorRulesStore:
    def __init__(self, state_dir: Path | None = None) -> None:
        self.state_dir = assert_safe_path(Path(state_dir or DEFAULT_STATE_DIR))
        self.state_dir.mkdir(parents=True, exist_ok=True)
        self.rules_path = assert_safe_path(self.state_dir / "world_creator_rules.json")
        self._lock = threading.Lock()
        self.custom_rules: dict[str, list[dict[str, Any]]] = self._load()

    def _load(self) -> dict[str, list[dict[str, Any]]]:
        if self.rules_path.exists():
            try:
                raw = json.loads(self.rules_path.read_text(encoding="utf-8"))
                if isinstance(raw, dict):
                    return {str(k): list(v) for k, v in raw.items() if isinstance(v, list)}
            except (OSError, ValueError):
                pass
        return {}

    def _save_locked(self) -> None:
        assert_safe_path(self.rules_path)
        tmp = self.rules_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(self.custom_rules, indent=2, sort_keys=True), encoding="utf-8")
        tmp.replace(self.rules_path)

    def _rules_for_world_locked(self, wid: str) -> list[dict[str, Any]]:
        if wid in self.custom_rules:
            return copy.deepcopy(self.custom_rules[wid])
        return copy.deepcopy(DEFAULT_WORLD_RULES.get(wid, []))

    def list_rules(self, world_id: str) -> dict[str, Any]:
        wid = assert_safe_text(str(world_id or "aethergate_frontier").strip() or "aethergate_frontier")
        with self._lock:
            rules = self._rules_for_world_locked(wid)
        return {
            "ok": True,
            "schema": SCHEMA,
            "world_id": wid,
            "total": len(rules),
            "rules": rules,
            "valid_triggers": list(VALID_TRIGGERS),
            "valid_actions": list(VALID_ACTIONS),
        }

    def create_rule(
        self,
        world_id: str,
        spec: dict[str, Any],
        *,
        actor_id: str = "@cklaus",
        actor_role: str = "owner",
    ) -> dict[str, Any]:
        role = str(actor_role or "member").strip().lower()
        if role not in CREATOR_RULE_ROLES:
            return {"ok": False, "status": 403, "error": "creator_role_required"}
        assert_safe_text(json.dumps(spec, sort_keys=True))
        wid = assert_safe_text(str(world_id or "aethergate_frontier").strip() or "aethergate_frontier")

        raw_name = str(spec.get("name") or "").strip()[:64]
        if len(raw_name) < 2:
            return {"ok": False, "status": 400, "error": "name_too_short"}
        trig = str(spec.get("trigger") or "").strip().lower()
        if trig not in VALID_TRIGGERS:
            return {"ok": False, "status": 400, "error": f"invalid_trigger:{trig}"}
        act = str(spec.get("action") or "").strip().lower()
        if act not in VALID_ACTIONS:
            return {"ok": False, "status": 400, "error": f"invalid_action:{act}"}

        safe_name = html.escape(raw_name, quote=True)
        cond_val = html.escape(str(spec.get("condition_value") or "").strip()[:80], quote=True)
        act_val = html.escape(str(spec.get("action_value") or "").strip()[:140], quote=True)
        safe_actor = html.escape(str(actor_id or "@creator").strip()[:40], quote=True)
        slug = re.sub(r"[^a-z0-9]+", "_", raw_name.lower()).strip("_")[:20] or "rule"
        nonce = hashlib.sha256(f"{wid}:{raw_name}:{time.time_ns()}".encode("utf-8")).hexdigest()[:6]
        rule_id = f"rule_{slug}_{nonce}"

        rec = _make_rule(
            rule_id, wid, safe_name, trig, cond_val, act, act_val,
            creator_id=safe_actor, enabled=bool(spec.get("enabled", True)),
        )
        with self._lock:
            cur = self._rules_for_world_locked(wid)
            cur.append(rec)
            self.custom_rules[wid] = cur
            self._save_locked()
        return {"ok": True, "status": 200, "world_id": wid, "rule": rec}

    def delete_rule(
        self,
        world_id: str,
        rule_id: str,
        *,
        actor_role: str = "owner",
    ) -> dict[str, Any]:
        role = str(actor_role or "member").strip().lower()
        if role not in CREATOR_RULE_ROLES:
            return {"ok": False, "status": 403, "error": "creator_role_required"}
        wid = assert_safe_text(str(world_id or "aethergate_frontier").strip() or "aethergate_frontier")
        with self._lock:
            cur = self._rules_for_world_locked(wid)
            kept = [r for r in cur if r.get("rule_id") != rule_id]
            if len(kept) == len(cur):
                return {"ok": False, "status": 404, "error": "rule_not_found"}
            self.custom_rules[wid] = kept
            self._save_locked()
        return {"ok": True, "status": 200, "world_id": wid, "deleted_rule_id": rule_id}

    def evaluate_event(
        self,
        world_id: str,
        trigger: str,
        payload: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        wid = assert_safe_text(str(world_id or "aethergate_frontier").strip() or "aethergate_frontier")
        trig = str(trigger or "").strip().lower()
        pay = payload if isinstance(payload, dict) else {}
        haystack = json.dumps(pay, sort_keys=True).lower()
        matched: list[dict[str, Any]] = []
        with self._lock:
            rules = self._rules_for_world_locked(wid)
        for r in rules:
            if not r.get("enabled", True) or r.get("trigger") != trig:
                continue
            cond = str(r.get("condition_value") or "").strip().lower()
            if cond and cond not in haystack:
                continue
            matched.append({
                "rule_id": r["rule_id"],
                "rule_name": r["name"],
                "action": r["action"],
                "action_value": r["action_value"],
            })
        return {
            "ok": True,
            "world_id": wid,
            "trigger": trig,
            "matched_count": len(matched),
            "actions": matched,
        }


_SINGLETON: CreatorRulesStore | None = None


def get_creator_rules_store() -> CreatorRulesStore:
    global _SINGLETON
    if _SINGLETON is None:
        _SINGLETON = CreatorRulesStore()
    return _SINGLETON


# ---------------------------------------------------------------------------
# Hard Self-Test (WrongAcc == 0)
# ---------------------------------------------------------------------------

def run_self_test() -> dict[str, Any]:
    wrong_acc = 0
    checks: dict[str, bool] = {}

    # 1. GPU-1 and frozen baseline refusal
    gpu1_ok = base_ok = False
    try:
        assert_safe_text("trigger on cuda:1 cere-t4")
    except CreatorRulesSafetyError:
        gpu1_ok = True
    try:
        assert_safe_path(Path("/var/lib/axon-forge/telemetry/trainbench_baseline.json"))
    except CreatorRulesSafetyError:
        base_ok = True
    checks["gpu1_and_baseline_refused"] = gpu1_ok and base_ok
    if not checks["gpu1_and_baseline_refused"]:
        wrong_acc += 1

    with tempfile.TemporaryDirectory(prefix="cere_rules_") as td:
        st = CreatorRulesStore(Path(td))
        # 2. Seeded rules across all 3 worlds + event evaluation
        ev_boss = st.evaluate_event("aethergate_frontier", "on_defeat_boss", {"boss": "Obsidian Warden"})
        ev_lap = st.evaluate_event("sunset_speedway", "on_finish_lap", {"lap": 1})
        checks["seeded_rules_and_eval_ok"] = (
            ev_boss["matched_count"] == 1 and ev_boss["actions"][0]["action"] == "spawn_loot"
            and ev_lap["matched_count"] == 2
        )
        if not checks["seeded_rules_and_eval_ok"]:
            wrong_acc += 1

        # 3. RBAC + XSS escaping + reload persistence + deletion
        r_deny = st.create_rule(
            "aethergate_frontier",
            {"name": "Hack", "trigger": "on_chat_keyword", "action": "grant_xp", "action_value": "9999"},
            actor_role="member",
        )
        r_ok = st.create_rule(
            "aethergate_frontier",
            {
                "name": "<script>Secret</script> Greeting",
                "trigger": "on_chat_keyword",
                "condition_value": "aether",
                "action": "show_toast",
                "action_value": "Hidden shrine unlocked!",
            },
            actor_id="@cklaus",
            actor_role="contributor",
        )
        st2 = CreatorRulesStore(Path(td))
        ev_kw = st2.evaluate_event("aethergate_frontier", "on_chat_keyword", {"text": "Praise the Aether!"})
        rid = r_ok["rule"]["rule_id"] if r_ok.get("ok") else ""
        d_deny = st2.delete_rule("aethergate_frontier", rid, actor_role="member")
        d_ok = st2.delete_rule("aethergate_frontier", rid, actor_role="owner")
        st3 = CreatorRulesStore(Path(td))
        ev_after = st3.evaluate_event("aethergate_frontier", "on_chat_keyword", {"text": "Praise the Aether!"})
        checks["rbac_xss_persistence_and_delete_ok"] = (
            (not r_deny["ok"]) and r_deny["status"] == 403
            and r_ok["ok"] and "<script>" not in r_ok["rule"]["name"]
            and ev_kw["matched_count"] == 1
            and (not d_deny["ok"]) and d_deny["status"] == 403
            and d_ok["ok"]
            and ev_after["matched_count"] == 0
        )
        if not checks["rbac_xss_persistence_and_delete_ok"]:
            wrong_acc += 1

    return {
        "schema": SCHEMA,
        "self_test_pass": wrong_acc == 0,
        "WrongAcc": wrong_acc,
        "checks": checks,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="CereWorld No-Code Creator Trigger Rules Engine")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        res = run_self_test()
        print(json.dumps(res, indent=2))
        return 0 if res["self_test_pass"] else 1
    ap.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
