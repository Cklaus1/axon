#!/usr/bin/env python3
"""Cere OmniWorld — Phase 2 multi-hardware trajectory harvester.

Harvests multi-episode, multi-seed, multi-policy aligned ``(SymWorld, DynWorld,
SenseWorld)`` ``OmniTick`` episodes across the three Cere OmniWorld worlds and
emits TWO synchronized training outputs into ``--out-dir``:

  * ``omniworld_trajectories.jsonl`` — raw aligned ``(episode_id, world_mode,
    step, action, tick, next_tick)`` transitions for neural ``DynWorld +
    SenseWorld`` training.  Each record carries the current ``OmniTick`` state,
    the action that produced it, the exact next-tick JSON, and the
    ``(sym_state, dyn_entities, sense_cues)`` deltas a next-tick predictor is
    trained against.
  * ``omniworld_qwen4_graft_records.jsonl`` — ``Qwen4-35B-A3B`` CereSynth-
    compatible *specialist-graft* JSONL records mapping
    ``(current OmniTick + action) -> exact next-tick JSON + symbolic invariants
    + blocky entity deltas + sense cues``.  These feed the RTX PRO 6000 288E
    graft plan prepared by ``omniworld_graft_trainer.py``.

This module is **CPU-only / GPU-free** by design: it never imports torch, so it
runs unattended on the AMD train box without contending with any GPU workload.

Safety rules (CERE policy, enforced here):
  * NEVER touches GPU 1 (``cere-t4.service``, ``:18307``, ``:18308``, ``cuda:1``)
    — there is no GPU code path at all in this file.
  * NEVER writes the frozen baseline files under ``/var/lib/axon-forge/telemetry``
    (``axon_tools_perf_baseline.json``, ``trainbench_baseline.json``,
    ``trainbench_track_b_baseline.json``).  ``--out-dir`` may not point at a
    forbidden host string, and the manifest is written atomically.
  * ``--self-test`` is 100% hermetic: it runs inside a ``tempfile`` directory,
    points telemetry at a guaranteed-fallback dir, and touches no host
    ``/var/lib/axon-forge`` or NAS path.

Usage:
  omniworld_phase2_harvester.py --self-test
  omniworld_phase2_harvester.py --out-dir .artifacts/omniworld_phase2 \
      --episodes-per-world 3 --steps-per-episode 48 --seed 42 --workers 4
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

# ---------------------------------------------------------------------------
# sys.path-safe import of the Phase-1 OmniTick engine
# ---------------------------------------------------------------------------
_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

from omniworld_studio import (  # noqa: E402
    MODES,
    OmniWorldSim,
    TelemetryIngest,
    SYMBOLIC_OPCODES,
)

# ---------------------------------------------------------------------------
# Constants & safety
# ---------------------------------------------------------------------------

REPO_ROOT = _HERE.parents[2]

# Forbidden GPU-1 / t4 endpoint strings: never appear in an output path.
FORBIDDEN_HOST_STRINGS = ("cere-t4.service", ":18307", ":18308", "cuda:1", "gpu1")

# Frozen baseline files under the host telemetry dir that this tool must NEVER
# write.  We only ever *read* telemetry leaderboards; baselines are off-limits.
FROZEN_BASELINE_NAMES = (
    "axon_tools_perf_baseline.json",
    "trainbench_baseline.json",
    "trainbench_track_b_baseline.json",
)

TRAJ_FILENAME = "omniworld_trajectories.jsonl"
GRAFT_FILENAME = "omniworld_qwen4_graft_records.jsonl"
MANIFEST_FILENAME = "omniworld_harvest_manifest.json"

PROMPT_STYLE = "omniworld_tick"
TARGET_MODEL = "Qwen4-35B-A3B"
CERESYNTH_TOPOLOGY = {"layers": 40, "experts": 288, "top_k": 8, "d_model": 2048}

# Scripted game policies.  Each is a deterministic function of (tick, player
# state snapshot) -> an action string the _GameWorld understands.
GAME_POLICIES = ("explorer", "builder", "coin_hunter", "dodger")

# Deterministic DOM/layout/state-machine fallback for the ui_ux world when
# Playwright is unavailable (or --use-playwright is not passed).  Explores
# happy paths + error recovery + responsive viewport transitions.
UIUX_VIEWPORTS = ("desktop", "tablet", "mobile")
UIUX_STATES = ("login", "dashboard", "editor", "deploy")


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _finite_frame(frame: dict) -> bool:
    """True iff every dynamic entity coordinate is finite (DynWorld sanity)."""
    for ent in frame.get("dyn_entities", []):
        for key in ("pos", "vel", "scale"):
            for v in ent.get(key, []):
                if not math.isfinite(float(v)):
                    return False
    return True


def _assert_out_dir_safe(out_dir: Path) -> None:
    low = str(out_dir).lower()
    for bad in FORBIDDEN_HOST_STRINGS:
        if bad.lower() in low:
            raise SystemExit(
                f"refusing output path {out_dir!r}: contains forbidden GPU-1 "
                f"endpoint string {bad!r}")


def _atomic_write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=1, sort_keys=True), encoding="utf-8")
    tmp.replace(path)


# ---------------------------------------------------------------------------
# Deterministic world-state encoder (SymWorld + DynWorld + SenseWorld features)
# ---------------------------------------------------------------------------

def _round(v: Any, nd: int = 3) -> Any:
    try:
        return round(float(v), nd)
    except (TypeError, ValueError):
        return v


def _state_encoder_payload(frame: dict) -> dict:
    """Deterministic compact state vector for the neural next-tick predictor.

    The neural world-model consumes a fixed, cheap feature vector derived from
    the full OmniTick: SymWorld invariants, a DynWorld pose signature (the
    player/avatar + a bounded entity count), and a SenseWorld cue signature.  The
    encoder is pure and order-stable so harvested records replay exactly.
    """
    sym = frame.get("sym_state", {}) or {}
    inv = sym.get("invariants", {}) or {}
    sense = frame.get("sense_cues", {}) or {}
    ents = frame.get("dyn_entities", []) or []

    # DynWorld: track the primary avatar and summarize the scene.
    avatar = next((e for e in ents if e.get("kind") == "blocky_avatar"), None)
    pos = [_round(v) for v in (avatar.get("pos", [0.0, 0.0, 0.0]) if avatar else [0, 0, 0])]
    vel = [_round(v) for v in (avatar.get("vel", [0.0, 0.0, 0.0]) if avatar else [0, 0, 0])]
    scene_hash = _sha256_text(json.dumps(
        {e.get("id"): e.get("pos") for e in ents}, sort_keys=True, default=str))[:12]

    # SenseWorld: deterministic cue signature (sfx multiset + mood + intensity).
    sfx = sorted(sense.get("sfx", []) or [])
    mood = str(sense.get("music_mood", "") or "")
    intensity = _round(sense.get("music_intensity", 0.0), 3)

    return {
        "opcode": sym.get("opcode"),
        "active_node": sym.get("active_node"),
        "dom_hash": sym.get("code_diff_or_dom_hash"),
        "invariants": {k: _round(v) for k, v in sorted(inv.items())},
        "avatar_pos": pos,
        "avatar_vel": vel,
        "n_entities": len(ents),
        "scene_hash": scene_hash,
        "sfx": sfx,
        "mood": mood,
        "music_intensity": intensity,
    }


def _feature_vector(payload: dict, feat_dim: int) -> list[float]:
    """Flatten a state payload into a fixed-length float vector for the model.

    Used by the graft trainer; kept here so the harvested record schema and the
    training featurization cannot drift apart.
    """
    feats: list[float] = []
    inv = payload["invariants"]
    for k in ("tests_passed", "tests_failed", "layout_overlaps", "contrast_failures",
              "latency_ms", "clicks", "hp", "score", "inventory", "quests_done"):
        feats.append(float(inv.get(k, 0.0)))
    feats.extend(float(v) for v in payload["avatar_pos"])
    feats.extend(float(v) for v in payload["avatar_vel"])
    feats.append(float(payload["n_entities"]))
    feats.append(float(payload["music_intensity"]))
    # opcode as stable small int (deterministic SHA-256 bucket, not PYTHONHASHSEED-salted).
    feats.append(float(int(hashlib.sha256(str(payload.get("opcode", "")).encode("utf-8")).hexdigest()[:8], 16) % 7))
    feats.append(float(len(inv)))
    # Pad/truncate to feat_dim.
    while len(feats) < feat_dim:
        feats.append(0.0)
    return feats[:feat_dim]


# ---------------------------------------------------------------------------
# Telemetry workload profiles (coding world) — deterministic, host-safe
# ---------------------------------------------------------------------------

def _telemetry_profile(seed: int) -> dict:
    """A deterministic randomized module/kernel workload profile for coding.

    Mirrors the shape of a real Axon telemetry run (module distribution, kernel
    pass-rate, spill density) without reading any host file.  When live
    telemetry *is* present the real leaderboards feed the towers directly via
    ``TelemetryIngest``; this profile only characterizes the workload shape for
    the manifest and the graft records.
    """
    rng = random.Random(f"coding-profile|{seed}")
    modules = ["gelu", "rmsnorm", "swiglu", "flash_attn", "mamba2_mix", "gdn_scan",
               "moe_router", "kv_cache", "vocab_head", "rope_rot", "conv1d", "silu"]
    n_mod = rng.randint(4, len(modules))
    chosen = rng.sample(modules, n_mod)
    return {
        "module_count": n_mod,
        "modules": chosen,
        "pass_rate": round(0.55 + 0.4 * rng.random(), 3),
        "spill_density": round(rng.random(), 3),
        "spec_decode": rng.random() < 0.4,
    }


# ---------------------------------------------------------------------------
# ui_ux DOM/layout/state-machine fallback simulator (deterministic)
# ---------------------------------------------------------------------------

def _uiux_dom_fallback(state_idx: int, tick: int, seed: int) -> dict:
    """Deterministic DOM/layout/state-machine model of the ui_ux world.

    Explores happy paths + error recovery + responsive viewport transitions.
    Returns a DOM snapshot + layout-audit descriptor.  This is a *fallback*:
    when Playwright is installed and ``--use-playwright`` is passed, the real
    crawler is preferred (see ``_maybe_drive_playwright``).
    """
    rng = random.Random(f"uiux-dom|{seed}|{tick}")
    state = UIUX_STATES[state_idx % len(UIUX_STATES)]
    viewport = UIUX_VIEWPORTS[(tick // 6 + state_idx) % len(UIUX_VIEWPORTS)]
    # Happy path: most ticks click cleanly (overlaps==0). Every 12th tick the
    # editor node trips a transient overlap fault; the recovery click clears it.
    fault = (state == "editor") and (tick % 12 == 0)
    overlaps = 2 if fault else 0
    contrast_fail = 1 if (tick % 9 == 0) else 0
    latency = round(40.0 + 90.0 * abs(math.sin(tick * 0.37)), 1)
    dom = {
        "state": state,
        "viewport": viewport,
        "nodes": ["nav", "sidebar", f"{state}-panel", "action-bar"],
        "overlap_fault": fault,
        "recovering": fault and (tick % 12 == 0),
        "audit": {
            "layout_overlaps": overlaps,
            "contrast_failures": contrast_fail,
            "latency_ms": latency,
        },
        "dom_hash": _sha256_text(f"{state}|{viewport}|{tick}")[:12],
    }
    return dom


def _maybe_drive_playwright(use_playwright: bool, state_idx: int, tick: int,
                            seed: int) -> dict | None:
    """Drive a headless Playwright crawler if installed AND explicitly enabled.

    Returns a DOM snapshot harvested from the live crawler, or ``None`` to fall
    back to the deterministic simulator.  Never raises: any Playwright failure
    degrades cleanly to the fallback so harvests are always reproducible.
    """
    if not use_playwright:
        return None
    try:
        from playwright.sync_api import sync_playwright  # type: ignore
    except Exception:
        return None
    try:
        dom = _uiux_dom_fallback(state_idx, tick, seed)  # base shape
        with sync_playwright() as pw:
            browser = pw.chromium.launch(headless=True)
            page = browser.new_page()
            page.set_content(
                f"<div data-state='{dom['state']}' data-viewport='{dom['viewport']}'></div>")
            page.wait_for_timeout(0)
            live = page.evaluate(
                "() => ({ state: document.querySelector('[data-state]').dataset.state, "
                "nodes: document.querySelectorAll('div').length })")
            browser.close()
        dom["live"] = live
        return dom
    except Exception:
        return None


# ---------------------------------------------------------------------------
# Game scripted policies (explorer / builder / coin_hunter / dodger)
# ---------------------------------------------------------------------------

def _policy_action(policy: str, tick: int, player: dict, rng: random.Random) -> str | None:
    """One deterministic scripted action for the blocky game world."""
    px, _, pz = (player.get("pos", [0, 0, 0]) + [0, 0, 0])[:3]
    hp = player.get("hp", 100)
    grounded = player.get("grounded", True)

    if policy == "explorer":
        # Sweep the map: cycle through moves, jump on a cadence.
        moves = ("up", "right", "down", "left")
        if tick % 8 == 0:
            return "jump" if grounded else moves[(tick // 8) % 4]
        return moves[(tick // 4) % 4]
    if policy == "builder":
        # Build a trail behind the player, occasionally jump an obstacle.
        if tick % 5 == 0:
            return "build"
        if tick % 11 == 0:
            return "jump" if grounded else None
        return ("right", "up", "left", "down")[tick % 4]
    if policy == "coin_hunter":
        # Greedy drift toward coins with a periodic jump.
        if tick % 9 == 0:
            return "jump" if grounded else None
        return ("right", "down", "left", "up")[tick % 4]
    if policy == "dodger":
        # Evade: move away from the high-HP frontier, jump to break contact.
        if hp < 80 and tick % 3 == 0:
            return "jump" if grounded else None
        return ("left", "down", "right", "up")[(tick + 2) % 4]
    # Fallback: idle.
    return None


def _game_player_snapshot(sim: OmniWorldSim) -> dict:
    impl = getattr(sim, "_impl", None)
    p = getattr(impl, "player", None) if impl is not None else None
    if not isinstance(p, dict):
        return {"pos": [0.0, 0.0, 0.0], "hp": 100, "grounded": True}
    return p


# ---------------------------------------------------------------------------
# Single-episode harvest
# ---------------------------------------------------------------------------

def _harvest_episode(
    mode: str,
    episode_id: str,
    seed: int,
    steps: int,
    telemetry: TelemetryIngest,
    use_playwright: bool,
    policy: str | None,
) -> dict:
    """Harvest one aligned episode of ``mode``; return trajectory + graft records.

    Uses the real ``OmniWorldSim`` so every emitted ``next_tick`` is the exact
    engine output.  Produces:
      * ``transitions``: aligned (current state, action, next_tick) rows.
      * ``graft_records``: CereSynth-compatible specialist-graft JSONL records.
    """
    sim = OmniWorldSim(mode=mode, sense_bypass=False, telemetry=telemetry)
    rng = random.Random(f"{episode_id}|{seed}")
    game_policy = policy if mode == "game" else None
    coding_profile = _telemetry_profile(seed) if mode == "coding" else None

    transitions: list[dict] = []
    graft_records: list[dict] = []
    wrong_acc_violations = 0
    opcodes_seen: set[str] = set()
    feat_dim = 40  # fixed feature width shared with the graft trainer
    inv_keys_seen: set[str] = set()

    prev_frame: dict | None = None
    prev_payload: dict | None = None
    prev_step = -1
    state_idx = 0  # ui_ux state-machine cursor

    t0 = time.perf_counter()
    for step in range(steps):
        # Choose the action that produced THIS tick.
        if mode == "game":
            player = _game_player_snapshot(sim)
            action = _policy_action(game_policy or "explorer", step, player, rng)
        elif mode == "coding":
            action = "rerun" if step % 5 == 0 else None
        else:  # ui_ux
            action = "click"
            # Drive the DOM/state-machine fallback (or live Playwright).
            _dom = _maybe_drive_playwright(use_playwright, state_idx, sim.tick, seed)
            if _dom is not None and _dom.get("overlap_fault"):
                state_idx += 1  # fault tick advances the state machine
        # Step the engine -> exact next OmniTick.
        frame = sim.step(action)
        frame.pop("_action", None)
        next_tick = frame
        if not _finite_frame(next_tick):
            raise RuntimeError(f"{episode_id}: non-finite DynWorld coords at step {step}")

        payload = _state_encoder_payload(next_tick)
        inv = (next_tick.get("sym_state", {}).get("invariants", {}) or {})
        inv_keys_seen.update(inv.keys())
        if inv.get("wrong_acc", 0) != 0:
            wrong_acc_violations += 1
        opcode = next_tick.get("sym_state", {}).get("opcode")
        if opcode in SYMBOLIC_OPCODES:
            opcodes_seen.add(opcode)

        # Sym/entity/sense deltas relative to the previous tick.
        sym_delta = _sym_delta(prev_frame, next_tick)
        entity_delta = _entity_delta(prev_frame, next_tick)
        sense_delta = _sense_delta(prev_frame, next_tick)

        transitions.append({
            "episode_id": episode_id,
            "world_mode": mode,
            "step": step,
            "action": action,
            "tick": prev_step + 1,          # current tick (pre-action)
            "next_tick": next_tick["tick"],  # exact next OmniTick number
            "state_vector": _feature_vector(payload, feat_dim),
            "opcode": opcode,
            "sym_delta": sym_delta,
            "entity_delta": entity_delta,
            "sense_delta": sense_delta,
        })

        # CereSynth-compatible specialist-graft record: (current + action) ->
        # exact next-tick JSON + symbolic invariants + entity deltas + sense.
        graft_records.append(_graft_record_for_transition(
            episode_id=episode_id, mode=mode, seed=seed, step=step,
            action=action, prev_payload=prev_payload, next_tick=next_tick,
            sym_delta=sym_delta, entity_delta=entity_delta,
            sense_delta=sense_delta, coding_profile=coding_profile,
            feat_dim=feat_dim))

        prev_frame = next_tick
        prev_payload = payload
        prev_step = next_tick["tick"]

    dt = time.perf_counter() - t0
    return {
        "mode": mode,
        "episode_id": episode_id,
        "policy": game_policy,
        "seed": seed,
        "steps": steps,
        "seconds": round(dt, 3),
        "transitions": transitions,
        "graft_records": graft_records,
        "wrong_acc_violations": wrong_acc_violations,
        "opcodes_seen": sorted(opcodes_seen),
        "invariant_keys": sorted(inv_keys_seen),
        "feat_dim": feat_dim,
    }


def _sym_delta(prev: dict | None, nxt: dict) -> dict:
    if prev is None:
        return {"opcode": None, "changed": False, "invariants": {}}
    p_sym, n_sym = prev.get("sym_state", {}), nxt.get("sym_state", {})
    p_inv = p_sym.get("invariants", {}) or {}
    n_inv = n_sym.get("invariants", {}) or {}
    changed = p_sym.get("opcode") != n_sym.get("opcode")
    inv_delta = {k: round(float(n_inv.get(k, 0.0)) - float(p_inv.get(k, 0.0)), 4)
                 for k in sorted(set(p_inv) | set(n_inv))}
    return {"opcode": n_sym.get("opcode"), "changed": changed, "invariants": inv_delta}


def _entity_delta(prev: dict | None, nxt: dict) -> dict:
    """Blocky entity deltas: created / removed / moved ids between ticks."""
    def _ids(frame):
        return {e.get("id") for e in (frame.get("dyn_entities", []) if frame else [])}
    p_ids, n_ids = _ids(prev), _ids(nxt)
    created = sorted(n_ids - p_ids)
    removed = sorted(p_ids - n_ids)
    moved = 0
    if prev is not None:
        p_pos = {e.get("id"): e.get("pos") for e in prev.get("dyn_entities", [])}
        for e in nxt.get("dyn_entities", []):
            pp = p_pos.get(e.get("id"))
            if pp is not None and pp != e.get("pos"):
                moved += 1
    return {"created": created, "removed": removed, "moved": moved,
            "n_entities": len(nxt.get("dyn_entities", []))}


def _sense_delta(prev: dict | None, nxt: dict) -> dict:
    def _sfx(frame):
        return sorted((frame.get("sense_cues", {}) or {}).get("sfx", []) or []) if frame else []
    cues = (nxt.get("sense_cues") or {})
    return {"sfx": _sfx(nxt),
            "sfx_added": sorted(set(_sfx(nxt)) - set(_sfx(prev))),
            "sfx_removed": sorted(set(_sfx(prev)) - set(_sfx(nxt))),
            "mood": str(cues.get("music_mood") or "calm_synth"),
            "music_intensity": float(cues.get("music_intensity") or 0.0)}


# ---------------------------------------------------------------------------
# CereSynth-compatible specialist-graft record
# ---------------------------------------------------------------------------

def _graft_record_for_transition(
    episode_id: str, mode: str, seed: int, step: int,
    action: str | None, prev_payload: dict | None, next_tick: dict,
    sym_delta: dict, entity_delta: dict, sense_delta: dict,
    coding_profile: dict | None, feat_dim: int,
) -> dict:
    """One ``Qwen4-35B-A3B`` CereSynth specialist-graft JSONL record.

    Schema (CereSynth-compatible): ``{task_id, domain_cluster, world_mode,
    prompt_style, formatted_prompt, teacher_solution, sample_weight,
    invariants_ok}``.  The ``teacher_solution`` is the exact next-tick JSON plus
    symbolic invariants, blocky entity deltas and sense cues — the ground-truth
    label a specialist expert is grafted to predict.
    """
    inv = (next_tick.get("sym_state", {}).get("invariants", {}) or {})
    invariants_ok = inv.get("wrong_acc", 0) == 0

    current = prev_payload or {
        "opcode": None, "active_node": "init", "dom_hash": None,
        "invariants": {}, "avatar_pos": [0, 0, 0], "avatar_vel": [0, 0, 0],
        "n_entities": 0, "scene_hash": None, "sfx": [], "mood": "",
        "music_intensity": 0.0,
    }
    next_state = _state_encoder_payload(next_tick)

    formatted_prompt = (
        f"[{PROMPT_STYLE}] world={mode} step={step} action={action!r}\n"
        f"current_tick={json.dumps(current, sort_keys=True)}\n"
        f"predict the exact next OmniTick state for {TARGET_MODEL} specialist graft."
    )
    teacher_solution = {
        "next_tick": next_tick,
        "next_state": next_state,
        "symbolic_invariants": inv,
        "entity_delta": entity_delta,
        "sense_delta": sense_delta,
        "opcode": next_tick.get("sym_state", {}).get("opcode"),
    }
    if coding_profile is not None:
        teacher_solution["coding_profile"] = coding_profile

    domain_cluster = _domain_cluster_for(mode)
    return {
        "task_id": f"{episode_id}::{mode}::{step}",
        "domain_cluster": domain_cluster,
        "world_mode": mode,
        "prompt_style": PROMPT_STYLE,
        "formatted_prompt": formatted_prompt,
        "teacher_solution": teacher_solution,
        "sample_weight": round(1.0 + 0.1 * (step % 5), 3),
        "invariants_ok": bool(invariants_ok),
    }


def _domain_cluster_for(mode: str) -> str:
    """Map a world mode to its Qwen4 graft domain cluster (16-slot plan)."""
    return {
        "coding": "coding_motion",
        "ui_ux": "ui_ux_flow",
        "game": "blocky_game",
    }[mode]


# ---------------------------------------------------------------------------
# Multi-world batch harvest (the public entry point)
# ---------------------------------------------------------------------------

def harvest_omniworld_dataset(
    out_dir: str | Path,
    episodes_per_world: int = 2,
    steps_per_episode: int = 12,
    seed: int = 42,
    workers: int = 1,
    telemetry: TelemetryIngest | None = None,
    telemetry_dir: Path | None = None,
    use_playwright: bool = False,
    modes: tuple[str, ...] = MODES,
) -> dict:
    """Harvest the 3-world aligned dataset + Qwen4 graft records into ``out_dir``.

    Writes:
      * ``omniworld_trajectories.jsonl``
      * ``omniworld_qwen4_graft_records.jsonl``
      * ``omniworld_harvest_manifest.json``

    Returns the manifest dict (also printed by the CLI).  ``--self-test`` calls
    this with a hermetic ``telemetry`` pointed at a guaranteed-fallback dir.
    """
    out_dir = Path(out_dir)
    _assert_out_dir_safe(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if telemetry is None:
        telemetry = TelemetryIngest(telemetry_dir)

    episodes_per_world = max(1, int(episodes_per_world))
    steps_per_episode = max(1, int(steps_per_episode))
    workers = max(1, int(workers))

    # Build the full job list: every (world, episode) pair.  The game world is
    # split across the 4 scripted policies so each episode gets a distinct one.
    jobs: list[tuple[str, str, str | None, int]] = []
    for mode in modes:
        for ep in range(episodes_per_world):
            episode_id = f"omni_{mode}_s{seed}_e{ep}"
            if mode == "game":
                policy = GAME_POLICIES[ep % len(GAME_POLICIES)]
            else:
                policy = None
            jobs.append((mode, episode_id, policy, seed + ep))

    t0 = time.perf_counter()
    if workers > 1 and len(jobs) > 1:
        with ThreadPoolExecutor(max_workers=workers) as ex:
            results = list(ex.map(
                lambda j: _harvest_episode(j[0], j[1], j[3], steps_per_episode,
                                           telemetry, use_playwright, j[2]),
                jobs))
    else:
        results = [_harvest_episode(j[0], j[1], j[3], steps_per_episode,
                                     telemetry, use_playwright, j[2]) for j in jobs]
    harvest_dt = time.perf_counter() - t0

    # Stream-write the two synchronized JSONL outputs.
    traj_path = out_dir / TRAJ_FILENAME
    graft_path = out_dir / GRAFT_FILENAME
    n_traj = 0
    n_graft = 0
    per_world: dict[str, dict] = {}
    total_wrong_acc_violations = 0

    with open(traj_path, "w", encoding="utf-8") as ft, \
            open(graft_path, "w", encoding="utf-8") as fg:
        for r in results:
            mode = r["mode"]
            pw = per_world.setdefault(mode, {
                "episodes": 0, "transitions": 0, "graft_records": 0,
                "wrong_acc_violations": 0, "policies": [], "opcodes_seen": set(),
            })
            pw["episodes"] += 1
            pw["transitions"] += r["steps"]
            pw["graft_records"] += len(r["graft_records"])
            pw["wrong_acc_violations"] += r["wrong_acc_violations"]
            if r["policy"]:
                pw["policies"].append(r["policy"])
            pw["opcodes_seen"].update(r["opcodes_seen"])
            total_wrong_acc_violations += r["wrong_acc_violations"]

            for tr in r["transitions"]:
                ft.write(json.dumps(tr, separators=(",", ":"), sort_keys=False) + "\n")
                n_traj += 1
            for gr in r["graft_records"]:
                fg.write(json.dumps(gr, separators=(",", ":"), sort_keys=False) + "\n")
                n_graft += 1

    # wrong_acc == 0 invariant pass rate over every harvested transition.
    total_transitions = n_traj
    inv_pass_rate = (
        1.0 - (total_wrong_acc_violations / total_transitions)
        if total_transitions else 1.0)

    manifest = {
        "kind": "cere_omniworld_phase2_harvest",
        "version": 2,
        "target_model": TARGET_MODEL,
        "ceresynth_topology": CERESYNTH_TOPOLOGY,
        "seed": seed,
        "episodes_per_world": episodes_per_world,
        "steps_per_episode": steps_per_episode,
        "workers": workers,
        "use_playwright": bool(use_playwright),
        "telemetry_source": telemetry.source,
        "counts": {
            "transitions": n_traj,
            "graft_records": n_graft,
            "episodes": len(results),
        },
        "per_world": {
            m: {
                "episodes": pw["episodes"],
                "transitions": pw["transitions"],
                "graft_records": pw["graft_records"],
                "wrong_acc_violations": pw["wrong_acc_violations"],
                "policies": sorted(set(pw["policies"])),
                "opcodes_seen": sorted(pw["opcodes_seen"]),
            } for m, pw in per_world.items()
        },
        "invariants": {
            "wrong_acc_violations": total_wrong_acc_violations,
            "wrong_acc_pass_rate": round(inv_pass_rate, 6),
            "wrong_acc_zero": total_wrong_acc_violations == 0,
        },
        "files": {
            "trajectories": str(traj_path),
            "graft_records": str(graft_path),
        },
        "harvest_seconds": round(harvest_dt, 3),
    }
    # SHA-256 checksums of both outputs (manifest excludes its own checksum).
    manifest["checksums"] = {
        TRAJ_FILENAME: _sha256_file(traj_path),
        GRAFT_FILENAME: _sha256_file(graft_path),
    }
    manifest_path = out_dir / MANIFEST_FILENAME
    _atomic_write_json(manifest_path, manifest)

    return manifest


def print_manifest(manifest: dict) -> None:
    c = manifest["counts"]
    inv = manifest["invariants"]
    print(f"Cere OmniWorld Phase 2 harvest — {manifest['target_model']} graft records")
    print(f"  telemetry source : {manifest['telemetry_source']}")
    print(f"  episodes         : {c['episodes']} "
          f"({manifest['episodes_per_world']}/world x {manifest['steps_per_episode']} steps)")
    print(f"  transitions      : {c['transitions']}")
    print(f"  graft records    : {c['graft_records']}")
    for m, pw in manifest["per_world"].items():
        pol = ",".join(pw["policies"]) or "-"
        print(f"    {m:<7} ep={pw['episodes']} tr={pw['transitions']} "
              f"graft={pw['graft_records']} viol={pw['wrong_acc_violations']} policy=[{pol}]")
    print(f"  wrong_acc pass   : {inv['wrong_acc_pass_rate']:.4f} "
          f"({'PASS' if inv['wrong_acc_zero'] else 'FAIL'} "
          f"(violations={inv['wrong_acc_violations']}))")
    for name, sha in manifest["checksums"].items():
        print(f"  sha256 {name}: {sha[:32]}...")


# ---------------------------------------------------------------------------
# Hermetic self-test (no host telemetry, no GPU, tempfile only)
# ---------------------------------------------------------------------------

class _SelfTestFail(Exception):
    pass


def _check(cond: bool, msg: str):
    if not cond:
        raise _SelfTestFail(msg)


def self_test() -> int:
    print("Cere OmniWorld Phase 2 harvester — hermetic self-test (GPU-1 untouched)")
    report: list[str] = []
    with tempfile.TemporaryDirectory(prefix="omniworld-p2-") as td:
        out_dir = Path(td) / "harvest"
        # Hermetic telemetry: empty dir -> guaranteed fallback city, no host read.
        empty = Path(td) / "empty-telemetry"
        empty.mkdir()
        ing = TelemetryIngest(empty)
        _check(ing.source == "fallback", f"hermetic ingest used {ing.source}")

        manifest = harvest_omniworld_dataset(
            out_dir=out_dir, episodes_per_world=2, steps_per_episode=12,
            seed=7, workers=2, telemetry=ing, use_playwright=False)

        traj = out_dir / TRAJ_FILENAME
        graft = out_dir / GRAFT_FILENAME
        man = out_dir / MANIFEST_FILENAME
        _check(traj.exists() and graft.exists() and man.exists(),
               "self-test: output files missing")

        # Validate trajectory records.
        traj_lines = [json.loads(l) for l in traj.read_text().splitlines() if l.strip()]
        _check(len(traj_lines) == manifest["counts"]["transitions"],
               "self-test: trajectory line count mismatch")
        for tr in traj_lines:
            _check(set(tr) >= {"episode_id", "world_mode", "step", "action",
                               "tick", "next_tick", "state_vector", "sym_delta"},
                   "self-test: trajectory record schema drift")
            _check(len(tr["state_vector"]) == 40,
                   "self-test: feature vector width drift")
        modes = {tr["world_mode"] for tr in traj_lines}
        _check(modes == set(MODES), f"self-test: missing worlds {modes}")

        # Validate graft records.
        graft_lines = [json.loads(l) for l in graft.read_text().splitlines() if l.strip()]
        _check(len(graft_lines) == manifest["counts"]["graft_records"],
               "self-test: graft line count mismatch")
        clusters = {gr["domain_cluster"] for gr in graft_lines}
        _check(clusters == {"coding_motion", "ui_ux_flow", "blocky_game"},
               f"self-test: graft clusters wrong {clusters}")
        for gr in graft_lines:
            _check(set(gr) == {"task_id", "domain_cluster", "world_mode",
                               "prompt_style", "formatted_prompt", "teacher_solution",
                               "sample_weight", "invariants_ok"},
                   "self-test: graft record schema drift")
            _check(gr["prompt_style"] == PROMPT_STYLE, "self-test: bad prompt_style")
            _check(gr["invariants_ok"] is True, "self-test: graft invariants_ok false")
            ts = gr["teacher_solution"]
            _check("next_tick" in ts and "symbolic_invariants" in ts
                   and "entity_delta" in ts and "sense_delta" in ts,
                   "self-test: teacher_solution missing required fields")

        # wrong_acc == 0 across the whole harvest.
        _check(manifest["invariants"]["wrong_acc_zero"],
               "self-test: wrong_acc violations present")
        _check(manifest["invariants"]["wrong_acc_pass_rate"] == 1.0,
               "self-test: wrong_acc pass rate != 1.0")

        # ui_ux DOM fallback is deterministic & explores viewports + faults.
        doms = [_uiux_dom_fallback(i, t, 7) for i in range(4) for t in range(1, 15)]
        viewports = {d["viewport"] for d in doms}
        _check(viewports == set(UIUX_VIEWPORTS), "self-test: DOM fallback missed viewports")
        _check(any(d["overlap_fault"] for d in doms),
               "self-test: DOM fallback never exercised an error-recovery fault")

        # Game policies all produce distinct action streams.
        seen_streams = set()
        for pol in GAME_POLICIES:
            rng = random.Random(1)
            stream = tuple(_policy_action(pol, t, {"pos": [0, 0, 0], "hp": 100,
                                                   "grounded": True}, rng)
                           for t in range(16))
            seen_streams.add(stream)
        _check(len(seen_streams) == len(GAME_POLICIES),
               "self-test: game policies are not diverse")

        report.append(f"  [ok] harvest: {manifest['counts']['transitions']} transitions, "
                      f"{manifest['counts']['graft_records']} graft records, "
                      f"wrong_acc pass {manifest['invariants']['wrong_acc_pass_rate']:.4f}")
        report.append("  [ok] schemas: trajectories + CereSynth graft records validated")
        report.append("  [ok] ui_ux DOM fallback: viewports + error-recovery exercised")
        report.append("  [ok] game policies: 4 diverse scripted action streams")

    for line in report:
        print(line)
    print("SELF-TEST PASS: 3-world harvest, graft records, wrong_acc==0, hermetic")
    return 0


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        prog="omniworld_phase2_harvester",
        description="Cere OmniWorld Phase 2 multi-hardware trajectory harvester "
                    "(CPU-only; emits aligned OmniTick JSONL + Qwen4 graft records).")
    ap.add_argument("--self-test", action="store_true",
                    help="hermetic verification (no host telemetry, no GPU)")
    ap.add_argument("--out-dir", default=str(REPO_ROOT / ".artifacts" / "omniworld_phase2"),
                    help="output directory for JSONL + manifest")
    ap.add_argument("--episodes-per-world", type=int, default=3)
    ap.add_argument("--steps-per-episode", type=int, default=48)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--workers", type=int, default=4,
                    help="multi-core CPU parallelism for AMD boxes")
    ap.add_argument("--use-playwright", action="store_true",
                    help="drive the ui_ux world with a headless Playwright crawler "
                         "when installed (else deterministic DOM fallback)")
    ap.add_argument("--telemetry-dir", default=None,
                    help="optional live Axon telemetry dir (default: host fallback)")
    args = ap.parse_args(argv)

    if args.self_test:
        return self_test()

    telemetry_dir = Path(args.telemetry_dir) if args.telemetry_dir else None
    manifest = harvest_omniworld_dataset(
        out_dir=args.out_dir,
        episodes_per_world=args.episodes_per_world,
        steps_per_episode=args.steps_per_episode,
        seed=args.seed,
        workers=args.workers,
        telemetry_dir=telemetry_dir,
        use_playwright=args.use_playwright,
    )
    print_manifest(manifest)
    print(f"manifest -> {Path(args.out_dir) / MANIFEST_FILENAME}")
    return 0


if __name__ == "__main__":
    sys.exit(main())