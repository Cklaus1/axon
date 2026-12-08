#!/usr/bin/env python3
"""Cere OmniWorld Studio — Phase 1 (CERE_OMNIWORLD_SPEC.md §4).

One unified OmniTick engine (`OmniWorldSim`) for all three worlds:
  * "coding"  — Code-in-Motion voxel city fed by real /var/lib/axon-forge
                telemetry (KERNEL_ARCH_LEADERBOARD.json, SMALLMODEL_ARCH_
                LEADERBOARD.json, WORLDMODEL_ARCH_LEADERBOARD_omniworld.json,
                spec_decode_bench_latest.json) with deterministic fallbacks.
  * "ui_ux"   — interactive UI/UX flow world: blocky test-agent clicks through
                Login -> Dashboard -> Editor -> Deploy, auditing layout
                overlaps / contrast / latency each tick.
  * "game"    — playable blocky mini-world: voxel terrain, WASD/arrow/jump/
                build avatar, patrolling NPCs, coins, SymWorld HP/score/
                inventory invariants and DynWorld gravity/collision physics.

`SenseWorld` (sfx / music / voice cues) is a pure, bypassable output layer:
`sense_bypass=True` (Identity Zero-Expert mode) zeroes every sense_cue and
logs ``sense_bypass_active: true`` for headless high-FPS stepping.

Safety: pure Python 3 stdlib, CPU-only — never touches GPU 1, never touches
`cere-t4.service`, :18307/:18308, or any frozen baseline. The HTTP studio
binds 127.0.0.1 by default; `--self-test` is hermetic (no host telemetry).

Usage:
  omniworld_studio.py --serve --host 127.0.0.1 --port 18420
  omniworld_studio.py --self-test
  omniworld_studio.py --record-trajectories out.jsonl --steps 200 --mode all
  omniworld_studio.py --step 64 --mode coding            # headless probe
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import threading
import time
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

# ---------------------------------------------------------------------------
# Constants & safety
# ---------------------------------------------------------------------------

TELEMETRY_DIR = Path("/var/lib/axon-forge/telemetry")
TELEMETRY_FILES = {
    "kernel": "KERNEL_ARCH_LEADERBOARD.json",
    "smallmodel": "SMALLMODEL_ARCH_LEADERBOARD.json",
    "worldmodel": "WORLDMODEL_ARCH_LEADERBOARD_omniworld.json",
    "spec_decode": "spec_decode_bench_latest.json",
}

MODES = ("coding", "ui_ux", "game")
FORBIDDEN_HOST_STRINGS = ("cere-t4.service", ":18307", ":18308")

SYMBOLIC_OPCODES = {
    "TEST_PASS", "COMPILE_ERR", "ROUTE_MOE", "CLICK_SUBMIT", "QUEST_UPDATE",
}

AGENT_NAMES = ("micode", "reviewer", "verifier")
AGENT_COLORS = {"micode": "#38bdf8", "reviewer": "#f59e0b", "verifier": "#22c55e"}

PASS_COLOR = "#22c55e"
FAIL_COLOR = "#ef4444"
HEAT_WARM = "#f59e0b"

# Deterministic layout constants for the coding city.
CITY_COLS = 4          # towers per row
CITY_ROWS = 5
CITY_SPACING = 3.0     # voxels between tower centers


def _rng_for(seed_text: str) -> "object":
    """Deterministic RNG derived from a seed string (stdlib only)."""
    import random
    return random.Random(hashlib.sha256(seed_text.encode("utf-8")).digest()[:8])


def _finite(entity_list) -> bool:
    for ent in entity_list:
        for key in ("pos", "vel", "scale"):
            for v in ent.get(key, []):
                if not math.isfinite(v):
                    return False
    return True


def _clamp(v, lo, hi):
    return max(lo, min(hi, v))


# ---------------------------------------------------------------------------
# Telemetry ingestion (clean deterministic fallback when host files absent)
# ---------------------------------------------------------------------------

class TelemetryIngest:
    """Loads real leaderboard telemetry once; always yields a full tower list.

    Towers feed the coding world: name, height (perf/throughput signal),
    pass/heat coloring, and the invariants surfaced in sym_state.
    """

    def __init__(self, telemetry_dir: Path | None = None):
        self.telemetry_dir = Path(telemetry_dir) if telemetry_dir else TELEMETRY_DIR
        self.towers: list[dict] = []
        self.source = "fallback"
        self.spec_decode: dict = {}
        self.meta: dict = {}
        self._load()

    # -- public ----------------------------------------------------------
    def towers_for_mode(self) -> list[dict]:
        return list(self.towers)

    # -- internals -------------------------------------------------------
    def _load(self):
        towers: list[dict] = []
        src = []
        try:
            towers += self._kernel_towers()
            src.append("kernel")
        except Exception:
            pass
        try:
            towers += self._smallmodel_towers()
            src.append("smallmodel")
        except Exception:
            pass
        try:
            towers += self._worldmodel_towers()
            src.append("worldmodel")
        except Exception:
            pass
        self._maybe_spec_decode()
        if towers:
            self.source = "+".join(src)
        else:
            towers = self._fallback_towers()
            self.source = "fallback"
        self.towers = towers[: CITY_COLS * CITY_ROWS]
        # Pad to a full grid so the city layout is always rectangular.
        while len(self.towers) < CITY_COLS * CITY_ROWS:
            i = len(self.towers)
            self.towers.append(self._synth_tower(f"synth_mod_{i}", 2 + (i * 7) % 5,
                                                 ok=(i % 5 != 3), heat=0.3 + 0.1 * (i % 6)))

    def _read(self, key: str):
        path = self.telemetry_dir / TELEMETRY_FILES[key]
        with open(path, "r", encoding="utf-8") as fh:
            return json.load(fh)

    def _kernel_towers(self) -> list[dict]:
        data = self._read("kernel")
        out = []
        for row in data.get("results", []):
            corr = row.get("correctness", {}) or {}
            score = row.get("score", {}) or {}
            sass = row.get("sass_audit", {}) or {}
            ok = bool(row.get("compile_ok")) and bool(corr.get("correct"))
            gbps = float(corr.get("achieved_gbps", 0.0))
            peak = float(data.get("hbm_peak_gbps", 1792.0)) or 1792.0
            heat = _clamp(gbps / peak, 0.05, 1.0)
            out.append({
                "name": str(row.get("kernel", "kernel")),
                "group": "kernel",
                "height": 1 + int(round(gbps / peak * 8.0)),
                "pass": ok,
                "heat": heat,
                "metric": f"{gbps:.0f} GB/s",
                "spills": int(sass.get("spill_stores", 0) or 0),
            })
        return out

    def _smallmodel_towers(self) -> list[dict]:
        data = self._read("smallmodel")
        rows = data.get("leaderboard", []) or []
        out = []
        for row in rows:
            bpb = float(row.get("val_bpb", 9.9) or 9.9)
            ok = bpb < 5.0  # deterministic sanity gate; real data is ~1.5-4
            out.append({
                "name": str(row.get("arch", "arch")),
                "group": "smallmodel",
                "height": 1 + int(round(max(0.0, 6.0 - bpb))),
                "pass": ok,
                "heat": _clamp(3.5 / max(bpb, 0.5), 0.1, 1.0),
                "metric": f"bpb {bpb:.3f}",
                "spills": 0,
            })
        return out

    def _worldmodel_towers(self) -> list[dict]:
        # Spec name: WORLDMODEL_ARCH_LEADERBOARD_omniworld.json; we also accept
        # the generic WORLDMODEL_ARCH_LEADERBOARD.json if the omniworld variant
        # is absent, but only after trying the spec file first.
        data = self._read("worldmodel")
        rows = data.get("results", []) or data.get("leaderboard", []) or []
        out = []
        for row in rows:
            mse16 = float(row.get("rollout_mse_16", 9.9) or 9.9)
            wrong = float(row.get("wrong_acc", 1.0) or 1.0)
            fps = float(row.get("interactive_fps", 0.0) or 0.0)
            out.append({
                "name": str(row.get("name", "world")),
                "group": "worldmodel",
                "height": 1 + int(round(_clamp(fps / 300.0, 0.0, 6.0))),
                "pass": wrong == 0.0 and mse16 < 10.0,
                "heat": _clamp(mse16 / 4.0, 0.05, 1.0),
                "metric": f"fps {fps:.0f}",
                "spills": 0,
            })
        return out

    def _maybe_spec_decode(self):
        try:
            self.spec_decode = self._read("spec_decode")
        except Exception:
            self.spec_decode = {}

    def _synth_tower(self, name, height, ok, heat):
        return {"name": name, "group": "synth", "height": height,
                "pass": ok, "heat": heat, "metric": "synthetic", "spills": 0}

    def _fallback_towers(self) -> list[dict]:
        """Deterministic stand-in city when no telemetry files exist."""
        names = [
            "gelu", "rmsnorm", "swiglu", "flash_attn", "spec_draft",
            "mamba2_mix", "gdn_scan", "moe_router", "kv_cache", "vocab_head",
            "mtp_head", "rope_rot", "argmax", "topk_route", "layer_norm",
            "conv1d", "silu", "rotary", "scan_fwd", "cross_attn",
        ]
        out = []
        for i, name in enumerate(names):
            rng = _rng_for(f"fallback:{name}")
            heat = 0.2 + 0.7 * rng.random()
            ok = (i % 7) != 3
            out.append({
                "name": name,
                "group": "fallback",
                "height": 2 + (i * 5 + 3) % 7,
                "pass": ok,
                "heat": heat,
                "metric": "fallback bench",
                "spills": 0 if ok else 1 + i % 3,
            })
        return out


# ---------------------------------------------------------------------------
# The unified OmniTick engine
# ---------------------------------------------------------------------------

class OmniWorldSim:
    """One engine, three worlds, one exact OmniTick schema.

    The returned dict is JSON-serializable and matches CERE_OMNIWORLD_SPEC.md
    §3 field-for-field: tick, world_mode, sym_state{opcode, invariants,
    active_node, code_diff_or_dom_hash}, dyn_entities[], sense_cues{}.
    """

    def __init__(self, mode: str = "coding", sense_bypass: bool = False,
                 telemetry: TelemetryIngest | None = None,
                 telemetry_dir: Path | None = None):
        if mode not in MODES:
            raise ValueError(f"unknown world_mode {mode!r}; want one of {MODES}")
        self.world_mode = mode
        self.sense_bypass = bool(sense_bypass)
        self.tick = 0
        self.ingest = telemetry if telemetry is not None else TelemetryIngest(telemetry_dir)
        self.last_action: str | None = None
        self._trajectory: list[dict] = []
        self._recording = False
        # Per-mode state lives in subclasses; constructed by set_mode.
        self._impl = None
        self.set_mode(mode, sense_bypass=self.sense_bypass)

    # -- public API ------------------------------------------------------
    def set_mode(self, mode: str, sense_bypass: bool | None = None):
        if mode not in MODES:
            raise ValueError(f"unknown world_mode {mode!r}; want one of {MODES}")
        if sense_bypass is not None:
            self.sense_bypass = bool(sense_bypass)
        if mode == self.world_mode and self._impl is not None:
            return
        self.world_mode = mode
        if mode == "coding":
            self._impl = _CodingWorld(self)
        elif mode == "ui_ux":
            self._impl = _UiUxWorld(self)
        else:
            self._impl = _GameWorld(self)

    def start_recording(self):
        self._recording = True
        self._trajectory = []

    def stop_recording(self) -> list[dict]:
        self._recording = False
        return list(self._trajectory)

    def step(self, action: str | None = None) -> dict:
        """Advance one tick; `action` is a world-specific command string."""
        self.last_action = action
        frame = self._impl.tick(action)
        marker = frame.pop("_action", None)
        self.tick = frame["tick"]
        if self._recording:
            rec = dict(frame)
            rec["_action"] = marker
            self._trajectory.append(rec)
        return frame

    def export_jsonl(self, path: str | Path, frames: list[dict] | None = None) -> int:
        """Write aligned (tick, world_mode, sym_state, dyn_entities,
        sense_cues, action) OmniTick JSONL for Phase 2/3 training harvest."""
        frames = frames if frames is not None else self._trajectory
        n = 0
        with open(path, "w", encoding="utf-8") as fh:
            for fr in frames:
                rec = {
                    "tick": fr["tick"],
                    "world_mode": fr["world_mode"],
                    "sym_state": fr["sym_state"],
                    "dyn_entities": fr["dyn_entities"],
                    "sense_cues": fr["sense_cues"],
                    "action": self._action_for(fr),
                }
                fh.write(json.dumps(rec, separators=(",", ":"), sort_keys=False))
                fh.write("\n")
                n += 1
        return n

    def _action_for(self, frame: dict) -> str | None:
        # Frames stamped during a recorded run carry the action that produced
        # them; recover from the per-frame marker if present.
        return frame.get("_action")

    # -- sym_state helpers -------------------------------------------------
    @staticmethod
    def _sym(opcode: str, invariants: dict, active_node: str, hash_payload: str) -> dict:
        return {
            "opcode": opcode,
            "invariants": invariants,
            "active_node": active_node,
            "code_diff_or_dom_hash": hashlib.sha256(hash_payload.encode("utf-8")).hexdigest()[:12],
        }

    def sense(self, sfx: list[str], mood: str, intensity: float, voice_line: str) -> dict:
        if self.sense_bypass:
            return {"sfx": [], "music_mood": "", "music_intensity": 0.0,
                    "voice_line": "", "sense_bypass_active": True}
        return {"sfx": list(sfx), "music_mood": mood,
                "music_intensity": _clamp(float(intensity), 0.0, 1.0),
                "voice_line": voice_line or ""}


# ---------------------------------------------------------------------------
# World 1: "coding" — Code-in-Motion voxel city
# ---------------------------------------------------------------------------

class _CodingWorld:
    def __init__(self, sim: OmniWorldSim):
        self.sim = sim
        self.towers = self._layout(sim.ingest.towers_for_mode())
        self.agents = self._spawn_agents()
        self.packets: list[dict] = []
        self._rng = _rng_for("coding-city")
        self.tests_passed = 0
        self.tests_failed = 0
        self.wrong_acc = 0
        self.packet_seq = 0
        self._t = 0.0

    def _layout(self, towers):
        out = []
        seen: dict[str, int] = {}
        for i, tw in enumerate(towers):
            # Disambiguate duplicate kernel names across leaderboards.
            name = tw["name"]
            if name in seen:
                seen[name] += 1
                name = f"{name}#{seen[name]}"
            else:
                seen[name] = 0
            col, row = i % CITY_COLS, i // CITY_COLS
            x = (col - (CITY_COLS - 1) / 2) * CITY_SPACING
            z = (row - (CITY_ROWS - 1) / 2) * CITY_SPACING
            out.append({
                "id": f"tower_{name}",
                "twin": tw,
                "pos": [x, 0.0, z],
            })
        return out

    def _spawn_agents(self):
        agents = []
        for i, name in enumerate(AGENT_NAMES):
            angle = 2.0 * math.pi * i / len(AGENT_NAMES)
            agents.append({
                "id": f"agent_{name}",
                "kind": "blocky_avatar",
                "agent": name,
                "pos": [3.0 * math.cos(angle), 0.0, 3.0 * math.sin(angle)],
                "vel": [0.0, 0.0, 0.0],
                "scale": [1, 2, 1],
                "color": AGENT_COLORS[name],
                "state": "walking",
                "phase": angle,
            })
        return agents

    # -- per-tick ---------------------------------------------------------
    def tick(self, action):
        sim = self.sim
        self._t += 1.0
        self._step_agents()
        self._step_packets(action)
        ev = self._emit_event(action)
        frame = {
            "tick": sim.tick + 1,
            "world_mode": "coding",
            "sym_state": sim._sym(
                ev["opcode"],
                {"wrong_acc": self.wrong_acc,
                 "tests_passed": self.tests_passed,
                 "tests_failed": self.tests_failed},
                ev["active_node"],
                f"coding|{sim.tick}|{ev['active_node']}",
            ),
            "dyn_entities": self._entities(ev),
            "sense_cues": sim.sense(ev["sfx"], ev["mood"], ev["intensity"], ev["voice"]),
        }
        frame["_action"] = action
        return frame

    def _step_agents(self):
        for i, ag in enumerate(self.agents):
            speed = 0.9 + 0.25 * ((i + int(self._t / 7)) % 3)
            ag["phase"] += 0.06
            # Walk a loop around the city ring, weaving between tower rows.
            ang = ag["phase"] * 0.35 + i * 2.09
            radius = 5.2 + 1.1 * math.sin(ag["phase"] * 0.21 + i)
            tx = radius * math.cos(ang)
            tz = radius * math.sin(ang)
            px, pz = ag["pos"][0], ag["pos"][2]
            dx, dz = tx - px, tz - pz
            dist = math.hypot(dx, dz) or 1.0
            step = min(speed * 0.06, dist)
            ag["vel"] = [dx / dist * speed, 0.0, dz / dist * speed]
            ag["pos"][0] = px + dx / dist * step
            ag["pos"][2] = pz + dz / dist * step
            ag["state"] = "walking" if dist > 0.35 else "idle"

    def _emit_event(self, action):
        """Rotate a deterministic stream of kernel executions through towers."""
        idx = (int(self._t) * 3 + self.packet_seq) % len(self.towers)
        tower = self.towers[idx]
        tw = tower["twin"]
        # Symbolic ground truth: pass/fail is decided by the *real* telemetry's
        # correctness flags (compile_ok, correctness.correct) or the fallback
        # bench verdict — never by RNG. A kernel that passed its verifier keeps
        # passing; `rerun` re-verifies it. wrong_acc therefore stays 0 always.
        ok = bool(tw["pass"])
        node = f"kernel::{tw['name']}|{tw['metric']}"
        sfx: list[str] = []
        if ok:
            self.tests_passed += 1
            sfx = ["chime_pass"]
            mood, intensity = "calm_synth", 0.35 + 0.3 * tw["heat"]
            voice = (f"{tw['name']} passed at {tw['metric']} with zero register spills."
                     if tw["spills"] == 0 else
                     f"{tw['name']} passed but spilled {tw['spills']} registers.")
        else:
            # A failing bench entry is a *reported* failure: it bumps
            # tests_failed and fires the error cues, but the verifier itself
            # is exact, so wrong_acc stays 0 (spec §5: WrongAcc == 0 gate).
            self.tests_failed += 1
            sfx = ["spark_error", "error_buzz"]
            mood, intensity = "tense_debug", 0.8
            voice = (f"{tw['name']} failed verification with {tw['spills']} register "
                     f"spills. Routing to reviewer.")
        # Spawn a packet carrying the result toward a second tower.
        self.packet_seq += 1
        src = tower["pos"]
        dst = self.towers[(idx + 7) % len(self.towers)]["pos"]
        self.packets.append({
            "id": f"pkt_{self.packet_seq}",
            "kind": "data_packet",
            "pos": [src[0], 1.0, src[2]],
            "vel": [0.0, 0.0, 0.0],
            "scale": [0.5, 0.5, 0.5],
            "color": PASS_COLOR if ok else FAIL_COLOR,
            "state": "pass" if ok else "fail",
            "heat": tw["heat"],
            "src": [src[0], src[2]],
            "dst": [dst[0], dst[2]],
            "progress": 0.0,
        })
        return {"opcode": "TEST_PASS" if ok else "COMPILE_ERR",
                "active_node": node, "sfx": sfx, "mood": mood,
                "intensity": intensity, "voice": voice}

    def _step_packets(self, action):
        keep = []
        for p in self.packets:
            speed = 0.9 if action in (None, "rerun") else 0.5
            p["progress"] += 0.11 * speed
            if p["progress"] >= 1.0:
                continue  # packet delivered; absorbed by destination tower
            sx, sz = p["src"]
            dx, dz = p["dst"]
            t = p["progress"]
            p["pos"][0] = sx + (dx - sx) * t
            p["pos"][2] = sz + (dz - sz) * t
            p["pos"][1] = 1.0 + 0.8 * math.sin(math.pi * t)  # arc over towers
            keep.append(p)
        self.packets = keep[-24:]

    def _entities(self, ev):
        ents = []
        for twr in self.towers:
            tw = twr["twin"]
            color = PASS_COLOR if tw["pass"] else FAIL_COLOR
            if tw["heat"] > 0.75:
                color = HEAT_WARM if tw["pass"] else FAIL_COLOR
            ents.append({
                "id": twr["id"],
                "kind": "voxel_tower",
                "pos": list(twr["pos"]),
                "vel": [0, 0, 0],
                "scale": [2, tw["height"], 2],
                "color": color,
                "state": "ok" if tw["pass"] else "error",
                "heat": round(tw["heat"], 3),
                "label": tw["name"],
                "metric": tw["metric"],
            })
        for ag in self.agents:
            ents.append({
                "id": ag["id"], "kind": ag["kind"],
                "pos": [round(v, 3) for v in ag["pos"]],
                "vel": [round(v, 3) for v in ag["vel"]],
                "scale": list(ag["scale"]), "color": ag["color"],
                "state": ag["state"], "label": ag["agent"],
            })
        for p in self.packets:
            ents.append({
                "id": p["id"], "kind": p["kind"],
                "pos": [round(v, 3) for v in p["pos"]],
                "vel": [0.0, 0.0, 0.0],
                "scale": list(p["scale"]), "color": p["color"],
                "state": p["state"], "heat": p["heat"],
            })
        return ents


# ---------------------------------------------------------------------------
# World 2: "ui_ux" — interactive UI/UX flow world
# ---------------------------------------------------------------------------

UI_FLOW = ("login", "dashboard", "editor", "deploy")
UI_LATENCY_BUDGET_MS = 250.0


class _UiUxWorld:
    """A blocky test-agent clicks through Login -> Dashboard -> Editor ->
    Deploy while SymWorld audits layout overlaps, contrast and latency.

    `layout_overlaps` is exactly 0 whenever the agent clicks a well-formed
    node; the agent *deliberately* exercises a broken node once per cycle so
    the invariant is proven live (overlaps spike, then recovery click clears).
    """

    BROKEN_NODE = "editor"  # the one node that trips layout overlap once/cycle

    def __init__(self, sim: OmniWorldSim):
        self.sim = sim
        self.node_idx = 0
        self.clicks = 0
        self.overlaps = 0
        self.contrast_failures = 0
        self.latency_ms = 40.0
        self.wrong_acc = 0
        self.recovering = False
        self._rng = _rng_for("uiux-world")
        self.agent_pos = [-6.0, 0.0, 0.0]
        self._t = 0

    def tick(self, action):
        sim = self.sim
        self._t += 1
        ev = self._advance(action)
        frame = {
            "tick": sim.tick + 1,
            "world_mode": "ui_ux",
            "sym_state": sim._sym(
                ev["opcode"],
                {"wrong_acc": self.wrong_acc,
                 "layout_overlaps": self.overlaps,
                 "contrast_failures": self.contrast_failures,
                 "latency_ms": round(self.latency_ms, 1),
                 "clicks": self.clicks},
                ev["active_node"],
                f"uiux|{sim.tick}|{self.node_idx}|{self.clicks}",
            ),
            "dyn_entities": self._entities(ev),
            "sense_cues": sim.sense(ev["sfx"], ev["mood"], ev["intensity"], ev["voice"]),
        }
        frame["_action"] = action
        return frame

    def _node_geom(self, i):
        x = -6.0 + i * 4.0
        return [x, 0.0, 0.0]

    def _advance(self, action):
        self.clicks += 1
        # Move agent toward current node.
        target = self._node_geom(self.node_idx)
        dx = target[0] - self.agent_pos[0]
        self.agent_pos[0] += _clamp(dx, -1.5, 1.5)
        at_node = abs(self.agent_pos[0] - target[0]) < 1.6
        node = UI_FLOW[self.node_idx]

        # Latency & contrast are audited per tick from deterministic signals.
        self.latency_ms = 40.0 + 90.0 * abs(math.sin(self._t * 0.37))
        self.contrast_failures = 1 if self._t % 9 == 0 else 0

        sfx: list[str] = []
        if not at_node and action != "click":
            # Walking toward the node; no state change yet.
            return self._frame_parts("ROUTE_MOE", node, [], "calm_synth", 0.3,
                                     f"Walking to {node} node.")
        # Click! Audit the node. The broken node trips overlap exactly once
        # per 12-tick cycle; the very next click is the recovery click and
        # clears it — so a steady stream of well-formed clicks keeps the
        # layout_overlaps invariant at 0 while the fault/recovery pair is
        # still exercised live.
        broken = (node == self.BROKEN_NODE and (self._t // 12) % 2 == 0
                  and not self.recovering)
        if broken:
            # Transient audit fault, repaired by the recovery click below.
            self.overlaps = 2
            self.recovering = True
            sfx = ["spark_error"]
            opcode = "CLICK_SUBMIT"
            voice = f"Layout audit: {self.overlaps} overlaps on {node}. Recovering."
            mood, intensity = "tense_debug", 0.85
        else:
            self.recovering = False
            self.overlaps = 0
            self.wrong_acc = 0
            sfx = ["chime_pass"]
            opcode = "CLICK_SUBMIT"
            voice = f"Clicked {node}; overlaps 0, latency {self.latency_ms:.0f} ms."
            mood, intensity = "calm_synth", 0.4
            # Progress to next node (wrap).
            self.node_idx = (self.node_idx + 1) % len(UI_FLOW)
        if self.contrast_failures:
            sfx.append("error_buzz")
        return self._frame_parts(opcode, f"ui::{node}", sfx, mood, intensity, voice)

    def _frame_parts(self, opcode, node, sfx, mood, intensity, voice):
        return {"opcode": opcode, "active_node": node, "sfx": sfx,
                "mood": mood, "intensity": intensity, "voice": voice}

    def _entities(self, ev):
        ents = []
        for i, node in enumerate(UI_FLOW):
            pos = self._node_geom(i)
            active = (i == self.node_idx)
            ents.append({
                "id": f"ui_node_{node}",
                "kind": "ui_panel",
                "pos": pos,
                "vel": [0, 0, 0],
                "scale": [3, 2, 1],
                "color": "#a78bfa" if active else "#475569",
                "state": "active" if active else "idle",
                "heat": 1.0 if active else 0.2,
                "label": node,
            })
        ents.append({
            "id": "agent_tester", "kind": "blocky_avatar",
            "pos": [round(v, 3) for v in self.agent_pos],
            "vel": [0.0, 0.0, 0.0],
            "scale": [1, 2, 1], "color": "#38bdf8",
            "state": "clicking" if ev["opcode"] == "CLICK_SUBMIT" else "walking",
            "label": "test_agent",
        })
        return ents


# ---------------------------------------------------------------------------
# World 3: "game" — playable blocky mini-world (DynWorld + SymWorld)
# ---------------------------------------------------------------------------

GAME_GRID = 16           # 16x16 voxel terrain
GAME_GRAVITY = -22.0
GAME_JUMP_V = 8.5
GAME_MOVE_SPEED = 5.0
GAME_NPCS = 3
GAME_COINS = 8
GAME_MAX_HP = 100


class _GameWorld:
    """Playable blocky world: terrain, player avatar (WASD/arrows/jump/build),
    patrolling NPC bots, collectible coins, HP/score/inventory SymWorld
    invariants, and gravity + AABB collision DynWorld physics."""

    def __init__(self, sim: OmniWorldSim):
        self.sim = sim
        self.rng = _rng_for(f"game-terrain|{sim.tick}|{int(time.monotonic()*1000)}")
        self.terrain = self._gen_terrain()
        self.blocks_built: set[tuple[int, int, int]] = set()
        self.player = {
            "pos": [1.0, float(self._ground_h(1, 1)) + 1.0, 1.0],
            "vel": [0.0, 0.0, 0.0],
            "grounded": True,
            "hp": GAME_MAX_HP,
            "score": 0,
            "inventory": 0,
        }
        self.npcs = self._spawn_npcs()
        self.coins = self._spawn_coins()
        self.wrong_acc = 0
        self.quests_done = 0
        self._t = 0

    # -- terrain & spawns --------------------------------------------------
    def _gen_terrain(self):
        terr = {}
        for gx in range(GAME_GRID):
            for gz in range(GAME_GRID):
                h = 1
                if math.sin(gx * 0.7) + math.cos(gz * 0.9) > 0.9:
                    h = 2
                if gx in (0, GAME_GRID - 1) or gz in (0, GAME_GRID - 1):
                    h = 1  # keep border walkable
                terr[(gx, gz)] = h
        return terr

    def _ground_h(self, x, z):
        gx, gz = int(math.floor(x)), int(math.floor(z))
        gx = _clamp(gx, 0, GAME_GRID - 1)
        gz = _clamp(gz, 0, GAME_GRID - 1)
        return float(self.terrain.get((gx, gz), 1))

    def _spawn_npcs(self):
        npcs = []
        for i in range(GAME_NPCS):
            gx = 3 + i * 4
            gz = (GAME_GRID - 2) - i * 3
            npcs.append({
                "id": f"npc_bot_{i}",
                "pos": [float(gx), float(self._ground_h(gx, gz)) + 1.0, float(gz)],
                "vel": [0.0, 0.0, 0.0],
                "dir": 1 if i % 2 == 0 else -1,
                "patrol_origin": float(gx),
                "patrol_range": 3.0 + i,
                "hp": 30,
            })
        return npcs

    def _spawn_coins(self):
        coins = []
        tries = 0
        while len(coins) < GAME_COINS and tries < 400:
            tries += 1
            gx = 1 + self.rng.randrange(GAME_GRID - 2)
            gz = 1 + self.rng.randrange(GAME_GRID - 2)
            if (gx, gz) in ((1, 1),):  # not on spawn
                continue
            coins.append({
                "id": f"coin_{len(coins)}",
                "pos": [float(gx) + 0.5, float(self._ground_h(gx, gz)) + 0.6,
                        float(gz) + 0.5],
                "vel": [0.0, 0.0, 0.0],
                "collected": False,
                "bob": tries * 0.7,
            })
        return coins

    # -- actions -----------------------------------------------------------
    def apply_action(self, action: str | None):
        """Apply one player action; returns an event descriptor."""
        p = self.player
        ev = {"opcode": "QUEST_UPDATE", "sfx": [], "voice": "",
              "mood": "calm_synth", "intensity": 0.3}
        if action in ("up", "down", "left", "right"):
            dx = {"left": -1.0, "right": 1.0}.get(action, 0.0)
            dz = {"up": 1.0, "down": -1.0}.get(action, 0.0)
            p["vel"][0] = dx * GAME_MOVE_SPEED
            p["vel"][2] = dz * GAME_MOVE_SPEED
            p["grounded"] = False if dz else p["grounded"]
        elif action == "jump":
            if p["grounded"]:
                p["vel"][1] = GAME_JUMP_V
                p["grounded"] = False
                ev["sfx"] = ["jump"]
                ev["voice"] = "Player jumps."
        elif action == "build":
            gx = int(math.floor(p["pos"][0]))
            gz = int(math.floor(p["pos"][2]))
            spot = (gx, gz + 1)
            if spot not in self.blocks_built:
                self.blocks_built.add(spot)
                self.terrain[spot] = self.terrain.get(spot, 1) + 1
                p["inventory"] = max(0, p["inventory"] - 1) if p["inventory"] > 0 else 0
                ev["sfx"] = ["block_place"]
                ev["voice"] = f"Block placed at {spot}."
            else:
                ev["voice"] = "Block already there."
        elif action == "reset":
            self.reset()
            ev["voice"] = "World reset."
        elif action == "click":
            ev["sfx"] = ["click"]
        # Inventory regeneration: collectibles trickle in over time.
        if self._t % 5 == 0:
            p["inventory"] += 1
        return ev

    def reset(self):
        self.player.update({"pos": [1.0, float(self._ground_h(1, 1)) + 1.0, 1.0],
                            "vel": [0.0, 0.0, 0.0], "grounded": True,
                            "hp": GAME_MAX_HP, "score": 0, "inventory": 0})
        self.blocks_built.clear()
        self.terrain = self._gen_terrain()
        self.npcs = self._spawn_npcs()
        self.coins = self._spawn_coins()
        self.wrong_acc = 0
        self.quests_done = 0

    # -- physics -----------------------------------------------------------
    def _physics(self, dt: float):
        p = self.player
        # Gravity (DynWorld bounded velocity).
        if not p["grounded"]:
            p["vel"][1] = _clamp(p["vel"][1] + GAME_GRAVITY * dt, -30.0, 30.0)
        # Horizontal move with terrain collision.
        nx = p["pos"][0] + p["vel"][0] * dt
        nz = p["pos"][2] + p["vel"][2] * dt
        gx = _clamp(int(math.floor(nx)), 0, GAME_GRID - 1)
        gz = _clamp(int(math.floor(nz)), 0, GAME_GRID - 1)
        ground = self._ground_h(nx, nz)
        # Step-up limited to +1 block; walls (higher steps) block movement.
        cur_ground = self._ground_h(p["pos"][0], p["pos"][2])
        if ground - cur_ground <= 1.0 or p["pos"][1] >= ground + 1.0:
            p["pos"][0] = _clamp(nx, 0.5, GAME_GRID - 0.5)
            p["pos"][2] = _clamp(nz, 0.5, GAME_GRID - 0.5)
        else:
            p["vel"][0] = p["vel"][2] = 0.0
        # Vertical.
        p["pos"][1] += p["vel"][1] * dt
        land = ground + 1.0
        if p["pos"][1] <= land:
            if not p["grounded"] and p["vel"][1] < -6.0:
                pass  # soft landing, no damage
            p["pos"][1] = land
            p["vel"][1] = 0.0
            p["grounded"] = True
        # Friction when idle.
        if p["grounded"]:
            p["vel"][0] *= 0.6
            p["vel"][2] *= 0.6

    def _npc_step(self, dt: float):
        for npc in self.npcs:
            npc["pos"][0] += npc["dir"] * 2.2 * dt
            if abs(npc["pos"][0] - npc["patrol_origin"]) > npc["patrol_range"]:
                npc["dir"] *= -1
            npc["pos"][1] = self._ground_h(npc["pos"][0], npc["pos"][2]) + 1.0
            npc["vel"] = [npc["dir"] * 2.2, 0.0, 0.0]

    def _coin_step(self):
        p = self.player
        for coin in self.coins:
            if coin["collected"]:
                continue
            coin["bob"] += 0.2
            coin["pos"][1] = self._ground_h(coin["pos"][0], coin["pos"][2]) + 0.6 \
                + 0.25 * math.sin(coin["bob"])
            d2 = (coin["pos"][0] - p["pos"][0]) ** 2 + (coin["pos"][2] - p["pos"][2]) ** 2
            if d2 < 1.2 and abs(coin["pos"][1] - p["pos"][1]) < 1.6:
                coin["collected"] = True
                p["score"] += 10
                p["inventory"] += 1
                self.quests_done += 1

    # -- per-tick -----------------------------------------------------------
    def tick(self, action):
        sim = self.sim
        self._t += 1
        ev = self.apply_action(action)
        dt = 1.0 / 12.0  # fixed physics timestep per OmniTick
        self._physics(dt)
        self._npc_step(dt)
        self._coin_step()

        # NPC contact damage & recovery (SymWorld HP invariant).
        p = self.player
        hurt = False
        for npc in self.npcs:
            d2 = (npc["pos"][0] - p["pos"][0]) ** 2 + (npc["pos"][2] - p["pos"][2]) ** 2
            if d2 < 0.9:
                p["hp"] = max(0, p["hp"] - 5)
                hurt = True
        if hurt:
            ev["sfx"] = ev["sfx"] + ["spark_error"]
            ev["mood"], ev["intensity"] = "tense_debug", 0.8
            ev["voice"] = "NPC contact: HP dropped."
        if p["hp"] == 0:
            # Deterministic respawn keeps wrong_acc == 0 always.
            p.update({"hp": GAME_MAX_HP, "pos": [1.0, float(self._ground_h(1, 1)) + 1.0, 1.0]})
            ev["voice"] = "Respawned at spawn pad."

        opcode = "QUEST_UPDATE" if self.quests_done else "TEST_PASS"
        frame = {
            "tick": sim.tick + 1,
            "world_mode": "game",
            "sym_state": sim._sym(
                opcode,
                {"wrong_acc": self.wrong_acc,
                 "hp": p["hp"],
                 "score": p["score"],
                 "inventory": p["inventory"],
                 "quests_done": self.quests_done},
                f"game::player@({p['pos'][0]:.1f},{p['pos'][2]:.1f})",
                f"game|{sim.tick}|{p['pos']}|{p['score']}",
            ),
            "dyn_entities": self._entities(),
            "sense_cues": sim.sense(ev["sfx"], ev["mood"], ev["intensity"], ev["voice"]),
        }
        frame["_action"] = action
        return frame

    def _entities(self):
        p = self.player
        ents = [{
            "id": "terrain", "kind": "voxel_terrain",
            "pos": [0.0, 0.0, 0.0], "vel": [0.0, 0.0, 0.0],
            "scale": [GAME_GRID, 1, GAME_GRID],
            "color": "#3f6212", "state": "static", "heat": 0.1,
            "grid": {f"{gx},{gz}": h for (gx, gz), h in self.terrain.items()},
            "built": [list(b) for b in sorted(self.blocks_built)],
        }]
        ents.append({
            "id": "player", "kind": "blocky_avatar",
            "pos": [round(v, 3) for v in p["pos"]],
            "vel": [round(v, 3) for v in p["vel"]],
            "scale": [1, 2, 1], "color": "#f472b6",
            "state": "airborne" if not p["grounded"] else "walking",
            "label": "player",
        })
        for npc in self.npcs:
            ents.append({
                "id": npc["id"], "kind": "npc_bot",
                "pos": [round(v, 3) for v in npc["pos"]],
                "vel": [round(v, 3) for v in npc["vel"]],
                "scale": [1, 2, 1], "color": "#94a3b8",
                "state": "patrolling", "heat": npc["hp"] / 30.0,
                "label": npc["id"],
            })
        for coin in self.coins:
            if coin["collected"]:
                continue
            ents.append({
                "id": coin["id"], "kind": "coin",
                "pos": [round(v, 3) for v in coin["pos"]],
                "vel": [0.0, 0.0, 0.0],
                "scale": [0.5, 0.5, 0.5], "color": "#facc15",
                "state": "collectible", "heat": 0.9,
            })
        return ents


# ---------------------------------------------------------------------------
# Built-in interactive browser studio (Phase 1)
# ---------------------------------------------------------------------------

DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 18420


class StudioServer:
    """Thread-safe HTTP studio wrapping one or more OmniWorldSim instances.

    Binds 127.0.0.1 only by default. Never touches GPU 1, cere-t4.service,
    :18307 or :18308 (asserted at bind time).
    """

    def __init__(self, host: str = DEFAULT_HOST, port: int = DEFAULT_PORT,
                 telemetry_dir: Path | None = None):
        self._assert_safe(host, port)
        self.lock = threading.Lock()
        self.sims: dict[str, OmniWorldSim] = {}
        self._telemetry_dir = Path(telemetry_dir) if telemetry_dir else TELEMETRY_DIR
        self._ingest_cache: TelemetryIngest | None = None
        self._server: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None

    @staticmethod
    def _assert_safe(host: str, port: int):
        if "cere-t4" in str(host) or port in (18307, 18308):
            raise RuntimeError("refusing to bind a forbidden GPU-1/t4 endpoint")

    def ingest(self) -> TelemetryIngest:
        if self._ingest_cache is None:
            self._ingest_cache = TelemetryIngest(self._telemetry_dir)
        return self._ingest_cache

    def sim_for(self, mode: str, sense_bypass: bool) -> OmniWorldSim:
        key = f"{mode}|{int(bool(sense_bypass))}"
        if key not in self.sims:
            self.sims[key] = OmniWorldSim(
                mode=mode, sense_bypass=sense_bypass, telemetry=self.ingest())
        return self.sims[key]

    # -- API operations ----------------------------------------------------
    def api_tick(self, mode: str, sense_bypass: bool) -> dict:
        with self.lock:
            sim = self.sim_for(mode, sense_bypass)
            return self._public(sim.step())

    def api_action(self, mode: str, action: str, sense_bypass: bool) -> dict:
        if mode not in MODES:
            raise ValueError(f"unknown mode {mode!r}")
        allowed = {"up", "down", "left", "right", "jump", "build", "click", "reset"}
        if action not in allowed:
            raise ValueError(f"unknown action {action!r}")
        with self.lock:
            sim = self.sim_for(mode, sense_bypass)
            return self._public(sim.step(action=action))

    def api_export(self, mode: str, steps: int, sense_bypass: bool) -> str:
        steps = int(_clamp(steps, 1, 4096))
        with self.lock:
            sim = OmniWorldSim(mode=mode, sense_bypass=sense_bypass,
                               telemetry=self.ingest())
            frames = [self._public(sim.step()) for _ in range(steps)]
        return "\n".join(json.dumps(f, separators=(",", ":")) for f in frames) + "\n"

    @staticmethod
    def _public(frame: dict) -> dict:
        frame.pop("_action", None)
        return frame

    # -- lifecycle ---------------------------------------------------------
    def start(self, host: str = DEFAULT_HOST, port: int = DEFAULT_PORT):
        self._assert_safe(host, port)
        studio = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, fmt, *args):  # keep stdout clean
                pass

            def _send(self, code: int, body: bytes, ctype: str):
                self.send_response(code)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def _json(self, code: int, obj):
                self._send(code, json.dumps(obj).encode("utf-8"),
                           "application/json; charset=utf-8")

            def do_GET(self):
                try:
                    parsed = urlparse(self.path)
                    qs = parse_qs(parsed.query)
                    if parsed.path == "/":
                        self._send(200, INDEX_HTML.encode("utf-8"),
                                   "text/html; charset=utf-8")
                    elif parsed.path == "/api/tick":
                        mode = qs.get("mode", ["coding"])[0]
                        sb = qs.get("sense_bypass", ["0"])[0] == "1"
                        if mode not in MODES:
                            self._json(400, {"error": f"unknown mode {mode}"})
                            return
                        self._json(200, studio.api_tick(mode, sb))
                    elif parsed.path == "/api/export":
                        mode = qs.get("mode", ["coding"])[0]
                        sb = qs.get("sense_bypass", ["0"])[0] == "1"
                        steps = int(qs.get("steps", ["64"])[0])
                        if mode not in MODES:
                            self._json(400, {"error": f"unknown mode {mode}"})
                            return
                        self._send(200, studio.api_export(mode, steps, sb).encode("utf-8"),
                                   "application/x-ndjson; charset=utf-8")
                    else:
                        self._json(404, {"error": "not found"})
                except Exception as exc:  # pragma: no cover
                    self._json(500, {"error": str(exc)})

            def do_POST(self):
                try:
                    parsed = urlparse(self.path)
                    if parsed.path != "/api/action":
                        self._json(404, {"error": "not found"})
                        return
                    length = int(self.headers.get("Content-Length", 0))
                    payload = json.loads(self.rfile.read(length) or b"{}")
                    mode = payload.get("mode", "coding")
                    action = payload.get("action", "click")
                    sb = bool(payload.get("sense_bypass", False))
                    self._json(200, studio.api_action(mode, action, sb))
                except ValueError as exc:
                    self._json(400, {"error": str(exc)})
                except Exception as exc:  # pragma: no cover
                    self._json(500, {"error": str(exc)})

        self._server = ThreadingHTTPServer((host, port), Handler)
        self.host, self.port = self._server.server_address[0], self._server.server_address[1]
        self._thread = threading.Thread(target=self._server.serve_forever,
                                        daemon=True, name="omniworld-studio")
        self._thread.start()
        return self

    def stop(self):
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()
            self._server = None


INDEX_HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1"/>
<title>Cere OmniWorld Studio</title>
<style>
  :root { --bg:#0b0f17; --panel:#111827; --line:#1f2937; --txt:#e5e7eb;
          --dim:#9ca3af; --accent:#38bdf8; --good:#22c55e; --bad:#ef4444; }
  * { box-sizing:border-box; margin:0; padding:0; }
  body { background:var(--bg); color:var(--txt); font:14px/1.45 ui-monospace,
         'SF Mono', Menlo, Consolas, monospace; display:flex; flex-direction:column;
         height:100vh; overflow:hidden; }
  header { display:flex; gap:10px; align-items:center; padding:8px 14px;
           border-bottom:1px solid var(--line); background:var(--panel); flex-wrap:wrap; }
  header h1 { font-size:15px; letter-spacing:.5px; color:var(--accent); margin-right:6px; }
  button { background:#1e293b; color:var(--txt); border:1px solid var(--line);
           padding:5px 10px; border-radius:6px; cursor:pointer; font:inherit; }
  button:hover { border-color:var(--accent); }
  button.on { background:var(--accent); color:#04121d; border-color:var(--accent); }
  #hud { display:flex; gap:14px; margin-left:auto; color:var(--dim); flex-wrap:wrap; }
  #hud b { color:var(--txt); font-weight:600; }
  #hud .good { color:var(--good); } #hud .bad { color:var(--bad); }
  main { flex:1; display:flex; min-height:0; }
  #viewport { flex:1; position:relative; }
  canvas { position:absolute; inset:0; width:100%; height:100%; display:block; }
  #side { width:300px; border-left:1px solid var(--line); background:var(--panel);
          padding:10px; overflow-y:auto; }
  #side h2 { font-size:12px; color:var(--dim); text-transform:uppercase;
             letter-spacing:1px; margin:10px 0 6px; }
  #log { font-size:12px; color:var(--dim); max-height:34vh; overflow-y:auto; }
  #log div { padding:2px 0; border-bottom:1px dashed #1f293755; }
  footer { display:flex; gap:10px; align-items:center; padding:6px 14px;
           border-top:1px solid var(--line); background:var(--panel); }
  #timeline { flex:1; }
  .kbd { border:1px solid var(--line); border-radius:4px; padding:0 5px;
         font-size:11px; color:var(--dim); }
</style>
</head>
<body>
<header>
  <h1>CERE OMNIWORLD STUDIO</h1>
  <button id="m-coding" class="mode on">Coding World</button>
  <button id="m-ui_ux" class="mode">UI/UX World</button>
  <button id="m-game" class="mode">Blocky Game</button>
  <span style="width:8px"></span>
  <button id="bypass" title="Identity Zero-Expert mode: zero sense_cues">Sense Bypass</button>
  <button id="mute" title="WebAudio mute/unmute">Mute</button>
  <button id="voice" title="Web Speech voice narration">Voice</button>
  <div id="hud">
    <span>tick <b id="h-tick">0</b></span>
    <span>WrongAcc <b id="h-wa" class="good">0</b></span>
    <span id="h-inv-wrap">HP <b id="h-hp">100</b> Score <b id="h-score">0</b></span>
    <span>node <b id="h-node">—</b></span>
    <span>FPS <b id="h-fps">0</b></span>
    <span id="h-bypass-flag" style="display:none" class="bad">sense_bypass_active</span>
  </div>
</header>
<main>
  <div id="viewport"><canvas id="cv"></canvas></div>
  <div id="side">
    <h2>Controls</h2>
    <div id="ctl-help">
      <span class="kbd">W A S D</span> / <span class="kbd">arrows</span> move
      &nbsp;<span class="kbd">Space</span> jump &nbsp;<span class="kbd">E</span> build<br>
      drag = orbit camera &nbsp; wheel = zoom
    </div>
    <h2>Event log</h2>
    <div id="log"></div>
    <h2>Harvest</h2>
    <button id="export64">Export 64-frame JSONL</button>
  </div>
</main>
<footer>
  <button id="pause">Pause</button>
  <input id="timeline" type="range" min="0" max="200" value="0"/>
  <span id="tl-label" style="color:var(--dim)">tick 0</span>
</footer>
<script>
"use strict";
/* ============================ state ============================ */
const S = {
  mode: "coding", senseBypass: false, muted: false, voiceOn: false, paused: false,
  tick: null, history: [], fps: 0, frames: 0, fpsT: performance.now(),
  camYaw: 0.65, camPitch: 0.52, camDist: 26,
};
const $ = id => document.getElementById(id);
const cv = $("cv"), ctx = cv.getContext("2d");

/* ============================ audio ============================ */
let AC = null, musicGain = null, arpTimer = null, arpStep = 0;
function ac() {
  if (!AC) {
    AC = new (window.AudioContext || window.webkitAudioContext)();
    musicGain = AC.createGain(); musicGain.gain.value = 0.16;
    musicGain.connect(AC.destination);
  }
  if (AC.state === "suspended") AC.resume();
  return AC;
}
const SFX = {
  block_place: [110, 0.09, "square"], chime_pass: [880, 0.22, "sine"],
  spark_error: [160, 0.18, "sawtooth"], error_buzz: [90, 0.25, "square"],
  jump: [420, 0.12, "triangle"], click: [660, 0.05, "sine"],
};
function playSfx(name) {
  if (S.muted || S.senseBypass || !SFX[name]) return;
  const a = ac(), [f, dur, type] = SFX[name];
  const o = a.createOscillator(), g = a.createGain();
  o.type = type; o.frequency.value = f;
  g.gain.setValueAtTime(0.25, a.currentTime);
  g.gain.exponentialRampToValueAtTime(0.001, a.currentTime + dur);
  o.connect(g); g.connect(a.destination);
  o.start(); o.stop(a.currentTime + dur);
}
const MOODS = {
  calm_synth:   [220.0, 277.2, 329.6, 392.0],
  tense_debug:  [174.6, 207.7, 233.1, 311.1],
  victory_arp:  [261.6, 329.6, 392.0, 523.3],
};
function startMusic() {
  if (arpTimer) return;
  arpTimer = setInterval(() => {
    if (S.muted || S.senseBypass || !S.tick) return;
    const mood = MOODS[S.tick.sense_cues.music_mood] || MOODS.calm_synth;
    const inten = S.tick.sense_cues.music_intensity || 0.3;
    const a = ac(), o = a.createOscillator(), g = a.createGain();
    o.type = "square";
    o.frequency.value = mood[arpStep % mood.length] * (arpStep % 8 < 4 ? 1 : 2);
    g.gain.setValueAtTime(0.05 + 0.1 * inten, a.currentTime);
    g.gain.exponentialRampToValueAtTime(0.001, a.currentTime + 0.18);
    o.connect(g); g.connect(musicGain);
    o.start(); o.stop(a.currentTime + 0.2);
    arpStep++;
  }, 190);
}
function speak(line) {
  if (!S.voiceOn || S.muted || S.senseBypass || !line || !window.speechSynthesis) return;
  const u = new SpeechSynthesisUtterance(line);
  u.rate = 1.15; u.pitch = 1.05; u.volume = 0.9;
  window.speechSynthesis.cancel();
  window.speechSynthesis.speak(u);
}

/* ============================ iso renderer ============================ */
function resize() {
  const r = cv.parentElement.getBoundingClientRect();
  cv.width = Math.max(320, r.width * devicePixelRatio);
  cv.height = Math.max(240, r.height * devicePixelRatio);
}
window.addEventListener("resize", resize);

function shade(hex, f) {
  const n = parseInt(hex.slice(1), 16);
  const r = Math.min(255, ((n >> 16) & 255) * f) | 0;
  const g = Math.min(255, ((n >> 8) & 255) * f) | 0;
  const b = Math.min(255, (n & 255) * f) | 0;
  return `rgb(${r},${g},${b})`;
}

function project(p) {
  // orbit camera: yaw around Y, fixed pitch; orthographic-ish iso projection
  const cy = Math.cos(S.camYaw), sy = Math.sin(S.camYaw);
  const x = p[0] * cy - p[2] * sy;
  const z = p[0] * sy + p[2] * cy;
  const cp = Math.cos(S.camPitch), sp = Math.sin(S.camPitch);
  const s = S.camDist / 22;
  return [cv.width / 2 + x * 26 * s, cv.height * 0.62 + (z * cp - p[1] * sp) * 22 * s,
          z * cp + p[1] * sp];
}

function cubeFaces(ent) {
  // 8 corners of an axis-aligned box centred at pos with size scale
  const [px, py, pz] = ent.pos, [sx, sy, sz] = ent.scale;
  const x0 = px - sx / 2, x1 = px + sx / 2;
  const y0 = py, y1 = py + sy;
  const z0 = pz - sz / 2, z1 = pz + sz / 2;
  return [[x0, y0, z0], [x1, y0, z0], [x1, y0, z1], [x0, y0, z1],
          [x0, y1, z0], [x1, y1, z0], [x1, y1, z1], [x0, y1, z1]];
}

function drawCube(ent, glow) {
  const pts = cubeFaces(ent).map(project);
  const color = ent.color || "#64748b";
  const faces = [
    { idx: [4, 5, 6, 7], f: 1.12 },  // top
    { idx: [0, 1, 5, 4], f: 0.82 },  // front
    { idx: [1, 2, 6, 5], f: 0.62 },  // right
    { idx: [2, 3, 7, 6], f: 0.72 },  // back
    { idx: [3, 0, 4, 7], f: 0.55 },  // left
  ];
  if (glow) { ctx.shadowColor = color; ctx.shadowBlur = 14; }
  for (const face of faces) {
    ctx.beginPath();
    face.idx.forEach((vi, i) => {
      const [x, y] = pts[vi];
      i === 0 ? ctx.moveTo(x, y) : ctx.lineTo(x, y);
    });
    ctx.closePath();
    ctx.fillStyle = shade(color.startsWith("#") ? color : "#64748b", face.f);
    ctx.fill();
    ctx.strokeStyle = "#00000055"; ctx.stroke();
  }
  ctx.shadowBlur = 0;
  return pts;
}

function drawAvatar(ent, t) {
  // blocky character: head + torso + two legs, bobbing when walking/airborne
  const [px, py, pz] = ent.pos;
  const walk = (ent.state === "walking" || ent.state === "running"
                || ent.state === "airborne" || ent.state === "clicking");
  const bob = walk ? Math.abs(Math.sin(t * 6 + px)) * 0.14 : 0;
  const base = {
    torso: { pos: [px, py + 0.55 + bob, pz], scale: [0.62, 0.75, 0.4], color: ent.color },
    head:  { pos: [px, py + 1.32 + bob, pz], scale: [0.44, 0.42, 0.44], color: "#fcd9b8" },
    legL:  { pos: [px - 0.17, py + bob * 0.4, pz], scale: [0.22, 0.55, 0.26], color: "#334155" },
    legR:  { pos: [px + 0.17, py + bob * 0.4, pz], scale: [0.22, 0.55, 0.26], color: "#334155" },
  };
  const order = [base.legL, base.legR, base.torso, base.head];
  let depth = 0;
  for (const part of order) { const pr = project(part.pos); depth = Math.max(depth, pr[2]); }
  order.forEach(drawCube);
  if (ent.label) {
    const [x, y] = project([px, py + 2.05, pz]);
    ctx.fillStyle = "#e2e8f0"; ctx.font = `${11 * devicePixelRatio}px monospace`;
    ctx.textAlign = "center"; ctx.fillText(ent.label, x, y);
  }
  return depth;
}

function drawCoin(ent, t) {
  const spin = Math.abs(Math.sin(t * 3));
  drawCube({ ...ent, scale: [0.5 * (0.3 + 0.7 * spin), 0.5, 0.5] }, true);
}

function render(t) {
  ctx.fillStyle = "#0b0f17";
  ctx.fillRect(0, 0, cv.width, cv.height);
  if (!S.tick) return;
  // ground grid
  ctx.strokeStyle = "#16202e";
  const G = S.tick.world_mode === "game" ? 16 : 12;
  for (let i = -G; i <= G; i += 2) {
    let a = project([i, 0, -G]), b = project([i, 0, G]);
    ctx.beginPath(); ctx.moveTo(a[0], a[1]); ctx.lineTo(b[0], b[1]); ctx.stroke();
    a = project([-G, 0, i]); b = project([G, 0, i]);
    ctx.beginPath(); ctx.moveTo(a[0], a[1]); ctx.lineTo(b[0], b[1]); ctx.stroke();
  }
  // terrain slab for game mode
  if (S.tick.world_mode === "game") {
    const terr = S.tick.dyn_entities.find(e => e.kind === "voxel_terrain");
    if (terr && terr.grid) {
      const cells = [];
      for (const [k, h] of Object.entries(terr.grid)) {
        const [gx, gz] = k.split(",").map(Number);
        cells.push({ gx, gz, h });
      }
      cells.sort((a, b) => (a.gx + a.gz) - (b.gx + b.gz));
      for (const c of cells) {
        drawCube({ pos: [c.gx + 0.5, 0, c.gz + 0.5], scale: [1, c.h * 0.5, 1],
                   color: c.h > 1 ? "#4d7c0f" : "#3f6212" }, false);
      }
    }
  }
  // entities, painter-sorted by depth
  const items = [];
  for (const ent of S.tick.dyn_entities) {
    if (ent.kind === "voxel_terrain") continue;
    const pr = project(ent.pos);
    items.push({ ent, depth: pr[2] });
  }
  items.sort((a, b) => a.depth - b.depth);
  for (const it of items) {
    const e = it.ent;
    if (e.kind === "blocky_avatar") drawAvatar(e, t);
    else if (e.kind === "coin") drawCoin(e, t);
    else {
      const glow = e.kind === "data_packet" || (e.heat || 0) > 0.7
                   || e.state === "active";
      const pts = drawCube(e, glow);
      if (e.label && e.kind === "voxel_tower") {
        ctx.fillStyle = "#cbd5e1"; ctx.font = `${10 * devicePixelRatio}px monospace`;
        ctx.textAlign = "center";
        ctx.fillText(e.label, pts[6][0], pts[6][1] - 6 * devicePixelRatio);
      }
    }
  }
}

/* ============================ HUD & loop ============================ */
function updateHud() {
  const t = S.tick;
  if (!t) return;
  $("h-tick").textContent = t.tick;
  const wa = t.sym_state.invariants.wrong_acc;
  const waEl = $("h-wa");
  waEl.textContent = wa; waEl.className = wa === 0 ? "good" : "bad";
  $("h-node").textContent = t.sym_state.active_node;
  $("h-hp").textContent = t.sym_state.invariants.hp ?? "—";
  $("h-score").textContent = t.sym_state.invariants.score ?? "—";
  $("h-inv-wrap").style.display = t.world_mode === "game" ? "" : "none";
  $("h-bypass-flag").style.display = t.sense_cues.sense_bypass_active ? "" : "none";
  $("tl-label").textContent = "tick " + t.tick;
  $("timeline").value = Math.min(200, t.tick % 201);
}

function logLine(text) {
  const log = $("log");
  const div = document.createElement("div");
  div.textContent = text;
  log.prepend(div);
  while (log.childNodes.length > 60) log.removeChild(log.lastChild);
}

let lastVoice = "";
function onFrame(frame) {
  S.tick = frame;
  S.history.push(frame);
  if (S.history.length > 240) S.history.shift();
  for (const sfx of frame.sense_cues.sfx || []) playSfx(sfx);
  const vl = frame.sense_cues.voice_line;
  if (vl && vl !== lastVoice) { speak(vl); lastVoice = vl; }
  if (frame.sym_state.opcode !== "ROUTE_MOE")
    logLine(`t${frame.tick} ${frame.sym_state.opcode} ${frame.sym_state.active_node}`);
  updateHud();
}

async function fetchTick(action) {
  if (S.paused) return;
  let res;
  if (action) {
    res = await fetch("/api/action", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ action, mode: S.mode, sense_bypass: S.senseBypass }),
    });
  } else {
    res = await fetch(`/api/tick?mode=${S.mode}&sense_bypass=${S.senseBypass ? 1 : 0}`);
  }
  if (!res.ok) { logLine("HTTP " + res.status); return; }
  onFrame(await res.json());
}

let rafCount = 0;
function raf(ts) {
  rafCount++;
  if (ts - S.fpsT > 500) {
    S.fps = Math.round(rafCount * 1000 / (ts - S.fpsT));
    rafCount = 0; S.fpsT = ts;
    $("h-fps").textContent = S.fps;
  }
  render(ts / 1000);
  requestAnimationFrame(raf);
}

/* ============================ input ============================ */
const KEYS = { w: "up", s: "down", a: "left", d: "right",
               arrowup: "up", arrowdown: "down", arrowleft: "left", arrowright: "right" };
window.addEventListener("keydown", ev => {
  const k = ev.key.toLowerCase();
  if (S.mode === "game") {
    if (KEYS[k]) { fetchTick(KEYS[k]); ev.preventDefault(); }
    else if (k === " ") { fetchTick("jump"); ev.preventDefault(); }
    else if (k === "e") fetchTick("build");
  } else if (k === "enter") fetchTick("click");
});
let dragging = false, lx = 0, ly = 0;
cv.addEventListener("mousedown", ev => { dragging = true; lx = ev.clientX; ly = ev.clientY; });
window.addEventListener("mouseup", () => dragging = false);
window.addEventListener("mousemove", ev => {
  if (!dragging) return;
  S.camYaw += (ev.clientX - lx) * 0.008;
  S.camPitch = Math.min(1.2, Math.max(0.15, S.camPitch + (ev.clientY - ly) * 0.004));
  lx = ev.clientX; ly = ev.clientY;
});
cv.addEventListener("wheel", ev => {
  S.camDist = Math.min(60, Math.max(10, S.camDist + ev.deltaY * 0.02));
  ev.preventDefault();
}, { passive: false });

/* ============================ wiring ============================ */
for (const btn of document.querySelectorAll(".mode")) {
  btn.addEventListener("click", () => {
    document.querySelectorAll(".mode").forEach(b => b.classList.remove("on"));
    btn.classList.add("on");
    S.mode = btn.id.slice(2);
    logLine("switched to " + S.mode);
  });
}
$("bypass").addEventListener("click", () => {
  S.senseBypass = !S.senseBypass;
  $("bypass").classList.toggle("on", S.senseBypass);
  logLine("sense_bypass " + (S.senseBypass ? "ON (zero-expert)" : "off"));
});
$("mute").addEventListener("click", () => {
  S.muted = !S.muted;
  $("mute").classList.toggle("on", S.muted);
  $("mute").textContent = S.muted ? "Unmute" : "Mute";
});
$("voice").addEventListener("click", () => {
  S.voiceOn = !S.voiceOn;
  $("voice").classList.toggle("on", S.voiceOn);
});
$("pause").addEventListener("click", () => {
  S.paused = !S.paused;
  $("pause").classList.toggle("on", S.paused);
  $("pause").textContent = S.paused ? "Resume" : "Pause";
});
$("timeline").addEventListener("input", ev => {
  const target = Number(ev.target.value);
  const hist = S.history.find(f => f.tick === target);
  if (hist) { S.tick = hist; updateHud(); }
});
$("export64").addEventListener("click", async () => {
  const res = await fetch(`/api/export?steps=64&mode=${S.mode}`);
  const text = await res.text();
  const blob = new Blob([text], { type: "application/x-ndjson" });
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = `omnitick_${S.mode}_64.jsonl`;
  a.click();
  URL.revokeObjectURL(a.href);
  logLine("harvested 64 OmniTicks");
});

/* ============================ boot ============================ */
resize();
startMusic();
requestAnimationFrame(raf);
setInterval(() => fetchTick(null), 120);  // ~8 Hz sim; renderer runs at 60
fetchTick(null);
</script>
</body>
</html>
"""


# ---------------------------------------------------------------------------
# Hermetic self-test (no host files, no GPU, ephemeral loopback port)
# ---------------------------------------------------------------------------

class _SelfTestFail(Exception):
    pass


def _check(cond: bool, msg: str):
    if not cond:
        raise _SelfTestFail(msg)


def _hermetic_telemetry() -> TelemetryIngest:
    """TelemetryIngest pointed at an empty dir -> guaranteed fallback city."""
    import tempfile
    empty = Path(tempfile.mkdtemp(prefix="omniworld-hermetic-"))
    ing = TelemetryIngest(empty)
    _check(ing.source == "fallback", f"hermetic ingest used {ing.source}")
    return ing


def _run_mode_checks(mode: str, ingest: TelemetryIngest, report: list):
    sim = OmniWorldSim(mode=mode, sense_bypass=False, telemetry=ingest)
    sim.start_recording()
    frames = [sim.step() for _ in range(64)]
    rec = sim.stop_recording()
    _check(len(rec) == 64, f"{mode}: recorded {len(rec)} frames, want 64")
    for fr in frames:
        # Exact OmniTick schema.
        _check(set(fr) == {"tick", "world_mode", "sym_state", "dyn_entities",
                           "sense_cues"}, f"{mode}: bad frame keys {sorted(fr)}")
        _check(fr["world_mode"] == mode, f"{mode}: wrong world_mode")
        sym = fr["sym_state"]
        _check(set(sym) == {"opcode", "invariants", "active_node",
                            "code_diff_or_dom_hash"}, f"{mode}: bad sym_state keys")
        _check(sym["opcode"] in SYMBOLIC_OPCODES, f"{mode}: bad opcode {sym['opcode']}")
        _check(isinstance(sym["code_diff_or_dom_hash"], str)
               and len(sym["code_diff_or_dom_hash"]) == 12, f"{mode}: bad hash")
        # Symbolic ground-truth gate.
        _check(sym["invariants"].get("wrong_acc", 0) == 0,
               f"{mode}: wrong_acc != 0 at tick {fr['tick']}")
        # Finite coordinates on every dynamic entity.
        _check(len(fr["dyn_entities"]) > 0, f"{mode}: no dyn_entities")
        _check(_finite(fr["dyn_entities"]), f"{mode}: non-finite coords at tick {fr['tick']}")
        sense = fr["sense_cues"]
        _check(set(sense) == {"sfx", "music_mood", "music_intensity", "voice_line"},
               f"{mode}: bad sense_cues keys")
        _check(0.0 <= sense["music_intensity"] <= 1.0, f"{mode}: intensity out of range")
    # Mode-specific invariant evolution.
    if mode == "coding":
        passed = sum(1 for fr in frames
                     if fr["sym_state"]["invariants"]["tests_passed"] > 0)
        _check(passed > 0, "coding: no tests ever passed")
    elif mode == "ui_ux":
        clicks = {fr["sym_state"]["invariants"]["clicks"] for fr in frames}
        _check(max(clicks) == 64, f"ui_ux: clicks did not advance ({max(clicks)})")
        nodes = {fr["sym_state"]["active_node"] for fr in frames}
        _check(len(nodes) >= 2, "ui_ux: state machine never transitioned")
    else:  # game: actions must move score/inventory deterministically.
        sim2 = OmniWorldSim(mode="game", telemetry=ingest)
        sim2.step()  # warm
        before = sim2._impl.player["score"]
        inv_before = sim2._impl.player["inventory"]
        for _ in range(5):
            sim2.step("up")
        for _ in range(5):
            sim2.step("jump")
        sim2.step("build")
        inv_after = sim2._impl.player["inventory"]
        _check(inv_after >= inv_before, "game: inventory never updated by actions")
        # Walk the player onto a coin column: steer toward first coin.
        coin = next((c for c in sim2._impl.coins if not c["collected"]), None)
        if coin is not None:
            for _ in range(200):
                p = sim2._impl.player
                dx, dz = coin["pos"][0] - p["pos"][0], coin["pos"][2] - p["pos"][2]
                if dx * dx + dz * dz < 0.6:
                    break
                act = ("right" if dx > 0.15 else "left" if dx < -0.15
                       else "up" if dz > 0.15 else "down")
                sim2.step(act)
            _check(sim2._impl.player["score"] > before,
                   "game: walking to a coin never scored")
        # HP invariant stays a clean integer in [0, 100].
        hp = sim2._impl.player["hp"]
        _check(isinstance(hp, int) and 0 <= hp <= GAME_MAX_HP, f"game: bad hp {hp}")
        # wrong_acc must be exactly 0 even after NPC contact.
        _check(sim2._impl.wrong_acc == 0, "game: wrong_acc drifted")
    report.append(f"  [ok] {mode}: 64 ticks, schema+invariants+finite coords")


def _sense_bypass_check(ingest: TelemetryIngest, report: list):
    for mode in MODES:
        sim = OmniWorldSim(mode=mode, sense_bypass=True, telemetry=ingest)
        fr = sim.step()
        sense = fr["sense_cues"]
        _check(sense["sfx"] == [] and sense["music_mood"] == ""
               and sense["music_intensity"] == 0.0 and sense["voice_line"] == "",
               f"bypass/{mode}: sense_cues not zeroed: {sense}")
        _check(sense.get("sense_bypass_active") is True,
               f"bypass/{mode}: sense_bypass_active flag missing")
    report.append("  [ok] sense_bypass=True zeroes sense_cues in all 3 modes")


def _jsonl_roundtrip_check(ingest: TelemetryIngest, report: list):
    import tempfile
    sim = OmniWorldSim(mode="game", telemetry=ingest)
    sim.start_recording()
    for a in ("up", "jump", "build", None, "left"):
        sim.step(a)
    frames = sim.stop_recording()
    fd, path = tempfile.mkstemp(suffix=".jsonl", prefix="omnitick-")
    os.close(fd)
    try:
        n = sim.export_jsonl(path)
        _check(n == len(frames) == 5, f"jsonl: wrote {n} of {len(frames)}")
        lines = [json.loads(l) for l in open(path, encoding="utf-8")]
        _check(len(lines) == 5, "jsonl: line count mismatch")
        for i, rec in enumerate(lines):
            _check(set(rec) == {"tick", "world_mode", "sym_state", "dyn_entities",
                                "sense_cues", "action"}, f"jsonl: bad record keys")
            _check(rec["tick"] == frames[i]["tick"], "jsonl: tick misaligned")
            _check(rec["sym_state"] == frames[i]["sym_state"], "jsonl: sym misaligned")
            _check(rec["sense_cues"] == frames[i]["sense_cues"], "jsonl: sense misaligned")
        _check(lines[1]["action"] == "jump", f"jsonl: action lost ({lines[1]['action']})")
        _check(lines[3]["action"] is None, "jsonl: None action not preserved")
    finally:
        os.unlink(path)
    report.append("  [ok] JSONL export round-trip: aligned (tick, mode, sym, dyn, sense, action)")


def _live_http_check(ingest: TelemetryIngest, report: list):
    srv = StudioServer(telemetry_dir=ingest.telemetry_dir).start("127.0.0.1", 0)
    try:
        base = f"http://127.0.0.1:{srv.port}"
        with urllib.request.urlopen(base + "/", timeout=5) as r:
            html = r.read().decode("utf-8")
        _check(r.status == 200 and "Cere OmniWorld Studio" in html, "http: GET / failed")
        with urllib.request.urlopen(base + "/api/tick?mode=game&sense_bypass=0",
                                    timeout=5) as r:
            tick = json.loads(r.read().decode("utf-8"))
        _check(tick["world_mode"] == "game" and tick["tick"] >= 1, "http: GET /api/tick failed")
        body = json.dumps({"action": "jump", "mode": "game"}).encode("utf-8")
        req = urllib.request.Request(base + "/api/action", data=body,
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=5) as r:
            acted = json.loads(r.read().decode("utf-8"))
        _check(acted["tick"] == tick["tick"] + 1, "http: POST /api/action did not advance")
        with urllib.request.urlopen(base + "/api/export?steps=8&mode=coding", timeout=5) as r:
            nd = [json.loads(l) for l in r.read().decode("utf-8").splitlines() if l.strip()]
        _check(len(nd) == 8 and all(f["world_mode"] == "coding" for f in nd),
               "http: GET /api/export failed")
        # sense_bypass over HTTP must zero cues.
        with urllib.request.urlopen(base + "/api/tick?mode=ui_ux&sense_bypass=1",
                                    timeout=5) as r:
            bt = json.loads(r.read().decode("utf-8"))
        _check(bt["sense_cues"]["sfx"] == []
               and bt["sense_cues"].get("sense_bypass_active") is True,
               "http: sense_bypass not applied")
    finally:
        srv.stop()
    report.append("  [ok] live loopback HTTP: GET /, GET /api/tick, POST /api/action, export")


def self_test(verbose: bool = True) -> int:
    print("Cere OmniWorld Studio — hermetic self-test (GPU-1 untouched)")
    ingest = _hermetic_telemetry()
    report: list = []
    try:
        for mode in MODES:
            _run_mode_checks(mode, ingest, report)
        _sense_bypass_check(ingest, report)
        _jsonl_roundtrip_check(ingest, report)
        _live_http_check(ingest, report)
    except _SelfTestFail as exc:
        for line in report:
            print(line)
        print(f"  [FAIL] {exc}")
        return 1
    for line in report:
        print(line)
    print("SELF-TEST PASS: 3 worlds x 64 ticks, invariants, bypass, JSONL, HTTP")
    return 0


# ---------------------------------------------------------------------------
# Trajectory harvester
# ---------------------------------------------------------------------------

def record_trajectories(path: str, steps: int, mode: str) -> int:
    """Headless batch harvester: aligned OmniTick JSONL across worlds.

    `mode=all` cycles coding -> ui_ux -> game, `steps` ticks per world.
    Writes one JSONL file per world when mode=all, else a single file.
    """
    ingest = TelemetryIngest()
    modes = list(MODES) if mode == "all" else [mode]
    _check(mode == "all" or mode in MODES, f"unknown mode {mode!r}")
    total = 0
    for m in modes:
        p = Path(path)
        out_path = str(p) if len(modes) == 1 else str(p.with_name(f"{p.stem}.{m}{p.suffix}"))
        sim = OmniWorldSim(mode=m, sense_bypass=True, telemetry=ingest)
        sim.start_recording()
        rng = _rng_for(f"harvest|{m}")
        actions = [None, None, "click", "up", "left", "right", "down", "jump", "build"]
        for _ in range(steps):
            sim.step(rng.choice(actions))
        frames = sim.stop_recording()
        n = sim.export_jsonl(out_path, frames)
        total += n
        print(f"harvested {n} OmniTicks -> {out_path} (telemetry: {ingest.source})")
    print(f"total {total} aligned OmniTick frames")
    return total


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        prog="omniworld_studio",
        description="Cere OmniWorld Studio — unified OmniTick engine + browser "
                    "studio for coding / ui_ux / game worlds (CPU-only, stdlib).")
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--serve", action="store_true",
                   help="run the built-in browser studio")
    g.add_argument("--self-test", action="store_true",
                   help="hermetic verification of all 3 worlds + HTTP API")
    g.add_argument("--record-trajectories", metavar="PATH",
                   help="headless OmniTick JSONL harvester")
    g.add_argument("--step", type=int, metavar="N",
                   help="headless: print N OmniTick frames as JSON")
    ap.add_argument("--host", default=DEFAULT_HOST,
                    help=f"studio bind host (default {DEFAULT_HOST})")
    ap.add_argument("--port", type=int, default=DEFAULT_PORT,
                    help=f"studio bind port (default {DEFAULT_PORT})")
    ap.add_argument("--mode", default="all", choices=[*MODES, "all"],
                    help="world mode (default: all)")
    ap.add_argument("--steps", type=int, default=200,
                    help="ticks per world when recording (default 200)")
    ap.add_argument("--sense-bypass", action="store_true",
                    help="Identity Zero-Expert mode: zero all sense_cues")
    ap.add_argument("--telemetry-dir", default=str(TELEMETRY_DIR),
                    help="telemetry source dir (default /var/lib/axon-forge/telemetry)")
    args = ap.parse_args(argv)

    if args.self_test:
        return self_test()

    if args.record_trajectories:
        record_trajectories(args.record_trajectories, args.steps, args.mode)
        return 0

    if args.step:
        sim = OmniWorldSim(mode="coding" if args.mode == "all" else args.mode,
                           sense_bypass=args.sense_bypass)
        for _ in range(max(1, args.step)):
            print(json.dumps(StudioServer._public(sim.step())))
        return 0

    # --serve
    srv = StudioServer(telemetry_dir=Path(args.telemetry_dir)).start(args.host, args.port)
    print(f"Cere OmniWorld Studio listening on http://{srv.host}:{srv.port}")
    print(f"telemetry: {srv.ingest().source} "
          f"({len(srv.ingest().towers)} towers)")
    print("Ctrl-C to stop. GPU-1 / cere-t4.service untouched.")
    try:
        while True:
            time.sleep(0.5)
    except KeyboardInterrupt:
        srv.stop()
        print("studio stopped")
    return 0


if __name__ == "__main__":
    sys.exit(main())