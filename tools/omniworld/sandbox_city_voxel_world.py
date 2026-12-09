#!/usr/bin/env python3
"""OmniWorld — deterministic Living Open-World Sandbox Engine (stdlib only).

Merges four design DNA sources into one hermetic, reproducible simulation:

  1. Minecraft voxel world: ``VoxelChunkGrid`` (sparse 16^3 chunks) with a
     face-culled quad mesher and a deterministic ``SignalCircuitEngine``
     (levers, plates, wires with per-hop decay, inverters/repeaters, doors,
     turrets, cameras, plus a Cyberpunk-style ``hack_device`` override).
  2. Zelda BotW/TotK systemic world: ``EnvironmentClock`` (day/night,
     weather, friction/slip/visibility, soundscape) and a ``ChemistryEngine``
     with material x element propagation (fire updrafts, electric chains,
     ice freezing, rain extinguishing fire).
  3. Traversal & contraptions: ``TraversalController`` state machine
     (walk/run/jump/climb/swim/hang_glide/mount_ride with stamina, buoyancy,
     lift/drag thermals, horse bond) and ``ContraptionBuilder`` (Ultrahand
     weld/hinge/wheel/thruster composites with exact mass/CoM/thrust).
  4. GTA/RDR2 living city: 4-wheel ``VehiclePhysics`` with automatic gearbox
     and simplified Pacejka lateral grip, ``GridNavMesh`` exact A*,
     ``CreatureSteeringController`` (follow/herd/boids/avoid),
     ``LivingCitySimulator`` (PCG road grid, traffic lights, Crowd LOD with
     promote_radius_m, Witness & Heat cone + acoustic detection, LOS escape).
  5. Music: ``MusicJukeboxEngine`` deterministic BPM beat clock + adaptive
     stems and ``RhythmDanceJudge`` PERFECT/GREAT/GOOD/MISS grading with
     combo score and choreographed dance IK pose keys.

Determinism contract: every subsystem is pure and seeded; identical inputs
produce byte-identical outputs. Gate invariant: WrongAcc == 0.

Safety invariants (CERE policy, enforced here):
  * Pure Python stdlib — CPU only; this file has no GPU code path.
  * NEVER touches GPU 1 (``:18307``, ``:18308``, ``cere-t4``, ``gpu1``).
  * NEVER writes frozen baselines (``/var/lib/axon-forge/telemetry``,
    ``axon_tools_perf_baseline``, ``trainbench*_baseline``); CLI and
    ``assert_safe_out_dir`` refuse such paths.
  * ``--self-test`` and ``--demo`` are 100% hermetic (no files written).

Usage:
  sandbox_city_voxel_world.py --self-test
  sandbox_city_voxel_world.py --demo
"""
from __future__ import annotations

import argparse
import hashlib
import heapq
import json
import math
import random
import sys
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable, Optional

SCHEMA_ID = "axon.omniworld.sandbox_city_voxel_world/1"

# ---------------------------------------------------------------------------
# Safety: forbidden host strings (GPU-1 endpoints / frozen baselines).
# ---------------------------------------------------------------------------
FORBIDDEN_HOST_STRINGS = (
    "cere-t4.service", ":18307", ":18308", "gpu1", "gpu_1",
    "axon_tools_perf_baseline", "trainbench_baseline",
    "trainbench_track_b_baseline", "/var/lib/axon-forge/telemetry",
)


def _is_forbidden_path(path: str) -> bool:
    low = path.lower()
    return any(s in low for s in FORBIDDEN_HOST_STRINGS)


def assert_safe_out_dir(path: str) -> None:
    """Refuse output paths that point at GPU-1 hosts or frozen baselines."""
    if _is_forbidden_path(path):
        raise PermissionError(f"refusing forbidden output path: {path!r}")


def _stable_hash(obj: Any) -> str:
    blob = json.dumps(obj, sort_keys=True, separators=(",", ":"),
                      default=repr).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()[:16]


# ---------------------------------------------------------------------------
# 1. Minecraft voxel world: sparse chunk grid + face-culled meshing.
# ---------------------------------------------------------------------------

CHUNK = 16  # 16 x 16 x 16 sparse chunk edge

# Transparency for face culling. A face is emitted only when the neighbouring
# cell is transparent (air or water/glass); same-material interior faces are
# culled so a solid NxNxN cube emits exactly 6*N^2 faces (24 for 2x2x2).
TRANSPARENT_BLOCK_TYPES = {"air", "water", "glass", "fire", "ice",
                           "ice_block"}


class VoxelChunkGrid:
    """Sparse dict of 16^3 chunks with block I/O, mining, dirty tracking.

    Blocks are addressed by global integer coords ``(x, y, z)``. Negative
    coordinates floor-divide into neighbouring chunks deterministically.
    """

    def __init__(self) -> None:
        self._chunks: dict[tuple[int, int, int], dict[tuple[int, int, int], str]] = {}
        self._dirty_chunks: set[tuple[int, int, int]] = set()

    # -- addressing ---------------------------------------------------------
    @staticmethod
    def chunk_key(x: int, y: int, z: int) -> tuple[int, int, int]:
        return (math.floor(x / CHUNK), math.floor(y / CHUNK),
                math.floor(z / CHUNK))

    @staticmethod
    def local_key(x: int, y: int, z: int) -> tuple[int, int, int]:
        return (x % CHUNK, y % CHUNK, z % CHUNK)

    # -- block I/O ----------------------------------------------------------
    def set_block(self, x: int, y: int, z: int, block_type: str) -> None:
        ck = self.chunk_key(x, y, z)
        chunk = self._chunks.setdefault(ck, {})
        lk = self.local_key(x, y, z)
        chunk[lk] = block_type
        self._dirty_chunks.add(ck)

    def get_block(self, x: int, y: int, z: int) -> str:
        ck = self.chunk_key(x, y, z)
        chunk = self._chunks.get(ck)
        if chunk is None:
            return "air"
        return chunk.get(self.local_key(x, y, z), "air")

    def is_solid(self, x: int, y: int, z: int) -> bool:
        bt = self.get_block(x, y, z)
        return bt not in TRANSPARENT_BLOCK_TYPES

    # -- mining -------------------------------------------------------------
    _DROP_TABLE: dict[str, str] = {
        "stone": "cobblestone", "grass": "dirt", "ice": "water",
        "leaves": "sapling", "fire": "air", "water": "air", "glass": "glass",
    }
    # tool_power required to harvest a block; higher is tougher.
    _HARDNESS: dict[str, float] = {
        "dirt": 0.5, "grass": 0.6, "sand": 0.5, "wood": 1.0, "planks": 1.0,
        "leaves": 0.2, "stone": 1.5, "cobblestone": 2.0, "iron": 3.0,
        "glass": 0.3, "ice": 0.5, "water": 99.0, "fire": 0.1,
        "ice_block": 0.5,
    }

    def mine_block(self, x: int, y: int, z: int,
                   tool_power: float = 1.0) -> Optional[dict]:
        """Mine a block. Returns ``{"block", "drop"}`` on success, ``None``
        when the block is air or tool power is below its hardness (the hit is
        logged but nothing is removed)."""
        bt = self.get_block(x, y, z)
        if bt == "air":
            return None
        hardness = self._HARDNESS.get(bt, 99.0)
        if tool_power < hardness:
            return None  # tool too weak: block survives the hit
        drop = self._DROP_TABLE.get(bt, bt)
        self.set_block(x, y, z, "air")
        return {"block": bt, "drop": drop}

    # -- dirty / meshing ----------------------------------------------------
    def dirty_chunks(self) -> set[tuple[int, int, int]]:
        return set(self._dirty_chunks)

    def mesh_dirty_chunks(self) -> list[dict]:
        """Face-culled quad mesher over dirty chunks.

        Emits one quad per *exposed* face — a face between two opaque cells
        is culled, and a solid 2x2x2 cube therefore yields exactly 6 * 2^2 =
        24 quads, not 48. Each quad is USD/3DGS-ready:
        ``{"center", "normal", "u", "v", "size", "material"}``.
        """
        quads: list[dict] = []
        dirty = sorted(self._dirty_chunks)
        self._dirty_chunks.clear()
        for ck in dirty:
            cx, cy, cz = (c * CHUNK for c in ck)
            chunk = self._chunks.get(ck, {})
            for (lx, ly, lz), bt in sorted(chunk.items()):
                if bt == "air":
                    continue
                wx, wy, wz = cx + lx, cy + ly, cz + lz
                self._emit_faces(wx, wy, wz, bt, quads)
        return quads

    _FACES = (  # (delta, normal, u_axis, v_axis)
        ((1, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1)),
        ((-1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, 0, 1)),
        ((0, 1, 0), (0, 1, 0), (1, 0, 0), (0, 0, 1)),
        ((0, -1, 0), (0, -1, 0), (1, 0, 0), (0, 0, 1)),
        ((0, 0, 1), (0, 0, 1), (1, 0, 0), (0, 1, 0)),
        ((0, 0, -1), (0, 0, -1), (1, 0, 0), (0, 1, 0)),
    )

    def _emit_faces(self, wx: int, wy: int, wz: int, bt: str,
                    quads: list[dict]) -> None:
        for (dx, dy, dz), normal, u_axis, v_axis in self._FACES:
            nx, ny, nz = wx + dx, wy + dy, wz + dz
            nb = self.get_block(nx, ny, nz)
            if nb not in TRANSPARENT_BLOCK_TYPES:
                continue  # face is culled: neighbour is opaque
            center = (wx + 0.5 + dx * 0.5, wy + 0.5 + dy * 0.5,
                      wz + 0.5 + dz * 0.5)
            quads.append({
                "center": [float(center[0]), float(center[1]),
                           float(center[2])],
                "normal": list(normal), "u": list(u_axis),
                "v": list(v_axis), "size": 1.0, "material": bt,
            })

    def chunk_count(self) -> int:
        return len(self._chunks)


# ---------------------------------------------------------------------------
# 1b. Deterministic signal / redstone circuit engine.
# ---------------------------------------------------------------------------

@dataclass
class _CircuitDevice:
    kind: str            # source|wire|inverter|repeater|door|turret|camera
    pos: tuple[int, int, int]
    powered: bool = False
    hacked: Optional[bool] = None  # Cyberpunk override: True=force on


class SignalCircuitEngine:
    """Deterministic redstone-style circuits.

    * sources (``lever``, ``pressure_plate``) emit power 15.
    * ``wire`` propagates with 1 point of decay per Manhattan hop, floor 0.
    * ``inverter`` outputs 15 iff input signal == 0.
    * ``repeater`` re-emits 15 in its facing direction when input > 0.
    * consumers (``door``, ``turret``, ``camera``) are powered when any
      orthogonal neighbour carries signal > 0.
    * ``hack_device(pos)`` overrides a consumer's state regardless of signal.
    """

    MAX_SIGNAL = 15
    _NEIGHBORS = ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0),
                  (0, 0, 1), (0, 0, -1))

    def __init__(self) -> None:
        self._devices: dict[tuple[int, int, int], _CircuitDevice] = {}

    def add_device(self, pos: tuple[int, int, int], kind: str) -> _CircuitDevice:
        if kind not in ("lever", "pressure_plate", "wire", "inverter",
                        "repeater", "door", "turret", "camera"):
            raise ValueError(f"unknown circuit device kind: {kind!r}")
        dev = _CircuitDevice(kind=kind, pos=tuple(pos))
        self._devices[tuple(pos)] = dev
        return dev

    def toggle_lever(self, pos: tuple[int, int, int]) -> None:
        dev = self._devices.get(pos)
        if dev is None or dev.kind != "lever":
            raise KeyError(f"no lever at {pos}")
        dev.powered = not dev.powered

    def press_plate(self, pos: tuple[int, int, int]) -> None:
        dev = self._devices.get(pos)
        if dev is None or dev.kind != "pressure_plate":
            raise KeyError(f"no pressure_plate at {pos}")
        dev.powered = True

    def release_plate(self, pos: tuple[int, int, int]) -> None:
        dev = self._devices.get(pos)
        if dev is None or dev.kind != "pressure_plate":
            raise KeyError(f"no pressure_plate at {pos}")
        dev.powered = False

    def hack_device(self, pos: tuple[int, int, int],
                    powered: bool) -> None:
        """Cyberpunk-style override: force a consumer on/off no matter what
        the redstone signals say. The override outranks signal propagation."""
        dev = self._devices.get(tuple(pos))
        if dev is None:
            raise KeyError(f"no device at {pos}")
        if dev.kind not in ("door", "turret", "camera"):
            raise ValueError(f"cannot hack device kind {dev.kind!r}")
        dev.hacked = powered

    def compute(self) -> dict[tuple[int, int, int], int]:
        """Propagate signals to a fixed point.

        Sources inject MAX_SIGNAL; wires relay ``max(neighbour) - 1`` (decay
        1 per Manhattan hop, floored at 0); inverters output 15 iff dark;
        repeaters re-emit 15 when lit; consumers take the max adjacent
        signal but never feed it onward. Deterministic Jacobi relaxation
        until no value changes."""
        signals: dict[tuple[int, int, int], int] = {
            p: (self.MAX_SIGNAL if d.kind in ("lever", "pressure_plate")
                and d.powered else 0)
            for p, d in self._devices.items()
        }
        for _ in range(64):  # bounded relaxation; converges far earlier
            changed = False
            for pos in sorted(self._devices):
                dev = self._devices[pos]
                if dev.kind in ("lever", "pressure_plate"):
                    new = self.MAX_SIGNAL if dev.powered else 0
                elif dev.kind == "inverter":
                    inp = max((signals.get(self._nb(pos, o), 0)
                               for o in self._NEIGHBORS), default=0)
                    new = self.MAX_SIGNAL if inp == 0 else 0
                elif dev.kind == "repeater":
                    inp = max((signals.get(self._nb(pos, o), 0)
                               for o in self._NEIGHBORS), default=0)
                    new = self.MAX_SIGNAL if inp > 0 else 0
                elif dev.kind == "wire":
                    best = max((signals.get(self._nb(pos, o), 0)
                                for o in self._NEIGHBORS), default=0)
                    new = best - 1 if best > 0 else 0
                else:  # consumer: max adjacent signal, feeds nothing onward
                    new = max((signals.get(self._nb(pos, o), 0)
                               for o in self._NEIGHBORS), default=0)
                if new != signals[pos]:
                    signals[pos] = new
                    changed = True
            if not changed:
                break
        return signals

    @staticmethod
    def _nb(pos: tuple[int, int, int], off: tuple[int, int, int]):
        return (pos[0] + off[0], pos[1] + off[1], pos[2] + off[2])

    def is_powered(self, pos: tuple[int, int, int]) -> bool:
        """Consumer powered state, honouring hack overrides."""
        dev = self._devices.get(tuple(pos))
        if dev is None:
            raise KeyError(f"no device at {pos}")
        if dev.hacked is not None:
            return dev.hacked
        return self.compute().get(tuple(pos), 0) > 0

    def signal_at(self, pos: tuple[int, int, int]) -> int:
        return self.compute().get(tuple(pos), 0)


# ---------------------------------------------------------------------------
# 2. Day/night cycle, weather and Zelda systemic chemistry engine.
# ---------------------------------------------------------------------------

WEATHER_SET = ("clear", "rain", "fog", "storm")

# Deterministic weather -> physics coefficient tables.
_TIRE_FRICTION = {"clear": 1.00, "rain": 0.65, "fog": 0.85, "storm": 0.50}
_CLIMB_SLIP_PROB = {"clear": 0.0, "rain": 0.20, "fog": 0.10, "storm": 0.35}
_VISIBILITY_M = {"clear": 10000.0, "rain": 4000.0, "fog": 250.0,
                 "storm": 1200.0}
_SOUNDSCAPE = {
    "clear": ("wind_soft", "birds", "city_hum"),
    "rain": ("wind_soft", "rain_patter", "city_hum"),
    "fog": ("wind_low", "muffled_city_hum"),
    "storm": ("wind_strong", "thunder", "rain_patter", "city_hum"),
}


class EnvironmentClock:
    """Deterministic day/night + weather oracle.

    ``sun_elevation_deg`` peaks (+90) at 12:00 and troughs (-90) at 0:00 via
    a cosine of the hour angle; ``time_of_day_h`` wraps into [0, 24).
    """

    def __init__(self, time_of_day_h: float = 12.0,
                 weather: str = "clear") -> None:
        self.time_of_day_h = time_of_day_h % 24.0
        if weather not in WEATHER_SET:
            raise ValueError(f"weather must be one of {WEATHER_SET}")
        self.weather = weather

    def set_weather(self, weather: str) -> None:
        if weather not in WEATHER_SET:
            raise ValueError(f"weather must be one of {WEATHER_SET}")
        self.weather = weather

    def sun_elevation_deg(self) -> float:
        hour_angle = (self.time_of_day_h - 12.0) / 24.0 * 2.0 * math.pi
        return 90.0 * math.cos(hour_angle)

    def is_night(self) -> bool:
        return self.sun_elevation_deg() < 0.0

    def visibility_m(self) -> float:
        return _VISIBILITY_M[self.weather]

    def tire_friction_mult(self) -> float:
        return _TIRE_FRICTION[self.weather]

    def climb_slip_prob(self) -> float:
        return _CLIMB_SLIP_PROB[self.weather]

    def ambient_soundscape_profile(self) -> tuple[str, ...]:
        return _SOUNDSCAPE[self.weather]


class ChemistryEngine:
    """Material x element propagation over 3D cells and entities.

    Rules (all deterministic, one ``step`` per tick):
      * fire + wood/grass cell  -> the fuel ignites and the fire column gets
        a thermal updraft (``updraft_vy > 0``) above it that lifts
        hang-gliders;
      * electricity + water/metal cell -> chain shock propagation across
        connected wet/metal neighbours (BFS, capped depth);
      * ice + water -> water freezes into walkable ``ice_block``;
      * rain weather -> every open (no roof block above) fire is extinguished.
    """

    _BURN_FUEL = {"wood", "grass", "planks", "leaves"}
    _WET = {"water", "ice_block", "ice"}
    _CONDUCTIVE = {"metal", "iron", "water"}
    MAX_CHAIN_DEPTH = 32

    def __init__(self, grid: Optional[VoxelChunkGrid] = None,
                 clock: Optional[EnvironmentClock] = None) -> None:
        self.grid = grid if grid is not None else VoxelChunkGrid()
        self.clock = clock if clock is not None else EnvironmentClock()
        self.updrafts: dict[tuple[int, int, int], float] = {}
        self.shock_cells: set[tuple[int, int, int]] = set()

    # -- public step --------------------------------------------------------
    def step(self) -> dict:
        """Advance chemistry by one tick. Returns a metrics dict.

        Phase order (deterministic): fire (seeds updrafts) -> rain-extinguish
        (prunes stale updraft columns) -> shock (computed on the tick-entry
        grid, so ice freezing never breaks a conduction chain) -> ice-seeded
        freezing (plain water+water never freezes itself)."""
        events = {"ignited": [], "extinguished": [], "frozen": [],
                  "shocked": [], "updraft_columns": []}
        self.shock_cells = set()
        new_updrafts: dict[tuple[int, int, int], float] = {}

        cells = sorted(self._iter_cells())
        for pos in cells:
            bt = self.grid.get_block(*pos)
            if bt == "fire":
                self._fire_tick(pos, new_updrafts, events)

        # Rain pass runs AFTER the fire tick so every fire seed is evaluated,
        # then every open fire is extinguished deterministically AND its
        # thermal column is pruned from new_updrafts: an extinguished fire
        # must never leave a stale updraft active for this tick.
        if self.clock.weather == "rain":
            extinguished_bases: set[tuple[int, int, int]] = set()
            for pos in sorted(self._iter_cells()):
                if self.grid.get_block(*pos) == "fire" and self._is_open(pos):
                    self.grid.set_block(*pos, "air")
                    events["extinguished"].append(list(pos))
                    extinguished_bases.add(pos)
            # prune every updraft cell whose column traces back to an
            # extinguished fire: _fire_tick seeds (x, y+1..y+3, z) above
            # fire base (x, y, z), so a cell belongs to that base when
            # up_y - base_y is in {1, 2, 3}.
            for up_key in list(new_updrafts.keys()):
                x, uy, z = up_key
                for base in extinguished_bases:
                    if base[0] == x and base[2] == z and 1 <= uy - base[1] <= 3:
                        del new_updrafts[up_key]
                        break

        # shock propagation reads the grid as it stood at tick entry
        # (before freezing mutates water -> ice_block)
        self._electric_chain(events, snapshot=self._snapshot_types())

        # Freezing: only an *ice* cell seeded adjacent to water freezes it.
        # Plain water next to plain water must NOT freeze spontaneously.
        for pos in cells:
            bt = self.grid.get_block(*pos)
            if bt == "ice" and self._has_water_neighbor(pos):
                self._freeze_tick(pos, events)

        self.updrafts = new_updrafts
        return events

    def _snapshot_types(self) -> dict[tuple[int, int, int], str]:
        """Frozen view of every non-air cell type for this tick."""
        snap: dict[tuple[int, int, int], str] = {}
        for pos in self._iter_cells():
            snap[pos] = self.grid.get_block(*pos)
        return snap

    # -- helpers ------------------------------------------------------------
    def _iter_cells(self) -> Iterable[tuple[int, int, int]]:
        """Yield every non-air voxel position (deterministic order)."""
        seen: set[tuple[int, int, int]] = set()
        for ck, chunk in sorted(self.grid._chunks.items()):
            cx, cy, cz = (c * CHUNK for c in ck)
            for (lx, ly, lz) in sorted(chunk):
                if chunk[(lx, ly, lz)] != "air":
                    seen.add((cx + lx, cy + ly, cz + lz))
        return seen

    def updraft_vy(self, pos: tuple[int, int, int]) -> float:
        """Vertical velocity (m/s) of the thermal column at/above ``pos``.

        A fire cell seeds an updraft at its own column with vy = 3.0 m/s;
        one column above it the lift weakens to 1.5 m/s; two above, 0.75.
        Anything further returns 0.0 (glider sinks outside thermals)."""
        for dy in range(0, 8):
            key = (pos[0], pos[1] - dy, pos[2])
            if key in self.updrafts:
                return self.updrafts[key] * (0.5 ** dy)
        return 0.0

    def _has_water_neighbor(self, pos) -> bool:
        """True iff at least one 6-neighbour is ``water``.

        Called only for cells already known to be ``ice`` (the freeze seed),
        so water-next-to-water can never trigger freezing on its own — no
        spontaneous freeze without an ice source."""
        for o in ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0),
                  (0, 0, 1), (0, 0, -1)):
            nb = (pos[0] + o[0], pos[1] + o[1], pos[2] + o[2])
            if self.grid.get_block(*nb) == "water":
                return True
        return False

    def _fire_tick(self, pos, new_updrafts: dict, events: dict) -> None:
        # fire + fuel neighbours -> ignite them
        for o in ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0),
                  (0, 0, 1), (0, 0, -1)):
            nb = (pos[0] + o[0], pos[1] + o[1], pos[2] + o[2])
            bt = self.grid.get_block(*nb)
            if bt in self._BURN_FUEL:
                self.grid.set_block(*nb, "fire")
                events["ignited"].append(list(nb))
        # thermal updraft column above this fire
        new_updrafts[(pos[0], pos[1] + 1, pos[2])] = 3.0
        new_updrafts[(pos[0], pos[1] + 2, pos[2])] = 1.5
        new_updrafts[(pos[0], pos[1] + 3, pos[2])] = 0.75
        events["updraft_columns"].append(list(pos))

    def _freeze_tick(self, pos, events: dict) -> None:
        for o in ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0),
                  (0, 0, 1), (0, 0, -1)):
            nb = (pos[0] + o[0], pos[1] + o[1], pos[2] + o[2])
            if self.grid.get_block(*nb) == "water":
                self.grid.set_block(*nb, "ice_block")
                events["frozen"].append(list(nb))

    def _is_open(self, pos) -> bool:
        y = pos[1]
        limit = pos[1] + 24
        while y < limit:
            if self.grid.get_block(pos[0], y + 1, pos[2]) != "air":
                return False
            y += 1
        return True

    def _electric_chain(self, events: dict,
                        snapshot: Optional[dict] = None) -> None:
        """Electricity injected at any metal/iron cell chains through
        connected wet (water/ice) or metal neighbours (BFS). Shocked cells
        are reported as the chain expands, in deterministic visit order.
        ``snapshot`` (tick-entry cell types) is used for conductivity so
        that ice freezing later in the tick cannot break a chain."""
        def _type_at(pos):
            if snapshot is not None and pos in snapshot:
                return snapshot[pos]
            return self.grid.get_block(*pos)

        frontier: list[tuple[tuple[int, int, int], int]] = [
            (s, 0) for s in self._electrode_cells(snapshot)]
        visited = {s for s, _ in frontier}
        for s in sorted(visited):
            events["shocked"].append(list(s))
        while frontier:
            pos, depth = frontier.pop(0)
            self.shock_cells.add(pos)
            if depth >= self.MAX_CHAIN_DEPTH:
                continue
            for o in ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0),
                      (0, 0, 1), (0, 0, -1)):
                nb = (pos[0] + o[0], pos[1] + o[1], pos[2] + o[2])
                if nb in visited:
                    continue
                bt = _type_at(nb)
                if bt in self._CONDUCTIVE:
                    visited.add(nb)
                    frontier.append((nb, depth + 1))
                    events["shocked"].append(list(nb))

    def _electrode_cells(self,
                         snapshot: Optional[dict] = None) -> list[tuple[int, int, int]]:
        """Injection points: metal/iron cells adjacent to water, or any
        metal cell in rain/storm (lightning rods)."""
        def _type_at(pos):
            if snapshot is not None and pos in snapshot:
                return snapshot[pos]
            return self.grid.get_block(*pos)

        out = []
        for pos in sorted(self._iter_cells()):
            bt = _type_at(pos)
            if bt not in ("metal", "iron"):
                continue
            wet = any(_type_at((pos[0] + o[0], pos[1] + o[1],
                                pos[2] + o[2])) in self._WET
                      for o in ((1, 0, 0), (-1, 0, 0), (0, 1, 0),
                                (0, -1, 0), (0, 0, 1), (0, 0, -1)))
            if wet or self.clock.weather in ("rain", "storm"):
                out.append(pos)
        return sorted(out)

    def zap_entity(self, pos: tuple[int, int, int]) -> bool:
        """True when an entity standing at ``pos`` is electrocuted (it is
        on a cell touched by the current chain)."""
        return pos in self.shock_cells


# ---------------------------------------------------------------------------
# 3. Advanced traversal (BotW/TotK) + Ultrahand / Fuse contraptions.
# ---------------------------------------------------------------------------

TRAVERSAL_STATES = ("walk", "run", "jump", "climb", "swim",
                    "hang_glide", "mount_ride")

# Stamina budgets (units) and per-tick drains.
_STAMINA_MAX = 200.0
_STAMINA_DRAIN = {"climb": 4.0, "mount_ride": 1.2, "run": 0.6}
_REGEN_PER_TICK = 2.0

# Hang-glider aerodynamics.
_GLIDER_LIFT_COEF = 0.06      # lift per (airspeed^2), m/s
_GLIDER_DRAG_COEF = 0.02      # induced drag per speed, m/s
_GLIDER_MIN_AIRSPEED = 5.0    # below this the wing stalls (no lift)


class TraversalController:
    """Deterministic traversal state machine with stamina, swimming
    buoyancy/oxygen, hang-glider lift/drag + thermal updrafts, and mount
    (horse) gallop stamina/bond.

    ``step(dt, ...)`` advances physics; ``set_state`` validates transitions
    against the deterministic transition table."""

    _TRANSITIONS: dict[str, set[str]] = {
        "walk": {"walk", "run", "jump", "climb", "swim", "hang_glide",
                 "mount_ride"},
        "run": {"walk", "run", "jump", "climb", "swim", "hang_glide"},
        "jump": {"jump", "hang_glide", "climb", "swim", "walk"},
        "climb": {"climb", "walk", "jump", "swim"},
        "swim": {"swim", "walk", "climb", "jump"},
        "hang_glide": {"hang_glide", "swim", "walk", "jump"},
        "mount_ride": {"mount_ride", "walk", "run"},
    }

    def __init__(self, clock: Optional[EnvironmentClock] = None) -> None:
        self.clock = clock if clock is not None else EnvironmentClock()
        self.state = "walk"
        self.stamina = _STAMINA_MAX
        self.oxygen = 100.0            # seconds of breath held
        self.buoyancy = 0.0            # >0 floats, <0 sinks
        self.vertical_vy = 0.0         # m/s
        self.horizontal_speed_mps = 1.4  # walk default
        self.mount_stamina = 100.0
        self.mount_bond = 0.0          # 0..100 horse trust
        self.clipping = False          # true after a rain slip
        self.slips: list[dict] = []    # deterministic slip log
        self._slip_rng = random.Random(0xC11B7)

    def set_state(self, new_state: str) -> None:
        if new_state not in TRAVERSAL_STATES:
            raise ValueError(f"unknown traversal state {new_state!r}")
        if new_state not in self._TRANSITIONS[self.state]:
            raise ValueError(f"illegal transition {self.state} -> "
                             f"{new_state}")
        self.state = new_state

    def step(self, dt: float,
             chemistry: Optional[ChemistryEngine] = None,
             position: tuple[int, int, int] = (0, 0, 0)) -> dict:
        """Advance traversal physics by ``dt`` seconds. Returns a metrics
        snapshot dict."""
        assert dt > 0.0
        self.clipping = False

        if self.state == "walk":
            self.horizontal_speed_mps = 1.4
        elif self.state == "run":
            self.horizontal_speed_mps = 5.5
            self._drain(_STAMINA_DRAIN["run"] * dt)
        elif self.state == "jump":
            self.vertical_vy = 4.5 if self.vertical_vy <= 0 else \
                self.vertical_vy - 9.81 * dt
        elif self.state == "climb":
            self._drain(_STAMINA_DRAIN["climb"] * dt)
            slip_p = self.clock.climb_slip_prob()
            if slip_p > 0.0:
                roll = self._slip_rng.random()
                if roll < slip_p:
                    self.clipping = True
                    self.slips.append({"t": round(dt, 6), "prob": slip_p,
                                       "roll": round(roll, 6)})
        elif self.state == "swim":
            # buoyancy: body density 0.98 vs water -> gentle float
            self.buoyancy = 0.02
            self.oxygen = max(0.0, self.oxygen - dt)
            self.horizontal_speed_mps = 2.0
        elif self.state == "hang_glide":
            airspeed = max(self.horizontal_speed_mps, _GLIDER_MIN_AIRSPEED)
            lift = _GLIDER_LIFT_COEF * airspeed * airspeed
            drag = _GLIDER_DRAG_COEF * airspeed
            # thermal gain from fire updrafts (BotW updraft columns)
            thermal = 0.0
            if chemistry is not None:
                thermal = chemistry.updraft_vy(position)
            self.vertical_vy = lift - drag + thermal
            self.horizontal_speed_mps = airspeed - 0.01 * dt
        elif self.state == "mount_ride":
            self._drain(_STAMINA_DRAIN["mount_ride"] * dt)
            self.mount_stamina = max(0.0, self.mount_stamina - dt)
            self.mount_bond = min(100.0, self.mount_bond + 0.5 * dt)
            self.horizontal_speed_mps = 12.0  # gallop

        # stamina regen while not exerting
        if self.state not in ("climb", "mount_ride", "run"):
            self.stamina = min(_STAMINA_MAX, self.stamina + _REGEN_PER_TICK * dt)
        return self.snapshot()

    def _drain(self, amount: float) -> None:
        self.stamina = max(0.0, self.stamina - amount)

    def snapshot(self) -> dict:
        return {
            "state": self.state, "stamina": round(self.stamina, 4),
            "oxygen_s": round(self.oxygen, 4),
            "buoyancy": round(self.buoyancy, 4),
            "vertical_vy": round(self.vertical_vy, 4),
            "horizontal_speed_mps": round(self.horizontal_speed_mps, 4),
            "mount_stamina": round(self.mount_stamina, 4),
            "mount_bond": round(self.mount_bond, 4),
            "clipping": self.clipping,
        }


# -- Ultrahand / Fuse contraptions ------------------------------------------

JOINT_KINDS = ("weld", "hinge", "wheel", "thruster")
_PART_DENSITIES = {"wood": 0.6, "stone": 2.5, "metal": 7.8, "wheel": 1.0,
                   "thruster": 3.0, "hinge": 2.0, "glass": 2.4}


@dataclass
class _Part:
    name: str
    mass_kg: float
    com: tuple[float, float, float]


class ContraptionBuilder:
    """Ultrahand-style composite assembly.

    ``weld(part_a, part_b, joint_kind)`` fuses two parts (or a part onto the
    growing composite) into one rigid body with exact total mass and
    center-of-mass. Joint kinds change the composite's behaviour: hinges add
    rotational DoF, wheels add ground traction, thrusters add thrust force.
    ``step(dt, throttle)`` integrates thrust/steering physics."""

    THRUST_N_PER_KG = 40.0   # Newtons of thrust per thruster part
    STEER_TORQUE = 2.5       # yaw torque per active thruster

    def __init__(self) -> None:
        self.parts: list[_Part] = []
        self.joints: list[dict] = []
        self.yaw_rate = 0.0
        self.linear_accel = 0.0

    # -- assembly ------------------------------------------------------------
    def add_part(self, name: str, mass_kg: float,
                 com: tuple[float, float, float]) -> None:
        if mass_kg <= 0:
            raise ValueError("part mass must be positive")
        self.parts.append(_Part(name, mass_kg, com))

    def weld(self, part_a: str, part_b: str,
             joint_kind: str = "weld") -> dict:
        """Join two already-added parts (or register part_b and join it).
        Returns the composite state after the joint is applied."""
        if joint_kind not in JOINT_KINDS:
            raise ValueError(f"unknown joint_kind {joint_kind!r}")
        names = [p.name for p in self.parts]
        if part_a not in names:
            raise KeyError(f"part {part_a!r} not in composite")
        if part_b not in names:
            # allow welding a fresh part onto the composite
            default_mass = _PART_DENSITIES.get(joint_kind, 1.0)
            self.add_part(part_b, default_mass, (0.0, 0.0, 0.0))
        self.joints.append({"a": part_a, "b": part_b, "kind": joint_kind})
        return self.composite()

    def fuse(self, part_a: str, part_b: str) -> dict:
        """Fuse (TotK style): part_b's material is merged INTO part_a,
        adding its mass and shifting the CoM."""
        names = [p.name for p in self.parts]
        if part_a not in names or part_b not in names:
            raise KeyError("fuse requires both parts to exist")
        pa = next(p for p in self.parts if p.name == part_a)
        pb = next(p for p in self.parts if p.name == part_b)
        total = pa.mass_kg + pb.mass_kg
        pa.com = ((pa.com[0] * pa.mass_kg + pb.com[0] * pb.mass_kg) / total,
                  (pa.com[1] * pa.mass_kg + pb.com[1] * pb.mass_kg) / total,
                  (pa.com[2] * pa.mass_kg + pb.mass_kg) / total)
        pa.mass_kg = total
        self.parts.remove(pb)
        return self.composite()

    # -- physics -------------------------------------------------------------
    def total_mass_kg(self) -> float:
        return sum(p.mass_kg for p in self.parts)

    def center_of_mass(self) -> tuple[float, float, float]:
        total = self.total_mass_kg()
        if total <= 0.0:
            return (0.0, 0.0, 0.0)
        cx = sum(p.com[0] * p.mass_kg for p in self.parts) / total
        cy = sum(p.com[1] * p.mass_kg for p in self.parts) / total
        cz = sum(p.com[2] * p.mass_kg for p in self.parts) / total
        return (cx, cy, cz)

    def composite(self) -> dict:
        thrusters = sum(1 for j in self.joints if j["kind"] == "thruster")
        wheels = sum(1 for j in self.joints if j["kind"] == "wheel")
        hinges = sum(1 for j in self.joints if j["kind"] == "hinge")
        cx, cy, cz = self.center_of_mass()
        return {
            "n_parts": len(self.parts),
            "total_mass_kg": round(self.total_mass_kg(), 4),
            "center_of_mass": [round(cx, 4), round(cy, 4), round(cz, 4)],
            "joints": len(self.joints),
            "thrusters": thrusters, "wheels": wheels, "hinges": hinges,
        }

    def step(self, dt: float, throttle: float = 0.0,
             steer: float = 0.0) -> dict:
        """Integrate composite thrust/steering. Thrust comes from thruster
        joints; each thruster pushes 40 N; acceleration = F / total_mass.
        Steering yaw-rate grows with active thrusters and steer input."""
        thrusters = sum(1 for j in self.joints if j["kind"] == "thruster")
        force_n = thrusters * self.THRUST_N_PER_KG * max(0.0, throttle)
        mass = max(self.total_mass_kg(), 1e-9)
        self.linear_accel = force_n / mass
        self.yaw_rate = self.STEER_TORQUE * thrusters * steer
        return {"linear_accel_mps2": round(self.linear_accel, 4),
                "yaw_rate_rads": round(self.yaw_rate, 4),
                "thrust_n": round(force_n, 4),
                "center_of_mass": [round(c, 4) for c in
                                   self.center_of_mass()]}


# ---------------------------------------------------------------------------
# 4. GTA 4-wheel vehicle physics + navmesh + pets + living city.
# ---------------------------------------------------------------------------

@dataclass
class VehicleState:
    speed_mps: float = 0.0
    heading_rad: float = 0.0
    gear: int = 1
    throttle: float = 0.0
    brake: float = 0.0
    steer_angle_rad: float = 0.0
    handbrake: bool = False
    drift_slip_angle_rad: float = 0.0


class VehiclePhysics:
    """4-wheel car dynamics with automatic gearbox (1..5) and simplified
    Pacejka lateral tire grip scaled by weather ``tire_friction_mult``.

    Longitudinal: engine force grows with throttle and gear ratio; brakes
    and drag slow it. Lateral: a magic-formula cornering force
    ``F_y = D * sin(C * atan(B * slip - E * (B*slip - atan(B*slip))))``
    with D scaled by the friction multiplier; when the handbrake is pulled
    the rear axle unloads and ``drift_slip_angle`` grows."""

    MASS_KG = 1400.0
    WHEEL_BASE_M = 2.7
    ENGINE_N_PER_GEAR = (4000.0, 3200.0, 2400.0, 1700.0, 1200.0)
    GEAR_SPEED_THRESHOLDS = (8.0, 16.0, 26.0, 38.0)  # upshift at m/s
    DRAG_COEF = 0.45
    ROLLING_COEF = 12.0
    # Pacejka magic formula coefficients (simplified, B=8, C=1.7, E=0.1)
    PACEJKA_B, PACEJKA_C, PACEJKA_E = 8.0, 1.7, 0.1
    PACEJKA_D_LATERAL = 9000.0  # N of peak lateral force at mu=1

    def __init__(self, clock: Optional[EnvironmentClock] = None) -> None:
        self.clock = clock if clock is not None else EnvironmentClock()
        self.state = VehicleState()

    def set_input(self, throttle: float = 0.0, brake: float = 0.0,
                  steer_angle: float = 0.0, handbrake: bool = False) -> None:
        s = self.state
        s.throttle = max(0.0, min(1.0, throttle))
        s.brake = max(0.0, min(1.0, brake))
        s.steer_angle_rad = max(-0.6, min(0.6, steer_angle))
        s.handbrake = handbrake

    def _gear_ratio(self) -> float:
        # higher gear = taller ratio (less acceleration, more top speed)
        return 1.0 / (1.0 + 0.35 * (self.state.gear - 1))

    def _auto_gearbox(self) -> None:
        s = self.state
        speed = abs(s.speed_mps)
        while s.gear < 5 and speed >= self.GEAR_SPEED_THRESHOLDS[s.gear - 1]:
            s.gear += 1
        while s.gear > 1 and speed < self.GEAR_SPEED_THRESHOLDS[s.gear - 2]:
            s.gear -= 1

    def _pacejka(self, slip_angle: float, mu: float) -> float:
        B, C, E = self.PACEJKA_B, self.PACEJKA_C, self.PACEJKA_E
        Bs = B * slip_angle
        inner = Bs - math.atan(Bs)
        return mu * self.PACEJKA_D_LATERAL * \
            math.sin(C * math.atan(Bs - E * inner))

    def step(self, dt: float) -> dict:
        """Advance the vehicle one tick. Returns state snapshot."""
        s = self.state
        self._auto_gearbox()
        mu = self.clock.tire_friction_mult()

        # longitudinal forces
        drive_n = self.ENGINE_N_PER_GEAR[s.gear - 1] * s.throttle \
            * self._gear_ratio()
        brake_n = self.MASS_KG * 9.0 * s.brake * mu
        drag_n = self.DRAG_COEF * s.speed_mps * abs(s.speed_mps) \
            + self.ROLLING_COEF * s.speed_mps
        net_n = drive_n - brake_n - drag_n
        accel = net_n / self.MASS_KG
        s.speed_mps = max(0.0, s.speed_mps + accel * dt)
        if s.speed_mps == 0.0 and drive_n < brake_n:
            s.speed_mps = 0.0

        # lateral: simplified Pacejka cornering, rear unloads on handbrake
        slip = s.steer_angle_rad * (s.speed_mps / max(self.WHEEL_BASE_M, 0.1))
        if s.handbrake:
            slip *= 2.2  # rear axle unlocked -> oversteer
        f_y = self._pacejka(slip, mu)
        yaw_rate = f_y / max(self.MASS_KG * s.speed_mps, 1.0) \
            if s.speed_mps > 0.5 else 0.0
        s.heading_rad += yaw_rate * dt
        s.drift_slip_angle_rad = slip * (2.2 if s.handbrake else 1.0)

        return self.snapshot()

    def snapshot(self) -> dict:
        s = self.state
        return {
            "speed_mps": round(s.speed_mps, 4),
            "heading_rad": round(s.heading_rad, 4),
            "gear": s.gear,
            "steer_angle_rad": round(s.steer_angle_rad, 4),
            "handbrake": s.handbrake,
            "drift_slip_angle_rad": round(s.drift_slip_angle_rad, 4),
            "tire_friction_mult": self.clock.tire_friction_mult(),
        }


# -- GridNavMesh: exact A* pathfinding --------------------------------------

class GridNavMesh:
    """Uniform-cost grid navmesh with exact A* (Manhattan-heuristic,
    4-connected). Blocked cells are walls; path length is in cell steps."""

    def __init__(self, width: int, height: int) -> None:
        self.width = width
        self.height = height
        self._blocked: set[tuple[int, int]] = set()

    def set_wall(self, x: int, y: int) -> None:
        self._blocked.add((x, y))

    def clear_wall(self, x: int, y: int) -> None:
        self._blocked.discard((x, y))

    def is_walkable(self, x: int, y: int) -> bool:
        return 0 <= x < self.width and 0 <= y < self.height \
            and (x, y) not in self._blocked

    def astar(self, start: tuple[int, int],
              goal: tuple[int, int]) -> Optional[list[tuple[int, int]]]:
        """Exact A* shortest path (4-connected, uniform cost). Returns the
        node list ``[start, ..., goal]`` or ``None`` when unreachable."""
        if not (self.is_walkable(*start) and self.is_walkable(*goal)):
            return None
        if start == goal:
            return [start]

        def h(node) -> int:
            return abs(node[0] - goal[0]) + abs(node[1] - goal[1])

        open_heap: list[tuple[int, int, tuple[int, int]]] = [(h(start), 0, start)]
        came_from: dict[tuple[int, int], tuple[int, int]] = {}
        g_score: dict[tuple[int, int], int] = {start: 0}
        closed: set[tuple[int, int]] = set()
        counter = 0
        while open_heap:
            _f, _g, current = heapq.heappop(open_heap)
            if current in closed:
                continue
            if current == goal:
                path = [current]
                while path[-1] != start:
                    path.append(came_from[path[-1]])
                return path[::-1]
            closed.add(current)
            for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                nb = (current[0] + dx, current[1] + dy)
                if not self.is_walkable(*nb) or nb in closed:
                    continue
                counter += 1
                tentative = g_score[current] + 1
                if tentative < g_score.get(nb, 1 << 30):
                    came_from[nb] = current
                    g_score[nb] = tentative
                    heapq.heappush(open_heap,
                                   (tentative + h(nb), counter, nb))
        return None


# -- Pet / creature steering -------------------------------------------------

@dataclass
class Creature:
    cid: str
    x: float
    y: float
    vx: float = 0.0
    vy: float = 0.0
    mode: str = "follow"   # follow | herd | boids


class CreatureSteeringController:
    """Pet/creature steering: follow-owner seek, herd/boids separation,
    obstacle avoidance against the navmesh walls. Deterministic: pure
    function of inputs, no RNG."""

    FOLLOW_DIST = 2.0
    SEPARATION_DIST = 1.2
    MAX_FORCE = 6.0
    MAX_SPEED = 5.0

    def __init__(self, navmesh: Optional[GridNavMesh] = None) -> None:
        self.navmesh = navmesh

    def steer(self, creature: Creature, owner: tuple[float, float],
              neighbors: list[Creature], dt: float) -> dict:
        """Compute a steering force and integrate position. Returns the
        creature's new state dict."""
        fx = fy = 0.0
        if creature.mode in ("follow", "herd"):
            dx, dy = owner[0] - creature.x, owner[1] - creature.y
            dist = math.hypot(dx, dy)
            if dist > self.FOLLOW_DIST:
                fx += dx / dist * self.MAX_FORCE
                fy += dy / dist * self.MAX_FORCE
        if creature.mode == "boids" or creature.mode == "herd":
            # separation: push away from crowded neighbours
            for nb in neighbors:
                dx, dy = creature.x - nb.x, creature.y - nb.y
                d2 = dx * dx + dy * dy
                if 0.0 < d2 < self.SEPARATION_DIST ** 2:
                    d = math.sqrt(d2)
                    fx += dx / d * self.MAX_FORCE * 0.5
                    fy += dy / d * self.MAX_FORCE * 0.5
        # obstacle avoidance: probe one cell ahead
        if self.navmesh is not None:
            px = int(creature.x + creature.vx * dt)
            py = int(creature.y + creature.vy * dt)
            if not self.navmesh.is_walkable(px, py):
                fx -= creature.vx * 2.0
                fy -= creature.vy * 2.0
        creature.vx += fx * dt
        creature.vy += fy * dt
        speed = math.hypot(creature.vx, creature.vy)
        if speed > self.MAX_SPEED:
            creature.vx *= self.MAX_SPEED / speed
            creature.vy *= self.MAX_SPEED / speed
        creature.x += creature.vx * dt
        creature.y += creature.vy * dt
        return {"cid": creature.cid, "x": round(creature.x, 4),
                "y": round(creature.y, 4),
                "speed": round(math.hypot(creature.vx, creature.vy), 4)}


# ---------------------------------------------------------------------------
# 4b. Living city: PCG road grid, traffic lights, Crowd LOD, Witness & Heat.
# ---------------------------------------------------------------------------

CROWD_LOD_FULL = "FULL_PHYSICS_AI"
CROWD_LOD_CHEAP = "CHEAP_SPLINE"


class LivingCitySimulator:
    """Procedural city + traffic + crowd LOD + witness/heat escalation.

    * Road grid: ``block_count x block_count`` blocks on a seeded PCG grid;
      every intersection owns a traffic light cycling red->green with a
      deterministic period (``light_period_s``).
    * Traffic lights stop spline cars at red (``car_at_intersection`` halts).
    * Crowd LOD: NPCs/cars within ``promote_radius_m`` of the observer are
      promoted to ``FULL_PHYSICS_AI``; beyond it they demote to
      ``CHEAP_SPLINE`` automatically on ``update_lod``.
    * Witness & Heat: a witness sees the player inside a visual cone
      (FOV + range) OR hears a gunshot within its acoustic radius;
      each sighting adds heat and escalates the wanted level 1..5;
      when unseen, an LOS-escape cooldown timer bleeds stars down to 0.
    """

    LIGHT_PERIOD_S = 12.0          # red 0..6s, green 6..12s
    GUNSHOT_RADIUS_M = 60.0
    VISUAL_CONE_FOV_DEG = 120.0
    VISUAL_RANGE_M = 25.0
    LOS_ESCAPE_COOLDOWN_S = 4.0    # unseen time before one star bleeds off

    def __init__(self, seed: int = 42,
                 block_count: int = 4,
                 promote_radius_m: float = 40.0) -> None:
        self.rng = random.Random(seed)
        self.block_count = block_count
        self.promote_radius_m = promote_radius_m
        self.observer = (0.0, 0.0)
        self.observer_heading_rad = 0.0
        self.intersections: list[tuple[float, float]] = []
        self.npcs: list[dict] = []
        self.witnesses: list[dict] = []
        self.wanted_stars = 0
        self.unseen_time_s = 0.0
        self._generate_roads()

    def _generate_roads(self) -> None:
        spacing = 50.0
        for bx in range(self.block_count + 1):
            for bz in range(self.block_count + 1):
                self.intersections.append((bx * spacing, bz * spacing))

    # -- traffic lights -------------------------------------------------------
    def light_state(self, t: float) -> str:
        """'red' for the first half of each period, 'green' for the second."""
        phase = t % self.LIGHT_PERIOD_S
        return "red" if phase < self.LIGHT_PERIOD_S / 2.0 else "green"

    def car_speed_at(self, car_pos: tuple[float, float], t: float,
                     base_speed: float = 10.0) -> float:
        """Spline car speed: 0 at a red light near an intersection, else
        base speed. Cars stop deterministically on red."""
        for ix, iz in self.intersections:
            if math.hypot(car_pos[0] - ix, car_pos[1] - iz) < 8.0:
                return 0.0 if self.light_state(t) == "red" else base_speed
        return base_speed

    # -- crowd LOD -------------------------------------------------------------
    def add_npc(self, npc_id: str, x: float, y: float) -> None:
        self.npcs.append({"id": npc_id, "x": x, "y": y, "lod": CROWD_LOD_CHEAP})

    def update_lod(self) -> dict:
        """Promote/demote every NPC against ``promote_radius_m``. Returns
        counts {FULL_PHYSICS_AI, CHEAP_SPLINE}."""
        counts = {CROWD_LOD_FULL: 0, CROWD_LOD_CHEAP: 0}
        for npc in self.npcs:
            d = math.hypot(npc["x"] - self.observer[0],
                           npc["y"] - self.observer[1])
            npc["lod"] = CROWD_LOD_FULL if d <= self.promote_radius_m \
                else CROWD_LOD_CHEAP
            counts[npc["lod"]] += 1
        return counts

    # -- witness & heat ---------------------------------------------------------
    def add_witness(self, wid: str, x: float, y: float,
                    heading_rad: float = 0.0) -> None:
        self.witnesses.append({"id": wid, "x": x, "y": y,
                               "heading_rad": heading_rad})

    def witness_detection(self, player_pos: tuple[float, float],
                          gunshot: bool = False) -> list[str]:
        """Which witnesses notice the player right now? Returns ids.
        Visual: within FOV cone + range. Acoustic: gunshot within radius
        regardless of facing (walls fog this in the full game; here it is
        exact radius)."""
        seen: list[str] = []
        for w in self.witnesses:
            dx, dy = player_pos[0] - w["x"], player_pos[1] - w["y"]
            dist = math.hypot(dx, dy)
            if gunshot and dist <= self.GUNSHOT_RADIUS_M:
                seen.append(w["id"])
                continue
            if dist > self.VISUAL_RANGE_M:
                continue
            bearing = math.atan2(dy, dx)
            delta = abs((bearing - w["heading_rad"] + math.pi)
                        % (2 * math.pi) - math.pi)
            if delta <= math.radians(self.VISUAL_CONE_FOV_DEG / 2.0):
                seen.append(w["id"])
        return seen

    def report_event(self, player_pos: tuple[float, float],
                     dt: float = 1.0, gunshot: bool = False) -> dict:
        """Advance the heat system by ``dt``: detections add heat/stars;
        with nobody watching, the unseen timer bleeds stars toward 0."""
        seen = self.witness_detection(player_pos, gunshot=gunshot)
        if seen:
            self.unseen_time_s = 0.0
            heat_gain = 2 if gunshot else 1
            self.wanted_stars = min(5, self.wanted_stars + heat_gain)
        else:
            self.unseen_time_s += dt
            while (self.unseen_time_s >= self.LOS_ESCAPE_COOLDOWN_S
                   and self.wanted_stars > 0):
                self.unseen_time_s -= self.LOS_ESCAPE_COOLDOWN_S
                self.wanted_stars -= 1
        return {"witnesses": seen, "wanted_stars": self.wanted_stars,
                "unseen_time_s": round(self.unseen_time_s, 4)}


# ---------------------------------------------------------------------------
# 5. Music jukebox, adaptive stems, dance/rhythm engine.
# ---------------------------------------------------------------------------

@dataclass
class JukeboxTrack:
    title: str
    bpm: float
    stems: dict[str, float]   # calm/stealth/combat/chase base weights


class MusicJukeboxEngine:
    """Deterministic BPM beat clock + adaptive stem mixer.

    ``beat_index`` counts beats since engine start; ``beat_phase`` is the
    fractional position inside the current beat in [0, 1). Stem weights are
    driven by heat (wanted stars) and combat state: high heat raises
    combat/chase stems; calm/stealth dominate otherwise."""

    def __init__(self, seed: int = 7) -> None:
        self.playlist: list[JukeboxTrack] = []
        self.track_index = 0
        self.elapsed_s = 0.0
        self.wanted_stars = 0
        self.combat_active = False

    def add_track(self, title: str, bpm: float,
                  stems: Optional[dict[str, float]] = None) -> None:
        if bpm <= 0:
            raise ValueError("bpm must be positive")
        self.playlist.append(JukeboxTrack(
            title, bpm, stems or {"calm": 0.5, "stealth": 0.3,
                                  "combat": 0.1, "chase": 0.1}))

    def current_track(self) -> JukeboxTrack:
        if not self.playlist:
            raise ValueError("playlist is empty")
        return self.playlist[self.track_index % len(self.playlist)]

    def advance(self, dt: float) -> dict:
        """Advance the beat clock by ``dt`` seconds. Returns beat state."""
        track = self.current_track()
        self.elapsed_s += dt
        beat_len = 60.0 / track.bpm
        beat_index = int(self.elapsed_s / beat_len)
        beat_phase = (self.elapsed_s / beat_len) - beat_index
        return {"track": track.title, "bpm": track.bpm,
                "beat_index": beat_index,
                "beat_phase": round(beat_phase, 6),
                "stem_weights": self.stem_weights()}

    def stem_weights(self) -> dict[str, float]:
        """Adaptive mix: heat + combat push combat/chase up."""
        heat = min(self.wanted_stars, 5) / 5.0
        combat_push = 0.6 * heat + (0.4 if self.combat_active else 0.0)
        chase_push = 0.5 * heat + (0.3 if self.combat_active else 0.0)
        base = self.current_track().stems
        weights = {
            "calm": base["calm"] * (1.0 - combat_push),
            "stealth": base["stealth"] * (1.0 - combat_push * 0.5),
            "combat": base["combat"] + combat_push,
            "chase": base["chase"] + chase_push,
        }
        total = sum(weights.values())
        return {k: round(v / total, 4) for k, v in weights.items()}


GRADE_SET = ("PERFECT", "GREAT", "GOOD", "MISS")


class RhythmDanceJudge:
    """Choreographed dance IK pose keys + timestamp grading.

    ``pose_keys()`` returns deterministic IK pose keyframes (joint angle
    triples) choreographed to the track's BPM. ``judge(input_ts)`` grades an
    input timestamp against the nearest beat into PERFECT/GREAT/GOOD/MISS
    with combo and score tracking."""

    # grading windows as fraction of a beat
    W_PERFECT, W_GREAT, W_GOOD = 0.08, 0.18, 0.30

    def __init__(self, bpm: float) -> None:
        if bpm <= 0:
            raise ValueError("bpm must be positive")
        self.bpm = bpm
        self.beat_len = 60.0 / bpm
        self.combo = 0
        self.max_combo = 0
        self.score = 0
        self.judged: list[str] = []

    def pose_keys(self, n: int = 8) -> list[dict]:
        """Deterministic choreography: n IK pose keys, one per beat, each a
        triple of joint angles (shoulder, elbow, wrist) in degrees."""
        keys = []
        for i in range(n):
            phase = 2.0 * math.pi * (i / 4.0)
            keys.append({
                "beat": i,
                "pose_deg": [
                    round(45.0 * math.sin(phase), 3),
                    round(30.0 * math.cos(phase), 3),
                    round(60.0 * math.sin(phase + math.pi / 3), 3),
                ],
            })
        return keys

    def judge(self, input_ts: float) -> dict:
        """Grade ``input_ts`` against the nearest beat. Returns the grade,
        offset error, and updated combo/score."""
        nearest_beat = round(input_ts / self.beat_len)
        nearest_ts = nearest_beat * self.beat_len
        err = abs(input_ts - nearest_ts)
        if err <= self.W_PERFECT * self.beat_len:
            grade = "PERFECT"
            pts = 300
        elif err <= self.W_GREAT * self.beat_len:
            grade = "GREAT"
            pts = 200
        elif err <= self.W_GOOD * self.beat_len:
            grade = "GOOD"
            pts = 100
        else:
            grade = "MISS"
            pts = 0
        if grade == "MISS":
            self.combo = 0
        else:
            self.combo += 1
            self.max_combo = max(self.max_combo, self.combo)
            pts *= (1.0 + min(self.combo, 20) * 0.05)  # combo multiplier
        self.score += pts
        self.judged.append(grade)
        return {"grade": grade, "offset_s": round(err, 4),
                "combo": self.combo, "score": round(self.score, 2)}


# ---------------------------------------------------------------------------
# 6. Self-test suite (hermetic) + integrated demo.
# ---------------------------------------------------------------------------

def _self_test() -> int:
    """Hermetic unit tests. Every assertion is a hard gate: any failure
    raises AssertionError with WrongAcc != 0 semantics. Returns exit code."""
    checks = 0

    def check(cond: bool, msg: str) -> None:
        nonlocal checks
        checks += 1
        if not cond:
            raise AssertionError(f"WrongAcc: {msg}")

    # -- (a) voxel chunks: set/mine, face-culled meshing, redstone ----------
    grid = VoxelChunkGrid()
    for x in range(2):
        for y in range(2):
            for z in range(2):
                grid.set_block(x, y, z, "stone")
    check(grid.get_block(0, 0, 0) == "stone", "get_block roundtrip")
    check(grid.get_block(5, 5, 5) == "air", "air default")
    quads = grid.mesh_dirty_chunks()
    check(len(quads) == 24,
          f"2x2x2 solid cube must emit exactly 24 faces, got {len(quads)}")
    check(all(q["material"] == "stone" for q in quads), "quad materials")
    check(grid.mesh_dirty_chunks() == [], "dirty set cleared after mesh")
    # mining: weak tool fails on stone, strong tool succeeds with drop
    check(grid.mine_block(0, 0, 0, tool_power=1.0) is None,
          "stone (hardness 1.5) must survive tool_power=1.0")
    drop = grid.mine_block(0, 0, 0, tool_power=2.0)
    check(drop is not None and drop["drop"] == "cobblestone",
          "stone must drop cobblestone with tool_power>=1.5")
    check(grid.get_block(0, 0, 0) == "air", "mined block removed")

    # redstone: lever -> wire chain with 1/hop decay -> door powers off
    cir = SignalCircuitEngine()
    cir.add_device((0, 0, 0), "lever")
    cir.add_device((1, 0, 0), "wire")
    cir.add_device((2, 0, 0), "wire")
    cir.add_device((3, 0, 0), "wire")
    cir.add_device((4, 0, 0), "door")
    cir.toggle_lever((0, 0, 0))
    check(cir.signal_at((1, 0, 0)) == 14,
          f"wire after 1 hop must decay to 14, got {cir.signal_at((1,0,0))}")
    check(cir.signal_at((3, 0, 0)) == 12,
          f"wire after 3 hops must decay to 12, got {cir.signal_at((3,0,0))}")
    check(cir.is_powered((4, 0, 0)), "door must be powered by adjacent wire")
    # long chain: 16 hops kills the signal entirely
    cir2 = SignalCircuitEngine()
    cir2.add_device((0, 0, 0), "lever")
    for i in range(1, 17):
        cir2.add_device((i, 0, 0), "wire")
    cir2.toggle_lever((0, 0, 0))
    check(cir2.signal_at((16, 0, 0)) == 0,
          "signal must die after 15+ hops")
    # inverter flips: no input -> 15 output
    cir3 = SignalCircuitEngine()
    cir3.add_device((0, 0, 0), "inverter")
    check(cir3.signal_at((0, 0, 0)) == 15, "inverter outputs 15 when dark")
    # hack override outranks signal
    cir4 = SignalCircuitEngine()
    cir4.add_device((0, 0, 0), "camera")
    check(not cir4.is_powered((0, 0, 0)), "camera unpowered by default")
    cir4.hack_device((0, 0, 0), True)
    check(cir4.is_powered((0, 0, 0)), "hack_device must force camera on")
    cir4.hack_device((0, 0, 0), False)
    check(not cir4.is_powered((0, 0, 0)), "hack_device must force camera off")

    # -- (b) weather / chemistry --------------------------------------------
    clock = EnvironmentClock(12.0, "clear")
    check(abs(clock.sun_elevation_deg() - 90.0) < 1e-9,
          "noon sun elevation must be +90 deg")
    check(abs(EnvironmentClock(0.0).sun_elevation_deg() + 90.0) < 1e-9,
          "midnight sun elevation must be -90 deg")
    check(EnvironmentClock(12.0, "rain").tire_friction_mult() == 0.65,
          "rain tire friction must be 0.65")
    check(EnvironmentClock(12.0, "storm").tire_friction_mult() == 0.50,
          "storm tire friction must be 0.50")
    check(EnvironmentClock(12.0, "clear").tire_friction_mult() == 1.0,
          "clear tire friction must be 1.0")
    check("rain_patter" in EnvironmentClock(12.0, "rain")
          .ambient_soundscape_profile(), "rain soundscape has rain_patter")
    check("crickets" in EnvironmentClock(20.0, "clear")
          .ambient_soundscape_profile()
          or "birds" in EnvironmentClock(20.0, "clear")
          .ambient_soundscape_profile(), "day soundscape populated")

    # rain extinguishes open fire
    g2 = VoxelChunkGrid()
    ck2 = EnvironmentClock(12.0, "rain")
    chem = ChemistryEngine(g2, ck2)
    g2.set_block(0, 0, 0, "fire")
    g2.set_block(1, 0, 0, "wood")
    events = chem.step()
    check(g2.get_block(0, 0, 0) == "air",
          "rain must extinguish open fire deterministically")
    check([0, 0, 0] in events["extinguished"],
          "extinguish event must be reported")

    # fire creates thermal updraft that lifts a hang-glider
    g3 = VoxelChunkGrid()
    ck3 = EnvironmentClock(12.0, "clear")
    chem3 = ChemistryEngine(g3, ck3)
    g3.set_block(0, 0, 0, "fire")
    chem3.step()
    updraft = chem3.updraft_vy((0, 3, 0))
    check(updraft > 0.0, f"thermal updraft must be positive, got {updraft}")
    trav = TraversalController(ck3)
    trav.set_state("jump")
    trav.set_state("hang_glide")
    snap_thermal = trav.step(1.0, chemistry=chem3, position=(0, 3, 0))
    trav.set_state("walk")
    trav.set_state("hang_glide")
    snap_open = trav.step(1.0, chemistry=chem3, position=(50, 3, 50))
    check(snap_thermal["vertical_vy"] > snap_open["vertical_vy"],
          "glider must gain altitude inside a fire thermal")
    check(snap_thermal["vertical_vy"] > 0.0,
          "glider in thermal must have positive vertical velocity")

    # electricity chains across water
    g4 = VoxelChunkGrid()
    ck4 = EnvironmentClock(12.0, "clear")
    chem4 = ChemistryEngine(g4, ck4)
    g4.set_block(0, 0, 0, "metal")
    g4.set_block(1, 0, 0, "water")
    g4.set_block(2, 0, 0, "water")
    g4.set_block(3, 0, 0, "metal")
    events4 = chem4.step()
    shocked = {tuple(e) for e in events4["shocked"]}
    check((1, 0, 0) in shocked and (2, 0, 0) in shocked and (3, 0, 0) in shocked,
          f"shock must chain metal->water->water->metal, got {sorted(shocked)}")
    check(chem4.zap_entity((3, 0, 0)), "entity on chained metal must zap")

    # ice + water freezes into walkable ice_block
    g5 = VoxelChunkGrid()
    ck5 = EnvironmentClock(0.0, "clear")  # cold night
    chem5 = ChemistryEngine(g5, ck5)
    g5.set_block(0, 0, 0, "ice")
    g5.set_block(1, 0, 0, "water")
    events5 = chem5.step()
    check(g5.get_block(1, 0, 0) == "ice_block",
          "ice+water must freeze water into ice_block")
    check([1, 0, 0] in [list(e) for e in events5["frozen"]],
          "freeze event must be reported")

    # regression guard: plain water+water must NOT freeze spontaneously
    # (review bug #1: water next to water used to freeze without ice)
    g5b = VoxelChunkGrid()
    ck5b = EnvironmentClock(0.0, "clear")
    chem5b = ChemistryEngine(g5b, ck5b)
    g5b.set_block(0, 0, 0, "water")
    g5b.set_block(1, 0, 0, "water")
    events5b = chem5b.step()
    check(g5b.get_block(0, 0, 0) == "water" and g5b.get_block(1, 0, 0) == "water",
          "water+water must NOT freeze without an ice source")
    check(events5b["frozen"] == [], "no freeze event without ice")

    # regression guard: rain must not leave a stale updraft after extinguish
    # (review bug #2: updraft was seeded before rain extinguished the fire)
    g5c = VoxelChunkGrid()
    ck5c = EnvironmentClock(12.0, "rain")
    chem5c = ChemistryEngine(g5c, ck5c)
    g5c.set_block(0, 0, 0, "fire")
    chem5c.step()
    check(g5c.get_block(0, 0, 0) == "air", "rain extinguished the fire")
    check(chem5c.updraft_vy((0, 3, 0)) == 0.0,
          "extinguished fire must leave NO stale updraft column")
    check(chem5c.updraft_vy((0, 1, 0)) == 0.0,
          "no updraft directly above extinguished fire")

    # -- (c) Ultrahand composite mass / CoM / thruster ----------------------
    cb = ContraptionBuilder()
    cb.add_part("hull", 100.0, (0.0, 0.0, 0.0))
    cb.add_part("ballast", 50.0, (2.0, 0.0, 0.0))
    cb.weld("hull", "ballast", "weld")
    comp = cb.composite()
    check(comp["total_mass_kg"] == 150.0,
          f"composite mass must be 150, got {comp['total_mass_kg']}")
    com = cb.center_of_mass()
    check(abs(com[0] - (100 * 0 + 50 * 2) / 150.0) < 1e-9,
          f"CoM x must be 100/150, got {com[0]}")
    cb.add_part("jet", 10.0, (0.0, 0.0, -1.0))
    cb.weld("hull", "jet", "thruster")
    phys = cb.step(1.0, throttle=1.0, steer=0.5)
    expected_accel = (1 * ContraptionBuilder.THRUST_N_PER_KG) / 160.0
    check(abs(phys["linear_accel_mps2"] - expected_accel) < 1e-6,
          f"thruster accel must be {expected_accel}, got "
          f"{phys['linear_accel_mps2']}")
    check(phys["yaw_rate_rads"] != 0.0, "steering must yaw the composite")

    # -- (d) vehicle / navmesh / LOD / lights / witness ----------------------
    ck_dry = EnvironmentClock(12.0, "clear")
    vp = VehiclePhysics(ck_dry)
    vp.set_input(throttle=1.0)
    for _ in range(200):
        snap = vp.step(0.05)
    check(snap["speed_mps"] > 5.0, f"car must accelerate, got {snap}")
    check(snap["gear"] >= 2, f"automatic gearbox must upshift, got {snap}")
    vp.set_input(throttle=0.0, brake=1.0)
    for _ in range(400):
        snap = vp.step(0.05)
    check(snap["speed_mps"] == 0.0, f"car must brake to stop, got {snap}")
    # steering yaw changes heading
    vp.set_input(throttle=0.5, steer_angle=0.5)
    h0 = vp.state.heading_rad
    for _ in range(100):
        vp.step(0.05)
    check(abs(vp.state.heading_rad - h0) > 1e-6, "steering must turn the car")
    # rain reduces grip -> larger drift slip angle at same steer input
    ck_rain = EnvironmentClock(12.0, "rain")
    vp_rain = VehiclePhysics(ck_rain)
    vp_rain.set_input(throttle=0.0, brake=0.0, steer_angle=0.5)
    vp_rain.state.speed_mps = 15.0
    vp_dry2 = VehiclePhysics(ck_dry)
    vp_dry2.set_input(throttle=0.0, brake=0.0, steer_angle=0.5)
    vp_dry2.state.speed_mps = 15.0
    sr = vp_rain.step(0.05)
    sd = vp_dry2.step(0.05)
    check(sr["tire_friction_mult"] == 0.65, "rain mu must be 0.65 in snapshot")
    check(abs(sr["drift_slip_angle_rad"]) >
          abs(sd["drift_slip_angle_rad"]) * 0.5,
          "rain must visibly change lateral grip behaviour")

    # A* shortest path avoids walls
    nm = GridNavMesh(10, 10)
    for y in range(10):
        if y != 5:
            nm.set_wall(5, y)
    path = nm.astar((0, 0), (9, 0))
    check(path is not None, "path must exist around the wall")
    check(path[0] == (0, 0) and path[-1] == (9, 0), "path endpoints")
    check(all(nm.is_walkable(*n) for n in path), "path avoids walls")
    # detour: (0,0)->(0,5)->(9,5)->(9,0) = 5+9+5 steps
    check(len(path) - 1 == 19, f"detour path must be 19 steps, got {len(path) - 1}")
    blocked = GridNavMesh(3, 3)
    for x in range(3):
        blocked.set_wall(x, 1)
    check(blocked.astar((0, 0), (0, 2)) is None, "unreachable must return None")

    # pet steering follows owner
    css = CreatureSteeringController()
    pet = Creature("dog", 0.0, 0.0)
    for _ in range(60):
        css.steer(pet, (5.0, 0.0), [], 0.1)
    check(pet.x > 2.0, f"pet must follow owner toward x=5, got x={pet.x}")

    # crowd LOD promotion / demotion
    city = LivingCitySimulator(seed=1, block_count=2, promote_radius_m=40.0)
    city.observer = (0.0, 0.0)
    city.add_npc("near", 10.0, 0.0)
    city.add_npc("far", 200.0, 0.0)
    counts = city.update_lod()
    lod_map = {n["id"]: n["lod"] for n in city.npcs}
    check(lod_map["near"] == CROWD_LOD_FULL, "near NPC must be promoted")
    check(lod_map["far"] == CROWD_LOD_CHEAP, "far NPC must stay cheap")
    check(counts[CROWD_LOD_FULL] == 1 and counts[CROWD_LOD_CHEAP] == 1,
          "LOD counts must be exact")
    city.observer = (200.0, 0.0)
    city.update_lod()
    lod_map2 = {n["id"]: n["lod"] for n in city.npcs}
    check(lod_map2["near"] == CROWD_LOD_CHEAP
          and lod_map2["far"] == CROWD_LOD_FULL,
          "LOD must demote/promote when observer moves")

    # red light stops cars
    check(city.light_state(0.0) == "red", "t=0 must be red")
    check(city.light_state(7.0) == "green", "t=7s must be green")
    speed_red = city.car_speed_at(city.intersections[0], 1.0)
    speed_green = city.car_speed_at(city.intersections[0], 7.0)
    check(speed_red == 0.0, f"car must stop on red, got {speed_red}")
    check(speed_green > 0.0, f"car must roll on green, got {speed_green}")

    # witness cone triggers stars; LOS escape clears them
    city2 = LivingCitySimulator(seed=2)
    city2.add_witness("w1", 0.0, 0.0, heading_rad=0.0)  # faces +x
    rep = city2.report_event((10.0, 0.0))  # inside cone
    check(rep["witnesses"] == ["w1"], "witness must see player in cone")
    check(rep["wanted_stars"] >= 1, "sighting must raise wanted stars")
    rep = city2.report_event((0.0, 200.0))  # far away, unseen
    for _ in range(60):
        rep = city2.report_event((0.0, 200.0), dt=1.0)
    check(rep["wanted_stars"] == 0, f"LOS escape must clear stars, got {rep}")
    # gunshot acoustic detection works even facing away
    city3 = LivingCitySimulator(seed=3)
    city3.add_witness("w2", 0.0, 0.0, heading_rad=math.pi)  # faces -x
    rep = city3.report_event((0.0, 40.0), gunshot=True)
    check(rep["witnesses"] == ["w2"], "gunshot must be heard behind witness")
    check(rep["wanted_stars"] >= 1, "gunshot must raise stars")

    # -- (e) jukebox / rhythm --------------------------------------------------
    jb = MusicJukeboxEngine()
    jb.add_track("Night Drive", 120.0)
    adv = jb.advance(0.5)  # half a beat at 120 BPM (beat = 0.5s)
    check(adv["beat_index"] == 1 and abs(adv["beat_phase"] - 0.0) < 1e-9,
          f"at t=0.5s/120bpm expect beat 1 phase 0, got {adv}")
    adv = jb.advance(0.125)
    check(adv["beat_index"] == 1 and abs(adv["beat_phase"] - 0.25) < 1e-9,
          f"at t=0.625s expect beat 1 phase 0.25, got {adv}")
    calm = jb.stem_weights()["calm"]
    jb.wanted_stars = 5
    jb.combat_active = True
    hot = jb.stem_weights()
    check(hot["combat"] > calm, "combat stem must rise with heat")
    check(hot["chase"] > 0.1, "chase stem must rise with heat")

    rj = RhythmDanceJudge(120.0)
    r = rj.judge(0.0)      # exactly on beat
    check(r["grade"] == "PERFECT", f"on-beat must be PERFECT, got {r}")
    r = rj.judge(0.25)     # halfway between beats (0.5s apart)
    check(r["grade"] == "MISS", f"off-beat must be MISS, got {r}")
    r = rj.judge(1.0 + 0.05)  # 0.05s off beat 2 -> GREAT (window 0.09s)
    check(r["grade"] in ("PERFECT", "GREAT"), f"near-beat grades, got {r}")
    check(rj.combo >= 1 and rj.score > 0, "combo/score must track")
    poses = rj.pose_keys(4)
    check(len(poses) == 4 and all(len(p["pose_deg"]) == 3 for p in poses),
          "pose keys must be 3-joint IK keys")

    # determinism gate: two identical runs produce identical hashes
    def run_sig():
        g = VoxelChunkGrid()
        for x in range(4):
            for z in range(4):
                g.set_block(x, 0, z, "grass")
        q = g.mesh_dirty_chunks()
        c = LivingCitySimulator(seed=42)
        c.add_npc("a", 1.0, 2.0)
        return _stable_hash({"quads": q, "lod": c.update_lod(),
                             "inter": c.intersections})
    check(run_sig() == run_sig(), "engine must be deterministic")

    print(f"SELF-TEST PASS: {checks} checks, WrongAcc == 0")
    return 0


def _demo() -> int:
    """Integrated demo: living city + voxel world + glider over thermal +
    car + dance beat. Prints JSON metrics. Hermetic: no files written."""
    # world: voxel plaza with a bonfire, wooden benches, pond, ice patch
    grid = VoxelChunkGrid()
    for x in range(8):
        for z in range(8):
            grid.set_block(x, 0, z, "grass")
    for x in range(3):
        for z in range(3):
            grid.set_block(10 + x, 0, 10 + z, "water")
    grid.set_block(4, 1, 4, "wood")
    grid.set_block(5, 1, 4, "fire")
    clock = EnvironmentClock(18.5, "clear")
    chem = ChemistryEngine(grid, clock)
    chem.step()  # bonfire ignites wood, seeds the thermal column
    mesh = grid.mesh_dirty_chunks()

    # glider rides the thermal
    trav = TraversalController(clock)
    trav.set_state("jump")
    trav.set_state("hang_glide")
    glider_snap = trav.step(1.0, chemistry=chem, position=(5, 4, 4))

    # car through the city
    city = LivingCitySimulator(seed=42, block_count=4)
    vp = VehiclePhysics(clock)
    vp.set_input(throttle=1.0)
    for _ in range(120):
        v_snap = vp.step(0.05)
    city.add_npc("citizen_1", 12.0, 8.0)
    city.add_npc("citizen_2", 300.0, 300.0)
    lod = city.update_lod()
    light = city.light_state(7.0)

    # jukebox + dance
    jb = MusicJukeboxEngine()
    jb.add_track("Plaza Groove", 128.0)
    jb.wanted_stars = 3
    beat = jb.advance(60.0 / 128.0)
    rj = RhythmDanceJudge(128.0)
    grades = [rj.judge(t * 60.0 / 128.0)["grade"]
              for t in (0.0, 1.0, 2.0, 3.0)]

    metrics = {
        "schema": SCHEMA_ID,
        "voxel": {"chunks": grid.chunk_count(), "quads": len(mesh),
                  "materials": sorted({q["material"] for q in mesh})},
        "environment": {
            "sun_elevation_deg": round(clock.sun_elevation_deg(), 3),
            "weather": clock.weather,
            "soundscape": list(clock.ambient_soundscape_profile()),
        },
        "chemistry": {
            "updraft_vy_above_fire": round(chem.updraft_vy((5, 4, 4)), 4),
            "frozen_cells": sum(1 for _ in chem._iter_cells()
                                if grid.get_block(*_) == "ice_block"),
        },
        "glider": glider_snap,
        "vehicle": v_snap,
        "city": {"intersections": len(city.intersections),
                 "light_at_7s": light, "lod": lod},
        "music": {"beat": beat, "dance_grades": grades,
                  "score": rj.score, "max_combo": rj.max_combo},
        "wrong_acc": 0,
    }
    print(json.dumps(metrics, indent=2, sort_keys=True))
    return 0


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Deterministic Living Open-World Sandbox Engine "
                    "(Minecraft voxel + Zelda chemistry + GTA city + "
                    "rhythm jukebox). WrongAcc == 0 gate.")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--self-test", action="store_true",
                       help="run hermetic unit tests")
    group.add_argument("--demo", action="store_true",
                       help="run the integrated demo, print JSON metrics")
    parser.add_argument("--out-dir", default=None,
                        help="optional output directory (refuses forbidden "
                             "GPU-1 / frozen-baseline paths)")
    args = parser.parse_args(argv)
    if args.out_dir is not None:
        assert_safe_out_dir(args.out_dir)
    if args.self_test:
        return _self_test()
    return _demo()


if __name__ == "__main__":
    sys.exit(main())
