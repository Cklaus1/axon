#!/usr/bin/env python3
"""Cere OmniWorld — Neuro-Symbolic SenseWorld Engine & Capability/Transplant Cataloger.

The engine puts *exact* 3D geometry, Z-buffer occlusion, optical flow, binaural
3D spatial audio (ITD / ILD / Doppler / RIR), Mel-DSP / GCC-PHAT and
physics-gated Kalman fusion in deterministic, zero-weight, zero-hallucination
code, while compact open-weight models plug in as *refiners* via frozen-backbone
linear/MLP bridges — never as the owner of geometry, acoustics or invariants.

Modules
=======
1. ``Code3DRenderer`` — zero-weight deterministic scene graph -> G-buffer
   (pinhole projection, exact per-pixel Z-buffer occlusion, normals, albedo,
   analytically projected optical flow) + ``verify_gbuffer_invariants`` gate.
2. ``CodeAudioEngine`` — zero-weight modal impact acoustics (damped-eigenmode
   synthesis per material, impulse-scaled) + binaural 3D spatializer (1/r
   attenuation, Doppler resampling, exact ITD, ILD panning, multi-tap RIR).
3. ``SensePerceptionPipeline`` — pure-Python Mel filterbank log-energies,
   GCC-PHAT cross-correlation azimuth estimator, and ``PhysicsSanityKalman``
   (Mahalanobis innovation gate rejecting impossible sensor teleports while
   keeping the physics prediction).
4. ``catalog_nas_omniworld_models`` — read-only NAS probe + pure-stdlib
   ``.safetensors`` header parser; emits ``omniworld_sense_phys_catalog.json``
   (schema ``axon.omniworld.sense_phys_catalog/1``) and
   ``OMNIWORLD_SENSE_PHYS_CATALOG.md`` with per-model transplant strategies
   (frozen-backbone projectors / G-buffer-conditioned shaders / MoE-LoRA
   distill / direct-code engine) versus the massive training they replace.

Design philosophy: deterministic code owns geometry, acoustics, DSP and
fusion; the neural layer only ever refines texture (V-JEPA 2 / VGGT /
Depth-Anything / DINOv2 / SAM2.1 / ControlNet-Depth) and foley (CLAP / AST /
EnCodec), reasons over world state (Cosmos-Reason1), or supplies control
priorities (GR00T-N1.5 / newton) — each behind a ~1-5M trainable bridge.

Safety rules (CERE policy, enforced here):
  * Pure Python stdlib (``math``, ``struct``, ``json``, ``hashlib``,
    ``pathlib``, ``unittest``, ``argparse``, ``dataclasses``, ``cmath``) —
    CPU-only, zero torch/GPU dependency; there is no GPU code path here at all.
  * NEVER touches GPU 1 (``:18307``, ``:18308``, ``cere-t4``, ``gpu1``,
    ``gpu_1``): ``assert_safe_path`` refuses any path containing a forbidden
    string; no network call exists anywhere in this file.
  * NEVER writes frozen baseline files (``axon_tools_perf_baseline.json``,
    ``trainbench_baseline.json``, ``trainbench_track_b_baseline.json``).
  * The NAS probe of ``/mnt/nas/Models/hf-research/`` is strictly read-only by
    default; a catalog mirror is written to the NAS only when both requested
    and provably writable, and never inside a model directory.
  * ``--self-test`` is 100% hermetic: it runs inside a ``tempfile`` directory
    and touches no host ``/var/lib/axon-forge`` or NAS path.

Usage:
  senseworld_engine.py --self-test
  senseworld_engine.py --catalog [--nas-dir ...] [--telemetry-dir ...] [--mirror-to-nas]
  senseworld_engine.py --demo [--steps N]
"""
from __future__ import annotations

import argparse
import cmath
import dataclasses
import hashlib
import json
import math
import os
import struct
import sys
import unittest
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

# ---------------------------------------------------------------------------
# Constants: safety, schema, defaults
# ---------------------------------------------------------------------------

SCHEMA = "axon.omniworld.sense_phys_catalog/1"
CATALOG_JSON_FILENAME = "omniworld_sense_phys_catalog.json"
CATALOG_MD_FILENAME = "OMNIWORLD_SENSE_PHYS_CATALOG.md"

NAS_HF_DIR = Path("/mnt/nas/Models/hf-research")  # read-only probe target
DEFAULT_TELEMETRY_DIR = Path("/var/lib/axon-forge/telemetry")

# GPU-1 / frozen-infra identifiers this tool must NEVER reference as a target
# of a connection or a write.  Pure-string guards only: nothing here dials.
FORBIDDEN_GPU1_STRINGS = (":18307", ":18308", "cere-t4", "gpu1", "gpu_1")
FROZEN_BASELINE_FILES = (
    "axon_tools_perf_baseline.json",
    "trainbench_baseline.json",
    "trainbench_track_b_baseline.json",
)

# Deterministic demo RNG (no random module needed; reproducibility first).
DEMO_SEED = 0x5E5E5E5E


# ---------------------------------------------------------------------------
# STRICT SAFETY: path guards
# ---------------------------------------------------------------------------

def assert_safe_path(path: str | Path) -> Path:
    """Refuse any path naming GPU-1 infra or a frozen baseline artifact.

    The engine is CPU-only and must never be pointed at (or made to create) a
    path that touches GPU-1 endpoints or frozen baseline files.  Raises
    ``ValueError`` on a forbidden string; returns ``Path(path)``.
    """
    p = Path(path)
    low = str(p).lower()
    for bad in FORBIDDEN_GPU1_STRINGS:
        if bad.lower() in low:
            raise ValueError(
                f"refusing path {str(path)!r}: contains forbidden GPU-1 string "
                f"{bad!r} (this tool is CPU-only and never targets GPU 1)")
    if p.name in FROZEN_BASELINE_FILES:
        raise ValueError(
            f"refusing path {str(path)!r}: name collides with a frozen baseline "
            f"file {p.name!r}")
    return p


def assert_safe_dir(path: str | Path) -> Path:
    """Guard for directories: also refuses writing inside a NAS model dir.

    The NAS probe is read-only by policy; a *mirror* catalog may be written
    only at the NAS root (or another non-model directory), never inside an
    ``org--repo`` model folder.
    """
    p = assert_safe_path(path)
    parts = p.parts
    if len(parts) >= 2:
        parent = parts[-2]
        # A NAS model dir is named "org--repo" (double dash); refuse nesting
        # output inside one so the probe stays read-only in effect.
        if parent.count("--") >= 1 and "hf-research" in parts:
            raise ValueError(
                f"refusing dir {str(path)!r}: nested inside NAS model dir "
                f"{parent!r} (the hf-research probe is read-only)")
    return p


def _atomic_write_json(path: Path, payload: dict) -> None:
    assert_safe_path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=1, sort_keys=True), encoding="utf-8")
    tmp.replace(path)


def _atomic_write_text(path: Path, text: str) -> None:
    assert_safe_path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _round(v: float, nd: int = 6) -> float:
    return round(float(v), nd)


def _is_finite_vec(vec: list[float] | tuple[float, ...]) -> bool:
    return all(math.isfinite(float(v)) for v in vec)


def _clamp(v: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, v))


def _wrap_angle(a: float) -> float:
    """Wrap an angle into (-pi, pi] for reporting / verification only."""
    return math.remainder(a, 2.0 * math.pi)


def _normalize(v: tuple[float, float, float]) -> tuple[float, float, float]:
    n = math.sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2])
    if n <= 1e-12:
        return (0.0, 0.0, 0.0)
    return (v[0] / n, v[1] / n, v[2] / n)


def _radix2_fft(buf: list[complex], *, inverse: bool = False,
                scale_inverse: bool = False) -> list[complex]:
    """Pure-Python iterative Cooley-Tukey Radix-2 FFT, ``O(N log N)``, zero
    external dependencies.

    ``len(buf)`` must be non-empty and a power of two (``ValueError``
    otherwise).  A copy of ``buf`` is bit-reversal-permuted in place, then
    butterflies run for sizes ``2, 4, ..., n`` with ``w = exp(sign * 2j*pi /
    size)`` and ``sign = +1`` for ``inverse`` (else ``-1``).

    The inverse transform is UNNORMALIZED (``sum_k X[k] * exp(+2j*pi*k*m/N)``)
    by default — ``gcc_phat_azimuth`` needs exactly that scale so one inverse
    FFT reproduces its original ``Re sum_k phat[k] * exp(+2j*pi*k*lag/N)``
    lag-sum verbatim.  Pass ``scale_inverse=True`` to divide the inverse
    result by ``N`` (textbook normalized IDFT).
    """
    n = len(buf)
    if n == 0 or (n & (n - 1)) != 0:
        raise ValueError("radix-2 FFT requires a non-empty power-of-2 buffer")
    a = list(buf)
    # Bit-reversal permutation.
    bits = n.bit_length() - 1
    for i in range(n):
        j = 0
        x = i
        for _ in range(bits):
            j = (j << 1) | (x & 1)
            x >>= 1
        if j > i:
            a[i], a[j] = a[j], a[i]
    # Iterative butterfly stages.
    sign = 1.0 if inverse else -1.0
    size = 2
    while size <= n:
        half = size // 2
        w_step = cmath.exp(sign * 2.0j * math.pi / size)
        for i in range(0, n, size):
            w = 1.0 + 0.0j
            for j in range(half):
                u = a[i + j]
                v = a[i + j + half] * w
                a[i + j] = u + v
                a[i + j + half] = u - v
                w *= w_step
        size *= 2
    if inverse and scale_inverse:
        a = [v / n for v in a]
    return a


class LcgRng:
    """Tiny deterministic LCG (no ``random`` module): reproducible demos."""

    def __init__(self, seed: int = DEMO_SEED) -> None:
        self._state = (seed & 0xFFFFFFFF) or 1

    def next_u32(self) -> int:
        # Numerical Recipes constants; 32-bit LCG.
        self._state = (1664525 * self._state + 1013904223) & 0xFFFFFFFF
        return self._state

    def uniform(self) -> float:
        return self.next_u32() / 4294967296.0

    def gaussian(self, mean: float = 0.0, sigma: float = 1.0) -> float:
        # Box-Muller with a cached second sample not needed for this use.
        u1 = max(self.uniform(), 1e-12)
        u2 = self.uniform()
        z = math.sqrt(-2.0 * math.log(u1)) * math.cos(2.0 * math.pi * u2)
        return mean + sigma * z


# ---------------------------------------------------------------------------
# Module 0 — PhysicsCalc: deterministic impulse/energy kinematics
# ---------------------------------------------------------------------------

@dataclass
class ImpactEvent:
    """Result of a deterministic point-mass impact computation."""

    mass_kg: float
    speed_mps: float
    impulse_n_s: float       # momentum change in N*s (kg*m/s)
    kinetic_energy_j: float
    peak_force_n: float      # over an assumed contact time
    contact_time_s: float

    def as_dict(self) -> dict:
        return {
            "mass_kg": _round(self.mass_kg, 9),
            "speed_mps": _round(self.speed_mps, 9),
            "impulse_n_s": _round(self.impulse_n_s, 9),
            "kinetic_energy_j": _round(self.kinetic_energy_j, 9),
            "peak_force_n": _round(self.peak_force_n, 9),
            "contact_time_s": _round(self.contact_time_s, 9),
        }


def physics_impact(mass_kg: float, speed_mps: float,
                   contact_time_s: float = 0.004) -> ImpactEvent:
    """Exact momentum/energy/force math for a collision event.

    ``impulse_n_s`` is the impulse in N*s (kg*m/s); ``peak_force_n`` assumes a
    half-sine contact pulse of ``contact_time_s``.
    """
    if mass_kg <= 0.0 or speed_mps < 0.0 or contact_time_s <= 0.0:
        raise ValueError("mass/speed/contact_time must be physical (m>0, v>=0, tc>0)")
    impulse = mass_kg * speed_mps            # N*s == kg*m/s
    ke = 0.5 * mass_kg * speed_mps * speed_mps
    # Half-sine pulse: F_peak = (pi/2) * impulse / contact_time.
    peak = (math.pi / 2.0) * impulse / contact_time_s
    return ImpactEvent(mass_kg, speed_mps, impulse, ke, peak, contact_time_s)


# ---------------------------------------------------------------------------
# Module 1 — Code3DRenderer: zero-weight scene graph + G-buffer + Z-buffer
# ---------------------------------------------------------------------------

@dataclass
class SceneObject:
    """One sphere primitive in the deterministic scene graph.

    ``pos``/``vel`` are world-frame (x, y, z) metres and m/s.  ``radius`` in
    metres.  ``material`` names the modal-acoustics class shared with
    ``CodeAudioEngine``.  ``albedo`` is linear RGB in [0, 1].
    """

    obj_id: int
    name: str
    pos: tuple[float, float, float] = (0.0, 0.0, 0.0)
    vel: tuple[float, float, float] = (0.0, 0.0, 0.0)
    radius: float = 0.5
    material: str = "metal"
    albedo: tuple[float, float, float] = (0.8, 0.8, 0.8)

    def __post_init__(self) -> None:
        if self.radius <= 0.0:
            raise ValueError(f"{self.name}: radius must be positive")
        if not _is_finite_vec(self.pos) or not _is_finite_vec(self.vel):
            raise ValueError(f"{self.name}: pos/vel must be finite")


@dataclass
class CameraSpec:
    """Pinhole camera: intrinsics + world position (no rotation; +z forward)."""

    width: int = 64
    height: int = 48
    fx: float = 60.0
    fy: float = 60.0
    cx: float = 32.0
    cy: float = 24.0
    pos: tuple[float, float, float] = (0.0, 0.0, 0.0)

    def __post_init__(self) -> None:
        if self.fx <= 0.0 or self.fy <= 0.0:
            raise ValueError("intrinsics fx/fy must be positive")


def project_point(p: tuple[float, float, float], cam: CameraSpec) -> tuple[float, float, float]:
    """Project a world point to ``(u, v, depth)``; depth <= 0 means behind camera."""
    dx = p[0] - cam.pos[0]
    dy = p[1] - cam.pos[1]
    dz = p[2] - cam.pos[2]
    if dz <= 1e-9:
        return (float("nan"), float("nan"), dz)
    u = cam.cx + cam.fx * dx / dz
    v = cam.cy + cam.fy * dy / dz
    return (u, v, dz)


def render_gbuffer(objects: list[SceneObject], cam: CameraSpec) -> dict:
    """Rasterize the scene into a G-buffer with an exact per-pixel Z-buffer.

    Returns a dict with keys ``depth``/``object_id``/``normal``/``albedo``/
    ``optical_flow`` (all ``height x width`` nested lists), ``coverage``
    (count of pixels owned by a visible object) and ``projected`` (per-object
    analytic screen info: ``u``, ``v``, ``depth``, ``radius_px``,
    ``flow_px_s``).  Object ids are 1-based; 0 == background.

    Optical flow is *analytic*: the camera is static, so each pixel's flow is
    the image-plane derivative of the sphere's projected centre, scaled by the
    perspective depth ratio ``(1 - r_px^2 / d^2)`` — the exact silhouette flow
    field of a translating sphere under the pinhole model.  Flow is only
    written where the object actually owns the Z-buffer.
    """
    h, w = cam.height, cam.width
    depth: list[list[float]] = [[math.inf] * w for _ in range(h)]
    object_id: list[list[int]] = [[0] * w for _ in range(h)]
    normal: list[list[tuple[float, float, float]]] = [[(0.0, 0.0, 0.0)] * w for _ in range(h)]
    albedo: list[list[tuple[float, float, float]]] = [[(0.0, 0.0, 0.0)] * w for _ in range(h)]
    flow: list[list[tuple[float, float, float]]] = [[(0.0, 0.0, 0.0)] * w for _ in range(h)]
    projected: dict[str, Any] = {}

    # Sort far-to-near is unnecessary with a Z-buffer, but rasterize every
    # object fully and let depth win ties deterministically (nearer wins;
    # equal depths keep the first-written owner).
    for obj in objects:
        cu, cv, cd = project_point(obj.pos, cam)
        if not math.isfinite(cd) or cd <= 0.0:
            projected[obj.name] = {"visible": False, "reason": "behind_camera"}
            continue
        r_px = cam.fx * obj.radius / cd          # circular silhouette radius
        if r_px <= 0.0:
            projected[obj.name] = {"visible": False, "reason": "zero_radius_px"}
            continue
        u0 = int(max(0.0, math.floor(cu - r_px)))
        u1 = int(min(w - 1, math.ceil(cu + r_px)))
        v0 = int(max(0.0, math.floor(cv - r_px)))
        v1 = int(min(h - 1, math.ceil(cv + r_px)))
        # Exact quotient-rule analytic optical flow of the silhouette centre (px/s):
        # d/dt (cx + fx * dx / dz) = fx * (vx * dz - dx * vz) / dz^2
        dx_c = obj.pos[0] - cam.pos[0]
        dy_c = obj.pos[1] - cam.pos[1]
        du_dt = cam.fx * (obj.vel[0] * cd - dx_c * obj.vel[2]) / (cd * cd)
        dv_dt = cam.fy * (obj.vel[1] * cd - dy_c * obj.vel[2]) / (cd * cd)
        # Radial scaling: a point at silhouette offset r moves by factor
        # (1 - r^2/d^2); we evaluate at the object's own radius for the
        # per-object receipt and per-pixel below with the pixel's own offset.
        centre_flow = (du_dt, dv_dt, 0.0)
        visible_pixels = 0
        for vy in range(v0, v1 + 1):
            row_d = depth[vy]
            row_o = object_id[vy]
            row_n = normal[vy]
            row_a = albedo[vy]
            row_f = flow[vy]
            for vx in range(u0, u1 + 1):
                dx_pix = vx + 0.5 - cu
                dy_pix = vy + 0.5 - cv
                rr2 = dx_pix * dx_pix + dy_pix * dy_pix
                if rr2 > r_px * r_px:
                    continue
                # Exact sphere depth field under the pinhole model: the
                # silhouette edge (r_px) recedes to the sphere's centre depth;
                # the visible centre bulges toward the camera by the radius.
                xw = dx_pix * cd / cam.fx
                yw = dy_pix * cd / cam.fy
                inside = obj.radius * obj.radius - (xw * xw + yw * yw)
                if inside < 0.0:
                    continue
                z_surf = cd - math.sqrt(inside)
                if z_surf < row_d[vx]:
                    row_d[vx] = z_surf
                    row_o[vx] = obj.obj_id
                    nx, ny = xw / obj.radius, yw / obj.radius
                    nz = math.sqrt(max(0.0, 1.0 - nx * nx - ny * ny))
                    row_n[vx] = _normalize((nx, ny, nz))
                    row_a[vx] = obj.albedo
                    # Perspective-correct per-pixel flow: surface point at z_surf
                    # projects with depth ratio cd / z_surf (dimensionless, both in metres).
                    scale = (cd / z_surf) if z_surf > 1e-6 else 1.0
                    row_f[vx] = (du_dt * scale, dv_dt * scale, 0.0)
                    visible_pixels += 1
        projected[obj.name] = {
            # "visible" means it won at least one Z-buffer pixel: an object
            # fully occluded by a collinear nearer sphere is not visible.
            "visible": visible_pixels > 0,
            "u": _round(cu, 4), "v": _round(cv, 4), "depth": _round(cd, 4),
            "radius_px": _round(r_px, 4),
            "flow_px_s": [_round(centre_flow[0], 4), _round(centre_flow[1], 4)],
            "pixels": visible_pixels,
        }

    coverage = sum(1 for row in object_id for oid in row if oid != 0)
    return {
        "width": w, "height": h,
        "depth": depth, "object_id": object_id, "normal": normal,
        "albedo": albedo, "optical_flow": flow, "projected": projected,
        "coverage": coverage,
    }


def verify_gbuffer_invariants(objects: list[SceneObject], cam: CameraSpec,
                              gbuf: dict) -> dict:
    """Hard ``WrongAcc == 0`` gate for the deterministic renderer.

    Checks:
      * exact Z-buffer occlusion: for every pair of visible objects collinear
        with the camera, the nearer one fully owns its silhouette — zero far
        pixels survive inside the near disc (a farther *fully hidden* object
        is legitimately invisible and is not counted);
      * all written depth/normal values are finite and physically sane
        (0 < depth, |normal| == 1 within 1e-6);
      * every visible object owns non-zero pixel coverage.

    Returns ``{"pass": bool, "wrong_acc": int, "checks": {...}}``.
    """
    wrong = 0
    checks: dict[str, Any] = {}
    w, h = gbuf["width"], gbuf["height"]
    depth, object_id, normal = gbuf["depth"], gbuf["object_id"], gbuf["normal"]

    # (1) finite + sane depth & normals.
    finite_ok = True
    for vy in range(h):
        for vx in range(w):
            d = depth[vy][vx]
            if object_id[vy][vx] != 0:
                if not (math.isfinite(d) and d > 0.0):
                    finite_ok = False
                n = normal[vy][vx]
                nlen = math.sqrt(n[0] * n[0] + n[1] * n[1] + n[2] * n[2])
                if abs(nlen - 1.0) > 1e-6:
                    finite_ok = False
    checks["depth_normals_finite"] = finite_ok
    wrong += 0 if finite_ok else 1

    # (2) occlusion: collinear nearer sphere fully hides farther sphere.
    occl_ok = True
    by_name = {o.name: o for o in objects}

    # General rule: for every ordered pair of visible objects collinear with
    # the camera, the nearer one must own every pixel inside its silhouette
    # (no far pixel may survive there).
    sorted_objs = sorted(
        (o for o in objects
         if gbuf["projected"].get(o.name, {}).get("visible")),
        key=lambda o: project_point(o.pos, cam)[2])
    for i, near in enumerate(sorted_objs):
        cu_n, cv_n, cd_n = project_point(near.pos, cam)
        r_n = cam.fx * near.radius / cd_n
        for far in sorted_objs[i + 1:]:
            cu_f, cv_f, cd_f = project_point(far.pos, cam)
            if abs(cu_n - cu_f) > 1e-9 or abs(cv_n - cv_f) > 1e-9:
                continue
            bad = 0
            y_lo = max(0, int(math.floor(cv_n - r_n)))
            y_hi = min(h, int(math.ceil(cv_n + r_n)) + 1)
            x_lo = max(0, int(math.floor(cu_n - r_n)))
            x_hi = min(w, int(math.ceil(cu_n + r_n)) + 1)
            for py in range(y_lo, y_hi):
                for px in range(x_lo, x_hi):
                    dxp = px + 0.5 - cu_n
                    dyp = py + 0.5 - cv_n
                    if dxp * dxp + dyp * dyp > r_n * r_n:
                        continue
                    if object_id[py][px] == far.obj_id:
                        bad += 1
            if bad != 0:
                occl_ok = False
    checks["zbuffer_occlusion"] = occl_ok
    wrong += 0 if occl_ok else 1

    # (3) coverage for visible objects (only those that actually won pixels).
    cov_ok = True
    for obj in objects:
        info = gbuf["projected"].get(obj.name, {})
        if info.get("pixels", 0) > 0:
            owned = sum(1 for row in object_id for oid in row if oid == obj.obj_id)
            if owned <= 0:
                cov_ok = False
    checks["visible_coverage_nonzero"] = cov_ok
    wrong += 0 if cov_ok else 1

    return {"pass": wrong == 0, "wrong_acc": wrong, "checks": checks}


# ---------------------------------------------------------------------------
# Module 2 — CodeAudioEngine: modal impact acoustics + binaural 3D spatializer
# ---------------------------------------------------------------------------

# Modal parameters per material: (eigenfrequencies Hz, decay rates 1/s).
# Real struck bodies ring on inharmonic mode families with material-specific
# damping — metal is bright and long-ringing, wood dull and fast, rubber is
# nearly aperiodic.  Frequencies scale with the impact impulse (harder hit ->
# effectively stiffer contact -> brighter, higher partials).
MODAL_MATERIALS: dict[str, dict[str, list[float]]] = {
    "metal": {"freqs": [512.0, 1331.0, 2177.0, 3289.0, 4610.0],
              "decays": [9.0, 12.0, 16.0, 20.0, 26.0]},
    "ceramic": {"freqs": [880.0, 2310.0, 4180.0, 6600.0],
                "decays": [14.0, 18.0, 24.0, 30.0]},
    "wood": {"freqs": [220.0, 587.0, 1174.0, 1961.0],
             "decays": [22.0, 30.0, 40.0, 52.0]},
    "rubber": {"freqs": [140.0, 330.0, 610.0],
               "decays": [40.0, 55.0, 70.0]},
}


def synthesize_modal_impact(impulse_n: float, material: str = "metal",
                            sample_rate: int = 16000,
                            duration_s: float = 0.08) -> list[float]:
    """Damped-eigenmode (modal) impact synthesis — pure Python, zero weights.

    ``x(t) = sum_k A_k * exp(-d_k t) * sin(2 pi f_k t + phi_k)`` with
    phi_k = pi/2 (all modes start in phase, as a struck body does), mode
    amplitudes A_k ~ 1/k (harmonic roll-off), and the whole spectrum scaled by
    the impact impulse: amplitude linear in impulse, eigenfrequencies raised
    by a sub-linear stiffness factor ``(1 + 0.05 * sqrt(impulse_n))`` so a
    harder hit rings brighter — the qualitative behaviour of real contact
    acoustics, computed exactly.
    """
    if material not in MODAL_MATERIALS:
        raise ValueError(f"unknown material {material!r}; expected one of "
                         f"{sorted(MODAL_MATERIALS)}")
    if impulse_n < 0.0 or sample_rate <= 0 or duration_s <= 0.0:
        raise ValueError("impulse_n/sample_rate/duration_s must be physical")
    spec = MODAL_MATERIALS[material]
    n_samples = int(round(duration_s * sample_rate))
    stiffness = 1.0 + 0.05 * math.sqrt(impulse_n)
    # Normalize amplitude: peak envelope ~1 for impulse_n around 1e6 nN*s.
    amp = impulse_n / 1e6 if impulse_n > 0.0 else 0.0
    if amp <= 0.0:
        return [0.0] * n_samples
    out: list[float] = []
    two_pi = 2.0 * math.pi
    for i in range(n_samples):
        t = i / sample_rate
        s = 0.0
        for k, (f0, d) in enumerate(zip(spec["freqs"], spec["decays"]), start=1):
            f = f0 * stiffness
            s += (1.0 / k) * math.exp(-d * t) * math.sin(two_pi * f * t + math.pi / 2.0)
        out.append(amp * s)
    return out


def _doppler_ratio(src_vel: tuple[float, float, float],
                   listener_pos: tuple[float, float, float],
                   src_pos: tuple[float, float, float],
                   speed_of_sound: float) -> float:
    """Exact radial Doppler playback-rate ratio ``c / (c + v_radial)``.

    Convention: ``(src_pos - listener_pos)`` points from the listener to the
    source; ``v_radial`` is the source velocity component *toward* the
    listener (positive = approaching).  While approaching, ``v_radial > 0``
    and the ratio is > 1: the received signal is time-compressed, playback
    rate rises and pitch rises — exactly the siren effect.
    """
    dx = src_pos[0] - listener_pos[0]
    dy = src_pos[1] - listener_pos[1]
    dz = src_pos[2] - listener_pos[2]
    dist = math.sqrt(dx * dx + dy * dy + dz * dz)
    if dist <= 1e-12:
        v_radial = 0.0
    else:
        # Unit vector listener -> source; a POSITIVE projection of the source
        # velocity onto that vector means the source moves AWAY (receding).
        v_away = (src_vel[0] * dx + src_vel[1] * dy + src_vel[2] * dz) / dist
        v_radial = -v_away   # positive = approaching
    denom = speed_of_sound - v_radial
    if denom <= 1e-9:
        denom = 1e-9  # guard supersonic approach; stays finite
    # Approaching (v_radial > 0): ratio = c / (c - v_radial) > 1 -> pitch rises.
    # Receding (v_radial < 0): ratio < 1 -> pitch falls.
    return speed_of_sound / denom


def _resample_linear(mono: list[float], ratio: float) -> list[float]:
    """Time-scale a signal by ``ratio`` (playback rate change) via linear interp.

    ``ratio > 1`` speeds the signal up (pitch up); length is preserved by
    truncating/expanding to the input length.
    """
    if abs(ratio - 1.0) < 1e-12 or len(mono) == 0:
        return list(mono)
    out: list[float] = []
    n = len(mono)
    for i in range(n):
        # Inverse mapping: output sample i corresponds to source position
        # i * ratio.  ``ratio > 1`` compresses the source (faster playback,
        # higher pitch); ``ratio < 1`` stretches it (slower, lower pitch).
        t = i * ratio
        i0 = int(math.floor(t))
        frac = t - i0
        if i0 + 1 < n:
            out.append(mono[i0] * (1.0 - frac) + mono[i0 + 1] * frac)
        elif i0 < n:
            out.append(mono[i0])
        else:
            out.append(0.0)
    return out


def _fir_fractional_delay(sig: list[float], delay_samples: float,
                          gain: float = 1.0) -> list[float]:
    """Apply a fractional-sample delay with Catmull-Rom (cubic) interpolation.

    ``delay_samples`` may be fractional (exact ITD resolution below one
    sample at 16 kHz).  Causal: output ``i`` reads the source centred at
    ``i - delay_samples``; out-of-range taps are zero-padded.  The
    interpolator is the standard Catmull-Rom cubic through samples
    ``P1-1 .. P1+2`` evaluated at fractional position ``u``.
    """
    if len(sig) == 0:
        return []
    if abs(delay_samples) < 1e-9 and abs(gain - 1.0) < 1e-12:
        return list(sig)
    d = max(0.0, float(delay_samples))
    n = len(sig)

    def _s(k: int) -> float:
        return sig[k] if 0 <= k < n else 0.0

    out: list[float] = []
    for i in range(n):
        t = i - d              # source coordinate
        i1 = int(math.floor(t))  # P1 = sig[i1]; u in [0, 1)
        u = t - i1
        p0, p1, p2, p3 = _s(i1 - 1), _s(i1), _s(i1 + 1), _s(i1 + 2)
        val = 0.5 * ((2.0 * p1)
                     + (-p0 + p2) * u
                     + (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * u * u
                     + (-p0 + 3.0 * p1 - 3.0 * p2 + p3) * u * u * u)
        out.append(gain * val)
    return out


def _ild_gains(src_pos: tuple[float, float, float],
               listener_pos: tuple[float, float, float],
               ear_sep: float) -> tuple[float, float]:
    """Intensity-difference panning gains from the source azimuth.

    Azimuth measured from the listener's forward axis (+z), positive to the
    listener's right (+x).  Returns ``(g_left, g_right)`` with
    ``g_l^2 + g_r^2 == 1`` (equal-power panning).
    """
    dx = src_pos[0] - listener_pos[0]
    dz = src_pos[2] - listener_pos[2]
    if abs(dx) <= 1e-12 and abs(dz) <= 1e-12:
        return (math.sqrt(0.5), math.sqrt(0.5))
    # sin/cos of the azimuth, clamped to [-1, 1].
    horiz = math.sqrt(dx * dx + dz * dz)
    s = _clamp(dx / horiz if horiz > 1e-12 else 0.0, -1.0, 1.0)
    # Standard equal-power pan law: pan position p = (s + 1) / 2 in [0, 1]
    # (0 = hard left, 0.5 = centre, 1 = hard right); gains
    # g_l = cos(p * pi/2), g_r = sin(p * pi/2) give g_l^2 + g_r^2 == 1 and
    # monotone L/R energy crossover — the ILD cue the GCC-PHAT/energy tests
    # verify.
    p = 0.5 * (s + 1.0)
    g_l = math.cos(0.5 * math.pi * p)
    g_r = math.sin(0.5 * math.pi * p)
    return (g_l, g_r)


def _rir_convolve(x: list[float], sample_rate: int, rt60: float,
                  early_taps_ms: tuple[float, ...] = (7.0, 13.0, 21.0, 30.0),
                  early_gains: tuple[float, ...] = (0.35, 0.25, 0.18, 0.12),
                  n_late_taps: int = 256) -> list[float]:
    """Multi-tap Room Impulse Response: sparse early reflections + decaying tail.

    The late tail is an exponentially decaying noise-free deterministic sum
    (sign-alternating so it does not add DC), with the decay constant set by
    ``rt60`` (``exp(-6 ln10 * t / rt60)`` reaches -60 dB at t = rt60).  Pure
    linear filtering — no weights.
    """
    if rt60 <= 0.0:
        return list(x)
    sr = float(sample_rate)
    impulse: list[float] = [1.0]
    for ms, g in zip(early_taps_ms, early_gains):
        idx = int(round(ms * 0.001 * sr))
        if idx >= len(impulse):
            # Grow with the tap at its index (one append), or pad then append.
            if idx == len(impulse):
                impulse.append(g)
            else:
                impulse.extend([0.0] * (idx - len(impulse)))
                impulse.append(g)
        else:
            impulse[idx] += g
    # Late reverb tail.
    tail_len = min(n_late_taps, int(sr * rt60) + 1)
    decay = math.exp(-6.0 * math.log(10.0) / (sr * rt60))
    for k in range(1, tail_len):
        if len(impulse) <= k:
            impulse.append(0.0)
        sign = 1.0 if (k % 2 == 0) else -0.85
        impulse[k] += sign * (decay ** k) * 0.30
    # Linear convolution (small signals; O(n*m) is fine for <= a few thousand).
    n = len(x) + len(impulse) - 1
    y = [0.0] * n
    for i, xi in enumerate(x):
        if xi == 0.0:
            continue
        for j, hj in enumerate(impulse):
            y[i + j] += xi * hj
    # Normalize the *output* to the dry RMS with one scalar per channel: the
    # room colours the spectrum but never the absolute level, and the SAME
    # scalar applied to both channels preserves the L/R pan ratio exactly.
    e_x = math.sqrt(sum(v * v for v in x))
    e_y = math.sqrt(sum(v * v for v in y))
    if e_x > 1e-12 and e_y > 1e-12:
        scale = e_x / e_y
        y = [v * scale for v in y]
    return y


def spatialize_3d_stereo(mono: list[float],
                         src_pos: tuple[float, float, float],
                         src_vel: tuple[float, float, float],
                         listener_pos: tuple[float, float, float] = (0.0, 0.0, 0.0),
                         sample_rate: int = 16000,
                         ear_sep: float = 0.18,
                         speed_of_sound: float = 343.0,
                         room_rt60: float = 0.25) -> tuple[list[float], list[float]]:
    """Binaural 3D spatializer: 1/r, Doppler, exact ITD, ILD, multi-tap RIR.

    Chain per ear: Doppler resample -> 1/r attenuation -> ILD equal-power pan
    -> exact fractional ITD delay (Woodworth rose: contralateral path longer
    by ``ear_sep * (1 + sin(theta))`` for azimuth theta) -> RIR convolution.
    Returns ``(left, right)``.
    """
    if len(mono) == 0:
        return ([], [])
    # 1) Doppler (radial velocity toward listener).
    ratio = _doppler_ratio(src_vel, listener_pos, src_pos, speed_of_sound)
    sig = _resample_linear(mono, ratio)

    # 2) Distance attenuation with a 1 m reference (singular at r=0 guarded).
    #    Convention: (src_pos - listener_pos) points from the listener to the
    #    source, so a source at +z sits *in front* of the listener.
    dx = src_pos[0] - listener_pos[0]
    dy = src_pos[1] - listener_pos[1]
    dz = src_pos[2] - listener_pos[2]
    dist = math.sqrt(dx * dx + dy * dy + dz * dz)
    dist = max(dist, 0.05)
    atten = 1.0 / dist
    sig = [v * atten for v in sig]

    # 3) ILD equal-power pan from azimuth (gains squared sum to 1).
    g_l, g_r = _ild_gains(src_pos, listener_pos, ear_sep)
    left = [v * g_l for v in sig]
    right = [v * g_r for v in sig]

    # 4) Exact ITD (Woodworth): interaural path difference for azimuth theta
    #    measured from straight ahead, positive right.  A source on the RIGHT
    #    reaches the RIGHT ear directly and the LEFT ear around the head, so
    #    the ipsilateral path is shorter:
    #    dR = ear_sep * (1 - sin(theta)), dL = ear_sep * (1 + sin(theta)),
    #    with delays measured from the *shortest* path so both channels stay
    #    causal and time-aligned (subtract the common minimum).  Straight
    #    ahead, sin(theta) = 0 and both delays vanish exactly.
    horiz = math.sqrt(dx * dx + dz * dz)
    sin_theta = _clamp(dx / horiz if horiz > 1e-12 else 0.0, -1.0, 1.0)
    itd_left = ear_sep * (1.0 + sin_theta) / speed_of_sound
    itd_right = ear_sep * (1.0 - sin_theta) / speed_of_sound
    itd_min = min(itd_left, itd_right)
    left = _fir_fractional_delay(left, (itd_left - itd_min) * sample_rate)
    right = _fir_fractional_delay(right, (itd_right - itd_min) * sample_rate)

    # 5) Multi-tap RIR (early reflections + decaying late tail) — the SAME
    #    deterministic filter on both channels, so relative L/R energy and
    #    ITD cues survive the room.  Absolute loudness is restored to the dry
    #    RMS with ONE scalar applied to the joint (left, right) energy, so
    #    the pan law is untouched.
    left = _rir_convolve(left, sample_rate, room_rt60)
    right = _rir_convolve(right, sample_rate, room_rt60)
    e_dry = math.sqrt(sum(v * v for v in sig))
    e_joint = math.sqrt(sum(v * v for v in left) + sum(v * v for v in right))
    if e_dry > 1e-12 and e_joint > 1e-12:
        scale = e_dry / e_joint
        left = [v * scale for v in left]
        right = [v * scale for v in right]
    return (left, right)


# ---------------------------------------------------------------------------
# Module 3 — SensePerceptionPipeline: Mel-DSP, GCC-PHAT, physics-gated Kalman
# ---------------------------------------------------------------------------

def _hz_to_mel(hz: float) -> float:
    """O'Shaughnessy mel scale: 2595 * log10(1 + hz / 700)."""
    return 2595.0 * math.log10(1.0 + hz / 700.0)


def _mel_to_hz(m: float) -> float:
    return 700.0 * (10.0 ** (m / 2595.0) - 1.0)


def mel_filterbank_energy(samples: list[float], sample_rate: int = 16000,
                          n_mels: int = 16) -> list[float]:
    """Pure-Python Mel log-energies: FFT magnitude spectrum -> triangular
    Mel filterbank -> log(1 + energy).

    No FFT library: an exact iterative Radix-2 Cooley-Tukey FFT
    (``_radix2_fft``, O(N log N)) over the zero-padded 512-point Hann window
    replaces the old O(N^2) direct DFT with identical magnitudes (the old
    ``re + i*im`` accumulation is the complex conjugate of the FFT bin, and
    ``|z| == |conj(z)|``).  Returns one log-energy per Mel band.
    """
    if n_mels < 2 or sample_rate <= 0 or len(samples) == 0:
        raise ValueError("n_mels>=2, sample_rate>0 and non-empty samples required")
    n_fft = 512
    # Magnitude spectrum of one windowed frame (Hann): one exact FFT of the
    # windowed zero-padded frame; n_fft is a power of two, so no padding here.
    frame = samples[:n_fft]
    n = len(frame)
    buf: list[complex] = [0j] * n_fft
    for i in range(n):
        win = 0.5 - 0.5 * math.cos(2.0 * math.pi * i / max(1, n - 1))
        buf[i] = complex(frame[i] * win, 0.0)
    spec = _radix2_fft(buf)
    mags = [abs(spec[k]) for k in range(n_fft // 2 + 1)]
    # Triangular Mel filters spaced uniformly in Mel space (converted back to Hz).
    nyq = sample_rate / 2.0
    m_lo = _hz_to_mel(0.0)
    m_hi = _hz_to_mel(nyq)
    edges = [_mel_to_hz(m_lo + (m_hi - m_lo) * j / (n_mels + 1))
             for j in range(n_mels + 2)]
    bin_hz = nyq / (n_fft // 2)
    out: list[float] = []
    for b in range(n_mels):
        lo, mid, hi = edges[b], edges[b + 1], edges[b + 2]
        energy = 0.0
        for k in range(n_fft // 2 + 1):
            f = k * bin_hz
            w = 0.0
            if lo < f < mid:
                w = (f - lo) / (mid - lo) if mid > lo else 0.0
            elif mid <= f < hi:
                w = (hi - f) / (hi - mid) if hi > mid else 0.0
            if w > 0.0:
                energy += w * mags[k] * mags[k]
        out.append(math.log(1.0 + energy))
    return out


def gcc_phat_azimuth(left: list[float], right: list[float],
                     sample_rate: int = 16000, ear_sep: float = 0.18,
                     speed_of_sound: float = 343.0) -> dict:
    """GCC-PHAT cross-correlation azimuth estimator (pure Python, cmath FFT).

    Computes the generalized cross-correlation with phase transform
    (Knapp & Carter): ``R[t] = sum_f S_lr(f) / |S_lr(f)| * exp(2 pi i f t)``
    over a lag grid, then takes the peak lag.  The ITD converts to azimuth
    via the same Woodworth relation used by the spatializer, inverted:
    ``sin(theta) = (dL - dR) / ear_sep`` with ``d = lag_samples / sr * c``.

    The lag grid is evaluated with ONE unnormalized inverse Radix-2 FFT of the
    zero-padded PHAT spectrum (``_radix2_fft``), so the whole estimator is
    O(n_fft log n_fft); the peak values match the old O(max_lag * n_fft)
    direct lag-sum verbatim.

    Sign convention: azimuth positive to the RIGHT of the listener, negative
    to the left — matching ``spatialize_3d_stereo``.  Returns
    ``{"delay_samples": float, "itd_s": float, "azimuth_rad": float,
    "peak": float}`` where ``delay_samples`` is the left-minus-right lag
    (negative when the right ear leads, i.e. source on the right).
    """
    if len(left) == 0 or len(right) == 0:
        raise ValueError("both channels must be non-empty")
    # Rectangular analysis frames with generous zero padding (n_fft >= 4n):
    # a window would broaden the PHAT peak and destroy sub-sample lag
    # resolution, which is the whole point of the estimator.
    n = min(len(left), len(right))
    n_fft = 1
    while n_fft < 4 * n:
        n_fft *= 2

    # Forward DFTs over one-sided bins, computed with the exact O(N log N)
    # Radix-2 FFT (n_fft >= 4n is always a power of two by construction).
    def _fft_padded(x: list[float]) -> list[complex]:
        padded = [complex(v, 0.0) for v in x[:n]] + [0j] * (n_fft - n)
        return _radix2_fft(padded)[: n_fft // 2 + 1]

    L = _fft_padded(left)
    R = _fft_padded(right)
    # GCC-PHAT spectrum: cross-power normalized to unit magnitude.
    phat: list[complex] = []
    for k in range(len(L)):
        num = L[k] * R[k].conjugate()
        den = abs(num)
        phat.append(num / den if den > 1e-12 else 0.0 + 0.0j)

    # Peak lag search.  R[lag] = Re sum_k phat[k] exp(2 pi i k lag / n_fft)
    # is the (circular) cross-correlation of L against a RIGHT-shifted copy:
    # when the RIGHT ear carries the longer path (source on the left) the
    # peak lands at lag = +d; source on the right peaks at lag = -d.  The
    # one-sided phat is zero-padded back to n_fft and transformed with a
    # single unnormalized inverse FFT; corr[lag % n_fft].real is then exactly
    # the old per-lag sum (the k > n_fft//2 bins carry zero weight), with
    # negative lags reading the standard circular-wrap bins.
    max_lag = int(math.ceil(ear_sep / speed_of_sound * sample_rate)) + 8
    phat_full = phat + [0j] * (n_fft - len(phat))
    corr = _radix2_fft(phat_full, inverse=True)
    vals: dict[int, float] = {}
    for lag in range(-max_lag, max_lag + 1):
        vals[lag] = corr[lag % n_fft].real
    best_lag = max(vals, key=lambda l: vals[l])
    best_val = vals[best_lag]

    # Sub-sample refinement: parabolic interpolation through (lag-1, lag,
    # lag+1) — the standard GCC-PHAT trick for sub-sample ITD resolution.
    def _val(l: int) -> float:
        return vals.get(l, -1e18)
    y0, y1, y2 = _val(best_lag - 1), _val(best_lag), _val(best_lag + 1)
    denom = y0 - 2.0 * y1 + y2
    delta = 0.0
    if abs(denom) > 1e-12:
        delta = _clamp(0.5 * (y0 - y2) / denom, -0.5, 0.5)
    lag_f = best_lag + delta

    # ITD convention (matches spatialize_3d_stereo): with Woodworth,
    # dL - dR = 2 * ear_sep * sin(theta) / c, and the cross-correlation lag
    # equals that delay difference directly (lag = (dL - dR) * sr).
    itd_s = lag_f / sample_rate
    sin_theta = _clamp((itd_s * speed_of_sound) / (2.0 * ear_sep), -1.0, 1.0)
    azimuth = math.asin(sin_theta)
    return {
        "delay_samples": lag_f,
        "itd_s": itd_s,
        "azimuth_rad": azimuth,
        "peak": best_val,
    }


# ---------------------------------------------------------------------------
# PhysicsSanityKalman: physics-gated fusion with Mahalanobis innovation gate
# ---------------------------------------------------------------------------

@dataclass
class KalmanState:
    """2D state [x, z] with velocities [vx, vz] (planar tracker)."""

    x: float = 0.0
    z: float = 0.0
    vx: float = 0.0
    vz: float = 0.0


class PhysicsSanityKalman:
    """Fuses noisy position/velocity sensor observations with an exact
    constant-velocity physics prediction, gated by a Mahalanobis innovation
    test.

    Prediction step: ``x_pred = f(x_prev, u, dt)`` — constant-velocity
    extrapolation with optional control acceleration ``u``.  Update step:
    a Kalman gain blend of prediction and observation, but ONLY if the
    innovation passes ``|innov| <= gate_sigma * sigma_obs`` in every channel.
    A rejected innovation means the sensor lied (a teleport glitch): the
    physics prediction is kept and ``glitch_rejected`` is set True — the
    ``WrongAcc == 0`` guarantee that impossible sensor data can never enter
    the state estimate.
    """

    def __init__(self, state: KalmanState | None = None,
                 q_pos: float = 1e-3, q_vel: float = 1e-2,
                 r_pos: float = 0.05, r_vel: float = 0.5,
                 gate_sigma: float = 3.0) -> None:
        self.state = state or KalmanState()
        # Process covariance (diagonal) and measurement noise variance.
        self.q_pos = q_pos
        self.q_vel = q_vel
        self.r_pos = r_pos
        self.r_vel = r_vel
        self.gate_sigma = gate_sigma
        # Covariance P (diagonal: x, z, vx, vz).
        self.p = [1.0, 1.0, 1.0, 1.0]
        self.last_innovation: list[float] = [0.0, 0.0, 0.0, 0.0]
        self.glitch_rejected = False
        self.steps = 0

    def predict(self, u: tuple[float, float] = (0.0, 0.0), dt: float = 0.1) -> KalmanState:
        """Exact constant-velocity prediction ``x_pred = f(x_prev, u, dt)``."""
        s = self.state
        s.x += s.vx * dt + 0.5 * u[0] * dt * dt
        s.z += s.vz * dt + 0.5 * u[1] * dt * dt
        s.vx += u[0] * dt
        s.vz += u[1] * dt
        # Covariance grows with process noise.
        self.p[0] += self.q_pos + dt * dt * self.q_vel
        self.p[2] += self.q_vel
        self.p[1] += self.q_pos + dt * dt * self.q_vel
        self.p[3] += self.q_vel
        self.steps += 1
        return KalmanState(s.x, s.z, s.vx, s.vz)

    def update(self, obs_pos: tuple[float, float],
               obs_vel: tuple[float, float] | None = None) -> KalmanState:
        """Kalman update with a Mahalanobis innovation sanity gate.

        ``obs_pos``/``obs_vel`` are noisy sensor readings.  If any channel's
        innovation exceeds ``gate_sigma * sqrt(sigma_obs^2 + P_channel)``,
        the observation is rejected as a sensor glitch and the physics
        prediction is kept untouched (``glitch_rejected = True``).
        """
        s = self.state
        innov = [obs_pos[0] - s.x, obs_pos[1] - s.z]
        if obs_vel is not None:
            innov += [obs_vel[0] - s.vx, obs_vel[1] - s.vz]
        self.last_innovation = list(innov) + [0.0] * (4 - len(innov))

        sigmas = [math.sqrt(self.r_pos + self.p[0]),
                  math.sqrt(self.r_pos + self.p[1]),
                  math.sqrt(self.r_vel + self.p[2]),
                  math.sqrt(self.r_vel + self.p[3])]
        gated = all(abs(innov[j]) <= self.gate_sigma * sigmas[j]
                    for j in range(len(innov)))
        if not gated:
            self.glitch_rejected = True
            return KalmanState(s.x, s.z, s.vx, s.vz)
        self.glitch_rejected = False

        # Standard diagonal Kalman gain for position (and velocity if seen).
        n_obs = 2 if obs_vel is None else 4
        for j in range(n_obs):
            p_j = self.p[j]
            r_j = self.r_pos if j < 2 else self.r_vel
            k_j = p_j / (p_j + r_j)
            if j < 2:
                setattr(s, ("x", "z")[j], getattr(s, ("x", "z")[j]) + k_j * innov[j])
                self.p[j] = (1.0 - k_j) * p_j
            else:
                setattr(s, ("vx", "vz")[j - 2],
                        getattr(s, ("vx", "vz")[j - 2]) + k_j * innov[j])
                self.p[j] = (1.0 - k_j) * p_j
        return KalmanState(s.x, s.z, s.vx, s.vz)

    def step(self, obs_pos: tuple[float, float],
             obs_vel: tuple[float, float] | None = None,
             u: tuple[float, float] = (0.0, 0.0),
             dt: float = 0.1) -> dict:
        """One predict + gated update; returns the fused state and gate info."""
        self.predict(u=u, dt=dt)
        state = self.update(obs_pos, obs_vel)
        return {
            "x": _round(state.x, 6), "z": _round(state.z, 6),
            "vx": _round(state.vx, 6), "vz": _round(state.vz, 6),
            "glitch_rejected": self.glitch_rejected,
            "innovation": [_round(v, 6) for v in self.last_innovation[:4]],
        }


# ---------------------------------------------------------------------------
# Module 4 — OMNIWORLD_MODEL_REGISTRY + NAS probe + safetensors header parser
# ---------------------------------------------------------------------------

# The 14 SenseWorld + Physics/Control + Avatar models the OmniWorld stack may borrow
# from.  Directory names on the NAS follow the org--repo convention.
OMNIWORLD_MODEL_REGISTRY: list[dict[str, Any]] = [
    {
        "model_id": "facebook/vjepa2-vitl-fpc64-256",
        "nas_dirname": "facebook--vjepa2-vitl-fpc64-256",
        "modality": "video",
        "omniworld_layer": "SenseWorld-Perception",
        "transplant_strategy": "frozen_backbone_projector",
        "trainable_bridge_params_m": "1-5M",
        "replaces_massive_training": "video understanding pretraining",
        "role": "freeze-frame video feature extractor for dynamic scene state",
    },
    {
        "model_id": "facebook/vjepa2-vitg-fpc64-256",
        "nas_dirname": "facebook--vjepa2-vitg-fpc64-256",
        "modality": "video",
        "omniworld_layer": "SenseWorld-Perception",
        "transplant_strategy": "frozen_backbone_projector",
        "trainable_bridge_params_m": "1-5M",
        "replaces_massive_training": "giant video pretraining",
        "role": "high-capacity scene dynamics prior (distill down when needed)",
    },
    {
        "model_id": "nvidia/GR00T-N1.5-3B",
        "nas_dirname": "nvidia--GR00T-N1.5-3B",
        "modality": "vision-language-action",
        "omniworld_layer": "PhysicsKernel",
        "transplant_strategy": "moe_or_lora_distill",
        "trainable_bridge_params_m": "1-5M",
        "replaces_massive_training": "robot foundation model training",
        "role": "control priors / action head distillation source",
    },
    {
        "model_id": "nvidia/Cosmos-Reason1-7B",
        "nas_dirname": "nvidia--Cosmos-Reason1-7B",
        "modality": "video-language",
        "omniworld_layer": "SymWorld-Reason",
        "transplant_strategy": "moe_or_lora_distill",
        "trainable_bridge_params_m": "1-5M",
        "replaces_massive_training": "physical-reasoning VLM training",
        "role": "physical commonsense reasoning over world state",
    },
    {
        "model_id": "newton-physics/newton",
        "nas_dirname": "newton-physics--newton",
        "modality": "physics-solver",
        "omniworld_layer": "PhysicsKernel",
        "transplant_strategy": "direct_code_engine",
        "trainable_bridge_params_m": "0",
        "replaces_massive_training": "nothing — it IS the solver",
        "role": "differentiable physics reference for the code kernels",
    },
    {
        "model_id": "depth-anything/Depth-Anything-V2-Small-hf",
        "nas_dirname": "depth-anything--Depth-Anything-V2-Small-hf",
        "modality": "image",
        "omniworld_layer": "SenseWorld-Render",
        "transplant_strategy": "frozen_backbone_projector",
        "trainable_bridge_params_m": "1-5M",
        "replaces_massive_training": "monocular depth pretraining",
        "role": "metric-depth refiner for the G-buffer depth channel",
    },
    {
        "model_id": "facebook/sam2.1-hiera-small",
        "nas_dirname": "facebook--sam2.1-hiera-small",
        "modality": "image-video",
        "omniworld_layer": "SenseWorld-Perception",
        "transplant_strategy": "frozen_backbone_projector",
        "trainable_bridge_params_m": "1-5M",
        "replaces_massive_training": "segmentation pretraining",
        "role": "object mask / identity tracking over scene objects",
    },
    {
        "model_id": "facebook/encodec_24khz",
        "nas_dirname": "facebook--encodec_24khz",
        "modality": "audio",
        "omniworld_layer": "SenseWorld-Render",
        "transplant_strategy": "gbuffer_conditioned_shader",
        "trainable_bridge_params_m": "1-5M",
        "replaces_massive_training": "neural audio codec training",
        "role": "neural foley codec: codes the deterministic acoustics",
    },
    {
        "model_id": "MIT/ast-finetuned-audioset-10-10-0.4593",
        "nas_dirname": "MIT--ast-finetuned-audioset-10-10-0.4593",
        "modality": "audio",
        "omniworld_layer": "SenseWorld-Perception",
        "transplant_strategy": "frozen_backbone_projector",
        "trainable_bridge_params_m": "1-5M",
        "replaces_massive_training": "audio tagging pretraining",
        "role": "audio event classification for impact/material ID",
    },
    {
        "model_id": "laion/larger_clap_general",
        "nas_dirname": "laion--larger_clap_general",
        "modality": "audio-text",
        "omniworld_layer": "SenseWorld-Render",
        "transplant_strategy": "gbuffer_conditioned_shader",
        "trainable_bridge_params_m": "1-5M",
        "replaces_massive_training": "audio-language contrastive training",
        "role": "text-conditioned foley retrieval / generation",
    },
    {
        "model_id": "facebook/dinov2-large",
        "nas_dirname": "facebook--dinov2-large",
        "modality": "image",
        "omniworld_layer": "SenseWorld-Perception",
        "transplant_strategy": "frozen_backbone_projector",
        "trainable_bridge_params_m": "1-5M",
        "replaces_massive_training": "self-supervised vision pretraining",
        "role": "semantic texture/feature backbone for scene graphs",
    },
    {
        "model_id": "lllyasviel/sd-controlnet-depth",
        "nas_dirname": "lllyasviel--sd-controlnet-depth",
        "modality": "image",
        "omniworld_layer": "SenseWorld-Render",
        "transplant_strategy": "gbuffer_conditioned_shader",
        "trainable_bridge_params_m": "1-5M",
        "replaces_massive_training": "diffusion control training",
        "role": "G-buffer (depth/normal) conditioned neural shader",
    },
    {
        "model_id": "facebook/vggt-1b",
        "nas_dirname": "facebook--vggt-1b",
        "modality": "multi-view-3d",
        "omniworld_layer": "SenseWorld-Render",
        "transplant_strategy": "frozen_backbone_projector",
        "trainable_bridge_params_m": "1-5M",
        "replaces_massive_training": "3D reconstruction pretraining",
        "role": "feed-forward 3D geometry prior tying renders to reality",
    },
    {
        "model_id": "inclusionAI/Realtime-Venus",
        "nas_dirname": "inclusionAI--Realtime-Venus",
        "modality": "duplex-audio-video",
        "omniworld_layer": "SenseWorld-Avatar",
        "transplant_strategy": "frozen_backbone_projector",
        "trainable_bridge_params_m": "2-8M",
        "replaces_massive_training": "full-duplex voice+video avatar pretraining",
        "role": "proactive 2-way voice + streaming video avatar with async harness delegation (Apache 2.0)",
    },
    # --- UI/OS-World layer ---
    {
        "model_id": "microsoft/OmniParser-v2.0",
        "nas_dirname": "microsoft--OmniParser-v2.0",
        "modality": "ui-vision",
        "omniworld_layer": "UI-OS-World",
        "transplant_strategy": "frozen_backbone_projector",
        "trainable_bridge_params_m": "1-3M",
        "replaces_massive_training": "GUI element detection/captioning",
        "role": "structured UI icon/bbox grounding for ui_os_world.py",
    },
    {
        "model_id": "showlab/ShowUI-2B",
        "nas_dirname": "showlab--ShowUI-2B",
        "modality": "ui-vlm",
        "omniworld_layer": "UI-OS-World",
        "transplant_strategy": "frozen_backbone_projector",
        "trainable_bridge_params_m": "1-3M",
        "replaces_massive_training": "lightweight GUI visual grounding",
        "role": "fast 2B UI action grounding",
    },
    {
        "model_id": "tencent/UI-Mate-27B",
        "nas_dirname": "tencent--UI-Mate-27B",
        "modality": "ui-vlm",
        "omniworld_layer": "UI-OS-World",
        "transplant_strategy": "qwen4_288e_moe_specialist_graft",
        "trainable_bridge_params_m": "4-8M",
        "replaces_massive_training": "multi-OS desktop/web UI agency",
        "role": "source weights for Qwen4-35B-A3B 288E ui_ux_flow specialist slots 6..10",
    },
    # --- SenseWorld-3DAssets layer ---
    {
        "model_id": "tencent/Hunyuan3D-2mini",
        "nas_dirname": "tencent--Hunyuan3D-2mini",
        "modality": "image-to-3d",
        "omniworld_layer": "SenseWorld-3DAssets",
        "transplant_strategy": "frozen_generator_tool",
        "trainable_bridge_params_m": "0M",
        "replaces_massive_training": "3D mesh + PBR texture generation",
        "role": "on-demand watertight USD/GLB cars, props, buildings, pets, characters",
    },
    {
        "model_id": "microsoft/TRELLIS-image-large",
        "nas_dirname": "microsoft--TRELLIS-image-large",
        "modality": "image-to-3dgs",
        "omniworld_layer": "SenseWorld-3DAssets",
        "transplant_strategy": "frozen_generator_tool",
        "trainable_bridge_params_m": "0M",
        "replaces_massive_training": "native 3D Gaussian Splat + mesh synthesis",
        "role": "native 3DGS + mesh asset generator feeding gsplat_usd_renderer.py",
    },
    # --- SenseWorld-Avatar (auto-rigging) layer ---
    {
        "model_id": "VAST-AI/UniRig",
        "nas_dirname": "VAST-AI--UniRig",
        "modality": "3d-auto-rigging",
        "omniworld_layer": "SenseWorld-Avatar",
        "transplant_strategy": "frozen_generator_tool",
        "trainable_bridge_params_m": "0M",
        "replaces_massive_training": "skeleton & skinning prediction",
        "role": "universal auto-rigging for characters, pets, and articulated props feeding avatar_rig_solver.py",
    },
]


def inspect_safetensors_dir(model_dir: Path) -> dict:
    """Read every ``*.safetensors`` header in ``model_dir`` with pure stdlib.

    The safetensors format is a little-endian u64 header length followed by a
    JSON header mapping tensor names to ``{dtype, shape, data_offsets}``.
    We parse it byte-exactly — no torch import, no tensor materialization —
    and also read ``config.json`` when present.  Returns ``tensor_count``,
    ``param_count``, ``dtypes``, ``config`` and per-file details.
    """
    model_dir = assert_safe_path(model_dir)
    result: dict[str, Any] = {
        "present": model_dir.is_dir(),
        "safetensors_files": [],
        "tensor_count": 0,
        "param_count": 0,
        "dtypes": {},
        "config": {},
        "error": None,
    }
    if not result["present"]:
        return result
    try:
        for st_path in sorted(model_dir.glob("*.safetensors")):
            with st_path.open("rb") as fh:
                (header_len,) = struct.unpack("<Q", fh.read(8))
                if header_len > 64 * 1024 * 1024:
                    raise ValueError(f"implausible safetensors header {header_len}")
                header = json.loads(fh.read(header_len))
            tensors = {k: v for k, v in header.items() if k != "__metadata__"}
            n_params = 0
            for meta in tensors.values():
                shape = meta.get("shape", [])
                count = 1
                for dim in shape:
                    count *= int(dim)
                n_params += count
                dt = meta.get("dtype", "UNKNOWN")
                result["dtypes"][dt] = result["dtypes"].get(dt, 0) + count
            result["tensor_count"] += len(tensors)
            result["param_count"] += n_params
            result["safetensors_files"].append({
                "file": st_path.name,
                "tensors": len(tensors),
                "params": n_params,
                "bytes": st_path.stat().st_size,
            })
        # Fallback for legacy checkpoints: report weight-file sizes (bytes)
        # so the catalog still records a disk/param signal without torch.
        result["legacy_weight_files"] = []
        for pat in ("pytorch_model.bin", "model.bin", "*.pt", "*.pth",
                    "*.ckpt", "*.msgpack"):
            for legacy in sorted(model_dir.glob(pat)):
                result["legacy_weight_files"].append({
                    "file": legacy.name, "bytes": legacy.stat().st_size})
        cfg_path = model_dir / "config.json"
        if cfg_path.is_file():
            cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
            result["config"] = {
                "hidden_size": cfg.get("hidden_size") or cfg.get("embed_dim")
                             or cfg.get("d_model") or cfg.get("n_embd"),
                "model_type": cfg.get("model_type"),
                "architectures": cfg.get("architectures"),
            }
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        result["error"] = f"{type(exc).__name__}: {exc}"
    return result


def _dir_disk_gb(path: Path) -> float:
    """Total size of a directory tree in GiB (read-only stat walk)."""
    total = 0
    for root, _dirs, files in os.walk(path):
        for name in files:
            try:
                total += os.stat(os.path.join(root, name)).st_size
            except OSError:
                continue
    return total / (1024.0 ** 3)


def catalog_nas_omniworld_models(
        nas_dir: Path = NAS_HF_DIR,
        telemetry_dir: Path = DEFAULT_TELEMETRY_DIR,
        mirror_to_nas: bool = False) -> dict:
    """Probe the NAS for the 14 registry models and emit the catalog.

    Read-only by policy: the NAS probe only stats.  The JSON + Markdown
    catalog is written to ``telemetry_dir``; a mirror may be written to
    ``nas_dir`` itself (never inside a model dir) when ``mirror_to_nas``.
    Returns the catalog dict (schema ``axon.omniworld.sense_phys_catalog/1``).
    """
    nas_dir = assert_safe_path(nas_dir)
    telemetry_dir = assert_safe_path(telemetry_dir)
    if mirror_to_nas:
        nas_dir = assert_safe_dir(nas_dir)

    entries: list[dict[str, Any]] = []
    for spec in OMNIWORLD_MODEL_REGISTRY:
        model_dir = nas_dir / spec["nas_dirname"]
        probe = inspect_safetensors_dir(model_dir)
        disk_gb = _dir_disk_gb(model_dir) if probe["present"] else 0.0
        param_m = probe["param_count"] / 1e6 if probe["param_count"] else None
        legacy_bytes = sum(f["bytes"] for f in probe.get("legacy_weight_files", []))
        # Rough estimate for legacy checkpoints: fp32 weights -> bytes / 4.
        est_param_m = (legacy_bytes / 4.0 / 1e6) if (legacy_bytes and param_m is None) else None
        entries.append({
            "model_id": spec["model_id"],
            "nas_dirname": spec["nas_dirname"],
            "present_on_nas": probe["present"],
            "disk_gb": _round(disk_gb, 3),
            "param_count_m": _round(param_m, 2) if param_m is not None
                             else (_round(est_param_m, 2) if est_param_m else None),
            "param_count_source": ("safetensors" if param_m is not None
                                   else ("legacy_bin_estimate" if est_param_m else None)),
            "legacy_weight_files": probe.get("legacy_weight_files", []),
            "tensor_count": probe["tensor_count"],
            "dtypes": probe["dtypes"],
            "hidden_size": probe["config"].get("hidden_size"),
            "model_type": probe["config"].get("model_type"),
            "architectures": probe["config"].get("architectures"),
            "modality": spec["modality"],
            "omniworld_layer": spec["omniworld_layer"],
            "transplant_strategy": spec["transplant_strategy"],
            "trainable_bridge_params_m": spec["trainable_bridge_params_m"],
            "replaces_massive_training": spec["replaces_massive_training"],
            "role": spec["role"],
            "probe_error": probe["error"],
        })

    present = sum(1 for e in entries if e["present_on_nas"])
    catalog: dict[str, Any] = {
        "schema": SCHEMA,
        "generated_by": "tools/omniworld/senseworld_engine.py",
        "nas_dir": str(nas_dir),
        "models_present": present,
        "models_total": len(entries),
        "total_param_count_m": _round(
            sum(e["param_count_m"] or 0.0 for e in entries), 2),
        "param_count_note": ("legacy_bin_estimate = weight-file bytes / 4 "
                             "(fp32 assumption) when no .safetensors header "
                             "exists"),
        "models": entries,
    }

    _atomic_write_json(telemetry_dir / CATALOG_JSON_FILENAME, catalog)
    md_text = render_catalog_markdown(catalog)
    _atomic_write_text(telemetry_dir / CATALOG_MD_FILENAME, md_text)
    catalog["catalog_md_sha256"] = _sha256_text(md_text)
    if mirror_to_nas:
        _atomic_write_json(nas_dir / CATALOG_JSON_FILENAME, catalog)
        _atomic_write_text(nas_dir / CATALOG_MD_FILENAME, md_text)
    return catalog


def render_catalog_markdown(catalog: dict) -> str:
    """Human-readable Markdown companion to the catalog JSON."""
    lines = [
        "# OmniWorld SenseWorld + Physics Capability / Transplant Catalog",
        "",
        f"- schema: `{catalog['schema']}`",
        f"- generated by: `{catalog['generated_by']}`",
        f"- NAS dir probed: `{catalog['nas_dir']}` (read-only)",
        f"- models present: {catalog['models_present']} / {catalog['models_total']}",
        f"- total discovered parameters: {catalog['total_param_count_m']} M",
        "",
        "| model | present | disk GB | params M | layer | transplant | bridge | replaces |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for e in catalog["models"]:
        lines.append(
            f"| `{e['model_id']}` | {'yes' if e['present_on_nas'] else 'no'} "
            f"| {e['disk_gb']} | {e['param_count_m'] if e['param_count_m'] is not None else '-'} "
            f"| {e['omniworld_layer']} | {e['transplant_strategy']} "
            f"| {e['trainable_bridge_params_m']} "
            f"| {e['replaces_massive_training']} |")
    lines += [
        "",
        "## Design philosophy",
        "",
        "Deterministic code owns 3D geometry, Z-buffer occlusion, optical flow,",
        "binaural 3D spatial audio (ITD/ILD/Doppler/RIR), Mel-DSP/GCC-PHAT and",
        "physics-gated Kalman fusion (`WrongAcc == 0`).  The open-weight models",
        "above plug in only as refiners behind frozen-backbone linear/MLP",
        "bridges (~1-5M trainable) — never as owners of geometry, acoustics or",
        "invariants.  See `tools/omniworld/senseworld_engine.py`.",
        "",
    ]
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# End-to-end closed-loop demo: Physics -> 3D G-buffer + 3D Audio -> Perception
# ---------------------------------------------------------------------------

def run_demo(steps: int = 4) -> dict[str, Any]:
    """Run a deterministic closed-loop SenseWorld + PhysicsSanityKalman demo."""
    cam = CameraSpec(width=64, height=48, fx=60.0, fy=60.0, cx=32.0, cy=24.0, pos=(0.0, 0.0, 0.0))
    kf = PhysicsSanityKalman(KalmanState(x=0.8, z=4.0, vx=0.5, vz=-0.2), gate_sigma=3.0)
    dt = 0.1
    rng = LcgRng(DEMO_SEED)

    gbuf_checks: list[dict[str, Any]] = []
    kalman_trace: list[dict[str, Any]] = []
    for step in range(max(1, steps)):
        t = step * dt
        near = SceneObject(
            obj_id=1, name="hopper_ball",
            pos=(0.8 + 0.5 * t, 0.0, 4.0 - 0.2 * t),
            vel=(0.5, 0.0, -0.2),
            radius=0.5, material="metal", albedo=(0.9, 0.2, 0.2),
        )
        far = SceneObject(
            obj_id=2, name="wall_target",
            pos=(0.8 + 0.5 * t, 0.0, 7.0),
            vel=(0.0, 0.0, 0.0),
            radius=1.4, material="wood", albedo=(0.2, 0.5, 0.9),
        )
        gbuf = render_gbuffer([near, far], cam)
        inv = verify_gbuffer_invariants([near, far], cam, gbuf)
        gbuf_checks.append(inv)
        # Inject a 50m sensor teleport glitch on step 2 to prove the sanity gate.
        if step == 2:
            obs = (near.pos[0] + 50.0, near.pos[2] - 40.0)
        else:
            obs = (near.pos[0] + rng.gaussian(0.0, 0.02), near.pos[2] + rng.gaussian(0.0, 0.02))
        kalman_trace.append(kf.step(obs_pos=obs, dt=dt))

    impact = physics_impact(mass_kg=1.5, speed_mps=4.0, contact_time_s=0.004)
    mono = synthesize_modal_impact(impact.impulse_n_s, material="metal", sample_rate=16000, duration_s=0.06)
    left, right = spatialize_3d_stereo(
        mono, src_pos=(2.0, 0.0, 3.0), src_vel=(-3.0, 0.0, -5.0),
        listener_pos=(0.0, 0.0, 0.0), sample_rate=16000, room_rt60=0.20,
    )
    mel_l = mel_filterbank_energy(left[:512], sample_rate=16000, n_mels=16)
    doa = gcc_phat_azimuth(left[:1024], right[:1024], sample_rate=16000)

    wrong_acc = sum(int(c.get("wrong_acc", 0)) for c in gbuf_checks)
    glitch_caught = any(row["glitch_rejected"] for row in kalman_trace)
    return {
        "schema": "axon.omniworld.senseworld_demo/1",
        "steps": len(gbuf_checks),
        "gbuffer_all_pass": all(c.get("pass") for c in gbuf_checks),
        "wrong_acc": wrong_acc,
        "impact": impact.as_dict(),
        "audio_samples": len(left),
        "mel_bins": len(mel_l),
        "gcc_phat_doa": doa,
        "kalman_glitch_rejected": glitch_caught,
        "kalman_final_state": kalman_trace[-1],
    }


# ---------------------------------------------------------------------------
# Hermetic unit tests (--self-test)
# ---------------------------------------------------------------------------

class _SelfTest(unittest.TestCase):
    def test_1_safety_guards(self) -> None:
        for bad in (
            "/tmp/gpu1_out",
            "/tmp/cere-t4/dump",
            "/tmp/host:18307/x",
            "/tmp/host:18308/x",
            "/var/lib/axon-forge/telemetry/axon_tools_perf_baseline.json",
            "/var/lib/axon-forge/telemetry/trainbench_baseline.json",
            "/var/lib/axon-forge/telemetry/trainbench_track_b_baseline.json",
        ):
            with self.assertRaises(ValueError):
                assert_safe_path(bad)
        self.assertEqual(assert_safe_path("/tmp/ok_sense_dir"), Path("/tmp/ok_sense_dir"))

    def test_2_3d_zbuffer_occlusion_and_optical_flow(self) -> None:
        cam = CameraSpec(width=64, height=48, fx=60.0, fy=60.0, cx=32.0, cy=24.0)
        near = SceneObject(obj_id=1, name="near", pos=(0.0, 0.0, 3.0), vel=(2.0, 0.0, 0.0), radius=0.6)
        far = SceneObject(obj_id=2, name="far", pos=(0.0, 0.0, 6.0), vel=(0.0, 0.0, 0.0), radius=1.5)
        gbuf = render_gbuffer([far, near], cam)
        inv = verify_gbuffer_invariants([far, near], cam, gbuf)
        self.assertTrue(inv["pass"], f"gbuffer invariants failed: {inv}")
        self.assertEqual(inv["wrong_acc"], 0)
        # Center pixel must belong to closer object (obj_id == 1) and have positive +u flow.
        self.assertEqual(gbuf["object_id"][24][32], 1)
        self.assertGreater(gbuf["optical_flow"][24][32][0], 0.0)

    def test_3_spatial_audio_itd_ild_doppler_and_gcc_phat(self) -> None:
        mono = synthesize_modal_impact(impulse_n=12.0, material="metal", sample_rate=16000, duration_s=0.06)
        self.assertGreater(max(abs(v) for v in mono), 0.0)
        # Source to the RIGHT (+x): right ear louder (ILD) and GCC-PHAT azimuth > 0.
        l_r, r_r = spatialize_3d_stereo(
            mono, src_pos=(3.0, 0.0, 2.0), src_vel=(0.0, 0.0, 0.0),
            sample_rate=16000, room_rt60=0.0,
        )
        e_l = sum(v * v for v in l_r)
        e_r = sum(v * v for v in r_r)
        self.assertGreater(e_r, e_l)
        doa_right = gcc_phat_azimuth(l_r, r_r, sample_rate=16000)
        self.assertGreater(doa_right["azimuth_rad"], 0.0)
        # Source to the LEFT (-x): left ear louder and GCC-PHAT azimuth < 0.
        l_l, r_l = spatialize_3d_stereo(
            mono, src_pos=(-3.0, 0.0, 2.0), src_vel=(0.0, 0.0, 0.0),
            sample_rate=16000, room_rt60=0.0,
        )
        doa_left = gcc_phat_azimuth(l_l, r_l, sample_rate=16000)
        self.assertLess(doa_left["azimuth_rad"], 0.0)
        # Source at (0,0,5), listener at (0,0,0): src_vel=(0,0,-20) moves toward listener (approaching -> ratio > 1.0);
        # src_vel=(0,0,+20) moves away from listener (receding -> ratio < 1.0).
        self.assertGreater(_doppler_ratio((0.0, 0.0, -20.0), (0.0, 0.0, 0.0), (0.0, 0.0, 5.0), 343.0), 1.0)
        self.assertLess(_doppler_ratio((0.0, 0.0, 20.0), (0.0, 0.0, 0.0), (0.0, 0.0, 5.0), 343.0), 1.0)
        mels = mel_filterbank_energy(l_r[:512], sample_rate=16000, n_mels=16)
        self.assertEqual(len(mels), 16)
        self.assertTrue(all(math.isfinite(x) for x in mels))

    def test_4_kalman_physics_sanity_gate_rejects_teleport(self) -> None:
        kf = PhysicsSanityKalman(KalmanState(x=1.0, z=5.0, vx=1.0, vz=0.0), gate_sigma=3.0)
        ok_step = kf.step(obs_pos=(1.11, 5.01), dt=0.1)
        self.assertFalse(ok_step["glitch_rejected"])
        # Inject impossible 50m sensor teleport glitch -> must reject and preserve physics prediction.
        before_x = kf.state.x
        bad_step = kf.step(obs_pos=(before_x + 50.0, 5.0), dt=0.1)
        self.assertTrue(bad_step["glitch_rejected"])
        self.assertLess(abs(bad_step["x"] - (before_x + kf.state.vx * 0.1)), 1e-3)

    def test_5_safetensors_header_and_hermetic_catalog(self) -> None:
        import tempfile
        with tempfile.TemporaryDirectory() as td:
            nas = Path(td) / "nas"
            telem = Path(td) / "telemetry"
            mdir = nas / "facebook--vjepa2-vitl-fpc64-256"
            mdir.mkdir(parents=True)
            header = {
                "__metadata__": {"format": "pt"},
                "w1": {"dtype": "F32", "shape": [16, 32], "data_offsets": [0, 2048]},
                "b1": {"dtype": "BF16", "shape": [16], "data_offsets": [2048, 2080]},
            }
            hb = json.dumps(header).encode("utf-8")
            (mdir / "model.safetensors").write_bytes(struct.pack("<Q", len(hb)) + hb + b"\x00" * 2080)
            (mdir / "config.json").write_text(
                json.dumps({"hidden_size": 1024, "model_type": "vjepa2"}), encoding="utf-8"
            )
            probe = inspect_safetensors_dir(mdir)
            self.assertEqual(probe["param_count"], 528)
            cat = catalog_nas_omniworld_models(nas_dir=nas, telemetry_dir=telem, mirror_to_nas=False)
            self.assertEqual(cat["schema"], SCHEMA)
            self.assertEqual(cat["models_present"], 1)
            self.assertTrue((telem / CATALOG_JSON_FILENAME).is_file())
            self.assertTrue((telem / CATALOG_MD_FILENAME).is_file())
            vj = next(m for m in cat["models"] if m["model_id"] == "facebook/vjepa2-vitl-fpc64-256")
            self.assertEqual(vj["tensor_count"], 2)
            self.assertEqual(vj["hidden_size"], 1024)
            self.assertEqual(vj["param_count_source"], "safetensors")

    def test_6_closed_loop_demo_passes(self) -> None:
        res = run_demo(steps=4)
        self.assertTrue(res["gbuffer_all_pass"])
        self.assertEqual(res["wrong_acc"], 0)
        self.assertTrue(res["kalman_glitch_rejected"])

    def test_7_radix2_fft_matches_naive_dft(self) -> None:
        # 64-point mixed signal (DC + slow tone + tone near Nyquist + noise-ish
        # harmonics): forward FFT must match a direct O(N^2) DFT to < 1e-9,
        # and the unnormalized inverse must round-trip X * N exactly.
        n = 64
        sig = [0.5 + 1.2 * math.cos(2.0 * math.pi * 3 * t / n)
               + 0.4 * math.sin(2.0 * math.pi * 30 * t / n + 0.7)
               for t in range(n)]
        buf = [complex(v, 0.0) for v in sig]
        got = _radix2_fft(buf)
        for m in range(n):
            want = 0.0 + 0.0j
            for i in range(n):
                want += buf[i] * cmath.exp(-2.0j * math.pi * i * m / n)
            self.assertLess(abs(got[m] - want), 1e-9)
        rt = _radix2_fft(got, inverse=True)
        for m in range(n):
            self.assertLess(abs(rt[m] - n * buf[m]), 1e-8)
        # Non-power-of-2 / empty buffers are refused.
        with self.assertRaises(ValueError):
            _radix2_fft([1j, 2j, 3j])
        with self.assertRaises(ValueError):
            _radix2_fft([])


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Cere OmniWorld Neuro-Symbolic SenseWorld Engine & NAS Cataloger")
    ap.add_argument("--self-test", action="store_true", help="Run hermetic unittest suite")
    ap.add_argument("--demo", action="store_true", help="Run closed-loop 3D+Audio+Kalman demo")
    ap.add_argument("--steps", type=int, default=4, help="Demo steps")
    ap.add_argument("--catalog", action="store_true", help="Scan NAS and emit capability/transplant catalog")
    ap.add_argument("--nas-dir", type=Path, default=NAS_HF_DIR)
    ap.add_argument("--telemetry-dir", type=Path, default=DEFAULT_TELEMETRY_DIR)
    ap.add_argument("--mirror-to-nas", action="store_true")
    args = ap.parse_args(argv)

    if args.self_test:
        suite = unittest.defaultTestLoader.loadTestsFromTestCase(_SelfTest)
        res = unittest.TextTestRunner(verbosity=2).run(suite)
        return 0 if res.wasSuccessful() else 1
    if args.demo:
        print(json.dumps(run_demo(steps=args.steps), indent=2))
        return 0
    if args.catalog:
        cat = catalog_nas_omniworld_models(
            nas_dir=args.nas_dir,
            telemetry_dir=args.telemetry_dir,
            mirror_to_nas=args.mirror_to_nas,
        )
        print(render_catalog_markdown(cat))
        return 0
    ap.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
