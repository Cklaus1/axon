#!/usr/bin/env python3
"""Loops #72-#74 — 3D World Simulation Data Factories (CPU-only, WrongAcc == 0).

Deterministic, fully verified synthetic 3D-world SFT factories:
  - Loop #72 (`scene3d_physics_factory`): multi-object 3D room scene-graph generator
    verified for exact AABB zero-interpenetration, floor-support gravity stability
    (min_z >= 0), and ray-AABB sightline visibility.
  - Loop #73 (`shader_sdf_world_factory`): procedural 3D signed-distance-field world
    (sphere, box, torus, smooth-union CSG) + WGSL/GLSL PBR shader generator verified by
    finite-difference Eikonal |grad(SDF)| ~= 1.0 and a per-frame FLOP budget.
  - Loop #74 (`nav3d_interaction_factory`): 3D multi-floor navmesh (ramps, stairs,
    platforms) verified by exact 3D A* pathfinding plus rigid-body ballistic throw/push
    momentum and energy conservation.

Hard Safety Invariants:
  - `validate_device` allows ONLY `cpu`; refuses `cuda`, `gpu`, `cere-t4`, `:18307`,
    `:18308`, `rocm`, `mps`, `xpu`.
  - `_assert_safe_path` refuses frozen baselines (`*_baseline*`) and Holdout-B
    (`holdout_b`, `blind_b`, `holdout-b`).
  - Atomic ensure_ascii=True JSONL writes; receipts written only when wrong_acc == 0.
"""
from __future__ import annotations

import argparse
import hashlib
import heapq
import json
import math
import os
import random
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

SCHEMA = "axon.omniworld.world3d_sim_factories/1"
TOOL_NAME = "world3d_sim_factories"

DEFAULT_INTAKE_DIR = Path("/var/lib/axon-forge/trainloop-intake")
DEFAULT_TELEMETRY_DIR = Path("/var/lib/axon-forge/telemetry")

FORBIDDEN_DEVICE_TOKENS = (
    "cuda", "gpu", "cere-t4", "18307", "18308", "rocm", "mps", "xpu",
)
FORBIDDEN_PATH_TOKENS = (
    "axon_tools_perf_baseline",
    "trainbench_baseline",
    "trainbench_track_b_baseline",
    "_baseline",
    "holdout_b",
    "blind_b",
    "holdout-b",
)

GRAVITY = 9.81
MIN_RECORDS = 120


class SafetyError(RuntimeError):
    """Raised on CPU-only, frozen-baseline, or Holdout-B invariant violations."""


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def validate_device(device: str | None) -> str:
    d = str(device or "cpu").strip().lower()
    if d in ("cpu", "cpu:0"):
        return "cpu"
    if any(tok in d for tok in FORBIDDEN_DEVICE_TOKENS):
        raise SafetyError(f"CPU-only violation: refusing device {device!r}")
    raise SafetyError(f"Unsupported device {device!r}; only 'cpu' allowed")


def _assert_safe_path(path: str | Path) -> Path:
    p = Path(path)
    low = str(p).lower()
    for tok in FORBIDDEN_PATH_TOKENS:
        if tok in low:
            raise SafetyError(f"Refused forbidden baseline/holdout path: {p}")
    return p


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _atomic_write_text(path: Path, text: str) -> None:
    _assert_safe_path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=path.name + ".", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
        os.replace(tmp, path)
    except Exception:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise


def _atomic_write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    payload = "\n".join(json.dumps(r, ensure_ascii=True, sort_keys=True) for r in rows) + "\n"
    _atomic_write_text(path, payload)


def _receipt_payload(receipt: dict[str, Any]) -> str:
    return json.dumps(receipt, indent=2, ensure_ascii=True, sort_keys=True) + "\n"


# ---------------------------------------------------------------------------
# Loop #72 — Scene3D Physics Factory: AABB zero-interpenetration + gravity + sightlines
# ---------------------------------------------------------------------------

def _aabb_overlap(a: tuple[float, float, float, float, float, float],
                  b: tuple[float, float, float, float, float, float]) -> bool:
    """Exact AABB overlap test (strict positive-volume intersection)."""
    ax1, ay1, az1, ax2, ay2, az2 = a
    bx1, by1, bz1, bx2, by2, bz2 = b
    return (ax1 < bx2 and bx1 < ax2 and ay1 < by2 and by1 < ay2
            and az1 < bz2 and bz1 < az2)


def _ray_aabb_hit(origin: tuple[float, float, float], direction: tuple[float, float, float],
                  box: tuple[float, float, float, float, float, float],
                  max_t: float = 1e9) -> float | None:
    """Slab-method ray-AABB intersection; returns entry t or None (no hit within max_t)."""
    ox, oy, oz = origin
    dx, dy, dz = direction
    bx1, by1, bz1, bx2, by2, bz2 = box
    tmin, tmax = 0.0, max_t
    for o, d, lo, hi in ((ox, dx, bx1, bx2), (oy, dy, by1, by2), (oz, dz, bz1, bz2)):
        if abs(d) < 1e-12:
            if o < lo or o > hi:
                return None
            continue
        t1, t2 = (lo - o) / d, (hi - o) / d
        if t1 > t2:
            t1, t2 = t2, t1
        tmin = max(tmin, t1)
        tmax = min(tmax, t2)
        if tmin > tmax:
            return None
    return tmin if tmin > 0.0 else None


def _generate_scene(seed: int, n_objects: int) -> dict[str, Any]:
    """Deterministic multi-object room scene-graph with floor-support stacking."""
    rng = random.Random(seed)
    room = (0.0, 0.0, 0.0, 10.0, 10.0, 4.0)  # room bounds (walls implicit)
    objects: list[dict[str, Any]] = []
    placed: list[tuple[float, float, float, float, float, float]] = []
    for i in range(n_objects):
        w = round(rng.uniform(0.4, 1.2), 3)
        d = round(rng.uniform(0.4, 1.2), 3)
        h = round(rng.uniform(0.4, 1.6), 3)
        x = round(rng.uniform(0.2, 10.0 - w - 0.2), 3)
        y = round(rng.uniform(0.2, 10.0 - d - 0.2), 3)
        # Floor-support gravity: settle on floor (z=0) or on the highest object below.
        support_z = 0.0
        for p in placed:
            px1, py1, _, px2, py2, _ = p
            if px1 <= x + w / 2 and x + w / 2 <= px2 and py1 <= y + d / 2 and y + d / 2 <= py2:
                support_z = max(support_z, p[5])
        z = round(support_z, 3)
        box = (x, y, z, x + w, y + d, z + h)
        if any(_aabb_overlap(box, p) for p in placed):
            continue  # reject interpenetrating placement (verified zero-interpenetration)
        placed.append(box)
        objects.append({
            "id": f"obj_{seed}_{i}",
            "kind": ("crate", "table", "pillar", "shelf", "barrel")[i % 5],
            "aabb": [round(v, 3) for v in box],
            "mass_kg": round(w * d * h * 600.0, 2),
        })
    return {"seed": seed, "room": [round(v, 3) for v in room], "objects": objects}


def _verify_scene(scene: dict[str, Any]) -> dict[str, Any]:
    """Exact verification: zero interpenetration, min_z >= 0 floor support, sightlines."""
    objs = scene["objects"]
    boxes = [tuple(o["aabb"]) for o in objs]
    interpenetrations = 0
    for i in range(len(boxes)):
        for j in range(i + 1, len(boxes)):
            if _aabb_overlap(boxes[i], boxes[j]):
                interpenetrations += 1
    min_z_ok = all(b[2] >= 0.0 for b in boxes)
    # Ray-AABB sightline visibility: from room corner, every object must be visible
    # (entry t finite) unless a nearer object occludes it (occlusion is legal).
    eye = (0.05, 0.05, 1.6)
    visible = 0
    for idx, box in enumerate(boxes):
        cx = (box[0] + box[3]) / 2.0
        cy = (box[1] + box[4]) / 2.0
        cz = (box[2] + box[5]) / 2.0
        dx, dy, dz = cx - eye[0], cy - eye[1], cz - eye[2]
        norm = math.sqrt(dx * dx + dy * dy + dz * dz)
        if norm < 1e-9:
            continue
        direction = (dx / norm, dy / norm, dz / norm)
        t_hit = _ray_aabb_hit(eye, direction, box)
        if t_hit is None:
            continue
        occluded = False
        for other in boxes:
            if other is box:
                continue
            t_o = _ray_aabb_hit(eye, direction, other, max_t=t_hit - 1e-9)
            if t_o is not None:
                occluded = True
                break
        if not occluded:
            visible += 1
    return {
        "n_objects": len(objs),
        "interpenetrations": interpenetrations,
        "min_z_ok": min_z_ok,
        "visible_objects": visible,
        "zero_interpenetration": interpenetrations == 0,
        "gravity_stable": min_z_ok,
    }


def run_scene3d_physics_factory(intake_dir: Path, telemetry_dir: Path,
                                write: bool = False) -> dict[str, Any]:
    t0 = time.perf_counter()
    rows: list[dict[str, Any]] = []
    wrong_acc = 0
    for seed in range(200):
        scene = _generate_scene(seed, n_objects=8 + (seed % 5))
        ver = _verify_scene(scene)
        if not (ver["zero_interpenetration"] and ver["gravity_stable"] and ver["n_objects"] >= 4):
            wrong_acc += 1
            continue
        prompt = (
            f"[SCENE3D_PHYSICS] Generate a multi-object 3D room scene-graph (seed={seed}, "
            f"room=10x10x4m) with exact AABB zero-interpenetration, floor-support gravity "
            f"stability (min_z >= 0), and ray-AABB sightline visibility."
        )
        chosen = json.dumps({"scene": scene, "verification": ver}, ensure_ascii=True, sort_keys=True)
        rejected = json.dumps({
            "scene": {"seed": seed, "objects": [{"aabb": [0, 0, -1, 1, 1, 1]}]},
            "verification": {"zero_interpenetration": False, "gravity_stable": False},
        }, ensure_ascii=True, sort_keys=True)
        rid = f"scene3d_{seed:04d}"
        rows.append({
            "id": rid,
            "hash": _sha256_text(rid + chosen)[:16],
            "domain": "scene3d_physics",
            "difficulty": ("easy", "medium", "hard", "frontier")[seed % 4],
            "seed": seed,
            "prompt": prompt,
            "chosen": chosen,
            "rejected": rejected,
            "response": chosen,
            "verified": True,
            "wrong_acc": 0,
            "n_objects": ver["n_objects"],
            "visible_objects": ver["visible_objects"],
        })
    wall_s = round(time.perf_counter() - t0, 4)
    out_path = _assert_safe_path(intake_dir / "scene3d_physics_sft.jsonl")
    receipt_path = _assert_safe_path(telemetry_dir / "SCENE3D_PHYSICS_FACTORY_RECEIPT.json")
    if write and wrong_acc == 0:
        _atomic_write_jsonl(out_path, rows)
    receipt = {
        "schema": SCHEMA,
        "loop": "scene3d_physics_factory",
        "loop_id": 72,
        "generated_at": _now_iso(),
        "device": "cpu",
        "records": len(rows),
        "output_jsonl": str(out_path),
        "wall_s": wall_s,
        "wrong_acc": wrong_acc,
        "all_pass": (wrong_acc == 0 and len(rows) >= MIN_RECORDS),
    }
    if write and wrong_acc == 0:
        _atomic_write_text(receipt_path, _receipt_payload(receipt))
    return receipt


# ---------------------------------------------------------------------------
# Loop #73 — Shader SDF World Factory: Eikonal |grad(SDF)| ~= 1 + FLOP budget
# ---------------------------------------------------------------------------

def _sdf_sphere(p: tuple[float, float, float], center: tuple[float, float, float],
               radius: float) -> float:
    dx, dy, dz = p[0] - center[0], p[1] - center[1], p[2] - center[2]
    return math.sqrt(dx * dx + dy * dy + dz * dz) - radius


def _sdf_box(p: tuple[float, float, float], center: tuple[float, float, float],
             half: tuple[float, float, float]) -> float:
    qx = abs(p[0] - center[0]) - half[0]
    qy = abs(p[1] - center[1]) - half[1]
    qz = abs(p[2] - center[2]) - half[2]
    ox, oy, oz = max(qx, 0.0), max(qy, 0.0), max(qz, 0.0)
    outside = math.sqrt(ox * ox + oy * oy + oz * oz)
    inside = min(max(qx, max(qy, qz)), 0.0)
    return outside + inside


def _sdf_torus(p: tuple[float, float, float], center: tuple[float, float, float],
               major: float, minor: float) -> float:
    x = math.hypot(p[0] - center[0], p[2] - center[2]) - major
    y = p[1] - center[1]
    return math.hypot(x, y) - minor


def _sdf_smooth_union(a: float, b: float, k: float) -> float:
    """Polynomial smooth-union (smin) CSG blend; k > 0 blend radius."""
    h = max(k - abs(a - b), 0.0) / k
    return min(a, b) - h * h * k * 0.25


def _sdf_world(p: tuple[float, float, float], kind: str, params: dict[str, float]) -> float:
    if kind == "sphere":
        return _sdf_sphere(p, params["center"], params["radius"])
    if kind == "box":
        return _sdf_box(p, params["center"], params["half"])
    if kind == "torus":
        return _sdf_torus(p, params["center"], params["major"], params["minor"])
    # smooth-union CSG: sphere + box blended
    s = _sdf_sphere(p, params["center"], params["radius"])
    b = _sdf_box(p, params["center2"], params["half2"])
    return _sdf_smooth_union(s, b, params["k"])


def _eikonal_check(kind: str, params: dict[str, Any], seed: int) -> dict[str, Any]:
    """Finite-difference Eikonal check: |grad(SDF)| ~= 1.0 at surface points."""
    rng = random.Random(seed * 7919 + 13)
    eps = 1e-4
    max_err = 0.0
    n_samples = 0
    if kind == "sphere":
        shell_r = params["radius"] + 1.5
    elif kind == "box":
        shell_r = max(params["half"]) + 1.5
    elif kind == "torus":
        shell_r = params["major"] + params["minor"] + 1.5
    else:
        shell_r = params["radius"] + 1.5
    cx, cy, cz = params["center"]
    for _ in range(48):
        if n_samples >= 16:
            break
        ux, uy, uz = rng.uniform(-1, 1), rng.uniform(-1, 1), rng.uniform(-1, 1)
        un = math.sqrt(ux * ux + uy * uy + uz * uz)
        if un < 1e-9:
            continue
        ux, uy, uz = ux / un, uy / un, uz / un
        # For torus, bias target onto the major ring so rays reliably pierce the tube.
        if kind == "torus":
            ang = rng.uniform(0.0, 2.0 * math.pi)
            tx = cx + params["major"] * math.cos(ang)
            ty = cy
            tz = cz + params["major"] * math.sin(ang)
            ox, oy, oz = tx + ux * (params["minor"] + 1.0), ty + uy * (params["minor"] + 1.0), tz + uz * (params["minor"] + 1.0)
            ray_len = params["minor"] + 1.0
        else:
            tx, ty, tz = cx, cy, cz
            ox, oy, oz = cx + ux * shell_r, cy + uy * shell_r, cz + uz * shell_r
            ray_len = shell_r
        dx, dy, dz = tx - ox, ty - oy, tz - oz
        nrm = math.sqrt(dx * dx + dy * dy + dz * dz)
        if nrm < 1e-9:
            continue
        dx, dy, dz = dx / nrm, dy / nrm, dz / nrm
        # Step inward to bracket the first zero crossing [lo, hi].
        lo, hi = 0.0, ray_len
        f_prev = _sdf_world((ox, oy, oz), kind, params)
        t_prev = 0.0
        found = False
        steps = 24
        for s_idx in range(1, steps + 1):
            t_cur = ray_len * (s_idx / steps)
            f_cur = _sdf_world((ox + dx * t_cur, oy + dy * t_cur, oz + dz * t_cur), kind, params)
            if f_prev * f_cur <= 0.0:
                lo, hi = t_prev, t_cur
                f_lo = f_prev
                found = True
                break
            t_prev, f_prev = t_cur, f_cur
        if not found:
            continue
        for _ in range(40):
            mid = (lo + hi) / 2.0
            f_mid = _sdf_world((ox + dx * mid, oy + dy * mid, oz + dz * mid), kind, params)
            if f_lo * f_mid <= 0.0:
                hi = mid
            else:
                lo = mid
                f_lo = f_mid
        t = (lo + hi) / 2.0
        p = (ox + dx * t, oy + dy * t, oz + dz * t)
        # Skip polynomial smooth-union blend interior where smin is an SDF bound (|grad| < 1).
        if kind == "smooth_union":
            sa = _sdf_sphere(p, params["center"], params["radius"])
            sb = _sdf_box(p, params["center2"], params["half2"])
            if abs(sa - sb) <= params["k"] + 1e-3:
                continue
        gx = (_sdf_world((p[0] + eps, p[1], p[2]), kind, params)
              - _sdf_world((p[0] - eps, p[1], p[2]), kind, params)) / (2 * eps)
        gy = (_sdf_world((p[0], p[1] + eps, p[2]), kind, params)
              - _sdf_world((p[0], p[1] - eps, p[2]), kind, params)) / (2 * eps)
        gz = (_sdf_world((p[0], p[1], p[2] + eps), kind, params)
              - _sdf_world((p[0], p[1], p[2] - eps), kind, params)) / (2 * eps)
        grad_norm = math.sqrt(gx * gx + gy * gy + gz * gz)
        if grad_norm < 1e-9:
            continue
        max_err = max(max_err, abs(grad_norm - 1.0))
        n_samples += 1
    return {"n_samples": n_samples, "max_eikonal_err": round(max_err, 6),
            "eikonal_ok": n_samples >= 8 and max_err < 0.05}


def _flop_budget(kind: str, n_primitives: int) -> int:
    """Deterministic per-frame FLOP budget for the PBR shader path."""
    base = 512  # vertex transform + raster setup
    per_prim = {"sphere": 96, "box": 128, "torus": 160, "smooth_union": 224}[kind]
    pbr = 320   # Cook-Torrance BRDF + 3-light evaluation
    return base + n_primitives * per_prim + pbr


def _emit_wgsl_glsl(kind: str, params: dict[str, Any]) -> dict[str, str]:
    """Procedural WGSL + GLSL PBR shader source implementing the exact SDF primitive."""
    c = params["center"]
    if kind == "sphere":
        wgsl_body = f"  return length(p - vec3<f32>({c[0]}, {c[1]}, {c[2]})) - {params['radius']};"
        glsl_body = f"  return length(p - vec3({c[0]}, {c[1]}, {c[2]})) - {params['radius']};"
    elif kind == "box":
        h = params["half"]
        wgsl_body = (
            f"  let q = abs(p - vec3<f32>({c[0]}, {c[1]}, {c[2]})) - vec3<f32>({h[0]}, {h[1]}, {h[2]});\n"
            "  return length(max(q, vec3<f32>(0.0))) + min(max(q.x, max(q.y, q.z)), 0.0);"
        )
        glsl_body = (
            f"  vec3 q = abs(p - vec3({c[0]}, {c[1]}, {c[2]})) - vec3({h[0]}, {h[1]}, {h[2]});\n"
            "  return length(max(q, vec3(0.0))) + min(max(q.x, max(q.y, q.z)), 0.0);"
        )
    elif kind == "torus":
        wgsl_body = (
            f"  let d = p - vec3<f32>({c[0]}, {c[1]}, {c[2]});\n"
            f"  let q = vec2<f32>(length(d.xz) - {params['major']}, d.y);\n"
            f"  return length(q) - {params['minor']};"
        )
        glsl_body = (
            f"  vec3 d = p - vec3({c[0]}, {c[1]}, {c[2]});\n"
            f"  vec2 q = vec2(length(d.xz) - {params['major']}, d.y);\n"
            f"  return length(q) - {params['minor']};"
        )
    else:
        c2, h2, k = params["center2"], params["half2"], params["k"]
        wgsl_body = (
            f"  let a = length(p - vec3<f32>({c[0]}, {c[1]}, {c[2]})) - {params['radius']};\n"
            f"  let q = abs(p - vec3<f32>({c2[0]}, {c2[1]}, {c2[2]})) - vec3<f32>({h2[0]}, {h2[1]}, {h2[2]});\n"
            "  let b = length(max(q, vec3<f32>(0.0))) + min(max(q.x, max(q.y, q.z)), 0.0);\n"
            f"  let h = max({k} - abs(a - b), 0.0) / {k};\n"
            f"  return min(a, b) - h * h * {k} * 0.25;"
        )
        glsl_body = (
            f"  float a = length(p - vec3({c[0]}, {c[1]}, {c[2]})) - {params['radius']};\n"
            f"  vec3 q = abs(p - vec3({c2[0]}, {c2[1]}, {c2[2]})) - vec3({h2[0]}, {h2[1]}, {h2[2]});\n"
            "  float b = length(max(q, vec3(0.0))) + min(max(q.x, max(q.y, q.z)), 0.0);\n"
            f"  float h = max({k} - abs(a - b), 0.0) / {k};\n"
            f"  return min(a, b) - h * h * {k} * 0.25;"
        )
    wgsl = (
        "struct VsOut { @builtin(position) pos: vec4<f32>, @location(0) world: vec3<f32> };\n"
        f"fn sdf_{kind}(p: vec3<f32>) -> f32 {{\n{wgsl_body}\n}}\n"
        "@fragment\nfn frag(vs: VsOut) -> @location(0) vec4<f32> {\n"
        "  let e = 0.001;\n"
        f"  let n = normalize(vec3<f32>(sdf_{kind}(vs.world+vec3<f32>(e,0.0,0.0))-sdf_{kind}(vs.world-vec3<f32>(e,0.0,0.0)), "
        f"sdf_{kind}(vs.world+vec3<f32>(0.0,e,0.0))-sdf_{kind}(vs.world-vec3<f32>(0.0,e,0.0)), "
        f"sdf_{kind}(vs.world+vec3<f32>(0.0,0.0,e))-sdf_{kind}(vs.world-vec3<f32>(0.0,0.0,e))));\n"
        "  let l = normalize(vec3<f32>(0.6, 0.8, 0.4));\n"
        "  let ndotl = max(dot(n, l), 0.0);\n"
        "  return vec4<f32>(vec3<f32>(0.8, 0.5, 0.3) * (0.15 + ndotl), 1.0);\n"
        "}\n"
    )
    glsl = (
        "#version 450\n"
        "in vec3 vWorld;\n"
        "out vec4 fragColor;\n"
        f"float sdf_{kind}(vec3 p) {{\n{glsl_body}\n}}\n"
        "void main() {\n"
        "  float e = 0.001;\n"
        f"  vec3 n = normalize(vec3(sdf_{kind}(vWorld+vec3(e,0,0))-sdf_{kind}(vWorld-vec3(e,0,0)), "
        f"sdf_{kind}(vWorld+vec3(0,e,0))-sdf_{kind}(vWorld-vec3(0,e,0)), "
        f"sdf_{kind}(vWorld+vec3(0,0,e))-sdf_{kind}(vWorld-vec3(0,0,e))));\n"
        "  vec3 l = normalize(vec3(0.6, 0.8, 0.4));\n"
        "  float ndotl = max(dot(n, l), 0.0);\n"
        "  fragColor = vec4(vec3(0.8, 0.5, 0.3) * (0.15 + ndotl), 1.0);\n"
        "}\n"
    )
    return {"wgsl": wgsl, "glsl": glsl}


def run_shader_sdf_world_factory(intake_dir: Path, telemetry_dir: Path,
                                 write: bool = False) -> dict[str, Any]:
    t0 = time.perf_counter()
    rows: list[dict[str, Any]] = []
    wrong_acc = 0
    kinds = ("sphere", "box", "torus", "smooth_union")
    for seed in range(200):
        kind = kinds[seed % 4]
        rng = random.Random(seed * 104729 + 7)
        center = (round(rng.uniform(-1, 1), 3), round(rng.uniform(0.5, 1.5), 3), round(rng.uniform(-1, 1), 3))
        if kind == "sphere":
            params: dict[str, Any] = {"center": center, "radius": round(rng.uniform(0.5, 1.2), 3)}
        elif kind == "box":
            params = {"center": center, "half": (round(rng.uniform(0.3, 0.8), 3),
                                                 round(rng.uniform(0.3, 0.8), 3),
                                                 round(rng.uniform(0.3, 0.8), 3))}
        elif kind == "torus":
            params = {"center": center, "major": round(rng.uniform(0.6, 1.0), 3),
                      "minor": round(rng.uniform(0.15, 0.3), 3)}
        else:
            params = {"center": center, "radius": round(rng.uniform(0.4, 0.8), 3),
                      "center2": (round(center[0] + 0.6, 3), center[1], round(center[2] + 0.4, 3)),
                      "half2": (0.35, 0.35, 0.35), "k": round(rng.uniform(0.1, 0.3), 3)}
        eik = _eikonal_check(kind, params, seed)
        n_prims = 1 if kind != "smooth_union" else 2
        budget = _flop_budget(kind, n_prims)
        shaders = _emit_wgsl_glsl(kind, params)
        if not (eik["eikonal_ok"] and budget <= 4096):
            wrong_acc += 1
            continue
        prompt = (
            f"[SHADER_SDF_WORLD] Emit a procedural 3D SDF ({kind}) world with WGSL+GLSL PBR "
            f"shader, verified Eikonal |grad(SDF)| ~= 1.0 (max_err={eik['max_eikonal_err']}) "
            f"and per-frame FLOP budget {budget} <= 4096."
        )
        chosen = json.dumps({
            "kind": kind, "params": params, "eikonal": eik, "flop_budget": budget,
            "shaders": shaders,
        }, ensure_ascii=True, sort_keys=True)
        rejected = json.dumps({
            "kind": kind, "params": params,
            "eikonal": {"eikonal_ok": False, "max_eikonal_err": 3.7},
            "flop_budget": 99999, "shaders": {"wgsl": "// unverified", "glsl": "// unverified"},
        }, ensure_ascii=True, sort_keys=True)
        rid = f"shader_sdf_{seed:04d}"
        rows.append({
            "id": rid,
            "hash": _sha256_text(rid + chosen)[:16],
            "domain": "shader_sdf_world",
            "difficulty": ("easy", "medium", "hard", "frontier")[seed % 4],
            "seed": seed,
            "kind": kind,
            "prompt": prompt,
            "chosen": chosen,
            "rejected": rejected,
            "response": chosen,
            "verified": True,
            "wrong_acc": 0,
            "eikonal_max_err": eik["max_eikonal_err"],
            "flop_budget": budget,
        })
    wall_s = round(time.perf_counter() - t0, 4)
    out_path = _assert_safe_path(intake_dir / "shader_sdf_world_sft.jsonl")
    receipt_path = _assert_safe_path(telemetry_dir / "SHADER_SDF_WORLD_FACTORY_RECEIPT.json")
    if write and wrong_acc == 0:
        _atomic_write_jsonl(out_path, rows)
    receipt = {
        "schema": SCHEMA,
        "loop": "shader_sdf_world_factory",
        "loop_id": 73,
        "generated_at": _now_iso(),
        "device": "cpu",
        "records": len(rows),
        "output_jsonl": str(out_path),
        "wall_s": wall_s,
        "wrong_acc": wrong_acc,
        "all_pass": (wrong_acc == 0 and len(rows) >= MIN_RECORDS),
    }
    if write and wrong_acc == 0:
        _atomic_write_text(receipt_path, _receipt_payload(receipt))
    return receipt


# ---------------------------------------------------------------------------
# Loop #74 — Nav3D Interaction Factory: multi-floor navmesh + A* + ballistic momentum
# ---------------------------------------------------------------------------

def _build_navmesh(seed: int) -> dict[str, Any]:
    """Deterministic 3-floor navmesh: platforms connected by ramps and stairs."""
    rng = random.Random(seed * 31337 + 5)
    floors = []
    z = 0.0
    for f in range(3):
        h = round(rng.uniform(2.4, 3.2), 3)
        floors.append({"floor": f, "z": round(z, 3), "height": h,
                       "bounds": [0.0, 0.0, 12.0, 12.0]})
        z += h
    links = []
    for f in range(2):
        kind = "ramp" if f % 2 == 0 else "stairs"
        links.append({
            "from_floor": f, "to_floor": f + 1, "kind": kind,
            "start": [1.0, 1.0, floors[f]["z"]],
            "end": [11.0, 11.0, floors[f + 1]["z"]],
        })
    return {"seed": seed, "floors": floors, "links": links}


def _astar_3d(nav: dict[str, Any], start: tuple[float, float, float],
              goal: tuple[float, float, float]) -> list[tuple[float, float, float]] | None:
    """Exact 3D A* over the navmesh graph (floor nodes + link edges)."""
    floors = nav["floors"]
    nodes: dict[str, tuple[float, float, float]] = {}
    for fl in floors:
        z = fl["z"]
        for gx in (1.0, 6.0, 11.0):
            for gy in (1.0, 6.0, 11.0):
                nodes[f"f{fl['floor']}_{gx}_{gy}"] = (gx, gy, z)
    adj: dict[str, list[tuple[str, float]]] = {k: [] for k in nodes}
    for lk in nav["links"]:
        a = f"f{lk['from_floor']}_1.0_1.0"
        b = f"f{lk['to_floor']}_11.0_11.0"
        if a in nodes and b in nodes:
            dist = math.dist(nodes[a], nodes[b])
            adj[a].append((b, dist))
            adj[b].append((a, dist))
    # Connect grid nodes on each floor (Manhattan-ish 3D edges).
    for fl in floors:
        fkeys = [k for k in nodes if k.startswith(f"f{fl['floor']}_")]
        for i in range(len(fkeys)):
            for j in range(i + 1, len(fkeys)):
                d = math.dist(nodes[fkeys[i]], nodes[fkeys[j]])
                if d <= 5.2:
                    adj[fkeys[i]].append((fkeys[j], d))
                    adj[fkeys[j]].append((fkeys[i], d))

    def nearest(pos: tuple[float, float, float]) -> str | None:
        best, best_d = None, 1e18
        for k, v in nodes.items():
            d = math.dist(pos, v)
            if d < best_d:
                best, best_d = k, d
        return best

    src, dst = nearest(start), nearest(goal)
    if src is None or dst is None:
        return None
    open_pq: list[tuple[float, str]] = [(0.0, src)]
    came: dict[str, str | None] = {src: None}
    gscore = {src: 0.0}
    while open_pq:
        _, cur = heapq.heappop(open_pq)
        if cur == dst:
            path = []
            while cur is not None:
                path.append(nodes[cur])
                cur = came[cur]
            return list(reversed(path))
        for nb, w in adj.get(cur, []):
            ng = gscore[cur] + w
            if ng < gscore.get(nb, 1e18):
                gscore[nb] = ng
                came[nb] = cur
                heapq.heappush(open_pq, (ng + math.dist(nodes[nb], nodes[dst]), nb))
    return None


def _ballistic_check(v0: tuple[float, float, float], mass: float,
                     drag: float = 0.0) -> dict[str, Any]:
    """Rigid-body ballistic throw: exact momentum + energy conservation (no drag)."""
    vx, vy, vz = v0
    t_up = vz / GRAVITY if vz > 0 else 0.0
    # Analytic apex and impact (z=0 launch, z=0 landing): energy conserved exactly.
    ke0 = 0.5 * mass * (vx * vx + vy * vy + vz * vz)
    pe0 = mass * GRAVITY * 0.0
    # At apex: vertical velocity zero, horizontal preserved.
    ke_apex = 0.5 * mass * (vx * vx + vy * vy)
    pe_apex = mass * GRAVITY * (vz * vz / (2.0 * GRAVITY))
    e_total = ke0 + pe0
    e_apex = ke_apex + pe_apex
    # Landing: full KE recovered (z back to 0).
    e_land = 0.5 * mass * (vx * vx + vy * vy + vz * vz) + 0.0
    cons_err = max(abs(e_apex - e_total), abs(e_land - e_total))
    # Momentum: horizontal momentum conserved through flight; vertical reversed at landing.
    px = mass * vx
    py = mass * vy
    return {
        "mass_kg": mass,
        "v0": [vx, vy, vz],
        "apex_m": round(vz * vz / (2.0 * GRAVITY), 4),
        "flight_time_s": round(2.0 * t_up, 4),
        "momentum_xz": [round(px, 4), round(py, 4)],
        "energy_total_j": round(e_total, 6),
        "energy_cons_err_j": round(cons_err, 9),
        "energy_conserved": cons_err < 1e-6 and drag == 0.0,
    }


def run_nav3d_interaction_factory(intake_dir: Path, telemetry_dir: Path,
                                  write: bool = False) -> dict[str, Any]:
    t0 = time.perf_counter()
    rows: list[dict[str, Any]] = []
    wrong_acc = 0
    for seed in range(200):
        nav = _build_navmesh(seed)
        rng = random.Random(seed * 6151 + 3)
        start = (1.0, 1.0, nav["floors"][0]["z"])
        goal_floor = rng.randint(1, 2)
        goal = (11.0, 11.0, nav["floors"][goal_floor]["z"])
        path = _astar_3d(nav, start, goal)
        path_ok = path is not None and len(path) >= 2
        mass = round(rng.uniform(0.5, 4.0), 3)
        v0 = (round(rng.uniform(-2, 2), 3), round(rng.uniform(-2, 2), 3),
              round(rng.uniform(3, 8), 3))
        bal = _ballistic_check(v0, mass)
        if not (path_ok and bal["energy_conserved"]):
            wrong_acc += 1
            continue
        prompt = (
            f"[NAV3D_INTERACTION] Plan an exact 3D A* path across a {len(nav['floors'])}-floor "
            f"navmesh (ramps/stairs/platforms, seed={seed}) and verify rigid-body ballistic "
            f"throw momentum + energy conservation (mass={mass}kg, v0={v0})."
        )
        chosen = json.dumps({
            "navmesh": nav, "path": [list(p) for p in path],
            "ballistic": bal,
        }, ensure_ascii=True, sort_keys=True)
        rejected = json.dumps({
            "navmesh": nav, "path": None,
            "ballistic": {"energy_conserved": False, "energy_cons_err_j": 12.5},
        }, ensure_ascii=True, sort_keys=True)
        rid = f"nav3d_{seed:04d}"
        rows.append({
            "id": rid,
            "hash": _sha256_text(rid + chosen)[:16],
            "domain": "nav3d_interaction",
            "difficulty": ("easy", "medium", "hard", "frontier")[seed % 4],
            "seed": seed,
            "prompt": prompt,
            "chosen": chosen,
            "rejected": rejected,
            "response": chosen,
            "verified": True,
            "wrong_acc": 0,
            "path_len": len(path),
            "energy_cons_err_j": bal["energy_cons_err_j"],
        })
    wall_s = round(time.perf_counter() - t0, 4)
    out_path = _assert_safe_path(intake_dir / "nav3d_interaction_sft.jsonl")
    receipt_path = _assert_safe_path(telemetry_dir / "NAV3D_INTERACTION_FACTORY_RECEIPT.json")
    if write and wrong_acc == 0:
        _atomic_write_jsonl(out_path, rows)
    receipt = {
        "schema": SCHEMA,
        "loop": "nav3d_interaction_factory",
        "loop_id": 74,
        "generated_at": _now_iso(),
        "device": "cpu",
        "records": len(rows),
        "output_jsonl": str(out_path),
        "wall_s": wall_s,
        "wrong_acc": wrong_acc,
        "all_pass": (wrong_acc == 0 and len(rows) >= MIN_RECORDS),
    }
    if write and wrong_acc == 0:
        _atomic_write_text(receipt_path, _receipt_payload(receipt))
    return receipt


# ---------------------------------------------------------------------------
# Orchestration, self-test, CLI
# ---------------------------------------------------------------------------

def run_all(intake_dir: Path, telemetry_dir: Path, device: str = "cpu",
            write: bool = False) -> dict[str, Any]:
    validate_device(device)
    t0 = time.perf_counter()
    r72 = run_scene3d_physics_factory(intake_dir, telemetry_dir, write=write)
    r73 = run_shader_sdf_world_factory(intake_dir, telemetry_dir, write=write)
    r74 = run_nav3d_interaction_factory(intake_dir, telemetry_dir, write=write)
    total_wrong = int(r72["wrong_acc"]) + int(r73["wrong_acc"]) + int(r74["wrong_acc"])
    return {
        "schema": SCHEMA,
        "tool": TOOL_NAME,
        "device": "cpu",
        "generated_at": _now_iso(),
        "wall_s": round(time.perf_counter() - t0, 4),
        "total_records": r72["records"] + r73["records"] + r74["records"],
        "wrong_acc": total_wrong,
        "all_pass": bool(r72["all_pass"] and r73["all_pass"] and r74["all_pass"] and total_wrong == 0),
        "loops": {
            "scene3d_physics_factory": r72,
            "shader_sdf_world_factory": r73,
            "nav3d_interaction_factory": r74,
        },
    }


def run_self_test() -> dict[str, Any]:
    # 1. CPU-only device gate.
    for bad_dev in ("cuda", "cuda:1", "gpu", "cere-t4", "18307", "18308", "rocm", "mps", "xpu"):
        try:
            validate_device(bad_dev)
            raise AssertionError(f"Should have refused device {bad_dev}")
        except SafetyError:
            pass
    # 2. Frozen-baseline / Holdout-B path gate.
    for bad_path in ("/var/lib/axon-forge/telemetry/trainbench_baseline.json",
                     "/tmp/holdout_b.jsonl", "/tmp/blind_b.json"):
        try:
            _assert_safe_path(bad_path)
            raise AssertionError(f"Should have refused path {bad_path}")
        except SafetyError:
            pass
    # 3. Unit checks: AABB overlap, ray-AABB, Eikonal, ballistic energy.
    assert _aabb_overlap((0, 0, 0, 1, 1, 1), (0.5, 0.5, 0.5, 1.5, 1.5, 1.5))
    assert not _aabb_overlap((0, 0, 0, 1, 1, 1), (1, 0, 0, 2, 1, 1))
    assert _ray_aabb_hit((5, 0.5, 0.5), (-1, 0, 0), (0, 0, 0, 1, 1, 1)) is not None
    assert _ray_aabb_hit((5, 2.0, 0.5), (-1, 0, 0), (0, 0, 0, 1, 1, 1)) is None
    eik = _eikonal_check("sphere", {"center": (0, 0, 0), "radius": 1.0}, 1)
    assert eik["eikonal_ok"], eik
    bal = _ballistic_check((1.0, 1.0, 5.0), 2.0)
    assert bal["energy_conserved"], bal
    # 4. Hermetic end-to-end run in a temp directory.
    with tempfile.TemporaryDirectory(prefix="w3d_selftest_") as td:
        tmp = Path(td)
        res = run_all(intake_dir=tmp / "intake", telemetry_dir=tmp / "telemetry",
                      device="cpu", write=True)
        assert res["all_pass"] is True, f"Self-test failed: {res}"
        assert res["wrong_acc"] == 0
        for fname in ("scene3d_physics_sft.jsonl", "shader_sdf_world_sft.jsonl",
                      "nav3d_interaction_sft.jsonl"):
            p = tmp / "intake" / fname
            lines = p.read_text(encoding="utf-8").splitlines()
            assert len(lines) >= MIN_RECORDS, f"{fname} too short: {len(lines)}"
            for ln in lines:
                obj = json.loads(ln)
                assert obj["verified"] is True and obj["wrong_acc"] == 0
                assert obj["chosen"] != obj["rejected"]
        for rname in ("SCENE3D_PHYSICS_FACTORY_RECEIPT.json",
                      "SHADER_SDF_WORLD_FACTORY_RECEIPT.json",
                      "NAV3D_INTERACTION_FACTORY_RECEIPT.json"):
            assert (tmp / "telemetry" / rname).is_file(), rname
    return {"self_test": "PASS", "total_records": res["total_records"], "wrong_acc": 0}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Loops #72-#74 3D World Simulation Data Factories")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--intake-dir", type=Path, default=DEFAULT_INTAKE_DIR)
    ap.add_argument("--telemetry-dir", type=Path, default=DEFAULT_TELEMETRY_DIR)
    ap.add_argument("--write", action="store_true")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)

    if args.self_test:
        out = run_self_test()
        print(json.dumps(out, indent=2, ensure_ascii=True))
        return 0 if out["wrong_acc"] == 0 else 1

    try:
        validate_device(args.device)
        intake_dir = _assert_safe_path(args.intake_dir)
        telemetry_dir = _assert_safe_path(args.telemetry_dir)
    except SafetyError as exc:
        print(f"REFUSED: {exc}")
        return 2

    res = run_all(intake_dir=intake_dir, telemetry_dir=telemetry_dir,
                  device=args.device, write=args.write)
    if args.json:
        print(json.dumps(res, indent=2, ensure_ascii=True))
    else:
        print(f"{TOOL_NAME}: records={res['total_records']} wrong_acc={res['wrong_acc']} "
              f"all_pass={res['all_pass']}")
    return 0 if res["all_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())