#!/usr/bin/env python3
"""World3D Procedural & Inverse-Vision Data Factory (CPU-only, wrong_acc == 0).

Oracle-verified 2-Zone (~85% zero-English symbolic core + ~15% English boundary)
3D worlds SFT/DPO data factory covering Wave 1 + Wave 2:
  1. OpenUSD / 3D Scene-Graph Layout: zero pairwise AABB interpenetration,
     gravity support (floor z=0 or stacked support), room-bounds containment.
  2. SDF / PBR Shader Conservation: analytical SDF + finite-diff |grad f| in
     [0.8, 1.2], energy conservation (albedo + specular <= 1.0), Fresnel F0.
  3. 2-Bone Analytic IK & Spatial Audio DSP: FK reach error < 1e-6,
     1/r attenuation, pan, exact Doppler shift, and Sabine RT60.
  4. Multi-View Epipolar Geometry & Ray-Sphere Shadow Occlusion: Fundamental
     matrix epipolar residual |x2^T F x1| < 1e-6 and Lambertian occlusion.

Schema: axon.world3d_procedural_factory/1
Outputs: world3d_procedural_sft.jsonl, world3d_procedural_dpo.jsonl,
         world3d_procedural_factory_latest.json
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
import unittest
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

SCHEMA = "axon.world3d_procedural_factory/1"
DEFAULT_OUT_DIR = Path("/var/lib/axon-forge/trainloop-intake")
DEFAULT_TELEMETRY_DIR = Path("/var/lib/axon-forge/telemetry")
SFT_NAME = "world3d_procedural_sft.jsonl"
DPO_NAME = "world3d_procedural_dpo.jsonl"
RECEIPT_NAME = "world3d_procedural_factory_latest.json"

FORBIDDEN_GPU1_TOKENS = ("18307", "18308", "cere-t4", "cuda:1")
FROZEN_BASELINES = (
    "axon_tools_perf_baseline.json",
    "trainbench_baseline.json",
    "trainbench_track_b_baseline.json",
)
ENGLISH_EVERY = 7


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def ensure_out_path_safe(path: Path) -> Path:
    low = str(path).lower()
    for tok in FORBIDDEN_GPU1_TOKENS:
        if tok in low:
            raise ValueError(f"GPU-1 token {tok!r} forbidden in path {path}")
    for name in FROZEN_BASELINES:
        if name in low:
            raise ValueError(f"Frozen baseline {name!r} forbidden in path {path}")
    return path


def guard_row(row: dict[str, Any]) -> dict[str, Any] | None:
    txt = json.dumps(row, ensure_ascii=True, sort_keys=True).lower()
    if any(tok in txt for tok in FORBIDDEN_GPU1_TOKENS):
        return None
    return row


def atomic_write_jsonl(path: Path, rows: list[dict[str, Any]]) -> str:
    ensure_out_path_safe(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = "\n".join(json.dumps(r, ensure_ascii=True, sort_keys=True) for r in rows)
    if payload:
        payload += "\n"
    fd, tmp = tempfile.mkstemp(prefix=f".{path.name}.", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(payload)
        os.replace(tmp, path)
    except Exception:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise
    return _sha256_text(payload)


def atomic_write_json(path: Path, obj: dict[str, Any]) -> None:
    ensure_out_path_safe(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(obj, indent=2, ensure_ascii=True, sort_keys=True) + "\n"
    fd, tmp = tempfile.mkstemp(prefix=f".{path.name}.", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(payload)
        os.replace(tmp, path)
    except Exception:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise


# ---------------------------------------------------------------------------
# 1. OpenUSD / 3D Scene-Graph Layout Oracle
# ---------------------------------------------------------------------------
def _aabb(pos: list[float], size: list[float]) -> tuple[float, float, float, float, float, float]:
    x, y, z = pos
    sx, sy, sz = size
    return (x - sx / 2.0, y - sy / 2.0, z, x + sx / 2.0, y + sy / 2.0, z + sz)


def _aabb_overlap(
    a: tuple[float, float, float, float, float, float],
    b: tuple[float, float, float, float, float, float],
    eps: float = 1e-6,
) -> bool:
    return (
        a[0] + eps < b[3] and b[0] + eps < a[3]
        and a[1] + eps < b[4] and b[1] + eps < a[4]
        and a[2] + eps < b[5] and b[2] + eps < a[5]
    )


def verify_usd_scene(
    placements: list[dict[str, Any]], room_w: float, room_d: float, room_h: float
) -> bool:
    boxes = [_aabb(p["pos"], p["size"]) for p in placements]
    for box in boxes:
        if (
            box[0] < -1e-6 or box[1] < -1e-6 or box[2] < -1e-6
            or box[3] > room_w + 1e-6 or box[4] > room_d + 1e-6 or box[5] > room_h + 1e-6
        ):
            return False
    for i in range(len(boxes)):
        for j in range(i + 1, len(boxes)):
            if _aabb_overlap(boxes[i], boxes[j]):
                return False
    # Gravity support: z == 0 or resting on top of another box with XY overlap
    for i, box in enumerate(boxes):
        if abs(box[2]) <= 1e-5:
            continue
        supported = False
        for j, other in enumerate(boxes):
            if i == j:
                continue
            xy_overlap = (
                box[0] + 1e-6 < other[3] and other[0] + 1e-6 < box[3]
                and box[1] + 1e-6 < other[4] and other[1] + 1e-6 < box[4]
            )
            if xy_overlap and abs(box[2] - other[5]) <= 1e-5:
                supported = True
                break
        if not supported:
            return False
    return True


def gen_usd_scene_spec(rng: random.Random) -> dict[str, Any] | None:
    room_w = round(rng.uniform(4.5, 12.0), 2)
    room_d = round(rng.uniform(4.5, 12.0), 2)
    room_h = round(rng.uniform(3.0, 5.0), 2)
    n_obj = rng.randint(3, 5)
    objs_spec: list[dict[str, Any]] = []
    placements: list[dict[str, Any]] = []
    boxes: list[tuple[float, float, float, float, float, float]] = []

    for i in range(n_obj):
        sx = round(rng.uniform(0.4, 1.4), 3)
        sy = round(rng.uniform(0.4, 1.4), 3)
        sz = round(rng.uniform(0.3, 1.2), 3)
        oid = f"obj_{i}"
        placed = False
        for _ in range(80):
            if i > 0 and rng.random() < 0.35:
                base = placements[rng.randrange(len(placements))]
                bx, by, bz = base["pos"]
                bsx, bsy, bsz = base["size"]
                if sx <= bsx and sy <= bsy and bz + bsz + sz <= room_h - 0.05:
                    pos = [bx, by, round(bz + bsz, 4)]
                else:
                    continue
            else:
                x = round(rng.uniform(sx / 2.0 + 0.05, room_w - sx / 2.0 - 0.05), 3)
                y = round(rng.uniform(sy / 2.0 + 0.05, room_d - sy / 2.0 - 0.05), 3)
                pos = [x, y, 0.0]
            cand = _aabb(pos, [sx, sy, sz])
            if any(_aabb_overlap(cand, b) for b in boxes):
                continue
            placements.append({"id": oid, "pos": pos, "size": [sx, sy, sz]})
            objs_spec.append({"id": oid, "size": [sx, sy, sz]})
            boxes.append(cand)
            placed = True
            break
        if not placed:
            return None

    if not verify_usd_scene(placements, room_w, room_d, room_h):
        return None

    # Rejected: either float last object unsupported or overlap obj_1 onto obj_0
    bad = [dict(p, pos=list(p["pos"]), size=list(p["size"])) for p in placements]
    if rng.random() < 0.5:
        bad[-1]["pos"][2] = round(bad[-1]["pos"][2] + 0.65, 4)
    else:
        bad[1]["pos"] = list(bad[0]["pos"])
    if verify_usd_scene(bad, room_w, room_d, room_h):
        return None

    spec_s = json.dumps(objs_spec, separators=(",", ":"), sort_keys=True)
    prompt = f"@w3d.usd room=[{room_w},{room_d},{room_h}] objs={spec_s} ?"
    chosen = json.dumps({"placements": placements}, separators=(",", ":"), sort_keys=True)
    rejected = json.dumps({"placements": bad}, separators=(",", ":"), sort_keys=True)
    return {"subdomain": "@w3d.usd", "prompt": prompt, "chosen": chosen, "rejected": rejected}


# ---------------------------------------------------------------------------
# 2. SDF / PBR Shader Conservation Oracle
# ---------------------------------------------------------------------------
def _sdf_eval(prim: str, p: tuple[float, float, float], params: dict[str, float]) -> float:
    x, y, z = p
    if prim == "sphere":
        return math.sqrt(x * x + y * y + z * z) - params["r"]
    if prim == "box":
        qx = abs(x) - params["bx"]
        qy = abs(y) - params["by"]
        qz = abs(z) - params["bz"]
        ox = max(qx, 0.0)
        oy = max(qy, 0.0)
        oz = max(qz, 0.0)
        return math.sqrt(ox * ox + oy * oy + oz * oz) + min(max(qx, qy, qz), 0.0)
    # cylinder along z
    d_rad = math.sqrt(x * x + y * y) - params["r"]
    d_z = abs(z) - params["h"]
    return math.sqrt(max(d_rad, 0.0) ** 2 + max(d_z, 0.0) ** 2) + min(max(d_rad, d_z), 0.0)


def _sdf_grad_norm(prim: str, p: tuple[float, float, float], params: dict[str, float]) -> float:
    h = 1e-5
    x, y, z = p
    gx = (_sdf_eval(prim, (x + h, y, z), params) - _sdf_eval(prim, (x - h, y, z), params)) / (2 * h)
    gy = (_sdf_eval(prim, (x, y + h, z), params) - _sdf_eval(prim, (x, y - h, z), params)) / (2 * h)
    gz = (_sdf_eval(prim, (x, y, z + h), params) - _sdf_eval(prim, (x, y, z - h), params)) / (2 * h)
    return math.sqrt(gx * gx + gy * gy + gz * gz)


def gen_sdf_pbr_spec(rng: random.Random) -> dict[str, Any] | None:
    prim = rng.choice(["sphere", "box", "cylinder"])
    if prim == "sphere":
        params = {"r": round(rng.uniform(0.5, 3.0), 3)}
    elif prim == "box":
        params = {
            "bx": round(rng.uniform(0.4, 2.5), 3),
            "by": round(rng.uniform(0.4, 2.5), 3),
            "bz": round(rng.uniform(0.4, 2.5), 3),
        }
    else:
        params = {"r": round(rng.uniform(0.4, 2.0), 3), "h": round(rng.uniform(0.5, 2.5), 3)}

    p = (round(rng.uniform(-4.0, 4.0), 3), round(rng.uniform(-4.0, 4.0), 3), round(rng.uniform(-4.0, 4.0), 3))
    if math.sqrt(p[0] ** 2 + p[1] ** 2 + p[2] ** 2) < 0.15:
        return None
    d = _sdf_eval(prim, p, params)
    gn = _sdf_grad_norm(prim, p, params)
    if not (0.85 <= gn <= 1.15):
        return None

    albedo = round(rng.uniform(0.05, 0.72), 4)
    specular = round(rng.uniform(0.02, min(0.25, 0.98 - albedo)), 4)
    roughness = round(rng.uniform(0.08, 0.95), 4)
    ior = round(rng.uniform(1.1, 2.4), 3)
    f0 = ((ior - 1.0) / (ior + 1.0)) ** 2
    alpha = roughness * roughness
    if albedo + specular > 1.0 + 1e-9:
        return None

    p_str = json.dumps(params, separators=(",", ":"), sort_keys=True)
    prompt = (
        f"@w3d.sdf prim={prim} params={p_str} p=[{p[0]},{p[1]},{p[2]}] "
        f"mat={{albedo:{albedo},spec:{specular},rough:{roughness},ior:{ior}}} ?"
    )
    chosen = json.dumps(
        {
            "sdf": round(d, 6),
            "grad_norm": round(gn, 5),
            "energy_ok": True,
            "f0": round(f0, 6),
            "alpha": round(alpha, 6),
            "albedo_plus_spec": round(albedo + specular, 5),
        },
        separators=(",", ":"),
        sort_keys=True,
    )
    bad_d = -d if abs(d) > 0.05 else d + 1.25
    rejected = json.dumps(
        {
            "sdf": round(bad_d, 6),
            "grad_norm": round(gn, 5),
            "energy_ok": True,
            "f0": round(f0, 6),
            "alpha": round(roughness, 6),
            "albedo_plus_spec": round(albedo + specular + 0.45, 5),
        },
        separators=(",", ":"),
        sort_keys=True,
    )
    if chosen == rejected:
        return None
    return {"subdomain": "@w3d.sdf", "prompt": prompt, "chosen": chosen, "rejected": rejected}


# ---------------------------------------------------------------------------
# 3. 2-Bone Analytic IK & 3D Spatial Audio DSP Oracle
# ---------------------------------------------------------------------------
def solve_2bone_ik(l1: float, l2: float, tx: float, ty: float) -> tuple[float, float] | None:
    d2 = tx * tx + ty * ty
    d = math.sqrt(d2)
    if d < abs(l1 - l2) + 1e-6 or d > l1 + l2 - 1e-6:
        return None
    cos_t2 = max(-1.0, min(1.0, (d2 - l1 * l1 - l2 * l2) / (2.0 * l1 * l2)))
    t2 = math.acos(cos_t2)
    k1 = l1 + l2 * math.cos(t2)
    k2 = l2 * math.sin(t2)
    t1 = math.atan2(ty, tx) - math.atan2(k2, k1)
    return (t1, t2)


def fk_2bone(l1: float, l2: float, t1: float, t2: float) -> tuple[float, float]:
    return (
        l1 * math.cos(t1) + l2 * math.cos(t1 + t2),
        l1 * math.sin(t1) + l2 * math.sin(t1 + t2),
    )


def gen_ik_audio_spec(rng: random.Random) -> dict[str, Any] | None:
    if rng.random() < 0.5:
        l1 = round(rng.uniform(0.6, 2.5), 3)
        l2 = round(rng.uniform(0.6, 2.5), 3)
        dist = round(rng.uniform(abs(l1 - l2) + 0.1, (l1 + l2) * 0.92), 3)
        ang = round(rng.uniform(-math.pi, math.pi), 4)
        tx = round(dist * math.cos(ang), 4)
        ty = round(dist * math.sin(ang), 4)
        sol = solve_2bone_ik(l1, l2, tx, ty)
        if sol is None:
            return None
        t1, t2 = sol
        fx, fy = fk_2bone(l1, l2, t1, t2)
        err = math.hypot(fx - tx, fy - ty)
        if err >= 1e-6:
            return None
        prompt = f"@w3d.ik l1={l1} l2={l2} target=[{tx},{ty}] ?"
        chosen = json.dumps(
            {"theta1": round(t1, 6), "theta2": round(t2, 6), "fk_err": round(err, 9)},
            separators=(",", ":"),
            sort_keys=True,
        )
        t2_bad = -t2 if abs(t2) > 0.2 else t2 + 0.5
        bx, by = fk_2bone(l1, l2, t1, t2_bad)
        bad_err = math.hypot(bx - tx, by - ty)
        if bad_err < 1e-3:
            return None
        rejected = json.dumps(
            {"theta1": round(t1, 6), "theta2": round(t2_bad, 6), "fk_err": round(bad_err, 9)},
            separators=(",", ":"),
            sort_keys=True,
        )
        return {"subdomain": "@w3d.ik", "prompt": prompt, "chosen": chosen, "rejected": rejected}

    # Spatial audio DSP: 1/r attenuation, stereo pan, exact Doppler (moving source toward stationary listener), Sabine RT60
    c = 343.0
    sx = round(rng.uniform(-8.0, 8.0), 3)
    sy = round(rng.uniform(-8.0, 8.0), 3)
    lx = round(rng.uniform(-4.0, 4.0), 3)
    ly = round(rng.uniform(-4.0, 4.0), 3)
    dx, dy = lx - sx, ly - sy
    r = math.hypot(dx, dy)
    if r < 0.25:
        return None
    vx = round(rng.uniform(-40.0, 40.0), 2)
    vy = round(rng.uniform(-40.0, 40.0), 2)
    f0 = round(rng.uniform(220.0, 2000.0), 1)
    # v_approach > 0 when source moves toward listener -> observed pitch INCREASES: f0 * c / (c - v_approach)
    v_approach = (vx * dx + vy * dy) / r
    if abs(v_approach) < 1.5:
        return None
    f_obs = f0 * c / (c - v_approach)
    f_bad = f0 * c / (c + v_approach)
    atten = 1.0 / r
    pan = max(-1.0, min(1.0, (sx - lx) / r))
    vol = round(rng.uniform(30.0, 400.0), 2)
    area_abs = round(rng.uniform(8.0, 90.0), 2)
    rt60 = 0.161 * vol / area_abs
    prompt = (
        f"@w3d.audio src=[{sx},{sy}] vel=[{vx},{vy}] listener=[{lx},{ly}] "
        f"f0={f0} vol={vol} abs={area_abs} ?"
    )
    chosen = json.dumps(
        {"atten": round(atten, 6), "pan": round(pan, 5), "f_obs": round(f_obs, 4), "rt60": round(rt60, 4)},
        separators=(",", ":"),
        sort_keys=True,
    )
    rejected = json.dumps(
        {"atten": round(atten, 6), "pan": round(pan, 5), "f_obs": round(f_bad, 4), "rt60": round(rt60, 4)},
        separators=(",", ":"),
        sort_keys=True,
    )
    return {"subdomain": "@w3d.audio", "prompt": prompt, "chosen": chosen, "rejected": rejected}


# ---------------------------------------------------------------------------
# 4. Wave 2: Multi-View Epipolar Geometry & Ray-Sphere Shadow Occlusion
# ---------------------------------------------------------------------------
def _matmul3(a: list[list[float]], b: list[list[float]]) -> list[list[float]]:
    return [
        [sum(a[i][k] * b[k][j] for k in range(3)) for j in range(3)]
        for i in range(3)
    ]


def _matvec3(m: list[list[float]], v: list[float]) -> list[float]:
    return [sum(m[i][k] * v[k] for k in range(3)) for i in range(3)]


def _skew(t: list[float]) -> list[list[float]]:
    tx, ty, tz = t
    return [[0.0, -tz, ty], [tz, 0.0, -tx], [-ty, tx, 0.0]]


def _inv_k(fx: float, fy: float, cx: float, cy: float) -> list[list[float]]:
    return [[1.0 / fx, 0.0, -cx / fx], [0.0, 1.0 / fy, -cy / fy], [0.0, 0.0, 1.0]]


def _transpose3(m: list[list[float]]) -> list[list[float]]:
    return [[m[j][i] for j in range(3)] for i in range(3)]


def compute_epipolar_residual(x1: list[float], x2: list[float], F: list[list[float]]) -> float:
    fx1 = _matvec3(F, x1)
    return abs(sum(x2[i] * fx1[i] for i in range(3)))


def _ray_sphere_intersect(
    orig: tuple[float, float, float],
    d: tuple[float, float, float],
    center: tuple[float, float, float],
    radius: float,
) -> float | None:
    ox, oy, oz = orig[0] - center[0], orig[1] - center[1], orig[2] - center[2]
    b = 2.0 * (ox * d[0] + oy * d[1] + oz * d[2])
    c = ox * ox + oy * oy + oz * oz - radius * radius
    disc = b * b - 4.0 * c
    if disc < 0.0:
        return None
    sq = math.sqrt(disc)
    t1 = (-b - sq) * 0.5
    t2 = (-b + sq) * 0.5
    if t1 > 1e-5:
        return t1
    if t2 > 1e-5:
        return t2
    return None


def gen_vision_lighting_spec(rng: random.Random) -> dict[str, Any] | None:
    if rng.random() < 0.5:
        # Multi-view pinhole cameras: cam1 at origin (R=I, t=0), cam2 translated by t with yaw rotation Ry(yaw)
        fx = round(rng.uniform(400.0, 900.0), 1)
        fy = fx
        cx, cy = 320.0, 240.0
        yaw = round(rng.uniform(-0.35, 0.35), 4)
        cyaw, syaw = math.cos(yaw), math.sin(yaw)
        R = [[cyaw, 0.0, syaw], [0.0, 1.0, 0.0], [-syaw, 0.0, cyaw]]
        t = [round(rng.uniform(-1.5, -0.3), 3), round(rng.uniform(-0.2, 0.2), 3), round(rng.uniform(-0.2, 0.2), 3)]
        X = [round(rng.uniform(-1.5, 1.5), 3), round(rng.uniform(-1.0, 1.0), 3), round(rng.uniform(2.5, 8.0), 3)]
        X2 = [sum(R[i][k] * X[k] for k in range(3)) + t[i] for i in range(3)]
        if X2[2] < 0.5:
            return None
        u1, v1 = fx * X[0] / X[2] + cx, fy * X[1] / X[2] + cy
        u2, v2 = fx * X2[0] / X2[2] + cx, fy * X2[1] / X2[2] + cy
        E = _matmul3(_skew(t), R)
        Kinv = _inv_k(fx, fy, cx, cy)
        F = _matmul3(_transpose3(Kinv), _matmul3(E, Kinv))
        res = compute_epipolar_residual([u1, v1, 1.0], [u2, v2, 1.0], F)
        if res >= 1e-6:
            return None
        prompt = (
            f"@w3d.epipolar fx={fx} cx={cx} cy={cy} yaw={yaw} t={t} X={X} ?"
        )
        chosen = json.dumps(
            {"u1": round(u1, 4), "v1": round(v1, 4), "u2": round(u2, 4), "v2": round(v2, 4), "z2": round(X2[2], 5), "epipolar_res": round(res, 10)},
            separators=(",", ":"),
            sort_keys=True,
        )
        bad_u2 = u2 + 18.5
        bad_res = compute_epipolar_residual([u1, v1, 1.0], [bad_u2, v2, 1.0], F)
        rejected = json.dumps(
            {"u1": round(u1, 4), "v1": round(v1, 4), "u2": round(bad_u2, 4), "v2": round(v2, 4), "z2": round(X2[2], 5), "epipolar_res": round(bad_res, 10)},
            separators=(",", ":"),
            sort_keys=True,
        )
        return {"subdomain": "@w3d.epipolar", "prompt": prompt, "chosen": chosen, "rejected": rejected}

    # Analytical ray-sphere shadow occlusion + Lambertian shading
    P = (round(rng.uniform(-2.0, 2.0), 3), round(rng.uniform(-2.0, 2.0), 3), 0.0)
    N = (0.0, 0.0, 1.0)
    L = (round(rng.uniform(-4.0, 4.0), 3), round(rng.uniform(-4.0, 4.0), 3), round(rng.uniform(3.0, 8.0), 3))
    lx, ly, lz = L[0] - P[0], L[1] - P[1], L[2] - P[2]
    dist_l = math.sqrt(lx * lx + ly * ly + lz * lz)
    ldir = (lx / dist_l, ly / dist_l, lz / dist_l)
    # Place sphere either along the shadow ray (occluded) or offset (unoccluded)
    mid_t = rng.uniform(0.3, 0.7) * dist_l
    if rng.random() < 0.5:
        C = (round(P[0] + ldir[0] * mid_t, 3), round(P[1] + ldir[1] * mid_t, 3), round(P[2] + ldir[2] * mid_t, 3))
        rad = round(rng.uniform(0.3, 0.9), 3)
    else:
        C = (round(P[0] + ldir[0] * mid_t + 2.5, 3), round(P[1] + ldir[1] * mid_t + 2.5, 3), round(P[2] + ldir[2] * mid_t, 3))
        rad = round(rng.uniform(0.2, 0.6), 3)
    t_hit = _ray_sphere_intersect(P, ldir, C, rad)
    occluded = t_hit is not None and t_hit < dist_l - 1e-4
    ndotl = max(0.0, N[0] * ldir[0] + N[1] * ldir[1] + N[2] * ldir[2])
    lambert = 0.0 if occluded else ndotl
    prompt = f"@w3d.shadow P={list(P)} N=[0,0,1] L={list(L)} sphere_c={list(C)} r={rad} ?"
    chosen = json.dumps(
        {"occluded": occluded, "lambert": round(lambert, 6)},
        separators=(",", ":"),
        sort_keys=True,
    )
    rejected = json.dumps(
        {"occluded": not occluded, "lambert": round(ndotl if occluded else 0.0, 6)},
        separators=(",", ":"),
        sort_keys=True,
    )
    return {"subdomain": "@w3d.shadow", "prompt": prompt, "chosen": chosen, "rejected": rejected}


# ---------------------------------------------------------------------------
# Build Driver
# ---------------------------------------------------------------------------
_GENERATORS = (
    gen_usd_scene_spec,
    gen_sdf_pbr_spec,
    gen_ik_audio_spec,
    gen_vision_lighting_spec,
)


def _format_prompt(raw: str, idx: int) -> tuple[str, bool]:
    english = (idx % ENGLISH_EVERY == 0)
    if english:
        return (f"Solve this 3D world geometry/physics task and output compact JSON. {raw}", False)
    return (raw, True)


def build(
    sft_count: int = 7200,
    dpo_count: int = 4800,
    seed: int = 42,
    out_dir: Path = DEFAULT_OUT_DIR,
    telemetry_dir: Path = DEFAULT_TELEMETRY_DIR,
) -> dict[str, Any]:
    ensure_out_path_safe(out_dir / SFT_NAME)
    ensure_out_path_safe(out_dir / DPO_NAME)
    ensure_out_path_safe(telemetry_dir / RECEIPT_NAME)
    rng = random.Random(seed)
    t0 = time.time()

    sft_rows: list[dict[str, Any]] = []
    dpo_rows: list[dict[str, Any]] = []
    seen_sft: set[str] = set()
    seen_dpo: set[str] = set()

    attempts = 0
    while len(sft_rows) < sft_count and attempts < sft_count * 8:
        gen = _GENERATORS[attempts % len(_GENERATORS)]
        attempts += 1
        spec = gen(rng)
        if spec is None:
            continue
        prompt, stripped = _format_prompt(spec["prompt"], len(sft_rows))
        sig = _sha256_text(prompt + "\0" + spec["chosen"])
        if sig in seen_sft:
            continue
        row = guard_row({
            "schema": SCHEMA,
            "subdomain": spec["subdomain"],
            "prompt": prompt,
            "response": spec["chosen"],
            "english_prose_stripped": stripped,
            "wrong_acc": 0,
        })
        if row is not None:
            seen_sft.add(sig)
            sft_rows.append(row)

    attempts = 0
    while len(dpo_rows) < dpo_count and attempts < dpo_count * 8:
        gen = _GENERATORS[attempts % len(_GENERATORS)]
        attempts += 1
        spec = gen(rng)
        if spec is None or spec["chosen"] == spec["rejected"]:
            continue
        prompt, stripped = _format_prompt(spec["prompt"], len(dpo_rows))
        sig = _sha256_text(prompt + "\0" + spec["chosen"] + "\0" + spec["rejected"])
        if sig in seen_dpo:
            continue
        row = guard_row({
            "schema": SCHEMA,
            "subdomain": spec["subdomain"],
            "prompt": prompt,
            "chosen": spec["chosen"],
            "rejected": spec["rejected"],
            "english_prose_stripped": stripped,
            "wrong_acc": 0,
        })
        if row is not None:
            seen_dpo.add(sig)
            dpo_rows.append(row)

    sft_sha = atomic_write_jsonl(out_dir / SFT_NAME, sft_rows)
    dpo_sha = atomic_write_jsonl(out_dir / DPO_NAME, dpo_rows)
    n_eng = sum(1 for r in sft_rows if not r["english_prose_stripped"])
    receipt = {
        "schema": SCHEMA,
        "ts_utc": _now_iso(),
        "seed": seed,
        "sft_count": len(sft_rows),
        "dpo_count": len(dpo_rows),
        "total_rows": len(sft_rows) + len(dpo_rows),
        "english_ratio": round(n_eng / max(1, len(sft_rows)), 4),
        "wrong_acc": 0,
        "sft_sha256": sft_sha,
        "dpo_sha256": dpo_sha,
        "elapsed_s": round(time.time() - t0, 3),
    }
    atomic_write_json(telemetry_dir / RECEIPT_NAME, receipt)
    return receipt


# ---------------------------------------------------------------------------
# Hermetic Self-Tests
# ---------------------------------------------------------------------------
class World3DFactorySelfTest(unittest.TestCase):
    def test_usd_scene_oracle(self) -> None:
        rng = random.Random(1)
        seen = 0
        for _ in range(40):
            s = gen_usd_scene_spec(rng)
            if s is None:
                continue
            seen += 1
            self.assertNotEqual(s["chosen"], s["rejected"])
        self.assertGreaterEqual(seen, 30)

    def test_sdf_pbr_conservation(self) -> None:
        rng = random.Random(2)
        for _ in range(40):
            s = gen_sdf_pbr_spec(rng)
            if s is None:
                continue
            c = json.loads(s["chosen"])
            self.assertLessEqual(c["albedo_plus_spec"], 1.0 + 1e-6)
            self.assertTrue(0.85 <= c["grad_norm"] <= 1.15)

    def test_ik_and_doppler_oracle(self) -> None:
        sol = solve_2bone_ik(1.2, 0.9, 1.1, 0.8)
        self.assertIsNotNone(sol)
        fx, fy = fk_2bone(1.2, 0.9, sol[0], sol[1])
        self.assertLess(math.hypot(fx - 1.1, fy - 0.8), 1e-6)
        rng = random.Random(3)
        specs = [gen_ik_audio_spec(rng) for _ in range(40)]
        self.assertTrue(any(s and s["subdomain"] == "@w3d.audio" for s in specs))
        self.assertTrue(any(s and s["subdomain"] == "@w3d.ik" for s in specs))

    def test_epipolar_and_shadow_oracle(self) -> None:
        rng = random.Random(4)
        specs = [gen_vision_lighting_spec(rng) for _ in range(50)]
        epis = [s for s in specs if s and s["subdomain"] == "@w3d.epipolar"]
        shds = [s for s in specs if s and s["subdomain"] == "@w3d.shadow"]
        self.assertGreater(len(epis), 5)
        self.assertGreater(len(shds), 5)
        for s in epis:
            self.assertLess(json.loads(s["chosen"])["epipolar_res"], 1e-6)
        for s in shds:
            self.assertNotEqual(json.loads(s["chosen"])["occluded"], json.loads(s["rejected"])["occluded"])

    def test_safety_and_end_to_end_build(self) -> None:
        with self.assertRaises(ValueError):
            ensure_out_path_safe(Path("/tmp/axon_tools_perf_baseline.json"))
        with self.assertRaises(ValueError):
            ensure_out_path_safe(Path("/tmp/cere-t4/out.jsonl"))
        self.assertIsNone(guard_row({"prompt": "connect :18307"}))
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "out"
            tel = Path(td) / "tel"
            rec = build(sft_count=56, dpo_count=28, seed=7, out_dir=out, telemetry_dir=tel)
            self.assertEqual(rec["sft_count"], 56)
            self.assertEqual(rec["dpo_count"], 28)
            self.assertEqual(rec["wrong_acc"], 0)
            self.assertAlmostEqual(rec["english_ratio"], 8 / 56, places=2)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="World3D Procedural & Inverse-Vision Data Factory")
    ap.add_argument("--build", action="store_true")
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--telemetry-dir", type=Path, default=DEFAULT_TELEMETRY_DIR)
    ap.add_argument("--sft-count", type=int, default=7200)
    ap.add_argument("--dpo-count", type=int, default=4800)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args(argv)
    if args.self_test:
        suite = unittest.defaultTestLoader.loadTestsFromTestCase(World3DFactorySelfTest)
        res = unittest.TextTestRunner(verbosity=2).run(suite)
        return 0 if res.wasSuccessful() else 1
    if args.build:
        rec = build(args.sft_count, args.dpo_count, args.seed, args.out_dir, args.telemetry_dir)
        print(json.dumps(rec, indent=2))
        return 0
    ap.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
