#!/usr/bin/env python3
"""Phase C4 Python Front-End: Declarative `clay` World Grammar IR Compiler.

Zero Node.js runtime required:
  - Validates declarative `clay` World Grammar IR (`cerebuild.clay_world_grammar.v1`)
    with primitives (`sd.sphere`, `sd.ellipsoid`, `sd.capsule`, `sd.box`, `sd.torus`)
    and smooth CSG/sculpt ops (`op.union`, `op.blend`, `op.carve`, `op.intersect`,
    `op.translate`, `op.squash`, `op.handmade`).
  - Evaluates 3D SDF fields via vectorized NumPy matching `crates/axon-gfx/src/clay_sdf.rs`.
  - Extracts outward-wound Surface Nets meshes with tetrahedral analytic normals,
    procedural fingerprint-whorl normal perturbation (`sin(whorl * freq)`),
    directional SDF AO shading, `CBG2` binary packaging, and glTF 2.0 `.glb` export.
  - Lowers `clay` World Grammar ASTs to Phase C2 `claywasm.js` AST format for differential
    parity verification against `cerebuild_clay_wasm_glb_sculptor.py`.
"""
from __future__ import annotations

import argparse
import json
import math
import struct
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np

SCHEMA = "cerebuild.clay_world_grammar.v1"
CBG2_MAGIC = b"CBG2"
GLB_MAGIC = b"glTF"
GLB_VERSION = 2
CHUNK_JSON = 0x4E4F534A
CHUNK_BIN = 0x004E4942

VALID_OPS = frozenset(
    {
        "sd.sphere",
        "sd.ellipsoid",
        "sd.capsule",
        "sd.box",
        "sd.torus",
        "op.union",
        "op.blend",
        "op.carve",
        "op.intersect",
        "op.translate",
        "op.squash",
        "op.handmade",
    }
)


# ─── Grammar Validation ───────────────────────────────────────────────────────

def _is_finite_num(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v))


def _is_vec3(v: Any) -> bool:
    return isinstance(v, (list, tuple)) and len(v) == 3 and all(_is_finite_num(x) for x in v)


def validate_clay_grammar(ir: dict[str, Any]) -> dict[str, Any]:
    """Validate a declarative `clay` World Grammar IR payload."""
    errors: list[str] = []
    ops_used: set[str] = set()
    node_count = 0

    if not isinstance(ir, dict):
        return {"ok": False, "node_count": 0, "ops_used": [], "errors": ["ir_not_dict"]}

    bmin = ir.get("bounds_min")
    bmax = ir.get("bounds_max")
    cell = ir.get("cell_size", 0.12)
    if not _is_vec3(bmin) or not _is_vec3(bmax):
        errors.append("invalid_bounds_vec3")
    else:
        for i in range(3):
            if float(bmax[i]) <= float(bmin[i]):
                errors.append(f"bounds_non_positive_axis_{i}")
    if not _is_finite_num(cell) or float(cell) <= 0.0:
        errors.append("invalid_cell_size")

    def _walk(node: Any, path: str) -> None:
        nonlocal node_count
        if not isinstance(node, dict):
            errors.append(f"{path}:not_dict")
            return
        node_count += 1
        op = node.get("op")
        if op not in VALID_OPS:
            errors.append(f"{path}:unknown_op:{op}")
            return
        ops_used.add(op)

        if op == "sd.sphere":
            if not _is_vec3(node.get("center")) or not _is_finite_num(node.get("r")) or float(node["r"]) <= 0.0:
                errors.append(f"{path}:bad_sphere")
        elif op == "sd.ellipsoid":
            if not _is_vec3(node.get("center")) or not _is_vec3(node.get("radii")) or any(float(r) <= 0.0 for r in node["radii"]):
                errors.append(f"{path}:bad_ellipsoid")
        elif op == "sd.capsule":
            if (
                not _is_vec3(node.get("a"))
                or not _is_vec3(node.get("b"))
                or not _is_finite_num(node.get("ra"))
                or float(node["ra"]) <= 0.0
                or not _is_finite_num(node.get("rb", node.get("ra")))
                or float(node.get("rb", node["ra"])) <= 0.0
            ):
                errors.append(f"{path}:bad_capsule")
        elif op == "sd.box":
            if not _is_vec3(node.get("center")) or not _is_vec3(node.get("half_extents")) or not _is_finite_num(node.get("r", 0.0)):
                errors.append(f"{path}:bad_box")
        elif op == "sd.torus":
            if not _is_vec3(node.get("center")) or not _is_finite_num(node.get("major_r")) or not _is_finite_num(node.get("minor_r")):
                errors.append(f"{path}:bad_torus")
        elif op in ("op.union", "op.blend"):
            if op == "op.blend" and (not _is_finite_num(node.get("k")) or float(node["k"]) < 0.0):
                errors.append(f"{path}:bad_blend_k")
            ch = node.get("children")
            if not isinstance(ch, list) or not ch:
                errors.append(f"{path}:empty_children")
            else:
                for idx, c in enumerate(ch):
                    _walk(c, f"{path}.children[{idx}]")
        elif op in ("op.carve", "op.intersect"):
            if op == "op.carve" and (not _is_finite_num(node.get("k", 0.05)) or float(node.get("k", 0.05)) < 0.0):
                errors.append(f"{path}:bad_carve_k")
            _walk(node.get("a"), f"{path}.a")
            _walk(node.get("b"), f"{path}.b")
        elif op == "op.translate":
            if not _is_vec3(node.get("offset")):
                errors.append(f"{path}:bad_translate_offset")
            _walk(node.get("child"), f"{path}.child")
        elif op == "op.squash":
            if not _is_finite_num(node.get("amount")) or not _is_finite_num(node.get("y0", 0.0)):
                errors.append(f"{path}:bad_squash")
            _walk(node.get("child"), f"{path}.child")
        elif op == "op.handmade":
            if not _is_finite_num(node.get("amp")) or not _is_finite_num(node.get("freq")) or not isinstance(node.get("seed", 42), int):
                errors.append(f"{path}:bad_handmade")
            _walk(node.get("child"), f"{path}.child")

    _walk(ir.get("root"), "root")
    return {
        "ok": len(errors) == 0,
        "node_count": node_count,
        "ops_used": sorted(ops_used),
        "errors": errors,
    }


# ─── Vectorized NumPy SDF Evaluator (mirrors crates/axon-gfx/src/clay_sdf.rs) ─

def _smin_poly(a: np.ndarray, b: np.ndarray, k: float) -> np.ndarray:
    if k <= 1e-5:
        return np.minimum(a, b)
    h = np.maximum(k - np.abs(a - b), 0.0) / float(k)
    return np.minimum(a, b) - h * h * float(k) * 0.25


def _hash3_np(ix: np.ndarray, iy: np.ndarray, iz: np.ndarray, seed: int) -> np.ndarray:
    u32 = np.uint32
    h = (
        (ix.astype(np.int64).astype(u32) * u32(374761393))
        ^ (iy.astype(np.int64).astype(u32) * u32(668265263))
        ^ (iz.astype(np.int64).astype(u32) * u32(1274126177))
        ^ u32((int(seed) * 974634211) & 0xFFFFFFFF)
    )
    h = h ^ (h >> u32(13))
    h = h * u32(1274126177)
    h = h ^ (h >> u32(16))
    return (h & u32(0xFFFF)).astype(np.float32) / np.float32(65535.0)


def _value_noise_np(x: np.ndarray, y: np.ndarray, z: np.ndarray, seed: int) -> np.ndarray:
    x0 = np.floor(x).astype(np.int32)
    y0 = np.floor(y).astype(np.int32)
    z0 = np.floor(z).astype(np.int32)
    fx = (x - x0).astype(np.float32)
    fy = (y - y0).astype(np.float32)
    fz = (z - z0).astype(np.float32)
    sx = fx * fx * (3.0 - 2.0 * fx)
    sy = fy * fy * (3.0 - 2.0 * fy)
    sz = fz * fz * (3.0 - 2.0 * fz)

    acc = np.zeros_like(fx, dtype=np.float32)
    for dx, wx in ((0, 1.0 - sx), (1, sx)):
        for dy, wy in ((0, 1.0 - sy), (1, sy)):
            wxy = wx * wy
            for dz, wz in ((0, 1.0 - sz), (1, sz)):
                acc += _hash3_np(x0 + dx, y0 + dy, z0 + dz, seed) * (wxy * wz)
    return acc


def eval_sdf_grid(
    node: dict[str, Any], xs: np.ndarray, ys: np.ndarray, zs: np.ndarray
) -> np.ndarray:
    """Evaluate a declarative `clay` World Grammar node on arbitrary broadcastable float32 arrays."""
    op = node["op"]
    if op == "sd.sphere":
        cx, cy, cz = (float(v) for v in node["center"])
        r = float(node["r"])
        return np.sqrt((xs - cx) ** 2 + (ys - cy) ** 2 + (zs - cz) ** 2) - r

    if op == "sd.ellipsoid":
        cx, cy, cz = (float(v) for v in node["center"])
        rx, ry, rz = (max(abs(float(v)), 1e-5) for v in node["radii"])
        qx = (xs - cx) / rx
        qy = (ys - cy) / ry
        qz = (zs - cz) / rz
        k0 = np.sqrt(qx * qx + qy * qy + qz * qz)
        k1 = np.maximum(np.sqrt((qx / rx) ** 2 + (qy / ry) ** 2 + (qz / rz) ** 2), 1e-6)
        return np.where(k0 <= 1e-6, -min(rx, ry, rz), k0 * (k0 - 1.0) / k1).astype(np.float32)

    if op == "sd.capsule":
        ax, ay, az = (float(v) for v in node["a"])
        bx, by, bz = (float(v) for v in node["b"])
        ra = float(node["ra"])
        rb = float(node.get("rb", ra))
        bax, bay, baz = bx - ax, by - ay, bz - az
        bb2 = max(bax * bax + bay * bay + baz * baz, 1e-12)
        pax, pay, paz = xs - ax, ys - ay, zs - az
        h = np.clip((pax * bax + pay * bay + paz * baz) / bb2, 0.0, 1.0)
        qx = pax - bax * h
        qy = pay - bay * h
        qz = paz - baz * h
        return (np.sqrt(qx * qx + qy * qy + qz * qz) - (ra + (rb - ra) * h)).astype(np.float32)

    if op == "sd.box":
        cx, cy, cz = (float(v) for v in node["center"])
        hx, hy, hz = (float(v) for v in node["half_extents"])
        r = float(node.get("r", 0.0))
        qx = np.abs(xs - cx) - hx
        qy = np.abs(ys - cy) - hy
        qz = np.abs(zs - cz) - hz
        outside = np.sqrt(np.maximum(qx, 0.0) ** 2 + np.maximum(qy, 0.0) ** 2 + np.maximum(qz, 0.0) ** 2)
        inside = np.minimum(np.maximum(np.maximum(qx, qy), qz), 0.0)
        return (outside + inside - r).astype(np.float32)

    if op == "sd.torus":
        cx, cy, cz = (float(v) for v in node["center"])
        major_r = float(node["major_r"])
        minor_r = float(node["minor_r"])
        qx = xs - cx
        qy = ys - cy
        qz = zs - cz
        ring = np.hypot(qx, qz) - major_r
        return (np.hypot(ring, qy) - minor_r).astype(np.float32)

    if op == "op.union":
        acc = eval_sdf_grid(node["children"][0], xs, ys, zs)
        for ch in node["children"][1:]:
            acc = np.minimum(acc, eval_sdf_grid(ch, xs, ys, zs))
        return acc.astype(np.float32)

    if op == "op.blend":
        k = float(node["k"])
        acc = eval_sdf_grid(node["children"][0], xs, ys, zs)
        for ch in node["children"][1:]:
            acc = _smin_poly(acc, eval_sdf_grid(ch, xs, ys, zs), k)
        return acc.astype(np.float32)

    if op == "op.carve":
        k = float(node.get("k", 0.05))
        da = eval_sdf_grid(node["a"], xs, ys, zs)
        db = eval_sdf_grid(node["b"], xs, ys, zs)
        return (-_smin_poly(-da, db, k)).astype(np.float32)

    if op == "op.intersect":
        da = eval_sdf_grid(node["a"], xs, ys, zs)
        db = eval_sdf_grid(node["b"], xs, ys, zs)
        return np.maximum(da, db).astype(np.float32)

    if op == "op.translate":
        ox, oy, oz = (float(v) for v in node["offset"])
        return eval_sdf_grid(node["child"], xs - ox, ys - oy, zs - oz)

    if op == "op.squash":
        sy = max(0.55, min(1.65, 1.0 + float(node["amount"])))
        sxz = 1.0 / math.sqrt(sy)
        y0 = float(node.get("y0", 0.0))
        d = eval_sdf_grid(node["child"], xs / sxz, y0 + (ys - y0) / sy, zs / sxz)
        return (d * min(sxz, sy)).astype(np.float32)

    if op == "op.handmade":
        amp = float(node["amp"])
        freq = float(node["freq"])
        seed = int(node.get("seed", 42))
        base = eval_sdf_grid(node["child"], xs, ys, zs)
        n = _value_noise_np(xs * freq, ys * freq, zs * freq, seed) - np.float32(0.5)
        return (base + np.float32(amp * 2.0) * n).astype(np.float32)

    raise ValueError(f"Unsupported clay grammar op: {op}")


# ─── Surface Nets Mesher + CBG2 + GLB Export (Zero Node.js) ───────────────────

def _grad_normals(
    root: dict[str, Any], pts: np.ndarray, eps: float, whorl_freq: float
) -> np.ndarray:
    px, py, pz = pts[:, 0], pts[:, 1], pts[:, 2]
    d0 = eval_sdf_grid(root, px + eps, py - eps, pz - eps)
    d1 = eval_sdf_grid(root, px - eps, py - eps, pz + eps)
    d2 = eval_sdf_grid(root, px - eps, py + eps, pz - eps)
    d3 = eval_sdf_grid(root, px + eps, py + eps, pz + eps)
    gx = d0 - d1 - d2 + d3
    gy = -d0 - d1 + d2 + d3
    gz = -d0 + d1 - d2 + d3
    g = np.stack([gx, gy, gz], axis=1).astype(np.float32)
    gl = np.linalg.norm(g, axis=1, keepdims=True)
    n = np.where(gl > 1e-8, g / np.maximum(gl, 1e-8), np.array([[0.0, 1.0, 0.0]], dtype=np.float32))
    if abs(whorl_freq) > 1e-5:
        whorl = np.hypot(px * 1.7 + 0.13, pz * 1.7 - 0.09) + 0.35 * py
        pert = np.sin(whorl * whorl_freq).astype(np.float32)[:, None] * np.float32(0.04)
        ax = np.zeros_like(n)
        abs_n = np.abs(n)
        pick_x = (abs_n[:, 0] < abs_n[:, 1]) & (abs_n[:, 0] < abs_n[:, 2])
        pick_y = (~pick_x) & (abs_n[:, 1] < abs_n[:, 2])
        pick_z = (~pick_x) & (~pick_y)
        ax[pick_x, 0] = 1.0
        ax[pick_y, 1] = 1.0
        ax[pick_z, 2] = 1.0
        proj = np.sum(ax * n, axis=1, keepdims=True)
        tang = ax - n * proj
        tl = np.linalg.norm(tang, axis=1, keepdims=True)
        tang = np.where(tl > 1e-6, tang / np.maximum(tl, 1e-6), 0.0)
        n = n + tang * pert
        nl = np.linalg.norm(n, axis=1, keepdims=True)
        n = np.where(nl > 1e-8, n / np.maximum(nl, 1e-8), np.array([[0.0, 1.0, 0.0]], dtype=np.float32))
    return n.astype(np.float32)


def _compute_ao(root: dict[str, Any], pts: np.ndarray, nrms: np.ndarray, reach: float) -> np.ndarray:
    occ = np.zeros(len(pts), dtype=np.float32)
    for i in range(1, 6):
        t = float(reach) * (i / 5.0)
        q = pts + nrms * t
        d = eval_sdf_grid(root, q[:, 0], q[:, 1], q[:, 2])
        occ += np.clip((t - d) / t, 0.0, 1.0) * (1.0 - i / 6.0)
    return np.clip(1.0 - occ * 0.55, 0.25, 1.0).astype(np.float32)


def _serialize_cbg2(
    verts: np.ndarray, nrms: np.ndarray, cols: np.ndarray, indices: np.ndarray
) -> bytes:
    """Serialize compiled mesh into CereBuild CBG2 binary format matching `cerebuild.rs`."""
    v_cnt = len(verts)
    i_cnt = len(indices)
    m_cnt = 1 if i_cnt > 0 else 0
    p_cnt = 0
    buf = bytearray()
    buf.extend(CBG2_MAGIC)
    buf.extend(struct.pack("<IIII", v_cnt, i_cnt, m_cnt, p_cnt))
    # Vertex3D layout: position[3], normal[3], color[3], uv2[2] = 11 float32s (44 bytes)
    v_pack = np.empty((v_cnt, 11), dtype=np.float32)
    if v_cnt > 0:
        v_pack[:, 0:3] = verts
        v_pack[:, 3:6] = nrms
        v_pack[:, 6:9] = cols
        v_pack[:, 9:11] = 0.125
    buf.extend(v_pack.tobytes())
    buf.extend(indices.astype(np.uint32).tobytes())
    if m_cnt == 1:
        center = verts.mean(axis=0) if v_cnt > 0 else np.zeros(3, dtype=np.float32)
        radius = float(np.linalg.norm(verts - center, axis=1).max()) if v_cnt > 0 else 0.0
        buf.extend(
            struct.pack(
                "<IIffffffff",
                0,
                i_cnt,
                float(center[0]),
                float(center[1]),
                float(center[2]),
                radius,
                0.0,
                1.0,
                0.0,
                -1.0,
            )
        )
    return bytes(buf)


def compile_clay_grammar_to_mesh(ir: dict[str, Any]) -> dict[str, Any]:
    """Compile a declarative `clay` World Grammar IR directly into a Surface Nets mesh + CBG2."""
    t0 = time.perf_counter()
    chk = validate_clay_grammar(ir)
    if not chk["ok"]:
        raise ValueError(f"Invalid clay grammar IR: {chk['errors']}")

    bmin = np.array(ir["bounds_min"], dtype=np.float32)
    bmax = np.array(ir["bounds_max"], dtype=np.float32)
    cs = float(ir.get("cell_size", 0.12))
    base_col = np.array(ir.get("base_color", [0.87, 0.54, 0.36]), dtype=np.float32)
    whorl_freq = float(ir.get("fingerprint_whorl_freq", 95.0))
    root = ir["root"]

    nx = max(2, min(96, int(math.ceil(float(bmax[0] - bmin[0]) / cs))))
    ny = max(2, min(96, int(math.ceil(float(bmax[1] - bmin[1]) / cs))))
    nz = max(2, min(96, int(math.ceil(float(bmax[2] - bmin[2]) / cs))))

    gx = bmin[0] + np.arange(nx + 1, dtype=np.float32) * cs
    gy = bmin[1] + np.arange(ny + 1, dtype=np.float32) * cs
    gz = bmin[2] + np.arange(nz + 1, dtype=np.float32) * cs
    XX, YY, ZZ = np.meshgrid(gx, gy, gz, indexing="ij")
    field = eval_sdf_grid(root, XX, YY, ZZ)

    # Identify active cells (at least one inside corner and one outside corner)
    c000 = field[:-1, :-1, :-1] < 0.0
    c100 = field[1:, :-1, :-1] < 0.0
    c010 = field[:-1, 1:, :-1] < 0.0
    c110 = field[1:, 1:, :-1] < 0.0
    c001 = field[:-1, :-1, 1:] < 0.0
    c101 = field[1:, :-1, 1:] < 0.0
    c011 = field[:-1, 1:, 1:] < 0.0
    c111 = field[1:, 1:, 1:] < 0.0
    cnt_in = (
        c000.astype(np.uint8) + c100 + c010 + c110 + c001 + c101 + c011 + c111
    )
    active_mask = (cnt_in > 0) & (cnt_in < 8)
    ai, aj, ak = np.nonzero(active_mask)
    dual_id = np.full((nx, ny, nz), -1, dtype=np.int32)
    n_verts = len(ai)
    dual_id[ai, aj, ak] = np.arange(n_verts, dtype=np.int32)

    corners = (
        (0, 0, 0), (1, 0, 0), (0, 1, 0), (1, 1, 0),
        (0, 0, 1), (1, 0, 1), (0, 1, 1), (1, 1, 1),
    )
    edges = (
        (0, 1), (0, 2), (0, 4), (1, 3), (1, 5), (2, 3),
        (2, 6), (3, 7), (4, 5), (4, 6), (5, 7), (6, 7),
    )
    pos_sum = np.zeros((n_verts, 3), dtype=np.float32)
    cross_cnt = np.zeros(n_verts, dtype=np.float32)
    for a_idx, b_idx in edges:
        ca = corners[a_idx]
        cb = corners[b_idx]
        da = field[ai + ca[0], aj + ca[1], ak + ca[2]]
        db = field[ai + cb[0], aj + cb[1], ak + cb[2]]
        m = (da < 0.0) != (db < 0.0)
        if not np.any(m):
            continue
        denom = da[m] - db[m]
        t = np.where(np.abs(denom) > 1e-8, np.clip(da[m] / np.where(np.abs(denom) > 1e-8, denom, 1.0), 0.0, 1.0), 0.5)
        pos_sum[m, 0] += bmin[0] + ((ai[m] + ca[0]) + (cb[0] - ca[0]) * t) * cs
        pos_sum[m, 1] += bmin[1] + ((aj[m] + ca[1]) + (cb[1] - ca[1]) * t) * cs
        pos_sum[m, 2] += bmin[2] + ((ak[m] + ca[2]) + (cb[2] - ca[2]) * t) * cs
        cross_cnt[m] += 1.0

    verts = pos_sum / np.maximum(cross_cnt[:, None], 1.0)
    eps = max(cs * 0.25, 1e-4)
    if n_verts > 0:
        g_nrm = _grad_normals(root, verts, eps, 0.0)
        d_cur = np.clip(eval_sdf_grid(root, verts[:, 0], verts[:, 1], verts[:, 2]), -cs * 0.45, cs * 0.45)
        verts = (verts - g_nrm * d_cur[:, None]).astype(np.float32)
        normals = _grad_normals(root, verts, eps, whorl_freq)
        ao = _compute_ao(root, verts, normals, cs * 3.0)
        shade = (0.58 + 0.42 * ao)[:, None]
        colors = np.clip(base_col[None, :] * shade, 0.0, 1.0).astype(np.float32)
    else:
        normals = np.zeros((0, 3), dtype=np.float32)
        colors = np.zeros((0, 3), dtype=np.float32)

    tri_chunks: list[np.ndarray] = []

    def _emit_axis_quads(v0: np.ndarray, v1: np.ndarray, v2: np.ndarray, v3: np.ndarray, hint: np.ndarray) -> None:
        valid = (v0 >= 0) & (v1 >= 0) & (v2 >= 0) & (v3 >= 0)
        if not np.any(valid):
            return
        q0, q1, q2, q3 = v0[valid], v1[valid], v2[valid], v3[valid]
        h = hint[valid]
        fn = np.cross(verts[q1] - verts[q0], verts[q2] - verts[q0])
        flip = np.sum(fn * h, axis=1) < 0.0
        t1 = np.where(flip[:, None], np.stack([q0, q2, q1], axis=1), np.stack([q0, q1, q2], axis=1))
        t2 = np.where(flip[:, None], np.stack([q0, q3, q2], axis=1), np.stack([q0, q2, q3], axis=1))
        tri_chunks.append(t1.reshape(-1).astype(np.uint32))
        tri_chunks.append(t2.reshape(-1).astype(np.uint32))

    # X-axis crossing edges
    dx0 = field[:-1, 1:-1, 1:-1] < 0.0
    dx1 = field[1:, 1:-1, 1:-1] < 0.0
    ex = np.nonzero(dx0 != dx1)
    if len(ex[0]) > 0:
        ei, ej, ek = ex[0], ex[1] + 1, ex[2] + 1
        hint_x = np.zeros((len(ei), 3), dtype=np.float32)
        hint_x[:, 0] = np.where(dx0[ex], 1.0, -1.0)
        _emit_axis_quads(
            dual_id[ei, ej - 1, ek - 1],
            dual_id[ei, ej, ek - 1],
            dual_id[ei, ej, ek],
            dual_id[ei, ej - 1, ek],
            hint_x,
        )

    # Y-axis crossing edges
    dy0 = field[1:-1, :-1, 1:-1] < 0.0
    dy1 = field[1:-1, 1:, 1:-1] < 0.0
    ey = np.nonzero(dy0 != dy1)
    if len(ey[0]) > 0:
        ei, ej, ek = ey[0] + 1, ey[1], ey[2] + 1
        hint_y = np.zeros((len(ei), 3), dtype=np.float32)
        hint_y[:, 1] = np.where(dy0[ey], 1.0, -1.0)
        _emit_axis_quads(
            dual_id[ei - 1, ej, ek - 1],
            dual_id[ei - 1, ej, ek],
            dual_id[ei, ej, ek],
            dual_id[ei, ej, ek - 1],
            hint_y,
        )

    # Z-axis crossing edges
    dz0 = field[1:-1, 1:-1, :-1] < 0.0
    dz1 = field[1:-1, 1:-1, 1:] < 0.0
    ez = np.nonzero(dz0 != dz1)
    if len(ez[0]) > 0:
        ei, ej, ek = ez[0] + 1, ez[1] + 1, ez[2]
        hint_z = np.zeros((len(ei), 3), dtype=np.float32)
        hint_z[:, 2] = np.where(dz0[ez], 1.0, -1.0)
        _emit_axis_quads(
            dual_id[ei - 1, ej - 1, ek],
            dual_id[ei, ej - 1, ek],
            dual_id[ei, ej, ek],
            dual_id[ei - 1, ej, ek],
            hint_z,
        )

    indices = np.concatenate(tri_chunks) if tri_chunks else np.zeros(0, dtype=np.uint32)
    cbg2_bytes = _serialize_cbg2(verts, normals, colors, indices)
    return {
        "schema": SCHEMA,
        "ok": True,
        "vertices": verts,
        "normals": normals,
        "colors": colors,
        "indices": indices,
        "vertex_count": int(len(verts)),
        "triangle_count": int(len(indices) // 3),
        "compile_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        "cbg2_bytes": cbg2_bytes,
    }


def export_mesh_to_glb(
    mesh: dict[str, Any],
    out_glb: str | Path,
    *,
    base_color_rgb: tuple[float, float, float] = (1.0, 1.0, 1.0),
    roughness: float = 0.82,
    mesh_name: str = "clay_grammar_mesh",
) -> dict[str, Any]:
    """Export a compiled Surface Nets mesh dict directly to glTF 2.0 `.glb`."""
    verts = np.asarray(mesh["vertices"], dtype=np.float32)
    nrms = np.asarray(mesh["normals"], dtype=np.float32)
    cols = np.asarray(mesh["colors"], dtype=np.float32)
    indices = np.asarray(mesh["indices"], dtype=np.uint32)
    v_count = int(len(verts))
    i_count = int(len(indices))
    if v_count == 0 or i_count == 0:
        raise ValueError("Cannot export empty mesh to GLB")

    pos_bytes = verts.tobytes()
    nrm_bytes = nrms.tobytes()
    col_bytes = cols.tobytes()
    idx_bytes = indices.tobytes()
    parts = [pos_bytes, nrm_bytes, col_bytes, idx_bytes]
    offsets: list[int] = []
    cur = 0
    for p in parts:
        offsets.append(cur)
        cur += len(p)
    bin_blob = b"".join(parts)
    if len(bin_blob) % 4:
        bin_blob += b"\x00" * (4 - (len(bin_blob) % 4))

    doc = {
        "asset": {"version": "2.0", "generator": SCHEMA},
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": [{"mesh": 0, "name": mesh_name}],
        "materials": [
            {
                "name": f"{mesh_name}_clay",
                "pbrMetallicRoughness": {
                    "baseColorFactor": [float(base_color_rgb[0]), float(base_color_rgb[1]), float(base_color_rgb[2]), 1.0],
                    "metallicFactor": 0.0,
                    "roughnessFactor": float(roughness),
                },
                "doubleSided": False,
            }
        ],
        "buffers": [{"byteLength": len(bin_blob)}],
        "bufferViews": [
            {"buffer": 0, "byteOffset": offsets[0], "byteLength": len(pos_bytes), "target": 34962},
            {"buffer": 0, "byteOffset": offsets[1], "byteLength": len(nrm_bytes), "target": 34962},
            {"buffer": 0, "byteOffset": offsets[2], "byteLength": len(col_bytes), "target": 34962},
            {"buffer": 0, "byteOffset": offsets[3], "byteLength": len(idx_bytes), "target": 34963},
        ],
        "accessors": [
            {
                "bufferView": 0,
                "componentType": 5126,
                "count": v_count,
                "type": "VEC3",
                "min": [round(float(x), 6) for x in verts.min(axis=0)],
                "max": [round(float(x), 6) for x in verts.max(axis=0)],
            },
            {"bufferView": 1, "componentType": 5126, "count": v_count, "type": "VEC3"},
            {"bufferView": 2, "componentType": 5126, "count": v_count, "type": "VEC3"},
            {"bufferView": 3, "componentType": 5125, "count": i_count, "type": "SCALAR"},
        ],
        "meshes": [
            {
                "name": mesh_name,
                "primitives": [
                    {
                        "attributes": {"POSITION": 0, "NORMAL": 1, "COLOR_0": 2},
                        "indices": 3,
                        "material": 0,
                        "mode": 4,
                    }
                ],
            }
        ],
    }
    json_bytes = json.dumps(doc, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    if len(json_bytes) % 4:
        json_bytes += b" " * (4 - (len(json_bytes) % 4))
    total_len = 12 + 8 + len(json_bytes) + 8 + len(bin_blob)
    glb = (
        struct.pack("<4sII", GLB_MAGIC, GLB_VERSION, total_len)
        + struct.pack("<II", len(json_bytes), CHUNK_JSON)
        + json_bytes
        + struct.pack("<II", len(bin_blob), CHUNK_BIN)
        + bin_blob
    )
    out_p = Path(out_glb)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_bytes(glb)
    return {
        "ok": True,
        "out_glb": str(out_p),
        "glb_bytes": len(glb),
        "vertices": v_count,
        "triangles": i_count // 3,
    }


def lower_grammar_to_claywasm_ast(node: dict[str, Any]) -> dict[str, Any]:
    """Lower a C4 declarative `clay` World Grammar AST into Phase C2 `claywasm.js` AST."""
    op = node["op"]
    if op == "sd.sphere":
        cx, cy, cz = (float(v) for v in node["center"])
        return {"t": "sphere", "cx": cx, "cy": cy, "cz": cz, "r": float(node["r"])}
    if op == "sd.ellipsoid":
        cx, cy, cz = (float(v) for v in node["center"])
        rx, ry, rz = (float(v) for v in node["radii"])
        return {"t": "ellipsoid", "cx": cx, "cy": cy, "cz": cz, "rx": rx, "ry": ry, "rz": rz, "rMin": min(rx, ry, rz)}
    if op == "sd.capsule":
        a, b = node["a"], node["b"]
        ax, ay, az = float(a[0]), float(a[1]), float(a[2])
        bax, bay, baz = float(b[0]) - ax, float(b[1]) - ay, float(b[2]) - az
        ra = float(node["ra"])
        rb = float(node.get("rb", ra))
        return {"t": "capsule", "ax": ax, "ay": ay, "az": az, "bax": bax, "bay": bay, "baz": baz, "bb2": bax*bax + bay*bay + baz*baz, "ra": ra, "dr": rb - ra}
    if op == "sd.box":
        cx, cy, cz = (float(v) for v in node["center"])
        hx, hy, hz = (float(v) for v in node["half_extents"])
        return {"t": "box", "cx": cx, "cy": cy, "cz": cz, "hx": hx, "hy": hy, "hz": hz, "r": float(node.get("r", 0.05))}
    if op == "sd.torus":
        cx, cy, cz = (float(v) for v in node["center"])
        return {"t": "torus", "cx": cx, "cy": cy, "cz": cz, "R": float(node["major_r"]), "r": float(node["minor_r"])}
    if op == "op.union":
        return {"t": "union", "ch": [lower_grammar_to_claywasm_ast(c) for c in node["children"]]}
    if op == "op.blend":
        return {"t": "blend", "k": float(node["k"]), "ch": [lower_grammar_to_claywasm_ast(c) for c in node["children"]]}
    if op == "op.carve":
        return {"t": "carve", "k": float(node.get("k", 0.05)), "a": lower_grammar_to_claywasm_ast(node["a"]), "b": lower_grammar_to_claywasm_ast(node["b"])}
    if op == "op.intersect":
        return {"t": "intersect", "a": lower_grammar_to_claywasm_ast(node["a"]), "b": lower_grammar_to_claywasm_ast(node["b"])}
    if op == "op.translate":
        ox, oy, oz = (float(v) for v in node["offset"])
        return {"t": "move", "dx": ox, "dy": oy, "dz": oz, "ch": lower_grammar_to_claywasm_ast(node["child"])}
    if op == "op.squash":
        sy = max(0.55, min(1.65, 1.0 + float(node["amount"])))
        sxz = 1.0 / math.sqrt(sy)
        return {"t": "squash", "sx": sxz, "sy": sy, "y0": float(node.get("y0", 0.0)), "m": min(sxz, sy), "ch": lower_grammar_to_claywasm_ast(node["child"])}
    if op == "op.handmade":
        return {
            "t": "handmade",
            "ch": lower_grammar_to_claywasm_ast(node["child"]),
            "s": float(node["freq"]),
            "amount": float(node["amp"]),
            "seed": int(node.get("seed", 42)),
            "dentSize": 0.22,
            "cuts": [],
            "pres": [],
        }
    raise ValueError(f"Cannot lower op: {op}")


# ─── Built-in Declarative `clay` World Grammar Presets ────────────────────────

CLAY_WORLD_GRAMMAR_PRESETS: dict[str, dict[str, Any]] = {
    "clay_diorama_totem": {
        "schema": SCHEMA,
        "bounds_min": [-1.10, -0.10, -1.05],
        "bounds_max": [1.10, 2.40, 1.05],
        "cell_size": 0.14,
        "base_color": [0.87, 0.52, 0.34],
        "fingerprint_whorl_freq": 95.0,
        "root": {
            "op": "op.handmade",
            "amp": 0.016,
            "freq": 3.8,
            "seed": 101,
            "child": {
                "op": "op.carve",
                "k": 0.06,
                "a": {
                    "op": "op.blend",
                    "k": 0.20,
                    "children": [
                        {"op": "sd.box", "center": [0.0, 0.72, 0.0], "half_extents": [0.56, 0.66, 0.48], "r": 0.14},
                        {"op": "sd.ellipsoid", "center": [0.0, 1.56, 0.0], "radii": [0.88, 0.46, 0.82]},
                        {"op": "sd.capsule", "a": [0.36, 1.66, -0.18], "b": [0.40, 2.15, -0.18], "ra": 0.14, "rb": 0.11},
                        {"op": "sd.torus", "center": [0.0, 0.08, 0.0], "major_r": 0.62, "minor_r": 0.12},
                    ],
                },
                "b": {"op": "sd.capsule", "a": [0.0, 0.26, 0.44], "b": [0.0, 0.66, 0.44], "ra": 0.21, "rb": 0.19},
            },
        },
    },
    "clay_hero_figurine": {
        "schema": SCHEMA,
        "bounds_min": [-0.66, -0.08, -0.46],
        "bounds_max": [0.66, 2.02, 0.46],
        "cell_size": 0.11,
        "base_color": [0.90, 0.64, 0.46],
        "fingerprint_whorl_freq": 95.0,
        "root": {
            "op": "op.squash",
            "amount": 0.08,
            "y0": 0.0,
            "child": {
                "op": "op.handmade",
                "amp": 0.012,
                "freq": 4.5,
                "seed": 2026,
                "child": {
                    "op": "op.blend",
                    "k": 0.12,
                    "children": [
                        {"op": "sd.capsule", "a": [0.0, 0.56, 0.0], "b": [0.0, 1.08, 0.0], "ra": 0.28, "rb": 0.24},
                        {"op": "sd.ellipsoid", "center": [0.0, 1.48, 0.02], "radii": [0.28, 0.26, 0.26]},
                        {"op": "sd.ellipsoid", "center": [0.0, 1.72, -0.02], "radii": [0.31, 0.11, 0.30]},
                        {"op": "sd.capsule", "a": [-0.14, 0.12, 0.0], "b": [-0.13, 0.54, 0.0], "ra": 0.11, "rb": 0.12},
                        {"op": "sd.capsule", "a": [0.14, 0.12, 0.0], "b": [0.13, 0.54, 0.0], "ra": 0.11, "rb": 0.12},
                        {"op": "sd.capsule", "a": [-0.26, 1.02, 0.0], "b": [-0.42, 0.68, 0.08], "ra": 0.095, "rb": 0.085},
                        {"op": "sd.capsule", "a": [0.26, 1.02, 0.0], "b": [0.42, 0.68, 0.08], "ra": 0.095, "rb": 0.085},
                    ],
                },
            },
        },
    },
}


def run_self_test() -> dict[str, Any]:
    wrong_acc = 0
    preset_stats: dict[str, Any] = {}
    checks: dict[str, bool] = {}

    with tempfile.TemporaryDirectory(prefix="clay_c4_selftest_") as td:
        for name, ir in CLAY_WORLD_GRAMMAR_PRESETS.items():
            v = validate_clay_grammar(ir)
            m = compile_clay_grammar_to_mesh(ir)
            glb_info = export_mesh_to_glb(m, Path(td) / f"{name}.glb", mesh_name=name)
            glb_raw = Path(glb_info["out_glb"]).read_bytes()
            wasm_ast = lower_grammar_to_claywasm_ast(ir["root"])
            cbg_ok = m["cbg2_bytes"][:4] == CBG2_MAGIC and len(m["cbg2_bytes"]) >= 60
            glb_ok = glb_raw[:4] == GLB_MAGIC and struct.unpack_from("<I", glb_raw, 4)[0] == 2
            ok_p = (
                v["ok"]
                and m["ok"]
                and m["vertex_count"] >= 100
                and m["triangle_count"] >= 100
                and cbg_ok
                and glb_ok
                and isinstance(wasm_ast, dict)
                and "t" in wasm_ast
            )
            checks[f"preset_{name}"] = ok_p
            if not ok_p:
                wrong_acc += 1
            preset_stats[name] = {
                "node_count": v["node_count"],
                "vertices": m["vertex_count"],
                "triangles": m["triangle_count"],
                "compile_ms": m["compile_ms"],
                "cbg2_bytes": len(m["cbg2_bytes"]),
                "glb_bytes": glb_info["glb_bytes"],
                "lowered_root_t": wasm_ast["t"],
            }

    # Differential analytic SDF parity check (sphere + polynomial smooth blend < 1e-4 max error)
    probe_x = np.array([-0.5, 0.0, 0.4, 1.2], dtype=np.float32)
    probe_y = np.array([0.0, 0.2, -0.3, 0.0], dtype=np.float32)
    probe_z = np.array([0.0, 0.0, 0.1, 0.0], dtype=np.float32)
    blend_node = {
        "op": "op.blend",
        "k": 0.3,
        "children": [
            {"op": "sd.sphere", "center": [-0.4, 0.0, 0.0], "r": 0.5},
            {"op": "sd.sphere", "center": [0.4, 0.0, 0.0], "r": 0.5},
        ],
    }
    got = eval_sdf_grid(blend_node, probe_x, probe_y, probe_z)
    da = np.sqrt((probe_x + 0.4) ** 2 + probe_y ** 2 + probe_z ** 2) - 0.5
    db = np.sqrt((probe_x - 0.4) ** 2 + probe_y ** 2 + probe_z ** 2) - 0.5
    h = np.maximum(0.3 - np.abs(da - db), 0.0) / 0.3
    ref = np.minimum(da, db) - h * h * 0.3 * 0.25
    max_err = float(np.max(np.abs(got - ref)))
    checks["analytic_sdf_parity_lt_1e4"] = max_err < 1e-4
    if not checks["analytic_sdf_parity_lt_1e4"]:
        wrong_acc += 1

    return {
        "schema": SCHEMA,
        "self_test_pass": wrong_acc == 0,
        "WrongAcc": wrong_acc,
        "analytic_sdf_max_err": round(max_err, 8),
        "presets": preset_stats,
        "checks": checks,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="CereBuild Phase C4 Declarative Clay World Grammar Compiler")
    ap.add_argument("--preset", choices=sorted(CLAY_WORLD_GRAMMAR_PRESETS.keys()))
    ap.add_argument("--out-glb", help="Output .glb path for --preset")
    ap.add_argument("--validate", help="Validate a clay grammar JSON file")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args(argv)

    if args.self_test:
        rep = run_self_test()
        print(json.dumps(rep, indent=2, ensure_ascii=True))
        return 0 if rep["self_test_pass"] else 1
    if args.validate:
        ir = json.loads(Path(args.validate).read_text(encoding="utf-8"))
        rep = validate_clay_grammar(ir)
        print(json.dumps(rep, indent=2, ensure_ascii=True))
        return 0 if rep["ok"] else 1
    if args.preset:
        ir = CLAY_WORLD_GRAMMAR_PRESETS[args.preset]
        mesh = compile_clay_grammar_to_mesh(ir)
        out_info = (
            export_mesh_to_glb(mesh, args.out_glb, mesh_name=args.preset)
            if args.out_glb
            else None
        )
        print(
            json.dumps(
                {
                    "schema": SCHEMA,
                    "ok": True,
                    "preset": args.preset,
                    "vertex_count": mesh["vertex_count"],
                    "triangle_count": mesh["triangle_count"],
                    "compile_ms": mesh["compile_ms"],
                    "cbg2_bytes": len(mesh["cbg2_bytes"]),
                    "glb": out_info,
                },
                indent=2,
                ensure_ascii=True,
            )
        )
        return 0
    ap.print_help()
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
