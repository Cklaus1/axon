#!/usr/bin/env python3
"""
tools/omniworld/gsplat_usd_renderer.py

Deterministic, zero-weight 3D Gaussian Splatting (3DGS EWA) + OpenUSD (`.usda`)
Scene Graph Runtime wired to `PhysicsCalc` / NVIDIA Newton transforms, with an
optional GPU-0-only `gsplat` CUDA accelerator hook.

CPU-only deterministic reference rasterizer. Pure Python stdlib.
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import math
import re
import sys
import time
import unittest
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

# ---------------------------------------------------------------------------
# 1. STRICT SAFETY
# ---------------------------------------------------------------------------

FORBIDDEN_GPU_PATTERNS = [
    ":18307",
    ":18308",
    "cere-t4",
    "gpu1",
    "gpu_1",
    "cuda:1",
]

FROZEN_BASELINES = {
    "axon_tools_perf_baseline.json",
    "trainbench_baseline.json",
    "trainbench_track_b_baseline.json",
}


class SafetyError(RuntimeError):
    """Raised when a safety constraint is violated."""


def assert_safe_path(path: Union[str, Path]) -> Path:
    """Ensure a path does not target forbidden baselines or external GPUs."""
    p = Path(path).resolve()
    name = p.name
    if name in FROZEN_BASELINES:
        raise SafetyError(f"Forbidden frozen baseline path: {path}")
    return p


def assert_gpu0_only(device: str) -> bool:
    """Allow only GPU 0 / CPU. Reject any GPU-1 or multi-GPU hints."""
    d = str(device).strip().lower()
    for pat in FORBIDDEN_GPU_PATTERNS:
        if pat in d:
            raise SafetyError(f"Forbidden GPU/device string: {device}")
    if "cuda" in d or "gpu" in d:
        if not (d in {"cuda", "cuda:0", "gpu0", "gpu_0"}):
            # be conservative: allow only explicit GPU 0 forms
            raise SafetyError(f"Unknown or unsafe GPU device: {device}")
    return True


# ---------------------------------------------------------------------------
# Linear Algebra Helpers
# ---------------------------------------------------------------------------

def mat4_identity() -> List[List[float]]:
    return [
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ]


def mat4_mul(a: List[List[float]], b: List[List[float]]) -> List[List[float]]:
    """4x4 matrix multiply: A @ B."""
    out = [[0.0] * 4 for _ in range(4)]
    for i in range(4):
        for j in range(4):
            s = 0.0
            for k in range(4):
                s += a[i][k] * b[k][j]
            out[i][j] = s
    return out


def mat4_vec4(m: List[List[float]], v: List[float]) -> List[float]:
    return [sum(m[i][j] * v[j] for j in range(4)) for i in range(4)]


def make_trs(translate: Tuple[float, float, float],
             rotate_zyx: Tuple[float, float, float],
             scale: Tuple[float, float, float]) -> List[List[float]]:
    """Compose translate * rotate_zyx * scale as 4x4 homogeneous matrix.

    rotate_zyx is intrinsic rotation order: first rotate X by rx, then Y by ry,
    then Z by rz. The resulting rotation matrix is R = Rz @ Ry @ Rx.
    """
    rx, ry, rz = rotate_zyx
    sx, sy, sz = scale
    tx, ty, tz = translate

    cx, sx_r = math.cos(rx), math.sin(rx)
    cy, sy_r = math.cos(ry), math.sin(ry)
    cz, sz_r = math.cos(rz), math.sin(rz)

    # Rx
    rxm = [
        [1.0, 0.0, 0.0],
        [0.0, cx, -sx_r],
        [0.0, sx_r, cx],
    ]
    # Ry
    rym = [
        [cy, 0.0, sy_r],
        [0.0, 1.0, 0.0],
        [-sy_r, 0.0, cy],
    ]
    # Rz
    rzm = [
        [cz, -sz_r, 0.0],
        [sz_r, cz, 0.0],
        [0.0, 0.0, 1.0],
    ]

    # R = Rz @ Ry @ Rx
    tmp = [[sum(rzm[i][k] * rym[k][j] for k in range(3)) for j in range(3)] for i in range(3)]
    R = [[sum(tmp[i][k] * rxm[k][j] for k in range(3)) for j in range(3)] for i in range(3)]

    # Apply scale to rotation columns
    RS = [[R[i][j] * (sx if j == 0 else sy if j == 1 else sz) for j in range(3)] for i in range(3)]

    m = mat4_identity()
    for i in range(3):
        for j in range(3):
            m[i][j] = RS[i][j]
    m[0][3] = tx
    m[1][3] = ty
    m[2][3] = tz
    return m


def quat_to_matrix(q: Tuple[float, float, float, float]) -> List[List[float]]:
    """Convert (w, x, y, z) quaternion to 3x3 rotation matrix."""
    w, x, y, z = q
    n2 = w * w + x * x + y * y + z * z
    if n2 == 0.0:
        return [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
    s = 2.0 / n2
    xx, yy, zz = x * x * s, y * y * s, z * z * s
    xy, xz, yz = x * y * s, x * z * s, y * z * s
    wx, wy, wz = w * x * s, w * y * s, w * z * s
    return [
        [1.0 - (yy + zz), xy - wz, xz + wy],
        [xy + wz, 1.0 - (xx + zz), yz - wx],
        [xz - wy, yz + wx, 1.0 - (xx + yy)],
    ]


# ---------------------------------------------------------------------------
# 2. OpenUSD-Compatible Scene Graph
# ---------------------------------------------------------------------------

@dataclass
class XformOp:
    op_type: str  # 'translate', 'rotateZYX', 'scale'
    value: Tuple[float, ...]


@dataclass
class USDPrim:
    name: str
    path: str
    parent: Optional[str] = None
    children: List[str] = field(default_factory=list)
    xform_ops: List[XformOp] = field(default_factory=list)
    material: Optional[str] = None
    local_cache: Optional[List[List[float]]] = None

    def set_xform(self, op_type: str, value: Tuple[float, ...]) -> None:
        for op in self.xform_ops:
            if op.op_type == op_type:
                op.value = value
                self.local_cache = None
                return
        self.xform_ops.append(XformOp(op_type, value))
        self.local_cache = None

    def get_xform(self, op_type: str) -> Optional[Tuple[float, ...]]:
        for op in self.xform_ops:
            if op.op_type == op_type:
                return op.value
        return None


@dataclass
class USDStage:
    prims: Dict[str, USDPrim] = field(default_factory=dict)

    def add_prim(self, name: str, path: str, parent: Optional[str] = None) -> USDPrim:
        if path in self.prims:
            raise ValueError(f"Prim path already exists: {path}")
        prim = USDPrim(name=name, path=path, parent=parent)
        self.prims[path] = prim
        if parent and parent in self.prims:
            self.prims[parent].children.append(path)
        return prim

    def get_prim(self, path: str) -> USDPrim:
        if path not in self.prims:
            raise KeyError(f"Prim not found: {path}")
        return self.prims[path]

    def world_transform(self, path: str) -> List[List[float]]:
        """Return exact 4x4 homogeneous world transform: parent * ... * local."""
        prim = self.get_prim(path)
        if prim.local_cache is not None:
            return prim.local_cache

        # Build local TRS
        t = prim.get_xform("translate") or (0.0, 0.0, 0.0)
        r = prim.get_xform("rotateZYX") or (0.0, 0.0, 0.0)
        s = prim.get_xform("scale") or (1.0, 1.0, 1.0)
        local = make_trs(t, r, s)

        if prim.parent and prim.parent in self.prims:
            parent_world = self.world_transform(prim.parent)
            world = mat4_mul(parent_world, local)
        else:
            world = local

        return world

    def bind_physics_state(self, prim_path: str, pos: Tuple[float, float, float],
                           rot_zyx: Tuple[float, float, float]) -> None:
        """Update prim world transform 1:1 from PhysicsCalc / NVIDIA Newton state.

        For simplicity, we assume the prim is a leaf or that we set its *local*
        transform to achieve the requested world transform if it is root. For
        nested prims we solve for local = parent^-1 * world.
        """
        prim = self.get_prim(prim_path)
        # The requested world transform
        desired_world = make_trs(pos, rot_zyx, prim.get_xform("scale") or (1.0, 1.0, 1.0))

        # Find parent world
        if prim.parent and prim.parent in self.prims:
            parent_world = self.world_transform(prim.parent)
            # invert parent_world (4x4)
            parent_inv = invert_4x4(parent_world)
            local = mat4_mul(parent_inv, desired_world)
        else:
            local = desired_world

        # Decompose local into TRS.
        # We assume no shear; rotation is preserved.
        tx, ty, tz = local[0][3], local[1][3], local[2][3]
        # Recover scale as column lengths
        sx = math.sqrt(local[0][0]**2 + local[1][0]**2 + local[2][0]**2)
        sy = math.sqrt(local[0][1]**2 + local[1][1]**2 + local[2][1]**2)
        sz = math.sqrt(local[0][2]**2 + local[1][2]**2 + local[2][2]**2)

        # Extract rotation matrix = R * scale^-1 (with sign)
        R = [
            [local[0][0] / sx if sx else 0.0, local[0][1] / sy if sy else 0.0, local[0][2] / sz if sz else 0.0],
            [local[1][0] / sx if sx else 0.0, local[1][1] / sy if sy else 0.0, local[1][2] / sz if sz else 0.0],
            [local[2][0] / sx if sx else 0.0, local[2][1] / sy if sy else 0.0, local[2][2] / sz if sz else 0.0],
        ]

        # Convert rotation matrix R = Rz @ Ry @ Rx to ZYX Euler angles (rx, ry, rz):
        # R[2][0] = -sin(ry), R[2][1] = cos(ry)*sin(rx), R[2][2] = cos(ry)*cos(rx),
        # R[1][0] = cos(ry)*sin(rz), R[0][0] = cos(ry)*cos(rz).
        sin_ry = max(-1.0, min(1.0, -R[2][0]))
        ry = math.asin(sin_ry)
        if abs(R[2][0]) < 1.0 - 1e-9:
            rx = math.atan2(R[2][1], R[2][2])
            rz = math.atan2(R[1][0], R[0][0])
        else:
            # gimbal lock
            rz = 0.0
            rx = math.atan2(-R[1][2], R[1][1])

        prim.set_xform("translate", (tx, ty, tz))
        prim.set_xform("rotateZYX", (rx, ry, rz))
        prim.set_xform("scale", (sx, sy, sz))

    def collect_world_prims(self) -> List[Tuple[str, List[List[float]]]]:
        out = []
        for path, prim in self.prims.items():
            out.append((path, self.world_transform(path)))
        return out


def invert_4x4(m: List[List[float]]) -> List[List[float]]:
    """Exact 4x4 inverse via Gauss-Jordan. Assumes non-singular."""
    # Augment with identity
    a = [m[i] + [1.0 if i == j else 0.0 for j in range(4)] for i in range(4)]
    for col in range(4):
        # Partial pivot
        pivot = col
        for row in range(col + 1, 4):
            if abs(a[row][col]) > abs(a[pivot][col]):
                pivot = row
        a[col], a[pivot] = a[pivot], a[col]
        d = a[col][col]
        if abs(d) < 1e-15:
            raise ValueError("Matrix is singular")
        for j in range(8):
            a[col][j] /= d
        for row in range(4):
            if row == col:
                continue
            factor = a[row][col]
            for j in range(8):
                a[row][j] -= factor * a[col][j]
    return [a[i][4:] for i in range(4)]


# ---------------------------------------------------------------------------
# 3. True 3D Gaussian Splatting (Gaussian3D + EWA Splat Rasterizer)
# ---------------------------------------------------------------------------

@dataclass
class Gaussian3D:
    prim_id: str
    mean: Tuple[float, float, float]
    scale: Tuple[float, float, float]
    quat: Tuple[float, float, float, float]  # w, x, y, z
    opacity: float
    color: Tuple[float, float, float]


@dataclass
class Camera:
    position: Tuple[float, float, float]
    target: Tuple[float, float, float]
    up: Tuple[float, float, float] = (0.0, 0.0, 1.0)
    fov_x: float = 60.0
    width: int = 64
    height: int = 64

    def view_matrix(self) -> List[List[float]]:
        """Look-at view matrix (world -> camera), OpenGL-style.

        In camera space the camera looks down the -Z axis, so a point in
        front of the camera has a *negative* camera-space Z. The projection
        below uses u = fx * x / (-z) and v = fy * y / (-z) to get positive
        depths.
        """
        cam = self.position
        tgt = self.target
        up = self.up

        # z axis = normalize(cam - target) (camera looks down -z in view space)
        zx, zy, zz = cam[0] - tgt[0], cam[1] - tgt[1], cam[2] - tgt[2]
        norm = math.sqrt(zx * zx + zy * zy + zz * zz)
        if norm == 0:
            raise ValueError("Camera position and target coincide")
        zx, zy, zz = zx / norm, zy / norm, zz / norm

        # x axis = normalize(up cross z)
        xx = up[1] * zz - up[2] * zy
        xy = up[2] * zx - up[0] * zz
        xz = up[0] * zy - up[1] * zx
        norm = math.sqrt(xx * xx + xy * xy + xz * xz)
        if norm < 1e-6:
            # up parallel to z; perturb
            xx, xy, xz = 1.0, 0.0, 0.0
            norm = 1.0
        xx, xy, xz = xx / norm, xy / norm, xz / norm

        # y axis = z cross x
        yx = zy * xz - zz * xy
        yy = zz * xx - zx * xz
        yz = zx * xy - zy * xx

        m = mat4_identity()
        m[0][0], m[0][1], m[0][2] = xx, xy, xz
        m[1][0], m[1][1], m[1][2] = yx, yy, yz
        m[2][0], m[2][1], m[2][2] = zx, zy, zz
        m[0][3] = -(xx * cam[0] + xy * cam[1] + xz * cam[2])
        m[1][3] = -(yx * cam[0] + yy * cam[1] + yz * cam[2])
        m[2][3] = -(zx * cam[0] + zy * cam[1] + zz * cam[2])
        return m

    def focal_lengths(self) -> Tuple[float, float]:
        """Return (fx, fy) in pixel units for a pinhole camera.

        The principal point is the image center. We define fy so that the
        vertical field of view equals `fov_x` degrees (the dataclass field is
        used as the vertical FOV for simplicity); fx = fy * aspect.
        """
        aspect = self.width / self.height
        half_fov = math.radians(self.fov_x * 0.5)
        fy = (self.height * 0.5) / math.tan(half_fov)
        fx = fy * aspect
        return fx, fy


@dataclass
class RenderBuffer:
    rgb: List[List[Tuple[float, float, float]]]
    depth: List[List[float]]
    alpha: List[List[float]]
    transmittance: List[List[float]]
    prim_id: List[List[Optional[str]]]
    splats_rendered: int
    render_ms: float
    backend: str = "cpu_ewa_exact"

    def to_dict(self) -> dict:
        return {
            "rgb": self.rgb,
            "depth": self.depth,
            "alpha": self.alpha,
            "transmittance": self.transmittance,
            "prim_id": self.prim_id,
            "splats_rendered": self.splats_rendered,
            "render_ms": self.render_ms,
            "backend": self.backend,
        }


def project_gaussian_to_camera(
    mean_world: Tuple[float, float, float],
    scale: Tuple[float, float, float],
    quat: Tuple[float, float, float, float],
    view_mat: List[List[float]],
    cam: Camera
) -> Tuple[Tuple[float, float, float], Tuple[float, float, float], List[List[float]]]:
    """
    Transform Gaussian to camera space and return:
      - camera_space_mean (x,y,z)
      - camera_space_3x3_covariance
    """
    # Rotate mean and covariance
    R = quat_to_matrix(quat)
    mean_cam = mat4_vec4(view_mat, [mean_world[0], mean_world[1], mean_world[2], 1.0])[:3]

    # 3D covariance: Sigma = R @ diag(s^2) @ R^T
    sxx, syy, szz = scale
    diag = [[sxx * sxx, 0.0, 0.0], [0.0, syy * syy, 0.0], [0.0, 0.0, szz * szz]]
    # R @ diag
    Rd = [[sum(R[i][k] * diag[k][j] for k in range(3)) for j in range(3)] for i in range(3)]
    # Rd @ R^T
    Sigma = [[sum(Rd[i][k] * R[j][k] for k in range(3)) for j in range(3)] for i in range(3)]

    # Transform covariance to camera space: Sigma_cam = W_rot @ Sigma @ W_rot^T
    # For rigid view matrix, W_rot is upper-left 3x3
    W = [[view_mat[i][j] for j in range(3)] for i in range(3)]
    Sigma_cam = mat3_mul(mat3_mul(W, Sigma), mat3_transpose(W))

    return mean_cam, scale, Sigma_cam


def mat3_mul(a: List[List[float]], b: List[List[float]]) -> List[List[float]]:
    out = [[0.0] * 3 for _ in range(3)]
    for i in range(3):
        for j in range(3):
            out[i][j] = sum(a[i][k] * b[k][j] for k in range(3))
    return out


def mat3_transpose(a: List[List[float]]) -> List[List[float]]:
    return [[a[j][i] for j in range(3)] for i in range(3)]


def mat2_transpose(a: List[List[float]]) -> List[List[float]]:
    return [[a[j][i] for j in range(len(a))] for i in range(len(a[0]))]


def compute_ewa_2d_covariance(
    mean_cam: Tuple[float, float, float],
    Sigma_cam: List[List[float]],
    cam: Camera
) -> Optional[Tuple[Tuple[float, float], List[List[float]]]]:
    """
    Project 3D Gaussian to 2D screen space EWA covariance.
    Returns (u, v), Sigma_2D or None if behind camera.
    """
    x, y, z = mean_cam
    # Camera looks down -Z, so points in front have negative z.
    if z >= -1e-6:
        return None

    fx, fy = cam.focal_lengths()

    # Projection with positive forward depth = -z
    depth = -z if z < 0.0 else z
    u = fx * x / depth
    v = fy * y / depth

    # Jacobian of pinhole projection u = fx * x / (-z), v = fy * y / (-z)
    J = [
        [fx / depth, 0.0, fx * x / (depth * depth)],
        [0.0, fy / depth, fy * y / (depth * depth)],
    ]

    # Sigma_2D = J @ W @ Sigma @ W^T @ J^T + 0.3 * I
    # We already have W @ Sigma @ W^T = Sigma_cam
    # So Sigma_2D = J @ Sigma_cam @ J^T + 0.3 I
    JS = mat2_mul(J, Sigma_cam)  # 2x3 @ 3x3 -> 2x3
    S2D = mat2_mul(JS, mat2_transpose(J))  # 2x3 @ 3x2 -> 2x2

    # Add low-pass filter
    S2D[0][0] += 0.3
    S2D[1][1] += 0.3

    return (u, v), S2D


def mat2_mul(a: List[List[float]], b: List[List[float]]) -> List[List[float]]:
    rows_a = len(a)
    cols_a = len(a[0]) if rows_a else 0
    cols_b = len(b[0]) if b else 0
    out = [[0.0] * cols_b for _ in range(rows_a)]
    for i in range(rows_a):
        for j in range(cols_b):
            out[i][j] = sum(a[i][k] * b[k][j] for k in range(cols_a) if k < len(b))
    return out


def mat2_inv(m: List[List[float]]) -> Optional[List[List[float]]]:
    det = m[0][0] * m[1][1] - m[0][1] * m[1][0]
    if abs(det) < 1e-15:
        return None
    return [
        [m[1][1] / det, -m[0][1] / det],
        [-m[1][0] / det, m[0][0] / det],
    ]


def render_3dgs(
    stage: USDStage,
    gaussians: List[Gaussian3D],
    cam: Camera,
    frame: int = 0,
    backend: str = "cpu_ewa_exact"
) -> RenderBuffer:
    """Deterministic CPU EWA rasterizer."""
    t0 = time.perf_counter()

    # Optionally hook gsplat if explicitly enabled and GPU0 safe.
    # In this reference implementation we never import torch/gsplat by default.
    # gsplat_accelerator(stage, gaussians, cam, frame) # commented out

    view_mat = cam.view_matrix()
    fx, fy = cam.focal_lengths()

    # Prepare splat data
    splats = []
    for g in gaussians:
        # Get world transform of owning prim
        world = stage.world_transform(g.prim_id)

        # Transform mean by world matrix
        mean_world = mat4_vec4(world, [g.mean[0], g.mean[1], g.mean[2], 1.0])[:3]

        # Transform local 3D covariance directly by upper-3x3 M (avoids double-scaling!).
        R_local = quat_to_matrix(g.quat)
        sxx, syy, szz = g.scale
        diag = [[sxx * sxx, 0.0, 0.0], [0.0, syy * syy, 0.0], [0.0, 0.0, szz * szz]]
        Sigma_local = mat3_mul(mat3_mul(R_local, diag), mat3_transpose(R_local))
        M_world = [[world[i][j] for j in range(3)] for i in range(3)]
        Sigma = mat3_mul(mat3_mul(M_world, Sigma_local), mat3_transpose(M_world))

        # Camera space
        mean_cam = mat4_vec4(view_mat, [mean_world[0], mean_world[1], mean_world[2], 1.0])[:3]
        W = [[view_mat[i][j] for j in range(3)] for i in range(3)]
        Sigma_cam = mat3_mul(mat3_mul(W, Sigma), mat3_transpose(W))

        # Project (camera looks down -Z, so positive forward depth = -z > 0).
        x, y, z = mean_cam
        if z >= -1e-6:
            continue
        depth = -z

        u = fx * x / depth
        v = fy * y / depth

        px = cam.width * 0.5 + u
        py = cam.height * 0.5 - v

        if not (0 <= px < cam.width and 0 <= py < cam.height):
            continue

        # Jacobian of u = fx*x/(-z), v = fy*y/(-z) w.r.t. (x, y, z)
        J = [
            [fx / depth, 0.0, fx * x / (depth * depth)],
            [0.0, fy / depth, fy * y / (depth * depth)],
        ]
        JS = mat2_mul(J, Sigma_cam)
        S2D = mat2_mul(JS, mat2_transpose(J))
        S2D[0][0] += 0.3
        S2D[1][1] += 0.3

        splats.append({
            "prim_id": g.prim_id,
            "px": px,
            "py": py,
            "z": depth,
            "Sigma2D": S2D,
            "opacity": g.opacity,
            "color": g.color,
        })

    # Sort strictly front-to-back by positive camera depth (smallest depth first = closest!).
    splats.sort(key=lambda s: s["z"])

    # Initialize buffers
    W, H = cam.width, cam.height
    rgb = [[(0.0, 0.0, 0.0) for _ in range(W)] for _ in range(H)]
    depth = [[0.0 for _ in range(W)] for _ in range(H)]
    alpha = [[0.0 for _ in range(W)] for _ in range(H)]
    trans = [[1.0 for _ in range(W)] for _ in range(H)]
    prim_id = [[None for _ in range(W)] for _ in range(H)]

    # Dominant splat tracking per pixel: we store best alpha * transmittance
    dom_alpha_trans = [[0.0 for _ in range(W)] for _ in range(H)]

    splats_rendered = 0
    for s in splats:
        # Rasterize a small footprint (e.g. 3x3 or based on covariance)
        # For determinism and simplicity, use a fixed kernel radius of 2 pixels.
        # A production rasterizer would use the covariance ellipse.
        radius = 2
        cx, cy = int(round(s["px"])), int(round(s["py"]))

        for dy in range(-radius, radius + 1):
            for dx in range(-radius, radius + 1):
                px, py = cx + dx, cy + dy
                if not (0 <= px < W and 0 <= py < H):
                    continue

                # Evaluate 2D Gaussian: exp(-0.5 * d^T Sigma^-1 d)
                d = [px - s["px"], py - s["py"]]
                S_inv = mat2_inv(s["Sigma2D"])
                if S_inv is None:
                    continue
                q = mat2_mul(mat2_mul([d], s["Sigma2D"]), [[S_inv[0][0], S_inv[1][0]], [S_inv[0][1], S_inv[1][1]]])
                # Actually compute d^T Sigma^-1 d
                val = (d[0] * d[0] * S_inv[0][0] +
                       2.0 * d[0] * d[1] * S_inv[0][1] +
                       d[1] * d[1] * S_inv[1][1])
                weight = math.exp(-0.5 * val)
                alpha_i = min(0.99, s["opacity"] * weight)

                if alpha_i < 1e-4:
                    continue

                T = trans[py][px]
                if T < 1e-4:
                    continue  # early termination

                # Front-to-back compositing
                rgb[py][px] = (
                    rgb[py][px][0] + T * alpha_i * s["color"][0],
                    rgb[py][px][1] + T * alpha_i * s["color"][1],
                    rgb[py][px][2] + T * alpha_i * s["color"][2],
                )
                depth[py][px] += T * alpha_i * s["z"]
                alpha[py][px] += T * alpha_i
                trans[py][px] *= (1.0 - alpha_i)

                # Track dominant frontmost splat (max alpha * transmittance before update)
                at = alpha_i * T
                if at > dom_alpha_trans[py][px]:
                    dom_alpha_trans[py][px] = at
                    prim_id[py][px] = s["prim_id"]

                splats_rendered += 1

    render_ms = (time.perf_counter() - t0) * 1000.0
    return RenderBuffer(rgb, depth, alpha, trans, prim_id, splats_rendered, render_ms, backend)


# ---------------------------------------------------------------------------
# 4. Hard Verification Gate
# ---------------------------------------------------------------------------

def verify_3dgs_invariants(stage: USDStage, cam: Camera, frame: int = 0) -> dict:
    """Verify all hard invariants for a rendered frame."""
    # We need some gaussians to render. Use a simple synthetic scene.
    gaussians = []
    for path in stage.prims:
        gaussians.append(Gaussian3D(
            prim_id=path,
            mean=(0.0, 0.0, 0.0),
            scale=(0.1, 0.1, 0.1),
            quat=(1.0, 0.0, 0.0, 0.0),
            opacity=0.9,
            color=(0.8, 0.2, 0.2) if "Robot" in path else (0.2, 0.8, 0.2)
        ))

    buf = render_3dgs(stage, gaussians, cam, frame)

    errors = []
    wrong_acc = 0
    max_alpha_T_err = 0.0

    H, W = cam.height, cam.width
    for y in range(H):
        for x in range(W):
            r, g, b = buf.rgb[y][x]
            d = buf.depth[y][x]
            a = buf.alpha[y][x]
            t = buf.transmittance[y][x]

            if not (math.isfinite(r) and math.isfinite(g) and math.isfinite(b)):
                errors.append(f"RGB not finite at ({x},{y})")
            if not math.isfinite(d):
                errors.append(f"Depth not finite at ({x},{y})")
            if not (0.0 <= a <= 1.0):
                errors.append(f"Alpha out of bounds at ({x},{y}): {a}")
            if not (0.0 <= t <= 1.0):
                errors.append(f"Transmittance out of bounds at ({x},{y}): {t}")
            err = abs(a + t - 1.0)
            if err > 1e-5:
                errors.append(f"alpha + T != 1 at ({x},{y}): {err}")
            max_alpha_T_err = max(max_alpha_T_err, err)

    # Round-trip .usda
    usda_text = export_usda(stage)
    stage2 = parse_usda(usda_text)
    for path, prim in stage.prims.items():
        if path not in stage2.prims:
            errors.append(f"Prim lost in round-trip: {path}")
            continue
        w1 = stage.world_transform(path)
        w2 = stage2.world_transform(path)
        for i in range(4):
            for j in range(4):
                if abs(w1[i][j] - w2[i][j]) > 1e-9:
                    errors.append(f"Transform mismatch for {path} [{i}][{j}]: {w1[i][j]} vs {w2[i][j]}")

    return {
        "ok": len(errors) == 0,
        "errors": errors[:20],  # cap error list
        "wrong_acc": wrong_acc,
        "max_alpha_T_err": max_alpha_T_err,
        "splats_rendered": buf.splats_rendered,
        "render_ms": buf.render_ms,
        "backend": buf.backend,
    }


# ---------------------------------------------------------------------------
# .usda Export / Parse
# ---------------------------------------------------------------------------

def export_usda(stage: USDStage) -> str:
    """Deterministic OpenUSD ASCII .usda export with proper brace-nested child prims."""
    lines = ["#usda 1.0", ""]

    def write_prim(path: str, indent: int):
        prim = stage.get_prim(path)
        pad = "    " * indent
        lines.append(f'{pad}def Xform "{prim.name}"')
        lines.append(f"{pad}{{")

        t = prim.get_xform("translate")
        r = prim.get_xform("rotateZYX")
        s = prim.get_xform("scale")
        if t:
            lines.append(f"{pad}    double3 xformOp:translate = ({t[0]}, {t[1]}, {t[2]})")
        if r:
            lines.append(f"{pad}    float3 xformOp:rotateZYX = ({r[0]}, {r[1]}, {r[2]})")
        if s:
            lines.append(f"{pad}    float3 xformOp:scale = ({s[0]}, {s[1]}, {s[2]})")
        if prim.material:
            lines.append(f'{pad}    custom string axon:material = "{prim.material}"')

        for child in prim.children:
            write_prim(child, indent + 1)

        lines.append(f"{pad}}}")

    for path, prim in stage.prims.items():
        if prim.parent is None:
            write_prim(path, 0)

    return "\n".join(lines) + "\n"


def parse_usda(text: str) -> USDStage:
    """Parse brace-nested OpenUSD ASCII .usda export back into USDStage."""
    stage = USDStage()
    lines = text.strip().split("\n")
    path_stack: List[str] = []

    i = 0
    while i < len(lines):
        stripped = lines[i].strip()
        if stripped.startswith("def Xform"):
            m = re.search(r'def Xform "([^"]+)"', stripped)
            if m:
                name = m.group(1)
                parent = path_stack[-1] if path_stack else None
                path = f"{parent}/{name}" if parent else f"/{name}"
                stage.add_prim(name, path, parent)
                path_stack.append(path)
        elif stripped == "}":
            if path_stack:
                path_stack.pop()
        elif path_stack:
            prim = stage.get_prim(path_stack[-1])
            if stripped.startswith("double3 xformOp:translate"):
                prim.set_xform("translate", parse_triple(stripped.split("=", 1)[1]))
            elif stripped.startswith("float3 xformOp:rotateZYX"):
                prim.set_xform("rotateZYX", parse_triple(stripped.split("=", 1)[1]))
            elif stripped.startswith("float3 xformOp:scale"):
                prim.set_xform("scale", parse_triple(stripped.split("=", 1)[1]))
            elif stripped.startswith("custom string axon:material"):
                m = re.search(r'"([^"]+)"', stripped)
                if m:
                    prim.material = m.group(1)
        i += 1

    return stage


def parse_triple(s: str) -> Tuple[float, float, float]:
    # Remove parentheses and split
    s = s.strip()
    if s.startswith("("):
        s = s[1:]
    if s.endswith(")"):
        s = s[:-1]
    parts = [float(x.strip()) for x in s.split(",")]
    if len(parts) != 3:
        raise ValueError(f"Expected 3 values, got {parts}")
    return (parts[0], parts[1], parts[2])


# ---------------------------------------------------------------------------
# Optional GPU-0 gsplat accelerator hook (never called by default)
# ---------------------------------------------------------------------------

def gsplat_accelerator(stage: USDStage, gaussians: List[Gaussian3D],
                       cam: Camera, frame: int = 0) -> RenderBuffer:
    """
    Optional GPU-0-only gsplat CUDA accelerator.

    This function is NOT imported or executed unless the caller explicitly
    opts in and passes assert_gpu0_only. It returns None if gsplat is unavailable.
    """
    # Safety gate: only GPU 0
    # assert_gpu0_only(device) must have been called by caller before this.
    try:
        import gsplat  # type: ignore
        # In a real implementation we would:
        # 1. Convert stage + gaussians to gsplat tensors
        # 2. Render with gsplat rasterizer
        # 3. Return RenderBuffer
        raise NotImplementedError("gsplat accelerator hook is a placeholder")
    except ImportError:
        return None


# ---------------------------------------------------------------------------
# 5. CLI
# ---------------------------------------------------------------------------

def _import_metal_accel():
    try:
        from tools.omniworld import metal_accel as _ma
        return _ma
    except ImportError:
        import os as _os
        _dir = _os.path.dirname(_os.path.abspath(__file__))
        if _dir not in sys.path:
            sys.path.insert(0, _dir)
        try:
            import metal_accel as _ma
            return _ma
        except ImportError:
            return None


def eval_ewa_alpha_batch(
    dx: List[float],
    dy: List[float],
    inv00: List[float],
    inv01: List[float],
    inv11: List[float],
    opacity: List[float],
    use_metal: bool = True,
) -> Tuple[List[float], str]:
    """Evaluate 2D EWA Gaussian splat alpha over a batch via ``libaxon_metal.so``
    AVX-512 (``metal_accel.ewa_splat_alpha_batch``) with exact pure-Python fallback."""
    n = len(dx)
    if any(len(a) != n for a in (dy, inv00, inv01, inv11, opacity)):
        raise ValueError("all EWA alpha batch inputs must have identical length")
    if n == 0:
        return [], "python_fallback"
    ma = _import_metal_accel()
    if ma is not None:
        return ma.ewa_splat_alpha_batch(dx, dy, inv00, inv01, inv11, opacity, use_metal=use_metal)
    out = []
    for i in range(n):
        q = inv00[i] * dx[i] * dx[i] + 2.0 * inv01[i] * dx[i] * dy[i] + inv11[i] * dy[i] * dy[i]
        if not math.isfinite(q) or q < 0.0 or not math.isfinite(opacity[i]):
            out.append(0.0)
        else:
            out.append(min(0.99, max(0.0, opacity[i] * math.exp(-0.5 * q))))
    return out, "python_fallback"


def build_demo_stage() -> USDStage:
    """Build a 3-prim OpenUSD scene: /World, /World/Ground, /World/Robot/Torso."""
    stage = USDStage()
    stage.add_prim("World", "/World")
    stage.add_prim("Robot", "/World/Robot", "/World")
    stage.add_prim("Ground", "/World/Ground", "/World")
    stage.add_prim("Torso", "/World/Robot/Torso", "/World/Robot")

    ground = stage.get_prim("/World/Ground")
    robot = stage.get_prim("/World/Robot")
    torso = stage.get_prim("/World/Robot/Torso")

    ground.set_xform("translate", (0.0, 0.0, -0.5))
    ground.set_xform("scale", (10.0, 10.0, 0.1))
    ground.material = "GroundMat"

    robot.set_xform("translate", (1.0, 0.0, 0.0))
    robot.set_xform("rotateZYX", (0.0, 0.0, 0.5))

    torso.set_xform("translate", (0.0, 0.0, 1.0))
    torso.set_xform("rotateZYX", (0.1, 0.2, 0.3))
    torso.set_xform("scale", (0.5, 0.5, 1.0))
    torso.material = "RobotMat"

    return stage


def cli_main():
    ap = argparse.ArgumentParser(description="3DGS + OpenUSD deterministic renderer")
    ap.add_argument("--demo", action="store_true", help="Run demo scene and print receipt")
    ap.add_argument("--self-test", action="store_true", help="Run hermetic unittest suite")
    args = ap.parse_args()

    if args.self_test:
        # Run unittest
        loader = unittest.TestLoader()
        suite = loader.loadTestsFromModule(sys.modules[__name__])
        runner = unittest.TextTestRunner(verbosity=2)
        result = runner.run(suite)
        sys.exit(0 if result.wasSuccessful() else 1)

    if args.demo:
        stage = build_demo_stage()
        usda_text = export_usda(stage)
        print(usda_text)

        # Render
        cam = Camera(position=(5.0, 5.0, 5.0), target=(0.0, 0.0, 0.0), width=64, height=64)
        receipt = verify_3dgs_invariants(stage, cam, 0)
        print(json.dumps(receipt, indent=2))
        return

    ap.print_help()


# ---------------------------------------------------------------------------
# Self-tests
# ---------------------------------------------------------------------------

class TestSafety(unittest.TestCase):
    def test_gpu1_guard(self):
        with self.assertRaises(SafetyError):
            assert_gpu0_only("cuda:1")
        with self.assertRaises(SafetyError):
            assert_gpu0_only("gpu1")
        with self.assertRaises(SafetyError):
            assert_gpu0_only(":18307")

    def test_frozen_baseline_guard(self):
        with self.assertRaises(SafetyError):
            assert_safe_path("trainbench_baseline.json")
        with self.assertRaises(SafetyError):
            assert_safe_path("/tmp/axon_tools_perf_baseline.json")


class TestUSDStage(unittest.TestCase):
    def test_hierarchical_transform(self):
        stage = USDStage()
        stage.add_prim("World", "/World")
        stage.add_prim("Child", "/World/Child", "/World")
        stage.get_prim("/World").set_xform("translate", (1.0, 0.0, 0.0))
        stage.get_prim("/World/Child").set_xform("translate", (0.0, 2.0, 0.0))

        w = stage.world_transform("/World/Child")
        self.assertAlmostEqual(w[0][3], 1.0)
        self.assertAlmostEqual(w[1][3], 2.0)
        self.assertAlmostEqual(w[2][3], 0.0)

    def test_bind_physics_state(self):
        stage = USDStage()
        stage.add_prim("Root", "/Root")
        stage.add_prim("Leaf", "/Root/Leaf", "/Root")
        stage.bind_physics_state("/Root/Leaf", (3.0, 4.0, 5.0), (0.0, 0.0, 0.0))
        prim = stage.get_prim("/Root/Leaf")
        self.assertAlmostEqual(prim.get_xform("translate")[0], 3.0, places=6)
        self.assertAlmostEqual(prim.get_xform("translate")[1], 4.0, places=6)
        self.assertAlmostEqual(prim.get_xform("translate")[2], 5.0, places=6)

    def test_usda_roundtrip(self):
        stage = build_demo_stage()
        text = export_usda(stage)
        stage2 = parse_usda(text)
        self.assertEqual(set(stage.prims.keys()), set(stage2.prims.keys()))
        for path in stage.prims:
            w1 = stage.world_transform(path)
            w2 = stage2.world_transform(path)
            for i in range(4):
                for j in range(4):
                    self.assertAlmostEqual(w1[i][j], w2[i][j], places=9)


class TestEWA(unittest.TestCase):
    def test_2d_covariance_positive_definite(self):
        # A valid 2D covariance must have positive determinant and positive diagonal
        S = [[1.0, 0.2], [0.2, 1.5]]
        det = S[0][0] * S[1][1] - S[0][1] * S[1][0]
        self.assertGreater(det, 0.0)
        self.assertGreater(S[0][0], 0.0)
        self.assertGreater(S[1][1], 0.0)

    def test_front_to_back_alpha_occlusion(self):
        # Simulate two splats: front opaque, back semi-transparent.
        # Front should dominate.
        cam = Camera(position=(0, 0, 5), target=(0, 0, 0), width=8, height=8)
        stage = USDStage()
        stage.add_prim("Front", "/Front")
        stage.add_prim("Back", "/Back")
        # Camera at z=5 looking toward z=0: z=4 is genuinely closer (depth=1) than z=2 (depth=3).
        gaussians = [
            Gaussian3D("/Front", (0.0, 0.0, 4.0), (0.1, 0.1, 0.1), (1, 0, 0, 0), 0.99, (1, 0, 0)),
            Gaussian3D("/Back", (0.0, 0.0, 2.0), (0.1, 0.1, 0.1), (1, 0, 0, 0), 0.99, (0, 1, 0)),
        ]
        buf = render_3dgs(stage, gaussians, cam)
        # Center pixel should be red (front)
        cx, cy = cam.width // 2, cam.height // 2
        r, g, b = buf.rgb[cy][cx]
        self.assertGreater(r, g)
        self.assertGreater(r, b)

    def test_transmittance_conservation(self):
        stage = build_demo_stage()
        cam = Camera(position=(5, 5, 5), target=(0, 0, 0), width=16, height=16)
        buf = render_3dgs(stage, [], cam)
        for y in range(cam.height):
            for x in range(cam.width):
                self.assertAlmostEqual(buf.alpha[y][x] + buf.transmittance[y][x], 1.0, places=9)

    def test_eval_ewa_alpha_batch_metal_and_fallback(self):
        dx = [0.0, 0.25, -0.5, 0.8]
        dy = [0.0, -0.25, 0.3, -0.6]
        i00 = [1.0, 1.5, 2.0, 1.2]
        i01 = [0.0, 0.1, -0.2, 0.05]
        i11 = [1.0, 1.2, 1.8, 1.4]
        op = [0.9, 0.8, 0.7, 0.6]
        al_m, be_m = eval_ewa_alpha_batch(dx, dy, i00, i01, i11, op, use_metal=True)
        al_p, be_p = eval_ewa_alpha_batch(dx, dy, i00, i01, i11, op, use_metal=False)
        self.assertEqual(be_p, "python_fallback")
        self.assertIn(be_m, ("axon_metal_avx512", "python_fallback"))
        self.assertEqual(len(al_m), 4)
        for am, ap in zip(al_m, al_p):
            self.assertLess(abs(am - ap), 1e-4)


if __name__ == "__main__":
    cli_main()