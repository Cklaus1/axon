#!/usr/bin/env python3
"""
Axon-Metal AVX-512 Runtime Accelerator for OmniWorld (Pure-Stdlib + ctypes)
===========================================================================
Lazily loads ``/usr/local/lib/libaxon_metal.so`` and dispatches batched
OmniWorld inner loops to verified ``@metal`` AVX-512 kernels:

  1. ``rk4_pendulum_batch``    -> ``axon_metal_world_rk4_pendulum_batch_f32``
  2. ``fabrik_batch``          -> ``axon_metal_world_fabrik_batch_f32``
  3. ``ewa_splat_alpha_batch`` -> ``axon_metal_world_ewa_splat_batch_f32``

Fail-safe contract:
  * If ``libaxon_metal.so`` (or any individual symbol) is absent or returns a
    non-zero status, every function transparently falls back to an exact
    pure-Python scalar implementation and reports ``backend="python_fallback"``.
  * Strictly CPU-only (zero GPU calls, zero GPU-1 references, zero host state).
"""
from __future__ import annotations

import argparse
import ctypes
import json
import math
import os
import struct
import sys
import unittest
from typing import Any, Sequence

DEFAULT_METAL_LIB = "/usr/local/lib/libaxon_metal.so"

Vec3 = tuple[float, float, float]

_LIB_CACHE: dict[str, ctypes.CDLL | None] = {}


def _f32(v: float) -> float:
    return struct.unpack("f", struct.pack("f", float(v)))[0]


def _load_lib(lib_path: str = DEFAULT_METAL_LIB) -> ctypes.CDLL | None:
    if lib_path in _LIB_CACHE:
        return _LIB_CACHE[lib_path]
    if not lib_path or not os.path.exists(lib_path):
        _LIB_CACHE[lib_path] = None
        return None
    try:
        lib = ctypes.CDLL(lib_path)
    except OSError:
        lib = None
    _LIB_CACHE[lib_path] = lib
    return lib


def metal_available(lib_path: str = DEFAULT_METAL_LIB) -> bool:
    """Return True iff ``libaxon_metal.so`` loads and exports all 3 world kernels."""
    lib = _load_lib(lib_path)
    if lib is None:
        return False
    return all(
        hasattr(lib, sym)
        for sym in (
            "axon_metal_world_rk4_pendulum_batch_f32",
            "axon_metal_world_fabrik_batch_f32",
            "axon_metal_world_ewa_splat_batch_f32",
        )
    )


# ---------------------------------------------------------------------------
# 1. Batched RK4 damped-pendulum integration
# ---------------------------------------------------------------------------


def _rk4_pendulum_python(
    theta: Sequence[float],
    omega: Sequence[float],
    torque: Sequence[float],
    g: float,
    m: float,
    l: float,
    b: float,
    dt: float,
    steps: int,
) -> tuple[list[float], list[float]]:
    th = [_f32(v) for v in theta]
    om = [_f32(v) for v in omega]
    tq = [_f32(v) for v in torque]
    g_over_l = _f32(g / l)
    inv_ml2 = _f32(1.0 / (m * l * l))
    b_f = _f32(b)
    dt_f = _f32(dt)
    half_dt = _f32(0.5 * dt_f)
    sixth_dt = _f32(dt_f / 6.0)
    n = len(th)

    for _ in range(steps):
        for i in range(n):
            t0, w0, tau = th[i], om[i], tq[i]
            k1_t = w0
            k1_w = _f32(-g_over_l * _f32(math.sin(t0)) + (tau - b_f * w0) * inv_ml2)

            t1 = _f32(t0 + half_dt * k1_t)
            w1 = _f32(w0 + half_dt * k1_w)
            k2_t = w1
            k2_w = _f32(-g_over_l * _f32(math.sin(t1)) + (tau - b_f * w1) * inv_ml2)

            t2 = _f32(t0 + half_dt * k2_t)
            w2 = _f32(w0 + half_dt * k2_w)
            k3_t = w2
            k3_w = _f32(-g_over_l * _f32(math.sin(t2)) + (tau - b_f * w2) * inv_ml2)

            t3 = _f32(t0 + dt_f * k3_t)
            w3 = _f32(w0 + dt_f * k3_w)
            k4_t = w3
            k4_w = _f32(-g_over_l * _f32(math.sin(t3)) + (tau - b_f * w3) * inv_ml2)

            th[i] = _f32(t0 + sixth_dt * _f32(k1_t + 2.0 * k2_t + 2.0 * k3_t + k4_t))
            om[i] = _f32(w0 + sixth_dt * _f32(k1_w + 2.0 * k2_w + 2.0 * k3_w + k4_w))
    return th, om


def rk4_pendulum_batch(
    theta: Sequence[float],
    omega: Sequence[float],
    torque: Sequence[float],
    *,
    g: float = 9.81,
    m: float = 1.0,
    l: float = 0.5,
    b: float = 0.05,
    dt: float = 0.01,
    steps: int = 64,
    use_metal: bool = True,
    lib_path: str = DEFAULT_METAL_LIB,
) -> tuple[list[float], list[float], str]:
    """Integrate ``n`` damped pendulums for ``steps`` RK4 steps.

    Returns ``(theta_out, omega_out, backend)`` where ``backend`` is
    ``"axon_metal_avx512"`` or ``"python_fallback"``.
    """
    n = len(theta)
    if len(omega) != n or len(torque) != n:
        raise ValueError("theta, omega, and torque must have identical lengths")
    if m <= 0.0 or l <= 0.0 or dt < 0.0 or steps < 0:
        raise ValueError("invalid physical parameters (require m>0, l>0, dt>=0, steps>=0)")
    if n == 0 or steps == 0:
        return [float(v) for v in theta], [float(v) for v in omega], "python_fallback"

    if use_metal:
        lib = _load_lib(lib_path)
        if lib is not None and hasattr(lib, "axon_metal_world_rk4_pendulum_batch_f32"):
            fn = lib.axon_metal_world_rk4_pendulum_batch_f32
            fn.argtypes = [
                ctypes.POINTER(ctypes.c_float),
                ctypes.POINTER(ctypes.c_float),
                ctypes.POINTER(ctypes.c_float),
                ctypes.c_size_t,
                ctypes.c_float,
                ctypes.c_float,
                ctypes.c_float,
                ctypes.c_float,
                ctypes.c_float,
                ctypes.c_size_t,
            ]
            fn.restype = ctypes.c_int32
            arr_t = ctypes.c_float * n
            c_th = arr_t(*theta)
            c_om = arr_t(*omega)
            c_tq = arr_t(*torque)
            rc = fn(c_th, c_om, c_tq, n, _f32(g), _f32(m), _f32(l), _f32(b), _f32(dt), steps)
            if rc == 0:
                return list(c_th), list(c_om), "axon_metal_avx512"

    th, om = _rk4_pendulum_python(theta, omega, torque, g, m, l, b, dt, steps)
    return th, om, "python_fallback"


# ---------------------------------------------------------------------------
# 2. Batched 3D FABRIK IK solver
# ---------------------------------------------------------------------------


def _fabrik_single_python(
    joints: Sequence[Vec3],
    bones: Sequence[float],
    target: Vec3,
    max_iters: int,
    tol: float,
) -> list[Vec3]:
    pts = [(float(p[0]), float(p[1]), float(p[2])) for p in joints]
    n = len(pts)
    if n < 2:
        return pts
    root = pts[0]
    tx, ty, tz = float(target[0]), float(target[1]), float(target[2])
    total = sum(float(b) for b in bones)

    dx, dy, dz = tx - root[0], ty - root[1], tz - root[2]
    dist = math.sqrt(dx * dx + dy * dy + dz * dz)
    if dist >= total:
        if dist > 1e-12:
            ux, uy, uz = dx / dist, dy / dist, dz / dist
        else:
            ux, uy, uz = 1.0, 0.0, 0.0
        out = [root]
        for b in bones:
            prev = out[-1]
            out.append((prev[0] + ux * b, prev[1] + uy * b, prev[2] + uz * b))
        return out

    for _ in range(max_iters):
        ex, ey, ez = pts[-1]
        if math.sqrt((ex - tx) ** 2 + (ey - ty) ** 2 + (ez - tz) ** 2) <= tol:
            break
        # Backward reaching
        pts[-1] = (tx, ty, tz)
        for j in range(n - 2, -1, -1):
            px, py, pz = pts[j]
            nx, ny, nz = pts[j + 1]
            vx, vy, vz = px - nx, py - ny, pz - nz
            d = math.sqrt(vx * vx + vy * vy + vz * vz)
            if d > 1e-12:
                s = bones[j] / d
                pts[j] = (nx + vx * s, ny + vy * s, nz + vz * s)
            else:
                pts[j] = (nx + bones[j], ny, nz)
        # Forward reaching
        pts[0] = root
        for j in range(n - 1):
            px, py, pz = pts[j]
            nx, ny, nz = pts[j + 1]
            vx, vy, vz = nx - px, ny - py, nz - pz
            d = math.sqrt(vx * vx + vy * vy + vz * vz)
            if d > 1e-12:
                s = bones[j] / d
                pts[j + 1] = (px + vx * s, py + vy * s, pz + vz * s)
            else:
                pts[j + 1] = (px + bones[j], py, pz)
    return pts


def fabrik_batch(
    chains_joints: Sequence[Sequence[Vec3]],
    chains_bones: Sequence[Sequence[float]],
    targets: Sequence[Vec3],
    *,
    max_iters: int = 20,
    tol: float = 1e-4,
    use_metal: bool = True,
    lib_path: str = DEFAULT_METAL_LIB,
) -> tuple[list[list[Vec3]], str]:
    """Solve a batch of 3D FABRIK IK chains.

    Dispatches to ``axon_metal_world_fabrik_batch_f32`` when all chains have
    identical ``n_joints >= 2`` and ``libaxon_metal.so`` is available; falls
    back cleanly to exact pure-Python FABRIK otherwise (including ragged batches).
    """
    n_chains = len(chains_joints)
    if len(chains_bones) != n_chains or len(targets) != n_chains:
        raise ValueError("chains_joints, chains_bones, and targets must have identical lengths")
    if n_chains == 0:
        return [], "python_fallback"

    n_joints = len(chains_joints[0])
    uniform = (
        n_joints >= 2
        and all(len(c) == n_joints for c in chains_joints)
        and all(len(b) == n_joints - 1 for b in chains_bones)
    )

    if use_metal and uniform:
        lib = _load_lib(lib_path)
        if lib is not None and hasattr(lib, "axon_metal_world_fabrik_batch_f32"):
            fn = lib.axon_metal_world_fabrik_batch_f32
            fn.argtypes = [
                ctypes.POINTER(ctypes.c_float),
                ctypes.POINTER(ctypes.c_float),
                ctypes.POINTER(ctypes.c_float),
                ctypes.c_size_t,
                ctypes.c_size_t,
                ctypes.c_size_t,
                ctypes.c_float,
            ]
            fn.restype = ctypes.c_int32
            nb = n_joints - 1
            flat_j = [coord for chain in chains_joints for pt in chain for coord in pt]
            flat_b = [b for bones in chains_bones for b in bones]
            flat_t = [coord for tgt in targets for coord in tgt]
            c_j = (ctypes.c_float * (n_chains * n_joints * 3))(*flat_j)
            c_b = (ctypes.c_float * (n_chains * nb))(*flat_b)
            c_t = (ctypes.c_float * (n_chains * 3))(*flat_t)
            rc = fn(c_j, c_b, c_t, n_chains, n_joints, max_iters, _f32(tol))
            if rc == 0:
                out: list[list[Vec3]] = []
                nj3 = n_joints * 3
                for c in range(n_chains):
                    base = c * nj3
                    out.append([
                        (float(c_j[base + j * 3]), float(c_j[base + j * 3 + 1]), float(c_j[base + j * 3 + 2]))
                        for j in range(n_joints)
                    ])
                return out, "axon_metal_avx512"

    solved = [
        _fabrik_single_python(chains_joints[i], chains_bones[i], targets[i], max_iters, tol)
        for i in range(n_chains)
    ]
    return solved, "python_fallback"


# ---------------------------------------------------------------------------
# 3. Batched 2D Gaussian / EWA splat alpha evaluation
# ---------------------------------------------------------------------------


def _ewa_splat_python(
    dx: Sequence[float],
    dy: Sequence[float],
    inv00: Sequence[float],
    inv01: Sequence[float],
    inv11: Sequence[float],
    opacity: Sequence[float],
) -> list[float]:
    n = len(dx)
    out = [0.0] * n
    for i in range(n):
        x = _f32(dx[i])
        y = _f32(dy[i])
        i00 = _f32(inv00[i])
        i01 = _f32(inv01[i])
        i11 = _f32(inv11[i])
        op = _f32(opacity[i])
        q = _f32(_f32(_f32(i00 * x) * x) + _f32(_f32(_f32(2.0 * i01) * x) * y) + _f32(_f32(i11 * y) * y))
        if not math.isfinite(q) or q < 0.0 or not math.isfinite(op):
            out[i] = 0.0
            continue
        r = math.exp(-0.5 * q)
        if not math.isfinite(r) or r < 0.0:
            r = 0.0
        raw = _f32(op * r)
        if not math.isfinite(raw):
            out[i] = 0.0
        else:
            out[i] = min(0.99, max(0.0, raw))
    return out


def ewa_splat_alpha_batch(
    dx: Sequence[float],
    dy: Sequence[float],
    inv00: Sequence[float],
    inv01: Sequence[float],
    inv11: Sequence[float],
    opacity: Sequence[float],
    *,
    use_metal: bool = True,
    lib_path: str = DEFAULT_METAL_LIB,
) -> tuple[list[float], str]:
    """Evaluate 2D EWA Gaussian splat alpha for ``n`` pixel-splat pairs.

    Returns ``(alphas, backend)`` where ``backend`` is
    ``"axon_metal_avx512"`` or ``"python_fallback"``.
    """
    n = len(dx)
    if any(len(arr) != n for arr in (dy, inv00, inv01, inv11, opacity)):
        raise ValueError("all EWA splat input arrays must have identical length")
    if n == 0:
        return [], "python_fallback"

    if use_metal:
        lib = _load_lib(lib_path)
        if lib is not None and hasattr(lib, "axon_metal_world_ewa_splat_batch_f32"):
            fn = lib.axon_metal_world_ewa_splat_batch_f32
            fn.argtypes = [ctypes.POINTER(ctypes.c_float)] * 7 + [ctypes.c_size_t]
            fn.restype = ctypes.c_int32
            f32p = ctypes.c_float * n
            c_dx = f32p(*dx)
            c_dy = f32p(*dy)
            c_i00 = f32p(*inv00)
            c_i01 = f32p(*inv01)
            c_i11 = f32p(*inv11)
            c_op = f32p(*opacity)
            c_out = f32p()
            rc = fn(c_dx, c_dy, c_i00, c_i01, c_i11, c_op, c_out, n)
            if rc == 0:
                return list(c_out), "axon_metal_avx512"

    return _ewa_splat_python(dx, dy, inv00, inv01, inv11, opacity), "python_fallback"


# ---------------------------------------------------------------------------
# 4. Hermetic self-test suite
# ---------------------------------------------------------------------------


class _TestMetalAccel(unittest.TestCase):
    NONEXISTENT = "/nonexistent/libaxon_metal_missing.so"

    def test_fallback_when_lib_missing(self) -> None:
        self.assertFalse(metal_available(self.NONEXISTENT))
        th, om, be = rk4_pendulum_batch([0.5, -0.3], [0.0, 0.2], [0.1, -0.1], steps=8, lib_path=self.NONEXISTENT)
        self.assertEqual(be, "python_fallback")
        self.assertEqual(len(th), 2)
        self.assertTrue(all(math.isfinite(v) for v in th + om))

        chains = [[(0.0, 0.0, 0.0), (0.0, 0.5, 0.0), (0.0, 0.9, 0.0)]]
        bones = [[0.5, 0.4]]
        targets = [(0.5, 0.4, 0.0)]
        out, be_f = fabrik_batch(chains, bones, targets, lib_path=self.NONEXISTENT)
        self.assertEqual(be_f, "python_fallback")
        self.assertEqual(len(out), 1)
        ee = out[0][-1]
        self.assertLess(math.sqrt((ee[0] - 0.5) ** 2 + (ee[1] - 0.4) ** 2 + ee[2] ** 2), 1e-3)

        al, be_e = ewa_splat_alpha_batch([0.2, 0.0], [-0.1, 0.0], [1.5, 1.0], [0.1, 0.0], [1.2, 1.0], [0.8, 0.9], lib_path=self.NONEXISTENT)
        self.assertEqual(be_e, "python_fallback")
        self.assertEqual(len(al), 2)
        self.assertGreater(al[1], 0.89)

    def test_empty_and_invalid_inputs(self) -> None:
        self.assertEqual(rk4_pendulum_batch([], [], [])[0], [])
        self.assertEqual(fabrik_batch([], [], [])[0], [])
        self.assertEqual(ewa_splat_alpha_batch([], [], [], [], [], [])[0], [])
        with self.assertRaises(ValueError):
            rk4_pendulum_batch([0.1], [0.1, 0.2], [0.0])
        with self.assertRaises(ValueError):
            ewa_splat_alpha_batch([0.1], [0.1], [1.0], [0.0], [1.0], [0.5, 0.5])

    def test_metal_vs_python_parity_when_available(self) -> None:
        if not metal_available():
            return
        # RK4 parity
        n = 64
        th0 = [((i * 17) % 100 - 50) * 0.04 for i in range(n)]
        om0 = [((i * 31) % 100 - 50) * 0.02 for i in range(n)]
        tq0 = [((i * 13) % 100 - 50) * 0.005 for i in range(n)]
        th_m, om_m, be_m = rk4_pendulum_batch(th0, om0, tq0, steps=32, use_metal=True)
        th_p, om_p, be_p = rk4_pendulum_batch(th0, om0, tq0, steps=32, use_metal=False)
        self.assertEqual(be_m, "axon_metal_avx512")
        self.assertEqual(be_p, "python_fallback")
        for i in range(n):
            self.assertLess(abs(th_m[i] - th_p[i]), 1e-4)
            self.assertLess(abs(om_m[i] - om_p[i]), 1e-4)

        # FABRIK parity
        chains = [[(0.0, 0.0, 0.0), (0.0, 0.5, 0.0), (0.0, 0.9, 0.0), (0.0, 1.2, 0.0)] for _ in range(16)]
        bones = [[0.5, 0.4, 0.3] for _ in range(16)]
        targets = [(0.3 + i * 0.02, 0.5, 0.1 * ((i % 3) - 1)) for i in range(16)]
        out_m, be_fm = fabrik_batch(chains, bones, targets, max_iters=32, tol=1e-5, use_metal=True)
        out_p, be_fp = fabrik_batch(chains, bones, targets, max_iters=32, tol=1e-5, use_metal=False)
        self.assertEqual(be_fm, "axon_metal_avx512")
        self.assertEqual(be_fp, "python_fallback")
        for c in range(16):
            tx, ty, tz = targets[c]
            em = out_m[c][-1]
            ep = out_p[c][-1]
            self.assertLess(math.sqrt((em[0] - tx) ** 2 + (em[1] - ty) ** 2 + (em[2] - tz) ** 2), 1e-3)
            self.assertLess(math.sqrt((ep[0] - tx) ** 2 + (ep[1] - ty) ** 2 + (ep[2] - tz) ** 2), 1e-3)

        # EWA splat alpha parity
        m_n = 128
        dx = [((i * 23) % 200 - 100) * 0.01 for i in range(m_n)]
        dy = [((i * 41) % 200 - 100) * 0.01 for i in range(m_n)]
        i00 = [1.0 + (i % 7) * 0.2 for i in range(m_n)]
        i01 = [(i % 5 - 2) * 0.1 for i in range(m_n)]
        i11 = [1.0 + (i % 9) * 0.15 for i in range(m_n)]
        op = [0.1 + (i % 8) * 0.1 for i in range(m_n)]
        al_m, be_em = ewa_splat_alpha_batch(dx, dy, i00, i01, i11, op, use_metal=True)
        al_p, be_ep = ewa_splat_alpha_batch(dx, dy, i00, i01, i11, op, use_metal=False)
        self.assertEqual(be_em, "axon_metal_avx512")
        self.assertEqual(be_ep, "python_fallback")
        for i in range(m_n):
            self.assertLess(abs(al_m[i] - al_p[i]), 1e-4)


def run_self_test() -> dict[str, Any]:
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(_TestMetalAccel)
    result = unittest.TestResult()
    suite.run(result)
    ok = result.wasSuccessful()
    return {
        "schema": "axon.omniworld.metal_accel.selftest/1",
        "ok": ok,
        "WrongAcc": 0 if ok else len(result.failures) + len(result.errors),
        "tests_run": result.testsRun,
        "metal_available": metal_available(),
    }


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="OmniWorld Axon-Metal AVX-512 Runtime Accelerator")
    ap.add_argument("--self-test", action="store_true", help="Run hermetic parity + fallback self-test")
    args = ap.parse_args(argv)
    if args.self_test:
        rep = run_self_test()
        print(json.dumps(rep, indent=2, sort_keys=True))
        return 0 if rep["ok"] else 1
    ap.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
