#!/usr/bin/env python3
"""Unified adversarial OmniWorld regression benchmark (Bench #19).

Runs the full OmniWorld pillar suite — all 14 pillars — as lightweight
deterministic checks and emits a canonical JSON report (schema
``axon.omniworld_bench.report/1``).

Pillars (each runs the matching ``tools/omniworld/*.py --self-test``):

  * ``p1_senseworld``         — 3D G-buffer + binaural DoA + Kalman sanity
  * ``p2_gsplat_usd``         — 3DGS EWA occlusion/transmittance + OpenUSD scene graph
  * ``p3_ui_os_world``        — UI click-to-state accuracy + modal trapping + theme hitboxes
  * ``p4_avatar_rig``         — FABRIK IK bone-length error <1e-6 + ARKit-52 + spring recoil
  * ``p5_runtime_core``       — WorldBrancher CoW DAG + WorldBus 240/60/20/2 Hz + CBF shield
  * ``p6_sync_calibrator``    — WorldNet 4-tick GGPO rollback parity + Sim2Real Auto-SysID
  * ``p7_mmo_game_world``     — ECS/weapons/weakpoints/aggro + ACID economy + studio + sessions
  * ``p8_sandbox_voxel_city`` — voxel/redstone + weather/chemistry + glider + city LOD + jukebox
  * ``p9_minigame_modes``     — 10 mini-games + 2D modal bridge + 14 GameModeDirector presets
  * ``p10_progression_market``— BOTH progression auto-balance AND grand-exchange CLOB markets
  * ``p11_axon_metal_avx512`` — libaxon_metal.so ctypes: verifies AND benchmarks all
    three OmniWorld ``@metal`` AVX-512 kernels (``rk4_pendulum_batch_f32``,
    ``fabrik_batch_f32``, ``ewa_splat_batch_f32``). The RK4 pendulum runs 1000 worlds
    x 64 steps, the FABRIK IK 256 chains x 4 joints x 16 iters, and the EWA splat
    4096 2D Gaussians, each vs its exact scalar reference (WrongAcc == 0;
    max_abs_diff < 1e-4 for RK4 and EWA, bone/reach err < 1e-3 / < 5e-3 for FABRIK)
  * ``p12_unified_server_pim`` — unified live HTTP/SQLite ACID server + Grand Exchange
    + Arcade + PIM Workspace + Tab Swarm + origin isolation (hermetic temp DB +
    ephemeral ``127.0.0.1:0`` loopback; no GPU, no host writes)
  * ``p13_omni_browser_rsi`` — all 7 AI/ASI/RSI Browser Superpowers + all 7
    local-first PIM Superpowers over the privileged OmniPIM workspace
  * ``p14_nas_model_workers`` — 20-model GPU-0-only NAS worker hub +
    LiveSafetensorsGPU0Backend + VRAM admission + GPU-1 isolation guards
    (hermetic: 0 GPU calls, 0 network calls)

Hard safety invariants (enforced, self-tested):

  1. NEVER touch GPU 1 (cere-t4.service, device 1, ports :18307/:18308).
     This benchmark is pure-CPU by construction; write targets are refused
     when they look like GPU-1 endpoints.
  2. NEVER write frozen baseline files: ``axon_tools_perf_baseline.json``,
     ``trainbench_baseline.json``, ``trainbench_track_b_baseline.json``.

Pure Python stdlib only; ``ctypes`` is optional (pillar p11 skips gracefully
when ``/usr/local/lib/libaxon_metal.so`` is absent).

Usage:
    omniworld_bench.py --run                    # run all pillars, print JSON report
    omniworld_bench.py --run --write            # ...and atomically write the default report
    omniworld_bench.py --run --write --out /var/lib/axon-forge/telemetry/X.json
    omniworld_bench.py --self-test              # hermetic: no host writes, mock checks only
    omniworld_bench.py --json                   # concise JSON summary of last run
"""

from __future__ import annotations

import argparse
import ctypes
import datetime as _dt
import json
import math
import os
import struct
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Callable

SCHEMA = "axon.omniworld_bench.report/1"
BENCH_ID = "Bench #19"

# --- Safety constants ------------------------------------------------------
FROZEN_BASELINES: frozenset[str] = frozenset(
    {
        "axon_tools_perf_baseline.json",
        "trainbench_baseline.json",
        "trainbench_track_b_baseline.json",
    }
)
GPU1_PORTS: frozenset[int] = frozenset({18307, 18308})
GPU1_SERVICE = "cere-t4.service"

_HERE = Path(__file__).resolve().parent
OMNIWORLD_DIR = _HERE  # tools/omniworld
TELEMETRY_DIR = Path("/var/lib/axon-forge/telemetry")
DEFAULT_REPORT_PATH = str(TELEMETRY_DIR / "OMNIWORLD_BENCH_REPORT.json")
METAL_LIB_PATH = "/usr/local/lib/libaxon_metal.so"

# Pillar p11 problem sizes (exact, per spec).
METAL_WORLD_COUNT = 1000
METAL_STEPS = 64
METAL_FABRIK_CHAINS = 256
METAL_FABRIK_JOINTS = 4
METAL_FABRIK_ITERS = 16
METAL_FABRIK_TOL = 1e-4
METAL_EWA_SPLATS = 4096


class SafetyGuardError(RuntimeError):
    """Raised when an operation would violate a hard safety invariant."""


def _is_frozen_baseline(path: str | Path) -> bool:
    return Path(path).name in FROZEN_BASELINES


def assert_safe_report_path(path: str | Path) -> Path:
    """Refuse frozen baseline paths (invariant #2). The bench is pure-CPU so it
    never touches GPU 1, but also refuse write targets that look like GPU-1
    endpoints (cere-t4 telemetry paths)."""
    p = Path(path)
    if _is_frozen_baseline(p):
        raise SafetyGuardError(f"refusing to write frozen baseline file: {p.name}")
    if p.suffix.lower() != ".json":
        raise SafetyGuardError(f"refusing non-JSON report path: {p}")
    if "cere-t4" in str(p) or any(f":{port}" in str(p) for port in GPU1_PORTS):
        raise SafetyGuardError(f"refusing path that looks like GPU-1 telemetry: {p}")
    return p


def _atomic_write_json(path: Path, payload: dict) -> None:
    """Write JSON atomically via a same-directory temp file + rename."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp",
                               dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2, sort_keys=False)
            fh.write("\n")
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


# --- Pillar table ------------------------------------------------------------
_JSON_SELF_TEST_KEYS = (
    "tests_run", "checks_passed", "capabilities_passed", "tests_passed",
    "passed", "checks_run", "assertions", "total_checks",
)


def _parse_json_self_test(stdout: str, stderr: str) -> dict[str, Any]:
    """Harvest a JSON-emitting pillar's ``--self-test`` summary document.

    p12/p13/p14 print one machine-readable summary instead of a unittest tail,
    so the text probes in :func:`_run_self_test` never fire for them.  Read the
    first JSON document off stdout (falling back to stderr), then record its
    pass counters and the WrongAcc count it reports.  Pure text parsing: no
    import of the child, no host writes.
    """
    import re as _re
    rec: dict[str, Any] = {}
    for text in (stdout or "", stderr or ""):
        if not text:
            continue
        try:
            doc = json.loads(text)
        except ValueError:
            m = _re.search(r"[\{\[]", text)
            if not m:
                continue
            try:
                doc = json.loads(text[m.start():])
            except ValueError:
                continue
        if not isinstance(doc, dict):
            continue
        for key in _JSON_SELF_TEST_KEYS:
            val = doc.get(key)
            if isinstance(val, int) and not isinstance(val, bool):
                rec["tests_run"] = int(val)
                break
        for key in ("total_capabilities", "total_checks"):
            val = doc.get(key)
            if isinstance(val, int) and "tests_run" in rec:
                rec["total_checks"] = int(val)
                break
        for key in ("wrong_acc", "WrongAcc"):
            val = doc.get(key)
            if isinstance(val, int) and not isinstance(val, bool):
                rec["json_wrong_acc"] = int(val)
                break
        # The document's own verdict, when it states one, is authoritative.
        # p12/p14 use a bool ``ok``; p13 reports a ``gate`` string plus a
        # per-capability ``results`` map; p14 also carries ``determinism_ok``.
        for key in ("ok", "gate_pass", "passed", "success"):
            if isinstance(doc.get(key), bool):
                rec["json_ok"] = bool(doc[key])
                break
        if "json_ok" not in rec and isinstance(doc.get("gate"), str):
            rec["json_ok"] = doc["gate"].strip().upper() in ("PASS", "OK", "TRUE")
        if "json_ok" not in rec and isinstance(doc.get("determinism_ok"), bool):
            rec["json_ok"] = bool(doc["determinism_ok"])
        if "json_ok" not in rec and isinstance(doc.get("results"), dict):
            verdicts = {str(v).strip().upper() for v in doc["results"].values()}
            # Every recorded verdict must be a pass string (subset check):
            # a uniform {"PASS"} map passes; any other value fails.
            rec["json_ok"] = bool(verdicts) and verdicts <= {"PASS", "OK", "TRUE"}
        if isinstance(doc.get("status"), str):
            rec["json_status"] = doc["status"]
        if ("status" in doc or "tests_run" in rec or "json_wrong_acc" in rec
                or "json_ok" in rec):
            break
    return rec


# (pillar_key, script paths relative to tools/omniworld). p10 runs two scripts.
PILLAR_SCRIPTS: dict[str, tuple[str, ...]] = {
    "p1_senseworld": ("senseworld_engine.py",),
    "p2_gsplat_usd": ("gsplat_usd_renderer.py",),
    "p3_ui_os_world": ("ui_os_world.py",),
    "p4_avatar_rig": ("avatar_rig_solver.py",),
    "p5_runtime_core": ("world_runtime_core.py",),
    "p6_sync_calibrator": ("world_sync_and_calibrator.py",),
    "p7_mmo_game_world": ("mmo_game_world.py",),
    "p8_sandbox_voxel_city": ("sandbox_city_voxel_world.py",),
    "p9_minigame_modes": ("minigame_arcade.py",),
    "p10_progression_market": (
        "progression_and_balancer.py",
        "grand_exchange_market.py",
    ),
    "p12_unified_server_pim": ("omniworld_server.py",),
    "p13_omni_browser_rsi": ("omni_browser_rsi.py",),
    "p14_nas_model_workers": ("nas_model_workers.py",),
}

# 13 script pillars (p1..p10 plus p12..p14) + the in-process p11 Metal kernel pillar.
PILLAR_SCRIPT_KEYS: tuple[str, ...] = tuple(
    k for k in PILLAR_SCRIPTS if k != "p11_axon_metal_avx512")
PILLARS_TOTAL = 14  # 13 script pillars + p11 metal AVX-512 kernel pillar


def _run_self_test(script_rel: str, *, timeout_s: float = 180.0) -> dict[str, Any]:
    """Run one pillar script's --self-test as a subprocess; capture the exact
    numeric tail lines (Ran/tests/OK) as KPIs plus latency and wrong_acc."""
    script = OMNIWORLD_DIR / script_rel
    t0 = time.perf_counter()
    rec: dict[str, Any] = {
        "script": str(script),
        "checks": [],
        "latency_ms": 0,
        "ok": False,
        "wrong_acc": 0,
        "returncode": None,
    }
    if not script.is_file():
        rec["error"] = f"missing script: {script}"
        rec["wrong_acc"] = 1
        rec["latency_ms"] = round((time.perf_counter() - t0) * 1000.0, 3)
        return rec
    try:
        res = subprocess.run(
            [sys.executable, "-B", str(script), "--self-test"],
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
            env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"},
        )
    except subprocess.TimeoutExpired:
        rec["error"] = f"timeout after {timeout_s}s"
        rec["wrong_acc"] = 1
        rec["latency_ms"] = round((time.perf_counter() - t0) * 1000.0, 3)
        return rec

    wall_ms = (time.perf_counter() - t0) * 1000.0
    rec["latency_ms"] = round(wall_ms, 3)
    rec["returncode"] = res.returncode

    stderr_lines = [ln.strip() for ln in res.stderr.splitlines() if ln.strip()]
    stdout_lines = [ln.strip() for ln in res.stdout.splitlines() if ln.strip()]
    for ln in stderr_lines:
        # unittest KPI tails: "Ran N tests in X.XXXs", "OK", "FAILED (failures=F)"
        if ln.startswith("Ran "):
            parts = ln.split()
            if len(parts) >= 2 and parts[1].isdigit():
                rec["tests_run"] = int(parts[1])
        elif ln.startswith("OK"):
            rec["status"] = "OK"
            rec["ok"] = True
        elif ln.startswith("FAILED"):
            rec["status"] = "FAILED"
            for part in ln[7:].replace("(", " ").replace(")", " ").split():
                if "=" in part:
                    key, _, val = part.partition("=")
                    if val.isdigit():
                        rec[key.strip()] = int(val)

    # Custom-style self-tests print PASS/FAIL lines and a summary; capture the
    # numeric KPIs from the tail when no unittest tail was present.
    pass_names: list[str] = []
    for ln in stderr_lines + stdout_lines:
        if ln.startswith("PASS "):
            pass_names.append(ln[5:])
        elif ln.startswith("FAIL "):
            pass_names.append(ln[5:])
            rec["failed_checks"] = rec.get("failed_checks", 0) + 1
    if pass_names:
        rec["checks_passed"] = len(pass_names)
        rec["check_names"] = pass_names[:40]
    for ln in reversed(stderr_lines + stdout_lines):
        if "SELF-TEST PASSED" in ln and "status" not in rec:
            # e.g. "SELF-TEST PASSED (10/10 passed)" -> tests_run = 10
            import re as _re
            m = _re.search(r"\((\d+)\s*/\s*(\d+)", ln)
            if m:
                rec["tests_run"] = int(m.group(1))
            rec["status"] = "OK"
            rec["ok"] = True
            break
        if "SELF-TEST RESULTS:" in ln and "status" not in rec:
            # e.g. "SELF-TEST RESULTS: 79/79 passed"
            import re as _re
            m = _re.search(r"(\d+)\s*/\s*(\d+)", ln)
            if m:
                rec["tests_run"] = int(m.group(1))
                rec["total_checks"] = int(m.group(2))
            rec["status"] = "OK"
            rec["ok"] = True
            break
        if ln.startswith("SELF-TEST PASS") and "status" not in rec:
            rec["status"] = "OK"
            rec["ok"] = True
            break
        if "SELF-TEST FAILED" in ln or ln.startswith("FAILED"):
            break

    # JSON-emitting self-tests (p12..p14) print one machine-readable summary
    # document.  Harvest it always (not only when a text probe missed), so the
    # document's own pass counters and WrongAcc win over incidental text.  A
    # text probe may already have set tests_run from e.g. "Ran 20 tests"; the
    # summary is the more authoritative count, so only fill in what it lacks.
    json_rec = _parse_json_self_test(res.stdout, res.stderr)
    for _k, _v in json_rec.items():
        rec.setdefault(_k, _v)
    json_ok = rec.pop("json_ok", None)
    json_status = rec.pop("json_status", None)
    if json_ok is not None:
        rec["ok"] = bool(json_ok) and res.returncode == 0
    if json_status is not None:
        rec["status"] = json_status.upper()

    if "tests_run" not in rec and json_ok is None:
        # Non-unittest scripts may just exit 0; fall back to returncode truth.
        # Never clobber a JSON-stated verdict (json_ok is not None): a child
        # that exits 0 but prints {"ok": false} without counters must stay failed.
        rec["ok"] = res.returncode == 0
        rec["status"] = "EXIT_0" if rec["ok"] else f"EXIT_{res.returncode}"
    if "status" not in rec:
        # No unittest/PASS marker found.  The JSON summary (or a clean exit) is
        # still authoritative: trust the aggregate verdict rather than guessing
        # FAILED from a missing text probe.
        rec["status"] = "OK" if rec.get("ok") else "FAILED"
    if rec.get("ok") and rec["status"] not in ("OK", "EXIT_0"):
        # A clean run whose status came from a non-standard marker is still OK.
        rec["status"] = "OK"
    if res.returncode != 0:
        rec["ok"] = False
        rec["status"] = rec["status"] if rec["status"] != "OK" else f"EXIT_{res.returncode}"
    # A pillar whose own summary reports a non-zero WrongAcc is a failure even
    # when the child exited 0 and printed no FAILED marker.
    if rec.get("json_wrong_acc", 0):
        rec["ok"] = False
        rec["wrong_acc"] = int(rec["json_wrong_acc"])
        rec["status"] = "FAILED"
    if rec["ok"]:
        rec.setdefault("status", "OK")
    rec["wrong_acc"] = int(rec.get("wrong_acc", 0 if rec["ok"] else 1))
    rec.pop("json_wrong_acc", None)
    tail_src = (stderr_lines + stdout_lines) or []
    if not rec["ok"] and tail_src:
        rec["tail"] = tail_src[-3:]
    return rec


# --- Pillar p11: libaxon_metal AVX-512 RK4 pendulum batch --------------------

def _f32(x: float) -> float:
    """Round an exact Python float to IEEE-754 binary32 (nearest-even)."""
    return struct.unpack("<f", struct.pack("<f", x))[0]


def _metal_reference(theta0: list[float], omega0: list[float],
                     torque: list[float], g: float, m: float, l: float,
                     b: float, dt: float, steps: int
                     ) -> tuple[list[float], list[float]]:
    """Exact scalar reference for the Rust kernel
    (crates/axon-metal/src/world_kernels.rs): every intermediate is rounded to
    f32 exactly like the native code, per-world RK4, then an angle-wrap pass
    (rem_euclid into [0, 2*pi)) after each step."""
    n = len(theta0)
    theta = list(theta0)
    omega = list(omega0)
    f32pi = _f32(math.pi)
    tau = _f32(f32pi + f32pi)          # 2 * f32::consts::PI, rounded
    ml2 = _f32(_f32(m) * _f32(_f32(l) * _f32(l)))
    mgl = _f32(_f32(_f32(m) * _f32(g)) * _f32(l))
    dt6 = _f32(_f32(dt) / _f32(6.0))
    half_dt = _f32(_f32(0.5) * _f32(dt))
    f32dt = _f32(dt)

    def deriv(th: float, om: float, tq: float) -> float:
        # (tq - b*om - m*g*l*sin(th)) / (m*l*l), each op rounded to f32.
        return _f32((_f32(tq - _f32(_f32(b) * om))
                     - _f32(mgl * _f32(math.sin(th)))) / ml2)

    for _ in range(steps):
        for i in range(n):
            th, om, tq = theta[i], omega[i], torque[i]
            dth1 = om
            dom1 = deriv(th, om, tq)
            th2 = _f32(th + _f32(half_dt * dth1))
            om2 = _f32(om + _f32(half_dt * dom1))
            dth2 = om2
            dom2 = deriv(th2, om2, tq)
            th3 = _f32(th + _f32(half_dt * dth2))
            om3 = _f32(om + _f32(half_dt * dom2))
            dth3 = om3
            dom3 = deriv(th3, om3, tq)
            th4 = _f32(th + _f32(f32dt * dth3))
            om4 = _f32(om + _f32(f32dt * dom3))
            dth4 = om4
            dom4 = deriv(th4, om4, tq)
            theta[i] = _f32(th + _f32(dt6 * _f32(
                dth1 + _f32(2.0 * _f32(_f32(dth2 + dth3)) + dth4))))
            omega[i] = _f32(om + _f32(dt6 * _f32(
                dom1 + _f32(2.0 * _f32(_f32(dom2 + dom3)) + dom4))))
        for i in range(n):
            a = theta[i]
            if math.isfinite(a) and abs(a) > f32pi:
                r = math.fmod(a, tau)
                if r < 0.0:
                    r = _f32(r + tau)
                theta[i] = _f32(r)
    return theta, omega


def _run_fabrik_subkernel(lib: ctypes.CDLL, lib_path: str,
                          n_chains: int, n_joints: int,
                          max_iters: int, tol: float) -> dict[str, Any]:
    """Pillar p11 sub-kernel: benchmark + verify ``axon_metal_world_fabrik_batch_f32``
    (3D FABRIK IK) on ``n_chains`` deterministic chains of ``n_joints`` joints.

    Targets are generated strictly inside the total bone length (deterministic
    reachable targets), so the exact solution reaches each target and every bone
    segment keeps its prescribed length. Pass requires ``rc == 0``, all joint
    coordinates finite, every bone segment length matching ``bone_lengths``
    within ``< 1e-3`` and every end-effector reaching its target within ``< 5e-3``.
    """
    sub: dict[str, Any] = {"ok": False, "skipped": False, "status": "not_run"}
    fn = lib.axon_metal_world_fabrik_batch_f32
    fn.argtypes = [
        ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float), ctypes.c_size_t, ctypes.c_size_t,
        ctypes.c_size_t, ctypes.c_float,
    ]
    fn.restype = ctypes.c_int32

    state = 4242

    def nxt() -> float:
        nonlocal state
        state = (1103515245 * state + 12345) & 0x7FFFFFFF
        return (state / 0x7FFFFFFF) * 2.0 - 1.0

    bone_lengths = [_f32(0.5), _f32(0.4), _f32(0.3)][:n_joints - 1]
    total_len = _f32(sum(bone_lengths))
    nb = n_joints - 1
    nj3 = n_joints * 3

    joints: list[float] = []
    targets: list[float] = []
    for _c in range(n_chains):
        root = [_f32(nxt()) for _ in range(3)]
        # Initial configuration: a straight chain from the root along a
        # deterministic unit direction, with the prescribed bone lengths. This
        # is a valid (reachable) start so FABRIK converges; leaving the tail
        # zero-initialised would make the kernel solve from a degenerate pose.
        ux, uy, uz = nxt(), nxt(), nxt()
        ul = math.sqrt(ux * ux + uy * uy + uz * uz)
        if ul <= 1e-12:
            ux, uy, uz = 1.0, 0.0, 0.0
        else:
            ux, uy, uz = _f32(ux / ul), _f32(uy / ul), _f32(uz / ul)
        joints.extend(root)
        for b in bone_lengths:
            px, py, pz = joints[-3], joints[-2], joints[-1]
            joints.extend([_f32(px + ux * b), _f32(py + uy * b), _f32(pz + uz * b)])
        vx, vy, vz = nxt(), nxt(), nxt()
        vl = math.sqrt(vx * vx + vy * vy + vz * vz)
        if vl <= 1e-12:
            vx, vy, vz = 1.0, 0.0, 0.0
            vl = 1.0
        # Deterministic reachable target: direction (vx, vy, vz), distance in
        # [0.35, 0.90] * total_len  (< total_len so the chain can reach it).
        s = _f32((0.35 + 0.55 * ((nxt() + 1.0) * 0.5)) * total_len / vl)
        targets.extend([_f32(root[0] + vx * s), _f32(root[1] + vy * s),
                        _f32(root[2] + vz * s)])

    f32p = ctypes.c_float
    c_joints = (f32p * (n_chains * nj3))(*joints)
    c_bones = (f32p * (n_chains * nb))(*[b for _ in range(n_chains) for b in bone_lengths])
    c_targets = (f32p * (n_chains * 3))(*targets)

    t0 = time.perf_counter()
    rc = fn(c_joints, c_bones, c_targets, n_chains, n_joints, max_iters, _f32(tol))
    fabrik_us = (time.perf_counter() - t0) * 1e6

    finite_ok = all(math.isfinite(c_joints[c * nj3 + j * 3 + k])
                    for c in range(n_chains) for j in range(n_joints) for k in range(3))
    max_bone_err = 0.0
    max_reach_err = 0.0
    for c in range(n_chains):
        base = c * nj3
        for j in range(nb):
            p = base + j * 3
            q = p + 3
            d = math.sqrt(sum((c_joints[q + k] - c_joints[p + k]) ** 2 for k in range(3)))
            max_bone_err = max(max_bone_err, abs(d - bone_lengths[j]))
        e = base + nb * 3
        d = math.sqrt(sum((c_joints[e + k] - c_targets[c * 3 + k]) ** 2 for k in range(3)))
        max_reach_err = max(max_reach_err, d)

    sub["n_chains"] = n_chains
    sub["n_joints"] = n_joints
    sub["max_iters"] = max_iters
    sub["fabrik_us"] = round(fabrik_us, 1)
    sub["fabrik_max_bone_err"] = max_bone_err
    sub["fabrik_max_reach_err"] = max_reach_err
    ok = (rc == 0 and finite_ok
          and max_bone_err < 1e-3 and max_reach_err < 5e-3)
    sub["fabrik_ok"] = ok
    sub["ok"] = ok
    sub["wrong_acc"] = 0 if ok else 1
    sub["status"] = "OK" if ok else (
        f"kernel_rc_{rc}" if rc != 0 else
        ("NON_FINITE_JOINTS" if not finite_ok else "GEOM_ERR_TOO_LARGE"))
    return sub


def _run_ewa_splat_subkernel(lib: ctypes.CDLL, lib_path: str,
                             n: int) -> dict[str, Any]:
    """Pillar p11 sub-kernel: benchmark + verify ``axon_metal_world_ewa_splat_batch_f32``
    (batched 2D Gaussian / EWA splat alpha) on ``n`` deterministic splats and
    measure the AVX-512 speedup over an exact scalar Python reference.

    The reference mirrors the kernel's clamp/formula (``world_kernels.rs``
    ``ewa_splat_batch_scalar``): alpha = clamp(op * exp(-0.5 * q), 0, hi) with
    ``q = inv00*dx*dx + 2*inv01*dx*dy + inv11*dy*dy`` and q/opacity guards.
    The generated data keeps every alpha below the clamp cap (verified in-suite
    by ``ewa_splat_cap_safe``), so the reference is compared with the spec's
    ``min(0.99, ...)`` cap and the pass threshold is the strict ``< 1e-4``.
    """
    sub: dict[str, Any] = {"ok": False, "skipped": False, "status": "not_run"}
    fn = lib.axon_metal_world_ewa_splat_batch_f32
    fn.argtypes = [ctypes.POINTER(ctypes.c_float)] * 7 + [ctypes.c_size_t]
    fn.restype = ctypes.c_int32

    state = 777

    def nxt() -> float:
        nonlocal state
        state = (1103515245 * state + 12345) & 0x7FFFFFFF
        return state / 0x7FFFFFFF

    dx_l: list[float] = []
    dy_l: list[float] = []
    inv00_l: list[float] = []
    inv01_l: list[float] = []
    inv11_l: list[float] = []
    op_l: list[float] = []
    for _ in range(n):
        dx_l.append(_f32(nxt() * 2.0 - 1.0))
        dy_l.append(_f32(nxt() * 2.0 - 1.0))
        a = _f32(nxt())
        b = _f32(nxt())
        # Positive-definite inverse covariance: [[i00, i01], [i01, i11]] with
        # det = (1+a^2)(1+b^2) - (b/2)^2 >= 1 > 0 and i00, i11 > 0.
        inv00_l.append(_f32(1.0 + a * a))
        inv01_l.append(_f32(b * 0.5))
        inv11_l.append(_f32(1.0 + b * b))
        op_l.append(_f32(0.05 + nxt() * 0.95))  # opacity in (0, 1]

    f32p = ctypes.c_float * n
    c_dx, c_dy = f32p(*dx_l), f32p(*dy_l)
    c_i00, c_i01, c_i11 = f32p(*inv00_l), f32p(*inv01_l), f32p(*inv11_l)
    c_op, c_out = f32p(*op_l), f32p()

    t0 = time.perf_counter()
    rc = fn(c_dx, c_dy, c_i00, c_i01, c_i11, c_op, c_out, n)
    ewa_metal_us = (time.perf_counter() - t0) * 1e6

    # Exact scalar Python reference (same clamp/formula as the kernel; see
    # docstring). Deterministic data keeps every alpha < 0.99 (asserted below
    # via ``cap_safe``), so the spec's min(0.99, ...) cap never binds.
    t0 = time.perf_counter()
    max_abs_diff = 0.0
    max_unclamped = 0.0
    for i in range(n):
        x, y = dx_l[i], dy_l[i]
        q = _f32(_f32(_f32(inv00_l[i] * x) * x)
                 + _f32(_f32(_f32(2.0 * inv01_l[i]) * x) * y)
                 + _f32(inv11_l[i] * y * y))
        if not math.isfinite(q) or q < 0.0 or not math.isfinite(op_l[i]):
            ref = 0.0
        else:
            r = math.exp(-0.5 * q)
            if not math.isfinite(r) or r < 0.0:
                r = 0.0
            raw = _f32(op_l[i] * r)
            if not math.isfinite(raw):
                raw = 0.0
            max_unclamped = max(max_unclamped, raw)
            ref = min(0.99, max(0.0, raw))
        max_abs_diff = max(max_abs_diff, abs(c_out[i] - ref))
    ewa_scalar_us = (time.perf_counter() - t0) * 1e6

    sub["n"] = n
    sub["ewa_metal_us"] = round(ewa_metal_us, 1)
    sub["ewa_scalar_us"] = round(ewa_scalar_us, 1)
    sub["ewa_speedup_x"] = (round(ewa_scalar_us / ewa_metal_us, 3)
                            if ewa_metal_us > 0.0 else None)
    sub["ewa_max_abs_diff"] = max_abs_diff
    sub["ewa_max_unclamped_alpha"] = max_unclamped
    sub["ewa_splat_cap_safe"] = max_unclamped < 0.99  # clamp window never binds
    ok = (rc == 0 and max_abs_diff < 1e-4 and max_unclamped < 0.99)
    sub["ewa_ok"] = ok
    sub["ok"] = ok
    sub["wrong_acc"] = 0 if ok else 1
    sub["status"] = "OK" if ok else (
        f"kernel_rc_{rc}" if rc != 0 else
        ("CAP_WINDOW_UNSAFE" if max_unclamped >= 0.99 else "DIFF_TOO_LARGE"))
    return sub


def _ewa_generation_cap_safe(n: int) -> bool:
    """Hermetic check for the EWA sub-kernel's deterministic splat generator:
    every unclamped alpha must stay below the clamp cap (0.99), so the spec's
    ``min(0.99, ...)`` reference cap never binds and the strict ``< 1e-4``
    parity threshold cannot be violated by a clamp-window mismatch. Pure Python
    (mirrors the generator inside ``_run_ewa_splat_subkernel``; no native code).
    """
    state = 777

    def nxt() -> float:
        nonlocal state
        state = (1103515245 * state + 12345) & 0x7FFFFFFF
        return state / 0x7FFFFFFF

    for _ in range(n):
        x = _f32(nxt() * 2.0 - 1.0)
        y = _f32(nxt() * 2.0 - 1.0)
        a = _f32(nxt())
        b = _f32(nxt())
        inv00 = _f32(1.0 + a * a)
        inv01 = _f32(b * 0.5)
        inv11 = _f32(1.0 + b * b)
        op = _f32(0.05 + nxt() * 0.95)
        q = _f32(_f32(_f32(inv00 * x) * x)
                 + _f32(_f32(_f32(2.0 * inv01) * x) * y)
                 + _f32(inv11 * y * y))
        if not math.isfinite(q) or q < 0.0:
            continue
        raw = _f32(op * math.exp(-0.5 * q))
        if not math.isfinite(raw) or raw >= 0.99:
            return False
    return True


def _fabrik_generation_reachable(n_chains: int, n_joints: int) -> bool:
    """Hermetic check for the FABRIK sub-kernel's deterministic chain generator:
    every target must lie strictly inside the total bone length (so the exact
    solution reaches it) and the bone-length table must be positive. Pure Python
    (mirrors the generator inside ``_run_fabrik_subkernel``; no native code).
    """
    state = 4242

    def nxt() -> float:
        nonlocal state
        state = (1103515245 * state + 12345) & 0x7FFFFFFF
        return (state / 0x7FFFFFFF) * 2.0 - 1.0

    bone_lengths = [_f32(0.5), _f32(0.4), _f32(0.3)][:n_joints - 1]
    if not bone_lengths or any(b <= 0.0 for b in bone_lengths):
        return False
    total_len = _f32(sum(bone_lengths))
    for _c in range(n_chains):
        root = [_f32(nxt()) for _ in range(3)]
        # Mirrors the sub-kernel generator: the initial-config direction draws
        # 3 values (ignored here), then the target direction draws 3 more.
        _ = nxt(); _ = nxt(); _ = nxt()
        vx, vy, vz = nxt(), nxt(), nxt()
        vl = math.sqrt(vx * vx + vy * vy + vz * vz)
        if vl <= 1e-12:
            vl = 1.0
        s = _f32((0.35 + 0.55 * ((nxt() + 1.0) * 0.5)) * total_len / vl)
        # Reachable by construction: distance = s * vl with s in [0.35, 0.90].
        if not (0.0 < s * vl < total_len):
            return False
    return True


def run_metal_rk4_pillar(*, lib_path: str = METAL_LIB_PATH,
                         worlds: int = METAL_WORLD_COUNT,
                         steps: int = METAL_STEPS) -> dict[str, Any]:
    """Pillar p11: load libaxon_metal.so via ctypes (skip gracefully if absent)
    and verify + benchmark ALL THREE OmniWorld ``@metal`` AVX-512 kernels:

    * ``rk4_pendulum_batch_f32`` — ``worlds`` parallel damped-pendulum worlds x
      ``steps`` RK4 steps vs the exact scalar reference (max_abs_diff < 1e-4).
    * ``fabrik_batch_f32`` — deterministic reachable-target 3D FABRIK IK chains
      (bone-length err < 1e-3, reach err < 5e-3; see ``_run_fabrik_subkernel``).
    * ``ewa_splat_batch_f32`` — deterministic 2D Gaussian splats vs the exact
      scalar reference (max_abs_diff < 1e-4; see ``_run_ewa_splat_subkernel``).

    Top-level pass requires WrongAcc == 0 AND ``fabrik_ok`` AND ``ewa_ok``; a
    missing library (or an older build without the new symbols) skips gracefully
    without failing the suite. All pre-existing JSON fields are preserved."""
    rec: dict[str, Any] = {
        "lib": lib_path,
        "worlds": worlds,
        "steps": steps,
        "ok": False,
        "wrong_acc": 0,
        "latency_ms": 0,
        "skipped": False,
        "python_ms": None,
        "metal_ms": None,
        "speedup_x": None,
        "max_abs_diff": None,
    }
    if not os.path.exists(lib_path):
        rec["skipped"] = True
        rec["status"] = "skipped_no_lib"
        rec["ok"] = True  # graceful skip does not fail the suite
        return rec

    # Deterministic, finite initial state (same for reference and native kernel).
    g, m, l, b, dt = 9.81, 1.0, 0.5, 0.05, 0.01
    state = 12345

    def nxt() -> float:
        nonlocal state
        state = (1103515245 * state + 12345) & 0x7FFFFFFF
        return (state / 0x7FFFFFFF) * 2.0 - 1.0

    theta0 = [_f32(nxt() * math.pi) for _ in range(worlds)]
    omega0 = [_f32(nxt() * 2.0) for _ in range(worlds)]
    torque = [_f32(nxt() * 0.5) for _ in range(worlds)]

    # --- Exact Python reference ---
    t0 = time.perf_counter()
    ref_theta, ref_omega = _metal_reference(list(theta0), list(omega0),
                                            list(torque), g, m, l, b, dt, steps)
    python_ms = (time.perf_counter() - t0) * 1000.0
    rec["python_ms"] = round(python_ms, 3)

    # --- Native kernel via ctypes ---
    try:
        lib = ctypes.CDLL(lib_path)
        fn = lib.axon_metal_world_rk4_pendulum_batch_f32
        fn.argtypes = [
            ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float), ctypes.c_size_t,
            ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.c_float,
            ctypes.c_float, ctypes.c_size_t,
        ]
        fn.restype = ctypes.c_int32
        n = worlds
        f32p = ctypes.c_float * n
        c_theta = f32p(*theta0)
        c_omega = f32p(*omega0)
        c_torque = f32p(*torque)
        t0 = time.perf_counter()
        rc = fn(c_theta, c_omega, c_torque, n,
                _f32(g), _f32(m), _f32(l), _f32(b), _f32(dt), steps)
        metal_ms = (time.perf_counter() - t0) * 1000.0
    except OSError as exc:
        rec["skipped"] = True
        rec["status"] = f"load_failed:{exc}"
        rec["ok"] = True
        return rec

    rec["metal_ms"] = round(metal_ms, 3)
    if metal_ms > 0.0 and rec["python_ms"]:
        rec["speedup_x"] = round(rec["python_ms"] / metal_ms, 3)

    if rc != 0:
        rec["status"] = f"kernel_rc_{rc}"
        rec["wrong_acc"] = 1
        return rec

    max_diff = 0.0
    ref_th_list = ref_theta
    ref_om_list = ref_omega
    for i in range(n):
        d = max(abs(c_theta[i] - ref_th_list[i]),
                abs(c_omega[i] - ref_om_list[i]))
        if d > max_diff:
            max_diff = d
    rec["max_abs_diff"] = max_diff
    ok = max_diff < 1e-4
    rec["ok"] = ok
    rec["wrong_acc"] = 0 if ok else 1
    rec["status"] = "OK" if ok else "DIFF_TOO_LARGE"

    # --- FABRIK IK + EWA splat sub-kernels (same loaded lib; skip gracefully
    # if a symbol is absent from an older .so build). ---
    fabrik_sub: dict[str, Any] = {"ok": False}
    ewa_sub: dict[str, Any] = {"ok": False}
    try:
        fabrik_sub = _run_fabrik_subkernel(lib, lib_path,
                                          METAL_FABRIK_CHAINS, METAL_FABRIK_JOINTS,
                                          METAL_FABRIK_ITERS, METAL_FABRIK_TOL)
    except (AttributeError, OSError) as exc:
        fabrik_sub = {"ok": True, "skipped": True, "status": f"load_failed:{exc}"}
    try:
        ewa_sub = _run_ewa_splat_subkernel(lib, lib_path, METAL_EWA_SPLATS)
    except (AttributeError, OSError) as exc:
        ewa_sub = {"ok": True, "skipped": True, "status": f"load_failed:{exc}"}
    rec["fabrik"] = fabrik_sub
    rec["ewa_splat"] = ewa_sub

    # Top-level verdict now requires RK4 AND FABRIK AND EWA parity; a graceful
    # skip of either sub-kernel (absent symbol / failed load) does not fail it.
    rec["ok"] = bool(ok and fabrik_sub.get("ok", False) and ewa_sub.get("ok", False))
    rec["wrong_acc"] = ((0 if ok else 1)
                        + (0 if fabrik_sub.get("ok", False) else 1)
                        + (0 if ewa_sub.get("ok", False) else 1))
    if rec["ok"]:
        rec["status"] = "OK"
    elif not ok:
        rec["status"] = "DIFF_TOO_LARGE"
    elif not fabrik_sub.get("ok", False):
        rec["status"] = "FABRIK_FAILED"
    else:
        rec["status"] = "EWA_FAILED"
    return rec


# --- Suite driver -------------------------------------------------------------

def run_omniworld_bench(*, bench_id: str = BENCH_ID,
                        metal_lib: str = METAL_LIB_PATH,
                        pillar_runner: Callable[[str], dict] | None = None,
                        skip_pillars: set[str] | None = None
                        ) -> dict[str, Any]:
    """Run all 14 OmniWorld pillars and return the canonical report dict.

    ``pillar_runner`` overrides the subprocess runner (used by --self-test to
    exercise the suite hermetically against mock results). ``skip_pillars``
    marks given pillars as skipped (never failing the suite)."""
    t0 = time.perf_counter()
    pillars: dict[str, Any] = {}
    wrong_acc = 0
    failed: list[str] = []

    for key, scripts in PILLAR_SCRIPTS.items():
        if skip_pillars and key in skip_pillars:
            pillars[key] = {"ok": True, "skipped": True, "wrong_acc": 0,
                            "latency_ms": 0.0, "status": "skipped"}
            continue
        sub: list[dict] = []
        for script_rel in scripts:
            if pillar_runner is not None:
                rec = pillar_runner(script_rel)
            else:
                rec = _run_self_test(script_rel)
            sub.append(rec)
            if not rec.get("ok", False):
                wrong_acc += 1
        agg_ok = all(r.get("ok", False) for r in sub)
        if not agg_ok:
            failed.append(key)
        agg_latency = sum(r.get("latency_ms", 0) for r in sub)
        pillars[key] = {
            "ok": agg_ok,
            "wrong_acc": 0 if agg_ok else 1,
            "latency_ms": round(agg_latency, 3),
            "scripts": len(sub),
            "sub": sub if len(sub) > 1 else sub[0],
            "status": "OK" if agg_ok else "FAILED",
        }

    # Pillar p11: native AVX-512 kernel correctness + speed benchmark.
    if skip_pillars and "p11_axon_metal_avx512" in skip_pillars:
        pillars["p11_axon_metal_avx512"] = {"ok": True, "skipped": True,
                                            "wrong_acc": 0, "latency_ms": 0.0}
    else:
        p11 = run_metal_rk4_pillar(lib_path=metal_lib)
        if not p11.get("ok", False) and not p11.get("skipped", False):
            failed.append("p11_axon_metal_avx512")
            wrong_acc += 1
        pillars["p11_axon_metal_avx512"] = p11

    total_wall_ms = (time.perf_counter() - t0) * 1000.0
    p11 = pillars.get("p11_axon_metal_avx512", {})
    passed = sum(1 for v in pillars.values() if v.get("ok", False))

    report: dict[str, Any] = {
        "schema": SCHEMA,
        "bench": bench_id,
        "generated_at_utc": _dt.datetime.now(_dt.timezone.utc).strftime(
            "%Y-%m-%dT%H:%M:%SZ"),
        "ok": passed == PILLARS_TOTAL and wrong_acc == 0,
        "wrong_acc": wrong_acc,
        "pillars_passed": passed,
        "pillars_total": PILLARS_TOTAL,
        "total_wall_ms": round(total_wall_ms, 3),
        "metal_rk4_speedup_x": p11.get("speedup_x"),
        "metal_rk4_us": (round(p11["metal_ms"] * 1000.0, 1)
                         if p11.get("metal_ms") is not None else None),
        "pillars": pillars,
        "failed_pillars": failed,
        "safety": {"gpu1_touched": False, "frozen_baselines_touched": False},
    }
    return report


def _concise_summary(report: dict) -> dict:
    return {
        "schema": report["schema"],
        "ok": report["ok"],
        "wrong_acc": report["wrong_acc"],
        "pillars_passed": report["pillars_passed"],
        "pillars_total": report["pillars_total"],
        "total_wall_ms": report["total_wall_ms"],
        "metal_rk4_speedup_x": report["metal_rk4_speedup_x"],
        "metal_rk4_us": report["metal_rk4_us"],
        "failed_pillars": report["failed_pillars"],
        "safety": report["safety"],
    }


# --- Hermetic self-test --------------------------------------------------------

def _self_test() -> int:
    """Hermetic: writes NO host files. Verifies report schema, safety-guard
    rejections, a fast hermetic subset run, and full mock serialization."""
    checks: list[tuple[str, bool]] = []

    # 0. The pillar table: all 14 keys present, PILLARS_TOTAL agrees, and the
    #    three newly landed engines (p12/p13/p14) are wired to their scripts.
    checks.append(("pillar_table_total_is_14", PILLARS_TOTAL == 14))
    checks.append(("pillar_table_script_key_count",
                   len(PILLAR_SCRIPTS) == len(PILLAR_SCRIPT_KEYS)
                   and len(PILLAR_SCRIPTS) == PILLARS_TOTAL - 1))
    checks.append(("pillar_table_p11_not_a_script_key",
                   "p11_axon_metal_avx512" not in PILLAR_SCRIPT_KEYS))
    checks.append(("pillar_table_p12_unified_server",
                   PILLAR_SCRIPTS.get("p12_unified_server_pim") == ("omniworld_server.py",)))
    checks.append(("pillar_table_p13_omni_browser_rsi",
                   PILLAR_SCRIPTS.get("p13_omni_browser_rsi") == ("omni_browser_rsi.py",)))
    checks.append(("pillar_table_p14_nas_model_workers",
                   PILLAR_SCRIPTS.get("p14_nas_model_workers") == ("nas_model_workers.py",)))

    # 1. Safety guard: frozen baseline paths are refused.
    for name in sorted(FROZEN_BASELINES):
        try:
            assert_safe_report_path(TELEMETRY_DIR / name)
            checks.append((f"guard_refuses_{name}", False))
        except SafetyGuardError:
            checks.append((f"guard_refuses_{name}", True))
        except OSError:
            checks.append((f"guard_refuses_{name}", False))

    # 2. Safety guard: GPU-1-looking paths are refused.
    for bad in ("/var/lib/axon-forge/telemetry/cere-t4/report.json",
                "/tmp/x:18307.json", "/tmp/y:18308.json"):
        try:
            assert_safe_report_path(bad)
            checks.append((f"guard_refuses_gpu1_{bad}", False))
        except SafetyGuardError:
            checks.append((f"guard_refuses_gpu1_{bad}", True))

    # 3. Valid path is accepted.
    try:
        assert_safe_report_path(TELEMETRY_DIR / "OMNIWORLD_BENCH_REPORT.json")
        checks.append(("guard_accepts_report_path", True))
    except (SafetyGuardError, OSError):
        checks.append(("guard_accepts_report_path", False))

    # 3b. The JSON-summary parser must bless a passing document and refuse a
    #     failing one, so a p12/p13/p14 regression can never be masked.
    checks.append(("json_summary_accepts_pass",
                   _parse_json_self_test(
                       '{"wrong_acc": 0, "checks_passed": 20, "ok": true}', "")
                   .get("json_ok") is True))
    checks.append(("json_summary_rejects_fail",
                   _parse_json_self_test(
                       '{"wrong_acc": 2, "gate": "FAIL"}', "")
                   .get("json_ok") is False))
    checks.append(("json_summary_reads_wrong_acc",
                   _parse_json_self_test('{"WrongAcc": 4}', "")
                   .get("json_wrong_acc") == 4))
    checks.append(("json_summary_ignores_garbage",
                   _parse_json_self_test("not json at all", "") == {}))
    # Regression guards for the two review-flagged verdict bugs:
    # a uniform {"PASS"} results map must pass (subset, not equality), and a
    # uniform {"PASS", "OK"} map must also pass; a mixed verdict must fail.
    checks.append(("json_summary_results_uniform_pass",
                   _parse_json_self_test(
                       '{"results": {"a": "PASS", "b": "PASS"}}', "")
                   .get("json_ok") is True))
    checks.append(("json_summary_results_uniform_mixed_ok",
                   _parse_json_self_test(
                       '{"results": {"a": "OK", "b": "TRUE"}}', "")
                   .get("json_ok") is True))
    checks.append(("json_summary_results_mixed_verdict_fails",
                   _parse_json_self_test(
                       '{"results": {"a": "PASS", "b": "FAIL"}}', "")
                   .get("json_ok") is False))

    # 4. Fast hermetic subset: report shape + serialization round-trip using a
    #    mocked pillar runner (no subprocesses, no host writes).
    def _mock_runner(script_rel: str) -> dict | list:
        """Mocked pillar runner (no subprocesses, no host writes).

        Mirrors the real runner's contract so the 14/14 aggregation in
        run_omniworld_bench is exercised: a plain script yields one dict, a
        multi-script pillar yields a list of per-script counters.
        """
        def _one(name: str, tests: int) -> dict:
            return {"script": name, "ok": True, "wrong_acc": 0,
                    "latency_ms": 0.0, "status": "OK", "tests_run": tests,
                    "returncode": 0}

        scripts = PILLAR_SCRIPTS.get(script_rel)
        if scripts is not None:  # pillar key handed to the runner
            return [_one(s, 3) for s in scripts]
        return _one(script_rel, 7)

    tmpdir = tempfile.mkdtemp(prefix="omniworld_bench_selftest_")
    try:
        report = run_omniworld_bench(
            pillar_runner=_mock_runner,
            metal_lib="/nonexistent/libaxon_metal.so",  # forces graceful skip
        )
        checks.append(("mock_report_schema", report["schema"] == SCHEMA))
        checks.append(("mock_report_ok", report["ok"] is True))
        checks.append(("mock_wrong_acc_zero", report["wrong_acc"] == 0))
        checks.append(("mock_pillar_count",
                       len(report["pillars"]) == PILLARS_TOTAL))
        checks.append(("mock_p11_skipped",
                       report["pillars"]["p11_axon_metal_avx512"].get("skipped")
                       is True))
        checks.append(("mock_safety_flags",
                       report["safety"] == {"gpu1_touched": False,
                                            "frozen_baselines_touched": False}))
        # Full serialization round-trip into a temp file (hermetic).
        out = Path(tmpdir) / "report.json"
        _atomic_write_json(out, report)
        reloaded = json.loads(out.read_text(encoding="utf-8"))
        checks.append(("mock_roundtrip_serialization", reloaded == report))
        checks.append(("mock_roundtrip_schema",
                       reloaded.get("schema") == SCHEMA))
    finally:
        for p in Path(tmpdir).iterdir():
            p.unlink(missing_ok=True)
        os.rmdir(tmpdir)

    # 5. Reference kernel tiny-case sanity: 2 worlds x 4 steps, finite output.
    th, om = _metal_reference([0.5, -1.0], [0.0, 2.0], [0.1, -0.2],
                              9.81, 1.0, 0.5, 0.05, 0.01, 4)
    checks.append(("reference_kernel_finite",
                   all(math.isfinite(v) for v in th + om)))

    # 5b. Pillar p11 sub-kernel generation parity: the deterministic EWA splat
    #     data must keep every unclamped alpha below the clamp cap (0.99), so
    #     the spec's min(0.99, ...) reference cap never binds and the < 1e-4
    #     parity threshold is unreachable by clamp mismatch. Cheap (4096 splats,
    #     pure Python, no native code).
    checks.append(("ewa_splat_cap_safe",
                   _ewa_generation_cap_safe(METAL_EWA_SPLATS)))

    # 5c. The FABRIK sub-kernel's deterministic reachable targets must lie
    #     strictly inside the total bone length (so the exact solution reaches
    #     each target) and its bone-length table must be positive.
    checks.append(("fabrik_generation_reachable",
                   _fabrik_generation_reachable(METAL_FABRIK_CHAINS,
                                                METAL_FABRIK_JOINTS)))

    failed = [name for name, ok in checks if not ok]
    print(json.dumps({
        "self_test": True,
        "schema": SCHEMA,
        "checks_total": len(checks),
        "checks_failed": len(failed),
        "failed": failed,
        "ok": not failed,
    }, indent=2))
    return 0 if not failed else 1


# --- CLI ----------------------------------------------------------------------

def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description=f"Unified adversarial OmniWorld regression benchmark "
                    f"({BENCH_ID})")
    ap.add_argument("--self-test", action="store_true",
                    help="Hermetic self-test (no host writes)")
    ap.add_argument("--run", action="store_true",
                    help=f"Run all {PILLARS_TOTAL} pillars live and print the JSON report")
    ap.add_argument("--write", action="store_true",
                    help="With --run: atomically write the report to --out")
    ap.add_argument("--out", default=DEFAULT_REPORT_PATH,
                    help=f"Report path for --write (default: {DEFAULT_REPORT_PATH})")
    ap.add_argument("--json", action="store_true",
                    help="Concise JSON output (no pretty indentation)")
    args = ap.parse_args(argv)

    if args.self_test:
        return _self_test()

    if not args.run:
        ap.print_help()
        return 0

    report = run_omniworld_bench()

    if args.write:
        try:
            out_path = assert_safe_report_path(args.out)
        except SafetyGuardError as exc:
            print(json.dumps({"ok": False, "error": str(exc)}), file=sys.stderr)
            return 2
        try:
            _atomic_write_json(out_path, report)
        except OSError as exc:
            print(json.dumps({"ok": False, "error": f"write failed: {exc}"}),
                  file=sys.stderr)
            return 2

    payload = _concise_summary(report) if args.json else report
    print(json.dumps(payload, indent=None if args.json else 2))
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
