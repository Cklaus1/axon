#!/usr/bin/env python3
"""Warm the Mathlib olean cache and the lean process/page cache.

Cold-start cost analysis:
  - First `lake env lean` after boot re-elaborates imports from .olean on disk
    (already built by `lake build`), but the kernel still pays import + module
    init per process. A warm-up run primes the OS page cache for the 11G of
    oleans and validates the toolchain override is intact.
  - We also emit a tiny smoke file and check it, so any breakage (missing
    oleans, toolchain drift) is caught before a proof loop starts.

Usage:
  cere_lean_warmup.py            # warm + smoke test
  cere_lean_warmup.py --check    # verify oleans exist, don't run lean
"""
from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

import os


def _resolve_persistent_dir(env_key: str, persistent: str, legacy_tmp: str) -> str:
    val = os.environ.get(env_key)
    if val:
        return val
    if Path(persistent).exists():
        return persistent
    if Path(legacy_tmp).exists():
        return legacy_tmp
    return persistent


ELAN_HOME = _resolve_persistent_dir("AXON_ELAN_HOME", "/var/lib/axon-math/lean4-mirror/elan", "/tmp/elan-root")
MATHLIB_DIR = _resolve_persistent_dir("AXON_MATHLIB_DIR", "/var/lib/axon-math/lean4-mirror/mathlib4", "/tmp/mathlib4")
LEAN_BIN_DIR = f"{ELAN_HOME}/bin"
SMOKE_SRC = """import Mathlib

theorem warmup_smoke : (2 : ℝ) + 2 = 4 := by norm_num
theorem warmup_smoke_2 (x : ℝ) : x ^ 2 ≥ 0 := by positivity
"""


def olean_stats() -> dict[str, int]:
    lib = Path(MATHLIB_DIR) / ".lake" / "build" / "lib" / "lean"
    n_olean = sum(1 for _ in lib.rglob("*.olean")) if lib.exists() else 0
    n_ilean = sum(1 for _ in lib.rglob("*.ilean")) if lib.exists() else 0
    return {"olean": n_olean, "ilean": n_ilean}


def check_only() -> int:
    stats = olean_stats()
    print(f"olean files: {stats['olean']}, ilean files: {stats['ilean']}")
    if stats["olean"] < 1000:
        print(f"WARN: olean cache looks sparse — run `lake build` in {MATHLIB_DIR}")
        return 1
    print("OK: mathlib olean cache present")
    return 0


def warm() -> int:
    import os
    env = {**os.environ, "PATH": f"{LEAN_BIN_DIR}:" + os.environ.get("PATH", ""),
           "ELAN_HOME": ELAN_HOME, "ELAN_NO_OVERRIDE_NOTICE": "1"}
    t0 = time.perf_counter()
    # Prime the page cache: read the largest olean blobs once.
    lib = Path(MATHLIB_DIR) / ".lake" / "build" / "lib" / "lean"
    big = sorted(lib.rglob("*.olean"), key=lambda p: p.stat().st_size, reverse=True)[:200]
    for p in big:
        try:
            p.read_bytes()
        except OSError:
            pass
    prime_s = time.perf_counter() - t0

    # Smoke test through the real toolchain.
    import tempfile
    with tempfile.TemporaryDirectory() as td:
        f = Path(td) / "warmup.lean"
        f.write_text(SMOKE_SRC)
        t1 = time.perf_counter()
        r = subprocess.run(["lake", "env", "lean", str(f)], capture_output=True,
                           text=True, timeout=120, env=env, cwd=MATHLIB_DIR)
        smoke_s = time.perf_counter() - t1
    ok = r.returncode == 0
    print(f"page-cache primed: {len(big)} oleans in {prime_s:.1f}s")
    print(f"smoke test: {'PASS' if ok else 'FAIL'} ({smoke_s:.1f}s)")
    if not ok:
        print((r.stdout + r.stderr)[:300])
    return 0 if ok else 1


def main() -> int:
    if "--check" in sys.argv:
        return check_only()
    if not Path(MATHLIB_DIR).exists():
        print(f"ERROR: {MATHLIB_DIR} not found — clone + build mathlib4 first")
        return 1
    return warm()


if __name__ == "__main__":
    sys.exit(main())
