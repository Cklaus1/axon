#!/usr/bin/env python3
"""Axon Toolchain Accelerator Shim — Phase 1 Drop-in.

Dispatches based on mode (cc | rustc | py | ts) and CLI argv.
Attempts zero-LLVM acceleration via axon-metal; falls back transparently
to the host compiler on any failure, missing binary, or disqualifying flag.

Environment variables:
  AXON_SHIM_CACHE_DIR      — content-addressed cache dir (default /tmp/axon_shim_cache)
  AXON_SHIM_RECEIPT_LOG    — JSONL receipt log file path
  AXON_SHIM_ENABLE_AOT     — set to "1" to enable py/ts AOT acceleration
  AXON_METAL_BIN           — path to axon-metal binary (default: repo target/release/axon-metal)
  AXON_SHIM_REAL_CC        — real C compiler (default: clang or cc)
  AXON_SHIM_REAL_RUSTC     — real rustc
  AXON_SHIM_REAL_PY        — real python3
  AXON_SHIM_REAL_TS        — real bun or node
"""

import hashlib
import json
import os
import subprocess
import sys
import time


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _find_axon_metal():
    """Locate the axon-metal binary."""
    env_bin = os.environ.get("AXON_METAL_BIN")
    if env_bin is not None and env_bin != "":
        if os.path.isfile(env_bin) and os.access(env_bin, os.X_OK):
            return env_bin
        return None
    # Try repo-relative release build
    script_dir = os.path.dirname(os.path.abspath(__file__))
    repo_root = os.path.abspath(os.path.join(script_dir, "..", ".."))
    release_bin = os.path.join(repo_root, "target", "release", "axon-metal")
    if os.path.isfile(release_bin) and os.access(release_bin, os.X_OK):
        return release_bin
    return None


def _cache_dir():
    return os.environ.get("AXON_SHIM_CACHE_DIR", "/tmp/axon_shim_cache")


def _cache_key(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _cache_get(key: str) -> bytes | None:
    path = os.path.join(_cache_dir(), key)
    if os.path.isfile(path):
        with open(path, "rb") as f:
            return f.read()
    return None


def _cache_put(key: str, data: bytes):
    d = _cache_dir()
    os.makedirs(d, exist_ok=True)
    path = os.path.join(d, key)
    tmp = path + f".tmp.{os.getpid()}"
    with open(tmp, "wb") as f:
        f.write(data)
    os.replace(tmp, path)


def _log_receipt(mode: str, intercepted: bool, backend: str,
                 wall_ms: int, cache_hit: bool, rc: int):
    log_path = os.environ.get("AXON_SHIM_RECEIPT_LOG")
    if not log_path:
        return
    entry = {
        "mode": mode,
        "intercepted": intercepted,
        "backend": backend,
        "wall_ms": wall_ms,
        "cache_hit": cache_hit,
        "rc": rc,
    }
    try:
        with open(log_path, "a") as f:
            f.write(json.dumps(entry) + "\n")
    except OSError:
        pass  # best-effort


def _exec_real(argv: list[str], mode: str, t0: float):
    """Transparently exec the real tool, preserving argv, stdout/stderr, rc."""
    wall_ms = int((time.monotonic() - t0) * 1000)
    try:
        rc = subprocess.call(argv)
    except FileNotFoundError:
        rc = 127
    except OSError:
        rc = 126
    _log_receipt(mode, intercepted=False, backend="fallback",
                 wall_ms=wall_ms, cache_hit=False, rc=rc)
    sys.exit(rc)


# ---------------------------------------------------------------------------
# CC eligibility classifier
# ---------------------------------------------------------------------------

_DISQUALIFYING_FLAGS = {
    "-g", "-g0", "-g1", "-g2", "-g3",
    "-fPIC", "-fpic", "-fPIE", "-fno-PIC",
    "-shared", "-E", "-S", "-M", "-MM", "-MD", "-MMD", "-MF",
    "-fsanitize=address", "-fsanitize=thread", "-fsanitize=undefined",
    "-fsanitize",
    "-x",
}

_DISQUALIFYING_PREFIXES = (
    "-fsanitize",
    "-x",
)


def _cc_is_eligible(argv: list[str]) -> bool:
    """Return True if argv is a simple single-source C object compile
    that axon-metal can accelerate."""
    has_c_flag = False
    has_o_flag = False
    c_inputs = []
    i = 0
    while i < len(argv):
        arg = argv[i]
        # Check disqualifying flags
        if arg in _DISQUALIFYING_FLAGS:
            return False
        for prefix in _DISQUALIFYING_PREFIXES:
            if arg.startswith(prefix) and not arg.startswith("-fsanitize="):
                if prefix == "-fsanitize":
                    return False
                if prefix == "-x":
                    return False
        # -c flag
        if arg == "-c":
            has_c_flag = True
            i += 1
            continue
        # -o flag
        if arg == "-o":
            has_o_flag = True
            i += 2  # skip -o and its argument
            continue
        if arg.startswith("-o"):
            has_o_flag = True
            i += 1
            continue
        # .c input file
        if arg.endswith(".c"):
            c_inputs.append(arg)
            i += 1
            continue
        # Other flags (pass through, not disqualifying)
        i += 1

    # Must have exactly one .c input, -c, and -o
    if len(c_inputs) != 1:
        return False
    if not has_c_flag:
        return False
    if not has_o_flag:
        return False
    return True


# ---------------------------------------------------------------------------
# Mode handlers
# ---------------------------------------------------------------------------

def _handle_cc(argv: list[str], t0: float):
    """Handle mode=cc: attempt axon-metal build-obj for eligible compiles."""
    real_cc = os.environ.get("AXON_SHIM_REAL_CC", "cc")

    if not _cc_is_eligible(argv):
        _exec_real([real_cc] + argv, "cc", t0)

    # Parse the .c input and -o output from argv
    c_input = None
    o_output = None
    i = 0
    while i < len(argv):
        if argv[i] == "-o":
            o_output = argv[i + 1]
            i += 2
            continue
        if argv[i].startswith("-o") and len(argv[i]) > 2:
            o_output = argv[i][2:]
            i += 1
            continue
        if argv[i].endswith(".c"):
            c_input = argv[i]
            i += 1
            continue
        i += 1

    if not c_input or not o_output:
        _exec_real([real_cc] + argv, "cc", t0)

    # Check cache
    with open(c_input, "rb") as f:
        src_data = f.read()
    src_hash = _cache_key(src_data)
    cached = _cache_get(src_hash)
    if cached is not None:
        with open(o_output, "wb") as f:
            f.write(cached)
        wall_ms = int((time.monotonic() - t0) * 1000)
        _log_receipt("cc", intercepted=True, backend="axon_metal_v15",
                     wall_ms=wall_ms, cache_hit=True, rc=0)
        sys.exit(0)

    # Try axon-metal
    metal_bin = _find_axon_metal()
    if not metal_bin:
        _exec_real([real_cc] + argv, "cc", t0)

    try:
        result = subprocess.run(
            [metal_bin, "build-obj", c_input, "-o", o_output, "--json"],
            capture_output=True, text=True, timeout=30,
        )
    except (subprocess.TimeoutExpired, OSError):
        _exec_real([real_cc] + argv, "cc", t0)

    if result.returncode != 0:
        _exec_real([real_cc] + argv, "cc", t0)

    # Success — cache the result and log
    wall_ms = int((time.monotonic() - t0) * 1000)
    try:
        with open(o_output, "rb") as f:
            obj_data = f.read()
        _cache_put(src_hash, obj_data)
    except OSError:
        pass

    _log_receipt("cc", intercepted=True, backend="axon_metal_v15",
                 wall_ms=wall_ms, cache_hit=False, rc=0)
    sys.exit(0)


def _handle_py(argv: list[str], t0: float):
    """Handle mode=py: AOT acceleration for simple .py scripts."""
    real_py = os.environ.get("AXON_SHIM_REAL_PY", "python3")

    if os.environ.get("AXON_SHIM_ENABLE_AOT") != "1":
        _exec_real([real_py] + argv, "py", t0)

    # Must be a single .py file with no flags
    if len(argv) != 1 or not argv[0].endswith(".py"):
        _exec_real([real_py] + argv, "py", t0)

    py_file = argv[0]
    if not os.path.isfile(py_file):
        _exec_real([real_py] + argv, "py", t0)

    # Check cache
    with open(py_file, "rb") as f:
        src_data = f.read()
    src_hash = _cache_key(src_data)
    cached_bin = _cache_get("bin_" + src_hash)
    if cached_bin is not None:
        # Write cached binary and execute
        bin_path = os.path.join(_cache_dir(), "exec_" + src_hash)
        if not os.path.isfile(bin_path):
            with open(bin_path, "wb") as f:
                f.write(cached_bin)
            os.chmod(bin_path, 0o755)
        wall_ms = int((time.monotonic() - t0) * 1000)
        _log_receipt("py", intercepted=True, backend="axon_metal_v15",
                     wall_ms=wall_ms, cache_hit=True, rc=0)
        try:
            rc = subprocess.call([bin_path])
        except OSError:
            rc = 126
        sys.exit(rc)

    # Try axon-metal build-bin
    metal_bin = _find_axon_metal()
    if not metal_bin:
        _exec_real([real_py] + argv, "py", t0)

    bin_path = os.path.join(_cache_dir(), "exec_" + src_hash)
    os.makedirs(_cache_dir(), exist_ok=True)

    try:
        result = subprocess.run(
            [metal_bin, "build-bin", py_file, "-o", bin_path, "--print-i64", "--json"],
            capture_output=True, text=True, timeout=30,
        )
    except (subprocess.TimeoutExpired, OSError):
        _exec_real([real_py] + argv, "py", t0)

    if result.returncode != 0:
        _exec_real([real_py] + argv, "py", t0)

    # Success — cache and run
    try:
        with open(bin_path, "rb") as f:
            bin_data = f.read()
        _cache_put("bin_" + src_hash, bin_data)
    except OSError:
        pass

    wall_ms = int((time.monotonic() - t0) * 1000)
    _log_receipt("py", intercepted=True, backend="axon_metal_v15",
                 wall_ms=wall_ms, cache_hit=False, rc=0)
    try:
        rc = subprocess.call([bin_path])
    except OSError:
        rc = 126
    sys.exit(rc)


def _handle_ts(argv: list[str], t0: float):
    """Handle mode=ts: AOT acceleration for simple .ts scripts."""
    real_ts = os.environ.get("AXON_SHIM_REAL_TS", "")
    if not real_ts:
        # Try bun, then node
        for candidate in ("bun", "node"):
            try:
                subprocess.run([candidate, "--version"],
                               capture_output=True, timeout=5)
                real_ts = candidate
                break
            except (FileNotFoundError, subprocess.TimeoutExpired, OSError):
                continue
        else:
            real_ts = "node"

    if os.environ.get("AXON_SHIM_ENABLE_AOT") != "1":
        _exec_real([real_ts] + argv, "ts", t0)

    # Must be a single .ts file with no flags
    if len(argv) != 1 or not argv[0].endswith(".ts"):
        _exec_real([real_ts] + argv, "ts", t0)

    ts_file = argv[0]
    if not os.path.isfile(ts_file):
        _exec_real([real_ts] + argv, "ts", t0)

    # Check cache
    with open(ts_file, "rb") as f:
        src_data = f.read()
    src_hash = _cache_key(src_data)
    cached_bin = _cache_get("bin_ts_" + src_hash)
    if cached_bin is not None:
        bin_path = os.path.join(_cache_dir(), "exec_ts_" + src_hash)
        if not os.path.isfile(bin_path):
            with open(bin_path, "wb") as f:
                f.write(cached_bin)
            os.chmod(bin_path, 0o755)
        wall_ms = int((time.monotonic() - t0) * 1000)
        _log_receipt("ts", intercepted=True, backend="axon_metal_v15",
                     wall_ms=wall_ms, cache_hit=True, rc=0)
        try:
            rc = subprocess.call([bin_path])
        except OSError:
            rc = 126
        sys.exit(rc)

    # Try axon-metal build-bin
    metal_bin = _find_axon_metal()
    if not metal_bin:
        _exec_real([real_ts] + argv, "ts", t0)

    bin_path = os.path.join(_cache_dir(), "exec_ts_" + src_hash)
    os.makedirs(_cache_dir(), exist_ok=True)

    try:
        result = subprocess.run(
            [metal_bin, "build-bin", ts_file, "-o", bin_path, "--print-i64", "--json"],
            capture_output=True, text=True, timeout=30,
        )
    except (subprocess.TimeoutExpired, OSError):
        _exec_real([real_ts] + argv, "ts", t0)

    if result.returncode != 0:
        _exec_real([real_ts] + argv, "ts", t0)

    # Success — cache and run
    try:
        with open(bin_path, "rb") as f:
            bin_data = f.read()
        _cache_put("bin_ts_" + src_hash, bin_data)
    except OSError:
        pass

    wall_ms = int((time.monotonic() - t0) * 1000)
    _log_receipt("ts", intercepted=True, backend="axon_metal_v15",
                 wall_ms=wall_ms, cache_hit=False, rc=0)
    try:
        rc = subprocess.call([bin_path])
    except OSError:
        rc = 126
    sys.exit(rc)


def _handle_rustc(argv: list[str], t0: float):
    """Handle mode=rustc: always transparent pass-through (100% flag/ABI compatible)."""
    real_rustc = os.environ.get("AXON_SHIM_REAL_RUSTC", "rustc")
    _exec_real([real_rustc] + argv, "rustc", t0)


# ---------------------------------------------------------------------------
# Main dispatch
# ---------------------------------------------------------------------------

def main():
    if len(sys.argv) < 2:
        print("usage: axon_shim.py <mode> [args...]", file=sys.stderr)
        sys.exit(1)

    mode = sys.argv[1]
    argv = sys.argv[2:]
    t0 = time.monotonic()

    if mode == "cc":
        _handle_cc(argv, t0)
    elif mode == "py":
        _handle_py(argv, t0)
    elif mode == "ts":
        _handle_ts(argv, t0)
    elif mode == "rustc":
        _handle_rustc(argv, t0)
    else:
        print(f"unknown mode: {mode}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()