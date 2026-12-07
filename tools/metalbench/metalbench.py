#!/usr/bin/env python3
"""
MetalBench: Cross-Silicon Bare-Metal Kernel & Codegen Benchmark Suite.

Compares Axon Metal (`axon-polyglot` zero-LLVM x86_64, zero-ROCm gfx1151 RDNA 3.5,
and zero-LLVM sm_120 PTX 8.7) against native compilers (`clang -O3 -march=native`,
`gcc -O3 -march=native`) and probes installed GPU/metal-tier toolchains (`triton`,
`tilelang`, `nvcc`/`ptxas`, `hipcc`, `vx`).

Safety:
  - GPU tracks (`gpu_gfx1151`, `gpu_sm120`) perform pure-CPU zero-LLVM codegen +
    static ISA/PTX verification only; they NEVER launch load on GPU 1 (`cere-t4.service`).
  - Fails closed with exit code 1 if any kernel reports `WrongAcc > 0`.
"""

from __future__ import annotations

import argparse
import ctypes
import datetime
import json
import math
import os
import platform
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from typing import Any


SCHEMA_VERSION = "axon.metalbench.receipt/1"

# ---------------------------------------------------------------------------
# CPU x86_64 Metal Kernels (standalone integer-returning C, 0 libc deps)
# ---------------------------------------------------------------------------
CPU_KERNELS: dict[str, dict[str, Any]] = {
    "collatz-300k": {
        "focus": "branchless CMOVcc + lea 3*x+1",
        "noinline_fn": None,
        "c_src": r"""
long long main(void) {
    long long total = 0;
    for (long long n = 1; n <= 300000; n = n + 1) {
        long long x = n;
        long long steps = 0;
        while (x > 1) {
            if (x % 2 == 0) {
                x = x / 2;
            } else {
                x = 3 * x + 1;
            }
            steps = steps + 1;
        }
        total = total + steps;
    }
    return total;
}
""",
    },
    "fib-32": {
        "focus": "zero-frame leaf ABI + associative TRE",
        "noinline_fn": None,
        "c_src": r"""
long long fib(long long n) {
    if (n <= 1) return n;
    return fib(n - 1) + fib(n - 2);
}
long long main(void) {
    return fib(32);
}
""",
    },
    "magic-mod-20m": {
        "focus": "Granlund-Montgomery 64b magic div/mod",
        "noinline_fn": None,
        "c_src": r"""
long long main(void) {
    long long s = 0;
    long long x = 1234567;
    for (long long i = 0; i < 20000000; i = i + 1) {
        x = (x * 1664525 + 1013904223) % 2147483647;
        s = s + (x % 97) + (x / 13);
    }
    return s;
}
""",
    },
    "barrett-rt-20m": {
        "focus": "preheader-hoisted runtime Barrett fastmod",
        "noinline_fn": "barrett_loop",
        "c_src": r"""
long long barrett_loop(long long n, long long m) {
    long long s = 0;
    long long x = 17;
    for (long long i = 0; i < n; i = i + 1) {
        x = x + 13;
        s = s + (x % m);
    }
    return s;
}
long long main(void) {
    long long s = 0;
    for (long long k = 0; k < 5; k = k + 1) {
        s = s + barrett_loop(4000000, 97 + k * 6);
    }
    return s;
}
""",
    },
    "ipsccp-inline-20m": {
        "focus": "IPSCCP const-arg specialization + inlining",
        "noinline_fn": None,
        "c_src": r"""
long long mix_step(long long x, long long mul, long long add) {
    long long y = x * mul + add;
    return y ^ (y >> 3);
}
long long main(void) {
    long long acc = 1;
    for (long long i = 0; i < 20000000; i = i + 1) {
        acc = mix_step(acc + i, 5, 11);
    }
    return acc;
}
""",
    },
    "lcg-bitmix-30m": {
        "focus": "register-pressure shift/xor/mul ALU loop",
        "noinline_fn": None,
        "c_src": r"""
long long main(void) {
    long long a = 0x12345678;
    long long b = 0x9abcdef0;
    long long s = 0;
    for (long long i = 0; i < 30000000; i = i + 1) {
        a = (a * 6364136223846793005 + 1442695040888963407);
        b = b ^ (a >> 17) ^ (a << 11);
        s = s + (b & 65535);
    }
    return s;
}
""",
    },
}

# ---------------------------------------------------------------------------
# GPU Metal Kernels (Axon Python GPU IR -> zero-ROCm gfx1151 & zero-LLVM sm_120)
# ---------------------------------------------------------------------------
GPU_DAXPY_PY = """\
def evo_daxpy(x: list[float], y: list[float], a: float, n: int) -> None:
    gid: int = gpu_global_id_x()
    if gid < n:
        y[gid] = a * x[gid] + y[gid]
"""

GPU_SAXPY_PY = """\
def saxpy_sm120(x: list[float], y: list[float], a: float, n: int) -> None:
    gid: int = gpu_global_id_x()
    if gid < n:
        y[gid] = a * x[gid] + y[gid]
"""

# ---------------------------------------------------------------------------
# Track 1B: In-Process AVX2+FMA Pointer Kernels (zero subprocess overhead)
# ---------------------------------------------------------------------------
AVX2_PY_SRC = """\
def dot_f64(a: list[float], b: list[float], n: int) -> float:
    acc: float = 0.0
    for i in range(n):
        acc = acc + a[i] * b[i]
    return acc

def sum_f64(a: list[float], n: int) -> float:
    acc: float = 0.0
    for i in range(n):
        acc = acc + a[i]
    return acc

def matmul_f64(a: list[float], bt: list[float], c: list[float], n: int) -> int:
    for i in range(n):
        row_off: int = i * n
        for j in range(n):
            col_off: int = j * n
            acc: float = 0.0
            for k in range(n):
                acc = acc + a[row_off + k] * bt[col_off + k]
            c[row_off + j] = acc
    return n * n
"""

AVX2_C_SRC = r"""
#include <stdint.h>

double dot_f64(const double * __restrict a, const double * __restrict b, int64_t n) {
    double acc = 0.0;
    for (int64_t i = 0; i < n; i++) {
        acc += a[i] * b[i];
    }
    return acc;
}

double sum_f64(const double * __restrict a, int64_t n) {
    double acc = 0.0;
    for (int64_t i = 0; i < n; i++) {
        acc += a[i];
    }
    return acc;
}

int64_t matmul_f64(const double * __restrict a, const double * __restrict bt, double * __restrict c, int64_t n) {
    for (int64_t i = 0; i < n; i++) {
        int64_t row_off = i * n;
        for (int64_t j = 0; j < n; j++) {
            int64_t col_off = j * n;
            double acc = 0.0;
            for (int64_t k = 0; k < n; k++) {
                acc += a[row_off + k] * bt[col_off + k];
            }
            c[row_off + j] = acc;
        }
    }
    return n * n;
}
"""


class _ExecCodePage:
    """RAII Linux RWX mmap page for in-process execution of Zero-LLVM machine code."""

    def __init__(self, code_bytes: bytes) -> None:
        self._libc = ctypes.CDLL(None)
        self._libc.mmap.argtypes = [
            ctypes.c_void_p,
            ctypes.c_size_t,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_longlong,
        ]
        self._libc.mmap.restype = ctypes.c_void_p
        self._libc.munmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
        self._libc.munmap.restype = ctypes.c_int

        page_sz = os.sysconf("SC_PAGE_SIZE")
        self.size = max(page_sz, ((len(code_bytes) + page_sz - 1) // page_sz) * page_sz)
        # PROT_READ|PROT_WRITE|PROT_EXEC = 7, MAP_PRIVATE|MAP_ANONYMOUS = 0x22
        addr = self._libc.mmap(None, self.size, 7, 0x22, -1, 0)
        if not addr or addr == ctypes.c_void_p(-1).value:
            raise OSError("mmap(PROT_READ|PROT_WRITE|PROT_EXEC) failed")
        self.addr: int = int(addr)
        ctypes.memmove(self.addr, code_bytes, len(code_bytes))

    def close(self) -> None:
        if getattr(self, "addr", 0):
            self._libc.munmap(ctypes.c_void_p(self.addr), self.size)
            self.addr = 0

    def __enter__(self) -> "_ExecCodePage":
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()


def _bench_callable(fn: Any, runs: int) -> tuple[float, float, Any]:
    val = fn()  # warmup
    times_ms: list[float] = []
    for _ in range(runs):
        t0 = time.perf_counter()
        cur = fn()
        t1 = time.perf_counter()
        times_ms.append((t1 - t0) * 1000.0)
        val = cur
    return statistics.median(times_ms), min(times_ms), val


def run_avx2_pointer_track(
    axon_bin: str,
    runs: int,
    backends: list[str],
    vec_n: int = 1_000_000,
    mm_n: int = 256,
) -> dict[str, Any]:
    """In-process AVX2+FMA pointer kernels (`dot_f64`, `sum_f64`, `matmul_256`) on shared buffers."""
    a_buf = (ctypes.c_double * vec_n)(*((i % 97) * 0.0125 - 0.5 for i in range(vec_n)))
    b_buf = (ctypes.c_double * vec_n)(*((i % 89) * 0.015 + 0.25 for i in range(vec_n)))
    mm_len = mm_n * mm_n
    ma_buf = (ctypes.c_double * mm_len)(*(((i * 7) % 101) * 0.01 - 0.5 for i in range(mm_len)))
    mbt_buf = (ctypes.c_double * mm_len)(*(((i * 11) % 97) * 0.01 + 0.25 for i in range(mm_len)))
    mc_buf = (ctypes.c_double * mm_len)()

    dot_ty = ctypes.CFUNCTYPE(ctypes.c_double, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.c_int64)
    sum_ty = ctypes.CFUNCTYPE(ctypes.c_double, ctypes.POINTER(ctypes.c_double), ctypes.c_int64)
    mm_ty = ctypes.CFUNCTYPE(
        ctypes.c_int64,
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.c_int64,
    )

    kernel_specs = [
        ("dot_f64_1m", "dot_f64", 2 * vec_n * 8, 2 * vec_n),
        ("sum_f64_1m", "sum_f64", vec_n * 8, vec_n),
        (f"matmul_{mm_n}", "matmul_f64", 3 * mm_len * 8, 2 * (mm_n ** 3)),
    ]
    per_kernel: dict[str, dict[str, Any]] = {
        kname: {"kernel": kname, "bytes": nbytes, "flops": nflops, "backends": {}, "values": {}}
        for kname, _, nbytes, nflops in kernel_specs
    }

    with tempfile.TemporaryDirectory(prefix="metalbench_avx2_") as td:
        py_path = os.path.join(td, "avx2_kernels.py")
        c_path = os.path.join(td, "avx2_kernels.c")
        with open(py_path, "w", encoding="utf-8") as f:
            f.write(AVX2_PY_SRC)
        with open(c_path, "w", encoding="utf-8") as f:
            f.write(AVX2_C_SRC)

        for be in backends:
            if be == "axon":
                t0 = time.perf_counter()
                res = subprocess.run(
                    [axon_bin, "zero-jit-dump", py_path],
                    capture_output=True,
                    text=True,
                    check=True,
                )
                cmp_ms = (time.perf_counter() - t0) * 1000.0
                dump = json.loads(res.stdout)
                code_bytes = bytes.fromhex(dump["code_hex"])
                syms = dump["symbols"]
                with _ExecCodePage(code_bytes) as page:
                    fn_dot = dot_ty(page.addr + int(syms["dot_f64"]))
                    fn_sum = sum_ty(page.addr + int(syms["sum_f64"]))
                    fn_mm = mm_ty(page.addr + int(syms["matmul_f64"]))
                    calls = {
                        "dot_f64_1m": lambda: float(fn_dot(a_buf, b_buf, vec_n)),
                        "sum_f64_1m": lambda: float(fn_sum(a_buf, vec_n)),
                        f"matmul_{mm_n}": lambda: (
                            fn_mm(ma_buf, mbt_buf, mc_buf, mm_n),
                            float(mc_buf[0] + mc_buf[mm_len // 2] + mc_buf[mm_len - 1]),
                        )[1],
                    }
                    for kname, call in calls.items():
                        med_ms, min_ms, val = _bench_callable(call, runs=runs)
                        entry = per_kernel[kname]
                        gflops = (entry["flops"] / (med_ms / 1000.0)) / 1e9 if med_ms > 0 else 0.0
                        gbps = (entry["bytes"] / (med_ms / 1000.0)) / 1e9 if med_ms > 0 else 0.0
                        entry["backends"]["axon"] = {
                            "compile_ms": round(cmp_ms, 3),
                            "internal_compile_us": dump.get("compile_us"),
                            "code_bytes": dump.get("code_bytes"),
                            "run_median_ms": round(med_ms, 3),
                            "run_min_ms": round(min_ms, 3),
                            "gflops": round(gflops, 2),
                            "gbps": round(gbps, 2),
                            "external_tools_invoked": dump.get("external_tools_invoked", []),
                        }
                        entry["values"]["axon"] = val
            elif be in ("clang", "clang-fast", "gcc"):
                cc_name = "clang" if be == "clang-fast" else be
                cc = shutil.which(cc_name)
                if not cc:
                    continue
                so_path = os.path.join(td, f"avx2_{be.replace('-', '_')}.so")
                extra_flags = ["-ffast-math"] if be == "clang-fast" else []
                t0 = time.perf_counter()
                subprocess.run(
                    [cc, "-O3", "-march=native", *extra_flags, "-shared", "-fPIC", c_path, "-o", so_path],
                    capture_output=True,
                    text=True,
                    check=True,
                )
                cmp_ms = (time.perf_counter() - t0) * 1000.0
                lib = ctypes.CDLL(so_path)
                fn_dot = lib.dot_f64
                fn_dot.argtypes = [ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.c_int64]
                fn_dot.restype = ctypes.c_double
                fn_sum = lib.sum_f64
                fn_sum.argtypes = [ctypes.POINTER(ctypes.c_double), ctypes.c_int64]
                fn_sum.restype = ctypes.c_double
                fn_mm = lib.matmul_f64
                fn_mm.argtypes = [
                    ctypes.POINTER(ctypes.c_double),
                    ctypes.POINTER(ctypes.c_double),
                    ctypes.POINTER(ctypes.c_double),
                    ctypes.c_int64,
                ]
                fn_mm.restype = ctypes.c_int64
                calls = {
                    "dot_f64_1m": lambda: float(fn_dot(a_buf, b_buf, vec_n)),
                    "sum_f64_1m": lambda: float(fn_sum(a_buf, vec_n)),
                    f"matmul_{mm_n}": lambda: (
                        fn_mm(ma_buf, mbt_buf, mc_buf, mm_n),
                        float(mc_buf[0] + mc_buf[mm_len // 2] + mc_buf[mm_len - 1]),
                    )[1],
                }
                so_sz = os.path.getsize(so_path)
                for kname, call in calls.items():
                    med_ms, min_ms, val = _bench_callable(call, runs=runs)
                    entry = per_kernel[kname]
                    gflops = (entry["flops"] / (med_ms / 1000.0)) / 1e9 if med_ms > 0 else 0.0
                    gbps = (entry["bytes"] / (med_ms / 1000.0)) / 1e9 if med_ms > 0 else 0.0
                    entry["backends"][be] = {
                        "compile_ms": round(cmp_ms, 3),
                        "code_bytes": so_sz,
                        "run_median_ms": round(med_ms, 3),
                        "run_min_ms": round(min_ms, 3),
                        "gflops": round(gflops, 2),
                        "gbps": round(gbps, 2),
                    }
                    entry["values"][be] = val

    wrong_acc = 0
    rows: list[dict[str, Any]] = []
    for kname, _, _, _ in kernel_specs:
        entry = per_kernel[kname]
        vals = list(entry["values"].values())
        ok = True
        if len(vals) >= 2:
            ref = vals[0]
            for v in vals[1:]:
                if not math.isfinite(v) or abs(v - ref) > max(1e-6, abs(ref) * 1e-9):
                    ok = False
        if not ok:
            wrong_acc += 1
        clang_ms = (
            entry["backends"].get("clang-fast", {}).get("run_median_ms")
            or entry["backends"].get("clang", {}).get("run_median_ms")
        )
        for bdata in entry["backends"].values():
            if clang_ms and bdata["run_median_ms"] > 0:
                bdata["parity_vs_clang_pct"] = round((clang_ms / bdata["run_median_ms"]) * 100.0, 1)
        rows.append(
            {
                "kernel": kname,
                "fp_exact": ok,
                "backends": entry["backends"],
            }
        )

    return {
        "track": "cpu_x86_64_avx2",
        "runs": runs,
        "vec_n": vec_n,
        "mm_n": mm_n,
        "wrong_acc": wrong_acc,
        "kernels": rows,
    }


def run_evo_kfd_live_track(axon_bin: str, evo_ssh: str | None) -> dict[str, Any]:
    """Run zero-ROCm live `/dev/kfd` timing locally (if `/dev/kfd` exists) or on Evo via SSH."""
    if evo_ssh:
        remote_bin = "/tmp/axon-polyglot-metalbench"
        scp = subprocess.run(
            ["scp", "-q", "-o", "ConnectTimeout=5", "-o", "BatchMode=yes", axon_bin, f"{evo_ssh}:{remote_bin}"],
            capture_output=True,
            text=True,
            check=False,
        )
        if scp.returncode != 0:
            return {
                "track": "gpu_gfx1151_live",
                "target": evo_ssh,
                "available": False,
                "error": (scp.stderr or scp.stdout or "scp failed").strip(),
                "wrong_acc": 0,
            }
        cmd = [
            "ssh",
            "-o",
            "ConnectTimeout=5",
            "-o",
            "BatchMode=yes",
            evo_ssh,
            f"chmod +x {remote_bin} && {remote_bin} kfd-bench --n 4096 --iters 10 --timeout-ms 500",
        ]
    elif os.path.exists("/dev/kfd"):
        cmd = [axon_bin, "kfd-bench", "--n", "4096", "--iters", "10", "--timeout-ms", "500"]
    else:
        return {
            "track": "gpu_gfx1151_live",
            "target": "local",
            "available": False,
            "reason": "/dev/kfd not present on this host (pass --evo-ssh evo to run remotely)",
            "wrong_acc": 0,
        }

    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if res.returncode != 0:
        return {
            "track": "gpu_gfx1151_live",
            "target": evo_ssh or "local",
            "available": True,
            "error": (res.stderr or res.stdout or "kfd-bench failed").strip(),
            "wrong_acc": 0,
        }
    data = json.loads(res.stdout)
    data["track"] = "gpu_gfx1151_live"
    data["target"] = evo_ssh or "local"
    data["available"] = True
    return data


def find_axon_bin(explicit: str | None) -> str:
    if explicit:
        return explicit
    for cand in (
        "/home/cklaus/projects/axon/target/release/axon-polyglot",
        "/usr/local/bin/axon-polyglot",
        shutil.which("axon-polyglot"),
    ):
        if cand and os.path.isfile(cand) and os.access(cand, os.X_OK):
            return cand
    raise FileNotFoundError("axon-polyglot binary not found; pass --axon-bin")


def first_line_cmd(cmd: list[str], timeout_s: float = 5.0) -> str | None:
    try:
        res = subprocess.run(
            cmd, capture_output=True, text=True, timeout=timeout_s, check=False
        )
        out = (res.stdout or res.stderr or "").strip()
        return out.splitlines()[0] if out else None
    except (OSError, subprocess.SubprocessError):
        return None


def find_tool(names: list[str], extra_paths: list[str] | None = None) -> str | None:
    for n in names:
        p = shutil.which(n)
        if p:
            return p
    for ep in extra_paths or []:
        if os.path.isfile(ep) and os.access(ep, os.X_OK):
            return ep
    return None


def probe_competitors(axon_bin: str) -> dict[str, dict[str, Any]]:
    """Inventory available metal-tier compilers/DSLs on this host (purely read-only)."""
    ptxas_path = find_tool(["ptxas"], ["/usr/local/cuda/bin/ptxas"])
    nvcc_path = find_tool(["nvcc"], ["/usr/local/cuda/bin/nvcc"])
    hipcc_path = find_tool(["hipcc"], ["/opt/rocm/bin/hipcc"])
    objdump_path = find_tool(["llvm-objdump-21", "llvm-objdump"])
    vx_path = find_tool(["vx", "vxc"])
    tools: dict[str, tuple[str | None, list[str]]] = {
        "axon-metal": (axon_bin, [axon_bin, "--version"]),
        "clang": (shutil.which("clang"), ["clang", "--version"]),
        "gcc": (shutil.which("gcc"), ["gcc", "--version"]),
        "ptxas": (ptxas_path, [ptxas_path or "ptxas", "--version"]),
        "nvcc": (nvcc_path, [nvcc_path or "nvcc", "--version"]),
        "hipcc": (hipcc_path, [hipcc_path or "hipcc", "--version"]),
        "llvm-objdump-21": (objdump_path, [objdump_path or "llvm-objdump", "--version"]),
        "vx": (vx_path, [vx_path or "vx", "--version"]),
    }
    inv: dict[str, dict[str, Any]] = {}
    for name, (path, ver_cmd) in tools.items():
        if path and os.path.exists(path):
            inv[name] = {"available": True, "path": path, "version": first_line_cmd(ver_cmd)}
        else:
            inv[name] = {"available": False, "path": None, "version": None}

    for py_mod in ("triton", "tilelang", "cutlass"):
        try:
            res = subprocess.run(
                [sys.executable, "-c", f"import {py_mod}; print(getattr({py_mod}, '__version__', 'installed'))"],
                capture_output=True,
                text=True,
                timeout=5.0,
                check=False,
            )
            if res.returncode == 0:
                inv[py_mod] = {"available": True, "path": sys.executable, "version": res.stdout.strip()}
            else:
                inv[py_mod] = {"available": False, "path": None, "version": None}
        except (OSError, subprocess.SubprocessError):
            inv[py_mod] = {"available": False, "path": None, "version": None}
    return inv


def wrap_c_for_host_cc(c_src: str, noinline_fn: str | None) -> str:
    body = c_src.replace("long long main(void)", "static long long run_main(void)")
    if noinline_fn:
        body = body.replace(
            f"long long {noinline_fn}(",
            f"__attribute__((noinline)) long long {noinline_fn}(",
        )
    return (
        "#include <stdio.h>\n"
        + body
        + '\nint main(void) { printf("%lld\\n", run_main()); return 0; }\n'
    )


def measure_exec(cmd: list[str], runs: int) -> tuple[float, float, str]:
    # 1 warmup run + N timed runs
    warm = subprocess.run(cmd, capture_output=True, text=True, check=True)
    out_ref = warm.stdout.strip()
    times_ms: list[float] = []
    for _ in range(runs):
        t0 = time.perf_counter()
        res = subprocess.run(cmd, capture_output=True, text=True, check=True)
        t1 = time.perf_counter()
        times_ms.append((t1 - t0) * 1000.0)
        if res.stdout.strip() != out_ref:
            raise RuntimeError(f"non-deterministic stdout for {cmd}: {res.stdout.strip()} != {out_ref}")
    return statistics.median(times_ms), min(times_ms), out_ref


def run_cpu_track(
    axon_bin: str,
    runs: int,
    kernels: list[str] | None,
    backends: list[str],
) -> dict[str, Any]:
    selected = kernels if kernels else list(CPU_KERNELS.keys())
    rows: list[dict[str, Any]] = []
    wrong_acc = 0

    with tempfile.TemporaryDirectory(prefix="metalbench_cpu_") as td:
        for kname in selected:
            spec = CPU_KERNELS[kname]
            axon_c = os.path.join(td, f"{kname}_axon.c")
            host_c = os.path.join(td, f"{kname}_host.c")
            with open(axon_c, "w", encoding="utf-8") as f:
                f.write(spec["c_src"])
            with open(host_c, "w", encoding="utf-8") as f:
                f.write(wrap_c_for_host_cc(spec["c_src"], spec["noinline_fn"]))

            results: dict[str, Any] = {}
            outputs: dict[str, str] = {}

            for be in backends:
                exe = os.path.join(td, f"{kname}_{be}")
                if be == "axon":
                    cmp_cmd = [axon_bin, "zero-build", axon_c, "-o", exe, "--print-i64"]
                elif be == "clang":
                    if not shutil.which("clang"):
                        continue
                    cmp_cmd = ["clang", "-O3", "-march=native", host_c, "-o", exe]
                elif be == "gcc":
                    if not shutil.which("gcc"):
                        continue
                    cmp_cmd = ["gcc", "-O3", "-march=native", host_c, "-o", exe]
                else:
                    continue

                t0 = time.perf_counter()
                cmp_res = subprocess.run(cmp_cmd, capture_output=True, text=True, check=True)
                cmp_ms = (time.perf_counter() - t0) * 1000.0
                bin_bytes = os.path.getsize(exe)
                med_ms, min_ms, stdout_val = measure_exec([exe], runs=runs)
                outputs[be] = stdout_val
                entry: dict[str, Any] = {
                    "compile_ms": round(cmp_ms, 3),
                    "binary_bytes": bin_bytes,
                    "run_median_ms": round(med_ms, 3),
                    "run_min_ms": round(min_ms, 3),
                    "cold_total_ms": round(cmp_ms + med_ms, 3),
                    "output": stdout_val,
                }
                if be == "axon":
                    try:
                        receipt = json.loads(cmp_res.stdout)
                        entry["internal_compile_us"] = receipt.get("compile_us")
                        entry["internal_link_us"] = receipt.get("link_us")
                        entry["external_tools_invoked"] = receipt.get("external_tools_invoked", [])
                    except json.JSONDecodeError:
                        pass
                results[be] = entry

            # Verify bit-exact equivalence across all executed backends
            unique_outs = set(outputs.values())
            kernel_ok = len(unique_outs) <= 1
            if not kernel_ok:
                wrong_acc += 1

            clang_ms = results.get("clang", {}).get("run_median_ms")
            for be, entry in results.items():
                if clang_ms and entry["run_median_ms"] > 0:
                    entry["parity_vs_clang_pct"] = round((clang_ms / entry["run_median_ms"]) * 100.0, 1)

            rows.append(
                {
                    "kernel": kname,
                    "focus": spec["focus"],
                    "bit_exact": kernel_ok,
                    "backends": results,
                }
            )

    return {
        "track": "cpu_x86_64",
        "runs": runs,
        "wrong_acc": wrong_acc,
        "kernels": rows,
    }


def run_gfx1151_track(axon_bin: str) -> dict[str, Any]:
    """Zero-ROCm AMD RDNA 3.5 (gfx1151) codegen + static ISA audit (pure CPU, no GPU load)."""
    with tempfile.TemporaryDirectory(prefix="metalbench_gfx1151_") as td:
        src_py = os.path.join(td, "evo_daxpy.py")
        hsaco = os.path.join(td, "evo_daxpy.hsaco")
        kfd_blob = os.path.join(td, "evo_daxpy.kfd")
        with open(src_py, "w", encoding="utf-8") as f:
            f.write(GPU_DAXPY_PY)

        t0 = time.perf_counter()
        res = subprocess.run(
            [axon_bin, "zero-rdna35", src_py, "-o", hsaco, "--out-kfd-blob", kfd_blob],
            capture_output=True,
            text=True,
            check=True,
        )
        cmp_ms = (time.perf_counter() - t0) * 1000.0
        meta_list = json.loads(res.stdout)
        meta = meta_list[0] if meta_list else {}

        disasm_audit: dict[str, Any] = {"available": False}
        objdump = shutil.which("llvm-objdump-21") or shutil.which("llvm-objdump")
        if objdump and os.path.exists(hsaco):
            dres = subprocess.run(
                [objdump, "-d", "--mcpu=gfx1151", hsaco],
                capture_output=True,
                text=True,
                check=False,
            )
            if dres.returncode == 0:
                txt = dres.stdout
                disasm_audit = {
                    "available": True,
                    "tool": os.path.basename(objdump),
                    "global_load_b64_count": len(re.findall(r"\bglobal_load_b64\b", txt)),
                    "s_waitcnt_count": len(re.findall(r"\bs_waitcnt\b", txt)),
                    "v_lshlrev_b32_count": len(re.findall(r"\bv_lshlrev_b32(?:_e32|_e64)?\b", txt)),
                    "v_fma_f64_count": len(re.findall(r"\bv_fma_f64(?:_e64)?\b", txt)),
                    "has_s_endpgm": "s_endpgm" in txt,
                }

        kfd_probe_summary: dict[str, Any] = {"dev_kfd_present": os.path.exists("/dev/kfd")}
        if kfd_probe_summary["dev_kfd_present"]:
            pres = subprocess.run(
                [axon_bin, "kfd-probe"], capture_output=True, text=True, check=False
            )
            if pres.returncode == 0:
                try:
                    kfd_probe_summary["probe"] = json.loads(pres.stdout)
                except json.JSONDecodeError:
                    pass

        wrong_acc = 0
        if meta.get("external_tools_invoked"):
            wrong_acc += 1
        if disasm_audit.get("available") and not disasm_audit.get("has_s_endpgm"):
            wrong_acc += 1

        return {
            "track": "gpu_gfx1151",
            "mode": "pure_cpu_codegen_and_isa_audit",
            "kernel": "evo_daxpy",
            "compile_ms": round(cmp_ms, 3),
            "internal_compile_us": meta.get("compile_us"),
            "elf64_hsaco_bytes": meta.get("elf64_bytes"),
            "kfd_kernel_object_bytes": meta.get("kfd_kernel_object_bytes"),
            "instruction_words": meta.get("instruction_words"),
            "vgpr_count": meta.get("vgpr_count"),
            "sgpr_count": meta.get("sgpr_count"),
            "external_tools_invoked": meta.get("external_tools_invoked", []),
            "disasm_audit": disasm_audit,
            "kfd_probe": kfd_probe_summary,
            "wrong_acc": wrong_acc,
        }


def run_sm120_track(axon_bin: str, sm: str = "sm_120") -> dict[str, Any]:
    """Zero-LLVM NVIDIA Blackwell PTX 8.7 codegen + pure-CPU ptxas verification (zero GPU load)."""
    with tempfile.TemporaryDirectory(prefix="metalbench_sm120_") as td:
        src_py = os.path.join(td, "saxpy_sm120.py")
        out_ptx = os.path.join(td, "saxpy_sm120.ptx")
        out_cubin = os.path.join(td, "saxpy_sm120.cubin")
        with open(src_py, "w", encoding="utf-8") as f:
            f.write(GPU_SAXPY_PY)

        t0 = time.perf_counter()
        res = subprocess.run(
            [axon_bin, "zero-ptx", src_py, "--sm", sm, "-o", out_ptx],
            capture_output=True,
            text=True,
            check=True,
        )
        cmp_ms = (time.perf_counter() - t0) * 1000.0
        meta = json.loads(res.stdout)
        ptx_bytes = os.path.getsize(out_ptx)

        ptxas_audit: dict[str, Any] = {"available": False}
        ptxas = find_tool(["ptxas"], ["/usr/local/cuda/bin/ptxas"])
        if ptxas:
            t1 = time.perf_counter()
            pres = subprocess.run(
                [ptxas, "-v", f"--gpu-name={sm}", out_ptx, "-o", out_cubin],
                capture_output=True,
                text=True,
                check=False,
            )
            ptxas_ms = (time.perf_counter() - t1) * 1000.0
            stderr = pres.stderr or ""
            reg_m = re.search(r"Used\s+(\d+)\s+registers", stderr)
            spill_m = re.search(r"(\d+)\s+bytes\s+spill\s+stores", stderr)
            ptxas_audit = {
                "available": True,
                "valid": pres.returncode == 0,
                "sm": sm,
                "ptxas_ms": round(ptxas_ms, 3),
                "registers": int(reg_m.group(1)) if reg_m else None,
                "spill_store_bytes": int(spill_m.group(1)) if spill_m else 0,
                "cubin_bytes": os.path.getsize(out_cubin) if os.path.exists(out_cubin) else None,
            }

        wrong_acc = 0 if (not ptxas_audit.get("available") or ptxas_audit.get("valid")) else 1
        return {
            "track": "gpu_sm120",
            "mode": "pure_cpu_ptx_codegen_and_ptxas_verify",
            "gpu1_untouched": True,
            "kernel": "saxpy_sm120",
            "target_sm": sm,
            "compile_ms": round(cmp_ms, 3),
            "ptx_bytes": ptx_bytes,
            "kernels_emitted": meta.get("kernels", []),
            "external_tools_invoked": meta.get("external_tools_invoked", []),
            "ptxas_audit": ptxas_audit,
            "wrong_acc": wrong_acc,
        }


def print_scoreboard(receipt: dict[str, Any]) -> None:
    print(f"=== MetalBench ({receipt['schema']}) | host={receipt['host']} ===")
    tracks = receipt["tracks"]

    if "cpu_x86_64" in tracks:
        t = tracks["cpu_x86_64"]
        has_gcc = any("gcc" in row["backends"] for row in t["kernels"])
        print("\n[Track 1: cpu_x86_64 — Standalone Bare-Metal ELF64 vs Host Compilers]")
        if has_gcc:
            hdr = f"{'Kernel':<18} | {'Axon Cmp':>8} | {'Axon Run':>9} | {'Clang -O3':>9} | {'GCC -O3':>9} | {'vs Clang':>8} | {'Axon B':>7} | {'Match'}"
        else:
            hdr = f"{'Kernel':<18} | {'Axon Cmp':>8} | {'Axon Run':>9} | {'Clang -O3':>9} | {'vs Clang':>8} | {'Axon B':>7} | {'Match'}"
        print(hdr)
        print("-" * len(hdr))
        for row in t["kernels"]:
            ax = row["backends"].get("axon", {})
            cl = row["backends"].get("clang", {})
            gc = row["backends"].get("gcc", {})
            ax_cmp = f"{ax.get('compile_ms', 0):.2f}ms" if ax else "-"
            ax_run = f"{ax.get('run_median_ms', 0):.2f}ms" if ax else "-"
            cl_run = f"{cl.get('run_median_ms', 0):.2f}ms" if cl else "-"
            gc_run = f"{gc.get('run_median_ms', 0):.2f}ms" if gc else "-"
            par = f"{ax.get('parity_vs_clang_pct', 0):.1f}%" if "parity_vs_clang_pct" in ax else "-"
            sz = f"{ax.get('binary_bytes', 0)}B" if ax else "-"
            ok = "OK" if row["bit_exact"] else "MISMATCH"
            if has_gcc:
                print(f"{row['kernel']:<18} | {ax_cmp:>8} | {ax_run:>9} | {cl_run:>9} | {gc_run:>9} | {par:>8} | {sz:>7} | {ok}")
            else:
                print(f"{row['kernel']:<18} | {ax_cmp:>8} | {ax_run:>9} | {cl_run:>9} | {par:>8} | {sz:>7} | {ok}")

    if "cpu_x86_64_avx2" in tracks:
        t = tracks["cpu_x86_64_avx2"]
        print("\n[Track 1B: cpu_x86_64_avx2 — In-Process AVX2+FMA Pointer Kernels (Shared Buffers)]")
        hdr = f"{'Kernel':<14} | {'Axon Run':>9} | {'Clang -O3':>9} | {'Clang FM':>9} | {'GCC -O3':>9} | {'vs FM':>7} | {'GFLOP/s':>7} | {'Match'}"
        print(hdr)
        print("-" * len(hdr))
        for row in t["kernels"]:
            ax = row["backends"].get("axon", {})
            cl = row["backends"].get("clang", {})
            cf = row["backends"].get("clang-fast", {})
            gc = row["backends"].get("gcc", {})
            ax_run = f"{ax.get('run_median_ms', 0):.3f}ms" if ax else "-"
            cl_run = f"{cl.get('run_median_ms', 0):.3f}ms" if cl else "-"
            cf_run = f"{cf.get('run_median_ms', 0):.3f}ms" if cf else "-"
            gc_run = f"{gc.get('run_median_ms', 0):.3f}ms" if gc else "-"
            par = f"{ax.get('parity_vs_clang_pct', 0):.1f}%" if "parity_vs_clang_pct" in ax else "-"
            gf = f"{ax.get('gflops', 0):.2f}" if ax else "-"
            ok = "OK" if row["fp_exact"] else "MISMATCH"
            print(f"{row['kernel']:<14} | {ax_run:>9} | {cl_run:>9} | {cf_run:>9} | {gc_run:>9} | {par:>7} | {gf:>7} | {ok}")

    if "gpu_gfx1151" in tracks:
        g = tracks["gpu_gfx1151"]
        da = g.get("disasm_audit", {})
        print("\n[Track 2: gpu_gfx1151 — Zero-ROCm AMD RDNA 3.5 Codegen & ISA Audit]")
        print(
            f"  evo_daxpy: compile={g['compile_ms']:.2f}ms (internal {g.get('internal_compile_us')}us) | "
            f"hsaco={g.get('elf64_hsaco_bytes')}B | kfd_blob={g.get('kfd_kernel_object_bytes')}B | "
            f"words={g.get('instruction_words')} | vgpr={g.get('vgpr_count')} sgpr={g.get('sgpr_count')} | "
            f"ext_tools={g.get('external_tools_invoked')}"
        )
        if da.get("available"):
            print(
                f"  objdump ({da['tool']}): global_load_b64={da['global_load_b64_count']} "
                f"s_waitcnt={da['s_waitcnt_count']} v_lshlrev_b32={da['v_lshlrev_b32_count']} "
                f"v_fma_f64={da['v_fma_f64_count']} endpgm={da['has_s_endpgm']}"
            )

    if "gpu_gfx1151_live" in tracks:
        lv = tracks["gpu_gfx1151_live"]
        print(f"\n[Track 2B: gpu_gfx1151_live — Evo Zero-ROCm /dev/kfd Timing (target={lv.get('target')})]")
        if not lv.get("available"):
            print(f"  skipped: {lv.get('reason') or lv.get('error')}")
        elif lv.get("error"):
            print(f"  error: {lv['error']}")
        else:
            print(
                f"  {lv.get('gpu_arch')} ({lv.get('cu_count')} CUs, CWSR={lv.get('cwsr_size')}B): "
                f"probe={lv.get('probe_us')}us | compile={lv.get('compile_us')}us | "
                f"open={lv.get('open_us')}us | create_queue={lv.get('queue_create_us')}us (qid={lv.get('queue_id')})"
            )
            if lv.get("dispatch_ok"):
                print(
                    f"  AQL dispatch (N={lv.get('n')}): cold={lv.get('cold_dispatch_us')}us | "
                    f"warm_med={lv.get('warm_median_us')}us | wrong_acc={lv.get('wrong_acc')}"
                )
            else:
                print(f"  AQL dispatch status: {lv.get('dispatch_error')}")

    if "gpu_sm120" in tracks:
        s = tracks["gpu_sm120"]
        pa = s.get("ptxas_audit", {})
        print("\n[Track 3: gpu_sm120 — Zero-LLVM NVIDIA Blackwell PTX 8.7 Static Verify (GPU1 Untouched)]")
        print(
            f"  saxpy_sm120 ({s['target_sm']}): compile={s['compile_ms']:.2f}ms | "
            f"ptx={s['ptx_bytes']}B | ext_tools={s.get('external_tools_invoked')}"
        )
        if pa.get("available"):
            print(
                f"  ptxas -v ({pa['sm']}): valid={pa['valid']} | ptxas={pa['ptxas_ms']:.2f}ms | "
                f"regs={pa['registers']} | spill_bytes={pa['spill_store_bytes']} | cubin={pa['cubin_bytes']}B"
            )

    avail = [k for k, v in receipt["competitor_probe"].items() if v["available"]]
    missing = [k for k, v in receipt["competitor_probe"].items() if not v["available"]]
    print(f"\n[Competitor Probe] available={avail} | not_installed={missing}")
    print(f"[Gate] total_wrong_acc={receipt['total_wrong_acc']} ({'PASS' if receipt['total_wrong_acc'] == 0 else 'FAIL'})")


def main() -> int:
    ap = argparse.ArgumentParser(description="MetalBench cross-silicon bare-metal benchmark suite")
    ap.add_argument(
        "--track",
        default="all",
        choices=["all", "cpu_x86_64", "cpu_x86_64_avx2", "gpu_gfx1151", "gpu_gfx1151_live", "gpu_sm120"],
        help="Benchmark track to execute",
    )
    ap.add_argument("--axon-bin", default=None, help="Path to axon-polyglot binary")
    ap.add_argument("--runs", type=int, default=5, help="Timed executions per CPU kernel (median, >= 1)")
    ap.add_argument("--backends", default="axon,clang,gcc", help="Comma-separated CPU backends")
    ap.add_argument("--kernels", default=None, help="Comma-separated subset of CPU kernels")
    ap.add_argument("--sm", default="sm_120", help="Target NVIDIA SM for gpu_sm120 track")
    ap.add_argument("--evo-ssh", default=None, help="Optional SSH host (e.g. `evo`) for live /dev/kfd timing")
    ap.add_argument("--json", action="store_true", help="Print JSON receipt to stdout")
    ap.add_argument("--out-json", default=None, help="Write JSON receipt to file")
    args = ap.parse_args()

    if args.runs <= 0:
        print("--runs must be >= 1", file=sys.stderr)
        return 2

    axon_bin = find_axon_bin(args.axon_bin)
    backends = [b.strip() for b in args.backends.split(",") if b.strip()]
    kernels = [k.strip() for k in args.kernels.split(",") if k.strip()] if args.kernels else None
    if kernels:
        unknown = [k for k in kernels if k not in CPU_KERNELS]
        if unknown:
            print(f"unknown kernels: {unknown}", file=sys.stderr)
            return 2

    tracks: dict[str, Any] = {}
    if args.track in ("all", "cpu_x86_64"):
        tracks["cpu_x86_64"] = run_cpu_track(axon_bin, args.runs, kernels, backends)
    if args.track in ("all", "cpu_x86_64_avx2"):
        avx2_backends = list(backends)
        if "clang" in avx2_backends and "clang-fast" not in avx2_backends:
            avx2_backends.insert(avx2_backends.index("clang") + 1, "clang-fast")
        tracks["cpu_x86_64_avx2"] = run_avx2_pointer_track(axon_bin, args.runs, avx2_backends)
    if args.track in ("all", "gpu_gfx1151"):
        tracks["gpu_gfx1151"] = run_gfx1151_track(axon_bin)
    if args.track == "gpu_gfx1151_live" or (args.track == "all" and (args.evo_ssh or os.path.exists("/dev/kfd"))):
        tracks["gpu_gfx1151_live"] = run_evo_kfd_live_track(axon_bin, args.evo_ssh)
    if args.track in ("all", "gpu_sm120"):
        tracks["gpu_sm120"] = run_sm120_track(axon_bin, sm=args.sm)

    total_wrong_acc = sum(int(t.get("wrong_acc", 0)) for t in tracks.values())
    receipt = {
        "schema": SCHEMA_VERSION,
        "ts_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "host": platform.node(),
        "arch": platform.machine(),
        "axon_bin": axon_bin,
        "tracks": tracks,
        "competitor_probe": probe_competitors(axon_bin),
        "total_wrong_acc": total_wrong_acc,
    }

    if args.out_json:
        with open(args.out_json, "w", encoding="utf-8") as f:
            json.dump(receipt, f, indent=2)

    if args.json:
        print(json.dumps(receipt, indent=2))
    else:
        print_scoreboard(receipt)

    return 0 if total_wrong_acc == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
