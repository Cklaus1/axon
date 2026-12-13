#!/usr/bin/env python3
"""
MetalBench: Cross-Silicon Bare-Metal Kernel & Codegen Benchmark Suite.

Compares Axon Metal (`axon-polyglot` zero-LLVM x86_64, zero-ROCm gfx1151 RDNA 3.5,
and zero-LLVM sm_120 PTX 8.7) against native compilers (`clang -O3 -march=native`,
`gcc -O3 -march=native`) across:
  - Track 1 (`cpu_x86_64`): Standalone bare-metal ELF64 integer + scalar FP + ABI kernels
  - Track 1B (`cpu_x86_64_avx2`): In-process SIMD/memory/branch/sort/hash pointer kernels
  - Track 1C (`polyglot_parity`): Zero-LLVM frontend parity across C, Python, and TypeScript
  - Track 2 (`gpu_gfx1151`): Zero-ROCm AMD RDNA 3.5 scalar + BF16 GEMV/WMMA ISA audit
  - Track 2B (`gpu_gfx1151_live`): Live Evo `/dev/kfd` latency & bandwidth sweep
  - Track 3 (`gpu_sm120`): Zero-LLVM NVIDIA Blackwell PTX 8.7 static verify (GPU 1 untouched)

Safety:
  - GPU tracks (`gpu_gfx1151`, `gpu_sm120`) perform pure-CPU zero-LLVM codegen +
    static ISA/PTX verification only; they NEVER launch load on GPU 1 (`cere-t4.service`).
  - Fails closed with exit code 1 if any kernel reports `WrongAcc > 0`.
"""

from __future__ import annotations

import argparse
import array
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
# Track 1: Standalone Bare-Metal ELF64 CPU Kernels (0 libc deps)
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
        "focus": "Granlund-Montgomery + Mersenne 64b mod",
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
    "mandelbrot-f64": {
        "focus": "scalar f64 escape-time loop + FP register pressure",
        "noinline_fn": None,
        "fp_strict": True,
        "c_src": r"""
long long main(void) {
    long long inside = 0;
    for (long long py = 0; py < 400; py = py + 1) {
        double ci = (double)py * 0.0075 - 1.5;
        for (long long px = 0; px < 400; px = px + 1) {
            double cr = (double)px * 0.0075 - 2.0;
            double zr = 0.0;
            double zi = 0.0;
            long long it = 0;
            while (it < 120) {
                double zr2 = zr * zr;
                double zi2 = zi * zi;
                if (zr2 + zi2 > 4.0) break;
                zi = 2.0 * zr * zi + ci;
                zr = zr2 - zi2 + cr;
                it = it + 1;
            }
            if (it == 120) inside = inside + 1;
        }
    }
    return inside;
}
""",
    },
    "newton-sqrt-5m": {
        "focus": "scalar f64 division + FP latency chain",
        "noinline_fn": None,
        "c_src": r"""
long long main(void) {
    double s = 0.0;
    for (long long i = 1; i <= 5000000; i = i + 1) {
        double x = (double)i;
        double g = x * 0.5;
        g = 0.5 * (g + x / g);
        g = 0.5 * (g + x / g);
        g = 0.5 * (g + x / g);
        s = s + g;
    }
    return (long long)s;
}
""",
    },
    "multi-fn-abi-10m": {
        "focus": "6-arg SysV ABI call overhead + helper boundary",
        "noinline_fn": "poly6",
        "c_src": r"""
long long poly6(long long a, long long b, long long c, long long d, long long e, long long f) {
    return (a * 3 + b * 5 + c * 7) ^ (d * 11 + e * 13 + f * 17);
}
long long main(void) {
    long long s = 0;
    for (long long i = 0; i < 10000000; i = i + 1) {
        s = s + poly6(i, i + 1, i + 2, i + 3, i + 4, s & 255);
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

GPU_SM120_KERNELS: dict[str, str] = {
    "saxpy_sm120": """\
def saxpy_sm120(x: list[float], y: list[float], a: float, n: int) -> None:
    gid: int = gpu_global_id_x()
    if gid < n:
        y[gid] = a * x[gid] + y[gid]
""",
    "vec_relu_sm120": """\
def vec_relu_sm120(x: list[float], y: list[float], n: int) -> None:
    gid: int = gpu_global_id_x()
    if gid < n:
        v: float = x[gid]
        if v < 0.0:
            v = 0.0
        y[gid] = v
""",
}

# ---------------------------------------------------------------------------
# Track 1B: In-Process SIMD / Memory / Branch / Sort / Hash Pointer Kernels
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

AVX2_EXTRA_C_SRC = r"""
#include <stdint.h>

double dot_f32(const float * __restrict a, const float * __restrict b, int64_t n) {
    double acc = 0.0;
    for (int64_t i = 0; i < n; i++) {
        acc += (double)a[i] * (double)b[i];
    }
    return acc;
}

int64_t sum_i32(const int32_t * __restrict a, int64_t n) {
    int64_t acc = 0;
    for (int64_t i = 0; i < n; i++) {
        acc += (int64_t)a[i];
    }
    return acc;
}

int64_t saxpy_f64(const double * __restrict x, double * __restrict y, double alpha, int64_t n) {
    for (int64_t i = 0; i < n; i++) {
        y[i] = alpha * x[i] + y[i];
    }
    return n;
}

int64_t relu_clamp_f64(const double * __restrict x, double * __restrict y, int64_t n) {
    for (int64_t i = 0; i < n; i++) {
        double v = x[i];
        if (v < 0.0) v = 0.0;
        if (v > 6.0) v = 6.0;
        y[i] = v;
    }
    return n;
}

int64_t gemv_f64(const double * __restrict a, const double * __restrict x, double * __restrict y, int64_t m, int64_t n) {
    for (int64_t i = 0; i < m; i++) {
        int64_t row = i * n;
        double acc = 0.0;
        for (int64_t j = 0; j < n; j++) {
            acc += a[row + j] * x[j];
        }
        y[i] = acc;
    }
    return m;
}

int64_t matmul_nt_f64(const double * __restrict a, const double * __restrict b, double * __restrict c, int64_t n) {
    for (int64_t i = 0; i < n; i++) {
        int64_t row = i * n;
        for (int64_t j = 0; j < n; j++) {
            double acc = 0.0;
            for (int64_t k = 0; k < n; k++) {
                acc += a[row + k] * b[k * n + j];
            }
            c[row + j] = acc;
        }
    }
    return n * n;
}

int64_t sieve_u8(unsigned char * __restrict flags, int64_t n) {
    for (int64_t i = 0; i < n; i++) flags[i] = 1;
    flags[0] = 0;
    flags[1] = 0;
    for (int64_t p = 2; p * p < n; p++) {
        if (flags[p] != 0) {
            for (int64_t k = p * p; k < n; k = k + p) {
                flags[k] = 0;
            }
        }
    }
    int64_t cnt = 0;
    for (int64_t i = 2; i < n; i++) {
        if (flags[i] != 0) cnt = cnt + 1;
    }
    return cnt;
}

void qsort_rec(int64_t *a, int64_t lo, int64_t hi) {
    if (lo >= hi) return;
    int64_t pivot = a[(lo + hi) / 2];
    int64_t i = lo;
    int64_t j = hi;
    while (i <= j) {
        while (a[i] < pivot) i = i + 1;
        while (a[j] > pivot) j = j - 1;
        if (i <= j) {
            int64_t tmp = a[i];
            a[i] = a[j];
            a[j] = tmp;
            i = i + 1;
            j = j - 1;
        }
    }
    if (lo < j) qsort_rec(a, lo, j);
    if (i < hi) qsort_rec(a, i, hi);
}

int64_t qsort_i64(int64_t *a, int64_t n) {
    if (n > 1) qsort_rec(a, 0, n - 1);
    return a[0] ^ a[n / 2] ^ a[n - 1];
}

int64_t fnv1a_u8(const unsigned char * __restrict buf, int64_t n) {
    int64_t h = 1469598103;
    for (int64_t i = 0; i < n; i++) {
        h = (h ^ (int64_t)buf[i]) * 16777619;
    }
    return h;
}
"""

AVX2_C_SRC = (
    r"""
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
    + AVX2_EXTRA_C_SRC.replace("#include <stdint.h>", "")
)

# ---------------------------------------------------------------------------
# Track 1C: Zero-LLVM Polyglot Frontend Parity (C vs Python vs TypeScript)
# ---------------------------------------------------------------------------
PARITY_STANDALONE_KERNELS: dict[str, dict[str, str]] = {
    "parity-lcg-mod-5m": {
        "c": r"""
long long main(void) {
    long long s = 0;
    long long x = 1234567;
    for (long long i = 0; i < 5000000; i = i + 1) {
        x = (x * 1664525 + 1013904223) % 2147483647;
        s = s + (x % 97);
    }
    return s;
}
""",
        "py": """\
def main() -> int:
    s: int = 0
    x: int = 1234567
    for i in range(5000000):
        x = (x * 1664525 + 1013904223) % 2147483647
        s = s + (x % 97)
    return s
""",
        "ts": """\
export function main(): bigint {
    let s: bigint = 0;
    let x: bigint = 1234567;
    for (let i: bigint = 0; i < 5000000; i = i + 1) {
        x = (x * 1664525 + 1013904223) % 2147483647;
        s = s + (x % 97);
    }
    return s;
}
""",
    },
    "parity-fib-30": {
        "c": r"""
long long fib(long long n) {
    if (n <= 1) return n;
    return fib(n - 1) + fib(n - 2);
}
long long main(void) {
    return fib(30);
}
""",
        "py": """\
def fib(n: int) -> int:
    if n <= 1:
        return n
    return fib(n - 1) + fib(n - 2)

def main() -> int:
    return fib(30)
""",
        "ts": """\
export function fib(n: bigint): bigint {
    if (n <= 1) return n;
    return fib(n - 1) + fib(n - 2);
}
export function main(): bigint {
    return fib(30);
}
""",
    },
}

PARITY_SIMD_DOT: dict[str, str] = {
    "c": r"""
#include <stdint.h>
double dot_f64(const double *a, const double *b, int64_t n) {
    double acc = 0.0;
    for (int64_t i = 0; i < n; i++) {
        acc += a[i] * b[i];
    }
    return acc;
}
""",
    "py": """\
def dot_f64(a: list[float], b: list[float], n: int) -> float:
    acc: float = 0.0
    for i in range(n):
        acc = acc + a[i] * b[i]
    return acc
""",
    "ts": """\
export function dot_f64(a: Float64Array, b: Float64Array, n: bigint): number {
    let acc: number = 0.0;
    for (let i: bigint = 0; i < n; i = i + 1) {
        acc = acc + a[i] * b[i];
    }
    return acc;
}
""",
}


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


def _summarize_times(times_ms: list[float]) -> dict[str, float]:
    s = sorted(times_ms)
    n = len(s)
    med = statistics.median(s)
    p95 = s[min(n - 1, int(math.ceil(0.95 * n)) - 1)]
    q1 = s[n // 4]
    q3 = s[min(n - 1, (3 * n) // 4)]
    return {
        "median_ms": med,
        "min_ms": s[0],
        "p95_ms": p95,
        "iqr_ms": max(0.0, q3 - q1),
    }


def _geomean(values: list[float]) -> float | None:
    pos = [v for v in values if v and v > 0.0 and math.isfinite(v)]
    if not pos:
        return None
    return math.exp(sum(math.log(v) for v in pos) / len(pos))


def _interleaved_bench(
    callables: dict[str, Any],
    runs: int,
    reset_fn: Any = None,
) -> dict[str, tuple[dict[str, float], Any]]:
    """Run 1 warmup + `runs` interleaved A/B iterations across all backends to neutralize cache/load drift."""
    names = list(callables.keys())
    vals: dict[str, Any] = {}
    times: dict[str, list[float]] = {n: [] for n in names}

    # Warmup pass
    for n in names:
        if reset_fn:
            reset_fn()
        vals[n] = callables[n]()

    # Interleaved timed passes (rotate starting backend each iteration)
    for r in range(runs):
        order = names[r % len(names) :] + names[: r % len(names)]
        for n in order:
            if reset_fn:
                reset_fn()
            t0 = time.perf_counter()
            cur = callables[n]()
            t1 = time.perf_counter()
            times[n].append((t1 - t0) * 1000.0)
            vals[n] = cur

    return {n: (_summarize_times(times[n]), vals[n]) for n in names}


def _make_tiled_array(typecode: str, pattern: list[Any], count: int) -> array.array:
    pat = array.array(typecode, pattern)
    reps = count // len(pat)
    rem = count % len(pat)
    out = pat * reps
    if rem:
        out.extend(pat[:rem])
    return out


def run_avx2_pointer_track(
    axon_bin: str,
    runs: int,
    backends: list[str],
    vec_n: int = 1_000_000,
    mm_n: int = 256,
) -> dict[str, Any]:
    """In-process SIMD / memory / branch / sort / hash pointer kernels with interleaved A/B timing."""
    f32_n = 2_000_000
    i32_n = 2_000_000
    dram_n = 8_000_000
    gemv_m, gemv_n = 1024, 1024
    mm_odd = 255
    mm_nt = 128
    sieve_n = 1_000_000
    qsort_n = 100_000
    fnv_n = 4_000_000

    # Fast zero-copy ctypes views backed by tiled array.array buffers
    a_arr = _make_tiled_array("d", [(i % 97) * 0.0125 - 0.5 for i in range(4096)], vec_n)
    b_arr = _make_tiled_array("d", [(i % 89) * 0.015 + 0.25 for i in range(4096)], vec_n)
    y_f64_arr = array.array("d", [0.0]) * vec_n
    a_buf = (ctypes.c_double * vec_n).from_buffer(a_arr)
    b_buf = (ctypes.c_double * vec_n).from_buffer(b_arr)
    y_f64_buf = (ctypes.c_double * vec_n).from_buffer(y_f64_arr)

    da_arr = _make_tiled_array("d", [(i % 97) * 0.0125 - 0.5 for i in range(4096)], dram_n)
    db_arr = _make_tiled_array("d", [(i % 89) * 0.015 + 0.25 for i in range(4096)], dram_n)
    da_buf = (ctypes.c_double * dram_n).from_buffer(da_arr)
    db_buf = (ctypes.c_double * dram_n).from_buffer(db_arr)

    af32_arr = _make_tiled_array("f", [(i % 61) * 0.025 - 0.75 for i in range(4096)], f32_n)
    bf32_arr = _make_tiled_array("f", [(i % 53) * 0.02 + 0.125 for i in range(4096)], f32_n)
    af32_buf = (ctypes.c_float * f32_n).from_buffer(af32_arr)
    bf32_buf = (ctypes.c_float * f32_n).from_buffer(bf32_arr)

    ai32_arr = _make_tiled_array("i", [((i * 17) % 10000) - 5000 for i in range(4096)], i32_n)
    ai32_buf = (ctypes.c_int32 * i32_n).from_buffer(ai32_arr)

    mm_len = mm_n * mm_n
    ma_arr = _make_tiled_array("d", [((i * 7) % 101) * 0.01 - 0.5 for i in range(4096)], mm_len)
    mbt_arr = _make_tiled_array("d", [((i * 11) % 97) * 0.01 + 0.25 for i in range(4096)], mm_len)
    mc_arr = array.array("d", [0.0]) * mm_len
    ma_buf = (ctypes.c_double * mm_len).from_buffer(ma_arr)
    mbt_buf = (ctypes.c_double * mm_len).from_buffer(mbt_arr)
    mc_buf = (ctypes.c_double * mm_len).from_buffer(mc_arr)

    # Odd 255x255 and non-transposed 128x128 reuse ma/mbt/mc slices cleanly
    gemv_a_len = gemv_m * gemv_n
    ga_arr = _make_tiled_array("d", [((i * 13) % 83) * 0.01 - 0.4 for i in range(4096)], gemv_a_len)
    gx_arr = _make_tiled_array("d", [(i % 71) * 0.02 - 0.5 for i in range(1024)], gemv_n)
    gy_arr = array.array("d", [0.0]) * gemv_m
    ga_buf = (ctypes.c_double * gemv_a_len).from_buffer(ga_arr)
    gx_buf = (ctypes.c_double * gemv_n).from_buffer(gx_arr)
    gy_buf = (ctypes.c_double * gemv_m).from_buffer(gy_arr)

    sieve_arr = bytearray(sieve_n)
    sieve_buf = (ctypes.c_uint8 * sieve_n).from_buffer(sieve_arr)

    # Deterministic LCG unsorted array for qsort (copied fresh before every timed call)
    qsort_src_vals: list[int] = []
    st = 0x123456789ABCDEF
    for _ in range(qsort_n):
        st = (st * 6364136223846793005 + 1442695040888963407) & 0x7FFFFFFFFFFFFFFF
        qsort_src_vals.append(st)
    qsort_src = array.array("q", qsort_src_vals)
    qsort_work = array.array("q", qsort_src)
    qsort_buf = (ctypes.c_int64 * qsort_n).from_buffer(qsort_work)

    fnv_pat = bytes((i * 31 + 17) & 0xFF for i in range(4096))
    fnv_arr = bytearray((fnv_pat * (fnv_n // 4096 + 1))[:fnv_n])
    fnv_buf = (ctypes.c_uint8 * fnv_n).from_buffer(fnv_arr)

    # C function pointer types
    dot_ty = ctypes.CFUNCTYPE(ctypes.c_double, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.c_int64)
    sum_ty = ctypes.CFUNCTYPE(ctypes.c_double, ctypes.POINTER(ctypes.c_double), ctypes.c_int64)
    mm_ty = ctypes.CFUNCTYPE(ctypes.c_int64, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.c_int64)
    dot_f32_ty = ctypes.CFUNCTYPE(ctypes.c_double, ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float), ctypes.c_int64)
    sum_i32_ty = ctypes.CFUNCTYPE(ctypes.c_int64, ctypes.POINTER(ctypes.c_int32), ctypes.c_int64)
    saxpy_ty = ctypes.CFUNCTYPE(ctypes.c_int64, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.c_double, ctypes.c_int64)
    relu_ty = ctypes.CFUNCTYPE(ctypes.c_int64, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.c_int64)
    gemv_ty = ctypes.CFUNCTYPE(ctypes.c_int64, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.c_int64, ctypes.c_int64)
    u8_ty = ctypes.CFUNCTYPE(ctypes.c_int64, ctypes.POINTER(ctypes.c_uint8), ctypes.c_int64)
    qsort_ty = ctypes.CFUNCTYPE(ctypes.c_int64, ctypes.POINTER(ctypes.c_int64), ctypes.c_int64)

    kernel_specs = [
        ("dot_f64_1m", 2 * vec_n * 8, 2 * vec_n, False),
        ("sum_f64_1m", vec_n * 8, vec_n, False),
        (f"matmul_{mm_n}", 3 * mm_len * 8, 2 * (mm_n ** 3), False),
        ("dot_f64_8m", 2 * dram_n * 8, 2 * dram_n, False),
        ("dot_f32_2m", 2 * f32_n * 4, 2 * f32_n, False),
        ("sum_i32_2m", i32_n * 4, i32_n, True),
        ("saxpy_f64_1m", 3 * vec_n * 8, 2 * vec_n, False),
        ("relu_clamp_1m", 2 * vec_n * 8, 2 * vec_n, False),
        ("gemv_1024", (gemv_a_len + gemv_m + gemv_n) * 8, 2 * gemv_a_len, False),
        ("matmul_255", 3 * (mm_odd ** 2) * 8, 2 * (mm_odd ** 3), False),
        ("matmul_128_nt", 3 * (mm_nt ** 2) * 8, 2 * (mm_nt ** 3), False),
        ("sieve_u8_1m", sieve_n, sieve_n, True),
        ("qsort_i64_100k", qsort_n * 8, int(qsort_n * math.log2(qsort_n)), True),
        ("fnv1a_u8_4m", fnv_n, 2 * fnv_n, True),
    ]
    per_kernel: dict[str, dict[str, Any]] = {
        kname: {"kernel": kname, "bytes": nbytes, "flops": nflops, "is_int": is_int, "backends": {}, "values": {}}
        for kname, nbytes, nflops, is_int in kernel_specs
    }

    with tempfile.TemporaryDirectory(prefix="metalbench_avx2_") as td:
        py_path = os.path.join(td, "avx2_kernels.py")
        extra_c_path = os.path.join(td, "avx2_extra.c")
        c_path = os.path.join(td, "avx2_kernels.c")
        with open(py_path, "w", encoding="utf-8") as f:
            f.write(AVX2_PY_SRC)
        with open(extra_c_path, "w", encoding="utf-8") as f:
            f.write(AVX2_EXTRA_C_SRC)
        with open(c_path, "w", encoding="utf-8") as f:
            f.write(AVX2_C_SRC)

        # Compile all requested backends upfront so we can run interleaved A/B timing!
        pages: list[_ExecCodePage] = []
        backend_meta: dict[str, dict[str, Any]] = {}
        backend_fns: dict[str, dict[str, Any]] = {}

        try:
            for be in backends:
                if be == "axon":
                    t0 = time.perf_counter()
                    res_py = subprocess.run([axon_bin, "zero-jit-dump", py_path], capture_output=True, text=True, check=True)
                    res_ex = subprocess.run([axon_bin, "zero-jit-dump", extra_c_path], capture_output=True, text=True, check=True)
                    cmp_ms = (time.perf_counter() - t0) * 1000.0
                    d_py = json.loads(res_py.stdout)
                    d_ex = json.loads(res_ex.stdout)
                    p_py = _ExecCodePage(bytes.fromhex(d_py["code_hex"]))
                    p_ex = _ExecCodePage(bytes.fromhex(d_ex["code_hex"]))
                    pages.extend([p_py, p_ex])
                    s_py, s_ex = d_py["symbols"], d_ex["symbols"]
                    backend_meta["axon"] = {
                        "compile_ms": round(cmp_ms, 3),
                        "internal_compile_us": (d_py.get("compile_us") or 0) + (d_ex.get("compile_us") or 0),
                        "code_bytes": (d_py.get("code_bytes") or 0) + (d_ex.get("code_bytes") or 0),
                        "external_tools_invoked": list(d_py.get("external_tools_invoked", [])) + list(d_ex.get("external_tools_invoked", [])),
                    }
                    backend_fns["axon"] = {
                        "dot_f64": dot_ty(p_py.addr + int(s_py["dot_f64"])),
                        "sum_f64": sum_ty(p_py.addr + int(s_py["sum_f64"])),
                        "matmul_f64": mm_ty(p_py.addr + int(s_py["matmul_f64"])),
                        "dot_f32": dot_f32_ty(p_ex.addr + int(s_ex["dot_f32"])),
                        "sum_i32": sum_i32_ty(p_ex.addr + int(s_ex["sum_i32"])),
                        "saxpy_f64": saxpy_ty(p_ex.addr + int(s_ex["saxpy_f64"])),
                        "relu_clamp_f64": relu_ty(p_ex.addr + int(s_ex["relu_clamp_f64"])),
                        "gemv_f64": gemv_ty(p_ex.addr + int(s_ex["gemv_f64"])),
                        "matmul_nt_f64": mm_ty(p_ex.addr + int(s_ex["matmul_nt_f64"])),
                        "sieve_u8": u8_ty(p_ex.addr + int(s_ex["sieve_u8"])),
                        "qsort_i64": qsort_ty(p_ex.addr + int(s_ex["qsort_i64"])),
                        "fnv1a_u8": u8_ty(p_ex.addr + int(s_ex["fnv1a_u8"])),
                    }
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
                    sigs = {
                        "dot_f64": ([ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.c_int64], ctypes.c_double),
                        "sum_f64": ([ctypes.POINTER(ctypes.c_double), ctypes.c_int64], ctypes.c_double),
                        "matmul_f64": ([ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.c_int64], ctypes.c_int64),
                        "dot_f32": ([ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float), ctypes.c_int64], ctypes.c_double),
                        "sum_i32": ([ctypes.POINTER(ctypes.c_int32), ctypes.c_int64], ctypes.c_int64),
                        "saxpy_f64": ([ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.c_double, ctypes.c_int64], ctypes.c_int64),
                        "relu_clamp_f64": ([ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.c_int64], ctypes.c_int64),
                        "gemv_f64": ([ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.c_int64, ctypes.c_int64], ctypes.c_int64),
                        "matmul_nt_f64": ([ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.c_int64], ctypes.c_int64),
                        "sieve_u8": ([ctypes.POINTER(ctypes.c_uint8), ctypes.c_int64], ctypes.c_int64),
                        "qsort_i64": ([ctypes.POINTER(ctypes.c_int64), ctypes.c_int64], ctypes.c_int64),
                        "fnv1a_u8": ([ctypes.POINTER(ctypes.c_uint8), ctypes.c_int64], ctypes.c_int64),
                    }
                    fns: dict[str, Any] = {}
                    for fname, (argt, rest) in sigs.items():
                        fn = getattr(lib, fname)
                        fn.argtypes = argt
                        fn.restype = rest
                        fns[fname] = fn
                    backend_meta[be] = {"compile_ms": round(cmp_ms, 3), "code_bytes": os.path.getsize(so_path)}
                    backend_fns[be] = fns

            def _reset_saxpy() -> None:
                ctypes.memmove(ctypes.addressof(y_f64_buf), ctypes.addressof(b_buf), vec_n * 8)

            def _reset_qsort() -> None:
                qsort_work[:] = qsort_src

            kernel_runners: dict[str, tuple[Any, Any]] = {
                "dot_f64_1m": (lambda f: (lambda: float(f["dot_f64"](a_buf, b_buf, vec_n))), None),
                "sum_f64_1m": (lambda f: (lambda: float(f["sum_f64"](a_buf, vec_n))), None),
                f"matmul_{mm_n}": (
                    lambda f: (lambda: (f["matmul_f64"](ma_buf, mbt_buf, mc_buf, mm_n), float(mc_buf[0] + mc_buf[mm_len // 2] + mc_buf[mm_len - 1]))[1]),
                    None,
                ),
                "dot_f64_8m": (lambda f: (lambda: float(f["dot_f64"](da_buf, db_buf, dram_n))), None),
                "dot_f32_2m": (lambda f: (lambda: float(f["dot_f32"](af32_buf, bf32_buf, f32_n))), None),
                "sum_i32_2m": (lambda f: (lambda: int(f["sum_i32"](ai32_buf, i32_n))), None),
                "saxpy_f64_1m": (
                    lambda f: (lambda: (f["saxpy_f64"](a_buf, y_f64_buf, 1.5, vec_n), float(y_f64_buf[0] + y_f64_buf[vec_n // 2] + y_f64_buf[vec_n - 1]))[1]),
                    _reset_saxpy,
                ),
                "relu_clamp_1m": (
                    lambda f: (lambda: (f["relu_clamp_f64"](a_buf, y_f64_buf, vec_n), float(y_f64_buf[0] + y_f64_buf[vec_n // 2] + y_f64_buf[vec_n - 1]))[1]),
                    None,
                ),
                "gemv_1024": (
                    lambda f: (lambda: (f["gemv_f64"](ga_buf, gx_buf, gy_buf, gemv_m, gemv_n), float(gy_buf[0] + gy_buf[gemv_m // 2] + gy_buf[gemv_m - 1]))[1]),
                    None,
                ),
                "matmul_255": (
                    lambda f: (lambda: (f["matmul_f64"](ma_buf, mbt_buf, mc_buf, mm_odd), float(mc_buf[0] + mc_buf[(mm_odd * mm_odd) // 2] + mc_buf[mm_odd * mm_odd - 1]))[1]),
                    None,
                ),
                "matmul_128_nt": (
                    lambda f: (lambda: (f["matmul_nt_f64"](ma_buf, mbt_buf, mc_buf, mm_nt), float(mc_buf[0] + mc_buf[(mm_nt * mm_nt) // 2] + mc_buf[mm_nt * mm_nt - 1]))[1]),
                    None,
                ),
                "sieve_u8_1m": (lambda f: (lambda: int(f["sieve_u8"](sieve_buf, sieve_n))), None),
                "qsort_i64_100k": (lambda f: (lambda: int(f["qsort_i64"](qsort_buf, qsort_n))), _reset_qsort),
                "fnv1a_u8_4m": (lambda f: (lambda: int(f["fnv1a_u8"](fnv_buf, fnv_n))), None),
            }

            for kname, _, _, _ in kernel_specs:
                mk_call, reset_fn = kernel_runners[kname]
                calls = {be: mk_call(fns) for be, fns in backend_fns.items()}
                res_map = _interleaved_bench(calls, runs=runs, reset_fn=reset_fn)
                entry = per_kernel[kname]
                for be, (stats, val) in res_map.items():
                    med_ms = stats["median_ms"]
                    gflops = (entry["flops"] / (med_ms / 1000.0)) / 1e9 if med_ms > 0 else 0.0
                    gbps = (entry["bytes"] / (med_ms / 1000.0)) / 1e9 if med_ms > 0 else 0.0
                    entry["backends"][be] = {
                        **backend_meta[be],
                        "run_median_ms": round(med_ms, 3),
                        "run_min_ms": round(stats["min_ms"], 3),
                        "run_p95_ms": round(stats["p95_ms"], 3),
                        "run_iqr_ms": round(stats["iqr_ms"], 3),
                        "gflops": round(gflops, 2),
                        "gbps": round(gbps, 2),
                    }
                    entry["values"][be] = val
        finally:
            for p in pages:
                p.close()

    wrong_acc = 0
    rows: list[dict[str, Any]] = []
    axon_vs_fm: list[float] = []
    axon_vs_clang: list[float] = []
    for kname, _, _, is_int in kernel_specs:
        entry = per_kernel[kname]
        vals = list(entry["values"].values())
        ok = True
        if len(vals) >= 2:
            ref = vals[0]
            for v in vals[1:]:
                if is_int:
                    if int(v) != int(ref):
                        ok = False
                else:
                    if not math.isfinite(v) or abs(v - ref) > max(1e-5, abs(ref) * 1e-8):
                        ok = False
        if not ok:
            wrong_acc += 1
        clang_fm_ms = entry["backends"].get("clang-fast", {}).get("run_median_ms")
        clang_o3_ms = entry["backends"].get("clang", {}).get("run_median_ms")
        ref_ms = clang_fm_ms or clang_o3_ms
        for be, bdata in entry["backends"].items():
            if ref_ms and bdata["run_median_ms"] > 0:
                bdata["parity_vs_clang_pct"] = round((ref_ms / bdata["run_median_ms"]) * 100.0, 1)
            if be == "axon" and bdata["run_median_ms"] > 0:
                if clang_fm_ms:
                    axon_vs_fm.append((clang_fm_ms / bdata["run_median_ms"]) * 100.0)
                if clang_o3_ms:
                    axon_vs_clang.append((clang_o3_ms / bdata["run_median_ms"]) * 100.0)
        rows.append({"kernel": kname, "fp_exact": ok, "backends": entry["backends"]})

    gm_fm = _geomean(axon_vs_fm)
    gm_o3 = _geomean(axon_vs_clang)
    return {
        "track": "cpu_x86_64_avx2",
        "runs": runs,
        "interleaved": True,
        "vec_n": vec_n,
        "mm_n": mm_n,
        "geomean_vs_clang_fm_pct": round(gm_fm, 1) if gm_fm is not None else None,
        "geomean_vs_clang_o3_pct": round(gm_o3, 1) if gm_o3 is not None else None,
        "wrong_acc": wrong_acc,
        "kernels": rows,
    }


def run_polyglot_parity_track(axon_bin: str, runs: int) -> dict[str, Any]:
    """Track 1C: Verify bit-exact parity and speed parity across C, Python, and TypeScript frontends."""
    wrong_acc = 0
    rows: list[dict[str, Any]] = []

    with tempfile.TemporaryDirectory(prefix="metalbench_parity_") as td:
        # 1. Standalone ELF64 parity across .c, .py, .ts
        for kname, lang_srcs in PARITY_STANDALONE_KERNELS.items():
            compiled: dict[str, tuple[str, float, int, list[str]]] = {}
            for lang, src in lang_srcs.items():
                src_p = os.path.join(td, f"{kname}.{lang}")
                exe_p = os.path.join(td, f"{kname}_{lang}.bin")
                with open(src_p, "w", encoding="utf-8") as f:
                    f.write(src)
                t0 = time.perf_counter()
                res = subprocess.run([axon_bin, "zero-build", src_p, "-o", exe_p, "--print-i64"], capture_output=True, text=True, check=True)
                cmp_ms = (time.perf_counter() - t0) * 1000.0
                meta = json.loads(res.stdout)
                compiled[lang] = (exe_p, cmp_ms, os.path.getsize(exe_p), meta.get("external_tools_invoked", []))

            calls = {
                lang: (lambda ep=exe_p: subprocess.run([ep], capture_output=True, text=True, check=True).stdout.strip())
                for lang, (exe_p, _, _, _) in compiled.items()
            }
            bench = _interleaved_bench(calls, runs=runs)
            outs = {lang: val for lang, (_, val) in bench.items()}
            ext_clean = all(len(compiled[lang][3]) == 0 for lang in compiled)
            ok = len(set(outs.values())) == 1 and ext_clean
            if not ok:
                wrong_acc += 1
            langs_out: dict[str, Any] = {}
            c_med = bench["c"][0]["median_ms"]
            for lang, (stats, val) in bench.items():
                _, cmp_ms, bsz, ext_tools = compiled[lang]
                langs_out[lang] = {
                    "compile_ms": round(cmp_ms, 3),
                    "binary_bytes": bsz,
                    "run_median_ms": round(stats["median_ms"], 3),
                    "parity_vs_c_pct": round((c_med / stats["median_ms"]) * 100.0, 1) if stats["median_ms"] > 0 else 0.0,
                    "output": val,
                    "external_tools_invoked": ext_tools,
                }
            rows.append({"kernel": kname, "mode": "zero-build", "bit_exact": ok, "languages": langs_out})

        # 2. In-process SIMD JIT parity (`dot_f64_1m`) across .c, .py, .ts
        vec_n = 1_000_000
        a_arr = _make_tiled_array("d", [(i % 97) * 0.0125 - 0.5 for i in range(4096)], vec_n)
        b_arr = _make_tiled_array("d", [(i % 89) * 0.015 + 0.25 for i in range(4096)], vec_n)
        a_buf = (ctypes.c_double * vec_n).from_buffer(a_arr)
        b_buf = (ctypes.c_double * vec_n).from_buffer(b_arr)
        dot_ty = ctypes.CFUNCTYPE(ctypes.c_double, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.c_int64)

        pages: list[_ExecCodePage] = []
        simd_meta: dict[str, dict[str, Any]] = {}
        simd_calls: dict[str, Any] = {}
        try:
            for lang, src in PARITY_SIMD_DOT.items():
                src_p = os.path.join(td, f"parity_dot.{lang}")
                with open(src_p, "w", encoding="utf-8") as f:
                    f.write(src)
                t0 = time.perf_counter()
                res = subprocess.run([axon_bin, "zero-jit-dump", src_p], capture_output=True, text=True, check=True)
                cmp_ms = (time.perf_counter() - t0) * 1000.0
                dump = json.loads(res.stdout)
                page = _ExecCodePage(bytes.fromhex(dump["code_hex"]))
                pages.append(page)
                fn = dot_ty(page.addr + int(dump["symbols"]["dot_f64"]))
                simd_calls[lang] = lambda f=fn: float(f(a_buf, b_buf, vec_n))
                simd_meta[lang] = {
                    "compile_ms": round(cmp_ms, 3),
                    "code_bytes": dump.get("code_bytes"),
                    "external_tools_invoked": dump.get("external_tools_invoked", []),
                }
            bench = _interleaved_bench(simd_calls, runs=runs)
            vals = [val for _, val in bench.values()]
            ext_clean = all(len(m["external_tools_invoked"]) == 0 for m in simd_meta.values())
            ok = ext_clean and all(math.isfinite(v) and abs(v - vals[0]) <= max(1e-6, abs(vals[0]) * 1e-9) for v in vals[1:])
            if not ok:
                wrong_acc += 1
            c_med = bench["c"][0]["median_ms"]
            langs_out = {}
            for lang, (stats, val) in bench.items():
                langs_out[lang] = {
                    **simd_meta[lang],
                    "run_median_ms": round(stats["median_ms"], 3),
                    "parity_vs_c_pct": round((c_med / stats["median_ms"]) * 100.0, 1) if stats["median_ms"] > 0 else 0.0,
                    "output": round(val, 6),
                }
            rows.append({"kernel": "parity-dot-f64-1m", "mode": "zero-jit-dump", "bit_exact": ok, "languages": langs_out})
        finally:
            for p in pages:
                p.close()

    return {
        "track": "polyglot_parity",
        "runs": runs,
        "languages": ["c", "py", "ts"],
        "wrong_acc": wrong_acc,
        "kernels": rows,
    }


def run_evo_kfd_live_track(axon_bin: str, evo_ssh: str | None) -> dict[str, Any]:
    """Run zero-ROCm live `/dev/kfd` latency + bandwidth sweep locally or on Evo via SSH."""
    sweep_ns = [4096, 262144, 2097152]
    remote_bin = "/tmp/axon-polyglot-metalbench"

    if evo_ssh:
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
        subprocess.run(
            ["ssh", "-o", "ConnectTimeout=5", "-o", "BatchMode=yes", evo_ssh, f"chmod +x {remote_bin}"],
            capture_output=True,
            text=True,
            check=False,
        )
    elif not os.path.exists("/dev/kfd"):
        return {
            "track": "gpu_gfx1151_live",
            "target": "local",
            "available": False,
            "reason": "/dev/kfd not present on this host (pass --evo-ssh evo to run remotely)",
            "wrong_acc": 0,
        }

    sweep_rows: list[dict[str, Any]] = []
    primary: dict[str, Any] | None = None
    total_wrong = 0
    for n_val in sweep_ns:
        if evo_ssh:
            cmd = [
                "ssh",
                "-o",
                "ConnectTimeout=5",
                "-o",
                "BatchMode=yes",
                evo_ssh,
                f"{remote_bin} kfd-bench --n {n_val} --iters 10 --timeout-ms 1000",
            ]
        else:
            cmd = [axon_bin, "kfd-bench", "--n", str(n_val), "--iters", "10", "--timeout-ms", "1000"]
        res = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if res.returncode != 0:
            if primary is None:
                return {
                    "track": "gpu_gfx1151_live",
                    "target": evo_ssh or "local",
                    "available": True,
                    "error": (res.stderr or res.stdout or "kfd-bench failed").strip(),
                    "wrong_acc": 0,
                }
            sweep_rows.append({"n": n_val, "error": (res.stderr or res.stdout or "failed").strip()})
            continue
        data = json.loads(res.stdout)
        warm_us = data.get("warm_median_us") or 0
        # daxpy reads x (8B), reads y (8B), writes y (8B) = 24B/element
        gbps = ((24.0 * n_val) / (warm_us / 1e6)) / 1e9 if warm_us and warm_us > 0 else 0.0
        total_wrong += int(data.get("wrong_acc", 0))
        sweep_rows.append(
            {
                "n": n_val,
                "cold_dispatch_us": data.get("cold_dispatch_us"),
                "warm_median_us": warm_us,
                "gbps": round(gbps, 2),
                "wrong_acc": int(data.get("wrong_acc", 0)),
            }
        )
        if primary is None:
            primary = data

    assert primary is not None
    primary["track"] = "gpu_gfx1151_live"
    primary["target"] = evo_ssh or "local"
    primary["available"] = True
    primary["sweep"] = sweep_rows
    primary["wrong_acc"] = total_wrong
    return primary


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
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_s, check=False)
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


def run_cpu_track(
    axon_bin: str,
    runs: int,
    kernels: list[str] | None,
    backends: list[str],
) -> dict[str, Any]:
    selected = kernels if kernels else list(CPU_KERNELS.keys())
    rows: list[dict[str, Any]] = []
    wrong_acc = 0
    axon_vs_clang: list[float] = []
    axon_vs_gcc: list[float] = []

    with tempfile.TemporaryDirectory(prefix="metalbench_cpu_") as td:
        for kname in selected:
            spec = CPU_KERNELS[kname]
            axon_c = os.path.join(td, f"{kname}_axon.c")
            host_c = os.path.join(td, f"{kname}_host.c")
            with open(axon_c, "w", encoding="utf-8") as f:
                f.write(spec["c_src"])
            with open(host_c, "w", encoding="utf-8") as f:
                f.write(wrap_c_for_host_cc(spec["c_src"], spec["noinline_fn"]))

            compiled_meta: dict[str, dict[str, Any]] = {}
            exec_calls: dict[str, Any] = {}

            for be in backends:
                exe = os.path.join(td, f"{kname}_{be}")
                if be == "axon":
                    cmp_cmd = [axon_bin, "zero-build", axon_c, "-o", exe, "--print-i64"]
                elif be == "clang":
                    if not shutil.which("clang"):
                        continue
                    fp_flags = ["-ffp-contract=off"] if spec.get("fp_strict") else []
                    cmp_cmd = ["clang", "-O3", "-march=native", *fp_flags, host_c, "-o", exe]
                elif be == "gcc":
                    if not shutil.which("gcc"):
                        continue
                    fp_flags = ["-ffp-contract=off"] if spec.get("fp_strict") else []
                    cmp_cmd = ["gcc", "-O3", "-march=native", *fp_flags, host_c, "-o", exe]
                else:
                    continue

                t0 = time.perf_counter()
                cmp_res = subprocess.run(cmp_cmd, capture_output=True, text=True, check=True)
                cmp_ms = (time.perf_counter() - t0) * 1000.0
                meta: dict[str, Any] = {
                    "compile_ms": round(cmp_ms, 3),
                    "binary_bytes": os.path.getsize(exe),
                }
                if be == "axon":
                    try:
                        receipt = json.loads(cmp_res.stdout)
                        meta["internal_compile_us"] = receipt.get("compile_us")
                        meta["internal_link_us"] = receipt.get("link_us")
                        meta["external_tools_invoked"] = receipt.get("external_tools_invoked", [])
                    except json.JSONDecodeError:
                        pass
                compiled_meta[be] = meta
                exec_calls[be] = lambda e=exe: subprocess.run([e], capture_output=True, text=True, check=True).stdout.strip()

            bench = _interleaved_bench(exec_calls, runs=runs)
            results: dict[str, Any] = {}
            outputs: dict[str, str] = {}
            for be, (stats, stdout_val) in bench.items():
                outputs[be] = stdout_val
                meta = compiled_meta[be]
                results[be] = {
                    **meta,
                    "run_median_ms": round(stats["median_ms"], 3),
                    "run_min_ms": round(stats["min_ms"], 3),
                    "run_p95_ms": round(stats["p95_ms"], 3),
                    "run_iqr_ms": round(stats["iqr_ms"], 3),
                    "cold_total_ms": round(meta["compile_ms"] + stats["median_ms"], 3),
                    "output": stdout_val,
                }

            unique_outs = set(outputs.values())
            kernel_ok = len(unique_outs) <= 1
            if not kernel_ok:
                wrong_acc += 1

            clang_ms = results.get("clang", {}).get("run_median_ms")
            gcc_ms = results.get("gcc", {}).get("run_median_ms")
            for be, entry in results.items():
                if clang_ms and entry["run_median_ms"] > 0:
                    entry["parity_vs_clang_pct"] = round((clang_ms / entry["run_median_ms"]) * 100.0, 1)
                if be == "axon" and entry["run_median_ms"] > 0:
                    if clang_ms:
                        axon_vs_clang.append((clang_ms / entry["run_median_ms"]) * 100.0)
                    if gcc_ms:
                        axon_vs_gcc.append((gcc_ms / entry["run_median_ms"]) * 100.0)

            rows.append(
                {
                    "kernel": kname,
                    "focus": spec["focus"],
                    "bit_exact": kernel_ok,
                    "backends": results,
                }
            )

    gm_c = _geomean(axon_vs_clang)
    gm_g = _geomean(axon_vs_gcc)
    return {
        "track": "cpu_x86_64",
        "runs": runs,
        "interleaved": True,
        "geomean_vs_clang_pct": round(gm_c, 1) if gm_c is not None else None,
        "geomean_vs_gcc_pct": round(gm_g, 1) if gm_g is not None else None,
        "wrong_acc": wrong_acc,
        "kernels": rows,
    }


def run_gfx1151_track(axon_bin: str) -> dict[str, Any]:
    """Zero-ROCm AMD RDNA 3.5 (gfx1151) scalar + BF16 GEMV/WMMA codegen & static ISA audit."""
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
            dres = subprocess.run([objdump, "-d", "--mcpu=gfx1151", hsaco], capture_output=True, text=True, check=False)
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

        # Matrix-core kernels (`qwen4_bf16_gemv` & `qwen4_bf16_wmma`) via zero-rdna35-matrix
        matrix_dir = os.path.join(td, "matrix")
        t_mat = time.perf_counter()
        mres = subprocess.run(
            [axon_bin, "zero-rdna35-matrix", "--out-dir", matrix_dir],
            capture_output=True,
            text=True,
            check=False,
        )
        mat_ms = (time.perf_counter() - t_mat) * 1000.0
        matrix_kernels: list[dict[str, Any]] = []
        wrong_acc = 0
        if mres.returncode == 0:
            for mentry in json.loads(mres.stdout):
                kname = mentry.get("name", "unknown")
                m_hsaco = os.path.join(matrix_dir, f"{kname}.hsaco")
                m_audit: dict[str, Any] = {"available": False}
                if objdump and os.path.exists(m_hsaco):
                    md = subprocess.run([objdump, "-d", "--mcpu=gfx1151", m_hsaco], capture_output=True, text=True, check=False)
                    if md.returncode == 0:
                        mtxt = md.stdout
                        m_audit = {
                            "available": True,
                            "v_dot2_bf16_count": len(re.findall(r"\bv_dot2_f32_bf16\b", mtxt)),
                            "v_wmma_bf16_count": len(re.findall(r"\bv_wmma_f32_16x16x16_bf16\b", mtxt)),
                            "has_s_endpgm": "s_endpgm" in mtxt,
                        }
                        if not m_audit["has_s_endpgm"]:
                            wrong_acc += 1
                if mentry.get("external_tools_invoked"):
                    wrong_acc += 1
                matrix_kernels.append(
                    {
                        "name": kname,
                        "compile_us": mentry.get("compile_us"),
                        "hsaco_bytes": mentry.get("hsaco_bytes"),
                        "kfd_bytes": mentry.get("kfd_bytes"),
                        "instruction_words": mentry.get("instruction_words"),
                        "vgpr_count": mentry.get("vgpr_count"),
                        "sgpr_count": mentry.get("sgpr_count"),
                        "external_tools_invoked": mentry.get("external_tools_invoked", []),
                        "disasm_audit": m_audit,
                    }
                )
        else:
            wrong_acc += 1

        kfd_probe_summary: dict[str, Any] = {"dev_kfd_present": os.path.exists("/dev/kfd")}
        if kfd_probe_summary["dev_kfd_present"]:
            pres = subprocess.run([axon_bin, "kfd-probe"], capture_output=True, text=True, check=False)
            if pres.returncode == 0:
                try:
                    kfd_probe_summary["probe"] = json.loads(pres.stdout)
                except json.JSONDecodeError:
                    pass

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
            "matrix_compile_ms": round(mat_ms, 3),
            "matrix_kernels": matrix_kernels,
            "kfd_probe": kfd_probe_summary,
            "wrong_acc": wrong_acc,
        }


def run_sm120_track(axon_bin: str, sm: str = "sm_120") -> dict[str, Any]:
    """Zero-LLVM NVIDIA Blackwell PTX 8.7 codegen + pure-CPU ptxas verification (zero GPU load)."""
    ptxas = find_tool(["ptxas"], ["/usr/local/cuda/bin/ptxas"])
    kernel_rows: list[dict[str, Any]] = []
    wrong_acc = 0

    with tempfile.TemporaryDirectory(prefix="metalbench_sm120_") as td:
        for kname, ksrc in GPU_SM120_KERNELS.items():
            src_py = os.path.join(td, f"{kname}.py")
            out_ptx = os.path.join(td, f"{kname}.ptx")
            out_cubin = os.path.join(td, f"{kname}.cubin")
            with open(src_py, "w", encoding="utf-8") as f:
                f.write(ksrc)

            t0 = time.perf_counter()
            res = subprocess.run([axon_bin, "zero-ptx", src_py, "--sm", sm, "-o", out_ptx], capture_output=True, text=True, check=True)
            cmp_ms = (time.perf_counter() - t0) * 1000.0
            meta = json.loads(res.stdout)
            ptx_bytes = os.path.getsize(out_ptx)

            ptxas_audit: dict[str, Any] = {"available": False}
            if ptxas:
                t1 = time.perf_counter()
                pres = subprocess.run([ptxas, "-v", f"--gpu-name={sm}", out_ptx, "-o", out_cubin], capture_output=True, text=True, check=False)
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
                if not ptxas_audit["valid"]:
                    wrong_acc += 1
            if meta.get("external_tools_invoked"):
                wrong_acc += 1

            kernel_rows.append(
                {
                    "kernel": kname,
                    "compile_ms": round(cmp_ms, 3),
                    "ptx_bytes": ptx_bytes,
                    "kernels_emitted": meta.get("kernels", []),
                    "external_tools_invoked": meta.get("external_tools_invoked", []),
                    "ptxas_audit": ptxas_audit,
                }
            )

    primary = kernel_rows[0]
    return {
        "track": "gpu_sm120",
        "mode": "pure_cpu_ptx_codegen_and_ptxas_verify",
        "gpu1_untouched": True,
        "kernel": primary["kernel"],
        "target_sm": sm,
        "compile_ms": primary["compile_ms"],
        "ptx_bytes": primary["ptx_bytes"],
        "kernels_emitted": primary["kernels_emitted"],
        "external_tools_invoked": primary["external_tools_invoked"],
        "ptxas_audit": primary["ptxas_audit"],
        "kernels": kernel_rows,
        "wrong_acc": wrong_acc,
    }


def compare_receipts(current: dict[str, Any], baseline: dict[str, Any]) -> list[str]:
    """Compare Axon median runtime per kernel against a saved baseline receipt."""
    lines: list[str] = []
    for tname in ("cpu_x86_64", "cpu_x86_64_avx2"):
        ct = current.get("tracks", {}).get(tname)
        bt = baseline.get("tracks", {}).get(tname)
        if not ct or not bt:
            continue
        bmap = {r["kernel"]: r["backends"].get("axon", {}).get("run_median_ms") for r in bt.get("kernels", [])}
        for row in ct.get("kernels", []):
            k = row["kernel"]
            cur_ms = row["backends"].get("axon", {}).get("run_median_ms")
            base_ms = bmap.get(k)
            if cur_ms and base_ms and cur_ms > 0 and base_ms > 0:
                delta_pct = ((base_ms - cur_ms) / base_ms) * 100.0
                sign = "+" if delta_pct >= 0 else ""
                lines.append(f"  [{tname}] {k:<18}: {base_ms:.3f}ms -> {cur_ms:.3f}ms ({sign}{delta_pct:.1f}%)")
    return lines


def run_dreamer_metal_track() -> dict[str, Any]:
    """Dreamer #1 metal track: plan pipeline + sweep kernel params."""
    out: dict[str, Any] = {
        "track": "dreamer_metal",
        "ok": False,
        "wrong_acc": 0,
        "model_status": "UNINITIALIZED",
        "plan_latency_ms": 0,
        "sweep_latency_ms": 0,
        "top_pipeline": None,
        "top_kernel_config": None,
        "sweep_combos": 0,
    }
    try:
        import importlib.util as _ilu
        from pathlib import Path
        dreamer_path = (
            Path(__file__).resolve().parents[2]
            / "tools" / "forge_inkling_eval" / "axon_coding_metal_dreamer.py"
        )
        if not dreamer_path.is_file():
            return out
        spec = _ilu.spec_from_file_location("axon_coding_metal_dreamer", dreamer_path)
        if spec is None or spec.loader is None:
            return out
        mod = _ilu.module_from_spec(spec)
        spec.loader.exec_module(mod)

        plan = mod.dream_plan_compiler_pipeline(domain="axon_metal_avx512", horizon=3)
        out["model_status"] = plan.get("model_status", "UNKNOWN")
        out["plan_latency_ms"] = plan.get("latency_ms", 0)
        pipelines = plan.get("top_pipelines", [])
        out["top_pipeline"] = pipelines[0] if pipelines else None

        sweep = mod.dream_sweep_metal_kernel_params()
        out["sweep_latency_ms"] = sweep.get("latency_ms", 0)
        out["sweep_combos"] = sweep.get("total_combos", 144)
        top5 = sweep.get("top_5", [])
        out["top_kernel_config"] = top5[0] if top5 else None

        out["ok"] = bool(plan.get("ok", False) and sweep.get("ok", False))
    except Exception:
        pass
    return out


def print_scoreboard(receipt: dict[str, Any], compare_lines: list[str] | None = None) -> None:
    load1 = receipt.get("host_loadavg_1m")
    cpus = receipt.get("cpu_count")
    load_str = f" | load1m={load1:.2f}/{cpus}" if load1 is not None and cpus else ""
    print(f"=== MetalBench ({receipt['schema']}) | host={receipt['host']}{load_str} ===")
    if load1 is not None and cpus and load1 > cpus * 0.75:
        print(f"  [WARN] Host load ({load1:.2f}) is high relative to {cpus} CPUs; timing variance may be elevated.")
    tracks = receipt["tracks"]

    if "cpu_x86_64" in tracks:
        t = tracks["cpu_x86_64"]
        has_gcc = any("gcc" in row["backends"] for row in t["kernels"])
        print("\n[Track 1: cpu_x86_64 — Standalone Bare-Metal ELF64 vs Host Compilers (Interleaved A/B)]")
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
        if t.get("geomean_vs_clang_pct") is not None:
            gm_g = f" | geomean_vs_gcc={t['geomean_vs_gcc_pct']:.1f}%" if t.get("geomean_vs_gcc_pct") is not None else ""
            print(f"  Summary: geomean_vs_clang={t['geomean_vs_clang_pct']:.1f}%{gm_g}")

    if "cpu_x86_64_avx2" in tracks:
        t = tracks["cpu_x86_64_avx2"]
        print("\n[Track 1B: cpu_x86_64_avx2 — In-Process SIMD/Memory/Sort/Hash Kernels (Interleaved A/B)]")
        hdr = f"{'Kernel':<15} | {'Axon Run':>9} | {'Clang -O3':>9} | {'Clang FM':>9} | {'GCC -O3':>9} | {'vs FM':>7} | {'GFLOP/s':>7} | {'Match'}"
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
            print(f"{row['kernel']:<15} | {ax_run:>9} | {cl_run:>9} | {cf_run:>9} | {gc_run:>9} | {par:>7} | {gf:>7} | {ok}")
        if t.get("geomean_vs_clang_fm_pct") is not None:
            print(
                f"  Summary: geomean_vs_clang_fm={t['geomean_vs_clang_fm_pct']:.1f}% | "
                f"geomean_vs_clang_o3={t.get('geomean_vs_clang_o3_pct', 0):.1f}%"
            )

    if "polyglot_parity" in tracks:
        t = tracks["polyglot_parity"]
        print("\n[Track 1C: polyglot_parity — Zero-LLVM C vs Python vs TypeScript Frontend Parity]")
        hdr = f"{'Kernel':<19} | {'C Run':>9} | {'Py Run':>9} | {'TS Run':>9} | {'Py/C':>7} | {'TS/C':>7} | {'Match'}"
        print(hdr)
        print("-" * len(hdr))
        for row in t["kernels"]:
            lc = row["languages"].get("c", {})
            lp = row["languages"].get("py", {})
            lt = row["languages"].get("ts", {})
            ok = "OK" if row["bit_exact"] else "MISMATCH"
            print(
                f"{row['kernel']:<19} | {lc.get('run_median_ms', 0):>7.3f}ms | "
                f"{lp.get('run_median_ms', 0):>7.3f}ms | {lt.get('run_median_ms', 0):>7.3f}ms | "
                f"{lp.get('parity_vs_c_pct', 0):>6.1f}% | {lt.get('parity_vs_c_pct', 0):>6.1f}% | {ok}"
            )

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
        for mk in g.get("matrix_kernels", []):
            ma = mk.get("disasm_audit", {})
            print(
                f"  {mk['name']}: internal={mk.get('compile_us')}us | hsaco={mk.get('hsaco_bytes')}B | "
                f"kfd={mk.get('kfd_bytes')}B | words={mk.get('instruction_words')} | "
                f"vgpr={mk.get('vgpr_count')} sgpr={mk.get('sgpr_count')} | "
                f"dot2_bf16={ma.get('v_dot2_bf16_count', '-')} wmma_bf16={ma.get('v_wmma_bf16_count', '-')} "
                f"endpgm={ma.get('has_s_endpgm', '-')}"
            )

    if "gpu_gfx1151_live" in tracks:
        lv = tracks["gpu_gfx1151_live"]
        print(f"\n[Track 2B: gpu_gfx1151_live — Evo Zero-ROCm /dev/kfd Timing & Bandwidth Sweep (target={lv.get('target')})]")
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
            for sw in lv.get("sweep", []):
                if "error" in sw:
                    print(f"  AQL dispatch (N={sw['n']}): error={sw['error']}")
                else:
                    print(
                        f"  AQL dispatch (N={sw['n']:>7}): cold={sw['cold_dispatch_us']}us | "
                        f"warm_med={sw['warm_median_us']}us | bw={sw['gbps']:.2f} GB/s | wrong_acc={sw['wrong_acc']}"
                    )

    if "gpu_sm120" in tracks:
        s = tracks["gpu_sm120"]
        print("\n[Track 3: gpu_sm120 — Zero-LLVM NVIDIA Blackwell PTX 8.7 Static Verify (GPU1 Untouched)]")
        for kr in s.get("kernels", [s]):
            pa = kr.get("ptxas_audit", {})
            print(
                f"  {kr['kernel']} ({s['target_sm']}): compile={kr['compile_ms']:.2f}ms | "
                f"ptx={kr['ptx_bytes']}B | ext_tools={kr.get('external_tools_invoked')}"
            )
            if pa.get("available"):
                print(
                    f"    ptxas -v ({pa['sm']}): valid={pa['valid']} | ptxas={pa['ptxas_ms']:.2f}ms | "
                    f"regs={pa['registers']} | spill_bytes={pa['spill_store_bytes']} | cubin={pa['cubin_bytes']}B"
                )

    if compare_lines:
        print("\n[Comparison vs Baseline Receipt (+ = faster)]")
        for ln in compare_lines:
            print(ln)

    avail = [k for k, v in receipt["competitor_probe"].items() if v["available"]]
    missing = [k for k, v in receipt["competitor_probe"].items() if not v["available"]]
    print(f"\n[Competitor Probe] available={avail} | not_installed={missing}")
    print(f"[Gate] total_wrong_acc={receipt['total_wrong_acc']} ({'PASS' if receipt['total_wrong_acc'] == 0 else 'FAIL'})")


def main() -> int:
    ap = argparse.ArgumentParser(description="MetalBench cross-silicon bare-metal benchmark suite")
    ap.add_argument(
        "--track",
        default="all",
        choices=["all", "cpu_x86_64", "cpu_x86_64_avx2", "polyglot_parity", "gpu_gfx1151", "gpu_gfx1151_live", "gpu_sm120", "dreamer_metal"],
        help="Benchmark track to execute",
    )
    ap.add_argument("--axon-bin", default=None, help="Path to axon-polyglot binary")
    ap.add_argument("--runs", type=int, default=5, help="Timed executions per CPU kernel (median, >= 1)")
    ap.add_argument("--backends", default="axon,clang,gcc", help="Comma-separated CPU backends")
    ap.add_argument("--kernels", default=None, help="Comma-separated subset of Track 1 CPU kernels")
    ap.add_argument("--sm", default="sm_120", help="Target NVIDIA SM for gpu_sm120 track")
    ap.add_argument("--evo-ssh", default=None, help="Optional SSH host (e.g. `evo`) for live /dev/kfd timing")
    ap.add_argument("--pin-cpu", type=int, default=None, help="Optional Linux CPU core ID for sched_setaffinity pinning")
    ap.add_argument("--compare", default=None, help="Optional baseline receipt JSON path for delta comparison")
    ap.add_argument("--json", action="store_true", help="Print JSON receipt to stdout")
    ap.add_argument("--out-json", default=None, help="Write JSON receipt to file")
    args = ap.parse_args()

    if args.runs <= 0:
        print("--runs must be >= 1", file=sys.stderr)
        return 2

    if args.pin_cpu is not None and hasattr(os, "sched_setaffinity"):
        os.sched_setaffinity(0, {args.pin_cpu})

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
    if args.track in ("all", "polyglot_parity"):
        tracks["polyglot_parity"] = run_polyglot_parity_track(axon_bin, args.runs)
    if args.track in ("all", "gpu_gfx1151"):
        tracks["gpu_gfx1151"] = run_gfx1151_track(axon_bin)
    if args.track == "gpu_gfx1151_live" or (args.track == "all" and (args.evo_ssh or os.path.exists("/dev/kfd"))):
        tracks["gpu_gfx1151_live"] = run_evo_kfd_live_track(axon_bin, args.evo_ssh)
    if args.track in ("all", "gpu_sm120"):
        tracks["gpu_sm120"] = run_sm120_track(axon_bin, sm=args.sm)
    if args.track in ("all", "dreamer_metal"):
        tracks["dreamer_metal"] = run_dreamer_metal_track()

    load1, load5 = (os.getloadavg()[:2] if hasattr(os, "getloadavg") else (None, None))
    total_wrong_acc = sum(int(t.get("wrong_acc", 0)) for t in tracks.values())
    receipt = {
        "schema": SCHEMA_VERSION,
        "ts_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "host": platform.node(),
        "arch": platform.machine(),
        "cpu_count": os.cpu_count(),
        "host_loadavg_1m": round(load1, 2) if load1 is not None else None,
        "host_loadavg_5m": round(load5, 2) if load5 is not None else None,
        "pinned_cpu": args.pin_cpu,
        "axon_bin": axon_bin,
        "tracks": tracks,
        "competitor_probe": probe_competitors(axon_bin),
        "total_wrong_acc": total_wrong_acc,
    }

    compare_lines: list[str] | None = None
    if args.compare:
        with open(args.compare, encoding="utf-8") as f:
            baseline = json.load(f)
        compare_lines = compare_receipts(receipt, baseline)
        receipt["comparison"] = compare_lines

    if args.out_json:
        with open(args.out_json, "w", encoding="utf-8") as f:
            json.dump(receipt, f, indent=2)

    if args.json:
        print(json.dumps(receipt, indent=2))
    else:
        print_scoreboard(receipt, compare_lines=compare_lines)

    return 0 if total_wrong_acc == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
