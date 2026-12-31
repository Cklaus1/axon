#!/usr/bin/env python3
"""CPU-only profiler: Axon vs C/Clang — LLVM-IR safety overhead, ASM SIMD usage, and wall-clock.

Zero shell=True, zero eval/exec. Pure stdlib (subprocess, re, json, time, tempfile,
argparse, pathlib, shutil).
"""
import argparse
import json
import os
import re
import shutil
import subprocess
import tempfile
import time
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""

# --- LLVM IR analysis -------------------------------------------------------
IR_VEC_RE = re.compile(r"<\d+\s+x\s+(?:i64|i32|double|float)>")


def analyze_llvm_ir(ir_text: str) -> dict:
    """Count the 4 exact Axon slowdown culprits in generated LLVM IR."""
    overflow = (
        ir_text.count("llvm.sadd.with.overflow")
        + ir_text.count("llvm.ssub.with.overflow")
        + ir_text.count("llvm.smul.with.overflow")
    )
    bounds = ir_text.count("__axon_bounds_panic")
    runtime = ir_text.count("@__axon_")
    assume = ir_text.count("@llvm.assume")
    vector = len(IR_VEC_RE.findall(ir_text))
    return {
        "overflow_checks": overflow,
        "bounds_checks": bounds,
        "runtime_calls": runtime,
        "assume_hints": assume,
        "vector_ops": vector,
    }


# --- objdump ASM analysis ---------------------------------------------------
ASM_SSE_SCALAR_RE = re.compile(r"\b(?:addsd|mulsd|subsd)\b")


ZMM_RE = re.compile(r"\b%?zmm\d+\b")
YMM_RE = re.compile(r"\b%?ymm\d+\b")


def analyze_objdump_asm(asm_text: str) -> dict:
    """Count SIMD/FMA/scalar-SSE instruction usage in disassembled binary."""
    return {
        "avx512_zmm_ops": len(ZMM_RE.findall(asm_text)),
        "avx2_ymm_ops": len(YMM_RE.findall(asm_text)),
        "fma_ops": asm_text.count("vfmadd"),
        "scalar_sse_ops": len(ASM_SSE_SCALAR_RE.findall(asm_text)),
    }


# --- Benchmark program (identical in Axon & C) ------------------------------
_BENCH_B = 1_103_515_245
_BENCH_C = 7_654_321
_BENCH_ITERS = 20_000_000


def _axon_bench_src() -> str:
    return (
        "fn main() {\n"
        "  let s = 1\n"
        "  let a = 0\n"
        "  let i = 0\n"
        f"  while i < {_BENCH_ITERS} {{\n"
        f"    s = (s * {_BENCH_B} + {_BENCH_C}) % 2147483647\n"
        "    a = s ^ a\n"
        "    i = i + 1\n"
        "  }\n"
        "  println(to_str(a))\n"
        "}\n"
    )


def _c_bench_src() -> str:
    return (
        "#include <stdio.h>\n"
        "#include <stdint.h>\n"
        f"int main(void){{int64_t s=1,a=0;for(int64_t i=0;i<{_BENCH_ITERS};i++)"
        f"{{s=(s*{_BENCH_B}+{_BENCH_C})%2147483647LL;a^=s;}}printf(\"%lld\\n\",(long long)a);return 0;}}\n"
    )


def _run_bench_median(binary: Path, runs: int = 3) -> float:
    times = []
    for _ in range(runs):
        t0 = time.perf_counter()
        subprocess.run([str(binary)], check=False, capture_output=True, text=True)
        times.append((time.perf_counter() - t0) * 1000.0)
    times.sort()
    return times[len(times) // 2]


def benchmark_axon_vs_c(work_dir: Path, *, axon_bin: Path = Path("/usr/local/bin/axon"), target_cpu: str = "native") -> dict:
    ax_src = work_dir / "bench.ax"
    c_src = work_dir / "bench.c"
    ax_src.write_text(_axon_bench_src())
    c_src.write_text(_c_bench_src())

    env = {k: v for k, v in os.environ.items() if k != "AXON_TARGET_CPU"}
    if target_cpu:
        env["AXON_TARGET_CPU"] = target_cpu

    ax_bin = work_dir / "bench_ax"
    ax_ok = False
    ax_stderr = ""
    ir_stats: dict = {}
    if axon_bin.exists():
        # Emit LLVM IR if supported (best-effort, fail-safe)
        ir_out = work_dir / "bench.ll"
        try:
            subprocess.run(
                [str(axon_bin), "build", "--release", "--opt-level", "3", "--emit-llvm",
                 "-o", str(ir_out), str(ax_src)],
                check=False, capture_output=True, env=env, text=True,
            )
            if ir_out.exists():
                ir_stats = analyze_llvm_ir(ir_out.read_text())
        except Exception:
            pass
        try:
            r = subprocess.run(
                [str(axon_bin), "build", "--release", "--opt-level", "3",
                 "-o", str(ax_bin), str(ax_src)],
                check=False, capture_output=True, env=env, text=True,
            )
            ax_ok = ax_bin.exists()
            if not ax_ok:
                ax_stderr = (r.stderr or r.stdout or "")[-2000:]
        except Exception as e:
            ax_stderr = str(e)

    c_bin = work_dir / "bench_c"
    c_ok = False
    c_stderr = ""
    cc = "clang" if shutil.which("clang") else ("gcc" if shutil.which("gcc") else None)
    if cc:
        r = subprocess.run(
            [cc, "-O3", "-march=native", "-o", str(c_bin), str(c_src)],
            check=False, capture_output=True, text=True,
        )
        c_ok = c_bin.exists()
        if not c_ok:
            c_stderr = (r.stderr or r.stdout or "")[-2000:]

    if not (ax_ok and c_ok):
        return {"ok": False, "wrong_acc": 0, "axon_ok": ax_ok, "c_ok": c_ok,
                "axon_stderr": ax_stderr, "c_stderr": c_stderr}

    ra = subprocess.run([str(ax_bin)], check=False, capture_output=True, text=True)
    rc = subprocess.run([str(c_bin)], check=False, capture_output=True, text=True)
    wrong_acc = 1 if ra.stdout.strip() != rc.stdout.strip() else 0

    axon_ms = _run_bench_median(ax_bin)
    c_ms = _run_bench_median(c_bin)
    ratio = round(axon_ms / c_ms, 4) if c_ms > 0 else 0.0

    def _asm(binary: Path) -> dict:
        try:
            d = subprocess.run(["objdump", "-d", str(binary)], check=False, capture_output=True, text=True)
            return analyze_objdump_asm(d.stdout or "")
        except Exception:
            return {"avx512_zmm_ops": 0, "avx2_ymm_ops": 0, "fma_ops": 0, "scalar_sse_ops": 0}

    return {
        "ok": True, "wrong_acc": wrong_acc,
        "axon_ms": round(axon_ms, 3), "c_ms": round(c_ms, 3), "ratio_axon_to_c": ratio,
        "axon_ir_stats": ir_stats,
        "axon_asm_stats": _asm(ax_bin),
        "c_asm_stats": _asm(c_bin),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Axon vs C/Clang profiler (LLVM IR, ASM SIMD, wall-clock)")
    grp = ap.add_mutually_exclusive_group(required=True)
    grp.add_argument("--self-test", action="store_true", help="Hermetic unit test")
    grp.add_argument("--run-live", action="store_true", help="Run benchmark and emit report")
    args = ap.parse_args()

    if args.self_test:
        with tempfile.TemporaryDirectory(prefix="axpd_") as tmp:
            ir = ("@__axon_bounds_panic = dso_local void()\n"
                  "  %c = call { i64, i1 } @llvm.sadd.with.overflow.i64(i64 %a, i64 %b)\n"
                  "  call void @llvm.assume(i1 true)\n"
                  "  %vec = insertelement <4 x i32> undef, i32 %x, i32 0\n")
            ir_stats = analyze_llvm_ir(ir)
            assert ir_stats["bounds_checks"] == 1
            assert ir_stats["overflow_checks"] == 1
            assert ir_stats["assume_hints"] == 1
            assert ir_stats["vector_ops"] == 1
            asm = ("  vfmadd231sd %zmm1, %zmm2, %zmm0\n"
                   "  vpaddd %ymm3, %ymm4, %ymm5\n"
                   "  addsd %xmm1, %xmm0\n")
            asm_stats = analyze_objdump_asm(asm)
            assert asm_stats["fma_ops"] == 1
            assert asm_stats["avx512_zmm_ops"] == 3, asm_stats
            assert asm_stats["avx2_ymm_ops"] == 3, asm_stats
            assert asm_stats["scalar_sse_ops"] == 1
            res = benchmark_axon_vs_c(Path(tmp))
            assert res.get("wrong_acc") == 0, res
            if Path("/usr/local/bin/axon").exists() and (shutil.which("clang") or shutil.which("gcc")):
                assert res.get("ok"), f"benchmark build failed: {res}"
            print(json.dumps({"ok": True, "ir": ir_stats, "asm": asm_stats, "bench_ok": res.get("ok", False)}))
            return 0

    with tempfile.TemporaryDirectory(prefix="axpd_live_") as tmp:
        res = benchmark_axon_vs_c(Path(tmp))
        report = Path("/var/lib/axon-forge/telemetry/AXON_PERF_DIFF_REPORT.json")
        report.parent.mkdir(parents=True, exist_ok=True)
        report.write_text(json.dumps(res, indent=2) + "\n")
        print(json.dumps(res))
        return 0


if __name__ == "__main__":
    raise SystemExit(main())