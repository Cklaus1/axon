#!/usr/bin/env python3
"""3-way differential compiler fuzzer (pure stdlib, CPU-only)."""
import json, os, random, shutil, subprocess, sys, tempfile, time
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""


def _run(cmd: list[str]) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, capture_output=True, text=True, check=False)


def generate_ax_case(seed: int) -> str:
    rng = random.Random(seed)
    n = rng.randint(1, 12)
    c = rng.randint(0, 40)
    arr_size = n * 2
    lines: list[str] = []
    lines.append("fn main() -> i64 {")
    lines.append(f"  let n: i64 = {n};")
    lines.append(f"  let c: i64 = {c};")
    lines.append("  let acc: i64 = 0;")
    lines.append(f"  let arr: [i64; {arr_size}] = arr_repeat(0, {arr_size});")
    lines.append("  let i: i64 = 0;")
    lines.append("  while i < n {")
    lines.append(f"    let idx: i64 = (i * 2) % {arr_size};")
    lines.append("    arr[idx] = acc + i;")
    cond = rng.choice([f"acc > c", f"acc < c", f"i == c"])
    lines.append(f"    if {cond} {{ acc = acc + 1; }} else {{ acc = acc + 2; }}")
    lines.append("    i = i + 1;")
    lines.append("  }")
    lines.append("  println(to_str(acc));")
    lines.append("  return acc;")
    lines.append("}")
    return "\n".join(lines) + "\n"


def generate_py_ptx_case(seed: int) -> str:
    rng = random.Random(seed)
    scale = rng.choice([4, 8])
    c = round(rng.uniform(-5.0, 5.0), 6)
    return (
        f"def fuzzed_kernel(a: list[float], b: list[float], out: list[float], n: int) -> None:\n"
        f"    c: float = {c}\n"
        f"    for i in range(n):\n"
        f"        idx: int = i * {scale}\n"
        f"        out[i] = a[i] * b[i] + c\n"
    )


def run_3way_fuzz(
    work_dir: Path,
    *,
    num_cases: int = 4,
    seed: int = 42,
    axon_bin: Path = Path("/usr/local/bin/axon"),
    polyglot_bin: Path = Path("/usr/local/bin/axon-polyglot"),
) -> dict:
    wrong_acc = 0
    passed = 0
    ptx_ok = 0
    t0 = time.monotonic()
    for k in range(num_cases):
        ax_src = generate_ax_case(seed + k)
        ax_path = work_dir / f"case_{k}.ax"
        ax_path.write_text(ax_src)
        interp_r = _run([str(axon_bin), "run", str(ax_path)])
        bin_path = work_dir / f"case_{k}.exe"
        build_r = _run([str(axon_bin), "build", "--release", "-o", str(bin_path), str(ax_path)])
        if build_r.returncode != 0 or not bin_path.exists() or bin_path.stat().st_size == 0:
            wrong_acc += 1
            continue
        native_r = _run([str(bin_path)])
        if interp_r.stdout.strip() == native_r.stdout.strip():
            passed += 1
        else:
            wrong_acc += 1

        py_src = generate_py_ptx_case(seed + k)
        py_path = work_dir / f"case_{k}.py"
        py_path.write_text(py_src)
        ptx_path = work_dir / f"case_{k}.ptx"
        compile_r = _run([str(polyglot_bin), "zero-ptx", "--sm", "sm_120", str(py_path), "-o", str(ptx_path)])
        if compile_r.returncode != 0 or not ptx_path.is_file() or ptx_path.stat().st_size == 0:
            wrong_acc += 1
            continue
        ptxt = ptx_path.read_text()
        case_ptx_ok = ".target sm_120" in ptxt and ".entry" in ptxt
        if case_ptx_ok:
            ptx_ok += 1
        else:
            wrong_acc += 1
        if shutil.which("ptxas"):
            cubin_path = work_dir / f"case_{k}.cubin"
            ptxas_r = _run(["ptxas", "--gpu-name", "sm_120", str(ptx_path), "-o", str(cubin_path)])
            if ptxas_r.returncode != 0:
                wrong_acc += 1
    return {
        "schema": "axon.compiler.3way_diff_fuzzer/1",
        "ok": bool(wrong_acc == 0 and passed == num_cases),
        "cases_run": num_cases,
        "cases_passed": passed,
        "ptx_validated": ptx_ok,
        "wrong_acc": wrong_acc,
        "cuda_allocated_bytes": 0,
        "elapsed_s": round(time.monotonic() - t0, 3),
    }


def main() -> int:
    if len(sys.argv) == 2 and sys.argv[1] == "--self-test":
        with tempfile.TemporaryDirectory(prefix="axon_3way_") as td:
            res = run_3way_fuzz(Path(td), num_cases=2)
        print(json.dumps(res, indent=2))
        return 0 if res.get("ok") and res.get("wrong_acc") == 0 else 1
    elif len(sys.argv) >= 2 and sys.argv[1] == "--run-live":
        num_cases = 5
        if len(sys.argv) >= 4 and sys.argv[2] == "--cases":
            num_cases = int(sys.argv[3])
        with tempfile.TemporaryDirectory(prefix="axon_3way_live_") as td:
            res = run_3way_fuzz(Path(td), num_cases=num_cases, seed=9192)
        report_path = Path("/var/lib/axon-forge/telemetry/AXON_3WAY_DIFF_FUZZ_REPORT.json")
        try:
            report_path.parent.mkdir(parents=True, exist_ok=True)
            tmp_path = report_path.with_suffix(".tmp")
            tmp_path.write_text(json.dumps(res, indent=2))
            tmp_path.replace(report_path)
        except OSError:
            pass
        print(json.dumps(res, indent=2))
        return 0 if res.get("wrong_acc") == 0 else 1
    else:
        print("usage: axon_3way_diff_fuzzer.py [--self-test | --run-live [--cases N]]", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())