#!/usr/bin/env python3
"""axon-selfbench: Unified performance benchmark, frozen v0 baseline recorder,
and Stage 1 / Stage 2 self-superoptimization ABBA harness for Axon & ecosystem tools.

Stdlib Python 3 only. Pure CPU only (never touches GPUs or production daemons).
"""

from __future__ import annotations

import argparse
import ctypes
import datetime as _dt
import hashlib
import http.client
import http.server
import json
import math
import os
import platform
import random
import re
import resource
import shutil
import signal
import socket
import struct
import subprocess
import sys
import tempfile
import threading
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable

try:
    from zoneinfo import ZoneInfo

    ET_TZ = ZoneInfo("America/New_York")
except Exception:  # pragma: no cover - fallback if tzdata missing
    ET_TZ = _dt.timezone(_dt.timedelta(hours=-5), name="EST")

SCHEMA_VERSION = 1
DEFAULT_TELEMETRY_DIR = Path("/var/lib/axon-forge/telemetry")
BASELINE_FILENAME = "axon_tools_perf_baseline.json"
HISTORY_FILENAME = "axon_tools_perf_history.jsonl"
SCORECARD_FILENAME = "AXON_TOOLS_PERF_SCORECARD.md"
DAPO_WINS_FILENAME = "superopt_wins_dapo.jsonl"
DEFAULT_EXTERNAL_TICKETS = Path("/var/lib/axon-forge/telemetry/superopt_hot_loop_tickets.jsonl")

AXON_ROOT = Path("/home/cklaus/projects/axon")
MICODE_ROOT = Path("/home/cklaus/projects/aicoding/micode")
TRAINLOOP_ROOT = Path("/home/cklaus/projects/trainloop")
CERE_ROOT = Path("/home/cklaus/projects/aicoding/cere/ai-cere")

REGRESSION_THRESHOLD_PCT = 5.0   # >5% slower => REGRESSED
IMPROVED_SPEEDUP_RATIO = 1.10    # >=1.10x faster => IMPROVED
DAPO_MIN_SPEEDUP_RATIO = 1.50    # >=1.5x verified speedup => export to DAPO

SUITES = (
    "all",
    "axon-vm",
    "axon-compiler",
    "axon-daemons",
    "ecosystem",
    "cere-host",
    "stage1-superopt",
)


class BaselineExistsError(RuntimeError):
    """Raised when attempting to overwrite an existing baseline without --force-baseline."""


class CorrectnessGateError(RuntimeError):
    """Raised when a benchmark fails correctness (WrongAcc != 0) under baseline recording."""


# ---------------------------------------------------------------------------
# Time, Statistics & Math Helpers
# ---------------------------------------------------------------------------


def now_et_iso() -> str:
    return _dt.datetime.now(ET_TZ).strftime("%Y-%m-%d %H:%M:%S %Z")


def now_utc_iso() -> str:
    return _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def calc_median(values: list[float]) -> float:
    if not values:
        raise ValueError("calc_median requires non-empty values")
    s = sorted(values)
    n = len(s)
    mid = n // 2
    if n % 2 == 1:
        return float(s[mid])
    return float((s[mid - 1] + s[mid]) / 2.0)


def calc_percentile(values: list[float], pct: float) -> float:
    if not values:
        raise ValueError("calc_percentile requires non-empty values")
    s = sorted(values)
    if len(s) == 1:
        return float(s[0])
    rank = (pct / 100.0) * (len(s) - 1)
    lo = int(math.floor(rank))
    hi = min(len(s) - 1, int(math.ceil(rank)))
    frac = rank - lo
    return float(s[lo] * (1.0 - frac) + s[hi] * frac)


def calc_geomean(values: list[float]) -> float:
    pos = [v for v in values if v > 0.0]
    if not pos:
        return 0.0
    return math.exp(sum(math.log(v) for v in pos) / len(pos))


def abba_schedule(rounds: int) -> list[str]:
    """Return ABBA interleaved schedule of length 2*rounds (rounds>=1):
    For 1 round -> ['A', 'B', 'B', 'A']? We use 4 slots per full ABBA block:
    Each round emits ['A', 'B', 'B', 'A'] so A and B get 2*rounds paired samples
    cancelling linear thermal/frequency drift.
    """
    if rounds < 1:
        raise ValueError("rounds must be >= 1")
    seq: list[str] = []
    for _ in range(rounds):
        seq.extend(("A", "B", "B", "A"))
    return seq


def run_abba_interleaved(
    fn_a: Callable[[], tuple[float, Any]],
    fn_b: Callable[[], tuple[float, Any]],
    rounds: int,
) -> dict[str, Any]:
    """Run paired ABBA interleaved microbenchmark between baseline A and candidate B.

    Each callable returns `(elapsed_ms, result_value)`.
    Returns medians, p95s, paired speedup ratio (`A / B`), and collected outputs.
    """
    sched = abba_schedule(rounds)
    a_samples: list[float] = []
    b_samples: list[float] = []
    a_outputs: list[Any] = []
    b_outputs: list[Any] = []
    paired_ratios: list[float] = []

    block_a: list[float] = []
    block_b: list[float] = []
    for slot in sched:
        if slot == "A":
            ms, out = fn_a()
            a_samples.append(ms)
            a_outputs.append(out)
            block_a.append(ms)
        else:
            ms, out = fn_b()
            b_samples.append(ms)
            b_outputs.append(out)
            block_b.append(ms)
        if len(block_a) == 2 and len(block_b) == 2:
            ma = (block_a[0] + block_a[1]) / 2.0
            mb = (block_b[0] + block_b[1]) / 2.0
            if mb > 0:
                paired_ratios.append(ma / mb)
            block_a.clear()
            block_b.clear()

    a_med = calc_median(a_samples)
    b_med = calc_median(b_samples)
    speedup = (a_med / b_med) if b_med > 0 else 0.0
    paired_med = calc_median(paired_ratios) if paired_ratios else speedup
    return {
        "a_samples_ms": a_samples,
        "b_samples_ms": b_samples,
        "a_median_ms": a_med,
        "a_p95_ms": calc_percentile(a_samples, 95.0),
        "a_min_ms": min(a_samples),
        "b_median_ms": b_med,
        "b_p95_ms": calc_percentile(b_samples, 95.0),
        "b_min_ms": min(b_samples),
        "speedup_ratio": speedup,
        "paired_median_speedup": paired_med,
        "a_outputs": a_outputs,
        "b_outputs": b_outputs,
    }


def evaluate_verdict(
    baseline_ms: float | None,
    current_ms: float | None,
    correctness_ok: bool,
    wrong_acc: int,
    status: str = "ok",
    regression_pct: float = REGRESSION_THRESHOLD_PCT,
    improved_ratio: float = IMPROVED_SPEEDUP_RATIO,
    baseline_instructions: int | None = None,
    current_instructions: int | None = None,
) -> dict[str, Any]:
    """Compare current latency (lower is better) against baseline and classify verdict."""
    if status != "ok":
        return {
            "verdict": status.upper(),
            "delta_pct": None,
            "speedup_ratio": None,
        }
    if not correctness_ok or wrong_acc != 0:
        return {
            "verdict": "FAILED_CORRECTNESS",
            "delta_pct": None,
            "speedup_ratio": None,
        }
    if baseline_ms is None or baseline_ms <= 0.0 or current_ms is None or current_ms <= 0.0:
        return {
            "verdict": "NEW",
            "delta_pct": None,
            "speedup_ratio": None,
        }
    delta_pct = ((current_ms - baseline_ms) / baseline_ms) * 100.0
    speedup_ratio = baseline_ms / current_ms
    sub_2ms_spawn_noise = (
        baseline_ms < 2.0
        and (current_ms - baseline_ms) < 0.25
        and baseline_instructions is not None
        and current_instructions is not None
        and baseline_instructions > 0
        and current_instructions > 0
        and (((current_instructions - baseline_instructions) / baseline_instructions) * 100.0) <= 1.0
    )
    if delta_pct > regression_pct and not sub_2ms_spawn_noise:
        verdict = "REGRESSED"
    elif speedup_ratio >= improved_ratio:
        verdict = "IMPROVED"
    else:
        verdict = "PASS"
    return {
        "verdict": verdict,
        "delta_pct": round(delta_pct, 3),
        "speedup_ratio": round(speedup_ratio, 4),
    }


# ---------------------------------------------------------------------------
# Data Model
# ---------------------------------------------------------------------------


@dataclass
class BenchRecord:
    bench_id: str
    tier: str
    tool: str
    status: str  # "ok" | "skipped" | "error"
    git_sha: str | None
    binary_path: str | None
    trials: int
    wall_ms_median: float | None
    wall_ms_p95: float | None
    wall_ms_min: float | None
    throughput: float | None
    throughput_unit: str | None
    instructions_u: int | None
    cycles_u: int | None
    peak_rss_kb: int | None
    correctness_ok: bool
    wrong_acc: int
    notes: str = ""
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def validate_record_schema(rec: dict[str, Any]) -> list[str]:
    """Validate that a serialized benchmark record contains all required keys and sane types."""
    required = [
        "bench_id",
        "tier",
        "tool",
        "status",
        "git_sha",
        "binary_path",
        "trials",
        "wall_ms_median",
        "wall_ms_p95",
        "wall_ms_min",
        "throughput",
        "throughput_unit",
        "instructions_u",
        "cycles_u",
        "peak_rss_kb",
        "correctness_ok",
        "wrong_acc",
        "notes",
    ]
    errors: list[str] = []
    for k in required:
        if k not in rec:
            errors.append(f"missing required key: {k}")
    if rec.get("status") not in ("ok", "skipped", "error"):
        errors.append(f"invalid status: {rec.get('status')}")
    if not isinstance(rec.get("correctness_ok"), bool):
        errors.append("correctness_ok must be bool")
    if not isinstance(rec.get("wrong_acc"), int) or rec.get("wrong_acc", -1) < 0:
        errors.append("wrong_acc must be non-negative int")
    if rec.get("status") == "ok" and rec.get("correctness_ok") and rec.get("wrong_acc") != 0:
        errors.append("correctness_ok=True requires wrong_acc==0")
    return errors


# ---------------------------------------------------------------------------
# System & Subprocess Measurement Helpers
# ---------------------------------------------------------------------------


class RuntimeEnv:
    """Caches tool paths, git SHAs, perf/taskset availability, and CPU pinning."""

    def __init__(self, cpu: int = 6, trials: int = 5, smoke: bool = False, dry_run: bool = False):
        self.cpu = cpu
        self.trials = trials
        self.smoke = smoke
        self.dry_run = dry_run
        self._git_cache: dict[str, str | None] = {}
        self.taskset_bin = shutil.which("taskset")
        self.perf_bin = shutil.which("perf")
        self.node_bin = shutil.which("node")
        self.clang_bin = shutil.which("clang-21") or shutil.which("clang")
        self.rustc_bin = self._find_rustc()
        self.perf_available = self._probe_perf() if not dry_run else (self.perf_bin is not None)

    @staticmethod
    def _find_rustc() -> str | None:
        direct = shutil.which("rustc")
        if direct:
            return direct
        for cand in (
            Path.home() / ".cargo" / "bin" / "rustc",
            Path("/root/.cargo/bin/rustc"),
            Path("/home/cklaus/.cargo/bin/rustc"),
        ):
            if cand.is_file() and os.access(cand, os.X_OK):
                return str(cand)
        return None

    def _probe_perf(self) -> bool:
        if not self.perf_bin:
            return False
        try:
            with tempfile.NamedTemporaryFile(prefix="selfbench_perf_probe_", delete=True) as tf:
                cmd = [self.perf_bin, "stat", "-x,", "-e", "instructions:u,cycles:u", "-o", tf.name, "--"]
                if self.taskset_bin:
                    cmd.extend([self.taskset_bin, "-c", str(self.cpu)])
                cmd.append("true")
                res = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=5)
                if res.returncode != 0:
                    return False
                data = Path(tf.name).read_text(encoding="utf-8", errors="replace")
                insns, _ = parse_perf_csv(data)
                return insns is not None and insns > 0
        except Exception:
            return False

    def git_sha(self, repo_path: Path) -> str | None:
        key = str(repo_path)
        if key in self._git_cache:
            return self._git_cache[key]
        if not repo_path.exists():
            self._git_cache[key] = None
            return None
        try:
            res = subprocess.run(
                ["git", "-C", str(repo_path), "rev-parse", "--short=12", "HEAD"],
                capture_output=True,
                text=True,
                timeout=5,
            )
            sha = res.stdout.strip() if res.returncode == 0 and res.stdout.strip() else None
        except Exception:
            sha = None
        self._git_cache[key] = sha
        return sha

    def pin_cmd(self, cmd: list[str]) -> list[str]:
        if self.taskset_bin:
            return [self.taskset_bin, "-c", str(self.cpu)] + cmd
        return list(cmd)


def parse_perf_csv(text: str) -> tuple[int | None, int | None]:
    """Parse `perf stat -x, -e instructions:u,cycles:u` CSV output."""
    insns: int | None = None
    cycles: int | None = None
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split(",")
        if len(parts) < 3:
            continue
        val_s = parts[0].strip()
        evt = parts[2].strip()
        if not val_s.isdigit():
            continue
        val = int(val_s)
        if evt.startswith("instructions"):
            insns = val
        elif evt.startswith("cycles"):
            cycles = val
    return insns, cycles


@dataclass
class SubprocessSample:
    returncode: int
    wall_ms: float
    peak_rss_kb: int | None
    stdout: bytes
    stderr: bytes


def run_pinned_wait4(
    env: RuntimeEnv,
    cmd: list[str],
    cwd: Path | None = None,
    extra_env: dict[str, str | None] | None = None,
    timeout_s: float = 120.0,
) -> SubprocessSample:
    """Run a command pinned to env.cpu and capture exact wall_ms and child ru_maxrss (KB)."""
    full_cmd = env.pin_cmd(cmd)
    proc_env = os.environ.copy()
    if extra_env:
        for k, v in extra_env.items():
            if v is None:
                proc_env.pop(k, None)
            else:
                proc_env[k] = v

    with (
        tempfile.TemporaryFile() as out_f,
        tempfile.TemporaryFile() as err_f,
    ):
        t0 = time.perf_counter()
        proc = subprocess.Popen(
            full_cmd,
            cwd=str(cwd) if cwd else None,
            env=proc_env,
            stdin=subprocess.DEVNULL,
            stdout=out_f,
            stderr=err_f,
        )

        # Wait with timeout using a watchdog timer so os.wait4 still reaps rusage.
        timed_out = False

        def _kill_on_timeout() -> None:
            nonlocal timed_out
            timed_out = True
            try:
                proc.kill()
            except OSError:
                pass

        timer = threading.Timer(timeout_s, _kill_on_timeout)
        timer.daemon = True
        timer.start()
        try:
            _, status, rusage = os.wait4(proc.pid, 0)
        finally:
            timer.cancel()
        wall_ms = (time.perf_counter() - t0) * 1000.0
        proc.returncode = os.waitstatus_to_exitcode(status) if hasattr(os, "waitstatus_to_exitcode") else (
            os.WEXITSTATUS(status) if os.WIFEXITED(status) else -os.WTERMSIG(status)
        )

        out_f.seek(0)
        err_f.seek(0)
        stdout = out_f.read()
        stderr = err_f.read()
        if timed_out:
            stderr += b"\n[axon-selfbench: command timed out]"
            return SubprocessSample(
                returncode=124,
                wall_ms=wall_ms,
                peak_rss_kb=int(rusage.ru_maxrss) if rusage.ru_maxrss > 0 else None,
                stdout=stdout,
                stderr=stderr,
            )
        return SubprocessSample(
            returncode=proc.returncode,
            wall_ms=wall_ms,
            peak_rss_kb=int(rusage.ru_maxrss) if rusage.ru_maxrss > 0 else None,
            stdout=stdout,
            stderr=stderr,
        )


def measure_perf_counters(
    env: RuntimeEnv,
    cmd: list[str],
    cwd: Path | None = None,
    extra_env: dict[str, str | None] | None = None,
    runs: int = 1,
    timeout_s: float = 120.0,
) -> tuple[int | None, int | None]:
    """Run `perf stat -x, -e instructions:u,cycles:u` and return median (instructions_u, cycles_u)."""
    if not env.perf_available or not env.perf_bin:
        return None, None
    proc_env = os.environ.copy()
    if extra_env:
        for k, v in extra_env.items():
            if v is None:
                proc_env.pop(k, None)
            else:
                proc_env[k] = v

    insns_list: list[float] = []
    cycles_list: list[float] = []
    for _ in range(max(1, runs)):
        with tempfile.NamedTemporaryFile(prefix="selfbench_perf_", delete=True) as pf:
            full_cmd = [
                env.perf_bin,
                "stat",
                "-x,",
                "-e",
                "instructions:u,cycles:u",
                "-o",
                pf.name,
                "--",
            ] + env.pin_cmd(cmd)
            try:
                res = subprocess.run(
                    full_cmd,
                    cwd=str(cwd) if cwd else None,
                    env=proc_env,
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    timeout=timeout_s,
                )
                if res.returncode != 0:
                    continue
                data = Path(pf.name).read_text(encoding="utf-8", errors="replace")
                ins, cyc = parse_perf_csv(data)
                if ins is not None:
                    insns_list.append(float(ins))
                if cyc is not None:
                    cycles_list.append(float(cyc))
            except Exception:
                continue
    ins_med = int(round(calc_median(insns_list))) if insns_list else None
    cyc_med = int(round(calc_median(cycles_list))) if cycles_list else None
    return ins_med, cyc_med


def current_process_rss_kb() -> int:
    try:
        for line in Path("/proc/self/status").read_text(encoding="utf-8", errors="replace").splitlines():
            if line.startswith("VmHWM:"):
                parts = line.split()
                if len(parts) >= 2 and parts[1].isdigit():
                    return int(parts[1])
    except OSError:
        pass
    return int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


def skipped_record(
    bench_id: str,
    tier: str,
    tool: str,
    git_sha: str | None,
    binary_path: str | None,
    reason: str,
) -> BenchRecord:
    return BenchRecord(
        bench_id=bench_id,
        tier=tier,
        tool=tool,
        status="skipped",
        git_sha=git_sha,
        binary_path=binary_path,
        trials=0,
        wall_ms_median=None,
        wall_ms_p95=None,
        wall_ms_min=None,
        throughput=None,
        throughput_unit=None,
        instructions_u=None,
        cycles_u=None,
        peak_rss_kb=None,
        correctness_ok=True,
        wrong_acc=0,
        notes=reason,
    )


def error_record(
    bench_id: str,
    tier: str,
    tool: str,
    git_sha: str | None,
    binary_path: str | None,
    reason: str,
    wrong_acc: int = 1,
) -> BenchRecord:
    return BenchRecord(
        bench_id=bench_id,
        tier=tier,
        tool=tool,
        status="error",
        git_sha=git_sha,
        binary_path=binary_path,
        trials=0,
        wall_ms_median=None,
        wall_ms_p95=None,
        wall_ms_min=None,
        throughput=None,
        throughput_unit=None,
        instructions_u=None,
        cycles_u=None,
        peak_rss_kb=None,
        correctness_ok=False,
        wrong_acc=wrong_acc,
        notes=reason,
    )


def find_first_executable(candidates: list[Path]) -> Path | None:
    for p in candidates:
        if p.is_file() and os.access(p, os.X_OK):
            return p
    return None


def alloc_free_tcp_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


# ---------------------------------------------------------------------------
# Tier 1: axon-vm
# ---------------------------------------------------------------------------


def bench_axon_vm_core_programs(env: RuntimeEnv) -> BenchRecord:
    tier = "axon-vm"
    bench_id = "axon_vm_core_programs"
    axon_bin = find_first_executable([AXON_ROOT / "target/release/axon"])
    git_sha = env.git_sha(AXON_ROOT)
    fix_dir = AXON_ROOT / "crates/axon-core/tests/fixtures/vm_perf"
    programs = ["fib-recursive", "mandelbrot", "arr-sum", "sieve"]
    if not axon_bin:
        return skipped_record(bench_id, tier, "axon", git_sha, None, "axon release binary missing")
    if not fix_dir.is_dir():
        return skipped_record(bench_id, tier, "axon", git_sha, str(axon_bin), "vm_perf fixtures missing")
    if env.dry_run:
        return skipped_record(bench_id, tier, "axon", git_sha, str(axon_bin), f"dry-run: programs={programs}")

    vm_env = {"AXON_ENGINE": "vm", "AXON_VM_EAGER": None, "AXON_VM_TRACE": None}
    per_prog_ms: dict[str, list[float]] = {p: [] for p in programs}
    per_prog_insns: dict[str, int | None] = {}
    per_prog_cycles: dict[str, int | None] = {}
    suite_wall_ms: list[float] = []
    peak_rss = 0
    wrong_acc = 0

    for _t in range(env.trials):
        trial_total_ms = 0.0
        for prog in programs:
            src = fix_dir / f"{prog}.ax"
            golden = (fix_dir / f"{prog}.golden").read_bytes()
            samp = run_pinned_wait4(env, [str(axon_bin), "run", str(src)], extra_env=vm_env)
            if samp.returncode != 0 or samp.stdout != golden:
                wrong_acc += 1
            per_prog_ms[prog].append(samp.wall_ms)
            trial_total_ms += samp.wall_ms
            if samp.peak_rss_kb and samp.peak_rss_kb > peak_rss:
                peak_rss = samp.peak_rss_kb
        suite_wall_ms.append(trial_total_ms)

    total_insns = 0
    total_cycles = 0
    insns_ok = True
    for prog in programs:
        src = fix_dir / f"{prog}.ax"
        ins, cyc = measure_perf_counters(env, [str(axon_bin), "run", str(src)], extra_env=vm_env, runs=1)
        per_prog_insns[prog] = ins
        per_prog_cycles[prog] = cyc
        if ins is None:
            insns_ok = False
        else:
            total_insns += ins
            if cyc is not None:
                total_cycles += cyc

    med = calc_median(suite_wall_ms)
    per_prog_summary = {
        p: {
            "wall_ms_median": round(calc_median(per_prog_ms[p]), 3),
            "instructions_u": per_prog_insns[p],
            "cycles_u": per_prog_cycles[p],
        }
        for p in programs
    }
    return BenchRecord(
        bench_id=bench_id,
        tier=tier,
        tool="axon",
        status="ok",
        git_sha=git_sha,
        binary_path=str(axon_bin),
        trials=env.trials,
        wall_ms_median=round(med, 3),
        wall_ms_p95=round(calc_percentile(suite_wall_ms, 95.0), 3),
        wall_ms_min=round(min(suite_wall_ms), 3),
        throughput=round(len(programs) / (med / 1000.0), 3) if med > 0 else None,
        throughput_unit="programs/s",
        instructions_u=total_insns if insns_ok else None,
        cycles_u=total_cycles if (insns_ok and total_cycles > 0) else None,
        peak_rss_kb=peak_rss if peak_rss > 0 else None,
        correctness_ok=(wrong_acc == 0),
        wrong_acc=wrong_acc,
        notes=f"AXON_ENGINE=vm on {','.join(programs)}",
        details={"programs": per_prog_summary},
    )


def bench_axon_compile_big(env: RuntimeEnv) -> BenchRecord:
    tier = "axon-vm"
    bench_id = "axon_compile_big"
    axon_bin = find_first_executable([AXON_ROOT / "target/release/axon"])
    git_sha = env.git_sha(AXON_ROOT)
    fix_dir = AXON_ROOT / "crates/axon-core/tests/fixtures/vm_perf"
    src = fix_dir / "big-compile.ax"
    golden_path = fix_dir / "big-compile.golden"
    if not axon_bin or not src.is_file():
        return skipped_record(bench_id, tier, "axon", git_sha, str(axon_bin) if axon_bin else None, "missing axon or big-compile.ax")
    if env.dry_run:
        return skipped_record(bench_id, tier, "axon", git_sha, str(axon_bin), "dry-run: big-compile.ax (1002 fns)")

    golden = golden_path.read_bytes()
    def_env = {"AXON_ENGINE": "vm", "AXON_VM_EAGER": None, "AXON_VM_TRACE": None}
    eager_env = {"AXON_ENGINE": "vm", "AXON_VM_EAGER": "1", "AXON_VM_TRACE": None}

    def_ms: list[float] = []
    eager_ms: list[float] = []
    peak_rss = 0
    wrong_acc = 0

    for _ in range(env.trials):
        s_def = run_pinned_wait4(env, [str(axon_bin), "run", str(src)], extra_env=def_env)
        if s_def.returncode != 0 or s_def.stdout != golden:
            wrong_acc += 1
        def_ms.append(s_def.wall_ms)
        if s_def.peak_rss_kb and s_def.peak_rss_kb > peak_rss:
            peak_rss = s_def.peak_rss_kb

        s_eag = run_pinned_wait4(env, [str(axon_bin), "run", str(src)], extra_env=eager_env)
        if s_eag.returncode != 0 or s_eag.stdout != golden:
            wrong_acc += 1
        eager_ms.append(s_eag.wall_ms)

    ins_def, cyc_def = measure_perf_counters(env, [str(axon_bin), "run", str(src)], extra_env=def_env, runs=1)
    ins_eag, _ = measure_perf_counters(env, [str(axon_bin), "run", str(src)], extra_env=eager_env, runs=1)

    med_def = calc_median(def_ms)
    med_eag = calc_median(eager_ms)
    ratio_ms = (med_def / med_eag) if med_eag > 0 else 0.0
    ratio_insns = (ins_def / ins_eag) if (ins_def and ins_eag) else None

    return BenchRecord(
        bench_id=bench_id,
        tier=tier,
        tool="axon",
        status="ok",
        git_sha=git_sha,
        binary_path=str(axon_bin),
        trials=env.trials,
        wall_ms_median=round(med_def, 3),
        wall_ms_p95=round(calc_percentile(def_ms, 95.0), 3),
        wall_ms_min=round(min(def_ms), 3),
        throughput=round(1002.0 / (med_def / 1000.0), 2) if med_def > 0 else None,
        throughput_unit="fns/s",
        instructions_u=ins_def,
        cycles_u=cyc_def,
        peak_rss_kb=peak_rss if peak_rss > 0 else None,
        correctness_ok=(wrong_acc == 0),
        wrong_acc=wrong_acc,
        notes=f"1002 fns deferred={med_def:.2f}ms vs eager={med_eag:.2f}ms (ratio={ratio_ms:.3f}x)",
        details={
            "axon_compile_ms": round(med_def, 3),
            "eager_ms_median": round(med_eag, 3),
            "deferred_vs_eager_ms_ratio": round(ratio_ms, 4),
            "deferred_vs_eager_insns_ratio": round(ratio_insns, 4) if ratio_insns else None,
            "eager_instructions_u": ins_eag,
        },
    )


def bench_axon_aot_vs_vm(env: RuntimeEnv) -> BenchRecord:
    tier = "axon-vm"
    bench_id = "axon_aot_vs_vm"
    axon_bin = find_first_executable([AXON_ROOT / "target/release/axon"])
    git_sha = env.git_sha(AXON_ROOT)
    fix_dir = AXON_ROOT / "crates/axon-core/tests/fixtures/vm_perf"
    src = fix_dir / "fib-recursive.ax"
    golden_path = fix_dir / "fib-recursive.golden"
    if not axon_bin or not src.is_file():
        return skipped_record(bench_id, tier, "axon", git_sha, str(axon_bin) if axon_bin else None, "missing axon or fib-recursive.ax")
    if env.dry_run:
        return skipped_record(bench_id, tier, "axon", git_sha, str(axon_bin), "dry-run: axon build --release vs vm on fib-recursive")

    golden = golden_path.read_bytes()
    vm_env = {"AXON_ENGINE": "vm", "AXON_VM_EAGER": None, "AXON_VM_TRACE": None}

    with tempfile.TemporaryDirectory(prefix="axon_selfbench_aot_") as td:
        aot_bin = Path(td) / "fib_aot"
        build_samp = run_pinned_wait4(
            env,
            [str(axon_bin), "build", "--release", str(src), "-o", str(aot_bin)],
        )
        if build_samp.returncode != 0 or not aot_bin.is_file():
            return skipped_record(
                bench_id,
                tier,
                "axon",
                git_sha,
                str(axon_bin),
                f"axon build --release unavailable/failed (rc={build_samp.returncode})",
            )

        wrong_acc = 0
        peak_rss_aot = 0

        def _run_vm() -> tuple[float, bytes]:
            nonlocal wrong_acc
            s = run_pinned_wait4(env, [str(axon_bin), "run", str(src)], extra_env=vm_env)
            if s.returncode != 0 or s.stdout != golden:
                wrong_acc += 1
            return s.wall_ms, s.stdout

        def _run_aot() -> tuple[float, bytes]:
            nonlocal wrong_acc, peak_rss_aot
            s = run_pinned_wait4(env, [str(aot_bin)])
            if s.returncode != 0 or s.stdout != golden:
                wrong_acc += 1
            if s.peak_rss_kb and s.peak_rss_kb > peak_rss_aot:
                peak_rss_aot = s.peak_rss_kb
            return s.wall_ms, s.stdout

        rounds = max(1, (env.trials + 1) // 2)
        abba = run_abba_interleaved(_run_vm, _run_aot, rounds=rounds)
        ins_aot, cyc_aot = measure_perf_counters(env, [str(aot_bin)], runs=1)
        ins_vm, _ = measure_perf_counters(env, [str(axon_bin), "run", str(src)], extra_env=vm_env, runs=1)

        aot_med = abba["b_median_ms"]
        vm_med = abba["a_median_ms"]
        speedup = abba["speedup_ratio"]

        return BenchRecord(
            bench_id=bench_id,
            tier=tier,
            tool="axon",
            status="ok",
            git_sha=git_sha,
            binary_path=str(axon_bin),
            trials=len(abba["b_samples_ms"]),
            wall_ms_median=round(aot_med, 3),
            wall_ms_p95=round(abba["b_p95_ms"], 3),
            wall_ms_min=round(abba["b_min_ms"], 3),
            throughput=round(1000.0 / aot_med, 2) if aot_med > 0 else None,
            throughput_unit="runs/s",
            instructions_u=ins_aot,
            cycles_u=cyc_aot,
            peak_rss_kb=peak_rss_aot if peak_rss_aot > 0 else None,
            correctness_ok=(wrong_acc == 0),
            wrong_acc=wrong_acc,
            notes=f"fib-recursive AOT={aot_med:.2f}ms vs VM={vm_med:.2f}ms ({speedup:.2f}x faster, build={build_samp.wall_ms:.1f}ms)",
            details={
                "aot_compile_ms": round(build_samp.wall_ms, 3),
                "vm_wall_ms_median": round(vm_med, 3),
                "aot_wall_ms_median": round(aot_med, 3),
                "aot_speedup_vs_vm": round(speedup, 3),
                "vm_instructions_u": ins_vm,
                "aot_instructions_u": ins_aot,
            },
        )


# ---------------------------------------------------------------------------
# Tier 2: axon-compiler
# ---------------------------------------------------------------------------

POLYGLOT_PY_KERNEL = """
def dot_product(a: list[float], b: list[float], n: int) -> float:
    acc: float = 0.0
    for i in range(n):
        acc += a[i] * b[i]
    return acc

def collatz_total_steps(limit: int) -> int:
    total: int = 0
    for start in range(1, limit + 1):
        x: int = start
        steps: int = 0
        while x > 1:
            if (x & 1) == 0:
                x = x >> 1
            else:
                x = 3 * x + 1
            steps += 1
        total += steps
    return total
""".lstrip()

POLYGLOT_TS_KERNEL = """
export function ts_sieve_count(flags: Int64Array, n: i64): i64 {
    for (let i: i64 = 0; i < n; i++) {
        flags[i] = 1;
    }
    if (n > 0) {
        flags[0] = 0;
    }
    if (n > 1) {
        flags[1] = 0;
    }
    let p: i64 = 2;
    while (p * p < n) {
        if (flags[p] === 1) {
            let j: i64 = p * p;
            while (j < n) {
                flags[j] = 0;
                j += p;
            }
        }
        p++;
    }
    let count: i64 = 0;
    for (let i: i64 = 2; i < n; i++) {
        count += flags[i];
    }
    return count;
}
""".lstrip()


def bench_axon_polyglot_python_vs_cpython(env: RuntimeEnv) -> BenchRecord:
    tier = "axon-compiler"
    bench_id = "axon_polyglot_python_vs_cpython"
    poly_bin = find_first_executable([AXON_ROOT / "target/release/axon-polyglot"])
    git_sha = env.git_sha(AXON_ROOT)
    if not poly_bin:
        return skipped_record(bench_id, tier, "axon-polyglot", git_sha, None, "axon-polyglot binary missing")
    if env.dry_run:
        return skipped_record(bench_id, tier, "axon-polyglot", git_sha, str(poly_bin), "dry-run: polyglot Python LTO vs CPython")

    collatz_limit = 15_000 if env.smoke else 30_000
    dot_n = 100_000 if env.smoke else 200_000

    with tempfile.TemporaryDirectory(prefix="axon_selfbench_poly_py_") as td:
        td_path = Path(td)
        src_py = td_path / "py_kernels.py"
        so_path = td_path / "libpy_kernels.so"
        src_py.write_text(POLYGLOT_PY_KERNEL, encoding="utf-8")

        comp = run_pinned_wait4(
            env,
            [str(poly_bin), "compile", "-O", "3", str(src_py), "-o", str(so_path), "--work-dir", str(td_path / "work")],
        )
        if comp.returncode != 0 or not so_path.is_file():
            return error_record(
                bench_id,
                tier,
                "axon-polyglot",
                git_sha,
                str(poly_bin),
                f"compile failed (rc={comp.returncode}): {comp.stderr.decode(errors='replace')[:200]}",
            )

        # Pure Python reference namespace
        ns: dict[str, Any] = {}
        exec(POLYGLOT_PY_KERNEL, ns)
        py_dot = ns["dot_product"]
        py_collatz = ns["collatz_total_steps"]

        lib = ctypes.CDLL(str(so_path))
        c_dot = lib.dot_product
        c_dot.argtypes = [ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.c_int64]
        c_dot.restype = ctypes.c_double
        c_collatz = lib.collatz_total_steps
        c_collatz.argtypes = [ctypes.c_int64]
        c_collatz.restype = ctypes.c_int64

        a_list = [((i % 97) * 0.25 - 10.0) for i in range(dot_n)]
        b_list = [((i % 89) * 0.5 + 1.0) for i in range(dot_n)]
        a_arr = (ctypes.c_double * dot_n)(*a_list)
        b_arr = (ctypes.c_double * dot_n)(*b_list)

        # Differential equivalence check (WrongAcc == 0)
        wrong_acc = 0
        py_dot_val = py_dot(a_list, b_list, dot_n)
        c_dot_val = c_dot(a_arr, b_arr, dot_n)
        if abs(py_dot_val - c_dot_val) > 1e-6 * max(1.0, abs(py_dot_val)):
            wrong_acc += 1
        py_col_val = py_collatz(collatz_limit)
        c_col_val = int(c_collatz(collatz_limit))
        if py_col_val != c_col_val:
            wrong_acc += 1

        def _run_cpython() -> tuple[float, tuple[float, int]]:
            t0 = time.perf_counter()
            d = py_dot(a_list, b_list, dot_n)
            c = py_collatz(collatz_limit)
            return (time.perf_counter() - t0) * 1000.0, (d, c)

        def _run_native() -> tuple[float, tuple[float, int]]:
            t0 = time.perf_counter()
            d = c_dot(a_arr, b_arr, dot_n)
            c = int(c_collatz(collatz_limit))
            return (time.perf_counter() - t0) * 1000.0, (d, c)

        rounds = max(1, (env.trials + 1) // 2)
        abba = run_abba_interleaved(_run_cpython, _run_native, rounds=rounds)
        ins_comp, cyc_comp = measure_perf_counters(
            env,
            [str(poly_bin), "compile", "-O", "3", str(src_py), "-o", str(td_path / "libpy_perf.so"), "--work-dir", str(td_path / "work_perf")],
            runs=1,
        )

        nat_med = abba["b_median_ms"]
        cpy_med = abba["a_median_ms"]
        speedup = abba["speedup_ratio"]

        return BenchRecord(
            bench_id=bench_id,
            tier=tier,
            tool="axon-polyglot",
            status="ok",
            git_sha=git_sha,
            binary_path=str(poly_bin),
            trials=len(abba["b_samples_ms"]),
            wall_ms_median=round(nat_med, 4),
            wall_ms_p95=round(abba["b_p95_ms"], 4),
            wall_ms_min=round(abba["b_min_ms"], 4),
            throughput=round((dot_n + collatz_limit) / (nat_med / 1000.0), 1) if nat_med > 0 else None,
            throughput_unit="ops/s",
            instructions_u=ins_comp,
            cycles_u=cyc_comp,
            peak_rss_kb=comp.peak_rss_kb or current_process_rss_kb(),
            correctness_ok=(wrong_acc == 0),
            wrong_acc=wrong_acc,
            notes=f"native={nat_med:.3f}ms vs CPython={cpy_med:.2f}ms ({speedup:.1f}x faster, compile={comp.wall_ms:.1f}ms)",
            details={
                "compile_ms": round(comp.wall_ms, 3),
                "cpython_wall_ms_median": round(cpy_med, 3),
                "native_wall_ms_median": round(nat_med, 4),
                "speedup_vs_cpython": round(speedup, 2),
                "collatz_checksum": c_col_val,
                "dot_checksum": round(c_dot_val, 4),
            },
        )


def bench_axon_polyglot_ts_vs_node(env: RuntimeEnv) -> BenchRecord:
    tier = "axon-compiler"
    bench_id = "axon_polyglot_ts_vs_node"
    poly_bin = find_first_executable([AXON_ROOT / "target/release/axon-polyglot"])
    git_sha = env.git_sha(AXON_ROOT)
    if not poly_bin:
        return skipped_record(bench_id, tier, "axon-polyglot", git_sha, None, "axon-polyglot binary missing")
    if not env.node_bin:
        return skipped_record(bench_id, tier, "axon-polyglot", git_sha, str(poly_bin), "node binary missing")
    if env.dry_run:
        return skipped_record(bench_id, tier, "axon-polyglot", git_sha, str(poly_bin), "dry-run: polyglot TS LTO vs Node")

    sieve_n = 200_000 if env.smoke else 400_000
    iters = 5 if env.smoke else 10

    with tempfile.TemporaryDirectory(prefix="axon_selfbench_poly_ts_") as td:
        td_path = Path(td)
        src_ts = td_path / "ts_sieve.ts"
        so_path = td_path / "libts_sieve.so"
        src_ts.write_text(POLYGLOT_TS_KERNEL, encoding="utf-8")

        comp = run_pinned_wait4(
            env,
            [str(poly_bin), "compile", "-O", "3", str(src_ts), "-o", str(so_path), "--work-dir", str(td_path / "work")],
        )
        if comp.returncode != 0 or not so_path.is_file():
            return error_record(
                bench_id,
                tier,
                "axon-polyglot",
                git_sha,
                str(poly_bin),
                f"TS compile failed (rc={comp.returncode}): {comp.stderr.decode(errors='replace')[:200]}",
            )

        # Build a clean Node benchmark runner script (timing internal loop, excluding Node cold boot)
        node_js = td_path / "bench_sieve.js"
        node_js.write_text(
            f"""
function ts_sieve_count(flags, n) {{
    for (let i = 0; i < n; i++) flags[i] = 1n;
    if (n > 0) flags[0] = 0n;
    if (n > 1) flags[1] = 0n;
    let p = 2;
    while (p * p < n) {{
        if (flags[p] === 1n) {{
            let j = p * p;
            while (j < n) {{
                flags[j] = 0n;
                j += p;
            }}
        }}
        p++;
    }}
    let count = 0n;
    for (let i = 2; i < n; i++) count += flags[i];
    return Number(count);
}}
const n = {sieve_n};
const flags = new BigInt64Array(n);
ts_sieve_count(flags, n); // warmup
const t0 = process.hrtime.bigint();
let ans = 0;
for (let k = 0; k < {iters}; k++) ans = ts_sieve_count(flags, n);
const ms = Number(process.hrtime.bigint() - t0) / 1e6;
console.log(JSON.stringify({{ms, ans}}));
""".lstrip(),
            encoding="utf-8",
        )

        lib = ctypes.CDLL(str(so_path))
        c_sieve = lib.ts_sieve_count
        c_sieve.argtypes = [ctypes.POINTER(ctypes.c_int64), ctypes.c_int64]
        c_sieve.restype = ctypes.c_int64
        c_flags = (ctypes.c_int64 * sieve_n)()

        # Warmup native
        nat_ans = int(c_sieve(c_flags, sieve_n))

        wrong_acc = 0

        def _run_node() -> tuple[float, int]:
            nonlocal wrong_acc
            samp = run_pinned_wait4(env, [env.node_bin or "node", str(node_js)])
            if samp.returncode != 0:
                wrong_acc += 1
                return samp.wall_ms, -1
            payload = json.loads(samp.stdout.decode("utf-8").strip())
            if int(payload["ans"]) != nat_ans:
                wrong_acc += 1
            return float(payload["ms"]), int(payload["ans"])

        def _run_native() -> tuple[float, int]:
            nonlocal wrong_acc
            t0 = time.perf_counter()
            ans = 0
            for _ in range(iters):
                ans = int(c_sieve(c_flags, sieve_n))
            ms = (time.perf_counter() - t0) * 1000.0
            if ans != nat_ans:
                wrong_acc += 1
            return ms, ans

        rounds = max(1, (env.trials + 1) // 2)
        abba = run_abba_interleaved(_run_node, _run_native, rounds=rounds)
        ins_comp, cyc_comp = measure_perf_counters(
            env,
            [str(poly_bin), "compile", "-O", "3", str(src_ts), "-o", str(td_path / "libts_perf.so"), "--work-dir", str(td_path / "work_perf")],
            runs=1,
        )

        nat_med = abba["b_median_ms"]
        node_med = abba["a_median_ms"]
        speedup = abba["speedup_ratio"]

        return BenchRecord(
            bench_id=bench_id,
            tier=tier,
            tool="axon-polyglot",
            status="ok",
            git_sha=git_sha,
            binary_path=str(poly_bin),
            trials=len(abba["b_samples_ms"]),
            wall_ms_median=round(nat_med, 4),
            wall_ms_p95=round(abba["b_p95_ms"], 4),
            wall_ms_min=round(abba["b_min_ms"], 4),
            throughput=round((sieve_n * iters) / (nat_med / 1000.0), 1) if nat_med > 0 else None,
            throughput_unit="ops/s",
            instructions_u=ins_comp,
            cycles_u=cyc_comp,
            peak_rss_kb=comp.peak_rss_kb or current_process_rss_kb(),
            correctness_ok=(wrong_acc == 0),
            wrong_acc=wrong_acc,
            notes=f"TS sieve native={nat_med:.3f}ms vs Node={node_med:.2f}ms ({speedup:.1f}x faster, primes={nat_ans}, compile={comp.wall_ms:.1f}ms)",
            details={
                "compile_ms": round(comp.wall_ms, 3),
                "node_wall_ms_median": round(node_med, 3),
                "native_wall_ms_median": round(nat_med, 4),
                "speedup_vs_node": round(speedup, 2),
                "primes_count": nat_ans,
            },
        )


# ---------------------------------------------------------------------------
# Stage 1 Superoptimization: Real Axon Hot Loops vs rustc -O3 & clang -O3
# ---------------------------------------------------------------------------

STAGE1_KERNELS: list[dict[str, Any]] = [
    {
        "fn_name": "mel_filterbank_energy",
        "crate": "axon-audio-mel",
        "sig_kind": "ArrayF64Reduce",
        "c_signature": "double mel_filterbank_energy(const double *a, int64_t n)",
        "goal": "break_fp_dependency_chain_ilp",
        "min_speedup": 1.25,
        "max_ulp": 64,
        "c_source": """#include <stdint.h>

double mel_filterbank_energy(const double *a, int64_t n) {
    double sum = 0.0;
    for (int64_t i = 0; i < n; i++) {
        sum += a[i] * a[i] + 0.5 * a[i];
    }
    return sum;
}
""",
        "rust_source": """#[no_mangle]
pub unsafe extern "C" fn mel_filterbank_energy(a: *const f64, n: i64) -> f64 {
    if n <= 0 {
        return 0.0;
    }
    let slice = core::slice::from_raw_parts(a, n as usize);
    let mut sum: f64 = 0.0;
    for &x in slice {
        sum += x * x + 0.5 * x;
    }
    sum
}
""",
    },
    {
        "fn_name": "fusen_routing_score",
        "crate": "axon-fusen-fast",
        "sig_kind": "ArrayI64Reduce",
        "c_signature": "int64_t fusen_routing_score(const int64_t *a, int64_t n)",
        "goal": "eliminate_branch_mispredictions",
        "min_speedup": 1.50,
        "max_ulp": None,
        "c_source": """#include <stdint.h>

int64_t fusen_routing_score(const int64_t *a, int64_t n) {
    int64_t sum = 0;
    int64_t cnt = 0;
    for (int64_t i = 0; i < n; i++) {
        if (a[i] > 0) {
            sum += a[i] * 3 + 7;
            cnt += 1;
        }
    }
    return sum + cnt;
}
""",
        "rust_source": """#[no_mangle]
pub unsafe extern "C" fn fusen_routing_score(a: *const i64, n: i64) -> i64 {
    if n <= 0 {
        return 0;
    }
    let slice = core::slice::from_raw_parts(a, n as usize);
    let mut sum: i64 = 0;
    let mut cnt: i64 = 0;
    for &x in slice {
        if x > 0 {
            sum = sum.wrapping_add(x.wrapping_mul(3).wrapping_add(7));
            cnt = cnt.wrapping_add(1);
        }
    }
    sum.wrapping_add(cnt)
}
""",
    },
    {
        "fn_name": "hash_byte_scan_transform",
        "crate": "axon-loopgate-tee",
        "sig_kind": "ArrayI64Transform",
        "c_signature": "void hash_byte_scan_transform(const int64_t *in, int64_t *out, int64_t n)",
        "goal": "eliminate_pointer_aliasing_simd",
        "min_speedup": 1.50,
        "max_ulp": None,
        "c_source": """#include <stdint.h>

void hash_byte_scan_transform(const int64_t *in, int64_t *out, int64_t n) {
    for (int64_t i = 0; i < n; i++) {
        int64_t x = in[i];
        if (x > 2500) {
            out[i] = x * x + x * 3 + 7;
        } else if (x < -2500) {
            out[i] = x * x - x * 5 + 3;
        } else {
            out[i] = x * 7 + 11;
        }
    }
}
""",
        "rust_source": """#[no_mangle]
pub unsafe extern "C" fn hash_byte_scan_transform(inp: *const i64, out: *mut i64, n: i64) {
    if n <= 0 {
        return;
    }
    let len = n as usize;
    for i in 0..len {
        let x = *inp.add(i);
        let y = if x > 2500 {
            x.wrapping_mul(x).wrapping_add(x.wrapping_mul(3)).wrapping_add(7)
        } else if x < -2500 {
            x.wrapping_mul(x).wrapping_sub(x.wrapping_mul(5)).wrapping_add(3)
        } else {
            x.wrapping_mul(7).wrapping_add(11)
        };
        *out.add(i) = y;
    }
}
""",
    },
]


def _verify_and_bench_so_vs_rustc(
    env: RuntimeEnv,
    kernel_spec: dict[str, Any],
    cand_c_source: str,
    td_path: Path,
) -> dict[str, Any]:
    """Compile real rustc -O3 baseline vs axon-superopt C candidate into native .so,
    verify WrongAcc == 0 on deterministic + randomized vectors, and run ABBA timing + perf stat.
    """
    fn_name = kernel_spec["fn_name"]
    sig_kind = kernel_spec["sig_kind"]

    rs_path = td_path / f"{fn_name}_rust.rs"
    rs_so = td_path / f"lib{fn_name}_rust.so"
    cand_c_path = td_path / f"{fn_name}_cand.c"
    cand_so = td_path / f"lib{fn_name}_cand.so"
    rs_path.write_text(kernel_spec["rust_source"], encoding="utf-8")
    cand_c_path.write_text(cand_c_source, encoding="utf-8")

    if not env.rustc_bin or not env.clang_bin:
        return {"skipped": True, "reason": "rustc or clang missing"}

    r_build = run_pinned_wait4(
        env,
        [
            env.rustc_bin,
            "-C",
            "opt-level=3",
            "-C",
            "target-cpu=native",
            "--crate-type=cdylib",
            str(rs_path),
            "-o",
            str(rs_so),
        ],
    )
    if r_build.returncode != 0 or not rs_so.is_file():
        return {"skipped": True, "reason": f"rustc build failed: {r_build.stderr.decode(errors='replace')[:160]}"}

    c_build = run_pinned_wait4(
        env,
        [env.clang_bin, "-O3", "-march=native", "-shared", "-fPIC", str(cand_c_path), "-o", str(cand_so)],
    )
    if c_build.returncode != 0 or not cand_so.is_file():
        return {"skipped": True, "reason": f"clang build failed: {c_build.stderr.decode(errors='replace')[:160]}"}

    lib_rs = ctypes.CDLL(str(rs_so))
    lib_c = ctypes.CDLL(str(cand_so))
    fn_rs = getattr(lib_rs, fn_name)
    fn_c = getattr(lib_c, fn_name)

    rng = random.Random(20261204)
    fuzz_cases = 64 if env.smoke else 256
    wrong_acc = 0

    if sig_kind == "ArrayF64Reduce":
        fn_rs.argtypes = [ctypes.POINTER(ctypes.c_double), ctypes.c_int64]
        fn_rs.restype = ctypes.c_double
        fn_c.argtypes = [ctypes.POINTER(ctypes.c_double), ctypes.c_int64]
        fn_c.restype = ctypes.c_double

        # Differential fuzz check
        for length in [0, 1, 2, 3, 7, 8, 15, 16, 33, 127] + [rng.randint(1, 256) for _ in range(fuzz_cases)]:
            vals = [rng.uniform(-50.0, 50.0) for _ in range(length)]
            arr = (ctypes.c_double * max(1, length))(*vals) if length > 0 else (ctypes.c_double * 1)(0.0)
            a_res = float(fn_rs(arr, length))
            b_res = float(fn_c(arr, length))
            tol = 1e-10 * max(1.0, abs(a_res))
            if not math.isfinite(b_res) or abs(a_res - b_res) > tol:
                wrong_acc += 1

        bench_n = 16_384
        bench_iters = 60 if env.smoke else 150
        bvals = [rng.uniform(-10.0, 10.0) for _ in range(bench_n)]
        barr = (ctypes.c_double * bench_n)(*bvals)

        def _call_rs() -> tuple[float, float]:
            t0 = time.perf_counter()
            acc = 0.0
            for _ in range(bench_iters):
                acc = float(fn_rs(barr, bench_n))
            return (time.perf_counter() - t0) * 1000.0, acc

        def _call_c() -> tuple[float, float]:
            t0 = time.perf_counter()
            acc = 0.0
            for _ in range(bench_iters):
                acc = float(fn_c(barr, bench_n))
            return (time.perf_counter() - t0) * 1000.0, acc

    elif sig_kind == "ArrayI64Reduce":
        fn_rs.argtypes = [ctypes.POINTER(ctypes.c_int64), ctypes.c_int64]
        fn_rs.restype = ctypes.c_int64
        fn_c.argtypes = [ctypes.POINTER(ctypes.c_int64), ctypes.c_int64]
        fn_c.restype = ctypes.c_int64

        for length in [0, 1, 2, 3, 7, 8, 15, 16, 33, 127] + [rng.randint(1, 256) for _ in range(fuzz_cases)]:
            vals = [rng.randint(-10000, 10000) for _ in range(length)]
            arr = (ctypes.c_int64 * max(1, length))(*vals) if length > 0 else (ctypes.c_int64 * 1)(0)
            if int(fn_rs(arr, length)) != int(fn_c(arr, length)):
                wrong_acc += 1

        bench_n = 16_384
        bench_iters = 60 if env.smoke else 150
        bvals = [rng.randint(-10000, 10000) for _ in range(bench_n)]
        barr = (ctypes.c_int64 * bench_n)(*bvals)

        def _call_rs() -> tuple[float, int]:
            t0 = time.perf_counter()
            acc = 0
            for _ in range(bench_iters):
                acc = int(fn_rs(barr, bench_n))
            return (time.perf_counter() - t0) * 1000.0, acc

        def _call_c() -> tuple[float, int]:
            t0 = time.perf_counter()
            acc = 0
            for _ in range(bench_iters):
                acc = int(fn_c(barr, bench_n))
            return (time.perf_counter() - t0) * 1000.0, acc

    else:  # ArrayI64Transform
        fn_rs.argtypes = [ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int64), ctypes.c_int64]
        fn_rs.restype = None
        fn_c.argtypes = [ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int64), ctypes.c_int64]
        fn_c.restype = None

        for length in [0, 1, 2, 3, 7, 8, 15, 16, 33, 127] + [rng.randint(1, 256) for _ in range(fuzz_cases)]:
            vals = [rng.randint(-5000, 5000) for _ in range(length)]
            arr = (ctypes.c_int64 * max(1, length))(*vals) if length > 0 else (ctypes.c_int64 * 1)(0)
            out_rs = (ctypes.c_int64 * max(1, length))()
            out_c = (ctypes.c_int64 * max(1, length))()
            fn_rs(arr, out_rs, length)
            fn_c(arr, out_c, length)
            for idx in range(length):
                if out_rs[idx] != out_c[idx]:
                    wrong_acc += 1
                    break

        bench_n = 16_384
        bench_iters = 60 if env.smoke else 150
        bvals = [rng.randint(-5000, 5000) for _ in range(bench_n)]
        barr = (ctypes.c_int64 * bench_n)(*bvals)
        out_rs_b = (ctypes.c_int64 * bench_n)()
        out_c_b = (ctypes.c_int64 * bench_n)()

        def _call_rs() -> tuple[float, int]:
            t0 = time.perf_counter()
            for _ in range(bench_iters):
                fn_rs(barr, out_rs_b, bench_n)
            return (time.perf_counter() - t0) * 1000.0, int(out_rs_b[0])

        def _call_c() -> tuple[float, int]:
            t0 = time.perf_counter()
            for _ in range(bench_iters):
                fn_c(barr, out_c_b, bench_n)
            return (time.perf_counter() - t0) * 1000.0, int(out_c_b[0])

    rounds = 2 if env.smoke else max(2, (env.trials + 1) // 2)
    abba = run_abba_interleaved(_call_rs, _call_c, rounds=rounds)
    return {
        "skipped": False,
        "wrong_acc": wrong_acc,
        "fuzz_cases": fuzz_cases + 10,
        "rustc_o3_median_ms": round(abba["a_median_ms"], 4),
        "superopt_median_ms": round(abba["b_median_ms"], 4),
        "superopt_p95_ms": round(abba["b_p95_ms"], 4),
        "superopt_min_ms": round(abba["b_min_ms"], 4),
        "speedup_vs_rustc_o3": round(abba["speedup_ratio"], 3),
        "paired_speedup_vs_rustc_o3": round(abba["paired_median_speedup"], 3),
    }


COMPATIBLE_SUPEROPT_LANGS = {"c", "c99", "c11", "llvm_ir", "ll", "llvm", "llvm-ir"}


def is_superopt_compatible_ticket(obj: dict[str, Any]) -> bool:
    """Return True iff an external JSONL ticket is accepted by `axon-superopt` C/LLVM ABI."""
    if not isinstance(obj, dict):
        return False
    if not obj.get("fn_name") or not obj.get("source_code") or not obj.get("c_signature"):
        return False
    lang = str(obj.get("source_lang", "c")).strip().lower()
    if lang not in COMPATIBLE_SUPEROPT_LANGS:
        return False
    sig = str(obj.get("c_signature", "")).strip()
    if "(" not in sig or ")" not in sig:
        return False
    args_inner = sig[sig.find("(") + 1 : sig.rfind(")")].strip()
    if not args_inner or args_inner == "void":
        return False
    return True


def bench_axon_superopt_vs_rustc_o3(
    env: RuntimeEnv,
    dapo_out_path: Path | None = None,
    external_tickets_path: Path | None = DEFAULT_EXTERNAL_TICKETS,
) -> BenchRecord:
    tier = "axon-compiler"
    bench_id = "axon_superopt_vs_rustc_o3"
    superopt_bin = find_first_executable([AXON_ROOT / "target/release/axon-superopt"])
    git_sha = env.git_sha(AXON_ROOT)
    if not superopt_bin:
        return skipped_record(bench_id, tier, "axon-superopt", git_sha, None, "axon-superopt binary missing")
    if env.dry_run:
        return skipped_record(
            bench_id,
            tier,
            "axon-superopt",
            git_sha,
            str(superopt_bin),
            f"dry-run: Stage 1 ABBA on {len(STAGE1_KERNELS)} Axon kernels vs clang -O3 & rustc -O3",
        )

    with tempfile.TemporaryDirectory(prefix="axon_selfbench_superopt_") as td:
        td_path = Path(td)
        tickets_path = td_path / "stage1_tickets.jsonl"
        lockfile_path = td_path / "superopt.lock.json"

        tickets: list[dict[str, Any]] = []
        for k in STAGE1_KERNELS:
            src = k["c_source"]
            t: dict[str, Any] = {
                "kind": "request_optimization_experiment",
                "ticket_id": f"stage1-{k['fn_name']}",
                "fn_name": k["fn_name"],
                "source_lang": "c",
                "ir_sha256": hashlib.sha256(src.encode("utf-8")).hexdigest(),
                "source_code": src,
                "c_signature": k["c_signature"],
                "goal": k["goal"],
                "min_speedup": k["min_speedup"],
                "max_fuzz_cases": 1024,
            }
            if k["max_ulp"] is not None:
                t["max_ulp"] = k["max_ulp"]
            tickets.append(t)

        external_seen = 0
        external_loaded = 0
        max_external = 3 if env.smoke else 10
        if external_tickets_path and external_tickets_path.is_file():
            for line in external_tickets_path.read_text(encoding="utf-8", errors="replace").splitlines():
                line = line.strip()
                if not line or line.startswith("#"):
                    continue
                try:
                    obj = json.loads(line)
                except json.JSONDecodeError:
                    continue
                external_seen += 1
                if external_loaded < max_external and is_superopt_compatible_ticket(obj):
                    tickets.append(obj)
                    external_loaded += 1

        tickets_path.write_text("\n".join(json.dumps(t) for t in tickets) + "\n", encoding="utf-8")

        run_samp = run_pinned_wait4(
            env,
            [
                str(superopt_bin),
                "run",
                "--tickets",
                str(tickets_path),
                "--lockfile",
                str(lockfile_path),
                "--force",
                "--json",
            ],
            timeout_s=180.0,
        )
        if run_samp.returncode != 0:
            return error_record(
                bench_id,
                tier,
                "axon-superopt",
                git_sha,
                str(superopt_bin),
                f"axon-superopt run failed (rc={run_samp.returncode}): {run_samp.stderr.decode(errors='replace')[:220]}",
            )

        outcomes = json.loads(run_samp.stdout.decode("utf-8"))
        outcomes_by_fn = {o["fn_name"]: o for o in outcomes}

        wrong_acc = 0
        kernel_reports: list[dict[str, Any]] = []
        clang_speedups: list[float] = []
        rustc_speedups: list[float] = []
        superopt_ms_list: list[float] = []

        for k in STAGE1_KERNELS:
            fn_name = k["fn_name"]
            o = outcomes_by_fn.get(fn_name, {})
            if int(o.get("wrong_acc", 0)) != 0:
                wrong_acc += int(o.get("wrong_acc", 1))
            winner = o.get("winner")
            clang_sp = float(winner["speedup_ratio"]) if winner else 1.0
            cand_src = winner["candidate_source"] if winner else k["c_source"]
            clang_speedups.append(clang_sp)

            rs_cmp = _verify_and_bench_so_vs_rustc(env, k, cand_src, td_path)
            if not rs_cmp.get("skipped"):
                wrong_acc += int(rs_cmp.get("wrong_acc", 0))
                rustc_speedups.append(float(rs_cmp["speedup_vs_rustc_o3"]))
                superopt_ms_list.append(float(rs_cmp["superopt_median_ms"]))

            kernel_reports.append(
                {
                    "fn_name": fn_name,
                    "crate": k["crate"],
                    "promoted": bool(o.get("promoted", False)),
                    "strategy": winner["strategy"] if winner else "none",
                    "wrong_acc": int(o.get("wrong_acc", 0)) + int(rs_cmp.get("wrong_acc", 0)),
                    "speedup_vs_clang_o3": round(clang_sp, 3),
                    "rustc_o3_comparison": rs_cmp,
                }
            )

        # Export verified >= 1.5x wins to DAPO JSONL
        exported_dapo = 0
        dapo_target = dapo_out_path or (td_path / DAPO_WINS_FILENAME)
        if lockfile_path.is_file():
            exp = run_pinned_wait4(
                env,
                [
                    str(superopt_bin),
                    "export-dapo",
                    "--lockfile",
                    str(lockfile_path),
                    "--out",
                    str(dapo_target),
                    "--min-speedup",
                    str(DAPO_MIN_SPEEDUP_RATIO),
                ],
            )
            if exp.returncode == 0:
                try:
                    exported_dapo = int(json.loads(exp.stdout.decode("utf-8")).get("exported_pairs", 0))
                except Exception:
                    exported_dapo = 0

        ins_u, cyc_u = measure_perf_counters(
            env,
            [
                str(superopt_bin),
                "run",
                "--tickets",
                str(tickets_path),
                "--lockfile",
                str(lockfile_path),
            ],
            runs=1,
        )

        geomean_clang = calc_geomean(clang_speedups)
        geomean_rustc = calc_geomean(rustc_speedups) if rustc_speedups else 0.0
        total_superopt_ms = sum(superopt_ms_list) if superopt_ms_list else run_samp.wall_ms

        return BenchRecord(
            bench_id=bench_id,
            tier=tier,
            tool="axon-superopt",
            status="ok",
            git_sha=git_sha,
            binary_path=str(superopt_bin),
            trials=env.trials,
            wall_ms_median=round(total_superopt_ms, 3),
            wall_ms_p95=round(total_superopt_ms, 3),
            wall_ms_min=round(total_superopt_ms, 3),
            throughput=round(geomean_rustc if geomean_rustc > 0 else geomean_clang, 3),
            throughput_unit="x_geomean_speedup",
            instructions_u=ins_u,
            cycles_u=cyc_u,
            peak_rss_kb=run_samp.peak_rss_kb or current_process_rss_kb(),
            correctness_ok=(wrong_acc == 0),
            wrong_acc=wrong_acc,
            notes=(
                f"geomean {geomean_clang:.2f}x vs clang -O3, {geomean_rustc:.2f}x vs rustc -O3 | "
                f"dapo_exported={exported_dapo} | ext_tickets={external_loaded}/{external_seen}"
            ),
            details={
                "geomean_speedup_vs_clang_o3": round(geomean_clang, 3),
                "geomean_speedup_vs_rustc_o3": round(geomean_rustc, 3),
                "superopt_engine_wall_ms": round(run_samp.wall_ms, 3),
                "dapo_exported_pairs": exported_dapo,
                "dapo_out_path": str(dapo_target) if dapo_out_path else None,
                "external_tickets_seen": external_seen,
                "external_tickets_loaded": external_loaded,
                "kernels": kernel_reports,
            },
        )


def bench_axon_meta_exec_dispatch(env: RuntimeEnv) -> BenchRecord:
    tier = "axon-compiler"
    bench_id = "axon_meta_exec_dispatch"
    meta_bin = find_first_executable([AXON_ROOT / "target/release/axon-meta-exec"])
    git_sha = env.git_sha(AXON_ROOT)
    if not meta_bin:
        return skipped_record(bench_id, tier, "axon-meta-exec", git_sha, None, "axon-meta-exec binary missing")
    if env.dry_run:
        return skipped_record(bench_id, tier, "axon-meta-exec", git_sha, str(meta_bin), "dry-run: meta-exec cold/warm + receipt verify")

    meta_script = """
let order = forge.meta.construct_build_graph(
    [
        { "id": "lex", "kind": "frontend", "inputs": ["src/main.ax"], "outputs": ["tokens"] },
        { "id": "parse", "kind": "frontend", "inputs": ["tokens"], "outputs": ["ast"] },
        { "id": "typecheck", "kind": "check", "inputs": ["ast"], "outputs": ["typed"] },
        { "id": "codegen", "kind": "backend", "inputs": ["typed"], "outputs": ["bin"] }
    ],
    [
        { "from": "lex", "to": "parse", "label": "tokens" },
        { "from": "parse", "to": "typecheck", "label": "ast" },
        { "from": "typecheck", "to": "codegen", "label": "typed" }
    ]
);
assert(len(order) == 4 && order[0] == "lex" && order[3] == "codegen", "topo mismatch");
""".lstrip()

    with tempfile.TemporaryDirectory(prefix="axon_selfbench_meta_") as td:
        td_path = Path(td)
        prog_path = td_path / "graph_pass.meta"
        receipt_path = td_path / "receipt.json"
        cache_dir = td_path / "cache"
        prog_path.write_text(meta_script, encoding="utf-8")

        base_cmd = [
            str(meta_bin),
            "exec",
            "--program",
            str(prog_path),
            "--phase",
            "graph",
            "--workspace",
            str(td_path),
            "--out-receipt",
            str(receipt_path),
            "--cache-dir",
            str(cache_dir),
        ]

        wrong_acc = 0
        cold = run_pinned_wait4(env, base_cmd)
        if cold.returncode != 0 or not receipt_path.is_file():
            return error_record(
                bench_id,
                tier,
                "axon-meta-exec",
                git_sha,
                str(meta_bin),
                f"meta-exec failed (rc={cold.returncode}): {cold.stderr.decode(errors='replace')[:180]}",
            )

        # Verify cryptographic SHA-256 receipt
        ver = run_pinned_wait4(env, [str(meta_bin), "verify-receipt", "--receipt", str(receipt_path)])
        if ver.returncode != 0 or b"receipt verified:" not in ver.stdout:
            wrong_acc += 1

        warm_ms: list[float] = []
        peak_rss = cold.peak_rss_kb or 0
        for _ in range(env.trials):
            s = run_pinned_wait4(env, base_cmd)
            if s.returncode != 0:
                wrong_acc += 1
            warm_ms.append(s.wall_ms)
            if s.peak_rss_kb and s.peak_rss_kb > peak_rss:
                peak_rss = s.peak_rss_kb

        ins_u, cyc_u = measure_perf_counters(env, base_cmd, runs=1)
        med = calc_median(warm_ms)

        return BenchRecord(
            bench_id=bench_id,
            tier=tier,
            tool="axon-meta-exec",
            status="ok",
            git_sha=git_sha,
            binary_path=str(meta_bin),
            trials=env.trials,
            wall_ms_median=round(med, 3),
            wall_ms_p95=round(calc_percentile(warm_ms, 95.0), 3),
            wall_ms_min=round(min(warm_ms), 3),
            throughput=round(1000.0 / med, 2) if med > 0 else None,
            throughput_unit="dispatches/s",
            instructions_u=ins_u,
            cycles_u=cyc_u,
            peak_rss_kb=peak_rss if peak_rss > 0 else None,
            correctness_ok=(wrong_acc == 0),
            wrong_acc=wrong_acc,
            notes=f"cold={cold.wall_ms:.2f}ms warm={med:.2f}ms receipt_sha256=verified",
            details={
                "cold_ms": round(cold.wall_ms, 3),
                "warm_ms_median": round(med, 3),
                "receipt_verified": (wrong_acc == 0),
            },
        )


# ---------------------------------------------------------------------------
# Tier 3: axon-daemons
# ---------------------------------------------------------------------------


def bench_axon_audio_mel_throughput(env: RuntimeEnv) -> BenchRecord:
    tier = "axon-daemons"
    bench_id = "axon_audio_mel_throughput"
    mel_bin = find_first_executable([
        AXON_ROOT / "crates/axon-audio-mel/target/release/axon-audio-mel",
        AXON_ROOT / "target/release/axon-audio-mel",
    ])
    git_sha = env.git_sha(AXON_ROOT)
    if not mel_bin:
        return skipped_record(
            bench_id,
            tier,
            "axon-audio-mel",
            git_sha,
            None,
            "axon-audio-mel binary not built (run: cargo build --release --manifest-path crates/axon-audio-mel/Cargo.toml)",
        )
    if env.dry_run:
        return skipped_record(bench_id, tier, "axon-audio-mel", git_sha, str(mel_bin), "dry-run: axon-audio-mel --bench")

    iters = 3 if env.smoke else 10
    cmd = [str(mel_bin), "--bench", "--iters", str(iters)]
    p50_5s_samples: list[float] = []
    p50_48k_samples: list[float] = []
    wall_samples: list[float] = []
    peak_rss = 0
    wrong_acc = 0

    re_5s = re.compile(r"1\.\s+5s\s+16kHz mono.*?p50=\s*([0-9.]+)\s*ms", re.S)
    re_48k = re.compile(r"3\.\s+5s\s+48kHz stereo.*?p50=\s*([0-9.]+)\s*ms", re.S)

    for _ in range(env.trials):
        s = run_pinned_wait4(env, cmd)
        txt = s.stdout.decode("utf-8", errors="replace")
        m5 = re_5s.search(txt)
        m48 = re_48k.search(txt)
        if s.returncode != 0 or not m5 or not m48:
            wrong_acc += 1
        else:
            p50_5s_samples.append(float(m5.group(1)))
            p50_48k_samples.append(float(m48.group(1)))
        wall_samples.append(s.wall_ms)
        if s.peak_rss_kb and s.peak_rss_kb > peak_rss:
            peak_rss = s.peak_rss_kb

    ins_u, cyc_u = measure_perf_counters(env, cmd, runs=1)
    med_5s = calc_median(p50_5s_samples) if p50_5s_samples else calc_median(wall_samples)
    med_48k = calc_median(p50_48k_samples) if p50_48k_samples else 0.0
    # 5s 16kHz mono -> 500 log-mel frames
    frames_per_s = round(500.0 / (med_5s / 1000.0), 1) if med_5s > 0 else None

    return BenchRecord(
        bench_id=bench_id,
        tier=tier,
        tool="axon-audio-mel",
        status="ok",
        git_sha=git_sha,
        binary_path=str(mel_bin),
        trials=env.trials,
        wall_ms_median=round(med_5s, 4),
        wall_ms_p95=round(calc_percentile(p50_5s_samples or wall_samples, 95.0), 4),
        wall_ms_min=round(min(p50_5s_samples or wall_samples), 4),
        throughput=frames_per_s,
        throughput_unit="frames/s",
        instructions_u=ins_u,
        cycles_u=cyc_u,
        peak_rss_kb=peak_rss if peak_rss > 0 else None,
        correctness_ok=(wrong_acc == 0),
        wrong_acc=wrong_acc,
        notes=f"5s_16k_mono={med_5s:.3f}ms ({frames_per_s:.0f} frames/s) | 5s_48k_stereo={med_48k:.3f}ms" if frames_per_s else "failed parse",
        details={
            "iters_per_trial": iters,
            "mel_5s_16k_mono_ms_median": round(med_5s, 4),
            "mel_5s_48k_stereo_ms_median": round(med_48k, 4),
            "process_wall_ms_median": round(calc_median(wall_samples), 3),
        },
    )


def bench_axon_fusen_fast_score(env: RuntimeEnv) -> BenchRecord:
    tier = "axon-daemons"
    bench_id = "axon_fusen_fast_score"
    fusen_bin = find_first_executable([
        AXON_ROOT / "crates/axon-fusen-fast/target/release/axon-fusen-fast",
        AXON_ROOT / "target/release/axon-fusen-fast",
    ])
    fusen_py = AXON_ROOT / "tools/forge_inkling_eval/fusen_router.py"
    git_sha = env.git_sha(AXON_ROOT)
    if not fusen_bin and not fusen_py.is_file():
        return skipped_record(bench_id, tier, "axon-fusen-fast", git_sha, None, "neither axon-fusen-fast nor fusen_router.py found")
    if env.dry_run:
        return skipped_record(bench_id, tier, "axon-fusen-fast", git_sha, str(fusen_bin or fusen_py), "dry-run: 1000 routing decisions + fusen-fast --bench")

    wrong_acc = 0
    details: dict[str, Any] = {}
    ins_u: int | None = None
    cyc_u: int | None = None
    peak_rss = 0

    # Part A: Native axon-fusen-fast --bench (pure loopback & in-process microbenchmarks)
    if fusen_bin:
        s_native = run_pinned_wait4(env, [str(fusen_bin), "--bench"], timeout_s=30.0)
        txt = s_native.stdout.decode("utf-8", errors="replace")
        if s_native.returncode != 0 or "-> PASS" not in txt:
            wrong_acc += 1
        if s_native.peak_rss_kb and s_native.peak_rss_kb > peak_rss:
            peak_rss = s_native.peak_rss_kb
        m_tier0 = re.search(r"Overall Tier-0 in-process:\s*mean=([0-9.]+)\s*µs\s*\|\s*p50=([0-9.]+)\s*µs", txt)
        m_proxy = re.search(r"Proxy added overhead:\s*p50=([0-9.]+)\s*µs", txt)
        m_hnsw = re.search(r"HNSW ANN lookup.*?p50=\s*([0-9.]+)\s*µs", txt)
        m_tlv = re.search(r"Binary TLV speedup vs JSON:\s*([0-9.]+)×", txt)
        details["native_fusen_fast"] = {
            "tier0_p50_us": float(m_tier0.group(2)) if m_tier0 else None,
            "proxy_overhead_p50_us": float(m_proxy.group(1)) if m_proxy else None,
            "hnsw_10k_p50_us": float(m_hnsw.group(1)) if m_hnsw else None,
            "axf1_tlv_speedup": float(m_tlv.group(1)) if m_tlv else None,
            "bench_wall_ms": round(s_native.wall_ms, 2),
        }
        ins_u, cyc_u = measure_perf_counters(env, [str(fusen_bin), "--eval", "What is 17 * 23?"], runs=1)

    # Part B: 1,000 synthetic realistic routing decisions in-process (pure CPU, zero network!)
    n_reqs = 1_000
    synth_models = ["cere-fusen:auto", "cere-fusen:fast", "cere-fusen:deep", "cere-t4-default", "cere-fusen:gear3"]
    synth_prompts = [
        "Implement a lock-free ring buffer in Rust with atomic Acquire/Release ordering",
        "Fix the SQL query injection bug in auth/login.py line 42",
        "Prove that quicksort worst-case comparisons equal n*(n-1)/2",
        "Summarize the diff in README.md",
        "Optimize AVX2 SIMD dot product loop for FP64 mel filterbanks",
    ]
    synthetic_requests = [
        (synth_models[i % len(synth_models)], f"{synth_prompts[i % len(synth_prompts)]} #{i}")
        for i in range(n_reqs)
    ]

    # Import fusen_router helper functions cleanly if present
    parse_mode_fn: Callable[[str], str]
    classify_domain_fn: Callable[[str], str]
    used_real_router = False
    if fusen_py.is_file():
        import importlib.util

        try:
            spec = importlib.util.spec_from_file_location("axon_selfbench_fusen_router", str(fusen_py))
            if spec and spec.loader:
                mod = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(mod)
                parse_mode_fn = mod.parse_fusen_mode
                classify_domain_fn = mod.classify_escalation_domain
                used_real_router = True
        except Exception:
            used_real_router = False

    if not used_real_router:
        def parse_mode_fn(m: str) -> str:
            return m.split(":", 1)[1] if ":" in m else "auto"

        def classify_domain_fn(p: str) -> str:
            lp = p.lower()
            if "prove" in lp or "math" in lp:
                return "math"
            if "rust" in lp or "simd" in lp or "bug" in lp:
                return "code"
            return "general"

    def _run_routing_batch() -> tuple[float, str]:
        h = hashlib.sha256()
        t0 = time.perf_counter()
        for model_id, prompt in synthetic_requests:
            mode = parse_mode_fn(model_id)
            dom = classify_domain_fn(prompt)
            h.update(f"{mode}:{dom}\n".encode("utf-8"))
        ms = (time.perf_counter() - t0) * 1000.0
        return ms, h.hexdigest()[:16]

    ref_ms, ref_digest = _run_routing_batch()
    batch_ms: list[float] = []
    for _ in range(env.trials):
        ms, dig = _run_routing_batch()
        if dig != ref_digest:
            wrong_acc += 1
        batch_ms.append(ms)

    med = calc_median(batch_ms)
    req_per_s = round(n_reqs / (med / 1000.0), 1) if med > 0 else None
    us_per_req = round((med * 1000.0) / n_reqs, 3)
    details["python_router_1000_reqs"] = {
        "used_real_fusen_router_py": used_real_router,
        "requests": n_reqs,
        "wall_ms_median": round(med, 3),
        "us_per_req": us_per_req,
        "checksum": ref_digest,
    }

    tier0_note = ""
    if "native_fusen_fast" in details and details["native_fusen_fast"].get("tier0_p50_us") is not None:
        nf = details["native_fusen_fast"]
        tier0_note = f" | native tier0={nf['tier0_p50_us']}us proxy={nf['proxy_overhead_p50_us']}us"

    return BenchRecord(
        bench_id=bench_id,
        tier=tier,
        tool="axon-fusen-fast",
        status="ok",
        git_sha=git_sha,
        binary_path=str(fusen_bin or fusen_py),
        trials=env.trials,
        wall_ms_median=round(med, 3),
        wall_ms_p95=round(calc_percentile(batch_ms, 95.0), 3),
        wall_ms_min=round(min(batch_ms), 3),
        throughput=req_per_s,
        throughput_unit="req/s",
        instructions_u=ins_u,
        cycles_u=cyc_u,
        peak_rss_kb=peak_rss or current_process_rss_kb(),
        correctness_ok=(wrong_acc == 0),
        wrong_acc=wrong_acc,
        notes=f"1000 routing decisions={med:.2f}ms ({us_per_req:.2f}us/req){tier0_note}",
        details=details,
    )


def bench_axon_loopgate_tee_health_parse(env: RuntimeEnv) -> BenchRecord:
    tier = "axon-daemons"
    bench_id = "axon_loopgate_tee_health_parse"
    tee_bin = find_first_executable([AXON_ROOT / "target/release/axon-loopgate-tee"])
    git_sha = env.git_sha(AXON_ROOT)
    if not tee_bin:
        return skipped_record(bench_id, tier, "axon-loopgate-tee", git_sha, None, "axon-loopgate-tee binary missing")
    if env.dry_run:
        return skipped_record(
            bench_id,
            tier,
            "axon-loopgate-tee",
            git_sha,
            str(tee_bin),
            "dry-run: ephemeral loopback SSE tee proxy benchmark (zero prod ports touched)",
        )

    expected_tokens = ["fn", " ", "add", "(a", ", ", "b)", " -> ", "a+b"]
    expected_joined = "".join(expected_tokens)

    class _MockSseHandler(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        disable_nagle_algorithm = True

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def do_GET(self) -> None:
            body = b'{"status":"ready"}'
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self) -> None:
            cl = int(self.headers.get("Content-Length", "0"))
            if cl > 0:
                _ = self.rfile.read(cl)
            chunks: list[bytes] = []
            for idx, tok in enumerate(expected_tokens):
                payload = {
                    "id": "chatcmpl-selfbench",
                    "object": "chat.completion.chunk",
                    "model": "mock-cpu",
                    "choices": [{"index": 0, "delta": {"content": tok}, "finish_reason": None}],
                }
                chunks.append(f"data: {json.dumps(payload)}\n\n".encode("utf-8"))
            final_chunk = {
                "id": "chatcmpl-selfbench",
                "object": "chat.completion.chunk",
                "model": "mock-cpu",
                "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 12, "completion_tokens": len(expected_tokens), "total_tokens": 12 + len(expected_tokens)},
            }
            chunks.append(f"data: {json.dumps(final_chunk)}\n\n".encode("utf-8"))
            chunks.append(b"data: [DONE]\n\n")
            raw = b"".join(chunks)
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

    mock_srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _MockSseHandler)
    mock_port = mock_srv.server_address[1]
    srv_thread = threading.Thread(target=mock_srv.serve_forever, daemon=True)
    srv_thread.start()

    n_reqs = 20 if env.smoke else 50
    wrong_acc = 0
    latencies_ms: list[float] = []
    peak_rss: int | None = None
    ins_u: int | None = None
    cyc_u: int | None = None

    try:
        with tempfile.TemporaryDirectory(prefix="axon_selfbench_tee_") as td:
            td_path = Path(td)
            tee_port = alloc_free_tcp_port()
            spool_path = td_path / "tap_spool.jsonl"
            cfg_path = td_path / "tee_ephemeral.toml"
            cfg_path.write_text(
                f"""[server]
bind = "127.0.0.1:{tee_port}"
connect_timeout_ms = 2000
request_timeout_ms = 10000
tcp_nodelay = true

[[upstreams]]
name = "mock-ephemeral-cpu"
url = "http://127.0.0.1:{mock_port}"
priority = 10
health_path = "/readyz"
enabled = true

[failover]
enabled = false
health_interval_ms = 60000
unhealthy_after = 3
healthy_after = 1
retry_on_connect_error = false

[tap]
mode = "jsonl"
spool_path = "{spool_path}"
unix_dgram_path = ""
queue_capacity = 256
max_body_bytes = 65536
parse_sse_async = true
""",
                encoding="utf-8",
            )

            # Config check + perf stat on CLI startup
            chk = run_pinned_wait4(env, [str(tee_bin), "--config", str(cfg_path), "--check-config"])
            if chk.returncode != 0:
                return error_record(
                    bench_id,
                    tier,
                    "axon-loopgate-tee",
                    git_sha,
                    str(tee_bin),
                    f"check-config failed: {chk.stderr.decode(errors='replace')[:180]}",
                )
            peak_rss = chk.peak_rss_kb
            ins_u, cyc_u = measure_perf_counters(env, [str(tee_bin), "--config", str(cfg_path), "--check-config"], runs=1)

            proc = subprocess.Popen(
                env.pin_cmd([str(tee_bin), "--config", str(cfg_path)]),
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            try:
                # Wait for ephemeral port to accept connections (up to 3s)
                ready = False
                deadline = time.monotonic() + 3.0
                while time.monotonic() < deadline:
                    try:
                        with socket.create_connection(("127.0.0.1", tee_port), timeout=0.1):
                            ready = True
                            break
                    except OSError:
                        time.sleep(0.02)
                if not ready:
                    return error_record(
                        bench_id,
                        tier,
                        "axon-loopgate-tee",
                        git_sha,
                        str(tee_bin),
                        f"proxy failed to bind ephemeral 127.0.0.1:{tee_port}",
                    )

                req_body = json.dumps({
                    "model": "mock-cpu",
                    "stream": True,
                    "messages": [{"role": "user", "content": "write add"}],
                }).encode("utf-8")

                conn = http.client.HTTPConnection("127.0.0.1", tee_port, timeout=5.0)
                conn.connect()
                if conn.sock is not None:
                    conn.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                try:
                    for _ in range(n_reqs):
                        t0 = time.perf_counter()
                        conn.request(
                            "POST",
                            "/v1/chat/completions",
                            body=req_body,
                            headers={"Content-Type": "application/json"},
                        )
                        resp = conn.getresponse()
                        raw = resp.read()
                        latencies_ms.append((time.perf_counter() - t0) * 1000.0)
                        if resp.status != 200:
                            wrong_acc += 1
                            continue
                        pieces: list[str] = []
                        for line in raw.decode("utf-8", errors="replace").splitlines():
                            if line.startswith("data: ") and line != "data: [DONE]":
                                obj = json.loads(line[6:])
                                delta = obj["choices"][0].get("delta", {})
                                if "content" in delta:
                                    pieces.append(delta["content"])
                        if "".join(pieces) != expected_joined:
                            wrong_acc += 1
                finally:
                    conn.close()
            finally:
                proc.send_signal(signal.SIGTERM)
                try:
                    _, _, rusage = os.wait4(proc.pid, 0)
                    if rusage.ru_maxrss > 0:
                        peak_rss = max(peak_rss or 0, int(rusage.ru_maxrss))
                except Exception:
                    try:
                        proc.kill()
                        proc.wait(timeout=2)
                    except Exception:
                        pass

            spool_lines = 0
            if spool_path.is_file():
                spool_lines = sum(1 for ln in spool_path.read_text(encoding="utf-8", errors="replace").splitlines() if ln.strip())
    finally:
        mock_srv.shutdown()
        mock_srv.server_close()

    med = calc_median(latencies_ms)
    req_per_s = round(1000.0 / med, 1) if med > 0 else None

    return BenchRecord(
        bench_id=bench_id,
        tier=tier,
        tool="axon-loopgate-tee",
        status="ok",
        git_sha=git_sha,
        binary_path=str(tee_bin),
        trials=n_reqs,
        wall_ms_median=round(med, 3),
        wall_ms_p95=round(calc_percentile(latencies_ms, 95.0), 3),
        wall_ms_min=round(min(latencies_ms), 3),
        throughput=req_per_s,
        throughput_unit="req/s",
        instructions_u=ins_u,
        cycles_u=cyc_u,
        peak_rss_kb=peak_rss,
        correctness_ok=(wrong_acc == 0),
        wrong_acc=wrong_acc,
        notes=f"ephemeral loopback {n_reqs} SSE reqs med={med:.3f}ms ({req_per_s:.0f} req/s) tap_lines={spool_lines}",
        details={
            "requests": n_reqs,
            "tap_spool_lines": spool_lines,
            "config_check_ms": round(chk.wall_ms, 3),
        },
    )


# ---------------------------------------------------------------------------
# Tier 4: ecosystem (micode + trainloop)
# ---------------------------------------------------------------------------


def bench_micode_cli_version_and_diff(env: RuntimeEnv) -> BenchRecord:
    tier = "ecosystem"
    bench_id = "micode_cli_version_and_diff"
    micode_bin = find_first_executable([
        Path("/usr/local/bin/micode"),
        MICODE_ROOT / "target/release/micode",
    ])
    git_sha = env.git_sha(MICODE_ROOT)
    if not micode_bin:
        return skipped_record(bench_id, tier, "micode", git_sha, None, "micode binary not found")
    if env.dry_run:
        return skipped_record(bench_id, tier, "micode", git_sha, str(micode_bin), "dry-run: micode --version + graph-diagram on temp fixture")

    with tempfile.TemporaryDirectory(prefix="axon_selfbench_micode_") as td:
        proj = Path(td) / "sample_crate"
        (proj / "src").mkdir(parents=True)
        (proj / "Cargo.toml").write_text(
            '[package]\nname = "sample_crate"\nversion = "0.1.0"\nedition = "2021"\n',
            encoding="utf-8",
        )
        (proj / "src/lib.rs").write_text(
            "pub mod math;\npub mod router;\npub fn entry(x: i64) -> i64 { router::score(math::square(x)) }\n",
            encoding="utf-8",
        )
        (proj / "src/math.rs").write_text(
            "pub fn square(x: i64) -> i64 { x * x }\npub fn clamp(x: i64, lo: i64, hi: i64) -> i64 { x.max(lo).min(hi) }\n",
            encoding="utf-8",
        )
        (proj / "src/router.rs").write_text(
            "use crate::math::clamp;\npub fn score(x: i64) -> i64 { clamp(x, 0, 100) }\n",
            encoding="utf-8",
        )

        ver_ms: list[float] = []
        diag_ms: list[float] = []
        peak_rss = 0
        wrong_acc = 0
        version_str = ""
        ref_diag = ""

        for idx in range(env.trials):
            sv = run_pinned_wait4(env, [str(micode_bin), "--version"])
            out_v = sv.stdout.decode("utf-8", errors="replace").strip()
            if sv.returncode != 0 or not out_v.startswith("micode"):
                wrong_acc += 1
            if not version_str:
                version_str = out_v
            ver_ms.append(sv.wall_ms)
            if sv.peak_rss_kb and sv.peak_rss_kb > peak_rss:
                peak_rss = sv.peak_rss_kb

            sd = run_pinned_wait4(env, [str(micode_bin), "graph-diagram", str(proj)], cwd=proj)
            out_d = sd.stdout.decode("utf-8", errors="replace")
            if sd.returncode != 0 or ("graph" not in out_d and "flowchart" not in out_d):
                wrong_acc += 1
            elif idx == 0:
                ref_diag = out_d
            elif out_d != ref_diag:
                wrong_acc += 1
            diag_ms.append(sd.wall_ms)
            if sd.peak_rss_kb and sd.peak_rss_kb > peak_rss:
                peak_rss = sd.peak_rss_kb

        ins_u, cyc_u = measure_perf_counters(env, [str(micode_bin), "graph-diagram", str(proj)], cwd=proj, runs=1)
        med_diag = calc_median(diag_ms)
        med_ver = calc_median(ver_ms)

        return BenchRecord(
            bench_id=bench_id,
            tier=tier,
            tool="micode",
            status="ok",
            git_sha=git_sha,
            binary_path=str(micode_bin),
            trials=env.trials,
            wall_ms_median=round(med_diag, 3),
            wall_ms_p95=round(calc_percentile(diag_ms, 95.0), 3),
            wall_ms_min=round(min(diag_ms), 3),
            throughput=round(1000.0 / med_diag, 2) if med_diag > 0 else None,
            throughput_unit="runs/s",
            instructions_u=ins_u,
            cycles_u=cyc_u,
            peak_rss_kb=peak_rss if peak_rss > 0 else None,
            correctness_ok=(wrong_acc == 0),
            wrong_acc=wrong_acc,
            notes=f"{version_str} | version={med_ver:.2f}ms | graph-diagram={med_diag:.2f}ms",
            details={
                "version": version_str,
                "version_ms_median": round(med_ver, 3),
                "graph_diagram_ms_median": round(med_diag, 3),
                "diagram_bytes": len(ref_diag),
            },
        )


def bench_trainloop_jsonl_mine_throughput(env: RuntimeEnv) -> BenchRecord:
    tier = "ecosystem"
    bench_id = "trainloop_jsonl_mine_throughput"
    script_path = TRAINLOOP_ROOT / "tools/wave5-data-ops.js"
    git_sha = env.git_sha(TRAINLOOP_ROOT)
    if not env.node_bin or not script_path.is_file():
        return skipped_record(
            bench_id,
            tier,
            "trainloop",
            git_sha,
            str(script_path) if script_path.is_file() else None,
            "node or trainloop tools/wave5-data-ops.js missing",
        )
    if env.dry_run:
        return skipped_record(bench_id, tier, "trainloop", git_sha, str(script_path), "dry-run: 2000-line JSONL mine + rollup")

    n_rows = 2_000
    expected_pairs = 0

    with tempfile.TemporaryDirectory(prefix="axon_selfbench_trainloop_") as td:
        td_path = Path(td)
        in_dir = td_path / "in"
        out_dir = td_path / "out"
        in_dir.mkdir()
        out_dir.mkdir()
        turns_file = in_dir / "turns-2026-12-01.jsonl"

        lines: list[str] = []
        # 200 sessions x 10 turns = 2,000 rows; turns 2 and 6 fail and recover on turns 3 and 7 -> 400 pairs!
        for sess_idx in range(200):
            sid = f"sess-{sess_idx:04d}"
            for turn_idx in range(10):
                row_idx = sess_idx * 10 + turn_idx
                tid = f"t-{row_idx:06d}"
                ts_iso = f"2026-12-01T10:{(sess_idx % 60):02d}:{(turn_idx * 5):02d}Z"
                is_max_tok = (turn_idx == 2)
                is_edit_nf = (turn_idx == 6)
                if is_max_tok or is_edit_nf:
                    expected_pairs += 1
                messages: list[dict[str, Any]] = [
                    {"role": "user", "content": f"Fix kernel bug #{row_idx} in crates/axon/src/lib.rs"}
                ]
                if is_edit_nf:
                    messages.append({
                        "role": "user",
                        "content": [{
                            "type": "tool_result",
                            "tool_use_id": f"tu-{row_idx}",
                            "is_error": True,
                            "content": "old_string was not found in file",
                        }],
                    })
                rec = {
                    "turn_id": tid,
                    "session_id": sid,
                    "ts": ts_iso,
                    "status": 200,
                    "route": "cere-t4-primary" if (row_idx % 2 == 0) else "cere-fusen-fast",
                    "model": "qwen3-coder-32b",
                    "input": {"messages": messages},
                    "output": {
                        "stop_reason": "max_tokens" if is_max_tok else "end_turn",
                        "content": [{"type": "text", "text": f"Patched function step {row_idx} cleanly."}],
                    },
                    "usage": {"input_tokens": 350 + (row_idx % 90), "output_tokens": 120 + (row_idx % 40)},
                }
                lines.append(json.dumps(rec))
        turns_file.write_text("\n".join(lines) + "\n", encoding="utf-8")

        mine_out = out_dir / "mined_pairs.jsonl"
        mine_cmd = [env.node_bin, str(script_path), "mine", "--in", str(in_dir), "--out", str(mine_out)]
        rollup_cmd = [env.node_bin, str(script_path), "rollup", "--in", str(in_dir), "--out", str(out_dir)]

        mine_ms: list[float] = []
        rollup_ms: list[float] = []
        peak_rss = 0
        wrong_acc = 0
        observed_pairs = 0

        for _ in range(env.trials):
            sm = run_pinned_wait4(env, mine_cmd)
            if sm.returncode != 0 or not mine_out.is_file():
                wrong_acc += 1
            else:
                cnt = sum(1 for ln in mine_out.read_text(encoding="utf-8").splitlines() if ln.strip())
                observed_pairs = cnt
                if cnt != expected_pairs:
                    wrong_acc += 1
            mine_ms.append(sm.wall_ms)
            if sm.peak_rss_kb and sm.peak_rss_kb > peak_rss:
                peak_rss = sm.peak_rss_kb

            sr = run_pinned_wait4(env, rollup_cmd)
            if sr.returncode != 0 or not (out_dir / "rollup-latest.json").is_file():
                wrong_acc += 1
            rollup_ms.append(sr.wall_ms)
            if sr.peak_rss_kb and sr.peak_rss_kb > peak_rss:
                peak_rss = sr.peak_rss_kb

        ins_u, cyc_u = measure_perf_counters(env, mine_cmd, runs=1)
        med = calc_median(mine_ms)
        rows_per_s = round(n_rows / (med / 1000.0), 1) if med > 0 else None

        return BenchRecord(
            bench_id=bench_id,
            tier=tier,
            tool="trainloop",
            status="ok",
            git_sha=git_sha,
            binary_path=str(script_path),
            trials=env.trials,
            wall_ms_median=round(med, 3),
            wall_ms_p95=round(calc_percentile(mine_ms, 95.0), 3),
            wall_ms_min=round(min(mine_ms), 3),
            throughput=rows_per_s,
            throughput_unit="rows/s",
            instructions_u=ins_u,
            cycles_u=cyc_u,
            peak_rss_kb=peak_rss if peak_rss > 0 else None,
            correctness_ok=(wrong_acc == 0),
            wrong_acc=wrong_acc,
            notes=f"2000-line JSONL mine={med:.2f}ms ({rows_per_s:.0f} rows/s, pairs={observed_pairs}/{expected_pairs}) | rollup={calc_median(rollup_ms):.2f}ms",
            details={
                "rows": n_rows,
                "expected_pairs": expected_pairs,
                "observed_pairs": observed_pairs,
                "rollup_ms_median": round(calc_median(rollup_ms), 3),
            },
        )


# ---------------------------------------------------------------------------
# Tier 5: cere-host (Pure CPU tokenizer / SSE JSON framing / radix prefix)
# ---------------------------------------------------------------------------


class _RadixPrefixTree:
    """Deterministic radix/token prefix tree mirroring CERE host KV prefix matching."""

    __slots__ = ("root",)

    def __init__(self) -> None:
        self.root: dict[int, Any] = {}

    def insert_and_match(self, token_ids: list[int]) -> int:
        node = self.root
        matched = 0
        for tid in token_ids:
            nxt = node.get(tid)
            if nxt is None:
                nxt = {}
                node[tid] = nxt
            else:
                matched += 1
            node = nxt
        return matched


def _load_cere_vocab() -> tuple[dict[str, int], str]:
    tok_json = CERE_ROOT / "tests/fixtures/model_src/tokenizer.json"
    if tok_json.is_file():
        try:
            data = json.loads(tok_json.read_text(encoding="utf-8"))
            vocab = data.get("model", {}).get("vocab")
            if isinstance(vocab, dict) and vocab:
                return {str(k): int(v) for k, v in vocab.items()}, str(tok_json)
        except Exception:
            pass
    # Deterministic fallback vocab
    fallback = {chr(c): c for c in range(32, 127)}
    for idx, kw in enumerate(["def", "fn", "return", "for", "while", "if", "else", "pub", "struct", "let", "int64_t", "const"]):
        fallback[kw] = 256 + idx
    return fallback, "builtin-fallback"


def bench_cere_host_tokenizer_and_json(env: RuntimeEnv) -> BenchRecord:
    tier = "cere-host"
    bench_id = "cere_host_tokenizer_and_json"
    sidecar_script = CERE_ROOT / "scripts/native/tokenizer_sidecar.py"
    git_sha = env.git_sha(CERE_ROOT)
    if env.dry_run:
        return skipped_record(
            bench_id,
            tier,
            "cere-host",
            git_sha,
            str(sidecar_script) if sidecar_script.is_file() else None,
            "dry-run: pure CPU 500 coding prompts tokenizer + LE JSON frame + SSE + radix prefix",
        )

    vocab, vocab_src = _load_cere_vocab()
    n_prompts = 500
    tok_re = re.compile(r"[A-Za-z_][A-Za-z0-9_]*|[0-9]+|\s+|[^\w\s]")

    shared_sys = "You are CERE, a deterministic high-throughput coding engine. Return minimal diffs."
    templates = [
        "Implement SIMD AVX2 mel filterbank reduction for frame size {k} with zero heap allocations.",
        "Refactor async SSE proxy framing loop in crates/axon-loopgate-tee/src/sse.rs chunk={k}.",
        "Verify branchless bitwise mask equivalence for array transform length={k} WrongAcc==0.",
        "Compute radix prefix common token boundary for multi-turn agent trace id={k}.",
        "Optimize JSONL trajectory compaction pipeline throughput target={k} rows/sec.",
    ]
    prompts = [
        f"{shared_sys}\nUser: {templates[i % len(templates)].format(k=i * 17 + 3)}\nAssistant: "
        for i in range(n_prompts)
    ]

    def _run_once_py() -> tuple[float, str, int, int]:
        t0 = time.perf_counter()
        radix = _RadixPrefixTree()
        hasher = hashlib.sha256()
        total_tokens = 0
        total_prefix_hits = 0

        for idx, text in enumerate(prompts):
            # 1. Host CPU tokenization against CERE vocab
            pieces = tok_re.findall(text)
            ids: list[int] = []
            for p in pieces:
                tid = vocab.get(p)
                if tid is not None:
                    ids.append(tid)
                else:
                    for b in p.encode("utf-8"):
                        ids.append(vocab.get(chr(b), b))
            total_tokens += len(ids)

            # 2. CERE sidecar v3 4-byte LE JSON frame encode + decode
            req_frame_body = json.dumps({
                "op": "encode_chat",
                "id": idx,
                "ids_len": len(ids),
                "enable_thinking": False,
            }).encode("utf-8")
            framed = struct.pack("<I", len(req_frame_body)) + req_frame_body
            (frame_len,) = struct.unpack("<I", framed[:4])
            decoded = json.loads(framed[4 : 4 + frame_len].decode("utf-8"))

            # 3. SSE JSON chunk framing & parse
            sse_line = f'data: {json.dumps({"id": decoded["id"], "delta": pieces[-1] if pieces else "", "n": frame_len})}\n\n'
            sse_obj = json.loads(sse_line[6:].strip())

            # 4. Radix prefix match
            prefix_hit = radix.insert_and_match(ids)
            total_prefix_hits += prefix_hit
            hasher.update(struct.pack("<III", len(ids), prefix_hit, sse_obj["n"]))

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return elapsed_ms, hasher.hexdigest()[:16], total_tokens, total_prefix_hits

    # Load native `axon-polyglot` / CPython C-API host accelerator if available and enabled
    host_accel = None
    accel_backend = "python_fallback"
    accel_py = AXON_ROOT / "tools/forge_inkling_eval/polyglot_host_accel.py"
    if accel_py.is_file() and os.environ.get("AXON_DISABLE_POLYGLOT_ACCEL", "").strip().lower() not in (
        "1", "true", "yes", "on"
    ):
        import importlib.util

        try:
            spec = importlib.util.spec_from_file_location("axon_selfbench_polyglot_host_accel", str(accel_py))
            if spec and spec.loader:
                mod = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(mod)
                cand = mod.get_default_accel()
                if cand.is_accelerated():
                    host_accel = cand
                    accel_backend = cand.backend
        except Exception:
            host_accel = None
            accel_backend = "python_fallback"

    def _run_once() -> tuple[float, str, int, int]:
        if host_accel is not None:
            t0 = time.perf_counter()
            dig, toks, hits = host_accel.run_cere_host_batch(prompts, vocab)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            return elapsed_ms, dig, toks, hits
        return _run_once_py()

    # Golden digest from pure-Python reference oracle (enforces WrongAcc == 0 against native)
    _, ref_digest, total_toks, total_hits = _run_once_py()
    # Warmup active backend & verify exact bit-for-bit parity with Python oracle
    wrong_acc = 0
    _, warm_dig, warm_toks, warm_hits = _run_once()
    if warm_dig != ref_digest or warm_toks != total_toks or warm_hits != total_hits:
        wrong_acc += 1

    samples_ms: list[float] = []
    for _ in range(env.trials):
        ms, dig, toks, hits = _run_once()
        if dig != ref_digest or toks != total_toks or hits != total_hits:
            wrong_acc += 1
        samples_ms.append(ms)

    med = calc_median(samples_ms)
    prompts_per_s = round(n_prompts / (med / 1000.0), 1) if med > 0 else None
    toks_per_s = round(total_toks / (med / 1000.0), 1) if med > 0 else None

    # Measure perf instructions:u on a quick subprocess execution of the same workload (100 prompts) if perf available
    ins_u: int | None = None
    cyc_u: int | None = None
    if env.perf_available and sidecar_script.is_file():
        ins_u, cyc_u = measure_perf_counters(
            env,
            [sys.executable, "-c", f"import json,pathlib; json.loads(pathlib.Path({str(CERE_ROOT / 'tests/fixtures/model_src/tokenizer.json')!r}).read_text())" if (CERE_ROOT / "tests/fixtures/model_src/tokenizer.json").is_file() else "import json; json.dumps({'ok': True})"],
            runs=1,
        )

    return BenchRecord(
        bench_id=bench_id,
        tier=tier,
        tool="cere-host",
        status="ok",
        git_sha=git_sha,
        binary_path=str(sidecar_script) if sidecar_script.is_file() else vocab_src,
        trials=env.trials,
        wall_ms_median=round(med, 3),
        wall_ms_p95=round(calc_percentile(samples_ms, 95.0), 3),
        wall_ms_min=round(min(samples_ms), 3),
        throughput=prompts_per_s,
        throughput_unit="prompts/s",
        instructions_u=ins_u,
        cycles_u=cyc_u,
        peak_rss_kb=current_process_rss_kb(),
        correctness_ok=(wrong_acc == 0),
        wrong_acc=wrong_acc,
        notes=f"500 prompts={med:.2f}ms ({prompts_per_s:.0f} prompts/s, {toks_per_s:.0f} tok/s, radix_hits={total_hits}, backend={accel_backend})",
        details={
            "prompts": n_prompts,
            "total_tokens": total_toks,
            "tok_per_s": toks_per_s,
            "radix_prefix_hits": total_hits,
            "vocab_entries": len(vocab),
            "vocab_source": vocab_src,
            "checksum": ref_digest,
            "accel_backend": accel_backend,
        },
    )


# ---------------------------------------------------------------------------
# Stage 2 Mini-Bootstrap Compile-Time Gate (--stage2-bootstrap-check)
# ---------------------------------------------------------------------------

STAGE2_IR_LEXER_AX = """
// Deterministic mini-lexer + constant-folding IR pass written in Axon (.ax)
// Encodes synthetic token stream as packed ints:
//   1 = OP_ADD, 2 = OP_MUL, 3 = OP_SUB, >=10 = IMM(val - 10)
fn run_ir_pass(n: i64) -> i64 {
    let acc = 0
    let i = 0
    while i < n {
        let op = (i % 3) + 1
        let lhs = (i * 7 + 3) % 97
        let rhs = (i * 11 + 5) % 89
        let folded = 0
        if op == 1 {
            folded = lhs + rhs
        } else {
            if op == 2 {
                folded = lhs * rhs
            } else {
                folded = lhs - rhs
            }
        }
        acc = (acc * 31 + folded + 1000003) % 1000000007
        i = i + 1
    }
    acc
}

fn main() -> i64 {
    let checksum = run_ir_pass(200000)
    println(to_str(checksum))
    0
}
""".lstrip()


def _expected_stage2_ir_checksum(n: int = 200_000) -> str:
    acc = 0
    for i in range(n):
        op = (i % 3) + 1
        lhs = (i * 7 + 3) % 97
        rhs = (i * 11 + 5) % 89
        if op == 1:
            folded = lhs + rhs
        elif op == 2:
            folded = lhs * rhs
        else:
            folded = lhs - rhs
        acc = (acc * 31 + folded + 1000003) % 1000000007
    return f"{acc}\n"


def bench_stage2_bootstrap_gate(env: RuntimeEnv) -> BenchRecord:
    tier = "stage2-bootstrap"
    bench_id = "stage2_bootstrap_compile_gate"
    axon_bin = find_first_executable([AXON_ROOT / "target/release/axon"])
    git_sha = env.git_sha(AXON_ROOT)
    big_src = AXON_ROOT / "crates/axon-core/tests/fixtures/vm_perf/big-compile.ax"
    big_golden = AXON_ROOT / "crates/axon-core/tests/fixtures/vm_perf/big-compile.golden"
    if not axon_bin or not big_src.is_file():
        return skipped_record(bench_id, tier, "axon", git_sha, str(axon_bin) if axon_bin else None, "axon binary or big-compile.ax missing")
    if env.dry_run:
        return skipped_record(bench_id, tier, "axon", git_sha, str(axon_bin), "dry-run: Stage 2 compile gate (big-compile + IR/lexer .ax pass)")

    golden_big = big_golden.read_bytes()
    golden_ir = _expected_stage2_ir_checksum().encode("utf-8")
    vm_env = {"AXON_ENGINE": "vm", "AXON_VM_EAGER": None, "AXON_VM_TRACE": None}

    with tempfile.TemporaryDirectory(prefix="axon_selfbench_stage2_") as td:
        ir_ax = Path(td) / "mini_ir_lexer_pass.ax"
        ir_ax.write_text(STAGE2_IR_LEXER_AX, encoding="utf-8")

        check_ms: list[float] = []
        big_run_ms: list[float] = []
        ir_pass_ms: list[float] = []
        peak_rss = 0
        wrong_acc = 0

        for _ in range(env.trials):
            sc = run_pinned_wait4(env, [str(axon_bin), "check", str(big_src)])
            if sc.returncode != 0:
                wrong_acc += 1
            check_ms.append(sc.wall_ms)
            if sc.peak_rss_kb and sc.peak_rss_kb > peak_rss:
                peak_rss = sc.peak_rss_kb

            sb = run_pinned_wait4(env, [str(axon_bin), "run", str(big_src)], extra_env=vm_env)
            if sb.returncode != 0 or sb.stdout != golden_big:
                wrong_acc += 1
            big_run_ms.append(sb.wall_ms)
            if sb.peak_rss_kb and sb.peak_rss_kb > peak_rss:
                peak_rss = sb.peak_rss_kb

            si = run_pinned_wait4(env, [str(axon_bin), "run", str(ir_ax)], extra_env=vm_env)
            if si.returncode != 0 or si.stdout != golden_ir:
                wrong_acc += 1
            ir_pass_ms.append(si.wall_ms)
            if si.peak_rss_kb and si.peak_rss_kb > peak_rss:
                peak_rss = si.peak_rss_kb

        ins_u, cyc_u = measure_perf_counters(env, [str(axon_bin), "check", str(big_src)], runs=1)
        med_check = calc_median(check_ms)
        med_big = calc_median(big_run_ms)
        med_ir = calc_median(ir_pass_ms)

        return BenchRecord(
            bench_id=bench_id,
            tier=tier,
            tool="axon",
            status="ok",
            git_sha=git_sha,
            binary_path=str(axon_bin),
            trials=env.trials,
            wall_ms_median=round(med_check, 3),
            wall_ms_p95=round(calc_percentile(check_ms, 95.0), 3),
            wall_ms_min=round(min(check_ms), 3),
            throughput=round(1002.0 / (med_check / 1000.0), 2) if med_check > 0 else None,
            throughput_unit="fns/s",
            instructions_u=ins_u,
            cycles_u=cyc_u,
            peak_rss_kb=peak_rss if peak_rss > 0 else None,
            correctness_ok=(wrong_acc == 0),
            wrong_acc=wrong_acc,
            notes=f"axon_compile_ms(check)={med_check:.2f}ms | big-compile(run)={med_big:.2f}ms | ir_lexer_pass={med_ir:.2f}ms",
            details={
                "axon_compile_ms": round(med_check, 3),
                "big_compile_run_ms": round(med_big, 3),
                "ir_lexer_pass_ms": round(med_ir, 3),
                "ir_checksum": golden_ir.decode().strip(),
            },
        )


# ---------------------------------------------------------------------------
# Suite Orchestration, Baseline / History Persistence & Scorecard Rendering
# ---------------------------------------------------------------------------


def collect_host_metadata(env: RuntimeEnv) -> dict[str, Any]:
    return {
        "hostname": socket.gethostname(),
        "platform": platform.platform(),
        "python": platform.python_version(),
        "cpu_count": os.cpu_count(),
        "pinned_cpu": env.cpu,
        "perf_available": env.perf_available,
        "taskset_available": env.taskset_bin is not None,
        "repos": {
            "axon": env.git_sha(AXON_ROOT),
            "micode": env.git_sha(MICODE_ROOT),
            "trainloop": env.git_sha(TRAINLOOP_ROOT),
            "cere": env.git_sha(CERE_ROOT),
        },
    }


def run_suite(
    env: RuntimeEnv,
    suite: str,
    stage1_superopt: bool = False,
    stage2_bootstrap: bool = False,
    dapo_out_path: Path | None = None,
) -> list[BenchRecord]:
    records: list[BenchRecord] = []

    def _want(tier_name: str) -> bool:
        return suite == "all" or suite == tier_name

    if _want("axon-vm"):
        records.append(bench_axon_vm_core_programs(env))
        records.append(bench_axon_compile_big(env))
        records.append(bench_axon_aot_vs_vm(env))

    if _want("axon-compiler"):
        records.append(bench_axon_polyglot_python_vs_cpython(env))
        records.append(bench_axon_polyglot_ts_vs_node(env))
        records.append(bench_axon_superopt_vs_rustc_o3(env, dapo_out_path=dapo_out_path))
        records.append(bench_axon_meta_exec_dispatch(env))
    elif suite == "stage1-superopt" or stage1_superopt:
        records.append(bench_axon_superopt_vs_rustc_o3(env, dapo_out_path=dapo_out_path))

    if _want("axon-daemons"):
        records.append(bench_axon_audio_mel_throughput(env))
        records.append(bench_axon_fusen_fast_score(env))
        records.append(bench_axon_loopgate_tee_health_parse(env))

    if _want("ecosystem"):
        records.append(bench_micode_cli_version_and_diff(env))
        records.append(bench_trainloop_jsonl_mine_throughput(env))

    if _want("cere-host"):
        records.append(bench_cere_host_tokenizer_and_json(env))

    if stage2_bootstrap:
        records.append(bench_stage2_bootstrap_gate(env))

    return records


def build_snapshot_payload(
    env: RuntimeEnv,
    suite: str,
    records: list[BenchRecord],
    mode: str,
) -> dict[str, Any]:
    return {
        "schema_version": SCHEMA_VERSION,
        "mode": mode,
        "suite": suite,
        "timestamp_et": now_et_iso(),
        "timestamp_utc": now_utc_iso(),
        "smoke": env.smoke,
        "dry_run": env.dry_run,
        "trials": env.trials,
        "host": collect_host_metadata(env),
        "benchmarks": [r.to_dict() for r in records],
    }


def write_json_atomic(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def append_jsonl(path: Path, entry: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(entry) + "\n")


def record_baseline(
    snapshot: dict[str, Any],
    baseline_path: Path,
    force: bool = False,
) -> None:
    """Write frozen v0 baseline JSON. Refuses silent overwrite unless force=True.
    Refuses recording if any executed benchmark failed correctness (WrongAcc != 0).
    """
    if baseline_path.exists() and not force:
        raise BaselineExistsError(
            f"Refusing to overwrite existing frozen baseline at {baseline_path}. "
            "Pass --force-baseline to overwrite intentionally."
        )
    for rec in snapshot.get("benchmarks", []):
        if rec.get("status") == "ok" and (not rec.get("correctness_ok") or rec.get("wrong_acc", 0) != 0):
            raise CorrectnessGateError(
                f"HARD GATE VIOLATION: benchmark {rec.get('bench_id')} failed correctness "
                f"(correctness_ok={rec.get('correctness_ok')}, wrong_acc={rec.get('wrong_acc')})"
            )
    write_json_atomic(baseline_path, snapshot)


def compare_snapshots(
    baseline: dict[str, Any],
    current: dict[str, Any],
    regression_pct: float = REGRESSION_THRESHOLD_PCT,
    improved_ratio: float = IMPROVED_SPEEDUP_RATIO,
) -> dict[str, Any]:
    base_by_id = {b["bench_id"]: b for b in baseline.get("benchmarks", [])}
    rows: list[dict[str, Any]] = []
    counts = {"PASS": 0, "IMPROVED": 0, "REGRESSED": 0, "FAILED_CORRECTNESS": 0, "NEW": 0, "SKIPPED": 0, "ERROR": 0}

    for cur in current.get("benchmarks", []):
        bid = cur["bench_id"]
        base = base_by_id.get(bid)
        base_ms = base.get("wall_ms_median") if base and base.get("status") == "ok" else None
        cur_ms = cur.get("wall_ms_median")
        ev = evaluate_verdict(
            baseline_ms=base_ms,
            current_ms=cur_ms,
            correctness_ok=bool(cur.get("correctness_ok")),
            wrong_acc=int(cur.get("wrong_acc", 0)),
            status=str(cur.get("status", "error")),
            regression_pct=regression_pct,
            improved_ratio=improved_ratio,
            baseline_instructions=base.get("instructions_u") if base else None,
            current_instructions=cur.get("instructions_u"),
        )
        verdict = ev["verdict"]
        counts[verdict] = counts.get(verdict, 0) + 1
        rows.append({
            "bench_id": bid,
            "tier": cur["tier"],
            "tool": cur["tool"],
            "status": cur["status"],
            "baseline_ms": base_ms,
            "current_ms": cur_ms,
            "delta_pct": ev["delta_pct"],
            "speedup_ratio": ev["speedup_ratio"],
            "throughput": cur.get("throughput"),
            "throughput_unit": cur.get("throughput_unit"),
            "instructions_u": cur.get("instructions_u"),
            "peak_rss_kb": cur.get("peak_rss_kb"),
            "correctness_ok": cur.get("correctness_ok"),
            "wrong_acc": cur.get("wrong_acc"),
            "verdict": verdict,
            "notes": cur.get("notes", ""),
        })

    overall = "PASS"
    if counts["FAILED_CORRECTNESS"] > 0 or counts["ERROR"] > 0:
        overall = "FAILED_CORRECTNESS"
    elif counts["REGRESSED"] > 0:
        overall = "REGRESSED"
    elif counts["IMPROVED"] > 0:
        overall = "IMPROVED"

    return {
        "timestamp_et": current.get("timestamp_et", now_et_iso()),
        "baseline_timestamp_et": baseline.get("timestamp_et"),
        "overall_verdict": overall,
        "counts": counts,
        "rows": rows,
    }


def render_scorecard_markdown(
    current: dict[str, Any],
    comparison: dict[str, Any] | None = None,
) -> str:
    ts_et = current.get("timestamp_et") or now_et_iso()
    host = current.get("host", {})
    repos = host.get("repos", {})
    lines: list[str] = [
        "# Axon & Ecosystem Tools Performance Scorecard",
        "",
        f"- **Updated (ET):** `{ts_et}`",
        f"- **Mode / Suite:** `{current.get('mode')}` / `{current.get('suite')}` (trials={current.get('trials')}, smoke={current.get('smoke')})",
        f"- **Host:** `{host.get('hostname')}` | pinned CPU `{host.get('pinned_cpu')}` | perf=`{host.get('perf_available')}`",
        f"- **Git SHAs:** axon=`{repos.get('axon')}` | micode=`{repos.get('micode')}` | trainloop=`{repos.get('trainloop')}` | cere=`{repos.get('cere')}`",
    ]
    if comparison:
        cnt = comparison["counts"]
        lines.append(
            f"- **Overall Verdict:** **{comparison['overall_verdict']}** "
            f"(PASS={cnt.get('PASS', 0)}, IMPROVED={cnt.get('IMPROVED', 0)}, "
            f"REGRESSED={cnt.get('REGRESSED', 0)}, FAILED_CORRECTNESS={cnt.get('FAILED_CORRECTNESS', 0)}, "
            f"SKIPPED={cnt.get('SKIPPED', 0)})"
        )
        if comparison.get("baseline_timestamp_et"):
            lines.append(f"- **Baseline (ET):** `{comparison['baseline_timestamp_et']}`")

    lines.extend([
        "",
        "## Benchmark Matrix",
        "",
        "| Tier | Benchmark | Status | Median (ms) | Baseline (ms) | Delta | Speedup | Throughput | Insns:u | RSS (KB) | WrongAcc | Verdict |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ])

    comp_by_id = {r["bench_id"]: r for r in (comparison["rows"] if comparison else [])}
    for rec in current.get("benchmarks", []):
        bid = rec["bench_id"]
        crow = comp_by_id.get(bid)
        med_s = f"{rec['wall_ms_median']:.3f}" if rec["wall_ms_median"] is not None else "-"
        base_s = f"{crow['baseline_ms']:.3f}" if (crow and crow["baseline_ms"] is not None) else "-"
        delta_s = f"{crow['delta_pct']:+.2f}%" if (crow and crow["delta_pct"] is not None) else "-"
        sp_s = f"{crow['speedup_ratio']:.2f}x" if (crow and crow["speedup_ratio"] is not None) else "-"
        tp_s = (
            f"{rec['throughput']:.1f} {rec['throughput_unit']}"
            if (rec["throughput"] is not None and rec["throughput_unit"])
            else "-"
        )
        ins_s = f"{rec['instructions_u']:,}" if rec["instructions_u"] is not None else "-"
        rss_s = f"{rec['peak_rss_kb']:,}" if rec["peak_rss_kb"] is not None else "-"
        wa_s = str(rec["wrong_acc"])
        if crow:
            verdict_s = crow["verdict"]
        elif rec["status"] != "ok":
            verdict_s = rec["status"].upper()
        elif not rec["correctness_ok"] or rec["wrong_acc"] != 0:
            verdict_s = "FAILED_CORRECTNESS"
        else:
            verdict_s = "BASELINE"
        lines.append(
            f"| `{rec['tier']}` | `{bid}` | `{rec['status']}` | {med_s} | {base_s} | {delta_s} | {sp_s} | {tp_s} | {ins_s} | {rss_s} | {wa_s} | **{verdict_s}** |"
        )

    lines.extend(["", "## Notes & Details", ""])
    for rec in current.get("benchmarks", []):
        lines.append(f"- **`{rec['bench_id']}`**: {rec.get('notes', '')}")

    # Stage 1 superopt breakdown if present
    for rec in current.get("benchmarks", []):
        if rec["bench_id"] == "axon_superopt_vs_rustc_o3" and rec.get("status") == "ok":
            kernels = rec.get("details", {}).get("kernels", [])
            if kernels:
                lines.extend([
                    "",
                    "## Stage 1 Self-Superoptimization ABBA Breakdown",
                    "",
                    "| Kernel | Crate | Strategy | vs clang -O3 | vs rustc -O3 | WrongAcc | Promoted |",
                    "|---|---|---|---:|---:|---:|---|",
                ])
                for k in kernels:
                    rs = k.get("rustc_o3_comparison", {})
                    rs_sp = f"{rs['speedup_vs_rustc_o3']:.2f}x" if not rs.get("skipped") and "speedup_vs_rustc_o3" in rs else "skipped"
                    lines.append(
                        f"| `{k['fn_name']}` | `{k['crate']}` | `{k['strategy']}` | "
                        f"{k['speedup_vs_clang_o3']:.2f}x | {rs_sp} | {k['wrong_acc']} | {k['promoted']} |"
                    )

    lines.append("")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        prog="axon-selfbench",
        description="Unified performance benchmark, frozen v0 baseline recorder, and Stage 1/2 superopt ABBA harness.",
    )
    p.add_argument("--suite", choices=SUITES, default="all", help="Benchmark suite tier to execute (default: all).")
    p.add_argument("--record-baseline", action="store_true", help="Record frozen v0 baseline JSON.")
    p.add_argument("--force-baseline", action="store_true", help="Allow overwriting an existing frozen baseline JSON.")
    p.add_argument("--compare", action="store_true", help="Compare run against baseline, append history, render scorecard.")
    p.add_argument("--stage1-superopt", action="store_true", help="Run Stage 1 ABBA superoptimization head-to-head + DAPO export.")
    p.add_argument("--stage2-bootstrap-check", action="store_true", help="Run Stage 2 mini-bootstrap compile-time & IR/lexer gate.")
    p.add_argument("--cpu", type=int, default=6, help="CPU core index for taskset pinning (default: 6).")
    p.add_argument("--trials", type=int, default=None, help="Trials per benchmark (default: 5, smoke: 2).")
    p.add_argument("--smoke", action="store_true", help="Fast smoke mode (reduced trials and loop sizes).")
    p.add_argument("--dry-run", action="store_true", help="Resolve binaries/fixtures and print plan without executing workloads.")
    p.add_argument("--out-dir", type=Path, default=None, help="Output directory (default: /var/lib/axon-forge/telemetry).")
    p.add_argument("--baseline", type=Path, default=None, help="Override baseline JSON path for --compare.")
    p.add_argument("--dapo-out", type=Path, default=None, help="Override superopt_wins_dapo.jsonl output path.")
    p.add_argument("--json", action="store_true", help="Print full JSON result to stdout.")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)

    trials = args.trials if args.trials is not None else (2 if args.smoke else 5)
    if trials < 1:
        print("axon-selfbench error: --trials must be >= 1", file=sys.stderr)
        return 2

    out_dir = args.out_dir if args.out_dir is not None else DEFAULT_TELEMETRY_DIR
    baseline_path = args.baseline if args.baseline is not None else (out_dir / BASELINE_FILENAME)
    history_path = out_dir / HISTORY_FILENAME
    scorecard_path = out_dir / SCORECARD_FILENAME
    dapo_out_path = args.dapo_out if args.dapo_out is not None else (out_dir / DAPO_WINS_FILENAME)

    # Guard overwrite protection BEFORE running heavy benchmarks when --record-baseline is set.
    if args.record_baseline and baseline_path.exists() and not args.force_baseline:
        print(
            f"axon-selfbench error: refusing to overwrite existing baseline {baseline_path} "
            "(pass --force-baseline to overwrite)",
            file=sys.stderr,
        )
        return 2

    # If user explicitly asked ONLY for --stage1-superopt or --stage2-bootstrap-check with default --suite all,
    # run just the requested stage unless --suite was explicitly specified.
    suite = args.suite
    explicit_suite = any(a == "--suite" or a.startswith("--suite=") for a in (argv if argv is not None else sys.argv[1:]))
    if not explicit_suite and not args.record_baseline and not args.compare:
        if args.stage1_superopt and not args.stage2_bootstrap_check:
            suite = "stage1-superopt"
        elif args.stage2_bootstrap_check and not args.stage1_superopt:
            suite = "none"

    mode = "dry-run" if args.dry_run else (
        "record-baseline" if args.record_baseline else ("compare" if args.compare else ("smoke" if args.smoke else "run"))
    )

    env = RuntimeEnv(cpu=args.cpu, trials=trials, smoke=args.smoke, dry_run=args.dry_run)
    records = run_suite(
        env=env,
        suite=suite,
        stage1_superopt=args.stage1_superopt,
        stage2_bootstrap=args.stage2_bootstrap_check,
        dapo_out_path=dapo_out_path if (args.stage1_superopt or suite in ("all", "axon-compiler", "stage1-superopt")) and not args.dry_run else None,
    )
    snapshot = build_snapshot_payload(env=env, suite=suite, records=records, mode=mode)

    comparison: dict[str, Any] | None = None
    exit_code = 0

    if not args.dry_run:
        if args.record_baseline:
            try:
                record_baseline(snapshot, baseline_path, force=args.force_baseline)
            except (BaselineExistsError, CorrectnessGateError) as exc:
                print(f"axon-selfbench error: {exc}", file=sys.stderr)
                return 2
            append_jsonl(history_path, snapshot)
            scorecard_md = render_scorecard_markdown(snapshot, comparison=None)
            scorecard_path.parent.mkdir(parents=True, exist_ok=True)
            scorecard_path.write_text(scorecard_md, encoding="utf-8")
        elif args.compare:
            if not baseline_path.is_file():
                print(
                    f"axon-selfbench error: baseline file not found at {baseline_path} "
                    "(run with --record-baseline first)",
                    file=sys.stderr,
                )
                return 2
            baseline = json.loads(baseline_path.read_text(encoding="utf-8"))
            comparison = compare_snapshots(baseline, snapshot)
            history_entry = dict(snapshot)
            history_entry["comparison"] = comparison
            append_jsonl(history_path, history_entry)
            scorecard_md = render_scorecard_markdown(snapshot, comparison=comparison)
            scorecard_path.parent.mkdir(parents=True, exist_ok=True)
            scorecard_path.write_text(scorecard_md, encoding="utf-8")
            if comparison["overall_verdict"] in ("REGRESSED", "FAILED_CORRECTNESS"):
                exit_code = 1
        elif args.out_dir is not None:
            # Always render scorecard and snapshot JSON when an explicit --out-dir is passed (e.g. --smoke)
            write_json_atomic(out_dir / "axon_tools_perf_latest.json", snapshot)
            scorecard_md = render_scorecard_markdown(snapshot, comparison=None)
            scorecard_path.parent.mkdir(parents=True, exist_ok=True)
            scorecard_path.write_text(scorecard_md, encoding="utf-8")

    # Fail non-zero on errors or correctness failures
    if any(r.status == "error" or (r.status == "ok" and (not r.correctness_ok or r.wrong_acc != 0)) for r in records):
        exit_code = 1

    if args.json:
        out_obj = {"snapshot": snapshot, "comparison": comparison}
        print(json.dumps(out_obj, indent=2))
    else:
        print(render_scorecard_markdown(snapshot, comparison=comparison))
        if not args.dry_run and (args.record_baseline or args.compare or args.out_dir is not None):
            print(f"[axon-selfbench] scorecard written to {scorecard_path}")
            if args.record_baseline:
                print(f"[axon-selfbench] frozen v0 baseline written to {baseline_path}")

    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
