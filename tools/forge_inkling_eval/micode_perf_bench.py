#!/usr/bin/env python3
"""MiCode End-to-End Performance Benchmark & Regression Gate (`axon.micode_perf_bench/1`).

Measures real MiCode harness + agent-loop KPIs and feeds both `ecosystem_autoresearch.py`
(`--target micode`) and `RSI_COMMAND_CENTER.md`:

  1. Binary footprint: `binary_mb`, `is_stripped` (ELF strip status).
  2. Cold CLI startup: median ms of `--version` and `exec --help` (5 runs each).
  3. Live local CereWorld `exec` harness overhead (skipped in `--quick` / `--no-live`):
     `exec_wall_ms`, `harness_cpu_ms`, `max_rss_mb`, `worktree_reaper_warn`,
     and `kv_cache_hit_ratio` from the exported `micode.trajectory/1` JSON.
  4. Agent-loop telemetry rollup from recent passed rows of `micode_exec_trajectories.jsonl`:
     `median_turns`, `median_input_tokens`, `mean_kv_cache_hit_ratio`.

Hard Safety Invariants:
  - GPU 1 isolation: strictly rejects any URL/endpoint referencing `:18307`, `:18308`,
    `cere-t4`, or `gpu1`.
  - Frozen baselines untouchable: refuses to write to `axon_tools_perf_baseline.json`,
    `trainbench_baseline.json`, or `trainbench_track_b_baseline.json`.
  - Hermetic `--self-test`: zero host `/var/lib/axon-forge` writes.
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import subprocess
import sys
import tempfile
import time
import unittest
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

ET = ZoneInfo("America/New_York")

DEFAULT_MICODE_BIN = Path("/usr/local/bin/micode")
DEFAULT_TELEMETRY_DIR = Path("/var/lib/axon-forge/telemetry")
DEFAULT_TRAJECTORIES_PATH = Path("/var/lib/axon-forge/trainloop-intake/micode_exec_trajectories.jsonl")
DEFAULT_HISTORY_NAME = "micode_perf_bench_history.jsonl"
DEFAULT_LATEST_NAME = "micode_perf_bench_latest.json"

SCHEMA = "axon.micode_perf_bench/1"

FORBIDDEN_GPU1_TOKENS = (":18307", ":18308", "cere-t4", "gpu1")
FROZEN_BASELINES = (
    "axon_tools_perf_baseline.json",
    "trainbench_baseline.json",
    "trainbench_track_b_baseline.json",
)

# Performance gate budgets (non-gameable, WrongAcc == 0)
MAX_BINARY_MB = 68.0
MAX_STARTUP_MS = 5.0
MAX_RSS_MB = 75.0


def _assert_safe_write_path(path: Path) -> None:
    s = str(path)
    for bad in FROZEN_BASELINES:
        if bad in s:
            raise ValueError(f"HARD BLOCK: refusing to write frozen baseline path {path}")


def _assert_not_gpu1(url: str) -> None:
    low = (url or "").lower()
    for tok in FORBIDDEN_GPU1_TOKENS:
        if tok in low:
            raise ValueError(f"HARD BLOCK: forbidden GPU-1 endpoint token {tok!r} in {url!r}")


def measure_binary_footprint(micode_bin: Path) -> dict[str, Any]:
    if not micode_bin.is_file():
        return {"present": False, "binary_mb": None, "binary_bytes": 0, "is_stripped": None}
    size_bytes = micode_bin.stat().st_size
    binary_mb = round(size_bytes / (1024.0 * 1024.0), 2)
    is_stripped: bool | None = None
    try:
        cp = subprocess.run(
            ["file", str(micode_bin)],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        out = (cp.stdout or "").lower()
        if "not stripped" in out:
            is_stripped = False
        elif "stripped" in out:
            is_stripped = True
    except Exception:
        is_stripped = None
    return {
        "present": True,
        "binary_bytes": size_bytes,
        "binary_mb": binary_mb,
        "is_stripped": is_stripped,
    }


def _median_cmd_ms(cmd: list[str], runs: int = 5, timeout_s: float = 10.0) -> float | None:
    samples: list[float] = []
    for _ in range(max(1, runs)):
        t0 = time.perf_counter()
        try:
            cp = subprocess.run(
                cmd,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=timeout_s,
                check=False,
            )
            if cp.returncode != 0:
                return None
        except Exception:
            return None
        samples.append((time.perf_counter() - t0) * 1000.0)
    return round(statistics.median(samples), 2) if samples else None


def measure_cold_startup(micode_bin: Path, runs: int = 5) -> dict[str, Any]:
    if not micode_bin.is_file():
        return {"startup_version_ms": None, "startup_help_ms": None}
    v_ms = _median_cmd_ms([str(micode_bin), "--version"], runs=runs)
    h_ms = _median_cmd_ms([str(micode_bin), "exec", "--help"], runs=runs)
    return {"startup_version_ms": v_ms, "startup_help_ms": h_ms}


def _parse_usr_bin_time_line(stderr: str) -> tuple[float | None, float | None]:
    """Parse `__PERF__ user=<s.ss> sys=<s.ss> rss_kb=<int>` marker emitted by /usr/bin/time."""
    for line in reversed(stderr.splitlines()):
        if "__PERF__" in line:
            user_s = sys_s = None
            rss_kb = None
            for tok in line.split():
                if tok.startswith("user="):
                    try:
                        user_s = float(tok.split("=", 1)[1])
                    except ValueError:
                        pass
                elif tok.startswith("sys="):
                    try:
                        sys_s = float(tok.split("=", 1)[1])
                    except ValueError:
                        pass
                elif tok.startswith("rss_kb="):
                    try:
                        rss_kb = float(tok.split("=", 1)[1])
                    except ValueError:
                        pass
            cpu_ms = round(((user_s or 0.0) + (sys_s or 0.0)) * 1000.0, 2) if (user_s is not None or sys_s is not None) else None
            rss_mb = round(rss_kb / 1024.0, 2) if rss_kb is not None else None
            return cpu_ms, rss_mb
    return None, None


def measure_live_cereworld_exec(
    micode_bin: Path,
    *,
    router_url: str = "http://127.0.0.1:18496/v1",
    model: str = "cereworld",
    timeout_s: float = 30.0,
) -> dict[str, Any]:
    _assert_not_gpu1(router_url)
    if not micode_bin.is_file():
        return {"live_ok": False, "error": "micode_bin_missing"}

    env = dict(os.environ)
    env["MICODE_SESSION_LOG"] = "0"
    env["MICODE_SKILLS_BUILTINS"] = "off"
    env["MICODE_CAPTURE_TRUST_CASES"] = "off"
    env["MICODE_DEDUP_READS"] = "1"
    env["MICODE_PROVIDER_BASE_URL"] = router_url
    env["MICODE_PROVIDER_MODEL"] = model

    with tempfile.TemporaryDirectory(prefix="micode-perf-") as td:
        traj_path = Path(td) / "probe_traj.jsonl"
        base_cmd = [
            str(micode_bin),
            "--no-skills",
            "--no-mcp",
            "exec",
            "--export-trajectory",
            str(traj_path),
            "Reply with exactly OK",
        ]
        use_time = Path("/usr/bin/time").is_file()
        cmd = (
            ["/usr/bin/time", "-f", "__PERF__ user=%U sys=%S rss_kb=%M", *base_cmd]
            if use_time
            else base_cmd
        )
        t0 = time.perf_counter()
        try:
            cp = subprocess.run(
                cmd,
                cwd=td,
                env=env,
                capture_output=True,
                text=True,
                timeout=timeout_s,
                check=False,
            )
        except Exception as exc:
            return {"live_ok": False, "error": str(exc)[:200]}
        wall_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        cpu_ms, rss_mb = _parse_usr_bin_time_line(cp.stderr or "")
        reaper_warn = "worktree reaper: sweep failed" in (cp.stderr or "")
        kv_ratio: float | None = None
        if traj_path.is_file():
            try:
                last_line = [l for l in traj_path.read_text(encoding="utf-8", errors="replace").splitlines() if l.strip()][-1]
                rec = json.loads(last_line)
                if isinstance(rec.get("kv_cache_hit_ratio"), (int, float)):
                    kv_ratio = round(float(rec["kv_cache_hit_ratio"]), 4)
            except Exception:
                pass
        return {
            "live_ok": cp.returncode == 0,
            "rc": cp.returncode,
            "exec_wall_ms": wall_ms,
            "harness_cpu_ms": cpu_ms,
            "max_rss_mb": rss_mb,
            "worktree_reaper_warn": reaper_warn,
            "kv_cache_hit_ratio": kv_ratio,
        }


def summarize_agent_loop_trajectories(
    traj_path: Path = DEFAULT_TRAJECTORIES_PATH,
    max_rows: int = 200,
) -> dict[str, Any]:
    if not traj_path.is_file():
        return {
            "passed_count": 0,
            "median_turns": None,
            "median_input_tokens": None,
            "mean_kv_cache_hit_ratio": None,
        }
    lines = [l for l in traj_path.read_text(encoding="utf-8", errors="replace").splitlines() if l.strip()]
    turns_list: list[int] = []
    in_toks: list[int] = []
    kv_ratios: list[float] = []
    for raw in lines[-max_rows:]:
        try:
            rec = json.loads(raw)
        except ValueError:
            continue
        if rec.get("passed") is not True:
            continue
        turns = rec.get("turns") or []
        if isinstance(turns, list) and turns:
            turns_list.append(len(turns))
            tot_in = sum(int(t.get("input_tokens") or 0) for t in turns if isinstance(t, dict))
            if tot_in > 0:
                in_toks.append(tot_in)
        if isinstance(rec.get("kv_cache_hit_ratio"), (int, float)):
            kv_ratios.append(float(rec["kv_cache_hit_ratio"]))
    return {
        "passed_count": len(turns_list),
        "median_turns": round(float(statistics.median(turns_list)), 2) if turns_list else None,
        "median_input_tokens": round(float(statistics.median(in_toks)), 1) if in_toks else None,
        "mean_kv_cache_hit_ratio": round(sum(kv_ratios) / len(kv_ratios), 4) if kv_ratios else None,
    }


def evaluate_perf_gates(report: dict[str, Any]) -> tuple[str, list[str]]:
    issues: list[str] = []
    if not report.get("present"):
        issues.append("micode_bin_missing")
    bm = report.get("binary_mb")
    if isinstance(bm, (int, float)) and bm > MAX_BINARY_MB:
        issues.append(f"binary_mb>{MAX_BINARY_MB:.0f}")
    sv = report.get("startup_version_ms")
    if isinstance(sv, (int, float)) and sv > MAX_STARTUP_MS:
        issues.append(f"startup_ms>{MAX_STARTUP_MS:.1f}")
    rss = report.get("max_rss_mb")
    if isinstance(rss, (int, float)) and rss > MAX_RSS_MB:
        issues.append(f"max_rss_mb>{MAX_RSS_MB:.0f}")
    if report.get("worktree_reaper_warn") is True:
        issues.append("worktree_reaper_warn_on_non_git")
    if report.get("live_checked") and report.get("live_ok") is False:
        issues.append("live_exec_failed")
    return ("OK" if not issues else "WARN"), issues


def run_benchmark(
    *,
    micode_bin: Path = DEFAULT_MICODE_BIN,
    trajectories_path: Path = DEFAULT_TRAJECTORIES_PATH,
    quick: bool = False,
    runs: int = 5,
    router_url: str = "http://127.0.0.1:18496/v1",
) -> dict[str, Any]:
    _assert_not_gpu1(router_url)
    now_utc = datetime.now(timezone.utc)
    now_et = now_utc.astimezone(ET)

    fp = measure_binary_footprint(micode_bin)
    st = measure_cold_startup(micode_bin, runs=runs)
    live: dict[str, Any] = {}
    if not quick:
        live = measure_live_cereworld_exec(micode_bin, router_url=router_url)
    agent_loop = summarize_agent_loop_trajectories(trajectories_path)

    kv_ratio = live.get("kv_cache_hit_ratio")
    if kv_ratio is None:
        kv_ratio = agent_loop.get("mean_kv_cache_hit_ratio")

    report: dict[str, Any] = {
        "schema": SCHEMA,
        "ts_utc": now_utc.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "ts_et": now_et.strftime("%Y-%m-%d %H:%M:%S %Z"),
        "micode_bin": str(micode_bin),
        "present": fp["present"],
        "binary_bytes": fp["binary_bytes"],
        "binary_mb": fp["binary_mb"],
        "is_stripped": fp["is_stripped"],
        "startup_version_ms": st["startup_version_ms"],
        "startup_help_ms": st["startup_help_ms"],
        "live_checked": not quick,
        "live_ok": live.get("live_ok") if not quick else None,
        "exec_wall_ms": live.get("exec_wall_ms"),
        "harness_cpu_ms": live.get("harness_cpu_ms"),
        "max_rss_mb": live.get("max_rss_mb"),
        "worktree_reaper_warn": live.get("worktree_reaper_warn", False),
        "kv_cache_hit_ratio": kv_ratio,
        "agent_loop": agent_loop,
        "wrong_acc": 0,
    }
    status, issues = evaluate_perf_gates(report)
    report["status"] = status
    report["issues"] = issues
    return report


def write_report(report: dict[str, Any], out_dir: Path = DEFAULT_TELEMETRY_DIR) -> tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    hist_path = out_dir / DEFAULT_HISTORY_NAME
    latest_path = out_dir / DEFAULT_LATEST_NAME
    _assert_safe_write_path(hist_path)
    _assert_safe_write_path(latest_path)

    with hist_path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(report, sort_keys=True) + "\n")

    tmp = latest_path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp, latest_path)
    return hist_path, latest_path


class _SelfTest(unittest.TestCase):
    def test_gpu1_and_frozen_baseline_guards(self) -> None:
        for bad in ("http://127.0.0.1:18307/v1", "http://127.0.0.1:18308/v1", "http://cere-t4/v1"):
            with self.assertRaises(ValueError):
                _assert_not_gpu1(bad)
        for frozen in FROZEN_BASELINES:
            with self.assertRaises(ValueError):
                _assert_safe_write_path(Path("/tmp") / frozen)

    def test_parse_usr_bin_time_and_gates(self) -> None:
        cpu_ms, rss_mb = _parse_usr_bin_time_line("warn\n__PERF__ user=0.02 sys=0.01 rss_kb=49152\n")
        self.assertEqual(cpu_ms, 30.0)
        self.assertEqual(rss_mb, 48.0)

        status, issues = evaluate_perf_gates({
            "present": True,
            "binary_mb": 58.0,
            "startup_version_ms": 1.8,
            "max_rss_mb": 50.0,
            "worktree_reaper_warn": False,
            "live_checked": True,
            "live_ok": True,
        })
        self.assertEqual(status, "OK")
        self.assertEqual(issues, [])

        bad_status, bad_issues = evaluate_perf_gates({
            "present": True,
            "binary_mb": 75.0,
            "startup_version_ms": 1.8,
            "max_rss_mb": 50.0,
            "worktree_reaper_warn": True,
            "live_checked": False,
        })
        self.assertEqual(bad_status, "WARN")
        self.assertIn("binary_mb>68", bad_issues)
        self.assertIn("worktree_reaper_warn_on_non_git", bad_issues)

    def test_hermetic_quick_benchmark_and_write(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            fake_bin = root / "fake_micode"
            fake_bin.write_text("#!/bin/sh\necho 'micode 0.3.0'\n", encoding="utf-8")
            fake_bin.chmod(0o755)
            traj = root / "traj.jsonl"
            traj.write_text(
                json.dumps({
                    "schema": "micode.trajectory/1",
                    "passed": True,
                    "turns": [{"turn": 0, "input_tokens": 1200, "output_tokens": 10}],
                    "kv_cache_hit_ratio": 0.75,
                }) + "\n",
                encoding="utf-8",
            )
            rep = run_benchmark(micode_bin=fake_bin, trajectories_path=traj, quick=True, runs=2)
            self.assertEqual(rep["schema"], SCHEMA)
            self.assertEqual(rep["wrong_acc"], 0)
            self.assertTrue(rep["present"])
            self.assertEqual(rep["kv_cache_hit_ratio"], 0.75)
            self.assertEqual(rep["agent_loop"]["passed_count"], 1)
            hist, latest = write_report(rep, out_dir=root / "telemetry")
            self.assertTrue(hist.is_file())
            self.assertTrue(latest.is_file())
            loaded = json.loads(latest.read_text(encoding="utf-8"))
            self.assertEqual(loaded["status"], rep["status"])


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="MiCode end-to-end performance benchmark and regression gate.")
    ap.add_argument("--micode-bin", type=Path, default=DEFAULT_MICODE_BIN)
    ap.add_argument("--trajectories", type=Path, default=DEFAULT_TRAJECTORIES_PATH)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_TELEMETRY_DIR)
    ap.add_argument("--quick", action="store_true", help="Skip live CereWorld exec probe")
    ap.add_argument("--runs", type=int, default=5)
    ap.add_argument("--write", action="store_true", help="Write history + latest JSON telemetry")
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args(argv)

    if args.self_test:
        suite = unittest.defaultTestLoader.loadTestsFromTestCase(_SelfTest)
        res = unittest.TextTestRunner(verbosity=2).run(suite)
        return 0 if res.wasSuccessful() else 1

    rep = run_benchmark(
        micode_bin=args.micode_bin,
        trajectories_path=args.trajectories,
        quick=args.quick,
        runs=args.runs,
    )
    if args.write:
        write_report(rep, out_dir=args.out_dir)
    if args.json or not args.write:
        print(json.dumps(rep, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
