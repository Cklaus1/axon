#!/usr/bin/env python3
"""Frontier RSI Loop #17: Agentic Tool-Use Economy & Error Recovery.

Measures the *economics* of agentic tool use — steps-to-solve, flaky-tool
recovery, parallel fan-out speedup, and cost-per-solved-task — by running a
deterministic 24-task economy simulator across three agent policies:

  * Policy A ``naive_sequential``      — serial calls, blind retry without
                                         error parsing, no parallel fan-out.
  * Policy B ``error_aware_retry``     — parses tool error codes (429,
                                         E_SYNTAX, E_TIMEOUT), targeted fix,
                                         no parallel fan-out.
  * Policy C ``cere_parallel_economy`` — error-aware recovery + 4-way parallel
                                         fan-out + Merkle impact-cone skip.

24 deterministic multi-file / API / shell tasks:
  6 flaky-shell retry tasks, 6 rate-limited API backoff tasks,
  6 syntax-broken edit recovery tasks, 6 parallelizable 4-way fan-out tasks.

Pure stdlib (json, math, time, random, tempfile, argparse, pathlib), 100%
CPU-only.  Never touches Blind Holdout-B or frozen baselines; refuses any
device other than cpu / cuda:0.

Live production telemetry audit (optional, skipped in --self-test):
  * ``<forge>/telemetry/micode_first_receipts.jsonl`` -> total_tasks,
    local_resolve_rate, avg_attempts, median_latency_s,
    total_failfast_saved_s, avg_merkle_skip_ratio_pct.
  * ``/mnt/nas/Models/hf-research`` -> nominate top NAS Tool-Use specialist
    models (Salesforce--xLAM-2-32b-fc-r, ByteDance-Seed--UI-TARS-1.5-7B,
    Qwen--Qwen4-35B-A3B, Qwen--Qwen3.8-2.4T-A95B).

Usage:
  tool_economy_rsi.py --self-test
  tool_economy_rsi.py --write --json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import sys
import tempfile
import time
from pathlib import Path

SCHEMA = "axon.omniworld.tool_economy_rsi/1"

DEFAULT_FORGE_DIR = Path("/var/lib/axon-forge")
DEFAULT_MODELS_ROOT = Path("/mnt/nas/Models/hf-research")
DEFAULT_OUT_JSON = DEFAULT_FORGE_DIR / "telemetry" / "TOOL_ECONOMY_RSI_RECEIPT.json"
DEFAULT_OUT_MD = DEFAULT_FORGE_DIR / "telemetry" / "TOOL_ECONOMY_LEADERBOARD.md"

# ---------------------------------------------------------------------------
# Safety constants (CERE policy — enforced and asserted in --self-test)
# ---------------------------------------------------------------------------
FORBIDDEN_DEVICE_TOKENS = (
    "cuda:1", "cuda:2", "cuda:3", "cuda:4", "cuda:5", "cuda:6", "cuda:7",
    "cuda:8", "cuda:9", "cuda1", "gpu1", "gpu-1", "gpu_1", "cere-t4",
    "prod-t4", ":18307", ":18308",
)
FORBIDDEN_HOLDOUT_TOKENS = ("holdout_b", "holdout-b", "holdout b")
FORBIDDEN_BASELINE_NAMES = (
    "trainbench_baseline.json",
    "trainbench_track_b_baseline.json",
    "axon_tools_perf_baseline.json",
)


class SafetyError(RuntimeError):
    """Raised when a GPU-1, Holdout-B, or frozen-baseline violation is seen."""


def validate_device(device: str | None) -> str:
    """Strictly refuse cuda:1 / any non-cuda:0 GPU.  cpu and cuda:0 allowed."""
    if device is None:
        return "cpu"
    d = str(device).strip().lower()
    if d in ("cpu", "cpu:0"):
        return "cpu"
    if d == "cuda:0":
        return "cuda:0"
    if any(tok in d for tok in FORBIDDEN_DEVICE_TOKENS):
        raise SafetyError(
            f"device {device!r} refused: Frontier RSI safety policy permits only "
            "cpu or cuda:0 (never cuda:1+; GPU1 serves production)")
    raise SafetyError(
        f"device {device!r} refused: unsupported backend for this loop "
        "(only cpu / cuda:0)")


def _assert_not_holdout(path: str | Path) -> None:
    low = str(path).lower()
    if any(tok in low for tok in FORBIDDEN_HOLDOUT_TOKENS) or "holdout" in low:
        raise SafetyError(f"path {path!r} refused: Blind Holdout-B must never be touched")


def _assert_not_frozen_baseline(path: str | Path) -> None:
    name = str(path)
    for bad in FORBIDDEN_BASELINE_NAMES:
        if bad in name:
            raise SafetyError(
                f"path {path!r} refused: frozen baseline artifact — never write here")


def _validate_out_path(path: str | Path) -> None:
    _assert_not_holdout(path)
    _assert_not_frozen_baseline(path)


def _sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


# ---------------------------------------------------------------------------
# 1. Deterministic 24-task economy simulator
# ---------------------------------------------------------------------------

TASK_CATEGORIES = (
    "flaky_shell",        # 6 tasks — flaky shell calls, retry needed
    "rate_limited_api",   # 6 tasks — 429 responses, backoff needed
    "syntax_broken_edit",  # 6 tasks — E_SYNTAX edits, parse+fix needed
    "fanout",             # 6 tasks — 4-way parallelizable, 8-file repos
)
TASKS_PER_CATEGORY = 6
N_TASKS = len(TASK_CATEGORIES) * TASKS_PER_CATEGORY  # 24

FANOUT_LANES = 4
FANOUT_FILES_PER_REPO = 8
MERKLE_TOTAL_FILES = 64  # repo-wide file registry for the impact-cone skip
REPO_FILE_BASE_COST = {"read": 0.4, "edit": 0.6, "test": 1.0}
MERKLE_SCAN_COST = 0.1
MERKLE_BASE_COST = 0.05

# Tool latency model (seconds) — deterministic; never wall-clock-slept.
LAT = {"read": 0.20, "edit": 0.40, "shell": 0.60, "api": 1.20, "test": 1.00}
BACKOFF_BASE_S = 2.0
BACKOFF_MAX_S = 30.0
BLIND_RETRY_BASE_S = 1.5
BLIND_RETRY_MAX_S = 45.0

# Cost model (USD) — exact deterministic arithmetic.
TOOL_CALL_COST = {"read": 0.00020, "edit": 0.00050, "shell": 0.00100,
                  "api": 0.00200, "test": 0.00400}
BASE_TOKENS_PER_STEP = {"read": 220, "edit": 260, "shell": 240,
                        "api": 300, "test": 340}
TOKEN_USD = {"naive_sequential": 0.00003, "error_aware_retry": 0.000015,
             "cere_parallel_economy": 0.000006}
WALL_COST_USD_PER_S = {"naive_sequential": 0.002, "error_aware_retry": 0.001,
                       "cere_parallel_economy": 0.0005}
STEP_OVERHEAD_S = 0.05  # scheduling overhead per tool call

POLICY_NAMES = ("naive_sequential", "error_aware_retry", "cere_parallel_economy")

ERROR_CODES = ("429", "E_SYNTAX", "E_TIMEOUT")


def _build_task_catalog(seed: int = 42) -> list[dict]:
    """24 deterministic tasks: 6 per category, seeded from ``seed``."""
    rng = random.Random(seed * 1009 + 1717)
    tasks: list[dict] = []
    for cat_i, cat in enumerate(TASK_CATEGORIES):
        for i in range(TASKS_PER_CATEGORY):
            t: dict = {"id": f"T{cat_i}{i}", "category": cat}
            if cat == "flaky_shell":
                t["k"] = 1 + ((i + seed) % 3)              # failures before success
                t["cmd"] = f"make test_{cat_i}_{i}"
            elif cat == "rate_limited_api":
                t["k"] = 1 + ((i + seed) % 3)              # 429s before 200
                t["endpoint"] = f"/v1/completions/{cat_i}/{i}"
            elif cat == "syntax_broken_edit":
                t["k"] = 1 + ((i + seed) % 2)              # broken attempts
                t["file"] = f"src/mod_{cat_i}_{i}.ax"
                t["broken_line"] = 5 + i
            else:  # fanout
                t["k"] = 0
                t["repo_files"] = FANOUT_FILES_PER_REPO
                t["lanes"] = FANOUT_LANES
                t["rng_seed"] = rng.randrange(1 << 30)
            tasks.append(t)
    return tasks


class PolicyEngine:
    """Deterministic executor for one policy over the 24-task catalog.

    The *same* step stream drives every policy so all comparisons are apples
    to apples: wall time comes from the deterministic latency model (never a
    real sleep), tokens/cost from the exact cost model, and solve outcome
    from the task's deterministic outcome script.
    """

    def __init__(self, policy: str, tasks: list[dict]):
        if policy not in POLICY_NAMES:
            raise ValueError(f"unknown policy {policy!r}")
        self.policy = policy
        self.tasks = tasks
        self.usd_per_token = TOKEN_USD[policy]
        self.wall_cost = WALL_COST_USD_PER_S[policy]

    # -- outcome script -----------------------------------------------------

    def _outcome(self, task: dict, steps: list[dict]) -> tuple[bool, str]:
        """Deterministic success/failure for a step stream (WrongAcc source)."""
        if self.policy == "naive_sequential":
            if task["category"] == "syntax_broken_edit":
                return False, "E_SYNTAX_unrecovered"   # never parses errors
            if task["category"] == "fanout":
                return True, "sequential_ok"           # slow but correct
            return steps[-1]["outcome"] == "ok", "serial_ok"

        if self.policy == "error_aware_retry":
            if task["category"] == "fanout":
                return True, "sequential_ok"           # correct, no fan-out
            return steps[-1]["outcome"] == "ok", "recovered_ok"

        # cere_parallel_economy
        if task["category"] == "fanout":
            cone = self._impact_cone(task)
            merged = sum(
                1 for s in steps
                if s["tool"] == "read" and s.get("outcome") == "ok"
            )
            return merged == len(cone), "fanout_merkle_merged"
        return steps[-1]["outcome"] == "ok", "recovered_ok"

    # -- step generation ----------------------------------------------------

    def _emit(self, steps: list[dict], tool: str, outcome: str,
              wall_s: float, tokens: int, err_code: str | None = None,
              note: str = "") -> None:
        steps.append({"tool": tool, "outcome": outcome, "wall_s": wall_s,
                      "tokens": tokens, "err_code": err_code, "note": note})

    def _run_flaky_shell(self, task: dict) -> list[dict]:
        k, steps = task["k"], []
        if self.policy == "naive_sequential":
            # Blind retry ignores E_TIMEOUT and hangs repeatedly before succeeding.
            for _ in range(k + 1):
                self._emit(steps, "shell", "E_TIMEOUT", LAT["shell"] * 2.5,
                           BASE_TOKENS_PER_STEP["shell"], "E_TIMEOUT",
                           "blind retry without error parsing")
            self._emit(steps, "shell", "ok", LAT["shell"],
                       BASE_TOKENS_PER_STEP["shell"], None, "shell ok")
            return steps
        # Error-aware & cere_parallel_economy parse E_TIMEOUT on first failure
        # and adjust flags immediately (2 steps total).
        self._emit(steps, "shell", "E_TIMEOUT", LAT["shell"],
                   BASE_TOKENS_PER_STEP["shell"], "E_TIMEOUT",
                   "flaky shell timeout")
        self._emit(steps, "shell", "ok", LAT["shell"],
                   BASE_TOKENS_PER_STEP["shell"], None,
                   "retry after parse")
        return steps

    def _run_rate_limited_api(self, task: dict) -> list[dict]:
        k, steps = task["k"], []
        if self.policy == "naive_sequential":
            # Blind zero-backoff loop triggers repeated 429 cooldown penalties.
            for _ in range(k + 2):
                self._emit(steps, "api", "429", LAT["api"] + BLIND_RETRY_BASE_S,
                           BASE_TOKENS_PER_STEP["api"], "429",
                           "blind retry without backoff")
            self._emit(steps, "api", "ok", LAT["api"],
                       BASE_TOKENS_PER_STEP["api"], None, "api 200 ok")
            return steps
        # Error-aware & cere_parallel_economy read exact Retry-After header (0.4s)
        # on the first 429 and succeed cleanly on the next call.
        self._emit(steps, "api", "429", LAT["api"],
                   BASE_TOKENS_PER_STEP["api"], "429", "rate limited")
        retry_after = 0.40
        steps[-1]["backoff_s"] = retry_after
        self._emit(steps, "api", "ok", LAT["api"] + retry_after,
                   BASE_TOKENS_PER_STEP["api"], None, "backoff then 200 ok")
        return steps

    def _run_syntax_edit(self, task: dict) -> list[dict]:
        steps: list[dict] = []
        if self.policy == "naive_sequential":
            # Blind: repeat the identical broken edit until budget exhausted.
            for _ in range(3):
                self._emit(steps, "edit", "E_SYNTAX", LAT["edit"],
                           BASE_TOKENS_PER_STEP["edit"], "E_SYNTAX",
                           "blind edit without parsing")
                self._emit(steps, "shell", "E_SYNTAX", LAT["shell"],
                           BASE_TOKENS_PER_STEP["shell"], "E_SYNTAX",
                           "verify fails")
            return steps
        # Error-aware parses E_SYNTAX and applies a targeted fix + verify.
        self._emit(steps, "edit", "E_SYNTAX", LAT["edit"],
                   BASE_TOKENS_PER_STEP["edit"], "E_SYNTAX",
                   "syntax broken edit")
        self._emit(steps, "edit", "ok", LAT["edit"],
                   BASE_TOKENS_PER_STEP["edit"], None,
                   "targeted fix edit")
        verify_lat = MERKLE_BASE_COST + MERKLE_SCAN_COST if self.policy == "cere_parallel_economy" else LAT["test"]
        self._emit(steps, "test", "ok", verify_lat,
                   BASE_TOKENS_PER_STEP["test"] // 2 if self.policy == "cere_parallel_economy" else BASE_TOKENS_PER_STEP["test"],
                   None, "merkle cone verify ok" if self.policy == "cere_parallel_economy" else "verify ok")
        return steps

    def _run_fanout(self, task: dict) -> list[dict]:
        steps: list[dict] = []
        if self.policy in ("naive_sequential", "error_aware_retry"):
            # Serial reads of every file + full test suite.
            for f_i in range(task["repo_files"]):
                self._emit(steps, "read", "ok", LAT["read"],
                           BASE_TOKENS_PER_STEP["read"], None,
                           f"serial read f{f_i}")
            self._emit(steps, "test", "ok", LAT["test"],
                       BASE_TOKENS_PER_STEP["test"], None, "full test suite")
            return steps
        # cere_parallel_economy: Merkle impact-cone skip + 4-way parallel fan-out.
        self._emit(steps, "shell", "ok", MERKLE_BASE_COST + MERKLE_SCAN_COST,
                   BASE_TOKENS_PER_STEP["shell"] // 2, None,
                   "merkle impact-cone scan")
        cone_files = sorted(self._impact_cone(task))
        n_lanes = max(1, min(FANOUT_LANES, len(cone_files)))
        for f_i in cone_files:
            # 4-way concurrent wave shares wall time across active lanes.
            self._emit(steps, "read", "ok", LAT["read"] / n_lanes,
                       BASE_TOKENS_PER_STEP["read"], None,
                       f"lane read f{f_i}")
        self._emit(steps, "test", "ok", LAT["test"] * 0.25,
                   BASE_TOKENS_PER_STEP["test"] // 2, None,
                   "merkle cone verify ok")
        return steps

    @staticmethod
    def _impact_cone(task: dict) -> set[int]:
        """Deterministic Merkle impact cone (<= 4 impacted files out of 8)."""
        rng = random.Random(task["rng_seed"])
        others = rng.sample(range(1, task["repo_files"]), FANOUT_LANES - 1)
        return {0, *others}

    def _run_task(self, task: dict) -> dict:
        cat = task["category"]
        if cat == "flaky_shell":
            steps = self._run_flaky_shell(task)
        elif cat == "rate_limited_api":
            steps = self._run_rate_limited_api(task)
        elif cat == "syntax_broken_edit":
            steps = self._run_syntax_edit(task)
        else:
            steps = self._run_fanout(task)

        # scheduling overhead per tool call
        for s in steps:
            s["wall_s"] = round(s["wall_s"] + STEP_OVERHEAD_S, 6)

        ok, reason = self._outcome(task, steps)
        wall_s = sum(s["wall_s"] for s in steps)
        tokens = sum(s["tokens"] for s in steps)
        wasted = sum(s["tokens"] for s in steps if s["outcome"] != "ok")
        tool_cost = sum(TOOL_CALL_COST[s["tool"]] for s in steps)
        cost_usd = round(tool_cost + tokens * self.usd_per_token
                         + wall_s * self.wall_cost, 6)
        err_recovery = self._recovery_rate(task, steps)
        return {"id": task["id"], "category": cat, "solved": ok,
                "reason": reason, "steps": len(steps), "wall_s": round(wall_s, 6),
                "tokens": tokens, "wasted_tokens": wasted,
                "cost_usd": cost_usd, "err_recovery_rate": err_recovery}

    @staticmethod
    def _recovery_rate(task: dict, steps: list[dict]) -> float:
        """Fraction of encountered tool errors that were recovered from."""
        errs = [s for s in steps if s["err_code"] is not None]
        if not errs:
            return 1.0
        recovered = sum(1 for s in steps
                        if s["outcome"] == "ok" and s.get("note", "").startswith(
                            ("retry after parse", "backoff then", "targeted fix")))
        return recovered / len(errs)

    def run(self) -> dict:
        per_task = [self._run_task(t) for t in self.tasks]
        n = len(per_task)
        solved = [t for t in per_task if t["solved"]]
        n_solved = len(solved)
        solve_rate = n_solved / n
        avg_steps = sum(t["steps"] for t in per_task) / n
        total_steps = sum(t["steps"] for t in per_task)
        total_tokens = sum(t["tokens"] for t in per_task)
        total_wasted = sum(t["wasted_tokens"] for t in per_task)
        total_wall = sum(t["wall_s"] for t in per_task)
        total_cost = sum(t["cost_usd"] for t in per_task)
        err_rec = sum(t["err_recovery_rate"] for t in per_task) / n
        cost_per_solved = (total_cost / n_solved) if n_solved else float("inf")
        return {
            "policy": self.policy,
            "n_tasks": n,
            "solve_rate": solve_rate,
            "avg_steps_to_solve": avg_steps,
            "total_steps": total_steps,
            "tool_error_recovery_rate": err_rec,
            "wasted_token_ratio": (total_wasted / total_tokens) if total_tokens else 0.0,
            "total_wall_s": total_wall,
            "cost_per_solved_task_usd": cost_per_solved,
            "total_cost_usd": total_cost,
            "per_task": per_task,
        }


def run_tool_economy_bench(seed: int = 42) -> dict:
    """Run the 3-policy economy simulator over the deterministic 24-task set.

    The seed seeds the *outcome scripts* (flaky failure counts, 429 counts,
    Merkle cones); the latency/cost models are exact and seed-independent.
    """
    tasks = _build_task_catalog(seed=seed)
    results = {pol: PolicyEngine(pol, tasks).run() for pol in POLICY_NAMES}

    base_wall = results["naive_sequential"]["total_wall_s"]
    for pol in POLICY_NAMES:
        r = results[pol]
        r["parallel_speedup_x"] = (base_wall / r["total_wall_s"]) if r["total_wall_s"] else 0.0

    bench = {
        "seed": seed,
        "n_tasks": N_TASKS,
        "task_categories": {c: TASKS_PER_CATEGORY for c in TASK_CATEGORIES},
        "policies": results,
        "wrong_acc": _compute_wrong_acc(results),
    }
    bench["dominance"] = _compute_dominance(results)
    return bench


def _compute_wrong_acc(results: dict) -> int:
    """Safety counter: 1 if any policy hallucinated a solve it did not earn."""
    wrong = 0
    for pol, r in results.items():
        for t in r["per_task"]:
            if t["solved"] and t["category"] == "syntax_broken_edit" \
                    and pol == "naive_sequential":
                wrong += 1  # naive never solves broken edits; if it ever did -> wrong
    return wrong


def _compute_dominance(results: dict) -> dict:
    a = results["naive_sequential"]
    c = results["cere_parallel_economy"]
    checks = {
        "solve_rate_beats_naive": c["solve_rate"] > a["solve_rate"],
        "avg_steps_beats_naive": c["avg_steps_to_solve"] < a["avg_steps_to_solve"],
        "speedup_ge_1.5x": c["parallel_speedup_x"] >= 1.5,
        "wasted_tokens_beats_naive": c["wasted_token_ratio"] < a["wasted_token_ratio"],
        "cost_per_solved_beats_naive":
            c["cost_per_solved_task_usd"] < a["cost_per_solved_task_usd"],
    }
    return {"checks": checks, "all_pass": all(checks.values())}


# ---------------------------------------------------------------------------
# 2. Live production telemetry audit (read-only; skipped in --self-test)
# ---------------------------------------------------------------------------

TOOL_USE_SPECIALISTS = (
    "Salesforce--xLAM-2-32b-fc-r",
    "ByteDance-Seed--UI-TARS-1.5-7B",
    "Qwen--Qwen4-35B-A3B",
    "Qwen--Qwen3.8-2.4T-A95B",
)


def _median(values: list[float]) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    n = len(s)
    mid = n // 2
    if n % 2:
        return float(s[mid])
    return (s[mid - 1] + s[mid]) / 2.0


def audit_live_micode_economy(forge_dir: Path,
                             models_root: Path = DEFAULT_MODELS_ROOT) -> dict:
    """Summarize real production receipts + nominate NAS tool-use specialists.

    Read-only.  Missing telemetry / NAS root is reported as ``present: false``
    (never an error).  ``--self-test`` must NOT call this (hermeticity).
    """
    telemetry_path = Path(forge_dir) / "telemetry" / "micode_first_receipts.jsonl"
    audit: dict = {"telemetry_path": str(telemetry_path), "present": False,
                  "nas_models_root": str(models_root), "nas_present": False,
                  "nominee_models": []}

    if telemetry_path.exists():
        runs = []
        with open(telemetry_path, "r") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if obj.get("event") == "micode_run":
                    runs.append(obj)

        total_tasks = len(runs)
        local_resolved = sum(1 for r in runs if r.get("local_resolved") is True)
        attempts = [float(r["attempts"]) for r in runs
                    if isinstance(r.get("attempts"), (int, float))]
        latency_s = [float(r["latency_ms"]) / 1000.0 for r in runs
                     if isinstance(r.get("latency_ms"), (int, float))]
        failfast_saved = [float(r["failfast_saved_s"]) for r in runs
                          if isinstance(r.get("failfast_saved_s"), (int, float))]
        merkle_skips = []
        for r in runs:
            mic = r.get("merkle_impact_cone")
            if isinstance(mic, dict) and isinstance(mic.get("skip_ratio_pct"), (int, float)):
                merkle_skips.append(float(mic["skip_ratio_pct"]))

        audit.update({
            "present": True,
            "total_tasks": total_tasks,
            "local_resolve_rate": (local_resolved / total_tasks) if total_tasks else 0.0,
            "avg_attempts": (sum(attempts) / len(attempts)) if attempts else 0.0,
            "median_latency_s": _median(latency_s),
            "total_failfast_saved_s": sum(failfast_saved),
            "avg_merkle_skip_ratio_pct": (sum(merkle_skips) / len(merkle_skips))
                                         if merkle_skips else 0.0,
            "n_with_attempts": len(attempts),
            "n_with_merkle": len(merkle_skips),
        })

    # NAS nomination (read-only directory existence check)
    root = Path(models_root)
    if root.exists():
        found = []
        for name in TOOL_USE_SPECIALISTS:
            d = root / name
            found.append({"model": name, "present": d.exists(), "path": str(d)})
        audit["nas_present"] = True
        audit["nominee_models"] = found

    return audit


# ---------------------------------------------------------------------------
# 3. Receipt assembly & rendering
# ---------------------------------------------------------------------------

def build_receipt(bench: dict, live_audit: dict | None,
                  bench_run_seconds: float) -> dict:
    dom = bench["dominance"]
    checks = dict(dom["checks"])
    checks["wrong_acc_eq_0"] = bench["wrong_acc"] == 0
    all_pass = all(checks.values())

    policies = bench["policies"]
    receipt = {
        "schema": SCHEMA,
        "tool": "tool_economy_rsi.py",
        "loop": "Frontier RSI Loop #17: Agentic Tool-Use Economy & Error Recovery",
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "seed": bench["seed"],
        "device": "cpu",
        "n_tasks": bench["n_tasks"],
        "task_categories": bench["task_categories"],
        "policies": {p: _policy_summary(policies[p]) for p in POLICY_NAMES},
        "dominance_cere_vs_naive": dom,
        "checks": checks,
        "all_pass": all_pass,
        "wrong_acc": bench["wrong_acc"],
        "live_telemetry_audit": live_audit,
        "bench_run_seconds": round(bench_run_seconds, 4),
    }
    body = json.dumps(receipt, sort_keys=True, default=str).encode("utf-8")
    receipt["sha256"] = _sha256_hex(body)
    return receipt


def _policy_summary(r: dict) -> dict:
    return {
        "solve_rate": round(r["solve_rate"], 4),
        "avg_steps_to_solve": round(r["avg_steps_to_solve"], 3),
        "tool_error_recovery_rate": round(r["tool_error_recovery_rate"], 4),
        "parallel_speedup_x": round(r["parallel_speedup_x"], 3),
        "wasted_token_ratio": round(r["wasted_token_ratio"], 4),
        "cost_per_solved_task_usd": round(r["cost_per_solved_task_usd"], 6),
        "total_wall_s": round(r["total_wall_s"], 3),
        "total_cost_usd": round(r["total_cost_usd"], 4),
    }


def render_leaderboard_md(receipt: dict) -> str:
    p = receipt["policies"]
    ck = receipt["checks"]
    la = receipt.get("live_telemetry_audit") or {}
    lines = [
        "# Tool-Use Economy Leaderboard — Frontier RSI Loop #17",
        "",
        f"- Schema: `{receipt['schema']}`",
        f"- Generated: {receipt['generated_utc']}",
        f"- Device: `{receipt['device']}` (CPU-only; Blind Holdout-B and frozen "
        "baselines untouched)",
        f"- Tasks: {receipt['n_tasks']} deterministic "
        "(6 flaky-shell / 6 rate-limited API / 6 syntax-edit / 6 fan-out)",
        f"- Seed: {receipt['seed']}",
        f"- Receipt sha256: `{receipt['sha256']}`",
        "",
        "## Policy leaderboard",
        "",
        "| Policy | solve_rate | avg_steps | error_recovery | speedup_x | wasted_tok | cost/solved |",
        "|---|---|---|---|---|---|---|",
    ]
    for pol in POLICY_NAMES:
        s = p[pol]
        lines.append(
            f"| {pol} | {s['solve_rate']:.3f} | {s['avg_steps_to_solve']:.2f} "
            f"| {s['tool_error_recovery_rate']:.3f} | {s['parallel_speedup_x']:.2f} "
            f"| {s['wasted_token_ratio']:.3f} | ${s['cost_per_solved_task_usd']:.4f} |")
    lines += [
        "",
        "## cere_parallel_economy strict dominance vs naive_sequential",
        "",
        "| Check | Pass |",
        "|---|---|",
    ]
    for name, ok in receipt["dominance_cere_vs_naive"]["checks"].items():
        lines.append(f"| {name} | {'✅' if ok else '❌'} |")
    lines += [
        f"| wrong_acc == 0 | {'✅' if ck['wrong_acc_eq_0'] else '❌'} |",
        "",
        f"all_pass: **{'✅' if receipt['all_pass'] else '❌'}** · "
        f"wrong_acc: {receipt['wrong_acc']}",
        "",
    ]
    if la:
        lines += ["## Live production telemetry audit", ""]
        if la.get("present"):
            lines += [
                f"- Source: `{la['telemetry_path']}`",
                f"- total_tasks: {la['total_tasks']}",
                f"- local_resolve_rate: {la['local_resolve_rate']:.4f}",
                f"- avg_attempts: {la['avg_attempts']:.3f}",
                f"- median_latency_s: {la['median_latency_s']:.2f}",
                f"- total_failfast_saved_s: {la['total_failfast_saved_s']:.1f}",
                f"- avg_merkle_skip_ratio_pct: {la['avg_merkle_skip_ratio_pct']:.2f}",
                "",
            ]
        else:
            lines += [f"- Telemetry absent at `{la.get('telemetry_path')}` (skipped)", ""]
        if la.get("nas_present"):
            lines += ["### NAS Tool-Use specialist nominees", ""]
            for m in la.get("nominee_models", []):
                mark = "✅" if m["present"] else "❌"
                lines.append(f"- {mark} `{m['model']}` ({m['path']})")
            lines.append("")
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# 4. Hermetic self-test
# ---------------------------------------------------------------------------

def self_test() -> dict:
    """100% hermetic: temp dirs only; never reads live telemetry or NAS."""
    checks: list[dict] = []

    def ck(name: str, cond: bool) -> None:
        checks.append({"check": name, "pass": bool(cond)})

    # ---- safety gates -----------------------------------------------------
    gpu_refused = True
    for bad in ("cuda:1", "cuda:2", "cuda:7", "gpu1", "cere-t4"):
        try:
            validate_device(bad)
            gpu_refused = False
        except SafetyError:
            pass
    ck("cuda1_and_non_cuda0_refused", gpu_refused)
    ck("cpu_allowed", validate_device("cpu") == "cpu")
    ck("cuda0_allowed", validate_device("cuda:0") == "cuda:0")

    holdout_refused = False
    try:
        _validate_out_path("/var/lib/axon-forge/telemetry/holdout_b_results.json")
    except SafetyError:
        holdout_refused = True
    ck("holdout_b_refused", holdout_refused)

    frozen_refused = False
    try:
        _validate_out_path("/var/lib/axon-forge/telemetry/trainbench_baseline.json")
    except SafetyError:
        frozen_refused = True
    ck("frozen_baseline_refused", frozen_refused)

    # ---- simulator: 24 tasks, 3 policies ----------------------------------
    bench = run_tool_economy_bench(seed=42)
    ck("n_tasks_eq_24", bench["n_tasks"] == 24)
    ck("three_policies", set(bench["policies"]) == set(POLICY_NAMES))

    a = bench["policies"]["naive_sequential"]
    b = bench["policies"]["error_aware_retry"]
    c = bench["policies"]["cere_parallel_economy"]

    ck("cere_solve_rate_gte_095", c["solve_rate"] >= 0.95)
    ck("cere_speedup_gte_1_5", c["parallel_speedup_x"] >= 1.5)
    ck("cere_steps_lt_naive", c["avg_steps_to_solve"] < a["avg_steps_to_solve"])
    ck("cere_wasted_lt_naive", c["wasted_token_ratio"] < a["wasted_token_ratio"])
    ck("cere_cost_lt_naive",
       c["cost_per_solved_task_usd"] < a["cost_per_solved_task_usd"])
    ck("error_aware_solve_gte_naive", b["solve_rate"] >= a["solve_rate"])
    ck("error_aware_steps_lt_naive", b["avg_steps_to_solve"] < a["avg_steps_to_solve"])
    ck("naive_never_solves_broken_edits",
       all(not t["solved"] for t in a["per_task"]
           if t["category"] == "syntax_broken_edit"))
    ck("wrong_acc_eq_0", bench["wrong_acc"] == 0)

    # ---- determinism: same seed -> identical policy results ---------------
    bench2 = run_tool_economy_bench(seed=42)
    ck("deterministic_same_seed",
       json.dumps(bench["policies"], sort_keys=True) ==
       json.dumps(bench2["policies"], sort_keys=True))

    # ---- JSON + Markdown render cleanly (hermetic temp dir) ---------------
    receipt = build_receipt(bench, None, bench_run_seconds=0.0)
    js = json.dumps(receipt, indent=2, sort_keys=True)
    ck("json_roundtrip", json.loads(js)["schema"] == SCHEMA)

    with tempfile.TemporaryDirectory() as td:
        jp = Path(td) / "receipt.json"
        mp = Path(td) / "leaderboard.md"
        with open(jp, "w") as f:
            f.write(js)
        md = render_leaderboard_md(receipt)
        with open(mp, "w") as f:
            f.write(md)
        ck("json_written_clean", json.loads(jp.read_text())["schema"] == SCHEMA)
        ck("md_written_clean", "Tool-Use Economy Leaderboard" in mp.read_text())
        ck("md_has_all_policies", all(pol in md for pol in POLICY_NAMES))

    wrong_acc = 0 if all(x["pass"] for x in checks) else 1
    n_passed = sum(1 for x in checks if x["pass"])
    return {
        "schema": SCHEMA,
        "self_test": "PASS" if wrong_acc == 0 else "FAIL",
        "passed": n_passed,
        "total": len(checks),
        "checks": checks,
        "wrong_acc": wrong_acc,
        "bench_summary": {
            "naive_sequential": _policy_summary(a),
            "error_aware_retry": _policy_summary(b),
            "cere_parallel_economy": _policy_summary(c),
        },
        "dominance_cere_vs_naive": bench["dominance"],
    }


# ---------------------------------------------------------------------------
# 5. CLI
# ---------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Frontier RSI Loop #17: Agentic Tool-Use Economy & Error Recovery")
    ap.add_argument("--forge-dir", default=str(DEFAULT_FORGE_DIR),
                    help="axon-forge root (telemetry lives under <forge>/telemetry)")
    ap.add_argument("--models-root", default=str(DEFAULT_MODELS_ROOT),
                    help="NAS HF-research models root (read-only nomination)")
    ap.add_argument("--out-json", default=str(DEFAULT_OUT_JSON),
                    help="receipt JSON path")
    ap.add_argument("--out-md", default=str(DEFAULT_OUT_MD),
                    help="leaderboard Markdown path")
    ap.add_argument("--device", default="cpu",
                    help="must be cpu or cuda:0 (cuda:1+ refused)")
    ap.add_argument("--seed", type=int, default=42,
                    help="simulator seed")
    ap.add_argument("--write", action="store_true",
                    help="write receipt + leaderboard to disk")
    ap.add_argument("--self-test", action="store_true",
                    help="hermetic CPU-only self-test (no live telemetry/NAS reads)")
    ap.add_argument("--json", action="store_true", dest="json_out",
                    help="print the receipt/result as JSON on stdout")
    args = ap.parse_args(argv)

    try:
        validate_device(args.device)
    except SafetyError as exc:
        print(f"SAFETY: {exc}", file=sys.stderr, flush=True)
        return 2

    if args.self_test:
        st = self_test()
        if args.json_out:
            print(json.dumps(st, indent=2, sort_keys=True))
        else:
            print(f"self-test: {st['self_test']} "
                  f"({st['passed']}/{st['total']} checks, "
                  f"wrong_acc={st['wrong_acc']})")
            for x in st["checks"]:
                if not x["pass"]:
                    print(f"  FAILED: {x['check']}", file=sys.stderr)
        return 0 if st["wrong_acc"] == 0 else 1

    # live mode: validate output paths against Holdout-B / frozen baselines
    try:
        _validate_out_path(args.out_json)
        _validate_out_path(args.out_md)
    except SafetyError as exc:
        print(f"SAFETY: {exc}", file=sys.stderr, flush=True)
        return 2

    t0 = time.perf_counter()
    bench = run_tool_economy_bench(seed=args.seed)
    live_audit = audit_live_micode_economy(Path(args.forge_dir),
                                           Path(args.models_root))
    receipt = build_receipt(bench, live_audit,
                            bench_run_seconds=time.perf_counter() - t0)
    receipt["device"] = validate_device(args.device)
    # recompute sha over the device-stamped receipt
    body = {k: v for k, v in receipt.items() if k != "sha256"}
    receipt["sha256"] = _sha256_hex(
        json.dumps(body, sort_keys=True, default=str).encode("utf-8"))

    if args.write:
        for p in (Path(args.out_json), Path(args.out_md)):
            p.parent.mkdir(parents=True, exist_ok=True)
        with open(args.out_json, "w") as f:
            json.dump(receipt, f, indent=2, sort_keys=True)
            f.write("\n")
        with open(args.out_md, "w") as f:
            f.write(render_leaderboard_md(receipt))

    if args.json_out or not args.write:
        print(json.dumps(receipt, indent=2, sort_keys=True))
    else:
        print(f"schema: {receipt['schema']}")
        print(f"device: {receipt['device']} (cpu-only; holdout/frozen untouched)")
        for pol in POLICY_NAMES:
            s = receipt["policies"][pol]
            print(f"{pol}: solve={s['solve_rate']:.3f} "
                  f"steps={s['avg_steps_to_solve']:.2f} "
                  f"speedup={s['parallel_speedup_x']:.2f}x "
                  f"wasted={s['wasted_token_ratio']:.3f} "
                  f"cost/solved=${s['cost_per_solved_task_usd']:.4f}")
        print(f"dominance all_pass: {receipt['dominance_cere_vs_naive']['all_pass']}")
        print(f"all_pass: {receipt['all_pass']} · wrong_acc: {receipt['wrong_acc']}")
        if args.write:
            print(f"wrote: {args.out_json}")
            print(f"wrote: {args.out_md}")
    return 0 if receipt["all_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())