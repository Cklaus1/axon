#!/usr/bin/env python3
"""
Wave 5 Pillar G — Fleet Ops: canaries, build cache, energy telemetry, GC,
dead-man switch, pin sync, weekly Pareto report & the autonomous hypothesis
loop (#493-#500). Stdlib only.

  - #493 `HarnessbenchUpgradeCanary`: 5-task $0 pass@1 / tok-per-pass gate.
  - #494 `SccacheMoldConfig`: shared sccache + mold env builder.
  - #495 `GpuPerfPerWattTelemetry`: tok/Joule tracker.
  - #496 `WorktreeSessionGarbageCollector`: dry-run-default cleanup of stale
    `/tmp/wt-*` worktrees and session checkpoints older than 7 days.
  - #497 `DeadManSwitchMonitor`: settings_rejections > 0, WrongAcc > 0, or
    local share < 50% raises an alert.
  - #498 `PinShaSyncer`: atomic updates of `harness-pins.json` / `toolchains.toml`.
  - #499 `WeeklyParetoReportBuilder`: weekly Markdown/JSON Pareto report.
  - #500 `AutonomousHypothesisLoop`: Hypothesis -> Sandboxed Patch Spec ->
    Bench Verify -> Keep/Revert -> Auto-Upgrade state machine.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import tempfile
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

CANARY_TASKS = 5
CANARY_MIN_PASS_AT_1 = 0.6
CANARY_MAX_TOK_PER_PASS_REGRESSION = 0.15
STALE_SESSION_DAYS = 7
LOCAL_SHARE_FLOOR = 0.50
WORKTREE_PREFIX = "wt-"


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


# ── #493 Harnessbench upgrade canary ─────────────────────────────────────────


class HarnessbenchUpgradeCanary:
    """Gate a harness/toolchain upgrade on a 5-task, zero-dollar canary (#493).

    Passes only if cost is $0, pass@1 >= floor and, when a baseline exists,
    tokens-per-pass has not regressed more than the allowed fraction and
    pass@1 has not dropped below the baseline.
    """

    def __init__(self, n_tasks: int = CANARY_TASKS, min_pass_at_1: float = CANARY_MIN_PASS_AT_1,
                 max_tok_regression: float = CANARY_MAX_TOK_PER_PASS_REGRESSION) -> None:
        if n_tasks < 1:
            raise ValueError("n_tasks must be >= 1")
        if not 0.0 <= min_pass_at_1 <= 1.0:
            raise ValueError("min_pass_at_1 must be in [0, 1]")
        if max_tok_regression < 0:
            raise ValueError("max_tok_regression must be non-negative")
        self.n_tasks = n_tasks
        self.min_pass_at_1 = min_pass_at_1
        self.max_tok_regression = max_tok_regression

    def summarize(self, results: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
        passed = [r for r in results if r.get("passed")]
        tokens_on_pass = sum(int(r.get("tokens", 0)) for r in passed)
        return {
            "tasks": len(results), "passed": len(passed),
            "pass_at_1": round(len(passed) / len(results), 4) if results else 0.0,
            "tok_per_pass": round(tokens_on_pass / len(passed), 2) if passed else None,
            "cost_usd": round(sum(float(r.get("cost_usd", 0.0)) for r in results), 6),
        }

    def gate(self, results: Sequence[Mapping[str, Any]],
             baseline: Mapping[str, Any] | None = None) -> dict[str, Any]:
        s = self.summarize(results)
        reasons: list[str] = []
        if s["tasks"] != self.n_tasks:
            reasons.append(f"expected_{self.n_tasks}_tasks_got_{s['tasks']}")
        if s["cost_usd"] > 0:
            reasons.append("nonzero_cost")
        if s["pass_at_1"] < self.min_pass_at_1:
            reasons.append("pass_at_1_below_floor")
        if baseline:
            base_pass = baseline.get("pass_at_1")
            if base_pass is not None and s["pass_at_1"] < float(base_pass):
                reasons.append("pass_at_1_regressed_vs_baseline")
            base_tok = baseline.get("tok_per_pass")
            if base_tok and s["tok_per_pass"] is not None:
                if s["tok_per_pass"] > float(base_tok) * (1 + self.max_tok_regression):
                    reasons.append("tok_per_pass_regressed")
            elif base_tok and s["tok_per_pass"] is None:
                reasons.append("tok_per_pass_regressed")
        return {"pass": not reasons, "reasons": reasons, "summary": s,
                "verdict": "upgrade_ok" if not reasons else "hold_upgrade"}


# ── #494 sccache + mold config ───────────────────────────────────────────────


class SccacheMoldConfig:
    """Builds the shared-cache build environment for fleet worktrees (#494)."""

    def __init__(self, cache_dir: str = "/var/cache/sccache", cache_size: str = "40G",
                 mold_path: str = "mold", target_dir: str | None = None,
                 incremental: bool = False) -> None:
        if not re.fullmatch(r"\d+(\.\d+)?[KMGT]?", cache_size):
            raise ValueError(f"bad cache_size {cache_size!r}")
        if not cache_dir:
            raise ValueError("cache_dir must be non-empty")
        self.cache_dir = cache_dir
        self.cache_size = cache_size
        self.mold_path = mold_path
        self.target_dir = target_dir
        self.incremental = incremental

    def env(self, base: Mapping[str, str] | None = None) -> dict[str, str]:
        env = dict(base or {})
        env["RUSTC_WRAPPER"] = "sccache"
        env["SCCACHE_DIR"] = self.cache_dir
        env["SCCACHE_CACHE_SIZE"] = self.cache_size
        env["CARGO_INCREMENTAL"] = "1" if self.incremental else "0"  # sccache can't cache incremental
        if self.target_dir:
            env["CARGO_TARGET_DIR"] = self.target_dir
        flags = [f for f in env.get("RUSTFLAGS", "").split() if f]
        link = f"-C link-arg=-fuse-ld={self.mold_path}"
        if not any("-fuse-ld=" in f for f in flags):
            flags.append(link)
        env["RUSTFLAGS"] = " ".join(flags)
        return env

    def cargo_config_toml(self) -> str:
        return (
            "[build]\n"
            'rustc-wrapper = "sccache"\n'
            "\n[target.x86_64-unknown-linux-gnu]\n"
            'linker = "clang"\n'
            f'rustflags = ["-C", "link-arg=-fuse-ld={self.mold_path}"]\n'
        )

    def doctor(self, which: Callable[[str], str | None] = shutil.which) -> dict[str, Any]:
        missing = [t for t in ("sccache", self.mold_path) if which(t) is None]
        return {"ok": not missing, "missing": missing, "cache_dir": self.cache_dir}


# ── #495 GPU perf-per-watt telemetry ─────────────────────────────────────────


class GpuPerfPerWattTelemetry:
    """Tracks tok/Joule from power samples integrated over time (#495)."""

    def __init__(self) -> None:
        self.samples: dict[str, list[tuple[float, float]]] = {}
        self.tokens: dict[str, int] = {}

    def sample_power(self, gpu: str, t_seconds: float, watts: float) -> None:
        if watts < 0:
            raise ValueError("watts must be non-negative")
        series = self.samples.setdefault(gpu, [])
        if series and t_seconds < series[-1][0]:
            raise ValueError("samples must be time-ordered")
        series.append((float(t_seconds), float(watts)))

    def add_tokens(self, gpu: str, n: int) -> None:
        if n < 0:
            raise ValueError("token count must be non-negative")
        self.tokens[gpu] = self.tokens.get(gpu, 0) + n

    def joules(self, gpu: str) -> float:
        series = self.samples.get(gpu, [])
        return sum((t1 - t0) * (w0 + w1) / 2.0
                   for (t0, w0), (t1, w1) in zip(series, series[1:]))  # trapezoid

    def tok_per_joule(self, gpu: str) -> float | None:
        j = self.joules(gpu)
        return self.tokens.get(gpu, 0) / j if j > 0 else None

    def report(self) -> dict[str, Any]:
        gpus = sorted(set(self.samples) | set(self.tokens))
        rows = {}
        for g in gpus:
            j, tpj = self.joules(g), self.tok_per_joule(g)
            series = self.samples.get(g, [])
            span = series[-1][0] - series[0][0] if len(series) > 1 else 0.0
            rows[g] = {"tokens": self.tokens.get(g, 0), "joules": round(j, 3),
                       "tok_per_joule": None if tpj is None else round(tpj, 6),
                       "avg_watts": round(j / span, 3) if span > 0 else None}
        ranked = sorted((g for g in gpus if rows[g]["tok_per_joule"] is not None),
                        key=lambda g: -rows[g]["tok_per_joule"])
        return {"gpus": rows, "most_efficient": ranked[0] if ranked else None}


# ── #496 Worktree / session garbage collector ────────────────────────────────


class WorktreeSessionGarbageCollector:
    """Cleans stale `/tmp/wt-*` worktrees and session checkpoints > 7d (#496).

    Dry-run is the default: nothing is deleted unless `apply=True`. Worktrees
    with uncommitted-looking work (`.gc-keep` marker) and anything that is a
    symlink or outside the configured roots are never removed.
    """

    KEEP_MARKER = ".gc-keep"

    def __init__(self, worktree_root: str | Path = "/tmp", session_dir: str | Path | None = None,
                 max_age_days: float = STALE_SESSION_DAYS, prefix: str = WORKTREE_PREFIX,
                 now: Callable[[], float] = time.time) -> None:
        if max_age_days <= 0:
            raise ValueError("max_age_days must be positive")
        if not prefix:
            raise ValueError("prefix must be non-empty")
        self.worktree_root = Path(worktree_root)
        self.session_dir = Path(session_dir) if session_dir else None
        self.max_age_seconds = max_age_days * 86400
        self.prefix = prefix
        self.now = now

    @staticmethod
    def _newest_mtime(path: Path) -> float:
        newest = path.lstat().st_mtime
        if path.is_dir() and not path.is_symlink():
            for dirpath, dirnames, filenames in os.walk(path):
                dirnames[:] = [d for d in dirnames if d != ".git"]  # .git churns on fetch
                for name in filenames:
                    try:
                        newest = max(newest, os.lstat(os.path.join(dirpath, name)).st_mtime)
                    except OSError:
                        continue
        return newest

    def _is_stale(self, path: Path) -> tuple[bool, float]:
        age = self.now() - self._newest_mtime(path)
        return age > self.max_age_seconds, age

    def scan(self) -> list[dict[str, Any]]:
        found: list[dict[str, Any]] = []
        if self.worktree_root.is_dir():
            for p in sorted(self.worktree_root.glob(f"{self.prefix}*")):
                found.append(self._classify(p, "worktree", p.is_dir() and not p.is_symlink()))
        if self.session_dir and self.session_dir.is_dir():
            for p in sorted(self.session_dir.iterdir()):
                found.append(self._classify(p, "session_checkpoint", True))
        return found

    def _classify(self, p: Path, kind: str, eligible_type: bool) -> dict[str, Any]:
        entry: dict[str, Any] = {"path": str(p), "kind": kind}
        if p.is_symlink():
            return {**entry, "action": "skip", "reason": "symlink"}
        if not eligible_type:
            return {**entry, "action": "skip", "reason": "not_a_directory"}
        if kind == "worktree" and (p / self.KEEP_MARKER).exists():
            return {**entry, "action": "skip", "reason": "keep_marker"}
        stale, age = self._is_stale(p)
        entry["age_days"] = round(age / 86400, 2)
        if not stale:
            return {**entry, "action": "keep", "reason": "fresh"}
        return {**entry, "action": "delete", "reason": "stale"}

    def run(self, apply: bool = False) -> dict[str, Any]:
        entries = self.scan()
        deleted, errors = [], []
        for e in entries:
            if e["action"] != "delete":
                continue
            if not apply:
                e["result"] = "dry_run"
                continue
            p = Path(e["path"])
            try:
                if p.is_dir():
                    shutil.rmtree(p)
                else:
                    p.unlink()
                e["result"] = "deleted"
                deleted.append(e["path"])
            except OSError as exc:
                e["result"] = "error"
                errors.append({"path": e["path"], "error": str(exc)})
        return {"dry_run": not apply, "candidates": sum(1 for e in entries if e["action"] == "delete"),
                "deleted": deleted, "errors": errors, "entries": entries}


# ── #497 Dead-man switch ─────────────────────────────────────────────────────


class DeadManSwitchMonitor:
    """Alerts on settings_rejections > 0, WrongAcc > 0, or local share < 50% (#497).

    A missing heartbeat past `heartbeat_timeout_s` is also an alert, since a
    silent monitor is the thing a dead-man switch exists to catch.
    """

    def __init__(self, local_share_floor: float = LOCAL_SHARE_FLOOR,
                 heartbeat_timeout_s: float = 900.0,
                 now: Callable[[], float] = time.time) -> None:
        if not 0.0 <= local_share_floor <= 1.0:
            raise ValueError("local_share_floor must be in [0, 1]")
        if heartbeat_timeout_s <= 0:
            raise ValueError("heartbeat_timeout_s must be positive")
        self.floor = local_share_floor
        self.heartbeat_timeout_s = heartbeat_timeout_s
        self.now = now
        self.last_heartbeat: float | None = None
        self.alerts: list[dict[str, Any]] = []

    def evaluate(self, metrics: Mapping[str, Any]) -> dict[str, Any]:
        self.last_heartbeat = self.now()
        alerts: list[dict[str, Any]] = []
        rej = metrics.get("settings_rejections")
        wrong = metrics.get("WrongAcc", metrics.get("wrong_acc"))
        share = metrics.get("local_share")
        for name, val in (("settings_rejections", rej), ("WrongAcc", wrong), ("local_share", share)):
            if val is None:
                alerts.append({"alert": "missing_metric", "metric": name, "severity": "warn"})
        if rej is not None and rej > 0:
            alerts.append({"alert": "settings_rejections", "value": rej, "severity": "critical"})
        if wrong is not None and wrong > 0:
            alerts.append({"alert": "wrong_acc", "value": wrong, "severity": "critical"})
        if share is not None and share < self.floor:
            alerts.append({"alert": "local_share_low", "value": share,
                           "floor": self.floor, "severity": "critical"})
        for a in alerts:
            a["at"] = utc_now()
        self.alerts.extend(alerts)
        crit = [a for a in alerts if a["severity"] == "critical"]
        return {"healthy": not alerts, "tripped": bool(crit), "alerts": alerts}

    def check_heartbeat(self) -> dict[str, Any]:
        if self.last_heartbeat is None:
            return {"alive": False, "reason": "never_seen"}
        age = self.now() - self.last_heartbeat
        alive = age <= self.heartbeat_timeout_s
        return {"alive": alive, "age_s": round(age, 3),
                "reason": "ok" if alive else "heartbeat_timeout"}


# ── #498 Pin SHA syncer ──────────────────────────────────────────────────────


class PinShaSyncer:
    """Atomically updates SHA pins in `harness-pins.json` / `toolchains.toml` (#498)."""

    _SHA = re.compile(r"[0-9a-f]{7,40}")

    def __init__(self, pins_json: str | Path, toolchains_toml: str | Path | None = None) -> None:
        self.pins_json = Path(pins_json)
        self.toolchains_toml = Path(toolchains_toml) if toolchains_toml else None

    @classmethod
    def valid_sha(cls, sha: str) -> bool:
        return bool(cls._SHA.fullmatch(sha))

    @staticmethod
    def atomic_write(path: Path, text: str) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(prefix=f".{path.name}.", dir=str(path.parent))
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                fh.write(text)
                fh.flush()
                os.fsync(fh.fileno())
            if path.exists():
                os.chmod(tmp, path.stat().st_mode & 0o7777)
            os.replace(tmp, path)
        except BaseException:
            try:
                os.unlink(tmp)
            except OSError:
                pass
            raise

    def sync_json(self, updates: Mapping[str, str], dry_run: bool = False) -> dict[str, Any]:
        for name, sha in updates.items():
            if not self.valid_sha(sha):
                raise ValueError(f"invalid sha for {name!r}: {sha!r}")
        data = json.loads(self.pins_json.read_text(encoding="utf-8")) if self.pins_json.exists() else {}
        if not isinstance(data, dict):
            raise ValueError("harness-pins.json must be a JSON object")
        changed, added = {}, []
        for name, sha in updates.items():
            old = data.get(name)
            if isinstance(old, dict):
                old_sha = old.get("sha")
                if old_sha != sha:
                    changed[name] = {"from": old_sha, "to": sha}
                    old["sha"] = sha
            elif old != sha:
                if old is None:
                    added.append(name)
                changed[name] = {"from": old, "to": sha}
                data[name] = sha
        if changed and not dry_run:
            self.atomic_write(self.pins_json, json.dumps(data, indent=2, sort_keys=True) + "\n")
        return {"file": str(self.pins_json), "changed": changed, "added": added,
                "written": bool(changed) and not dry_run}

    def sync_toml(self, updates: Mapping[str, str], dry_run: bool = False) -> dict[str, Any]:
        """Rewrites `name = "sha"` (or `name.rev`) lines, preserving all other text."""
        if self.toolchains_toml is None:
            raise ValueError("no toolchains_toml configured")
        for name, sha in updates.items():
            if not self.valid_sha(sha):
                raise ValueError(f"invalid sha for {name!r}: {sha!r}")
        text = self.toolchains_toml.read_text(encoding="utf-8")
        changed, missing = {}, []
        for name, sha in updates.items():
            pat = re.compile(rf'^(\s*{re.escape(name)}\s*=\s*")([^"\n]*)(".*)$', re.MULTILINE)
            m = pat.search(text)
            if not m:
                missing.append(name)
                continue
            if m.group(2) != sha:
                changed[name] = {"from": m.group(2), "to": sha}
                text = text[:m.start()] + m.group(1) + sha + m.group(3) + text[m.end():]
        if changed and not dry_run:
            self.atomic_write(self.toolchains_toml, text)
        return {"file": str(self.toolchains_toml), "changed": changed, "missing": missing,
                "written": bool(changed) and not dry_run}

    def sync(self, updates: Mapping[str, str], dry_run: bool = False) -> dict[str, Any]:
        """Validate everything up front so a bad SHA never leaves a half-synced pair."""
        for name, sha in updates.items():
            if not self.valid_sha(sha):
                raise ValueError(f"invalid sha for {name!r}: {sha!r}")
        out = {"json": self.sync_json(updates, dry_run)}
        if self.toolchains_toml is not None:
            out["toml"] = self.sync_toml(updates, dry_run)
        return out


# ── #499 Weekly Pareto report ────────────────────────────────────────────────


class WeeklyParetoReportBuilder:
    """Builds the weekly cost/quality/energy Pareto report (#499)."""

    def __init__(self, week_start: str = "") -> None:
        self.week_start = week_start
        self.rows: list[dict[str, Any]] = []

    def add_run(self, config: str, pass_at_1: float, usd_per_solved: float | None,
                joules_per_solved: float | None = None, local_share: float = 0.0) -> None:
        if not 0.0 <= pass_at_1 <= 1.0:
            raise ValueError("pass_at_1 must be in [0, 1]")
        if not 0.0 <= local_share <= 1.0:
            raise ValueError("local_share must be in [0, 1]")
        self.rows.append({"config": config, "pass_at_1": pass_at_1,
                          "usd_per_solved": usd_per_solved,
                          "joules_per_solved": joules_per_solved, "local_share": local_share})

    def frontier(self) -> list[dict[str, Any]]:
        """Configs not dominated on (higher pass@1, lower $/solved)."""
        pool = [r for r in self.rows if r["usd_per_solved"] is not None]
        out = []
        for r in pool:
            dominated = any(
                o is not r and o["pass_at_1"] >= r["pass_at_1"]
                and o["usd_per_solved"] <= r["usd_per_solved"]
                and (o["pass_at_1"] > r["pass_at_1"] or o["usd_per_solved"] < r["usd_per_solved"])
                for o in pool)
            if not dominated:
                out.append(r)
        return sorted(out, key=lambda r: (r["usd_per_solved"], -r["pass_at_1"], r["config"]))

    def build(self) -> dict[str, Any]:
        front = self.frontier()
        names = {r["config"] for r in front}
        return {"week_start": self.week_start, "runs": len(self.rows),
                "frontier": front,
                "dominated": [r["config"] for r in self.rows if r["config"] not in names],
                "recommended": front[0]["config"] if front else None}

    def to_markdown(self) -> str:
        rep = self.build()
        lines = [f"# Weekly Pareto Report — week of {rep['week_start'] or 'n/a'}", "",
                 f"Runs: {rep['runs']}  |  Recommended: {rep['recommended'] or 'n/a'}", "",
                 "| config | pass@1 | $/solved | J/solved | local share | frontier |",
                 "|---|---|---|---|---|---|"]
        names = {r["config"] for r in rep["frontier"]}
        for r in sorted(self.rows, key=lambda r: r["config"]):
            usd = "n/a" if r["usd_per_solved"] is None else f"{r['usd_per_solved']:.4f}"
            jou = "n/a" if r["joules_per_solved"] is None else f"{r['joules_per_solved']:.1f}"
            lines.append(f"| {r['config']} | {r['pass_at_1']:.2f} | {usd} | {jou} | "
                         f"{r['local_share']:.0%} | {'yes' if r['config'] in names else 'no'} |")
        return "\n".join(lines) + "\n"


# ── #500 Autonomous hypothesis loop ──────────────────────────────────────────

STATES = ("hypothesis", "patch_spec", "bench_verify", "keep", "revert", "auto_upgrade", "done")
_TRANSITIONS: dict[str, tuple[str, ...]] = {
    "hypothesis": ("patch_spec", "revert"),
    "patch_spec": ("bench_verify", "revert"),
    "bench_verify": ("keep", "revert"),
    "keep": ("auto_upgrade", "revert"),
    "auto_upgrade": ("done", "revert"),
    "revert": ("done",),
    "done": (),
}


class IllegalTransition(RuntimeError):
    pass


@dataclass
class HypothesisRun:
    hypothesis: str
    state: str = "hypothesis"
    patch_spec: dict[str, Any] | None = None
    bench: dict[str, Any] | None = None
    trail: list[dict[str, Any]] = field(default_factory=list)
    outcome: str | None = None


class AutonomousHypothesisLoop:
    """Hypothesis -> Sandboxed Patch Spec -> Bench Verify -> Keep/Revert ->
    Auto-Upgrade (#500). Every step is gated; anything unexpected reverts.

    Patch specs must stay inside `allowed_prefixes`, never touch
    `protected_paths`, and are bounded in size, so the loop is sandboxed by
    construction. Auto-upgrade runs only after a keep, and only when
    `auto_upgrade` is enabled — otherwise the run ends at `keep`.
    """

    def __init__(self, bench: Callable[[dict[str, Any]], Mapping[str, Any]],
                 allowed_prefixes: Sequence[str] = ("tools/", "crates/", "docs/"),
                 protected_paths: Sequence[str] = ("harness-pins.json", ".github/", "Cargo.lock"),
                 max_files: int = 5, max_changed_lines: int = 200,
                 min_gain: float = 0.01, auto_upgrade: bool = True,
                 upgrade: Callable[[HypothesisRun], Any] | None = None) -> None:
        if max_files < 1 or max_changed_lines < 1:
            raise ValueError("patch bounds must be positive")
        self.bench = bench
        self.allowed_prefixes = tuple(allowed_prefixes)
        self.protected_paths = tuple(protected_paths)
        self.max_files = max_files
        self.max_changed_lines = max_changed_lines
        self.min_gain = min_gain
        self.auto_upgrade = auto_upgrade
        self.upgrade = upgrade
        self.runs: list[HypothesisRun] = []

    # -- state machine ------------------------------------------------------
    def _go(self, run: HypothesisRun, new: str, note: str = "") -> None:
        if new not in _TRANSITIONS.get(run.state, ()):
            raise IllegalTransition(f"{run.state} -> {new}")
        run.trail.append({"from": run.state, "to": new, "note": note, "at": utc_now()})
        run.state = new

    def _revert(self, run: HypothesisRun, reason: str) -> HypothesisRun:
        if run.state != "revert":
            self._go(run, "revert", reason)
        self._go(run, "done", reason)
        run.outcome = f"reverted:{reason}"
        return run

    # -- sandbox validation -------------------------------------------------
    def validate_patch_spec(self, spec: Mapping[str, Any]) -> list[str]:
        problems: list[str] = []
        files = spec.get("files")
        if not isinstance(files, list) or not files:
            return ["no_files"]
        if len(files) > self.max_files:
            problems.append("too_many_files")
        total = 0
        for f in files:
            path = str(f.get("path", "")) if isinstance(f, Mapping) else ""
            norm = os.path.normpath(path)
            if not path or os.path.isabs(path) or norm.startswith("..") or ".." in Path(norm).parts:
                problems.append(f"path_escape:{path}")
                continue
            if any(norm == p.rstrip("/") or norm.startswith(p if p.endswith("/") else p + "/")
                   for p in self.protected_paths):
                problems.append(f"protected_path:{norm}")
            elif not any(norm.startswith(p) for p in self.allowed_prefixes):
                problems.append(f"outside_sandbox:{norm}")
            total += int(f.get("changed_lines", 0))
        if total > self.max_changed_lines:
            problems.append("patch_too_large")
        return problems

    # -- driver -------------------------------------------------------------
    def run_once(self, hypothesis: str, patch_spec: Mapping[str, Any],
                 baseline_score: float) -> HypothesisRun:
        run = HypothesisRun(hypothesis=hypothesis)
        self.runs.append(run)
        if not hypothesis.strip():
            return self._revert(run, "empty_hypothesis")
        self._go(run, "patch_spec", "spec_received")
        problems = self.validate_patch_spec(patch_spec)
        if problems:
            run.patch_spec = {"rejected": problems}
            return self._revert(run, "patch_spec_rejected:" + ",".join(problems))
        run.patch_spec = dict(patch_spec)
        self._go(run, "bench_verify", "spec_ok")
        try:
            result = dict(self.bench(dict(patch_spec)))
        except Exception as exc:  # a crashing bench is never a keep
            return self._revert(run, f"bench_error:{type(exc).__name__}")
        run.bench = result
        score = result.get("score")
        if not result.get("verified") or not isinstance(score, (int, float)):
            return self._revert(run, "bench_unverified")
        if result.get("regressions", 0) > 0:
            return self._revert(run, "bench_regressions")
        gain = float(score) - baseline_score
        if gain < self.min_gain:
            return self._revert(run, f"insufficient_gain:{gain:.4f}")
        self._go(run, "keep", f"gain={gain:.4f}")
        if not self.auto_upgrade:
            run.outcome = "kept"
            return run
        try:
            self._go(run, "auto_upgrade", "upgrade")
            if self.upgrade is not None:
                self.upgrade(run)
        except Exception as exc:
            return self._revert(run, f"upgrade_error:{type(exc).__name__}")
        self._go(run, "done", "upgraded")
        run.outcome = "upgraded"
        return run

    def summary(self) -> dict[str, Any]:
        counts: dict[str, int] = {}
        for r in self.runs:
            key = (r.outcome or "in_flight").split(":")[0]
            counts[key] = counts.get(key, 0) + 1
        return {"runs": len(self.runs), "outcomes": counts}


def self_test() -> dict[str, Any]:
    canary = HarnessbenchUpgradeCanary()
    good = [{"passed": True, "tokens": 1000, "cost_usd": 0.0}] * 4 + [{"passed": False, "tokens": 900}]
    g = canary.gate(good, baseline={"pass_at_1": 0.8, "tok_per_pass": 1000})
    assert g["pass"], g
    assert not canary.gate(good[:4])["pass"]

    env = SccacheMoldConfig().env({"RUSTFLAGS": "-C opt-level=1"})
    assert env["RUSTC_WRAPPER"] == "sccache" and "fuse-ld=mold" in env["RUSTFLAGS"]

    tel = GpuPerfPerWattTelemetry()
    tel.sample_power("gpu0", 0, 300)
    tel.sample_power("gpu0", 10, 300)
    tel.add_tokens("gpu0", 6000)
    assert tel.tok_per_joule("gpu0") == 2.0

    dm = DeadManSwitchMonitor()
    assert dm.evaluate({"settings_rejections": 0, "WrongAcc": 0, "local_share": 0.6})["healthy"]
    assert dm.evaluate({"settings_rejections": 1, "WrongAcc": 0, "local_share": 0.6})["tripped"]

    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        old = root / "wt-old"
        old.mkdir()
        (old / "f").write_text("x")
        past = time.time() - 10 * 86400
        os.utime(old / "f", (past, past))
        os.utime(old, (past, past))
        gc = WorktreeSessionGarbageCollector(worktree_root=root)
        assert gc.run()["candidates"] == 1 and old.exists()
        gc.run(apply=True)
        assert not old.exists()

        pins = root / "harness-pins.json"
        pins.write_text(json.dumps({"harness": "a" * 40}))
        tc = root / "toolchains.toml"
        tc.write_text('[pins]\nharness = "' + "a" * 40 + '"\n')
        res = PinShaSyncer(pins, tc).sync({"harness": "b" * 40})
        assert res["json"]["written"] and res["toml"]["written"]
        assert json.loads(pins.read_text())["harness"] == "b" * 40

    rep = WeeklyParetoReportBuilder("2026-05-04")
    rep.add_run("local", 0.7, 0.01, 200.0, 0.9)
    rep.add_run("cloud", 0.8, 0.20, 900.0, 0.1)
    rep.add_run("bad", 0.6, 0.30)
    assert rep.build()["recommended"] == "local" and rep.build()["dominated"] == ["bad"]

    loop = AutonomousHypothesisLoop(bench=lambda spec: {"verified": True, "score": 0.8})
    spec = {"files": [{"path": "tools/x.py", "changed_lines": 10}]}
    assert loop.run_once("tighten prompt", spec, 0.7).outcome == "upgraded"
    assert loop.run_once("bad", {"files": [{"path": "harness-pins.json"}]}, 0.7).outcome.startswith("reverted")
    return {"self_test": "PASS", "pillar": "G", "items": "#493-#500", "loop": loop.summary()}


def main() -> int:
    ap = argparse.ArgumentParser(description="Wave 5 Pillar G — fleet ops")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--gc", metavar="ROOT", help="scan ROOT for stale wt-* worktrees")
    ap.add_argument("--apply", action="store_true", help="with --gc: actually delete (default is dry-run)")
    args = ap.parse_args()
    if args.self_test:
        print(json.dumps(self_test(), indent=2))
        return 0
    if args.gc:
        print(json.dumps(WorktreeSessionGarbageCollector(args.gc).run(apply=args.apply), indent=2))
        return 0
    ap.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
