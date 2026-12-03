#!/usr/bin/env python3
"""
Wave 5 Pillar B — Dual-GPU Routing, Cost/Energy Accounting & Fleet Guardrails
(#417-#430).

  - #417/#418 `DualGpuThompsonRouter`: Beta-Bernoulli Thompson sampling across
    `gpu0_inkling` and `gpu1_qwen`, updated only from *verified* Loopgate
    outcomes, combined with a task-complexity split (fast edit/verify -> GPU 0,
    multi-file synthesis -> GPU 1).
  - #419 `SpeculativeLocalEscalator`: answer locally first, escalate to cloud
    only when the local confidence gate fails.
  - #421 `ContextCompactionGuard`: 48K token threshold compaction planner.
  - #422 `SemanticResponseCache`: TTL + LRU cache over exact/normalized queries.
  - #423 `ParetoCostEnergyLedger`: `$/solved-task` and `J/solved-task`.
  - #424 `SessionSpinCircuitBreaker`: alerts after >15 read-only turns.
  - #425 `QosLaneScheduler`: interactive > background lane scheduling.
  - #426 `UncertaintyShadowSampler`: boundary sampling for 0.35 < p_conf < 0.75.
  - #427 `LocalShareAutoPromoter`: steps local share as shadow agreement
    crosses 70% / 80% / 90%.
  - #428/#429 `UdsZeroCopyTransportSpec`: UDS frame spec + zero-copy budget.
  - #430 `EvoOffPeakScheduler`: opportunistic evo work honouring the
    07:00Z-10:00Z judge blackout.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import re
import struct
import time
import zlib
from collections import OrderedDict, defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from datetime import time as dtime
from typing import Any, Iterable, Sequence

# ── Shared constants ─────────────────────────────────────────────────────────

GPU0 = "gpu0_inkling"
GPU1 = "gpu1_qwen"
GPUS: tuple[str, ...] = (GPU0, GPU1)

DEFAULT_ALPHA = 1.0
DEFAULT_BETA = 1.0
DEFAULT_EPSILON = 0.05

COMPLEXITY_FAST = "fast_edit_verify"
COMPLEXITY_SYNTH = "multi_file_synthesis"
COMPLEXITY_HEAVY = "heavy_reasoning"
COMPLEXITY_LEVELS: tuple[str, ...] = (COMPLEXITY_FAST, COMPLEXITY_SYNTH, COMPLEXITY_HEAVY)

COMPLEXITY_PREFERENCE: dict[str, str] = {
    COMPLEXITY_FAST: GPU0,
    COMPLEXITY_SYNTH: GPU1,
    COMPLEXITY_HEAVY: GPU1,
}

CONTEXT_COMPACT_TOKEN_THRESHOLD = 48_000
SPIN_READONLY_TURN_LIMIT = 15
UNCERTAINTY_LOW = 0.35
UNCERTAINTY_HIGH = 0.75
LOCAL_SHARE_STEPS: tuple[tuple[float, int], ...] = ((0.70, 1), (0.80, 2), (0.90, 3))
EVO_BLACKOUT_START = dtime(7, 0)
EVO_BLACKOUT_END = dtime(10, 0)

_READ_ONLY_TOOLS = {
    "read", "grep", "glob", "git_diff", "git_blame", "git_show",
    "git_branch_info", "observe", "list",
}
_MUTATING_TOOLS = {"edit", "write", "bash", "check", "run_code", "task", "note"}
_SYNTH_HINTS = (
    "synthes", "scaffold", "generate", "new module", "new file", "implement",
    "author", "refactor", "multi-file", "multifile", "greenfield", "port",
)
_FAST_HINTS = ("verify", "lint", "format", "typo", "rename", "one-line",
               "single edit", "quick fix", "check ", "review diff")


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def clamp(x: float, lo: float, hi: float) -> float:
    return lo if x < lo else hi if x > hi else x


# ── #417/#418 Dual-GPU Thompson router ───────────────────────────────────────


@dataclass
class ArmStats:
    alpha: float = DEFAULT_ALPHA
    beta: float = DEFAULT_BETA
    pulls: int = 0
    wins: int = 0
    losses: int = 0
    ignored: int = 0

    @property
    def mean(self) -> float:
        return self.alpha / (self.alpha + self.beta)

    @property
    def observed(self) -> int:
        return self.wins + self.losses

    def as_dict(self) -> dict[str, Any]:
        return {
            "alpha": round(self.alpha, 6), "beta": round(self.beta, 6),
            "mean": round(self.mean, 6), "pulls": self.pulls,
            "wins": self.wins, "losses": self.losses, "ignored": self.ignored,
        }


class DualGpuThompsonRouter:
    """Beta-Bernoulli Thompson sampling over the two GPUs (#417) plus the
    task-complexity split (#418)."""

    def __init__(self, rng: random.Random | None = None, epsilon: float = DEFAULT_EPSILON,
                 prior_alpha: float = DEFAULT_ALPHA, prior_beta: float = DEFAULT_BETA,
                 min_pulls: int = 8) -> None:
        if not 0.0 <= epsilon <= 1.0:
            raise ValueError("epsilon must be in [0, 1]")
        if prior_alpha <= 0 or prior_beta <= 0:
            raise ValueError("priors must be positive")
        self.rng = rng or random.Random(0xC0FFEE)
        self.epsilon = epsilon
        self.prior_alpha = prior_alpha
        self.prior_beta = prior_beta
        self.min_pulls = min_pulls
        self.arms: dict[str, ArmStats] = {g: ArmStats(prior_alpha, prior_beta) for g in GPUS}
        self.decisions: list[dict[str, Any]] = []

    @staticmethod
    def classify_task(task: dict[str, Any]) -> str:
        files = int(task.get("files_touched", task.get("files", 1)) or 1)
        explicit = task.get("complexity")
        if explicit in COMPLEXITY_LEVELS:
            return str(explicit)
        text = " ".join(str(task.get(k, "")) for k in ("title", "prompt", "description", "task")).lower()
        if files >= 2 or any(h in text for h in _SYNTH_HINTS):
            return COMPLEXITY_SYNTH
        if files <= 1 and (any(h in text for h in _FAST_HINTS) or task.get("kind") == "verify"):
            return COMPLEXITY_FAST
        return COMPLEXITY_HEAVY

    def _sample(self, arm: ArmStats) -> float:
        return self.rng.betavariate(arm.alpha, arm.beta)

    def _explore(self) -> str:
        untried = [g for g in GPUS if self.arms[g].pulls < self.min_pulls]
        if untried:
            return self.rng.choice(untried)
        return min(GPUS, key=lambda g: self.arms[g].pulls)

    def choose(self, task: dict[str, Any]) -> dict[str, Any]:
        complexity = self.classify_task(task)
        preferred = COMPLEXITY_PREFERENCE[complexity]
        if self.rng.random() < self.epsilon:
            gpu = self._explore()
            reason = "epsilon_explore"
        else:
            samples = {g: self._sample(self.arms[g]) for g in GPUS}
            gpu = max(GPUS, key=lambda g: (samples[g], 1.0 if g == preferred else 0.0))
            reason = "thompson"
        if gpu != preferred and self.arms[gpu].pulls < self.min_pulls:
            gpu, reason = preferred, "complexity_split_cold_start"
        self.arms[gpu].pulls += 1
        record = {"gpu": gpu, "complexity": complexity, "preferred": preferred,
                  "reason": reason, "task_id": task.get("id")}
        self.decisions.append(record)
        return record

    def record_outcome(self, gpu: str, verified: bool | None, success: bool | None = None,
                       tokens: int = 0, cost_usd: float = 0.0, joules: float = 0.0) -> dict[str, Any]:
        """Update a Beta arm. Only *verified* outcomes move the posterior (#417)."""
        if gpu not in self.arms:
            raise KeyError(f"unknown gpu {gpu!r}")
        arm = self.arms[gpu]
        if verified is not True:
            arm.ignored += 1
            return {"gpu": gpu, "updated": False, "reason": "unverified_outcome",
                    "ignored": arm.ignored}
        win = bool(success)
        if win:
            arm.wins += 1
            arm.alpha += 1.0
        else:
            arm.losses += 1
            arm.beta += 1.0
        return {"gpu": gpu, "updated": True, "win": win,
                "posterior_mean": round(arm.mean, 6), "tokens": tokens,
                "cost_usd": cost_usd, "joules": joules}

    def regret_snapshot(self) -> dict[str, Any]:
        best = max(self.arms[g].mean for g in GPUS)
        return {"arms": {g: self.arms[g].as_dict() for g in GPUS},
                "best_mean": round(best, 6),
                "exploration_gap": round(sum(best - self.arms[g].mean for g in GPUS), 6)}


# ── #419 Speculative local escalation ────────────────────────────────────────


class SpeculativeLocalEscalator:
    """Speculate locally; escalate to cloud only when local confidence fails."""

    def __init__(self, local_confidence_floor: float = 0.72,
                 max_local_speculations: int = 2,
                 local_cost_usd: float = 0.0, cloud_cost_usd: float = 0.004) -> None:
        if not 0.0 <= local_confidence_floor <= 1.0:
            raise ValueError("local_confidence_floor must be in [0, 1]")
        self.floor = local_confidence_floor
        self.max_local_speculations = max_local_speculations
        self.local_cost_usd = local_cost_usd
        self.cloud_cost_usd = cloud_cost_usd
        self.stats = {"local_accepted": 0, "escalated": 0, "local_attempts": 0,
                      "cloud_calls": 0, "cost_usd": 0.0}

    def attempt(self, local_confidence: float, attempts: int = 0) -> dict[str, Any]:
        self.stats["local_attempts"] += 1
        if local_confidence >= self.floor and attempts < self.max_local_speculations:
            self.stats["local_accepted"] += 1
            self.stats["cost_usd"] += self.local_cost_usd
            return {"action": "accept_local", "confidence": round(local_confidence, 4),
                    "escalated": False, "attempts": attempts}
        self.stats["escalated"] += 1
        self.stats["cloud_calls"] += 1
        self.stats["cost_usd"] += self.cloud_cost_usd
        return {"action": "escalate_cloud", "confidence": round(local_confidence, 4),
                "escalated": True, "attempts": attempts,
                "reason": "attempts_exhausted" if attempts >= self.max_local_speculations
                          else "confidence_below_floor"}

    def summary(self) -> dict[str, Any]:
        a = self.stats["local_attempts"]
        return {**self.stats,
                "local_accept_rate": round(self.stats["local_accepted"] / a, 4) if a else 0.0}


# ── #421 Context compaction guard ────────────────────────────────────────────


class ContextCompactionGuard:
    """Keeps the working context under the 48K token threshold (#421)."""

    def __init__(self, threshold: int = CONTEXT_COMPACT_TOKEN_THRESHOLD,
                 reserve_tokens: int = 4_096, keep_recent_turns: int = 6) -> None:
        if threshold <= reserve_tokens:
            raise ValueError("threshold must exceed reserve_tokens")
        self.threshold = threshold
        self.reserve_tokens = reserve_tokens
        self.keep_recent_turns = keep_recent_turns
        self.compactions = 0

    def budget(self) -> dict[str, Any]:
        usable = self.threshold - self.reserve_tokens
        return {"threshold": self.threshold, "reserve": self.reserve_tokens,
                "usable": usable, "headroom": usable}

    def measure(self, turns: Sequence[dict[str, Any]]) -> int:
        return sum(int(t.get("tokens", 0)) for t in turns)

    def plan(self, turns: Sequence[dict[str, Any]]) -> dict[str, Any]:
        total = self.measure(turns)
        usable = self.threshold - self.reserve_tokens
        if total <= usable:
            return {"needed": False, "tokens": total, "usable": usable,
                    "compact": [], "keep": list(range(len(turns))), "saved": 0,
                    "compactions": self.compactions}
        self.compactions += 1
        keep_from = max(0, len(turns) - self.keep_recent_turns)
        running = sum(int(t.get("tokens", 0)) for t in turns[keep_from:])
        while running > usable and keep_from < len(turns) - 1:
            running -= int(turns[keep_from].get("tokens", 0))
            keep_from += 1
        while keep_from > 0 and running + int(turns[keep_from - 1].get("tokens", 0)) <= usable:
            keep_from -= 1
            running += int(turns[keep_from].get("tokens", 0))
        keep = set(range(keep_from, len(turns)))
        compact = [i for i in range(len(turns)) if i not in keep]
        saved = sum(int(turns[i].get("tokens", 0)) for i in compact)
        return {"needed": True, "tokens": total, "usable": usable, "compact": compact,
                "keep": sorted(keep), "saved": saved, "projected_tokens": total - saved,
                "summary_tokens": max(64, saved // 8), "compactions": self.compactions}


# ── #422 Semantic response cache ─────────────────────────────────────────────


class SemanticResponseCache:
    """TTL + LRU cache keyed on normalized queries (#422)."""

    _WS = re.compile(r"\s+")
    _PUNCT = re.compile(r"[^\w\s]|_", re.UNICODE)

    def __init__(self, max_entries: int = 256, ttl_seconds: float = 900.0,
                 clock: Any = time.monotonic) -> None:
        if max_entries < 1:
            raise ValueError("max_entries must be >= 1")
        if ttl_seconds <= 0:
            raise ValueError("ttl_seconds must be positive")
        self.max_entries = max_entries
        self.ttl = ttl_seconds
        self.clock = clock
        self._data: OrderedDict[str, tuple[float, Any, str]] = OrderedDict()
        self.hits = 0
        self.misses = 0
        self.evictions = 0
        self.expirations = 0

    @classmethod
    def normalize(cls, query: str) -> str:
        q = cls._PUNCT.sub(" ", str(query).lower())
        return cls._WS.sub(" ", q).strip()

    def get(self, query: str) -> Any | None:
        key = self.normalize(query)
        entry = self._data.get(key)
        if entry is None:
            self.misses += 1
            return None
        stored_at, value, _ = entry
        if self.clock() - stored_at > self.ttl:
            del self._data[key]
            self.expirations += 1
            self.misses += 1
            return None
        self._data.move_to_end(key)
        self.hits += 1
        return value

    def put(self, query: str, value: Any) -> str:
        key = self.normalize(query)
        if key in self._data:
            self._data.move_to_end(key)
        self._data[key] = (self.clock(), value, str(query))
        while len(self._data) > self.max_entries:
            self._data.popitem(last=False)
            self.evictions += 1
        return key

    def stats(self) -> dict[str, Any]:
        total = self.hits + self.misses
        return {"size": len(self._data), "max_entries": self.max_entries,
                "ttl_seconds": self.ttl, "hits": self.hits, "misses": self.misses,
                "evictions": self.evictions, "expirations": self.expirations,
                "hit_rate": round(self.hits / total, 4) if total else 0.0}

    def clear(self) -> None:
        self._data.clear()


# ── #423 Pareto cost / energy ledger ────────────────────────────────────────


class ParetoCostEnergyLedger:
    """Tracks `$/solved-task` and `J/solved-task` per track (#423)."""

    def __init__(self) -> None:
        self.rows: list[dict[str, Any]] = []

    def record(self, track: str, cost_usd: float, joules: float, solved: bool,
               tokens: int = 0, task_id: str | None = None) -> dict[str, Any]:
        if cost_usd < 0 or joules < 0 or tokens < 0:
            raise ValueError("cost_usd, joules and tokens must be non-negative")
        row = {"track": track, "cost_usd": float(cost_usd), "joules": float(joules),
               "solved": bool(solved), "tokens": int(tokens), "task_id": task_id}
        self.rows.append(row)
        return row

    def aggregate(self, track: str | None = None) -> dict[str, Any]:
        rows = self.rows if track is None else [r for r in self.rows if r["track"] == track]
        n_solved = sum(1 for r in rows if r["solved"])
        cost = sum(r["cost_usd"] for r in rows)
        joules = sum(r["joules"] for r in rows)
        tokens = sum(r["tokens"] for r in rows)
        return {
            "track": track or "all", "tasks": len(rows), "solved": n_solved,
            "solve_rate": round(n_solved / len(rows), 4) if rows else 0.0,
            "total_cost_usd": round(cost, 6), "total_joules": round(joules, 3),
            "usd_per_solved_task": round(cost / n_solved, 6) if n_solved else None,
            "joules_per_solved_task": round(joules / n_solved, 3) if n_solved else None,
            "tokens_per_joule": round(tokens / joules, 3) if joules > 0 else None,
        }

    def pareto_frontier(self) -> dict[str, Any]:
        """Non-dominated (usd, joules) points per track, over solved work."""
        tracks = sorted({r["track"] for r in self.rows if r["solved"]})
        pts = []
        for trk in tracks:
            agg = self.aggregate(trk)
            pts.append({"track": trk, "usd_per_solved_task": agg["usd_per_solved_task"],
                        "joules_per_solved_task": agg["joules_per_solved_task"]})
        pts.sort(key=lambda p: (p["usd_per_solved_task"], p["joules_per_solved_task"]))
        keep: list[dict[str, Any]] = []
        best_energy = math.inf
        for p in pts:
            if p["joules_per_solved_task"] < best_energy:
                keep.append(p)
                best_energy = p["joules_per_solved_task"]
        return {"frontier": keep, "dominated": [p for p in pts if p not in keep]}


# ── #424 Session spin circuit breaker ────────────────────────────────────────


class SessionSpinCircuitBreaker:
    """Trips when a session burns >15 consecutive read-only turns (#424)."""

    def __init__(self, limit: int = SPIN_READONLY_TURN_LIMIT,
                 mutating_tools: Iterable[str] | None = None) -> None:
        if limit < 1:
            raise ValueError("limit must be >= 1")
        self.limit = limit
        self.mutating = set(mutating_tools) if mutating_tools is not None else set(_MUTATING_TOOLS)
        self.readonly_streak = 0
        self.total_turns = 0
        self.trips = 0
        self.state = "closed"
        self.events: list[dict[str, Any]] = []

    def is_read_only(self, tool: str) -> bool:
        return tool not in self.mutating

    def observe(self, tool: str, session_id: str = "default") -> dict[str, Any]:
        self.total_turns += 1
        ro = self.is_read_only(tool)
        if ro:
            self.readonly_streak += 1
        else:
            self.readonly_streak = 0
            self.state = "closed"
        tripped_now = False
        if self.readonly_streak > self.limit and self.state != "tripped":
            self.state = "tripped"
            self.trips += 1
            tripped_now = True
            self.events.append({"session_id": session_id, "turn": self.total_turns,
                                "streak": self.readonly_streak, "at": utc_now()})
        return {"tool": tool, "read_only": ro, "streak": self.readonly_streak,
                "state": self.state, "alert": self.state == "tripped",
                "tripped_now": tripped_now}

    def reset(self) -> None:
        self.readonly_streak = 0
        self.state = "closed"

    def snapshot(self) -> dict[str, Any]:
        return {"state": self.state, "streak": self.readonly_streak, "limit": self.limit,
                "total_turns": self.total_turns, "trips": self.trips,
                "events": list(self.events)}


# ── #425 QoS lane scheduler ──────────────────────────────────────────────────


@dataclass
class _LaneJob:
    seq: int
    priority_key: int
    job_id: str
    lane: str
    payload: dict[str, Any] = field(default_factory=dict)


class QosLaneScheduler:
    """Strict priority lanes: interactive > default > background, FIFO within
    a lane. Background jobs that wait `starvation_turns` submissions behind
    the newest job are promoted once so they cannot starve forever (#425)."""

    LANES: dict[str, int] = {"interactive": 0, "default": 1, "background": 2}

    def __init__(self, background_starvation_turns: int = 8) -> None:
        if background_starvation_turns < 1:
            raise ValueError("background_starvation_turns must be >= 1")
        self.starvation_turns = background_starvation_turns
        self._queue: list[_LaneJob] = []
        self._seq = 0
        self.served: list[str] = []

    def submit(self, job_id: str, lane: str = "default",
               payload: dict[str, Any] | None = None) -> dict[str, Any]:
        if lane not in self.LANES:
            raise KeyError(f"unknown lane {lane!r}")
        self._seq += 1
        self._queue.append(_LaneJob(self._seq, self.LANES[lane], job_id, lane, payload or {}))
        return {"job_id": job_id, "lane": lane, "queue_depth": len(self._queue)}

    def _starved_background(self) -> _LaneJob | None:
        for job in self._queue:  # queue is in submission order
            if job.lane == "background" and self._seq - job.seq >= self.starvation_turns:
                return job
        return None

    def next(self) -> dict[str, Any] | None:
        if not self._queue:
            return None
        job = self._starved_background()
        promoted = job is not None
        if job is None:
            job = min(self._queue, key=lambda j: (j.priority_key, j.seq))
        self._queue.remove(job)
        self.served.append(job.job_id)
        return {"job_id": job.job_id, "lane": job.lane, "promoted": promoted,
                "queue_depth": len(self._queue)}

    def drain(self) -> list[str]:
        out: list[str] = []
        while (nxt := self.next()) is not None:
            out.append(nxt["job_id"])
        return out

    def depth(self) -> dict[str, int]:
        counts = {lane: 0 for lane in self.LANES}
        for job in self._queue:
            counts[job.lane] += 1
        return counts


# ── #426 Uncertainty shadow sampler ──────────────────────────────────────────


class UncertaintyShadowSampler:
    """Shadow-samples the boundary band 0.35 < p_conf < 0.75 (#426)."""

    def __init__(self, low: float = UNCERTAINTY_LOW, high: float = UNCERTAINTY_HIGH,
                 max_samples: int = 64) -> None:
        if not 0.0 <= low < high <= 1.0:
            raise ValueError("need 0 <= low < high <= 1")
        if max_samples < 1:
            raise ValueError("max_samples must be >= 1")
        self.low, self.high = low, high
        self.max_samples = max_samples
        self.samples: list[dict[str, Any]] = []
        self.considered = 0
        self.sampled = 0
        self.dropped = 0

    def in_band(self, p_conf: float) -> bool:
        return self.low < p_conf < self.high

    def observe(self, p_conf: float, task_id: str | None = None,
                metadata: dict[str, Any] | None = None) -> dict[str, Any]:
        self.considered += 1
        if not self.in_band(p_conf):
            return {"sampled": False, "reason": "outside_boundary_band",
                    "p_conf": round(p_conf, 4)}
        if len(self.samples) >= self.max_samples:
            self.samples.pop(0)  # keep the freshest boundary evidence
            self.dropped += 1
        self.sampled += 1
        self.samples.append({"p_conf": round(p_conf, 6), "task_id": task_id,
                             "metadata": metadata or {}, "at": utc_now()})
        return {"sampled": True, "reason": "boundary_band", "p_conf": round(p_conf, 4)}

    def label(self, task_id: str | None, agreed: bool) -> int:
        updated = 0
        for rec in self.samples:
            if rec["task_id"] == task_id and "agreed" not in rec:
                rec["agreed"] = bool(agreed)
                updated += 1
        return updated

    def summary(self) -> dict[str, Any]:
        labeled = [r for r in self.samples if "agreed" in r]
        agree = sum(1 for r in labeled if r["agreed"])
        return {"band": [self.low, self.high], "considered": self.considered,
                "sampled": self.sampled, "buffered": len(self.samples),
                "dropped": self.dropped, "labeled": len(labeled),
                "agreement_rate": round(agree / len(labeled), 4) if labeled else None}


# ── #427 Local-share auto promoter ───────────────────────────────────────────

LOCAL_SHARE_LADDER: tuple[float, ...] = (0.50, 0.65, 0.80, 0.90)


class LocalShareAutoPromoter:
    """Steps the local share up as shadow agreement crosses 70/80/90% (#427).

    Step 0 = baseline share; steps 1..3 unlock at agreement >= 70/80/90%.
    Falling below a threshold demotes, so promotion is always evidence-backed.
    """

    def __init__(self, steps: Sequence[tuple[float, int]] = LOCAL_SHARE_STEPS,
                 ladder: Sequence[float] = LOCAL_SHARE_LADDER,
                 min_shadow_samples: int = 20, require_verified: bool = True) -> None:
        if not steps:
            raise ValueError("steps must not be empty")
        self.steps = sorted(steps, key=lambda s: s[0])
        if any(s[1] <= 0 for s in self.steps):
            raise ValueError("step indices must be positive")
        if len(ladder) <= max(s[1] for s in self.steps):
            raise ValueError("ladder too short for steps")
        self.ladder = tuple(ladder)
        self.min_shadow_samples = min_shadow_samples
        self.require_verified = require_verified
        self.step = 0
        self.agree = 0
        self.total = 0
        self.history: list[dict[str, Any]] = []

    @property
    def agreement(self) -> float:
        return self.agree / self.total if self.total else 0.0

    def record(self, shadow_agreement: bool, verified: bool = True) -> dict[str, Any]:
        if self.require_verified and not verified:
            return {"recorded": False, "reason": "unverified", "step": self.step}
        self.total += 1
        self.agree += 1 if shadow_agreement else 0
        return {"recorded": True, "step": self.step,
                "agreement": round(self.agreement, 4), "total": self.total}

    def target_step(self) -> int:
        if self.total < self.min_shadow_samples:
            return self.step  # not enough evidence to move either way
        target = 0
        for threshold, step in self.steps:
            if self.agreement >= threshold:
                target = max(target, step)
        return target

    def evaluate(self) -> dict[str, Any]:
        target = self.target_step()
        prev = self.step
        if target == prev:
            return {"promoted": False, "demoted": False, "step": prev,
                    "local_share": self.local_share(), "agreement": round(self.agreement, 4)}
        self.step = target
        entry = {"from": prev, "to": target, "agreement": round(self.agreement, 4),
                 "total": self.total, "at": utc_now()}
        self.history.append(entry)
        return {"promoted": target > prev, "demoted": target < prev, "from": prev,
                "to": target, "local_share": self.local_share(),
                "agreement": round(self.agreement, 4)}

    def local_share(self) -> float:
        return self.ladder[self.step]


# ── #428/#429 UDS zero-copy transport spec ───────────────────────────────────


@dataclass(frozen=True)
class UdsFrame:
    kind: str
    seq: int
    payload_bytes: int
    zero_copy: bool
    fd_passing: bool
    crc32: int

    def as_dict(self) -> dict[str, Any]:
        return {"kind": self.kind, "seq": self.seq, "payload_bytes": self.payload_bytes,
                "zero_copy": self.zero_copy, "fd_passing": self.fd_passing,
                "crc32": f"{self.crc32:08x}"}


class UdsZeroCopyTransportSpec:
    """Unix-domain-socket frame spec + zero-copy budget (#428, #429).

    Wire header (24 bytes, little-endian):
      magic[4]='AXUD' | version u8 | kind u8 | flags u16 | seq u32 |
      length u32 | crc32 u32 | reserved u32
    Payloads >= ZERO_COPY_THRESHOLD travel via memfd/SCM_RIGHTS fd passing
    (flag bit 0) instead of being copied through the socket buffer.
    """

    MAGIC = b"AXUD"
    VERSION = 1
    HEADER_BYTES = 24
    MAX_FRAME_BYTES = 1 << 20
    ZERO_COPY_THRESHOLD = 4096
    FLAG_FD_PASSING = 0x1
    SUPPORTED_KINDS = ("hello", "route", "token_stream", "telemetry", "cancel", "bye")
    _HEADER = struct.Struct("<4sBBHIIII")

    def __init__(self, socket_path: str = "/run/axon/forge-inkling.sock",
                 max_inflight: int = 32) -> None:
        if max_inflight < 1:
            raise ValueError("max_inflight must be >= 1")
        assert self._HEADER.size == self.HEADER_BYTES
        self.socket_path = socket_path
        self.max_inflight = max_inflight
        self.inflight = 0
        self.tx_frames = 0
        self.tx_bytes = 0
        self.zero_copy_frames = 0
        self.rejections: dict[str, int] = defaultdict(int)

    def build_frame(self, kind: str, payload: bytes | bytearray | memoryview,
                    seq: int = 0) -> UdsFrame:
        if kind not in self.SUPPORTED_KINDS:
            raise KeyError(f"unsupported frame kind {kind!r}")
        if seq < 0 or seq > 0xFFFFFFFF:
            raise ValueError("seq out of u32 range")
        view = memoryview(payload)
        size = view.nbytes
        if size > self.MAX_FRAME_BYTES:
            self.rejections["frame_too_large"] += 1
            raise ValueError(f"frame exceeds {self.MAX_FRAME_BYTES} bytes")
        zero_copy = size >= self.ZERO_COPY_THRESHOLD
        return UdsFrame(kind, seq, size, zero_copy, zero_copy, zlib.crc32(view) & 0xFFFFFFFF)

    def encode_header(self, frame: UdsFrame) -> bytes:
        flags = self.FLAG_FD_PASSING if frame.fd_passing else 0
        return self._HEADER.pack(self.MAGIC, self.VERSION, self.SUPPORTED_KINDS.index(frame.kind),
                                 flags, frame.seq, frame.payload_bytes, frame.crc32, 0)

    def decode_header(self, raw: bytes) -> dict[str, Any]:
        if len(raw) != self.HEADER_BYTES:
            raise ValueError("bad header length")
        magic, version, kind, flags, seq, length, crc, _ = self._HEADER.unpack(raw)
        if magic != self.MAGIC:
            raise ValueError("bad magic")
        if version != self.VERSION:
            raise ValueError(f"unsupported version {version}")
        if kind >= len(self.SUPPORTED_KINDS):
            raise ValueError("unknown kind")
        return {"kind": self.SUPPORTED_KINDS[kind], "flags": flags, "seq": seq,
                "length": length, "crc32": crc,
                "fd_passing": bool(flags & self.FLAG_FD_PASSING)}

    def can_send(self) -> bool:
        return self.inflight < self.max_inflight

    def send(self, kind: str, payload: bytes | bytearray | memoryview,
             seq: int = 0) -> dict[str, Any]:
        if not self.can_send():
            self.rejections["backpressure"] += 1
            return {"ok": False, "reason": "backpressure", "inflight": self.inflight}
        frame = self.build_frame(kind, payload, seq=seq)
        self.inflight += 1
        self.tx_frames += 1
        self.tx_bytes += frame.payload_bytes + self.HEADER_BYTES
        if frame.zero_copy:
            self.zero_copy_frames += 1
        return {"ok": True, "frame": frame.as_dict(), "inflight": self.inflight,
                "wire_bytes": frame.payload_bytes + self.HEADER_BYTES}

    def complete(self) -> dict[str, Any]:
        self.inflight = max(0, self.inflight - 1)
        return {"inflight": self.inflight}

    def stats(self) -> dict[str, Any]:
        return {"socket_path": self.socket_path, "header_bytes": self.HEADER_BYTES,
                "max_frame_bytes": self.MAX_FRAME_BYTES,
                "zero_copy_threshold": self.ZERO_COPY_THRESHOLD,
                "tx_frames": self.tx_frames, "tx_bytes": self.tx_bytes,
                "zero_copy_frames": self.zero_copy_frames,
                "zero_copy_ratio": round(self.zero_copy_frames / self.tx_frames, 4)
                if self.tx_frames else 0.0,
                "rejections": dict(self.rejections)}


# ── #430 Evo off-peak scheduler ──────────────────────────────────────────────


class EvoOffPeakScheduler:
    """Opportunistic evo work strictly outside the 07:00Z-10:00Z blackout (#430)."""

    def __init__(self, blackout_start: dtime = EVO_BLACKOUT_START,
                 blackout_end: dtime = EVO_BLACKOUT_END,
                 max_runtime_minutes: int = 240,
                 host_load_threshold: float = 0.85) -> None:
        if blackout_start == blackout_end:
            raise ValueError("blackout window is degenerate")
        if max_runtime_minutes < 1:
            raise ValueError("max_runtime_minutes must be >= 1")
        self.start = blackout_start
        self.end = blackout_end
        self.max_runtime_minutes = max_runtime_minutes
        self.host_load_threshold = host_load_threshold

    @staticmethod
    def _as_utc(value: datetime | None) -> datetime:
        if value is None:
            return datetime.now(timezone.utc)
        if value.tzinfo is None:
            return value.replace(tzinfo=timezone.utc)
        return value.astimezone(timezone.utc)

    def in_blackout(self, when: datetime | None = None) -> bool:
        t = self._as_utc(when).time()
        if self.start < self.end:
            return self.start <= t < self.end
        return t >= self.start or t < self.end  # window wraps midnight

    def minutes_until_window_end(self, when: datetime | None = None) -> int:
        dt = self._as_utc(when)
        if not self.in_blackout(dt):
            return 0
        end = dt.replace(hour=self.end.hour, minute=self.end.minute, second=0, microsecond=0)
        if end <= dt:
            end += timedelta(days=1)
        return int((end - dt).total_seconds() // 60)

    def minutes_until_next_blackout(self, when: datetime | None = None) -> int:
        dt = self._as_utc(when)
        if self.in_blackout(dt):
            return 0
        start = dt.replace(hour=self.start.hour, minute=self.start.minute, second=0, microsecond=0)
        if start <= dt:
            start += timedelta(days=1)
        return int((start - dt).total_seconds() // 60)

    def schedule(self, job: dict[str, Any], when: datetime | None = None,
                 host_load: float = 0.0, gpu_busy: bool = False) -> dict[str, Any]:
        dt = self._as_utc(when)
        est = int(job.get("est_minutes", 30))
        if self.in_blackout(dt):
            return {"allowed": False, "action": "defer_judge_blackout",
                    "minutes_until_window_end": self.minutes_until_window_end(dt)}
        if host_load > self.host_load_threshold:
            return {"allowed": False, "action": "defer_host_loaded", "host_load": host_load}
        if gpu_busy:
            return {"allowed": False, "action": "defer_gpu_busy"}
        if est > self.max_runtime_minutes:
            return {"allowed": False, "action": "refuse_over_runtime_cap",
                    "est_minutes": est, "cap": self.max_runtime_minutes}
        until = self.minutes_until_next_blackout(dt)
        if est > until:
            return {"allowed": False, "action": "defer_would_cross_blackout",
                    "est_minutes": est, "minutes_until_blackout": until}
        return {"allowed": True, "action": "run_preemptible", "est_minutes": est,
                "graceful_stop_seconds": 2, "job_id": job.get("id")}


def self_test() -> dict[str, Any]:
    router = DualGpuThompsonRouter(rng=random.Random(1))
    for i in range(30):
        pick = router.choose({"id": f"t{i}", "files_touched": 1 if i % 2 else 3,
                              "title": "verify lint" if i % 2 else "synthesize module"})
        router.record_outcome(pick["gpu"], verified=True, success=pick["gpu"] == pick["preferred"])
    assert router.classify_task({"files_touched": 1, "title": "verify lint"}) == COMPLEXITY_FAST
    assert router.classify_task({"files_touched": 3}) == COMPLEXITY_SYNTH
    assert sum(a.observed for a in router.arms.values()) == 30

    esc = SpeculativeLocalEscalator()
    assert esc.attempt(0.9)["action"] == "accept_local"
    assert esc.attempt(0.2)["action"] == "escalate_cloud"

    guard = ContextCompactionGuard()
    plan = guard.plan([{"tokens": 9000} for _ in range(8)])
    assert plan["needed"] and plan["saved"] > 0 and plan["projected_tokens"] <= plan["usable"]

    cache = SemanticResponseCache(max_entries=4, ttl_seconds=5)
    cache.put("Fix  Bug in  parser!!", {"ok": True})
    assert cache.get("fix bug in PARSER") == {"ok": True}

    ledger = ParetoCostEnergyLedger()
    ledger.record("b", 0.1, 500.0, True, tokens=1000)
    assert ledger.aggregate("b")["usd_per_solved_task"] == 0.1

    cb = SessionSpinCircuitBreaker()
    for _ in range(16):
        cb.observe("read")
    assert cb.snapshot()["state"] == "tripped"

    sched = QosLaneScheduler()
    sched.submit("bg", "background")
    sched.submit("int", "interactive")
    assert sched.next()["job_id"] == "int"

    us = UncertaintyShadowSampler()
    assert us.observe(0.5)["sampled"] and not us.observe(0.9)["sampled"]

    promoter = LocalShareAutoPromoter(min_shadow_samples=10)
    for _ in range(12):
        promoter.record(True)
    assert promoter.evaluate()["promoted"] and promoter.step == 3

    spec = UdsZeroCopyTransportSpec()
    res = spec.send("token_stream", b"x" * 8192)
    assert res["ok"] and res["frame"]["zero_copy"]

    evo = EvoOffPeakScheduler()
    assert not evo.schedule({"id": "j"}, datetime(2026, 5, 1, 8, 30, tzinfo=timezone.utc))["allowed"]
    assert evo.schedule({"id": "j"}, datetime(2026, 5, 1, 12, 0, tzinfo=timezone.utc))["allowed"]
    return {"self_test": "PASS", "pillar": "B", "items": "#417-#430",
            "router": router.regret_snapshot()["arms"]}


def main() -> int:
    ap = argparse.ArgumentParser(description="Wave 5 Pillar B — routing, economics & guardrails")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        print(json.dumps(self_test(), indent=2))
        return 0
    ap.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
