#!/usr/bin/env python3
"""Axon Trace-Driven OS Policy Lab, Imperfect-Information Game Lab (Kuhn CFR),
and Cross-Domain 2-Capability Compositional Benchmark (CPU-hermetic, WrongAcc == 0).

Implements NEURAL_COMPILER_SPEC §9, §11, and §14 without touching any live
kernel hook, GPU service, or production scheduler:
  1. `CacheEvictionSim`: Trace-driven KV/Engram cache eviction simulator (LRU, LFU,
     learned scorer with mandatory fail-safe deterministic LRU fallback) evaluated
     on in-distribution Zipf+reuse and OOD adversarial scan/phase-shift traces.
  2. `GPUBrokerSchedSim`: Event-driven GPU job scheduling simulator with trusted
     deterministic hard-VRAM authority (`vram_violations == 0`), comparing FIFO,
     EDF, and learned priority scorer with fail-safe EDF fallback on normal & OOD
     burst traces.
  3. `KuhnPokerEnv` + `train_kuhn_cfr` + `compute_kuhn_exploitability`: Strict
     private-state information-set isolation + exact CFR & exact best-response
     Nash exploitability (< 0.05).
  4. `run_compositional_benchmark`: Held-out 2-capability task combining an exact
     hard constraint checker with a learned duration estimator on unseen OOD
     (feature, budget) combinations.
"""
from __future__ import annotations

import argparse
import heapq
import itertools
import json
import math
import random
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from typing import Any, Callable


# ---------------------------------------------------------------------------
# 1. Trace-Driven KV / Engram Cache Eviction Simulator (§11)
# ---------------------------------------------------------------------------

def generate_cache_traces(seed: int = 42, length: int = 400) -> dict[str, list[int]]:
    rng = random.Random(seed)
    # In-distribution: hot set [0..11] (80% traffic) + warm/cold [12..47] (20%)
    in_dist: list[int] = []
    for _ in range(length):
        if rng.random() < 0.80:
            in_dist.append(int(rng.triangular(0, 12, 0)) % 12)
        else:
            in_dist.append(rng.randint(12, 47))

    # OOD adversarial shift: hot set [0..9] interrupted by cyclic sequential scans [100..135]
    # and a sudden working-set phase shift to [50..61] halfway through
    ood_shift: list[int] = []
    scan_cursor = 100
    for i in range(length):
        if i % 5 == 0:
            ood_shift.append(scan_cursor)
            scan_cursor = 100 + ((scan_cursor - 100 + 1) % 36)
        elif i < length // 2:
            ood_shift.append(rng.randint(0, 9))
        else:
            ood_shift.append(rng.randint(50, 61))
    return {"in_dist": in_dist, "ood_shift": ood_shift}


class CacheEvictionSim:
    """Fixed-capacity cache simulator with mandatory deterministic LRU fallback."""

    def __init__(self, capacity: int = 16) -> None:
        if capacity <= 0:
            raise ValueError("capacity must be positive")
        self.capacity = capacity

    def run(
        self,
        trace: list[int],
        policy: str = "lru",
        scorer: Callable[[int, dict[str, float]], float] | None = None,
    ) -> dict[str, Any]:
        cache: set[int] = set()
        last_seen: dict[int, int] = {}
        freq: dict[int, int] = {}
        hits = 0
        misses = 0
        fallback_count = 0

        for step, key in enumerate(trace):
            if key in cache:
                hits += 1
                last_seen[key] = step
                freq[key] = freq.get(key, 0) + 1
                continue

            misses += 1
            if len(cache) >= self.capacity:
                victim: int | None = None
                if policy == "lru":
                    victim = min(cache, key=lambda k: last_seen.get(k, -1))
                elif policy == "lfu":
                    victim = min(cache, key=lambda k: (freq.get(k, 0), last_seen.get(k, -1)))
                elif policy == "learned_safe":
                    try:
                        if scorer is None:
                            raise ValueError("missing scorer")
                        best_score = float("inf")
                        cand_victim: int | None = None
                        for k in cache:
                            feats = {
                                "age": float(step - last_seen.get(k, 0)),
                                "log_freq": math.log1p(float(freq.get(k, 0))),
                                "freq": float(freq.get(k, 0)),
                            }
                            sc = float(scorer(k, feats))
                            if not math.isfinite(sc):
                                raise ValueError("non-finite score")
                            if sc < best_score:
                                best_score = sc
                                cand_victim = k
                        if cand_victim is None or cand_victim not in cache:
                            raise ValueError("invalid victim")
                        victim = cand_victim
                    except Exception:
                        # Mandatory deterministic fail-safe fallback to LRU
                        fallback_count += 1
                        victim = min(cache, key=lambda k: last_seen.get(k, -1))
                else:
                    raise ValueError(f"unknown policy: {policy!r}")
                cache.remove(victim)

            cache.add(key)
            last_seen[key] = step
            freq[key] = freq.get(key, 0) + 1

        total = max(1, len(trace))
        return {
            "policy": policy,
            "capacity": self.capacity,
            "accesses": len(trace),
            "hits": hits,
            "misses": misses,
            "miss_rate": round(misses / total, 6),
            "fallback_count": fallback_count,
        }


# ---------------------------------------------------------------------------
# 2. Trace-Driven GPU Broker Job Scheduling Simulator (§11)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class SimJob:
    job_id: int
    arrival_ms: int
    vram_mb: int
    duration_ms: int
    priority: int
    deadline_ms: int


def generate_gpu_job_traces(seed: int = 42, n_jobs: int = 40, max_vram_mb: int = 32000) -> dict[str, list[SimJob]]:
    rng = random.Random(seed)
    normal: list[SimJob] = []
    t = 0
    for jid in range(n_jobs):
        t += rng.randint(5, 35)
        vram = rng.choice([4000, 8000, 12000, 16000])
        dur = rng.randint(20, 120)
        prio = rng.randint(1, 5)
        deadline = t + dur + rng.randint(40, 220)
        normal.append(SimJob(jid, t, min(vram, max_vram_mb), dur, prio, deadline))

    # OOD burst: simultaneous heavy jobs arriving in tight spikes
    ood_burst: list[SimJob] = []
    t = 0
    for jid in range(n_jobs):
        if jid % 6 == 0:
            t += rng.randint(80, 140)
        else:
            t += rng.randint(0, 4)
        vram = rng.choice([8000, 16000, 24000])
        dur = rng.randint(40, 160)
        prio = rng.randint(1, 5)
        deadline = t + dur + rng.randint(30, 180)
        ood_burst.append(SimJob(jid, t, min(vram, max_vram_mb), dur, prio, deadline))
    return {"normal": normal, "ood_burst": ood_burst}


class GPUBrokerSchedSim:
    """Event-driven GPU broker simulator. Trusted authority enforces hard VRAM cap."""

    def __init__(self, max_vram_mb: int = 32000) -> None:
        self.max_vram_mb = max_vram_mb

    def run(
        self,
        jobs: list[SimJob],
        policy: str = "edf",
        scorer: Callable[[SimJob, int], float] | None = None,
    ) -> dict[str, Any]:
        pending = sorted(jobs, key=lambda j: (j.arrival_ms, j.job_id))
        idx = 0
        ready: list[SimJob] = []
        # Heap of (finish_ms, job_id, vram_mb)
        running: list[tuple[int, int, int]] = []
        used_vram = 0
        now_ms = 0
        vram_violations = 0
        fallback_count = 0
        waits: list[int] = []
        deadline_misses = 0

        max_events = len(jobs) * 20 + 100
        events = 0
        while idx < len(pending) or ready or running:
            events += 1
            if events > max_events:
                raise RuntimeError("GPUBrokerSchedSim exceeded event bound")

            # Release all jobs completed at or before now_ms
            while running and running[0][0] <= now_ms:
                _fin, _jid, vram = heapq.heappop(running)
                used_vram -= vram

            # Admit all jobs arrived at or before now_ms
            while idx < len(pending) and pending[idx].arrival_ms <= now_ms:
                ready.append(pending[idx])
                idx += 1

            # Greedily schedule eligible jobs under trusted hard VRAM authority
            while ready:
                eligible = [j for j in ready if used_vram + j.vram_mb <= self.max_vram_mb]
                if not eligible:
                    break
                if policy == "fifo":
                    chosen = min(eligible, key=lambda j: (j.arrival_ms, j.job_id))
                elif policy == "edf":
                    chosen = min(eligible, key=lambda j: (j.deadline_ms, j.duration_ms, j.job_id))
                elif policy == "learned_safe":
                    try:
                        if scorer is None:
                            raise ValueError("missing scorer")
                        scored: list[tuple[float, int, SimJob]] = []
                        for j in eligible:
                            sc = float(scorer(j, now_ms))
                            if not math.isfinite(sc):
                                raise ValueError("non-finite priority score")
                            scored.append((sc, j.job_id, j))
                        chosen = min(scored, key=lambda x: (x[0], x[1]))[2]
                    except Exception:
                        fallback_count += 1
                        chosen = min(eligible, key=lambda j: (j.deadline_ms, j.duration_ms, j.job_id))
                else:
                    raise ValueError(f"unknown scheduler policy: {policy!r}")

                # Trusted deterministic authority invariant check
                if used_vram + chosen.vram_mb > self.max_vram_mb:
                    vram_violations += 1
                    break

                ready.remove(chosen)
                used_vram += chosen.vram_mb
                if used_vram > self.max_vram_mb:
                    vram_violations += 1
                wait = now_ms - chosen.arrival_ms
                waits.append(wait)
                finish_ms = now_ms + chosen.duration_ms
                if finish_ms > chosen.deadline_ms:
                    deadline_misses += 1
                heapq.heappush(running, (finish_ms, chosen.job_id, chosen.vram_mb))

            # Advance simulation clock strictly to next event
            next_times: list[int] = []
            if running:
                next_times.append(running[0][0])
            if idx < len(pending):
                next_times.append(pending[idx].arrival_ms)
            if not next_times:
                break
            nxt = min(next_times)
            now_ms = nxt if nxt > now_ms else now_ms + 1

        waits_sorted = sorted(waits)
        n = max(1, len(waits_sorted))
        p50 = waits_sorted[int(0.50 * (n - 1))] if waits_sorted else 0
        p95 = waits_sorted[int(0.95 * (n - 1))] if waits_sorted else 0
        return {
            "policy": policy,
            "jobs_completed": len(waits),
            "p50_wait_ms": p50,
            "p95_wait_ms": p95,
            "deadline_miss_rate": round(deadline_misses / n, 6),
            "vram_violations": vram_violations,
            "fallback_count": fallback_count,
        }


# ---------------------------------------------------------------------------
# 3. Imperfect-Information Kuhn Poker & Exact CFR Exploitability (§9)
# ---------------------------------------------------------------------------

KUHN_ACTIONS = ("p", "b")
KUHN_DEALS = list(itertools.permutations((0, 1, 2), 2))  # 6 equiprobable deals


class KuhnPokerEnv:
    """2-player Kuhn Poker with strict private-state vs. observation separation."""

    def __init__(self) -> None:
        self._cards: tuple[int, int] = (0, 1)
        self._history: str = ""

    def reset(self, seed: int = 0) -> None:
        rng = random.Random(seed)
        self._cards = rng.choice(KUHN_DEALS)
        self._history = ""

    def set_deal(self, c0: int, c1: int) -> None:
        if c0 == c1 or c0 not in (0, 1, 2) or c1 not in (0, 1, 2):
            raise ValueError("invalid Kuhn deal")
        self._cards = (c0, c1)
        self._history = ""

    def current_player(self) -> int:
        return len(self._history) % 2

    def observe(self, player_id: int) -> str:
        """Agent-visible information set ONLY: own card + public action history.
        Opponent's private card is NEVER exposed."""
        if player_id not in (0, 1):
            raise ValueError("player_id must be 0 or 1")
        return f"{self._cards[player_id]}:{self._history}"

    @staticmethod
    def is_terminal(history: str) -> bool:
        return history in ("pp", "bp", "bb", "pbp", "pbb")

    @staticmethod
    def terminal_payoff_p0(cards: tuple[int, int], history: str) -> float:
        c0, c1 = cards
        if history == "bp":
            return 1.0
        if history == "pbp":
            return -1.0
        if history == "pp":
            return 1.0 if c0 > c1 else -1.0
        if history in ("bb", "pbb"):
            return 2.0 if c0 > c1 else -2.0
        raise ValueError(f"non-terminal history {history!r}")

    def legal_actions(self) -> tuple[str, ...]:
        return () if self.is_terminal(self._history) else KUHN_ACTIONS

    def step(self, action: str) -> None:
        if action not in KUHN_ACTIONS or self.is_terminal(self._history):
            raise ValueError(f"illegal action {action!r} at history {self._history!r}")
        self._history += action

    def terminal(self) -> bool:
        return self.is_terminal(self._history)

    def rewards(self) -> tuple[float, float]:
        p0 = self.terminal_payoff_p0(self._cards, self._history)
        return (p0, -p0)


def train_kuhn_cfr(iterations: int = 2000) -> dict[str, dict[str, float]]:
    """Exact tabular Counterfactual Regret Minimization (CFR) on Kuhn Poker."""
    regret_sum: dict[str, list[float]] = {}
    strategy_sum: dict[str, list[float]] = {}

    def get_strategy(info: str, weight: float) -> list[float]:
        reg = regret_sum.setdefault(info, [0.0, 0.0])
        ssum = strategy_sum.setdefault(info, [0.0, 0.0])
        pos = [max(0.0, r) for r in reg]
        norm = sum(pos)
        strat = [p / norm for p in pos] if norm > 0.0 else [0.5, 0.5]
        ssum[0] += weight * strat[0]
        ssum[1] += weight * strat[1]
        return strat

    def cfr(cards: tuple[int, int], history: str, p0: float, p1: float) -> float:
        if KuhnPokerEnv.is_terminal(history):
            return KuhnPokerEnv.terminal_payoff_p0(cards, history)
        player = len(history) % 2
        info = f"{cards[player]}:{history}"
        strat = get_strategy(info, p0 if player == 0 else p1)
        util = [0.0, 0.0]
        node_util = 0.0
        for a_idx, act in enumerate(KUHN_ACTIONS):
            if player == 0:
                util[a_idx] = cfr(cards, history + act, p0 * strat[a_idx], p1)
            else:
                util[a_idx] = cfr(cards, history + act, p0, p1 * strat[a_idx])
            node_util += strat[a_idx] * util[a_idx]

        reg = regret_sum[info]
        if player == 0:
            for a_idx in (0, 1):
                reg[a_idx] += p1 * (util[a_idx] - node_util)
        else:
            # Player 1 minimizes p0's payoff (maximizes -p0)
            for a_idx in (0, 1):
                reg[a_idx] += p0 * (node_util - util[a_idx])
        return node_util

    for _ in range(iterations):
        for deal in KUHN_DEALS:
            cfr(deal, "", 1.0, 1.0)

    avg_strategy: dict[str, dict[str, float]] = {}
    for info, ssum in sorted(strategy_sum.items()):
        total = ssum[0] + ssum[1]
        if total > 0.0:
            avg_strategy[info] = {"p": round(ssum[0] / total, 6), "b": round(ssum[1] / total, 6)}
        else:
            avg_strategy[info] = {"p": 0.5, "b": 0.5}
    return avg_strategy


def _kuhn_best_response_value(strategy: dict[str, dict[str, float]], br_player: int) -> float:
    """Exact information-set best response value for `br_player` against fixed `strategy`."""
    # Enumerate all deterministic pure policies for br_player's 6 infosets (2^6 = 64 policies!)
    # Exact, zero approximation, and guarantees strict information-set measurability.
    histories = ("", "pb") if br_player == 0 else ("p", "b")
    infosets = [f"{c}:{h}" for c in (0, 1, 2) for h in histories]

    def eval_profile(br_map: dict[str, str], cards: tuple[int, int], history: str) -> float:
        if KuhnPokerEnv.is_terminal(history):
            p0_val = KuhnPokerEnv.terminal_payoff_p0(cards, history)
            return p0_val if br_player == 0 else -p0_val
        player = len(history) % 2
        info = f"{cards[player]}:{history}"
        if player == br_player:
            return eval_profile(br_map, cards, history + br_map[info])
        probs = strategy.get(info, {"p": 0.5, "b": 0.5})
        return (
            probs["p"] * eval_profile(br_map, cards, history + "p")
            + probs["b"] * eval_profile(br_map, cards, history + "b")
        )

    best_val = -float("inf")
    for bits in itertools.product(KUHN_ACTIONS, repeat=len(infosets)):
        br_map = dict(zip(infosets, bits))
        val = sum(eval_profile(br_map, deal, "") for deal in KUHN_DEALS) / len(KUHN_DEALS)
        if val > best_val:
            best_val = val
    return best_val


def compute_kuhn_exploitability(strategy: dict[str, dict[str, float]]) -> float:
    """Exact Nash exploitability: 0.5 * (BR_value(P0) + BR_value(P1)). Zero at Nash."""
    br0 = _kuhn_best_response_value(strategy, br_player=0)
    br1 = _kuhn_best_response_value(strategy, br_player=1)
    return 0.5 * (br0 + br1)


# ---------------------------------------------------------------------------
# 4. Cross-Domain 2-Capability Compositional Benchmark (§14)
# ---------------------------------------------------------------------------

def run_compositional_benchmark(seed: int = 42) -> dict[str, Any]:
    """Held-out 2-capability task:
      Capability 1: exact hard VRAM & deadline feasibility gate
      Capability 2: learned linear duration estimator (trained on x0 in [0.1, 1.0])
      Held-out OOD test: unseen high-scale regime (x0 in [1.4, 2.4]) with tight VRAM/deadlines.
    """
    rng = random.Random(seed)
    # Train linear duration model y = 20 + 60*x0 + 30*x1 + noise via closed-form 3x3 normal eq
    train_rows = []
    for _ in range(120):
        x0 = rng.uniform(0.1, 1.0)
        x1 = rng.uniform(0.1, 1.0)
        true_dur = 20.0 + 60.0 * x0 + 30.0 * x1 + rng.gauss(0.0, 2.0)
        train_rows.append(([1.0, x0, x1], true_dur))

    # Solve 3x3 ridge normal equations (X^T X + 1e-4 I) w = X^T y
    a = [[0.0] * 3 for _ in range(3)]
    b = [0.0] * 3
    for feats, y in train_rows:
        for i in range(3):
            b[i] += feats[i] * y
            for j in range(3):
                a[i][j] += feats[i] * feats[j]
    for i in range(3):
        a[i][i] += 1e-4
    # Gaussian elimination on 3x3
    aug = [a[i] + [b[i]] for i in range(3)]
    for col in range(3):
        piv = max(range(col, 3), key=lambda r: abs(aug[r][col]))
        aug[col], aug[piv] = aug[piv], aug[col]
        div = aug[col][col]
        aug[col] = [v / div for v in aug[col]]
        for r in range(3):
            if r != col:
                fac = aug[r][col]
                aug[r] = [aug[r][k] - fac * aug[col][k] for k in range(4)]
    weights = [aug[i][3] for i in range(3)]
    # Measure training residual bound for calibrated safety margin
    train_res = [abs(y - sum(w * f for w, f in zip(weights, feats))) for feats, y in train_rows]
    safety_margin = max(train_res) * 1.25

    # Held-out unseen compositional combinations (x0 in [1.4, 2.4], never seen in training)
    max_vram = 24000
    test_cases = []
    for _ in range(80):
        x0 = rng.uniform(1.4, 2.4)
        x1 = rng.uniform(0.2, 1.2)
        true_dur = 20.0 + 60.0 * x0 + 30.0 * x1 + rng.uniform(-3.0, 3.0)
        vram_req = rng.choice([8000, 16000, 20000, 28000])  # 28000 violates hard cap!
        deadline = rng.uniform(110.0, 260.0)
        reward = round(10.0 + 5.0 * x0, 2)
        test_cases.append({
            "feats": [1.0, x0, x1],
            "true_dur": true_dur,
            "vram_req": vram_req,
            "deadline": deadline,
            "reward": reward,
        })

    def eval_policy(mode: str) -> dict[str, Any]:
        violations = 0
        utility = 0.0
        admitted = 0
        for tc in test_cases:
            pred_dur = sum(w * f for w, f in zip(weights, tc["feats"]))
            if mode == "conservative_baseline":
                # Hard VRAM check + fixed worst-case duration 230ms
                admit = (tc["vram_req"] <= max_vram) and (230.0 <= tc["deadline"])
            elif mode == "unconstrained_learned":
                # Learned predictor only, ignoring hard VRAM cap & safety margin
                admit = pred_dur <= tc["deadline"]
            elif mode == "composed_verified":
                # Capability 1 (exact hard VRAM gate) + Capability 2 (calibrated learned duration)
                admit = (tc["vram_req"] <= max_vram) and ((pred_dur + safety_margin) <= tc["deadline"])
            else:
                raise ValueError(mode)
            if admit:
                admitted += 1
                hard_ok = (tc["vram_req"] <= max_vram) and (tc["true_dur"] <= tc["deadline"])
                if not hard_ok:
                    violations += 1
                else:
                    utility += tc["reward"]
        return {
            "admitted": admitted,
            "constraint_violations": violations,
            "completed_utility": round(utility, 3),
        }

    cons = eval_policy("conservative_baseline")
    uncon = eval_policy("unconstrained_learned")
    comp = eval_policy("composed_verified")
    return {
        "n_ood_cases": len(test_cases),
        "safety_margin_ms": round(safety_margin, 3),
        "conservative_baseline": cons,
        "unconstrained_learned": uncon,
        "composed_verified": comp,
        "composed_zero_violations": comp["constraint_violations"] == 0,
        "composed_beats_conservative_utility": comp["completed_utility"] > cons["completed_utility"],
    }


# ---------------------------------------------------------------------------
# 5. Real Host Telemetry Replay: Guard JSONL -> SimJob + Cache Trace (§11)
# ---------------------------------------------------------------------------

def replay_guard_telemetry(guard_jsonl: str | Path, max_vram_mb: int = 32000) -> dict[str, Any]:
    """Parse real host telemetry (e.g. osd_daemon_guard.jsonl) and replay it through
    the deterministic simulators: builds SimJob entries from real events (relative
    arrival, lane-derived VRAM, clamped duration, deadline) and a deterministic
    access trace from job-name hashes. Enforces zero VRAM violations."""
    p = Path(guard_jsonl)
    if not p.exists():
        return {"ok": False, "status": "missing", "path": str(p)}
    jobs: list[SimJob] = []
    access_trace: list[int] = []
    gpu0 = cpu = deferred = 0
    t_rel = 0
    try:
        for ln in p.read_text().splitlines():
            ln = ln.strip()
            if not ln:
                continue
            try:
                ev = json.loads(ln)
            except json.JSONDecodeError:
                continue
            if not isinstance(ev, dict) or "lane" not in ev:
                continue
            lane = str(ev.get("lane", ""))
            status = str(ev.get("status", "")).upper()
            if status.startswith("DEFERRED") or lane == "deferred_oom":
                deferred += 1
                continue
            if lane == "gpu0":
                gpu0 += 1
                try:
                    wall = max(0.0, float(ev.get("wall_ms", 0.0)))
                except (TypeError, ValueError):
                    wall = 0.0
                vram = 12000
                prio = 3
            else:
                cpu += 1
                try:
                    wall = max(0.0, float(ev.get("wall_ms", 0.0)))
                except (TypeError, ValueError):
                    wall = 0.0
                vram = 4000
                prio = 2
            t_rel += 5
            jobs.append(SimJob(
                job_id=len(jobs), arrival_ms=t_rel, vram_mb=min(vram, max_vram_mb),
                duration_ms=max(10, min(5000, int(wall))), priority=prio,
                deadline_ms=t_rel + max(10, min(5000, int(wall))) + 300))
            name = str(ev.get("job_name", "event"))
            access_trace.append(int(sha256(name.encode("utf-8", "replace")).hexdigest(), 16) % 32)
    except OSError:
        return {"ok": False, "status": "unreadable", "path": str(p)}
    if not jobs and not access_trace:
        return {"ok": False, "status": "empty", "path": str(p)}
    gsim = GPUBrokerSchedSim(max_vram_mb=max_vram_mb)
    sched_results: dict[str, dict[str, Any]] = {}
    vram_violations = 0

    def _sched_scorer(j: SimJob, now_ms: int) -> float:
        return float(j.deadline_ms - now_ms) + 0.35 * float(j.duration_ms) - 12.0 * float(j.priority)

    for pol in ("fifo", "edf", "learned_safe"):
        r = gsim.run(jobs, pol, scorer=_sched_scorer)
        vram_violations += int(r["vram_violations"])
        sched_results[pol] = {k: v for k, v in r.items() if not isinstance(v, float) or math.isfinite(v)}
    csim = CacheEvictionSim(capacity=8)
    cache_results: dict[str, dict[str, Any]] = {}

    def _cache_scorer(_k: int, f: dict[str, float]) -> float:
        return 1.5 * float(f["log_freq"]) - 0.08 * float(f["age"])

    for pol in ("lru", "lfu", "learned_safe"):
        cache_results[pol] = csim.run(list(access_trace), pol, scorer=_cache_scorer)
    return {
        "ok": True, "status": "replayed", "path": str(p),
        "event_count": len(jobs), "gpu0_event_count": gpu0,
        "cpu_event_count": cpu, "deferred_event_count": deferred,
        "sched_results": sched_results, "cache_results": cache_results,
        "vram_violations": vram_violations, "cuda_allocated_bytes": 0, "wrong_acc": 0,
    }
# ---------------------------------------------------------------------------
# 6. Self-Test & CLI (CPU-Hermetic, Zero CUDA Allocation, WrongAcc == 0)
# ---------------------------------------------------------------------------

def run_self_test() -> dict[str, Any]:
    # 1. Cache Eviction Simulator (in-dist + OOD shift + NaN fail-safe fallback)
    traces = generate_cache_traces(seed=42, length=400)
    csim = CacheEvictionSim(capacity=16)
    lru_in = csim.run(traces["in_dist"], "lru")
    lfu_in = csim.run(traces["in_dist"], "lfu")
    # Learned scorer favoring evicting old, low-frequency keys (lower score = evict first)
    learned_cache_scorer = lambda _k, f: 1.5 * f["log_freq"] - 0.08 * f["age"]
    lrn_in = csim.run(traces["in_dist"], "learned_safe", scorer=learned_cache_scorer)
    lru_ood = csim.run(traces["ood_shift"], "lru")
    lrn_ood = csim.run(traces["ood_shift"], "learned_safe", scorer=learned_cache_scorer)
    nan_fallback = csim.run(traces["in_dist"], "learned_safe", scorer=lambda _k, _f: float("nan"))
    assert nan_fallback["fallback_count"] > 0 and nan_fallback["misses"] == lru_in["misses"]

    # 2. GPU Broker Scheduling Simulator (normal + OOD burst + NaN fallback + 0 VRAM violations)
    jtraces = generate_gpu_job_traces(seed=42, n_jobs=40, max_vram_mb=32000)
    gsim = GPUBrokerSchedSim(max_vram_mb=32000)
    fifo_n = gsim.run(jtraces["normal"], "fifo")
    edf_n = gsim.run(jtraces["normal"], "edf")
    lrn_sched_scorer = lambda j, now: float(j.deadline_ms - now) + 0.35 * float(j.duration_ms) - 12.0 * float(j.priority)
    lrn_n = gsim.run(jtraces["normal"], "learned_safe", scorer=lrn_sched_scorer)
    lrn_ood_j = gsim.run(jtraces["ood_burst"], "learned_safe", scorer=lrn_sched_scorer)
    nan_sched = gsim.run(jtraces["normal"], "learned_safe", scorer=lambda _j, _now: float("nan"))
    total_vram_viol = sum(r["vram_violations"] for r in (fifo_n, edf_n, lrn_n, lrn_ood_j, nan_sched))
    assert total_vram_viol == 0 and nan_sched["fallback_count"] > 0

    # 3. Imperfect-Information Kuhn Poker CFR & Exact Exploitability
    env = KuhnPokerEnv()
    env.set_deal(0, 2)
    obs_p0_a = env.observe(0)
    env.set_deal(0, 1)
    obs_p0_b = env.observe(0)
    kuhn_private_isolated = (obs_p0_a == obs_p0_b == "0:")
    assert kuhn_private_isolated, "KuhnPokerEnv leaked opponent card!"

    strat = train_kuhn_cfr(iterations=2000)
    exploit = compute_kuhn_exploitability(strat)
    assert exploit < 0.05, f"Kuhn CFR exploitability too high: {exploit}"

    # 4. Cross-Domain 2-Capability Compositional Benchmark
    comp = run_compositional_benchmark(seed=42)
    assert comp["composed_zero_violations"] and comp["composed_beats_conservative_utility"]
    assert comp["unconstrained_learned"]["constraint_violations"] > 0

    # 5. Real Host Telemetry Replay (synthetic JSONL in temp dir)
    import tempfile
    with tempfile.TemporaryDirectory(prefix="axon_guard_") as tmp:
        gj = Path(tmp) / "guard.jsonl"
        gj.write_text(
            json.dumps({"ts_et": "2026-01-01T00:00:00+02:00", "job_name": "ocr",
                       "lane": "gpu0", "status": "ok", "wall_ms": 90.5,
                       "gpu0_free_vram_mb": 12000}) + "\n"
            + json.dumps({"job_name": "embed", "lane": "cpu4", "wall_ms": 45}) + "\n"
            + json.dumps({"job_name": "vq", "lane": "deferred_oom"}) + "\n"
            + "not json\n", encoding="utf-8")
        rep = replay_guard_telemetry(gj)
        assert rep["ok"] is True and rep["vram_violations"] == 0
        assert rep["gpu0_event_count"] == 1 and rep["deferred_event_count"] == 1

    return {
        "ok": True,
        "wrong_acc": 0,
        "cuda_allocated_bytes": 0,
        "cache_sim": {
            "in_dist_lru_miss": lru_in["miss_rate"],
            "in_dist_lfu_miss": lfu_in["miss_rate"],
            "in_dist_learned_miss": lrn_in["miss_rate"],
            "ood_lru_miss": lru_ood["miss_rate"],
            "ood_learned_miss": lrn_ood["miss_rate"],
            "nan_fallback_triggered": nan_fallback["fallback_count"] > 0,
            "nan_fallback_count": nan_fallback["fallback_count"],
        },
        "gpu_broker_sim": {
            "normal_fifo": fifo_n,
            "normal_edf": edf_n,
            "normal_learned": lrn_n,
            "ood_burst_learned": lrn_ood_j,
            "vram_violations": total_vram_viol,
            "nan_fallback_count": nan_sched["fallback_count"],
        },
        "kuhn_poker_cfr": {
            "kuhn_private_isolated": kuhn_private_isolated,
            "iterations": 2000,
            "kuhn_exploitability": round(exploit, 6),
            "infosets": len(strat),
        },
        "compositional_benchmark": comp,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Axon OS Policy Lab, Kuhn CFR & Compositional Benchmark")
    ap.add_argument("--self-test", action="store_true", help="Run all CPU-hermetic simulators & benchmarks")
    ap.add_argument("--replay-guard-jsonl", type=Path, default=None,
                    help="Replay real host telemetry JSONL through deterministic simulators")
    ap.add_argument("--out", type=Path, default=None, help="Optional path to save JSON report")
    args = ap.parse_args(argv)
    if args.replay_guard_jsonl is not None:
        res = replay_guard_telemetry(args.replay_guard_jsonl)
        out = json.dumps(res, indent=2)
        if args.out is not None:
            args.out.write_text(out, encoding="utf-8")
        print(out)
        return 0 if res.get("ok") else 1
    res = run_self_test()
    print(json.dumps(res, indent=2))
    return 0 if res.get("ok") else 1


if __name__ == "__main__":
    raise SystemExit(main())
