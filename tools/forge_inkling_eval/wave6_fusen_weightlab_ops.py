#!/usr/bin/env python3
"""
Wave 6 Pillars E + F — WeightLab ops: tail-aware routing, Evo off-peak guard,
epsilon-greedy mode dispatch, domain micro-LoRA bank and a non-vacuous prefix
cache verifier (#561-#566, #576-#580, #606, #610). Stdlib only.

  - #561-#565 `TailLatencyThompsonRouter`: Beta-posterior Thompson sampling
    across the four arms, augmented with a p95 latency penalty and an
    error-burst cooldown; deterministic seeded mode for testing.
  - #610 `EvoOffPeakScheduler`: HARD blackout guard for Evo's 121 GiB AMD
    Strix Halo GPU — never allowed inside [08:50Z, 12:05Z) (10-min safety
    margin before the 09:00Z judge blackout, 5-min margin after 12:00Z; the
    4:00-7:00 AM ET judge window), with `seconds_until_shutdown` and explicit
    `auto_stop_required` at/after 08:50Z.
  - #566 `EpsilonGreedyModeDispatcher`: wraps `ModeSelectorModel` (imported
    from `mode_ab_bench_and_selector.py` when available, clean fallback
    otherwise) with 5% epsilon-greedy shadow exploration so non-winning modes
    stay calibrated as LoRAs upgrade.
  - #576-#580 `DomainMicroLoraBank`: per-domain EditSwap micro-LoRA registry
    with adapter digest pinning, adaptive KL-lambda schedule and an
    automatic rollback-on-regression ledger.
  - #606 `NonVacuousPrefixCacheVerifier`: hybrid recurrent-state + KV prefix
    cache verification across EditSwap hot-swaps; fails closed on zero cached
    tokens, checks FP32 recurrent state and FP8 KV logits separately, and
    verifies LoRA-stack-digest change triggers epoch invalidation.

`--self-test` is a fast in-process check (<100ms); it NEVER calls
`unittest.discover`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import time
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from datetime import time as dtime
from typing import Any, Deque, Dict, List, Optional

# ── Shared constants ─────────────────────────────────────────────────────────

ARMS: tuple[str, ...] = ("gpu0_inkling", "gpu1_qwen", "evo_strix_halo", "frontier_neon")

DEFAULT_ALPHA = 1.0
DEFAULT_BETA = 1.0
DEFAULT_LATENCY_PENALTY_WEIGHT = 0.5
DEFAULT_ERROR_BURST_THRESHOLD = 3
DEFAULT_ERROR_BURST_WINDOW_S = 60.0
DEFAULT_COOLDOWN_S = 300.0

# #610: judge blackout is 4:00-7:00 AM ET (09:00Z-12:00Z EST); we hard-guard
# [08:50Z, 12:05Z) = 3:50 AM - 7:05 AM EST.
EVO_JUDGE_BLACKOUT_START = dtime(9, 0)
EVO_JUDGE_BLACKOUT_END = dtime(12, 0)
EVO_BLACKOUT_START = dtime(8, 50)
EVO_BLACKOUT_END = dtime(12, 5)
EVO_SHUTDOWN_AT = EVO_BLACKOUT_START
EVO_GPU_GIB = 121

MODES: tuple[str, ...] = ("shell", "codemode", "build")
ARCHETYPES: tuple[str, ...] = ("multi_file_bugfix", "git_ops_cli",
                               "single_file_surgical", "large_repo_test_debug")
DEFAULT_EPSILON = 0.05
# Spec defaults: shell --no-mcp for the surgical/git archetypes, codemode for
# large-repo test debug.
ARCHETYPE_DEFAULT_MODE: Dict[str, str] = {
    "multi_file_bugfix": "shell",
    "git_ops_cli": "shell",
    "single_file_surgical": "shell",
    "large_repo_test_debug": "codemode",
}
DEFAULT_MODE_CLI_FLAGS: Dict[str, List[str]] = {
    "shell": ["--no-mcp"],
    "codemode": [],
    "build": [],
}

DOMAINS: tuple[str, ...] = ("compiler", "harness", "security", "web_app")
DEFAULT_KL_LAMBDA = 1.0
KL_LAMBDA_STEP = 2.0
KL_LAMBDA_MAX = 64.0
MAX_DELTA_NORM = 0.05
TOKEN_BLOAT_RATIO_MAX = 1.05

FP32_RECURRENT_TOL = 1e-6
FP8_KV_LOGIT_TOL = 1e-3


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def clamp(x: float, lo: float, hi: float) -> float:
    return lo if x < lo else hi if x > hi else x


def _as_utc(value: Optional[datetime]) -> datetime:
    if value is None:
        return datetime.now(timezone.utc)
    if value.tzinfo is None:
        return value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc)


def sha256_hex(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


# ── #561-#565 Tail-latency Thompson router ───────────────────────────────────


@dataclass
class TailArmStats:
    alpha: float = DEFAULT_ALPHA
    beta: float = DEFAULT_BETA
    pulls: int = 0
    wins: int = 0
    losses: int = 0
    latencies: Deque[float] = field(default_factory=deque)
    errors: Deque[float] = field(default_factory=deque)
    cooldown_until: float = 0.0

    @property
    def mean(self) -> float:
        return self.alpha / (self.alpha + self.beta)

    def p95(self) -> float:
        if not self.latencies:
            return 0.0
        ordered = sorted(self.latencies)
        idx = max(0, min(len(ordered) - 1, int(math.ceil(0.95 * len(ordered))) - 1))
        return ordered[idx]


class TailLatencyThompsonRouter:
    """Beta-posterior Thompson sampling with p95 latency penalty and
    error-burst cooldown (#561-#565)."""

    def __init__(self, arms: tuple[str, ...] = ARMS,
                 rng: Optional[random.Random] = None,
                 seed: Optional[int] = None,
                 latency_penalty_weight: float = DEFAULT_LATENCY_PENALTY_WEIGHT,
                 error_burst_threshold: int = DEFAULT_ERROR_BURST_THRESHOLD,
                 error_burst_window_s: float = DEFAULT_ERROR_BURST_WINDOW_S,
                 cooldown_s: float = DEFAULT_COOLDOWN_S,
                 max_latency_samples: int = 256) -> None:
        if not arms:
            raise ValueError("arms must be non-empty")
        if len(set(arms)) != len(arms):
            raise ValueError("arms must be unique")
        if latency_penalty_weight < 0.0:
            raise ValueError("latency_penalty_weight must be >= 0")
        if error_burst_threshold < 1:
            raise ValueError("error_burst_threshold must be >= 1")
        self.arms: Dict[str, TailArmStats] = {a: TailArmStats() for a in arms}
        if seed is not None and rng is not None:
            raise ValueError("pass either rng or seed, not both")
        self.deterministic = seed is not None
        if seed is not None:
            self.rng = random.Random(seed)
        elif rng is not None:
            self.rng = rng
        else:
            self.rng = random.Random()
        self.latency_penalty_weight = latency_penalty_weight
        self.error_burst_threshold = error_burst_threshold
        self.error_burst_window_s = error_burst_window_s
        self.cooldown_s = cooldown_s
        self.max_latency_samples = max_latency_samples
        self.total_pulls = 0

    def _prune(self, arm: TailArmStats, now: float) -> None:
        cutoff = now - self.error_burst_window_s
        while arm.errors and arm.errors[0] < cutoff:
            arm.errors.popleft()

    def is_cooling_down(self, arm_name: str, now: Optional[float] = None) -> bool:
        ts = time.time() if now is None else now
        arm = self._arm(arm_name)
        return ts < arm.cooldown_until

    def _arm(self, name: str) -> TailArmStats:
        try:
            return self.arms[name]
        except KeyError:
            raise ValueError("unknown arm: %s" % name) from None

    def score(self, arm_name: str, now: Optional[float] = None) -> float:
        ts = time.time() if now is None else now
        arm = self._arm(arm_name)
        self._prune(arm, ts)
        theta = self.rng.betavariate(arm.alpha, arm.beta)
        penalty = self.latency_penalty_weight * (arm.p95() / 10.0)
        return theta - penalty

    def choose(self, now: Optional[float] = None) -> Dict[str, Any]:
        ts = time.time() if now is None else now
        available = [a for a in self.arms if not self.is_cooling_down(a, ts)]
        cooled = [a for a in self.arms if self.is_cooling_down(a, ts)]
        pool = available or list(self.arms)  # never dead-end: override cooldown
        scores = {a: self.score(a, ts) for a in pool}
        best = max(pool, key=lambda a: (scores[a], a))
        return {"arm": best, "scores": {a: round(scores[a], 6) for a in pool},
                "cooled_down": cooled,
                "cooldown_override": bool(cooled and not available)}

    def record_outcome(self, arm_name: str, success: bool,
                       latency_s: Optional[float] = None,
                       now: Optional[float] = None) -> Dict[str, Any]:
        ts = time.time() if now is None else now
        arm = self._arm(arm_name)
        if latency_s is not None and latency_s < 0:
            raise ValueError("latency_s must be >= 0")
        arm.pulls += 1
        self.total_pulls += 1
        if success:
            arm.alpha += 1.0
            arm.wins += 1
        else:
            arm.beta += 1.0
            arm.losses += 1
            arm.errors.append(ts)
        if latency_s is not None:
            arm.latencies.append(float(latency_s))
            while len(arm.latencies) > self.max_latency_samples:
                arm.latencies.popleft()
        self._prune(arm, ts)
        tripped = False
        if len(arm.errors) >= self.error_burst_threshold:
            arm.cooldown_until = ts + self.cooldown_s
            arm.errors.clear()
            tripped = True
        return {"arm": arm_name, "updated": True, "cooldown_tripped": tripped,
                "cooldown_until": arm.cooldown_until}

    def snapshot(self) -> Dict[str, Any]:
        return {"arms": {a: {"alpha": s.alpha, "beta": s.beta, "mean": round(s.mean, 4),
                             "pulls": s.pulls, "p95_latency_s": round(s.p95(), 4),
                             "cooldown_until": s.cooldown_until}
                         for a, s in self.arms.items()},
                "total_pulls": self.total_pulls,
                "deterministic": self.deterministic}


# ── #610 Evo off-peak scheduler (HARD blackout guard) ────────────────────────


class EvoOffPeakScheduler:
    """Governs off-peak use of Evo's 121 GiB AMD Strix Halo GPU (#610).

    HARD blackout: never allowed inside [08:50Z, 12:05Z) — a 10-minute safety
    margin before the 09:00Z judge blackout and a 5-minute margin after
    12:00Z (the 4:00-7:00 AM ET judge window). Emits `auto_stop_required=True`
    at/after 08:50Z.
    """

    def __init__(self, blackout_start: dtime = EVO_BLACKOUT_START,
                 blackout_end: dtime = EVO_BLACKOUT_END,
                 shutdown_at: dtime = EVO_SHUTDOWN_AT,
                 gpu_gib: int = EVO_GPU_GIB) -> None:
        if blackout_start == blackout_end:
            raise ValueError("blackout window is degenerate")
        if gpu_gib < 1:
            raise ValueError("gpu_gib must be >= 1")
        self.start = blackout_start
        self.end = blackout_end
        self.shutdown_at = shutdown_at
        self.gpu_gib = gpu_gib

    def in_blackout(self, now_utc: Optional[datetime] = None) -> bool:
        t = _as_utc(now_utc).time()
        if self.start < self.end:
            return self.start <= t < self.end
        return t >= self.start or t < self.end  # window wraps midnight

    def seconds_until_shutdown(self, now_utc: Optional[datetime] = None) -> int:
        """Seconds until the 08:50Z auto-stop; 0 once at/after it (same day)."""
        dt = _as_utc(now_utc)
        target = dt.replace(hour=self.shutdown_at.hour, minute=self.shutdown_at.minute,
                            second=0, microsecond=0)
        if dt >= target:
            return 0
        return int((target - dt).total_seconds())

    def check(self, now_utc: Optional[datetime] = None) -> Dict[str, Any]:
        dt = _as_utc(now_utc)
        blackout = self.in_blackout(dt)
        # auto_stop_required is set at/after the shutdown mark (08:50Z) and
        # cleared once the end of the guarded window has passed.
        auto_stop = self.shutdown_at <= dt.time() < self.end
        return {"allowed": not blackout,
                "blackout": blackout,
                "auto_stop_required": bool(auto_stop),
                "seconds_until_shutdown": self.seconds_until_shutdown(dt),
                "gpu_gib": self.gpu_gib,
                "reason": "judge_blackout_guard" if blackout else "off_peak_ok"}

    def schedule(self, job: Dict[str, Any], now_utc: Optional[datetime] = None) -> Dict[str, Any]:
        dt = _as_utc(now_utc)
        verdict = self.check(dt)
        verdict["job_id"] = job.get("id")
        if not verdict["allowed"]:
            end = dt.replace(hour=self.end.hour, minute=self.end.minute,
                             second=0, microsecond=0)
            if end <= dt:
                end += timedelta(days=1)
            verdict["action"] = "defer_judge_blackout"
            verdict["seconds_until_window_end"] = int((end - dt).total_seconds())
        else:
            verdict["action"] = "run"
        return verdict


# ── #566 Epsilon-greedy mode dispatcher ──────────────────────────────────────

try:  # pragma: no cover - exercised via fallback in CI sandboxes
    from mode_ab_bench_and_selector import ModeSelectorModel as _UpstreamModeSelectorModel
    HAVE_UPSTREAM_SELECTOR = True
except Exception:
    _UpstreamModeSelectorModel = None
    HAVE_UPSTREAM_SELECTOR = False


class _FallbackModeSelectorModel:
    """Clean stdlib fallback with the same predict_best_mode contract.

    Uses the spec archetype default (shell for multi_file_bugfix / git_ops_cli
    / single_file_surgical, codemode for large_repo_test_debug), overridable
    by empirical stats when provided."""

    def __init__(self, stats: Optional[Dict[str, Dict[str, float]]] = None) -> None:
        self.stats = stats or {}

    @staticmethod
    def _key(archetype: str, mode: str) -> str:
        return "%s|%s" % (archetype, mode)

    def predict_best_mode(self, task_features: Dict[str, Any]) -> Dict[str, Any]:
        archetype = task_features.get("archetype", "")
        scores: Dict[str, float] = {}
        for mode in MODES:
            st = self.stats.get(self._key(archetype, mode))
            scores[mode] = float(st["utility_score"]) if st else 0.0
        if any(scores.values()):
            ranked = sorted(MODES, key=lambda m: (-scores[m], m))
            best = ranked[0]
            reason = "empirical fallback"
        else:
            best = ARCHETYPE_DEFAULT_MODE.get(archetype, "shell")
            reason = "fallback archetype default"
        return {"mode": best,
                "cli_flags": list(DEFAULT_MODE_CLI_FLAGS.get(best, [])),
                "confidence": 0.5,
                "reason": reason,
                "scores": {m: round(scores[m], 3) for m in MODES}}

    @classmethod
    def fit(cls, records: List[Dict[str, Any]]) -> "_FallbackModeSelectorModel":
        buckets: Dict[str, List[Dict[str, Any]]] = {}
        for r in records:
            buckets.setdefault(cls._key(r["archetype"], r["mode"]), []).append(r)
        stats: Dict[str, Dict[str, float]] = {}
        for key, rows in buckets.items():
            n = len(rows)
            passed = sum(1 for r in rows if r.get("passed"))
            stats[key] = {"n": n, "utility_score": passed / n if n else 0.0}
        return cls(stats=stats)


ModeSelectorBase = _UpstreamModeSelectorModel or _FallbackModeSelectorModel


class EpsilonGreedyModeDispatcher:
    """Wraps the mode selector with 5% epsilon-greedy shadow exploration so
    non-winning modes stay continuously calibrated as LoRAs upgrade (#566)."""

    def __init__(self, model: Optional[Any] = None, epsilon: float = DEFAULT_EPSILON,
                 rng: Optional[random.Random] = None, seed: Optional[int] = None) -> None:
        if not 0.0 <= epsilon <= 1.0:
            raise ValueError("epsilon must be in [0, 1]")
        if seed is not None and rng is not None:
            raise ValueError("pass either rng or seed, not both")
        self.model = model if model is not None else self._default_model()
        self.epsilon = epsilon
        self.rng = random.Random(seed) if seed is not None else (rng or random.Random())
        self.shadow_pulls: Dict[str, Dict[str, int]] = {
            a: {m: 0 for m in MODES} for a in ARCHETYPES}
        self.shadow_wins: Dict[str, Dict[str, int]] = {
            a: {m: 0 for m in MODES} for a in ARCHETYPES}

    @staticmethod
    def _default_model() -> Any:
        if _UpstreamModeSelectorModel is not None:
            try:
                return _UpstreamModeSelectorModel()
            except Exception:
                pass
        return _FallbackModeSelectorModel()

    def dispatch(self, task_features: Dict[str, Any]) -> Dict[str, Any]:
        archetype = task_features.get("archetype", "")
        if archetype not in ARCHETYPES:
            raise ValueError("unknown archetype: %s" % archetype)
        base = self.model.predict_best_mode(dict(task_features))
        best = base["mode"]
        # The spec pins the default per archetype; with no empirical data for
        # it, the upstream/fallback selector's cold-start pick is overridden.
        stats = base.get("archetype_stats")
        has_data = (any(s for s in stats.values()) if stats is not None
                    else any((base.get("scores") or {}).values()))
        if best not in MODES or not has_data:
            best = ARCHETYPE_DEFAULT_MODE.get(archetype, "shell")
        roll = self.rng.random()
        if roll < self.epsilon:
            others = [m for m in MODES if m != best]
            chosen = self.rng.choice(others)
            shadow = True
        else:
            chosen = best
            shadow = False
        self.shadow_pulls[archetype][chosen] += 1
        flags = list(DEFAULT_MODE_CLI_FLAGS.get(chosen, []))
        if chosen == "shell":
            flags = ["--no-mcp"]
        return {"mode": chosen, "greedy_mode": best, "shadow": shadow,
                "cli_flags": flags, "confidence": base.get("confidence", 0.5),
                "reason": base.get("reason", ""), "roll": round(roll, 6)}

    def record_shadow_outcome(self, archetype: str, mode: str, passed: bool) -> None:
        if archetype not in ARCHETYPES or mode not in MODES:
            raise ValueError("unknown archetype/mode")
        if passed:
            self.shadow_wins[archetype][mode] += 1

    def calibration_snapshot(self) -> Dict[str, Any]:
        snap: Dict[str, Any] = {}
        for a in ARCHETYPES:
            snap[a] = {}
            for m in MODES:
                pulls = self.shadow_pulls[a][m]
                wins = self.shadow_wins[a][m]
                snap[a][m] = {"pulls": pulls, "wins": wins,
                              "win_rate": round(wins / pulls, 4) if pulls else None}
        return snap


# ── #576-#580 Domain micro-LoRA bank ─────────────────────────────────────────


@dataclass
class MicroLoraEntry:
    domain: str
    adapter_digest: str
    version: int
    kl_lambda: float
    status: str = "active"  # active | rolled_back | superseded
    created_at: str = field(default_factory=utc_now)


class DomainMicroLoraBank:
    """Per-domain EditSwap micro-LoRA registry with digest pinning, adaptive
    KL-lambda and rollback-on-regression ledger (#576-#580)."""

    def __init__(self, domains: tuple[str, ...] = DOMAINS,
                 kl_lambda: float = DEFAULT_KL_LAMBDA,
                 max_delta_norm: float = MAX_DELTA_NORM,
                 token_bloat_ratio_max: float = TOKEN_BLOAT_RATIO_MAX,
                 kl_lambda_max: float = KL_LAMBDA_MAX) -> None:
        if not domains or len(set(domains)) != len(domains):
            raise ValueError("domains must be non-empty and unique")
        if kl_lambda <= 0:
            raise ValueError("kl_lambda must be > 0")
        self.domains = tuple(domains)
        self.kl_lambda = kl_lambda
        self.max_delta_norm = max_delta_norm
        self.token_bloat_ratio_max = token_bloat_ratio_max
        self.kl_lambda_max = kl_lambda_max
        self.active: Dict[str, MicroLoraEntry] = {}
        self.history: Dict[str, List[MicroLoraEntry]] = {d: [] for d in self.domains}
        self.rollback_ledger: List[Dict[str, Any]] = []

    def _domain(self, domain: str) -> None:
        if domain not in self.domains:
            raise ValueError("unknown domain: %s" % domain)

    @staticmethod
    def adapter_digest(payload: bytes) -> str:
        return sha256_hex(payload)

    def register(self, domain: str, payload: bytes,
                 now: Optional[str] = None) -> Dict[str, Any]:
        self._domain(domain)
        if not isinstance(payload, (bytes, bytearray)) or not payload:
            raise ValueError("payload must be non-empty bytes")
        digest = self.adapter_digest(bytes(payload))
        prev = self.active.get(domain)
        if prev is not None and prev.adapter_digest == digest:
            return {"domain": domain, "status": "unchanged",
                    "adapter_digest": digest, "kl_lambda": self.kl_lambda}
        if prev is not None:
            prev.status = "superseded"
        entry = MicroLoraEntry(domain=domain, adapter_digest=digest,
                               version=(prev.version + 1) if prev else 1,
                               kl_lambda=self.kl_lambda,
                               created_at=now or utc_now())
        self.active[domain] = entry
        self.history[domain].append(entry)
        return {"domain": domain, "status": "registered", "adapter_digest": digest,
                "version": entry.version, "kl_lambda": self.kl_lambda}

    def verify_pin(self, domain: str, payload: bytes) -> bool:
        self._domain(domain)
        entry = self.active.get(domain)
        if entry is None:
            return False
        return self.adapter_digest(bytes(payload)) == entry.adapter_digest

    def adaptive_kl_update(self, delta_norm: float, token_bloat_ratio: float) -> Dict[str, Any]:
        if delta_norm < 0 or token_bloat_ratio < 0:
            raise ValueError("delta_norm and token_bloat_ratio must be >= 0")
        breached = delta_norm > self.max_delta_norm or token_bloat_ratio > self.token_bloat_ratio_max
        old = self.kl_lambda
        if breached:
            self.kl_lambda = min(self.kl_lambda * KL_LAMBDA_STEP, self.kl_lambda_max)
        return {"kl_lambda_before": old, "kl_lambda": self.kl_lambda,
                "raised": self.kl_lambda != old,
                "delta_norm": delta_norm, "token_bloat_ratio": token_bloat_ratio}

    def report_eval(self, domain: str, passed: bool,
                    metrics: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        self._domain(domain)
        entry = self.active.get(domain)
        if entry is None:
            raise ValueError("no active adapter for domain: %s" % domain)
        if passed:
            return {"domain": domain, "action": "keep", "adapter_digest": entry.adapter_digest}
        # Regression: roll back to the last healthy prior version.
        prior = None
        for hist in reversed(self.history[domain][:-1]):
            if hist.status == "superseded":
                prior = hist
                break
        record: Dict[str, Any] = {"domain": domain, "rolled_back_from": entry.adapter_digest,
                                  "rolled_back_to": prior.adapter_digest if prior else None,
                                  "metrics": metrics or {}, "ts": utc_now()}
        entry.status = "rolled_back"
        if prior is not None:
            prior.status = "active"
            self.active[domain] = prior
            record["action"] = "rollback"
        else:
            del self.active[domain]
            record["action"] = "rollback_to_base"
        self.rollback_ledger.append(record)
        return record

    def snapshot(self) -> Dict[str, Any]:
        return {"kl_lambda": self.kl_lambda,
                "active": {d: {"adapter_digest": e.adapter_digest, "version": e.version,
                               "kl_lambda": e.kl_lambda}
                           for d, e in self.active.items()},
                "rollbacks": len(self.rollback_ledger)}


# ── #606 Non-vacuous prefix cache verifier ───────────────────────────────────


class NonVacuousPrefixCacheVerifier:
    """Verifies hybrid recurrent-state + KV prefix caching across EditSwap
    hot-swaps (#606). Fails closed on vacuous zero-hit caches."""

    def __init__(self, fp32_tol: float = FP32_RECURRENT_TOL,
                 fp8_tol: float = FP8_KV_LOGIT_TOL) -> None:
        if fp32_tol <= 0 or fp8_tol <= 0:
            raise ValueError("tolerances must be > 0")
        self.fp32_tol = fp32_tol
        self.fp8_tol = fp8_tol
        self.epoch = 0
        self.lora_stack_digest: Optional[str] = None
        self.invalidations: List[Dict[str, Any]] = []

    @staticmethod
    def _max_abs_diff(a: List[float], b: List[float]) -> float:
        if len(a) != len(b):
            raise ValueError("vector length mismatch")
        return max((abs(x - y) for x, y in zip(a, b)), default=0.0)

    def on_lora_swap(self, new_lora_stack_digest: str) -> Dict[str, Any]:
        """EditSwap hot-swap hook: a digest change invalidates the cache epoch.

        Re-advertising the current digest (e.g. a no-op hot-swap) does not
        burn a new epoch."""
        if not new_lora_stack_digest:
            raise ValueError("lora_stack_digest must be non-empty")
        if new_lora_stack_digest == self.lora_stack_digest:
            return {"invalidated": False, "epoch": self.epoch}
        self.epoch += 1
        self.invalidations.append({"epoch": self.epoch,
                                   "old_digest": self.lora_stack_digest,
                                   "new_digest": new_lora_stack_digest,
                                   "ts": utc_now()})
        self.lora_stack_digest = new_lora_stack_digest
        return {"invalidated": True, "epoch": self.epoch}

    def verify(self, cached_tokens: int,
               recurrent_state_fp32: Optional[List[float]] = None,
               recurrent_state_expected_fp32: Optional[List[float]] = None,
               kv_logits_fp8: Optional[List[float]] = None,
               kv_logits_expected_fp8: Optional[List[float]] = None,
               lora_stack_digest: Optional[str] = None,
               stale_reuse_detected: bool = False) -> Dict[str, Any]:
        failures: List[str] = []
        if not isinstance(cached_tokens, int) or isinstance(cached_tokens, bool):
            raise ValueError("cached_tokens must be an int")
        if cached_tokens <= 0:
            failures.append("vacuous_cache_zero_hits")  # FAIL CLOSED
        fp32_diff: Optional[float] = None
        fp8_diff: Optional[float] = None
        if recurrent_state_fp32 is not None or recurrent_state_expected_fp32 is not None:
            if recurrent_state_fp32 is None or recurrent_state_expected_fp32 is None:
                failures.append("recurrent_state_missing_side")
            else:
                fp32_diff = self._max_abs_diff(recurrent_state_fp32,
                                               recurrent_state_expected_fp32)
                if fp32_diff > self.fp32_tol:
                    failures.append("fp32_recurrent_state_drift")
        if kv_logits_fp8 is not None or kv_logits_expected_fp8 is not None:
            if kv_logits_fp8 is None or kv_logits_expected_fp8 is None:
                failures.append("kv_logits_missing_side")
            else:
                fp8_diff = self._max_abs_diff(kv_logits_fp8, kv_logits_expected_fp8)
                if fp8_diff > self.fp8_tol:
                    failures.append("fp8_kv_logit_drift")
        if lora_stack_digest is not None and lora_stack_digest != self.lora_stack_digest:
            failures.append("lora_stack_digest_mismatch_epoch_stale")
        if stale_reuse_detected:
            failures.append("stale_prefix_reuse")
        return {"passed": not failures, "failures": failures,
                "cached_tokens": cached_tokens,
                "fp32_recurrent_max_abs_diff": fp32_diff,
                "fp8_kv_logit_max_abs_diff": fp8_diff,
                "epoch": self.epoch}


# ── Fast in-process self-test (NEVER unittest.discover) ──────────────────────


def self_test() -> Dict[str, Any]:
    t0 = time.perf_counter()

    r = TailLatencyThompsonRouter(seed=42)
    a = r.choose()["arm"]
    assert a in ARMS
    for _ in range(5):
        r.record_outcome("gpu0_inkling", success=True, latency_s=0.5)
    for _ in range(3):
        r.record_outcome("gpu1_qwen", success=False, latency_s=9.0, now=1000.0)
    assert r.is_cooling_down("gpu1_qwen", now=1001.0)
    pick = r.choose(now=1001.0)
    assert "gpu1_qwen" in pick["cooled_down"]
    r2 = TailLatencyThompsonRouter(seed=42)
    assert r2.choose(now=0.0)["arm"] == TailLatencyThompsonRouter(seed=42).choose(now=0.0)["arm"]

    evo = EvoOffPeakScheduler()
    assert evo.check(datetime(2026, 5, 1, 8, 49, tzinfo=timezone.utc))["allowed"]
    assert not evo.check(datetime(2026, 5, 1, 8, 50, tzinfo=timezone.utc))["allowed"]
    assert evo.check(datetime(2026, 5, 1, 8, 50, tzinfo=timezone.utc))["auto_stop_required"]
    assert not evo.check(datetime(2026, 5, 1, 9, 0, tzinfo=timezone.utc))["allowed"]
    assert not evo.check(datetime(2026, 5, 1, 12, 4, tzinfo=timezone.utc))["allowed"]
    assert not evo.check(datetime(2026, 5, 1, 12, 5, tzinfo=timezone.utc))["blackout"]
    assert evo.check(datetime(2026, 5, 1, 12, 5, tzinfo=timezone.utc))["allowed"]
    assert evo.seconds_until_shutdown(datetime(2026, 5, 1, 8, 45, tzinfo=timezone.utc)) == 300
    assert evo.seconds_until_shutdown(datetime(2026, 5, 1, 8, 50, tzinfo=timezone.utc)) == 0

    disp = EpsilonGreedyModeDispatcher(seed=7, epsilon=0.05)
    base = disp.dispatch({"archetype": "multi_file_bugfix"})
    assert base["mode"] in MODES
    explores = 0
    for _ in range(200):
        if disp.dispatch({"archetype": "git_ops_cli"})["shadow"]:
            explores += 1
    assert 0 < explores < 200
    disp.record_shadow_outcome("git_ops_cli", "build", True)
    assert disp.calibration_snapshot()["git_ops_cli"]["build"]["wins"] == 1

    bank = DomainMicroLoraBank()
    reg = bank.register("compiler", b"adapter-v1")
    assert bank.verify_pin("compiler", b"adapter-v1")
    assert not bank.verify_pin("compiler", b"adapter-v2")
    bank.register("compiler", b"adapter-v2")
    up = bank.adaptive_kl_update(delta_norm=0.2, token_bloat_ratio=1.0)
    assert up["raised"] and up["kl_lambda"] == DEFAULT_KL_LAMBDA * KL_LAMBDA_STEP
    rb = bank.report_eval("compiler", passed=False, metrics={"pass_rate": 0.4})
    assert rb["action"] == "rollback" and rb["rolled_back_to"] == reg["adapter_digest"]
    assert bank.verify_pin("compiler", b"adapter-v1")

    ver = NonVacuousPrefixCacheVerifier()
    assert not ver.verify(cached_tokens=0)["passed"]  # vacuous => FAIL CLOSED
    ver.on_lora_swap("digest-a")
    ok = ver.verify(cached_tokens=128,
                    recurrent_state_fp32=[0.0, 1.0], recurrent_state_expected_fp32=[0.0, 1.0],
                    kv_logits_fp8=[0.0, 0.5], kv_logits_expected_fp8=[0.0, 0.5],
                    lora_stack_digest="digest-a")
    assert ok["passed"]
    bad_fp32 = ver.verify(cached_tokens=128,
                          recurrent_state_fp32=[0.0, 1.0],
                          recurrent_state_expected_fp32=[0.0, 1.0 + 5e-6])
    assert not bad_fp32["passed"] and "fp32_recurrent_state_drift" in bad_fp32["failures"]
    bad_fp8 = ver.verify(cached_tokens=128,
                         kv_logits_fp8=[0.0], kv_logits_expected_fp8=[5e-3])
    assert not bad_fp8["passed"] and "fp8_kv_logit_drift" in bad_fp8["failures"]
    swap = ver.on_lora_swap("digest-b")
    assert swap["invalidated"] and swap["epoch"] == 2
    stale = ver.verify(cached_tokens=128, lora_stack_digest="digest-a")
    assert not stale["passed"] and "lora_stack_digest_mismatch_epoch_stale" in stale["failures"]

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert elapsed_ms < 100.0, "self-test too slow: %.1fms" % elapsed_ms
    return {"self_test": "PASS", "pillars": "E+F",
            "items": "#561-#566,#576-#580,#606,#610",
            "elapsed_ms": round(elapsed_ms, 2),
            "upstream_selector": HAVE_UPSTREAM_SELECTOR,
            "router": r.snapshot()["arms"]}


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Wave 6 Pillars E+F — WeightLab ops (routing, evo guard, "
                    "mode dispatch, micro-LoRA bank, prefix cache verifier)")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        print(json.dumps(self_test(), indent=2))
        return 0
    ap.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
