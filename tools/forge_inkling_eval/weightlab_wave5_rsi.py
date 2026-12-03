#!/usr/bin/env python3
"""
Wave 5 Pillar E — WeightLab RSI: sweeps, continual-learning guards, curriculum,
warm-step protocol, LoRA merging, calibrated abstention & prompt autoresearch
(#465-#474). Stdlib only.

  - #465 `LoraSweepPlanner`: r in {4, 8, 16} x {wo_ud, qkv+wo_ud+mlp}.
  - #466 `EwcKlAnchorGuard`: Fisher-weighted (EWC) + KL drift bound vs. the anchor.
  - #469 `HardExampleCurriculumBuffer`: top-20% hardest failing sessions first.
  - #470 `WarmWeightlabStepClient`: persistent warm worker micro-step protocol.
  - #472 `FederatedTiesDareMerger`: TIES (trim / elect sign / disjoint mean) and
    DARE (drop-and-rescale) merging of LoRA deltas as pure-Python float vectors.
  - #473 `CalibratedAbstentionPolicy`: Platt (temperature + bias) with ECE < 0.02.
  - #474 `PromptPolicyAutoresearch`: A/B prompt variants, Mann-Whitney keep/revert.
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import random
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Callable, Iterable, Sequence

LORA_RANKS: tuple[int, ...] = (4, 8, 16)
TARGET_SETS: dict[str, tuple[str, ...]] = {
    "wo_ud": ("o_proj", "up_proj", "down_proj"),
    "qkv+wo_ud+mlp": ("q_proj", "k_proj", "v_proj", "o_proj",
                      "gate_proj", "up_proj", "down_proj"),
}
ECE_TARGET = 0.02
HARD_FRACTION = 0.20


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _sigmoid(z: float) -> float:
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    e = math.exp(z)
    return e / (1.0 + e)


def _logit(p: float, eps: float = 1e-6) -> float:
    p = min(max(p, eps), 1.0 - eps)
    return math.log(p / (1.0 - p))


# ── #465 LoRA sweep planner ──────────────────────────────────────────────────


@dataclass(frozen=True)
class LoraConfig:
    rank: int
    target_set: str
    modules: tuple[str, ...]
    alpha: int
    est_trainable_params: int

    @property
    def key(self) -> str:
        return f"r{self.rank}-{self.target_set}"

    def as_dict(self) -> dict[str, Any]:
        return {"key": self.key, "rank": self.rank, "target_set": self.target_set,
                "modules": list(self.modules), "alpha": self.alpha,
                "est_trainable_params": self.est_trainable_params}


class LoraSweepPlanner:
    """Plans the rank x target-set grid and tracks results (#465)."""

    def __init__(self, hidden: int = 2048, layers: int = 24, mlp_dim: int = 8192,
                 ranks: Sequence[int] = LORA_RANKS,
                 target_sets: dict[str, tuple[str, ...]] | None = None) -> None:
        if hidden < 1 or layers < 1 or mlp_dim < 1:
            raise ValueError("model dims must be positive")
        if not ranks or any(r < 1 for r in ranks):
            raise ValueError("ranks must be positive")
        self.hidden, self.layers, self.mlp_dim = hidden, layers, mlp_dim
        self.ranks = tuple(ranks)
        self.target_sets = dict(target_sets or TARGET_SETS)
        self.results: dict[str, dict[str, Any]] = {}

    def _params(self, rank: int, modules: Sequence[str]) -> int:
        per_layer = 0
        for m in modules:
            if m in ("gate_proj", "up_proj", "down_proj"):
                per_layer += rank * (self.hidden + self.mlp_dim)
            else:
                per_layer += rank * (self.hidden + self.hidden)
        return per_layer * self.layers

    def plan(self) -> list[LoraConfig]:
        out = []
        for rank, (name, mods) in itertools.product(self.ranks, self.target_sets.items()):
            out.append(LoraConfig(rank, name, tuple(mods), alpha=2 * rank,
                                  est_trainable_params=self._params(rank, mods)))
        out.sort(key=lambda c: (c.est_trainable_params, c.rank, c.target_set))
        return out

    def record(self, key: str, pass_at_1: float, train_seconds: float = 0.0,
               vram_gib: float = 0.0) -> dict[str, Any]:
        if key not in {c.key for c in self.plan()}:
            raise KeyError(f"unknown sweep config {key!r}")
        if not 0.0 <= pass_at_1 <= 1.0:
            raise ValueError("pass_at_1 must be in [0, 1]")
        self.results[key] = {"pass_at_1": pass_at_1, "train_seconds": train_seconds,
                             "vram_gib": vram_gib}
        return self.results[key]

    def next_untried(self) -> LoraConfig | None:
        for cfg in self.plan():
            if cfg.key not in self.results:
                return cfg
        return None

    def best(self, tolerance: float = 0.005) -> dict[str, Any] | None:
        """Highest pass@1; within `tolerance`, prefer the fewest trainable params."""
        if not self.results:
            return None
        by_key = {c.key: c for c in self.plan()}
        top = max(r["pass_at_1"] for r in self.results.values())
        near = [k for k, r in self.results.items() if top - r["pass_at_1"] <= tolerance]
        key = min(near, key=lambda k: (by_key[k].est_trainable_params, k))
        return {**by_key[key].as_dict(), **self.results[key]}

    def progress(self) -> dict[str, Any]:
        total = len(self.plan())
        return {"total": total, "done": len(self.results), "remaining": total - len(self.results)}


# ── #466 EWC / KL anchor guard ───────────────────────────────────────────────


class EwcKlAnchorGuard:
    """Bounds continual-learning drift from an anchor model (#466).

    Penalty: (lambda/2) * sum_i F_i (theta_i - theta*_i)^2, plus a KL bound on
    anchor || current output distributions.
    """

    def __init__(self, anchor: Sequence[float], fisher: Sequence[float] | None = None,
                 ewc_lambda: float = 100.0, max_kl: float = 0.05,
                 max_ewc_penalty: float = 1.0) -> None:
        if not anchor:
            raise ValueError("anchor must be non-empty")
        fisher = list(fisher) if fisher is not None else [1.0] * len(anchor)
        if len(fisher) != len(anchor):
            raise ValueError("fisher/anchor length mismatch")
        if any(f < 0 for f in fisher):
            raise ValueError("fisher entries must be non-negative")
        if ewc_lambda < 0 or max_kl < 0 or max_ewc_penalty < 0:
            raise ValueError("bounds must be non-negative")
        self.anchor = [float(x) for x in anchor]
        self.fisher = [float(f) for f in fisher]
        self.ewc_lambda = ewc_lambda
        self.max_kl = max_kl
        self.max_ewc_penalty = max_ewc_penalty

    @staticmethod
    def estimate_fisher(grads: Iterable[Sequence[float]]) -> list[float]:
        """Empirical diagonal Fisher: mean of squared per-sample gradients."""
        rows = [list(g) for g in grads]
        if not rows:
            raise ValueError("need at least one gradient sample")
        n = len(rows[0])
        if any(len(r) != n for r in rows):
            raise ValueError("ragged gradients")
        return [sum(r[i] ** 2 for r in rows) / len(rows) for i in range(n)]

    def ewc_penalty(self, params: Sequence[float]) -> float:
        if len(params) != len(self.anchor):
            raise ValueError("params/anchor length mismatch")
        s = sum(f * (p - a) ** 2 for f, p, a in zip(self.fisher, params, self.anchor))
        return 0.5 * self.ewc_lambda * s

    @staticmethod
    def kl_divergence(p: Sequence[float], q: Sequence[float], eps: float = 1e-12) -> float:
        """KL(p || q) for two discrete distributions (renormalized)."""
        if len(p) != len(q) or not p:
            raise ValueError("distributions must be equal-length and non-empty")
        sp, sq = sum(p), sum(q)
        if sp <= 0 or sq <= 0:
            raise ValueError("distributions must have positive mass")
        kl = 0.0
        for a, b in zip(p, q):
            a, b = a / sp, b / sq
            if a > 0:
                kl += a * math.log(a / max(b, eps))
        return max(0.0, kl)

    def check(self, params: Sequence[float], anchor_dist: Sequence[float] | None = None,
              current_dist: Sequence[float] | None = None) -> dict[str, Any]:
        penalty = self.ewc_penalty(params)
        kl = None
        if anchor_dist is not None and current_dist is not None:
            kl = self.kl_divergence(anchor_dist, current_dist)
        reasons = []
        if penalty > self.max_ewc_penalty:
            reasons.append("ewc_penalty_exceeded")
        if kl is not None and kl > self.max_kl:
            reasons.append("kl_bound_exceeded")
        ok = not reasons
        scale = 1.0
        if not ok and penalty > 0:
            # Shrink the update toward the anchor so the EWC bound holds
            # (penalty scales quadratically with the step).
            scale = min(1.0, math.sqrt(self.max_ewc_penalty / penalty))
        return {"ok": ok, "action": "accept" if ok else "revert_or_shrink",
                "ewc_penalty": round(penalty, 8), "kl": None if kl is None else round(kl, 8),
                "reasons": reasons, "shrink_scale": round(scale, 6)}

    def project(self, params: Sequence[float]) -> list[float]:
        """Pull params toward the anchor until the EWC bound is satisfied."""
        penalty = self.ewc_penalty(params)
        if penalty <= self.max_ewc_penalty or penalty == 0:
            return [float(p) for p in params]
        s = math.sqrt(self.max_ewc_penalty / penalty)
        return [a + s * (p - a) for p, a in zip(params, self.anchor)]


# ── #469 Hard-example curriculum buffer ──────────────────────────────────────


class HardExampleCurriculumBuffer:
    """Keeps sessions and prioritizes the top-20% hardest *failing* ones (#469)."""

    def __init__(self, hard_fraction: float = HARD_FRACTION, capacity: int = 1000) -> None:
        if not 0.0 < hard_fraction <= 1.0:
            raise ValueError("hard_fraction must be in (0, 1]")
        if capacity < 1:
            raise ValueError("capacity must be >= 1")
        self.hard_fraction = hard_fraction
        self.capacity = capacity
        self.items: dict[str, dict[str, Any]] = {}

    def add(self, session_id: str, failed: bool, difficulty: float,
            payload: dict[str, Any] | None = None) -> dict[str, Any]:
        if difficulty < 0:
            raise ValueError("difficulty must be non-negative")
        self.items[session_id] = {"session_id": session_id, "failed": bool(failed),
                                  "difficulty": float(difficulty), "payload": payload or {}}
        evicted = None
        if len(self.items) > self.capacity:
            evicted = min(self.items.values(),
                          key=lambda r: (r["failed"], r["difficulty"], r["session_id"]))["session_id"]
            del self.items[evicted]
        return {"stored": session_id in self.items, "evicted": evicted, "size": len(self.items)}

    def failing(self) -> list[dict[str, Any]]:
        rows = [r for r in self.items.values() if r["failed"]]
        rows.sort(key=lambda r: (-r["difficulty"], r["session_id"]))
        return rows

    def hard_set(self) -> list[dict[str, Any]]:
        """Top `hard_fraction` (ceil, at least 1) of failing sessions by difficulty."""
        rows = self.failing()
        if not rows:
            return []
        k = max(1, math.ceil(len(rows) * self.hard_fraction))
        return rows[:k]

    def sample_batch(self, size: int, hard_share: float = 0.5,
                     rng: random.Random | None = None) -> list[dict[str, Any]]:
        if size < 0:
            raise ValueError("size must be non-negative")
        if not 0.0 <= hard_share <= 1.0:
            raise ValueError("hard_share must be in [0, 1]")
        rng = rng or random.Random(11)
        hard = self.hard_set()
        hard_ids = {r["session_id"] for r in hard}
        rest = [r for r in self.items.values() if r["session_id"] not in hard_ids]
        n_hard = min(len(hard), round(size * hard_share))
        batch = rng.sample(hard, n_hard) if n_hard else []
        n_rest = min(len(rest), size - len(batch))
        if n_rest:
            batch += rng.sample(rest, n_rest)
        if len(batch) < size and len(hard) > n_hard:  # top up from the hard set
            extra = [r for r in hard if r not in batch]
            batch += extra[: size - len(batch)]
        return batch

    def stats(self) -> dict[str, Any]:
        return {"size": len(self.items), "failing": len(self.failing()),
                "hard": len(self.hard_set()), "hard_fraction": self.hard_fraction}


# ── #470 Warm WeightLab step client ──────────────────────────────────────────


class WarmWeightlabError(RuntimeError):
    pass


class WarmWeightlabStepClient:
    """JSON-line micro-step protocol against a persistent warm worker (#470).

    `transport` is any callable mapping a request dict to a response dict, which
    keeps the protocol testable without a live GPU worker.
    """

    PROTOCOL = "weightlab-warm/1"
    OPS = ("warmup", "step", "checkpoint", "shutdown")

    def __init__(self, transport: Callable[[dict[str, Any]], dict[str, Any]],
                 max_retries: int = 1, micro_batch: int = 4) -> None:
        if max_retries < 0:
            raise ValueError("max_retries must be non-negative")
        if micro_batch < 1:
            raise ValueError("micro_batch must be >= 1")
        self.transport = transport
        self.max_retries = max_retries
        self.micro_batch = micro_batch
        self.state = "cold"
        self.seq = 0
        self.steps = 0
        self.losses: list[float] = []

    def request(self, op: str, **fields: Any) -> dict[str, Any]:
        if op not in self.OPS:
            raise KeyError(f"unknown op {op!r}")
        self.seq += 1
        return {"protocol": self.PROTOCOL, "seq": self.seq, "op": op, **fields}

    def _call(self, req: dict[str, Any]) -> dict[str, Any]:
        last: Exception | None = None
        for _ in range(self.max_retries + 1):
            try:
                resp = self.transport(req)
            except (OSError, TimeoutError) as exc:
                last = exc
                continue
            if resp.get("seq") != req["seq"]:
                raise WarmWeightlabError(f"seq mismatch: sent {req['seq']} got {resp.get('seq')}")
            if not resp.get("ok", False):
                raise WarmWeightlabError(str(resp.get("error", "worker error")))
            return resp
        raise WarmWeightlabError(f"transport failed: {last}")

    def warmup(self, model: str, lora_key: str) -> dict[str, Any]:
        if self.state == "closed":
            raise WarmWeightlabError("client closed")
        resp = self._call(self.request("warmup", model=model, lora=lora_key))
        self.state = "warm"
        return resp

    def step(self, batch: Sequence[Any], lr: float = 1e-4) -> dict[str, Any]:
        if self.state != "warm":
            raise WarmWeightlabError(f"cannot step while {self.state}")
        if not batch:
            raise ValueError("batch must be non-empty")
        if len(batch) > self.micro_batch:
            raise ValueError(f"batch of {len(batch)} exceeds micro_batch {self.micro_batch}")
        resp = self._call(self.request("step", batch=list(batch), lr=lr))
        self.steps += 1
        if "loss" in resp:
            self.losses.append(float(resp["loss"]))
        return resp

    def run_epoch(self, examples: Sequence[Any], lr: float = 1e-4) -> dict[str, Any]:
        done = 0
        for i in range(0, len(examples), self.micro_batch):
            self.step(examples[i:i + self.micro_batch], lr=lr)
            done += 1
        return {"micro_steps": done, "mean_loss": self.mean_loss()}

    def checkpoint(self, tag: str) -> dict[str, Any]:
        if self.state != "warm":
            raise WarmWeightlabError(f"cannot checkpoint while {self.state}")
        return self._call(self.request("checkpoint", tag=tag))

    def shutdown(self) -> dict[str, Any]:
        if self.state == "closed":
            return {"ok": True, "already_closed": True}
        resp = self._call(self.request("shutdown"))
        self.state = "closed"
        return resp

    def mean_loss(self) -> float | None:
        return sum(self.losses) / len(self.losses) if self.losses else None


# ── #472 Federated TIES / DARE merger ────────────────────────────────────────


class FederatedTiesDareMerger:
    """Merges LoRA delta vectors via TIES or DARE (#472)."""

    def __init__(self, density: float = 0.2, seed: int = 1234) -> None:
        if not 0.0 < density <= 1.0:
            raise ValueError("density must be in (0, 1]")
        self.density = density
        self.seed = seed

    @staticmethod
    def _check(deltas: Sequence[Sequence[float]], weights: Sequence[float] | None) -> list[float]:
        if not deltas:
            raise ValueError("need at least one delta")
        n = len(deltas[0])
        if n == 0 or any(len(d) != n for d in deltas):
            raise ValueError("deltas must be equal-length and non-empty")
        w = list(weights) if weights is not None else [1.0] * len(deltas)
        if len(w) != len(deltas) or any(x < 0 for x in w) or sum(w) <= 0:
            raise ValueError("invalid weights")
        return w

    def trim(self, delta: Sequence[float]) -> list[float]:
        """Keep the top-`density` fraction of entries by magnitude (>= 1 kept)."""
        n = len(delta)
        k = max(1, math.ceil(n * self.density))
        order = sorted(range(n), key=lambda i: (-abs(delta[i]), i))
        keep = set(order[:k])
        return [float(delta[i]) if i in keep else 0.0 for i in range(n)]

    def ties_merge(self, deltas: Sequence[Sequence[float]],
                   weights: Sequence[float] | None = None) -> list[float]:
        w = self._check(deltas, weights)
        trimmed = [self.trim(d) for d in deltas]
        n = len(trimmed[0])
        merged = []
        for i in range(n):
            mass = sum(wk * t[i] for wk, t in zip(w, trimmed))
            sign = 1.0 if mass > 0 else -1.0 if mass < 0 else 0.0
            if sign == 0.0:
                merged.append(0.0)
                continue
            agree = [t[i] for t in trimmed if t[i] * sign > 0]
            merged.append(sum(agree) / len(agree) if agree else 0.0)
        return merged

    def dare(self, delta: Sequence[float], rng: random.Random) -> list[float]:
        """Randomly drop (1 - density) of entries and rescale survivors by 1/density."""
        return [float(x) / self.density if rng.random() < self.density else 0.0 for x in delta]

    def dare_merge(self, deltas: Sequence[Sequence[float]],
                   weights: Sequence[float] | None = None, ties_sign: bool = True) -> list[float]:
        w = self._check(deltas, weights)
        rng = random.Random(self.seed)
        dropped = [self.dare(d, rng) for d in deltas]
        n = len(dropped[0])
        total_w = sum(w)
        out = []
        for i in range(n):
            col = [wk * d[i] for wk, d in zip(w, dropped)]
            if ties_sign:
                mass = sum(col)
                sign = 1.0 if mass > 0 else -1.0 if mass < 0 else 0.0
                col = [c for c in col if c * sign > 0] if sign else []
            out.append(sum(col) / total_w if col else 0.0)
        return out

    def soup(self, deltas: Sequence[Sequence[float]],
             weights: Sequence[float] | None = None) -> list[float]:
        """Plain weighted average, as the baseline to compare against."""
        w = self._check(deltas, weights)
        tw = sum(w)
        return [sum(wk * d[i] for wk, d in zip(w, deltas)) / tw for i in range(len(deltas[0]))]

    def merge(self, deltas: Sequence[Sequence[float]], method: str = "ties",
              weights: Sequence[float] | None = None) -> dict[str, Any]:
        if method == "ties":
            vec = self.ties_merge(deltas, weights)
        elif method == "dare":
            vec = self.dare_merge(deltas, weights)
        elif method == "soup":
            vec = self.soup(deltas, weights)
        else:
            raise KeyError(f"unknown merge method {method!r}")
        nz = sum(1 for x in vec if x != 0.0)
        return {"method": method, "delta": vec, "nonzero": nz,
                "sparsity": round(1 - nz / len(vec), 4), "clients": len(deltas)}


# ── #473 Calibrated abstention policy ────────────────────────────────────────


class CalibratedAbstentionPolicy:
    """Platt scaling (temperature + bias) with an ECE gate, then abstention (#473).

    calibrated_p = sigmoid(logit(raw_p) / T + b)
    """

    def __init__(self, ece_target: float = ECE_TARGET, bins: int = 10,
                 abstain_threshold: float = 0.5) -> None:
        if bins < 1:
            raise ValueError("bins must be >= 1")
        if not 0.0 <= abstain_threshold <= 1.0:
            raise ValueError("abstain_threshold must be in [0, 1]")
        self.ece_target = ece_target
        self.bins = bins
        self.abstain_threshold = abstain_threshold
        self.temperature = 1.0
        self.bias = 0.0
        self.fitted = False

    def calibrate(self, p: float) -> float:
        return _sigmoid(_logit(p) / self.temperature + self.bias)

    def ece(self, probs: Sequence[float], labels: Sequence[int], calibrated: bool = True) -> float:
        if len(probs) != len(labels) or not probs:
            raise ValueError("probs/labels must be equal-length and non-empty")
        buckets: dict[int, list[tuple[float, int]]] = defaultdict(list)
        for p, y in zip(probs, labels):
            q = self.calibrate(p) if calibrated else p
            buckets[min(self.bins - 1, int(q * self.bins))].append((q, y))
        n = len(probs)
        return sum(len(b) / n * abs(sum(q for q, _ in b) / len(b) - sum(y for _, y in b) / len(b))
                   for b in buckets.values())

    def fit(self, probs: Sequence[float], labels: Sequence[int],
            iters: int = 200, l2: float = 1e-6) -> dict[str, Any]:
        """Fit a = 1/T and b by Newton's method on logistic loss (2 params)."""
        if len(probs) != len(labels) or not probs:
            raise ValueError("probs/labels must be equal-length and non-empty")
        if any(y not in (0, 1) for y in labels):
            raise ValueError("labels must be 0/1")
        before = self.ece(probs, labels, calibrated=False)
        xs = [_logit(p) for p in probs]
        a, b = 1.0, 0.0
        for _ in range(iters):
            ga = gb = haa = hab = hbb = 0.0
            for x, y in zip(xs, labels):
                p = _sigmoid(a * x + b)
                r = p - y
                w = p * (1 - p)
                ga += r * x
                gb += r
                haa += w * x * x
                hab += w * x
                hbb += w
            ga += l2 * a
            haa += l2
            hbb += l2
            det = haa * hbb - hab * hab
            if abs(det) < 1e-12:
                break
            da = (ga * hbb - gb * hab) / det
            db = (gb * haa - ga * hab) / det
            a, b = a - da, b - db
            if abs(da) < 1e-10 and abs(db) < 1e-10:
                break
        if a <= 1e-6:  # degenerate (uninformative scores): fall back to a flat temperature
            a = 1e-3
        self.temperature, self.bias, self.fitted = 1.0 / a, b, True
        after = self.ece(probs, labels, calibrated=True)
        return {"temperature": round(self.temperature, 6), "bias": round(self.bias, 6),
                "ece_before": round(before, 6), "ece_after": round(after, 6),
                "meets_target": after < self.ece_target, "target": self.ece_target}

    def decide(self, raw_p: float) -> dict[str, Any]:
        cal = self.calibrate(raw_p)
        answer = cal >= self.abstain_threshold
        return {"action": "answer" if answer else "abstain",
                "calibrated_p": round(cal, 6), "raw_p": raw_p,
                "threshold": self.abstain_threshold}

    def tune_threshold(self, probs: Sequence[float], labels: Sequence[int],
                       target_precision: float = 0.9) -> dict[str, Any]:
        """Lowest threshold whose answered set meets `target_precision`."""
        if len(probs) != len(labels) or not probs:
            raise ValueError("probs/labels must be equal-length and non-empty")
        cal = sorted(((self.calibrate(p), y) for p, y in zip(probs, labels)), reverse=True)
        best = None
        correct = 0
        for i, (q, y) in enumerate(cal, start=1):
            correct += y
            if correct / i >= target_precision:
                best = (q, i, correct / i)
        if best is None:
            self.abstain_threshold = 1.0
            return {"threshold": 1.0, "coverage": 0.0, "precision": None}
        self.abstain_threshold = best[0]
        return {"threshold": round(best[0], 6), "coverage": round(best[1] / len(cal), 4),
                "precision": round(best[2], 4)}


# ── #474 Prompt-policy autoresearch ──────────────────────────────────────────


def mann_whitney_u(a: Sequence[float], b: Sequence[float]) -> dict[str, float]:
    """Two-sided Mann-Whitney U (normal approx, tie + continuity corrected).

    Returns U for sample `b` (so U_b large means b tends to exceed a).
    """
    n1, n2 = len(a), len(b)
    if n1 == 0 or n2 == 0:
        raise ValueError("both samples must be non-empty")
    pooled = sorted([(v, 0) for v in a] + [(v, 1) for v in b])
    ranks = [0.0] * len(pooled)
    tie_term = 0.0
    i = 0
    while i < len(pooled):
        j = i
        while j + 1 < len(pooled) and pooled[j + 1][0] == pooled[i][0]:
            j += 1
        avg = (i + j) / 2 + 1
        for k in range(i, j + 1):
            ranks[k] = avg
        t = j - i + 1
        tie_term += t ** 3 - t
        i = j + 1
    r_b = sum(r for r, (_, g) in zip(ranks, pooled) if g == 1)
    u_b = r_b - n2 * (n2 + 1) / 2
    n = n1 + n2
    mu = n1 * n2 / 2
    var = n1 * n2 / 12 * ((n + 1) - tie_term / (n * (n - 1))) if n > 1 else 0.0
    if var <= 0:
        return {"u": u_b, "z": 0.0, "p_value": 1.0}
    diff = u_b - mu
    cc = 0.5 if diff > 0 else -0.5 if diff < 0 else 0.0
    z = (diff - cc) / math.sqrt(var)
    p = math.erfc(abs(z) / math.sqrt(2))
    return {"u": u_b, "z": z, "p_value": min(1.0, p)}


class PromptPolicyAutoresearch:
    """A/B prompt variants: keep the challenger only on a significant win (#474)."""

    def __init__(self, alpha: float = 0.05, min_samples: int = 8,
                 min_effect: float = 0.0) -> None:
        if not 0.0 < alpha < 1.0:
            raise ValueError("alpha must be in (0, 1)")
        if min_samples < 2:
            raise ValueError("min_samples must be >= 2")
        self.alpha = alpha
        self.min_samples = min_samples
        self.min_effect = min_effect
        self.history: list[dict[str, Any]] = []

    def evaluate(self, baseline: Sequence[float], challenger: Sequence[float],
                 name: str = "challenger") -> dict[str, Any]:
        if len(baseline) < self.min_samples or len(challenger) < self.min_samples:
            verdict = {"name": name, "decision": "revert", "reason": "insufficient_samples",
                       "n_baseline": len(baseline), "n_challenger": len(challenger)}
            self.history.append(verdict)
            return verdict
        mw = mann_whitney_u(baseline, challenger)
        mean_a = sum(baseline) / len(baseline)
        mean_b = sum(challenger) / len(challenger)
        effect = mean_b - mean_a
        significant = mw["p_value"] < self.alpha
        if significant and effect > self.min_effect:
            decision, reason = "keep", "significant_improvement"
        elif significant and effect < 0:
            decision, reason = "revert", "significant_regression"
        else:
            decision, reason = "revert", "not_significant"
        verdict = {"name": name, "decision": decision, "reason": reason,
                   "p_value": round(mw["p_value"], 6), "z": round(mw["z"], 4),
                   "mean_baseline": round(mean_a, 6), "mean_challenger": round(mean_b, 6),
                   "effect": round(effect, 6), "n_baseline": len(baseline),
                   "n_challenger": len(challenger)}
        self.history.append(verdict)
        return verdict

    def champion(self) -> str | None:
        kept = [h for h in self.history if h["decision"] == "keep"]
        return max(kept, key=lambda h: h["effect"])["name"] if kept else None


def self_test() -> dict[str, Any]:
    planner = LoraSweepPlanner()
    assert len(planner.plan()) == 6
    planner.record("r8-wo_ud", 0.61)
    assert planner.best()["key"] == "r8-wo_ud"

    guard = EwcKlAnchorGuard([0.0, 0.0], [1.0, 1.0], ewc_lambda=2.0, max_ewc_penalty=0.5)
    assert guard.check([0.1, 0.1])["ok"] and not guard.check([2.0, 2.0])["ok"]
    assert guard.ewc_penalty(guard.project([2.0, 2.0])) <= 0.5 + 1e-9

    buf = HardExampleCurriculumBuffer()
    for i in range(10):
        buf.add(f"s{i}", failed=True, difficulty=float(i))
    assert [r["session_id"] for r in buf.hard_set()] == ["s9", "s8"]

    def worker(req: dict[str, Any]) -> dict[str, Any]:
        return {"ok": True, "seq": req["seq"], "loss": 0.5}
    client = WarmWeightlabStepClient(worker)
    client.warmup("inkling", "r8-wo_ud")
    assert client.run_epoch(list(range(8)))["micro_steps"] == 2
    client.shutdown()

    merger = FederatedTiesDareMerger(density=0.5)
    assert merger.ties_merge([[1.0, -1.0, 0.1, 0.0], [1.0, 1.0, 0.1, 0.0]])[0] == 1.0

    rng = random.Random(5)
    probs = [min(0.999, max(0.001, rng.random())) for _ in range(6000)]
    labels = [1 if rng.random() < _sigmoid(0.5 * _logit(p) - 0.3) else 0 for p in probs]
    policy = CalibratedAbstentionPolicy()
    fit = policy.fit(probs, labels)
    assert fit["ece_after"] < fit["ece_before"] and fit["meets_target"]

    ar = PromptPolicyAutoresearch()
    assert ar.evaluate([0.1 * i for i in range(10)], [1 + 0.1 * i for i in range(10)])["decision"] == "keep"
    return {"self_test": "PASS", "pillar": "E", "items": "#465-#474",
            "calibration": fit}


def main() -> int:
    ap = argparse.ArgumentParser(description="Wave 5 Pillar E — WeightLab RSI")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        print(json.dumps(self_test(), indent=2))
        return 0
    ap.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
