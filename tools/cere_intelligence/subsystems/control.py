"""cere/control — Internal Control & Routing."""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Sequence
from zoneinfo import ZoneInfo

import numpy as np

try:
    from . import spine as _spine  # type: ignore[import-not-found]
except ImportError:
    _spine = None

_ET = ZoneInfo("America/New_York")
_TS_FMT = "%Y-%m-%d %H:%M:%S %Z"


def _now_et() -> str:
    return datetime.now(_ET).strftime(_TS_FMT)


class PinnedBudgetExceededError(ValueError):
    """Pinned invariants alone exceed the token or char budget."""


@dataclass
class ContextSlot:
    slot_id: str
    content: str
    salience: float
    recency: float
    pinned: bool = False
    tokens: int | None = None
    chars: int | None = None
    category: str = "context"
    turn_index: int = 0

    def __post_init__(self) -> None:
        if not (math.isfinite(self.salience) and math.isfinite(self.recency)):
            raise ValueError("salience and recency must be finite")
        if self.tokens is not None and self.tokens < 0:
            raise ValueError("tokens must be >= 0")
        self.chars = len(self.content)
        if self.tokens is None:
            self.tokens = max(1, len(self.content.split())) if self.content.strip() else 0


class WorkingMemoryController:
    def __init__(self, max_tokens: int, max_chars: int,
                 salience_weight: float = 0.6, recency_weight: float = 0.4):
        if max_tokens <= 0 or max_chars <= 0:
            raise ValueError("max_tokens and max_chars must be > 0")
        if salience_weight < 0 or recency_weight < 0:
            raise ValueError("weights must be non-negative")
        self.max_tokens = max_tokens
        self.max_chars = max_chars
        self.salience_weight = salience_weight
        self.recency_weight = recency_weight
        self._slots: dict[str, ContextSlot] = {}
        self._evicted_total = 0

    def _utility(self, s: ContextSlot) -> float:
        return self.salience_weight * s.salience + self.recency_weight * s.recency

    def _sum(self, pinned_only: bool = False) -> tuple[int, int]:
        sl = [s for s in self._slots.values() if s.pinned or not pinned_only]
        return sum(s.tokens or 0 for s in sl), sum(s.chars or 0 for s in sl)

    def add_slot(self, slot: ContextSlot) -> list[str]:
        old = self._slots.get(slot.slot_id)
        self._slots[slot.slot_id] = slot
        pt, pc = self._sum(True)
        if pt > self.max_tokens or pc > self.max_chars:
            if old is None:
                del self._slots[slot.slot_id]
            else:
                self._slots[slot.slot_id] = old
            raise PinnedBudgetExceededError("pinned invariants exceed budget")
        return self.evict_to_budget()

    def pin_invariant(self, slot_id: str, content: str, salience: float = 1.0,
                      tokens: int | None = None, turn_index: int = 0) -> list[str]:
        return self.add_slot(ContextSlot(slot_id, content, salience, 1.0, True,
                                         tokens, None, "invariant", turn_index))

    def touch(self, slot_id: str, recency: float | None = None,
              turn_index: int | None = None) -> ContextSlot:
        if recency is not None and (isinstance(recency, bool) or not math.isfinite(recency)):
            raise ValueError("recency must be a finite non-bool number")
        s = self._slots[slot_id]
        s.recency = 1.0 if recency is None else recency
        if turn_index is not None:
            s.turn_index = turn_index
        return s

    def remove_slot(self, slot_id: str) -> ContextSlot:
        return self._slots.pop(slot_id)

    def get_slot(self, slot_id: str) -> ContextSlot | None:
        return self._slots.get(slot_id)

    def evict_to_budget(self) -> list[str]:
        evicted: list[str] = []
        cand = sorted((s for s in self._slots.values() if not s.pinned),
                      key=lambda s: (self._utility(s), s.turn_index, s.slot_id))
        for s in cand:
            t, c = self._sum()
            if t <= self.max_tokens and c <= self.max_chars:
                break
            del self._slots[s.slot_id]
            evicted.append(s.slot_id)
        self._evicted_total += len(evicted)
        return evicted

    def render_context(self, separator: str = "\n---\n") -> str:
        pinned = sorted((s for s in self._slots.values() if s.pinned),
                        key=lambda s: (s.turn_index, s.slot_id))
        rest = sorted((s for s in self._slots.values() if not s.pinned),
                      key=lambda s: (-s.salience, -s.recency, s.turn_index, s.slot_id))
        return separator.join(s.content for s in pinned + rest)

    def snapshot_stats(self) -> dict[str, Any]:
        t, c = self._sum()
        pt, pc = self._sum(True)
        return {
            "total_tokens": t, "total_chars": c,
            "pinned_tokens": pt, "pinned_chars": pc,
            "slot_count": len(self._slots),
            "pinned_count": sum(1 for s in self._slots.values() if s.pinned),
            "evicted_total": self._evicted_total,
            "timestamp_et": _now_et(),
        }


@dataclass
class RoutingEntropyReport:
    mean_entropy: float
    normalized_entropy: float
    min_entropy: float
    max_entropy: float
    per_step_entropy: list[float]
    num_experts: int


@dataclass
class EMOCoherenceReport:
    coherence_score: float
    within_doc_consistency: float
    cross_doc_separation: float
    dominant_expert_persistence: float
    num_docs: int


@dataclass
class LookaheadReport:
    pre_commitment_detected: bool
    lead_steps: int
    target_step: int
    max_pre_alignment: float
    ramp_slope: float
    alignment_trajectory: list[float] = field(default_factory=list)


def _norm_rows(x: Any) -> np.ndarray:
    a = np.asarray(x, dtype=float)
    if a.size == 0:
        raise ValueError("routing matrix must be non-empty")
    if a.ndim not in (2, 3):
        raise ValueError("routing matrix must have shape (T, E) or (L, T, E)")
    if not np.all(np.isfinite(a)):
        raise ValueError("routing matrix must be finite")
    if np.any(a < 0):
        raise ValueError("routing matrix must be non-negative")
    a = a.reshape(-1, a.shape[-1])
    s = a.sum(axis=1, keepdims=True)
    e = a.shape[1]
    return np.where(s > 0, a / np.where(s > 0, s, 1.0), 1.0 / e)


def _cos(a: np.ndarray, b: np.ndarray) -> float:
    na, nb = float(np.linalg.norm(a)), float(np.linalg.norm(b))
    if na == 0 or nb == 0:
        return 0.0
    return float(np.clip(np.dot(a, b) / (na * nb), -1.0, 1.0))


class RoutingTraceAnalyzer:
    def compute_routing_entropy(self, weights: Any) -> RoutingEntropyReport:
        p = _norm_rows(weights)
        e = p.shape[1]
        with np.errstate(divide="ignore", invalid="ignore"):
            h = -np.sum(np.where(p > 0, p * np.log(p), 0.0), axis=1)
        h = np.maximum(h, 0.0)
        denom = math.log(e) if e > 1 else 1.0
        norm = float(np.clip(h.mean() / denom, 0.0, 1.0)) if e > 1 else 0.0
        return RoutingEntropyReport(float(h.mean()), norm, float(h.min()),
                                    float(h.max()), [float(v) for v in h], e)

    def compute_specialization_gini(self, weights: Any) -> float:
        p = _norm_rows(weights)
        x = p.mean(axis=0)
        e = len(x)
        tot = x.sum()
        if tot <= 0:
            return 0.0
        g = np.abs(x[:, None] - x[None, :]).sum() / (2 * e * tot)
        return float(np.clip(g, 0.0, 1.0))

    def compute_emo_modularity_coherence(self, doc_traces: Sequence[np.ndarray]) -> EMOCoherenceReport:
        if len(doc_traces) == 0:
            raise ValueError("doc_traces must be non-empty")
        normed = [_norm_rows(d) for d in doc_traces]
        if len({q.shape[1] for q in normed}) != 1:
            raise ValueError("all doc_traces must share the same number of experts")
        means, within, persist = [], [], []
        for p in normed:
            m = p.mean(axis=0)
            means.append(m)
            within.append(float(np.mean([_cos(r, m) for r in p])))
            persist.append(float(np.mean(p.argmax(axis=1) == int(m.argmax()))))
        n = len(means)
        if n > 1:
            sims = [_cos(means[i], means[j]) for i in range(n) for j in range(n) if i != j]
            sep = float(np.clip(1.0 - np.mean(sims), 0.0, 1.0))
        else:
            sep = 0.0
        w = float(np.clip(np.mean(within), 0.0, 1.0))
        dp = float(np.clip(np.mean(persist), 0.0, 1.0))
        score = (w + dp + sep) / 3.0 if n > 1 else (w + dp) / 2.0
        return EMOCoherenceReport(float(np.clip(score, 0.0, 1.0)), w, sep, dp, n)

    def detect_advance_planning_lookahead(self, trajectory: np.ndarray, target_step: int,
                                          window: int = 5,
                                          alignment_threshold: float = 0.6) -> LookaheadReport:
        if window < 1:
            raise ValueError("window must be >= 1")
        if not (0.0 <= alignment_threshold <= 1.0):
            raise ValueError("alignment_threshold must be in [0, 1]")
        traj_arr = np.asarray(trajectory, dtype=float)
        if traj_arr.ndim == 3:
            traj_arr = traj_arr.mean(axis=0)
        p = _norm_rows(traj_arr)
        if not 0 <= target_step < len(p):
            raise ValueError("target_step out of range")
        start = max(0, target_step - window)
        steps = list(range(start, target_step))
        traj = [_cos(p[t], p[target_step]) for t in steps]
        if not traj:
            return LookaheadReport(False, 0, target_step, 0.0, 0.0, [])
        first = next((t for t, a in zip(steps, traj) if a >= alignment_threshold), None)
        slope = float(np.polyfit(steps, traj, 1)[0]) if len(traj) > 1 else 0.0
        return LookaheadReport(first is not None,
                               target_step - first if first is not None else 0,
                               target_step, float(max(traj)), slope, traj)
